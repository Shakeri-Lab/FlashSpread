"""Laws for the time that a node spends in a compartment.

``SEIRModel(latent=..., infectious=...)`` takes these laws. Fixed steps draw each holding time
once, so any law will do.

A draw starts from a uniform number ``u`` and returns the time that is exceeded with
probability ``u``. Except for the log-normal law, it is read from a table: the logarithm of
that time is a smooth function of the normal deviate ``ndtri(u)``, and a cubic between the
points of a fine grid is far more accurate than fp32. The GPU reads the same table.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np
import torch

#: The grid of the tables: normal deviates from ``-TABLE_END`` to ``TABLE_END``. Uniform
#: numbers have 52 bits, so their deviates stay within 8.3.
TABLE_END = 8.5
CELLS_PER_UNIT = 32
NUM_CELLS = int(2 * TABLE_END * CELLS_PER_UNIT)


def _positive(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


class HoldingTime:
    """Base of all laws. A law gives its logarithmic quantiles and its survival function."""

    _smooth = True

    def _log_time(self, deviate: torch.Tensor) -> torch.Tensor:
        """Logarithm of the time that is exceeded with probability ``ndtr(deviate)``."""
        raise NotImplementedError

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        """Probability of a holding time longer than ``time``, in fp64."""
        raise NotImplementedError

    @property
    def table(self) -> torch.Tensor:
        """Coefficients of a polynomial for each cell of the grid, as fp64 ``[cells, 4]``."""
        points = torch.arange(-1, NUM_CELLS + 2, dtype=torch.float64)
        value = self._log_time(points / CELLS_PER_UNIT - TABLE_END)
        before, first, second, after = value[:-3], value[1:-2], value[2:-1], value[3:]
        if not self._smooth:
            zero = torch.zeros_like(first)
            return torch.stack((first, second - first, zero, zero), dim=1)
        return torch.stack(
            (
                first,
                second - first / 2 - before / 3 - after / 6,
                (before + second) / 2 - first,
                (after - before) / 6 + (first - second) / 2,
            ),
            dim=1,
        )

    def draw(self, uniform: torch.Tensor) -> torch.Tensor:
        """Times that are exceeded with these probabilities, in fp64."""
        table = self.__dict__.get("_table")
        if table is None or table.device != uniform.device:
            table = self.table.to(uniform.device)
            object.__setattr__(self, "_table", table)  # the laws are frozen dataclasses
        place = (torch.special.ndtri(uniform) + TABLE_END) * CELLS_PER_UNIT
        cell = place.floor().clamp(0, NUM_CELLS - 1)
        rest = (place - cell).clamp(0.0, 1.0)
        c0, c1, c2, c3 = table[cell.to(torch.int64)].unbind(-1)
        return torch.exp(((c3 * rest + c2) * rest + c1) * rest + c0)

    def quantile(self, share: float) -> float:
        """Time by which this share of all holding times is over."""
        return float(self.draw(torch.tensor([1.0 - share], dtype=torch.float64)))


@dataclass(frozen=True)
class LogNormal(HoldingTime):
    """Log-normal holding times with this mean and median."""

    mean: float
    median: float

    def __post_init__(self):
        _positive("mean", self.mean)
        _positive("median", self.median)
        if not self.mean > self.median:
            raise ValueError(
                "a log-normal holding time needs mean > median > 0, got "
                f"mean={self.mean}, median={self.median} (are they swapped?)"
            )

    @property
    def mu(self) -> float:
        """Mean of the logarithm, exact in fp32."""
        return float(np.float32(math.log(self.median)))

    @property
    def sigma(self) -> float:
        """Standard deviation of the logarithm, exact in fp32."""
        return float(np.float32(math.sqrt(2.0 * math.log(self.mean / self.median))))

    def draw(self, uniform: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.mu - self.sigma * torch.special.ndtri(uniform))

    def quantile(self, share: float) -> float:
        sigma = math.sqrt(2.0 * math.log(self.mean / self.median))
        return self.median * math.exp(NormalDist().inv_cdf(share) * sigma)

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        return torch.special.ndtr((self.mu - torch.log(time)) / self.sigma)


@dataclass(frozen=True)
class Weibull(HoldingTime):
    """Weibull holding times. The hazard grows with time if ``shape`` is above one."""

    mean: float
    shape: float

    def __post_init__(self):
        _positive("mean", self.mean)
        _positive("shape", self.shape)

    @property
    def _scale(self) -> float:
        return self.mean / math.gamma(1.0 + 1.0 / self.shape)

    def _log_time(self, deviate: torch.Tensor) -> torch.Tensor:
        return math.log(self._scale) + torch.log(-_log_ndtr(deviate)) / self.shape

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((time.double() / self._scale) ** self.shape))


@dataclass(frozen=True)
class Exponential(Weibull):
    """Exponential holding times: the hazard is constant, as in Markovian models."""

    shape: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.shape != 1.0:
            raise ValueError("an exponential law has no shape; use Weibull or Gamma")


@dataclass(frozen=True)
class Gamma(HoldingTime):
    """Gamma holding times. With an integer ``shape`` this is the Erlang law."""

    mean: float
    shape: float

    def __post_init__(self):
        _positive("mean", self.mean)
        _positive("shape", self.shape)

    def _log_time(self, deviate: torch.Tensor) -> torch.Tensor:
        shape = torch.tensor(self.shape, dtype=torch.float64)
        long = deviate < 0.0
        # Work in the tail that is small, where no digits cancel.
        wanted = _log_ndtr(-deviate.abs())
        low = (wanted + math.lgamma(self.shape + 1.0)).clamp(max=0.0) / self.shape - 1.0
        high = torch.full_like(low, math.log(4.0 * self.shape + 200.0))
        for _ in range(80):
            middle = 0.5 * (low + high)
            x = torch.exp(middle)
            tail = torch.where(
                long, torch.special.gammaincc(shape, x), torch.special.gammainc(shape, x)
            )
            later = torch.where(long, torch.log(tail) > wanted, torch.log(tail) < wanted)
            low, high = torch.where(later, middle, low), torch.where(later, high, middle)
        return 0.5 * (low + high) + math.log(self.mean / self.shape)

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        time = time.double() * (self.shape / self.mean)
        return torch.special.gammaincc(torch.full_like(time, self.shape), time)


@dataclass(frozen=True)
class Fixed(HoldingTime):
    """The same holding time for every node.

    A latent period may be ``Fixed(0)``: nodes are then infectious as soon as they are infected.
    """

    mean: float

    def __post_init__(self):
        if self.mean != 0 or isinstance(self.mean, bool):
            _positive("mean", self.mean)

    @property
    def table(self) -> torch.Tensor:
        table = torch.zeros((NUM_CELLS, 4), dtype=torch.float64)
        table[:, 0] = math.log(self.mean) if self.mean else -math.inf
        return table

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        return (time < self.mean).double()


class Empirical(HoldingTime):
    """The law of a sample of observed holding times, linear between neighboring values."""

    _smooth = False

    def __init__(self, observed):
        observed = np.sort(np.asarray(observed, dtype=np.float64).reshape(-1))
        if observed.size < 2 or not np.isfinite(observed).all() or observed[0] <= 0.0:
            raise ValueError("observed holding times must be at least two finite, positive numbers")
        self._observed = observed

    @property
    def mean(self) -> float:
        """Mean of the observed times."""
        return float(self._observed.mean())

    def _log_time(self, deviate: torch.Tensor) -> torch.Tensor:
        share = torch.special.ndtr(-deviate).numpy()
        rank = share * (self._observed.size - 1)
        return torch.from_numpy(
            np.log(np.interp(rank, np.arange(self._observed.size), self._observed))
        )

    def survival(self, time: torch.Tensor) -> torch.Tensor:
        share = np.interp(
            time.double().cpu().numpy(), self._observed, np.linspace(0.0, 1.0, self._observed.size)
        )
        return torch.from_numpy(np.asarray(1.0 - share)).to(time.device)

    def __repr__(self) -> str:
        return f"Empirical({self._observed.size} observed times, mean={self.mean:g})"


def _log_ndtr(deviate: torch.Tensor) -> torch.Tensor:
    """Logarithm of the normal distribution on the host, accurate in both tails."""
    # torch.special.ndtr loses digits where it is small, and torch.log1p for tiny arguments.
    tail = torch.exp(torch.special.log_ndtr(-deviate.abs()))
    late = torch.from_numpy(np.log1p(-tail.numpy()))
    return torch.where(deviate < 0.0, torch.special.log_ndtr(deviate), late)
