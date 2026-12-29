"""What changes during an epidemic: transmission over time, vaccination, and isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers

import numpy as np


class Schedule:
    """A number that changes at given times and stays constant in between.

    ``Schedule([0, 30, 75], [0.25, 0.10, 0.20])`` is 0.25 until time 30, 0.10 until time 75,
    and 0.20 from then on. With a ``period`` it repeats: ``Schedule([0, 5], [1, 0.7], period=7)``
    lowers it on two days of each week. Schedules can be multiplied with numbers and with each
    other, so ``0.25 * week * lockdown`` combines both.

    Use one as ``SEIRModel(beta=...)``.
    """

    def __init__(self, times, values, period: float | None = None):
        times = np.asarray(times, dtype=np.float64).reshape(-1)
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if times.size == 0 or times.size != values.size:
            raise ValueError("a schedule needs one value for each time")
        if times[0] != 0.0 or not np.isfinite(times).all() or (np.diff(times) <= 0.0).any():
            raise ValueError("times must start at 0 and increase")
        if not np.isfinite(values).all() or (values < 0.0).any():
            raise ValueError("values must be finite and not negative")
        if period is not None:
            period = float(period)
            if not (math.isfinite(period) and period > times[-1]):
                raise ValueError("period must be longer than the last time")
        self._parts = ((times, values, period),)
        self._factor = 1.0

    def __mul__(self, other) -> "Schedule":
        product = object.__new__(Schedule)
        if isinstance(other, Schedule):
            product._parts = self._parts + other._parts
            product._factor = self._factor * other._factor
        elif isinstance(other, numbers.Real) and not isinstance(other, bool):
            if not (math.isfinite(other) and other >= 0.0):
                raise ValueError("a schedule can only be multiplied by a number that is not negative")
            product._parts, product._factor = self._parts, self._factor * float(other)
        else:
            return NotImplemented
        return product

    __rmul__ = __mul__

    @property
    def is_periodic(self) -> bool:
        """Whether some part of the schedule repeats."""
        return any(period is not None for _, _, period in self._parts)

    @property
    def largest(self) -> float:
        """A bound on all values."""
        return self._factor * math.prod(float(values.max()) for _, values, _ in self._parts)

    def __call__(self, time):
        """Value at a time, or at each of many times."""
        time = np.asarray(time, dtype=np.float64)
        result = np.full(time.shape, self._factor)
        for times, values, period in self._parts:
            phase = time if period is None else time - period * np.floor(time / period)
            result *= values[np.maximum(np.searchsorted(times, phase, side="right") - 1, 0)]
        return result if result.ndim else float(result)

    def segments(self, limit: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Start and value of up to ``limit`` constant segments, and where they end.

        They end at infinity if the schedule does not repeat.
        """
        horizon = math.inf
        if self.is_periodic:
            per_time = sum(
                times.size / period for times, _, period in self._parts if period is not None
            )
            single = sum(times.size for times, _, period in self._parts if period is None)
            # Never past the point where the starts stop being exact enough in fp32.
            horizon = max(limit - single - 2 * len(self._parts), 1) / per_time
        starts = [np.zeros(1)]
        for times, _, period in self._parts:
            if period is None:
                starts.append(times)
            else:
                rounds = np.arange(math.ceil(horizon / period) + 1)
                starts.append((rounds[:, None] * period + times).reshape(-1))
        starts = np.unique(np.concatenate(starts).astype(np.float32))
        starts = starts[starts < horizon]
        if starts.size > limit:
            raise ValueError(f"a schedule can have at most {limit} segments")
        # Evaluate in the middle of each segment, where rounding cannot pick a neighbor.
        ends = np.append(starts[1:], starts[-1] + 1.0 if horizon == math.inf else horizon)
        return starts, self(0.5 * (starts.astype(np.float64) + ends)), horizon

    def __repr__(self) -> str:
        parts = " * ".join(
            f"Schedule({times.tolist()}, {values.tolist()}"
            + (")" if period is None else f", period={period:g})")
            for times, values, period in self._parts
        )
        return parts if self._factor == 1.0 else f"{self._factor:g} * {parts}"


def _share(name: str, value: float) -> float:
    if isinstance(value, bool) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    return float(value)


def _time(name: str, value: float) -> float:
    if isinstance(value, bool) or not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and not negative, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Vaccination:
    """Vaccinate a random share of the population at one time.

    It helps those who are still susceptible then. Every run draws its own nodes. A larger
    ``share`` includes the nodes of a smaller one if the seed is the same.

    Args:
        time: when it happens.
        share: probability of each node to be vaccinated.
        efficacy: by how much the vaccine lowers the rate of infection.
        leaky: if True, every vaccinated node is infected at a rate lower by ``efficacy``. If
            False, the vaccine protects completely, but only with probability ``efficacy``.
        nodes: vaccinate a share of these nodes only, given by their numbers.
    """

    time: float
    share: float
    efficacy: float = 1.0
    leaky: bool = True
    nodes: object = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "time", _time("time", self.time))
        object.__setattr__(self, "share", _share("share", self.share))
        object.__setattr__(self, "efficacy", _share("efficacy", self.efficacy))


@dataclass(frozen=True)
class Isolation:
    """A share of all nodes stops infecting others some time after turning infectious.

    Isolated nodes still count as infectious until they recover.

    Args:
        after: time between turning infectious and isolation.
        share: probability of each node to isolate when infectious.
        start: nobody isolates before this time.
        layers: isolate only in these layers of a layered graph, such as ``["work"]``.
    """

    after: float
    share: float = 1.0
    start: float = 0.0
    layers: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "after", _time("after", self.after))
        object.__setattr__(self, "share", _share("share", self.share))
        object.__setattr__(self, "start", _time("start", self.start))
        if self.layers is not None:
            names = (self.layers,) if isinstance(self.layers, str) else tuple(self.layers)
            object.__setattr__(self, "layers", names)
