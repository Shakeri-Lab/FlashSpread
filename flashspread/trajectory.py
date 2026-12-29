"""
Trajectory: a lightweight, dependency-free result object for a simulation run.

Holds the recorded time points and per-state population counts, plus a few
convenience observables (peak infection, attack rate). Backed by NumPy arrays
only -- no pandas dependency -- but ``to_dict()`` drops straight into a
``pandas.DataFrame`` for users who want one.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def sample_times(start: float, end: float, record_every: float) -> np.ndarray:
    """``start``, then every multiple of ``record_every`` after it before ``end``, and ``end``."""
    if not np.isfinite(end) or end < start:
        raise ValueError(f"until must be finite and not before {start}, got {end}")
    if not np.isfinite(record_every) or record_every <= 0.0:
        raise ValueError(f"record_every must be finite and positive, got {record_every}")
    samples = max(0, math.ceil((end - start) / record_every - 1e-9))
    return np.append(start + record_every * np.arange(samples), end)


@dataclass(frozen=True)
class Trajectory:
    """Recorded output of :meth:`flashspread.Simulator.run`.

    Attributes:
        times: ``[T]`` recorded time points.
        counts: ``[T, num_states]`` population counts per compartment.
        state_names: names of the compartments, index-aligned with columns
            of ``counts`` (e.g. ``("S", "E", "I", "R")``).
        inducer_states: state indices that count as "infectious".
        num_nodes: total population size.
        susceptible_state: column index of the susceptible compartment. The
            default of 0 preserves direct construction for conventional
            S-first models.
    """

    times: np.ndarray
    counts: np.ndarray
    state_names: tuple[str, ...]
    inducer_states: tuple[int, ...]
    num_nodes: int
    susceptible_state: int = 0

    @property
    def infected(self) -> np.ndarray:
        """Infectious count per time point (summed over inducer states)."""
        return self.counts[:, list(self.inducer_states)].sum(axis=1)

    @property
    def peak_infected(self) -> int:
        """Maximum simultaneous infectious count over the run."""
        return int(self.infected.max())

    @property
    def peak_time(self) -> float:
        """Time at which the infectious count peaks."""
        return float(self.times[int(self.infected.argmax())])

    @property
    def final_attack_rate(self) -> float:
        """Final non-susceptible fraction: ``(N - final S) / N``.

        This is cumulative attack rate for absorbing SIR/SEIR dynamics. For
        SIS, where nodes return to S, use :attr:`final_prevalence`; cumulative
        ever-infected history is not recoverable from compartment counts.
        """
        final_susceptible = self.counts[-1, self.susceptible_state]
        return float((self.num_nodes - final_susceptible) / self.num_nodes)

    @property
    def final_prevalence(self) -> float:
        """Fraction infectious at the final recorded time."""
        return float(self.infected[-1] / self.num_nodes)

    def to_dict(self) -> dict:
        """Column-oriented dict (``{"time": ..., "S": ..., ...}``).

        Handy for ``pandas.DataFrame(traj.to_dict())`` or JSON export.
        """
        out = {"time": self.times}
        for i, name in enumerate(self.state_names):
            out[name] = self.counts[:, i]
        return out

    def __getitem__(self, name: str) -> np.ndarray:
        """Access a compartment's time series by name, e.g. ``traj["I"]``."""
        return self.counts[:, self.state_names.index(name)]

    def __len__(self) -> int:
        return int(self.times.shape[0])


@dataclass(frozen=True)
class Trajectories:
    """Recorded output of :meth:`flashspread.Ensemble.run`.

    ``trajectories[r]`` is the :class:`Trajectory` of run ``r``. Most attributes are those of
    :class:`Trajectory` with one more axis, the run, in front.

    Attributes:
        times: ``[T]`` recorded time points, the same for all runs.
        counts: ``[R, T, num_states]`` population counts per run, time, and compartment.
        state_names: names of the compartments, index-aligned with the last axis of ``counts``.
        inducer_states: state indices that count as "infectious".
        num_nodes: total population size.
        susceptible_state: index of the susceptible compartment.
        infected_at: ``[R, N]`` infection time of every node in every run, infinite for nodes
            that were not infected, if :meth:`~flashspread.Ensemble.run` was asked for it.
    """

    times: np.ndarray
    counts: np.ndarray
    state_names: tuple[str, ...]
    inducer_states: tuple[int, ...]
    num_nodes: int
    susceptible_state: int = 0
    infected_at: np.ndarray | None = None

    @property
    def infected(self) -> np.ndarray:
        """Infectious count per run and time."""
        return self.counts[:, :, list(self.inducer_states)].sum(axis=2)

    @property
    def peak_infected(self) -> np.ndarray:
        """Maximum simultaneous infectious count of each run."""
        return self.infected.max(axis=1)

    @property
    def peak_time(self) -> np.ndarray:
        """Time at which the infectious count of each run peaks."""
        return self.times[self.infected.argmax(axis=1)]

    @property
    def final_attack_rate(self) -> np.ndarray:
        """Final non-susceptible fraction of each run.

        If immunity wanes, this leaves out those who have become susceptible again.
        """
        return 1.0 - self.counts[:, -1, self.susceptible_state] / self.num_nodes

    def __getitem__(self, key):
        """A run by its number, or a compartment's ``[R, T]`` counts by its name."""
        if isinstance(key, str):
            return self.counts[:, :, self.state_names.index(key)]
        return Trajectory(
            times=self.times,
            counts=self.counts[key],
            state_names=self.state_names,
            inducer_states=self.inducer_states,
            num_nodes=self.num_nodes,
            susceptible_state=self.susceptible_state,
        )

    def __len__(self) -> int:
        return int(self.counts.shape[0])
