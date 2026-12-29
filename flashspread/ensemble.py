"""
Ensemble: many runs of one model on one graph.

``Ensemble`` is to many runs what :class:`~flashspread.Simulator` is to one. On a GPU the
runs go side by side and share the graph, which is several times faster than one after the
other. On a CPU they take turns.

Example:
    >>> import flashspread as fs
    >>> graph = fs.regular_graph(2000, degree=8, seed=0, algorithm="circulant")
    >>> runs = fs.Ensemble(graph, fs.SEIRModel(beta=0.3), replicas=100, seed=0)
    >>> result = runs.seed_infection(20).run(until=60.0)          # doctest: +SKIP
    >>> result.infected.mean(axis=0), result.final_attack_rate    # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import replace
import operator

import torch

from .config import EngineConfig
from .core.host_rng import resolve_seed
from .trajectory import Trajectories, sample_times
from .utils import (
    is_markovian,
    resolve_device,
    state_names,
    validate_compartment,
    validate_initial_tensors,
    validate_population_count,
)

# Runs go side by side in batches of up to this many nodes times runs, and at least 32 runs
# if they fit. Wider batches are no faster.
_BATCH_ENTRIES = 1 << 25
# Array offsets are int32, and one entry takes up to three numbers in an array.
_MAX_ENTRIES = 1 << 29
# Memory per entry, and the share of the free memory that a batch may take.
_BYTES_PER_ENTRY = 40
_MEMORY_SHARE = 0.6


class Ensemble:
    """Independent runs of one model on one graph.

    Run ``r`` is the run that a :class:`~flashspread.Simulator` with the same seed gives
    after ``reset(episode=r)``, whatever the number of runs. It uses fixed steps, so the
    model must be the built-in ``SEIRModel`` or ``SIRModel``. For SIR, the simulator then needs
    ``EngineConfig(stepping="fixed")``.

    Two ensembles with the same seed give every node the same random numbers in run ``r``.
    To see the effect of a change in the model, compare them run by run: the noise that both
    share cancels, and far fewer runs are needed than with independent ones.

    Args:
        graph: a :class:`GraphCSR` or a generated graph exposing one as ``csr``.
        model: the built-in :class:`~flashspread.SEIRModel` or :class:`~flashspread.SIRModel`.
        replicas: number of runs.
        device: ``"cuda"``, ``"cpu"``, a ``torch.device``, or None to auto-detect.
        seed: base seed. ``None`` draws a fresh one; read it back from :attr:`seed`.
        config: optional :class:`EngineConfig` for fixed steps.
    """

    def __init__(
        self,
        graph,
        model,
        replicas: int,
        *,
        device=None,
        seed: int | None = None,
        config: EngineConfig | None = None,
    ):
        from .engines import _create_fixed_step

        if isinstance(replicas, bool):
            raise TypeError("replicas must be an integer, not bool")
        self.replicas = operator.index(replicas)
        if self.replicas <= 0:
            raise ValueError(f"replicas must be positive, got {replicas}")
        config = EngineConfig() if config is None else config
        if config.stepping == "auto" and not config._adaptive_settings and is_markovian(model):
            # SIR takes adaptive steps by default, which ensembles do not have.
            config = replace(config, stepping="fixed")
        plan = config._resolve_plan(
            resolve_device(device),
            markovian=is_markovian(model),
            model=model,
            seed=resolve_seed(seed),
        )
        if plan.family != "fixed_step":
            raise TypeError(
                "Ensemble takes fixed steps, which need the exact, unmodified built-in "
                "SEIRModel or SIRModel and no setting for adaptive steps. Use "
                "flashspread.engines.create_ensemble_engine for other models"
            )
        self.model = model
        self._options = plan.options
        # Holds the parameters. Without kernels, it also computes the runs.
        single = replace(plan, options={**plan.options, "use_fused": False})
        self._engine = _create_fixed_step(graph, model, single)
        self._batch = None
        self.reset()

    # ---- what is simulated -------------------------------------------------
    @property
    def device(self) -> torch.device:
        """Where the runs are computed."""
        return self._engine.device

    @property
    def num_nodes(self) -> int:
        """Population size."""
        return self._engine.num_nodes

    @property
    def seed(self) -> int:
        """Base seed of all runs."""
        return self._engine.seed

    @property
    def time_step(self) -> float:
        """Length of one step."""
        return self._engine.time_step

    def reset(self) -> "Ensemble":
        """Forget the initial condition. Returns self."""
        self._seeds: list[tuple[int, int, int]] = []
        self._state: tuple[torch.Tensor, torch.Tensor] | None = None
        return self

    def seed_infection(self, num_infected: int, state: int | None = None) -> "Ensemble":
        """Start every run with ``num_infected`` random nodes in ``state``. Returns self.

        Each run has nodes of its own. The state is the one after S by default. Further calls
        take further nodes.
        """
        if self._state is not None:
            raise RuntimeError(
                "a complete initial state has been set; call reset() before seed_infection()"
            )
        state = 1 if state is None else state
        state = validate_compartment(state, self.model.num_states)
        count = validate_population_count(num_infected, self.num_nodes)
        first = sum(count for _, count, _ in self._seeds)
        if first + count > self.num_nodes:
            raise ValueError(
                f"cannot seed {count} more nodes: {first} of {self.num_nodes} are taken"
            )
        self._seeds.append((first, count, state))
        return self

    def set_initial_state(self, state, age=None) -> "Ensemble":
        """Start every run from this compartment, and time spent in it, of each node.

        Holding times that are under way differ between runs. Returns self.
        """
        state, age = validate_initial_tensors(
            state,
            num_nodes=self.num_nodes,
            num_states=self.model.num_states,
            device=self.device,
            initial_age=age,
        )
        self.reset()
        self._state = state, torch.zeros_like(state, dtype=torch.float32) if age is None else age
        return self

    # ---- running -----------------------------------------------------------
    def run(
        self, until: float, record_every: float = 1.0, *, keep_infection_times: bool = False
    ) -> Trajectories:
        """Simulate every run from time zero to ``until``, sampling every ``record_every``.

        Repeating the call repeats the runs. ``keep_infection_times=True`` also returns when
        each node was infected in each run.
        """
        if keep_infection_times and self._engine._wanes:
            raise ValueError("infection times are not kept if immunity wanes")
        times = sample_times(0.0, float(until), record_every)
        compute = self._side_by_side if self._options["use_fused"] else self._one_by_one
        counts, infected_at = [], []
        for run_counts, run_times in compute(times, keep_infection_times):
            counts.append(run_counts)
            infected_at.append(run_times)
        return Trajectories(
            times=times,
            counts=torch.cat(counts).numpy(),
            state_names=tuple(state_names(self.model)),
            inducer_states=tuple(int(state) for state in self.model.inducer_states),
            num_nodes=self.num_nodes,
            susceptible_state=int(self.model.susceptible),
            infected_at=torch.cat(infected_at).numpy() if keep_infection_times else None,
        )

    def _one_by_one(self, times, keep_infection_times: bool):
        engine = self._engine
        for episode in range(self.replicas):
            engine.reset(episode=episode)
            if self._state is not None:
                engine.set_initial_state(*self._state)
            for _, count, state in self._seeds:
                engine.seed_infection(count, state)
            counts = engine.counts_during(times)
            infected_at = engine.infected_at.cpu()[None] if keep_infection_times else None
            yield counts[None], infected_at

    def _side_by_side(self, times, keep_infection_times: bool):
        from .engines._fixed_step_batch import FixedStepBatch, Process
        from .engines.renewal_fixed_step import Rehearsal, stream_keys

        engine = self._engine
        if self._batch is None:
            window = self._options["steps_per_launch"] if self._options["use_cuda_graph"] else 0
            self._batch = FixedStepBatch(
                engine.graph,
                Process.of(engine),
                self._batch_width(),
                layer=engine._layer,
                traversal=self._options["csr_strategy"],
                window=window,
            )
        batch, until = self._batch, times[-1]
        rehearsal = Rehearsal(engine)
        rehearsal.counts_during(times)
        for first in range(0, self.replicas, batch.num_runs):
            wanted = min(batch.num_runs, self.replicas - first)
            # The last batch may compute runs that nobody asked for.
            keys = [stream_keys(self.seed, first + run) for run in range(batch.num_runs)]
            draw_keys, order_keys = zip(*keys)
            batch.draw(draw_keys)
            if self._state is not None:
                state, age = self._state
                batch.set_state(engine._from_public(state), age, draw_keys)
            for start, count, state in self._seeds:
                batch.seed(order_keys, start, count, engine._compartment[state])
            batch.draw_isolation(draw_keys)
            counts = []
            for action, *what in rehearsal.actions:
                if action == "compute":
                    batch.compute(*what)
                elif action == "vaccinate":
                    index, policy, now = what
                    batch.vaccinate(index, policy, now, draw_keys, self._named(policy))
                elif action == "recount":
                    batch.recount(*what)
                else:
                    counts.append(engine._compartments(batch.reached(*what))[:wanted])
            if engine._wanes:
                engine._check_past_doses(batch.largest_past_dose())
            infected_at = batch.infection_times(until)[:wanted] if keep_infection_times else None
            yield torch.cat(counts, dim=1), infected_at

    def _named(self, policy) -> torch.Tensor | None:
        """Which places in the batch belong to the nodes that a vaccination names."""
        chosen = self._engine._named(policy)
        if chosen is None or self._batch.numbers is None:
            return chosen
        return chosen[self._batch.numbers]

    def _batch_width(self) -> int:
        """Number of runs to keep on the GPU at a time."""
        layers = self._engine._transmission.layers
        free = torch.cuda.mem_get_info(self.device)[0]
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        size = _BYTES_PER_ENTRY + 12 * (layers - 1) + (24 if self._engine._wanes else 0)
        room = int(_MEMORY_SHARE * free) // size
        most = min(_MAX_ENTRIES // layers, room) // self.num_nodes
        most = min(max(32, _BATCH_ENTRIES // self.num_nodes), max(1, most))
        if self.replicas <= most:
            return self.replicas
        batches = -(-self.replicas // most)
        width = -(-self.replicas // batches)
        # Kernels work on 32 runs at a time.
        return min(most // 32, -(-width // 32)) * 32 if most >= 32 else width

    def __repr__(self) -> str:
        return (
            f"Ensemble(replicas={self.replicas}, device={self.device}, N={self.num_nodes}, "
            f"time_step={self.time_step:g}, seed={self.seed})"
        )
