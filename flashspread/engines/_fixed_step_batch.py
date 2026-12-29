"""Fixed-step runs on a GPU: their arrays, kernel launches, and captured windows."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..core.graph import GraphCSR
from ..core.host_rng import feistel_widths
from ..core.optimizations import apply_permutation_to_graph
from ..models.holding_times import HoldingTime, LogNormal
from ..models.policies import Isolation, Vaccination
from ._transmission import Transmission

# Entries per program: in kernels that work node by node, and in the solve kernel.
_BLOCK = 1024
_LIST_BLOCK = 128
# Edges that the screen kernel reads at a time for each of its 128 nodes.
_LANES = 1
# Runs that a program works on, if there are many. Their doses fill a 128-byte cache line.
_TILED_RUNS = 32
# Programs that share the list of nodes to solve for, and the counting.
_LIST_PROGRAMS = 4096
_COUNT_PROGRAMS = 512
# Up to this many entries, solving right after the screen beats a launch of its own. With
# hubs, a program waits longer for the node with the most sources.
_MAX_SOLVED_AT_ONCE = 1 << 20
_MAX_SOLVED_AT_ONCE_WITH_HUBS = 1 << 18
# A hub has more sources than this, and more than four times the average.
_HUB = 64
# Asking whether the epidemic is over makes the GPU wait. Do it once per this many entries.
_ENTRIES_PER_CHECK = 1 << 19


@dataclass(frozen=True)
class Process:
    """What describes an SEIR process to the kernels. All numbers are exact in fp32."""

    transmission: Transmission
    laws: tuple[HoldingTime, ...]
    isolation: tuple[int, Isolation] | None
    isolating: tuple[bool, ...]
    age_dependent: bool
    repeats: bool
    time_step: float
    rate_unit: float

    @classmethod
    def of(cls, engine) -> "Process":
        """The process that a :class:`RenewalEngineFixedStep` simulates."""
        return cls(
            transmission=engine._transmission,
            laws=tuple(engine._laws),
            isolation=engine._isolation,
            isolating=tuple(engine._isolating),
            age_dependent=engine._age_dependent,
            repeats=engine._repeats,
            time_step=engine._length,
            rate_unit=engine._rate_unit,
        )


class FixedStepBatch:
    """One run, or many side by side, on one graph.

    Arrays hold ``num_nodes * num_runs`` entries, run after run for each node. See
    ``core/flash_fixed_step_kernel.py`` for what the kernels do.

    A program works on 128 nodes until the one with the most sources is done. On graphs with
    hubs, nodes are therefore stored by falling number of sources, and each hub has a program
    of its own. ``numbers`` then holds the number of the node at each place, and ``places``
    the place of each node. Both are ``None`` if nodes are stored in their natural order.

    ``layer`` is the layer of each edge if there are several. ``columns`` then holds
    ``source * layers + layer``, and windows and doses have an entry for each such number.

    If immunity wanes, ``since`` is when each node became susceptible again, ``_base`` the dose
    it had received by then, and ``renewals`` how often it did.
    """

    def __init__(
        self,
        graph: GraphCSR,
        process: Process,
        num_runs: int = 1,
        *,
        layer: torch.Tensor | None = None,
        traversal: str = "auto",
        window: int = 0,
    ):
        from ..core import flash_fixed_step_kernel as kernels

        self.graph, self.process, self.num_runs = graph, process, num_runs
        self.device, self.num_nodes = graph.row_ptr.device, graph.num_nodes
        self.num_entries = self.num_nodes * num_runs
        self._kernels = kernels
        hubs = self._arrange_nodes(traversal, layer)
        # Nodes per program, and edges and runs that it reads at a time.
        hub, others = ((1, 512, 1), (128, _LANES, 1)) if num_runs == 1 else (
            (1, 16, _TILED_RUNS), (32, 1, _TILED_RUNS)
        )
        tiles = (0, hubs, *hub), (hubs, self.num_nodes - hubs, *others)
        self._tiles = [tile for tile in tiles if tile[1]]
        at_once = _MAX_SOLVED_AT_ONCE_WITH_HUBS if hubs else _MAX_SOLVED_AT_ONCE
        self._listed = num_runs > 1 or self.num_entries > at_once

        def entries(*shape, dtype=torch.float32, layers=1) -> torch.Tensor:
            return torch.empty(
                (self.num_entries * layers, *shape), device=self.device, dtype=dtype
            )

        self.infected_at, self.latent, self.infectious = (entries() for _ in range(3))
        self.threshold = entries(dtype=torch.int32)
        layers = process.transmission.layers
        self._wanes = len(process.laws) == 3
        self._window = entries(3 if process.age_dependent or self._wanes else 2, layers=layers)
        self._dose = entries(
            dtype=torch.float32 if graph.has_weights else torch.int32, layers=layers
        )
        self._list = entries(dtype=torch.int32) if self._listed else self._dose
        # In the last step: nodes put on the list, and nodes whose infection time has changed.
        # And if steps repeat, the passes over the present step.
        self._counter = torch.zeros(3, device=self.device, dtype=torch.int32)
        self._step = torch.zeros(1, device=self.device, dtype=torch.int32)
        self._origin = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.isolated = entries() if process.isolation else None
        self._keys = torch.zeros(num_runs, device=self.device, dtype=torch.int64)
        if self._wanes:
            self.immune, self.since = entries(), entries()
            self.renewals = entries(dtype=torch.int32)
            self._base = entries(dtype=torch.int64)

        # Log-normal holding times have a formula, and all others a table.
        self._law_is_table = [not isinstance(law, LogNormal) for law in process.laws]
        laws = [
            number
            for law, table in zip(process.laws, self._law_is_table)
            for number in ((0.0, 1.0) if table else (law.mu, law.sigma))
        ]
        self._laws = torch.tensor(laws, device=self.device, dtype=torch.float64)
        self._law_tables = [
            law.table.reshape(-1).to(self.device) if table else self._laws
            for law, table in zip(process.laws, self._law_is_table)
        ]
        self._ndtri_table = torch.tensor(
            kernels.NDTRI_TABLE, device=self.device, dtype=torch.float64
        )

        # Compile now. Nobody is infected yet, so this step changes nothing.
        self.draw([0] * num_runs)
        with torch.cuda.device(self.device):
            self._launch_step(0)
            self._window_length, self._captured = window, None
            if window:
                self._captured = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._captured):
                    self._launch_steps(window)

    def _arrange_nodes(self, traversal: str, layer: torch.Tensor | None) -> int:
        """Decide how nodes are stored. Returns the number of hubs, which come first."""
        graph = self.graph
        sources = graph.row_ptr[1:] - graph.row_ptr[:-1]
        limit = max(_HUB, 4.0 * graph.num_edges / graph.num_nodes)
        hubs = 0 if traversal == "thread" else int((sources > limit).sum())
        self.numbers = self.places = None
        if hubs or traversal == "degree":
            order = torch.argsort(sources, descending=True, stable=True)
            row_ptr, col_ind, weights = apply_permutation_to_graph(
                graph.row_ptr,
                graph.col_ind,
                graph.weights_storage if graph.has_weights else None,
                order,
            )
            self.graph = GraphCSR.from_csr(row_ptr, col_ind, weights=weights)
            if layer is not None:  # which takes the same way as a weight
                _, _, layer = apply_permutation_to_graph(
                    graph.row_ptr, graph.col_ind, layer.to(torch.float32), order
                )
            self.numbers = order.to(torch.int32)
            self.places = torch.empty_like(self.numbers)
            self.places[order] = torch.arange(
                graph.num_nodes, device=self.device, dtype=torch.int32
            )
        self.columns = self.graph.col_ind
        if layer is not None:
            layers = self.process.transmission.layers
            self.columns = self.columns * layers + layer.to(torch.int32)
        return hubs

    # ---- the start of a run ------------------------------------------------
    def set_keys(self, keys) -> None:
        """Keys of the random numbers that runs draw as they go."""
        self._keys.copy_(torch.tensor(keys, dtype=torch.int64))

    def draw(self, keys) -> None:
        """Return every run to time zero, with the random numbers of its key."""
        self.set_keys(keys)
        if self._wanes:
            from .renewal_fixed_step import immunity_uniform

            columns = self.immune.view(self.num_nodes, self.num_runs)
            for part in self._parts_of_runs():
                uniform = immunity_uniform(self._node_numbers()[:, None], self._keys[None, part])
                columns[:, part] = self.process.laws[2].draw(uniform).to(columns.dtype)
            self.since.zero_()
            self.renewals.zero_()
            self._forget_doses()
        with torch.cuda.device(self.device):
            self._launch(
                self._kernels._fixed_step_draw_kernel,
                (self._programs(self.num_entries),),
                threshold_ptr=self.threshold,
                latent_ptr=self.latent,
                infectious_ptr=self.infectious,
                infected_at_ptr=self.infected_at,
                step_ptr=self._step,
                origin_ptr=self._origin,
                key_ptr=self._keys,
                laws_ptr=self._laws,
                latent_table_ptr=self._law_tables[0],
                infectious_table_ptr=self._law_tables[1],
                LATENT_TABLE=self._law_is_table[0],
                INFECTIOUS_TABLE=self._law_is_table[1],
                ndtri_table_ptr=self._ndtri_table,
                numbers_ptr=self._dose if self.numbers is None else self.numbers,
                num_entries=self.num_entries,
                num_runs=self.num_runs,
                REORDERED=self.numbers is not None,
                BLOCK_SIZE=_BLOCK,
                enable_fp_fusion=True,
            )
        self._clock = (0, 0.0)
        self.is_over = False

    def draw_isolation(self, keys) -> None:
        """Decide which nodes of each run isolate."""
        if self.process.isolation:
            index, policy = self.process.isolation
            columns = self.isolated.view(self.num_nodes, self.num_runs)
            for part, uniform in self._policy_uniforms(keys, index):
                columns[:, part] = torch.where(uniform < policy.share, policy.after, math.inf).to(
                    columns.dtype
                )

    def _policy_uniforms(self, keys, index: int):
        """A few runs at a time and, for each of their nodes, what decides on taking part."""
        from .renewal_fixed_step import policy_uniform

        numbers = self._node_numbers()[:, None]
        keys = torch.tensor(keys, device=self.device, dtype=torch.int64)
        for part in self._parts_of_runs():
            yield part, policy_uniform(numbers, keys[None, part], index)

    def _node_numbers(self) -> torch.Tensor:
        if self.numbers is None:
            return torch.arange(self.num_nodes, device=self.device)
        return self.numbers.to(torch.int64)

    def _parts_of_runs(self) -> list[slice]:
        """A few runs at a time, because draws need much more room than their results."""
        return [
            slice(first, min(first + _TILED_RUNS, self.num_runs))
            for first in range(0, self.num_runs, _TILED_RUNS)
        ]

    def seed(self, order_keys, first: int, count: int, state: int) -> None:
        """Move ``count`` nodes of every run into ``state`` at time zero."""
        if not count:
            return
        low_bits, high_bits = feistel_widths(self.num_nodes)
        with torch.cuda.device(self.device):
            self._launch(
                self._kernels._fixed_step_seed_kernel,
                (self._programs(count), self.num_runs),
                threshold_ptr=self.threshold,
                latent_ptr=self.latent,
                infectious_ptr=self.infectious,
                infected_at_ptr=self.infected_at,
                order_key_ptr=torch.tensor(order_keys, device=self.device, dtype=torch.int64),
                places_ptr=self._dose if self.places is None else self.places,
                first=first,
                count=count,
                state=state,
                num_nodes=self.num_nodes,
                num_runs=self.num_runs,
                low_bits=low_bits,
                high_bits=high_bits,
                REORDERED=self.places is not None,
                BLOCK_SIZE=_BLOCK,
            )
        self.is_over = False

    def set_state(self, state: torch.Tensor, age: torch.Tensor, keys) -> None:
        """Start every run from this compartment, and time spent in it, of each node."""
        from .renewal_fixed_step import (
            draw_open_times,
            immunity_uniform,
            initial_times,
            uniform_draws,
        )

        numbers = self._node_numbers()
        known = initial_times(state[numbers], age[numbers], 0.0)[: 1 + len(self.process.laws)]
        known = [times[:, None] for times in known]
        keys = torch.tensor(keys, device=self.device, dtype=torch.int64)
        targets = [self.infected_at, self.threshold, self.latent, self.infectious]
        if self._wanes:
            targets.append(self.immune)
        columns = [values.view(self.num_nodes, self.num_runs) for values in targets]
        for part in self._parts_of_runs():
            uniforms = uniform_draws(numbers[:, None], keys[None, part])
            uniforms.append(immunity_uniform(numbers[:, None], keys[None, part]))
            drawn = known[0], *draw_open_times(
                uniforms, *known, now=0.0, laws=self.process.laws
            )
            for column, values in zip(columns, drawn):
                column[:, part] = values
        self.is_over = False

    def restart(self, origin: float) -> None:
        """Count steps from ``origin`` on."""
        if self._clock != (0, origin):
            self._step.zero_()
            self._origin.fill_(origin)
            self._clock = (0, origin)
            if self._wanes:
                self._forget_doses()
        self.is_over = False

    # ---- changes during a run ----------------------------------------------
    def vaccinate(self, index: int, policy: Vaccination, now: float, keys, chosen) -> None:
        """Vaccinate nodes of every run at time ``now``, and count steps from then on."""
        from .renewal_fixed_step import vaccinated_thresholds

        self.withdraw(now)
        self.keep_remaining_thresholds(now)
        columns = self.threshold.view(self.num_nodes, self.num_runs)
        chosen = None if chosen is None else chosen[:, None]
        for part, uniform in self._policy_uniforms(keys, index):
            reached = chosen
            if self._wanes:
                reached = self.since.view(self.num_nodes, self.num_runs)[:, part] <= now
                reached = reached if chosen is None else reached & chosen
            columns[:, part] = vaccinated_thresholds(columns[:, part], uniform, policy, reached)
        self.restart(now)

    def withdraw(self, now: float) -> None:
        """Take back the infections that lie after ``now``."""
        self.infected_at.masked_fill_(self.infected_at > now, math.inf)

    def recount(self, now: float) -> None:
        """Count doses and steps from ``now`` on."""
        self.withdraw(now)
        self.keep_remaining_thresholds(now)
        self.restart(now)

    def _forget_doses(self) -> None:
        """Begin to count the doses of earlier infections."""
        self._window[:, 2].zero_()
        self._base.zero_()

    def largest_past_dose(self) -> float:
        """The largest dose that a source has put out in earlier infections."""
        return float(self._window[:, 2].max())

    def keep_remaining_thresholds(self, now: float) -> None:
        """Subtract from every threshold the dose received by the time ``now``.

        Infections after that time must have been withdrawn. Steps must restart afterwards.
        """
        self._step.zero_()  # so that all windows are worked out again
        self._clock = (-1, self._clock[1])
        with torch.cuda.device(self.device):
            self._launch_step(0, then="remain", until=now)

    # ---- stepping ----------------------------------------------------------
    def _launch_steps(self, count: int) -> None:
        """Launch the next steps, or if steps repeat, as many passes over them."""
        if self.process.repeats:
            for _ in range(count):
                self._launch_step(0)
                self._launch(
                    self._kernels._fixed_step_settle_kernel,
                    (1,),
                    counter_ptr=self._counter,
                    step_ptr=self._step,
                )
        else:
            for offset in range(count):
                self._launch_step(offset)
            self._step.add_(count)

    def compute(self, last: int) -> int:
        """Compute the steps up to but not including ``last``, or until the epidemic is over.

        Returns the step reached. If steps repeat, that may be more than was asked for.
        """
        step, origin = self._clock
        windows_per_check = max(1, _ENTRIES_PER_CHECK // self.num_entries)
        # Repeated steps may run ahead, but if immunity wanes, that forgets infections.
        may_replay = self._captured is not None and not (self.process.repeats and self._wanes)
        windows = 0
        with torch.cuda.device(self.device):
            if self._wanes and step == 0 and last > 0:
                # Renewals of the first step need windows that count from the last restart.
                self._launch_step(0, then="")
            while step < last and not self.is_over:
                if may_replay and (
                    self.process.repeats or last - step >= self._window_length
                ):
                    self._captured.replay()
                    step += self._window_length
                else:
                    count = min(last - step, max(1, self._window_length))
                    if self.process.repeats and self._wanes:
                        count = 1
                    self._launch_steps(count)
                    step += count
                if self.process.repeats:
                    step = int(self._step)
                windows += 1
                if windows % windows_per_check == 0 and step < last and not self._wanes:
                    self.is_over = not self._can_go_on()
        self._clock = (step, origin)
        return last if self.is_over else step

    def _can_go_on(self) -> bool:
        """Whether the present infections, left to run their course, would cause another one."""
        if bool(self._counter[:2].any()):
            return True
        self._launch_step(0, then="count")
        return bool(self._counter[0])

    def _launch_step(self, offset: int, then: str | None = None, until=None) -> None:
        """Launch the step ``offset`` steps ahead.

        With ``then``, do only that with the doses received ``until`` a time, or if none is
        given, in the end. If it is empty, only work out the windows.
        """
        process, graph, kernels = self.process, self.graph, self._kernels
        transmission, law = process.transmission, process.laws[1]
        hazard = (law.mu, law.sigma) if process.age_dependent else (0.0, 1.0)
        clock = dict(
            counter_ptr=self._counter,
            step_ptr=self._step,
            origin_ptr=self._origin,
            step_offset=offset,
            time_step=process.time_step,
            beta=transmission.beta,
            mu=hazard[0],
            sigma=hazard[1],
            schedule_ptr=transmission.table,
            num_runs=self.num_runs,
            DEPTH=transmission.depth,
            LAYERS=transmission.layers,
            WANING=self._wanes,
            HAS_WEIGHTS=graph.has_weights,
            AGE_DEPENDENT=process.age_dependent,
        )
        if self._wanes and then is None:
            self._launch_renewal(offset)
        self._launch(
            kernels._fixed_step_commit_kernel,
            (self._programs(self.num_entries),),
            infected_at_ptr=self.infected_at,
            latent_ptr=self.latent,
            infectious_ptr=self.infectious,
            isolated_ptr=self.isolated if process.isolation else self.latent,
            isolation_start=process.isolation[1].start if process.isolation else 0.0,
            ISOLATING=sum(
                1 << layer
                for layer, isolating in enumerate(process.isolating)
                if process.isolation and isolating
            ),
            window_ptr=self._window,
            dose_ptr=self._dose,
            num_entries=self.num_entries,
            until=0.0 if until is None else until,
            UNTIL="" if then is None else "the end" if until is None else "a time",
            BLOCK_SIZE=_BLOCK,
            **clock,
        )
        if then == "":
            return
        edges = dict(
            row_ptr=graph.row_ptr,
            source_ptr=self.columns,
            weight_ptr=graph.weights_storage,
            window_ptr=self._window,
            threshold_ptr=self.threshold,
            since_ptr=self.since if self._wanes else self.infected_at,
            base_ptr=self._base if self._wanes else self.threshold,
            infected_at_ptr=self.infected_at,
            list_ptr=self._list,
            rate_unit=process.rate_unit,
            rate_scale=1.0 / process.rate_unit,
            REPEATS=process.repeats,
            **clock,
        )
        cdiv = kernels.triton.cdiv
        for first_node, num_nodes, nodes, lanes, runs in self._tiles:
            # A hub on the list would keep all nodes of its block waiting.
            solve = "list" if self._listed and nodes > 1 else "solve"
            self._launch(
                kernels._fixed_step_screen_kernel,
                (cdiv(num_nodes, nodes), cdiv(self.num_runs, runs)),
                dose_ptr=self._dose,
                first_node=first_node,
                num_nodes=num_nodes,
                until=0.0 if until is None else until,
                THEN=then or solve,
                NODES=nodes,
                EDGES=lanes,
                RUNS=runs,
                **edges,
            )
        if self._listed and not then:
            self._launch(
                kernels._fixed_step_solve_kernel,
                (min(cdiv(self.num_entries, _LIST_BLOCK), _LIST_PROGRAMS),),
                ENTRIES=_LIST_BLOCK,
                EDGES=8,
                **edges,
            )

    def _launch_renewal(self, offset: int) -> None:
        """Make nodes susceptible again whose immunity ends in the step ``offset`` ahead."""
        latent, infectious, immunity = self._law_is_table
        self._launch(
            self._kernels._fixed_step_renew_kernel,
            (self._programs(self.num_entries),),
            threshold_ptr=self.threshold,
            latent_ptr=self.latent,
            infectious_ptr=self.infectious,
            immune_ptr=self.immune,
            infected_at_ptr=self.infected_at,
            since_ptr=self.since,
            renewals_ptr=self.renewals,
            window_ptr=self._window,
            key_ptr=self._keys,
            laws_ptr=self._laws,
            latent_table_ptr=self._law_tables[0],
            infectious_table_ptr=self._law_tables[1],
            immunity_table_ptr=self._law_tables[2],
            ndtri_table_ptr=self._ndtri_table,
            numbers_ptr=self._list if self.numbers is None else self.numbers,
            step_ptr=self._step,
            origin_ptr=self._origin,
            step_offset=offset,
            time_step=self.process.time_step,
            num_entries=self.num_entries,
            num_runs=self.num_runs,
            LATENT_TABLE=latent,
            INFECTIOUS_TABLE=infectious,
            IMMUNITY_TABLE=immunity,
            REORDERED=self.numbers is not None,
            LAYERS=self.process.transmission.layers,
            BLOCK_SIZE=_BLOCK,
        )

    # ---- results -----------------------------------------------------------
    def infection_times(self, until: float) -> torch.Tensor:
        """When each node was infected in each run, as ``[run, node]`` on the host."""
        times = self.infected_at.view(self.num_nodes, self.num_runs)
        if self.places is not None:
            times = times[self.places]
        return times.T.masked_fill(times.T > torch.tensor(until), math.inf).cpu()

    def reached(self, times: torch.Tensor) -> torch.Tensor:
        """Nodes that have entered E, I, and R by each time, as ``[run, time, 3]``."""
        cdiv = self._kernels.triton.cdiv
        num_times = times.numel()
        nodes, runs = (128, 1) if self.num_runs == 1 else (16, 8)
        lanes = next((size for size in (32, 64) if size >= num_times), 128)
        counts = torch.zeros(
            (self.num_runs, num_times, 3), device=self.device, dtype=torch.int32
        )
        grid = (
            min(cdiv(self.num_nodes, nodes), _COUNT_PROGRAMS),
            cdiv(self.num_runs, runs),
            cdiv(num_times, lanes),
        )
        with torch.cuda.device(self.device):
            self._launch(
                self._kernels._fixed_step_count_kernel,
                grid,
                infected_at_ptr=self.infected_at,
                latent_ptr=self.latent,
                infectious_ptr=self.infectious,
                since_ptr=self.since if self._wanes else self.infected_at,
                times_ptr=times.to(self.device, torch.float32),
                reached_ptr=counts,
                num_nodes=self.num_nodes,
                num_runs=self.num_runs,
                num_times=num_times,
                WANING=self._wanes,
                NODES=nodes,
                RUNS=runs,
                TIMES=lanes,
            )
        return counts

    def _programs(self, size: int) -> int:
        return self._kernels.triton.cdiv(size, _BLOCK)

    @staticmethod
    def _launch(kernel, grid, *, enable_fp_fusion: bool = False, **arguments) -> None:
        # Triton 3.10 changes the default for fusion, so always say what is wanted.
        kernel[grid](**arguments, enable_fp_fusion=enable_fp_fusion)
