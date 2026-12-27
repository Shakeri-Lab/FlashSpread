"""Fixed-step runs on a GPU: their arrays, kernel launches, and captured windows."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..core.graph import GraphCSR
from ..core.host_rng import feistel_widths
from ..core.optimizations import apply_permutation_to_graph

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
    """The numbers that describe an SEIR process to the kernels, all exact in fp32."""

    beta: float
    latent_law: tuple[float, float]
    infectious_law: tuple[float, float]
    age_dependent: bool
    time_step: float
    rate_unit: float

    @classmethod
    def of(cls, engine) -> "Process":
        """The process that a :class:`RenewalEngineFixedStep` simulates."""
        return cls(
            beta=engine._beta,
            latent_law=engine._latent_law,
            infectious_law=engine._infectious_law,
            age_dependent=engine._age_dependent,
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
    """

    def __init__(
        self,
        graph: GraphCSR,
        process: Process,
        num_runs: int = 1,
        *,
        traversal: str = "auto",
        window: int = 0,
    ):
        from ..core import flash_fixed_step_kernel as kernels

        self.graph, self.process, self.num_runs = graph, process, num_runs
        self.device, self.num_nodes = graph.row_ptr.device, graph.num_nodes
        self.num_entries = self.num_nodes * num_runs
        self._kernels = kernels
        hubs = self._arrange_nodes(traversal)
        # Nodes per program, and edges and runs that it reads at a time.
        hub, others = ((1, 512, 1), (128, _LANES, 1)) if num_runs == 1 else (
            (1, 16, _TILED_RUNS), (32, 1, _TILED_RUNS)
        )
        tiles = (0, hubs, *hub), (hubs, self.num_nodes - hubs, *others)
        self._tiles = [tile for tile in tiles if tile[1]]
        at_once = _MAX_SOLVED_AT_ONCE_WITH_HUBS if hubs else _MAX_SOLVED_AT_ONCE
        self._listed = num_runs > 1 or self.num_entries > at_once

        def entries(*shape, dtype=torch.float32) -> torch.Tensor:
            return torch.empty((self.num_entries, *shape), device=self.device, dtype=dtype)

        self.infected_at, self.latent, self.infectious = (entries() for _ in range(3))
        self.threshold = entries(dtype=torch.int32)
        self._window = entries(3 if process.age_dependent else 2)
        self._dose = entries(dtype=torch.float32 if graph.has_weights else torch.int32)
        self._list = entries(dtype=torch.int32) if self._listed else self._dose
        # Nodes put on the list in the last step, and others whose infection time has changed.
        self._counter = torch.zeros(2, device=self.device, dtype=torch.int32)
        self._step = torch.zeros(1, device=self.device, dtype=torch.int32)
        self._origin = torch.zeros(1, device=self.device, dtype=torch.float32)
        laws = [*process.latent_law, *process.infectious_law]
        self._laws = torch.tensor(laws, device=self.device, dtype=torch.float64)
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
                    for offset in range(window):
                        self._launch_step(offset)
                    self._step.add_(window)

    def _arrange_nodes(self, traversal: str) -> int:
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
            self.numbers = order.to(torch.int32)
            self.places = torch.empty_like(self.numbers)
            self.places[order] = torch.arange(
                graph.num_nodes, device=self.device, dtype=torch.int32
            )
        return hubs

    # ---- the start of a run ------------------------------------------------
    def draw(self, keys) -> None:
        """Return every run to time zero, with the random numbers of its key."""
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
                key_ptr=torch.tensor(keys, device=self.device, dtype=torch.int64),
                laws_ptr=self._laws,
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
        from .renewal_fixed_step import draw_open_times, initial_times, uniform_draws

        laws = self.process.latent_law, self.process.infectious_law
        numbers = self.numbers
        if numbers is None:
            numbers = torch.arange(self.num_nodes, device=self.device)
        known = [times[:, None] for times in initial_times(state[numbers], age[numbers], 0.0)]
        keys = torch.tensor(keys, device=self.device, dtype=torch.int64)
        columns = [
            values.view(self.num_nodes, self.num_runs)
            for values in (self.infected_at, self.threshold, self.latent, self.infectious)
        ]
        # A few runs at a time, because the draws need much more room than their results.
        for runs in torch.arange(self.num_runs).split(_TILED_RUNS):
            part = slice(int(runs[0]), int(runs[-1]) + 1)
            uniforms = uniform_draws(numbers.to(torch.int64)[:, None], keys[None, part])
            drawn = known[0], *draw_open_times(uniforms, *known, 0.0, laws)
            for column, values in zip(columns, drawn):
                column[:, part] = values
        self.is_over = False

    def restart(self, origin: float) -> None:
        """Count steps from ``origin`` on."""
        if self._clock != (0, origin):
            self._step.zero_()
            self._origin.fill_(origin)
            self._clock = (0, origin)
        self.is_over = False

    # ---- stepping ----------------------------------------------------------
    def compute(self, last: int) -> None:
        """Compute the steps up to but not including ``last``, or until the epidemic is over."""
        step, origin = self._clock
        windows_per_check = max(1, _ENTRIES_PER_CHECK // self.num_entries)
        windows = 0
        with torch.cuda.device(self.device):
            while step < last and not self.is_over:
                if self._captured is not None and last - step >= self._window_length:
                    self._captured.replay()
                    step += self._window_length
                else:
                    count = min(last - step, max(1, self._window_length))
                    for offset in range(count):
                        self._launch_step(offset)
                    self._step.add_(count)
                    step += count
                windows += 1
                if windows % windows_per_check == 0 and step < last:
                    self.is_over = not self._can_go_on()
        self._clock = (step, origin)

    def _can_go_on(self) -> bool:
        """Whether the present infections, left to run their course, would cause another one."""
        if bool(self._counter.any()):
            return True
        self._launch_step(0, in_the_end=True)
        return bool(self._counter[0])

    def _launch_step(self, offset: int, in_the_end: bool = False) -> None:
        """Launch the step ``offset`` steps ahead, or only see who would still be infected."""
        process, graph, kernels = self.process, self.graph, self._kernels
        clock = dict(
            counter_ptr=self._counter,
            step_ptr=self._step,
            origin_ptr=self._origin,
            step_offset=offset,
            time_step=process.time_step,
            beta=process.beta,
            mu=process.infectious_law[0],
            sigma=process.infectious_law[1],
            HAS_WEIGHTS=graph.has_weights,
            AGE_DEPENDENT=process.age_dependent,
        )
        self._launch(
            kernels._fixed_step_commit_kernel,
            (self._programs(self.num_entries),),
            infected_at_ptr=self.infected_at,
            latent_ptr=self.latent,
            infectious_ptr=self.infectious,
            window_ptr=self._window,
            dose_ptr=self._dose,
            num_entries=self.num_entries,
            IN_THE_END=in_the_end,
            BLOCK_SIZE=_BLOCK,
            **clock,
        )
        edges = dict(
            row_ptr=graph.row_ptr,
            source_ptr=graph.col_ind,
            weight_ptr=graph.weights_storage,
            window_ptr=self._window,
            threshold_ptr=self.threshold,
            infected_at_ptr=self.infected_at,
            list_ptr=self._list,
            num_runs=self.num_runs,
            rate_unit=process.rate_unit,
            rate_scale=1.0 / process.rate_unit,
            **clock,
        )
        cdiv = kernels.triton.cdiv
        for first_node, num_nodes, nodes, lanes, runs in self._tiles:
            # A hub on the list would keep all nodes of its block waiting.
            then = "list" if self._listed and nodes > 1 else "solve"
            if in_the_end:
                then = "count"
            self._launch(
                kernels._fixed_step_screen_kernel,
                (cdiv(num_nodes, nodes), cdiv(self.num_runs, runs)),
                dose_ptr=self._dose,
                first_node=first_node,
                num_nodes=num_nodes,
                THEN=then,
                NODES=nodes,
                EDGES=lanes,
                RUNS=runs,
                **edges,
            )
        if self._listed and not in_the_end:
            self._launch(
                kernels._fixed_step_solve_kernel,
                (min(cdiv(self.num_entries, _LIST_BLOCK), _LIST_PROGRAMS),),
                ENTRIES=_LIST_BLOCK,
                EDGES=8,
                **edges,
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
                times_ptr=times.to(self.device, torch.float32),
                reached_ptr=counts,
                num_nodes=self.num_nodes,
                num_runs=self.num_runs,
                num_times=num_times,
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
