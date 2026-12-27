"""SEIR engines that advance in equal time steps and store event times.

The adaptive renewal engines ask every node in every step whether it changes state.
These engines draw what is random about a node once: a latent period, an infectious
period, and an Exp(1) threshold. A susceptible node is infected when the infectious
dose it has received reaches its threshold (Sellke's construction), and from then on
its event times are known.

One step from ``t`` to ``t + h``:

1. A source's dose so far follows from its event times: ``beta`` times its infectious
   time, or ``beta`` times its cumulative I-to-R hazard for age-dependent transmission.
   Sum it over incoming edges at ``t``, ``t + h/3``, ``t + 2h/3``, and ``t + h``.
2. Infect the susceptible nodes whose sum reaches their threshold by ``t + h``, at the
   time given by linear interpolation between the four sums.

A node infected in one step acts as a source from the next, including the dose it has
put out by then. No dose is lost, so apart from rounding, which nodes are ever infected
does not depend on ``h``. Event times carry an error that falls roughly with ``h**2``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..core.graph import GraphCSR, as_csr
from ..core.host_rng import (
    FIXED_STEP_DOMAIN,
    INITIAL_CONDITION_DOMAIN,
    STREAM_STRIDE,
    _splitmix_uniform_,
    feistel_widths,
    normalize_seed,
    offset_seed,
    project_seed,
    random_nodes,
    signed_int64,
    splitmix64_word,
)
from ..core.reference import reference_influence_infectivity_csr
from ..utils import (
    validate_compartment,
    validate_fp32_control,
    validate_initial_tensors,
    validate_population_count,
)

# Event times are fp32. After this many steps they still resolve 1/32 of a step.
_MAX_STEPS = 1 << 18
# Nodes per program in the kernels that draw and seed.
_SETUP_BLOCK = 1024


def default_time_step(model, graph: GraphCSR) -> float:
    """The step taken when none is given, rounded down to a power of two.

    It is the smallest of three times:

    - a quarter of the median latent period;
    - the median infectious period;
    - the geometric mean of the median latent period and the average time between the
      infections that one source causes while all its neighbors are susceptible. It
      matters when transmission is much faster than the latent period.

    It is never below 1/256 of the median latent period. A power of two makes every step
    boundary exact in fp32.
    """
    latent, infectious = float(model.median_ei), float(model.median_ir)
    contacts = float(
        graph.weights_storage.sum(dtype=torch.float64)
        if graph.has_weights
        else graph.num_edges
    )
    connected = int((graph.row_ptr[1:] > graph.row_ptr[:-1]).sum())
    infection_rate = float(model.beta) * contacts / max(1, connected)
    if model.transmission_mode == "age_dependent":
        # There, beta multiplies a hazard that integrates to one over a typical period.
        infection_rate /= infectious

    step = min(latent / 4.0, infectious)
    if infection_rate > 0.0:
        step = min(step, math.sqrt(latent / infection_rate))
    # The margin keeps rounding from halving a step that is a power of two already.
    return 2.0 ** math.floor(math.log2(max(step, latent / 256.0)) + 1e-6)


def _log_normal(uniform, mu: float, sigma: float) -> torch.Tensor:
    """Log-normal holding times, longest for the smallest uniform numbers."""
    return torch.exp(mu - sigma * torch.special.ndtri(uniform))


def _holding_times(uniform, age, mu: float, sigma: float) -> torch.Tensor:
    """Log-normal holding times, given that each has already lasted ``age``."""
    survival = torch.special.ndtr((mu - torch.log(age)) / sigma)
    tail = (uniform * survival).clamp_min(torch.finfo(uniform.dtype).tiny)
    return torch.maximum(_log_normal(tail, mu, sigma), age)


class RenewalEngineFixedStep:
    """SEIR in equal time steps, in plain PyTorch on any device.

    ``infected_at``, ``infectious_at``, and ``recovered_at`` hold the time at which
    each node enters E, I, and R. It may lie in the future, and is infinite until it is
    known. ``state`` and ``age`` are computed from these times on access, so writing to
    them has no effect: use :meth:`set_initial_state`.

    Two engines with the same seed and initial condition give every node the same
    threshold and holding times whatever their ``time_step``. Halving the step
    therefore shows the stepping error itself, without sampling noise.

    Args:
        graph: a :class:`GraphCSR` or an object exposing one as ``csr``.
        model: the exact, unmodified built-in ``SEIRModel``.
        device: device to run on.
        time_step: step length in the model's time unit. ``None`` takes
            :func:`default_time_step`.
        seed: base seed of the engine's private random streams.
    """

    #: Internal steps advanced by one call to :meth:`step`.
    steps_per_launch = 1

    def __init__(
        self,
        graph,
        model,
        device: str | torch.device = "cpu",
        time_step: float | None = None,
        seed: int = 12345,
    ):
        from ..config import supports_fused_renewal

        if not supports_fused_renewal(model):
            raise TypeError(
                f"{type(self).__name__} requires the exact, unmodified built-in "
                "SEIRModel; custom models need the adaptive reference engine"
            )
        self.model = model
        model.prepare(torch.device(device))
        self._beta = validate_fp32_control(
            "model.beta", float(model.beta), nonnegative=True
        )
        self._latent_law = (float(model._mu_ei), float(model._sig_ei))
        self._infectious_law = (float(model._mu_ir), float(model._sig_ir))
        self._age_dependent = model.transmission_mode == "age_dependent"

        self.graph = as_csr(graph, torch.device(device))
        self._graph_signature = self.graph._mutation_signature()
        self.device = self.graph.row_ptr.device
        self.num_nodes = self.graph.num_nodes
        if self.num_nodes <= 0:
            raise ValueError(f"{type(self).__name__} requires a non-empty graph")
        if time_step is None:
            time_step = default_time_step(model, self.graph)
        self._time_step = validate_fp32_control("time_step", time_step, positive=True)

        def per_node() -> torch.Tensor:
            return torch.empty(self.num_nodes, device=self.device, dtype=torch.float32)

        self.infected_at, self.infectious_at, self.recovered_at = (
            per_node() for _ in range(3)
        )
        self._threshold, self._latent, self._infectious = (per_node() for _ in range(3))

        self._seed = normalize_seed(seed)
        self.reset()

    # ---- clock and randomness ----------------------------------------------
    @property
    def time_step(self) -> float:
        """Length of one internal step."""
        return self._time_step

    @property
    def current_time(self) -> float:
        """Simulated time reached so far."""
        return self.total_steps * self._time_step

    def _clock(self) -> float:
        """Current time in fp32, computed as the kernels compute it."""
        return float(np.float32(self.total_steps) * np.float32(self._time_step))

    @property
    def seed(self) -> int:
        """Base seed of this engine's private random streams."""
        return self._seed

    def reset(self, episode: int | None = None) -> None:
        """Return to time zero with everyone susceptible.

        ``episode=k`` selects an independent random stream derived from the base seed;
        ``None`` and 0 both repeat the base stream.
        """
        self._use_streams(
            offset_seed(self._seed, 0 if episode is None else episode, name="episode")
        )
        self.total_steps = 0
        self._start_over()

    def reseed(self, seed: int) -> None:
        """Redraw everything that has not happened yet from the streams of ``seed``."""
        self._seed = normalize_seed(seed)
        self._use_streams(self._seed)
        self._draw_future()

    def _use_streams(self, seed: int) -> None:
        self._stream_seed = seed
        self._num_seeded = 0

    def _draw_key(self) -> int:
        """Key of the holding times and thresholds, as a signed 64-bit word.

        The step index keeps a redraw during a run apart from the draws at time zero.
        """
        seed = offset_seed(
            project_seed(self._stream_seed, FIXED_STEP_DOMAIN), self.total_steps
        )
        return signed_int64(splitmix64_word(seed))

    def _uniform_draws(self, nodes: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Uniform numbers for the threshold, latent, and infectious period of each node.

        They depend on the key, the node's number, and the purpose, and on nothing else.
        """
        if nodes is None:
            nodes = torch.arange(self.num_nodes, device=self.device)
        counter = nodes * STREAM_STRIDE + self._draw_key()
        return [
            _splitmix_uniform_(counter, torch.empty_like(counter, dtype=torch.float64))
            for _ in range(3)
        ]

    def _start_over(self) -> None:
        """Make everyone susceptible, with new random numbers."""
        for times in (self.infected_at, self.infectious_at, self.recovered_at):
            times.fill_(math.inf)
        threshold, latent, infectious = self._uniform_draws()
        self._threshold.copy_(-torch.log(threshold))
        self._latent.copy_(_log_normal(latent, *self._latent_law))
        self._infectious.copy_(_log_normal(infectious, *self._infectious_law))

    def _draw_future(self) -> None:
        """Draw whatever is still open for each node, given its past.

        A holding time under way is drawn given how long it has lasted. Thresholds have
        no memory, so a susceptible node gets a fresh one on top of the dose received.
        """
        now = self._clock()
        after = float(np.nextafter(np.float32(now), np.float32(np.inf)))
        exposed = (self.infected_at <= now) & (self.infectious_at > now)
        infectious = (self.infectious_at <= now) & (self.recovered_at > now)

        def lasted(pending: torch.Tensor, since: torch.Tensor) -> torch.Tensor:
            return torch.where(pending, now - since, 0.0).to(torch.float64)

        thresholds, latents, periods = self._uniform_draws()
        self._threshold.copy_(-torch.log(thresholds))
        self._latent.copy_(
            _holding_times(latents, lasted(exposed, self.infected_at), *self._latent_law)
        )
        self._infectious.copy_(
            _holding_times(
                periods, lasted(infectious, self.infectious_at), *self._infectious_law
            )
        )
        onset = (self.infected_at + self._latent).clamp_min(after)
        self.infectious_at.copy_(torch.where(exposed, onset, self.infectious_at))
        recovery = (self.infectious_at + self._infectious).clamp_min(after)
        self.recovered_at.copy_(
            torch.where(exposed | infectious, recovery, self.recovered_at)
        )
        dose = self._dose(now)
        if bool(dose.any()):
            self._threshold.add_(reference_influence_infectivity_csr(self.graph, dose))

    # ---- initial conditions ------------------------------------------------
    def seed_infection(self, num_infected: int, state: int | None = None) -> None:
        """Move ``num_infected`` random nodes into ``state``, by default Exposed.

        All other nodes keep their random numbers. Further calls take further nodes.
        """
        state = self.model.exposed if state is None else state
        state = validate_compartment(state, self.model.num_states)
        count = validate_population_count(num_infected, self.num_nodes)
        if self._num_seeded + count > self.num_nodes:
            raise ValueError(
                f"cannot seed {count} more nodes: {self._num_seeded} of {self.num_nodes} "
                "have been seeded already"
            )
        self._seed_nodes(self._num_seeded, count, state)
        self._num_seeded += count

    def _seed_nodes(self, first: int, count: int, state: int) -> None:
        """Move ``count`` nodes into ``state``, from entry ``first`` of the random order."""
        nodes = random_nodes(
            project_seed(self._stream_seed, INITIAL_CONDITION_DOMAIN),
            self.num_nodes,
            first,
            count,
            device=self.device,
        )
        if self.total_steps:  # These nodes may have used their holding times already.
            _, latent, infectious = self._uniform_draws(nodes)
            self._latent[nodes] = _log_normal(latent, *self._latent_law).float()
            self._infectious[nodes] = _log_normal(infectious, *self._infectious_law).float()
        now = torch.full((count,), self._clock(), device=self.device)
        never = torch.full_like(now, math.inf)
        onset = now + self._latent[nodes] if state == 1 else now
        recovery = onset + self._infectious[nodes] if state <= 2 else now
        self.infected_at[nodes] = now if state else never
        self.infectious_at[nodes] = onset if state else never
        self.recovered_at[nodes] = recovery if state else never

    def set_initial_state(self, initial_state, initial_age=None) -> None:
        """Set every node's compartment and, optionally, the time spent in it so far.

        A node set to I or R gets that same entry time for its earlier transitions.
        """
        state, age = validate_initial_tensors(
            initial_state,
            num_nodes=self.num_nodes,
            num_states=self.model.num_states,
            device=self.device,
            initial_age=initial_age,
        )
        entered = self._clock() - (torch.zeros_like(self._latent) if age is None else age)
        self.infected_at.copy_(torch.where(state >= 1, entered, math.inf))
        self.infectious_at.copy_(torch.where(state >= 2, entered, math.inf))
        self.recovered_at.copy_(torch.where(state >= 3, entered, math.inf))
        self._draw_future()

    # ---- stepping ----------------------------------------------------------
    def step(self) -> tuple[float, torch.Tensor]:
        """Advance ``steps_per_launch`` steps. Returns the elapsed time and the state."""
        self._advance(self.steps_per_launch)
        return self.steps_per_launch * self._time_step, self.state

    def simulate_until(self, target_time: float) -> None:
        """Advance to the first step boundary at or beyond ``target_time``."""
        remaining = (target_time - self.current_time) / self._time_step
        # The margin keeps rounding from adding a step to an exact number of steps.
        self._advance(max(0, math.ceil(remaining - 1e-9)))

    def _advance(self, steps: int) -> None:
        self.graph._assert_unchanged(self._graph_signature, owner=type(self).__name__)
        if self.total_steps + steps > _MAX_STEPS:
            raise OverflowError(
                f"fixed stepping stops at {_MAX_STEPS} steps, where fp32 event times "
                "become too coarse; use a longer time_step"
            )
        self._launch(steps)
        self.total_steps += steps

    def _launch(self, steps: int) -> None:
        """Run ``steps`` internal steps from the current time."""
        for step in range(self.total_steps, self.total_steps + steps):
            self._infect(step)

    def _infect(self, step: int) -> None:
        """Find who is infected during internal step ``step``, and when."""
        length = np.float32(self._time_step)
        start, stop = np.float32(step) * length, np.float32(step + 1) * length
        third = length / np.float32(3)
        bounds = [float(start + piece * third) for piece in range(3)] + [float(stop)]

        received = reference_influence_infectivity_csr(self.graph, self._dose(bounds[3]))
        reached = torch.isinf(self.infected_at) & (received >= self._threshold)
        nodes = reached.nonzero().squeeze(1)
        if nodes.numel() == 0:
            return
        thirds = self._interpolate(
            self._threshold[nodes], self._received_by(nodes, bounds)
        )
        # Strictly after the start, so that a count taken there stays valid.
        earliest = start + max(length * np.float32(2**-12), start * np.float32(2**-22))
        moment = (bounds[0] + float(third) * thirds).clamp(float(earliest), bounds[3])

        self.infected_at[nodes] = moment
        self.infectious_at[nodes] = moment + self._latent[nodes]
        self.recovered_at[nodes] = self.infectious_at[nodes] + self._infectious[nodes]

    @staticmethod
    def _interpolate(threshold: torch.Tensor, received: torch.Tensor) -> torch.Tensor:
        """When the dose reaches ``threshold``, in thirds of a step after its start.

        ``received`` holds the dose at the four bounds of the step. A result of zero or
        less means that the threshold had been reached by the start: the dose came from
        a node both infected and already infectious within the previous step.
        """
        below = received < threshold[:, None]
        lower = torch.where(below, received, 0.0).amax(1)
        upper = torch.where(below, math.inf, received).amin(1)
        return below.sum(1) - 1 + (threshold - lower) / (upper - lower)

    def _dose(self, when: float, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """Dose put out by ``when`` by each node, or by each of ``nodes``."""
        begin, end = self.infectious_at, self.recovered_at
        if nodes is not None:
            begin, end = begin[nodes], end[nodes]
        dose = (end.clamp(max=when) - begin).clamp_(min=0.0)
        if self._age_dependent:
            mu, sigma = self._infectious_law
            dose = -torch.special.log_ndtr((mu - torch.log(dose)) / sigma)
        return dose.mul_(self._beta)

    def _received_by(self, nodes: torch.Tensor, times: list[float]) -> torch.Tensor:
        """Dose received by each of ``nodes`` by each of ``times``."""
        first = self.graph.row_ptr[nodes].to(torch.int64)
        degree = self.graph.row_ptr[nodes + 1] - first
        row = torch.repeat_interleave(torch.arange(nodes.numel(), device=self.device), degree)
        before = torch.cumsum(degree, 0) - degree
        edges = (first - before)[row] + torch.arange(row.numel(), device=self.device)
        sources = self.graph.col_ind[edges].to(torch.int64)
        dose = torch.stack([self._dose(when, sources) for when in times], dim=1)
        if self.graph.has_weights:
            dose *= self.graph.weights_storage[edges, None]
        return dose.new_zeros(nodes.numel(), len(times)).index_add_(0, row, dose)

    # ---- observables -------------------------------------------------------
    @property
    def state(self) -> torch.Tensor:
        """Current compartment of every node, computed from the event times."""
        now = self._clock()
        return (
            (self.infected_at <= now).to(torch.int32)
            + (self.infectious_at <= now)
            + (self.recovered_at <= now)
        )

    @property
    def age(self) -> torch.Tensor:
        """Time spent in the current compartment; since time zero for susceptibles."""
        now = self._clock()
        entered = torch.zeros_like(self.infected_at)
        for times in (self.infected_at, self.infectious_at, self.recovered_at):
            entered = torch.where(times <= now, times, entered)
        return now - entered

    def count_by_state(self) -> torch.Tensor:
        """Current number of nodes in S, E, I, and R."""
        now = self._clock()
        reached = [
            (times <= now).sum()
            for times in (self.infected_at, self.infectious_at, self.recovered_at)
        ]
        return self._compartments(torch.stack(reached)[None])[0]

    def counts_at(self, times) -> torch.Tensor:
        """Numbers in S, E, I, and R at each of ``times``, one row per time.

        Event times are kept, so ``times`` may lie anywhere between zero and
        ``current_time``, in any order, and need not fall on step boundaries.
        """
        times = torch.as_tensor(times, dtype=torch.float64, device=self.device).reshape(-1)
        if not bool(((times >= 0.0) & (times <= self.current_time)).all()):
            raise ValueError(f"times must be between 0 and {self.current_time}")
        grid, order = torch.sort(times.to(torch.float32).clamp_(max=self._clock()))
        reached = []
        for events in (self.infected_at, self.infectious_at, self.recovered_at):
            first = torch.bucketize(events, grid)
            count = torch.bincount(first, minlength=grid.numel() + 1)
            reached.append(count.cumsum(0)[:-1])
        rows = self._compartments(torch.stack(reached, dim=1))
        return torch.empty_like(rows).index_copy_(0, order, rows)

    def _compartments(self, reached: torch.Tensor) -> torch.Tensor:
        """Turn counts of nodes past each transition into counts per compartment."""
        infected, infectious, recovered = reached.unbind(1)
        return torch.stack(
            (
                self.num_nodes - infected,
                infected - infectious,
                infectious - recovered,
                recovered,
            ),
            dim=1,
        )

    def count_infected(self) -> int:
        """Current number of infectious nodes."""
        return int(self.count_by_state()[self.model.infected])


class RenewalEngineFixedStepFused(RenewalEngineFixedStep):
    """:class:`RenewalEngineFixedStep` on CUDA, with two Triton kernels per step.

    Args:
        csr_strategy: ``"thread"`` reads one edge per node at a time, ``"warp"`` 32.
            ``"auto"`` takes ``"warp"`` if the largest in-degree is well above the mean.
        use_cuda_graph: replay captured windows of ``steps_per_launch`` steps instead
            of launching every step from Python. The result is the same.
        steps_per_launch: steps per captured window.

    See :class:`RenewalEngineFixedStep` for the other arguments.
    """

    _draw_inputs = None

    def __init__(
        self,
        graph,
        model,
        device: str | torch.device = "cuda",
        time_step: float | None = None,
        seed: int = 12345,
        csr_strategy: str = "auto",
        use_cuda_graph: bool = False,
        steps_per_launch: int = 10,
    ):
        from ..core import flash_fixed_step_kernel as kernels
        from .renewal_fused import _auto_csr_strategy

        if not kernels._HAS_TRITON:
            raise RuntimeError(
                f"Triton is required for {type(self).__name__}. Install the GPU extra "
                "with `pip install flashspread[gpu]` on a CUDA machine."
            )
        if csr_strategy not in ("auto", "thread", "warp"):
            raise ValueError(
                f"csr_strategy must be 'auto', 'thread', or 'warp', got {csr_strategy!r}"
            )
        if use_cuda_graph and steps_per_launch <= 0:
            raise ValueError("steps_per_launch must be positive")
        self._kernels = kernels
        super().__init__(graph, model, device=device, time_step=time_step, seed=seed)

        if csr_strategy == "auto":
            by_degree = _auto_csr_strategy(self.graph.row_ptr, self.num_nodes)
            csr_strategy = "thread" if by_degree == "thread" else "warp"
        self.csr_strategy = csr_strategy
        self._doses = torch.empty((self.num_nodes, 4), device=self.device)
        self._first_step = torch.zeros(1, device=self.device, dtype=torch.int64)
        self._window = None
        with torch.cuda.device(self.device):
            # Compile now. Nobody is infected yet, so this step changes nothing.
            self._launch_kernels(0)
            if use_cuda_graph:
                window = torch.cuda.CUDAGraph()
                with torch.cuda.graph(window):
                    for offset in range(steps_per_launch):
                        self._launch_kernels(offset)
                self._window, self.steps_per_launch = window, steps_per_launch

    def _start_over(self) -> None:
        if self._draw_inputs is None:
            laws = torch.tensor([*self._latent_law, *self._infectious_law], dtype=torch.float64)
            table = torch.tensor(self._kernels.NDTRI_TABLE, dtype=torch.float64)
            self._draw_inputs = laws.to(self.device), table.to(self.device)
        with torch.cuda.device(self.device):
            self._kernels._fixed_step_draw_kernel[(self._programs(self.num_nodes),)](
                threshold_ptr=self._threshold,
                latent_ptr=self._latent,
                infectious_ptr=self._infectious,
                infected_at_ptr=self.infected_at,
                infectious_at_ptr=self.infectious_at,
                recovered_at_ptr=self.recovered_at,
                key_ptr=torch.tensor([self._draw_key()], device=self.device),
                laws_ptr=self._draw_inputs[0],
                ndtri_table_ptr=self._draw_inputs[1],
                N=self.num_nodes,
                BLOCK_SIZE=_SETUP_BLOCK,
                enable_fp_fusion=True,
            )

    def _seed_nodes(self, first: int, count: int, state: int) -> None:
        if self.total_steps or not count:
            return super()._seed_nodes(first, count, state)
        key = signed_int64(project_seed(self._stream_seed, INITIAL_CONDITION_DOMAIN))
        low_bits, high_bits = feistel_widths(self.num_nodes)
        with torch.cuda.device(self.device):
            self._kernels._fixed_step_seed_kernel[(self._programs(count),)](
                latent_ptr=self._latent,
                infectious_ptr=self._infectious,
                infected_at_ptr=self.infected_at,
                infectious_at_ptr=self.infectious_at,
                recovered_at_ptr=self.recovered_at,
                order_key_ptr=torch.tensor([key], device=self.device),
                first=first,
                count=count,
                state=state,
                num_nodes=self.num_nodes,
                low_bits=low_bits,
                high_bits=high_bits,
                BLOCK_SIZE=_SETUP_BLOCK,
                enable_fp_fusion=True,
            )

    def _programs(self, size: int) -> int:
        return self._kernels.triton.cdiv(size, _SETUP_BLOCK)

    def _launch(self, steps: int) -> None:
        step, end = self.total_steps, self.total_steps + steps
        with torch.cuda.device(self.device):
            while step < end:
                self._first_step.fill_(step)
                if self._window is not None and end - step >= self.steps_per_launch:
                    self._window.replay()
                    step += self.steps_per_launch
                else:
                    self._launch_kernels(0)
                    step += 1

    def _launch_kernels(self, offset: int) -> None:
        """Run the internal step ``offset`` steps after ``_first_step``."""
        cdiv = self._kernels.triton.cdiv
        self._kernels._fixed_step_dose_kernel[(cdiv(self.num_nodes, 128),)](
            infectious_at_ptr=self.infectious_at,
            recovered_at_ptr=self.recovered_at,
            dose_ptr=self._doses,
            first_step_ptr=self._first_step,
            step_offset=offset,
            time_step=self._time_step,
            beta=self._beta,
            mu=self._infectious_law[0],
            sigma=self._infectious_law[1],
            N=self.num_nodes,
            AGE_DEPENDENT=self._age_dependent,
            BLOCK_SIZE=128,
            enable_fp_fusion=True,
        )
        nodes, lanes = (128, 1) if self.csr_strategy == "thread" else (8, 32)
        self._kernels._fixed_step_expose_kernel[(cdiv(self.num_nodes, nodes),)](
            row_ptr_ptr=self.graph.row_ptr,
            col_ind_ptr=self.graph.col_ind,
            weights_ptr=self.graph.weights_storage,
            dose_ptr=self._doses,
            threshold_ptr=self._threshold,
            latent_ptr=self._latent,
            infectious_ptr=self._infectious,
            infected_at_ptr=self.infected_at,
            infectious_at_ptr=self.infectious_at,
            recovered_at_ptr=self.recovered_at,
            first_step_ptr=self._first_step,
            step_offset=offset,
            time_step=self._time_step,
            N=self.num_nodes,
            HAS_WEIGHTS=self.graph.has_weights,
            NODES_PER_BLOCK=nodes,
            LANES_PER_NODE=lanes,
            enable_fp_fusion=True,
        )
