"""SEIR engines that advance in equal time steps and know when every event happens.

The adaptive renewal engines ask every node in every step whether it changes state. These
engines draw what is random about a node once: a latent period, an infectious period, and
an Exp(1) threshold. A susceptible node is infected when the infectious dose it has received
reaches its threshold (Sellke's construction). From then on its event times are known.

One step from ``start`` to ``stop`` has three parts:

1. *Commit*, per node: work out from when to when the nodes infected lately are infectious,
   and the dose that each source has put out by ``stop``.
2. *Screen*, over the edges: add up the doses of each susceptible node's sources. If the sum
   reaches the node's threshold, the node is infected in this step.
3. *Solve*, for these nodes only: find the time at which the dose reaches the threshold.

A node infected in this step may turn infectious before ``stop``, too late for the others to
see it. The next step therefore looks back. It counts the dose that was missed, and solves
again for the nodes infected in this step whose sources have changed. Only a chain of two
such nodes within one step leaves an error in time. No dose is ever lost, so which nodes are
infected in the end does not depend on the step.

Results become final one step later. The engine keeps one step ahead of its clock, and what
it returns never changes afterwards.

**Without a latent period**, as in SIR, infections chain within a step. A step is then repeated
until no infection time changes by more than the solver's tolerance, which gives the exact
solution whatever the step.

**Beyond a constant rate.** If ``beta`` changes over time, the dose of a source is a difference
of the integral of ``beta``, which :class:`Transmission` looks up. Isolation ends the time that a
source sheds. A vaccination stops the steps at its time, subtracts from each threshold the dose
received so far, changes what is left, and starts the steps anew.

**Waning immunity.** When the immunity of a node ends, :meth:`_renew` adds the dose of its last
infection to what it has put out before, and draws new random numbers. The node's threshold
then counts from the dose that it had received by that time, its ``_base``. The infection before
is forgotten, so nodes have to be counted while a run advances, which :meth:`counts_during` does.

**Layers.** If a graph has several kinds of contacts with rates of their own, a source has a
window and a dose for each. They are stored one after the other, and ``_columns`` holds the
number ``source * layers + layer`` for each edge.

**Arithmetic.** The dose along each edge is rounded to a multiple of ``2**-22``. Doses are
then summed as integers, so the order of the edges does not matter. Everything else is made
of single fp32 operations rounded as IEEE 754 prescribes. For constant transmission, every
traversal, node order, and device therefore turns the same random numbers into the same bits.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..core.graph import GraphCSR, LayeredGraph, as_csr
from ..core.host_rng import (
    FIXED_STEP_DOMAIN,
    INITIAL_CONDITION_DOMAIN,
    SPLITMIX_INCREMENT,
    STREAM_STRIDE,
    _mix64,
    _splitmix_uniform_,
    normalize_seed,
    offset_seed,
    project_seed,
    random_nodes,
    signed_int64,
    splitmix64_word,
)
from ..models.hazards import lognormal_hazard_stable
from ..models.holding_times import Fixed, LogNormal
from ..models.policies import Isolation, Schedule, Vaccination
from ..utils import (
    validate_compartment,
    validate_fp32_control,
    validate_initial_tensors,
    validate_population_count,
)
from ._transmission import Transmission

# Event times are fp32. After this many steps they still resolve 1/32 of a step.
_MAX_STEPS = 1 << 18
#: Integer steps per unit of dose.
DOSE_UNITS = 2.0**22
#: A single edge never needs to count for more: no threshold exceeds 37.
MAX_DOSE = 256.0
#: Rounds of Newton's method and bisection, more than any solution takes.
MAX_ROUNDS = 24
#: Most passes over a step that is repeated. A pass settles at least the next infection of
#: each chain, and chains within a step are short.
MAX_PASSES = 64
#: Most layers of contacts.
MAX_LAYERS = 8
#: If immunity wanes, doses are counted anew after this many steps, so that they stay small.
STEPS_PER_COUNT = 512
#: The largest dose along an edge that sources may have put out by then.
MAX_PAST_DOSE = 200.0
#: Threshold of nodes that cannot be infected.
NEVER = 2**31 - 1


def default_time_step(model) -> float:
    """The step taken when none is given: a short latent period, rounded down to a power of two.

    Without a latent period, the step only decides how much work there is. It is then a
    quarter of the median infectious period.

    One latent period in seven is shorter than the time chosen, the 15% quantile. Errors come
    only from nodes that are infected and turn infectious within a step or two, so neither the
    infectious period nor the transmission rate matters. A power of two makes the ends of all
    steps exact in fp32.
    """
    length = model.latent.quantile(0.15) or model.infectious.quantile(0.5) / 4.0
    if model.immunity is not None:  # A step should not hold more than one infection of a node.
        length = min(length, model.immunity.quantile(0.15) / 2.0)
    # The margin keeps rounding from halving a step that is a power of two already.
    return 2.0 ** math.floor(math.log2(length) + 1e-6)


def stream_keys(seed: int, episode: int = 0, redraw: int = 0) -> tuple[int, int]:
    """Keys of a run's thresholds and holding times and of its random node order.

    ``redraw`` counts the changes made during the run. Draws made then have keys of their
    own, even if the seed is the same.
    """
    stream = offset_seed(seed, episode, name="episode")
    draws = splitmix64_word(offset_seed(project_seed(stream, FIXED_STEP_DOMAIN), redraw))
    return signed_int64(draws), signed_int64(project_seed(stream, INITIAL_CONDITION_DOMAIN))


def uniform_draws(nodes: torch.Tensor, key) -> list[torch.Tensor]:
    """Uniform numbers for the threshold, latent, and infectious period of each node.

    They depend on the key, the node's number, and the purpose, and on nothing else.
    ``nodes`` and ``key`` may be tensors of any shapes that fit together.
    """
    counter = nodes * STREAM_STRIDE + key
    return [
        _splitmix_uniform_(counter, torch.empty_like(counter, dtype=torch.float64))
        for _ in range(3)
    ]


def policy_uniform(nodes: torch.Tensor, key, index: int) -> torch.Tensor:
    """Uniform number of each node for the model's intervention number ``index``."""
    counter = nodes * STREAM_STRIDE + key + signed_int64((3 + index) * SPLITMIX_INCREMENT)
    return _splitmix_uniform_(counter, torch.empty_like(counter, dtype=torch.float64))


def immunity_uniform(nodes: torch.Tensor, key) -> torch.Tensor:
    """Uniform number of each node for how long immunity lasts after its first infection."""
    return policy_uniform(nodes, key, -4)


def renewed_uniforms(nodes: torch.Tensor, key, number: torch.Tensor) -> list[torch.Tensor]:
    """Uniform numbers for an infection after the first, whose ``number`` is one or more.

    In the order threshold, latent period, infectious period, and immunity.
    """
    key = _mix64(key + number.to(torch.int64) * SPLITMIX_INCREMENT)
    return [*uniform_draws(nodes, key), immunity_uniform(nodes, key)]


def vaccinated_thresholds(threshold, uniform, policy: Vaccination, chosen=None):
    """What is left of each threshold after a vaccination, given what was left before.

    Nodes with a threshold of zero have been infected, and nothing helps them any more.
    """
    if policy.leaky and policy.efficacy < 1.0:
        taken = uniform < policy.share
        after = torch.ceil(threshold.double() / (1.0 - policy.efficacy)).clamp_max(NEVER)
    else:
        taken = uniform < policy.share * policy.efficacy
        after = torch.full_like(uniform, NEVER)
    taken &= threshold > 0
    if chosen is not None:
        taken &= chosen
    return torch.where(taken, after, threshold.double()).to(torch.int32)


def _thresholds(uniform: torch.Tensor) -> torch.Tensor:
    """Exp(1) thresholds in units of dose."""
    return torch.ceil(-torch.log(uniform) * DOSE_UNITS).to(torch.int32)


def draw_open_times(uniforms, infected_at, *lasting, now: float, laws):
    """Draw whatever is still open for each node, given its past.

    ``lasting`` holds how long the nodes stay in E, in I, and if immunity wanes, in R. A
    holding time under way is drawn given how long it has lasted, and one that is over
    stays. Thresholds have no memory, so a susceptible node gets a fresh one. Returns the
    thresholds, and then the same as ``lasting``.
    """
    after = float(np.nextafter(np.float32(now), np.float32(np.inf)))

    def redraw(lasts, since, uniform, law) -> torch.Tensor:
        over = since + lasts <= now
        underway = (since <= now) & ~over
        since = since.double()
        fresh = _holding_times(uniform, torch.where(underway, now - since, 0.0), law).float()
        # In fp32 too, what is still open ends after the present.
        shortest = (after - since).float()
        shortest = torch.nextafter(shortest, torch.full_like(shortest, math.inf))
        fresh = torch.where(underway, torch.maximum(fresh, shortest), fresh)
        return torch.where(over, lasts, fresh)

    threshold = _thresholds(uniforms[0])
    threshold.masked_fill_(torch.isfinite(infected_at), 0)
    drawn, since = [threshold], infected_at
    for lasts, uniform, law in zip(lasting, uniforms[1:], laws):
        drawn.append(redraw(lasts, since, uniform, law))
        since = since + lasts
    return drawn


def initial_times(state: torch.Tensor, age: torch.Tensor, now: float):
    """When each node was infected, and how long it stays in E, I, and R, as far as is known.

    A node in I or R gets the same entry time for its earlier transitions. A holding time
    that is not over yet is infinite; :func:`draw_open_times` fills it in.
    """
    infected_at = torch.where(state >= 1, now - age, math.inf)
    latent = torch.where(state >= 2, 0.0, math.inf).to(infected_at)
    infectious = torch.where(state >= 3, 0.0, math.inf).to(infected_at)
    return infected_at, latent, infectious, torch.full_like(infectious, math.inf)


def _holding_times(uniform, age, law) -> torch.Tensor:
    """Holding times, given that each has already lasted ``age``."""
    tail = (uniform * law.survival(age)).clamp_min(torch.finfo(uniform.dtype).tiny)
    return torch.maximum(law.draw(tail), age)


def _to_units(dose: torch.Tensor) -> torch.Tensor:
    """Round fp32 doses to integers."""
    return torch.floor(dose.clamp(0.0, MAX_DOSE) * DOSE_UNITS + 0.5).to(torch.int64)


class RenewalEngineFixedStep:
    """SEIR in equal time steps, in plain PyTorch on any device.

    ``infected_at``, ``infectious_at``, and ``recovered_at`` give the time at which each node
    enters E, I, and R. They are infinite for nodes not infected so far, and otherwise may lie
    in the future. All results are computed on access, so writing to them has no effect: use
    :meth:`set_initial_state`.

    Two engines with the same seed and initial condition give every node the same threshold
    and holding times whatever their ``time_step``. Halving the step therefore shows the
    stepping error itself, without sampling noise.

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

    # The GPU engine may store nodes in another order. These are then the number of the node
    # at each place, and the place of each node. Everything with a leading underscore is in
    # the order of places, and all results are in the order of numbers.
    _numbers = _places = None

    def __init__(
        self,
        graph,
        model,
        device: str | torch.device = "cpu",
        time_step: float | None = None,
        seed: int = 12345,
    ):
        from ..config import as_fixed_step_model

        self.model = model
        model = as_fixed_step_model(model)
        if model is None:
            raise TypeError(
                f"{type(self).__name__} requires the exact, unmodified built-in SEIRModel "
                "or SIRModel; custom models need the adaptive reference engine"
            )
        # An SIR model has no compartment E. Its three are the numbers 0, 2, and 3 in here.
        self._compartment = (0, 2, 3) if self.model.num_states == 3 else (0, 1, 2, 3)
        self._laws = [model.latent, model.infectious]
        self._wanes = model.immunity is not None
        if self._wanes:
            self._laws.append(model.immunity)
        self._repeats = model.latent == Fixed(0.0)
        self._age_dependent = model.transmission_mode == "age_dependent"
        if self._age_dependent and (
            isinstance(model.beta, (Schedule, dict))
            or not isinstance(model.infectious, LogNormal)
            or self._wanes
        ):
            raise ValueError(
                "age-dependent transmission needs a constant beta, a log-normal infectious "
                "period, and lasting immunity"
            )
        self._plans = [
            (index, policy)
            for index, policy in enumerate(model.interventions)
            if isinstance(policy, Vaccination)
        ]
        self._plans.sort(key=lambda plan: plan[1].time)
        self._isolation = next(
            (plan for plan in enumerate(model.interventions) if isinstance(plan[1], Isolation)),
            None,
        )

        self.graph = as_csr(graph, torch.device(device))
        self._graph_signature = self.graph._mutation_signature()
        self.device = self.graph.row_ptr.device
        self.num_nodes = self.graph.num_nodes
        if self.num_nodes <= 0:
            raise ValueError(f"{type(self).__name__} requires a non-empty graph")
        self._transmission = Transmission(self._set_layers(graph, model.beta), self.device)
        if time_step is None:
            time_step = default_time_step(model)
        self._time_step = validate_fp32_control("time_step", time_step, positive=True)
        self._length = _fp32(self._time_step)
        self._rate_unit = self._largest_rate()
        self._seed = normalize_seed(seed)
        self._allocate()
        self.reset()

    def _set_layers(self, graph, beta) -> list:
        """Work out which layer each edge belongs to. Returns the rate of each layer."""
        self._layer = None
        names = list(beta) if isinstance(beta, dict) else [None]
        rates = [beta]
        if isinstance(beta, dict):
            if not isinstance(graph, LayeredGraph) or set(names) != set(graph.names):
                raise ValueError(
                    f"beta names the layers {names}, so the graph needs exactly these layers"
                )
            names, rates = graph.names, [beta[name] for name in graph.names]
            if len(names) > 1:
                self._layer = graph.layer.to(self.device)
        if len(names) > MAX_LAYERS:
            raise ValueError(f"beta can have at most {MAX_LAYERS} layers, got {len(names)}")
        if self.num_nodes * len(names) > 2**30:
            raise OverflowError("too many nodes times layers for int32 numbers")
        chosen = self._isolation[1].layers if self._isolation else None
        if chosen is not None and not set(chosen) <= set(names):
            raise ValueError(f"isolation names the layers {list(chosen)}, but beta {names}")
        #: Whether isolation ends transmission, for each layer.
        self._isolating = [chosen is None or name in chosen for name in names]
        for rate in rates:
            if not isinstance(rate, Schedule):
                validate_fp32_control("model.beta", float(rate), nonnegative=True)
        return rates

    def _allocate(self) -> None:
        """Make room for what is stored about each node."""
        self._contacts = self.graph
        self._columns = self.graph.col_ind
        if self._layer is not None:
            self._columns = self._columns * self._transmission.layers + self._layer

        def per_node(dtype=torch.float32) -> torch.Tensor:
            return torch.empty(self.num_nodes, device=self.device, dtype=dtype)

        self._infected_at, self._latent, self._infectious = (per_node() for _ in range(3))
        # In units of dose. Zero marks nodes whose infection must not be solved again.
        self._threshold = per_node(dtype=torch.int32)
        # Time between turning infectious and isolation, infinite for those who do not isolate.
        self._isolated = per_node() if self._isolation else None
        self._window = None
        if self._wanes:
            self._immune = per_node()
            # When each node became susceptible again, the dose it had received by then, and
            # how often it did.
            self._since = per_node()
            self._base = per_node(dtype=torch.int64)
            self._renewals = per_node(dtype=torch.int32)

    def _largest_rate(self) -> float:
        """A power of two that no single edge's transmission rate exceeds."""
        rate = self._transmission.largest
        if self.graph.has_weights and self.graph.num_edges:
            rate *= float(self.graph.weights_storage.max())
        if self._age_dependent:
            mu, sigma = self._laws[1].mu, self._laws[1].sigma
            ages = torch.exp(mu + sigma * torch.linspace(-8.0, 8.0, 4001, dtype=torch.float64))
            rate *= 1.01 * float(lognormal_hazard_stable(ages, mu, sigma).max())
        return 2.0 ** math.ceil(math.log2(rate)) if rate > 0.0 else 1.0

    # ---- clock and randomness ----------------------------------------------
    @property
    def time_step(self) -> float:
        """Length of one internal step."""
        return self._time_step

    @property
    def current_time(self) -> float:
        """Simulated time reached so far."""
        return self._now

    def _clock(self) -> float:
        """Current time in fp32, to compare with event times."""
        return _fp32(self._now)

    @property
    def seed(self) -> int:
        """Base seed of this engine's private random streams."""
        return self._seed

    def reset(self, episode: int | None = None) -> None:
        """Return to time zero with everyone susceptible.

        ``episode=k`` selects an independent random stream derived from the base seed;
        ``None`` and 0 both repeat the base stream.
        """
        self._now = 0.0
        self._episode = 0 if episode is None else episode
        self._stream, self._num_redraws, self._num_seeded = self._seed, 0, 0
        self._pending = list(self._plans)
        #: Internal steps taken so far, including the one ahead of the clock.
        self.total_steps = 0
        self._start_over()
        self._draw_isolation()
        self._restart()

    def reseed(self, seed: int) -> None:
        """Redraw everything that has not happened yet from the streams of ``seed``."""
        self._seed = normalize_seed(seed)
        self._stream, self._episode, self._num_seeded = self._seed, 0, 0
        self._interrupt()
        self._draw_future()
        if self._now == 0.0:
            self._draw_isolation()
        self._restart()

    def _keys(self) -> tuple[int, int]:
        return stream_keys(self._stream, self._episode, self._num_redraws)

    def _node_numbers(self) -> torch.Tensor:
        """The number of the node at each place."""
        if self._numbers is None:
            return torch.arange(self.num_nodes, device=self.device)
        return self._numbers.to(torch.int64)

    def _uniform_draws(self, nodes: torch.Tensor | None = None) -> list[torch.Tensor]:
        nodes = self._node_numbers() if nodes is None else nodes
        return uniform_draws(nodes, self._keys()[0])

    def _policy_uniform(self, index: int) -> torch.Tensor:
        """What decides whether a node takes part in an intervention, in every run alike."""
        key = stream_keys(self._stream, self._episode)[0]
        return policy_uniform(self._node_numbers(), key, index)

    def _draw_isolation(self) -> None:
        if self._isolation:
            index, policy = self._isolation
            isolates = self._policy_uniform(index) < policy.share
            self._isolated.copy_(torch.where(isolates, policy.after, math.inf))

    def _start_over(self) -> None:
        """Make everyone susceptible, with new random numbers."""
        self._infected_at.fill_(math.inf)
        threshold, latent, infectious = self._uniform_draws()
        self._threshold.copy_(_thresholds(threshold))
        self._latent.copy_(self._laws[0].draw(latent))
        self._infectious.copy_(self._laws[1].draw(infectious))
        if self._wanes:
            uniform = immunity_uniform(self._node_numbers(), self._keys()[0])
            self._immune.copy_(self._laws[2].draw(uniform))
            self._forget_renewals()

    def _forget_renewals(self) -> None:
        for values in (self._since, self._base, self._renewals):
            values.zero_()

    def _lasting(self) -> list[torch.Tensor]:
        """How long each node stays in E, in I, and if immunity wanes, in R."""
        return [self._latent, self._infectious] + ([self._immune] if self._wanes else [])

    def _draw_future(self) -> None:
        """Draw whatever has not happened yet, given each node's past."""
        uniforms = self._uniform_draws()
        if self._wanes:
            uniforms.append(immunity_uniform(self._node_numbers(), self._keys()[0]))
        drawn = draw_open_times(
            uniforms, self._infected_at, *self._lasting(), now=self._clock(), laws=self._laws
        )
        for times, values in zip([self._threshold, *self._lasting()], drawn):
            times.copy_(values)

    # ---- initial conditions ------------------------------------------------
    def seed_infection(self, num_infected: int, state: int | None = None) -> None:
        """Move ``num_infected`` random nodes into ``state``, by default the one after S.

        All other nodes keep their random numbers. Further calls take further nodes.
        """
        state = 1 if state is None else state
        state = self._compartment[validate_compartment(state, self.model.num_states)]
        count = validate_population_count(num_infected, self.num_nodes)
        if self._num_seeded + count > self.num_nodes:
            raise ValueError(
                f"cannot seed {count} more nodes: {self._num_seeded} of {self.num_nodes} "
                "have been seeded already"
            )
        if self._now > 0.0:
            self._interrupt()
            self._keep_remaining_thresholds()
        self._seed_nodes(self._num_seeded, count, state)
        self._num_seeded += count
        self._restart()

    def _seed_nodes(self, first: int, count: int, state: int) -> None:
        """Move ``count`` nodes into ``state``, from entry ``first`` of the random order."""
        nodes = random_nodes(self._keys()[1], self.num_nodes, first, count, device=self.device)
        # These nodes may have used their random numbers already, or drawn them given an age.
        threshold, latent, infectious = self._uniform_draws(nodes)
        immune = immunity_uniform(nodes, self._keys()[0])
        if self._places is not None:
            nodes = self._places[nodes].to(torch.int64)
        self._threshold[nodes] = 0 if state else _thresholds(threshold)
        self._latent[nodes] = self._laws[0].draw(latent).float()
        self._infectious[nodes] = self._laws[1].draw(infectious).float()
        self._infected_at[nodes] = self._clock() if state else math.inf
        if self._wanes:
            self._immune[nodes] = self._laws[2].draw(immune).float()
            self._since[nodes] = 0.0
        # A node placed in I or R has spent no time in the compartments before.
        if state >= 2:
            self._latent[nodes] = 0.0
        if state >= 3:
            self._infectious[nodes] = 0.0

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
        state = self._from_public(state)
        age = torch.zeros_like(self._latent) if age is None else age
        if self._numbers is not None:
            state, age = state[self._numbers], age[self._numbers]
        self._interrupt()
        known = initial_times(state, age, self._clock())
        for times, values in zip([self._infected_at, *self._lasting()], known):
            times.copy_(values)
        if self._wanes:
            self._forget_renewals()
        self._draw_future()
        self._restart()

    def _from_public(self, state: torch.Tensor) -> torch.Tensor:
        """The compartments of an SEIR model for those of :attr:`model`."""
        if len(self._compartment) == 4:
            return state
        return torch.tensor(self._compartment, device=state.device)[state.to(torch.int64)]

    def _interrupt(self) -> None:
        """Before a change during a run: withdraw the infections that lie ahead of the clock."""
        if self._now > 0.0:
            self._withdraw()
            self._num_redraws += 1

    def _withdraw(self) -> None:
        self._infected_at.masked_fill_(self._infected_at > self._clock(), math.inf)

    def _keep_remaining_thresholds(self) -> None:
        """Count doses from now on: subtract what each node has received so far."""
        self._window = self._windows()
        received = self._received_by(self._clock())
        if self._wanes:  # Those who are immune until later begin to count then.
            received = torch.where(self._since > self._clock(), 0, received - self._base)
        remaining = (self._threshold - received).clamp_min(1)
        remaining = torch.where(self._threshold < NEVER, remaining, NEVER)
        self._threshold.copy_(remaining.masked_fill(torch.isfinite(self._infected_at), 0))

    def _vaccinate(self, index: int, policy: Vaccination) -> None:
        """Change the thresholds of those vaccinated now."""
        self._withdraw()
        self._keep_remaining_thresholds()
        self._threshold.copy_(
            vaccinated_thresholds(
                self._threshold, self._policy_uniform(index), policy, self._chosen(policy)
            )
        )
        self._restart()

    def _chosen(self, policy: Vaccination) -> torch.Tensor | None:
        """Which places belong to nodes that a vaccination can reach, or None for all."""
        named = self._named(policy)
        if not self._wanes:
            return named
        susceptible = self._since <= self._clock()
        return susceptible if named is None else susceptible & named

    def _named(self, policy: Vaccination) -> torch.Tensor | None:
        """Which places belong to the nodes that a vaccination names, or None for all."""
        if policy.nodes is None:
            return None
        nodes = torch.as_tensor(policy.nodes, device=self.device).to(torch.int64).reshape(-1)
        if nodes.numel() and not 0 <= int(nodes.min()) <= int(nodes.max()) < self.num_nodes:
            raise ValueError(f"vaccinated nodes must be between 0 and {self.num_nodes - 1}")
        chosen = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        chosen[nodes] = True
        return chosen if self._numbers is None else chosen[self._numbers]

    def _restart(self) -> None:
        """Begin stepping at the current time. Whatever has happened by now is fixed."""
        self._origin = self._clock()
        self._steps_from_origin = 0
        self._prepare_steps()

    def _prepare_steps(self) -> None:
        self._window = None  # Forget the dose of earlier infections.
        self._window = self._windows()
        if self._wanes:
            self._base.zero_()
        # Nodes whose infection time the last step has set, moved, or withdrawn.
        self._moved = torch.empty(0, dtype=torch.int64, device=self.device)
        self._over = False

    # ---- stepping ----------------------------------------------------------
    def step(self) -> tuple[float, torch.Tensor]:
        """Advance ``steps_per_launch`` steps. Returns the elapsed time and the state."""
        elapsed = self.steps_per_launch * self._time_step
        self.simulate_until(self._now + elapsed)
        return elapsed, self.state

    def simulate_until(self, target_time: float) -> None:
        """Advance to ``target_time``. An earlier time changes nothing."""
        target_time = float(target_time)
        if not target_time > self._now:
            return
        self.graph._assert_unchanged(self._graph_signature, owner=type(self).__name__)
        while True:
            stop = min(self._pending[0][1].time if self._pending else math.inf, self._recount_at())
            if not stop < target_time:
                break
            self._advance(stop)
            if self._pending and self._pending[0][1].time == stop:
                self._vaccinate(*self._pending.pop(0))
            else:
                self._withdraw()
                self._keep_remaining_thresholds()
                self._restart()
        self._advance(target_time)

    def _recount_at(self) -> float:
        """When to begin counting doses anew."""
        return self._bound(STEPS_PER_COUNT) if self._wanes else math.inf

    def counts_during(self, times) -> torch.Tensor:
        """Advance to the last of ``times``, which must increase, and count at each of them.

        Gives the numbers of nodes per compartment, one row per time, on the host.
        """
        times = [float(time) for time in times]
        if not self._wanes:
            self.simulate_until(times[-1])
            return self.counts_at(times)
        # Count before the infections of these times are forgotten.
        rows, first = [], 0
        while first < len(times):
            self.simulate_until(times[first])
            last = first + 1
            while last < len(times) and times[last] <= self._known_until():
                last += 1
            self.simulate_until(times[last - 1])
            rows.append(self.counts_at(times[first:last]))
            first = last
        return torch.cat(rows)

    def _known_until(self) -> float:
        """Up to when nothing else has to be computed, and no vaccination is due."""
        until = min(self._bound(max(self._steps_from_origin - 1, 0)), self._recount_at())
        return min([until] + [policy.time for _, policy in self._pending[:1]])

    def _advance(self, target_time: float) -> None:
        if not target_time > self._now:
            return
        steps = self._steps_until(target_time)
        if steps > self._steps_from_origin:
            before, self._steps_from_origin = self._steps_from_origin, steps
            self._launch(before, steps)
            self.total_steps += self._steps_from_origin - before
        self._now = target_time
        if self._wanes:
            self._check_past_doses(self._largest_past_dose())

    def _check_past_doses(self, past: float) -> None:
        if self._contacts.has_weights and self._contacts.num_edges:
            past *= float(self._contacts.weights_storage.max())
        if past > MAX_PAST_DOSE:
            raise OverflowError(
                f"a node has put out a dose of {past:.0f} along an edge within {STEPS_PER_COUNT} "
                "steps, which is too much to stay accurate; use a shorter time_step"
            )

    def _largest_past_dose(self) -> float:
        return float(self._window[:, 2].max())

    def _steps_until(self, target_time: float) -> int:
        """Steps to compute, from the last restart, to know everything up to a time."""
        if target_time + 2.0 * self._time_step > self._transmission.end:
            raise OverflowError(
                f"the schedule of beta is written out up to time {self._transmission.end:g} only"
            )
        if target_time / self._time_step > _MAX_STEPS:
            raise OverflowError(
                f"fixed stepping stops at {_MAX_STEPS} steps, where fp32 event times "
                "become too coarse; use a longer time_step"
            )
        steps = max(1, math.ceil((target_time - self._origin) / self._time_step - 1e-6))
        while self._bound(steps) < _fp32(target_time):
            steps += 1
        return steps + 1  # Results become final one step later.

    def _bound(self, step: int) -> float:
        """Start of internal step ``step``, computed as the kernels compute it."""
        return float(np.float32(self._origin) + np.float32(step) * np.float32(self._length))

    def _launch(self, first: int, last: int) -> None:
        """Compute the internal steps from ``first`` up to but not including ``last``."""
        for step in range(first, last):
            if self._over:
                return
            quiet = not self._compute_step(step)
            for _ in range(MAX_PASSES - 1):
                if not (self._repeats and self._moved.numel()):
                    break
                self._compute_step(step)
            # If immunity wanes, others may still become susceptible.
            self._over = quiet and not self._wanes and not self._can_go_on()

    def _can_go_on(self) -> bool:
        """Whether the present infections, left to run their course, would cause another one."""
        nodes = torch.nonzero(torch.isinf(self._infected_at)).squeeze(1)
        return bool(self._reaches_threshold(None, nodes).any())

    def _reaches_threshold(self, when: float | None, nodes: torch.Tensor) -> torch.Tensor:
        """Whether the dose of each node by ``when``, or in the end, reaches its threshold."""
        received = self._received_by(when, nodes)
        return (received >= self._needed(nodes)) & (self._threshold[nodes] < NEVER)

    def _needed(self, nodes: torch.Tensor) -> torch.Tensor:
        """The dose at which each of ``nodes`` is infected."""
        threshold = self._threshold[nodes]
        return threshold + self._base[nodes] if self._wanes else threshold

    def _renew(self, back: float, stop: float) -> None:
        """Make nodes susceptible again whose immunity ends by ``stop``.

        Only if they have recovered by ``back``, the start of the step before. What happened
        until then is final. Immunity shorter than two steps may therefore last a bit longer.
        """
        recovered = self._infected_at + self._latent + self._infectious
        ends = recovered + self._immune
        nodes = torch.nonzero((ends <= stop) & (recovered <= back)).squeeze(1)
        if not nodes.numel():
            return
        # Strictly after ``back``, for _count_from.
        self._since[nodes] = ends[nodes].clamp_min(self._earliest(back))
        sources = self._in_layers(nodes)
        begin, end, past = self._window[sources].unbind(1)
        put_out = past + (end - begin)
        nobody = torch.full_like(begin, math.inf)
        self._window[sources] = torch.stack((nobody, nobody, put_out), dim=1)

        self._renewals[nodes] += 1
        numbers = self._node_numbers()[nodes]
        key = stream_keys(self._stream, self._episode)[0]
        threshold, *uniforms = renewed_uniforms(numbers, key, self._renewals[nodes])
        self._threshold[nodes] = _thresholds(threshold)
        for times, uniform, law in zip(self._lasting(), uniforms, self._laws):
            times[nodes] = law.draw(uniform).float()
        self._infected_at[nodes] = math.inf

    def _count_from(self, nodes: torch.Tensor, back: float) -> None:
        """Work out the dose that nodes had received when they became susceptible again.

        A source may still have been infected at another time than it seemed in the last step.
        """
        nodes = nodes[self._since[nodes] > back]
        if nodes.numel():
            self._base[nodes] = self._receive(self._sources(nodes), self._since[nodes])[0]

    def _compute_step(self, step: int) -> bool:
        """Compute a step, and return whether that changed any infection time."""
        start, stop = self._bound(step), self._bound(step + 1)
        back = self._bound(max(step - 1, 0))
        if self._wanes:
            self._renew(back, stop)

        # Commit. The dose by the start of the step has changed for nodes that moved into or
        # out of the previous step. Their neighbors may have been infected at another time.
        moved, window = self._moved, self._windows(self._moved)
        sources = self._in_layers(moved)
        begin, before = window[:, 0], self._window[sources, 0]
        limit = self._scale_time(start)
        limit = limit.repeat(moved.numel()) if limit.dim() else limit
        changed = (begin != before) & (torch.minimum(begin, before) < limit)
        self._window[sources] = window

        # Screen.
        susceptible = self._infected_at > start
        if self._wanes:
            susceptible &= self._since < stop
        nodes = torch.nonzero(susceptible).squeeze(1)
        if self._wanes:
            self._count_from(nodes, back)
        reached = self._reaches_threshold(stop, nodes)
        lost = nodes[~reached]  # if an earlier pass over this step has infected them
        lost = lost[torch.isfinite(self._infected_at[lost])] if self._repeats else lost[:0]
        nodes = nodes[reached]
        again = moved[(self._infected_at[moved] > back) & (self._infected_at[moved] <= start)]
        again = again[self._have_source_in(sources[changed], again)]
        if self._wanes:
            self._count_from(again, back)
        reached = self._reaches_threshold(stop, again)
        # What looked like an infection may no longer reach the threshold.
        lost = torch.cat((lost, again[~reached]))
        self._infected_at[lost] = math.inf

        # Solve.
        nodes = torch.cat((nodes, again[reached]))
        solution, before = self._solve(nodes, back, stop), self._infected_at[nodes]
        if self._repeats:  # The solver may return any number within its tolerance.
            close = (solution - before).abs() <= 2.0 * self._tolerance(stop)
            solution = torch.where(close, before, solution)
        changed = solution != before
        self._infected_at[nodes] = solution
        self._moved = torch.cat((nodes[changed], lost))
        return bool(self._moved.numel())

    def _earliest(self, back: float) -> float:
        """The first time after ``back`` that events can have."""
        return _fp32(back + max(self._length * 2.0**-12, back * 2.0**-22))

    def _tolerance(self, stop: float) -> float:
        """How accurate infection times are in a step that ends at ``stop``."""
        return max(self._length * 2.0**-13, stop * 2.0**-22)

    def _solve(self, nodes: torch.Tensor, back: float, stop: float) -> torch.Tensor:
        """When each of ``nodes`` reaches its threshold, a time after ``back`` up to ``stop``.

        Newton's method, starting from ``stop``. Every guess shrinks the bracket around the
        solution, and a guess outside of it is replaced by its middle.
        """
        tolerance = self._tolerance(stop)
        # Strictly after ``back``, so that counts taken there stay valid.
        earliest = self._earliest(back)
        solution = torch.full((nodes.numel(),), stop, device=self.device)
        rows = torch.arange(nodes.numel(), device=self.device)
        unsolved = torch.ones_like(rows, dtype=torch.bool)
        threshold, moment = self._needed(nodes), solution.clone()
        low, high = torch.full_like(moment, back), moment.clone()
        sources = self._sources(nodes)
        for _ in range(MAX_ROUNDS):
            received, rate = self._receive(sources, moment)
            gap = (threshold - received).to(torch.float32) / DOSE_UNITS
            low = torch.where(gap > 0, moment, low)
            high = torch.where(gap > 0, high, moment)
            guess = moment + gap / rate
            close = (rate > 0) & (gap.abs() <= (tolerance * rate).clamp_min(1 / DOSE_UNITS))
            inside = (rate > 0) & (guess > low + tolerance) & (guess < high - tolerance)
            guess = torch.where(
                close,
                torch.minimum(torch.maximum(guess, low), high),
                torch.where(inside, guess, 0.5 * (low + high)),
            )
            moment = torch.where(unsolved, guess, moment)
            solution[rows] = moment
            unsolved &= ~close & (high - low > tolerance)
            remaining = torch.nonzero(unsolved).squeeze(1)
            if not remaining.numel():
                break
            if 2 * remaining.numel() < rows.numel():  # Drop the solved nodes and their edges.
                rows, unsolved, threshold, moment, low, high = (
                    values[remaining] for values in (rows, unsolved, threshold, moment, low, high)
                )
                sources = self._sources(nodes[rows])
        return solution.clamp(earliest, stop)

    # ---- transmission ------------------------------------------------------
    def _in_layers(self, nodes: torch.Tensor) -> torch.Tensor:
        """The numbers that stand for these nodes in each layer."""
        layers = self._transmission.layers
        if layers == 1:
            return nodes
        return (nodes[:, None] * layers + torch.arange(layers, device=self.device)).reshape(-1)

    def _windows(self, nodes: torch.Tensor | None = None) -> torch.Tensor:
        """When each source starts and stops being infectious, as ``_emitted`` needs it.

        Only what happens after the last restart counts. The two numbers are values of the
        integral of ``beta``. For age-dependent transmission they are times, and a third
        number holds the dose put out before the restart. If immunity wanes, a third number
        holds the dose of earlier infections, which stays as it is.
        """
        chosen = slice(None) if nodes is None else nodes
        begin = self._infected_at[chosen] + self._latent[chosen]
        end = whole = begin + self._infectious[chosen]
        if self._isolation:
            isolated = begin + self._isolated[chosen]
            end = torch.minimum(end, isolated.clamp_min(self._isolation[1].start))
        if self._transmission.layers > 1:
            ends = [end if isolating else whole for isolating in self._isolating]
            end = torch.stack(ends, dim=1).reshape(-1)
            begin = begin.repeat_interleave(len(ends))
        if self._age_dependent:
            already = self._hazard_dose(end.clamp(max=self._origin) - begin)
            return torch.stack((begin, end, already), dim=1)
        window = torch.stack((begin, end), dim=1).clamp_min_(self._origin)
        scaled = self._scale_time(window)
        layers = self._transmission.layers
        if layers > 1:  # Each row is about one layer, but has been scaled for all.
            layer = torch.arange(window.shape[0], device=self.device) % layers
            scaled = scaled[torch.arange(window.shape[0], device=self.device), :, layer]
        window = torch.where(torch.isfinite(window), scaled, window)
        if not self._wanes:
            return window
        past = torch.zeros_like(window[:, 0])
        if self._window is not None:
            past = self._window[:, 2] if nodes is None else self._window[self._in_layers(nodes), 2]
        return torch.cat((window, past[:, None]), dim=1)

    def _scale_time(self, when) -> torch.Tensor:
        """``when`` in the units of :meth:`_windows`, for each layer if there are several."""
        if not isinstance(when, torch.Tensor):
            when = torch.tensor(when, dtype=torch.float32, device=self.device)
        return when if self._age_dependent else self._transmission(when)[0]

    def _hazard_dose(self, age: torch.Tensor) -> torch.Tensor:
        """``beta`` times the cumulative I-to-R hazard at ``age``."""
        law = self._laws[1]
        age = age.nan_to_num(nan=0.0).clamp_min(0.0)
        hazard = -torch.special.log_ndtr((law.mu - torch.log(age)) / law.sigma)
        return self._transmission.beta * hazard

    def _emitted(self, window: torch.Tensor, scaled: torch.Tensor | None) -> torch.Tensor:
        """Dose put out by the sources with these windows by a time, or in the end.

        ``scaled`` is that time in the units of the windows.
        """
        begin, until = window[:, 0], window[:, 1]
        if scaled is None:  # The largest number, not infinity: susceptible nodes give nothing.
            until = until.clamp(max=torch.finfo(torch.float32).max)
        else:
            until = torch.minimum(until, scaled)
        if self._age_dependent:
            return (self._hazard_dose(until - begin) - window[:, 2]).clamp_min_(0.0)
        dose = (until - begin).clamp_min_(0.0)
        return window[:, 2] + dose if self._wanes else dose

    def _received_by(self, when: float | None, nodes: torch.Tensor | None = None):
        """Dose received by time ``when``, or in the end, by all nodes or by ``nodes``.

        In integer units.
        """
        scaled = None if when is None else self._scale_time(when)
        if scaled is not None and scaled.dim():
            scaled = scaled.repeat(self.num_nodes)
        dose = self._emitted(self._window, scaled)
        weights = self._contacts.weights_storage if self._contacts.has_weights else None
        if weights is None:
            dose = _to_units(dose)
        if nodes is not None and 4 * nodes.numel() < self.num_nodes:
            row, edges = self._incoming(nodes)
            units = dose[self._columns[edges]]
            if weights is not None:
                units = _to_units(weights[edges] * units)
            return units.new_zeros(nodes.numel()).index_add_(0, row, units)
        # Sums of integers stay exact in fp64, for which PyTorch has a fast reduction.
        if weights is None:
            units = dose.to(torch.float64).index_select(0, self._columns)
        else:
            units = _to_units(weights * dose.index_select(0, self._columns))
        received = _sum_per_row(self._contacts, units.to(torch.float64)).to(torch.int64)
        return received if nodes is None else received[nodes]

    def _incoming(self, nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions of the edges into ``nodes``, and for each edge the index of its node."""
        first = self._contacts.row_ptr[nodes].to(torch.int64)
        degree = self._contacts.row_ptr[nodes + 1] - first
        row = torch.repeat_interleave(torch.arange(nodes.numel(), device=self.device), degree)
        shift = first - torch.cumsum(degree, 0) + degree
        return row, shift[row] + torch.arange(row.numel(), device=self.device)

    def _have_source_in(self, sources: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """Whether each of ``nodes`` has at least one of its sources in ``sources``."""
        marked = torch.zeros(self._window.shape[0], dtype=torch.int32, device=self.device)
        marked[sources] = 1
        row, edges = self._incoming(nodes)
        found = marked.new_zeros(nodes.numel())
        return found.index_add_(0, row, marked[self._columns[edges]]) > 0

    def _sources(self, nodes: torch.Tensor):
        """What :meth:`_receive` needs to know about the edges into ``nodes``."""
        row, edges = self._incoming(nodes)
        graph = self._contacts
        weight = graph.weights_storage[edges] if graph.has_weights else None
        return nodes.numel(), row, self._columns[edges], self._window[self._columns[edges]], weight

    def _receive(self, sources, when: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dose in integer units received by each node by its own time, and its rate."""
        count, row, column, window, weight = sources
        layers = self._transmission.layers
        scaled, beta = self._transmission(when)
        place = (row, column % layers) if layers > 1 else row
        scaled = when[row] if self._age_dependent else scaled[place]

        def total(units: torch.Tensor) -> torch.Tensor:
            return units.new_zeros(count).index_add_(0, row, units)

        dose = self._emitted(window, scaled)
        received = total(_to_units(dose if weight is None else weight * dose))
        acting = (window[:, 0] < scaled) & (window[:, 1] >= scaled)
        if weight is None and not self._age_dependent and layers == 1:
            return received, beta * total(acting.to(torch.int32)).to(torch.float32)
        rate = beta[place] if isinstance(beta, torch.Tensor) else torch.full_like(scaled, beta)
        if self._age_dependent:
            age = (scaled - window[:, 0]).clamp_min(1e-10)
            rate *= lognormal_hazard_stable(age, self._laws[1].mu, self._laws[1].sigma)
        # Rates only guide the solution. As integers, they add up the same in any order.
        share = (rate if weight is None else weight * rate) * (1.0 / self._rate_unit)
        units = torch.floor(share.clamp(max=1.0) * 2.0**30 + 0.5).to(torch.int64)
        total_units = total(torch.where(acting, units, 0)).to(torch.float32)
        return received, self._rate_unit * (total_units * 2.0**-30)

    # ---- observables -------------------------------------------------------
    @property
    def infected_at(self) -> torch.Tensor:
        """When each node was infected; infinite for the others."""
        # If immunity wanes, only infections after its last end are known.
        return self._event_times()[0]

    @property
    def infectious_at(self) -> torch.Tensor:
        """When each infected node becomes infectious, possibly in the future."""
        return self._event_times()[1]

    @property
    def recovered_at(self) -> torch.Tensor:
        """When each infected node recovers, possibly in the future."""
        return self._event_times()[2]

    def _event_times(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Entry times into E, I, and R. Infections ahead of the clock are left out."""
        infected_at = self._infected_at.masked_fill(
            self._infected_at > self._clock(), math.inf
        )
        infectious_at = infected_at + self._latent
        times = infected_at, infectious_at, infectious_at + self._infectious
        return tuple(map(self._by_number, times))

    def _by_number(self, values: torch.Tensor) -> torch.Tensor:
        """Values of all nodes, from the order of their places to that of their numbers."""
        return values if self._places is None else values[self._places]

    @property
    def state(self) -> torch.Tensor:
        """Current compartment of every node, computed from the event times."""
        now = self._clock()
        state = sum((times <= now).to(torch.int32) for times in self._event_times())
        if self._wanes:  # Those who are immune until later have been infected before.
            state = torch.where(self._by_number(self._since) > now, 3, state)
        return state if len(self._compartment) == 4 else (state - 1).clamp_min(0)

    @property
    def age(self) -> torch.Tensor:
        """Time spent in the current compartment; since time zero for susceptibles."""
        if self._wanes:
            raise ValueError("the age of nodes is not known if immunity wanes")
        now = self._clock()
        entered = torch.zeros_like(self._infected_at)
        for times in self._event_times():
            entered = torch.where(times <= now, times, entered)
        return now - entered

    def count_by_state(self) -> torch.Tensor:
        """Current number of nodes in each compartment."""
        return self.counts_at([self._now])[0]

    def counts_at(self, times) -> torch.Tensor:
        """Numbers of nodes per compartment at each of ``times``, one row per time.

        Event times are kept, so ``times`` may lie anywhere between zero and
        ``current_time``, in any order. The result is on the host.
        """
        times = torch.as_tensor(times, dtype=torch.float64, device="cpu").reshape(-1)
        if self._wanes and not bool((times >= self._bound(self._steps_from_origin - 2)).all()):
            raise ValueError(
                "if immunity wanes, earlier infections are forgotten; count during the run "
                "with counts_during or Simulator.run(record_every=...)"
            )
        if not bool(((times >= 0.0) & (times <= self._now)).all()):
            raise ValueError(f"times must be between 0 and {self._now}")
        return self._compartments(self._reached(times.to(torch.float32)))

    def _compartments(self, reached: torch.Tensor) -> torch.Tensor:
        """Counts per compartment on the host, from the nodes that have entered E, I, and R."""
        infected, infectious, recovered = reached.cpu().to(torch.int64).unbind(-1)
        susceptible = self.num_nodes - infected
        counts = susceptible, infected - infectious, infectious - recovered, recovered
        return torch.stack([counts[state] for state in self._compartment], dim=-1)

    def _reached(self, times: torch.Tensor) -> torch.Tensor:
        """Number of nodes that have entered E, I, and R by each of ``times``."""
        grid, order = torch.sort(times.to(self.device))
        infectious_at = self._infected_at + self._latent
        reached = []
        for events in (self._infected_at, infectious_at, infectious_at + self._infectious):
            count = torch.bincount(torch.bucketize(events, grid), minlength=grid.numel() + 1)
            reached.append(count.cumsum(0)[:-1])
        rows = torch.stack(reached, dim=1)
        if self._wanes:  # Until then, a node is recovered from the infection before.
            rows += (self._since[:, None] > grid).sum(0)[:, None]
        return torch.empty_like(rows).index_copy_(0, order, rows)

    def count_infected(self) -> int:
        """Current number of infectious nodes."""
        return int(self.count_by_state()[self.model.infected])

    @property
    def num_infections(self) -> torch.Tensor:
        """How often each node has been infected so far."""
        infected = (self._infected_at <= self._clock()).to(torch.int32)
        return self._by_number(infected + self._renewals if self._wanes else infected)

    def infection_time_errors(self) -> torch.Tensor:
        """How far off each infection time is, estimated without another simulation.

        Every infection time follows from the event times of the node's sources. This method
        evaluates that equation once more, now that all of them are known, and returns the
        shift that would satisfy it, or two steps if that is less. A run in which nothing
        moves is the exact solution for its random numbers. Nodes that were not infected
        since the last change made from outside get zero.
        """
        if self._wanes:
            raise ValueError("errors cannot be estimated if immunity wanes; compare two steps")
        window = self._window
        self._window = self._windows()
        errors = torch.zeros_like(self._infected_at)
        ours = (self._threshold > 0) & (self._infected_at <= self._clock())
        # A limited number of nodes at a time, because their edges take much more room.
        for nodes in torch.nonzero(ours).squeeze(1).split(1 << 21):
            received, rate = self._receive(self._sources(nodes), self._infected_at[nodes])
            gap = (self._threshold[nodes] - received).to(torch.float32) / DOSE_UNITS
            errors[nodes] = gap.abs() / rate.clamp_min(torch.finfo(torch.float32).tiny)
        self._window = window
        return self._by_number(errors.clamp_(max=2.0 * self._length))


class RenewalEngineFixedStepFused(RenewalEngineFixedStep):
    """:class:`RenewalEngineFixedStep` on CUDA, with two or three Triton kernels per step.

    Args:
        csr_strategy: ``"degree"`` works on nodes in order of their number of sources,
            with a program for each hub, and ``"thread"`` in their natural order. ``"auto"``
            takes ``"degree"`` if there are hubs: nodes with more than 64 sources and more
            than four times the average. The result is the same.
        use_cuda_graph: replay captured windows of ``steps_per_launch`` steps instead
            of launching every step from Python. The result is the same.
        steps_per_launch: steps per captured window.

    See :class:`RenewalEngineFixedStep` for the other arguments.
    """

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

        if not kernels._HAS_TRITON:
            raise RuntimeError(
                f"Triton is required for {type(self).__name__}. Install the GPU extra "
                "with `pip install flashspread[gpu]` on a CUDA machine."
            )
        if csr_strategy not in ("auto", "thread", "degree"):
            raise ValueError(
                f"csr_strategy must be 'auto', 'thread', or 'degree', got {csr_strategy!r}"
            )
        if use_cuda_graph:
            if steps_per_launch <= 0:
                raise ValueError("steps_per_launch must be positive")
            self.steps_per_launch = steps_per_launch
        self.csr_strategy = csr_strategy
        self._use_cuda_graph = use_cuda_graph
        super().__init__(graph, model, device=device, time_step=time_step, seed=seed)

    def _allocate(self) -> None:
        from ._fixed_step_batch import FixedStepBatch, Process

        self._batch = batch = FixedStepBatch(
            self.graph,
            Process.of(self),
            layer=self._layer,
            traversal=self.csr_strategy,
            window=self.steps_per_launch if self._use_cuda_graph else 0,
        )
        self._infected_at, self._threshold = batch.infected_at, batch.threshold
        self._latent, self._infectious = batch.latent, batch.infectious
        self._isolated = batch.isolated
        if self._wanes:
            self._immune, self._since = batch.immune, batch.since
            self._renewals, self._base = batch.renewals, batch._base
        self._contacts, self._numbers, self._places = batch.graph, batch.numbers, batch.places
        self._columns = batch.columns
        self.csr_strategy = "thread" if self._numbers is None else "degree"

    def _start_over(self) -> None:
        self._batch.draw([self._keys()[0]])
        self._untouched = True

    def _draw_future(self) -> None:
        super()._draw_future()
        self._untouched = False

    def _keep_remaining_thresholds(self) -> None:
        self._batch.keep_remaining_thresholds(self._clock())

    def _seed_nodes(self, first: int, count: int, state: int) -> None:
        if self._now == 0.0 and self._untouched:
            self._batch.seed([self._keys()[1]], first, count, state)
        else:
            super()._seed_nodes(first, count, state)

    def _prepare_steps(self) -> None:
        self._window = None  # the kernels keep their own
        self._batch.set_keys([stream_keys(self._stream, self._episode)[0]])
        self._batch.restart(self._origin)

    def _largest_past_dose(self) -> float:
        return self._batch.largest_past_dose()

    def _launch(self, first: int, last: int) -> None:
        # Repeated steps may run ahead.
        self._steps_from_origin = self._batch.compute(last)

    def _reached(self, times: torch.Tensor) -> torch.Tensor:
        return self._batch.reached(times)[0]


class Rehearsal(RenewalEngineFixedStep):
    """Goes through a run without computing anything, and writes down what has to be done.

    ``Ensemble`` does the same for many runs at once: ``compute`` steps up to a number,
    ``vaccinate``, ``recount`` doses, and ``count`` nodes at some times.
    """

    def __init__(self, engine: RenewalEngineFixedStep):
        self.__dict__.update(engine.__dict__)
        self.actions: list[tuple] = []
        self.reset()

    def _start_over(self) -> None:
        pass

    _draw_isolation = _withdraw = _prepare_steps = _start_over

    def _check_past_doses(self, past: float) -> None:
        pass

    def _largest_past_dose(self) -> float:
        return 0.0

    def _launch(self, first: int, last: int) -> None:
        self.actions.append(("compute", last))

    def _vaccinate(self, index: int, policy: Vaccination) -> None:
        self.actions.append(("vaccinate", index, policy, self._clock()))
        self._restart()

    def _keep_remaining_thresholds(self) -> None:
        self.actions.append(("recount", self._clock()))

    def counts_at(self, times) -> torch.Tensor:
        self.actions.append(("count", torch.tensor(times, dtype=torch.float32)))
        return torch.zeros(len(times), 0)


def _fp32(value: float) -> float:
    """``value`` rounded to fp32."""
    return float(np.float32(value))


def _sum_per_row(graph: GraphCSR, values: torch.Tensor) -> torch.Tensor:
    """Sum of ``values`` over the incoming edges of every node."""
    if graph.num_edges == 0:  # segment_reduce rejects empty data in PyTorch 2.0
        return values.new_zeros(graph.num_nodes)
    degree = (graph.row_ptr[1:] - graph.row_ptr[:-1]).to(torch.int64)
    return torch.segment_reduce(values, reduce="sum", lengths=degree)
