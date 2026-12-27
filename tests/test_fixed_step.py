"""Fixed-step SEIR: event times against exact solutions, kernels, and dispatch."""

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import flashspread as fs
from flashspread import EngineConfig
from flashspread.core.reference import reference_influence_infectivity_csr
from flashspread.engines import RenewalEngine, RenewalEngineFixedStep, create_ensemble_engine
from flashspread.engines.renewal_fixed_step import default_time_step
from flashspread.models.hazards import lognormal_hazard_stable

from .conftest import requires_triton_interpreter

EVENTS = ("infected_at", "infectious_at", "recovered_at")
MODES = ("constant", "age_dependent")


def _model(**overrides):
    values = dict(beta=0.25, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
    return fs.SEIRModel(**{**values, **overrides})


def _contacts(n: int, degree: float = 8.0) -> np.ndarray:
    """Random directed weights ``[target, source]``, with a hub and an isolated node."""
    rng = np.random.default_rng(0)
    present = rng.random((n, n)) < degree / n
    present[1], present[:, 2] = True, True
    present[0], present[:, 0] = False, False
    np.fill_diagonal(present, False)
    return present * rng.exponential(1.0, (n, n)).astype(np.float32)


def _graph(contacts: np.ndarray, device="cpu"):
    target, source = np.nonzero(contacts)
    return fs.from_edges(
        torch.from_numpy(np.stack([source, target])),
        num_nodes=len(contacts),
        weights=torch.from_numpy(contacts[target, source]),
        symmetric=False,
        device=device,
    )


def _event_times(engine) -> np.ndarray:
    return np.stack([getattr(engine, name).double().cpu().numpy() for name in EVENTS])


def _mixed_start(n: int):
    """Some nodes in every compartment, all but S with a positive age."""
    rng = np.random.default_rng(1)
    state = rng.choice(4, n, p=[0.93, 0.04, 0.02, 0.01]).astype(np.int32)
    age = np.where(state > 0, rng.uniform(0.0, 3.0, n), 0.0).astype(np.float32)
    return torch.from_numpy(state), torch.from_numpy(age)


def _exact_event_times(contacts: np.ndarray, engine) -> np.ndarray:
    """Solve event by event for the thresholds and holding times ``engine`` has drawn.

    Between events every node receives dose at a constant rate, so the next infection
    follows from a division. Constant transmission only.
    """
    infected, infectious, recovered = _event_times(engine)
    threshold, latent, period = (
        getattr(engine, name).double().numpy()
        for name in ("_threshold", "_latent", "_infectious")
    )
    beta, now = engine.model.beta, 0.0
    shed = np.where(infectious <= 0, np.minimum(recovered, 0) - infectious, 0.0)
    dose = beta * contacts @ shed
    while True:
        rate = beta * contacts @ ((infectious <= now) & (now < recovered))
        at_risk = np.isinf(infected) & (rate > 0)
        reached = np.full(len(contacts), np.inf)
        reached[at_risk] = now + (threshold - dose)[at_risk] / rate[at_risk]
        node = int(reached.argmin())
        changes = np.concatenate([infectious, recovered])
        upcoming = min(reached[node], changes[changes > now].min(initial=np.inf))
        if np.isinf(upcoming):
            return np.stack([infected, infectious, recovered])
        dose += rate * (upcoming - now)
        if reached[node] == upcoming:
            infected[node] = upcoming
            infectious[node] = upcoming + latent[node]
            recovered[node] = infectious[node] + period[node]
        now = upcoming


# ---- accuracy --------------------------------------------------------------
@pytest.mark.parametrize(
    "overrides",
    [{}, {"mean_ei": 0.2, "median_ei": 0.1}],
    ids=["latent period of 4", "latent period far below the step"],
)
def test_event_times_converge_to_the_exact_solution(overrides):
    """Every step size infects the nodes of the exact solution, ever closer in time."""
    n = 400
    contacts = _contacts(n)
    errors = []
    for time_step in (1.0, 0.5, 0.25):
        engine = RenewalEngineFixedStep(
            _graph(contacts), _model(beta=0.1, **overrides), time_step=time_step, seed=4
        )
        engine.set_initial_state(*_mixed_start(n))
        exact = _exact_event_times(contacts, engine)
        engine.simulate_until(150.0)
        times = _event_times(engine)

        ever = np.isfinite(exact)
        np.testing.assert_array_equal(np.isfinite(times), ever)
        assert 0.5 * n < ever[0].sum() < n
        # A holding time that is known is applied to the true infection time.
        assert np.abs(np.diff(times[:, ever[0]] - exact[:, ever[0]], axis=0)).max() < 1e-4
        errors.append(np.abs(times[0, ever[0]] - exact[0, ever[0]]).mean())
    # Second order: a quarter of the step leaves about a sixteenth of the error.
    assert errors[2] < 0.01 and errors[2] < errors[0] / 8, errors


@pytest.mark.parametrize("transmission", MODES)
def test_dose_integrates_the_model_hazard(transmission):
    """A source puts out ``beta`` times its infectious time or cumulative hazard."""
    model = _model(transmission_mode=transmission)
    engine = RenewalEngineFixedStep(_graph(_contacts(8)), model, seed=0)
    engine.infectious_at.copy_(torch.tensor([0.0, 0.0, 2.0, 5.0, 9.0, 11.0, 0.0, math.inf]))
    engine.recovered_at.copy_(torch.tensor([99.0, 4.0, 3.0, 99.0, 99.0, 99.0, 60.0, math.inf]))
    ages = torch.tensor([10.0, 4.0, 1.0, 5.0, 1.0, 0.0, 10.0, 0.0], dtype=torch.float64)
    if transmission == "constant":
        integral = ages
    else:
        fraction = (torch.arange(20_000, dtype=torch.float64) + 0.5) / 20_000
        hazard = lognormal_hazard_stable(
            ages[:, None] * fraction, *map(float, (model._mu_ir, model._sig_ir))
        )
        integral = ages * hazard.mean(1).nan_to_num()
    dose = engine._dose(10.0)
    torch.testing.assert_close(dose.double(), 0.25 * integral, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("transmission", MODES)
def test_agrees_with_adaptive_stepping(transmission):
    """Independent code and random numbers give the same average epidemic."""
    n, runs, when = 1_000, 64, np.array([6.0, 12.0, 18.0, 24.0])
    contacts = _contacts(n)
    contacts[1], contacts[:, 2] = 0.0, 0.0  # hubs would force tiny adaptive steps
    graph = _graph(contacts)
    model = _model(beta=0.8 if transmission == "age_dependent" else 0.25,
                   transmission_mode=transmission)
    engine = RenewalEngineFixedStep(graph, model)
    fixed = []
    for episode in range(runs):
        engine.reset(episode=episode)
        engine.seed_infection(50)
        engine.simulate_until(when[-1])
        fixed.append(engine.counts_at(when).numpy())
    adaptive_engine = create_ensemble_engine(graph, model, runs, seed=1, epsilon=0.1)
    adaptive_engine.seed_infection(50)
    adaptive = np.zeros((runs, len(when), 4))
    while float(adaptive_engine.current_time.min()) < when[-1]:
        due = adaptive_engine.current_time.numpy()[:, None] < when
        adaptive[due] = np.broadcast_to(
            adaptive_engine.count_by_state().numpy()[:, None], adaptive.shape
        )[due]
        adaptive_engine.step()
    fixed = np.array(fixed) / n
    adaptive /= n
    noise = np.sqrt((fixed.var(0, ddof=1) + adaptive.var(0, ddof=1)) / runs)
    # Allow for the adaptive engine, which lags and is sampled up to a step early.
    assert (np.abs(fixed.mean(0) - adaptive.mean(0)) < 4 * noise + 0.02).all()


def _received(engine) -> torch.Tensor:
    return reference_influence_infectivity_csr(
        engine.graph, engine._dose(engine.current_time)
    )


def _assert_draws_follow_the_model(engine):
    """Whatever has just been drawn has the right law, given each node's past."""
    state, age = engine.state, engine.age

    def survival(time, law):
        return torch.special.ndtr((law[0] - torch.log(time.double())) / law[1])

    def given_age(event, law, nodes):
        total = age + event - engine.current_time
        return (survival(total, law) / survival(age, law))[nodes]

    latent, infectious = engine._latent_law, engine._infectious_law
    for name, uniform in {
        "latent": survival(engine._latent, latent)[state != 1],
        "latent, given age": given_age(engine.infectious_at, latent, state == 1),
        "infectious": survival(engine._infectious, infectious)[state != 2],
        "infectious, given age": given_age(engine.recovered_at, infectious, state == 2),
        "threshold": torch.exp(-(engine._threshold - _received(engine)).double())[state == 0],
    }.items():
        assert len(uniform) > 1_000, name
        ranks = (torch.arange(len(uniform), dtype=torch.float64) + 0.5) / len(uniform)
        distance = float((uniform.sort().values - ranks).abs().max())
        # Kolmogorov-Smirnov, p = 0.001
        assert distance < 1.95 / len(uniform) ** 0.5, (name, distance)


def test_draws_follow_the_model_at_the_start_and_during_a_run():
    n = 30_000
    graph = fs.regular_graph(n, degree=4, algorithm="circulant", device="cpu")
    engine = RenewalEngineFixedStep(graph, _model(), seed=2)
    engine.set_initial_state(torch.arange(n) % 3, torch.linspace(0.0, 12.0, n))
    _assert_draws_follow_the_model(engine)
    # By now, nodes with a low threshold or a short holding time have moved on. A redraw
    # must not let the remaining nodes keep their high values.
    engine.simulate_until(4.0)
    engine.reseed(3)
    _assert_draws_follow_the_model(engine)


# ---- default step ----------------------------------------------------------
def _ring(degree: int = 8, n: int = 256):
    return fs.regular_graph(n, degree=degree, algorithm="circulant", device="cpu").csr


def test_default_step_follows_the_fastest_process():
    def step(**overrides):
        return default_time_step(_model(**overrides), _ring())

    # A quarter of the latent period, rounded down to a power of two.
    slow = dict(beta=1e-4, mean_ir=400.0, median_ir=300.0)
    for median, expected in ((4.0, 1.0), (4.1, 1.0), (3.9, 0.5), (0.8, 0.125), (100.0, 16.0)):
        assert step(mean_ei=2 * median, median_ei=median, **slow) == expected
    # The infectious period, if that is shorter.
    long_latency = dict(beta=1e-4, mean_ei=50.0, median_ei=40.0)
    assert step(mean_ir=4.0, median_ir=3.0, **long_latency) == 2.0
    # Transmission, if that is fast, down to 1/256 of the latent period.
    steps = [step(beta=beta) for beta in (0.0, 0.25, 1.0, 4.0, 16.0, 1e6)]
    assert steps == [1.0, 1.0, 0.5, 0.25, 0.125, 1 / 64]
    assert step(beta=1.0, transmission_mode="age_dependent") == 1.0
    assert step(beta=10.0, transmission_mode="age_dependent") == 0.5
    # The unit of time does not matter.
    hours = dict(mean_ei=40.0, median_ei=32.0, mean_ir=60.0, median_ir=40.0)
    assert step(beta=0.5, **hours) == 8 * step(beta=4.0)


def test_default_step_counts_the_contacts_of_connected_nodes():
    model, ring = _model(beta=1.0), _ring()
    assert default_time_step(model, ring) == 0.5
    # More contacts, or closer ones, are the same as faster transmission.
    weak = _model(beta=0.25)
    assert default_time_step(weak, ring) == 1.0
    assert default_time_step(weak, _ring(degree=32)) == 0.5
    assert default_time_step(weak, ring.with_weights(torch.full((256 * 8,), 4.0))) == 0.5
    # Isolated nodes do not dilute them.
    source, target = _ring(n=64).edge_index
    sparse = fs.from_edges(torch.stack([source, target]), num_nodes=5_000, symmetric=False)
    assert default_time_step(model, sparse) == 0.5
    # 40 contacts of weight 0.1 give exactly one day, apart from rounding in fp32.
    many = _ring(degree=40).with_weights(torch.full((256 * 40,), 0.1))
    assert default_time_step(model, many) == 1.0


@pytest.mark.parametrize(
    ("degree", "overrides"),
    [
        (8, {}),
        (8, {"beta": 4.0}),
        (64, {}),
        (8, dict(beta=1.5, mean_ei=24.0, median_ei=23.0, mean_ir=1.0, median_ir=0.9)),
        (8, {"beta": 10.0, "transmission_mode": "age_dependent"}),
    ],
    ids=["moderate", "fast transmission", "many contacts", "short infectious", "age-dependent"],
)
def test_default_step_keeps_the_stepping_error_small(degree, overrides):
    """An eightfold finer step hardly moves the epidemic, given the same draws."""
    n, model = 2_000, _model(**overrides)
    graph = fs.regular_graph(n, degree=degree, seed=0, device="cpu")
    when = np.linspace(0.0, 8.0 * (model.mean_ei + model.mean_ir), 400)

    def average_counts(time_step=None):
        engine, counts = RenewalEngineFixedStep(graph, model, time_step=time_step, seed=1), []
        for episode in range(4):
            engine.reset(episode=episode)
            engine.seed_infection(n // 50)
            engine.simulate_until(when[-1])
            counts.append(engine.counts_at(when).numpy())
        return np.mean(counts, axis=0) / n, engine.time_step

    default, time_step = average_counts()
    finer, _ = average_counts(time_step / 8)
    assert default[-1, 0] < 0.2  # most nodes were infected
    assert np.abs(default - finer)[:, [0, 2]].max() < 0.0045


# ---- engine behaviour ------------------------------------------------------
def _started(seed=7, time_step=None, nodes=300, **model):
    engine = RenewalEngineFixedStep(
        _graph(_contacts(nodes)), _model(**model), time_step=time_step, seed=seed
    )
    engine.seed_infection(20)
    return engine


def test_counts_at_any_past_time_match_the_states_seen_while_stepping():
    engine, seen = _started(time_step=0.3), []
    for _ in range(40):
        seen.append(engine.count_by_state())
        assert torch.equal(torch.bincount(engine.state, minlength=4), seen[-1])
        assert engine.count_infected() == int(seen[-1][2])
        elapsed, state = engine.step()
        assert elapsed == 0.3 and torch.equal(state, engine.state)
    seen.append(engine.count_by_state())
    boundaries = 0.3 * np.arange(41)
    assert torch.equal(engine.counts_at(boundaries), torch.stack(seen))
    # Any order, and between steps.
    shuffled = torch.tensor([engine.current_time, 5.17, 0.0, 5.17])
    counts = engine.counts_at(shuffled)
    assert torch.equal(counts[[0, 2]], torch.stack([seen[-1], seen[0]]))
    assert int(counts[1, 0]) == int((engine.infected_at > 5.17).sum())
    assert torch.equal(counts[1], counts[3])
    for bad in (-0.1, engine.current_time + 0.1, math.nan):
        with pytest.raises(ValueError, match="between 0 and"):
            engine.counts_at([bad])


def test_state_and_age_follow_the_event_times():
    engine = _started()
    state, age = _mixed_start(300)
    engine.set_initial_state(state, age)
    assert torch.equal(engine.state, state)
    torch.testing.assert_close(engine.age, age)
    engine.simulate_until(6.0)
    entered = torch.stack([torch.zeros(300)] + [getattr(engine, name) for name in EVENTS])
    current = entered.gather(0, engine.state.long()[None])[0]
    torch.testing.assert_close(engine.age, 6.0 - current)


def test_reset_repeats_and_episodes_and_seeds_differ():
    engine = _started()
    engine.simulate_until(30.0)
    first = _event_times(engine)

    def again(episode=None):
        engine.reset(episode=episode)
        assert engine.current_time == 0.0 and int(engine.state.sum()) == 0
        engine.seed_infection(20)
        engine.simulate_until(30.0)
        return _event_times(engine)

    np.testing.assert_array_equal(again(), first)
    np.testing.assert_array_equal(again(episode=0), first)
    assert not np.array_equal(again(episode=1), first)

    engine.reseed(8)
    np.testing.assert_array_equal(again(), _run_to_30(_started(seed=8)))
    assert engine.seed == 8


def _run_to_30(engine):
    engine.simulate_until(30.0)
    return _event_times(engine)


def test_seeding_during_a_run_leaves_everyone_else_alone():
    engine = _started()
    engine.simulate_until(8.0)
    before = _event_times(engine)
    engine.seed_infection(30)
    after = _event_times(engine)
    moved = after[0] == 8.0
    assert moved.sum() == 30
    np.testing.assert_array_equal(after[:, ~moved], before[:, ~moved])
    assert (after[1:, moved] > 8.0).all()


def test_reseeding_during_a_run_keeps_the_past_and_redraws_the_future():
    engine = _started()
    engine.simulate_until(8.0)
    before = _event_times(engine)
    engine.reseed(1)
    after = _event_times(engine)
    past = before <= 8.0
    np.testing.assert_array_equal(after[past], before[past])
    future = ~past & np.isfinite(before)
    assert (after[future] > 8.0).all() and (after[future] != before[future]).all()
    # Nobody still susceptible has already received the dose that infects them.
    assert bool((_received(engine) < engine._threshold)[engine.state == 0].all())
    engine.simulate_until(40.0)
    assert int(engine.count_by_state().sum()) == 300
    assert engine.count_by_state()[3] > 100


def test_no_transmission_without_edges_or_beta():
    lonely = fs.from_csr(torch.zeros(51, dtype=torch.int32), torch.zeros(0, dtype=torch.int32))
    for graph, beta in ((lonely, 5.0), (_graph(_contacts(50)), 0.0)):
        engine = RenewalEngineFixedStep(graph, _model(beta=beta), seed=0)
        engine.seed_infection(10, state=2)
        engine.simulate_until(20.0)
        assert int(engine.count_by_state()[0]) == 40


def test_guards():
    graph = _graph(_contacts(50))

    class Custom(fs.SEIRModel):
        pass

    for model in (Custom(), fs.SIRModel()):
        with pytest.raises(TypeError, match="built-in SEIRModel"):
            RenewalEngineFixedStep(graph, model)
    for time_step in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="time_step"):
            RenewalEngineFixedStep(graph, _model(), time_step=time_step)

    engine = RenewalEngineFixedStep(graph, _model(), time_step=2.0**-10)
    with pytest.raises(OverflowError, match="longer time_step"):
        engine.simulate_until(1_000.0)
    assert engine.current_time == 0.0
    graph.weights_storage[0] += 1.0
    with pytest.raises(RuntimeError):
        engine.step()


# ---- Triton kernels --------------------------------------------------------
_KERNEL_SCRIPT = """
import contextlib
import torch
import flashspread as fs
from flashspread.engines import RenewalEngineFixedStep, RenewalEngineFixedStepFused
from tests.test_fixed_step import EVENTS, _contacts, _graph, _mixed_start, _model

class Window:
    def replay(self):
        for offset in range(4):
            self.engine._launch_kernels(offset)

# Interpreted kernels run at once and on host tensors, so stand in for CUDA Graphs.
torch.cuda.device = torch.cuda.graph = contextlib.nullcontext
torch.cuda.CUDAGraph = Window

n = 140
weighted = _graph(_contacts(n))
unit = fs.regular_graph(n, degree=6, algorithm="circulant", device="cpu")
for graph, beta, latent in ((weighted, 0.1, {}), (unit, 0.3, dict(mean_ei=0.2, median_ei=0.1))):
    if "{mode}" == "age_dependent":
        beta *= 4
    model = _model(beta=beta, transmission_mode="{mode}", **latent)
    engines = [RenewalEngineFixedStep(graph, model, time_step=0.9, seed=3)]
    for strategy, window in (("thread", None), ("thread", 4), ("warp", None)):
        engines.append(RenewalEngineFixedStepFused(
            graph, model, device="cpu", time_step=0.9, seed=3, csr_strategy=strategy,
            use_cuda_graph=window is not None, steps_per_launch=window or 1,
        ))
    engines[2]._window.engine = engines[2]
    for engine in engines:
        engine.set_initial_state(*_mixed_start(n))
        already = int((engine.state > 0).sum())
        engine.simulate_until(9.0)
    reference = torch.stack([getattr(engines[0], name) for name in EVENTS])
    new = int(torch.isfinite(reference[0]).sum()) - already
    assert engines[0].total_steps == 10 and new > 10, new
    for engine in engines[1:]:
        times = torch.stack([getattr(engine, name) for name in EVENTS])
        name = engine.csr_strategy, engine.steps_per_launch
        assert torch.equal(torch.isinf(times), torch.isinf(reference)), name
        finite = torch.isfinite(times)
        error = float((times - reference)[finite].abs().max())
        assert error < 1e-4, (name, error)
"""


@requires_triton_interpreter
@pytest.mark.parametrize("transmission", MODES)
def test_kernels_reproduce_the_reference_engine(transmission):
    result = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT.replace("{mode}", transmission)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("transmission", MODES)
@pytest.mark.parametrize("traversal", ["thread", "warp"])
def test_cuda_execution_reproduces_the_reference_engine(transmission, traversal):
    n = 2_000
    graph, model = _graph(_contacts(n), device="cuda"), _model(beta=0.1)
    times, trajectories = {}, {}
    for name, options in {
        "reference": dict(backend="reference"),
        "eager": dict(execution="eager", traversal=traversal),
        "graph": dict(execution="cuda_graph", traversal=traversal, batch_steps=4),
    }.items():
        config = EngineConfig(stepping="fixed", transmission=transmission, **options)
        sim = fs.Simulator(graph, model, device="cuda", seed=3, config=config)
        sim.set_initial_state(*_mixed_start(n))
        # Seven full windows of four steps and two single ones.
        trajectories[name] = sim.run(until=30.0)
        assert sim.engine.total_steps == 30
        times[name] = torch.stack([getattr(sim.engine, event) for event in EVENTS])
    assert torch.equal(times["eager"], times["graph"])
    np.testing.assert_array_equal(trajectories["eager"].counts, trajectories["graph"].counts)
    finite = torch.isfinite(times["reference"])
    assert torch.equal(torch.isfinite(times["eager"]), finite)
    torch.testing.assert_close(
        times["eager"][finite], times["reference"][finite], rtol=0.0, atol=1e-3
    )


@pytest.mark.gpu
def test_cuda_default_is_a_captured_window():
    graph = _graph(_contacts(500), device="cuda")
    sim = fs.Simulator(graph, _model(), device="cuda", seed=0).seed_infection(20)
    assert type(sim.engine).__name__ == "RenewalEngineFixedStepFused"
    assert sim.steps_per_launch == 10 and sim.step() == 10.0
    assert sim.run(until=12.5).times[-1] == 13.0


# ---- configuration and facade ----------------------------------------------
def test_simulator_samples_exactly_and_continues():
    graph = _graph(_contacts(300))
    sim = fs.Simulator(
        graph, _model(), device="cpu", seed=7, config=EngineConfig(stepping="fixed")
    ).seed_infection(20)
    assert type(sim.engine) is RenewalEngineFixedStep
    first = sim.run(until=9.5, record_every=0.4)
    np.testing.assert_allclose(first.times, np.append(0.4 * np.arange(25), 10.0))
    np.testing.assert_array_equal(first.counts, sim.engine.counts_at(first.times).numpy())
    assert (first.counts.sum(axis=1) == 300).all()
    with pytest.raises(RuntimeError, match="initial condition"):
        sim.seed_infection(1)
    second = sim.run(until=30.0)
    np.testing.assert_allclose(second.times, np.arange(10.0, 31.0))
    np.testing.assert_array_equal(second.counts[0], first.counts[-1])
    assert len(sim.run(until=30.0)) == 1

    engine = _started()
    engine.simulate_until(30.0)
    np.testing.assert_array_equal(_event_times(sim.engine), _event_times(engine))


def _plan(device, model=None, **options):
    model = model or _model()
    return EngineConfig(stepping="fixed", **options)._resolve_plan(
        torch.device(device), markovian=model.is_markovian, model=model
    )


def test_config_resolves_to_the_fixed_step_family():
    plan = _plan("cuda")
    assert plan.family == "fixed_step"
    assert plan.options == {
        "use_fused": True,
        "use_cuda_graph": True,
        "transmission_mode": "constant",
        "csr_strategy": "auto",
        "steps_per_launch": 10,
        "time_step": None,
    }
    plan = _plan(
        "cuda", execution="eager", traversal="warp", transmission="age_dependent",
        batch_steps=3, time_step=0.5,
    )
    assert plan.options["use_cuda_graph"] is False
    assert plan.options["csr_strategy"] == "warp"
    assert plan.options["transmission_mode"] == "age_dependent"
    assert (plan.options["steps_per_launch"], plan.options["time_step"]) == (3, 0.5)
    assert _plan("cpu").options["use_fused"] is False


def test_transmission_override_reaches_the_engine_but_not_the_callers_model():
    model = _model()
    sim = fs.Simulator(
        _graph(_contacts(50)), model, device="cpu",
        config=EngineConfig(stepping="fixed", transmission="age_dependent", time_step=0.5),
    )
    assert sim.engine._age_dependent and sim.engine.time_step == 0.5
    assert model.transmission_mode == "constant"


def _family(model, device="cuda", **options):
    return EngineConfig(**options)._resolve_plan(
        torch.device(device), markovian=model.is_markovian, model=model
    ).family


def test_auto_takes_fixed_steps_for_the_built_in_seir_model_only():
    class Custom(fs.SEIRModel):
        pass

    assert EngineConfig().stepping == "auto"
    for device in ("cpu", "cuda"):
        assert _family(_model(), device) == "fixed_step"
        assert _family(_model(), device, stepping="adaptive") == "renewal"
        assert _family(Custom(), device) == "renewal"
        assert _family(fs.SISModel(), device) == _family(fs.SIRModel(), device) == "markovian"
    options = dict(execution="eager", traversal="warp", transmission="age_dependent")
    assert _family(_model(), batch_steps=2, **options) == "fixed_step"

    graph = _graph(_contacts(50))
    assert type(fs.Simulator(graph, _model(), device="cpu").engine) is RenewalEngineFixedStep
    legacy = fs.Simulator(graph, _model(), device="cpu", epsilon=0.03)
    assert type(legacy.engine) is RenewalEngine
    # The legacy factories only know adaptive steps.
    resolved = EngineConfig().resolve(torch.device("cpu"), markovian=False, model=_model())
    assert (resolved["epsilon"], resolved["tau_max"], resolved["steps_per_launch"]) == (
        0.03, 0.1, 50,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"epsilon": 0.03},  # the default value, but asked for
        {"tau_max": 0.1},
        {"compact": True},
        {"precision": "mixed"},
        {"traversal": "merge"},
        {"nodes_per_block": 4},
    ],
    ids=lambda options: next(iter(options)),
)
def test_adaptive_settings_select_adaptive_steps_or_are_rejected(options):
    assert _family(_model(), **options) == "renewal"
    for request in ({"stepping": "fixed"}, {"time_step": 0.5}):
        with pytest.raises(ValueError, match=f"do not support {next(iter(options))}"):
            EngineConfig(**request, **options)


def test_config_rejects_impossible_steps():
    for options, message in (
        ({"stepping": "adaptive", "time_step": 1.0}, "time_step has no effect"),
        ({"stepping": "leap"}, "stepping must be one of"),
        ({"time_step": 0.0}, "time_step must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            EngineConfig(**options)


def test_config_rejects_unsupported_models_and_devices():
    class Custom(fs.SEIRModel):
        pass

    for model in (Custom(), fs.SIRModel(), fs.SISModel()):
        with pytest.raises(TypeError, match="built-in SEIRModel"):
            _plan("cpu", model=model)
        with pytest.raises(TypeError, match="built-in SEIRModel"):
            _family(model, time_step=0.5)
    for device, options in (
        ("cpu", {"backend": "fused"}),
        ("cpu", {"execution": "cuda_graph"}),
        ("cpu", {"traversal": "warp"}),
        ("cuda", {"backend": "reference", "execution": "cuda_graph"}),
    ):
        with pytest.raises(ValueError):
            _plan(device, **options)
    with pytest.raises(ValueError, match="no legacy factory arguments"):
        EngineConfig(stepping="fixed").resolve(
            torch.device("cpu"), markovian=False, model=_model()
        )


def test_cpu_run_does_not_load_triton():
    script = """
import sys
import flashspread as fs
graph = fs.regular_graph(64, degree=4, algorithm="circulant", device="cpu")
sim = fs.Simulator(graph, fs.SEIRModel(), device="cpu").seed_infection(4)
sim.run(until=5.0)
assert type(sim.engine).__name__ == "RenewalEngineFixedStep"
assert "triton" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
