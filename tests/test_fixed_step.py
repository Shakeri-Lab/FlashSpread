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
from flashspread.engines import RenewalEngine, RenewalEngineFixedStep, create_ensemble_engine
from flashspread.engines.renewal_fixed_step import DOSE_UNITS, default_time_step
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
    follows from a division. Constant transmission, from time zero.
    """
    infected, infectious, recovered = _event_times(engine)
    threshold = engine._threshold.double().numpy() / DOSE_UNITS
    latent, period = engine._latent.double().numpy(), engine._infectious.double().numpy()
    beta, now = engine.model.beta, 0.0
    dose = np.zeros(len(contacts))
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
def _run_and_solve(time_step, n=400, seed=4, **overrides):
    """Event times of a run to the end, and the exact ones for the same random numbers."""
    contacts = _contacts(n)
    engine = RenewalEngineFixedStep(
        _graph(contacts), _model(beta=0.1, **overrides), time_step=time_step, seed=seed
    )
    engine.set_initial_state(*_mixed_start(n))
    exact = _exact_event_times(contacts, engine)
    engine.simulate_until(150.0)
    return engine, exact


@pytest.mark.parametrize("time_step", [None, 1.0, 0.3])
def test_event_times_are_those_of_the_exact_solution(time_step):
    engine, exact = _run_and_solve(time_step)
    times, ever = _event_times(engine), np.isfinite(exact)
    np.testing.assert_array_equal(np.isfinite(times), ever)
    assert 200 < ever[0].sum() < 400
    error = np.abs(times[:, ever[0]] - exact[:, ever[0]])
    assert np.median(error) < 1e-5
    assert (error > 1e-3).mean() < 0.01


def test_the_error_vanishes_with_the_step_and_the_engine_can_see_it():
    """With latent periods far below the step, chains of infections hide within a step."""
    late, seen = [], []
    for time_step in (2.0, 0.5, 0.125):
        engine, exact = _run_and_solve(time_step, mean_ei=0.4, median_ei=0.2)
        times, ever = _event_times(engine), np.isfinite(exact)
        # Whatever the step, the same nodes are infected.
        np.testing.assert_array_equal(np.isfinite(times), ever)
        late.append((np.abs(times[0, ever[0]] - exact[0, ever[0]]) > 0.01).mean())
        errors = engine.infection_time_errors()
        assert float(errors.max()) <= 2 * time_step and not errors[engine._threshold == 0].any()
        seen.append(float((errors > 0.01).double().sum()) / ever[0].sum())
    assert late[0] > 0.3 > 10 * late[2], late
    assert seen[0] > 0.15 > 10 * seen[2], seen


@pytest.mark.parametrize("transmission", MODES)
def test_dose_integrates_the_model_hazard(transmission):
    """A source puts out ``beta`` times its infectious time or cumulative hazard."""
    model = _model(transmission_mode=transmission)
    engine = RenewalEngineFixedStep(_graph(_contacts(8)), model, seed=0)
    begin = torch.tensor([0.0, 0.0, 2.0, 5.0, 9.0, 11.0, 0.0, math.inf])
    end = torch.tensor([99.0, 4.0, 3.0, 99.0, 99.0, 99.0, 60.0, math.inf])
    ages = torch.tensor([10.0, 4.0, 1.0, 5.0, 1.0, 0.0, 10.0, 0.0], dtype=torch.float64)

    def integral(ages):
        if transmission == "constant":
            return ages
        fraction = (torch.arange(20_000, dtype=torch.float64) + 0.5) / 20_000
        hazard = lognormal_hazard_stable(
            ages[:, None] * fraction, model.infectious.mu, model.infectious.sigma
        )
        return ages * hazard.mean(1).nan_to_num()

    engine._infected_at.copy_(begin)
    engine._latent.zero_()
    engine._infectious.copy_((end - begin).nan_to_num())
    dose = engine._emitted(engine._windows(), engine._scale_time(10.0))
    torch.testing.assert_close(dose.double(), 0.25 * integral(ages), rtol=1e-4, atol=1e-6)
    # After a restart, only the dose put out since then counts.
    engine._origin = 3.0
    before = torch.minimum(torch.tensor(3.0), end).sub(begin).clamp_min(0.0).double()
    dose = engine._emitted(engine._windows(), engine._scale_time(10.0))
    expected = 0.25 * (integral(ages) - integral(before))
    torch.testing.assert_close(dose.double(), expected, rtol=1e-3, atol=1e-6)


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


def _assert_draws_follow_the_model(engine):
    """Whatever has just been drawn has the right law, given each node's past."""
    state, age = engine.state, engine.age

    def given_age(event, law, nodes):
        total = age + event - engine.current_time
        return (law.survival(total.double()) / law.survival(age.double()))[nodes]

    latent, infectious = engine.model.latent, engine.model.infectious
    # Nodes placed in I or R have no latent period of their own.
    drawn = state < 2
    for name, uniform in {
        "latent": latent.survival(engine._latent.double())[state == 0],
        "latent, given age": given_age(engine.infectious_at, latent, state == 1),
        "infectious": infectious.survival(engine._infectious.double())[drawn],
        "infectious, given age": given_age(engine.recovered_at, infectious, state == 2),
        "threshold": torch.exp(-engine._threshold.double() / DOSE_UNITS)[state == 0],
    }.items():
        assert len(uniform) > 1_000, name
        ranks = (torch.arange(len(uniform), dtype=torch.float64) + 0.5) / len(uniform)
        distance = float((uniform.sort().values - ranks).abs().max())
        # Kolmogorov-Smirnov, p = 0.001
        assert distance < 1.95 / len(uniform) ** 0.5, (name, distance)


@pytest.mark.parametrize(
    "laws",
    [
        {},
        dict(latent=fs.Gamma(mean=5.0, shape=3.0), infectious=fs.Exponential(7.0)),
        dict(latent=fs.Weibull(mean=5.0, shape=2.0),
             infectious=fs.Empirical(np.random.default_rng(0).gamma(4.0, 2.0, 300))),
    ],
    ids=["log-normal", "gamma and exponential", "Weibull and observed"],
)
def test_draws_follow_the_model_at_the_start_and_during_a_run(laws):
    n = 30_000
    graph = fs.regular_graph(n, degree=4, algorithm="circulant", device="cpu")
    engine = RenewalEngineFixedStep(graph, fs.SEIRModel(beta=0.25, **laws), seed=2)
    engine.set_initial_state(torch.arange(n) % 3, torch.linspace(0.0, 12.0, n))
    _assert_draws_follow_the_model(engine)
    # By now, nodes with a low threshold or a short holding time have moved on. A redraw
    # must not let the remaining nodes keep their high values.
    engine.simulate_until(4.0)
    engine.reseed(3)
    _assert_draws_follow_the_model(engine)


# ---- default step ----------------------------------------------------------
def test_default_step_is_a_short_latent_period():
    def step(**overrides):
        return default_time_step(_model(**overrides))

    assert step() == 2.0
    # The 15% quantile of the latent period, rounded down to a power of two.
    for mean, median, expected in ((4.001, 4.0, 2.0), (4.4, 4.2, 2.0), (6.0, 5.7, 4.0),
                                   (50.0, 40.0, 16.0), (0.5, 0.4, 0.125), (9.0, 1.0, 0.0625)):
        quantile = median * math.exp(-1.0364 * math.sqrt(2 * math.log(mean / median)))
        assert expected <= quantile < 2 * expected
        assert step(mean_ei=mean, median_ei=median) == expected
    # Transmission and the infectious period do not matter.
    assert step(beta=50.0, mean_ir=0.2, median_ir=0.1) == 2.0
    # Nor does the unit of time.
    assert step(mean_ei=40.0, median_ei=32.0) == 8 * step()


@pytest.mark.parametrize(
    ("degree", "overrides"),
    [
        (8, {}),
        (8, {"beta": 4.0}),
        (64, {}),
        (8, dict(beta=1.5, mean_ei=24.0, median_ei=23.0, mean_ir=1.0, median_ir=0.9)),
        (8, {"beta": 10.0, "transmission_mode": "age_dependent"}),
        (8, dict(mean_ei=8.0, median_ei=3.0)),
    ],
    ids=["moderate", "fast transmission", "many contacts", "short infectious",
         "age-dependent", "spread-out latent period"],
)
def test_default_step_keeps_the_stepping_error_small(degree, overrides):
    """An eightfold finer step hardly moves the epidemic, given the same draws."""
    n, model = 4_000, _model(**overrides)
    graph = fs.regular_graph(n, degree=degree, seed=0, device="cpu")
    when = np.linspace(0.0, 8.0 * (model.mean_ei + model.mean_ir), 400)

    def counts(time_step=None):
        engine = RenewalEngineFixedStep(graph, model, time_step=time_step, seed=1)
        engine.seed_infection(n // 50)
        engine.simulate_until(when[-1])
        return engine.counts_at(when).numpy() / n, engine

    default, engine = counts()
    finer, reference = counts(engine.time_step / 8)
    assert default[-1, 0] < 0.2  # most nodes were infected
    assert np.abs(default - finer).max() < 0.0021
    assert torch.equal(torch.isinf(engine.infected_at), torch.isinf(reference.infected_at))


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


def test_results_never_change_once_returned():
    """Stopping anywhere, reading, and going on gives the bits of an uninterrupted run."""
    whole = _started()
    whole.simulate_until(40.0)
    engine, seen = _started(), []
    for until in (0.7, 6.0, 6.5, 13.0, 40.0):
        engine.simulate_until(until)
        now = _event_times(engine)
        assert engine.current_time == until and (now[0][np.isfinite(now[0])] <= until).all()
        seen.append((until, now, engine.counts_at([until / 2, until])))
    np.testing.assert_array_equal(now, _event_times(whole))
    for until, times, counts in seen:
        infected = times[0] <= until
        np.testing.assert_array_equal(times[:, infected], now[:, infected])
        assert torch.equal(counts, engine.counts_at([until / 2, until]))
    engine.simulate_until(20.0)  # the past: nothing happens
    assert engine.current_time == 40.0


def test_stopping_early_changes_nothing(monkeypatch):
    until = 400.0
    engine = _started(beta=0.03)
    engine.simulate_until(until)
    assert engine._over and 100 < int(engine.count_by_state()[3]) < 250
    monkeypatch.setattr(RenewalEngineFixedStep, "_can_go_on", lambda self: True)
    untiring = _started(beta=0.03)
    untiring.simulate_until(until)
    assert not untiring._over
    np.testing.assert_array_equal(_event_times(engine), _event_times(untiring))
    # New infections wake the engine up.
    engine.seed_infection(5)
    engine.simulate_until(until + 30.0)
    assert int((engine.infected_at == until).sum()) == 5
    assert int((engine.infected_at > until).sum()) > 0


def test_seeding_during_a_run_leaves_everyone_else_alone():
    engine, alone = _started(), _started()
    for each in (engine, alone):
        each.simulate_until(7.3)
    before = _event_times(engine)
    engine.seed_infection(30)
    after = _event_times(engine)
    moved = after[0] == np.float32(7.3)
    assert moved.sum() == 30
    np.testing.assert_array_equal(after[:, ~moved], before[:, ~moved])
    assert (after[1:, moved] > 7.3).all()
    engine.simulate_until(40.0)
    assert int(engine.count_by_state().sum()) == 300 and engine.count_by_state()[3] > 100

    # Seeding nobody only makes the steps start over at 7.3. That moves no event.
    interrupted = _started()
    interrupted.simulate_until(7.3)
    interrupted.seed_infection(0)
    for each in (interrupted, alone):
        each.simulate_until(40.0)
    times, expected = _event_times(interrupted), _event_times(alone)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(times), finite)
    assert np.abs(times[finite] - expected[finite]).max() < 2e-3


def test_reseeding_during_a_run_keeps_the_past_and_redraws_the_future():
    engine = _started()
    engine.simulate_until(8.0)
    before, threshold = _event_times(engine), engine._threshold.clone()
    engine.reseed(engine.seed)  # the same seed again must not repeat used numbers
    after = _event_times(engine)
    past = before <= 8.0
    np.testing.assert_array_equal(after[past], before[past])
    future = ~past & np.isfinite(before)
    assert (after[future] > 8.0).all() and (after[future] != before[future]).all()
    susceptible = engine.state == 0
    assert (engine._threshold[susceptible] != threshold[susceptible]).all()
    engine.simulate_until(40.0)
    np.testing.assert_array_equal(_event_times(engine)[past], before[past])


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
from flashspread.engines import (
    RenewalEngineFixedStep, RenewalEngineFixedStepFused, _fixed_step_batch as batch
)
from tests.test_fixed_step import EVENTS, _contacts, _graph, _mixed_start, _model

class Window:
    def replay(self):
        for offset in range(4):
            self.batch._launch_step(offset)
        self.batch._step.add_(4)

# Interpreted kernels run at once and on host tensors, so stand in for CUDA Graphs.
torch.cuda.device = torch.cuda.graph = contextlib.nullcontext
torch.cuda.CUDAGraph = Window
batch._LIST_PROGRAMS = 2        # so that a program works on several blocks of the list
batch._HUB = 12                 # the weighted graph has two hubs, but none this large
batch._ENTRIES_PER_CHECK = 1    # look after every window whether the epidemic is over

age_dependent, n = {age_dependent}, {n}
weighted = _graph(_contacts(n))
unit = fs.regular_graph(n, degree=6, algorithm="circulant", device="cpu")
for graph, beta, latent in ((weighted, 0.1, dict()), (unit, 0.3, dict(mean_ei=0.4, median_ei=0.2))):
    model = _model(beta=beta * (4 if age_dependent else 1), **latent,
                   transmission_mode="age_dependent" if age_dependent else "constant")
    results = []
    for strategy, listed, window in (
        (None, False, 0), ("thread", False, 0), ("thread", True, 4),
        ("degree", False, 4), ("degree", True, 0),
    ):
        batch._MAX_SOLVED_AT_ONCE = 0 if listed else 1 << 20
        batch._MAX_SOLVED_AT_ONCE_WITH_HUBS = batch._MAX_SOLVED_AT_ONCE
        options = dict(time_step=0.9, seed=3)
        if strategy is None:
            engine = RenewalEngineFixedStep(graph, model, **options)
        else:
            engine = RenewalEngineFixedStepFused(
                graph, model, device="cpu", csr_strategy=strategy, **options,
                use_cuda_graph=window > 0, steps_per_launch=window or 1,
            )
            if window:
                engine._batch._captured.batch = engine._batch
            assert (engine._batch._tiles[0][2:4] == (1, 512)) == (
                strategy == "degree" and graph is weighted
            )
        engine.set_initial_state(*_mixed_start(n))
        engine.simulate_until(8.2)
        engine.seed_infection(5)       # a change during the run
        engine.simulate_until({until})
        times = torch.stack([getattr(engine, name) for name in EVENTS])
        others = engine.age, engine.infection_time_errors(), engine.state
        results.append((times, engine.counts_at([0.0, 3.3, 8.2, {until}] * 9), others))
        if strategy is not None and {until} > 100:
            assert engine._batch.is_over
    (reference, counts, observed), others = results[0], results[1:]
    assert int(counts[3, 0]) < 0.8 * n, counts[3]
    for times, counted, values in others:
        assert torch.equal(torch.isinf(times), torch.isinf(reference))
        if age_dependent:              # logarithms differ in the last bits
            finite = torch.isfinite(times)
            assert float((times - reference)[finite].abs().max()) < 1e-4
            assert torch.equal(times, others[0][0])
        else:
            assert torch.equal(times, reference)
            assert torch.equal(counted, counts)
            assert all(map(torch.equal, values, observed))
"""


@requires_triton_interpreter
@pytest.mark.parametrize(
    ("age_dependent", "n", "until"), [(False, 140, 20.0), (False, 60, 150.0), (True, 70, 14.0)]
)
def test_kernels_reproduce_the_reference_engine(age_dependent, n, until):
    script = _KERNEL_SCRIPT.replace("{age_dependent}", str(age_dependent))
    result = subprocess.run(
        [sys.executable, "-c", script.replace("{n}", str(n)).replace("{until}", str(until))],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("transmission", MODES)
@pytest.mark.parametrize("weighted", [False, True])
def test_a_gpu_gives_the_same_bits_as_a_cpu(transmission, weighted, monkeypatch):
    from flashspread.engines import _fixed_step_batch as batch

    n = 5_000
    graph = _graph(_contacts(n)) if weighted else fs.regular_graph(n, degree=8, seed=1, device="cpu")
    model = _model(beta=0.1 if weighted else 0.25)
    times, trajectories = [], []
    for device, listed, options in (
        ("cpu", False, {}),
        ("cuda", False, dict(backend="reference")),
        ("cuda", False, dict(execution="eager", traversal="degree")),
        ("cuda", False, dict(execution="cuda_graph", traversal="thread", batch_steps=4)),
        ("cuda", True, dict(execution="cuda_graph")),
        ("cuda", True, dict(execution="cuda_graph", traversal="degree")),
    ):
        for limit in ("_MAX_SOLVED_AT_ONCE", "_MAX_SOLVED_AT_ONCE_WITH_HUBS"):
            monkeypatch.setattr(batch, limit, 0 if listed else 1 << 20)
        config = EngineConfig(stepping="fixed", transmission=transmission, **options)
        sim = fs.Simulator(graph.csr.to(device), model, device=device, seed=3, config=config)
        sim.seed_infection(50)
        trajectories.append(sim.run(until=45.0))
        times.append(torch.stack([getattr(sim.engine, event) for event in EVENTS]).cpu())
    for other, trajectory in zip(times[1:], trajectories[1:]):
        if transmission == "constant":
            assert torch.equal(other, times[0])
            np.testing.assert_array_equal(trajectory.counts, trajectories[0].counts)
        else:
            finite = torch.isfinite(times[0])
            assert torch.equal(torch.isfinite(other), finite)
            torch.testing.assert_close(other[finite], times[0][finite], rtol=0.0, atol=1e-3)
            assert torch.equal(other, times[2]) or other is times[1]


@pytest.mark.gpu
def test_cuda_default_is_a_captured_window():
    graph = _graph(_contacts(500), device="cuda")
    sim = fs.Simulator(graph, _model(), device="cuda", seed=0).seed_infection(20)
    assert type(sim.engine).__name__ == "RenewalEngineFixedStepFused"
    assert sim.steps_per_launch == 10 and sim.step() == 20.0
    assert sim.run(until=33.5).times[-1] == 33.5


# ---- configuration and facade ----------------------------------------------
def test_simulator_samples_exactly_and_continues():
    graph = _graph(_contacts(300))
    sim = fs.Simulator(
        graph, _model(), device="cpu", seed=7, config=EngineConfig(stepping="fixed")
    ).seed_infection(20)
    assert type(sim.engine) is RenewalEngineFixedStep
    first = sim.run(until=9.5, record_every=0.4)
    np.testing.assert_allclose(first.times, np.append(0.4 * np.arange(24), 9.5))
    np.testing.assert_array_equal(first.counts, sim.engine.counts_at(first.times).numpy())
    assert (first.counts.sum(axis=1) == 300).all()
    with pytest.raises(RuntimeError, match="initial condition"):
        sim.seed_infection(1)
    second = sim.run(until=30.0)
    np.testing.assert_allclose(second.times, np.append(np.arange(9.5, 30.0), 30.0))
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
        "cuda", execution="eager", traversal="degree", transmission="age_dependent",
        batch_steps=3, time_step=0.5,
    )
    assert plan.options["use_cuda_graph"] is False
    assert plan.options["csr_strategy"] == "degree"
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
    options = dict(execution="eager", traversal="degree", transmission="age_dependent")
    assert _family(_model(), batch_steps=2, **options) == "fixed_step"

    graph = _graph(_contacts(50))
    assert type(fs.Simulator(graph, _model(), device="cpu").engine) is RenewalEngineFixedStep
    with pytest.warns(DeprecationWarning):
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
        {"traversal": "warp"},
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
        ({"stepping": "adaptive", "traversal": "degree"}, "'degree' has no effect"),
        ({"epsilon": 0.03, "traversal": "degree"}, "do not support epsilon"),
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
        ("cpu", {"traversal": "degree"}),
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
