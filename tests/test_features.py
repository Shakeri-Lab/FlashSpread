"""Schedules, holding times, interventions, and SIR, against an exact solution."""

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import flashspread as fs
from flashspread.engines import renewal_fixed_step as fixed_step
from flashspread.engines import (
    RenewalEngineFixedStep,
    create_ensemble_engine,
    create_renewal_engine,
)
from flashspread.engines.renewal_fixed_step import (
    DOSE_UNITS,
    default_time_step,
    renewed_uniforms,
    stream_keys,
)

from .conftest import requires_triton_interpreter
from .test_fixed_step import _contacts, _graph

WEEK = fs.Schedule([0, 5], [1.0, 0.4], period=7)
LOCKDOWN = fs.Schedule([0, 12, 26.5], [1.0, 0.2, 0.7])
FEATURES = {
    "schedule": dict(beta=0.12 * WEEK * LOCKDOWN),
    "holding times": dict(latent=fs.Gamma(5.0, shape=3.0), infectious=fs.Weibull(7.0, shape=2.0)),
    "isolation": dict(interventions=[fs.Isolation(after=1.5, share=0.6, start=10.0)]),
    "leaky vaccine": dict(interventions=[fs.Vaccination(time=9.3, share=0.6, efficacy=0.8)]),
    "two vaccines": dict(
        interventions=[
            fs.Vaccination(time=14.0, share=0.5, efficacy=0.7, leaky=False),
            fs.Vaccination(time=0.0, share=1.0, efficacy=0.6, nodes=range(60)),
        ]
    ),
    "no latent period": dict(
        beta=0.08 * LOCKDOWN,
        latent=fs.Fixed(0.0),
        infectious=fs.Exponential(6.0),
        interventions=[fs.Vaccination(time=8.0, share=0.4, efficacy=0.7)],
    ),
    "layers": dict(
        beta={"work": 0.15 * WEEK * LOCKDOWN, "home": 0.11},
        interventions=[
            fs.Isolation(after=1.0, share=0.7, layers="work"),
            fs.Vaccination(time=11.0, share=0.3, efficacy=0.6),
        ],
    ),
    "layers without a latent period": dict(
        beta={"home": 0.04, "work": 0.1 * LOCKDOWN},
        latent=fs.Fixed(0.0),
        infectious=fs.Weibull(6.0, shape=1.5),
    ),
    "everything": dict(
        beta=0.15 * LOCKDOWN,
        latent=fs.Fixed(3.0),
        infectious=fs.Exponential(8.0),
        interventions=[
            fs.Vaccination(time=5.5, share=0.3, efficacy=0.5),
            fs.Isolation(after=3.0, share=0.5),
            fs.Vaccination(time=21.0, share=0.4),
        ],
    ),
}


WANING = {
    "short immunity": dict(beta=0.06, immunity=fs.Gamma(30.0, shape=4.0)),
    "exponential immunity": dict(beta=0.06, immunity=fs.Exponential(25.0)),
    "without a latent period": dict(
        beta=0.09, latent=fs.Fixed(0.0), infectious=fs.Exponential(6.0),
        immunity=fs.Weibull(25.0, shape=3.0),
    ),
    "layers and interventions": dict(
        beta={"work": 0.12 * WEEK * LOCKDOWN, "home": 0.05},
        immunity=fs.LogNormal(45.0, 40.0),
        interventions=[
            fs.Vaccination(time=50.5, share=0.5, efficacy=0.7),
            fs.Isolation(after=2.0, share=0.5, layers="work"),
            fs.Vaccination(time=90.0, share=0.2, leaky=False, efficacy=0.9),
        ],
    ),
}


def _model(**overrides):
    laws = dict(latent=fs.LogNormal(5.0, 4.0), infectious=fs.LogNormal(7.5, 5.0))
    return fs.SEIRModel(**{"beta": 0.1, **laws, **overrides})


def _split(contacts):
    """Divide contacts between home, with nodes of nearby numbers, and work."""
    number = np.arange(len(contacts))
    near = np.abs(number[:, None] // 7 - number // 7) <= 2
    near |= (number[:, None] + number) % 3 == 0
    return {"home": np.where(near, contacts, 0.0), "work": np.where(near, 0.0, contacts)}


def _contact_graph(contacts, name):
    if isinstance({**FEATURES, **WANING}[name].get("beta"), dict):
        return fs.layers(**{layer: _graph(part) for layer, part in _split(contacts).items()})
    return _graph(contacts)


def _exact_infection_times(contacts, engine, until):
    return _exact_run(contacts, engine, until)[0]


def _exact_run(contacts, engine, until, times=()):
    """Solve event by event for the random numbers of an engine at time zero.

    Between events every node receives dose at a constant rate, so the next infection
    follows from a division. An independent account of every feature.

    Returns when each node was last infected, how often it became susceptible again, and the
    number of nodes per compartment at each of ``times``.
    """
    n, model = len(contacts), engine.model
    betas, layers = {"all": model.beta}, {"all": contacts}
    if isinstance(model.beta, dict):
        betas, layers = model.beta, _split(contacts)
    isolated_layers = set(betas)
    infected = engine._infected_at.double().numpy().copy()
    threshold = engine._threshold.double().numpy() / DOSE_UNITS
    latent, period, *immune = (lasts.double().numpy().copy() for lasts in engine._lasting())
    immune = immune[0] if immune else np.full(n, np.inf)
    renewals, counts, times = np.zeros(n, dtype=np.int64), [], list(times)
    protection, sheds_for, isolation_start, changes, vaccinations = np.ones(n), period, 0.0, [], []
    for index, policy in enumerate(model.interventions):
        uniform = engine._policy_uniform(index).numpy()
        if isinstance(policy, fs.Isolation):
            isolation_start = policy.start
            isolated_layers = set(policy.layers or betas)
            sheds_for = np.where(uniform < policy.share, policy.after, np.inf)
        else:
            allowed = np.ones(n, bool)
            if policy.nodes is not None:
                allowed = np.isin(np.arange(n), policy.nodes)
            vaccinations.append((policy.time, policy, uniform, allowed))
    segments = {}
    for layer, beta in betas.items():
        segments[layer] = np.zeros(1), np.array([beta])
        if isinstance(beta, fs.Schedule):
            segments[layer] = beta.segments(1 << 14)[:2]
            starts = segments[layer][0]
            changes += starts[starts < until].astype(float).tolist()
    vaccinations.sort(key=lambda item: item[0])

    dose, now = np.zeros(n), 0.0
    while True:
        for node in np.flatnonzero(infected + latent + period + immune <= now):
            renewals[node] += 1
            uniforms = renewed_uniforms(
                torch.tensor([node]), stream_keys(engine._stream, engine._episode)[0],
                torch.tensor([renewals[node]]),
            )
            threshold[node] = float(torch.ceil(-torch.log(uniforms[0]) * DOSE_UNITS)) / DOSE_UNITS
            drawn = [law.draw(u).float().item() for law, u in zip(engine._laws, uniforms[1:])]
            latent[node], period[node], immune[node] = drawn
            infected[node], dose[node], protection[node] = np.inf, 0.0, 1.0
        while times and times[0] <= now:
            entered = [infected, infected + latent, infected + latent + period]
            compartment = sum((when <= now).astype(int) for when in entered)
            counts.append(np.bincount(compartment, minlength=4))
            times.pop(0)
        if now >= until:
            break
        while vaccinations and vaccinations[0][0] <= now:
            _, policy, uniform, allowed = vaccinations.pop(0)
            allowed &= np.isinf(infected)
            if policy.leaky:
                protection[allowed & (uniform < policy.share)] *= 1.0 - policy.efficacy
            else:
                protection[allowed & (uniform < policy.share * policy.efficacy)] = 0.0
        begin = infected + latent
        end = np.minimum(begin + period, np.maximum(begin + sheds_for, isolation_start))
        rate = np.zeros(n)
        for layer, (starts, rates) in segments.items():
            beta = rates[np.searchsorted(starts, now, side="right") - 1]
            stops = end if layer in isolated_layers else begin + period
            rate += protection * beta * (layers[layer] @ ((begin <= now) & (now < stops)))
        at_risk = np.isinf(infected) & (rate > 0)
        reached = np.full(n, np.inf)
        reached[at_risk] = now + (threshold - dose)[at_risk] / rate[at_risk]
        node = int(reached.argmin())
        others = np.concatenate(
            [begin, end, begin + period, begin + period + immune, changes, times[:1],
             [item[0] for item in vaccinations], [until]]
        )
        upcoming = min(reached[node], others[others > now].min())
        dose += rate * (upcoming - now)
        now = upcoming
        if reached[node] == upcoming:
            infected[node] = upcoming
    return np.where(infected <= until, infected, np.inf), renewals, np.array(counts)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("name", FEATURES)
def test_infection_times_are_those_of_the_exact_solution(name, weighted):
    n = 400
    contacts = _contacts(n) if weighted else (_contacts(n) > 0).astype(float)
    graph = _contact_graph(contacts, name)
    engine = RenewalEngineFixedStep(graph, _model(**FEATURES[name]), seed=6)
    engine.seed_infection(12)
    exact = _exact_infection_times(contacts, engine, 45.0)
    plain = RenewalEngineFixedStep(_graph(contacts), _model(), seed=6)
    plain.seed_infection(12)
    for target in (3.0, 9.3, 20.2, 45.0):  # stopping anywhere changes nothing
        engine.simulate_until(target)
    plain.simulate_until(45.0)
    times = engine.infected_at.double().numpy()
    ever = np.isfinite(exact)
    assert 0.15 * n < ever.sum() < 0.98 * n
    # The feature matters, and the engine gets it right.
    without = np.nan_to_num(plain.infected_at.numpy(), posinf=99.0)
    assert (np.abs(without - np.nan_to_num(times, posinf=99.0)) > 0.1).mean() > 0.3
    assert (np.isfinite(times) != ever).sum() <= 1  # at the very end
    both = ever & np.isfinite(times)
    error = np.abs(times[both] - exact[both])
    assert np.median(error) < 1e-4
    assert (error > 0.01).mean() < 0.02
    # A run in one go gives the same bits.
    again = RenewalEngineFixedStep(graph, _model(**FEATURES[name]), seed=6)
    again.seed_infection(12)
    again.simulate_until(45.0)
    assert torch.equal(again.infected_at, engine.infected_at)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("name", WANING)
def test_nodes_are_infected_again_when_immunity_wanes(name, weighted, monkeypatch):
    monkeypatch.setattr(fixed_step, "STEPS_PER_COUNT", 37)  # so that a run counts anew
    n, until = 400, 200.0
    contacts = _contacts(n) if weighted else (_contacts(n) > 0).astype(float)
    graph = _contact_graph(contacts, name)
    # Some of the exponential times are short, and immunity cannot end within two steps.
    config = fs.EngineConfig(time_step=0.25 if name == "exponential immunity" else None)
    sim = fs.Simulator(graph, _model(**WANING[name]), device="cpu", seed=6, config=config)
    sim.seed_infection(12)
    times = np.arange(0.0, until + 1.0, 5.0)
    infected, renewals, counts = _exact_run(contacts, sim.engine, until, times)
    trajectory = sim.run(until=until, record_every=5.0)
    assert renewals.mean() > 0.8 and trajectory.counts[-1, 0] < n
    assert np.abs(trajectory.counts - counts).max() <= 2
    often = sim.engine.num_infections.numpy()
    assert (often != renewals + np.isfinite(infected)).mean() <= 0.01
    # The engine has already renewed those who become susceptible in the step ahead.
    known = (sim.engine._since <= until).numpy()
    last, infected = sim.engine.infected_at.double().numpy()[known], infected[known]
    assert (np.isfinite(last) != np.isfinite(infected)).mean() <= 0.01
    both = np.isfinite(last) & np.isfinite(infected)
    assert (np.abs(last[both] - infected[both]) > 0.01).mean() <= 0.02
    assert torch.bincount(sim.engine.state, minlength=4).tolist() == trajectory.counts[-1].tolist()

    # Stopping in between, and other sampling times, change nothing.
    other = fs.Simulator(graph, sim.model, device="cpu", seed=6, config=config)
    other.seed_infection(12)
    parts = [other.run(until=end, record_every=1.0) for end in (3.0, 50.0, 77.7, until)]
    assert torch.equal(other.engine.infected_at, sim.engine.infected_at)
    np.testing.assert_array_equal(parts[1].counts[parts[1].times % 5 == 0][-1], trajectory.counts[10])


def test_what_is_not_known_if_immunity_wanes():
    graph, model = _graph(_contacts(100)), _model(beta=0.0, immunity=fs.Fixed(30.0))
    sim = fs.Simulator(graph, model, device="cpu", seed=1).seed_infection(100)
    counts = sim.run(until=200.0).counts
    # Nobody is infected twice without transmission, and all are susceptible in the end.
    assert counts[0].tolist() == [0, 100, 0, 0] and counts[-1].tolist() == [100, 0, 0, 0]
    assert (sim.engine.num_infections == 1).all()
    for ask in (
        lambda: sim.engine.age,
        lambda: sim.engine.counts_at([10.0]),
        lambda: sim.engine.infection_time_errors(),
        lambda: fs.Ensemble(graph, model, 2, device="cpu").run(5.0, keep_infection_times=True),
    ):
        with pytest.raises(ValueError, match="immunity wanes"):
            ask()
    with pytest.raises(ValueError, match="cannot be zero"):
        _model(immunity=fs.Fixed(0.0))
    with pytest.raises(ValueError, match="age-dependent"):
        RenewalEngineFixedStep(graph, _model(immunity=fs.Fixed(9.0), transmission_mode="age_dependent"))
    # Doses add up. Too large ones are refused rather than counted wrongly.
    heavy = _model(beta=30.0, latent=fs.Fixed(1.0), infectious=fs.Fixed(4.0), immunity=fs.Fixed(4.0))
    with pytest.raises(OverflowError, match="shorter time_step"):
        fs.Simulator(graph, heavy, device="cpu", seed=1).seed_infection(20).run(until=100.0)


def test_immunity_of_nodes_that_start_recovered():
    n = 20_000
    graph = fs.regular_graph(n, degree=4, algorithm="circulant", device="cpu")
    law = fs.Gamma(30.0, shape=3.0)
    engine = RenewalEngineFixedStep(graph, _model(immunity=law), seed=2)
    engine.set_initial_state(torch.full((n,), 3), torch.full((n,), 20.0))
    for time in (5.0, 25.0):
        left = float(engine.counts_during([time])[0, 3]) / n
        ages = torch.tensor([20.0 + time, 20.0], dtype=torch.float64)
        expected = float(law.survival(ages)[0] / law.survival(ages)[1])
        assert left == pytest.approx(expected, abs=4 * (0.25 / n) ** 0.5)


def test_schedules():
    both = 0.25 * WEEK * LOCKDOWN
    times = np.array([0.0, 4.9, 5.0, 6.9, 7.0, 12.0, 13.0, 26.4, 26.6, 703.0])
    expected = 0.25 * np.where(times % 7 < 5, 1.0, 0.4) * np.select(
        [times < 12, times < 26.5], [1.0, 0.2], 0.7
    )
    np.testing.assert_allclose(both(times), expected)
    assert both(6.0) == pytest.approx(0.1) and both.largest == 0.25 and both.is_periodic
    starts, values, end = both.segments(1_000)
    assert 800 < starts.size <= 1_000 and end > 2_500
    np.testing.assert_allclose(values, both(starts + 1e-3))
    assert LOCKDOWN.segments(3)[2] == math.inf and not LOCKDOWN.is_periodic
    assert repr(2 * WEEK) == "2 * Schedule([0.0, 5.0], [1.0, 0.4], period=7)"
    for bad in (
        lambda: fs.Schedule([], []),
        lambda: fs.Schedule([1.0], [1.0]),
        lambda: fs.Schedule([0.0, 0.0], [1.0, 2.0]),
        lambda: fs.Schedule([0.0, 1.0], [1.0]),
        lambda: fs.Schedule([0.0], [-1.0]),
        lambda: fs.Schedule([0.0, 5.0], [1.0, 2.0], period=5.0),
        lambda: LOCKDOWN * -1.0,
        lambda: LOCKDOWN.segments(2),
    ):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        LOCKDOWN * "a"


def test_a_constant_schedule_is_a_constant():
    graph = _graph(_contacts(200))
    runs = []
    for beta in (0.125, fs.Schedule([0], [0.125]), fs.Schedule([0, 4], [0.125, 0.125], period=8)):
        engine = RenewalEngineFixedStep(graph, _model(beta=beta), seed=1)
        engine.seed_infection(5)
        engine.simulate_until(60.0)
        runs.append(engine.infected_at)
    torch.testing.assert_close(runs[1], runs[0], rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(runs[2], runs[0], rtol=1e-4, atol=1e-3)


def test_a_schedule_that_repeats_ends_somewhere():
    engine = RenewalEngineFixedStep(
        _graph(_contacts(20)), _model(beta=fs.Schedule([0, 0.5], [0.1, 0.2], period=1.0))
    )
    with pytest.raises(OverflowError, match="written out up to time"):
        engine.simulate_until(1e5)


@pytest.mark.parametrize(
    ("law", "reference"),
    [
        (fs.LogNormal(5.0, 4.0), lambda st: st.lognorm(math.sqrt(2 * math.log(1.25)), scale=4.0)),
        (fs.Gamma(7.0, shape=3.0), lambda st: st.gamma(3.0, scale=7.0 / 3.0)),
        (fs.Gamma(2.0, shape=0.4), lambda st: st.gamma(0.4, scale=5.0)),
        (fs.Weibull(5.0, shape=2.0), lambda st: st.weibull_min(2.0, scale=5.0 / math.gamma(1.5))),
        (fs.Exponential(4.0), lambda st: st.expon(scale=4.0)),
    ],
    ids=str,
)
def test_holding_times_follow_their_law(law, reference):
    reference = reference(pytest.importorskip("scipy.stats"))
    uniform = torch.cat([
        torch.linspace(0.001, 0.999, 5_000, dtype=torch.float64),
        # Older versions of SciPy lose digits further out.
        torch.logspace(-10, -3, 200, dtype=torch.float64),
        1.0 - torch.logspace(-15.5, -3, 200, dtype=torch.float64),
    ])
    drawn = law.draw(uniform).numpy()
    np.testing.assert_allclose(drawn, reference.isf(uniform.numpy()), rtol=2e-7)
    np.testing.assert_allclose(
        law.survival(torch.from_numpy(drawn)).numpy(), uniform.numpy(), rtol=1e-5, atol=1e-16
    )
    assert law.quantile(0.15) == pytest.approx(reference.ppf(0.15), rel=1e-7)
    assert law.mean == pytest.approx(reference.mean())


def test_fixed_and_observed_holding_times():
    uniform = torch.rand(20_000, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert law_values(fs.Fixed(3.0), uniform) == {3.0}
    observed = np.random.default_rng(0).gamma(3.0, 2.0, 500)
    drawn = fs.Empirical(observed).draw(uniform).numpy()
    assert observed.min() <= drawn.min() and drawn.max() <= observed.max() * (1 + 1e-12)
    for share in (0.1, 0.5, 0.9):
        assert np.quantile(drawn, share) == pytest.approx(np.quantile(observed, share), rel=0.03)
    for bad in (lambda: fs.Gamma(0.0, 1.0), lambda: fs.LogNormal(4.0, 5.0),
                lambda: fs.Exponential(3.0, 2.0), lambda: fs.Empirical([1.0]),
                lambda: fs.Empirical([1.0, -2.0]), lambda: fs.Fixed(float("inf"))):
        with pytest.raises(ValueError):
            bad()


def law_values(law, uniform):
    return set(law.draw(uniform).float().tolist())


def test_default_step_follows_the_latent_period():
    for latent, step in ((fs.Fixed(4.0), 4.0), (fs.Exponential(5.0), 0.5),
                         (fs.Gamma(5.0, shape=3.0), 2.0), (fs.LogNormal(5.0, 4.0), 2.0)):
        assert default_time_step(_model(latent=latent)) == step


def test_only_fixed_steps_have_these_features():
    for name, features in FEATURES.items():
        graph, model = _contact_graph(_contacts(150), name), _model(**features)
        assert model.needs_fixed_steps
        fs.Simulator(graph, model, device="cpu").seed_infection(2).run(until=3.0)
        for config in (fs.EngineConfig(stepping="adaptive"), fs.EngineConfig(epsilon=0.02)):
            with pytest.raises(TypeError, match="need fixed steps"):
                fs.Simulator(graph, model, device="cpu", config=config)
        for create in (
            lambda: create_ensemble_engine(graph, model, 2, device="cpu"),
            lambda: create_renewal_engine(
                graph, model, device="cpu", use_fused=False, use_cuda_graph=False
            ),
        ):
            with pytest.raises(TypeError, match="need fixed steps"):
                create()
        if "beta" in features or "infectious" in features:
            config = fs.EngineConfig(transmission="age_dependent")
            with pytest.raises(ValueError, match="age-dependent"):
                fs.Simulator(graph, model, device="cpu", config=config)
    # A log-normal law is what the model has always had.
    assert not _model().needs_fixed_steps
    assert (_model().mean_ei, _model().median_ir) == (5.0, 5.0)
    for bad in (dict(latent=5.0), dict(interventions=["vaccine"])):
        with pytest.raises(TypeError):
            _model(**bad)
    with pytest.raises(ValueError, match="one Isolation"):
        _model(interventions=[fs.Isolation(1.0), fs.Isolation(2.0)])
    for bad in (dict(share=1.2), dict(share=0.5, efficacy=-0.1), dict(share=0.5, time=-1.0)):
        with pytest.raises(ValueError):
            fs.Vaccination(**{"time": 1.0, **bad})


def test_layered_graphs():
    contacts = _contacts(80)
    parts = _split(contacts)
    graph = fs.layers(**{name: _graph(part) for name, part in parts.items()})
    assert graph.names == ("home", "work") and graph.num_nodes == 80
    assert graph.num_edges == np.count_nonzero(contacts)
    row = np.repeat(np.arange(80), np.diff(graph.csr.row_ptr.numpy()))
    for number, part in enumerate(parts.values()):
        dense, chosen = np.zeros((80, 80)), graph.layer.numpy() == number
        dense[row[chosen], graph.csr.col_ind.numpy()[chosen]] = graph.csr.weights.numpy()[chosen]
        np.testing.assert_array_equal(dense, part.astype(np.float32))
    assert f"home: {np.count_nonzero(parts['home'])}" in repr(graph)

    def times(graph, beta, **features):
        engine = RenewalEngineFixedStep(graph, _model(beta=beta, **features), seed=1)
        engine.seed_infection(6)
        engine.simulate_until(40.0)
        return engine.infected_at

    # With one rate, layers are nothing but one graph with all contacts.
    single = times(_graph(contacts), 0.1)
    assert torch.equal(times(graph, 0.1), single)
    layered = times(graph, {"home": 0.1, "work": 0.1})
    torch.testing.assert_close(layered, single, rtol=1e-4, atol=1e-3)
    # A layer without transmission is as good as none.
    torch.testing.assert_close(
        times(graph, {"work": 0.0, "home": 0.1}), times(_graph(parts["home"]), 0.1),
        rtol=1e-4, atol=1e-3,
    )
    # Other models see one graph too.
    fs.Simulator(graph, fs.SISModel(), device="cpu", seed=1).seed_infection(3).run(until=2.0)

    for bad in (
        lambda: times(_graph(contacts), {"home": 0.1, "work": 0.1}),
        lambda: times(graph, {"home": 0.1}),
        lambda: times(graph, {"home": 0.1, "school": 0.1}),
        lambda: times(graph, {"home": 0.1, "work": -0.1}),
        lambda: times(graph, 0.1, interventions=[fs.Isolation(1.0, layers=["work"])]),
        lambda: times(
            fs.layers(**{f"l{i}": _graph(contacts) for i in range(9)}),
            {f"l{i}": 0.1 for i in range(9)},
        ),
        lambda: fs.layers(),
        lambda: fs.layers(home=_graph(parts["home"]), work=_graph(_contacts(20))),
    ):
        with pytest.raises(ValueError):
            bad()


def test_node_factors_are_edge_weights():
    contacts = _contacts(60)
    rng = np.random.default_rng(4)
    susceptible, infectious = rng.uniform(0, 2, (2, 60)).astype(np.float32)
    for graph, weights in (
        (_graph(contacts), contacts), (_graph((contacts > 0).astype(float)), contacts > 0)
    ):
        for given in (graph, graph.transpose()):
            changed = given.with_node_factors(susceptible, infectious)
            changed = changed if changed.incoming else changed.transpose()
            # Rows are targets.
            row = np.repeat(np.arange(60), np.diff(changed.row_ptr.numpy()))
            dense = np.zeros((60, 60))
            dense[row, changed.col_ind.numpy()] = changed.weights.numpy()
            np.testing.assert_allclose(
                dense, susceptible[:, None] * weights * infectious, rtol=1e-6
            )
    assert not graph.has_weights
    for bad in (np.ones(59), np.full(60, -1.0), np.full(60, np.nan)):
        with pytest.raises(ValueError, match="node factors"):
            graph.with_node_factors(bad)


def test_sir_runs_are_exact_whatever_the_step():
    graph, model = _graph(_contacts(500)), fs.SIRModel(beta=0.1, gamma=0.15)
    same = fs.SEIRModel(beta=0.1, latent=fs.Fixed(0.0), infectious=fs.Exponential(1 / 0.15))
    solution = RenewalEngineFixedStep(graph, same, seed=2)
    solution.seed_infection(5)
    exact = _exact_infection_times(_contacts(500), solution, 60.0)
    for time_step in (None, 0.5, 5.0):
        config = fs.EngineConfig(stepping="fixed", time_step=time_step)
        sim = fs.Simulator(graph, model, device="cpu", seed=2, config=config).seed_infection(5)
        trajectory = sim.run(until=60.0)
        assert sim.engine.time_step == (time_step or 1.0)
        times = sim.engine.infected_at.double().numpy()
        np.testing.assert_array_equal(np.isfinite(times), np.isfinite(exact))
        assert 100 < np.isfinite(exact).sum() < 490
        np.testing.assert_allclose(times, exact, atol=0.01)
        assert float(sim.engine.infection_time_errors().max()) < 0.01
    assert trajectory.state_names == ("S", "I", "R") and trajectory.counts.shape == (61, 3)
    assert trajectory["I"][0] == 5 and trajectory.counts[-1].tolist() == (
        torch.bincount(sim.engine.state, minlength=3).tolist()
    )
    assert sim.num_infected() == trajectory["I"][-1]


def test_sir_compartments_and_ensembles():
    graph, model = _graph(_contacts(300)), fs.SIRModel(beta=0.1, gamma=0.15)
    state = torch.arange(300) % 3
    config = fs.EngineConfig(stepping="fixed")
    sim = fs.Simulator(graph, model, device="cpu", seed=2, config=config)
    sim.set_initial_state(state)
    assert torch.equal(sim.engine.state, state.to(torch.int32))
    runs = fs.Ensemble(graph, model, 3, device="cpu", seed=2)
    result = runs.seed_infection(4).seed_infection(20, state=2).run(until=30.0)
    assert result.counts[:, 0].tolist() == [[276, 4, 20]] * 3
    sim.reset(episode=2).seed_infection(4).seed_infection(20, state=2)
    np.testing.assert_array_equal(sim.run(until=30.0).counts, result.counts[2])
    # Leaps remain the default of a single run.
    assert type(fs.Simulator(graph, model, device="cpu").engine).__name__ == "MarkovianEngine"
    with pytest.raises(ValueError, match="gamma"):
        fs.Ensemble(graph, fs.SIRModel(gamma=0.0), 2, device="cpu")
    with pytest.raises(ValueError, match="transmission"):
        fs.Simulator(graph, model, device="cpu", config=fs.EngineConfig(
            stepping="fixed", transmission="constant"))
    with pytest.raises(TypeError, match="fixed steps"):
        fs.Ensemble(graph, fs.SISModel(), 2, device="cpu")
    with pytest.raises(ValueError, match="cannot be zero"):
        fs.SEIRModel(infectious=fs.Fixed(0.0))


def test_isolated_nodes_still_count_as_infectious():
    """Without transmission left, isolation changes no count."""
    graph = _graph(_contacts(100))
    counts = []
    for interventions in ([], [fs.Isolation(after=0.0)]):
        model = _model(interventions=interventions)
        sim = fs.Simulator(graph, model, device="cpu", seed=2).seed_infection(100)
        counts.append(sim.run(until=30.0).counts)
    np.testing.assert_array_equal(*counts)


_KERNEL_SCRIPT = """
import contextlib
import numpy as np
import torch
import flashspread as fs
from flashspread.engines import RenewalEngineFixedStep, RenewalEngineFixedStepFused
from flashspread.engines import _fixed_step_batch as batch
from flashspread.engines import renewal_fixed_step as fixed_step
from tests.test_features import FEATURES, WANING, _contact_graph, _model
from tests.test_fixed_step import _contacts

torch.cuda.device = contextlib.nullcontext  # the interpreter works on host tensors
batch._LIST_PROGRAMS, batch._HUB, batch._ENTRIES_PER_CHECK = 2, 12, 1
batch._MAX_SOLVED_AT_ONCE_WITH_HUBS = {at_once}
fixed_step.STEPS_PER_COUNT = 23  # so that a run with waning immunity counts anew
contacts, features, waning = _contacts(70), dict({**FEATURES, **WANING}["{name}"]), "{name}" in WANING
for weighted in {weighted}:
    graph = _contact_graph(contacts if weighted else (contacts > 0).astype(float), "{name}")
    model = _model(**features)
    reference = RenewalEngineFixedStep(graph, model, seed=11)
    kernels = RenewalEngineFixedStepFused(graph, model, device="cpu", seed=11, csr_strategy="degree")
    for engine in (reference, kernels):
        engine.seed_infection(6)
        engine.simulate_until(8.0)
        engine.simulate_until({until})
    assert waning or 6 < int(reference.count_by_state()[1:].sum())
    names = ["infected_at", "infectious_at", "recovered_at", "state", "num_infections", "_threshold"]
    names += ["_since", "_base", "_renewals", "_immune"] if waning else []
    for name in names:
        first, second = getattr(reference, name), getattr(kernels, name)
        second = kernels._by_number(second) if name.startswith("_") else second
        assert torch.equal(first, second), name
    assert not waning or int(reference._renewals.sum()) > 10

    runs = fs.Ensemble(graph, model, 3, device="cpu", seed=11).seed_infection(6)
    one_by_one = runs.run({until}, 1.5, keep_infection_times=not waning)
    runs._options = dict(runs._options, use_fused=True, use_cuda_graph=False, csr_strategy="degree")
    runs._batch_width = lambda: 2
    together = runs.run({until}, 1.5, keep_infection_times=not waning)
    np.testing.assert_array_equal(together.counts, one_by_one.counts)
    if not waning:
        np.testing.assert_array_equal(together.infected_at, one_by_one.infected_at)
        np.testing.assert_array_equal(one_by_one.infected_at[0], reference.infected_at.numpy())
"""


@requires_triton_interpreter
@pytest.mark.parametrize("name", [*FEATURES, *WANING])
def test_kernels_give_the_bits_of_the_reference(name):
    weighted, until = ("(True, False)", "16.3") if name == "everything" else ("(False,)", "15.0")
    until = "60.0" if name in WANING else until
    if name == "without a latent period":  # which takes many passes
        until = "36.0"
    script = _KERNEL_SCRIPT.replace("{name}", name).replace("{until}", until)
    # Ensembles always solve from a list, so let single runs solve at once, except for one.
    script = script.replace("{at_once}", "0" if name == "schedule" else "1 << 18")
    result = subprocess.run(
        [sys.executable, "-c", script.replace("{weighted}", weighted)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("name", [*FEATURES, *WANING])
def test_a_gpu_gives_the_bits_of_a_cpu(name, weighted):
    contacts = _contacts(2_000)
    graph = _contact_graph(contacts if weighted else (contacts > 0).astype(float), name)
    model, waning = _model(**{**FEATURES, **WANING}[name]), name in WANING
    until = 200.0 if waning else 60.0
    results = []
    for device in ("cpu", "cuda"):
        runs = fs.Ensemble(graph.to(device), model, 5, device=device, seed=11).seed_infection(20)
        results.append(runs.run(until=until, keep_infection_times=not waning))
        sim = fs.Simulator(graph.to(device), model, device=device, seed=11).reset(episode=3)
        single = sim.seed_infection(20).run(until=until)
        np.testing.assert_array_equal(single.counts, results[-1].counts[3])
        if not waning:
            np.testing.assert_array_equal(
                sim.engine.infected_at.cpu().numpy(), results[-1].infected_at[3]
            )
    np.testing.assert_array_equal(results[0].counts, results[1].counts)
    if not waning:
        np.testing.assert_array_equal(results[0].infected_at, results[1].infected_at)
