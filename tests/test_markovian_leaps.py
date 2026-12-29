"""Leaps of SIS and SIR: their length, and how closely outbreaks follow exact simulation."""

import heapq
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import flashspread as fs
from flashspread.engines import create_ensemble_engine, create_markovian_engine
from flashspread.engines.markovian import choose_leap

from .conftest import requires_triton_interpreter

CONTROLS = dict(max_prob=0.1, theta=0.01, tau_min=1e-6, tau_max=1.0)
MODELS = {
    "sis": fs.SISModel(beta=0.25, delta=0.15),
    "sir": fs.SIRModel(beta=0.25, gamma=0.15),
}


def _leap(total, largest, infected, nodes=1_000, recovery_rate=0.15, **controls):
    values = torch.tensor([total, largest, infected], dtype=torch.float64).unbind()
    leap = choose_leap(*values, nodes, recovery_rate=recovery_rate, **{**CONTROLS, **controls})
    return [float(value) for value in leap]


def test_length_of_a_leap():
    # Ten infected nodes: one event is expected, 10% of the infected count.
    leap, shedding, passed = _leap(total=20.0, largest=0.5, infected=10)
    assert leap == pytest.approx(1 / 20)
    assert shedding == pytest.approx((1 - math.exp(-0.15 / 20)) / 0.15)
    growth = (20.0 - 1.5) * shedding / 10
    assert passed == pytest.approx(leap * math.log(1 + growth) / growth)
    # Many infected nodes: 1% of the population. A tighter theta tightens both limits.
    assert _leap(total=500.0, largest=2.0, infected=400)[0] == pytest.approx(10 / 500)
    assert _leap(total=20.0, largest=0.5, infected=10, theta=0.001)[0] == pytest.approx(0.1 / 20)
    # The other limits.
    assert _leap(total=1.5, largest=0.5, infected=10)[0] == pytest.approx(-math.log(0.9) / 0.5)
    assert _leap(total=0.01, largest=0.01, infected=1)[0] == 1.0
    assert _leap(total=1e9, largest=0.5, infected=10)[0] == 1e-6
    assert _leap(total=0.0, largest=0.0, infected=0)[::2] == [1.0, 1.0]
    # Without recoveries a source sheds during the whole leap, and without infections no
    # time is lost.
    leap, shedding, passed = _leap(total=20.0, largest=0.5, infected=10, recovery_rate=0.0)
    assert shedding == leap > passed
    leap, _, passed = _leap(total=60.0, largest=0.15, infected=400)
    assert passed == leap
    assert len(set(_leap(total=20.0, largest=0.5, infected=10, recovery_rate=None))) == 1


def _random_graph(n, seed=0):
    """Every node has about eight neighbours, chosen at random."""
    rng = np.random.default_rng(seed)
    pairs = np.concatenate([np.stack([np.arange(n), rng.permutation(n)]) for _ in range(4)], 1)
    pairs = np.unique(np.sort(pairs[:, pairs[0] != pairs[1]], axis=0), axis=1)
    return fs.from_edges(pairs, num_nodes=n, symmetric=True, device="cpu")


def _exact_times(graph, model, starts, counts, seed):
    """When an exact simulation first has that many infected nodes.

    One exponential clock per edge and episode, handled in order of time.
    """
    rng = np.random.default_rng(seed)
    row, neighbours = graph.row_ptr.tolist(), graph.col_ind.tolist()
    recovers_to = 0 if isinstance(model, fs.SISModel) else 2
    recovery = model.delta if recovers_to == 0 else model.gamma
    state, infected, reached = [0] * graph.num_nodes, 0, []
    queue = [(0.0, int(node), True) for node in starts]
    while len(reached) < len(counts):
        now, node, infects = heapq.heappop(queue)
        if not infects:
            state[node], infected = recovers_to, infected - 1
            continue
        if state[node] != 0:
            continue
        state[node], infected = 1, infected + 1
        if infected == counts[len(reached)]:
            reached.append(now)
        end = now + rng.exponential(1 / recovery)
        heapq.heappush(queue, (end, node, False))
        for neighbour in neighbours[row[node]:row[node + 1]]:
            contact = now + rng.exponential(1 / model.beta)
            while contact < end:
                heapq.heappush(queue, (contact, neighbour, True))
                contact += rng.exponential(1 / model.beta) if recovers_to == 0 else math.inf
    return reached


def _times_of_leaps(runs, counts):
    """The same for leaps, from ``(time, infected)`` after each leap of each run."""
    return np.array([
        [np.interp(count, np.maximum.accumulate(infected), times) for count in counts]
        for times, infected in runs
    ])


@pytest.mark.parametrize("kind", ["sis", "sir"])
def test_outbreaks_rise_on_time(kind):
    """The rise of an outbreak used to lag by 0.2 time units here."""
    n, first, runs = 3_000, 30, 60
    graph, model, counts = _random_graph(n), MODELS[kind], (100, 300, 900)
    rng = np.random.default_rng(1)
    starts = [rng.permutation(n)[:first] for _ in range(runs)]
    exact = np.array([
        _exact_times(graph, model, nodes, counts, seed) for seed, nodes in enumerate(starts)
    ])

    state = torch.zeros((n, runs), dtype=torch.int32)
    for run, nodes in enumerate(starts):
        state[torch.from_numpy(nodes), run] = 1
    engine = create_ensemble_engine(graph, model, runs, device="cpu", seed=2)
    engine.set_initial_state(state)
    times, infected = [engine.current_time.numpy().copy()], [engine.count_infected().numpy()]
    while infected[-1].min() < counts[-1]:
        engine.step()
        times.append(engine.current_time.numpy().copy())
        infected.append(engine.count_infected().numpy())
    assert len(times) < 160
    leaps = _times_of_leaps(zip(np.array(times).T, np.array(infected).T), counts)

    lag = leaps.mean(axis=0) - exact.mean(axis=0)
    error = np.sqrt((leaps.var(axis=0) + exact.var(axis=0)) / runs)
    assert error.max() < 0.03
    assert (np.abs(lag) < 4 * error + 0.01).all(), (lag, error)


@pytest.mark.parametrize("kind", ["sis", "sir"])
def test_scalar_and_ensemble_engines_take_the_same_leap(kind):
    graph, model = _random_graph(500), MODELS[kind]
    generator = torch.Generator().manual_seed(3)
    for share in (0.004, 0.05, 0.6):
        state = (torch.rand(500, generator=generator) < share).to(torch.int32)
        scalar = create_markovian_engine(graph, model, device="cpu", seed=1)
        ensemble = create_ensemble_engine(graph, model, 2, device="cpu", seed=1)
        scalar.set_initial_state(state)
        ensemble.set_initial_state(state)
        passed, _ = scalar.step()
        taus, _ = ensemble.step()
        assert taus.tolist() == pytest.approx([passed] * 2, rel=1e-6)
        assert scalar.current_time == passed


_KERNEL_SCRIPT = """
import math
import torch
from flashspread.core import flash_markovian as kernels
from flashspread.engines.markovian import _reduction_level_sizes, choose_leap

beta, recovery, block = 0.3, 0.15, 128
generator = torch.Generator().manual_seed(1)
# The first case needs two levels of reductions.
for n, share, tau_max in ((140_000, 0.002, 1.0), (20_000, 0.3, 1.0), (500, 0.0, 0.7)):
    state = (torch.rand(n, generator=generator) < share).to(torch.int32)
    state[torch.rand(n, generator=generator) < 0.1] = 2
    influence = torch.poisson(torch.full((n,), 8.0 * share), generator=generator)
    rates = torch.full((n,), math.nan)
    sizes = _reduction_level_sizes((n + block - 1) // block)
    total, largest = ([torch.full((size,), math.nan) for size in sizes] for _ in range(2))
    infected = [torch.full((size,), -1, dtype=torch.int32) for size in sizes]
    kernels._markov_rate_reduce_kernel[(sizes[0],)](
        state, influence, rates, total[0], largest[0], infected[0], beta, recovery, n,
        STATE_S=0, STATE_I=1, BLOCK_SIZE=block,
    )
    for i in range(len(sizes) - 1):
        kernels._markov_reduce_rate_partials_kernel[(sizes[i + 1],)](
            total[i], largest[i], infected[i], total[i + 1], largest[i + 1], infected[i + 1],
            sizes[i], BLOCK_SIZE=1024,
        )
    expected = torch.where(state == 0, beta * influence, recovery * (state == 1))
    torch.testing.assert_close(rates, expected)
    assert infected[-1].tolist() == [int((state == 1).sum())]
    values = expected.double().sum(), expected.double().max(), (state == 1).sum().double()
    wanted = torch.stack(choose_leap(
        *values, n, max_prob=0.1, theta=0.01, tau_min=1e-6, tau_max=tau_max,
        recovery_rate=recovery,
    ))

    leap, step = torch.zeros(3), torch.tensor([4])
    elapsed = torch.tensor([2.5], dtype=torch.float64)
    kernels._markov_finalize_tau_kernel[(1,)](
        total[-1], largest[-1], infected[-1], leap, elapsed, step, recovery,
        0.01 * n, 0.1, -math.log1p(-0.1), 1e-6, tau_max,
        ACCUMULATE_TIME=1,
    )
    torch.testing.assert_close(leap.double(), wanted, rtol=2e-6, atol=0.0)
    assert abs(float(elapsed) - 2.5 - float(wanted[2])) < 1e-6 and step.tolist() == [5]

    # Recoveries take the whole leap, and infections the time that sources shed.
    before, events = state.clone(), torch.zeros(sizes[0], dtype=torch.int64)
    longer = torch.tensor([2.0, 0.5, 1.0])
    unused = torch.zeros(n + 1, dtype=torch.int32)
    kernels._markov_transition_frontier_kernel[(sizes[0],)](
        state, rates, unused, unused, torch.ones(1), influence, longer,
        torch.tensor([7]), step, events, n, STATE_S=0, STATE_I=1, STATE_R=2, MODEL_SIS=0,
        HAS_WEIGHTS=False, ACCUMULATE_EVENTS=0, PROPAGATE_INFLUENCE=0, BLOCK_SIZE=block,
    )
    assert int(events.sum()) == int((state != before).sum())
    for start, end, time in ((0, 1, 0.5), (1, 2, 2.0)):
        chance = -torch.expm1(-expected[before == start].double() * time)
        seen = int((state[before == start] == end).sum())
        spread = float((chance * (1 - chance)).sum()) ** 0.5
        assert abs(seen - float(chance.sum())) <= 5 * spread, (start, seen, chance.sum())
"""


@requires_triton_interpreter
def test_kernels_follow_the_reference_rule():
    result = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["sis", "sir"])
def test_leaps_on_a_gpu_are_those_of_a_cpu(kind):
    graph, model = _random_graph(5_000), MODELS[kind]
    generator = torch.Generator().manual_seed(3)
    for share in (0.002, 0.05, 0.6):
        state = (torch.rand(5_000, generator=generator) < share).to(torch.int32)
        engine = create_markovian_engine(graph, model, device="cpu", seed=1)
        engine.set_initial_state(state)
        passed, _ = engine.step()
        for options in ({}, dict(use_cuda_graph=True, steps_per_launch=1)):
            engine = create_markovian_engine(
                graph.to("cuda"), model, device="cuda", seed=1, **options
            )
            engine.set_initial_state(state.cuda())
            assert engine.step()[0] == pytest.approx(passed, rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["sis", "sir"])
def test_outbreaks_rise_on_time_on_a_gpu(kind):
    n, first, runs = 20_000, 200, 40
    graph, model, counts = _random_graph(n), MODELS[kind], (600, 2_000, 6_000)
    rng = np.random.default_rng(1)
    starts = [rng.permutation(n)[:first] for _ in range(runs)]
    exact = np.array([
        _exact_times(graph, model, nodes, counts, seed) for seed, nodes in enumerate(starts)
    ])
    engine = create_markovian_engine(graph.to("cuda"), model, device="cuda", seed=2)
    recorded = []
    for run, nodes in enumerate(starts):
        engine.reset(episode=run)
        state = torch.zeros(n, dtype=torch.int32, device="cuda")
        state[torch.from_numpy(nodes).cuda()] = 1
        engine.set_initial_state(state)
        times, infected = [0.0], [first]
        while infected[-1] < counts[-1]:
            engine.step()
            times.append(engine.current_time)
            infected.append(engine.count_infected())
        recorded.append((np.array(times), np.array(infected)))
    leaps = _times_of_leaps(recorded, counts)
    lag = leaps.mean(axis=0) - exact.mean(axis=0)
    error = np.sqrt((leaps.var(axis=0) + exact.var(axis=0)) / runs)
    assert (np.abs(lag) < 4 * error + 0.01).all(), (lag, error)
