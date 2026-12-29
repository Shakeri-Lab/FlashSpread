"""What a seed means for fixed-step runs. These values must never change after 2.0."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import flashspread as fs
from flashspread.core.host_rng import random_nodes
from flashspread.engines import RenewalEngineFixedStep
from flashspread.engines.renewal_fixed_step import (
    immunity_uniform,
    renewed_uniforms,
    stream_keys,
)

from .conftest import requires_triton_interpreter


def _engine(nodes=1000, **options):
    graph = fs.regular_graph(nodes, degree=4, algorithm="circulant", device="cpu")
    model = fs.SEIRModel(mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
    return RenewalEngineFixedStep(graph, model, **options)


@pytest.mark.parametrize(
    ("seed", "episode", "uniform", "latent", "infectious", "first_nodes"),
    [
        (
            0, 0,
            [["0x1.b4609f2c9fcb3p-1", "0x1.2269ed26f9df7p-1", "0x1.27b5b7e6e130fp-1"],
             ["0x1.0902b803b4e0ep-2", "0x1.296b4e92f6106p-2", "0x1.2955935e1b780p-8"]],
            [3.57228, 5.78406], [4.19231, 52.41101], [231, 30, 961, 118, 647, 837],
        ),
        (
            0, 1,
            [["0x1.68b0a99dff1cbp-1", "0x1.cc3a1aca9eef7p-1", "0x1.5db0493b162cdp-1"],
             ["0x1.9b28c476db6b4p-3", "0x1.00c6716e569cbp-1", "0x1.5df60a5ab170ep-2"]],
            [1.70642, 3.98987], [3.25677, 7.21779], [808, 532, 627, 177, 97, 458],
        ),
        (
            2**64 - 1, 5,
            [["0x1.df1ed74fdcbbdp-1", "0x1.a19a2e896b908p-4", "0x1.567e0d0be7e4ep-2"],
             ["0x1.ccd57332379abp-1", "0x1.ade6d46833fc6p-2", "0x1.ff59af060e7e2p-2"]],
            [9.34692, 4.57893], [7.34863, 5.00717], [553, 941, 83, 838, 576, 221],
        ),
    ],
    ids=["base stream", "episode 1", "largest seed"],
)
def test_a_seed_keeps_its_meaning(seed, episode, uniform, latent, infectious, first_nodes):
    engine = _engine(seed=seed)
    engine.reset(episode=episode)
    nodes = [0, 999]
    drawn = torch.stack(engine._uniform_draws(), dim=1)[nodes]
    assert [[value.hex() for value in row] for row in drawn.tolist()] == uniform
    assert engine._latent[nodes].tolist() == pytest.approx(latent, rel=1e-5)
    assert engine._infectious[nodes].tolist() == pytest.approx(infectious, rel=1e-5)
    # Initial nodes come from one random order, however many calls ask for them.
    engine.seed_infection(2)
    engine.seed_infection(4, state=2)
    assert set(torch.nonzero(engine.state == 1).flatten().tolist()) == set(first_nodes[:2])
    assert set(torch.nonzero(engine.state == 2).flatten().tolist()) == set(first_nodes[2:])


@pytest.mark.parametrize(
    ("seed", "episode", "expected"),
    [
        (0, 0, [["0x1.f40c29dbb0a59p-1", "0x1.502511342fb48p-4"],
                ["0x1.ee3c52b35919cp-3", "0x1.976d4172020a5p-1"]]),
        (2**64 - 1, 5, [["0x1.31db98229ba3dp-1", "0x1.441920a7ca96bp-1"],
                        ["0x1.56a2fefd112c2p-2", "0x1.daa1fc67e6745p-1"]]),
    ],
)
def test_who_takes_part_in_an_intervention_keeps_its_meaning(seed, episode, expected):
    engine = _engine(seed=seed)
    engine.reset(episode=episode)
    drawn = [engine._policy_uniform(index)[[0, 999]].tolist() for index in (0, 1)]
    assert [[value.hex() for value in row] for row in drawn] == expected


def test_later_infections_keep_their_random_numbers():
    nodes, key = torch.tensor([0, 999]), stream_keys(2**64 - 1, 5)[0]
    immunity = immunity_uniform(nodes, key).tolist()
    assert [value.hex() for value in immunity] == ["0x1.266b54a0d290fp-1", "0x1.039a9b7ed607dp-1"]
    drawn = renewed_uniforms(nodes, key, torch.tensor([1, 7]))
    assert [[value.hex() for value in row.tolist()] for row in drawn] == [
        ["0x1.43ecd9e14cab1p-1", "0x1.6818b21a89bc5p-1"],
        ["0x1.dd715d661a61bp-1", "0x1.131a810b9b2c1p-1"],
        ["0x1.deb6ac13653abp-1", "0x1.b323b9d5b83a9p-1"],
        ["0x1.f146e7cdb0031p-1", "0x1.92250607180a2p-2"],
    ]


@pytest.mark.parametrize(
    ("law", "expected"),
    [
        (fs.Gamma(5.0, shape=3.0), [12.52767276763916, 5.175631046295166, 1.1080068349838257]),
        (fs.Weibull(5.0, shape=2.0), [11.159012794494629, 5.4005961418151855, 0.9846556186676025]),
        (fs.Exponential(4.0), [15.648092269897461, 3.665163040161133, 0.1218368262052536]),
        (fs.Fixed(3.0), [3.0, 3.0, 3.0]),
    ],
    ids=str,
)
def test_holding_times_keep_their_meaning(law, expected):
    uniform = torch.tensor([0.02, 0.4, 0.97], dtype=torch.float64)
    assert law.draw(uniform).float().tolist() == pytest.approx(expected, rel=2e-7)


@pytest.mark.parametrize("num_nodes", [1, 2, 3, 100, 1024, 1025])
def test_random_nodes_are_a_permutation(num_nodes):
    order = random_nodes(3, num_nodes, 0, num_nodes, device="cpu")
    assert torch.equal(order.sort().values, torch.arange(num_nodes))
    part = random_nodes(3, num_nodes, num_nodes // 3, num_nodes // 2, device="cpu")
    assert torch.equal(part, order[num_nodes // 3 :][: num_nodes // 2])


def test_random_nodes_favor_neither_nodes_nor_pairs():
    n, count, runs = 40, 6, 20_000
    chosen = torch.zeros(runs, n)
    for seed in range(runs):
        chosen[seed, random_nodes(seed, n, 0, count, device="cpu")] = 1.0
    single = count / n
    pair = single * (count - 1) / (n - 1)
    together = chosen.T @ chosen / runs
    expected = torch.full((n, n), pair).fill_diagonal_(single)
    error = (expected * (1 - expected) / runs) ** 0.5
    # 820 different pairs: allow the largest deviation that pure chance produces in 1 of 200.
    assert float(((together - expected) / error).abs().max()) < 4.6


def test_seeding_changes_only_the_chosen_nodes():
    engine, untouched = _engine(seed=5), _engine(seed=5)
    engine.seed_infection(100)
    engine.seed_infection(50, state=2)
    assert engine.count_by_state().tolist() == [850, 100, 50, 0]
    others = engine.state == 0
    for name in ("_threshold", "_latent", "_infectious"):
        assert torch.equal(getattr(engine, name)[others], getattr(untouched, name)[others])
    with pytest.raises(ValueError, match="cannot seed 851 more nodes: 150 of 1000"):
        engine.seed_infection(851)
    engine.reset()
    engine.seed_infection(1000)
    assert engine.count_by_state().tolist() == [0, 1000, 0, 0]


_KERNEL_SCRIPT = """
import contextlib
import torch
import flashspread as fs
from flashspread.engines import RenewalEngineFixedStep, RenewalEngineFixedStepFused

torch.cuda.device = contextlib.nullcontext  # the interpreter works on host tensors
for n in (1, 1500):
    graph = fs.from_edges(torch.zeros(2, 0, dtype=torch.int64), n, symmetric=False)
    engines = (
        RenewalEngineFixedStep(graph, fs.SEIRModel(), seed=2**64 - 9),
        RenewalEngineFixedStepFused(graph, fs.SEIRModel(), device="cpu", seed=2**64 - 9),
    )
    for engine in engines:
        engine.reset(episode=4)
        for state in (1, 2, 3):
            engine.seed_infection(n // 5 if n > 1 else state // 3, state=state)
    assert int(engines[1].state.count_nonzero()) == (900 if n > 1 else 1)
    for name in ("infected_at", "infectious_at", "recovered_at",
                 "_threshold", "_latent", "_infectious"):
        reference, kernel = (getattr(engine, name) for engine in engines)
        assert torch.equal(reference, kernel), (n, name)
"""


@requires_triton_interpreter
def test_setup_kernels_draw_the_same_numbers():
    result = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
def test_setup_on_a_gpu_draws_the_same_numbers():
    """The draws end in fp64 logarithms and exponentials, which may differ in the last bit
    between a CPU and a GPU. After rounding to fp32 that shows about once in 1e8 numbers."""
    n = 200_000
    graph = fs.regular_graph(n, degree=4, algorithm="circulant", device="cpu")
    engines = [
        fs.Simulator(graph.csr.to(device), fs.SEIRModel(), device=device, seed=11).engine
        for device in ("cpu", "cuda")
    ]
    for engine in engines:
        engine.reset(episode=3)
        engine.seed_infection(1000)
        engine.seed_infection(500, state=2)
    assert torch.equal(engines[0].state, engines[1].state.cpu())
    for name in ("_threshold", "_latent", "_infectious"):
        reference, kernel = (getattr(engine, name).cpu() for engine in engines)
        assert int((reference != kernel).sum()) <= 1
        torch.testing.assert_close(kernel, reference, rtol=2e-7, atol=0.0)
