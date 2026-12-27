"""fs.Ensemble: every run is the scalar run of the same episode, however many go together."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import flashspread as fs
from flashspread import ensemble as module

from .conftest import requires_triton_interpreter
from .test_fixed_step import _contacts, _graph, _mixed_start, _model


def _scalar_runs(graph, model, episodes, until, prepare, device="cpu", **options):
    """Trajectory and infection times of a Simulator for each episode."""
    sim = fs.Simulator(graph, model, device=device, seed=11, **options)
    runs = []
    for episode in episodes:
        prepare(sim.reset(episode=episode))
        trajectory = sim.run(until=until, record_every=1.7)
        runs.append((trajectory, sim.engine.infected_at.cpu().numpy()))
    return runs


def _seeded(runs):
    return runs.seed_infection(12).seed_infection(5, state=2).seed_infection(3, state=3)


def _placed(runs):
    return runs.set_initial_state(*_mixed_start(runs.num_nodes))


@pytest.mark.parametrize("prepare", [_seeded, _placed])
def test_each_run_is_the_scalar_run_of_its_episode(prepare):
    graph, model = _graph(_contacts(200)), _model()
    runs = prepare(fs.Ensemble(graph, model, replicas=4, device="cpu", seed=11))
    result = runs.run(until=21.3, record_every=1.7, keep_infection_times=True)
    assert result.counts.shape == (4, 14, 4) and result.times[-1] == 21.3
    assert (result.counts.sum(axis=2) == 200).all()
    for r, (single, infected_at) in enumerate(_scalar_runs(graph, model, range(4), 21.3, prepare)):
        np.testing.assert_array_equal(result[r].counts, single.counts)
        np.testing.assert_array_equal(result[r].times, single.times)
        np.testing.assert_array_equal(result.infected_at[r], infected_at)
        assert result.peak_infected[r] == single.peak_infected
        assert result.peak_time[r] == single.peak_time
        assert result.final_attack_rate[r] == pytest.approx(single.final_attack_rate)
        np.testing.assert_array_equal(result["I"][r], single["I"])
        np.testing.assert_array_equal(result.infected[r], single.infected)
    # The runs differ, repeat, and do not depend on how many there are.
    assert len({run.counts.tobytes() for run in result}) == len(result) == 4
    assert runs.run(until=21.3).infected_at is None
    more = prepare(fs.Ensemble(graph, model, replicas=6, device="cpu", seed=11))
    np.testing.assert_array_equal(more.run(21.3, 1.7).counts[:4], result.counts)


def test_same_random_numbers_in_both_arms_cancel_the_noise():
    """How a 5% lower transmission rate changes the peak, with and without a common seed."""
    graph = fs.regular_graph(2_000, degree=8, seed=0, device="cpu")

    def peaks(beta, seed):
        runs = fs.Ensemble(graph, _model(beta=beta), replicas=40, device="cpu", seed=seed)
        return runs.seed_infection(20).run(until=120.0).peak_infected

    before = peaks(0.10, seed=1)
    paired, independent = peaks(0.095, seed=1) - before, peaks(0.095, seed=2) - before
    assert paired.mean() < 0.0
    assert paired.var() < 0.25 * independent.var()


def test_ensemble_guards():
    graph, model = _graph(_contacts(60)), _model()
    for bad in (0, -1):
        with pytest.raises(ValueError, match="replicas must be positive"):
            fs.Ensemble(graph, model, bad, device="cpu")
    with pytest.raises(TypeError):
        fs.Ensemble(graph, model, True, device="cpu")
    for other, config in (
        (fs.SIRModel(), None),
        (model, fs.EngineConfig(stepping="adaptive")),
        (model, fs.EngineConfig(epsilon=0.03)),
    ):
        with pytest.raises(TypeError, match="fixed steps"):
            fs.Ensemble(graph, other, 2, device="cpu", config=config)
    runs = fs.Ensemble(graph, model, 2, device="cpu", seed=3,
                       config=fs.EngineConfig(time_step=0.5))
    assert runs.seed == 3 and runs.time_step == 0.5 and "replicas=2" in repr(runs)
    assert fs.Ensemble(graph, model, 2, device="cpu").seed != 3
    runs.seed_infection(50)
    with pytest.raises(ValueError, match="50 of 60 are taken"):
        runs.seed_infection(11)
    with pytest.raises(ValueError):
        runs.run(until=float("nan"))
    with pytest.raises(ValueError):
        runs.run(until=10.0, record_every=0.0)
    assert runs.run(until=0.0).counts.tolist() == [[[10, 50, 0, 0]]] * 2
    runs.set_initial_state(torch.zeros(60, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="reset"):
        runs.seed_infection(1)
    assert runs.reset().seed_infection(4).run(until=0.0)["E"].tolist() == [[4], [4]]


def test_batches_fit_the_memory_and_fill_the_tiles(monkeypatch):
    graph = fs.regular_graph(1_000, degree=4, algorithm="circulant", device="cpu")
    runs = fs.Ensemble(graph, _model(), 1, device="cpu")
    free = {"bytes": 0}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free["bytes"], 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    run = 1_000 * module._BYTES_PER_ENTRY / module._MEMORY_SHARE  # memory for one run
    limit = module._BATCH_ENTRIES // 1_000
    for replicas, room, width in (
        (1, 1e9, 1), (50, 1e9, 50), (limit, 1e9, limit),
        (100, 99.5, 64), (100, 40.5, 32), (100, 20.5, 20), (100, 1.5, 1), (100, 0.0, 1),
    ):
        runs.replicas, free["bytes"] = replicas, int(room * run)
        assert runs._batch_width() == width, (replicas, room)
    runs.replicas, free["bytes"] = 100_000, 10**15
    width = runs._batch_width()
    assert width % 32 == 0 and 0.9 * limit < width <= limit


_KERNEL_SCRIPT = """
import contextlib
import numpy as np
import torch
import flashspread as fs
from flashspread.engines import _fixed_step_batch as batch
from tests.test_fixed_step import _contacts, _graph, _model
from tests.test_fixed_step_ensemble import _placed, _scalar_runs, _seeded

class Window:
    def replay(self):
        for offset in range(4):
            self.batch._launch_step(offset)
        self.batch._step.add_(4)

# Interpreted kernels run at once and on host tensors, so stand in for CUDA Graphs.
torch.cuda.device = torch.cuda.graph = contextlib.nullcontext
torch.cuda.CUDAGraph = Window
batch._LIST_PROGRAMS, batch._HUB, batch._ENTRIES_PER_CHECK = 2, 12, 1

graph, model = _graph(_contacts({nodes})), _model(beta=0.1, transmission_mode="{mode}")
prepare = {prepare}
runs = prepare(fs.Ensemble(graph, model, {replicas}, device="cpu", seed=11))
runs._options = dict(runs._options, use_fused=True, use_cuda_graph=False, csr_strategy="{order}")
runs._batch_width = lambda: {width}
result = runs.run(until={until}, record_every=1.7, keep_infection_times=True)
assert result.counts.shape[0] == {replicas} and runs._batch.num_runs == {width}
assert (runs._batch.numbers is None) == ("{order}" == "thread")
compared = sorted({0, 1, {replicas} // 2, {replicas} - 1})
scalar = _scalar_runs(graph, model, compared, {until}, prepare)
for r, (single, infected_at) in zip(compared, scalar):
    if "{mode}" == "constant":
        np.testing.assert_array_equal(result.infected_at[r], infected_at)
        np.testing.assert_array_equal(result[r].counts, single.counts)
    else:
        np.testing.assert_allclose(result.infected_at[r], infected_at, atol=1e-4)
assert np.isfinite(result.infected_at).mean() > 0.25
"""


@requires_triton_interpreter
@pytest.mark.parametrize(
    ("nodes", "replicas", "width", "order", "prepare", "mode", "until"),
    [
        (70, 37, 37, "degree", "_seeded", "constant", 13.0),
        (70, 11, 4, "thread", "_seeded", "constant", 13.0),
        (50, 5, 5, "degree", "_placed", "constant", 90.0),
        (40, 3, 3, "thread", "_seeded", "age_dependent", 9.0),
    ],
    ids=["two tiles and hubs", "three batches", "given state, to the end", "age-dependent"],
)
def test_runs_side_by_side_are_scalar_runs(nodes, replicas, width, order, prepare, mode, until):
    script = _KERNEL_SCRIPT
    for name, value in dict(nodes=nodes, replicas=replicas, width=width, order=order,
                            prepare=prepare, mode=mode, until=until).items():
        script = script.replace("{" + name + "}", str(value))
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("prepare", [_seeded, _placed])
def test_runs_on_a_gpu_are_the_runs_of_a_cpu(weighted, prepare, monkeypatch):
    graph = _graph(_contacts(3_000)) if weighted else fs.regular_graph(
        3_000, degree=8, seed=1, device="cpu"
    )
    model = _model(beta=0.1 if weighted else 0.25)
    compared = (0, 31, 32, 69)
    scalar = _scalar_runs(graph, model, compared, 40.0, prepare)
    for width in (None, 32):
        runs = prepare(fs.Ensemble(graph.csr.to("cuda"), model, 70, device="cuda", seed=11))
        if width:
            monkeypatch.setattr(runs, "_batch_width", lambda: width)
        result = runs.run(until=40.0, record_every=1.7, keep_infection_times=True)
        for r, (single, infected_at) in zip(compared, scalar):
            np.testing.assert_array_equal(result.infected_at[r], infected_at)
            np.testing.assert_array_equal(result[r].counts, single.counts)
