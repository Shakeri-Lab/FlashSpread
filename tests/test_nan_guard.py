"""A NaN node age must stop a renewal simulation, on every engine.

The engines validate the ages they are given, so a NaN can only come from a bug
or from writing to ``engine.age`` directly. The safety net is the tau check: a
non-finite rate poisons the step. ``tl.maximum`` defeated it on CUDA by
returning its other operand for a NaN, which turned a NaN age into a zero
hazard: the node simply never progressed. Triton 3.7's interpreter propagated
the NaN regardless, so the suite stayed green until a release interpreted
``tl.maximum`` the way the hardware does.
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest

import flashspread as fs
from flashspread.engines import create_ensemble_engine

from .conftest import requires_triton_interpreter


def _graph(device):
    return fs.regular_graph(64, degree=4, seed=0, algorithm="circulant", device=device)


@requires_triton_interpreter
def test_scalar_rate_kernel_poisons_tau_on_a_nan_age():
    """Follow a NaN age through rate evaluation, reduction, and tau."""
    script = """
import torch
from flashspread.core.flash_renewal_kernel import (
    _flash_renewal_finalize_tau_kernel,
    _flash_renewal_rate_from_pressure_kernel,
)

state = torch.tensor([1, 2, 0, 3], dtype=torch.int32)
for poisoned in (None, 0, 1):
    age = torch.tensor([1.0, 2.0, 0.0, 0.0])
    if poisoned is not None:
        age[poisoned] = float("nan")
    rates, partial = torch.zeros(4), torch.zeros(1)
    _flash_renewal_rate_from_pressure_kernel[(1,)](
        torch.zeros(4), age, state, 1.4, 0.7, 1.6, 0.9, rates, partial, 4,
        STATE_S=0, STATE_E=1, STATE_I=2, BLOCK_SIZE=4,
    )
    tau, step = torch.zeros(1), torch.zeros(1, dtype=torch.int64)
    _flash_renewal_finalize_tau_kernel[(1,)](
        partial, tau, torch.zeros(1, dtype=torch.float64), step, 0.03, 0.125,
        ACCUMULATE_TIME=0,
    )
    if poisoned is None:
        assert bool(torch.isfinite(rates).all()) and 0.0 < float(tau) <= 0.125
    else:
        assert bool(torch.isnan(rates[poisoned])), rates
        assert bool(torch.isinf(partial)) and bool(torch.isnan(tau)), (partial, tau)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("transmission", ["constant", "age_dependent"])
def test_simulator_raises_on_a_nan_age(device, transmission):
    model = fs.SEIRModel(beta=0.3, transmission_mode=transmission)
    config = fs.EngineConfig(stepping="adaptive")  # fixed steps have no stored ages
    sim = fs.Simulator(_graph(device), model, device=device, seed=0, config=config)
    sim.seed_infection(8)
    node = int((sim.engine.state == model.exposed).nonzero()[0])
    sim.engine.age[node] = float("nan")
    with pytest.raises(FloatingPointError):
        sim.step()


@pytest.mark.parametrize("device", _DEVICES)
def test_ensemble_raises_on_a_nan_age(device):
    model = fs.SEIRModel(beta=0.3)
    engine = create_ensemble_engine(_graph(device), model, 3, device=device, seed=0)
    engine.seed_infection(8)
    node = int((engine.state[:, 1] == model.exposed).nonzero()[0])
    engine.age[node, 1] = float("nan")
    with pytest.raises(FloatingPointError):
        engine.step()
