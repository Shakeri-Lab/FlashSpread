#!/usr/bin/env python
"""Measure on a GPU what the December 2026 code review could only infer on a CPU.

It changes nothing in the package. Five independent parts:

  throughput  one engine, one setting, two degree-8 graphs: the circulant used by the
              published benchmarks and a random regular graph
  lag         epidemic timing against exact event-driven simulation, for the default
              ``tau_max=1.0`` and for the ``tau_max=0.1`` every fidelity script uses
  recording   where ``run(until=100)`` really stops and how it samples, with defaults
  nan         whether a NaN node age is detected or silently ignored
  stepper     prototype of a fixed-step scheme (see ``FixedStepSEIR``): accuracy, and
              wall time to day 80 against the default engine

A failing part is reported and does not stop the others. Results are printed and written
to ``results/gpu_review_check/``.

    python experiments/gpu_review_check.py                       # on a GPU
    python experiments/gpu_review_check.py --device cpu --quick  # logic check, no GPU
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import flashspread as fs  # noqa: E402
from flashspread.engines import create_ensemble_engine  # noqa: E402

DEGREE = 8
MODEL = dict(beta=0.25, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
# (S, E, I, R) fractions of the acceptance harness's early and peak checkpoints.
PHASES = {"early": (0.98, 0.01, 0.01, 0.0), "peak": (0.45, 0.15, 0.25, 0.15)}
# Exact event-driven reference: 3,000 runs, N=10,000, random_regular(seed=0), 100 initially
# exposed at age 0, MODEL above, 0.1-day grid. Values are (mean, standard error); times in days.
EXACT = {"peak": (0.38142, 0.00009), "t_peak": (24.925, 0.009), "t_half": (16.465, 0.006)}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def random_regular(n: int, seed: int, device, copies: int = 1):
    """Random degree-8 graph: the union of four random permutations and their inverses.

    About 30 self-loops or repeated edges are expected in total, whatever ``n`` is.
    ``copies`` builds that many disjoint copies of the same graph.
    """
    rng = np.random.default_rng(seed)
    columns = []
    for _ in range(DEGREE // 2):
        forward = torch.from_numpy(rng.permutation(n).astype(np.int32)).to(device)
        inverse = torch.empty_like(forward)
        inverse[forward.long()] = torch.arange(n, dtype=torch.int32, device=device)
        columns += [forward, inverse]
    col = torch.stack(columns, dim=1)
    if copies > 1:
        shift = torch.arange(copies, dtype=torch.int32, device=device).view(-1, 1, 1) * n
        col = (col.unsqueeze(0) + shift).reshape(-1, DEGREE)
    row = torch.arange(0, col.numel() + 1, DEGREE, dtype=torch.int32, device=device)
    return fs.from_csr(row, col.reshape(-1).contiguous())


def observables(infected: np.ndarray, cumulative: np.ndarray, times: np.ndarray) -> dict:
    """Peak, peak time and half-epidemic time per run, for ``[runs, times]`` fractions."""
    final = cumulative[:, -1]
    return {
        "peak": infected.max(axis=1),
        "t_peak": times[infected.argmax(axis=1)],
        "t_half": np.array([np.interp(0.5 * f, c, times) for f, c in zip(final, cumulative)]),
    }


def against_exact(values: dict) -> dict:
    out = {}
    for name, (exact, exact_se) in EXACT.items():
        x = np.asarray(values[name], dtype=float)
        out[f"d_{name}"] = round(float(x.mean() - exact), 4)
        out[f"se_{name}"] = round(float(np.hypot(x.std(ddof=1) / math.sqrt(len(x)), exact_se)), 4)
    return out


class FixedStepSEIR:
    """Prototype: exact holding times, exposure to realised infectious time, fixed step.

    A holding time is drawn once, when a node enters E or I, and stored as the absolute time
    of its next transition. Each step first settles those transitions, which do not depend
    on neighbours, then exposes every susceptible node to the time each in-neighbour was
    actually infectious within the step. There is no hazard evaluation and no adaptive
    step. The remaining error is that a node infected in a step cannot infect others in the
    same step, so the step must be shorter than the latent period. Constant transmission only.
    """

    def __init__(self, graph, model, device, seed: int = 0):
        self.graph, self.n, self.device = graph, graph.num_nodes, device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.beta = float(model.beta)
        self.ei = (math.log(model.median_ei), math.sqrt(2 * math.log(model.mean_ei / model.median_ei)))
        self.ir = (math.log(model.median_ir), math.sqrt(2 * math.log(model.mean_ir / model.median_ir)))
        self.state = torch.zeros(self.n, dtype=torch.int32, device=device)
        self.next_time = torch.full((self.n,), math.inf, device=device)
        self.normal = torch.empty(self.n, device=device)
        self.uniform = torch.empty(self.n, device=device)
        self.time = 0.0
        if device.type == "cuda":
            from flashspread.core.flash_neighbor import FlashNeighborInfectivity

            self.gather = FlashNeighborInfectivity(graph).compute_influence
        else:
            from flashspread.core.reference import reference_influence_infectivity_csr

            self.gather = lambda payload: reference_influence_infectivity_csr(graph, payload)

    def expose(self, nodes: torch.Tensor) -> None:
        z = torch.randn(nodes.numel(), device=self.device, generator=self.rng)
        self.state[nodes] = 1
        self.next_time[nodes] = self.time + torch.exp(self.ei[0] + self.ei[1] * z)

    def step(self, tau: float) -> None:
        start, stop = self.time, self.time + tau
        self.normal.normal_(generator=self.rng)
        self.uniform.uniform_(generator=self.rng)
        # Nodal transitions. ``begin`` is when a node's infectious time starts in this step.
        becomes_i = (self.state == 1) & (self.next_time < stop)
        begin = torch.where(becomes_i, self.next_time, start)
        recovery = self.next_time + torch.exp(self.ir[0] + self.ir[1] * self.normal)
        self.next_time = torch.where(becomes_i, recovery, self.next_time)
        infectious = becomes_i | (self.state == 2)
        recovers = infectious & (self.next_time < stop)
        end = torch.where(recovers, self.next_time, stop)
        exposure = self.gather(torch.where(infectious, end - begin, 0.0))
        # Infection. A node cannot be in both draws, so each random array is used once per node.
        probability = -torch.expm1(-self.beta * exposure)
        infected = (self.state == 0) & (self.uniform < probability)
        moment = start + tau * self.uniform / probability.clamp_min(1e-30)
        latent = moment + torch.exp(self.ei[0] + self.ei[1] * self.normal)
        self.next_time = torch.where(infected, latent, self.next_time)
        self.state = torch.where(
            infected, 1, torch.where(recovers, 3, torch.where(infectious, 2, self.state))
        ).to(torch.int32)
        self.time = stop


def part_throughput(device, quick):
    rows = []
    for n in (20_000,) if quick else (1_000_000, 10_000_000):
        graphs = {
            "circulant": fs.regular_graph(n, DEGREE, seed=0, algorithm="circulant", device=device).csr,
            "random regular": random_regular(n, 0, device),
        }
        rng = np.random.default_rng(1)
        age = torch.from_numpy(rng.uniform(0.0, 8.0, n).astype(np.float32)).to(device)
        states = {
            phase: torch.from_numpy(rng.choice(4, n, p=p).astype(np.int32)).to(device)
            for phase, p in PHASES.items()
        }
        for name, graph in graphs.items():
            traversal = "thread" if device.type == "cuda" else "auto"
            sim = fs.Simulator(graph, fs.SEIRModel(**MODEL), device=device, seed=0,
                               config=fs.EngineConfig(traversal=traversal))
            for phase, state in states.items():
                seconds = []
                for _ in range(5 if quick else 25):
                    sim.set_initial_state(state, age)
                    sync(device)
                    began = time.perf_counter()
                    sim.step()
                    sync(device)
                    seconds.append(time.perf_counter() - began)
                step = float(np.median(seconds[len(seconds) // 5:])) / sim.steps_per_launch
                rows.append({"nodes": n, "graph": name, "phase": phase,
                             "us_per_step": round(step * 1e6, 2), "G_NUPS": round(n / step / 1e9, 3)})
            del sim
    return rows


def part_lag(device, quick):
    n, runs = 10_000, 8 if quick else 64
    graph = random_regular(n, 0, device)
    grid = np.arange(0.0, 80.0, 0.1)
    rows = []
    for tau_max in (1.0,) if quick else (1.0, 0.1):
        engine = create_ensemble_engine(graph, fs.SEIRModel(**MODEL), runs, device=device, seed=5,
                                        epsilon=0.03, tau_max=tau_max)
        engine.seed_infection(100)
        clocks = [engine.current_time.cpu().numpy().copy()]
        counts = [engine.count_by_state().cpu().numpy()]
        while clocks[-1].min() < grid[-1] and counts[-1][:, 1:3].any():
            engine.step()
            clocks.append(engine.current_time.cpu().numpy().copy())
            counts.append(engine.count_by_state().cpu().numpy())
        clocks, counts = np.array(clocks), np.array(counts) / n
        sampled = np.stack([
            counts[np.searchsorted(clocks[:, r], grid, side="right") - 1, r] for r in range(runs)
        ])
        values = observables(sampled[:, :, 2], 1.0 - sampled[:, :, 0], grid)
        rows.append({"epsilon": 0.03, "tau_max": tau_max, "runs": runs, "steps": len(clocks) - 1,
                     **against_exact(values)})
    return rows


def part_recording(device, quick):
    n = 10_000
    sim = fs.Simulator(random_regular(n, 0, device), fs.SEIRModel(**MODEL), device=device, seed=0)
    trajectory = sim.seed_infection(100).run(until=100.0, record_every=1.0)
    return {"asked_until": 100.0, "asked_every": 1.0, "steps_per_launch": sim.steps_per_launch,
            "stopped_at": round(float(trajectory.times[-1]), 2), "samples": len(trajectory),
            "largest_gap_days": round(float(np.diff(trajectory.times).max()), 2)}


def part_nan(device, quick):
    sim = fs.Simulator(random_regular(10_000, 0, device), fs.SEIRModel(**MODEL), device=device, seed=0)
    sim.seed_infection(100)
    node = int((sim.engine.state == 1).nonzero()[0])
    sim.engine.age[node] = float("nan")
    try:
        sim.step()
    except (FloatingPointError, ValueError) as exc:
        return {"nan_age_detected": True, "message": str(exc)[:100]}
    return {"nan_age_detected": False, "age_after_step": str(float(sim.engine.age[node]))}


def part_stepper(device, quick):
    model = fs.SEIRModel(**MODEL)
    n, runs, tau = 10_000, 8 if quick else 64, 0.5
    # Accuracy: all replicates as disjoint copies of one graph, advanced together.
    stepper = FixedStepSEIR(random_regular(n, 0, device, copies=runs), model, device, seed=3)
    rng = np.random.default_rng(9)
    seeds = np.concatenate([r * n + rng.choice(n, 100, replace=False) for r in range(runs)])
    stepper.expose(torch.from_numpy(seeds).to(device))
    offset = torch.arange(runs, device=device).repeat_interleave(n) * 4
    times, counts = [0.0], []
    while True:
        counts.append(torch.bincount(stepper.state + offset, minlength=4 * runs).view(runs, 4).cpu().numpy())
        if stepper.time >= 80.0:
            break
        stepper.step(tau)
        times.append(stepper.time)
    fractions = np.array(counts).transpose(1, 0, 2) / n
    grid = np.arange(0.0, 80.0, 0.1)
    fine = np.stack([[np.interp(grid, times, run[:, k]) for k in range(4)] for run in fractions])
    values = observables(fine[:, 2], 1.0 - fine[:, 0], grid)
    result = {"accuracy": {"tau": tau, "runs": runs, "steps": len(times) - 1, **against_exact(values)}}

    result["time_to_day_80"] = [
        time_to_day_80(device, size, tau, attempts=2 if quick else 4)
        for size in ((20_000,) if quick else (1_000_000, 10_000_000))
    ]
    return result


def time_to_day_80(device, n, tau, attempts):
    """Wall time for a whole epidemic on one random graph, both from 1% exposed.

    The prototype is plain PyTorch, one kernel per operation, so its time is an upper bound
    on what a fused version would need. The first attempt includes compilation and is dropped.
    """
    model = fs.SEIRModel(**MODEL)
    graph = random_regular(n, 1, device)
    sim = fs.Simulator(graph, model, device=device, seed=0)
    default, fixed, steps = [], [], round(80.0 / tau)
    for attempt in range(attempts):
        sim.reset(episode=attempt).seed_infection(n // 100)
        sync(device)
        began = time.perf_counter()
        trajectory = sim.run(until=80.0)
        sync(device)
        default.append(time.perf_counter() - began)

        stepper = FixedStepSEIR(graph, model, device, seed=attempt)
        stepper.expose(torch.randperm(n, device=device)[: n // 100])
        peak = 0
        sync(device)
        began = time.perf_counter()
        for index in range(steps):
            stepper.step(tau)
            if index % 2:  # record daily, as the default run does
                peak = max(peak, int((stepper.state == 2).sum()))
        sync(device)
        fixed.append(time.perf_counter() - began)
    default_s, fixed_s = float(np.median(default[1:])), float(np.median(fixed[1:]))
    return {"nodes": n, "default_steps": int(sim.engine.total_steps), "fixed_steps": steps,
            "default_s": round(default_s, 4), "fixed_s": round(fixed_s, 4),
            "speedup": round(default_s / fixed_s, 2),
            "default_peak": round(trajectory.peak_infected / n, 4), "fixed_peak": round(peak / n, 4)}


PARTS = {"throughput": part_throughput, "lag": part_lag, "recording": part_recording,
         "nan": part_nan, "stepper": part_stepper}


def environment(device) -> dict:
    def git(*args):
        try:
            return subprocess.run(("git", "-C", str(ROOT), *args), capture_output=True,
                                  text=True, check=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    try:
        import triton

        triton_version = triton.__version__
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        triton_version = f"unavailable: {exc}"
    info = {"machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton_version,
            "device": "cpu", "commit": git("rev-parse", "--short", "HEAD"),
            "package_modified": bool(git("status", "--porcelain", "--", "flashspread"))}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(device=properties.name, memory_gb=round(properties.total_memory / 1e9, 1))
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true", help="tiny sizes, to check the logic")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--output", help="JSON path (default: results/gpu_review_check/...)")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("no usable CUDA device; use --device cpu --quick to check the logic only")
    device = torch.zeros(0, device=args.device).device
    report = {"environment": environment(device), "quick": args.quick, "results": {}, "errors": {}}
    print(json.dumps(report["environment"]), flush=True)
    for name in args.parts:
        began = time.perf_counter()
        try:
            report["results"][name] = PARTS[name](device, args.quick)
        except Exception as exc:  # noqa: BLE001 - one part must not hide the others
            traceback.print_exc()
            report["errors"][name] = f"{type(exc).__name__}: {exc}"
        print(f"\n== {name} ({time.perf_counter() - began:.0f} s)", flush=True)
        outcome = report["results"].get(name, report["errors"].get(name))
        for row in outcome if isinstance(outcome, list) else [outcome]:
            print("  ", json.dumps(row), flush=True)

    slug = "".join(c if c.isalnum() else "-" for c in report["environment"]["device"]).strip("-")
    default = ROOT / "results" / "gpu_review_check" / f"{slug}-{report['environment']['commit']}.json"
    path = Path(args.output) if args.output else default
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
