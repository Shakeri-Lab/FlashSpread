#!/usr/bin/env python
"""Measure on a GPU what the December 2026 code review could only infer on a CPU.

Five independent parts. The first four are about adaptive steps:

  throughput  one engine, one setting, two degree-8 graphs: the circulant used by the
              published benchmarks and a random regular graph
  lag         epidemic timing against exact event-driven simulation, for the default
              ``tau_max=0.1`` and for the former default of 1.0
  recording   where ``run(until=100)`` really stops and how it samples
  nan         whether a NaN node age is detected or silently ignored
  stepper     fixed steps, the default: accuracy against the same exact runs, and wall
              time to day 80 against adaptive steps, also on a hub-heavy graph

A failing part is reported and does not stop the others. Results are printed and written
to ``results/gpu_review_check/``.

    python experiments/gpu_review_check.py                       # on a GPU
    python experiments/gpu_review_check.py --device cpu --quick  # logic check, no GPU
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
ADAPTIVE = fs.EngineConfig(stepping="adaptive")
# (S, E, I, R) fractions of the acceptance harness's early and peak checkpoints.
PHASES = {"early": (0.98, 0.01, 0.01, 0.0), "peak": (0.45, 0.15, 0.25, 0.15)}
# Exact event-driven reference: 3,000 runs, N=10,000, random_regular(seed=0), 100 initially
# exposed at age 0, MODEL above, 0.1-day grid. Values are (mean, standard error); times in days.
EXACT = {"peak": (0.38142, 0.00009), "t_peak": (24.925, 0.009), "t_half": (16.465, 0.006)}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def random_regular(n: int, seed: int, device):
    """Random degree-8 graph: the union of four random permutations and their inverses.

    About 30 self-loops or repeated edges are expected in total, whatever ``n`` is.
    """
    rng = np.random.default_rng(seed)
    columns = []
    for _ in range(DEGREE // 2):
        forward = torch.from_numpy(rng.permutation(n).astype(np.int32)).to(device)
        inverse = torch.empty_like(forward)
        inverse[forward.long()] = torch.arange(n, dtype=torch.int32, device=device)
        columns += [forward, inverse]
    col = torch.stack(columns, dim=1)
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
                               config=replace(ADAPTIVE, traversal=traversal))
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
    sim = fs.Simulator(random_regular(n, 0, device), fs.SEIRModel(**MODEL), device=device, seed=0,
                       config=ADAPTIVE)
    trajectory = sim.seed_infection(100).run(until=100.0, record_every=1.0)
    return {"asked_until": 100.0, "asked_every": 1.0, "steps_per_launch": sim.steps_per_launch,
            "stopped_at": round(float(trajectory.times[-1]), 2), "samples": len(trajectory),
            "largest_gap_days": round(float(np.diff(trajectory.times).max()), 2)}


def part_nan(device, quick):
    sim = fs.Simulator(random_regular(10_000, 0, device), fs.SEIRModel(**MODEL), device=device, seed=0,
                       config=ADAPTIVE)
    sim.seed_infection(100)
    node = int((sim.engine.state == 1).nonzero()[0])
    sim.engine.age[node] = float("nan")
    try:
        sim.step()
    except (FloatingPointError, ValueError) as exc:
        return {"nan_age_detected": True, "message": str(exc)[:100]}
    return {"nan_age_detected": False, "age_after_step": str(float(sim.engine.age[node]))}


def part_stepper(device, quick):
    n, runs = 10_000, 8 if quick else 200
    sim = fs.Simulator(random_regular(n, 0, device), fs.SEIRModel(**MODEL), device=device, seed=3)
    grid = np.arange(0.0, 80.0, 0.1)
    fractions = []
    for run in range(runs):
        sim.reset(episode=run).seed_infection(100)
        sim.engine.simulate_until(80.0)
        fractions.append(sim.engine.counts_at(grid).cpu().numpy() / n)
    fractions = np.array(fractions)
    values = observables(fractions[:, :, 2], 1.0 - fractions[:, :, 0], grid)
    accuracy = {"time_step": sim.engine.time_step, "runs": runs, "steps": sim.engine.total_steps,
                **against_exact(values)}
    sizes = (20_000,) if quick else (10_000, 1_000_000, 10_000_000)
    cases = [("random regular", size) for size in sizes]
    cases.append(("hub-heavy", 20_000 if quick else 1_000_000))
    return {"accuracy": accuracy,
            "time_to_day_80": [time_to_day_80(device, kind, size, quick) for kind, size in cases]}


def time_to_day_80(device, kind, n, quick):
    """Wall time of ``run(until=80)`` from 1% exposed on one graph, per kind of step.

    ``setup_s`` is the time to set the initial condition, which is not part of ``s``.
    With fixed steps, all random numbers are drawn there.
    """
    if kind == "random regular":
        graph = random_regular(n, 1, device)
    else:
        graph = fs.barabasi_albert(n, DEGREE // 2, seed=1, device=device).csr
    model, row = fs.SEIRModel(**MODEL), {"graph": kind, "nodes": n}
    for stepping in ("adaptive", "fixed"):
        sim = fs.Simulator(graph, model, device=device, seed=0, config=fs.EngineConfig(stepping=stepping))
        seconds, setup = [], []
        for attempt in range(2 if quick else 4):  # the first also warms up
            entered = time.perf_counter()
            sim.reset(episode=attempt).seed_infection(n // 100)
            sync(device)
            began = time.perf_counter()
            trajectory = sim.run(until=80.0)
            sync(device)
            seconds.append(time.perf_counter() - began)
            setup.append(began - entered)
        row[stepping] = {"steps": int(sim.engine.total_steps), "s": round(float(np.median(seconds[1:])), 5),
                         "all_s": [round(value, 5) for value in seconds[1:]],
                         "setup_s": round(float(np.median(setup[1:])), 5),
                         "peak": round(trajectory.peak_infected / n, 4)}
        del sim
    row["speedup"] = round(row["adaptive"]["s"] / row["fixed"]["s"], 1)
    return row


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
