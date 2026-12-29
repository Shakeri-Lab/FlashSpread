#!/usr/bin/env python
"""Check a release on a GPU, and record that it was checked.

Continuous integration has no GPU. This script fills the gap: it runs on one and writes a
record to ``results/release/``. The release workflow only publishes source for which a record
of a complete, successful check exists.

  tests      every test that needs a GPU
  accuracy   the SEIR model against exact event-driven simulation, and its own error estimate
  timing     setup and run time of single runs, and time per run of ensembles
  features   run time with schedules, vaccines, layers, waning immunity, and of exact SIR
  choices    settings that the engine chooses by itself, against their alternatives

    python experiments/gpu_release_check.py                       # on a GPU
    python experiments/gpu_release_check.py --device cpu --quick  # logic check, no GPU
    python experiments/gpu_release_check.py --verify              # is this source checked?
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ElementTree

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results" / "release"
DEGREE, UNTIL = 8, 80.0
MODEL = dict(beta=0.25, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
# Exact event-driven simulation: 3,000 runs, N=10,000, random_regular(seed=0), 100 initially
# exposed at age 0, MODEL above, 0.1-day grid. Values are (mean, standard error); times in days.
EXACT = {"peak": (0.38142, 0.00009), "t_peak": (24.925, 0.009), "t_half": (16.465, 0.006)}


def digest() -> str:
    """Fingerprint of the package's source, which a record is tied to."""
    total = hashlib.sha256()
    for path in sorted((ROOT / "flashspread").rglob("*.py")):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        total.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + content + b"\0")
    return total.hexdigest()


def version() -> str:
    text = (ROOT / "flashspread" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "(.+)"$', text, re.MULTILINE).group(1)


def problems(record: dict) -> list[str]:
    """Why a record does not show that this source works on a GPU."""
    found = []
    if record.get("digest") != digest():
        found.append("it is about other source code")
    if record.get("environment", {}).get("device", "cpu") == "cpu" or record.get("quick"):
        found.append("it is not a complete run on a GPU")
    tests = record.get("results", {}).get("tests", {})
    if not tests.get("passed") or tests.get("failed"):
        found.append(f"{tests.get('passed', 0)} GPU tests passed and "
                     f"{len(tests.get('failed', []))} failed")
    if not record.get("results", {}).get("accuracy", {}).get("within_limits"):
        found.append("accuracy was not within its limits")
    if record.get("errors"):
        found.append(f"parts failed: {', '.join(record['errors'])}")
    return found


def verify() -> int:
    records = sorted(RECORDS.glob("*.json"))
    for path in records:
        found = problems(json.loads(path.read_text(encoding="utf-8")))
        if not found:
            print(f"{path.relative_to(ROOT)} covers this source, version {version()}")
            return 0
        print(f"{path.relative_to(ROOT)}: {'; '.join(found)}")
    print(f"No record in {RECORDS.relative_to(ROOT)}/ covers this source. Run "
          "experiments/gpu_release_check.py on a GPU and commit what it writes.")
    return 1


# ---- the parts ------------------------------------------------------------------------


def part_tests(device, quick) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "report.xml"
        command = [sys.executable, "-m", "pytest", "-q", "-m", "gpu", "--strict-markers",
                   "-p", "no:cacheprovider", f"--junit-xml={report}"]
        subprocess.run(command + (["tests/test_random_streams.py"] if quick else []), cwd=ROOT)
        cases = list(ElementTree.parse(report).getroot().iter("testcase"))
    outcome = {"passed": 0, "skipped": [], "failed": []}
    for case in cases:
        name = f"{case.get('classname')}::{case.get('name')}"
        if case.find("failure") is not None or case.find("error") is not None:
            outcome["failed"].append(name)
        elif case.find("skipped") is not None:
            outcome["skipped"].append(name)
        else:
            outcome["passed"] += 1
    return outcome


def part_accuracy(device, quick) -> dict:
    import numpy as np

    import flashspread as fs

    n, runs = 10_000, 16 if quick else 2_000
    graph, model = random_regular(n, 0, device), fs.SEIRModel(**MODEL)
    result = (fs.Ensemble(graph, model, runs, device=device, seed=3)
              .seed_infection(n // 100).run(until=UNTIL, record_every=0.1))
    infected, cumulative = result["I"] / n, 1.0 - result["S"] / n
    values = {
        "peak": infected.max(axis=1),
        "t_peak": result.times[infected.argmax(axis=1)],
        "t_half": np.array([np.interp(0.5 * run[-1], run, result.times) for run in cumulative]),
    }
    outcome, within = {"runs": runs}, True
    for name, (exact, exact_error) in EXACT.items():
        difference = float(values[name].mean() - exact)
        error = float(np.hypot(values[name].std(ddof=1) / math.sqrt(runs), exact_error))
        outcome[name] = {"difference": round(difference, 5), "standard_error": round(error, 5)}
        within &= abs(difference) < 5.0 * error + 0.001 * exact
    # How much later infections would come if no step had missed a dose, in days.
    size = 20_000 if quick else 1_000_000
    sim = fs.Simulator(random_regular(size, 1, device), model, device=device, seed=0)
    sim.seed_infection(size // 100).run(until=UNTIL)
    errors = sim.engine.infection_time_errors()
    outcome["self_check"] = {"nodes": size, "mean_days": round(float(errors.mean()), 6),
                             "largest_days": round(float(errors.max()), 4),
                             "share_above_0.1_day": float((errors > 0.1).double().mean())}
    outcome["within_limits"] = bool(within and errors.mean() < 0.01)
    return outcome


def part_timing(device, quick) -> dict:
    import flashspread as fs

    model = fs.SEIRModel(**MODEL)
    single, ensembles = [], []
    for kind, n in cases(quick):
        graph = build(kind, n, device)
        for stepping in ("fixed", "adaptive"):
            config = fs.EngineConfig(stepping=stepping)
            sim = fs.Simulator(graph, model, device=device, seed=0, config=config)
            single.append({"graph": kind, "nodes": n, "stepping": stepping, **times(sim, quick)})
            print("  ", json.dumps(single[-1]), flush=True)
            del sim
    shapes = [(10_000, 4)] if quick else [(10_000, 1), (10_000, 32), (10_000, 1_024),
                                         (100_000, 256), (1_000_000, 32)]
    for n, runs in shapes:
        ensemble = fs.Ensemble(random_regular(n, 1, device), model, runs, device=device, seed=0)
        ensemble.seed_infection(n // 100)
        seconds = []
        for _ in range(2 if quick else 5):  # the first compiles and warms up
            began = time.perf_counter()
            result = ensemble.run(until=UNTIL)
            seconds.append(time.perf_counter() - began)
        ensembles.append({"nodes": n, "runs": runs, "ms_per_run": ms(min(seconds[1:]) / runs),
                          "all_ms": [ms(value) for value in seconds],
                          "peak": round(float(result.peak_infected.mean()) / n, 4)})
        print("  ", json.dumps(ensembles[-1]), flush=True)
    return {"single_runs": single, "ensembles": ensembles}


def part_features(device, quick) -> list[dict]:
    import flashspread as fs

    n = 20_000 if quick else 1_000_000
    graph = random_regular(n, 1, device)
    week = fs.Schedule([0, 5], [1.0, 0.6], period=7)
    layered = fs.layers(home=random_regular(n, 2, device), work=graph)
    beta, fixed = MODEL["beta"], fs.EngineConfig(stepping="fixed")
    vaccine = fs.Vaccination(time=20.0, share=0.5, efficacy=0.8)
    models = {
        "none": (graph, fs.SEIRModel(**MODEL)),
        "weekly schedule": (graph, fs.SEIRModel(**{**MODEL, "beta": beta * week})),
        "gamma holding times": (graph, fs.SEIRModel(
            beta=beta, latent=fs.Gamma(5.0, 3.0), infectious=fs.Gamma(7.5, 3.0))),
        "vaccine and isolation": (graph, fs.SEIRModel(
            **MODEL, interventions=[vaccine, fs.Isolation(after=2.0, share=0.5)])),
        "two layers": (layered, fs.SEIRModel(**{**MODEL, "beta": {"home": 0.1, "work": 0.1}})),
        "waning immunity": (graph, fs.SEIRModel(**MODEL, immunity=fs.Gamma(30.0, 4.0))),
        "exact SIR": (graph, fs.SIRModel(beta=beta, gamma=0.15)),
    }
    rows = []
    for name, (contacts, model) in models.items():
        sim = fs.Simulator(contacts, model, device=device, seed=0, config=fixed)
        rows.append({"feature": name, "nodes": n, **times(sim, quick)})
        print("  ", json.dumps(rows[-1]), flush=True)
        del sim
    return rows


def part_choices(device, quick) -> list[dict]:
    import flashspread as fs
    from flashspread.engines import _fixed_step_batch as batch

    model, rows = fs.SEIRModel(**MODEL), []
    limits = ("_MAX_SOLVED_AT_ONCE", "_MAX_SOLVED_AT_ONCE_WITH_HUBS")
    chosen = {name: getattr(batch, name) for name in ("_LANES", *limits)}
    try:
        for kind, n in cases(quick):
            graph, reference = build(kind, n, device), None
            orders = ("degree", "thread") if kind == "hub-heavy" else ("thread",)
            if device.type == "cpu":  # one way only, to check the logic
                orders = ("auto",)
            for order in orders:
                for lanes in (1, 8):
                    for at_once in (True, False):
                        batch._LANES = lanes
                        for name in limits:
                            setattr(batch, name, 1 << 40 if at_once else 0)
                        sim = fs.Simulator(graph, model, device=device, seed=0,
                                           config=fs.EngineConfig(traversal=order))
                        row = {"graph": kind, "nodes": n, "order": order, "lanes": lanes,
                               "solves": "at once" if at_once else "from a list",
                               **times(sim, quick)}
                        infected_at = sim.engine.infected_at
                        reference = infected_at if reference is None else reference
                        row["differing_nodes"] = int((infected_at != reference).sum())
                        rows.append(row)
                        print("  ", json.dumps(row), flush=True)
                        del sim, infected_at
    finally:
        for name, value in chosen.items():
            setattr(batch, name, value)
    if any(row["differing_nodes"] for row in rows):
        raise AssertionError("the way of working through the edges changed the result")
    return rows


# ---- helpers --------------------------------------------------------------------------


def cases(quick) -> list[tuple[str, int]]:
    if quick:
        return [("random regular", 20_000), ("hub-heavy", 20_000)]
    sizes = (10_000, 100_000, 1_000_000, 10_000_000)
    return [("random regular", n) for n in sizes] + [("hub-heavy", n) for n in sizes[1:3]]


def build(kind: str, n: int, device):
    import flashspread as fs

    if kind == "random regular":
        return random_regular(n, 1, device)
    return fs.barabasi_albert(n, DEGREE // 2, seed=1, device=device).csr


def random_regular(n: int, seed: int, device):
    """Random degree-8 graph: the union of four random permutations and their inverses.

    About 30 self-loops or repeated edges are expected in total, whatever ``n`` is.
    """
    import numpy as np
    import torch

    import flashspread as fs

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


def ms(seconds: float) -> float:
    return round(1e3 * seconds, 4)


def times(sim, quick) -> dict:
    """Median time to set up a run from 1% exposed nodes, and to simulate and sample it."""
    import numpy as np
    import torch

    def now() -> float:
        if sim.device.type == "cuda":
            torch.cuda.synchronize(sim.device)
        return time.perf_counter()

    setup, run = [], []
    for attempt in range(2 if quick else 8):  # the first compiles and warms up
        entered = now()
        sim.reset(episode=attempt % 2).seed_infection(sim.num_nodes // 100)
        began = now()
        trajectory = sim.run(until=UNTIL)
        setup.append(began - entered)
        run.append(now() - began)
    return {"setup_ms": ms(np.median(setup[1:])), "run_ms": ms(np.median(run[1:])),
            "slowest_run_ms": ms(max(run[1:])), "steps": int(sim.engine.total_steps),
            "peak": round(trajectory.peak_infected / sim.num_nodes, 4)}


PARTS = {"tests": part_tests, "accuracy": part_accuracy, "timing": part_timing,
         "features": part_features, "choices": part_choices}


def environment(device) -> dict:
    import torch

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
            "device": "cpu", "commit": git("rev-parse", "--short", "HEAD")}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(device=properties.name, memory_gb=round(properties.total_memory / 1e9, 1))
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--verify", action="store_true",
                        help="only look for a record of a successful check of this source")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true", help="tiny sizes, to check the logic")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--output", help="JSON path (default: results/release/...)")
    args = parser.parse_args()
    if args.verify:
        return verify()

    import torch

    sys.path.insert(0, str(ROOT))
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("no usable CUDA device; use --device cpu --quick to check the logic only")
    device = torch.zeros(0, device=args.device).device
    record = {"version": version(), "digest": digest(), "environment": environment(device),
              "quick": args.quick, "results": {}, "errors": {}}
    print(json.dumps(record["environment"]), flush=True)
    for name in args.parts:
        print(f"\n== {name}", flush=True)
        began = time.perf_counter()
        try:
            record["results"][name] = PARTS[name](device, args.quick)
        except Exception as exc:  # noqa: BLE001 - one part must not hide the others
            traceback.print_exc()
            record["errors"][name] = f"{type(exc).__name__}: {exc}"
        if name in ("tests", "accuracy"):
            print("  ", json.dumps(record["results"].get(name)), flush=True)
        print(f"   {time.perf_counter() - began:.0f} s", flush=True)

    slug = re.sub(r"[^A-Za-z0-9]+", "-", record["environment"]["device"]).strip("-")
    path = Path(args.output) if args.output else RECORDS / f"{version()}-{slug}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")
    found = problems(record)
    print("This record allows the release." if not found else
          f"This record does not allow a release: {'; '.join(found)}.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
