#!/usr/bin/env python
"""Sensitivity of the fused renewal engine to the thread-block size B.

The production engine launches its thread-per-node kernels with 128 nodes per Triton program
on the compiler's default of four warps: 128 threads per block, one node per thread. That
value is a tuning choice, not part of the method. This script measures other values WITHOUT
changing the package. Each measurement runs in a child process that

  1. loads ``flashspread/engines/renewal_fused.py`` with the block-size literals substituted
     (and ``num_warps`` passed to the three thread-path kernel launches), and
  2. runs the unmodified production acceptance harness
     (``experiments/benchmark_acceptance.py walltime``) on that engine.

Two sweeps are available:

  matched  B nodes per program on B/32 warps: the number of threads per block is B and each
           thread still owns one node. This is the sweep that answers "what if the number of
           threads per block is not 128?".
  fixed    B nodes per program on four warps: 128 threads per block, B/128 nodes per thread.

Two workloads: the seeded circulant with degree 8 (``regular-constant``) and the
Barabasi-Albert graph with m = 4 under the same thread-per-node traversal (``ba-thread``),
where one hub delays the other nodes of its block.

The substitution is asserted site by site, so a change in the engine source makes this script
fail loudly rather than measure something else. B = 128 with four warps goes through the same
substitution path and must reproduce the unpatched acceptance numbers; treat a disagreement as
a bug in this script. Report throughput relative to B = 128, not the absolute values: this
measures the current code, not the code version behind any earlier published number.

Usage:
    python experiments/bench_block_size.py                  # both workloads, matched sweep
    python experiments/bench_block_size.py --sweep fixed
    python experiments/bench_block_size.py --check          # CPU-side check of the substitution
"""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_MODULE = "flashspread.engines.renewal_fused"
DEFAULT_BLOCKS = (32, 64, 128, 256, 512)
DEFAULT_CASES = ("regular-constant", "ba-thread")


def patched_source(source: str, block: int, warps: int) -> str:
    """Return the engine source with the thread-path block size and warp count replaced."""

    def sub(pattern: str, repl: str, expected: int, text: str) -> str:
        text, count = re.subn(pattern, repl, text)
        if count != expected:
            raise SystemExit(
                f"engine source changed: expected {expected} match(es) of {pattern!r}, found {count}. "
                "Update experiments/bench_block_size.py before trusting a sweep."
            )
        return text

    # the three thread-path kernel launches (rate from pressure, rate, transition)
    source = sub(r"\bBLOCK_SIZE = 128\b", f"BLOCK_SIZE = {block}", 3, source)
    # one maximum-rate partial per program
    source = sub(r'(self\.csr_strategy == "warp" else) 128\b', rf"\1 {block}", 1, source)
    # padding of the active-node buffer: the last program issues a masked load of B entries
    source = sub(r"\b_SAFE_PAD = 128\b", f"_SAFE_PAD = {max(block, 128)}", 1, source)
    # warps per program on the same three launches
    source = sub(
        r"BLOCK_SIZE=BLOCK_SIZE,\n(\s*)\)",
        rf"BLOCK_SIZE=BLOCK_SIZE,\n\1    num_warps={warps},\n\1)",
        3,
        source,
    )
    return source


def install_patched_engine(block: int, warps: int) -> None:
    """Replace the engine module in ``sys.modules`` by the patched copy.

    The engine factory resolves the module by name at construction time, so every engine
    built afterwards in this process comes from the patched source.
    """
    spec = importlib.util.find_spec(ENGINE_MODULE)
    if spec is None or spec.origin is None:
        raise SystemExit(f"cannot locate {ENGINE_MODULE}")
    source = patched_source(Path(spec.origin).read_text(encoding="utf-8"), block, warps)
    module = importlib.util.module_from_spec(spec)
    sys.modules[ENGINE_MODULE] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)  # noqa: S102 - our own package source
    package = importlib.import_module("flashspread.engines")
    vars(package).pop("renewal_fused", None)
    # lazily exported names cached on the package before the patch must not survive it
    for name in ("RenewalEngineFused", "RenewalEngineFusedCUDAGraph"):
        vars(package).pop(name, None)


def child(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments"))
    install_patched_engine(args.block_size, args.num_warps)
    import benchmark_acceptance  # noqa: PLC0415 - must follow the patch

    harness_args = [
        "walltime", "--case", args.case, "--nodes", str(args.nodes),
        "--batch-steps", str(args.batch_steps), "--repetitions", str(args.repetitions),
        "--output", args.output,
    ]
    if args.dry_run:
        harness_args.append("--dry-run")
    status = benchmark_acceptance.main(harness_args)
    if status == 0 and args.output != "-":
        path = Path(args.output)
        document = json.loads(path.read_text(encoding="utf-8"))
        document["block_size_override"] = {
            "nodes_per_program": args.block_size,
            "num_warps": args.num_warps,
            "threads_per_block": 32 * args.num_warps,
            "note": (
                "Engine source patched in memory by experiments/bench_block_size.py; the "
                "recorded source digest is that of the unpatched files. Production uses "
                "128 nodes per program on 4 warps."
            ),
        }
        path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return status


def summarize(outdir: Path) -> None:
    rows = []
    for path in sorted(outdir.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        override = document.get("block_size_override")
        if not override or "results" not in document:
            continue
        for result in document["results"]:
            rows.append({
                "case": path.stem.rsplit("-B", 1)[0],
                "sweep": path.stem.split("-")[-1],
                "nodes_per_program": override["nodes_per_program"],
                "num_warps": override["num_warps"],
                "threads_per_block": override["threads_per_block"],
                "checkpoint": result["checkpoint"],
                "node_updates_per_second": result["node_updates_per_second_median"],
                "cv": result["elapsed_seconds_summary"]["coefficient_of_variation"],
                "gpu": document["metadata"]["gpu"]["name"],
                "commit": document["metadata"]["git"]["commit"][:7],
            })
    if not rows:
        print("no results to summarize")
        return
    base = {
        (r["case"], r["sweep"], r["checkpoint"]): r["node_updates_per_second"]
        for r in rows if r["nodes_per_program"] == 128
    }
    for r in rows:
        ref = base.get((r["case"], r["sweep"], r["checkpoint"]))
        r["relative_to_128"] = r["node_updates_per_second"] / ref if ref else float("nan")
    rows.sort(key=lambda r: (r["case"], r["sweep"], r["checkpoint"], r["nodes_per_program"]))
    out_csv = outdir / "block_size_sweep.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out_csv}\n")
    print(f"{'case':18s} {'sweep':8s} {'checkpoint':10s} {'B':>4s} {'warps':>5s} {'G-NUPS':>8s} {'vs B=128':>9s} {'CV':>7s}")
    for r in rows:
        print(
            f"{r['case']:18s} {r['sweep']:8s} {r['checkpoint']:10s} {r['nodes_per_program']:4d} "
            f"{r['num_warps']:5d} {r['node_updates_per_second'] / 1e9:8.3f} "
            f"{r['relative_to_128']:9.3f} {r['cv']:7.4f}"
        )


def check() -> int:
    """CPU-side check: the substitution applies and the patched source compiles."""
    spec = importlib.util.find_spec(ENGINE_MODULE)
    source = Path(spec.origin).read_text(encoding="utf-8")
    for block in DEFAULT_BLOCKS:
        for warps in {4, max(block // 32, 1)}:
            text = patched_source(source, block, warps)
            compile(text, spec.origin, "exec")
            assert text.count(f"BLOCK_SIZE = {block}") == 3
            assert text.count(f"num_warps={warps},") == 3
    print("substitution applies at every site and the patched source compiles")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", choices=("matched", "fixed", "both"), default="matched")
    parser.add_argument("--blocks", type=int, nargs="+", default=list(DEFAULT_BLOCKS))
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--batch-steps", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--outdir", default="results/block_size_sweep")
    parser.add_argument("--dry-run", action="store_true", help="harness dry run (no GPU needed)")
    parser.add_argument("--check", action="store_true", help="check the source substitution and exit")
    parser.add_argument("--summarize-only", action="store_true")
    # child mode
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--block-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--num-warps", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--output", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.check:
        sys.path.insert(0, str(ROOT))
        return check()
    if args.child:
        return child(args)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        for block in args.blocks:
            if block < 32 or block & (block - 1):
                parser.error("block sizes must be powers of two, at least 32")
        sweeps = ("matched", "fixed") if args.sweep == "both" else (args.sweep,)
        failures = []
        for case in args.cases:
            for sweep in sweeps:
                for block in args.blocks:
                    warps = block // 32 if sweep == "matched" else 4
                    output = "-" if args.dry_run else str(outdir / f"{case}-B{block}-{sweep}.json")
                    command = [
                        sys.executable, str(Path(__file__).resolve()), "--child",
                        "--case", case, "--block-size", str(block), "--num-warps", str(warps),
                        "--nodes", str(args.nodes), "--batch-steps", str(args.batch_steps),
                        "--repetitions", str(args.repetitions), "--output", output,
                    ] + (["--dry-run"] if args.dry_run else [])
                    print(f"=== {case}: B = {block}, {warps} warp(s) ({sweep}) ===", flush=True)
                    completed = subprocess.run(command, cwd=ROOT, check=False)
                    if completed.returncode != 0:
                        failures.append((case, sweep, block))
        if failures:
            print(f"\nFAILED: {failures}")
    if not args.dry_run:
        summarize(outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
