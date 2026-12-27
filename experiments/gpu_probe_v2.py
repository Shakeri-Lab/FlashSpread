"""Measure the kernel designs proposed for FlashSpread 2.0 on a GPU, before building them.

The script imports flashspread but changes nothing in it. Each design is a complete fixed-step
SEIR run. Its launches are captured in CUDA Graphs with grids fixed at capture, and nothing is
read back to the host before the final counts. One step takes three passes:

commit  Node-local. Update the event times of nodes infected lately; write one dose per source.
pass 1  Sum the doses of every susceptible node's sources and compare with its threshold.
pass 2  Solve for the infection times of the nodes whose threshold is reached in this step.
        Nodes infected one step earlier are solved again if a source's past has changed since.

Pass 2 is either "fused" (each program of pass 1 goes on with its own nodes) or a "list" (pass 1
appends the nodes to a list, and a separate launch with a fixed grid works through it). A "bitmap"
of the sources that have a dose lets pass 1 skip the others.

What is reported for each graph:

today      setup and run(until=80) of the present engine, timed as in gpu_review_check.py
designs    the same for each design, whose run() also includes counting; the number of nodes whose
           infection time differs from the first design's in any bit (must be 0); and the accuracy:
           every infection time solved once more, in fp64, from its sources' final event times
steps      each step frozen and replayed: microseconds in commit, pass 1, and pass 2, next to the
           share of nodes infected in it and of warps (32 nodes) that hold at least one of them
peak       the same for the step with the most infections
order      hub-heavy graphs: nodes worked on in order of degree, either through an index list or
           after permuting the CSR; the one-time cost of both, and the number of runs after which it
           has paid for itself. The random numbers belong to the original node ids.
ensemble   32 runs side by side on one graph; runs 0, 1, and 31 must equal the single runs

    python experiments/gpu_probe_v2.py --out probe.json    # one GPU, several minutes
    TRITON_INTERPRET=1 python experiments/gpu_probe_v2.py  # no GPU: tests the logic on tiny graphs
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import flashspread as fs  # noqa: E402
from flashspread.core.host_rng import (  # noqa: E402
    FIXED_STEP_DOMAIN,
    offset_seed,
    project_seed,
    signed_int64,
    splitmix64_word,
)

CPU = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if CPU else "cuda:0")
MODEL = dict(beta=0.25, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
REPLICAS = 32
BLOCK = 1024
# Smaller under the interpreter, whose tiny graphs would not get to every branch otherwise.
HUB = 16 if CPU else 64  # nodes with more in-neighbors than this get a launch of their own
WINDOW = 5 if CPU else 10  # steps per captured graph
MAX_PROGRAMS = 4 if CPU else 4096  # grid of the launch that works through the list


# ---- kernels ---------------------------------------------------------------------------------


@triton.jit
def _dose(lasted, beta):
    """Infectious time to dose, rounded to a multiple of 2**-18.

    fp32 sums of such multiples are exact up to 64, and no threshold exceeds 37. Whether a sum
    reaches a threshold therefore does not depend on the order of the edges, so every traversal,
    node order, and ensemble size gives the same bits.
    """
    return tl.math.fma(tl.maximum(lasted, 0.0), beta, 48.0) - 48.0


@triton.jit
def commit_kernel(infected_ptr, latent_ptr, infectious_ptr, old_ptr, window_ptr, dose_ptr, bits_ptr,
                  count_ptr, clock_ptr, offset, length, beta, ENTRIES,
                  BITMAP: tl.constexpr, BLOCK: tl.constexpr):
    """Update the event times and write each source's dose by the end of the step.

    A source whose dose before the step has changed is stored as ``-1 - dose``, so that pass 1 can
    tell which nodes of the previous step need a second look. The bitmap marks sources to read.
    """
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < ENTRIES
    start = tl.load(clock_ptr) + offset
    infected_at = tl.load(infected_ptr + index, mask=mask, other=float("inf"))
    old_begin = tl.load(old_ptr + 2 * index, mask=mask, other=float("inf"))
    old_end = tl.load(old_ptr + 2 * index + 1, mask=mask, other=float("inf"))
    # Only infection times of the last two steps can be new.
    recent = infected_at >= start - 2.0 * length
    known = mask & recent & (infected_at < float("inf"))
    begin = infected_at + tl.load(latent_ptr + index, mask=known, other=0.0)
    end = begin + tl.load(infectious_ptr + index, mask=known, other=0.0)
    begin = tl.where(recent, begin, old_begin)
    end = tl.where(recent, end, old_end)
    changed = mask & (begin != old_begin)
    tl.store(window_ptr + 2 * index, begin, mask=changed)
    tl.store(window_ptr + 2 * index + 1, end, mask=changed)

    late = changed & (tl.minimum(begin, old_begin) < start)
    dose = _dose(tl.minimum(end, start + length) - begin, beta)
    tl.store(dose_ptr + index, tl.where(late, -1.0 - dose, dose), mask=mask)
    if BITMAP:
        words: tl.constexpr = BLOCK // 32
        needed = (mask & (late | (dose > 0.0))).to(tl.int32)
        needed = tl.reshape(needed, [words, 32]) << tl.arange(0, 32)[None, :]
        word = tl.program_id(0) * words + tl.arange(0, words)
        tl.store(bits_ptr + word, tl.sum(needed, axis=1))
    if tl.program_id(0) == 0:
        tl.store(count_ptr, 0)


@triton.jit
def _fetch(position, left, replica, col_ptr, bits_ptr, window_ptr,
           BITMAP: tl.constexpr, REPLICAS: tl.constexpr, EDGES: tl.constexpr):
    """When the next sources of each node begin and stop being infectious."""
    lane = tl.arange(0, EDGES)
    here = lane[None, :] < left[:, None]
    source = tl.load(col_ptr + position[:, None] + lane[None, :], mask=here, other=0)
    if REPLICAS > 1:
        source = source * REPLICAS + replica[:, None]
    if BITMAP:
        word = tl.load(bits_ptr + (source >> 5), mask=here, other=0)
        here = here & (((word >> (source & 31)) & 1) != 0)
    begin = tl.load(window_ptr + 2 * source, mask=here, other=float("inf"))
    end = tl.load(window_ptr + 2 * source + 1, mask=here, other=float("inf"))
    return begin, end


@triton.jit
def _solve(row, degree, replica, active, threshold, low, high, col_ptr, bits_ptr, window_ptr, beta,
           tolerance, BITMAP: tl.constexpr, REPLICAS: tl.constexpr, EDGES: tl.constexpr):
    """When the dose received reaches the threshold: Newton's method, or bisection when it leaves
    the bracket. The first ``EDGES`` sources of a node stay in registers between rounds."""
    left = tl.where(active, degree, 0)
    most = tl.max(left, axis=0)
    begin, end = _fetch(row, left, replica, col_ptr, bits_ptr, window_ptr, BITMAP, REPLICAS, EDGES)
    moment = high
    rounds = 0
    busy = tl.max(active.to(tl.int32), axis=0)
    while (busy > 0) & (rounds < 24):
        lasted = tl.minimum(end, moment[:, None]) - begin
        acting = (lasted > 0.0) & (end >= moment[:, None])
        received = tl.sum(_dose(lasted, beta), axis=1)
        sources = tl.sum(acting.to(tl.float32), axis=1)
        position = row + EDGES
        rest = left - EDGES
        more = most - EDGES
        while more > 0:
            next_begin, next_end = _fetch(position, rest, replica, col_ptr, bits_ptr, window_ptr,
                                          BITMAP, REPLICAS, EDGES)
            lasted = tl.minimum(next_end, moment[:, None]) - next_begin
            acting = (lasted > 0.0) & (next_end >= moment[:, None])
            received += tl.sum(_dose(lasted, beta), axis=1)
            sources += tl.sum(acting.to(tl.float32), axis=1)
            position += EDGES
            rest -= EDGES
            more -= EDGES

        gap = threshold - received
        low = tl.where(active & (gap > 0.0), moment, low)
        high = tl.where(active & (gap <= 0.0), moment, high)
        guess = moment + gap / (beta * sources)
        settled = (sources > 0.0) & (tl.abs(guess - moment) <= tolerance)
        # Both ends of the bracket have been tried: going back to one would cycle for ever.
        inside = (sources > 0.0) & (guess > low + tolerance) & (guess < high - tolerance)
        guess = tl.where(settled | inside, guess, 0.5 * (low + high))
        moment = tl.where(active, guess, moment)
        active = active & ~settled & (high - low > tolerance)
        busy = tl.max(active.to(tl.int32), axis=0)
        rounds += 1
    return moment


@triton.jit
def screen_kernel(row_ptr, col_ptr, dose_ptr, bits_ptr, window_ptr, threshold_ptr, infected_ptr,
                  found_ptr, order_ptr, list_ptr, count_ptr, clock_ptr, offset, length, beta,
                  tolerance, first_slot, slots, LISTED: tl.constexpr, BITMAP: tl.constexpr,
                  THEN: tl.constexpr, NODES: tl.constexpr, EDGES: tl.constexpr):
    """Pass 1, and what follows it: "nothing", "solve" (pass 2 fused), or "append" to the list."""
    slot = tl.program_id(0) * NODES + tl.arange(0, NODES)
    mask = slot < slots
    node = first_slot + slot
    if LISTED:
        node = tl.load(order_ptr + node, mask=mask, other=0)
    start = tl.load(clock_ptr) + offset
    back = tl.maximum(start - length, 0.0)
    infected_at = tl.load(infected_ptr + node, mask=mask, other=0.0)
    wanted = mask & (infected_at > back)
    row = tl.load(row_ptr + node, mask=wanted, other=0)
    degree = tl.load(row_ptr + node + 1, mask=wanted, other=0) - row

    lane = tl.arange(0, EDGES)
    received = tl.zeros([NODES], dtype=tl.float32)
    late = tl.zeros([NODES], dtype=tl.int32)
    position = row
    left = degree
    most = tl.max(left, axis=0)
    while most > 0:
        here = lane[None, :] < left[:, None]
        source = tl.load(col_ptr + position[:, None] + lane[None, :], mask=here, other=0)
        if BITMAP:
            word = tl.load(bits_ptr + (source >> 5), mask=here, other=0)
            here = here & (((word >> (source & 31)) & 1) != 0)
        dose = tl.load(dose_ptr + source, mask=here, other=0.0)
        moved = dose < 0.0
        received += tl.sum(tl.where(moved, -1.0 - dose, dose), axis=1)
        late += tl.sum(moved.to(tl.int32), axis=1)
        position += EDGES
        left -= EDGES
        most -= EDGES

    threshold = tl.load(threshold_ptr + node, mask=wanted, other=float("inf"))
    reached = received >= threshold
    earlier = infected_at <= start
    solve = wanted & reached & ((late > 0) | ~earlier)
    # Infected in the previous step, but a source has turned out to start later.
    tl.store(found_ptr + node, float("inf"), mask=wanted & earlier & (late > 0) & ~reached)
    if THEN == "nothing":
        tl.store(found_ptr + node, received, mask=solve)
    if THEN == "solve":
        if tl.max(solve.to(tl.int32), axis=0) > 0:
            low = tl.zeros([NODES], dtype=tl.float32) + back
            high = tl.zeros([NODES], dtype=tl.float32) + (start + length)
            moment = _solve(row, degree, node, solve, threshold, low, high, col_ptr, bits_ptr,
                            window_ptr, beta, tolerance, BITMAP, 1, EDGES)
            tl.store(found_ptr + node, moment, mask=solve)
    if THEN == "append":
        flag = solve.to(tl.int32)
        number = tl.sum(flag, axis=0)
        if number > 0:
            spot = tl.atomic_add(count_ptr, number) + tl.cumsum(flag, axis=0) - flag
            tl.store(list_ptr + spot, node, mask=solve)


@triton.jit
def screen_many_kernel(row_ptr, col_ptr, dose_ptr, bits_ptr, threshold_ptr, infected_ptr, found_ptr,
                       list_ptr, count_ptr, clock_ptr, offset, length, N,
                       BITMAP: tl.constexpr, REPLICAS: tl.constexpr, NODES: tl.constexpr):
    """Pass 1 for ``REPLICAS`` runs on one graph, with arrays laid out as [node, run]."""
    node = tl.program_id(0) * NODES + tl.arange(0, NODES)
    replica = tl.arange(0, REPLICAS)
    mask = node < N
    entry = node[:, None] * REPLICAS + replica[None, :]
    start = tl.load(clock_ptr) + offset
    back = tl.maximum(start - length, 0.0)
    infected_at = tl.load(infected_ptr + entry, mask=mask[:, None], other=0.0)
    wanted = mask[:, None] & (infected_at > back)
    needed = tl.max(wanted.to(tl.int32), axis=1) > 0
    position = tl.load(row_ptr + node, mask=needed, other=0)
    left = tl.load(row_ptr + node + 1, mask=needed, other=0) - position
    received = tl.zeros([NODES, REPLICAS], dtype=tl.float32)
    late = tl.zeros([NODES, REPLICAS], dtype=tl.int32)
    most = tl.max(left, axis=0)
    while most > 0:
        here = left > 0
        source = tl.load(col_ptr + position, mask=here, other=0)
        read = here[:, None] & wanted
        if BITMAP:  # 32 runs: one word per source
            word = tl.load(bits_ptr + source, mask=here, other=0)
            read = read & (((word[:, None] >> replica[None, :]) & 1) != 0)
        dose = tl.load(dose_ptr + source[:, None] * REPLICAS + replica[None, :], mask=read, other=0.0)
        moved = dose < 0.0
        received += tl.where(moved, -1.0 - dose, dose)
        late += moved.to(tl.int32)
        position += 1
        left -= 1
        most -= 1

    reached = received >= tl.load(threshold_ptr + entry, mask=wanted, other=float("inf"))
    earlier = infected_at <= start
    solve = wanted & reached & ((late > 0) | ~earlier)
    tl.store(found_ptr + entry, float("inf"), mask=wanted & earlier & (late > 0) & ~reached)
    flag = tl.reshape(solve.to(tl.int32), [NODES * REPLICAS])
    number = tl.sum(flag, axis=0)
    if number > 0:
        spot = tl.atomic_add(count_ptr, number) + tl.cumsum(flag, axis=0) - flag
        tl.store(list_ptr + spot, tl.reshape(entry, [NODES * REPLICAS]), mask=flag > 0)


@triton.jit
def solve_kernel(row_ptr, col_ptr, bits_ptr, window_ptr, threshold_ptr, found_ptr, list_ptr,
                 count_ptr, clock_ptr, offset, length, beta, tolerance,
                 BITMAP: tl.constexpr, REPLICAS: tl.constexpr, NODES: tl.constexpr,
                 EDGES: tl.constexpr):
    """Pass 2 as a launch of its own. The grid is fixed: a program takes every n-th block of the
    list, where n is the number of programs, and stops at the end of the list."""
    count = tl.load(count_ptr)
    start = tl.load(clock_ptr) + offset
    low = tl.zeros([NODES], dtype=tl.float32) + tl.maximum(start - length, 0.0)
    high = tl.zeros([NODES], dtype=tl.float32) + (start + length)
    block = tl.program_id(0)
    while block * NODES < count:
        place = block * NODES + tl.arange(0, NODES)
        active = place < count
        entry = tl.load(list_ptr + place, mask=active, other=0)
        node = entry // REPLICAS
        row = tl.load(row_ptr + node, mask=active, other=0)
        degree = tl.load(row_ptr + node + 1, mask=active, other=0) - row
        threshold = tl.load(threshold_ptr + entry, mask=active, other=float("inf"))
        moment = _solve(row, degree, entry - node * REPLICAS, active, threshold, low, high, col_ptr,
                        bits_ptr, window_ptr, beta, tolerance, BITMAP, REPLICAS, EDGES)
        tl.store(found_ptr + entry, moment, mask=active)
        block += tl.num_programs(0)


@triton.jit
def _uniform(word):
    word = word ^ (word >> 30)
    word = word * 0xBF58476D1CE4E5B9
    word = word ^ (word >> 27)
    word = word * 0x94D049BB133111EB
    word = word ^ (word >> 31)
    return ((word >> 12).to(tl.float64) + 0.5) * 2.0**-52


@triton.jit
def _poly4(x, c):
    y = ((tl.load(c) * x + tl.load(c + 1)) * x + tl.load(c + 2)) * x + tl.load(c + 3)
    return y * x + tl.load(c + 4)


@triton.jit
def _poly8(x, c):
    y = ((tl.load(c) * x + tl.load(c + 1)) * x + tl.load(c + 2)) * x + tl.load(c + 3)
    y = ((y * x + tl.load(c + 4)) * x + tl.load(c + 5)) * x + tl.load(c + 6)
    return (y * x + tl.load(c + 7)) * x + tl.load(c + 8)


@triton.jit
def _ndtri(p, c):
    """Inverse normal distribution in fp64: the Cephes formulas behind torch.special.ndtri."""
    flip = p > tl.load(c)
    y = tl.where(flip, 1.0 - p, p)
    m = y - 0.5
    m2 = m * m
    middle = (m + m * (m2 * _poly4(m2, c + 3) / _poly8(m2, c + 8))) * tl.load(c + 1)
    x = tl.sqrt(-2.0 * tl.log(y))
    z = 1.0 / x
    near = z * _poly8(z, c + 17) / _poly8(z, c + 26)
    far = z * _poly8(z, c + 35) / _poly8(z, c + 44)
    tail = (x - tl.log(x) / x) - tl.where(x < 8.0, near, far)
    return tl.where(y > tl.load(c + 2), middle, tl.where(flip, tail, -tail))


@triton.jit
def draw_kernel(threshold_ptr, latent_ptr, infectious_ptr, infected_ptr, window_ptr, id_ptr, key_ptr,
                law_ptr, table_ptr, ENTRIES, RENAMED: tl.constexpr, REPLICAS: tl.constexpr,
                BLOCK: tl.constexpr):
    """Back to time zero, with every random number of every node.

    The numbers depend on the run's key and the node's original id only, not on its position.
    """
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < ENTRIES
    node = index // REPLICAS
    key = tl.load(key_ptr + (index - node * REPLICAS), mask=mask, other=0)
    if RENAMED:
        node = tl.load(id_ptr + node, mask=mask, other=0)
    word = node.to(tl.uint64) * 0xD1B54A32D192ED03 + key.to(tl.uint64) + 0x9E3779B97F4A7C15
    tl.store(threshold_ptr + index, (-tl.log(_uniform(word))).to(tl.float32), mask=mask)
    word = word + 0x9E3779B97F4A7C15
    normal = _ndtri(_uniform(word), table_ptr)
    latent = tl.exp(tl.load(law_ptr) - tl.load(law_ptr + 1) * normal)
    tl.store(latent_ptr + index, latent.to(tl.float32), mask=mask)
    word = word + 0x9E3779B97F4A7C15
    normal = _ndtri(_uniform(word), table_ptr)
    infectious = tl.exp(tl.load(law_ptr + 2) - tl.load(law_ptr + 3) * normal)
    tl.store(infectious_ptr + index, infectious.to(tl.float32), mask=mask)
    tl.store(infected_ptr + index, float("inf"), mask=mask)
    tl.store(window_ptr + 2 * index, float("inf"), mask=mask)
    tl.store(window_ptr + 2 * index + 1, float("inf"), mask=mask)


# The coefficients of _ndtri. In a table, because literals in a kernel can be rounded to fp32.
E2 = 0.13533528323661269189
CEPHES = [
    1 - E2, 2.50662827463100050242, E2,
    -5.99633501014107895267e1, 9.80010754185999661536e1, -5.66762857469070293439e1,
    1.39312609387279679503e1, -1.23916583867381258016e0,
    1.0, 1.95448858338141759834e0, 4.67627912898881538453e0, 8.63602421390890590575e1,
    -2.25462687854119370527e2, 2.00260212380060660359e2, -8.20372256168333339912e1,
    1.59056225126211695515e1, -1.18331621121330003142e0,
    4.05544892305962419923e0, 3.15251094599893866154e1, 5.71628192246421288162e1,
    4.40805073893200834700e1, 1.46849561928858024014e1, 2.18663306850790267539e0,
    -1.40256079171354495875e-1, -3.50424626827848203418e-2, -8.57456785154685413611e-4,
    1.0, 1.57799883256466749731e1, 4.53907635128879210584e1, 4.13172038254672030440e1,
    1.50425385692907503408e1, 2.50464946208309415979e0, -1.42182922854787788574e-1,
    -3.80806407691578277194e-2, -9.33259480895457427372e-4,
    3.23774891776946035970e0, 6.91522889068984211695e0, 3.93881025292474443415e0,
    1.33303460815807542389e0, 2.01485389549179081538e-1, 1.23716634817820021358e-2,
    3.01581553508235416007e-4, 2.65806974686737550832e-6, 6.23974539184983293730e-9,
    1.0, 6.02427039364742014255e0, 3.67983563856160859403e0, 1.37702099489081330271e0,
    2.16236993594496635890e-1, 1.34204006088543189037e-2, 3.28014464682127739104e-4,
    2.89247864745380683936e-6, 6.79019408009981274425e-9,
]


# ---- timing ----------------------------------------------------------------------------------


def launch(kernel, programs, *args, **constants):
    # Triton 3.10 turns fused multiply-add off by default, so say what is wanted.
    kernel[(programs,)](*args, enable_fp_fusion=True, **constants)


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def milliseconds(work, repeats, before=lambda: None):
    """Median wall time of ``work``, from an idle device to an idle device."""
    seconds = []
    for _ in range(repeats):
        before()
        sync()
        began = time.perf_counter()
        work()
        sync()
        seconds.append(time.perf_counter() - began)
    return 1e3 * statistics.median(seconds)


class Replay:
    """Launches captured in a CUDA Graph. Without a GPU, the same launches from Python."""

    def __init__(self, work):
        self._replay = work
        if DEVICE.type == "cuda":
            work()  # compiles the kernels, which a capture must not do
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                work()
            self._graph, self._replay = graph, graph.replay

    def __call__(self):
        self._replay()


# ---- one design ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Design:
    """How to run a step. ``nodes`` per program read ``edges`` sources each at a time in pass 1."""

    nodes: int
    edges: int
    fused: bool
    bitmap: bool = False
    order: str = "natural order"  # or "index list" or "permuted": both by degree, hubs apart
    length: float = 2.0

    @property
    def name(self) -> str:
        parts = [self.order, f"{self.nodes} nodes x {self.edges} edges", "fused" if self.fused else "list"]
        if self.bitmap:
            parts.append("bitmap")
        if self.length != 2.0:
            parts.append(f"{self.length:g}-day steps")
        return ", ".join(parts)


@dataclass
class Problem:
    """A graph with the random keys and the initially exposed nodes of one or more runs."""

    row: torch.Tensor
    col: torch.Tensor
    beta: float
    law: torch.Tensor
    keys: torch.Tensor
    exposed: list[torch.Tensor]
    days: int


@dataclass
class ByDegree:
    """Nodes by falling in-degree, ties in their original order, and the CSR in that order."""

    order: torch.Tensor  # new position -> original id
    place: torch.Tensor  # original id -> new position
    row: torch.Tensor
    col: torch.Tensor
    hubs: int


class Run:
    """One design on one problem, with its arrays and launches."""

    def __init__(self, problem: Problem, design: Design, sorted_graph: ByDegree | None = None):
        self.problem, self.design, self.sorted = problem, design, sorted_graph
        self.permuted = design.order == "permuted"
        graph = sorted_graph if self.permuted else problem
        self.row, self.col = graph.row, graph.col
        self.n, self.runs = self.row.numel() - 1, len(problem.exposed)
        self.entries = self.n * self.runs
        self.steps = round(problem.days / design.length)
        # In time. The second term is what one unit of a rounded dose is worth.
        self.tolerance = max(design.length * 2.0**-13, 2.0**-18 / problem.beta)

        def floats(*shape):
            return torch.empty(shape, dtype=torch.float32, device=DEVICE)

        def integers(size):
            return torch.zeros(size, dtype=torch.int32, device=DEVICE)

        self.threshold, self.latent, self.infectious, self.infected, self.dose = (
            floats(self.entries) for _ in range(5)
        )
        self.window = floats(self.entries, 2)
        self.bits = integers(triton.cdiv(self.entries, BLOCK) * (BLOCK // 32))
        self.list, self.count, self.clock = integers(self.entries), integers(1), floats(1)
        self.table = torch.tensor(CEPHES, dtype=torch.float64, device=DEVICE)
        by_degree = design.order != "natural order"
        self.ids = sorted_graph.order.to(torch.int32) if by_degree else self.list
        exposed = [sorted_graph.place[nodes] if self.permuted else nodes for nodes in problem.exposed]
        self.exposed = torch.cat([nodes.long() * self.runs + run for run, nodes in enumerate(exposed)])
        # (first slot, slots, nodes per program, edges at a time)
        self.bins = [(0, self.n, design.nodes, design.edges)]
        if by_degree:
            hubs = sorted_graph.hubs
            self.bins = [(0, hubs, 1, 512), (hubs, self.n - hubs, design.nodes, design.edges)]

    # Launches. ``old`` and ``found`` differ from the live arrays only when a step is frozen.
    def commit(self, offset=0.0, old=None):
        launch(commit_kernel, triton.cdiv(self.entries, BLOCK), self.infected, self.latent,
               self.infectious, self.window if old is None else old, self.window, self.dose, self.bits,
               self.count, self.clock, offset, self.design.length, self.problem.beta, self.entries,
               BITMAP=self.design.bitmap, BLOCK=BLOCK)

    def screen(self, offset=0.0, found=None, solve=True):
        found = self.infected if found is None else found
        design = self.design
        if self.runs > 1:
            launch(screen_many_kernel, triton.cdiv(self.n, design.nodes), self.row, self.col, self.dose,
                   self.bits, self.threshold, self.infected, found, self.list, self.count, self.clock,
                   offset, design.length, self.n, BITMAP=design.bitmap, REPLICAS=self.runs,
                   NODES=design.nodes)
            return
        for first, slots, nodes, edges in self.bins:
            if slots:
                then = "solve" if solve else "nothing"
                if not design.fused and nodes > 1:  # a hub in the list would keep its block waiting
                    then = "append"
                launch(screen_kernel, triton.cdiv(slots, nodes), self.row, self.col, self.dose,
                       self.bits, self.window, self.threshold, self.infected, found, self.ids, self.list,
                       self.count, self.clock, offset, design.length, self.problem.beta, self.tolerance,
                       first, slots, LISTED=design.order == "index list", BITMAP=design.bitmap,
                       THEN=then, NODES=nodes, EDGES=edges)

    def solve(self, offset=0.0, found=None):
        if not self.design.fused:
            launch(solve_kernel, min(triton.cdiv(self.entries, 128), MAX_PROGRAMS), self.row, self.col,
                   self.bits, self.window, self.threshold, self.infected if found is None else found,
                   self.list, self.count, self.clock, offset, self.design.length, self.problem.beta,
                   self.tolerance, BITMAP=self.design.bitmap, REPLICAS=self.runs, NODES=128, EDGES=8)

    def step(self, offset=0.0):
        self.commit(offset)
        self.screen(offset)
        self.solve(offset)

    # The run.
    def restart(self):
        """Setup: draw everything and expose the initial nodes."""
        launch(draw_kernel, triton.cdiv(self.entries, BLOCK), self.threshold, self.latent,
               self.infectious, self.infected, self.window, self.ids, self.problem.keys, self.problem.law,
               self.table, self.entries, RENAMED=self.permuted, REPLICAS=self.runs, BLOCK=BLOCK)
        self.infected.index_fill_(0, self.exposed, 0.0)
        self.clock.zero_()

    def capture(self):
        length = self.design.length

        def window():
            for step in range(WINDOW):
                self.step(step * length)
            self.clock.add_(WINDOW * length)

        self.restart()
        self._window = Replay(window)

    def counts(self) -> torch.Tensor:
        """Nodes in S, E, I, and R on every day of every run, as ``[run, day, 4]`` on the host."""
        grid = torch.arange(self.problem.days + 1.0, device=DEVICE)
        bins = grid.numel() + 1
        reached = []
        for events in (self.infected, self.window[:, 0], self.window[:, 1]):
            first = torch.bucketize(events.contiguous(), grid, out_int32=True)
            if self.runs > 1:
                shift = bins * torch.arange(self.runs, dtype=torch.int32, device=DEVICE)
                first = (first.view(self.n, self.runs) + shift).view(-1)
            count = torch.bincount(first, minlength=bins * self.runs)
            reached.append(count.view(self.runs, bins).cumsum(1)[:, :-1])
        infected, infectious, recovered = reached
        return torch.stack((self.n - infected, infected - infectious, infectious - recovered, recovered),
                           dim=2).cpu()

    def run(self) -> torch.Tensor:
        for _ in range(self.steps // WINDOW):
            self._window()
        self.commit()
        return self.counts()

    def infected_at(self) -> torch.Tensor:
        """Infection times by original node id."""
        if not self.permuted:
            return self.infected.clone()
        return torch.empty_like(self.infected).index_copy_(0, self.sorted.order, self.infected)

    # Single steps.
    def frozen_steps(self, repeats: int, copies: int) -> dict:
        """Time the passes of each step in the state in which the run arrives there."""
        length = self.design.length
        days = [step * length for step in range(self.steps)]
        kept = [day for day in days if day < 40 or day == days[-1]]  # little happens in between
        states, new, warps = [], [], []
        self.restart()
        for day in days:
            before = self.infected.clone()
            if day in kept:
                states.append((before, self.window.clone()))
            self.step()
            self.clock.add_(length)
            if day in kept:
                fresh = torch.isinf(before) & torch.isfinite(self.infected)
                if self.design.order == "index list":
                    fresh = fresh[self.sorted.order]
                new.append(100 * float(fresh.double().mean()))
                warps.append(100 * float(fresh[: self.entries // 32 * 32].view(-1, 32).any(1).double().mean()))

        old, found = torch.empty_like(self.window), torch.empty_like(self.infected)

        def replay(passes):
            def work():
                for _ in range(copies):
                    self.commit(old=old)
                    if passes > 1:
                        self.screen(found=found, solve=passes > 2)
                    if passes > 2:
                        self.solve(found=found)
            return Replay(work)

        old.fill_(float("inf"))
        replays = [replay(passes) for passes in (1, 2, 3)]
        columns = {"commit_us": [], "pass1_us": [], "pass2_us": []}
        for day, (infected, window) in zip(kept, states):
            self.infected.copy_(infected)
            old.copy_(window)
            self.window.copy_(window)
            self.clock.fill_(day)
            total = [1e3 * milliseconds(work, repeats) / copies for work in replays]
            for column, value in zip(columns.values(), (total[0], total[1] - total[0], total[2] - total[1])):
                column.append(round(value, 2))
        return {"day": kept, "new_percent": [round(value, 3) for value in new],
                "warps_with_new_percent": [round(value, 1) for value in warps], **columns}


# ---- graphs and today's engine ---------------------------------------------------------------


def random_regular(n: int):
    """The degree-8 graph of gpu_review_check.py: four random permutations and their inverses."""
    rng = np.random.default_rng(1)
    columns = []
    for _ in range(4):
        forward = torch.from_numpy(rng.permutation(n).astype(np.int32)).to(DEVICE)
        inverse = torch.empty_like(forward)
        inverse[forward.long()] = torch.arange(n, dtype=torch.int32, device=DEVICE)
        columns += [forward, inverse]
    row = torch.arange(0, 8 * n + 1, 8, dtype=torch.int32, device=DEVICE)
    return fs.from_csr(row, torch.stack(columns, dim=1).reshape(-1).contiguous())


@lru_cache(maxsize=1)
def hub_heavy(n: int):
    """Barabasi-Albert, 4 edges per new node. Up to 1M nodes, the graph of gpu_review_check.py.

    NetworkX is too slow beyond that. There, edge ``e`` of node ``e // 4`` copies an end of a random
    earlier edge (Batagelj and Brandes), which can be looked up for all edges at once.
    """
    if n <= 1_000_000:
        return fs.barabasi_albert(n, 4, seed=1, device=DEVICE).csr
    edge = torch.arange(4 * n, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    pick = (torch.rand(4 * n, dtype=torch.float64, device=DEVICE, generator=generator) * (2 * edge + 1)).long()
    end = pick.clone()  # even numbers are the new nodes of edge end // 2, odd ones point further back
    while bool((end & 1).any()):
        end = torch.where((end & 1) == 1, pick[end >> 1], end)
    new, other = edge // 4, (end >> 1) // 4
    keep = new != other
    pairs = torch.unique(torch.cat((new[keep] * n + other[keep], other[keep] * n + new[keep])))
    row = torch.zeros(n + 1, dtype=torch.int32, device=DEVICE)
    row[1:] = torch.bincount(pairs // n, minlength=n).cumsum(0)
    return fs.from_csr(row, (pairs % n).to(torch.int32))


def sort_by_degree(row):
    degree = row[1:] - row[:-1]
    return torch.argsort(degree, descending=True, stable=True), int((degree > HUB).sum())


def permute(row, col, order, hubs) -> ByDegree:
    """Renumber the nodes. Every row keeps the order of its sources."""
    n, edges = order.numel(), col.numel()
    place = torch.empty(n, dtype=torch.int32, device=DEVICE)
    place[order] = torch.arange(n, dtype=torch.int32, device=DEVICE)
    degree = (row[1:] - row[:-1])[order]
    first = torch.zeros(n + 1, dtype=torch.int32, device=DEVICE)
    first[1:] = torch.cumsum(degree, 0)
    edge = torch.repeat_interleave(row[order] - first[:-1], degree, output_size=edges)
    edge += torch.arange(edges, dtype=torch.int32, device=DEVICE)
    return ByDegree(order, place, first, place.index_select(0, col.index_select(0, edge)), hubs)


def shuffled_hub_heavy(n: int):
    """The same graph with its nodes renamed at random. The generator gives the hubs the lowest ids,
    which is almost an order by degree already; the ids of a real network carry no such order."""
    graph = hub_heavy(n)
    order = torch.from_numpy(np.random.default_rng(2).permutation(n)).to(DEVICE)
    shuffled = permute(graph.row_ptr, graph.col_ind, order, 0)
    return fs.from_csr(shuffled.row, shuffled.col)


def accuracy(graph, threshold, infected_at, latent, infectious, beta, days) -> dict:
    """Solve every infection time again from its sources' final event times, in fp64 PyTorch.

    ``seconds`` is how far the times would move. A run in which nothing moves is the exact solution
    for its random numbers.
    """
    begin = infected_at.double() + latent
    end = begin + infectious
    when = infected_at.double().clamp(max=float(days))
    received, acting = torch.zeros_like(when), torch.zeros_like(when)
    row = graph.row_ptr.long()
    first = 0
    while first < graph.num_nodes:  # at most 2**25 edges at a time
        last = int(torch.searchsorted(row, row[first] + 2**25, right=True)) - 1
        last = min(max(last, first + 1), graph.num_nodes)
        target = torch.repeat_interleave(torch.arange(first, last, device=DEVICE),
                                         row[first + 1 : last + 1] - row[first:last])
        source = graph.col_ind[int(row[first]) : int(row[last])].long()
        lasted = torch.minimum(end[source], when[target]) - begin[source]
        received.index_add_(0, target, lasted.clamp(min=0.0))
        acting.index_add_(0, target, ((lasted > 0) & (end[source] >= when[target])).double())
        first = last
    gap = threshold.double() / beta - received
    solved = torch.isfinite(infected_at) & (infected_at > 0)
    seconds = 86400 * (gap[solved] / acting[solved].clamp(min=1.0)).abs()
    return {"mean_seconds": round(float(seconds.mean()), 3),
            "median_seconds": round(float(seconds.median()), 3),
            "percent_off_by_more_than_0.01_day": round(100 * float((seconds > 864).double().mean()), 4),
            "infections_missed": int((torch.isinf(infected_at) & (gap < -1e-3)).sum())}


def today(graph, days, repeats):
    """Setup and run of the present engine, and what it drew for the first run."""
    config = fs.EngineConfig(stepping="fixed", **({"backend": "reference"} if CPU else {}))
    sim = fs.Simulator(graph, fs.SEIRModel(**MODEL), device=DEVICE, seed=0, config=config)
    seconds = []
    for episode in range(repeats + 1):  # the first also warms up
        entered = time.perf_counter()
        sim.reset(episode=episode).seed_infection(graph.num_nodes // 100)
        sync()
        began = time.perf_counter()
        sim.run(until=float(days))
        sync()
        seconds.append((began - entered, time.perf_counter() - began))
    setup, run = (1e3 * statistics.median(values) for values in zip(*(seconds[1:] or seconds)))
    return sim, {"setup_ms": round(setup, 3), "run_ms": round(run, 3)}


def problem_of(sim, graph, days, episodes) -> Problem:
    """The keys and initial nodes with which the present engine starts the given episodes."""
    engine = sim.engine
    keys, exposed = [], []
    for episode in episodes:
        sim.reset(episode=episode)
        seed = offset_seed(project_seed(engine._stream_seed, FIXED_STEP_DOMAIN), 0)
        keys.append(signed_int64(splitmix64_word(seed)))
        sim.seed_infection(graph.num_nodes // 100)
        exposed.append(torch.nonzero(engine.infected_at == 0.0).squeeze(1))
    law = torch.tensor([*engine._latent_law, *engine._infectious_law], dtype=torch.float64, device=DEVICE)
    return Problem(graph.row_ptr, graph.col_ind, MODEL["beta"], law, torch.tensor(keys, device=DEVICE),
                   exposed, days)


# ---- the probe -------------------------------------------------------------------------------


@contextmanager
def errors_go_to(row: dict):
    """Record a failure and carry on, so that one design cannot hide the results of the others."""
    try:
        yield
    except Exception:  # noqa: BLE001
        row["error"] = traceback.format_exc()
        print(row["error"], flush=True)


def measure(run: Run, repeats: int, copies: int) -> dict:
    """Times of setup, run, and single steps. Leaves the end of a complete run in the arrays."""
    run.capture()
    row = {"setup_ms": round(milliseconds(run.restart, repeats), 3),
           "run_ms": round(milliseconds(run.run, repeats, before=run.restart), 3)}
    steps = row["steps"] = run.frozen_steps(repeats, copies)
    top = int(np.argmax(steps["new_percent"]))
    row["peak"] = {key: values[top] for key, values in steps.items()}
    run.restart()
    counts = run.run()
    row["peak_infectious"] = round(float(counts[:, :, 2].double().amax(1).mean()) / run.n, 4)
    return row


def probe(result: dict, graph, days: int, repeats: int, copies: int, ensemble: bool):
    """Fill ``result`` with everything measured on one graph."""
    n = graph.num_nodes
    result.update(edges=graph.num_edges, days=days)
    sim, result["today"] = today(graph, days, repeats)
    problem = problem_of(sim, graph, days, [0])
    engine = sim.engine  # now at the start of episode 0
    drawn = [values.clone() for values in (engine._threshold, engine._latent, engine._infectious)]
    engine.simulate_until(float(days))
    present = engine.infected_at.clone()
    result["today"]["accuracy"] = accuracy(graph, drawn[0], present, *drawn[1:], MODEL["beta"], days)

    sorted_graph = None
    if result["graph"].startswith("hub-heavy"):
        designs = [Design(8, 32, True), Design(8, 32, True, True), Design(128, 8, False, True)]
        designs += [Design(128, 8, False, bitmap, "index list") for bitmap in (False, True)]
        designs += [Design(128, 8, fused, bitmap, "permuted")
                    for fused, bitmap in ((False, False), (False, True), (True, True))]
        began = time.perf_counter()
        sorted_graph = permute(graph.row_ptr, graph.col_ind, *sort_by_degree(graph.row_ptr))
        sync()
        order = result["order"] = {"hubs": sorted_graph.hubs,
                                   "first_call_ms": round(1e3 * (time.perf_counter() - began), 3)}
        order["sort_ms"] = round(milliseconds(lambda: sort_by_degree(graph.row_ptr), repeats), 3)
        order["permute_ms"] = round(milliseconds(lambda: permute(
            graph.row_ptr, graph.col_ind, sorted_graph.order, sorted_graph.hubs), repeats), 3)
    else:
        designs = [Design(128, 1, True), Design(128, 8, True), Design(128, 8, True, True)]
        designs += [Design(128, 8, False), Design(128, 8, False, True)]
        designs += [Design(128, 8, False, True, length=1.0)]

    rows, reference = {}, None
    result["designs"] = rows
    for design in designs:
        row = rows[design.name] = {}
        with errors_go_to(row):
            run = Run(problem, design, sorted_graph)
            row.update(measure(run, repeats, copies))
            infected_at = run.infected_at()
            if reference is None:
                reference = infected_at
                result["draws_that_differ_from_today"] = [
                    int((mine != theirs).sum())
                    for mine, theirs in zip((run.threshold, run.latent, run.infectious), drawn)]
            if design.length == designs[0].length:
                row["nodes_that_differ"] = int((infected_at != reference).sum())
            if run.permuted:
                order["results_by_original_id_ms"] = round(milliseconds(run.infected_at, repeats), 3)
            else:
                row["accuracy"] = accuracy(graph, run.threshold, infected_at, run.latent,
                                           run.infectious, MODEL["beta"], days)
                both = torch.isfinite(infected_at) & torch.isfinite(present)
                row["mean_days_from_today"] = round(float((infected_at - present)[both].abs().mean()), 4)
        run = None

    if sorted_graph is not None:
        best = {}
        for kind in ("natural order", "index list", "permuted"):
            times = [row["run_ms"] for name, row in rows.items() if name.startswith(kind) and "run_ms" in row]
            best[kind] = min(times, default=float("nan"))
        order["best_run_ms"], order["runs_to_break_even"] = best, {}
        for kind, once in (("index list", order["sort_ms"]), ("permuted", order["sort_ms"] + order["permute_ms"])):
            saved = best["natural order"] - best[kind]
            order["runs_to_break_even"][kind] = round(once / saved, 1) if saved > 0 else None

    if ensemble:
        single = {}
        for replica in (0, 1, REPLICAS - 1):
            run = Run(problem_of(sim, graph, days, [replica]), Design(128, 8, True))
            run.capture()
            run.restart()
            run.run()
            single[replica] = run.infected_at()
        many = problem_of(sim, graph, days, range(REPLICAS))
        result["ensemble"] = {}
        for design in (Design(32, 1, False), Design(32, 1, False, True), Design(8, 1, False, True)):
            row = result["ensemble"][design.name] = {}
            with errors_go_to(row):
                run = Run(many, design)
                row.update(measure(run, max(1, repeats // 2), max(1, copies // 2)))
                row["run_ms_per_replica"] = round(row["run_ms"] / REPLICAS, 4)
                row["setup_ms_per_replica"] = round(row["setup_ms"] / REPLICAS, 4)
                times = run.infected_at().view(n, REPLICAS)
                row["nodes_that_differ"] = {
                    replica: int((times[:, replica] != alone).sum()) for replica, alone in single.items()}
            run = None


def summary(result: dict) -> str:
    today = result["today"]
    lines = [f"  today: setup {today['setup_ms']} ms, run {today['run_ms']} ms. "
             f"Draws that differ from today's: {result.get('draws_that_differ_from_today')}"]
    for group in ("designs", "ensemble"):
        for name, row in result.get(group, {}).items():
            if "error" in row:
                lines.append(f"  {name}: failed")
                continue
            peak = row["peak"]
            runs = f"{REPLICAS} runs, " if group == "ensemble" else ""
            lines.append(
                f"  {runs + name:62s} setup {row['setup_ms']:8.3f} ms, run {row['run_ms']:8.3f} ms; "
                f"day {peak['day']:g}, {peak['new_percent']:.0f}% new in {peak['warps_with_new_percent']:.0f}% "
                f"of warps: {peak['commit_us']} + {peak['pass1_us']} + {peak['pass2_us']} us; "
                f"nodes that differ: {row.get('nodes_that_differ', 'other step')}")
    if "order" in result:
        lines.append(f"  sorting by degree: {json.dumps(result['order'])}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="probe.json")
    parser.add_argument("--max-nodes", type=int, default=10_000_000, help="leave out larger graphs")
    args = parser.parse_args()
    if not CPU and not torch.cuda.is_available():
        parser.error("no usable GPU; TRITON_INTERPRET=1 tests the logic without one")

    if CPU:
        jobs = [("random regular", random_regular, 192, 10, 1, 1, True), ("hub-heavy, shuffled", shuffled_hub_heavy, 256, 10, 1, 1, False)]
    else:
        jobs = [("random regular", random_regular, n, 80, 5, 10, n <= 1_000_000)
                for n in (10_000, 100_000, 1_000_000, 10_000_000)]
        jobs += [(kind, build, n, 80, 5, 10, False) for kind, build, n in (
            ("hub-heavy", hub_heavy, 100_000), ("hub-heavy", hub_heavy, 1_000_000),
            ("hub-heavy, shuffled", shuffled_hub_heavy, 1_000_000), ("hub-heavy", hub_heavy, 10_000_000))]
    try:
        commit = subprocess.run(("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"),
                                capture_output=True, text=True).stdout.strip()
    except OSError:  # no git on this node
        commit = None
    report = {"device": torch.cuda.get_device_name() if DEVICE.type == "cuda" else "Triton interpreter",
              "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
              "commit": commit, "graphs": []}
    for kind, build, n, days, repeats, copies, ensemble in jobs:
        if n > args.max_nodes:
            continue
        print(f"\n{kind}, {n:,} nodes ...", flush=True)
        began = time.perf_counter()
        result = {"graph": kind, "nodes": n}
        report["graphs"].append(result)
        with errors_go_to(result):
            probe(result, build(n), days, repeats, copies, ensemble)
            print(summary(result), flush=True)
        result["probe_seconds"] = round(time.perf_counter() - began, 1)
        with open(args.out, "w") as handle:  # after every graph, so that nothing is lost
            json.dump(report, handle, indent=1)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    print(f"\nwrote {args.out}")
    return int('"error"' in json.dumps(report))


if __name__ == "__main__":
    raise SystemExit(main())
