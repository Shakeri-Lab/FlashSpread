# FlashSpread Development Notes

These notes are for contributors and coding agents. Keep user-facing installation,
examples, performance results, and citation details in [README.md](README.md). When prose,
tests, and implementation disagree, inspect the live implementation and tests before
changing a claim.

## Public API and design direction

`Simulator` + `EngineConfig` is the preferred scalar interface. `Simulator` selects the
model family, resolves the device, owns the seed, and records a `Trajectory`;
`EngineConfig` validates dispatch choices before allocation or CUDA Graph capture.

```python
import flashspread as fs

device = fs.resolve_device()
graph = fs.regular_graph(
    10_000,
    degree=8,
    seed=0,
    device=device,
    algorithm="circulant",
)
model = fs.SEIRModel(beta=0.3)
config = fs.EngineConfig(time_step=0.5)
trajectory = (
    fs.Simulator(graph, model, device=device, seed=0, config=config)
    .seed_infection(100)
    .run(until=50.0)
)
```

Rules for public API work:

- Prefer `EngineConfig` for new configuration. `Simulator(**engine_kwargs)` is deprecated, and
  callers cannot combine it with `config=`.
- Keep direct engine classes and factory functions available for power users, tests, and
  benchmarks. Do not make them the recommended introductory API.
- `Simulator` is intentionally scalar. Many runs on one graph use `Ensemble`, which takes
  fixed steps, or `flashspread.engines.create_ensemble_engine` for adaptive ones, whose
  per-replica clocks do not fit a common time axis.
- Keep both examples facade-based and runnable on CPU or CUDA. They should demonstrate
  `EngineConfig`, `Simulator`, `Trajectory`, and CSR-native graph construction.

## Execution contracts

### GraphCSR

`GraphCSR` is the canonical runtime graph:

- CSR rows are incoming by default: a target row stores sources contributing pressure.
- Offsets and node indices are int32, so nodes and stored directed entries must fit the
  package's int32 limits.
- Unit weights remain symbolic until the public `.weights` compatibility property is read.
- The outgoing orientation needed by Markovian propagation is built lazily and cached.
- Graph indices and weights are immutable while an engine is bound. Use
  `graph.with_weights(...)` and construct a new engine for changed weights.
- Engines accept a `GraphCSR` directly or a wrapper whose `.csr` is a `GraphCSR`.
  `LayeredGraph` is such a wrapper, and also knows the layer of each edge.

### Markovian SIS/SIR

Markovian execution has CPU reference and CUDA implementations. Each internal leap
evaluates rates and samples events over all `N` nodes, then propagates influence through
the outgoing edges of changed nodes. The work is
`O(N + sum(deg_out(v) for v in changed_frontier))`, not sparse `O(K)`.

`choose_leap` in `engines/markovian.py` states how long a leap is and how SIS and SIR make up
for rates that are frozen during it. The CPU path and the adaptive ensembles call it, and
`_markov_finalize_tau_kernel` must follow it. `step()` returns the time that passes, which is a
little shorter than the leap while an outbreak grows.

Automatic Markovian dispatch is eager on both CPU and CUDA. Exact built-in SIS/SIR can use
explicit CUDA Graph batching, but that is opt-in through `EngineConfig(execution="cuda_graph")`.

### Renewal SEIR with adaptive steps

Adaptive renewal execution must choose `tau` from the current state/age rate field. The
production fused CUDA path is multi-phase:

1. Traverse incoming CSR for susceptible pressure, evaluate stable log-normal hazards,
   materialize public current rates, and emit compact maximum-rate partials.
2. Reduce the partials and finalize the adaptive `tau` for that same rate field.
3. Sample Bernoulli events, update state and age, and advance the clock.

Do not describe this as one monolithic kernel. CUDA Graph execution replays the phase
sequence for a fixed number of internal steps.

Only the exact, unmodified built-in `SEIRModel` is eligible for the specialized fused
scalar path. Subclasses, shadowed hooks, and custom renewal protocols use reference
execution under automatic dispatch; forcing `backend="fused"` for them must fail rather
than silently replace their semantics.

### Renewal SEIR with fixed steps

The exact built-in `SEIRModel` takes fixed steps by default on every device, so that a script
uses the same method with and without a GPU. `EngineConfig._takes_fixed_steps` holds the
rule. The README and `results/gpu_review_check/` have the accuracy and timings behind it.
`renewal_fixed_step.py` states the scheme. Keep these properties, which the tests pin:

- All randomness is drawn when a run starts, gets a new initial state, or is reseeded. Steps
  are deterministic, so two time steps with one seed can be compared directly. A draw depends
  on the seed, the episode, the node's number, and its purpose, and on nothing else.
  `tests/test_random_streams.py` holds values that must never change after 2.0.
- `seed_infection` takes nodes from one keyed random order (`host_rng.random_nodes`). It
  leaves all other nodes alone, and further calls take further nodes.
- No dose is lost between steps, so the set of nodes ever infected does not depend on the
  step. Compare event times node by node with an exact solution, not only averages.
- Infection time, latent period, and infectious period are the state. Everything else is
  derived from them, and `Simulator.run` samples them afterwards through `counts_at`.
- Results are final one step later, so the engine keeps one step ahead of its clock. Never
  return an event ahead of the clock, and never change one behind it: `run(40)` followed by
  `run(80)` must give the bits of `run(80)`.
- Doses are integers in units of `2**-22`, rounded edge by edge, so sums do not depend on the
  order of the edges. All other arithmetic is single IEEE fp32 operations. Compile these
  kernels with `enable_fp_fusion=False` and divide with `tl.math.div_rn`. For constant
  transmission the kernels must then give the bits of the PyTorch engine.
- On graphs with hubs, the GPU engine stores nodes by falling degree (`_numbers`, `_places`).
  Random numbers belong to a node's number, not its place, and every public result is in the
  order of numbers. The traversal must never change a result.
- The commit kernel finishes before the screen kernel starts, and no program reads what
  another program of the same launch writes.
- `Transmission` holds the integral of `beta` over time. For a schedule it is a table, and
  the kernels' `_transmission` must do the same single operations. A constant `beta` keeps the
  code path, and the bits, of version 2.0.
- Every holding-time law is a table of the logarithm of time over normal deviates, except the
  log-normal one. Interventions use a node's random numbers from the fourth on, one per
  intervention, in the order of `model.interventions`.
- A vaccination restarts the steps at its time (`_vaccinate`, `FixedStepBatch.vaccinate`).
- Without a latent period (`_repeats`), a step is repeated until no infection time changes by
  more than the solver's tolerance. Keep the old time then: the solver starts at the end of
  the step, so later sources still nudge its result, and passes would never settle otherwise.
  `SIRModel` becomes such an SEIR model in `config.as_fixed_step_model`.
- With layers of contacts, a source has a window and a dose per layer, and `_columns` holds
  `source * layers + layer` for each edge. The screen kernel therefore needs no change. Tiles
  must have a power of two of entries, so the solver rounds the number of layers up.
- If immunity wanes, a node is renewed in the step in which its immunity ends (`_renew`), one
  step ahead of the clock. Its threshold counts from `_base`, the dose received by `_since`, which
  is worked out again as long as sources of the step before can move. `_since` must therefore lie
  strictly after the start of that step. Earlier infections are forgotten, so count with
  `counts_during`. Doses are counted anew every `STEPS_PER_COUNT` steps to stay small.
- `Ensemble` learns the order of steps, vaccinations, and counts from a `Rehearsal`, which goes
  through the control flow of a single run without computing anything.
- Only fixed steps have these features. `SEIRModel.prepare`, which every adaptive engine calls,
  raises if the model has any.
- The Triton interpreter accepts code that the compiler rejects.
  `tests/test_kernel_compilation.py` compiles every kernel without a GPU; add new variants.
- `EngineConfig` never ignores an adaptive-only setting: it selects adaptive steps with
  `stepping="auto"` and is rejected with `stepping="fixed"` or `time_step`. Legacy engine
  keywords always select adaptive steps.
- `default_time_step` is the 15% quantile of the latent period, rounded down to a power of
  two: two days for the quick-start SEIR model. Errors come only from nodes that are infected
  and turn infectious within a step or two. When changing the rule, compare with exact
  simulation over a wide range of models and graphs.
- `infection_time_errors()` finds stepping errors without a reference simulation.

### Ensembles with fixed steps

`Ensemble` keeps a `RenewalEngineFixedStep` for its parameters. On a CPU that engine computes
the runs one after another. On CUDA a `FixedStepBatch` computes many side by side, with the
kernels of single runs. Run `r` must equal the scalar run with `episode=r` bit for bit, for any
number of runs, tile, and batch size. New features must keep this for constant transmission.

### Ensembles with adaptive steps

Ensemble state, age, and rates are node-major `[N, R]`; `tau` and `current_time` are `[R]`.
Every replica has an independent clock and random stream while sharing one CSR graph. CUDA
auto-selects the tiled implementation; CPU uses the PyTorch reference. The exact built-in
constant-transmission SEIR path additionally uses packed infectious-state bits, compact
per-replica reductions, and a tiled transition phase.

## Dispatch and numerical gotchas

- `resolve_device(None)` chooses CUDA when available and CPU otherwise. CUDA execution
  requires the `gpu` extra; force `device="cpu"` when validating a base install on a
  CUDA-visible host without Triton.
- Both Markovian and renewal scalar families have CPU reference paths.
- The fused scalar CUDA Graph engine double-buffers and rounds odd `batch_steps` up to the
  next even value. Read `sim.steps_per_launch` for the effective window.
- `run(until=T)` stops at the first completed internal step or replay window at or beyond
  `T`; `trajectory.times[-1]` is the actual end time. Recording is sampled at completed
  steps/windows, not interpolated or backfilled. Fixed steps differ: the run ends exactly at
  `T`, and samples are exact.
- `EngineConfig.batch_steps` is `None` until resolved: 50 adaptive steps, or 10 fixed ones.
  `epsilon` is `None` too, so that asking for its default of 0.03 selects adaptive steps.
- `compact=True` requires fused CUDA Graph execution with thread traversal. If traversal is
  `auto`, configuration resolution selects thread. Do not force thread compaction on
  hub-heavy graphs without measuring it against auto/merge.
- `precision="mixed"` requires the fused renewal backend and is valid with warp traversal.
- Model parameters are copied into the engine at construction, and CUDA Graphs bind fixed
  storage. Rebuild the engine after changing model parameters, graph topology, weights, or
  intervention policy; there is no live control API. `RenewalEngineFused` enforces this with
  `_assert_control_unchanged()` beside the existing `GraphCSR._assert_unchanged`, because
  `epsilon`/`tau_max` are runtime kernel arguments: mutating them used to take effect on the
  eager engine (bypassing constructor validation) while the captured engine kept the frozen
  values, so the same attribute meant two different things.
- `reset()` reproduces the base random stream. `reset(episode=k)` derives an independent
  episode stream by *mixing* `(base_seed, k)`, not by adding them. Engines maintain private,
  full-width random streams; do not replace them with process-global RNG calls in hot paths.
- Bernoulli tau-leaping is approximate. Validate tolerance sensitivity and exact-reference
  agreement for the intended model and observable; do not claim a universal fidelity floor.
- Counter-based sampling has a width contract. Triton's `philox` picks its word width from
  the *counter* dtype, and 64-bit random words no longer compare against
  `_bernoulli_from_words`' uint32 threshold — which scales every event probability by
  `2**-32`. Whether a 64-bit counter actually widens the words is *version-dependent*
  (measured: 3.1.0/3.2.0/3.3.1 widen, 3.6.0/3.7.1 do not), so never rely on the observed
  behaviour: lane identities wider than one uint32 go in a second counter word via
  `_sample_bernoulli_counter`. `tl.static_assert` guards the invariant, and
  `tests/test_rng_contract.py` asserts the safety property on any version without a GPU.

### Supported Triton versions, measured

The declared `gpu` floor is `triton>=3.2`, not `>=2.1`. Measured on one A100 by running the
tiled ensemble path and probing `tl.randint4x` under four Triton versions (SLURM jobs
17309977 / 17310442):

| Triton | `randint4x` word width for a **uint64** counter | tiled ensemble kernel |
|---|---|---|
| 3.1.0 | 64 (would break a uint32 threshold) | **does not compile** — `tl.range(loop_unroll_factor=)` is 3.2+ |
| 3.2.0 | 64 | compiles and runs |
| 3.3.1 | 64 | compiles and runs |
| 3.6.0 | 32 | compiles and runs |
| 3.7.1 | 32 | compiles and runs (GitHub CI resolves this) |

Two lessons. First, `>=2.1` advertised a GPU feature that cannot compile. Second, Philox's
word width is *version-dependent*, so never rely on it: keep counters in uint32 words and
let the `tl.static_assert` in `_bernoulli_from_words` enforce it.

### Behaviour changes and what they do (not) invalidate

- **Fixed steps for SEIR.** Default runs of the exact built-in `SEIRModel` previously used
  adaptive steps and now differ from earlier versions (see tag `jocs-submission` for the
  earlier adaptive-default snapshot). `stepping="adaptive"`, any adaptive-only setting, or
  any legacy engine keyword still selects the adaptive engines, whose seeded trajectories are
  bitwise unchanged. Two things to know when porting code: `Simulator.step()` now covers two
  days of the quick-start SEIR model on CPU and twenty on CUDA, so set `time_step` and
  `batch_steps` for finer control; and `engine.state`, `engine.age`, and the event times are
  computed on access, so change them through `set_initial_state`, not in place.
- **Exact infection times.** Version 2 solves for infection times where version 1 interpolated,
  takes longer steps, and chooses other initial nodes. All seeded fixed-step results differ.
- **SIS and SIR leaps.** Version 1 limited the events of a leap only to 1% of all nodes, so
  small outbreaks grew too slowly: with ten infected nodes the rise came up to 0.9 time units
  late at 200,000 nodes. Leaps now also depend on the infected count, and two known errors
  of a leap are corrected. All seeded SIS and SIR results differ from version 1.
- **Ensemble trajectories: version-dependent, and the A100 baseline is unaffected.** The
  historical packed 64-bit counter collapsed every transition probability to `p * 2**-32`
  *only on the Triton versions that widen the Philox words*. Measured with the historical
  code in place, 20 steps, 32 replicas, seed 7: Triton 3.2.0 and 3.3.1 accepted **0**
  transitions in every replica, while 3.6.0 accepted 99-170. With the two-word counter all
  three versions accept 99-170 identically. So recorded ensemble trajectories produced on
  **Triton 3.6.0 (including the A100 acceptance runs) remain valid**; anything produced on
  3.2.x or 3.3.x is invalid. Timing measurements were never affected either way, because the
  acceptance harness restores fixed checkpoints and the step costs the same whether or not an
  event is accepted.
- **Episode streams.** `reset(episode=k)` for `k != 0` now yields different streams.
  `reset()`, `reset(episode=0)` and every base-seed run are bitwise unchanged.
- **Global generators.** `Simulator` no longer seeds Python, NumPy, or Torch globally; doing
  so repeated every `np.random` draw in a parameter sweep. Engine streams are private, so
  seeded results are bitwise unchanged. A custom model that draws from the global generators
  must seed them itself. `seed=` with `engine=` now reseeds the injected engine; it was
  silently ignored before.
- **Unseeded runs.** Without `seed=`, `Simulator` and the engine factories draw a fresh seed
  and report it as `.seed`; every unseeded run used to be the same seed-12345 trajectory.
  Pass `seed=` in tests and benchmarks. Engine classes constructed directly keep 12345.
- **Renewal step cap.** The renewal default for `tau_max` is 0.1, the value behind the
  recorded fidelity results; it was 1.0. Markovian models keep 1.0, so `EngineConfig.tau_max` is
  `None` until the family is known; read the value in use from the engine. Default renewal
  and ensemble trajectories differ from earlier versions: pass `tau_max=1.0` to reproduce
  them. The acceptance harnesses pin 1.0, which keeps `results/acceptance/` comparable.
- **Large-N initial conditions.** `seed_infection` draws seeds with `sample_distinct_nodes`,
  which keeps the historical `randperm(N)[:k]` for `N <= 2**22` and switches to O(k)
  rejection sampling above it. Initial conditions at or below ~4.19M nodes are therefore
  bitwise unchanged; larger populations select different nodes from the same distribution.

## Graph construction

- `regular_graph(..., algorithm="circulant")` constructs exact-simple undirected regular
  CSR directly with bounded temporary storage and no NetworkX dependency. It is structured,
  not a uniformly sampled random-regular graph.
- The default regular generator and the Barabasi-Albert, Watts-Strogatz, and geometric
  generators use NetworkX and require the `graph` extra.
- Existing CSR should enter through `fs.from_csr(...)`; COO `[source, target]` input should
  enter through `fs.from_edges(...)`. Neither adds reciprocal edges by default. Use
  `symmetric=True` for a list that names each contact once and `symmetric=False` for a
  directed network; with neither, `from_edges` and `load_graph` warn if no sampled edge has
  its reverse.
- Use the circulant path for large deterministic performance workloads, and disclose its
  graph semantics in every benchmark report.

## Validation and performance evidence

CPU/development checks:

```bash
python -m pip install -e ".[dev]"
python -m pytest
ruff check flashspread tests examples experiments
```

For GPU tests, install `.[dev,gpu]` and run `python -m pytest -m gpu`. Before a release, submit
`slurm/run_gpu_release_check.sbatch` and commit the record that it writes to
`results/release/`. The record holds a digest of `flashspread/`, and `publish.yml` refuses to
publish any other source. List every change of seeded results in `CHANGELOG.md`.

The latest complete local run collects **628 tests**: the full invocation reports **533 passed,
95 skipped**, and `-m "not gpu"` (what CI runs) reports **533 passed, 2 skipped, 93 deselected**.
Measured on Python 3.12.3, PyTorch 2.16.0+cpu, Triton 3.9.0. Quote the environment whenever you quote the counts — the skip total moves
with Triton and CUDA availability, so a bare number goes stale silently.

Kernel tests that execute under `TRITON_INTERPRET=1` are gated by
`tests/_triton_support.py`, which probes the installed interpreter rather than pinning a
version range. Triton 3.1 both rejects valid kernels and, worse, silently fails to deliver
kernel stores to host tensors, which makes interpreter-mode assertions vacuous. Treat those
tests as unavailable, not as coverage, unless the probe reports the interpreter usable.

Production acceptance harnesses. All eight presets are evidence: the hub-heavy traversals
decide whether `auto` dispatch is choosing correctly, and the compaction preset is the only
measurement of `compact=True`.

```bash
python experiments/benchmark_acceptance.py walltime --case regular-constant
python experiments/benchmark_acceptance.py walltime --case regular-age
python experiments/benchmark_acceptance.py walltime --case regular-mixed
python experiments/benchmark_acceptance.py walltime --case regular-late-compact
python experiments/benchmark_acceptance.py walltime --case ba-auto
python experiments/benchmark_acceptance.py walltime --case ba-thread
python experiments/benchmark_acceptance.py walltime --case ba-warp
python experiments/benchmark_acceptance.py walltime --case ba-merge
python experiments/benchmark_markovian.py walltime
python experiments/benchmark_ensemble.py walltime --replicas 32
```

Evidence rules:

- The current A100 snapshot and metric definitions live in the README. Do not duplicate a
  second performance table here.
- Acceptance checkpoints are deterministic synthetic states restored independently, not
  epidemic phases observed along one trajectory.
- Scalar NUPS is `N * internal steps / target wall time`; ensemble throughput is
  `N * replicas / step wall time`. Neither metric is realized transitions or unique nodes.
- The regular acceptance workload is a seeded circulant; say so explicitly.
- Construction, checkpoint restoration, and warmup are outside the timed target.
- Nsight Compute failed with `ERR_NVGPUCTRPERM`; do not assert a compute-bound or
  memory-bound roofline classification without hardware counters.
- `results/acceptance/<case>-<commit>.json` is the current evidence set, produced by
  `slurm/run_acceptance_matrix.sbatch` (all ten documented measurements, one array task
  each, pinned to `-C a100_80gb`). Each file records the commit, a source digest, the
  environment and clock/throttle samples either side of the timed work, and the harness
  refuses to run against a worktree that does not match HEAD.
- `results/gpu_review_check/` holds measurements of version 1: fixed against adaptive steps,
  both against exact simulation, and the circulant against a random regular graph.
- `results/release/` holds the records of `experiments/gpu_release_check.py`.
- Scripts and results of older pipelines, among them those behind the submitted article, are at
  commit `db0928d`. `logs/` is ignored; never force-add the whole directory.

## Repository layout

```text
flashspread/
├── __init__.py                 # lazy public exports
├── config.py                   # immutable EngineConfig and dispatch policy
├── simulator.py                # one run: public facade
├── ensemble.py                 # many runs: public facade
├── trajectory.py               # recorded observables of one or many runs
├── graphs.py                   # public graph constructors
├── engines/
│   ├── __init__.py             # scalar and ensemble factories
│   ├── markovian.py            # CPU/CUDA SIS/SIR execution
│   ├── renewal.py              # renewal reference variants
│   ├── renewal_fused.py        # fused scalar CUDA execution
│   ├── renewal_fixed_step.py   # fixed-step SEIR, PyTorch and CUDA
│   ├── _fixed_step_batch.py    # its GPU arrays, launches, and CUDA Graphs
│   ├── _transmission.py        # the transmission rate over time and its integral
│   └── ensemble.py             # reference/tiled shared-graph ensembles
├── models/                     # SIS, SIR, SEIR, holding times, schedules, interventions
└── core/
    ├── graph.py                # canonical GraphCSR
    ├── flash_neighbor.py       # CSR influence kernels
    ├── flash_markovian.py      # Markovian Triton kernels
    ├── flash_renewal_kernel.py # fused renewal kernels/finalizer
    ├── flash_fixed_step_kernel.py # fixed-step kernels
    ├── flash_ensemble*.py      # tiled ensemble kernels
    └── host_rng.py             # seed normalization and host streams

examples/                       # Simulator/EngineConfig examples
experiments/                    # acceptance, profiling, and performance models
tests/                          # CPU and GPU correctness/dispatch coverage
slurm/                          # cluster wrappers
```

## Cluster workflow

- GPU work uses SLURM allocation `-A cdt_computing`, partition `-p gpu`, and typically
  `--gres=gpu:a100:1`. Add the 80 GB constraint only when the workload needs it.
- `/tmp` is node-local. Put SLURM stdout/stderr and artifacts on shared storage when they
  must remain visible after the job.
- Preserve unrelated dirty worktree files. Stage explicit paths rather than `git add -A`.
- Author commits as the repository owner; do not add an AI/Claude co-author trailer.
