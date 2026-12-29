# FlashSpread

**GPU-accelerated Markovian and non-Markovian spreading processes on complex networks**

FlashSpread simulates stochastic SIS, SIR, and renewal SEIR dynamics on sparse graphs.
It provides CPU reference execution for correctness and development, Triton/CUDA fast
paths for large workloads, fixed-step SEIR runs that keep every event time, adaptive
Bernoulli tau-leaping for all models, and ensembles of many runs on one graph. The
[changelog](https://github.com/Shakeri-Lab/FlashSpread/blob/main/CHANGELOG.md) says what is new
in version 2 and how to move from version 1.

## Highlights

- **One scalar API.** `Simulator` selects the Markovian or renewal family, resolves the
  device, owns reproducible random streams, and records a `Trajectory`.
- **Fixed steps for SEIR.** The built-in SEIR model runs in long equal steps. It solves for
  the time of every infection within them and keeps the event times of every node.
- **Schedules, layers, vaccines, isolation.** Transmission can change over time and differ
  between kinds of contacts, holding times can follow any law, immunity can wane, and
  interventions apply to random or chosen nodes.
- **Current-rate adaptive execution.** With adaptive steps, susceptible CSR traversal,
  log-normal hazard evaluation, and compact rate-bound partials are fused; device
  reductions and a finalizer select the current step's `tau`, then a transition kernel
  samples events.
- **Degree-aware sparse traversal.** On graphs with hubs, fixed-step runs store nodes in
  order of their degree and give each hub a program of its own. Adaptive renewal execution
  selects among thread, warp, and edge-merge CSR strategies.
- **Memoryless propagation without stale rates.** Built-in SIS/SIR execution performs
  dense node rate and sampling work while propagating influence through the changed
  outgoing frontier.
- **Ensembles.** `Ensemble` runs the SEIR or SIR model many times on one graph. Each run equals the
  scalar run of the same episode, and ensembles with a common seed can be compared run by run.
- **Scalable graph storage.** `GraphCSR` stores int32 incoming CSR, keeps unit weights
  symbolic, reconstructs COO only on request, and builds its outgoing transpose lazily.
- **Semantics-preserving dispatch.** Only the exact, unmodified built-in `SEIRModel`
  enters the specialized fused scalar path; custom models and subclasses retain
  reference execution.

## Installation

Install FlashSpread from PyPI:

```bash
python -m pip install flashspread

# Add Triton GPU kernels and NetworkX-backed graph generators
python -m pip install "flashspread[gpu,graph]"
```

For editable development from source:

```bash
git clone https://github.com/Shakeri-Lab/FlashSpread.git
cd FlashSpread

# CPU development environment
python -m pip install -e ".[dev]"

# CUDA development environment, including GPU tests
python -m pip install -e ".[dev,gpu]"
```

Package metadata requires Python 3.10 or newer, PyTorch 2.0 or newer, and NumPy 1.24
or newer. A bare `import flashspread` is lazy: it does not initialize PyTorch, NumPy,
Triton, or the optional graph stack until an exported runtime object is used.
On a CUDA-capable host, install the `gpu` extra or pass `device="cpu"` explicitly.

| Extra | Dependency | Capability |
|---|---|---|
| `gpu` | `triton>=3.2` | Triton GPU kernels |
| `graph` | `networkx>=3.0` | NetworkX-backed graph generators |
| `reorder` | `scipy>=1.10` | reverse Cuthill-McKee preprocessing |
| `all` | all runtime extras | GPU, graph generation, and reordering |
| `dev` | pytest, Ruff, mypy, NetworkX, SciPy | development and testing |

Inspect the active environment with:

```python
import flashspread as fs

fs.check_env()
```

## Quick start

### Renewal SEIR

This example runs in PyTorch on a CPU-only machine and uses the CUDA kernels when a
supported GPU is available. The direct circulant graph constructor does not require
NetworkX.

```python
import flashspread as fs

graph = fs.regular_graph(
    10_000,
    degree=8,
    seed=0,
    algorithm="circulant",
)
model = fs.SEIRModel(
    beta=0.25,
    mean_ei=5.0,
    median_ei=4.0,
    mean_ir=7.5,
    median_ir=5.0,
)

sim = fs.Simulator(graph, model, seed=0).seed_infection(100)
trajectory = sim.run(until=50.0, record_every=1.0)

print(trajectory.peak_infected, trajectory.peak_time)
print(trajectory.final_attack_rate)
print(trajectory["I"])
```

`SEIRModel` uses log-normal E-to-I and I-to-R holding times, so each pair must satisfy
`mean > median > 0`. Set `transmission_mode="age_dependent"` to scale infectious-source
shedding by the source node's current I-to-R hazard.

### Fixed and adaptive steps

The built-in SEIR model runs in equal time steps by default. Each node draws its latent
period, its infectious period, and an infection threshold once. It is infected when the
infectious dose received from its neighbors reaches the threshold, and the engine solves for
that time. There are no hazards to follow, so the step can be long. It is a short latent
period, the 15% quantile, rounded down to a power of two: two days for the model above.
`sim.engine.time_step` holds the step in use, and `EngineConfig(time_step=...)` changes it.

`EngineConfig(stepping="adaptive")` chooses every step from the current rates instead. All
other models and the ensembles work this way, and so did SEIR in earlier versions of
FlashSpread (see the `jocs-submission` tag for the submitted JOCS snapshot). This is how the
two compare for the model above on a random degree-8 graph:

| Default settings | Steps to day 80 | Largest error, 10,000 nodes | Time, 100,000 nodes on four CPU cores |
|---|---:|---|---:|
| Fixed | 41 | 0.03% of the population | 0.2 s |
| Adaptive | about 1,600 | 0.8% of the population, runs 0.2 days late | 11 s |

For fixed steps, this is the largest error of the infectious curve in any of 60 runs, against
the exact solution for the same random numbers. A typical run is off by less than one node.
For adaptive steps, it is the error of the mean curve against 3,000 exact simulations.
[GPU timings](#fixed-and-adaptive-steps-on-a-gpu) are below.

The fixed step does not change which nodes are infected in the end, only when. Over 48 random
models and graphs, a third of them with strongly varying edge weights, the default step
infected exactly the nodes of the exact solution, and the infectious curve was off by at most
0.03% of the population. To check your own case, ask the engine how far off it is. This needs
no second simulation:

```python
engine = sim.engine
errors = engine.infection_time_errors()     # estimated error of each infection time
print(float(errors.max()), float((errors > 0.01).double().mean()))
```

Because event times are kept, you can also count nodes at any past time:

```python
engine.infected_at          # when each node was infected; also infectious_at, recovered_at
engine.counts_at([0.5, 12.25])                           # S, E, I, R at these times
```

### Markovian SIS and SIR

SIS and SIR also run on CPU or CUDA. Automatic Markovian dispatch is eager to preserve
one-step granularity; CUDA Graph batching is an explicit option.

```python
import flashspread as fs

graph = fs.regular_graph(10_000, degree=8, seed=1, algorithm="circulant")
model = fs.SISModel(beta=0.5, delta=0.2)

sim = fs.Simulator(graph, model, seed=1).seed_infection(100)
trajectory = sim.run(until=30.0)

print(trajectory.peak_infected)
```

SIR can also run without the approximation of leaps. Fixed steps solve for the time of every
infection, and without a latent period they repeat each step until nothing changes. The result
is the exact solution for the random numbers drawn, whatever the step:

```python
sir = fs.SIRModel(beta=0.25, gamma=0.15)
exact = fs.Simulator(graph, sir, seed=1, config=fs.EngineConfig(stepping="fixed"))
print(exact.seed_infection(100).run(until=30.0).peak_infected)
```

`Ensemble` always runs SIR this way. With `SEIRModel(latent=fs.Fixed(0))`, an SIR process can have
[all other features](#lockdowns-vaccines-and-other-holding-times) as well.

To request batched Markovian execution on CUDA:

```python
config = fs.EngineConfig(execution="cuda_graph", batch_steps=50)
sim = fs.Simulator(graph, model, device="cuda", seed=1, config=config)
```

### Many runs at once

`Ensemble` runs the SEIR or SIR model many times on one graph. On a GPU the runs go side by side,
and on a CPU they take turns. Run `r` is the run that a `Simulator` with the same seed gives
after `reset(episode=r)`, however many runs there are.

```python
import flashspread as fs

graph = fs.regular_graph(5_000, degree=8, seed=2, algorithm="circulant")
model = fs.SEIRModel(beta=0.10, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)

runs = fs.Ensemble(graph, model, replicas=50, seed=2).seed_infection(50)
before = runs.run(until=100.0)

print(before["I"].shape)                        # [50, 101]: runs, times
print(before.infected.mean(axis=0).max())       # peak of the mean curve
print(before.final_attack_rate.std())           # spread between runs
print(before[3].peak_time)                      # run 3, an ordinary Trajectory
```

Two ensembles with the same seed give each node the same random numbers. Compare them run by
run to see the effect of a change: most of the noise cancels.

```python
less = fs.SEIRModel(beta=0.095, mean_ei=5.0, median_ei=4.0, mean_ir=7.5, median_ir=5.0)
after = fs.Ensemble(graph, less, replicas=50, seed=2).seed_infection(50).run(until=100.0)
effect = after.peak_infected - before.peak_infected

print(effect.mean(), effect.std() / 50**0.5)    # change of the peak, and its standard error
```

In a test with 10,000 nodes, this took 7 to 69 times fewer runs than independent random
numbers, depending on the outcome of interest.

### Lockdowns, vaccines, and other holding times

The SEIR model takes a transmission rate that changes over time, any law for its holding times,
and interventions. All of it works in single runs and in ensembles.

```python
import flashspread as fs

graph = fs.regular_graph(5_000, degree=8, seed=2, algorithm="circulant")
week = fs.Schedule([0, 5], [1.0, 0.6], period=7)            # less contact on weekends
lockdown = fs.Schedule([0, 30, 75], [1.0, 0.4, 0.8])        # from day 30, eased on day 75

model = fs.SEIRModel(
    beta=0.08 * week * lockdown,
    latent=fs.Gamma(mean=5.0, shape=3),
    infectious=fs.Weibull(mean=7.5, shape=2),
    interventions=[
        fs.Vaccination(time=40, share=0.5, efficacy=0.8),   # half of all nodes on day 40
        fs.Isolation(after=2.0, share=0.3, start=20),       # 30% isolate after two days
    ],
)
runs = fs.Ensemble(graph, model, replicas=20, seed=2).seed_infection(50).run(until=150.0)
print(runs.final_attack_rate.mean())     # 0.45, and 0.84 without the interventions
```

| Holding time | |
|---|---|
| `LogNormal(mean, median)` | the default of the model |
| `Gamma(mean, shape)` | the Erlang law if `shape` is an integer |
| `Weibull(mean, shape)`, `Exponential(mean)` | |
| `Fixed(value)` | the same for every node |
| `Empirical(observed)` | the law of a sample |

A leaky vaccine lowers the rate of infection of every vaccinated node by `efficacy`, and with
`leaky=False` it protects fully with that probability. Isolated nodes stop infecting others but
count as infectious until they recover. With the same seed, a run with and one without an
intervention share all random numbers, so ensembles can be compared run by run.

Different kinds of contacts can have transmission rates of their own. Here a lockdown closes
workplaces, while people keep infecting each other at home:

```python
home = fs.regular_graph(5_000, degree=4, seed=0, algorithm="circulant")
work = fs.regular_graph(5_000, degree=10, seed=1)
model = fs.SEIRModel(
    beta={"home": 0.08, "work": 0.05 * week * lockdown},
    interventions=[fs.Isolation(after=1.0, share=0.5, layers=["work"])],   # at home, sick
)
sim = fs.Simulator(fs.layers(home=home, work=work), model, seed=2).seed_infection(50)
print(sim.run(until=150.0).final_attack_rate)
```

With `immunity`, recovered nodes become susceptible again after some time, and can be infected
many times:

```python
model = fs.SEIRModel(beta=0.08, immunity=fs.Gamma(mean=120.0, shape=4))
sim = fs.Simulator(graph, model, seed=2).seed_infection(50)
trajectory = sim.run(until=600.0)
print(trajectory["I"][-1], sim.engine.num_infections.double().mean())
```

Such runs only remember the last infection of each node, so nodes are counted while they
advance. Immunity shorter than two time steps can last a little longer than drawn; choose a
shorter `time_step` if that matters.

To make some nodes more susceptible or more infectious than others, use
`graph.with_node_factors(susceptibility, infectiousness)`, which works with every model.

These features need fixed steps, which are the default. In 60 random combinations of schedules,
laws, vaccines, and isolation, the default step infected exactly the nodes of the exact solution
for the same random numbers. With waning immunity as well, 31 of 32 random processes with 400
nodes were within two nodes of the exact counts at all times. The other one, with many short
immunities, was off by nine and became exact with a shorter step.

### Ensembles with adaptive steps

Adaptive steps have an ensemble engine of their own, for any model. Its runs have independent
clocks, so it returns states rather than trajectories:

```python
from flashspread.engines import create_ensemble_engine

engine = create_ensemble_engine(graph, fs.SISModel(beta=0.5, delta=0.2), replicas=32, seed=2)
engine.seed_infection(100)
tau, state = engine.step()

print(tau.shape, state.shape)                   # [32], [5_000, 32]
print(engine.count_by_state().shape)            # [32, 2]
```

## Configuration and dispatch

`EngineConfig` is the preferred immutable configuration surface. Invalid combinations
fail before engine allocation or CUDA Graph capture.

```python
config = fs.EngineConfig(
    backend="auto",          # auto | reference | fused
    execution="auto",       # auto | eager | cuda_graph
    traversal="auto",       # auto | thread | degree (fixed) | warp, merge (adaptive)
    transmission="model",   # model | constant | age_dependent
    precision="fp32",       # fp32 | bf16_weights | mixed
    compact=False,
    batch_steps=None,       # steps per CUDA Graph replay: 50, or 10 fixed ones
    stepping="auto",        # auto | adaptive | fixed (built-in SEIR and SIR)
    time_step=None,         # fixed steps only; None derives it from the latent period
    epsilon=None,           # adaptive steps only: 0.03
    tau_max=None,           # adaptive steps only: 0.1 for renewal models, 1.0 for Markovian
)
```

With `stepping="auto"`, the built-in SEIR model takes fixed steps unless a setting is given
that only adaptive steps have, such as `epsilon`, `tau_max`, `precision`, `compact`, or
`traversal="merge"`. With `stepping="fixed"`, a `time_step`, or `traversal="degree"`, these
settings are rejected.

The default policy is:

| Model/device | Automatic execution |
|---|---|
| SIS or SIR, CPU | eager PyTorch reference |
| SIS or SIR, CUDA | eager CUDA/Triton Markovian engine |
| exact built-in SEIR, CPU | fixed steps in PyTorch |
| exact built-in SEIR, CUDA | fixed steps in a CUDA Graph |
| exact built-in SEIR with adaptive steps | PyTorch reference on CPU, fused CUDA Graph on CUDA |
| SIR with `stepping="fixed"`, or in an `Ensemble` | as SEIR, without a latent period |
| custom or modified renewal model | adaptive reference backend preserving model hooks |

Engine keywords of `Simulator`, such as `epsilon=`, are deprecated and always select adaptive
steps; use `config=EngineConfig(...)`. Power users can call `create_markovian_engine`, `create_renewal_engine`, `create_ensemble_engine`, or
`create_engine` from `flashspread.engines` directly.

Active compaction is restricted to fused CUDA Graph execution with thread traversal.
Mixed storage requires the fused backend and is compatible with the production traversal
strategies. Graph and model parameters are construction-time inputs: rebuild the engine
after changing topology, weights, model parameters, or intervention policy.

## Graphs

`GraphCSR` is the runtime graph contract. By default, rows are target nodes and columns
are source nodes whose state or infectivity contributes to that target. Directed COO input
therefore uses `[source, target]`, and a contact that transmits both ways needs both
directions. Pass `symmetric=True` if a list names each contact once, as
`networkx.Graph.edges()` and most edge-list files do. Without it, half of all transmission
routes would be missing, so `from_edges` and `load_graph` warn when a list looks one-way.
Pass `symmetric=False` for a network that really is directed.

```python
import torch
import flashspread as fs

# COO: one contact between 0 and 1, stored as 0 -> 1 and 1 -> 0
contacts = torch.tensor([[0], [1]])
graph_from_edges = fs.from_edges(contacts, num_nodes=2, symmetric=True)

# Incoming CSR: row 0 reads source 1; row 1 reads source 0
row_ptr = torch.tensor([0, 1, 2], dtype=torch.int32)
col_ind = torch.tensor([1, 0], dtype=torch.int32)
graph_from_csr = fs.from_csr(row_ptr, col_ind)
```

The public generators are symmetric by default and accept a reproducibility seed:

```python
fs.regular_graph(1_000_000, degree=8, seed=42, algorithm="circulant")
fs.regular_graph(100_000, degree=8, seed=42)       # NetworkX random-regular
fs.barabasi_albert(100_000, m=4, seed=42)
fs.watts_strogatz(100_000, k=8, p=0.1, seed=42)
fs.geometric(100_000, radius=0.01, seed=42)
```

`algorithm="circulant"` builds an exact-simple undirected regular graph directly in
int32 CSR with bounded temporary storage. It is suitable for very large deterministic
workloads, but it is not a uniformly sampled random-regular graph. The other generator
paths require the `graph` extra. Engines accept `GraphCSR` directly or an object whose
`.csr` attribute is a `GraphCSR`.

Graph storage is immutable while an engine is bound. Use `graph.with_weights(...)` and
construct a new engine when edge weights change.

## Execution model

### Markovian family

Each built-in SIS/SIR leap evaluates rates and samples events over all `N` nodes. After
state changes, the engine updates influence by traversing the outgoing edges of the changed
frontier `F`. Its per-leap work is therefore
`O(N + sum(deg_out(v) for v in F))`, not sparse `O(|F|)`.

Rates stay the same during a leap. A leap is therefore so short that on average at most 1% of
all nodes and 10% of the infected ones change (`theta`), and no node changes with a probability
above `max_prob`. Two effects of a leap have a known size, and SIS and SIR runs correct for
them: a source that recovers during a leap infects others only until then, and nodes infected
during a leap start to infect half a leap late on average, which would delay every later
generation too. With 1,000 nodes, eight neighbors each on average, and ten infected nodes at the
start, the mean of many runs stayed within 0.4% of the population of exact simulation at all
times, and inside the central half of the exact runs.

### Renewal family with adaptive steps

Renewal hazards change with compartment age, so adaptive steps need rates evaluated from the
current state and age on every internal step. The specialized CUDA path is deliberately
multi-phase:

1. Fuse susceptible incoming-CSR traversal, stable `erfcx` log-normal hazards, public
   current-rate writes, and compact maximum-rate partials.
2. Reduce the compact partials and finalize the adaptive `tau` for that same rate field.
3. Sample Bernoulli events, update state and age, and advance the clock.

CUDA Graph execution replays this sequence for a fixed batch of internal steps. Public
rates remain materialized for inspection; the implementation does not claim that the
whole simulation step is one monolithic kernel.

### Renewal family with fixed steps

Random numbers are drawn when a run starts or its state is set, never inside a step. One
step has three parts:

1. Work out from when to when the nodes infected lately are infectious, and write the dose
   each source has put out by the end of the step. The dose is `beta` times the infectious
   time so far or, for age-dependent transmission, `beta` times the cumulative I-to-R hazard.
2. Sum this dose over the incoming edges of each susceptible node. If the sum reaches the
   node's threshold, the node is infected in this step.
3. For these nodes only, solve for the time at which the dose reaches the threshold, with
   Newton's method on the event times of their sources.

The next step adds any dose that a newly infected node put out before it was seen, and solves
again for the nodes this affects. The engine therefore keeps one step ahead of its clock, and
returned results never change. On CUDA, parts 2 and 3 share a kernel on graphs of up to about
a million nodes. Larger graphs use a separate launch that works through a list. When no
present infection can cause another one, the remaining steps are skipped.

A program works on 128 nodes until the one with the most neighbors is done, which wastes most
of its time on graphs with hubs. If some node has more than 64 neighbors and more than four
times the average, nodes are therefore stored in order of their degree, and each hub gets a
program of its own. Random numbers belong to the original node numbers, and results come back
in the original order, so nothing else changes.

### Ensembles

`Ensemble` uses the kernels of fixed steps. Arrays hold one entry per node and run, so the
doses that a source has put out in 32 runs share a cache line, and a program sums them for 32
runs at a time. Large ensembles are split into batches that fit the GPU's memory.

The adaptive ensemble engine shares incoming CSR metadata but retains independent state, age,
adaptive time, and random streams per replica. The exact constant-transmission built-in SEIR path uses a
packed infectious bitmap, tiled CSR/rate evaluation, compact per-replica reductions, and a
tiled transition phase. Other supported models use the tiled gather with reference model
and transition hooks.

## Numerical semantics

[Fixed steps](#fixed-and-adaptive-steps) shift a few infection times slightly, but lose none.
Adaptive Bernoulli tau-leaping is an approximation to the continuous-time process.
`epsilon` controls the renewal per-step hazard scale; `max_prob` and `theta` control
[Markovian leaps](#markovian-family); `tau_max` caps one internal leap.
Validate tolerance sensitivity and agreement with an exact reference for the model and
observable of interest. No universal error floor is claimed for the current-rate
implementation.

`tau_max` is in the model's time unit. It defaults to 0.1 for renewal models, the value behind
the recorded fidelity results, and to 1.0 for Markovian ones. The cap sets the step whenever
little is happening, so raise it if a long horizon with a quiet tail takes too many steps.

`run(until=...)` stops after the first completed internal step or CUDA Graph window at or
beyond the requested horizon. `trajectory.times[-1]` is the actual end time. Eager
execution gives one-step granularity; smaller `batch_steps` gives tighter batched
granularity. The fused scalar CUDA Graph engine double-buffers and rounds an odd requested
batch size up to the next even value; inspect `sim.steps_per_launch` for the effective
window. With fixed steps, a run ends exactly at the horizon, and samples are exact multiples of
`record_every`.

Without `seed=`, each simulation or ensemble draws a fresh seed, so unseeded replicates are
independent. Read it back from `sim.seed` or `engine.seed` to repeat a run. Seeds control
private random streams only; the global Python, NumPy, and PyTorch generators are never
touched.

`reset()` reproduces the base random stream. `reset(episode=k)` derives an independent
episode stream by mixing `(base_seed, k)`. That derivation is deliberately not
`base_seed + k`, which made `(seed=100, episode=1)` and `(seed=101, episode=0)` the same
stream and collapsed an `S x E` sweep to `S + E - 1` distinct streams; `k = 0` still
reproduces the base stream bitwise. Engine-owned model parameters are copied at
construction, so mutating the original model does not update a running simulation.

## Performance snapshot

The current snapshot is the full acceptance matrix at commit `643d118` on one NVIDIA
A100-SXM4-80GB, Python 3.11.14, PyTorch 2.5.1+cu121, Triton 3.6.0, NumPy 2.4.4. The GPU ran
at its 1,410 MHz boost clock with no throttling reported either side of the timed work.
Scalar workloads used `N=1,000,000`, approximately 8,000,000 directed CSR entries, and 50
internal steps per timed `Simulator.step()` call. The ensemble used the same regular graph
with `R=32` and timed one independent-replica step. Per-case JSON, including the
environment fingerprint, source digest and clock provenance, is in `results/acceptance/`.

| Workload | Traversal | Early | Peak | Late | Metric |
|---|---|---:|---:|---:|---|
| Renewal, constant transmission | thread | 12.426 | 13.666 | 15.558 | G-NUPS |
| Renewal, age-dependent transmission | thread | 11.387 | 12.188 | 13.998 | G-NUPS |
| Renewal, mixed storage | thread | 12.624 | 13.743 | 16.136 | G-NUPS |
| Renewal, `compact=True` (late only) | thread | — | — | **24.156** | G-NUPS |
| Barabasi-Albert `m=4` | auto | 2.199 | 2.804 | 3.878 | G-NUPS |
| Barabasi-Albert `m=4` | thread | 0.684 | 1.057 | 2.746 | G-NUPS |
| Barabasi-Albert `m=4` | warp | 2.743 | 2.321 | 3.924 | G-NUPS |
| Barabasi-Albert `m=4` | merge | 2.200 | 2.811 | 3.880 | G-NUPS |
| Markovian SIS | — | 15.515 | 13.965 | 14.247 | G-NUPS |
| Ensemble SEIR, `R=32` | — | 11.772 | 11.571 | 15.163 | G node-replica updates/s |

Three things this matrix settles that the previous four-row table could not.

**Automatic traversal dispatch is choosing correctly on hub-heavy graphs.** On
Barabasi-Albert `m=4`, `auto` (2.804 at peak) lands on `merge` (2.811) and beats `thread`
(1.057) by 2.65x. Forcing `thread` on a hub-heavy graph is the single worst configuration
choice available, which is why `auto` is the default. Note `warp` is not uniformly third:
it is the fastest strategy at the early checkpoint (2.743) and the slowest of the three at
peak, so the ranking is prevalence-dependent and a single-checkpoint comparison would
mislead.

**Active compaction pays where it acts.** At the late checkpoint, where recovered nodes
dominate, `compact=True` reaches 24.156 G-NUPS against 15.558 for the same configuration
without it — a 1.55x speedup. Whole-run means understate this because the gain is
concentrated in the tail.

**The numbers are reproducible across builds.** Every case with a prior published value
reproduces within 1.7% (renewal constant +0.0%, age-dependent -0.3%, mixed -1.5%,
BA auto +1.7%, Markovian SIS +0.2%, ensemble -0.3%) despite a different PyTorch, so they
are a property of the algorithm and data layout rather than of one build.

For scalar runs, NUPS is `N * internal tau-leaps / target wall time`; it is not the number
of realized transitions, frontier edges, or unique changed nodes. Ensemble throughput is
`N * R / step wall time`.

Early, peak, and late are deterministic synthetic checkpoints restored independently
before each target, not phases observed along one simulated trajectory. Renewal checkpoint
fractions `(S, E, I, R)` are `(0.98, 0.01, 0.01, 0)`,
`(0.45, 0.15, 0.25, 0.15)`, and `(0.05, 0.02, 0.03, 0.90)`; SIS infected fractions are
`0.01`, `0.25`, and `0.03`. Regular cases use a seeded exact-simple circulant, not a
uniform random-regular sample. In a circulant, neighbors have nearby numbers, which suits the
cache: on a random regular graph an adaptive step took 1.2 to 3.1 times as long. Renewal and ensemble cases use adaptive steps with
`tau_max=1.0`, the default when they were recorded. Timings exclude construction, checkpoint
restoration, and warmup.

These are synchronized wall-time measurements, not a hardware-counter roofline result.
The available Nsight Compute run lacked GPU performance-counter permission, so no
compute-bound or memory-bound classification is asserted.

### Fixed and adaptive steps on a GPU

Wall time of `run(until=80)` for the SEIR model of the quick start, from 1% exposed. **These are
the fixed steps of version 1, one day long. Version 2 has not been timed yet:** it takes half as
many steps, reads each edge once, and draws its random numbers in one kernel.

| Graph | Nodes | Adaptive | Fixed | Setup of a fixed run | Speedup, with setup |
|---|---:|---:|---:|---:|---:|
| random regular, degree 8 | 10,000 | 16.6 ms | 1.26 ms | 3.42 ms | 3.6x |
| random regular, degree 8 | 1,000,000 | 93.1 ms | 3.06 ms | 3.09 ms | 15x |
| random regular, degree 8 | 10,000,000 | 1,054 ms | 44.6 ms | 10.2 ms | 19x |
| Barabasi-Albert `m=4` | 1,000,000 | 435 ms | 14.8 ms | 3.08 ms | 24x |

The speedup comes from taking 80 steps instead of 1,550 to 2,800. Setup is the time for the
initial condition, which is where fixed steps draw their random numbers; with adaptive steps it
takes about 0.5 ms.

This was measured at commit `e1335fd` on one NVIDIA GH200 with PyTorch 2.14.1+cu130 and Triton
3.8.0. Times are medians of three runs after a warmup. The recorded output is in
`results/gpu_review_check/`. To time the present version, with ensembles, run:

```bash
python experiments/gpu_release_check.py --parts timing
```

## Reproducing the acceptance runs

The production harnesses record invocation, environment, graph semantics, checkpoint
definitions, source fingerprints, warmup policy, and timing distributions in JSON.

```bash
# Scalar renewal: regular constant/age/mixed and BA auto-dispatch
python experiments/benchmark_acceptance.py walltime --case regular-constant
python experiments/benchmark_acceptance.py walltime --case regular-age
python experiments/benchmark_acceptance.py walltime --case regular-mixed
python experiments/benchmark_acceptance.py walltime --case ba-auto

# Captured Markovian SIS
python experiments/benchmark_markovian.py walltime

# R=32 shared-graph ensemble
python experiments/benchmark_ensemble.py walltime --replicas 32
```

Use `--dry-run --output -` to validate a command and emit provenance without requiring a
GPU. Each harness also has a `profile` mode for one NVTX-delimited production call and a
`print-ncu-command` mode for generating a profiler command.

The performance models in
[experiments/perf_model.py](https://github.com/Shakeri-Lab/FlashSpread/blob/main/experiments/perf_model.py)
and
[experiments/ensemble_perf_model.py](https://github.com/Shakeri-Lab/FlashSpread/blob/main/experiments/ensemble_perf_model.py)
report logical
algorithmic traffic and storage. They do not substitute for measured HBM counters.

## Testing

```bash
python -m pytest
python -m pytest -m gpu       # requires an installed [gpu] extra and CUDA device

ruff check flashspread tests examples experiments
```

CUDA/Triton tests skip automatically when a GPU is unavailable. The suite collects
**628 tests**; on a CPU-only host the full invocation reports **533 passed, 95 skipped**,
and `-m "not gpu"` reports **533 passed, 2 skipped, 93 deselected** (Python 3.12.3,
PyTorch 2.16.0+cpu, Triton 3.9.0). Counts depend on the environment, so they are quoted
with it.

Every push to `main`, every pull request, and a weekly schedule run Ruff and the CPU suite
on Python 3.10-3.13
([`.github/workflows/ci.yml`](https://github.com/Shakeri-Lab/FlashSpread/blob/main/.github/workflows/ci.yml)),
and publishing to PyPI reuses that workflow as a gate. CI has no GPU, so a release also needs a
record of a successful run of
[`experiments/gpu_release_check.py`](https://github.com/Shakeri-Lab/FlashSpread/blob/main/experiments/gpu_release_check.py)
for exactly its source, in `results/release/`. The script runs all GPU tests, compares with
exact simulation, and measures run times;
[`slurm/run_gpu_release_check.sbatch`](https://github.com/Shakeri-Lab/FlashSpread/blob/main/slurm/run_gpu_release_check.sbatch)
submits it.

A handful of tests execute real Triton kernels through `TRITON_INTERPRET=1` to get
device-free kernel coverage. That interpreter is not uniformly capable across supported
Triton versions — and when it is incapable it can silently fail to deliver kernel stores to
host tensors, which would make its assertions vacuous — so those tests probe the installed
interpreter and skip with a reason rather than passing emptily.

## Citation

```bibtex
@article{shakeri2026flashspread,
  title={FlashSpread: IO-Aware GPU Simulation of Non-Markovian Epidemic Dynamics via Kernel Fusion},
  author={Shakeri, Heman and Moradi-Jamei, Behnaz and Vajdi, Aram and Ardjmand, Ehsan},
  journal={arXiv preprint arXiv:2604.22092},
  year={2026}
}
```

## License

FlashSpread is released under the
[MIT License](https://github.com/Shakeri-Lab/FlashSpread/blob/main/LICENSE).

## Acknowledgments

This work builds on the Generalized Epidemic Modeling Framework (GEMF) and incorporates
I/O-aware design principles inspired by FlashAttention.
