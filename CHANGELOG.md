# Changelog

Seeded results change only in major versions, and every such change is listed here.

## 2.2.0 (not released yet)

No result of 2.1 changes.

- Exact SIR: `EngineConfig(stepping="fixed")`, `Ensemble(graph, SIRModel(...))`, and
  `SEIRModel(latent=Fixed(0))` solve for every infection time without the error of leaps.
- Layers of contacts, such as home and work, with a transmission rate for each:
  `layers(home=..., work=...)` and `SEIRModel(beta={"home": ..., "work": ...})`. Isolation can be
  limited to some of them.
- Waning immunity: `SEIRModel(immunity=...)`, also in ensembles. `engine.num_infections` counts the
  infections of each node.

## 2.1.0 (not released yet)

New features of the SEIR model with fixed steps. No result of 2.0 changes.

- `SEIRModel(beta=Schedule(...))`: a transmission rate that changes over time, also repeatedly,
  such as on weekends. Schedules can be multiplied.
- `SEIRModel(latent=..., infectious=...)`: `Gamma`, `Weibull`, `Exponential`, `Fixed`, `Empirical`,
  and `LogNormal` holding times.
- `SEIRModel(interventions=[...])`: `Vaccination`, leaky or all-or-nothing, and `Isolation`.
- `graph.with_node_factors(susceptibility, infectiousness)`.

## 2.0.0 (not released yet)

Version 1.0 was never released as a package. Its results can be repeated from the tag
`jocs-submission`, where SEIR takes adaptive steps by default, or from commit `db0928d`, which
has the first fixed steps.

### Seeded results that change

- **SEIR** runs in fixed steps by default. The engine now solves for the time of each
  infection instead of interpolating it, so the default step is twice as long and the infectious
  curve of the quick start is off by at most 0.03% of the population instead of 0.25%.
- **Random numbers of fixed steps.** A node's numbers depend only on the seed, the episode,
  the node, and their purpose. They will stay the same from now on, on every device.
- **Initial nodes of fixed steps** come from one random order of all nodes, so a larger
  outbreak contains a smaller one with the same seed. Further calls of `seed_infection` take
  further nodes.
- **SIS and SIR** leaps depend on the number of infected nodes, and two known errors of a leap
  are corrected. Small outbreaks used to grow too slowly, by up to 0.9 time units at 200,000
  nodes.

### New

- `Ensemble` runs the SEIR model many times on one graph, side by side on a GPU. Run `r`
  equals `Simulator.reset(episode=r)` bit for bit. Ensembles with a common seed can be compared
  run by run, which needs far fewer runs to see the effect of a change.
- `engine.infection_time_errors()` estimates the error of every infection time from one run.
- Graphs with hubs: the GPU engine stores nodes by degree and gives each hub a program of its
  own. `EngineConfig(traversal="degree")` asks for it.
- Fixed-step runs skip the remaining steps once no infection can cause another one.
- Type information (`py.typed`), `CITATION.cff`, and this file. Python 3.13 is tested.

### Changed and removed

- `EngineConfig(traversal="warp")` now selects adaptive steps, the only ones that have it.
- Engine keywords of `Simulator`, such as `epsilon=` or `use_cuda_graph=`, are deprecated. Use
  `config=EngineConfig(...)`. To take adaptive steps, say `stepping="adaptive"`.
- `RenewalEngineTunable`, `estimate_flops_per_step`, `estimate_memory_bytes_per_step`, and
  `OptimizationConfig` are gone. They served an old synthetic benchmark.
- A release needs a record of a successful check on a GPU for exactly its source
  (`experiments/gpu_release_check.py`).

### Moving from version 1

| Version 1 | Version 2 |
|---|---|
| `Simulator(graph, model, epsilon=0.03)` | `Simulator(graph, model, config=EngineConfig(epsilon=0.03))` |
| a loop over `reset(episode=r)` | `Ensemble(graph, model, replicas=R)` |
| writing into `engine.state` or `engine.age` | `set_initial_state(state, age)` |
| `step()` as one day of SEIR | `EngineConfig(time_step=1.0, batch_steps=1)` |
