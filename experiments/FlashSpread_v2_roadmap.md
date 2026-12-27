# FlashSpread 2.0 design roadmap

Written 27 December 2026 against `main` at `db0928d`. Nothing in `flashspread/` has been changed yet. The build order is agreed, provided that the probe (section 9) confirms the gains.

Every number is marked by where it comes from:

- **GH200**: recorded runs in `results/gpu_review_check/`, mainly `NVIDIA-GH200-144G-HBM3e-e1335fd-stepper.json`.
- **checked**: prototypes run on a CPU and compared with an exact event-driven solution that uses the same random draws.
- **estimate**: scaled from the GH200 record. The probe replaces these with measurements.

## 1. Build order

| # | Milestone | Test without a GPU | GH200 measurement and target | Release |
|---|---|---|---|---|
| 0 | Run the probe (section 9). No package change | tiny graphs in Triton's interpreter | cost of each design below | – |
| 1a | Seeding changes only the seeded nodes | seeded runs identical bit for bit to `e1335fd` | `setup_s` halves | 2.0 |
| 1b | All draws in one Triton kernel | kernel equals the PyTorch reference on Triton 3.2 to 3.9 | `setup_s` at most 0.2 ms at 1M nodes, 2 ms at 10M | 2.0 |
| 1c | Initial nodes from a keyed permutation; pin floating-point fusion; freeze the random streams | nodes distinct and uniform; same nodes on CPU and GPU | same results on two Triton versions | 2.0 |
| 2 | One dose per edge, infection times solved exactly, longer default step | gap to the exact solution at most 0.02% of N over about 50 random models | `run(until=80)`: 0.9 ms (10k), 2.4 ms (1M), 23 ms (10M) or better; self-check passes at 10M | 2.0 |
| 3 | Visit nodes in degree order, hubs apart | same results as the present order | 1M hub-heavy at most 4 ms; no loss on regular graphs | 2.0 |
| 4 | `fs.Ensemble`, arrays `[N, R]` | run `r` equals the scalar run with `episode=r` for any R, tile and batch size | at most 0.9 ms per run at 1M nodes, 15 µs at 10k | 2.0 |
| 5 | Shorter SIS/SIR leaps early in an outbreak (section 7) | against exact Gillespie | number of leaps, time per run | 2.0 |
| 6 | Clean-up, documentation, release gate | CI plus a build that runs its own tests | GPU record whose digest matches the tag | 2.0 |
| 7 | Schedules, other holding-time laws, vaccination, isolation | against the exact solution | at most 15% slower than constant `beta` | 2.1 |
| 8 | Layers, SEIRS, exact SIR | against the exact solution | cost relative to SEIR | 2.2 |

Milestones 1c, 2, and 5 change seeded results. All of these belong before 2.0. Milestones 7 and 8 only add features.

## 2. The change that helps every area: solve infection times instead of interpolating

**Today.** Each edge carries four numbers per step (the source's dose at four times). The infection time is interpolated between them. Nodes infected in a step act only from the next step.

**Proposed.** Each step does this:

1. *Commit* (node-local): update the event times of the nodes infected in the previous step and write one number per source, its dose by the end of this step.
2. *Pass 1* (edges): sum that one number per edge. A node whose sum reaches its threshold is infected in this step.
3. *Pass 2* (those nodes only): find the time at which the dose equals the threshold, directly from the sources' event times, by Newton's method kept inside a bracket. A node needs two to three evaluations on average.
4. One step later, every source of that step is known. A node is solved again if the past of one of its sources has changed since. With 2-day steps that is 5% of the nodes per run.

Pass 2 can follow in the same launch as pass 1 or run as a launch of its own over a list of nodes. At the peak, a single 2-day step infects 17% (random regular) to 19% (hub-heavy) of all nodes, and nearly every warp holds one of them. The probe measures both variants there.

**Accuracy** (checked):

| Scheme | Gap in the infectious curve | Nodes whose infection time is off by more than 0.01 day | Mean error |
|---|---:|---:|---:|
| today, 1-day steps | 0.105% of N | 42% | 30 min |
| new, 1-day steps | 0.001% | 0% | 0.5 s |
| new, 2-day steps | 0.001% | 0.004% | 0.6 s |
| new, 4-day steps | 0.121% | 6.7% | 25 min |

Quick-start SEIR model, 100,000 nodes, degree 8, averages over ten epidemics. Over 48 random models and graphs (12 of them hub-heavy) the worst gap falls from 0.238% to 0.012% of N, which is 2 nodes of 16,384, with half as many steps in the median case (range 0.25 to 1.0). Every run infected exactly the same nodes as the exact solution.

**Sums that do not depend on their order.** Each dose is rounded to a multiple of 2⁻¹⁸, about one second of transmission at `beta=0.25`. Sums of such multiples are exact in fp32 up to 64, and no threshold exceeds 37. Every traversal, node order, and ensemble size therefore gives the same bits. The cost is one addition per source, or per edge on weighted graphs. The table includes this rounding.

**The step rule gets simpler.** The remaining error comes only from nodes that are infected and become infectious within the same step or two. Take the 15% quantile of the latent period, rounded down to a power of two. That is 2 days for the quick-start model.

**A check that needs no reference simulator.** Solve every infection time once more from the final event times of its sources. If nothing moves, the run is the exact solution for its draws. In tests it ranked the schemes above in the right order, and it works at 10M nodes, where no exact simulator can go.

## 3. Setup

**Finding.** Setup is launch overhead, not random numbers. `reset()` and `seed_infection()` together issue 243 small GPU operations and two synchronizations. At 1M nodes that is 12.7 µs per operation; the draws themselves cost about 0.8 ns per node.

**Do**

1. *Stop redrawing in `seed_infection`.* After `reset()`, the second draw reproduces the first bit for bit (checked for both transmission modes and for seeding into E, I, and R). Only the seeded nodes' event times need to change. Seeding during a run should also leave all other nodes alone.
2. *One Triton kernel for all draws.* A prototype reproduces today's draws exactly for 196,608 values on Triton 3.2.0, 3.3.1, 3.7.1, and 3.9.0, in Triton's interpreter. On a GPU, expect at most a rare difference in the last bit.
3. *Choose initial nodes with a keyed permutation* instead of `randperm`. It needs no synchronization, costs O(k), and gives the same nodes on CPU and GPU. Ensembles need it, because one `torch.Generator` per run means a host loop. It changes which nodes a given seed infects.

**Skip:** lazily evaluated `infectious_at`. With a fast kernel the public arrays are simply valid right after seeding.

**What could go wrong.** Every random number must depend only on seed, episode, node, and purpose: never on `time_step`, call order, or block size. Two traps:

- Triton 3.10 will turn off fused multiply-add by default (3.9 already warns). The age-dependent dose kernel compiles differently with and without it, so an upgrade could change the last bits of seeded results. Pass `enable_fp_fusion` explicitly; 3.2 to 3.9 all accept it.
- Triton passes Python floats as fp32. Pass the log-normal parameters in a small fp64 tensor.

**Next in line after this:** engine construction, which parameter sweeps pay every time. Reading `beta` and the laws from a small device tensor makes a captured window reusable, and is also what schedules need. Record `construct_s` from now on.

## 4. Ensembles

**Layout: `[N, R]` with one fp32 dose per node and run.** Thirty-two runs fill one 128-byte line.

| Option | Bytes per edge and run | Verdict |
|---|---:|---|
| `[N, R]`, one dose | 4 | recommended |
| `[N, 4, R]` | 16 | unnecessary once times are solved |
| stream event times, no dose array | 8 | about equal at degree 8, worse above; puts model-specific math on every edge |

- **Sharing** (checked, 1-day steps, 1% seeded): one run alone passes over the edges 16.4 times in 80 days. A tile of 32 runs passes 25.7 times, or 0.8 per run, with 64% of lanes in use. With 0.01% seeded it is 1.35 per run.
- **Memory:** about 20 bytes per node and run (three event times, threshold, dose). That is 1.3 GB for 1M × 64 and 13 GB for 10M × 64. Run large R in batches of 32 to 64, so R has no memory limit.
- **Speed** (estimate): 0.6 to 0.8 ms per run at 1M nodes, against 6.15 ms now including setup. At 10,000 nodes about 10 µs, against 4.7 ms.

**API**

```python
runs = fs.Ensemble(graph, model, replicas=256, seed=0, config=config)
result = runs.seed_infection(100).run(until=80, record_every=1.0)
result.times      # [T]
result.counts     # [R, T, 4], exact at any time, as counts_at is today
result[3]         # an ordinary Trajectory, equal to the scalar run with episode=3
```

`Simulator` and `Trajectory` stay scalar. `create_ensemble_engine` keeps the adaptive engines.

**Paired comparisons come for free.** Two ensembles with the same seed share all thresholds and holding times. In a test with 10,000 nodes, estimating the effect of a policy then took 7 to 69 times fewer runs than with independent draws, depending on the outcome measured. This is worth documenting in 2.0.

**Skip in 2.0:** per-run parameters. Design the keys and the parameter tensor for them now, add them in 2.1 for calibration.

**What could go wrong**

- Run `r` must equal the scalar run with `episode=r`, whatever R, tile, or batch size. Rounded doses (section 2) make that possible bit for bit. The probe compares runs 0, 1, and 31 of 32 with single runs.
- `node * R` exceeds int32 from 10M × 215. Use 64-bit offsets.

## 5. Kernels

**Where the time goes** (checked on 1M-node epidemics)

| | Random regular | Hub-heavy (BA, m=4) |
|---|---:|---:|
| Edge reads that find a source with no dose | 94% | 91% |
| Edge reads that find a finished source | 1% | 3% |
| Lane slots per useful edge read, present traversal | 1.8 | 7.4 |
| The same, nodes sorted by degree | 1.8 | 2.7 |

**Do, in this order**

1. *One dose per edge plus solving* (section 2). At 10M nodes the dose array shrinks from 160 to 40 MB and fits in the 60 MB L2 cache. At 1M it fits already, and a read costs one 32-byte sector whether that holds one dose or four, so the gain there comes from half as many steps. Estimates for `run(until=80)`: 1.26 → 0.8 to 0.9 ms (10k), 3.06 → 1.7 to 2.4 ms (1M), 44.6 → 15 to 23 ms (10M).
2. *Degree order with hubs apart*, for hub-heavy graphs only. The time is lost to idle lanes: 8 nodes × 32 lanes leaves all but one slot in 7.4 empty. With the new step, the estimate is 14.8 → 2.3 to 3.8 ms. The order can come from an index list or from permuting the CSR once; the probe times both. The Barabási–Albert generator gives the hubs the lowest ids, which is almost an order by degree already, so a network with arbitrary ids should gain more. The probe includes a shuffled copy.
3. *A bitmap of the sources that have a dose.* With 2-day steps, only 8% (random regular) to 12% (hub-heavy) of the edge reads find one. One bit per source fits in the 256 KB L1 cache of each SM up to about 2M nodes, so most reads would not leave it. From there to about 15M nodes the bit costs as much to read as the dose. Beyond that, the doses no longer fit in L2 and the bitmap pays again.
4. *Read several edges per node and iteration* on regular graphs. The probe compares one with eight.
5. *Stop when nobody is exposed or infectious.* Cheap, and long horizons stop paying for an epidemic that is over.

**Skip**

- *Merge traversal.* The adaptive engine has one, and its steps are still 3.5 times slower on the hub-heavy graph than on the regular one (155 against 44 µs), against 4.8 times for fixed steps. It would recover at most about 1.4×, and its atomic fp32 additions make results depend on timing.
- *fp16 doses and delta updates.* Only 1 to 3% of reads find a finished source, so there is little to skip.
- *Automatic reordering.* Random regular and BA graphs have no locality to recover.

**Worth offering as an explicit choice:** `graph.reordered()` for spatial or community networks whose ids are scrambled. Distinct 128-byte lines per edge read fall from 0.92 to 0.02 on a spatial network and to 0.34 with communities (checked, 200,000 nodes).

**What could go wrong**

- The sum that detects an infection and the solve that dates it must compute the same dose with the same arithmetic. Otherwise a node can cross in one and not in the other.
- No program may read what another program of the same launch writes. The edge kernel therefore writes only `infected_at`; the next node-local launch commits the rest.
- Reordering must key draws by the original node id and return results in the original order.
- The nodes infected in the last step of a run need their second look before results are read. `run(40)` followed by `run(80)` must still give the same bits as `run(80)`.

## 6. Model features

**A feature fits if the hazard on a node is its own factor times a sum over neighbors of (edge weight × schedule of that layer × the source's infectiousness at its age).** Everything model-specific then stays node-local, and the edge kernel still sums one number per edge.

| Feature | How it enters | Gap to the exact solution (checked) |
|---|---|---|
| `beta(t)`: lockdown, weekly rhythm | dose = B(min(t, R)) − B(I), with B the running integral of `beta`, read from a table | 0.10 to 0.11% of N (present scheme, 1-day steps) |
| Leaky vaccine at time v | rescale what is left of the threshold | 0.07% |
| All-or-nothing vaccine | threshold becomes infinite | 0.04% |
| Isolation, treatment | end the infectious period earlier | not tested; node-local |
| Weibull, gamma, Erlang, or empirical periods | only the draw changes: invert the survival function | 0.12% (Erlang), 0.20% (exponential) |
| Different susceptibility or infectiousness per node | scale the threshold or the dose | not tested; node-local |
| Layers with separate `beta_l(t)`, and SEIRS | layer id per edge; past dose kept per source; new threshold when immunity ends | 0.005% of N, one node of 20,000 (new scheme, 2-day steps) |
| SIR | repeat each step until nothing changes | 0.004% with 1-day steps, 3.2 passes per step |

The layers and SEIRS row is one test: households plus work, separate weekday patterns, a 50-day workplace lockdown, 400 days, 4.4 infections per person.

**Build order:** schedules first, then holding-time laws and vaccination, then layers and SEIRS, then SIR.

**Where fixed steps break down**

- *No latent period.* With 1-day steps the present scheme is off by 39% of N for SIR. It needs repeated passes within a step.
- *Nonlinear contagion*, such as needing two infected neighbors. The dose is then not a sum over sources.
- *Progression that depends on neighbors*, and arbitrary Python hazard hooks.

Adaptive steps stay the method for these. Policies that react to prevalence do work with fixed steps, at step boundaries.

**What could go wrong.** Doses are recomputed from each source's onset, so past entries of a schedule must never change. Editing them would silently rewrite history.

## 7. Found on the way: SIS and SIR leaps are too long early in an outbreak

The Markovian engine limits events per leap to 1% of all nodes, not of the infected ones. Rates are frozen during a leap. In one run with 10 infected among 1,000 nodes, the first four leaps took them to 17, 20, 24, and 40, so the epidemic starts late.

On an Erdős–Rényi graph with 1,000 nodes, mean degree 8, `beta=0.25`, recovery rate 0.15, and default tolerances, the mean curve is 6.8% (SIR) and 8.1% (SIS) of N below the exact mean around t = 3. With the sampling of `experiments/validate_sis_sir_flashspread.py`, the mean lies outside the exact 25–75% band at 5 (SIR) and 8 (SIS) of 101 sample times, all during the rise.

Limiting each leap to 5% of the infected count cuts the gap to 0.7% for both models, with 40% more leaps for SIR and 3% more for SIS. The mean is then inside the band at 100 (SIR) and 101 (SIS) of 101 times. A quarter of the default tolerances (`theta=0.0025`, `max_prob=0.025`) also works: the mean was inside at all 25 times I checked, up to t = 12.

## 8. Packaging and release

**Do**

1. *Tag `db0928d` before pruning.* `jocs-submission` points to a commit from April. 56 files under `experiments/`, `slurm/`, and `results/` were added later, including the acceptance matrix, and are not in that tag.
2. *Prune* to what is current: 6 of 41 files in `experiments/`, 3 of 46 in `slurm/`, and `results/acceptance` plus `results/gpu_review_check`.
3. *Remove or deprecate* the paths that 2.0 replaces: legacy engine keywords (they silently select adaptive steps), `renewal_tunable`, `OptimizationConfig`, and the older renewal engine classes.
4. *README:* add setup time and the total to the timing table; say that the acceptance cases use a circulant and that a random regular graph took 1.2 to 3.1 times as long per step in the adaptive engine; describe paired comparisons; add migration notes.
5. *Dependencies:* two tests fail on PyTorch 2.0.1. Raise the minimum version or fix them. Add Python 3.13 to CI.
6. *Source package:* it ships test files that cannot run, because `experiments/` and a test helper are missing. Leave the tests out or include what they need.
7. *Add* a changelog, `CITATION.cff`, and `py.typed`.

**Gate for the release.** Publishing currently requires only the CPU tests. Require a GPU record as well: a JSON file with all GPU tests passing, the accuracy and self-check results, and a digest of `flashspread/` that must match the tagged source.

**What could go wrong.** After 2.0, a seed is a promise. Any change to streams, step rule, or fusion settings must land before it.

**Skip:** the documentation website and a compatibility layer for 1.0 results. GitHub shows no release, so the publishing workflow has never shipped 1.0, and the tags preserve the old behavior.

## 9. Probe script

`experiments/gpu_probe_v2.py` imports the package and changes nothing in it. Each design is a complete run of the new step, captured in CUDA Graphs with fixed grids. Nothing is read back to the host before the final counts. It measures:

- pass 2 in the same launch as pass 1 and as a launch of its own, with every step frozen and timed separately, including the peak;
- one or eight edges at a time, with and without the bitmap;
- hub-heavy graphs in their natural order, through an index list, and with a permuted CSR, together with the one-time cost of sorting and permuting and the number of runs that pays for it;
- setup with all draws in one kernel, and how many draws differ from today's;
- ensembles of 32 runs.

Random numbers belong to the original node ids, so all designs must agree in every bit. The script counts the nodes where they do not. The targets in section 1 are the criteria for going ahead.

Without a GPU (checked): in Triton's interpreter, versions 3.8.0 and 3.9.0, every design gives the same bits as the prototype behind the table in section 2, and all 34 kernel variants compile for the GH200's GPU. The script has not run on a GPU yet.

```bash
python experiments/gpu_probe_v2.py --out probe.json
```
