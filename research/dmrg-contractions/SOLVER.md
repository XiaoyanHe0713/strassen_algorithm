# DMRG traces and solver controls

The two archives in [traces/](traces/) come from open, 100-site systems. The Ising chain has a critical transverse field equal to its exchange coupling. The spin-1 chain has antiferromagnetic isotropic exchange. Both Hamiltonians and reference energies follow the [DMRG benchmark](https://arxiv.org/html/2607.28369v1). These runs use two-site updates, real binary64 arithmetic, fixed product-state initialization and TeNPy's Lanczos solver.

## Generate the traces

Run these commands in this directory with `physics-tenpy==1.1.1`, NumPy, SciPy and threadpoolctl available. The output paths below write to a fresh directory so the archived results can be compared. Package and BLAS versions for the original runs appear in [results/](results/).

```sh
python solver.py ising --chi 64 --sweeps 5 --trace-sweep 3 --trace fresh/ising --output fresh/ising_capture.json
python solver.py heisenberg --chi 64 --sweeps 5 --trace-sweep 3 --trace fresh/heisenberg --output fresh/heisenberg_capture.json
```

On the fourth sweep the observer records one right-moving optimization starting at site 49 (zero-based). The inputs are the four fixed tensors and the first eight Lanczos operator calls, or all calls when the solve needs fewer. Each stored output was produced by TeNPy's original operator. The sidecar records the total number of calls, which can exceed the number of vectors in the archive. It also records the dimensions and strides of the exported dense inputs. TeNPy uses labelled tensors internally. The replay uses C-contiguous arrays with the published index order.

| Trace | Input bond dimensions | MPO bond dimension | Local physical dimension | Calls saved / observed |
| --- | --- | --- | --- | --- |
| Ising | 64 × 64 | 3 | 2 | 8 / 12 |
| Spin-1 Heisenberg | 64 × 64 | 5 | 3 | 6 / 6 |

A small local problem is checked against TeNPy's explicitly assembled effective matrix before capturing the much larger central bond. Every saved vector is checked against a second, dense, four-contraction path. The local Ritz residual is computed separately using the returned eigenvector. The five-sweep expectations were −126.9618767396798 and −138.9400855700766 for Ising and Heisenberg, respectively. The trace-generation timings include capture overhead and may overlap with the other trace-generation run.

## Measure a complete solve

The CPU controls use 100 sites, a bond cap of 32, exactly three sweeps, one BLAS thread and the same starting product state in every arm. Each model runs the uncombined and combined TeNPy operators with explicit symmetry disabled and enabled. For Ising the symmetry is parity; for spin-1 Heisenberg it is total spin projection. For example:

```sh
python solver.py ising --chi 32 --sweeps 3 --output fresh/ising_plain.json
python solver.py ising --chi 32 --sweeps 3 --combine --output fresh/ising_combined.json
python solver.py ising --chi 32 --sweeps 3 --symmetry --output fresh/ising_charge.json
python solver.py ising --chi 32 --sweeps 3 --symmetry --combine --output fresh/ising_charge_combined.json
```

Use `heisenberg` in the same four commands for the other chain. Timings start at engine construction, after creating the Hamiltonian and initial state. Each sweep checkpoint includes evaluating the normalized matrix-product state's energy. The threshold table records the first observed checkpoint within each absolute total-energy tolerance, with JSON `null` for a missed target. The final expectation value is computed again after solver cleanup. One observation per control supports a feasibility comparison. Paired repeats are needed for an end-to-end speedup claim.

The table reports time in seconds to the first sweep checkpoint with absolute total-energy error at most 0.0001. Every arm reached this target. The [raw control files](results/) include full three-sweep times and the other recorded targets. In this run the final absolute errors were within 4.36 × 10⁻⁹ for Ising and 4.36 × 10⁻⁵ for Heisenberg.

| TeNPy control | Critical Ising | Spin-1 Heisenberg |
| --- | ---: | ---: |
| Dense, uncombined | 3.616 | 5.196 |
| Dense, combined | 2.820 | 4.285 |
| Conserved charges, uncombined | 4.292 | 8.000 |
| Conserved charges, combined | 2.554 | 3.853 |

For whole-solver experiments, `solver.run(..., plan_factory=factory)` integrates a dense operator into TeNPy's Lanczos loop. The factory receives the four fixed tensors, the current guess and the previous call count for this shape (eight for a new shape). It returns an object with `apply(theta)`, or `None` to run TeNPy's ordinary operator. An optional `factory.accepts(shape)` check avoids extracting tensors when the policy already knows it will fall back. This interface includes export, preparation, output conversion and application in the timed solve.

## Transfer an Ising recipe to the Heisenberg solver

After building the native rank-seven backend as described in [the replay guide](REPLAY.md), run:

```sh
python sweep_benchmark.py --repeats 8 --output fresh/heisenberg_full_solve.json
```

This experiment freezes the one-thread [Ising joint plan](results/ising_plans_t1.json) and [forced rank-seven plan](results/ising_forced_t1.json), then applies their tree, axis groupings and cache decisions to every Heisenberg bond. The GEMM extents and possible contiguous views follow the actual bond dimensions and array strides. An odd or undersized GEMM uses the classical kernel. A third arm executes the forced tree with classical kernels throughout. Two TeNPy arms evaluate the dense uncombined and charge-conserving combined operators. All runs include solver and conversion costs, one thread, the same initial state and three sweeps at a bond cap of 32. Only the static recipe is carried over from the Ising calibration; numerical intermediates are rebuilt for each bond.

Each block runs the five methods in a seeded random order. Time to the first sweep reaching absolute total-energy error 0.0001 is the primary response. The ratio is baseline time divided by candidate time within the same block. The summary gives its geometric mean and a percentile interval from 20,000 paired bootstrap resamples. Counters distinguish prepared bonds from those where a rank-seven kernel was actually invoked, and record the number of dynamic rank-seven products. The [raw file](results/heisenberg_full_solve.json) includes all sweep trajectories, method order, energy errors, counters and frozen-plan hashes.

The recipes were fitted on Ising. The earlier Heisenberg single-bond replay had been inspected when the whole-solver follow-up was chosen, so the solver comparison is exploratory. Fixed-three-sweep time is a secondary endpoint. Run `python sweep_benchmark.py --usage-only --output fresh/heisenberg_usage.json` to see when rank-seven calls occur relative to the energy checkpoints.

A further control holds the dense state representation fixed and compares TeNPy's combined implementation directly with the transferred classical recipe. Run `python sweep_benchmark.py --dense-combined-check --repeats 8 --output fresh/heisenberg_dense_combined.json`. These 16 solves form their own randomized experiment. All reached the target at sweep two. The within-block geometric mean speedup for the custom recipe was 1.065 [0.956, 1.198] to the target and 1.097 [0.986, 1.234] over three sweeps. The comparison with dense combined TeNPy leaves the speed advantage unresolved. [Raw dense combined comparison](results/heisenberg_dense_combined.json)

The solver timings use frozen recipes. Before the first transfer, the recorded Ising enumeration, calibration and joint selection took 0.085, 0.726 and 2.550 seconds, respectively, for a total of 3.361 seconds. Trace generation is a separate expense. The additional one-time search for the forced recipe was not timed in its original record. Per-bond shape specialization, tensor export, layout conversion, preparation and counting of kernel invocations are included in each custom-arm solve.

### Measured transfer

All 40 solves met the energy target at the second sweep. Against the charge-conserving combined TeNPy operator, the joint recipe took less time to reach it in the eight-block comparison. The joint planner selected classical GEMM throughout.

| Time ratio, geometric mean across matched blocks | Time to energy target (95% interval) | Time for all three sweeps (95% interval) |
| --- | ---: | ---: |
| Charge-conserving combined TeNPy / joint classical recipe | 1.269 [1.172, 1.386] | 1.162 [1.060, 1.273] |
| Same TeNPy / forced-tree classical recipe | 1.254 [1.176, 1.339] | 1.158 [1.089, 1.238] |
| Same TeNPy / forced rank-seven recipe | 1.251 [1.171, 1.337] | 1.106 [1.031, 1.183] |
| Same forced tree, classical / rank-seven recipe | 0.998 [0.901, 1.106] | 0.955 [0.867, 1.054] |

The [per-sweep call audit](results/heisenberg_usage.json) explains the target-time comparison. In sweeps one and two the kernel dimensions made rank seven ineligible on every bond. All 2,338 rank-seven matvecs occurred in sweep three at 182 bonds. A post hoc comparison isolates this active sweep by subtracting the second checkpoint time from the third in each run. On the same tree, classical time divided by forced rank-seven time was 0.894 [0.811, 0.994]. The rank-seven arm thus took about 12% longer on this sweep. The largest absolute final total-energy error over all runs was 4.354 × 10⁻⁵.
