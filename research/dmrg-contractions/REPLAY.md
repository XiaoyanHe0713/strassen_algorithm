# Replaying the five-tensor contraction

The real FP64 inputs have labels `L(axb), W0(xyip), W1(yzjq), R(czd), theta(bpqc)`. The output order is `aijd`. Each summation index occurs twice. The planner joins two nodes only when they share an index and counts an exchange of children as the same mathematical tree. There are 57 trees. GEMM orientation is a separate execution choice.

The trace archives store the four constant operands and a stack of trial vectors with the corresponding TeNPy answers. To reproduce a one-thread run, first build the fused kernel according to its native build instructions, then run the following commands from this directory.

```sh
python test_planner.py -v
python replay_plans.py traces/ising.npz --threads 1 --output local-ising-t1.json
python replay_plans.py traces/heisenberg.npz --threads 1 --output local-heisenberg-t1.json
```

Repeat with `--threads 4` for the four-thread results. For any captured bond the per-solve reuse count defaults to `matvec_count` in its metadata; `--reuse` overrides it. Each replay repeats the saved sequence to reach that count. The benchmark matrix operations run in a NumPy BLAS thread limit matching the native kernel thread limit. Only one benchmark process should run at once.

## Search space and cost

Every internal node tries both GEMM orientations. The contraction axes may follow either operand's physical label sequence, and the free axes retain their producer order. These choices determine which layouts require a copy. A dense transpose can be passed to classical BLAS in Fortran order. The fast kernel takes contiguous matrices. The executor performs and accounts for other permutations explicitly.

For each tree and layout the search compares recomputation, caching any disjoint subset of constant subtrees, and prepacking individual constant GEMM operands. Parent and child outputs on the same static branch need not both be stored. Constants and packed arrays belong to one bond. Replacing any constant operand requires building a new prepared plan. The memory guard counts transient layout copies, native rank-seven panels, computed outputs and persistent arrays, including canonicalization of the final result. Input, Python bookkeeping, allocation overhead and BLAS-private storage are outside this cap.

Planning enumerates the candidate schedules under the byte cap. An initial cost model uses a 256-square GEMM timing and a streaming transpose measurement. Candidate trees within a factor three of the predicted best bond cost nominate up to eight distinct recipes apiece for kernel calibration. The default budget covers up to 128 distinct matrix shape/layout combinations. The score of an unmeasured classical shape uses the initial rate; an unmeasured rank-seven shape is ineligible. Calibration uses a separate deterministic set of random operands, checks rank-seven against BLAS and records measured times. These bounds and layout restrictions make the measured performance search heuristic even though the tree enumeration is exact.

The classical arm optimizes the modeled cost of the whole bond. The local arm fixes that mathematical tree and reoptimizes its layouts, caches and kernels. The joint arm also reconsiders the tree. All three have access to the same classical calibration, memory cap and actual reuse count. Equal predicted times favor smaller workspaces; otherwise enumeration order breaks ties. If the three arms select an identical plan, a difference among their measured medians is timing variation. Each reported bond time includes setup, packing and applying the sequence. Search and calibration costs are separately reported for one-shot or amortized comparisons. The matched-round order is randomized, and raw observations and the selected steps are archived in JSON.

The public API is `select_plan(operands, reuse, workspace_bytes, allow_rank7=False, costs=None)` followed by `PreparedPlan(plan, operands, workspace_bytes).apply(theta)`. To permit rank-seven selections, pass the `Costs` returned by `replay_plans.make_profile`. A trial array must match the captured dimensions, dtype and physical storage order. The plan's node masks are bitsets over the leaves in the order listed above.

For a direct kernel-substitution diagnostic, run
`python force_rank7.py local-ising-t1.json --output local-ising-forced-t1.json`.
The script restores the original calibration and requires at least one rank-seven contraction on the changing trial vector. It benchmarks this plan against the unrestricted classical winner and a classical plan with the same tree, layouts and cached subtrees as the forced plan. The last control reoptimizes its packing of constant operands. This diagnostic times actual rank-seven executions even when all unrestricted decisions choose classical kernels.

## Captured CPU replays

At a 256 MiB cap, 52 of the 57 trees had a feasible realization on both captured bonds. Of 4,640 combinations of tree, layout and cached subtrees, 4,010 fit before the kernel and prepacking choices. In all four unrestricted replays, the classical, local and joint arms selected exactly the same plan. At one thread each cached the two local operator tensors contracted together. At four threads each cached the left and right environment–operator contractions instead.

The diagnostic below gives classical time divided by forced-rank-seven time. Each entry is the geometric mean of 17 within-round ratios at the captured bond, with its paired bootstrap interval. Both controls and the forced plan run on the same saved vectors with the same reuse count. The code uses 10,000 bootstrap resamples per interval. Single-session intervals characterize trial variability on this machine.

| Bond | BLAS threads | Classical winner / forced rank seven | Matched tree and layout / forced rank seven |
| --- | ---: | ---: | ---: |
| Ising | 1 | 0.918 [0.876, 0.956] | 0.934 [0.904, 0.964] |
| Ising | 4 | 0.685 [0.640, 0.733] | 0.693 [0.632, 0.760] |
| Heisenberg | 1 | 1.022 [1.003, 1.044] | 1.031 [1.007, 1.058] |
| Heisenberg | 4 | 0.917 [0.882, 0.957] | 0.920 [0.874, 0.972] |

On the one-thread Heisenberg bond the measured mixed plan gained about 2.2% against the predicted classical winner. This exception illustrates the residual error in local kernel cost prediction. The other three forced replays were slower. The largest relative norm error in these four mixed plans was below 9 × 10⁻¹⁶. These measurements cover one central bond from each model. The solver's energy and timing evidence are separate.

## First application of a frozen recipe

In a fresh process, run `python first_apply.py traces/ising.npz results/ising_plans_t1.json`. The timer begins after imports and loading the trace and ends when the first result is available. A separate instrumented execution records the peak of new Python and NumPy allocations. The memory measurement excludes inputs and BLAS-private storage.

| Trace | Threads | First result (ms) | Planned arrays (MiB) | Traced allocations (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Ising | 1 | 0.831 | 1.13 | 1.14 |
| Ising | 4 | 1.129 | 2.00 | 2.01 |
| Heisenberg | 1 | 2.937 | 4.25 | 4.26 |
| Heisenberg | 4 | 3.390 | 7.31 | 7.32 |
