# Does Strassen improve two-site DMRG?

This project tests a practical choice in a quantum eigensolver. At each bond, the same four environment and operator tensors act on a sequence of changing Lanczos vectors. We measure whether allowing a fast matrix multiplication inside a contraction changes the best order, the best use of cached tensors, or the time to a target ground-state energy.

[Read the research report](paper/paper.pdf) · [Solver and trace provenance](SOLVER.md) · [Search and replay](REPLAY.md) · [Native kernels](native/) · [Raw results](results/) · [Advisor reviews](REVIEW.md)

## Results

An Ising-trained classical recipe reached the spin-1 Heisenberg energy target **1.269× as fast** as TeNPy's charge-aware combined implementation on one CPU thread (paired 95% interval 1.172–1.386). Against TeNPy's **dense combined** implementation the speedup was **1.065×** [0.956, 1.198], leaving the advantage unresolved. The first experiment compared five methods in eight randomized blocks. The second paired the custom recipe and dense combined control in eight more blocks. All 56 runs on the 100-site problem at bond cap 32 first reached absolute total-energy error 0.0001 at sweep two. The custom plan pays 3.36 seconds once for its Ising search, plus the cost of obtaining the training trace. The solve timings include setup at each new bond. [Five-arm solver experiment](results/heisenberg_full_solve.json) · [Dense combined control](results/heisenberg_dense_combined.json)

The fast-multiplication option did not establish a solver speedup. The best local exception was a **2.2%** improvement at a single one-thread Heisenberg bond at bond dimension 64. In the complete solver, all 2,338 seven-product calls occurred in sweep three. On the same tree and layout, the classical-to-rank-seven time ratio was **0.955** [0.867, 1.054] over all three sweeps and **0.894** [0.811, 0.994] on the active third sweep alone (post hoc). The time-to-energy result supports reusing the classical contraction recipe on this workload. [Bond replay](REPLAY.md) · [Sweep counters](results/heisenberg_usage.json)

## Reproduce a bond

The two archives in [traces/](traces/) come from actual 100-site solves using TeNPy 1.1.1. The Ising trace contains eight trial vectors from twelve applications. The spin-1 Heisenberg trace contains all six. The frozen inputs can be replayed without rerunning DMRG.

```sh
python -m pip install -r requirements.txt
python verify_trace.py traces/ising.npz traces/heisenberg.npz
python native/build.py
python -m unittest discover -v
python replay_plans.py traces/ising.npz --threads 1 --workspace-mib 256 --output ising-replay.json
```

The native build targets x86-64 processors with AVX2 and FMA. Linux builds use a C compiler; Windows builds use Zig. The independent verifier only needs NumPy. For each trace it checks the full saved vector sequence against TeNPy, restricts the operator to a small principal subspace, and checks that matrix using exact rational arithmetic.

## From the literature to a test

The [annotated sources](literature.json) form a small hypergraph. Each source connects topics for which it provides evidence. Running `python literature_search.py` finds the smallest combinations covering tree search, rank seven, environment caching and time to energy. The query joins existing results and exposes competing explanations; an empty direct-match list refers only to these annotated sources.

- Huang, Matthews and van de Geijn supply the fused Strassen tensor kernel used as a reference. Gray and Kourtis supply hypergraph tree search. Miao and Jarvis show why optimizing layout and fused classical kernels is also necessary. [Fused Strassen](https://arxiv.org/abs/1704.03092) · [Hypergraph search](https://quantum-journal.org/papers/q-2021-03-15-410/) · [Global layout optimization](https://doi.org/10.1007/978-3-032-35248-4_1)
- TeNPy's combined two-site operator precomputes environment–operator tensors. We include it and a charge-aware solver in the baseline. The published DMRG benchmark supplies both model parameters and reference energies. [TeNPy TwoSiteH](https://tenpy.readthedocs.io/en/stable/reference/tenpy.algorithms.mps_common.TwoSiteH.html) · [DMRG benchmarking study](https://arxiv.org/abs/2607.28369)

## CUDA replay

[Open the notebook in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dmrg-contractions/colab_replay.ipynb). The notebook records the resolved Git revision and physical device. Choose an A100 or L4 runtime and run its four cells. It creates a downloadable ZIP containing every retained candidate and reference error. The CUDA implementation compares a materialized CuPy rank-seven step over GEMM with conventional CuPy GEMM and a cuTensorNet network with its own optimized path. It uses FP64 throughout.

The [L4](results/gpu/l4/) and [T4](results/gpu/t4/) records reproduce the four rows for these devices in the report. On the L4, the fastest classical schedules took 0.256 ms per Ising vector and 0.346 ms per Heisenberg vector including setup divided by observed reuse. The fastest materialized Strassen schedules took 1.169 and 1.226 ms. On Ising, warmed cuTensorNet took 0.228 ms versus 0.234 ms for warmed classical CuPy. These were device-resident replays using CuPy 14.0.1 and cuQuantum 26.11.0.

The GPU search enumerates the same 57 connected trees plus two reference orientations under a conservative 512 MiB array-storage guard. For a given orientation it uses producer-order layouts, caches every fixed subtree and tries at most one seven-product node. Five trees exceeded the guard. The screen timed 54 classical orientations, 176 fast variants for Ising and 108 for Heisenberg, and one cuTensorNet path per trace. Numerical checks run on all saved vectors. Device-resident timing and input-vector upload/output retrieval timing are separate. The initial transfer of fixed tensors and saved vectors is reported once. cuTensorNet receives its own 512 MiB workspace limit for internal scratch. Its setup includes path search and autotuning. The GPU measurements concern bond replay.

The displayed CuPy screen minima exclude the cost of testing all candidates. The cuTensorNet amortized times include its path search and autotuning, so cross-library first-use speedups cannot be inferred. The raw records also give warmed timings. Run `python summarize_gpu.py results/gpu/t4/ising.json results/gpu/t4/heisenberg.json` to reconstruct a device comparison.
