# The price of fewer products

**Read `research.pdf` for the paper.** This project starts with Strassen's seven products and asks which improvements survive when one pays for linear combinations, workspace, roundoff, and tensor layout. It includes the six base identities, their integer certificates, two implementations, the numerical experiments, raw trials, and editable paper sources.

## Three results to inspect

1. Section “An exact ordering problem” proves how to order three rotations of an eleven-product rectangular scheme to minimize linear additions. On an equal-sided problem with equal weights the six orders of one of each rotation tie. On other shapes the preferred order changes. `ordering.py` compares the dynamic program to exhaustive enumeration.
2. Section “Which large numbers reach a small output?” gives a path-based criterion for covariance under binary row and column scaling. Among the tied orders, some route two powers of the scale ratio into a small answer and others route only one. The secondary wide-matrix experiment trades 720 additions for the smaller exponent. Its inputs and selections are in `constrained_order.py`.
3. Section “From arithmetic counts to measured time” measures what the compiled kernel saves. At a square side of 3072 the prepared two-level Strassen schedule beat its own direct single-thread DGEMM comparator in nine of nine rounds. A source rebuild replicated the square speedup in seven fresh rounds. For a selected rectangular pair, the independent comparison did not resolve the difference seen in the first run (median CBA/ACB 1.00006 across 23 pairs). The four-way contraction experiment adds layout conversion and an independent direct tensor reference.

## Portable algebra and accuracy experiments

The captured software environment used Python 3.12.10. Create an environment with `python -m venv .venv`, activate it, and run these commands from the extracted project directory.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python schemes.py
python ordering.py --out rerun
python accuracy_study.py --out rerun
python amplitude.py --out rerun
python constrained_order.py --out rerun
python figures.py --results rerun
```

The first program after the tests checks every element of each base multiplication tensor over the integers. `ordering.py` computes large integer counts without allocating the associated matrices. The three accuracy experiments use exact products of the stored inputs. They request one BLAS thread. A different leaf kernel can change floating-point results. `figures.py` draws the two numerical figures from saved trials and generates the scalar-operation figure from the cost model.

## Compiled implementation and tensor experiments

The native implementation uses C11 and contiguous binary64 matrices with an OpenBLAS CBLAS symbol. See [native build and measurement instructions](native/README.md) for Windows and Unix commands. The measured build used Windows x86-64, Zig 0.13.0 and AVX2. On that configuration, after installing the three Python packages above, run

```sh
python -m pip install ziglang==0.13.0
python native/build.py --avx2
python systems_check.py
python bench.py --cpu 0 --rounds 9 --output rerun
python systems_figure.py --dir rerun
python replicate_timing.py --cpu 0 --out rerun
python benchmark_contract.py --native --rounds 9 --output rerun
```

For a quick timing check use `python bench.py --cases reference --rounds 3 --output smoke`. Use a permitted CPU identifier on the local machine. The full run includes a 3072-square case and benefits from several hundred MiB of available memory. Run performance experiments one at a time. `systems_check.py` writes its validation summary to `results/timings_checks.json`. Other commands above place new measurements under `rerun/`. The portable tensor contraction and its scalar oracle can be exercised without a compiler with `python -m unittest test_contract` and `python benchmark_contract.py --output rerun`.

## Try a mixed word

```python
import numpy as np
from kernel import multiply
from model import word_cost, optimal_rotations
from scale_support import scale_intervals

shape = (24, 24, 96)  # rows, shared dimension, columns
print(optimal_rotations("ABC", shape))  # lexicographic tie break
rows = (np.arange(24) >= 12).astype(int)
cols = (np.arange(96) >= 48).astype(int)
for word in ("ABC", "BAC"):
    _, upper = scale_intervals(word, rows, cols)
    print(word, sum(word_cost(word, shape).linear), upper.max())
# ABC 55452 2
# BAC 56172 1
rng = np.random.default_rng(8101)
a = np.ldexp(rng.uniform(-1, 1, (24, 24)), 12 * rows[:, None])
b = np.ldexp(rng.uniform(-1, 1, (24, 96)), 12 * cols[None, :])
product = multiply(a, b, "BAC")
```

Words run outermost level first. S is Strassen, L is Smirnov's 23-product formula, K is the classical eight-product control, and A, B, C split the three axes by (2,2,3), (2,3,2), (3,2,2). The empty word calls GEMM. The portable evaluator supports rectangular strided float32 and float64 inputs, promotes mixed precision, and pads once to the required multiples. The scale certificate is implemented for unpadded divisible shapes. Positive exponent spread indicates a potential path of amplification. Exact-range and fixed-schedule assumptions are given with the propositions.

## Map from the paper to the evidence

| Result | Files in `results/` |
| --- | --- |
| Exact order optimization | `ordering_extrema.csv`, `ordering_components.csv`, `ordering_checks.json` |
| Main two-precision error study | `accuracy_trials.csv`, `accuracy_summary.csv`, `accuracy_spatial.csv`, `path_envelopes.csv` |
| Independent binary64 amplitude sweep | `amplitude_trials.csv`, `amplitude_slopes.csv` |
| Wide-matrix constrained order | `constrained_orders.csv`, `constrained_trials.csv` |
| Prepared native multiplication | `timings_raw.csv`, `timings_summary.csv`, `timings_pairs.csv`, `timings_checks.json`, `timings_environment.json` |
| Independent source-rebuild replication, two methods per case | `replication_wide.csv`, `replication_large.csv`. Values are milliseconds per call, one row per randomized paired round. |
| Four-way contraction and layouts | `contract_trials.csv`, `contract_summary.csv`, `contract_metadata.json` |

Accuracy columns named `eta` use the maximum of the absolute componentwise error divided entry by entry by the absolute dot-term sum. Per-seed products are the units of replication. Timing speedups compare paired observations within a round. The manuscript identifies the direction of each ratio. Bytes labeled `arena` count reserved scratch in the C implementation and exclude internal BLAS allocations. Seeds, layouts, and baseline definitions appear with each experiment.

The paper builds with `tectonic research.tex`, or with two passes of `xelatex research.tex` using the included PNGs. The PDF presents the recorded run. Installing TeX is optional for the computations.

The starting project was [Xiaoyan He's May 2023 study](https://github.com/XiaoyanHe0713/strassen_algorithm/tree/ec69f95db084cc531632e5dbce980f0ece6941d8). Coefficient provenance, licenses, and pinned upstream hashes are in [data/SOURCES.md](data/SOURCES.md). The paper identifies the published ingredients, the model-specific derivations, and the machine-dependent measurements.
