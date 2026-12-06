# When scaling can save Strassen's seven products

Read **paper.pdf** for the proofs and experiments. The main theorem is in Section 5. It constructs a row/column permutation and diagonal scaling for each dense, nonzero scalar 2-by-2 input pair. It bounds the error of the seven-product core entrywise by a constant times the classical absolute dot products. An exponent-only implementation uses comparisons and integer exponent arithmetic to choose the coordinates.

## Try the counterexample

Use Python 3.12 in an environment with the dependencies in `requirements.txt`. The recorded run used CPython 3.12.10, Windows x64, NumPy 2.5.4, and NumPy's OpenBLAS 0.3.34.106.0. From this directory:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
```

```python
import numpy as np
from kernel import multiply
from exponent_gauge import multiply_exponent_gauged
from certificate import peak, error_bounds

z = 2.0**-60
a = np.array([[1., z], [z, 1.]])
print(multiply(a, a, "S")[0, 1])                # 0.0
print(multiply_exponent_gauged(a, a)[0, 1])      # 2**-59
print(peak(a, a, "S") - peak(a, a, ""))         # [[0, 60], [60, 0]] in bits
print(error_bounds(a, a, "S")[0, 1])            # rigorous absolute upper bound
```

The scalar selectors require equally typed binary32 or binary64 operands with normal, nonzero entries and arithmetic within the normal range, permitting exact zero results. The selector computes all four entries. Its bound concerns absolute error relative to the classical sum of magnitudes. When the true dot product nearly cancels, its classical relative condition number can be large. The scalar theorem does not extend directly to blocks, and no performance advantage is claimed.

## Reproduce the paper

Run the commands from the directory containing this README. Each experiment writes under `results/`. Rerun in an extracted copy to keep the supplied results for comparison. The archived frozen-input replay works offline after installing dependencies.

| Command | Output or check |
| --- | --- |
| `python schemes.py` | Checks every coefficient of each signed multiplication identity with integers. |
| `python controls.py` | Nine wide pairs, all six orders plus GEMM, exact errors before and after scaling, and Ballard examples. |
| `python separation.py` | Binary32 and binary64 sweep across the rounding threshold and fifteen inner gauges. |
| `python gauge_lp.py` | All 256 binary exponent mask pairs plus 64 seeded pairs, independently solved fixed-route linear programs. |
| `python scalar_study.py` | 512 dense signed scalar pairs, exact errors of ten methods, exact path-ratio checks for both dyadic selectors. |
| `python figure.py` | Empirical exceedance figure from the scalar data. |
| `python pipeline_baseline.py` | Baselines on all twenty frozen LU products and Schur updates, with structural zeros measured separately. |
| `python pipeline_variants.py --sensitivity` | Eight routes, both priority orders and scaling implementations, and corresponding panel summaries. |
| `tectonic paper.tex` | Rebuilds the PDF in place using the included sources and plot. |

For independent regeneration of the application matrices, pivots and panels, see [the input provenance and commands](pipeline-data/README.md). Floating summation and BLAS differences can affect empirical rankings. The integer-reference routines measure the exact error of the computed result on each system. The tests check arithmetic invariants and stored data.

## Code and data

- `gauge_lp.py` contains the real-gauge LP, exact-comparison selector, and `multiply_gauged`. `exponent_gauge.py` implements the exponent-only selector. `scalar_core.py` checks all seven scalar products, their linear forms and their output additions.
- `certificate.py` computes the streamed log peak, positive sum of path magnitudes, per-output path counts and rounding heights. `error_bounds` uses integer exponent bins and returns exact rational absolute bounds for the schedule in `kernel.py` under the paper's arithmetic assumptions. The floating peak diagnostic and unsigned sum are intended for ranking. `oracle.py` computes exact dyadic matrix products and error metrics.
- `controls_wide_summary.csv` groups by preparation and word. In `scalar_trials.csv` each row is a method on one seeded pair. In `pipeline_rank_summary*.csv` the lower/equal/higher columns count panel comparisons with the fixed routing under the same preprocessing. The ex post oracle uses measured errors. The two synthetic controls share their underlying matrix.
- [Literature search notes](search_notes.md) identify prior results and the limits of the novelty search. [Coefficient sources](data/SOURCES.md) provide upstream revisions, credits and notices.

The original undergraduate project is [XiaoyanHe0713/strassen_algorithm at ec69f95](https://github.com/XiaoyanHe0713/strassen_algorithm/tree/ec69f95db084cc531632e5dbce980f0ece6941d8).


