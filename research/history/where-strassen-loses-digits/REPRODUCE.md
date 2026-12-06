# Where Strassen loses digits

A graduate computational mathematics project extending Xiaoyan He's 2023 study of efficiency and stability. Start with **report.pdf** for the analysis, worked examples, accuracy maps and timing comparison. The original source is archived at [revision ec69f95](https://github.com/XiaoyanHe0713/strassen_algorithm/tree/ec69f95db084cc531632e5dbce980f0ece6941d8).

## Reproduce the experiments

Extract the entire archive into one directory. Open a terminal in the directory containing this file. The recorded run used Python 3.12.10. Create an environment with `python -m venv .venv` and activate it using `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python accuracy.py --check-only
python accuracy.py --out rerun
python timing.py --out rerun
```

The first experiment verifies its integer oracle against scalar rational products, runs the same seeded inputs in both precisions and draws the figures. The timing script uses a separate seed, sets BLAS to one thread through threadpoolctl, and records the active library and CPU. Run timing on an otherwise idle machine. Use `python timing.py --quick --out smoke` for a short installation check. The captured results came from the full protocol.

The scripts default to the included `results` directory. The commands above preserve the supplied measurements. To redraw the figures from the included tables, run `python accuracy.py --plot-only`. To recompile the paper with its supplied figures and reported numbers, use `tectonic report.tex` or run `xelatex report.tex` twice. Typesetting is optional.

## Try the two-by-two example

```python
import numpy as np
from algorithms import multiply

q = 2.0**27
a = np.array([[1.0, 1.0], [0.0, q]])
b = np.array([[1.0, 0.0], [1.0, q]])
for depth, balanced in [(0, False), (1, False), (1, True)]:
    print(depth, balanced, multiply(a, b, depth, balanced)[0, 0])
# The exact upper-left entry is 2. The three calls return 2, 0, and 2.
```

The kernel accepts equally sized, finite, nonempty square arrays in the same native float32 or float64 dtype. Depth counts recursive Strassen levels. Positive depths pad to the next multiple of 2**depth. The balanced path requires finite normal nonzero results for its exponent shifts and explicitly preserves structural zero rows and columns. The numerical bounds assume the floating-point model stated in the report. The unit tests cover the supported inputs, padding, upstream summation order, exact witnesses and scaling limits.

## Read the evidence

| File under `results/` | Contents |
| --- | --- |
| `accuracy_raw.csv` | One row for each matrix pair and method in the main sweep. The control at q = 0 is shared by both families. |
| `accuracy_summary.csv` | Medians of the per-matrix metrics over nine seeds, with the minimum and maximum worst-entry errors. |
| `accuracy_m100.csv` | Direct comparison at the undergraduate report's amplification factor of 100. |
| `accuracy_covariance.csv` | Bitwise comparisons to the externally scaled control at matching depth, seed and precision. |
| `accuracy_patterns.csv` | Per-seed errors and bitwise comparison counts for the alternating and irregular placements at binary64, exponent 12 and depth two. |
| `accuracy_map.csv`, `accuracy_map.png`, `accuracy_sweep.png` | Unclipped spatial values with zero-based row and column indices, and both report figures. |
| `timing_trials.csv`, `timing_summary.csv` | Order of methods and milliseconds per call for each round, followed by medians, quartiles and within-round ratios to bare NumPy. |
| `timing_environment.json` | CPU, OS, BLAS, active threads, package versions and timing configuration. |

`cw_max` is the maximum absolute entrywise error divided entry by entry by the corresponding entry of the magnitude product |A||B|. The four `cw_*_max` compass directions restrict that calculation to one output quadrant. `fro_relative` divides the Frobenius norm of the error by the Frobenius norm of the exact product. `output_relative_max` uses the magnitude of the exact output entry as the denominator. The figures use unit roundoff u, half of NumPy's eps. Accuracy and timing have distinct matrix sizes and purposes. Local BLAS choices can affect the last bits of a result.

## Trace the extension

- The original `report.tex` and `report.pdf` motivate the two-band experiment and the question about the upper-left quadrant. The original `strassen.py` sets the precise seven-product order used in `algorithms.py`.
- `test_algorithms.py` includes the two-by-two examples in the paper and exact integer comparisons. `accuracy.py` owns the independent dyadic reference, experiment and figure generation. `timing.py` measures the public kernel and bare NumPy on the same data.
- For the numerical background see Ballard, Benson, Druinsky, Lipshitz and Schwartz, especially their outside scaling algorithm, stability vector and inner-imbalance example. [Published paper](https://doi.org/10.1137/15M1032168) · [Open full text](https://arxiv.org/pdf/1507.00687)
