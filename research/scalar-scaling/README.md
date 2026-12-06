# When scaling can save Strassen's seven products

Strassen's formula can lose a small matrix entry even when the two terms that define it have the same sign. For a single scalar 2 × 2 step with nonzero input entries, this paper constructs a permutation and diagonal scaling that control all four outputs at once. Under the stated floating-point and normal-range assumptions, each entry's absolute error is bounded by a constant times unit roundoff times the corresponding entry of `|A||B|`. The seven products count the multiplication core. Selecting coordinates and rescaling the inputs costs additional work. [Read the 13-page paper](paper.pdf)

## A two-line result to reproduce

Let both inputs have diagonal entries 1 and off-diagonal entries 2⁻⁶⁰. Either off-diagonal entry of the exact product is 2⁻⁵⁹. With binary64 inputs, the standard schedule returns zero in the upper-right corner, while the version that chooses coordinates using binary exponents returns the exact entry.

```python
import numpy as np
from kernel import multiply
from exponent_gauge import multiply_exponent_gauged

z = 2.0 ** -60
a = np.array([[1.0, z], [z, 1.0]])
assert multiply(a, a, "S")[0, 1] == 0.0
assert multiply_exponent_gauged(a, a)[0, 1] == 2.0 ** -59
```

Run this example from this directory after installing the pinned dependencies. The reproduction guide includes commands for the tests, all numerical experiments and the paper build. Several experiment scripts write directly into `results/`, so run them in a separate working copy to preserve the recorded data. [Reproduction guide](REPRODUCE.md)

## Proofs and evidence

| Question | Source |
| --- | --- |
| Which routes and scales protect all four entries? | [Constructive theorem](gauge.tex) and [exponent-only selector and sharp factor](exponent_gauge.tex) |
| Why can a fixed schedule lose an entire entry? | [Rounding obstruction](obstruction.tex) and [arithmetic certificate](certificate.tex) |
| How do ordinary scaling and route selection compare? | [Two-step scaling result](three_steps.tex), [wide-matrix controls](results/controls_wide_summary.csv), and [5,120 scalar observations](results/scalar_trials.csv) |
| How do choices behave on matrix blocks? | [LU input provenance and offline replay](pipeline-data/README.md), [20 panel records](results/pipeline_panels.csv), and the subsequent [block obstruction study](../block-obstructions/) |
| Which work predates this study? | [Literature search notes](search_notes.md) and [coefficient sources and licenses](data/SOURCES.md) |

The scalar guarantee controls absolute error relative to the sum of absolute dot-product terms. A nearly cancelling dot product can still have large relative error. The LU measurements concern local updates from two application matrices and two synthetic controls.

## Reviewed release

Five independent advisor agents reviewed the same course-project archive on December 4, 2026. The [review record](advisor-review.txt) gives the scope and the original archive and paper digests. The [paper source](paper.tex) and PDF are from that release. The reviewed PDF has SHA-256 `64fae616c74d35921b42cc4d835d966cf2aa8330061699ac5bae5b9979c13378`.

The [repository checksum list](SHA256SUMS.txt) covers all 82 reviewed payloads. From this directory, `sha256sum -c SHA256SUMS.txt` checks their contents on systems with GNU coreutils. The original release README is now [REPRODUCE.md](REPRODUCE.md). That filename is the sole difference between the repository list and the [original checksum list](review/SHA256SUMS-original.txt).
