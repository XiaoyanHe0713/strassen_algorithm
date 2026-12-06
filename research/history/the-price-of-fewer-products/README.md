# The price of fewer products

Changing the order of rectangular bilinear schemes can leave the number of products fixed while changing the additions and the roundoff at individual outputs. This 17-page study proves a finite ordering rule, compares six exact identities, and measures a compiled multiplier as well as a four-way tensor contraction. Its 3,072-square speedup replicated against the same single-threaded DGEMM on the test machine. A second timing comparison on rectangular matrices was inconclusive. [Read the paper](research.pdf)

| Resource | What it contains |
| --- | --- |
| [Reproduction guide](REPRODUCE.md) | Portable tests, timing protocols, mixed-order example and links between figures and data |
| [Paper source](research.tex) | Main manuscript and links through its included TeX sections |
| [Coefficient sources and licenses](data/SOURCES.md) | Three upstream coefficient tables, pinned revisions and redistribution notices |
| [Native implementation](native/README.md) | C11 source, build instructions and validation of the compiled multiplier |
| [Recorded results](results/) | Exact order counts, error data, paired timing rounds and tensor observations |
| [Advisor review](advisor-review.txt) | Five independent agent reviews of the original course-project archive, with its archive and PDF hashes |

## Later scaling control

The [scalar scaling paper](../../scalar-scaling/) supersedes the accuracy interpretation of the unscaled wide-matrix example. In that example the ratio of the two median errors was about 2,944. After continuous outside scaling, both orders gave a median normalized error of about 1.08 × 10⁻¹⁵. The earlier data remain available here for comparing the same nine pairs before and after preprocessing. [Later control data](../../scalar-scaling/results/controls_wide_summary.csv)
