# Graduate project publication review

On December 6, 2026, three independent advisor agents approved the research files at [commit 5f3f51d](https://github.com/XiaoyanHe0713/strassen_algorithm/commit/5f3f51d498729316cf44193ee4e6cb62d9fe0f6d) for publication as a graduate computational mathematics project. Student agents prepared the manuscript, numerical experiments and earlier project archives. The advisors reviewed that work separately.

| Advisor | Verdict | Evidence checked |
| --- | --- | --- |
| Mathematical analysis | PASS | Checked the cycle-mean characterization, dense and sparse quantifiers, level-spread normalization and padded product count. A separate integer feasibility calculation reproduced the distribution across all 1,728 oriented routes for the dense binary example. |
| Numerical analysis and reproducibility | PASS | Reconstructed the 20 recorded winning Strassen products with a separate scalar implementation. The errors matched to all 13 archived significant figures. Exact rational references reproduced all ten classical errors. A full replay at the largest spread matched the errors, minimizer indices and tie counts across 3,456,000 computed matrices. |
| Editorial and public release | PASS | Inspected the 14-page PDF, attribution, scope and bibliography. Checked the 71 local links in the research guides and the advertised standard-library command. Confirmed all 20 references fit on the final page and the PDF has no unresolved internal references. |

The [block paper](block-obstructions/paper/paper.pdf) has SHA-256 `0a0152c68eeaa54b000d30dee9fe3d2d5b762c2dc0f9041317c1b6bc432cac85`. The [independent programs and earlier referee note](block-obstructions/verification/) document the main corrections. At size six the optimal excess for the explicit three-level example is one quarter of its log-magnitude spread. At size four the correctly rounded example shows why an excess cannot by itself give a lower bound on observed roundoff.

The release runs covered all five paired size-six binary64 sweeps, the exact dense size-four search, the integer size-six histogram and the 4,584 saved sparse witness classes. The original sparse symbolic enumeration of the complementary cases and the historical machine-specific timing measurements remain archived experiments. A fresh checkout passed the short block checks, the three exact-reference regression tests, the 24 scalar tests and the 82-file scalar manifest. The [historical index](history/) and [scalar review record](scalar-scaling/advisor-review.txt) identify the earlier reviewed versions.
