# Where Strassen loses digits

An error in the upper-left block can originate in the bottom-right corner of the inputs. This nine-page study follows those terms through Strassen's seven products, compares the computed entries with exact products of the stored inputs, and tests outside power-of-two scaling. Its two-by-two example has exact upper-left entry 2. On the recorded inputs and evaluation order, ordinary Strassen returns 0 and the balanced version returns 2. [Read the paper](report.pdf)

| Resource | What it contains |
| --- | --- |
| [Reproduction guide](REPRODUCE.md) | Installation, the two-by-two example, experiment commands and column definitions |
| [Paper source](report.tex) | Proofs, figures and reported measurements |
| [Recorded results](results/) | Accuracy tables and maps, raw timing rounds and machine configuration |
| [Advisor review](advisor-review.txt) | Three independent agent reviews of the original course-project archive, with its archive and PDF hashes |

## What came next

[The price of fewer products](../the-price-of-fewer-products/) extends the fixed-schedule analysis to ordered combinations of bilinear schemes. The [scalar scaling paper](../../scalar-scaling/) supersedes this study as the account of internally imbalanced scalar pairs. It shows how an input-dependent permutation and choice of scales protect all four entries under its stated range assumptions.
