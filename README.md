# Strassen multiplication and numerical accuracy

This repository follows Xiaoyan He's 2023 undergraduate study of fast matrix multiplication through two graduate research papers on componentwise accuracy. The original project asks when Strassen's seven products save work. The papers ask what those products can cost in accuracy after the inputs have been scaled.

| Start here | Research question | Materials |
| --- | --- | --- |
| **Limits of diagonal scaling in block Strassen multiplication** | Can one permutation and scaling protect every entry of a block product? | [Paper](research/block-obstructions/paper/paper.pdf) · [LaTeX](research/block-obstructions/paper/paper.tex) · [Code and data](research/block-obstructions/) · [Independent checks](research/block-obstructions/verification/) |
| **When scaling can save Strassen’s seven products** | How far can permutation and diagonal scaling protect one scalar-leaf step? | [Paper](research/scalar-scaling/paper.pdf) · [Code, data and reproduction guide](research/scalar-scaling/) |
| **Undergraduate project (2023)** | How do recursion, operation counts and observed performance compare with classical multiplication? | [Original report](report.pdf) · [LaTeX](report.tex) · [Implementation](strassen.py) · [Notebook](draft.ipynb) |

For the positive result, start with the scalar paper. Its choice of coordinates and diagonal scales controls the largest intermediate monomial at each output of a dense real 2 × 2 product. The block paper shows what changes when several entries must share those choices. For an explicit pair of 6 × 6 level patterns with spread 2*L*, even the best balanced relabelling and diagonal scaling leave an excess of *L*/2 bits in the intermediate-term bound. A separate 4 × 4 example with 50 bits of excess gives correctly rounded results at all 16 entries.

Two earlier studies developed the recursion, cost and order comparisons. Their [historical releases](research/history/) include the reports, code and recorded experiments. The scalar paper revisits the early order comparisons using diagonal scaling as a baseline.

The [block reproduction guide](research/block-obstructions/README.md) maps individual results to scripts and saved data. A short starting point from the repository root is `python research/block-obstructions/code/review_checks.py`. It runs with the Python standard library and checks the 50-bit example, structural zeros and multiplication counts for unbalanced splits.

The [publication review](research/RELEASE-REVIEW.md) records the three advisor verdicts, the reviewed commit and the experiments reproduced for this release.
