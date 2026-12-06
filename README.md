# Strassen multiplication, numerical accuracy and tensor contractions

This repository follows Xiaoyan He's 2023 undergraduate study of fast matrix multiplication. Two graduate projects study componentwise accuracy after scaling. A third embeds Strassen in a quantum eigensolver. A fourth asks where a GPU should spend double precision when multiplying a chain of dense matrices.

| Start here | Research question | Materials |
| --- | --- | --- |
| **Where should double precision go in a dense matrix chain?** | Can an accuracy check choose which products to promote on each input, and can a different FP32 parenthesization do as well? | [Paper](research/dense-chain-products/paper/paper.pdf) · [Code, GPU notebooks and evidence](research/dense-chain-products/) |
| **Does Strassen improve two-site DMRG?** | Can faster matrix products change the contraction tree or the time to reach a target energy in a quantum solver? | [Paper](research/dmrg-contractions/paper/paper.pdf) · [Code and results](research/dmrg-contractions/) · [Frozen spin-chain traces](research/dmrg-contractions/traces/) |
| **Limits of diagonal scaling in block Strassen multiplication** | Can one permutation and scaling protect every entry of a block product? | [Paper](research/block-obstructions/paper/paper.pdf) · [LaTeX](research/block-obstructions/paper/paper.tex) · [Code and data](research/block-obstructions/) · [Independent checks](research/block-obstructions/verification/) |
| **When scaling can save Strassen’s seven products** | How far can permutation and diagonal scaling protect one scalar-leaf step? | [Paper](research/scalar-scaling/paper.pdf) · [Code, data and reproduction guide](research/scalar-scaling/) |
| **Undergraduate project (2023)** | How do recursion, operation counts and observed performance compare with classical multiplication? | [Original report](report.pdf) · [LaTeX](report.tex) · [Implementation](strassen.py) · [Notebook](draft.ipynb) |

For the positive result, start with the scalar paper. Its choice of coordinates and diagonal scales controls the largest intermediate monomial at each output of a dense real 2 × 2 product. The block paper shows what changes when several entries must share those choices. For an explicit pair of 6 × 6 level patterns with spread 2*L*, even the best balanced relabelling and diagonal scaling leave an excess of *L*/2 bits in the intermediate-term bound. A separate 4 × 4 example with 50 bits of excess gives correctly rounded results at all 16 entries.

Two earlier studies developed the recursion, cost and order comparisons. Their [historical releases](research/history/) include the reports, code and recorded experiments. The scalar paper revisits the early order comparisons using diagonal scaling as a baseline.

The [block reproduction guide](research/block-obstructions/README.md) maps individual results to scripts and saved data. A short starting point from the repository root is `python research/block-obstructions/code/review_checks.py`. It runs with the Python standard library and checks the 50-bit example, structural zeros and multiplication counts for unbalanced splits.

The [accuracy-project publication review](research/RELEASE-REVIEW.md) records the three advisor verdicts, the reviewed commit and the experiments reproduced for that release.
