# Where should double precision go in a dense matrix chain?

The [theory companion](theory/) proves an exact precision-budget obstruction and derives an optimal tree for coherent stretches and reversals. [Read the proofs](theory/paper.pdf)

Multiply eight explicit, GPU-resident FP32 matrices of order 512 or 1024 and return the full FP32 matrix at a requested relative Frobenius tolerance. The main algorithm tries a balanced FP32 product and checks it with thin FP64 matrix products. When necessary it promotes the center of the chain to FP64, keeping that intermediate across retries. The complete timings include verification, casts, synchronization and retries. [Read the paper](paper/paper.pdf) · [LaTeX source](paper/paper.tex)

At a target of 0.0001 on a Tesla T4, with a common bound on factor spectral norms supplied as input, progressive widening met the target in 270 of 270 calls on 54 confirmation inputs. At order 1024 it averaged 35.57 ms per chain, compared with 55.40 ms for the fastest fixed precision placement that met the target throughout. At 512 the corresponding times were 6.19 and 7.05 ms. Shifted cancellation favored fixed precision at both sizes. With a looser 1% target, fixed FP32 center-out was fastest on the smaller exploratory panel. [Confirmation measurements](results/confirm-t4.json) · [Family breakdown](results/confirm-detail.json)

On 36 fresh inputs, a second probe sweep allowed the method to run without supplied factor norm bounds. Every one of its 108 calls met the target. At 1024 it took 40.06 ms, versus 46.05 ms for the strongest simple checked alternative and 56.37 ms for the fastest qualifying fixed placement. At 512 the fixed placement was faster, 7.05 ms versus 8.24 ms. [Fresh T4 measurements](results/no-cap-t4.json) · [Per-family comparisons](results/no-cap-detail.json)

We also evaluated all 429 ordered binary FP32 trees on each confirmation chain. For 11 of the 27 chains at each size, every tree missed the target. On the remaining 16, a GPU search guided by estimates of interval magnitudes found an accurate FP32 tree every time. Its search and seven FP32 products together averaged 4.73 ms at 1024. Identifying when that answer can be trusted remains the job of a separate check. [Tree-by-tree errors](results/trees-t4.json) · [Search summary](results/tree-summary.json)

The unchanged replay on an NVIDIA L4 reproduced the size-dependent ranking. For order 1024, progressive widening without norm metadata took 18.57 ms, the fastest checked retry took 22.81 ms, and the fixed five-product FP64 core took 26.96 ms. At 512 the fixed placement won again. Each device regenerated the inputs from the same seeds. [L4 measurements](results/no-cap-l4.json) · [L4 comparisons](results/no-cap-l4-detail.json)

## Use the algorithm

Run from this directory with a CUDA-enabled PyTorch installation. The recorded runs used PyTorch 2.14.1 and CUDA 13.0. The two-sided check uses only the stored matrices. The one-sided check can use trusted per-factor spectral-norm bounds when they already come with the problem.

```python
import torch
from two_sided import two_sided_product
from safe_chain import safe_product
from confirm_cases import make_confirm

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

# Replace this example with your own CUDA tensor of shape (8, n, n).
x = make_confirm(512, "shifted", seed=90713)
product, info = two_sided_product(x, rtol=1e-4)
if product is None:
    print("Requested accuracy unresolved", info["attempts"])

# Given independently justified bounds on the operator norms of the stored factors:
# product, info = safe_product(x, rtol=1e-4, spectral_cap=upper_bounds)
```

The probability budget defaults to 0.01 per call for a fixed input under the ideal independent Gaussian and ordinary binary64 arithmetic model described in the paper. The proof accounts for every candidate a policy can try. Systems that need guaranteed completion should handle the unresolved return. [Two-sided bound and numerical assumptions](TWO-SIDED.md)

## Reproduce the experiments

The notebooks embed their source files, verify their digests, run on an attached GPU and export the raw records. Select a GPU runtime in Colab. The archive includes device metadata, seeds, input construction, errors, selected routes and synchronized wall times. Repeat measurements on another device can give different rankings.

| Study | Notebook | Raw evidence |
| --- | --- | --- |
| Exploratory accuracy and kernel screen, including the earlier unguarded check | [Run in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dense-chain-products/gpu-study.ipynb) | [T4 screen](results/screen-t4.json) |
| Fresh confirmation with a supplied spectral bound | [Run in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dense-chain-products/gpu-confirm.ipynb) | [Design](confirm_design.md) · [T4 results](results/confirm-t4.json) |
| Offline spectral-bound audit for the regenerated confirmation inputs | [Run in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dense-chain-products/cap-check.ipynb) | [432 factor bounds and regenerated-input hashes](results/caps-t4.json) |
| Fresh two-sided replay and direct fixed-width retries | [Run in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dense-chain-products/gpu-no-cap.ipynb) | [T4 replay](results/no-cap-t4.json) |
| Exhaustive search over all ordered FP32 trees and a norm-guided interval search | [Run in Colab](https://colab.research.google.com/github/XiaoyanHe0713/strassen_algorithm/blob/main/research/dense-chain-products/gpu-trees.ipynb) | [T4 tree errors](results/trees-t4.json) |

```shell
python verify_results.py
python analyze.py results/confirm-t4.json
python analyze.py results/no-cap-t4.json
python compare.py results/no-cap-t4.json replay-comparisons.json
python summarize_trees.py results/trees-t4.json tree-summary.json
```

The archive checks and summaries above use the Python standard library. To run the CPU numerical fixtures, install NumPy and SciPy, then run `python safe_fixture.py`, `python audit_selector.py` and `python audit_two_sided.py`. The exploratory code in `chain_algorithm.py` includes an unguarded check that can accept a severely inaccurate product on the cancellation fixture. The main `safe_product` and `two_sided_product` entry points account for reference roundoff and can abstain. Rebuild the paper with `tectonic paper.tex` from the paper directory. [Independent reviews](REVIEW.md)
