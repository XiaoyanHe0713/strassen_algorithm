# When reordering fails in a dense matrix chain

[Read the paper](paper.pdf) · [LaTeX source](paper.tex) · [Independent review](REVIEW.md)

For an explicit chain of eight dense, nonsingular FP32 factors of order 512 or 1024, zero or one FP64 matrix multiplication gives a best relative Frobenius error of 0.00390574346. Two appropriately placed FP64 multiplications deliver the componentwise correctly rounded FP32 matrix, with relative error 8.88063 × 10⁻¹⁶. The proof specifies exact dot products followed by one rounding per matrix entry, with operand casts at precision changes. The constructed large inputs are Kronecker products with scaled Walsh matrices.

For a different family with aligned expanding and contracting subspaces, splitting each interval at its minimum interior stretch height gives the optimal first-order worst-case spectral amplification at every split simultaneously. The theorem assumes a nonnegative cumulative stretch path returning to zero. Joint optimization over the tree and a fixed precision budget promotes the largest heights. It describes a worst-case local error model. The paper also accounts for narrowing the central result.

## Reproduce the checks

Run these commands in this directory with Python 3.10 or later. They use the standard library.

```shell
python obstruction.py
python check_lift.py
python check_heights.py
```

- The rational checker enumerates every ordered tree and every FP32/FP64 assignment, including operand and output casts. Exactly 214 of the 9,009 assignments with two wide products reach the tolerance. The saved record also covers three alternative short-dot arithmetic rules. [Exact-arithmetic audit](obstruction.json)
- The lift checker forms full matrices at orders 4, 8 and 16, verifying the Kronecker identity through products and casts. The proof establishes orders 512 and 1024 algebraically.
- The height checker audits all nonnegative unit-step bridges through length eight and all 54,912 precision assignments for the eight-factor symmetric example. It also compares the model-minimizing trees with the archived T4 errors on all 18 inputs from the clustered, alternating and unequal-subspace families. This last comparison uses the existing [tree data](../results/trees-t4.json). [Computed results](heights.json)

Compile the paper with `tectonic paper.tex` in this directory.
