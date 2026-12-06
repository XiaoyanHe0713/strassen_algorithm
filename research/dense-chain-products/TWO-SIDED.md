# Checking a product from its stored factors

`two_sided_product(x, rtol)` takes eight resident FP32 matrices. It returns either a checked FP32 product or an unresolved status. The default uses sixteen Gaussian columns, two FP64 action sweeps and no supplied bounds on the spectral norms of the input factors.

## Why a second sweep helps

Write `P_j=A_1...A_j`, with `P_0=I`. Let the right sweep produce stored `Yhat_i=fl(A_i Yhat_{i+1})`, starting from the probe matrix Ω. If the local roundoff is at most ε_i in Frobenius norm, expansion of the recurrence gives

    ||Yhat_1 - P_8 Ω||_F ≤ sum_i ||P_(i-1)||_2 ε_i.

The local error ε_i uses a padded binary64 dot-product bound on the order of γ_(2n) times the two observed operand Frobenius norms. Bounding every prefix by the product of the individual factor Frobenius norms can make the result unusably large. A separate skinny sweep forms approximations Z_j to `P_j^T G`, with an independent Gaussian G. The error radius for this left sweep uses only individual Frobenius norms. That radius adds to the estimate of each prefix, and the resulting prefix bound multiplies a right-sweep *local* roundoff error.

For a fixed nonzero prefix and a leading left singular vector u, `||P_j^T G||_2 ≥ ||P_j||_2 ||u^T G||_2`. The k coordinates of `u^T G` are independent standard normals in the ideal Gaussian model. Set `q=sqrt(t)` with `k(1-t+log(t))/2 = log(alpha/14)`. With failure probability at most alpha/14, the prefix norm is at most `(||Zhat_j||_2 + radius_j)/(q sqrt(k))`. The code bounds the skinny matrix norm using the maximum absolute row sum of its k-by-k Gram matrix, inflated for FP64 rounding. It also takes the smaller bound from the observed Frobenius norm. Seven prefixes share the left probes. A union bound accounts for all seven.

The remaining alpha/2 controls the family of predeclared candidate products. Each is checked against the corrected right-action discrepancy and a lower bound for the Frobenius norm of the candidate. This gives a relative error test against the true product via the triangle inequality. The adaptive choice of which candidate to try may use the probes because the probability budget covers the whole candidate family. A new matrix computed *from* the probes would require a separate argument or fresh independent validation probes.

## Scope and reproducibility

The bounds model conventional binary64 products and reductions, the included underflow slack, and no unnoticed intermediate overflow. Nonfinite measurements produce abstention. The probability statement idealizes PyTorch's independent pseudorandom draws as standard normals. All candidate paths, including FP64 followed by output rounding, undergo the same test.

Run `python audit_two_sided.py` for twelve CPU comparisons at orders 512 and 1024 and for the exact cancellation, identity and zero fixtures. The bundled result used a NumPy tensor adapter to execute the actual control flow. GPU measurements use real PyTorch. The single-sided comparator in this audit has only the default individual Frobenius upper bounds available.
