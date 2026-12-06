"""Hand-checkable certificates quoted in the paper.

For an input given by exponent matrices (la, lb) and one relabelling, print a cycle of ghost monomials whose
scaling terms cancel, so that the mean of their unscaled excesses is a lower bound on the excess of that
relabelling under every diagonal scaling.  Printed for
  (a) the two-level 4x4 example (A = identity pattern, B = Q): the natural blocking and a best relabelling,
  (b) the four-level 4x4 example: a best relabelling.
Indices are zero-based.  Usage: worked_example.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certify import LA, LB
from cyclegap import CycleSolver

Q = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]]


def explain(C, la, lb, r, title):
    la = np.array(la, float); lb = np.array(lb, float)
    m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
    value, cyc = C.certificate(la, lb, r)
    print(f"{title}\n   relabelling (rows, inner, columns), each as (first half, second half): {C.routes[r]}")
    print(f"   excess of this relabelling under the best scaling: {F(value).limit_denominator(64)}")
    if value <= 0:
        print("   (zero excess: no certificate needed)"); return
    sp, ix = C.sp, C.ix[r]
    total = F(0)
    for a in range(len(cyc)):
        tail, head = cyc[a], cyc[(a + 1) % len(cyc)]
        best = None
        for row in np.flatnonzero((sp[:, 10] == tail) & (sp[:, 9] == head)):
            i, j, p, k, l, q = ix[row]
            w = la[p, k] + lb[l, q] - m[i, j]
            if best is None or w > best[0]:
                best = (w, row, (int(i), int(j), int(p), int(k), int(l), int(q)))
        w, row, (i, j, p, k, l, q) = best
        I, J, _, _, P, K, L_, Q_ = sp[row][:8]
        total += F(w).limit_denominator(64)
        print(f"   arc {C.node_name(tail):>7s} -> {C.node_name(head):<7s}: a[{p},{k}] * b[{l},{q}] reaches c[{i},{j}]"
              f"  (block A{P}{K} B{L_}{Q_} -> C{I}{J});  exponents {la[p, k]:g} + {lb[l, q]:g} - {m[i, j]:g} = {w:g}")
    print(f"   sum {total} over {len(cyc)} monomials -> mean {total / len(cyc)}")


if __name__ == "__main__":
    C = CycleSolver(2)
    nat = (((0, 1), (2, 3)),) * 3
    flip = (((2, 3), (0, 1)),) * 3
    r_nat = C.routes.index(nat) if nat in C.routes else C.routes.index(flip)
    la = np.eye(4)
    gaps = C.gaps(la, np.array(Q, float))
    explain(C, la, Q, r_nat, "two-level example, natural blocking")
    explain(C, la, Q, int(np.argmin(gaps)), "two-level example, a best relabelling")
    gaps4 = C.gaps(np.array(LA, float), np.array(LB, float))
    explain(C, LA, LB, int(np.argmin(gaps4)), "four-level example, a best relabelling")
    explain(C, LA, LB, r_nat, "four-level example, natural blocking")
