"""Independent checks of the two-level classification.
1. The smallest excess over all routes is unchanged by permuting rows, the contracted index, or columns
   (the reduction used by the exhaustive search).
2. A = any permutation pattern, B = any row/column permutation of Q: always fails with excess 1/2.
3. Near misses: flipping any single entry of the quoted counterexample makes it solvable?
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver
from twolevel_certify import REP_A, REP_B

if __name__ == "__main__":
    C = CycleSolver(2)
    g = np.random.default_rng(4)
    worst = 0.0
    for _ in range(150):
        la, lb = g.integers(0, 2, (2, 4, 4)).astype(float)
        rp, kp, cp = g.permutation(4), g.permutation(4), g.permutation(4)
        a = C.gaps(la, lb).min(); b = C.gaps(la[rp][:, kp], lb[kp][:, cp]).min()
        worst = max(worst, abs(a - b))
    print(f"1. invariance under the three permutations, 150 random two-level inputs: largest change {worst:.1e}")
    Q = np.array(REP_B, float); vals = Counter()
    for _ in range(150):
        P = np.eye(4)[g.permutation(4)]
        B = Q[g.permutation(4)][:, g.permutation(4)]
        vals[round(float(C.gaps(P, B).min()), 6)] += 1
    print("2. A = random permutation pattern, B = random row/column permutation of Q: smallest excess values", dict(vals))
    vals = Counter()
    for _ in range(150):
        P = np.eye(4)[g.permutation(4)]
        B = Q[g.permutation(4)][:, g.permutation(4)]
        vals[round(float(C.gaps(B, P).min()), 6)] += 1
    print("   A = random row/column permutation of Q, B = random permutation pattern:", dict(vals))
    la, lb = np.array(REP_A, float), np.array(REP_B, float)
    res = Counter()
    for which in (0, 1):
        for p in range(4):
            for q in range(4):
                a, b = la.copy(), lb.copy()
                (a if which == 0 else b)[p, q] = 1 - (a if which == 0 else b)[p, q]
                res[round(float(C.gaps(a, b).min()), 6)] += 1
    print("3. smallest excess after flipping one entry of the quoted counterexample (32 flips):", dict(res))
    # magnitudes strictly between the two levels: does the obstruction survive small perturbations of the exponents?
    for noise in (0.05, 0.1, 0.2, 0.3):
        mins = [float(C.gaps(la + g.uniform(-noise, noise, (4, 4)), lb + g.uniform(-noise, noise, (4, 4))).min()) for _ in range(100)]
        print(f"   exponents perturbed by up to +-{noise}: smallest excess over routes ranges {min(mins):.3f} .. {max(mins):.3f}; still positive in {sum(m > 1e-9 for m in mins)} of 100")
