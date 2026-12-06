"""Does the certified 4x4 example also defeat the Winograd form of the seven products?"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blockgap
import cyclegap
from certify import LA, LB

a11, a12, a21, a22 = (0, 0), (0, 1), (1, 0), (1, 1)
# Strassen-Winograd, flattened (each block occurs once in each linear form, so the monomial multiset is unchanged)
W_LEFT = [[(a11, 1)], [(a12, 1)], [(a11, 1), (a12, 1), (a21, -1), (a22, -1)], [(a22, 1)],
          [(a21, 1), (a22, 1)], [(a21, 1), (a22, 1), (a11, -1)], [(a11, 1), (a21, -1)]]
W_RIGHT = [[(a11, 1)], [(a21, 1)], [(a22, 1)], [(a11, 1), (a12, -1), (a21, -1), (a22, 1)],
           [(a12, 1), (a11, -1)], [(a11, 1), (a12, -1), (a22, 1)], [(a22, 1), (a12, -1)]]
W_OUT = {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 1), (5, 1), (4, 1), (2, 1)],
         (1, 0): [(0, 1), (5, 1), (6, 1), (3, -1)], (1, 1): [(0, 1), (5, 1), (6, 1), (4, 1)]}

if __name__ == "__main__":
    for mod in (blockgap, cyclegap):
        mod.LEFT, mod.RIGHT, mod.OUT = W_LEFT, W_RIGHT, W_OUT
    # the transcription must be an exact algorithm for the product
    for n in (1, 2):
        N = 2 * n
        T = np.zeros((N,) * 6, dtype=int)
        for i, j, p, k, l, q, s in blockgap.path_index(blockgap.routes(n)[0], n):
            T[i, j, p, k, l, q] += s
        ok = all(T[i, j, p, k, l, q] == int(i == p and j == q and k == l) for i, j, p, k, l, q in np.ndindex(T.shape))
        print(f"Winograd form, n={n}: reproduces the exact product symbolically: {ok}")
    la, lb = np.array(LA, float), np.array(LB, float)
    S = blockgap.Solver(2)
    lp = np.array([S.optimum(la, lb, r) for r in range(len(S.routes))])
    print(f"certified example under the Winograd form, all {len(lp)} routes: smallest optimal gap {lp.min():.6f}, largest {lp.max():.6f},"
          f" routes with zero gap: {(lp <= 1e-9).sum()}")
    try:
        C = cyclegap.CycleSolver(2)
        print("Winograd gauge coefficients also form a network matrix; cycle solver agrees:",
              float(np.abs(C.gaps(la, lb) - lp).max()))
        g = np.random.default_rng(1)
        frac = []
        for _ in range(1500):
            x, y = g.uniform(0, 1, (2, 4, 4))
            frac.append(C.gaps(x, y).min() <= 1e-9)
        print(f"random uniform-log inputs with a zero-gap route under the Winograd form: {100*np.mean(frac):.2f}% of 1500")
    except AssertionError as e:
        print("Winograd gauge coefficients are not a network matrix:", e)
