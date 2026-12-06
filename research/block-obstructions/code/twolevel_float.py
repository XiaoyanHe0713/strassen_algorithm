"""Binary64 check of the two-level counterexample: A large on the diagonal, B = 1 (+) (ones minus identity),
small entries 2^-L times the large ones.  Every one of the 1,728 labelled relabellings is run with the
scaling that minimises the largest ghost term, the unscaled form, and random power-of-two scalings.
Usage: twolevel_float.py L
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blockgap
from floatcheck import eta, run
from twolevel_certify import REP_A as LA, REP_B as LB

L = int(sys.argv[1])
DRAWS = 3

if __name__ == "__main__":
    full = [(r, k, c) for r in blockgap.arrangements(2) for k in blockgap.arrangements(2) for c in blockgap.arrangements(2)]
    S = blockgap.Solver(2)
    S.routes = full
    S.idx = [blockgap.path_index(r, 2) for r in full]
    S.co = [blockgap.coefficient_matrix(i, 2) for i in S.idx]
    la, lb = np.array(LA, float), np.array(LB, float)
    g = np.random.default_rng(77)
    gauges = []
    for r, (rho, kap, gam) in enumerate(full):
        val, x, *_ = S.optimum(la, lb, r, want_dual=True)
        xr, xs, xt = x[:4], x[4:8], x[8:12]
        gauges.append(([round(L * v) for v in xr], [round(L * v) for v in xs], [round(L * v) for v in xt], val))
    print(f"L = {L}: smallest LP excess over the 1,728 routes: {min(v[3] for v in gauges):.4f} of L bits"
          f" (predicted error growth about 2^{L * min(v[3] for v in gauges):.0f} = {2.0 ** (L * min(v[3] for v in gauges)):.3g})")
    rows = []
    for draw in range(DRAWS):
        A = [[float(g.choice([-1.0, 1.0]) * math.ldexp(g.uniform(1, 2), L * (LA[p][k] - 1))) for k in range(4)] for p in range(4)]
        B = [[float(g.choice([-1.0, 1.0]) * math.ldexp(g.uniform(1, 2), L * (LB[k][q] - 1))) for q in range(4)] for k in range(4)]
        exact = [[sum(F(A[i][h]) * F(B[h][j]) for h in range(4)) for j in range(4)] for i in range(4)]
        G = [[sum(abs(F(A[i][h]) * F(B[h][j])) for h in range(4)) for j in range(4)] for i in range(4)]
        classical = float(eta([[sum(A[i][h] * B[h][j] for h in range(4)) for j in range(4)] for i in range(4)], exact, G))
        per_route = []
        for r, route in enumerate(full):
            R, Sg, T, val = gauges[r]
            trials = [(R, Sg, T), ([0] * 4, [0] * 4, [0] * 4)]
            for _ in range(6):
                j = g.integers(-L, L + 1, 12)
                trials.append(([a + int(b) for a, b in zip(R, j[:4])], [a + int(b) for a, b in zip(Sg, j[4:8])],
                               [a + int(b) for a, b in zip(T, j[8:])]))
            best = None
            for tr in trials:
                C = run(A, B, route, *tr)
                if C is None:
                    continue
                e = eta(C, exact, G)
                best = e if best is None or e < best else best
            per_route.append(float(best) if best < 10**300 else 1e300)
        arr = np.array(per_route)
        hard = arr.min()
        for r in np.argsort(arr)[:20]:
            R, Sg, T, _ = gauges[r]
            for _ in range(300):
                j = g.integers(-3 * L, 3 * L + 1, 12)
                C = run(A, B, full[r], [a + int(b) for a, b in zip(R, j[:4])], [a + int(b) for a, b in zip(Sg, j[4:8])],
                        [a + int(b) for a, b in zip(T, j[8:])])
                if C is not None:
                    e = eta(C, exact, G)
                    if e < hard:
                        hard = float(e)
        rows.append((classical, arr.min(), float(np.median(arr)), arr.max(), hard))
        print(f"L = {L} draw {draw}: classical {classical:.2e} | Strassen, 1,728 routes x 8 scalings: best {arr.min():.3g}, median {np.median(arr):.3g},"
              f" worst {arr.max():.3g} | after 6,000 more scalings on the 20 best routes: {hard:.3g}")
    s = np.array(rows)
    print(f"L = {L} SUMMARY: classical worst {s[:, 0].max():.2e}; best Strassen result on any draw {s[:, 4].min():.3g}; ratio to unit roundoff {s[:, 4].min() / 1.11e-16:.3g}")
