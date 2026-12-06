"""Exact certificate that one explicit 4x4 pair defeats every block route under every diagonal scaling.

For each route the certificate is a short list of routed monomials whose gauge coefficient vectors (in the
full 12-dimensional row/column/inner scaling space) add up to zero.  Their average log-excess is then a
lower bound on the worst excess for EVERY scaling.  All arithmetic below is in Python integers/Fractions.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import Solver, coefficient_matrix, path_index
from cyclegap import CycleSolver

# log-magnitudes in units of L bits:  |A[p,k]| = 2^(L*LA[p][k]),  |B[k,q]| = 2^(L*LB[k][q])
LA = [[0, 0, 4, 4], [1, 0, 0, 0], [0, 3, 0, 4], [0, 3, 3, 0]]
LB = [[4, 0, 0, 0], [0, 4, 0, 1], [0, 0, 4, 1], [0, 1, 0, 3]]

if __name__ == "__main__":
    n = 2
    C = CycleSolver(n)
    la, lb = np.array(LA, float), np.array(LB, float)
    m = [[max(LA[i][h] + LB[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
    print("classical peak exponents m =", m)
    bounds = []
    lengths = Counter()
    for r, route in enumerate(C.routes):
        idx = path_index(route, n)                       # (out_row, out_col, p, k, l, q, sign), my first solver's enumerator
        co = coefficient_matrix(idx, n)                  # full 12-dim gauge coefficients, integers
        const = [LA[p][k] + LB[l][q] - m[i][j] for i, j, p, k, l, q, _ in idx.tolist()]
        # which cycle does the fast solver propose?
        value, cyc = C.certificate(la, lb, r)
        chosen = []
        for a in range(len(cyc)):
            v, u = cyc[a], cyc[(a + 1) % len(cyc)]       # edge v -> u
            cand = [t for t in range(len(idx)) if C.sp[t, 10] == v and C.sp[t, 9] == u]
            chosen.append(max(cand, key=lambda t: const[t]))
        total = np.zeros(co.shape[1], dtype=np.int64)
        for t in chosen:
            total += co[t]
        assert not total.any(), "gauge coefficients do not cancel"
        bound = F(sum(const[t] for t in chosen), len(chosen))
        assert abs(float(bound) - value) < 1e-12
        bounds.append(bound); lengths[len(chosen)] += 1
    print(f"routes: {len(bounds)}; every certificate cancels exactly; smallest lower bound {min(bounds)}, largest {max(bounds)}")
    print("lower-bound values over routes:", dict(sorted(Counter(map(str, bounds)).items(), key=lambda kv: F(kv[0]))))
    print("certificate lengths (number of monomials):", dict(sorted(lengths.items())))

    # independent cross-check with the general linear program (different formulation, HiGHS)
    S = Solver(n)
    lp = np.array([S.optimum(la, lb, r) for r in range(len(S.routes))])
    print(f"LP over the full 12-variable scaling space: smallest optimum {lp.min():.6f}, largest {lp.max():.6f},"
          f" largest |LP - certificate| {np.abs(lp - np.array([float(b) for b in bounds])).max():.2e}")
    half = [r for r, (rho, kap, gam) in enumerate(C.routes)
            if rho == ((0, 1), (2, 3)) and kap in (((0, 1), (2, 3)), ((2, 3), (0, 1))) and gam in (((0, 1), (2, 3)), ((2, 3), (0, 1)))]
    print("the paper's four half-swap routes on the natural blocking:", [str(bounds[r]) for r in half])
    r = int(np.argmin(lp)); value, cyc = C.certificate(la, lb, r)
    print("example: best route", C.routes[r], "certificate cycle", [C.node_name(x) for x in cyc], "mean", value)
