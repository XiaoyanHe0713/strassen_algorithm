"""Does the certified 4x4 obstruction show up as real binary64 error?

For every one of the 864 routes, run one Strassen level over 2x2 blocks (classical 2x2 leaves) with
several power-of-two scalings, including the scaling that minimises the largest ghost term, and measure
the componentwise error against the exact rational product.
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
from blockgap import LEFT, OUT, RIGHT, Solver
from certify import LA, LB

L = int(sys.argv[1]) if len(sys.argv) > 1 else 64
DRAWS = 5


def leaf(X, Y):
    """Classical 2x2 product in a fixed order, plain binary64."""
    return [[X[i][0] * Y[0][j] + X[i][1] * Y[1][j] for j in range(2)] for i in range(2)]


def add(X, Y, s):
    return [[X[i][j] + Y[i][j] if s > 0 else X[i][j] - Y[i][j] for j in range(2)] for i in range(2)]


def neg(X):
    return [[-v for v in row] for row in X]


def block(M, I, J):
    return [[M[2*I + i][2*J + j] for j in range(2)] for i in range(2)]


def strassen_blocks(A, B):
    prods = []
    for lt, rt in zip(LEFT, RIGHT):
        def form(M, terms):
            (I, J), s = terms[0]
            acc = block(M, I, J) if s > 0 else neg(block(M, I, J))
            for (I, J), s in terms[1:]:
                acc = add(acc, block(M, I, J), s)
            return acc
        prods.append(leaf(form(A, lt), form(B, rt)))
    C = [[0.0] * 4 for _ in range(4)]
    for (I, J), terms in OUT.items():
        t, s = terms[0]
        acc = prods[t] if s > 0 else neg(prods[t])
        for t, s in terms[1:]:
            acc = add(acc, prods[t], s)
        for i in range(2):
            for j in range(2):
                C[2*I + i][2*J + j] = acc[i][j]
    return C


def run(A, B, route, R, S_, T):
    rho, kap, gam = route
    rows, inner, cols = list(rho[0]) + list(rho[1]), list(kap[0]) + list(kap[1]), list(gam[0]) + list(gam[1])
    try:
        Ap = [[math.ldexp(A[p][k], R[p] + T[k]) for k in inner] for p in rows]
        Bp = [[math.ldexp(B[k][q], S_[q] - T[k]) for q in cols] for k in inner]
        Cp = strassen_blocks(Ap, Bp)
        C = [[0.0] * 4 for _ in range(4)]
        for a, p in enumerate(rows):
            for b, q in enumerate(cols):
                C[p][q] = math.ldexp(Cp[a][b], -R[p] - S_[q])
    except OverflowError:
        return None
    if not all(math.isfinite(v) for row in C for v in row):
        return None
    return C


def eta(C, exact, G):
    return max(abs(F(C[i][j]) - exact[i][j]) / G[i][j] for i in range(4) for j in range(4))


if __name__ == "__main__":
    S = Solver(2)
    la, lb = np.array(LA, float), np.array(LB, float)
    g = np.random.default_rng(31)
    # reduced gauge (partner differences) that minimises the largest ghost, per route
    best_gauge = []
    for r, (rho, kap, gam) in enumerate(S.routes):
        val, x, *_ = S.optimum(la, lb, r, want_dual=True)
        xr, xs, xt = x[:4], x[4:8], x[8:12]
        R = [0] * 4; Sg = [0] * 4; T = [0] * 4
        for i in range(2):
            R[rho[1][i]] = round(L * (xr[rho[1][i]] - xr[rho[0][i]]))
            Sg[gam[1][i]] = round(L * (xs[gam[1][i]] - xs[gam[0][i]]))
            T[kap[0][i]] = round(L * (xt[kap[0][i]] - xt[kap[1][i]]))
        best_gauge.append((R, Sg, T, val))
    summary = []
    for draw in range(DRAWS):
        A = [[float(g.choice([-1.0, 1.0]) * math.ldexp(g.uniform(1, 2), L * LA[p][k])) for k in range(4)] for p in range(4)]
        B = [[float(g.choice([-1.0, 1.0]) * math.ldexp(g.uniform(1, 2), L * LB[k][q])) for q in range(4)] for k in range(4)]
        exact = [[sum(F(A[i][h]) * F(B[h][j]) for h in range(4)) for j in range(4)] for i in range(4)]
        G = [[sum(abs(F(A[i][h]) * F(B[h][j])) for h in range(4)) for j in range(4)] for i in range(4)]
        classical = eta([[sum(A[i][h] * B[h][j] for h in range(4)) for j in range(4)] for i in range(4)], exact, G)
        per_route = []; overflow = 0
        for r, route in enumerate(S.routes):
            R, Sg, T, val = best_gauge[r]
            trials = [(R, Sg, T), ([0]*4, [0]*4, [0]*4)]
            for _ in range(6):                               # jitter the optimal scaling
                j = g.integers(-L, L + 1, 12)
                trials.append(([a + int(b) for a, b in zip(R, j[:4])], [a + int(b) for a, b in zip(Sg, j[4:8])],
                               [a + int(b) for a, b in zip(T, j[8:])]))
            best = None
            for tr in trials:
                C = run(A, B, route, *tr)
                if C is None:
                    overflow += 1; continue
                e = eta(C, exact, G)
                best = e if best is None or e < best else best
            per_route.append(best)
        arr = np.array([float(x) for x in per_route])
        k = int(np.argmin(arr))
        # harder attempt on the twenty most promising routes: 300 random scalings each
        hard = arr.min()
        for r in np.argsort(arr)[:20]:
            R, Sg, T, _ = best_gauge[r]
            for _ in range(300):
                j = g.integers(-3 * L, 3 * L + 1, 12)
                C = run(A, B, S.routes[r], [a + int(b) for a, b in zip(R, j[:4])], [a + int(b) for a, b in zip(Sg, j[4:8])],
                        [a + int(b) for a, b in zip(T, j[8:])])
                if C is not None:
                    hard = min(hard, float(eta(C, exact, G)))
        summary.append((float(classical), arr.min(), float(np.median(arr)), arr.max(), hard, overflow))
        print(f"draw {draw}: classical eta {float(classical):.2e} | Strassen over all 864 routes x 8 scalings:"
              f" best {arr.min():.3g} (route {k}, certified gap {best_gauge[k][3]:.2f} L), median {np.median(arr):.3g}, worst {arr.max():.3g}"
              f" | after 6000 extra random scalings on the 20 best routes: {hard:.3g} | overflowed runs {overflow}")
    s = np.array(summary)
    print(f"L = {L} bits: classical worst {s[:, 0].max():.2e}; best Strassen result found on any draw {s[:, 4].min():.3g};"
          f" on every draw the best route still had eta >= {s[:, 4].min():.3g}")
