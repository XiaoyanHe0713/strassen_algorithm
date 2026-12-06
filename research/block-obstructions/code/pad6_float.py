"""Binary64 confirmation: the two-level 4x4 counterexample, zero-padded to 6x6 and run through one Strassen
level over 3x3 blocks on a given relabelling, with the power-of-two scaling from a linear program.

Usage: pad6_float.py "rows" "inner" "cols"     (each a pairing [[half-0 labels], [half-1 labels]])
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT
from probe import Sampler

LA = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
LB = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]]


def strassen(A, B, n):
    """One Strassen level over n-by-n blocks of 2n-by-2n lists of floats; classical leaves, fixed order."""
    blk = lambda M, I, J: [[M[n*I + i][n*J + j] for j in range(n)] for i in range(n)]
    add = lambda X, Y, s: [[X[i][j] + Y[i][j] if s > 0 else X[i][j] - Y[i][j] for j in range(n)] for i in range(n)]
    neg = lambda X: [[-v for v in row] for row in X]

    def form(M, terms):
        (I, J), s = terms[0]
        acc = blk(M, I, J) if s > 0 else neg(blk(M, I, J))
        for (I, J), s in terms[1:]:
            acc = add(acc, blk(M, I, J), s)
        return acc

    def leaf(X, Y):
        out = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                acc = X[i][0] * Y[0][j]
                for h in range(1, n):
                    acc = acc + X[i][h] * Y[h][j]
                out[i][j] = acc
        return out
    prods = [leaf(form(A, lt), form(B, rt)) for lt, rt in zip(LEFT, RIGHT)]
    C = [[0.0] * (2 * n) for _ in range(2 * n)]
    for (I, J), terms in OUT.items():
        t, s = terms[0]
        acc = prods[t] if s > 0 else neg(prods[t])
        for t, s in terms[1:]:
            acc = add(acc, prods[t], s)
        for i in range(n):
            for j in range(n):
                C[n*I + i][n*J + j] = acc[i][j]
    return C


def best_scaling(rho, kap, gam):
    """LP over all 18 exponents: minimise the largest excess of a ghost with real inputs and a real output."""
    S = Sampler(3); sp = S.sp
    rho, kap, gam = np.array(rho), np.array(kap), np.array(gam)
    oi = rho[sp[:, 0], sp[:, 2]]; oj = gam[sp[:, 1], sp[:, 3]]
    p = rho[sp[:, 4], sp[:, 2]]; q = gam[sp[:, 7], sp[:, 3]]
    k = kap[sp[:, 5], sp[:, 8]]; l = kap[sp[:, 6], sp[:, 8]]
    la, lb = np.array(LA, float), np.array(LB, float)
    m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
    rows, rhs = [], []
    for t in range(len(sp)):
        if max(oi[t], oj[t], p[t], q[t], k[t], l[t]) >= 4:
            continue
        row = np.zeros(19)
        row[p[t]] += 1; row[oi[t]] -= 1; row[6 + q[t]] += 1; row[6 + oj[t]] -= 1; row[12 + k[t]] += 1; row[12 + l[t]] -= 1; row[18] = -1
        rows.append(row); rhs.append(-(la[p[t], k[t]] + lb[l[t], q[t]] - m[oi[t], oj[t]]))
    cost = np.zeros(19); cost[18] = 1
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(-8, 8)] * 18 + [(0, None)], method="highs")
    return res.x[:6], res.x[6:12], res.x[12:18], res.x[18], len(rows)


if __name__ == "__main__":
    rho, kap, gam = (eval(a) for a in sys.argv[1:4])
    xr, xs, xt, g, cnt = best_scaling(rho, kap, gam)
    print(f"route rows {rho} inner {kap} cols {gam}: LP excess {g:.6f} over {cnt} ghost paths with real inputs and outputs")
    print("   scaling exponents (units of L): rows", np.round(xr[:4], 3).tolist(), "cols", np.round(xs[:4], 3).tolist(), "inner", np.round(xt[:4], 3).tolist())
    rows = [x for half in rho for x in half]; inner = [x for half in kap for x in half]; cols = [x for half in gam for x in half]
    rng = np.random.default_rng(5)
    for L in (20, 40, 64, 100, 200):
        R = [round(L * v) for v in xr]; Sg = [round(L * v) for v in xs]; T = [round(L * v) for v in xt]
        worst = F(0); worst_c = F(0); worst_u = F(0)
        for draw in range(20):
            A = [[float(rng.choice([-1.0, 1.0]) * math.ldexp(rng.uniform(1, 2), L * (LA[p][k] - 1))) for k in range(4)] for p in range(4)]
            B = [[float(rng.choice([-1.0, 1.0]) * math.ldexp(rng.uniform(1, 2), L * (LB[k][q] - 1))) for q in range(4)] for k in range(4)]
            exact = [[sum(F(A[i][h]) * F(B[h][j]) for h in range(4)) for j in range(4)] for i in range(4)]
            G = [[sum(abs(F(A[i][h]) * F(B[h][j])) for h in range(4)) for j in range(4)] for i in range(4)]
            A6 = [[A[p][k] if p < 4 and k < 4 else 0.0 for k in range(6)] for p in range(6)]
            B6 = [[B[k][q] if k < 4 and q < 4 else 0.0 for q in range(6)] for k in range(6)]
            for scaled, store in ((True, "s"), (False, "u")):
                r_, s_, t_ = (R, Sg, T) if scaled else ([0] * 6, [0] * 6, [0] * 6)
                Ap = [[math.ldexp(A6[p][k], r_[p] + t_[k]) for k in inner] for p in rows]
                Bp = [[math.ldexp(B6[k][q], s_[q] - t_[k]) for q in cols] for k in inner]
                Cp = strassen(Ap, Bp, 3)
                C = [[0.0] * 6 for _ in range(6)]
                for a, p in enumerate(rows):
                    for b, q in enumerate(cols):
                        C[p][q] = math.ldexp(Cp[a][b], -r_[p] - s_[q])
                e = max(abs(F(C[i][j]) - exact[i][j]) / G[i][j] for i in range(4) for j in range(4))
                if scaled:
                    worst = max(worst, e)
                else:
                    worst_u = max(worst_u, e)
            cl = [[sum(A[i][h] * B[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
            worst_c = max(worst_c, max(abs(F(cl[i][j]) - exact[i][j]) / G[i][j] for i in range(4) for j in range(4)))
        print(f"   L = {L}: worst componentwise error over 20 draws: padded Strassen with scaling {float(worst):.2e}, without scaling {float(worst_u):.2e}, classical {float(worst_c):.2e}")
