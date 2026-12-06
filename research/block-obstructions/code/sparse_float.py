"""Actual (not just predicted) fill.  A is a permutation matrix with entries exactly 1, so the true product
is B with its rows reordered: every structural zero of B must come back as exactly 0.

All 1,728 labelled relabellings are run in binary64 (operation order as in the paper: first term of each
sum copied or negated, later terms accumulated in order; classical 2x2 leaves x0*y0 + x1*y1)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT, arrangements

ARR = arrangements(2)
ROUTES = [(r, k, c) for r in ARR for k in ARR for c in ARR]
ROWS = np.array([list(r[0]) + list(r[1]) for r, _, _ in ROUTES])
INNER = np.array([list(k[0]) + list(k[1]) for _, k, _ in ROUTES])
COLS = np.array([list(c[0]) + list(c[1]) for _, _, c in ROUTES])


def blk(M, I, J):
    return M[:, 2*I:2*I+2, 2*J:2*J+2]


def form(M, terms):
    (I, J), s = terms[0]
    acc = blk(M, I, J).copy() if s > 0 else -blk(M, I, J)
    for (I, J), s in terms[1:]:
        acc = acc + blk(M, I, J) if s > 0 else acc - blk(M, I, J)
    return acc


def leaf(X, Y):
    out = np.empty_like(X)
    for i in range(2):
        for j in range(2):
            out[:, i, j] = X[:, i, 0] * Y[:, 0, j] + X[:, i, 1] * Y[:, 1, j]
    return out


def strassen_routes(A, B, Rs=None, Ss=None, Ts=None):
    """Block Strassen on every route.  Returns the result in ORIGINAL coordinates, shape (routes, 4, 4).
    Optional integer power-of-two gauges per route, given in slot coordinates, shape (routes, 4)."""
    Ap = A[ROWS[:, :, None], INNER[:, None, :]]
    Bp = B[INNER[:, :, None], COLS[:, None, :]]
    if Rs is not None:
        Ap = np.ldexp(Ap, Rs[:, :, None] + Ts[:, None, :])
        Bp = np.ldexp(Bp, Ss[:, None, :] - Ts[:, :, None])
    prods = [leaf(form(Ap, lt), form(Bp, rt)) for lt, rt in zip(LEFT, RIGHT)]
    Cp = np.empty_like(Ap)
    for (I, J), terms in OUT.items():
        t, s = terms[0]
        acc = prods[t].copy() if s > 0 else -prods[t]
        for t, s in terms[1:]:
            acc = acc + prods[t] if s > 0 else acc - prods[t]
        Cp[:, 2*I:2*I+2, 2*J:2*J+2] = acc
    if Rs is not None:
        Cp = np.ldexp(Cp, -Rs[:, :, None] - Ss[:, None, :])
    C = np.empty_like(Cp)
    r = np.arange(len(ROUTES))[:, None, None]
    C[r, ROWS[:, :, None], COLS[:, None, :]] = Cp
    return C


def judge(C, exact):
    """Per route: largest |value| at a structural zero, largest relative error at a nonzero entry."""
    zero = exact == 0
    leak = np.abs(C[:, zero]).max(axis=1) if zero.any() else np.zeros(len(C))
    rel = (np.abs(C[:, ~zero] - exact[~zero]) / np.abs(exact[~zero])).max(axis=1)
    return leak, rel


if __name__ == "__main__":
    pattern = np.array(eval(sys.argv[1])) if len(sys.argv) > 1 else np.array([[0, 0, 0, 1], [1, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0]])
    A = np.eye(4)
    g = np.random.default_rng(12)
    print("B pattern:", pattern.tolist(), "| nonzeros:", int(pattern.sum()))
    ever_leak = np.zeros(len(ROUTES), bool); always_ok = np.ones(len(ROUTES), bool)
    best_draw = None
    for draw in range(40):
        B = pattern * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
        C = strassen_routes(A, B)
        leak, rel = judge(C, B)
        ever_leak |= leak > 0
        always_ok &= (leak == 0) & (rel <= 1e-13)
        n = int((leak > 0).sum())
        if best_draw is None or n > best_draw[0]:
            best_draw = (n, B.copy(), float(leak.min()), float(leak.max()), float(rel.max()))
    print(f"no scaling, 40 random draws: routes that never fill and stay accurate: {int(always_ok.sum())} of {len(ROUTES)};"
          f" routes that filled in at least one draw: {int(ever_leak.sum())}")
    print(f"best single draw: {best_draw[0]} of {len(ROUTES)} routes return a nonzero at a structural zero"
          f" (smallest such value {best_draw[2]:.2e}, largest {best_draw[3]:.2e}; worst relative error at nonzero entries {best_draw[4]:.2e})")
    # scalings: moderate and extreme power-of-two gauges, fresh for every route
    ok_any = np.zeros(len(ROUTES), bool)
    tried = 0
    for scale in (2, 8, 30, 60, 200):
        for rep in range(40):
            B = pattern * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
            Rs, Ss, Ts = (g.integers(-scale, scale + 1, (len(ROUTES), 4)) for _ in range(3))
            C = strassen_routes(A, B, Rs, Ss, Ts)
            leak, rel = judge(C, B)
            ok_any |= (leak == 0) & (rel <= 1e-13); tried += 1
    print(f"with random power-of-two scalings ({tried} per route, exponents up to +-200):"
          f" routes that ever returned exact zeros AND accurate nonzeros: {int(ok_any.sum())}")
    if ok_any.any():
        r = int(np.flatnonzero(ok_any)[0]); print("   example route:", ROUTES[r])
