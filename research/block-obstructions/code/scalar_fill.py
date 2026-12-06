"""Exact zeros for scalar 2x2 Strassen: all 256 sparsity patterns, all 8 labelled relabellings
(swap the two rows, the two contracted indices, the two columns).  Symbolic test as in fill.py, then binary64.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT
from fill import SHAPES, Sym, ev

ROUTES = list(itertools.product((0, 1), repeat=3))          # (row swap, inner swap, column swap)
NAMES = {0: "M1", 1: "M2", 2: "M3", 3: "M4", 4: "M5", 5: "M6", 6: "M7"}


def sym_products(sym, za, zb, route):
    rs, ks, cs = route
    Ap = [[(1 + 2 * (i ^ rs) + (k ^ ks)) if za[i ^ rs][k ^ ks] else 0 for k in (0, 1)] for i in (0, 1)]
    Bp = [[(5 + 2 * (k ^ ks) + (j ^ cs)) if zb[k ^ ks][j ^ cs] else 0 for j in (0, 1)] for k in (0, 1)]
    prods = []
    for lt, rt in zip(LEFT, RIGHT):
        s = 0
        for (I, J), sg in lt:
            s = sym.add(s, sg * Ap[I][J])
        t = 0
        for (I, J), sg in rt:
            t = sym.add(t, sg * Bp[I][J])
        prods.append(sym.mul(s, t))
    return prods


def verdict(za, zb, route):
    """(fixed order exact, some order exact) over all structural zeros of the product."""
    rs, ks, cs = route
    sym = Sym(); prods = sym_products(sym, za, zb, route)
    f_ok = e_ok = True
    for (I, J), terms in OUT.items():
        i, j = I ^ rs, J ^ cs
        if any(za[i][h] and zb[h][j] for h in (0, 1)):
            continue
        vals = [s * prods[t] for t, s in terms]
        acc = 0
        for v in vals:
            acc = sym.add(acc, v)
        f_ok &= acc == 0
        e_ok &= any(ev(sym, sh, vals) == 0 for sh in SHAPES[len(terms)])
    return f_ok, e_ok


def float_run(A, B, route):
    rs, ks, cs = route
    Ap = [[A[i ^ rs][k ^ ks] for k in (0, 1)] for i in (0, 1)]
    Bp = [[B[k ^ ks][j ^ cs] for j in (0, 1)] for k in (0, 1)]
    prods = []
    for lt, rt in zip(LEFT, RIGHT):
        (I, J), sg = lt[0]; s = Ap[I][J] if sg > 0 else -Ap[I][J]
        for (I, J), sg in lt[1:]:
            s = s + Ap[I][J] if sg > 0 else s - Ap[I][J]
        (I, J), sg = rt[0]; t = Bp[I][J] if sg > 0 else -Bp[I][J]
        for (I, J), sg in rt[1:]:
            t = t + Bp[I][J] if sg > 0 else t - Bp[I][J]
        prods.append(s * t)
    C = [[0.0, 0.0], [0.0, 0.0]]
    for (I, J), terms in OUT.items():
        t, sg = terms[0]; acc = prods[t] if sg > 0 else -prods[t]
        for t, sg in terms[1:]:
            acc = acc + prods[t] if sg > 0 else acc - prods[t]
        C[I ^ rs][J ^ cs] = acc
    return C


if __name__ == "__main__":
    g = np.random.default_rng(3)
    pats = list(itertools.product((0, 1), repeat=4))
    with_zero = obstructed_F = obstructed_E = 0
    listed = []
    for pa in pats:
        for pb in pats:
            za, zb = [list(pa[:2]), list(pa[2:])], [list(pb[:2]), list(pb[2:])]
            zero = [[not any(za[i][h] and zb[h][j] for h in (0, 1)) for j in (0, 1)] for i in (0, 1)]
            if not any(map(any, zero)):
                continue
            with_zero += 1
            v = [verdict(za, zb, r) for r in ROUTES]
            # binary64: does every route fill for some values?
            filled = [False] * 8
            for _ in range(40):
                A = [[za[i][k] * float(g.uniform(1, 2) * g.choice([-1, 1])) for k in (0, 1)] for i in (0, 1)]
                B = [[zb[k][j] * float(g.uniform(1, 2) * g.choice([-1, 1])) for j in (0, 1)] for k in (0, 1)]
                for n, r in enumerate(ROUTES):
                    C = float_run(A, B, r)
                    filled[n] |= any(zero[i][j] and C[i][j] != 0 for i in (0, 1) for j in (0, 1))
            assert all(not (f and filled[n]) for n, (f, _) in enumerate(v)), "symbolically exact route filled"
            if not any(f for f, _ in v):
                obstructed_F += 1
                obstructed_E += not any(e for _, e in v)
                listed.append((sum(pa) + sum(pb), za, zb, sum(filled), not any(e for _, e in v)))
    print(f"scalar 2x2: {with_zero} of 256 pattern pairs have a structural zero in the product")
    print(f"   no exact relabelling with the fixed order of additions: {obstructed_F}; none with any order of additions: {obstructed_E}")
    for nnz, za, zb, nf, e in sorted(listed):
        print(f"   nonzeros {nnz}: A {za} B {zb} | routes that filled in binary64: {nf} of 8 | holds for any order: {e}")
