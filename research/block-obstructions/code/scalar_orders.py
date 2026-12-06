"""Scalar 2x2 exact zeros: binary64 witnesses for EVERY order of the output additions.

scalar_fill.py shows symbolically that 20 pattern pairs have no exact relabelling, whichever order the
additions of the output formulas are done in, and exhibits binary64 fill for the fixed order.  This script
supplies the witnesses for the other orders: for each of the 20 pattern pairs and each of the 8 relabellings
it looks for a structurally zero output which, for each of the 15 orders (1 order for the two-term outputs),
comes out nonzero for some random binary64 input.
Usage: scalar_orders.py [draws]
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT
from fill import SHAPES
from scalar_fill import ROUTES, verdict


def float_products(A, B, route):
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
    return prods


def fev(shape, vals):
    if isinstance(shape, int):
        return vals[shape]
    return fev(shape[0], vals) + fev(shape[1], vals)


if __name__ == "__main__":
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    g = np.random.default_rng(5)
    pats = list(itertools.product((0, 1), repeat=4))
    total = confirmed = 0
    for pa in pats:
        for pb in pats:
            za, zb = [list(pa[:2]), list(pa[2:])], [list(pb[:2]), list(pb[2:])]
            zero = [[not any(za[i][h] and zb[h][j] for h in (0, 1)) for j in (0, 1)] for i in (0, 1)]
            if not any(map(any, zero)) or any(verdict(za, zb, r)[1] for r in ROUTES):
                continue
            total += 1
            # filled[route][output block][order] = some draw gave a nonzero value at this structural zero
            filled = {(r, IJ): [False] * len(SHAPES[len(terms)]) for r in ROUTES for IJ, terms in OUT.items()}
            for _ in range(draws):
                A = [[za[i][k] * float(g.uniform(1, 2) * g.choice([-1, 1])) for k in (0, 1)] for i in (0, 1)]
                B = [[zb[k][j] * float(g.uniform(1, 2) * g.choice([-1, 1])) for j in (0, 1)] for k in (0, 1)]
                for r in ROUTES:
                    prods = float_products(A, B, r)
                    for (I, J), terms in OUT.items():
                        if not zero[I ^ r[0]][J ^ r[2]]:
                            continue
                        vals = [prods[t] if sg > 0 else -prods[t] for t, sg in terms]
                        for n, sh in enumerate(SHAPES[len(terms)]):
                            if fev(sh, vals) != 0:
                                filled[(r, (I, J))][n] = True
            refuted = sum(any(zero[I ^ r[0]][J ^ r[2]] and all(filled[(r, (I, J))]) for (I, J) in OUT) for r in ROUTES)
            confirmed += refuted == 8
            print(f"A {za} B {zb}: relabellings with an output that fills under every order of additions: {refuted} of 8")
    print(f"pattern pairs with no symbolically exact relabelling for any order: {total};"
          f" confirmed in binary64 for every relabelling and every order: {confirmed}")
