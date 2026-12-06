"""Exact zeros in one level of block Strassen on 4x4 inputs: which sparsity patterns force fill-in?

A structural zero of the product is an output (i, j) with a_ih * b_hj structurally zero for every h.
A relabelling is EXACT for a pattern if every such output is returned as an exact 0 for all values.

Sufficient symbolic test.  Every computed quantity is a rounded expression tree.  Three rules are exact in
IEEE arithmetic for finite values:  x + 0 = x,  0 * x = 0,  x - x = 0  (same tree; + and * commutative,
negation exact so signs can be pulled out).  If the tree of an output reduces to 0 under these rules, the
output is exactly 0 for all values.

Three levels:
  F  fixed order of additions as in the paper (first term copied, later terms added in order)
  B  the best order of additions for each output block (same order for the four entries of a block)
  E  the best order of additions for every output entry separately (most permissive)

Usage: fill.py validate | fill.py run OUT.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT, arrangements

ARR = arrangements(2)
ROUTES = [(r, k, c) for r in ARR for k in ARR for c in ARR]
ROWS = [list(r[0]) + list(r[1]) for r, _, _ in ROUTES]
INNER = [list(k[0]) + list(k[1]) for _, k, _ in ROUTES]
COLS = [list(c[0]) + list(c[1]) for _, _, c in ROUTES]
LR = list(zip(LEFT, RIGHT))
OUT_ITEMS = list(OUT.items())


def tree_shapes(n):
    """All ways to add n terms pairwise, as nested tuples of positions (commutative, so unordered)."""
    def build(items):
        if len(items) == 1:
            yield items[0]; return
        for a, b in itertools.combinations(range(len(items)), 2):
            rest = [items[c] for c in range(len(items)) if c not in (a, b)]
            yield from build(rest + [(items[a], items[b])])
    def norm(t):
        if isinstance(t, int):
            return t
        l, r = norm(t[0]), norm(t[1])
        return (l, r) if repr(l) <= repr(r) else (r, l)
    return sorted({norm(t) for t in build(list(range(n)))}, key=repr)


SHAPES = {2: tree_shapes(2), 4: tree_shapes(4)}
assert len(SHAPES[4]) == 15 and len(SHAPES[2]) == 1


class Sym:
    """Hash-consed rounded expression trees.  A value is a signed integer: 0, or +-id of a tree."""
    def __init__(self):
        self.a = {}; self.m = {}; self.next = 33

    def add(self, x, y):
        if x == 0:
            return y
        if y == 0:
            return x
        if x == -y:
            return 0
        if abs(x) > abs(y):
            x, y = y, x
        s = 1
        if x < 0:
            x, y, s = -x, -y, -1
        v = self.a.get((x, y))
        if v is None:
            v = self.a[(x, y)] = self.next; self.next += 1
        return s * v

    def mul(self, x, y):
        if x == 0 or y == 0:
            return 0
        s = 1 if (x > 0) == (y > 0) else -1
        x, y = abs(x), abs(y)
        if x > y:
            x, y = y, x
        v = self.m.get((x, y))
        if v is None:
            v = self.m[(x, y)] = self.next; self.next += 1
        return s * v


def form(add, M, terms):
    (I, J), s = terms[0]
    acc = [s * M[2*I + i][2*J + j] for i in (0, 1) for j in (0, 1)]
    for (I, J), s in terms[1:]:
        acc = [add(acc[2*i + j], s * M[2*I + i][2*J + j]) for i in (0, 1) for j in (0, 1)]
    return acc


def products(sym, ZA, ZB, r):
    rows, inner, cols = ROWS[r], INNER[r], COLS[r]
    Ap = [[(1 + 4 * p + k) if ZA[p][k] else 0 for k in inner] for p in rows]
    Bp = [[(17 + 4 * k + q) if ZB[k][q] else 0 for q in cols] for k in inner]
    add, mul = sym.add, sym.mul
    prods = []
    for lt, rt in LR:
        S = form(add, Ap, lt); T = form(add, Bp, rt)
        prods.append([add(mul(S[0], T[0]), mul(S[1], T[2])), add(mul(S[0], T[1]), mul(S[1], T[3])),
                      add(mul(S[2], T[0]), mul(S[3], T[2])), add(mul(S[2], T[1]), mul(S[3], T[3]))])
    return prods


def zero_entries(zero, r):
    """For each output block: list of (entry index 0..3, original row, original column) that are structural zeros."""
    rows, cols = ROWS[r], COLS[r]
    out = []
    for (I, J), _ in OUT_ITEMS:
        out.append([(2*i + j, rows[2*I + i], cols[2*J + j]) for i in (0, 1) for j in (0, 1) if zero[rows[2*I + i]][cols[2*J + j]]])
    return out


def fixed_fill(sym, prods, zs):
    """Structural zeros (original coordinates) whose fixed-order tree does not reduce to 0."""
    bad = []
    add = sym.add
    for ((_, terms), entries) in zip(OUT_ITEMS, zs):
        for e, p, q in entries:
            acc = 0
            for t, s in terms:
                acc = add(acc, s * prods[t][e])
            if acc != 0:
                bad.append((p, q))
    return bad


def ev(sym, shape, vals):
    if isinstance(shape, int):
        return vals[shape]
    return sym.add(ev(sym, shape[0], vals), ev(sym, shape[1], vals))


def best_order_ok(sym, prods, zs):
    """(block level ok, entry level ok) for one route."""
    b_ok = e_ok = True
    for ((_, terms), entries) in zip(OUT_ITEMS, zs):
        if not entries:
            continue
        shapes = SHAPES[len(terms)]
        vals = [[s * prods[t][e] for t, s in terms] for e, _, _ in entries]
        good = [[ev(sym, sh, v) == 0 for sh in shapes] for v in vals]
        if not all(any(g) for g in good):
            return False, False
        if not any(all(g[k] for g in good) for k in range(len(shapes))):
            b_ok = False
    return b_ok, e_ok


def analyse(ZA, ZB, order):
    """Returns None if the product has no structural zero; else (index in order of first F-exact route or -1, b_exists, e_exists)."""
    zero = [[not any(ZA[i][h] and ZB[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
    if not any(any(row) for row in zero):
        return None
    for pos, r in enumerate(order):
        sym = Sym()
        if not fixed_fill(sym, products(sym, ZA, ZB, r), zero_entries(zero, r)):
            return pos, True, True
    b_exists = e_exists = False
    for r in order:
        sym = Sym()
        b, e = best_order_ok(sym, products(sym, ZA, ZB, r), zero_entries(zero, r))
        b_exists |= b; e_exists |= e
        if b_exists:
            break
    return -1, b_exists, e_exists


# ------------------------------------------------------------------ exhaustive run
ORDER = None
BS = None


def sorted_column_patterns():
    out = []
    for cols in itertools.combinations_with_replacement(range(16), 4):
        out.append([[(c >> i) & 1 for c in cols] for i in range(4)])
    return out


def canon_codes():
    seen = {}
    for code in range(1 << 16):
        Z = [[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)]
        best = None
        for cp in itertools.permutations(range(4)):
            key = tuple(sorted(tuple(row[k] for k in cp) for row in Z))
            if best is None or key < best:
                best = key
        seen.setdefault(best, code)
    return sorted(seen.values())


def init(order):
    global ORDER, BS
    ORDER = order; BS = sorted_column_patterns()


def work(code):
    ZA = [[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)]
    stats = {"nozero": 0, "first": 0, "later": 0, "tried": 0}
    obstructed = []
    for b, ZB in enumerate(BS):
        res = analyse(ZA, ZB, ORDER)
        if res is None:
            stats["nozero"] += 1; continue
        pos, bex, eex = res
        if pos < 0:
            obstructed.append((code, b, bex, eex))
        else:
            stats["first" if pos == 0 else "later"] += 1; stats["tried"] += pos + 1
    return stats, obstructed


def success_order(samples=300, seed=3):
    g = np.random.default_rng(seed)
    hits = np.zeros(len(ROUTES)); done = 0
    while done < samples:
        ZA = (g.random((4, 4)) < g.uniform(0.2, 0.8)).astype(int).tolist(); ZB = (g.random((4, 4)) < g.uniform(0.2, 0.8)).astype(int).tolist()
        zero = [[not any(ZA[i][h] and ZB[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
        if not any(any(row) for row in zero):
            continue
        done += 1
        for r in range(len(ROUTES)):
            sym = Sym()
            hits[r] += not fixed_fill(sym, products(sym, ZA, ZB, r), zero_entries(zero, r))
    return np.argsort(-hits, kind="stable").tolist(), hits / samples


def validate():
    """Symbolic verdict against binary64 on random patterns and values, every route, every structural zero."""
    from sparse_float import ROUTES as R2, strassen_routes
    assert R2 == ROUTES
    g = np.random.default_rng(8)
    exact_but_nonzero = inexact_always_zero = n_exact = n_inexact = 0
    pats = 0
    while pats < 150:
        ZA = (g.random((4, 4)) < g.uniform(0.2, 0.9)).astype(int); ZB = (g.random((4, 4)) < g.uniform(0.2, 0.9)).astype(int)
        zero = (ZA @ ZB) == 0
        if not zero.any():
            continue
        pats += 1
        ever = np.zeros((len(ROUTES), 4, 4), bool)
        for _ in range(8):
            A = ZA * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4)); B = ZB * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
            ever |= strassen_routes(A, B) != 0
        zl = zero.tolist(); za, zb = ZA.tolist(), ZB.tolist()
        for r in range(len(ROUTES)):
            sym = Sym()
            bad = set(fixed_fill(sym, products(sym, za, zb, r), zero_entries(zl, r)))
            for p in range(4):
                for q in range(4):
                    if not zl[p][q]:
                        continue
                    if (p, q) in bad:
                        n_inexact += 1; inexact_always_zero += not ever[r, p, q]
                    else:
                        n_exact += 1; exact_but_nonzero += bool(ever[r, p, q])
    print(f"validation on {pats} random patterns x 1,728 routes x 8 draws:")
    print(f"   outputs the symbolic test calls exact: {n_exact}; of these nonzero in binary64 at least once: {exact_but_nonzero} (must be 0)")
    print(f"   outputs the symbolic test calls not exact: {n_inexact}; of these zero in all 8 draws: {inexact_always_zero}")


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(); sys.exit()
    out = Path(sys.argv[2]); t0 = time.time()
    order, rate = success_order()
    print(f"route success rate (fixed order) on random patterns with structural zeros: best {rate.max():.2f}, median {np.median(rate):.2f}")
    reps = canon_codes()
    with Pool(12, initializer=init, initargs=(order,)) as pool:
        res = pool.map(work, reps, chunksize=1)
    stats = {}; obstructed = []
    for s, o in res:
        for k, v in s.items():
            stats[k] = stats.get(k, 0) + v
        obstructed += o
    print(f"pairs: {len(reps) * 3876}; without structural zeros in the product: {stats['nozero']}; exact on the first route tried: {stats['first']};"
          f" exact on a later route: {stats['later']}; elapsed {time.time() - t0:.0f} s")
    print(f"pairs with NO exact route, fixed order (F): {len(obstructed)}; also none with the best order per block (B): {sum(1 for x in obstructed if not x[2])};"
          f" also none with the best order per entry (E): {sum(1 for x in obstructed if not x[3])}")
    out.write_text(json.dumps({"stats": stats, "obstructed": obstructed}))
