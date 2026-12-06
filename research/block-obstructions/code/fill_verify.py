"""Read the exhaustive exact-zero classification, group it into classes, and confirm fill in binary64.

For a pattern with no symbolically exact route, "confirmed" means: for EVERY one of the 1,728 relabellings
there are concrete values for which a structural zero comes back nonzero (so no relabelling is safe).
Usage: fill_verify.py fill.json [draws]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import LEFT, OUT, RIGHT
from fill import ROUTES, SHAPES, sorted_column_patterns
from sparse_float import COLS, INNER, ROWS, form, leaf

PERMS = list(itertools.permutations(range(4)))
FIXED4 = (((0, 1), 2), 3)


def canon(za, zb):
    key = None
    for kp in PERMS:
        rows = tuple(sorted(tuple(za[p][k] for k in kp) for p in range(4)))
        cols = tuple(sorted(tuple(zb[k][q] for k in kp) for q in range(4)))
        if key is None or (rows, cols) < key:
            key = (rows, cols)
    return key


def orbit_size(za, zb):
    total = set()
    for kp in PERMS:
        a_rows = [tuple(za[p][k] for k in kp) for p in range(4)]
        b_rows = [tuple(zb[k][q] for q in range(4)) for k in kp]
        a_set = {tuple(a_rows[p] for p in rp) for rp in PERMS}
        b_set = {tuple(tuple(row[q] for q in cp) for row in b_rows) for cp in PERMS}
        total |= {(a, b) for a in a_set for b in b_set}
    return len(total)


def evf(shape, vals):
    if isinstance(shape, int):
        return vals[shape]
    return evf(shape[0], vals) + evf(shape[1], vals)


def float_fill(ZA, ZB, draws, g):
    """Per route, over `draws` random value sets.
    Returns (unsafe_F, unsafe_B, unsafe_E, most routes filling in one draw under F, witness values for that draw)."""
    zero = (ZA @ ZB) == 0
    nR = len(ROUTES)
    masks = {}
    for (I, J), _ in OUT.items():
        masks[(I, J)] = zero[ROWS[:, 2*I:2*I+2][:, :, None], COLS[:, 2*J:2*J+2][:, None, :]]      # (routes, 2, 2)
    ever = {blk: np.zeros((len(SHAPES[len(terms)]), nR, 2, 2), bool) for blk, terms in OUT.items()}
    everF = np.zeros(nR, bool); most = (-1, None, None)
    for _ in range(draws):
        A = ZA * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
        B = ZB * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
        Ap = A[ROWS[:, :, None], INNER[:, None, :]]; Bp = B[INNER[:, :, None], COLS[:, None, :]]
        prods = [leaf(form(Ap, lt), form(Bp, rt)) for lt, rt in zip(LEFT, RIGHT)]
        fillF = np.zeros(nR, bool)
        for blk, terms in OUT.items():
            vals = [prods[t] if s > 0 else -prods[t] for t, s in terms]
            for k, sh in enumerate(SHAPES[len(terms)]):
                nz = (evf(sh, vals) != 0) & masks[blk]
                ever[blk][k] |= nz
                if len(terms) == 2 or sh == FIXED4:
                    fillF |= nz.any(axis=(1, 2))
        everF |= fillF
        if fillF.sum() > most[0]:
            most = (int(fillF.sum()), A.copy(), B.copy())
    unsafeB = np.zeros(nR, bool); unsafeE = np.zeros(nR, bool)
    for blk in OUT:
        e = ever[blk]
        unsafeE |= e.all(axis=0).any(axis=(1, 2))                 # an entry that fills under every order
        unsafeB |= e.any(axis=(2, 3)).all(axis=0)                 # every order fills somewhere in the block
    return everF, unsafeB, unsafeE, most


DRAWS = 30


def one_class(item):
    idx, za, zb, bex, eex = item
    ZA, ZB = np.array(za), np.array(zb)
    uF, uB, uE, most = float_fill(ZA, ZB, DRAWS, np.random.default_rng(2026 + idx))
    degenerate = not (ZA.any(axis=1).all() and ZA.any(axis=0).all() and ZB.any(axis=1).all() and ZB.any(axis=0).all())
    return dict(za=za, zb=zb, nnz=int(ZA.sum() + ZB.sum()), zeros=int(((ZA @ ZB) == 0).sum()), size=orbit_size(za, zb),
                degenerate=bool(degenerate), sym_B=not bex, sym_E=not eex, num_F=int(uF.sum()), num_B=int(uB.sum()), num_E=int(uE.sum()),
                most=most[0], tkey=repr(canon(ZB.T.tolist(), ZA.T.tolist())), key=repr(canon(za, zb)), wA=most[1].tolist(), wB=most[2].tolist())


def summary(rows, label, nR):
    conf = [d for d in rows if d["num_F"] == nR]
    print(f"{label}: {len(rows)} classes, {sum(d['size'] for d in rows)} labelled patterns ({100 * sum(d['size'] for d in rows) / (1 << 32):.4f}% of all)")
    print(f"   binary64 confirms (every one of the {nR} routes filled at least once in {DRAWS} draws): {len(conf)} classes;"
          f" not confirmed: {len(rows) - len(conf)} classes with {sum(d['size'] for d in rows if d['num_F'] < nR)} labelled patterns")
    print(f"   classes by number of nonzeros: {dict(sorted(Counter(d['nnz'] for d in rows).items()))}")
    print(f"   no exact route even with the best order per block: symbolic {sum(d['sym_B'] for d in rows)}, binary64 {sum(d['num_B'] == nR for d in rows)};"
          f" per entry: symbolic {sum(d['sym_E'] for d in rows)}, binary64 {sum(d['num_E'] == nR for d in rows)}")
    for d in rows[:6]:
        print(f"   nnz {d['nnz']}, structural zeros {d['zeros']}, class size {d['size']}: A {d['za']} B {d['zb']} | routes filling: fixed {d['num_F']}, block order {d['num_B']},"
              f" entry order {d['num_E']}; most in one draw {d['most']}")


if __name__ == "__main__":
    from multiprocessing import Pool
    data = json.loads(Path(sys.argv[1]).read_text())
    BS = sorted_column_patterns()
    assert FIXED4 in SHAPES[4]
    classes = {}
    for code, b, bex, eex in data["obstructed"]:
        za = [[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)]
        zb = BS[b]
        classes.setdefault(canon(za, zb), (za, zb, bex, eex))
    print(f"{len(data['obstructed'])} representatives with no symbolically exact route -> {len(classes)} classes")
    items = [(i, za, zb, bex, eex) for i, (za, zb, bex, eex) in enumerate(classes.values())]
    with Pool(12) as pool:
        rows = pool.map(one_class, items, chunksize=4)
    rows.sort(key=lambda d: (d["nnz"], d["za"], d["zb"]))
    nR = len(ROUTES)
    keys = {d["key"] for d in rows}
    print(f"closed under transposition (A, B) -> (B^T, A^T): {all(d['tkey'] in keys for d in rows)}")
    summary(rows, "ALL patterns with no exact route", nR)
    summary([d for d in rows if not d["degenerate"]], "of these, NO zero row or column in A or B", nR)
    summary([d for d in rows if d["degenerate"]], "of these, some zero row or column", nR)
    Path(sys.argv[1]).with_name("fill_classes.json").write_text(json.dumps(rows))
