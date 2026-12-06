"""Exact zeros, judged by ACTUAL binary64 results (no scaling):
a route is "clean" for a draw if every structural zero comes back as exactly 0 and every other entry
has componentwise error <= 1e-12.  A pattern is an obstruction if no route is clean in every draw.

Part 1: A = permutation matrix with generic nonzero values, B over all 65,536 patterns (exhaustive).
Part 2: random general patterns for A and B.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_float import ROUTES, strassen_routes

DRAWS = 6


def clean_routes(ZA, ZB, g, draws=DRAWS):
    """Boolean per route: clean in every draw.  Also the largest number of unclean routes in a single draw."""
    zero = (ZA.astype(int) @ ZB.astype(int)) == 0
    always = np.ones(len(ROUTES), bool); most = 0
    for _ in range(draws):
        A = ZA * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
        B = ZB * g.uniform(1, 2, (4, 4)) * g.choice([-1.0, 1.0], (4, 4))
        C = strassen_routes(A, B)
        ref = A @ B; G = np.abs(A) @ np.abs(B)
        ok = np.ones(len(ROUTES), bool)
        if zero.any():
            ok &= (C[:, zero] == 0).all(axis=1)
        if (~zero).any():
            ok &= (np.abs(C[:, ~zero] - ref[~zero]) / G[~zero]).max(axis=1) <= 1e-12
        always &= ok; most = max(most, int((~ok).sum()))
        if not always.any() and draws > 2:
            pass
    return always, most


def perm_task(chunk):
    lo, hi = chunk
    g = np.random.default_rng(lo + 5)
    ZA = np.eye(4, dtype=int)
    out = []
    for code in range(lo, hi):
        ZB = np.array([(code >> t) & 1 for t in range(16)], int).reshape(4, 4)
        always, most = clean_routes(ZA, ZB, g)
        if not always.any():
            out.append((code, int(ZB.sum()), most))
    return hi - lo, out


def general_task(task):
    density, seed, count = task
    g = np.random.default_rng(seed)
    found = []; tested = 0
    while tested < count:
        ZA = (g.random((4, 4)) < density).astype(int); ZB = (g.random((4, 4)) < density).astype(int)
        if not (ZA.any(axis=1).all() and ZA.any(axis=0).all() and ZB.any(axis=1).all() and ZB.any(axis=0).all()):
            continue
        tested += 1
        always, most = clean_routes(ZA, ZB, g)
        if not always.any():
            found.append((int(ZA.sum() + ZB.sum()), ZA.tolist(), ZB.tolist(), most))
    return density, tested, found


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with Pool(12) as pool:
        step = 1024
        res = pool.map(perm_task, [(lo, lo + step) for lo in range(0, 1 << 16, step)], chunksize=1)
        obs = [x for _, lst in res for x in lst]
        print(f"A = permutation matrix: {sum(n for n, _ in res)} patterns of B; patterns with no clean route: {len(obs)}")
        if obs:
            k = min(x[1] for x in obs)
            mins = [x for x in obs if x[1] == k]
            print(f"   sparsest have {k} nonzeros ({len(mins)} patterns); e.g. code {mins[0][0]}:",
                  np.array([(mins[0][0] >> t) & 1 for t in range(16)]).reshape(4, 4).tolist(),
                  "| most routes failing in one draw:", max(x[2] for x in mins))
            print("   count by nonzeros:", {kk: sum(1 for x in obs if x[1] == kk) for kk in sorted({x[1] for x in obs})})
        res2 = pool.map(general_task, [(d, 300 + i, 4000) for i, d in enumerate([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5, 0.6, 0.7, 0.8, 1.0])])
        best = None
        agg = {}
        for d, tested, found in res2:
            a = agg.setdefault(d, [0, 0]); a[0] += tested; a[1] += len(found)
            for f in found:
                if best is None or f[0] < best[0]:
                    best = f
        for d in sorted(agg):
            print(f"general patterns, density {d:.1f}: {agg[d][0]} tested, no clean route in {agg[d][1]} ({100*agg[d][1]/agg[d][0]:.1f}%)")
        if best:
            print("   sparsest obstruction found:", best[0], "nonzeros; A", best[1], "B", best[2], "| most routes failing in one draw:", best[3])
    out.write_text(json.dumps({"perm": obs, "best_general": best}))
