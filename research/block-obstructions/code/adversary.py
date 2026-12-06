"""Adversarial search for a 4x4 pair that defeats EVERY block route, using the cheap two-path bound.

For inner pair (k, k') matched by a route, the ghost a[p,k]*b[k',q] enters the top-right output block with
gauge +d and the ghost a[p',k']*b[k,q'] enters the bottom-left block with gauge -d, so
    gap >= ( max_{p in R0, q in C1} E[k,k',p,q] + max_{p' in R1, q' in C0} E[k',k,p',q'] ) / 2,
where E[k,k',p,q] = la[p,k] + lb[k',q] - m[p,q].
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import arrangements

SUB = list(itertools.combinations(range(4), 2))                    # the six 2-subsets
COMP = np.array([SUB.index(tuple(x for x in range(4) if x not in s)) for s in SUB])
SUBA = np.array(SUB)
ARR = arrangements(2)                                              # 12 inner arrangements


def bound(la, lb):
    """Returns (number of (inner arrangement, row split, col split) triples the two-path test cannot exclude,
    smallest two-path lower bound over all triples)."""
    m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
    E = la.T[:, None, :, None] + lb[None, :, None, :] - m[None, None, :, :]      # E[k,k',p,q]
    Mx = E[:, :, SUBA, :][:, :, :, :, SUBA].max(axis=(3, 5))                     # Mx[k,k',R,C]
    count, low = 0, np.inf
    for half0, half1 in ARR:
        val = None
        for h in range(2):
            k, kk = half0[h], half1[h]
            v = Mx[k, kk][:, COMP] + Mx[kk, k][COMP, :]                          # indexed [R0, C0]
            val = v if val is None else np.maximum(val, v)
        count += int((val <= 1e-9).sum()); low = min(low, float(val.min()))
    return count, low / 2


def anneal(task):
    seed, levels, steps = task
    g = np.random.default_rng(seed)
    la, lb = g.integers(0, levels, (2, 4, 4)).astype(float)
    cur = bound(la, lb)
    best = (cur, la.copy(), lb.copy())
    T = 3.0
    for it in range(steps):
        which, p, q = g.integers(0, 2), g.integers(0, 4), g.integers(0, 4)
        M = la if which == 0 else lb
        old = M[p, q]
        M[p, q] = g.integers(0, levels)
        new = bound(la, lb)
        # primary: fewer surviving routes; secondary: larger lower bound
        d = (new[0] - cur[0]) - 5.0 * (new[1] - cur[1])
        if d <= 0 or g.random() < np.exp(-d / T):
            cur = new
            if (cur[0], -cur[1]) < (best[0][0], -best[0][1]):
                best = (cur, la.copy(), lb.copy())
        else:
            M[p, q] = old
        T = max(0.05, T * 0.9995)
        if best[0][0] == 0 and it > steps // 2:
            break
    return seed, levels, best[0][0], best[0][1], best[1].tolist(), best[2].tolist()


if __name__ == "__main__":
    out = Path(sys.argv[1]); restarts = int(sys.argv[2]); steps = int(sys.argv[3])
    # sanity: the cheap bound must never exceed the true LP optimum (checked separately in verify.py)
    tasks = [(s, lev, steps) for lev in (2, 3, 5) for s in range(restarts)]
    start = time.time()
    with Pool(12) as pool:
        res = pool.map(anneal, tasks, chunksize=1)
    print("elapsed", round(time.time() - start, 1), "s")
    out.write_text(json.dumps(res))
    for lev in (2, 3, 5):
        rows = [r for r in res if r[1] == lev]
        surv = [r[2] for r in rows]
        hits = [r for r in rows if r[2] == 0]
        print(f"levels={lev}: restarts {len(rows)}, fewest surviving triples {min(surv)} (of {12*36}),"
              f" restarts reaching zero survivors: {len(hits)}"
              + (f", best lower bound among them {max(r[3] for r in hits):.3f}" if hits else ""))
    hits = sorted((r for r in res if r[2] == 0), key=lambda r: (r[1], -r[3]))
    for r in hits[:3]:
        print("candidate: levels", r[1], "lower bound", r[3])
        print("  la =", np.array(r[4]).astype(int).tolist())
        print("  lb =", np.array(r[5]).astype(int).tolist())
