"""Look for small-integer 4x4 counterexamples and simplify them."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver

C = None


def init():
    global C
    C = CycleSolver(2)


def f(la, lb):
    W = C.weights(la, lb)
    return float((W @ C.M.T).max(axis=1).min())


def chain(task):
    seed, levels, seconds = task
    g = np.random.default_rng(seed)
    la, lb = g.integers(0, levels, (2, 4, 4)).astype(float)
    cur = f(la, lb); best = (cur, la.copy(), lb.copy()); evals = 1
    T = 0.3
    end = time.time() + seconds
    while time.time() < end:
        which, p, q = g.integers(0, 2), g.integers(0, 4), g.integers(0, 4)
        M = la if which == 0 else lb
        old = M[p, q]
        M[p, q] = g.integers(0, levels)
        if M[p, q] == old:
            continue
        new = f(la, lb); evals += 1
        if new >= cur or g.random() < np.exp((new - cur) / T):
            cur = new
            if cur > best[0]:
                best = (cur, la.copy(), lb.copy())
        else:
            M[p, q] = old
        T = max(0.02, T * 0.999)
    # simplify: push entries to the most common value while f stays at its best level
    fa, la, lb = best
    if fa > 1e-9:
        improved = True
        while improved:
            improved = False
            vals, cnt = np.unique(np.r_[la.ravel(), lb.ravel()], return_counts=True)
            target = vals[np.argmax(cnt)]
            for M in (la, lb):
                for p in range(4):
                    for q in range(4):
                        if M[p, q] != target:
                            old = M[p, q]; M[p, q] = target
                            if f(la, lb) >= fa - 1e-9:
                                improved = True
                            else:
                                M[p, q] = old
    return seed, levels, fa, evals, la.tolist(), lb.tolist()


if __name__ == "__main__":
    out = Path(sys.argv[1]); seconds = float(sys.argv[2])
    tasks = [(500 + i, lev, seconds) for i, lev in enumerate([2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6])]
    with Pool(12, initializer=init) as pool:
        res = pool.map(chain, tasks, chunksize=1)
    out.write_text(json.dumps(res))
    print("total evaluations:", sum(r[3] for r in res))
    for r in sorted(res, key=lambda r: (r[1], -r[2])):
        la, lb = np.array(r[4]).astype(int), np.array(r[5]).astype(int)
        print(f"values 0..{r[1]-1}: best f = {r[2]:+.4f} ({r[3]} evals)  ratio to range {r[2]/(r[1]-1):.3f}")
        if r[2] > 1e-9:
            print("    la =", la.tolist()); print("    lb =", lb.tolist())
