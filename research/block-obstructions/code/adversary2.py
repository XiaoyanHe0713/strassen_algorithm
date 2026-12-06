"""Adversarial search with the exact gap.  f(A,B) = min over routes of (largest ghost cycle mean).
f > 0  <=>  every route has a positive peak gap under every diagonal scaling  (a counterexample).
f is positively homogeneous, so inputs are kept in a box."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver

C = None


def init(n):
    global C
    C = CycleSolver(n)


def f(la, lb):
    W = C.weights(la, lb)
    return float((W @ C.M.T).max(axis=1).min())


def chain(task):
    seed, mode, seconds, n = task
    g = np.random.default_rng(seed)
    N = 2 * n
    levels = {"binary": 2, "ternary": 3, "nine": 9}.get(mode)
    if mode == "dominant":                      # identity-dominant: zeros on the diagonal, negative elsewhere
        la = -g.uniform(0, 1, (N, N)); lb = -g.uniform(0, 1, (N, N))
        np.fill_diagonal(la, 0); np.fill_diagonal(lb, 0)
    elif levels:
        la, lb = g.integers(0, levels, (2, N, N)).astype(float)
    else:
        la, lb = g.uniform(0, 1, (2, N, N))
    cur = f(la, lb); best = (cur, la.copy(), lb.copy()); evals = 1
    T = 0.05
    end = time.time() + seconds
    while time.time() < end:
        which, p, q = g.integers(0, 2), g.integers(0, N), g.integers(0, N)
        M = la if which == 0 else lb
        old = M[p, q]
        if levels:
            M[p, q] = g.integers(0, levels)
        elif mode == "dominant":
            if p == q:
                continue
            M[p, q] = -g.uniform(0, 1) if g.random() < 0.5 else float(np.clip(old + g.normal(0, 0.1), -1, 0))
        else:
            M[p, q] = g.uniform(0, 1) if g.random() < 0.5 else float(np.clip(old + g.normal(0, 0.1), 0, 1))
        new = f(la, lb); evals += 1
        if new >= cur or g.random() < np.exp((new - cur) / T):
            cur = new
            if cur > best[0]:
                best = (cur, la.copy(), lb.copy())
        else:
            M[p, q] = old
        T = max(0.002, T * 0.9997)
    return seed, mode, best[0], evals, best[1].tolist(), best[2].tolist()


if __name__ == "__main__":
    out = Path(sys.argv[1]); seconds = float(sys.argv[2]); n = int(sys.argv[3]); procs = int(sys.argv[4])
    modes = ["uniform", "binary", "ternary", "nine", "dominant", "uniform"]
    tasks = [(100 + i, modes[i % len(modes)], seconds, n) for i in range(procs)]
    with Pool(procs, initializer=init, initargs=(n,)) as pool:
        res = pool.map(chain, tasks, chunksize=1)
    out.write_text(json.dumps(res))
    print("total evaluations:", sum(r[3] for r in res))
    for r in sorted(res, key=lambda r: -r[2]):
        print(f"  seed {r[0]} mode {r[1]:9s} best f = {r[2]:+.5f}  ({r[3]} evaluations)")
    top = max(res, key=lambda r: r[2])
    print("best la =", np.round(np.array(top[4]), 4).tolist())
    print("best lb =", np.round(np.array(top[5]), 4).tolist())
