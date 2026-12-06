"""Adversarial search for a 6x6 input (3x3 blocks, balanced split, no padding) with no zero-excess relabelling.

Proxy objective: smallest excess over a fixed random subset of relabellings (an upper bound on the true
minimum).  The best input of each chain is then decided exactly against all 864,000 relabellings.
Usage: adversary6.py steps subset_size
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed6 import exhaustive, pairings
from probe import Sampler

S = None
SUB = None


def init(size):
    global S, SUB
    S = Sampler(3)
    R, K = pairings(3, anchor=True), pairings(3)
    g = np.random.default_rng(123)
    SUB = (R[g.integers(len(R), size=size)], K[g.integers(len(K), size=size)], K[g.integers(len(K), size=size)])


def proxy(la, lb):
    return float(S.gaps(la, lb, *SUB).min())


def chain(task):
    seed, steps, levels, start = task
    g = np.random.default_rng(seed)
    if start == "random":
        la, lb = g.integers(0, levels, (2, 6, 6)).astype(float)
    else:                                                           # seeded with the 4x4 two-level triple in a corner
        la = g.integers(0, levels, (6, 6)).astype(float); lb = g.integers(0, levels, (6, 6)).astype(float)
        la[:4, :4] = np.eye(4) * (levels - 1)
        lb[:4, :4] = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]]) * (levels - 1)
    cur = proxy(la, lb); best = (cur, la.copy(), lb.copy())
    for it in range(steps):
        a, b = la.copy(), lb.copy()
        for _ in range(int(g.integers(1, 3))):
            M = a if g.random() < 0.5 else b
            M[g.integers(6), g.integers(6)] = g.integers(0, levels)
        val = proxy(a, b)
        T = 0.3 * (1 - it / steps) + 0.01
        if val >= cur or g.random() < np.exp((val - cur) / T):
            la, lb, cur = a, b, val
            if cur > best[0]:
                best = (cur, la.copy(), lb.copy())
    exact = None
    if best[0] > 1e-9:
        exact, _ = exhaustive(S, best[1], best[2])
    return seed, levels, start, best[0], exact, best[1].astype(int).tolist(), best[2].astype(int).tolist()


if __name__ == "__main__":
    steps, size = int(sys.argv[1]), int(sys.argv[2])
    tasks = [(40 + i, steps, lv, st) for i in range(3) for lv in (2, 5) for st in ("random", "seeded")]
    with Pool(12, initializer=init, initargs=(size,)) as pool:
        res = pool.map(chain, tasks, chunksize=1)
    found = False
    for seed, lv, st, pv, exact, la, lb in sorted(res, key=lambda r: -(r[4] or 0)):
        print(f"levels 0..{lv - 1}, {st} start, seed {seed}: proxy (subset) smallest excess {pv:.3f};"
              f" exact over all 864,000 relabellings: {'-' if exact is None else f'{exact:.4f}'}")
        if exact is not None and exact > 1e-9:
            found = True
            print("   6x6 OBSTRUCTION: A", la, "B", lb)
    print("certified 6x6 obstruction found:", found)
