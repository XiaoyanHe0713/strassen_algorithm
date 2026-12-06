"""Search 4x4 inputs (2x2 blocks): is there always a route and scaling with zero peak gap?"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import Solver

S = None


def init():
    global S
    S = Solver(2)


def one(task):
    kind, seed = task
    g = np.random.default_rng(seed)
    if kind == "uniform":
        la, lb = g.uniform(0, 1, (2, 4, 4))
    elif kind == "binary":
        la, lb = g.integers(0, 2, (2, 4, 4)).astype(float)
    elif kind == "ternary":
        la, lb = g.integers(0, 3, (2, 4, 4)).astype(float)
    else:                                   # mild: most entries equal, a few large ones
        la, lb = (g.uniform(0, 1, (2, 4, 4)) < 0.25).astype(float)
    best, arg, lower = S.best_route(la, lb)
    unscaled = min(S.fixed_gap(la, lb, r) for r in range(len(S.routes)))
    return kind, seed, best, arg, float(lower.min()), unscaled, la.tolist(), lb.tolist()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    counts = {"uniform": int(sys.argv[2]), "binary": int(sys.argv[3]), "ternary": int(sys.argv[3]), "sparse-large": int(sys.argv[3])}
    tasks = [(k, 1000 + i) for k, c in counts.items() for i in range(c)]
    start = time.time()
    with Pool(12, initializer=init) as pool:
        res = pool.map(one, tasks, chunksize=4)
    print("elapsed", round(time.time() - start, 1), "s for", len(tasks), "inputs")
    out.write_text(json.dumps(res))
    for kind in counts:
        rows = [r for r in res if r[0] == kind]
        gaps = np.array([r[2] for r in rows]); low = np.array([r[4] for r in rows]); raw = np.array([r[5] for r in rows])
        zero = gaps <= 1e-9
        print(f"{kind:13s} n={len(rows)}  zero-gap route exists: {zero.sum()} ({100*zero.mean():.1f}%)"
              f" | best gap: median {np.median(gaps):.3f}, mean {gaps.mean():.3f}, max {gaps.max():.3f}"
              f" | inputs where the two-path test alone rules out every route: {(low > 1e-9).sum()}"
              f" | best gap with NO scaling: median {np.median(raw):.3f}")
        vals, cnt = np.unique(np.round(gaps, 6), return_counts=True)
        if len(vals) <= 12:
            print("              distinct best-gap values:", dict(zip(vals.tolist(), cnt.tolist())))
