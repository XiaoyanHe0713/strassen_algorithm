"""How often does a 4x4 input admit a route with zero peak gap?  (all 864 routes vs the paper's four half-swaps)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver

C = None
HALF = None


def init():
    global C, HALF
    C = CycleSolver(2)
    ok = (((0, 1), (2, 3)), ((2, 3), (0, 1)))
    HALF = [r for r, (rho, kap, gam) in enumerate(C.routes) if rho == ok[0] and kap in ok and gam in ok]


def one(task):
    kind, seed = task
    g = np.random.default_rng(seed)
    if kind == "uniform logs":
        la, lb = g.uniform(0, 1, (2, 4, 4))
    elif kind == "integers 0..8":
        la, lb = g.integers(0, 9, (2, 4, 4)).astype(float)
    elif kind == "one large entry per row/column":
        la = np.zeros((4, 4)); lb = np.zeros((4, 4))
        la[np.arange(4), g.integers(0, 4, 4)] = g.uniform(0.5, 1, 4)
        lb[g.integers(0, 4, 4), np.arange(4)] = g.uniform(0.5, 1, 4)
        la += g.uniform(0, 0.2, (4, 4)); lb += g.uniform(0, 0.2, (4, 4))
    else:                                           # graded: row/column scalings plus noise, then a random permutation
        la = g.uniform(0, 1, (4, 1)) + g.uniform(0, 1, (1, 4)) + g.uniform(0, 0.3, (4, 4))
        lb = g.uniform(0, 1, (4, 1)) + g.uniform(0, 1, (1, 4)) + g.uniform(0, 0.3, (4, 4))
    gaps = C.gaps(la, lb)
    spread = max(np.ptp(la), np.ptp(lb))
    return kind, float(gaps.min()) / spread, float(gaps[HALF].min()) / spread, float(gaps[HALF[0]]) / spread


if __name__ == "__main__":
    count = int(sys.argv[1])
    kinds = ["uniform logs", "integers 0..8", "one large entry per row/column", "graded plus noise"]
    tasks = [(k, 7000 + i) for k in kinds for i in range(count)]
    with Pool(12, initializer=init) as pool:
        res = pool.map(one, tasks, chunksize=16)
    for k in kinds:
        rows = np.array([r[1:] for r in res if r[0] == k])
        tol = 1e-9
        print(f"{k:32s} n={len(rows)} | zero-gap route exists: all 864 routes {100*(rows[:, 0] <= tol).mean():.2f}%,"
              f" four half-swaps {100*(rows[:, 1] <= tol).mean():.2f}%, fixed formula {100*(rows[:, 2] <= tol).mean():.2f}%"
              f" | worst gap/spread: all {rows[:, 0].max():.3f}, half-swaps {rows[:, 1].max():.3f}, fixed {rows[:, 2].max():.3f}")
