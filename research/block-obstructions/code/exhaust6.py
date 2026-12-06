"""6x6 inputs (3x3 blocks, balanced split, no padding): exact answer by enumerating all 864,000 relabellings.
Random inputs with uniform log-magnitudes, random integer levels, and random two-level inputs.
Usage: exhaust6.py count
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed6 import exhaustive
from probe import Sampler

S = None


def init():
    global S
    S = Sampler(3)


def task(item):
    kind, seed = item
    g = np.random.default_rng(seed)
    if kind == "uniform logs":
        la, lb = g.uniform(0, 1, (2, 6, 6))
    elif kind == "integer levels 0..4":
        la, lb = g.integers(0, 5, (2, 6, 6)).astype(float)
    else:
        la, lb = g.integers(0, 2, (2, 6, 6)).astype(float)
    best, seen = exhaustive(S, la, lb)
    return kind, seed, best / max(np.ptp(la), np.ptp(lb), 1e-12), seen, la.tolist(), lb.tolist()


if __name__ == "__main__":
    count = int(sys.argv[1])
    kinds = ["uniform logs", "integer levels 0..4", "two levels"]
    items = [(k, 9000 + i) for k in kinds for i in range(count)]
    with Pool(12, initializer=init) as pool:
        res = pool.map(task, items, chunksize=1)
    for k in kinds:
        rows = [r for r in res if r[0] == k]
        bad = [r for r in rows if r[2] > 1e-9]
        print(f"6x6 {k}: {len(rows)} inputs; a zero-excess relabelling exists for {len(rows) - len(bad)};"
              f" none among all 864,000 for {len(bad)}; routes examined before success: median {int(np.median([r[3] for r in rows if r[2] <= 1e-9]))}")
        for r in bad[:3]:
            print(f"   obstruction, seed {r[1]}: smallest excess {r[2]:.4f} of the spread")
            print("      A exponents", np.round(np.array(r[4]), 3).tolist())
            print("      B exponents", np.round(np.array(r[5]), 3).tolist())
