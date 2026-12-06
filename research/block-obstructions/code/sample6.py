"""6x6 analogue of the family that fails at 4x4: A large on a permutation (identity pattern), B random with
two or three magnitude levels.  Each input is decided exactly (all 864,000 relabellings, early exit).
At 4x4 this family fails for 192 of the 65,536 two-level B (0.29%).
Usage: sample6.py MINUTES PROCESSES
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed6 import exhaustive
from probe import Sampler


def work(task):
    seed, minutes = task
    S = Sampler(3); g = np.random.default_rng(seed)
    t_end = time.time() + 60 * minutes
    counts = {2: [0, 0], 3: [0, 0]}; found = []
    while time.time() < t_end:
        levels = 2 if g.random() < 0.6 else 3
        la = np.eye(6) * (levels - 1.0)
        lb = g.integers(0, levels, (6, 6)).astype(float)
        best, seen = exhaustive(S, la, lb)
        counts[levels][0] += 1
        if best > 1e-9:
            counts[levels][1] += 1; found.append((levels, best, lb.astype(int).tolist()))
    return counts, found


if __name__ == "__main__":
    minutes, procs = float(sys.argv[1]), int(sys.argv[2])
    with Pool(procs) as pool:
        res = pool.map(work, [(3100 + i, minutes) for i in range(procs)], chunksize=1)
    for lv in (2, 3):
        n = sum(r[0][lv][0] for r in res); bad = sum(r[0][lv][1] for r in res)
        print(f"A = identity pattern, B random with {lv} levels: {n} inputs decided exactly; no zero-excess relabelling for {bad}")
    for r in res:
        for lv, best, lb in r[1][:5]:
            print(f"   obstruction ({lv} levels), smallest excess {best:.4f}: B = {lb}")
