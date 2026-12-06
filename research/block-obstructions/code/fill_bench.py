"""Estimate the cost of the exhaustive classification from a random sample of orbit pairs."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill import analyse, canon_codes, sorted_column_patterns, success_order

if __name__ == "__main__":
    order, _ = success_order(samples=60)
    reps = canon_codes(); BS = sorted_column_patterns()
    g = np.random.default_rng(0)
    t0 = time.time(); n = 400; kinds = {"nozero": 0, "exact": 0, "obstructed": 0}; tobs = 0.0; tried = []
    for _ in range(n):
        code = reps[int(g.integers(len(reps)))]; ZB = BS[int(g.integers(len(BS)))]
        ZA = [[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)]
        t1 = time.time(); res = analyse(ZA, ZB, order)
        if res is None:
            kinds["nozero"] += 1
        elif res[0] < 0:
            kinds["obstructed"] += 1; tobs += time.time() - t1
        else:
            kinds["exact"] += 1; tried.append(res[0] + 1)
    dt = time.time() - t0
    print(kinds, f"| {dt / n * 1000:.1f} ms per pair; obstructed pairs took {tobs:.1f} s of {dt:.1f} s;"
          f" routes tried when exact: mean {np.mean(tried):.1f}, max {max(tried)}")
    print(f"projected total for 1,228,692 pairs on 12 processes: {dt / n * 1228692 / 12 / 60:.0f} min")
