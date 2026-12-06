"""Independent check of a 6x6 obstruction with integer magnitude levels.

1. Excess of every one of the 864,000 relabellings (Karp recurrence; integer weights, so sums are exact).
2. Cross-check against a general linear program over all 18 scaling exponents (different formulation,
   HiGHS) on the best relabellings and on a random sample.
Usage: verify6.py INPUT.json     INPUT.json = {"la": 6x6, "lb": 6x6}
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search6
from blockgap import coefficient_matrix, path_index


def lp_gap(la, lb, route):
    idx = path_index(route, 3)
    co = coefficient_matrix(idx, 3)
    m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
    c = la[idx[:, 2], idx[:, 3]] + lb[idx[:, 4], idx[:, 5]] - m[idx[:, 0], idx[:, 1]]
    key, inv = np.unique(co, axis=0, return_inverse=True)
    cmax = np.full(len(key), -np.inf); np.maximum.at(cmax, inv.ravel(), c)
    res = linprog(np.r_[np.zeros(18), 1.0], A_ub=np.c_[key, -np.ones(len(key))], b_ub=-cmax,
                  bounds=[(0, 0) if v % 6 == 0 else (None, None) for v in range(18)] + [(None, None)], method="highs")
    assert res.status == 0
    return res.fun


if __name__ == "__main__":
    d = json.loads(Path(sys.argv[1]).read_text())
    la, lb = np.array(d["la"], float), np.array(d["lb"], float)
    search6.init()
    G = search6.full(la, lb)
    vals = Counter(str(F(float(x)).limit_denominator(60)) for x in G[np.argsort(G)[:2000]])
    print(f"A levels {la.astype(int).tolist()}")
    print(f"B levels {lb.astype(int).tolist()}")
    print(f"all {len(G)} relabellings: smallest excess {G.min():.6f} = {F(float(G.min())).limit_denominator(60)} levels"
          f" ({G.min() / max(np.ptp(la), np.ptp(lb)):.4f} of the spread); relabellings with zero excess: {int((G <= 1e-9).sum())};"
          f" relabellings attaining the minimum: {int((G <= G.min() + 1e-6).sum())}")
    print("   values among the 2,000 best relabellings:", dict(sorted(vals.items(), key=lambda kv: F(kv[0]))))
    print("   distribution: median", float(np.median(G)), "| largest", float(G.max()))
    g = np.random.default_rng(0)
    pick = np.r_[np.argsort(G)[:60], g.integers(0, len(G), 240)]
    worst = 0.0
    for i in pick:
        rho, kap, gam = search6.decode(np.array([i]))
        route = tuple((tuple(x[0][0].tolist()), tuple(x[0][1].tolist())) for x in (rho, kap, gam))
        worst = max(worst, abs(lp_gap(la, lb, route) - float(G[i])))
    print(f"   linear program on the 60 best and 240 random relabellings: largest disagreement with the Karp value {worst:.2e}")
