"""Examine the two-level 4x4 inputs for which no relabelling reaches zero excess."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blockgap
from cyclegap import CycleSolver
from twolevel import sorted_column_matrices
from winograd_check import W_LEFT, W_OUT, W_RIGHT

if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    BS = sorted_column_matrices()
    C = CycleSolver(2)
    full = [(r, k, c) for r in blockgap.arrangements(2) for k in blockgap.arrangements(2) for c in blockgap.arrangements(2)]
    strassen = (blockgap.LEFT, blockgap.RIGHT, blockgap.OUT)

    def lp_all(la, lb, tables):
        blockgap.LEFT, blockgap.RIGHT, blockgap.OUT = tables
        S = blockgap.Solver(2)
        S.routes = full
        S.idx = [blockgap.path_index(r, 2) for r in full]
        S.co = [blockgap.coefficient_matrix(i, 2) for i in S.idx]
        vals = np.array([S.optimum(la, lb, r) for r in range(len(full))])
        blockgap.LEFT, blockgap.RIGHT, blockgap.OUT = strassen
        return vals

    seen = {}
    for code, b in data["failures"]:
        la = np.array([(code >> t) & 1 for t in range(16)], float).reshape(4, 4)
        lb = BS[b]
        gaps = C.gaps(la, lb)
        # canonical form of B under row permutations that keep A a permutation pattern is not needed:
        # canonicalise the PAIR under (row perm, inner perm, column perm) by brute force on a compact key
        key = None
        for kp in itertools.permutations(range(4)):
            a2 = la[:, kp]; b2 = lb[list(kp), :]
            rows = tuple(sorted(tuple(r) for r in a2.tolist()))
            cols = tuple(sorted(tuple(c) for c in b2.T.tolist()))
            cand = (rows, cols)
            if key is None or cand < key:
                key = cand
        seen.setdefault(key, []).append((code, b, float(gaps.min()), la, lb))
    print(f"{len(data['failures'])} failing representatives -> {len(seen)} classes up to relabelling")
    for key, members in seen.items():
        code, b, gmin, la, lb = members[0]
        vals = Counter(str(F(float(x)).limit_denominator(12)) for x in C.gaps(la, lb))
        print(f"\nA exponents {la.astype(int).tolist()}\nB exponents {lb.astype(int).tolist()}   ({len(members)} representatives)")
        print(f"  smallest excess over 864 routes: {F(gmin).limit_denominator(12)} of the level gap; distribution {dict(sorted(vals.items(), key=lambda kv: F(kv[0])))}")
        s = lp_all(la, lb, strassen); w = lp_all(la, lb, (W_LEFT, W_RIGHT, W_OUT))
        print(f"  LP over all 1,728 labelled routes: Strassen form min {s.min():.4f}; Winograd form min {w.min():.4f}"
              f" (routes with zero excess: {(s <= 1e-9).sum()} and {(w <= 1e-9).sum()})")
