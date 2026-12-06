"""Exact certificates for the two-level 4x4 inputs that defeat every relabelling, and how many there are.

For each failing class: for every route a list of routed monomials whose gauge coefficients cancel exactly
(integer arithmetic), giving a lower bound on the excess for every diagonal scaling.  Also counts the
labelled two-level inputs in each class (orbit under row / inner / column permutations).
"""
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
from blockgap import coefficient_matrix, path_index
from cyclegap import CycleSolver
from twolevel import sorted_column_matrices

# the representative quoted in the report: A large on the diagonal, B = 1 (+) (ones minus identity)
REP_A = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
REP_B = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]]


def certificates(C, LA, LB):
    n = 2
    la, lb = np.array(LA, float), np.array(LB, float)
    m = [[max(LA[i][h] + LB[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
    bounds = []; lengths = Counter()
    for r, route in enumerate(C.routes):
        idx = path_index(route, n)
        co = coefficient_matrix(idx, n)
        const = [LA[p][k] + LB[l][q] - m[i][j] for i, j, p, k, l, q, _ in idx.tolist()]
        value, cyc = C.certificate(la, lb, r)
        chosen = []
        for a in range(len(cyc)):
            v, u = cyc[a], cyc[(a + 1) % len(cyc)]
            cand = [t for t in range(len(idx)) if C.sp[t, 10] == v and C.sp[t, 9] == u]
            chosen.append(max(cand, key=lambda t: const[t]))
        total = np.zeros(co.shape[1], dtype=np.int64)
        for t in chosen:
            total += co[t]
        assert not total.any(), "gauge coefficients do not cancel"
        bounds.append(F(sum(const[t] for t in chosen), len(chosen))); lengths[len(chosen)] += 1
    return bounds, lengths


def canon(la, lb):
    key = None
    for kp in itertools.permutations(range(4)):
        rows = tuple(sorted(tuple(la[p][k] for k in kp) for p in range(4)))
        cols = tuple(sorted(tuple(lb[k][q] for k in kp) for q in range(4)))
        if key is None or (rows, cols) < key:
            key = (rows, cols)
    return key


def orbit_size(la, lb):
    seen = set()
    perms = list(itertools.permutations(range(4)))
    for kp in perms:
        a_cols = [tuple(la[p][k] for k in kp) for p in range(4)]          # rows of A after inner permutation
        b_rows = [tuple(lb[k][q] for q in range(4)) for k in kp]
        a_set = {tuple(a_cols[p] for p in rp) for rp in perms}
        b_set = {tuple(tuple(row[q] for q in cp) for row in b_rows) for cp in perms}
        for a in a_set:
            for b in b_set:
                seen.add((a, b))
    return len(seen)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    BS = sorted_column_matrices()
    C = CycleSolver(2)
    classes = {}
    for code, b in data["failures"]:
        la = [[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)]
        lb = [[int(x) for x in row] for row in BS[b].tolist()]
        classes.setdefault(canon(la, lb), (la, lb))
    rep_key = canon(REP_A, REP_B)
    print("quoted representative belongs to a failing class:", rep_key in classes)
    total = 0
    for key, (la, lb) in classes.items():
        bounds, lengths = certificates(C, la, lb)
        size = orbit_size(la, lb); total += size
        achieved = float(C.gaps(np.array(la, float), np.array(lb, float)).min())
        print(f"A {la} B {lb}{'   <- quoted' if key == rep_key else ''}\n   864 exact certificates, all cancel; lower bounds: min {min(bounds)}, max {max(bounds)},"
              f" lengths {dict(sorted(lengths.items()))}; best route achieves {achieved:.6f}; labelled inputs in class: {size}")
    print(f"labelled two-level inputs with no zero-excess relabelling: {total} of {1 << 32} ({100 * total / (1 << 32):.5f}%)")
    bounds, _ = certificates(C, REP_A, REP_B)
    print("quoted representative: lower-bound values over the 864 routes:", dict(sorted(Counter(map(str, bounds)).items(), key=lambda kv: F(kv[0]))))
