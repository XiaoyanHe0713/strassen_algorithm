"""Small facts quoted in the paper, recomputed from scratch.

1. The 24 block-level ghost occurrences of Strassen's formulas, with their scaling coefficients, and the
   check that every coefficient is a difference of two unit vectors (the "network" property).
2. Counts: pairings, relabellings, arc types and simple cycles for n = 1, 2.
3. Flipping all three halves at once leaves the excess unchanged (4x4, all relabellings, random inputs).
4. The six two-level classes are one triple of patterns placed on (A, B, product) in the six possible ways.
5. Converse of 4: the two-level pairs whose three patterns are of types P, Q, R in a given order are exactly
   the 2,304 members of the corresponding failing class.
Usage: paper_checks.py twolevel.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver, structural_paths
from probe import Sampler
from twolevel import sorted_column_matrices

if __name__ == "__main__":
    # 1. ghost table for scalar blocks (n = 1): columns (I, J, i, j, P, K, L, Q, h, u, v, sign)
    sp = structural_paths(1)
    names = {0: "O", 1: "rho", 2: "sigma-bar", 3: "d"}
    table = defaultdict(list)
    genuine = 0
    for I, J, i, j, P, K, L, Q, h, u, v, sign in sp.tolist():
        if u == v:
            genuine += 1; continue
        table[(P, K, L, Q, I, J)].append(sign)
    print(f"1. block-level occurrences: {len(sp)}; genuine {genuine}; ghost {len(sp) - genuine}; distinct ghost (A block, B block, output): {len(table)}")
    for (P, K, L, Q, I, J), signs in sorted(table.items()):
        co = (P - I, Q - J, L - K)
        row = [r for r in sp.tolist() if tuple(r[4:8]) == (P, K, L, Q) and (r[0], r[1]) == (I, J)][0]
        print(f"   A{P}{K} B{L}{Q} -> C{I}{J}: signs {signs}, coefficient of (rho, sigma, d) = {co}, arc {names[row[10]]} -> {names[row[9]]}")
    per_block = Counter((r[0], r[1]) for r in sp.tolist() if r[9] != r[10])
    print("   ghost occurrences per output block:", dict(sorted(per_block.items())))

    # 2. counts
    for n in (1, 2, 3):
        pair = math.factorial(2 * n) // math.factorial(n)
        print(f"2. n = {n}: pairings per index {pair}; labelled relabellings {pair ** 3}; up to the global flip {pair ** 3 // 2}")
    for n in (1, 2):
        C = CycleSolver(n)
        print(f"   n = {n}: vertices {C.V}, arc types {len(C.edge_ids)}, simple cycles {len(C.cycles)}, relabellings in the solver {len(C.routes)}")

    # 3. flip symmetry
    S = Sampler(2); C = CycleSolver(2); g = np.random.default_rng(12)
    arr = [np.array([[list(part[0]), list(part[1])] for part in col]) for col in zip(*C.routes)]
    flipped = [a[:, ::-1, :] for a in arr]
    worst = 0.0
    for _ in range(40):
        la, lb = g.uniform(0, 4, (2, 4, 4))
        worst = max(worst, float(np.abs(S.gaps(la, lb, *arr) - S.gaps(la, lb, *flipped)).max()))
    print(f"3. largest change of the excess under the global flip, 864 relabellings x 40 random inputs: {worst:.1e}")

    # 4. the triple
    PERMS = list(itertools.permutations(range(4)))

    def canon(Z):
        best = None
        for cp in PERMS:
            key = tuple(sorted(tuple(row[k] for k in cp) for row in Z))
            if best is None or key < best:
                best = key
        return best
    P4 = canon(np.eye(4, dtype=int).tolist())
    Q4 = canon([[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]])
    R4 = canon([[0, 1, 1, 1], [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]])
    label = {P4: "P", Q4: "Q", R4: "R"}
    data = json.loads(Path(sys.argv[1]).read_text()); BS = sorted_column_matrices()
    seen = Counter()
    for code, b in data["failures"]:
        la = np.array([[(code >> (4 * p + k)) & 1 for k in range(4)] for p in range(4)])
        lb = BS[b].astype(int)
        m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
        assert set(np.unique(m).tolist()) <= {1, 2}
        lc = (2 - m).T                                   # complement of the product's level pattern, transposed
        seen[(label.get(canon(la.tolist()), "?"), label.get(canon(lb.tolist()), "?"), label.get(canon(lc.tolist()), "?"))] += 1
    print("4. (type of A, type of B, type of the complemented transposed product pattern) over the 12 failing representatives:", dict(seen))

    # 5. converse: count ALL two-level pairs whose type triple is an ordering of (P, Q, R).  Each failing class
    #    has 2,304 labelled members and a constant type triple, so a count of 2,304 per ordering means that the
    #    pairs of that type are exactly the members of the failing class.
    def orbit(Z):
        Z = np.array(Z)
        return sorted({tuple(map(tuple, Z[list(rp)][:, list(cp)])) for rp in PERMS for cp in PERMS})
    base = {"P": np.eye(4, dtype=int).tolist(), "Q": [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]],
            "R": [[0, 1, 1, 1], [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]]}
    orbits = {k: orbit(v) for k, v in base.items()}
    print("5. orbit sizes under row and column permutations:", {k: len(v) for k, v in orbits.items()})
    for ta, tb, tc in itertools.permutations("PQR"):
        count = 0
        for za in orbits[ta]:
            la = np.array(za)
            for zb in orbits[tb]:
                m = (la[:, :, None] + np.array(zb)[None, :, :]).max(axis=1)
                lc = (2 - m).T
                if lc.min() >= 0 and lc.max() <= 1 and label.get(canon(lc.tolist())) == tc:
                    count += 1
        print(f"   pairs with A of type {ta}, B of type {tb} and third pattern of type {tc}: {count}"
              f" (of {len(orbits[ta]) * len(orbits[tb])} pairs with these two types)")
