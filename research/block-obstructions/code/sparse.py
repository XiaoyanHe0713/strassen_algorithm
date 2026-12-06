"""Exact zeros.  A route has "predicted fill" if some product of two nonzero entries is routed to an output
whose true value is structurally zero.  No diagonal scaling can change that.

1. scalar 2x2: is there always a route without predicted fill?
2. 4x4 with A a permutation matrix (so AB is B with its rows reordered): all 65,536 patterns of B.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver


def leak_free(C, ZA, ZB):
    """Boolean per route: no nonzero ghost lands on a structurally zero output."""
    nzC = (ZA.astype(int) @ ZB.astype(int)) > 0
    ix = C.ix[:, C.ghost, :]
    leak = ZA[ix[:, :, 2], ix[:, :, 3]] & ZB[ix[:, :, 4], ix[:, :, 5]] & ~nzC[ix[:, :, 0], ix[:, :, 1]]
    return ~leak.any(axis=1)


def canon(Z):
    """Canonical form of a 0/1 matrix under row and column permutations."""
    best = None
    n = Z.shape[1]
    for cp in itertools.permutations(range(n)):
        rows = sorted(tuple(r) for r in Z[:, cp].tolist())
        key = tuple(rows)
        if best is None or key < best:
            best = key
    return best


if __name__ == "__main__":
    out = Path(sys.argv[1])
    C1 = CycleSolver(1)
    bad = []
    for bits in itertools.product((0, 1), repeat=8):
        ZA = np.array(bits[:4], bool).reshape(2, 2); ZB = np.array(bits[4:], bool).reshape(2, 2)
        if not leak_free(C1, ZA, ZB).any():
            bad.append(bits)
    print(f"scalar 2x2: {2**8} sparsity patterns, patterns where every one of the 4 routes has predicted fill: {len(bad)}")
    for b in bad[:6]:
        print("    A pattern", b[:4], "B pattern", b[4:])

    C = CycleSolver(2)
    I = np.eye(4, dtype=bool)
    obstructed = []
    counts = np.zeros(17, dtype=int); totals = np.zeros(17, dtype=int)
    for code in range(1 << 16):
        ZB = np.array([(code >> t) & 1 for t in range(16)], bool).reshape(4, 4)
        nnz = int(ZB.sum()); totals[nnz] += 1
        if not leak_free(C, I, ZB).any():
            obstructed.append(code); counts[nnz] += 1
    print(f"4x4, A = permutation matrix: {1 << 16} patterns of B; every relabelling has predicted fill for {len(obstructed)}")
    print("   by number of nonzeros in B:", {k: f"{int(counts[k])}/{int(totals[k])}" for k in range(17) if counts[k]})
    kmin = min(k for k in range(17) if counts[k])
    classes = {}
    for code in obstructed:
        ZB = np.array([(code >> t) & 1 for t in range(16)], int).reshape(4, 4)
        if ZB.sum() == kmin:
            classes.setdefault(canon(ZB), []).append(code)
    print(f"   minimal obstructions have {kmin} nonzeros; {sum(len(v) for v in classes.values())} patterns in {len(classes)} classes up to row/column permutation:")
    for key, members in classes.items():
        print("     ", [list(r) for r in key], f"({len(members)} labelled copies)")
    allclasses = {}
    for code in obstructed:
        ZB = np.array([(code >> t) & 1 for t in range(16)], int).reshape(4, 4)
        allclasses.setdefault(canon(ZB), 0)
        allclasses[canon(ZB)] += 1
    print(f"   all obstructed patterns fall into {len(allclasses)} classes up to row/column permutation")
    out.write_text(json.dumps({"obstructed": obstructed, "minimal": [[list(r) for r in k] for k in classes]}))
