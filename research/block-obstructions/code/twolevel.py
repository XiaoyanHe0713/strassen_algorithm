"""Exhaustive check: 4x4 inputs whose entries take only two magnitudes ("large" or "small").

Claim to test: for EVERY such pair there is a relabelling and a diagonal scaling with zero excess.

Reduction.  The claim is invariant under permuting rows of A, permuting the contracted index (columns of A
together with rows of B) and permuting columns of B.  So it is enough to check
    A in the 317 classes of 4x4 0/1 matrices under row and column permutations,
    B over all 4x4 0/1 matrices with columns sorted (3,876 multisets of columns).
That is 317 * 3,876 = 1,228,692 pairs covering all 2^32.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver

C = None
ORDER = None
BS = None


def canon_classes():
    seen = {}
    for code in range(1 << 16):
        Z = np.array([(code >> t) & 1 for t in range(16)], int).reshape(4, 4)
        best = None
        for cp in itertools.permutations(range(4)):
            key = tuple(sorted(tuple(r) for r in Z[:, cp].tolist()))
            if best is None or key < best:
                best = key
        seen.setdefault(best, code)
    return sorted(seen.values())


def sorted_column_matrices():
    out = []
    for cols in itertools.combinations_with_replacement(range(16), 4):
        B = np.zeros((4, 4))
        for j, c in enumerate(cols):
            for i in range(4):
                B[i, j] = (c >> i) & 1
        out.append(B)
    return out


def init(order):
    global C, ORDER, BS
    C = CycleSolver(2)
    ORDER = np.array(order)
    BS = sorted_column_matrices()


def solvable(la, lb):
    """Index (in ORDER) of the chunk in which a zero-excess route was found, or -1."""
    start = 0
    for size in (24, 96, 300, len(ORDER)):
        sel = ORDER[start:size]
        if len(sel) and (C.gaps(la, lb, sel) <= 1e-9).any():
            return size
        start = size
    return -1


def work(code):
    la = np.array([(code >> t) & 1 for t in range(16)], float).reshape(4, 4)
    hist = {}
    failures = []
    for b, lb in enumerate(BS):
        r = solvable(la, lb)
        hist[r] = hist.get(r, 0) + 1
        if r < 0:
            failures.append((code, b))
    return hist, failures


if __name__ == "__main__":
    out = Path(sys.argv[1])
    t0 = time.time()
    reps = canon_classes()
    print("classes of A under row/column permutation:", len(reps), "| B with sorted columns:", len(sorted_column_matrices()))
    # order routes by how often they succeed on random two-level inputs
    C0 = CycleSolver(2)
    g = np.random.default_rng(1)
    hits = np.zeros(len(C0.routes))
    for _ in range(300):
        la, lb = g.integers(0, 2, (2, 4, 4)).astype(float)
        hits += C0.gaps(la, lb) <= 1e-9
    order = np.argsort(-hits, kind="stable").tolist()
    print(f"route success rate on random two-level inputs: best {hits.max()/300:.2f}, median {np.median(hits)/300:.2f}")
    with Pool(12, initializer=init, initargs=(order,)) as pool:
        res = pool.map(work, reps, chunksize=2)
    hist = {}; failures = []
    for h, f in res:
        for k, v in h.items():
            hist[k] = hist.get(k, 0) + v
        failures += f
    total = sum(hist.values())
    print(f"pairs checked: {total}; elapsed {time.time() - t0:.0f} s")
    print("solved within the first k routes tried:", {k: v for k, v in sorted(hist.items()) if k > 0})
    print("pairs with NO zero-excess route:", len(failures))
    out.write_text(json.dumps({"total": total, "failures": failures, "hist": {str(k): v for k, v in hist.items()}}))
    for code, b in failures[:5]:
        print("   failure: A code", code, "B index", b)
