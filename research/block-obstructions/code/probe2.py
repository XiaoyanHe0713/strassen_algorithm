"""Two quick probes of candidate stronger statements (4x4, 2x2 blocks, Strassen form).

(a) Exact zeros: is there a sparsity pattern for which EVERY relabelling routes a nonzero term to an output
    that is structurally zero?  (No scaling can repair that.)
(b) Two magnitude levels (every entry 'large' or 'small'): does a zero-excess relabelling always exist?
"""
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


def init():
    global C
    C = CycleSolver(2)


def leak_free_routes(ZA, ZB):
    """Number of routes with no nonzero ghost at a structurally zero output."""
    nzC = (ZA.astype(int) @ ZB.astype(int)) > 0
    ix = C.ix[:, C.ghost, :]
    leak = ZA[ix[:, :, 2], ix[:, :, 3]] & ZB[ix[:, :, 4], ix[:, :, 5]] & ~nzC[ix[:, :, 0], ix[:, :, 1]]
    return int((~leak.any(axis=1)).sum())


def sparse_task(task):
    density, seed, count = task
    g = np.random.default_rng(seed)
    bad = 0; tested = 0; example = None
    while tested < count:
        ZA = g.random((4, 4)) < density; ZB = g.random((4, 4)) < density
        if not (ZA.any(axis=1).all() and ZA.any(axis=0).all() and ZB.any(axis=1).all() and ZB.any(axis=0).all()):
            continue                                  # skip matrices with an empty row or column
        tested += 1
        if leak_free_routes(ZA, ZB) == 0:
            bad += 1
            nnz = int(ZA.sum() + ZB.sum())
            if example is None or nnz < example[0]:
                example = (nnz, ZA.astype(int).tolist(), ZB.astype(int).tolist())
    return density, tested, bad, example


def binary_task(task):
    seed, count = task
    g = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(count):
        la, lb = g.integers(0, 2, (2, 4, 4)).astype(float)
        worst = max(worst, float(C.gaps(la, lb).min()))
    return count, worst


if __name__ == "__main__":
    with Pool(12, initializer=init) as pool:
        res = pool.map(sparse_task, [(d, 40 + i, 1500) for i, d in enumerate([0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.3, 0.4])])
        best = None
        for d, tested, bad, ex in sorted(res, key=lambda r: r[0]):
            print(f"(a) density {d:.2f}: {tested} sparsity patterns, every relabelling leaks in {bad} ({100*bad/tested:.1f}%)")
            if ex and (best is None or ex[0] < best[0]):
                best = ex
        if best:
            print("    sparsest such pattern found:", best[0], "nonzeros;  A pattern", best[1], " B pattern", best[2])
        res = pool.map(binary_task, [(900 + i, 2500) for i in range(12)])
        print(f"(b) two magnitude levels: {sum(r[0] for r in res)} random patterns, largest best-route excess {max(r[1] for r in res)}")
