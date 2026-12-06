"""Do the 4x4 obstructions survive zero-padding to 6x6 (one Strassen level over 3x3 blocks)?

The two extra rows / columns / contracted indices are exact zeros (log-magnitude -1e4 here), and the padded
outputs are not needed, so ghosts routed to them are ignored.  All 864,000 relabellings are enumerated.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed6 import pairings
from probe import Sampler

BIG = 1.0e4


def gaps(S, la, lb, m, rho, kap, gam):
    sp, V = S.sp, S.V
    oi = rho[:, sp[:, 0], sp[:, 2]]; oj = gam[:, sp[:, 1], sp[:, 3]]
    p = rho[:, sp[:, 4], sp[:, 2]]; q = gam[:, sp[:, 7], sp[:, 3]]
    k = kap[:, sp[:, 5], sp[:, 8]]; l = kap[:, sp[:, 6], sp[:, 8]]
    c = la[p, k] + lb[l, q] - m[oi, oj]
    Wd = np.full((len(rho), V * V), -BIG)
    Wd[:, S.eids] = np.maximum.reduceat(c, S.starts, axis=1)
    W = Wd.reshape(-1, V, V)
    F = [np.zeros((len(rho), V))]
    for _ in range(V):
        F.append((F[-1][:, :, None] + W).max(axis=1))
    FV = F[V]
    ratios = np.stack([(FV - F[kk]) / (V - kk) for kk in range(V)], axis=0)
    return np.maximum(ratios.min(axis=0).max(axis=1), 0.0)


def task(item):
    name, la4, lb4 = item
    la4, lb4 = np.array(la4, float), np.array(lb4, float)
    la = np.full((6, 6), -BIG); lb = np.full((6, 6), -BIG)
    la[:4, :4] = la4; lb[:4, :4] = lb4
    m = np.full((6, 6), BIG)                                   # padded outputs: anything may land there
    m[:4, :4] = (la4[:, :, None] + lb4[None, :, :]).max(axis=1)
    S = Sampler(3)
    R, K = pairings(3, anchor=True), pairings(3)
    kc = np.array([(a, b) for a in range(len(K)) for b in range(len(K))])
    best = np.inf; seen = 0; arg = None
    for r in R:
        for s in range(0, len(kc), 6000):
            sel = kc[s:s + 6000]
            g = gaps(S, la, lb, m, np.broadcast_to(r, (len(sel), 2, 3)), K[sel[:, 0]], K[sel[:, 1]])
            seen += len(sel)
            if g.min() < best:
                best = float(g.min()); t = int(np.argmin(g)); arg = (r.tolist(), K[sel[t, 0]].tolist(), K[sel[t, 1]].tolist())
            if best <= 1e-9:
                return name, 0.0, seen, arg
    return name, best, seen, arg


if __name__ == "__main__":
    I4 = np.eye(4).tolist()
    Q = [[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]]
    R = [[1, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
    Q2 = [[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 0]]
    R2 = [[0, 1, 1, 1], [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]]
    items = [
        ("two-level: A = identity pattern, B = Q", I4, Q),
        ("two-level: A = identity pattern, B = R", I4, R),
        ("two-level: A = Q-type, B = identity pattern", Q2, I4),
        ("two-level: A = Q-type, B = R", Q2, R),
        ("two-level: A = R-type, B = identity pattern", R2, I4),
        ("two-level: A = R-type, B = Q", R2, Q),
        ("four-level certified example (excess >= 1 at 4x4)", [[0, 0, 4, 4], [1, 0, 0, 0], [0, 3, 0, 4], [0, 3, 3, 0]], [[4, 0, 0, 0], [0, 4, 0, 1], [0, 0, 4, 1], [0, 1, 0, 3]]),
        ("values 0..3 example (excess 1/2 at 4x4)", [[3, 2, 2, 2], [0, 1, 0, 1], [2, 3, 3, 2], [2, 2, 3, 3]], [[2, 2, 3, 1], [2, 2, 2, 2], [3, 2, 2, 0], [2, 3, 2, 0]]),
        ("values 0..8 example (excess 2 at 4x4)", [[8, 3, 0, 8], [1, 1, 5, 0], [8, 8, 2, 0], [2, 7, 1, 7]], [[3, 0, 8, 2], [8, 0, 3, 2], [4, 1, 3, 7], [0, 5, 4, 2]]),
    ]
    with Pool(9) as pool:
        for name, best, seen, arg in pool.imap(task, items):
            print(f"{name}: smallest excess after zero-padding to 6x6: {best:.4f} (routes examined {seen}); best route rows {arg[0]} inner {arg[1]} cols {arg[2]}", flush=True)
