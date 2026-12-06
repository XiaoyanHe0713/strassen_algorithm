"""Does the two-level obstruction survive in 6x6 (one Strassen level over 3x3 blocks)?

All relabellings are enumerated exactly: an arrangement of 6 labels is a set of 3 ordered pairs
(half-0 label, half-1 label), 120 per index; one global half flip is a symmetry, so 60*120*120 = 864,000 routes.
The excess of each route is the maximum cycle mean of the ghost graph (Karp recurrence, 10 nodes).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import Sampler

Q = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]], float)


def pairings(n, anchor=False):
    N = 2 * n
    out = []
    for half0 in itertools.combinations(range(N), n):
        if anchor and 0 not in half0:
            continue
        rest = [x for x in range(N) if x not in half0]
        for half1 in itertools.permutations(rest):
            out.append([list(half0), list(half1)])
    return np.array(out)


def exhaustive(S, la, lb, stop_at_zero=True, chunk=6000):
    """(smallest excess over all routes, number of routes examined)."""
    n = S.n
    R, K = pairings(n, anchor=True), pairings(n)
    best = np.inf; seen = 0
    kc = np.array([(a, b) for a in range(len(K)) for b in range(len(K))])
    for r in R:
        for s in range(0, len(kc), chunk):
            sel = kc[s:s + chunk]
            g = S.gaps(la, lb, np.broadcast_to(r, (len(sel), 2, n)), K[sel[:, 0]], K[sel[:, 1]])
            seen += len(sel); best = min(best, float(g.min()))
            if stop_at_zero and best <= 1e-9:
                return 0.0, seen
    return best, seen


def task(item):
    name, la, lb = item
    S = Sampler(len(la) // 2)
    best, seen = exhaustive(S, np.array(la, float), np.array(lb, float))
    return name, best, seen


def blockdiag(X, Y, fill=0.0):
    out = np.full((len(X) + len(Y), len(X) + len(Y)), fill)
    out[:len(X), :len(X)] = X; out[len(X):, len(X):] = Y
    return out


if __name__ == "__main__":
    I2, J2, Z2 = np.eye(2), np.ones((2, 2)), np.zeros((2, 2))
    I4, I6 = np.eye(4), np.eye(6)
    items = [("check n=2: A = I4, B = Q (expect 0.5)", I4, Q)]
    for nm, Y in (("identity block", I2), ("all-large block", J2), ("all-small block", Z2)):
        items.append((f"A = I6, B = Q (+) {nm}, off-diagonal blocks small", I6, blockdiag(Q, Y)))
        items.append((f"A = I6, B = Q (+) {nm}, off-diagonal blocks large", I6, blockdiag(Q, Y, 1.0)))
    items.append(("A = I6, B = 1 (+) (ones - identity) of size 5", I6, blockdiag(np.ones((1, 1)), 1 - np.eye(5))))
    items.append(("A = I6, B = (ones - identity) of size 3, twice", I6, blockdiag(1 - np.eye(3), 1 - np.eye(3))))
    items.append(("A = I6, B = I2 (+) (ones - identity) of size 4", I6, blockdiag(I2, 1 - np.eye(4))))
    items.append(("A = I6, B = ones - identity of size 6", I6, 1 - np.eye(6)))
    # padding with a much smaller third level (-3): close to padding the 4x4 problem with zeros
    pad = lambda X, lvl: blockdiag(X, np.full((2, 2), lvl), lvl)
    items.append(("4x4 counterexample padded to 6x6 with tiny entries (level -3)", pad(I4, -3.0), pad(Q, -3.0)))
    items.append(("4x4 counterexample padded with tiny entries, identity kept in the pad", blockdiag(I4, I2 * 3 - 3, -3.0), pad(Q, -3.0)))
    g = np.random.default_rng(11)
    for t in range(24):
        items.append((f"random two-level B #{t}, A = I6", I6, g.integers(0, 2, (6, 6)).astype(float)))
    with Pool(11) as pool:
        for name, best, seen in pool.imap(task, items):
            print(f"{name}: smallest excess {best:.4f} (routes examined {seen})", flush=True)
