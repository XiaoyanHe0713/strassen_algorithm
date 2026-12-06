"""Probe larger blocks by sampling routes.  Finding a zero-gap route proves the input is solvable;
not finding one in the sample proves nothing, so the 'solvable' percentages are lower bounds.

Uses Karp's maximum-cycle-mean recurrence instead of cycle enumeration, validated on n = 2."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver, structural_paths


class Sampler:
    def __init__(self, n):
        self.n = n
        sp = structural_paths(n)
        self.sp = sp[sp[:, 9] != sp[:, 10]]                      # ghost paths only
        self.V = 3 * n + 1
        eid = self.sp[:, 10] * self.V + self.sp[:, 9]            # v * V + u, edge v -> u
        order = np.argsort(eid, kind="stable")
        self.sp = self.sp[order]; eid = eid[order]
        self.starts = np.flatnonzero(np.r_[True, eid[1:] != eid[:-1]])
        self.eids = eid[self.starts]

    def gaps(self, la, lb, rho, kap, gam):
        """rho, kap, gam: integer arrays (batch, 2, n).  Returns the optimal peak gap of each route."""
        sp, V = self.sp, self.V
        m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
        oi = rho[:, sp[:, 0], sp[:, 2]]; oj = gam[:, sp[:, 1], sp[:, 3]]
        p = rho[:, sp[:, 4], sp[:, 2]]; q = gam[:, sp[:, 7], sp[:, 3]]
        k = kap[:, sp[:, 5], sp[:, 8]]; l = kap[:, sp[:, 6], sp[:, 8]]
        c = la[p, k] + lb[l, q] - m[oi, oj]
        Wd = np.full((len(rho), V * V), -np.inf)
        Wd[:, self.eids] = np.maximum.reduceat(c, self.starts, axis=1)
        W = Wd.reshape(-1, V, V)                                  # W[b, v, u]
        F = [np.zeros((len(rho), V))]
        for _ in range(V):
            F.append((F[-1][:, :, None] + W).max(axis=1))
        FV = F[V]
        ratios = np.stack([(FV - F[kk]) / (V - kk) for kk in range(V)], axis=0)   # (V, batch, V)
        lam = ratios.min(axis=0).max(axis=1)
        return np.maximum(lam, 0.0)

    def random_routes(self, g, batch):
        N = 2 * self.n
        mk = lambda: np.argsort(g.random((batch, N)), axis=1).reshape(batch, 2, self.n)
        return mk(), mk(), mk()


SAMP = None


def init(n):
    global SAMP
    SAMP = Sampler(n)


def one(task):
    kind, seed, budget = task
    n = SAMP.n; N = 2 * n
    g = np.random.default_rng(seed)
    if kind == "uniform logs":
        la, lb = g.uniform(0, 1, (2, N, N))
    elif kind == "one large entry per row/column":
        la = np.zeros((N, N)); lb = np.zeros((N, N))
        la[np.arange(N), g.integers(0, N, N)] = g.uniform(0.5, 1, N)
        lb[g.integers(0, N, N), np.arange(N)] = g.uniform(0.5, 1, N)
        la += g.uniform(0, 0.2, (N, N)); lb += g.uniform(0, 0.2, (N, N))
    else:
        la = g.uniform(0, 1, (N, 1)) + g.uniform(0, 1, (1, N)) + g.uniform(0, 0.3, (N, N))
        lb = g.uniform(0, 1, (N, 1)) + g.uniform(0, 1, (1, N)) + g.uniform(0, 0.3, (N, N))
    spread = max(np.ptp(la), np.ptp(lb))
    ident = np.arange(N).reshape(1, 2, n)
    fixed = float(SAMP.gaps(la, lb, ident, ident, ident)[0]) / spread
    best, tried = np.inf, 0
    while tried < budget and best > 1e-9:
        r = SAMP.random_routes(g, 4000)
        best = min(best, float(SAMP.gaps(la, lb, *r).min())); tried += 4000
    return kind, best / spread, fixed, tried


if __name__ == "__main__":
    n = int(sys.argv[1]); count = int(sys.argv[2]); budget = int(sys.argv[3])
    if n == 2:                                                   # validation against the exact enumeration
        C = CycleSolver(2); S2 = Sampler(2); g = np.random.default_rng(3)
        worst = 0.0
        for _ in range(30):
            la, lb = g.integers(-5, 6, (2, 4, 4)).astype(float)
            arr = [np.array([[list(part[0]), list(part[1])] for part in col]) for col in zip(*C.routes)]
            worst = max(worst, float(np.abs(S2.gaps(la, lb, *arr) - C.gaps(la, lb)).max()))
        print("Karp recurrence vs cycle enumeration on all 864 routes, 30 inputs: largest difference", worst)
    kinds = ["uniform logs", "one large entry per row/column", "graded plus noise"]
    tasks = [(k, 9000 + i, budget) for k in kinds for i in range(count)]
    with Pool(12, initializer=init, initargs=(n,)) as pool:
        res = pool.map(one, tasks, chunksize=2)
    for k in kinds:
        rows = np.array([r[1:] for r in res if r[0] == k])
        print(f"n={n} {k:32s} inputs {len(rows)} | zero-gap route found within {budget} sampled routes: {100*(rows[:, 0] <= 1e-9).mean():.1f}%"
              f" (median routes tried {int(np.median(rows[:, 2]))}) | unsolved inputs: best gap/spread median"
              f" {np.median(rows[rows[:, 0] > 1e-9, 0]) if (rows[:, 0] > 1e-9).any() else 0:.3f}"
              f" | fixed formula: zero gap {100*(rows[:, 1] <= 1e-9).mean():.1f}%, median gap/spread {np.median(rows[:, 1]):.3f}")
