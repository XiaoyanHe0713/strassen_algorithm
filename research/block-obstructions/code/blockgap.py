"""Peak gap of ONE Strassen level over n-by-n blocks with classical leaves.

A "route" places the 2n rows, the 2n contracted indices and the 2n columns into (half, position).
For a route, the peak gap is minimised over all real diagonal scalings (outside r, s and inside t)
by a small linear program.  Everything here is my own code; nothing is imported from the archive.

Log-magnitudes: la[p, k] = log2|A[p, k]|, lb[k, q] = log2|B[k, q]|.
"""
import itertools

import numpy as np
from scipy.optimize import linprog

# Strassen's seven products on block indices (row half, column half), with signs.
LEFT = [[((0, 0), 1), ((1, 1), 1)], [((1, 0), 1), ((1, 1), 1)], [((0, 0), 1)], [((1, 1), 1)],
        [((0, 0), 1), ((0, 1), 1)], [((0, 0), -1), ((1, 0), 1)], [((0, 1), 1), ((1, 1), -1)]]
RIGHT = [[((0, 0), 1), ((1, 1), 1)], [((0, 0), 1)], [((0, 1), 1), ((1, 1), -1)], [((0, 0), -1), ((1, 0), 1)],
         [((1, 1), 1)], [((0, 0), 1), ((0, 1), 1)], [((1, 0), 1), ((1, 1), 1)]]
OUT = {(0, 0): [(0, 1), (3, 1), (4, -1), (6, 1)], (0, 1): [(2, 1), (4, 1)],
       (1, 0): [(1, 1), (3, 1)], (1, 1): [(0, 1), (1, -1), (2, 1), (5, 1)]}


def arrangements(n, anchor=False):
    """Ways to put 2n labels into two ordered halves, up to relabelling positions in both halves at once.
    anchor=True keeps label 0 in half 0 (used for rows, to quotient by the flip of all three halves)."""
    items = list(range(2 * n))
    out = []
    for half0 in itertools.combinations(items, n):
        if anchor and 0 not in half0:
            continue
        rest = [x for x in items if x not in half0]
        for perm in itertools.permutations(rest):
            out.append((tuple(half0), tuple(perm)))
    return out


def routes(n):
    return [(r, k, c) for r in arrangements(n, True) for k in arrangements(n) for c in arrangements(n)]


def path_index(route, n):
    """Integer array, one row per signed monomial occurrence: (out_row, out_col, p, k, l, q, sign)."""
    rho, kap, gam = route
    rows = []
    for (I, J), terms in OUT.items():
        for t, sw in terms:
            for (P, K), su in LEFT[t]:
                for (L, Q), sv in RIGHT[t]:
                    for i in range(n):
                        for j in range(n):
                            for h in range(n):
                                rows.append((rho[I][i], gam[J][j], rho[P][i], kap[K][h], kap[L][h], gam[Q][j], su*sv*sw))
    return np.array(rows, dtype=np.int64)


def coefficient_matrix(idx, n):
    N = 2 * n
    co = np.zeros((len(idx), 3 * N), dtype=np.int64)
    ar = np.arange(len(idx))
    np.add.at(co, (ar, idx[:, 2]), 1); np.add.at(co, (ar, idx[:, 0]), -1)                # r_p - r_i
    np.add.at(co, (ar, N + idx[:, 5]), 1); np.add.at(co, (ar, N + idx[:, 1]), -1)        # s_q - s_j
    np.add.at(co, (ar, 2*N + idx[:, 3]), 1); np.add.at(co, (ar, 2*N + idx[:, 4]), -1)    # t_k - t_l
    return co


class Solver:
    def __init__(self, n):
        self.n = n
        self.routes = routes(n)
        self.idx = [path_index(r, n) for r in self.routes]
        self.co = [coefficient_matrix(i, n) for i in self.idx]
        N = 2 * n
        self.bounds = [(0, 0) if v % N == 0 else (None, None) for v in range(3 * N)] + [(None, None)]
        self.cost = np.r_[np.zeros(3 * N), 1.0]

    def constants(self, la, lb, r):
        idx = self.idx[r]
        m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
        return la[idx[:, 2], idx[:, 3]] + lb[idx[:, 4], idx[:, 5]] - m[idx[:, 0], idx[:, 1]]

    def fixed_gap(self, la, lb, r, gauge=None):
        """Worst excess for route r with a given gauge vector (r, s, t concatenated); gauge None = no scaling."""
        c = self.constants(la, lb, r)
        return float((c if gauge is None else c + self.co[r] @ gauge).max())

    def optimum(self, la, lb, r, want_dual=False):
        c = self.constants(la, lb, r)
        co = self.co[r]
        # merge identical coefficient rows, keeping the largest constant
        key, inv = np.unique(co, axis=0, return_inverse=True)
        cmax = np.full(len(key), -np.inf); np.maximum.at(cmax, inv.ravel(), c)
        res = linprog(self.cost, A_ub=np.c_[key, -np.ones(len(key))], b_ub=-cmax, bounds=self.bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        if want_dual:
            return res.fun, res.x[:-1], key, cmax, -res.ineqlin.marginals
        return res.fun

    # ---- cheap necessary condition from the two off-diagonal output blocks (a two-path certificate)
    def offdiag_bound(self, la, lb, r):
        n = self.n
        rho, kap, gam = self.routes[r]
        m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
        best = 0.0
        H0r, H1r, H0c, H1c = list(rho[0]), list(rho[1]), list(gam[0]), list(gam[1])
        for h in range(n):
            k, kk = kap[0][h], kap[1][h]
            e1 = (la[H0r, k][:, None] + lb[kk, H1c][None, :] - m[np.ix_(H0r, H1c)]).max()
            e2 = (la[H1r, kk][:, None] + lb[k, H0c][None, :] - m[np.ix_(H1r, H0c)]).max()
            best = max(best, (e1 + e2) / 2)
        return best

    def best_route(self, la, lb, tol=1e-9, stop_at_zero=True):
        """Smallest optimal gap over all routes, with pruning by the cheap bound. Returns (gap, route index)."""
        lower = np.array([self.offdiag_bound(la, lb, r) for r in range(len(self.routes))])
        best, arg = np.inf, -1
        for r in np.argsort(lower, kind="stable"):
            if lower[r] >= best - tol:
                break
            g = self.optimum(la, lb, r)
            if g < best:
                best, arg = g, int(r)
                if stop_at_zero and best <= tol:
                    break
        return best, arg, lower
