"""Fast exact peak gap for one Strassen level over n-by-n blocks.

Every monomial routed to output (row (I,i), column (J,j)) uses a row that is either the output row or its
partner (same position i, other half), likewise for the column, and its two contracted indices share one
position h.  So only the partner differences matter:
    rho_i = r[(1,i)] - r[(0,i)],  sigma_j = s[(1,j)] - s[(0,j)],  d_h = t[(0,h)] - t[(1,h)].
Each gauge coefficient vector is a difference of two "nodes" among {O, rho_i, -sigma_j, d_h}, so the minimal
gap over all scalings is max(0, maximum cycle mean) of a digraph on 3n+1 nodes.
"""
import itertools

import numpy as np

from blockgap import LEFT, OUT, RIGHT, arrangements, routes


def structural_paths(n):
    """Route-independent list: (I, J, i, j, P, K, L, Q, h, u, v, sign)."""
    def node(kind, pos):
        return 0 if kind == "O" else 1 + {"rho": 0, "sig": 1, "d": 2}[kind] * n + pos
    rows = []
    for (I, J), terms in OUT.items():
        for t, sw in terms:
            for (P, K), su in LEFT[t]:
                for (L, Q), sv in RIGHT[t]:
                    for i in range(n):
                        for j in range(n):
                            for h in range(n):
                                # vector = c_rho*e_rho - c_sig*e_sigbar + c_d*e_d
                                comp = [(P - I, node("rho", i)), (-(Q - J), node("sig", j)), (L - K, node("d", h))]
                                plus = [nd for c, nd in comp if c == 1]
                                minus = [nd for c, nd in comp if c == -1]
                                assert len(plus) <= 1 and len(minus) <= 1, "not a network matrix"
                                u = plus[0] if plus else 0
                                v = minus[0] if minus else 0
                                rows.append((I, J, i, j, P, K, L, Q, h, u, v, su * sv * sw))
    return np.array(rows, dtype=np.int64)


def simple_cycles(nodes, has_edge):
    """All simple directed cycles (as node tuples starting at their smallest node), length >= 2."""
    out = []

    def extend(path, start):
        last = path[-1]
        for nxt in nodes:
            if not has_edge(last, nxt):
                continue
            if nxt == start and len(path) >= 2:
                out.append(tuple(path))
            elif nxt > start and nxt not in path:
                extend(path + [nxt], start)
    for s in nodes:
        extend([s], s)
    return out


class CycleSolver:
    def __init__(self, n):
        self.n = n
        N = 2 * n
        self.sp = structural_paths(n)
        self.routes = routes(n)
        sp = self.sp
        V = 3 * n + 1
        self.V = V
        # edge id = v * V + u  (edge v -> u carries the constraint  c + x_u - x_v <= g)
        self.edge = sp[:, 10] * V + sp[:, 9]
        self.genuine = sp[:, 9] == sp[:, 10]
        ids = np.unique(self.edge[~self.genuine])
        self.edge_ids = ids
        self.col = np.searchsorted(ids, self.edge)                      # column of each path (ignored for genuine)
        part = lambda x: 0 if x == 0 else 1 + (x - 1) // n
        present = set(ids.tolist())
        cyc = simple_cycles(list(range(V)), lambda a, b: (a * V + b) in present)
        self.cycles = cyc
        M = np.zeros((len(cyc), len(ids)))
        for c, nodes in enumerate(cyc):
            L = len(nodes)
            for a in range(L):
                e = nodes[a] * V + nodes[(a + 1) % L]
                M[c, np.searchsorted(ids, e)] += 1.0 / L
        self.M = M
        # per-route index arrays into la, lb, m
        R = len(self.routes)
        self.ix = np.empty((R, len(sp), 6), dtype=np.int64)
        for r, (rho, kap, gam) in enumerate(self.routes):
            rho, kap, gam = np.array(rho), np.array(kap), np.array(gam)
            self.ix[r, :, 0] = rho[sp[:, 0], sp[:, 2]]      # output row
            self.ix[r, :, 1] = gam[sp[:, 1], sp[:, 3]]      # output column
            self.ix[r, :, 2] = rho[sp[:, 4], sp[:, 2]]      # p
            self.ix[r, :, 3] = kap[sp[:, 5], sp[:, 8]]      # k
            self.ix[r, :, 4] = kap[sp[:, 6], sp[:, 8]]      # l
            self.ix[r, :, 5] = gam[sp[:, 7], sp[:, 3]]      # q
        order = np.argsort(self.col[~self.genuine], kind="stable")
        self.ghost = np.flatnonzero(~self.genuine)[order]
        sorted_cols = self.col[self.ghost]
        self.starts = np.flatnonzero(np.r_[True, sorted_cols[1:] != sorted_cols[:-1]])

    def weights(self, la, lb, sel=None):
        ix = self.ix if sel is None else self.ix[sel]
        m = (la[:, :, None] + lb[None, :, :]).max(axis=1)
        c = la[ix[:, self.ghost, 2], ix[:, self.ghost, 3]] + lb[ix[:, self.ghost, 4], ix[:, self.ghost, 5]] \
            - m[ix[:, self.ghost, 0], ix[:, self.ghost, 1]]
        return np.maximum.reduceat(c, self.starts, axis=1)              # (routes, edges)

    def gaps(self, la, lb, sel=None):
        """Optimal peak gap of every route (or of the selected ones)."""
        W = self.weights(la, lb, sel)
        return np.maximum((W @ self.M.T).max(axis=1), 0.0)

    def certificate(self, la, lb, r):
        W = self.weights(la, lb, [r])[0]
        means = self.M @ W
        c = int(np.argmax(means))
        return float(max(means[c], 0.0)), self.cycles[c]

    def node_name(self, x):
        if x == 0:
            return "O"
        kind, pos = divmod(x - 1, self.n)
        return ("rho", "-sigma", "d")[kind] + str(pos)
