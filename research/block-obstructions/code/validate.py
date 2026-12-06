"""Validate the solver on the scalar case (n = 1), where the paper's Theorem 3 says the answer.

Reads one archived CSV as data to compare against (path given as argument)."""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import Solver, path_index, routes

S = Solver(1)
print("scalar routes:", len(S.routes), S.routes)
idx = S.idx[0]
print("paths per route:", len(idx), "| nonzero gauge coefficients histogram:",
      np.bincount((S.co[0] != 0).sum(axis=1) // 2, minlength=4).tolist())
# signed occurrences must collapse to the classical product for every route
for n in (1, 2):
    ok = True
    for route in routes(n):
        N = 2 * n
        T = np.zeros((N,) * 6, dtype=int)
        for i, j, p, k, l, q, s in path_index(route, n):
            T[i, j, p, k, l, q] += s
        for i, j, p, k, l, q in np.ndindex(T.shape):
            ok &= T[i, j, p, k, l, q] == int(i == p and j == q and k == l)
    print(f"n={n}: {len(routes(n))} routes, every route reproduces the exact matrix product symbolically: {ok}")

inner_ids = [r for r, (rho, kap, gam) in enumerate(S.routes) if rho == ((0,), (1,)) and gam == ((0,), (1,))]
worst_all = 0.0; both_pos = 0
for bits in itertools.product((0, 1), repeat=8):
    la = np.array(bits[:4], float).reshape(2, 2); lb = np.array(bits[4:], float).reshape(2, 2)
    vals = [S.optimum(la, lb, r) for r in range(4)]
    worst_all = max(worst_all, min(vals))
    both_pos += min(vals[r] for r in inner_ids) > 1e-9
print("all 256 binary masks: largest best-route optimum", worst_all, "| masks where both inner-only routes stay positive:", both_pos)

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", newline="")))
diff = 0.0; pos = 0; eight = 0.0
for r in rows:
    la = np.array(r["a"].split(), float).reshape(2, 2); lb = np.array(r["b"].split(), float).reshape(2, 2)
    vals = [S.optimum(la, lb, k) for k in range(4)]
    mine = min(vals[k] for k in inner_ids)
    diff = max(diff, abs(mine - float(r["min_inner"])))
    pos += mine > 1e-9
    eight = max(eight, min(vals))
print(f"archived LP file, {len(rows)} cases: my inner-route optimum vs archived, largest difference {diff:.2e};"
      f" positive for both inner routes: {pos}; largest best-of-four optimum {eight:.2e}")
