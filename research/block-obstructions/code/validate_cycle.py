"""Cross-check the cycle-mean formulation against the general linear program."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import Solver
from cyclegap import CycleSolver

for n in (1, 2):
    C = CycleSolver(n); S = Solver(n)
    print(f"n={n}: routes {len(C.routes)}, paths {len(C.sp)}, ghost edge types {len(C.edge_ids)}, nodes {C.V},"
          f" simple cycles {len(C.cycles)} (by length: {np.bincount([len(c) for c in C.cycles]).tolist()})")
    g = np.random.default_rng(5 + n)
    worst = 0.0; checked = 0
    for trial in range(40 if n == 2 else 200):
        kind = trial % 4
        if kind == 0:
            la, lb = g.uniform(0, 1, (2, 2*n, 2*n))
        elif kind == 1:
            la, lb = g.integers(0, 2, (2, 2*n, 2*n)).astype(float)
        elif kind == 2:
            la, lb = g.integers(-6, 7, (2, 2*n, 2*n)).astype(float)
        else:
            la, lb = -8.0 * (g.uniform(0, 1, (2, 2*n, 2*n)) < 0.7)
        fast = C.gaps(la, lb)
        pick = g.choice(len(C.routes), size=min(len(C.routes), 25), replace=False)
        for r in pick:
            worst = max(worst, abs(fast[r] - S.optimum(la, lb, int(r)))); checked += 1
    print(f"   {checked} (input, route) pairs: largest |cycle-mean value - LP optimum| = {worst:.2e}")
C = CycleSolver(2)
g = np.random.default_rng(0)
la, lb = g.integers(-6, 7, (2, 4, 4)).astype(float)
t = time.time()
for _ in range(200):
    C.gaps(la, lb)
print("time per input, all 864 routes:", round((time.time() - t) / 200 * 1000, 2), "ms")
