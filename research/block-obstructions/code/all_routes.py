"""Certified example against ALL 1728 labelled routes (no symmetry quotient), Strassen and Winograd forms."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blockgap
from certify import LA, LB
from winograd_check import W_LEFT, W_OUT, W_RIGHT

if __name__ == "__main__":
    la, lb = np.array(LA, float), np.array(LB, float)
    full = [(r, k, c) for r in blockgap.arrangements(2) for k in blockgap.arrangements(2) for c in blockgap.arrangements(2)]
    strassen = (blockgap.LEFT, blockgap.RIGHT, blockgap.OUT)
    for name, tables in (("Strassen", strassen), ("Winograd", (W_LEFT, W_RIGHT, W_OUT))):
        blockgap.LEFT, blockgap.RIGHT, blockgap.OUT = tables
        S = blockgap.Solver(2)
        S.routes = full
        S.idx = [blockgap.path_index(r, 2) for r in full]
        S.co = [blockgap.coefficient_matrix(i, 2) for i in S.idx]
        lp = np.array([S.optimum(la, lb, r) for r in range(len(full))])
        print(f"{name}: {len(full)} labelled routes; smallest optimal gap {lp.min():.6f} L bits, largest {lp.max():.6f};"
              f" routes with zero gap {(lp <= 1e-9).sum()}")
