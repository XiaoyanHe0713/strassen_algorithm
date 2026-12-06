"""4x4 rates for the family that produced 6x6 obstructions: A = identity pattern, B random with 2 or 3 levels."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyclegap import CycleSolver

if __name__ == "__main__":
    C = CycleSolver(2); g = np.random.default_rng(6)
    for levels, n in ((2, 4000), (3, 4000)):
        vals = Counter()
        for _ in range(n):
            la = np.eye(4) * (levels - 1.0); lb = g.integers(0, levels, (4, 4)).astype(float)
            f = float(C.gaps(la, lb).min())
            if f > 1e-9:
                vals[round(f, 4)] += 1
        print(f"4x4, A = identity pattern, B random with {levels} levels: {n} inputs; no zero-excess relabelling for {sum(vals.values())}"
              f" ({100 * sum(vals.values()) / n:.2f}%); smallest-excess values {dict(sorted(vals.items()))}")
