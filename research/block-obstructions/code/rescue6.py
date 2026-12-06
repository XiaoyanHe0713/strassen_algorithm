"""Are all the 6x6 obstructions found so far rescued by an unbalanced 5+1 split (zero-padding to 10x10)?
Usage: rescue6.py ROUND.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pad_family import task

IDENTITY_FAMILY_B = [
    [[2, 2, 2, 1, 1, 2], [0, 2, 1, 1, 0, 1], [2, 0, 0, 2, 0, 2], [0, 0, 2, 1, 2, 1], [0, 1, 0, 1, 2, 2], [1, 0, 2, 1, 1, 0]],
    [[2, 2, 2, 0, 0, 1], [1, 1, 0, 2, 2, 2], [2, 0, 0, 0, 1, 2], [0, 2, 1, 2, 2, 1], [0, 2, 1, 0, 2, 2], [0, 1, 2, 2, 1, 0]],
    [[1, 0, 1, 2, 0, 0], [2, 2, 0, 1, 0, 0], [1, 2, 2, 0, 0, 0], [1, 0, 2, 1, 1, 1], [2, 2, 0, 0, 2, 2], [0, 2, 1, 1, 2, 2]],
    [[2, 1, 2, 2, 0, 2], [2, 2, 0, 0, 2, 2], [1, 1, 0, 0, 0, 2], [0, 1, 2, 0, 2, 2], [2, 0, 0, 1, 2, 1], [0, 2, 0, 2, 1, 1]],
    [[2, 2, 2, 0, 1, 0], [2, 0, 0, 1, 0, 0], [2, 0, 0, 0, 0, 2], [0, 0, 0, 0, 2, 2], [1, 2, 0, 2, 0, 2], [1, 0, 2, 2, 2, 1]],
    [[1, 2, 1, 1, 2, 0], [1, 0, 2, 1, 2, 0], [1, 2, 0, 2, 0, 0], [2, 2, 1, 1, 0, 0], [2, 0, 0, 1, 2, 1], [0, 1, 2, 0, 0, 2]],
    [[1, 2, 0, 2, 0, 0], [2, 1, 1, 0, 0, 1], [1, 0, 1, 1, 2, 2], [1, 0, 2, 2, 0, 1], [0, 2, 0, 1, 1, 2], [2, 1, 0, 2, 2, 0]],
    [[1, 2, 0, 2, 0, 0], [2, 0, 1, 1, 0, 2], [2, 2, 2, 0, 0, 0], [2, 0, 2, 0, 1, 0], [2, 0, 1, 0, 0, 2], [0, 2, 2, 0, 0, 2]],
    [[2, 1, 1, 2, 0, 0], [0, 2, 1, 1, 1, 1], [1, 1, 1, 0, 0, 2], [1, 1, 2, 1, 2, 1], [0, 0, 2, 1, 2, 1], [2, 1, 0, 1, 2, 0]],
    [[0, 2, 0, 0, 2, 1], [1, 1, 2, 1, 2, 2], [2, 0, 2, 0, 2, 0], [2, 2, 2, 0, 0, 1], [0, 0, 2, 1, 2, 1], [0, 2, 2, 1, 0, 1]],
]


def one(item):
    name, la, lb = item
    best = np.inf
    for fi in (False, True):
        for fc in (False, True):
            _, _, _, b, seen, _ = task((la, lb, 1, fi, fc))
            best = min(best, b)
            if best <= 1e-9:
                return name, 0.0
    return name, best


if __name__ == "__main__":
    items = [(f"identity family #{i}", 2.0 * np.eye(6), np.array(B, float)) for i, B in enumerate(IDENTITY_FAMILY_B)]
    for d in json.loads(Path(sys.argv[1]).read_text()):
        items.append((f"guided search seed {d['seed']} (balanced excess {d['exact']:.3f})", np.array(d["la"]), np.array(d["lb"])))
    with Pool(8) as pool:
        res = pool.map(one, items, chunksize=1)
    ok = sum(1 for _, b in res if b <= 1e-9)
    print(f"6x6 obstructions tested: {len(res)}; rescued by a 5+1 split (zero excess): {ok}")
    for name, b in res:
        if b > 1e-9:
            print(f"   NOT rescued: {name}: smallest excess over 5+1 splits {b:.4f}")
