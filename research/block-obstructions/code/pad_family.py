"""Unbalanced splits of a 6x6 input, realised by zero-padding:
   k = 1:  5 + 1  (pad to 10x10, 5x5 blocks)        k = 2:  4 + 2  (pad to 8x8, 4x4 blocks)
One half holds 6-k real labels, the other k real labels plus pads.  Padded outputs are not needed.
Every relabelling of that shape is enumerated (rows: big half first; inner and columns: both orientations).
Usage: pad_family.py INPUT.json K
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pad6 import BIG, gaps
from probe import Sampler


def family(k, flipped):
    nb = 6 - k
    pads = list(range(6, 6 + nb - k))
    out = []
    for small in itertools.combinations(range(6), k):
        big = [x for x in range(6) if x not in small]
        for pos in itertools.permutations(range(nb), k):
            half1 = [None] * nb
            for x, p in zip(small, pos):
                half1[p] = x
            it = iter(pads)
            half1 = [next(it) if v is None else v for v in half1]
            out.append([half1, big] if flipped else [big, half1])
    return np.array(out)


def task(item):
    la6, lb6, k, fi, fc = item
    nb = 6 - k; N2 = 2 * nb
    la = np.full((N2, N2), -BIG); lb = np.full((N2, N2), -BIG)
    la[:6, :6] = la6; lb[:6, :6] = lb6
    m = np.full((N2, N2), BIG); m[:6, :6] = (la6[:, :, None] + lb6[None, :, :]).max(axis=1)
    S = Sampler(nb)
    R, KI, KC = family(k, False), family(k, fi), family(k, fc)
    kc = np.array([(a, b) for a in range(len(KI)) for b in range(len(KC))])
    chunk = 1500 if k == 1 else 3000
    best = np.inf; seen = 0; arg = None
    for r in R:
        for s in range(0, len(kc), chunk):
            sel = kc[s:s + chunk]
            g = gaps(S, la, lb, m, np.broadcast_to(r, (len(sel), 2, nb)), KI[sel[:, 0]], KC[sel[:, 1]])
            seen += len(sel)
            if g.min() < best:
                best = float(g.min()); t = int(np.argmin(g)); arg = (r.tolist(), KI[sel[t, 0]].tolist(), KC[sel[t, 1]].tolist())
            if best <= 1e-9:
                return k, fi, fc, 0.0, seen, arg
    return k, fi, fc, best, seen, arg


if __name__ == "__main__":
    d = json.loads(Path(sys.argv[1]).read_text()); k = int(sys.argv[2])
    la, lb = np.array(d["la"], float), np.array(d["lb"], float)
    items = [(la, lb, k, fi, fc) for fi in (False, True) for fc in (False, True)]
    with Pool(4) as pool:
        for k, fi, fc, best, seen, arg in pool.imap(task, items):
            print(f"{6 - k}+{k} split, inner {'flipped' if fi else 'same side'}, columns {'flipped' if fc else 'same side'}:"
                  f" smallest excess {best:.4f} levels ({seen} relabellings examined); best: rows {arg[0]} inner {arg[1]} cols {arg[2]}", flush=True)
