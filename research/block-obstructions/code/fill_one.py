"""One pattern pair: symbolic verdict per route and binary64 confirmation.  Usage: fill_one.py "A pattern" "B pattern" [draws]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill import ROUTES, Sym, best_order_ok, fixed_fill, products, zero_entries
from fill_verify import float_fill

if __name__ == "__main__":
    za, zb = eval(sys.argv[1]), eval(sys.argv[2])
    draws = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    ZA, ZB = np.array(za), np.array(zb)
    zero = [[not any(za[i][h] and zb[h][j] for h in range(4)) for j in range(4)] for i in range(4)]
    print("nonzeros:", int(ZA.sum() + ZB.sum()), "| structural zeros of the product:", sum(map(sum, zero)))
    nF = nB = nE = 0
    for r in range(len(ROUTES)):
        sym = Sym(); pr = products(sym, za, zb, r); zs = zero_entries(zero, r)
        nF += not fixed_fill(sym, pr, zs)
        b, e = best_order_ok(sym, pr, zs)
        nB += b; nE += e
    print(f"symbolically exact routes of {len(ROUTES)}: fixed order {nF}; best order per block {nB}; best order per entry {nE}")
    uF, uB, uE, most = float_fill(ZA, ZB, draws, np.random.default_rng(5))
    print(f"binary64, {draws} draws: routes that filled at least once: fixed order {int(uF.sum())}; unsafe for every block order {int(uB.sum())};"
          f" unsafe for every entry order {int(uE.sum())}; most routes filling in a single draw {most[0]}")
