"""Test the structural exponent on independently seeded inputs and scale placements."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from accuracy_study import errors, exact_reference, write_rows
from kernel import multiply
from scale_support import scale_intervals


def run(out):
    n = 24
    half = (np.arange(n) >= n//2).astype(int)
    alternating = np.arange(n) % 2
    rng = np.random.default_rng(41731)
    ir, ic = rng.permutation(half), rng.permutation(half)
    masks = {"halves": (half, half), "alternating": (alternating, alternating),
             "independent_masks": (ir, ic)}
    words = ["".join(w) for w in permutations("ABC")]
    exponents = (4, 8, 12, 16, 20)
    structural = {}
    for name, (dr,dc) in masks.items():
        for w in words:
            _, hi = scale_intervals(w, dr, dc)
            structural[name,w] = int(hi.max())
    rows, fits = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for seed in range(6101,6108):
            x,y = np.random.default_rng(seed).uniform(-1,1,(2,n,n))
            for name,(dr,dc) in masks.items():
                history = {w:[] for w in words}
                for q in exponents:
                    a, b = np.ldexp(x, q*dr[:,None]), np.ldexp(y, q*dc[None,:])
                    ref = exact_reference(a,b)
                    for w in words:
                        eta, _ = errors(multiply(a,b,w),ref)
                        value = float(eta.max())
                        history[w].append(value)
                        rows.append(dict(seed=seed, pattern=name, word=w, q=q, eta_max=value))
                for w, vals in history.items():
                    slope = np.polyfit(exponents,np.log2(vals),1)[0]
                    fits.append(dict(seed=seed,pattern=name,word=w,delta=structural[name,w],slope=slope))
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/"amplitude_trials.csv",rows)
    write_rows(out/"amplitude_slopes.csv",fits)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("results"))
    run(p.parse_args().out)
