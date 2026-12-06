"""Exact-reference study of exterior scaling in mixed multiplication words."""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from kernel import multiply
from scale_support import certified_mask, path_envelope


WORDS = ("", "K", "S", "SS", "A", "B", "C", "L", *map("".join, itertools.permutations("ABC")))
SEEDS = tuple(range(3601, 3608))
N = 24


def integer_grid(array):
    ratios = [float(x).as_integer_ratio() for x in array.flat]
    bits = max(d.bit_length()-1 for _, d in ratios)
    z = [n << (bits - d.bit_length()+1) for n, d in ratios]
    return np.array(z, dtype=object).reshape(array.shape), bits


def exact_reference(a, b):
    x, ex = integer_grid(a)
    y, ey = integer_grid(b)
    return x @ y, abs(x) @ abs(y), ex+ey


def errors(z, reference):
    exact, magnitude, e = reference
    num, en = integer_grid(z)
    shift = max(e, en)
    delta = abs(num * (1 << (shift-en)) - exact * (1 << (shift-e)))
    mag = magnitude * (1 << (shift-e))
    eta = np.array([x/y if y else (math.inf if x else 0.) for x, y in zip(delta.flat, mag.flat)])
    denom = (exact * exact).sum() * (1 << (2*(shift-e)))
    numerator = (delta * delta).sum()
    fro = math.sqrt(numerator/denom) if denom else (math.inf if numerator else 0.)
    return eta.reshape(z.shape), fro


def masks(n):
    alternating = 12*(np.arange(n) % 2)
    half = np.zeros(n, dtype=int)
    half[n//2:] = 12
    irregular = np.zeros(n, dtype=int)
    irregular[np.random.default_rng(9851).choice(n, n//2, replace=False)] = 12
    return {"halves": half, "alternating": alternating, "irregular": irregular}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    patterns = masks(N)
    certs = {(w, p): certified_mask(w, d, d) for w in WORDS for p, d in patterns.items()}
    trials, spatial = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for seed in SEEDS:
            x64, y64 = np.random.default_rng(seed).uniform(-1, 1, (2,N,N))
            for dtype in (np.float32, np.float64):
                x, y = x64.astype(dtype), y64.astype(dtype)
                zero = np.zeros(N, dtype=int)
                cases = {"control": (x,y,zero)}
                for p, d in patterns.items():
                    cases[p] = (np.ldexp(x, d[:,None]), np.ldexp(y, d[None,:]), d)
                d = patterns["halves"]
                cases["inner"] = (np.ldexp(x, d[None,:]), np.ldexp(y, -d[:,None]), zero)
                refs = {p:exact_reference(a,b) for p,(a,b,_) in cases.items()}
                bits = np.uint32 if dtype == np.float32 else np.uint64
                for w in WORDS:
                    control = multiply(x,y,w)
                    for p,(a,b,d) in cases.items():
                        z = control if p=="control" else multiply(a,b,w)
                        eta, fro = errors(z, refs[p])
                        certified = differences = diff_cert = ""
                        if p in patterns:
                            mask = certs[w,p]
                            pred = np.ldexp(control, d[:,None]+d[None,:])
                            different = z.view(bits) != pred.view(bits)
                            certified, differences = int(mask.sum()), int(different.sum())
                            diff_cert = int(np.count_nonzero(mask & different))
                            if diff_cert:
                                raise AssertionError((seed,dtype,w,p,diff_cert))
                            if seed==SEEDS[0] and dtype==np.float64 and w in ("ABC","BAC") and p=="halves":
                                for i,j in np.ndindex(z.shape):
                                    spatial.append(dict(word=w, row=i, col=j, eta=eta[i,j],
                                                        certified=int(mask[i,j]), different=int(different[i,j])))
                        trials.append(dict(seed=seed, dtype=np.dtype(dtype).name, word=w or "GEMM",
                                           pattern=p, eta_max=eta.max(), relative_fro=fro,
                                           entries=N*N, certified=certified, different=differences,
                                           different_certified=diff_cert))
    write_rows(out/"accuracy_trials.csv",trials)
    write_rows(out/"accuracy_spatial.csv",spatial)
    summary = []
    for key, group in itertools.groupby(sorted(trials,key=_group), key=_group):
        group=list(group)
        v=[r["eta_max"] for r in group]
        summary.append(dict(dtype=key[0],word=key[1],pattern=key[2],seeds=len(group),eta_median=median(v),
                            eta_min=min(v),eta_max=max(v),fro_median=median(r["relative_fro"] for r in group),
                            certified_per_matrix=group[0]["certified"],
                            different_all_seeds=sum(r["different"] for r in group) if group[0]["different"]!="" else ""))
    write_rows(out/"accuracy_summary.csv",summary)
    profile=[]
    for w in WORDS:
        g,j=path_envelope(w)
        profile.append(dict(word=w or "GEMM",output_blocks=g.size,Gmin=g.min(),Gmax=g.max(),
                            Jmin=j.min(),Jmax=j.max()))
    write_rows(out/"path_envelopes.csv",profile)


def _group(row):
    return row["dtype"],row["word"],row["pattern"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("results"))
    run(parser.parse_args().out)
