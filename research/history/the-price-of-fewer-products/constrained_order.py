"""Choose a minimum-addition order subject to a structural scale-amplification cap."""
import argparse
import itertools
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from accuracy_study import errors, exact_reference, write_rows
from kernel import multiply
from model import word_cost
from scale_support import scale_intervals


def run(out):
    shape=(24,24,96)
    m,k,n=shape
    row=(np.arange(m)>=m//2).astype(int)
    col=(np.arange(n)>=n//2).astype(int)
    orders=["".join(w) for w in itertools.permutations("ABC")]
    rows=[]
    for w in orders:
        cost=word_cost(w,shape)
        _,upper=scale_intervals(w,row,col)
        rows.append(dict(word=w,linear_additions=sum(cost.linear),multiplications=cost.leaf_multiplies,
                         leaf_additions=cost.leaf_additions,delta=int(upper.max())))
    choose=lambda allowed:min(allowed,key=lambda r:(r["linear_additions"],r["word"]))["word"]
    plain=choose(rows)
    constrained=choose(r for r in rows if r["delta"]<=1)
    trials=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for seed in range(8101,8110):
            rng=np.random.default_rng(seed)
            a=np.ldexp(rng.uniform(-1,1,(m,k)),12*row[:,None])
            b=np.ldexp(rng.uniform(-1,1,(k,n)),12*col[None,:])
            ref=exact_reference(a,b)
            for w in orders+[""]:
                eta,fro=errors(multiply(a,b,w),ref)
                trials.append(dict(seed=seed,word=w or "GEMM",eta_max=float(eta.max()),relative_fro=fro))
    for r in rows:
        r.update(unconstrained_choice=int(r["word"]==plain),capped_choice=int(r["word"]==constrained),
                 median_eta=median(t["eta_max"] for t in trials if t["word"]==r["word"]))
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/"constrained_orders.csv",rows)
    write_rows(out/"constrained_trials.csv",trials)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("results"))
    run(p.parse_args().out)
