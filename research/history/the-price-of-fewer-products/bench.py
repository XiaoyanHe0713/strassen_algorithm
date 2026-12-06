"""Paired one-core binary64 matrix benchmarks. Compile native/build.py first."""
import argparse
import csv
import ctypes as ct
from itertools import combinations, permutations
import json
from math import comb, nan
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import threadpoolctl
from kernel import multiply
from model import word_cost
from systems import Runner, _runtime


ROTATIONS = ["".join(w) for w in permutations("ABC")]
SINGLES = ["K","S","A","B","C","L"]
CASES = {
    "square": ((768,768,768), ["gemm","numpy",*SINGLES,"SS","SL","LS",*ROTATIONS]),
    "inner": ((384,768,192), ["gemm","numpy",*SINGLES,*ROTATIONS]),
    "wide": ((192,384,768), ["gemm","numpy",*SINGLES,*ROTATIONS]),
    "odd": ((385,769,193), ["gemm","numpy","K","S","L","ABC","CBA"]),
    "large": ((1536,1536,1536), ["gemm","numpy","K","S","A","B","C","L","SS","SL","LS"]),
    "reference": ((192,192,192), ["gemm","numpy","S","ABC","py_S","py_ABC"]),
    "largest": ((3072,3072,3072), ["gemm","numpy","K","S","L","SS"]),
}


def bind_gemm(a,b,c):
    _, address, wide, *_ = _runtime()
    dim = ct.c_int64 if wide else ct.c_int
    i, f, p = ct.c_int, ct.c_double, ct.c_void_p
    fn = ct.CFUNCTYPE(None,i,i,i,dim,dim,dim,f,p,dim,p,dim,f,p,dim)(address)
    m,k = a.shape
    n = b.shape[1]
    args=(101,111,111,m,n,k,1.0,a.ctypes.data,k,b.ctypes.data,n,0.0,c.ctypes.data,n)
    def run():
        fn(*args)
        return c
    return run


def affinity(cpu):
    if cpu < 0:
        return None
    if os.name == "nt":
        dll=ct.windll.kernel32
        mask=ct.c_size_t()
        system=ct.c_size_t()
        proc=ct.c_void_p(-1)
        if not dll.GetProcessAffinityMask(proc,ct.byref(mask),ct.byref(system)):
            raise OSError("GetProcessAffinityMask failed")
        if not (mask.value & (1<<cpu)):
            raise ValueError(f"CPU {cpu} is outside the current process mask {mask.value:#x}")
        if not dll.SetProcessAffinityMask(proc,ct.c_size_t(1<<cpu)):
            raise OSError("SetProcessAffinityMask failed")
    elif hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    else:
        raise OSError("pinning is unavailable on this platform; pass --cpu -1")
    return cpu


def machine():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0]
    return platform.processor() or platform.machine()


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as output:
        w=csv.DictWriter(output, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def timed_case(label,shape,methods,rounds,order_rng,seed):
    m,k,n=shape
    inputs=np.random.default_rng(seed)
    a=inputs.standard_normal((m,k))
    b=inputs.standard_normal((k,n))
    c=np.empty((m,n))
    target=a@b
    scale=np.linalg.norm(a)*np.linalg.norm(b)
    actions, meta = {}, {}
    for method in methods:
        word="" if method in ("gemm","numpy") else method.removeprefix("py_")
        cost=word_cost(word,shape)
        arena,pad=None,None
        if method=="gemm":
            action=bind_gemm(a,b,c)
            arena,pad=0,0
        elif method=="numpy":
            action=lambda: np.matmul(a,b,out=c)
            arena,pad=0,0
        elif method.startswith("py_"):
            action=lambda w=word: multiply(a,b,w)
        else:
            plan=Runner(a,b,word,out=c)
            action=plan.run
            arena,pad=plan.arena.nbytes,plan.padding_bytes
        difference=float(np.linalg.norm(action()-target)/scale)
        if not (0 <= difference <= 5e-14):
            raise AssertionError((shape,word,difference))
        actions[method]=action
        meta[method]=dict(case=label,m=m,k=k,n=n,method=method,
                          padded_m=cost.padded_shape[0],padded_k=cost.padded_shape[1],
                          padded_n=cost.padded_shape[2],leaf_calls=cost.leaf_calls,
                          leaf_multiplies=cost.leaf_multiplies,leaf_additions=cost.leaf_additions,
                          u_adds=cost.linear[0],v_adds=cost.linear[1],w_adds=cost.linear[2],
                          linear_total=sum(cost.linear),arena_bytes=arena,padding_bytes=pad,
                          scaled_error=difference)
    rows=[]
    # Validation above warms every method once; a second randomized warm-up
    # precedes the measured rounds. Equal repeat counts within each case.
    batch=3 if label=="reference" else 1
    for trial in range(-1,rounds):
        for position,method in enumerate(order_rng.permutation(methods)):
            action=actions[method]
            start=perf_counter_ns()
            for _ in range(batch):
                action()
            ns=(perf_counter_ns()-start)/batch
            if trial >= 0:
                rows.append(dict(case=label,trial=trial,position=position,method=method,
                                 batch=batch,ms=ns/1e6))
    summaries=[]
    times={method:np.array([r["ms"] for r in rows if r["method"]==method]) for method in methods}
    for method,t in times.items():
        lo,mid,hi=np.quantile(t,[0.25,0.5,0.75])
        d=times["gemm"]/t
        summaries.append(dict(**meta[method],q25_ms=lo,median_ms=mid,q75_ms=hi,
                              paired_gemm_speedup=np.median(d),
                              speedup_q25=np.quantile(d,.25),speedup_q75=np.quantile(d,.75),
                              faster_than_gemm=int((t<times["gemm"]).sum()),rounds=rounds))
    pairs=[]
    if all(w in methods for w in ROTATIONS):
        for x,y in combinations(ROTATIONS,2):
            a_time,b_time=times[x],times[y]
            ratio=b_time/a_time
            # Largest symmetric order-statistic interval with >=95% coverage
            # for a population median under independent continuous pairs.
            nobs=len(ratio)
            ranks=[j for j in range(1,(nobs+1)//2+1)
                   if 1-2*sum(comb(nobs,i) for i in range(j))/2**nobs>=0.95]
            lo=hi=nan
            if ranks:
                j=max(ranks)
                lo,hi=sorted(ratio)[j-1],sorted(ratio)[-j]
            pairs.append(dict(case=label,x=x,y=y,linear_x=meta[x]["linear_total"],
                              linear_y=meta[y]["linear_total"],median_time_y_over_x=np.median(ratio),
                              lower_order_stat=lo,upper_order_stat=hi,
                              x_faster=int((a_time<b_time).sum()),rounds=nobs))
    return rows,summaries,pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds",type=int,default=9)
    parser.add_argument("--cpu",type=int,default=-1,help="pin to a process-allowed logical CPU")
    parser.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("results"))
    args=parser.parse_args()
    if args.rounds<1:
        parser.error("positive round count required")
    core=affinity(args.cpu)
    args.output.mkdir(exist_ok=True,parents=True)
    trials,summaries,pairs=[],[],[]
    with threadpoolctl.threadpool_limits(limits=1,user_api="blas"):
        run_env=dict(processor=machine(),platform=platform.platform(),python=sys.version,
                     numpy=np.__version__,threadpoolctl=threadpoolctl.__version__,
                     blas=[{k:v for k,v in b.items() if k!="filepath"} for b in threadpoolctl.threadpool_info()],
                     symbol=_runtime()[3],logical_cpu=core,rounds=args.rounds,
                     inputs="binary64 contiguous, independent standard normal; seed 18771 + case index",
                     order_seed="89301 + case index",clock="perf_counter_ns",
                     cases=args.cases)
        for ci,label in enumerate(CASES):
            if label not in args.cases:
                continue
            shape,methods=CASES[label]
            case=timed_case(label,shape,methods,args.rounds,np.random.default_rng(89301+ci),18771+ci)
            for dst,src in zip((trials,summaries,pairs),case):
                dst.extend(src)
            print(label,[(r["method"],round(r["median_ms"],2)) for r in case[1]],flush=True)
    write_csv(args.output/"timings_raw.csv",trials)
    write_csv(args.output/"timings_summary.csv",summaries)
    if pairs:
        write_csv(args.output/"timings_pairs.csv",pairs)
    (args.output/"timings_environment.json").write_text(json.dumps(run_env,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
