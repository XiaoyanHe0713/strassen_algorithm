"""Calibrate and replay classical and mixed plans on captured two-site matvecs.

Usage: python replay_plans.py traces/ising.npz --threads 1 --output results/ising-1.json
Calibration uses independent random matrix operands at the recorded shapes.
Real trial vectors and TeNPy's output are used only for timing and verification.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import planner as p
from rankkernels import rank7, rank7_workspace, set_kernel_threads, describe_backend


def load_trace(filename):
    with np.load(filename, allow_pickle=False) as z:
        ops={n:z[n] for n in p.NAMES[:4]}
        theta, ref=z["theta"],z["reference"]
    if theta.ndim==4:
        theta,ref=theta[None],ref[None]
    if len(theta)!=len(ref) or ref.ndim!=5 or not len(theta):
        raise ValueError("capture requires matched trial vectors and references")
    meta=Path(filename).with_suffix(".json")
    meta=json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    return {**ops,"theta":theta[0]},theta,ref,meta


def clock(f):
    a=time.perf_counter()
    v=f()
    return time.perf_counter()-a, v


def time_kernel(f, pilot):
    # Record the median of several independent short batches, extending cheap
    # kernels to reduce clock granularity without making large kernels repeat.
    batch=max(1,min(32,math.ceil(.00025/max(pilot,1.e-7))))
    samples=[]
    for _ in range(5):
        a=time.perf_counter()
        for _ in range(batch):
            f()
        samples.append((time.perf_counter()-a)/batch)
    return median(samples)


def make_profile(pool, reuse, cap, budget, seed=719):
    costs=p.Costs()
    rng=np.random.default_rng(seed)
    src=rng.normal(size=(512,512))
    warm,_=clock(lambda:src.T.copy())
    costs.bandwidth_gbs=src.nbytes/(time_kernel(lambda:src.T.copy(),warm)*1.e9)
    a,b=rng.normal(size=(256,256)),rng.normal(size=(256,256))
    warm,_=clock(lambda:a@b)
    costs.gflops=(2*256**3)/(time_kernel(lambda:a@b,warm)*1.e9)
    prior=[p.evaluate(c,reuse,cap,costs,False) for c in pool]
    best=min(c.score(reuse) for c in prior)
    # Each connected tree gets an equal chance to contribute layouts. Prefer
    # shapes on plausible competitors, allowing a threefold modeled margin.
    nearest={}
    for c in sorted(prior,key=lambda x:x.score(reuse)):
        if c.score(reuse)>3*best:
            break
        entries=nearest.setdefault(c.tree,[])
        signature=tuple((s.shape,s.a.access,s.b.access) for s in c.steps)
        if len(entries)<8 and all(sig!=signature for sig,_ in entries):
            entries.append((signature,c))
    votes=Counter()
    for entries in nearest.values():
        for _,c in entries:
            for s in c.steps:
                weight=costs.node(s)/(len(entries)*c.score(reuse))
                if not any(s.mask & bit == s.mask for bit in c.caches):
                    weight*=reuse
                a,b=s.a.access,s.b.access
                key=(*s.shape,"C" if a=="P" else a,"C" if b=="P" else b)
                votes[key]+=weight
    rows=[]
    backend=None
    try:
        backend=describe_backend()
    except (OSError, RuntimeError) as err:
        backend=str(err)
    fast_profiled=set()
    for (m,k,n,ao,bo),_ in votes.most_common(budget):
        if 8*(m*k+k*n+2*m*n)>cap:
            continue
        a=rng.normal(size=(m,k)) if ao=="C" else rng.normal(size=(k,m)).T
        b=rng.normal(size=(k,n)) if bo=="C" else rng.normal(size=(n,k)).T
        warm,ref=clock(lambda:a@b)
        classic=time_kernel(lambda:a@b,warm)
        costs.kernels[(m,k,n,ao,bo,False)]=classic
        record={"mkn":[m,k,n],"a":ao,"b":bo,"classic_s":classic}
        fast_key=(m,k,n,"C","C",True)
        if (fast_key not in fast_profiled and all(x%2==0 for x in (m,k,n))
                and 8*(m*k+k*n+2*m*n)+rank7_workspace(m,k,n)<=cap):
            fast_profiled.add(fast_key)
            # Free the strided aliases before allocating the contiguous pair.
            a=np.ascontiguousarray(a)
            b=np.ascontiguousarray(b)
            try:
                warm,fast=clock(lambda:rank7(a,b))
            except (OSError,RuntimeError) as err:
                record["rank7_unavailable"]=str(err)
            else:
                relative=float(np.linalg.norm(fast-ref)/max(np.linalg.norm(ref),1.e-300))
                if not np.isfinite(relative) or relative>1.e-11:
                    raise ValueError(f"rank-7 calibration mismatch {m,k,n}: {relative}")
                costs.kernels[fast_key]=time_kernel(lambda:rank7(a,b),warm)
                record.update(rank7_s=costs.kernels[fast_key],rank7_relative_error=relative)
        rows.append(record)
    return costs, {"profiled_matrix_layouts":rows,"eligible_nearby_trees":len(nearest),
                   "bandwidth_GB_s":costs.bandwidth_gbs,"anchor_GF_s":costs.gflops,
                   "rank7_backend":backend,"budget":budget}


def bench(plans,ops,theta,ref,reuse,cap,rounds):
    names=list(plans)
    rng=np.random.default_rng(6531)
    samples={name:[] for name in names}
    err={}
    for name,plan in plans.items():
        exe=p.PreparedPlan(plan,ops,cap)
        errs=[]
        for v,r in zip(theta,ref):
            y=exe.apply(v)
            errs.append(float(np.linalg.norm(y-r)/max(np.linalg.norm(r),1.e-300)))
        err[name]=max(errs)
        if not np.isfinite(err[name]) or err[name]>1.e-10:
            raise ValueError(f"{name} replay error {err[name]}")
    for rnd in range(rounds):
        # Matched replays; cycle through the archived vector subset to reach
        # the actual number of matvecs at this bond.
        for j in rng.permutation(len(names)):
            name=names[j]
            t0=time.perf_counter()
            exe=p.PreparedPlan(plans[name],ops,cap)
            t1=time.perf_counter()
            for i in range(reuse):
                y=exe.apply(theta[i%len(theta)])
                del y
            t2=time.perf_counter()
            samples[name].append({"setup_s":t1-t0,"apply_total_s":t2-t1,"bond_s":t2-t0})
            del exe
    return {n:{"plan":plans[n].describe(),"relative_error":err[n],"samples":samples[n],
               "median_bond_s":median(x["bond_s"] for x in samples[n]),
               "median_setup_s":median(x["setup_s"] for x in samples[n]),
               "median_apply_s":median(x["apply_total_s"]/reuse for x in samples[n])} for n in names}


def run(filename,reuse,threads,cap,rounds,budget):
    ops,theta,ref,meta=load_trace(filename)
    reuse=meta.get("matvec_count",len(theta)) if reuse is None else reuse
    if reuse<1 or threads<1 or rounds<1 or budget<1:
        raise ValueError("reuse, threads, rounds and budget must be positive")
    if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(ref)):
        raise ValueError("trace contains nonfinite values")
    d={"trace":Path(filename).name,"threads":threads,"reuse":reuse,"available_vectors":len(theta),
       "workspace_cap_bytes":cap,"connected_tree_count":len(p.trees())}
    with threadpool_limits(limits=threads,user_api="blas"):
        set_kernel_threads(threads)
        d["blas"]=[{k:v.get(k) for k in ("internal_api","version","num_threads","architecture")}
                   for v in threadpool_info() if v.get("user_api")=="blas"]
        sec,pair=clock(lambda:p.candidates(ops,cap))
        pool,total=pair
        if not pool:
            raise MemoryError("no schedules within working memory cap")
        d.update(enumeration_s=sec,feasible_schedules=len(pool),enumerated_schedules=total,
                 feasible_trees=len({x.tree for x in pool}))
        sec,pair=clock(lambda:make_profile(pool,reuse,cap,budget))
        costs,profile=pair
        d.update(calibration_s=sec,calibration=profile)
        classical_s,classical=clock(lambda:p.choose(pool,reuse,cap,costs))
        local_s,local=clock(lambda:p.choose(pool,reuse,cap,costs,True,classical.tree))
        joint_s,joint=clock(lambda:p.choose(pool,reuse,cap,costs,True))
        d["selection_s"]={"classical":classical_s,"local_on_classical_tree":local_s,"joint":joint_s}
        plans={"classical":classical,"local_on_classical_tree":local,"joint":joint}
        d["arms"]=bench(plans,ops,theta,ref,reuse,cap,rounds)
        d["unique_selected_plans"]=len(set(plans.values()))
    return d


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--reuse",type=int,help="default: captured matvec count")
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--workspace-mib",type=int,default=256)
    ap.add_argument("--rounds",type=int,default=11)
    ap.add_argument("--max-profiles",type=int,default=128)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    result=run(args.trace,args.reuse,args.threads,args.workspace_mib<<20,args.rounds,args.max_profiles)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("trace",result["trace"],"threads",args.threads,"schedules",result["feasible_schedules"],
          "profiles",len(result["calibration"]["profiled_matrix_layouts"]))
    for name,arm in result["arms"].items():
        print(name,arm["median_bond_s"],arm["plan"]["rank7_masks"],arm["relative_error"])
