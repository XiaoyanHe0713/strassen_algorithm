"""Force one or more dynamic rank-seven nodes using the original archived calibration.

Three head-to-head arms distinguish the loss from kernel substitution and from
moving to a different tree/layout. The same-structure classical arm may choose
whether to prepack each constant input in its own preferred format.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import planner as p
from rankkernels import set_kernel_threads
from replay_plans import load_trace, bench


def restore_costs(record):
    profile=record["calibration"]
    costs=p.Costs(profile["anchor_GF_s"],profile["bandwidth_GB_s"])
    for row in profile["profiled_matrix_layouts"]:
        shape=tuple(row["mkn"])
        costs.kernels[(*shape,row["a"],row["b"],False)]=row["classic_s"]
        if "rank7_s" in row:
            costs.kernels[(*shape,"C","C",True)]=row["rank7_s"]
    return costs


def run(profile_file,trace_dir,rounds):
    rec=json.loads(profile_file.read_text(encoding="utf-8"))
    cap,reuse,threads=rec["workspace_cap_bytes"],rec["reuse"],rec["threads"]
    ops,theta,ref,_=load_trace(trace_dir/rec["trace"])
    costs=restore_costs(rec)
    with threadpool_limits(limits=threads,user_api="blas"):
        set_kernel_threads(threads)
        pool,_=p.candidates(ops,cap)
        best=p.choose(pool,reuse,cap,costs)
        if best.describe()!=rec["arms"]["classical"]["plan"]:
            raise ValueError("restored cost table does not reproduce original classical plan")
        forced=p.choose(pool,reuse,cap,costs,True,require_dynamic_rank7=True)
        matching=p.evaluate(p.Candidate(forced.tree,forced.steps,forced.caches),reuse,cap,costs,False)
        arms=bench({"best_classical":best,"matching_classical":matching,"forced_rank7":forced},
                   ops,theta,ref,reuse,cap,rounds)
    fast=np.array([x["bond_s"] for x in arms["forced_rank7"]["samples"]])
    rng=np.random.default_rng(381)
    indices=rng.integers(0,rounds,(10000,rounds))
    comparisons={}
    for key in ("best_classical","matching_classical"):
        classic=np.array([x["bond_s"] for x in arms[key]["samples"]])
        logs=np.log(classic/fast)
        paired=np.exp(logs[indices].mean(axis=1))
        comparisons[key]={"geomean_classical_over_forced":float(np.exp(logs.mean())),
                          "paired_bootstrap_95pct":np.quantile(paired,[.025,.975]).tolist()}
    return {"calibration_file":profile_file.name,"trace":rec["trace"],"threads":threads,
            "reuse":reuse,"arms":arms,"within_session_comparisons":comparisons}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("profile",type=Path)
    a.add_argument("--trace-dir",type=Path,default=Path("traces"))
    a.add_argument("--rounds",type=int,default=17)
    a.add_argument("--output",type=Path,required=True)
    args=a.parse_args()
    result=run(args.profile,args.trace_dir,args.rounds)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(result["trace"],result["threads"],{k:round(v["median_bond_s"]*1e3,4) for k,v in result["arms"].items()})
