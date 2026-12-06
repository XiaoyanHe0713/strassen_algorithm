"""Measure upstream direct TBLIS 2017 binary tensor contractions on recorded layouts."""
import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits
from kernel_screen import node_cases


def operand(array, labels):
    steps = [s//array.itemsize for s in array.strides]
    span = 1 + sum(s*(n-1) for n,s in zip(array.shape,steps))
    if span != array.size or min(steps)<0:
        raise ValueError("expected a dense, permuted positive-stride view")
    descriptor = [len(labels), *map(ord,labels), *array.shape, *steps]
    return (np.asarray(descriptor,dtype="<i4").tobytes() +
            np.ravel(array,order="K").astype("<f8",copy=False).tobytes())


def summarize(rows, rounds, destination):
    groups=defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key=(row["model"],row["node"],int(row["threads"]))
        method=row["method"]
        trial=int(row["trial"])
        if trial in groups[key][method]:
            raise ValueError("duplicate trial in group")
        groups[key][method][trial]=float(row["us"])
    summaries=[]
    for (model,node,threads),methods in groups.items():
        if any(set(times)!=set(range(rounds)) for times in methods.values()):
            raise ValueError("incomplete randomized rounds")
        med={name:median(times.values()) for name,times in methods.items()}
        ratio=med["tblis-classical"]/med["tblis-rank7"] if "tblis-rank7" in med else None
        summaries.append(dict(model=model,node=node,threads=threads,median_us=med,
                              classical_over_rank7=ratio))
    ratios=[v["classical_over_rank7"] for v in summaries if v["classical_over_rank7"] is not None]
    result=dict(target_commit="6e929ab34c366c4ec6804ad2bf7cae4b84ee81ab",
                convention="direct tensors, C=0 then C+=A*B; clearing C is timed",
                total_rows=len(rows),rounds=rounds,eligible_groups=len(ratios),
                median_wins=sum(x>1 for x in ratios),
                max_relative_error=max(float(row["relative_error"]) for row in rows),
                groups=summaries)
    destination.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("driver",type=Path)
    p.add_argument("traces",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rounds",type=int,default=11)
    p.add_argument("--threads",type=int,nargs="+",default=[1,4])
    args=p.parse_args()
    rows=[]
    with threadpool_limits(1):
        for trace in args.traces:
            for name,ap,bp,cp in node_cases(trace,direct=True):
                payload=b"".join(operand(a,labels) for a,labels in (ap,bp,cp))
                a,la=ap; b,lb=bp
                shared=set(la)&set(lb)
                m=int(np.prod([n for c,n in zip(la,a.shape) if c not in shared]))
                k=int(np.prod([n for c,n in zip(la,a.shape) if c in shared]))
                n=int(np.prod([n for c,n in zip(lb,b.shape) if c not in shared]))
                eligible = all(x%2==0 for x in (m,k,n))
                for threads in args.threads:
                    env=dict(os.environ, TBLIS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
                    proc=subprocess.run([str(args.driver.resolve()),str(args.rounds),str(int(eligible))],
                                        input=payload,env=env,capture_output=True,check=True)
                    for line in proc.stdout.decode().splitlines():
                        t,f,loops,us,error=line.split(",")
                        if not 0 <= float(error) <= 1e-10:
                            raise ArithmeticError((trace,name,f,error))
                        rows.append(dict(model=trace.stem,node=name,m=m,k=k,n=n,threads=threads,
                                         trial=int(t),method=["tblis-classical","tblis-rank7"][int(f)],
                                         repetitions=int(loops),us=float(us),relative_error=float(error)))
    with args.output.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    summarize(rows,args.rounds,args.output.with_suffix(".json"))
    print(f"{len(rows)} TBLIS timings")


if __name__=="__main__":
    main()
