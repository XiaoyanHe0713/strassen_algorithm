"""Repeat the independent review's two paired CPU experiments in its original order."""
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from bench import affinity, bind_gemm
from systems import Runner


def run(outdir, cpu=0):
    outdir.mkdir(parents=True, exist_ok=True)
    affinity(cpu)
    rng = np.random.default_rng(1357911)
    cases = (("wide", (192,384,768), ("ACB","CBA"), 23),
             ("large", (3072,3072,3072), ("gemm","SS"), 7))
    with threadpool_limits(1, user_api="blas"):
        pools = [p for p in threadpool_info() if p["user_api"]=="blas"]
        if not pools or any(p["num_threads"]!=1 for p in pools):
            raise RuntimeError("Expected one active thread per BLAS library")
        for name, (m,k,n), words, rounds in cases:
            a, b = rng.normal(size=(m,k)), rng.normal(size=(k,n))
            out = np.empty((m,n))
            reference, scale = a@b, np.linalg.norm(a)*np.linalg.norm(b)
            methods = {w:(bind_gemm(a,b,out) if w=="gemm" else Runner(a,b,w,out=out).run) for w in words}
            for fn in methods.values():
                error = np.linalg.norm(fn()-reference)/scale
                if not (0 <= error < 1e-13):
                    raise ArithmeticError(error)
            rows = []
            for _ in range(rounds):
                row = {}
                for w in rng.permutation(words):
                    start = perf_counter_ns()
                    methods[w]()
                    row[w] = (perf_counter_ns()-start)*1e-6
                rows.append(row)
            with (outdir/f"replication_{name}.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f,fieldnames=words)
                writer.writeheader()
                writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",type=int,default=0)
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("rerun"))
    args=p.parse_args()
    run(args.out,args.cpu)
