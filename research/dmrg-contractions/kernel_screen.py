"""Paired FP64 kernel screening on the first actual trial vector at each recorded bond."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import rankkernels


def pair(a, la, b, lb, out):
    """Materialize GEMM operands once, perform the contraction and restore requested labels."""
    red = [c for c in la if c in lb]
    free_a = [c for c in la if c not in red]
    free_b = [c for c in lb if c not in red]
    sizes = dict(zip(la, a.shape))
    sizes.update(zip(lb,b.shape))
    shape = lambda s: math.prod(sizes[c] for c in s)
    xy = ''.join(free_a + free_b)
    if sorted(xy) != sorted(out):
        raise ValueError((la, lb, out))
    A = np.ascontiguousarray(a.transpose([la.index(c) for c in free_a+red])).reshape(shape(free_a),shape(red))
    B = np.ascontiguousarray(b.transpose([lb.index(c) for c in red+free_b])).reshape(shape(red),shape(free_b))
    result = (A @ B).reshape(tuple(sizes[c] for c in xy)).transpose([xy.index(c) for c in out])
    return A, B, result


def node_cases(trace, direct=False):
    """The uncombined and cached side-contraction orders documented by TeNPy TwoSiteH."""
    with np.load(trace, allow_pickle=False) as f:
        L, W0, W1, R = (f[k] for k in ("L","W0","W1","R"))
        theta, reference = f["theta"][0], f["reference"][0]

    def step(name, a, la, b, lb, out):
        A,B,result = pair(a,la,b,lb,out)
        if direct:
            case = name, (a,la), (b,lb), (result,out)
        else:
            case = name, A,B
        return case,result

    case,v = step("uncombined-left",L,"axb",theta,"bpqc","axpqc")
    yield case
    case,v = step("uncombined-site0",W0,"xyip",v,"axpqc","ayiqc")
    yield case
    case,v = step("uncombined-site1",v,"ayiqc",W1,"yzjq","aizjc")
    yield case
    case,v = step("uncombined-right",v,"aizjc",R,"czd","aijd")
    yield case
    np.testing.assert_allclose(v, reference, atol=2e-12, rtol=2e-12)
    case,left = step("cached-setup-left",L,"axb",W0,"xyip","aiybp")
    yield case
    case,right = step("cached-setup-right",W1,"yzjq",R,"czd","yqcjd")
    yield case
    case,v = step("cached-apply-left",left,"aiybp",theta,"bpqc","aiyqc")
    yield case
    case,v = step("cached-apply-right",v,"aiyqc",right,"yqcjd","aijd")
    yield case
    np.testing.assert_allclose(v, reference, atol=2e-12, rtol=2e-12)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--threads", type=int, nargs="+", default=[1,4])
    p.add_argument("--streamed", action="store_true",
                   help="include the previous study's prepared, externally summed rank-7 BLAS implementation")
    args=p.parse_args()
    rng = np.random.default_rng(args.seed)
    rows=[]
    backends={}
    for threads in args.threads:
        rankkernels.set_kernel_threads(threads)
        with threadpool_limits(limits=threads,user_api="blas"):
            backends[threads]=[{k:p.get(k) for k in ("internal_api","version","num_threads","architecture")}
                               for p in threadpool_info() if p.get("user_api")=="blas"]
            providers={p["internal_api"] for p in backends[threads]}
            classical_name=next(iter(providers)) if len(providers)==1 else "numpy-gemm"
            for trace in args.traces:
                for case,A,B in node_cases(trace):
                    m,k=A.shape; n=B.shape[1]
                    expected = A @ B
                    methods = {classical_name: np.matmul, "packed-classical": rankkernels.packed_classical}
                    if all(v%2==0 for v in (m,k,n)):
                        methods["packed-rank7"]=rankkernels.rank7
                        if args.streamed:
                            history = Path(__file__).resolve().parents[1] / "history" / "the-price-of-fewer-products"
                            if str(history) not in sys.path:
                                sys.path.insert(0, str(history))
                            from systems import Runner
                            runner = Runner(A, B, word=("S",))
                            methods["prepared-streamed-rank7"] = lambda a,b: runner.run()
                    errors={}; loops={}
                    for name,func in methods.items():
                        out=func(A,B)
                        errors[name]=np.linalg.norm((out-expected).ravel()) / max(np.linalg.norm(expected.ravel()), np.finfo(float).tiny)
                        if errors[name]>1e-10:
                            raise ArithmeticError((trace,case,name,errors[name]))
                        start=perf_counter_ns()
                        func(A,B)
                        us=(perf_counter_ns()-start)*1e-3
                        loops[name] = max(1,min(24,math.ceil(1500/max(0.1,us))))
                    methods_list=list(methods)
                    for trial in range(args.rounds):
                        for i in rng.permutation(len(methods_list)):
                            name=methods_list[i]
                            start=perf_counter_ns()
                            for _ in range(loops[name]):
                                methods[name](A,B)
                            us=(perf_counter_ns()-start)*1e-3/loops[name]
                            rows.append(dict(model=trace.stem,node=case,m=m,k=k,n=n,threads=threads,
                                             trial=trial,method=name,repetitions=loops[name],us=us,
                                             relative_error=errors[name]))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    groups={}
    for r in rows:
        groups.setdefault((r["model"],r["node"],r["threads"]),{}).setdefault(r["method"],[]).append(r["us"])
    summaries=[]
    for (model,node,threads),times in groups.items():
        med={key:median(x) for key,x in times.items()}
        summaries.append(dict(model=model,node=node,threads=threads,median_us=med,
                              fastest=min(med,key=med.get)))
    args.output.with_suffix(".json").write_text(json.dumps(dict(
        seed=args.seed,numpy=np.__version__,backend=rankkernels.describe_backend(),
        pool=backends,rounds=args.rounds,methodology="inputs are contiguous matrices; streamed rank seven reuses a prepared output and arena; other methods allocate output per call",
        summaries=summaries),indent=2)+"\n",encoding="utf8")
    print(f"{len(rows)} timings, {len(groups)} groups")


if __name__=="__main__":
    main()
