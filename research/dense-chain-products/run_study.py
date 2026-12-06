"""Paired device-resident accuracy and wall-clock measurements on a single GPU."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from chain_algorithm import mixed_center, progressive_product
from accurate import check_integer_kernel, center64_shell32, shell64_core32, split_chain
from chain_cases import case_specs, make_chain, fixed_methods, center32, balanced32
from routes import checked_route


def rel(y, ref, norm):
    return (torch.linalg.vector_norm(y.double() - ref) / norm).item()


@torch.inference_mode()
def run(out, rounds):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(39011)
    rnd = random.Random(41723)
    methods = fixed_methods()
    methods.update(core64=center64_shell32, outside64=shell64_core32,
                   mix1=lambda a: mixed_center(a,1), mix5=lambda a: mixed_center(a,5),
                   split3=lambda a: split_chain(a, limbs=3),
                   split4=lambda a: split_chain(a, limbs=4))
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, tf32=False, fp16_reduced_reduction=False,
                  randomized_rounds=rounds, probe_seed=39011,
                  tolerances=[.01,.0001], metric="relative Frobenius to FP64 reference of stored inputs",
                  timing="synchronized host wall seconds; preexisting contiguous device FP32 inputs; includes selection, validation, allocation, casting and fallback",
                  trials=[], unsupported={})
    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        tmp.replace(out)
    try:
        ok = check_integer_kernel(device="cuda", n=1024)
        if ok is False:
            raise ValueError("integer dot-product check failed")
        report["integer_check"] = "passed"
    except (RuntimeError, TypeError, AssertionError, ValueError) as exc:
        report["integer_check"] = str(exc)
        for key in ("split3","split4"):
            methods.pop(key)
    for split in ("dev","holdout"):
        for n in (512,1024):
            for spec in case_specs(split):
                x = make_chain(n,spec)
                xx = x.double()
                ref = center32(xx)
                norm = torch.linalg.vector_norm(ref)
                agreement = rel(balanced32(xx), ref, norm)
                if agreement > 1e-7:
                    raise ArithmeticError((n,spec,agreement))
                del xx
                entries = {k:(lambda f=f: (f(x), {})) for k,f in methods.items()}
                for tol in report["tolerances"]:
                    for variant in ("simple","simple_center","two_stage","shell","limbs","tensor"):
                        if variant=="limbs" and "split4" not in methods:
                            continue
                        entries[f"{variant}@{tol:g}"] = lambda v=variant,t=tol: checked_route(x,t,v)
                    entries[f"progressive@{tol:g}"] = lambda t=tol: progressive_product(x,t,return_info=True)
                row=dict(split=split, n=n, spec=spec, reference_agreement=agreement, methods={})
                for key in list(entries):
                    if key in report["unsupported"]:
                        entries.pop(key)
                        continue
                    try:
                        y,_ = entries[key]()
                        err=rel(y,ref,norm)
                        del y
                    except (TypeError,RuntimeError) as exc:
                        if not any(s in key for s in ("half_", "tensor@", "split", "limbs@")):
                            raise
                        report["unsupported"][key]=str(exc)
                        entries.pop(key)
                        continue
                    row["methods"][key]={"seconds":[],"error":[],"routes":[]}
                for _ in range(rounds):
                    order=list(entries)
                    rnd.shuffle(order)
                    for key in order:
                        torch.cuda.synchronize()
                        start=time.perf_counter()
                        y, info=entries[key]()
                        torch.cuda.synchronize()
                        elapsed=time.perf_counter()-start
                        measurement=row["methods"][key]
                        measurement["seconds"].append(elapsed)
                        measurement["error"].append(rel(y,ref,norm))
                        if info:
                            measurement["routes"].append(info.get("chosen",info.get("route")))
                        del y
                report["trials"].append(row)
                save()
                print(split, n, spec["id"], "completed", len(report["trials"]), flush=True)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--output",type=Path,default=Path("dense-chain-study.json"))
    args=parser.parse_args()
    run(args.output,args.rounds)
