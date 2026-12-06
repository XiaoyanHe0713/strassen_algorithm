"""Independent, paired, residual-checked dense-chain benchmark."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import torch
from accurate import check_integer_kernel, split_chain, shell64_core32
from chain_algorithm import mixed_center
from chain_cases import fixed_methods, center32, balanced32
from confirm_cases import FAMILIES, SEEDS, make_confirm
from safe_chain import safe_product

TOL=1.e-4
CAP=5.01


def cancellation_fixture():
    x=torch.eye(8,device="cuda").repeat(8,1,1)
    x[0].zero_()
    x[1].zero_()
    x[0,0,:3]=torch.tensor([2.**80,1.,-2.**80],device="cuda")
    x[0,1,3]=1.
    x[1,:3,0]=1.
    x[1,3,1]=1.
    y,info=safe_product(x,TOL,spectral_cap=None)
    if y is not None:
        gold=torch.zeros_like(y)
        gold[0,0]=gold[1,1]=1.
        assert torch.equal(y,gold), "Inaccurate output on cancellation fixture"
    return info["chosen"]


@torch.inference_mode()
def run(path,rounds):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.manual_seed(89134)
    rnd=random.Random(93721)
    check_integer_kernel(device="cuda",n=1024)
    data=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
              protocol="confirm_design.md",tolerances=[TOL],cap=CAP,randomized_rounds=rounds,
              probe_seed=89134, pair_order_seed=93721, tf32=False,
              fixture=cancellation_fixture(),trials=[],source_sha256={})
    for name in ("chain_cases.py","chain_algorithm.py","accurate.py","confirm_cases.py",
                 "smart_chain.py","safe_chain.py","confirm_gpu.py"):
        data["source_sha256"][name]=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    fixed=fixed_methods()
    fixed.update({f"core{k}":lambda x,k=k:mixed_center(x,k) for k in range(1,8)})
    fixed.update(outside64=shell64_core32,split3=lambda x:split_chain(x,3),split4=lambda x:split_chain(x,4))
    strategies=("simple","simple_center","simple_mix3","center_mix3","progressive","smart")
    for n in (512,1024):
        cases=[(family,seed) for family in FAMILIES for seed in SEEDS]
        rnd.shuffle(cases)
        for family,seed in cases:
            x=make_confirm(n,family,seed)
            wide=x.double()
            ref=center32(wide)
            norm=torch.linalg.vector_norm(ref)
            agreement=(torch.linalg.vector_norm(balanced32(wide)-ref)/norm).item()
            if not math.isfinite(agreement) or agreement>1e-7:
                raise ArithmeticError((n,family,seed,agreement))
            del wide
            entries={k:lambda f=f:(f(x),{}) for k,f in fixed.items()}
            entries.update({f"{s}@{TOL:g}":lambda s=s:safe_product(x,TOL,strategy=s,spectral_cap=CAP)
                            for s in strategies})
            row=dict(split="confirmation",n=n,spec={"id":f"{family}-{seed}","family":family,"seed":seed},
                     reference_agreement=agreement,methods={})
            for name,fn in entries.items():
                y,info=fn()
                del y
                row["methods"][name]=dict(seconds=[],error=[],routes=[])
            for _ in range(rounds):
                order=list(entries)
                rnd.shuffle(order)
                for name in order:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    y,info=entries[name]()
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    e=(torch.linalg.vector_norm(y.double()-ref)/norm).item() if y is not None else None
                    if e is not None and not math.isfinite(e):
                        e=None
                    rec=row["methods"][name]
                    rec["seconds"].append(elapsed)
                    rec["error"].append(e)
                    if info:
                        rec["routes"].append(info["chosen"])
                    del y
            data["trials"].append(row)
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(data,allow_nan=False))
            temp.replace(path)
            print(n,family,seed,len(data["trials"]),flush=True)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--output",type=Path,default=Path("dense-chain-confirmation.json"))
    args=p.parse_args()
    run(args.output,args.rounds)
