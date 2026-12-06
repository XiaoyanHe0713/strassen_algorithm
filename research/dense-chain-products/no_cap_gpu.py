"""New-seed replay of two-sided verification without input norm metadata."""
import json
import math
import random
import time
from pathlib import Path

import torch
from chain_algorithm import mixed_center
from chain_cases import balanced32, center32, fixed_methods
from confirm_cases import FAMILIES, make_confirm
from accurate import split_chain, shell64_core32
from safe_chain import safe_product
from two_sided import two_sided_product
from direct_retry import direct_retry


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(67142)
    rng = random.Random(61784)
    result = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, tolerances=[1e-4], randomized_rounds=3,
                  probe_seed=67142, pair_order_seed=61784, tf32=False, trials=[])
    fixed = fixed_methods()
    fixed.update({f"core{i}": lambda x,i=i: mixed_center(x,i) for i in range(1,8)})
    fixed.update(outside64=shell64_core32, split3=lambda x:split_chain(x,3),
                 split4=lambda x:split_chain(x,4))
    methods = {k:lambda x,f=f:(f(x),{}) for k,f in fixed.items()}
    strategies = ("simple","simple_center","simple_mix3","center_mix3","progressive","smart")
    for s in strategies:
        methods[f"two_{s}@0.0001"] = lambda x,s=s:two_sided_product(x,1e-4,strategy=s)
    methods["one_no_cap@0.0001"] = lambda x:safe_product(x,1e-4)
    for first in ("batched","center"):
        for width in (1,2,3,4,5,6):
            for use_cap in (False, True):
                prefix = "cap" if use_cap else "two"
                methods[f"{prefix}_jump_{first}{width}@0.0001"] = (
                    lambda x,w=width,p=first,c=use_cap:direct_retry(x,1e-4,w,p,c))
    methods["cap_progressive@0.0001"] = lambda x:safe_product(x,1e-4,spectral_cap=5.01)
    cases = [(f,s) for f in FAMILIES for s in (217033,310019)]
    output = Path("dense-chain-no-cap.json")
    for n in (512,1024):
        rng.shuffle(cases)
        for family,seed in cases:
            x = make_confirm(n,family,seed)
            ref = center32(x.double())
            norm = torch.linalg.vector_norm(ref)
            reference_agreement = (torch.linalg.vector_norm(balanced32(x.double())-ref)/norm).item()
            if not math.isfinite(reference_agreement) or reference_agreement > 1e-7:
                raise ArithmeticError((n,family,seed,reference_agreement))
            row = dict(n=n, split="no-cap", spec=dict(id=f"{family}-{seed}",family=family,seed=seed),
                       reference_agreement=reference_agreement,
                       methods={k:dict(seconds=[],error=[],routes=[]) for k in methods})
            for fn in methods.values():
                fn(x)
            for _ in range(3):
                order = list(methods)
                rng.shuffle(order)
                for method in order:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    y,diag = methods[method](x)
                    torch.cuda.synchronize()
                    latency = time.perf_counter()-start
                    err = (torch.linalg.vector_norm(y.double()-ref)/norm).item() if y is not None else None
                    item = row["methods"][method]
                    item["seconds"].append(latency)
                    item["error"].append(err if err is not None and math.isfinite(err) else None)
                    if diag:
                        item["routes"].append(diag["chosen"])
                    del y
            result["trials"].append(row)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(output)
            print(n,family,seed,len(result["trials"]),flush=True)


if __name__ == "__main__":
    run()
