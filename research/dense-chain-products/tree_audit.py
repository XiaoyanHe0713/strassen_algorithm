"""Audit all 429 ordered binary FP32 trees and an input-dependent norm heuristic."""
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import time

import torch
from chain_cases import balanced32, center32
from confirm_cases import FAMILIES, SEEDS, make_confirm
from safe_chain import safe_product


@lru_cache(None)
def trees(i,j):
    if i == j:
        return (i,)
    return tuple((a,b) for k in range(i,j) for a in trees(i,k) for b in trees(k+1,j))


def apply_tree(x,tree):
    if isinstance(tree,int):
        return x[tree]
    a,b = tree
    return apply_tree(x,a) @ apply_tree(x,b)


def rms_tree(x):
    # These probes guide the search only. The score is a heuristic for error.
    n = x.shape[-1]
    gen = torch.Generator(device=x.device).manual_seed(91441)
    g = torch.randn((n,8),device=x.device,dtype=x.dtype,generator=gen)
    action = g.expand(8,-1,-1)
    norms = []
    for length in range(1,9):
        action = torch.bmm(x[:9-length],action)
        norms.append(torch.linalg.vector_norm(action,dim=(1,2)))
        action = action[1:]
    rms = (torch.cat(norms)/torch.linalg.vector_norm(g)).tolist()
    score,scale,tree = {},{},{}
    p=0
    for length in range(1,9):
        for i in range(9-length):
            j=i+length-1
            scale[i,j] = rms[p]
            p+=1
            if length==1:
                score[i,j],tree[i,j] = 0.,i
            else:
                cost,k = min((score[i,s]*scale[s+1,j]+scale[i,s]*score[s+1,j]
                              +scale[i,s]*scale[s+1,j],s) for s in range(i,j))
                score[i,j],tree[i,j] = cost,(tree[i,k],tree[k+1,j])
    return tree[0,7]


def errors_all(x,ref,norm):
    # Retain only shorter intervals. Stream roots to bound device workspace.
    cache = {i:x[i] for i in range(8)}
    for length in range(2,8):
        for i in range(9-length):
            for tree in trees(i,i+length-1):
                a,b=tree
                cache[tree] = cache[a] @ cache[b]
    errors = []
    for a,b in trees(0,7):
        product = cache[a] @ cache[b]
        errors.append(torch.linalg.vector_norm(product.double()-ref)/norm)
    return torch.stack(errors).tolist()


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(86731)
    rng = random.Random(11417)
    roots = trees(0,7)
    assert len(roots) == len(set(roots)) == 429
    result = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, tree_labels=roots, trials=[])
    for n in (512,1024):
        cases=[(f,s) for f in FAMILIES for s in SEEDS]
        rng.shuffle(cases)
        for family,seed in cases:
            x=make_confirm(n,family,seed)
            ref=center32(x.double())
            norm=torch.linalg.vector_norm(ref)
            errs=errors_all(x,ref,norm)
            chosen=rms_tree(x)
            row=dict(n=n,family=family,seed=seed,errors=errs,chosen=roots.index(chosen),methods={})
            def heuristic():
                return apply_tree(x,rms_tree(x))
            methods={"rms_tree":heuristic,"center32":lambda:center32(x),"balanced32":lambda:balanced32(x),
                     "capped_progressive":lambda:safe_product(x,1e-4,spectral_cap=5.01)[0]}
            for key,fn in methods.items():
                fn()
                row["methods"][key]=dict(seconds=[],error=[])
            for _ in range(3):
                keys=list(methods)
                rng.shuffle(keys)
                for key in keys:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    y=methods[key]()
                    torch.cuda.synchronize()
                    row["methods"][key]["seconds"].append(time.perf_counter()-start)
                    err=(torch.linalg.vector_norm(y.double()-ref)/norm).item() if y is not None else None
                    row["methods"][key]["error"].append(err)
            assert all(math.isfinite(err) for err in errs)
            result["trials"].append(row)
            path=Path("dense-chain-tree-audit.json")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
            print(n,family,seed,len(result["trials"]),flush=True)


if __name__=="__main__":
    run()
