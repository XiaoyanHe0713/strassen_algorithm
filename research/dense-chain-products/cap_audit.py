"""Validate the class metadata on regenerated, stored FP32 confirmation factors."""
import hashlib
import json
import math
from pathlib import Path

import torch
from confirm_cases import FAMILIES, SEEDS, make_confirm
from safe_chain import _dot_radius, _norm_interval, _PAD, _TINY, _U


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, trials=[])
    for n in (512, 1024):
        identity = torch.eye(n, dtype=torch.float64, device="cuda")
        for family in FAMILIES:
            for seed in SEEDS:
                x = make_confirm(n, family, seed)
                row = dict(n=n, family=family, seed=seed, factor_bounds=[],
                           input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
                for factor in x.double().unbind():
                    gram = factor.T @ factor
                    witness = torch.linalg.cholesky(25 * identity - gram)
                    product = witness @ witness.T
                    residual = (25 * identity - gram) - product
                    f, l, g, h, r = [_norm_interval(v, n*n)[1] for v in
                                     torch.stack([torch.linalg.vector_norm(a) for a in
                                                  (factor, witness, gram, product, residual)]).tolist()]
                    radius = (_dot_radius(f, f, n, n*n) + _dot_radius(l, l, n, n*n)
                              + 8 * _U * (25 * math.sqrt(n) + g + h) + 8 * n * _TINY)
                    bound = math.sqrt((25 + (r + radius) * _PAD) * _PAD) * _PAD
                    if not math.isfinite(bound) or bound >= 5.01:
                        raise ArithmeticError((n, family, seed, bound))
                    row["factor_bounds"].append(bound)
                result["trials"].append(row)
        print("Audited order", n, flush=True)
    Path("dense-chain-cap-audit.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    run()
