"""Exact integer cancellation fixture for safe_product's checked fallback.

Runs real PyTorch when available. A NumPy adapter exercises the same source
on CPU-only installations without PyTorch.
"""
import json
import sys
import types

import numpy as np


def load_backend():
    try:
        import torch
        return torch.from_numpy, "PyTorch"
    except ModuleNotFoundError:
        from audit_selector import Array
        if not hasattr(Array, "device"):
            Array.device = property(lambda self: "cpu")
        if not hasattr(Array, "is_cuda"):
            Array.is_cuda = False
        vector_norm = lambda a, dim=None: np.linalg.norm(np.asarray(a), axis=dim)
        shim = types.SimpleNamespace(
            float32=np.float32, float64=np.float64, inference_mode=lambda: (lambda f: f),
            randn=lambda shape, **kw: np.random.default_rng(603).standard_normal(shape).view(Array),
            linalg=types.SimpleNamespace(vector_norm=vector_norm), stack=np.stack, cat=np.concatenate,
            zeros_like=np.zeros_like, bmm=lambda a, b: np.matmul(np.asarray(a), np.asarray(b)).view(Array))
        sys.modules["torch"] = shim
        return lambda x: x.view(Array), "NumPy tensor adapter"


if __name__ == "__main__":
    array, backend = load_backend()
    from safe_chain import safe_product
    n = 8
    ident = np.stack([np.eye(n, dtype=np.float32)] * 8)
    x = ident.copy()
    x[:2] = 0
    x[0, 0, :3] = (2.0**80, 1., -2.0**80)
    x[0, 1, 3] = 1.
    x[1, :3, 0] = 1.
    x[1, 3, 1] = 1.
    # The exact mathematical product has (0,0)=2^80 + 1 - 2^80 = 1.
    true = np.diag([1., 1.] + [0.] * (n-2))
    output = {"backend": backend, "outcomes": {}}
    for label, factors in (("exact_cancellation", x), ("identity", ident), ("zero", 0 * ident)):
        rows = {}
        for strategy in ("simple", "simple_center", "simple_mix3", "center_mix3", "progressive", "smart"):
            value, info = safe_product(array(factors), 1e-6, strategy=strategy, spectral_cap=None)
            if label == "exact_cancellation":
                # A backend may evaluate even the cancellation accurately. In this
                # case abstention or an actually accurate output is acceptable.
                if value is not None:
                    assert np.linalg.norm(np.asarray(value)-true) <= 1e-6*np.linalg.norm(true)
            elif label == "identity":
                np.testing.assert_array_equal(value, ident[0])
            else:
                np.testing.assert_array_equal(value, np.zeros((n, n)))
            rows[strategy] = info["chosen"]
        output["outcomes"][label] = rows
    print(json.dumps(output, indent=2))
