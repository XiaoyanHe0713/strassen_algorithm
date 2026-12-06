"""Independent CPU checks of actual two_sided.py routing and exact cancellation."""
import json
import sys

import numpy as np

from audit_selector import chains, product_ref
from safe_fixture import load_backend


def setup():
    array, backend = load_backend()
    if backend != "PyTorch":
        from audit_selector import Array
        Array.transpose = lambda a, d0, d1: np.swapaxes(np.asarray(a), d0, d1).view(Array)
        Array.abs = lambda a: np.abs(np.asarray(a)).view(Array)
        Array.sum = lambda a, dim: np.asarray(a).sum(axis=dim).view(Array)
        Array.amax = lambda a, dim: np.asarray(a).max(axis=dim).view(Array)
        sys.modules["torch"].stack = lambda seq: np.stack([np.asarray(a) for a in seq]).view(Array)
    return array, backend


if __name__ == "__main__":
    convert, backend = setup()
    from safe_chain import safe_product
    from two_sided import two_sided_product
    results = []
    for n in (512, 1024):
        for family, data in chains(n, 1371 + n):
            x = convert(np.asarray(data))
            reference = product_ref(data)
            for tolerance in (1e-2, 1e-4):
                for name, method in (("one_sided", safe_product), ("two_sided", two_sided_product)):
                    y, info = method(x, tolerance, strategy="progressive")
                    norm = np.linalg.norm(reference)
                    error = None if y is None else float(np.linalg.norm(np.asarray(y)-reference)/norm)
                    assert error is None or error <= tolerance
                    if name == "two_sided":
                        assert error is not None
                    results.append(dict(n=n, family=family, tol=tolerance, method=name,
                                        chosen=info["chosen"], relative_error=error,
                                        normalized_radius=info["reference_radius"]/(4*norm)))
    identity = np.stack([np.eye(8,dtype=np.float32)]*8)
    x = identity.copy()
    x[:2] = 0
    x[0,0,:3] = (2.**80, 1., -2.**80)
    x[0,1,3] = 1.
    x[1,:3,0] = 1.
    x[1,3,1] = 1.
    truth = np.diag([1.,1.]+[0.]*6)
    fixture = {}
    for key, factors in (("exact_cancellation", x), ("identity", identity), ("zero", 0 * identity)):
        rows = {}
        for strategy in ("simple", "simple_center", "simple_mix3", "center_mix3", "progressive", "smart"):
            y, info = two_sided_product(convert(factors), 1e-6, strategy=strategy)
            if key == "exact_cancellation":
                assert y is None or np.linalg.norm(np.asarray(y)-truth) <= 1e-6*np.linalg.norm(truth)
            elif key == "identity":
                np.testing.assert_array_equal(y, identity[0])
            else:
                np.testing.assert_array_equal(y, np.zeros((8, 8)))
            rows[strategy] = info["chosen"]
        fixture[key] = rows
    print(json.dumps({"backend": backend, "trials":results, "exact_fixtures":fixture}, indent=2))
