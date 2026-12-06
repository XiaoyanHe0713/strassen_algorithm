"""CPU audit of routing algebra, Gaussian screening, and the retained FP64 core.

Uses NumPy/BLAS to execute chain_algorithm.py through the tiny tensor adapter
below. This checks the frozen Python control flow independently of CUDA. The
separate GPU timing experiment uses real PyTorch operations.
"""
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
from scipy.special import gammainc


class Array(np.ndarray):
    wide_products = 0

    def double(self):
        return self.astype(np.float64, copy=False)

    def to(self, dtype):
        return self.astype(dtype, copy=False)

    def unbind(self):
        return tuple(self)

    def __matmul__(self, b):
        if self.ndim == b.ndim == 2 and self.shape == b.shape and self.shape[0] == self.shape[1]:
            Array.wide_products += int(self.dtype == np.float64 and b.dtype == np.float64)
        return np.matmul(self.view(np.ndarray), np.asarray(b)).view(Array)


def load_algorithm():
    def randn(shape, *, generator=None, **_):
        rng = np.random.default_rng() if generator is None else generator
        return rng.standard_normal(shape).view(Array)

    shim = types.SimpleNamespace(
        float32=np.float32, float64=np.float64, randn=randn,
        inference_mode=lambda: (lambda f: f),
        bmm=lambda a, b: np.matmul(np.asarray(a), np.asarray(b)).view(Array),
        where=np.where, linalg=types.SimpleNamespace(vector_norm=np.linalg.norm))
    # ndarray.device appeared in NumPy 2. Use an explicit equivalent for 1.x.
    if not hasattr(Array, "device"):
        Array.device = property(lambda self: "cpu")
    source = Path(__file__).with_name("chain_algorithm.py")
    spec = importlib.util.spec_from_file_location("audited_chain_algorithm", source)
    module = importlib.util.module_from_spec(spec)
    original = sys.modules.get("torch")
    try:
        sys.modules["torch"] = shim
        spec.loader.exec_module(module)
    finally:
        if original is None:
            del sys.modules["torch"]
        else:
            sys.modules["torch"] = original
    return module


def chains(n, seed):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((9, n, n)))[0]
    d = np.repeat([4.0, 0.25], n // 2)
    for family, signs in (("clustered", [1] * 4 + [-1] * 4),
                          ("alternating", [1, -1] * 4)):
        x = np.stack([(q[i] * d ** sign) @ q[i + 1].T for i, sign in enumerate(signs)])
        yield family, x.astype(np.float32).view(Array)
    yield "orthogonal", q[:8].astype(np.float32).view(Array)


def product_ref(x):
    # Left fold in double, using a different tree from the candidate and sketch.
    y = np.eye(x.shape[1])
    for a in np.asarray(x, dtype=np.float64):
        y = y @ a
    return y


def audit_routing(alg):
    rows = []
    for n in (512, 1024):
        for name, x in chains(n, 8163 + n):
            p = product_ref(x)
            denominator = np.linalg.norm(p)
            for j, tol in enumerate((1e-2, 1e-3, 1e-4, 1e-6)):
                Array.wide_products = 0
                y, info = alg.progressive_product(
                    x, tol, generator=np.random.default_rng(88001 + n + j), return_info=True)
                wide = Array.wide_products
                relative = float(np.linalg.norm(np.asarray(y, dtype=np.float64) - p) / denominator)
                assert relative <= tol and wide <= 7
                route = info["route"]
                if route.startswith("center") and route != "center":
                    expected_count = int(route[len("center"):])
                    assert wide == expected_count
                    from_scratch = alg.mixed_center(x, expected_count)
                    np.testing.assert_array_equal(y, from_scratch)
                rows.append(dict(n=n, family=name, tol=tol, route=route,
                                 full_square_fp64_products=wide, relerr=relative))
    return rows


def audit_zeros(alg):
    n, tol = 32, 1e-3
    x = np.stack([np.eye(n, dtype=np.float32)] * 8).view(Array)
    zero = np.zeros((n, n), dtype=np.float32).view(Array)
    checks = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for factors, candidate, truth in ((0 * x, zero, True), (x, zero, False),
                                          (0 * x, x[0], False), (x, x[0], True)):
            check = alg.make_check(factors, tol, generator=np.random.default_rng(733))
            passed, _ = check.assess(candidate)
            assert passed == truth
            checks.append(bool(passed))
    return checks


def audit_gaussian(alg, reps=250_000):
    # Extremal test with C=(1+delta)*P, designed to put an inaccurate answer
    # immediately outside the allowed relative error. For P with r equal
    # nonzero singular values, its normalized sketch squared is chi-square(kr)/(kr).
    alpha, candidates, k = 0.01, 5, 16
    tau, delta = 0.001, 0.001001
    f = alg._lower_tail_factor(k, alpha / candidates)
    assert abs(math.exp(k * (1 - f*f + math.log(f*f)) / 2) - alpha/candidates) < 1e-13
    cutoff = (f * tau / (1 + tau) * (1 + delta) / delta) ** 2
    rows = []
    gen = np.random.default_rng(573101)
    for rank in (1, 4, 32):
        nu = k * rank
        false = int((gen.chisquare(nu, reps) <= nu * cutoff).sum())
        exact = float(gammainc(nu/2, nu*cutoff/2))
        assert exact <= alpha/candidates
        assert abs(false - reps*exact) <= 7 * math.sqrt(reps * exact + 1)
        rows.append(dict(rank=rank, draws=reps, false_acceptances=false,
                         exact_probability=exact, candidate_probability_limit=alpha/candidates))
    return rows


if __name__ == "__main__":
    alg = load_algorithm()
    report = {"backend": "NumPy tensor adapter, real CPU BLAS; no GPU timings",
              "numpy": np.__version__, "routing": audit_routing(alg),
              "zero_and_identity": audit_zeros(alg), "statistical": audit_gaussian(alg)}
    print(json.dumps(report, indent=2, allow_nan=False))
