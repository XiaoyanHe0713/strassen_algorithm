"""Checked chain evaluation using only the eight stored matrices.

A second skinny sweep estimates upper bounds on the opnorms of whole prefixes.
Those prefix bounds weight the local roundoff errors of the reference-action
sweep. This avoids requiring spectral-norm metadata for the input factors.
"""
import math

import torch

from chain_algorithm import _extend, _lower_tail_factor, batched, center
from safe_chain import _Reference, _PAD, _TINY, _dot_radius, _gamma, _norm_interval
from smart_chain import _curvature, _methods, _IMPLEMENTATIONS


class _TwoSidedReference(_Reference):
    """Reuse safe_chain's candidate evaluation and replace its reference radius."""

    def __init__(self, x, rtol, probes, alpha, budget, smart, generator):
        self.n = n = x.shape[1]
        self.entries = n * probes
        self.root_k = math.sqrt(probes)
        self.omega, left_omega = torch.randn((2, n, probes), device=x.device, dtype=torch.float64,
                                             generator=generator).unbind()
        a = x.double()
        factors = a.unbind()
        left, right = [left_omega], [self.omega]
        for i in range(8):
            right.append(factors[7-i] @ right[-1])
            if i < 7:
                left.append(factors[i].T @ left[-1])
        self.ref = right[-1]
        left_stack = torch.stack(left)
        # All the Gram matrices are only k by k. Their largest absolute row
        # sum upper-bounds the squared operator norm of each stored skinny Z.
        gram = torch.bmm(left_stack[1:].transpose(1, 2), left_stack[1:])
        row_sums = gram.abs().sum(dim=2).amax(dim=1)
        norms = torch.cat((torch.linalg.vector_norm(a, dim=(1, 2)),
                           torch.linalg.vector_norm(torch.stack(right), dim=(1, 2)),
                           torch.linalg.vector_norm(left_stack, dim=(1, 2)), row_sums)).tolist()
        fs, ys, zs, gram_rows = norms[:8], norms[8:17], norms[17:25], norms[25:]
        self.finite = all(math.isfinite(v) for v in norms)
        self.zero = all(math.isfinite(v) for v in fs) and any(v == 0 for v in fs)
        self.h = None
        self.radius = math.inf
        self.threshold = (_lower_tail_factor(probes, alpha / (2 * budget)) / _PAD
                          * (rtol / (1 + rtol)) / _PAD)
        if not self.finite or self.zero:
            return
        self.h = _curvature(fs, ys, n) if smart else None
        self.omega_norm = _norm_interval(ys[0], self.entries)[1]
        fn = [_norm_interval(v, n * n)[1] for v in fs]
        zn = [_norm_interval(v, self.entries)[1] for v in zs]
        yn = [_norm_interval(v, self.entries)[1] for v in ys]
        q = _lower_tail_factor(probes, alpha / 14) / _PAD
        prefix = [1.]
        tail_radius = 0.
        for j in range(7):
            # Bound ||Zhat_{j+1} - (A1...A_{j+1})ᵀ left_omega||_F first.
            tail_radius = (fn[j] * tail_radius + _dot_radius(fn[j], zn[j], n, self.entries)) * _PAD + _TINY
            gr = (gram_rows[j] * (1 + _gamma(2 * probes + 8)) + (2*probes+2)*_TINY) * _PAD
            gram_error = _dot_radius(zn[j+1], zn[j+1], n, probes*probes)
            op = math.sqrt((gr + self.root_k * gram_error) * _PAD + _TINY) * _PAD
            # For a fixed top left singular vector u of prefix P,
            # ||Pᵀ G||₂ >= ||P||₂ ||uᵀG||₂. The latter random vector is N(0,I_k).
            value = (min(op, zn[j+1]) + tail_radius) * _PAD / (q * self.root_k) * _PAD + _TINY
            prefix.append(min(value, prefix[-1] * fn[j] * _PAD + _TINY))
        total = 0.
        for i in range(8):
            local = _dot_radius(fn[i], yn[7-i], n, self.entries)
            total = (total + prefix[i] * local) * _PAD + _TINY
        self.radius = total
        self.finite = math.isfinite(total)


@torch.inference_mode()
def two_sided_product(x, rtol, strategy="progressive", probes=16, alpha=.01, generator=None):
    """Return (validated product, info) or (None, unresolved); no input norm caps."""
    if x.ndim != 3 or x.dtype != torch.float32 or x.shape[0] != 8 or x.shape[1] != x.shape[2] or not x.shape[1]:
        raise ValueError("Expected eight nonempty square FP32 matrices.")
    if not math.isfinite(rtol) or rtol <= 0 or probes < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid relative tolerance, probe count or probability.")
    fixed = {"simple": ("batched32", "all64"), "simple_center": ("center32", "all64"),
             "simple_mix3": ("batched32", "mix3", "all64"),
             "center_mix3": ("center32", "mix3", "all64")}
    if strategy == "progressive":
        budget = 6
    elif strategy == "smart":
        budget = len(set().union(*(_methods(h, rtol) for h in (None, 1., 2., 50.))))
    elif strategy in fixed:
        budget = len(fixed[strategy])
    else:
        raise ValueError(f"unknown strategy {strategy}")
    ref = _TwoSidedReference(x, rtol, probes, alpha, budget, strategy == "smart", generator)
    attempts = []

    def finish(y, name):
        return y, {"chosen": name, "status": "accepted" if y is not None else "unresolved",
                   "reference_radius": ref.radius if math.isfinite(ref.radius) else None,
                   "attempts": attempts, "h": ref.h, "candidate_budget": budget}

    def check(y, key):
        passed, ratio = ref.assess(y)
        attempts.append((key, ratio if math.isfinite(ratio) else None))
        return passed, ratio

    if ref.zero:
        return finish(torch.zeros_like(x[0]), "zero")
    if not ref.finite:
        return finish(None, "unresolved")
    if strategy != "progressive":
        keys = _methods(ref.h, rtol) if strategy == "smart" else fixed[strategy]
        for key in keys:
            if key.startswith("half_") and not x.is_cuda:
                continue
            y = _IMPLEMENTATIONS[key](x)
            if check(y, key)[0]:
                return finish(y, key)
        return finish(None, "unresolved")
    y = batched(x)
    ok, ratio = check(y, "batched32")
    if ok:
        return finish(y, "batched32")
    if ratio <= 12 * rtol:
        y = center(x)
        if check(y, "center32")[0]:
            return finish(y, "center32")
    wide = x[3].double() @ x[4].double()
    size = 1
    for p in (1, 3, 5, 7):
        wide = _extend(wide, x, size, p, torch.float64)
        size = p
        y = _extend(wide, x, size, 7, x.dtype)
        if check(y, f"center{p}")[0]:
            return finish(y, f"center{p}")
    return finish(None, "unresolved")
