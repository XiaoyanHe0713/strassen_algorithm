"""Finite-roundoff-aware randomized acceptance of a resident FP32 dense chain.

FP64 action products and reductions assume IEEE binary64 arithmetic without
reduced-precision multiplication, and no intermediate overflow. Nonfinite
observed quantities cause abstention. The probability statement idealizes the
independent pseudorandom Gaussian samples as independent standard normals.
An optional spectral_cap must upper-bound the norm of each *stored* factor.
"""
import math
import numbers
import sys

import torch

from chain_algorithm import _extend, _lower_tail_factor, batched, center
from smart_chain import _curvature, _methods, _IMPLEMENTATIONS


_U = 2.0 ** -53
_TINY = sys.float_info.min
_PAD = 1.0 + 64 * _U


def _gamma(m):
    mu = m * _U
    if mu >= 0.25:
        raise ValueError("The array is too large for this rounding model.")
    return mu / (1 - mu)


def _norm_interval(observed, count):
    # A sequential sum of rounded squares bounds ordinary parallel tree
    # reductions as well. Absolute slack covers underflow of squared entries.
    radius = _gamma(2 * count + 12) * observed + 4 * math.sqrt(count * _TINY)
    return max(0.0, (observed - radius) / _PAD), (observed + radius) * _PAD


def _dot_radius(norm_a, norm_b, n, entries):
    # Normwise version of |fl(AB)-AB| <= gamma_(2n) |A| |B|.
    # The absolute term covers tiny scalar results in dot products.
    tiny = (4 * n + 4) * math.sqrt(entries) * _TINY
    return (_gamma(2 * n + 4) * norm_a * norm_b + tiny * (1 + norm_a + norm_b)) * _PAD


def _caps(spectral_cap):
    if spectral_cap is None:
        return None
    if isinstance(spectral_cap, numbers.Real):
        values = [float(spectral_cap)] * 8
    else:
        values = [float(v) for v in spectral_cap]
    if len(values) != 8 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Supply a finite nonnegative scalar or eight spectral norm upper bounds.")
    return values


class _Reference:
    def __init__(self, x, rtol, probes, alpha, budget, caps, smart, generator):
        self.n = n = x.shape[-1]
        self.entries = n * probes
        self.root_k = math.sqrt(probes)
        self.omega = torch.randn((n, probes), device=x.device, dtype=torch.float64,
                                 generator=generator)
        a = x.double()
        actions = [self.omega]
        for factor in reversed(a.unbind()):
            actions.append(factor @ actions[-1])
        self.ref = actions[-1]
        norms = torch.cat((torch.linalg.vector_norm(a, dim=(1, 2)),
                           torch.linalg.vector_norm(torch.stack(actions), dim=(1, 2)))).tolist()
        fs, ys = norms[:8], norms[8:]
        self.finite = all(math.isfinite(v) for v in norms)
        self.zero = all(math.isfinite(v) for v in fs) and any(v == 0 for v in fs)
        self.h = None
        self.radius = math.inf
        self.threshold = (_lower_tail_factor(probes, alpha / budget) / _PAD
                          * (rtol / (1.0 + rtol)) / _PAD)
        if not self.finite or self.zero:
            return
        self.h = _curvature(fs, ys, n) if smart else None
        self.omega_norm = _norm_interval(ys[0], self.entries)[1]
        delta = 0.0
        for j, f in enumerate(reversed(fs)):
            lower_f, upper_f = _norm_interval(f, n * n)
            beta = upper_f
            if caps is not None:
                cap = caps[7 - j]
                if cap < lower_f / (math.sqrt(n) * _PAD):
                    raise ValueError("The supplied spectral cap contradicts the factor's Frobenius norm.")
                beta = min(cap, upper_f)
            prev = _norm_interval(ys[j], self.entries)[1]
            delta = (beta * delta + _dot_radius(upper_f, prev, n, self.entries)) * _PAD + _TINY
        self.radius = delta
        self.finite = self.finite and math.isfinite(delta)

    def assess(self, c):
        wide = c.double()
        z = wide @ self.omega
        # Norm of a difference whose *true exact residual action* is wanted.
        diff = z - self.ref
        cn, dn = torch.stack((torch.linalg.vector_norm(wide),
                              torch.linalg.vector_norm(diff))).tolist()
        if not math.isfinite(cn) or not math.isfinite(dn):
            return False, math.inf
        low, high = _norm_interval(cn, self.n * self.n)
        if low <= 0:
            return False, math.inf
        diff_upper = _norm_interval(dn, self.entries)[1]
        subtraction_bound = (diff_upper + math.sqrt(self.entries) * _TINY) * _PAD
        cand_radius = _dot_radius(high, self.omega_norm, self.n, self.entries)
        total = (subtraction_bound + self.radius + cand_radius) * _PAD + _TINY
        scaled = ((total / self.root_k + _TINY) / low) * _PAD + _TINY
        return math.isfinite(scaled) and scaled <= self.threshold, scaled


@torch.inference_mode()
def safe_product(x, rtol, strategy="progressive", spectral_cap=None, probes=16, alpha=.01,
                 generator=None):
    """Return (validated FP32 matrix or None, diagnostics). All fallbacks are checked.

    For fixed input the potential candidates must not depend on the probes.
    The decision of *which* fixed candidate to try may depend on them. The
    conservative failure budget covers the entire eligible candidate family.
    Caps, if supplied, are trusted input metadata, not estimates from the sketch.
    """
    if x.ndim != 3 or x.dtype != torch.float32 or x.shape[0] != 8 or x.shape[1] != x.shape[2] or x.shape[1] == 0:
        raise ValueError("Expected eight nonempty square FP32 matrices.")
    if not math.isfinite(rtol) or rtol <= 0 or probes < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid relative tolerance, probe count or probability.")
    caps = _caps(spectral_cap)
    plans = {"simple": ("batched32", "all64"), "simple_center": ("center32", "all64"),
             "simple_mix3": ("batched32", "mix3", "all64"),
             "center_mix3": ("center32", "mix3", "all64")}
    if strategy == "progressive":
        budget = 6  # batched, center0, center1, center3, center5, center7
    elif strategy == "smart":
        budget = len(set().union(*(_methods(h, rtol) for h in (None, 1., 2., 50.))))
    elif strategy in plans:
        budget = len(plans[strategy])
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")
    ref = _Reference(x, rtol, probes, alpha, budget, caps, strategy == "smart", generator)
    attempts = []

    def status(chosen):
        return {"chosen": chosen, "status": "unresolved" if chosen == "unresolved" else "accepted",
                "attempts": attempts, "h": ref.h, "candidate_budget": budget,
                "reference_radius": ref.radius if math.isfinite(ref.radius) else None}

    def check(y, name):
        passed, ratio = ref.assess(y)
        attempts.append((name, ratio if math.isfinite(ratio) else None))
        return passed, ratio

    if ref.zero:
        return torch.zeros_like(x[0]), status("zero")
    if not ref.finite:
        return None, status("unresolved")
    if strategy != "progressive":
        keys = _methods(ref.h, rtol) if strategy == "smart" else plans[strategy]
        for key in keys:
            if key.startswith("half_") and not x.is_cuda:
                continue
            y = _IMPLEMENTATIONS[key](x)
            if check(y, key)[0]:
                return y, status(key)
        return None, status("unresolved")
    y = batched(x)
    accepted, ratio = check(y, "batched32")
    if accepted:
        return y, status("batched32")
    if ratio <= 12 * rtol:
        y = center(x)
        if check(y, "center32")[0]:
            return y, status("center32")
    wide = x[3].double() @ x[4].double()
    size = 1
    for promoted in (1, 3, 5, 7):
        wide = _extend(wide, x, size, promoted, torch.float64)
        size = promoted
        y = _extend(wide, x, size, 7, x.dtype)
        key = f"center{size}"
        if check(y, key)[0]:
            return y, status(key)
    return None, status("unresolved")
