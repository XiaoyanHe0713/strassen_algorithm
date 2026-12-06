"""GPU evaluation of an eight-factor FP32 chain at a relative Frobenius target.

The fast methods accept a stack with shape (8, n, n). Inputs and outputs stay on
the same device. The caller chooses the hardware's FP32 arithmetic mode.
"""

from functools import lru_cache
import math

import torch


def balanced(x):
    a, b, c, d, e, f, g, h = x.unbind()
    return ((a @ b) @ (c @ d)) @ ((e @ f) @ (g @ h))


def batched(x):
    while x.shape[0] > 1:
        x = torch.bmm(x[::2], x[1::2])
    return x[0]


def center(x):
    y = x[3] @ x[4]
    for i in (2, 1, 0):
        y = (x[i] @ y) @ x[7 - i]
    return y


def full64(x):
    """FP64 multiplication followed by a single rounding to the output type."""
    return balanced(x.double()).to(x.dtype)


# Central pair, then left/right alternation to preserve the original order.
_EXTENSIONS = ((2, True), (5, False), (1, True), (6, False), (0, True), (7, False))


def _extend(y, x, start, stop, dtype):
    y = y.to(dtype)
    for step in range(start, stop):
        index, prepend = _EXTENSIONS[step - 1]
        a = x[index].to(dtype)
        y = a @ y if prepend else y @ a
    return y


def mixed_center(x, promoted):
    """Compute the innermost 'promoted' of seven products in FP64, then switch to FP32."""
    if not 0 <= promoted <= 7:
        raise ValueError("The promoted prefix must contain zero to seven products.")
    if promoted == 0:
        return center(x)
    wide = x[3].double() @ x[4].double()
    wide = _extend(wide, x, 1, promoted, torch.float64)
    return _extend(wide, x, promoted, 7, x.dtype)


@lru_cache(maxsize=128)
def _lower_tail_factor(probes, failure_probability):
    """Gaussian worst-rank lower-tail factor for the Frobenius norm sketch."""
    target = -2 * math.log(failure_probability) / probes
    low, high = 0.0, target + 1.0
    for _ in range(55):
        mid = (low + high) / 2
        if mid + math.expm1(-mid) < target:
            low = mid
        else:
            high = mid
    return math.exp(-0.5 * high)


class ActionCheck:
    """One independent Gaussian sketch shared by a predeclared candidate family.

    For each fixed C, let E=P-C, and S=||E*Omega||_F/sqrt(k).
    In exact arithmetic, Pr[S < sqrt(t)*||E||_F] <=
    exp(k*(1-t+log(t))/2), 0<t<1. This follows by applying the Gaussian
    squared-norm moment generating function to the normalized squared singular
    values, whose sum is one. A union bound covers a fixed family even if its
    members are attempted adaptively. Constructing candidates from the sketch
    itself invalidates this guarantee. The observed matrix actions use FP64:
    the exact-arithmetic probability does not bound their rounding errors.
    """

    def __init__(self, x, rtol, probes, generator, alpha, max_candidates):
        if x.dtype != torch.float32 or x.ndim != 3 or x.shape[0] != 8:
            raise ValueError("Expected a stack of eight FP32 factors.")
        if x.shape[1] != x.shape[2] or x.shape[1] == 0:
            raise ValueError("The factors must be nonempty and square.")
        if probes < 1 or max_candidates < 1 or not 0 < alpha < 1:
            raise ValueError("Use positive probe/candidate counts and 0 < alpha < 1.")
        if not math.isfinite(rtol) or rtol <= 0:
            raise ValueError("The relative tolerance must be finite and positive.")
        self.omega = torch.randn((x.shape[2], probes), device=x.device,
                                 dtype=torch.float64, generator=generator)
        y = self.omega
        for factor in reversed(x.unbind()):
            y = factor.double() @ y
        self.reference = y
        self.remaining = max_candidates
        self.probe_scale = math.sqrt(probes)
        factor = _lower_tail_factor(probes, alpha / max_candidates)
        self.threshold = factor * rtol / (1.0 + rtol)

    @torch.inference_mode()
    def assess(self, candidate):
        """Return (accepted, ||C*Omega-P*Omega||_F / (sqrt(k)*||C||_F))."""
        if self.remaining <= 0:
            raise RuntimeError("The declared number of candidate checks has been exhausted.")
        if candidate.shape != (self.omega.shape[0], self.omega.shape[0]):
            raise ValueError("Candidate shape does not match the verified chain.")
        self.remaining -= 1
        wide = candidate.double()
        norm_error = torch.linalg.vector_norm(wide @ self.omega - self.reference)
        norm_candidate = torch.linalg.vector_norm(wide)
        ratio = norm_error / (self.probe_scale * norm_candidate)
        # The event S=0 for a nonzero error has probability zero under exact
        # Gaussian probes. Leave nonfinite ratios for nonzero matrices rejected.
        ratio = torch.where((norm_candidate == 0) & (norm_error == 0), 0.0, ratio)
        sampled = ratio.item()
        return sampled <= self.threshold, sampled


@torch.inference_mode()
def make_check(x, rtol, probes=16, *, generator=None, alpha=0.01, max_candidates=2):
    return ActionCheck(x, rtol, probes, generator, alpha, max_candidates)


@torch.inference_mode()
def adaptive_product(x, rtol, probes=16, *, generator=None, return_info=False,
                     alpha=0.01, try_center=True):
    """Try batched FP32, optionally reassociate moderate misses, then use FP64.

    With try_center=False this is the baseline that checks a single fast
    candidate and falls back directly. The center-out recovery guard (12 times
    the requested tolerance) is a performance heuristic fixed before testing.
    """
    check = make_check(x, rtol, probes, generator=generator, alpha=alpha,
                       max_candidates=2 if try_center else 1)
    result = batched(x)
    ok, fast_ratio = check.assess(result)
    center_ratio = None
    route = "batched"
    if not ok and try_center and fast_ratio <= 12 * rtol:
        result = center(x)
        ok, center_ratio = check.assess(result)
        route = "center"
    if not ok:
        result = full64(x)
        route = "full64"
    if return_info:
        return result, {"route": route, "fast_sampled": fast_ratio,
                        "center_sampled": center_ratio, "threshold": check.threshold}
    return result


@torch.inference_mode()
def progressive_product(x, rtol, probes=16, *, generator=None, return_info=False, alpha=0.01):
    """Test successively wider FP64 center-out cores using the same reference actions.

    Each accepted FP32 candidate is one of five fixed functions of the input.
    If all checks fail, finish the center-out core in FP64. Keeping the core
    between attempts ensures at most seven full FP64 products along any route.
    """
    check = make_check(x, rtol, probes, generator=generator, alpha=alpha, max_candidates=5)
    result = batched(x)
    accepted, ratio = check.assess(result)
    route = "batched"
    ratios = {"batched": ratio} if return_info else None
    if not accepted and ratio <= 12 * rtol:
        result = center(x)
        accepted, ratio = check.assess(result)
        route = "center"
        if return_info:
            ratios[route] = ratio
    if not accepted:
        core = x[3].double() @ x[4].double()
        size = 1
        for promoted in (1, 3, 5, 7):
            core = _extend(core, x, size, promoted, torch.float64)
            size = promoted
            result = _extend(core, x, size, 7, x.dtype)
            route = f"center{promoted}"
            if size == 7:
                break
            accepted, ratio = check.assess(result)
            if return_info:
                ratios[route] = ratio
            if accepted:
                break
    return (result, {"route": route, "samples": ratios}) if return_info else result
