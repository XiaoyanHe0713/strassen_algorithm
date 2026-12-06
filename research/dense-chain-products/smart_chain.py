"""Single-pass suffix preselection and posterior checks for eight dense FP32 matrices."""
import math

import torch

from chain_algorithm import ActionCheck, _lower_tail_factor, batched, center, full64, mixed_center
from chain_cases import half_batched, half_corrected


def _curvature(factor_norms, action_norms, n):
    """Scalar-invariant maximum deviation above the endpoint chord in log-growth space."""
    if any(v <= 0 or not math.isfinite(v) for v in factor_norms + action_norms):
        return None
    accumulated = 0.0
    v = [0.0]
    for i, f in enumerate(reversed(factor_norms)):
        accumulated += math.log(f) - 0.5 * math.log(n)
        v.append(math.log(action_norms[i+1]) - math.log(action_norms[0]) - accumulated)
    log_h = max(y - i * v[-1] / len(factor_norms) for i, y in enumerate(v))
    # Only min(h, 40) matters for the selection logic, but retain a useful finite diagnostic.
    return math.exp(min(700.0, log_h))


class SuffixCheck(ActionCheck):
    """Uses exactly the same Gaussian matrix for all eight suffix actions and all checks."""

    def __init__(self, x, rtol, probes, alpha, generator):
        if x.dtype != torch.float32 or x.ndim != 3 or len(x) != 8:
            raise ValueError("expected eight FP32 matrices")
        if x.shape[1] != x.shape[2] or x.shape[1] == 0:
            raise ValueError("expected positive-order square matrices")
        if not math.isfinite(rtol) or rtol <= 0 or probes < 1 or not 0 < alpha < 1:
            raise ValueError("rtol, probes and alpha must specify a valid check")
        wide = x.double()
        self.omega = torch.randn((x.shape[1], probes), dtype=torch.float64,
                                 device=x.device, generator=generator)
        actions = [self.omega]
        for factor in reversed(wide.unbind()):
            actions.append(factor @ actions[-1])
        self.reference = actions[-1]
        norms = torch.cat((torch.linalg.vector_norm(wide, dim=(1, 2)),
                           torch.linalg.vector_norm(torch.stack(actions), dim=(1, 2)))).tolist()
        self.h = _curvature(norms[:8], norms[8:], x.shape[1])
        finite = all(math.isfinite(v) for v in norms)
        zero_factor = any(v == 0 for v in norms[:8])
        self.checkable = finite and (zero_factor or min(norms[8:]) > 0)
        # Five possible matrices for each fixed requested tolerance, including the fallback.
        # All five are functions solely of x. Only the choice of which to test depends on Omega.
        self.remaining = 5
        self.probe_scale = math.sqrt(probes)
        self.threshold = _lower_tail_factor(probes, alpha / 5) * rtol / (1.0 + rtol)

    def assess(self, candidate):
        if not self.checkable:
            return False, float("nan")
        return super().assess(candidate)


def _methods(h, rtol):
    # Thresholds fixed using the CPU development families only. No labels enter this function.
    if h is None:
        return ("batched32", "all64")
    if rtol >= 1e-3:
        if h <= 1.75:
            return ("half_batched", "batched32", "all64")
        if h < 40:
            return ("batched32", "center32", "mix1", "all64")
        return ("center32", "mix1", "all64")
    if h <= 1.75:
        return ("half_corrected", "batched32", "all64")
    if h < 40:
        return ("batched32", "mix5", "all64")
    return ("mix3", "mix5", "all64")


_IMPLEMENTATIONS = {"batched32": batched, "center32": center, "all64": full64,
                    "half_batched": half_batched, "half_corrected": half_corrected,
                    "mix1": lambda x: mixed_center(x, 1),
                    "mix3": lambda x: mixed_center(x, 3),
                    "mix5": lambda x: mixed_center(x, 5)}


@torch.inference_mode()
def smart_product(x, rtol, probes=16, *, alpha=.01, generator=None, return_info=True):
    """Return a checked FP32 product, or None with status 'unresolved' if all checks fail.

    The exact-arithmetic false-acceptance bound is alpha for a fixed input and independent
    Gaussian probes. The FP64 reference action has its own roundoff error. Extreme or
    nonfinite inputs, a reference action near underflow, and tolerances below output
    rounding accuracy can be unresolved; no candidate is silently accepted in that state.
    """
    check = SuffixCheck(x, rtol, probes, alpha, generator)
    attempts = []
    for key in _methods(check.h, rtol):
        if key.startswith("half_") and not x.is_cuda:
            continue
        product = _IMPLEMENTATIONS[key](x)
        accepted, ratio = check.assess(product)
        attempts.append((key, ratio if math.isfinite(ratio) else None))
        if accepted:
            info = {"chosen": key, "status": "accepted", "h": check.h,
                    "threshold": check.threshold, "attempts": attempts}
            return (product, info) if return_info else product
    info = {"chosen": "unresolved", "status": "unresolved", "h": check.h,
            "threshold": check.threshold, "attempts": attempts}
    return (None, info) if return_info else None
