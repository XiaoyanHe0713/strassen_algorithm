"""Fast-candidate portfolios for single, resident, eight-factor products."""
import torch

from chain_algorithm import make_check
from chain_cases import batched32, center32, half_batched, all64
from accurate import center64_shell32, split_chain


def checked_route(x, tol, variant):
    """Each attempt is fixed independently of the Gaussian probes."""
    if variant == "simple":
        methods = (("batched32", batched32),)
    elif variant == "simple_center":
        methods = (("center32", center32),)
    elif variant == "two_stage":
        methods = (("batched32", batched32), ("center32", center32))
    elif variant == "shell":
        methods = (("batched32", batched32), ("core64", center64_shell32))
    elif variant == "limbs":
        methods = (("batched32", batched32), ("split4", lambda a: split_chain(a, limbs=4)))
    elif variant == "tensor":
        methods = (("half_batched", half_batched), ("center32", center32),
                   ("core64", center64_shell32))
    else:
        raise ValueError(variant)
    check = make_check(x, tol, probes=16, alpha=.01, max_candidates=len(methods))
    attempts = []
    for name, method in methods:
        result = method(x)
        passed, sampled = check.assess(result)
        attempts.append((name, sampled))
        if passed:
            return result, {"chosen": name, "attempts": attempts}
    return all64(x), {"chosen": "all64", "attempts": attempts}
