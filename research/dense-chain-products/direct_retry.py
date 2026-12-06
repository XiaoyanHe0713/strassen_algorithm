"""Strong simple baseline: try FP32 once, jump to a fixed FP64 core, then full FP64."""
from chain_algorithm import batched, center, full64, mixed_center
from safe_chain import _Reference
from two_sided import _TwoSidedReference


def direct_retry(x, rtol, width, first="batched", use_cap=False):
    if use_cap:
        ref = _Reference(x,rtol,16,.01,3,[5.01]*8,False,None)
    else:
        ref = _TwoSidedReference(x,rtol,16,.01,3,False,None)
    if ref.zero:
        return x[0].new_zeros(x[0].shape), {"chosen":"zero"}
    if ref.finite:
        for label,fn in ((first,batched if first=="batched" else center),
                         (f"core{width}",lambda a:mixed_center(a,width)),("all64",full64)):
            y = fn(x)
            if ref.assess(y)[0]:
                return y,{"chosen":label}
    return None,{"chosen":"unresolved"}
