"""Independent binary64 replay and exact dyadic checks on a projected operator."""
import argparse
import json
from pathlib import Path
from fractions import Fraction

import numpy as np

EXPR = "axb,xyip,yzjq,czd,bpqc->aijd"


def apply_environments(left, w0, w1, right, theta):
    # TeNPy starts from the left environment. Work from the other end here.
    state = np.einsum("bpqc,czd->bpqzd", theta, right, optimize=True)
    state = np.einsum("bpqzd,yzjq->bpyjd", state, w1, optimize=True)
    state = np.einsum("bpyjd,xyip->bxijd", state, w0, optimize=True)
    return np.einsum("bxijd,axb->aijd", state, left, optimize=True)


def relnorm(actual, reference):
    denominator = np.linalg.norm(reference.ravel())
    return float(np.linalg.norm((actual-reference).ravel()) / max(denominator, np.finfo(float).tiny))


def verify(trace):
    with np.load(trace, allow_pickle=False) as data:
        left, w0, w1, right, states, expected = (
            data[key] for key in ("L", "W0", "W1", "R", "theta", "reference"))
    if not all(a.dtype == np.float64 and np.isfinite(a).all()
               for a in (left, w0, w1, right, states, expected)):
        raise ValueError("These checks require finite real binary64 tensors.")
    if len(states) != len(expected) or not len(states):
        raise ValueError("Missing time-matched reference vectors.")
    worst = max(relnorm(apply_environments(left, w0, w1, right, t), ref)
                for t, ref in zip(states, expected))

    # Restrict the input and output to the same small subspace. All MPO channels
    # remain live. Build a dense matrix directly from its four fixed factors.
    nl, nr = min(3, left.shape[0]), min(3, right.shape[-1])
    ls = left[:nl, :, :nl]
    rs = right[:nr, :, :nr]
    state = states[0, :nl, :, :, :nr]
    exact = np.vectorize(lambda x: Fraction(float(x)), otypes=[object])
    ab_yip = np.tensordot(exact(ls), exact(w0), axes=([1], [0]))
    abip_zjq = np.tensordot(ab_yip, exact(w1), axes=([2], [0]))
    abipjq_cd = np.tensordot(abip_zjq, exact(rs), axes=([4], [1]))
    dense = abipjq_cd.transpose(0,2,4,7,1,3,5,6).reshape(state.size, state.size)
    matrix_result = dense @ exact(state).ravel()
    computed = exact(apply_environments(ls, w0, w1, rs, state)).ravel()
    def exact_ratio(a, b):
        return float(np.linalg.norm(np.asarray(a-b, dtype=float).ravel())
                     / max(np.linalg.norm(np.asarray(b, dtype=float).ravel()), np.finfo(float).tiny))
    small_error = exact_ratio(computed, matrix_result)
    hermitian = exact_ratio(dense, dense.T)
    for metric in (worst, small_error, hermitian):
        if not np.isfinite(metric) or metric > 1e-10:
            raise AssertionError((worst, small_error, hermitian))
    return {"trace": Path(trace).name, "vectors": len(states),
            "max_relative_l2_vs_tenpy": worst,
            "projected_operator_dimension": int(state.size),
            "projected_relative_l2_vs_dense": small_error,
            "projected_hermiticity_frobenius": hermitian,
            "projected_reference": "exact rational products and differences, floating norms"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps([verify(p) for p in args.traces], indent=2, default=int)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
