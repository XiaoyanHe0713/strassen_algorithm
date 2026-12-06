"""Adaptive scalar Strassen steering from binary exponents alone."""

import numpy as np

from certificate import variant
from gauge_lp import Gauge, _center
from scalar_core import checked_scalar_core
from scaling import _normal_or_zero


def select_exponent_gauge(a, b):
    """Select coordinates and dyadic shifts using integer binade exponents.

    Each input must be a dense, normal binary32 or binary64 2x2 matrix.
    Selection ignores sign and significand. The returned scaled operands retain
    both. A path's restored product magnitude is <4 times its output's largest
    classical term. The separate core also needs normal-range intermediates.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (2, 2) or b.shape != (2, 2):
        raise ValueError("expected two scalar 2x2 matrices")
    if a.dtype != b.dtype or a.dtype not in (np.float32, np.float64):
        raise TypeError("expected matching binary32 or binary64 operands")
    if (a == 0).any() or (b == 0).any():
        raise ValueError("every scalar input entry must be nonzero")
    _normal_or_zero(a)
    _normal_or_zero(b)

    left = np.frexp(a)[1].astype(np.int64) - 1
    right = np.frexp(b)[1].astype(np.int64) - 1
    x = left[:, 0] - left[:, 1]
    y = right[1, :] - right[0, :]
    if max(x) < min(y):
        inner, route = int(max(x)), (0, 0, 0)
    elif max(y) < min(x):
        inner, route = int(max(y)), (0, 0, 0)
    else:
        inner = int(max(min(x), min(y)))
        route = (int(x[1] < x[0]), 0, int(y[1] > y[0]))

    row = -np.maximum(left[:, 0], left[:, 1] + inner)
    col = -np.maximum(right[0, :], right[1, :] - inner)
    left_shift = row[:, None] + np.array([0, inner])
    right_shift = col[None, :] - np.array([[0], [inner]])
    row_center = _center(a, left_shift)
    col_center = _center(b, right_shift)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        scaled_a = _normal_or_zero(np.ldexp(a, left_shift + row_center))
        scaled_b = _normal_or_zero(np.ldexp(b, right_shift + col_center))
    return Gauge(scaled_a, scaled_b, route, row + row_center, col + col_center, inner)


def multiply_exponent_gauged(a, b):
    """Include coordinate selection, seven rounded scalar products and restoration."""
    plan = select_exponent_gauge(a, b)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        core = variant(plan.a, plan.b, plan.route, checked_scalar_core)
        return plan.restore(core)

