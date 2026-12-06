"""Outside and inside equilibration on finite, normal binary32/binary64 data.

Use mode='ballard' for the max and square-root factors of Algorithms 1--3
of Ballard et al. (arXiv:1507.00687). Mode 'dyadic' works with integer
exponents and exact binary shifts on the stated domain. Mode 'known'
removes supplied exterior exponents. Restoration is part of each method.
"""

from dataclasses import dataclass

import numpy as np


def _normal_or_zero(x):
    if (not np.all(np.isfinite(x)) or
            np.any((x != 0) & (np.abs(x) < np.finfo(x.dtype).tiny))):
        raise FloatingPointError("this experiment requires finite normal values or zeros")
    return x


def _exponents(values):
    """floor(log2(maximum)), using 0 for a zero maximum."""
    _, exponents = np.frexp(values)
    return np.where(values != 0, exponents - 1, 0).astype(np.int64)


def _known_exponents(values, length, dtype):
    v = np.asarray(values)
    if v.shape != (length,) or v.dtype.kind not in "iu":
        raise ValueError("known scaling requires one integer exponent per slice")
    # Largest possible exponent difference between two normal numbers.
    limit = np.finfo(dtype).maxexp - 1 - np.finfo(dtype).minexp
    if np.any(v < -limit) or np.any(v > limit):
        raise ValueError("known shift outside normal-to-normal range")
    return v.astype(np.int64)


@dataclass
class ScaledPair:
    a: np.ndarray
    b: np.ndarray
    row_factors: np.ndarray
    col_factors: np.ndarray
    mode: str

    def restore(self, product):
        """Restore the exterior scale in product precision."""
        product = np.asarray(product)
        if product.shape != (self.a.shape[0], self.b.shape[1]) or product.dtype != self.a.dtype:
            raise ValueError("product shape or precision differs from the scaled problem")
        _normal_or_zero(product)
        with np.errstate(over="raise", under="raise", divide="raise", invalid="raise"):
            if self.mode == "ballard":
                left = _normal_or_zero(self.row_factors[:, None] * product)
                return _normal_or_zero(left * self.col_factors[None, :])
            power = self.row_factors[:, None] + self.col_factors[None, :]
            return _normal_or_zero(np.ldexp(product, power))


def scale_pair(a, b, steps="", mode="dyadic", *, row_exponents=None, col_exponents=None):
    """Apply the O and I steps in string order, without modifying the inputs.

    A zero maximum uses an identity outside factor. If either member of an
    inner-column/row pair vanishes, its inside factor is one. No intermediate
    subnormals or overflow are supported. Ballard factors, operand updates,
    accumulation and restoration all use the input floating precision.
    """
    x, y = np.asarray(a), np.asarray(b)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[0] or not x.size or not y.size:
        raise ValueError("expected nonempty, compatible 2-D matrices")
    if x.dtype != y.dtype or x.dtype not in (np.float32, np.float64):
        raise TypeError("expected equal float32 or float64 operand types")
    if mode not in ("dyadic", "ballard", "known") or any(s not in "OI" for s in steps):
        raise ValueError("unknown scaling mode or step")
    if mode != "known" and (row_exponents is not None or col_exponents is not None):
        raise ValueError("explicit exponents require mode='known'")
    _normal_or_zero(x)
    _normal_or_zero(y)
    m, n = x.shape[0], y.shape[1]
    with np.errstate(over="raise", under="raise", divide="raise", invalid="raise"):
        if mode == "known":
            if steps:
                raise ValueError("known exterior exponents are applied in one step")
            row = _known_exponents(row_exponents, m, x.dtype)
            col = _known_exponents(col_exponents, n, x.dtype)
            x = _normal_or_zero(np.ldexp(x, -row[:, None]))
            y = _normal_or_zero(np.ldexp(y, -col[None, :]))
            return ScaledPair(x, y, row, col, mode)

        if mode == "ballard":
            row, col = np.ones(m, x.dtype), np.ones(n, x.dtype)
        else:
            row, col = np.zeros(m, np.int64), np.zeros(n, np.int64)

        for step in steps:
            if step == "O":
                r = np.max(np.abs(x), axis=1)
                s = np.max(np.abs(y), axis=0)
                if mode == "ballard":
                    r[r == 0] = s[s == 0] = 1
                    x = _normal_or_zero(x / r[:, None])
                    y = _normal_or_zero(y / s[None, :])
                    row = _normal_or_zero(row * r)
                    col = _normal_or_zero(col * s)
                else:
                    er, es = _exponents(r), _exponents(s)
                    x = _normal_or_zero(np.ldexp(x, -er[:, None]))
                    y = _normal_or_zero(np.ldexp(y, -es[None, :]))
                    row += er
                    col += es
            else:
                left = np.max(np.abs(x), axis=0)
                right = np.max(np.abs(y), axis=1)
                active = (left != 0) & (right != 0)
                if mode == "ballard":
                    ratio = np.divide(right, left, out=np.ones_like(left), where=active)
                    d = np.sqrt(_normal_or_zero(ratio))
                    x = _normal_or_zero(x * d[None, :])
                    y = _normal_or_zero(y / d[:, None])
                else:
                    difference = _exponents(right) - _exponents(left)
                    shift = np.where(active, np.rint(0.5 * difference), 0).astype(np.int64)
                    x = _normal_or_zero(np.ldexp(x, shift[None, :]))
                    y = _normal_or_zero(np.ldexp(y, -shift[:, None]))
    return ScaledPair(x, y, row, col, mode)
