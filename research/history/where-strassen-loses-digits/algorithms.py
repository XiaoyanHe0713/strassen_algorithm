"""Fixed-depth Strassen multiplication with NumPy matrix products at the leaves."""

import operator

import numpy as np


def _strassen(a, b, depth):
    if depth == 0:
        return a @ b

    h = a.shape[0] // 2
    a11, a12, a21, a22 = a[:h, :h], a[:h, h:], a[h:, :h], a[h:, h:]
    b11, b12, b21, b22 = b[:h, :h], b[:h, h:], b[h:, :h], b[h:, h:]

    m1 = _strassen(a11 + a22, b11 + b22, depth - 1)
    m2 = _strassen(a21 + a22, b11, depth - 1)
    m3 = _strassen(a11, b12 - b22, depth - 1)
    m4 = _strassen(a22, b21 - b11, depth - 1)
    m5 = _strassen(a11 + a12, b22, depth - 1)
    m6 = _strassen(a21 - a11, b11 + b12, depth - 1)
    m7 = _strassen(a12 - a22, b21 + b22, depth - 1)

    c = np.empty(a.shape, dtype=a.dtype)
    c[:h, :h] = ((m1 + m4) - m5) + m7
    c[:h, h:] = m3 + m5
    c[h:, :h] = m2 + m4
    # strassen.py adds m3 before subtracting m2. This affects rounding.
    c[h:, h:] = ((m1 + m3) - m2) + m6
    return c


def _scale_exact(values, exponents):
    """Shift binary exponents, accepting only zero or normal finite results."""
    info = np.finfo(values.dtype)
    # Inspect the exact target exponent before ldexp. A value just below the
    # smallest normal can round up to it and evade a check on the shifted value.
    target_exponents = np.frexp(values)[1] + exponents
    outside = (target_exponents <= info.minexp) | (target_exponents > info.maxexp)
    if np.any((values != 0) & outside):
        raise FloatingPointError("Power-of-two scaling exceeded the normal finite range")
    return np.ldexp(values, exponents)


def multiply(a, b, depth=0, balance=False):
    """Multiply equally sized, nonempty square arrays in their shared float32/64 dtype.

    ``depth`` counts Strassen levels. Depth zero calls NumPy matmul directly on
    the supplied arrays when balancing is off. Positive depths pad the bottom
    and right with zeros to the next multiple of 2**depth, then crop the result.
    Work and storage grow rapidly if the requested depth forces heavy padding.

    ``balance=True`` shifts each nonzero row of A and column of B so its largest
    magnitude lies in [0.5, 1). frexp(0) supplies exponent zero to a zero row or
    column. Its corresponding product entries are explicitly set to zero before
    rescaling. If the resulting exponents are r[i] and s[j], the final (i, j)
    entry is restored in one ldexp by r[i] + s[j]. Both input shifts and the
    final shift are exact when their nonzero results are finite normal numbers.
    A shift outside that range raises FloatingPointError, including a nonzero
    shifted to zero. The checks apply to the scaling operations. Matmul and
    Strassen additions still round in the chosen dtype and can underflow or
    suffer cancellation. Overflow or invalid arithmetic raises FloatingPointError.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[0] != a.shape[1] or b.shape != a.shape:
        raise ValueError("Expected two nonempty square matrices of the same shape")
    if a.dtype != b.dtype or a.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Both matrices must have the same native float32 or float64 dtype")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Matrix entries must be finite")
    if isinstance(depth, (bool, np.bool_)):
        raise TypeError("depth must be a nonnegative integer")
    depth = operator.index(depth)
    if depth < 0:
        raise ValueError("depth must be nonnegative")
    if not isinstance(balance, (bool, np.bool_)):
        raise TypeError("balance must be boolean")

    n = a.shape[0]
    max_elements = int(np.iinfo(np.intp).max) // a.itemsize
    if 2 * depth >= max_elements.bit_length():
        raise ValueError("Requested padded square exceeds the platform array size limit")
    multiple = 1 << depth
    padded_size = ((n + multiple - 1) // multiple) * multiple
    if padded_size * padded_size > max_elements:
        raise ValueError("Requested padded square exceeds the platform array size limit")

    if balance:
        row_max = np.max(np.abs(a), axis=1, keepdims=True)
        col_max = np.max(np.abs(b), axis=0, keepdims=True)
        row_exponents = np.frexp(row_max)[1]
        col_exponents = np.frexp(col_max)[1]
        a = _scale_exact(a, -row_exponents)
        b = _scale_exact(b, -col_exponents)
    if padded_size != n:
        padding = ((0, padded_size - n), (0, padded_size - n))
        a, b = np.pad(a, padding), np.pad(b, padding)

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        c = _strassen(a, b, depth)
    if not np.isfinite(c).all():
        raise FloatingPointError("Matrix multiplication produced a nonfinite result")
    if padded_size != n:
        c = c[:n, :n].copy()
    if balance:
        c[row_max[:, 0] == 0, :] = 0
        c[:, col_max[0, :] == 0] = 0
        c = _scale_exact(c, row_exponents + col_exponents)
    return c
