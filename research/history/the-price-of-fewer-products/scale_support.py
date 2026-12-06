"""Symbolic sufficient certificates for exterior dyadic covariance on unpadded words."""
from functools import lru_cache

import numpy as np

from schemes import SCHEMES


@lru_cache(maxsize=64)
def _supports(word):
    # First two arrays project a leaf product's supports onto A rows and B
    # columns. The third retains the (row, column) output digit ordering.
    rows = np.ones((1, 1), dtype=bool)
    cols = np.ones((1, 1), dtype=bool)
    outputs = np.ones((1, 1, 1), dtype=bool)
    for code in word:
        s = SCHEMES[code]
        p, q, r = s.dims
        left = s.U.reshape(p, q, s.rank).any(axis=1)
        right = s.V.reshape(q, r, s.rank).any(axis=0)
        out = s.W.reshape(p, r, s.rank) != 0
        rows = np.kron(rows, left)
        cols = np.kron(cols, right)
        # Interleave the original and new block digits before flattening.
        expanded = outputs[:, None, :, None, :, None] & out[None, :, None, :, None, :]
        outputs = expanded.reshape(outputs.shape[0]*p, outputs.shape[1]*r, -1)
    return rows, cols, outputs


def _ranges(support, exponents):
    # One interval per (leaf product, within-block row or column).
    blocks = exponents.reshape(support.shape[0], -1)
    small, large = [], []
    for active in support.T:
        sub = blocks[active]
        small.append(sub.min(axis=0))
        large.append(sub.max(axis=0))
    return np.array(small), np.array(large)


def scale_intervals(word, row_shifts, col_shifts):
    """Min/max exterior exponent excess over each entry's unsimplified term paths.

    Exponents are integers suitable for exact binary exponent shifts. The model
    requires divisible dimensions, identical homogeneous leaf schedules, and
    finite normal nonzero intermediates in both runs for scaling conclusions.
    """
    word = tuple(word)
    row_shifts, col_shifts = np.asarray(row_shifts), np.asarray(col_shifts)
    for x in (row_shifts, col_shifts):
        if x.ndim != 1 or not len(x) or x.dtype.kind not in "iu":
            raise ValueError("Supply nonempty one-dimensional integer exponents")
        if any(abs(int(i)) > 65535 for i in x):
            raise ValueError("Exponents exceed the supported range")
    row_shifts, col_shifts = row_shifts.astype(np.int64), col_shifts.astype(np.int64)
    rows, cols, out = _supports(word)
    if len(row_shifts) % len(rows) or len(col_shifts) % len(cols):
        raise ValueError("Supports require divisible output axes")
    rlo, rhi = _ranges(rows, row_shifts)
    clo, chi = _ranges(cols, col_shifts)
    br, bc = rlo.shape[1], clo.shape[1]
    lower = np.empty((len(row_shifts), len(col_shifts)), dtype=np.int64)
    upper = np.empty_like(lower)
    for i, j in np.ndindex(out.shape[:2]):
        active = out[i, j]
        low = (rlo[active, :, None] + clo[active, None, :]).min(axis=0)
        high = (rhi[active, :, None] + chi[active, None, :]).max(axis=0)
        ri, cj = slice(i*br, (i+1)*br), slice(j*bc, (j+1)*bc)
        expected = row_shifts[ri, None] + col_shifts[None, cj]
        lower[ri, cj], upper[ri, cj] = low-expected, high-expected
    return lower, upper


def certified_mask(word, row_shifts, col_shifts):
    """Return a sufficient mask. Uncertified entries may still agree exactly."""
    low, high = scale_intervals(word, row_shifts, col_shifts)
    return (low == 0) & (high == 0)


def path_envelope(word):
    """Block-grid values G (expanded term count per leaf k) and J (add depth cap)."""
    terms, levels = np.ones((1, 1), dtype=object), np.zeros((1, 1), dtype=int)
    for code in word:
        s = SCHEMES[code]
        p, _, r = s.dims
        a, b = np.count_nonzero(s.U, axis=0), np.count_nonzero(s.V, axis=0)
        out = s.W != 0
        g = (out @ (a*b)).reshape(p, r)
        j = np.array([max((a+b-2)[active]) + active.sum()-1 for active in out]).reshape(p, r)
        terms = np.kron(terms, g)
        levels = (levels[:, None, :, None]+j[None, :, None, :]).reshape(terms.shape)
    return terms, levels
