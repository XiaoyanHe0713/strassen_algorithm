"""Unsigned and max-plus evaluations of signed-unit block multiplication.

For a rigorous peak exponent use peak(..., bins="upper"). The default "log"
is a floating log2 diagnostic. The unsigned computation uses ordinary floats.
"""
from itertools import product
from fractions import Fraction
import numpy as np

from kernel import _PLANS, _blocks, _word_codes, padded_shape, multiply
from schemes import SCHEMES


def exponents(x, bins):
    x = np.abs(x)
    if not np.isfinite(x).all():
        raise ValueError("finite operands required")
    if bins == "log":
        with np.errstate(divide="ignore"):
            return np.log2(x.astype(np.float64))
    if bins not in ("upper", "lower"):
        raise ValueError("bins must be log, upper or lower")
    mantissa, exponent = np.frexp(x)
    adjustment = (mantissa == 0.5) if bins == "upper" else 1
    return np.where(x == 0, -np.inf, exponent - adjustment)


def _leaf(a, b, tropical):
    if not tropical:
        return a @ b
    c = np.full((a.shape[0], b.shape[1]), -np.inf)
    for k in range(a.shape[1]):
        np.maximum(c, a[:, k, None] + b[None, k, :], out=c)
    return c


def _combine(blocks, terms, op):
    result = blocks[terms[0][0]]
    for idx, _ in terms[1:]:
        result = op(result, blocks[idx])
    return result


def _lift(a, b, codes, tropical):
    if not codes:
        return _leaf(a, b, tropical)
    op = np.maximum if tropical else np.add
    p, q, r = SCHEMES[codes[0]].dims
    left, right = _blocks(a, p, q), _blocks(b, q, r)
    result = np.full((a.shape[0], b.shape[1]), -np.inf if tropical else 0.)
    outputs = _blocks(result, p, r)
    for u, v, w in _PLANS[codes[0]]:
        value = _lift(_combine(left, u, op), _combine(right, v, op), codes[1:], tropical)
        for idx, _ in w:
            op(outputs[idx], value, out=outputs[idx])
    return result


def _evaluate(a, b, word, tropical):
    codes = _word_codes(word)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible 2-D operands")
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if min(m, k, n) == 0:
        return _leaf(a, b, tropical)
    mp, kp, npad = padded_shape((m, k, n), codes)
    fill = -np.inf if tropical else 0.
    ap = np.pad(a, ((0, mp-m), (0, kp-k)), constant_values=fill)
    bp = np.pad(b, ((0, kp-k), (0, npad-n)), constant_values=fill)
    return _lift(ap, bp, codes, tropical)[:m, :n]


def peak(a, b, word="S", bins="log"):
    return _evaluate(exponents(a, bins), exponents(b, bins), word, True)


def unsigned(a, b, word="S"):
    return _evaluate(np.abs(a).astype(np.float64), np.abs(b).astype(np.float64), word, False)


def constants(shape, word):
    """Per-entry path count bound N and rounding depth bound H, with padding."""
    m, k, n = shape
    mp, kp, npad = padded_shape(shape, word)
    dims = [SCHEMES[c].dims for c in word]
    dm, dk, dn = (int(np.prod(axis, dtype=int)) for axis in zip(*dims)) if dims else (1, 1, 1)
    count = np.full((mp//dm, npad//dn), kp//dk, dtype=object)
    depth = np.full(count.shape, kp//dk, dtype=object)
    for c in reversed(word):
        s = SCHEMES[c]
        a, b = (np.count_nonzero(v, axis=0) for v in (s.U, s.V))
        mask = s.W != 0
        e = (mask @ (a*b)).reshape(s.dims[0], s.dims[2])
        j = (mask.sum(axis=1)-1 + np.max(np.where(mask, a+b-2, -1),axis=1)).reshape(e.shape)
        depth = np.tile(depth, e.shape) + np.kron(j, np.ones(depth.shape,dtype=object))
        count = np.kron(e, count)
    return count[:m,:n], depth[:m,:n]


def error_bounds(a, b, word="S", precision=None):
    """Exact rational absolute bounds using upper exponent bins.

    Assumes the theorem's rounding schedule and range conditions. Precision
    is the significand width (24 for binary32, 53 for binary64).
    """
    a, b = np.asarray(a), np.asarray(b)
    if any(x.dtype not in (np.float32,np.float64) for x in (a,b)):
        raise TypeError("expected binary32 or binary64 inputs as in multiply")
    actual = np.finfo(np.result_type(a.dtype,b.dtype)).nmant + 1
    if precision is None:
        precision = int(actual)
    if not isinstance(precision, int) or not 2 <= precision <= actual:
        raise ValueError("precision must be between two and the execution significand width")
    upper = peak(a,b,word,bins="upper")
    count, height = constants((a.shape[0],a.shape[1],b.shape[1]),word)
    out = np.empty(upper.shape,dtype=object)
    for ij in np.ndindex(upper.shape):
        h = int(height[ij])
        if h >= 2**precision:
            raise ValueError("rounding height times unit roundoff must be below one")
        out[ij] = (Fraction(h*int(count[ij]),2**precision-h)*Fraction(2)**int(upper[ij])
                   if np.isfinite(upper[ij]) else Fraction(0))
    return out


VARIANTS = tuple(product(range(2), repeat=3))


def variant(a, b, bits=(0,0,0), evaluate=multiply):
    """One Strassen level after independent padded block-index interchanges."""
    if len(bits) != 3 or any(bit not in (0,1) for bit in bits):
        raise ValueError("expected three bits")
    m,k = a.shape
    n = b.shape[1]
    a = np.pad(a, ((0,m%2),(0,k%2)))
    b = np.pad(b, ((0,k%2),(0,n%2)))
    def swap(x, bit, axis):
        return np.roll(x, x.shape[axis]//2, axis=axis) if bit else x
    i,h,j = bits
    a = swap(swap(a,i,0),h,1)
    b = swap(swap(b,h,0),j,1)
    return swap(swap(evaluate(a,b,"S"),i,0),j,1)[:m,:n]


def diagnostics(a, b, bits):
    """Observed-input peak gap and unsigned ratio; structural fill separately."""
    base = peak(a,b,"")
    vol = unsigned(a,b,"")
    p = variant(a,b,bits,peak)
    v = variant(a,b,bits,unsigned)
    pos = np.isfinite(base)
    return (float(np.max((p[pos]-base[pos]), initial=0.)),
            float(np.max(v[pos]/vol[pos], initial=1.)),
            int(np.count_nonzero(~pos & np.isfinite(p))))
