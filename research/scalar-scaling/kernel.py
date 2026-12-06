"""Reference mixed bilinear recursion, using NumPy matmul at every leaf.

A word is read from left to right, outer level first. At each node the kernel
visits product columns in source order. Each linear form visits its nonzero
rows in increasing row-major block index. Its first signed term is a view,
copy or negation. Later terms use one elementwise add or subtract each.
Each completed product is streamed into its outputs, with a signed copy for
the first term of each output and one add/subtract for each later term.
There is no sharing of intermediate sums across products.
"""

from operator import index

import numpy as np

from schemes import SCHEMES


def _support(f):
    return tuple(
        tuple((int(row), int(column[row])) for row in np.flatnonzero(column))
        for column in f.T
    )


_PLANS = {
    code: tuple(zip(_support(scheme.U), _support(scheme.V), _support(scheme.W)))
    for code, scheme in SCHEMES.items()
}


def _word_codes(word):
    codes = tuple(word)
    for code in codes:
        if code not in SCHEMES:
            raise ValueError(f"unknown scheme {code!r}")
    return codes


def padded_shape(shape, word=()):
    """Minimal (m,k,n) divisible along each axis by its level-factor product."""
    shape = tuple(map(index, shape))
    if len(shape) != 3 or min(shape) < 0:
        raise ValueError("shape must contain three nonnegative extents")
    multiples = [1, 1, 1]
    for code in _word_codes(word):
        for axis, size in enumerate(SCHEMES[code].dims):
            multiples[axis] *= size
    return tuple((n + d - 1) // d * d for n, d in zip(shape, multiples))


def _pad(matrix, shape):
    if matrix.shape == shape:
        return matrix
    padded = np.zeros(shape, matrix.dtype)
    m, n = matrix.shape
    padded[:m, :n] = matrix
    return padded


def _blocks(matrix, rows, cols):
    h, w = matrix.shape[0] // rows, matrix.shape[1] // cols
    return tuple(
        matrix[i*h:(i+1)*h, j*w:(j+1)*w]
        for i in range(rows) for j in range(cols)
    )


def _linear_form(blocks, terms):
    first, sign = terms[0]
    if sign < 0:
        result = np.negative(blocks[first])
    elif len(terms) == 1:
        return blocks[first]
    else:
        result = blocks[first].copy()
    for row, sign in terms[1:]:
        if sign > 0:
            np.add(result, blocks[row], out=result)
        else:
            np.subtract(result, blocks[row], out=result)
    return result


def _recurse(a, b, codes, level):
    if level == len(codes):
        return np.matmul(a, b)
    code = codes[level]
    p, q, r = SCHEMES[code].dims
    left, right = _blocks(a, p, q), _blocks(b, q, r)
    result = np.empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    outputs = _blocks(result, p, r)
    initialized = [False] * len(outputs)
    for u, v, w in _PLANS[code]:
        product = _recurse(_linear_form(left, u), _linear_form(right, v), codes, level+1)
        for row, sign in w:
            target = outputs[row]
            if initialized[row]:
                if sign > 0:
                    np.add(target, product, out=target)
                else:
                    np.subtract(target, product, out=target)
            else:
                if sign > 0:
                    np.copyto(target, product)
                else:
                    np.negative(product, out=target)
                initialized[row] = True
        del product
    return result


def multiply(a, b, word=()):
    """Multiply 2-D float32/float64 operands, promoting mixed precision.

    Pad inputs once, on the lower and right edges, and return the true output
    rectangle of the recursively computed product. With an empty word, or an
    empty axis, call matmul directly. Inputs may be strided, including views.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected compatible 2-D matrix operands")
    if any(x.dtype.kind != "f" or x.itemsize not in (4, 8) for x in (a, b)):
        raise TypeError("expected float32 or float64 operands")
    dtype = np.result_type(a.dtype, b.dtype)
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
    codes = _word_codes(word)
    m, k = a.shape
    n = b.shape[1]
    if not codes or min(m, k, n) == 0:
        return np.matmul(a, b)
    mp, kp, npad = padded_shape((m, k, n), codes)
    result = _recurse(_pad(a, (mp, kp)), _pad(b, (kp, npad)), codes, 0)
    return result[:m, :n]
