"""Integer bilinear schemes in row-major block order.

Column t of U and V describes the two operands of product t. Its contribution
to output block (i,k) has coefficient W[i*r+k,t]. See data/SOURCES.md.
Run this file directly to verify every coefficient of each structure tensor.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class Scheme:
    dims: tuple[int, int, int]
    U: np.ndarray
    V: np.ndarray
    W: np.ndarray

    @property
    def rank(self):
        """Number of products in this decomposition."""
        return self.U.shape[1]


def _load(name, dims):
    table = np.loadtxt(Path(__file__).with_name("data") / name, dtype=np.int64)
    p, q, r = dims
    u, v, w = np.split(table, [p*q, p*q + q*r])
    return Scheme(dims, u, v, w)


def _classical():
    dims = (2, 2, 2)
    u, v, w = np.zeros((3, 4, 8), dtype=np.int64)
    for t, (i, j, k) in enumerate(product(range(2), repeat=3)):
        u[2*i+j, t] = v[2*j+k, t] = w[2*i+k, t] = 1
    return Scheme(dims, u, v, w)


def _transpose_rows(matrix, rows, columns):
    rank = matrix.shape[1]
    return matrix.reshape(rows, columns, rank).transpose(1, 0, 2).reshape(-1, rank)


def rotate(scheme):
    """Rotate tr(XYZ) to tr(YZX), taking (p,q,r) to (q,r,p).

    U and V pair with X[i,j] and Y[j,k]. W pairs with Z[k,i] in the
    trace and with output block (i,k) in the bilinear form. Consequently,
    U' = V, V' = W with transposed block indices, and W' = U with
    transposed block indices. The product columns keep their order.
    """
    p, q, r = scheme.dims
    return Scheme(
        (q, r, p),
        scheme.V,
        _transpose_rows(scheme.W, p, r),
        _transpose_rows(scheme.U, p, q),
    )


def certify(scheme):
    """Return the number of tensor coefficients checked, or raise ValueError.

    This finite check uses Python integers, including on the expected zeros.
    It also checks the signed-unit and nonempty linear forms used by the kernel.
    """
    p, q, r = scheme.dims
    matrices = (scheme.U, scheme.V, scheme.W)
    sizes = (p*q, q*r, p*r)
    if min(p, q, r) < 1 or any(f.ndim != 2 for f in matrices):
        raise ValueError("invalid dimensions")
    rank = scheme.rank
    for f, size in zip(matrices, sizes):
        if f.shape != (size, rank) or not np.issubdtype(f.dtype, np.integer):
            raise ValueError("invalid coefficient matrix")
        if not np.isin(f, (-1, 0, 1)).all():
            raise ValueError("kernel requires signed-unit coefficients")
    if rank < 1 or any(np.any(~f.any(axis=0)) for f in matrices):
        raise ValueError("empty product column")
    if np.any(~scheme.W.any(axis=1)):
        raise ValueError("empty output row")
    u, v, w = (f.tolist() for f in matrices)
    for x, y, z in product(*(range(size) for size in sizes)):
        i, j = divmod(x, q)
        h, k = divmod(y, r)
        a, b = divmod(z, r)
        expected = int(i == a and j == h and k == b)
        actual = sum(s*t*l for s, t, l in zip(u[x], v[y], w[z]))
        if actual != expected:
            raise ValueError(f"coefficient ({x}, {y}, {z}) is {actual}, expected {expected}")
    return (p*q) * (q*r) * (p*r)


_madan = _load("madan232-11-48", (2, 3, 2))
_madan_rotated = rotate(_madan)
SCHEMES = {
    "S": _load("strassen", (2, 2, 2)),
    "A": rotate(_madan_rotated),
    "B": _madan,
    "C": _madan_rotated,
    "L": _load("smirnov333-23-139", (3, 3, 3)),
    "K": _classical(),
}
for _scheme in SCHEMES.values():
    for _matrix in (_scheme.U, _scheme.V, _scheme.W):
        _matrix.setflags(write=False)


if __name__ == "__main__":
    for code, scheme in SCHEMES.items():
        print(code, scheme.dims, "rank", scheme.rank, "coefficients checked", certify(scheme))
