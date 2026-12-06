"""Dense isjt,sktl -> ijkl contraction using a matrix multiplication backend."""
from dataclasses import dataclass

import numpy as np

from kernel import multiply


@dataclass(frozen=True)
class PackedContraction:
    left: np.ndarray
    right: np.ndarray
    output_shape: tuple[int, int, int, int]

    def run(self, word=""):
        """Return the four free indices in i,j,k,l order."""
        product = multiply(self.left, self.right, word) if word else self.left @ self.right
        return product.reshape(self.output_shape)


def pack(x, y):
    """Retain shared storage when the physical strides allow matrix views.

    When a contiguous copy is needed, the returned operand holds a snapshot.
    Repack after modifying such an input.
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("both inputs must have four axes")
    i, s, j, t = x.shape
    sy, k, ty, l = y.shape
    if (s, t) != (sy, ty):
        raise ValueError("the s and t extents must match separately")
    left = np.ascontiguousarray(x.transpose(0, 2, 1, 3)).reshape(i*j, s*t)
    right = np.ascontiguousarray(y.transpose(0, 2, 1, 3)).reshape(s*t, k*l)
    return PackedContraction(left, right, (i, j, k, l))


def contract(x, y, word=""):
    """Include packing and return a dense (I,J,K,L) result."""
    return pack(x, y).run(word)
