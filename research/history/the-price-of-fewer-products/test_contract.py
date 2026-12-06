import itertools
import unittest

import numpy as np

from contract import contract, pack


def scalar_reference(x, y):
    """Use exact Python integer products and sums before casting to int64."""
    i, s, j, t = x.shape
    _, k, _, l = y.shape
    result = np.empty((i, j, k, l), dtype=np.int64)
    for a, b, c, d in np.ndindex(result.shape):
        result[a, b, c, d] = sum(
            int(x[a, h, b, v]) * int(y[h, c, v, d])
            for h, v in itertools.product(range(s), range(t))
        )
    return result


class ContractTests(unittest.TestCase):
    def test_integer_oracle_all_axes_and_layouts(self):
        rng = np.random.default_rng(7788)
        # Six different extents make transposition mistakes visible.
        x = rng.integers(-3, 4, size=(2, 5, 3, 6))
        y = rng.integers(-3, 4, size=(5, 4, 6, 7))
        expected = scalar_reference(x, y)
        layouts = [(x, y),
                   (x.swapaxes(1, 2).copy().swapaxes(1, 2),
                    y.swapaxes(1, 2).copy().swapaxes(1, 2))]
        for left, right in layouts:
            for optimize in (False, True):
                np.testing.assert_array_equal(
                    np.einsum("isjt,sktl->ijkl", left, right, optimize=optimize), expected)
            for word in ("", "S", "A", "B", "C", "AS", "BA"):
                with self.subTest(word=word):
                    actual = contract(left.astype(np.float64, order="K"),
                                      right.astype(np.float64, order="K"), word)
                    np.testing.assert_array_equal(actual, expected)

    def test_packed_copy_or_view(self):
        x = np.arange(2*3*4*5).reshape(2, 3, 4, 5)
        y = np.arange(3*6*5*7).reshape(3, 6, 5, 7)
        for same in (False, True):
            left, right = x, y
            if same:
                left, right = (z.swapaxes(1, 2).copy().swapaxes(1, 2) for z in (x, y))
            packed = pack(left, right)
            self.assertEqual(np.shares_memory(packed.left, left), same)
            self.assertEqual(np.shares_memory(packed.right, right), same)
            result = packed.run()
            self.assertTrue(result.flags.c_contiguous)
            np.testing.assert_array_equal(result, scalar_reference(x, y))

    def test_unequal_contracted_axes_and_empty_axis(self):
        x = np.zeros((2, 3, 2, 4))
        with self.assertRaises(ValueError):
            pack(x, np.zeros((4, 2, 3, 1)))  # Same product, different axis meanings.
        x = np.empty((2, 0, 3, 4))
        y = np.empty((0, 5, 4, 2))
        for word in ("", "A"):
            np.testing.assert_array_equal(contract(x, y, word), np.zeros((2, 3, 5, 2)))


if __name__ == "__main__":
    unittest.main()
