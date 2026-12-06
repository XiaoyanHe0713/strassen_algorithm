import itertools
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import kernel
from kernel import multiply, padded_shape
from schemes import SCHEMES, certify, rotate


class CoefficientTests(unittest.TestCase):
    def test_all_tensor_entries(self):
        expected = {"S": 7, "A": 11, "B": 11, "C": 11, "L": 23, "K": 8}
        for code, rank in expected.items():
            with self.subTest(code=code):
                scheme = SCHEMES[code]
                self.assertEqual(scheme.rank, rank)
                self.assertEqual(certify(scheme), int(np.prod(scheme.dims))**2)

    def test_false_positive_coefficient_rejected(self):
        # All desired monomials still have coefficient one. The extra U entry
        # introduces only a spurious monomial in output (0,0).
        s = SCHEMES["K"]
        changed = s.U.copy()
        changed[1, 0] = 1
        with self.assertRaisesRegex(ValueError, "is 1, expected 0"):
            certify(replace(s, U=changed))

    def test_sign_error_rejected(self):
        s = SCHEMES["K"]
        changed = s.W.copy()
        changed[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "is -1, expected 1"):
            certify(replace(s, W=changed))

    def test_cyclic_trace_symmetry(self):
        for old, new in zip("ABC", "BCA"):
            s = SCHEMES[old]
            rotated = rotate(s)
            self.assertEqual(rotated.dims, SCHEMES[new].dims)
            for field in ("U", "V", "W"):
                np.testing.assert_array_equal(getattr(rotated, field), getattr(SCHEMES[new], field))
            p, q, r = s.dims
            for i, j, k in itertools.product(range(p), range(q), range(r)):
                np.testing.assert_array_equal(rotated.U[j*r+k], s.V[j*r+k])
                np.testing.assert_array_equal(rotated.V[k*p+i], s.W[i*r+k])
                np.testing.assert_array_equal(rotated.W[j*p+i], s.U[i*q+j])


class KernelTests(unittest.TestCase):
    def test_all_base_shapes_and_padded_compositions(self):
        rng = np.random.default_rng(1103)
        cases = [(s.dims, code) for code, s in SCHEMES.items()]
        cases += [((9, 7, 11), w) for w in ("AS", "BC", "CA", "LS", "KL", "ABC", "CBA")]
        for dtype in (np.float32, np.float64):
            for (m, k, n), word in cases:
                with self.subTest(dtype=dtype, word=word):
                    a = rng.integers(-3, 4, size=(m, k)).astype(dtype)
                    b = rng.integers(-3, 4, size=(k, n)).astype(dtype)
                    c = multiply(a, b, tuple(word))
                    self.assertEqual(c.dtype, dtype)
                    np.testing.assert_array_equal(c, a @ b)

    def test_padded_shapes(self):
        self.assertEqual(padded_shape((9, 7, 11), "AS"), (12, 8, 12))
        self.assertEqual(padded_shape((9, 7, 11), "ABC"), (12, 12, 12))
        self.assertEqual(padded_shape((11, 17, 19), ()), (11, 17, 19))
        for shape in ((2, 3), (2, -1, 8)):
            with self.assertRaises(ValueError):
                padded_shape(shape)

    def test_strided_float_views_and_promotion(self):
        rng = np.random.default_rng(344)
        a = rng.standard_normal((13, 14))[:, ::-2].astype(np.float32, copy=True)[:, ::-1]
        b = rng.standard_normal((8, 7)).T
        old_a, old_b = a.copy(), b.copy()
        c = multiply(a, b, "LA")
        self.assertEqual(c.dtype, np.float64)
        np.testing.assert_allclose(c, a.astype(np.float64) @ b, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(a, old_a)
        np.testing.assert_array_equal(b, old_b)

    def test_empty_axes_and_invalid_operands(self):
        for m, k, n in ((0, 3, 2), (3, 0, 5), (3, 2, 0)):
            a, b = np.zeros((m, k)), np.zeros((k, n))
            np.testing.assert_array_equal(multiply(a, b, "S"), a @ b)
        a = np.ones((2, 2))
        with self.assertRaises(ValueError):
            multiply(a, a[:, 0], "S")
        with self.assertRaises(ValueError):
            multiply(a, np.ones((3, 2)), "S")
        with self.assertRaises(TypeError):
            multiply(a.astype(np.int64), a, "S")
        with self.assertRaises(ValueError):
            multiply(a, a, "X")

    def test_first_signed_term_and_summation_order(self):
        z = np.array([[0.0]], np.float32)
        self.assertTrue(np.signbit(kernel._linear_form((z,), ((0, -1),)))[0, 0])
        blocks = tuple(np.array([[x]], np.float32) for x in (2**24, 1, 2**24))
        result = kernel._linear_form(blocks, ((0, 1), (1, 1), (2, -1)))
        self.assertEqual(result.item(), 0.0)

    def test_schedule_counts_match_actual_calls(self):
        # Count scalar additions using the actual array extent of every ufunc.
        a = np.ones((11, 7), np.float32)
        b = np.ones((7, 9), np.float32)
        word = "AB"
        m, k, n = padded_shape((11, 7, 9), word)
        nodes = 1
        expected = 0
        for code in word:
            s = SCHEMES[code]
            p, q, r = s.dims
            m, k, n = m // p, k // q, n // r
            expected += nodes * (
                (np.count_nonzero(s.U) - s.rank) * m*k
                + (np.count_nonzero(s.V) - s.rank) * k*n
                + (np.count_nonzero(s.W) - p*r) * m*n
            )
            nodes *= s.rank
        adds = []
        def count(function):
            def traced(x, y, out):
                adds.append(out.size)
                return function(x, y, out=out)
            return traced
        with patch.object(np, "add", count(np.add)), patch.object(np, "subtract", count(np.subtract)):
            with patch.object(np, "matmul", wraps=np.matmul) as matmul:
                multiply(a, b, word)
        self.assertEqual(sum(adds), expected)
        self.assertEqual(matmul.call_count, nodes)
        for call in matmul.call_args_list:
            left, right = call.args
            self.assertEqual((left.shape, right.shape), ((m, k), (k, n)))


if __name__ == "__main__":
    unittest.main()
