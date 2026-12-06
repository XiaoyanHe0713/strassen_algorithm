"""Run with python -m unittest -v test_algorithms from this directory."""

import unittest
from unittest.mock import patch

import numpy as np

import algorithms
from algorithms import multiply


class StrassenTests(unittest.TestCase):
    def test_depth_zero_matches_numpy_in_working_precision(self):
        rng = np.random.default_rng(77)
        for dtype in (np.float32, np.float64):
            a, b = (x.astype(dtype) for x in rng.normal(size=(2, 9, 9)))
            result = multiply(a.T, b[:, ::-1])
            self.assertEqual(result.dtype, dtype)
            np.testing.assert_array_equal(result, a.T @ b[:, ::-1])

    def test_exact_integer_references_and_input_preservation(self):
        rng = np.random.default_rng(12)
        for n, depth in ((1, 0), (3, 1), (7, 2), (9, 3)):
            x, y = rng.integers(-4, 5, size=(2, n, n))
            expected = [[sum(int(x[i, k]) * int(y[k, j]) for k in range(n))
                         for j in range(n)] for i in range(n)]
            for dtype in (np.float32, np.float64):
                a, b = x.astype(dtype), y.astype(dtype)
                for balance in (False, True):
                    with self.subTest(n=n, dtype=dtype, balance=balance):
                        actual = multiply(a, b, depth, balance)
                        self.assertEqual(actual.dtype, dtype)
                        np.testing.assert_array_equal(actual, expected)
                        np.testing.assert_array_equal(a, x)
                        np.testing.assert_array_equal(b, y)

    def test_fixed_depth_and_minimal_padding(self):
        a = np.eye(9, dtype=np.float32)
        with patch.object(algorithms, "_strassen", wraps=algorithms._strassen) as recurse:
            multiply(a, a, np.int64(2))
        leaves = [call.args[0].shape for call in recurse.call_args_list if call.args[2] == 0]
        self.assertEqual(recurse.call_args_list[0].args[0].shape, (12, 12))
        self.assertEqual(leaves, [(3, 3)] * 49)

    def test_c22_uses_upstream_code_order(self):
        a = np.array([[1, 0], [1, 2**24]], dtype=np.float32)
        b = np.array([[1, 1], [0, 0]], dtype=np.float32)
        # m1 = m2 = 2**24, m3 = 1, m6 = 0. Adding m3 to m1 first loses it.
        self.assertEqual(multiply(a, b, 1)[1, 1], 0)
        self.assertEqual((a @ b)[1, 1], 1)

    def test_scaled_diagonal_loses_a_unit_and_balancing_recovers_it(self):
        for dtype, power in ((np.float32, 13), (np.float64, 27)):
            with self.subTest(dtype=dtype):
                q = 2**power
                a = np.diag(np.array([1, q], dtype=dtype))
                # Both diagonal products are exact representable integer powers of two.
                expected = np.array([[1, 0], [0, q*q]], dtype=dtype)
                self.assertEqual(multiply(a, a, 1)[0, 0], 0)
                np.testing.assert_array_equal(multiply(a, a), expected)
                np.testing.assert_array_equal(multiply(a, a, 1, True), expected)

    def test_full_rank_exterior_witness(self):
        q = 2**27
        a = np.array([[1, 1], [0, q]], dtype=np.float64)
        b = np.array([[1, 0], [1, q]], dtype=np.float64)
        # Exact integer multiplication gives [[2, q], [q, q**2]].
        expected = np.array([[2, q], [q, q*q]], dtype=np.float64)
        self.assertEqual(multiply(a, b, 1)[0, 0], 0)
        np.testing.assert_array_equal(multiply(a, b), expected)
        np.testing.assert_array_equal(multiply(a, b, 1, True), expected)

    def test_inner_scaling_witness_persists_after_outside_balancing(self):
        z = 2.0**-55
        a = np.array([[1, z], [1, z]], dtype=np.float64)
        b = np.array([[z, z], [1, 1]], dtype=np.float64)
        # Every dot product is z + z. Both outside normalization factors are
        # uniform, so the internal addition of 1 and z still loses z.
        expected = np.full((2, 2), 2*z, dtype=np.float64)
        np.testing.assert_array_equal(multiply(a, b), expected)
        raw = multiply(a, b, 1)
        self.assertEqual(raw[0, 1], 0)
        balanced = multiply(a, b, 1, True)
        np.testing.assert_array_equal(balanced, raw)

    def test_raw_covariance_can_fail_when_a_leaf_underflows(self):
        a = np.array([[2.0**-600, 0], [0, 0]], dtype=np.float64)
        b = np.array([[0, 2.0**-480], [0, 0]], dtype=np.float64)
        # The exact C12 is 2**-1080, below half the smallest binary64 subnormal.
        raw = multiply(a, b, 1)
        self.assertEqual(raw[0, 1], 0)

        # For D = diag(1, 2**100), both input shifts are exact and the shifted
        # leaf can represent its product. Rescaling the rounded zero gives zero.
        shifts = np.array([0, 100])
        scaled = multiply(np.ldexp(a, shifts[:, None]), np.ldexp(b, shifts[None, :]), 1)
        self.assertEqual(scaled[0, 1], 2.0**-980)
        self.assertEqual(np.ldexp(raw[0, 1], 100), 0)

    def test_outside_dyadic_scaling_covariance(self):
        rng = np.random.default_rng(28)
        row_shifts = np.array([3, -7, 1, 0, 8, 6, -3])[:, None]
        col_shifts = np.array([-2, 3, 7, -1, -5, 0, 2])[None, :]
        for dtype in (np.float32, np.float64):
            a, b = (x.astype(dtype) for x in rng.normal(size=(2, 7, 7)))
            scaled = multiply(np.ldexp(a, row_shifts), np.ldexp(b, col_shifts), 2, True)
            plain = multiply(a, b, 2, True)
            np.testing.assert_array_equal(scaled, np.ldexp(plain, row_shifts + col_shifts))

    def test_structural_zeros_survive_recombination(self):
        # All nonzero row and column maxima are already in [0.5, 1).
        a = np.array([[0, 0], [0, 0.5]], dtype=np.float32)
        b = np.array([[0.5, 0.5], [-0.25, 2**-26]], dtype=np.float32)
        self.assertEqual(multiply(a, b, 1)[0, 0], -(2**-27))
        np.testing.assert_array_equal(multiply(a, b, 1, True)[0], [0, 0])

        a = np.array([[0.5, 0.25], [0.5, 2**-26]], dtype=np.float32)
        b = np.array([[0, 0], [0, 0.5]], dtype=np.float32)
        self.assertEqual(multiply(a, b, 1)[0, 0], -(2**-27))
        np.testing.assert_array_equal(multiply(a, b, 1, True)[:, 0], [0, 0])
        np.testing.assert_array_equal(multiply(np.zeros_like(a), b, 1, True), np.zeros_like(a))

    def test_extreme_factors_with_representable_product(self):
        a = np.array([[2.0**1023]])
        b = np.array([[2.0**-1022]])
        np.testing.assert_array_equal(multiply(a, b, balance=True), [[2.0]])

    def test_balancing_rejects_nonrepresentable_or_subnormal_shifts(self):
        info = np.finfo(np.float32)
        # Halving below twice the smallest normal can round up to the smallest
        # normal. A post-shift normality check alone would accept this loss.
        just_below = np.nextafter(np.float32(2) * info.tiny, np.float32(0))
        for a in (np.array([[1, just_below], [0, 1]], dtype=np.float32),
                  np.array([[info.max, info.tiny], [0, 1]], dtype=np.float32)):
            with self.assertRaises(FloatingPointError):
                multiply(a, np.eye(2, dtype=np.float32), balance=True)
        for x, y in ((info.tiny, 0.5), (info.max, 2)):
            with self.assertRaises(FloatingPointError):
                multiply(np.array([[x]], np.float32), np.array([[y]], np.float32), balance=True)

    def test_unbalanced_overflow(self):
        a = np.array([[np.finfo(np.float32).max]], dtype=np.float32)
        with self.assertRaises(FloatingPointError):
            multiply(a, np.array([[2]], dtype=np.float32))

    def test_invalid_inputs(self):
        a = np.eye(2)
        for x, y, error in ((a, a[:1], ValueError), (a[:, :1], a[:, :1], ValueError),
                            (a[0], a[0], ValueError), (a[:0, :0], a[:0, :0], ValueError),
                            (a, a.astype(np.float32), TypeError), (a.astype(int), a.astype(int), TypeError),
                            (a * np.nan, a, ValueError), (a, np.full_like(a, np.inf), ValueError)):
            with self.assertRaises(error):
                multiply(x, y)
        for depth, error in ((True, TypeError), (1.5, TypeError), (-1, ValueError), (1000, ValueError)):
            with self.assertRaises(error):
                multiply(a, a, depth)
        with self.assertRaises(TypeError):
            multiply(a, a, balance="False")


if __name__ == "__main__":
    unittest.main()
