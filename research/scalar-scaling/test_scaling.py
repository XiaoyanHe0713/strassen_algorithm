import unittest

import numpy as np

from scaling import scale_pair


class ScalingTests(unittest.TestCase):
    def test_outside_known_and_restore(self):
        for dtype in (np.float32, np.float64):
            x = np.array([[1.25, -1.5], [1.75, 1.125]], dtype)
            y = np.array([[1.25, 1.625], [-1.75, 1.125]], dtype)
            row, col = np.array([-8, 9]), np.array([11, -12])
            a, b = np.ldexp(x, row[:, None]), np.ldexp(y, col[None, :])
            for s in [scale_pair(a, b, "O"),
                      scale_pair(a, b, mode="known", row_exponents=row, col_exponents=col)]:
                np.testing.assert_array_equal(s.a, x)
                np.testing.assert_array_equal(s.b, y)
                np.testing.assert_array_equal(s.restore(x @ y), a @ b)
                self.assertEqual(s.a.dtype, dtype)

    def test_inside_ties_and_zeros(self):
        a = np.array([[1, 1, 1, 1, 0]], float)
        b = np.array([[2, 8, 0.5, 0.125, 8]], float).T
        s = scale_pair(a, b, "I")
        np.testing.assert_array_equal(s.a, [[1, 4, 1, 0.25, 0]])
        np.testing.assert_array_equal(s.b.T, [[2, 2, 0.5, 0.5, 8]])
        for mode in ["dyadic", "ballard"]:
            x = np.diag([3., 0., 0.])
            y = np.diag([11., 0., 2.])
            s = scale_pair(x, y, "IOIO", mode)
            np.testing.assert_allclose(s.restore(s.a @ s.b), x @ y, atol=0, rtol=8e-16)

    def test_example_15_ordered_factors(self):
        z = 2.**-8
        a = np.array([[1, 1/z], [1, 1]])
        b = np.array([[z, 1], [z, 1]])
        for mode in ["ballard", "dyadic"]:
            oi = scale_pair(a, b, "OI", mode)
            np.testing.assert_array_equal(oi.a, [[z, 1], [1, 1]])
            np.testing.assert_array_equal(oi.b, np.ones((2, 2)))
            io = scale_pair(a, b, "IO", mode)
            np.testing.assert_array_equal(io.a, [[np.sqrt(z), 1], [1, np.sqrt(z)]])
            np.testing.assert_array_equal(io.b, [[np.sqrt(z), np.sqrt(z)], [1, 1]])
            for s in [io, oi]:
                np.testing.assert_array_equal(s.restore(s.a @ s.b), a @ b)

    def test_continuous_factors_and_working_precision(self):
        for dtype in (np.float32, np.float64):
            a = np.array([[3, -1], [7, 5]], dtype)
            b = np.array([[11, -13], [2, -3]], dtype)
            out = scale_pair(a, b, "O", "ballard")
            np.testing.assert_array_equal(out.row_factors, [3, 7])
            np.testing.assert_array_equal(out.col_factors, [11, 13])
            inside = scale_pair(a, b, "I", "ballard")
            d = np.sqrt(np.array([13, 3], dtype) / np.array([7, 5], dtype))
            np.testing.assert_array_equal(inside.a, a * d)
            np.testing.assert_array_equal(inside.b, b / d[:, None])
            s = scale_pair(a, b, "OI"*4, "ballard")
            self.assertTrue(all(v.dtype == dtype for v in [s.a, s.b, s.row_factors,
                                                           s.col_factors, s.restore(s.a @ s.b)]))
            np.testing.assert_allclose(s.restore(s.a @ s.b), a @ b, rtol=8*np.finfo(dtype).eps)

    def test_out_of_range(self):
        with self.assertRaises(FloatingPointError):
            scale_pair(np.array([[np.nextafter(0., 1.)]]), np.ones((1, 1)))
        a = np.array([[np.finfo(np.float64).tiny, 4.]])
        with self.assertRaises(FloatingPointError):
            scale_pair(a, np.ones((2, 1)), "O")
        with self.assertRaises(FloatingPointError):
            scale_pair(np.array([[np.finfo(np.float64).max]]), np.array([[0.5]]), "I", "ballard")
        with self.assertRaises(ValueError):
            scale_pair(np.eye(2), np.eye(2), mode="known", row_exponents=[1.5, 2],
                       col_exponents=[1, 2])


if __name__ == "__main__":
    unittest.main()
