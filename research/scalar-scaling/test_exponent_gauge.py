from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from certificate import variant
from exponent_gauge import multiply_exponent_gauged, select_exponent_gauge
from gauge_lp import exact_peak_ratio
from oracle import exact_reference


class ExponentGaugeTests(unittest.TestCase):
    def test_exhaustive_binary_patterns(self):
        # 16 possible exponent patterns for each operand, all 256 pairs.
        matrices = [np.exp2(np.array(entries).reshape(2, 2))
                    for entries in product((-3, 3), repeat=4)]
        for a, b in product(matrices, repeat=2):
            plan = select_exponent_gauge(a, b)
            self.assertEqual(exact_peak_ratio(a, b, plan), 1)
            np.testing.assert_array_equal(multiply_exponent_gauged(a, b), a @ b)

    def test_signed_binade_interiors_and_forward_error(self):
        rng = np.random.default_rng(680317)
        for dtype, width in ((np.float32, 16), (np.float64, 140)):
            near_two = np.nextafter(dtype(2), dtype(1))
            gamma6 = Fraction(6, (1 << (np.finfo(dtype).nmant + 1)) - 6)
            for sample in range(128):
                exps = rng.integers(-width, width + 1, (2, 2, 2))
                if sample % 2:
                    mant = rng.choice([dtype(1), near_two], size=(2, 2, 2))
                else:
                    mant = np.minimum(rng.uniform(1, 2, (2, 2, 2)).astype(dtype), near_two)
                a, b = np.ldexp((mant * rng.choice([-1, 1], mant.shape)).astype(dtype), exps)
                plan = select_exponent_gauge(a, b)
                proxies = np.ldexp(np.ones_like(mant), exps)
                proxy_plan = select_exponent_gauge(*proxies)
                self.assertEqual(plan.route, proxy_plan.route)
                self.assertEqual(plan.inner, proxy_plan.inner)
                np.testing.assert_array_equal(plan.row, proxy_plan.row)
                np.testing.assert_array_equal(plan.col, proxy_plan.col)
                self.assertEqual(exact_peak_ratio(*proxies, proxy_plan), 1)
                self.assertLess(exact_peak_ratio(a, b, plan), 4)
                z = multiply_exponent_gauged(a, b)
                np.testing.assert_array_equal(z, plan.restore(variant(plan.a, plan.b, plan.route)))
                exact, absolute_dot, exponent = exact_reference(a, b)
                for ij in np.ndindex((2, 2)):
                    error = abs(Fraction.from_float(float(z[ij])) * (1 << exponent) - int(exact[ij]))
                    self.assertLessEqual(error, 48 * gamma6 * int(absolute_dot[ij]))

    def test_domain_and_range(self):
        a = np.ones((2, 2), dtype=np.float32)
        with self.assertRaises(TypeError):
            select_exponent_gauge(a, a.astype(np.float64))
        with self.assertRaises(ValueError):
            select_exponent_gauge(a.ravel(), a)
        for bad_value, error in [(0, ValueError), (np.inf, FloatingPointError),
                                 (np.nan, FloatingPointError),
                                 (np.nextafter(np.float32(0), np.float32(1)), FloatingPointError)]:
            bad = a.copy()
            bad[0, 0] = bad_value
            with self.assertRaises(error):
                select_exponent_gauge(bad, a)
        x = np.ldexp(a, [[100, -100], [-100, 100]])
        y = np.ldexp(a, [[-100, -100], [100, 100]])
        with self.assertRaises(FloatingPointError):
            select_exponent_gauge(x, y)
        for entry in (np.finfo(np.float32).tiny, np.ldexp(np.float32(1), 100)):
            with self.assertRaises(FloatingPointError):
                multiply_exponent_gauged(a * entry, a * entry)


if __name__ == "__main__":
    unittest.main()
