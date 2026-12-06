"""Regression checks for exact binary64 route selection in float6.py."""
import unittest
from fractions import Fraction

import numpy as np

from float6 import BestSchedule, ExactReference, classical_product, draw_inputs, pairings, run_routes


class ExactMetricTests(unittest.TestCase):
    def test_prerounded_reference_would_hide_error_and_merge_distinct_scores(self):
        tiny = 2.0**-100
        ref = ExactReference(np.array([[1.0, tiny]]), np.ones((2, 1)))
        exact = Fraction(1) + Fraction(tiny)
        self.assertEqual(ref.score(np.ones((1, 1))), Fraction(tiny) / exact)

        # The errors of 0 and 2 both round to 1, but 2 is strictly better.
        self.assertEqual(float(ref.score(np.zeros((1, 1)))), float(ref.score(np.full((1, 1), 2.0))))
        best = BestSchedule(ref)
        for start, values in ((0, [0.0, 2.0]), (2, [0.0, 2.0])):
            best.update(np.array(values).reshape(-1, 1, 1), start, np.zeros(2))
        self.assertEqual((best.value, best.count, best.first), ((2 - exact) / exact, 2, 1))

    def test_exact_zero_and_ties_across_batches(self):
        ref = ExactReference(np.ones((1, 1)), np.ones((1, 1)))
        best = BestSchedule(ref)
        for start, values in ((0, [0.0, 2.0, 2.0]), (3, [1.0, 1.0, 2.0]), (6, [0.0, 1.0])):
            best.update(np.array(values).reshape(-1, 1, 1), start, np.zeros(len(values)))
        self.assertEqual((best.value, best.count, best.first), (0, 3, 3))

    def test_routes_against_independent_exhaustive_fraction_scores(self):
        rng = np.random.default_rng(57)
        a, b = draw_inputs(rng, rng.random((6, 6)), rng.random((6, 6)), 35)
        ref = ExactReference(a, b)
        choices = pairings(3)
        rows, inner, cols = choices[rng.integers(len(choices), size=(3, 48))]
        shifts = rng.integers(-12, 13, size=(3, 48, 6))
        results = run_routes(a, b, rows, inner, cols, *shifts)
        cells = []
        for i in range(6):
            for j in range(6):
                terms = [Fraction(float(a[i, k])) * Fraction(float(b[k, j])) for k in range(6)]
                cells.append((sum(terms), sum(map(abs, terms))))
        def direct_score(matrix):
            return max(abs(Fraction(float(x)) - t) / g for x, (t, g) in zip(matrix.flat, cells))

        classical = classical_product(a, b)
        self.assertEqual(ref.score(classical), direct_score(classical))
        scores = list(map(direct_score, results))
        winner = scores.index(min(scores))
        results = np.concatenate((results, results[winner:winner + 1]))
        scores.append(scores[winner])
        best = BestSchedule(ref)
        for start in range(0, len(results), 7):
            batch = results[start:start + 7]
            best.update(batch, start, np.zeros(len(batch)))
            prefix = scores[:start + len(batch)]
            minimum = min(prefix)
            self.assertEqual((best.value, best.count, best.first),
                             (minimum, prefix.count(minimum), prefix.index(minimum)))


if __name__ == "__main__":
    unittest.main()
