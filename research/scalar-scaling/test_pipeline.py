import csv
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from certificate import VARIANTS, diagnostics, variant
from oracle import exact_reference
from pipeline import ROOT, blocked_lu, check_factors, control_shifts
from pipeline_baseline import exact_update, load_update, metrics
from pipeline_variants import choices
from scaling import scale_pair


class PipelineTests(unittest.TestCase):
    def test_partial_pivots_and_snapshots(self):
        rng = np.random.default_rng(9203)
        matrix = rng.uniform(-1, 1, (19, 19))
        result = blocked_lu(matrix, width=4)
        self.assertLess(check_factors(matrix, result)[0], 1e-14)
        self.assertEqual([u.stop for u in result.updates], [4, 8, 12, 16])
        order = np.arange(19)
        for u in result.updates:
            for j in range(u.start, u.stop):
                pivot = result.pivots[j]
                order[[j, pivot]] = order[[pivot, j]]
            np.testing.assert_array_equal(order, u.permutation)
            p = matrix[order]
            k = u.stop
            direct = p[k:, k:] - p[k:, :k] @ np.linalg.solve(p[:k, :k], p[:k, k:])
            np.testing.assert_allclose(u.trailing - u.left @ u.right, direct, rtol=1e-11, atol=2e-13)

    def test_original_column_grading_and_active_outputs(self):
        with threadpool_limits(limits=1, user_api="blas"):
            matrix = np.random.default_rng(123).normal(size=(23, 23))
            shifts = control_shifts(len(matrix))
            neutral = blocked_lu(matrix, width=4)
            graded = blocked_lu(np.ldexp(matrix, shifts[None, :]), width=4)
        self.assertEqual(graded.pivots, neutral.pivots)
        for g, n in zip(graded.updates, neutral.updates, strict=True):
            np.testing.assert_array_equal(g.left, n.left)
            np.testing.assert_array_equal(g.right, np.ldexp(n.right, shifts[n.stop:][None, :]))
            np.testing.assert_array_equal(g.trailing, np.ldexp(n.trailing, shifts[n.stop:][None, :]))
        a, b = np.array([[2., 0], [0, 0]]), np.array([[3.], [0.]])
        ref = exact_reference(a, b)
        m = metrics(np.array([[7.], [1.]]), ref)
        self.assertEqual((m["eta_positive_max"], m["structural_zeros"], m["leaked_zeros"]),
                         (1./6, 1, 1))
        updated, cmax = exact_update(np.array([[8.], [0.]]), ref)
        self.assertEqual(cmax, 7.)
        self.assertEqual(metrics(np.array([[1.], [0.]]), updated)["eta_positive_max"], 1./14)

    def test_frozen_selector_and_orig_scale(self):
        with (ROOT / "results" / "pipeline_panels.csv").open(encoding="utf-8") as stream:
            panel = next(r for r in csv.DictReader(stream) if r["panel_id"] == "west0067-036")
        a, b, _ = load_update(panel, ROOT / "pipeline-data" / "frozen")
        scaled = scale_pair(a, b, "OI"*4, "dyadic")
        scores = {bits: diagnostics(scaled.a, scaled.b, bits) for bits in VARIANTS}
        peak_choice, unsigned_choice = choices(scores)
        self.assertEqual((peak_choice, unsigned_choice), ((0, 0, 1), (0, 0, 1)))
        self.assertEqual(scores[peak_choice][2], 29)
        self.assertLess(scores[(0, 1, 0)][0], 0.4)
        allowed = {(0, 1, 0), (1, 0, 1)}
        self.assertTrue(all(bits in allowed for bits in choices(scores, magnitude_first=True)))
        answer = scaled.restore(variant(scaled.a, scaled.b, peak_choice))
        original_eta = metrics(answer, exact_reference(a, b))["eta_positive_max"]
        core = variant(scaled.a, scaled.b, peak_choice)
        scaled_eta = metrics(core, exact_reference(scaled.a, scaled.b))["eta_positive_max"]
        self.assertEqual(original_eta, scaled_eta)


if __name__ == "__main__":
    unittest.main()
