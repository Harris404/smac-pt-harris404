"""Calibration output contracts; no model training or live data access."""
import unittest

import numpy as np

from aim2 import metrics as M


class CalibrationTests(unittest.TestCase):
    def test_report_rejects_crossed_bounds_and_median(self):
        for qs in ([9, 0, -9], [-1, 4, 1], [1, 0, 2]):
            with self.assertRaisesRegex(ValueError, "quantile order"):
                M.summarise([0], *[[q] for q in qs])

    def test_report_rejects_invalid_shapes_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            M.summarise([0, 1], [-1], [0], [1])
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                M.summarise([bad], [-1], [0], [1])

    def test_original_negative_width_reproducer_is_ordered_and_disclosed(self):
        shifts = M.conformal_widths(np.zeros(100), np.full(100, -10), np.full(100, 10))
        self.assertEqual(shifts, (-10, -10))
        lo, med, hi, info = M.apply_conformal([-1], [0], [1], *shifts)
        np.testing.assert_equal([lo, med, hi], [[0], [0], [0]])
        self.assertEqual(info["pre_anchor_crossed_n"], 1)
        self.assertEqual(info["zero_width_n"], 1)
        self.assertEqual(M.summarise([0], lo, med, hi)["MPIL_s"], 0)

    def test_legitimate_negative_shifts_still_shrink(self):
        lo, med, hi, info = M.apply_conformal([-10], [0], [10], -2, -3)
        np.testing.assert_equal([lo, med, hi], [[-8], [0], [7]])
        self.assertEqual(info["lower_anchored_n"], 0)
        self.assertEqual(info["upper_anchored_n"], 0)

    def test_widening_and_shrinking_do_not_change_median_or_its_scores(self):
        y, lo, med, hi = map(np.array, ([3, -2], [-4, -5], [1, 0], [8, 6]))
        before = M.summarise(y, lo, med, hi)
        original = [a.copy() for a in (lo, med, hi)]
        for shifts in ((3, 5), (-3, -4), (-100, -100)):
            a, b, c, info = M.apply_conformal(lo, med, hi, *shifts)
            after = M.summarise(y, a, b, c)
            self.assertEqual(after["MAE_median_s"], before["MAE_median_s"])
            self.assertEqual(after["pinball_0.5"], before["pinball_0.5"])
            np.testing.assert_equal(b, med)
            self.assertTrue((a <= b).all() and (b <= c).all())
            # Anchoring never contracts the signed-CQR set further.
            self.assertTrue((a <= lo - shifts[0]).all())
            self.assertTrue((c >= hi + shifts[1]).all())
        for a, b in zip((lo, med, hi), original):
            np.testing.assert_equal(a, b)

    def test_quantile_rank_can_select_last_calibration_score(self):
        y = np.arange(10.)
        lo, hi = M.conformal_widths(y, np.zeros(10), np.full(10, 10))
        self.assertEqual((lo, hi), (0, -1))

    def test_invalid_calibration_inputs_fail_instead_of_silent_noop(self):
        for alpha in (0, 1, np.nan):
            with self.assertRaises(ValueError):
                M.conformal_widths(np.zeros(20), np.zeros(20), np.ones(20), alpha)
        for n in (0, 2):
            with self.assertRaisesRegex(ValueError, "Too few"):
                M.conformal_widths(np.zeros(n), np.zeros(n), np.ones(n))
        with self.assertRaisesRegex(ValueError, "ordered"):
            M.conformal_widths(np.zeros(20), np.ones(20), -np.ones(20))
        with self.assertRaisesRegex(ValueError, "finite"):
            M.apply_conformal([-1], [0], [1], np.nan, 0)

    def test_empty_report_and_point_interval_are_valid(self):
        self.assertEqual(M.summarise([], [], [], []), {"n": 0})
        self.assertEqual(M.summarise([2], [0], [0], [0])["MPIL_s"], 0)


if __name__ == "__main__":
    unittest.main()
