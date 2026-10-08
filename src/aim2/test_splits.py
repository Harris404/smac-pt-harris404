"""Chronological, disjoint model-selection/calibration split contracts."""
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from aim2 import data as D


class SplitTests(unittest.TestCase):
    def setUp(self):
        first = date(2026, 8, 18)
        self.available = [(first + timedelta(days=i)).isoformat() for i in range(15)]

    def test_four_way_default_keeps_original_final_test_dates(self):
        with patch.object(D, "days_available", return_value=self.available):
            days = D.experiment_days()
        self.assertEqual([len(days[s]) for s in D.SPLIT], [8, 2, 2, 3])
        self.assertEqual(days["val"], ["2026-08-26", "2026-08-27"])
        self.assertEqual(days["cal"], ["2026-08-28", "2026-08-29"])
        self.assertEqual(days["test"], ["2026-08-30", "2026-08-31", "2026-09-01"])
        self.assertEqual([d for s in D.SPLIT for d in days[s]], self.available)

    def test_missing_calibration_day_fails_without_reusing_validation(self):
        available = [d for d in self.available if d != "2026-08-29"]
        with patch.object(D, "days_available", return_value=available):
            with self.assertRaisesRegex(FileNotFoundError, "cal.*2026-08-29"):
                D.experiment_days()

    def test_empty_or_missing_split_is_rejected(self):
        with patch.object(D, "days_available", return_value=self.available):
            days = D.experiment_days()
        for invalid in ({**days, "cal": []}, {s: ds for s, ds in days.items() if s != "cal"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                D.validate_split_days(invalid)

    def test_overlapping_out_of_order_and_duplicate_dates_are_rejected(self):
        with patch.object(D, "days_available", return_value=self.available):
            days = D.experiment_days()
        for cal in (days["val"], ["2026-08-31"], ["2026-08-29", "2026-08-28"],
                    ["2026-08-28", "2026-08-28"]):
            with self.subTest(cal=cal), self.assertRaises(ValueError):
                D.validate_split_days({**days, "cal": cal})

    def test_loading_empty_dates_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "empty split"):
            D.load_days([])

    def test_protocol_does_not_claim_exchangeability_or_fresh_holdout(self):
        protocol = D.evaluation_protocol()
        self.assertEqual(protocol["model_selection_split"], "val")
        self.assertEqual(protocol["calibration_split"], "cal")
        self.assertTrue(protocol["model_frozen_before_calibration"])
        self.assertFalse(protocol["refit_after_calibration"])
        self.assertFalse(protocol["coverage_guarantee_claimed"])
        self.assertTrue(any("not a fresh" in s for s in protocol["limitations"]))


if __name__ == "__main__":
    unittest.main()
