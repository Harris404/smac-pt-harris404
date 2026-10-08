"""Regression tests for bound Mondrian calibration and graph reconstruction."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, mondrian as C, stgcn as S


def data(day, values):
    values = np.asarray(values, np.float32)
    return {"days": [day], "y": values, "node": np.arange(len(values), dtype=np.int32) % 2}


class MondrianTests(unittest.TestCase):
    def test_each_group_uses_its_own_scores_and_fallback_is_disclosed(self):
        n = C.MIN_GROUP
        groups = np.concatenate([np.zeros(n, np.int8), np.ones(10, np.int8), np.full(n, 2, np.int8)])
        y = np.concatenate([np.full(n, -20.), np.zeros(10), np.full(n, 30.)])
        q10, q50, q90 = np.full(len(y), -10.), np.zeros(len(y)), np.full(len(y), 10.)
        shifts = C.mondrian_shifts(y, q10, q90, groups)
        self.assertEqual(shifts["sparse"]["source"], "sparse")
        self.assertEqual(shifts["medium"]["source"], "global")
        self.assertEqual(shifts["medium"]["fallback_reason"], "calibration_rows_below_min_group")
        self.assertEqual(shifts["medium"]["n_cal"], 10)
        self.assertNotEqual(shifts["sparse"]["q10_down"], shifts["dense"]["q10_down"])

    def test_output_preserves_float_shifts_order_and_diagnostics(self):
        shifts = {name: {"q10_down": .75, "q90_up": .75, "n_cal": C.MIN_GROUP,
                         "source": name, "fallback_reason": None}
                  for name in ("global", "sparse", "medium", "dense")}
        lo, med, hi, info = C.apply_mondrian(np.array([-1]), np.array([0]), np.array([1]),
                                             np.array([0]), shifts)
        np.testing.assert_equal([lo[0], med[0], hi[0]], [-1.75, 0, 1.75])
        self.assertEqual(info["n"], 1)
        self.assertEqual(info["by_group"]["sparse"]["n"], 1)
        self.assertEqual(info["fallback_n"], 0)

        for shift in shifts.values():
            shift["q10_down"] = shift["q90_up"] = -10
        lo, med, hi, info = C.apply_mondrian([-1], [0], [1], np.array([0]), shifts)
        np.testing.assert_equal([lo[0], med[0], hi[0]], [0, 0, 0])
        self.assertEqual(info["pre_anchor_crossed_n"], 1)
        self.assertEqual(info["zero_width_n"], 1)

    def test_unseen_group_uses_global_and_is_reported(self):
        shift = {"q10_down": 1., "q90_up": 2., "n_cal": 99,
                 "source": "global", "fallback_reason": None}
        shifts = {name: dict(shift, source=name) for name in ("global", "sparse", "medium", "dense")}
        lo, _, hi, info = C.apply_mondrian([-1], [0], [1], np.array([-1]), shifts)
        np.testing.assert_equal([lo[0], hi[0]], [-2, 3])
        self.assertEqual(info["unknown_group_n"], 1)
        self.assertEqual(info["fallback_n"], 1)
        self.assertEqual(info["by_group"]["unseen"]["fallback_reason"], "unseen_group")

    def test_reports_retain_counts_and_full_precision(self):
        n = C.MIN_GROUP
        shifts = C.mondrian_shifts(np.zeros(n), np.full(n, -10.123456789),
                                   np.full(n, 10.987654321), np.zeros(n, np.int8))
        report = C.three_reports("test", np.array([0.]), (np.array([-1.]), np.array([0.]), np.array([1.])),
                                  np.zeros(1, np.int8), np.zeros(1, np.int8), ["h"],
                                  np.zeros(1, np.int8), ["day"], shifts)
        self.assertEqual(report["shifts"]["sparse"]["q10_down"], -10.123456789)
        for key in ("cqr_global", "cqr_mondrian"):
            self.assertEqual(report[key]["calibration_output"]["pre_anchor_crossed_n"], 1)
            self.assertEqual(report[key]["calibration_output"]["zero_width_n"], 1)
            self.assertEqual(report[key]["overall"]["MPIL_s"], 0)

    def test_invalid_group_shapes_and_nonfinite_values_fail(self):
        for groups in (np.array([0]), np.zeros((10, 1), int), np.zeros(10, float)):
            with self.assertRaises(ValueError):
                C.mondrian_shifts(np.zeros(10), -np.ones(10), np.ones(10), groups)
        with self.assertRaises(ValueError):
            C.mondrian_shifts(np.full(10, np.nan), -np.ones(10), np.ones(10), np.zeros(10, int))


class DensityHorizonTests(unittest.TestCase):
    def test_combined_labels_keep_unseen_and_reject_bad_bands(self):
        s, h = np.array([0, 1, 2, -1]), np.array([0, 3, 1, 2])
        np.testing.assert_equal(C.combine_groups(s, h), [0, 7, 9, -1])
        with self.assertRaises(ValueError):
            C.combine_groups(s, np.array([0, 4, 1, 2]))
        with self.assertRaises(ValueError):
            C.combine_groups(s, h[:3])

    def test_twelve_cells_each_calibrated_with_own_scores(self):
        n = C.MIN_GROUP
        labs = np.repeat(np.arange(12), n)
        rng = np.random.default_rng(0)
        y = rng.normal(0, 1 + labs, size=len(labs))          # spread grows with the cell label
        q10, q50, q90 = np.full(len(y), -1.), np.zeros(len(y)), np.full(len(y), 1.)
        shifts = C.mondrian_shifts(y, q10, q90, labs, C.DH_GROUPS)
        names = [name for _, name in C.DH_GROUPS]
        self.assertEqual(len(names), 12)
        self.assertEqual(shifts["sparse·0-5m"]["source"], "sparse·0-5m")
        self.assertLess(shifts["sparse·0-5m"]["q90_up"], shifts["dense·30-60m"]["q90_up"])
        lo, med, hi, info = C.apply_mondrian(q10, q50, q90, labs, shifts, C.DH_GROUPS)
        self.assertEqual(info["fallback_n"], 0)
        self.assertIn("density_horizon", info["method"])
        for lab, name in C.DH_GROUPS:
            m = labs == lab
            self.assertGreaterEqual(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])), 0.79, name)
        report = C.three_reports("t", y, (q10, q50, q90), labs, labs % 4, list(C.HB_NAMES),
                                 np.zeros(len(y), np.int8), ["d"], shifts, C.DH_GROUPS, labs // 4)
        self.assertEqual(report["scheme"], "density_horizon")
        self.assertEqual(set(report["cqr_mondrian"]["by_group"]), set(names))
        self.assertEqual(report["cqr_mondrian"]["by_density"]["dense"]["n"], 4 * n)
        self.assertGreaterEqual(report["cqr_mondrian"]["by_horizon"]["30-60m"]["PICP"], 0.79)

    def test_density_scheme_is_unchanged_by_default(self):
        n = C.MIN_GROUP
        groups = np.concatenate([np.zeros(n, np.int8), np.full(n, 2, np.int8)])
        y = np.concatenate([np.full(n, -20.), np.full(n, 30.)])
        q10, q90 = np.full(len(y), -10.), np.full(len(y), 10.)
        self.assertEqual(C.mondrian_shifts(y, q10, q90, groups), C.mondrian_shifts(y, q10, q90, groups, C.GROUPS))
        self.assertEqual(C.scheme_of(C.GROUPS), "density")


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.days = {"train": ["2026-08-18"], "val": ["2026-08-19"],
                     "cal": ["2026-08-20"], "test": ["2026-08-21"]}
        self.train, self.val = data(self.days["train"][0], [1, 2]), data(self.days["val"][0], [3, 4])
        (self.root / "model.bin").write_bytes(b"frozen model")
        self.bundle = A.begin(self.root, "model", "lgbm", self.days, ["model.bin"],
                              {"node_ids": ["A", "B"], "route_ids": ["R"], "strata": [0, 1],
                               "node_mean": [1, 2], "node_std": [3, 4], "route_mean": [5], "density": [1, 2]},
                              {}, self.train, self.val)
        self.cal, self.test = data(self.days["cal"][0], [5, 6]), data(self.days["test"][0], [7, 8])
        raw = (np.array([-1., -2.]), np.zeros(2), np.array([1., 2.]))
        A.save_predictions(self.root, self.bundle, "cal", self.cal, raw)
        A.save_predictions(self.root, self.bundle, "test", self.test, raw)
        A.finish(self.root, self.bundle)

    def test_round_trip_binds_context_model_and_predictions(self):
        bundle, context = A.load_bundle(self.root, "model", self.days, ["A", "B"], ["R"])
        raw, covered = A.load_predictions(self.root, bundle, "cal", self.cal)
        self.assertEqual(bundle["run_id"], self.bundle["run_id"])
        np.testing.assert_equal(context["strata"], [0, 1])
        self.assertTrue(covered.all()); np.testing.assert_equal(raw[1], [0, 0])

    def test_row_reordering_or_label_change_is_rejected(self):
        bundle, _ = A.load_bundle(self.root, "model", self.days, ["A", "B"], ["R"])
        changed = {**self.cal, "y": self.cal["y"][::-1].copy()}
        with self.assertRaisesRegex(ValueError, "identity/order/labels"):
            A.load_predictions(self.root, bundle, "cal", changed)

    def test_changed_model_context_or_prediction_is_rejected(self):
        cases = [("model.bin", b"changed"), ("model_context.npz", b"changed"),
                 ("model_cal_pred.npz", b"changed")]
        for filename, contents in cases:
            with self.subTest(filename=filename):
                path = self.root / filename; original = path.read_bytes(); path.write_bytes(contents)
                try:
                    if "pred" in filename:
                        bundle, _ = A.load_bundle(self.root, "model", self.days, ["A", "B"], ["R"])
                        with self.assertRaisesRegex(ValueError, "Stale/mixed"):
                            A.load_predictions(self.root, bundle, "cal", self.cal)
                    else:
                        with self.assertRaisesRegex(ValueError, "Stale/mixed"):
                            A.load_bundle(self.root, "model", self.days, ["A", "B"], ["R"])
                finally:
                    path.write_bytes(original)

    def test_legacy_results_without_manifest_fail_closed(self):
        with self.assertRaisesRegex(FileNotFoundError, "Legacy results"):
            A.load_bundle(self.root, "legacy", self.days, ["A"], ["R"])

    def test_node_order_or_split_change_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity or ordering"):
            A.load_bundle(self.root, "model", self.days, ["B", "A"], ["R"])
        with self.assertRaisesRegex(ValueError, "split dates"):
            A.load_bundle(self.root, "model", {**self.days, "test": ["2026-08-22"]}, ["A", "B"], ["R"])

    def test_incomplete_runs_cannot_publish_manifest(self):
        incomplete = {**self.bundle, "predictions": {"cal": self.bundle["predictions"]["cal"]}}
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            A.finish(self.root, incomplete)


class GraphContractTests(unittest.TestCase):
    def setUp(self):
        self.adj = {"route": np.array([[0, 1]]), "route_directed": np.array([[0, 1]]),
                    "spatial": np.empty((0, 2), int), "transfer": np.empty((0, 2), int)}

    def test_zero_hops_uses_same_reloadable_fallback(self):
        names, adjs = S.build_adjacencies(2, self.adj, k_hops=0)
        self.assertEqual(names, ["self", "route", "spatial", "transfer"])
        model = S.STGCN(4, 3, adjs, 2, 1)
        names2, adjs2 = S.build_adjacencies(2, self.adj, k_hops=0)
        reload = S.STGCN(4, 3, adjs2, 2, 1); reload.load_state_dict(model.state_dict())
        self.assertEqual(names, names2)

    def test_directed_and_no_graph_relation_order(self):
        names, _ = S.build_adjacencies(2, self.adj, k_hops=2)
        self.assertEqual(names, ["self", "route_up1", "route_up2", "route_down1", "route_down2",
                                 "spatial", "transfer"])
        names, _ = S.build_adjacencies(2, self.adj, no_graph=True, k_hops=2)
        self.assertEqual(names, ["self"])

    def test_missing_directed_edges_use_undirected_fallback(self):
        adj = {k: v for k, v in self.adj.items() if k != "route_directed"}
        names, _ = S.build_adjacencies(2, adj, k_hops=2)
        self.assertEqual(names, ["self", "route", "spatial", "transfer"])


if __name__ == "__main__":
    unittest.main()
