"""Offline regression tests; no network, live collector writes or large training.

    python -m unittest discover -s aim2 -p 'test_*.py' -v
"""
import argparse
import contextlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aim2 import data as D, history as H, lgbm as L
from reconstruct import _midnight_epoch


def targets(date="2026-08-30", bins=(96, 97, 98)):
    n = len(bins)
    bins = np.asarray(bins, np.int32)
    return {"days": [date], "day": np.zeros(n, np.int16), "bin": bins,
            "sod": bins * H.BIN_S, "obs_ts": _midnight_epoch(date) + bins * H.BIN_S,
            "node": np.zeros(n, np.int32), "route": np.zeros(n, np.int16),
            "h": np.full(n, 1200), "hband": np.full(n, 2, np.int8),
            "delay": np.full(n, 60), "sched_dev": np.full(n, 60),
            "seq": np.full(n, 2), "dow": np.full(n, 6, np.int8),
            "y": np.full(n, 300, np.float32)}


def raw_grid(rows):
    g = H.empty_grid(2, 1)
    H.add_rows(g, rows, {"A": 0, "B": 1}, {"M2": 0}, 0)
    return {**{k: v[None] for k, v in H.finish_grid(g).items()}, "T": H.T}


def event(t, delay=60, stop="A"):
    return (t, "M2-package", stop, 2, t + 1200, delay)


class CausalityTests(unittest.TestCase):
    def setUp(self):
        # 08:00 says arrival 08:20; actual 08:25 is a label, not a feature.
        self.d = targets()
        self.g = raw_grid([event(8 * 3600, 0), event(8 * 3600 + 300, 900),
                           event(8 * 3600 + 600, 1800)])

    def test_0805_sees_published_delay_not_future_error(self):
        lag = L.lag_features(self.d, self.g, 2, 1)
        self.assertEqual(lag["lag1_delay"][1], 0)
        self.assertEqual(lag["rlag3_delay"][1], 0)
        self.assertEqual(lag["lag1_n"][1], 1)
        self.assertNotIn("lag1_y", lag)

    def test_held_out_labels_do_not_change_lgbm_features(self):
        before = L.lag_features(self.d, self.g, 2, 1)
        changed = {**self.d, "y": np.array([-99999, 99999, np.nan])}
        after = L.lag_features(changed, self.g, 2, 1)
        for key in before:
            np.testing.assert_equal(before[key], after[key])

    def test_lgbm_features_work_without_any_labels(self):
        d = {k: v for k, v in self.d.items() if k != "y"}
        L.lag_features(d, self.g, 2, 1)

    def test_current_and_future_bins_cannot_change_earlier_features(self):
        from aim2 import stgcn as S
        changed = raw_grid([event(8 * 3600, 0), event(8 * 3600 + 300, -90000),
                            event(8 * 3600 + 600, 90000)])
        a = L.lag_features(self.d, self.g, 2, 1)
        b = L.lag_features(self.d, changed, 2, 1)
        for k in a:
            np.testing.assert_equal(a[k][:2], b[k][:2])
        static = np.zeros((2, 3), np.float32)
        x1 = S.input_grid(self.d, self.g, static)
        x2 = S.input_grid(self.d, changed, static)
        np.testing.assert_equal(x1[:, 97 - 12:97], x2[:, 97 - 12:97])

    def test_stgcn_grid_is_invariant_to_held_out_labels(self):
        from aim2 import stgcn as S
        static = np.zeros((2, 3), np.float32)  # a frozen training prior
        x1 = S.input_grid(self.d, self.g, static)
        x2 = S.input_grid({**self.d, "y": self.d["y"] + 90000}, self.g, static)
        np.testing.assert_equal(x1, x2)
        self.assertEqual(x1[0, 96, 0, 0], 0)  # published delay, not +300s label

    def test_frozen_training_priors_ignore_test_labels(self):
        train = targets("2026-08-19")
        nm, ns, _, rm = L.target_encoding(train, 2, 1)
        density = np.ones(2, np.float32)
        def matrix(d):
            lag = L.lag_features(d, self.g, 2, 1)
            return L.build_matrix(d, lag, nm, ns, density, rm)[0]
        np.testing.assert_equal(matrix(self.d), matrix({**self.d, "y": self.d["y"] * -100}))

    def test_missing_delay_is_not_zero_delay(self):
        g = raw_grid([event(28800, None), event(28801, 120)])
        self.assertEqual(g["count"][0, 96, 0], 2)
        self.assertEqual(g["delay_count"][0, 96, 0], 1)
        self.assertEqual(g["delay_mean"][0, 96, 0], 120)
        lag = L.lag_features(self.d, g, 2, 1)
        self.assertEqual(lag["lag1_delay"][1], 120)
        self.assertEqual(lag["rlag3_delay"][1], 120)

    def test_all_missing_delay_has_explicit_mask(self):
        from aim2 import stgcn as S
        g = raw_grid([event(28800, None)])
        lag = L.lag_features(self.d, g, 2, 1)
        self.assertTrue(np.isnan(lag["lag1_delay"][1]))
        x = S.input_grid(self.d, g, np.zeros((2, 3)))
        self.assertEqual(x[0, 96, 0, 3], 1)  # prediction exists
        self.assertEqual(x[0, 96, 0, 4], 0)  # delay does not

    def test_route_history_includes_other_stop_without_label(self):
        g = raw_grid([event(28800, 0), event(28801, 120, "B")])
        lag = L.lag_features(self.d, g, 2, 1)
        self.assertEqual(lag["lag1_delay"][1], 0)
        self.assertEqual(lag["rlag3_delay"][1], 60)
        self.assertEqual(lag["rlag3_n"][1], 2)

    def test_legacy_label_grid_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "target leakage"):
            D.grid(self.d, 2, 1)

    def test_empty_history_has_no_fabricated_observations(self):
        lag = L.lag_features(self.d, raw_grid([]), 2, 1)
        self.assertTrue(np.isnan(lag["lag1_delay"]).all())
        self.assertEqual(lag["lag1_n"].sum(), 0)


class WorkspaceTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "nodes.json").write_text(json.dumps([{"stop_id": "A"}, {"stop_id": "B"}]))
        (self.root / "routes.json").write_text(json.dumps(["M2"]))


class CacheTests(WorkspaceTestCase):
    def test_v3_observed_history_is_rejected(self):
        np.savez(self.root / "history_2026-08-30.npz",
                 feature_version="raw-feed-history-v3-observed", date="2026-08-30",
                 node_ids=["A", "B"], route_ids=["M2"])
        with patch.object(H, "OUT_DIR", self.root):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                H.load(["2026-08-30"], 2, 1)

    def test_missing_history_fails_closed(self):
        with patch.object(H, "OUT_DIR", self.root):
            with self.assertRaisesRegex(FileNotFoundError, "history.py --all"):
                H.load(["2026-08-30"], 2, 1)

    def test_raw_archive_build_does_not_need_an_observed_table(self):
        db = self.root / "archive.db"
        cx = sqlite3.connect(db)
        cx.executescript("""
            CREATE TABLE stu_rev(obs_ts INT, route_id TEXT, stop_id TEXT,
                                 stop_seq INT, pred_arrival INT, delay INT);
            CREATE INDEX ix_stu_ts ON stu_rev(obs_ts);
            CREATE TABLE poll_log(obs_ts INT);
            CREATE TABLE vpos(obs_ts INT, trip_id TEXT, lat REAL, lon REAL);
            CREATE INDEX ix_vpos_ts ON vpos(obs_ts);
        """)
        mid = _midnight_epoch("2026-08-30")
        # Non-monotone insertion times and tied timestamps test pagination.
        times = [28860, 28800, 28800, 28830, 29400]
        cx.executemany("INSERT INTO stu_rev VALUES(?,?,?,?,?,?)",
                       [event(mid + t, 120) for t in times])
        cx.commit(); cx.close()
        with patch.object(H, "OUT_DIR", self.root), patch.object(H, "COLLECTOR_DB", db), \
                patch.object(H, "GTFS_DB", db), \
                patch.object(H, "CHUNK", 2), patch.object(H.time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            p = H.build("2026-08-30")
            g = H.load(["2026-08-30"], 2, 1)
            self.assertEqual(g["count"].sum(), len(times))
            with np.load(p) as z:
                self.assertEqual(int(z["n_raw_rows"]), len(times))
            # Changing node order must not quietly attach history to wrong stops.
            (self.root / "nodes.json").write_text(json.dumps([{"stop_id": "B"}, {"stop_id": "A"}]))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                H.load(["2026-08-30"], 2, 1)

    def test_max_horizon_is_not_misclassified_as_0_to_5_minutes(self):
        d = targets()
        d["h"] = np.array([30, 1800, 3600])
        np.savez(self.root / "residuals_2026-08-30.npz", **{k: d[k] for k in D.FIELDS})
        with patch.object(D, "OUT_DIR", self.root):
            out = D.load_days(["2026-08-30"])
        np.testing.assert_equal(out["hband"], [0, 3, 3])


def smoke_train(kind: str, root: str, variant="base"):
    """Run in separate processes: macOS wheels ship conflicting libomp copies."""
    root = Path(root)
    days = {"train": ["2026-08-19"], "val": ["2026-08-26"],
            "cal": ["2026-08-28"], "test": ["2026-08-30"]}
    sets = {v[0]: targets(v[0], tuple([96, 97, 98] * 8)) for v in days.values()}
    # Distinct labels catch accidental validation/test calibration. Early cal
    # bins exercise STGCN's eligibility mask; there are still > 9 usable rows.
    sets[days["cal"][0]] = targets(days["cal"][0], tuple([1, 96, 97, 98] * 6))
    sets[days["val"][0]]["y"] += 100
    sets[days["cal"][0]]["y"] += 500 + np.arange(24, dtype=np.float32)
    sets[days["test"][0]]["y"] -= 700
    if variant == "cal_changed":
        sets[days["cal"][0]]["y"] += 1000
    elif variant == "test_changed":
        sets[days["test"][0]]["y"] -= 1000
    g = raw_grid([event(8 * 3600 - 300, 30), event(8 * 3600, 60)])
    strata = np.array([0, 1], np.int8)
    results = root / ("results" if variant == "base" else f"results_{variant}")
    loaded, calibrated, fitted_models = [], [], []

    def load(ds):
        split = next(s for s, dates in days.items() if ds == dates)
        if split == "cal":
            assert loaded == ["train", "val"], "Calibration opened during model selection"
            if kind == "lgbm":
                assert len(fitted_models) == 3, "Freeze every quantile model before calibration"
            else:
                assert len(fitted_models) == 1
                assert not fitted_models[0].training
                assert all(not p.requires_grad for p in fitted_models[0].parameters())
        if split == "test":
            assert calibrated == [True], "Test opened before calibration shifts were fixed"
        loaded.append(split)
        return sets[ds[0]]

    original_cqr = L.M.conformal_widths
    def calibrate(y, lo, hi):
        assert loaded == ["train", "val", "cal"]
        cal = sets[days["cal"][0]]
        expected = cal["y"] if kind == "lgbm" else cal["y"][cal["bin"] >= 12]
        np.testing.assert_equal(y, expected)
        calibrated.append(True)
        return original_cqr(y, lo, hi)

    with patch.object(D, "split_days", side_effect=lambda s: days[s]), \
            patch.object(D, "load_days", side_effect=load), \
            patch.object(D, "load_history", return_value=g) as loader, \
            patch.object(L.M, "conformal_widths", side_effect=calibrate), \
            patch.object(D, "density_strata", return_value=(strata, {})):
        if kind == "lgbm":
            import lightgbm as lgb
            original_train = lgb.train
            def train(params, dataset, **kwargs):
                assert loaded == ["train", "val"]
                np.testing.assert_equal(dataset.get_label(), sets[days["train"][0]]["y"])
                for validation in kwargs["valid_sets"]:
                    np.testing.assert_equal(validation.get_label(), sets[days["val"][0]]["y"])
                model = original_train(params, dataset, **kwargs)
                fitted_models.append(model)
                return model
            with patch.object(L, "OUT_DIR", root), patch.object(L, "RESULTS", results), \
                    patch.object(lgb, "train", side_effect=train):
                L.main(train_cap=24)
        else:
            from aim2 import stgcn as S
            original_model = S.STGCN
            def make_model(*args, **kwargs):
                model = original_model(*args, **kwargs)
                fitted_models.append(model)
                return model
            with patch.object(S, "OUT_DIR", root), patch.object(S, "RESULTS", results), \
                    patch.object(S, "STGCN", side_effect=make_model):
                S.run(argparse.Namespace(epochs=1, P=12, channels=4, batch=2, lr=.001,
                      patience=1, max_samples=100, threads=1, seed=0, device="cpu",
                      no_graph=kind == "nograph", smoke=True, tag=""))
        assert loaded == ["train", "val", "cal", "test"]
        assert loader.call_count == 4, "Every split must use raw history."
        assert loader.call_args_list[2].args[0] == days["cal"]

    # Replay bound forecasts through the actual Mondrian entry point. It must
    # not reload train/val, refit priors or rebuild feature histories/graphs.
    from aim2 import mondrian as C
    tag = "lgbm" if kind == "lgbm" else ("stgcn_nograph_smoke" if kind == "nograph" else "stgcn_smoke")
    cal_loads = []
    def held_out_only(ds):
        assert ds in (days["cal"], days["test"])
        cal_loads.append(ds)
        return sets[ds[0]]
    with patch.object(C, "RESULTS", results), patch.object(D, "load_days", side_effect=held_out_only), \
            patch.object(D, "density_strata", side_effect=AssertionError("Must reuse frozen strata")), \
            patch.object(L, "target_encoding", side_effect=AssertionError("Must reuse frozen priors")), \
            patch.object(D, "load_history", side_effect=AssertionError("Must reuse frozen forecasts")):
        report = C.run_one(tag, days, ["A", "B"], ["M2"])
    assert cal_loads == [days["cal"], days["test"]]
    original = json.loads((results / f"{tag}.json").read_text())
    global_report = original["lgbm_cqr"] if kind == "lgbm" else original["cqr"]
    assert report["cqr_global"]["overall"] == global_report["overall"]
    assert report["cqr_mondrian"]["calibration_output"]["n"] == 24
    assert report["run_id"] == original["run_id"]


class TrainingSmokeTests(WorkspaceTestCase):
    def test_all_training_paths_isolate_calibration_and_test_labels(self):
        """Tiny full training runs with real libraries; NOT accuracy evidence."""
        results = self.root / "results"
        np.savez(self.root / "adjacency.npz", route=np.array([[0, 1]]),
                 spatial=np.empty((0, 2), int), transfer=np.empty((0, 2), int))
        for kind in ("lgbm", "stgcn", "nograph"):
            for variant in ("base", "cal_changed", "test_changed"):
                script = ("from aim2.test_causality import smoke_train; "
                          f"smoke_train({kind!r}, {str(self.root)!r}, {variant!r})")
                run = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                     text=True, timeout=60, cwd=Path(__file__).resolve().parent.parent)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        for tag in ("lgbm", "stgcn_smoke", "stgcn_nograph_smoke"):
            r = json.loads((results / f"{tag}.json").read_text())
            self.assertEqual(r["feature_version"], H.FEATURE_VERSION)
            self.assertIn("raw stu_rev", r["history_source"])
            raw, calibrated = (r["lgbm"], r["lgbm_cqr"]) if tag == "lgbm" else (r, r["cqr"])
            self.assertGreaterEqual(calibrated["overall"]["MPIL_s"], 0)
            for metric in ("MAE_median_s", "pinball_0.5"):
                self.assertEqual(raw["overall"][metric], calibrated["overall"][metric])
            self.assertIn("calibration_output", calibrated)
            self.assertEqual(r["evaluation_protocol"]["split_version"], D.SPLIT_VERSION)
            self.assertFalse(r["evaluation_protocol"]["coverage_guarantee_claimed"])
            self.assertEqual(calibrated["calibration"]["days"], ["2026-08-28"])
            self.assertEqual(calibrated["calibration"]["samples_total"], 24)
            self.assertEqual(calibrated["calibration"]["samples_used"], 24 if tag == "lgbm" else 18)
            selection_key = "best_iterations" if tag == "lgbm" else "best_epoch"
            for variant in ("cal_changed", "test_changed"):
                other = self.root / f"results_{variant}"
                changed = json.loads((other / f"{tag}.json").read_text())
                changed_cqr = changed["lgbm_cqr"] if tag == "lgbm" else changed["cqr"]
                self.assertEqual(r[selection_key], changed[selection_key])
                # Changing either held-out target block cannot alter raw forecasts.
                with np.load(results / f"{tag}_test_pred.npz") as a, \
                        np.load(other / f"{tag}_test_pred.npz") as b:
                    for key in ("q10", "q50", "q90"):
                        np.testing.assert_equal(a[key], b[key])
                    if variant == "test_changed":
                        for key in ("q10_cqr", "q50_cqr", "q90_cqr"):
                            np.testing.assert_equal(a[key], b[key])
                shift, new_shift = calibrated["conformal_shift_s"], changed_cqr["conformal_shift_s"]
                if variant == "test_changed":
                    self.assertEqual(shift, new_shift)
                else:
                    self.assertAlmostEqual(new_shift["q10_down"], shift["q10_down"] - 1000, places=4)
                    self.assertAlmostEqual(new_shift["q90_up"], shift["q90_up"] + 1000, places=4)
                if tag == "lgbm":
                    for quantile in (10, 50, 90):
                        name = f"lgbm_q{quantile}.txt"
                        self.assertEqual((results / name).read_bytes(), (other / name).read_bytes())
                else:
                    import torch
                    original_state = torch.load(results / f"{tag}.pt", weights_only=True)
                    changed_state = torch.load(other / f"{tag}.pt", weights_only=True)
                    self.assertEqual(original_state.keys(), changed_state.keys())
                    for key in original_state:
                        self.assertTrue(torch.equal(original_state[key], changed_state[key]), key)
        with np.load(results / "lgbm_test_pred.npz") as z:
            self.assertTrue((z["q10"] <= z["q50"]).all())
            self.assertTrue((z["q50"] <= z["q90"]).all())
            self.assertTrue((z["q10_cqr"] <= z["q50_cqr"]).all())
            self.assertTrue((z["q50_cqr"] <= z["q90_cqr"]).all())
            np.testing.assert_equal(z["q50"], z["q50_cqr"])
        for tag in ("stgcn_smoke", "stgcn_nograph_smoke"):
            with np.load(results / f"{tag}_test_pred.npz") as z:
                np.testing.assert_equal(z["cqr_row_index"], np.flatnonzero(z["covered"]))
                np.testing.assert_equal(z["q50"][z["cqr_row_index"]], z["q50_cqr"])
                self.assertTrue((z["q10_cqr"] <= z["q50_cqr"]).all())
                self.assertTrue((z["q50_cqr"] <= z["q90_cqr"]).all())


if __name__ == "__main__":
    unittest.main()
