"""Unit tests for the served model's live feature state (aim2/live.py).

The offline rules are the reference: LiveGrid is checked against history.add_rows /
add_observed / finish_grid + lgbm.lag_features on the same rows; TripState against
hand-computed tripfeat semantics; the shift application against mondrian's."""
import unittest

import numpy as np

from aim2 import history as H, lgbm as L, live as LV, mondrian as C


def _same(a, b, tol=1e-3):
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


class LiveGridTests(unittest.TestCase):
    def test_lag_features_match_offline_grid(self):
        rng = np.random.default_rng(0)
        nodes = {f"s{i}": i for i in range(6)}; routes = {f"R{i}": i for i in range(3)}
        mid = 1_800_000_000 - 1_800_000_000 % 86400
        g = H.empty_grid(6, 3); state = {}
        live = LV.LiveGrid(nodes, routes, mid); live.KEEP = 10 ** 6
        t0 = mid + 5 * 3600
        rows = []
        for i in range(4000):
            ots = t0 + i * 6
            rows.append((ots, f"R{rng.integers(3)}-x", f"s{rng.integers(7)}",      # s6 = unknown stop
                         int(rng.integers(1, 5)), ots + int(rng.integers(0, 4000)),
                         None if rng.random() < 0.2 else int(rng.integers(-300, 600)), f"T{rng.integers(12)}"))
        H.add_rows(g, rows[:2500], nodes, routes, mid, state)         # chunked, state carried
        H.add_rows(g, rows[2500:], nodes, routes, mid, state)
        for r in rows:
            live.add_row(*r)
        obs = [(t0 + i * 40, f"s{rng.integers(6)}", f"R{rng.integers(3)}", float(rng.integers(-4000, 4000)))
               for i in range(400)]
        H.add_observed(g, obs, nodes, routes, mid)
        for o in obs:
            live.add_observed(*o)
        grid = {k: v[None] for k, v in H.finish_grid(g).items()}; grid["T"] = H.T
        q_ots = t0 + np.arange(600, 4000 * 6, 450)
        d = {"day": np.zeros(len(q_ots), np.int64), "bin": ((q_ots - mid) // 300).astype(np.int64),
             "node": rng.integers(0, 6, len(q_ots)), "route": rng.integers(0, 3, len(q_ots))}
        off = L.lag_features(d, grid, 6, 3)
        self.assertEqual(len(off), 26)                     # 9 node + 3 route + 6 observed + 2 route-observed + 6 revision
        for i in range(len(q_ots)):
            lv = live.lag(int(d["node"][i]), int(d["route"][i]), int(d["bin"][i]))
            for k, v in off.items():
                self.assertTrue(_same(v[i], lv[k]), f"{k} row {i}: offline {v[i]} live {lv[k]}")

    def test_ring_forgets_old_bins(self):
        live = LV.LiveGrid({"a": 0}, {"R": 0}, 0)
        for b in range(20):
            live.add_row(b * 300 + 10, "R-1", "a", 2, b * 300 + 400, 5, "T")
        self.assertEqual(min(live.bins), 19 - live.KEEP)
        self.assertEqual(live.lag(0, 0, 19)["lag6_n"], 6.0)
        self.assertEqual(live.lag(0, 0, 19)["vlag3_n"], 3.0)          # every row after the first is a revision


class TripStateTests(unittest.TestCase):
    def setUp(self):
        self.s = LV.TripState({"s2": 2, "s3": 3, "s4": 4, "s6": 6})
        s = self.s
        s.add_visit(1000, "T1", 2, "s2", "R", 990, 1000, 960, 970)      # dev 30
        s.add_visit(1300, "T1", 3, "s3", "R", 1290, 1300, 1230, 1240)   # dev 60
        s.add_visit(1600, "T1", 4, "s4", "R", 1590, 1600, 1500, 1510)   # dev 90, first confirmation
        s.add_visit(1700, "T1", 4, "s4", "R", 1690, 1700, 1500, 1510)   # a later pass must not replace it
        s.add_visit(1550, "T9", 5, "s6", "R", 1500, 1510, 1450, 1460)   # another trip's arrival at s6
        for ots, pred in ((1200, 2500), (1500, 2550), (1950, 2600)):
            s.note(ots, "T1", "R", "s6", 6, pred)
        s.note(1900, "T2", "R", "s6", 6, 2700); s.note(1850, "T3", "R", "s6", 6, 2400)
        s.note(900, "T4", "R", "s6", 6, 2500); s.note(1990, "T5", "R", "s6", 6, 1900)

    def features(self, **kw):
        hist = {("T1", 4): [(500, 1700), (900, 1650), (1200, 1600)]}
        args = dict(now=2000, trip="T1", route_key="R", stop_id="s6", seq=6, h=600, pred=2600, delay=45,
                    sched_abs=2500, n_stops=10, n_routes_stop=3.0, is_station=1.0,
                    hist_rows=lambda t, q, arr: hist.get((t, q), []), first_seen=1200)
        args.update(kw)
        return self.s.features(**args)

    def test_upstream_trail_and_operator_error(self):
        f = self.features()
        self.assertEqual((f["up_dev"], f["up_gap"], f["up_age"]), (90, 2, 400))
        self.assertEqual(f["up_minus_delay"], 45)
        self.assertEqual((f["path_dev2"], f["path_gap2"], f["path_age2"]), (60, 3, 700))
        self.assertEqual((f["path_dev3"], f["path_gap3"], f["path_age3"]), (30, 4, 1000))
        self.assertTrue(np.isnan(f["path_dev4"]))
        self.assertEqual(f["up_op_err_last"], -10)                     # 1590 - 1600
        self.assertEqual(f["up_op_err"], -10)                          # 600 s is nearest the 300 s bucket (first wins)
        self.assertEqual(self.features(h=1000)["up_op_err"], -110)     # 900 s bucket: prediction issued by 690

    def test_revision_window_excludes_the_current_revision(self):
        f = self.features()
        self.assertEqual((f["rev_n"], f["rev_drift"], f["rev_maxstep"], f["rev_age"]), (2, 100, 50, 800))
        f = self.features(pred=2650)                                   # a revision the archive has not stored yet
        self.assertEqual((f["rev_n"], f["rev_drift"], f["rev_maxstep"]), (3, 150, 50))
        f = self.features(now=3000, first_seen=None)                   # window empty, never archived
        self.assertEqual((f["rev_n"], f["rev_drift"], f["rev_maxstep"], f["rev_age"]), (0, 0.0, 0.0, 0.0))

    def test_gaps_headway_and_static(self):
        f = self.features()
        self.assertEqual((f["gap_behind"], f["gap_ahead"]), (100, 200))   # T4 stale, T5 already passed
        self.assertEqual((f["hw_actual"], f["hw_sched"]), (1000, 1050))
        self.assertAlmostEqual(f["hw_ratio"], 1000 / 1050)
        self.assertEqual((f["route_pos"], f["n_routes_stop"], f["stop_is_station"]), (0.6, 3.0, 1.0))
        self.assertEqual(self.features(stop_id="s4")["hw_actual"], 2500 - 1690)   # the trip's own later pass counts
        self.assertTrue(np.isnan(self.features(stop_id="s7")["hw_actual"]))       # nothing of this route seen there
        self.assertEqual(set(f), set(LV.TRIPFEAT_FIELDS))

    def test_forget_keeps_recent_state(self):
        self.s.forget_before(1950)
        self.assertIn(("T1", 6), self.s.revs); self.assertIn(("s6", "R"), self.s.stop_preds)
        self.s.forget_before(5000)
        self.assertEqual((self.s.revs, self.s.stop_preds), ({}, {}))


class ShiftTests(unittest.TestCase):
    def test_group_names_follow_mondrian(self):
        self.assertEqual(LV.group_of(2, 1), "dense·5-15m")
        self.assertEqual(LV.group_of(0, 3), "sparse·30-60m")
        self.assertEqual(LV.group_of(-1, 2), "unseen")
        self.assertEqual(len(LV.GROUP_NAME), 12)

    def test_apply_shift_is_median_anchored_signed_cqr(self):
        glob = {"q10_down": 5.0, "q90_up": 7.0, "n_cal": 10, "source": "global", "fallback_reason": None}
        shifts = {"shifts": {"global": glob, "unseen": {**glob, "fallback_reason": "unseen_group"},
                             **{name: dict(glob) for _, name in C.DH_GROUPS}}}
        shifts["shifts"]["dense·5-15m"] = {"q10_down": -80.0, "q90_up": 20.0, "n_cal": 3000, "source": "dense·5-15m",
                                           "fallback_reason": None}
        lo, hi, s = LV.apply_shift(-50, 10, 100, "dense·5-15m", shifts)
        self.assertEqual((lo, hi, s["n_cal"]), (10, 120, 3000))       # lower bound shrank past the median: anchored
        lo, hi, _ = LV.apply_shift(-50, 10, 100, "unseen", shifts)
        self.assertEqual((lo, hi), (-55, 107))
        y = np.array([-50.0]); q10 = np.array([-50.0]); q50 = np.array([10.0]); q90 = np.array([100.0])
        ref_lo, _, ref_hi, _ = C.apply_mondrian(q10, q50, q90, np.array([9]), shifts["shifts"], C.DH_GROUPS)
        self.assertEqual((ref_lo[0], ref_hi[0]), LV.apply_shift(-50, 10, 100, LV.group_of(2, 1), shifts)[:2])


class DeployedModelTests(unittest.TestCase):
    def test_deployed_bundle_loads_with_its_feature_schema(self):
        if not LV.MODEL_JSON.exists():
            self.skipTest("no deployed model on this machine")
        results, tag = LV.deployed()
        m = LV.LiveModel(results, tag)
        self.assertEqual(len(m.names), m.boosters[0.5].num_feature())
        self.assertEqual(m.names[-1], "route")
        self.assertTrue(m.kinfeat and m.weather and m.trip_features)
        q10, q50, q90 = m.predict(np.full((2, len(m.names)), np.nan, np.float32))
        self.assertTrue(np.all(q10 <= q50) and np.all(q50 <= q90))


if __name__ == "__main__":
    unittest.main()
