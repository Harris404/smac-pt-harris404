"""Tests for aim2/kinfeat.py: geometry, causal state, chain and disruption logic (synthetic)."""
import math
import unittest

import numpy as np

from aim2 import kinfeat as K

LAT0, LON0 = -27.5, 153.0
KX = 111_320.0 * math.cos(math.radians(LAT0)); KY = 110_540.0


def stops_along_x(n, spacing_m=500.0, dep0=8 * 3600, dwell=60):
    """n stops on a straight west->east line, 500 m apart, scheduled 60 s apart."""
    return [(i + 1, f"S{i+1}", LAT0, LON0 + i * spacing_m / KX, dep0 + i * dwell, dep0 + i * dwell) for i in range(n)]


def fix(x_m, lat=LAT0):
    return lat, LON0 + x_m / KX


class TripLineTests(unittest.TestCase):
    def test_projection_along_and_remaining(self):
        line = K.TripLine(stops_along_x(5))
        along, frac, perp = line.progress(*fix(1250.0))
        self.assertAlmostEqual(along, 1250.0, delta=1.0); self.assertAlmostEqual(frac, 2.5, delta=0.01); self.assertLess(perp, 1.0)
        a4, i4 = line.along_of_seq(4)
        self.assertAlmostEqual(a4, 1500.0, delta=1.0); self.assertEqual(i4, 3)
        self.assertIsNone(line.along_of_seq(99))
        # beyond the end clamps to the last stop
        along, frac, _ = line.progress(*fix(9000.0))
        self.assertAlmostEqual(along, 2000.0, delta=1.0); self.assertAlmostEqual(frac, 4.0, delta=0.01)


class DayStateTests(unittest.TestCase):
    def setUp(self):
        self.lines = {"T1": K.TripLine(stops_along_x(5)), "T0": K.TripLine(stops_along_x(4, dep0=7 * 3600))}
        self.n = {"T1": 5, "T0": 4}
        self.s = K.DayState(self.lines, self.n, mid=0)

    def test_kinematics_from_fixes(self):
        s = self.s
        s.add_fix(1000, "T1", "V1", *fix(200.0), 2)
        s.add_fix(1060, "T1", "V1", *fix(800.0), 2)      # 600 m in 60 s = 10 m/s
        f = s.features(1120, "T1", "R", seq=4, h=120)
        d = dict(zip(K.FIELDS, f))
        self.assertEqual(d["veh_seen"], 1.0); self.assertEqual(d["fix_age_s"], 60.0)
        self.assertAlmostEqual(d["dist_rem_m"], 700.0, delta=2.0); self.assertAlmostEqual(d["stops_rem"], 1.4, delta=0.01)
        self.assertAlmostEqual(d["speed_mps"], 10.0, delta=0.1); self.assertEqual(d["at_stop"], 0.0)
        self.assertAlmostEqual(d["kin_eta_gap_s"], 700.0 / 10.0 - 120, delta=1.0)
        self.assertEqual(d["chain_known"], 0.0)                 # V1 has no earlier trip
        # a fix past the target gives a negative remaining distance, a stale fix gives no geometry
        s.add_fix(1200, "T1", "V1", *fix(1800.0), 1)
        d = dict(zip(K.FIELDS, s.features(1230, "T1", "R", seq=4, h=60)))
        self.assertLess(d["dist_rem_m"], 0); self.assertEqual(d["at_stop"], 1.0); self.assertTrue(np.isnan(d["kin_eta_gap_s"]))
        d = dict(zip(K.FIELDS, s.features(1200 + K.FIX_MAX_AGE_S + 1, "T1", "R", seq=4, h=60)))
        self.assertEqual(d["veh_seen"], 1.0); self.assertTrue(np.isnan(d["dist_rem_m"]))
        self.assertEqual(dict(zip(K.FIELDS, s.features(1230, "T9", "R", 2, 60)))["veh_seen"], 0.0)

    def test_vehicle_chain(self):
        s = self.s
        s.add_fix(900, "T0", "V1", *fix(1400.0), 2)          # vehicle V1 finishing T0
        s.add_visit(950, "T0", 3, dev=180.0)                  # confirmed 3 min late at stop 3 of 4
        d = dict(zip(K.FIELDS, s.features(1000, "T1", "R", seq=3, h=600)))
        self.assertEqual(d["chain_known"], 0.0)                # T1 has no vehicle yet
        s.add_fix(1100, "T1", "V1", *fix(0.0), 1)             # V1 now reports on T1
        d = dict(zip(K.FIELDS, s.features(1160, "T1", "R", seq=3, h=600)))
        self.assertEqual(d["chain_known"], 1.0); self.assertEqual(d["prev_dev_s"], 180.0); self.assertEqual(d["prev_done"], 1.0)
        self.assertEqual(d["prev_stops_rem"], 0.0)             # finished: the vehicle is already on T1
        # a vehicle still on its previous trip: stops after the last confirmed one remain
        s2 = K.DayState(self.lines, self.n, mid=0)
        s2.add_fix(900, "T0", "V2", *fix(1400.0), 2); s2.add_visit(950, "T0", 3, dev=60.0)
        s2.add_fix(1000, "T1", "V2", *fix(0.0), 2); s2.veh_current["V2"] = "T0"   # still reporting on T0
        d2 = dict(zip(K.FIELDS, s2.features(1010, "T1", "R", seq=3, h=600)))
        self.assertEqual(d2["prev_done"], 0.0); self.assertEqual(d2["prev_stops_rem"], 1.0)
        self.assertEqual(d["layover_s"], 8 * 3600 - (7 * 3600 + 3 * 60)); self.assertEqual(d["chain_slack_s"], d["layover_s"] - 180.0)

    def test_disruption_state(self):
        s = self.s
        s.add_alert(100, {"R"}, K.EFFECT_REDUCED, "7:10am route R to X cancelled")
        s.add_alert(200, {"R"}, K.EFFECT_DELAYS, "Delays on R")
        s.add_alert(300, {"Q"}, K.EFFECT_NO_SERVICE, "Q not running")
        for ts, trip in ((500, "T1"), (520, "T2"), (540, "T3")):
            s.note_revision(ts, "R", trip, 0)
        s.note_revision(560, "R", "T4", K.REPLACEMENT)
        s.add_fix(560, "T1", "V1", *fix(10.0), 2)              # only T1 has a fresh fix
        d = dict(zip(K.FIELDS, s.features(600, "T1", "R", seq=2, h=300)))
        self.assertEqual((d["alerts_2h"], d["alert_reduced_2h"], d["alert_delay_2h"], d["alert_noservice_2h"]), (2, 1, 1, 0))
        self.assertEqual(d["cancel_today"], 1.0); self.assertAlmostEqual(d["route_dropout_30m"], 0.75)
        self.assertAlmostEqual(d["replacement_share_today"], 0.25)
        d = dict(zip(K.FIELDS, s.features(100 + K.ALERT_WINDOW_S + 1, "T1", "R", seq=2, h=300)))
        self.assertEqual(d["alerts_2h"], 1.0)                  # the cancellation aged out of the window
        d = dict(zip(K.FIELDS, s.features(600, "T1", "Z", seq=2, h=300)))
        self.assertEqual(d["alerts_2h"], 0.0); self.assertTrue(np.isnan(d["route_dropout_30m"]))

    def test_route_keys_and_fields(self):
        self.assertEqual(K._route_keys('[{"route": "348-4948", "stop": "", "trip": ""}, {"route": "", "stop": "1", "trip": ""}]'), {"348"})
        self.assertEqual(K._route_keys("not json"), set())
        self.assertEqual(len(K.FIELDS), 22); self.assertEqual(len(set(K.FIELDS)), 22)

    def test_rail_exposure(self):
        s = K.DayState(self.lines, self.n, mid=0, rail_map={"R": {"BNFG": 0.5, "CLSH": 0.2}})
        s.add_alert(100, {"BNFG"}, K.EFFECT_NO_SERVICE, "Weekend track closure - Beenleigh line", 50, 4000)
        s.add_alert(200, {"CLSH"}, K.EFFECT_DELAYS, "Delays on Cleveland line")
        d = dict(zip(K.FIELDS, s.features(600, "T1", "R", seq=2, h=300)))
        self.assertAlmostEqual(d["rail_alert_2h"], 0.5 * 1 + 0.2 * 1); self.assertEqual(d["rail_closure_day"], 0.5)
        d = dict(zip(K.FIELDS, s.features(5000, "T1", "R", seq=2, h=300)))
        self.assertEqual(d["rail_closure_day"], 0.0)                     # active period ended
        d = dict(zip(K.FIELDS, s.features(600, "T1", "Z", seq=2, h=300)))
        self.assertEqual((d["rail_alert_2h"], d["rail_closure_day"]), (0.0, 0.0))
        # no active period (archive before 2026-09-08): the header's timing words decide
        import calendar, time as _t
        sat_noon = calendar.timegm((2026, 9, 5, 2, 0, 0))        # Sat 12:00 AEST
        wed_noon = calendar.timegm((2026, 9, 2, 2, 0, 0))
        s3 = K.DayState(self.lines, self.n, mid=0, rail_map={"R": {"BNFG": 0.4}})
        s3.add_alert(wed_noon - 3600, {"BNFG"}, K.EFFECT_NO_SERVICE, "Weekend track closure - Beenleigh line")
        self.assertEqual(dict(zip(K.FIELDS, s3.features(wed_noon, "T1", "R", 2, 300)))["rail_closure_day"], 0.0)
        self.assertEqual(dict(zip(K.FIELDS, s3.features(sat_noon, "T1", "R", 2, 300)))["rail_closure_day"], 0.4)
        s3.add_alert(wed_noon - 3600, {"BNFG"}, K.EFFECT_NO_SERVICE, "Late night track closure - Beenleigh line")
        self.assertEqual(dict(zip(K.FIELDS, s3.features(wed_noon, "T1", "R", 2, 300)))["rail_closure_day"], 0.0)
        self.assertEqual(dict(zip(K.FIELDS, s3.features(wed_noon + 11 * 3600, "T1", "R", 2, 300)))["rail_closure_day"], 0.4)   # 23:00


if __name__ == "__main__":
    unittest.main()
