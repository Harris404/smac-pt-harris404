"""Causal GPS regression tests. All databases are temporary, never live files."""
import contextlib
import io
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import reconstruct as R
from aim2 import history as H, lgbm as L
from aim2.test_causality import targets

DATE = "2026-08-30"
MID = R._midnight_epoch(DATE)
BASE = MID + 8 * 3600
STOP = (2, "A", -27.5, 153.0, 8 * 3600, 8 * 3600)


def trace(offsets=(0, 60, 120, 180), xs=(-200, 0, 200, 300), ys=None):
    ys = ys if ys is not None else [0] * len(offsets)
    kx = 111_320 * math.cos(math.radians(STOP[2]))
    return [(BASE + t, STOP[2] + y / 110_540, STOP[3] + x / kx)
            for t, x, y in zip(offsets, xs, ys)]


def replay(fixes, available=None):
    state = R.CausalTripReplay([STOP])
    out = []
    for i, fix in enumerate(fixes):
        out.extend(state.push(*fix, available[i] if available is not None else fix[0]))
    return out


def grid(events):
    g = H.empty_grid(1, 1)
    H.add_observed(g, ((r[7], r[1], "M2", r[2] - (MID + r[5])) for r in events),
                   {"A": 0}, {"M2": 0}, MID)
    return {**{k: v[None] for k, v in H.finish_grid(g).items()}, "T": H.T}


class GPSReplayTests(unittest.TestCase):
    def test_no_event_until_outside_segment_is_available(self):
        fixes = trace(offsets=(0, 60, 120, 780))
        self.assertEqual(replay(fixes[:3]), [])
        events = replay(fixes)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0][2], BASE + 60, places=5)
        self.assertEqual(events[0][7], BASE + 780)  # 08:13, not 08:02/08:03
        lag = L.lag_features(targets(bins=(97,)), grid(events), 1, 1)
        self.assertEqual(lag["olag1_n"][0], 0)

    def test_confirming_fix_waits_for_its_actual_availability(self):
        fixes = trace()
        events = replay(fixes, [t + 120 for t, _, _ in fixes])
        self.assertEqual(events[0][7], BASE + 300)
        lag = L.lag_features(targets(bins=(97, 98)), grid(events), 1, 1)
        np.testing.assert_equal(lag["olag1_n"], [0, 1])

    def test_future_closer_pass_cannot_replace_first_visit_or_features(self):
        from aim2 import stgcn as S
        fixes = trace((0, 60, 120, 180, 660, 720, 780),
                      (-200, 0, 200, 300, 200, 0, -200), (80, 80, 80, 80, 0, 0, 0))
        before, after = replay(fixes[:4]), replay(fixes)
        self.assertEqual(len(before), 1)
        self.assertEqual(before, after)
        g1, g2 = grid(before), grid(after)
        for name in H.FIELDS:
            np.testing.assert_equal(g1[name][:, :97], g2[name][:, :97])
        d = targets(bins=(97,))
        a, b = L.lag_features(d, g1, 1, 1), L.lag_features(d, g2, 1, 1)
        self.assertEqual(a["olag1_n"][0], 1)
        for name in a:
            np.testing.assert_equal(a[name], b[name])
        x1 = S.input_grid(d, g1, np.zeros((1, 3)))
        x2 = S.input_grid(d, g2, np.zeros((1, 3)))
        np.testing.assert_equal(x1[:, :97], x2[:, :97])

    def test_every_prefix_matches_full_replay_up_to_its_availability(self):
        fixes = trace((0, 60, 120, 180, 660, 720, 780, 840),
                      (-200, 0, 200, 300, 200, 0, -200, -300),
                      (80, 80, 80, 80, 0, 0, 0, 0))
        availability = [t + 90 for t, _, _ in fixes]
        full = replay(fixes, availability)
        for i in range(1, len(fixes) + 1):
            self.assertEqual(replay(fixes[:i], availability[:i]),
                             [r for r in full if r[7] <= availability[i - 1]])

    def test_unfinished_visit_never_becomes_history(self):
        self.assertEqual(replay(trace((0, 60, 120), (-200, 0, 10))), [])

    def test_tied_poll_fixes_keep_first_instead_of_rewriting(self):
        fixes = trace()
        duplicate = (fixes[1][0], STOP[2] + 1, STOP[3] + 1)
        self.assertEqual(replay(fixes), replay(fixes[:2] + [duplicate] + fixes[2:]))

    def test_invalid_or_out_of_order_availability_is_rejected(self):
        state = R.CausalTripReplay([STOP])
        fix = trace()[0]
        with self.assertRaisesRegex(ValueError, "availability"):
            state.push(*fix, fix[0] - 1)
        state.push(*fix, fix[0])
        with self.assertRaisesRegex(ValueError, "chronological"):
            state.push(fix[0] - 1, fix[1], fix[2], fix[0])


class ArchiveReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db, self.gtfs, self.arrivals = root / "raw.db", root / "gtfs.db", root / "arrivals.db"
        with sqlite3.connect(self.db) as cx:
            cx.executescript("""
                CREATE TABLE vpos(obs_ts INT, trip_id TEXT, lat REAL, lon REAL);
                CREATE INDEX ix_vpos_ts ON vpos(obs_ts);
                CREATE TABLE poll_log(obs_ts INT);
            """)
        with sqlite3.connect(self.gtfs) as gx:
            gx.executescript("""
                CREATE TABLE stops(stop_id TEXT, lat REAL, lon REAL);
                CREATE TABLE trips(trip_id TEXT, route_id TEXT);
                CREATE TABLE stop_times(trip_id TEXT, seq INT, stop_id TEXT, arr_s INT, dep_s INT);
                INSERT INTO trips VALUES('trip', 'M2-package');
            """)
            gx.execute("INSERT INTO stops VALUES(?,?,?)", (STOP[1], STOP[2], STOP[3]))
            gx.execute("INSERT INTO stop_times VALUES(?,?,?,?,?)", ("trip", STOP[0], STOP[1], STOP[4], STOP[5]))

    def insert(self, fixes, cycles):
        with sqlite3.connect(self.db) as cx:
            cx.executemany("INSERT INTO vpos VALUES(?,?,?,?)", [(t, "trip", lat, lon) for t, lat, lon in fixes])
            cx.executemany("INSERT INTO poll_log VALUES(?)", [(t,) for t in cycles])

    def observed(self, lo=None, hi=None):
        lo = lo if lo is not None else MID + 4 * 3600
        hi = hi if hi is not None else lo + 86400
        with patch.object(H, "COLLECTOR_DB", self.db), patch.object(H, "GTFS_DB", self.gtfs), \
                patch.object(H, "CHUNK", 2), patch.object(H.time, "sleep"):
            return H.observed_rows(DATE, lo, hi)

    def test_archive_and_incremental_matcher_emit_identical_events(self):
        fixes = trace()
        cycles = [f[0] for f in fixes] + [BASE + 900]
        self.insert(fixes, cycles)
        direct = replay(fixes, cycles[1:])
        expected = [(r[7], r[1], "M2", r[2] - (MID + r[5])) for r in direct]
        self.assertEqual(self.observed(), expected)
        self.assertEqual(expected[0][0], BASE + 900)  # delayed next poll, not +60s

    def test_last_poll_has_no_guessed_availability(self):
        fixes = trace()
        self.insert(fixes, [f[0] for f in fixes])
        self.assertEqual(self.observed(), [])
        # A later poll releases the old fix, but cannot backdate it before 08:05.
        self.insert([], [BASE + 900])
        self.assertEqual(self.observed(hi=BASE + 300), [])
        self.assertEqual(self.observed()[0][0], BASE + 900)

    def test_future_gps_and_polls_do_not_change_past_archive_features(self):
        fixes = trace((0, 60, 120, 180, 660, 720, 780),
                      (-200, 0, 200, 300, 200, 0, -200), (80, 80, 80, 80, 0, 0, 0))
        self.insert(fixes[:4], [f[0] for f in fixes[:4]] + [BASE + 240])
        before = self.observed(hi=BASE + 300)
        self.insert(fixes[4:], [f[0] for f in fixes[4:]] + [BASE + 840])
        self.assertEqual(len(before), 1)
        self.assertEqual(before, self.observed(hi=BASE + 300))
        self.assertEqual(before, [r for r in self.observed() if r[0] < BASE + 300])

    def test_previous_service_day_event_released_today_is_retained(self):
        boundary = MID + 4 * 3600
        fixes = [(t - BASE + boundary - 240, lat, lon) for t, lat, lon in trace()]
        self.insert(fixes, [f[0] for f in fixes] + [boundary + 60])
        events = self.observed()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], boundary + 60)

    def test_batch_never_overwrites_existing_publication(self):
        fixes = trace()
        self.insert(fixes, [f[0] for f in fixes])
        with patch.object(R, "ARRIVALS_DB", self.arrivals), patch.object(R, "GTFS_DB", self.gtfs), \
                patch.object(R, "COLLECTOR_DB", self.db), contextlib.redirect_stdout(io.StringIO()):
            cx = R._open_arrivals()
            sentinel = (DATE, "trip", "M2", 2, "A", BASE + 7, BASE + 8, 0,
                        BASE, BASE, BASE + 1000)
            cx.execute("INSERT INTO observed VALUES(?,?,?,?,?,?,?,?,?,?,?)", sentinel)
            cx.commit(); cx.close()
            R.run([DATE], False)
            with sqlite3.connect(self.arrivals) as cx:
                self.assertEqual(cx.execute("SELECT * FROM observed").fetchone(), sentinel)

    def test_retrospective_batch_does_not_invent_t_known(self):
        fixes = trace()
        self.insert(fixes, [f[0] for f in fixes])
        with patch.object(R, "ARRIVALS_DB", self.arrivals), patch.object(R, "GTFS_DB", self.gtfs), \
                patch.object(R, "COLLECTOR_DB", self.db), contextlib.redirect_stdout(io.StringIO()):
            R.run([DATE], False)
        with sqlite3.connect(self.arrivals) as cx:
            self.assertEqual(cx.execute("SELECT t_known FROM observed").fetchall(), [(None,)])


if __name__ == "__main__":
    unittest.main()
