"""No live archive or real model artifacts are touched by these tests."""
import argparse
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aim2.relation_branch import relation_static as S, relation_features as R, relation_diagnostic as E


def trip(route='R', pattern='p'):
    # Non-consecutive GTFS sequence numbers are deliberately intentional.
    return S.Trip(route, 0, 'shape', pattern,
                  [(10, 'A', -27.5, 153., 0, 0), (20, 'B', -27.5, 153.01, 80, 80),
                   (30, 'C', -27.5, 153.02, 150, 150)], [0, 1])


def visit(seq, arrival, scheduled, known):
    # EventState adds the service-day midnight to schedule values.
    mid = R._midnight_epoch('2026-08-26')
    return seq, {10: 'A', 20: 'B', 30: 'C'}[seq], arrival, arrival, 0, scheduled - mid, scheduled - mid, known, True


def snapshot():
    return SimpleNamespace(available=0, digest='snapshot', registry=SimpleNamespace(lengths=[1000., 1200.]))


class GeometryTests(unittest.TestCase):
    def test_geometry_and_direction_are_both_required(self):
        points = [(-27.5, 153.), (-27.5, 153.01)]
        section = S.shape_sections(points, points)[0]
        registry = S.SegmentRegistry()
        a = registry.add('A', 'B', section)
        self.assertEqual(a, registry.add('A', 'B', section))
        self.assertNotEqual(a, registry.add('B', 'A', S.shape_sections(points[::-1], points[::-1])[0]))
        detour = [points[0], (-27.497, 153.005), points[1]]
        self.assertNotEqual(a, registry.add('A', 'B', S.shape_sections(points, detour)[0]))
        self.assertIsNone(registry.add('A', 'B', None))
        self.assertEqual(S.shape_sections(points, []), [None])

    def test_bad_projection_is_missing_not_straight_line(self):
        self.assertEqual(S.shape_sections([(-27.5, 153), (-27.5, 153.01)],
                                         [(-28, 153), (-28, 153.01)]), [None])

    def test_snapshot_uses_raw_shape_and_stop_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'SEQ_GTFS_20260818T0000.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('routes.txt', 'route_id,route_type\nR-1,3\nX-1,3\n')
                z.writestr('trips.txt', 'trip_id,route_id,direction_id,shape_id\nt1,R-1,0,s\nt2,X-1,1,s\n')
                z.writestr('stops.txt', 'stop_id,stop_lat,stop_lon\nA,-27.5,153\nB,-27.5,153.01\n')
                z.writestr('stop_times.txt', 'trip_id,stop_sequence,stop_id,arrival_time,departure_time\n'
                            't1,10,A,08:00:00,08:00:00\nt1,20,B,08:02:00,08:02:00\n'
                            't2,1,A,08:01:00,08:01:00\nt2,2,B,08:03:00,08:03:00\n')
                z.writestr('shapes.txt', 'shape_id,shape_pt_sequence,shape_pt_lat,shape_pt_lon\ns,1,-27.5,153\ns,2,-27.5,153.01\n')
            os.utime(path, (1787054400, 1787054400))
            known = S.archive_available(path)
            archives = S.Archives(root, root / 'cache', known + 1)
            self.assertIsNone(archives.at(known - 1))
            ss = archives.at(known)
            a, b = ss.trip('t1'), ss.trip('t2')
            self.assertEqual(a.segments, b.segments)  # direction 0/1 is NOT a global bearing
            self.assertEqual(a.pattern, b.pattern)
            self.assertEqual(a.direction, 0); self.assertEqual(b.direction, 1)
            self.assertIsNone(ss.trip('future-only'))
            self.assertGreater(ss.registry.lengths[a.segments[0]], 900)
            archives.close()

    def test_future_archive_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / 'SEQ_GTFS_20260902T0000.zip'; p.touch()
            archives = S.Archives(root, root / 'cache', S.archive_available(p) - 1)
            self.assertEqual(archives.paths, [])
            self.assertIsNone(archives.at(0))


class IdentityTests(unittest.TestCase):
    def test_static_trip_must_match_query_stop_and_route(self):
        self.assertTrue(R.aligned_trip(trip(), 20, 'B', 'R'))
        self.assertFalse(R.aligned_trip(trip(), 20, 'changed-stop', 'R'))
        self.assertFalse(R.aligned_trip(trip(), 20, 'B', 'different-route'))

    def data(self):
        return {'days': ['2026-08-26'], 'obs_ts': np.array([100, 100]), 'route': np.array([0, 0]),
                'node': np.array([0, 0]), 'seq': np.array([260, 260]), 'h': np.array([300, 300]),
                'delay': np.array([-99999, -99999]), 'y': np.array([1, 999])}

    def test_duplicate_rows_unique_trip_and_label_invariance(self):
        d = self.data()
        raw = [(1, 100, 't', 'R-ver', '20260826', 'A', 260, 400, None)]
        ids, info = R.match_identities(d, ['A'], ['R'], [raw])
        self.assertEqual(ids, [('2026-08-26', 't')] * 2)
        self.assertEqual(info['unique_match_n'], 2)
        digest = R.source_fingerprint(d, np.array([10, 11]))
        d['y'][:] = -999
        self.assertEqual(R.source_fingerprint(d, np.array([10, 11])), digest)
        self.assertEqual(R.match_identities(d, ['A'], ['R'], [raw])[0], ids)

    def test_collision_fails_closed_and_route_is_part_of_key(self):
        raw = [(1, 100, 't1', 'R-ver', '20260826', 'A', 260, 400, None),
               (2, 100, 't2', 'R-ver', '20260826', 'A', 260, 400, None)]
        ids, info = R.match_identities(self.data(), ['A'], ['R'], [raw])
        self.assertEqual(ids, [None, None]); self.assertEqual(info['ambiguous_n'], 2)
        self.assertEqual(R.match_identities(self.data(), ['A'], ['X'], [raw])[1]['unmatched_n'], 2)

    def test_archive_pagination_keeps_all_timestamp_ties(self):
        with sqlite3.connect(':memory:') as cx:
            cx.executescript('CREATE TABLE vpos(obs_ts INT, trip_id TEXT); CREATE INDEX ix_vpos_ts ON vpos(obs_ts);')
            rows = [(100, 'a')] * 20001 + [(101, 'b')] * 3 + [(102, 'c')]
            cx.executemany('INSERT INTO vpos VALUES(?,?)', rows)
            with patch.object(R.time, 'sleep'):
                actual = [r for part in R.raw_chunks(cx, 'vpos', 'obs_ts,trip_id', 100, 102, False) for r in part]
            self.assertEqual(len(actual), 20004)
            self.assertEqual(len({r[0] for r in actual}), len(actual))


class EventTests(unittest.TestCase):
    def setUp(self):
        self.source = ('2026-08-26', 'source')
        self.target = ('2026-08-26', 'target')
        self.meta, self.snap = trip(), snapshot()
        self.state = R.EventState()

    def ingest(self, known, identity, vehicle, events, meta=None):
        self.state.ingest(known, identity, vehicle, 'snapshot', meta or self.meta, events)

    def populate(self):
        self.ingest(110, self.source, 'bus1', [visit(20, 100, 80, 110)], trip('X', 'other'))
        self.ingest(210, self.target, 'bus2', [])

    def test_wait_for_confirmation_and_exact_boundary(self):
        self.populate()
        before, _ = self.state.features(219, self.target, self.snap, self.meta, 30)
        self.assertEqual(before['rel_5m_n'], 0)
        self.ingest(220, self.source, 'bus1', [visit(30, 200, 150, 220)], trip('X', 'other'))
        after, known = self.state.features(220, self.target, self.snap, self.meta, 30)
        self.assertEqual(after['rel_5m_n'], 1)
        self.assertEqual(after['rel_5m_excess_p50_s'], 30)
        self.assertEqual(after['rel_5m_cross_route_n'], 1)
        self.assertEqual(after['rel_5m_same_route_fraction'], 0)
        self.assertEqual(after['rel_5m_common_path_m_mean'], 2200)
        self.assertLessEqual(known, 220)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            self.state.features(219, self.target, self.snap, self.meta, 30)

    def test_excludes_same_vehicle_across_trips_and_missing_vehicle(self):
        self.populate()
        self.ingest(220, self.source, 'bus1', [visit(30, 200, 150, 220)])
        self.ingest(221, self.target, 'bus1', [])
        out, _ = self.state.features(221, self.target, self.snap, self.meta, 30)
        self.assertEqual(out['rel_5m_n'], 0)
        missing, _ = self.state.features(221, ('2026-08-26', 'unknown'), self.snap, self.meta, 30)
        self.assertTrue(np.isnan(missing['rel_5m_n']))

    def test_old_measurement_released_late_is_not_fresh(self):
        self.populate()
        self.ingest(1500, self.source, 'bus1', [visit(30, 200, 150, 1500)])
        out, _ = self.state.features(1500, self.target, self.snap, self.meta, 30)
        self.assertEqual(out['rel_15m_n'], 0)

    def test_own_delta_requires_adjacent_upstream_stops_and_no_target(self):
        self.ingest(110, self.target, 'bus2', [visit(10, 100, 90, 110)])
        self.ingest(220, self.target, 'bus2', [visit(20, 200, 195, 220)])
        out, _ = self.state.features(220, self.target, self.snap, self.meta, 30)
        self.assertEqual(out['own_up_n'], 2)
        self.assertEqual(out['own_dev_delta_s'], -5)
        self.assertEqual(out['own_recovery_s'], 5)
        out, _ = self.state.features(220, self.target, self.snap, self.meta, 20)
        self.assertEqual(out['own_up_n'], 1)
        self.assertTrue(np.isnan(out['own_dev_delta_s']))

    def test_missing_static_and_future_static_fail_closed(self):
        out, known = self.state.features(100, None, None, None, 30)
        self.assertEqual(out['rel_static_known'], 0); self.assertTrue(np.isnan(known))
        self.snap.available = 101
        with self.assertRaisesRegex(ValueError, 'Future GTFS'):
            self.state.features(100, self.target, self.snap, self.meta, 30)


class ArchiveReplayTests(unittest.TestCase):
    def test_next_poll_release_and_future_prefix_invariance(self):
        mid = R._midnight_epoch('2026-08-26'); base = mid + 8 * 3600
        stop = (10, 'A', -27.5, 153., 8 * 3600, 8 * 3600)
        meta = S.Trip('R', 0, 's', 'p', [stop], [])
        snap = SimpleNamespace(digest='s', trip=lambda t: meta)
        archives = SimpleNamespace(at=lambda t: snap)
        kx = 111320 * np.cos(np.radians(-27.5))
        with sqlite3.connect(':memory:') as cx:
            cx.executescript('CREATE TABLE vpos(obs_ts INT,trip_id TEXT,vehicle_id TEXT,lat REAL,lon REAL);'
                             'CREATE INDEX ix_vpos_ts ON vpos(obs_ts); CREATE TABLE poll_log(obs_ts INT);')
            fixes = [(base + t, 'trip', 'bus', -27.5, 153 + x / kx)
                     for t, x in zip((0, 60, 120, 180), (-200, 0, 200, 300))]
            cx.executemany('INSERT INTO vpos VALUES(?,?,?,?,?)', fixes)
            cx.executemany('INSERT INTO poll_log VALUES(?)', [(base + t,) for t in (0, 60, 120, 180, 600)])
            with patch.object(R.time, 'sleep'):
                early = list(R.replay_updates(cx, archives, base, base + 599, False))
                confirmed = list(R.replay_updates(cx, archives, base, base + 600, False))
            self.assertFalse(any(row[-1] for row in early))
            visits = [v for row in confirmed for v in row[-1]]
            self.assertEqual(len(visits), 1)
            self.assertEqual(visits[0][7], base + 600)
            cx.executemany('INSERT INTO vpos VALUES(?,?,?,?,?)',
                           [(base + t, 'trip', 'bus', -27.5, 153 + x / kx)
                            for t, x in zip((660, 720, 780), (200, 0, -200))])
            cx.executemany('INSERT INTO poll_log VALUES(?)', [(base + t,) for t in (660, 720, 780, 840)])
            with patch.object(R.time, 'sleep'):
                full = list(R.replay_updates(cx, archives, base, base + 840, False))
            self.assertEqual([r for r in full if r[0] <= base + 600], confirmed)

    def test_no_interpolation_across_long_gps_outage(self):
        mid = R._midnight_epoch('2026-08-26'); base = mid + 8 * 3600
        meta = S.Trip('R', 0, 's', 'p', [(10, 'A', -27.5, 153., 8 * 3600, 8 * 3600)], [])
        archives = SimpleNamespace(at=lambda t: SimpleNamespace(digest='s', trip=lambda trip_id: meta))
        kx = 111320 * np.cos(np.radians(-27.5))
        with sqlite3.connect(':memory:') as cx:
            cx.executescript('CREATE TABLE vpos(obs_ts INT,trip_id TEXT,vehicle_id TEXT,lat REAL,lon REAL);'
                             'CREATE INDEX ix_vpos_ts ON vpos(obs_ts); CREATE TABLE poll_log(obs_ts INT);')
            cx.executemany('INSERT INTO vpos VALUES(?,?,?,?,?)',
                           [(base+t, 'trip', 'bus', -27.5, 153+x/kx) for t,x in ((0,-200),(600,200),(660,400))])
            cx.executemany('INSERT INTO poll_log VALUES(?)', [(base+t,) for t in (0,60,600,660,720)])
            with patch.object(R.time, 'sleep'):
                updates = list(R.replay_updates(cx, archives, base, base + 720, False))
            self.assertFalse(any(row[-1] for row in updates))


class ExperimentTests(unittest.TestCase):
    def test_categories_are_training_only(self):
        values, mapping = E.encode_ids(np.array(['a', '', 'future']), np.array([True, True, False]))
        self.assertEqual(mapping, {'a': 0}); self.assertTrue(np.isnan(values[-1]))

    def test_real_lightgbm_small_three_arm_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); rng = np.random.default_rng(3); n = 600
            names = ['h', 'route', 'hband', 'dow'] + list(R.FIELDS) + ['rel_shape', 'rel_pattern']
            x = rng.normal(size=(n, len(names))).astype(np.float32)
            for name in ('route', 'hband', 'dow', 'rel_direction', 'rel_shape', 'rel_pattern'):
                x[:, names.index(name)] = 0
            train = np.arange(n) < 450
            np.savez_compressed(root / 'design.npz', X=x, train=train, y=x[:, 0] * 50,
                strata=np.zeros(n, int), hband=np.zeros(n, int), day=(~train).astype(int),
                source_row=np.arange(n), trip_identity=np.array([f't{i // 3}' for i in range(n)]))
            protocol = {'test_used': False, 'calibration_used': False, 'feature_names': names,
                        'baseline_names': names[:4], 'days': {'train': ['2026-08-25'], 'val': ['2026-08-26']},
                        'config': {'threads': 1, 'seeds': [0], 'rounds': 3, 'patience': 2},
                        'design_sha256': E.A.file_digest(root / 'design.npz')}
            (root / 'protocol.json').write_text(json.dumps(protocol))
            # Torch and LightGBM ship different OpenMP runtimes on this Mac.
            # Isolate the native integration test; never enable unsafe duplicate-lib flags.
            script = '''
import json, sys
from pathlib import Path
from unittest.mock import patch
from aim2.relation_branch import relation_diagnostic as E
root = Path(sys.argv[1])
with patch.object(E.D, 'load_days', side_effect=AssertionError('no additional labels')), patch.object(E.D, 'split_days', side_effect=AssertionError('frozen dates')):
    E.fit(root, json.loads((root / 'protocol.json').read_text()))
'''
            subprocess.run([sys.executable, '-c', script, str(root)], check=True, capture_output=True, text=True, timeout=60)
            result = json.loads((root / 'results.json').read_text())
            self.assertEqual(set(result['reports']), set(E.VARIANTS))
            self.assertEqual(result['reports']['baseline'][0]['n_features'], 4)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['validation_n'], 150)
            self.assertTrue((root / 'validation_predictions.npz').exists())


if __name__ == '__main__':
    unittest.main()
