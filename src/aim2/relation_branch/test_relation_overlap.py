"""Synthetic geometry, causal replay, and expanded-arm regression tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aim2.relation_branch import relation_overlap as O, relation_features as R, relation_static as S, relation_diagnostic as E


def latlon(points):
    points = np.asarray(points, float)
    return np.column_stack((-27.5 + points[:, 1] / 110540,
                            153 + points[:, 0] / (111320 * np.cos(np.radians(-27.5)))))


class Fixture:
    def __init__(self):
        self.snap = SimpleNamespace(available=0, digest='s', registry=S.SegmentRegistry(), shapes={})
        self.archives = SimpleNamespace(at=lambda t: self.snap)

    def trip(self, pattern, ids, points, path=None, route='R'):
        coords = latlon(points)
        shape = latlon(path if path is not None else points)
        self.snap.shapes[pattern] = shape
        sections = S.shape_sections(coords, shape)
        segments = [self.snap.registry.add(a, b, section) for a, b, section in zip(ids, ids[1:], sections)]
        stops = [(10*(i+1), sid, *coord, i*100, i*100) for i, (sid, coord) in enumerate(zip(ids, coords))]
        return S.Trip(route, 0, pattern, pattern, stops, segments)


def visit(meta, index, actual, known):
    seq, sid, _, _, sa, sd = meta.stops[index]
    mid = R._midnight_epoch('2026-08-26')
    return seq, sid, actual, actual, 0, sa-mid, sd-mid, known, True


class OverlapGeometryTests(unittest.TestCase):
    def test_partial_merge_different_endpoints(self):
        target = O.Line.make([(0, 0), (1000, 0)])
        source = O.Line.make([(0, 400), (400, 0), (1000, 0)])
        r = O.directed_overlap(target, source)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.length, 600, delta=20)
        self.assertAlmostEqual(r.target_fraction, .6, delta=.02)
        self.assertAlmostEqual(r.target_end_distance, 0, delta=20)
        self.assertLess(r.source_fraction, 1)

    def test_reverse_crossing_far_parallel_and_short_are_excluded(self):
        target = O.Line.make([(0, 0), (1000, 0)])
        for points in ([(1000,0),(0,0)], [(500,-500),(500,500)], [(0,40),(1000,40)],
                       [(300,0),(350,0)]):
            self.assertIsNone(O.directed_overlap(target, O.Line.make(points)))

    def test_disjoint_matches_are_not_added_together(self):
        target = O.Line.make([(0,0),(1000,0)])
        source = O.Line.make([(0,0),(50,0),(100,100),(300,100),(350,0),(400,0),(450,100)])
        self.assertIsNone(O.directed_overlap(target, source))

    def test_overlap_far_from_target_retains_remaining_distance(self):
        r = O.directed_overlap(O.Line.make([(0,0),(1000,0)]), O.Line.make([(0,0),(400,0)]))
        self.assertAlmostEqual(r.target_end_distance, 600, delta=20)

    def test_express_is_relative_stop_omission_not_direction_id(self):
        f = Fixture()
        target = f.trip('local', ['A','B','C'], [(0,0),(500,0),(1000,0)])
        source = f.trip('fast', ['A','C'], [(0,0),(1000,0)], route='X')
        source.direction = 1
        g = O.Geometry(f.snap); g.register(target); g.register(source)
        overlap, forward, reverse = g.relation(('local', 0), ('fast', 0))
        self.assertEqual((forward, reverse), (1, 0))
        self.assertAlmostEqual(overlap.source_fraction, .5, places=6)
        self.assertIn(('fast', 0), g.candidates(g.lines[('local', 0)][0]))

    def test_source_local_target_express_is_also_marked(self):
        f = Fixture()
        local = f.trip('local', ['A','B','C'], [(0,0),(500,0),(1000,0)])
        fast = f.trip('fast', ['A','C'], [(0,0),(1000,0)])
        g = O.Geometry(f.snap); g.register(local); g.register(fast)
        _, forward, reverse = g.relation(('fast', 0), ('local', 0))
        self.assertEqual((forward, reverse), (0, 1))

    def test_keeps_shape_bends_and_missing_geometry(self):
        f = Fixture()
        path = [(0,0),(50,100),(100,0),(200,0)]
        meta = f.trip('bend', ['A','B'], [(0,0),(200,0)], path)
        detailed = O.detailed_sections(meta, f.snap.shapes['bend'])[0]
        np.testing.assert_allclose(detailed.points, path, atol=1e-6)
        self.assertEqual(O.detailed_sections(meta, []), [None])


class GPSTests(unittest.TestCase):
    def setUp(self):
        self.line = O.Line.make([(0,0),(1000,0)])
        self.trace = [(0,0,0,10), (50,250,0,60), (100,500,0,110),
                      (150,750,0,160), (200,1000,0,210)]

    def test_actual_duration_and_known_time_not_allocated_residual(self):
        out = O.gps_subsegment(self.trace, self.line, 250, 750)
        self.assertEqual(out['duration'], 100)
        self.assertEqual(out['end'], 150)
        self.assertEqual(out['known'], 160)
        self.assertEqual(out['pace'], 200)
        self.assertNotIn('excess', out)

    def test_long_gap_or_insufficient_prefix_is_missing(self):
        self.assertIsNone(O.gps_subsegment([self.trace[0], self.trace[-1]], self.line, 250, 750))
        self.assertIsNone(O.gps_subsegment(self.trace[:3], self.line, 250, 750))
        self.assertIsNone(O.gps_subsegment([], self.line, 250, 750))

    def test_outlier_reverse_and_excess_speed_fail_closed(self):
        for rows in ([(0,0,0,10),(10,1000,0,20)],
                     [(0,0,0,10),(50,500,100,60),(100,1000,0,110)],
                     [(0,0,0,10),(50,600,0,60),(100,400,0,110),(150,1000,0,160)]):
            self.assertIsNone(O.gps_subsegment(rows, self.line, 250, 750))

    def test_future_append_does_not_rewrite_first_crossing(self):
        first = O.gps_subsegment(self.trace, self.line, 250, 750)
        later = self.trace + [(250,750,0,260),(300,250,0,310),(350,1000,0,360)]
        self.assertEqual(first, O.gps_subsegment(later, self.line, 250, 750))

    def test_loop_ambiguity_and_invalid_availability_are_missing(self):
        loop = O.Line.make([(0,0),(1000,0),(1000,100),(0,100),(0,0),(1000,0)])
        self.assertIsNone(O.gps_subsegment(self.trace, loop, 250, 750))
        self.assertIsNone(O.gps_subsegment([(0,0,0,-1),(50,1000,0,60)], self.line, 250, 750))


class ExpandedEventTests(unittest.TestCase):
    def setUp(self):
        self.f = Fixture()
        self.target = self.f.trip('local', ['A','B','C'], [(0,0),(500,0),(1000,0)])
        self.source = self.f.trip('fast', ['A','C'], [(0,0),(1000,0)], route='X')
        self.sid, self.tid = ('2026-08-26','source'), ('2026-08-26','target')
        self.state = O.ExpandedEventState(self.f.archives)
        self.strict = R.EventState()

    def ingest(self, timestamp, x, identity=None, vehicle='other', meta=None, visits=(), known=None):
        meta = meta or self.source; identity = identity or self.sid
        known = timestamp+10 if known is None else known
        la, lo = latlon([(x,0)])[0]
        args = known, identity, vehicle, 's', meta, visits
        self.strict.ingest(*args)
        self.state.ingest(*args, (timestamp,la,lo))

    def source_events(self, continuous=True):
        self.ingest(100, 0, visits=[visit(self.source,0,100,110)])
        if continuous:
            for t, x in ((150,250),(200,500),(250,750)):
                self.ingest(t,x)
        self.ingest(300,1000,visits=[visit(self.source,1,300,310)])
        self.ingest(305,100,identity=self.tid,vehicle='query',meta=self.target)

    def features(self, timestamp=320):
        return self.state.features(timestamp,self.tid,self.f.snap,self.target,20)

    def test_express_uses_whole_source_excess_and_separate_gps_duration(self):
        self.source_events()
        out, known = self.features()
        self.assertEqual(out['rel_15m_n'],0)
        self.assertEqual(out['overlap_15m_n'],0)
        self.assertEqual(out['skip_15m_n'],1)
        self.assertEqual(out['skip_15m_source_excess_p50_s'],100)  # not apportioned to 50!
        self.assertEqual(out['skip_15m_source_skips_target_stops_mean'],1)
        self.assertEqual(out['skip_15m_gps_subsegment_n'],1)
        self.assertAlmostEqual(out['skip_15m_gps_duration_p50_s'],100, places=5)
        self.assertLessEqual(known,320)
        baseline, _ = self.strict.features(320,self.tid,self.f.snap,self.target,20)
        np.testing.assert_equal([out[k] for k in R.FIELDS], [baseline[k] for k in R.FIELDS])

    def test_endpoint_only_falls_back_without_fake_subsegment(self):
        self.source_events(continuous=False)
        out, _ = self.features()
        self.assertEqual(out['skip_15m_n'],1)
        self.assertEqual(out['skip_15m_gps_subsegment_n'],0)
        self.assertTrue(np.isnan(out['skip_15m_gps_duration_p50_s']))
        self.assertEqual(out['skip_15m_source_excess_p50_s'],100)

    def test_partial_merge_uses_partial_channel(self):
        self.target = self.f.trip('target2',['A','B'],[(0,0),(1000,0)])
        self.source = self.f.trip('merge',['D','B'],[(0,200),(1000,0)],[(0,200),(400,0),(1000,0)])
        self.source_events(continuous=False)
        out, _ = self.features()
        self.assertEqual(out['overlap_15m_n'],1)
        self.assertEqual(out['skip_15m_n'],0)
        self.assertGreater(out['overlap_15m_overlap_m_mean'],550)

    def test_excludes_own_vehicle_and_unknown_identity(self):
        self.source_events()
        self.ingest(310,100,identity=self.tid,vehicle='other',meta=self.target)
        self.assertEqual(self.features()[0]['skip_15m_n'],0)
        out, _ = self.state.features(320,('2026-08-26','missing'),self.f.snap,self.target,20)
        self.assertTrue(np.isnan(out['skip_15m_n']))

    def test_no_future_confirmation_and_no_stale_measurements(self):
        self.ingest(100,0,visits=[visit(self.source,0,100,110)])
        self.ingest(150,100,identity=self.tid,vehicle='query',meta=self.target)
        self.assertEqual(self.features(200)[0]['skip_15m_n'],0)
        self.ingest(300,1000,visits=[visit(self.source,1,300,1500)],known=1500)
        self.assertEqual(self.features(1500)[0]['skip_15m_n'],0)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            self.features(1499)

    def test_no_duplicate_strict_event_in_expanded_channel(self):
        self.source = self.f.trip('same',['A','B','C'],[(0,0),(500,0),(1000,0)],route='X')
        self.source_events()
        out, _ = self.features()
        self.assertEqual(out['rel_15m_n'],1)
        self.assertEqual(out['skip_15m_n']+out['overlap_15m_n'],0)


class ExpandedExperimentTests(unittest.TestCase):
    def test_schema_is_additive_and_strict_control_does_not_receive_extra_columns(self):
        names = ['h'] + list(R.FIELDS) + ['rel_shape','rel_pattern'] + list(O.FIELDS)
        strict = E.variant_columns('relations',names,['h'])
        partial = E.variant_columns('overlap',names,['h'])
        full = E.variant_columns('overlap_skip',names,['h'])
        self.assertEqual(len(partial)-len(strict),len(O.PARTIAL_FIELDS))
        self.assertEqual(len(full)-len(partial),len(O.SKIP_FIELDS))
        self.assertFalse(set(names[i] for i in strict) & set(O.FIELDS))
        with self.assertRaises(ValueError):
            E.variant_columns('overlap',names[:-len(O.FIELDS)],['h'])

    def test_native_five_arm_smoke_uses_frozen_inputs_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); n=600
            names = ['h']+list(R.FIELDS)+['rel_shape','rel_pattern']+list(O.FIELDS)
            x = np.random.default_rng(0).normal(size=(n,len(names))).astype(np.float32)
            for k in ('rel_direction','rel_shape','rel_pattern'):
                x[:,names.index(k)]=0
            train = np.arange(n)<450
            np.savez_compressed(root/'design.npz',X=x,train=train,y=x[:,0]*20,
                                strata=np.zeros(n,int),hband=np.zeros(n,int),day=(~train).astype(int),
                                trip_identity=np.array([f't{i//3}' for i in range(n)]))
            protocol = dict(test_used=False,calibration_used=False,feature_names=names,baseline_names=['h'],
                            variants=list(E.EXPANDED_VARIANTS),days={'train':['2026-08-25'],'val':['2026-08-26']},
                            config=dict(threads=1,seeds=[0],rounds=2,patience=1),
                            design_sha256=E.A.file_digest(root/'design.npz'))
            (root/'protocol.json').write_text(json.dumps(protocol))
            script = '''
import json,sys
from pathlib import Path
from unittest.mock import patch
from aim2.relation_branch import relation_diagnostic as E
root=Path(sys.argv[1])
with patch.object(E.D,'load_days',side_effect=AssertionError('no additional labels')):
    E.fit(root,json.loads((root/'protocol.json').read_text()))
'''
            subprocess.run([sys.executable,'-c',script,str(root)],check=True,capture_output=True,text=True,timeout=60)
            result=json.loads((root/'results.json').read_text())
            self.assertEqual(set(result['reports']),set(E.EXPANDED_VARIANTS))
            self.assertEqual(result['reports']['overlap_skip'][0]['n_features'],len(names))
            self.assertIn('overlap_skip_minus_relations',result['paired_gains_positive_is_better'])
            self.assertIn('newly_covered',result['reports']['overlap_skip'][0])


if __name__ == '__main__':
    unittest.main()
