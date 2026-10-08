import copy
import unittest
from types import SimpleNamespace

import numpy as np

from aim2.relation_branch import event_expanded as X, event_features as E
from aim2.relation_branch.test_relation_overlap import Fixture, latlon, visit


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        self.f=Fixture();self.target=self.f.trip('local',['A','B','C'],[(0,0),(500,0),(1000,0)])
        self.source=self.f.trip('fast',['A','C'],[(0,0),(1000,0)],route='X')
        self.state=X.State(self.f.archives);self.tid=('2026-08-26','target')

    def ingest(self,t,x,identity,vehicle,meta,visits=()):
        la,lo=latlon([(x,0)])[0]
        self.state.ingest(t+10,identity,vehicle,'s',meta,visits,(t,la,lo))

    def observe(self,progress=True):
        for name,vehicle in [('a','v1'),('b','v2'),('c','v1')]:
            self.ingest(100,0,('2026-08-26',name),vehicle,self.source,[visit(self.source,0,100,110)])
        for name,vehicle in [('a','v1'),('b','v2'),('c','v1')]:
            self.ingest(300,1000,('2026-08-26',name),vehicle,self.source,[visit(self.source,1,300,310)])
        self.ingest(305,100,self.tid,'query',self.target,[visit(self.target,0,305,315)] if progress else [])

    def test_two_vehicles_and_physical_event_dedup(self):
        self.observe();a,r,status=self.state.query(320,self.tid,self.f.snap,self.target,30)
        self.assertEqual(a[1].sum(),2);self.assertEqual(r[1].sum(),2)
        for result in (a,r):
            rows=[v for v in result[2] if v]
            self.assertEqual(len({v['source_vehicle'] for v in rows}),2)
            self.assertEqual(len({v['event_id'] for v in rows}),2)
            self.assertTrue(all(v['target_section']=='local:1' for v in rows))
            self.assertTrue(np.all(result[0][result[1],0]==100)) # no distance allocation
        self.assertEqual(status['remaining_sections'],2)

    def test_unconfirmed_upstream_evidence_and_order(self):
        self.source=self.f.trip('up',['A','B'],[(0,0),(500,0)],route='X')
        self.observe();a,r,status=self.state.query(320,self.tid,self.f.snap,self.target,30)
        self.assertFalse(a[1].any());self.assertTrue(r[1][0])
        row=r[0][0]
        self.assertEqual(row[X.TOKEN_FIELDS.index('sections_before_target')],1)
        self.assertAlmostEqual(row[X.TOKEN_FIELDS.index('section_end_to_target_m')],500,places=3)
        self.assertEqual(r[2][0]['target_section'],'local:0')
        self.assertLessEqual(r[2][0]['known_ts'],320)

    def test_unknown_progress_falls_back_without_future_fill(self):
        self.observe(False);a,r,status=self.state.query(320,self.tid,self.f.snap,self.target,30)
        self.assertEqual(status['progress_status'],0)
        np.testing.assert_array_equal(a[0],r[0])
        self.ingest(330,1000,self.tid,'query',self.target,[visit(self.target,2,330,340)])
        a,r,status=self.state.query(350,self.tid,self.f.snap,self.target,30)
        self.assertEqual(status['progress_status'],2);np.testing.assert_array_equal(a[0],r[0])
        with self.assertRaisesRegex(ValueError,'future'):self.state.query(320,self.tid,self.f.snap,self.target,30)

    def test_missing_path_geometry_falls_back(self):
        self.observe();geometry=self.state.geometry['s'];geometry.register(self.target)
        del geometry.lines[('local',0)]
        for values in geometry.grid.values():values.discard(('local',0))
        a,r,status=self.state.query(320,self.tid,self.f.snap,self.target,30)
        self.assertEqual(status['progress_status'],3);np.testing.assert_array_equal(a[0],r[0])

    def test_top_one_is_nested_and_never_exposes_second_record(self):
        ev=dict(approach2_tokens=np.ones((2,6,len(X.TOKEN_FIELDS))),approach2_mask=np.ones((2,6),bool),
                approach2_known_ts=np.ones((2,6)))
        before=copy.deepcopy(ev);t,m,k=X.arm_inputs(ev,'approach1')
        self.assertFalse(m[:,1::2].any());self.assertTrue(np.isnan(t[:,1::2]).all());self.assertTrue(np.isnan(k[:,1::2]).all())
        for key in ev:np.testing.assert_array_equal(ev[key],before[key])

    def test_selection_ignores_delay(self):
        def row(name,fraction,excess):
            e=SimpleNamespace(event=SimpleNamespace(snapshot='s',identity=('d',name),vehicle=name,end=100,known=110,excess=excess),index=0,start=50)
            return e,SimpleNamespace(target_fraction=fraction,source_fraction=fraction),0,0,0
        rows=[(0,row('a',.9,999)),(0,row('b',.5,-999)),(0,row('c',.1,0))]
        self.assertEqual([E.event_id(v[0]) for v in X.select(rows,120,1)[0]], [E.event_id(v[1][0]) for v in rows[:2]])
        rows[2][1][0].event.excess=999999
        self.assertEqual(len(X.select(rows,120,1)[0]),2)
        self.assertEqual(X.select(rows,120,1)[0][1][0].event.vehicle,'b')


if __name__=='__main__':unittest.main()
