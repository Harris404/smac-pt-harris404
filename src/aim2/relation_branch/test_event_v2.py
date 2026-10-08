"""Causal records, joint quality, feature selection and directed message tests."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aim2.relation_branch import event_features as E, event_gnn as G, feature_selection as F, event_data as D
from aim2.relation_branch.test_relation_overlap import Fixture, latlon, visit


class EventRecordsTests(unittest.TestCase):
    def setUp(self):
        self.f=Fixture()
        self.target=self.f.trip('local',['A','B','C'],[(0,0),(500,0),(1000,0)])
        self.source=self.f.trip('fast',['A','C'],[(0,0),(1000,0)],route='X')
        self.sid=('2026-08-26','source');self.tid=('2026-08-26','target')
        self.state=E.EventState(self.f.archives)

    def ingest(self,t,x,identity=None,vehicle='other',meta=None,visits=(),known=None):
        la,lo=latlon([(x,0)])[0]
        self.state.ingest(t+10 if known is None else known,identity or self.sid,vehicle,'s',meta or self.source,
                          visits,(t,la,lo))

    def observe(self,gps=True):
        self.ingest(100,0,visits=[visit(self.source,0,100,110)])
        if gps:
            for t,x in [(150,250),(200,500),(250,750)]:self.ingest(t,x)
        self.ingest(300,1000,visits=[visit(self.source,1,300,310)])
        self.ingest(305,100,self.tid,'query',self.target)

    def query(self,t=320):return self.state.query(t,self.tid,self.f.snap,self.target,20)

    def test_one_observation_keeps_whole_delay_and_joint_gps_quality(self):
        self.observe();c,t,m,a=self.query()
        self.assertEqual(m.tolist(),[False,False,True]);self.assertEqual(c[-1],1)
        self.assertEqual(t[2,0],100)  # whole source excess, NOT 50 for half the path
        self.assertAlmostEqual(t[2,E.TOKEN_FIELDS.index('source_fraction')],.5,places=5)
        self.assertAlmostEqual(t[2,E.TOKEN_FIELDS.index('gps_pace_s_per_km')],200,places=5)
        self.assertLessEqual(a[2]['known_ts'],320)
        self.assertFalse(any('p50' in n or 'p90' in n for n in E.TOKEN_FIELDS))

    def test_endpoint_only_keeps_evidence_but_no_invented_gps(self):
        self.observe(False);_,t,m,_=self.query()
        self.assertTrue(m[2]);self.assertEqual(t[2,0],100)
        self.assertTrue(np.isnan(t[2,E.TOKEN_FIELDS.index('gps_pace_s_per_km')]))

    def test_future_own_vehicle_and_stale_events_fail_closed(self):
        self.observe()
        with self.assertRaisesRegex(ValueError,'future'):self.query(314)
        self.assertFalse(self.query(1300)[2].any())
        self.ingest(310,100,self.tid,'other',self.target)
        self.assertFalse(self.query()[2].any())
        self.f.snap.available=321
        with self.assertRaisesRegex(ValueError,'Future GTFS'):self.query()

    def test_strict_event_is_not_duplicated_into_other_relations(self):
        self.source=self.f.trip('same',['A','B','C'],[(0,0),(500,0),(1000,0)],route='X')
        self.observe();_,_,mask,_=self.query()
        self.assertEqual(mask.tolist(),[True,False,False])

    def test_future_append_does_not_rewrite_confirmed_event(self):
        self.observe();before=self.query()[1]
        self.ingest(310,900);self.assertTrue(np.array_equal(before,self.query()[1],equal_nan=True))

    def test_selection_is_independent_of_event_delay(self):
        def row(eid,fraction,excess):
            item=SimpleNamespace(snapshot='s',identity=('d',eid),vehicle=eid,end=100,known=110,excess=excess)
            evidence=SimpleNamespace(event=item,index=0,start=50)
            overlap=SimpleNamespace(target_fraction=fraction,source_fraction=fraction)
            return evidence,overlap,0,0,None
        high=row('good',.9,1);low=row('poor',.3,9999)
        self.assertIs(E.choose([low,high],120),high)
        high[0].event.excess=-99999
        self.assertIs(E.choose([high,low],120),high)

    def test_flatten_preserves_each_payload_quality_pair(self):
        self.observe();c,t,m,_=self.query()
        flat=E.flatten(np.array([[8,9]]),c[None],t[None],m[None]);names=E.names(['a','b'])
        self.assertEqual(flat.shape,(1,59))
        self.assertEqual(flat[0,names.index('ev_skip_source_excess_s')],100)
        self.assertAlmostEqual(flat[0,names.index('ev_skip_source_fraction')],.5)
        self.assertTrue(np.isnan(flat[0,names.index('ev_overlap_source_excess_s')]))


class SelectionTests(unittest.TestCase):
    def test_training_only_constants_duplicates_and_missingness(self):
        x=np.array([[1,2,2,np.nan,0],[1,3,3,np.nan,np.nan],[1,4,4,np.nan,0]],float)
        names=['constant','value','duplicate','empty','availability']
        a=F.audit(x,names)
        self.assertEqual(a['kept_names'],['value','availability'])
        self.assertEqual(F.apply(np.array([[7,8,9,10,11.]]),a).tolist(),[[8.,11.]])

    def test_group_permutation_keeps_event_fields_together(self):
        x=np.column_stack([np.arange(30.),np.arange(30.)*2]);seen=[]
        def pred(a):
            seen.append(a.copy());self.assertTrue(np.array_equal(a[:,1],2*a[:,0]))
            return np.column_stack([a[:,0]-1,a[:,0],a[:,0]+1])
        names=['ev_skip_source_excess_s','ev_skip_source_fraction']
        r=F.grouped_permutation(pred,x,x[:,0],names,np.zeros(30),np.zeros(30),np.zeros(30),repeats=2)
        self.assertGreater(r['groups']['event_skip']['mean_increase_s'],0)
        with self.assertRaises(ValueError):F.grouped_permutation(pred,x,x[:,0],names,np.zeros(30),np.zeros(30),np.zeros(30),split='test')

    def test_removed_fields_hidden_from_both_model_interfaces(self):
        names=E.names(['h']);x=np.ones((4,len(names)),np.float32)
        protected=['h']+[f'ev_{r}_present' for r in E.RELATIONS]
        p=dict(names=names,selection=F.audit(x,names,protected))
        flat,_,_,_,tokens=D.model_inputs(p,dict(X=x))
        self.assertEqual(flat.shape[1],4);self.assertTrue(np.isnan(tokens).all())

    def test_drop_refits_are_suggestions_and_keep_validation_separate(self):
        x=np.column_stack([np.arange(10),np.ones(10)]);y=x[:,0].astype(float)
        def fit(cols,tag):return np.column_stack([y-1,y,y+1])
        r=F.drop_refits(fit,x,y,x,y,['h','ev_skip_present'],np.repeat([0,1],5))
        self.assertFalse(r['groups']['event_skip']['candidate_to_remove'])
        with self.assertRaises(ValueError):F.drop_refits(fit,x,y,x,y,['h','ev_skip_present'],np.zeros(10),split='cal')


class MessagePassingTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(13)

    def test_actual_direction_and_disconnected_sources(self):
        layer=G.EventMessagePassing(4,8)
        query=torch.randn(2,4);tokens=torch.randn(2,3,30,requires_grad=True)
        mask=torch.tensor([[True,False,False],[False,False,True]])
        h,edges,w=layer(query,tokens,mask)
        self.assertEqual(edges.tolist(),[[0,5],[6,7]])
        torch.testing.assert_close(w,torch.ones(2))
        changed=tokens.detach().clone();changed[0,1]=999
        torch.testing.assert_close(layer(query,changed,mask)[0],h)
        h[0].sum().backward();self.assertGreater(tokens.grad[0,0].abs().sum(),0)
        self.assertEqual(float(tokens.grad[1].abs().sum()),0)
        empty=layer(query,tokens,torch.zeros_like(mask))
        self.assertEqual(empty[1].shape,(2,0));self.assertEqual(float(empty[0].abs().sum()),0)

    def test_swapping_quality_without_payload_changes_messages_not_marginal_means(self):
        layer=G.EventMessagePassing(4,8);query=torch.randn(1,4)
        t=torch.randn(1,3,30);mask=torch.tensor([[True,True,False]])
        changed=t.clone();changed[:,[0,1],3:15]=t[:,[1,0],3:15]
        torch.testing.assert_close(t[:,:2,:15].mean(1),changed[:,:2,:15].mean(1))
        self.assertFalse(torch.allclose(layer(query,t,mask)[0],layer(query,changed,mask)[0]))

    def test_target_context_can_change_relative_neighbour_weights(self):
        layer=G.EventMessagePassing(4,8)
        query=torch.randn(1,4,requires_grad=True)
        tokens=torch.randn(1,3,30);mask=torch.tensor([[True,True,False]])
        weights=layer(query,tokens,mask)[2]
        weights[0].backward()
        self.assertGreater(float(query.grad.abs().sum()),1e-8)
        changed=layer(query.detach()+3,tokens,mask)[2]
        self.assertFalse(torch.allclose(weights,changed))

    def test_models_output_ordered_quantiles_and_reject_future(self):
        core=np.array([[1,0],[2,1]],np.float32);names=['h','route']
        t=np.ones((2,3,15),np.float32);mask=np.array([[True,False,False],[False,False,False]])
        norm=G.fit_norm(core,names,t,mask);num,cat,tok=G.transform(core,t,mask,norm)
        for mode in ('flat','event'):
            model=G.EventSTGCN(5,norm,mode,channels=8,hidden=8)
            args=[torch.randn(1,5,12,2),torch.tensor([0,1]),torch.from_numpy(num),torch.from_numpy(cat),
                  torch.from_numpy(tok),torch.from_numpy(mask),torch.tensor([[10.,0,0],[0,0,0]]),torch.tensor([20.,20.])]
            q=model(*args);self.assertEqual(q.shape,(2,3));self.assertTrue(torch.all(q[:,0]<=q[:,1]));self.assertTrue(torch.all(q[:,1]<=q[:,2]))
            q.sum().backward();args[-2][0,0]=21
            with self.assertRaisesRegex(ValueError,'Future'):model(*args)

    def test_training_normalisation_and_unknown_category(self):
        core=np.array([[1,3],[2,4]],float);t=np.ones((2,3,15));mask=np.ones((2,3),bool)
        norm=G.fit_norm(core,['x','route'],t,mask);saved=copy.deepcopy(norm)
        num,cat,tok=G.transform(np.array([[999,100]]),t[:1],mask[:1],norm)
        self.assertEqual(cat.tolist(),[[0]]);self.assertEqual(norm,saved);self.assertTrue(np.isfinite(num).all())

    def test_common_backbone_and_head_have_same_seed_initialisation(self):
        norm=G.fit_norm(np.array([[1],[2.]]),['h'],np.ones((2,3,15)),np.ones((2,3),bool))
        torch.manual_seed(0);flat=G.EventSTGCN(5,norm,'flat',8,8)
        torch.manual_seed(0);graph=G.EventSTGCN(5,norm,'event',8,8)
        for name,value in flat.state_dict().items():
            if not name.startswith('events.'):torch.testing.assert_close(value,graph.state_dict()[name])


class NativePipelineTests(unittest.TestCase):
    def test_models_reload_and_feature_screening_work_in_separate_processes(self):
        from aim2 import artifacts as A
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'grids').mkdir();rng=np.random.default_rng(17);n=160
            base=rng.normal(size=(n,2)).astype(np.float32);base[:,1]=np.arange(n)%3
            context=rng.normal(size=(n,9));context[:,0]=1;context[:,1]=0;context[:,6:]=1
            tokens=rng.normal(size=(n,3,15));mask=np.ones((n,3),bool);mask[::7]=False
            x=E.flatten(base,context,tokens,mask);names=E.names(['h','route']);train=np.arange(n)<100
            day=(~train).astype(int);known=np.full((n,3),100.);end=np.full((n,3),90.)
            np.savez_compressed(root/'data.npz',X=x,train=train,y=(base[:,0]*50).astype(np.float32),
                                event_mask=mask,event_known_ts=known,event_end_ts=end,node=np.arange(n)%5,
                                bin=np.full(n,12),day=day,obs_ts=np.full(n,120),hband=np.zeros(n,int),strata=np.zeros(n,int))
            dates=['2026-08-20','2026-08-26'];grids={}
            for date in dates:
                path=root/'grids'/f'{date}.npy';np.save(path,rng.normal(size=(20,5,5)).astype(np.float16))
                grids[date]=A.file_digest(path)
            p=dict(version=E.VERSION,calibration_used=False,test_used=False,data_sha256=A.file_digest(root/'data.npz'),
                   train_n=100,val_n=60,names=names,source=str(root),day_names=dates,grid_files=grids,
                   smoke_only=True,selection=F.audit(x[train],names,[f'ev_{r}_present' for r in E.RELATIONS]))
            D.write(root/'manifest.json',p)
            for mode in ('lgbm','flat','event'):
                command=[sys.executable,'-m','aim2.relation_branch.event_train','--run',str(root),'--model',mode,'--rounds','2','--epochs','1']
                if mode=='lgbm':command+=['--screen']
                proc=subprocess.run(command,text=True,capture_output=True,timeout=60)
                self.assertEqual(proc.returncode,0,proc.stderr)
            from aim2.relation_branch.event_train import reload_validation
            for mode in ('flat','event'):
                output=root/f'stgcn_{mode}_seed0'
                np.testing.assert_array_equal(reload_validation(root,output),np.load(output/'val_raw.npy'))
            tree=D.read(root/'lgbm_seed0'/'result.json')
            self.assertIn('permutation',tree);self.assertIn('drop_refits',tree)
            self.assertEqual(tree['kind'],'smoke only')
            self.assertFalse((root/'calibration.json').exists())
            self.assertFalse((root/'test_design.npz').exists())
            selected=root/'selected';D.select_groups(root,selected,['event_overlap'])
            reduced,data=D.load(selected)
            self.assertFalse(data['event_mask'][:,1].any())
            self.assertTrue(data['event_mask'][:,0].any())
            self.assertFalse(any(n.startswith('ev_overlap_') for n in reduced['selection']['kept_names']))
            self.assertEqual(A.file_digest(selected/'data.npz'),p['data_sha256'])


if __name__=='__main__':unittest.main()
