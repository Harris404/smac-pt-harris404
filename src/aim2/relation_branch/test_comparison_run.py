"""Small native end-to-end run; held-out files do not exist until models freeze."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aim2 import artifacts as A
from aim2.relation_branch import relation_features as R, relation_overlap as O, relation_diagnostic as E


class ComparisonIntegrationTest(unittest.TestCase):
    def test_native_models_calibration_and_test_staging(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'grids').mkdir()
            rng=np.random.default_rng(5);n=600;N=20
            names=['h','route','hband','dow','sod']+list(R.FIELDS+O.FIELDS)+['rel_shape','rel_pattern']
            x=rng.normal(size=(n,len(names))).astype(np.float32)
            for name in ('route','hband','dow','rel_direction','rel_shape','rel_pattern'):x[:,names.index(name)]=0
            train=np.arange(n)<450
            arrays=dict(y=x[:,0]*10,node=np.arange(n)%N,route=np.zeros(n,int),hband=np.zeros(n,int),
                        dow=np.zeros(n,int),sod=np.full(n,4000),strata=np.arange(n)%3,
                        day=(~train).astype(int),bin=np.full(n,14),h=np.full(n,100),
                        obs_ts=np.arange(n)+4000,source_row=np.arange(n),
                        trip_identity=np.array([f't{i//3}' for i in range(n)]))
            np.savez_compressed(root/'design.npz',X=x,train=train,**arrays)
            digest=A.file_digest(root/'design.npz')
            days=dict(train=['2026-08-25'],val=['2026-08-26'],cal=['2026-08-28'],test=['2026-08-30'])
            p=dict(test_used=False,calibration_used=False,feature_names=names,baseline_names=names[:5],
                   variants=list(E.EXPANDED_VARIANTS),days={k:days[k] for k in ('train','val')},
                   config=dict(threads=1,seeds=[0],rounds=2,patience=1),design_sha256=digest)
            (root/'protocol.json').write_text(json.dumps(p))
            cp=dict(days=days,seeds=[0],lightgbm_variants=list(E.EXPANDED_VARIANTS),
                    neural_arms=['strict_nograph','strict_graph','expanded_nograph','expanded_graph'],
                    neural_config=dict(P=12,channels=8,bottleneck=4,batch=2,lr=.001,epochs=2,patience=1,threads=1,k_hops=1),
                    source_design_sha256=digest,implementation={})
            (root/'comparison_protocol.json').write_text(json.dumps(cp))
            np.savez_compressed(root/'context.npz',strata=np.arange(N)%3,
                                graph_route_directed=np.array([[i,i+1] for i in range(N-1)]),
                                graph_spatial=np.empty((0,2),int),graph_transfer=np.empty((0,2),int))
            hashes={}
            for day in days['train']+days['val']:
                grid=rng.normal(size=(30,N,5)).astype(np.float16);grid[:,:,3]=(grid[:,:,3]>0).astype(np.float16)
                path=root/'grids'/f'{day}.npy';np.save(path,grid);hashes[day]=A.file_digest(path)
            (root/'context.json').write_text(json.dumps(dict(route_ids=['R'],grid_files=hashes)))
            # Preparation of future files is substituted, not training/inference/calibration.
            script='''
import sys,json,numpy as np
from pathlib import Path
from unittest.mock import patch
from aim2 import artifacts as A
from aim2.relation_branch import comparison_run as C
root=Path(sys.argv[1])
def held(root,split):
    assert (root/'frozen_models.json').exists()
    if split=='test': assert (root/'calibration.json').exists()
    else: assert not (root/'test_design.npz').exists()
    with np.load(root/'design.npz') as z:
        d={k:z[k][-90:].copy() for k in z.files if k!='train'}
    d['day'][:]=2 if split=='cal' else 3
    day='2026-08-28' if split=='cal' else '2026-08-30'
    d['y']+=20
    np.savez_compressed(root/f'{split}_design.npz',**d)
    grid=np.load(root/'grids'/'2026-08-26.npy');np.save(root/'grids'/f'{day}.npy',grid)
    info=dict(design_sha256=A.file_digest(root/f'{split}_design.npz'),
        grid_files={day:A.file_digest(root/'grids'/f'{day}.npy')})
    if split=='test':info['calibration_sha256']=A.file_digest(root/'calibration.json')
    C.save(root/f'{split}_design.json',info)
with patch.object(C.F,'held_split',side_effect=held):
    sys.argv=['comparison_run','--run',str(root)]
    C.main()
'''
            result=subprocess.run([sys.executable,'-c',script,str(root)],capture_output=True,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stdout[-5000:]+'\n'+result.stderr[-5000:])
            report=json.loads((root/'comparison_results.json').read_text())
            self.assertEqual(report['status'],'complete');self.assertEqual(report['test_rows'],90)
            self.assertEqual(len(report['reports']),10)
            for values in report['reports'].values():
                self.assertEqual(values['cqr_global']['overall']['MAE_median_s'],values['raw']['overall']['MAE_median_s'])
            self.assertIn('stgcn_expanded_graph_minus_stgcn_expanded_nograph',report['paired_gains'])


if __name__=='__main__':unittest.main()
