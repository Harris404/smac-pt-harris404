"""Run the matched expanded LightGBM/STGCN comparison through held-out CQR.

Resume completed stages without refitting finished models. New experiments
use unique relation_diagnostic output directories; old results stay intact.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as D, metrics as M, mondrian as C
from aim2.relation_branch import relation_diagnostic as E
from aim2.relation_branch import comparison_data as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

NEURAL_ARMS=('strict_nograph','strict_graph','expanded_nograph','expanded_graph')


def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))


def child(*args):
    subprocess.run([sys.executable,'-m',*map(str,args)],check=True)


def initialise(root):
    if (root/'comparison_protocol.json').exists():return
    p=F.read_json(root/'protocol.json')
    if p['variants']!=list(E.EXPANDED_VARIANTS):raise ValueError('Need all five expanded feature arms')
    days=D.experiment_days()
    if any(days[s]!=p['days'][s] for s in ('train','val')):raise ValueError('Split dates changed')
    implementation={name:A.file_digest(_impl_path(name)) for name in
                    ('comparison_run.py','comparison_data.py','comparison_table.py','relation_stgcn.py',
                     'stgcn.py','relation_diagnostic.py','relation_features.py','relation_overlap.py',
                     'relation_static.py','graph.py','data.py','lgbm.py','metrics.py','mondrian.py')}
    cp=dict(status='protocol_frozen',days=days,seeds=p['config']['seeds'],held_per_day=50000,
            lightgbm_variants=p['variants'],neural_arms=NEURAL_ARMS,
            neural_config=dict(P=12,channels=32,bottleneck=16,batch=8,lr=.001,epochs=8,patience=3,
                               threads=2,k_hops=2,adaptive=False,path=False),
            cqr=dict(primary='global',secondary='density_horizon',minimum_group=C.MIN_GROUP,nominal_coverage=.8),
            source_design_sha256=p['design_sha256'],implementation=implementation,
            limitations=D.evaluation_protocol()['limitations']+[
                'Fixed sampled revision rows; priors retain the original full-training-pool recipe.',
                'Fixed graph is rebuilt from the archive available at the first training prediction; archive availability remains a proxy.',
                'New relations enter all corresponding sample heads as statistics, not as newly learned event edges.',
                'STGCN raw time grids and LightGBM lag summaries are different representations of the same historical feed.',
                'Neural width/budget is frozen for this experiment; old 64-channel/3-epoch scores are not direct controls.',
                'Fixed-date historical test has been inspected in earlier experiments; not fresh confirmation.'])
    save(root/'comparison_protocol.json',cp)


def verify_code(root):
    cp=F.read_json(root/'comparison_protocol.json')
    for name,digest in cp['implementation'].items():
        if A.file_digest(_impl_path(name))!=digest:raise ValueError(f'Frozen implementation changed: {name}')
    if A.file_digest(root/'design.npz')!=cp['source_design_sha256']:raise ValueError('Frozen design changed')


def freeze(root):
    verify_code(root)
    files=sorted(root.glob('*_seed*_q*.txt'))
    cp=F.read_json(root/'comparison_protocol.json')
    if len(files)!=len(cp['lightgbm_variants'])*len(cp['seeds'])*3:raise ValueError('LightGBM checkpoints incomplete')
    for arm in cp['neural_arms']:
        for seed in cp['seeds']:
            p=root/'neural'/f'{arm}_seed{seed}.json'
            info=F.read_json(p)
            if info['status']!='complete':raise ValueError('Neural checkpoint incomplete')
            model=p.with_suffix('.pt')
            if A.file_digest(model)!=info['checkpoint_sha256']:raise ValueError('Neural checkpoint changed')
            files += [p,model]
    files += [root/'context.json',root/'protocol.json',root/'comparison_protocol.json']
    frozen=dict(files={str(p.relative_to(root)):A.file_digest(p) for p in files},
                design_sha256=A.file_digest(root/'design.npz'),context_sha256=A.file_digest(root/'context.npz'),
                lookup='deterministic lookup_baseline fitted from the frozen training rows',frozen_at=time.time())
    save(root/'frozen_models.json',frozen)


def verify_frozen(root):
    f=F.read_json(root/'frozen_models.json')
    for name,digest in f['files'].items():
        if A.file_digest(root/name)!=digest:raise ValueError(f'Frozen model changed: {name}')
    if A.file_digest(root/'context.npz')!=f['context_sha256']:raise ValueError('Training context changed')
    if A.file_digest(root/'design.npz')!=f['design_sha256']:raise ValueError('Training/validation rows changed')


def tags(root):
    cp=F.read_json(root/'comparison_protocol.json')
    return ([f'lgbm_{v}_seed{s}' for v in cp['lightgbm_variants'] for s in cp['seeds']]+
            [f'stgcn_{a}_seed{s}' for a in cp['neural_arms'] for s in cp['seeds']]+['lookup'])


def raw_path(root,tag,split):
    if tag.startswith('stgcn_'):return root/'neural'/f'{tag[6:]}_{split}_raw.npy'
    return root/'predictions'/f'{tag}_{split}_raw.npy'


def ordered(root,tag,split):
    raw=np.load(raw_path(root,tag,split))
    if raw.ndim!=2 or raw.shape[1]!=3 or not np.isfinite(raw).all():raise ValueError('Invalid raw forecasts')
    return np.maximum.accumulate(raw,axis=1),int(np.any(np.diff(raw,axis=1)<0,axis=1).sum())


def infer_all(root,split):
    cp=F.read_json(root/'comparison_protocol.json')
    child('aim2.relation_branch.comparison_table','--run',root,'--split',split)
    for arm in cp['neural_arms']:
        for seed in cp['seeds']:
            child('aim2.relation_branch.relation_stgcn','--run',root,'--arm',arm,'--seed',seed,'--infer',split)


def calibrate(root):
    verify_frozen(root)
    with np.load(root/'cal_design.npz') as z:d={k:z[k] for k in ('y','strata','hband')}
    groups=C.combine_groups(d['strata'],d['hband'])
    shifts={}
    for tag in tags(root):
        q,_=ordered(root,tag,'cal')
        if len(q)!=len(d['y']):raise ValueError('Calibration row mismatch')
        shifts[tag]=C.mondrian_shifts(d['y'],q[:,0],q[:,2],groups,C.DH_GROUPS)
    save(root/'calibration.json',dict(shifts=shifts,cal_design_sha256=A.file_digest(root/'cal_design.npz'),
                                    frozen_models_sha256=A.file_digest(root/'frozen_models.json'),
                                    prediction_hashes={t:A.file_digest(raw_path(root,t,'cal')) for t in tags(root)},
                                    calibration_fixed_at=time.time(),test_used=False))


def calibration_error(y,q):
    return float(np.mean([abs(np.mean(y<=q[:,i])-a) for i,a in enumerate(M.ALPHAS)]))


def report(root):
    verify_frozen(root);p=F.read_json(root/'protocol.json');cp=F.read_json(root/'comparison_protocol.json')
    cal=F.read_json(root/'calibration.json')
    if A.file_digest(root/'frozen_models.json')!=cal['frozen_models_sha256']:raise ValueError('Calibration is bound to different models')
    for tag,digest in cal['prediction_hashes'].items():
        if A.file_digest(raw_path(root,tag,'cal'))!=digest:raise ValueError('Calibration predictions changed')
    if A.file_digest(root/'cal_design.npz')!=cal['cal_design_sha256']:raise ValueError('Calibration rows changed')
    test_manifest=F.read_json(root/'test_design.json')
    if A.file_digest(root/'test_design.npz')!=test_manifest['design_sha256']:raise ValueError('Test rows changed')
    if A.file_digest(root/'calibration.json')!=test_manifest['calibration_sha256']:raise ValueError('Calibration changed after test preparation')
    with np.load(root/'test_design.npz') as z:d={k:z[k] for k in z.files}
    group=C.combine_groups(d['strata'],d['hband']);all_days=sum((cp['days'][s] for s in D.SPLIT),[])
    masks=E.availability_masks(d['X'],p['feature_names'])
    masks.update({f'density_{name}':d['strata']==i for i,name in enumerate(('sparse','medium','dense'))})
    masks.update({f'date_{day}':d['day']==all_days.index(day) for day in cp['days']['test']})
    masks.update({f'horizon_{b[2]}':d['hband']==i for i,b in enumerate(D.H_BANDS)})
    predictions={};reports={}
    for tag in tags(root):
        q,crossing=ordered(root,tag,'test')
        if len(q)!=len(d['y']):raise ValueError('Test row mismatch')
        r=C.three_reports(tag,d['y'],tuple(q.T),group,d['hband'],C.HB_NAMES,d['day'],all_days,
                          cal['shifts'][tag],C.DH_GROUPS,strata=d['strata'])
        shift=cal['shifts'][tag]['global']
        global_q=np.column_stack(M.apply_conformal(*q.T,shift['q10_down'],shift['q90_up'])[:3])
        mond_q=np.column_stack(C.apply_mondrian(*q.T,group,cal['shifts'][tag],C.DH_GROUPS)[:3])
        predictions[tag]={'raw':q,'cqr_global':global_q,'cqr_mondrian':mond_q}
        for scheme,values in predictions[tag].items():
            r[scheme]['availability_and_strata']={name:M.summarise(d['y'],*values.T,mask) for name,mask in masks.items()}
            r[scheme]['calibration_error_mean_abs']=calibration_error(d['y'],values)
        r['raw_crossing_n']=crossing;reports[tag]=r
    paired={}
    comparisons=[('lgbm_relations','lgbm_overlap'),('lgbm_overlap','lgbm_overlap_skip'),
                 ('lgbm_relations','lgbm_overlap_skip'),('lgbm_baseline','lgbm_overlap_skip'),
                 ('stgcn_strict_nograph','stgcn_strict_graph'),
                 ('stgcn_expanded_nograph','stgcn_expanded_graph'),
                 ('stgcn_strict_nograph','stgcn_expanded_nograph'),
                 ('stgcn_strict_graph','stgcn_expanded_graph'),
                 ('lgbm_overlap_skip','stgcn_expanded_graph')]
    for base,added in comparisons:
        per_seed=[]
        for seed in cp['seeds']:
            first,second=predictions[f'{base}_seed{seed}'],predictions[f'{added}_seed{seed}']
            item={'seed':seed,'groups':{}}
            for label,mask in {'all':np.ones(len(d['y']),bool),**masks}.items():
                if not mask.any():continue
                gain=E.paired_gain(d['y'][mask],first['raw'][mask],second['raw'][mask],d['trip_identity'][mask],seed)
                gain['calibration_error_gain_positive_is_better']={scheme:
                    calibration_error(d['y'][mask],first[scheme][mask])-calibration_error(d['y'][mask],second[scheme][mask])
                    for scheme in first}
                item['groups'][label]=gain
            per_seed.append(item)
        paired[f'{added}_minus_{base}']=per_seed
    official=dict(n=len(d['y']),MAE_median_s=float(np.abs(d['y']).mean()),pinball_0_5=float(np.abs(d['y']).mean()/2),
                  interval_metrics='not applicable to the official point prediction')
    result=dict(status='complete',protocol=cp,official_point=official,reports=reports,paired_gains=paired,
                test_rows=len(d['y']),calibration=cal,test_design_sha256=A.file_digest(root/'test_design.npz'),
                prediction_hashes={t:A.file_digest(raw_path(root,t,'test')) for t in tags(root)})
    save(root/'comparison_results.json',result)
    print(f'COMPLETE: {root / "comparison_results.json"}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--stage',choices=('context','train','cal','test','report','all'),default='all')
    args=ap.parse_args();root=args.run
    initialise(root);verify_code(root)
    if args.stage in ('context','all'):F.context(root)
    if args.stage in ('train','all'):
        # Separate native processes avoid the Torch/LightGBM OpenMP conflict.
        # At most one neural job plus one two-thread tree job run concurrently.
        table=None
        if not (root/'results.json').exists():
            table=subprocess.Popen([sys.executable,'-m','aim2.relation_branch.relation_diagnostic','--resume',str(root)])
        cp=F.read_json(root/'comparison_protocol.json')
        try:
            for seed in cp['seeds']:
                for arm in cp['neural_arms']:
                    if table is not None and table.poll() not in (None,0):raise RuntimeError('LightGBM fitting failed')
                    child('aim2.relation_branch.relation_stgcn','--run',root,'--arm',arm,'--seed',seed)
            if table is not None and table.wait()!=0:raise RuntimeError('LightGBM fitting failed')
        except BaseException:
            if table is not None and table.poll() is None:
                table.terminate();table.wait(timeout=30)
            raise
        if not (root/'frozen_models.json').exists():freeze(root)
    if args.stage in ('cal','all') and not (root/'calibration.json').exists():
        verify_frozen(root);F.held_split(root,'cal');infer_all(root,'cal');calibrate(root)
    if args.stage in ('test','all'):
        verify_frozen(root)
        if not (root/'calibration.json').exists():raise ValueError('No frozen calibration')
        F.held_split(root,'test');infer_all(root,'test')
    if args.stage in ('report','all'):report(root)


if __name__=='__main__':main()
