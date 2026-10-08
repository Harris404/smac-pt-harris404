"""LightGBM inference in its own native process (separate OpenMP runtime)."""
import argparse
import json
from pathlib import Path
import numpy as np
from aim2 import lgbm as L
from aim2.relation_branch import relation_diagnostic as E


def infer(root,split):
    import lightgbm as lgb
    if not (root/'frozen_models.json').exists():raise ValueError('Models must be frozen before inference')
    if split=='test' and not (root/'calibration.json').exists():raise ValueError('No frozen calibration')
    p=json.loads((root/'protocol.json').read_text())
    with np.load(root/f'{split}_design.npz') as z:d={k:z[k] for k in z.files}
    output=root/'predictions';output.mkdir(exist_ok=True)
    for variant in p['variants']:
        cols=E.variant_columns(variant,p['feature_names'],p['baseline_names'])
        schema=[p['feature_names'][i] for i in cols]
        x=d['X'][:,cols]
        for seed in p['config']['seeds']:
            pred=[]
            for q in (10,50,90):
                model=lgb.Booster(model_file=str(root/f'{variant}_seed{seed}_q{q}.txt'))
                if model.feature_name()!=schema:raise ValueError('LightGBM feature schema mismatch')
                pred.append(model.predict(x,num_threads=p['config']['threads']))
            np.save(output/f'lgbm_{variant}_seed{seed}_{split}_raw.npy',np.column_stack(pred).astype(np.float32))
            print(f'lgbm_{variant}_seed{seed}: {split} {len(x):,} predictions',flush=True)
    with np.load(root/'design.npz') as z:
        mask=z['train'];tr={k:z[k][mask] for k in ('route','hband','dow','sod','y')}
    # A fixed deterministic train-only lookup; the frozen design defines it.
    q=L.lookup_baseline(tr,d,len(json.loads((root/'context.json').read_text())['route_ids']))
    np.save(output/f'lookup_{split}_raw.npy',np.column_stack(q).astype(np.float32))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--split',choices=('cal','test'),required=True)
    args=ap.parse_args();infer(args.run,args.split)
