"""Opt-in, single-seed V2 fitting/screening. Never resumes the paused V1 run.

Training/validation development only; do not call these validation scores
calibrated or final-test performance. Separate processes for LightGBM/Torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_data as D, event_features as E, feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name


def fit_tree(xt,yt,xv,yv,names,seed,rounds=1500,patience=50,threads=2,smoke=False,output=None):
    import lightgbm as lgb
    cat=[i for i,n in enumerate(names) if n in ('route','hband','dow','ev_direction')]
    cfg=dict(objective='quantile',learning_rate=.05,num_leaves=127,min_data_in_leaf=5 if smoke else 200,
             feature_fraction=.9,bagging_fraction=.8,bagging_freq=1,num_threads=threads,verbose=-1,
             deterministic=True,force_col_wise=True,seed=seed,bagging_seed=seed,feature_fraction_seed=seed)
    models=[];raw=[]
    for a in (.1,.5,.9):
        ds=lgb.Dataset(xt,yt,feature_name=names,categorical_feature=cat)
        vs=lgb.Dataset(xv,yv,reference=ds)
        model=lgb.train(dict(cfg,alpha=a),ds,num_boost_round=rounds,valid_sets=[vs],
                        callbacks=[lgb.early_stopping(patience,verbose=False)])
        models.append(model);raw.append(model.predict(xv,num_threads=threads))
        if output:model.save_model(str(Path(output)/f'q{int(100*a)}.txt'))
    return np.column_stack(raw),models,cfg


def manifest(root,output,model,seed,p,config):
    files=('event_features.py','event_data.py','event_gnn.py','event_train.py','feature_selection.py',
           'relation_features.py','relation_overlap.py','relation_static.py','stgcn.py','metrics.py')
    return dict(status='validation_complete',kind='smoke only' if p['smoke_only'] else 'exploratory train/validation',
                model=model,seed=seed,config=config,input_manifest_sha256=A.file_digest(Path(root)/'manifest.json'),
                data_sha256=p['data_sha256'],implementation={n:A.file_digest(_impl_path(n)) for n in files},
                calibration_used=False,test_used=False,output=str(output))


def tree_run(root,seed,rounds,patience,screen=False):
    p,d=D.load(root);x,names,_,_,_=D.model_inputs(p,d);tr=d['train'];va=~tr
    out=Path(root)/f'lgbm_seed{seed}';out.mkdir(exist_ok=False)
    raw,models,cfg=fit_tree(x[tr],d['y'][tr],x[va],d['y'][va],names,seed,rounds,patience,smoke=p['smoke_only'],output=out)
    np.save(out/'val_raw.npy',raw)
    result=manifest(root,out,'lgbm',seed,p,dict(**cfg,rounds=rounds,patience=patience))
    result.update(metrics=F.scores(d['y'][va],raw),feature_names=names,best_iterations=[m.best_iteration for m in models],
                  model_hashes={f.name:A.file_digest(f) for f in out.glob('q*.txt')})
    if screen:
        predictor=lambda values:np.column_stack([m.predict(values,num_threads=2) for m in models])
        result['permutation']=F.grouped_permutation(predictor,x[va],d['y'][va],names,d['day'][va],d['hband'][va],d['strata'][va],seed=seed)
        def refit(columns,tag):
            if tag=='full':return raw
            pred,_,_=fit_tree(x[tr][:,columns],d['y'][tr],x[va][:,columns],d['y'][va],
                              [names[i] for i in columns],seed,rounds,patience,smoke=p['smoke_only'])
            return pred
        result['drop_refits']=F.drop_refits(refit,x[tr],d['y'][tr],x[va],d['y'][va],names,d['day'][va],
                                          strata=d['strata'][va],hband=d['hband'][va])
    D.write(out/'result.json',result);return result


class Windows:
    def __init__(self,p,d,numeric,categorical,tokens,split,P=12):
        self.d=d;self.numeric=numeric;self.categorical=categorical;self.tokens=tokens;self.P=P
        self.ids=np.flatnonzero(d['train'] if split=='train' else ~d['train'])
        self.grids={}
        for day_id in np.unique(d['day'][self.ids]):
            day=p['day_names'][int(day_id)];path=Path(p['source'])/'grids'/f'{day}.npy'
            if A.file_digest(path)!=p['grid_files'][day]:raise ValueError('Historical grid changed')
            self.grids[int(day_id)]=np.load(path,mmap_mode='r')
        self.windows=[]
        for day in np.unique(d['day'][self.ids]):
            rows=self.ids[d['day'][self.ids]==day]
            for t in np.unique(d['bin'][rows]):
                if not P<=t<len(self.grids[int(day)]):raise ValueError('Incomplete causal history')
                ids=rows[d['bin'][rows]==t];self.windows.append((int(day),int(t),ids))
        if sum(len(w[2]) for w in self.windows)!=len(self.ids):raise ValueError('Missing prediction rows')

    def batch(self,indices):
        import torch
        pieces=[];nodes=[];rows=[];offset=0
        for j in indices:
            day,t,ids=self.windows[j];target=self.d['node'][ids]
            unique=np.unique(target);pieces.append(self.grids[day][t-self.P:t,unique,:])
            nodes.append(np.searchsorted(unique,target)+offset);rows.append(ids);offset+=len(unique)
        ids=np.concatenate(rows)
        grid=torch.from_numpy(np.concatenate(pieces,axis=1).astype(np.float32)).permute(2,0,1).unsqueeze(0)
        args=(grid,torch.from_numpy(np.concatenate(nodes).astype(np.int64)),
              torch.from_numpy(self.numeric[ids]),torch.from_numpy(self.categorical[ids]),torch.from_numpy(self.tokens[ids]),
              torch.from_numpy(self.d['event_mask'][ids]),torch.from_numpy(self.d['event_known_ts'][ids]),
              torch.from_numpy(self.d['obs_ts'][ids].astype(np.float64)))
        return args,ids


def predict(model,windows,batch=8):
    import torch
    from aim2 import stgcn as S
    model.eval();q=np.full((len(windows.d['y']),3),np.nan,np.float32)
    with torch.no_grad():
        for i in range(0,len(windows.windows),batch):
            args,ids=windows.batch(range(i,min(i+batch,len(windows.windows))))
            q[ids]=model(*args).numpy()*S.Y_SCALE
    if not np.isfinite(q[windows.ids]).all():raise ValueError('Missing validation predictions')
    return q[windows.ids]


def neural_run(root,mode,seed,epochs,patience=3):
    import torch
    from aim2 import stgcn as S
    from aim2.relation_branch import event_gnn as G
    torch.set_num_threads(2);torch.manual_seed(seed)
    p,d=D.load(root);_,_,core,cn,tokens=D.model_inputs(p,d);tr=d['train']
    norm=G.fit_norm(core[tr],cn,tokens[tr],d['event_mask'][tr])
    num,cat,tok=G.transform(core,tokens,d['event_mask'],norm)
    training=Windows(p,d,num,cat,tok,'train');validation=Windows(p,d,num,cat,tok,'val')
    config=dict(epochs=epochs,patience=patience,channels=16,hidden=32,batch=8,lr=.001,P=12,station_graph='self only',event_slots=3)
    model=G.EventSTGCN(next(iter(training.grids.values())).shape[-1],norm,mode,config['channels'],config['hidden'])
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
    out=Path(root)/f'stgcn_{mode}_seed{seed}';out.mkdir(exist_ok=False)
    best=float('inf');bad=0;history=[];best_epoch=0;rng=np.random.default_rng(seed)
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(training.windows));loss_sum=0;count=0
        for start in range(0,len(order),config['batch']):
            args,ids=training.batch(order[start:start+config['batch']])
            q=model(*args);y=torch.from_numpy(d['y'][ids]/S.Y_SCALE)
            loss=S.pinball(q,y)
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            loss_sum+=float(loss.detach())*len(ids)*S.Y_SCALE;count+=len(ids)
        q=predict(model,validation,config['batch']);metrics=F.scores(d['y'][validation.ids],q)
        value=metrics['mean_pinball_s'];history.append(dict(epoch=epoch,train_pinball_s=loss_sum/count,validation=metrics))
        if value<best-1e-4:
            best=value;best_epoch=epoch;bad=0
            torch.save(model.state_dict(),out/'model.pt');np.save(out/'val_raw.npy',q)
        else:bad+=1
        D.write(out/'progress.json',history)
        print(f'{mode} seed {seed} epoch {epoch}: val pinball {value:.3f}',flush=True)
        if bad>=patience:break
    result=manifest(root,out,f'stgcn_{mode}',seed,p,config)
    result.update(normalisation=norm,best_epoch=best_epoch,best_epoch_at_budget_limit=best_epoch==epochs,
                  epochs=history,parameters=sum(a.numel() for a in model.parameters()),
                  trainable_parameters=sum(a.numel() for a in model.parameters() if a.requires_grad),
                  metrics=F.scores(d['y'][validation.ids],np.load(out/'val_raw.npy')),
                  checkpoint_sha256=A.file_digest(out/'model.pt'))
    D.write(out/'result.json',result);return result


def reload_validation(root,output):
    """Verify a saved model contract and reproduce the saved validation output.

This deliberately does not fit, select, or calibrate anything.
"""
    import torch
    from aim2.relation_branch import event_gnn as G
    root,output=Path(root),Path(output);r=D.read(output/'result.json');p,d=D.load(root)
    if A.file_digest(root/'manifest.json')!=r['input_manifest_sha256']:
        raise ValueError('Checkpoint belongs to a different input/selection manifest')
    for name,digest in r['implementation'].items():
        if A.file_digest(_impl_path(name))!=digest:raise ValueError(f'Implementation changed: {name}')
    if A.file_digest(output/'model.pt')!=r['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    _,_,core,cn,tokens=D.model_inputs(p,d)
    if cn!=r['normalisation']['names']:raise ValueError('Core schema changed')
    num,cat,tok=G.transform(core,tokens,d['event_mask'],r['normalisation'])
    windows=Windows(p,d,num,cat,tok,'val');c=r['config'];mode=r['model'].split('_',1)[1]
    torch.set_num_threads(2)
    model=G.EventSTGCN(next(iter(windows.grids.values())).shape[-1],r['normalisation'],mode,c['channels'],c['hidden'])
    model.load_state_dict(torch.load(output/'model.pt',map_location='cpu',weights_only=True))
    return predict(model,windows,c['batch'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--model',choices=('lgbm','flat','event'),required=True)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--rounds',type=int,default=1500);ap.add_argument('--screen',action='store_true')
    args=ap.parse_args()
    if args.epochs<=0 or args.rounds<=0:ap.error('Positive training budget required')
    if args.screen and args.model!='lgbm':ap.error('Screen with the strong tabular model first')
    result=(tree_run(args.run,args.seed,args.rounds,50,args.screen) if args.model=='lgbm'
            else neural_run(args.run,args.model,args.seed,args.epochs))
    print(json.dumps(dict(kind=result['kind'],model=result['model'],metrics=result['metrics']),indent=2))


if __name__=='__main__':main()
