"""Single-seed H2/H3 development only. Never reads calibration/test labels."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_ablation as B, event_data as D
from aim2.relation_branch import event_expanded as X, event_train as T, feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

CODE=('expanded_study.py','expanded_gnn.py','event_expanded.py','event_ablation.py','event_data.py',
      'event_gnn.py','event_train.py','graph_reject.py','stgcn.py','metrics.py','feature_selection.py')


def hashes():return {n:A.file_digest(_impl_path(n)) for n in CODE}


def initialise(root):
    root=Path(root);p=D.read(root/'protocol.json')
    if p['calibration_used'] or p['test_used'] or p['cqr']:raise ValueError('Development only')
    protocol=dict(version='h2-h3-matched-single-seed-v1',replay_protocol_sha256=A.file_digest(root/'protocol.json'),
                  implementation=hashes(),seed=0,arms=list(X.ARMS),models=['lgbm','flat','event'],
                  neural=dict(epochs=16,patience=3,channels=16,hidden=32,batch=8,lr=.001,P=12),
                  tree=dict(rounds=1500,patience=50,threads=2),selection_rule=B.RULE,
                  normalisation='Same training-only core and pooled approach2/remaining2 event transform for every neural arm.',
                  parameters='Same neural dimensions and common initial weights across arms; flat middle width rounded to match event-branch parameter count.',
                  feature_policy='Fixed 67-field common core; no event candidate counts. Identical six record slots/path edge fields in flat and graph controls.',
                  scope='One-hop event graph with ordered section edge attributes; not an ordered multi-hop route GNN.',
                  confirmation='Locked. New calibration/test dates are not selected or read; any future CQR is separate from raw comparison.',
                  cqr=False,calibration_used=False,test_used=False)
    path=root/'study_protocol.json'
    if path.exists():
        if D.read(path)!=protocol:raise ValueError('Study protocol changed')
    else:D.write(path,protocol)
    return protocol


def load(root,arm):
    root=Path(root);cfg=D.read(root/'study_protocol.json')
    if cfg['implementation']!=hashes() or cfg['replay_protocol_sha256']!=A.file_digest(root/'protocol.json'):
        raise ValueError('Study implementation/protocol changed')
    if cfg['cqr'] or cfg['calibration_used'] or cfg['test_used']:raise ValueError('Held-out stage forbidden')
    p,base,d,ev=X.load(root);tokens,mask,known=X.arm_inputs(ev,arm)
    d=dict(d,event_mask=mask,event_known_ts=known)
    return cfg,p,base,d,ev,tokens


def flat_inputs(core,tokens,mask,names):
    values=np.concatenate([mask[...,None].astype(np.float32),np.where(mask[...,None],tokens,np.nan)],axis=2)
    fields=list(names)+[f'msg_{r}_{rank}_{f}' for r in X.E.RELATIONS for rank in (1,2) for f in ('present',)+X.TOKEN_FIELDS]
    return np.column_stack([core,values.reshape(len(core),-1)]).astype(np.float32),fields


def train(root,arm,model):
    root=Path(root);cfg,p,base,d,ev,tokens=load(root,arm);tr=d['train'];va=~tr
    out=root/'models'/f'{arm}_{model}';out.mkdir(parents=True,exist_ok=False);started=time.time()
    result=dict(arm=arm,model=model,seed=cfg['seed'],study_protocol_sha256=A.file_digest(root/'study_protocol.json'),
                manifest_sha256=A.file_digest(root/'manifest.json'),cqr=False,calibration_used=False,test_used=False)
    if model=='lgbm':
        x,names=flat_inputs(ev['core'],tokens,d['event_mask'],p['core_names'])
        raw,models,config=T.fit_tree(x[tr],d['y'][tr],x[va],d['y'][va],names,cfg['seed'],output=out,**cfg['tree'])
        np.save(out/'val_raw.npy',raw)
        # Reload native checkpoints rather than only reusing live booster objects.
        import lightgbm as lgb
        reload=np.column_stack([lgb.Booster(model_file=str(out/f'q{a}.txt')).predict(x[va],num_threads=2) for a in (10,50,90)])
        if not np.array_equal(raw,reload):raise ValueError('Tree native reload mismatch')
        result.update(config=config,feature_names=names,training_schema_audit=F.audit(x[tr],names),
                      best_iterations=[m.best_iteration for m in models],
                      model_hashes={f.name:A.file_digest(f) for f in out.glob('q*.txt')})
    else:
        import torch
        from aim2 import stgcn as S
        from aim2.relation_branch import event_gnn as G, expanded_gnn as M
        torch.set_num_threads(2);torch.manual_seed(cfg['seed']);c=cfg['neural']
        # All parameters of the transform are fitted on training evidence only.
        pool=np.concatenate([ev['approach2_tokens'][tr],ev['remaining2_tokens'][tr]],axis=1)
        poolmask=np.concatenate([ev['approach2_mask'][tr],ev['remaining2_mask'][tr]],axis=1)
        norm=M.fit_norm(ev['core'][tr],p['core_names'],pool,poolmask)
        num,cat,tok=G.transform(ev['core'],tokens,d['event_mask'],norm)
        training=T.Windows(base,d,num,cat,tok,'train');validation=T.Windows(base,d,num,cat,tok,'val')
        network=M.Network(next(iter(training.grids.values())).shape[-1],norm,model,c['channels'],c['hidden'])
        state={k:v.detach().numpy() for k,v in network.state_dict().items()}
        initial=A.dataset_digest(dict(days=['initial weights'],**state))
        common=A.dataset_digest(dict(days=['common initial weights'],**{k:v for k,v in state.items() if not k.startswith('events.')}))
        optimizer=torch.optim.Adam(network.parameters(),lr=c['lr']);rng=np.random.default_rng(cfg['seed'])
        best=float('inf');bad=0;history=[]
        for epoch in range(1,c['epochs']+1):
            network.train();order=rng.permutation(len(training.windows));total=count=0
            for start in range(0,len(order),c['batch']):
                args,ids=training.batch(order[start:start+c['batch']]);q=network(*args)
                loss=S.pinball(q,torch.from_numpy(d['y'][ids]/S.Y_SCALE))
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),5);optimizer.step()
                total+=float(loss.detach())*len(ids)*S.Y_SCALE;count+=len(ids)
            raw=T.predict(network,validation,c['batch']);scores=B.score(d['y'][validation.ids],raw)
            history.append(dict(epoch=epoch,training_pinball_s=total/count,validation=scores,elapsed_s=time.time()-started))
            if scores['mean_pinball_s']<best-1e-4:
                best=scores['mean_pinball_s'];best_epoch=epoch;bad=0
                torch.save(network.state_dict(),out/'model.pt');np.save(out/'val_raw.npy',raw)
            else:bad+=1
            D.write(out/'progress.json',history)
            print(f'{arm}/{model} epoch {epoch}: PB={scores["mean_pinball_s"]:.4f}, {time.time()-started:.0f}s',flush=True)
            if bad>=c['patience']:break
        network.load_state_dict(torch.load(out/'model.pt',weights_only=True,map_location='cpu'))
        raw=T.predict(network,validation,c['batch'])
        if not np.array_equal(raw,np.load(out/'val_raw.npy',allow_pickle=False)):raise ValueError('Neural reload mismatch')
        result.update(config=c,normalisation=norm,initial_state_sha256=initial,common_initial_state_sha256=common,
                      parameters=sum(v.numel() for v in network.parameters() if v.requires_grad),
                      best_epoch=best_epoch,best_epoch_at_cap=best_epoch==c['epochs'],epochs=history,
                      checkpoint_sha256=A.file_digest(out/'model.pt'))
    result.update(scores=B.score(d['y'][va],raw),val_raw_sha256=A.file_digest(out/'val_raw.npy'),native_reload_exact=True,
                  status='validation_complete',elapsed_s=time.time()-started)
    D.write(out/'result.json',result);print(f'{arm}/{model} complete: {result["scores"]}',flush=True)
    return result


def report(root):
    root=Path(root);cfg,p,base,d,ev,_=load(root,'approach2');va=~d['train'];y=d['y'][va]
    held={k:d[k][va] for k in ('y','day','strata','hband')}
    held['event_mask']=d['event_mask'][va].reshape(-1,3,2).any(2);groups=B.masks(base,held)
    groups.update({'second_vehicle/available':ev['approach2_mask'][va,1::2].any(1),
                   'path/eligible_multiple':(ev['progress_status'][va]==1)&(ev['remaining_sections'][va]>1),
                   'path/unknown_progress':ev['progress_status'][va]==0,'path/target_confirmed':ev['progress_status'][va]==2,
                   'path/same_event_count':ev['approach2_mask'][va].sum(1)==ev['remaining2_mask'][va].sum(1)})
    groups['path/eligible_same_event_count']=groups['path/eligible_multiple']&groups['path/same_event_count']
    models={};forecasts={}
    for arm in cfg['arms']:
        for model in cfg['models']:
            tag=f'{arm}_{model}';out=root/'models'/tag;r=D.read(out/'result.json')
            if r['study_protocol_sha256']!=A.file_digest(root/'study_protocol.json') or r['manifest_sha256']!=A.file_digest(root/'manifest.json'):
                raise ValueError('Model binding changed')
            if A.file_digest(out/'val_raw.npy')!=r['val_raw_sha256']:raise ValueError('Forecast changed')
            models[tag]=r;forecasts[tag]=np.load(out/'val_raw.npy',allow_pickle=False)
    for model in ('flat','event'):
        rows=[models[f'{a}_{model}'] for a in cfg['arms']]
        if len({r['initial_state_sha256'] for r in rows})!=1 or len({r['parameters'] for r in rows})!=1:
            raise ValueError('Information ablation neural arms not initially matched')
    if len({r['common_initial_state_sha256'] for r in models.values() if r['model']!='lgbm'})!=1:
        raise ValueError('Flat/graph common weights differ')
    comparisons={}
    for model in cfg['models']:
        comparisons[f'H2/{model}']=B.compare(y,forecasts[f'approach1_{model}'],forecasts[f'approach2_{model}'],groups)
        comparisons[f'H3/{model}']=B.compare(y,forecasts[f'approach2_{model}'],forecasts[f'remaining2_{model}'],groups)
    for arm in cfg['arms']:
        comparisons[f'graph_vs_flat/{arm}']=B.compare(y,forecasts[f'{arm}_flat'],forecasts[f'{arm}_event'],groups)
    report=dict(status='development_complete',scores={tag:{g:B.score(y[m],q[m]) for g,m in groups.items()} for tag,q in forecasts.items()},
                comparisons=comparisons,engineering_rule_passed={tag:B.passes(gain) for tag,gain in comparisons.items()},
                evidence_audit={split:{arm:dict(mean_records=float(ev[arm+'_mask'][m].sum(1).mean()),
                                               any_fraction=float(ev[arm+'_mask'][m].any(1).mean()),
                                               second_vehicle_fraction=float(ev[arm+'_mask'][m,1::2].any(1).mean()))
                                       for arm in ('approach2','remaining2')} for split,m in [('train',d['train']),('val',va)]},
                parameters={tag:r.get('parameters') for tag,r in models.items()},
                best_epoch_at_cap={tag:r.get('best_epoch_at_cap') for tag,r in models.items()},
                train_n=p['train_n'],val_n=p['val_n'],cqr=False,calibration_used=False,test_used=False,
                note='Exploratory reused validation, one seed. No independent significance or deployment claim.',completed_at=time.time())
    D.write(root/'results.json',report);D.write(root/'status.json',dict(stage='development_complete',calibration='locked',test='locked'))
    print({tag:s['all'] for tag,s in report['scores'].items()},flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--init',action='store_true');ap.add_argument('--report',action='store_true')
    ap.add_argument('--arm',choices=X.ARMS);ap.add_argument('--model',choices=('lgbm','flat','event','zero'))
    a=ap.parse_args()
    if a.init:initialise(a.run)
    elif a.report:report(a.run)
    elif a.arm and a.model:train(a.run,a.arm,a.model)
    else:ap.error('Use --init, --report, or --arm and --model')
