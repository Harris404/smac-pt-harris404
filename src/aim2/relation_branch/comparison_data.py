"""Frozen train context and staged held-out inputs for the model comparison."""
import json
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as D, lgbm as L
from aim2.relation_branch import relation_features as R, relation_overlap as O


def read_json(path):
    return json.loads(Path(path).read_text())


def graph_from_snapshot(snapshot,node_ids):
    """Same relation types as graph.py, using only one already-available archive."""
    from scipy.spatial import cKDTree
    from aim2 import graph as G
    from aim2.relation_branch import relation_static as S
    index={s:i for i,s in enumerate(node_ids)};n=len(index)
    present=np.array([s in snapshot.coords for s in node_ids])
    coords=S.xy([snapshot.coords.get(s,(0,0)) for s in node_ids])
    heading=np.zeros((n,2));directed=set();previous=None
    for trip,seq,stop in snapshot.cx.execute('SELECT trip,seq,stop FROM times ORDER BY trip,seq'):
        if previous is not None and previous[0]==trip and previous[1] in index and stop in index and previous[1]!=stop:
            a,b=index[previous[1]],index[stop]
            if present[a] and present[b]:
                directed.add((a,b));v=coords[b]-coords[a];length=np.linalg.norm(v)
                if length>0:heading[a]+=v/length;heading[b]+=v/length
        previous=trip,stop
    route={tuple(sorted(p)) for p in directed}
    norm=np.linalg.norm(heading,axis=1);unit=heading/np.maximum(norm[:,None],1e-9)
    ids=np.flatnonzero(present);spatial=set();transfer=set()
    for a,b in cKDTree(coords[present]).query_pairs(G.TRANSFER_M):
        i,j=sorted((int(ids[a]),int(ids[b])))
        distance=np.linalg.norm(coords[i]-coords[j])
        if distance<=G.SPATIAL_M:
            if (i,j) not in route and norm[i]>0 and norm[j]>0 and unit[i]@unit[j]>=.5:spatial.add((i,j))
        else:transfer.add((i,j))
    adj={k:np.array(sorted(v),np.int32).reshape(-1,2) for k,v in
         (('route',route),('route_directed',directed),('spatial',spatial),('transfer',transfer))}
    adj['n']=np.asarray(n)
    return adj,dict(nodes_with_historical_coordinates=int(present.sum()),
                    edge_counts={k:len(v) for k,v in adj.items() if k!='n'},
                    spatial_radius_m=G.SPATIAL_M,transfer_radius_m=G.TRANSFER_M)


def context(root):
    from aim2 import stgcn as S
    p=read_json(root/'protocol.json');cp=read_json(root/'comparison_protocol.json')
    if (root/'context.json').exists():return
    nodes=read_json(D.OUT_DIR/'nodes.json');routes=read_json(D.OUT_DIR/'routes.json')
    manifest=p['relation_audits'][0]['manifest']
    if [n['stop_id'] for n in nodes]!=manifest['node_ids'] or routes!=manifest['route_ids']:
        raise ValueError('Node/route identities changed after feature preparation')
    tr=D.load_days(cp['days']['train'])
    for i,day in enumerate(cp['days']['train']):
        mask=tr['day']==i
        part={k:v[mask] for k,v in tr.items() if isinstance(v,np.ndarray)}
        part['day'][:]=0;part['days']=[day]
        if A.dataset_digest(part)!=p['source_fingerprints'][day]['dataset_sha256']:
            raise ValueError('Training priors would use a different dataset')
        del part
    mean,std,_,rmean=L.target_encoding(tr,len(nodes),len(routes));del tr
    strata,density=D.density_strata(cp['days']['train'],len(nodes))
    static=np.column_stack([mean/S.Y_SCALE,std/S.Y_SCALE,np.clip(strata,0,2)/2]).astype(np.float32)
    from aim2.relation_branch.relation_static import Archives
    with np.load(root/'design.npz') as z:first_prediction=int(z['obs_ts'][z['train']].min())
    archives=Archives(R.PKG_DIR,D.OUT_DIR/'relation_cache',first_prediction)
    try:
        snapshot=archives.at(first_prediction)
        if snapshot is None:raise ValueError('No historically available graph archive')
        raw_adj,graph_info=graph_from_snapshot(snapshot,[n['stop_id'] for n in nodes])
        graph_info.update(archive=snapshot.path.name,archive_sha256=snapshot.digest,
                          available_at_proxy=snapshot.available,first_training_prediction=first_prediction)
    finally:archives.close()
    adj={f'graph_{k}':v for k,v in raw_adj.items()}
    np.savez_compressed(root/'context.npz',node_mean=mean,node_std=std,route_mean=rmean,
                        strata=strata,node_static=static,**adj)
    grids=root/'grids';grids.mkdir(exist_ok=True)
    total=0;sums=squares=binary=None
    for day in cp['days']['train']+cp['days']['val']:
        source=D.OUT_DIR/f'history_{day}.npz'
        if A.file_digest(source)!=p['source_fingerprints'][day]['history_sha256']:
            raise ValueError('History changed after the matched design was prepared')
        g=D.load_history([day],len(nodes),len(routes))
        x=S.input_grid({'days':[day]},g,static)[0].astype(np.float16);del g
        if not np.isfinite(x).all():raise ValueError('Grid is not finite in storage dtype')
        np.save(grids/f'{day}.npy',x)
        if day in cp['days']['train']:
            sub=x[::4,::7].astype(np.float64).reshape(-1,x.shape[-1])
            if sums is None:sums=np.zeros(sub.shape[1]);squares=sums.copy();binary=np.ones(sub.shape[1],bool)
            total+=len(sub);sums+=sub.sum(0);squares+=(sub**2).sum(0)
            binary&=((sub==0)|(sub==1)).all(0)
        print(f'grid prepared {day}',flush=True)
    mu=sums/total;sd=np.sqrt(np.maximum(squares/total-mu**2,0))
    mu[binary]=0;sd[binary]=1;sd[sd<1e-6]=1
    if mu[S.MASK_CH]!=0 or sd[S.MASK_CH]!=1:raise AssertionError('Do not standardise activity mask')
    info=dict(grid_mean=mu.tolist(),grid_std=sd.tolist(),density=density,
              node_ids=[n['stop_id'] for n in nodes],route_ids=routes,
              context_sha256=A.file_digest(root/'context.npz'),
              historical_graph=graph_info,
              graph_limitation='Single frozen archive; availability is a release/mtime proxy; not an event graph.',
              grid_files={})
    for day in cp['days']['train']+cp['days']['val']:
        path=grids/f'{day}.npy';x=np.load(path,mmap_mode='r+')
        for start in range(0,len(x),16):x[start:start+16]=((x[start:start+16].astype(np.float32)-mu)/sd).astype(np.float16)
        x.flush();del x
        info['grid_files'][day]=A.file_digest(path)
    (root/'context.json').write_text(json.dumps(info,indent=2))


def held_split(root,split):
    from aim2 import stgcn as S
    if split not in ('cal','test'):raise ValueError('Only staged held-out splits')
    if not (root/'frozen_models.json').exists():raise ValueError('Freeze every model before held-out preparation')
    if split=='test' and not (root/'calibration.json').exists():raise ValueError('Fix calibration before preparing test')
    if (root/f'{split}_design.json').exists():return
    p=read_json(root/'protocol.json');cp=read_json(root/'comparison_protocol.json');ctx=read_json(root/'context.json')
    if ([n['stop_id'] for n in read_json(D.OUT_DIR/'nodes.json')]!=ctx['node_ids'] or
            read_json(D.OUT_DIR/'routes.json')!=ctx['route_ids']):
        raise ValueError('Live node/route identities differ from frozen training context')
    with np.load(root/'context.npz') as z:c={k:z[k] for k in ('node_mean','node_std','route_mean','strata','node_static')}
    days=sum((cp['days'][s] for s in D.SPLIT),[])
    arrays=[];matrices=[];identities=[];audits=[];fingerprints={}
    density=np.maximum(c['strata']+1,0).astype(np.float32)
    for day in cp['days'][split]:
        full=D.load_days([day]);rng=np.random.default_rng(int(day.replace('-','')))
        rows=np.sort(rng.choice(len(full['y']),min(cp['held_per_day'],len(full['y'])),replace=False))
        d={k:v[rows] if isinstance(v,np.ndarray) else v for k,v in full.items()}
        tf=D.load_tripfeat(full,len(ctx['node_ids']),len(ctx['route_ids']))
        if tf is None:raise ValueError('Required trip features are absent')
        tf={k:v[rows] for k,v in tf.items()}
        fingerprints[day]={'population_n':len(full['y']),'dataset_sha256':A.dataset_digest(full),
                           'tripfeat_sha256':A.file_digest(D.OUT_DIR/f'tripfeat_{day}.npz'),
                           'history_sha256':A.file_digest(D.OUT_DIR/f'history_{day}.npz')}
        del full
        history=D.load_history([day],len(ctx['node_ids']),len(ctx['route_ids']))
        lag=L.lag_features(d,history,len(ctx['node_ids']),len(ctx['route_ids']))
        base,names=L.build_matrix(d,lag,c['node_mean'],c['node_std'],density,c['route_mean'],tf)
        del lag,tf
        if names!=p['baseline_names']:raise ValueError('Baseline schema changed')
        grid=S.input_grid({'days':[day]},history,c['node_static'])[0];del history
        grid=((grid-np.asarray(ctx['grid_mean']))/np.asarray(ctx['grid_std'])).astype(np.float16)
        if not np.isfinite(grid).all():raise ValueError('Non-finite held-out grid')
        np.save(root/'grids'/f'{day}.npy',grid);del grid
        fields,shape,pattern,audit=R.build(day,d,rows,ctx['node_ids'],ctx['route_ids'],expanded=True)
        shape=np.asarray([p['shape_categories_train_only'].get(s,np.nan) for s in shape],np.float32)
        pattern=np.asarray([p['pattern_categories_train_only'].get(s,np.nan) for s in pattern],np.float32)
        x=np.column_stack([base,*[fields[k] for k in R.FIELDS+O.FIELDS],shape,pattern]).astype(np.float32)
        if x.shape[1]!=len(p['feature_names']):raise ValueError('Held-out schema changed')
        matrices.append(x);audits.append(audit)
        with np.load(audit['cache_file']) as z:identities.append(z['trip_identity'].copy())
        d['day']=np.full(len(rows),days.index(day),np.int16);d['source_row']=rows;d['strata']=c['strata'][d['node']]
        arrays.append(d)
    data={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0] if isinstance(arrays[0][k],np.ndarray)}
    np.savez_compressed(root/f'{split}_design.npz',X=np.concatenate(matrices),trip_identity=np.concatenate(identities),**data)
    info=dict(split=split,days=cp['days'][split],source_fingerprints=fingerprints,relation_audits=audits,
              design_sha256=A.file_digest(root/f'{split}_design.npz'),rows=len(data['y']),
              grid_files={day:A.file_digest(root/'grids'/f'{day}.npy') for day in cp['days'][split]})
    if split=='test':info['calibration_sha256']=A.file_digest(root/'calibration.json')
    (root/f'{split}_design.json').write_text(json.dumps(info,indent=2))
