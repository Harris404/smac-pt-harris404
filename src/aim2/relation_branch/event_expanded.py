"""H2/H3 causal evidence replay, independent of frozen V2/H1 artifacts.

Two vehicles per relation on the final approach, or the unconfirmed path.
An event matching several target sections is kept once, on its best-quality
edge; this is not six independent observations of a single physical event.
No labels enter matching, ranking, path progress or cache fingerprints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_ablation as B, event_data as D
from aim2.relation_branch import event_features as E, relation_features as R, relation_overlap as O
from aim2.relation_branch.relation_static import Archives


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

VERSION = 'causal-multiple-unconfirmed-path-v1'
PATH_FIELDS = ('section_length_m', 'sections_before_target', 'section_end_to_target_m', 'progress_age_s')
TOKEN_FIELDS = E.TOKEN_FIELDS + PATH_FIELDS
SLOTS = 6
ARMS = ('approach1', 'approach2', 'remaining2')
POLICY = dict(version=VERSION, window_s=900, per_relation_vehicles=2, total_slots=6,
              selection='min(overlap fractions)*exp(-age/300), then newest end/known, closest section to target, stable event id',
              dedup='Unique physical event globally per query; distinct source vehicles within each relation.',
              multi_section_event='One best-quality target-section edge per physical event; whole residual never divided.',
              progress='Last known confirmed visit on the same vehicle and GTFS snapshot; NOT exact current position.',
              remaining='Every unconfirmed section from the last confirmed stop to target; no future-position backfill.',
              fallback='Unknown progress, already-confirmed target, or incomplete path geometry: retain approach-only evidence unchanged.',
              h2='approach1 vs approach2, same 67 core columns, no candidate-count features; second slots masked for approach1.',
              h3='approach2 vs remaining2, identical 6-slot maximum and schema; report actual counts and equal-count subset.',
              calibration_used=False, test_used=False, cqr=False, geometry=O.POLICY)
TEXT_FIELDS = ('event_id','source_identity','source_vehicle','target_identity','target_vehicle',
               'source_section','target_section','snapshot')


def hashes():
    paths = (Path(__file__),Path(E.__file__),Path(R.__file__),Path(O.__file__),
             _impl_path('relation_static.py'),Path(__file__).parent.parent/'reconstruct.py')
    return {p.name:A.file_digest(p) for p in paths}


def ranking(row, timestamp, target_index):
    e, ov, ss, ts, section = row
    quality = min(ov.target_fraction,ov.source_fraction)*np.exp(-(timestamp-e.event.end)/300.)
    return -quality,-e.event.end,-e.event.known,target_index-1-section,E.event_id(e)


def select(rows, timestamp, target_index):
    """Joint payload/edge selection without reading source or target residuals."""
    out = [[] for _ in E.RELATIONS]; seen = set(); vehicles = [set() for _ in E.RELATIONS]
    for kind, row in sorted(rows, key=lambda r:ranking(r[1],timestamp,target_index)):
        e = row[0]; eid = E.event_id(e)
        if eid in seen: continue
        # Bind a multi-section event to its best edge before slot allocation.
        seen.add(eid)
        if len(out[kind]) >= 2 or e.event.vehicle in vehicles[kind]: continue
        out[kind].append(row); vehicles[kind].add(e.event.vehicle)
    return out


class State(O.ExpandedEventState):
    def collect(self, timestamp, identity, vehicle, snapshot, meta, index):
        geometry = self.geometry[snapshot.digest]; target_key = (meta.pattern,index)
        if target_key not in geometry.lines: return []
        target = geometry.lines[target_key][0]; out = []
        for sk in geometry.candidates(target):
            line, sm = geometry.lines[sk]
            queue = self.expanded_events.get((snapshot.digest,sk),())
            while queue and queue[0].event.known < timestamp-E.WINDOW_S: queue.popleft()
            usable = [e for e in queue if e.event.known <= timestamp and timestamp-E.WINDOW_S <= e.event.end <= timestamp
                      and e.event.identity != identity and e.event.vehicle and e.event.vehicle != vehicle]
            if not usable: continue
            relation = geometry.relation(target_key,sk)
            if relation is None: continue
            ov, ss, ts = relation
            kind = 0 if sm.segments[sk[1]] == meta.segments[index] else 2 if ss or ts else 1
            out.extend((kind,(e,ov,ss,ts,index)) for e in usable)
        return out

    def query(self, timestamp, identity, snapshot, meta, seq):
        if self.last_known > timestamp: raise ValueError('State contains future information')
        empty = lambda: (np.full((SLOTS,len(TOKEN_FIELDS)),np.nan,np.float32),np.zeros(SLOTS,bool),[None]*SLOTS)
        status = dict(progress_status=0, progress_index=-1, progress_known_ts=np.nan,
                      remaining_sections=0, remaining_length_m=np.nan)
        if identity is None or snapshot is None or meta is None: return empty(),empty(),status
        if snapshot.available > timestamp: raise ValueError('Future GTFS archive')
        idx = [i for i,s in enumerate(meta.stops) if s[0]==seq]
        known, vehicle = self.vehicles.get(identity,(np.nan,''))
        if len(idx)!=1 or idx[0]==0 or not vehicle or not np.isfinite(known) or known>timestamp:
            return empty(),empty(),status
        target_index = idx[0]
        geometry = self.geometry.setdefault(snapshot.digest,O.Geometry(snapshot)); geometry.register(meta)
        if (meta.pattern,target_index-1) not in geometry.lines: return empty(),empty(),status
        own = [v for v in self.visits.get(identity,{}).values() if v.snapshot==snapshot.digest
               and v.vehicle==vehicle and v.known<=timestamp]
        progress = max(own,key=lambda v:v.index) if own else None
        progress_age = timestamp-progress.known if progress else np.nan
        sections = [target_index-1]
        if progress is not None:
            status.update(progress_index=progress.index,progress_known_ts=progress.known)
            if progress.index>=target_index: status['progress_status']=2
            elif any((meta.pattern,i) not in geometry.lines for i in range(progress.index,target_index)):
                status['progress_status']=3
            else:
                sections = list(range(progress.index,target_index))
                status.update(progress_status=1,remaining_sections=len(sections),
                              remaining_length_m=sum(geometry.lines[(meta.pattern,i)][0].length for i in sections))
        # Distance is along available target shape sections, not straight line.
        distances = {}; length = 0.
        for i in reversed(sections):
            distances[i] = length; length += geometry.lines[(meta.pattern,i)][0].length
        final = self.collect(timestamp,identity,vehicle,snapshot,meta,target_index-1)
        remaining = list(final)
        for i in sections[:-1]: remaining.extend(self.collect(timestamp,identity,vehicle,snapshot,meta,i))

        def pack(rows):
            tokens,mask,records = empty()
            for kind, chosen in enumerate(select(rows,timestamp,target_index)):
                for rank,row in enumerate(chosen):
                    e,ov,ss,ts,index = row; slot = 2*kind+rank
                    source = geometry.lines[(e.event.meta.pattern,e.index)][0]
                    bounds = ov.source_start,ov.source_end
                    if bounds not in e.subsegments: e.subsegments[bounds] = O.gps_subsegment(e.trace,source,*bounds)
                    gps = e.subsegments[bounds]
                    if gps is not None and (gps['known']>timestamp or gps['end']>timestamp):
                        raise ValueError('Future GPS subsegment')
                    if gps is not None and gps['end']<timestamp-E.WINDOW_S: gps=None
                    tokens[slot] = (e.event.excess,e.duration,source.length,timestamp-e.event.end,timestamp-e.event.known,
                                    ov.length,ov.target_fraction,ov.source_fraction,ov.target_end_distance,
                                    e.event.meta.route==meta.route,e.event.meta.pattern==meta.pattern,ss,ts,
                                    gps['pace'] if gps else np.nan,timestamp-gps['end'] if gps else np.nan,
                                    geometry.lines[(meta.pattern,index)][0].length,target_index-1-index,distances[index],progress_age)
                    mask[slot]=True
                    records[slot]=dict(event_id=E.event_id(e),source_identity='|'.join(e.event.identity),source_vehicle=e.event.vehicle,
                                       target_identity='|'.join(identity),target_vehicle=vehicle,
                                       source_section=f'{e.event.meta.pattern}:{e.index}',target_section=f'{meta.pattern}:{index}',
                                       known_ts=max(e.event.known,gps['known'] if gps else -np.inf,snapshot.available,known,
                                                    progress.known if progress else -np.inf),end_ts=e.event.end,snapshot=snapshot.digest)
            return tokens,mask,records
        a = pack(final)
        return a,pack(remaining) if len(sections)>1 else a,status


def validate(out, timestamps):
    mask=out['mask']; t=np.asarray(timestamps)[:,None]
    if mask.dtype!=np.bool_ or mask.shape!=(len(t),SLOTS) or out['tokens'].shape!=(len(t),SLOTS,len(TOKEN_FIELDS)):
        raise ValueError('Expanded schema mismatch')
    for key in ('known_ts','end_ts'):
        v=out[key]
        if v.shape!=mask.shape or np.any(mask & (~np.isfinite(v)|(v>t))): raise ValueError('Future event')
    if np.any(mask & ((out['end_ts']<t-E.WINDOW_S)|(out['known_ts']<out['end_ts']))): raise ValueError('Invalid event time')
    for name in ('identity','vehicle'):
        source,target=out['source_'+name],out['target_'+name]
        if np.any(mask & ((source=='')|(target=='')|(source==target))): raise ValueError('Own/unidentified event')
    if not np.isfinite(out['tokens'][mask,:3]).all(): raise ValueError('Missing payload')
    for ids, vehicles, active in zip(out['event_id'],out['source_vehicle'],mask):
        values=ids[active].tolist()
        if len(set(values))!=len(values): raise ValueError('Duplicate physical event')
        for j in range(3):
            v=vehicles[2*j:2*j+2][active[2*j:2*j+2]].tolist()
            if len(set(v))!=len(v): raise ValueError('Repeated vehicle within relation')


def build(day,data,node_ids,route_ids,cache_root):
    root=Path(cache_root);root.mkdir(parents=True,exist_ok=True)
    lo=R._midnight_epoch(day)+4*3600;hi=int(max(data['obs_ts']))
    archives=Archives(R.PKG_DIR,root,hi);cx=None
    try:
        manifest=dict(policy=POLICY,day=day,source_sha256=R.source_fingerprint(data,data['source_row']),
                      implementation=hashes(),archives=archives.manifest(),node_ids=node_ids,route_ids=route_ids,
                      archive_prefix=R.archive_prefix(lo-3*3600,hi+1))
        digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        path=root/f'expanded_{day}_{digest[:16]}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z: out={k:z[k].copy() for k in z.files}
            if str(out['manifest_sha256'])!=digest or not np.array_equal(out['source_row'],data['source_row']):
                raise ValueError('Replay cache changed')
            for arm in ('approach2','remaining2'):
                validate({k:out[arm+'_'+k] for k in ('tokens','mask','known_ts','end_ts')+TEXT_FIELDS},data['obs_ts'])
            return out,json.loads(str(out['audit']))
        cx=sqlite3.connect(f'file:{R.COLLECTOR_DB}?mode=ro',uri=True,timeout=30)
        last=cx.execute('SELECT MAX(obs_ts) FROM poll_log').fetchone()[0] or 0
        if last<=hi: raise ValueError('Need a later collector cycle')
        monitor=time.time()-last<R.STALE_S
        identities,matching=R.match_identities(data,node_ids,route_ids,R.raw_chunks(cx,'stu_rev',
            'obs_ts,trip_id,route_id,start_date,stop_id,stop_seq,pred_arrival,delay',lo,hi+1,monitor))
        n=len(data['obs_ts']); out=dict(source_row=data['source_row'].copy())
        records={arm:{k:[['']*SLOTS for _ in range(n)] for k in TEXT_FIELDS} for arm in ('approach2','remaining2')}
        for arm in records:
            out[arm+'_tokens']=np.full((n,SLOTS,len(TOKEN_FIELDS)),np.nan,np.float32)
            out[arm+'_mask']=np.zeros((n,SLOTS),bool)
            for key in ('known_ts','end_ts'): out[arm+'_'+key]=np.full((n,SLOTS),np.nan)
        for key in ('progress_status','progress_index','progress_known_ts','remaining_sections','remaining_length_m'):
            out[key]=np.full(n,np.nan)
        state=State(archives);updates=iter(R.replay_updates(cx,archives,lo-3*3600,hi,monitor,include_fix=True))
        pending=next(updates,None);mismatch=0;started=time.time()
        for number,i in enumerate(np.argsort(data['obs_ts'],kind='stable')):
            timestamp=int(data['obs_ts'][i])
            while pending is not None and pending[0]<=timestamp:
                state.ingest(*pending);pending=next(updates,None)
            snap=archives.at(timestamp);identity=identities[i];meta=snap.trip(identity[1]) if snap and identity else None
            if meta is not None and not R.aligned_trip(meta,int(data['seq'][i]),node_ids[data['node'][i]],route_ids[data['route'][i]]):
                meta=None;mismatch+=1
            approach,remaining,status=state.query(timestamp,identity,snap,meta,int(data['seq'][i]))
            for arm,value in zip(records,(approach,remaining)):
                out[arm+'_tokens'][i],out[arm+'_mask'][i],audit=value
                for j,row in enumerate(audit):
                    if row is None: continue
                    for key in TEXT_FIELDS: records[arm][key][i][j]=row[key]
                    for key in ('known_ts','end_ts'): out[arm+'_'+key][i,j]=row[key]
            for key,value in status.items():out[key][i]=value
            if (number+1)%5000==0: print(f'{day}: {number+1}/{n} queries, {time.time()-started:.0f}s',flush=True)
        for arm,values in records.items():
            out.update({arm+'_'+k:np.asarray(v,str) for k,v in values.items()})
            validate({k:out[arm+'_'+k] for k in ('tokens','mask','known_ts','end_ts')+TEXT_FIELDS},data['obs_ts'])
        if np.any(np.isfinite(out['progress_known_ts']) & (out['progress_known_ts']>data['obs_ts'])):
            raise ValueError('Future path progress')
        if R.archive_prefix(lo-3*3600,hi+1)!=manifest['archive_prefix']: raise ValueError('Archive changed during replay')
        audit=dict(**matching,manifest=manifest,cache_file=str(path),static_mismatch_n=mismatch,
                   selected={arm:int(out[arm+'_mask'].sum()) for arm in records},
                   progress_status_counts={str(i):int((out['progress_status']==i).sum()) for i in range(4)},
                   future_evidence_n=0,elapsed_s=time.time()-started)
        out.update(audit=np.asarray(json.dumps(audit)),manifest_sha256=np.asarray(digest))
        tmp=path.with_suffix('.part.npz');np.savez_compressed(tmp,**out);tmp.replace(path)
        return out,audit
    finally:
        if cx is not None:cx.close()
        archives.close()


def prepare(source,output):
    source,output=Path(source).resolve(),Path(output).resolve()
    p,d=D.load(source);B.validate_development(p,d)
    columns=B.variants(p)['context_only']; names=[p['names'][i] for i in columns]
    if len(names)!=67: raise ValueError('Expected frozen 67-field core')
    context=D.read(Path(p['source'])/'context.json')
    output.mkdir(parents=True,exist_ok=True)
    protocol=dict(version=VERSION,source=str(source),source_manifest_sha256=A.file_digest(source/'manifest.json'),
                  source_data_sha256=p['data_sha256'],core_names=names,policy=POLICY,implementation=hashes(),
                  days=p['days'],train_n=p['train_n'],val_n=p['val_n'],seed=0,cqr=False,calibration_used=False,test_used=False)
    if (output/'protocol.json').exists():
        if D.read(output/'protocol.json')!=protocol:raise ValueError('Cannot resume changed replay protocol')
    else:D.write(output/'protocol.json',protocol)
    if (output/'manifest.json').exists():raise ValueError('Completed replay is immutable')
    collected=[];audits=[]
    for day in p['days']['train']+p['days']['val']:
        ids=np.flatnonzero(d['day']==p['day_names'].index(day))
        # Narrow the replay API to observable keys, never passing y.
        part={k:d[k][ids] for k in ('obs_ts','route','node','seq','h','delay','source_row')};part['days']=[day]
        print(f'H2/H3 replay {day}: {len(ids)} fixed rows',flush=True)
        ev,audit=build(day,part,context['node_ids'],context['route_ids'],output/'cache');audits.append(audit)
        item={k:ev[k] for k in ('progress_status','progress_index','progress_known_ts','remaining_sections','remaining_length_m')}
        for arm in ('approach2','remaining2'):
            for key in ('tokens','mask','known_ts','end_ts'):item[arm+'_'+key]=ev[arm+'_'+key]
            # Full identities remain in the audited day caches; compact digests
            # bind selected physical events without a multi-GB Unicode tensor.
            item[arm+'_event_id']=np.asarray([[hashlib.sha256(v.encode()).hexdigest()[:32] if v else '' for v in row]
                                            for row in ev[arm+'_event_id']],dtype='U32')
        collected.append((ids,item))
        D.write(output/'status.json',dict(stage='replay',completed_days=[a['manifest']['day'] for a in audits]))
        del ev
    merged={}
    for key in collected[0][1]:
        sample=collected[0][1][key];merged[key]=np.empty((len(d['y']),)+sample.shape[1:],dtype=sample.dtype)
        for ids,item in collected:merged[key][ids]=item[key]
    np.savez_compressed(output/'data.npz',core=d['X'][:,columns],**merged)
    manifest=dict(**protocol,data_sha256=A.file_digest(output/'data.npz'),audits=audits,status='train_val_prepared')
    D.write(output/'manifest.json',manifest);D.write(output/'status.json',dict(stage='replay_complete'))
    return manifest


def load(root):
    root=Path(root);p=D.read(root/'manifest.json')
    if p['version']!=VERSION or p['implementation']!=hashes() or p['cqr'] or p['calibration_used'] or p['test_used']:
        raise ValueError('Expanded train/validation contract changed')
    base,d=D.load(p['source']);B.validate_development(base,d)
    if p['source_data_sha256']!=base['data_sha256'] or A.file_digest(Path(p['source'])/'manifest.json')!=p['source_manifest_sha256']:
        raise ValueError('Frozen rows changed')
    if A.file_digest(root/'data.npz')!=p['data_sha256']:raise ValueError('Expanded data changed')
    with np.load(root/'data.npz',allow_pickle=False) as z:ev={k:z[k].copy() for k in z.files}
    if not np.array_equal(ev['core'],d['X'][:,B.variants(base)['context_only']],equal_nan=True):
        raise ValueError('67-field core changed')
    return p,base,d,ev


def arm_inputs(ev,arm):
    if arm not in ARMS:raise ValueError('Unknown arm')
    src='approach2' if arm=='approach1' else arm
    mask=ev[src+'_mask'].copy();tokens=ev[src+'_tokens'].copy();known=ev[src+'_known_ts'].copy()
    if arm=='approach1':mask[:,1::2]=False
    tokens=np.where(mask[...,None],tokens,np.nan);known=np.where(mask,known,np.nan)
    return tokens,mask,known


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();prepare(args.source,args.output)
