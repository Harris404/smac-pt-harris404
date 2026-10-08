"""Create an independent V2 train/validation design from a frozen sample set.

No old run, checkpoint, GTFS archive, or frozen code is overwritten. A small
audit sample is explicitly marked smoke_only, never a final model comparison.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_features as E, feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.part.json')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def prepare(source, output, days=None, per_day=None, hours=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists(): raise ValueError('Use a new output directory; existing experiments are immutable')
    p=read(source/'protocol.json'); context=read(source/'context.json')
    if p['test_used'] or p['calibration_used']: raise ValueError('Need training/validation source only')
    if A.file_digest(source/'design.npz') != p['design_sha256']: raise ValueError('Source design changed')
    original_days=p['days']['train']+p['days']['val']
    requested=days or original_days
    if not set(requested).issubset(original_days): raise ValueError('No calibration/test dates in feature development')
    if per_day is not None and per_day <= 0: raise ValueError('Positive cap required')
    if hours and not 4 <= hours[0] < hours[1] <= 28: raise ValueError('Hours must lie in the 04:00 service day')
    with np.load(source/'design.npz',allow_pickle=False) as z:
        d={k:z[k].copy() for k in z.files}
    old_x=d.pop('X'); baseline=p['baseline_names']; columns=[p['feature_names'].index(n) for n in baseline]
    selected=[]
    for day in requested:
        ids=np.flatnonzero(d['day']==original_days.index(day))
        if hours:
            t=d['obs_ts'][ids]-E.R._midnight_epoch(day)
            ids=ids[(t>=hours[0]*3600)&(t<hours[1]*3600)]
        if per_day is not None and len(ids)>per_day:
            ids=np.sort(np.random.default_rng(int(day.replace('-',''))).choice(ids,per_day,replace=False))
        selected.extend(ids)
    selected=np.sort(np.asarray(selected,int))
    if not len(selected) or not d['train'][selected].any() or d['train'][selected].all():
        raise ValueError('Both training and validation samples are required')
    base=old_x[selected][:,columns];del old_x
    d={k:v[selected] for k,v in d.items()}
    output.mkdir(parents=True)
    context_rows=np.full((len(selected),len(E.GLOBAL_FIELDS)),np.nan,np.float32)
    tokens=np.full((len(selected),3,len(E.TOKEN_FIELDS)),np.nan,np.float32)
    mask=np.zeros((len(selected),3),bool);known=np.full(mask.shape,np.nan);end=known.copy()
    ids_all=[['']*3 for _ in selected];audits=[]
    for day in requested:
        rows=np.flatnonzero(d['day']==original_days.index(day))
        if not len(rows): continue
        part={k:v[rows] for k,v in d.items()};part['days']=[day]
        print(f'V2 replay {day}: {len(rows)} fixed rows',flush=True)
        ev,audit=E.build(day,part,part['source_row'],context['node_ids'],context['route_ids'],output/'event_cache')
        context_rows[rows],tokens[rows],mask[rows]=ev['context'],ev['tokens'],ev['mask']
        known[rows],end[rows]=ev['known_ts'],ev['end_ts']
        for a,b in enumerate(rows):ids_all[b]=ev['event_id'][a].tolist()
        audits.append(audit)
    matrix=E.flatten(base,context_rows,tokens,mask); names=E.names(baseline)
    protected=['ev_query_known']+[f'ev_{r}_present' for r in E.RELATIONS]
    selection=F.audit(matrix[d['train']],names,protected)
    # Event topology/masks are always retained; removed numeric fields are also
    # hidden from the GNN, so the tabular control is not deprived of information.
    np.savez_compressed(output/'data.npz',X=matrix,event_mask=mask,event_known_ts=known,event_end_ts=end,
                        event_id=np.asarray(ids_all,str),**d)
    grid_files={day:context['grid_files'][day] for day in requested if day in context['grid_files']}
    manifest=dict(version=E.VERSION,status='train_val_prepared',source=str(source),
                  source_design_sha256=p['design_sha256'],source_protocol_sha256=A.file_digest(source/'protocol.json'),
                  grid_files=grid_files,data_sha256=A.file_digest(output/'data.npz'),
                  names=names,base_names=baseline,selection=selection,policy=E.POLICY,
                  days={s:[day for day in original_days if day in requested and day in p['days'][s]] for s in ('train','val')},
                  day_names=original_days,train_n=int(d['train'].sum()),val_n=int((~d['train']).sum()),
                  smoke_only=bool(days or per_day or hours),requested_cap=per_day,requested_hours=hours,
                  audits=audits,calibration_used=False,test_used=False,
                  limitations=['Original baseline and reconstruction limitations persist.',
                               'Feature selection uses training; supervised screening uses validation, never calibration/test.',
                               'Representative event selection deliberately discards additional events; candidates count is retained.',
                               'No raw shape/pattern category IDs, pooled event quantiles or unbounded own-trend ratios.'])
    write(output/'manifest.json',manifest)
    print(f'V2 prepared: {matrix.shape[1]} proposed, {len(selection["keep"])} retained features; {output}',flush=True)
    return manifest


def load(root):
    root=Path(root);p=read(root/'manifest.json')
    if p['version']!=E.VERSION or p['calibration_used'] or p['test_used']:
        raise ValueError('Not a V2 train/validation dataset')
    if A.file_digest(root/'data.npz')!=p['data_sha256']:raise ValueError('V2 design changed')
    for audit in p.get('audits',[]):
        for name,digest in audit['manifest']['implementation'].items():
            source=(Path(__file__).parent.parent/name if name=='reconstruct.py' else _impl_path(name))
            if A.file_digest(source)!=digest:raise ValueError(f'Feature implementation changed since replay: {name}')
    with np.load(root/'data.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    if len(d['X'])!=p['train_n']+p['val_n'] or d['X'].shape[1]!=len(p['names']):
        raise ValueError('Invalid V2 rows')
    if np.any(d['event_mask'] & (~np.isfinite(d['event_known_ts']) | (d['event_known_ts']>d['obs_ts'][:,None]))):
        raise ValueError('Future event in design')
    if np.any(d['event_mask'] & (~np.isfinite(d['event_end_ts']) | (d['event_end_ts']>d['event_known_ts']) |
                                (d['event_end_ts']<d['obs_ts'][:,None]-E.WINDOW_S))):
        raise ValueError('Invalid event time in design')
    d['event_mask']=d['event_mask'].copy()
    for j,relation in enumerate(E.RELATIONS):
        if 'event_'+relation in p.get('excluded_groups',[]):d['event_mask'][:,j]=False
    return p,d


def model_inputs(p,d):
    """Apply the SAME training-only removals to flat and graph inputs."""
    x=d['X'].copy();names=p['names'];keep=p['selection']['keep']
    dropped=sorted(set(range(len(names)))-set(keep));x[:,dropped]=np.nan
    tokens=np.stack([x[:,[names.index(f'ev_{r}_{f}') for f in E.TOKEN_FIELDS]] for r in E.RELATIONS],axis=1)
    slot_names={f'ev_{r}_{f}' for r in E.RELATIONS for f in ('present',)+E.TOKEN_FIELDS}
    core=[i for i in keep if names[i] not in slot_names]
    return x[:,keep],[names[i] for i in keep],x[:,core],[names[i] for i in core],tokens


def select_groups(source,output,excluded):
    """Explicit selection creates a new experiment; never rewrites a result.

No automatic promotion of a low importance score to a deletion decision.
Event-group removal also removes its edges from both neural controls.
"""
    source,output=Path(source).resolve(),Path(output).resolve();p,_=load(source)
    if output.exists():raise ValueError('Use a new selected-feature experiment directory')
    existing=set(p.get('excluded_groups',[]));excluded=existing|set(excluded)
    groups=F.groups(p['names'])
    if not excluded.issubset(groups):raise ValueError('Unknown feature group')
    removed={i for group in excluded for i in groups[group]}
    selection=p['selection'];selection['keep']=[i for i in selection['keep'] if i not in removed]
    selection['kept_names']=[p['names'][i] for i in selection['keep']]
    if not selection['keep']:raise ValueError('Cannot remove all features')
    selection['removed'].update({p['names'][i]:'explicit group exclusion after development decision' for i in removed})
    p.update(excluded_groups=sorted(excluded),parent_manifest_sha256=A.file_digest(source/'manifest.json'))
    output.mkdir(parents=True);shutil.copyfile(source/'data.npz',output/'data.npz')
    write(output/'manifest.json',p);return p


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--source-run',type=Path);source.add_argument('--select-from',type=Path)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--drop-groups',nargs='*',default=[])
    ap.add_argument('--days',nargs='+');ap.add_argument('--per-day',type=int)
    ap.add_argument('--hours',nargs=2,type=int)
    a=ap.parse_args()
    if a.select_from:
        if a.days or a.per_day or a.hours:ap.error('Selection reuses exactly the parent rows')
        select_groups(a.select_from,a.output,a.drop_groups)
    else:
        if a.drop_groups:ap.error('Prepare first; select explicit groups in a new child run')
        prepare(a.source_run,a.output,a.days,a.per_day,a.hours)


if __name__=='__main__':main()
