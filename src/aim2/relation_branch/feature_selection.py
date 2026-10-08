"""Training-only redundancy audit and validation-only grouped diagnostics.

Low correlation/importance is NOT a licence to delete a feature. Correlated
signals are tested together, followed by refitting the reduced model. No
calibration/test rows are accepted by the screening entry point.
"""
from __future__ import annotations

import hashlib

import numpy as np

from aim2 import metrics as M


def audit(x, names, protected=()):
    if x.ndim != 2 or x.shape[1] != len(names) or len(names) != len(set(names)) or not len(x):
        raise ValueError('Invalid training feature schema')
    if np.isinf(x).any():
        raise ValueError('Infinite feature')
    keep, removed, signatures, details = [], {}, {}, {}
    protected = set(protected)
    for i, name in enumerate(names):
        col = np.asarray(x[:,i],np.float32).copy()
        finite = np.isfinite(col); values = col[finite]
        unique = np.unique(values)
        details[name] = dict(available_n=int(finite.sum()), missing_fraction=float((~finite).mean()),
                             distinct_finite_n=len(unique))
        col[~finite] = np.nan; col[col == 0] = 0  # canonical NaN/signed zero
        signature = hashlib.sha256(col.tobytes()).hexdigest()
        reason = None
        if not finite.any(): reason = 'all missing in training'
        elif finite.all() and len(unique) == 1: reason = 'constant in training'
        elif signature in signatures: reason = f'exact training duplicate of {signatures[signature]}'
        if reason and name not in protected:
            removed[name] = reason
        else:
            keep.append(i); signatures.setdefault(signature,name)
    return dict(fitted_on='training only; no y used', names=list(names), keep=keep,
                kept_names=[names[i] for i in keep], removed=removed, details=details,
                note='Constant finite values WITH missingness are retained: availability may carry information.')


def apply(x, manifest):
    if x.shape[1] != len(manifest['names']): raise ValueError('Feature schema changed')
    return x[:,manifest['keep']]


def groups(names):
    out = {}
    for i,n in enumerate(names):
        if n.startswith(('ev_strict_','ev_overlap_','ev_skip_')):
            group = 'event_' + n.split('_')[1]
        elif n.startswith('ev_own_'): group = 'own_trend'
        elif n.startswith('ev_'): group = 'event_context'
        elif n.startswith(('node_mean','node_std','route_mean','node_density')): group = 'training_priors'
        elif n.startswith(('lag','rlag','olag','rolag','vlag')): group = 'station_history'
        elif n.startswith(('up_','path_')): group = 'own_upstream'
        elif n.startswith('rev_'): group = 'prediction_revisions'
        elif n.startswith(('hw_','gap_')): group = 'headway'
        else: group = 'official_and_context'
        out.setdefault(group,[]).append(i)
    return out


def ordered(raw):
    """Keep q50 unchanged when enforcing quantile order."""
    q = np.asarray(raw,float).copy()
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError('Invalid quantile predictions')
    q[:,0] = np.minimum(q[:,0],q[:,1]); q[:,2] = np.maximum(q[:,2],q[:,1])
    return q


def scores(y, q):
    q = ordered(q)
    result = M.summarise(y,*q.T)
    result['mean_pinball_s'] = float(np.mean([M.pinball(y,q[:,j],a) for j,a in enumerate(M.ALPHAS)]))
    result['calibration_error_mean_abs'] = float(np.mean([abs(np.mean(y<=q[:,j])-a) for j,a in enumerate(M.ALPHAS)]))
    return result


def grouped_permutation(predict, x, y, names, day, hband, strata, repeats=3, seed=0, split='val'):
    if split != 'val': raise ValueError('Feature screening only accepts validation; never calibration/test')
    baseline = scores(y,predict(x)); rng=np.random.default_rng(seed)
    _, block=np.unique(np.column_stack([day,hband,strata]),axis=0,return_inverse=True)
    partitions=[np.flatnonzero(block==b) for b in np.unique(block)]
    out={}
    for name,columns in groups(names).items():
        deltas=[]
        for _ in range(repeats):
            permutation=np.arange(len(x))
            for ids in partitions: permutation[ids]=rng.permutation(ids)
            changed=x.copy();changed[:,columns]=x[permutation][:,columns]
            q=scores(y,predict(changed))
            deltas.append(q['mean_pinball_s']-baseline['mean_pinball_s'])
        out[name]=dict(columns=[names[i] for i in columns],loss_increases_s=deltas,
                       mean_increase_s=float(np.mean(deltas)))
    return dict(split='val',baseline=baseline,groups=out,
                policy='Joint group permutation within date x horizon x density; diagnostic, not a causal counterfactual.',
                decision='No automatic deletion. Use drop-group refits and date/subgroup checks; correlated substitutes can hide importance.')


def drop_refits(fit_predict, xt, yt, xv, yv, names, day, split='val', strata=None, hband=None):
    """Callback fits on xt/yt, early-stops on xv/yv; labels never cross phases."""
    if split != 'val': raise ValueError('Do not select features on calibration/test')
    all_cols=list(range(len(names)))
    baseline=ordered(fit_predict(all_cols,'full'))
    out={}
    for group,removed in groups(names).items():
        keep=[i for i in all_cols if i not in removed]
        if not keep: continue
        q=ordered(fit_predict(keep,'without_'+group))
        gain=float(np.mean(np.abs(yv-baseline[:,1])-np.abs(yv-q[:,1])))
        pb=float(np.mean([M.pinball(yv,baseline[:,j],a)-M.pinball(yv,q[:,j],a) for j,a in enumerate(M.ALPHAS)]))
        dates={str(d):dict(full=scores(yv[day==d],baseline[day==d]),
                          reduced=scores(yv[day==d],q[day==d])) for d in np.unique(day)}
        subgroups={}
        for label,values in (('density',strata),('horizon',hband)):
            if values is not None:
                subgroups[label]={str(v):dict(full=scores(yv[values==v],baseline[values==v]),
                                              reduced=scores(yv[values==v],q[values==v])) for v in np.unique(values)}
        out[group]=dict(removed=[names[i] for i in removed],MAE_gain_s=gain,mean_pinball_gain_s=pb,
                        reduced=scores(yv,q),by_day=dates,subgroups=subgroups,
                        candidate_to_remove=bool(pb>0 and all(v['reduced']['mean_pinball_s']<=v['full']['mean_pinball_s'] for v in dates.values())))
    return dict(full=scores(yv,baseline),groups=out,
                policy='Positive gain means reduced model better. Candidate flag checks dates only; inspect density/horizon harms before acceptance. Not causal irrelevance or final-test confirmation.')
