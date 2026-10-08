"""V2 frozen-model -> independent calibration -> final-test protocol.

Only this new experiment is advanced. The paused V1 run is read-only.
Each inference job has its own process, avoiding mixed native OpenMP runtimes.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as B
from aim2.relation_branch import event_data as D, event_features as E
from aim2 import lgbm as L, metrics as M, mondrian as C
from aim2.relation_branch import feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

VERSION = 'event-v2-independent-evaluation-v1'
MODELS = ('lgbm', 'stgcn_flat', 'stgcn_event', 'lookup')
CODE = ('event_evaluation.py', 'event_features.py', 'event_data.py', 'event_train.py',
        'event_gnn.py', 'feature_selection.py', 'relation_features.py', 'relation_overlap.py',
        'relation_static.py', 'stgcn.py', 'lgbm.py', 'data.py', 'history.py', 'metrics.py',
        'mondrian.py', 'artifacts.py', 'dataset.py', 'tripfeat.py')


def code_hashes():
    paths = [_impl_path(n) for n in CODE]
    paths.append(Path(__file__).parent.parent / 'reconstruct.py')
    return {p.name: A.file_digest(p) for p in paths}


def initialise(root, seed=0, rounds=1500, epochs=8, held_per_day=50000):
    root = Path(root)
    if (root / 'evaluation_protocol.json').exists():
        p = verify_protocol(root)
        if (seed, rounds, epochs, held_per_day) != tuple(p[k] for k in ('seed', 'rounds', 'epochs', 'held_per_day')):
            raise ValueError('Do not change a frozen evaluation protocol on resume')
        return p
    p, _ = D.load(root)
    if p['smoke_only']:
        raise ValueError('Do not promote a smoke model into a final comparison')
    days = B.experiment_days()
    if any(p['days'][s] != days[s] for s in ('train', 'val')):
        raise ValueError('Need the full fixed train/validation date blocks')
    if min(rounds, epochs, held_per_day) <= 0:
        raise ValueError('Positive budgets required')
    source = Path(p['source'])
    ctx = D.read(source / 'context.json')
    if A.file_digest(source / 'context.npz') != ctx['context_sha256']:
        raise ValueError('Original fitted training context changed')
    result = dict(version=VERSION, days=days, seed=seed, rounds=rounds, epochs=epochs,
                  held_per_day=held_per_day, models=list(MODELS),
                  input_manifest_sha256=A.file_digest(root / 'manifest.json'),
                  data_sha256=p['data_sha256'], implementation=code_hashes(),
                  source_context_sha256=ctx['context_sha256'],
                  source_context_json_sha256=A.file_digest(source / 'context.json'),
                  selection='training-only mechanical audit; no supervised group exclusions in this run',
                  calibration=dict(primary='global', secondary='density_horizon',
                                   minimum_group=C.MIN_GROUP, nominal_coverage=.8,
                                   method='signed one-sided CQR with median anchoring'),
                  created_at=time.time(), limitations=[
                      'Historical test dates were previously inspected: not a fresh confirmatory holdout.',
                      'Single fixed seed; no across-initialisation stability claim.',
                      'Correlated prediction revisions and temporal distribution shifts: no coverage guarantee.',
                      'Original sampled labels, fitted baseline priors and static-index limitations persist.',
                      'Outcome availability at split boundaries is not audited; disjoint issue dates alone are not a deployment simulation.',
                      'GTFS availability and GPS first-confirmation times remain offline replay proxies.',
                      'Feature selection and model selection are frozen before calibration data are opened.',
                      'Epoch budget is fixed in advance; a best epoch at the cap does not establish convergence.'
                  ])
    if p.get('excluded_groups'):
        result['selection'] = 'parent explicit exclusions, then frozen training-only mechanical audit'
    D.write(root / 'evaluation_protocol.json', result)
    return result


def verify_protocol(root):
    root = Path(root); p = D.read(root / 'evaluation_protocol.json')
    if p['version'] != VERSION or p['implementation'] != code_hashes():
        raise ValueError('Frozen V2 implementation changed')
    if A.file_digest(root / 'manifest.json') != p['input_manifest_sha256']:
        raise ValueError('Frozen feature selection changed')
    if A.file_digest(root / 'data.npz') != p['data_sha256']:
        raise ValueError('Training/validation data changed')
    B.validate_split_days(p['days'])
    source = Path(D.read(root / 'manifest.json')['source'])
    for filename, key in (('context.npz', 'source_context_sha256'), ('context.json', 'source_context_json_sha256')):
        if A.file_digest(source / filename) != p[key]:
            raise ValueError('Frozen training context changed')
    return p


def model_dir(root, tag, seed):
    if tag == 'lookup':
        raise ValueError('Lookup is bound to the frozen training rows, not a neural checkpoint')
    return Path(root) / f'{tag}_seed{seed}'


def freeze(root):
    root = Path(root); ep = verify_protocol(root)
    if (root / 'frozen_models.json').exists():
        return verify_frozen(root)
    files = [root / n for n in ('manifest.json', 'evaluation_protocol.json')]
    model_info = {}
    for tag in ep['models']:
        if tag == 'lookup':
            continue
        folder = model_dir(root, tag, ep['seed']); result = D.read(folder / 'result.json')
        if result['status'] != 'validation_complete' or result['input_manifest_sha256'] != ep['input_manifest_sha256']:
            raise ValueError('Model is incomplete or fitted on different features')
        if result['model'] != tag or result['seed'] != ep['seed'] or result['data_sha256'] != ep['data_sha256']:
            raise ValueError('Model identity/seed/data mismatch')
        budget = 'rounds' if tag == 'lgbm' else 'epochs'
        if result['config'][budget] != ep[budget]:
            raise ValueError('Model was fitted using a different training budget')
        if result['calibration_used'] or result['test_used'] or result['kind'] == 'smoke only':
            raise ValueError('Need train/validation-only, non-smoke fitted models')
        for name, digest in result['implementation'].items():
            if ep['implementation'].get(name) != digest:
                raise ValueError('Model was fitted using different implementation')
        hashes = result.get('model_hashes', {'model.pt': result.get('checkpoint_sha256')})
        for name, digest in hashes.items():
            path = folder / name
            if A.file_digest(path) != digest:
                raise ValueError('Selected checkpoint changed')
            files.append(path)
        files += [folder / 'result.json', folder / 'val_raw.npy']
        model_info[tag] = {k: result[k] for k in ('best_epoch', 'best_epoch_at_budget_limit',
                                                'parameters', 'trainable_parameters', 'best_iterations') if k in result}
    frozen = dict(frozen_at=time.time(), files={str(f.relative_to(root)): A.file_digest(f) for f in files},
                  data_sha256=ep['data_sha256'], models=model_info,
                  lookup='deterministic quantile lookup fitted on frozen train rows only')
    D.write(root / 'frozen_models.json', frozen)
    return frozen


def verify_frozen(root):
    root = Path(root); verify_protocol(root)
    if not (root / 'frozen_models.json').exists():
        raise ValueError('Freeze ALL models before held-out data are opened')
    frozen = D.read(root / 'frozen_models.json')
    for name, digest in frozen['files'].items():
        if A.file_digest(root / name) != digest:
            raise ValueError(f'Frozen model artifact changed: {name}')
    return frozen


def gate(root, split):
    if split not in ('cal', 'test'):
        raise ValueError('Only independent calibration and final test here')
    verify_frozen(root)
    if split == 'test':
        verify_calibration(root)


def validate_events(d):
    mask = d['event_mask']; now = d['obs_ts'][:, None]
    if mask.shape != (len(now), 3) or mask.dtype != np.bool_:
        raise ValueError('Bad held-out event mask')
    known, end = d['event_known_ts'], d['event_end_ts']
    if np.any(mask & (~np.isfinite(known) | ~np.isfinite(end) | (known > now) |
                      (end > known) | (end < now - E.WINDOW_S))):
        raise ValueError('Future, stale or unconfirmed held-out event')


def held_part(root, split, day, p, ep, ctx, fitted):
    """One read-only historical day; no fitting or selection on held-out rows."""
    from aim2 import stgcn as S
    folder = root / 'held_parts' / split; folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{day}.npz'; info_path = path.with_suffix('.json')
    frozen_hash = A.file_digest(root / 'frozen_models.json')
    if info_path.exists():
        info = D.read(info_path)
        if info['frozen_models_sha256'] != frozen_hash or A.file_digest(path) != info['data_sha256']:
            raise ValueError('Held-out partial cache is not bound to these models')
        grid = root / 'grids' / f'{day}.npy'
        if A.file_digest(grid) != info['grid_sha256']:
            raise ValueError('Held-out temporal grid changed')
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}, info
    print(f'V2 {split} prepare {day}', flush=True)
    D.write(root / 'pipeline_status.json', dict(stage='prepare_' + split, day=day, updated_at=time.time()))
    full = B.load_days([day]); rng = np.random.default_rng(int(day.replace('-', '')))
    rows = np.sort(rng.choice(len(full['y']), min(ep['held_per_day'], len(full['y'])), replace=False))
    d = {k: v[rows] if isinstance(v, np.ndarray) else v for k, v in full.items()}
    tf = B.load_tripfeat(full, len(ctx['node_ids']), len(ctx['route_ids']))
    if tf is None:
        raise ValueError('Missing baseline trip features; do not weaken this control')
    tf = {k: v[rows] for k, v in tf.items()}
    fingerprints = dict(population_n=len(full['y']), dataset_sha256=A.dataset_digest(full),
                        tripfeat_sha256=A.file_digest(B.OUT_DIR / f'tripfeat_{day}.npz'),
                        history_sha256=A.file_digest(B.OUT_DIR / f'history_{day}.npz'))
    del full
    history = B.load_history([day], len(ctx['node_ids']), len(ctx['route_ids']))
    lag = L.lag_features(d, history, len(ctx['node_ids']), len(ctx['route_ids']))
    base, names = L.build_matrix(d, lag, fitted['node_mean'], fitted['node_std'],
                                np.maximum(fitted['strata'] + 1, 0), fitted['route_mean'], tf)
    if names != p['base_names']:
        raise ValueError('Held-out baseline schema changed')
    del lag, tf
    grid = S.input_grid({'days': [day]}, history, fitted['node_static'])[0]; del history
    grid = ((grid - ctx['grid_mean']) / ctx['grid_std']).astype(np.float16)
    if not np.isfinite(grid).all():
        raise ValueError('Non-finite held-out temporal input')
    grids = root / 'grids'; grids.mkdir(exist_ok=True)
    grid_path = grids / f'{day}.npy'; np.save(grid_path, grid); del grid
    ev, audit = E.build(day, d, rows, ctx['node_ids'], ctx['route_ids'], root / 'event_cache')
    x = E.flatten(base, ev['context'], ev['tokens'], ev['mask'])
    if E.names(names) != p['names']:
        raise ValueError('Held-out event schema changed')
    arrays = {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
    arrays.update(X=x, source_row=rows, strata=fitted['strata'][d['node']],
                  day=np.full(len(rows), sum(ep['days'].values(), []).index(day), np.int16),
                  train=np.zeros(len(rows), bool), event_mask=ev['mask'], event_known_ts=ev['known_ts'],
                  event_end_ts=ev['end_ts'], event_id=ev['event_id'])
    validate_events(arrays)
    np.savez_compressed(path, **arrays)
    info = dict(day=day, split=split, rows=len(rows), source_fingerprints=fingerprints,
                event_audit=audit, frozen_models_sha256=frozen_hash,
                data_sha256=A.file_digest(path), grid_sha256=A.file_digest(grid_path))
    D.write(info_path, info)
    return arrays, info


def prepare_held(root, split):
    root = Path(root); gate(root, split)
    if (root / f'{split}_design.json').exists():
        return load_held(root, split)[0]
    p = D.read(root / 'manifest.json'); ep = verify_protocol(root)
    source = Path(p['source']); ctx = D.read(source / 'context.json')
    if ([n['stop_id'] for n in D.read(B.OUT_DIR / 'nodes.json')] != ctx['node_ids'] or
            D.read(B.OUT_DIR / 'routes.json') != ctx['route_ids']):
        raise ValueError('Current archive identities differ from frozen training indices')
    with np.load(source / 'context.npz') as z:
        fitted = {k: z[k].copy() for k in ('node_mean', 'node_std', 'route_mean', 'strata', 'node_static')}
    parts, infos = [], []
    for day in ep['days'][split]:
        part, info = held_part(root, split, day, p, ep, ctx, fitted)
        parts.append(part); infos.append(info)
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    path = root / f'{split}_design.npz'; np.savez_compressed(path, **data)
    info = dict(split=split, days=ep['days'][split], rows=len(data['y']), parts=infos,
                data_sha256=A.file_digest(path), frozen_models_sha256=A.file_digest(root / 'frozen_models.json'),
                grid_files={v['day']: v['grid_sha256'] for v in infos}, prepared_at=time.time())
    if split == 'test':
        info['calibration_sha256'] = A.file_digest(root / 'calibration.json')
    D.write(root / f'{split}_design.json', info)
    print(f'V2 {split} prepared: {info["rows"]:,} rows', flush=True)
    return info


def load_held(root, split):
    root = Path(root); gate(root, split); ep = verify_protocol(root)
    info = D.read(root / f'{split}_design.json')
    if info['split'] != split or info['days'] != ep['days'][split]:
        raise ValueError('Held-out phase/date identity changed')
    if A.file_digest(root / 'frozen_models.json') != info['frozen_models_sha256']:
        raise ValueError('Held-out input bound to different models')
    if split == 'test' and A.file_digest(root / 'calibration.json') != info['calibration_sha256']:
        raise ValueError('Calibration changed after test preparation')
    if A.file_digest(root / f'{split}_design.npz') != info['data_sha256']:
        raise ValueError('Held-out design changed')
    with np.load(root / f'{split}_design.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    if len(d['y']) != info['rows'] or d['train'].any():
        raise ValueError('Invalid held-out rows')
    validate_events(d)
    p = D.read(root / 'manifest.json')
    if d['X'].shape != (len(d['y']), len(p['names'])):
        raise ValueError('Held-out column schema changed')
    for j, relation in enumerate(E.RELATIONS):
        if 'event_' + relation in p.get('excluded_groups', []):
            d['event_mask'][:, j] = False
    return info, d


def neural_predictions(root, p, d, info, result, folder):
    """Frozen inference; target VALUES do not enter the prediction function."""
    import torch
    from aim2.relation_branch import event_gnn as G, event_train as T
    _, _, core, names, tokens = D.model_inputs(p, d)
    if names != result['normalisation']['names']:
        raise ValueError('Checkpoint feature schema mismatch')
    num, cat, tok = G.transform(core, tokens, d['event_mask'], result['normalisation'])
    # Reuse the tested temporal sampler with an isolated held-out grid root.
    wp = dict(p, source=str(root),
              day_names=sum(D.read(Path(root) / 'evaluation_protocol.json')['days'].values(), []),
              grid_files=info['grid_files'])
    data = dict(d, y=np.zeros(len(d['obs_ts']), np.float32))
    # The held-out runner stores its own grids in root/grids, never the source run.
    windows = T.Windows(wp, data, num, cat, tok, 'val', P=result['config']['P'])
    torch.set_num_threads(2)
    c = result['config']; mode = result['model'].split('_', 1)[1]
    model = G.EventSTGCN(next(iter(windows.grids.values())).shape[-1], result['normalisation'], mode,
                        c['channels'], c['hidden'])
    model.load_state_dict(torch.load(folder / 'model.pt', map_location='cpu', weights_only=True))
    return T.predict(model, windows, c['batch'])


def prediction_path(root, tag, split):
    return Path(root) / 'evaluation' / f'{tag}_{split}_raw.npy'


def verify_prediction(root, tag, split):
    path = prediction_path(root, tag, split); r = D.read(path.with_suffix('.json'))
    if r['tag'] != tag or r['split'] != split or A.file_digest(path) != r['prediction_sha256']:
        raise ValueError('Prediction identity/content changed')
    if r['design_manifest_sha256'] != A.file_digest(Path(root) / f'{split}_design.json'):
        raise ValueError('Prediction row binding changed')
    if r['frozen_models_sha256'] != A.file_digest(Path(root) / 'frozen_models.json'):
        raise ValueError('Prediction model binding changed')
    return r


def infer(root, tag, split):
    root = Path(root); info, d = load_held(root, split); ep = verify_protocol(root)
    if tag not in ep['models']:
        raise ValueError('Unknown frozen model')
    output = prediction_path(root, tag, split); output.parent.mkdir(exist_ok=True)
    if output.with_suffix('.json').exists():
        return verify_prediction(root, tag, split)
    p = D.read(root / 'manifest.json')
    if tag == 'lookup':
        with np.load(root / 'data.npz') as z:
            tr = {k: z[k][z['train']] for k in ('route', 'hband', 'dow', 'sod', 'y')}
        ctx = D.read(Path(p['source']) / 'context.json')
        raw = np.column_stack(L.lookup_baseline(tr, d, len(ctx['route_ids'])))
    elif tag == 'lgbm':
        import lightgbm as lgb
        folder = model_dir(root, tag, ep['seed']); result = D.read(folder / 'result.json')
        x, names, _, _, _ = D.model_inputs(p, d); values = []
        if names != result['feature_names']:
            raise ValueError('LightGBM feature manifest changed')
        for q in (10, 50, 90):
            model = lgb.Booster(model_file=str(folder / f'q{q}.txt'))
            if model.feature_name() != names:
                raise ValueError('LightGBM checkpoint schema changed')
            values.append(model.predict(x, num_threads=2))
        raw = np.column_stack(values)
    else:
        folder = model_dir(root, tag, ep['seed']); result = D.read(folder / 'result.json')
        raw = neural_predictions(root, p, d, info, result, folder)
    if raw.shape != (len(d['y']), 3) or not np.isfinite(raw).all():
        raise ValueError('Missing/non-finite held-out forecasts')
    np.save(output, raw)
    result = dict(tag=tag, split=split, rows=len(raw), prediction_sha256=A.file_digest(output),
                  design_manifest_sha256=A.file_digest(root / f'{split}_design.json'),
                  frozen_models_sha256=A.file_digest(root / 'frozen_models.json'),
                  raw_crossing_n=int(np.any(np.diff(raw, axis=1) < 0, axis=1).sum()),
                  quantile_contract='median anchored: min(q10,q50), unchanged q50, max(q90,q50)')
    D.write(output.with_suffix('.json'), result)
    print(f'V2 {tag} {split}: {len(raw):,} frozen forecasts', flush=True)
    return result


def calibrate(root):
    root = Path(root); info, d = load_held(root, 'cal'); ep = verify_protocol(root)
    if (root / 'calibration.json').exists():
        return verify_calibration(root)
    group = C.combine_groups(d['strata'], d['hband']); shifts = {}; hashes = {}
    for tag in ep['models']:
        r = verify_prediction(root, tag, 'cal')
        raw = F.ordered(np.load(prediction_path(root, tag, 'cal')))
        if len(raw) != len(d['y']):
            raise ValueError('Calibration prediction row mismatch')
        shifts[tag] = C.mondrian_shifts(d['y'], raw[:, 0], raw[:, 2], group, C.DH_GROUPS)
        hashes[tag] = r['prediction_sha256']
    result = dict(shifts=shifts, prediction_hashes=hashes, cal_design_sha256=info['data_sha256'],
                  cal_manifest_sha256=A.file_digest(root / 'cal_design.json'),
                  frozen_models_sha256=A.file_digest(root / 'frozen_models.json'),
                  calibrated_at=time.time(), test_used=False, min_group=C.MIN_GROUP)
    D.write(root / 'calibration.json', result)
    return result


def verify_calibration(root):
    root = Path(root)
    if not (root / 'calibration.json').exists():
        raise ValueError('Fix calibration before ANY test data are opened')
    result = D.read(root / 'calibration.json')
    if result['frozen_models_sha256'] != A.file_digest(root / 'frozen_models.json'):
        raise ValueError('Calibration model binding changed')
    if (result['cal_design_sha256'] != A.file_digest(root / 'cal_design.npz') or
            result['cal_manifest_sha256'] != A.file_digest(root / 'cal_design.json')):
        raise ValueError('Calibration rows changed')
    for tag, digest in result['prediction_hashes'].items():
        if verify_prediction(root, tag, 'cal')['prediction_sha256'] != digest:
            raise ValueError('Calibration predictions changed')
    return result


def score(y, q):
    if not len(y):
        return {'n': 0}
    result = F.scores(y, q)
    result['PICP_abs_error'] = abs(float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))) - .8)
    return result


def subgroup_masks(p, d, ep):
    x = d['X']; names = p['names']; available = d['event_mask'].any(1)
    masks = {'all': np.ones(len(x), bool), 'events_available': available, 'no_events': ~available,
             'query_unmatched': x[:, names.index('ev_query_known')] != 1}
    for j, relation in enumerate(E.RELATIONS):
        present = d['event_mask'][:, j]; prefix = f'ev_{relation}_'
        count = x[:, names.index(prefix + 'candidates')]
        quality = np.minimum(x[:, names.index(prefix + 'target_fraction')], x[:, names.index(prefix + 'source_fraction')])
        age = x[:, names.index(prefix + 'age_s')]
        gps = np.isfinite(x[:, names.index(prefix + 'gps_pace_s_per_km')])
        masks.update({relation + '_available': present,
                      relation + '_one_candidate': present & (count == 1),
                      relation + '_multiple_candidates': present & (count > 1),
                      relation + '_overlap_ge_half': present & (quality >= .5),
                      relation + '_overlap_lt_half': present & (quality < .5),
                      relation + '_age_le_5m': present & (age <= 300),
                      relation + '_age_gt_5m': present & (age > 300),
                      relation + '_gps': present & gps, relation + '_endpoints_only': present & ~gps})
    masks.update({f'density_{name}': d['strata'] == i for i, name in enumerate(('sparse', 'medium', 'dense'))})
    masks['density_unseen'] = d['strata'] < 0
    masks.update({f'horizon_{v[2]}': d['hband'] == i for i, v in enumerate(B.H_BANDS)})
    all_days = sum(ep['days'].values(), [])
    masks.update({f'date_{day}': d['day'] == all_days.index(day) for day in ep['days']['test']})
    return masks


def report(root):
    root = Path(root); info, d = load_held(root, 'test'); ep = verify_protocol(root)
    cal = verify_calibration(root); p = D.read(root / 'manifest.json')
    group = C.combine_groups(d['strata'], d['hband']); masks = subgroup_masks(p, d, ep)
    predictions, reports, outputs = {}, {}, {}
    for tag in ep['models']:
        raw_info = verify_prediction(root, tag, 'test')
        raw = F.ordered(np.load(prediction_path(root, tag, 'test')))
        if len(raw) != len(d['y']):
            raise ValueError('Test prediction row mismatch')
        s = cal['shifts'][tag]['global']
        lo, med, hi, gi = M.apply_conformal(*raw.T, s['q10_down'], s['q90_up'])
        global_q = np.column_stack((lo, med, hi))
        lo, med, hi, mi = C.apply_mondrian(*raw.T, group, cal['shifts'][tag], C.DH_GROUPS)
        schemes = dict(raw=raw, cqr_global=global_q, cqr_mondrian=np.column_stack((lo, med, hi)))
        for q in schemes.values():
            if not np.array_equal(q[:, 1], raw[:, 1]) or np.any(np.diff(q, axis=1) < 0):
                raise ValueError('Calibration changed median or crossed quantiles')
        predictions[tag] = schemes
        reports[tag] = {scheme: {name: score(d['y'][mask], q[mask]) for name, mask in masks.items()}
                        for scheme, q in schemes.items()}
        reports[tag]['output_diagnostics'] = dict(raw=raw_info, cqr_global=gi, cqr_mondrian=mi)
        path = root / 'evaluation' / f'{tag}_test_ordered.npz'; np.savez_compressed(path, **schemes)
        outputs[str(path.relative_to(root))] = A.file_digest(path)
    paired = {}
    for baseline, candidate in (('stgcn_flat', 'stgcn_event'), ('lgbm', 'stgcn_event'), ('lookup', 'lgbm')):
        paired[candidate + '_vs_' + baseline] = {}
        for scheme in ('raw', 'cqr_global', 'cqr_mondrian'):
            a, b = predictions[baseline][scheme], predictions[candidate][scheme]
            compared = {}
            for name, mask in masks.items():
                if not mask.any():
                    continue
                sa, sb = score(d['y'][mask], a[mask]), score(d['y'][mask], b[mask])
                compared[name] = dict(n=int(mask.sum()),
                    MAE_gain_s=float(np.mean(np.abs(d['y'][mask] - a[mask, 1]) - np.abs(d['y'][mask] - b[mask, 1]))),
                    mean_pinball_gain_s=sa['mean_pinball_s'] - sb['mean_pinball_s'],
                    quantile_calibration_error_gain=sa['calibration_error_mean_abs'] - sb['calibration_error_mean_abs'],
                    interval_coverage_error_gain=sa['PICP_abs_error'] - sb['PICP_abs_error'],
                    width_reduction_s=float(np.mean((a[mask, 2] - a[mask, 0]) - (b[mask, 2] - b[mask, 0]))))
            paired[candidate + '_vs_' + baseline][scheme] = compared
    official = {name: dict(n=int(mask.sum()), MAE_median_s=float(np.abs(d['y'][mask]).mean()),
                            pinball_0_5=float(np.abs(d['y'][mask]).mean() / 2))
                for name, mask in masks.items() if mask.any()}
    result = dict(status='complete', completed_at=time.time(), protocol=ep,
                  frozen_models=verify_frozen(root), calibration_sha256=A.file_digest(root / 'calibration.json'),
                  test_design_sha256=info['data_sha256'], test_rows=len(d['y']), official_point=official,
                  reports=reports, paired_gains_positive_is_better=paired, output_hashes=outputs,
                  inference_hashes={t: verify_prediction(root, t, 'test')['prediction_sha256'] for t in ep['models']},
                  uncertainty_note='Paired sample gains and three test-day breakdowns; no independent-row p-values or across-day guarantee.')
    D.write(root / 'evaluation_results.json', result)
    render_report(root, result, p)
    print(f'V2 COMPLETE: {root / "evaluation_results.json"}', flush=True)
    return result


def render_report(root, result, p):
    """Human-readable output generated from the version-bound numerical report."""
    names = dict(lgbm='LightGBM', stgcn_flat='STGCN 时序 + 平展事件',
                 stgcn_event='STGCN 时序 + 事件 GNN', lookup='历史分位数查表')
    ep = result['protocol']; cal = D.read(root / 'cal_design.json')
    lines = ['# V2 单种子：独立校准与最终测试', '',
             '本报告来自固定历史样本的完整四阶段对照，不是新未知时间段的确认性实验。', '',
             f"训练 {p['train_n']:,} 条；验证 {p['val_n']:,} 条；校准 {cal['rows']:,} 条；测试 {result['test_rows']:,} 条。",
             f"候选 {len(p['names'])} 列，训练期机械审计后保留 {len(p['selection']['keep'])} 列；固定 seed={ep['seed']}。",
             '本轮没有执行新一轮监督式特征搜索；字段、模型、归一化先冻结，再独立校准，最后测试。', '',
             '| 阶段 | 发布时刻所属服务日期 |', '| --- | --- |']
    for s in ('train', 'val', 'cal', 'test'):
        lines.append(f"| {s} | {ep['days'][s][0]} 至 {ep['days'][s][-1]} |")
    lines += ['', '## 原始分位数预测', '',
              '单位：损失、MAE、宽度均为秒；q10–q90 名义覆盖率为 80%。', '',
              '| 模型 | pin .1 | pin .5 | pin .9 | 中位 MAE | PICP | 宽度 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for tag, name in names.items():
        m = result['reports'][tag]['raw']['all']
        lines.append(f"| {name} | {m['pinball_0.1']:.2f} | {m['pinball_0.5']:.2f} | {m['pinball_0.9']:.2f} | {m['MAE_median_s']:.1f} | {100*m['PICP']:.2f}% | {m['MPIL_s']:.1f} |")
    official = result['official_point']['all']
    lines += ['', f"官方原始点预测的 MAE 为 {official['MAE_median_s']:.2f} 秒；它没有本实验可评分的 q10–q90 区间。", '',
              '## 独立校准后的概率质量', '',
              '全局 CQR 是预先指定的主对照，密度 × 提前量 CQR 是补充对照；每组不足 2,000 个校准样本时回退全局。',
              'CQR 不改变中位数，因此中位 MAE 和 pinball .5 与原始输出相同。', '',
              '| 模型 | 校准方式 | PICP | 宽度 | 平均 pinball | 三分位覆盖平均绝对偏差 |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for tag, name in names.items():
        for scheme, label in (('cqr_global', '全局'), ('cqr_mondrian', '密度 × 提前量')):
            m = result['reports'][tag][scheme]['all']
            lines.append(f"| {name} | {label} | {100*m['PICP']:.2f}% | {m['MPIL_s']:.1f} | {m['mean_pinball_s']:.2f} | {100*m['calibration_error_mean_abs']:.2f} 百分点 |")
    lines += ['', '## 事件 GNN 对平展神经网络的配对增益', '',
              '正数表示事件 GNN 更好；负数表示平展版本更好。宽度缩小不能脱离覆盖率判断。只有一个种子和三个测试日期，不报告把所有修订行当独立样本的显著性。', '',
              '| 范围（全局 CQR） | MAE 改善秒 | 平均 pinball 改善秒 | 分位覆盖误差改善百分点 |',
              '| --- | ---: | ---: | ---: |']
    paired = result['paired_gains_positive_is_better']['stgcn_event_vs_stgcn_flat']['cqr_global']
    labels = ['all', 'density_sparse', 'density_medium', 'density_dense', 'events_available', 'no_events']
    labels += ['date_' + day for day in ep['days']['test']]
    for label in labels:
        if label in paired:
            m = paired[label]
            lines.append(f"| {label} | {m['MAE_gain_s']:+.3f} | {m['mean_pinball_gain_s']:+.3f} | {100*m['quantile_calibration_error_gain']:+.3f} |")
    lines += ['', '## 模型选择与限制', '']
    for tag, info in result['frozen_models']['models'].items():
        if 'best_epoch' in info:
            lines.append(f"- {names[tag]}：最佳 epoch={info['best_epoch']}；达到预设上限={info['best_epoch_at_budget_limit']}；可训练参数 {info['trainable_parameters']:,}。")
        else:
            lines.append(f"- {names[tag]}：三个分位数的最佳迭代轮数 {info['best_iterations']}。")
    lines += ['', '若最佳 epoch 达到上限，不能据此宣布神经网络已充分收敛。两个神经网络的事件处理分支参数量不同；这不是严格等参数消融。', '',
              '时间相关、分布变化、原始标签重建与基线静态编码限制仍存在；服务日边界的结果可用性尚未审计，不能把本报告当成严格在线部署仿真或 CQR 覆盖保证。',
              '历史测试日期曾被旧实验查看。不得依据本次测试结果再改字段、种子或校准方式，并仍把同一测试当成未见数据。', '',
              f"完整指标、提前量／日期／事件质量子组与输出诊断：[evaluation_results.json]({root / 'evaluation_results.json'})。", '',
              f"冻结模型：[frozen_models.json]({root / 'frozen_models.json'})；独立校准：[calibration.json]({root / 'calibration.json'})；字段清单：[manifest.json]({root / 'manifest.json'})。"]
    (root / 'EVALUATION_REPORT.zh.md').write_text('\n'.join(lines) + '\n')


def child(*args):
    subprocess.run([sys.executable, '-m', *map(str, args)], check=True)


def run(root, stage, seed=0, rounds=1500, epochs=8, held_per_day=50000):
    root = Path(root); ep = initialise(root, seed, rounds, epochs, held_per_day)
    if stage in ('train', 'all'):
        if (root / 'frozen_models.json').exists():
            verify_frozen(root)
        else:
            for tag, mode in (('lgbm', 'lgbm'), ('stgcn_flat', 'flat'), ('stgcn_event', 'event')):
                folder = model_dir(root, tag, ep['seed'])
                if not (folder / 'result.json').exists():
                    if folder.exists():
                        raise ValueError(f'Incomplete fit in {folder}; preserve it and explicitly choose restart handling')
                    D.write(root / 'pipeline_status.json', dict(stage='train', model=tag, updated_at=time.time()))
                    child('aim2.relation_branch.event_train', '--run', root, '--model', mode, '--seed', ep['seed'],
                          '--rounds', ep['rounds'], '--epochs', ep['epochs'])
            freeze(root)
    if stage in ('cal', 'all'):
        prepare_held(root, 'cal')
        for tag in ep['models']:
            D.write(root / 'pipeline_status.json', dict(stage='infer_cal', model=tag, updated_at=time.time()))
            child('aim2.relation_branch.event_evaluation', '--run', root, '--infer', tag, '--split', 'cal')
        calibrate(root)
    if stage in ('test', 'all'):
        prepare_held(root, 'test')
        for tag in ep['models']:
            D.write(root / 'pipeline_status.json', dict(stage='infer_test', model=tag, updated_at=time.time()))
            child('aim2.relation_branch.event_evaluation', '--run', root, '--infer', tag, '--split', 'test')
    if stage in ('report', 'test', 'all'):
        report(root)
        D.write(root / 'pipeline_status.json', dict(stage='complete', updated_at=time.time(),
                                                   result=str(root / 'evaluation_results.json')))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--stage', choices=('train', 'cal', 'test', 'report', 'all'), default='all')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rounds', type=int, default=1500)
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--held-per-day', type=int, default=50000)
    ap.add_argument('--infer', choices=MODELS); ap.add_argument('--split', choices=('cal', 'test'))
    args = ap.parse_args()
    if args.infer:
        if not args.split:
            ap.error('Inference requires an explicit held-out split')
        infer(args.run, args.infer, args.split)
    else:
        try:
            run(args.run, args.stage, args.seed, args.rounds, args.epochs, args.held_per_day)
        except (Exception, KeyboardInterrupt) as exc:
            if args.run.exists():
                D.write(args.run / 'pipeline_status.json', dict(stage='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                                               error=str(exc), updated_at=time.time()))
            raise


if __name__ == '__main__':
    main()
