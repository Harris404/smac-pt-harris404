"""Matched LightGBM relation-feature screening on TRAIN/VAL ONLY.

python -m aim2.relation_branch.relation_diagnostic --train-per-day 25000 --val-per-day 50000

The baseline retains ALL current scalar/trip/history features. Static/own
features are separated from cross-vehicle section events in a third arm.
This is a sampled exploratory experiment, not replacement final-test scores.
No calibration or test dataset/label is opened, and no CQR is fitted.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as D, lgbm as L, metrics as M
from aim2.relation_branch import relation_features as R
from aim2.relation_branch import relation_overlap as O

VARIANTS = ('baseline', 'static_own', 'relations')
EXPANDED_VARIANTS = VARIANTS + ('overlap', 'overlap_skip')


def variant_columns(variant, names, baseline_names):
    if variant not in EXPANDED_VARIANTS:
        raise ValueError(f'Unknown feature arm: {variant}')
    allowed = set(baseline_names)
    if variant != 'baseline':
        allowed.update(R.STATIC_FIELDS + R.OWN_FIELDS + ('rel_shape', 'rel_pattern'))
    if variant in ('relations', 'overlap', 'overlap_skip'):
        allowed.update(R.OTHER_FIELDS)
    if variant in ('overlap', 'overlap_skip'):
        allowed.update(O.PARTIAL_FIELDS)
    if variant == 'overlap_skip':
        allowed.update(O.SKIP_FIELDS)
    if not allowed.issubset(names):
        raise ValueError('Feature arm is missing required columns')
    return [i for i, name in enumerate(names) if name in allowed]


def availability_masks(x, names):
    strict = x[:, names.index('rel_15m_n')] > 0
    masks = {'other_vehicle_available': strict, 'other_vehicle_unavailable': ~strict}
    if 'overlap_15m_n' in names:
        partial, skip = (x[:, names.index(k)] > 0 for k in ('overlap_15m_n', 'skip_15m_n'))
        masks.update(partial_available=partial, skip_available=skip,
                     expanded_available=strict | partial | skip,
                     newly_covered=~strict & (partial | skip),
                     gps_subsegment_available=(x[:, names.index('overlap_15m_gps_subsegment_n')] > 0) |
                                              (x[:, names.index('skip_15m_gps_subsegment_n')] > 0))
    return masks


def subset(data, index):
    return {k: v[index] if isinstance(v, np.ndarray) else v for k, v in data.items()}


def encode_ids(values, train):
    """Do not use validation identities to fit the category dictionary."""
    mapping = {s: i for i, s in enumerate(sorted(set(values[train]) - {''}))}
    return np.asarray([mapping.get(s, np.nan) for s in values], np.float32), mapping


def prepare(args, output):
    expanded = getattr(args, 'expanded_relations', False)
    fields = R.FIELDS + O.FIELDS if expanded else R.FIELDS
    days = {s: D.split_days(s) for s in ('train', 'val')}
    if not days['train'] or not days['val'] or max(days['train']) >= min(days['val']):
        raise ValueError('Need chronological, disjoint train/validation days')
    nodes = json.loads((D.OUT_DIR / 'nodes.json').read_text())
    node_ids = [n['stop_id'] for n in nodes]
    routes = json.loads((D.OUT_DIR / 'routes.json').read_text())
    # Exact current training-prior recipe, fitted on the original training pool.
    full_train = D.load_days(days['train'])
    node_mean, node_std, _, route_mean = L.target_encoding(full_train, len(nodes), len(routes))
    del full_train
    strata, density_info = D.density_strata(days['train'], len(nodes))
    density = np.maximum(strata + 1, 0).astype(np.float32)
    parts, matrices, extras, shapes, patterns, trip_ids, audits, fingerprints = [], [], [], [], [], [], [], {}
    base_names = None
    all_days = days['train'] + days['val']
    for i, day in enumerate(all_days):
        full = D.load_days([day])
        cap = args.train_per_day if day in days['train'] else args.val_per_day
        rng = np.random.default_rng(int(day.replace('-', '')))
        rows = np.sort(rng.choice(len(full['y']), min(cap, len(full['y'])), replace=False))
        d = subset(full, rows)
        tf = D.load_tripfeat(full, len(nodes), len(routes))
        if tf is None:
            raise ValueError('Current-baseline trip features are required; refusing a weakened control')
        tf = {k: v[rows] for k, v in tf.items()}
        fingerprints[day] = {'dataset_sha256': A.dataset_digest(full), 'population_n': len(full['y']),
                             'tripfeat_sha256': A.file_digest(D.OUT_DIR / f'tripfeat_{day}.npz'),
                             'history_sha256': A.file_digest(D.OUT_DIR / f'history_{day}.npz')}
        del full
        history = D.load_history([day], len(nodes), len(routes))
        lag = L.lag_features(d, history, len(nodes), len(routes))
        matrix, names = L.build_matrix(d, lag, node_mean, node_std, density, route_mean, tf)
        if base_names is not None and names != base_names:
            raise ValueError('Baseline feature schema changed between days')
        base_names = names
        del history, lag, tf
        features, shape, pattern, audit = R.build(day, d, rows, node_ids, routes, expanded=expanded)
        with np.load(audit['cache_file'], allow_pickle=False) as z:
            trip_ids.append(z['trip_identity'].copy())
        matrices.append(matrix)
        extras.append(np.column_stack([features[k] for k in fields]).astype(np.float32))
        shapes.append(shape); patterns.append(pattern); audits.append(audit)
        d['day'] = np.full(len(rows), i, np.int16)
        d['source_row'] = rows
        parts.append(d)
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0] if isinstance(parts[0][k], np.ndarray)}
    train = data['day'] < len(days['train'])
    shape, shape_map = encode_ids(np.concatenate(shapes), train)
    pattern, pattern_map = encode_ids(np.concatenate(patterns), train)
    names = base_names + list(fields) + ['rel_shape', 'rel_pattern']
    matrix = np.column_stack([np.concatenate(matrices), np.concatenate(extras), shape, pattern])
    # New unique output directory; old models, predictions and caches are untouched.
    np.savez_compressed(output / 'design.npz', X=matrix, train=train, strata=strata[data['node']],
                        trip_identity=np.concatenate(trip_ids), **data)
    protocol = {'kind': 'sampled exploratory train/validation LightGBM feature ablation', 'days': days,
                'calibration_used': False, 'test_used': False, 'feature_names': names, 'baseline_names': base_names,
                'config': vars(args), 'source_fingerprints': fingerprints, 'relation_audits': audits,
                'density': density_info, 'shape_categories_train_only': shape_map,
                'pattern_categories_train_only': pattern_map,
                'priors': 'existing LightGBM recipe, full original training days only',
                'quantile_output': 'cumulative maximum, identical to current aim2/lgbm.py',
                'design_sha256': A.file_digest(output / 'design.npz'),
                'implementation': {p.name: A.file_digest(p) for p in
                    (Path(__file__), Path(L.__file__), Path(D.__file__), Path(R.__file__),
                     Path(R.__file__).with_name('relation_static.py'))},
                'limits': ['Validation is used for early stopping and exploratory screening; not an unbiased final test.',
                           'Only two validation days; trip bootstrap cannot establish across-day significance.',
                           'Baseline/labels retain their pre-existing timing, GTFS-index and reconstruction limitations.',
                           'Archive availability uses preserved mtime/release proxy, not measured ingestion commits.',
                           'No claim of causal delay propagation or CQR coverage guarantees.']}
    protocol['variants'] = list(EXPANDED_VARIANTS if expanded else VARIANTS)
    if expanded:
        protocol['expansion_policy'] = O.POLICY
        protocol['implementation']['relation_overlap.py'] = A.file_digest(Path(O.__file__))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2, allow_nan=False))
    return protocol


def paired_gain(y, baseline, candidate, trip_ids, seed):
    delta = np.abs(y - baseline[:, 1]) - np.abs(y - candidate[:, 1])
    loss_gain = [M.pinball(y, baseline[:, k], a) - M.pinball(y, candidate[:, k], a)
                 for k, a in enumerate(M.ALPHAS)]
    result = {'n': len(y), 'MAE_gain_s': float(delta.mean()),
              'mean_pinball_gain_s': float(np.mean(loss_gain))}
    valid = trip_ids != ''
    _, group = np.unique(trip_ids[valid], return_inverse=True)
    if len(group):
        sums = np.bincount(group, weights=delta[valid]); counts = np.bincount(group)
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(300):
            idx = rng.integers(0, len(counts), len(counts))
            boot.append(sums[idx].sum() / counts[idx].sum())
        result.update(trip_clusters=len(counts), cluster_rows_n=int(valid.sum()),
                      trip_cluster_MAE_gain_95ci_s=np.quantile(boot, [.025, .975]).tolist(),
                      cluster_ci_scope='within the observed validation dates, excluding ambiguous/unmatched identities')
    return result


def fit(output, protocol):
    import lightgbm as lgb
    started = time.time()
    if protocol['test_used'] or protocol['calibration_used']:
        raise ValueError('Screening must not use calibration/test')
    if A.file_digest(output / 'design.npz') != protocol['design_sha256']:
        raise ValueError('Design changed after preparation')
    with np.load(output / 'design.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    x, train = d.pop('X'), d.pop('train')
    val, names = ~train, protocol['feature_names']
    args = protocol['config']
    cfg = dict(objective='quantile', learning_rate=.05, num_leaves=127, min_data_in_leaf=200,
               feature_fraction=.9, bagging_fraction=.8, bagging_freq=1,
               num_threads=args['threads'], verbose=-1, deterministic=True, force_col_wise=True)
    reports, forecasts, importance = {}, {}, {}
    day_names = protocol['days']['train'] + protocol['days']['val']
    variants = protocol.get('variants', VARIANTS)
    available = availability_masks(x[val], names)
    for variant in variants:
        columns = variant_columns(variant, names, protocol['baseline_names'])
        schema = [names[i] for i in columns]
        xt, xv = x[train][:, columns], x[val][:, columns]
        cat = [schema.index(k) for k in ('route', 'hband', 'dow', 'rel_direction', 'rel_shape', 'rel_pattern') if k in schema]
        reports[variant], importance[variant] = [], {}
        for seed in args['seeds']:
            pred, iterations = [], []
            for alpha in M.ALPHAS:
                ds = lgb.Dataset(xt, d['y'][train], feature_name=schema, categorical_feature=cat)
                vs = lgb.Dataset(xv, d['y'][val], reference=ds, categorical_feature=cat)
                model = lgb.train({**cfg, 'alpha': alpha, 'seed': seed, 'bagging_seed': seed,
                                   'feature_fraction_seed': seed}, ds, num_boost_round=args['rounds'], valid_sets=[vs],
                                  callbacks=[lgb.early_stopping(args['patience'], verbose=False)])
                pred.append(model.predict(xv, num_threads=args['threads']))
                iterations.append(model.best_iteration)
                tag = f'{variant}_seed{seed}_q{int(alpha*100)}'
                model.save_model(str(output / f'{tag}.txt'))
                importance[variant][tag] = sorted(zip(schema, model.feature_importance('gain').tolist()),
                                                  key=lambda p: -p[1])
            raw = np.column_stack(pred)
            q = np.maximum.accumulate(raw, axis=1).astype(np.float32)
            tag = f'{variant}_seed{seed}'
            forecasts[tag] = q
            report = M.report(tag, d['y'][val], *q.T, d['strata'][val], d['hband'][val],
                              [b[2] for b in D.H_BANDS], d['day'][val], day_names)
            report.update(seed=seed, best_iterations=iterations, n_features=len(schema),
                          raw_crossing_n=int(np.any(np.diff(raw, axis=1) < 0, axis=1).sum()))
            for label, mask in available.items():
                report[label] = M.summarise(d['y'][val], *q.T, mask)
            reports[variant].append(report)
            print(f'{tag}: {report["overall"]}; iterations={iterations} ({time.time()-started:.0f}s)', flush=True)
            # Checkpoint progress without marking the overall experiment complete.
            (output / 'progress.json').write_text(json.dumps(reports, indent=2))
    paired = {}
    masks = {'all': np.ones(val.sum(), bool), **available}
    masks.update({day: d['day'][val] == i for i, day in enumerate(day_names) if day in protocol['days']['val']})
    masks.update({f'density_{name}': d['strata'][val] == i for i, name in enumerate(('sparse', 'medium', 'dense'))})
    masks.update({f'horizon_{b[2]}': d['hband'][val] == i for i, b in enumerate(D.H_BANDS)})
    comparisons = [('baseline', 'static_own'), ('baseline', 'relations'), ('static_own', 'relations')]
    comparisons += [('relations', 'overlap'), ('overlap', 'overlap_skip'), ('relations', 'overlap_skip')]
    for base, added in comparisons:
        if base not in variants or added not in variants:
            continue
        key = f'{added}_minus_{base}'
        paired[key] = []
        for seed in args['seeds']:
            paired[key].append({'seed': seed, 'groups': {
                label: paired_gain(d['y'][val][mask], forecasts[f'{base}_seed{seed}'][mask],
                                   forecasts[f'{added}_seed{seed}'][mask], d['trip_identity'][val][mask], seed)
                for label, mask in masks.items() if mask.any()}})
    np.savez_compressed(output / 'validation_predictions.npz', **forecasts,
                        **{k: v[val] for k, v in d.items()})
    result = {'status': 'complete', 'protocol': protocol, 'training_n': int(train.sum()), 'validation_n': int(val.sum()),
              'reports': reports, 'paired_gains_positive_is_better': paired, 'feature_gain_importance': importance,
              'fit_elapsed_s': time.time() - started}
    (output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f'complete: {output / "results.json"}', flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-per-day', type=int, default=25000)
    ap.add_argument('--val-per-day', type=int, default=50000)
    ap.add_argument('--rounds', type=int, default=1500)
    ap.add_argument('--patience', type=int, default=50)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--expanded-relations', action='store_true',
                    help='Add directed partial-overlap and relative skip-stop evidence arms; preserve strict control')
    ap.add_argument('--resume', type=str, help='Existing prepared relation_signal directory; use its frozen config')
    args = ap.parse_args()
    if min(args.train_per_day, args.val_per_day, args.rounds, args.patience, args.threads) <= 0:
        ap.error('Budgets must be positive')
    if args.resume:
        output = Path(args.resume)
        if (output / 'results.json').exists():
            ap.error('Completed results are immutable; start a new experiment')
        protocol = json.loads((output / 'protocol.json').read_text())
    else:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        output = D.OUT_DIR / 'diagnostics' / f'relation_signal_{stamp}'
        output.mkdir(parents=True, exist_ok=False)
        print(f'output: {output}', flush=True)
        protocol = prepare(args, output)
    if not args.prepare_only:
        fit(output, protocol)


if __name__ == '__main__':
    main()
