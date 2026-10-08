"""Single-seed, train/validation-only V2 relation drop-and-refit experiment.

No held-out data or CQR artifacts are opened. Existing V2 artifacts are read
only. Reuse the verified full-model validation predictions, refit reductions
with the same rows, quantile objectives and early-stopping budget. This is
exploratory feature selection, not a new confirmatory evaluation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_data as D, event_features as E
from aim2.relation_branch import event_train as T, feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

VERSION = 'event-v2-relation-ablation-v1'
RULE = dict(primary='mean pinball over .1/.5/.9, ordered but uncalibrated',
            minimum_gain_s=.1, subgroup_tolerance_s=.1, minimum_subgroup_n=1000,
            dates='Both validation dates must have non-negative gain.',
            guardrails='Density and horizon marginal groups; gains cannot be worse than -0.1 s.',
            interpretation='Predeclared engineering screen, NOT a significance or equivalence test.')
LABELS = dict(full='完整 V2', baseline='原 65 列基线', context_only='基线＋上下文／本车趋势',
              without_strict='V2 删除严格关系', without_overlap='V2 删除部分重叠',
              without_skip='V2 删除跳站关系', joint_reduction='联合删除候选')


def variants(p):
    """Remove the entire relation, including counts and presence indicators."""
    names = p['names']; keep = p['selection']['keep']; base = set(p['base_names'])
    if p.get('excluded_groups') or not base.issubset(names):
        raise ValueError('Start from the original complete V2 design')
    grouped = F.groups(names)
    relations = {r: set(grouped['event_' + r]) for r in E.RELATIONS}
    all_events = set.union(*relations.values())
    result = dict(full=list(keep), baseline=[i for i in keep if names[i] in base],
                  context_only=[i for i in keep if i not in all_events])
    result.update({f'without_{r}': [i for i in keep if i not in cols] for r, cols in relations.items()})
    if any(not cols for cols in result.values()):
        raise ValueError('Empty feature variant')
    return result


def validate_development(p, d):
    if p['calibration_used'] or p['test_used'] or set(p['days']) != {'train', 'val'}:
        raise ValueError('Only training/validation development data are permitted')
    tr = np.asarray(d['train'])
    if tr.dtype != bool or not tr.any() or tr.all():
        raise ValueError('Need both training and validation rows')
    if set(p['days']['train']) & set(p['days']['val']):
        raise ValueError('Overlapping train/validation dates')
    if max(p['days']['train']) >= min(p['days']['val']):
        raise ValueError('Training dates must precede validation dates')
    for tag, mask in (('train', tr), ('val', ~tr)):
        actual = {p['day_names'][int(i)] for i in np.unique(d['day'][mask])}
        if actual != set(p['days'][tag]):
            raise ValueError('Rows do not match development date partition')
    pairs = np.column_stack([d['day'], d['source_row']])
    if len(np.unique(pairs, axis=0)) != len(pairs):
        raise ValueError('Duplicate development row identity')


def row_losses(y, raw):
    q = F.ordered(raw); delta = np.asarray(y)[:, None] - q
    a = np.array([.1, .5, .9])
    return np.maximum(a * delta, (a - 1) * delta).mean(1)


def score(y, raw):
    if not len(y):
        return dict(n=0)
    result = F.scores(y, raw); q = F.ordered(raw)
    result.update(MAE_median_s=float(np.abs(y - q[:, 1]).mean()),
                  PICP=float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()),
                  MPIL_s=float((q[:, 2] - q[:, 0]).mean()),
                  pre_order_crossed_n=int((np.diff(raw, axis=1) < 0).any(1).sum()))
    return result


def masks(p, d):
    out = {'all': np.ones(len(d['y']), bool)}
    for i in np.unique(d['day']):
        out['day/' + p['day_names'][int(i)]] = d['day'] == i
    for i, name in enumerate(('sparse', 'medium', 'dense')):
        out['density/' + name] = d['strata'] == i
    for i, name in enumerate(('0-5m', '5-15m', '15-30m', '30-60m')):
        out['horizon/' + name] = d['hband'] == i
    counts = d['event_mask'].sum(1)
    out['events/any'] = counts > 0; out['events/none'] = counts == 0
    out['events/one'] = counts == 1; out['events/multiple'] = counts > 1
    for j, rel in enumerate(E.RELATIONS):
        out['available/' + rel] = d['event_mask'][:, j]
    return out


def compare(y, reference, candidate, subsets):
    """Positive gain means the candidate is better, on identical rows."""
    gain = row_losses(y, reference) - row_losses(y, candidate)
    mae_gain = np.abs(y - reference[:, 1]) - np.abs(y - candidate[:, 1])
    result = {}
    for name, mask in subsets.items():
        n = int(mask.sum())
        result[name] = (dict(n=n, mean_pinball_gain_s=float(gain[mask].mean()),
                             MAE_gain_s=float(mae_gain[mask].mean())) if n else dict(n=0))
    return result


def passes(gains, sign=1):
    days = [v for k, v in gains.items() if k.startswith('day/') and v['n']]
    guards = [v for k, v in gains.items() if k.startswith(('density/', 'horizon/'))
              and v['n'] >= RULE['minimum_subgroup_n']]
    return bool(sign * gains['all']['mean_pinball_gain_s'] >= RULE['minimum_gain_s']
                and len(days) >= 2 and all(sign * v['mean_pinball_gain_s'] >= 0 for v in days)
                and all(sign * v['mean_pinball_gain_s'] >= -RULE['subgroup_tolerance_s'] for v in guards))


def group_decision(gains):
    if passes(gains):
        return 'removal_candidate'
    if passes(gains, -1):
        return 'retention_supported_in_validation'
    return 'inconclusive_do_not_auto_delete'


def code_hashes():
    names = ('event_ablation.py', 'event_train.py', 'event_data.py', 'event_features.py',
             'feature_selection.py', 'metrics.py', 'artifacts.py')
    return {n: A.file_digest(_impl_path(n)) for n in names}


def reuse_full(source, p, d, names, seed, rounds, patience):
    """Reload native boosters, prove saved forecasts match this exact val set."""
    import lightgbm as lgb
    folder = source / f'lgbm_seed{seed}'; result = D.read(folder / 'result.json')
    if (result['status'] != 'validation_complete' or result['model'] != 'lgbm'
            or result['seed'] != seed or result['input_manifest_sha256'] != A.file_digest(source / 'manifest.json')
            or result['data_sha256'] != p['data_sha256'] or result['feature_names'] != names
            or result['calibration_used'] or result['test_used']
            or result['config']['rounds'] != rounds or result['config']['patience'] != patience):
        raise ValueError('Full-model reuse contract mismatch')
    for name, digest in result['implementation'].items():
        if A.file_digest(_impl_path(name)) != digest:
            raise ValueError('Full-model implementation changed: ' + name)
    models = []
    for alpha in (10, 50, 90):
        name = f'q{alpha}.txt'
        if A.file_digest(folder / name) != result['model_hashes'][name]:
            raise ValueError('Full-model booster changed')
        models.append(lgb.Booster(model_file=str(folder / name)))
    raw = np.column_stack([m.predict(d['X'][~d['train']][:, p['selection']['keep']], num_threads=2) for m in models])
    if not np.array_equal(raw, np.load(folder / 'val_raw.npy', allow_pickle=False)):
        raise ValueError('Full validation reload differs')
    return raw, result


def initialise(source, output, p, d, seed, rounds, patience):
    spec = dict(version=VERSION, source=str(source), seed=seed, rounds=rounds, patience=patience,
                input_manifest_sha256=A.file_digest(source / 'manifest.json'), data_sha256=p['data_sha256'],
                implementation=code_hashes(), variants=variants(p), rule=RULE, days=p['days'],
                train_n=int(d['train'].sum()), val_n=int((~d['train']).sum()),
                calibration_used=False, test_used=False,
                controls='Same rows, base priors, feature audit, seed, hyperparameters and early-stopping procedure.',
                limitations=['Two validation dates and one seed: no stability/significance guarantee.',
                             'Validation is reused for early stopping and exploratory feature selection.',
                             'Historical held-out dates have already been seen; new confirmation needs unseen dates.',
                             'Feature subsampling changes when columns change; these are pipeline refits, not causal effects.',
                             'Old baseline priors, reconstructed labels and split-boundary limitations persist.'])
    path = output / 'protocol.json'
    if path.exists():
        if D.read(path) != spec:
            raise ValueError('Cannot change an existing ablation protocol')
    else:
        output.mkdir(parents=True, exist_ok=False); D.write(path, spec)
    return spec


def render(output, result):
    text = ['# V2 关系信息：固定单种子训练／验证消融', '',
            '仅用于特征选择。没有读取校准／测试数据，没有拟合或套用 CQR；不能与之前校准后的测试表直接比较。', '',
            f"训练 {result['train_n']:,}、验证 {result['val_n']:,}，seed={result['seed']}。所有模型使用相同样本及训练预算。", '',
            '完整 V2 复用已冻结模型，原生重载后验证预测逐元素一致；其余模型删除字段后重新训练。', '',
            '## 整体结果', '',
            '| 模型 | 实际字段数 | 平均 pinball（秒） | 中位 MAE（秒） | 原始 PICP | 原始区间宽度（秒） |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for tag, r in result['models'].items():
        s = r['scores']['all']
        text.append(f"| {LABELS[tag]} | {len(r['feature_names'])} | {s['mean_pinball_s']:.4f} | {s['MAE_median_s']:.3f} | {s['PICP']:.2%} | {s['MPIL_s']:.2f} |")
    text += ['', '原 65 列基线也应用相同的训练期机械去重，因此实际输入可能少于 65 列。', '',
             '## 关系删除后的配对收益', '',
             '正数表示删除该关系后更好；负数表示保留该关系更好。收益单位：平均 pinball 秒。', '',
             '| 删除关系 | 全体 | 验证日 1 | 验证日 2 | 稀疏站 | 该关系有事件 | 判断 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    translations = dict(removal_candidate='删除候选', retention_supported_in_validation='验证支持保留',
                        inconclusive_do_not_auto_delete='未定，不能自动删除')
    for rel, decision in result['relation_decisions'].items():
        g = result['comparisons']['full_to_without_' + rel]
        day = [v['mean_pinball_gain_s'] for k, v in g.items() if k.startswith('day/')]
        values = [g['all']['mean_pinball_gain_s'], *day, g['density/sparse'].get('mean_pinball_gain_s', float('nan')),
                  g['available/' + rel].get('mean_pinball_gain_s', float('nan'))]
        text.append('| ' + rel + ' | ' + ' | '.join(f'{v:+.4f}' for v in values) + ' | ' + translations[decision] + ' |')
    text += ['', '## 判定约定与限制', '',
             '- 主指标为有序、未校准的平均 pinball；不是单独按 PICP 或某一分位数选择。',
             '- 全体改善至少 0.1 秒、两个验证日期均不恶化、样本数至少 1,000 的密度／提前量层恶化不超过 0.1 秒，才支持删除候选；反向满足则支持保留。',
             '- 这是事前固定的工程筛选门槛，不是统计显著性或等效性检验；不满足不等于没有信息。',
             '- 多个独立删除候选必须额外联合删除重训，不假设其收益可相加。',
             '- 不把十万条相关 ETA 修订当作十万次独立实验。只有两天验证结果，不能保证未来稳定。',
             '- 现有 V2、旧模型、线上 agent 和校准／测试产物保持不变。', '',
             '## 全部配对分层结果', '']
    for key, groups in result['comparisons'].items():
        text += ['### ' + key, '', '| 层 | n | 平均 pinball 收益（秒） | MAE 收益（秒） |', '| --- | ---: | ---: | ---: |']
        for name, g in groups.items():
            if g['n']:
                text.append(f"| {name} | {g['n']} | {g['mean_pinball_gain_s']:+.4f} | {g['MAE_gain_s']:+.4f} |")
        text.append('')
    (output / 'ABLATION_REPORT.zh.md').write_text('\n'.join(text) + '\n')


def run(source, output, seed=0, rounds=1500, patience=50):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents:
        raise ValueError('Use a separate sibling output directory')
    p, d = D.load(source); validate_development(p, d)
    if p['smoke_only']:
        raise ValueError('Do not promote smoke samples into this comparison')
    spec = initialise(source, output, p, d, seed, rounds, patience)
    protocol_hash = A.file_digest(output / 'protocol.json')
    va = ~d['train']; held = {k: d[k][va] for k in ('y', 'day', 'strata', 'hband', 'event_mask')}
    subsets = masks(p, held); forecasts = {}; models = {}

    def fit(tag, columns):
        out = output / tag; names = [p['names'][i] for i in columns]
        if (out / 'result.json').exists():
            r = D.read(out / 'result.json')
            if r['protocol_sha256'] != protocol_hash or r['feature_names'] != names:
                raise ValueError('Changed completed variant')
            if A.file_digest(out / 'val_raw.npy') != r['val_raw_sha256']:
                raise ValueError('Changed validation predictions')
            for name, digest in r.get('model_hashes', {}).items():
                if A.file_digest(out / name) != digest:
                    raise ValueError('Changed reduced booster')
            raw = np.load(out / 'val_raw.npy', allow_pickle=False)
        else:
            out.mkdir(exist_ok=False)
            D.write(output / 'status.json', dict(stage='fitting', variant=tag, started_at=time.time()))
            print(f'Start {tag}: {len(names)} features', flush=True); start = time.time()
            if tag == 'full':
                raw, original = reuse_full(source, p, d, names, seed, rounds, patience)
                details = dict(reused_from=str(source / f'lgbm_seed{seed}'), native_validation_reload_exact=True,
                               config=original['config'], best_iterations=original['best_iterations'])
            else:
                raw, boosters, cfg = T.fit_tree(d['X'][d['train']][:, columns], d['y'][d['train']],
                                                d['X'][va][:, columns], held['y'], names, seed, rounds,
                                                patience, output=out)
                details = dict(config=dict(**cfg, rounds=rounds, patience=patience),
                               best_iterations=[b.best_iteration for b in boosters],
                               model_hashes={f.name: A.file_digest(f) for f in out.glob('q*.txt')})
            np.save(out / 'val_raw.npy', raw)
            r = dict(status='validation_complete', tag=tag, feature_names=names, columns=columns,
                     protocol_sha256=protocol_hash, val_raw_sha256=A.file_digest(out / 'val_raw.npy'),
                     calibration_used=False, test_used=False, elapsed_s=time.time() - start,
                     scores={k: score(held['y'][mask], raw[mask]) for k, mask in subsets.items()}, **details)
            D.write(out / 'result.json', r)
            print(f"Done {tag}: pinball={r['scores']['all']['mean_pinball_s']:.5f}; {r['elapsed_s']:.1f}s", flush=True)
        forecasts[tag] = raw; models[tag] = r

    for tag, columns in spec['variants'].items():
        fit(tag, columns)
    comparisons = {f'full_to_without_{r}': compare(held['y'], forecasts['full'], forecasts['without_' + r], subsets)
                   for r in E.RELATIONS}
    for first, second in (('baseline', 'context_only'), ('baseline', 'full'), ('context_only', 'full')):
        comparisons[first + '_to_' + second] = compare(held['y'], forecasts[first], forecasts[second], subsets)
    decisions = {r: group_decision(comparisons['full_to_without_' + r]) for r in E.RELATIONS}
    remove = [r for r in E.RELATIONS if decisions[r] == 'removal_candidate']
    proposed_tag = 'full'; joint = None
    if remove:
        if len(remove) == 1:
            proposed_tag = 'without_' + remove[0]
        else:
            columns = sorted(set.intersection(*(set(spec['variants']['without_' + r]) for r in remove)))
            existing = next((k for k, v in spec['variants'].items() if v == columns), None)
            tag = existing or 'joint_reduction'
            if not existing:
                fit(tag, columns)
            joint = compare(held['y'], forecasts['full'], forecasts[tag], subsets)
            comparisons['full_to_joint_reduction'] = joint
            if passes(joint):
                proposed_tag = tag
    result = dict(status='complete', seed=seed, train_n=spec['train_n'], val_n=spec['val_n'],
                  protocol_sha256=protocol_hash, models=models, comparisons=comparisons,
                  relation_decisions=decisions, selected_candidate=proposed_tag,
                  candidate_feature_names=models[proposed_tag]['feature_names'],
                  decision_scope='Validation-only removal screen; no existing production or experiment schema changed.',
                  calibration_used=False, test_used=False, completed_at=time.time())
    if A.file_digest(source / 'manifest.json') != spec['input_manifest_sha256'] or A.file_digest(source / 'data.npz') != spec['data_sha256']:
        raise ValueError('Source mutated during ablation')
    if code_hashes() != spec['implementation']:
        raise ValueError('Implementation changed during ablation')
    D.write(output / 'results.json', result); render(output, result)
    D.write(output / 'status.json', dict(stage='complete', completed_at=time.time(), relation_decisions=decisions))
    print('Complete: ' + str(output), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rounds', type=int, default=1500)
    a = ap.parse_args()
    if a.rounds <= 0:
        ap.error('Positive budget required')
    run(a.source, a.output, a.seed, a.rounds)


if __name__ == '__main__':
    main()
