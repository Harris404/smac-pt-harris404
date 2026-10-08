"""Adopt the 67-field raw baseline, then H1 train/validation gate ablation.

H2 (multiple vehicles) and H3 (remaining path) are separate registered stages,
not silently activated by this driver. No real calibration/test data are read.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_ablation as B, event_data as D
from aim2.relation_branch import event_features as E, event_train as T, feature_selection as F


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

PROFILE = _impl_path('RESEARCH_PROFILE.json')
CODE = ('graph_research.py', 'graph_reject.py', 'event_ablation.py', 'event_data.py', 'event_features.py',
        'event_gnn.py', 'event_train.py', 'feature_selection.py', 'stgcn.py', 'metrics.py')


def hashes():
    return {n: A.file_digest(_impl_path(n)) for n in CODE}


def adopt(source, ablation, output, epochs=16):
    source, ablation, output = (Path(p).resolve() for p in (source, ablation, output))
    p, d = D.load(source); B.validate_development(p, d)
    ap = D.read(ablation / 'protocol.json'); ar = D.read(ablation / 'context_only' / 'result.json')
    columns = B.variants(p)['context_only']; names = [p['names'][i] for i in columns]
    if (len(names) != 67 or ar['feature_names'] != names or ar['columns'] != columns
            or ap['input_manifest_sha256'] != A.file_digest(source / 'manifest.json')
            or ap['data_sha256'] != p['data_sha256'] or ap['seed'] != 0
            or ar['protocol_sha256'] != A.file_digest(ablation / 'protocol.json')
            or ar['calibration_used'] or ar['test_used'] or epochs <= 0):
        raise ValueError('Not the verified 67-field single-seed baseline')
    if output.exists():
        raise ValueError('Use a new research directory')
    output.mkdir(parents=True)
    selected = output / 'baseline67'
    bp = D.select_groups(source, selected, ['event_' + r for r in E.RELATIONS])
    if bp['selection']['kept_names'] != names:
        raise ValueError('67-field selection changed')
    model = selected / 'lgbm_seed0'; model.mkdir()
    for name, digest in {**ar['model_hashes'], 'val_raw.npy': ar['val_raw_sha256']}.items():
        src = ablation / 'context_only' / name
        if A.file_digest(src) != digest:
            raise ValueError('Baseline artifact changed')
        shutil.copyfile(src, model / name)
    result = T.manifest(selected, model, 'lgbm', 0, bp, ar['config'])
    result.update(feature_names=names, metrics=ar['scores']['all'], best_iterations=ar['best_iterations'],
                  model_hashes=ar['model_hashes'], reused_from=str(ablation / 'context_only'),
                  original_result_sha256=A.file_digest(ablation / 'context_only' / 'result.json'),
                  val_raw_sha256=ar['val_raw_sha256'], postprocessing='raw ordered quantiles only; CQR disabled')
    D.write(model / 'result.json', result)
    # Native LightGBM verification is confined to this initialization process;
    # later Torch fitting/reporting does not initialise the other native runtime.
    import lightgbm as lgb
    q67 = np.column_stack([lgb.Booster(model_file=str(model / f'q{a}.txt')).predict(
        d['X'][~d['train']][:, columns], num_threads=2) for a in (10, 50, 90)])
    if not np.array_equal(q67, np.load(model / 'val_raw.npy', allow_pickle=False)):
        raise ValueError('67-field native model reload differs')
    q117, _ = B.reuse_full(source, p, d, p['selection']['kept_names'], 0, 1500, 50)
    np.save(output / 'lgbm117_val_raw.npy', q117)
    protocol = dict(version='graph-research-h1-v1', source=str(source), baseline=str(selected), seed=0,
                    source_manifest_sha256=A.file_digest(source / 'manifest.json'), data_sha256=p['data_sha256'],
                    baseline_manifest_sha256=A.file_digest(selected / 'manifest.json'),
                    baseline_result_sha256=A.file_digest(model / 'result.json'), implementation=hashes(),
                    full_tabular_val_sha256=A.file_digest(output / 'lgbm117_val_raw.npy'),
                    native_tabular_reloads_exact=True,
                    days=p['days'], train_n=p['train_n'], val_n=p['val_n'], core_feature_names=names,
                    cqr=False, calibration_used=False, test_used=False,
                    h1=dict(hypothesis='A zero-message null neighbour improves rejection of low-quality evidence.',
                            variants=['forced', 'reject'], epochs=epochs, patience=3, channels=16, hidden=32,
                            batch=8, lr=.001, P=12, selection_rule=B.RULE,
                            fairness='Identical rows, evidence, parameters, initial weights, optimiser and training budget; only null-neighbour option differs.',
                            input='67 common columns + identical V2 event records/counts in both research arms; full 117-column LightGBM also receives these events.',
                            quality='low_only: every available event has min overlap fraction <0.5 or age >600s; good_any: fraction>=0.8, age<=120s and continuous GPS pace present.'),
                    h2=dict(status='registered_not_implemented', hypothesis='Multiple distinct source vehicles add information beyond top-1.',
                            comparison='Same target interval and 15-minute window: K=1 versus K=2 per relation; source vehicle and event deduplication; identical top-K records for LightGBM and neural controls.',
                            guard='Do not duplicate one vehicle to manufacture more observations; rank by geometry/freshness without target labels or source delay.'),
                    h3=dict(status='registered_not_implemented', hypothesis='Evidence on unconfirmed remaining route sections adds information beyond the final approach interval.',
                            comparison='Final approach versus ordered remaining sections at matched event budget, with relative section position/distance and availability masks for every control.',
                            guard='Use only position/progress available at issue time; unknown progress stays missing. Do not backfill future GPS or invent subsegment residuals.'),
                    confirmation=dict(status='locked_until_models_and_features_frozen', dates=None,
                                      primary='raw model metrics first; any later independent calibration reported separately for every compared model',
                                      requirements=['New unseen time blocks after development freeze; no old test reuse.',
                                                    'Audit label-known times at train/validation/calibration/test boundaries before opening a confirmation stage.',
                                                    'Freeze raw model/feature hashes before assigning calibration and test blocks.']),
                    limitations=['One seed and two reused validation dates: exploratory, not confirmation.',
                                 'Null attention is an architectural option, not itself a claim of methodological novelty.',
                                 'Attention weights are not ground-truth relevance or causal explanations.',
                                 'The baseline dataset still carries stored old event arrays, but baseline inputs and graph masks exclude them; no online speed claim.'],
                    created_at=time.time())
    D.write(output / 'protocol.json', protocol)
    D.write(PROFILE, dict(run=str(output), baseline=str(selected), default_feature_count=67,
                         cqr=False, scope='offline research only; live agent unchanged',
                         protocol_sha256=A.file_digest(output / 'protocol.json')))
    return protocol


def load(root):
    root = Path(root); ep = D.read(root / 'protocol.json')
    if ep['implementation'] != hashes() or ep['cqr'] or ep['calibration_used'] or ep['test_used']:
        raise ValueError('Research protocol changed or held-out data enabled')
    p, d = D.load(ep['source']); B.validate_development(p, d)
    if A.file_digest(Path(ep['source']) / 'manifest.json') != ep['source_manifest_sha256'] or p['data_sha256'] != ep['data_sha256']:
        raise ValueError('Research source changed')
    if A.file_digest(Path(ep['baseline']) / 'manifest.json') != ep['baseline_manifest_sha256']:
        raise ValueError('67-field baseline changed')
    return ep, p, d


def fit(root, mode):
    import torch
    from aim2 import stgcn as S
    from aim2.relation_branch import event_gnn as G, graph_reject as N
    if mode not in ('forced', 'reject'):
        raise ValueError('H1 only: forced or reject')
    root = Path(root); ep, p, d = load(root); cfg = ep['h1']; tr = d['train']
    torch.set_num_threads(2); torch.manual_seed(ep['seed'])
    _, _, core, names, tokens = D.model_inputs(p, d)
    norm = G.fit_norm(core[tr], names, tokens[tr], d['event_mask'][tr])
    num, cat, tok = G.transform(core, tokens, d['event_mask'], norm)
    train = T.Windows(p, d, num, cat, tok, 'train'); val = T.Windows(p, d, num, cat, tok, 'val')
    model = N.RejectEventSTGCN(next(iter(train.grids.values())).shape[-1], norm, mode == 'reject', cfg['channels'], cfg['hidden'])
    out = root / ('h1_' + mode); out.mkdir(exist_ok=False)
    # Bind the common initial state so the pair can be checked after both fits.
    initial = A.dataset_digest(dict(days=['initial weights'], **{k: v.detach().numpy() for k, v in model.state_dict().items()}))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    rng = np.random.default_rng(ep['seed']); best = float('inf'); bad = 0; history = []; started = time.time(); best_epoch = 0
    D.write(root / 'status.json', dict(stage='h1_training', variant=mode, started_at=started))
    for epoch in range(1, cfg['epochs'] + 1):
        model.train(); order = rng.permutation(len(train.windows)); total = count = 0
        for start in range(0, len(order), cfg['batch']):
            args, ids = train.batch(order[start:start+cfg['batch']])
            q = model(*args); y = torch.from_numpy(d['y'][ids] / S.Y_SCALE); loss = S.pinball(q, y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite H1 loss')
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += float(loss.detach()) * len(ids) * S.Y_SCALE; count += len(ids)
        raw = T.predict(model, val, cfg['batch']); scores = B.score(d['y'][val.ids], raw); value = scores['mean_pinball_s']
        history.append(dict(epoch=epoch, training_pinball_s=total/count, validation=scores, elapsed_s=time.time()-started))
        if value < best - 1e-4:
            best = value; best_epoch = epoch; bad = 0
            torch.save(model.state_dict(), out / 'model.pt'); np.save(out / 'val_raw.npy', raw)
        else:
            bad += 1
        D.write(out / 'progress.json', history)
        print(f'H1 {mode} epoch {epoch}: validation pinball={value:.4f}; elapsed={time.time()-started:.1f}s', flush=True)
        if bad >= cfg['patience']:
            break
    result = dict(status='validation_complete', mode=mode, seed=ep['seed'], normalisation=norm,
                  protocol_sha256=A.file_digest(root / 'protocol.json'), initial_state_sha256=initial,
                  parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                  checkpoint_sha256=A.file_digest(out / 'model.pt'), val_raw_sha256=A.file_digest(out / 'val_raw.npy'),
                  best_epoch=best_epoch, best_epoch_at_cap=best_epoch == cfg['epochs'], epochs=history,
                  cqr=False, calibration_used=False, test_used=False, elapsed_s=time.time()-started)
    D.write(out / 'result.json', result)
    return result


def inspect_model(root, mode, p, d, ep):
    import torch
    from aim2.relation_branch import event_gnn as G, graph_reject as N
    torch.set_num_threads(2); out = root / ('h1_' + mode); result = D.read(out / 'result.json')
    if result['protocol_sha256'] != A.file_digest(root / 'protocol.json') or A.file_digest(out / 'model.pt') != result['checkpoint_sha256']:
        raise ValueError('H1 model binding changed')
    _, _, core, names, tokens = D.model_inputs(p, d)
    if names != result['normalisation']['names']:
        raise ValueError('H1 schema changed')
    num, cat, tok = G.transform(core, tokens, d['event_mask'], result['normalisation'])
    val = T.Windows(p, d, num, cat, tok, 'val'); cfg = ep['h1']
    model = N.RejectEventSTGCN(next(iter(val.grids.values())).shape[-1], result['normalisation'], mode == 'reject', cfg['channels'], cfg['hidden'])
    model.load_state_dict(torch.load(out / 'model.pt', weights_only=True, map_location='cpu')); model.eval()
    raw = T.predict(model, val, cfg['batch']); stored = np.load(out / 'val_raw.npy', allow_pickle=False)
    if A.file_digest(out / 'val_raw.npy') != result['val_raw_sha256'] or not np.array_equal(raw, stored):
        raise ValueError('H1 reload mismatch')
    reject = np.full(len(d['y']), np.nan)
    with torch.no_grad():
        for start in range(0, len(val.windows), cfg['batch']):
            args, ids = val.batch(range(start, min(start+cfg['batch'], len(val.windows))))
            _, topology, weights = model(*args, return_graph=True)
            sums = torch.zeros(len(ids)); k = args[5].shape[1]
            if len(weights):
                sums.index_add_(0, topology[1] - len(ids)*k, weights)
            reject[ids] = (1 - sums).clamp(0, 1).numpy()
    return result, raw, reject[val.ids], tokens[val.ids]


def report(root):
    root = Path(root); ep, p, d = load(root); va = ~d['train']
    held = {k: d[k][va] for k in ('y', 'day', 'strata', 'hband', 'event_mask')}; groups = B.masks(p, held)
    info = {}; forecasts = {}; diagnostics = {}
    for mode in ('forced', 'reject'):
        info[mode], forecasts[mode], null, tokens = inspect_model(root, mode, p, d, ep)
        mask = held['event_mask']; field = lambda n: tokens[:, :, E.TOKEN_FIELDS.index(n)]
        fraction = np.minimum(field('target_fraction'), field('source_fraction'))
        poor = (fraction < .5) | (field('age_s') > 600)
        good = (fraction >= .8) & (field('age_s') <= 120) & np.isfinite(field('gps_pace_s_per_km'))
        groups['quality/low_only'] = mask.any(1) & (poor | ~mask).all(1)
        groups['quality/good_any'] = (mask & good).any(1)
        diagnostics[mode] = {name: dict(n=int(m.sum()), mean_null_mass=float(null[m].mean())) for name, m in groups.items() if m.any()}
    if info['forced']['initial_state_sha256'] != info['reject']['initial_state_sha256'] or info['forced']['parameters'] != info['reject']['parameters']:
        raise ValueError('H1 pair not initially matched')
    gains = B.compare(held['y'], forecasts['forced'], forecasts['reject'], groups)
    baseline = Path(ep['baseline']) / 'lgbm_seed0'
    if A.file_digest(baseline / 'result.json') != ep['baseline_result_sha256']:
        raise ValueError('Raw baseline changed')
    br = D.read(baseline / 'result.json')
    if A.file_digest(baseline / 'val_raw.npy') != br['val_raw_sha256']:
        raise ValueError('Raw baseline forecasts changed')
    forecasts['lgbm67'] = np.load(baseline / 'val_raw.npy', allow_pickle=False)
    if A.file_digest(root / 'lgbm117_val_raw.npy') != ep['full_tabular_val_sha256']:
        raise ValueError('Same-information tabular control changed')
    forecasts['lgbm117'] = np.load(root / 'lgbm117_val_raw.npy', allow_pickle=False)
    result = dict(status='h1_complete', models=info, gains_reject_vs_forced=gains, null_mass=diagnostics,
                  scores={tag: {name: B.score(held['y'][mask], q[mask]) for name, mask in groups.items()} for tag, q in forecasts.items()},
                  gate_supported_in_validation=B.passes(gains), cqr=False, calibration_used=False, test_used=False,
                  h2_status='registered_not_implemented', h3_status='registered_not_implemented',
                  caveat='Null mass shows model allocation only, not true event reliability; losses determine predictive utility.',
                  completed_at=time.time())
    D.write(root / 'h1_results.json', result)
    lines = ['# H1：允许拒绝事件是否有增益', '', '固定 67 列公共基线；图研究分支另加相同事件证据。全部为训练／验证结果，未加 CQR。', '',
             '| 模型 | 平均 pinball（秒） | 中位 MAE（秒） | 原始 PICP |', '| --- | ---: | ---: | ---: |']
    for tag, scores in result['scores'].items():
        s = scores['all']; lines.append(f"| {tag} | {s['mean_pinball_s']:.4f} | {s['MAE_median_s']:.3f} | {s['PICP']:.2%} |")
    lines += ['', '正收益表示允许拒绝更好；null mass 是分配给零消息的权重，不是已验证的可靠性概率。无事件行记为 1，仅代表没有证据，不是学会了拒绝。', '',
              '| 层 | n | 平均 pinball 收益（秒） | 拒绝版平均 null mass |', '| --- | ---: | ---: | ---: |']
    for name, g in gains.items():
        if g['n']:
            lines.append(f"| {name} | {g['n']} | {g['mean_pinball_gain_s']:+.4f} | {diagnostics['reject'][name]['mean_null_mass']:.3f} |")
    lines += ['', f"是否达到事前工程筛选条件：{result['gate_supported_in_validation']}。不是显著性检验。", '',
              '两个模型参数量、初始权重、输入、训练预算一致。16 轮上限是在本次拟合前设定；最佳轮次触顶仍不能确认收敛。', '',
              'H2 多车辆与 H3 剩余路径仅登记了假设和公平对照协议，尚未实现／运行。新独立校准和最终测试仍锁定，没有读旧测试。', '']
    (root / 'H1_REPORT.zh.md').write_text('\n'.join(lines))
    D.write(root / 'status.json', dict(stage='h1_complete', h2='registered_not_implemented', h3='registered_not_implemented'))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--run', type=Path)
    ap.add_argument('--source', type=Path); ap.add_argument('--ablation', type=Path); ap.add_argument('--output', type=Path)
    ap.add_argument('--epochs', type=int, default=16)
    action = ap.add_mutually_exclusive_group(required=True); action.add_argument('--init', action='store_true')
    action.add_argument('--fit', choices=('forced', 'reject')); action.add_argument('--report', action='store_true')
    a = ap.parse_args()
    if a.init:
        if not all((a.source, a.ablation, a.output)):
            ap.error('Initialization requires source, ablation and new output')
        adopt(a.source, a.ablation, a.output, a.epochs)
    else:
        root = a.run or Path(D.read(PROFILE)['run'])
        if a.fit:
            fit(root, a.fit)
        else:
            report(root)


if __name__ == '__main__':
    main()
