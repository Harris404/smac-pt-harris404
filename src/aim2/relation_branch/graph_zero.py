"""Retrained, compute-matched zero-message control for the frozen H1 study.

Keep event modules and compute their messages, but multiply messages by zero.
Thus allocated parameters, initial weights and optimizer/batch/epoch budgets
match H1. Event-specific parameters receive zero gradients (reported, not
misrepresented as equal effective capacity). Candidate counts remain visible.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from aim2 import artifacts as A
from aim2.relation_branch import event_ablation as B, event_data as D
from aim2.relation_branch import event_gnn as G, event_train as T, graph_reject as N
from aim2 import stgcn as S
from aim2.relation_branch import graph_research as R


def zero_message(module, inputs, output):
    context, topology, weights = output
    return context * 0, topology, weights * 0


class ZeroMessageSTGCN(N.RejectEventSTGCN):
    def __init__(self, c_in, norm, channels=16, hidden=32):
        super().__init__(c_in, norm, True, channels, hidden)
        self.events.register_forward_hook(zero_message)


def run(h1, output):
    h1, output = Path(h1).resolve(), Path(output).resolve()
    ep, p, d = R.load(h1); cfg = ep['h1']; tr = d['train']
    if output.exists():
        raise ValueError('Use a new output; frozen H1 artifacts are never overwritten')
    output.mkdir(parents=True)
    torch.set_num_threads(2); torch.manual_seed(ep['seed'])
    _, _, core, names, tokens = D.model_inputs(p, d)
    norm = G.fit_norm(core[tr], names, tokens[tr], d['event_mask'][tr])
    num, cat, tok = G.transform(core, tokens, d['event_mask'], norm)
    train = T.Windows(p, d, num, cat, tok, 'train'); val = T.Windows(p, d, num, cat, tok, 'val')
    model = ZeroMessageSTGCN(next(iter(train.grids.values())).shape[-1], norm, cfg['channels'], cfg['hidden'])
    initial = A.dataset_digest(dict(days=['initial weights'], **{k: v.detach().numpy() for k,v in model.state_dict().items()}))
    prior = {tag: D.read(h1 / ('h1_' + tag) / 'result.json') for tag in ('forced', 'reject')}
    parameters = sum(v.numel() for v in model.parameters() if v.requires_grad)
    if any(r['initial_state_sha256'] != initial or r['parameters'] != parameters for r in prior.values()):
        raise ValueError('Zero-message control is not initially matched to H1')
    protocol = dict(version='h1-zero-retrain-v1', h1=str(h1), h1_protocol_sha256=A.file_digest(h1/'protocol.json'),
                    implementation_sha256=A.file_digest(Path(__file__)), config=cfg, seed=ep['seed'],
                    initial_state_sha256=initial, parameters=parameters, core_columns=len(names),
                    zero_gradient_event_parameters=sum(v.numel() for v in model.events.parameters()),
                    input='Same 67 common fields + 3 candidate counts; event messages are computed then zeroed.',
                    train_n=int(tr.sum()), val_n=int((~tr).sum()), cqr=False, calibration_used=False, test_used=False,
                    selection_rule=B.RULE, created_at=time.time())
    D.write(output/'protocol.json', protocol)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    rng = np.random.default_rng(ep['seed']); best = float('inf'); bad = 0; history = []; started = time.time()
    for epoch in range(1, cfg['epochs'] + 1):
        model.train(); order = rng.permutation(len(train.windows)); total = count = 0
        for start in range(0, len(order), cfg['batch']):
            args, ids = train.batch(order[start:start+cfg['batch']])
            q = model(*args); loss = S.pinball(q, torch.from_numpy(d['y'][ids]/S.Y_SCALE))
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            optimizer.zero_grad(); loss.backward()
            if any(v.grad is not None and torch.count_nonzero(v.grad) for v in model.events.parameters()):
                raise ValueError('A zero-message event parameter received a nonzero gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += float(loss.detach()) * len(ids) * S.Y_SCALE; count += len(ids)
        raw = T.predict(model, val, cfg['batch']); scores = B.score(d['y'][val.ids], raw)
        history.append(dict(epoch=epoch, training_pinball_s=total/count, validation=scores, elapsed_s=time.time()-started))
        if scores['mean_pinball_s'] < best - 1e-4:
            best = scores['mean_pinball_s']; best_epoch = epoch; bad = 0
            torch.save(model.state_dict(), output/'model.pt'); np.save(output/'val_raw.npy', raw)
        else: bad += 1
        D.write(output/'progress.json', history)
        print(f'zero message epoch {epoch}: PB={scores["mean_pinball_s"]:.4f}; {time.time()-started:.1f}s', flush=True)
        if bad >= cfg['patience']: break
    model.load_state_dict(torch.load(output/'model.pt', weights_only=True, map_location='cpu'))
    raw = T.predict(model, val, cfg['batch'])
    if not np.array_equal(raw, np.load(output/'val_raw.npy', allow_pickle=False)):
        raise ValueError('Native reload mismatch')
    held = {k:d[k][~tr] for k in ('y','day','strata','hband','event_mask')}; groups = B.masks(p, held)
    forecasts = {'zero': raw}
    for tag, r in prior.items():
        path = h1/('h1_'+tag)/'val_raw.npy'
        if r['protocol_sha256'] != A.file_digest(h1/'protocol.json') or A.file_digest(path) != r['val_raw_sha256']:
            raise ValueError('Frozen H1 prediction changed')
        forecasts[tag] = np.load(path, allow_pickle=False)
    gains = {tag: B.compare(held['y'], raw, forecasts[tag], groups) for tag in ('forced','reject')}
    result = dict(status='validation_complete', protocol_sha256=A.file_digest(output/'protocol.json'),
                  normalisation=norm, best_epoch=best_epoch, best_epoch_at_cap=best_epoch==cfg['epochs'],
                  epochs=history, native_reload_exact=True, checkpoint_sha256=A.file_digest(output/'model.pt'),
                  val_raw_sha256=A.file_digest(output/'val_raw.npy'),
                  scores={tag:{name:B.score(held['y'][m], q[m]) for name,m in groups.items()} for tag,q in forecasts.items()},
                  message_gain_vs_zero=gains, reject_passes_engineering_rule=B.passes(gains['reject']),
                  cqr=False, calibration_used=False, test_used=False, elapsed_s=time.time()-started)
    D.write(output/'result.json', result)
    print({tag:s['all'] for tag,s in result['scores'].items()}, flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--h1', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args(); run(args.h1, args.output)
