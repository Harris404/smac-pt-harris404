"""Relation selection contracts and a native LightGBM end-to-end refit."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_ablation as B, event_data as D
from aim2.relation_branch import event_features as E, feature_selection as F


class AblationTests(unittest.TestCase):
    def fixture(self, source):
        rng = np.random.default_rng(123); n = 240; tr = np.arange(n) < 120
        day = np.repeat([0, 1, 2], [120, 60, 60])
        names = E.names(['h', 'route'])
        base = rng.normal(size=(n, 2)); base[:, 1] = np.arange(n) % 3
        context = rng.normal(size=(n, 9)); context[:, 0] = 1; context[:, 1] = 0
        mask = rng.random((n, 3)) > .3
        x = E.flatten(base, context, rng.normal(size=(n, 3, 15)), mask)
        d = dict(X=x, y=(base[:, 0] * 20).astype(np.float32), train=tr, day=day,
                 source_row=np.arange(n), obs_ts=np.full(n, 120.),
                 strata=np.arange(n) % 3, hband=np.arange(n) % 4,
                 event_mask=mask, event_known_ts=np.full((n, 3), 100.), event_end_ts=np.full((n, 3), 90.))
        np.savez_compressed(source / 'data.npz', **d)
        p = dict(version=E.VERSION, calibration_used=False, test_used=False, smoke_only=False,
                 data_sha256=A.file_digest(source / 'data.npz'), train_n=120, val_n=120,
                 names=names, base_names=['h', 'route'], days=dict(train=['2026-08-18'], val=['2026-08-26', '2026-08-27']),
                 day_names=['2026-08-18', '2026-08-26', '2026-08-27'],
                 selection=F.audit(x[tr], names, ['ev_query_known'] + [f'ev_{r}_present' for r in E.RELATIONS]))
        D.write(source / 'manifest.json', p)
        return p, d

    def test_whole_relation_removal_and_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, d = self.fixture(Path(tmp)); v = B.variants(p)
            self.assertEqual([p['names'][i] for i in v['baseline']], ['h', 'route'])
            for rel in E.RELATIONS:
                self.assertFalse(any(p['names'][i].startswith('ev_' + rel + '_') for i in v['without_' + rel]))
                self.assertIn(p['names'].index('ev_own_delta_s'), v['without_' + rel])
            names = [p['names'][i] for i in v['context_only']]
            self.assertFalse(any(n.endswith('_candidates') for n in names))
            self.assertIn('ev_target_length_m', names)
            B.validate_development(p, d)
            p['days']['cal'] = ['2026-08-28']
            with self.assertRaisesRegex(ValueError, 'Only training/validation'):
                B.validate_development(p, d)
            p['days'].pop('cal'); d['day'][-1] = 0
            with self.assertRaisesRegex(ValueError, 'partition'):
                B.validate_development(p, d)

    def test_direction_thresholds_and_guardrails(self):
        def gain(value, n=2000):
            return dict(n=n, mean_pinball_gain_s=value)
        g = {'all': gain(.3), 'day/a': gain(.2), 'day/b': gain(.4), 'density/sparse': gain(0)}
        self.assertEqual(B.group_decision(g), 'removal_candidate')
        g['day/b'] = gain(-.1)
        self.assertEqual(B.group_decision(g), 'inconclusive_do_not_auto_delete')
        g['day/b'] = gain(.4); g['density/sparse'] = gain(-.2)
        self.assertFalse(B.passes(g))
        for key in g:
            g[key] = gain(-.3)
        self.assertEqual(B.group_decision(g), 'retention_supported_in_validation')
        y = np.zeros(2); q = np.array([[-1., 2., 4.], [-1., 2., 4.]])
        c = B.compare(y, q, np.zeros((2, 3)), {'all': np.ones(2, bool), 'empty': np.zeros(2, bool)})
        self.assertGreater(c['all']['mean_pinball_gain_s'], 0)
        self.assertEqual(c['all']['MAE_gain_s'], 2.)
        self.assertEqual(c['empty'], {'n': 0})

    def test_native_refits_resume_and_no_heldout_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source'; source.mkdir()
            p, _ = self.fixture(source)
            # Invalid sentinels deliberately cannot be parsed as held-out data.
            for name in ('cal_design.npz', 'test_design.npz', 'calibration.json'):
                (source / name).write_bytes(b'MUST NOT OPEN')
            def command(*args):
                result = subprocess.run([sys.executable, '-m', *map(str, args)], capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            command('aim2.relation_branch.event_train', '--run', source, '--model', 'lgbm', '--rounds', 3)
            frozen = {f.name: A.file_digest(f) for f in source.iterdir() if f.is_file()}
            output = root / 'ablation'
            args = ('aim2.relation_branch.event_ablation', '--source', source, '--output', output, '--rounds', 3)
            command(*args)
            result = json.loads((output / 'results.json').read_text())
            self.assertEqual(result['status'], 'complete'); self.assertFalse(result['calibration_used']); self.assertFalse(result['test_used'])
            self.assertEqual(set(result['models']), set(B.variants(p)))
            self.assertTrue(result['models']['full']['native_validation_reload_exact'])
            self.assertTrue((output / 'ABLATION_REPORT.zh.md').is_file())
            self.assertEqual(frozen, {f.name: A.file_digest(f) for f in source.iterdir() if f.is_file()})
            self.assertFalse(any('cal' in f.name or 'test' in f.name for f in output.iterdir()))
            command(*args)  # Reuse completed variants without refitting.
            forecast = output / 'without_skip' / 'val_raw.npy'
            forecast.write_bytes(b'changed')
            proc = subprocess.run([sys.executable, '-m', *map(str, args)], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('Changed validation predictions', proc.stderr)


if __name__ == '__main__':
    unittest.main()
