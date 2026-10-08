"""Native staged V2 evaluation, including held-out label perturbations."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import event_data as D, event_features as E
from aim2.relation_branch import event_evaluation as V, feature_selection as F


class HeldOutTests(unittest.TestCase):
    def test_event_time_checks_and_empty_subgroups(self):
        d = dict(event_mask=np.array([[True, False, False]]), obs_ts=np.array([100.]),
                 event_known_ts=np.array([[90., np.nan, np.nan]]),
                 event_end_ts=np.array([[80., np.nan, np.nan]]))
        V.validate_events(d)
        d['event_known_ts'][0, 0] = 101
        with self.assertRaisesRegex(ValueError, 'Future'):
            V.validate_events(d)
        self.assertEqual(V.score(np.empty(0), np.empty((0, 3))), {'n': 0})

    def fixture(self, root):
        source = root / 'source'; (source / 'grids').mkdir(parents=True)
        rng = np.random.default_rng(25); n = 160; train = np.arange(n) < 100
        day = (~train).astype(int); dates = dict(train=['2026-08-18'], val=['2026-08-26'],
                                               cal=['2026-08-28'], test=['2026-08-30'])
        base = rng.normal(size=(n, 2)).astype(np.float32); base[:, 1] = np.arange(n) % 3
        context = rng.normal(size=(n, 9)); context[:, 0] = 1; context[:, 1] = 0; context[:, 6:] = 1
        tokens = rng.normal(size=(n, 3, 15)); mask = np.ones((n, 3), bool); mask[::9] = False
        x = E.flatten(base, context, tokens, mask); names = E.names(['h', 'route'])
        data = dict(X=x, train=train, y=(base[:, 0] * 80).astype(np.float32), day=day,
                    route=base[:, 1].astype(int), dow=np.zeros(n, int), sod=np.full(n, 7200),
                    node=np.arange(n) % 5, bin=np.full(n, 12), obs_ts=np.full(n, 120.),
                    hband=np.arange(n) % 4, strata=np.arange(n) % 3,
                    event_mask=mask, event_known_ts=np.full((n, 3), 100.),
                    event_end_ts=np.full((n, 3), 90.), source_row=np.arange(n))
        np.savez_compressed(root / 'data.npz', **data)
        grids = {}
        for date in dates['train'] + dates['val']:
            path = source / 'grids' / f'{date}.npy'
            np.save(path, rng.normal(size=(20, 5, 5)).astype(np.float16)); grids[date] = A.file_digest(path)
        np.savez_compressed(source / 'context.npz', dummy=np.ones(1))
        D.write(source / 'context.json', dict(context_sha256=A.file_digest(source / 'context.npz'),
                                             route_ids=['A', 'B', 'C'], node_ids=list('ABCDE')))
        p = dict(version=E.VERSION, calibration_used=False, test_used=False,
                 data_sha256=A.file_digest(root / 'data.npz'), train_n=100, val_n=60,
                 names=names, base_names=['h', 'route'], source=str(source),
                 day_names=dates['train'] + dates['val'], days={k: dates[k] for k in ('train', 'val')},
                 grid_files=grids, smoke_only=False,
                 selection=F.audit(x[train], names, [f'ev_{r}_present' for r in E.RELATIONS]))
        D.write(root / 'manifest.json', p)
        with patch.object(V.B, 'experiment_days', return_value=dates):
            V.initialise(root, rounds=2, epochs=1, held_per_day=50)
        return data, dates

    def command(self, *args):
        p = subprocess.run([sys.executable, '-m', *map(str, args)], text=True, capture_output=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def held(self, root, split, data, dates, shift=0):
        ids = ~data['train']; d = {k: v[ids].copy() for k, v in data.items()}
        d['y'] += shift; d['train'][:] = False
        date = dates[split][0]; d['day'][:] = sum(dates.values(), []).index(date)
        grids = root / 'grids'; grids.mkdir(exist_ok=True)
        grid = grids / f'{date}.npy'
        np.save(grid, np.random.default_rng(16).normal(size=(20, 5, 5)).astype(np.float16))
        np.savez_compressed(root / f'{split}_design.npz', **d)
        info = dict(split=split, days=dates[split], rows=len(d['y']),
                    data_sha256=A.file_digest(root / f'{split}_design.npz'),
                    frozen_models_sha256=A.file_digest(root / 'frozen_models.json'),
                    grid_files={date: A.file_digest(grid)})
        if split == 'test':
            info['calibration_sha256'] = A.file_digest(root / 'calibration.json')
        D.write(root / f'{split}_design.json', info)

    def all_infer(self, root, split):
        for model in V.MODELS:
            self.command('aim2.relation_branch.event_evaluation', '--run', root, '--infer', model, '--split', split)

    def remove_prediction_receipts(self, root, split):
        # Temporary test outputs only: retain forecasts to compare regenerated values.
        for tag in V.MODELS:
            V.prediction_path(root, tag, split).with_suffix('.json').unlink()

    def test_native_four_stage_pipeline_and_label_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'base'; root.mkdir(); data, dates = self.fixture(root)
            with patch.object(V.B, 'load_days', side_effect=AssertionError('opened labels too early')) as load:
                with self.assertRaisesRegex(ValueError, 'Freeze ALL'):
                    V.prepare_held(root, 'cal')
                load.assert_not_called()
            self.command('aim2.relation_branch.event_evaluation', '--run', root, '--stage', 'train',
                         '--rounds', '2', '--epochs', '1', '--held-per-day', '50')
            frozen_hash = A.file_digest(root / 'frozen_models.json')
            with patch.object(V.B, 'load_days', side_effect=AssertionError('opened labels too early')) as load:
                with self.assertRaisesRegex(ValueError, 'Fix calibration'):
                    V.prepare_held(root, 'test')
                load.assert_not_called()
            self.held(root, 'cal', data, dates); self.all_infer(root, 'cal')
            changed_cal = Path(tmp) / 'changed_cal'; shutil.copytree(root, changed_cal)
            self.held(changed_cal, 'cal', data, dates, shift=500)
            self.remove_prediction_receipts(changed_cal, 'cal'); self.all_infer(changed_cal, 'cal')
            first, second = V.calibrate(root), V.calibrate(changed_cal)
            for tag in V.MODELS:
                np.testing.assert_array_equal(np.load(V.prediction_path(root, tag, 'cal')),
                                              np.load(V.prediction_path(changed_cal, tag, 'cal')))
                self.assertNotEqual(first['shifts'][tag]['global'], second['shifts'][tag]['global'])
            self.assertEqual(A.file_digest(changed_cal / 'frozen_models.json'), frozen_hash)
            self.held(root, 'test', data, dates); self.all_infer(root, 'test')
            changed_test = Path(tmp) / 'changed_test'; shutil.copytree(root, changed_test)
            self.held(changed_test, 'test', data, dates, shift=800)
            self.remove_prediction_receipts(changed_test, 'test'); self.all_infer(changed_test, 'test')
            base_report, changed_report = V.report(root), V.report(changed_test)
            self.assertEqual(base_report['status'], 'complete')
            self.assertEqual(A.file_digest(root / 'calibration.json'), A.file_digest(changed_test / 'calibration.json'))
            for tag in V.MODELS:
                np.testing.assert_array_equal(np.load(V.prediction_path(root, tag, 'test')),
                                              np.load(V.prediction_path(changed_test, tag, 'test')))
                with np.load(root / 'evaluation' / f'{tag}_test_ordered.npz') as z:
                    for scheme in ('cqr_global', 'cqr_mondrian'):
                        np.testing.assert_array_equal(z[scheme][:, 1], z['raw'][:, 1])
                        self.assertTrue(np.all(np.diff(z[scheme], axis=1) >= 0))
                self.assertNotEqual(base_report['reports'][tag]['raw']['all']['MAE_median_s'],
                                    changed_report['reports'][tag]['raw']['all']['MAE_median_s'])
            self.assertEqual(A.file_digest(root / 'frozen_models.json'), frozen_hash)
            # Tampering after preparation fails closed instead of quietly reusing outputs.
            cal = D.read(root / 'calibration.json'); cal['unexpected_mutation'] = True
            D.write(root / 'calibration.json', cal)
            with self.assertRaisesRegex(ValueError, 'Calibration changed after test'):
                V.load_held(root, 'test')
            with self.assertRaisesRegex(ValueError, 'training context changed'):
                (Path(D.read(root / 'manifest.json')['source']) / 'context.npz').write_bytes(b'bad')
                V.verify_frozen(root)


if __name__ == '__main__':
    unittest.main()
