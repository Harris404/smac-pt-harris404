"""Null-neighbour ability, causality and exact paired initialization."""
import unittest

import numpy as np
import torch

from aim2.relation_branch import event_features as E, event_gnn as G, graph_reject as N


class NullNeighbourTests(unittest.TestCase):
    def test_single_poor_event_can_be_rejected_without_new_parameters(self):
        logits = torch.tensor([[-12., 100., 100.]])
        mask = torch.tensor([[True, False, False]])
        messages = torch.ones(1, 3, 4)
        forced, fw = N.aggregate(logits, messages, mask, False)
        reject, rw = N.aggregate(logits, messages, mask, True)
        self.assertEqual(float(fw[0, 0]), 1.)
        self.assertLess(float(rw.sum()), 1e-5)
        self.assertLess(float(reject.norm()), float(forced.norm()) * 1e-5)

    def test_all_missing_is_finite_zero_and_masked_event_has_no_effect(self):
        logits = torch.full((2, 3), float('nan')); mask = torch.zeros(2, 3, dtype=torch.bool)
        messages = torch.full((2, 3, 4), float('nan'))
        for enabled in (True, False):
            value, weights = N.aggregate(logits, messages, mask, enabled)
            self.assertTrue(torch.equal(value, torch.zeros_like(value)))
            self.assertTrue(torch.equal(weights, torch.zeros_like(weights)))

    def test_absolute_confidence_is_not_lost_in_softmax_normalisation(self):
        mask = torch.ones(1, 2, dtype=torch.bool); values = torch.tensor([[[1.], [3.]]])
        for enabled in (True, False):
            high, wh = N.aggregate(torch.tensor([[2., 2.]]), values, mask, enabled)
            low, wl = N.aggregate(torch.tensor([[-8., -8.]]), values, mask, enabled)
            if enabled:
                self.assertLess(float(wl.sum()), .001); self.assertGreater(float(wh.sum()), .9)
            else:
                torch.testing.assert_close(high, low)

    def test_rejection_score_has_single_event_gradient(self):
        logit = torch.tensor([[0.]], requires_grad=True)
        value, _ = N.aggregate(logit, torch.ones(1, 1, 2), torch.ones(1, 1, dtype=torch.bool), True)
        value.sum().backward()
        self.assertGreater(abs(float(logit.grad)), 0.)

    def fixture(self):
        torch.set_num_threads(2); rng = np.random.default_rng(91)
        core = rng.normal(size=(3, 2)); tokens = rng.normal(size=(3, 3, len(E.TOKEN_FIELDS)))
        mask = np.array([[True, False, False], [True, True, True], [False, False, False]])
        norm = G.fit_norm(core, ['h', 'ev_own_age_s'], tokens, mask)
        numeric, cat, events = G.transform(core, tokens, mask, norm)
        args = (torch.randn(1, 5, 12, 3), torch.arange(3), torch.from_numpy(numeric),
                torch.from_numpy(cat), torch.from_numpy(events), torch.from_numpy(mask),
                torch.full((3, 3), 90., dtype=torch.float64), torch.full((3,), 100., dtype=torch.float64))
        return norm, args

    def test_pair_and_original_share_initial_parameters(self):
        norm, args = self.fixture()
        torch.manual_seed(0); first = N.RejectEventSTGCN(5, norm, False)
        torch.manual_seed(0); second = N.RejectEventSTGCN(5, norm, True)
        torch.manual_seed(0); original = G.EventSTGCN(5, norm, 'event')
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
            self.assertTrue(torch.equal(value, original.state_dict()[key]), key)
        first.eval(); original.eval(); second.eval()
        with torch.no_grad():
            torch.testing.assert_close(first(*args), original(*args))
            output, _, weights = second(*args, return_graph=True)
        self.assertTrue(torch.isfinite(output).all()); self.assertTrue(torch.all(torch.diff(output, dim=1) >= 0))
        self.assertLess(float(weights[0]), 1.)

    def test_future_events_rejected_and_no_target_labels_in_forward(self):
        norm, args = self.fixture(); model = N.RejectEventSTGCN(5, norm, True)
        args[6][0, 0] = 101.
        with self.assertRaisesRegex(ValueError, 'Future event'):
            model(*args)


if __name__ == '__main__':
    unittest.main()
