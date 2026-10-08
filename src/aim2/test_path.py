"""Tests for the v8 path head and the tripfeat v3 upstream path."""
import unittest

import numpy as np
import torch

from aim2 import data as D, stgcn as S, tripfeat as TF


class UpstreamPathTests(unittest.TestCase):
    def test_closest_first_unique_per_sequence_and_capped(self):
        v = [(3, 10, 100, None, {}, 0), (5, 20, 200, None, {}, 1), (7, 30, 300, None, {}, 2),
             (2, 40, 400, None, {}, 3), (9, 50, 500, None, {}, 4), (5, 99, 150, None, {}, 1)]
        self.assertEqual([p[0] for p in TF.upstream_path(v, 8)], [7, 5, 3, 2])
        self.assertEqual(TF.upstream_path(v, 8)[1][1], 20)          # first confirmation of seq 5 kept
        self.assertEqual([p[0] for p in TF.upstream_path(v, 4)], [3, 2])
        self.assertEqual([p[0] for p in TF.upstream_path(v, 8, k=2)], [7, 5])
        self.assertEqual(TF.upstream_path([], 8), [])
        self.assertEqual(TF.upstream_path(v, 2), [])                 # nothing strictly upstream


class PathHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        adj = {"route": np.array([[0, 1], [1, 2]]), "route_directed": np.array([[0, 1], [1, 2]]),
               "spatial": np.empty((0, 2), int), "transfer": np.empty((0, 2), int)}
        _, self.adjs = S.build_adjacencies(3, adj, no_graph=True)
        self.model = S.STGCN(4, 6, self.adjs, 2, 1, path=True, path_k=4, path_dim=5)
        self.x = torch.randn(2, 4, 12, 3); self.x[:, S.MASK_CH] = 1.0
        self.wo = torch.tensor([0, 1, 1]); self.no = torch.tensor([2, 0, 1])
        self.f = torch.randn(3, 2); self.ro = torch.zeros(3, dtype=torch.long)
        self.pn = torch.tensor([[1, -1, -1, -1], [-1, -1, -1, -1], [0, 2, -1, -1]])
        self.pf = torch.randn(3, 4, 3)

    def run_model(self, pf=None, pn=None):
        return self.model(self.x, self.wo, self.no, self.f, self.ro,
                          self.pn if pn is None else pn, self.pf if pf is None else pf)

    def test_shapes_finite_and_absent_stops_are_inert(self):
        out = self.run_model()
        self.assertEqual(tuple(out.shape), (3, 3)); self.assertTrue(torch.isfinite(out).all())
        pf = self.pf.clone(); pf[1] += 5.0                              # row 1 has no upstream stop at all
        torch.testing.assert_close(self.run_model(pf)[1], out[1])
        pf = self.pf.clone(); pf[0, 1] += 5.0                           # an absent slot of row 0
        torch.testing.assert_close(self.run_model(pf)[0], out[0])
        pf = self.pf.clone(); pf[0, 0] += 5.0                           # row 0's only real stop
        self.assertFalse(torch.allclose(self.run_model(pf)[0], out[0]))
        pn = self.pn.clone(); pn[2, 0] = 1                               # a different upstream stop
        self.assertFalse(torch.allclose(self.run_model(pn=pn)[2], out[2]))

    def test_gradients_reach_the_path_parameters(self):
        loss = S.pinball(self.run_model(), torch.zeros(3))
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.path_tok.weight.grad).all())
        self.assertGreater(self.model.path_att.weight.grad.abs().sum().item(), 0.0)

    def test_path_head_requires_inputs_and_plain_model_ignores_them(self):
        with self.assertRaises(ValueError):
            self.model(self.x, self.wo, self.no, self.f, self.ro)
        plain = S.STGCN(4, 6, self.adjs, 2, 1)
        self.assertEqual(tuple(plain(self.x, self.wo, self.no, self.f, self.ro, self.pn, self.pf).shape), (3, 3))
        self.assertNotIn("path_tok.weight", plain.state_dict())

    def test_path_tensors_from_tripfeat(self):
        d = {"y": np.zeros(2)}
        tf = {"up_dev": np.array([10., np.nan]), "up_age": np.array([60., np.nan]),
              "up_gap": np.array([1., np.nan]), "path_node1": np.array([5., np.nan])}
        for k in range(2, D.PATH_K + 1):
            for f in ("node", "dev", "age", "gap"):
                tf[f"path_{f}{k}"] = np.array([np.nan, np.nan])
        pn, pf = S.path_tensors(d, tf)
        self.assertEqual(pn.tolist(), [[5, -1, -1, -1], [-1, -1, -1, -1]])
        self.assertAlmostEqual(float(pf[0, 0, 0]), 0.1, places=3)
        self.assertTrue(torch.isfinite(pf).all()); self.assertEqual(float(pf[1].abs().sum()), 0.0)
        pn0, pf0 = S.path_tensors(d, None)
        self.assertTrue(bool((pn0 == -1).all())); self.assertEqual(float(pf0.abs().sum()), 0.0)

    def test_sample_feats_v3_adds_scalar_columns_for_both_models(self):
        n = 3
        d = {"delay": np.zeros(n, int), "hband": np.zeros(n, int), "sod": np.zeros(n), "h": np.full(n, 300),
             "sched_dev": np.zeros(n), "seq": np.ones(n), "dow": np.zeros(n, int)}
        v3 = {k: np.full(n, np.nan) for k in D.TRIPFEAT_FIELDS}
        v2 = {k: v for k, v in v3.items() if not k.startswith("path_")}
        self.assertEqual(S.sample_feats(d, v3).shape[1] - S.sample_feats(d, v2).shape[1], 4 * (D.PATH_K - 1))
        self.assertTrue(all(f"path_{f}{k}" in D.TRIPFEAT_FIELDS
                            for k in range(2, D.PATH_K + 1) for f in ("dev", "age", "gap")))
        self.assertFalse(any(k.startswith("path_node") for k in D.TRIPFEAT_FIELDS))


if __name__ == "__main__":
    unittest.main()
