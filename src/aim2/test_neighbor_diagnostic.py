import unittest

import numpy as np

from aim2 import neighbor_diagnostic as N


class NeighborDiagnosticTests(unittest.TestCase):
    def test_directed_edges_mean_source_to_receiver_without_self(self):
        a = N.adjacency(3, [(0, 1), (1, 2), (2, 2)], symmetric=False)
        np.testing.assert_equal(a.dot([10, 20, 30]), [0, 10, 20])
        np.testing.assert_equal(a.T.dot([10, 20, 30]), [20, 30, 0])

    def test_neighbour_features_do_not_use_labels_current_or_future_bins(self):
        g = {"delay_count": np.ones((1, 5, 3)), "delay_mean": np.arange(15.).reshape(1, 5, 3)}
        d = {"bin": np.array([2]), "node": np.array([1]), "y": np.array([99999])}
        a = {"upstream": N.adjacency(3, [(0, 1)], symmetric=False)}
        before = N.neighbor_features(d, g, a)
        self.assertEqual(before["upstream_1_mean"][0], 3)
        g["delay_mean"][:, 2:] = -900000
        d["y"] *= -100
        after = N.neighbor_features(d, g, a)
        for key in before:
            np.testing.assert_equal(before[key], after[key])

    def test_missing_neighbour_delay_is_missing_not_zero(self):
        g = {"delay_count": np.zeros((1, 5, 3)), "delay_mean": np.ones((1, 5, 3))}
        d = {"bin": np.array([2]), "node": np.array([1])}
        f = N.neighbor_features(d, g, {"route": N.adjacency(3, [(0, 1)])})
        self.assertTrue(np.isnan(f["route_1_mean"][0]))
        self.assertEqual(f["route_1_active"][0], 0)

    def test_bin_release_uses_next_cycle_not_request_start(self):
        raw = {k: np.ones((3, 1), np.float32) for k in N.RAW}
        out = N.release_bins(raw, np.array([360, 660]), 0)
        np.testing.assert_equal(out["count"].ravel(), [0, 1, 1])
        np.testing.assert_equal(out["delay_mean"].ravel(), [0, 1, 1])
        # A future successor cannot put the final source bin into the past.
        later = N.release_bins(raw, np.array([360, 660, 1260]), 0)
        for key in raw:
            np.testing.assert_equal(out[key], later[key])

    def test_no_successor_cycle_means_no_available_history(self):
        raw = {k: np.ones((3, 1), np.float32) for k in N.RAW}
        out = N.release_bins(raw, np.array([], dtype=np.int64), 0)
        for value in out.values():
            self.assertEqual(value.sum(), 0)


if __name__ == "__main__":
    unittest.main()
