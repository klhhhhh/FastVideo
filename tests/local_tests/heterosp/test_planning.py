"""Small exhaustive oracles for placement and communication accounting."""
import itertools
import unittest
import numpy as np
from fastvideo.attention.heterosp.placement import Geometry, partition
from fastvideo.attention.heterosp.analysis import demand, prior_metrics, weighted_cover


class PlanningTests(unittest.TestCase):
    def test_partition_preserves_true_tokens(self):
        geometry = Geometry(np.array([3, 64, 64, 8, 8]), 1, np.arange(15).reshape(5, 3))
        for mode in ('contiguous', 'spatial', '3d'):
            placement = partition(geometry, 4, mode)
            self.assertEqual(len(placement), 5)
            loads = np.bincount(placement, weights=geometry.sizes, minlength=4)
            self.assertEqual(loads.sum(), geometry.sizes.sum())
            self.assertLessEqual(loads.max() - loads.min(), geometry.sizes.max())

    def test_cover_matches_exhaustive_minimum(self):
        edges = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
        qw, kw = np.array([5, 7]), np.array([2, 8, 3])
        q, k = weighted_cover(edges, qw, kw)
        cost = qw[q].sum() + kw[k].sum()
        candidates = []
        for bits in itertools.product((False, True), repeat=5):
            a, b = np.array(bits[:2]), np.array(bits[2:])
            if np.all(~edges | a[:, None] | b[None, :]):
                candidates.append(qw[a].sum() + kw[b].sum())
        self.assertEqual(cost, min(candidates))
        self.assertTrue(np.all(~edges | q[:, None] | k[None, :]))

    def test_prior_all_tiles_has_overfetch(self):
        exact = np.array([[1, 0, 0], [0, 1, 0]], dtype=bool)
        result = prior_metrics(exact, np.ones_like(exact), np.array([2, 3, 5]))
        self.assertEqual(result['prior_recall'], 1)
        self.assertLess(result['prior_byte_precision'], 1)
        self.assertEqual(result['residual_bytes'], 0)
        self.assertEqual(result['prior_overfetch_bytes'], 15)

    def test_demand_is_union_not_edge_sum(self):
        mask = np.ones((2, 4, 4), dtype=bool)
        result = demand(mask, np.array([0, 0, 1, 1]), 2)
        self.assertEqual(result.shape, (2, 2, 4))
        self.assertTrue(result.all())


if __name__ == '__main__':
    unittest.main()
