"""Planner decisions preserve dependencies and improve the declared objective."""
import unittest
import numpy as np
from fastvideo.attention.heterosp.planner import CostModel, make_plan, evaluate, requirements


class PlannerTests(unittest.TestCase):
    def test_modes_preserve_tokens_and_edges(self):
        rng = np.random.default_rng(9)
        mask = rng.random((2, 12, 12)) > 0.7
        mask[:, :2] = True
        mask[:, :, :2] = True
        sizes = np.array([3, 5] + [8] * 9 + [1])
        owner = np.arange(12) % 4
        prior = np.zeros((4, 12))
        model = CostModel(token_ms=0.001, pair_ms=0.0001, bandwidth_gbs=0.01)
        for mode in ('modality_static', 'prior_static', 'global', 'incremental'):
            plan = make_plan(mask, owner, sizes, 4, 2, mode, model, prior=prior, max_corrections=3)
            np.testing.assert_array_equal(plan.token_owner, owner)
            self.assertTrue(np.all(plan.work[~mask] == -1))
            self.assertTrue(np.all((plan.work[mask] >= 0) & (plan.work[mask] < 4)))
            other = make_plan(mask, owner, sizes, 4, 2, mode, model, prior=prior, max_corrections=3)
            np.testing.assert_array_equal(plan.work, other.work)
            self.assertEqual(plan.relays, other.relays)
            if mode in ('global', 'incremental'):
                base = make_plan(mask, owner, sizes, 4, 2, 'prior_static', model, prior=prior)
                self.assertLessEqual(evaluate(plan, sizes, model)['critical_ms'],
                                     evaluate(base, sizes, model)['critical_ms'] + 1e-10)

    def test_prefix_split_kv_has_one_worker_per_edge(self):
        mask = np.ones((1, 4, 4), dtype=bool)
        owner = np.array([0, 1, 0, 1])
        plan = make_plan(mask, owner, np.ones(4, dtype=int), 2, 1, 'modality_static', CostModel())
        np.testing.assert_array_equal(plan.work[0, 0], owner)
        queries, keys = requirements(plan)
        self.assertTrue(queries[:, 0].all())
        self.assertTrue(keys[:, 0].all())

    def test_incorrect_prior_cannot_delete_exact_dependencies(self):
        mask = np.ones((1, 4, 4), dtype=bool)
        plan = make_plan(mask, np.array([0, 0, 1, 1]), np.ones(4, dtype=int), 2, 0,
                         'prior_static', CostModel(), prior=np.zeros((2, 4)))
        _, keys = requirements(plan)
        self.assertTrue(keys.all())
        self.assertFalse(plan.push.any())


if __name__ == '__main__':
    unittest.main()
