"""Execute moved queries, relayed KV and deliberately inaccurate prior pushes."""
import unittest
import numpy as np
import torch
from fastvideo.attention.heterosp.planner import Plan, CostModel, evaluate
from fastvideo.attention.heterosp.planned import execute_plan
from fastvideo.attention.heterosp.executor import sparse_partial
from fastvideo.attention.heterosp.transport import simulate
from fastvideo.attention.heterosp.runtime import Runtime
from fastvideo.attention.heterosp.sparse import vsa_program
from fastvideo.attention.heterosp.layout import balanced_owner
from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAMetadataBuilder


class PlacementExecutionTests(unittest.TestCase):
    def test_moved_queries_and_kv_relays_match_exact_mask_and_byte_model(self):
        torch.manual_seed(18)
        sizes = np.array([2, 3, 4, 1, 3])
        tile_owner = torch.tensor([0, 0, 1, 2, 2])
        tiles = torch.repeat_interleave(torch.arange(5), torch.tensor(sizes))
        owner = tile_owner[tiles]
        q, k, v = [torch.randn(1, len(tiles), 2, 16) for _ in range(3)]
        mask = torch.rand(1, 2, 5, 5) > .3
        mask[:, :, 0] = True
        mask[:, :, 2, 4] = True
        work = np.broadcast_to(tile_owner.numpy()[None, :, None], (2, 5, 5)).copy()
        work[:, 0] = 1
        work[~mask[0].numpy()] = -1
        plan = Plan(tile_owner.numpy(), work, 3, np.ones((3, 5), dtype=bool), relays={(1, 4): 0})
        programs = [execute_plan(*[x[:, owner == r] for x in (q,k,v)], torch.where(owner == r)[0],
                                  owner, tiles, tile_owner, mask, r, plan, sizes) for r in range(3)]
        outputs, stats = simulate(programs)
        actual = torch.empty_like(q)
        for r in range(3):
            actual[:, owner == r] = outputs[r]
        expected = sparse_partial(q, k, v, tiles, tiles, mask)[0].transpose(1,2)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        cost = evaluate(plan, sizes, CostModel(head_dim=16, element_bytes=4))
        np.testing.assert_array_equal(cost['bytes_sent'], [s['bytes_sent'] for s in stats])
        np.testing.assert_array_equal(cost['bytes_recv'], [s['bytes_recv'] for s in stats])
        broken = Plan(tile_owner.numpy(), np.full_like(work, -1), 3, plan.push)
        with self.assertRaisesRegex(ValueError, 'exact edge'):
            simulate([execute_plan(*[x[:, owner == r] for x in (q,k,v)], torch.where(owner == r)[0],
                                    owner, tiles, tile_owner, mask, r, broken, sizes) for r in range(3)])

    @unittest.skipUnless(torch.cuda.is_available(), 'H3 pooling requires CUDA')
    def test_wrong_prior_only_changes_traffic_not_attention(self):
        torch.manual_seed(19)
        meta = MiniMaxH3VSAMetadataBuilder().build(current_timestep=0, patch_size=(1,1,1), VSA_sparsity=.9,
                         packed_segments=(3, (5,8,8)), device=torch.device('cuda'), tile_size=64)
        owner = balanced_owner(meta, 4, torch.device('cuda'))
        q,k,v,g = [torch.randn(1, len(owner), 2, 128, device='cuda', dtype=torch.bfloat16) for _ in range(4)]
        baseline = None
        with torch.inference_mode():
            for prediction in (0., 1.):
                runtime = Runtime(dict(variant='planned', planner_mode='prior_static', cost_model={'bandwidth_gbs':50}))
                runtime.artifact = {'prior_s0_l0': np.full((4, len(meta.variable_block_sizes)), prediction)}
                diagnostics = [{} for _ in range(4)]
                programs = [vsa_program(q[:, owner==r], k[:, owner==r], None, None, meta, r, owner, 4,
                              variant='planned', runtime=runtime, diagnostics=diagnostics[r],
                              projector=lambda rank=r: (v[:, owner==rank], g[:, owner==rank])) for r in range(4)]
                output, stats = simulate(programs)
                if baseline is None:
                    baseline = output
                else:
                    for actual, expected in zip(output, baseline):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                if prediction == 0:
                    self.assertGreater(diagnostics[0]['residual_bytes'], 0)
                else:
                    self.assertEqual(diagnostics[0]['residual_bytes'], 0)
                self.assertEqual(sum(s['bytes_sent'] for s in stats), sum(s['bytes_recv'] for s in stats))


if __name__ == '__main__':
    unittest.main()
