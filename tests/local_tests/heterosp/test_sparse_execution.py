"""Exact single-GPU VSA semantics through the phased distributed executor."""
import unittest
import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl, MiniMaxH3VSAMetadataBuilder
from fastvideo.attention.heterosp.transport import simulate
from fastvideo.attention.heterosp.sparse import vsa_program
from fastvideo.attention.heterosp.layout import balanced_owner, select_layout


class SparseExecutionTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for the real VSA oracle')
    def test_matches_real_vsa_partial_tiles_gate_and_split_owners(self):
        torch.manual_seed(71)
        device = torch.device('cuda')
        meta = MiniMaxH3VSAMetadataBuilder().build(current_timestep=0, patch_size=(1, 1, 1), VSA_sparsity=0.9,
                                                  packed_segments=(7, 13, (9, 12, 12)), device=device, tile_size=64)
        impl = MiniMaxH3VSAImpl(num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5,
                               prefix='blocks.0.attn')
        n = meta.total_seq_length
        with torch.inference_mode():
            q, k, v, gate = [torch.randn(1, n, 2, 128, device=device, dtype=torch.bfloat16) for _ in range(4)]
            tiled = [impl.tile(x, meta).clone() for x in (q, k, v, gate)]
            reference = impl.postprocess_output(impl.forward(*tiled, meta), meta)
            measured_bytes = {}
            for ranks, variant in ((2, "naive"), (4, "naive"), (2, "balanced"), (4, "balanced"), (8, "balanced"), (4, "lockstep"), (4, "direct"), (4, "alltoallv"), (8, "direct"), (4, "overlap"), (8, "overlap")):
                owner = torch.arange(n, device=device) // ((n + ranks - 1) // ranks)
                if variant != 'naive':
                    owner = balanced_owner(meta, ranks, device)
                    h, rope, a, t = select_layout(q, (q[0, :, 0], k[0, :, 0]), torch.arange(n, device=device),
                                                 torch.arange(n, device=device), owner, 0)
                    torch.testing.assert_close(h, q[:, owner == 0])
                    torch.testing.assert_close(rope[1], k[0, owner == 0, 0])
                    torch.testing.assert_close(a, t)
                diagnostics = [{} for _ in range(ranks)]
                programs = [vsa_program(*[x[:, owner == r] for x in (q, k, v, gate)], meta, r,
                                        owner, ranks, layer=0, diagnostics=diagnostics[r], variant=variant) for r in range(ranks)]
                output, stats = simulate(programs)
                if variant == 'overlap':
                    calls = []
                    def projector(rank):
                        calls.append(rank)
                        return v[:, owner == rank], gate[:, owner == rank]
                    deferred_programs = [vsa_program(q[:, owner == r], k[:, owner == r], None, None, meta, r,
                                                     owner, ranks, variant=variant,
                                                     projector=lambda rank=r: projector(rank)) for r in range(ranks)]
                    deferred_output, deferred_stats = simulate(deferred_programs)
                    self.assertEqual(sorted(calls), list(range(ranks)))
                    for actual, expected in zip(deferred_output, output):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    self.assertEqual(sum(s['bytes_sent'] for s in deferred_stats), sum(s['bytes_sent'] for s in stats))
                self.assertEqual(len({d['mask_sha256'] for d in diagnostics}), 1)
                joined = torch.empty_like(q)
                for r in range(ranks):
                    joined[:, owner == r] = output[r]
                torch.testing.assert_close(joined, reference, atol=0.032, rtol=0.02)
                self.assertEqual(sum(s['bytes_sent'] for s in stats), sum(s['bytes_recv'] for s in stats))
                measured_bytes[ranks, variant] = sum(s['bytes_sent'] for s in stats)
            self.assertLess(measured_bytes[4, 'lockstep'], measured_bytes[4, 'balanced'])
            self.assertEqual(measured_bytes[4, 'direct'], measured_bytes[4, 'lockstep'])
            self.assertEqual(measured_bytes[4, 'alltoallv'], measured_bytes[4, 'lockstep'])


if __name__ == '__main__':
    unittest.main()
