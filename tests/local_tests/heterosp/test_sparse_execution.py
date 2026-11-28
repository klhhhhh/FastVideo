"""Exact single-GPU VSA semantics through the phased distributed executor."""
import unittest
import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl, MiniMaxH3VSAMetadataBuilder
from fastvideo.attention.heterosp.transport import simulate
from fastvideo.attention.heterosp.sparse import vsa_program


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
            for ranks in (2, 4):
                owner = torch.arange(n, device=device) // ((n + ranks - 1) // ranks)
                diagnostics = [{} for _ in range(ranks)]
                programs = [vsa_program(*[x[:, owner == r] for x in (q, k, v, gate)], meta, r,
                                        owner, ranks, layer=0, diagnostics=diagnostics[r]) for r in range(ranks)]
                output, stats = simulate(programs)
                self.assertEqual(len({d['mask_sha256'] for d in diagnostics}), 1)
                joined = torch.empty_like(q)
                for r in range(ranks):
                    joined[:, owner == r] = output[r]
                torch.testing.assert_close(joined, reference, atol=0.032, rtol=0.02)
                self.assertEqual(sum(s['bytes_sent'] for s in stats), sum(s['bytes_recv'] for s in stats))


if __name__ == '__main__':
    unittest.main()
