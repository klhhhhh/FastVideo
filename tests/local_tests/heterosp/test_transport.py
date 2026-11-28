"""Phased simulation must detect mismatched collective contracts."""
import unittest
import torch
from fastvideo.attention.heterosp.transport import Exchange, TensorSpec, simulate
from fastvideo.attention.heterosp.executor import dense_ring


class TransportTests(unittest.TestCase):
    def test_dense_uneven_ring_matches_full_attention(self):
        torch.manual_seed(4)
        for ranks in (2, 4):
            q, k, v = [torch.randn(1, 71, 2, 16) for _ in range(3)]
            chunks = [torch.tensor_split(x, ranks, dim=1) for x in (q, k, v)]
            programs = [dense_ring(chunks[0][r], chunks[1][r], chunks[2][r], r,
                                   [x.shape[1] for x in chunks[0]]) for r in range(ranks)]
            outputs, stats = simulate(programs)
            ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                                                   v.transpose(1,2)).transpose(1,2)
            torch.testing.assert_close(torch.cat(outputs, 1), ref, atol=2e-6, rtol=2e-5)
            self.assertEqual(sum(s['bytes_sent'] for s in stats), sum(s['bytes_recv'] for s in stats))

    def test_bad_receive_shape_is_rejected(self):
        def rank0():
            yield Exchange('x', {1: torch.ones(2)}, {})
        def rank1():
            yield Exchange('x', {}, {0: TensorSpec((3,), torch.float32, torch.device('cpu'))})
        with self.assertRaises(ValueError):
            simulate([rank0(), rank1()])


if __name__ == '__main__':
    unittest.main()
