"""Phased simulation must detect mismatched collective contracts."""
import unittest
import tempfile
from pathlib import Path
from datetime import timedelta
import torch.distributed as dist
import torch
from fastvideo.attention.heterosp.transport import Exchange, TensorSpec, simulate, BeginExchange, FinishExchange, run_nccl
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

    def test_async_buffers_survive_producer_release_and_require_consumption(self):
        def program(rank, consume=True):
            x = torch.full((2,), float(rank))
            yield BeginExchange(Exchange('async', {1-rank: x},
                                 {1-rank: TensorSpec((2,), x.dtype, x.device)}))
            del x
            if consume:
                return (yield FinishExchange('async'))[1-rank]
        outputs, _ = simulate([program(0), program(1)])
        torch.testing.assert_close(outputs[0], torch.ones(2))
        torch.testing.assert_close(outputs[1], torch.zeros(2))
        with self.assertRaisesRegex(ValueError, 'Unconsumed'):
            simulate([program(0, False), program(1, False)])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for NCCL driver smoke testing')
    def test_single_rank_nccl_driver_stream_lifetime(self):
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group('nccl', init_method='file://' + str(Path(directory)/'rendezvous'),
                                    rank=0, world_size=1, timeout=timedelta(seconds=30))
            try:
                def program():
                    yield BeginExchange(Exchange('empty', {}, {}))
                    x = torch.ones(8, device='cuda') * 3
                    yield FinishExchange('empty')
                    return x
                result = run_nccl(program(), dist.group.WORLD)
                torch.testing.assert_close(result, torch.full_like(result, 3))
            finally:
                dist.destroy_process_group()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required for FA2 execution')
    def test_real_fa2_uneven_ring_matches_sdpa(self):
        torch.manual_seed(33)
        q,k,v = [torch.randn(1,69,2,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
        pieces = [x.tensor_split(4,dim=1) for x in (q,k,v)]
        with torch.inference_mode():
            outputs,_ = simulate([dense_ring(*[p[r] for p in pieces], r, [18,17,17,17], kernel='fa2')
                                  for r in range(4)])
            ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                                                   v.transpose(1,2)).transpose(1,2)
            torch.testing.assert_close(torch.cat(outputs,dim=1), ref, atol=.02, rtol=.02)

    def test_bad_receive_shape_is_rejected(self):
        def rank0():
            yield Exchange('x', {1: torch.ones(2)}, {})
        def rank1():
            yield Exchange('x', {}, {0: TensorSpec((3,), torch.float32, torch.device('cpu'))})
        with self.assertRaises(ValueError):
            simulate([rank0(), rank1()])


if __name__ == '__main__':
    unittest.main()
