"""Exercise the real H3 projection driver with a deferred-attention boundary."""
import unittest
import torch
from fastvideo.models.dits.minimax_h3 import MiniMaxH3Attention


class ProjectionScheduleTests(unittest.TestCase):
    def test_qk_norm_rope_precede_deferred_v_and_gate_without_changing_output(self):
        trace = []
        class Linear(torch.nn.Linear):
            def __init__(self, name):
                super().__init__(32,32,bias=False)
                self.name = name
            def forward(self, x):
                trace.append(self.name)
                return super().forward(x), None
        class Attention(torch.nn.Module):
            variant = 'balanced'
            def forward(self, q,k,v,original_seq_len,freqs_cis,gate_compress=None,projector=None):
                trace.append('selector_boundary')
                if projector is not None:
                    self_test.assertIsNone(v)
                    v,gate_compress = projector()
                return q+k+v+gate_compress, None
        self_test = self
        module = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
        torch.nn.Module.__init__(module)
        module.num_attention_heads, module.attention_head_dim = 2,16
        module._vsa_fp4 = module._vsa_tile_first = module.fuse_qknorm_rope = module.exact_rope = False
        module._gate_compress_active = True
        for attr in ('to_q','to_k','to_v','to_gate_compress','to_out'):
            setattr(module,attr,Linear(attr))
        module.norm_q, module.norm_k = torch.nn.RMSNorm(16), torch.nn.RMSNorm(16)
        module.distributed_attention = Attention()
        x = torch.randn(1,13,32)
        rope = (torch.randn(13,8), torch.randn(13,8))
        module.eval()
        with torch.inference_mode():
            reference = module(x,rope,13)
            trace.clear()
            module.distributed_attention.variant = 'overlap'
            output = module(x,rope,13)
        torch.testing.assert_close(output,reference,atol=0,rtol=0)
        self.assertLess(trace.index('to_k'),trace.index('selector_boundary'))
        self.assertLess(trace.index('selector_boundary'),trace.index('to_v'))
        self.assertLess(trace.index('to_v'),trace.index('to_gate_compress'))


if __name__ == '__main__':
    unittest.main()
