"""Compare recorded selection with the exact LUT consumed by upstream CUDA."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from fastvideo.attention.heterosp.sparge.adapter import H3SpargeAttention, install_h3_sparge
from fastvideo.attention.heterosp.sparge.layout import PackedLayout
from fastvideo.attention.heterosp.sparge.selector import Parameters, UpstreamCDF
from fastvideo.forward_context import set_forward_context


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('spas_sage_attn'),
                     'Optional compiled SpargeAttn and CUDA required')
class CUDATests(unittest.TestCase):
    def test_native_adapter_and_capture_match_upstream(self):
        from spas_sage_attn import core
        selector=UpstreamCDF()
        torch.manual_seed(91)
        for n,heads,dim in ((128,1,64),(257,2,128),(512,3,64)):
            layout=PackedLayout((7,13,(1,1,n-20)),('text','audio','video'))
            qkv=[torch.randn(1,n,heads,dim,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            original=[x.clone() for x in qkv]
            params=Parameters(.9,0,20)
            captures=[];luts=[]
            def record(selection,*args): captures.append(selection)
            adapter=H3SpargeAttention(selector,layout,params,recorder=record)
            official=core.get_block_map_meansim_fuse_quant
            def observe(*args,**kwargs):
                result=official(*args,**kwargs)
                luts.append(result[:2])
                return result
            with torch.inference_mode(),set_forward_context(0,None):
                with patch.object(core,'get_block_map_meansim_fuse_quant',side_effect=observe):
                    output,_=adapter(*qkv)
                order,inverse=layout.indices('cuda')
                arranged=[x[:,order].transpose(1,2).contiguous() for x in qkv]
                expected=core.spas_sage2_attn_meansim_cuda(*arranged,simthreshd1=0,cdfthreshd=.9,pvthreshd=20)
                expected=expected.transpose(1,2)[:,inverse]
                torch.testing.assert_close(output,expected,atol=0,rtol=0)
                lut,counts=selector.utils.block_map_lut_triton(captures[0].mask)
                torch.testing.assert_close(counts,luts[0][1],atol=0,rtol=0)
                valid=torch.arange(lut.shape[-1],device='cuda')<counts[...,None]
                torch.testing.assert_close(lut[valid],luts[0][0][valid],atol=0,rtol=0)
                flags=captures[0]
                forced=~flags.query_similar[...,None] | ~flags.key_similar[...,None,:]
                self.assertTrue(bool(flags.mask[forced].all()))
                for a,b in zip(qkv,original): torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_dense_control(self):
        selector=UpstreamCDF()
        layout=PackedLayout((7,13,(3,5,20)),('text','audio','video'))
        torch.manual_seed(73)
        qkv=[torch.randn(1,layout.length,2,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
        with torch.inference_mode():
            output,_=H3SpargeAttention(selector,layout,Parameters(.95,1,50))(*qkv)
            expected=torch.nn.functional.scaled_dot_product_attention(*[x.transpose(1,2) for x in qkv]).transpose(1,2)
            rel_l1=float((output.float()-expected.float()).abs().sum()/expected.float().abs().sum())
            self.assertLess(rel_l1,.05)

    def test_installer_leaves_text_refiner_dense(self):
        from fastvideo.models.dits.minimax_h3 import MiniMaxH3Attention
        # Isolate installation from full checkpoint construction; use real H3
        # module types so refiner matching cannot pass by a duck-typing accident.
        def attention(index):
            obj=MiniMaxH3Attention.__new__(MiniMaxH3Attention)
            torch.nn.Module.__init__(obj)
            obj._layer_idx=index;obj.to_gate_compress=None
            obj.distributed_attention=torch.nn.Identity()
            return obj
        model=torch.nn.Module()
        model.transformer_blocks=torch.nn.ModuleList([torch.nn.Module(),torch.nn.Module()])
        for i,b in enumerate(model.transformer_blocks): b.attn=attention(i)
        model.token_refiner=attention(0)
        refiner=model.token_refiner.distributed_attention
        layout=PackedLayout((128,),('text',))
        with patch('fastvideo.distributed.parallel_state.get_sp_world_size',return_value=1):
            with self.assertRaises(ValueError): install_h3_sparge(model,None,layout,{0:Parameters()})
            self.assertIsInstance(model.transformer_blocks[0].attn.distributed_attention,torch.nn.Identity)
            self.assertEqual(install_h3_sparge(model,UpstreamCDF(),layout,{0:Parameters(),1:Parameters()}),2)
            self.assertIs(model.token_refiner.distributed_attention,refiner)
        with patch('fastvideo.distributed.parallel_state.get_sp_world_size',return_value=2):
            with self.assertRaises(ValueError): install_h3_sparge(model,None,layout,{})


if __name__=='__main__': unittest.main()
