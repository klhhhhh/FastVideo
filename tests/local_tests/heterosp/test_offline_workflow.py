"""Train-only fitting, captured-QKV replay and runtime configuration propagation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from fastvideo.attention.heterosp.capture import MaskRecorder, capture_masks
from fastvideo.attention.heterosp.offline import fit_placement, fit_static_work
from fastvideo.attention.heterosp.placement import Geometry
from fastvideo.attention.heterosp.planner import CostModel, make_plan, evaluate
from fastvideo.attention.heterosp.runtime import Runtime
from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl, MiniMaxH3VSAMetadataBuilder
ROOT = Path(__file__).resolve().parents[3]


class OfflineWorkflowTests(unittest.TestCase):
    def test_component_configuration_roundtrip_and_strict_options(self):
        config = MiniMaxH3PipelineConfig()
        options = {'variant':'planned', 'cost_model':{'bandwidth_gbs':50}}
        config.update_pipeline_config({'dit_config':{'heterosp':options}})
        self.assertEqual(config.dit_config.heterosp, options)
        Runtime(options)
        with self.assertRaises(TypeError):
            Runtime({'varaint':'planned'})
        with self.assertRaises(ValueError):
            Runtime({'variant':'planned'})

    def test_static_weighted_cover_keeps_unseen_edges_and_reduces_global_cost(self):
        sizes, owner = np.array([1,128,128]), np.array([0,1,1])
        tiles = np.repeat(np.arange(3),sizes)
        mask = np.zeros((1,3,3),bool)
        mask[:,0,1:] = True
        model = CostModel(bandwidth_gbs=50)
        work = fit_static_work([mask,mask],owner,sizes,2,0,model,owner[tiles],tiles)
        self.assertTrue((work[:,0,1:] == 1).all())
        base = make_plan(mask,owner,sizes,2,0,'modality_static',model)
        seeded = make_plan(mask,owner,sizes,2,0,'prior_static',model,static_work=work)
        self.assertLess(evaluate(seeded,sizes,model)['critical_ms'],evaluate(base,sizes,model)['critical_ms'])
        mask[:,1,0] = True
        repaired = make_plan(mask,owner,sizes,2,0,'prior_static',model,static_work=work)
        np.testing.assert_array_equal(repaired.work >= 0,mask)
        self.assertEqual(repaired.work[0,1,0],1)

    def test_infeasible_layout_is_rejected(self):
        geometry = Geometry(np.array([10, 1]), 0, np.zeros((2,3)))
        with self.assertRaisesRegex(ValueError, 'epsilon'):
            fit_placement(geometry, np.array([0]*10+[1]), [np.ones((1,2,2),bool)], 2, CostModel(), epsilon=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'Native capture requires CUDA')
    def test_capture_fit_replay_cli(self):
        torch.manual_seed(217)
        meta = MiniMaxH3VSAMetadataBuilder().build(current_timestep=0, patch_size=(1,1,1), VSA_sparsity=.9,
                          packed_segments=(7,13,(9,12,12)), device=torch.device('cuda'), tile_size=64)
        impl = MiniMaxH3VSAImpl(2,128,False,128**-.5,prefix='blocks.0.attn')
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            root = Path(tmp)
            for prompt in ('train_a','train_b','heldout'):
                recorder = MaskRecorder(root / ('prompt_'+prompt), prompt, 217, dump_layers=(0,))
                qkv = [torch.randn(1,meta.total_seq_length,2,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
                tiled = [impl.tile(x,meta).clone() for x in qkv]
                with capture_masks(recorder):
                    impl.forward(*tiled,None,meta)
            model = root / 'cost.json'
            model.write_text(json.dumps(dict(head_dim=128,element_bytes=2,bandwidth_gbs=50,pair_ms=1e-8)))
            subprocess.run([sys.executable,str(ROOT/'scripts/analysis/heterosp/fit_placement.py'),
                '--source',str(root),'--cost-model',str(model),'--train-prompts','train_a','train_b',
                '--ranks','4','--output',str(root/'fit')], check=True, capture_output=True, text=True)
            runtime = Runtime(dict(variant='planned', artifact=str(root/'fit/placement.npz'),cost_model={'bandwidth_gbs':50}))
            owner = runtime.owner(meta,4,torch.device('cuda'))
            self.assertEqual(len(owner),meta.total_seq_length)
            with self.assertRaises(ValueError):
                runtime.owner(meta,8,torch.device('cuda'))
            source = root/'prompt_heldout'
            subprocess.run([sys.executable,str(ROOT/'scripts/analysis/heterosp/replay_attention.py'),
                '--mask',str(source/'masks/step_000_layer_000.npz'),'--geometry',str(source/'geometry.json'),
                '--placement',str(root/'fit/placement.npz'),'--cost-model',str(model),
                '--output',str(root/'replay')], check=True, capture_output=True, text=True)
            report = json.loads((root/'replay/rank_0.json').read_text())
            self.assertIsNone(report['executor_ms'])
            self.assertLess(report['max_abs_err'],.032)
            fitting = json.loads((root/'fit/fit.json').read_text())
            self.assertEqual(fitting['held_out_prompts'],['heldout'])


if __name__ == '__main__':
    unittest.main()
