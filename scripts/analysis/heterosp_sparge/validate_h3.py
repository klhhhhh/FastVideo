#!/usr/bin/env python3
"""Single-rank random-weight H3 integration control; not checkpoint quality."""
import argparse
import json
from math import prod
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch
from fastvideo.attention.heterosp.sparge.adapter import install_h3_sparge
from fastvideo.attention.heterosp.sparge.layout import PackedLayout
from fastvideo.attention.heterosp.sparge.capture import capture_h3_qkv, MaskRecorder
from fastvideo.attention.heterosp.sparge.selector import Parameters, UpstreamCDF
from fastvideo.attention.selector import _component_attention_backend_scope
from fastvideo.distributed import cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel
from fastvideo.forward_context import set_forward_context
from fastvideo.mlx_runtime.minimax_h3 import build_packed_layout, build_row_timesteps
from fastvideo.models.dits.minimax_h3 import MiniMaxH3Transformer3DModel
from fastvideo.models.loader.utils import set_default_torch_dtype
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.tests.mlx.tiny_h3 import build_tiny_h3_config, initialize_model_parameters
from replay import environment


def error(output,expected):
    delta=output.float()-expected.float()
    return dict(max_abs_err=float(delta.abs().max()),
                relative_l1=float(delta.abs().sum()/expected.float().abs().sum().clamp_min(1e-30)),
                rel_l2_err=float(delta.norm()/expected.float().norm().clamp_min(1e-30)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'environment.json').write_text(json.dumps(environment(),indent=2))
    maybe_init_distributed_environment_and_model_parallel(tp_size=1,sp_size=1,ring_size=1)
    try:
        config=build_tiny_h3_config();arch=config.arch_config
        packed=build_packed_layout(7,3,16,16,6)
        layout=PackedLayout((len(packed.text_indices),len(packed.audio_indices),(3,8,8)),('text','audio','video'))
        assert packed.sequence_length==layout.length
        time_values,time_indices=build_row_timesteps(packed,.7,.4)
        torch.manual_seed(2028)
        def rows(n,d): return torch.randn(1,n,d,device='cuda',dtype=torch.bfloat16)
        inputs=dict(hidden_states=rows(len(packed.video_indices),arch.in_channels*prod(arch.patch_size)),
            audio_hidden_states=rows(len(packed.audio_indices),arch.audio_in_channels),
            encoder_hidden_states=rows(len(packed.text_indices),arch.text_dim))
        for key,value in dict(timestep=time_values,timestep_indices=time_indices,token_tags=packed.token_tags,
            position_ids=packed.position_ids,video_indices=packed.video_indices,audio_indices=packed.audio_indices,
            text_indices=packed.text_indices).items(): inputs[key]=torch.from_numpy(value).cuda()
        with set_default_torch_dtype(torch.bfloat16),_component_attention_backend_scope(AttentionBackendEnum.TORCH_SDPA):
            model=MiniMaxH3Transformer3DModel(config,hf_config={}).eval()
        initialize_model_parameters(model);model.to(device='cuda',dtype=torch.bfloat16)
        state_before=set(model.state_dict())
        refiner_before=model.token_refiner.refiner_blocks[0].attn.distributed_attention
        with torch.inference_mode(),set_forward_context(0,None):
            with capture_h3_qkv(model,args.output/'qkv',layout,prompt_id='tiny_h3',seed=2028,
                                input_source='synthetic',steps=[0],layers=[0,1]):
                dense=model(**inputs)
            assert len(list((args.output/'qkv').glob('*.qkv.npz')))==2
            records=[]
            for execution in ('reference','native'):
                install_h3_sparge(model,UpstreamCDF(),layout,{i:Parameters(.95,1,50) for i in range(arch.num_layers)},
                                  execution=execution,recorder=MaskRecorder(args.output/execution/'masks',
                                  'tiny_h3',2028,input_source='synthetic',steps=[0],layers=[0,1]))
                output=model(**inputs)
                metrics={key:error(a,b) for key,a,b in zip(('video','audio'),output,dense)}
                records.append(dict(execution=execution,**metrics))
                assert all(m['relative_l1'] < .05 for m in metrics.values()),metrics
                assert model.token_refiner.refiner_blocks[0].attn.distributed_attention is refiner_before
                assert set(model.state_dict())==state_before
        result=dict(input_source='tiny_random_weight_h3',tokens=layout.length,heads=arch.num_attention_heads,
            layers=arch.num_layers,parameters=dict(tau=.95,theta=1,pv_threshold=50),
            scope='dense_forced_selection_integration_control',records=records)
        (args.output/'results.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    finally:
        cleanup_dist_env_and_memory()


if __name__=='__main__': main()
