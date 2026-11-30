#!/usr/bin/env python3
"""B0 single-GPU CDF calibration/replay; synthetic runs never pass research gates."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from fastvideo.attention.heterosp.sparge.adapter import H3SpargeAttention
from fastvideo.attention.heterosp.sparge.layout import PackedLayout
from fastvideo.attention.heterosp.sparge.records import save_record
from fastvideo.attention.heterosp.sparge.selector import Parameters, UpstreamCDF, UPSTREAM_COMMIT


def environment():
    return dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
                torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                upstream_commit=UPSTREAM_COMMIT, python=sys.version,
                nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in ('fastvideo/attention/heterosp/sparge','scripts/analysis/heterosp_sparge')
                    for p in (ROOT/folder).glob('*.py')})


def inputs(args):
    if args.qkv is None:
        layout=PackedLayout((7,13,(3,5,20)),('text','audio','video'))
        torch.manual_seed(args.seed)
        n=layout.length
        order,inverse=layout.indices('cuda')
        qkv=[]
        for _ in range(3):
            centers=torch.randn(1,(n+63)//64,2,128,device='cuda')
            arranged=centers.repeat_interleave(64,1)[:,:n]+.1*torch.randn(1,n,2,128,device='cuda')
            qkv.append(arranged[:,inverse].to(torch.bfloat16))
        meta=dict(prompt_id='synthetic',seed=args.seed,step=0,layer=0,input_source='synthetic')
    else:
        with np.load(args.qkv,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
            if meta['tensor_layout']!='BSHD' or meta['qk_stage']!='post_norm_rope':
                raise ValueError('QKV must be packed BSHD after H3 QK normalization and RoPE')
            layout=PackedLayout(tuple(tuple(s) if isinstance(s,list) else s for s in meta['segments']),tuple(meta['labels']))
            dtype={'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16}.get(meta.get('source_dtype'))
            if dtype is None: raise ValueError('Recorded source dtype must be FP16 or BF16')
            qkv=[torch.tensor(data[x],device='cuda',dtype=dtype) for x in ('q','k','v')]
            meta['qkv_file_sha256']=hashlib.sha256(args.qkv.read_bytes()).hexdigest()
            for key in ('prompt_id','seed','step','layer','input_source'):
                if key not in meta: raise ValueError(f'Missing QKV provenance: {key}')
    return layout,qkv,meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--qkv',type=Path,help='NPZ: q/k/v float arrays and metadata JSON; omitted means synthetic')
    parser.add_argument('--execution',choices=('native','reference'),default='native')
    parser.add_argument('--tau',type=float,nargs='+',default=[.85,.9,.95])
    parser.add_argument('--theta',type=float,nargs='+',default=[0,.6])
    parser.add_argument('--pv-threshold',type=float,nargs='+',default=[50])
    parser.add_argument('--relative-l1-limit',type=float,default=.05)
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.warmup<1 or args.repeats<3 or args.relative_l1_limit<=0:
        parser.error('Require warmup >= 1, repeats >= 3 and positive L1 limit')
    args.output.mkdir(parents=True,exist_ok=False)
    for folder in ('masks','nsight','outputs'): (args.output/folder).mkdir()
    (args.output/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    (args.output/'environment.json').write_text(json.dumps(environment(),indent=2))
    selector=UpstreamCDF(args.upstream_source)
    layout,qkv,meta=inputs(args)
    (args.output/'input.json').write_text(json.dumps(meta,indent=2))
    with torch.inference_mode():
        dense=torch.nn.functional.scaled_dot_product_attention(*[x.transpose(1,2) for x in qkv]).transpose(1,2)
        records=[]
        for index,(tau,theta,pv) in enumerate(itertools.product(args.tau,args.theta,args.pv_threshold)):
            parameters=Parameters(tau,theta,pv)
            adapter=H3SpargeAttention(selector,layout,parameters,args.execution)
            for _ in range(args.warmup): adapter(*qkv)
            torch.cuda.synchronize()
            times=[]
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                start=time.perf_counter()
                output,_=adapter(*qkv)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
            order,_=layout.indices(qkv[0].device)
            q,k=[x[:,order].transpose(1,2).contiguous() for x in qkv[:2]]
            selection=selector.select(q,k,parameters)
            checksum=save_record(args.output/'masks'/f'config_{index:03d}.npz',selection,layout,parameters,
                **{k:meta[k] for k in ('prompt_id','seed','step','layer','input_source')})
            delta=output.float()-dense.float()
            rel_l1=float(delta.abs().sum()/dense.float().abs().sum().clamp_min(1e-30))
            record=dict(version='B',selector='sparge_cdf',execution=args.execution,
                prompt_id=meta['prompt_id'],step=meta['step'],layer=meta['layer'],seed=meta['seed'],
                tau=tau,theta=theta,pv_threshold=pv,qk_block_sparsity=1-float(selection.mask.float().mean()),
                relative_l1=rel_l1,max_abs_err=float(delta.abs().max()),
                rel_l2_err=float(delta.norm()/dense.float().norm().clamp_min(1e-30)),
                attn_ms=statistics.median(times),samples_ms=json.dumps(times),
                peak_mem_gb=torch.cuda.max_memory_allocated()/1e9,within_l1_limit=rel_l1<=args.relative_l1_limit,
                input_source=meta['input_source'],record_sha256=checksum,
                mask_sha256=hashlib.sha256(selection.mask.cpu().numpy().tobytes()).hexdigest(),config_id=index)
            records.append(record)
            print(json.dumps(record),flush=True)
    with (args.output/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    passed=[r for r in records if r['within_l1_limit']]
    best=max(passed,key=lambda r:r['qk_block_sparsity']) if passed else None
    (args.output/'calibration.json').write_text(json.dumps(dict(
        candidate=best,scope='one_layer_one_prompt_replay_only',research_gate='pending_real_multi_prompt_video_quality'),indent=2))
    (args.output/'notes.md').write_text(
        'Single-GPU replay. No distributed timing. Reference execution excludes quantization and PV skips.\n'
        'Block sparsity counts QK selection, not total skipped FLOPs. No video PSNR/SSIM measured.\n'
        'Candidate parameters require multi-prompt calibration and full-model quality acceptance.\n')


if __name__=='__main__': main()
