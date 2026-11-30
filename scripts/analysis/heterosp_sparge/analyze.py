#!/usr/bin/env python3
"""B1 workload/demand reports from one calibrated parameter set per layer."""
import argparse
import csv
import hashlib
import subprocess
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from fastvideo.attention.heterosp.sparge.records import load_record
from fastvideo.attention.heterosp.sparge.analysis import measure, jaccard, block_sizes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--masks',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ranks',type=int,nargs='+',default=[4,8])
    p.add_argument('--head-dim',type=int,help='Required only for legacy records lacking head_dim')
    p.add_argument('--element-bytes',type=int,help='Optional validation of recorded KV element size')
    p.add_argument('--interval',type=int,default=1)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    (args.output/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,
        execution='cpu_offline',gpu_used=False,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        input_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in args.masks}),indent=2))
    records=[];seen=set();layer_parameters={};cache=[];steps={};rank_rows=[];geometries={}
    for path in args.masks:
        mask,qflags,kflags,meta,layout=load_record(path)
        head_dim=meta.get('head_dim',args.head_dim)
        element_bytes=meta.get('kv_element_bytes',args.element_bytes)
        if head_dim is None or element_bytes is None:
            raise ValueError('Legacy records require explicit --head-dim and --element-bytes')
        if (args.head_dim is not None and args.head_dim!=head_dim) or (args.element_bytes is not None and args.element_bytes!=element_bytes):
            raise ValueError('Payload override disagrees with record metadata')
        key=(meta['prompt_id'],meta['seed'],meta['step'],meta['layer'])
        if key in seen: raise ValueError(f'Duplicate prompt/seed/step/layer: {key}; select one calibration configuration')
        seen.add(key)
        geometry_key=(meta['prompt_id'],meta['seed'],meta['step'])
        geometry=(layout,mask.shape[:2],meta['query_block'],meta['key_block'])
        if geometry_key in geometries and geometries[geometry_key]!=geometry:
            raise ValueError('Step aggregation requires identical geometry across observed layers')
        geometries[geometry_key]=geometry
        params=json.dumps(meta['parameters'],sort_keys=True)
        if meta['layer'] in layer_parameters and layer_parameters[meta['layer']]!=params:
            raise ValueError('Parameters must remain fixed per layer across prompts and steps')
        layer_parameters[meta['layer']]=params
        for ranks in args.ranks:
            for mode in ('hilbert_contiguous','interval_cyclic','spatial_3d'):
                record,demand=measure(mask,qflags,kflags,layout,meta['query_block'],meta['key_block'],
                                     ranks,mode,head_dim,element_bytes,args.interval)
                record.update({k:meta[k] for k in ('prompt_id','seed','step','layer','input_source')})
                record['mask_path']=str(path.resolve())
                records.append(record)
                group=(meta['prompt_id'],meta['seed'],meta['step'],ranks,mode)
                steps.setdefault(group,[]).append(record)
                cache.append((meta,layout,mask,demand,ranks,mode))
                for rank in range(ranks):
                    rank_rows.append(dict(version='B',selector='sparge_cdf',prompt_id=meta['prompt_id'],
                        seed=meta['seed'],step=meta['step'],layer=meta['layer'],P=ranks,rank=rank,layout=mode,
                        rho=record['rho'],remote_demand_head=record['remote_demand_head'][rank],
                        remote_demand_tile=record['remote_demand_tile'][rank],
                        estimated_kv_bytes_sent=record['estimated_kv_bytes_sent'][rank],
                        estimated_kv_bytes_recv=record['estimated_kv_bytes_recv'][rank]))
    step_records=[]
    for group,items in steps.items():
        total=np.sum([x['qk_pair_work'] for x in items],axis=0)
        step_records.append(dict(prompt_id=group[0],seed=group[1],step=group[2],P=group[3],layout=group[4],
            observed_layers=sorted(x['layer'] for x in items),rho_step=float(total.max()/total.mean()),
            scope='observed_layers_only'))
    stability=[]
    for i,(a,la,ma,da,pa,modea) in enumerate(cache):
        for b,lb,mb,db,pb,modeb in cache[i+1:]:
            if pa!=pb or modea!=modeb or la!=lb or ma.shape!=mb.shape: continue
            if (a['query_block'],a['key_block'])!=(b['query_block'],b['key_block']): continue
            kind=None
            if a['layer']==b['layer'] and a['step']==b['step'] and a['prompt_id']!=b['prompt_id']: kind='cross_prompt'
            elif (a['prompt_id'],a['seed'])==(b['prompt_id'],b['seed']):
                if a['layer']==b['layer'] and abs(a['step']-b['step'])==1: kind='adjacent_step'
                elif a['step']==b['step'] and abs(a['layer']-b['layer'])==1: kind='adjacent_layer'
            if kind:
                ks=block_sizes(la.length,a['key_block'])
                stability.append(dict(kind=kind,P=pa,layout=modea,
                    left=[a[k] for k in ('prompt_id','step','layer')],right=[b[k] for k in ('prompt_id','step','layer')],
                    block_jaccard=jaccard(ma,mb),remote_rank_head_kv_byte_jaccard=jaccard(da,db,ks)))
    result=dict(records=records,steps=step_records,stability=stability,
        research_gate='pending_review',synthetic_present=any(x['input_source']!='checkpoint' for x in records),
        caveats=['Layout proxies are not official SparSP/db-SP reproductions.',
                 'Work excludes PV skipping; cost model and B2 are not calibrated.',
                 'No automatic gate pass from incomplete or synthetic captures.'])
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2))
    with (args.output/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rank_rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rank_rows)
    print(json.dumps(dict(records=len(records),stability_pairs=len(stability),research_gate='pending_review')))


if __name__=='__main__': main()
