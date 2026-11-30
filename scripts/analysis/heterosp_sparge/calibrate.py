#!/usr/bin/env python3
"""Choose per-layer native parameters under a worst-prompt relative L1 bound."""
import argparse
import csv
import json
from pathlib import Path


def select_parameters(rows, limit=.05, minimum_prompts=3):
    if limit<=0 or minimum_prompts<3:
        raise ValueError('Require positive error bound and at least three calibration prompts')
    layers={}
    for row in rows:
        if row['execution']!='native' or row['input_source']!='checkpoint':
            raise ValueError('Calibration acceptance requires native replay of checkpoint QKV')
        layer=int(row['layer'])
        config=tuple(float(row[key]) for key in ('tau','theta','pv_threshold'))
        sample=(row['prompt_id'],int(row['seed']),int(row['step']))
        samples=layers.setdefault(layer,{}).setdefault(config,{})
        if sample in samples: raise ValueError('Duplicate calibration sample')
        samples[sample]=row
    output={}
    for layer,configs in layers.items():
        coverage=set.union(*(set(samples) for samples in configs.values()))
        if len({sample[0] for sample in coverage})<minimum_prompts:
            raise ValueError(f'Layer {layer} has fewer than {minimum_prompts} prompts')
        candidates=[]
        for config,samples in configs.items():
            if set(samples)!=coverage: continue
            errors=[float(row['relative_l1']) for row in samples.values()]
            if all(0<=error<=limit for error in errors):
                score=sum(float(row['qk_block_sparsity']) for row in samples.values())/len(samples)
                candidates.append((score,config,max(errors)))
        if not candidates:
            output[str(layer)]=dict(status='no_feasible_configuration')
        else:
            score,config,error=max(candidates,key=lambda x:(x[0],x[1]))
            output[str(layer)]=dict(status='replay_candidate',parameters=dict(zip(('tau','theta','pv_threshold'),config)),
                mean_qk_block_sparsity=score,worst_relative_l1=error,prompts=sorted({s[0] for s in coverage}))
    if not output: raise ValueError('No calibration records')
    return dict(layers=output,relative_l1_limit=limit,research_gate='pending_full_model_quality_and_attention_share')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--relative-l1-limit',type=float,default=.05)
    p.add_argument('--minimum-prompts',type=int,default=3)
    args=p.parse_args()
    rows=[]
    for path in args.metrics:
        with path.open() as stream: rows.extend(csv.DictReader(stream))
    result=select_parameters(rows,args.relative_l1_limit,args.minimum_prompts)
    with args.output.open('x') as stream: json.dump(result,stream,indent=2)


if __name__=='__main__': main()
