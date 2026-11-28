#!/usr/bin/env python3
"""Replay captured QKV and exact masks in simulation or real torchrun NCCL.

Simulation reports numerical errors and payloads only. Real NCCL reports
max-rank attention executor wall time, excluding load, planning and warmup.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.planner import CostModel, make_plan, evaluate
from fastvideo.attention.heterosp.planned import execute_plan
from fastvideo.attention.heterosp.transport import simulate, run_nccl
from fastvideo.attention.heterosp.executor import sparse_partial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--placement', type=Path, required=True)
    parser.add_argument('--cost-model', type=Path, required=True)
    parser.add_argument('--mode', choices=['modality_static','prior_static','global','incremental'], default='incremental')
    parser.add_argument('--transport', choices=['simulate','nccl'], default='simulate')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    real = args.transport == 'nccl'
    if real:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl')
    rank = dist.get_rank() if real else 0
    try:
        device = torch.device('cuda', torch.cuda.current_device())
        geometry_text = args.geometry.read_text()
        geom = json.loads(geometry_text)
        geometry_sha = hashlib.sha256(geometry_text.encode()).hexdigest()
        with np.load(args.mask, allow_pickle=False) as record:
            if str(record['geometry_sha256']) != geometry_sha:
                raise ValueError('Capture geometry checksum mismatch')
            mask_sha = str(record['mask_sha256'])
        slots = torch.tensor(geom['packed_to_tile_slot'], device=device)
        tiles = slots // geom['tile_elems']
        sizes = np.array(geom['tile_sizes'])
        mask = torch.tensor(load_mask(args.mask), device=device)
        with np.load(args.mask.with_suffix('.qkv.npz'), allow_pickle=False) as data:
            if str(data['mask_sha256']) != mask_sha or str(data['geometry_sha256']) != geometry_sha:
                raise ValueError('QKV capture does not match mask/geometry')
            if str(data['layout']) != 'padded_tile_bshd' or str(data['source_dtype']) != 'torch.bfloat16':
                raise ValueError('Replay requires captured padded-tile BF16 QKV')
            q,k,v = [torch.as_tensor(data[name], device=device, dtype=torch.bfloat16)[:, slots]
                     for name in ('q','k','v')]
        with np.load(args.placement, allow_pickle=False) as data:
            digest_payload = dict(sizes=sizes.tolist(), slots=geom['packed_to_tile_slot'], prefix=geom['num_prefix_tiles'])
            if str(data['geometry_sha256']) != hashlib.sha256(json.dumps(digest_payload, sort_keys=True).encode()).hexdigest():
                raise ValueError('Placement geometry mismatch')
            ranks = int(data['ranks'])
            packed_owner = torch.as_tensor(data['token_owner'], device=device)
            threshold = float(data['threshold'])
            with np.load(args.mask, allow_pickle=False) as record:
                key = f"prior_s{int(record['step'])}_l{int(record['layer'])}"
            prior = data[key]
            static_work = data.get(key.replace('prior_', 'work_')) if args.mode in ('prior_static','incremental') else None
        if real and dist.get_world_size() != ranks:
            raise ValueError('torchrun rank count must match placement')
        tile_owner = torch.stack([packed_owner[torch.where(tiles == t)[0][0]] for t in range(len(sizes))])
        owner = tile_owner[tiles]
        model = CostModel(**json.loads(args.cost_model.read_text()))
        if (model.head_dim, model.element_bytes) != (q.shape[-1], q.element_size()):
            raise ValueError('Cost-model dimensions do not match QKV')
        plan = make_plan(mask[0].cpu().numpy(), tile_owner.cpu().numpy(), sizes, ranks,
                         geom['num_prefix_tiles'], args.mode, model, prior, threshold, static_work=static_work)
        reference = sparse_partial(q,k,v,tiles,tiles,mask)[0].transpose(1,2).to(q.dtype)
        def program(r):
            return execute_plan(*[x[:, owner == r] for x in (q,k,v)], torch.where(owner == r)[0],
                                 owner, tiles, tile_owner, mask, r, plan, sizes)
        with torch.inference_mode():
            if real:
                run_nccl(program(rank), dist.group.WORLD)
                durations = []
                for _ in range(args.repeats):
                    dist.barrier()
                    torch.cuda.synchronize()
                    stats = dict(bytes_sent=0, bytes_recv=0)
                    start = time.perf_counter()
                    output = run_nccl(program(rank), dist.group.WORLD, stats)
                    torch.cuda.synchronize()
                    elapsed = torch.tensor((time.perf_counter()-start)*1000, device=device)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    durations.append(float(elapsed))
                expected = reference[:, owner == rank]
                results = [stats]
            else:
                outputs, results = simulate([program(r) for r in range(ranks)])
                output = torch.empty_like(q)
                for r in range(ranks):
                    output[:, owner == r] = outputs[r]
                expected = reference
                durations = None
            diff = (output.float()-expected.float())
            torch.testing.assert_close(output, expected, atol=.032, rtol=.02)
            record = dict(transport=args.transport, rank=rank, ranks=ranks,
                          max_abs_err=float(diff.abs().max()) if diff.numel() else 0,
                          rel_l2_err=float(diff.norm()/expected.float().norm().clamp_min(1e-12)),
                          plan_ms=plan.plan_ms, estimated_critical_ms=evaluate(plan,sizes,model)['critical_ms'],
                          executor_ms=durations, traffic=results,
                          includes='fine attention and planned transfers; excludes selector, coarse/gate, projections')
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f'rank_{rank}.json').write_text(json.dumps(record, indent=2))
    finally:
        if real:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
