#!/usr/bin/env python3
"""Replay captured FastH3 QKV on two physical NCCL ranks and time native fine attention."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAMetadataBuilder
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.layout import balanced_owner
from fastvideo.attention.heterosp.runtime import Runtime
from fastvideo.attention.ring_attention import H3SparseRingAttention
from fastvideo.distributed import cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel
from fastvideo.distributed.parallel_state import get_sp_group
from fastvideo.forward_context import set_forward_context
from fastvideo.models.dits.minimax_h3_vsa_fp4 import STAGES
from fastvideo_kernel.block_sparse_attn import block_sparse_attn_triton
from fastvideo_kernel.triton_kernels import block_sparse_attn_triton as triton_kernel
from fastvideo_kernel.triton_kernels.index import map_to_index


def capture_data(path, device):
    geometry_text = (path.parent.parent / 'geometry.json').read_text()
    geometry = json.loads(geometry_text)
    checksum = hashlib.sha256(geometry_text.encode()).hexdigest()
    with np.load(path, allow_pickle=False) as info:
        if str(info['geometry_sha256']) != checksum:
            raise ValueError('Mask and geometry checksums disagree')
        step, layer = int(info['step']), int(info['layer'])
        sparsity, exempt = float(info['sparsity']), bool(info['exempt'])
        mask_checksum = str(info['mask_sha256'])
        provenance = dict(prompt_id=str(info['prompt_id']), seed=int(info['seed']), step=step, layer=layer)
    segments = tuple(tuple(s) if isinstance(s, list) else s for s in geometry['packed_segments'])
    meta = MiniMaxH3VSAMetadataBuilder().build(step, tuple(geometry['patch_size']), sparsity, segments, device,
                                            exempt=exempt, tile_size=geometry['tile_elems'])
    if meta.untile_combined_index.tolist() != geometry['packed_to_tile_slot']:
        raise ValueError('Rebuilt metadata disagrees with captured geometry')
    with np.load(path.with_suffix('.qkv.npz'), allow_pickle=False) as data:
        if str(data['geometry_sha256']) != checksum or str(data['mask_sha256']) != mask_checksum:
            raise ValueError('Mask and QKV checksums disagree')
        qkv = [torch.from_numpy(data[name]).to(device=device, dtype=torch.bfloat16) for name in ('q', 'k', 'v')]
    mask = load_mask(path)
    return meta, provenance, qkv, mask, mask_checksum


def measure(call, warmups, repeats):
    samples, events = [], []
    for _ in range(warmups):
        call()
    for _ in range(repeats):
        torch.cuda.synchronize()
        dist.barrier(group=get_sp_group().cpu_group)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        start.record()
        output = call()
        end.record()
        end.synchronize()
        samples.append((time.perf_counter() - begin) * 1000)
        events.append(start.elapsed_time(end))
    return output, samples, events


def _gather(value):
    records = [None, None]
    dist.all_gather_object(records, value, group=get_sp_group().cpu_group)
    return records


def demand_stats(meta, mask, owner):
    prefix = meta.num_prefix_tiles
    tiles = meta.untile_combined_index.cpu().numpy() // meta.tile_elems
    _, first = np.unique(tiles, return_index=True)
    owners = owner.cpu().numpy()[first][prefix:]
    sizes = meta.variable_block_sizes.cpu().numpy()[prefix:]
    rows = []
    for rank in range(2):
        remote = owners != rank
        needed = mask[0, :, prefix:, prefix:][:, owners == rank, :].any(axis=1)[:, remote]
        rows.append(dict(rank=rank, remote_tiles=int(remote.sum()), union_tiles=int(needed.any(axis=0).sum()),
                         whole_tile_token_heads=int((needed.any(axis=0) * sizes[remote]).sum() * mask.shape[1]),
                         per_head_token_heads=int((needed * sizes[remote]).sum())))
    return rows


def run(args, device):
    rank = dist.get_rank()
    meta, context, tiled_qkv, mask, exact_hash = capture_data(args.capture, device)
    native_qkv = [tensor.transpose(1, 2).contiguous() for tensor in tiled_qkv]
    index, counts = map_to_index(torch.from_numpy(mask).to(device))

    def native_fine():
        return block_sparse_attn_triton(*native_qkv, index, counts, meta.variable_block_sizes)[0]

    print(f'rank {rank}: single-GPU reference for {context}', flush=True)
    native, native_wall, native_events = measure(native_fine, args.warmups, args.repeats)
    reference = native.transpose(1, 2).index_select(1, meta.untile_combined_index)
    del native, native_qkv, index, counts
    qkv = [tensor.index_select(1, meta.untile_combined_index) for tensor in tiled_qkv]
    del tiled_qkv
    balanced = balanced_owner(meta, 2, device)
    aligned = balanced_owner(meta, 2, device, tile_aligned_prefix=True) if any("tile-" in mode for mode in args.modes) else balanced
    length = (meta.total_seq_length + 1) // 2
    contiguous = torch.arange(meta.total_seq_length, device=device) // length
    result = dict(**context, heads=qkv[0].shape[2], tokens=meta.total_seq_length, prefix_tiles=meta.num_prefix_tiles,
                  video_tiles=meta.num_video_tiles, native_single=_gather(dict(wall_ms=native_wall, event_ms=native_events)),
                  demand=demand_stats(meta, mask, balanced), modes=[])
    passed = True
    for label in args.modes:
        *modifiers, variant = label.split('-')
        owner = contiguous if variant == 'naive' else aligned if 'tile' in modifiers else balanced
        local = owner == rank
        shards = [x[:, local].contiguous() for x in qkv]
        target = reference[:, local]
        if variant == 'naive':
            shards = [F.pad(x, (0, 0, 0, 0, 0, length - x.shape[1])) for x in shards]
        adapter = H3SparseRingAttention(qkv[0].shape[2], qkv[0].shape[3], prefix=f'blocks.{context["layer"]}.attn').eval()
        adapter.token_owner = owner
        adapter.variant = variant
        adapter.native_fine = 'scan' not in modifiers
        adapter.full_kv = 'full' in modifiers
        if 'early' in modifiers:
            adapter.runtime = Runtime(dict(variant=variant, tile_aligned_prefix='tile' in modifiers, early_kv=True,
                                           early_kv_split_prefix='fa2' in modifiers, full_kv=adapter.full_kv,
                                           native_fine=adapter.native_fine))

        def call():
            deferred = variant == 'overlap'
            return adapter(*shards[:2], None if deferred else shards[2], original_seq_len=meta.total_seq_length,
                           projector=(lambda: (shards[2], None)) if deferred else None)[0][:, :target.shape[1]]

        print(f'rank {rank}: timing {label}', flush=True)
        partial_forward = block_sparse_attn_triton if 'bf16' in modifiers else getattr(
            triton_kernel, 'triton_block_sparse_attn_forward_fp32', block_sparse_attn_triton)
        with (set_forward_context(context['step'], meta),
              patch.object(triton_kernel, 'triton_block_sparse_attn_forward_fp32', partial_forward, create=True)):
            actual, wall, events = measure(call, args.warmups, args.repeats)
            adapter.check_mask = True
            call()
            if adapter.last_stats['mask_sha256'] != exact_hash:
                raise AssertionError(f'{label} rank {rank} executed a different mask')
            adapter.check_mask = False
            STAGES.enabled = True
            profile = []
            try:
                for _ in range(3):
                    torch.cuda.synchronize()
                    dist.barrier(group=get_sp_group().cpu_group)
                    with STAGES.layer(context['layer']):
                        call()
                    STAGES.flush()
                    profile.append(STAGES.last_layers.get(context['layer'], {}))
            finally:
                STAGES.enabled = False
        print(f'rank {rank}: parity {label}', flush=True)
        max_abs = torch.zeros((), device=device)
        error_sq = torch.zeros((), device=device)
        target_sq = torch.zeros((), device=device)
        mismatches = torch.zeros((), device=device, dtype=torch.long)
        for output_chunk, target_chunk in zip(actual.split(512, dim=1), target.split(512, dim=1), strict=True):
            target_f32 = target_chunk.float()
            delta = (output_chunk.float() - target_f32).abs()
            max_abs = torch.maximum(max_abs, delta.amax())
            error_sq += delta.square().sum()
            target_sq += target_f32.square().sum()
            mismatches += (~(delta <= 0.032 + 0.02 * target_f32.abs())).sum()
        error = dict(max_abs=float(max_abs), rel_l2=float((error_sq / target_sq.clamp_min(1e-12)).sqrt()),
                     mismatches=int(mismatches))
        if not math.isfinite(error['max_abs']) or not math.isfinite(error['rel_l2']):
            raise AssertionError(f'{label} rank {rank} produced nonfinite output')
        print(f'rank {rank}: {label} {error}', flush=True)
        ranks = _gather(dict(rank=rank, local_tokens=target.shape[1], wall_ms=wall, event_ms=events,
                             stages_ms=profile, transport=adapter.last_stats, **error))
        passed = passed and all(r['mismatches'] == 0 for r in ranks)
        max_rank = [max(pair) for pair in zip(*(r['wall_ms'] for r in ranks), strict=True)]
        result['modes'].append(dict(mode=label, ranks=ranks, max_rank_ms=max_rank))
        if rank == 0:
            print(f'{label}: max-rank wall {statistics.median(max_rank):.3f} ms', flush=True)
            args.output.write_text(json.dumps(result, indent=2) + '\n')
    if not passed and not args.report_tolerance:
        raise AssertionError('At least one mode exceeded the recorded tolerance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', default=['scan-naive', 'naive', 'balanced', 'direct', 'overlap'])
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--report-tolerance', action='store_true', help='Record tolerance failures without exiting.')
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or int(os.environ['WORLD_SIZE']) != 2:
        parser.error('Launch with torchrun on two ranks and positive repetition counts')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    STAGES.enabled = False
    try:
        maybe_init_distributed_environment_and_model_parallel(1, 2, ring_size=2, timeout=timedelta(seconds=75))
        with torch.inference_mode():
            run(args, device)
    finally:
        cleanup_dist_env_and_memory()


if __name__ == '__main__':
    main()
