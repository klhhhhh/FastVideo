# SPDX-License-Identifier: Apache-2.0
"""Compare H3 attention adapters on two physical NCCL ranks with seeded QKV."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAImpl, MiniMaxH3VSAMetadataBuilder
from fastvideo.attention.heterosp.capture import capture_masks
from fastvideo.attention.heterosp.layout import balanced_owner
from fastvideo.attention.heterosp.runtime import Runtime
from fastvideo.attention.layer import DistributedAttention_VSA
from fastvideo.attention.ring_attention import H3SparseRingAttention
from fastvideo.attention.selector import _component_attention_backend_scope
from fastvideo.distributed import cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel
from fastvideo.forward_context import set_forward_context
from fastvideo.models.loader.utils import set_default_torch_dtype
from fastvideo.platforms import AttentionBackendEnum

HEAD_DIM = 128
PREFIX = (7, 13)
VIDEO = (9, 12, 12)
VARIANTS = ('naive', 'balanced', 'lockstep', 'direct', 'alltoallv', 'overlap', 'planned')
ATOL, RTOL = 0.032, 0.02


class MaskCapture:

    def record(self, mask: torch.Tensor, meta: Any, layer: int, qkv: Any = None) -> None:
        self.mask = mask.cpu().numpy().copy()


def collect(value: Any) -> list[Any]:
    output: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(output, value)
    return output


def checked_output(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float | bool]:
    error = actual.float() - expected.float()
    return dict(
        max_abs=float(error.abs().max()) if error.numel() else 0.0,
        squared_error=float(error.square().sum()),
        squared_reference=float(expected.float().square().sum()),
        close=bool(torch.isclose(actual, expected, atol=ATOL, rtol=RTOL).all()),
    )


def union_demand(mask: np.ndarray, meta: Any, owner: np.ndarray) -> list[dict[str, int]]:
    sizes = meta.variable_block_sizes.cpu().numpy()
    prefix = meta.num_prefix_tiles
    tiles = (meta.untile_combined_index // meta.tile_elems).cpu().numpy()
    owners = np.array([owner[np.flatnonzero(tiles == tile)[0]] for tile in range(len(sizes))])
    video_mask = mask[0, :, prefix:, prefix:]
    owners, sizes = owners[prefix:], sizes[prefix:]
    rows = []
    for rank in range(2):
        remote = owners != rank
        needed = video_mask[:, owners == rank].any(axis=1)[:, remote]
        remote_sizes = sizes[remote]
        n_heads = mask.shape[1]
        unit_bytes = 2 * HEAD_DIM * 2
        rows.append(
            dict(
                rank=rank,
                remote_tiles=int(remote.sum()),
                demanded_tiles=int(needed.any(axis=0).sum()),
                full_video_kv_bytes=int(remote_sizes.sum() * n_heads * unit_bytes),
                all_head_video_kv_bytes=int(remote_sizes[needed.any(axis=0)].sum() * n_heads * unit_bytes),
                per_head_video_kv_bytes=int((needed * remote_sizes).sum() * unit_bytes),
            ))
    return rows


def runtime_for(label: str, meta: Any) -> Runtime:
    mode = 'incremental' if label == 'planned' else 'prior_static'
    runtime = Runtime(
        dict(variant='planned',
             planner_mode=mode,
             cost_model=dict(pair_ms=1e-8, bandwidth_gbs=50),
             max_corrections=2,
             candidate_budget=12))
    if label != 'planned':
        prediction = float(label == 'planned_all_push')
        runtime.artifact = {'prior_s0_l0': np.full((2, len(meta.variable_block_sizes)), prediction)}
    return runtime


def measure(adapter: Any, shards: list[torch.Tensor], deferred: bool, meta: Any, device: torch.device, warmups: int,
            repeats: int) -> tuple[torch.Tensor, list[float]]:
    q, k, v, gate = shards
    projector_calls = 0

    def project() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal projector_calls
        projector_calls += 1
        return v, gate

    def call() -> torch.Tensor:
        kwargs: dict[str, Any] = dict(projector=project) if deferred else dict(gate_compress=gate)
        result, replicated = adapter(q, k, None if deferred else v, original_seq_len=meta.total_seq_length, **kwargs)
        assert replicated is None and result.shape == q.shape
        return result

    timings = []
    with set_forward_context(0, meta):
        for _ in range(warmups):
            call()
        for _ in range(repeats):
            dist.barrier(device_ids=[device.index])
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            actual = call()
            torch.cuda.synchronize(device)
            timings.append(1000 * (time.perf_counter() - start))
    assert projector_calls == (warmups + repeats if deferred else 0)
    return actual, timings


def run_fixture(heads: int,
                device: torch.device,
                args: argparse.Namespace,
                rank: int,
                prefix: tuple[int, ...] = PREFIX,
                video: tuple[int, int, int] = VIDEO,
                seed: int = 71) -> list[dict[str, Any]]:
    meta = MiniMaxH3VSAMetadataBuilder().build(
        current_timestep=0,
        patch_size=(1, 1, 1),
        VSA_sparsity=0.9,
        packed_segments=(*prefix, video),
        device=device,
        tile_size=64,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    q, k, v, gate = [
        torch.randn((1, meta.total_seq_length, heads, HEAD_DIM),
                    device=device,
                    dtype=torch.bfloat16,
                    generator=generator) for _ in range(4)
    ]
    reference_impl = MiniMaxH3VSAImpl(heads, HEAD_DIM, False, HEAD_DIM**-0.5, prefix='blocks.0.attn')
    capture = MaskCapture()
    with capture_masks(capture):
        tiled = [reference_impl.tile(x, meta).clone() for x in (q, k, v, gate)]
        oracle = reference_impl.postprocess_output(reference_impl.forward(*tiled, meta), meta)
    expected_hash = hashlib.sha256(capture.mask.tobytes()).hexdigest()
    output = []
    size = meta.total_seq_length
    contiguous = torch.arange(size, device=device) // ((size + 1) // 2)
    balanced = balanced_owner(meta, 2, device)
    variants = list(VARIANTS) if args.mode == 'ring' else ['ulysses']
    if args.mode == 'ring' and heads == 2:
        variants.extend(('planned_all_miss', 'planned_all_push'))
    if args.mode == 'ring' and heads == 1:
        variants = ['balanced', 'direct', 'alltoallv', 'overlap', 'planned']
    for label in variants:
        variant = 'planned' if label.startswith('planned') else label
        is_ulysses = variant == 'ulysses'
        owner = contiguous if variant in ('naive', 'ulysses') else balanced
        own = owner == rank
        shards = [tensor[:, own].contiguous() for tensor in (q, k, v, gate)]
        local_size = shards[0].shape[1]
        adapter: Any
        if is_ulysses:
            pad = (size + 1) // 2 - local_size
            shards = [F.pad(tensor, (0, 0, 0, 0, 0, pad)) for tensor in shards]
            with (set_default_torch_dtype(torch.bfloat16),
                  _component_attention_backend_scope(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3)):
                adapter = DistributedAttention_VSA(
                    heads,
                    HEAD_DIM,
                    prefix='blocks.0.attn',
                    supported_attention_backends=(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3, ),
                ).eval()
        else:
            adapter = H3SparseRingAttention(heads, HEAD_DIM, prefix='blocks.0.attn').eval()
            adapter.variant = variant
            adapter.token_owner = owner
            if variant == 'planned':
                adapter.runtime = runtime_for(label, meta)
        deferred = variant in ('overlap', 'planned')
        actual, times = measure(adapter, shards, deferred, meta, device, args.warmups, args.repeats)
        stats = getattr(adapter, 'last_stats', {})
        parts = collect(
            dict(rank=rank,
                 local_tokens=local_size,
                 ms=times,
                 error=checked_output(actual[:, :local_size], oracle[:, own]),
                 zero_padding=not bool(actual[:, local_size:].count_nonzero()),
                 stats=stats))
        case: dict[str, Any] = dict(
            heads=heads,
            prefix=prefix,
            video=video,
            tokens=size,
            tiles=int(meta.variable_block_sizes.numel()),
            variant=label,
            oracle_mask_sha256=expected_hash,
            ranks=parts,
            max_rank_ms=[max(samples) for samples in zip(*(part['ms'] for part in parts), strict=True)])
        if not is_ulysses:
            assert sum(part['stats']['bytes_sent'] for part in parts) == sum(part['stats']['bytes_recv']
                                                                             for part in parts)
            if variant == 'planned':
                for field in ('bytes_sent', 'bytes_recv'):
                    assert stats[f'estimated_{field}'] == [part['stats'][field] for part in parts]
            case['same_mask_as_oracle'] = all(part['stats']['mask_sha256'] == expected_hash for part in parts)
            case['remote_video_demand'] = union_demand(capture.mask, meta, balanced.cpu().numpy())
        output.append(case)
        if rank == 0:
            print(
                f'{heads=} {label=} close={[part["error"]["close"] for part in parts]} '
                f'mask_equal={case.get("same_mask_as_oracle")}',
                flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('ring', 'ulysses'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("Provide nonnegative warmups and at least one repetition.")
    rank = int(os.environ['RANK'])
    assert int(os.environ['WORLD_SIZE']) == 2
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    try:
        maybe_init_distributed_environment_and_model_parallel(tp_size=1,
                                                              sp_size=2,
                                                              ring_size=2 if args.mode == 'ring' else 1)
        assert dist.get_backend() == 'nccl'
        with torch.inference_mode():
            rows = run_fixture(2, device, args, rank) + run_fixture(56, device, args, rank)
            if args.mode == 'ring':
                rows += run_fixture(1, device, args, rank, prefix=(3, ), video=(1, 1, 1), seed=19)
        if rank == 0:
            args.output.write_text(
                json.dumps(dict(warmups=args.warmups, repeats=args.repeats, cases=rows), indent=2) + '\n')
        assert all(part['error']['close'] and part['zero_padding'] for row in rows for part in row['ranks'])
        assert all(row.get('same_mask_as_oracle', True) for row in rows)
    finally:
        cleanup_dist_env_and_memory()


if __name__ == '__main__':
    main()
