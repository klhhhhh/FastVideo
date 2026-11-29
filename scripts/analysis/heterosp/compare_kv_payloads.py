#!/usr/bin/env python3
"""Measure FP8 KV and exact head grouping on captured video-query attention."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.placement import Geometry, partition
from fastvideo_kernel.block_sparse_attn import block_sparse_attn_triton
from fastvideo_kernel.triton_kernels.index import map_to_index


def indexed(query, key, value, allowed, sizes):
    index, count = map_to_index(allowed.contiguous())
    return block_sparse_attn_triton(query.flatten(2, 3), key.flatten(2, 3), value.flatten(2, 3), index, count, sizes)[0]


def fp8_roundtrip(tiles, valid):
    """Use one FP32 E4M3 scale per 64-token tile, KV tensor and head."""
    fp32 = tiles.float()
    scale = fp32.abs().masked_fill(~valid, 0).amax(dim=(-2, -1), keepdim=True).clamp_min_(1e-12) / 448
    packed = (fp32 / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    return (packed.float() * scale).to(tiles.dtype)


def error(output, reference, valid):
    delta = (output.float() - reference.float()).abs().masked_fill(~valid, 0)
    ref = reference.float().abs().masked_fill(~valid, 0)
    return dict(relative_l2=float(delta.norm() / ref.norm().clamp_min(1e-12)), max_abs=float(delta.max()),
                outside_tolerance=int((delta > 0.032 + 0.02 * ref).sum()))


def compare(path, device, groups):
    geometry = json.loads((path.parent.parent / 'geometry.json').read_text())
    tile_size = geometry['tile_elems']
    sizes = np.array(geometry['tile_sizes'])
    prefix = geometry['num_prefix_tiles']
    owner = partition(Geometry(sizes[prefix:], 0, np.zeros((len(sizes) - prefix, 3), dtype=np.int64)), 2)
    allowed = torch.from_numpy(load_mask(path)).to(device)
    sizes_gpu = torch.tensor(sizes, dtype=torch.int32, device=device)
    with np.load(path, allow_pickle=False) as data:
        step, layer = int(data['step']), int(data['layer'])
    with np.load(path.with_suffix('.qkv.npz'), allow_pickle=False) as data:
        q, k, v = [torch.from_numpy(data[name]).to(device=device, dtype=torch.bfloat16).transpose(1, 2).contiguous()
                   .unflatten(2, (-1, tile_size)) for name in ('q', 'k', 'v')]
    batch, heads, _, _, dim = k.shape
    records = []
    for rank in range(2):
        local_ids = np.flatnonzero(owner == rank) + prefix
        remote_ids = np.flatnonzero(owner != rank) + prefix
        local = torch.as_tensor(local_ids, device=device)
        remote = torch.as_tensor(remote_ids, device=device)
        query = q.index_select(2, local)
        mask = allowed.index_select(2, local)
        baseline = indexed(query, k, v, mask, sizes_gpu)
        valid = (torch.arange(tile_size, device=device) < sizes_gpu.index_select(0, local)[:, None]).flatten()[None, None,
                                                                                                                :, None]
        remote_valid = (torch.arange(tile_size, device=device) < sizes_gpu.index_select(0, remote)[:, None])[None, None,
                                                                                                           :, :, None]
        key, value = k.clone(), v.clone()
        key.index_copy_(2, remote, fp8_roundtrip(k.index_select(2, remote), remote_valid))
        value.index_copy_(2, remote, fp8_roundtrip(v.index_select(2, remote), remote_valid))
        fp8 = indexed(query, key, value, mask, sizes_gpu)
        key_only = indexed(query, key, v, mask, sizes_gpu)
        value_only = indexed(query, k, value, mask, sizes_gpu)
        del key, value
        bf16_bytes = int(sizes[remote_ids].sum()) * batch * heads * dim * 4
        scale_bytes = batch * len(remote_ids) * heads * 2 * 4
        record = dict(rank=rank, bf16_video_kv_bytes=bf16_bytes, fp8_scale_bytes=scale_bytes,
                      fp8_bytes=bf16_bytes // 2 + scale_bytes, fp8_error=error(fp8, baseline, valid), grouping={})
        record['fp8_one_tensor'] = dict(bytes=bf16_bytes * 3 // 4 + scale_bytes // 2,
                                        key_error=error(key_only, baseline, valid),
                                        value_error=error(value_only, baseline, valid))
        # Include local and prefix keys in their original traversal order.
        for count in groups:
            if heads % count:
                raise ValueError('Head groups must be evenly sized')
            width = heads // count
            outputs, payload, index_bytes = [], 0, 0
            for start in range(0, heads, width):
                group = slice(start, start + width)
                demand = mask[:, group].any(dim=(0, 1, 2)).cpu().numpy()
                receive = remote_ids[demand[remote_ids]]
                payload += int(sizes[receive].sum()) * batch * width * dim * 4
                index_bytes += 4 * len(receive)
                workspace = torch.as_tensor(np.sort(np.concatenate((np.arange(prefix), local_ids, receive))),
                                            device=device)
                outputs.append(indexed(query[:, group], k[:, group].index_select(2, workspace),
                                       v[:, group].index_select(2, workspace), mask[:, group].index_select(3, workspace),
                                       sizes_gpu.index_select(0, workspace)))
            record['grouping'][count] = dict(payload_bytes=payload, tile_index_bytes=index_bytes,
                                              total_bytes=payload + index_bytes,
                                              error=error(torch.cat(outputs, dim=1), baseline, valid))
        records.append(record)
    return dict(step=step, layer=layer, tokens=sum(geometry['tile_sizes']), ranks=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs='+', default=[28, 56])
    args = parser.parse_args()
    with torch.inference_mode():
        cases = [compare(path, torch.device('cuda'), args.groups) for path in args.captures]
    args.output.write_text(json.dumps({'device': torch.cuda.get_device_name(), 'video_query_cases': cases},
                                      indent=2) + '\n')


if __name__ == '__main__':
    main()
