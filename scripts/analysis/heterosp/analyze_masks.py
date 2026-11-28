#!/usr/bin/env python3
"""Analyze validated captures without using held-out prompts to fit priors."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.placement import Geometry, partition
from fastvideo.attention.heterosp.analysis import demand, prior_metrics, traffic, jaccard, weighted_cover


def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry_from_record(data):
    from fastvideo.attention.backends.video_sparse_attn_h3 import VSA_H3_TILE_SHAPES
    n = len(data['tile_sizes'])
    coordinates = np.full((n, 3), -1, dtype=np.int64)
    tile = np.array(VSA_H3_TILE_SHAPES[data['tile_elems']])
    regions = [s for s in data['packed_segments'] if isinstance(s, list)]
    for shape, (start, end) in zip(regions, data['video_tile_spans'], strict=True):
        grid = (np.array(shape) // np.array(data['patch_size']) + tile - 1) // tile
        coords = np.indices(tuple(grid)).reshape(3, -1).T
        if len(coords) != end - start:
            raise ValueError('Tile grid does not match captured geometry')
        coordinates[start:end] = coords
    return Geometry(np.array(data['tile_sizes']), data['num_prefix_tiles'], coordinates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ranks', nargs='+', type=int, default=[2, 4, 8, 16])
    parser.add_argument('--train-prompts', nargs='+', required=True)
    parser.add_argument('--threshold', type=float, default=0.8)
    parser.add_argument('--cover', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or any(p < 1 for p in args.ranks):
        parser.error('Invalid probability threshold or rank count')
    args.output.mkdir(parents=True, exist_ok=False)
    grouped, geometries = {}, {}
    for path in sorted(args.source.glob('prompt_*/masks/step_*_layer_*.npz')):
        if path.name.endswith('.qkv.npz'):
            continue
        with np.load(path, allow_pickle=False) as record:
            key = (int(record['step']), int(record['layer']))
            prompt = str(record['prompt_id'])
            grouped.setdefault(key, []).append((prompt, path))
        geometries[path] = json.loads((path.parent.parent / 'geometry.json').read_text())
    if not grouped:
        raise ValueError('No captures found')
    seen_prompts = {p for records in grouped.values() for p, _ in records}
    if not set(args.train_prompts) < seen_prompts:
        raise ValueError('Training prompt IDs must exist and leave at least one held-out prompt')
    metrics, prior_rows, stability, covers = [], [], [], []
    previous = {}
    for (step, layer), records in sorted(grouped.items()):
        reference_geometry = geometries[records[0][1]]
        if any(geometries[path] != reference_geometry for _, path in records):
            raise ValueError('Cross-prompt geometry mismatch')
        geometry = geometry_from_record(reference_geometry)
        samples = [(prompt, load_mask(path)[0]) for prompt, path in records]
        for prompt, path in records:
            if load_mask(path).shape[0] != 1:
                raise ValueError('Offline analysis requires batch size one')
        training = [m for p, m in samples if p in args.train_prompts]
        if not training:
            raise ValueError('Missing training records for a step/layer')
        for ranks in args.ranks:
            for mode in ('contiguous', 'spatial', '3d'):
                owner = partition(geometry, ranks, mode)
                rank_prior = np.mean([demand(m, owner, ranks) for m in training], axis=0)
                node_owner = owner // max(1, ranks // 2)
                nodes = int(node_owner.max()) + 1
                node_prior = np.mean([demand(m, node_owner, nodes) for m in training], axis=0)
                np.savez_compressed(args.output / f'prior_s{step}_l{layer}_p{ranks}_{mode}.npz',
                                    rank_probability=rank_prior.astype(np.float32),
                                    rank_union_probability=np.mean([demand(m, owner, ranks).any(1) for m in training], axis=0).astype(np.float32),
                                    node_probability=node_prior.astype(np.float32), tile_owner=owner,
                                    train_prompts=np.array(args.train_prompts))
                for prompt, mask in samples:
                    base = dict(prompt_id=prompt, step=step, layer=layer, P=ranks, partition=mode,
                                split='train' if prompt in args.train_prompts else 'held_out')
                    t = traffic(mask, owner, geometry.sizes, ranks)
                    for rank in range(ranks):
                        metrics.append({**base, 'rank': rank, 'u_r': t['u_r'][rank],
                                        'head_u_r': t['head_u_r'][rank], 'bytes_sent': t['bytes_sent'][rank],
                                        'bytes_recv': t['bytes_recv'][rank], 'head_bytes_recv': t['head_bytes_recv'][rank],
                                        'rho_step_max': max(t['rho_step'])})
                    exact = demand(mask, owner, ranks)
                    remote = owner[None, None, :] != np.arange(ranks)[:, None, None]
                    prior_rows.append({**base, **prior_metrics(exact & remote, (rank_prior >= args.threshold) & remote,
                                                              geometry.sizes * 2 * 128 * 2)})
                    key = (prompt, ranks, mode)
                    if key in previous:
                        old_mask, old_need, old_step, old_layer = previous[key]
                        stability.append({**base, 'previous_step': old_step, 'previous_layer': old_layer,
                                          'query_jaccard': jaccard(old_mask, mask),
                                          'rank_jaccard': jaccard(old_need, exact)})
                    previous[key] = (mask, exact, step, layer)
                    if args.cover:
                        for head in range(mask.shape[0]):
                            for src in range(ranks):
                                for dst in range(ranks):
                                    if src == dst:
                                        continue
                                    qs, ks = np.where(owner == src)[0], np.where(owner == dst)[0]
                                    edges = mask[head][np.ix_(qs, ks)]
                                    qw = geometry.sizes[qs] * (128 * (2 + 4) + 4)
                                    kw = geometry.sizes[ks] * 128 * 4
                                    q, k = weighted_cover(edges, qw, kw)
                                    covers.append({**base, 'head': head, 'query_rank': src, 'kv_rank': dst,
                                                   'kv_only_bytes': int(kw[edges.any(0)].sum()),
                                                   'cover_bytes': int(qw[q].sum() + kw[k].sum()),
                                                   'moved_pairs': int((edges[q] * geometry.sizes[qs[q], None] *
                                                                       geometry.sizes[ks]).sum())})
    write_rows(args.output / 'metrics.csv', metrics)
    write_rows(args.output / 'prior.csv', prior_rows)
    write_rows(args.output / 'stability.csv', stability)
    write_rows(args.output / 'cover.csv', covers)
    (args.output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == '__main__':
    main()
