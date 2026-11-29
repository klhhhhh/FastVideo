#!/usr/bin/env python3
"""Summarize byte-weighted video-only demand over a complete real mask capture."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fastvideo.attention.heterosp.analysis import demand
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.placement import Geometry, partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='One prompt directory containing geometry.json and masks')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ranks', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--groups', type=int, nargs='+', default=[1, 8, 14, 28, 56])
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--layers', type=int, default=50)
    args = parser.parse_args()
    if min(args.ranks) < 2 or min(*args.groups, args.steps, args.layers) < 1:
        parser.error('Use two or more ranks and positive group, step and layer counts')
    geometry = json.loads((args.capture / 'geometry.json').read_text())
    prefix = geometry['num_prefix_tiles']
    sizes = np.array(geometry['tile_sizes'][prefix:])
    layout = Geometry(sizes, 0, np.zeros((len(sizes), 3), dtype=np.int64))
    owners = {ranks: partition(layout, ranks) for ranks in args.ranks}
    if any(len(np.unique(owner)) != ranks for ranks, owner in owners.items()):
        raise ValueError('Not enough video tiles for the requested partitions')
    remote = {ranks: (owner[None, :] != np.arange(ranks)[:, None]) * sizes for ranks, owner in owners.items()}
    values = {ranks: {group: [] for group in args.groups} for ranks in owners}
    files = list(sorted((args.capture / 'masks').glob('step_*_layer_*.npz')))
    files = [path for path in files if not path.name.endswith('.qkv.npz')]
    expected = {f'step_{step:03d}_layer_{layer:03d}.npz' for step in range(args.steps) for layer in range(args.layers)}
    if {path.name for path in files} != expected:
        raise ValueError('Expected a complete prompt with every requested step and layer')
    for file in files:
        mask = load_mask(file)
        if mask.shape[0] != 1:
            raise ValueError('Demand analysis requires batch size one')
        mask = mask[0, :, prefix:, prefix:]
        for ranks, owner in owners.items():
            exact = demand(mask, owner, ranks)
            weights = remote[ranks]
            for group in args.groups:
                if exact.shape[1] % group:
                    raise ValueError('Head groups must be evenly sized')
                union = exact.reshape(ranks, group, -1, len(sizes)).any(axis=2)
                ratios = (union * weights[:, None, :]).sum(axis=(1, 2)) / (group * weights.sum(axis=1))
                values[ranks][group].extend(ratios.tolist())
    summary = {ranks: {group: dict(samples=len(rows), p0=min(rows), p10=float(np.quantile(rows, 0.1)),
                                   p50=float(np.median(rows)), p90=float(np.quantile(rows, 0.9)), p100=max(rows),
                                   fraction_full=rows.count(1.0) / len(rows)) for group, rows in groups.items()}
               for ranks, groups in values.items()}
    result = dict(capture=str(args.capture), masks=len(files), packed_segments=geometry['packed_segments'],
                  packed_tokens=sum(geometry['tile_sizes']), video_tokens=int(sizes.sum()), video_tiles=len(sizes),
                  prefix_tiles=prefix, heads=mask.shape[0], demand=summary)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
