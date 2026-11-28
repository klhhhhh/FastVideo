#!/usr/bin/env python3
"""Compare planner modes on one captured mask using explicit cost coefficients."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.planner import CostModel, make_plan, evaluate
from fastvideo.attention.heterosp.placement import partition
from analyze_masks import geometry_from_record, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask', required=True, type=Path)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--cost-model', required=True, type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    mask = load_mask(args.mask)
    if mask.shape[0] != 1:
        raise ValueError('Planner prototype requires batch size one')
    geometry = geometry_from_record(json.loads(args.geometry.read_text()))
    owner = partition(geometry, args.ranks)
    model = CostModel(**json.loads(args.cost_model.read_text()))
    prior = None
    if args.prior:
        with np.load(args.prior, allow_pickle=False) as data:
            probability = data['rank_union_probability']
            # An all-head transport requires the probability of the head union,
            # not the maximum of marginal per-head probabilities.
            if probability.ndim != 2:
                raise ValueError('Provide a calibrated all-head rank x KV union prior')
            prior = probability
    rows = []
    for mode in ('modality_static', 'prior_static', 'global', 'incremental'):
        plan = make_plan(mask[0], owner, geometry.sizes, args.ranks, geometry.prefix, mode, model, prior)
        cost = evaluate(plan, geometry.sizes, model)
        for rank in range(args.ranks):
            rows.append(dict(mode=mode, rank=rank, P=args.ranks, plan_ms=plan.plan_ms,
                             compute_ms=cost['compute_ms'][rank], exposed_ms=cost['exposed_ms'][rank],
                             estimated_critical_ms=cost['critical_ms'], bytes_sent=cost['bytes_sent'][rank],
                             bytes_recv=cost['bytes_recv'][rank], corrected_tiles=len(plan.corrections)))
        np.savez_compressed(args.output / f'{mode}.npz', token_owner=owner, work=plan.work, push=plan.push,
                            relays=np.array([(dst,tile,src) for (dst,tile),src in sorted(plan.relays.items())],
                                            dtype=np.int64).reshape(-1,3),
                            corrections_json=json.dumps(plan.corrections))
    write_rows(args.output / 'planner.csv', rows)
    (args.output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == '__main__':
    main()
