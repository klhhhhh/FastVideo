#!/usr/bin/env python3
"""Fit a fixed token layout and step/layer priors without held-out leakage."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fastvideo.attention.heterosp.capture import load_mask
from fastvideo.attention.heterosp.planner import CostModel
from fastvideo.attention.heterosp.offline import fit_placement, fit_prior, fit_threshold, fit_static_work
from analyze_masks import geometry_from_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--cost-model', type=Path, required=True)
    parser.add_argument('--train-prompts', nargs='+', required=True)
    parser.add_argument('--ranks', type=int, required=True)
    parser.add_argument('--epsilon', type=float, default=.1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    groups, geometry, hashes = {}, None, {}
    for path in sorted(args.source.glob('prompt_*/masks/step_*_layer_*.npz')):
        if path.name.endswith('.qkv.npz'):
            continue
        captured = json.loads((path.parent.parent / 'geometry.json').read_text())
        if geometry is not None and captured != geometry:
            raise ValueError('All captures must share geometry')
        geometry = captured
        with np.load(path, allow_pickle=False) as data:
            prompt = str(data['prompt_id'])
            key = (int(data['step']), int(data['layer']))
        if prompt in groups.setdefault(key, {}):
            raise ValueError('Duplicate prompt/step/layer record')
        # Validate held-out records, but never use their mask values for fitting.
        mask = load_mask(path)
        if mask.shape[0] != 1:
            raise ValueError('Fitting supports batch size one')
        groups[key][prompt] = mask[0] if prompt in args.train_prompts else None
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not groups:
        raise ValueError('No captured masks')
    prompts = set(next(iter(groups.values())))
    if not set(args.train_prompts) < prompts or any(set(g) != prompts for g in groups.values()):
        raise ValueError('Require complete train/held-out prompt coverage at every step/layer')
    geom = geometry_from_record(geometry)
    slots = np.array(geometry['packed_to_tile_slot']) // geometry['tile_elems']
    model = CostModel(**json.loads(args.cost_model.read_text()))
    training = [g[p] for g in groups.values() for p in args.train_prompts]
    token_owner, tile_owner, selected, rows = fit_placement(geom, slots, training, args.ranks, model, args.epsilon)
    priors, work_templates = {}, {}
    for (step,layer), group in groups.items():
        samples = [group[p] for p in args.train_prompts]
        template = fit_static_work(samples, tile_owner, geom.sizes, args.ranks, geom.prefix, model, token_owner, slots)
        work_templates[f'work_s{step}_l{layer}'] = template
        priors[f'prior_s{step}_l{layer}'] = fit_prior(samples, tile_owner, geom.sizes, args.ranks, geom.prefix,
                                                    model, static_work=template)
    threshold, threshold_scores = fit_threshold(list(priors.values()), geom.sizes, tile_owner, args.ranks)
    payload = dict(sizes=geom.sizes.tolist(), slots=geometry['packed_to_tile_slot'], prefix=geom.prefix)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'placement.npz', token_owner=token_owner, tile_owner=tile_owner,
                         ranks=args.ranks, geometry_sha256=digest, threshold=threshold, **priors, **work_templates)
    (args.output / 'fit.json').write_text(json.dumps(dict(partition=selected, candidates=rows,
        train_prompts=args.train_prompts, held_out_prompts=sorted(prompts-set(args.train_prompts)),
        threshold=threshold, threshold_objective='expected_token_overfetch_plus_residual',
        threshold_scores=threshold_scores, cost_model=model.__dict__, sources=hashes), indent=2))


if __name__ == '__main__':
    main()
