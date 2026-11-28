# SPDX-License-Identifier: Apache-2.0
"""Train-only fixed-layout selection and all-head communication priors."""
import numpy as np
from .placement import Geometry, partition
from .analysis import weighted_cover
from .planner import make_plan, evaluate, requirements, layout_traffic


def fit_placement(geometry, slots, masks, ranks, model, epsilon=0.1) -> tuple:
    """Choose among geometric/co-access layouts under a real-token load bound.

    Scores are cost-model estimates. Threshold fitting minimizes byte-weighted
    overfetch plus residual, a proxy until exposed-time calibration is available.
    """
    if not masks or ranks < 1 or epsilon < 0:
        raise ValueError('Training masks, positive ranks and nonnegative epsilon are required')
    tiles = np.asarray(slots)
    prefix, sizes = geometry.prefix, geometry.sizes
    video = Geometry(sizes[prefix:], 0, geometry.coordinates[prefix:])
    candidates, records = [], []
    for mode in ('contiguous', 'spatial', '3d', 'coaccess'):
        if mode == 'coaccess':
            signatures = np.concatenate([m.any(0)[prefix:].astype(np.float64) for m in masks], axis=1)
            affinity = signatures @ signatures.T
            remaining = set(range(len(video.sizes)))
            order: list[int] = []
            while remaining:
                previous = order[-1] if order else 0
                selected = max(sorted(remaining), key=lambda t: affinity[previous, t])
                order.append(selected)
                remaining.remove(selected)
            order_array = np.asarray(order, dtype=np.int64)
            assignment = partition(Geometry(video.sizes[order_array], 0, video.coordinates[order_array]), ranks)
            video_owner = np.empty_like(assignment)
            video_owner[order_array] = assignment
        else:
            video_owner = partition(video, ranks, mode)
        token_owner = np.empty(len(tiles), dtype=np.int64)
        prefix_ids = np.where(tiles < prefix)[0]
        token_owner[prefix_ids] = np.arange(len(prefix_ids)) % ranks
        token_owner[tiles >= prefix] = video_owner[tiles[tiles >= prefix] - prefix]
        counts = np.bincount(token_owner, minlength=ranks)
        ratio = float(counts.max() / counts.mean())
        if ratio > 1 + epsilon:
            records.append(dict(partition=mode, token_ratio=ratio, feasible=False))
            continue
        tile_owner = np.array([token_owner[np.where(tiles == t)[0][0]] for t in range(len(sizes))])
        costs = []
        for mask in masks:
            sent, received = layout_traffic(token_owner, tiles, tile_owner, ranks, mask.shape[0], model.head_dim,
                                            model.element_bytes)
            plan = make_plan(mask,
                             tile_owner,
                             sizes,
                             ranks,
                             prefix,
                             'modality_static',
                             model,
                             token_counts=counts,
                             overhead_sent=sent,
                             overhead_recv=received)
            costs.append(evaluate(plan, sizes, model)['critical_ms'])
        score = float(np.mean(costs))
        records.append(dict(partition=mode, token_ratio=ratio, feasible=True, estimated_mean_critical_ms=score))
        candidates.append((score, mode, token_owner, tile_owner))
    if not candidates:
        raise ValueError('No whole-tile candidate satisfies epsilon; do not silently relax the bound')
    _, selected_mode, token_owner, tile_owner = min(candidates, key=lambda x: (x[0], x[1]))
    return token_owner, tile_owner, selected_mode, records


def fit_prior(masks, owner, sizes, ranks, prefix, model, static_work=None) -> np.ndarray:
    return np.mean([
        requirements(make_plan(m, owner, sizes, ranks, prefix, 'modality_static', model, static_work=static_work))[1]
        for m in masks
    ],
                   axis=0).astype(np.float32)


def fit_threshold(priors, sizes, owner, ranks) -> tuple:
    remote = owner[None, :] != np.arange(ranks)[:, None]
    costs = {}
    for threshold in (0.25, 0.5, 0.75, 0.9, 1.0):
        costs[threshold] = float(sum(np.sum(np.where(p >= threshold, 1 - p, p) * sizes * remote) for p in priors))
    best = min(costs, key=lambda t: (costs[t], -t))
    return best, costs


def fit_static_work(masks, owner, sizes, ranks, prefix, model, token_owner, tiles, candidate_budget=64) -> np.ndarray:
    """Seed stable Q moves from weighted covers, rolling back global overload.

    The complete template defaults to modality placement, including unseen edges.
    Only stable selected edges may change workers during calibration.
    """
    stable = np.mean(masks, axis=0) >= 0.8
    work = np.broadcast_to(owner[None, :, None], stable.shape).copy()
    work[:, :prefix, :] = owner[None, None, :]
    counts = np.bincount(token_owner, minlength=ranks)
    sent, received = layout_traffic(token_owner, tiles, owner, ranks, stable.shape[0], model.head_dim,
                                    model.element_bytes)

    def objective(template: np.ndarray) -> float:
        costs = [
            evaluate(
                make_plan(m,
                          owner,
                          sizes,
                          ranks,
                          prefix,
                          'modality_static',
                          model,
                          token_counts=counts,
                          overhead_sent=sent,
                          overhead_recv=received,
                          static_work=template), sizes, model)['critical_ms'] for m in masks
        ]
        return float(np.mean(costs))

    best, checked = objective(work), 0
    for source in range(ranks):
        qs = np.where((owner == source) & (np.arange(len(owner)) >= prefix))[0]
        for destination in range(ranks):
            if source == destination:
                continue
            ks = np.where(owner == destination)[0]
            union = stable.any(0)[np.ix_(qs, ks)]
            heads = stable.shape[0]
            qbytes = sizes[qs] * heads * (model.head_dim * model.element_bytes + 4 * (model.head_dim + 1))
            kvbytes = sizes[ks] * heads * 2 * model.head_dim * model.element_bytes
            moved, _ = weighted_cover(union, qbytes, kvbytes)
            for query in qs[moved]:
                if checked >= candidate_budget:
                    return work
                checked += 1
                candidate = work.copy()
                selected = stable[:, query] & (owner[None, :] == destination)
                candidate[:, query][selected] = destination
                score = objective(candidate)
                if score < best - 1e-12:
                    work, best = candidate, score
    return work
