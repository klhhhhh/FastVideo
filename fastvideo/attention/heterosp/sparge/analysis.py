# SPDX-License-Identifier: Apache-2.0
"""B1 rectangular-mask analysis; byte counts are estimates, not NCCL traffic."""
import numpy as np


def block_sizes(length, block) -> np.ndarray:
    return np.minimum(block, length - np.arange((length + block - 1) // block) * block)


def owners(layout, ranks, mode, interval=1) -> np.ndarray:
    """Assign 128-token ownership units so both Q and K blocks remain whole.

    Cyclic intervals and 3-D centroid ordering are explicit layout proxies, not
    reproductions of SparSP. Mixed Text/Audio/video units remain indivisible.
    """
    if ranks < 1 or interval < 1:
        raise ValueError('Ranks and interval must be positive')
    _, _, coordinates = layout.arrays()
    sizes = block_sizes(layout.length, 128)
    units = np.arange(len(sizes))
    if mode == 'hilbert_contiguous':
        order = units
    elif mode == 'interval_cyclic':
        return np.repeat((units // interval) % ranks, sizes)
    elif mode == 'spatial_3d':
        centers = np.array([coordinates[i * 128:(i + 1) * 128].mean(0) for i in units])
        order = np.lexsort((units, centers[:, 2], centers[:, 1], centers[:, 0]))
    else:
        raise ValueError(f'Unknown layout {mode}')
    assignment = np.empty(len(units), dtype=np.int64)
    # Split the ordered real token volume without splitting ownership units.
    midpoint = np.cumsum(sizes[order]) - sizes[order] / 2
    assignment[order] = np.minimum((midpoint * ranks / layout.length).astype(int), ranks - 1)
    return np.repeat(assignment, sizes)


def measure(mask,
            query_similar,
            key_similar,
            layout,
            bq,
            bk,
            ranks,
            mode,
            head_dim=128,
            element_bytes=2,
            interval=1) -> tuple:
    if mask.ndim != 4 or mask.dtype != bool or (bq, bk) not in ((128, 64), (64, 128)):
        raise ValueError('Require rectangular boolean BHQK Sparge geometry')
    if head_dim < 1 or element_bytes < 1:
        raise ValueError('Invalid payload dimensions')
    n = layout.length
    qs, ks = block_sizes(n, bq), block_sizes(n, bk)
    if mask.shape[-2:] != (len(qs), len(ks)):
        raise ValueError('Mask shape does not match geometry')
    owner = owners(layout, ranks, mode, interval)
    qo, ko = owner[np.arange(len(qs)) * bq], owner[np.arange(len(ks)) * bk]
    batch, heads = mask.shape[:2]
    demand = np.zeros((ranks, batch, heads, len(ks)), dtype=bool)
    compute = np.zeros(ranks, dtype=np.int64)
    row_work = (mask * ks).sum(-1) * qs
    for rank in range(ranks):
        demand[rank] = mask[..., qo == rank, :].any(-2)
        compute[rank] = row_work[..., qo == rank].sum()
    remote = ko[None, None, None, :] != np.arange(ranks)[:, None, None, None]
    needed = demand & remote
    head_payload = ks * 2 * head_dim * element_bytes
    received = (needed * head_payload).sum((1, 2, 3))
    tile_needed = needed.any(2)
    tile_received = (tile_needed * head_payload * heads).sum((1, 2))
    sent = np.array([(needed[..., ko == r] * head_payload[ko == r]).sum() for r in range(ranks)])
    denominator = (remote * ks).sum((1, 2, 3)) * batch * heads
    per_head_numerator = (needed * ks).sum((1, 3))
    per_head_denominator = denominator[:, None] / heads
    per_head = np.divide(per_head_numerator,
                         per_head_denominator,
                         out=np.zeros((ranks, heads)),
                         where=per_head_denominator != 0)
    fraction = np.divide((needed * ks).sum((1, 2, 3)), denominator, out=np.zeros(ranks), where=denominator != 0)
    tile_denominator = denominator / heads
    tile_fraction = np.divide((tile_needed * ks).sum((1, 2)),
                              tile_denominator,
                              out=np.zeros(ranks),
                              where=tile_denominator != 0)
    labels = layout.arrays()[1]
    histograms = []
    counts = mask.sum(-1)
    for h in range(heads):
        for region, label in enumerate(layout.labels):
            token_counts = np.array([(labels[i * bq:(i + 1) * bq] == region).sum() for i in range(len(qs))])
            hist = np.bincount(counts[:, h].reshape(-1), weights=np.tile(token_counts, batch), minlength=len(ks) + 1)
            histograms.append(
                dict(head=h,
                     modality=label,
                     selected_keys_hist=hist.astype(int).tolist(),
                     weighting='true_query_tokens',
                     forced_query_tokens=int((~query_similar[:, h] * token_counts).sum()),
                     forced_key_tokens=int(
                         sum((~key_similar[:, h, j]).sum() * (labels[j * bk:(j + 1) * bk] == region).sum()
                             for j in range(len(ks))))))
    heavy_compute = set(np.flatnonzero(compute == compute.max()).tolist())
    communication = np.maximum(sent, received)
    heavy_comm = set(np.flatnonzero(communication == communication.max()).tolist())
    return dict(P=ranks,
                layout=mode,
                interval=interval,
                rho=float(compute.max() / compute.mean()),
                qk_pair_work=compute.tolist(),
                token_counts=np.bincount(owner, minlength=ranks).tolist(),
                token_imbalance=float(np.bincount(owner, minlength=ranks).max() / (n / ranks)),
                remote_demand_head=fraction.tolist(),
                remote_demand_by_head=per_head.tolist(),
                remote_demand_tile=tile_fraction.tolist(),
                estimated_kv_bytes_sent=sent.tolist(),
                estimated_kv_bytes_recv=received.tolist(),
                estimated_tile_kv_bytes_recv=tile_received.tolist(),
                compute_comm_maximizers_disjoint=not bool(heavy_compute & heavy_comm),
                forced_query_fraction=float((~query_similar * qs).sum() / (batch * heads * n)),
                forced_key_fraction=float((~key_similar * ks).sum() / (batch * heads * n)),
                qk_sparsity=float(1 - row_work.sum() / (batch * heads * n * n)),
                rows_selected_hist=histograms,
                work_model='selected_qk_token_pairs_no_pv_skip_credit'), needed


def jaccard(a, b, weights=None) -> float:
    if a.shape != b.shape:
        raise ValueError('Stability requires matching geometry')
    weights = 1 if weights is None else weights
    union = ((a | b) * weights).sum()
    return float(((a & b) * weights).sum() / union) if union else 1.0
