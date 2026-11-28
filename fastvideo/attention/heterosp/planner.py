# SPDX-License-Identifier: Apache-2.0
"""Deterministic placement corrections under a compute/communication cost model.

Coefficients are explicit assumptions until calibrated. CPU planning is a
prototype; its wall time is recorded but never controls rank-local decisions.
"""
from dataclasses import dataclass, field, replace
import time
import numpy as np


@dataclass(frozen=True)
class CostModel:
    token_ms: float = 0.0
    pair_ms: float = 0.0
    bandwidth_gbs: float = 1.0
    overlap_ms: float = 0.0
    correction_ms: float = 0.0
    planning_ms: float = 0.0
    head_dim: int = 128
    element_bytes: int = 2
    ignore_communication: bool = False

    def __post_init__(self):
        if not all(
                np.isfinite(v) for v in (self.token_ms, self.pair_ms, self.bandwidth_gbs, self.overlap_ms,
                                         self.correction_ms, self.planning_ms)):
            raise ValueError("Cost coefficients must be finite")
        if self.head_dim < 1 or self.element_bytes < 1:
            raise ValueError("Payload dimensions must be positive")
        if self.bandwidth_gbs <= 0 or min(self.token_ms, self.pair_ms, self.overlap_ms, self.correction_ms,
                                          self.planning_ms) < 0:
            raise ValueError('Cost coefficients must be nonnegative with positive bandwidth')


@dataclass
class Plan:
    token_owner: np.ndarray
    work: np.ndarray  # [head, query tile, KV tile], -1 only on absent edges
    ranks: int
    push: np.ndarray  # [destination, KV tile], speculative data, not mask edges
    relays: dict = field(default_factory=dict)  # (destination, KV tile) -> source with a first-hop copy
    corrections: list = field(default_factory=list)
    plan_ms: float = 0.0
    token_counts: np.ndarray | None = None
    overhead_sent: np.ndarray | None = None
    overhead_recv: np.ndarray | None = None


def requirements(plan: Plan) -> tuple[np.ndarray, np.ndarray]:
    queries = np.stack([(plan.work == r).any(axis=(0, 2)) for r in range(plan.ranks)])
    keys = np.stack([(plan.work == r).any(axis=(0, 1)) for r in range(plan.ranks)])
    return queries, keys


def routes(plan: Plan) -> tuple:
    """Two-hop KV routes, query sends, and FP32 partial-return routes.

    All routes are all-head and tile-deduplicated. First-hop copies are available
    before any relay. Token ownership never changes during attention correction.
    """
    qneed, kneed = requirements(plan)
    first, second, queries, returns = set(), set(), set(), set()
    for dst in range(plan.ranks):
        for tile in np.where(kneed[dst] | plan.push[dst])[0]:
            owner = int(plan.token_owner[tile])
            if dst == owner:
                continue
            source = int(plan.relays.get((dst, int(tile)), owner))
            if source == dst:
                raise ValueError('A remote dependency cannot relay from itself')
            if source != owner:
                first.add((owner, source, int(tile)))
                second.add((source, dst, int(tile)))
            else:
                first.add((owner, dst, int(tile)))
        for tile in np.where(qneed[dst])[0]:
            src = int(plan.token_owner[tile])
            if src != dst:
                queries.add((src, dst, int(tile)))
                returns.add((dst, src, int(tile)))
    return tuple(sorted(first)), tuple(sorted(second)), tuple(sorted(queries)), tuple(sorted(returns))


def evaluate(plan: Plan, sizes: np.ndarray, model: CostModel) -> dict:
    heads = plan.work.shape[0]
    pairs = sizes[:, None] * sizes[None, :]
    counts = (np.bincount(plan.token_owner, weights=sizes, minlength=plan.ranks)
              if plan.token_counts is None else plan.token_counts)
    compute = counts * model.token_ms
    compute += np.array([((plan.work == r) * pairs).sum() * model.pair_ms for r in range(plan.ranks)])
    sent = np.zeros(plan.ranks) if plan.overhead_sent is None else plan.overhead_sent.astype(float).copy()
    received = np.zeros(plan.ranks) if plan.overhead_recv is None else plan.overhead_recv.astype(float).copy()
    for index, transfers in enumerate(routes(plan)):
        per_token = heads * (2 * model.head_dim * model.element_bytes if index < 2 else model.head_dim *
                             model.element_bytes if index == 2 else 4 * (model.head_dim + 1))
        for src, dst, tile in transfers:
            amount = int(sizes[tile]) * per_token
            sent[src] += amount
            received[dst] += amount
    communication = np.maximum(sent, received) / (model.bandwidth_gbs * 1e6)
    exposed = np.maximum(0, communication - model.overlap_ms)
    if model.ignore_communication:
        exposed[:] = 0
    total = compute + exposed + model.planning_ms + len(plan.corrections) * model.correction_ms
    return dict(compute_ms=compute,
                exposed_ms=exposed,
                total_ms=total,
                bytes_sent=sent,
                bytes_recv=received,
                critical_ms=float(total.max()),
                lower_bound_ms=float(compute.mean() + model.planning_ms))


def make_plan(mask,
              owner,
              sizes,
              ranks,
              prefix,
              mode,
              model,
              prior=None,
              threshold=0.8,
              max_corrections=4,
              candidate_budget=64,
              delta=0.05,
              modality=True,
              pretransfer=True,
              token_counts=None,
              overhead_sent=None,
              overhead_recv=None,
              static_work=None) -> Plan:
    started = time.perf_counter()
    mask, owner, sizes = np.asarray(mask, bool), np.asarray(owner, np.int64), np.asarray(sizes, np.int64)
    n = len(owner)
    if mask.ndim != 3 or mask.shape[1:] != (n, n) or sizes.shape != (n, ) or np.any(sizes <= 0):
        raise ValueError('Invalid planner geometry')
    if np.any(owner < 0) or np.any(owner >= ranks) or not 0 <= prefix <= n:
        raise ValueError('Invalid ownership')
    if mode not in ('modality_static', 'prior_static', 'global', 'incremental'):
        raise ValueError('Unknown planner mode')
    work = np.broadcast_to(owner[None, :, None], mask.shape).copy()
    if modality:
        work[:, :prefix, :] = owner[None, None, :]
    if static_work is not None:
        if static_work.shape != work.shape or np.any(static_work < 0) or np.any(static_work >= ranks):
            raise ValueError('Invalid static attention-work template')
        work = static_work.copy()
        if not modality:
            work[:, :prefix, :] = owner[None, :prefix, None]
    work[~mask] = -1
    push = np.zeros((ranks, n), dtype=bool)
    if prior is not None and mode in ('prior_static', 'incremental') and pretransfer:
        if prior.shape != push.shape or np.any(prior < 0) or np.any(prior > 1):
            raise ValueError('Invalid rank x KV prior')
        push = prior >= threshold
    plan = Plan(owner.copy(),
                work,
                ranks,
                push,
                token_counts=token_counts,
                overhead_sent=overhead_sent,
                overhead_recv=overhead_recv)
    if mode in ('global', 'incremental'):
        for _ in range(max_corrections):
            before = evaluate(plan, sizes, model)
            if mode == 'incremental' and before['critical_ms'] <= (1 + delta) * before['lower_bound_ms']:
                break
            slow = int(np.argmax(before['total_ms']))
            hot = int(np.argmax(before['bytes_sent']))
            best, best_value = None, before['critical_ms']
            checked = 0
            # Stable ordering and bounded candidate counts, never wall-time cutoffs.
            candidates = range(n) if mode == 'global' else np.where(owner == slow)[0]
            for query in candidates:
                for dst in range(ranks):
                    if dst == owner[query] or checked >= max(1, candidate_budget // 2):
                        continue
                    checked += 1
                    moved = plan.work.copy()
                    selected = mask[:, query] & (owner[None, :] == dst)
                    if not selected.any():
                        continue
                    moved[:, query][selected] = dst
                    candidate = replace(plan, work=moved, corrections=plan.corrections + [('move_q', int(query), dst)])
                    value = evaluate(candidate, sizes, model)['critical_ms']
                    if value < best_value - 1e-12:
                        best, best_value = candidate, value
            _, kneed = requirements(plan)
            for tile in np.where(owner == hot)[0]:
                consumers = np.where(kneed[:, tile])[0]
                for relay in consumers:
                    if relay == hot or checked >= candidate_budget:
                        continue
                    checked += 1
                    mapping = dict(plan.relays)
                    for dst in consumers:
                        if dst != hot and dst != relay:
                            mapping[(int(dst), int(tile))] = int(relay)
                    candidate = replace(plan,
                                        relays=mapping,
                                        corrections=plan.corrections + [('replicate_kv', int(tile), int(relay))])
                    value = evaluate(candidate, sizes, model)['critical_ms']
                    if value < best_value - 1e-12:
                        best, best_value = candidate, value
            if best is None:
                break
            plan = best
    plan.plan_ms = (time.perf_counter() - started) * 1000
    return plan


def layout_traffic(token_owner, token_tiles, tile_owner, ranks, heads, dim, element_bytes) -> tuple:
    """Per-layer canonical tile assembly, FP32 summary exchange and output restore."""
    canonical = tile_owner[token_tiles]
    moved = canonical != token_owner
    original_counts = np.bincount(token_owner[moved], minlength=ranks)
    canonical_counts = np.bincount(canonical[moved], minlength=ranks)
    tile_counts = np.bincount(tile_owner, minlength=ranks)
    per_token = heads * dim * element_bytes
    summary_bytes = 3 * heads * dim * 4
    sent = (3 * original_counts + canonical_counts) * per_token + tile_counts * (ranks - 1) * summary_bytes
    received = (3 * canonical_counts + original_counts) * per_token + (len(tile_owner) - tile_counts) * summary_bytes
    return sent, received
