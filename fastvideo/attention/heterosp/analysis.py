# SPDX-License-Identifier: Apache-2.0
"""Offline exact-mask accounting and weighted Q/KV minimum vertex cover."""
from collections import deque
import numpy as np


def demand(mask: np.ndarray, owner: np.ndarray, ranks: int) -> np.ndarray:
    """Return rank x head x KV tile demand, deduplicated across query tiles."""
    return np.stack([mask[:, owner == rank].any(axis=1) for rank in range(ranks)])


def prior_metrics(exact, pushed, tile_bytes):
    exact, pushed = np.asarray(exact, bool), np.asarray(pushed, bool)
    needed = float((exact * tile_bytes).sum())
    sent = float((pushed * tile_bytes).sum())
    useful = float(((exact & pushed) * tile_bytes).sum())
    return dict(prior_recall=useful / needed if needed else 1.0,
                prior_byte_precision=useful / sent if sent else float(not needed),
                prior_overfetch_bytes=sent - useful,
                residual_bytes=needed - useful)


def jaccard(left, right):
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 1.0


def weighted_cover(edges, query_bytes, kv_bytes):
    """Exact weighted bipartite vertex cover via an integer-capacity minimum cut."""
    edges = np.asarray(edges, bool)
    q, k = edges.shape
    qw, kw = np.asarray(query_bytes), np.asarray(kv_bytes)
    if qw.shape != (q, ) or kw.shape != (k, ) or np.any(qw < 0) or np.any(kw < 0):
        raise ValueError('Invalid vertex weights')
    if np.any(qw != qw.astype(np.int64)) or np.any(kw != kw.astype(np.int64)):
        raise ValueError('Byte weights must be integers')
    source, sink = q + k, q + k + 1
    graph: list[list[list[int]]] = [[] for _ in range(sink + 1)]

    def add(a: int, b: int, capacity: int) -> None:
        graph[a].append([b, int(capacity), len(graph[b])])
        graph[b].append([a, 0, len(graph[a]) - 1])

    infinite = int(qw.sum() + kw.sum()) + 1
    for i in range(q):
        add(source, i, qw[i])
    for j in range(k):
        add(q + j, sink, kw[j])
    for i, j in zip(*np.nonzero(edges), strict=True):
        add(int(i), q + int(j), infinite)
    while True:
        level = [-1] * len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for to, capacity, _ in graph[node]:
                if capacity > 0 and level[to] < 0:
                    level[to] = level[node] + 1
                    queue.append(to)
        if level[sink] < 0:
            break
        cursor = [0] * len(graph)

        def send(node: int, amount: int, cursor: list[int] = cursor, level: list[int] = level) -> int:
            if node == sink:
                return amount
            while cursor[node] < len(graph[node]):
                edge = graph[node][cursor[node]]
                to, capacity, reverse = edge
                if capacity > 0 and level[to] == level[node] + 1:
                    pushed = send(to, min(amount, capacity))
                    if pushed:
                        edge[1] -= pushed
                        graph[to][reverse][1] += pushed
                        return pushed
                cursor[node] += 1
            return 0

        while send(source, infinite):
            pass
    reachable = {source}
    queue = deque([source])
    while queue:
        for to, capacity, _ in graph[queue.popleft()]:
            if capacity > 0 and to not in reachable:
                reachable.add(to)
                queue.append(to)
    return np.array([i not in reachable for i in range(q)]), np.array([q + j in reachable for j in range(k)])


def traffic(mask, owner, sizes, ranks, head_dim=128, element_bytes=2):
    """Logical all-head and per-head remote payload, plus Ring step imbalance."""
    need = demand(mask, owner, ranks)
    remote = owner[None, None, :] != np.arange(ranks)[:, None, None]
    head = need & remote
    whole = need.any(axis=1) & remote[:, 0]
    h = mask.shape[0]
    kv = sizes * 2 * head_dim * element_bytes
    received = (whole * kv * h).sum(axis=1)
    sent = np.array([(whole[:, owner == r] * kv[owner == r] * h).sum() for r in range(ranks)])
    head_received = (head * kv).sum(axis=(1, 2))
    step_rho = []
    for step in range(ranks):
        work = np.array([mask[:, owner == r][:, :, owner == ((r - step) % ranks)].sum() for r in range(ranks)])
        step_rho.append(float(work.max() / work.mean()) if work.any() else 1.0)
    denominator = (owner[None, :] != np.arange(ranks)[:, None]).sum(axis=1)
    return dict(bytes_sent=sent.tolist(),
                bytes_recv=received.tolist(),
                head_bytes_recv=head_received.tolist(),
                u_r=np.divide(whole.sum(1), denominator, out=np.zeros(ranks), where=denominator != 0).tolist(),
                head_u_r=np.divide(head.sum((1, 2)), denominator * h, out=np.zeros(ranks), where=denominator
                                   != 0).tolist(),
                rho_step=step_rho,
                hot_tile_ranks=whole.sum(0).tolist())
