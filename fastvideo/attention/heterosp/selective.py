# SPDX-License-Identifier: Apache-2.0
"""Exact-demand, all-head tile payloads with bounded direct-P2P rounds."""
from collections.abc import Generator
from typing import Any
import torch
from .executor import sparse_partial, merge
from .transport import Exchange, TensorSpec


def selected_ids(mask, tiles, owner, prefix, source, destination) -> torch.Tensor:
    """Both peers derive the same sorted payload without size handshakes."""
    queries = torch.unique(tiles[(owner == destination) & (tiles >= prefix)])
    needed = mask[:, :, queries].any(dim=(0, 1, 2))
    return torch.where((owner == source) & (tiles >= prefix) & needed[tiles])[0]


def selective_video(query, key, value, ids, owner, tiles, prefix, mask, rank, ranks, state,
                    variant) -> Generator[Exchange, dict[int, torch.Tensor], tuple]:
    qids = ids[tiles[ids] >= prefix]
    local = selected_ids(mask, tiles, owner, prefix, rank, rank)
    positions = torch.searchsorted(ids, local)
    state = merge(state, sparse_partial(query, key[:, positions], value[:, positions], tiles[qids], tiles[local], mask))
    # Lockstep: one source at a time. Direct: two peers per bounded receive wave.
    # The all-to-allv baseline intentionally allocates all peer payloads at once.
    width = 1 if variant == 'lockstep' else ranks - 1 if variant == 'alltoallv' else 2
    for start in range(1, ranks, max(1, width)):
        sends, receives, incoming = {}, {}, {}
        for distance in range(start, min(start + width, ranks)):
            source, destination = (rank - distance) % ranks, (rank + distance) % ranks
            take = selected_ids(mask, tiles, owner, prefix, rank, destination)
            positions = torch.searchsorted(ids, take)
            sends[destination] = torch.stack((key[:, positions], value[:, positions]))
            incoming[source] = selected_ids(mask, tiles, owner, prefix, source, rank)
            receives[source] = TensorSpec((2, key.shape[0], len(incoming[source]), *key.shape[2:]), key.dtype,
                                          key.device)
        received = yield Exchange(f'selected_video_{start}', sends, receives, collective=variant == 'alltoallv')
        for source in incoming:
            block = received[source]
            state = merge(state, sparse_partial(query, block[0], block[1], tiles[qids], tiles[incoming[source]], mask))
    return state


def early_key(key, ids, owner, tiles, prefix, mask, rank, ranks) -> Exchange:
    source, destination = (rank - 1) % ranks, (rank + 1) % ranks
    take = selected_ids(mask, tiles, owner, prefix, rank, destination)
    incoming = selected_ids(mask, tiles, owner, prefix, source, rank)
    return Exchange('early_key', {destination: key[:, torch.searchsorted(ids, take)].contiguous()},
                    {source: TensorSpec((key.shape[0], len(incoming), *key.shape[2:]), key.dtype, key.device)})


def overlapped_video(query,
                     key,
                     value,
                     ids,
                     owner,
                     tiles,
                     prefix,
                     mask,
                     rank,
                     ranks,
                     state,
                     early=None) -> Generator[Any, Any, Any]:
    """At most two KV receive buffers: consume one while the next is in flight."""
    from .transport import BeginExchange, FinishExchange
    qids = ids[tiles[ids] >= prefix]

    def exchange(distance) -> tuple:
        source, destination = (rank - distance) % ranks, (rank + distance) % ranks
        take = selected_ids(mask, tiles, owner, prefix, rank, destination)
        incoming = selected_ids(mask, tiles, owner, prefix, source, rank)
        positions = torch.searchsorted(ids, take)
        if distance == 1 and early is not None:
            tensor = value[:, positions].contiguous()
            shape = (key.shape[0], len(incoming), *key.shape[2:])
        else:
            tensor = torch.stack((key[:, positions], value[:, positions]))
            shape = (2, key.shape[0], len(incoming), *key.shape[2:])
        return Exchange(f'overlap_video_{distance}', {destination: tensor},
                        {source: TensorSpec(shape, key.dtype, key.device)}), incoming

    current = None
    if ranks > 1:
        current, incoming = exchange(1)
        yield BeginExchange(current)
    local = selected_ids(mask, tiles, owner, prefix, rank, rank)
    positions = torch.searchsorted(ids, local)
    state = merge(state, sparse_partial(query, key[:, positions], value[:, positions], tiles[qids], tiles[local], mask))
    for distance in range(1, ranks):
        received = yield FinishExchange(current.label)
        source = (rank - distance) % ranks
        block = received[source]
        kid = incoming
        if distance + 1 < ranks:
            current, incoming = exchange(distance + 1)
            yield BeginExchange(current)
        kblock, vblock = (early[source], block) if distance == 1 and early is not None else (block[0], block[1])
        state = merge(state, sparse_partial(query, kblock, vblock, tiles[qids], tiles[kid], mask))
    return state
