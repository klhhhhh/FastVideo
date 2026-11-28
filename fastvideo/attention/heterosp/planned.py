# SPDX-License-Identifier: Apache-2.0
"""Execute attention-work placement without migrating hidden-state ownership."""
from collections.abc import Generator
from typing import Any
import numpy as np
import torch
from .planner import Plan, requirements, routes
from .transport import Exchange, TensorSpec, BeginExchange, FinishExchange
from .executor import sparse_partial, merge


def validate_plan(plan: Plan, mask, tile_owner) -> None:
    exact = mask.detach().cpu().numpy()
    if exact.shape[0] != 1 or plan.work.shape != exact.shape[1:]:
        raise ValueError('Planned execution requires one batch with matching geometry')
    if not np.array_equal(plan.token_owner, tile_owner.cpu().numpy()):
        raise ValueError('Attention plans cannot change canonical ownership')
    if not np.array_equal(plan.work >= 0, exact[0]) or np.any(plan.work >= plan.ranks):
        raise ValueError('Every exact edge must have precisely one valid worker')
    if np.any(plan.work < -1) or plan.push.shape != (plan.ranks, len(tile_owner)):
        raise ValueError('Invalid execution plan')


def tile_cache(x, ids, tiles) -> dict:
    return {int(tile): x[:, tiles[ids] == tile].contiguous() for tile in torch.unique(tiles[ids]).tolist()}


def cached_exchange(cache, transfers, rank, sizes, batch, heads, dim, dtype, device, label) -> tuple:
    sends: dict = {}
    receives: dict = {}
    incoming: dict = {}
    for src, dst, tile in transfers:
        if src == rank:
            sends.setdefault(dst, []).append(tile)
        if dst == rank:
            incoming.setdefault(src, []).append(tile)
    payload = {peer: torch.cat([cache[t] for t in ts], dim=1) for peer, ts in sends.items()}
    for peer, ts in incoming.items():
        receives[peer] = TensorSpec((batch, int(sum(sizes[t] for t in ts)), heads, dim), dtype, device)
    return Exchange(label, payload, receives), incoming


def unpack(cache: dict, received: dict, incoming: dict, sizes) -> None:
    for peer, ts in incoming.items():
        offset = 0
        for tile in ts:
            count = int(sizes[tile])
            cache[tile] = received[peer][:, offset:offset + count]
            offset += count


def materialize(cache, needed, tiles, prototype) -> tuple:
    ids = torch.where(torch.as_tensor(needed, device=tiles.device)[tiles])[0]
    result = prototype.new_empty((prototype.shape[0], len(ids), *prototype.shape[2:]))
    for tile in np.where(needed)[0]:
        result[:, tiles[ids] == tile] = cache[int(tile)]
    return result, ids


def execute_plan(query,
                 key,
                 value,
                 ids,
                 owner,
                 tiles,
                 tile_owner,
                 mask,
                 rank,
                 plan: Plan,
                 sizes,
                 preloaded=None) -> Generator[Any, Any, torch.Tensor]:
    validate_plan(plan, mask, tile_owner)
    first, second, queries, returns = routes(plan)
    qneed, kneed = requirements(plan)
    kv = torch.cat((key, value))
    qcache, kcache = tile_cache(query, ids, tiles), tile_cache(kv, ids, tiles)
    if preloaded is not None:
        kcache.update(preloaded)
        first = tuple((src, dst, tile) for src, dst, tile in first if not plan.push[dst, tile])
    b, _, h, d = query.shape
    event, incoming = cached_exchange(kcache, first, rank, sizes, 2 * b, h, d, key.dtype, key.device,
                                      'planned_kv_first')
    yield BeginExchange(event)
    qevent, qincoming = cached_exchange(qcache, queries, rank, sizes, b, h, d, query.dtype, query.device, 'planned_q')
    qreceived = yield qevent
    unpack(qcache, qreceived, qincoming, sizes)
    received = yield FinishExchange(event.label)
    unpack(kcache, received, incoming, sizes)
    relay, relayed = cached_exchange(kcache, second, rank, sizes, 2 * b, h, d, key.dtype, key.device,
                                     'planned_kv_relay')
    yield BeginExchange(relay)
    work_mask = torch.as_tensor(plan.work == rank, device=query.device)[None]
    worker_q, qids = materialize(qcache, qneed[rank], tiles, query)
    # Compute canonical local KV while relayed data is in flight.
    state = sparse_partial(worker_q, key, value, tiles[qids], tiles[ids], work_mask)
    received = yield FinishExchange(relay.label)
    unpack(kcache, received, relayed, sizes)
    remote = kneed[rank] & (plan.token_owner != rank)
    remote_kv, kids = materialize(kcache, remote, tiles, kv)
    rk, rv = remote_kv.chunk(2)
    state = merge(state, sparse_partial(worker_q, rk, rv, tiles[qids], tiles[kids], work_mask))
    packed = torch.cat((state[0], state[1][..., None]), dim=-1).transpose(1, 2).contiguous()
    partial_cache = tile_cache(packed, qids, tiles)
    ret, returned = cached_exchange(partial_cache, returns, rank, sizes, b, h, d + 1, torch.float32, query.device,
                                    'planned_partial_return')
    received = yield ret
    output = torch.zeros((b, h, len(ids), d), dtype=torch.float32, device=query.device)
    lse = torch.full((b, h, len(ids)), -torch.inf, dtype=torch.float32, device=query.device)

    def accumulate(cache: dict) -> None:
        for tile, tensor in cache.items():
            positions = torch.where(tiles[ids] == tile)[0]
            if not len(positions):
                continue
            updated = merge((output[:, :, positions], lse[:, :, positions]),
                            (tensor[..., :-1].transpose(1, 2), tensor[..., -1].transpose(1, 2)))
            output[:, :, positions], lse[:, :, positions] = updated

    accumulate(partial_cache)
    for peer in sorted(received):
        returned_cache: dict = {}
        unpack(returned_cache, {peer: received[peer]}, {peer: returned[peer]}, sizes)
        accumulate(returned_cache)
    return output.transpose(1, 2).to(query.dtype)
