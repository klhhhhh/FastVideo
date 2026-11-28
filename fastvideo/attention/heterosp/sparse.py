# SPDX-License-Identifier: Apache-2.0
"""H3 sparse execution with canonical tile pooling and transport-neutral phases."""
from collections.abc import Generator
import hashlib
import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _pool_tiles, _build_block_mask
from .transport import Exchange, TensorSpec
from .executor import sparse_partial, merge


def redistribute(x, old, new, rank, ranks, label) -> Generator[Exchange, dict[int, torch.Tensor], torch.Tensor]:
    """Redistribute valid BSHD rows, preserving global packed-ID order."""
    old_ids, new_ids = torch.where(old == rank)[0], torch.where(new == rank)[0]
    output = x.new_empty((x.shape[0], len(new_ids), *x.shape[2:]))
    sends, receives = {}, {}
    source_positions = {}
    for peer in range(ranks):
        take = torch.where(new[old_ids] == peer)[0]
        put = torch.where(old[new_ids] == peer)[0]
        source_positions[peer] = put
        if peer == rank:
            output[:, put] = x[:, take]
        else:
            sends[peer] = x[:, take].contiguous()
            receives[peer] = TensorSpec((x.shape[0], len(put), *x.shape[2:]), x.dtype, x.device)
    received = yield Exchange(label, sends, receives)
    for peer, tensor in received.items():
        output[:, source_positions[peer]] = tensor
    return output


def gather_tiles(local, tile_owner, rank, ranks, label) -> Generator[Exchange, dict[int, torch.Tensor], torch.Tensor]:
    """Gather only small tile summaries in canonical global tile order."""
    output = local.new_empty((local.shape[0], local.shape[1], len(tile_owner), local.shape[-1]))
    output[:, :, tile_owner == rank] = local
    sends, receives = {}, {}
    for peer in range(ranks):
        if peer == rank:
            continue
        sends[peer] = local.contiguous()
        shape = (local.shape[0], local.shape[1], int((tile_owner == peer).sum()), local.shape[-1])
        receives[peer] = TensorSpec(shape, local.dtype, local.device)
    received = yield Exchange(label, sends, receives)
    for peer, tensor in received.items():
        output[:, :, tile_owner == peer] = tensor
    return output


def vsa_program(q,
                k,
                v,
                gate,
                meta,
                rank,
                token_owner,
                ranks,
                layer=0,
                diagnostics=None,
                variant="naive",
                projector=None,
                runtime=None):
    """Naive full-KV Ring. Reconstruct split tiles before pooling, not via atomics.

    This preserves the single-GPU reduction layout. Attention-local redistribution
    restores packed ownership before returning; hidden states do not migrate.
    """
    token_tiles = meta.untile_combined_index // meta.tile_elems
    tile_owner = torch.empty(len(meta.variable_block_sizes), dtype=torch.long, device=q.device)
    for tile in range(len(tile_owner)):
        tile_owner[tile] = token_owner[torch.where(token_tiles == tile)[0][0]]
    owner = tile_owner[token_tiles]
    deferred = projector is not None
    if deferred and variant not in ("overlap", "planned"):
        raise ValueError("Deferred V/gate projection requires overlap execution")
    stacked = torch.cat((q, k) if deferred else (q, k, v), dim=0)
    stacked = yield from redistribute(stacked, token_owner, owner, rank, ranks, 'tile_assembly')
    if deferred:
        query, key = stacked.chunk(2)
    else:
        query, key, value = stacked.chunk(3)
    ids = torch.where(owner == rank)[0]
    prior_routes: tuple = ()
    prior_key_cache: dict = {}
    prior_incoming: dict = {}
    if variant == 'planned':
        if runtime is None:
            raise ValueError('Planned execution requires runtime options')
        from .planned import cached_exchange, tile_cache, unpack, execute_plan
        from .transport import BeginExchange, FinishExchange
        push = runtime.push(meta, layer, ranks)
        prior_routes = tuple((int(tile_owner[t]), dst, t) for dst in range(ranks) for t in range(len(tile_owner))
                             if push[dst, t] and int(tile_owner[t]) != dst)
        prior_key_cache = tile_cache(key, ids, token_tiles)
        prior_event, prior_incoming = cached_exchange(prior_key_cache, prior_routes, rank,
                                                      meta.variable_block_sizes.cpu().numpy(), q.shape[0], q.shape[2],
                                                      q.shape[3], q.dtype, q.device, 'prior_key')
    local_tiles = torch.where(tile_owner == rank)[0]
    reverse = torch.empty_like(tile_owner)
    reverse[local_tiles] = torch.arange(len(local_tiles), device=q.device)
    local_slot = reverse[token_tiles[ids]] * meta.tile_elems + meta.untile_combined_index[ids] % meta.tile_elems
    tile_buffer = stacked.new_zeros((stacked.shape[0], len(local_tiles) * meta.tile_elems, *stacked.shape[2:]))
    tile_buffer[:, local_slot] = stacked
    summaries = _pool_tiles(tile_buffer, meta.variable_block_sizes[local_tiles], meta.tile_elems)
    pooled = yield from gather_tiles(summaries, tile_owner, rank, ranks, 'pooled_qkv')
    if deferred:
        qp, kp = pooled.chunk(2)
    else:
        qp, kp, vp = pooled.chunk(3)
    if variant == 'planned':
        # Start after the summary exchange so its wait cannot serialize prior K
        # ahead of mask computation and deferred V projection.
        yield BeginExchange(prior_event)
    scores = qp @ kp.transpose(-1, -2) / q.shape[-1]**0.5
    sparsity = 0.0 if layer in meta.dense_layers else meta.VSA_sparsity
    mask = _build_block_mask(scores, meta.num_prefix_tiles, sparsity, meta.exempt, meta.video_tile_spans,
                             meta.span_sparsities)
    early = None
    if deferred:
        from .selective import early_key
        from .transport import BeginExchange, FinishExchange
        if ranks > 1 and variant == "overlap":
            yield BeginExchange(early_key(key, ids, owner, token_tiles, meta.num_prefix_tiles, mask, rank, ranks))
        v, gate = projector()
        value = yield from redistribute(v, token_owner, owner, rank, ranks, 'value_assembly')
        value_buffer = value.new_zeros((value.shape[0], len(local_tiles) * meta.tile_elems, *value.shape[2:]))
        value_buffer[:, local_slot] = value
        vs = _pool_tiles(value_buffer, meta.variable_block_sizes[local_tiles], meta.tile_elems)
        vp = yield from gather_tiles(vs, tile_owner, rank, ranks, 'pooled_value')
        if ranks > 1 and variant == 'overlap':
            early = yield FinishExchange('early_key')
    if diagnostics is not None:
        diagnostics['mask_sha256'] = hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()
    if variant == 'planned':
        sizes = meta.variable_block_sizes.cpu().numpy()
        prior_value_cache = tile_cache(value, ids, token_tiles)
        prior_value_event, value_incoming = cached_exchange(prior_value_cache, prior_routes, rank, sizes, q.shape[0],
                                                            q.shape[2], q.shape[3], q.dtype, q.device, 'prior_value')
        yield BeginExchange(prior_value_event)
        plan, plan_stats = runtime.plan(mask, meta, layer, tile_owner, token_owner, ranks, q.shape[-1],
                                        q.element_size())
        if diagnostics is not None:
            diagnostics.update(plan_stats)
        received = yield FinishExchange('prior_key')
        unpack(prior_key_cache, received, prior_incoming, sizes)
        received = yield FinishExchange('prior_value')
        unpack(prior_value_cache, received, value_incoming, sizes)
        preloaded = {
            tile: torch.cat((prior_key_cache[tile], prior_value_cache[tile]))
            for ts in prior_incoming.values()
            for tile in ts
        }
        output = yield from execute_plan(query, key, value, ids, owner, token_tiles, tile_owner, mask, rank, plan,
                                         sizes, preloaded)
    elif variant in ('balanced', 'lockstep', 'direct', 'alltoallv', 'overlap'):
        from .balanced import balanced_attention
        output = yield from balanced_attention(query, key, value, ids, owner, token_tiles, meta.num_prefix_tiles, mask,
                                               rank, ranks, variant, early)
    elif variant == 'naive':
        state, block = None, torch.stack((key, value))
        for step in range(ranks):
            source = (rank - step) % ranks
            kid = torch.where(owner == source)[0]
            state = merge(state, sparse_partial(query, block[0], block[1], token_tiles[ids], token_tiles[kid], mask))
            if step + 1 < ranks:
                previous, following = (rank - 1) % ranks, (rank + 1) % ranks
                next_source = (rank - step - 1) % ranks
                shape = (2, q.shape[0], int((owner == next_source).sum()), q.shape[2], q.shape[3])
                received = yield Exchange(f'sparse_ring_{step}', {following: block},
                                          {previous: TensorSpec(shape, q.dtype, q.device)})
                block = received[previous]
        assert state is not None
        output = state[0].transpose(1, 2).to(q.dtype)
    else:
        raise ValueError(f'Unknown sparse execution variant: {variant}')
    output = yield from redistribute(output, owner, token_owner, rank, ranks, 'restore_attention')
    if gate is not None:
        original_ids = torch.where(token_owner == rank)[0]
        coarse = (torch.softmax(scores, dim=-1) @ vp).permute(0, 2, 1, 3).to(output.dtype)
        output = torch.addcmul(output, coarse[:, token_tiles[original_ids]], gate)
    return output
