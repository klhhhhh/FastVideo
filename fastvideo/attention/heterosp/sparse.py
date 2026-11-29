# SPDX-License-Identifier: Apache-2.0
"""H3 sparse execution with canonical tile pooling and transport-neutral phases."""
from collections.abc import Generator
from contextlib import nullcontext
import hashlib
import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _pool_tiles, _build_block_mask
from .transport import BeginExchange, Exchange, FinishExchange, TensorSpec
from .executor import sparse_partial, merge
from .layout import LayoutCache


def redistribute(x,
                 old,
                 new,
                 rank,
                 ranks,
                 label,
                 routes=None) -> Generator[Exchange, dict[int, torch.Tensor], torch.Tensor]:
    """Redistribute valid BSHD rows, preserving global packed-ID order."""
    if routes is None:
        old_ids, new_ids = torch.where(old == rank)[0], torch.where(new == rank)[0]
        routes = (len(new_ids), [torch.where(new[old_ids] == p)[0]
                                 for p in range(ranks)], [torch.where(old[new_ids] == p)[0] for p in range(ranks)])
    length, outgoing, incoming = routes
    output = x.new_empty((x.shape[0], length, *x.shape[2:]))
    sends, receives = {}, {}
    output.index_copy_(1, incoming[rank], x.index_select(1, outgoing[rank]))
    for peer in range(ranks):
        if peer != rank:
            sends[peer] = x.index_select(1, outgoing[peer])
            receives[peer] = TensorSpec((x.shape[0], len(incoming[peer]), *x.shape[2:]), x.dtype, x.device)
    received = yield Exchange(label, sends, receives)
    for peer, tensor in received.items():
        output.index_copy_(1, incoming[peer], tensor)
    return output


def tile_summary_exchange(local: torch.Tensor, layout: LayoutCache, rank: int, ranks: int, label: str) -> Exchange:
    sends, receives = {}, {}
    for peer in range(ranks):
        if peer == rank:
            continue
        sends[peer] = local.contiguous()
        shape = (local.shape[0], local.shape[1], len(layout.rank_tiles[peer]), local.shape[-1])
        receives[peer] = TensorSpec(shape, local.dtype, local.device)
    return Exchange(label, sends, receives)


def local_tile_summaries(local: torch.Tensor, layout: LayoutCache) -> torch.Tensor:
    output = local.new_empty((local.shape[0], local.shape[1], len(layout.tile_owner), local.shape[-1]))
    output.index_copy_(2, layout.local_tiles, local)
    return output


def assemble_tile_summaries(output: torch.Tensor, layout: LayoutCache, received: dict[int,
                                                                                      torch.Tensor]) -> torch.Tensor:
    for peer, tensor in received.items():
        output.index_copy_(2, layout.rank_tiles[peer], tensor)
    return output


def gather_tiles(local, layout, rank, ranks, label) -> Generator[Exchange, dict[int, torch.Tensor], torch.Tensor]:
    """Gather only small tile summaries in canonical global tile order."""
    output = local_tile_summaries(local, layout)
    received = yield tile_summary_exchange(local, layout, rank, ranks, label)
    return assemble_tile_summaries(output, layout, received)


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
                runtime=None,
                layout=None,
                check_mask=True,
                native_fine=False,
                full_kv=False,
                span=None):
    """Naive full-KV Ring. Reconstruct split tiles before pooling, not via atomics.

    This preserves the single-GPU reduction layout. Attention-local redistribution
    restores packed ownership before returning; hidden states do not migrate.
    """
    if layout is None:
        layout = LayoutCache(meta, token_owner, rank, ranks)
    if span is None:
        span = lambda _: nullcontext()
    token_tiles, tile_owner, owner = layout.token_tiles, layout.tile_owner, layout.canonical_owner
    ids, local_tiles, local_slot = layout.ids, layout.local_tiles, layout.local_slot
    native_fine = (native_fine and q.is_cuda and q.dtype == torch.bfloat16 and meta.tile_elems == 64 and ranks == 2
                   and variant in ('naive', 'balanced', 'lockstep', 'direct', 'alltoallv', 'overlap'))
    deferred = projector is not None
    if deferred and variant not in ("overlap", "planned"):
        raise ValueError("Deferred V/gate projection requires overlap execution")
    early_kv = runtime is not None and runtime.options.early_kv
    if early_kv and (not native_fine or not deferred or layout.redistributes or variant != 'overlap'):
        raise ValueError('Early full KV requires two BF16 CUDA ranks, whole tiles, and deferred V projection')
    with span('ring_assembly'):
        stacked = torch.cat((q, k) if deferred else (q, k, v), dim=0)
        if layout.redistributes:
            stacked = yield from redistribute(stacked, token_owner, owner, rank, ranks, 'tile_assembly',
                                              layout.assembly)
    if deferred:
        query, key = stacked.chunk(2)
    else:
        query, key, value = stacked.chunk(3)
    prior_routes: tuple = ()
    prior_key_cache: dict = {}
    prior_incoming: dict = {}
    if variant == 'planned':
        if runtime is None:
            raise ValueError('Planned execution requires runtime options')
        from .planned import cached_exchange, tile_cache, unpack, execute_plan
        push = runtime.push(meta, layer, ranks)
        prior_routes = tuple((int(tile_owner[t]), dst, t) for dst in range(ranks) for t in range(len(tile_owner))
                             if push[dst, t] and int(tile_owner[t]) != dst)
        prior_key_cache = tile_cache(key, ids, token_tiles)
        prior_event, prior_incoming = cached_exchange(prior_key_cache, prior_routes, rank,
                                                      meta.variable_block_sizes.cpu().numpy(), q.shape[0], q.shape[2],
                                                      q.shape[3], q.dtype, q.device, 'prior_key')
    with span('ring_pool'):
        tile_buffer = stacked.new_zeros((stacked.shape[0], len(local_tiles) * meta.tile_elems, *stacked.shape[2:]))
        tile_buffer.index_copy_(1, local_slot, stacked)
        summaries = _pool_tiles(tile_buffer, meta.variable_block_sizes.index_select(0, local_tiles), meta.tile_elems)
    del tile_buffer
    if early_kv:
        from .native import full_shard_exchange

        # NCCL can serialize operations on one group. Post the small exchange
        # first so scoring can proceed while the full shards are in flight.
        pooled = local_tile_summaries(summaries, layout)
        yield BeginExchange(tile_summary_exchange(summaries, layout, rank, ranks, 'pooled_qkv'))
        with span('ring_early_key_post'):
            yield BeginExchange(full_shard_exchange(layout, key, 'full_key'))
        value, gate = projector()
        with span('ring_early_value_post'):
            yield BeginExchange(full_shard_exchange(layout, value, 'full_value'))
        with span('ring_pool_gather'):
            received = yield FinishExchange('pooled_qkv')
            pooled = assemble_tile_summaries(pooled, layout, received)
    else:
        with span('ring_pool_gather'):
            pooled = yield from gather_tiles(summaries, layout, rank, ranks, 'pooled_qkv')
    if deferred:
        qp, kp = pooled.chunk(2)
    else:
        qp, kp, vp = pooled.chunk(3)
    if variant == 'planned':
        # Start after the summary exchange so its wait cannot serialize prior K
        # ahead of mask computation and deferred V projection.
        yield BeginExchange(prior_event)
    with span('ring_score_mask'):
        scores = qp @ kp.transpose(-1, -2) / q.shape[-1]**0.5
        sparsity = 0.0 if layer in meta.dense_layers else meta.VSA_sparsity
        mask = _build_block_mask(scores, meta.num_prefix_tiles, sparsity, meta.exempt, meta.video_tile_spans,
                                 meta.span_sparsities)
    early = None
    native = None
    if native_fine:
        from .native import NativeAttention
        with span('ring_demand_sync'):
            native = NativeAttention(layout, mask, variant, span, full_kv, early_kv)
    if deferred and not early_kv:
        from .selective import early_key
        if ranks > 1 and variant == "overlap":
            event = native.early_key(key) if native is not None else early_key(key, ids, owner, token_tiles,
                                                                               meta.num_prefix_tiles, mask, rank, ranks)
            yield BeginExchange(event)
        v, gate = projector()
        value = v
        if layout.redistributes:
            with span('ring_assembly'):
                value = yield from redistribute(v, token_owner, owner, rank, ranks, 'value_assembly', layout.assembly)
        with span('ring_pool'):
            value_buffer = value.new_zeros((value.shape[0], len(local_tiles) * meta.tile_elems, *value.shape[2:]))
            value_buffer.index_copy_(1, local_slot, value)
            vs = _pool_tiles(value_buffer, meta.variable_block_sizes.index_select(0, local_tiles), meta.tile_elems)
        del value_buffer
        with span('ring_pool_gather'):
            vp = yield from gather_tiles(vs, layout, rank, ranks, 'pooled_value')
        if ranks > 1 and variant == 'overlap':
            with span('ring_early_key_wait'):
                early = yield FinishExchange('early_key')
    if check_mask and diagnostics is not None:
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
    elif early_kv:
        assert native is not None and runtime is not None
        output = yield from native.run_early(query, key, value, full_kv, runtime.options.early_kv_split_prefix)
        if gate is not None:
            with span('ring_pool'):
                buffer = value.new_zeros((value.shape[0], len(local_tiles) * meta.tile_elems, *value.shape[2:]))
                buffer.index_copy_(1, local_slot, value)
                vs = _pool_tiles(buffer, meta.variable_block_sizes.index_select(0, local_tiles), meta.tile_elems)
            with span('ring_pool_gather'):
                vp = yield from gather_tiles(vs, layout, rank, ranks, 'pooled_value')
    elif native is not None:
        output = yield from native.run(query, key, value, early)
    elif variant in ('balanced', 'lockstep', 'direct', 'alltoallv', 'overlap'):
        from .balanced import balanced_attention
        with span('ring_fine_legacy'):
            output = yield from balanced_attention(query, key, value, ids, owner, token_tiles, meta.num_prefix_tiles,
                                                   mask, rank, ranks, variant, early)
    elif variant == 'naive':
        state, block = None, torch.stack((key, value))
        for step in range(ranks):
            source = (rank - step) % ranks
            kid = layout.peer_ids[source]
            with span('ring_fine_legacy'):
                partial = sparse_partial(query, block[0], block[1], token_tiles[ids], token_tiles[kid], mask)
            with span('ring_merge'):
                state = merge(state, partial)
            if step + 1 < ranks:
                previous, following = (rank - 1) % ranks, (rank + 1) % ranks
                next_source = (rank - step - 1) % ranks
                shape = (2, q.shape[0], len(layout.rows[next_source]), q.shape[2], q.shape[3])
                received = yield Exchange(f'sparse_ring_{step}', {following: block},
                                          {previous: TensorSpec(shape, q.dtype, q.device)})
                block = received[previous]
        assert state is not None
        output = state[0].transpose(1, 2).to(q.dtype)
    else:
        raise ValueError(f'Unknown sparse execution variant: {variant}')
    if layout.redistributes:
        with span('ring_restore'):
            output = yield from redistribute(output, owner, token_owner, rank, ranks, 'restore_attention',
                                             layout.restore)
    if gate is not None:
        original_ids = layout.original_ids
        coarse = (torch.softmax(scores, dim=-1) @ vp).permute(0, 2, 1, 3).to(output.dtype)
        output = torch.addcmul(output, coarse[:, token_tiles[original_ids]], gate)
    return output
