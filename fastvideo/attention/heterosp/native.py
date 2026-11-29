# SPDX-License-Identifier: Apache-2.0
"""Tile-aligned BF16 attention over one local and one remote NCCL shard."""
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager
import math
from typing import Any
import numpy as np
import torch

from .sparse_kernel import merge_cuda
from .layout import LayoutCache
from .transport import BeginExchange, Exchange, FinishExchange, TensorSpec


class TileRows:
    """Index maps between compact wire rows and padded native-kernel tiles."""

    def __init__(self, layout: LayoutCache, rows: np.ndarray):
        tile_ids, tile_slot = np.unique(layout.tiles_cpu[rows], return_inverse=True)
        self.tiles = layout.tensor(tile_ids)
        self.slots = layout.tensor(tile_slot * layout.tile + layout.slots_cpu[rows] % layout.tile)
        self.sizes = torch.as_tensor(layout.tile_sizes_cpu[tile_ids], device=layout.device, dtype=torch.int32)
        self.padded = len(tile_ids) * layout.tile
        self.length = len(rows)


class NativeGeometry:

    def __init__(self, layout: LayoutCache):
        self.video_rows = tuple(rows[layout.tiles_cpu[rows] >= layout.prefix] for rows in layout.rows)
        self.video = tuple(TileRows(layout, rows) for rows in self.video_rows)
        self.full = tuple(TileRows(layout, rows) for rows in layout.rows)
        prefix_rows = np.flatnonzero(layout.tiles_cpu < layout.prefix)
        self.prefix = TileRows(layout, prefix_rows)
        self.prefix_ranks = tuple(
            layout.tensor(np.flatnonzero(np.isin(prefix_rows, rows, assume_unique=True))) for rows in layout.rows)
        self.local_video = layout.tensor(np.searchsorted(layout.rows[layout.rank], self.video_rows[layout.rank]))
        self.local_prefix = layout.tensor(np.flatnonzero(layout.tiles_cpu[layout.rows[layout.rank]] < layout.prefix))
        self.query_tiles = tuple(
            layout.tensor(np.flatnonzero(layout.tile_owner_cpu[layout.prefix:] == rank) + layout.prefix)
            for rank in range(layout.ranks))


def _empty_state(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (query.shape[0], query.shape[2], query.shape[1])
    return query.new_zeros((*shape, query.shape[-1]), dtype=torch.float32), query.new_full(shape,
                                                                                           -torch.inf,
                                                                                           dtype=torch.float32)


def full_shard_exchange(layout: LayoutCache, tensor: torch.Tensor, label: str) -> Exchange:
    peer = 1 - layout.rank
    shape = (tensor.shape[0], len(layout.rows[peer]), *tensor.shape[2:])
    return Exchange(label, {peer: tensor}, {peer: TensorSpec(shape, tensor.dtype, tensor.device)})


class NativeAttention:
    """One rectangular block-sparse launch over all present KV tiles, or one per overlap window."""

    def __init__(self,
                 layout: LayoutCache,
                 mask: torch.Tensor,
                 variant: str,
                 span: Callable[[str], AbstractContextManager],
                 full_kv: bool = False,
                 early_kv: bool = False):
        self.layout = layout
        self.geometry = layout.native_geometry
        self.mask = mask
        self.variant = variant
        self.span = span
        self.rank = layout.rank
        self.peer = 1 - self.rank
        self.use_full_workspace = variant == 'naive' or (full_kv and variant == 'balanced')
        self.outgoing = self.geometry.local_video
        self.incoming = self.geometry.video[self.peer]
        if not early_kv and variant not in ('balanced', 'naive'):
            # A single compact device-to-host copy determines both peers' payload shapes.
            video_edges = mask.any(dim=(0, 1))
            demand = torch.stack([video_edges.index_select(0, tiles).any(dim=0)
                                  for tiles in self.geometry.query_tiles]).cpu().numpy()
            complete = True
            for source, destination in ((self.rank, self.peer), (self.peer, self.rank)):
                rows = self.geometry.video_rows[source]
                selected = demand[destination, layout.tiles_cpu[rows]]
                if not selected.all():
                    complete = False
                    rows = rows[selected]
                    if source == self.rank:
                        self.outgoing = layout.tensor(np.searchsorted(layout.rows[source], rows))
                    else:
                        self.incoming = TileRows(layout, rows)
            self.use_full_workspace = full_kv and variant == 'direct' and complete

    def early_key(self, key: torch.Tensor) -> Exchange:
        return Exchange(
            'early_key', {self.peer: key.index_select(1, self.outgoing)},
            {self.peer: TensorSpec((key.shape[0], self.incoming.length, *key.shape[2:]), key.dtype, key.device)})

    def run_early(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, full_kv: bool,
                  split_prefix: bool) -> Generator[FinishExchange, dict[int, torch.Tensor], torch.Tensor]:
        g = self.geometry
        local, remote = g.full[self.rank], g.full[self.peer]
        groups = [(key, value, local)]
        if split_prefix:
            video_query = query.index_select(1, g.local_video)
            prefix_query = query.index_select(1, g.local_prefix)
            rows = g.video[self.rank]
        else:
            video_query, rows = query, local
        if not full_kv:
            state = self._fine(video_query, rows, groups, partial=True)
        if split_prefix:
            prefix_state = self._dense_partial(prefix_query, key, value)
        with self.span('ring_kv_exchange'):
            keys = yield FinishExchange('full_key')
            values = yield FinishExchange('full_value')
        remote_key, remote_value = keys[self.peer], values[self.peer]
        groups.append((remote_key, remote_value, remote))
        if full_kv:
            return self._fine(query, local, groups)
        partial = self._fine(video_query, rows, groups[1:], partial=True)
        with self.span('ring_merge'):
            video = merge_cuda(state, partial)[0].transpose(1, 2).to(query.dtype)
        if not split_prefix:
            return video
        prefix_partial = self._dense_partial(prefix_query, remote_key, remote_value)
        with self.span('ring_merge'):
            prefix = merge_cuda(prefix_state, prefix_partial)[0].transpose(1, 2).to(query.dtype)
        output = torch.empty_like(query)
        output.index_copy_(1, g.local_video, video)
        output.index_copy_(1, g.local_prefix, prefix)
        return output

    def _dense_partial(self, query: torch.Tensor, key: torch.Tensor,
                       value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with self.span('ring_fine_fa2'):
            if not query.shape[1] or not key.shape[1]:
                return _empty_state(query)
            from fastvideo.attention.ring.kernels.attention import flash_attn_forward

            output, lse = flash_attn_forward(query, key, value, causal=False, softcap=0.0)
            return output.transpose(1, 2).float(), lse

    def _fine(self,
              query: torch.Tensor,
              qrows: TileRows,
              groups: list[tuple[torch.Tensor, torch.Tensor, TileRows]],
              partial: bool = False) -> Any:
        if not qrows.length:
            return _empty_state(query) if partial else query
        groups = [group for group in groups if group[2].length]
        if not groups:
            return _empty_state(query) if partial else torch.zeros_like(query)
        from fastvideo_kernel.block_sparse_attn import block_sparse_attn_triton
        from fastvideo_kernel.triton_kernels.index import map_to_index

        b, _, h, d = query.shape
        with self.span('ring_workspace'):
            q = query.new_zeros((b, h, qrows.padded, d))
            q.index_copy_(2, qrows.slots, query.transpose(1, 2))
            kv_len = sum(rows.padded for _, _, rows in groups)
            k = query.new_zeros((b, h, kv_len, d))
            v = torch.zeros_like(k)
            offset = 0
            for key, value, rows in groups:
                k[:, :, offset:offset + rows.padded].index_copy_(2, rows.slots, key.transpose(1, 2))
                v[:, :, offset:offset + rows.padded].index_copy_(2, rows.slots, value.transpose(1, 2))
                offset += rows.padded
            ktiles = torch.cat([rows.tiles for _, _, rows in groups])
            sizes = torch.cat([rows.sizes for _, _, rows in groups])
            # Preserve the native global KV traversal order even when NCCL placed
            # local tiles before remote ones in memory. Counts mask the unused slots.
            ktiles, physical = ktiles.sort()
            index, counts = map_to_index(self.mask.index_select(2, qrows.tiles).index_select(3, ktiles))
            index = physical.to(torch.int32)[index]
        # The Triton entry explicitly supports rectangular Q/KV and count-zero rows.
        # The hardware-specific square entry points use a different geometry contract.
        with self.span('ring_fine_native'):
            forward = block_sparse_attn_triton
            if partial:
                from fastvideo_kernel.triton_kernels import block_sparse_attn_triton as triton_kernel
                # Older kernel wheels retain the original BF16 partial path.
                forward = getattr(triton_kernel, 'triton_block_sparse_attn_forward_fp32', forward)
            output, lse = forward(q, k, v, index, counts, sizes)
        with self.span('ring_unpack'):
            output = output.index_select(2, qrows.slots)
            if partial:
                return output.float(), lse.index_select(2, qrows.slots) * math.log(2)
            return output.transpose(1, 2)

    def _prefix(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> Generator[Exchange, dict[int, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        prefix = self.geometry.prefix
        if not prefix.length:
            return query[:, :0], key[:, :0], value[:, :0]
        local = self.geometry.local_prefix
        own, peer = (self.geometry.prefix_ranks[i] for i in (self.rank, self.peer))
        payload = torch.stack([x.index_select(1, local) for x in (query, key, value)])
        event = Exchange(
            'prefix_qkv', {self.peer: payload},
            {self.peer: TensorSpec((3, query.shape[0], len(peer), *query.shape[2:]), query.dtype, query.device)})
        with self.span('ring_prefix_exchange'):
            received = yield event
            replicated = query.new_empty((3, query.shape[0], prefix.length, *query.shape[2:]))
            replicated.index_copy_(2, own, payload)
            replicated.index_copy_(2, peer, received[self.peer])
        pq, pk, pv = replicated.unbind(0)
        output, lse = self._dense_partial(pq, key, value)
        packed = torch.cat((output, lse[..., None]), dim=-1).transpose(1, 2)
        selected = packed.index_select(1, own)
        with self.span('ring_prefix_exchange'):
            received = yield Exchange('prefix_partial_return', {self.peer: packed.index_select(1, peer)},
                                      {self.peer: TensorSpec(tuple(selected.shape), selected.dtype, selected.device)})
        remote = received[self.peer]
        with self.span('ring_merge'):
            state = merge_cuda((selected[..., :-1].transpose(1, 2), selected[..., -1].transpose(1, 2)),
                               (remote[..., :-1].transpose(1, 2), remote[..., -1].transpose(1, 2)))
        return state[0].transpose(1, 2).to(query.dtype), pk, pv

    def run(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, early: dict[int, torch.Tensor] | None
    ) -> Generator[Exchange | BeginExchange | FinishExchange, dict[int, torch.Tensor], torch.Tensor]:
        rank, peer, g = self.rank, self.peer, self.geometry
        if self.use_full_workspace:
            label = 'sparse_ring_0' if self.variant == 'naive' else 'full_kv_workspace'
            with self.span('ring_kv_exchange'):
                received = yield Exchange(label, {peer: torch.stack((key, value))}, {
                    peer:
                    TensorSpec((2, query.shape[0], g.full[peer].length, *query.shape[2:]), query.dtype, query.device)
                })
            rk, rv = received[peer].unbind(0)
            return self._fine(query, g.full[rank], [(key, value, g.full[rank]), (rk, rv, g.full[peer])])

        prefix, pk, pv = yield from self._prefix(query, key, value)
        local = g.local_video
        vq = query.index_select(1, local)
        groups = [(key.index_select(1, local), value.index_select(1, local), g.video[rank]), (pk, pv, g.prefix)]
        if self.variant == 'overlap':
            payload = (value.index_select(1, self.outgoing) if early is not None else torch.stack(
                (key.index_select(1, self.outgoing), value.index_select(1, self.outgoing))))
            shape = (query.shape[0], self.incoming.length, *query.shape[2:])
            if early is None:
                shape = (2, *shape)
            exchange = Exchange('overlap_video_1', {peer: payload},
                                {peer: TensorSpec(shape, query.dtype, query.device)})
            yield BeginExchange(exchange)
            state = self._fine(vq, g.video[rank], groups, partial=True)
            with self.span('ring_kv_exchange'):
                received = yield FinishExchange(exchange.label)
            if self.incoming.length:
                rk, rv = (early[peer], received[peer]) if early is not None else received[peer].unbind(0)
                partial = self._fine(vq, g.video[rank], [(rk, rv, self.incoming)], partial=True)
                with self.span('ring_merge'):
                    state = merge_cuda(state, partial)
            video = state[0].transpose(1, 2).to(query.dtype)
        else:
            label = 'video_ring_0' if self.variant == 'balanced' else 'selected_video_1'
            with self.span('ring_kv_exchange'):
                received = yield Exchange(
                    label,
                    {peer: torch.stack((key.index_select(1, self.outgoing), value.index_select(1, self.outgoing)))}, {
                        peer:
                        TensorSpec(
                            (2, query.shape[0], self.incoming.length, *query.shape[2:]), query.dtype, query.device)
                    },
                    collective=self.variant == 'alltoallv')
            rk, rv = received[peer].unbind(0)
            video = self._fine(vq, g.video[rank], [*groups, (rk, rv, self.incoming)])
        output = torch.empty_like(query)
        output.index_copy_(1, g.local_prefix, prefix)
        output.index_copy_(1, local, video)
        return output
