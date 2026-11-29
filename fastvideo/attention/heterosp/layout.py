# SPDX-License-Identifier: Apache-2.0
"""Fixed hidden-state ownership and aligned packed-token metadata."""
from functools import cached_property

import numpy as np
import torch
from .placement import Geometry, partition


def balanced_owner(meta, ranks, device, tile_aligned_prefix=False) -> torch.Tensor:
    """Balance prefix tokens separately from whole video tiles by true size."""
    tiles = meta.untile_combined_index.to(device) // meta.tile_elems
    sizes = meta.variable_block_sizes.cpu().numpy()
    prefix = meta.num_prefix_tiles
    owner = torch.empty(len(tiles), dtype=torch.long, device=device)
    prefix_ids = torch.where(tiles < prefix)[0]
    if tile_aligned_prefix and prefix:
        geometry = Geometry(sizes[:prefix], 0, np.zeros((prefix, 3)))
        prefix_owner = torch.as_tensor(partition(geometry, ranks), device=device)
        owner[prefix_ids] = prefix_owner[tiles[prefix_ids]]
    else:
        owner[prefix_ids] = torch.arange(len(prefix_ids), device=device) % ranks
    if prefix < len(sizes):
        geometry = Geometry(sizes[prefix:], 0, np.zeros((len(sizes) - prefix, 3)))
        video_owner = torch.as_tensor(partition(geometry, ranks), device=device)
        owner[tiles >= prefix] = video_owner[tiles[tiles >= prefix] - prefix]
    return owner


def select_layout(hidden, rotary, adaln, timestep, owner, rank) -> tuple:
    """Select all token-associated arrays using the same immutable global IDs."""
    ids = torch.where(owner == rank)[0]
    return (hidden[:, ids].contiguous(), tuple(x[ids].contiguous()
                                               for x in rotary), adaln[ids].contiguous(), timestep[ids].contiguous())


class LayoutCache:
    """Per-forward canonical tile geometry, shared by all H3 attention layers."""

    def __init__(self, meta, token_owner: torch.Tensor, rank: int, ranks: int):
        self.meta = meta
        self.token_owner = token_owner
        self.rank = rank
        self.ranks = ranks
        self.tile = meta.tile_elems
        self.prefix = meta.num_prefix_tiles
        device = token_owner.device
        self.device = device
        owners, slots = torch.stack((token_owner, meta.untile_combined_index)).cpu().numpy()
        tiles = slots // self.tile
        _, first = np.unique(tiles, return_index=True)
        tile_owner = owners[first]
        canonical = tile_owner[tiles]
        self.slots_cpu = slots
        self.tiles_cpu = tiles
        self.tile_owner_cpu = tile_owner
        self.tile_sizes_cpu = np.bincount(tiles)
        self.canonical_owner = self.tensor(canonical)
        self.tile_owner = self.tensor(tile_owner)
        self.token_tiles = meta.untile_combined_index // self.tile
        self.rows = tuple(np.flatnonzero(canonical == peer) for peer in range(ranks))
        self.input_rows = tuple(np.flatnonzero(owners == peer) for peer in range(ranks))
        self.peer_ids = tuple(self.tensor(rows) for rows in self.rows)
        self.ids = self.peer_ids[rank]
        self.redistributes = not np.array_equal(owners, canonical)
        self.original_ids = self.tensor(self.input_rows[rank])
        self.length = len(self.input_rows[rank])
        self.rank_tiles = tuple(self.tensor(np.flatnonzero(tile_owner == peer)) for peer in range(ranks))
        self.local_tiles = self.rank_tiles[rank]
        local_slots = np.searchsorted(np.flatnonzero(tile_owner == rank), tiles[self.rows[rank]]) * self.tile
        self.local_slot = self.tensor(local_slots + slots[self.rows[rank]] % self.tile)
        self.assembly = self.routes(self.input_rows, self.rows)
        self.restore = self.routes(self.rows, self.input_rows)

    def tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=self.device, dtype=torch.long)

    def routes(self, src, dst) -> tuple:
        """Local row indices for every send and receive in packed-ID order."""
        sends = [self.tensor(np.flatnonzero(np.isin(src[self.rank], rows, assume_unique=True))) for rows in dst]
        receives = [self.tensor(np.flatnonzero(np.isin(dst[self.rank], rows, assume_unique=True))) for rows in src]
        return len(dst[self.rank]), sends, receives

    @cached_property
    def native_geometry(self):
        from .native import NativeGeometry
        return NativeGeometry(self)
