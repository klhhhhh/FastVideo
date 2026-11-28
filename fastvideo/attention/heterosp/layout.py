# SPDX-License-Identifier: Apache-2.0
"""Fixed hidden-state ownership and aligned packed-token metadata."""
import numpy as np
import torch
from .placement import Geometry, partition


def balanced_owner(meta, ranks, device) -> torch.Tensor:
    """Balance prefix tokens separately from whole video tiles by true size."""
    tiles = meta.untile_combined_index.to(device) // meta.tile_elems
    sizes = meta.variable_block_sizes.cpu().numpy()
    prefix = meta.num_prefix_tiles
    owner = torch.empty(len(tiles), dtype=torch.long, device=device)
    prefix_ids = torch.where(tiles < prefix)[0]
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
