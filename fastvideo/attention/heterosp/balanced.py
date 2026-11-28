# SPDX-License-Identifier: Apache-2.0
"""Replicated prefix data with split-KV work and a video-only Ring."""
from collections.abc import Generator
from typing import Any
import torch
from .transport import Exchange, TensorSpec
from .executor import sparse_partial, merge


def replicate_prefix(stacked, ids, owner, tiles, prefix, rank,
                     ranks) -> Generator[Exchange, dict[int, torch.Tensor], tuple]:
    prefix_ids = torch.where(tiles < prefix)[0]
    result = stacked.new_empty((stacked.shape[0], len(prefix_ids), *stacked.shape[2:]))
    local = stacked[:, tiles[ids] < prefix].contiguous()
    result[:, owner[prefix_ids] == rank] = local
    sends, receives = {}, {}
    for peer in range(ranks):
        if peer != rank:
            sends[peer] = local
            receives[peer] = TensorSpec((stacked.shape[0], int((owner[prefix_ids] == peer).sum()), *stacked.shape[2:]),
                                        stacked.dtype, stacked.device)
    received = yield Exchange('prefix_qkv', sends, receives)
    for peer, value in received.items():
        result[:, owner[prefix_ids] == peer] = value
    return result, prefix_ids


def balanced_attention(query,
                       key,
                       value,
                       ids,
                       owner,
                       tiles,
                       prefix,
                       mask,
                       rank,
                       ranks,
                       variant="balanced",
                       early=None) -> Generator[Any, Any, Any]:
    replicated, prefix_ids = yield from replicate_prefix(torch.cat((query, key, value)), ids, owner, tiles, prefix,
                                                         rank, ranks)
    pq, pk, pv = replicated.chunk(3)
    # Each canonical KV occurs on exactly one rank in this split-KV reduction.
    part = sparse_partial(pq, key, value, tiles[prefix_ids], tiles[ids], mask)
    packed = torch.cat((part[0], part[1][..., None]), dim=-1).transpose(1, 2).contiguous()
    sends, receives = {}, {}
    local_prefix = owner[prefix_ids] == rank
    selected = packed[:, local_prefix]
    state = (selected[..., :-1].transpose(1, 2), selected[..., -1].transpose(1, 2))
    for peer in range(ranks):
        if peer != rank:
            sends[peer] = packed[:, owner[prefix_ids] == peer].contiguous()
            receives[peer] = TensorSpec(tuple(selected.shape), selected.dtype, selected.device)
    received = yield Exchange('prefix_partial_return', sends, receives)
    for peer in sorted(received):
        tensor = received[peer]
        state = merge(state, (tensor[..., :-1].transpose(1, 2), tensor[..., -1].transpose(1, 2)))
    output = torch.empty_like(query)
    output[:, tiles[ids] < prefix] = state[0].transpose(1, 2).to(query.dtype)
    video_ids = ids[tiles[ids] >= prefix]
    vq = query[:, tiles[ids] >= prefix]
    video = sparse_partial(vq, pk, pv, tiles[video_ids], tiles[prefix_ids], mask)
    if variant == 'overlap':
        from .selective import overlapped_video
        video = yield from overlapped_video(vq, key, value, ids, owner, tiles, prefix, mask, rank, ranks, video, early)
    elif variant != 'balanced':
        from .selective import selective_video
        video = yield from selective_video(vq, key, value, ids, owner, tiles, prefix, mask, rank, ranks, video, variant)
    else:
        block = torch.stack((key[:, tiles[ids] >= prefix], value[:, tiles[ids] >= prefix]))
        for step in range(ranks):
            source = (rank - step) % ranks
            kid = torch.where((owner == source) & (tiles >= prefix))[0]
            video = merge(video, sparse_partial(vq, block[0], block[1], tiles[video_ids], tiles[kid], mask))
            if step + 1 < ranks:
                previous, following = (rank - 1) % ranks, (rank + 1) % ranks
                next_source = (rank - step - 1) % ranks
                length = int(((owner == next_source) & (tiles >= prefix)).sum())
                received = yield Exchange(
                    f'video_ring_{step}', {following: block},
                    {previous: TensorSpec((2, query.shape[0], length, *query.shape[2:]), query.dtype, query.device)})
                block = received[previous]
    output[:, tiles[ids] >= prefix] = video[0].transpose(1, 2).to(query.dtype)
    return output
