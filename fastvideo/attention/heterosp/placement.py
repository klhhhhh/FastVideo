# SPDX-License-Identifier: Apache-2.0
"""Immutable token geometry and tile ownership, separate from attention work."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Geometry:
    sizes: np.ndarray
    prefix: int
    coordinates: np.ndarray

    def __post_init__(self):
        if self.sizes.ndim != 1 or np.any(self.sizes <= 0):
            raise ValueError('Tile sizes must be a positive vector')
        if not 0 <= self.prefix <= len(self.sizes) or self.coordinates.shape != (len(self.sizes), 3):
            raise ValueError('Invalid prefix or coordinate geometry')


def partition(geometry, ranks, mode='contiguous'):
    """Whole-tile partitions charge true sizes, including partial edge tiles.

    Exact equality is not always possible without splitting tiles. Return actual
    counts; callers enforce their epsilon rather than claiming equal-token balance.
    """
    if ranks < 1:
        raise ValueError('ranks must be positive')
    n = len(geometry.sizes)
    if mode == 'contiguous':
        order = np.arange(n)
    elif mode in ('spatial', '3d'):
        c = geometry.coordinates
        order = np.lexsort((c[:, 0], c[:, 2], c[:, 1])) if mode == 'spatial' else np.lexsort((c[:, 2], c[:, 1], c[:,
                                                                                                                  0]))
    else:
        raise ValueError('Unknown partition')
    # Minimize the largest contiguous real-token segment by integer bisection.
    ordered = geometry.sizes[order]
    low, high = int(ordered.max()), int(ordered.sum())
    while low < high:
        capacity = (low + high) // 2
        used, load = 1, 0
        for size in ordered:
            if load + size > capacity:
                used, load = used + 1, 0
            load += int(size)
        if used <= ranks:
            high = capacity
        else:
            low = capacity + 1
    owner = np.empty(n, dtype=np.int64)
    rank, load = 0, 0
    for tile in order:
        size = int(geometry.sizes[tile])
        if load + size > low:
            rank, load = rank + 1, 0
        owner[tile] = rank
        load += size
    return owner
