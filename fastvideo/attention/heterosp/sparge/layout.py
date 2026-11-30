# SPDX-License-Identifier: Apache-2.0
"""Video-only Hilbert permutation in packed H3 token coordinates."""
from dataclasses import dataclass
from math import prod

import numpy as np
import torch


def hilbert_order(shape) -> np.ndarray:
    """Sort a rectangular 3-D grid by Skilling's Hilbert transpose index.

    Coordinates are (time, height, width). Restrict a containing power-of-two
    cube to real coordinates; never insert padding tokens into attention.
    """
    if len(shape) != 3 or any(int(n) != n or n <= 0 for n in shape):
        raise ValueError('Video shapes must contain three positive integers')
    bits = max(1, (max(shape) - 1).bit_length())
    if bits * 3 > 63:
        raise ValueError('Hilbert index exceeds int64')
    points = np.indices(shape).reshape(3, -1).T.astype(np.int64)
    x = points.copy()
    q = 1 << (bits - 1)
    while q > 1:
        p = q - 1
        for axis in range(3):
            high = (x[:, axis] & q) != 0
            swap = (x[:, 0] ^ x[:, axis]) & p
            x[:, 0] ^= np.where(high, p, swap)
            x[:, axis] ^= np.where(high, 0, swap)
        q >>= 1
    for axis in range(1, 3):
        x[:, axis] ^= x[:, axis - 1]
    correction = np.zeros(len(x), dtype=np.int64)
    q = 1 << (bits - 1)
    while q > 1:
        correction ^= np.where((x[:, 2] & q) != 0, q - 1, 0)
        q >>= 1
    x ^= correction[:, None]
    distance = np.zeros(len(x), dtype=np.int64)
    for bit in range(bits - 1, -1, -1):
        for axis in range(3):
            distance = (distance << 1) | ((x[:, axis] >> bit) & 1)
    return np.argsort(distance, kind='stable')


@dataclass(frozen=True)
class PackedLayout:
    """Segments use token counts for Text/Audio and token-grid shapes for video."""
    segments: tuple
    labels: tuple

    def __post_init__(self) -> None:
        if len(self.segments) != len(self.labels) or not self.segments:
            raise ValueError('Each packed segment requires an explicit modality/region label')
        if len(set(self.labels)) != len(self.labels):
            raise ValueError('Use distinct labels for separate regions')
        for segment in self.segments:
            if isinstance(segment, int):
                if segment < 0:
                    raise ValueError('Negative segment length')
            elif len(segment) != 3 or any(int(n) != n or n <= 0 for n in segment):
                raise ValueError('Video segment must be a positive 3-D token grid')
        if self.length <= 0:
            raise ValueError('Empty sequence')

    @property
    def length(self) -> int:
        return sum(s if isinstance(s, int) else prod(s) for s in self.segments)

    def arrays(self) -> tuple:
        order, labels, coords = [], [], []
        offset = 0
        for region, segment in enumerate(self.segments):
            if isinstance(segment, int):
                ids = np.arange(segment)
                xyz = np.full((segment, 3), -1, dtype=np.int64)
            else:
                ids = hilbert_order(segment)
                xyz = np.indices(segment).reshape(3, -1).T[ids]
            order.extend((ids + offset).tolist())
            labels.extend([region] * len(ids))
            coords.extend(xyz.tolist())
            offset += len(ids)
        return np.array(order, dtype=np.int64), np.array(labels), np.array(coords)

    def indices(self, device) -> tuple:
        order = torch.as_tensor(self.arrays()[0], device=device)
        return order, torch.argsort(order)

    def as_dict(self) -> dict:
        return dict(segments=self.segments,
                    labels=self.labels,
                    token_order='video_hilbert_3d',
                    coordinates='post_patch_time_height_width')
