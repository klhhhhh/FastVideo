# SPDX-License-Identifier: Apache-2.0
"""Lossless rectangular bitmask records with geometry and provenance checks."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .layout import PackedLayout


def save_record(path, selection, layout, parameters, *, prompt_id, seed, step, layer, input_source) -> str:
    if input_source not in ('synthetic', 'checkpoint') or step < 0 or layer < 0:
        raise ValueError('Explicit input source and nonnegative step/layer are required')
    if selection.head_dim not in (64, 128):
        raise ValueError('Record requires the actual Sparge head dimension')
    mask = selection.mask.detach().cpu().numpy()
    qflags = selection.query_similar.detach().cpu().numpy()
    kflags = selection.key_similar.detach().cpu().numpy()
    meta = dict(schema_version=1,
                selector='sparge_upstream_cdf',
                layout=layout.as_dict(),
                head_dim=selection.head_dim,
                kv_element_bytes=2,
                query_block=selection.query_block,
                key_block=selection.key_block,
                parameters=vars(parameters),
                prompt_id=str(prompt_id),
                seed=int(seed),
                step=int(step),
                layer=int(layer),
                input_source=input_source,
                mask_kind='qk_selected_before_online_pv_skip',
                bitorder='little')
    from .selector import UPSTREAM_COMMIT
    meta['upstream_commit'] = UPSTREAM_COMMIT
    document = json.dumps(meta, sort_keys=True)
    validate_geometry(mask, qflags, kflags, meta)
    packed = np.packbits(mask.reshape(-1), bitorder='little')
    checksum = hashlib.sha256(document.encode() + mask.tobytes() + qflags.tobytes() + kflags.tobytes()).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream,
                            shape=np.array(mask.shape),
                            bits=packed,
                            query_similar=qflags,
                            key_similar=kflags,
                            metadata=document,
                            sha256=checksum)
    return checksum


def validate_geometry(mask, qflags, kflags, meta) -> PackedLayout:
    if meta['schema_version'] != 1 or meta['bitorder'] != 'little':
        raise ValueError('Unsupported record schema')
    desc = meta['layout']
    layout = PackedLayout(tuple(tuple(s) if isinstance(s, list) else s for s in desc['segments']),
                          tuple(desc['labels']))
    bq, bk = meta['query_block'], meta['key_block']
    if (bq, bk) not in ((128, 64), (64, 128)):
        raise ValueError('Unsupported block geometry')
    nq, nk = (layout.length + bq - 1) // bq, (layout.length + bk - 1) // bk
    if mask.dtype != bool or mask.ndim != 4 or min(mask.shape) < 1 or mask.shape[-2:] != (nq, nk):
        raise ValueError('Invalid rectangular BHQK mask')
    if qflags.dtype != bool or kflags.dtype != bool or qflags.shape != mask.shape[:-1] or kflags.shape != (
            *mask.shape[:2], nk):
        raise ValueError('Invalid self-similarity flags')
    if not mask.any(-1).all():
        raise ValueError('Empty query rows are invalid')
    if np.any(~mask & (~qflags[..., None] | ~kflags[..., None, :])):
        raise ValueError('Low-similarity rows/columns must be fully selected')
    return layout


def load_record(path) -> tuple:
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(int(n) for n in data['shape'])
        if len(shape) != 4 or min(shape) <= 0:
            raise ValueError('Invalid mask shape')
        count = int(np.prod(shape))
        bits = data['bits']
        if bits.dtype != np.uint8 or bits.ndim != 1 or len(bits) != (count + 7) // 8:
            raise ValueError('Invalid packed payload')
        unpacked = np.unpackbits(bits, bitorder='little')
        if unpacked[count:].any():
            raise ValueError('Nonzero padding bits')
        mask = unpacked[:count].reshape(shape).astype(bool)
        document = str(data['metadata'])
        qflags, kflags = data['query_similar'], data['key_similar']
        expected = hashlib.sha256(document.encode() + mask.tobytes() + qflags.tobytes() + kflags.tobytes()).hexdigest()
        if expected != str(data['sha256']):
            raise ValueError('Record checksum mismatch')
        meta = json.loads(document)
        layout = validate_geometry(mask, qflags, kflags, meta)
        return mask, qflags, kflags, meta, layout
