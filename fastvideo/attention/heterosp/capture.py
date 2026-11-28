# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager capture of the executed mask, without changing selector semantics."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path

import numpy as np

_RECORDER: ContextVar = ContextVar('h3_mask_recorder', default=None)


def load_mask(path):
    """Decode the full batch/head/query CSR mask; never infer absent records."""
    with np.load(path, allow_pickle=False) as data:
        shape = tuple(int(v) for v in data['shape'])
        ptr, indices = data['indptr'], data['indices']
        if len(shape) != 4 or shape[-2] != shape[-1]:
            raise ValueError('Expected a square BHQQ mask')
        rows = int(np.prod(shape[:-1]))
        if len(ptr) != rows + 1 or ptr[0] != 0 or ptr[-1] != len(indices) or np.any(np.diff(ptr) < 0):
            raise ValueError('Invalid CSR row pointers')
        if np.any(indices < 0) or np.any(indices >= shape[-1]):
            raise ValueError('Invalid CSR column')
        result = np.zeros((rows, shape[-1]), dtype=bool)
        for row in range(rows):
            cols = indices[ptr[row]:ptr[row + 1]]
            if len(np.unique(cols)) != len(cols):
                raise ValueError('Duplicate CSR column')
            result[row, cols] = True
        if hashlib.sha256(result.tobytes()).hexdigest() != str(data['mask_sha256']):
            raise ValueError('Mask checksum mismatch')
        return result.reshape(shape)


class MaskRecorder:
    """One prompt/seed per directory. Repeated step/layer writes are errors."""

    def __init__(self, directory, prompt_id, seed, dump_layers=()):
        self.directory = Path(directory)
        self.prompt_id, self.seed = str(prompt_id), int(seed)
        self.dump_layers = tuple(dump_layers)

    def record(self, mask, meta, layer, qkv=None):
        if layer < 0:
            raise ValueError('Capture requires an explicit transformer layer index')
        array = mask.detach().cpu().numpy()
        if array.dtype != bool or array.ndim != 4 or array.shape[-2:] != (len(meta.variable_block_sizes), ) * 2:
            raise ValueError('Mask geometry does not match metadata')
        prefix = meta.num_prefix_tiles
        if not array[..., :prefix, :].all() or (meta.exempt and not array[..., :, :prefix].all()):
            raise ValueError('Prefix mask violates H3 semantics')
        geometry = dict(schema_version=1,
                        tile_elems=meta.tile_elems,
                        num_prefix_tiles=prefix,
                        num_video_tiles=meta.num_video_tiles,
                        tile_sizes=meta.variable_block_sizes.cpu().tolist(),
                        packed_to_tile_slot=meta.untile_combined_index.cpu().tolist(),
                        video_tile_spans=meta.video_tile_spans,
                        packed_segments=getattr(meta, 'packed_segments', ()),
                        patch_size=getattr(meta, 'patch_size', ()))
        geometry_json = json.dumps(geometry, sort_keys=True)
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'geometry.json'
        if path.exists() and path.read_text() != geometry_json:
            raise ValueError('Geometry changed within a capture directory')
        path.write_text(geometry_json)
        (directory / 'masks').mkdir(exist_ok=True)
        target = directory / 'masks' / f'step_{int(meta.current_timestep):03d}_layer_{layer:03d}.npz'
        flat = array.reshape(-1, array.shape[-1])
        counts = flat.sum(-1, dtype=np.int64)
        indices = np.nonzero(flat)[1].astype(np.int32)
        values = dict(shape=np.array(array.shape),
                      indptr=np.r_[0, np.cumsum(counts)],
                      indices=indices,
                      mask_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                      prompt_id=self.prompt_id,
                      seed=self.seed,
                      step=int(meta.current_timestep),
                      layer=layer,
                      sparsity=meta.VSA_sparsity,
                      exempt=meta.exempt,
                      geometry_sha256=hashlib.sha256(geometry_json.encode()).hexdigest())
        video = array[..., prefix:, prefix:]
        video_counts = video.sum(-1)
        if video_counts.size and np.all(video_counts == video_counts.flat[0]):
            width = int(video_counts.flat[0])
            values['topk_idx'] = np.nonzero(video.reshape(-1, video.shape[-1]))[1].reshape(
                *video.shape[:-1], width).astype(np.int16 if video.shape[-1] < 32768 else np.int32)
        with target.open('xb') as stream:
            np.savez_compressed(stream, **values)
        if layer in self.dump_layers and qkv is not None:
            # FP32 CPU storage preserves BF16 values exactly without NumPy BF16 support.
            with target.with_suffix('.qkv.npz').open('xb') as stream:
                np.savez(stream,
                         **{
                             name: value.detach().float().cpu().numpy()
                             for name, value in zip(('q', 'k', 'v'), qkv, strict=True)
                         },
                         source_dtype=str(qkv[0].dtype),
                         layout='padded_tile_bshd',
                         mask_sha256=values['mask_sha256'],
                         geometry_sha256=values['geometry_sha256'])


@contextmanager
def capture_masks(recorder):
    token = _RECORDER.set(recorder)
    try:
        yield recorder
    finally:
        _RECORDER.reset(token)


def record_mask(mask, meta, layer, qkv):
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.record(mask, meta, layer, qkv)
