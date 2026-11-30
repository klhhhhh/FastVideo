# SPDX-License-Identifier: Apache-2.0
"""Scoped dense-QKV export and selected-step Sparge bitmask capture."""
from contextlib import contextmanager
from collections.abc import Callable
import json
from pathlib import Path

import numpy as np

from .records import save_record


class MaskRecorder:

    def __init__(self, directory, prompt_id, seed, *, input_source, steps, layers) -> None:
        if input_source not in ('synthetic', 'checkpoint'):
            raise ValueError('Declare synthetic or checkpoint provenance')
        self.directory = Path(directory)
        self.provenance = dict(prompt_id=str(prompt_id), seed=int(seed), input_source=input_source)
        self.steps, self.layers = frozenset(steps), frozenset(layers)
        if not self.steps or not self.layers or min(self.steps) < 0 or min(self.layers) < 0:
            raise ValueError('Explicit nonempty step and layer selections are required')

    def __call__(self, selection, layout, parameters, step, layer) -> None:
        if step in self.steps and layer in self.layers:
            save_record(self.directory / f'step_{step:03d}_layer_{layer:03d}.npz',
                        selection,
                        layout,
                        parameters,
                        step=step,
                        layer=layer,
                        **self.provenance)


@contextmanager
def capture_h3_qkv(model, directory, layout, *, prompt_id, seed, input_source, steps, layers):
    """Export before the original dense adapter, after normalization and RoPE.

    Call in the worker that owns the H3 model. FP32 arrays store BF16 values
    exactly. Hook lifetime is scoped; large QKV files are never Git artifacts.
    """
    from fastvideo.forward_context import get_forward_context
    from .adapter import H3SpargeAttention
    recorder = MaskRecorder(directory, prompt_id, seed, input_source=input_source, steps=steps, layers=layers)
    targets = {i: block.attn for i, block in enumerate(model.transformer_blocks) if i in recorder.layers}
    if set(targets) != recorder.layers or any(
            attn.to_gate_compress is not None or isinstance(attn.distributed_attention, H3SpargeAttention)
            for attn in targets.values()):
        raise ValueError('Capture requires valid main layers in a dense H3 model')
    hooks = []

    def hook(layer) -> Callable:

        def record(module, args):
            step = get_forward_context().current_timestep
            if step not in recorder.steps:
                return
            q, k, v = args[:3]
            if q.shape != k.shape or q.shape != v.shape or q.ndim != 4 or q.shape[1] != layout.length:
                raise ValueError('QKV does not match the declared packed geometry')
            meta = dict(**recorder.provenance,
                        step=step,
                        layer=layer,
                        tensor_layout='BSHD',
                        qk_stage='post_norm_rope',
                        source_dtype=str(q.dtype),
                        segments=layout.segments,
                        labels=layout.labels)
            recorder.directory.mkdir(parents=True, exist_ok=True)
            with (recorder.directory / f'step_{step:03d}_layer_{layer:03d}.qkv.npz').open('xb') as stream:
                np.savez(stream,
                         metadata=json.dumps(meta, sort_keys=True),
                         **{
                             name: x.detach().float().cpu().numpy()
                             for name, x in zip(('q', 'k', 'v'), (q, k, v), strict=True)
                         })

        return record

    try:
        for layer, attention in targets.items():
            hooks.append(attention.distributed_attention.register_forward_pre_hook(hook(layer)))
        yield
    finally:
        for handle in hooks:
            handle.remove()
