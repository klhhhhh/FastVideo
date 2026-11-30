# SPDX-License-Identifier: Apache-2.0
"""Explicit single-GPU H3 attention replacement for B0 experiments."""
import inspect
from math import prod

import torch
from torch import nn

from .selector import Parameters, reference_attention


class H3SpargeAttention(nn.Module):
    """Accept BSHD Q/K/V after H3 QK normalization and RoPE, restore output order."""

    def __init__(self, selector, layout, parameters=None, execution='native', recorder=None, layer=0) -> None:
        super().__init__()
        parameters = Parameters() if parameters is None else parameters
        if execution not in ('native', 'reference'):
            raise ValueError('Choose native or explicit reference execution')
        if execution == 'reference' and parameters.pv_threshold != 50:
            raise ValueError('Reference evaluator does not implement PV threshold tuning')
        self.selector, self.layout, self.parameters = selector, layout, parameters
        self.execution, self.recorder, self.layer = execution, recorder, layer
        self._indices: dict[torch.device, tuple] = {}

    def forward(self, query, key, value, original_seq_len=None, freqs_cis=None, **kwargs) -> tuple:
        if torch.is_grad_enabled():
            raise RuntimeError('Sparge experiment adapter is inference-only')
        if freqs_cis is not None or kwargs:
            raise ValueError('Apply H3 RoPE before Sparge; VSA gates and extra attention options are unsupported')
        if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
            raise ValueError('Expected matching BSHD Q/K/V')
        if query.shape[1] != self.layout.length or original_seq_len not in (None, self.layout.length):
            raise ValueError('Packed token geometry changed; construct an adapter for the new geometry')
        if key.device != query.device or value.device != query.device or key.dtype != query.dtype or value.dtype != query.dtype:
            raise ValueError('Q/K/V must share device and dtype')
        if self.execution == 'native' and (not query.is_cuda or query.dtype not in (torch.float16, torch.bfloat16)
                                           or query.shape[1] < 128 or query.shape[-1] not in (64, 128)):
            raise ValueError('Native Sparge requires CUDA FP16/BF16, at least 128 tokens and head dim 64/128')
        if query.device not in self._indices:
            self._indices[query.device] = self.layout.indices(query.device)
        order, inverse = self._indices[query.device]
        q, k, v = [x.index_select(1, order).transpose(1, 2).contiguous() for x in (query, key, value)]
        selection = None
        if self.execution == 'reference' or self.recorder is not None:
            selection = self.selector.select(q, k, self.parameters)
        if self.execution == 'native':
            out = self.selector.native(q, k, v, self.parameters)
        else:
            out = reference_attention(q, k, v, selection)
        if self.recorder is not None:
            from fastvideo.forward_context import get_forward_context
            self.recorder(selection, self.layout, self.parameters, get_forward_context().current_timestep, self.layer)
        return out.transpose(1, 2).index_select(1, inverse).to(query.dtype), None


def install_h3_sparge(model, selector, layout, parameters_by_layer, *, execution='native', recorder=None) -> int:
    """Replace main DiT attention modules before execution, leaving refiners dense.

    Requires initialized single-rank FastVideo parallel state. Validate every
    target before mutation. This B-only helper does not modify shared dispatch.
    """
    from fastvideo.distributed.parallel_state import get_sp_world_size
    from fastvideo.models.dits.minimax_h3 import MiniMaxH3Attention
    if get_sp_world_size() != 1:
        raise ValueError('B1/B2 gates must pass before distributed Sparge is enabled')
    targets = [
        block.attn for block in getattr(model, 'transformer_blocks', ()) if isinstance(block.attn, MiniMaxH3Attention)
    ]
    if not targets:
        raise ValueError('No main H3 attention layers found')
    replacements = []
    for attention in targets:
        if attention.to_gate_compress is not None or attention._layer_idx not in parameters_by_layer:
            raise ValueError('Require dense H3 weights and explicit parameters for every main layer')
        replacements.append((attention,
                             H3SpargeAttention(selector, layout, parameters_by_layer[attention._layer_idx], execution,
                                               recorder, attention._layer_idx)))
    expected: dict[str, list[int]] = {'text_indices': [], 'audio_indices': [], 'video_indices': []}
    offset = 0
    for segment, label in zip(layout.segments, layout.labels, strict=True):
        if isinstance(segment, int):
            if label not in ('text', 'audio'):
                raise ValueError('H3 integer segments must be labeled text or audio')
            field, length = label + '_indices', segment
        else:
            field, length = 'video_indices', prod(segment)
        expected[field].extend(range(offset, offset + length))
        offset += length
    signature = inspect.signature(model.forward)

    def check_layout(module, args, kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        for field, indices in expected.items():
            actual = arguments.get(field)
            if actual is None or not torch.equal(actual, torch.tensor(indices, device=actual.device,
                                                                      dtype=actual.dtype)):
                raise ValueError('H3 input indices do not match the declared Sparge packed geometry')

    previous = getattr(model, '_sparge_layout_hook', None)
    if previous is not None:
        previous.remove()
    model._sparge_layout_hook = model.register_forward_pre_hook(check_layout, with_kwargs=True)
    for attention, replacement in replacements:
        attention.distributed_attention = replacement
    return len(replacements)
