#!/usr/bin/env python3
"""Profile real FastH3 inference with recorded conditioning and optional resident blocks."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from examples.inference.basic import basic_fasth3 as basic
from fastvideo import VideoGenerator, envs
from fastvideo.attention.heterosp.runtime import Runtime
from fastvideo.forward_context import get_forward_context
from fastvideo.hooks.hooks import ModuleHookManager
from fastvideo.hooks.layerwise_offload import LayerwiseOffloadHook, LayerwiseOffloadState
from fastvideo.models.dits.minimax_h3_vsa_fp4 import STAGES
from fastvideo.models.loader.component_loader import PipelineComponentLoader
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_conditioning import (
    MINIMAX_H3_TEXT_TOKEN_TAGS_KEY,
    MiniMaxH3ConditioningStage,
)
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_denoising import MiniMaxH3DenoisingStage


VARIANTS = {
    'naive': {'variant': 'naive'},
    'balanced': {'variant': 'balanced', 'tile_aligned_prefix': True, 'full_kv': True},
    'split-prefix': {'variant': 'balanced', 'tile_aligned_prefix': True},
    'overlap': {'variant': 'overlap', 'tile_aligned_prefix': True},
    'early-kv': {'variant': 'overlap', 'tile_aligned_prefix': True, 'early_kv': True},
    'early-full-kv': {'variant': 'overlap', 'tile_aligned_prefix': True, 'early_kv': True, 'full_kv': True},
    'early-kv-fa2': {'variant': 'overlap', 'tile_aligned_prefix': True, 'early_kv': True, 'early_kv_split_prefix': True},
}


class DenoisingComplete(Exception):
    """Stop the diagnostic request after all four DiT forwards."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--conditioning', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resident-blocks', type=int, default=10)
    parser.add_argument('--resident-repeats', type=int, default=3)
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANTS), default=['naive', 'balanced'])
    parser.add_argument('--resident-only', action='store_true')
    parser.add_argument('--denoise-only', action='store_true')
    parser.add_argument('--seed', type=int, default=1000)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    cache = torch.load(options.conditioning, weights_only=True, map_location='cpu')
    args = basic.parse_args([
        '--model-path', str(options.model), '--prompt', cache['prompt'], '--num-gpus', '2',
        '--execution-backend', 'mp', '--profile', 'strict', '--vsa-kernel', 'triton', '--no-fa4',
        '--no-inference-torch-compile', '--no-torch-compile', '--no-compile-vae', '--no-parallel-vae',
        '--no-pin-cpu-memory', '--no-lazy-module-load', '--no-h3-sequential-load',
        '--height', '512', '--width', '896', '--num-frames', '124', '--steps', '5', '--seed', str(options.seed),
    ])
    basic.configure_environment(args)
    config = basic.build_generator_config(args)
    config.engine.execution_backend = 'external_launcher'
    config.engine.use_fsdp_inference = False
    config.engine.offload.dit_layerwise = True
    config.pipeline.experimental['ring_size'] = 2
    config.pipeline.experimental['pipeline_config'] = {'dit_config': {'heterosp': {'variant': 'naive'}}}

    load_component = PipelineComponentLoader.load_module
    original_denoise = MiniMaxH3DenoisingStage.forward
    prefetch = LayerwiseOffloadState.prefetch_params
    wait_and_replace = LayerwiseOffloadState.wait_and_replace_params
    flush = STAGES.flush
    active, placement, repeat = 'naive', 'offload', 0
    spans, kv_spans, state_layers = [], [], {}
    truncated = False

    def event(stream=None):
        marker = torch.cuda.Event(enable_timing=True)
        marker.record(stream)
        return marker

    def log_transfer(kind, state, method, stream=None, payload=0):
        start = event(stream)
        host = perf_counter()
        method(state)
        spans.append((kind, state_layers[state], int(get_forward_context().current_timestep), payload,
                      (perf_counter() - host) * 1000, start, event(stream)))

    def prefetch_timed(state):
        payload = sum(t.nbytes for t in state.cpu_named_parameters.values())
        log_transfer('prefetch', state, prefetch, state.async_copy_stream, payload)

    def wait_timed(state):
        payload = sum(t.nbytes for name, t in state.cpu_named_parameters.items()
                      if name not in state.gpu_named_parameters)
        log_transfer('ready_wait', state, wait_and_replace, payload=payload)

    def flush_timed():
        step = int(get_forward_context().current_timestep)
        kv_spans.extend((step, layer, start, end) for name, layer, start, end in STAGES._spans
                        if name == 'ring_kv_exchange')
        return flush()

    def load(module_name, **kwargs):
        return torch.nn.Identity() if module_name == 'text_encoder' else load_component(module_name, **kwargs)

    def feed(self, batch, runtime_args):
        assert batch.prompt == cache['prompt']
        batch.prompt_embeds = [cache['embeds']]
        batch.extra[MINIMAX_H3_TEXT_TOKEN_TAGS_KEY] = cache['tags']
        return batch

    def denoise(self, batch, runtime_args):
        nonlocal truncated
        transformer = self.transformer
        if placement == 'resident' and not truncated:
            if not 0 < options.resident_blocks < len(transformer.transformer_blocks):
                raise ValueError('--resident-blocks must fit inside the full checkpoint')
            blocks = transformer.transformer_blocks[:options.resident_blocks]
            for block in blocks:
                manager = ModuleHookManager.get_from(block)
                manager.remove_forward_hook(LayerwiseOffloadHook.name())
            transformer.transformer_blocks = blocks
            truncated = True
            torch.cuda.synchronize()
        settings = VARIANTS[active]
        transformer.heterosp = settings
        transformer.heterosp_runtime = Runtime(settings)
        state_layers.clear()
        spans.clear()
        kv_spans.clear()
        for index, block in enumerate(transformer.transformer_blocks):
            adapter = block.attn.distributed_attention
            adapter.layout, adapter.token_owner = None, None
            adapter.variant = 'naive'
            adapter.runtime = transformer.heterosp_runtime
            manager = ModuleHookManager.get_from(block)
            hook = manager.get_forward_hook(LayerwiseOffloadHook.name()) if manager else None
            if hook is not None:
                state_layers[hook.state] = index
        origin = event()
        if state_layers:
            next(iter(state_layers)).async_copy_stream.wait_event(origin)
        started = perf_counter()
        with (patch.object(LayerwiseOffloadState, 'prefetch_params', prefetch_timed),
              patch.object(LayerwiseOffloadState, 'wait_and_replace_params', wait_timed),
              patch.object(STAGES, 'flush', flush_timed)):
            result = original_denoise(self, batch, runtime_args)
        torch.cuda.synchronize()
        denoise_s = perf_counter() - started
        rank = torch.distributed.get_rank()
        with (options.output / f'timeline-rank{rank}.jsonl').open('a') as stream:
            record = {'variant': active, 'placement': placement, 'repeat': repeat, 'rank': rank,
                      'blocks': len(transformer.transformer_blocks), 'denoise_s': denoise_s,
                      'weight_spans': [dict(kind=kind, layer=layer, step=step, bytes=payload, cpu_ms=host,
                                            start_ms=origin.elapsed_time(start), end_ms=origin.elapsed_time(end))
                                       for kind, layer, step, payload, host, start, end in spans],
                      'kv_spans': [dict(layer=layer, step=step, start_ms=origin.elapsed_time(start),
                                        end_ms=origin.elapsed_time(end)) for step, layer, start, end in kv_spans]}
            stream.write(json.dumps(record) + '\n')
        if options.denoise_only:
            raise DenoisingComplete()
        return result

    with (envs.FASTVIDEO_H3_VSA_FP4.override(False), envs.FASTVIDEO_H3_VSA_TILE_FIRST.override(False),
          patch.object(PipelineComponentLoader, 'load_module', staticmethod(load)),
          patch.object(MiniMaxH3ConditioningStage, 'forward', feed),
          patch.object(MiniMaxH3DenoisingStage, 'forward', denoise)):
        generator = VideoGenerator.from_config(config)
        try:
            placements = [('resident', options.resident_repeats + 1)]
            if not options.resident_only:
                placements.insert(0, ('offload', 2))
            for placement, repeats in placements:
                for repeat in range(repeats):
                    STAGES.enabled = repeat == 1
                    variants = options.variants if repeat % 2 == 0 else reversed(options.variants)
                    for active in variants:
                        rank = torch.distributed.get_rank()
                        torch.distributed.barrier()
                        if rank == 0:
                            print('H3_PROFILE_RUN ' + json.dumps(dict(placement=placement, repeat=repeat, variant=active,
                                                                      spans=STAGES.enabled,
                                                                      denoise_only=options.denoise_only)), flush=True)
                        output = options.output / f'{placement}-{active}-{repeat}.mp4'
                        request = basic.build_request(args, output, options.seed)
                        started = perf_counter()
                        try:
                            generator.generate(request)
                        except RuntimeError as error:
                            if not options.denoise_only or not isinstance(error.__cause__, DenoisingComplete):
                                raise
                        elapsed = perf_counter() - started
                        if rank == 0:
                            key = 'request_through_denoise_s' if options.denoise_only else 'generation_s'
                            print('H3_PROFILE_DONE ' + json.dumps(dict(placement=placement, repeat=repeat,
                                                                        variant=active, **{key: elapsed})), flush=True)
        finally:
            generator.shutdown()


if __name__ == '__main__':
    main()
