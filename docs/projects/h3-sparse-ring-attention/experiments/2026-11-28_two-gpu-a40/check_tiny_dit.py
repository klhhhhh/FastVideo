# SPDX-License-Identifier: Apache-2.0
"""Compare the packed H3 DiT forward with fixed random parameters across SP layouts."""
import argparse
import json
from math import prod
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from check_sparse_ring import checked_output, collect, VARIANTS
from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAMetadataBuilder
from fastvideo.attention.selector import _component_attention_backend_scope
from fastvideo.distributed import cleanup_dist_env_and_memory, maybe_init_distributed_environment_and_model_parallel
from fastvideo.forward_context import set_forward_context
from fastvideo.mlx_runtime.minimax_h3 import build_packed_layout, build_row_timesteps
from fastvideo.models.dits.minimax_h3 import MiniMaxH3Transformer3DModel
from fastvideo.models.loader.utils import set_default_torch_dtype
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.tests.mlx.tiny_h3 import build_tiny_h3_config, initialize_model_parameters

VIDEO_TILES = (9, 12, 12)


def fixture(device: torch.device) -> tuple[dict[str, torch.Tensor], Any]:
    layout = build_packed_layout(7, 9, 24, 24, 6)
    text, audio, video = (layout.text_indices, layout.audio_indices, layout.video_indices)
    time_values, time_indices = build_row_timesteps(layout, 0.7, 0.4)
    arch = build_tiny_h3_config().arch_config
    generator = torch.Generator().manual_seed(2028)

    def rows(indices: Any, width: int) -> torch.Tensor:
        return torch.randn(1, len(indices), width, generator=generator).to(device=device, dtype=torch.bfloat16)

    meta = MiniMaxH3VSAMetadataBuilder().build(
        current_timestep=0,
        patch_size=(1, 1, 1),
        VSA_sparsity=0.9,
        packed_segments=(len(text), len(audio), VIDEO_TILES),
        device=device,
        tile_size=64,
    )
    assert meta.total_seq_length == layout.sequence_length
    inputs = dict(hidden_states=rows(video, arch.in_channels * prod(arch.patch_size)),
                  audio_hidden_states=rows(audio, arch.audio_in_channels),
                  encoder_hidden_states=rows(text, arch.text_dim))
    fixtures = dict(timestep=time_values,
                    timestep_indices=time_indices,
                    token_tags=layout.token_tags,
                    position_ids=layout.position_ids,
                    video_indices=video,
                    audio_indices=audio,
                    text_indices=text)
    inputs.update({key: torch.from_numpy(value).to(device) for key, value in fixtures.items()})
    return inputs, meta


def build_and_run(variant: str, device: torch.device, inputs: dict[str, torch.Tensor],
                  meta: Any) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    config = build_tiny_h3_config()
    if variant in VARIANTS:
        config.heterosp = {'variant': variant}
    if variant == 'planned':
        config.heterosp['cost_model'] = dict(bandwidth_gbs=50, pair_ms=1e-8)
    with (set_default_torch_dtype(torch.bfloat16),
          _component_attention_backend_scope(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3)):
        model = MiniMaxH3Transformer3DModel(config, hf_config={}).eval()
    initialize_model_parameters(model)
    model.to(device=device, dtype=torch.bfloat16)
    with set_forward_context(0, meta):
        video, audio = model(**inputs)
    adapters = [block.attn.distributed_attention for block in model.transformer_blocks]
    return video, audio, [type(adapter).__name__ for adapter in adapters]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('oracle', 'ulysses', 'ring'), required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    assert int(os.environ['WORLD_SIZE']) == (1 if args.mode == 'oracle' else 2)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    try:
        maybe_init_distributed_environment_and_model_parallel(tp_size=1,
                                                              sp_size=dist_world_size(),
                                                              ring_size=2 if args.mode == 'ring' else 1)
        assert dist.get_backend() == 'nccl'
        inputs, meta = fixture(device)
        with torch.inference_mode():
            if args.mode == 'oracle':
                video, audio, _ = build_and_run('oracle', device, inputs, meta)
                torch.save((video.cpu(), audio.cpu()), args.oracle)
                return
            expected_video, expected_audio = torch.load(args.oracle, weights_only=True, map_location=device)
            rows = []
            for variant in (VARIANTS if args.mode == 'ring' else ('ulysses', )):
                video, audio, adapters = build_and_run(variant, device, inputs, meta)
                parts = collect(
                    dict(rank=rank,
                         video=checked_output(video, expected_video),
                         audio=checked_output(audio, expected_audio),
                         adapters=adapters))
                rows.append(dict(variant=variant, ranks=parts))
                if rank == 0:
                    print(
                        f'{variant}: video={[part["video"]["close"] for part in parts]} '
                        f'audio={[part["audio"]["close"] for part in parts]}',
                        flush=True)
            if rank == 0:
                args.output.write_text(json.dumps(dict(tokens=meta.total_seq_length, cases=rows), indent=2) + '\n')
            assert all(part[stream]['close'] for row in rows for part in row['ranks'] for stream in ('video', 'audio'))
    finally:
        cleanup_dist_env_and_memory()


def dist_world_size() -> int:
    return int(os.environ['WORLD_SIZE'])


if __name__ == '__main__':
    main()
