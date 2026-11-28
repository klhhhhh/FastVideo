#!/usr/bin/env python3
"""Capture exact H3 masks on one GPU at the checkpoint's sparse trajectory."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/benchmarks/h3_baseline'))
from baseline import MODEL, capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--prompts', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dump-layers', type=int, nargs='*', default=[])
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('h3_example', ROOT / 'examples/inference/basic/basic_fasth3.py')
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    config = example.parse_args(['--model-path', args.model, '--prompt', 'capture', '--num-gpus', '1',
                                 '--execution-backend', 'uni', '--profile', 'strict', '--vsa-kernel', 'triton',
                                 '--no-fa4', '--no-inference-torch-compile', '--no-torch-compile',
                                 '--no-compile-vae', '--no-parallel-vae', '--vsa-sparsity', '0.9',
                                 '--vsa-tile-size', '64', '--height', '768', '--width', '1344',
                                 '--num-frames', '124', '--steps', '5'])
    example.configure_environment(config)
    # Import after configuring the execution path. No FP4/tile-first bypass is used.
    import fastvideo.envs as envs
    from fastvideo import VideoGenerator
    from fastvideo.attention.heterosp.capture import MaskRecorder, capture_masks
    args.output.mkdir(parents=True, exist_ok=False)
    prompts = json.loads(args.prompts.read_text())
    (args.output / 'prompts.json').write_text(json.dumps(prompts, indent=2))
    (args.output / 'config.json').write_text(json.dumps(vars(config), default=str, indent=2))
    (args.output / 'env.txt').write_text(capture(['git', 'rev-parse', 'HEAD']) + capture(['nvidia-smi']))
    with envs.FASTVIDEO_H3_VSA_FP4.override(False), envs.FASTVIDEO_H3_VSA_TILE_FIRST.override(False):
        generator = VideoGenerator.from_config(example.build_generator_config(config))
        try:
            for index, prompt in enumerate(prompts):
                directory = args.output / f'prompt_{index:03d}'
                config.prompt = prompt['prompt']
                recorder = MaskRecorder(directory, prompt['prompt_id'], prompt['seed'], args.dump_layers)
                with capture_masks(recorder):
                    generator.generate(example.build_request(config, directory / 'output.mp4', prompt['seed']))
                records = list((directory / 'masks').glob('step_*_layer_*.npz'))
                records = [p for p in records if not p.name.endswith('.qkv.npz')]
                if len(records) != 200:
                    raise RuntimeError(f'Expected 4 x 50 masks, got {len(records)}; do not use incomplete captures')
        finally:
            generator.shutdown()


if __name__ == '__main__':
    main()
