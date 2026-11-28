#!/usr/bin/env python3
"""Run the official FastH3 generation contract with experimental pure-Ring options."""
import importlib.util
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    spec = importlib.util.spec_from_file_location('basic_fasth3', ROOT / 'examples/inference/basic/basic_fasth3.py')
    basic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(basic)
    parser = basic.build_parser(__doc__)
    parser.add_argument('--heterosp-config', required=True, type=Path)
    args = parser.parse_args()
    options = json.loads(args.heterosp_config.read_text())
    from fastvideo.attention.heterosp.runtime import Options
    Options(**options)
    if args.num_gpus < 2 or args.profile != 'strict' or args.inference_torch_compile or args.torch_compile:
        parser.error('Require >=2 GPUs, --profile strict, --no-torch-compile and --no-inference-torch-compile')
    if args.vsa_kernel != 'triton':
        parser.error('Use --vsa-kernel triton for the validated eager reference semantics')
    basic.configure_environment(args)
    basic.validate_profile_dependencies(args)
    config = basic.build_generator_config(args)
    config.pipeline.experimental['ring_size'] = args.num_gpus
    config.pipeline.experimental['pipeline_config'] = {'dit_config': {'heterosp': options}}
    from fastvideo import VideoGenerator
    from fastvideo.api.compat import generator_config_to_fastvideo_args
    # Fail early if nested configuration did not survive the public API adapter.
    parsed = generator_config_to_fastvideo_args(config)
    if parsed.pipeline_config.dit_config.heterosp != options or parsed.ring_size != args.num_gpus:
        raise ValueError('HeteroSP configuration was not propagated to workers')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'heterosp_config.json').write_text(json.dumps(options, indent=2))
    generator = VideoGenerator.from_config(config)
    records = []
    try:
        for index in range(-int(args.warmup), args.repeats):
            seed = args.warmup_seed if index < 0 else args.seed
            target = output / ('warmup.mp4' if index < 0 else f'run_{index:02d}.mp4')
            started = time.perf_counter()
            result = generator.generate(basic.build_request(args, target, seed))
            record = dict(index=index, seed=seed, e2e_s=time.perf_counter()-started,
                          denoise_s=basic._denoise_seconds(result), output=str(basic._actual_output_path(result, target)))
            records.append(record)
            print(json.dumps(record), flush=True)
            (output / 'runs.json').write_text(json.dumps(records, indent=2))
    finally:
        generator.shutdown()


if __name__ == '__main__':
    main()
