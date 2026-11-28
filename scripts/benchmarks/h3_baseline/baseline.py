#!/usr/bin/env python3
"""H3 inference baseline orchestration; standard library only until execution."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
MODEL = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree"
PROMPTS = [
    {"prompt_id": "quiet_room", "seed": 1000,
     "prompt": "A locked-off cinematic shot of a sunlit room. Curtains sway gently beside an open window. Birds chirp outside."},
    {"prompt_id": "running_dogs", "seed": 1001,
     "prompt": "Two dogs race across a grassy field as the camera tracks beside them. Their paws rustle through the grass and they bark excitedly."},
    {"prompt_id": "speaker", "seed": 1002,
     "prompt": "A woman faces the camera in a quiet studio and says clearly, 'Welcome to our show. Today we explore the world of sound.'"},
]


def capture(command):
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return f"$ {' '.join(command)}\nexit={result.returncode}\n{result.stdout}\n"


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_layers(log, prompt_id, world_size, repeats):
    records = []
    counts = {rank: 0 for rank in range(world_size)}
    for line in log.splitlines():
        if "H3_LAYER_MS " not in line:
            continue
        data = json.JSONDecoder().raw_decode(line.split("H3_LAYER_MS ", 1)[1])[0]
        rank = data["rank"]
        index = counts[rank]
        if data["layer"] != index % 50:
            raise ValueError(f"Incomplete/out-of-order layer records on rank {rank}")
        counts[rank] += 1
        request = index // 200  # 50 layers x 4 forwards, request 0 is warmup
        if request == 0:
            continue
        records.append(dict(prompt_id=prompt_id, repeat=request - 1, step=index // 50 % 4,
                            timestep=data["step"], layer=data["layer"], rank=rank, P=world_size,
                            variant="single" if world_size == 1 else "ulysses", partition="contiguous",
                            attn_ms=data["attention"], ulysses_a2a_ms=data.get("ulysses_a2a", 0.0), qkv_proj_ms=data["qkv_proj"],
                            out_proj_ms=data["out_proj"],
                            proj_ms=data["qkv_proj"] + data["out_proj"],
                            ffn_ms=data["feed_forward"], layer_ms=data["block_total"]))
    if any(count != (repeats + 1) * 200 for count in counts.values()):
        raise ValueError(f"Expected {(repeats + 1) * 200} layer records per rank, got {counts}")
    return records


def command(args, prompt, output):
    return [sys.executable, str(ROOT / "examples/inference/basic/basic_fasth3.py"),
            "--model-path", args.model_path, "--prompt", prompt["prompt"], "--seed", str(prompt["seed"]),
            "--warmup-seed", str(prompt["seed"]), "--output", str(output),
            "--num-gpus", str(args.num_gpus), "--execution-backend", "mp",
            "--height", "768", "--width", "1344", "--num-frames", "124", "--steps", "5",
            "--vsa-sparsity", "0.9", "--vsa-tile-size", "64", "--vsa-kernel", "triton",
            "--profile", "strict", "--no-replicated-dit", "--no-fa4", "--no-torch-compile",
            "--no-inference-torch-compile", "--no-compile-vae", "--no-parallel-vae",
            "--warmup", "--repeats", str(args.repeats)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", default=MODEL)
    parser.add_argument("--num-gpus", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three measured repeats are required")
    prompts = json.loads(args.prompts.read_text()) if args.prompts else PROMPTS
    if len(prompts) != 3 or len({p["prompt_id"] for p in prompts}) != 3:
        parser.error("Provide exactly three prompts with unique prompt_id values")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", p["prompt_id"]) for p in prompts):
        parser.error("prompt_id may contain only letters, digits, underscores and hyphens")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    for name in ("outputs", "nsys", "masks", "logs"):
        (run / name).mkdir()
    environment = {k: v for k, v in os.environ.items() if k.startswith(("FASTVIDEO_", "NCCL_", "CUDA_"))}
    # Start from a controlled experiment environment, not inherited fast paths.
    env = {k: v for k, v in os.environ.items() if not k.startswith("FASTVIDEO_")}
    env.update(FASTVIDEO_VSA_TRITON="1", PYTHONUNBUFFERED="1", PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""))
    commands = [{"prompt_id": p["prompt_id"], "profile": profile,
                 "argv": command(args, p, run / "outputs" / p["prompt_id"] / profile)}
                for p in prompts for profile in ("e2e", "layers")]
    config = {"model": args.model_path, "P": args.num_gpus, "ring_size": 1,
              "height": 768, "width": 1344, "frames": 124, "sigma_points": 5,
              "sparsity": 0.9, "tile": 64, "dtype": "bfloat16", "repeats": args.repeats,
              "warmup": 1, "inherited_environment": environment, "commands": commands,
              "environment_overrides": {"FASTVIDEO_VSA_TRITON": "1"},
              "layer_profile_environment": {"FASTVIDEO_H3_SP_PROFILE": "1"}}
    (run / "config.yaml").write_text(json.dumps(config, indent=2) + "\n")  # JSON is valid YAML
    source_files = list(Path(__file__).parent.glob("*.py")) + [
        ROOT / "fastvideo/models/dits/minimax_h3.py",
        ROOT / "fastvideo/models/dits/minimax_h3_vsa_fp4.py",
        ROOT / "examples/inference/basic/basic_fasth3.py",
    ]
    (run / "source_hashes.json").write_text(json.dumps(
        {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}, indent=2))
    (run / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
    (run / "env.txt").write_text(capture(["git", "rev-parse", "HEAD"]) + capture(["git", "diff", "--stat"]) +
                                  capture(["nvidia-smi"]) + capture(["nvidia-smi", "topo", "-m"]) +
                                  capture([sys.executable, "-m", "pip", "freeze"]))
    (run / "notes.md").write_text("H3 baseline: eager strict BF16/Triton; E2E and instrumented layers run separately.\n"
                                   "E2E includes generation/export, excludes model construction and one warmup.\n"
                                   "Single-GPU attention is measured in the real model, including VSA selection/gate.\n"
                                   "Multi-GPU attention spans also include Ulysses communication.\n")
    if args.dry_run:
        print(f"Prepared commands only: {run}")
        return
    import torch
    if torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f"Need {args.num_gpus} GPUs; found {torch.cuda.device_count()}")
    with (run / "env.txt").open("a") as stream:
        stream.write(f"torch={torch.__version__} CUDA={torch.version.cuda} NCCL={torch.cuda.nccl.version()}\n")
    rows = []
    for entry in commands:
        env["FASTVIDEO_H3_SP_PROFILE"] = "1" if entry["profile"] == "layers" else "0"
        log_path = run / "logs" / f"{entry['prompt_id']}_{entry['profile']}.log"
        print(f"Running {entry['prompt_id']} / {entry['profile']}; log: {log_path}", flush=True)
        with log_path.open("w") as stream:
            subprocess.run(entry["argv"], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        log = log_path.read_text()
        if entry["profile"] == "layers":
            rows.extend(parse_layers(log, entry["prompt_id"], args.num_gpus, args.repeats))
        else:
            times = [float(t) for t in re.findall(r"E2E wall time: ([\d.]+)s", log)]
            if len(times) != args.repeats:
                raise ValueError(f"Expected {args.repeats} E2E samples, got {times}")
            rows.extend(dict(prompt_id=entry["prompt_id"], repeat=i, P=args.num_gpus,
                             variant="single" if args.num_gpus == 1 else "ulysses", e2e_s=t)
                        for i, t in enumerate(times))
            print(f"Median E2E: {statistics.median(times):.3f}s", flush=True)
        write_csv(run / "metrics.csv", rows)


if __name__ == "__main__":
    main()
