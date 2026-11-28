# H3 inference baselines and communication benchmarks

Run from the FastVideo repository root with a CUDA-enabled Python environment
containing FastVideo dependencies and `fastvideo-kernel`. This GB10 host can reuse
`/home/kun/.venv/bin/python`. The runner puts this checkout first on worker
`PYTHONPATH`; preflight records package paths and verifies the Triton CUDA path.
For a fresh environment, follow the repository installation guide.

```bash
/home/kun/.venv/bin/python scripts/benchmarks/h3_baseline/preflight.py \
  --check-model --output ../h3_baseline_preflight.json

/home/kun/.venv/bin/python scripts/benchmarks/h3_baseline/baseline.py \
  --num-gpus 1 --run-dir ../runs/20261104_baseline_single

# On a four-GPU host, using its CUDA-enabled Python:
python scripts/benchmarks/h3_baseline/baseline.py \
  --num-gpus 4 --run-dir ../runs/20261104_baseline_ulysses4

python -m torch.distributed.run --standalone --nproc-per-node 4 \
  scripts/benchmarks/h3_baseline/communication.py \
  --run-dir ../runs/20261104_baseline_nccl4
```

Run directories must be new. `baseline.py --dry-run` writes exact commands and
configuration without loading weights. `--model-path` accepts a local checkpoint;
the default is `FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`, not the
official example's current default. Ensure weights, outputs and model activations
fit available disk and GPU memory. Preflight downloads no checkpoint weights.

The runner reuses `basic_fasth3.py`, pinning 768x1344, 124 frames, five sigma points
(four forwards), sparsity 0.9, tile 64, strict eager BF16/Triton, FA4 off, and
non-replicated DiT. Ulysses uses default SP topology with Ring disabled. Compile
and parallel VAE are off. Lazy loading and offload retain the example's defaults;
lazy loading inside generation is included in E2E. Inherited `FASTVIDEO_*` values
are recorded then cleared; a force-Triton flag prevents architecture-dependent
kernel selection. This conservative baseline does not use B200-specific fusions.

Three fixed prompt/seed pairs are included. Override with `--prompts prompts.json`,
a list of exactly three objects containing `prompt_id`, `prompt`, `seed`. Each has
one excluded warmup and at least three measured repeats using the same seed.
Videos retain the example's audio export and are saved under
`outputs/<prompt_id>/<e2e|layers>/`, including warmup videos.

## Measurement boundaries

E2E and instrumented profiling run separately with identical model settings.
E2E measures `generator.generate`, including export but excluding initial model
construction. Layer profiling enables `FASTVIDEO_H3_SP_PROFILE`: CUDA events and
NVTX spans cover QKV projection, attention, output projection, FFN and total block.
Events synchronize at the existing once-per-forward `STAGES.flush` boundary.
Existing `H3_STAGE_MS` totals remain; `H3_LAYER_MS` records unrounded timings on
all SP ranks. The parser rejects missing layers/forwards/ranks, requiring 50 layers
and four forwards per generation. Warmup samples never enter `metrics.csv`.

Single-GPU `attn_ms` measures VSA in the real model, including selection, fine/coarse
attention and gating. Multi-GPU `attn_ms` also includes Ulysses communication.
`proj_ms` is QKV plus output projection. Gate projection and normalization are in
`layer_ms` but not `proj_ms`. Use separate uninstrumented E2E for generation latency.
`nsys/` is reserved for optional Nsight captures, not automatically populated.

NCCL tests random BF16 buffers from 1 to 512 decimal MB, explicitly including
270 MB. Each primitive/size warms up for one batch, then measures three batches
of 20 calls. Each sample takes the maximum rank latency. CUDA-event and wall
latencies are both retained; the preceding barrier is excluded. Per-rank bytes:

- Neighbor P2P sends/receives the whole `message_bytes` buffer.
- All-gather uses each rank's input contribution: `(P-1)*message_bytes` remote bytes.
- All-to-all splits its input among P destinations: `(P-1)/P*message_bytes` remote bytes.

These derive from allocated tensor sizes. Collective bytes describe logical remote
payload, not physical wire traffic (NCCL may forward additional bytes).
`comm_bw_gbps` is decimal **GB/s**, following the plan's field name, not Gbit/s.
All-gather allocates P times the input size for output. This is a single-node test.

## Summaries and cost model

```bash
python scripts/benchmarks/h3_baseline/summarize.py \
  --baseline ../runs/20261104_baseline_single

python scripts/benchmarks/h3_baseline/summarize.py \
  --baseline ../runs/20261104_baseline_single \
  --communication ../runs/20261104_baseline_nccl4 \
  --ring-size 4 --kv-message-bytes 270000000
```

The last byte count is an example: supply the planned KV buffer size including
padding. `summary.csv` groups medians by prompt, step, layer and rank; raw repeats
remain in `metrics.csv`. `ring_estimate.csv` compares single-GPU attention divided
by P with interpolated measured P2P latency at matching P. No extrapolation is
allowed. This is an estimate, not Ring profiling or proof of achieved overlap:
pooling, selection and gating may not scale as 1/P. Validate at stage 4.

MFU is null unless all three flags are provided: `--dit-flops-per-forward`,
`--peak-tflops-per-gpu`, `--flops-source`. Supply global executed sparse FLOPs
and BF16 peak without structured sparsity; document the accounting and peak source.
The denominator uses P times the slowest rank's summed DiT block spans, excluding
input/output heads, text encoding, VAE and export. Match FLOP scope to those blocks.
Dense-equivalent FLOPs produce a different metric and must be labelled accordingly.
Missing FLOPs or hardware peaks are never invented.

Baseline artifacts: `config.yaml` (JSON-compatible YAML), `env.txt`,
`source_hashes.json`, `prompts.json`, raw logs, outputs, metrics and notes.
Preserve the checkout alongside source hashes for uncommitted experiments.

```bash
python fastvideo/tests/inference/test_h3_benchmark_metrics.py
python scripts/benchmarks/h3_baseline/preflight.py --output /tmp/h3-preflight.json
```

CPU tests cover warmup/rank/repeat accounting, incomplete-log rejection, collective
payload semantics, medians and interpolation bounds. Preflight exercises a tiny
CUDA VSA forward with edge padding and an active gate, checks timer output parity
and cleanup. Neither substitutes for full-model quality/performance validation.
