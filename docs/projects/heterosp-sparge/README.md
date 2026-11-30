# HeteroSP on SpargeAttention

Version B follows the supplied November 30 proposal. Work in this directory is
independent of the VSA experiment records. Keep code comments and records in
English. Every major feature needs its own report with scope, changed files,
commands, evidence, and limitations. Record research acceptance separately from
implementation correctness. Do not implement distributed Sparge execution until
real B1 masks establish the problem and B2 validates the coupling hypothesis.

## Implementation sequence

1. B0: optional upstream CDF selector and single-GPU H3 adapter; video-only
   Hilbert ordering; calibration and dense comparisons.
2. B1: rectangular bitmask capture, workload and remote-demand analysis; real
   prompt/step/layer coverage and stability are required for the research gate.
3. B2: offline placement comparisons and measured compute cost calibration.
4. B3-B8: distributed kernels, static priors, GPU incremental planning,
   overlap, baselines and evaluation, conditional on B1 and B2.

The existing VSA `offline.py`, `planner.py`, `planned.py`, transport and simulator
remain unchanged. Their square tile geometry and all-head demand assumptions
must be generalized on the shared base before reuse for rectangular per-head
Sparge planning. Do not silently reinterpret a 128 x 64 block mask as square.

Reports and runnable commands are linked here as features are completed.

## Current implementation

- [B0: single-GPU CDF integration and calibration](reports/sparge-single-gpu.md)
- [B1: rectangular masks and offline workload/demand analysis](reports/rectangular-mask-analysis.md)
- [Executed checks and artifacts](experiments/2026-11-30_single-gpu/README.md)

B0 infrastructure and B1 analysis primitives are implemented. Real checkpoint
acceptance is pending. B2 and distributed B3-B8 are not implemented in this
change. The optional Sparge package is confined to this branch's experiment
entry points; shared and VSA modules do not import it.

## Single-GPU commands

Run from the repository root, with the optional pinned Sparge wheel installed
as described in the B0 report. Use a new output directory on every invocation.

```bash
/home/kun/.venv/bin/python -m unittest discover -s tests/local_tests/heterosp_sparge -v
/home/kun/.venv/bin/python scripts/analysis/heterosp_sparge/replay.py \
  --execution native --tau .85 .9 .95 --theta 0 .6 --pv-threshold 20 50 \
  --output runs/2026-11-30_B_B0_smoke
/home/kun/.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=1 \
  scripts/analysis/heterosp_sparge/validate_h3.py \
  --output runs/2026-11-30_B_B0_h3_smoke
/home/kun/.venv/bin/python scripts/analysis/heterosp_sparge/analyze.py \
  --masks runs/2026-11-30_B_B0_smoke/masks/config_005.npz --ranks 4 8 \
  --output runs/2026-11-30_B_B1_smoke
```

`replay.py` defaults to synthetic input when `--qkv` is omitted. Native CUDA is
the default; `--execution reference --upstream-source /path/to/pinned/checkout`
is an explicit numerical evaluator when the CUDA extension is unavailable.
Reference execution cannot calibrate PV thresholds or validate the native
kernel. A missing package is an error, never a silent fallback.

## Real calibration and mask capture

Use the model object in the single-GPU worker after dense H3 construction,
with compilation disabled for these eager diagnostic hooks. Declare packed
segments in their actual order. For T2VA these are Text, Audio, Video; reference
video segments may occur between Text and Audio. Each video shape must be the
post-patch token grid. `install_h3_sparge` checks actual packed modality indices.

```python
from fastvideo.attention.heterosp.sparge.capture import capture_h3_qkv, MaskRecorder
from fastvideo.attention.heterosp.sparge.layout import PackedLayout
from fastvideo.attention.heterosp.sparge.adapter import install_h3_sparge
from fastvideo.attention.heterosp.sparge.selector import Parameters, UpstreamCDF

# Supply these values from the real request's token geometry.
layout = PackedLayout((text_tokens, audio_tokens, video_token_shape),
                      ("text", "audio", "video"))
with capture_h3_qkv(transformer, run_dir / "qkv", layout,
                    prompt_id=prompt_id, seed=seed, input_source="checkpoint",
                    steps=sampled_steps, layers=sampled_layers):
    run_dense_generation()

# Replay the exported files and aggregate calibration before installing Sparge.
# parameters_by_layer maps every main DiT layer index to a Parameters object.
recorder = MaskRecorder(run_dir / "masks", prompt_id, seed,
                        input_source="checkpoint", steps=sampled_steps,
                        layers=sampled_layers)
install_h3_sparge(transformer, UpstreamCDF(), layout, parameters_by_layer,
                 execution="native", recorder=recorder)
run_sparse_generation()
```

Run `replay.py --qkv <export.qkv.npz>` for each sampled layer/step/prompt, with
the same grid. QKV is stored as NumPy float arrays plus a JSON metadata string;
its contract is packed BSHD after QK normalization/RoPE, with `source_dtype`,
`segments`, `labels`, `prompt_id`, `seed`, `step`, `layer`, and `input_source`.
Then aggregate native replay CSVs:

```bash
/home/kun/.venv/bin/python scripts/analysis/heterosp_sparge/calibrate.py \
  --metrics runs/calibration_prompt_*/metrics.csv \
  --minimum-prompts 3 --relative-l1-limit .05 \
  --output runs/calibrated_parameters.json
```

This is per-layer replay calibration, followed by full-generation quality
checks. It does not assert that the base checkpoint uses FastH3's step count.
A40 layerwise offload and the actual H3-base generation runner still require
validation with available weights. Keep the first five B1 prompts for fitting
and the last five held out; record that split in the experiment config.

## Recording rules

Use exclusive `runs/<date>_B_<step>_<name>/` directories. Retain config,
environment and source hashes, prompts/seeds, `metrics.csv`, masks, notes and
any produced videos/Nsight traces. Leave absent measurements explicitly absent.
Warm up timing runs and use at least three repeats. CPU offline KV byte
estimates are labeled `estimated_*`; actual distributed bytes must later be
counted from sent buffers. Store large QKV, masks and videos outside Git, with
paths and checksums in the lightweight experiment record.
