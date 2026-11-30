# B0: single-GPU Sparge CDF integration

## Scope and acceptance

Design source: the user's November 30 HeteroSP proposal and implementation plan.
The attached proposal was read; its Claude artifact URL was unavailable.
This feature establishes executable B0 infrastructure and numerical controls.
B0 research acceptance remains pending real H3-base multi-prompt calibration,
video/audio quality and measured attention share. B1 and B2 must pass before B3.

Use the pinned [official SpargeAttn source](https://github.com/thu-ml/SpargeAttn/tree/ae5b629ebb41e41f86b3ea2ab5a3283f13ac151a).
Its recommended top-k API is not the variable-work CDF selector needed by B.
The adapter calls `spas_sage2_attn_meansim_cuda`, with `tau -> cdfthreshd`,
`theta -> simthreshd1`, and `pv_threshold -> pvthreshd`. Do not silently replace
CDF with top-k. Preserve upstream `searchsorted(..., right=True)` and its
minimum-one selection rule, even though they differ from a literal
"include the crossing block" interpretation of the proposal.

## Implementation

All new package files live under `fastvideo/attention/heterosp/sparge/`:

- `__init__.py`: optional package boundary; importing it does not import Sparge.
- `layout.py`: a 3-D Hilbert index on the containing power-of-two cube, restricted
  to real video tokens. Each video region is reordered separately; integer
  Text/Audio segments retain their exact token order. Shapes are post-patch
  token grids, not image pixels or raw latent sizes.
- `selector.py`: pinned upstream fused CDF selector, exact self-similarity flags
  including centered K, lazy native CUDA call and explicitly separate FP32
  masked reference evaluator. Source hash validation guards the recorded pin.
- `adapter.py`: install on the main H3 DiT attention modules after dense model
  construction. H3 still performs projections, normalization and RoPE first.
  Permute Q/K/V together and undo the permutation before output projection.
  Leave the text refiner and state-dict keys intact. Reject VSA gates, training,
  unsupported options and SP greater than one. A model pre-hook checks the
  declared Text/Audio/video packed indices on each forward.
- `records.py`: lossless rectangular mask records with self-similarity flags,
  actual head dimension, checksums and exclusive writes, used by capture/replay.
- `capture.py`: scoped dense QKV export before the original attention adapter;
  explicit step/layer filters; a callable recorder for exact Sparge masks.
  Hooks are removed on scope exit. FP32 disk arrays preserve BF16 values.

Runnable scripts under `scripts/analysis/heterosp_sparge/`:

- `replay.py`: synthetic smoke inputs or exported real QKV; tau/theta/PV grid;
  dense error, block sparsity, warmup and repeated median latency, environment,
  source hashes and masks in exclusive run directories.
- `calibrate.py`: select per-layer parameters under the worst sampled prompt's
  relative L1 bound. Require at least three real prompts, native execution and
  complete matching sample coverage per candidate. Reject duplicate records,
  synthetic provenance and reference-only results. The output is a replay
  candidate, not a quality acceptance decision.
- `validate_h3.py`: a full tiny random-weight H3 forward, dense baseline and two
  Sparge evaluator modes; captures real tensors from this synthetic model.

`tests/local_tests/heterosp_sparge/test_components.py`, `test_cuda.py` and
`test_calibration.py` cover ordering, rectangular tails, mask storage, native
LUT parity, dense controls, installer boundaries and calibration rejection.
No shared planner, transport, VSA selector or model source was modified.

## Build on this machine

Hardware: one GB10, SM 12.1, aarch64, CUDA 13.0; Python 3.12 and Torch
2.12.0+cu130. The unmodified upstream wheel build failed with duplicate C++
header definitions caused by `-Xcompiler -include,cassert`. Replacing that
pair with NVCC's `--pre-include=cassert` built successfully. This changes build
flags only. The exact patch and both logs are in the experiment directory.
The wheel was installed into `/home/kun/.venv` with `--no-deps`.

Commands actually executed, from the repository or checkout as appropriate:

```bash
git clone --depth 1 https://github.com/thu-ml/SpargeAttn.git /tmp/heterosp-sparge-upstream
cd /tmp/heterosp-sparge-upstream
PATH=/home/kun/.venv/bin:$PATH MAX_JOBS=2 /home/kun/.venv/bin/python -m pip wheel --no-build-isolation --no-deps . --wheel-dir /tmp/heterosp-sparge-wheels
# Apply the archived setup.py patch; the selector/kernel source stays unchanged.
PATH=/home/kun/.venv/bin:$PATH MAX_JOBS=4 /home/kun/.venv/bin/python -m pip wheel --no-build-isolation --no-deps . --wheel-dir /tmp/heterosp-sparge-wheels
/home/kun/.venv/bin/python -m pip install --no-deps /tmp/heterosp-sparge-wheels/spas_sage_attn-0.1.0-cp312-cp312-linux_aarch64.whl
```

The checked-out commit is `ae5b629ebb41e41f86b3ea2ab5a3283f13ac151a`.
For reproduction, explicitly check out this commit before applying the patch.
SM 8.6 is present in the upstream implementation, but A40 compilation/runtime
has not been tested here. Do not infer A40 results from the GB10 run.

## Validation and results

See [the experiment index](../experiments/2026-11-30_single-gpu/README.md)
for retained configs, logs and measurements.

- Native adapter output is bit-exact to a direct upstream CDF call with the
  same reordered Q/K/V, including 128-, 257- and 512-token cases and head
  dimensions 64 and 128. Captured mask LUTs and valid counts are bit-exact to
  the LUTs observed at the actual native kernel boundary.
- The 211-token, two-layer, eight-head tiny H3 dense-selection control has
  native video relative L1 **0.00237949** and audio **0.00303650** against dense.
  This is integration evidence, not a trained-checkpoint quality claim.
- Twelve synthetic native grid configurations and six reference configurations
  completed (one warmup, three repeats). Native dense-selected configurations
  had relative L1 **0.00730112**. Sparse synthetic configurations exceeded 0.05;
  these failures are retained. This says nothing about H3's achievable sparsity.
- Reference timings include extra selector/flag computation and FP32 attention.
  They are not production Sparge timings or distributed speedups.

## Remaining B0 work

Run dense H3-base QKV calibration on 3-5 real prompts; collect a held-out set;
measure full-model PSNR/SSIM and inspect audio/video. Confirm the released
base checkpoint's official step count instead of borrowing FastH3's four-step
schedule. No checkpoint was downloaded or full-resolution video generated in
this run. The supplied 0.05/0.06 error limits are configurable starting points,
not validated H3 quality thresholds.

The public native API does not expose O/LSE suitable for the proposed B3
executor. Online PV filtering depends on execution order and running maxima;
partitioned evaluation needs its own correctness proof and tests. The current
reference evaluator does not emulate quantization or PV filtering. No new
partial-output or distributed kernel is claimed here.
