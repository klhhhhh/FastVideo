# Running the experimental HeteroSP implementation

Use the repository Python environment with CUDA, fastvideo-kernel and FA2.
H3 currently requires eager, inference-only, noncausal pure Ring: `ring_size`
must equal `sp_size`. The text refiner uses the dense FA2 Ring path. USP hybrids,
training and regional compilation are not supported by this H3 executor.
Existing single-GPU and Ulysses paths keep their original dispatch.

## Capture and offline fitting

See the `--help` output of `scripts/analysis/heterosp/capture_masks.py` and
`analyze_masks.py` for capture and offline demand analysis. Capture native strict
VSA masks on actual generation trajectories, using explicit training and held-out
prompt IDs. QKV dumps preserve BF16 values in FP32 NumPy storage and therefore
use twice the BF16 storage. They contain padded tile-order QKV without gates.
Do not commit the dumps or model weights.

After collecting complete prompt/step/layer sets and calibrating a cost file:

```bash
python scripts/analysis/heterosp/fit_placement.py \
  --source /data/h3-captures --train-prompts p0 p1 p2 p3 p4 \
  --ranks 4 --epsilon 0.1 --cost-model /data/h3-cost.json \
  --output /data/h3-placement
```

The cost JSON accepts `token_ms` (per hidden token for projections/FFN),
`pair_ms` (per head/query-token/key-token attention pair), `bandwidth_gbs`
(decimal GB/s), `overlap_ms`, `planning_ms`, `correction_ms`, `head_dim` and
`element_bytes`. Coefficients must be finite and nonnegative, bandwidth positive.
Use measured coefficients; defaults or illustrative values are not calibration.
The bandwidth model currently omits topology-specific contention and message-size
latency curves. Threshold fitting is explicitly a byte-cost proxy.

Fitting chooses one layout for all layers, fits stable weighted-cover Q moves
with global overload rollback, then fits rank-union demand per step/layer. It
rejects incomplete prompt sets and infeasible token-balance bounds. `fit.json`
records training/held-out separation, candidate scores and input checksums.

## Full-generation entry point

Create an options JSON, for example `{"variant": "balanced"}`, then run:

```bash
python scripts/benchmarks/h3_baseline/run_heterosp.py \
  --heterosp-config /data/h3-options.json --num-gpus 4 \
  --model-path /data/FastH3 --profile strict --vsa-kernel triton \
  --no-fa4 --no-torch-compile --no-inference-torch-compile \
  --height 768 --width 1344 --num-frames 124 \
  --prompt 'A cinematic coastal landscape at sunrise.' \
  --output /data/h3-runs/balanced
```

The wrapper uses the official example's model, sampling, warmup and video-saving
helpers. Repeat with three prompts; keep prompt, seed and all sampling parameters
identical across baselines. Use a separate output directory for each run. A
full-checkpoint run has not been performed on the current development host.

| `variant` | Execution |
| --- | --- |
| `naive` | Contiguous hidden shards, canonical tile pooling, complete KV Ring |
| `balanced` | Fixed balanced video ownership, prefix split-KV, full video KV Ring |
| `lockstep` | Exact selected whole tiles, one source per Ring-distance round |
| `direct` | Exact selected whole tiles, bounded two-peer P2P waves |
| `alltoallv` | Selected KV via variable-split all-to-all; full peer buffering |
| `overlap` | QK before V/gate, early K, pipelined communication stream |
| `planned` | Offline placement/prior plus exact-mask repair, Q moves and KV relays |

For planned execution, construct the options from measured inputs:

```python
import json
from pathlib import Path

options = {
    "variant": "planned",
    "artifact": "/data/h3-placement/placement.npz",
    "planner_mode": "incremental",
    "cost_model": json.loads(Path("/data/h3-cost.json").read_text()),
    "max_corrections": 4,
    "candidate_budget": 64,
    "delta": 0.05,
}
Path("/data/h3-options.json").write_text(json.dumps(options, indent=2))
```

Use `planner_mode` values `modality_static`, `prior_static`, `global` or
`incremental`. `modality=false` disables prefix split work, `use_prior=false`
disables learned work/prior pushes, `pretransfer=false` disables speculative
pushes, and `ignore_communication=true` removes communication from the correction
objective. A loaded artifact always fixes hidden ownership across the forward;
without an artifact, disabling modality selects contiguous hidden shards.
All variants still execute the exact current mask. No option authorizes dropping
unpredicted dependencies. Unknown options and mismatched artifacts fail early.

Options are serialized as `pipeline_config.dit_config.heterosp`; the runtime
wrapper verifies public API propagation before launching workers. Artifact paths
must be readable with identical contents by every worker.

## Replay, profiling and evidence

```bash
python scripts/analysis/heterosp/replay_attention.py \
  --mask /data/h3-captures/prompt_p5/masks/step_000_layer_000.npz \
  --geometry /data/h3-captures/prompt_p5/geometry.json \
  --placement /data/h3-placement/placement.npz \
  --cost-model /data/h3-cost.json --transport simulate \
  --output /data/h3-replay/simulation
```

For real peer execution, launch the same script with
`torchrun --standalone --nproc-per-node=4` and `--transport nccl`. The rank count
must match the artifact. The replay consumes real captured QKV and exact masks;
it measures fine attention and planned transfers, excluding projections,
selection and coarse/gate. It loads a full reference on each GPU for correctness,
so its memory footprint is diagnostic, not representative of inference.
Simulation emits numerical errors and byte counts, never distributed timings.

Run all component tests and archive source hashes:

```bash
python scripts/analysis/heterosp/validate_attention.py --output /data/h3-checks
```

`H3SparseRingAttention.last_stats` exposes payloads, communication phases,
planning metrics and pending receive allocations after each layer. Launch a
separate profiling run with the existing `FASTVIDEO_H3_SP_PROFILE=1` setting to
emit `H3_RING_STATS` JSON records for every rank, step and layer; retain stdout
and stderr in the run directory. Measure end-to-end performance without profiling.
Pending
receive allocation is not total CUDA peak memory. Use existing H3 NVTX stage
ranges and Nsight on real peer execution to measure exposed communication.
For overlap/planned runs the `attention` span contains deferred `v_gate_proj`;
these nested spans are not disjoint timings.

All current acceptance gaps are listed in the
[joint placement report](reports/joint-placement.md). Implementation tests do
not establish full-checkpoint video quality or distributed speedups.
