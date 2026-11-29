# Joint placement execution (stage 8)

Implementation status: experimental executable prototype. Research acceptance
is incomplete; no calibrated production model or multi-GPU speedup is claimed.

## Implemented behavior

A train-only offline fitter chooses a fixed token layout from contiguous,
spatial, 3D and greedy co-access candidates under an explicit true-token load
bound. It fits all-head rank-by-KV priors for each captured step/layer, preserving
held-out prompts. The artifact records geometry, rank count and threshold.
Stable weighted-cover Q moves seed the static work template. Each proposed move
is accepted only if it reduces the training set mean global critical-path
estimate; overloaded candidates are rolled back. Unseen edges retain the
modality-aware default assignment. Threshold fitting minimizes expected
overfetch plus residual tokens,
weighted by tile size; it is a byte proxy, not measured exposed communication.

Runtime execution separates hidden-state ownership from attention work.
Exact selected edges each have one worker. Prefix work defaults to split-KV.
Move Q sends queries and returns FP32 output/LSE; KV replication uses an owner
first hop and a consumer relay. All partial outputs use stable LSE merging.
Incorrect prior pushes add traffic but cannot remove exact dependencies.

Prior K transfers begin after pooled-QK exchange and before selection; V follows its
projection. Deferred projection uses the stage 7 callback. The planner executes
bounded deterministic CPU candidate searches, and records actual plan_ms.
Candidate corrections are accepted only after checking the global modeled
critical path including Q, output/LSE and relay bytes. The cost evaluator also
charges canonical tile assembly, FP32 pooled summaries and output restoration.
Predicted per-rank payloads match complete planned VSA simulation counters.

The planned executor uses the shared CUDA-stream transport. Query movement can
proceed with first-hop KV pending; local KV computation can overlap the relay.
It materializes the selected working set and is not a bounded-memory streaming
replacement for the stage 6/7 executor. Runtime CPU planning synchronizes the
mask to host and is not a GPU-stream planner.

## File changes and rationale

| File | Purpose |
| --- | --- |
| `fastvideo/attention/heterosp/offline.py` | Train-only candidate selection, true-token bounds, rank-union priors and threshold fitting |
| `heterosp/runtime.py` | Strict options, immutable placement validation, per-step/layer priors, deterministic planning and metrics |
| `heterosp/planned.py` | Execute query movement, two-hop KV routes, partial returns and exact-edge validation |
| `heterosp/planner.py` | Charge real hidden-token counts and fixed layout traffic; reserve candidate budget for KV relay search; reject nonfinite costs |
| `heterosp/sparse.py` | Start prior K early, defer V/gate, supplement exact dependencies and execute the selected plan |
| `heterosp/transport.py` | Bootstrap NCCL collectively before sparse P2P; report pending receive allocation separately from total working memory |
| `heterosp/executor.py` | Stage 3 follow-up: explicitly disable FA2 softcap with 0.0 for the installed private API |
| `heterosp/capture.py` | Bind QKV dumps to mask and geometry checksums for replay provenance |
| `attention/ring_attention.py` | Carry runtime options, deferred projections and diagnostics through the H3 adapter |
| `models/dits/minimax_h3.py` | Load options/artifact once, select the fixed layout and enable planned deferred projection; emit per-layer H3_RING_STATS in profiling runs; reject unsupported dense backend substitution |
| `scripts/analysis/heterosp/fit_placement.py` | Fit artifacts from complete train/held-out capture sets with source hashes |
| `scripts/analysis/heterosp/replay_attention.py` | Replay real captured QKV/masks with simulated or torchrun NCCL ranks; validate source geometry and dtype |
| `scripts/analysis/heterosp/plan_mask.py` | Preserve relay routes and correction metadata in serialized planner comparisons |
| `scripts/analysis/heterosp/validate_attention.py` | Archive test results, actual kernel errors, payload counts and source hashes |
| `scripts/benchmarks/h3_baseline/run_heterosp.py` | Use the official generation contract with serialized options, pure Ring and eager strict execution |
| `tests/local_tests/heterosp/test_placement_execution.py` | Forced Move Q/relay parity, exact byte-model agreement, invalid plan rejection and incorrect prior repair |
| `test_offline_workflow.py` | Capture/fitting/held-out replay CLI integration, configuration propagation and infeasible-layout rejection |
| `test_projection_schedule.py` | Exercise real H3 projection control flow, native QK norm/partial RoPE and deferred V/gate order |
| `test_sparse_execution.py` | Native VSA comparison across variants, deferred parity, complete route-byte accounting and empty ranks |
| `test_transport.py` | Real FA2 CUDA comparison plus single-rank NCCL stream/bootstrap smoke test |
| Project README, runtime guide, experiment index and records | Explain reproduction, per-stage status, evidence and unresolved acceptance gates |

## Validation and experiment analysis

See [component replay](../experiments/joint-placement-checks/README.md).
The final component run passes 22 tests. Existing Ring/H3 regressions pass 108
with two skips. The public API-to-worker configuration smoke check also passes.

A later [two-A40 experiment](../experiments/2026-11-28_two-gpu-a40/README.md)
verified real NCCL attention and random-weight DiT parity, prior repair, and
query movement.
The [trained FastH3 replay](../experiments/2026-11-28_native-fine-a40/README.md)
measured the subsequent native fine-attention and balanced-layout optimization.

An additional real FA2 smoke test initially failed because the existing private
wrapper defaulted softcap to None. The new dense executor now passes 0.0 and
real four-shard FA2-to-SDPA regression coverage is retained.

On the random BF16 native-kernel fixture, maximum output errors range from
0.00390625 to 0.0078125. The four-rank selective payload is 3,055,072 bytes versus
4,431,328 bytes for balanced full Ring. This is a 2-head component fixture,
not the production 56-head union demand or distributed performance evidence.

## Remaining acceptance and implementation limits

- Full-checkpoint single/Ulysses/Ring output videos, per-layer parity, PSNR/SSIM,
  real 4/8-GPU NCCL, Nsight overlap, MFU and 124/243-frame speed measurements
  require unavailable weights/hardware. Single-rank NCCL is only a driver smoke
  test; it validates no peer matching or multi-GPU progress.
- Cost coefficients remain user-supplied. No evidence establishes 15% critical
  path accuracy, incremental planning within 5% of global, or a speedup over
  Ulysses. Fitting stores estimates, never substitutes them for measurements.
- No independently optimized GPU planner, previous-layer plan pipeline,
  per-head packing, head-group tail pipeline or DMA-copy engine is implemented.
  The latter features are conditional/optional in the plan.
- Local hidden rows retain packed-ID order inside each fixed tile assignment;
  attention assembles canonical padded tiles. A persistent tile-order physical
  layout across linear layers remains a performance optimization.
- Existing alternative-selector and heterogeneity analysis acceptance remains
  open as described in the earlier reports. These are not implied by stage 8.
- The overlap/planned `attention` profiling span includes deferred V/gate;
  `v_gate_proj` isolates that projection. Nested spans must not be summed as
  disjoint wall time. Pending receive bytes exclude already-consumed working
  tensors and are not CUDA peak allocated memory.
