# H3 Baseline Measurement and Per-Layer Profiling Implementation Record

## Goals and status

This report inventories working-tree changes made before the upcoming design
document. Their stage assignment under the new plan is not yet established.
The goal is to build H3 single-GPU and Ulysses references, collect per-layer
timings, and measure communication independently for subsequent Ring development.
Status: uncommitted implementation; full-model and multi-GPU baselines have not
met acceptance criteria.
This implementation does not add H3 sparse Ring integration, sparse KV transport,
or layout migration.

## Per-file changes

| File | Operation | Rationale | Implemented functionality |
| --- | --- | --- | --- |
| `fastvideo/models/dits/minimax_h3.py` | Modify | Forward-wide totals cannot expose layer and rank differences | Label DiT layers and emit per-rank H3_LAYER_MS records |
| `fastvideo/models/dits/minimax_h3_vsa_fp4.py` | Modify | The shared STAGES timer lacked layer attribution and matching NVTX ranges | Add layer context, per-layer CUDA-event aggregation, NVTX, and exception cleanup; leave the FP4 algorithm unchanged |
| `scripts/benchmarks/h3_baseline/baseline.py` | Add | Reference runs need controlled settings and traceable artifacts | Orchestrate single-GPU or four-GPU Ulysses runs with fixed prompts/seeds, warmup, and repetitions; separate E2E and profiling, parse and save metrics |
| `scripts/benchmarks/h3_baseline/communication.py` | Add | Communication primitives need independent measurements across buffer sizes | Benchmark NCCL neighbor P2P, all-gather, and all-to-all latency and logical payload bandwidth |
| `scripts/benchmarks/h3_baseline/preflight.py` | Add | Dependencies and a minimal CUDA path must be checked before full-model runs | Inspect environment and model metadata; validate small BF16 VSA and timer behavior without downloading weights |
| `scripts/benchmarks/h3_baseline/summarize.py` | Add | Repeated samples need consistent statistics and explicit estimation assumptions | Compute medians, communication interpolation, Ring cost estimates, and MFU with explicit FLOP and hardware-peak inputs |
| `scripts/benchmarks/h3_baseline/README.md` | Add | Commands and metric definitions need reusable documentation | Document execution, configuration, timing boundaries, and estimation limitations |
| `fastvideo/tests/inference/test_h3_benchmark_metrics.py` | Add | Prevent errors in warmup handling, rank grouping, payload counts, and MFU | Five CPU tests cover log parsing, payload semantics, interpolation, MFU, and grouped medians |

The script directory and test were renamed from stage-based to functionality-based names.

## Historical validation

The following results come from earlier executions in this conversation. They
were not rerun when creating this report; historical runs are not dated as new runs.

| Check | Recorded result | Scope and limitations |
| --- | --- | --- |
| `python fastvideo/tests/inference/test_h3_benchmark_metrics.py` | Five CPU tests passed after renaming | Validates accounting tools, not a full model or distributed Ring |
| Small BF16 Triton VSA check on GB10 | Passed | Tile 64, sparsity 0.9, edge padding, active gate, and output parity with instrumentation |
| Official basic_fasth3 single-GPU/four-GPU argument parsing and configuration construction | Passed | Configuration checks only; no four-GPU inference execution |
| Full-checkpoint single-GPU and four-GPU Ulysses baselines | Not run | Only one GB10 was available; target weights were not cached and disk headroom was limited |
| Multi-GPU NCCL microbenchmark | Not run | Multi-GPU resources were unavailable |

The historical host environment report is
`/home/kun/ring-atten/h3_stage0_preflight.json`.
This artifact path is retained for provenance rather than renamed retroactively.
Recheck artifact availability and the current environment before the next run.
Original test terminal output has not been separately archived; this summary is
not a complete reproducible experiment bundle.

## Conclusions and outstanding work

No full baseline dataset is available. Do not report end-to-end speedup, measured
MFU, or achieved Ring overlap from these checks. Dividing attention time by rank
count is a cost-model assumption. Collective bytes describe logical remote
payload rather than hardware link-counter measurements.

Once the new design arrives, assign this work to the appropriate stage, define
acceptance criteria, review compatibility with the new requirements, and then
prepare the stage commit.

## Stage 0 implementation update

The new plan assigns this functionality to stage 0. Added eight-GPU Ulysses
configuration and per-layer all-to-all timing in `fastvideo/attention/layer.py`.
The parser and summary retain `ulysses_a2a_ms`; this is a subspan of attention,
not an additional component to add to layer latency. Hardware acceptance remains
pending. The stage commit packages tooling, not calibrated production results.
