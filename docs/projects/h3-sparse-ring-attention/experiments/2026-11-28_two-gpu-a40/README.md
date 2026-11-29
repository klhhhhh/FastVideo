# H3 sparse sequence parallelism on two NVIDIA A40 GPUs

On November 28, 2026, all seven H3 Sparse Ring variants passed BF16 attention
parity against single-GPU native VSA on two physical NCCL ranks. Two-rank
Ulysses matched that reference exactly on the same two input fixtures. In a
small random-weight H3 DiT, Ulysses and all seven Ring variants also passed
video and audio output parity on both ranks. The main communication result was
sensitive to the number of heads. `direct` reduced total payload by **17.6%**
versus `balanced` at two heads. At 56 heads both ranks requested every remote
video tile, so selective whole-tile transport saved **0%** versus `balanced`.

## Implementation and test scope

The checkout was `upstream/feat/h3-sparse-ring-attention` at
`afaa0047da73502c06f5d6ae2857ca98f0e39e42` with a clean source tree. The H3
adapter canonically assembles tiles, exchanges pooled summaries, computes the
native VSA block mask on each rank, and restores the caller's packed token
order. `balanced` adds fixed video ownership and prefix split-KV. `lockstep`,
`direct`, and `alltoallv` transfer selected whole tiles. `overlap` defers V/gate
and splits early K from V on a CUDA communication stream. `planned` assigns
exact mask edges to workers and returns moved queries' partial output and
log-sum-exp to the hidden-state owner. The physical path uses the shared phased
NCCL driver. [Runtime guide](../../runtime.md) · [Stage 8 implementation](../../reports/joint-placement.md)

The node exposed two SM 8.6 A40s with 46,068 MiB each and `SYS` topology across
NUMA domains. CUDA reported peer access in both directions. The runtime was
Python 3.12.16, PyTorch 2.12.0+cu126, CUDA 12.6, NCCL 2.29.3, Triton 3.7.0,
FlashAttention-2 2.8.3, and fastvideo-kernel 0.3.5. Ulysses used its NCCL path.
[Environment and source hashes](environment.json)

## Dual-GPU attention results

The main fixtures use seeded random BF16 Q/K/V and a nonzero gate, batch 1,
head width 128, `sparsity=0.9`, and 64-token tiles. Both use 7 and 13 prefix
tokens followed by a `9 x 12 x 12` video token grid, for 1,316 packed tokens and
27 video tiles. Naive and Ulysses own 658 tokens per rank. Balanced ownership
assigns 650 and 666. `planned` uses illustrative planner coefficients
`pair_ms=1e-8` and `bandwidth_gbs=50`. The default planned run has no learned
prior.

All 23 cases passed `atol=0.032, rtol=0.02`, including the two Ulysses controls,
14 main Ring cases, two deliberately wrong priors, and five tiny cases. Every
Ring rank's mask SHA-256 matched the single-GPU mask. Summed sends matched
summed receives, and the planned route model matched executed send and receive
bytes per rank. The four-token fixture exercised zero remote video demand in
`direct`, `alltoallv`, and `overlap`. [Per-rank samples and phase counters](attention.json)

| Variant | 2 heads sent (bytes) | 2 heads wall (ms) | 56 heads sent (bytes) | 56 heads wall (ms) |
| --- | ---: | ---: | ---: | ---: |
| Ulysses | — | 1.312 | — | 3.836 |
| `naive` | 2,096,128 | 5.201 | 58,691,584 | 9.756 |
| `balanced` | 1,485,984 | 8.184 | 41,607,552 | 10.507 |
| `lockstep` | 1,223,840 | 7.628 | 41,607,552 | 10.847 |
| `direct` | 1,223,840 | 7.492 | 41,607,552 | 10.647 |
| `alltoallv` | 1,223,840 | 7.561 | 41,607,552 | 11.061 |
| `overlap` | 1,223,840 | 9.278 | 41,607,552 | 11.305 |
| `planned` | 1,257,120 | 22.090 | 41,607,552 | 27.924 |

Ring payloads sum logical sends across both ranks, including assembly, summaries,
prefix/partial-output traffic and output restoration where applicable. The
Ulysses adapter has no equivalent byte counter in this run. Timings are medians
of ten per-repetition maxima across the two ranks after three warmups. Each
sample brackets the eager attention adapter with GPU synchronization, with the
rank barrier before the timer. The measured span includes host orchestration,
mask hashing and planning where applicable. The deferred callback returns
precomputed tensors. `overlap` and `planned` took longer than `direct` on both
fixtures. The measurements cover one remote peer and omit projection and model
forward latency, so they cannot quantify overlap with projection or pipelining
across multiple peers. Ring maximum absolute errors were `0.00390625` at two
heads and `0.0078125` at 56 heads. Relative L2 error ranged from `0.001820` to
`0.002034` across the main Ring cases. [Raw timings and error sums](attention.json)

### Demand, prior repair, and query movement

| Heads | Destination rank | Demanded / remote video tiles | Full remote KV (bytes) | Whole-tile selective KV (bytes) | Per-head KV estimate (bytes) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 16 / 17 | 671,744 | 606,208 | 458,752 |
| 2 | 1 | 7 / 10 | 655,360 | 458,752 | 294,912 |
| 56 | 0 | 17 / 17 | 18,808,832 | 18,808,832 | 10,723,328 |
| 56 | 1 | 10 / 10 | 18,350,080 | 18,350,080 | 11,862,016 |

The table uses native mask edges from local video queries to remote video KV
and weights partial tiles by their valid tokens. At 56 heads `balanced` saved
29.1% of total payload versus `naive`. The 56-head per-head KV estimate is
22,585,344 bytes across both ranks, 39.2% below whole-tile video KV. That estimate
covers video KV payload only and assumes ideal per-head packing. A trained
checkpoint could produce a different head union. [Mask demand and transport totals](attention.json)

At two heads the all-miss prior repaired 1,085,440 bytes of exact KV demand and
sent 1,223,840 bytes in total. The all-push prior had full recall and zero
residual demand, adding 262,144 bytes of overfetch for 1,485,984 total bytes.
Both passed the same output and mask checks. The two-head incremental run
applied one `move_q` correction and actually sent 43,008 bytes of queries and
86,688 bytes of FP32 partial output/LSE. Its total payload was 2.7% above
`direct`. The two-rank topology yielded zero relay bytes. [Prior and route counters](attention.json)

## Packed H3 DiT and control tests

The DiT integration fixture uses a real `MiniMaxH3Transformer3DModel` with two
transformer blocks, one text refiner, eight 64-wide heads and deterministic
random weights. It exercises the packed forward, including 7 text tokens,
12 stereo audio tokens and 1,296 video tokens, partial RoPE, projections, and
final restoration/gather. The 1,315-row input also exercises odd-length
padding. Across the seven Ring variants, the maximum absolute output errors
were `0.03125` for video velocity and `0.0078125` for audio velocity. The worst
relative L2 errors were `0.002281` and `0.002796`, respectively. Both Ulysses
outputs matched the single-GPU reference exactly. [DiT results](tiny-dit.json)

- The H3 BF16 Triton smoke test passed. The repository's HeteroSP component
  suite passed 22 tests, including its one-rank NCCL smoke and single-device
  phased simulation.
- The existing `test_ring_attention.py` suite, with its default compute dtype,
  reported **6 passed, 1 failed, 1 skipped**. The two-rank dense worker started
  in FP32, selected SDPA, and hit Ring's FA2-only backend guard. With the worker's
  default set to BF16 before constructing the layer, the same two-rank worker
  passed its 256-, 255-, and 1-token numerical cases. The hybrid test requires
  four devices. [BF16 launcher](dense_ring_bf16.py)
- The independent NCCL benchmark completed all 54 samples. At 4 MB input per
  rank, median maximum-rank CUDA times were 472.5 μs for send/receive, 339.2 μs
  for all-gather, and 248.9 μs for equal-split all-to-all. The 64 MB send/receive
  case reached 13.31 GB/s of logical per-rank payload. Equal-split all-to-all
  sends half its input to the other rank. [NCCL samples](nccl.csv)

The evidence covers two-rank transport and BF16 parity with synthetic inputs.
Four- and eight-rank progress, a real KV relay, trained 56-head masks and learned
prior accuracy, Nsight overlap, and full-checkpoint video quality and generation
latency remain open. The full FastH3 checkpoint was unavailable in the local
cache. [Project acceptance criteria](../../reports/joint-placement.md#remaining-acceptance-and-implementation-limits)

## Reproduction

Use the archived runners from this report with the original source checkout.
To reproduce the A40 environment workaround, use a temporary CUTLASS overlay.
The base image's FlashInfer `0.7.5rc1` import failed
at `cutlass.cute.FastDivmodDivisorV2` with the active CUTLASS `4.6.0.dev0`.
The overlay provides `4.8.1` while leaving the system virtualenv intact. The
first Ulysses harness launch also failed before attention because it omitted
`supported_attention_backends`. The archived harness explicitly passes H3
VSA. Original logs, sizes, and hashes are recorded for the CPU-side failures and
GPU reruns. [Artifact manifest](environment.json)

```bash
run=/tmp/h3-sp-a40-repro
experiment="$PWD/docs/projects/h3-sparse-ring-attention/experiments/2026-11-28_two-gpu-a40"
mkdir -p "$run"
git worktree add --detach "$run/source" afaa0047da73502c06f5d6ae2857ca98f0e39e42
cd "$run/source"
python -m pip install --target "$run/cutlass481" --no-deps \
  nvidia-cutlass-dsl==4.8.1 nvidia-cutlass-dsl-libs-base==4.8.1 \
  nvidia-cutlass-dsl-libs-core==4.8.1 nvidia-cutlass-dsl-libs-cu12==4.8.1
export PYTHONPATH="$run/cutlass481/nvidia_cutlass_dsl/dsl_packages:$run/cutlass481:$PWD"
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 FASTVIDEO_ULYSSES_A2A=off
export FASTVIDEO_VSA_TRITON=1 FASTVIDEO_VSA_SM100A=0 FASTVIDEO_VSA_TK=0 FASTVIDEO_VSA_CUTEDSL=0 FASTVIDEO_FA4=0
export FASTVIDEO_MINIMAX_H3_FUSIONS=0 FASTVIDEO_MINIMAX_H3_EXACT_KERNELS=0

torchrun --standalone --nproc-per-node=2 scripts/benchmarks/h3_baseline/communication.py \
  --run-dir "$run/communication" --sizes-mb 0.0625 0.25 1 4 16 64 --repeats 3 --iterations 20
python -m pytest -q -ra fastvideo/tests/distributed/test_ring_attention.py
torchrun --standalone --nproc-per-node=2 "$experiment/dense_ring_bf16.py" \
  --ring-worker --output "$run/dense.pt"
python scripts/benchmarks/h3_baseline/preflight.py --output "$run/preflight.json"
python scripts/analysis/heterosp/validate_attention.py --output "$run/component"

for mode in ulysses ring; do
  torchrun --standalone --nproc-per-node=2 "$experiment/check_sparse_ring.py" \
    --mode "$mode" --output "$run/$mode.json" --warmups 3 --repeats 10
done
torchrun --standalone --nproc-per-node=1 "$experiment/check_tiny_dit.py" \
  --mode oracle --oracle "$run/tiny-reference.pt"
for mode in ulysses ring; do
  torchrun --standalone --nproc-per-node=2 "$experiment/check_tiny_dit.py" \
    --mode "$mode" --oracle "$run/tiny-reference.pt" --output "$run/tiny-$mode.json"
done
```
