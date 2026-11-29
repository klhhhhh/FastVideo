# FastH3 native sparse attention on two A40 GPUs

A tile-aligned Balanced Ring with a combined KV exchange took **43.689 ms** and
**43.484 ms** on two layers captured from a real FastH3 generation. It reduced
attention replay latency by **19.6%** and **19.5%** against Naive Ring using the
same indexed Triton kernel. Against the original scan-based Naive Ring,
latency fell by **72.1%** and **72.8%**. Both optimized outputs and masks matched
the single-GPU native VSA reference exactly on both ranks.

The follow-up measured 200 real forward layers per rank, a 10-block resident
control, the effect of concurrent H2D on KV exchange, and FP32 overlap
numerics. [Forward study](forward-study.md) · [Optimization results](../../optimization-results.md)

## Workload and measurement

The checkpoint was `FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`
at Hugging Face revision `5ea076f35b84da4c3c82217112fa733d8eea2ae1`. Seed
1000 used the harbor tracking-shot prompt at 512 × 896 and 124 frames. The
single-GPU pipeline generated the video and captured four steps × 50 layers.
The measured replay inputs were BF16 QKV from step 0 layer 0 and step 2 layer
25. Both have 17,163 packed tokens, with 173 text, 414 audio and 16,576 video
tokens. There are 56 heads of width 128, 10 prefix tiles, and 280 video tiles
with 90% sparsity and a 64-token tile size. [Prompt](prompt.json)

Each replay used two physical SM 8.6 A40s on a single node with `SYS` topology.
The runtime was PyTorch 2.12.0+cu126, NCCL 2.29.3, Triton 3.7.0 and
fastvideo-kernel 0.3.5. The table reports the median of maximum-rank wall time
across seven to nine repetitions after three warmups. GPU work was synchronized
around the samples. The capture contains projected QKV without the gate and
projection inputs. The replay includes the Ring adapter and transport, and
uses precomputed V for the overlap callback. A separate pass enables stage
profiling and validates the exact mask hashes. The original checkout always
computed its mask hash during inference. [Raw replay samples](replay.json)

| Path | Step 0 layer 0 (ms) | Step 2 layer 25 (ms) | Sent across both ranks (MB) |
| --- | ---: | ---: | ---: |
| Original Naive Ring at `afaa0047d` | 156.798 | 159.701 | 572.38 |
| Shared layout and scan kernel | 125.928 | — | 572.38 |
| Indexed Naive Ring | 54.354 | 54.009 | 572.38 |
| Tile-aligned Balanced Ring, full workspace | **43.689** | **43.484** | **517.04** |
| Tile-aligned Direct Ring, full-demand workspace | 43.997 | 43.589 | 517.04 |

Bytes count logical sends across both ranks. The original scan produced one
late-layer value beyond `atol=0.032, rtol=0.02`, with relative L2 below
`0.00091` on each rank. The final indexed Naive, Balanced and Direct paths
listed above had zero error on both measured layers. [Per-rank errors](replay.json)

## Optimization rounds

1. Cached layout and redistribution maps across the forward, made the mask hash
   opt-in, and added CUDA-event stage spans. The scan fine-attention span in
   the updated Naive control was still **87.48 ms** on the first sample. The
   same layout with a single rectangular indexed launch took **15.51 ms** in
   the fine kernel on the slower rank. Adding the FA2 prefix path yielded
   **50.91 ms** end to end for the attention replay of Balanced Ring.
2. Assigned prefix tokens in whole tiles by valid token count. The ranks owned
   8,621 and 8,542 tokens and needed zero per-layer ownership exchanges. This
   reduced the first-layer Balanced replay from **50.85 ms** to **45.80 ms**.
   Where full remote video KV is already necessary, merging prefix/video into
   one exchange and one sparse kernel lowered it to **43.52 ms**. For split
   execution, fusing the natural-LSE merge lowered the first-layer Overlap
   merge span from **3.22 ms** to **1.35 ms**, and replay wall time from
   **47.79 ms** to **45.88 ms**.
3. Kept the native global KV tile traversal order in the index list while
   retaining the physical workspace slot mapping. This removed the full-
   workspace numerical differences without reversing the latency gain.
   The final Balanced fine kernel took at most **13.68 ms** on either rank,
   close to half the separately measured single-GPU fine time of
   **25.7–26.2 ms**. KV exchange still took about **19 ms** in the first-layer
   full workspace. [Stage timings](replay.json)

## Real mask demand

The 200 masks produce 400 rank-layer demand observations. The table shows
byte-weighted remote video KV demand relative to exchanging every tile for
all heads. Groups are contiguous equal-sized subsets of the 56 heads.

| Head groups | Median remote demand |
| ---: | ---: |
| 1 | 100.0% |
| 4 | 100.0% |
| 8 | 99.9% |
| 14 | 98.3% |
| 28 | 89.4% |
| 56 (one head per group) | 69.7% |

Whole-tile demand dropped to 99.2% in just one rank-layer observation. The
observed benefit on this prompt came from local execution and layout. Fine
head grouping offers a theoretical video-payload reduction whose packing and
transport overhead still needs measurement. [All captured demand observations](demand.csv)

## Split execution parity

All split variants reproduced the exact late-layer mask. The FA2 prefix and
multi-pass overlap paths had a small number of output values outside the
recorded BF16 tolerance, out of 123,024,384 output values each. The full
workspace was the fastest path that also matched the single-GPU output
exactly in both measured layers.

| Tile-aligned variant | Step 2 layer 25 (ms) | Values outside tolerance | Max rank relative L2 |
| --- | ---: | ---: | ---: |
| `tile-balanced` | 46.034 | 3 | 0.000327 |
| `tile-direct` | 46.525 | 3 | 0.000327 |
| `tile-overlap` | 40.956 | 98 | 0.002317 |
| `tile-lockstep` | 46.226 | 3 | 0.000327 |
| `tile-alltoallv` | 49.205 | 3 | 0.000327 |

The fused merge preserves stable normalizers. This historical replay stored
native partials in BF16 before combining them. [Late-layer checks](replay.json)

## End-to-end video and audio parity

A follow-up generated each variant with the same trained checkpoint, seed,
512 × 896 canvas and 124-frame harbor prompt. The harness encoded the prompt
once, reused the BF16 conditioner output and text tags, and used pageable
layerwise DiT loading. The video and audio initial noise hashes matched across
all controlled runs. Each run executed four real DiT forwards and decoded both
modalities with the checkpoint VAEs. FFmpeg measured decoded-frame SSIM and
PSNR and decoded stereo PCM equality. The reference for the table is two-GPU
indexed Naive Ring. [Per-step tensors and decoded-media metrics](video-parity.json)

| Path | Mean frame SSIM | Video PSNR (dB) | Identical frames | Decoded audio | Step 0 video velocity relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tile-aligned Balanced with full KV workspace | 1.0000 | ∞ | 124 / 124 | Identical | 0.00% |
| Scan-based Naive | 0.6994 | 20.47 | 0 / 124 | 5.60 dB | 22.97% |
| Tile-aligned Overlap | 0.7005 | 20.35 | 0 / 124 | 3.97 dB | 24.67% |
| Single-GPU native VSA | 0.7164 | 20.89 | 0 / 124 | 4.43 dB | 22.18% |
| Two-GPU Ulysses control | 0.6825 | 19.75 | 0 / 124 | 4.25 dB | 27.98% |

Balanced matched indexed Naive exactly across all four video and audio velocity
predictions, final latents, all 124 decoded frames, and all 331,776 decoded
stereo PCM values. The scan and overlap variants diverged in the first DiT
forward. Both also differed in the final decoded clips. This test measures
same-seed reproducibility for one prompt. Perceptual quality requires a
separate evaluation.

The controlled single-GPU run reproduced the earlier native capture video and
audio exactly. It had SSIM **0.7164** against two-GPU indexed Naive and
**0.7040** against two-GPU Ulysses, with identical initial noise in both
comparisons. Cross-path differences were already present at the first DiT
output. The video inputs and outputs, preview montage, scripts and trace hashes
are recorded in the [parity data](video-parity.json).

## First-step divergence

The activation trace reused the real checkpoint, recorded conditioning and
seed from the video run. Comparison restored packed-token order across ranks.
It recorded every row of the 173-token text refiner, sampled 140 packed
rows at DiT boundaries, and compared complete masks at seven DiT blocks and
complete first-step video and audio velocities. Block indices start at zero.

Single-GPU native and two-GPU indexed Naive first differed in the text refiner's
first Q/K/V projections, which saw identical input values. Replaying the same
BF16 rows and checkpoint weights through `linear` reproduced each trace exactly
with 173 rows on one GPU and with 87 padded rows per shard. The change in GEMM
shape introduced about 0.25% relative L2 in each projection. Disabling BF16
reduced-precision reduction for the isolated GEMMs lowered the differences to
0.0058–0.0062%, with some entries still differing. Two-GPU Ulysses showed the
same first Q/K/V differences. Injecting the single-GPU refined text
into indexed Naive made the sampled outputs of all 50 DiT blocks and all seven
recorded masks exact. The first video and audio velocity relative L2 dropped to
`4.17e-7` and `3.34e-7`, respectively. This intervention covered one DiT forward.

Two-GPU Balanced with the full KV workspace matched indexed Naive throughout
the trace. Overlap and the legacy scan path shared Balanced's sampled first
block inputs and Q/K/V projections, and both reproduced its first mask exactly.
They first diverged at that block's attention output before output projection.
The split-only control kept tile ownership and used one indexed video launch.
Compared with the full workspace, its first-block video rows remained exact
and its split-FA2 prefix rows differed by 0.2633% relative L2. Adding Overlap
kept those prefix rows exact relative to the split-only control and introduced
0.2219% relative L2 on the video rows. This trace used the historical BF16
output for local and remote partials before the FP32 LSE merge. The legacy scan
uses a separate fine attention kernel and reduction order.
[Current FP32 path](forward-study.md#teacher-forced-fp32-overlap-replay)

| Reference and comparison | Block 0 attention relative L2 | Block 1 mask entries changed | Block 49 mask entries changed | First video velocity relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Balanced vs. indexed Naive | 0 | 0 | 0 | 0 |
| Balanced vs. split-only FA2 prefix | 0.1171% | 0 | 71,164 | 24.25% |
| Balanced vs. Overlap | 0.2307% | 752 | 66,302 | 24.67% |
| Balanced vs. legacy scan | 0.0945% | 712 | 64,410 | 22.97% |
| Single native vs. indexed Naive | 0.2497% | 718 | 64,274 | 22.15% |
| Single native vs. indexed Naive with shared refined text | 0 | 0 | 0 | 0.0000417% |

Each mask contains 4,709,600 booleans with 758,240 selected entries in these
runs. VSA chooses a fixed number of tiles using per-head top-k, so changes in
score order can replace selected tiles even when the selection count stays
constant. The growing mask differences and velocities describe the first
denoising step of this prompt. The decoded video scores above measure same-seed
agreement. [Activation diagnostics](activation-parity.json)

## Numerical and generation acceptance

Validate each attention path with teacher-forced Q, K, V and geometry from the
same real forward. Check exact mask selection against the shared-input native
reference and record finite outputs, per-rank relative L2, maximum absolute
error and the elementwise tolerance tail. Test the split branches separately
when they use different kernels or reduction schedules. Record bit equality
with the indexed baseline when a path preserves its arithmetic order.

Use multiple prompts and seeds to evaluate generated output distributions.
Same-seed SSIM and PSNR quantify reproducibility. Compare those changes against
single-native seed-to-seed variation on matched prompts, and use perceptual or
prompt-alignment evaluations when making a quality claim. Report the prompt
set, seeds and resolution with the results.

## Warmed generation latency

The two-A40 comparison used the real checkpoint and prompt above, with one
warmup per variant followed by three measurements each in alternating pair
order. Both variants shared a loaded pipeline and reused the same recorded
prompt embeddings under the 100 GB host memory limit. The generation timer
covers latent preparation, four DiT forwards, video and audio VAE decoding,
and writing the MP4. Model startup and text encoding are outside this timer.
The denoising timer covers the four-step denoising stage. For each request,
the measured time is the maximum across ranks after CUDA synchronization.

| Path | Denoising median (s) | Generation median (s) | Generation range (s) |
| --- | ---: | ---: | ---: |
| Indexed Naive Ring | 30.65 | 50.65 | 50.26–51.34 |
| Tile-aligned Balanced Ring with full KV | 31.62 | 50.58 | 49.82–53.68 |

Balanced's generation median was 0.07 seconds lower (0.14%), within the
observed run-to-run variation. Its denoising median was 0.97 seconds higher
(3.2%). The improvement on the two attention replay samples did not produce
a measurable generation speedup on this workload. All eight output MP4 files,
including warmups, had identical SHA-256 hashes. The old scan-based Naive
comparison above covers attention replay. [Timings and output hashes](generation-performance.json)

## Reproduction and scope

Use `capture_masks.py --layerwise-offload` and `benchmark_attention.py` as
shown in the runtime guide. For the recommended replay, pass
`--modes naive full-tile-balanced full-tile-direct`. The corresponding Balanced
runtime options are `{"variant":"balanced","tile_aligned_prefix":true,"full_kv":true}`.
The original comparison ran from a clean copy of `afaa0047d` with the same
benchmark driver and `--modes scan-naive`. [Commands](../../runtime.md#replay-profiling-and-evidence)

The full dual-GPU pipeline attempt hit the container's 100 GB CPU memory limit
while loading duplicate text encoder weights. Single-process capture used
sequential component loading and pageable DiT offload. The measured speedup
covers real two-rank attention replay. The later quality run reused recorded
conditioning under the same memory limit. A full generation benchmark with
text encoding, persistent padded hidden-state layout, multi-peer overlap,
USP, and the planner rewrite remain open. The artifacts listed in the manifest are local to
the experiment host. [Environment and artifact manifest](environment.json)
