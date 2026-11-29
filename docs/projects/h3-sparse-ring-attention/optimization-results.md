# FastH3 optimization results

Tile-aligned ownership reduced denoising latency in real two-GPU FastH3
forwards. On two A40s, four denoising steps with the same 10 resident blocks
took **5.414 s with Indexed Naive Ring and 5.019 s with Balanced full KV**,
a **7.3% reduction**. The primary gain came from keeping whole tiles with the
same rank across layers. The layout cut redistribution traffic while the main
KV exchange still sent full KV. [Matched GPU results](experiments/2026-11-28_native-fine-a40/forward-study.md#matched-weight-residency-control)

The transport follow-up measured a further **8.7%** reduction in resident
denoising with the existing FP32 Overlap path versus Balanced full KV. The
early-post schedules lowered replay latency further. Real projections and
prefix work changed their ordering in the forward. [Transport study](experiments/2026-11-28_early-kv-a40/README.md)

## Measured optimizations

The main performance workload used the trained FastH3 checkpoint, a harbor
tracking prompt, seed 1000, 124 frames at 896 × 512, and 17,163 packed tokens
across 56 heads. The 50-layer run used pageable weights. The resident control
kept the first 10 trained blocks, the original token geometry, and the
four-step schedule. [Workload and environment](experiments/2026-11-28_native-fine-a40/README.md#workload-and-measurement)

| Change | Measured before and after | Scope |
| --- | --- | --- |
| Cache layout and make the mask checksum optional | 156.80 → 125.93 ms | First-layer attention replay with the scan kernel. Both host changes were enabled together. |
| Replace the scan with indexed Triton block-sparse attention | 125.93 → 54.35 ms | First-layer attention replay with Naive ownership. The measured fine-kernel span fell from 87.48 to 15.51 ms. |
| Assign complete tiles to ranks | 54.35 → 43.69 ms and 54.01 → 43.48 ms | Two attention replay points. Both paths used one indexed launch with full KV. |
| Combine split prefix and video into one KV workspace | 45.80 → 43.52 ms | Historical first-layer Balanced replay with the same tile-aligned ownership. |
| Carry tile ownership across transformer blocks | 13.81 → 12.38 s of cumulative attention (−10.3%) | Profiled 50-layer forward, four steps, maximum per-rank sum. The typical rank 1 attention layer fell from 63.77 to 52.39 ms. |
| Carry tile ownership with the same 10 trained blocks | Resident denoising 5.414 → 5.019 s (−7.3%). Pageable denoising 7.052 → 6.645 s (−5.8%). | Three unprofiled pairs per memory policy. Balanced was faster in all six. The absolute savings were 0.395 s and 0.406 s, respectively. |
| Fuse the LSE merge for split execution | Merge span 3.22 → 1.35 ms and replay wall time 47.79 → 45.88 ms | Historical first-layer Overlap replay before FP32 partial storage. |

The original scan-based Naive and final Balanced paths differ by several
changes. Their roughly 72% latency reduction applies to attention replay. The
same-kernel full-KV comparison above measures the effect of tile ownership.
[Replay history](experiments/2026-11-28_native-fine-a40/README.md#optimization-rounds)

## Where the real-forward gain comes from

- **Ownership and traffic.** Over four 50-layer forwards, Ring sends across both ranks fell from 114.48 GB to 103.41 GB. Balanced eliminated 8.30 GB of `tile_assembly` and 2.77 GB of `restore_attention`. Main KV still accounted for 98.42 GB and pooled summaries for 4.99 GB. Main KV exchange remained about 25 ms per layer in the offloaded profile. Balanced performs a separate hidden-state restore once per DiT forward, outside those per-layer counters. [Traffic breakdown](experiments/2026-11-28_native-fine-a40/forward-study.md#latency-attribution)
- **Work per rank.** Canonical query ownership moved from 9,547 / 7,616 tokens to 8,621 / 8,542. Mean fine-kernel time changed from 16.10 / 10.29 ms to 12.84 / 14.11 ms. The larger rank mean fell by 1.99 ms and shifted to rank 1. The remaining gap has not been attributed to prefix rows in a timed forward. On rank 1, the resident profile's per-layer medians fell from 57.68 to 46.60 ms for attention (−19.2%) and from 132.68 to 121.83 ms for the block (−8.2%). These medians reduce the influence of a 355 ms KV stall in the Naive profile. [Per-layer statistics](experiments/2026-11-28_native-fine-a40/performance-attribution.json)
- **Offload and complete generation.** An isolated copy/exchange control increased main KV latency from about 18.3 to 24.6 ms when pageable H2D ran concurrently (+34–35%). The warmed 50-layer run went from 50.65 to 50.58 s from recorded conditioning to MP4, within its observed variability. Video decode alone took 17.89–19.73 s. The roughly 1 s denoising difference in that small full-model sample remains unattributed. [PCIe control](experiments/2026-11-28_native-fine-a40/forward-study.md#controlled-pcie-contention) · [Warmed generation](experiments/2026-11-28_native-fine-a40/README.md#warmed-generation-latency)

## FP32 Overlap and output agreement

Storing the sparse video partials in FP32 through the fused LSE merge reduced
late-layer values outside the replay tolerance from **98 to 3**. The maximum
rank relative L2 fell from `0.002317` to `0.000533`, and both implementations
used the exact captured mask. Split FA2 Balanced had three outliers in its
earlier replay. Balanced with the full workspace had zero at both capture
points. Preserving global KV traversal order enabled exact agreement for the
full workspace, including the recorded Naive/Balanced audio and video output.
[FP32 replay](experiments/2026-11-28_native-fine-a40/forward-study.md#teacher-forced-fp32-overlap-replay) · [Generation agreement](experiments/2026-11-28_native-fine-a40/README.md#end-to-end-video-and-audio-parity)

FP32 Overlap replay took **39.89 ms** at step 2, layer 25, compared with
40.99 ms for BF16 Overlap and 43.57 ms for Balanced full KV (8.5% lower than
full KV). The FP32 Overlap
path ran in full-checkpoint generation for the two-prompt, two-seed pilot at
640 × 384, using the updated kernel build. Split FA2 prefix output still uses the
query dtype. The replay used precomputed projections. The later resident
forward comparison measured **5.017 → 4.580 s** for full KV versus existing
FP32 Overlap. [Real forward](experiments/2026-11-28_early-kv-a40/README.md#real-resident-block-forward) · [FP32 Overlap video runs](experiments/2026-11-28_native-fine-a40/forward-study.md#multiple-prompt-and-multiple-seed-generation)

The pilot measured cross-path same-seed SSIM of 0.593–0.708. Changing the
single-native seed gave 0.466 and 0.602 on the two prompts. The later
same-seed single-GPU GEMM-shape control gave 0.607–0.735 and was closer to
native output in all four matched comparisons. These are reproducibility
measurements. Perceptual quality remains unmeasured.
[Same-seed control](experiments/2026-11-28_early-kv-a40/README.md#same-seed-single-gpu-numerical-control)

## Communication demand and the proposal

Offline analysis of 200 real masks measured byte-weighted **remote video KV**
demand. Each percentage is relative to sending all remote video KV for the
same partition. The analysis assigns video tiles by valid token count and
excludes prefix rows and columns. Each video query tile selects per head, so
taking the union across all local queries and all 56 heads covers almost every
remote tile. [Demand data](experiments/2026-11-28_native-fine-a40/offline-demand.json)

| Ranks | All-head demand median | Observations at full all-head demand | 28 head groups median | Per-head median |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 100.0% | 99.75% | 89.4% | 69.7% |
| 4 | 100.0% | 96.63% | 84.0% | 63.1% |
| 8 | 100.0% | 91.25% | 77.1% | 56.0% |

At this workload the all-head union gives little room for whole-tile selective
transport, hot-tile replication, or rank × KV priors to reduce payload. At layer
49, rank × KV Jaccard reached 1.00 in the P=4/8 projections because the union
was saturated. Rank × head × KV Jaccard was about 0.93 and retained differences
between execution traces. These measurements cover one prompt. P=4/8 transport,
packing overhead, and prior effectiveness on held-out prompts remain unmeasured.
[Offline scope and granularity](experiments/2026-11-28_native-fine-a40/forward-study.md#offline-p48-demand-from-real-masks)

Saturation makes unconditional early posting a useful scheduling control.
When sending full KV, posting projected K and V can precede scoring, while
fine attention still waits for the exact mask. The current selective Overlap
path posts its early K after scoring and demand construction. With whole-KV
exchange, increasing P also makes the resident per-rank share of global KV
smaller, while the remote share approaches `(P − 1) / P`. The two-A40 timings
show why communication can dominate as local fine work shrinks. Actual
scaling depends on placement and topology. [Runtime and timing scope](runtime.md#replay-profiling-and-evidence)

## Follow-up experiments and acceptance

| Experiment | Evidence to record |
| --- | --- |
| Run FP32 Overlap and unconditional early KV on 10 resident blocks | Existing FP32 Overlap reached 4.580 s, early all-row split reached 4.746 s, and early single-launch reached 4.892 s. Select the schedule using real forward timing and retain shared-input validation. |
| Isolate prefix split-KV | The standalone FA2 split reduced the indexed fine span. Four-step denoising rose from 5.017 to 5.091 s. The early-KV FA2 iteration improved the early split from 4.723 to 4.660 s in the same run. |
| Compare head grouping with FP8 transport | Grouped BF16 was exact across two captured layers. FP8 K/V reduced logical bytes to 50.03% and had a larger tolerance tail. Actual transport timing and a stronger lower-precision recipe remain open. |
| Capture masks at 1344 × 768 | 200 masks at 37,883 tokens reproduced 100% median all-head demand. The 28-group median rose to 93.79% at P=4 and 90.13% at P=8. Broader prompt coverage and actual multi-rank transport remain open. |
| Establish a same-seed single-GPU numerical baseline | Splitting the first text-refiner projections over rows changed output pixels at a scale comparable to two-GPU FP32 Overlap. The single-GPU control was closer to native by 0.014–0.027 SSIM across the four pairs. |

The detailed experiment records link to the commands and preserve the raw
samples, source hashes, and host-local artifact paths. [Reproduction guide](runtime.md#replay-profiling-and-evidence) · [Artifact manifest](experiments/2026-11-28_native-fine-a40/forward-artifacts.json)
