# FastH3 forward profiling and numerical follow-up

The two-A40 forward profile used the full FastH3 checkpoint and the same
17,163-token harbor workload as the original replay. On the slower rank,
Balanced reduced cumulative attention from 13.81 s to 12.38 s across four
denoising steps and 50 blocks. With the first 10 trained blocks resident on
each GPU, unprofiled denoising fell from 5.54 s to 5.15 s. [Original experiment](README.md)

## Full-checkpoint pageable-offload profile

The timing run reused recorded conditioning, ran one warmup per variant,
and enabled CUDA stage events for a separate forward pass. Each profile
contains 200 layer records and 200 Ring communication records on each
rank. The table gives the larger per-rank sum for each stage. Attention
includes KV exchange, pooling, tile assembly, workspace copies and the fine
kernel. Cross-stream windows and nested spans overlap.

| Metric | Indexed Naive | Balanced with full KV |
| --- | ---: | ---: |
| Denoising wall time with profiling (s) | 42.06 | 38.42 |
| Attention (s) | 13.81 | 12.38 |
| KV exchange window (s) | 4.88 | 4.85 |
| Weight prefetch stream window (s) | 39.70 | 36.35 |
| Host time in weight prefetch calls (s) | 40.10 | 36.57 |
| Compute-stream parameter-ready wait (s) | 0.0012 | 0.0013 |
| KV and prefetch window intersection (s) | 4.66 | 4.75 |
| Weight payload per rank across four steps (GB) | 273.64 | 273.64 |
| Ring sends across both ranks (GB) | 114.48 | 103.41 |

Each pass streams about 1.37 GB per block per rank. Pageable prefetch submissions
took most of the profiled denoising wall time. The CUDA prefetch span also covers
gaps while the host submits copies. The isolated copy/exchange experiment below
tests the interaction between H2D and KV traffic. The Ring counters cover
attention phases inside the blocks. The original warmed generation test
measures the performance of this offloaded deployment.
[Forward timings and payloads](forward-profile.json)

## Ten trained blocks resident in VRAM

Both variants used the first 10 checkpoint blocks, original input/output
projections, four denoising steps, and the same audio/video decoder. No
offload hooks ran inside those blocks. Startup and text encoding were
excluded. The generation timer includes decoding and writing the MP4.

| Metric | Indexed Naive | Balanced with full KV | Change |
| --- | ---: | ---: | ---: |
| Profiled attention, max-rank sum (s) | 2.65 | 1.87 | 29.3% lower |
| Profiled KV exchange, max-rank sum (s) | 1.15 | 0.78 | 31.9% lower |
| Unprofiled denoising median (s) | 5.54 | 5.15 | 7.0% lower |
| Unprofiled MP4 generation median (s) | 25.17 | 24.94 | 0.9% lower |

The unprofiled comparison uses two paired measurements after one warmup
and one separate profiled request per variant. The denoising savings were
0.003 s and 0.773 s across the two pairs, and all eight resident output MP4s
were byte-identical. The profile establishes an attention gain without weight
streaming. The wider generation numbers are sensitive to decoding variation.
This experiment characterizes the truncated model at full token count.
[Forward timing samples](forward-profile.json)

## Latency attribution

Tile-aligned ownership removes the per-layer redistribution before and after
attention. Over four full-model steps, it removed 8.30 GB of `tile_assembly`
sends and 2.77 GB of `restore_attention` sends across both ranks. The combined
KV payload remained 98.42 GB and the pooled summaries remained 4.99 GB.
Both implementations used one indexed fine-attention launch with full KV.
On the same rank (rank 1), the median profiled attention layer fell from
63.77 ms to 52.39 ms, while the median main KV exchange remained about 25.25 ms.
The full-KV layout gain therefore comes primarily from removing the per-layer
redistribution. Balanced also moves hidden states back to contiguous ownership
once per DiT forward, outside the per-layer attention spans.

The fused KV send sizes imply canonical query shards of 9,547 and 7,616 tokens
for Indexed Naive, and 8,621 and 8,542 for Balanced. Across 200 block forwards,
the mean fine-kernel time on rank 0 fell from 16.10 ms to 12.84 ms, while rank 1
rose from 10.29 ms to 14.11 ms as it took more rows. The larger of the two
rank means fell from 16.10 ms to 14.11 ms.

In the full-model profile, some rank 1 waits shifted to the pooled-summary
exchange. Its median was 1.35 ms with Balanced, with individual waits reaching
92 ms. The rank 0 sum for the same stage was 0.30 s, compared with 2.45 s on
rank 1. The asymmetric tail is consistent with different arrival times at the
synchronized exchange. The available timings give no finer attribution of that
arrival jitter. Timing spans on different ranks and streams overlap.

The resident profile also contained a shared KV stall in Indexed Naive. At
step 1, block 5 (zero-based), both ranks took about 355 ms in the KV exchange,
compared with their usual 20 ms. This contributes about 0.33 s to the 0.78 s
profiled attention difference. Using per-layer medians on rank 1, resident
attention still fell from 57.68 ms to 46.60 ms (19.2%), and block time fell
from 132.68 ms to 121.83 ms (8.2%). The per-layer median more closely describes
the typical layer in this capture than the outlier-sensitive sum.

The six unprofiled full-generation trials expose separate decoder variation.
Positive differences below mean Balanced took longer. The video VAE alone
took 17.89–19.73 seconds across those trials.

| Warmed pair | Denoising difference (s) | Video decode difference (s) | MP4 generation difference (s) |
| ---: | ---: | ---: | ---: |
| 1 | +2.31 | +0.71 | +3.03 |
| 2 | +1.07 | −1.84 | −0.76 |
| 3 | −0.51 | +0.00 | −0.45 |

The second pair's faster MP4 completion came from decode time. Running the
attention profile changed the timing conditions, so its wall-clock delta
cannot be added to the unprofiled generation comparison.

### Matched weight-residency control

A follow-up on the same two A40s ran the same first 10 trained blocks, prompt,
seed, token geometry and four-step schedule for both memory policies. Timing
ended after synchronized denoising. For each policy and variant, one warmup
and one independent profiled pass preceded three unprofiled measurements in
alternating order. The resident phase reused the pipeline and materialized
the same blocks on the two GPUs.

| Weight placement | Indexed Naive denoising median (s) | Balanced denoising median (s) | Savings |
| --- | ---: | ---: | ---: |
| Pageable layerwise offload | 7.052 | 6.645 | 0.406 s (5.8%) |
| GPU-resident | 5.414 | 5.019 | 0.395 s (7.3%) |

Balanced was faster in all six matched pairs. The measured pageable penalty
was nearly the same for both variants, about 1.63 s over these 40 block
forwards. In a separate profiled pass using the same ten blocks, the mean
Balanced KV window on rank 1 grew from 19.51 ms with resident weights to
25.79 ms with pageable offload. The matching memory-policy experiment shows
that the attention savings can survive offload on this smaller workload.
It cannot isolate the source of the approximately 1 s denoising regression
in the three original full-model trials. [Paired and per-layer timings](performance-attribution.json)

## Controlled PCIe contention

Each rank exchanged approximately 246 MB of real layer-0 BF16 KV with its
peer and copied 1.368 GB of real layer-0 pageable weights to preallocated
device storage. The benchmark used the same operands in isolated KV,
isolated H2D and concurrent trials on distinct streams. After three warmups
per condition, it collected 10 measurements per condition in alternating
order. NCCL selected `SHM/direct/direct` on the two-A40 `SYS` link.

| Metric | Rank 0 isolated | Rank 0 concurrent | Rank 1 isolated | Rank 1 concurrent |
| --- | ---: | ---: | ---: | ---: |
| KV median (ms) | 18.36 | 24.55 | 18.28 | 24.66 |
| H2D median (ms) | 138.33 | 139.91 | 138.36 | 139.98 |

Concurrent pageable H2D increased KV exchange latency by 34–35% on the two
ranks, while the copy median increased about 1%. This measures contention in
the controlled workload. The full-model timing cannot assign the previous
warmed generation delta to that interaction alone. [PCIe samples](pcie-control.json)

## Teacher-forced FP32 overlap replay

The indexed Triton kernel now stores video overlap partials in FP32 and keeps
them there through the LSE merge. It still reads BF16 QKV and casts the final
merged result back to the query dtype. The split FA2 prefix path keeps its
original output dtype. The eager indexed path uses FP32 with an updated
kernel build and retains the BF16 fallback for previous wheels.

The two-rank replay fed identical captured QKV to both implementations and
checked the executed mask against the capture. The error reference was the
single-GPU native kernel. The tolerance was `0.032 + 0.02 * abs(reference)`.

| Captured step and layer | Video partial storage | Values outside tolerance, both ranks | Maximum rank relative L2 | Replay median (ms) |
| --- | --- | ---: | ---: | ---: |
| Step 0, layer 0 | BF16 | 0 | 0.002307 | 40.984 |
| Step 0, layer 0 | FP32 | 0 | 0.000763 | 39.857 |
| Step 2, layer 25 | BF16 | 98 | 0.002317 | 40.990 |
| Step 2, layer 25 | FP32 | 3 | 0.000533 | 39.886 |

The full workspace was exact at both capture points. An additional GPU
regression checks an FP32 output value that BF16 cannot represent exactly,
as well as zero selected KV tiles in a rectangular query. FP32 improves
numerical agreement under shared inputs. [Replay measurements](fp32-replay.json)

## Multiple-prompt and multiple-seed generation

The harbor tracking shot and a ceramics workshop shot each ran with seeds
1000 and 1001 through single-GPU native VSA and two-GPU FP32 Overlap. All eight
clips used the real checkpoint, 640 × 384 at 124 frames, four DiT forwards,
and the same recorded BF16 conditioning for each matched prompt. Each clip
contained a stereo audio stream.

| Prompt | Single native vs. FP32 Overlap, seed 1000 SSIM | Same comparison, seed 1001 SSIM | Single native, change seed SSIM |
| --- | ---: | ---: | ---: |
| Harbor | 0.661 | 0.708 | 0.602 |
| Ceramics | 0.654 | 0.593 | 0.466 |

The four same-seed comparisons were closer in SSIM and PSNR than the
single-native seed change for the respective prompt. Median same-seed video
PSNR was 18.80 dB and stereo waveform SNR was 8.82 dB, compared with 12.99 dB
and −1.49 dB when changing the single-native seed. These comparisons describe
reproducibility and seed-to-seed variation on two prompts. Perceptual quality,
text alignment, and broader prompt coverage remain unmeasured.
[Media comparisons](quality-metrics.json)

## Offline P=4/8 demand from real masks

The original harbor generation supplied 200 masks. Video tiles were assigned
to contiguous, approximately equal-token partitions. The table reports the
median remote video KV demand as a fraction of full remote video KV, weighted
by valid tile tokens. Prefix keys and queries are excluded. Head groups are
equal contiguous groups of the 56 heads.

| Ranks | All heads together | 8 groups | 14 groups | 28 groups | Per head |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 100.0% | 99.9% | 98.3% | 89.4% | 69.7% |
| 4 | 100.0% | 99.4% | 96.3% | 84.0% | 63.1% |
| 8 | 100.0% | 98.1% | 92.3% | 77.1% | 56.0% |

Across single-native and two-rank Balanced traces, layer 49 video-only Jaccard
was 0.864 at query × head × KV granularity, about 0.93 at rank × head × KV,
and 1.00 at rank × KV for both offline P=4 and P=8. The rank × KV value reflects
the saturated all-head union. The head-aware comparison retains variation
between the traces. Grouped demand is a candidate for payload reduction.
These are offline counts of GPU-captured masks. P=4/8 transport remains unmeasured.
[Demand and granularity data](offline-demand.json)

## Reproduction and retained artifacts

The runtime guide records the commands for per-forward profiling and the FP32
replay. The profile summary retains both full-run and per-step stage totals,
and associates weight submissions with the step that issued them. The actual
run took place on the experiment host with its pinned checkpoint and local
CUDA environment. The manifest records raw logs, timing scripts, output clips
and checksums. [Runtime guide](../../runtime.md#replay-profiling-and-evidence)
[Host-local artifacts](forward-artifacts.json)
