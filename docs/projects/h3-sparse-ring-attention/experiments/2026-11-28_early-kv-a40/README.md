# FastH3 early KV scheduling and transport probes

This experiment uses the trained FastH3 checkpoint at revision
`5ea076f35b84da4c3c82217112fa733d8eea2ae1` on two SM 8.6 A40s. It pairs the
17,163-token harbor workload from the earlier study with a larger single-GPU
mask capture. [Baseline and workload](../2026-11-28_native-fine-a40/README.md)

## Schedule under test

`early_kv` is an opt-in two-rank indexed Overlap path for aligned tile
ownership. It submits the small pooled Q/K exchange before bulk K on the
shared NCCL group. It posts full K before exact scoring and bulk V as soon as
V is projected. Scoring still uses the exact global mask. The schedule avoids
the selective demand synchronization. If the checkpoint enables a pooled-value
gate, the path still exchanges the pooled V summaries for the coarse branch.

The split variant applies FP32 partial accumulation to all owned query rows,
including prefix rows. It computes the local partial while remote KV is in
flight, then combines the remote partial through the FP32 LSE merge. With
`full_kv`, it waits for the early transfers and uses one indexed call over both
shards. The existing FP32 Overlap and the existing FA2 prefix split-KV paths
are separate controls. Their prefix and video phases remain as implemented.

## Real two-GPU attention replay

Each path used the same captured Q/K/V and checked its executed mask hash.
The table reports median maximum-rank wall time and the late-layer count
outside `0.032 + 0.02 * abs(reference)` against one indexed native launch.

| Path | Step 0, layer 0 (ms) | Step 2, layer 25 (ms) | Late-layer values outside tolerance | Ring sends per layer (MB) |
| --- | ---: | ---: | ---: | ---: |
| Balanced full KV | 43.42 | 43.50 | 0 | 517.04 |
| Balanced with FA2 prefix split | 46.04 | 46.06 | 3 | 542.42 |
| FP32 Overlap | 39.86 | 40.01 | 3 | 542.42 |
| Early KV with all rows split in FP32 | 35.44 | 35.24 | 0 | 508.73 |
| Early KV with one full-workspace launch | 40.08 | 40.22 | 0 | 508.73 |

With early KV, the main K/V sends still contain every owned token. The lower
overall traffic comes from phase changes, including skipping the unused pooled
V transfer when the gate is inactive. Early single-launch replay was bit-exact
with the native reference at both captures. Early split was within tolerance
at both captures. It increased the maximum pending receive buffers from 123.15
MB for existing Overlap to 254.92 MB. This count describes the NCCL receive
buffers tracked by the executor. [Replay samples](replay.json)

## Real resident-block forward

The benchmark held the first 10 trained blocks on each A40 and timed four
denoising steps, with text conditioning reused and decoding excluded. Each
variant had one warmup and one separate profiled pass before three unprofiled
measurements. The order alternated and the timer uses the maximum rank.

| Path | Denoising median (s) | Change from Balanced full KV |
| --- | ---: | ---: |
| Balanced full KV | 5.017 | Reference |
| Balanced with FA2 prefix split | 5.091 | +1.5% |
| FP32 Overlap | 4.580 | −8.7% |
| Early KV with all rows split in FP32 | 4.746 | −5.4% |
| Early KV with one full-workspace launch | 4.892 | −2.5% |

Existing FP32 Overlap was fastest in all three unprofiled repeats. The early
split replay advantage reversed when the real forward executed actual
projections. In the profiled pass, the early split processed dense prefix
queries in both indexed partials, and the larger mean native fine span rose
from 11.80 ms in existing Overlap to 14.99 ms. Its final exposed KV wait was
7.91–10.35 ms. The existing path has separate key, pooled-summary, and prefix
dependencies. Its final video-V wait represents only the last dependency.
The standalone FA2 prefix split reduced the larger indexed fine span from
14.79 to 11.42 ms. FA2 prefix compute, extra prefix exchange, and merge
offset this reduction in the measured full block. [Forward samples](resident-profile.json)

### FA2 prefix iteration for early KV

`early_kv_split_prefix` keeps the same early bulk transfers and computes only
the owned prefix queries with FA2 over each KV shard. It applies FP32 indexed
partials to video queries and merges the two prefix partials locally.

| Path | Four-step resident denoising median (s) | Larger rank mean indexed fine span (ms) | Last exposed KV wait across ranks (ms) |
| --- | ---: | ---: | ---: |
| FP32 Overlap | 4.578 | 11.73 | 0.00–0.39 |
| Early KV with all rows split in FP32 | 4.723 | 14.91 | 7.66–10.04 |
| Early KV with owned-prefix FA2 | 4.660 | 11.81 | 7.18–9.30 |

The FA2 iteration recovered 63 ms over 40 block forwards compared with the
all-row split in the same run. It paid about 2.23 ms per layer for the dense
prefix launches. The early path remained about 1.8% slower than existing
FP32 Overlap. The existing path overlapped early K with deferred V projection
and the value-summary work. The separately instrumented explicit K wait was
about 0.002 ms and the final video-V wait reached 0.39 ms on one rank. Pooled
summary and prefix exchanges still contribute to its attention time.

The FA2 early path took 34.78 ms on the first replay and 36.64 ms on the late
replay. Both masks matched. The late replay had three values outside tolerance,
compared with zero for the all-row FP32 split. [FA2 forward samples](fa2-resident-profile.json) · [FA2 replay samples](fa2-replay.json)

## FP8 and head-group probes

The probes use BF16 Q/K/V captured from step 0, layer 0 and step 2, layer 25.
For each reconstructed rank, the GPU evaluates its video queries with the
same exact mask. Each grouping sends the union across the heads in that group.
The compact workspace keeps original KV traversal order and preserves all
selected dependencies. Its byte count includes a 32-bit index per sent
group tile. Prefix traffic and packing latency are outside this probe.

FP8 uses `float8_e4m3fn` and one FP32 scale per remote video tile, head, and
K/V tensor. It dequantizes to BF16 before indexed attention. The K-only and
V-only ablations use the same scales. The listed bytes are logical payload
and metadata for the indicated wire format. GPU execution here checks the
resulting attention values. Actual FP8 or grouped NCCL latency remains unmeasured.

| Remote video KV format | Layer 0 percent of BF16 bytes | Layer 25 percent of BF16 bytes | Layer 25 errors outside tolerance | Layer 25 maximum rank relative L2 |
| --- | ---: | ---: | ---: | ---: |
| 28 BF16 head groups | 87.61% | 87.43% | 0 | 0 |
| Per-head BF16 groups | 68.33% | 65.95% | 0 | 0 |
| FP8 V only | 75.01% | 75.01% | 712,489 | 0.003684 |
| FP8 K only | 75.01% | 75.01% | 6,304,916 | 0.008669 |
| FP8 K and V | 50.03% | 50.03% | 6,718,875 | 0.009343 |

Both tested grouped workspaces were bit-exact. FP8 K caused more error than
FP8 V on both tested layers. The current quantization recipe exceeded the
existing shared-input tolerance tail by a wide margin. [Payload and error samples](kv-payloads.json)

## Larger real mask capture

Single-GPU native generation at 1344 × 768 and 124 frames produced all 200
masks from the 50-layer, four-step checkpoint trajectory. The capture contains
37,883 valid packed tokens, including 37,296 video tokens, 660 video tiles,
and 10 prefix tiles. The analysis uses a video-only view and weights payload
by true tile sizes.

| Ranks | All-head median | Observations at full all-head demand | 28 head groups median | Per-head median |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 100% | 100.00% | 96.15% | 82.21% |
| 4 | 100% | 98.75% | 93.79% | 77.19% |
| 8 | 100% | 98.06% | 90.13% | 71.77% |

The larger prompt capture strengthens the case for scheduling full KV in this
workload. It also raises grouped demand compared with the 17,163-token
capture. For P=4/8, the 28-group median increases from 84.03% / 77.15% to
93.79% / 90.13%. Per-head grouping retains a larger byte reduction before
packing costs. These P=4/8 values describe offline placement over the one
captured prompt. [Larger capture analysis](large-demand.json)

## Same-seed single-GPU numerical control

On one A40, the first text-refiner Q/K/V projections ran as two independent
GEMMs over the valid rows, with the last chunk padded and trimmed. The
attention sequence, checkpoint, conditioning, and input noise stayed fixed.
The harbor prompt changed projection shape from 173 to 87 rows per GEMM.
The ceramics prompt changed from 145 to 73 rows. Relative L2 in the three
projections was 0.239–0.249%. Four real audio/video clips were generated at
640 × 384 with the same two prompts and two seeds as the prior pilot.

| Prompt | Seed | Native vs. single-GPU shape control SSIM | Native vs. two-GPU FP32 Overlap SSIM |
| --- | ---: | ---: | ---: |
| Harbor | 1000 | 0.683 | 0.661 |
| Harbor | 1001 | 0.735 | 0.708 |
| Ceramics | 1000 | 0.681 | 0.654 |
| Ceramics | 1001 | 0.607 | 0.593 |

The single-GPU perturbation changed pixels at a comparable scale. It was
closer to the native reference in all four pairs by 0.014–0.027 SSIM.
This controls one source of numerical variation. Perceptual quality,
text alignment, and generated-media quality for the new early schedules
remain unmeasured. [Same-seed samples](same-seed-control.json)

## Reproduction and retained artifacts

The runtime guide covers the real resident profile and its summarizer. Replay
uses `benchmark_attention.py` with `--report-tolerance` and the captured layers
listed above. The early replay modes are `early-tile-overlap`,
`early-full-tile-overlap`, and `early-fa2-tile-overlap`. Use the source
fastvideo-kernel with FP32 partial output enabled for these comparisons.
[Runtime guide](../../runtime.md#replay-profiling-and-evidence)

The larger mask run used `capture_masks.py --layerwise-offload --height 768
--width 1344 --num-frames 124` followed by `summarize_video_demand.py` on the
complete prompt directory. The report keeps the checksums and paths of the
host-local logs, raw profiles, captures and clips. [Artifact manifest](artifacts.json)
