# Indexed FastH3 Ring and KV scheduling

This follow-up to stages 4–7 replaces the A40 scan path with rectangular
indexed Triton attention, removes avoidable per-layer redistribution, and
tests full-KV posting before scoring. The comparison uses Indexed Naive Ring
to isolate the effects of layout and scheduling on the same kernel.

## Per-file changes

| File | Change |
| --- | --- |
| `fastvideo-kernel/python/fastvideo_kernel/triton_kernels/block_sparse_attn_triton.py` | Add a forward-only option to store indexed outputs in FP32 for split-KV accumulation. |
| `fastvideo-kernel/tests/test_vsa_forward.py` | Check a non-BF16-representable FP32 result and empty rectangular query rows. |
| `fastvideo/attention/heterosp/layout.py` | Cache canonical ownership, row slots, tile geometry, and redistribution routes. Support prefix ownership in whole tiles. |
| `fastvideo/attention/heterosp/runtime.py` | Carry runtime controls for indexed fine execution, tile alignment, and early full-KV posting and prefix splitting. |
| `fastvideo/attention/heterosp/sparse.py` | Reuse cached ownership and pooling routes, make mask hashing opt-in, and exchange full projected K/V before scoring in the early path. |
| `fastvideo/attention/heterosp/native.py` | Build tile-aligned rectangular workspaces, preserve global KV traversal order, and execute single-launch or FP32 split attention with optional FA2 prefix work. |
| `fastvideo/attention/heterosp/sparse_kernel.py` | Fuse the FP32 LSE merge for split outputs. |
| `fastvideo/attention/ring_attention.py` | Connect cached layouts, runtime options, diagnostic controls, and event timing to the H3 adapter. |
| `fastvideo/models/dits/minimax_h3.py` | Install shared layout state for the transformer blocks at forward entry. |
| `scripts/analysis/heterosp/benchmark_attention.py` | Replay captured Q/K/V through the alternative NCCL schedules and check exact masks and output error. |
| `scripts/analysis/heterosp/profile_forward.py` | Run the real checkpoint, including paired resident-block and denoise-only controls. |
| `scripts/analysis/heterosp/summarize_forward.py` | Summarize per-rank attention stages, weight transfers, and communication phases from the forward logs. |
| `scripts/analysis/heterosp/compare_kv_payloads.py` | Compare grouped BF16 and scaled FP8 payloads and shared-input attention error on real captures. |
| `scripts/analysis/heterosp/summarize_video_demand.py` | Compute byte-weighted offline video KV demand from complete prompt captures. |

The project indexes and runtime guide link the three experiment directories.
Their JSON, CSV, and helper scripts preserve compact measurements, checksums,
and reproducibility details. Large model inputs and traces stay host-local.
[Optimization results](../optimization-results.md) · [Runtime guide](../runtime.md)

## Validation and acceptance

- The final A40 regression run passed 50 HeteroSP, loader, and offload cases. The targeted Triton FP32 output test also passed on the second A40. Repository pre-commit checks passed for the source and experiment files.
- On two A40s, the indexed full-workspace comparison reduced median denoising from 5.414 s to 5.019 s for 10 resident blocks. The shared-input replay and the tested full-checkpoint audio/video outputs matched Indexed Naive. [Native and layout data](../experiments/2026-11-28_native-fine-a40/README.md)
- Existing FP32 Overlap reduced the separate 10-block denoising median from 5.017 s to 4.580 s versus Balanced full KV. Early KV and the early FA2 iteration were faster than Balanced and remained slower than existing Overlap on the same workload. [Schedule comparison](../experiments/2026-11-28_early-kv-a40/README.md#real-resident-block-forward)
- The early single-launch path was exact in its two captured-layer replays. The early all-row FP32 split passed the existing tolerance checks in both replays. The options remain experimental. [Replay and precision data](../experiments/2026-11-28_early-kv-a40/README.md#real-two-gpu-attention-replay)
- The initial two-A40 experiment documents NCCL and random-weight integration validation for the preceding implementation. [Historical integration validation](../experiments/2026-11-28_two-gpu-a40/README.md)

Remaining acceptance items include stable full-model generation speedup,
physical P=4/8 transport, grouped and FP8 NCCL runtime cost, and broader
perceptual evaluation. The recorded demand results are offline calculations
over GPU-captured masks.
