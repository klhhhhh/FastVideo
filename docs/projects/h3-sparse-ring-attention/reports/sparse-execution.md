# Stage 4: Naive H3 VSA Ring

Implementation status: real BF16 Triton kernels pass simulated two/four-rank
parity against the existing single-GPU H3 VSA backend. Real NCCL and production
checkpoint validation remain pending; no performance acceptance is claimed.

## File changes

| File | Rationale and functionality |
| --- | --- |
| `fastvideo/attention/heterosp/sparse.py` | Reconstruct canonical tiles, gather pooled Q/K/V, build the existing exact selector, circulate full KV, restore input ownership, and add the coarse/gate branch |
| `fastvideo/attention/heterosp/sparse_kernel.py` | Fused FP32 online accumulator for arbitrary token IDs, adapted from the repository's vsa-sp-exp prototype; skips entirely unselected chunks |
| `fastvideo/attention/heterosp/executor.py` | Convert accumulator state to FP32 output and natural-log LSE, including empty selected rows |
| `fastvideo/attention/ring_attention.py` | Pure sparse H3 Ring model adapter using the shared phased executor |
| `fastvideo/models/dits/minimax_h3.py` | Dispatch VSA Ring explicitly and disable the incompatible FP4 bypass |
| `tests/local_tests/heterosp/test_sparse_execution.py` | Actual GPU kernel comparison with edge tiles, active gate, split tile ownership and identical per-rank mask hashes |

## Semantics and validation

Rather than summing tile fragments with nondeterministic index_add, reconstruct
complete tiles at canonical owners and call the same `_pool_tiles` reduction
layout as the single-GPU path. Gather only the pooled summaries. This has an
explicit attention-local redistribution cost in the naive baseline, and does
not migrate hidden states. Later fixed tile layouts remove video redistribution.

Run `PYTHONPATH=. python tests/local_tests/heterosp/test_sparse_execution.py`.
The synthetic CUDA fixture includes 27 video tiles plus two partial prefix tiles,
BF16 head dimension 128, sparsity 0.9 and nonzero compression gates. The coarse
branch applies to all original query rows, including prefix rows. Dense-layer
and multi-region semantics reuse the existing mask builder.

Do not interpret single-device simulator timing as Ring latency or overlap.
Per-step real communication profiling, model-layer dumps, PSNR/SSIM and four/eight
GPU acceptance remain required. Compilation and hybrid sparse Ring/Ulysses are
not supported by this adapter.
