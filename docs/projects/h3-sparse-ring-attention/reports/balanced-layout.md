# Balanced ownership and prefix execution (stage 5)

## Implementation

- `fastvideo/attention/heterosp/layout.py`: partition whole video tiles by true
  token count, distribute prefix tokens, select hidden states, RoPE, AdaLN and
  timestep indices by identical global IDs. The ownership remains fixed for
  every transformer block. Local arrays retain packed-ID order; tile assembly
  inside attention supplies the native padded tile reduction order.
- `heterosp/balanced.py`: replicate prefix QKV, compute prefix queries against
  disjoint canonical KV shards, return FP32 output/LSE, merge exactly once per
  shard; video queries consume replicated prefix KV and a full video-only Ring.
- `heterosp/sparse.py`: preserve canonical pooling, selector and coarse/gate
  while choosing naive or balanced fine attention.
- `configs/models/dits/minimax_h3.py`: serialized experimental `heterosp` options.
- `models/dits/minimax_h3.py`: select fixed ownership once at the DiT entrance,
  restore contiguous shards before output normalization. Entry selection uses
  the already replicated packed input, avoiding an unnecessary extra exchange.
- `attention/ring_attention.py`: carry fixed ownership and variant into the
  same executor used by simulation; existing defaults retain naive Ring.
- `tests/local_tests/heterosp/test_sparse_execution.py`: extend native BF16 CUDA
  comparisons to balanced 2/4/8 simulated ranks, nonzero gates, edge tiles and
  aligned token metadata. This includes canonical prefix tiles split across
  hidden-state owners.

## Validation and analysis

Executed `python -m unittest discover -s tests/local_tests/heterosp -p
 test_sparse_execution.py -v`: PASS, one parameterized test, five configurations
 on this GB10. Native VSA output tolerance: atol 0.032, rtol 0.02; rank mask hashes
 agree, aggregate transmitted and received payloads agree. Pre-commit checks
 are run on changed files before committing.

This proves component correctness, not full-model parity or distributed speed.
Full-checkpoint per-layer errors, video PSNR/SSIM, four/eight-GPU NCCL timings,
load ratio and memory measurements remain pending. The tile partition is a
provisional contiguous baseline until real held-out placement analysis chooses
its replacement; no assertion of optimal layout is made.
