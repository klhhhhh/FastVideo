# Stage 3: Phase-Driven Dense H3 Ring

Implementation status: small synthetic simulator tests pass; real NCCL and full
checkpoint parity remain pending on four/eight GPUs.

## File changes

| File | Rationale and functionality |
| --- | --- |
| `fastvideo/attention/heterosp/transport.py` | Common Exchange/TensorSpec contracts; phase-ordered single-process simulation and NCCL driver, actual buffer-byte counters |
| `fastvideo/attention/heterosp/executor.py` | Uneven dense Ring program, partial output/LSE merge, empty-shard handling, FA2 and portable reference kernels |
| `fastvideo/attention/ring_attention.py` | H3 pure-Ring adapter strips packed padding and drives the same program using NCCL and FA2 |
| `fastvideo/models/dits/minimax_h3.py` | Select the adapter for pure dense Ring, validate heads against Ulysses subgroup size, reject regional compile for eager P2P |
| `tests/local_tests/heterosp/test_transport.py` | Simulated two/four-rank uneven parity and mismatched transfer rejection |

## Interface evidence

H3 already shards hidden states, RoPE, AdaLN and timestep indices together and
restores outputs with gather/unpad. Its partial RoPE runs before the delegate.
The new adapter therefore receives rotated Q/K and rejects an extra RoPE input.
The existing generic dense Ring and hybrid implementations remain available.

## Validation

`PYTHONPATH=. python tests/local_tests/heterosp/test_transport.py` compares the
portable phase executor against independent full SDPA on uneven shards. This
checks ownership/merge logic, not the installed FA2 kernel or real NCCL ordering.
The simulator runs all ranks up to each exchange before copying buffers; it does
not use multiple NCCL ranks on one GPU or Gloo GPU transport.

Production checkpoint dense-backend guards are not bypassed. If a checkpoint
requires trained VSA gates, use a supported dense model/component parity harness;
do not disable its safety checks to obtain a full-model reference. Per-layer
checkpoint outputs and final video PSNR/SSIM are not yet available.
