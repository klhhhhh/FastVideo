# Native-kernel component validation

Date: November 28, 2026. Host: one NVIDIA GB10; PyTorch 2.12 CUDA 13.
Input: seeded random BF16 Q/K/V and nonzero gates, 1 batch, 2 heads,
head width 128, prefix segments of 7 and 13 tokens and a 9 x 12 x 12 video
region. The geometry has partial tiles and 27 video tiles. These inputs are
not captured production trajectories. Additional tests exercise tiny empty-rank
layouts, real captured synthetic QKV, forced Q moves, KV relays and wrong priors.

## Commands and results

```bash
python scripts/analysis/heterosp/validate_attention.py --output /tmp/h3-checks
```

`tests.txt`: 22 tests PASS. `attention.json`: raw numerical errors and payload
counts. `environment.json`: environment, pre-commit HEAD/worktree and content
hashes of the tested core source. Tests were run before the stage 8 commit;
the source hashes identify the implementation precisely.

| Simulated ranks | Variant | Max absolute error | Relative L2 error | Total sent bytes |
| --- | --- | --- | --- | --- |
| 2 | naive | 0.00390625 | 0.001946 | 2,096,128 |
| 4 | naive | 0.00390625 | 0.002031 | 5,698,560 |
| 2 | balanced | 0.00390625 | 0.001995 | 1,485,984 |
| 4 | balanced | 0.00390625 | 0.002029 | 4,431,328 |
| 8 | balanced | 0.00390625 | 0.002053 | 10,307,680 |
| 4 | lockstep | 0.00390625 | 0.001997 | 3,055,072 |
| 4 | direct | 0.00390625 | 0.001997 | 3,055,072 |
| 4 | alltoallv | 0.00390625 | 0.001997 | 3,055,072 |
| 8 | direct | 0.00781250 | 0.001992 | 4,196,448 |
| 4 | overlap | 0.00390625 | 0.001997 | 3,055,072 |
| 8 | overlap | 0.00781250 | 0.001992 | 4,196,448 |
| 4 | planned | 0.00390625 | 0.001723 | 3,055,072 |

Every rank agrees on the selected mask hash. Four-rank lockstep, direct,
all-to-allv and overlap carry identical selected payloads. Relative to balanced
full Ring, selected traffic is approximately 31% smaller at four ranks and
59% smaller at eight ranks on this fixture. These counts include prefix,
summary, tile-assembly and attention-output restoration traffic.

The forced placement test independently verifies predicted vs executed Q/KV,
relay and FP32 partial-return bytes. The native VSA planned path additionally
checks complete per-rank payload accounting, including fixed layout overhead.
The wrong-prior test verifies identical outputs for all-miss and all-push priors.

## Interpretation and boundaries

All timings in `tests.txt` are test-run durations, not distributed attention
latency. Simulation drives real CUDA kernels sequentially on one device.
The one-rank NCCL check validates stream/driver initialization only. No peer
bandwidth, four/eight-GPU progress, overlap or speedup is established here.
The real FA2 test compares a four-shard simulation against SDPA on the GB10.

The 2-head union is materially different from the production 56-head union;
these payload savings cannot be extrapolated to production. Full-model videos,
PSNR/SSIM, calibrated coefficients and end-to-end measurements remain pending.
See the [stage 8 report](../../reports/joint-placement.md) for implementation
limits and [runtime guide](../../runtime.md) for hardware reproduction.
