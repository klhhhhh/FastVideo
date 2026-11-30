# HeteroSP on SpargeAttention

Version B follows the supplied November 30 proposal. Every major feature needs
a report with scope, changed files, commands, evidence and limitations. Keep
code comments and development records in English.

## B0: single-GPU integration

The optional upstream CDF selector, video-only Hilbert ordering, H3 attention
adapter, QKV/mask capture, native replay and per-layer calibration are
implemented. See the [B0 implementation report](reports/sparge-single-gpu.md)
and [single-GPU evidence](experiments/2026-11-30_single-gpu/README.md).

Run from the repository root after installing the pinned optional package
as described in the report:

```bash
/home/kun/.venv/bin/python -m unittest discover -s tests/local_tests/heterosp_sparge -v
/home/kun/.venv/bin/python scripts/analysis/heterosp_sparge/replay.py \
  --execution native --output runs/2026-11-30_B_B0_smoke
```

Use independent run directories with config, environment, prompts/seeds,
metrics, masks and notes. Warm up and repeat timings at least three times.
Keep large tensor/video artifacts outside Git. Real H3-base calibration and
full-model quality acceptance remain pending.

## Next gates

B1 must establish real workload imbalance and unsaturated remote demand. B2
must validate coupled placement using calibrated compute costs. New
distributed Sparge kernels and GPU planners wait for both gates. Existing
shared VSA planners, transports and model code remain unchanged.
