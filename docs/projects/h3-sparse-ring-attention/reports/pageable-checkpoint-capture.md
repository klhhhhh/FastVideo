# Pageable checkpoint loading and FastH3 mask capture

This follow-up supports the stage 1 mask capture on discrete GPUs. It makes the
pageable CPU setting reach the layerwise offload hooks and scopes recording to
the executor thread that runs the model. The goal is to capture a complete
trained-checkpoint trajectory under the host and device memory budgets.

## Per-file changes

| File | Change |
| --- | --- |
| `fastvideo/hooks/layerwise_offload.py` | Add a pageable storage path to the layerwise hook. Pinning remains enabled by default for existing callers. |
| `fastvideo/models/loader/component_loader.py` | Pass the configured CPU pinning policy to the transformer hook. |
| `fastvideo/models/loader/fsdp_load.py` | Stage checkpoint tensors on CPU for CPU-resident loading. |
| `scripts/analysis/heterosp/capture_masks.py` | Accept explicit canvas and frame settings, support sequential layerwise loading, and open the recorder inside the forward thread. Validate that all 200 step/layer masks were written. |

## Validation

The trained FastH3 four-step checkpoint completed mask capture on one A40 at
896 × 512 and 1344 × 768, both at 124 frames. Each run produced 200 masks.
The capture command used `--layerwise-offload`, which selects sequential
component loading and pageable storage. Both the small and large capture
completed video generation. These runs establish capture completeness on the
experiment host. Pageable transfer cost is measured separately from attention.

The pre-commit validation run passed the layerwise offload, FSDP loader, and
FastH3 encoding offload regressions on A40 alongside the HeteroSP suite.

The existing [mask capture guide](mask-capture.md) describes the capture schema
and checks. The original capture datasets remain host-local.
