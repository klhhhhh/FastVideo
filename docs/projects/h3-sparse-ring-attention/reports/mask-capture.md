# Stage 1: Exact Mask Capture

Implementation status: capture tooling implemented; production data collection pending.

## Interface evidence

The existing H3 backend builds the final mask after pooled scoring and applies
forced-dense overrides before the fine kernel. The hook records that final mask;
it does not invoke the dense diagnostic probe or change top-K tie handling.
Coarse attention uses all pooled values and an additive learned gate, including
prefix queries. The single-GPU algorithm is unchanged.

## File changes

| File | Rationale and functionality |
| --- | --- |
| `fastvideo/attention/heterosp/capture.py` | Context-local opt-in recorder, full-mask CSR including variable row counts, compact video top-K when applicable, duplicate rejection, checksums, optional QKV dumps |
| `fastvideo/attention/heterosp/__init__.py` | Package boundary for the new implementation |
| `fastvideo/attention/backends/video_sparse_attn_h3.py` | Retain packed geometry descriptors and invoke the recorder after the executed mask is finalized |
| `scripts/analysis/heterosp/capture_masks.py` | Single-process, single-GPU real sparse-trajectory capture with explicit kernel settings and 200-record completeness check |
| `tests/local_tests/heterosp/test_capture.py` | CSR round-trip, variable rows, dense prefix rules, and overwrite protection |

## Validation and limitations

Run `PYTHONPATH=. python tests/local_tests/heterosp/test_capture.py`.
Tests use synthetic masks and exercise serialization, not production inference.
The runner requires prompt JSON objects with prompt_id, prompt and seed. Use
separate records/directories for alternate seeds. Compilation is disabled for
capture; each prompt must contain all four forwards and fifty layers.

Production 660-tile geometry, held-out prompt priors, reference-video captures and
SpargeAttention quality/mask collection remain unmeasured. The CSR format supports
variable counts but is not an implementation of the SpargeAttention selector.
No production mask or quality result is claimed by this commit.
