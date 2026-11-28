# Stage 2: Offline Demand and Prior Analysis

## Implementation

| File | Rationale and functionality |
| --- | --- |
| `fastvideo/attention/heterosp/placement.py` | Explicit true-token geometry and whole-tile geometric partitions |
| `fastvideo/attention/heterosp/analysis.py` | Deduplicated rank/head demand, all-head traffic, Ring-step imbalance, byte-weighted prior metrics, Jaccard, and exact weighted bipartite cover |
| `scripts/analysis/heterosp/analyze_masks.py` | Capture reader, explicit train/held-out split, per-step/layer rank/node priors, metrics/stability/optional-cover CSV exports |
| `tests/local_tests/heterosp/test_planning.py` | Exhaustive small weighted-cover oracle, byte accounting, union semantics, partial-tile ownership |

## Validation and interpretation

Run `PYTHONPATH=. python tests/local_tests/heterosp/test_planning.py`.
No production capture is available on this host, so no locality, prior quality,
partition winner, or go/no-go conclusion is reported. Full production sensitivity
and supplementary-selector experiments remain pending.

Whole tiles cannot always yield exactly equal token counts. The implementation
uses cumulative real-token boundaries and reports actual placement; it does not
claim mathematical equality. Prefix split-KV and token-level prefix distribution
are execution-stage responsibilities.

Cover CSV contains pairwise communication optima, not global accepted plans.
Q weights include Q, FP32 returned output and FP32 LSE. A global cost check and
rollback are required before applying cover moves. Query-pair tables are not
retained for all layers; rank/node tables are saved per layer. The initial
stability export compares successive available layer records and names both
coordinates, rather than labelling all transitions adjacent steps.
