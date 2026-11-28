# Stage 2.5: Deterministic Planner Prototype

Implementation tests pass; real-QKV replay and cost calibration are pending.
The prototype does not satisfy the research acceptance thresholds without those measurements.

## File changes

| File | Rationale and functionality |
| --- | --- |
| `fastvideo/attention/heterosp/planner.py` | Separate immutable token ownership from per-head/query/KV attention work; model token compute, attention pairs, remote payload, exposed communication and planning cost |
| `scripts/analysis/heterosp/plan_mask.py` | Compare modality-static, prior-static, global and incremental modes on captured masks with explicit cost coefficients |
| `scripts/analysis/heterosp/analyze_masks.py` | Save actual all-head union priors separately from per-head marginals; the union probability cannot be reconstructed by taking their maximum |
| `tests/local_tests/heterosp/test_planner.py` | Preserve exact dependencies, deterministic rank agreement, prefix split-KV assignment, and non-worsening cost checks |

## Algorithm and constraints

Each selected edge has exactly one worker. Prefix queries default to split-KV;
video queries default to their token owner. A speculative push adds traffic but
never adds or removes attention edges. Greedy candidates move a query's attention
over a remote owner's KV to that owner, or redirect hot-source KV through a
consumer with a first-hop copy. Every candidate is re-evaluated globally,
including Q, FP32 partial output/LSE, and relay payload. Reject candidates that
fail to reduce the modeled critical path after correction cost.

Global search and incremental search share the same evaluator. Incremental search
starts around the slowest compute/communication rank and hottest sender. The
candidate and correction budgets are deterministic counts: wall-clock cutoffs
would let different ranks choose different plans. Actual CPU plan_ms is measured
for reporting, while decision coefficients are identical on all ranks.

## Validation

Run `PYTHONPATH=. python tests/local_tests/heterosp/test_planner.py`.
Tests use synthetic masks, not a calibrated production workload. No claim is made
that cost prediction is within 15%, or that incremental planning is within 5% of
full dynamic planning. Threshold fitting, geometric/co-access candidate selection,
and real-kernel replay must be evaluated against captured calibration data.
The CPU prototype is not a GPU planner and cannot be described as stream-overlapped
planning. These limitations remain explicit before integration.

## Integration follow-up

Stage 8 adds captured-QKV replay, offline geometric/co-access layout selection,
weighted-cover static work seeding, threshold fitting and full execution hooks.
See [joint placement](joint-placement.md). Production cost calibration and
research performance thresholds remain pending.
