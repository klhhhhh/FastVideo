# H3 Sparse Ring Attention Development Records

This directory records implementation decisions, per-file change rationale,
validation evidence, and experiment analysis. Development follows the supplied HeteroSP implementation plan (November 4, 2026)
and English design details (October 29, 2026). Stage commits record implementation
progress separately from hardware-dependent research acceptance.

Use English for all project documentation, development records, code comments,
and docstrings. Name source files, tests, and scripts by functionality; reserve
stage numbers for the development plan and report index.

## Development and commit workflow

1. Before starting a stage, record its design source, goals, scope, dependencies,
   and acceptance criteria.
2. Maintain a separate implementation report for each stage. List every added,
   modified, deleted, or renamed file and explain why it changed and what
   functionality the change implements.
3. Record commands actually executed, environments, parameters, results, and
   artifact locations. Distinguish historical results, new measurements, and
   model estimates.
4. Once implementation, documentation, and required validation are complete,
   create a separate commit for each stage. Do not combine multiple stages.
5. Mark stages that have not met acceptance criteria as incomplete. Missing
   hardware or weights do not constitute successful validation.
6. Stage names may appear in commit subjects; source files remain named by functionality. Include
   `Stage-Report: docs/projects/h3-sparse-ring-attention/reports/<feature>.md`
   in the commit body. Commit the report with the implementation; use
   `git log -- <report-path>` to locate the corresponding commit rather than
   embedding a commit's own not-yet-generated hash in its report.
7. Record follow-up fixes with their stage association and rationale. Preserve
   failed results rather than rewriting history to conceal them.

## Directory layout

- `reports/`: one implementation report per stage, named by functionality.
- `experiments/`: configurations, lightweight results, and analysis, with a
  separate subdirectory for each run.
- `templates/`: implementation report and experiment record templates.

Reports link to their experiments, and experiment records link back to reports.
Keep weights, videos, large masks, and profiler traces outside Git. Record their
locations, sizes, checksums, and access scope. Retain lightweight result tables
needed to support the analysis in Git, rather than conclusions alone.

## Implementation index

The branch contains separate implementation commits through stage 8. All stages
remain pending research acceptance where full-checkpoint or multi-GPU evidence
is required. See the [runtime guide](runtime.md) for commands and limitations.

| Stage | Implemented functionality | Report |
| --- | --- | --- |
| 0 | Baseline runner, profiling, communication benchmarks and cost summaries | [Baseline instrumentation](reports/baseline-instrumentation.md) |
| 1 | Exact executed masks, CSR capture, selected QKV dumps | [Mask capture](reports/mask-capture.md) |
| 2 | True-token partitions, demand/prior analysis, weighted cover | [Offline demand](reports/offline-demand.md) |
| 2.5 | Deterministic cost-based planner comparisons | [Planner prototype](reports/planner-prototype.md) |
| 3 | Shared phased simulator/NCCL transport and dense H3 Ring | [Dense execution](reports/dense-execution.md) |
| 4 | Canonical pooling and native-selector sparse H3 Ring | [Sparse execution](reports/sparse-execution.md) |
| 5 | Fixed ownership and prefix split-KV | [Balanced layout](reports/balanced-layout.md) |
| 6 | Selective lockstep/direct P2P/all-to-allv | [Selective transport](reports/selective-transport.md) |
| 7 | Deferred projection, CUDA communication stream and bounded pipeline | [Overlap scheduling](reports/overlap-scheduling.md) |
| 8 | Offline fitting, static/online work placement, prior repair, Q/partial/relay execution | [Joint placement](reports/joint-placement.md) |

Use `git log --oneline -- <report>` to locate each stage commit. Source and test
names describe functionality; stage names are restricted to planning/commit
records. Later reports explicitly identify follow-up fixes to earlier stages.

The A40 follow-ups are recorded in [pageable checkpoint capture](reports/pageable-checkpoint-capture.md)
and [indexed Ring optimization](reports/indexed-ring-optimization.md).

## Hardware acceptance

The initial component validation used one GB10. A later [two-A40 run](experiments/2026-11-28_two-gpu-a40/README.md)
validated real NCCL transport and H3 output parity on synthetic inputs. The
[optimization results](optimization-results.md) collect trained-checkpoint
evidence from two A40s, including real denoising, attention replay, generation
quality controls, and offline demand. Real four/eight-GPU transport and
full-model residency measurements remain pending. Simulator timings are never
reported as distributed performance. No stage is research-accepted solely
because its implementation tests pass.
