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

## Current records

| Functionality | Status | Report | Commit |
| --- | --- | --- | --- |
| H3 baseline measurements and per-layer profiling | Existing uncommitted implementation; stage assignment awaits the new design; full baseline acceptance pending | [Implementation record](reports/baseline-instrumentation.md) | Not committed |

This inventory does not imply that any stage of the upcoming design is complete.

## Hardware acceptance

This host exposes one GB10. Real four/eight-GPU measurements and full-checkpoint
validation remain pending unless separately recorded. Simulator timings are never
reported as distributed performance. No stage is research-accepted solely because
its implementation tests pass.
