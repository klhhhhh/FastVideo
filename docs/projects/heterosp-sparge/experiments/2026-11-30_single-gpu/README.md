# Single-GPU B0 integration evidence

See the [B0 report](../../reports/sparge-single-gpu.md) for executed commands,
source pin, numerical results and limitations. All inputs are synthetic or
tiny random-weight H3 tensors, not production checkpoint quality evidence.

The `native/`, `reference/`, `tiny-h3/` and `export-replay/` directories retain
configs, environments, output error and timing metrics from the November 30
runs. Source hashes identify the uncommitted implementation measured on top
of `8e4d181f0824270e3671e497f052f0f95712e769`.

`upstream-build-original.log` preserves the failed unmodified build.
`upstream-build-fixed.log` and `upstream-build.patch` record the successful
build after changing only the cassert inclusion flag. `tiny-h3.log` records
the complete tiny H3 control. No third-party kernel source is vendored.

The twelve native synthetic parameter combinations include failing sparse
configurations; those errors remain in the CSV. Passing dense-selection
controls do not establish the B0 sparsity/quality gate. B1 statistics and
combined regression evidence are recorded with the analysis feature.

Archived terminal logs normalize trailing whitespace; compiler messages are unchanged.
