# B1: rectangular mask capture and offline analysis

## Scope and acceptance

Implement the data and analysis prerequisites for the user's B1 gate. Research
acceptance requires calibrated real H3-base masks, sufficient prompt/step/layer
coverage and layouts satisfying the token-balance constraint. Synthetic masks
and empty-rank examples cannot establish H1, H2 or H3. The output therefore
always retains a pending research status.

## Files and geometry

- `fastvideo/attention/heterosp/sparge/records.py`: rectangular BHQK boolean
  bitmasks, little-endian bit packing, true geometry, self-similarity flags,
  actual head dimension and KV element size, selector/version/parameter
  provenance and SHA-256 integrity over metadata,
  mask and flags. Reject empty rows, invalid dimensions, nonzero tail bits,
  forced-row/column violations, checksum mismatches and duplicate file writes.
- `fastvideo/attention/heterosp/sparge/analysis.py`: true-token work weights,
  per-head/whole-block remote demand, unique per-destination KV bytes, per-rank
  send/receive totals, token balance, modality/head histograms, forced rows and
  columns, and Jaccard utilities.
- `scripts/analysis/heterosp_sparge/analyze.py`: JSON/CSV reports; observed-layer
  step aggregation; cross-prompt, adjacent-step and adjacent-layer stability;
  duplicate and per-layer parameter-consistency checks. Each comparison must
  use matching geometry. Record sampled layers explicitly.
- `tests/local_tests/heterosp_sparge/test_analysis.py`: independent token-by-
  token enumeration checks both 128 x 64 and 64 x 128 masks, partial tails,
  multiple heads/batches, P=1/2/4/8 and empty ranks. Storage checks in
  `test_components.py` exercise
  roundtrip, exclusive writes and corrupted metadata.

The common VSA CSR loader intentionally remains square-only. B records have
an independent schema. On SM 9.0, the pinned upstream uses 64 x 128 blocks;
other tested code paths use 128 x 64. Ownership uses whole 128-token units so
both Q and KV blocks remain unsplit. No artificial padded tokens are counted.
Mixed-modality boundary blocks contribute their true token counts to each
modality; they are not arbitrarily labeled as entirely Text or entirely Video.

The three candidates are Hilbert contiguous ownership, configurable cyclic
ownership-unit intervals, and contiguous ownership after 3-D centroid sorting.
The latter two are explicitly **layout proxies**, not faithful implementations
of SparSP's per-frame intervals or a geometric 3-D tiling method. Those baselines
still require implementation and matching paper configurations before B1/B2
research comparisons. Report `token_imbalance`; exclude infeasible candidates
rather than mistaking block-alignment effects for modality imbalance.

## Metrics and interpretation

QK work is the sum of selected true query-token x key-token pairs across heads
and batches. `rho` is maximum rank work divided by mean work. `rho_step`
aggregates rank work across observed layers before taking the ratio. These
estimates do not grant savings for the online PV filter; compute calibration
belongs in B2. Raw QK sparsity and PV-skipped work are different quantities.

Remote demand is weighted by true KV tokens. Head demand retains the head
axis; whole-block demand unions across heads and charges all heads. Send and
receive totals count each remote `(batch, head, KV block, destination)` once.
They are **estimated KV payload bytes**, excluding summaries, planning, Q moves,
partial output/LSE, padding and protocol overhead. They are not actual NCCL
buffer measurements or a B2 critical-path model.

Communication-heavy ranks are the maximizers of `max(sent, received)`. Compute
and communication maxima are compared as sets so ties cannot create spurious
"different heavy rank" evidence. Stability includes block Jaccard and byte-
weighted remote rank x head x KV Jaccard. Saturated demand can make stability
trivial; inspect demand fractions before interpreting a high Jaccard.

One proposal qualification: saturated KV demand removes the *additional KV*
cost of a Q move at the destination, but Q transfer and O/LSE return still
cost bytes. Keep these costs when eventually testing H1 in B2.

## Executed checks and remaining work

The native synthetic mask at tau=0.9, theta=0, PV threshold=50 was analyzed for
P=4/8 and all three proxies. Outputs are in the experiment index. The sequence
has only three ownership units; these cases deliberately exercise empty ranks
and are not evidence for the proposed rho >= 1.15 gate.

Bitmask integrity, real-token accounting and traffic conservation passed.
The final tiny-model analysis also aggregates two layers and evaluates adjacent-
layer stability. It reads the recorded 64-channel head dimension; an early
analysis had used a 128-channel default and doubled the byte estimate. This
was corrected before final evidence was archived. Legacy masks now require
explicit payload dimensions, and conflicting overrides are rejected.
Sparge's selected rows and forced columns are captured without imposing VSA
prefix rules. Whether real Text/Audio blocks are disproportionately forced
remains an empirical question.

Still pending: calibrated captures of ten real prompts, five for prior fitting
and five held out; actual SparSP-style and geometric baselines; configuration
coverage at 124/243 frames; demand saturation review; calibrated B2 comparison
against independent compute balancing and joint planning. No GPU planner or
new distributed transport/kernel is implemented before those gates.
