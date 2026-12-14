# Explicit extensions

Explicit activation means the user deliberately chooses the `audit` or `performance_comparison`
capability and explicitly selects `<evidence-dir>` outside default user output. Ordinary requests
create no extension evidence. Ordinary words and legacy filenames activate nothing. Extension
evidence has no routing or publication authority.

## Audit

The explicitly activated `audit` extension requires an explicitly selected evidence destination
`<evidence-dir>` outside default user output. Verify-owned `run_audit.py` is the machine producer.
The explicitly selected `<evidence-dir>` is the sole permitted source location for `run_audit.py`;
the three-file workspace and user output are forbidden source locations. Under explicit activation, `run_audit.py` writes snapshots of
`brief.md`, `operator.py`, and
`test_operator.py`, a machine-generated `manifest.json`, and raw per-variant captures only to the
explicitly selected evidence destination `<evidence-dir>/<run-id>/`. Under explicit activation,
Verify-child, never the parent, may write only human `RESULT.md` in the explicitly selected evidence
destination `<evidence-dir>/<run-id>/`.

`run_audit.py` invokes every canonical test through `python -I -B` and captures the actual exit,
raw stdout, and raw stderr. Verify-child returns these results to the parent and never publishes.
Audit never changes the executable verdict or publication authority.

## Performance comparison

The explicitly activated `performance_comparison` extension requires an explicitly selected
evidence destination `<evidence-dir>` outside default user output. The performance contract lives
only in `brief.md`. Verify-owned `benchmark_operator.py` repeats the `BRIEF_SHA256` stale guard.
The explicitly selected `<evidence-dir>` is the sole permitted source location for
`benchmark_operator.py`; the three-file workspace and user output are forbidden source locations. Under explicit activation, `benchmark_operator.py`
writes source snapshots, raw
per-side/per-variant records, a machine-generated `manifest.json` binding brief/test/benchmark
hashes, and `COMPARISON.md` only to the explicitly selected evidence destination
`<evidence-dir>/<comparison-id>/`.

Both sides pass correctness before measurement. Both sides use the same backend and one benchmark
source and contract. Paired separate processes preserve all raw samples and explicit
metric/scope/noise/tie rules. Simulator and NPU evidence is never mixed, converted, aggregated,
or compared. Outcomes are exactly `faster`, `slower`, `tie`, `inconclusive`, or `not_run`, with no
Tune promotion.

One measurement without comparison or a durable-evidence request uses `--measure` and the session
transcript only; the `--measure` invocation does not activate the `performance_comparison`
extension.

## Tune boundary

Tune is a deferred rebase boundary and is not implemented in Patch 3; Patch 3 adds no Tune skill
or Tune acceptance. Future `TUNE.md` is a whitelist of source literal locations/constants. Whole
temp challengers use `brief.md + operator.py + test_operator.py`. Values-only literal edits belong
to Tune; surface/derivation/code changes belong to Implement;
semantics/route/constraints/performance-contract changes belong to Design. Verify retains the
correctness/comparison verdict.
