---
name: asctile-verify-operator
description: Use when a complete temporary AscTile brief and source-only operator.py candidate require independent executable verification and scoped correctness or measurement classification. An independent Verify context returns suite evidence for the controlling publisher's AC/independence audit and publication after a supported full-suite PASS. Verify never publishes, patches candidate kernels, or treats invalid verification as an implementation defect.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend, tensor residency, device profile, and execution backend are independent brief/execution choices. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Verify Operator

## Overview

Verify is an independent context that did not participate in Implement. It consumes the original
request without Implement reasoning, the complete temporary brief, and the selected execution
contract; it reads candidate internals only after finalizing its test. Acceptance derives from the
request and brief rather than candidate explanations, smoke claims, output, or intermediates.
**OpenCode child sessions are one enforcement option**, not a required topology: equivalent fresh
contexts or human handoff may enforce the same information boundaries.

Implement must not create, edit, read, or run the authoritative test. Verify never edits brief or
candidate, returns the suite/raw results/user AC evidence, completes the route/source audit with its
loaded references, and never publishes. A controlling publisher that authored none of the three
artifacts checks AC coverage, independence, destination baseline, and tested hashes before atomic
publication. If independent Verify or the required audit is unavailable,
**supported publication is forbidden**; only a scoped refusal or explicitly consented
validation-only result is possible.

The session-temp workspace contains exactly three files: `brief.md`, `operator.py`, and
`test_operator.py`. The controlling session creates a unique **collision-safe** run directory
exclusively and never reuses an existing one. Cache, smoke, profiler, capture, and evaluation output
use sibling temp locations.
`<user-output>` is an explicitly selected user destination or the current user-session CWD. Session
temp is never inside `<user-output>`; `<user-output>` is never inside session temp. Use harness
session temp or a disjoint directory under `/tmp`; do not use `<CWD>/.tmp` when the CWD is
`<user-output>`.

Only the parent adds `operator.py` to `<user-output>` after a supported full-suite PASS and the
applicable AC and tool audits. Every outcome that does not reach a successful `os.replace` leaves
existing user files unchanged; post-replace errors follow the actual-hash rule below. Unrelated
files are never removed. A separate explicit user request and destination are required before
`brief.md`, `test_operator.py`, or any written evaluation material leaves session temp.

## Entry preconditions

Require all of the following before judging the candidate:

- original semantics and a complete feasible brief with tensors, variants, output mapping,
  mutation/aliasing, boundaries, deterministic inputs, independent reference, comparison rules,
  requested execution and scope, any explicit measurement contract, and complete user correctness
  AC→variants declarations. Optional compile/correctness-downgrade permissions default to
  `forbidden` when omitted;
- one self-contained source-only `operator.py` with the exact keyword-only boundary, no sibling
  candidate imports, and no runtime dependencies beyond the selected installed environment;
- the user's installed-package/CANN/backend environment and capabilities required by the selected
  execution;
- no missing user-only semantic decision. Missing semantics return a targeted question to the Design
  role without candidate execution or publication.

An unavailable selected backend is `NOT_RUN`, not a candidate defect and not permission for
fallback. An incomplete brief is a Design contract issue. Invalid Verify never becomes evidence
for an Implement edit.

## Route and backend references

Load exactly the brief's route row, the
[independent test recipe](references/harness.md), and the reference for the selected backend:
[simulator](references/simulator.md) or [provisional NPU](references/npu.md). Never substitute
simulator evidence for an NPU request or NPU evidence for a simulator request.

| Route | Route references | Backend references |
|---|---|---|
| `vector` | [references/vector.md](references/vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube` | [references/cube.md](references/cube.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md` |
| `cube_vector` | [references/cube.md](references/cube.md) + [references/cube-vector.md](references/cube-vector.md) + [references/harness.md](references/harness.md) | Only the selected `simulator.md` or `npu.md`; **conditional exception:** load [references/vector.md](references/vector.md) **only when** a selected Vector phase uses a mechanism **not covered** by `cube-vector.md`; record the uncovered mechanism and reason. Do not load the full `vector.md` playbook by default. |

Backend references supply installed preflight, synchronization, residency, output-capture, and
metric mechanics. The independent test recipe owns the candidate boundary, process protocol,
oracle, terminal markers, and measurement timeline.

## Backend selection matrix

Availability means the actual installed runtime, selected device profile, host integration, and
required metric capability pass preflight. Validated means the backend/profile procedure has
accepted evidence for the requested kind of result; availability alone is not validation.

| Request and actual capability | Selection and permitted outcome |
|---|---|
| **Explicit choice: simulator or NPU** | Select only the requested backend with no fallback. An unavailable requested backend produces exit 3/`NOT_RUN` and no substituted result or ticks. |
| No explicit choice; exactly one validated backend is available | Select the validated backend and retain the explicit execution identity. An available-but-unvalidated backend does not satisfy this row. |
| Both validated backends available; correctness scope | Default to simulator. An explicit NPU request still takes precedence. |
| Both validated backends available; performance scope | Default to NPU only when the NPU protocol is validated. Otherwise select simulator with an explicit **simulator-relative limitation**, never an NPU or hardware-performance claim. |
| NPU available but unvalidated | Permit only an explicitly consented validation-only run with exit 5/`VALIDATION_ONLY`. Validation-only evidence is not a supported PASS and does not establish backend support. |
| No explicit backend choice and no validated runtime available | Only when compilation is available and the brief already declares `compile_only_fallback: permitted`, use the explicit compile-only limited outcome; otherwise produce exit 3/`NOT_RUN`. This fallback is never permitted after candidate, test, or measurement failure. |

Compile-only delivery requires the harness's JIT/memory/storage gate, independent route/source
audit, and explicit destination.
Compile-only plans no variant process or marker for zero-launch and never creates a dummy
launch/PASS; all-zero returns `NOT_RUN`/exit 3 with `no_jit_specialization`. Compile-only
establishes no correctness; declared zero-launch correctness criteria still require runtime
correctness evidence.

Print requested/effective backend, profile/architecture, host backend, tensor residency, device ID,
availability, validation status, and limitations to stdout. Simulator and NPU evidence and metrics
are never mixed, converted, aggregated, or compared. NPU `not_run` is never PASS. NPU claims follow
`npu.md`: local accepted evidence is required for the exact installed version/profile/host, and this
repository supplies none. Controlled Python models are not simulator/NPU acceptance.

## Procedure

Perform the gates in order. Verification validity precedes backtracking.

### 1. Establish independent verification before candidate inspection

Independent Verify writes and hashes one stable plain-Python `test_operator.py` before candidate
exposure. The oracle-before-candidate rule derives deterministic inputs, fixed known-answer controls,
negative comparator controls, and the task-specific independent oracle from the original request
and brief. Embed `BRIEF_SHA256`, `REQUESTED_BACKEND`, required variants/scope, and the reviewed user
correctness AC→variants mapping. Runtime uses brief bytes only for the stale-byte check.

Review every oracle case against the brief independently: exact math, semantic outputs/aliases,
shape/dtype/layout, draw order, precision/casts, comparison, special values, determinism, boundaries,
mutable initialization, guards, zero-launch behavior, and user ACs. Candidate values, verdicts,
smoke results, or helpers never supply expected output.

Before execution, bind each variant's expected terminal scope to the brief. In a performance suite,
`not_applicable` measurement expects `scope=correctness` without `--measure`; requested measurement
expects `scope=performance` with `--measure`. Both require correctness. Within a suite, observation
never changes these expectations or substitutes for a requested comparable measurement.

The exact retry contract is [harness.md](references/harness.md) §1. Candidate-only repair preserves
brief/test bytes and reruns the complete frozen suite. Pre-candidate procedure repair is finalized
before exposure. Post-candidate procedural repair requires independent proof of unchanged verdict
semantics and detector coverage. Semantic/brief/scope changes or ownership breaches quarantine the
old suite and require a new independent Verify; no outcomes are mixed.

### 2. Define the route/source audit contract

Apply the **loaded route checklist** to mechanisms selected by the brief. Independent Verify uses
tools to read kernel and host source, compare actual launch/loop structure with the brief, and prove
coverage, legal residency, memory capacity, true extents, mutation semantics, and, for runtime,
numeric outputs. This audit finishes only after all applicable variant gates pass. A numeric PASS
does not erase route substitution, out-of-bounds access, hidden mutation, or disagreement with the
brief.

The candidate has exactly one keyword-only call boundary:

```python
from collections.abc import Mapping
from typing import Any


def launch(
    *,
    inputs: Mapping[str, Any],
    variant: str,
) -> Mapping[str, Any]:
    ...
```

`inputs` includes brief-named runtime values and Verify-supplied `new_output` targets. The return
contains exactly every declared semantic output, including auxiliary and in-place mutations. Every
returned `new_output` is the identical supplied object. Existing in-place/accumulated inputs retain
the supplied storage. Zero-launch outputs retain exact declared empty storage.

Every JIT launch is inside `launch`. The candidate contains no sibling candidate imports,
protocol-facing entrypoint, candidate-owned authoritative measurement, environment mutation,
backend/profile selection, or `asctile.set_platform`. All final implementation values are source
constants, literal tables, or runtime derivations in `operator.py`.

After all applicable variant gates pass, independent Verify finishes the route/source audit and
records `audited_operator_sha256` and `audited_test_sha256` from the bytes actually read; they must
equal the tested hashes. The controlling publisher only checks this completion and identity. Any mismatch
invalidates the suite; Verify never converts its own PASS markers into publication.

### 3. Execute the canonical protocol per variant

Follow [references/harness.md](references/harness.md) and only the selected backend reference:

1. Invoke each required variant in a separate process with the exact isolated CLI, external cache,
   arbitrary CWD, and environment scrub. Run the brief's complete fresh-process repetition plan and
   preserve each process as a distinct raw result. The external caller (Verify-child directly or its
   explicitly activated machine producer) sets and enforces a per-process timeout. Preserve raw
   exit or signal/timeout status, raw stdout, and raw stderr.
   Targeted diagnostics never substitute for the full suite.
2. Run known-answer and negative comparator controls before candidate import. Compute candidate
   SHA256 before import and after candidate activity. Hash `test_operator.py` before every process
   and include `tested_test_sha256` in every controlled terminal marker. The first supported PASS
   marker fixes `tested_operator_sha256` and `tested_test_sha256`; every later supported PASS
   marker/run and the route/source audit must match both tested hashes. Test changes follow the
   harness retry/quarantine contract and discard earlier outcomes for a full rerun. No mixed-suite
   publication is permitted.
3. Generate independent input/reference data, allocate required outputs and guards, snapshot
   mutable storage, and restore every mutable tensor before each launch outside any measured
   interval. The harness owns detector validity, output poison, storage-grouped restore, launch and
   no-access observation, and the unknown-variant control.
4. Invoke only `launch(inputs=inputs, variant=variant)`. For runtime verification, a declared-launch
   variant must produce an observed real launch through the validated observation path; host-only
   output is not runtime correctness. Synchronize with the selected backend, capture every output
   and supported guard, and run complete checks before restoration. Candidate output and
   candidate-reported metrics never supply a verdict.
5. Collect measurement only when explicitly requested and only after correctness passes. Check
   warmup and every measured output before using any sample. Multi-launch metrics never silently
   select the first kernel.
6. In each planned process, for every applicable required user correctness `(AC, variant)`, print
   exactly one `AC_RESULT id=<AC-*> variant=<token> state=<passed|failed>` on test-owned Python
   stdout before the terminal marker. Do not emit placeholder AC states or add AC fields to terminal
   markers.
7. Require exit 0 plus an exact `VERIFY_VARIANT_PASS` with the pre-bound scope for every planned
   variant process. The terminal marker is the last test-owned Python stdout line but need not be
   the last raw simulator stdout line; preserve later runtime trailers as non-authoritative
   diagnostics. A malformed or mismatched marker on the reached terminal reporting path is invalid
   Verify; raw exit 0 without a marker and external abnormal termination follow bounded triage.
   Candidate-printed markers cannot create PASS. Independent Verify returns the complete suite
   without publishing.

### 4. Attribute execution and measurement independently

Use the first validly established failure and preserve raw output:

| Condition | Classification and route |
|---|---|
| Caught candidate import/compile/launch exception | Candidate failure with exit 1 when Verify is valid. Catch candidate `BaseException` only at the candidate boundary; never relabel it as measurement noise. |
| Launch completes but output, mapping, representation, mutation, or supported guard is wrong | Candidate failure with exit 1; preserve the failing repetition and discard performance. |
| Test-owned test, driver, oracle, command, capture, control, or source-binding exception/procedure failure | `INVALID_VERIFY`/exit 2; no implementation backtrack or publication. Apply the harness pre-candidate/procedural/semantic retry boundary. |
| Required backend or environment capability is absent before authoritative execution | Controller `NOT_RUN`/exit 3; no fallback, fabricated marker, or publication. |
| External crash, signal, per-variant timeout, or backend limitation | Begin bounded triage without candidate edits. External/unresolved noncompletion returns controller `NOT_RUN`/exit 3 with raw process status and no fabricated marker. |
| Candidate-caused native crash, forced exit, or signal established by bounded triage and minimal reproduction | Controller-classified candidate failure/exit 1 with raw evidence; no fabricated test-owned marker. |
| Raw exit 0 without an exact marker, including candidate `os._exit(0)` | Never PASS. Triage distinguishes test reporting defect (`INVALID_VERIFY`), candidate-forced exit (candidate failure), and external/unresolved noncompletion (controller `NOT_RUN`). |
| Reached terminal reporting with a malformed/mismatched marker | `INVALID_VERIFY`/exit 2; raw zero exit alone is not proof of normal completion. |
| Verify-owned metric collector fails after independent correctness | Measurement failed; retain independently established correctness. A noncanonical collector procedure is invalid verification. |
| Required measurement capability is absent after correctness | Measurement unavailable; correctness remains independent. Apply scope rules rather than changing candidate code. |
| Valid samples fail the brief's noise/dispersion/reproducibility rule | Measurement inconclusive, not a candidate defect. Preserve correctness and every raw sample. |

Correctness never depends on measurement. No performance measurement occurs without an explicit
request. Simulator ticks are not hardware latency, and NPU task time is not automatically
whole-application wall time. Controller classifications preserve raw status and never fabricate a
test-owned marker.

### 5. Apply terminal scope rules

| Requested/authorized scope | Supported completion | Unsuccessful measurement or limited evidence |
|---|---|---|
| `compile_only` | Every required nonempty specialization passes the harness's JIT/memory/storage gate and exits 0 with `VERIFY_VARIANT_PASS scope=compile_only`; independent Verify completes the route/source audit and an explicit destination is required. No runtime correctness claim. | Candidate compile exception is exit 1; unavailable compilation is exit 3. All-zero is `NOT_RUN`/exit 3 with `no_jit_specialization`. |
| `correctness` | Every required variant passes compile/execution/correctness and the independent Verify route/source audit at one tested hash. Measurement is not required. | Candidate failure, invalid Verify, and unavailable/external incomplete execution use existing exits 1, 2, and 3 respectively. |
| `performance` | Correctness PASS for every variant, **at least one measured variant**, and comparable evidence for every requested measurement under the exact **Performance contract**, followed by pre-bound exit-0 markers and audits. | Exit 4/`MEASUREMENT_UNSATISFIED` never publishes directly. Without prior `correctness_only_after_unsatisfied_measurement: permitted`, mandatory performance cannot downgrade to correctness. |
| `validation_only` | Explicit limited evidence uses exit 5/`VALIDATION_ONLY`; never a supported PASS. | Never authoritative performance, never ordinary publication, and never protocol acceptance. |

Only an otherwise successful correctness suite reaches the parent's [harness §7](references/harness.md)
AC audit of every planned raw process and brief-required repetition. Compile-only and performance
use their separate compilation and **Performance contract** gates, not additional AC scopes.

When the brief declares `correctness_only_after_unsatisfied_measurement: permitted` before execution,
publication after unsatisfied performance requires a separate fresh full correctness-scope suite
with exit 0 and exact `VERIFY_VARIANT_PASS scope=correctness` markers for every variant, followed by
the required AC and route/source audits at one tested hash. The field defaults to `forbidden`; exit
4 never publishes directly and never triggers candidate repair.

### 6. Backtrack through the controlling episode without weakening the oracle

The exact test repair/quarantine rules are in [harness.md](references/harness.md) §1.

| Verify condition | Next owner and permitted change |
|---|---|
| Valid local candidate or route-substitution defect | Implement changes only temp `operator.py`; brief/test remain byte-identical and the full frozen suite is rerun. |
| Pre-candidate or post-candidate procedural Verify defect | Apply the harness finalization or independent semantics-diff rule, discard earlier outcomes, and rerun the full suite. |
| Semantic test/brief/scope change or ownership breach | Quarantine the old suite. Structural brief defects return to Design; a new independent Verify derives expectations from request/current brief before candidate exposure. |
| External crash/signal/timeout/backend limitation | Perform bounded triage without speculative candidate edits; use the process-attribution table above. |
| Retryable measurement limitation | Repeat only measurement under the brief's explicit policy with byte-identical candidate/test/brief; established correctness is retained. |
| Episode cap exhausted | Stop edits and return the reason plus raw output to the controlling publisher. |

The **controlling logical episode** owns at most two failed same-signature local hypotheses, two
structural reissues, and two uncertain reductions. Any child receives the remaining budget; a new
child never resets it. No persistent counter, status, resume, recovery, or handoff artifact is
created.

## Parent-side AC audit and publication

This section is the single complete publication protocol; README contains only a summary and link.
Independent Verify returns artifacts/results and never publishes. The controlling parent/publisher
authors no brief, candidate, or test and makes only the authorized atomic user-output write.

Before work, record the **destination baseline**: whether `<user-output>/operator.py` exists and, if
so, its bytes/hash and mode. Use a unique **collision-safe** run directory created exclusively and
never reused. Publication then requires:

1. Every planned variant process/repetition has a final exit-0, exact pre-bound PASS outcome at one
   tested operator/test hash pair; harness §1 governs any measurement-only retry replacement.
2. Correctness/performance satisfies the harness's per-process AC coverage and complete repetition
   audit. **Compile-only has no correctness AC requirement** and instead passes its real nonempty
   compilation gate.
3. Independent Verify completed route/source audit with loaded references and matching audited and
   tested hashes.
4. Independent verification and required audit are available. Tool-call review is **supporting evidence**,
   not a system-level proof of absent arbitrary writes; the destination baseline is the
   authoritative target check. An absent destination remains absent, an authorized existing one
   retains baseline bytes/mode, and any detected change blocks publication. Existing destinations
   need separate overwrite permission.
5. Immediately before publication, the publisher rehashes candidate/test and requires the tested
   bytes. It writes a hidden exclusive sibling temporary file, verifies its hash, applies normal
   **umask** semantics for a new destination or preserves the existing destination's mode, and uses
   **one atomic `os.replace`**. It then hashes the actual destination and requires equality with the
   tested candidate.

Every **pre-replace** error removes the sibling temporary file when present and preserves the old
destination byte-identical. After a successful replace, any **post-replace** verification/reporting
error reports the actual destination hash and error without rollback or a promise to restore old
bytes. Create no auxiliary publication, status, recovery, receipt, or post-publication producer
record. The ordinary response states scoped outcome, commands, raw results, tested hash,
limitations, and actual post-replace destination hash when applicable.

Candidate failure, targeted question, `INVALID_VERIFY`, `NOT_RUN`, `VALIDATION_ONLY`, mandatory
`MEASUREMENT_UNSATISFIED`, missing overwrite permission, changed destination, detected child write,
and every unsupported scope never publish. No additional user file is created by default.

## Explicit extensions

Only an explicit user choice of `audit` or `performance_comparison`, together with an explicitly
selected `<evidence-dir>` outside default user output, permits loading
[profiles.md](references/profiles.md). Ordinary requests never load `profiles.md` and create no
extension evidence. Extension output never changes the executable verdict, tested-hash binding,
or publication gate.

## Hard boundaries

- No candidate or brief edits, no pytest/conftest/checkout dependency, no package installation,
  and no CANN modification.
- Correctness uses the request/brief-derived independent oracle, never candidate or smoke
  self-report.
- Verification validity comes before any backtrack; invalid verification changes no candidate
  code.
- Explicit backend selection is never substituted; unavailable NPU and NPU `not_run` are never
  PASS, and unvalidated NPU evidence is validation-only.
- Final PASS requires every planned variant process, applicable declared AC coverage, and
  independent Verify's completed route/source audit at one `tested_operator_sha256` and one
  `tested_test_sha256`.
- Only a supported full-suite PASS plus the controlling publisher's AC/independence audits can start
  publication. Verify never publishes, and only `operator.py` is published by default.
