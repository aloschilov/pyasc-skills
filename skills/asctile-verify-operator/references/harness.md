# Verify reference: independent executable test recipe

This recipe defines the one Verify-owned plain-Python test, independent oracle, isolated process
protocol, candidate capture, output and launch controls, terminal markers, and measurement
timeline. Backend references supply only installed synchronization, residency, output-capture, and
metric mechanics. The test contains no IR, MLIR, or AscendC debugging workflow.

## 1. Stable test ownership and oracle-before-candidate

An independent Verify context alone writes one stable `test_operator.py` at
`<session-temp>/pyasc/<run-id>/test_operator.py` before **candidate exposure**: the first candidate
source read, import, or execution. Implement must not create, edit, read, or run that test. The
original request and complete human brief, without Implement reasoning, define deterministic inputs,
known-answer vectors, comparison rules, and the task-specific independent oracle. Verify finalizes
and hashes the test before candidate exposure; generic driver mechanics and the task-specific oracle
live in that file.

The oracle-before-candidate rule prohibits expected values derived from candidate output, candidate
helpers/constants, printed self-PASS, smoke observations, or implementation intermediates. Review
every oracle case against each user AC independently. Retry preserves that boundary:

- Before candidate exposure, a test/command/environment/procedure defect may be corrected; discard
  earlier outcomes, finalize and hash the corrected test, and run the full suite.
- After candidate exposure, an external condition rerun keeps candidate, brief, and test bytes
  unchanged and repeats the full suite. A **candidate-only repair** likewise keeps brief/test
  byte-identical and reruns the frozen test; no adoption ceremony is needed.
- A **procedural test repair** after candidate exposure is limited to driver plumbing. An independent
  role must verify that inputs, oracle, comparator, AC/variant selection, **verdict semantics**, and
  detector coverage are unchanged; then rehash the test and rerun the full suite.
- Any change to those semantic aspects, brief/scope, or an ownership breach requires **quarantine**
  and a new independent suite. Remove the old test from the active workspace, preserve old bytes and
  outcomes only as non-authoritative evidence, and never mix variants or publication across suites.
  The new Verify derives expectations from the original request and current brief, not prior
  expected values. A brief change first returns to Design.

Unchanged semantics never justify changing expected output to match a candidate. A brief-authorized
measurement-only retry keeps candidate/test/brief byte-identical and stays in the same otherwise
valid suite without adding a planned correctness process. Success supplies a replacement exit-0
pre-bound performance outcome for only that process's unresolved measurement; retain original
correctness/AC evidence and raw history. It cannot repair candidate, AC, or Verify failures.
No persistent quarantine/state artifact is created.

Embed the following creation-time constants directly in `test_operator.py`:

- `BRIEF_SHA256`: SHA256 of the complete `brief.md` bytes;
- `REQUESTED_BACKEND`: exactly the brief-selected execution backend;
- every required variant, its expected terminal scope, and explicit measurement term;
- the reviewed user correctness AC→variants mapping as creation-time test data, without adding
  marker fields or requiring a second serialized brief contract.

Runtime hashes `brief.md` and compares the digest with `BRIEF_SHA256`. A mismatch is
`INVALID_VERIFY`. Runtime does not parse Markdown as serialized data; executable cases already
encode the reviewed request/brief semantics.

Establish fixed known-answer oracle vectors and negative comparator controls before the first
candidate import in every suite; after candidate exposure, any test change follows the retry and
quarantine rule above. Known-answer expectations are literal values derived from request/brief math.
Negative controls must prove rejection of wrong values, wrong dtype, wrong shape, missing outputs,
special-value mismatches, and changed guards as applicable. Passing
controls do not replace independent brief-to-oracle review.

No auxiliary per-invocation verifier sources, persistent evidence indexes, lifecycle pointers, or
default outcome documents are created. Default hashes and environment facts go to stdout rather
than structured evidence files. A single requested measurement without comparison or a
durable-evidence request uses `--measure` and the session transcript only. The `--measure`
invocation does not activate an evidence extension or create structured evidence. Cache, smoke,
profiler, capture, and evaluation output remain in sibling temp locations outside the three-file
workspace.

## 2. Installed imports and execution facts

Probe the actual installed package before relying on an API. Canonical installed imports are:

```python
from asc.experimental import asctile
from asc.lib import runtime as rt
from asc.runtime.config import platform_to_arch
from asc.runtime.launcher import Launcher, get_platform_info
```

Use `asctile.Backend`, `asctile.Platform`, and `asctile.set_platform` for execution selection.
`platform_to_arch` derives compilation architecture from the selected profile. Probe additional
installed profiling, synchronization, residency-transfer, or protocol imports from the same
installation. No package installation or CANN modification is part of verification.

Treat execution backend, device profile, host backend, tensor residency, and nullable device ID as
independent facts. Import a host backend only when selected by the brief. Torch is not a universal
activation condition; `torch_npu` is probed only when the selected installed NPU host integration
requires `torch_npu`.

Before candidate import, print Python/interpreter, installed distribution/module paths, host
backend, CANN/runtime/backend versions, compiler/linker, requested/effective execution facts,
active-profile capacities, actual CWD, and cache location/cold-or-warm state to stdout. Print the
complete environment-scrub decisions and relevant effective environment facts to stdout. Identity
excludes CWD, cache path, PID, timestamps, and run IDs. Do not turn default stdout facts into a
second verdict channel.

## 3. Exact candidate boundary

The test imports and calls exactly:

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

`inputs` contains brief-named runtime tensors/scalars plus test-supplied `new_output` targets.
`variant` is required even for one variant. The returned mapping contains exactly every declared
semantic output, including auxiliary, mutated, accumulated, and in-place outputs. Every returned
`new_output` is the identical supplied tensor; replacement is a candidate contract failure.
Existing in-place/accumulated inputs retain supplied storage. Multi-kernel, multi-launch,
multi-output, in-place/accumulate, and zero-launch implementations use the same boundary.

Every JIT launch occurs only inside `launch`. The test never reaches around the public boundary to
invoke a kernel. A zero-launch branch returns required outputs before positive-grid derivation or
tensor storage access. An unknown variant raises `ValueError` before any JIT launch and before any
tensor storage access. Candidate code contains no protocol-facing `main`, CLI, input generator,
oracle, measurement loop, sibling candidate import, environment mutation, backend/profile
selection, or `asctile.set_platform`.

The ordinary call has exactly two keyword arguments:

```python
result = candidate.launch(inputs=inputs, variant=variant)
```

## 4. Unique import and fd-level candidate output isolation

Compute `operator_sha256` from `operator.py` before import. Import with
`importlib.util.spec_from_file_location` and `module_from_spec` under exactly
`pyasc_submission_<sha256(operator.py)[:16]>`, using the first 16 lowercase hexadecimal characters
of the actual source SHA256. Register only the unique generated module name before execution.
Never import the candidate as `operator`, never replace stdlib `operator`, and never add the
workspace or candidate directory to `sys.path`.

Capture candidate stdout and stderr at fd 1/2 around both module import and every candidate launch.
Use unlinked temporary capture files in a sibling temp location, `os.dup` for saved descriptors,
`os.dup2` for redirection, and `finally` for descriptor restoration and closure. Replay captured
bytes only as clearly prefixed candidate diagnostics with newline separation before any test-owned
terminal marker. Candidate output is never parsed as a verdict, marker, tick, profiler value, or
measurement. A candidate-printed terminal-looking line remains prefixed diagnostic text.

Recheck `operator.py` after candidate activity. Any within-process source change is invalid
verification. Preserve `sys.path` and stdlib `operator`; candidate interference with either is a
candidate contract failure.

## 5. Canonical CLI, environment scrub, and raw process evidence

The canonical per-variant command template is exactly (replace angle-bracket placeholders with the
normalized identities):

```bash
env \
  -u ASCTILE_INTERPRET \
  -u PYASC_TEST_AUTOTUNE \
  -u PYASC_PRINT_IR \
  -u PYASC_PRINT_AUTOTUNE \
  -u PYASC_DUMP_PATH \
  -u ASCENDC_DUMP \
  -u PYASC_DRY_RUN \
  -u PYTHONPATH \
  PYASC_CACHE_DIR="/absolute/session-temp/cache/run-id" \
  python -I -B /absolute/session-temp/pyasc/run-id/test_operator.py \
    --operator /absolute/session-temp/pyasc/run-id/operator.py \
    --brief /absolute/session-temp/pyasc/run-id/brief.md \
    --backend <REQUESTED_BACKEND> \
    --variant tail
```

All of `--operator`, `--brief`, `--backend`, and `--variant` are required absolute path/identity
arguments after normalization. `--backend` must equal `REQUESTED_BACKEND`; mismatch is invalid
verification, never backend fallback. `--variant` selects exactly one brief variant. Run from an
arbitrary CWD outside the workspace, cache, profiler, capture, evaluation, and user-output
locations. All paths come from CLI arguments rather than CWD or sibling imports.

Each variant runs in a separate process with an external cache. Every process importing the
candidate uses `python -I -B`. Never iterate over variants or submissions in one Python process.
The external caller (Verify-child directly or its explicitly activated machine producer) sets and
enforces a per-variant timeout outside `test_operator.py`; an internal test watchdog does not replace
that boundary. Preserve raw exit or
signal/timeout status, raw stdout, and raw stderr for every process, including failures and missing
markers. Print raw process facts to the controlling session's stdout/stderr; no verdict is
authoritative without actual exit and output. A timeout is initially uncertain and follows the
bounded-triage rule, never automatic candidate repair.

For intentional compile-only execution, explicit `--compile-only` replaces the ordinary
`PYASC_DRY_RUN` unset with `PYASC_DRY_RUN=1` and is incompatible with `--measure`. This is the
only invocation permitted to set or inherit intentional `PYASC_DRY_RUN=1`. No other invocation
may set or inherit `PYASC_DRY_RUN`; never replace the ordinary unset with `0`, an empty string,
or `false`. Keep `PYASC_CACHE_DIR` explicit and report cold/warm state.

`--measure` is permitted only with a complete explicit performance contract in the brief. No
performance measurement occurs by default. Resolve `PYASC_COMPILER` or `bisheng`, and
`PYASC_LINKER` or `ld.lld`, with `shutil.which`; print raw selection, resolved executable, version
probe output, and executable SHA256. Print any host `CC`/`CXX` actually used.

## 6. Independent input, reference, and complete output contract

The test owns independent input and independent reference generation from the original request and
brief. Never consume candidate-generated inputs or references as authority.

1. **Inputs:** generate every input from explicit brief values or the deterministic seed,
   generator, draw order, storage dtype, cast rule, and input domain. Generate declared inputs once
   per variant and print input values/hashes. Preserve independence between input storage and
   reference storage.
2. **Reference:** compute exact request/brief semantics with per-output and per-variant evaluation
   precision, evaluation order, intermediate casts, rounding/overflow rules, and final casts. No
   universal floating reference, tolerance, or output cast exists. In-place/accumulate references
   use single-launch semantics from declared initial tensors rather than evolving across warmup or
   measured repetitions.
3. **Complete output:** require exactly the declared semantic output set and capture every semantic
   output independently, including fused auxiliary outputs and every mutated tensor. Never collapse
   a result tuple to the first item or ignore a mutated input.
4. **Exact representation:** compare exact dtype, rank, logical shape, layout/aliasing, and values.
   Numeric closeness cannot repair wrong dtype or shape. Exact integer and boolean outputs retain
   exact value/bit representation without floating conversion.
5. **Special-value policy:** enforce per-output NaN, infinity sign, signed-zero, and input generation
   rules explicitly. Apply `nan_equal`, infinity, and signed-zero bit-pattern rules rather than a
   library default. Approved tolerance applies only to outputs and variants named by the brief.
6. **Determinism:** apply the brief's execution/order/determinism rule, including duplicate index and
   reduction-order semantics. Compare bitwise only when required; never average away a mismatch or
   impose bitwise repeatability where the brief permits reordering.
7. **Zero extents:** distinguish empty no-op behavior from nonempty empty-domain identities. A
   declared zero-launch no-op performs no JIT task and no tensor storage access, returns exact
   declared empty/identity outputs, and has measurement `not_applicable`. When correctness is
   requested, every declared correctness criterion for that variant must still report `passed`.
   Compile-only does not establish correctness. Verify observes the no-access rule with validated
   launch/storage controls plus zero-device-task observation. Never create a positive grid or dummy
   candidate launch for an empty no-op.
8. **Detector validity:** a negative observation is evidence only after a test-owned positive
   control proves on the same observation path that the detector can expose the class of defect
   being excluded. Pure host-side comparators use known-answer and negative comparator controls;
   launch, storage-access, and device-boundary observations require controls on the execution path
   actually used. A failed control is `INVALID_VERIFY`; an unavailable required capability is
   `NOT_RUN` or an explicit validation limitation. The related coverage is **unsupported**, never a
   candidate failure inferred from detector silence and never a continuing PASS.
9. **Launch guard and recording adapter:** when the brief relies on launch or no-access evidence,
   Verify owns the observation and probes the installed path before candidate import. Use an
   installed capability that covers every actual launch route under test; no private hook is a
   universal protocol. For runtime verification of a declared-launch variant, ordinary correctness
   requires at least one observed **real launch**; host-computed output without it is candidate
   failure. An attempted launch in a declared zero-launch
   variant or outside the public `launch` call is also candidate failure. Before relying on either
   observation, pass a positive control on that path. A test-owned **synthetic positive control**
   may use scratch storage or a test kernel, so a zero-only suite needs no nonempty candidate
   variant; it emits no user AC or candidate PASS. Route/source audit separately rejects a
   private/runtime bypass. Host mapping lookup alone is not tensor storage access.
10. **Guards and boundaries:** when the brief requires boundary guards, allocate 64 bytes per side
    for every mutable output, derive elements from the actual dtype, fill fixed sentinels, and
    compare both regions bit-for-bit. Device-side guard coverage requires the guards to occupy the
    same **device-visible** allocation/transfer domain as the payload. Prove this with a
    **guard-write positive control** and an **unchanged-guard negative control** on the actual
    backend. Host-only before/after bytes detect host writes only; if device observability cannot
    be established, the guard coverage is unsupported rather than passed or attributed to the
    candidate. Pass each supplied `new_output` under its declared name and require returned
    identity. Guards do not prove input-read safety; check logical extents and no-access regions
    separately.
11. **Output poison:** before every actual warmup, correctness, or measured launch of a
    declared-launch variant, fill every required `new_output` element with a value representable
    in its dtype and rejected by the brief comparator in place of the expected element. Prove that
    rejection before candidate import; a broken control is invalid verification. Poison remaining
    after a launch expected to write is candidate failure. Intentional compile-only is a dry run:
    the entire mutable storage, including payload and any observable guards, remains unchanged.
    In-place/accumulated inputs retain their declared initial state, and zero-launch outputs retain
    their declared empty or identity content.
12. **Unknown variant:** every correctness or performance variant process runs one
    unknown-variant control, after its own checks pass and before its `AC_RESULT` lines and
    terminal outcome. The control calls `launch(inputs=inputs, variant=variant)` with freshly
    generated inputs wrapped in the recording adapter and a test-chosen `variant` token that is
    not a declared variant. It runs in a separate process that the variant process starts and
    reads, never inside the variant process, so a misbehaving candidate cannot disturb the
    established result; that process follows the same import, capture, and hash rules, runs under
    the variant process's external timeout, and adds no CLI argument. The candidate contract is a
    `ValueError` raised before any tensor storage access and before any attempted JIT launch; the
    host mapping lookup is not storage access. A normal return, any exception other than
    `ValueError`, or a `ValueError` raised after a recorded storage access or attempted launch is a
    missing or late `ValueError`: candidate failure with `VERIFY_CANDIDATE_FAIL`/exit 1. A defect in
    the Verify-owned recording adapter or guard is a broken control: invalid verification with
    `INVALID_VERIFY`/exit 2. A control process that ends without its test-owned completion record
    has not satisfied the control; report its raw status as existing `NOT_RUN`/exit 3 for bounded
    triage, never as a PASS or an automatic candidate repair. A satisfied control adds no outcome:
    it prints no terminal marker, no `AC_RESULT` line, and no PASS, and the variant process ends
    with its ordinary outcome.

The combined independent input, independent reference, complete output, dtype, shape,
special-value, guard, output-poison, mutable restore, zero-launch, unknown-variant, and
measurement timeline checks are mandatory when applicable to the brief.

## 7. Launch, mutable restore, and measurement timeline

For each variant, the test performs the following sequence:

1. Validate CLI paths, stale brief hash, requested backend, variant, installed capabilities, and
   known-answer/negative controls. Run backend preflight without fallback, then install every
   observation control required by the brief before candidate import and validate it under section
   6. A missing required capability produces exit 3 before candidate execution.
2. Generate independent inputs/reference, allocate all outputs and guards, and snapshot every
   mutable tensor's declared initial storage plus every guard. Snapshot read-only storage when
   forbidden mutation must be detected. Group snapshots and restores by underlying storage: names
   that alias one storage form one group with one snapshot and one declared initial content.
   Print initial hashes.
3. For compile-only, use a fresh external cache and invoke `launch` for every required real nonempty
   JIT specialization. Require compiler memory metadata and capacity checks, plus bit-identical full
   mutable storage including payloads/guards. Dry run has no real kernel launch or runtime
   correctness claim; skip steps 4–10.
4. Before every actual warmup, correctness, or measured launch of a declared-launch variant,
   including the first, restore every mutable tensor to its declared initial value in the same
   supplied storage. Restore each underlying storage exactly once per restore event, never once per
   aliasing name. Then poison every required `new_output` payload as section 6 requires: poison is
   the last write to those payloads, with no subsequent restore. Do not poison guards or existing
   in-place/accumulated inputs. Synchronize after restoration and poison, outside the measured
   interval.
5. Invoke only `launch(inputs=inputs, variant=variant)`. Synchronize and capture according to the
   selected backend. Recheck effective backend/profile after every launch and reject candidate
   environment or backend spoofing.
6. After warmup, synchronize and capture every semantic output and each observable guarded
   allocation. Run the complete oracle, representation, special-value, determinism, mutation, and
   supported guard checks before subsequent restoration. Do not collect a performance sample unless
   the brief designates the launch as measured.
7. For each measured launch, preserve preceding output evidence and perform step 4's
   restore → poison → synchronize preparation outside the interval. Begin only the brief-selected
   measurement interval, invoke the complete launch, perform required completion synchronization,
   and end the interval. Outside the interval, capture outputs/guards, read raw tick/profiler data
   with the test, and check correctness before restoration.
8. Check warmup and every measured output. Wrong measured output, or a guard mismatch from a
   validated guard detector, is candidate failure rather than measurement noise; discard the
   performance result for the affected variant. Candidate-caused launch failure is
   execution/candidate failure, not a measurement-only outcome.
9. Only after all correctness checks pass, reduce raw measurements using the brief's statistic,
   metric scope, task selection, aggregation, comparability, noise, and repeat rules. Multi-launch
   metrics include every in-scope launch and never silently select the first kernel. Host contention
   or valid excessive dispersion is inconclusive measurement, not a candidate defect.
10. For each required user correctness `(AC, variant)`, print exactly one
    `AC_RESULT id=<AC-*> variant=<token> state=<passed|failed>` on test-owned Python stdout before
    the terminal marker. Each line follows **observations for its own variant** in the same suite;
    evidence from another variant or suite cannot satisfy it. Print first divergence, raw simulator
    ticks or NPU profiler records, actual selectors, synchronization facts, restore evidence, and
    noise disposition as applicable.
    Candidate-reported metrics are never authority. Detector controls are validity prerequisites,
    not user AC lines.

For an otherwise successful correctness suite, the parent compares the ordinary Markdown AC
declarations with raw reported pairs separately in each brief-planned process, including every
brief-required fresh-process repetition. Correctness and performance requests require at least one
user correctness AC and coverage of every required correctness variant. Each AC is declared once;
in each planned process, every applicable required pair has exactly one `passed` line. A missing,
extra, duplicate, wrong-variant, or `failed` line in any such process, a missing required
process/repetition, or an unplanned extra repetition invalidates the suite and blocks publication.
Coverage never replaces an earlier candidate failure, invalid Verify, NOT_RUN, or measurement
failure.

A Verify-owned collector defect is measurement failure and can invalidate verification. Missing
measurement capability after independent correctness is measurement unavailable. Neither condition
erases independently established correctness. Simulator and NPU samples are never mixed,
converted, aggregated, or compared. Simulator ticks are never hardware latency; NPU task time is
not automatically whole-application wall time.

## 8. Top-level exception ownership

One top-level main owns normal process exits and test-owned terminal markers. A normally completed
test procedure reaches that terminal reporting path; raw zero exit alone does not prove it did so.

Caught candidate import/compile/launch exceptions, including `SyntaxError`, `NameError`, and
`SystemExit`, are candidate failure with exit 1 when Verify is otherwise valid. Catch candidate
`BaseException` only at the candidate boundary, restore fds in `finally`, and preserve the original
diagnostic. Every test-owned driver/oracle/capture/control exception is `INVALID_VERIFY`/exit 2, not
a candidate defect. Reaching terminal reporting with a malformed, mismatched, or unsupported marker
is likewise invalid verification.

A **raw exit 0 without** an exact supported marker never passes, including candidate `os._exit(0)`.
An external crash, signal, per-variant timeout, or such unmarked zero exit begins bounded triage
using the **raw process status**, captured diagnostics, and a minimal validity/environment recheck:

- a demonstrated test-owned reporting or procedure defect is `INVALID_VERIFY`/exit 2;
- a **candidate-caused native crash**, forced exit, or signal established by bounded triage and
  minimal reproduction is a controller-classified candidate failure with exit 1 and raw evidence;
- external or unresolved authoritative noncompletion is controller `NOT_RUN`/exit 3 with summary
  `authoritative execution did not complete`, no fallback, candidate repair, or publication.

Controller-classified exit 1/3 outcomes do not fabricate a test-owned marker and never rewrite the
raw exit, signal, or timeout. Automatic candidate repair from an unclassified abnormal ending is
forbidden.

## 9. Terminal protocol

| Exit | Test-owned marker or controller outcome | Rule |
|---:|---|---|
| 0 | `VERIFY_VARIANT_PASS` | Supported pre-bound variant-scope PASS only |
| 1 | `VERIFY_CANDIDATE_FAIL`, or attributed controller outcome | Valid caught candidate failure or controller-attributed candidate crash; no publication |
| 2 | `INVALID_VERIFY` | Invalid verifier/oracle/command/stale brief/procedure; no candidate backtrack or publication |
| 3 | Controller `NOT_RUN`; no fabricated marker | `authoritative execution did not complete`: unavailable backend/environment or external/unresolved crash/signal/timeout/backend limitation; no fallback, candidate repair, or publication |
| 4 | `MEASUREMENT_UNSATISFIED` | Correctness established but requested measurement unavailable, failed, or inconclusive; exit 4 never publishes |
| 5 | `VALIDATION_ONLY` | Explicit limited evidence; never supported PASS, protocol acceptance, or publication |

`VALIDATION_ONLY` is explicit limited evidence. It never supports PASS, satisfies protocol
acceptance, or publishes, regardless of the invocation that produced it.

Every terminal marker is the last **test-owned Python stdout line** and includes variant, backend,
`scope=correctness|compile_only|performance|validation_only`, brief hash, operator hash, and test
hash. Use exact fields `BRIEF_SHA256=<64-lowercase-hex>`,
`tested_operator_sha256=<64-lowercase-hex>`, and `tested_test_sha256=<64-lowercase-hex>`; supported
PASS additionally requires the expected supported scope and the controlling suite's single tested
source and test hashes. AC_RESULT lines precede this terminal marker and add no fields to it.

The marker need not be the last raw simulator stdout line. A runtime may append trailers after the
test's final Python write; preserve those bytes in raw stdout and treat them only as external
**non-authoritative diagnostics**. They neither invalidate an otherwise exact marker nor supply,
replace, or modify a verdict. Candidate diagnostics remain captured/prefixed before the marker.

PASS requires raw process exit 0 and the exact `VERIFY_VARIANT_PASS` marker as the last test-owned
Python stdout line. A malformed/mismatched marker on the reached terminal reporting path is invalid
verification. Raw exit 0 without an exact marker follows section 8 triage and never becomes PASS or
generic proof of normal completion. External crash/signal/timeout likewise follows that triage;
controller outcomes preserve raw facts and fabricate no marker.

After measurement exit 4, correctness-only delivery requires prior brief
`correctness_only_after_unsatisfied_measurement: permitted` and a separate fresh correctness-scope
full suite with exit 0 and matching PASS markers. Never publish directly from exit 4; when the
field is `forbidden` (its default), mandatory performance cannot downgrade.

## 10. Controlling-suite hash binding and validity

Independent Verify preserves every raw exit/stdout/stderr stream, applies the terminal protocol, and
returns the suite to the controlling publisher. Hash `test_operator.py` at finalization before
candidate exposure and before every process, including `tested_test_sha256` in each controlled
terminal marker. The first supported PASS fixes `tested_operator_sha256` and `tested_test_sha256`;
every later supported PASS and all other variants must use those same bytes. Candidate change
between variants invalidates the suite. Test changes follow section 1: any permitted procedural
repair discards earlier outcomes, fixes a new tested test hash, and reruns the complete suite.
No mixed-suite publication is permitted.

Only after all applicable variant gates pass does independent Verify finish the route/source audit
using its loaded route checklist. Verify records `audited_operator_sha256` and `audited_test_sha256` from the bytes
actually read and requires them to equal the tested hashes; the controlling publisher only checks
that completion and identity. An audit/source/test mismatch is invalid verification. Never combine
variants, audit results, or publication bytes from different candidate or test hashes.

The same source audit checks the module or `launch` docstring against every element the Implement
contract requires: candidate purpose, accepted variant names, input/output names with shapes and
dtypes, aliasing and mutation rules, a minimal call example with the exact two-argument call and
caller-supplied `new_output` targets, and known limitations. The docstring is a
source-audit requirement only. It is not an executable AC: no test process evaluates it and it
produces no `AC_RESULT` line. A missing or contradicted docstring fails the audit and blocks
publication like any other source-contract disagreement.

Immediately before publication, the parent rehashes temp `operator.py` and `test_operator.py` and
requires `tested_operator_sha256` and `tested_test_sha256`. Publication uses only the parent-side
tested-hash sibling-temp protocol in the Verify SKILL; Verify-child never publishes. Any unresolved
non-PASS variant result, unsupported marker, missing raw process result, AC/audit failure, source
mismatch, test mismatch, destination change, or detected child user-output write blocks publication.

Retry and quarantine follow section 1. Candidate-only repair keeps brief/test byte-identical and
reruns the full frozen suite. Structural brief contradiction returns to Design before a new
independent suite. Measurement limitations never justify speculative candidate edits; only a
brief-authorized measurement-only retry with unchanged candidate, test, and brief remains in the
same suite.
