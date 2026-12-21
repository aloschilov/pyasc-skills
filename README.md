# pyasc-skills

A standalone three-skill project for creating new AscTile operators through a generic
`Design → Implement → Verify` pipeline driven by operator semantics and installed capabilities.

The user supplies operator semantics, shapes, dtypes, mutation rules, correctness requirements,
and any requested execution scope. The agent owns capability queries, structural dataflow,
residency, tiling, implementation, and independent verification. No knowledge of Cube/Vector,
MLIR, IR, or generated AscendC is required. No operator-name registry, template allowlist, or
special validation request permits an otherwise ordinary new operator.

`Ascend950PR_9599` / C310 is the **currently validated device profile** in the validated simulator
environment, not a product-scope, activation, or route boundary. Another installed profile receives
an explicit environment/capability limitation until validated. Device profile, compilation
architecture, execution backend, host backend, and tensor residency are separate execution facts.

## Skills and temp-only pipeline

| Skill | Stage | Responsibility |
|---|---|---|
| `asctile-design-operator` | Design | Produce a complete human Markdown brief in session temp, ask a targeted question, or return installed-evidence infeasibility |
| `asctile-implement-operator` | Implement | Produce only source-only working `operator.py` plus disposable diagnostics; never create, edit, read, or run the authoritative test |
| `asctile-verify-operator` | Verify | Independently derive/finalize and run `test_operator.py`, complete route/source audit, and return the scoped suite without publishing |

A controlling session coordinates the logical roles. OpenCode child sessions are one way to enforce
information boundaries, not a mandatory topology. Independent Verify creates its oracle/test before
candidate exposure and performs route/source audit with loaded references. A publisher that authored
none of the artifacts checks AC coverage, independence, tested hashes, and destination baseline
before publication. If independent Verify or required audit is unavailable, supported publication is
forbidden. The complete protocol is in
[Verify: Parent-side AC audit and publication](skills/asctile-verify-operator/SKILL.md#parent-side-ac-audit-and-publication).

Deliver is the controlling session's accepted scoped result, not a fourth skill or separate
orchestrator service. Implement diagnostics never deliver a candidate or supply authoritative
measurement. See [Design](skills/asctile-design-operator/SKILL.md),
[Implement](skills/asctile-implement-operator/SKILL.md), and
[Verify](skills/asctile-verify-operator/SKILL.md).

### Session workspace and sole user deliverable

The ordinary session-temp workspace contains exactly three files:

```text
<session-temp>/pyasc/<run-id>/
  brief.md
  operator.py
  test_operator.py

<session-temp>/cache/<run-id>/
<session-temp>/smoke/<run-id>/
<session-temp>/profiler/<run-id>/
<session-temp>/capture/<run-id>/
<session-temp>/evaluation/<run-id>/

<user-output>/
  operator.py
```

`brief.md` is Design-owned, working `operator.py` is Implement-owned, and `test_operator.py` is
Verify-owned. Cache, smoke, profiler, capture, and evaluation output use sibling temp locations,
never additional files in the three-file workspace. The controlling session creates a unique
**collision-safe** run directory exclusively and never reuses an existing one. The parent creates no
workspace file.

`<user-output>` is an explicitly selected user destination or the current user-session CWD. Session
temp is never inside `<user-output>`; `<user-output>` is never inside session temp. Use harness
session temp or a disjoint directory under `/tmp`; do not use `<CWD>/.tmp` when the CWD is
`<user-output>`.

Only the parent adds `operator.py` to `<user-output>` after a supported full-suite PASS, applicable AC
coverage, and passing tool audits. Candidate failure,
a targeted question, `INVALID_VERIFY`, `NOT_RUN`, `VALIDATION_ONLY`, mandatory
`MEASUREMENT_UNSATISFIED`, missing overwrite permission, and every unsupported scope leave existing
user files unchanged. Unrelated user files are never removed or modified. No default auxiliary
output, persistent counter, handoff record, or recovery protocol is created.

The three workspace files are session-scoped. Temp cleanup may delete `brief.md`, `operator.py`, and
`test_operator.py`; none of these workspace copies is durable evidence. Saving either `brief.md` or
`test_operator.py` requires a separate explicit request and an explicit destination.

Backtracking is owned by the controlling logical episode. Limits are at most two failed
same-signature local hypotheses, two structural reissues, and two uncertain reductions across all
children. Exhaustion stops edits and returns the reason plus raw output; a new child never resets
the budget.

## Pattern guidance and reference assets

Pattern knowledge is split by role and never becomes a registry:

- **Design** compares structural pattern families in
  [patterns.md](skills/asctile-design-operator/references/patterns.md) and records the selected
  structure inside the brief's existing Route/phase-graph and Tile-constraints sections. Design
  reads no Python assets and chooses no final tile, unroll, or grid numbers.
- **Implement** loads only the mechanism-relevant reference kernels and pure tiling helpers in the
  Implement skill's `assets/` directory — for example
  [assets/tiling.py](skills/asctile-implement-operator/assets/tiling.py) and
  [assets/rowwise.py](skills/asctile-implement-operator/assets/rowwise.py) — for the phase
  mechanisms the brief declares, adapts them into one self-contained `operator.py`, and owns every
  numeric source value. The route references stay authoritative for installed and legal
  constraints; see [Implement](skills/asctile-implement-operator/SKILL.md).

Assets are never a candidate runtime dependency: a delivered `operator.py` never imports, reads,
or ships them, and an operator whose mechanism no asset covers is synthesized from the brief and
the installed contracts rather than refused. Candidates are written so that each tune-eligible
numeric choice has one named source definition with dependent quantities derived as expressions.
The [deferred Tune boundary](#deferred-tune-boundary) is unchanged: no TUNE.md and no Tune skill
exist, and values-only literal edits remain future Tune work.

## Quick start

1. Use a supported Linux AArch64 or x86_64 target from the selected wheel compatibility list and
   a matching CPython/glibc environment. A dedicated venv is recommended, not required.
2. Install exactly one of the `pyasc` and `pyasc-dev` distributions; never install both into the
   same environment:

   ```bash
   python -m pip install --pre pyasc-dev
   ```

   Package dependencies are `pybind11==2.10.3`, `numpy<2`, and `typing_extensions`. Kernel
   execution also needs a C++17 compiler and matching Python development headers. A host backend
   such as Torch is not a universal dependency: install it only when the operator brief selects that
   host backend, and install `torch_npu` only when the selected NPU integration requires it.

   Install into the interpreter's own environment, not only into the per-user site-packages
   directory. Every pipeline process that imports the candidate runs with `python -I -B`, which
   ignores the per-user site, so a user-site-only installation is invisible to Implement's probes
   and to Verify.
3. For the currently validated simulator profile, configure CANN and the simulator library:

   ```bash
   source <CANN_INSTALL>/set_env.sh
   export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/simulator/Ascend950PR_9599/lib:${LD_LIBRARY_PATH:-}"
   ```

4. Expose the three directories under `skills/` through the agent harness's normal skills-loading
   mechanism. Without such a mechanism, point the agent at the repository root for direct reads.
5. Ask for a new operator in plain language. The controlling session coordinates Design, Implement,
   and independent Verify using the available context-isolation mechanism. Only a candidate that
   passes supported verification and all publication audits reaches user output.

The pipeline uses the user's configured environment and does not install packages or modify CANN.
A missing prerequisite produces `NOT_RUN`/exit 3 when authoritative execution cannot run. Explicit
remediation requires fresh preflight and a fresh full Verify without backend substitution.

## Source-only candidate and exact launch boundary

A candidate is one self-contained `operator.py` module with one or more `@asctile.jit`
kernels/helpers, no sibling candidate imports, and exactly the following public boundary:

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

`variant` is required even for one variant. An unknown variant raises `ValueError` before JIT
launch and tensor access. All final tiles, unroll choices, JIT options, launch values, and
per-variant values live only in `operator.py` as source constants, literal tables, or runtime
derivations. The candidate never reads external configuration, external files, the brief, the test,
or environment variables. Brief-named runtime tensors and scalars reach the candidate only through
the `inputs` mapping described next and the required `variant` argument.

`inputs` contains brief-named runtime tensors/scalars plus Verify-supplied output targets under
every declared `new_output` name. Guard allocation and observability follow the harness; host-only
guards are not device-boundary evidence. The candidate fills and returns the identical supplied
tensor; candidate-owned replacement or new-output allocation is a contract defect. Existing in-place/accumulated inputs retain supplied storage and are restored by the test.
Zero-launch outputs retain exact declared empty storage. The return mapping contains **exactly the
declared semantic output set, with no missing or extra keys**, including auxiliary, mutated, and
in-place outputs. Every JIT launch is inside
`launch`; multi-kernel, multi-launch, multi-output, mutation, and zero-launch implementations use
the same boundary.

The candidate has no protocol-facing entrypoint, candidate CLI, input generator, oracle,
measurement loop, backend/profile selection, environment mutation, or bookkeeping. Candidate
self-PASS, ticks, profiler output, and timing labels are never authoritative. A module or `launch`
docstring states purpose, accepted variant names, input/output names with shapes and dtypes, the
aliasing and mutation rules for inputs and outputs, a minimal call example, the supplied-output
expectation, and known limitations such as unsupported dtypes, shapes, layouts, or special-value
behavior, so the public call needs no temp brief or test. The minimal call example uses `importlib`
under a non-shadowing module name and never relies on `import operator`.

When the default `<user-output>` is the current user-session CWD, the delivered filename can shadow
Python's standard-library `operator` module. Unrelated scripts from that directory must use
`python -I` or `python -P`, or keep the delivered file in a dedicated directory and import it under
a non-`operator` module name. Pipeline candidate import remains the unique hash-derived
`pyasc_submission_<sha256(operator.py)[:16]>` name.

## Independent Verify and canonical command

Verify owns the [independent test recipe](skills/asctile-verify-operator/references/harness.md).
Independent Verify writes and hashes one stable plain-Python test before candidate exposure. The
original request and human brief determine deterministic inputs, fixed known-answer controls,
negative comparator controls, and the independent oracle. `BRIEF_SHA256` binds the complete brief
bytes; `REQUESTED_BACKEND` binds the selected backend. Runtime performs only the stale-byte check
and never parses Markdown as serialized data.

The brief declares user-visible operator correctness ACs and their variants in ordinary Markdown;
Verify-owned detector self-checks are not user ACs. The harness defines `AC_RESULT` reporting and
the parent's per-process, repeat-complete coverage audit. Compile-only and performance use their
separate compilation and Performance-contract gates after this boundary. Coverage never overwrites
an earlier failure. The complete audit rule is in
[Verify](skills/asctile-verify-operator/SKILL.md).

Retry depends on candidate exposure and contamination, not on a blanket rewrite. Candidate-only
repair and external condition rerun keep brief/test byte-identical and repeat the full suite.
Pre-candidate procedure repair is finalized before exposure. Post-candidate procedural test repair
requires independent proof that verdict semantics and detector coverage are unchanged. Semantic
test/brief/scope changes or ownership breaches quarantine the old suite and require a new
independent Verify; no variants or publication bytes are mixed. The exact rule is in
[harness.md](skills/asctile-verify-operator/references/harness.md).

Each variant runs in a separate process from an arbitrary CWD with an external cache. Candidate
import uses a unique hash-derived module name, never Python's standard-library `operator` module.
Candidate stdout/stderr are captured at fd 1/2 and restored in `finally`; candidate output is never
a verdict. The external caller (Verify-child directly or its explicitly activated machine producer)
sets and enforces a per-variant timeout. Preserve raw exit or signal/timeout status, raw stdout, and
raw stderr for every process.

The canonical per-variant command template is (replace angle-bracket placeholders with normalized
identities):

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

All of `--operator`, `--brief`, `--backend`, and `--variant` are required. The backend must match
`REQUESTED_BACKEND`. Intentional `PYASC_DRY_RUN=1` is permitted only for explicit
`--compile-only`, which is incompatible with `--measure`. `--measure` requires a complete explicit
performance contract in the brief. Targeted diagnostics never substitute for all required variants
and the route/source audit.

### Terminal exits and scopes

| Exit | Test-owned marker or controller outcome | Meaning and publication rule |
|---:|---|---|
| 0 | `VERIFY_VARIANT_PASS` | Supported pre-bound per-variant scope PASS only; all planned processes, applicable AC coverage, and audits are required before publication |
| 1 | `VERIFY_CANDIDATE_FAIL`, or attributed controller outcome | Valid caught candidate failure or controller-attributed native crash; raw evidence retained, no publication |
| 2 | `INVALID_VERIFY` | Invalid test/oracle/command/stale brief/procedure; no candidate backtrack or publication |
| 3 | Controller `NOT_RUN`; no fabricated marker | `authoritative execution did not complete`: unavailable backend/environment or external/unresolved crash/signal/timeout/backend limitation; no fallback, automatic candidate repair, or publication |
| 4 | `MEASUREMENT_UNSATISFIED` | Requested measurement is unavailable, failed, or inconclusive; exit 4 never publishes |
| 5 | `VALIDATION_ONLY` | Explicit limited evidence only; never supported PASS, protocol acceptance, or publication |

Every terminal marker carries variant, backend,
`scope=correctness|compile_only|performance|validation_only`, brief hash, operator hash, and
`tested_test_sha256`. It is the last test-owned Python stdout line, but need not be the last raw
simulator stdout line: later runtime trailers are preserved as non-authoritative diagnostics. Raw
exit 0 without an exact supported PASS marker never passes and follows bounded triage: test
reporting defects, candidate-forced exit, and external/unresolved noncompletion remain distinct.
Malformed markers on the reached terminal reporting path are invalid verification. Controller
outcomes preserve raw process status and fabricate no test-owned marker. Compile-only establishes no
runtime correctness claim. Correctness never depends on measurement. Validation-only is never
supported PASS.

After measurement exit 4, correctness-only delivery requires prior brief
`correctness_only_after_unsatisfied_measurement: permitted` and a separate fresh full
correctness-scope suite with exit 0 and exact `VERIFY_VARIANT_PASS scope=correctness` markers for
every variant, followed by the required AC and independent Verify route/source audits at one tested hash. The field
defaults to `forbidden`; mandatory performance then cannot downgrade to correctness.

## Tested-hash binding and atomic publication

The first supported PASS marker fixes `tested_operator_sha256`; all other variants and the
independent Verify route/source audit must match it. A within-suite source mismatch invalidates
those outcomes. Candidate-only repair reruns the complete suite under a new tested candidate hash;
results are never mixed. Before publication, the controlling publisher rechecks temporary
`operator.py` against the tested hash.

Hash `test_operator.py` at finalization before candidate exposure and before every process. The first
supported PASS fixes `tested_test_sha256`; every later run and the independent Verify route/source
audit must use those bytes. Test changes follow the harness procedural/semantic retry rule, discard
earlier outcomes, and rerun the full suite. No mixed-suite publication is permitted.

Only the controlling publisher delivers after supported full-suite PASS, required AC coverage, and
independent Verify route/source audit at the tested hashes. Tool-call review is supporting evidence,
not a system-level guarantee about arbitrary writes. The destination baseline is authoritative:
an existing destination retains its bytes/mode until publication and requires separate overwrite
permission. Publication uses one atomic sibling-temp replacement, normal umask/existing-mode
semantics, and distinct pre/post-replace error rules. Verify never publishes.

The full destination checks and error semantics are owned solely by
[Verify: Parent-side AC audit and publication](skills/asctile-verify-operator/SKILL.md#parent-side-ac-audit-and-publication).
No auxiliary publication record or receipt is created. A hard crash between sibling write and atomic
replacement is outside the Patch-3 recovery claim.

## Backend selection and metric boundaries

Human-facing documentation calls the backends **simulator** and **NPU**.
`asctile.Backend.Model` and `asctile.Backend.NPU` are installed API enum names. Availability and
validation are distinct.

- An explicit simulator or NPU request selects only the requested backend. An unavailable explicit
  backend produces `NOT_RUN`/exit 3 without fallback, substituted evidence, or publication.
- Without an explicit choice, select only an actually available and validated backend. With both
  validated backends available, correctness defaults to simulator. Performance defaults to NPU only
  after NPU procedure acceptance; otherwise use simulator with an explicit simulator-relative
  limitation.
- Available-but-unvalidated NPU permits only separately consented validation-only evidence with
  `VALIDATION_ONLY`/exit 5. Such evidence is not supported correctness, performance, or backend
  acceptance.
- With no explicit backend choice and no validated runtime, compile-only fallback requires available
  compilation and prior `compile_only_fallback: permitted`; it never follows candidate, test, or
  measurement failure. Explicit compile-only delivery needs real nonempty compilation, independent
  Verify route/source audit, and an explicit destination. Zero-launch is not a compile
  specialization: all-zero compile-only requests produce `NOT_RUN`/exit 3 with textual reason
  `no_jit_specialization`.
- Simulator ticks are simulator-relative whole-launch evidence, never hardware latency. NPU task
  time is the selected device metric, not automatically application wall time. Simulator and NPU
  samples, scopes, and statistics are never mixed, converted, aggregated, or compared.
- Multi-kernel measurement never silently selects the first kernel. Explicit source-derived task
  selectors and the brief's exact metric scope are required for any named task set.
- NPU claims require local accepted evidence for the exact installed package version, device profile,
  and execution host. This repository supplies no accepted NPU run, so local NPU status starts at
  `not_run` and is never PASS until an actual run establishes evidence. Simulator evidence cannot
  establish an NPU kernel result, numerical correctness, profiler result, or hardware performance.

## Explicit extensions

Only an explicit user choice of `audit` or `performance_comparison`, together with an explicitly
selected `<evidence-dir>` outside default user output, permits loading
[the explicit-extension contract](skills/asctile-verify-operator/references/profiles.md). Ordinary
requests never load that contract and create no extension evidence. Ordinary words and legacy
filenames activate nothing. Extension evidence never changes the executable verdict, tested-hash
binding, routing, or publication gate.

A single requested measurement without comparison or durable evidence uses `--measure` and the
session transcript only. Audit and performance-comparison capabilities remain separately activated
and separately destination-bound.

## Historical Patch-2 evidence and migration

Patch 2 used a persistent multi-artifact task directory, external candidate values, generated
per-run verification sources, and a separate routing lifecycle. Those old artifact protocols are
historical only. Patch 3 neither loads nor automatically migrates the old protocols, and Patch-2
clean-room, crash, backend, or publication PASS results never become Patch-3 PASS.

Preserved V9 and Patch-2 workdirs, logs, hashes, and evidence remain unchanged and prove only the
recorded old cases. Continuing an old task requires an explicit new Patch-3 temp workspace, a human
brief containing the semantics, source-only candidate values, the exact two-argument boundary, and
fresh independent Verify. No legacy adapter or mass migration is provided.

The preserved simulator `tile=1,grid>1` observation remains bound to the recorded fp16 grid-stride
UB-add source, `Ascend950PR_9599`, and simulator environment. The grid=1 workaround and tile=2
multi-block controls were exact only for that recorded structure. A later historical reduction
found a different unwritten-count pattern. Neither observation is a global law, an NPU fact, an
automatic candidate defect, or new Patch-3 backend acceptance. Measurement noise remains separate
from correctness.

Static contract checks and controlled generic-Python fixtures are not real simulator/NPU operator
acceptance or executable extension acceptance. Fresh acceptance must state actual scope, commands,
process results, tested hash, backend limitations, and any not-run boundary without inferring PASS
from historical evidence.

## Deferred Tune boundary

Patch 3 contains only Design, Implement, and Verify. The pre-Patch-3 Tune plan is incompatible
as-is and is neither edited nor implemented by Patch 3. Tune remains a deferred rebase boundary,
not an implemented or accepted capability.

Any future Tune rebase must use a whitelist of source literal locations/constants and whole temp
challengers with `brief.md + operator.py + test_operator.py`. Values-only literal edits belong to
Tune; surface/derivation/code changes belong to Implement; semantics, route, constraints, and
performance-contract changes belong to Design. Verify retains the correctness and comparison
verdict. No challenger promotion occurs without the applicable fresh independent evidence.

## Compiler and CaModel regression checks

Run `bash ci/run.sh` to qualify the fixed compiler probes and the elementwise asset in the pinned CPU simulator image. A separate job generates four new kernels with local Qwen via Ollama and tests the resulting source. See [CI and delivery](ci/README.md) for the distinction between fixed controls and generation checks, local reproduction and packaging.
