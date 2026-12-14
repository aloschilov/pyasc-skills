# Verify reference: provisional NPU execution and profiling

**Provisional:** this is the NPU procedure to validate against an actual installed device, not a
claim that NPU support has already been accepted. **NPU claims require local accepted evidence** for
the exact installed package version, device profile, and execution host. This repository supplies no
accepted NPU run: each local verification starts at `not_run` and is **never PASS** until an actual
run supplies accepted evidence. No device execution, numerical correctness, profiler, or hardware
performance result is inferred from this document or simulator evidence; re-probe every fact on the
execution host.

NPU mechanics are subordinate to the [independent test recipe](harness.md) and Verify's
backend/outcome matrices. The recipe owns the candidate boundary, process protocol, oracle, and
terminal markers. NPU mechanics supply only preflight, residency, synchronization, output-capture,
and profiling guidance; no candidate-owned measurement, fallback to simulator, Tune/autotune
selection, or second routing authority is permitted.

## 1. Availability, validation, and preflight

Apply the backend selection matrix before launch:

- An explicit NPU request selects only `asctile.Backend.NPU`. If NPU is unavailable, produce
  `NOT_RUN`/exit 3 without simulator fallback, substituted evidence, or publication.
- Available but unvalidated NPU permits only an explicitly consented `validation_only` run with
  `VALIDATION_ONLY`/exit 5, not a supported PASS. Authoritative performance requires protocol
  acceptance. Validation-only evidence remains explicitly unsupported and cannot satisfy supported
  correctness or performance delivery.
- With no explicit choice, unvalidated NPU is not a validated-backend default. When both backends
  are available and NPU is unvalidated, correctness uses simulator and performance follows the
  matrix's labelled simulator-relative limitation.
- NPU `not_run`, unavailable execution, and failed preflight cannot produce supported performance
  or publication.

Probe the installed package and actual host before authoritative execution. Print facts to stdout
and use sibling temp for required raw captures:

1. Python/executable, `pyasc-dev`/`pyasc`, `asc` module paths, CANN/runtime/driver/profiler
   versions, compiler/linker, and canonical outer/effective environments;
2. requested and effective `Backend.NPU`, `asctile.Platform` device profile,
   `platform_to_arch` result, nullable `device_id`, host backend, and tensor residency as separate
   facts;
3. actual device nodes/runtime discovery, the installed availability query such as
   `rt.is_available()`, current device/platform, `rt.is_model()` disposition, and the selected
   device ID actually passed to runtime/profiler;
4. the installed host integration and transfer APIs. Import `torch_npu` only if that selected
   integration requires the module; absence is not a universal failure for another host backend;
5. `asctile.set_platform(asctile.Backend.NPU, selected_platform)` success, active-profile
   capacities, compiler memory metadata/checks, required synchronization functions, and the
   installed `asc.lib.profiling` API;
6. profiling write location, raw-result preservation capability, task-time units/types, and the
   exact profiler package/source identities used to interpret raw values.

Do not install packages, modify CANN, substitute a device profile, or treat enum presence as
runtime availability. Any missing capability required before authoritative execution produces
`NOT_RUN`/exit 3 or an explicit validation limitation, never a candidate PASS, publication, or
silent backend change.

## 2. Residency, launch, synchronization, and output capture

The Verify-owned test establishes storage residency explicitly and records it for every
input, intermediate visible at the launch boundary, mutable tensor, and semantic output. Host
backend name alone does not prove device residency. Use only installed transfer APIs selected by
the brief, record source/destination device and storage identity, and never substitute host
computation for a required NPU phase.

Complete all setup **before entering the per-launch loop**; the later profiler section describes
API details and does not permit launching before profiler setup:

1. Generate inputs and construct the independent reference once from the brief. Establish
   residency and transfer inputs as required.
2. The Verify-owned test allocates every declared `new_output` and passes it in `inputs` under the
   output name. When the brief requires guards, use an installed device-resident allocation and
   transfer mechanism that satisfies the harness's observability controls. Candidate-owned
   replacement/new-output allocation is forbidden. Existing in-place/accumulated inputs retain
   their supplied storage. Zero-launch outputs still have exact declared empty storage.
3. Snapshot every mutable tensor in its actual resident storage, including every guard and reused
   output's declared initialization, grouped by underlying storage as the harness specifies.
   Record initial hashes before any launch.
4. Create and configure the Verify-owned profiler described in §3, including its sibling-temp raw
   output destination and requested metric types, before any warmup or measured launch.

For each warmup or measured launch:

1. Apply harness §7's preparation in its required order: restore all mutable tensors once per
   underlying storage in the same supplied storage, then poison every required `new_output` payload
   as its last write. Complete restoration, poison, and device synchronization **outside the
   measured interval**, with no restore between poison and launch.
2. Invoke only the candidate's keyword-only `launch`. Do not directly invoke a JIT kernel, call
   candidate-owned profiling, or use `asctile.autotune` as a correctness or measurement oracle.
3. Use the probed installed NPU synchronization operation to synchronize all work belonging to
   that launch on the selected device and to establish completion. Record the callable,
   device/stream context where exposed, and its placement before/after launch and profiling
   completion. A launch return or host mapping alone is not completion evidence.
4. Recheck the effective backend/profile after launch. Only after completion, perform output
   capture: copy/read every semantic output and each **device-visible guarded allocation** from
   device storage using the installed transfer API. Include auxiliary outputs and all
   in-place/accumulated tensors, not only the first output. Capture/readback, oracle comparison,
   supported guard comparison, hashes, and any later restore are outside the measured interval.
5. Check warmup and every measured output before restoration. Require every returned `new_output`
   to be the identical supplied tensor. Exact dtype, shape, values, NaN/Inf/signed-zero policy,
   determinism, aliasing, and all guards follow the brief. A wrong measured output or a
   candidate-caused launch failure is `VERIFY_CANDIDATE_FAIL`/exit 1 after a valid procedure, not
   profiler noise or a measurement-only failure.

For a zero-launch no-op, record no NPU task and no tensor storage access and mark measurement
`not_applicable`; do not create a dummy NPU launch to obtain a duration. Verify observes it with
the launch guard and recording adapter the harness owns, which also carry the harness's
unknown-variant control; the candidate supplies neither.

## 3. Verify-owned Profiler and raw task-time evidence

Probe and import the installed profiling symbols explicitly, for example:

```python
from asc.lib.profiling import Profiler, ProfileType, ProfilingTask, task_time_median
```

`Profiler` is CANN-native and does not itself require Torch/`torch_npu`; the selected host
integration is still established independently. Create the profiler with a sibling-temp result
path and retain raw profiling output for the current session; temporary capture is not durable
evidence. Include task time (`ProfileType.TASK_TIME`) and any additional metrics/profile types
requested by the brief. Print `device_id`, profiler start/stop, export outcome, raw directory, and
every failure to stdout.

Use the profiler only around the brief-declared warmup/measured launch structure. Mutable restore,
input generation, output readback, oracle/guard checks, and capture serialization remain outside
that profiled/measured region. After export, the test reads `profiler.last_result` directly and
binds the process identity plus every raw `ProfilingTask` record (`id`, `name`, `type`, `duration`)
to the launch and output observations. Preserve unaggregated records in sibling temp before
computing any statistic.

Candidate-reported durations, candidate-created profiler files, printed self-PASS, and Autotuner
selection/cache results are not authority. A missing required profiler capability or a
collector/export failure after correctness produces `MEASUREMENT_UNSATISFIED`/exit 4 under the
requested measurement contract; a noncanonical Verify-owned collection or aggregation procedure
is `INVALID_VERIFY`/exit 2. Valid samples that fail the brief's noise or repeatability rule,
including host contention, are inconclusive and also produce exit 4; none erases independently
established correctness.

Installed `task_time_median` filters AI Core task durations and its `name=None` behavior chooses
the first AI-task name as the filter. **Default first-kernel median is forbidden.** Never call
`task_time_median(..., name=None)` for authoritative evidence and never describe that result as
whole-launch or multi-kernel time. Use an explicit source-derived name only when the brief's
scope selects that one task. Any `skip` value must exactly implement the brief's warmup structure
and be recorded; do not use it to discard inconvenient measured samples.

## 4. Source-derived kernel names and explicit metric scope

The test **derives JIT kernel names from operator source** and installed JIT/profiler naming
behavior, not from candidate-supplied timing labels. Parse `operator.py` with AST, enumerate the
actual `@asctile.jit` functions and their call sites inside `launch`, and reconstruct the ordered
phase/call graph. Apply the probed installed naming rule to obtain expected JIT kernel names,
then reconcile those names with raw `ProfilingTask.name` values and launch order. Preserve the
mapping and any compiler-generated suffix/disambiguation in the sibling-temp capture. If the
mapping is absent or ambiguous, mark the measurement/verification invalid or inconclusive as
appropriate; never guess a name or take the first profiled task.

The brief's performance contract must explicitly select one of these metric scopes:

### `whole_launch`

Select every applicable AI Core device task caused by the complete candidate `launch`, across all
kernels and repeated internal phases. Exclude tasks proven to belong to other processes/scopes,
but never drop an in-scope kernel merely because it is later, smaller, or has another name. Apply
the brief's declared **aggregation** (for example, per-launch aggregation followed by the
brief-selected statistic across launches) to raw records. Do not median-pool durations from
semantically different kernels unless the brief explicitly defines that aggregation.

### `named_task_set`

The brief names the stable phase/launch-group task set and its aggregation. The test maps the
brief's labels to the source-derived JIT names and actual profiler occurrences. Print the **actual
selectors**: selected task types, exact kernel-name set, phase/launch-group mapping, occurrence
selection, device ID, warmup treatment, per-launch aggregation, cross-launch statistic, and all
exclusions with reasons. The selected set and aggregation must match the brief exactly; an
unmatched or unexpectedly duplicated selector makes the evidence non-comparable rather than
silently reducing scope.

For both forms, retain raw records and the selector/aggregation implementation hash in sibling
temp. Print the explicit metric name, unit, scope, variants, and comparability identity to stdout.
NPU `task_time` is device task time in the installed profiler's reported unit, not automatically
host wall latency, end-to-end application time, copy/allocation time, or simulator ticks. Do not
convert or compare NPU task time with simulator ticks and do not claim a whole-application
measurement from a device-task-only scope.

## 5. Scoped evidence and validation boundary

Only correct output/guard observations and comparable raw task records can support measured
performance. Performance PASS requires comparable evidence for every variant with requested
measurement and the exact scope above; `not_applicable` instead retains its pre-bound
`scope=correctness` without `--measure`. An invalid Verify procedure produces `INVALID_VERIFY`/exit
2 and requires a fresh valid run before any scoped delivery or publication.
Retryable inconclusive measurement produces `MEASUREMENT_UNSATISFIED`/exit 4 and repeats only the
measurement operation under the brief's explicit policy with unchanged candidate, test, and brief.
After the task policy, mandatory performance stops without publication. Correctness-only delivery
requires prior brief permission and a separate fresh full correctness-scope suite with exit 0 and
exact `VERIFY_VARIANT_PASS scope=correctness` markers for every variant. No noise, tie, retry,
sample-count, or promotion number is supplied by NPU mechanics.

Until the NPU procedure has accepted local evidence on the selected profile/host, actual NPU runs
remain validation-only with `VALIDATION_ONLY`/exit 5 or `not_run` before execution. Even a
numerically correct validation run is not supported backend PASS or hardware-performance evidence.
The opening local-evidence boundary owns claim status; no PASS, measurement, publication, or
supported delivery may be fabricated from simulator evidence.
