# Verify reference: simulator execution and tick mechanics

Use only simulator mechanics for the installed `Backend.Model` API, subordinate to the
[independent test recipe](harness.md) and the Verify SKILL outcome/backend matrix. The recipe owns
the candidate entrypoint, variant selection, process protocol, and terminal markers. Simulator
mechanics define no candidate-owned measurement or second routing protocol. Human-facing prose
calls this backend **simulator**; `Backend.Model` is only the installed API enum.

## 1. Preflight and execution identity

Use the user's configured installation without installing packages or modifying CANN. Apply the
canonical environment scrub and print outer/effective environment facts to stdout; use sibling
temp for any required capture. Select only the brief-requested profile and simulator backend.
An explicit unavailable simulator produces `NOT_RUN`/exit 3 without fallback to NPU or another
profile and without publication.

Probe and print facts from the actual installation:

- Python/executable, installed `pyasc-dev` or `pyasc` distribution/version and module paths;
- the brief-selected host backend/version and tensor residency independently (Torch is not a
  universal requirement), CANN/runtime/simulator versions, compiler/linker, and cache identity;
- `asctile.set_platform(asctile.Backend.Model, selected_platform)` success,
  `rt.is_model() is True`, the runtime-reported SoC/profile, and the architecture returned by
  `asc.runtime.config.platform_to_arch` for that profile;
- active-profile capacities from `get_platform_info`/`Launcher.check_memory_overflow`, rather
  than treating one profile's constants as universal;
- positive `Launcher.get_core_num()` where launch derivation requires it, without baking that
  runtime value into operator source;
- installed `rt.synchronize` and `rt.current_tick` callables and the required output-capture and
  tensor-storage mechanisms;
- requested/effective backend, device profile, compilation architecture, host backend, tensor
  residency, nullable device ID, validation limitation, and arbitrary actual CWD.

A failed required capability produces `NOT_RUN`/exit 3 before authoritative candidate execution.
Return the first missing dependency or environment setting and a minimal user-actionable remedy
as an ordinary response. After explicit remediation, rerun preflight and a fresh full Verify
without changing the backend or creating any auxiliary handoff file.

## 2. Compile-only mechanics

When the brief requests compile-only or the compile phase of a runtime verification:

1. Create a fresh explicit `PYASC_CACHE_DIR` and invoke the canonical test with intentional
   `PYASC_DRY_RUN=1`; all other gated variables follow the harness. Intentional dry run belongs
   only to this compile-only invocation.
2. Exercise the actual candidate JIT path only through the keyword-only `launch` boundary.
   Require real compilation and compiler-reported memory metadata, and pass
   `Launcher.check_memory_overflow` against the queried active profile.
3. Snapshot the entire storage of every mutable output before the dry run and require
   bit-identical full storage afterward, including both guards and payload. A guard-only check is
   insufficient.
4. Print cache identity, compiler/linker identities, memory consumption/capacities, actual exit,
   and tested source hash to stdout. Keep disposable compiler logs and captures in sibling temp.

Compile-only PASS establishes compilation, not runtime execution, numerical correctness,
simulator ticks, NPU support, or performance. Explicit compile-only delivery requires at least one
real nonempty JIT compilation, the independent Verify route/source audit, and an explicit destination. Never
run a zero-launch no-op as a compile specialization. If every requested compile-only variant is
zero-launch, return existing `NOT_RUN`/exit 3 with ordinary textual reason `no_jit_specialization`;
do not create a dummy launch or PASS.

Compile-only fallback additionally requires no explicit user backend choice, no validated runtime,
available compilation, and prior brief `compile_only_fallback: permitted`. It is never permitted
after candidate, test, or measurement failure. An unavailable explicit backend and every fallback
condition not fully satisfied produce `NOT_RUN`/exit 3 without publication.

## 3. Runtime warmup and correctness

For each brief variant, use a separate canonical process and generate inputs once from the
independent brief contract. The Verify-owned test allocates and snapshots every mutable tensor
and every mutable-output guard as specified by the harness, which also owns the per-launch
`new_output` poison and the storage-grouped snapshot/restore. Cache and capture locations are
sibling temp, outside the three-file workspace.

Installed-provenance limitation: the recorded NumPy host handle copies only `array.nbytes` from
the supplied payload view. Guard regions around that view are therefore host-only and do not
establish device-side boundary coverage. Re-probe the installed transfer capability and pass the
harness's guard controls before making such a claim; otherwise narrow the claim or return the
applicable unsupported/`NOT_RUN` outcome. No private handle patch is a universal simulator protocol.

For warmup and every repeated launch:

1. Poison every required `new_output` payload and restore every mutable tensor to the declared
   initial state before the launch and outside any measured interval, restoring each underlying
   storage once per restore event as the harness specifies; perform any restoration
   synchronization outside that interval.
2. Synchronize with `rt.synchronize()`, invoke the complete candidate `launch`, and synchronize
   again. Do not call a JIT kernel directly from the test.
3. Outside any measured interval, capture all semantic outputs and each observable guarded
   allocation, then check exact dtype/shape/values, special values/determinism,
   mutability/aliasing, and every supported guard against the independent single-launch oracle.
   Check each result before restoring for the next launch.

A zero-launch no-op instead observes zero JIT tasks and no tensor storage access, returns the
exact declared output, and marks measurement `not_applicable`. Verify observes it with validated
launch/storage controls owned by the harness; the candidate supplies neither. Every declared
correctness criterion for that variant must still pass. Compile-only does not establish
correctness. Empty-domain identity math is not forced into the no-op rule, and zero-launch is never
used as a compile specialization.

Only a variant whose warmup and all required repeated correctness checks pass is eligible for a
measurement summary. Candidate self-PASS or candidate-reported ticks are ignored as authority;
candidate-owned authoritative measurement is a candidate/contract failure.

## 4. Task-contract counts and simulator tick interval

Warmup count, measured sample count, independent process repeats, cache policy, statistic,
dispersion/noise estimator, retry policy, tie rule, and any promotion rule belong to the brief's
measurement/performance contract. If Design labels one as `default` or `agent_decision`, retain
the task-local provenance and rationale in the session transcript. Such a label does not create a
universal simulator default and must not be copied to another task. Simulator mechanics supply no
universal performance, sample-count, noise, tie, or promotion number.

For each brief-declared measured whole launch, the Verify-owned test performs this exact
mechanical interval:

```python
rt.synchronize()                 # restoration is already complete and checked
start = rt.current_tick()        # test read, never a candidate value
result = candidate.launch(inputs=inputs, variant=variant)
rt.synchronize()
end = rt.current_tick()          # test read
```

The test prints raw `start`, `end`, and `delta = end - start`, the actual launch sequence,
variant/shape/dtype bindings, process identity, cache state, and synchronization facts to stdout.
A missing tick source or collector/export error is measurement unavailable/failed according to
the first established cause. A nonpositive or otherwise invalid sample follows the brief's
validity and inconclusive rule; never substitute a candidate tick or a fabricated positive value.

After `end`, outside the measured interval, the test captures and checks every output and guard
before restoration, then prints the raw tick facts. A candidate launch exception is
`VERIFY_CANDIDATE_FAIL`/exit 1, not measurement noise. An incorrect measured output is also a
candidate failure and invalidates the performance result. A valid launch/output with noisy ticks
preserves independently established correctness and follows the measurement matrix.

The interval surrounds the **complete synchronized launcher path** for the one `launch`, including
all kernels/phases, not proven compute-only cycles. If the brief requires a named subset of device
tasks, use only an actually probed installed mechanism that selects exactly that set; otherwise
mark the requested measurement unavailable or identify a verification/contract limitation. Never
silently turn whole-launch ticks into per-kernel time or select the first kernel.

## 5. Repetition, host contention, and inconclusive measurement

Run exactly the brief's process/cache/repeat model and preserve every raw set, not only a median.
Apply its statistic and dispersion/reproducibility rule without averaging away deviations,
selectively discarding samples, or silently retrying.

Host contention, simulator scheduling effects, and other valid environment variability that make
the task's dispersion or repeatability rule fail produce `MEASUREMENT_UNSATISFIED`/exit 4 after
correctness, not a candidate defect. Preserve independently established correctness and every raw
sample. While the task retry policy permits, repeat only the measurement operation with
byte-identical candidate, test, and brief and no auxiliary handoff file. This measurement-only retry
does not create a new suite and preserves independently established correctness. After exhaustion,
mandatory performance stops without publication. Correctness-only delivery requires prior brief
`correctness_only_after_unsatisfied_measurement: permitted`, an explicit performance limitation, and
a separate fresh full correctness-scope suite with exit 0 and exact
`VERIFY_VARIANT_PASS scope=correctness` markers for every variant. The permission defaults to
`forbidden`. Neither path claims performance without comparable measured evidence.

A simulator-specific controlled observation or workaround is evidence about the recorded
simulator/profile only. It is not automatically a candidate defect, an NPU fact, or a global
correctness/performance law. Distinguish such an observation from candidate-caused wrong output
through the independent oracle and minimal reproduction.

### Controlled tile=1/grid>1 observation and grid=1 workaround

V9's preserved `vector-tile-1` triage is a **controlled observation**, not a general platform law:
for the recorded fp16 grid-stride UB add on the recorded Ascend950PR_9599 `Backend.Model` context,
`tile=1` with `grid>1` left one output sentinel unwritten in the N=2/grid=2 and N=3/grid=3 cases.
The same source with **grid=1** was exact for N=1/2/3, and tile=2/grid=2 was a correct multi-block
control. The **proven grid=1 workaround** for that observed structure keeps the grid-stride loop,
so one block covers all tiles without dropping outputs; record actual grid and per-output/guard
evidence rather than merely asserting the cap.

This observation is bound to its recorded simulator/profile/source and is **not a global law and
not an NPU fact**. Do not impose tile=1/grid=1 on unrelated operators or call NPU supported from
it. The simulator limitation is not by itself a candidate defect: first preserve the independent
oracle, sentinel evidence, controls, and minimal reproduction, then distinguish candidate indexing
from the recorded backend behavior. If the workaround is used, validate its complete coverage and
any requested measurement separately; the historical measurement-noise outcome remains local to
that task and supplies no threshold or PASS here. The preserved Patch-2 controlled reduction and
exact artifact identities are indexed in its EVAL `route-boundary-cases.md`. That historical
reduction again observed unwritten sentinels at tile=1/grid>1 and exact grid=1/tile=2 controls;
the N=3/grid=3 case left indices 1 and 2 unwritten rather than copying V9's single-index pattern.
That difference reinforces why neither the number nor location of lost stores is a universal rule.
No new simulator execution is claimed by this documentation-only revision.

## 6. Observable output and interpretation

The test prints raw tick/process/output/guard facts, candidate hashes before and after activity,
and source/environment/recipe identities to stdout. The terminal marker is the last test-owned
Python stdout line, not necessarily the last raw simulator stdout line. Preserve any later simulator
runtime trailer as non-authoritative diagnostics; it cannot create, erase, or alter a verdict.
Disposable raw captures stay in sibling temp; the session transcript preserves every failed or
inconclusive invocation without creating durable default evidence. Durable evidence requires a
separately activated extension and an explicitly selected destination outside default user output.

An external simulator crash, signal, or external per-variant timeout is initially uncertain and
receives bounded triage without candidate edits. When authoritative execution did not complete for
that external cause, the controlling suite returns existing `NOT_RUN`/exit 3 with summary
`authoritative execution did not complete`; never rewrite raw status, fabricate a marker, or start
candidate repair automatically. A caught candidate exception remains exit 1 and a test-owned
exception remains exit 2.

- Simulator ticks are **never hardware latency**; never convert simulator ticks to nanoseconds,
  microseconds, milliseconds, or NPU task time.
- Simulator and NPU samples/medians/scopes are never compared, converted, mixed, or aggregated.
- A simulator-relative performance limitation is explicit and does not establish hardware
  performance or NPU support.
- Only correct, contract-comparable repetitions supply a measured performance summary. Correctness
  itself never depends on ticks or reproducibility thresholds.
- A Verify-owned test/oracle/tick procedure error is `INVALID_VERIFY`/exit 2; candidate route
  substitution, authoritative candidate measurement, or tampering is
  `VERIFY_CANDIDATE_FAIL`/exit 1 after a valid procedure. Neither rule creates a routing lifecycle.
