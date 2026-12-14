---
name: asctile-implement-operator
description: Use when a complete AscTile design brief exists and a temporary source-only operator.py candidate must be produced — choosing exact tiling/grid/options, implementing kernels/helpers and the single launch boundary, and running disposable early compile/smoke probes before Verify judges the candidate. Middle stage of the Design → Implement → Verify pipeline. Not for incomplete briefs, final correctness/performance verdicts, or structural redesign.
compatibility: Requires the installed pyasc package (`from asc.experimental import asctile`) and the CANN/runtime capabilities selected by the brief. Host backend and tensor residency follow the brief rather than a universal Torch or device-tensor requirement. Plain Python only — no pytest, no conftest.py, no pyasc checkout.
---

# AscTile: Implement Operator

## Overview

Implement is a logical role that consumes the complete session-temp brief and writes only working
`operator.py`. It must **not create, edit, read, or run the authoritative `test_operator.py`**, any
candidate-specific substitute, or another workspace artifact. It never publishes user output.
Separate fresh contexts are an enforcement option; the mandatory boundary is that Implement and its
diagnostics never supply or inspect Verify's oracle/test. Design owns the brief, independent Verify
owns the test and acceptance, and the controlling publisher owns supported delivery.

## Entry Preconditions

Proceed only when the original task and a complete brief are available, including:

- exact semantics, every scalar/tensor's shape/dtype/layout/broadcast rule, all semantic outputs,
  mutation/aliasing, variants, and GM boundary and empty/no-op rules;
- route, phase graph, per-tensor dataflow/residency, launch grouping, parallelism/grid source,
  tile-family constraints, and which values are `ConstExpr` or runtime scalars;
- boundary/tail strategy family, explicit feasibility basis, independent reference and per-output
  comparison/tolerances, requested execution, and measurement terms;
- stable Implement-owned numerical items and any required early compile probes. Final values and
  probe outcomes may be open; structural fields may not be hollow.

A missing, contradictory, or infeasible structural field returns to the Design role; do not guess or
emit a partial candidate. Return an ordinary contract-defect explanation without creating
`operator.py` or `test_operator.py`. The user's configured installed-package environment must be
available for required capability checks.

## Temp ownership and handoff

The ordinary session workspace contains only Design-owned `brief.md`, Implement-owned
`operator.py`, and Verify-owned `test_operator.py`. Implement edits only `operator.py`; the brief
and test remain byte-identical during local implementation repair. Implement-child returns its
candidate and unresolved evidence to the controlling parent in plain language; it does not join a
Design or Verify child session. No persistent lifecycle, report, counter, handoff, or evidence file
is created. Implement does not activate audit/performance extensions; explicitly selected evidence
capabilities remain Verify-owned.

Implement never creates, edits, reads, or runs the Verify test and never creates a
candidate-specific test, oracle, CLI, or publication artifact. Early compile/smoke probes are
diagnostic only and use disposable sibling-temp locations with no persistent artifacts. Cache,
captures, and other diagnostic output stay outside the three-file workspace and outside user output.

## Route → References

For implementation choices, load only the brief's route row. Read route files directly, one level
below this skill, and do not browse another route.

| Route | Load for kernel/host implementation | Do not load |
|---|---|---|
| `vector` | [references/vector.md](references/vector.md) | `cube.md`, `cube-vector.md` |
| `cube` | [references/cube.md](references/cube.md) | `vector.md`, `cube-vector.md` |
| `cube_vector` | Initial/default: [references/cube.md](references/cube.md) + [references/cube-vector.md](references/cube-vector.md) | `vector.md` by default; **conditional exception:** load [references/vector.md](references/vector.md) **only when** the brief's Vector phase uses a mechanism **not covered** by `cube-vector.md`; record the uncovered mechanism and reason in the session handoff. Do not browse other references. |

An unknown route is an incomplete-brief defect, not permission to load every reference. The route
describes actual pipes and may span multiple kernels/phases; the route is not an operator-name or
template registry.

## Canonical source-only candidate contract

### Exact public boundary

The candidate is one self-contained module with no sibling candidate imports. The candidate may
contain one or more `@asctile.jit` kernels and local helpers. Every JIT launch occurs only inside
`launch`; **No direct JIT launch** is permitted in module initialization, another helper, a test
block, or a driver callback. The exact public boundary is:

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

- `inputs` contains brief-named runtime tensors/scalars plus Verify-driver-supplied `new_output`
  targets. The Verify driver owns guarded allocation.
- The `variant` argument is required even for one variant. An unknown variant raises `ValueError`
  before JIT launch and tensor access, and before positive-grid derivation. Verify checks this
  with its own unknown-variant control; a missing or late `ValueError` is candidate failure.
- The returned mapping contains exactly the declared semantic output set under the declared brief
  output names, with no missing or extra keys, including auxiliary, mutated, accumulated, and
  in-place outputs.
- `launch` fills and returns the identical supplied `new_output` tensor under the same name and
  never allocates a replacement. Verify supplies each target poison-filled, so every required
  element must be written by every launch that runs its kernels; an element left unwritten after
  such a launch is candidate failure.
  Mutated, accumulated, and in-place tensors are the existing supplied tensors, restored by
  Verify to their declared initial state before every launch; returning only a new tensor while
  hiding a mutation is invalid.
- Multi-kernel, multi-launch, multi-output, in-place/accumulate, and zero-launch no-op
  implementations use the same signature. A zero-launch branch returns the mathematically required
  outputs before deriving a positive grid or accessing tensor storage. An empty no-op is not forced
  through a dummy kernel. A zero-launch output is the exact declared empty supplied storage.
  Verify owns the access-recording `Mapping`/tensor-storage adapter and the launch guard that
  verify the no-tensor-access rule; the host mapping lookup needed to return supplied outputs is
  not tensor storage access.
- `launch` performs tiling/grid selection, launch ordering, and every kernel call required by the
  phase graph. Host-only helpers may prepare values but may not replace a declared device launch or
  launch around the public boundary. Verify owns the observation that distinguishes a real launch
  from host-only output.

All final values are source-only constants, literal tables, or runtime derivations in
`operator.py`, including tiles, loop/unroll values, grid parameters, JIT options, cache policies,
boundary choices, and per-variant values. The candidate never reads external configuration,
external files, `brief.md`, `test_operator.py`, or environment variables. No external merge or
mandatory container name exists. Implementation-value changes are source changes to `operator.py`.

Add a concise module or launch docstring with the candidate purpose, accepted variant names,
input/output names with their shapes and dtypes, the aliasing and mutation rules (which inputs are
read-only, mutated in place, or accumulated, and which outputs alias them), a minimal call example,
the supplied-output expectation, and known limitations such as unsupported dtypes, shapes, layouts,
or special-value behavior, so the public call needs no temp brief or test. The example uses the
exact two-argument call and shows that the caller supplies each `new_output`. The minimal call
example must not rely on `import operator`; use `importlib` to load the delivered file under a
non-shadowing module name, then make the exact two-argument call through that module. Do not
create a separate usage document. Independent Verify's source audit checks this docstring as a
source-audit requirement, not as an executable acceptance criterion.

There is no mandatory `main`, standard script guard, candidate CLI, task/brief/report constant,
embedded absolute path, or task/run bookkeeping in `operator.py`. Candidate code must not call
`asctile.set_platform`, mutate environment variables (including `os.environ`), or select a
backend/profile through environment changes. The Verify driver owns execution environment facts.

## Procedure

Work in this order.

1. **Choose exact source values.** Stay inside the brief's structure and tile constraints. Derive
   per-variant tile values, loop/unroll counts, launch bounds/grid, and options from actual shapes,
   dtypes, queried active-profile resources, and the selected boundary strategy. Keep runtime
   extents runtime and branch empty/no-op cases before positive launch calculations. Encode every
   final value directly as an `operator.py` constant, literal table entry, or runtime derivation.
   Never bake a queried core count into kernel indexing: use `asctile.block_num()` and
   `asctile.block_idx()` and prove logical coverage without overlap, gaps, empty out-of-range
   tiles, or accesses outside true extents.
2. **Write `operator.py`.** Implement the brief's phase graph with local kernels/helpers and the
   exact launch boundary above. Fill every supplied `new_output` target and mutate existing
   in-place/accumulated inputs exactly as declared; never substitute candidate-owned output
   storage. Return every semantic output under the declared name and preserve multi-kernel
   ordering and in-place initial-value semantics. Keep all JIT launches inside `launch`; do not add
   a protocol entrypoint, sibling candidate module, authoritative measurement, or reporting code.
3. **Compile early, then smoke diagnostically.** Execute required early compile probes and the
   smallest useful smoke cases with `python -I -B`. Use only independent inline disposable probe
   commands; never create, edit, read, or run `test_operator.py` or a candidate-specific substitute.
   Put compiler caches and captures only in disposable sibling-temp locations. Separate processes
   and fresh cache locations are used when required by the brief/backend. Smoke creates no
   persistent artifacts, no authoritative verdict, and no additional workspace files. Fix local
   errors by changing one hypothesis at a time and rerunning the smallest failing case.
4. **Return for independent verification.** State exact commands, environment/cache facts,
   source-value choices, memory/smoke output, and unresolved defects in the ordinary result. Do not
   tune against ticks or declare success from smoke output. Independent Verify creates/finalizes its
   test before candidate exposure and produces every acceptance outcome after a full suite.

## Environment handling

Use the user's actual configured environment. Do not require a fresh or isolated package
environment, install packages, or modify CANN. Execution backend, device profile, compilation
architecture, host backend, and tensor residency are separate facts. Use installed-qualified
imports and the brief's selected capabilities; `torch_npu` is probed only when the selected
installed host/NPU integration requires `torch_npu`.

On a failed required capability, stop candidate edits and return the exact missing dependency or
wrong environment detail as an ordinary response with raw diagnostic output. Do not create a new
verdict, install dependencies, mutate the environment, or perform Verify's preflight. Resume only
after explicit remediation and recheck environment identity and baseline comparability after
drift.

## Backtracking and episode no-progress stop

- **Local candidate defect:** valid Verify establishes a wrong tile/grid/offset/option, compile
  error, overflow, boundary, mapping, mutation, or supported guard violation fixable without brief
  change. Implement edits only temp `operator.py`; brief/test remain byte-identical and independent
  Verify reruns the complete frozen suite.
- **Structural evidence:** no legal source choice satisfies the brief. Stop editing and return
  evidence to Design for a complete reissue; Implement synchronizes only candidate bytes and a new
  independent suite is required. Verify never edits the candidate.
- **Invalid verification:** produce no implementation change. The harness distinguishes
  pre-candidate repair, same-bytes external rerun, independent procedural test repair, and semantic
  quarantine. Candidate/brief remain unchanged unless Design owns a structural correction.
- **Uncertain process outcome:** external crash/signal/timeout/backend limitation first receives
  bounded triage. Candidate-caused native crash requires attribution before any Implement repair;
  external/unresolved noncompletion is controller `NOT_RUN`, not automatic candidate repair.

The controlling logical episode owns at most two failed same-signature local hypotheses, two
structural reissues, and two uncertain reductions. A child receives the remaining budget and never
resets it. Exhaustion stops edits and returns the reason plus raw evidence; no persistent counter,
report, or stop file is created.

## Output

The ordinary Implement-child output is only the working temp
`<session-temp>/pyasc/<run-id>/operator.py` plus a plain-language result returned to the parent.
Implement never publishes the candidate to user-output and never writes user output; existing user
files remain unchanged. Verify-child returns independent correctness, outcome, reproducibility, and
tick evidence; the parent owns final audit and Deliver.
