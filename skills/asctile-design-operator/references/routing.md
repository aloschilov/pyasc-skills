# Design reference: semantics, legal routes, and human brief

This reference defines the semantic checklist, capability-driven route procedure,
structural synthesis rules, temporary human brief, and targeted questions delegated by
`SKILL.md`. An operator name, a previous example, or a request to “validate” something
has no routing power.

Design consumes the original request and user answers directly. The complete result is
ordinary Markdown at `<session-temp>/pyasc/<run-id>/brief.md`; a question or infeasible
response creates no partial brief or default user file. Structural backtracking reissues
the complete brief in full rather than maintaining auxiliary lifecycle records.

Installed facts mentioned here are provenance from `pyasc-dev`
`1.1.1.dev20261123081345` and Task-1 applied probes. Re-derive them when the installed
package or profile changes. A prior example is explanatory evidence only; an installed
argument/platform contradiction is the basis for infeasibility.

## 1. Semantic contract before routing

Record the following before considering a pipe:

1. Exact math, scalar values, reduction axes, `keep_dims`, broadcasting, layout and
   transpose meaning, output shapes, and every required variant.
2. Every input/output tensor and scalar, including all outputs of a fused operation.
   Record dtype, rank, logical shape, storage ownership, aliasing and whether each is
   read-only, newly allocated, mutated in place, or accumulated.
3. For mutation, initial values, duplicate-index behavior, initialization and ownership,
   the returned output mapping, and snapshot/restore requirements between launches.
4. Input generation: deterministic generator or explicit values, seed, draw order,
   casts, finite/NaN/Inf domain, signed integer bit patterns, and boolean values.
5. Independent reference math, evaluation order and precision, intermediate and output
   casts, rounding and overflow behavior. Derive per-output and per-variant comparison:
   exact/bitwise or task-approved tolerances. Include NaN/Inf, signed zero and
   determinism rules where relevant.
6. Logical extents, no-access regions, padding identities, partial tiles, guards and
   zero-extent behavior. Empty no-op semantics use a zero-launch branch with no memory
   access and measurement `not_applicable`; other empty-domain math follows its own
   identity/result semantics.
7. Requested device profile, execution backend, host backend and tensor residency as
   separate choices, plus correctness-only, compile-only, or performance intent.

If any user-owned item is missing and cannot be derived without changing meaning, use
the targeted-question procedure below. Do not fill the gap with a hardware choice.

## 2. Capability query

For each required semantic operation, inspect the installed package rather than memory:

- callable signature, required parameters, complete result tuple and output dtypes;
- accepted dtype/rank/location and scalar rules for the actual operation variant;
- supported GM/on-chip transfers, standalone versus fused data-movement behavior,
  atomic/gather/scatter semantics, and mutability mechanisms;
- reduction axis and whole-tensor differences, padding identity, multi-tile combine and
  architecture-dependent behavior;
- profile-specific UB/L1/L0A/L0B/L0C/BT capacities and compilation-architecture options;
- for a mechanism not proved by the installed front-end contract alone, whether the
  selected structure needs an early compile probe.

Label each result `installed_query`, `applied_compile`, `historical_evidence`, or
`assumption`. Evidence basis is informational: prior evidence can raise or lower
confidence but cannot grant or deny permission to synthesize a brief. An absent example
never substitutes for an installed contradiction.

## 3. Route vocabulary and legal-route enumeration

The brief selects exactly one primary route for the whole operator structure:

| Route | Meaning |
|---|---|
| `vector` | All device compute and data transformation selected for the operator use Vector/UB mechanisms; no Cube pipe phase is used. |
| `cube` | Cube mechanisms perform the required contraction/accumulation and no Vector pipe phase is used. Output may use an installed-legal Cube-side path. |
| `cube_vector` | **any operator structure that uses both** Cube and Vector pipes, whether in one kernel or across multiple kernels/phases. It includes Cube→Vector, Vector→Cube, Cube→Vector→Cube, parallel/interleaved phases, epilogues, prologues, multi-tile combine and carried state. |

Route describes the synthesized structure, not just the mathematical name. A dense
contraction normally selects an installed Cube mechanism because that is the direct
capability. If **Cube is forbidden**, preserve that restriction and enumerate a
**Vector alternative** using legal UB multiply/reduce/data-movement phases. Assess its
dtype, rank, extent and determinism contracts; do not refuse merely because it is less
conventional or has no worked example. Record likely performance consequences only as
qualitative assumptions, never as a measured verdict.

Apply this procedure:

1. List semantic operations and mandatory/forbidden mechanisms. Keep user-mandated unit
   or API choices mandatory during feasibility analysis.
2. For each operation, enumerate installed-legal Vector and Cube implementations and
   their required transfers. Include exact-integer, boolean, multi-output, mutation and
   empty branches in the enumeration rather than routing only the main floating-point
   expression.
3. Combine operation choices into complete phase graphs. Discard only combinations with
   a recorded semantic or installed-contract contradiction. In particular, check every
   residency transition and intermediate, not merely each isolated math op.
4. Choose a complete legal graph. Use `cube_vector` whenever the graph uses both pipes,
   even if the Vector work is not an epilogue or the phases occupy different kernels.
   Keep a simpler legal Vector-only or Cube-only alternative under **Alternatives
   considered** when that alternative preserves all mandatory semantics.
5. If a candidate graph depends on uncertain lowering, retain that graph with its probe
   plan. If no candidate graph survives, do not write a complete brief and do not use a
   probe as a substitute for a graph: ask for any missing semantic fact and continue
   installed capability/alternative analysis. Give an infeasible response only when the
   discarded possibilities and mandatory user restrictions establish the installed
   contradiction.

### Mechanism vocabulary, not a registry

The following are capability families to query and compose, not selectable operator
recipes:

- elementwise arithmetic, casts, comparisons and boolean/bitwise operations;
- axis and whole-tensor reductions, identity padding, partial results and deterministic
  multi-tile combination;
- normalization and other fused operations with their complete multi-output tuples;
- gather, scatter, reindexing, transpose, atomic read-modify-write, in-place update and
  accumulation;
- GM↔UB, GM/L1/L0 operand paths, L0C output paths, Split/Join/unsplit transfers,
  on-chip intermediate reconstruction and carried state;
- single-kernel, multi-kernel, multi-phase and host-selected zero-launch branches.

A cast or operation that is legal on L0C does not create a Vector phase. Conversely,
moving a Cube result to UB for a UB operation does use both pipes and therefore selects
`cube_vector`, regardless of whether the operation is called a prologue, epilogue or
standalone phase.

### Structural pattern comparison

After semantic extraction, capability query, and legal-route enumeration, load
[patterns.md](patterns.md) and identify which computational pattern families apply to
the requested semantics. Compare the legal structural alternatives each applicable
family offers — ownership, residency, boundary behavior, and symbolic parameter
families — before finalizing the structure in §4. Record the selected family (or free
synthesis) and its rationale in the existing **Route and phase graph** and
**Tile constraints and assumptions** brief sections; add no new brief headings.
Patterns are guidance, not a registry or allowlist: when no family fits, synthesize
freely from semantics and installed contracts, and a missing or uncovered pattern
never implies infeasibility. Installed capability gates in
[feasibility.md](feasibility.md) remain authoritative; this comparison adds no API
facts. Design never reads Python assets owned by Implement and never chooses
final tile, unroll, or grid numbers.

## 4. Structural synthesis

The selected brief must make the following concrete without choosing final numeric
configuration:

- **Phase graph:** stable phase IDs, dependencies, operation/transfer mechanism, pipe,
  inputs/outputs, residency, launch grouping and architecture conditions. Every
  intermediate has a producer and consumer. Identify host-only branches separately from
  device phases.
- **Dataflow and residency:** every input, intermediate and output path, including all
  L0C output paths and any on-chip-only requirement. Name Split/Join/unsplit ownership
  and axis constraints where applicable.
- **Parallelism:** block/sub-block mapping, output ownership, partial-combine ownership,
  duplicate-index/atomic behavior, multi-kernel ordering and launch-derived grid source.
- **Tile family:** parameter names, ConstExpr/runtime classification, live-buffer set,
  symbolic capacity/alignment/divisibility constraints, and empty/partial-tile guards.
  Nested Cube M/N loops must exclude empty origins through actual logical limits or a guard
  around the entire sub-tile body before any load/accumulator work. Directed constraints cover
  `m_L1>base_m`, `n_L1>base_n`, partial first/last and empty trailing sub-tiles, grid>1, and
  outer/inner K>1. No final tile, unroll, or grid value.
- **Mutation:** initial snapshot source, accumulator initialization, writes and returned
  mapping for every mutable tensor. Specify restore outside measured intervals whenever
  repeated execution is requested.
- **Boundaries and numerics:** real extents and padding identities per phase, output
  guards for every mutable output, exact/tolerance comparisons, special values and
  determinism per variant.
- **Empty branches:** trigger condition, semantic outputs, no-access/no-launch behavior,
  reference/oracle treatment and `not_applicable` measurement where appropriate.

### Assumptions and early compile probes

Design does not compile. For each unresolved lowering/fusion/portability assumption,
add an **Assumptions** item containing the fields below. An assumption may refine how an
installed-exposed mechanism lowers or transfers between profiles; an assumption must
never invent an API, dtype, result tuple, location, or transfer that is rejected or
absent from the installed contract.

- `assumption_id`: stable identifier;
- `statement` and `why_needed`;
- `basis`: installed evidence and the precise remaining uncertainty;
- `early_compile_probe`: `hypothesis`, `minimal_case`, `controls`, `expected_pass`, and
  `expected_reject` observations;
- `on_reject`: a legal alternative structure or structural backtrack;
- `limitation`: what remains unproved even after compile (not runtime correctness,
  numerical accuracy, NPU execution, or performance).

A probe plan is required guidance for Implement, not a user permission ritual. An
installed front-end rejection of a mandatory request is already direct infeasibility
and does not need a probe.

## 5. Human Markdown brief

Write `<session-temp>/pyasc/<run-id>/brief.md` with the nine required headings in the
following order. Use ordinary explanatory prose, bullets and tables; no alternative machine
serialization is required. Do not contradict one section in another. All structural
fields are concrete, while only Implement-owned numerical values and probe execution
remain open.

| Required heading | Required content |
|---|---|
| **Request and clarifications** | Task ID, monotonic brief revision and superseded revision when applicable; original math/request and answers; exact scalar rules, reduction semantics, special-value policy, determinism and zero-extent semantics. |
| **Acceptance criteria** | Unique user-visible operator correctness criteria, each declared once with explicit variants and an executable case. Requested correctness/compile/performance/validation scope, output/mutation/boundary obligations and measurement status remain explicit. Compile and performance objectives use their own contracts; validation-only evidence is never supported PASS. |
| **Tensors and variants** | Every scalar/tensor name, role, shape, dtype, layout/broadcast and alias/storage rule; every named variant and all shape/dtype/scalar/special-case bindings. |
| **Input generation** | Deterministic generator or explicit values, seed, draw order, casts and input domain per variant, with provenance. |
| **Independent reference and comparison** | Independent oracle math, evaluation precision/order, intermediate and output casts per output; exact/bitwise or approximate comparison and tolerances per output/variant, including special-value rules. |
| **Mutation and boundaries** | Read-only/new/in-place/accumulate behavior, initialization, ownership, output mapping and restore rules; logical extents, no-access rules, padding identities, partial/empty behavior and guards for every mutable output. Verify supplies every new output; the candidate fills and returns the identical supplied tensor and never allocates a replacement. Existing mutable inputs are restored, not replaced. |
| **Route and phase graph** | Primary route, decision basis including the structural pattern comparison or free synthesis, explicit pipe restrictions, legal alternatives considered, ordered/dependent phases, mechanisms, dataflow/residency, parallelism, launch grouping, inputs/outputs and empty branches. |
| **Tile constraints and assumptions** | Implement-owned parameter names and symbolic rules; stable unique `constraint_id` values with kind/rule/provenance; evidence basis, assumptions and early probes; Implement-owned numerical/configuration choices without structural ambiguity. |
| **Requested execution and scope** | Separate device profile, compilation architecture, execution backend, host backend, tensor residency, explicitness, fallback rule and validation limitations; optional compile/correctness-downgrade permissions with safe `forbidden` defaults; performance objective or **Performance: not requested**, plus measurement and comparability rules. |

Declare each AC exactly once under **Acceptance criteria** using ordinary Markdown, for example
`- **AC-ID** — variants: <variant-list>; <user-semantic criterion>`. Later mentions are
cross-references, not new declarations. An AC describes requested operator behavior such as output
values, mutation, aliasing, or boundaries. **Verify-owned controls are not acceptance criteria**:
launch/recorder/comparator self-tests establish verification validity and never emit user AC lines.

For correctness and performance requests, declare **at least one user correctness AC** and cover
**every required correctness variant** with at least one AC. An empty set or uncovered variant is an
incomplete brief, not a PASS. Applicability is expressed only by the AC→variants mapping; an
inapplicable criterion is omitted from that variant rather than reported as a placeholder result.
The parent reads only these declaration lines and the reported pairs; no JSON, AST extraction, or
general Markdown serialization is required.

The optional `compile_only_fallback` and `correctness_only_after_unsatisfied_measurement`
permissions accept `permitted|forbidden` and default to `forbidden` when omitted; they need not be
repeated in an unrelated brief. Compile-only fallback requires no explicit user backend choice, no
validated runtime, available compilation, and prior permission. It is never a response to
candidate, test, or measurement failure. Explicit compile-only delivery instead requires real
nonempty compilation of every required specialization, route/source audit, and an explicit
destination. A zero-launch no-op is not a compile specialization; all-zero compile-only returns
existing `NOT_RUN`/exit 3 with `no_jit_specialization`, never a dummy launch or PASS.

`correctness_only_after_unsatisfied_measurement: permitted` is the sole prior permission for a
separate fresh correctness-scope suite after unsatisfied measurement. When it is `forbidden`,
mandatory performance cannot downgrade to correctness. A declared zero-launch correctness
criterion still reports executable correctness; only its measurement may be `not_applicable`.
Compile and performance requirements remain in their respective gates and **Performance contract**,
not in the user correctness AC namespace.

Stable constraint IDs survive revisions while their meaning stays constant; changed
meaning requires a new ID and a record of the superseded one. Constraint expressions are
symbolic and must not smuggle in final tile/grid choices. The brief does not prescribe a
kernel entry-point symbol, operator recipe name, or candidate protocol identity.

### Compact illustrative brief with acceptance traceability

This example demonstrates a zero-extent branch, exact fp32 comparison, separate
execution choices, and informational installed evidence. Reuse the headings and `AC-*`
traceability pattern, not the task-specific values.

```markdown
# Design brief — example-exact-add

## Request and clarifications
- Task: `example-exact-add`; brief revision: 1; supersedes: none.
- Math: `out[i] = fp32(a[i]) + fp32(b[i])` for `0 <= i < N`; no scalar parameters.
- Inputs are finite fp32. NaN/Inf generation and comparison are not applicable.
- Identical inputs and implementation choices require bitwise-identical fp32 outputs;
  reordering is irrelevant to independent elementwise addition.
- `N == 0` returns empty `out` through a host-selected zero-launch no-op with no tensor
  access and measurement `not_applicable`; `N > 0` performs addition.
- Performance: not requested.

## Acceptance criteria
- **AC-EMPTY** — variants: `empty`; for `N=0`, return exact empty fp32 storage, perform no JIT
  launch or tensor access, and use an empty independent oracle. Measurement alone is not applicable.
- **AC-TAIL** — variants: `tail`; for `N=7`, every element matches the independent fp32 reference
  bitwise, including signed zero; declared output-boundary evidence is valid and no access occurs
  outside `[0,N)`.
- Correctness scope includes both variants, and each launch starts from the declared initial tensors.

## Tensors and variants
- `a`, `b`: read-only rank-1 fp32 inputs, logical shape `[N]`, contiguous 1-D, no
  broadcasting; `a` and `b` must not alias each other or `out`.
- `out`: new rank-1 fp32 output, logical shape `[N]`, contiguous 1-D, independent storage.
- Variant `empty`: `N=0`, all dtypes fp32, zero-launch branch, measurement
  `not_applicable`. Variant `tail`: `N=7`, all dtypes fp32, vector-add branch,
  measurement `not_requested`.

## Input generation
- `empty` (user semantics): explicit empty fp32 `a` and `b`.
- `tail` (`agent_decision`): `standard_normal`, seed 41, draw order `a` then `b`, cast
  each drawn value to fp32 before addition, finite values only.

## Independent reference and comparison
- Independent oracle for `out`: one fp32 addition per element from the semantic formula,
  never from candidate intermediates; no intermediate or output cast.
- AC-EMPTY and AC-TAIL use exact bitwise comparison with `atol=0`, `rtol=0`; NaN/Inf are
  not applicable and the signed-zero bit pattern is preserved.

## Mutation and boundaries
- `a` and `b` are read-only. Verify supplies `out`; the candidate writes every element
  exactly once for `N>0` and returns the identical supplied tensor as `out`. Replacement
  allocation is a contract defect.
- Restore the same supplied storage outside any measured interval if measurement is
  later requested. Each tensor has exactly `N` logical elements; padding never
  contributes to an output, and every partial-tile load/store clamps to `[0,N)`.
- Verify-owned guards follow the harness's device-observability and positive-control contract;
  host-only guards are not device-boundary evidence. Empty storage remains exact and no access is
  fabricated.

## Route and phase graph
- Primary route: `vector` (`installed_query`); no Cube phase and no simpler legal
  alternative is needed for this elementwise operation.
- `empty_branch` (AC-EMPTY), dependencies: none, condition `N==0`, pipe: none,
  host-selected zero-launch no-op, inputs `a,b`, output `out`, no tensor residency or
  launch group.
- `load` (AC-TAIL), dependencies: none, condition `N>0`, Vector,
  extent-clamped GM→UB copy, inputs `a,b`, outputs `a_tile,b_tile`, launch group `main`.
- `add` (AC-TAIL), dependencies: `load`, Vector installed fp32 add, inputs
  `a_tile,b_tile`, output UB-resident `out_tile`, launch group `main`.
- `store` (AC-TAIL), dependencies: `add`, extent-clamped UB→GM copy, input `out_tile`,
  output `out`, launch group `main`.
- Nonempty blocks own disjoint output ranges; the launch-time grid derives from logical
  extent and the Implement-selected tile. The empty branch has no grid.

## Tile constraints and assumptions
- Tile family: ConstExpr `tile` is the 1-D UB working extent; live buffers are
  `a_tile`, `b_tile`, and `out_tile`; nonempty `grid` is launch-time derived.
- `extent.logical` (boundary; user): every access satisfies `0 <= index < N` (AC-TAIL).
- `tile.vector.capacity` (tile; installed_query):
  `sum(sizeof_live_UB_tiles(tile)) <= queried_active_profile_UB_capacity` (AC-TAIL).
- `branch.zero_launch` (mechanism; user): select AC-EMPTY before deriving any positive
  launch bound.
- Evidence: installed `binary_ops.py` exposes fp32 UB binary addition. Assumptions and
  early probes: none. Implement owns final tile, nonempty grid, unroll and legal launch
  choices within these constraints.

## Requested execution and scope
- Device profile: `Ascend950PR_9599`; compilation architecture: `c310`; execution
  backend: `simulator`; host backend: `torch`; tensor residency: `cpu`; device ID: none.
- Selection is an agent default because this hypothetical user made no explicit
  execution choice; backend fallback is not permitted.
- Scope is requested simulator correctness only, with no conclusion about another
  execution environment or performance. Measurement is `not_requested` for the tail variant and
  `not_applicable` for the empty variant; neither measurement status replaces correctness coverage.
- `compile_only_fallback`: `forbidden`.
- `correctness_only_after_unsatisfied_measurement`: `forbidden`.
```

## 6. Optional full performance section

Place optional performance decisions in `brief.md` under the exact required heading
`## Requested execution and scope`, in a nested `### Performance contract` subsection. This
reference's `## 6. Optional full performance section` heading is instructional and is not an extra
brief heading.

State **Performance: not requested** when no performance objective is requested;
correctness never depends on ticks or profiler results. When performance is requested,
the brief must contain the following task-specific decisions before performance
delivery:

- **Metric:** name, unit, and explicit scope (`whole_launch` or a named task set), task
  selection and aggregation. Multi-kernel scope must never silently become the first
  kernel. Simulator and NPU metrics are never mixed or converted.
- **Variant objectives:** one objective per variant, including direction, baseline/target
  meaning, applicability and provenance. Do not aggregate away a per-variant regression
  unless the user supplied that aggregation rule.
- **Promotion:** comparison and acceptance rule, threshold if any, eligible baseline,
  required evidence and provenance.
- **Noise:** dispersion estimator/rule, repeat or retry policy, inconclusive handling and
  provenance. Correctness results remain valid during measurement retries.
- **Tie:** tie band/rule and action, with provenance.
- **Measurement:** warmups, samples/repeats, cache/process model, synchronization,
  snapshot/restore outside the measured interval and raw-evidence requirements.
- **Budget:** trial/time/other task-specific limits and provenance.
- **No progress:** precise stopping rule and action, with provenance.
- **Comparability:** same backend, device/execution context and verification contract;
  cross-backend comparison prohibition and required common re-baseline when the
  correctness or metric contract changes.
- **Provenance:** origin/rationale for the performance section as a whole. Every numeric
  rule also has local provenance (`user`, `default`, or `agent_decision` plus rationale).

There are **no universal thresholds or sample counts**. Design may derive task-specific
defaults from the requested metric, expected run-to-run variability, baseline quality,
per-variant goals and budget, but must label each as `default` or `agent_decision` and
record why the value fits this task. If the user has not made the objective clear enough
to choose a metric or target, ask a plain-language question instead of inventing one.

### Illustrative performance addition

For this hypothetical example only, assume the user supplied the 5% promotion objective
and 1% tie band, and Design derived the other numeric rules for this task. These are not
defaults for any other operator.

The addition changes the example's requested status; it is not measurement added to a
brief that still says performance is not requested. Design reissues the complete brief as
revision 2 superseding revision 1. In the reissued brief, `Performance: not requested` is
replaced by the performance objective and this `### Performance contract`; the
verification scope changes from correctness to performance, which still requires the
correctness PASS; measurement is requested for the tail variant and stays `not_applicable` for
the empty variant; and the scope sentence claims only simulator correctness and
simulator-relative performance. The execution backend stays `simulator`, so the metric is
simulator ticks and every performance conclusion carries an explicit simulator-relative
limitation. The user correctness AC declarations remain unchanged. The tail objective belongs to
the Performance contract below and is traced to its executable measurement case, not to an
additional AC entry:

- **Metric (user):** simulator ticks scoped to the whole launch (`whole_launch`). For each
  sample, the Verify-owned test reads `rt.current_tick()` before and after the complete
  synchronized `launch` and records `delta = end - start`; take the median across samples.
  Simulator ticks are simulator-relative: they are never hardware latency, are never
  converted to a time unit, and are never compared with NPU task time.
- **Tail objective (user):** minimize median whole-launch simulator ticks to no more than
  0.95 times the separately verified eligible baseline's median whole-launch simulator
  ticks in the same simulator execution context. Meeting it is a simulator-relative result,
  not a hardware-latency result.
- **Promotion (user):** promote only when every variant with a requested measurement meets
  its objective and correctness remains PASS; otherwise do not promote.
- **Noise (`agent_decision`, local to this example):** relative median absolute deviation
  threshold 0.03, at most two measurement retries, then measurement inconclusive without
  changing correctness.
- **Tie (user):** relative differences no greater than 0.01 are ties and do not promote.
- **Measurement (`agent_decision`):** 2 warmups, 7 samples, 3 fresh-process repeats;
  compile once and warm cache before measured repeats; synchronize before output capture
  and interval completion; restore mutable inputs before every launch and outside the
  measured interval; retain every raw `start`/`end`/`delta` tick record and the effective
  environment.
- **Budget (`agent_decision`):** at most 6 trials and 20 wall-clock minutes for this
  short bounded optimization attempt.
- **No progress (`agent_decision`):** stop after 2 consecutive complete trials with no
  promotable improvement, retain the last correct incumbent, and describe the trials.
- **Comparability (user):** require the same execution backend, device profile and
  architecture, host backend and residency, and verification contract. Cross-backend
  comparison is forbidden; a contract change requires a common re-baseline or no
  comparison.
- **Section provenance:** mixed user and agent decisions; copying these numbers to
  another task is forbidden.

Adding or changing performance decisions requires a complete brief reissue and a new
brief revision. Any byte change invalidates the later test's `BRIEF_SHA256`. When
semantics and structure are unchanged, the performance addition alone is not a
structural backtrack, but Verify must establish an eligible baseline and fresh
comparable evidence.

## 7. Targeted questions

Questions concern only user semantics or goals. Ask one fact per question, batch only
independent facts, quote an ambiguous sentence where useful, and emit no partial brief
while a question is open. A targeted question is an ordinary response: create no default
file, candidate, or test. After the user answers, continue from the original request plus
all answers and re-run any affected capability and route analysis.

| Missing / ambiguous fact | Plain-language question pattern |
|---|---|
| math or output set | “Which exact values should the operator return, and how are they calculated?” |
| shape or variants | “What shapes or shape variants must be supported?” |
| dtype or exact representation | “Which dtype and exact output representation should `<name>` use?” |
| layout/transpose/broadcast | “How should `<tensor>` be laid out and broadcast into the calculation?” |
| reduction | “Which axis is reduced, should that axis remain in the output, and what is the empty-domain result?” |
| mutation/accumulation | “Should the output be new, overwritten in place, or accumulated from its initial values?” |
| duplicate indices/determinism | “When indices repeat, must updates be exact regardless of order, or is a specific order required?” |
| special values | “Can inputs include NaN, infinity, or signed zero, and how should those cases compare?” |
| approximate comparison | “What numerical error is acceptable for each output, if exact equality is not required?” |
| zero extent | “For an empty `<extent>`, should the operator return an empty result, an identity value, or something else?” |
| performance intent | “Is correctness alone sufficient, or which result should be faster and by what task-level objective?” |

Never ask about Cube versus Vector, residency, tile sizes, `cv_ratio`, `DistribMode`,
`cv_strategy`, launch grouping, compiler options, or other implementation details.

## 8. Route recheck on structural backtrack

A structural defect can invalidate the route, transfer, output mapping, mutation model,
or empty-branch behavior. Re-run semantic extraction only for clarified facts, then
repeat capability query, legal-route enumeration, and structural-pattern comparison
against the original request plus the defect evidence. The Design role reissues the
complete human brief in full, including every dependent section and acceptance link.
Preserve constraint IDs whose meanings did not change and identify any replaced IDs
explicitly. Increment the brief revision. After candidate exposure,
the changed brief quarantines the old suite: a new independent Verify derives its test against the
reissued bytes before candidate exposure rather than merely refreshing `BRIEF_SHA256` in the old
test.
