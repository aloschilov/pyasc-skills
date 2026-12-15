---
name: asctile-design-operator
description: Use when starting a new greenfield AscTile operator request before any kernel code is written — turning a user task into a complete temporary human Markdown brief from semantic requirements and installed capabilities, with a legal route, structural dataflow/residency/parallelism, stable tile/mechanism constraints, feasibility basis, and an independent correctness contract. Entry stage of the Design → Implement → Verify pipeline. Not for writing or debugging kernel code, choosing final tile sizes, or modifying an existing operator. The user does not need to know Cube/Vector, UB/L0/L1, cv_ratio, DistribMode, MLIR, IR or AscendC.
compatibility: Requires an installed pyasc package (`from asc.experimental import asctile`) for read-only capability and feasibility queries. No pyasc source checkout or pytest is required. Device profile and execution backend are environment capabilities, not activation conditions.
---

# AscTile: Design Operator

## Overview

Design is the entry stage of the Design → Implement → Verify pipeline. Design converts a
new operator request into a **complete, unambiguous human Markdown brief** that Implement
can consume without guessing, a targeted question, or an evidence-backed infeasible
response. There is no operator-name registry and no requirement for a previous worked
example.

Design does **not** write kernel code or test code, pick final tile sizes or grid numbers,
compile, or launch anything. Design reads installed-package contracts and performs
read-only capability introspection. A compile probe named by a brief is work for
Implement, not an activity Design performs.

Design is a logical role coordinated by the controlling session. Separate fresh contexts are a
recommended enforcement option, not a required OpenCode topology. Design writes only the temporary
brief and returns its path or an ordinary response; it never publishes. Supported publication later
requires independent Verify, complete user AC coverage, and the required audits.

## Entry conditions

Use this skill for a new AscTile operator, or when an authorized structural/contract
backtrack requires the previous brief to be reissued in full. Debugging or modifying an
existing kernel without a request for a new operator is outside this skill.

If the installed pyasc package is absent, stop before writing `brief.md`. Return the missing
prerequisite as an ordinary environment response, not infeasibility and not a candidate failure;
create no candidate or test and perform no publication.

A device profile, compilation architecture, simulator/NPU selection, host backend, or
tensor residency never activates or deactivates Design. A non-current profile is an
`environment/capability` question: continue semantic and structural Design, record the
profile's queried capabilities and validation limitation, and do not emit a supported
runtime verdict. An unavailable explicitly requested backend remains an execution
environment issue for the execution stage, not a product-scope refusal.

## Temporary workspace and result forms

Design consumes the original request, the user's answers, and installed capability
evidence directly. Design creates no separate request record or lifecycle metadata.

The only Design-produced working file is
**`<session-temp>/pyasc/<run-id>/brief.md`**. Design writes `brief.md` only in the
session-temp workspace. Design never copies `brief.md` to `<user-output>` by default.

Exactly one result form is produced:

- **Complete brief:** write the full temporary `brief.md` using all required headings in
  [references/routing.md](references/routing.md).
- **Targeted question:** respond in plain language with no partial brief, candidate, test,
  or default user file. Record no persistent question artifact.
- **Infeasible response:** give the evidence-backed Markdown response in
  [references/feasibility.md](references/feasibility.md), with no brief or default user
  file. Design creates no persistent evidence record and activates no evidence extension.

A request outside new-operator Design receives a plain scope response and no working
file. Operator novelty, a missing example, profile, or backend is not a scope refusal.

## Procedure

Perform these steps **in order**. Load [references/routing.md](references/routing.md) for
semantic/route and brief construction, and
[references/feasibility.md](references/feasibility.md) when querying installed contracts.

1. **Extract the semantic contract.** Record exact math; every scalar and tensor;
   input/output multiplicity; shapes, dtypes, layouts and broadcasting; mutability and
   aliasing; variants; input generation; independent reference; comparison rules;
   logical boundaries; requested execution; and the user's performance intent. Resolve
   missing user-only semantics with a plain-language targeted question. Never ask the
   user to choose pipes, residency, tile sizes, launch counts, or other implementation
   details.
2. **Query installed capabilities.** For each required operation and mechanism, inspect
   the installed signature, dtype/location/rank rules, transfer paths, profile-dependent
   capacities, and architecture conditions. Distinguish a direct installed fact from an
   inference or an unvalidated mechanism. Query the requested/active profile rather
   than applying one profile's constants universally.
3. **Enumerate legal routes.** Consider every semantics-preserving `vector`, `cube`, and
   `cube_vector` structure allowed by the request and installed contracts. A route is a
   description of pipes actually used, not a recipe label. Preserve explicit user
   restrictions: when Cube is forbidden, investigate a Vector alternative for a
   contraction instead of refusing from habit or missing examples. Reject a route only
   for a recorded semantic or installed-contract contradiction.
4. **Compare structural patterns.** Load [references/patterns.md](references/patterns.md)
   and identify which computational pattern families apply to the extracted semantics
   and queried capabilities. Compare their legal structural alternatives — ownership,
   residency, boundary behavior, and symbolic parameter families — and carry the
   selected structure and its rationale into the existing **Route and phase graph** and
   **Tile constraints and assumptions** brief sections; add no new brief headings.
   Patterns are guidance, not a registry or allowlist: when no family fits, synthesize
   freely from semantics and installed contracts, and a missing pattern never implies
   infeasibility. Design reads no Python assets and chooses no final tile/grid numbers.
5. **Synthesize the structure.** Choose a legal route and derive an ordered phase graph,
   per-tensor dataflow/residency, output paths, ownership and initialization,
   parallelism, tile-family parameter names and constraints, and exact boundary/tail
   behavior. Multi-kernel and multi-phase structures are ordinary structures. Include
   explicit empty/no-op branches and all semantic outputs. Design chooses no final
   tile/grid values and no performance verdict.
6. **Record basis and assumptions.** Attach provenance to every structural decision and
   default. Evidence basis is informational, not a permission gate: a historical example
   can explain a choice but its absence cannot make a request infeasible. Every uncertain
   mechanism that the selected structure relies on gets a minimal early compile probe
   plan with a hypothesis, controls, expected observation, and a legal
   fallback/backtrack action.
7. **Write the complete brief.** Re-run the feasibility checks against the synthesized
   structure, then write temporary `brief.md` as ordinary Markdown with `AC-*`
   traceability as specified in [references/routing.md](references/routing.md). All
   structural decisions must be concrete. Only Implement-owned numerical values and
   probe execution may remain open.

## Semantic completeness checklist

The brief must handle these dimensions **from the requested semantics**, without
substituting a generic floating-point recipe:

- **Multi-output:** name every semantic output, its shape/dtype, storage and alias
  relationship, and its entry in the returned output mapping. A fused API's complete
  result tuple must not be collapsed to its first tensor.
- **In-place and accumulate:** distinguish new output, mutation, and read-modify-write;
  record initial values, ownership, duplicate-index behavior, initialization and return
  mapping. Request snapshot/restore of every mutable input between repeated launches,
  outside any measured interval, so each launch has single-launch semantics.
- **Zero extents and zero-launch:** derive the result from math. A truly empty no-op
  returns the required empty outputs with no JIT launch or memory access and with
  measurement `not_applicable`. A zero-length reduction can still have a nonempty
  identity result; ask if its identity or empty-domain semantics are ambiguous. Never
  impose a positive-extent gate. Preserve zero/no-op distinctions explicitly.
- **Exact integer and bool:** preserve bit patterns, signedness, width, overflow rules,
  comparison output and exact representation. Use exact/bitwise comparison where
  required; never route these semantics through floating tolerances or conversions.
- **Task-specific precision:** record per-variant and per-output reference evaluation
  precision, intermediate/accumulation policy, casts, rounding, overflow, tolerance and
  comparison method. Do not insert a universal dtype, reference precision or tolerance.
- **NaN, Inf and determinism:** state the input domain, propagation/generation rules,
  NaN and infinity comparison policy, signed-zero rule where relevant, and whether the
  user requires bitwise repeatability, merely mathematical equality, or permits
  reordering. Duplicate atomics and floating reduction order must be resolved against
  that determinism contract. These special values require explicit input and comparison
  rules.
- **Boundaries:** preserve true logical extents, padding identities, partial tiles,
  output guards, aliasing and the no-out-of-bounds rule for every input and mutable
  output, including empty tensors and multi-kernel phases.

## Defaults and questions

- Ask one short targeted question when a mathematical or required user fact is missing or
  ambiguous. Shape, dtype, reduction axis, output multiplicity, mutation, special-value
  behavior, and an explicit performance goal cannot be silently guessed.
- If the user did not specify a correctness reference, derive the independent reference
  from the exact math and mark the decision `agent_decision`. Use tolerances only when
  the task permits approximate comparison; otherwise specify exact comparison.
- Deterministic input generation is the default. Record generator, seed, draw order,
  casts, explicit values and special-value exclusions/inclusions with provenance.
- Contiguous row-major layout may be used only as a labelled default when the request
  leaves layout free. Contiguous layout is not a silent fix for an ambiguous
  transpose/layout request.
- If the request does not ask for performance, state **Performance: not requested** and
  measurement `not_requested` without asking a performance question. When performance
  is requested, derive task-specific defaults with provenance. If that requested
  objective is unclear, ask in plain language (for example, which result should be
  faster and by what task-level objective), without mentioning hardware mechanisms.

An uncertain mechanism is not proven infeasibility. A failed tile guess is not proven
infeasibility. When missing semantics prevent feasibility analysis, ask first; when a
complete mandatory clause contradicts an installed fact, give the infeasible response
rather than asking the user to choose hardware.

## Brief identity and revision contract

The brief defines semantic and structural identity only. Include the task identifier,
monotonic brief revision, superseded revision when applicable, all required semantic and
structural sections, per-decision provenance, and Implement-owned open numerical items
and early probes. Use provenance labels `user`, `installed_query`, `applied_compile`,
`historical_evidence`, `default`, or `agent_decision` as applicable.

The brief does not prescribe a kernel entry-point symbol, candidate protocol identifier,
or operator-specific validation magic word. Later stages attach content-derived identity
without changing the mathematical contract. Any brief change invalidates the later test's
`BRIEF_SHA256`. After candidate exposure, a brief change quarantines the old suite: the Design role
reissues the complete brief and a new independent Verify derives its test before candidate exposure.
Refreshing `BRIEF_SHA256` in a previously used test cannot continue the old suite.

### Structural backtrack

For a structural or brief-contract defect, Design **reissues the complete brief in
full**. Re-run capability query, route enumeration, and structural-pattern comparison
against the original request, user answers, and defect evidence; revise the failed
decision and re-derive every dependent section. Never patch only the route or one
residency rule while leaving a stale phase graph or constraints. For example, when a
whole-row resident live set cannot fit, compare and switch to a streaming structure,
then reissue the complete graph and constraints rather than shrinking the semantic row.

Keep stable constraint IDs unchanged when their meaning is unchanged. If a constraint's
meaning changes, give the constraint a new ID and record the superseded ID and reason.
Increment the brief revision and identify the superseded revision. Design never edits
kernel or test code and never overrides a later verification outcome.

## Hard boundaries

- No kernel source, test source, JIT decorator code, compilation, launch, final tile
  size, or final grid number. Tile families and symbolic constraints belong to Design;
  numbers belong to Implement.
- Design never reads Python assets under `skills/asctile-implement-operator/assets/`;
  that directory is Implement-owned reference material. Structural pattern guidance
  comes only from Design Markdown references.
- No hardware-mechanism questions to the user. Hardware choices are agent-owned and
  recorded with their basis.
- Verify every hardware/API fact relied upon against the installed package. Label
  cross-profile portability and lowering assumptions; do not promote them to facts.
- No mandatory pyasc checkout, pytest, repository fixtures, or IR/MLIR/AscendC workflow
  for the ordinary user.
- Missing semantics produce a targeted question. Installed contradiction produces an
  evidence-backed infeasible response. A missing worked example or unvalidated
  experience requires ordinary structural synthesis plus assumptions/probes, never a
  permission refusal and never a false supported claim.
