# Verify reference: Cube+Vector-route acceptance checklist

Apply this checklist **on top of** `cube.md`, `harness.md`, and the selected backend
reference, after the independent oracle and verification procedure are valid. For
`cube_vector`, load `cube.md + cube-vector.md + harness.md` plus that backend reference first.
Load `vector.md` **only when** a selected Vector phase uses a mechanism whose audit contract is
**not covered** here—for example multi-output normalization, multi-tile reductions,
gather/scatter/reindex, atomics, or standalone transpose. Record the uncovered mechanism/reason
and apply its relevant checks together with this checklist; needed Vector facts cannot be hidden
by a loading restriction. This is an acceptance audit, not an implementation recipe.

API expectations below carry provenance from the validated installed package
(`pyasc-dev 1.1.1.dev20261123081345`), including `memory_ops.py`, `prog_model_ops.py`,
`runtime/compiler.py`, the CV-strategy pass diagnostics, and the interpreter's explicitly
sequential sub-block model. Recheck the installed package if it changes.

Apply these checks to the Cube+Vector structure selected by the brief. Manual `SplitByM`
at `cv_ratio=2` is an applied example, not an operator registry or a restriction on other
installed-legal mechanisms or multi-kernel phase graphs.

## 1. Route and declared Vector-phase validity

- [ ] Every brief-mandated Cube contraction follows `cube.md`; no host or Pure-Vector GEMM
      substitutes for it. The graph may contain Vector→Cube prologues, Cube→Vector epilogues,
      Cube→Vector→Cube pipelines, and parallel/interleaved phases in one or multiple ordered
      kernels. Host pre/post-processing is not a substitute for required UB operations.
- [ ] Each declared Cube→Vector edge carries its completed L0C result through **L0C→UB** with
      the declared dtype/cast. Each Vector→Cube edge uses the declared GM↔UB and UB→L1→L0A/L0B
      path, including any same-axis Join. Every brief-mandated Vector operation consumes its
      declared UB input in the declared order; operation set and order come from the phase graph,
      not an operator name or fixed epilogue template.
- [ ] Every operand consumed by a Vector phase follows its brief-declared GM/UB residency,
      broadcast, initialization, and ownership. A transfer or cast without the specified UB
      computation does not establish that phase; conversely, no particular bias, activation, or
      normalization sequence is required unless the brief declares it.
- [ ] Cube-only, host-side, or direct-L0C→GM bypass of a brief-mandated Vector phase is a
      candidate route-substitution failure with `VERIFY_CANDIDATE_FAIL`/exit 1 even if values pass.
      Pure-Vector substitution for a brief-mandated Cube contraction is likewise route substitution.
      A second kernel is valid when the declared
      phase graph uses it and the required operations still execute in their mandated pipes.
      Missing required work is not repaired by calling the variant numerically `correct`.
- [ ] `cv_ratio` is actually 1 or 2 and matches the actual compiled specialization and
      observable test output. `cv_ratio=2` is not accepted as proof of Vector work by itself.
      Conversely, an unsplit `cv_ratio=1` UB epilogue is route-valid when the mandated operations
      really execute there; two-AIV engagement is not a validity requirement.
- [ ] `operator.py` source constants/derivations, the actual compiled specialization, and
      observable test output expose the mechanism and Vector path: `cv_ratio`, manual
      `distrib`/CV strategy/unsplit, `DistribMode` and split axis, sub-block mapping, Vector
      operand staging and broadcast, operation locations/dtypes, and output-store handling.

## 2. Strategy consistency and legal distribution

Audit the actual source/lowered specialization, not merely option names.

- [ ] **Manual distribution:** each `SplitByM` is on L0C→UB with even M and result
      `[M/2,N]`; each `SplitByN` is on L0C→UB with N divisible by 32 elements and result
      `[M,N/2]`. An explicit local `shape`, if present, is the split shape, not the source
      shape. `distrib=None` is not reported as a split.
- [ ] **Join/back-to-Cube:** every UB→L1 `JoinByM`/`JoinByN` has a 2-D per-AIV source and
      the corresponding doubled result shape. When a split result re-enters Cube, its Join
      uses the same axis and is followed by L1→L0A/L0B; no L1→L0C, L1↔L1, or distributed
      UB→UB path is invented. A Join is not required for an ordinary UB→GM epilogue store.
- [ ] **`FullVec*`:** the selected whole-tile sub-block and its guard agree with the actual
      Vector work/store. The other AIV does not duplicate output or an intended one-AIV
      Join. No UB-size saving is claimed for whole-tile delivery.
- [ ] **CV strategy:** the region argument is only `SplitByM` or `SplitByN`, with
      `cv_ratio=2`. The L0C→UB copy has the full source shape and **omits** `distrib=`.
      Any explicit `distrib` on a copy inside the region is a defect, not a second way to
      request the same split. `FullVec*`/`JoinBy*` is not accepted as the region argument.
- [ ] CV propagation stays within supported elementwise/reduction/reshape/broadcast and
      L0C→UB, UB→L1, UB→GM operations. Elementwise LocalTensor operands have the required
      full logical shape; the active split axis is not changed, broadcast, or reduced.
      A full-shape broadcast operand is not confused with manual per-half staging.
- [ ] A CV-managed store uses only the full tile origin; it does not add a manual
      `sub_block_idx()` half offset. The candidate has not stacked CV and manual
      distribution on one transfer or otherwise double-applied a split.
- [ ] Any CV-dependent UB→GM store with `real_shape` is rejected as a valid implementation:
      the installed pass reports `with real shape is not eligible for the CV strategy with
      splitting`. Merely moving the dependent store outside the lexical `with` block is
      not accepted as proof of avoiding propagation. Manual-distribution stores are audited
      separately and are not subject to this CV-only ban.
- [ ] If no Split/Join is used, the route/source audit identifies the path as unsplit and
      the source proves ownership/synchronization. `cv_ratio=2` plus an unguarded whole-tile
      copy is not assumed to give the AIVs disjoint work.
- [ ] Respect Task-1's applied compile-only FixPipe restriction on the recorded installed
      toolchain/profile: plain SplitByM and SplitByN and unsplit ReLU+quantization were compile
      controls, while all six split copies with fused ReLU, quantization, or both were rejected.
      The exact diagnostic is `cannot have relu/quantize and dual destination enabled at the same time`.
      A candidate using that combination needs a legal plain-split/separate-UB or unsplit
      structure when the brief permits one. Do not ban either operation independently, treat the
      compile rejection as runtime correctness evidence, or generalize it to another profile/NPU
      without a fresh probe. If the brief mandates precisely the rejected combination and forbids
      every legal alternative, ownership is structural; otherwise the candidate's choice is local.

## 3. Sub-block ownership, operand mapping, and boundaries

- [ ] For a two-AIV cooperative tile, the logical task is derived consistently with
      `block_idx()/sub_block_num()` and the launch grid counts logical tasks, not
      `tasks*2`. `sub_block_idx()` is used for the half offset/FullVec selection, not to
      create a second logical tile. Cube-only ownership/K-loop checks from `cube.md` still
      pass.
- [ ] For manual SplitByM, sub-block `sb` owns rows beginning at
      `m_off + sb*(base_m/2)`. For manual SplitByN, its columns begin at
      `n_off + sb*(base_n/2)`. Every output and row/column-indexed Vector operand follows the
      brief's corresponding origin, extent, layout, and broadcast mapping. The candidate's
      equations, actual shapes, and stores agree; no overlap, gap, double-offset, or cross-half
      access is hidden by a passing test.
- [ ] Every manual output store clamps to the **per-sub-block** valid extent, not merely
      the full-tile extent. `real_shape` has the local rank, does not exceed the local
      tile, and writes no padded result lanes. A sub-block whose origin is outside the logical
      output is guarded from an empty store; output guards are not treated as proof of input
      safety.
- [ ] Rank-2+ UB GM load/store local last dimensions meet the **32-byte** alignment rule.
      This check is distinct from SplitByN's 32-element rule and is checked for the actual
      variant dtype and tile, including a column half.
- [ ] Every GM operand consumed by a Vector phase stays within its brief-declared logical
      extents. A tail UB load uses a valid origin/extent and the operation's declared padding
      identity; zero is not universally imposed on non-additive operations. No
      `real_shape`/`pad_value` appears on BT/L1/L0A/L0B loads. The Cube in-flight zero-padding
      and true-extent proofs from `cube.md` remain intact.
- [ ] Every declared tail variant exercises the same required Vector phase semantics as the
      primary variant; there is no primary-only Vector path with an undeclared Cube-only or
      host tail fallback. A CV design that cannot clamp a split tail is not accepted merely
      because primary full tiles pass.

## 4. Numerics, residency, and capacity acceptance

- [ ] L0C→UB and every Vector operation preserve the brief's per-variant/per-output evaluation
      precision, operation order, intermediate casts, rounding/overflow rule, final output cast,
      and tolerance. No fixed accumulator dtype, input dtype, activation order, or reference
      precision is inferred from a prior operator. An unexplained cast or reordering that changes
      the declared reference is a numeric defect even if sampled inputs happen to pass.
- [ ] Manual per-half broadcast shapes for every Vector operand match the actual per-AIV result
      (`[base_m/2,base_n]` or `[base_m,base_n/2]`) or the brief's distinct broadcast semantics.
      A separate full-shape broadcast is not assumed to be sliced by a manual Split. CV
      full-shape broadcast handling is checked against the strategy's propagation instead.
- [ ] Every brief-declared Vector operation executes on its declared UB input in the declared
      order, and the final cast/store comes from the required UB result. Any UB→L1 Join used by
      a later Cube phase preserves the full operand shape/dtype and is included in the
      route/source audit.
- [ ] Compiler-reported UB/L1/L0A/L0B/L0C/BT consumption passes the queried capacities for the
      actual active profile using `cube.md`; **UB 253952 bytes** and the other C310 values are
      recorded examples, not universal limits. UB accounting includes accumulator, every Vector
      operand/broadcast, live Vector intermediates, every auxiliary output, output cast, and
      carried state at their **actual** full or split shapes; `cv_ratio=2` alone is not treated
      as proof of halved UB usage.
- [ ] Reported carried state, if any, has an explicit UB location at initialization and
      every back edge, a stable split layout, and its live footprint included. A later Cube
      consumer has the matching same-axis Join. `gm_barrier=True` is present only for a
      genuine GM recurrence, not as a substitute for UB-state synchronization.
- [ ] No claim of split/join correctness rests solely on the installed interpreter: its
      sub-blocks run sequentially and its `cv_strategy` override is a no-op. Legacy blanket
      simulator core-count/deadlock claims are not accepted as installed-package facts;
      require valid recorded-environment compile/runtime evidence for the actual launch.

## 5. Source, specialization, observation, and defect routing

- [ ] For each compiled variant, reconcile `operator.py` source constants, literal tables, and
      runtime derivations with that specialization and memory metadata; for runtime verification,
      also reconcile observable test output for `KernelType`, `cv_ratio`, strategy style, all
      Split/Join modes, grid/sub-block mapping, Vector operand residency/broadcast, operation
      order/dtypes, Vector tile shapes, carried state, output extents, `reuse_alloc`/`vf_fusion`,
      and cache state. Runtime checks warmup and every measured output against the single-launch
      oracle before restoration.
- [ ] Output poison, guard observability, storage-grouped snapshot/restore, launch/no-access
      observation, and the unknown-variant control follow the harness without a copy here. For
      runtime verification, a declared-launch variant requires an observed real launch; host-only
      output is route substitution and a candidate failure.
- [ ] Every brief variant, including primary/tail variants when declared, has applicable
      independent compile/memory evidence; runtime verification adds warmup and every
      measured-output correctness and guard evidence, plus the selected backend's raw measurement
      and task-contract reproducibility evidence only when the task requests measurement. Numerical success never
      erases a route, ownership, out-of-bounds, or stale source/specialization defect.

A candidate-caused disagreement among source values, actual specialization, and observable
behavior is `VERIFY_CANDIDATE_FAIL`/exit 1. A tested-source hash mismatch or missing/stale
Verify evidence is `INVALID_VERIFY`/exit 2, not evidence for an Implement edit.

For a validly observed failure, first apply Verify SKILL.md's controlling-logical-episode cap gate.
The controlling episode owns the retry budget across children; exhaustion stops edits and returns
raw evidence without persisted records or user-output changes. Preserve the reproducer and route
ownership as follows:

- **Local → Implement:** a wrong half origin/extent, Vector operand offset/broadcast, operation
  order, illegal local Split/Join shape, accidental `distrib` inside CV, double CV store offset,
  CV `real_shape` misuse when the brief permits manual distribution, UB overflow, or a
  source/observation mismatch that can be fixed without changing the brief. Return the smallest
  failing variant, exact command/environment/cache, actual source values and specialization,
  first error/log, and expected-versus-observed evidence. Verify does not patch the candidate.
- **Structural → Design:** the brief's fixed route/dataflow/distribution cannot legally
  deliver the Cube tile to the required Vector phase or respect the brief's boundaries. One
  concrete example is a brief that both mandates CV splitting for every variant and forbids
  the manual alternative while requiring clamped split stores. Design reissues the complete
  brief and re-derives dependent fields; Implement then synchronizes **`operator.py`** before a
  fresh Verify run.
- **Uncertain → Verify triage:** reduce the case and recheck oracle validity, installed
  package facts, actual specialization, and ownership proof. A single tile overflow, an
  unverified simulator restriction, or one illegal candidate option is not by itself proof
  that no legal source derivation exists.
