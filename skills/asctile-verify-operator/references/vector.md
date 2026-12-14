# Verify reference: Vector-route checklist

Apply this after the independent oracle and verification procedure are valid. API facts
carry provenance from the validated installed package (`pyasc-dev
1.1.1.dev20261123081345`), principally `language/memory_ops.py`,
`runtime/compiler.py`, and `asc/runtime/launcher.py`. This checklist adds verification
criteria, not new design choices.

Apply these checks to the Vector mechanisms and numeric contract actually selected by the
brief. This is an installed-capability checklist, not an operator registry or a restriction
to a previously demonstrated operator. Revalidate uncovered dtype/shape/profile variants.

## Route and structural checklist

- [ ] All operator compute is on UB `LocalTensor`s; GM descriptors use true logical
      extents. There is no `matmul`/`matmul_acc`, L0A/L0B/L0C residency, `DistribMode`,
      or `cv_strategy`. `cv_ratio` follows the declared specialization; installed default 1
      is not a route-validity requirement. `cv_ratio=2` is expressible, so require brief/source
      justification rather than misreporting it as an API impossibility.
- [ ] `copy_in` local shapes and reshape/broadcast result shapes are compile-time;
      runtime GM extents/offsets remain runtime. One-dimensional copies need no
      alignment; every 2-D+ UB local last dimension is 32-byte aligned. `real_shape`
      rank/extents match the local tile and never exceed it.
- [ ] Actual `@asctile.jit` and call-site options match the reported specialization.
      `vf_fusion` and `reuse_alloc` values are in their installed ranges; nonzero `vf_fusion`
      is conditional on the queried C310 compilation architecture and its installed default 0
      is not replaced by a route-fixed enabled value. L2 policy is reported per GM tensor.
      No `always_compile=True` or debug-only setting is silently used for delivered measurement.
- [ ] Compiler-reported consumption and `Launcher.check_memory_overflow` pass for the
      specialization each variant actually used. Do not infer per-variant cache counts
      from runtime scalar shapes; audit the actual specialization and its configuration.

## Coverage and boundary audit

- [ ] Prove from tile count, grid, and index equations that every logical output is
      produced the intended number of times, with no gaps, unintended overlap, or empty
      out-of-range tile. For grid-stride 1-D work, expect a logical tile count such as
      `ceildiv(N, tile)` and offsets `t * tile`; the final valid extent is
      `min(tile, N - offset)`.
- [ ] Each boundary load/store uses the brief's exact tail family and valid extent.
      Do not accept implicit GM clamping alone as proof of no out-of-bounds access.
      Full-tile accesses at/past an edge or simulator DMA/MTE boundary errors are defect
      evidence even when `assert_close` and output guards pass.
- [ ] Output guards, guard observability, per-launch poison, and storage-grouped restore follow
      the harness; this checklist does not copy their mechanics. Route-specific source/index proofs
      cover true extents and input-read safety separately, even when output values and guards pass.
- [ ] Tail/pad lanes have defined values where consumed. Reduction pads use the correct
      identity: sum 0, product 1; `reduce_max` uses `-inf` for floating dtypes and the minimum
      representable value for integer dtypes; `reduce_min` uses `+inf` for floating dtypes and
      the maximum representable value for integer dtypes. Other arithmetic cannot turn the chosen
      pad into NaN/Inf that reaches a valid output.
- [ ] Input generation, every output shape/dtype, reduction axes and `keep_dims`, broadcast
      axes, flattening order, mutation, and output cast match Design. Reference evaluation
      precision, final cast, exact/bitwise or tolerance method, and `atol`/`rtol` come from
      the brief for each output and real element; do not impose a universal fp32/fp16 rule.

## Mechanism-specific semantic audit

- [ ] For normalization, audit the complete output set against independent oracles.
      `layer_norm(input, gamma, beta, epsilon, output_rstd=True)` requires gamma and beta and
      returns `(output, mean, rstd)` by default; `output_rstd=False` makes the third result
      variance, except that the installed C220 contract ignores the flag and returns rstd.
      Output has input shape/dtype, while mean and rstd/variance are fp32 with the installed
      1-D/2-D shapes. `rms_norm(input, gamma, epsilon)` requires gamma and returns one tensor.
      Reject discarded/misordered mean, rstd, or variance outputs and missing gamma/beta even
      when the normalized output alone passes.
- [ ] For reductions, reconstruct axes, axis-versus-scalar dtype legality, `keep_dims`, output
      rank/shape, and real tail coverage. Check identity pads (sum 0, product 1; `reduce_max`:
      `-inf` for floating dtypes or the minimum representable integer value; `reduce_min`:
      `+inf` for floating dtypes or the maximum representable integer value)
      and every partial-tile/multi-tile combine. The combine owner, association/order,
      intermediate precision, empty-domain identity, and determinism must match the brief; a
      single-tile-only candidate is incomplete when the logical extent needs multiple tiles.
- [ ] For transpose, distinguish standalone from fused movement. Standalone transpose is 2-D UB
      with every shape extent a multiple of 16 for 2-/4-byte elements or 32 for 1-byte elements;
      a direct single-use `copy_in` transpose can use the installed fused 2-D/3-D/4-D path.
      Verify permutation, output shape/layout, offsets, and actual fusion chain rather than
      rejecting all higher-rank transposes or accepting arbitrary standalone resident transposes.
- [ ] For gather, scatter, and reindex, audit index integer dtype/rank, offsets, static trailing
      extents, flattened local indexing, result shape/dtype, and logical/physical padding.
      Gather `check_bounds=True`/`num_indices` and its out-of-bounds `pad_value` implement the
      declared domain; checked scatter skips out-of-bounds writes, while unchecked operations
      need a proof of validity. Last-dimension GM gather/scatter is not implemented. Duplicate
      scatter writes follow the brief's explicit order/final-winner contract, never an assumed
      atomic accumulation or deterministic order.
- [ ] For `atomic_add`/`atomic_max`/`atomic_min`, audit int16/int32/fp16/bf16/fp32 support,
      matching src/dst dtype, UB source, offsets, duplicate behavior, and initialization.
      Floating or otherwise order-sensitive updates require the brief's ordering/tolerance and
      determinism evidence. Exact integer accumulation still follows its declared overflow and
      bitwise determinism contract; a sequential interpreter result is not scheduling evidence.
- [ ] For every in-place/accumulate operation, prove initial GM values and owner, accumulator
      initialization, reads before writes, aliases, duplicate ownership, and returned semantic
      output mapping. Verify restores every mutable tensor before each launch outside measured
      intervals and checks each result against the original-state single-launch oracle before
      the next restore. Determinism is checked per declared variant, never inferred from one run.

## Source, specialization, and observation audit

For compiled variants, reconcile `operator.py` source constants, literal tables, and runtime
derivations with that specialization; for runtime verification, also reconcile observable test
output for:

- grid/launch bounds and kernel use of `asctile.block_num()`/`block_idx()`;
- actual tile family/shapes, loop nesting/order, `unroll_factor`, `gm_barrier` where
  relevant, tail strategy and valid extents;
- `vf_fusion`, `reuse_alloc`, `cv_ratio`, per-tensor `l2_cache`, and all other options;
- complete `ConstExpr` set vs runtime scalars, dtype/internal accumulation, seed and draw
  order, cache directory and truthful cache-warm state;
- For runtime verification, use identical declared initial tensors, kernel, grid, tile and options
  for warmup and measured launches; follow the harness's restore → poison → synchronize preparation
  and check every output against the single-launch oracle before restoration. Raw measurement
  follows the task contract, never a route-fixed count or threshold.
- For runtime verification, compare attempted and real launches observed through the harness-owned
  validated observation path with the JIT call sites that `launch` reaches for the variant. An
  attempt in a declared zero-launch variant is a candidate contract failure; a declared-launch
  variant without an observed real launch is host-side substitution of the UB-compute route. The
  harness owns detector validity and its unknown-variant control; this checklist adds no copy of
  them.

A candidate-caused disagreement among source values, actual specialization, and observable
behavior is `VERIFY_CANDIDATE_FAIL`/exit 1. A tested-source hash mismatch or missing/stale
Verify evidence is `INVALID_VERIFY`/exit 2. Neither permits Verify to repair the candidate.
Preserve observable per-variant output even when variants legitimately share one compiled
specialization.

## Defect routing

Before routing any defect, apply Verify SKILL.md's controlling-logical-episode cap gate. The
controlling episode owns the retry budget across children; exhaustion stops edits and returns raw
evidence without persisted records or user-output changes.

- **Local:** incorrect offset/grid/tile/unroll/option, missing valid extent or identity
  pad, UB overflow, rank/broadcast mistake, candidate input/output/mutation/guard handling
  or source/specialization mismatch, or other error fixable while preserving every structural
  brief field. Return the smallest failing variant and evidence to Implement.
- **Structural:** the brief requires a non-UB Vector computation, an unsupported GM↔UB
  path, impossible fixed-extent alignment/tiling, or another dataflow/residency choice
  that no legal local source derivation can satisfy. Return installed-package evidence to
  Design for a complete brief reissue; Implement must then synchronize `operator.py` before
  re-verification.
- **Not a defect yet:** an invalid Verify oracle, wrong environment/command, incomplete
  observable output, or non-reproduced observation. Correct or repeat only the verification;
  do not alter or request alteration of implementation on that evidence.
