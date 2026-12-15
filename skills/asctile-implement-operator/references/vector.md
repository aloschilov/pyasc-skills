# Implement reference: Vector (AIV) route

Facts carry provenance from the validated installed package (`pyasc-dev
1.1.1.dev20261123081345`). Primary sources are `language/memory_ops.py`,
`global_tensor.py`, `range.py`, `reduction_ops.py`, `shape_ops.py`, `unary_ops.py`,
and `runtime/compiler.py`. Recheck the installed package when it changes.

These are installed Vector capabilities and applied facts, not an operator registry or a
permission list. Use only the mechanisms required by the complete brief, and revalidate
any dtype/shape/profile combination that the applied evidence does not cover.

Adaptable reference assets for this route are [assets/elementwise.py](../assets/elementwise.py),
[assets/reduction_broadcast.py](../assets/reduction_broadcast.py),
[assets/rowwise.py](../assets/rowwise.py), and the Vector helpers in
[assets/tiling.py](../assets/tiling.py). They are reference assets — readable adaptation material,
not authority: the installed facts in this file and the installed package decide every API and
legal question, and each asset's explicit assumptions must be revalidated for the actual dtype,
shape, and active profile. The candidate inlines or adapts a body; it never imports an asset.

## Route and GM ↔ UB data path

- Pure Vector compute operates on UB `LocalTensor`s. `copy_in(..., location=Auto)`
  resolves to UB; global tensors describe contiguous GM storage. Do not introduce
  `matmul`/`matmul_acc`, L0A/L0B/L0C residency, `DistribMode`, or `cv_strategy`.
- `global_tensor(ptr, shape, l2_cache=True)` accepts runtime GM extents. Its declared
  shape must be the **true logical extent**, not a padded allocation. `l2_cache` is a
  per-tensor bool; choose and encode the policy in `operator.py` rather than assuming one policy fits all data.
- `copy_in` local `shape` is compile-time (`int`/`ConstExpr`); GM shapes and offsets may
  be runtime. Omitting local `shape` loads a scalar. One-dimensional copies have no
  alignment restriction; 2-D+ UB copies require the local last dimension to be a
  32-byte multiple (16 fp16/bf16, 8 fp32/int32, 32 int8 elements).
- `copy_in(..., real_shape=r, pad_value=v)` loads only `r` and fills the rest with `v`;
  `copy_out(..., real_shape=r)` stores only `r`. `real_shape` has local-tensor rank and
  cannot exceed static local shape. If `real_shape` is present without `pad_value`, the
  installed API defaults the pad to zero; without either, pad lanes are uninitialized.
- Never rely on implicit GM clamping for the boundary proof. Iterate only logical tiles,
  give each load/store its exact valid extent, and do not launch empty tiles. Full-tile
  accesses at or beyond the GM edge can produce illegal DMA even when values and output
  guards happen to pass.

## Flat elementwise mapping

Use the brief's selected mapping. [assets/elementwise.py](../assets/elementwise.py) is a complete
contiguous-slab body with wholly in-extent interior tiles and **at most one masked tail**. A
grid-stride traversal is synthesized when selected; it is an ownership alternative, not a hidden
kernel fragment to copy.

For either mapping, derive a positive launch grid inside `launch`, ordinarily
`block_num = min(Launcher.get_core_num(), ceildiv(n, tile))` or a smaller source-derived choice.
Use the selected kernel's actual name. Never bake a queried host core count into kernel indexing.
Builtin `min` maps to `PlainValue.min` for runtime scalars in the installed JIT; recheck that
mapping. For `out = a + b`, zero is the neutral pad, but every iteration bound and `real_shape`
must still exclude empty/out-of-extent access.

### Sub-block worker mapping, grid-index units, and host coverage

Re-query index/count units for the selected `cv_ratio` and active profile. Two conditional models
have different dense worker equations; neither mixed-route evidence nor the formula itself selects
one:

- **Shared parent, `S` sub-blocks per parent.** With local sub-block index `sb`, use
  `worker = block_idx * S + sb`; with the installed intrinsics this is the asset expression
  `asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()`.
- **Unit-enumerated (sub-block-sensitive) `block_idx()`.** Each Vector unit already has a distinct index, so use
  `worker = asctile.block_idx()`. Multiplying and adding the sub-index again creates sparse IDs,
  not collisions, and leaves coverage gaps.

Let `W` be the launched worker count **in worker units**. Independently of the worker-index
semantics, convert each actual launch/count source to `W`: use `parents*S` if it counts parents,
and leave it unchanged if it counts workers. Worker IDs must be dense and unique over `[0,W)`;
use that same `W` for host launch coverage and grid stride, keeping index and count derivations
in the same unit.

- **Contiguous slab:** `slab = tile * iters`, `base = worker * slab`. Require `W*slab >= extent`,
  disjoint worker windows, and an idle-worker guard before any load/store. Host coverage is
  sufficient; these bodies need not read `asctile.block_num()`.
- **Grid-stride:** set `start = worker` and `step = launched_worker_count = W`, then enumerate
  `t = worker + i * W` while `t < ceildiv(n, tile)`. Each access uses
  `valid = min(tile, n - t * tile)`, including clamping the last tile. Prove disjoint complete
  coverage, avoid empty tiles, and never substitute a raw count with unqueried units or a baked
  core count.

This is not the mixed-route logical-task formula in `cube-vector.md`, which divides by
`sub_block_num()` and requires its own wraparound proof. Unqueried units or an unproven host
coverage derivation remain open assumptions, not properties inherited from an asset.

### Kernel declarations

Free synthesis follows the canonical [kernel declaration convention](../SKILL.md#kernel-declaration-convention).
The observed Vector loop spelling is `asctile.range(...)`; recheck its installed signature and the
builtin-`min` scalar mapping before relying on them.

## Exact tiling, grid, loops, and options

- Query `get_platform_info(asctile.Platform(platform_name)).ub_size` for the brief-selected
  active profile (253952 bytes on the validated `Ascend950PR_9599` profile) and
  `Launcher.get_core_num()` at run time. A conservative initial elementwise
  budget is `tile * itemsize * live * uf <= ub_size - reserve`, where `live` includes all
  simultaneously live inputs, outputs, and temporaries. This is a sizing heuristic, not
  the acceptance check: compile and run `Launcher.check_memory_overflow` on actual
  compiler consumption.
- One-dimensional tiles need no legal alignment, but a 32-byte-aligned size is a useful
  initial choice. For 2-D tiles, align the **local** last dimension and use `real_shape`
  for the true row width. For a narrow contiguous reduction, a legal alternative is one
  contiguous 1-D load followed by `reshape`; `reshape` preserves element count and uses
  static shapes.
- `asctile.range(..., unroll_factor=uf)` requires integer `uf >= 1` (installed default 1).
  Start with the brief's loop structure, budget higher unrolling against all live tiles,
  and encode the final value in `operator.py`. Use `gm_barrier=True` when iterations depend on prior GM
  writes; the barrier prevents cross-iteration load/store reordering and is not a general tuning
  switch.
- `vf_fusion` accepts 0/1/2, has installed default 0, and is C310-only when nonzero. Query the
  selected compilation architecture and enable nonzero fusion only when the brief and actual compile/runtime
  evidence justify the choice. Encode the effective value in source; do not impose an enabled default or
  claim a universal performance win.
- `reuse_alloc` accepts 0/1/2 (default 0) and may reduce memory at a performance cost.
  Prefer shrinking tile/unroll first; if reuse is needed, pass the chosen option at the selected
  shape's call site and encode the final value in `operator.py`. JIT options may be supplied at the decorator or call
  site and are part of the compiled specialization.
- Select `cv_ratio` from the complete brief and evidence and encode the final value in source. The installed default is 1
  and the compiler accepts 1 or 2; neither value is a route-validity test. There is no L0C
  transfer for `DistribMode`/`cv_strategy` to split on a pure-Vector route.
- Encode actual grid, tile shapes, loop order, `uf`, `vf_fusion`, `reuse_alloc`, L2 flags,
  `cv_ratio`, tail mechanism, and the complete `ConstExpr` set per variant as source constants,
  literal tables, or runtime derivations in `operator.py`. Runtime scalar
  values do not by themselves create distinct JIT specializations; do not build smoke or
  Verify validity around a guessed cache-entry count.
- Pure initial-sizing and scheduling helpers — `align_up`/`align_down`, `ceildiv`,
  `elems_per_align_unit`, `positive_grid`, `ub_tile_elems`, and `contiguous_schedule` — are in
  [assets/tiling.py](../assets/tiling.py). They take explicit capacities, core counts, shapes, and
  itemsizes, never query hardware, and are not an acceptance oracle;
  `Launcher.check_memory_overflow` on the real compilation remains authoritative. `tail_of` and
  `tail_class` remain available for an explicitly selected tail-classification need, not default
  reading.

## Reduction, normalization, shape, and mutation correctness

Apply these facts only when the brief selects the corresponding operation and its complete
output/precision contract. An operation's presence here is neither mandatory nor sufficient
evidence for an unprobed variant. Re-query the installed source/signature for each actual
dtype/shape/architecture combination.

### Reductions, identity pads, and multi-tile combine

- Axis `reduce_sum` accepts int32/int64/fp32; scalar whole-tile sum accepts
  int64/fp16/fp32. Axis `reduce_max`/`reduce_min` accept int8/int16/int32/int64/fp16/
  bf16/fp32; their scalar paths exclude int8 and bf16. `reduce_prod` is fp32-only on the
  axis path and has no scalar path. Promote fp16/bf16 accumulation to fp32 only where the
  selected API and task precision require it; cast as the output contract requires.
- Pad with the consuming reduction's identity: sum 0, product 1; `reduce_max` uses `-inf` for
  floating dtypes and the minimum representable value for integer dtypes; `reduce_min` uses
  `+inf` for floating dtypes and the maximum representable value for integer dtypes. This
  identity-padding rule also applies to each partial tile. If padded lanes enter other arithmetic, choose a value that keeps that arithmetic
  defined and prevents padded NaN/Inf from reaching a valid output; never rely on an omitted
  pad becoming zero.
- `keep_dims=True` retains each reduced axis as size 1; false squeezes it. A no-axis
  reduction returns a scalar where that operation exposes a scalar path. Make output rank,
  store shape, broadcast axes, and the different axis/scalar API behavior explicit in source and the session handoff.
- `asctile.softmax` supports fp16/fp32, 1-D or 2-D, reducing the whole 1-D tile or each
  2-D row; use it only when those installed shape/dtype semantics match the brief.
- When a logical reduction exceeds one legal UB tile, implement partial tiles and an explicit
  multi-tile combine. Preserve every real tail, use the correct identity for empty physical
  lanes, and specify association/evaluation order, intermediate precision, owner of the final
  combine, and whether deterministic or bitwise-repeatable results are required. Do not treat
  a missing combine example as infeasibility or assume floating reassociation is permitted.
- Complete adaptable bodies for last-axis and axis-0 sum/max, including the streaming combine with
  the operation's real combinator, single-owner axis-0 strips, and vector/scalar broadcast, are in
  [assets/reduction_broadcast.py](../assets/reduction_broadcast.py). The dtype, identity, and
  combine rules above remain authoritative for every adaptation. Those bodies implement
  floating-point contracts only: an integer adaptation is a joint redesign of accumulator dtype,
  every partial conversion, the identity, the combinator, the overflow contract, and the final
  cast — not an identity substitution.

### Multi-output normalization

The installed contracts are:

- `layer_norm(input, gamma, beta, epsilon, output_rstd=True)` requires both gamma and beta and
  returns `(output, mean, rstd)` in that order by default. With `output_rstd=False`, the third
  result is variance. Output has input shape/dtype; mean and rstd/variance are fp32, with shape
  `[A]` for 2-D `[A,R]` input and `[1]` for 1-D input. Input/gamma/beta support fp16/bf16/fp32;
  inputs rank above two are rejected. On C220, the installed docstring says `output_rstd` is
  ignored and rstd is always returned, so an architecture-independent variance output requires
  an explicit alternate graph or contradiction analysis.
- `rms_norm(input, gamma, epsilon)` requires gamma and returns one normalized tensor with input
  shape. Input and gamma support fp16/fp32 and rank is at most two.

Map every result to its declared semantic output, GM destination, shape/dtype, and independent
oracle; never discard mean/rstd/variance or confuse rstd with variance. Load gamma/beta at their
true logical extents and account for padded lanes. The fused operation is optional when the brief
permits a decomposed legal graph, but decomposition must preserve epsilon placement, precision,
all outputs, and architecture-specific semantics. Row-resident and streaming softmax/RMSNorm
bodies, with their residency capacity conditions, are in
[assets/rowwise.py](../assets/rowwise.py); the installed contracts above stay authoritative, and
the asset's residency formulas must be checked against the queried active profile.

### Transpose, gather, scatter, and reindex

- Standalone `transpose` supports only 2-D UB tensors, with both shape extents multiples of 16
  for 2-/4-byte elements or 32 for 1-byte elements. A single-use transpose of a direct `copy_in`
  result may fuse into data movement and supports 2-D/3-D/4-D forms without those standalone
  shape restrictions. Restrict only the mechanism actually used; recompute permutation, result
  shape, offsets, GM layout, and all consumers. Cube-specific transpose rules remain narrower.
- `gather(src, offsets, dim, index, check_bounds=True, num_indices=None, pad_value=None)` gathers
  GM subtensors using a rank-1 integer UB index. Trailing source dimensions must be static and
  last-dimension gather is not implemented. With bounds checking, invalid indices produce
  `pad_value`; without it, the caller must prove validity. `num_indices` limits real indices.
  The UB result follows index/trailing-source dimensions, has source dtype, and aligns/pads its
  last local dimension to 32 bytes. Distinguish that physical padding from semantic outputs.
- `scatter(src, dim, index, dst, offsets, check_bounds=True, num_indices=None)` writes matching-
  dtype UB subtensors to GM. Its index/rank/static-trailing-dimension restrictions parallel
  gather; checked out-of-bounds writes are skipped and unchecked writes require a validity proof.
  Duplicate-index ordering/final-winner semantics are not established by the signature. Preserve
  the brief's required order or use a legal accumulation mechanism instead of assuming scatter
  is deterministic or is an atomic sum.
- `reindex(src, index)` gathers individual elements from a flattened UB source, returns source
  dtype with index shape, and accepts integer indices of any rank. Prove every flattened index is
  in range and distinguish this local operation from GM subtensor gather.

### Atomics, in-place ownership, and determinism

- `atomic_add`, `atomic_max`, and `atomic_min` take `(src, dst, offsets)`, accept
  int16/int32/fp16/bf16/fp32, require matching source/destination dtypes, and relocate src to UB.
  Prove offsets and destination extents. For duplicate indices, use the semantic atomic operation
  rather than unordered scatter. Exact integer addition can be order-independent within the
  declared overflow contract; floating addition and repeated atomics require an explicit ordering,
  tolerance, and determinism decision rather than an assumption of bitwise stability.
- Every in-place or accumulate contract identifies initial GM values and their owner, accumulator
  initialization, reads before writes, write/duplicate ownership, alias rules, and the returned
  semantic-output mapping. Initialize max/min/sum state from the mathematical identity only when
  the brief's empty/domain semantics permit it. Snapshot and restore every mutable tensor before
  repeated correctness/measurement launches, outside measured intervals, and compare each launch
  with the original-state single-launch oracle.
- Make explicit in source and the session handoff whether repeated launches and multi-tile/atomic/reduction execution require bitwise
  determinism or only task-approved comparison. Do not infer deterministic scheduling from a
  sequential interpreter, a correct sample, or an installed API signature.

### Physical store-line ownership (profile-dependent)

Logical disjointness does not establish physical store-line safety. Recorded whole-line
diagnostics are profile-dependent, not a universal 32-byte overwrite rule. For independently
written stores, derive the active-profile geometry from itemsize, actual GM base address, row
pitch, element offset/strides, potential line sharing, and each writer's store order. Prefer
whole-line ownership where feasible, including sufficiently wide single-owner reduction strips.

Exclusive ownership or only one writer is not enough. Establish active-profile evidence for both:

- **Preservation across successive stores:** every earlier logical lane survives every later store
  to its physical line, whether the stores have the same writer or different writers.
- **Physical boundary/guard safety:** physical writes stay within the true supplied payload, with
  adjacent data and guards unchanged through the final partial line, including size-one and
  shared-line-boundary stores.

If whole-line ownership is impossible, use a legal single-owner/store schedule or wider owning
window and prove both obligations. Never pad or replace the supplied tensor, and never return a
slice of a candidate-owned padded allocation: the candidate fills the identical supplied tensor.
Verify's device-observability requirements apply to that exact supplied storage and its guards;
host-only copies or guards are not device evidence.

Hoist invariant loads when the brief's dataflow permits. Keep immutable tile values, all auxiliary
outputs, index tensors, mutable state, and live temporaries inside the queried active-profile UB
budget. For each variant, prove coverage, boundary extents, output set/shape/dtype, ownership, and
numeric/determinism semantics before using ticks for any comparison.
