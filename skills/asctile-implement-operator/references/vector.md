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

Use the brief's selected mapping. A complete adaptable body for the contiguous-slab form — one
contiguous slab per worker, wholly in-extent interior tiles, and exactly one masked tail — is
[assets/elementwise.py](../assets/elementwise.py). The grid-stride form below is the equally legal
alternative when the brief's ownership wants per-tile stride instead of per-worker slabs. Whichever
mapping is selected:

- Inside `launch`, choose `block_num = min(Launcher.get_core_num(), ceildiv(n, tile))` (or a
  smaller positive, source-derived choice) and launch the selected kernel with that grid, under
  whatever name the adapted or synthesized body actually has. A grid-stride body derives its
  stride from the launched grid (`asctile.block_num()` converted to the installed worker unit
  as described below), never from the host value as a baked constant; a contiguous-slab body
  indexes by worker and may not read `asctile.block_num()` at all — see
  the worker-mapping section below.
- A runtime-scalar clamp may use builtin `min`; the installed JIT maps builtin `min` to
  `PlainValue.min` for scalars. Recheck that mapping on the installed package.
- For `out = a + b`, zero padding is neutral and only valid lanes are stored. A contiguous
  slab or per-core-row mapping is also valid only when its per-block iteration bounds and
  `real_shape` exclude every empty/out-of-extent access; derive slab length from the exact
  same loop count.

The grid-stride form, shown here as a mapping fragment rather than a complete kernel, keeps the
coverage and tail proof direct:

```python
tile_count = asctile.ceildiv(n, tile)
# Derive BOTH start and step in worker units for the installed index model:
#   shared-parent-block model: worker = block_idx() * sub_block_num() + sub_block_idx()
#   unit-enumerated model:     worker = block_idx()
# launched_worker_count is the launched grid converted to the SAME worker unit
# (for example block_num() * sub_block_num() only if block_num() counts parent blocks;
#  block_num() only if block_num() counts launched workers).
start = worker
step = launched_worker_count
for t in asctile.range(start, tile_count, step, unroll_factor=uf):
    offset = t * tile
    valid = min(tile, n - offset)
    a = asctile.copy_in(a_gm, [offset], [tile], real_shape=[valid], pad_value=0)
    b = asctile.copy_in(b_gm, [offset], [tile], real_shape=[valid], pad_value=0)
    asctile.copy_out(a + b, out_gm, [offset], real_shape=[valid])
```

### Sub-block worker mapping, grid-index units, and host coverage

Two installed index models exist and they are not interchangeable. Which one is active is an
installed fact: re-query the installed package for the selected `cv_ratio` and active profile
rather than inferring it from a formula. This file states the consequence of each model and
never claims one universal formula.

- **Shared-parent-block model.** `asctile.block_idx()` is the index of the parent block and is
  observed identically by every Vector sub-block of that block, while `asctile.sub_block_idx()`
  distinguishes the sub-blocks (`0 … sub_block_num() - 1`). Only under this model is the asset
  expression `asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()` correct:
  the multiplication needs a **shared parent block index** precisely because `sub_block_idx()`
  distinguishes units, and it yields one worker id per (block, sub-block) pair.
- **Unit-enumerated model.** `asctile.block_idx()` is sub-block-sensitive: each Vector unit
  already observes its own distinct index, so it already enumerates individual units. Such an
  index must not be multiplied again: multiplying it by `sub_block_num()` and adding
  `sub_block_idx()` produces unique but **sparse** worker ids, not collisions. Sparse ids
  violate the dense `[0, launched_workers)` assumption — ids inside the launched range are
  skipped and larger ids can exceed it — leaving coverage gaps. Under this model the legal
  dense enumeration is `worker = asctile.block_idx()`.

Under either model the requirement is the same: **dense, unique worker enumeration** over
exactly the workers the launch provides, plus a **host worker count and host coverage
derivation in the same unit**. Count `launched blocks * sub_block_num()` workers under the
shared-parent-block model and the launched units only under the unit-enumerated model. A host
count derived in one unit and an enumeration computed in the other silently leaves worker
windows uncovered or addresses ids outside the launched worker range, even though every
individual store is clamped.

Slab sizing and grid-stride sizing carry different obligations. The slab bodies derive
`slab = tile * iters` and index `base = worker * slab`; they may not read
`asctile.block_num()` at all, so their coverage is a host-side obligation: the launched worker
count times the per-worker slab must cover the true logical extent (`active * slab >= length`),
each worker must own one disjoint window, and a worker whose window starts past the true extent
must neither load nor store. The grid-stride fragment above is the alternative that reads the
launched worker count as its stride. Derive **both its start and stride in worker units**:
`start = worker`, `step = launched_worker_count`, with `worker` computed for the installed
model and `launched_worker_count` converted from the launched grid to the same worker unit.
Do not use raw `asctile.block_idx()` and `asctile.block_num()` without establishing their
units: under the shared-parent-block model, `block_idx()` is a shared parent index; if
`block_num()` also counts parent blocks, feeding both raw as start and step makes the Vector
sub-blocks of a parent run the same tiles — duplicating work and stores — while undercounting
workers, so the worker-unit values are
`start = block_idx() * sub_block_num() + sub_block_idx()` and
`step = block_num() * sub_block_num()`. Under the unit-enumerated model they are
`start = block_idx()` and `step = block_num()`, each already in worker units. Never bake a
queried host core count into either form.

This is **not** the mixed-route same-task formula in `cube-vector.md`, which divides by
`sub_block_num()` to collapse the two AIVs of one AIC back to one logical task; do not impose
that mixed-route formula on a pure Vector route, and do not assume `sub_block_num()` is 1 here
without checking the installed package.

An unstated unit or an unproven host coverage derivation is an open assumption to re-query on
the installed package, never a property inherited from an asset body.

### Kernel declaration convention (free synthesis)

When no asset covers a mechanism, the candidate is synthesized from the brief and the installed
contracts, so the declaration convention is stated here instead of in a duplicated kernel body:

- a kernel is a module-level function decorated with `@asctile.jit`, called only from `launch`;
- GM operands arrive as `asctile.GlobalAddress` pointers and become tensors through
  `asctile.global_tensor(ptr, shape)` declared at the true logical extents;
- compile-time values — tile extents, unroll factors, planned trip counts, flags — are
  `asctile.ConstExpr[int]` parameters, while runtime extents stay plain `int` scalars;
- the loop form is the installed `asctile.range(...)` with integer `unroll_factor >= 1`, driven
  by the indexing intrinsics the selected mapping actually uses (`asctile.block_idx()` and,
  when the mapping needs the launched count, `asctile.block_num()` in their installed units)
  rather than a baked host core count. Recheck the
  installed `range` signature and the builtin-`min` scalar mapping before relying on them.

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
  `elems_per_align_unit`, `positive_grid`, `ub_tile_elems`, `contiguous_schedule`, `tail_of`, and
  `tail_class` — are in [assets/tiling.py](../assets/tiling.py). They take explicit capacities,
  core counts, shapes, and itemsizes, never query hardware, and are initial-sizing helpers rather
  than an acceptance oracle; `Launcher.check_memory_overflow` on the real compilation remains
  authoritative.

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

Logically disjoint writes are not the same as physical store-line ownership. Upstream observed
on a real NPU that a `copy_out` moves whole 32-byte lines, so clamped stores sharing one line
can corrupt each other: with size-one fp32 result stores only one value per 32-byte line
survived, a masked tail store from a 32-byte-aligned address still wrote the whole final line,
successive stores from the same block into a line already written clobbered earlier lanes, and
a 148-byte store physically moved 160 bytes. Whether that behavior holds here is
**profile-dependent**: the recorded diagnostic runs in this repository are Simulator
`Backend.Model` runs, and they do not generalize to NPU hardware or to any other profile.
Re-derive ownership for the active profile instead of assuming either answer.

Before adapting a body whose stores are written independently, derive the physical store
geometry rather than assuming it:

- the output dtype and itemsize, so one line is `32 / itemsize` elements;
- the actual GM byte offset of every store — tensor base address, row pitch, and each store's
  element offset — and the strides that connect them, so the line index of each store is known;
- which workers can reach the same line, and the order in which one writer's individual stores
  reach their lines.

Prefer **whole-line ownership** where feasible: for independently written reduction result
vectors, size the owning window so one worker writes whole 32-byte lines it alone owns (for
example a `[tile_rows]` result vector whose store width is a multiple of the 32-byte unit),
rather than letting several workers write separate lanes of one line.

Exclusive ownership or absence of a second writer is **not sufficient evidence**. Require
active-profile evidence — from a probe, or from a proof valid for the active profile — for
**both** obligations below, including same-writer ordering and supplied-output guard
integrity:

- **Preservation across individual stores.** Every logical lane written by an earlier store
  retains its required value after each later store that touches the physical line, including
  successive stores by the same writer/block (same-writer ordering) and any shared-line
  boundary between writers. Exclusive ownership alone proves neither preservation nor the
  boundary safety below.
- **Physical boundary safety.** Physical line movement neither writes outside the supplied
  output's true extent/guarded supplied storage nor corrupts adjacent lines or guards; this
  includes a store boundary that falls inside a line shared with another writer (shared-line
  boundary), size-one stores such as a one-element result store or `tile_rows == 1`, and the
  final partial line at the end of the true extent, which a clamped tail store may still move
  in full (for example the observed 148-byte store physically moving 160 bytes). Absence of a
  second writer reaching the line does not prove this boundary safety.

When whole-line ownership is not reachable inside the supplied true-extent output, use another
legal ownership strategy — single-owner strips, a store schedule that keeps exactly one writer
per line, or a structure that widens the owning window — instead of padding the output, and
still establish both obligations above for the chosen strategy. Never allocate, pad, or replace
the Verify-supplied output storage to align lines, and never return a sliced copy of a
candidate-owned padded allocation: the candidate fills the identical supplied tensor. Preserve
Verify's device-observability requirements for the exact supplied storage and its guards;
host-only guards or host-only copies are not device-boundary evidence.

Hoist invariant loads when the brief's dataflow permits. Keep immutable tile values, all auxiliary
outputs, index tensors, mutable state, and live temporaries inside the queried active-profile UB
budget. For each variant, prove coverage, boundary extents, output set/shape/dtype, ownership, and
numeric/determinism semantics before using ticks for any comparison.
