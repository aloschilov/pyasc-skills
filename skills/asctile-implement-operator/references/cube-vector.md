# Implement reference: Cube+Vector mix route

Use `cube-vector.md` **together with** `cube.md`: `cube.md` still owns the GM→L1→L0A/L0B
operand path, fp32 L0C accumulation, K-loop, grid, memory checks, and Cube tail rules.
`cube-vector.md` owns composition before, between, and after Cube phases. For `cube_vector`, load
`cube.md + cube-vector.md` first. Load `vector.md` **only when** a selected Vector phase uses a
mechanism whose contract is **not covered** by `cube-vector.md`—for example multi-output normalization,
axis/scalar reduction details, gather/scatter/reindex, atomics, or standalone transpose. Record
the uncovered mechanism and reason in the session handoff, then apply only the relevant Vector sections together with
both mixed-route references; do not suppress facts needed for correctness.

Facts carry provenance from the validated installed package (`pyasc-dev
1.1.1.dev20261123081345`), principally
`language/{memory_ops,prog_model_ops,binary_ops,unary_ops,shape_ops,utils}.py`,
`runtime/compiler.py` and the installed CV-strategy diagnostics. Recheck them if the
installed package changes.

These are installed composition capabilities and applied facts, not an operator registry
or a permission list. Manual `SplitByM` at `cv_ratio=2` is one applied example. Automatic
`cv_strategy`, SplitByN, FullVec, carried state, and multi-kernel phase graphs remain
available when the brief selects them and the required compile/runtime evidence validates
the actual mechanism.

For a manual mixed epilogue, read the module assumptions and relevant complete SplitByM/SplitByN
body in [assets/cube_vector.py](../assets/cube_vector.py); each already contains its complete Cube
reduction. Add [assets/cube.py](../assets/cube.py) only for a separate relevant mechanism such as
direct Cube output. These assets are readable adaptation material, not authority: `cube.md`, this
file, and the installed package decide API/legal questions. Revalidate local assumptions for the actual
dtype, shape, and active profile; the candidate adapts a body but never imports an asset.

## Route invariant and output boundary

A `cube_vector` program uses both pipes exactly where its phase graph declares them. Every
brief-mandated Cube contraction follows `cube.md`; every Vector operation executes in UB. Legal
graphs include Vector→Cube prologues, Cube→Vector epilogues, Cube→Vector→Cube pipelines,
parallel/interleaved phases, and one-kernel or multiple-kernel groupings with explicit ordering.
A direct Cube output bypasses only an immediately required Vector consumer, not unrelated Vector
work elsewhere in the graph. For one optional applied GEMM+bias+ReLU example, the path is:

```
A/B: GM → L1 → L0A/L0B → fp32 L0C accumulator
result: L0C → UB → (fp32 + broadcast bias) → ReLU → one fp16 cast → GM
bias: GM → UB (not BT)
```

A direct L0C→GM store, a `matmul`/`zeros_acc` bias operand, or `asctile.relu(acc)` on
L0C does not satisfy a brief that requires the Vector unit to perform that work. A cast
or copy through UB is not by itself proof of the epilogue: the specified add and ReLU
must consume the Cube result as UB operations. Conversely, `cv_ratio=1` with an unsplit
UB epilogue is still a legal Cube+Vector implementation; using both AIVs is a performance
choice, not the route-validity test.

The local-copy boundaries are narrower than a free-form memory graph:

- `L0C→UB` carries the completed fp32 result to Vector. `UB→GM copy_out` writes the
  epilogue result. Direct `L0C→GM copy_out` bypasses Vector and is therefore invalid when
  the brief requires a Vector epilogue.
- For a later Cube phase, use `UB→L1`, then `L1→L0A/L0B`; there is no `L1→L0C` or
  L1↔L1 shortcut. `distrib` is not supported on UB→UB copies.
- `SplitByM`/`SplitByN` apply only to L0C→UB. `JoinByM`/`JoinByN` apply only to UB→L1.
  `copy_out` has no `distrib` argument; GM output offsets/extents are handled separately.
- `FullVec0`/`FullVec1` are legal on L0C→UB and UB→L1 and deliver the whole tensor to
  the named Vector sub-block. Guard dependent Vector work/stores to that sub-block so the
  other AIV does not duplicate it.

### Applied FixPipe split/fusion restriction

Task-1 `FACT-FIXPIPE` completed nine real fresh-cache JIT compile probes on the installed
toolchain/current validated simulator profile. Plain SplitByM and SplitByN L0C→UB copies and an
unsplit fused ReLU+fp32→fp16 quantization control compiled. All six tested SplitByM/SplitByN
copies with fused ReLU, quantization, or both were rejected before kernel creation with:

```text
error: 'asctile.copy_fixpipe' op cannot have relu/quantize and dual destination enabled at the same time
error: failed to legalize operation 'asctile.copy_fixpipe' that was explicitly marked illegal
```

Therefore, in that recorded context, do not combine a SplitByM/SplitByN transfer with fused
ReLU and/or output quantization. Preserve the phase graph with a plain split followed by separate
legal UB operations/casts, use a legal unsplit fused path, or select another installed-legal
alternative. This is not a ban on splits, ReLU, quantization, or unsplit fusion independently.
The evidence is compile-only, not runtime correctness or NPU/profile portability. Another profile
or toolchain requires a fresh assumption/early compile probe rather than a universal gate.

## `cv_ratio` and same-task sub-block mapping

Installed `CompileOptions.cv_ratio` accepts only **1 or 2** on C310. Ascend950PR_9599 has
one Cube sub-core and two Vector sub-cores per AIC; `sub_block_num()` is unit-sensitive
(1 for Cube, and 2 for Vector at `cv_ratio=2`). `cv_ratio=2` does not replace a data
distribution mechanism, and an unsplit `distrib=None` copy does not manufacture disjoint
ownership for the two AIVs.

When both AIVs cooperate on one logical output tile, derive the logical task from the
unit-sensitive indices rather than treating raw AIV `block_idx()` as a second task:

```python
start = asctile.block_idx() / asctile.sub_block_num()  # sub-block-sensitive block_idx
step = asctile.block_num()                             # launched logical-task count
# If the installed block_num() is unit-sensitive instead, keep one unit:
# step = asctile.block_num() / asctile.sub_block_num()
for tile in range(start, tiles_num, step, unroll_factor=tile_uf):
    ...  # enumerate start + i * step for every logical task before adapting
```

Launch the grid for logical tasks, **not** `tasks * 2`, and retain `cube.md`'s positive
launch-bound and tile-coverage rules. Use `sub_block_idx()` only for the local half-tile
offset (and for a `FullVec*` selector), not to subtract from an already adjusted task
index. At `cv_ratio=1`, the same-task formula reduces to the ordinary Cube mapping.

Grid-index units are a required installed assumption, not a consequence of the formula. The
same-task mapping is correct only when `asctile.block_idx()` is **sub-block-sensitive** at
`cv_ratio=2` — each AIV unit observes its own index, so dividing by `sub_block_num()` collapses
the two AIVs of one AIC back to one logical task — while `asctile.block_num()` is the **launched
logical-task count**. If the installed `block_num()` is instead unit-sensitive, start and step
would be in different units and the step must become
`asctile.block_num() / asctile.sub_block_num()`. Re-query the installed block/sub-block index
semantics for the active profile and keep `start` and the step in **one unit**; do not rewrite
this documented formula blindly.

A coverage proof is required before adapting the traversal: when `tiles_num` is greater than the
launched logical block count, so the grid-stride loop actually wraps, enumerate
`start + i * step` for every logical task and show that every output tile is stored exactly once.
A step that is too large leaves tiles unwritten; a step that is too small stores tiles twice.

For manual distribution, with `half_m = base_m // 2` and `half_n = base_n // 2`:

| Mode | Per-AIV UB result | GM tile origin for sub-block `sb` | Bias GM origin |
|---|---|---|---|
| `SplitByM` | `[half_m, base_n]` | `[m_off + sb*half_m, n_off]` | `[n_off]` (same columns on both AIVs) |
| `SplitByN` | `[base_m, half_n]` | `[m_off, n_off + sb*half_n]` | `[n_off + sb*half_n]` |

A CV strategy inserts its corresponding store offset automatically; do **not** add the
`sub_block_idx()` term a second time inside that strategy.

The installed interpreter executes blocks/sub-blocks sequentially and makes its
`cv_strategy` override a no-op. It can help arithmetic debugging, but sequential
interpreter output is not evidence of parallel split/join synchronization or performance.
Do not import old blanket simulator core-count/deadlock restrictions from legacy notes;
use the recorded environment and actual compile/runtime evidence for the selected launch.

## Manual `DistribMode` versus a CV strategy

### Manual `distrib=` on local `copy`

This is the controllable form and the applicable choice when a split tail store needs
`real_shape`:

- `SplitByM`: 2-D source, M divisible by **2**, result `[M/2,N]`.
- `SplitByN`: 2-D source, N divisible by **32 elements**, result `[M,N/2]`.
- For either Split, omit `shape` or pass exactly that split result shape, never the full
  source shape.
- `JoinByM`/`JoinByN`: 2-D per-AIV UB source on UB→L1, with result shape doubled on the
  corresponding axis; omit `shape` or pass exactly the joined shape. Use distribution on
  UB→L1 at `cv_ratio=2`. Pair `SplitByM` with `JoinByM`, or `SplitByN` with `JoinByN`, when
  the halves must reconstruct one Cube operand. A Join is not needed merely to store to GM.
- `distrib=None` preserves the whole shape and applies no distribution. It is the natural
  unsplit choice at `cv_ratio=1`; at `cv_ratio=2`, do not mistake it for single-AIV
  selection or for disjoint ownership.

### Automatic `with asctile.cv_strategy(split)` — applied constraints

The following facts explain the platform contract and preserve applied developer evidence;
automatic CV still requires validation for the selected structure. The region accepts
**only** `SplitByM` or `SplitByN` and is intended for `cv_ratio=2`.
`FullVec*` and `JoinBy*` are not accepted as the region argument. Mark the L0C→UB copy and
its dependent UB operations; the compiler splits the copy, propagates the split through
supported elementwise/reduction/reshape/broadcast operations, adds the matching Join to a
UB→L1 copy, and adjusts a dependent UB→GM store offset.

The installed implementation resolves several contradictory legacy claims as follows:

1. **Omit `distrib=` inside the region.** An explicit `distrib` on a copy in a CV region is
   rejected (`'distrib' argument must be omitted inside the CV strategy`). Do not combine
   `with cv_strategy(...)` and `distrib=...` on the same transfer. Conversely, a plain
   L0C→UB copy *inside* the region is exactly how automatic splitting is requested; it is
   not an unsplit manual copy.
2. **Give a CV-managed store the full tile origin only.** The strategy adds the sub-block
   offset. Manual `+ sub_block_idx()*half` in that store double-offsets sub-block 1.
3. **A CV split store cannot use `real_shape`.** The installed apply pass rejects a
   propagated store having a real extent: `with real shape is not eligible for the CV
   strategy with splitting`. This is a CV-strategy restriction, not a blanket
   `copy_out(real_shape=...)` restriction. Moving a dependent store just outside the
   `with` block is not a workaround because CV results continue to propagate. Use manual
   distribution for a clamped split store, or use CV only where the entire static output
   tile is within the logical C extents.
4. **Split-compatible shapes are required throughout propagation.** The L0C→UB copy uses
   the full source shape. Other LocalTensor operands of an elementwise operation must
   have that same full logical shape. Reshape/broadcast/reduction must preserve the active
   split axis, and a reduction may not reduce that axis. For a broadcast epilogue operand,
   materialize the full-shape UB tile before combining it with the CV result; do not assume
   a bare 1-D bias will be reinterpreted independently per half.

For one implementation, choose one coherent style for each epilogue dependency chain.
Manual and CV are alternatives, not two annotations to stack on one copy. More involved
independent regions require their own compile evidence.

## Applied manual epilogue and tail-store pattern

Select the relevant complete body in [assets/cube_vector.py](../assets/cube_vector.py): each pairs
a complete Cube reduction with plain manual L0C→UB `SplitByM`/`SplitByN`, fp32 bias broadcast,
fp32 add and ReLU, one final cast, per-shard GM origins, and empty-shard guards. It assumes
`base_m` is even (SplitByM) or `base_n` divisible by 32 elements (SplitByN), and that the rank-2 UB
store's last dimension satisfies the separate 32-byte alignment rule. The rules that stay here:

- `real_shape` without `pad_value` on the UB bias load supplies zero padding, which is the
  additive identity. The Cube operand zero-padding rules remain those in `cube.md`; do not
  move `real_shape`/`pad_value` onto BT/L1/L0A/L0B loads.
- Every output tile origin must be a real logical tile, and any sub-block whose origin is beyond
  M/N must not store. For `SplitByN`, apply the analogous independent clamp to each sub-block's
  column extent and guard an empty column half, including its bias load.
- The M/N-versus-K padding rules and both K-divisibility conditions in `cube.md` apply unchanged
  to a mixed reduction: M/N pad lanes are discarded by the clamped stores, while K pad lanes
  multiply into real output lanes and require either a revalidated zero contribution on the
  active profile or both `k_L1` dividing `k` and `base_k` dividing `k_L1`.
- A CV-strategy epilogue is simpler only when no split store needs clamping: pre-stage the
  bias as fp32 broadcast to the **full** `[base_m,base_n]` UB shape, use a plain L0C→UB copy
  inside the region (no `distrib`), apply add→ReLU→cast, and store at `[m_off,n_off]` with no
  `real_shape`. A clamped split tail makes the manual distribution pattern the safer uniform
  choice; do not silently drop its output clamp to make CV strategy accepted.

## Vector numerics, UB shapes, and budgets

- A mixed-route phase that no asset covers is free-synthesized under the canonical
  [kernel declaration convention](../SKILL.md#kernel-declaration-convention). The complete mixed
  bodies use bare `range(...)`; load `vector.md` only under the conditional exception above.

- For the applied fp16 GEMM+bias+ReLU numeric contract, preserve the Cube result in
  **fp32** on L0C→UB, convert fp16 bias to fp32, perform `acc + bias` and then ReLU in
  fp32, and cast once to the required fp16 GM dtype after ReLU. An early fp16 cast is a
  different numeric choice and needs explicit brief/tolerance justification. Other briefs
  retain their own per-output evaluation and cast rules.
- `asctile.relu` supports fp16/fp32 in UB. When the brief selects ReLU after an additive
  operand, execute it on that declared UB result; no bias or activation is required otherwise.
  Although ReLU also supports L0C, that L0C form does not satisfy a required Vector phase.
- A per-column 1-D bias may be loaded into UB directly. For **manual** SplitByM, broadcast
  it to `[half_m,base_n]` on each AIV; for manual SplitByN, load each half at its own bias
  offset and broadcast to `[base_m,half_n]`. Do not broadcast a full result tile and then
  assume manual Split magically slices that separate operand.
- For **CV strategy**, the corresponding broadcast input instead has the full logical
  result shape, because the compiler slices dependent operands. Keep the manual-versus-CV
  broadcast distinction visible in source review and the `operator.py` literals/derivations.
- Rank-2+ UB GM loads/stores require the last local dimension aligned to **32 bytes**
  (16 fp16 or 8 fp32 elements); this is distinct from SplitByN's 32-element constraint.
  `real_shape` rank must equal the local rank and no extent may exceed the local shape.
- **Independent UB result stores:** establish preservation across successive stores, including the
  same writer, and physical boundary/guard safety through the final partial line for the active
  profile. Never pad or replace the exact supplied output storage; logical clamps alone establish
  neither obligation.
- Query UB capacity for the selected active profile; **253952 bytes** is only the validated
  Ascend950PR_9599 example. Count all simultaneously live per-AIV tiles: the split/full
  accumulator, every Vector operand/broadcast, live operation/cast intermediates, and any carried
  state. A Split reduces UB footprint only for tensors actually represented at the split shape.
  Compiler consumption plus `Launcher.check_memory_overflow`, for every variant, is
  authoritative; reduce tile/live-buffer choices rather than declaring structural failure
  from one overflow.

## Split/Join and carried-state concepts

A GEMM+bias+ReLU structure without recurrence needs no carried state. When a mix brief
does need it:

- Keep a loop-carried Vector accumulator/state explicitly in UB, normally fp32 where its
  numeric role requires it, and include it in the live UB budget for the whole loop.
  Give both its initialization and every back-edge value an explicit UB location rather
  than relying on `Auto` to reconcile the carried type.
- Keep the state partitioned in the same axis/half shape as the incoming L0C→UB Split.
  If the next Cube operation consumes the full state, reconstruct it with the matching
  same-axis UB→L1 Join and then copy L1→L0A/L0B. Split is not a substitute for a Join.
- Under CV strategy, a carried value must preserve the strategy's split axis/shape and be
  used only by compatible same-split regions. Use manual distribution when the algorithm
  needs different ownership or axis handling; do not flatten/index a full logical tile and
  assume the strategy will repair it.
- Avoid unrolling a genuinely serial carried-state loop without proving live ranges and
  dependencies. Use `gm_barrier=True` only for an actual GM write-then-read recurrence,
  not for UB-resident state or ordinary read-only GEMM inputs.

These are composition rules only; they do not change `cube.md`'s fp32 L0C
`matmul`/`matmul_acc` accumulation selection or K-loop lifetime rules.

## Source values and session handoff

For each variant, encode Implement-owned values as `operator.py` source constants, literal
tables, or runtime derivations, and summarize the complete effective mechanism in the ordinary
session handoff:

- actual `cv_ratio`, inferred/explicit `KernelType`, and the mechanism used:
  `manual_distrib`, `cv_strategy`, or `unsplit`;
- every actual `DistribMode`, Split/Join axis and source/result shapes, plus any `FullVec*`
  selector and its guard;
- logical task mapping (`block_idx()/sub_block_num()`), grid, and the per-sub-block GM
  output/indexed-operand origin equations;
- every declared phase edge, including L0C→UB, GM↔UB, and (if present) UB→L1; Vector operand
  staging/broadcast shapes; where each declared Vector operation and final cast execute; and
  their dtypes;
- UB load/store alignment, padding, per-sub-block `real_shape`/empty-store guard, and the
  reason a CV-managed store has no `real_shape`;
- Vector tile/live-buffer/working-set facts, carried-state layout if any, and all actual
  compile options including `reuse_alloc`/`vf_fusion` without promising a performance win.

A wrong offset, broadcast, dtype order, illegal local strategy combination, or tail extent
is a local defect: preserve the smallest failing variant, exact command/cache/source values,
and raw diagnostic log in the disposable sibling-temp location and session handoff. Evidence
that the brief's fixed distribution/dataflow cannot express a legal epilogue is structural:
Design reissues the complete brief and Implement synchronizes only temp `operator.py` before
fresh Verify. A brief that mandates CV strategy for every variant **and** forbids the manual
alternative while requiring clamped split stores is structurally contradictory; a candidate
merely using CV `real_shape` when the brief permits manual distribution is a local
implementation error.
