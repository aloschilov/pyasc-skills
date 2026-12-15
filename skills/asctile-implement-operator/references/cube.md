# Implement reference: Cube route

Facts carry provenance from the validated installed package (`pyasc-dev
1.1.1.dev20261123081345`). Primary sources are `language/binary_ops.py`,
`creation_ops.py`, `memory_ops.py`, `shape_ops.py`, `global_tensor.py`, `range.py`,
`runtime/compiler.py`, and `asc/runtime/launcher.py`. Cube-transpose fusion
restrictions were also checked against installed pass diagnostics. Recheck the
installed package when it changes.

These are installed Cube capabilities and applied facts, not an operator registry or a
permission list. The brief selects the actual contraction, dataflow, output path, dtypes,
and variants; revalidate combinations not covered by the applied evidence.

Adaptable reference assets are [assets/cube.py](../assets/cube.py) for a complete Cube-only GEMM
body and the Cube bank helpers in [assets/tiling.py](../assets/tiling.py). They are reference
assets — readable adaptation material, not authority: the installed facts in this file and the
installed package decide every API and legal question, and the asset's explicit assumptions must
be revalidated for the actual dtype, shape, and active profile. The candidate inlines or adapts
the body; it never imports an asset.

## Cube memory model and legal data path

- The canonical operand path is `GM→L1→L0A/L0B`, followed by
  `L0A×L0B→L0C`. `copy_in(..., L1)` plus `copy(..., L0A/L0B)` makes the staging
  explicit. A direct `copy_in(..., L0A/L0B)` is also legal: the compiler's
  `add_split_cube_load` pass splits it into GM→L1→L0 internally.
- `copy` supports L1→L0A/L0B/BT, L0C→L1/UB, UB→L1, and UB→UB. It does not support
  L1↔L1 or L1→L0C. `copy_out` can store an L0C tile directly to GM; no L1 result
  staging is needed.
- `global_tensor` describes contiguous GM storage. Declare A, B, and C with their
  **true logical extents** and matching allocation strides, while local tile shapes
  remain compile-time constants. GM extents and offsets may be runtime scalars.
  Do not host-pad an allocation and then describe it with a different logical shape.
- For Cube-only GEMM, A is `[M,K]` in L0A-shaped slices, B is `[K,N]` in
  L0B-shaped slices, and the result accumulator is `[base_m,base_n]` in L0C.
  There is no host-side contraction and no non-Cube reimplementation of the K loop.

### Active-profile capacities and independent budgets

Query `get_platform_info(asctile.Platform(platform_name))` for the brief-selected active
profile and check actual compiler consumption with `Launcher.check_memory_overflow`, which derives
the active profile at runtime. The validated Ascend950PR_9599/C310 values below are an applied
example, not universal capacities or acceptance gates for another profile:

| Bank | Capacity (bytes) | Budget independently from |
|---|---:|---|
| UB | **253952** (248 KiB) | any planned UB live tiles; normally none for direct-output GEMM |
| L1 | **524288** (512 KiB) | all simultaneously live A/B staging tiles and other L1 tensors |
| L0A | **65536** (64 KiB) | A operand tiles only |
| L0B | **65536** (64 KiB) | B operand tiles only |
| L0C | **262144** (256 KiB) | live fp32 accumulators/results |
| BT | **4096** (4 KiB) | any Cube-side bias tiles |

L0A and L0B each have a separate 64-KiB budget; do **not** pool their footprints into
one 128-KiB limit. L1 is 512 KiB and UB is 248 KiB, not interchangeable
"about 256/512 KiB" allowances.

For initial sizing, a live `[r,c]` tile costs `r*c*itemsize` bytes in its own bank.
Thus one A slice costs `base_m*base_k*itemsize` in L0A, one B slice costs
`base_k*base_n*itemsize` in L0B, and one accumulator costs `base_m*base_n*4` in L0C.
Use the **actual GM→L1 load shapes**, plus every simultaneously live staging tile, for
L1. Multiply only by live copies justified by the loop/buffering structure; an unroll
factor is not an automatic, exact physical-buffer multiplier. These are sizing
heuristics, not acceptance: compiler-reported per-variant consumption and the six-bank
check are authoritative. If a tile overflows, first reduce tile sizes or unrolling;
one overflowing choice is not evidence that the brief is structurally infeasible.

## Accumulation and `matmul`/`matmul_acc`

- `matmul` and `matmul_acc` require compatible 2-D operands. On the applied fp16/fp16
  path, inputs produce an fp32 L0C result; Cube accumulation is fp32. `zeros_acc` likewise
  accepts only fp32 and creates the L0C accumulator. `hf32=True` is legal only for
  fp32 inputs, so keep it false for fp16 GEMM.
- Use `matmul` only when exactly one matrix product contributes to that output tile
  by construction. It returns a new L0C result.
- Use one `zeros_acc` followed by `matmul_acc` for a K-tiled reduction. Initialize the
  accumulator once **outside all K loops**, accumulate every L0 K slice into that same
  object, and store only after all K iterations.
- Select from the **dynamic accumulation behavior**, not the number of syntactic call
  sites. One `matmul_acc` statement inside a loop may execute many times and is still
  a multi-product reduction. Conversely, a loop whose trip count is not proven one
  must not overwrite a fresh `matmul` result on each iteration or attempt to sum
  separate L0C results with elementwise operations.

## Applied M/N-tiled, K-split GEMM structure

A complete adaptable body for this structure is [assets/cube.py](../assets/cube.py): true GM
descriptors, static padded local tiles, grid-stride output tiles, nested M/N base sub-tiles, one
fp32 `zeros_acc` accumulator outside both K loops, `matmul_acc`, and one clamped direct L0C→GM
store with a single cast. Tile sizes and unroll values are `ConstExpr`; `m`, `n`, `k`, tile
counts, and offsets are runtime. The rules that make the structure legal stay here:

- **Positive-K examples.** M or N zero gives an empty output and uses the declared zero-launch
  branch. For M,N positive and K zero, the brief must specify writes of zeros or `relu(bias)` to
  every output element, never the no-access empty-output branch. Under zero-trip loop semantics the
  zero-initialized accumulator would remain and the store/epilogue would follow, but zero-extent
  descriptors, zero-trip JIT lowering, and support for the actual accumulator/epilogue path are
  unestablished; loop syntax alone is not support evidence. Validate that path or select another legal
  structure that performs every required write.

- The `m_off < m` and `n_off < n` guards are semantic boundary conditions, not optional
  stores-only checks: each empty trailing nested sub-tile must skip accumulator creation, every
  GM→L1 and L1→L0 A/B transfer, every `matmul_acc`, and the store. Equivalent dynamic M/N loop
  limits are legal only when they exclude those empty origins before any load. Do not assume
  `m_L1=base_m` or `n_L1=base_n`; directed evidence must cover both `m_L1>base_m` and
  `n_L1>base_n`, partial first/last sub-tiles, empty trailing sub-tiles, grid>1, and outer/inner
  K trip counts greater than one.
- Keep `m_L1`/`n_L1` as whole numbers of base tiles and `k_L1` as a whole number of
  base-K slices for this regular structure. Derive launch bounds from the same tile equations:
  `tiles_num=ceildiv(M,m_L1)*ceildiv(N,n_L1)` and use a positive
  `block_num <= min(Launcher.get_core_num(), tiles_num)`. Kernel iteration must use
  `asctile.block_num()`/`block_idx()`, never a baked host core count. Every nonempty output tile
  must be owned once, with no gaps, duplicate stores, or empty out-of-range accesses.
- Select base M/N/K and the L1 K extent from the brief's dtype, alignment, capacity, and boundary
  constraints; there is no generic fp16 tile or unroll default. Any divisibility rule belongs to
  this particular regular structure rather than to every Cube graph. Check all active-profile banks
  and shrink values when actual consumption requires it.
- Budget the banks independently with `cube_base_k`, `cube_l1_k`, and `cube_accumulator_fits`
  from [assets/tiling.py](../assets/tiling.py), passing only the live copies the actual
  loop/buffering structure justifies.

The tile, launch-bound, and K-extent equations of this structure are:

```python
m_blocks = asctile.ceildiv(m, m_L1)
n_blocks = asctile.ceildiv(n, n_L1)
tiles_num = m_blocks * n_blocks
block_num = min(Launcher.get_core_num(), tiles_num)  # positive; indexing uses asctile.block_num()

# No out-of-extent K read at either level requires BOTH identities:
k_l1_divides_k = asctile.ceildiv(k, k_L1) * k_L1 == k
base_k_divides_k_l1 = asctile.ceildiv(k_L1, base_k) * base_k == k_L1
```

### Kernel declarations

Free synthesis follows the canonical [kernel declaration convention](../SKILL.md#kernel-declaration-convention).
The complete Cube example and bodies use bare `range(..., unroll_factor=...)`; recheck the
installed `range`, `matmul`, and `matmul_acc` signatures before relying on them.

### Buffering, loops, and options

- The project-convention `double_buffering=(tile_uf,m_uf,n_uf,k_l1_uf,k_l0_uf)`
  tuple is only five values passed to the corresponding `range(...,
  unroll_factor=...)`; the tuple is not an installed API object and does not by itself prove
  double buffering. Installed `unroll_factor` must be an integer at least 1.
  Derive the five values from the selected loop/live-range structure and capacity evidence;
  reduce unrolling under memory pressure rather than copying a frozen tuple. Budget every live
  tile and encode actual values in `operator.py` without claiming a universal performance win.
- Preserve outer-K GM→L1 staging followed by inner-K L1→L0 consumption. Use
  `gm_barrier=True` only for a real cross-iteration GM dependency, not as a general
  buffering switch. Read-only A/B and one-owner C tiles do not create such a dependency.
- For direct-output Cube-only GEMM, no L0C distribution is needed. Select and encode the
  brief-consistent `cv_ratio` in source; the installed default is not a route-validity requirement.
  Let `KernelType` be inferred unless the brief requires an explicit value, and make
  the resulting type plus all actual `CompileOptions` explicit in source and the session handoff. `matmul_cube_only` is available
  for explicit Cube-only compilation; do not confuse explicit compilation with accumulation selection.
  `reuse_alloc` accepts 0/1/2 and may trade performance for lower memory use. Keep
  debug/always-recompile settings out of delivered measurements unless required and
  fully disclosed in the session handoff. Encode per-tensor `l2_cache` policy in `operator.py` as well.

## Transpose placement and fusion boundary

A brief whose A `[M,K]` and B `[K,N]` already have the expected logical orientation needs
**no transpose operation**. `NONE`/`L1`/`L0` are useful design
labels for the three placements, not installed AscTile enum values.

When a different complete Cube brief does require transpose, use only a supported
single-purpose fusion chain:

- **L1 placement:** transpose the direct result of a GM→L1 load. The loaded L1 tensor
  must have exactly one user — the transpose — and no other load consumer. The
  transpose may feed one or more copy operations, provided every user is a copy to
  the **same** L0 destination location. This is an installed fusion constraint to recheck for
  the selected variant, not permission to assume arbitrary transpose placement.
- **L0 placement:** transpose the direct result of a local `copy` to L0A or L0B.
  Transpose on L0A/L0B is supported for copy results, not arbitrary resident tensors.
- Cube transpose fusion is **2-D only**. The generic `copy_in`+single-use `transpose`
  documentation admits 2-D/3-D/4-D fusion, but the Cube pass additionally rejects
  non-2-D Cube operands. The generic standalone-transpose rule therefore does not
  legalize standalone transpose on L1/L0A/L0B.
- Do not insert a standalone transpose after unrelated computation, reuse a transposed
  L1 tile for unrelated consumers, or assume that spelling `.transpose()` guarantees
  fusion. Recompute result shapes and copy offsets after the permutation and preserve
  the brief's declared GM layout.

## Cube tail handling and direct output

- `real_shape` and `pad_value` are **not supported on copy_in to BT, L1, L0A, or L0B**;
  they are legal only on UB/Auto.
  Supplying `pad_value` alone does not bypass the restriction: the installed wrapper
  internally supplies `real_shape=shape`. This prohibition also applies to a direct
  GM→L0A/L0B load even though the compiler later splits it.
- For the applied static-padded GEMM tail family, use plain GM→L1 `copy_in` with true GM
  descriptors and a static padded tile shape. On the validated simulator path, the tail
  GEMM with M=72, N=80, K=56 passed correctness with exact output extents and no
  recorded illegal-DMA diagnostics. This is compiled/runtime simulator evidence, not a
  proof based on interpreter semantics and not an NPU guarantee. Do not replace this
  with a masked Cube load, and do not claim arbitrary pad values are available on that
  path. Only valid M/N output extents are stored.
- Clamp only the **output store** with rank-2
  `real_shape=[min(base_m,M-m_off),min(base_n,N-n_off)]`. The runtime-scalar `.min`
  form avoids Python-only type reassignment in JIT tracing. `real_shape` must not
  exceed the local tile shape. Iterate only output tiles whose origins are within the
  logical M/N extents; padding does not justify launching an empty tile.
- For Cube-only GEMM, cast the completed fp32 accumulator to the required GM dtype and
  call `copy_out` directly from L0C, as in [assets/cube.py](../assets/cube.py). Do not add an
  L0C→UB hop, `DistribMode`, or `cv_strategy` to this direct path. UB may therefore be unused,
  but the 253952-byte UB bank is still included in compiler memory diagnostics.
- Prove both input-read and output-write boundaries in source. Correct values and GM
  output guards do not by themselves prove safe input reads. Encode the actual tail
  mechanism, padded local shapes, valid store extents, and K-loop trip equations per
  variant as source constants, literal tables, or runtime derivations in `operator.py`.

### M/N padding versus K padding

Do not conflate the three padded axes of a static padded local tile:

- **M/N pad lanes in the result** are discarded by clamped `real_shape` stores and do not become
  logical outputs. That discard does not prove input-read safety or physical store safety; establish both
  independently for the active profile and exact supplied storage/guards.
- **K pad lanes are not.** A padded K lane multiplies into real output lanes through
  `matmul_acc`, so the static-padded family is valid only when out-of-extent K reads contribute
  zero. No masked Cube load can supply that zero on BT/L1/L0A/L0B, so this is an installed
  assumption to revalidate on the active profile — not a universal runtime claim and not an NPU
  guarantee.
- **The legal alternative removes the out-of-extent K read at both K levels:** `k_L1` dividing
  `k` **and** `base_k` dividing `k_L1`, i.e. `ceildiv(k, k_L1) * k_L1 == k` and
  `ceildiv(k_L1, base_k) * base_k == k_L1`. `k_L1` dividing `k` alone is not sufficient: the inner
  loop still runs `ceildiv(k_L1, base_k)` L0 slices per slab, so a `base_k` that does not divide
  `k_L1` reads past the staged L1 slab even when the outer GM→L1 load is exactly in extent. Only
  both conditions together prove that no out-of-extent K read exists at either K level.
- When the recorded evidence does not cover the K tail of the actual shape, either revalidate the
  zero-contribution assumption on the active profile with an early probe, or satisfy both
  divisibility conditions and probe the selected variant.
