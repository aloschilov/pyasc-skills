# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube+Vector mixed GEMM+bias+ReLU reference kernels (AIC + AIV) for Implement to adapt.

Reference asset, NOT a runtime package: no ``launch``, no GM output allocation, no host
padding, no sibling import. The candidate ``operator.py`` inlines/adapts a body, owns the
single launch boundary, and receives Verify-supplied ``c_ptr``/``bias_ptr`` storage. Read
this together with ``references/cube.md`` (operand path, fp32 L0C accumulation, K loop,
grid, memory checks, Cube tail rules) and ``references/cube-vector.md`` (composition).

Declared phase graph for the applied GEMM+bias+ReLU example:

    A/B:  GM -> L1 -> L0A/L0B -> fp32 L0C accumulator        (Cube, complete K reduction)
    bias: GM -> UB                                            (Vector operand, NOT BT)
    out:  L0C -> UB (plain manual split) -> fp32 (+ broadcast bias) -> ReLU -> one fp16
          cast -> GM

A direct L0C->GM store, a ``matmul``/``zeros_acc`` bias operand, or ``asctile.relu`` on
L0C would bypass the mandated Vector phase; a cast or copy through UB alone would not
establish the epilogue either. The add and the ReLU consume the Cube result as UB
operations in fp32, and the ONLY cast to the output dtype is the final one after ReLU.

Manual distribution, not CV strategy. Each kernel uses ONE coherent style: a plain
``asctile.copy(..., location=UB, distrib=SplitByM|SplitByN)`` with an explicit
``distrib`` and no ``shape`` argument (omit it or pass exactly the split result shape).
``with asctile.cv_strategy(...)`` is deliberately absent: an explicit ``distrib`` inside
a CV region is rejected, and a CV-managed store cannot use ``real_shape``, which these
clamped per-shard tail stores require. Manual and CV are alternatives, never stacked.

Assumptions and restrictions (bind them at the call site; the bodies do not re-check):
  * ``cv_ratio=2`` with one Cube sub-core and two Vector sub-cores per AIC, so both AIVs
    cooperate on one logical output tile. The logical task index is
    ``asctile.block_idx() / asctile.sub_block_num()`` and the grid is launched for
    logical tasks, NOT ``tasks * 2``; ``sub_block_idx()`` is used only for the local
    half-tile offset. At ``cv_ratio=1`` the same formula reduces to the ordinary Cube
    mapping.
  * SplitByM requires ``base_m`` EVEN; the per-AIV UB result is ``[half_m, base_n]`` and
    both AIVs read the SAME bias columns at ``[n_off]``.
  * SplitByN requires ``base_n`` divisible by 32 elements (the split-result rule); the
    per-AIV UB result is ``[base_m, half_n]`` and each AIV reads its OWN bias columns.
  * Separately, every rank-2+ UB GM load/store needs its last local dimension aligned to
    32 bytes (16 fp16 or 8 fp32 elements); ``real_shape`` rank must equal the local rank
    and no extent may exceed the local shape.
  * Applied FixPipe restriction: in the recorded compile context, all six tested
    SplitByM/SplitByN copies with fused ReLU and/or quantization were rejected with
    ``'asctile.copy_fixpipe' op cannot have relu/quantize and dual destination enabled
    at the same time``. The split transfer here is therefore PLAIN, and add, ReLU and the
    output cast are separate UB operations. This is compile-only evidence, not a
    runtime-correctness or profile-portability claim.
  * these bodies assume positive dimensions ``m``, ``n``, ``k`` > 0; the grid is a
    positive ``block_num <= min(Launcher.get_core_num(), tiles_num)`` and indexing uses
    ``asctile.block_num()``/``asctile.block_idx()``. Loop form follows the applied Cube
    references (``range(..., unroll_factor=...)``); keep one form per kernel.

Empty extents are not one case. ``m == 0`` or ``n == 0`` is an EMPTY OUTPUT: the declared
``[m, n]`` output has no elements, so the host returns the supplied empty storage with no
launch, before deriving a positive grid. ``m > 0`` and ``n > 0`` with ``k == 0`` is NOT an
empty output: the ``[m, n]`` result is nonempty and every element must still be written —
GEMM+bias+ReLU over an empty contraction domain writes ``relu(bias)`` for every row of the
output. These bodies do not implement that case; they assume positive dimensions. A brief
that permits ``k == 0`` must select a K-zero branch before launch calculation and define the
identity/epilogue implementation (bias broadcast plus ReLU stored across the true ``[m, n]``
extent) that the candidate performs through the brief-defined execution path; it must not route
the required writes through the empty-output zero-launch no-access branch, and host-only writes
are never authoritative.

Grid-index units (REQUIRED assumption — the formula alone does not imply it). The same-task
mapping above is correct only when ``asctile.block_idx()`` is SUB-BLOCK-SENSITIVE at
``cv_ratio=2`` (each AIV unit observes its own index, so dividing by ``sub_block_num()``
collapses the two AIVs of one AIC back to ONE logical task) while ``asctile.block_num()``
is the LAUNCHED LOGICAL-TASK COUNT. The step in these bodies is ``asctile.block_num()``. If
the installed ``block_num()`` is instead UNIT-SENSITIVE (it counts AIV units), start and step
would be in different units and the step MUST become
``asctile.block_num() / asctile.sub_block_num()``. Do not rewrite this locally documented
formula blindly: re-query the installed block/sub-block index semantics for the active
profile and keep ``start`` and the step in ONE unit.
Coverage proof required before adapting: with ``tiles_num`` GREATER than the launched logical
block count (so the grid-stride loop actually wraps), enumerate ``start + i * step`` for every
logical task and show that every output tile is stored EXACTLY once — a step that is too large
leaves tiles unwritten, a step that is too small stores tiles twice.

M/N padding versus K padding (do not conflate them). The static padded local tiles pad all
three axes, but only the M/N pad lanes are harmless by construction: they are DISCARDED by
the clamped ``real_shape`` stores and never reach GM. A padded K lane is different — it
MULTIPLIES INTO REAL OUTPUT LANES through ``matmul_acc``, so this static-padded family is
valid only when out-of-extent K reads CONTRIBUTE ZERO. This asset requests no such zero (a
masked Cube load is unavailable on BT/L1/L0A/L0B), so that is an assumption to revalidate on
the ACTIVE profile, not a universal runtime claim: when the recorded evidence does not cover
the K tail of the actual shape, either revalidate that out-of-extent K reads contribute zero
on the active profile or use a legal structure that removes the out-of-extent K read at BOTH
K levels: ``k_L1`` DIVIDING ``k`` AND ``base_k`` DIVIDING ``k_L1``, i.e.
``ceildiv(k, k_L1) * k_L1 == k`` AND ``ceildiv(k_L1, base_k) * base_k == k_L1``.
``k_L1`` DIVIDING ``k`` ALONE IS NOT SUFFICIENT: the inner loop still runs
``ceildiv(k_L1, base_k)`` L0 slices per slab, so a ``base_k`` that does not divide ``k_L1``
READS PAST THE STAGED L1 SLAB even when the outer GM->L1 load is exactly in extent. Only
both conditions together prove that no out-of-extent K read exists at either K level.

Independent bank budgets: L0A (A operand tiles only), L0B (B operand tiles only), L0C
(fp32 accumulators), L1 (all live A/B staging tiles) and UB (the split accumulator, the
bias operand, its broadcast, and the live add/ReLU/cast intermediates) are budgeted
separately — never pool L0A+L0B. The applied Ascend950PR_9599/C310 example values are UB
253952, L1 524288, L0A/L0B 65536 each, L0C 262144, BT 4096 bytes; the queried active
profile plus ``Launcher.check_memory_overflow`` are authoritative.

Both bodies duplicate the Cube reduction on purpose: this asset defines no shared
non-jit helper and imports no sibling, and the reduction must stay visible in the
candidate source. Evidence boundary: disposable diagnostic probes compiled and ran
``gemm_bias_relu_split_m`` (not its sibling ``gemm_bias_relu_split_n``) on the
Simulator with ``Backend.Model`` / ``Ascend950PR_9599`` / arch ``c310``, using
diagnostic shapes only. This is not a Verify suite, not an NPU run, not a portability
claim, and not a boundary/OOB, performance, or publication claim.
``gemm_bias_relu_split_n`` is outside that six-body diagnostic scope and remains
unprobed in that environment, as does every other body not listed in NOTICE; revalidate
the actual shape, dtype and active profile before adapting.
"""

from asc.experimental import asctile


@asctile.jit
def gemm_bias_relu_split_m(a_ptr: asctile.GlobalAddress, b_ptr: asctile.GlobalAddress,
                           bias_ptr: asctile.GlobalAddress, c_ptr: asctile.GlobalAddress,
                           m: int, n: int, k: int,
                           m_L1: asctile.ConstExpr[int], n_L1: asctile.ConstExpr[int],
                           k_L1: asctile.ConstExpr[int],
                           base_m: asctile.ConstExpr[int], base_n: asctile.ConstExpr[int],
                           base_k: asctile.ConstExpr[int],
                           tile_uf: asctile.ConstExpr[int], m_uf: asctile.ConstExpr[int],
                           n_uf: asctile.ConstExpr[int], k_l1_uf: asctile.ConstExpr[int],
                           k_l0_uf: asctile.ConstExpr[int]):
    """``C = relu(A @ B + bias)`` with a manual SplitByM L0C->UB epilogue (cv_ratio=2).

    Ownership: both AIVs walk the SAME logical tile sequence from
    ``block_idx() / sub_block_num()``; sub-block ``sb`` owns rows
    ``[m_off + sb*half_m, m_off + (sb+1)*half_m)`` of the output tile.

    Guards: ``m_off < m`` and ``n_off < n`` dominate the whole sub-tile body before any
    accumulator creation, GM->L1/L1->L0 transfer, ``matmul_acc`` and epilogue, so an
    empty trailing nested sub-tile does no work; the per-shard guard ``m_sb < m`` then
    suppresses an empty store for a fully padded row half.

    Numerics: the Cube result stays fp32 through L0C->UB; the fp16 bias is promoted to
    fp32 and broadcast to ``[half_m, base_n]`` on each AIV; ``acc_ub + bias_2d`` and ReLU
    run in fp32; the single ``.to(asctile.float16)`` cast happens after ReLU, on store.
    """
    a_gm = asctile.global_tensor(a_ptr, [m, k])
    b_gm = asctile.global_tensor(b_ptr, [k, n])
    bias_gm = asctile.global_tensor(bias_ptr, [n])
    c_gm = asctile.global_tensor(c_ptr, [m, n])

    m_blocks = asctile.ceildiv(m, m_L1)
    n_blocks = asctile.ceildiv(n, n_L1)
    tiles_num = m_blocks * n_blocks

    half_m = base_m // 2  # SplitByM: base_m must be even; per-AIV result is [half_m, base_n]
    # Same-task mapping: the two AIV sub-cores of one AIC share ONE logical task walk.
    start = asctile.block_idx() / asctile.sub_block_num()
    sb = asctile.sub_block_idx()  # local shard selector only, never a second task index

    for tile in range(start, tiles_num, asctile.block_num(), unroll_factor=tile_uf):
        m_tile = (tile // n_blocks) * m_L1
        n_tile = (tile % n_blocks) * n_L1
        for i in range(asctile.ceildiv(m_L1, base_m), unroll_factor=m_uf):
            m_off = m_tile + i * base_m
            if m_off < m:  # guard dominates the entire sub-tile body
                for j in range(asctile.ceildiv(n_L1, base_n), unroll_factor=n_uf):
                    n_off = n_tile + j * base_n
                    if n_off < n:
                        # fp32 accumulator created once, OUTSIDE every K loop.
                        acc = asctile.zeros_acc([base_m, base_n], dtype=asctile.float32)
                        for outer_k in range(asctile.ceildiv(k, k_L1),
                                             unroll_factor=k_l1_uf):
                            k_off = outer_k * k_L1
                            a_l1 = asctile.copy_in(a_gm, [m_off, k_off], [base_m, k_L1],
                                                   asctile.TensorLocation.L1)
                            b_l1 = asctile.copy_in(b_gm, [k_off, n_off], [k_L1, base_n],
                                                   asctile.TensorLocation.L1)
                            for inner_k in range(asctile.ceildiv(k_L1, base_k),
                                                 unroll_factor=k_l0_uf):
                                ka = inner_k * base_k
                                a_l0 = asctile.copy(a_l1, [0, ka], [base_m, base_k],
                                                    asctile.TensorLocation.L0A)
                                b_l0 = asctile.copy(b_l1, [ka, 0], [base_k, base_n],
                                                    asctile.TensorLocation.L0B)
                                asctile.matmul_acc(acc, a_l0, b_l0)
                        # Plain manual L0C->UB split (no fused relu/quantize: FixPipe).
                        acc_ub = asctile.copy(acc, location=asctile.TensorLocation.UB,
                                              distrib=asctile.DistribMode.SplitByM)
                        # Both AIVs need the same per-column bias, only their row half.
                        bias_valid = (n - n_off).min(base_n)
                        bias_ub = asctile.copy_in(bias_gm, [n_off], [base_n],
                                                  asctile.TensorLocation.UB,
                                                  real_shape=[bias_valid])
                        bias_2d = bias_ub.to(asctile.float32).broadcast_to([half_m, base_n])
                        y_ub = asctile.relu(acc_ub + bias_2d).to(asctile.float16)
                        m_sb = m_off + half_m * sb
                        if m_sb < m:  # no empty store for a fully padded row half
                            store_m = (m - m_sb).min(half_m)
                            store_n = (n - n_off).min(base_n)
                            asctile.copy_out(y_ub, c_gm, [m_sb, n_off],
                                             real_shape=[store_m, store_n])


@asctile.jit
def gemm_bias_relu_split_n(a_ptr: asctile.GlobalAddress, b_ptr: asctile.GlobalAddress,
                           bias_ptr: asctile.GlobalAddress, c_ptr: asctile.GlobalAddress,
                           m: int, n: int, k: int,
                           m_L1: asctile.ConstExpr[int], n_L1: asctile.ConstExpr[int],
                           k_L1: asctile.ConstExpr[int],
                           base_m: asctile.ConstExpr[int], base_n: asctile.ConstExpr[int],
                           base_k: asctile.ConstExpr[int],
                           tile_uf: asctile.ConstExpr[int], m_uf: asctile.ConstExpr[int],
                           n_uf: asctile.ConstExpr[int], k_l1_uf: asctile.ConstExpr[int],
                           k_l0_uf: asctile.ConstExpr[int]):
    """``C = relu(A @ B + bias)`` with a manual SplitByN L0C->UB epilogue (cv_ratio=2).

    Ownership: the same-task walk as SplitByM, but sub-block ``sb`` owns columns
    ``[n_off + sb*half_n, n_off + (sb+1)*half_n)`` and reads its OWN bias columns at
    ``n_sb``. ``base_n`` must be divisible by 32 elements for the split result.

    Guards: ``m_off < m`` / ``n_off < n`` dominate the whole sub-tile body before any
    accumulator, load, ``matmul_acc`` or epilogue work. The per-shard guard ``n_sb < n``
    additionally wraps the bias load and the store, because an empty column half would
    otherwise compute a negative bias extent and an empty store.

    Numerics: identical to the SplitByM body — fp32 through L0C->UB, fp32 broadcast
    bias, fp32 add and ReLU, and exactly one output cast after ReLU.
    """
    a_gm = asctile.global_tensor(a_ptr, [m, k])
    b_gm = asctile.global_tensor(b_ptr, [k, n])
    bias_gm = asctile.global_tensor(bias_ptr, [n])
    c_gm = asctile.global_tensor(c_ptr, [m, n])

    m_blocks = asctile.ceildiv(m, m_L1)
    n_blocks = asctile.ceildiv(n, n_L1)
    tiles_num = m_blocks * n_blocks

    half_n = base_n // 2  # SplitByN: base_n divisible by 32 elements; result [base_m, half_n]
    start = asctile.block_idx() / asctile.sub_block_num()
    sb = asctile.sub_block_idx()

    for tile in range(start, tiles_num, asctile.block_num(), unroll_factor=tile_uf):
        m_tile = (tile // n_blocks) * m_L1
        n_tile = (tile % n_blocks) * n_L1
        for i in range(asctile.ceildiv(m_L1, base_m), unroll_factor=m_uf):
            m_off = m_tile + i * base_m
            if m_off < m:  # guard dominates the entire sub-tile body
                for j in range(asctile.ceildiv(n_L1, base_n), unroll_factor=n_uf):
                    n_off = n_tile + j * base_n
                    if n_off < n:
                        acc = asctile.zeros_acc([base_m, base_n], dtype=asctile.float32)
                        for outer_k in range(asctile.ceildiv(k, k_L1),
                                             unroll_factor=k_l1_uf):
                            k_off = outer_k * k_L1
                            a_l1 = asctile.copy_in(a_gm, [m_off, k_off], [base_m, k_L1],
                                                   asctile.TensorLocation.L1)
                            b_l1 = asctile.copy_in(b_gm, [k_off, n_off], [k_L1, base_n],
                                                   asctile.TensorLocation.L1)
                            for inner_k in range(asctile.ceildiv(k_L1, base_k),
                                                 unroll_factor=k_l0_uf):
                                ka = inner_k * base_k
                                a_l0 = asctile.copy(a_l1, [0, ka], [base_m, base_k],
                                                    asctile.TensorLocation.L0A)
                                b_l0 = asctile.copy(b_l1, [ka, 0], [base_k, base_n],
                                                    asctile.TensorLocation.L0B)
                                asctile.matmul_acc(acc, a_l0, b_l0)
                        # Plain manual L0C->UB split (no fused relu/quantize: FixPipe).
                        acc_ub = asctile.copy(acc, location=asctile.TensorLocation.UB,
                                              distrib=asctile.DistribMode.SplitByN)
                        n_sb = n_off + half_n * sb
                        if n_sb < n:  # empty column half: no bias load, no store
                            bias_valid = (n - n_sb).min(half_n)
                            bias_ub = asctile.copy_in(bias_gm, [n_sb], [half_n],
                                                      asctile.TensorLocation.UB,
                                                      real_shape=[bias_valid])
                            bias_2d = bias_ub.to(asctile.float32).broadcast_to([base_m, half_n])
                            y_ub = asctile.relu(acc_ub + bias_2d).to(asctile.float16)
                            store_m = (m - m_off).min(base_m)
                            store_n = (n - n_sb).min(half_n)
                            asctile.copy_out(y_ub, c_gm, [m_off, n_sb],
                                             real_shape=[store_m, store_n])
