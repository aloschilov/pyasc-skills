# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube+Vector mixed GEMM+bias+ReLU complete reference kernels.

Reference asset, not a runtime package: no ``launch``, host output allocation/padding,
shared runtime helper, or sibling import. Select the relevant complete SplitByM or
SplitByN body. ``references/cube.md`` owns Cube rules and empty-extent semantics;
``references/cube-vector.md`` owns composition and task/shard mapping.

Phase graph: ``A,B: GM -> L1 -> L0A/L0B -> fp32 L0C``; bias ``GM -> UB``; result
``L0C -> UB manual split -> fp32 add/broadcast -> ReLU -> one fp16 cast -> GM``.
A direct L0C store or L0C bias/ReLU would bypass the required Vector phase. Manual
split and CV strategy are alternatives; these plain split transfers precede separate
UB operations under the applied FixPipe restriction in the route references.

Assumptions: positive ``m,n,k`` and launch-derived logical-task grid; SplitByM needs
even ``base_m`` and both AIVs read shared valid bias columns, while SplitByN needs
``base_n`` divisible by 32 elements and each AIV guards/reads its own bias columns.
Rank-2 UB last dimensions separately satisfy 32-byte alignment. Whole empty M/N
sub-tile guards dominate all work; per-shard guards suppress invalid accesses/stores.

The observed same-task mapping is ``block_idx()/sub_block_num()`` with
``block_num()`` as logical-task step. Re-query index/count units and prove every
wrapped logical task is stored exactly once. Use bare
``range(..., unroll_factor=...)`` as in these complete bodies and the canonical
kernel declaration convention. Budget independent L0A/L0B/L0C/L1/UB live sets from
actual shapes and active-profile compiler consumption.

M/N clamping discards result lanes only and proves neither input-read nor
physical-store safety. K tails require revalidated zero contribution or both
``k_L1`` dividing ``k`` and ``base_k`` dividing ``k_L1``; see ``references/cube.md``.

Evidence boundary: recorded disposable ``Backend.Model`` / Ascend950PR_9599 / c310
probes covered ``gemm_bias_relu_split_m`` only; ``gemm_bias_relu_split_n`` and other
profiles remain unprobed there. This is not a Verify suite, not an NPU run, not a
portability claim, and not a boundary/OOB, performance, or publication claim.
Revalidate the selected body and active profile.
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
