# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube-only GEMM reference kernel (AIC role) for Implement to adapt.

Reference asset, not a runtime package: no ``launch``, host output allocation/padding,
or sibling import. Adapt the complete body into self-contained ``operator.py`` with
Verify-supplied storage. ``references/cube.md`` owns installed and boundary rules.

Data path: ``A,B: GM -> L1 -> L0A/L0B -> fp32 L0C -> one cast -> GM``. GM descriptors
use true logical extents with static padded local tiles. ``real_shape``/``pad_value``
are not supported on BT/L1/L0A/L0B loads; only the rank-2 output store is clamped. Empty
M/N sub-tile guards dominate all accumulator/load/compute/store work.

Named values are L1 extents ``m_L1,n_L1,k_L1``, base extents ``base_m,base_n,base_k``,
and five integer unroll factors >= 1. L0A/L0B/L0C/L1/UB budgets are independent;
``assets/tiling.py`` provides the three Cube helpers. Use actual load shapes and only
the live copies justified by the loop/buffering structure, then check active-profile
compiler consumption.

Assumptions: positive ``m,n,k``; regular divisibility ``m_L1 % base_m == 0``,
``n_L1 % base_n == 0``, and ``k_L1 % base_k == 0``; positive launch-derived grid using
``block_num()``/``block_idx()``; and the observed bare
``range(..., unroll_factor=...)`` form. Follow the canonical declaration convention
and empty-extent semantics in ``references/cube.md``.

M/N store clamping discards result lanes only; it proves neither input-read safety nor
physical-store safety. For K tails, revalidate zero contribution or eliminate overrun
at both levels: ``k_L1`` divides ``k`` AND ``base_k`` divides ``k_L1``. One condition
alone is insufficient. No masked Cube load supplies an arbitrary identity pad.

Evidence boundary: recorded disposable ``Backend.Model`` / Ascend950PR_9599 / c310
probes covered ``gemm_cube_only`` at their diagnostic shapes only; they do not establish
this body's behavior on unprobed shapes or other profiles. This is not a Verify suite,
not an NPU run, not a portability claim, and not a boundary/OOB, performance, or
publication claim. Revalidate the selected shape, dtype, and active profile.
"""

from asc.experimental import asctile


@asctile.jit
def gemm_cube_only(a_ptr: asctile.GlobalAddress, b_ptr: asctile.GlobalAddress,
                   c_ptr: asctile.GlobalAddress, m: int, n: int, k: int,
                   m_L1: asctile.ConstExpr[int], n_L1: asctile.ConstExpr[int],
                   k_L1: asctile.ConstExpr[int],
                   base_m: asctile.ConstExpr[int], base_n: asctile.ConstExpr[int],
                   base_k: asctile.ConstExpr[int],
                   tile_uf: asctile.ConstExpr[int], m_uf: asctile.ConstExpr[int],
                   n_uf: asctile.ConstExpr[int], k_l1_uf: asctile.ConstExpr[int],
                   k_l0_uf: asctile.ConstExpr[int]):
    """``C = A @ B`` over true ``[m, k] x [k, n] -> [m, n]`` extents (fp16 in, fp16 out).

    Grid-stride output tiles (``tiles_num = ceildiv(m, m_L1) * ceildiv(n, n_L1)``), then
    nested M/N base sub-tiles. Each sub-tile guard (``m_off < m`` / ``n_off < n``)
    dominates the ENTIRE sub-tile body before any accumulator creation, GM->L1 or
    L1->L0 transfer, ``matmul_acc`` and store, so an empty trailing nested sub-tile does
    no work at all — a store-only clamp is not a substitute.

    One ``zeros_acc`` fp32 accumulator is created per output sub-tile OUTSIDE both K
    loops; every outer-K (GM->L1) and inner-K (L1->L0A/L0B) slice accumulates into that
    same object with ``matmul_acc``, and the single clamped store happens only after the
    complete K reduction. ``hf32`` is left false (fp16 inputs); the only cast is the final
    ``acc.to(asctile.float16)`` on the store.
    """
    a_gm = asctile.global_tensor(a_ptr, [m, k])
    b_gm = asctile.global_tensor(b_ptr, [k, n])
    c_gm = asctile.global_tensor(c_ptr, [m, n])

    m_blocks = asctile.ceildiv(m, m_L1)
    n_blocks = asctile.ceildiv(n, n_L1)
    tiles_num = m_blocks * n_blocks

    for tile in range(asctile.block_idx(), tiles_num, asctile.block_num(),
                      unroll_factor=tile_uf):
        m_tile = (tile // n_blocks) * m_L1
        n_tile = (tile % n_blocks) * n_L1
        for i in range(asctile.ceildiv(m_L1, base_m), unroll_factor=m_uf):
            m_off = m_tile + i * base_m
            # Guard dominates the whole sub-tile body: no load, accumulator or store
            # runs for an empty trailing M sub-tile.
            if m_off < m:
                for j in range(asctile.ceildiv(n_L1, base_n), unroll_factor=n_uf):
                    n_off = n_tile + j * base_n
                    if n_off < n:
                        # fp32 accumulator lifetime: created once, outside every K loop.
                        acc = asctile.zeros_acc([base_m, base_n], dtype=asctile.float32)
                        for outer_k in range(asctile.ceildiv(k, k_L1),
                                             unroll_factor=k_l1_uf):
                            k_off = outer_k * k_L1
                            # Plain GM->L1 staging of the static padded tile shape.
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
                        # Only the OUTPUT store is clamped; the runtime-scalar `.min`
                        # form avoids Python-only type reassignment in JIT tracing.
                        store_m = (m - m_off).min(base_m)
                        store_n = (n - n_off).min(base_n)
                        asctile.copy_out(acc.to(asctile.float16), c_gm, [m_off, n_off],
                                         real_shape=[store_m, store_n])
