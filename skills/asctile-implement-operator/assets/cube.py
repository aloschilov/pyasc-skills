# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Cube-only GEMM reference kernel (AIC role) for Implement to adapt.

Reference asset, NOT a runtime package: it defines no ``launch``, allocates no GM
output, pads no host allocation, and imports no sibling. The candidate ``operator.py``
inlines/adapts this body, owns the single launch boundary, and receives Verify-supplied
``c_ptr`` storage. See ``references/cube.md`` for the installed Cube rules and
re-query the actual dtype/shape/profile before adapting.

Data path (the canonical operand path, no substitute contraction):
``A,B: GM -> L1 -> L0A/L0B -> fp32 L0C accumulator -> (one cast) -> GM``.
The completed fp32 accumulator is stored DIRECTLY from L0C; there is no L0C->UB hop, no
``DistribMode`` and no ``cv_strategy`` in this direct-output route.

True logical descriptors + static padded local tiles. ``a_gm``/``b_gm``/``c_gm`` are
declared with the TRUE logical extents ``[m, k]``, ``[k, n]``, ``[m, n]`` (runtime
scalars). Local tile shapes stay compile-time constants. A trailing tile is loaded with
a plain ``copy_in`` of its static padded local shape; ``real_shape`` and ``pad_value``
are NOT supported on BT/L1/L0A/L0B loads (they are UB/Auto-only), so no masked Cube load
is used anywhere in this asset. Only the OUTPUT store is clamped, with the rank-2
runtime-scalar ``real_shape=[(m - m_off).min(base_m), (n - n_off).min(base_n)]``.

Named tunable inputs (one source definition each; dependent quantities are expressions):
``m_L1``/``n_L1``/``k_L1`` are the L1 staging tile extents (whole multiples of the base
tiles), ``base_m``/``base_n``/``base_k`` are the L0 operand/accumulator extents, and
``tile_uf``/``m_uf``/``n_uf``/``k_l1_uf``/``k_l0_uf`` are the five loop unroll factors
(each an integer >= 1; a tuple named ``double_buffering`` is only a project convention,
not an installed API object and not proof of buffering).

Independent bank budgets (never pool L0A+L0B into one limit; the queried active profile
and ``Launcher.check_memory_overflow`` are authoritative, the numbers below are only the
applied Ascend950PR_9599/C310 example):
  * L0A (65536 bytes): A operand tiles only — ``base_m * base_k * itemsize`` each;
  * L0B (65536 bytes): B operand tiles only — ``base_k * base_n * itemsize`` each;
  * L0C (262144 bytes): live fp32 accumulators — ``base_m * base_n * 4`` each;
  * L1 (524288 bytes): all simultaneously live A/B staging tiles —
    ``(base_m + base_n) * k_L1 * itemsize`` per live copy;
  * UB (253952 bytes): normally unused by this direct-output route, but still reported
    by the compiler memory diagnostics.
``assets/tiling.py`` provides ``cube_base_k``/``cube_l1_k``/``cube_accumulator_fits``
to budget these banks independently; multiply only by the live copies the actual
loop/buffering structure justifies.

Explicit assumptions: these bodies assume positive dimensions ``m``, ``n``, ``k`` > 0;
``m_L1 % base_m == 0``, ``n_L1 % base_n == 0``
and ``k_L1 % base_k == 0`` for this regular structure; the grid is a positive
``block_num <= min(Launcher.get_core_num(), tiles_num)`` and indexing uses
``asctile.block_num()``/``asctile.block_idx()`` — never a baked core count. The loop
form follows the applied Cube references (``range(..., unroll_factor=...)``); the
Vector reference writes the same construct as ``asctile.range(...)`` — keep one form per
kernel and re-check it on the installed package.

Empty extents are not one case. ``m == 0`` or ``n == 0`` is an EMPTY OUTPUT: the declared
``[m, n]`` output has no elements, so the host returns the supplied empty storage with no
launch, before deriving a positive grid. ``m > 0`` and ``n > 0`` with ``k == 0`` is NOT an
empty output: the ``[m, n]`` result is nonempty and every element must still be written —
plain GEMM over an empty contraction domain writes zeros to every element. These bodies do
not implement that case; they assume positive dimensions. A brief that permits ``k == 0`` must
select a K-zero branch before launch calculation and define the identity/epilogue implementation
(a zero-initialized accumulator stored across the true ``[m, n]`` extent) that the candidate
performs through the brief-defined execution path; it must not route the required writes
through the empty-output zero-launch no-access branch, and host-only writes are never
authoritative.

Evidence boundary: the static-padded local-tile tail family above is the currently
validated local structure (applied simulator evidence for M=72, N=80, K=56 in
``references/cube.md``). That is compiled/runtime simulator evidence, not a proof based
on interpreter semantics and not an NPU guarantee; do not claim arbitrary pad values are
available on this path. For THIS asset, disposable diagnostic probes compiled and ran
``gemm_cube_only`` on the Simulator with ``Backend.Model`` / ``Ascend950PR_9599`` /
arch ``c310`` (diagnostic shapes only); this is not a Verify suite, not an NPU run,
not a portability claim, and not a boundary/OOB, performance, or publication claim.
The diagnostic scope covers only the six bodies listed in NOTICE; all other bodies
remain unprobed in that environment. Revalidate the actual shape, dtype and active
profile before relying on this structure.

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
