# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Row-wise fused reference kernels: softmax / RMSNorm (AIV role), for Implement.

Reference asset, NOT a runtime package: no ``launch``, no GM output allocation, no
sibling import. The candidate inlines/adapts the selected structure and owns the
launch boundary and Verify-supplied outputs. See ``references/vector.md``.

Two residency structures (Design selects; Implement binds the tile values), with the
queried active-profile UB capacity and compiler memory check authoritative:
  The generic tile-count inequalities in Design's guidance are only coarse shorthand;
  they do NOT bind these bodies. Legal only if the sum of every simultaneously
  live UB tensor listed below (plus any compiler temporaries) fits the queried
  active-profile UB capacity, and the compiled kernel passes
  ``Launcher.check_memory_overflow``.

  RESIDENT live set (softmax_resident / rmsnorm_resident, per row block):
    * input tile ``[tile_rows, tile_cols]`` at the input dtype;
    * fp32 working tile ``[tile_rows, tile_cols]`` (the promoted loaded row);
    * fp32 exp / normalization tile ``[tile_rows, tile_cols]`` (softmax exp and
      divided result; RMSNorm fp32 product);
    * fp32 row-statistic tiles ``[tile_rows, 1]`` (softmax max and sum; RMSNorm rstd);
    * cast output tile ``[tile_rows, tile_cols]`` at the declared output dtype;
    * RMSNorm only: the ``gamma`` tile ``[tile_cols]`` at its input dtype, live across
      row blocks, and its broadcast rank-1-to-rank-2 use.
    ``tile_cols >= num_cols``; count ALL of these tensors, not just two row tiles.
  STREAMING live set (softmax_streaming / rmsnorm_streaming, peak pass):
    * persistent fp32 row partials ``[tile_rows, 1]``: ``(mx, total)`` for softmax or
      ``ss`` (and ``rstd`` in pass 2) for RMSNorm;
    * pass 1 (online max/sum or sum-of-squares): input segment ``[tile_rows,
      tile_cols]`` at the input dtype, fp32 working copy ``[tile_rows, tile_cols]``,
      fp32 exp segment (softmax) or fp32 squared product (RMSNorm) ``[tile_rows,
      tile_cols]``, and fp32 partials/temporaries ``[tile_rows, 1]`` (reduction
      results, ``mx_new``, rescaled total, ``exp(mx - mx_new)``);
    * pass 2 (normalize/store): input segment ``[tile_rows, tile_cols]`` at the input
      dtype, fp32 working copy ``[tile_rows, tile_cols]``, fp32 exp segment /
      normalization ``[tile_rows, tile_cols]``, and cast output segment ``[tile_rows,
      tile_cols]`` at the declared output dtype; RMSNorm also loads the matching
      ``gamma`` segment ``[tile_cols]`` at its input dtype;
    * both passes keep the persistent row partials live and may keep other
      simultaneously live UB temporaries; size the tile for the larger pass plus all
      persistent partials, then confirm with the queried active-profile UB capacity and
      ``Launcher.check_memory_overflow``.
    A row too wide for UB REQUIRES streaming, never an impossible smaller resident tile.
    ``tile_cols`` is the segment extent; only the last segment of a row is ragged.

Numerical stability and identities:
  * Dtype boundary: every normalized store casts to the declared output dtype
    ``out_gm.dtype``; never assume the input and output dtypes are equal.
  * softmax subtracts the row max before ``exp``. The resident variant promotes the
    loaded row to an explicit fp32 working row BEFORE max/exp/sum and casts the
    normalized result to the output dtype on store; the streaming variant computes
    in fp32 segments. Pad lanes use ``-inf`` so
    ``exp(-inf - mx) == 0`` contributes nothing to the sum; stores clamp to the true
    extent. The streaming variant is the online single-pass ``(m, s)`` form: the max
    combinator is ``asctile.maximum`` and the running sum is rescaled by
    ``exp(m_old - m_new)`` whenever the max advances; sum partials combine by addition.
    Select the online rescaling only when the brief's precision policy allows it;
    a multi-pass (max sweep, then sum sweep, then normalize) variant is the alternative.
  * RMSNorm accumulates the sum of squares in fp32 (addition, identity 0, pad 0) and
    applies ``rstd = rsqrt(mean(x^2) + epsilon)``; ``gamma`` is the per-column weight.

Assumptions: finite inputs (an all-``-inf`` row is an empty-domain/special-value case
owned by the brief, not handled here); ``num_rows > 0`` and ``num_cols > 0`` (zero
extents are the host zero-launch branch); rows independent; row stats kept as
``[tile_rows, 1]`` so they broadcast unambiguously over ``[tile_rows, tile_cols]``.

Worker index (installed assumption — re-query the installed package for the selected
``cv_ratio`` and active profile; no formula here is universal). Every body below indexes
``worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()``, which
is valid only under the shared-parent-block model: ``block_idx()`` must be the index of the
parent block shared by that block's Vector sub-blocks, and ``sub_block_idx()`` distinguishes
those units — the multiplication needs a shared parent block index precisely because
``sub_block_idx()`` distinguishes units. When the installed ``block_idx()`` is instead
unit-enumerated (each Vector unit already observes its own distinct index), it must not be
multiplied again: distinct unit indices multiplied by ``sub_block_num()`` and added to their
sub-index produce unique but sparse worker ids, not collisions. Sparse ids violate the dense
``[0, launched_workers)`` assumption — ids inside the launched range are skipped and larger
ids can exceed it — leaving coverage gaps. Under that model the legal dense enumeration is
``worker = asctile.block_idx()``. Either way the enumeration must be dense and unique over
exactly the launched workers, and the host worker count and host coverage derivation must be
in the same unit. These slab bodies never read ``asctile.block_num()``;
coverage is a host-side obligation.
"""

from asc.experimental import asctile


@asctile.jit
def softmax_resident(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                     num_rows: int, num_cols: int,
                     tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """Numerically stable row softmax, whole row block resident (one load/store).

    Requires ``tile_cols >= num_cols`` and the resident live set within UB capacity.
    Computes in an explicit fp32 working row: the loaded row is promoted to fp32
    BEFORE max/exp/sum, and the normalized result casts to the output dtype on store.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
    """
    x_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows, num_cols])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        for i in asctile.range(iters, unroll_factor=uf):
            r_off = base + i * tile_rows
            rr = min(tile_rows, end - r_off)
            if rr > 0:  # guard the whole body; no empty tile
                row = asctile.copy_in(x_gm, [r_off, 0], [tile_rows, tile_cols],
                                      real_shape=[rr, num_cols], pad_value=float("-inf"))
                rowf = row.to(asctile.float32)  # explicit fp32 working row
                mx = asctile.reduce_max(rowf, 1, keep_dims=True)
                e = asctile.exp(rowf - mx)  # pad lanes: exp(-inf - mx) == 0
                total = asctile.reduce_sum(e, 1, keep_dims=True)
                asctile.copy_out((e / total).to(out_gm.dtype), out_gm, [r_off, 0],
                                 real_shape=[rr, num_cols])


@asctile.jit
def softmax_streaming(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                      num_rows: int, num_cols: int,
                      tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                      iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """Numerically stable online streaming row softmax (any ``num_cols``).

    Pass 1 maintains ``(m, s)`` per row over column segments: ``m`` combines with
    ``asctile.maximum``, ``s`` rescales by ``exp(m_old - m_new)`` and adds the new
    segment's ``exp(x - m_new)``. Pass 2 re-reads segments and writes ``exp(x - m)/s``
    cast to the declared output dtype ``out_gm.dtype``.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
    """
    x_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows, num_cols])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        for i in asctile.range(iters, unroll_factor=uf):
            r_off = base + i * tile_rows
            rr = min(tile_rows, end - r_off)
            if rr > 0:
                mx = asctile.full([tile_rows, 1], float("-inf"), dtype=asctile.float32)
                total = asctile.zeros([tile_rows, 1], dtype=asctile.float32)
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(x_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[rr, cw], pad_value=float("-inf"))
                    bf = blk.to(asctile.float32)
                    mx_new = asctile.maximum(mx, asctile.reduce_max(bf, 1, keep_dims=True))
                    total = total * asctile.exp(mx - mx_new) + asctile.reduce_sum(
                        asctile.exp(bf - mx_new), 1, keep_dims=True)
                    mx = mx_new
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(x_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[rr, cw], pad_value=float("-inf"))
                    p = asctile.exp(blk.to(asctile.float32) - mx) / total
                    asctile.copy_out(p.to(out_gm.dtype), out_gm, [r_off, c_off],
                                     real_shape=[rr, cw])


@asctile.jit
def rmsnorm_resident(x_ptr: asctile.GlobalAddress, gamma_ptr: asctile.GlobalAddress,
                     out_ptr: asctile.GlobalAddress, num_rows: int, num_cols: int,
                     epsilon: float,
                     tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """RMSNorm ``y = (x * rstd * gamma).to(out_gm.dtype)``, whole row block resident.

    ``rstd = rsqrt(sum(x^2)/num_cols + epsilon)`` in fp32; the normalized output casts
    to the declared output dtype ``out_gm.dtype`` on store; ``gamma`` loaded once and
    reused by every row block. Requires ``tile_cols >= num_cols`` within UB capacity.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
    """
    x_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    g_gm = asctile.global_tensor(gamma_ptr, [num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows, num_cols])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        gamma = asctile.copy_in(g_gm, [0], [tile_cols], real_shape=[min(tile_cols, num_cols)])
        for i in asctile.range(iters, unroll_factor=uf):
            r_off = base + i * tile_rows
            rr = min(tile_rows, end - r_off)
            if rr > 0:
                x = asctile.copy_in(x_gm, [r_off, 0], [tile_rows, tile_cols],
                                    real_shape=[rr, num_cols], pad_value=0)
                xf = x.to(asctile.float32)
                rstd = asctile.rsqrt(asctile.reduce_sum(xf * xf, 1, keep_dims=True) / num_cols + epsilon)
                # reshape is the locally documented rank change (vector.md); expand_dims
                # is not locally documented, so gamma becomes [1, tile_cols] via reshape.
                y = xf * rstd * gamma.reshape([1, tile_cols])
                asctile.copy_out(y.to(out_gm.dtype), out_gm, [r_off, 0],
                                 real_shape=[rr, num_cols])


@asctile.jit
def rmsnorm_streaming(x_ptr: asctile.GlobalAddress, gamma_ptr: asctile.GlobalAddress,
                      out_ptr: asctile.GlobalAddress, num_rows: int, num_cols: int,
                      epsilon: float,
                      tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                      iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """RMSNorm streaming over column segments (any ``num_cols``).

    Pass 1 accumulates the fp32 sum of squares (addition, identity 0); pass 2 re-reads
    each segment, loads the matching ``gamma`` chunk, and writes the normalized output
    cast to the declared output dtype ``out_gm.dtype``.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
    """
    x_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    g_gm = asctile.global_tensor(gamma_ptr, [num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows, num_cols])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        for i in asctile.range(iters, unroll_factor=uf):
            r_off = base + i * tile_rows
            rr = min(tile_rows, end - r_off)
            if rr > 0:
                ss = asctile.zeros([tile_rows, 1], dtype=asctile.float32)
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(x_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[rr, cw], pad_value=0)
                    bf = blk.to(asctile.float32)
                    ss = ss + asctile.reduce_sum(bf * bf, 1, keep_dims=True)
                rstd = asctile.rsqrt(ss / num_cols + epsilon)
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(x_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[rr, cw], pad_value=0)
                    g = asctile.copy_in(g_gm, [c_off], [tile_cols], real_shape=[cw])
                    # documented reshape rank change (vector.md), not expand_dims
                    y = blk.to(asctile.float32) * rstd * g.reshape([1, tile_cols])
                    asctile.copy_out(y.to(out_gm.dtype), out_gm, [r_off, c_off],
                                     real_shape=[rr, cw])
