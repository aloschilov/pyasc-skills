# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Row-wise fused reference kernels: softmax / RMSNorm (AIV role).

Reference asset, not a runtime package: no ``launch``, GM output allocation, or
sibling import. Design selects resident versus streaming structure; Implement binds
values and checks the exact live set against active-profile UB capacity and compiler
consumption. ``references/vector.md`` owns installed contracts.

Resident live inventory per row block: input ``[tile_rows,tile_cols]`` at input
dtype; fp32 working and exp/normalization tiles at that same local shape; fp32 row
statistics ``[tile_rows,1]``; output ``[tile_rows,tile_cols]`` at declared output
dtype; and for RMSNorm a persistent gamma ``[tile_cols]`` at gamma dtype plus its
broadcast. ``tile_cols >= num_cols``; count every simultaneously live physical buffer,
not a fixed number of row tiles.

Streaming live inventory: common and pass-specific buffers. Each pass has an input
segment ``[tile_rows,tile_cols]`` at input dtype and an fp32 working segment at that
shape. Persistent fp32 statistics ``[tile_rows,1]`` are ``(mx,total)`` for softmax or
``ss`` (plus ``rstd`` in pass 2) for RMSNorm.

- Pass 1 statistics: softmax has an fp32 exp segment ``[tile_rows,tile_cols]`` plus
  max/sum reductions and rescaling temporaries ``[tile_rows,1]``; RMSNorm has an fp32
  squared segment ``[tile_rows,tile_cols]`` and sum-of-squares reductions
  ``[tile_rows,1]``.
- Pass 2 output: both operators have fp32 normalization ``[tile_rows,tile_cols]`` and
  an output segment ``[tile_rows,tile_cols]`` at declared output dtype; only for RMSNorm, add gamma
  ``[tile_cols]`` at gamma dtype. Softmax has no gamma.

Take the peak of each actual pass with each live statistic counted once, not the union
of mutually exclusive buffers. A row too wide for UB requires streaming with a feasible
segment extent, never an impossible smaller resident tile.

Numerics: every store casts to ``out_gm.dtype``. Softmax subtracts row max before
``exp``; resident promotes before max/exp/sum and streaming computes in fp32 segments.
``-inf`` pads contribute zero after exp. Online statistics combine max with
``asctile.maximum`` and rescale the running sum by ``exp(m_old-m_new)`` before adding;
use multi-pass max/sum sweeps when the precision policy disallows online rescaling.
RMSNorm accumulates fp32 sum of squares with identity/pad 0 and applies
``rsqrt(mean(x^2) + epsilon)`` before gamma and the declared output cast.

The decomposed multiplication assumes gamma has a type/precision compatible with the
fp32 normalized value. Verify or convert gamma per the brief and installed binary-op
rules; budget any extra live conversion tile rather than adding an unconditional cast.

Assumptions: finite inputs (all-``-inf`` and other special values belong to the brief),
positive row/column extents, independent rows, and ``[tile_rows,1]`` statistics that
broadcast over ``[tile_rows,tile_cols]``. Zero extents use host empty-domain branches.

Worker assumption: bodies use the shared-parent-block expression
``block_idx() * sub_block_num() + sub_block_idx()``. Under unit-enumerated
``block_idx()``, use ``worker = block_idx()``. Re-query installed units, require dense
unique ``[0,W)`` IDs and disjoint slabs, and derive host coverage in the same unit;
idle workers do no work and these bodies need not read ``block_num()``.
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
