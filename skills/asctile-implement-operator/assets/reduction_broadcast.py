# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reduction and broadcast reference kernels (AIV role) for Implement to adapt.

Reference asset, not a runtime package: no ``launch``, GM output allocation, or
sibling import. Select the relevant complete body and adapt it into self-contained
``operator.py``. ``references/vector.md`` owns installed dtype/identity/combine rules.

Combinators and identities are inseparable: SUM uses identity 0 and addition; MAX uses
``-inf`` and ``asctile.maximum``; MIN uses ``+inf`` and ``asctile.minimum``; PRODUCT
uses 1 and multiplication. Never add max partials. SUM inputs convert to fp32 BEFORE
``reduce_sum`` so accumulation itself is fp32. MAX partials remain exact in input
dtype and convert to the fp32 accumulator for combination. Results cast to the
declared output dtype, and padded lanes carry the consuming reduction's identity.

Floating-point scope: these are not integer kernels. An integer adaptation jointly
redesigns accumulator dtype, every partial conversion, identity, combinator,
overflow/wrap contract, and final cast. Replacing only ``-inf`` is insufficient:
fp32 cannot represent int32 16777217 exactly, and unconditional fp32 promotion also
changes integer overflow behavior.

GM descriptors use true extents; clamp ragged accesses with ``real_shape`` and pad by
the consuming identity. Select empty branches before positive-grid derivation: a
declared empty no-op returns exact empty supplied storage without tensor access, while
a nonempty result requires the brief's identity/empty-domain writes to every supplied
result element. For example, last-axis reduction of ``[R,0]`` with ``R>0`` can require
``R`` identity writes, not a no-access return. Axis-0 bodies use single-owner column
strips with serial row traversal. This example's atomic row-slab alternative assumes a
32-byte-aligned column span, identity-initialized
supplied output, and an explicit ordering/determinism contract. That schedule-specific
width assumption is not a universal atomic API rule.

Physical stores: independently written reduction result vectors require active-profile
evidence for preservation across successive stores, including the same writer, and
physical boundary/guard safety through the final partial line. Prefer whole-line
ownership; never pad or replace the exact supplied output storage. Logical clamps or
exclusive ownership alone prove neither obligation (see ``references/vector.md``).

Worker assumption: slab bodies use the shared-parent-block expression
``block_idx() * sub_block_num() + sub_block_idx()``. Under unit-enumerated
``block_idx()``, use ``worker = block_idx()``. Re-query installed index/count units,
require dense unique ``[0,W)`` IDs and disjoint windows, and derive host coverage in
the same unit. These slab bodies do not read ``block_num()``; idle output windows
require guards, and ``broadcast_scalar`` has the stricter no-idle-workers precondition
in its function note.
"""

from asc.experimental import asctile


@asctile.jit
def reduce_sum_last(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                    num_rows: int, num_cols: int,
                    tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                    iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int],
                    cols_fit: asctile.ConstExpr[int]):
    """Sum the last axis of ``[num_rows, num_cols]`` -> ``[num_rows]``.

    ``cols_fit=1``: the whole row fits one tile (single load). ``cols_fit=0``: stream
    column tiles and combine partial sums by ADDITION from identity 0. Inputs are
    promoted to fp32 BEFORE every ``reduce_sum`` so the accumulation itself is fp32;
    the result casts to the output dtype on store. Narrow rows
    (``num_cols`` below one 32-byte unit) still reduce correctly here because the
    aligned ``tile_cols`` pad columns carry 0; a contiguous 1-D load + ``reshape`` is
    a legal byte-saving alternative for sub-unit rows (see vector.md).
    """
    in_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        n_full = (end - base) // tile_rows
        tail = (end - base) % tile_rows
        for i in asctile.range(n_full, unroll_factor=uf):
            r_off = base + i * tile_rows
            if cols_fit:
                blk = asctile.copy_in(in_gm, [r_off, 0], [tile_rows, tile_cols],
                                      real_shape=[tile_rows, num_cols], pad_value=0)
                asctile.copy_out(asctile.reduce_sum(blk.to(asctile.float32), 1).to(out_gm.dtype),
                                 out_gm, [r_off])
            else:
                acc = asctile.full([tile_rows], 0, dtype=asctile.float32)  # additive identity
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(in_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[tile_rows, cw], pad_value=0)
                    acc = acc + asctile.reduce_sum(blk.to(asctile.float32), 1)  # SUM combinator, fp32 accumulation
                asctile.copy_out(acc.to(out_gm.dtype), out_gm, [r_off])
        if tail > 0:  # ragged row tail: masked load + clamped store
            r_off = base + n_full * tile_rows
            if cols_fit:
                blk = asctile.copy_in(in_gm, [r_off, 0], [tile_rows, tile_cols],
                                      real_shape=[tail, num_cols], pad_value=0)
                asctile.copy_out(asctile.reduce_sum(blk.to(asctile.float32), 1).to(out_gm.dtype),
                                 out_gm, [r_off], real_shape=[tail])
            else:
                acc = asctile.full([tile_rows], 0, dtype=asctile.float32)
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(in_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[tail, cw], pad_value=0)
                    acc = acc + asctile.reduce_sum(blk.to(asctile.float32), 1)
                asctile.copy_out(acc.to(out_gm.dtype), out_gm, [r_off], real_shape=[tail])


@asctile.jit
def reduce_max_last(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                    num_rows: int, num_cols: int,
                    tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                    iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int],
                    cols_fit: asctile.ConstExpr[int]):
    """Max the last axis of ``[num_rows, num_cols]`` -> ``[num_rows]``.

    ``cols_fit=1``: single load. ``cols_fit=0``: stream column tiles and combine
    partial maxima with ``asctile.maximum`` from identity ``-inf``.
    """
    in_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_rows])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, num_rows)
    if base < end:
        n_full = (end - base) // tile_rows
        tail = (end - base) % tile_rows
        for i in asctile.range(n_full, unroll_factor=uf):
            r_off = base + i * tile_rows
            if cols_fit:
                blk = asctile.copy_in(in_gm, [r_off, 0], [tile_rows, tile_cols],
                                      real_shape=[tile_rows, num_cols], pad_value=float("-inf"))
                asctile.copy_out(asctile.reduce_max(blk, 1).to(out_gm.dtype), out_gm, [r_off])
            else:
                acc = asctile.full([tile_rows], float("-inf"), dtype=asctile.float32)  # max identity
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(in_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[tile_rows, cw], pad_value=float("-inf"))
                    acc = asctile.maximum(acc, asctile.reduce_max(blk, 1).to(asctile.float32))  # MAX combinator
                asctile.copy_out(acc.to(out_gm.dtype), out_gm, [r_off])
        if tail > 0:
            r_off = base + n_full * tile_rows
            if cols_fit:
                blk = asctile.copy_in(in_gm, [r_off, 0], [tile_rows, tile_cols],
                                      real_shape=[tail, num_cols], pad_value=float("-inf"))
                asctile.copy_out(asctile.reduce_max(blk, 1).to(out_gm.dtype), out_gm,
                                 [r_off], real_shape=[tail])
            else:
                acc = asctile.full([tile_rows], float("-inf"), dtype=asctile.float32)
                for j in asctile.range(asctile.ceildiv(num_cols, tile_cols)):
                    c_off = j * tile_cols
                    cw = min(tile_cols, num_cols - c_off)
                    blk = asctile.copy_in(in_gm, [r_off, c_off], [tile_rows, tile_cols],
                                          real_shape=[tail, cw], pad_value=float("-inf"))
                    acc = asctile.maximum(acc, asctile.reduce_max(blk, 1).to(asctile.float32))
                asctile.copy_out(acc.to(out_gm.dtype), out_gm, [r_off], real_shape=[tail])


@asctile.jit
def reduce_sum_axis0(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                     num_rows: int, num_cols: int,
                     tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """Sum axis 0 of ``[num_rows, num_cols]`` -> ``[num_cols]`` (single-owner strips).

    Each worker owns a contiguous COLUMN strip; rows stream serially inside it and
    partial column sums combine by ADDITION from identity 0. Inputs are promoted to
    fp32 BEFORE every ``reduce_sum`` so the accumulation itself is fp32; the result
    casts to the output dtype on store. One owner per output column => plain clamped
    stores, deterministic, no atomics or pre-filled output.
    """
    in_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_cols])
    strip = tile_cols * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    c_base = worker * strip
    if c_base < num_cols:
        remaining = min(num_cols - c_base, strip)
        n_full = remaining // tile_cols
        tail = remaining - n_full * tile_cols
        for i in asctile.range(n_full, unroll_factor=uf):
            c_off = c_base + i * tile_cols
            acc = asctile.full([tile_cols], 0, dtype=asctile.float32)
            for r in asctile.range(asctile.ceildiv(num_rows, tile_rows)):
                rr = min(tile_rows, num_rows - r * tile_rows)
                blk = asctile.copy_in(in_gm, [r * tile_rows, c_off], [tile_rows, tile_cols],
                                      real_shape=[rr, tile_cols], pad_value=0)
                acc = acc + asctile.reduce_sum(blk.to(asctile.float32), 0)  # SUM combinator, fp32 accumulation
            asctile.copy_out(acc.to(out_gm.dtype), out_gm, [c_off])
        if tail > 0:  # ragged column tail: clamped store
            c_off = c_base + n_full * tile_cols
            acc = asctile.full([tile_cols], 0, dtype=asctile.float32)
            for r in asctile.range(asctile.ceildiv(num_rows, tile_rows)):
                rr = min(tile_rows, num_rows - r * tile_rows)
                blk = asctile.copy_in(in_gm, [r * tile_rows, c_off], [tile_rows, tile_cols],
                                      real_shape=[rr, tail], pad_value=0)
                acc = acc + asctile.reduce_sum(blk.to(asctile.float32), 0)
            asctile.copy_out(acc.to(out_gm.dtype), out_gm, [c_off], real_shape=[tail])


@asctile.jit
def reduce_max_axis0(x_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                     num_rows: int, num_cols: int,
                     tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """Max axis 0 of ``[num_rows, num_cols]`` -> ``[num_cols]`` (single-owner strips).

    Identical ownership to ``reduce_sum_axis0`` but partial column maxima combine with
    ``asctile.maximum`` from identity ``-inf``.
    """
    in_gm = asctile.global_tensor(x_ptr, [num_rows, num_cols])
    out_gm = asctile.global_tensor(out_ptr, [num_cols])
    strip = tile_cols * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    c_base = worker * strip
    if c_base < num_cols:
        remaining = min(num_cols - c_base, strip)
        n_full = remaining // tile_cols
        tail = remaining - n_full * tile_cols
        for i in asctile.range(n_full, unroll_factor=uf):
            c_off = c_base + i * tile_cols
            acc = asctile.full([tile_cols], float("-inf"), dtype=asctile.float32)
            for r in asctile.range(asctile.ceildiv(num_rows, tile_rows)):
                rr = min(tile_rows, num_rows - r * tile_rows)
                blk = asctile.copy_in(in_gm, [r * tile_rows, c_off], [tile_rows, tile_cols],
                                      real_shape=[rr, tile_cols], pad_value=float("-inf"))
                acc = asctile.maximum(acc, asctile.reduce_max(blk, 0).to(asctile.float32))  # MAX combinator
            asctile.copy_out(acc.to(out_gm.dtype), out_gm, [c_off])
        if tail > 0:
            c_off = c_base + n_full * tile_cols
            acc = asctile.full([tile_cols], float("-inf"), dtype=asctile.float32)
            for r in asctile.range(asctile.ceildiv(num_rows, tile_rows)):
                rr = min(tile_rows, num_rows - r * tile_rows)
                blk = asctile.copy_in(in_gm, [r * tile_rows, c_off], [tile_rows, tile_cols],
                                      real_shape=[rr, tail], pad_value=float("-inf"))
                acc = asctile.maximum(acc, asctile.reduce_max(blk, 0).to(asctile.float32))
            asctile.copy_out(acc.to(out_gm.dtype), out_gm, [c_off], real_shape=[tail])


@asctile.jit
def broadcast_vector(src_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                     vec_len: int, out_rows: int, out_cols: int,
                     tile_rows: asctile.ConstExpr[int], tile_cols: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int],
                     axis: asctile.ConstExpr[int]):
    """Broadcast a 1-D vector along ``axis`` of the ``[out_rows, out_cols]`` output.

    Caller contract (bind these at the call site; the body does not re-check them):
      * ``axis=1 requires vec_len == out_rows`` — one value per row, replicated
        across columns; the source is read at the row offset.
      * ``axis=0 requires vec_len == out_cols`` — one value per column, replicated
        down rows; the source load reads the whole vector extent.
      * ``tile_cols >= out_cols`` so the store ``real_shape=[real_rows, out_cols]``
        cannot exceed the static local shape ``[tile_rows, tile_cols]`` and no
        output column is omitted.

    The source is read within its exact extent (no read pad); the store tail is
    clamped with ``real_shape``. The tile inner dimension stays 32-byte aligned.
    """
    src_gm = asctile.global_tensor(src_ptr, [vec_len])
    out_gm = asctile.global_tensor(out_ptr, [out_rows, out_cols])
    slab = tile_rows * iters
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    end = min(base + slab, out_rows)
    if base < end:
        for i in asctile.range(iters, unroll_factor=uf):
            r_off = base + i * tile_rows
            real_rows = min(tile_rows, end - r_off)
            if real_rows > 0:  # guard: no tile starts past the clamped end
                # broadcast_to takes a single list shape.
                if axis == 1:
                    v = asctile.copy_in(src_gm, [r_off], [tile_rows], real_shape=[real_rows])
                    blk = v.reshape([tile_rows, 1]).broadcast_to([tile_rows, tile_cols])
                    asctile.copy_out(blk, out_gm, [r_off, 0], real_shape=[real_rows, out_cols])
                else:
                    v = asctile.copy_in(src_gm, [0], [tile_cols], real_shape=[min(tile_cols, out_cols)])
                    blk = v.reshape([1, tile_cols]).broadcast_to([tile_rows, tile_cols])
                    asctile.copy_out(blk, out_gm, [r_off, 0], real_shape=[real_rows, out_cols])


@asctile.jit
def broadcast_scalar(src_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                     out_len: int, tile: asctile.ConstExpr[int],
                     iters: asctile.ConstExpr[int], uf: asctile.ConstExpr[int]):
    """Fill ``[out_len]`` with the scalar at ``src_ptr[0]`` (full tiles + masked tail).

    This unchanged example requires **no idle workers**: with ``W`` launched workers,
    ``(W-1)*slab < out_len <= W*slab``, so every worker reaches the guarded output
    window. An adaptation allowing idle workers must move the source read inside the
    ``base < end`` guard before ``copy_in(src_gm, [0])``.

    The tail store is clamped with ``real_shape=[tail]`` so only true elements are
    written; the supplied output keeps its true logical extent (no host padding).
    """
    src_gm = asctile.global_tensor(src_ptr, [1])
    out_gm = asctile.global_tensor(out_ptr, [out_len])
    scalar = asctile.copy_in(src_gm, [0])
    # Scalar-form caveat: shape-less copy_in returns an installed PlainValue accepted
    # by full's RuntimeNumeric value parameter, but that form is not documented by a
    # local executable reference. A recorded Backend.Model/Ascend950PR_9599/c310 probe
    # compiled and ran it; this is not NPU, portability, or full-suite evidence.
    # Compile-probe and revalidate on the active profile; re-query fill/broadcast if rejected.
    slab = tile * iters
    base = (asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()) * slab
    end = min(base + slab, out_len)
    if base < end:
        n_full = (end - base) // tile
        tail = (end - base) % tile
        for i in asctile.range(n_full, unroll_factor=uf):
            asctile.copy_out(asctile.full([tile], scalar), out_gm, [base + i * tile])
        if tail > 0:
            blk = asctile.full([tile], scalar)
            asctile.copy_out(blk, out_gm, [base + n_full * tile], real_shape=[tail])
