# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reduction and broadcast reference kernels (AIV role) for Implement to adapt.

Reference asset, NOT a runtime package: no ``launch``, no GM output allocation, no
sibling import. The candidate inlines/adapts these bodies and owns the launch
boundary and Verify-supplied outputs. See ``references/vector.md`` for installed
reduction dtype/identity/combine rules; revalidate the actual dtype/shape/profile.

Combinator and identity rule (the heart of a correct streaming reduction):
  * SUM  — identity ``0``, partials combine by **addition** (``acc + partial``),
    pad lanes filled with ``0``.
  * MAX  — identity ``-inf`` for the floating-point contracts these bodies implement,
    partials combine by **``asctile.maximum``**, pad lanes filled
    with the identity. Max partials NEVER combine by addition: adding maxima is wrong
    for any multi-tile row and catastrophically wrong for negative inputs.
  * MIN  — identity ``+inf`` for the same floating-point contracts, combine by
    ``asctile.minimum``; PRODUCT — identity ``1``, combine by multiplication. Adapt
    the sum/max bodies below by swapping the combinator AND the identity together,
    inside a floating-point contract.

SUM inputs are promoted to fp32 BEFORE ``reduce_sum`` (``blk.to(asctile.float32)``)
so the actual accumulation — not just the accumulator variable — is fp32; the axis
``reduce_sum`` path accepts int32/int64/fp32 (vector.md), so fp16/bf16 inputs must be
promoted before reducing. Results cast to the output dtype on store. MAX partials are
exact in the input dtype and combine into an fp32 accumulator.
Padded lanes carry the consuming reduction's identity so they are arithmetically
inert; the clamped ``real_shape`` store excludes any pad column from the output.

Floating-point scope of the executable bodies. Every body below is written for a compatible
floating-point contract, and no integer kernel is provided here. An integer adaptation is a
joint redesign, not an identity substitution: replacing ``-inf`` with an integer minimum alone
is insufficient, because these bodies still convert partials to fp32 — an int32 value such as
16777217 is not representable in fp32 and loses precision through that conversion — and the
unconditional fp32 promotion in the sum bodies changes integer overflow behavior. An integer
adaptation must therefore reconsider together the accumulator dtype, every partial
conversion, the identity, the combinator, the overflow/wrap contract, and the final cast to
the output dtype.

Boundary rules: GM descriptors use the TRUE logical extents (``[num_rows, num_cols]``),
never a padded allocation. Interior tiles are wholly in-bounds; only the ragged row
tail and the ragged column tail are masked with ``real_shape`` and the identity pad.
A zero extent is the host zero-launch / empty-domain branch, handled before any
positive grid (an empty reduction domain keeps its mathematical identity, distinct
from a no-op).

Axis-0 ownership: the ``reduce_*_axis0`` kernels use SINGLE-OWNER column strips — each
output column is owned by exactly one worker, rows stream serially inside the strip,
and stores are plain clamped writes (deterministic, no atomics). The alternative
row-slab + ``atomic_add``/``atomic_max`` schedule (output pre-filled with the identity)
is legal when the determinism contract allows it and C is 32-byte aligned; it is
described here as guidance, not executed, because atomics need an explicit
ordering/determinism decision and a pre-filled supplied output.

Worker index (installed assumption — re-query the installed package for the selected
``cv_ratio`` and active profile; no formula here is universal). Every slab body below indexes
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

    Scope: this is a floating-point-contract body. An integer adaptation must redesign
    accumulator dtype, partial conversions, identity, combinator, overflow and final cast
    together (see the module scope note); no integer kernel is provided here.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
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

    Scope: this is a floating-point-contract body. Replacing ``-inf`` with an integer
    minimum alone is not sufficient, because this body still converts partials to fp32 —
    an int32 value such as 16777217 is not representable in fp32. An integer adaptation must
    redesign accumulator dtype, partial conversions, identity, combinator, overflow and
    final cast together (see the module scope note); no integer kernel is provided here.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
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

    Scope: this is a floating-point-contract body. An integer adaptation must redesign
    accumulator dtype, partial conversions, identity, combinator, overflow and final cast
    together (see the module scope note); no integer kernel is provided here.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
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

    Scope: this is a floating-point-contract body. Replacing ``-inf`` with an integer
    minimum alone is not sufficient, because this body still converts partials to fp32 —
    an int32 value such as 16777217 is not representable in fp32. An integer adaptation must
    redesign accumulator dtype, partial conversions, identity, combinator, overflow and
    final cast together (see the module scope note); no integer kernel is provided here.

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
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

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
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
                # broadcast_to takes a single list shape — the locally applied form
                # (references/cube-vector.md: bias_ub...broadcast_to([half_m, base_n])).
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

    The tail store is clamped with ``real_shape=[tail]`` so only true elements are
    written; the supplied output keeps its true logical extent (no host padding).

    Worker index: the ``block_idx() * sub_block_num() + sub_block_idx()`` form holds only
    under the shared-parent-block model of this module's worker-index note; under a
    unit-enumerated ``block_idx()`` use ``worker = asctile.block_idx()`` and match the host
    worker count.
    """
    src_gm = asctile.global_tensor(src_ptr, [1])
    out_gm = asctile.global_tensor(out_ptr, [out_len])
    scalar = asctile.copy_in(src_gm, [0])
    # NOTE: ``asctile.full([tile], scalar)`` with the runtime scalar ``scalar`` that a
    # shape-less ``asctile.copy_in`` returns (installed ``PlainValue``, not a
    # ``LocalTensor``; installed ``full`` types ``value`` as ``RuntimeNumeric``) is
    # upstream-applied but NOT locally documented/executable in this repo's references.
    # One validated-environment run (Backend.Model / Ascend950PR_9599 / c310) compiled
    # and ran this exact form in a disposable diagnostic probe; that is not an NPU
    # claim, not a portability claim, and not a full-suite claim. Still compile-probe it
    # and revalidate on the active profile before adapting; if the probe rejects it,
    # re-query the installed fill/broadcast API for a documented substitute rather than
    # guessing one.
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
