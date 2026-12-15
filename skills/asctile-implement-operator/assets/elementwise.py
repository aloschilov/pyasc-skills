# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flat elementwise reference kernel (AIV role) for Implement to adapt.

Reference asset, NOT a runtime package: it defines no ``launch``, allocates no GM
output, and imports no sibling. The candidate ``operator.py`` inlines/adapts this
body, owns the single ``launch`` boundary, and receives Verify-supplied ``new_output``
storage. The per-element expression ``a + b`` below is a complete, correct vector
add; it is the adaptation point — replace it with the brief's elementwise math and
keep the loop/tail structure. See ``references/vector.md`` for the installed rules.

Structure (contiguous slab + full-tile loop + single masked tail):
  * every worker owns one contiguous ``slab = tile * iters`` at ``worker * slab``;
  * interior full tiles are wholly inside the true extent, so they load/store the
    full ``tile`` with no mask and never touch memory past ``length``;
  * exactly the final tile of the final worker is ragged: it loads with
    ``real_shape=[tail]`` and an expression-neutral ``pad_value`` and stores clamped
    with ``real_shape=[tail]``. Padding never reaches a valid output element.

Named tunable inputs (each one source definition; dependent quantities are
expressions): ``tile`` (working extent), ``iters`` (planned outer trip count, a
multiple of ``uf``), ``uf`` (unroll factor). ``slab`` is derived as ``tile * iters``.
The host derives a positive grid from the true extent and the queried core count and
passes the launched ``asctile.block_num()`` into indexing — never a baked core count.

Explicit assumptions: contiguous 1-D storage of ``length`` elements; ``length > 0``
(a zero extent is the host zero-launch no-op branch, handled before any positive
grid); ``tile >= 1``, ``iters >= 1``, ``uf >= 1``; the schedule over-provisions
coverage (``active * tile * iters >= length``) and the runtime clamp below excludes
every empty/out-of-extent access. For an expression other than add, choose the
neutral ``pad_value`` (e.g. 1 for multiply) or otherwise ensure padded lanes cannot
produce NaN/Inf in a valid output; never rely on an omitted pad becoming zero.
"""

from asc.experimental import asctile


@asctile.jit
def elementwise_flat(a_ptr: asctile.GlobalAddress, b_ptr: asctile.GlobalAddress,
                     out_ptr: asctile.GlobalAddress, length: int,
                     tile: asctile.ConstExpr[int], iters: asctile.ConstExpr[int],
                     uf: asctile.ConstExpr[int]):
    """Out-of-place ``out = a + b`` over ``length`` contiguous elements (two inputs).

    Extra inputs/outputs are symmetric ``copy_in``/``copy_out`` slots. The expression
    ``a + b`` is the elementwise adaptation point; the loop/tail structure is invariant.
    """
    a_gm = asctile.global_tensor(a_ptr, [length])
    b_gm = asctile.global_tensor(b_ptr, [length])
    out_gm = asctile.global_tensor(out_ptr, [length])

    slab = tile * iters  # derived per-worker window
    worker = asctile.block_idx() * asctile.sub_block_num() + asctile.sub_block_idx()
    base = worker * slab
    if base < length:  # guard: no tile starts past the true extent
        remaining = min(length - base, slab)  # this worker's real window
        n_full = remaining // tile
        tail = remaining - n_full * tile  # 0 <= tail < tile: the single masked tail
        for i in asctile.range(n_full, unroll_factor=uf):
            off = base + i * tile
            a = asctile.copy_in(a_gm, [off], [tile])  # interior: wholly in-bounds
            b = asctile.copy_in(b_gm, [off], [tile])
            asctile.copy_out(a + b, out_gm, [off])
        if tail > 0:
            off = base + n_full * tile
            # Tail tile only: real_shape clamps both DMA ends to the ragged extent;
            # pad_value=0 is the additive identity, so pad lanes are inert for a + b.
            a = asctile.copy_in(a_gm, [off], [tile], real_shape=[tail], pad_value=0)
            b = asctile.copy_in(b_gm, [off], [tile], real_shape=[tail], pad_value=0)
            asctile.copy_out(a + b, out_gm, [off], real_shape=[tail])
