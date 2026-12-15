# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Flat elementwise reference kernel (AIV role) for Implement to adapt.

Reference asset, not a runtime package: no ``launch``, GM output allocation, or
sibling import. Adapt the complete ``a + b`` expression to the brief and inline the
selected structure into self-contained ``operator.py`` with Verify-supplied output
storage. Installed rules are canonical in ``references/vector.md``.

Structure: each worker owns ``slab = tile * iters`` at ``worker * slab``. Interior
tiles are wholly in extent; there is at most one masked tail per worker, using the
expression-neutral pad and a clamped store. Named values are ``tile``, ``iters``
(a multiple of ``uf``), and integer ``uf >= 1``; ``slab`` is derived. Host coverage
uses the actual launched worker count and never a baked core count.

Worker assumption: the executable expression assumes the shared-parent-block model,
``worker = block_idx() * sub_block_num() + sub_block_idx()``. Under unit-enumerated
``block_idx()``, use ``worker = block_idx()`` instead. Re-query index/count units for
the selected ``cv_ratio`` and active profile, require dense unique ``[0,W)`` IDs, and
derive host coverage in the same unit; see ``references/vector.md``.

Explicit assumptions: contiguous 1-D storage with ``length > 0`` (zero is the host
no-op branch); ``tile,iters,uf >= 1``; ``W * slab >= length`` with disjoint windows;
and an idle-worker guard before any access. For non-add expressions, choose a neutral
``pad_value`` or otherwise prevent padded NaN/Inf from reaching valid output.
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
        tail = remaining - n_full * tile  # 0 <= tail < tile: at most one masked tail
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
