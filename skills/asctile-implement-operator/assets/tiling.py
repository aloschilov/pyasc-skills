# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure-Python initial-tiling helpers (reference asset for Implement to adapt).

This module is **pure standard-library Python**: it imports no AscTile, no Torch,
and never queries hardware. Every capacity, core count, shape, and itemsize is an
explicit argument supplied by the caller from the queried active profile. There is
no silent default-capacity fallback and no broad exception suppression: invalid or
zero inputs raise ``ValueError`` so a bad schedule is never produced silently.

These are hand-checkable sizing/scheduling formulas, not an acceptance oracle. The
256-byte minimum tile and the minimum-iteration group count are labelled **initial
heuristics**; the queried bank capacity is always the hard bound. The final tile,
grid, and unroll values belong in the candidate ``operator.py`` and must be checked
against actual compiler consumption (``Launcher.check_memory_overflow``) on hardware.

Adapted from the upstream ``templates/tiling.py`` scheduling/budget ideas; the
978-line generator, registry, ``TilingResult`` machinery, ``_DEFAULT_CAPS`` hardware
fallback, and Torch discovery are deliberately NOT carried over. See NOTICE.
"""

from typing import Optional, Tuple

#: Every 2-D+ UB tile last dimension and every on-chip DMA unit is a multiple of this.
ALIGN_BYTES = 32

#: Initial heuristic (not a hardware fact): no flat tile smaller than 256 bytes
#: (8 aligned 32-byte DMA units) unless the whole extent is smaller. When the work
#: cannot feed the full grid with such tiles, the grid shrinks instead of the tile.
MIN_TILE_BYTES = 256
MIN_TILE_UNITS = MIN_TILE_BYTES // ALIGN_BYTES  # 8

#: Initial heuristic (not a hardware fact): minimum complete unroll groups in the
#: outer-most loop so the pipeline has steady-state work. Always yields to capacity.
MIN_OUTER_GROUPS = 2


def _require_positive(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def ceildiv(a: int, b: int) -> int:
    """Ceiling division ``ceil(a / b)`` for ``a >= 0``, ``b > 0`` (integer-only)."""
    if not isinstance(a, int) or a < 0:
        raise ValueError(f"numerator must be a non-negative int, got {a!r}")
    _require_positive("denominator", b)
    return -(-a // b)


def align_up(value: int, unit: int) -> int:
    """Smallest multiple of ``unit`` that is ``>= value`` (``value >= 0``)."""
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"value must be a non-negative int, got {value!r}")
    _require_positive("unit", unit)
    return ceildiv(value, unit) * unit


def align_down(value: int, unit: int) -> int:
    """Largest multiple of ``unit`` that is ``<= value`` (``value >= 0``)."""
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"value must be a non-negative int, got {value!r}")
    _require_positive("unit", unit)
    return (value // unit) * unit


def elems_per_align_unit(itemsize: int) -> int:
    """Elements per 32-byte unit: 8 for fp32, 16 for fp16/bf16, 32 for int8, 4 for fp64.

    ``itemsize`` must divide the 32-byte unit; a non-dividing itemsize has no legal
    aligned 2-D tile and is rejected rather than rounded.
    """
    _require_positive("itemsize", itemsize)
    if ALIGN_BYTES % itemsize:
        raise ValueError(f"itemsize {itemsize} does not divide the {ALIGN_BYTES}-byte unit")
    return ALIGN_BYTES // itemsize


def positive_grid(total: int, tile: int, max_workers: int) -> int:
    """Launch grid: a positive worker count ``<= max_workers`` covering ``total``.

    ``grid = max(1, min(max_workers, ceildiv(total, tile)))``. The caller supplies
    ``max_workers`` from the queried core count; this helper never reads hardware.
    """
    _require_positive("total", total)
    _require_positive("tile", tile)
    _require_positive("max_workers", max_workers)
    return max(1, min(max_workers, ceildiv(total, tile)))


def ub_tile_elems(ub_bytes: int, reserve: int, itemsize: int, live: int,
                  buffers: int, unit: Optional[int] = None) -> int:
    """Largest aligned element count whose full live set fits the UB budget.

    ``budget = ub_bytes - reserve``; one element costs ``itemsize * live * buffers``
    bytes across all simultaneously live tensors and ping-pong buffers. The result
    is aligned down to ``unit`` (default: elements per 32-byte unit). Raises
    ``ValueError`` when not even one aligned ``unit`` fits the budget — the minimum
    never exceeds the hard budget. ``live`` counts every distinct live UB tensor
    (inputs + outputs + temporaries); ``buffers`` is the buffering depth justified
    by the loop structure.
    """
    _require_positive("ub_bytes", ub_bytes)
    if not isinstance(reserve, int) or reserve < 0:
        raise ValueError(f"reserve must be a non-negative int, got {reserve!r}")
    _require_positive("itemsize", itemsize)
    _require_positive("live", live)
    _require_positive("buffers", buffers)
    budget = ub_bytes - reserve
    if budget <= 0:
        raise ValueError(f"UB budget must be > 0 after reserve, got {budget}")
    unit = elems_per_align_unit(itemsize) if unit is None else unit
    _require_positive("unit", unit)
    per_elem = itemsize * live * buffers
    aligned = align_down(budget // per_elem, unit)
    if aligned < unit:
        raise ValueError(f"UB budget {budget} fits no aligned {unit}-element tile "
                         f"(one unit needs {unit * per_elem} bytes)")
    return aligned


def contiguous_schedule(total: int, ub_cap: int, unit: int, uf: int, grid: int,
                        min_tile: Optional[int] = None) -> Tuple[int, int, int]:
    """Contiguous-slab schedule ``(tile, iters, active)`` for ``total`` work units.

    Each active worker owns one contiguous slab ``tile * iters`` at ``worker * slab``;
    the ragged edge of the whole extent falls in the final tile of the final worker.
    Policy order (adapted from upstream P1..P4):

    * grid (``active``) is bounded by the supplied ``grid`` and shrinks before the
      tile grows below the heuristic floor;
    * ``iters`` is a multiple of ``uf`` with at least ``MIN_OUTER_GROUPS`` groups
      (initial heuristic) so the uniform planned loop bound needs no clamp;
    * ``tile`` is aligned to ``unit`` and capped by ``align_down(ub_cap, unit)``
      (the hard UB ceiling); ``ValueError`` when ``ub_cap`` fits no aligned unit;
    * the 256-byte floor (``MIN_TILE_UNITS * unit`` or explicit ``min_tile``,
      aligned up to ``unit``) is an initial heuristic that yields to ``ub_cap``
      when they conflict.

    Invariant: ``active * tile * iters >= total``, ``1 <= active <= grid``,
    ``iters % uf == 0``, ``tile % unit == 0``, ``tile <= ub_cap``. Zero/negative
    ``total``, ``ub_cap``, ``unit``, ``uf``, or ``grid`` raise ``ValueError``.
    """
    _require_positive("total", total)
    _require_positive("ub_cap", ub_cap)
    _require_positive("unit", unit)
    _require_positive("uf", uf)
    _require_positive("grid", grid)
    heuristic_floor = max(unit, min_tile if min_tile is not None else MIN_TILE_UNITS * unit)
    if min_tile is not None:
        _require_positive("min_tile", min_tile)
    cap = align_down(ub_cap, unit)  # hard ceiling, aligned: tile=cap must stay legal
    if cap < unit:
        raise ValueError(f"ub_cap {ub_cap} fits no aligned {unit}-element tile")
    # heuristic floor never exceeds the hard ceiling and stays aligned (cap is a
    # multiple of unit, so align_up of anything <= cap cannot pass cap)
    floor = align_up(min(heuristic_floor, cap), unit)
    groups = max(uf * MIN_OUTER_GROUPS, uf)
    tile = align_up(max(1, ceildiv(total, grid * groups)), unit)
    if tile > cap:  # capacity ceiling reached -> more iterations (keep uf divisibility)
        tile = cap
        iters = max(groups, align_up(ceildiv(total, grid * tile), uf))
        active = max(1, min(grid, ceildiv(total, tile * iters)))
    else:
        tile = min(max(floor, tile), align_up(total, unit))
        slab = tile * groups
        active = max(1, min(grid, ceildiv(total, slab)))
        iters = max(groups, align_up(ceildiv(total, active * tile), uf))
    while active * tile * iters < total:  # coverage invariant; uf stays intact
        if active < grid:
            active += 1
        else:
            iters += uf
    return int(tile), int(iters), int(active)


def tail_of(total: int, slab: int, tile: int, active: int) -> int:
    """Ragged remainder of the last tile in a contiguous ``active``-worker split.

    ``last = total - (active - 1) * slab`` is the final worker's real window; the
    tail is ``last % tile`` (0 when the extent is aligned to the tile).
    """
    _require_positive("total", total)
    _require_positive("slab", slab)
    _require_positive("tile", tile)
    _require_positive("active", active)
    last = max(0, total - (active - 1) * slab)
    return last % tile


def tail_class(tail_elems: int, tile_elems: int, itemsize: int) -> str:
    """Classify a tail tile's alignment padding (drives the kernel tail path).

    ``aligned`` (no ragged edge), ``sub_unit`` (real extent < one 32-byte unit),
    ``pad_small`` (pad <= 32 bytes, one masked DMA), ``pad_large`` (pad > 32 bytes).
    """
    if not isinstance(tail_elems, int) or tail_elems < 0:
        raise ValueError(f"tail_elems must be a non-negative int, got {tail_elems!r}")
    _require_positive("tile_elems", tile_elems)
    unit = elems_per_align_unit(itemsize)
    if tail_elems == 0 or tail_elems == tile_elems:
        return "aligned"
    if tail_elems < unit:
        return "sub_unit"
    if (tile_elems - tail_elems) * itemsize <= ALIGN_BYTES:
        return "pad_small"
    return "pad_large"


# --------------------------------------------------------------------------- Cube banks
# L0A, L0B, L0C, and L1 are independent banks with separate capacities; never pool
# L0A+L0B into one limit. The live-copy multipliers below are initial buffering
# heuristics (two operand images in flight), NOT exact physical-buffer counts: the
# caller passes the live copies justified by the actual loop/buffering structure and
# verifies against compiler-reported consumption.


def cube_base_k(l0a_bytes: int, l0b_bytes: int, base_m: int, base_n: int,
                itemsize: int, unit: int, a_copies: int = 2, b_copies: int = 2) -> int:
    """Largest aligned K slab whose A and B operand images fit their own banks.

    A slice ``[base_m, base_k]`` costs ``base_m * base_k * itemsize`` in L0A; B slice
    ``[base_k, base_n]`` costs ``base_k * base_n * itemsize`` in L0B. Each bank is
    budgeted independently with its own live-copy count; ``base_k`` is the aligned
    minimum of the two per-bank K limits. Raises ``ValueError`` when one ``unit``
    of K does not fit a bank — the minimum never exceeds the hard budget.
    """
    _require_positive("l0a_bytes", l0a_bytes)
    _require_positive("l0b_bytes", l0b_bytes)
    _require_positive("base_m", base_m)
    _require_positive("base_n", base_n)
    _require_positive("itemsize", itemsize)
    _require_positive("unit", unit)
    _require_positive("a_copies", a_copies)
    _require_positive("b_copies", b_copies)
    k_a = l0a_bytes // (a_copies * base_m * itemsize)
    k_b = l0b_bytes // (b_copies * base_n * itemsize)
    k = align_down(min(k_a, k_b), unit)
    if k < unit:
        raise ValueError(f"no aligned {unit}-K slab fits the bank budgets "
                         f"(L0A K limit {k_a}, L0B K limit {k_b})")
    return k


def cube_l1_k(l1_bytes: int, reserve: int, base_m: int, base_n: int,
              itemsize: int, base_k: int, live_copies: int = 4) -> int:
    """Largest L1 K slab (whole ``base_k`` slices) staging A and B for the K loop.

    L1 holds the simultaneously live A/B staging tiles: ``live_copies *
    (base_m + base_n) * k_L1 * itemsize`` bytes (initial heuristic ``live_copies=4``
    = two operands x two ping-pong images). The result is a whole multiple of
    ``base_k``; raises ``ValueError`` when a single ``base_k`` slice does not fit
    the budget — the minimum never exceeds the hard budget.
    """
    _require_positive("l1_bytes", l1_bytes)
    if not isinstance(reserve, int) or reserve < 0:
        raise ValueError(f"reserve must be a non-negative int, got {reserve!r}")
    _require_positive("base_m", base_m)
    _require_positive("base_n", base_n)
    _require_positive("itemsize", itemsize)
    _require_positive("base_k", base_k)
    _require_positive("live_copies", live_copies)
    budget = l1_bytes - reserve
    if budget <= 0:
        raise ValueError(f"L1 budget must be > 0 after reserve, got {budget}")
    per_k = live_copies * (base_m + base_n) * itemsize
    k = align_down(budget // per_k, base_k)
    if k < base_k:
        raise ValueError(f"L1 budget {budget} fits no whole base_k={base_k} slice "
                         f"(one slice needs {base_k * per_k} bytes)")
    return k


def cube_accumulator_fits(l0c_bytes: int, base_m: int, base_n: int, acc_itemsize: int = 4) -> bool:
    """Whether one ``[base_m, base_n]`` accumulator fits the independent L0C bank.

    Cube accumulation is fp32 (``acc_itemsize=4``); the accumulator lives in L0C for
    the whole K loop. This is a single-accumulator sizing check, not the full live-set
    proof (count every simultaneously live L0C result for the actual structure).
    """
    _require_positive("l0c_bytes", l0c_bytes)
    _require_positive("base_m", base_m)
    _require_positive("base_n", base_n)
    _require_positive("acc_itemsize", acc_itemsize)
    return base_m * base_n * acc_itemsize <= l0c_bytes
