# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-expert Cube tile ownership, memory footprints and panel rates.

[Role] Resolve integer, MX, and floating-point physical panels for grouped matrix products.
[Invariants] Round issue per tile and count repeated GM requests on their actual owners.
[Timeouts & Locks] No blocking calls or locks.
[Side-Effect Policy] Pure calculations over the bound hardware and invocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby, pairwise
from math import ceil, log2
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, StridedColdSurfacePoint
from mindie_agent.sim.ir.leaf_program import PipeCapTerm, PipeWorkTerm
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_enums import (
    ExpertGroupEncoding,
    Int4Expansion,
    PhysicalLayout,
    ScalePacking,
    WeightFormat,
)
from mindie_agent.sim.ir.physical_plan import PhysicalFamily
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

_MX_SCALE_BLOCK = 32
_ACCUMULATOR_BYTES = 4
_INT4_UNPACK_OPS_PER_BYTE = 3
_LEGACY_TILE_M = 128
_HALF_TILE_M = 256
_ANTIQ_TILE_M_WITH_BIAS = 240
_A5_HALF_L0_TILE_K = 64
_A5_HALF_PART_A_BYTES = 256 * 1024  # GroupedNoQuantMatmulTiling::CalL1Tiling.
_A5_HALF_L2_ALIGN = 128
_DECODE_MAX_GROUP_ROWS = 32
_DECODE_SINGLE_N = 1024
_MX_TRIPLE_BUFFER = 3
_MX_K_PANEL_BYTES = 128
_MX_L1_BURST_BYTES = 64 * 1024  # GroupedQmmBasicApiTiling::GetDepthWithHighBW.
_MX_BURST_ALIGNMENT = 256
_MX_MAX_SCALE_FACTOR = 127  # SCALER_FACTOR_MAX in grouped_quant_matmul_tiling.h.
# Arch35 weight_quant_tool.h, InitMx and MxA8W4Init. These are allocations,
# independent of the number of valid bytes copied from GM.
_MX_CAST_K_WINDOW = 4096
_MX_CAST_SCALE_GROUPS = _MX_CAST_K_WINDOW // _MX_SCALE_BLOCK
_MX_CAST_A_BYTES = 80 * 1024
_MX_CAST_SCALE_BYTES = 32 * 1024
_MX_CAST_BIAS_BYTES = 4 * 1024
_MX_CAST_UB_BYTES = (80 + 128 + 1 + 2 * 16) * 1024
_MX_CAST_L0_K = 128
_MX_CAST_VECTOR_INSTRUCTIONS = 5  # Three shifts, select, and mask.
_MX_CAST_GATHER_K = 8 * 2 * _MX_SCALE_BLOCK
_MX_CAST_TRANS_ID_BYTES = 128 * 2
_MX_CAST_MIN_N = 128
_MX_CAST_WIDE_N = 4096
_MX_CAST_THRESHOLD_BPS = 2 * 1024 * 10**9
_MX_CAST_BALANCE_NUM = 8
_MX_CAST_BALANCE_DEN = 10
_MX_CAST_DISTRIBUTED_TAIL_DIVISOR = 3
_CUBE_FRACTAL_BITS = 256
_ANTIQ_M_RESPLIT = 4
_L1_PANEL_K = 256
_PING_PONG_SLOTS = 2
_CUBE_TILE_N = 256
_CUBE_FRACTAL_MN = 16
_INT8_C0 = 32
_PACKED_SCALE_BYTES = 8
_S8S4_GROUP_K = 256
_A5_INT4_TILE_K = 128
_ANTIQ_REGISTER_BYTES = 256
_FP32_BYTES = 4
_NZ_LAYOUTS = frozenset({"NZ", "FRACTAL_NZ", "FRACTAL_NZ_C0_16", "FRACTAL_NZ_C0_32"})
_GROUPED_TAIL_N_GRANULE: Final = 128

_SOURCE_M_WINDOW_TILES = 4
_CATLASS_SWIZZLE_TILES = 3
ExpandedInt4 = Literal["none", "s8s4", "s4s4"]


@dataclass(frozen=True, slots=True)
class Bf16Tile:
    m: int
    n: int
    k: int
    l1_k: int

    @property
    def buffers(self) -> dict[str, int]:
        return {"l1": 2 * (self.m + self.n) * self.l1_k * 2,
                "l0a": 2 * self.m * self.k * 2,
                "l0b": 2 * self.n * self.k * 2,
                "l0c": self.m * self.n * _ACCUMULATOR_BYTES}


def owner_tiles(rows: tuple[int, ...], n: int, tile: Bf16Tile, cores: int) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    owners: list[list[tuple[int, int, int]]] = [[] for _ in range(cores)]
    cursor = 0
    for bank, m in enumerate(rows):
        # Source ASWT uses M-window=4 and reverses N on alternate windows.
        nm, nn = ceil(m / tile.m), ceil(n / tile.n)
        if not nm:
            continue
        main = min(_SOURCE_M_WINDOW_TILES, nm)
        last_window = nm // main - 1
        for window in range(last_window + 1):
            start = window * main
            end = nm if window == last_window else start + main
            for ni0 in range(nn):
                ni = nn - 1 - ni0 if window % 2 else ni0
                for mi in range(start, end):
                    owners[cursor % cores].append((bank, min(tile.m, m - mi * tile.m),
                                                  min(tile.n, n - ni * tile.n)))
                    cursor += 1
    return tuple(tuple(value) for value in owners)


def catlass_owner_tiles(
    rows: tuple[int, ...], n: int, tile: Bf16Tile, cores: int,
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Walk the three-tile Catlass swizzle and carry the owner across banks."""
    owners: list[list[tuple[int, int, int]]] = [[] for _ in range(cores)]
    cursor = 0
    m_first = sum(rows) >= len(rows) * n
    nn = ceil(n / tile.n)
    for bank, m in enumerate(rows):
        nm = ceil(m / tile.m)
        stripe_axis, cross_axis = (nm, nn) if m_first else (nn, nm)
        for stripe, start in enumerate(range(0, stripe_axis, _CATLASS_SWIZZLE_TILES)):
            cross = range(cross_axis - 1, -1, -1) if stripe % 2 else range(cross_axis)
            for j in cross:
                for i in range(start, min(start + _CATLASS_SWIZZLE_TILES, stripe_axis)):
                    mi, ni = (i, j) if m_first else (j, i)
                    owners[cursor].append((bank, min(tile.m, m - mi * tile.m),
                                           min(tile.n, n - ni * tile.n)))
                    cursor = (cursor + 1) % cores
    return tuple(tuple(tiles) for tiles in owners)


_MX_BITS = MappingProxyType({"mxfp4": 4, "mxfp8": 8})
_DTYPES = MappingProxyType({"w8a8": "int8", "w4a8": "int8", "fp8": "fp8_e4m3", "fp4": "fp4_e2m1",
           "fp8_e4m3fn": "fp8_e4m3", "mx_fp4": "mxfp4", "mx_fp8": "mxfp8",
           "mxfp4_e2m1": "mxfp4", "mxfp8_e4m3": "mxfp8"})


def _ceildiv(value: int, block: int) -> int:
    return (value + block - 1) // block


def _align(value: int, block: int) -> int:
    return _ceildiv(value, block) * block


def _dtype(value: str) -> str:
    return _DTYPES[value] if value in _DTYPES else canonical_format(value)


def _weight_dtype(value: str) -> str:
    return "int4" if value in {WeightFormat.W4A8.value, WeightFormat.W4A16.value} else _dtype(value)


def _bits(dtype: str) -> int:
    return _MX_BITS[dtype] if dtype in _MX_BITS else int(8 * dtype_bytes(dtype))


def _row_bytes(columns: int, bits: int) -> int:
    return _ceildiv(columns * bits, 8)


def _scale_row(width: int, group_size: int, scale_dtype: str, *, mx: bool, paired: bool = True) -> int:
    if mx:
        groups = _ceildiv(width, _MX_SCALE_BLOCK)
        return _align(groups, 2) if paired else groups
    if group_size:
        if not scale_dtype:
            raise ValueError("grouped_matrix_requires_scale_dtype")
        return _ceildiv(width, group_size) * _row_bytes(1, _bits(scale_dtype))
    return 0


def _operand_bytes(rows: int, columns: int, dtype: str, *, nz: bool, transpose: bool) -> int:
    bits = _bits(dtype)
    if nz:
        outer, inner = (rows, columns) if transpose else (columns, rows)
        return _align(outer, _CUBE_FRACTAL_MN) * _row_bytes(_align(inner, _CUBE_FRACTAL_BITS // bits), bits)
    return rows * _row_bytes(columns, bits) if transpose else columns * _row_bytes(rows, bits)


@dataclass(frozen=True, slots=True)
class _ExpertRun:
    """Consecutive tiles on one owner which can share an expert's panel queue."""

    load_bytes: int
    issued: int


@dataclass(frozen=True, slots=True)
class _MatrixWork:
    issued: int
    useful: int
    owner_issued: int
    activation_bytes: int
    weight_bytes: int
    weight_param_bytes: int
    compulsory_weight_per_expert: int
    activation_hits: int
    weight_hits: int
    mte1_bytes: int
    issued_k: int
    l1: int
    l0a: int
    l0b: int
    l0c: int
    panel_waves: int
    active_owners: int
    owner_load_bytes: int
    owner_banks: int
    owner_runs: tuple[tuple[_ExpertRun, ...], ...]
    owner_weight_stripe: int
    owner_tiles: int
    owner_l0_steps: int
    weight_panel_k: int
    prefetch_slots: int
    weight_tile_n: int
    base_m: int
    base_n: int
    owner_l0_bytes: tuple[tuple[int, int, int], ...]
    bypass_weight: bool
    dequant_ops: int = 0
    dequant_bytes: int = 0
    dequant_ub_bytes: int = 0
    dequant_register_work: tuple[PipeWorkTerm, ...] = ()
    activation_scale_bytes: int = 0
    activation_scale_hits: int = 0
    weight_scale_bytes: int = 0
    weight_offset_bytes: int = 0
    bias_bytes: int = 0
    scale_to_l1_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _Antiquant:
    group_size: int
    scale_dtype: str
    offset_dtype: str = ""


@dataclass(frozen=True, slots=True)
class _PostInputs:
    """Only the AIV following Fixpipe reads these parameters."""

    scale: bool
    offset: bool
    bias: bool


def _antiquant_register_work(
    spec: MatrixKernelSpec, antiquant: _Antiquant, reloads: int, *, nz: bool,
) -> tuple[PipeWorkTerm, ...]:
    lanes = _ANTIQ_REGISTER_BYTES // _row_bytes(1, _bits(_dtype(spec.dtype_a)))
    planes = 1 + bool(antiquant.offset_dtype)
    selects = 0
    if not nz and spec.transpose_b:
        fragments = spec.n * _ceildiv(spec.k, lanes) * reloads
        param_loads = spec.n * reloads * planes * _ceildiv(spec.k, _L1_PANEL_K)
        if antiquant.group_size:
            # ND NK reads and selects [G, N] broadcasts into a K register.
            groups_per_register = max(1, lanes // antiquant.group_size)
            param_loads = fragments * planes * groups_per_register
            selects = fragments * planes * (groups_per_register - 1)
    elif nz:
        # NZ expands and broadcasts one fractal channel block at a time.
        n_blocks = _ceildiv(spec.n, _CUBE_FRACTAL_MN) * reloads
        k = _align(spec.k, _CUBE_FRACTAL_MN)
        fragments = n_blocks * _ceildiv(k * _CUBE_FRACTAL_MN, lanes)
        param_loads = n_blocks * planes * _ceildiv(k, antiquant.group_size or _L1_PANEL_K)
        if antiquant.group_size and spec.transpose_b:
            # Transposed NZ broadcasts one parameter per half fractal.
            param_loads = fragments * planes
    else:
        n_fragments = _ceildiv(spec.n, lanes) * reloads
        fragments = n_fragments * spec.k
        param_loads = n_fragments * planes * _ceildiv(spec.k, antiquant.group_size or _L1_PANEL_K)
    loads = fragments + param_loads
    arithmetic = fragments * (2 + bool(antiquant.offset_dtype))
    return (
        # PIPE_V issues casts, arithmetic and selects. UB instructions
        # have their own load and store service limits.
        PipeWorkTerm("pipe_v_issue", arithmetic + selects, "instructions"),
        PipeWorkTerm("reg_ub_accesses", loads, "instructions"),
        PipeWorkTerm("reg_ub_stores", fragments, "instructions"),
    )


def _antiquant_tile_m(rows: int, base: int) -> int:
    # The basic-block controller balances medium expert tails across two or
    # four M tiles. These are logical splits, before each MAD rounds to a fractal.
    if base < rows < base * _ANTIQ_M_RESPLIT:
        return _ceildiv(rows, _PING_PONG_SLOTS if rows <= base * _PING_PONG_SLOTS else _ANTIQ_M_RESPLIT)
    return base


_ExpertTile = tuple[int, int, int]
_Owners = tuple[tuple[_ExpertTile, ...], ...]


def _expert_index(tile: _ExpertTile) -> int:
    """Consecutive tiles in one expert bank share the resident weight panel."""
    return tile[0]


def _tail_owners(owners: _Owners, rows: tuple[int, ...], tile: Bf16Tile, n: int) -> _Owners:
    """Split the final ASWT round on legal M16/N128 boundaries only."""
    used = len(owners)
    tail = sum(map(len, owners)) % used
    if not tail or tail > used // 2 or any(bucket[-1][0] != len(rows) - 1 for bucket in owners[:tail]):
        # A rotated partial round would index tiles of the preceding group.
        return owners
    spare = used // tail
    m_parts = min(_ceildiv((rows[-1] - 1) % tile.m + 1, _CUBE_FRACTAL_MN), spare)
    n_parts = min(_ceildiv((n - 1) % tile.n + 1, _GROUPED_TAIL_N_GRANULE), spare)
    while m_parts * n_parts > spare:
        if m_parts >= n_parts:
            m_parts -= 1
        else:
            n_parts -= 1
    if m_parts * n_parts == 1:
        return owners
    buckets = [list(pieces[:-1] if owner < tail else pieces) for owner, pieces in enumerate(owners)]
    for parent, pieces in enumerate(owners[:tail]):
        expert, height, width = pieces[-1]
        bm = _align(_ceildiv(height, m_parts), _CUBE_FRACTAL_MN)
        bn = _align(_ceildiv(width, n_parts), _GROUPED_TAIL_N_GRANULE)
        for m_part, m_start in enumerate(range(0, height, bm)):
            for n_part, n_start in enumerate(range(0, width, bn)):
                owner = (parent * m_parts + m_part) * n_parts + n_part
                buckets[owner].append((expert, min(bm, height - m_start), min(bn, width - n_start)))
    return tuple(tuple(bucket) for bucket in buckets)


def _expanded_l1(arch: DieMicroarchSpec, m: int, n: int, k: int, *, a4w4: bool) -> tuple[int, int]:
    """CalL1Depth and ValidateFixedTileResources reserve two A/B/scale stages."""
    half = arch.l1_bytes // _PING_PONG_SLOTS
    a = _align(m, _CUBE_FRACTAL_MN) * _align(k, _INT8_C0)
    b = _align(n, _CUBE_FRACTAL_MN if a4w4 else _INT8_C0) * _align(k, _INT8_C0)
    scale = _align(n * _PACKED_SCALE_BYTES, _INT8_C0)
    if a4w4:
        # A and B may have different depths. Reduce the larger allocation
        # until a scale strip fits next to both panels in half the L1.
        ka, kb = half // (2 * a), half // (2 * b)
        while ka and kb and ka * a + kb * b + scale > half:
            if ka * a >= kb * b:
                ka -= 1
            else:
                kb -= 1
    else:
        ka = kb = _ceildiv(_S8S4_GROUP_K, k)
    size = _PING_PONG_SLOTS * (ka * a + kb * b + scale)
    if size > arch.l1_bytes or not ka or not kb:
        raise ModelingError("grouped_int4_panels_exceed_l1")
    return min(ka, kb) * k, size


@dataclass(frozen=True, slots=True)
class _L1Panels:
    a_k: int
    b_k: int
    size: int
    slots: int


def _mx_cast_widths(spec: MatrixKernelSpec, arch: DieMicroarchSpec, groups: int,
                    cores: int, peak_flops: float) -> tuple[int, ...]:
    """N-first resplit for Arch35 MXA8W4_NZNK, independent of device groupList values."""
    n = spec.n
    count = _ceildiv(n, _CUBE_TILE_N)
    wave = cores * _CUBE_TILE_N
    hbm = arch.chip_pipe_rate("hbm")
    tail = groups * count % cores
    candidates = range(_CUBE_TILE_N, _MX_CAST_MIN_N - 1, -_INT8_C0)

    def fixed(width: int) -> tuple[int, ...]:
        return tuple(min(n - start, width) for start in range(0, n, width))

    def balanced(tiles: int, total: int) -> tuple[int, ...]:
        # The host splits an integral number of C0s. Mask only the last tail.
        width, extra = divmod(_ceildiv(total, _INT8_C0), tiles)
        blocks = (width * _INT8_C0,) * (tiles - extra) + ((width + 1) * _INT8_C0,) * extra
        return (*blocks[:-1], blocks[-1] - (-total % _INT8_C0))

    def full_enough(tasks: int) -> bool:
        used = tasks % cores
        return not used or used * _MX_CAST_BALANCE_DEN > _MX_CAST_BALANCE_NUM * cores

    # CalcMxA8W4BandwidthResplit probes balanced candidates using the
    # declared M, before routing. Use the bound die rates for the comparison.
    by_bandwidth = (hbm > _MX_CAST_THRESHOLD_BPS and n <= wave
                    and spec.grouped.value.group_list_type in {ExpertGroupEncoding.COUNT.value, ExpertGroupEncoding.CUMSUM.value})
    rows = _ceildiv(spec.m, groups)
    strips = _ceildiv(rows, _HALF_TILE_M)
    height = _ceildiv(rows, strips) if strips else 0
    if by_bandwidth and height >= _HALF_TILE_M // 2:
        l2 = arch.chip_pipe_rate("l2")
        a = spec.m * (_MX_SCALE_BLOCK + 1)
        b = n * (_MX_SCALE_BLOCK // 2 + 1)
        for candidate in candidates:
            blocks = _ceildiv(n, candidate)
            tasks = groups * strips * blocks
            if tasks < cores or not full_enough(tasks):
                continue
            cold = (a + b) / (blocks * a + strips * b)
            required = peak_flops * (1 / candidate + 1 / (2 * height)) / 2
            if required < 1 / (cold / hbm + (1 - cold) / l2):
                return fixed(_align(_ceildiv(n, blocks), _INT8_C0))
    distributed = (by_bandwidth and groups > 1 and n >= _MX_CAST_WIDE_N and groups * count >= cores
                   and (not tail or tail >= _ceildiv(cores, _MX_CAST_DISTRIBUTED_TAIL_DIVISOR)))
    if not n % wave:
        return fixed(_CUBE_TILE_N)
    if n > cores * _MX_CAST_MIN_N and not distributed:
        prefix = max(0, (n // wave - 1) * cores)
        remain = n - prefix * _CUBE_TILE_N
        return (_CUBE_TILE_N,) * prefix + balanced(_ceildiv(remain, wave) * cores, remain)
    if groups * count < cores:
        return balanced(max(1, n // _MX_CAST_MIN_N), n)
    # TraverseForBalanceBaseN must preserve the number of rounds.
    rounds = _ceildiv(groups * count, cores)
    for candidate in candidates:
        tasks = groups * _ceildiv(n, candidate)
        if _ceildiv(tasks, cores) == rounds and full_enough(tasks):
            return fixed(candidate)
    return fixed(_align(_ceildiv(n, count), _INT8_C0))


def _mx_cast_owners(rows: tuple[int, ...], widths: tuple[int, ...], cores: int,
                    base_m: int) -> _Owners:
    buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(cores)]
    cursor = 0
    for bank, size in enumerate(rows):
        if not size:
            continue
        height = _ceildiv(size, _ceildiv(size, base_m))
        for start in range(0, size, height):
            for width in widths:
                buckets[cursor % cores].append((bank, min(height, size - start), width))
                cursor += 1
    return tuple(tuple(bucket) for bucket in buckets)


def _mx_cast_panel_waves(owners: _Owners, k: int) -> tuple[int, int]:
    """The V310 controller and BasicApiV1::Iterate choose K widths separately."""
    large = 2 * _L1_PANEL_K
    l1 = l0 = 0
    for pieces in owners:
        steps = panels = 0
        for _, m, n in pieces:
            kb = large if n <= _MX_CAST_MIN_N and m * large <= _MX_CAST_A_BYTES else _L1_PANEL_K
            panels += _ceildiv(k, kb)
            steps += _ceildiv(k, 2 * _MX_CAST_L0_K if max(m, n) <= _MX_CAST_L0_K else _MX_CAST_L0_K)
        l1, l0 = max(l1, panels), max(l0, steps)
    return l1, l0


def _mx_nd_panels(spec: MatrixKernelSpec, arch: DieMicroarchSpec, m_extent: int,
                  m: int, n: int, k: int, bits: int) -> _L1Panels:
    """Arch35 basic API: size A and B separately, then share a longer scale window."""
    blocks = _ceildiv(spec.k, k)
    k_bytes = _row_bytes(k, bits)
    a, b = m * k_bytes, n * k_bytes
    sa, sb = m * (k // _MX_SCALE_BLOCK), n * (k // _MX_SCALE_BLOCK)
    bias = n * _FP32_BYTES if spec.has_bias else 0
    space = arch.l1_bytes - bias

    def step(width: int) -> int:
        # GetDepthWithHighBW uses the valid extent, allocation uses the padded base.
        request = _align(_ceildiv(_MX_L1_BURST_BYTES, width), _MX_BURST_ALIGNMENT) // k_bytes
        return min(blocks, 1 << (request - 1).bit_length())

    def footprint(ka: int, kb: int) -> int:
        return _PING_PONG_SLOTS * (ka * a + kb * b + max(ka, kb) * (sa + sb))

    ka, kb = step(min(m_extent, m)), step(min(spec.n, n))
    if footprint(ka, kb) > space:
        # GetDepthA1B1 grows a common power-of-two depth strictly below capacity.
        ka = kb = 1
        while footprint(2 * ka, 2 * kb) < space:
            ka *= 2
            kb *= 2
    if spec.k % _MX_K_PANEL_BYTES:
        # ModifyDepthForUnalign coalesces the smaller ND inner-K stream.
        if ka <= kb:
            while _PING_PONG_SLOTS * (2 * ka * a + kb * (b + sa + sb)) <= space:
                ka *= 2
            if footprint(ka, kb) > space:
                ka = kb
        elif spec.transpose_b:
            while _PING_PONG_SLOTS * (ka * (a + sa + sb) + 2 * kb * b) <= space:
                kb *= 2
            if footprint(ka, kb) > space:
                kb = ka
    ka, kb = min(ka, blocks), min(kb, blocks)
    if kb <= ka < blocks:
        ka = ka // kb * kb
    elif ka < kb < blocks:
        kb = kb // ka * ka
    payload = ka * a + kb * b
    free = space - _PING_PONG_SLOTS * payload
    scale_steps = free // (_PING_PONG_SLOTS * max(ka, kb) * (sa + sb))
    if scale_steps < 1:
        raise ModelingError("grouped_mx_scale_panels_exceed_l1")
    fa = min(_MX_MAX_SCALE_FACTOR, _MX_L1_BURST_BYTES // sa, _ceildiv(blocks, ka))
    fb = min(_MX_MAX_SCALE_FACTOR, _MX_L1_BURST_BYTES // sb, _ceildiv(blocks, kb))
    # CalScaleFactors clips both factors together only when neither side
    # fits. The kernel uses a common scaleKAL1 = scaleKBL1 for paired loads.
    scale_blocks = max(ka, kb) * scale_steps if min(fa, fb) > scale_steps else max(ka * fa, kb * fb)
    scale_k = min(spec.k, k * scale_blocks)
    params = (m + n) * _scale_row(scale_k, 0, "", mx=True) + bias
    triple = payload + params + max(ka * a, kb * b) <= arch.l1_bytes // _PING_PONG_SLOTS
    slots = _MX_TRIPLE_BUFFER if triple else _PING_PONG_SLOTS
    size = slots * payload + _PING_PONG_SLOTS * params
    if size > arch.l1_bytes:
        raise ModelingError("grouped_mx_panels_exceed_l1")
    return _L1Panels(ka * k, kb * k, size, slots)


@dataclass(frozen=True, slots=True)
class _PanelRequest:
    """Resolved expert histogram, quantization path and available die resources."""

    spec: MatrixKernelSpec
    group: GroupedMatrixParams
    rows: tuple[int, ...]
    arch: DieMicroarchSpec
    compute: str
    epilogue: MxQuantEpilogueParams
    available_cores: int
    has_l2: bool
    half_ping_pong: bool
    catlass: bool
    warm_weights: bool
    antiquant: _Antiquant
    post: _PostInputs
    scale_bank_bytes: Slot[int]
    paired_gate: bool
    tensor_api: bool
    fp8_block_k: int
    a5_mix: bool
    quant_groups: int
    expanded: ExpandedInt4
    mx_resplit: bool
    peak_flops: float


@dataclass(frozen=True, slots=True)
class _PanelGeometry:
    """Physical Cube tile sizes and storage widths before expert assignment."""

    a: str
    a_bits: int
    a_cube_bits: int
    a_mx: bool
    antiquant_basic: bool
    b: str
    b_bits: int
    b_cube_bits: int
    b_mx: bool
    base_m: int
    base_n: int
    basic_mx: bool
    fractal_k: int
    group_k: int
    l0_slots: int
    l0a: int
    l0b: int
    l0c_slots: int
    l1_slots: int
    m_extent: int
    mx: bool
    mx_cast: bool
    n_extent: int
    native_antiquant: bool
    single_n: int
    slices: int
    static_half: bool
    tile_k: int
    tile_m: int
    tile_n: int
    unpack_weight: bool


def _choose_tiles(request: _PanelRequest) -> _PanelGeometry:
    spec, group, rows = request.spec, request.group, request.rows
    arch, compute, epilogue = request.arch, request.compute, request.epilogue
    available_cores, half_ping_pong = request.available_cores, request.half_ping_pong
    catlass, paired_gate, tensor_api = request.catlass, request.paired_gate, request.tensor_api
    quant_groups, expanded, mx_resplit = request.quant_groups, request.expanded, request.mx_resplit
    a = _dtype(spec.dtype_a)
    b = _weight_dtype(spec.dtype_b)
    a_bits, b_bits = _bits(a), _bits(b)
    fractal_k = _CUBE_FRACTAL_BITS // _bits(compute)
    unpack_weight = b == DTypeCode.INT4 and a in {DTypeCode.BF16, DTypeCode.FP16}
    native_antiquant = unpack_weight and arch.has_ub_to_l1
    a_mx = a in _MX_BITS or epilogue.act_mx_scaled
    b_mx = b in _MX_BITS or epilogue.weight_mx_scaled
    mx = arch.has_ub_to_l1 and a_mx and b_mx
    mx_cast = mx and a_bits == 8 and b_bits == 4
    if mx:
        # CalBasicBlock aligns the MMAD reduction and its scale pair together.
        fractal_k = max(fractal_k, 2 * _MX_SCALE_BLOCK)
    # GMMTiling::FindBestSingleNPertoken assigns one owner several baseN
    # tiles. The physical L0B panel and the INT32 workspace still use baseN.
    decode_strip = (not arch.has_ub_to_l1 and a == b == DTypeCode.INT8 and spec.layout_b in _NZ_LAYOUTS
                    and spec.variant == PhysicalFamily.GROUPED_GEMM.value and spec.output_dtype != DTypeCode.INT32
                    and sum(rows) <= _DECODE_MAX_GROUP_ROWS * len(rows) and spec.n >= 2 * _DECODE_SINGLE_N
                    and _ceildiv(spec.n, _CUBE_TILE_N) * len(rows) > available_cores
                    and not (spec.tile_n or group.base_n))
    double_l0 = mx or paired_gate or (arch.has_l0c_to_ub and request.fp8_block_k > 0)

    # The ND basic-block controller uses smaller N tiles for narrow problems.
    # NZ uses the separate resplit family, and explicit tiling takes precedence.
    antiquant_basic = native_antiquant and spec.layout_b == PhysicalLayout.ND.value
    default_m = _HALF_TILE_M if half_ping_pong or native_antiquant or double_l0 else _LEGACY_TILE_M
    if antiquant_basic and spec.has_bias:
        default_m = _ANTIQ_TILE_M_WITH_BIAS
    default_n = _CUBE_TILE_N // 2 if tensor_api else _CUBE_TILE_N
    if antiquant_basic and spec.n < default_n * available_cores:
        default_n //= _PING_PONG_SLOTS
    base_m = _align(spec.tile_m or group.base_m or default_m, _CUBE_FRACTAL_MN)
    base_n = _align(spec.tile_n or group.base_n or default_n, _CUBE_FRACTAL_MN)
    slices = 2 if paired_gate else 1
    n_extent = spec.n // slices
    tile_m = min(base_m, _align(max(rows), _CUBE_FRACTAL_MN))
    tile_n = min(base_n, _align(n_extent, _CUBE_FRACTAL_MN))
    static_half = (half_ping_pong and not catlass and len(rows) > 1
                   and not (spec.tile_m or spec.tile_n or spec.tile_k or group.base_m or group.base_n or epilogue.l1_k_tile))
    basic_mx = (mx and a_bits == b_bits and spec.layout_a == spec.layout_b == PhysicalLayout.ND.value
                and not (spec.transpose_a or request.a5_mix or paired_gate or spec.tile_m or spec.tile_n
                         or spec.tile_k or group.base_m or group.base_n or epilogue.l1_k_tile))
    m_extent = group.allocated_rows or spec.padded_m or spec.m
    if basic_mx:
        # The host sees the whole X tensor before the device reads groupList.
        tile_m = min(base_m, _align(m_extent, _CUBE_FRACTAL_MN))
        tile_n = min(base_n, _align(n_extent, _CUBE_FRACTAL_MN if spec.transpose_b else _CUBE_FRACTAL_BITS // b_bits))
    if mx_resplit or static_half:
        tile_m, tile_n = base_m, base_n
        # These use a full 256x256 L0C reservation. The no-quant kernel
        # can repartition it into two 256x128 halves for tall banks.
        double_l0 = False
    if expanded != Int4Expansion.NONE.value:
        # Arch35 fixes these reservations from the total M, before seeing
        # the histogram. The MMAD on each owner still masks its own tails.
        tile_m, tile_n = base_m, base_n
        double_l0 = tile_m * tile_n * _ACCUMULATOR_BYTES * _PING_PONG_SLOTS <= arch.l0c_bytes
    l0c_slots = _PING_PONG_SLOTS if double_l0 else 1
    if mx and not paired_gate and tile_m * tile_n * _ACCUMULATOR_BYTES * l0c_slots > arch.l0c_bytes:
        # InitCommonL1TilingFields retains the M/N tile and disables L0C DB.
        l0c_slots = 1
    # Preserve N ownership on paired gate/up. Bound M first if DB L0C
    # cannot hold two full squares. Tail rows remain independently padded.
    tile_m = min(tile_m, arch.l0c_bytes // (tile_n * _ACCUMULATOR_BYTES * 16 * l0c_slots) * 16)
    if tile_m < _CUBE_FRACTAL_MN:
        raise ValueError("grouped_matrix_tile_exceeds_l0c_capacity")
    single_n = _DECODE_SINGLE_N if decode_strip else tile_n
    a_cube_bits = a_bits
    b_cube_bits = _bits(compute) if unpack_weight or mx_cast or epilogue.dequant_before_compute else b_bits
    buffered = half_ping_pong or native_antiquant or mx_resplit or double_l0 or request.a5_mix or expanded != Int4Expansion.NONE.value
    l0_slots = _PING_PONG_SLOTS if buffered else 1
    l1_slots = _MX_TRIPLE_BUFFER if mx and spec.layout_b in _NZ_LAYOUTS else l0_slots
    k_limit = min(arch.l0a_bytes * 8 // (l0_slots * tile_m * a_cube_bits),
                  arch.l0b_bytes * 8 // (l0_slots * tile_n * b_cube_bits))
    requested_k = spec.tile_k or (_A5_HALF_L0_TILE_K if (catlass and half_ping_pong) or native_antiquant else
                                  request.fp8_block_k or epilogue.l1_k_tile or _L1_PANEL_K)
    if mx and not spec.tile_k:
        requested_k = _MX_K_PANEL_BYTES * 8 // max(a_bits, b_cube_bits)
    # A fixed-point scale change closes the current partial accumulation.
    # Every new reduction starts at its own Cube fractal boundary.
    group_k = spec.k // quant_groups
    tile_k = min(_align(requested_k, fractal_k),
                 k_limit // fractal_k * fractal_k, _align(group_k, fractal_k))
    if tile_k == 0:
        raise ValueError("grouped_matrix_tile_exceeds_l0_capacity")
    l0a = tile_m * _row_bytes(tile_k, a_cube_bits)
    l0b = tile_n * _row_bytes(tile_k, b_cube_bits)
    if mx_resplit or static_half:
        # Two 32 KiB slices, even for a short reduction.
        l0a = l0b = _CUBE_TILE_N * (_MX_CAST_L0_K if mx_resplit else 2 * _A5_HALF_L0_TILE_K)
        if min(arch.l0a_bytes, arch.l0b_bytes) < l0_slots * l0a:
            raise ModelingError("grouped_fixed_panels_exceed_l0")
    if expanded != Int4Expansion.NONE.value:
        tile_k = spec.tile_k
        if tile_k <= 0 or tile_k > k_limit:
            raise ModelingError("grouped_int4_panels_exceed_l0")
        l0a, l0b = tile_m * tile_k, tile_n * tile_k
    return _PanelGeometry(
        a=a, a_bits=a_bits, a_cube_bits=a_cube_bits, a_mx=a_mx, antiquant_basic=antiquant_basic, b=b,
        b_bits=b_bits, b_cube_bits=b_cube_bits, b_mx=b_mx, base_m=base_m, base_n=base_n,
        basic_mx=basic_mx, fractal_k=fractal_k, group_k=group_k, l0_slots=l0_slots, l0a=l0a, l0b=l0b,
        l0c_slots=l0c_slots, l1_slots=l1_slots, m_extent=m_extent, mx=mx, mx_cast=mx_cast,
        n_extent=n_extent, native_antiquant=native_antiquant, single_n=single_n, slices=slices,
        static_half=static_half, tile_k=tile_k, tile_m=tile_m, tile_n=tile_n, unpack_weight=unpack_weight,
    )


@dataclass(frozen=True, slots=True)
class _ExpertGrid:
    """Partition the active expert banks and include inline scale, offset and bias bytes."""

    a_scale: int
    activation: tuple[int, ...]
    active: tuple[int, ...]
    b_offset: int
    b_paired: bool
    b_scale: int
    issued_k: int
    issued_n: int
    m_tiles: tuple[int, ...]
    n_tiles: int
    offset_dtype: str
    offset_elem: int
    owners: _Owners
    panel_params: int
    panel_scales: int
    per_expert_m: tuple[int, ...]
    scale_bank: int
    scale_group: int
    weight: int
    weight_params: int
    weight_payload: int
    weight_scale_format: str


def _assign_expert_tiles(request: _PanelRequest, tiles: _PanelGeometry) -> _ExpertGrid:
    spec, group, rows = request.spec, request.group, request.rows
    arch, epilogue, available_cores = request.arch, request.epilogue, request.available_cores
    antiquant, post = request.antiquant, request.post
    a, a_mx, b = tiles.a, tiles.a_mx, tiles.b
    b_mx, n_extent, single_n = tiles.b_mx, tiles.n_extent, tiles.single_n
    tile_m = tiles.tile_m
    a_paired = epilogue.act_mx_padded or (
        not epilogue.compact_scale_pack and spec.activation_scale_pack not in {ScalePacking.COMPACT.value, ScalePacking.PACK1.value}
    )
    b_paired = epilogue.weight_mx_padded or (
        not epilogue.compact_scale_pack and spec.weight_scale_pack not in {ScalePacking.COMPACT.value, ScalePacking.PACK1.value}
    )
    a_scale = _scale_row(spec.k, epilogue.activation_scale_group_size, spec.activation_scale_format,
                         mx=a_mx, paired=a_paired)
    scale_group, weight_scale_format, offset_dtype = antiquant.group_size, antiquant.scale_dtype, antiquant.offset_dtype
    b_scale = _scale_row(spec.k, scale_group, weight_scale_format, mx=b_mx, paired=b_paired)
    if not a_scale and spec.activation_scale_format:
        a_scale = _row_bytes(1, _bits(spec.activation_scale_format))
    if not b_scale and weight_scale_format:
        b_scale = _row_bytes(1, _bits(weight_scale_format))
    offset_elem = _row_bytes(1, _bits(offset_dtype)) if offset_dtype else 0
    b_offset = offset_elem * _ceildiv(spec.k, scale_group or spec.k)
    active = tuple(r for r in rows if r)
    weight_payload = _operand_bytes(spec.n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS,
                                    transpose=spec.transpose_b)
    scale_bank = request.scale_bank_bytes.value_or(spec.n * b_scale)
    weight_params = scale_bank + spec.n * (b_offset + _FP32_BYTES * spec.has_bias)
    weight = weight_payload + weight_params
    # GM traffic includes the post-processing parameters. The owner
    # latency of the preceding GM→L1 stage must not include them again.
    panel_scales = 0 if post.scale else scale_bank
    panel_params = (0 if post.offset else b_offset) + _FP32_BYTES * (spec.has_bias and not post.bias)
    activation = tuple(_operand_bytes(r, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                      transpose=not spec.transpose_a) + r * a_scale for r in active)
    per_expert_m = tuple(_antiquant_tile_m(r, tile_m) if tiles.antiquant_basic and not (spec.tile_m or group.base_m)
                         else tile_m for r in active)
    m_tiles = tuple(_ceildiv(r, base) for r, base in zip(active, per_expert_m, strict=True))
    n_tiles = _ceildiv(n_extent, single_n)
    issued_n = tiles.slices * _align(n_extent, 16)
    issued_k = request.quant_groups * _align(tiles.group_k, tiles.fractal_k)
    if spec.split_k > 1:
        raise ValueError("grouped_matrix_split_k_requires_partial_output_contract")
    # Assign GMM tiles over the complete histogram. A single scheduler slot
    # owns both halves in CGMCT and consecutive baseN tiles in A3 decode.
    tile = Bf16Tile(tile_m, single_n, tiles.tile_k, 0)
    if request.mx_resplit:
        widths = _mx_cast_widths(spec, arch, len(rows), available_cores, request.peak_flops)
        n_tiles = len(widths)
        owners = _mx_cast_owners(rows, widths, available_cores, tiles.base_m)
    elif request.catlass:
        owners = catlass_owner_tiles(rows, n_extent, tile, available_cores)
    elif len(set(per_expert_m)) == 1 and per_expert_m[0] == tile_m:
        owners = owner_tiles(rows, n_extent, tile, available_cores)
        if tiles.mx and not request.paired_gate and rows[-1]:
            owners = _tail_owners(owners, rows, tile, n_extent)
    else:
        buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(available_cores)]
        cursor = 0
        for bank, (r, base) in enumerate(zip(active, per_expert_m, strict=True)):
            for m_start in range(0, r, base):
                for n_start in range(0, n_extent, single_n):
                    buckets[cursor % available_cores].append((bank, min(r - m_start, base), min(n_extent - n_start, single_n)))
                    cursor += 1
        owners = tuple(tuple(bucket) for bucket in buckets)
    return _ExpertGrid(
        a_scale=a_scale, activation=activation, active=active, b_offset=b_offset, b_paired=b_paired,
        b_scale=b_scale, issued_k=issued_k, issued_n=issued_n, m_tiles=m_tiles, n_tiles=n_tiles,
        offset_dtype=offset_dtype, offset_elem=offset_elem, owners=owners, panel_params=panel_params,
        panel_scales=panel_scales, per_expert_m=per_expert_m, scale_bank=scale_bank,
        scale_group=scale_group, weight=weight, weight_params=weight_params,
        weight_payload=weight_payload, weight_scale_format=weight_scale_format,
    )


@dataclass(frozen=True, slots=True)
class _ExpertService:
    """Owner-local work and repeated HBM visits after accounting for L2 residency."""

    a_hits: int
    a_scale_hits: int
    b_hits: int
    bypass: bool
    extra_a: int
    extra_a_scale: int
    extra_b: int
    extra_b_scale: int
    extra_n: int
    owner_banks: int
    owner_flops: tuple[int, ...]
    owner_load_bytes: int
    owner_output_tiles: int
    owner_runs: tuple[tuple[_ExpertRun, ...], ...]
    owner_weight_stripe: int


def _expert_service(request: _PanelRequest, tiles: _PanelGeometry, grid: _ExpertGrid) -> _ExpertService:
    spec, rows, arch = request.spec, request.rows, request.arch
    a, a_bits, b = tiles.a, tiles.a_bits, tiles.b
    b_bits, slices, tile_n = tiles.b_bits, tiles.slices, tiles.tile_n
    a_scale, activation, active = grid.a_scale, grid.activation, grid.active
    m_tiles, n_tiles, owners = grid.m_tiles, grid.n_tiles, grid.owners
    panel_params, panel_scales, weight = grid.panel_params, grid.panel_scales, grid.weight
    owner_flops = []
    owner_runs: list[tuple[_ExpertRun, ...]] = []
    owner_load_bytes = owner_weight_stripe = 0
    owner_banks = 0
    owner_output_tiles = 0
    extra_a = extra_b = extra_a_scale = extra_b_scale = 0
    extra_m = extra_n = 0
    for pieces in owners:
        runs: list[_ExpertRun] = []
        for _, run in groupby(pieces, key=_expert_index):
            run_bytes = run_flops = 0
            for _, m, n in run:
                run_flops += 2 * _align(m, 16) * _align(n, 16) * grid.issued_k * slices
                run_bytes += (_operand_bytes(m, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS, transpose=not spec.transpose_a)
                              + m * a_scale + slices * (
                                  _operand_bytes(n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS, transpose=spec.transpose_b)
                                  + _ceildiv(n * panel_scales, spec.n) + n * panel_params))
            runs.append(_ExpertRun(run_bytes, run_flops))
        owner_banks = max(owner_banks, len(runs))
        owner_flops.append(sum(run.issued for run in runs))
        if len(runs) > 1:
            owner_runs.append(tuple(runs))
        owner_output_tiles = max(owner_output_tiles, sum(slices * _ceildiv(n, tile_n) for _, _, n in pieces))
        owner_bytes = sum(run.load_bytes for run in runs)
        if owner_bytes > owner_load_bytes:
            owner_load_bytes = owner_bytes
            owner_weight_stripe = max(_operand_bytes(min(n, tile_n), spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS,
                                                     transpose=spec.transpose_b) for _, _, n in pieces)
    # Only split tail tiles re-read one operand. The other tiles reuse A
    # across the gate/up pair, or across all baseN panels in one singleN.
    if tiles.mx and not request.paired_gate:
        extra_m = sum(m for pieces in owners for _, m, _ in pieces) - sum(active) * n_tiles
        extra_n = sum(n for pieces in owners for _, _, n in pieces) - spec.n * sum(m_tiles)
        extra_a_scale, extra_b_scale = extra_m * a_scale, extra_n * grid.b_scale
        extra_a = extra_m * _row_bytes(spec.k, a_bits) + extra_a_scale
        extra_b = extra_n * _row_bytes(spec.k, b_bits) + extra_b_scale

    # SetDisableL2Cache uses all declared weights, even empty banks. Each
    # additional M strip really reloads B when the aligned tensor bypasses L2.
    capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
    reuse = max(m_tiles) > 1
    native_nd_mx = tiles.mx and not tiles.mx_cast and spec.layout_b == PhysicalLayout.ND.value
    bypass = spec.l2_weight_cache_disable or (not reuse and not native_nd_mx)
    if request.half_ping_pong and not request.catlass and spec.layout_b == PhysicalLayout.ND.value:
        # The host compares the full X/W/Y allocation with physical L2.
        # The effective residency budget below only controls actual hits.
        full_size = len(rows) * grid.weight_payload + tiles.m_extent * _row_bytes(spec.k + spec.n, a_bits)
        aligned = _row_bytes(spec.k if spec.transpose_b else spec.n, b_bits) % _A5_HALF_L2_ALIGN == 0
        bypass = spec.l2_weight_cache_disable or (full_size >= arch.l2_bytes and aligned)
    a_hits = b_hits = a_scale_hits = 0
    if request.has_l2:
        concurrent = min(len(active), _ceildiv(request.available_cores, n_tiles))
        resident_weight = concurrent * weight if reuse and not bypass else 0
        for r, base, a_bytes, count in zip(active, grid.per_expert_m, activation, m_tiles, strict=True):
            strip = min(base, r)
            strip_bytes = (_operand_bytes(strip, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                          transpose=not spec.transpose_a) + strip * a_scale)
            if concurrent * strip_bytes + resident_weight <= capacity:
                a_hits += a_bytes * (n_tiles - 1)
                a_scale_hits += r * a_scale * (n_tiles - 1)
                if not bypass:
                    b_hits += weight * (count - 1)
        if sum(activation) + resident_weight <= capacity:
            a_hits += extra_a
            a_scale_hits += extra_a_scale
            if not bypass:
                b_hits += extra_b
        if request.warm_weights and reuse and not bypass:
            output_bytes = sum(active) * _row_bytes(spec.n, _bits(spec.output_dtype))
            footprint = len(active) * weight + sum(activation) + output_bytes
            if footprint <= capacity:
                b_hits = weight * sum(m_tiles) + extra_b
    return _ExpertService(
        a_hits=a_hits, a_scale_hits=a_scale_hits, b_hits=b_hits, bypass=bypass, extra_a=extra_a,
        extra_a_scale=extra_a_scale, extra_b=extra_b, extra_b_scale=extra_b_scale, extra_n=extra_n,
        owner_banks=owner_banks, owner_flops=tuple(owner_flops), owner_load_bytes=owner_load_bytes,
        owner_output_tiles=owner_output_tiles, owner_runs=tuple(owner_runs),
        owner_weight_stripe=owner_weight_stripe,
    )


@dataclass(frozen=True, slots=True)
class _ResidentPanels:
    """L1 slots, per-panel scale traffic and the cost of prepared weight fragments."""

    a_scale_cube: int
    b_scale_cube: int
    dequant_bytes: int
    dequant_ops: int
    dequant_ub_bytes: int
    l1: int
    l1_slots: int
    panel_k: int
    register_work: tuple[PipeWorkTerm, ...]
    scale_to_l1: int
    weight_panel_k: int
    weight_reloads: int


def _resident_panels(
    request: _PanelRequest, tiles: _PanelGeometry, grid: _ExpertGrid, service: _ExpertService,
) -> _ResidentPanels:
    spec, arch, epilogue = request.spec, request.arch, request.epilogue
    antiquant, quant_groups, expanded = request.antiquant, request.quant_groups, request.expanded
    mx_resplit = request.mx_resplit
    a_bits, a_cube_bits, a_mx = tiles.a_bits, tiles.a_cube_bits, tiles.a_mx
    b_bits, b_cube_bits, b_mx = tiles.b_bits, tiles.b_cube_bits, tiles.b_mx
    fractal_k, l0a, l0b = tiles.fractal_k, tiles.l0a, tiles.l0b
    l1_slots, tile_k, tile_m = tiles.l1_slots, tiles.tile_k, tiles.tile_m
    tile_n = tiles.tile_n
    b_scale, issued_k, offset_dtype = grid.b_scale, grid.issued_k, grid.offset_dtype
    owners = grid.owners
    weight_reloads = sum(grid.m_tiles)
    a_scale_cube = _scale_row(issued_k, 0, "", mx=a_mx)
    b_scale_cube = _scale_row(issued_k, 0, "", mx=b_mx)
    dequant_ops = dequant_bytes = dequant_ub_bytes = 0
    register_work: tuple[PipeWorkTerm, ...] = ()
    if tiles.static_half:
        # CalL1Tiling fits the bias table in A's half, then rounds the
        # larger operand step down to a multiple of its peer.
        reserve = _CUBE_TILE_N * _FP32_BYTES * spec.has_bias
        ka = (arch.l1_bytes - _A5_HALF_PART_A_BYTES - reserve) // (l1_slots * l0a)
        kb = _A5_HALF_PART_A_BYTES // (l1_slots * l0b)
        if min(ka, kb) <= 0:
            raise ModelingError("grouped_half_panels_exceed_l1")
        if ka > kb:
            ka = ka // kb * kb
        else:
            kb = kb // ka * ka
        panel_k = min(ka, kb) * _A5_HALF_L0_TILE_K
        weight_panel_k = kb * _A5_HALF_L0_TILE_K
        l1 = l1_slots * (ka * l0a + kb * l0b) + reserve
    elif mx_resplit:
        panel_k = weight_panel_k = _L1_PANEL_K
        l1_slots = _PING_PONG_SLOTS
        l1 = l1_slots * (_MX_CAST_A_BYTES + _CUBE_TILE_N * panel_k + 2 * _MX_CAST_SCALE_BYTES
                         + _MX_CAST_BIAS_BYTES * spec.has_bias)
        if l1 > arch.l1_bytes:
            raise ModelingError("grouped_mx_cast_exceeds_l1")
    elif tiles.basic_mx:
        residency = _mx_nd_panels(spec, arch, tiles.m_extent, tile_m, tile_n, tile_k, a_bits)
        panel_k, weight_panel_k = min(residency.a_k, residency.b_k), residency.b_k
        l1, l1_slots = residency.size, residency.slots
    elif expanded != Int4Expansion.NONE.value:
        panel_k, l1 = _expanded_l1(arch, tiles.base_m, tiles.base_n, tile_k, a4w4=expanded == Int4Expansion.S4S4.value)
        weight_panel_k = panel_k = min(panel_k, issued_k // quant_groups)
    else:
        panel_k = tile_k
        if tiles.l0_slots > 1:
            l1_k_limit = arch.l1_bytes * 8 // (l1_slots * (tile_m * a_cube_bits + tile_n * b_cube_bits))
            panel_target_k = request.fp8_block_k if request.fp8_block_k else (epilogue.l1_k_tile or _L1_PANEL_K)
            if tiles.mx and not epilogue.l1_k_tile and spec.layout_b == PhysicalLayout.ND.value:
                # The basic API aims for 64 KiB per B transfer. Depth is a power
                # of two in L0 blocks before the L1 and reduction-length limits.
                depth = _ceildiv(_MX_L1_BURST_BYTES, l0b)
                panel_target_k = tile_k * (1 << (depth - 1).bit_length())
            panel_k = min(_align(panel_target_k, fractal_k),
                          l1_k_limit // fractal_k * fractal_k, issued_k // quant_groups)
        # The payload-only K limit is an upper bound. Reserve the expanded,
        # paired MX scale rows for each resident panel as well.
        while panel_k:
            scale_tile_bytes = (tile_m * _scale_row(panel_k, 0, "", mx=a_mx)
                                + tile_n * _scale_row(panel_k, 0, "", mx=b_mx))
            l1 = l1_slots * (tile_m * _row_bytes(panel_k, a_cube_bits)
                             + tile_n * _row_bytes(panel_k, b_cube_bits) + scale_tile_bytes)
            if l1 <= arch.l1_bytes:
                break
            panel_k -= fractal_k
        else:
            raise ValueError("grouped_matrix_panel_exceeds_l1_capacity")
        weight_panel_k = panel_k
    if tiles.unpack_weight:
        # Register loads unpack INT4 on newer dies. Older vector kernels
        # extract signed nibbles before converting the dtype. The offset add is optional.
        dequant_ops = (2 + bool(offset_dtype)) * spec.n * spec.k * weight_reloads
        if tiles.native_antiquant:
            register_work = _antiquant_register_work(spec, antiquant, weight_reloads, nz=spec.layout_b in _NZ_LAYOUTS)
        else:
            packed_values = (spec.n * _ceildiv(spec.k, 2) if spec.transpose_b else
                             spec.k * _ceildiv(spec.n, 2))
            dequant_ops += _INT4_UNPACK_OPS_PER_BYTE * packed_values * weight_reloads
        dequant_bytes = grid.issued_n * _row_bytes(issued_k, b_cube_bits) * weight_reloads
        ub_n, ub_k = tile_n, panel_k
        if tiles.native_antiquant:
            # Each AIV handles half of the L1 weight panel. The split axis
            # follows the major order used by the CANN weight copy.
            group_axis_k = (spec.layout_b in _NZ_LAYOUTS) == spec.transpose_b
            if group_axis_k:
                ub_k = min(ub_k, _align(_ceildiv(ub_k, _PING_PONG_SLOTS), fractal_k))
            else:
                ub_n = min(ub_n, _align(_ceildiv(ub_n, _PING_PONG_SLOTS), _CUBE_FRACTAL_MN))
        ub_scale = (_scale_row(ub_k, grid.scale_group, grid.weight_scale_format, mx=b_mx, paired=grid.b_paired)
                    if grid.scale_group or b_mx else b_scale)
        ub_offset = grid.offset_elem * _ceildiv(ub_k, grid.scale_group) if grid.scale_group else grid.b_offset
        ub_params = ub_scale + ub_offset
        dequant_ub_bytes = _PING_PONG_SLOTS * ub_n * (_row_bytes(ub_k, b_bits)
                                                     + _row_bytes(ub_k, b_cube_bits) + ub_params)
        if dequant_ub_bytes > arch.ub_bytes - arch.simt_ub_carveout_bytes:
            raise ValueError("grouped_matrix_weight_dequant_exceeds_ub")
    scale_to_l1 = 0
    if tiles.mx_cast:
        dequant_ops = dequant_bytes = (spec.n * weight_reloads + service.extra_n) * spec.k
        if mx_resplit:
            # The NZ vector path executes integer shifts on replicated bytes.
            # ScaleB uses a separate gather of sixteen rows x eight E8M0 pairs.
            n_padded = sum(_align(n, _CUBE_FRACTAL_MN) for pieces in owners for _, _, n in pieces)
            fragments = n_padded * _align(spec.k, _INT8_C0) // _ANTIQ_REGISTER_BYTES
            gathers = n_padded // _CUBE_FRACTAL_MN * _ceildiv(spec.k, _MX_CAST_GATHER_K)
            register_work = (
                PipeWorkTerm("pipe_v_issue", _MX_CAST_VECTOR_INSTRUCTIONS * fragments + gathers, "instructions"),
                PipeWorkTerm("reg_ub_accesses", fragments + gathers, "instructions"),
                PipeWorkTerm("reg_ub_stores", fragments + gathers, "instructions"),
            )
            scale_to_l1 = n_padded * _MX_CAST_SCALE_GROUPS * _ceildiv(spec.k, _MX_CAST_K_WINDOW)
            # This is a pure VF kernel. It has no simultaneous SIMT scratch.
            dequant_ub_bytes = _MX_CAST_UB_BYTES + _MX_CAST_BIAS_BYTES * spec.has_bias
        else:
            dequant_ub_bytes = _PING_PONG_SLOTS * _ceildiv(tile_n, 2) * (_row_bytes(tile_k, 4) + tile_k)
        if dequant_ub_bytes > arch.ub_bytes:
            raise ValueError("grouped_matrix_mx_cast_exceeds_ub")
    return _ResidentPanels(
        a_scale_cube=a_scale_cube, b_scale_cube=b_scale_cube, dequant_bytes=dequant_bytes,
        dequant_ops=dequant_ops, dequant_ub_bytes=dequant_ub_bytes, l1=l1, l1_slots=l1_slots,
        panel_k=panel_k, register_work=register_work, scale_to_l1=scale_to_l1,
        weight_panel_k=weight_panel_k, weight_reloads=weight_reloads,
    )


def _matrix_work(spec: MatrixKernelSpec, group: GroupedMatrixParams, rows: tuple[int, ...],
                 arch: DieMicroarchSpec, compute: str,
                 epilogue: MxQuantEpilogueParams, available_cores: int, *, has_l2: bool,
                 half_ping_pong: bool, catlass: bool, warm_weights: bool, antiquant: _Antiquant, post: _PostInputs,
                 scale_bank_bytes: Slot[int] = EMPTY_SLOT, paired_gate: bool = False,
                 tensor_api: bool = False, fp8_block_k: int = 0, a5_mix: bool = False,
                 quant_groups: int = 1, expanded: ExpandedInt4 = "none", mx_resplit: bool = False,
                 peak_flops: float) -> _MatrixWork:
    """Price panel traffic and issue on each Cube owner."""
    request = _PanelRequest(
        spec=spec, group=group, rows=rows, arch=arch, compute=compute, epilogue=epilogue,
        available_cores=available_cores, has_l2=has_l2, half_ping_pong=half_ping_pong, catlass=catlass,
        warm_weights=warm_weights, antiquant=antiquant, post=post, scale_bank_bytes=scale_bank_bytes,
        paired_gate=paired_gate, tensor_api=tensor_api, fp8_block_k=fp8_block_k, a5_mix=a5_mix,
        quant_groups=quant_groups, expanded=expanded, mx_resplit=mx_resplit, peak_flops=peak_flops,
    )
    tiles = _choose_tiles(request)
    grid = _assign_expert_tiles(request, tiles)
    service = _expert_service(request, tiles, grid)
    resident = _resident_panels(request, tiles, grid, service)
    group_k, slices, tile_k = tiles.group_k, tiles.slices, tiles.tile_k
    tile_n = tiles.tile_n
    issued_k, n_tiles, owners = grid.issued_k, grid.n_tiles, grid.owners
    panel_k, weight_reloads = resident.panel_k, resident.weight_reloads
    # L1→L0 lanes are private to one Cube. Keep per-owner totals so a
    # partially occupied final wave cannot borrow an idle neighbour's port.
    l0_requests: list[tuple[int, int, int]] = []
    for pieces in owners:
        if pieces:
            m_l0 = sum(_align(m, 16) * slices * _ceildiv(n, tile_n) for _, m, n in pieces)
            n_l0 = sum(_align(n, 16) * slices for _, _, n in pieces)
            l0_requests.append((m_l0 * _row_bytes(issued_k, tiles.a_cube_bits), n_l0 * _row_bytes(issued_k, tiles.b_cube_bits),
                                m_l0 * resident.a_scale_cube + n_l0 * resident.b_scale_cube))
    panels, tail = divmod(group_k, panel_k)
    panel_waves = service.owner_output_tiles * quant_groups * (panels + bool(tail))
    l0_steps = service.owner_output_tiles * quant_groups * (panels * _ceildiv(panel_k, tile_k) + _ceildiv(tail, tile_k))
    if mx_resplit:
        panel_waves, l0_steps = _mx_cast_panel_waves(owners, spec.k)
    return _MatrixWork(
        issued=sum(service.owner_flops),
        useful=2 * sum(grid.active) * spec.n * spec.k,
        owner_issued=max(service.owner_flops),
        activation_bytes=sum(grid.activation) * n_tiles + service.extra_a,
        weight_bytes=grid.weight * weight_reloads + service.extra_b,
        weight_param_bytes=grid.weight_params * weight_reloads + service.extra_b_scale,
        compulsory_weight_per_expert=grid.weight,
        activation_hits=service.a_hits,
        weight_hits=service.b_hits,
        mte1_bytes=sum(left + right + scales for left, right, scales in l0_requests),
        issued_k=issued_k,
        l1=resident.l1,
        l0a=tiles.l0_slots * tiles.l0a,
        l0b=tiles.l0_slots * tiles.l0b,
        l0c=tiles.l0c_slots * tiles.tile_m * tile_n * _ACCUMULATOR_BYTES,
        panel_waves=panel_waves,
        active_owners=sum(bool(p) for p in owners),
        owner_load_bytes=service.owner_load_bytes,
        owner_banks=service.owner_banks,
        owner_runs=service.owner_runs,
        owner_weight_stripe=service.owner_weight_stripe,
        owner_tiles=service.owner_output_tiles,
        owner_l0_steps=l0_steps,
        weight_panel_k=resident.weight_panel_k,
        prefetch_slots=resident.l1_slots,
        weight_tile_n=tile_n,
        base_m=tiles.base_m,
        base_n=tiles.base_n,
        owner_l0_bytes=tuple({transfer: None for transfer in l0_requests}),
        bypass_weight=service.bypass,
        dequant_ops=resident.dequant_ops,
        dequant_bytes=resident.dequant_bytes,
        dequant_ub_bytes=resident.dequant_ub_bytes,
        dequant_register_work=resident.register_work,
        activation_scale_bytes=sum(grid.active) * grid.a_scale * n_tiles + service.extra_a_scale,
        activation_scale_hits=service.a_scale_hits,
        weight_scale_bytes=grid.scale_bank * weight_reloads + service.extra_b_scale,
        weight_offset_bytes=spec.n * grid.b_offset * weight_reloads,
        bias_bytes=spec.n * _FP32_BYTES * spec.has_bias * weight_reloads,
        scale_to_l1_bytes=resident.scale_to_l1,
    )


def _interpolate_rate(points: list[tuple[float, float]], target: float) -> float:
    if target <= points[0][0]:
        return points[0][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if target < hi:
            fraction = (target - lo) / (hi - lo)
            return low_rate + fraction * (high_rate - low_rate)
    return points[-1][1]


def _strided_cold_rate(points: list[StridedColdSurfacePoint], row: int, stride: int) -> float:
    curves: dict[int, list[tuple[float, float]]] = {}
    for point in points:
        curves.setdefault(point.row_bytes, []).append((log2(point.stride_bytes), point.bps_p50))
    log_stride = log2(stride)
    row_rates: list[tuple[float, float]] = []
    rate = 0.0
    for width, curve in sorted(curves.items()):
        # Wider measured rows start at longer strides. Keep their clamped
        # rates at least as high as the narrower rows at the requested stride.
        rate = max(rate, _interpolate_rate(sorted(curve), log_stride))
        row_rates.append((width, rate))
    return _interpolate_rate(row_rates, row)


def _nd_first_stripe_ms(hw: ResolvedHardwareEnv, spec: MatrixKernelSpec, matrix: _MatrixWork,
                        port_bps: float) -> float:
    """Additional time to fill a strided ND→NZ stream before queued tiles overlap.

    P01's strided and linear probes report whole-chip capacities. Only their
    ratio transfers to one port. Separate the initial column stripe from the
    sustained GM service, which already sees every expert and every reload.
    """
    if (spec.layout_b != PhysicalLayout.ND.value or matrix.dequant_ops or matrix.weight_hits == matrix.weight_bytes
            or matrix.bypass_weight):
        return 0.0
    bits = _bits(_weight_dtype(spec.dtype_b))
    span, full = (matrix.weight_panel_k, spec.k) if spec.transpose_b else (matrix.weight_tile_n, spec.n)
    if span >= full:
        return 0.0
    points = [p for p in hw.primitive_binding.strided_cold_surface if p.l2_cached]
    linear = hw.cold_aic_hbm_bw(hw.microarch.value.aic_count)
    if not points or not linear.found:
        # A linear P01 binding supplies no relative strided constraint.
        return 0.0
    strided = _strided_cold_rate(points, _row_bytes(span, bits), _row_bytes(full, bits))
    if strided <= 0:
        raise ModelingError("grouped_invalid_nd_strided_rate")
    return matrix.owner_weight_stripe * max(0.0, linear.value / strided - 1) * 1_000 / port_bps


def _cold_antiquant_cap(
    hw: ResolvedHardwareEnv, spec: MatrixKernelSpec, matrix: _MatrixWork, antiquant: _Antiquant,
    aiv_rate: float,
) -> PipeCapTerm:
    def rate(row: int, stride: int, *, bypass: bool) -> float:
        if row >= stride:
            return aiv_rate
        surface = hw.primitive_binding.strided_cold_surface
        points = [p for p in surface if p.l2_cached != bypass]
        if not points and bypass:
            points = [p for p in surface if p.l2_cached]
        return min(aiv_rate, _strided_cold_rate(points, row, stride)) if points else aiv_rate

    weight_misses = matrix.weight_bytes - matrix.weight_hits
    param_misses = weight_misses * matrix.weight_param_bytes / matrix.weight_bytes
    packed_misses = weight_misses - param_misses
    packed_seconds = packed_misses / aiv_rate
    tile_n = matrix.weight_tile_n
    if spec.layout_b == PhysicalLayout.ND.value:
        if not (spec.tile_n or (spec.grouped.present and spec.grouped.value.base_n)):
            # Keep the cold copy calibrated at the narrow default N span
            # across the basic-block controller's N tile-width switch.
            tile_n = min(tile_n, _CUBE_TILE_N // _PING_PONG_SLOTS)
        # Weight DMA copies K spans for NK and N spans for KN.
        major, full = (matrix.weight_panel_k, spec.k) if spec.transpose_b else (tile_n, spec.n)
        bits = _bits("int4")
        stride = _row_bytes(full, bits)
        bypass = spec.l2_weight_cache_disable
        packed_rate = rate(_row_bytes(major, bits), stride, bypass=bypass)
        tail = full % major if spec.transpose_b and major < full else 0
        tail_bytes = _row_bytes(tail, bits)
        tail_misses = packed_misses * tail_bytes / stride
        packed_seconds = (packed_misses - tail_misses) / packed_rate
        if tail_bytes:
            # The final K panel copies narrower rows in the transposed layout.
            packed_seconds += tail_misses / rate(tail_bytes, stride, bypass=bypass)
    param_rate = aiv_rate
    if antiquant.group_size and antiquant.scale_dtype and not (spec.mx_quant.present and spec.mx_quant.value.weight_mx_scaled):
        # Per-group scales and optional offsets use [G, N] row copies, even
        # with transposed B. Only the weight tensor gets the B cache hint.
        bits = _bits(antiquant.scale_dtype)
        group_axis_k = (spec.layout_b in _NZ_LAYOUTS) == spec.transpose_b
        width = tile_n if group_axis_k else _ceildiv(tile_n, _PING_PONG_SLOTS)
        param_rate = rate(_row_bytes(width, bits), _row_bytes(spec.n, bits), bypass=False)
    seconds = packed_seconds + param_misses / param_rate
    cold = matrix.activation_bytes - matrix.activation_hits + weight_misses
    return PipeCapTerm("hbm_r", cold / seconds / 1_000)


def _expert_interval_ms(matrix: _MatrixWork, owner_bps: float, owner_flops_s: float, fill_ms: float) -> float:
    """Keep a memory-bound expert from hiding the next expert's compute.

    Within a run the GM and MMAD queues overlap. A switch changes B and
    resets the accumulation. When the bottleneck changes between runs the
    two independent pipe maxima omit a serial portion of the owner loop.
    """
    longest = 0.0
    for runs in matrix.owner_runs:
        load_bound = cube_bound = False
        interval = 0.0
        for i, run in enumerate(runs):
            load = run.load_bytes * 1_000 / owner_bps
            cube = run.issued * 1_000 / owner_flops_s
            load_bound |= load > cube
            cube_bound |= cube > load
            # A one-off source fill does not change the steady bottleneck.
            interval += max(load + (fill_ms if i == 0 else 0.0), cube)
        if load_bound and cube_bound:
            longest = max(longest, interval)
    return longest
