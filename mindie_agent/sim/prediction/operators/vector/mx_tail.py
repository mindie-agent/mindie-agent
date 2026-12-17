# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tail-axis MX quantization.

[Role] Compute tiled reductions, scale pairs, packing and output stores for Arch35.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, sqrt

from mindie_agent.sim.ir import PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
)
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_enums import AccessDirection, ScaleRounding
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, align_up
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

from .tiles import (
    _STREAM_SLOTS,
    _bytes_per_element,
    _compute_precision,
    _directional_hbm_us,
    _dma_stage,
    _operand_dma,
    _port_bytes,
    _UbTiles,
    _vector_invocation_floor_ms,
    _vector_wave,
)

_REGBASE_INPUT_DTYPES = frozenset({"bf16", "fp16", "fp32"})


# triton-ascend HardwareConfig.cpp:1122-1130.
_MTE2_ISSUE_CYCLES = 50
_MTE3_ISSUE_CYCLES = 40
_VECTOR_DEPENDENCY_CYCLES = 35  # HardwareConfig::getVectorStartupLatency.


_FP32_BYTES = 4


_VECTOR_REGISTER_BYTES = 256
_MX_GROUP_WIDTH = 32


_FP4 = frozenset({"fp4_e2m1", "fp4_e1m2", "mxfp4"})
_NVFP4_GROUP_WIDTH = 16
_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000
_BYTES_PER_GB = 1_000_000_000
_FLOPS_PER_TFLOP = 1e12


_QUEUE_CONTROL_TRANSITIONS = 4  # Init, acquire, handoff and drain.


_MX_SLICE = 256
_MX_COARSE_SLICE = 2 * _MX_SLICE
_MX_RESERVED_UB = 2 * 1024
_MX_COARSE_UTILIZATION = (3, 4)
_MX_COL_BLOCK_ALIGN = 2
_NVFP4_COL_BLOCK_ALIGN = 4
_MX_SCALE_PAIR_ALIGN = 2
_MX_SCALE_BYTES = 1
_MX_INV_SCALE_BYTES = 2
_NVFP4_INV_SCALE_BYTES = 4
_MX_FP4_OUT_DB_BYTES = 1
_MX_FP8_OUT_DB_BYTES = 2


_MX_OCP_SCALE_OPS = 10  # Three comparisons, three selects, two subtractions, shift and pack.
_MX_FP4_OCP_FP16_EXTRA_SCALE_OPS = 2  # Zero-scale guard compare and select on FP16 OCP.
_MX_CEIL_SCALE_OPS = 23  # Clamp, reciprocal, exponent/mantissa predicates and exponent rounding.
_MX_FP4_CEIL_OPTI_SCALE_OPS = 13  # BF16 mantissa carry add/mask exponent selection and reciprocal.
_MX_FP4_CEIL_FULL_SCALE_OPS = 20  # FP32 scale-alg=2 multiply, exponent/mantissa ceil and pack.
_NVFP4_SCALE_ALU_OPS = 5  # Nonzero/NaN compare, low-bound max, 1/6 multiply and NaN select.
_NVFP4_SCALE_CASTS = 3  # B16->FP32 amax, FP32->FP8 E4M3FN scale, FP8->FP32 dequant for reciprocal.
_NVFP4_ELEM_CASTS = 3  # Input->FP32, FP32->BF16 sticky-rounded narrow, BF16->FP4x2 packed cast.
_MX_FP4_FP16_BASE_CASTS = 3  # FP16->FP32 promote, FP32->BF16 narrow, BF16->FP4x2 packed cast.
_NVFP4_SCALE_COMPACT_ALU_OPS = 8  # Odd/unaligned row-col address math, mask compare and zero-pad select.
_MX_EXP_FP16_OCP_OPS = 4  # Invalid mask, compare, BF16 exponent mask and select.
_NVFP4_EXP_OPS = 2  # Abs-bit mask and finite/Inf NaN filter compare.
_NVFP4_STICKY_ROUND_OPS = 4  # Low-bit mask, nonzero compare, sticky OR and select before BF16 cast.
_MX_FP4_FP32_ROUND_OPS = 6  # FP32 boundary scaling/truncation adjustment before BF16->FP4 cast.
_MX_FP4_BF16_PACK_INTERLEAVE_OPS = 1  # Even/odd BF16 interleave before paired FP4x2 cast.
_MX_FP4_WIDE_PACK_INTERLEAVE_OPS = 3  # FP32->BF16 register pack plus two interleave passes.
_NVFP4_PACK_MERGE_OPS = 2.5  # Odd/even BF16 merge OR (0.5) plus NaN compare and 6.0 clamp select (2).
_MX_COMPUTE_BARRIERS = 2  # MaxExp -> Scale -> Data PIPE_V fences per UB tile.
_MX_COPYOUT_FLAGS = 2  # Out payload and scale V->MTE3 handoffs per UB tile.
_MX_QUEUE_PLANES = 3  # Input, payload and paired scale queues.
_MX_SCALE_PORT_NAMES = frozenset({"activation_scales", "scale", "scales", "mx_scale", "mxscale"})
_MX_FP4_ELEMS_PER_BYTE = 2


@dataclass(frozen=True, slots=True)
class _MxGrid:
    active: int
    owner_rows: int
    owner_columns: int
    row_tiles: int = 1
    col_tiles: int = 1
    slice_size: int = _MX_SLICE


def _mx_grid(
    rows: int, width: int, cores: int, *, group_size: int = _MX_GROUP_WIDTH, nvfp4: bool = False,
) -> _MxGrid:
    """Arch35 DynamicMxQuant tail axis (ops-nn, dynamic_mx_quant_tail_axis_tiling_arch35.cpp)."""
    if min(rows, width, cores, group_size) <= 0:
        raise ModelingError("dynamic_mx_quant_requires_positive_geometry")
    # The host bisects 512-element stripes when a coarse grid would fill at
    # most three quarters of the device. Both grid axes are independently tiled.
    coarse = _MX_COARSE_SLICE
    threshold, denominator = _MX_COARSE_UTILIZATION
    stripe = _MX_SLICE if denominator * rows * ceil(width / coarse) <= threshold * cores else coarse
    columns = ceil(width / stripe)
    budget = max(1, min(cores, rows * columns))
    factors = range(1, ceil(sqrt(budget)) + 1)
    candidates = set(factors) | {budget // divisor for divisor in factors}
    sizes: list[tuple[int, int, int, int]] = []
    for row_cuts in candidates:
        column_cuts = max(1, budget // row_cuts)
        if row_cuts > rows or column_cuts > columns:
            continue
        height, span = ceil(rows / row_cuts), ceil(columns / column_cuts)
        if nvfp4:
            # NVFP4 compares actual block16 work per core, aligning unaligned rows to 4 blocks.
            col_tiles = ceil(columns / span)
            max_col_len = width if col_tiles == 1 else span * stripe
            max_col_blocks = ceil(max_col_len / group_size)
            if max_col_len % group_size != 0:
                max_col_blocks = align_up(max_col_blocks, _NVFP4_COL_BLOCK_ALIGN)
            delta = height * max_col_blocks
        else:
            # Minimize the work difference between head and tail cores, then
            # prefer a cut along rows. A partially filled grid has an idle tail.
            tail_rows = height if rows % row_cuts == 0 else rows % height
            tail_cols = span if columns % column_cuts == 0 else columns % span
            tail = tail_rows * tail_cols if row_cuts * column_cuts == budget else 0
            delta = height * span - tail
        sizes.append((delta, column_cuts, height, span))
    if not sizes:
        raise ModelingError("dynamic_mx_quant_no_grid_factorization")
    _, _, height, span = min(sizes)
    row_tiles = ceil(rows / height)
    col_tiles = ceil(columns / span)
    return _MxGrid(row_tiles * col_tiles, height, min(span * stripe, width), row_tiles, col_tiles, stripe)


def _mx_ub_tiles(
    grid: _MxGrid, item: int, *, is_fp4: bool, group_size: int, nvfp4: bool, ub: int,
) -> _UbTiles:
    # Double-buffered input, output, scale, maxima and inverse scale buffers in UB.
    # FP4 stores 0.5 B/elem (1 B double-buffered); NVFP4 uses 16-elem groups and FP32 reciprocals.
    out_db_bytes = _MX_FP4_OUT_DB_BYTES if is_fp4 else _MX_FP8_OUT_DB_BYTES
    inv_scale_bytes = _NVFP4_INV_SCALE_BYTES if nvfp4 else _MX_INV_SCALE_BYTES
    blocks_per_slice = _MX_SLICE // group_size
    slice_ub = (
        _MX_SLICE * (_STREAM_SLOTS * item + out_db_bytes)
        + blocks_per_slice * _STREAM_SLOTS * (item + _MX_SCALE_BYTES + inv_scale_bytes)
    )
    blocks = ((ub - _MX_RESERVED_UB) // slice_ub) * blocks_per_slice
    if blocks <= 0:
        raise ModelingError("dynamic_mx_quant_ub_exhausted")
    data_per_block = group_size * (_STREAM_SLOTS * item + out_db_bytes)
    meta_per_block = _STREAM_SLOTS * (item + inv_scale_bytes)
    allocated = (
        blocks * (data_per_block + meta_per_block)
        + _STREAM_SLOTS * align_up(blocks, _VECTOR_REGISTER_BYTES // _MX_INV_SCALE_BYTES) * _MX_SCALE_BYTES
    )
    groups = ceil(grid.owner_columns / group_size)
    col_loops = ceil(groups / blocks)
    col_align = _NVFP4_COL_BLOCK_ALIGN if nvfp4 else _MX_COL_BLOCK_ALIGN
    groups_per_tile = align_up(ceil(groups / col_loops), col_align)
    rows_per_ub = blocks // groups_per_tile
    if rows_per_ub <= 0:
        raise ModelingError("dynamic_mx_quant_ub_exhausted")
    row_tiles = ceil(grid.owner_rows / rows_per_ub)
    return _UbTiles(row_tiles * col_loops, allocated, _MX_QUEUE_PLANES)


@dataclass(frozen=True, slots=True)
class _MxTailCounts:
    exp_ops: float
    reduce_ops: int
    scale_alu_ops: float
    scale_sfu_ops: float
    cast_ops: float
    cast_elem_bytes: int
    cast_dtype: ComputePrecision
    pack_ops: float
    nvfp4_compact: bool


def _mx_tail_counts(
    rows: int, width: int, in_fmt: str, in_item: int,
    *, is_fp4: bool, is_nvfp4: bool, use_ceil: bool, group_size: int,
    groups_per_row: int, scale_bytes_default: int, payload_bytes_default: int,
) -> _MxTailCounts:
    """Derive itemized Arch35 DynamicMxQuant tail-axis ALU/SFU/reduce/cast/pack counts."""
    n = rows * width
    groups = rows * groups_per_row
    if is_nvfp4:
        exp_ops: float = _NVFP4_EXP_OPS * n
    elif in_fmt == DTypeCode.FP16 and not use_ceil:
        exp_ops = _MX_EXP_FP16_OCP_OPS * n
    else:
        exp_ops = n + (groups if in_fmt == DTypeCode.FP32 and not use_ceil else 0)
    reduce_ops = max(0, n - groups)
    nvfp4_compact = is_nvfp4 and (
        width % group_size != 0 or (width != group_size and groups_per_row % _MX_SCALE_PAIR_ALIGN != 0)
    )
    if is_nvfp4:
        scale_alu_ops: float = _NVFP4_SCALE_ALU_OPS * groups + (1 + _NVFP4_STICKY_ROUND_OPS) * n
        if nvfp4_compact:
            scale_alu_ops += _NVFP4_SCALE_COMPACT_ALU_OPS * scale_bytes_default
        scale_sfu_ops: float = groups + (scale_bytes_default if nvfp4_compact else 0)
        return _MxTailCounts(
            exp_ops, reduce_ops, scale_alu_ops, scale_sfu_ops,
            _NVFP4_ELEM_CASTS * n + _NVFP4_SCALE_CASTS * groups, _FP32_BYTES, "fp32",
            _NVFP4_PACK_MERGE_OPS * n + payload_bytes_default, nvfp4_compact,
        )
    if is_fp4:
        if use_ceil:
            per_group = _MX_FP4_CEIL_OPTI_SCALE_OPS if in_fmt == DTypeCode.BF16 else _MX_FP4_CEIL_FULL_SCALE_OPS
        else:
            per_group = _MX_OCP_SCALE_OPS + (_MX_FP4_OCP_FP16_EXTRA_SCALE_OPS if in_fmt == DTypeCode.FP16 else 0)
        wide_round = _MX_FP4_FP32_ROUND_OPS * n if in_fmt in {DTypeCode.FP16, DTypeCode.FP32} else 0
        scale_alu_ops = per_group * groups + n + wide_round
        if in_fmt == DTypeCode.BF16:
            return _MxTailCounts(
                exp_ops, reduce_ops, scale_alu_ops, 0.0, float(n), in_item, "bf16",
                _MX_FP4_BF16_PACK_INTERLEAVE_OPS * n + payload_bytes_default, False,
            )
        cast_ops = (
            float(n * (_MX_FP4_FP16_BASE_CASTS + (not use_ceil)) + (groups if use_ceil else 0))
            if in_fmt == DTypeCode.FP16
            else float(2 * n)
        )
        return _MxTailCounts(
            exp_ops, reduce_ops, scale_alu_ops, 0.0, cast_ops, _FP32_BYTES, "fp32",
            _MX_FP4_WIDE_PACK_INTERLEAVE_OPS * n + payload_bytes_default, False,
        )
    per_group = _MX_CEIL_SCALE_OPS if use_ceil else _MX_OCP_SCALE_OPS
    fp16 = in_fmt == DTypeCode.FP16
    cast_ops = float(
        n * (1 + (in_item < _FP32_BYTES) + fp16 + (fp16 and not use_ceil))
        + groups * (use_ceil and in_item < _FP32_BYTES)
    )
    return _MxTailCounts(
        exp_ops, reduce_ops, per_group * groups + n, 0.0, cast_ops, _FP32_BYTES, "fp32", 0.0, False,
    )


def _mx_tail_write_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, die: int, owners: tuple[int, ...],
    payload_bytes_default: int, scale_bytes_default: int,
    write_caps: tuple[PipeCapTerm, ...], write_setup_ms: float,
) -> list[LeafStageSpec]:
    active = len(owners)
    placement = (PipePlacement("mte3", owners),)
    write_stages: list[LeafStageSpec] = []
    if op.output_ports:
        # Scale metadata is also attached to the payload. An explicitly
        # declared UB-only scale still owns that plane, and must suppress
        # the implicit write even though it has no DMA of its own.
        declared_scales = tuple(
            port for port in op.output_ports
            if port.port_name in _MX_SCALE_PORT_NAMES or port.dtype == DTypeCode.FP8_E8M0
        )
        scale_ports = tuple(p for p in declared_scales if not p.onchip_ub_resident)
        payload_ports = tuple(p for p in op.output_ports if p not in declared_scales and not p.onchip_ub_resident)
        if payload_ports and (payload_size := sum(port.physical_bytes for port in payload_ports)) > 0:
            out_stage = _operand_dma("out_write", "write", payload_size, payload_ports, hw, die, active,
                                     stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(out_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        if scale_ports and (scale_size := sum(port.physical_bytes for port in scale_ports)) > 0:
            scale_stage = _operand_dma("scale_write", "write", scale_size, scale_ports, hw, die, active,
                                       stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        elif payload_ports and not declared_scales:
            embedded_scales = sum(port.scale_bytes for port in payload_ports)
            scale_size = embedded_scales if embedded_scales > 0 else scale_bytes_default
            scale_stage = _dma_stage("scale_write", "write", scale_size, hw, die, active,
                                     Slot.of(PortName("activation_scales")), stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        return write_stages
    out_stage = _dma_stage("out_write", "write", payload_bytes_default, hw, die, active,
                           Slot.of(PortName("payload")), stage_role=StageRole.DMA_WRITE)
    scale_stage = _dma_stage("scale_write", "write", scale_bytes_default, hw, die, active,
                             Slot.of(PortName("activation_scales")), stage_role=StageRole.DMA_WRITE)
    return [
        replace(out_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms),
        replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms),
    ]


@dataclass(frozen=True, slots=True)
class _TailTile:
    """Resident owners, tensor extents and instruction counts for one MX quantization launch."""

    groups_per_row: int
    in_fmt: str
    is_nvfp4: bool
    read_bytes_default: int
    payload_bytes_default: int
    scale_bytes_default: int
    lane_utilization: float
    owners: tuple[int, ...]
    tiles: _UbTiles
    counts: _MxTailCounts
    precision: ComputePrecision


def _tail_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, tile: _TailTile, peaks: dict[str, float],
) -> tuple[list[LeafStageSpec], list[LeafStageSpec], list[LeafStageSpec]]:
    arch, die = hw.microarch.value, op.occurrence_key[2]
    owners, tiles, counts = tile.owners, tile.tiles, tile.counts
    precision, active = tile.precision, len(owners)
    base_peak = peaks[precision] if precision in peaks else peaks["vector"]
    def mx_compute_stage(
        stage_id: str, count: float, primitive: PrimitiveId, metric: str,
        *, stage_dtype: ComputePrecision = precision, cast_bytes: int = 0,
    ) -> LeafStageSpec:
        stage_peak = base_peak
        if stage_dtype in peaks:
            stage_peak = peaks[stage_dtype]
        service_per_s = stage_peak * _FLOPS_PER_TFLOP / arch.aiv_count
        band = hw.primitive_band(primitive, metric)
        if band.found and band.value > 0:
            rate = band.value / cast_bytes if cast_bytes else band.value
            service_per_s = min(service_per_s, rate)
        service_per_ms = service_per_s * (peaks["vector"] / stage_peak) / 1_000
        chip_service = arch.resolve_chip_rate(service_per_ms, "per_aiv", active_units=Slot.of(active))
        chip_service *= tile.lane_utilization
        return LeafStageSpec(
            stage_id,
            ResourceWorkTerms(aiv_ops_by_dtype=((stage_dtype, count),)),
            caps=(PipeCapTerm("aiv", chip_service, rate_scope="chip_total"),),
            placement=(PipePlacement("aiv", owners),),
        )

    p01_read = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")
    p01_write = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s")
    p04_store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    p04_setup_ns = hw.primitive_band("P04_mte3_store", "setup_ns").value_or(0.0)
    flag_default_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    flag_mte2_v_ns = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag_default_ns)
    flag_v_mte3_ns = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag_default_ns)
    barrier_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier_band.value if barrier_band.found else (_NS_PER_S / arch.clock_hz if arch.clock_hz else 0.0)

    read_bytes = _port_bytes(op.input_ports) if op.input_ports else tile.read_bytes_default
    read_stages: list[LeafStageSpec] = []
    if read_bytes > 0:
        if op.input_ports:
            read_stage = _operand_dma("read", "read", read_bytes, op.input_ports, hw, die, active,
                                      stage_role=StageRole.DMA_READ)
        else:
            read_stage = _dma_stage("read", "read", read_bytes, hw, die, active,
                                    Slot.of(PortName("x")), stage_role=StageRole.DMA_READ)
        mte2_cap = PipeCapTerm("mte2_aiv", arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(active)) / 1_000)
        hbm_r_caps: tuple[PipeCapTerm, ...] = (
            (PipeCapTerm("hbm_r", min(arch.hbm_read_gbps * _BYTES_PER_GB, p01_read.value) / 1_000),)
            if p01_read.found and p01_read.value > 0
            else ()
        )
        read_stages.append(replace(
            read_stage, caps=(mte2_cap, *hbm_r_caps), placement=(PipePlacement("mte2_aiv", owners),),
        ))

    compute_stages: list[LeafStageSpec] = []
    if counts.exp_ops > 0:
        compute_stages.append(mx_compute_stage("mx_exp", counts.exp_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))
    if counts.reduce_ops > 0:
        compute_stages.append(mx_compute_stage(
            "mx_absmax_reduce", float(counts.reduce_ops), "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv",
        ))
    if counts.scale_alu_ops > 0:
        compute_stages.append(mx_compute_stage("mx_scale", counts.scale_alu_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))
    if counts.scale_sfu_ops > 0:
        compute_stages.append(mx_compute_stage("mx_scale_sfu", counts.scale_sfu_ops, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv"))
    if counts.cast_ops > 0:
        compute_stages.append(mx_compute_stage(
            "mx_cast", counts.cast_ops, "P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv",
            stage_dtype=counts.cast_dtype, cast_bytes=counts.cast_elem_bytes,
        ))
    if counts.pack_ops > 0:
        compute_stages.append(mx_compute_stage("mx_fp4_pack", counts.pack_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))

    odd_zero_pad = (tile.in_fmt == DTypeCode.FP32) or ((not tile.is_nvfp4) and (tile.groups_per_row % _MX_SCALE_PAIR_ALIGN != 0))
    tile_barriers = _MX_COMPUTE_BARRIERS + int(counts.nvfp4_compact)
    per_tile_sync_ns = (
        flag_mte2_v_ns
        + _MX_COPYOUT_FLAGS * flag_v_mte3_ns
        + (flag_default_ns if odd_zero_pad else 0.0)
        + tile_barriers * barrier_ns
    )
    if per_tile_sync_ns > 0.0:
        compute_stages.append(LeafStageSpec(
            "mx_sync",
            latency_ms=tiles.count * per_tile_sync_ns / _NS_PER_MS,
            placement=(PipePlacement("aiv", owners),),
            keep_empty=True,
        ))

    mte3_nominal = arch.chip_pipe_rate("mte3", active_units=Slot.of(active))
    mte3_rate = (
        min(mte3_nominal, p04_store.value * active)
        if p04_store.found and p04_store.value > 0
        else mte3_nominal
    ) / 1_000
    hbm_w_caps: tuple[PipeCapTerm, ...] = (
        (PipeCapTerm("hbm_w", min(arch.hbm_write_gbps * _BYTES_PER_GB, p01_write.value) / 1_000),)
        if p01_write.found and p01_write.value > 0
        else ()
    )
    write_caps: tuple[PipeCapTerm, ...] = (PipeCapTerm("mte3", mte3_rate), *hbm_w_caps)
    write_stages = _mx_tail_write_stages(
        op, hw, die, owners, tile.payload_bytes_default, tile.scale_bytes_default,
        write_caps, tiles.count * p04_setup_ns / _NS_PER_MS,
    )
    return read_stages, compute_stages, write_stages


def _mx_tail_program(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    """Explicitly staged Arch35 DynamicMxQuant tail-axis lowering for MXFP8, MXFP4 and NVFP4."""
    abi = op.abi_binding
    arch = hw.microarch.value
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    installed = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    in_fmt = canonical_format(spec.input_dtype)
    out_fmt = canonical_format(spec.output_dtype)
    is_fp4 = out_fmt in _FP4
    is_nvfp4 = is_fp4 and spec.quant_group_size == _NVFP4_GROUP_WIDTH
    if in_fmt not in _REGBASE_INPUT_DTYPES:
        raise ModelingError(f"dynamic_mx_quant_input_dtype_unsupported:{in_fmt}")
    if is_nvfp4 and in_fmt == DTypeCode.FP32:
        raise ModelingError("nvfp4_requires_half_or_bf16_input")
    group_size = _NVFP4_GROUP_WIDTH if is_nvfp4 else _MX_GROUP_WIDTH
    attrs = op.logical_attrs.abi
    use_ceil = (not is_nvfp4) and attrs.present and attrs.value.mx_scale_alg.text_or("") == ScaleRounding.CEIL.value

    rows, width = spec.rows, spec.width
    n = rows * width
    in_item = ceil(_bytes_per_element(in_fmt))
    groups_per_row = ceil(width / group_size)
    scale_bytes_default = rows * align_up(groups_per_row, _MX_SCALE_PAIR_ALIGN)
    payload_bytes_default = rows * ceil(width / _MX_FP4_ELEMS_PER_BYTE) if is_fp4 else rows * width
    read_bytes_default = n * in_item

    grid = _mx_grid(rows, width, len(installed), group_size=group_size, nvfp4=is_nvfp4)
    owners = installed[:grid.active]
    tiles = _mx_ub_tiles(grid, in_item, is_fp4=is_fp4, group_size=group_size, nvfp4=is_nvfp4, ub=arch.ub_bytes)
    lane_utilization = n / (grid.active * grid.owner_rows * grid.owner_columns)
    counts = _mx_tail_counts(
        rows, width, in_fmt, in_item,
        is_fp4=is_fp4, is_nvfp4=is_nvfp4, use_ceil=use_ceil, group_size=group_size,
        groups_per_row=groups_per_row, scale_bytes_default=scale_bytes_default,
        payload_bytes_default=payload_bytes_default,
    )

    peaks = dict(hw.vector_peaks_tflops)
    precision: ComputePrecision = _compute_precision(spec.compute_dtype)
    tile = _TailTile(
        groups_per_row=groups_per_row, in_fmt=in_fmt, is_nvfp4=is_nvfp4,
        read_bytes_default=read_bytes_default, payload_bytes_default=payload_bytes_default,
        scale_bytes_default=scale_bytes_default, lane_utilization=lane_utilization, owners=owners,
        tiles=tiles, counts=counts, precision=precision,
    )
    read_stages, compute_stages, write_stages = _tail_stages(op, hw, tile, peaks)

    body_stages = (*read_stages, *compute_stages, *write_stages)
    accesses = tuple(access for stage in body_stages for access in stage.hbm_accesses)
    hit = sum(access.hit_bytes for access in accesses)
    read_copy = sum(access.aligned_bytes for access in accesses if access.direction == AccessDirection.READ.value)
    write_copy = sum(access.aligned_bytes for access in accesses if access.direction == AccessDirection.WRITE.value)
    read_dram = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == AccessDirection.READ.value))
    total_write = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == AccessDirection.WRITE.value))
    precision_work: dict[ComputePrecision, float] = {}
    for stage in compute_stages:
        for dtype, amount in stage.work.aiv_ops_by_dtype:
            precision_work[dtype] = precision_work.get(dtype, 0.0) + amount
    total = ResourceWorkTerms(
        aiv_ops=sum(precision_work.values()), aiv_ops_by_dtype=tuple(precision_work.items()),
        mte2_aiv_bytes=read_copy, mte3_bytes=write_copy,
        hbm_read_bytes=read_dram, hbm_write_bytes=total_write, l2_bytes=hit,
    )

    clock = arch.nominal_clock_hz or arch.clock_hz
    cycle_ms = 1_000 / clock if clock else 0.0
    queue_entries = _STREAM_SLOTS * tiles.queue_planes
    handoff = _MTE2_ISSUE_CYCLES + _MTE3_ISSUE_CYCLES + 2 * _VECTOR_DEPENDENCY_CYCLES
    queue_cycles = queue_entries * _QUEUE_CONTROL_TRANSITIONS * handoff
    prologue: tuple[LeafStageSpec, ...] = (
        (LeafStageSpec("aiv_prologue", latency_ms=queue_cycles * cycle_ms, keep_empty=True),)
        if queue_cycles
        else ()
    )

    pipelined = bool(
        tiles.count > 1 and read_stages and compute_stages and write_stages
        and not (
            any(event.wait_stage for event in stream.wait_events)
            or any(event.signal_stage for event in stream.signal_events)
        )
    )
    edges = tuple(SyncEdge(first.stage_id, second.stage_id) for first, second in pairwise(body_stages))
    waves = (
        (_vector_wave(tuple(read_stages), tuple(compute_stages), tuple(write_stages), edges, tiles),)
        if pipelined
        else ()
    )
    prologue_edges = tuple(SyncEdge(first.stage_id, second.stage_id) for first, second in pairwise(prologue))
    if prologue and body_stages and not waves:
        edges = (SyncEdge(prologue[-1].stage_id, body_stages[0].stage_id), *edges)

    hbm_us = _directional_hbm_us(arch, read_dram, total_write)
    compute_us = total.vector_time_us(peaks)
    capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
    bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
        abi.aclnn_symbol, "AIV", capture, bound, hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )
    floor_ms = _vector_invocation_floor_ms(arch) if body_stages else 0.0
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage, stream,
        emitted_ports=op.output_ports, stages=prologue if waves else (*prologue, *body_stages),
        sync_edges=prologue_edges if waves else (*prologue_edges, *edges), tile_waves=waves,
        floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="hardware_invocation" if floor_ms else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes,
            ub_peak_bytes=tiles.ub_bytes,
            l2_hit_bytes=hit, l2_miss_bytes=read_copy + write_copy - hit,
            hbm_read_bytes=read_dram, hbm_write_bytes=total_write,
        ),
    )
