# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native LightningIndexer and QuantLightningIndexer execution.

[Role] Emit pipe work and data movement from the actual target kernel.
[Invariants] Service, placement and local workspace follow the same panel
  schedule. A merger reads only intermediate score and index scratch.
[Side-Effect Policy] Pure construction of immutable stage contracts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import log2, prod

from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import (
    StreamOverlapContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    QuantIndexerV2Reduction,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.op_enums import OperandName, TransferPipe
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap
from mindie_agent.sim.schema.common import align_up
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .index_traffic import (
    _ACC_BYTES,
    _CUBE_ROW_ALIGNMENT,
    _FLOPS_PER_TERAFLOP,
    _INDEX_BYTES,
    _MERGE_BUFFERS,
    _QLI_SCORE_BYTES,
    _SCORE_INDEX_BYTES,
    _SCORE_PORT_NAMES,
    _SORT32_WIDTH,
    _SORT_MERGE_FAN_IN,
    _access,
    _aiv_alu_caps,
    _aiv_copy_caps,
    _aligned_key_extent,
    _arch22_merge_passes,
    _bytes,
    _ceil_div,
    _index_output,
    _input_metadata,
    _l2_residency_bytes,
    _operand_port,
    _payload_bytes,
    _precision,
    _primitive_rate,
    _running_sort_passes,
    _Scan,
    _scan,
    _sort32_element_passes,
    _sort_latency_ms,
)
from .scheduling import V1_TOPK_LIMIT, IndexSchedule, index_schedule

ARCH35_V1_TILE_ROWS = 128
ARCH35_V1_S1_BASE = 4
ARCH35_V1_S1_BASE_SMALL = 2
ARCH35_V1_TRUNK_LEN = 8192
ARCH35_V1_TRUNK_LEN_4K = 4096
ARCH35_V1_TRUNK_LEN_2K = 2048
ARCH35_V1_TOPK_5K = 5120
ARCH35_V1_TOPK_7K = 7168
ARCH35_V1_RADIX_ALIGN = 256


# vf_topk_gather.h:649-656: four 8-bit 256-bin histogram passes on 32-bit sortable scores.
ARCH35_V1_RADIX_PASSES = 4
RADIX_OPS_PER_ITEM = 5  # Histogram + prefix-sum + scatter + trunk merge


def _arch35_trunk_len(topk_items: int) -> int:
    # lightning_indexer_service_vector_arch35.h:200-202
    if topk_items > ARCH35_V1_TOPK_7K:
        return ARCH35_V1_TRUNK_LEN_2K
    if topk_items > ARCH35_V1_TOPK_5K:
        return ARCH35_V1_TRUNK_LEN_4K
    return ARCH35_V1_TRUNK_LEN


_INT8_CUBE_K_ALIGNMENT = 32
_FIXPIPE_N_ALIGNMENT = 8  # FP32 dual-destination N alignment in service_cube_arch35.h.
_QLI_TILE_ROWS = 128  # Arch35 QLI S2 tile height in quant_lightning_indexer_v2.
_QLI_FIXPIPE_BANK_BYTES = 256  # One 256-byte Fixpipe ND bank in N.
DSL_RADIX_PASSES = 2  # Two 8-bit radix histogram passes for uint16 keys.
QLI_TRUNKS_BY_TOPK = ((2048, 16384), (3072, 12288), (4096, 8192), (5120, 4096), (6144, 2048))
# lightning_indexer_vector1.h issues one index duplicate and one gather, plus
# a load, ReLU and multiply-add for each of the two vector halves.
_HEAD_WEIGHT_BROADCAST_INSTRUCTIONS = 2
_SCORE_INSTRUCTIONS_PER_HALF = 3
_SCORE_KEY_OPS = 6  # Compare/select NaN, mask sign, compare/select sign, xor.
_RADIX_THRESHOLD_SLOTS = 64  # nkValueLocal in lightning_indexer_topk.h.
_DUPLICATE_PADDING_BYTES = 256  # DUPSIZE in lightning_indexer_service_vector_arch35.h.


_QUANT_V2_DESCALE_OPS_PER_PAIR = 2


def _radix_topk_ops(width: int, topk: int, trunk: int, *, radix_passes: int = ARCH35_V1_RADIX_PASSES) -> int:
    if width < topk:
        return topk  # Generate indices and fill the missing slots with the sentinel.
    retained = align_up(topk, ARCH35_V1_RADIX_ALIGN)
    if width <= max(trunk, retained):
        passes = 1
        items = align_up(width, ARCH35_V1_RADIX_ALIGN)
        seed_ops = 0
    elif retained > trunk:
        # The first pass seeds the retained scores and indices.
        remaining = width - retained
        passes = _ceil_div(remaining, trunk)
        items = align_up(remaining, ARCH35_V1_RADIX_ALIGN) + passes * retained
        seed_ops = 2 * retained
    else:
        passes = _ceil_div(width, trunk)
        items = align_up(width, ARCH35_V1_RADIX_ALIGN) + (passes - 1) * retained
        seed_ops = 0
    return seed_ops + radix_passes * RADIX_OPS_PER_ITEM * (items + passes * ARCH35_V1_RADIX_ALIGN)


@dataclass(frozen=True, slots=True)
class _QueryGroupWork:
    score_ms: float
    topk_ms: float
    topk_ops: int
    score_bytes: int


@dataclass(frozen=True, slots=True)
class _Arch35Tiling:
    group_queries: int
    aivs_per_aic: int
    score_rows: int
    trunk_rows: int


def _arch35_tiling(spec: SparseIndexerKernelSpec, arch: DieMicroarchSpec) -> _Arch35Tiling:
    group_queries = ARCH35_V1_S1_BASE_SMALL if spec.topk_items > V1_TOPK_LIMIT else ARCH35_V1_S1_BASE
    aivs_per_aic = max(1, arch.aiv_count // arch.aic_count)
    queries_per_aiv = _ceil_div(group_queries, aivs_per_aic)
    trunk = _arch35_trunk_len(spec.topk_items)
    retained = align_up(spec.topk_items, ARCH35_V1_RADIX_ALIGN)
    # Candidate keys, score output, index output and shared radix/gather scratch.
    radix_slots = (1 + ARCH35_V1_RADIX_PASSES) * ARCH35_V1_RADIX_ALIGN + _RADIX_THRESHOLD_SLOTS
    candidates = trunk + retained
    selection_bytes = (candidates + retained) * _ACC_BYTES + _DUPLICATE_PADDING_BYTES
    gather_scratch = candidates + retained + radix_slots
    selection_bytes += (retained + gather_scratch) * _INDEX_BYTES + _DUPLICATE_PADDING_BYTES
    if spec.topk_items <= V1_TOPK_LIMIT:
        selection_bytes += _bytes(retained, 1, spec.query_dtype) + _DUPLICATE_PADDING_BYTES
    weight_bytes = _bytes(queries_per_aiv, align_up(spec.index_heads, _CUBE_ROW_ALIGNMENT), spec.head_weight_dtype)
    free_bytes = arch.ub_bytes - selection_bytes - _MERGE_BUFFERS * weight_bytes
    score_bytes_per_row = _MERGE_BUFFERS * queries_per_aiv * (spec.index_heads + 1) * _ACC_BYTES
    row_limit = min(ARCH35_V1_TILE_ROWS, spec.s2_tile_size or ARCH35_V1_TILE_ROWS)
    tile = min(row_limit, free_bytes // score_bytes_per_row)
    if tile < 1:
        raise ValueError("sparse_indexer_topk_ub_capacity")
    return _Arch35Tiling(group_queries, aivs_per_aic, tile, trunk)


def _arch35_score_group(widths: tuple[int, ...], spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
                        arch: DieMicroarchSpec, tiling: _Arch35Tiling, query_row: int, key_row: int) -> _QueryGroupWork:
    tile = tiling.score_rows
    # ProcessVec1 partitions the S1 group among the AIVs paired with its AIC.
    per_aiv = _ceil_div(len(widths), tiling.aivs_per_aic)
    aiv_widths = tuple(widths[start:start + per_aiv] for start in range(0, len(widths), per_aiv))
    lane_ops = tuple(sum(_radix_topk_ops(width, spec.topk_items, tiling.trunk_rows) for width in rows)
                     for rows in aiv_widths)
    vector_rate = arch.chip_pipe_rate("vector", active_units=Slot.of(1))
    topk_ms = max(lane_ops) * MS_PER_SECOND / vector_rate
    n_tiles = _ceil_div(widths[-1], tile)
    if not n_tiles:
        return _QueryGroupWork(0.0, topk_ms, sum(lane_ops), 0)

    heads = spec.index_heads
    cube_rate = hw.native_cube_peak_tflops(_precision(spec.query_dtype)) * _FLOPS_PER_TERAFLOP / arch.aic_count
    vector_lanes = round(arch.chip_pipe_rate("pipe_v_lanes", active_units=Slot.of(1)) / arch.clock_hz)
    # Gather feeds both weighted accumulators, and each head depends on the
    # prior accumulator. Use calibrated full-width vector service for this chain.
    alu_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(vector_rate)
    issue_rate = min(arch.chip_pipe_rate("pipe_v_issue", active_units=Slot.of(1)), alu_rate / vector_lanes)
    halves = _ceil_div(tile, vector_lanes)
    score_instructions = heads * (_HEAD_WEIGHT_BROADCAST_INSTRUCTIONS + halves * _SCORE_INSTRUCTIONS_PER_HALF)
    score_instructions += halves * (_SCORE_KEY_OPS + 1)  # sortable-key conversion and store
    m = align_up(len(widths) * heads, _CUBE_ROW_ALIGNMENT)
    key_ms = tile * key_row * MS_PER_SECOND / arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(1))
    cube_ms = 2 * m * align_up(tile, _CUBE_ROW_ALIGNMENT) * MS_PER_SECOND * spec.index_dim / cube_rate
    fix_ms = m * align_up(tile, _FIXPIPE_N_ALIGNMENT) * _ACC_BYTES * MS_PER_SECOND / arch.chip_pipe_rate(
        "fixpipe", active_units=Slot.of(1),
    )
    sync_bands: tuple[tuple[PrimitiveId, str], ...] = (
        ("P13_crosscore_sync", "mode4_intra_block_ns"),
        ("P12_intracore_flag", "flag_mte2_v_ns"),
        ("P12_intracore_flag", "flag_v_mte3_ns"),
    )
    sync_ns = sum(hw.primitive_band(primitive, band).value_or(0.0) for primitive, band in sync_bands)
    vec_ms = per_aiv * score_instructions * MS_PER_SECOND / issue_rate + sync_ns / NS_PER_MS
    # The cube loads the query once. The triply buffered key path and the
    # ping-pong score slots overlap different S2 panels in steady state.
    query_ms = len(widths) * heads * query_row * MS_PER_SECOND / arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(1))
    score_ms = query_ms + key_ms + cube_ms + fix_ms + vec_ms
    score_ms += (n_tiles - 1) * max(key_ms, cube_ms, fix_ms, vec_ms)
    return _QueryGroupWork(score_ms, topk_ms, sum(lane_ops), len(widths) * n_tiles * tile * _ACC_BYTES)


def _arch35_groups(scan: _Scan, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
                   arch: DieMicroarchSpec, query_row: int, key_row: int, *, cores: int) -> _QueryGroupWork:
    tiling = _arch35_tiling(spec, arch)
    s1_group = tiling.group_queries
    # The v1 Arch35 SplitCore tiler assigns whole S1 groups (isLDOpen=false).
    groups = []
    for queries, context in scan.spans:
        rows = min(spec.scanned_rows, max(0, context) // spec.compress_ratio)
        for start in range(0, queries, s1_group):
            group_rows = min(s1_group, queries - start)
            widths = (rows,) * group_rows
            if spec.causal:
                widths = tuple(min(rows, max(0, context - queries + query + 1) // spec.compress_ratio)
                               for query in range(start, start + group_rows))
            groups.append(_arch35_score_group(widths, spec, hw, arch, tiling, query_row, key_row))
    base, extra = divmod(len(groups), cores)
    score_ms = topk_ms = 0.0
    offset = 0
    for owner in range(min(len(groups), cores)):
        count = base + (owner < extra)
        owned = groups[offset:offset + count]
        score_ms = max(score_ms, sum(group.score_ms for group in owned))
        topk_ms = max(topk_ms, sum(group.topk_ms for group in owned))
        offset += count
    return _QueryGroupWork(score_ms, topk_ms, sum(group.topk_ops for group in groups),
                           sum(group.score_bytes for group in groups))


_A5_MX_GROUP = 32
_A5_MX_PACKED = frozenset({"mxfp4", "fp4_e2m1"})
_A5_MX_TYPES = _A5_MX_PACKED | {"mxfp8"}
_A5_QLI_K_REUSE = 2
_A5_QLI_K_SCALE_PANELS = 16
_A5_QLI_MAX_Q_FOR_REUSE = 4
_PAIRED_AIV_PER_AIC = 2


def _a5_scale_rows(spec: SparseIndexerKernelSpec) -> tuple[int, int]:
    """Per-head query and per-row key scale payload from the kernel specialization."""
    if spec.query_dtype in _A5_MX_TYPES:
        scale = _ceil_div(spec.index_dim, _A5_MX_GROUP)  # One E8M0 byte per MX group.
    elif spec.query_dtype == "int8":
        scale = _QLI_SCORE_BYTES  # half scales
    elif spec.query_dtype in {"fp8_e4m3", "fp8_e5m2"}:
        scale = _ACC_BYTES
    else:
        scale = 0
    return spec.index_heads * scale, scale


@dataclass(frozen=True, slots=True)
class _Arch35Traffic:
    query_rows: int
    query_l0_rows: int
    key_rows: int
    key_scale_rows: int
    key_l0_rows: int
    weight_rows: int
    page_entries: int
    issued_cells: int
    fixpipe_cells: int
    cube_lanes: float
    fixpipe_lanes: float
    vector_lanes: float
    vector_cells: int
    score_store: int
    score_load: int
    score_peak: int
    topk_ops: int
    max_sorted_keys: int
    max_owner_tiles: int


def _arch35_traffic(
    spec: SparseIndexerKernelSpec, scan: _Scan, schedule: IndexSchedule, *, v2: bool, quantized: bool,
) -> _Arch35Traffic:
    """Separate GM loads from L0 refills and issued scores from their useful subset."""
    query_rows = query_l0 = key_rows = key_scale_rows = key_l0 = weight_rows = page_entries = 0
    cells = fix_cells = stores = loads = topk_ops = 0
    heads, panel = spec.index_heads, schedule.panel_rows
    slot = _QLI_SCORE_BYTES if quantized else _ACC_BYTES
    l1 = panel
    if quantized and all(count <= _A5_QLI_MAX_Q_FOR_REUSE for count, _ in scan.spans):
        # An owner caches two adjacent L0 panels in L1. A panel prefetched
        # beyond that owner's assigned interval is clipped at the KV tail.
        l1 *= _A5_QLI_K_REUSE
    # Segments use dense schedule ordinals, even on a noncontiguous core partition.
    owners = len(schedule.aic)
    peak_per_owner = [0] * owners
    owner_tiles = [0] * owners
    owner_cells = [0] * owners
    owner_fix = [0] * owners
    lane_cells = [0] * (owners * _PAIRED_AIV_PER_AIC)
    lane_sorted = [0] * len(lane_cells)
    trunk = (_arch35_trunk_len(spec.topk_items) if not quantized else
             next((length for topk, length in QLI_TRUNKS_BY_TOPK if spec.topk_items <= topk),
                  QLI_TRUNKS_BY_TOPK[-1][1]))
    passes = DSL_RADIX_PASSES if quantized else ARCH35_V1_RADIX_PASSES
    for group in schedule.groups:
        rows = len(group.widths)
        split = len(group.segments) > 1
        subcores = min(rows, _PAIRED_AIV_PER_AIC)
        split_row = _ceil_div(rows, subcores)
        # QLIV2Matmul aligns S1*G to 2*G for dual-destination Fixpipe
        # before loading the query and issuing MMAD. Only the real rows
        # pass through QueryNd2Nz and ProcessVec1.
        fix_m = align_up(rows, _PAIRED_AIV_PER_AIC) * heads if quantized else rows * heads
        cube_m = align_up(fix_m, _CUBE_ROW_ALIGNMENT)
        for owner, section in group.segments:
            full, tail = divmod(len(section), panel)
            tiles = full + bool(tail)
            owner_tiles[owner] += tiles
            query_rows += rows
            query_l0 += cube_m * tiles
            extent = min(align_up(len(section), l1), group.widths[-1] - section.start)
            key_rows += extent
            if spec.layout_key.startswith("PA_"):
                page_entries += _ceil_div(section.start + extent, spec.page_size) - section.start // spec.page_size
            key_n = full * panel + align_up(tail, _CUBE_ROW_ALIGNMENT)
            key_l0 += key_n
            # Quantized Vec1 retains S1 weights through all S2 panels.
            # The vector K-scale cache prefetches 16 panels on each
            # participating subcore. MX scales instead follow K into L1.
            weight_rows += rows if quantized else rows * tiles
            if quantized and spec.query_dtype not in _A5_MX_TYPES:
                scale_load = align_up(len(section), _A5_QLI_K_SCALE_PANELS * panel)
                key_scale_rows += min(2, rows) * min(scale_load, group.widths[-1] - section.start)
            cells += cube_m * key_n
            owner_cells[owner] += cube_m * key_n
            if spec.query_dtype in _A5_MX_PACKED and quantized:
                # F322BF16 + ReLU writes the two halves separately, with
                # a 32-byte N alignment, not the FP32 dual-destination bank.
                fix_n = align_up(tail, _CUBE_ROW_ALIGNMENT)
            else:
                fix_n = _qli_fixpipe_columns(tail) if quantized else align_up(tail, _FIXPIPE_N_ALIGNMENT)
            fixed = fix_m * (full * panel + fix_n)
            fix_cells += fixed
            owner_fix[owner] += fixed
            store = rows * tiles * panel * slot
            stores += store
            peak_per_owner[owner] = max(peak_per_owner[owner], store)
            for idx, width in enumerate(group.widths):
                valid = max(0, min(width, section.stop) - section.start)
                lane = _PAIRED_AIV_PER_AIC * owner + (idx >= split_row)
                # Quantized ProcessVec1 consumes a full panel. Only the
                # selector clips it to the causal length of this query.
                lane_cells[lane] += (tiles * panel if quantized else valid)
                sorted_keys = valid if valid >= spec.topk_items else 0
                lane_sorted[lane] += sorted_keys
                # Short rows return identity indices and fill missing slots.
                # A split still has to export its partial values for merging.
                if valid and (split or spec.return_values or valid >= spec.topk_items):
                    loads += valid * slot
                if v2:
                    topk_ops += _radix_topk_ops(valid, spec.topk_items, trunk, radix_passes=passes)
    vector_cells = sum(lane_cells)
    return _Arch35Traffic(
        query_rows, query_l0, key_rows, key_scale_rows, key_l0, weight_rows, page_entries, cells, fix_cells,
        cells / max(owner_cells), fix_cells / max(owner_fix),
        vector_cells / max(lane_cells), vector_cells,
        stores, loads, sum(peak_per_owner), topk_ops,
        max(lane_sorted), max(owner_tiles),
    )


def _arch35_panel_ms(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, traffic: _Arch35Traffic,
    inputs: tuple[DirectionalHbmAccess, ...], caps: tuple[PipeCapTerm, ...],
    *, precision: ComputePrecision, cube_ops: int, mte1: int, fixpipe: int, vector_ops: int,
) -> float:
    """Dependency bound for the pipelined score stage, excluding the final selection.

    A single panel needs all five services in order. Subsequent panels
    can overlap their distinct resources. Use the busiest owner depths
    for the average panel, preserving total demand on every shared pipe.
    The lowerer takes max(service, latency) on this same stage.
    """
    def rate(pipe: PipeName, nominal: float) -> float:
        return min((nominal / MS_PER_SECOND, *(c.max_rate for c in caps if c.pipe == pipe)))

    read = sum(a.dram_service_bytes for a in inputs)
    copy = sum(a.aligned_bytes for a in inputs if a.copy_pipe == TransferPipe.MTE2_AIC.value)
    hbm = rate("hbm_r", arch.hbm_read_gbps * 1e9)
    mte2 = rate("mte2_aic", hw.pipe_rate_contract("mte2_aic").value.replay_rate)
    fix_rate = rate("fixpipe", hw.pipe_rate_contract("fixpipe").value.replay_rate
                    * traffic.fixpipe_lanes / arch.aic_count)
    alu_rate = rate("aiv", hw.pipe_rate_contract("vector").value.replay_rate
                    * traffic.vector_lanes / arch.aiv_count)
    mte1_rate = hw.pipe_rate_contract("mte1").value.replay_rate * traffic.cube_lanes / arch.aic_count
    cube_rate = hw.native_cube_peak_tflops(precision) * _FLOPS_PER_TERAFLOP * traffic.cube_lanes / arch.aic_count
    services = (
        max(read / hbm, copy / mte2),
        mte1 / rate("mte1", mte1_rate),
        cube_ops * MS_PER_SECOND / cube_rate, fixpipe / fix_rate, vector_ops / alu_rate,
    )
    steady = max(services)
    return steady + (sum(services) - steady) / traffic.max_owner_tiles


def _arch35_index_store(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    schedule: IndexSchedule, aiv: tuple[int, ...],
) -> LeafStageSpec:
    """Publish the selected indices, filling sentinel rows even for empty S1 groups."""
    die, sector, rows = op.occurrence_key[2], arch.l2_sector_bytes, spec.query_tokens
    score_port = next((p for p in op.output_ports if p.port_name in _SCORE_PORT_NAMES), None)
    values = (_bytes(rows, spec.topk_items, score_port.dtype if score_port is not None else "fp32")
              if spec.return_values or score_port is not None else 0)
    output = _bytes(rows, spec.topk_items, spec.output_dtype) + values
    # Entirely empty S1 groups do not issue a matrix tile. The selector
    # still writes a complete sentinel row for each of their queries.
    empty = rows - sum(len(group.widths) for group in schedule.groups)
    fills = empty * spec.topk_items
    return LeafStageSpec(
        "store_index_output", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", fills),) if fills else ()),
        hbm_accesses=_index_output(op, die, sector, output, fused=True, value_bytes=values),
        placement=(PipePlacement("mte3", aiv[:rows]), *(
            (PipePlacement("aiv", aiv[:empty]),) if fills else ()
        )),
        caps=_aiv_copy_caps(hw, arch, "write", min(rows, len(aiv))),
    )


def _arch35_lightning(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    scan: _Scan, *, v2: bool,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Arch35 V1 and V2. Head count alone cannot authorize the QLI fast kernel.

    QuantLightningIndexerV2 9.3.0 requires an explicit A5 metadata decision
    (including the Q/K utilization test), so decode uses the regular path.
    V1 emits uint32 scores. Quantized V2 uses a uint16 ranking key.
    """
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    aic, aiv = _index_cores(op, arch)
    schedule = index_schedule(spec, scan.spans, aic, aiv, arch35=True, v2=v2)
    precision = _precision(spec.query_dtype)
    quantized = v2 and precision not in {DTypeCode.BF16, DTypeCode.FP16}
    width, heads, rows = spec.index_dim, spec.index_heads, spec.query_tokens
    store = _arch35_index_store(op, spec, hw, arch, schedule, aiv)
    if not schedule.groups:
        return (store,), MemoryFootprintDelta(), ()
    traffic = _arch35_traffic(spec, scan, schedule, v2=v2, quantized=quantized)
    query_head = _payload_bytes(width, spec.query_dtype)
    query_row = heads * query_head
    key_row = _payload_bytes(width, spec.cache_dtype)
    w_row = _bytes(1, heads, spec.head_weight_dtype) if spec.has_head_weights else 0
    q_scale, k_scale = _a5_scale_rows(spec) if quantized else (0, 0)
    query_bytes = traffic.query_rows * query_row
    key_bytes = traffic.key_rows * key_row
    aligned_keys = max(scan.aligned_key_bytes, align_up(key_bytes, sector))
    q_scales = traffic.query_rows * q_scale
    k_scales = (traffic.key_rows if precision in _A5_MX_TYPES else traffic.key_scale_rows) * k_scale
    weights = traffic.weight_rows * w_row
    # Explicit scale tensor names and inline scale_bytes describe a single
    # physical transfer. Bind names when present without re-adding inline bytes.
    mx = precision in _A5_MX_TYPES
    capacity = _l2_residency_bytes(arch)
    live = (traffic.score_peak + aligned_keys + rows * (query_row + q_scale + w_row)
            + scan.key_bytes // key_row * k_scale)
    hot = live <= capacity
    score_hot = (live + max(0, traffic.score_store - traffic.score_peak)) <= capacity
    key_hit = aligned_keys - scan.aligned_key_bytes + scan.reused_key_bytes if hot else 0
    query_hit = max(0, query_bytes - rows * query_row) if hot else 0
    weight_hit = max(0, weights - rows * w_row) if hot else 0
    q_scale_hit = max(0, q_scales - rows * q_scale) if hot else 0
    k_scale_hit = max(0, k_scales - scan.key_bytes // key_row * k_scale) if hot else 0
    page_bytes = traffic.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    table_hit = max(0, page_bytes - scan.page_entries * _INDEX_BYTES) if hot else 0
    inputs = (
        *_access(die, "read", query_bytes, sector, cube=True, hit=query_hit,
                 operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
        *_access(die, "read", key_bytes, sector, cube=True, aligned_bytes=aligned_keys, hit=key_hit,
                 operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
        *_access(die, "read", weights, sector, hit=weight_hit,
                 operand_port=_operand_port(op.input_ports, "weights", "w", "head_weights", "index_weights")),
        *_access(die, "read", page_bytes, sector, hit=table_hit,
                 operand_port=_operand_port(op.input_ports, "block_table", "page_table")),
        *_access(die, "read", q_scales, sector, cube=mx, hit=q_scale_hit,
                 operand_port=_operand_port(op.input_ports, "q_descale", "query_scale", "q_scale")),
        *_access(die, "read", k_scales, sector, cube=mx, hit=k_scale_hit,
                 operand_port=_operand_port(op.input_ports, "k_descale", "key_scale", "k_scale")),
    )
    resident = {p.port_name for p in op.input_ports if p.onchip_ub_resident}
    inputs = tuple(_index_bursts(a, arch) for a in inputs
                   if not a.operand_port.present or a.operand_port.value.value not in resident)
    score_store = _access(die, "write", traffic.score_store, sector, hit=traffic.score_store if score_hot else 0)
    score_load = _access(die, "read", traffic.score_load, sector, hit=traffic.score_load if score_hot else 0)
    merge = _ld_work(op, spec, hw, arch, schedule, v2=v2, available=capacity - live)
    # MX scales are loaded by Load2DMX with the corresponding L1 operand.
    bytes_per_qk = _QLI_SCORE_BYTES if precision in _A5_MX_PACKED else _ACC_BYTES
    k_tile = _INT8_CUBE_K_ALIGNMENT * (2 if mx else 1) if quantized else _CUBE_ROW_ALIGNMENT
    issued_k = align_up(width, k_tile)
    l0a = traffic.query_l0_rows * _payload_bytes(issued_k, spec.query_dtype)
    l0b = traffic.key_l0_rows * _payload_bytes(issued_k, spec.cache_dtype)
    l0scale = (traffic.query_l0_rows + traffic.key_l0_rows) * (issued_k // _A5_MX_GROUP) if mx else 0
    mte1 = l0a + l0b + l0scale
    cube = ((precision, 2 * traffic.issued_cells * issued_k),)
    # ReLU is folded into F322BF16 Fixpipe for the MXFP4 template.
    relu = precision not in _A5_MX_PACKED
    vector_ops = traffic.vector_cells * (heads * (1 + relu + spec.has_head_weights) - 1)
    if quantized and not mx and k_scale:
        vector_ops += traffic.vector_cells * (heads + 1)
    placement = _score_placement(schedule)
    caps = _cube_read_caps(hw, len(schedule.aic))
    mte = matrix_load_cap(hw, arch, len(schedule.aic), a_bytes=l0a, b_bytes=l0b, transpose_b=False,
                          fp4=precision in _A5_MX_PACKED, native_mx=mx, scale_bytes=l0scale)
    caps += (PipeCapTerm("aic", traffic.cube_lanes / arch.aic_count),
             replace(mte, max_rate=mte.max_rate * traffic.cube_lanes / len(schedule.aic)))
    if spec.layout_key.startswith("PA_"):
        caps += _paged_gather_caps(hw, arch, key_row, len(schedule.aic))
    # P03's output bandwidth is for the narrowed result. FP32/i32 QK
    # remains on the accumulator side all the way into the two UBs.
    fix_rate = _primitive_rate(hw, "P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic"
                               if bytes_per_qk == _ACC_BYTES else "fixpipe_out_bytes_per_s_per_aic")
    if fix_rate > 0:
        caps += (PipeCapTerm("fixpipe", fix_rate * traffic.fixpipe_lanes / MS_PER_SECOND),)
    caps += tuple(replace(c, max_rate=c.max_rate * traffic.vector_lanes / len(schedule.aiv))
                  for c in _aiv_alu_caps(hw, arch, len(schedule.aiv)))
    stages: tuple[LeafStageSpec, ...]
    if v2:
        radix_passes = DSL_RADIX_PASSES if quantized else ARCH35_V1_RADIX_PASSES
        sort_ms = _sort_latency_ms(traffic.max_sorted_keys * radix_passes, hw, arch, 1)
        fix_setup_ms = _primitive_rate(hw, "P03_fixpipe", "setup_ns") / NS_PER_MS
        mode4 = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns")
        paired = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns")
        cv_sync_ns = mode4.value if mode4.found else paired.value_or(0.0)
        flag_sync_ns = (
            hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0)
            + hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
        )
        panel_overhead_ms = traffic.max_owner_tiles * (fix_setup_ms + (cv_sync_ns + flag_sync_ns) / NS_PER_MS)
        panels = _arch35_panel_ms(
            hw, arch, traffic, inputs, caps, precision=precision, cube_ops=cube[0][1],
            mte1=mte1, fixpipe=traffic.fixpipe_cells * bytes_per_qk, vector_ops=vector_ops,
        )
        score_select_ms = panels + sort_ms + panel_overhead_ms + paired.value_or(0.0) / NS_PER_MS
        stages = (
            LeafStageSpec(
                "quant_score_select" if quantized else "score_select",
                ResourceWorkTerms(
                    aic_flops=cube, aiv_ops_by_dtype=(("fp32", vector_ops + traffic.topk_ops),),
                    mte1_bytes=mte1, fixpipe_bytes=traffic.fixpipe_cells * bytes_per_qk,
                ),
                hbm_accesses=(*inputs, *score_store, *score_load, *merge.writes), placement=placement, caps=caps,
                latency_ms=score_select_ms, latency_from_first_service=True,
            ),
            *merge.stages,
        )
    else:
        groups = _arch35_groups(scan, spec, hw, arch, query_head, key_row, cores=len(aic))
        stages = (
            LeafStageSpec("scan_score_tiles", ResourceWorkTerms(
                aic_flops=cube, mte1_bytes=mte1, fixpipe_bytes=traffic.fixpipe_cells * bytes_per_qk,
                aiv_ops_by_dtype=(("fp32", vector_ops),),
            ), hbm_accesses=(*inputs, *score_store), placement=placement, caps=caps,
                latency_ms=groups.score_ms, latency_from_first_service=True),
            LeafStageSpec("load_scores", hbm_accesses=score_load,
                          placement=(PipePlacement("mte2_aiv", schedule.aiv),)),
            LeafStageSpec("select_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", groups.topk_ops),)),
                          placement=(PipePlacement("aiv", schedule.aiv),),
                          latency_ms=groups.topk_ms, latency_from_first_service=True),
        )
    useful: tuple[tuple[ComputePrecision, float], ...] = ((precision, 2 * scan.pairs * heads * width),)
    return (*stages, store), MemoryFootprintDelta(
        workspace_peak_bytes=traffic.score_peak + merge.workspace,
        l2_working_set_bytes=(live if hot else 0) + merge.resident,
        ub_peak_bytes=merge.ub,
    ), useful


def _index_bursts(access: DirectionalHbmAccess, arch: DieMicroarchSpec) -> DirectionalHbmAccess:
    """Round the data, table, head weights and descales independently.

    An L2 replay can use the cold copy's final sector. Each copy still
    occupies MTE2, while only the cold extent is charged to HBM.
    """
    cold = align_up(access.miss_bytes, access.sector_bytes)
    replay = align_up(access.hit_bytes, access.sector_bytes)
    return replace(access, aligned_bytes=cold + replay, hit_bytes=replay, miss_bytes=cold,
                   dram_service_bytes=align_up(cold, arch.hbm_burst_granule_bytes))


# ops/triton/glm5_next_lightning_indexer.py:11-19,61-142,282-327
TRITON_POOL_SCORE = "_glm5_next_lightning_indexer_score_kernel"
_TRITON_POOL_CHUNK = 128
_TRITON_MAX_PROGRAMS = 256
_TRITON_PREFILL_ROWS = 32
_TRITON_PREFILL_TILE = 2048
_INT32_ADDRESS_BITS = 31
_POOL_SCORE_GUARD_OPS = 4  # NaN test, clamp low, clamp high, select


def triton_pool_score(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    """qbar is already reduced across heads. This kernel writes scores, before torch.topk."""
    rows, cols, dim = spec.query_tokens, spec.scanned_rows, spec.index_dim
    if min(rows, cols, dim, spec.batch_size, spec.compress_ratio) <= 0:
        raise ValueError("triton_pool_score_invalid_extent")
    ports = {p.port_name: p for p in op.input_ports}
    required = {"qbar", "cache", "query_ends", "pool_lens", "positions"}
    if len(ports) != len(op.input_ports) or not required.issubset(ports):
        raise ValueError("triton_pool_score_input_contract")
    requests = len(spec.request_spans) or spec.batch_size
    cache, qbar = ports["cache"], ports["qbar"]
    if qbar.dtype != DTypeCode.FP32 or qbar.logical_shape != (rows, dim):
        raise ValueError("triton_pool_score_requires_fp32_qbar")
    if (prod(ports["query_ends"].logical_shape) != requests or prod(ports["pool_lens"].logical_shape) < requests
            or prod(ports["positions"].logical_shape) < rows):
        raise ValueError("triton_pool_score_metadata_extent")
    # The host still passes the original block table to PACKED_CACHE.
    # That branch indexes [request, pool, 1, D] directly. In the ambiguous
    # one-page case a PA layout plus a bound table declares paged addressing.
    page_shape = cache.logical_shape[1:] == (spec.page_size, 1, dim)
    paged = spec.layout_key.startswith("PA_") and OperandName.BLOCK_TABLE.value in ports and page_shape
    if not paged and cache.logical_shape != (requests, cols, 1, dim):
        raise ValueError("triton_pool_score_cache_layout")
    extent = prod(cache.physical_shape)
    index32 = extent <= 1 << _INT32_ADDRESS_BITS
    if paged and (spec.page_size <= 0 or (not index32 and spec.page_size & (spec.page_size - 1))):
        raise ValueError("triton_pool_score_invalid_page")
    block = spec.page_size if paged and not index32 else _TRITON_POOL_CHUNK
    panel = max(block, _TRITON_PREFILL_TILE) if rows >= _TRITON_PREFILL_ROWS else block
    chunks = _ceil_div(cols, panel)
    programs = min(rows * chunks, _TRITON_MAX_PROGRAMS)
    vector = _index_cores(op, arch)[1][:programs]
    active = len(vector)
    key_dtype = cache.dtype
    key_bytes = _bytes(1, dim, key_dtype)
    l2 = _l2_residency_bytes(arch)
    source = spec if paged else replace(spec, layout_key="TND")
    scan = _scan(source, False, l2, key_bytes, arch.l2_sector_bytes, active, 0)
    padded = 1 << (requests - 1).bit_length()
    # query ends: compare and reduce, then clamp the request, intersect
    # position with pool_lens, and test the last active token.
    setup = 2 * padded - 1 + 1 + 2 + 1
    score = dim * (2 + (key_dtype != DTypeCode.FP32)) - 1 + _POOL_SCORE_GUARD_OPS
    work = [0] * active
    pages = row = 0
    for count, end in scan.spans:
        for offset in range(count):
            position = end - count + offset + 1 if spec.causal else end
            valid = min(cols, max(position, 0) // spec.compress_ratio)
            for chunk in range(chunks):
                first = chunk * panel
                length = min(panel, cols - first)
                live = max(0, min(valid - first, length))
                issued = align_up(live, block)
                # A fully masked sub-tile only materializes LOWEST.
                lane = ((row * chunks + chunk) % programs) % active
                work[lane] += setup + issued * score + align_up(length, block) - issued
                if paged:
                    lookups = live if index32 else _ceil_div(live, block)
                    pages += lookups
                    work[lane] += 2 * lookups  # clamp page IDs
            row += 1
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    hot = scan.aligned_key_bytes + rows * dim * _ACC_BYTES + programs * panel * _ACC_BYTES <= l2
    reads: list[DirectionalHbmAccess] = []

    def load(name: str, elements: int, distinct: int) -> None:
        port = ports[name]
        if port.onchip_ub_resident:
            return
        size = _bytes(1, elements, port.dtype)
        unique = _bytes(1, distinct, port.dtype)
        reads.extend(_access(die, "read", size, sector, hit=max(0, size - unique) if hot else 0,
                             operand_port=_operand_port(op.input_ports, name)))

    tasks = rows * chunks
    load("qbar", tasks * dim, rows * dim)
    load("query_ends", tasks * (requests + 1), requests)
    load("positions", tasks, rows)
    load("pool_lens", tasks, requests)
    if paged:
        load("block_table", pages, scan.page_entries)
    if not cache.onchip_ub_resident:
        volume = scan.pairs * key_bytes
        reads.extend(_access(die, "read", volume, sector, hit=max(0, volume - scan.key_bytes) if hot else 0,
                             operand_port=_operand_port(op.input_ports, "cache")))
    output = next((p for p in op.output_ports if p.port_name in {PhysicalPort.OUTPUT.value, OperandName.SCORES.value}), None)
    if output is None or output.dtype != DTypeCode.FP32 or output.logical_shape != (rows, cols):
        raise ValueError("triton_pool_score_requires_fp32_output")
    writes = () if output.onchip_ub_resident else _access(
        die, "write", rows * cols * _ACC_BYTES, sector, operand_port=_operand_port(op.output_ports, "output", "scores"),
    )
    total = sum(work)
    fraction = total / (active * max(work))
    caps = tuple(replace(c, max_rate=c.max_rate * fraction) for c in _aiv_alu_caps(hw, arch, active))
    stages = (
        LeafStageSpec("score_pooled_keys", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", total),)),
                      hbm_accesses=tuple(_index_bursts(a, arch) for a in reads),
                      placement=(PipePlacement("aiv", vector), PipePlacement("mte2_aiv", vector)),
                      caps=(*caps, *_aiv_copy_caps(hw, arch, "read", active))),
        LeafStageSpec("store_pool_scores", hbm_accesses=tuple(_index_bursts(a, arch) for a in writes),
                      placement=(PipePlacement("mte3", vector),), caps=_aiv_copy_caps(hw, arch, "write", active)),
    )
    return stages, MemoryFootprintDelta()


def _index_cores(
    op: PhysicalKernelOp, arch: DieMicroarchSpec,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    return (stream.aic_core_partition or tuple(range(arch.aic_count)),
            stream.aiv_core_partition or tuple(range(arch.aiv_count)))


def _cube_read_caps(hw: ResolvedHardwareEnv, active: int) -> tuple[PipeCapTerm, ...]:
    """Both owner curves are already aggregate B/s at the given occupancy."""
    caps: list[PipeCapTerm] = []
    cold = hw.cold_aic_hbm_bw(active)
    if cold.found:
        caps.append(PipeCapTerm("hbm_r", cold.value / MS_PER_SECOND))
    warm = hw.warm_aic_mte2_bw(active)
    if warm.found:
        caps.append(PipeCapTerm("mte2_aic", warm.value / MS_PER_SECOND))
    return tuple(caps)


def _paged_gather_caps(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, key_row: int, active_aic: int,
) -> tuple[PipeCapTerm, ...]:
    """Bound paged PA_* key reads by measured cold gather BW scaled to active AICs."""
    if key_row <= 0 or active_aic <= 0:
        return ()
    gather = hw.gather_cold_bw(key_row)
    if not gather.found:
        return ()
    return (PipeCapTerm("hbm_r", gather.value * active_aic / (arch.aic_count * MS_PER_SECOND)),)


def _score_placement(schedule: IndexSchedule) -> tuple[PipePlacement, ...]:
    return (
        PipePlacement("aic", schedule.aic), PipePlacement("mte1", schedule.aic),
        PipePlacement("mte2_aic", schedule.aic), PipePlacement("fixpipe", schedule.aic),
        PipePlacement("aiv", schedule.aiv), PipePlacement("mte2_aiv", schedule.aiv),
        PipePlacement("mte3", schedule.aiv),
    )


# V1 uses 16 int64s of LD metadata and 2048 float/index pairs for every
# fragment. QLI V2 carries the split descriptors in the metadata argument.
_V1_LD_METADATA_BYTES = 16 * 8
_QLI_ARCH22_TOPK_ALIGNMENT = 64
_V1_MERGE_PANELS = 4


@dataclass(frozen=True, slots=True)
class _LdWork:
    writes: tuple[DirectionalHbmAccess, ...]
    stages: tuple[LeafStageSpec, ...]
    workspace: int
    resident: int
    ub: int = 0


# QLIV2Vector::InitLD: uint16 ranking keys, uint32 indices, BF16 values.
# The first trunk also occupies the reserved prefix. Later trunks retain
# this prefix and load only entire score/index fragments from the next set.
_QLI_LD_LIMIT = 248 * 1024
_QLI_LD_FIXED = ((3 * ARCH35_V1_RADIX_ALIGN + _RADIX_THRESHOLD_SLOTS) * _INDEX_BYTES
                 + _RADIX_THRESHOLD_SLOTS * (_INDEX_BYTES + 2 * _QLI_SCORE_BYTES))
_QLI_LD_RETAINED_BYTES = 2 * _INDEX_BYTES + 3 * _QLI_SCORE_BYTES + _INDEX_BYTES + _QLI_SCORE_BYTES
_QLI_LD_TRUNK_BYTES = _INDEX_BYTES + 2 * _QLI_SCORE_BYTES


@dataclass(frozen=True, slots=True)
class _LdHistogram:
    vector_ops: int
    sorted_keys: int
    ub_bytes: int


def _qli_ld_histogram(topk: int, fragments: int, ub: int) -> _LdHistogram:
    """Arch35 ProcessLD: histogram of padded scores, then gather global indices."""
    stored = align_up(topk, _CUBE_ROW_ALIGNMENT)
    kept = align_up(topk, ARCH35_V1_RADIX_ALIGN)
    fixed = _QLI_LD_FIXED + kept * _QLI_LD_RETAINED_BYTES
    remaining = min(ub, _QLI_LD_LIMIT) - fixed
    trunk = remaining // (_QLI_LD_TRUNK_BYTES * ARCH35_V1_RADIX_ALIGN) * ARCH35_V1_RADIX_ALIGN
    if trunk < 0 or (fragments * stored > trunk + kept and trunk < stored):
        raise ValueError("quant_indexer_split_merge_exceeds_ub")
    per_load = fragments if fragments * stored <= trunk + kept else trunk // stored
    ops = sorted_keys = 0
    for start in range(0, fragments, per_load):
        prefix = kept if start else 0
        count = min(per_load, fragments - start)
        width = align_up(prefix + count * stored, ARCH35_V1_RADIX_ALIGN)
        # Duplicate zero/invalid into the free score and index buffers.
        ops += 2 * (trunk + kept - prefix)
        ops += _radix_topk_ops(width, topk, width, radix_passes=DSL_RADIX_PASSES)
        ops += topk  # LiTopKLDGatherVF maps the winning ranks to global indices.
        sorted_keys += width * DSL_RADIX_PASSES
    return _LdHistogram(ops, sorted_keys, fixed + trunk * _QLI_LD_TRUNK_BYTES)


def _ld_work(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    schedule: IndexSchedule, *, v2: bool, available: int,
) -> _LdWork:
    """Charge the actual merge handoff, including sentinel slots, exactly once."""
    split = schedule.split_groups
    if not split:
        return _LdWork((), (), 0, 0)
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    quantized = spec.query_dtype not in {"bf16", "fp16"}
    slot_bytes = _QLI_SCORE_BYTES + _INDEX_BYTES if arch.has_l0c_to_ub and quantized else _SCORE_INDEX_BYTES
    if not v2:
        retained = V1_TOPK_LIMIT
    elif arch.has_l0c_to_ub:
        retained = align_up(spec.topk_items, _CUBE_ROW_ALIGNMENT)
    else:
        retained = align_up(spec.topk_items, _QLI_ARCH22_TOPK_ALIGNMENT)
    fragments = sum(len(g.widths) * len(g.segments) for g in split)
    pairs = fragments * retained * slot_bytes
    descriptors = 0 if v2 else fragments * _V1_LD_METADATA_BYTES
    size = pairs + descriptors
    hot = size <= available
    histogram = quantized and arch.has_l0c_to_ub and v2
    amounts = ((fragments * retained * _QLI_SCORE_BYTES, fragments * retained * _INDEX_BYTES)
               if histogram else (pairs, descriptors))
    writes = tuple(access for amount in amounts
                   for access in _access(die, "write", amount, sector, hit=amount if hot else 0))
    reads = tuple(replace(access, direction="read", copy_pipe="mte2_aiv") for access in writes)
    _, vector = _index_cores(op, arch)
    owners = vector[:sum(len(g.widths) for g in split)]
    ub = 0
    caps: tuple[PipeCapTerm, ...] = ()
    if histogram:
        sorted_keys = [0] * len(owners)
        work = [0] * len(owners)
        row = 0
        for group in split:
            plan = _qli_ld_histogram(spec.topk_items, len(group.segments), arch.ub_bytes)
            ub = max(ub, plan.ub_bytes)
            for _ in group.widths:
                owner = row % len(owners)
                sorted_keys[owner] += plan.sorted_keys
                work[owner] += plan.vector_ops
                row += 1
        operations = sum(work)
        latency = _sort_latency_ms(max(sorted_keys), hw, arch, 1)
        caps = (*_aiv_copy_caps(hw, arch, "read", len(owners)), *(
            replace(c, max_rate=c.max_rate * operations / (max(work) * len(owners)))
            for c in _aiv_alu_caps(hw, arch, len(owners))))
    else:
        merges = sum(
            len(group.widths) * _arch22_merge_passes((retained,) * len(group.segments), retained)
            for group in split
        )
        operations = merges * _SORT_MERGE_FAN_IN
        latency = _sort_latency_ms(merges, hw, arch, len(owners))
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
    stages = (
        LeafStageSpec("scores_ready", stage_role=StageRole.SYNC,
                      latency_ms=barrier_ns.value / NS_PER_MS if barrier_ns.found else 0.0),
        LeafStageSpec(
            "merge_index_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", operations),)),
            hbm_accesses=reads, placement=(PipePlacement("aiv", owners), PipePlacement("mte2_aiv", owners)),
            latency_ms=latency, latency_from_first_service=True, caps=caps,
        ),
    )
    return _LdWork(writes, stages, size, size if hot else 0, ub)


def _arch22_lightning(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    scan: _Scan, precision: ComputePrecision, query_row: int, key_row: int,
    weights: int, pages: int, output: int, value_bytes: int,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    """V1 uses a GM score ring, paired vector lanes and optional cross-core LD."""
    aic, aiv = _index_cores(op, arch)
    schedule = index_schedule(spec, scan.spans, aic, aiv, arch35=False, v2=False)
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    store = LeafStageSpec(
        "store_index_output", placement=(PipePlacement("mte3", aiv[:spec.query_tokens]),),
        hbm_accesses=_index_output(op, die, sector, output, fused=True, value_bytes=value_bytes),
    )
    if not schedule.groups:
        return (store,), MemoryFootprintDelta()
    heads, panel = spec.index_heads, schedule.panel_rows
    query_bytes = heads * query_row
    full_score_row = align_up(schedule.group_size * heads, _CUBE_ROW_ALIGNMENT) * _ACC_BYTES
    ring = _MERGE_BUFFERS * len(schedule.aic) * full_score_row * panel
    ring_rows = [[0] * _MERGE_BUFFERS for _ in aic]
    next_slot = [0] * len(aic)
    lane_sorts = [0] * len(aiv)
    lane_ops = [0] * len(aiv)
    query_loads = weight_loads = keys = key_aligned = handoff = cube_flops = 0
    sort_levels = _SORT32_WIDTH.bit_length() - 1
    sort_ops = sort_levels * (sort_levels + 1) // 2
    for group in schedule.groups:
        m = len(group.widths)
        keys += group.widths[-1] * key_row
        key_aligned += _aligned_key_extent(spec, group.widths[-1], key_row, sector)
        for owner, segment in group.segments:
            n = align_up(len(segment), _CUBE_ROW_ALIGNMENT)
            query_loads += m
            weight_loads += m * _ceil_div(len(segment), panel)
            handoff += n * m * heads * _ACC_BYTES
            for offset in range(min(_MERGE_BUFFERS, _ceil_div(n, panel))):
                slot = (next_slot[owner] + offset) % _MERGE_BUFFERS
                touched = min(panel, n - offset * panel) * m
                ring_rows[owner][slot] = max(ring_rows[owner][slot], touched)
            next_slot[owner] = (next_slot[owner] + _ceil_div(n, panel)) % _MERGE_BUFFERS
            cube_flops += 2 * align_up(m * heads, _CUBE_ROW_ALIGNMENT) * n * spec.index_dim
            for index, length in enumerate(group.widths):
                valid = max(0, min(segment.stop, length) - segment.start)
                if not valid:
                    continue
                vector = owner * 2 + (index >= _ceil_div(m, 2))
                # ReLU is part of the V1 Fixpipe store (reluPre). Vec1
                # multiplies by head weights and sums the head dimension.
                lane_ops[vector] += valid * (heads - 1 + heads * spec.has_head_weights)
                full, tail = divmod(valid, panel)
                lane_sorts[vector] += full * _sort32_element_passes(panel) + _sort32_element_passes(tail)
                # Accumulate four sorted 512-key panels, then merge each
                # 2048-key list with the preceding retained prefix.
                if valid > panel:
                    lane_sorts[vector] += valid
                if valid > V1_TOPK_LIMIT:
                    updates = _ceil_div(valid, _V1_MERGE_PANELS * panel) - 1
                    lane_sorts[vector] += updates * V1_TOPK_LIMIT + valid - V1_TOPK_LIMIT
    capacity = _l2_residency_bytes(arch)
    # Allocation and the touched cache footprint differ for short groups.
    live_ring = sum(sum(slots) for slots in ring_rows) * heads * _ACC_BYTES
    active_keys = min(scan.aligned_key_bytes, len(schedule.aic) * _MERGE_BUFFERS * panel * key_row)
    ring_hit = live_ring + active_keys <= capacity
    live = active_keys + (live_ring if ring_hit else 0)
    merge = _ld_work(op, spec, hw, arch, schedule, v2=False, available=capacity - active_keys - live_ring)
    resident = live + merge.resident
    all_keys_fit = resident - active_keys + scan.aligned_key_bytes <= capacity
    key_hit = max(0, key_aligned - scan.aligned_key_bytes + scan.reused_key_bytes) if all_keys_fit else 0
    if all_keys_fit:
        resident += scan.aligned_key_bytes - active_keys
    query = query_loads * query_bytes
    reload = max(0, query_loads - spec.query_tokens) * query_bytes
    query_hit = reload if resident + spec.query_tokens * query_bytes <= capacity else 0
    reweights = max(0, weight_loads - spec.query_tokens) * _bytes(1, heads, spec.head_weight_dtype)
    if not spec.has_head_weights:
        reweights = 0
    vector_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(
        arch.chip_pipe_rate("vector", active_units=Slot.of(1)))
    sort_rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv").value_or(vector_rate)
    vector_ms = MS_PER_SECOND * max(
        ops / vector_rate + passes / sort_rate for ops, passes in zip(lane_ops, lane_sorts, strict=True)
    )
    hot_bytes = handoff if ring_hit else 0
    stages = (
        LeafStageSpec(
            "scan_score_tiles", ResourceWorkTerms(
                aic_flops=((precision, cube_flops),), fixpipe_bytes=handoff, mte1_bytes=query + keys,
                aiv_ops_by_dtype=(("fp32", sum(lane_ops) + sum(lane_sorts) * sort_ops),),
            ),
            hbm_accesses=(
                *_access(die, "read", query, sector, cube=True, hit=query_hit,
                         operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
                *_access(die, "read", keys, sector, cube=True, hit=key_hit, aligned_bytes=key_aligned,
                         operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
                *_input_metadata(op, die, sector, weights, pages),
                *_access(die, "read", reweights, sector, hit=reweights if resident + weights <= capacity else 0,
                         operand_port=_operand_port(op.input_ports, "weights", "head_weights", "index_weights")),
                *(replace(row, copy_pipe="fixpipe") for row in _access(die, "write", handoff, sector, hit=hot_bytes)),
                *_access(die, "read", handoff, sector, hit=hot_bytes),
                *merge.writes,
            ),
            placement=_score_placement(schedule), caps=_cube_read_caps(hw, len(schedule.aic)),
            latency_ms=vector_ms, latency_from_first_service=True,
        ),
        *merge.stages, store,
    )
    return stages, MemoryFootprintDelta(
        workspace_peak_bytes=ring + merge.workspace, l2_working_set_bytes=min(capacity, resident),
    )


def quant_v2_cube_reduction(
    spec: SparseIndexerKernelSpec, *, pairs: int, active_rows: int, retained: int,
) -> QuantIndexerV2Reduction:
    """One query descale and one fractal of weights for each active query head."""
    missing = spec.query_tokens * spec.topk_items - retained
    compares = max(0, pairs - active_rows) if spec.topk_items == 1 else pairs * log2(spec.topk_items)
    return QuantIndexerV2Reduction(
        _CUBE_ROW_ALIGNMENT, active_rows, _CUBE_ROW_ALIGNMENT + 1, compares, missing,
    )


def _reduction_lane_work(schedule: IndexSchedule, topk: int) -> tuple[int, int, int]:
    """Count complete panel, lane and merge loops on the busiest owners."""
    aic_panels: Counter[int] = Counter()
    aiv_groups: Counter[int] = Counter()
    lane_sort_passes: Counter[int] = Counter()
    for group in schedule.groups:
        group_rows = len(group.widths)
        subcores = min(group_rows, _PAIRED_AIV_PER_AIC)
        split_row = _ceil_div(group_rows, subcores)
        for owner, segment in group.segments:
            aic_panels[owner] += _ceil_div(len(segment), schedule.panel_rows)
            for subcore in range(subcores):
                lane_id = _PAIRED_AIV_PER_AIC * owner + subcore
                aiv_groups[lane_id] += 1
            for idx, group_width in enumerate(group.widths):
                valid = max(0, min(group_width, segment.stop) - segment.start)
                if valid:
                    lane_id = _PAIRED_AIV_PER_AIC * owner + (idx >= split_row)
                    lane_sort_passes[lane_id] += _running_sort_passes(valid, schedule.panel_rows, topk)
    return max(aic_panels.values(), default=1), max(aiv_groups.values(), default=1), max(lane_sort_passes.values(), default=0)


def _quant_v2_reduction_score(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Arch22 QK followed by a Cube weight reduction over heads via L1."""
    die, sector, l2_limit = op.occurrence_key[2], arch.l2_sector_bytes, _l2_residency_bytes(arch)
    key_row = _bytes(1, spec.index_dim, spec.cache_dtype)
    scan = _scan(spec, False, l2_limit, key_row, sector, arch.aiv_count, 0)
    pairs, heads, width, tokens = scan.pairs, spec.index_heads, spec.index_dim, spec.query_tokens
    aic_cores, aiv_cores = _index_cores(op, arch)
    schedule = index_schedule(spec, scan.spans, aic_cores, aiv_cores, arch35=False, v2=True)
    active_rows = sum(width > 0 for group in schedule.groups for width in group.widths)
    retained = sum(min(count, spec.topk_items) for group in schedule.groups for count in group.widths)
    reduction = quant_v2_cube_reduction(spec, pairs=pairs, active_rows=active_rows, retained=retained)
    if spec.quant_v2_reduction.present:
        if spec.quant_v2_reduction.value.active_query_rows != active_rows:
            raise ValueError("quant_indexer_active_rows_disagree_with_schedule")
        if spec.quant_v2_reduction.value != reduction:
            raise ValueError("quant_indexer_reduction_disagrees_with_schedule")
    cube_owners = schedule.aic
    vec_owners = schedule.aiv or aiv_cores[:tokens]
    active_aic, active_aiv = len(cube_owners), len(vec_owners)

    q_precision, w_precision = _precision(spec.query_dtype), _precision(spec.head_weight_dtype)
    q_port = _operand_port(op.input_ports, "q", "query", "index_q")
    k_port = _operand_port(op.input_ports, "k", "key", "cache", "index_k")
    w_port = _operand_port(op.input_ports, "w", "weights", "head_weights", "index_weights")
    q_scale_port = _operand_port(op.input_ports, "q_descale", "query_scale", "q_scale")
    k_scale_port = _operand_port(op.input_ports, "k_descale", "key_scale", "k_scale")
    scale_dtype = next(
        (port.dtype for port in op.input_ports
         if port.port_name in {"q_descale", "k_descale", "query_scale", "q_scale", "key_scale", "k_scale"}),
        spec.head_weight_dtype,
    )
    copies = sum(sum(count > 0 for count in group.widths) * len(group.segments) for group in schedule.groups)
    fetched_keys = sum(group.widths[-1] for group in schedule.groups)
    q_bytes = _bytes(copies * heads, width, spec.query_dtype)
    k_bytes = fetched_keys * key_row
    w_bytes, q_scale_bytes = _bytes(active_rows, heads, spec.head_weight_dtype), _bytes(active_rows, heads, scale_dtype)
    k_scale_bytes = _bytes(fetched_keys, 1, scale_dtype)
    weight_ws_bytes = active_rows * heads * reduction.head_reduction_tile * _QLI_SCORE_BYTES
    score_ws_bytes, fixpipe_l1_bytes = pairs * _ACC_BYTES, pairs * heads * _QLI_SCORE_BYTES
    fixpipe_total_bytes = fixpipe_l1_bytes + score_ws_bytes
    qk_flops = 2 * pairs * heads * width
    reduce_flops, _ = reduction.arithmetic(pairs, heads)
    weight_prep_ops = active_rows * heads * reduction.weight_ops_per_head
    topk_ops = _QUANT_V2_DESCALE_OPS_PER_PAIR * pairs + reduction.topk_comparisons + reduction.sentinel_fills
    weight_reads = copies * heads * reduction.head_reduction_tile * _QLI_SCORE_BYTES
    mte1_bytes = (q_bytes + k_bytes + weight_reads + fixpipe_l1_bytes) if pairs else 0
    ws_peak = weight_ws_bytes + score_ws_bytes
    live = ws_peak + scan.aligned_key_bytes + _bytes(active_rows * heads, width, spec.query_dtype)
    ws_resident = live <= l2_limit
    q_hit = _bytes((copies - active_rows) * heads, width, spec.query_dtype) if ws_resident else 0
    k_hit = max(0, k_bytes - scan.key_bytes + scan.reused_key_bytes) if ws_resident else 0
    merge = _ld_work(op, spec, hw, arch, schedule, v2=True, available=l2_limit - live)
    weight_ws_hit, score_ws_hit = (weight_ws_bytes, score_ws_bytes) if ws_resident else (0, 0)

    fix_rate = _primitive_rate(hw, "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    cube_caps: tuple[PipeCapTerm, ...] = (
        (PipeCapTerm("fixpipe", arch.resolve_chip_rate(
            fix_rate, "per_aic", active_units=Slot.of(active_aic),
        ) / MS_PER_SECOND, rate_scope="chip_total"),) if fixpipe_total_bytes and fix_rate > 0 else ()
    )
    score_port = next((port for port in op.output_ports if port.port_name in _SCORE_PORT_NAMES), None)
    value_bytes = (
        _bytes(tokens, spec.topk_items, score_port.dtype if score_port is not None else "fp32")
        if (spec.return_values or score_port is not None) else 0
    )
    output_bytes = _bytes(tokens, spec.topk_items, spec.output_dtype) + value_bytes
    if not pairs:
        return (LeafStageSpec(
            "store_index_output",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tokens * spec.topk_items),)),
            hbm_accesses=_index_output(op, die, sector, output_bytes, fused=True, value_bytes=value_bytes),
            placement=(PipePlacement("aiv", vec_owners), PipePlacement("mte3", vec_owners)),
        ),), MemoryFootprintDelta(), ()
    cube_caps += _cube_read_caps(hw, active_aic)
    if spec.layout_key.startswith("PA_"):
        cube_caps += _paged_gather_caps(hw, arch, key_row, active_aic)
    pages = scan.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    aiv_read_caps, aiv_write_caps = _aiv_copy_caps(hw, arch, "read", active_aiv), _aiv_copy_caps(hw, arch, "write", active_aiv)
    aiv_alu_caps = _aiv_alu_caps(hw, arch, active_aiv)
    max_aic_panels, max_aiv_groups, max_lane_sort_passes = _reduction_lane_work(schedule, spec.topk_items)
    paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0) / NS_PER_MS
    sync_all_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    fix_setup_ms = _primitive_rate(hw, "P03_fixpipe", "setup_ns") / NS_PER_MS
    # ProcessDecode invokes SyncAll() unconditionally; when split, _ld_work already emits scores_ready.
    unsplit_sync_all_ms = 0.0 if schedule.split_groups else sync_all_ms

    stages = (
        LeafStageSpec(
            "prepare_query_weights",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", weight_prep_ops),)) if weight_prep_ops else ResourceWorkTerms(),
            hbm_accesses=(
                *_access(die, "read", w_bytes, sector, operand_port=w_port),
                *_access(die, "read", q_scale_bytes, sector, operand_port=q_scale_port),
                *_access(die, "write", weight_ws_bytes, sector, hit=weight_ws_hit),
            ),
            placement=(PipePlacement("mte2_aiv", vec_owners), PipePlacement("aiv", vec_owners),
                       PipePlacement("mte3", vec_owners)),
            caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
            latency_ms=max_aiv_groups * paired_ms, latency_from_first_service=True,
        ),
        LeafStageSpec(
            "score_qk_and_reduce",
            ResourceWorkTerms(
                aic_flops=((q_precision, qk_flops), (w_precision, reduce_flops)) if pairs else (),
                mte1_bytes=mte1_bytes, fixpipe_bytes=fixpipe_total_bytes,
            ),
            hbm_accesses=(
                *_access(die, "read", q_bytes, sector, cube=True, hit=q_hit, operand_port=q_port),
                *_access(die, "read", k_bytes, sector, cube=True, hit=k_hit, operand_port=k_port),
                *_access(die, "read", pages, sector, cube=True,
                         operand_port=_operand_port(op.input_ports, "block_table", "page_table")),
                *_access(die, "read", weight_reads, sector, cube=True, hit=weight_reads if ws_resident else 0),
                *(replace(a, copy_pipe="fixpipe") for a in _access(die, "write", score_ws_bytes, sector, hit=score_ws_hit)),
            ),
            placement=(PipePlacement("aic", cube_owners), PipePlacement("mte1", cube_owners),
                       PipePlacement("mte2_aic", cube_owners), PipePlacement("fixpipe", cube_owners)),
            caps=cube_caps,
            latency_ms=max_aic_panels * (fix_setup_ms + paired_ms), latency_from_first_service=True,
        ),
        LeafStageSpec(
            "select_topk",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", topk_ops),)) if topk_ops else ResourceWorkTerms(),
            hbm_accesses=(
                *_access(die, "read", k_scale_bytes, sector, operand_port=k_scale_port),
                *_access(die, "read", score_ws_bytes, sector, hit=score_ws_hit),
                *merge.writes,
            ),
            placement=(PipePlacement("mte2_aiv", vec_owners), PipePlacement("aiv", vec_owners),
                       PipePlacement("mte3", vec_owners)),
            caps=(*aiv_read_caps, *aiv_alu_caps),
            latency_ms=_sort_latency_ms(max_lane_sort_passes, hw, arch, 1), latency_from_first_service=True,
        ),
        *merge.stages,
        LeafStageSpec(
            "store_index_output",
            hbm_accesses=_index_output(op, die, sector, output_bytes, fused=True, value_bytes=value_bytes),
            placement=(PipePlacement("mte3", vec_owners),), caps=aiv_write_caps,
            latency_ms=unsplit_sync_all_ms,
        ),
    )
    useful: tuple[tuple[ComputePrecision, float], ...] = (
        ((q_precision, float(qk_flops)), (w_precision, float(reduce_flops))) if pairs else ()
    )
    return stages, MemoryFootprintDelta(
        workspace_peak_bytes=ws_peak + merge.workspace, l2_working_set_bytes=(ws_peak if ws_resident else 0) + merge.resident,
    ), useful


def _qli_fixpipe_columns(rows: int) -> int:
    columns = align_up(rows, _FIXPIPE_N_ALIGNMENT)
    # Each ND block occupies one 256-byte bank in N; above one bank, issue two 64-column ND blocks.
    return columns if columns * _ACC_BYTES <= _QLI_FIXPIPE_BANK_BYTES else _QLI_TILE_ROWS
