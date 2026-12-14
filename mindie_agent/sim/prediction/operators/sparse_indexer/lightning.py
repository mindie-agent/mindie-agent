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

from dataclasses import dataclass, replace
from math import log2

from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import (
    StreamOverlapContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    QuantIndexerV2Reduction,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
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
    query_uses: int
    key_rows: int
    key_scale_rows: int
    key_uses: int
    weight_rows: int
    issued_cells: int
    fixpipe_cells: int
    score_store: int
    score_load: int
    score_peak: int
    topk_ops: int
    max_core_pairs: int
    max_owner_tiles: int


def _arch35_traffic(
    spec: SparseIndexerKernelSpec, scan: _Scan, schedule: IndexSchedule, *, v2: bool, quantized: bool,
) -> _Arch35Traffic:
    """Separate GM loads from L0 refills and issued scores from their useful subset."""
    query_rows = query_uses = key_rows = key_scale_rows = key_uses = weight_rows = 0
    cells = fix_cells = stores = loads = topk_ops = 0
    heads, panel = spec.index_heads, schedule.panel_rows
    slot = _QLI_SCORE_BYTES if quantized else _ACC_BYTES
    l1 = panel
    if quantized and all(count <= _A5_QLI_MAX_Q_FOR_REUSE for count, _ in scan.spans):
        # An owner caches two adjacent L0 panels in L1. A panel prefetched
        # beyond that owner's assigned interval is clipped at the KV tail.
        l1 *= _A5_QLI_K_REUSE
    peak_per_owner: dict[int, int] = {}
    owner_tiles: dict[int, int] = {}
    lane_pairs: dict[int, int] = {}
    trunk = (_arch35_trunk_len(spec.topk_items) if not quantized else
             next((length for topk, length in QLI_TRUNKS_BY_TOPK if spec.topk_items <= topk),
                  QLI_TRUNKS_BY_TOPK[-1][1]))
    passes = DSL_RADIX_PASSES if quantized else ARCH35_V1_RADIX_PASSES
    for group in schedule.groups:
        rows = len(group.widths)
        split = len(group.segments) > 1
        subcores = min(rows, _PAIRED_AIV_PER_AIC)
        split_row = _ceil_div(rows, subcores)
        for owner, section in group.segments:
            full, tail = divmod(len(section), panel)
            tiles = full + bool(tail)
            owner_tiles[owner] = owner_tiles.get(owner, 0) + tiles
            query_rows += rows
            query_uses += rows * tiles
            key_rows += min(align_up(len(section), l1), group.widths[-1] - section.start)
            key_uses += len(section)
            # Quantized Vec1 retains S1 weights through all S2 panels.
            # The vector K-scale cache prefetches 16 panels on each
            # participating subcore. MX scales instead follow K into L1.
            weight_rows += rows if quantized else rows * tiles
            if quantized and spec.query_dtype not in _A5_MX_TYPES:
                scale_load = align_up(len(section), _A5_QLI_K_SCALE_PANELS * panel)
                key_scale_rows += min(2, rows) * min(scale_load, group.widths[-1] - section.start)
            cells += align_up(rows * heads, _CUBE_ROW_ALIGNMENT) * (full * panel + align_up(tail, _CUBE_ROW_ALIGNMENT))
            fix_n = _qli_fixpipe_columns(tail) if quantized else align_up(tail, _FIXPIPE_N_ALIGNMENT)
            fix_cells += rows * heads * (full * panel + fix_n)
            store = rows * tiles * panel * slot
            stores += store
            peak_per_owner[owner] = max(peak_per_owner.get(owner, 0), store)
            for idx, width in enumerate(group.widths):
                valid = max(0, min(width, section.stop) - section.start)
                lane = _PAIRED_AIV_PER_AIC * owner + (idx >= split_row)
                lane_pairs[lane] = lane_pairs.get(lane, 0) + valid
                # Short rows return identity indices and fill missing slots.
                # A split still has to export its partial values for merging.
                if valid and (split or spec.return_values or valid >= spec.topk_items):
                    loads += valid * slot
                if v2:
                    topk_ops += _radix_topk_ops(valid, spec.topk_items, trunk, radix_passes=passes)
    return _Arch35Traffic(
        query_rows, query_uses, key_rows, key_scale_rows, key_uses, weight_rows, cells, fix_cells,
        stores, loads, sum(peak_per_owner.values()), topk_ops,
        max(lane_pairs.values(), default=0), max(owner_tiles.values(), default=0),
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
    quantized = v2 and precision not in {"bf16", "fp16"}
    width, heads, rows = spec.index_dim, spec.index_heads, spec.query_tokens
    score_port = next((p for p in op.output_ports if p.port_name in _SCORE_PORT_NAMES), None)
    values = (_bytes(rows, spec.topk_items, score_port.dtype if score_port is not None else "fp32")
              if spec.return_values or score_port is not None else 0)
    output = _bytes(rows, spec.topk_items, spec.output_dtype) + values
    # Entirely empty S1 groups do not issue a matrix tile. The selector
    # still writes a complete sentinel row for each of their queries.
    empty = rows - sum(len(group.widths) for group in schedule.groups)
    fills = empty * spec.topk_items
    store = LeafStageSpec(
        "store_index_output", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", fills),) if fills else ()),
        hbm_accesses=_index_output(op, die, sector, output, fused=True, value_bytes=values),
        placement=(PipePlacement("mte3", aiv[:rows]), *(
            (PipePlacement("aiv", aiv[:empty]),) if fills else ()
        )),
        caps=_aiv_copy_caps(hw, arch, "write", min(rows, len(aiv))),
    )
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
    page_bytes = scan.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    inputs = (
        *_access(die, "read", query_bytes, sector, cube=True, hit=query_hit,
                 operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
        *_access(die, "read", key_bytes, sector, cube=True, aligned_bytes=aligned_keys, hit=key_hit,
                 operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
        *_access(die, "read", weights, sector, hit=weight_hit,
                 operand_port=_operand_port(op.input_ports, "weights", "w", "head_weights", "index_weights")),
        *_access(die, "read", page_bytes, sector, operand_port=_operand_port(op.input_ports, "block_table", "page_table")),
        *_access(die, "read", q_scales, sector, cube=mx, hit=q_scale_hit,
                 operand_port=_operand_port(op.input_ports, "q_descale", "query_scale", "q_scale")),
        *_access(die, "read", k_scales, sector, cube=mx, hit=k_scale_hit,
                 operand_port=_operand_port(op.input_ports, "k_descale", "key_scale", "k_scale")),
    )
    score_store = _access(die, "write", traffic.score_store, sector, hit=traffic.score_store if score_hot else 0)
    score_load = _access(die, "read", traffic.score_load, sector, hit=traffic.score_load if score_hot else 0)
    merge = _ld_work(op, spec, hw, arch, schedule, v2=v2, available=capacity - live)
    # MX scales are loaded by Load2DMX with the corresponding L1 operand.
    mte1 = traffic.query_uses * (query_row + (q_scale if mx else 0)) + traffic.key_uses * (key_row + (k_scale if mx else 0))
    bytes_per_qk = _QLI_SCORE_BYTES if precision in _A5_MX_PACKED else _ACC_BYTES
    k_tile = _INT8_CUBE_K_ALIGNMENT * (2 if precision in _A5_MX_PACKED else 1) if quantized else _CUBE_ROW_ALIGNMENT
    cube = ((precision, 2 * traffic.issued_cells * align_up(width, k_tile)),)
    vector_ops = scan.pairs * (heads * (2 + spec.has_head_weights) - 1)
    if quantized and not mx and k_scale:
        vector_ops += scan.pairs * (heads + 1)
    placement = _score_placement(schedule)
    caps = _cube_read_caps(hw, len(schedule.aic))
    if spec.layout_key.startswith("PA_"):
        caps += _paged_gather_caps(hw, arch, key_row, len(schedule.aic))
    fix_rate = _primitive_rate(hw, "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    if fix_rate > 0:
        caps += (PipeCapTerm("fixpipe", fix_rate * len(schedule.aic) / MS_PER_SECOND),)
    caps += _aiv_alu_caps(hw, arch, len(schedule.aiv))
    stages: tuple[LeafStageSpec, ...]
    if v2:
        radix_passes = DSL_RADIX_PASSES if quantized else ARCH35_V1_RADIX_PASSES
        sort_ms = _sort_latency_ms(traffic.max_core_pairs * radix_passes, hw, arch, 1)
        fix_setup_ms = _primitive_rate(hw, "P03_fixpipe", "setup_ns") / NS_PER_MS
        mode4 = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns")
        paired = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns")
        cv_sync_ns = mode4.value if mode4.found else paired.value_or(0.0)
        flag_sync_ns = (
            hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0)
            + hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
        )
        panel_overhead_ms = traffic.max_owner_tiles * (fix_setup_ms + (cv_sync_ns + flag_sync_ns) / NS_PER_MS)
        score_select_ms = sort_ms + panel_overhead_ms + paired.value_or(0.0) / NS_PER_MS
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
    ), useful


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
    writes = tuple(access for amount in (pairs, descriptors)
                   for access in _access(die, "write", amount, sector, hit=amount if hot else 0))
    reads = tuple(replace(access, direction="read", copy_pipe="mte2_aiv") for access in writes)
    merges = sum(
        len(group.widths) * _arch22_merge_passes((retained,) * len(group.segments), retained)
        for group in split
    )
    _, vector = _index_cores(op, arch)
    owners = vector[:sum(len(g.widths) for g in split)]
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
    stages = (
        LeafStageSpec("scores_ready", stage_role=StageRole.SYNC,
                      latency_ms=barrier_ns.value / NS_PER_MS if barrier_ns.found else 0.0),
        LeafStageSpec(
            "merge_index_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", merges * _SORT_MERGE_FAN_IN),)),
            hbm_accesses=reads, placement=(PipePlacement("aiv", owners), PipePlacement("mte2_aiv", owners)),
            latency_ms=_sort_latency_ms(merges, hw, arch, len(owners)), latency_from_first_service=True,
        ),
    )
    return _LdWork(writes, stages, size, size if hot else 0)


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
    if spec.quant_v2_reduction.present:
        reduction = spec.quant_v2_reduction.value
        if reduction.active_query_rows != active_rows:
            raise ValueError("quant_indexer_active_rows_disagree_with_schedule")
    else:
        # CANN's two-stage Cube reduction expands the head weight across
        # one 16-row fractal after multiplying by the query descale.
        missing = tokens * spec.topk_items - sum(
            min(count, spec.topk_items) for group in schedule.groups for count in group.widths
        )
        compares = max(0, pairs - active_rows) if spec.topk_items == 1 else pairs * log2(spec.topk_items)
        reduction = QuantIndexerV2Reduction(
            _CUBE_ROW_ALIGNMENT, active_rows, _CUBE_ROW_ALIGNMENT + 1, compares, missing,
        )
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
    aic_panels: dict[int, int] = {}
    aiv_groups: dict[int, int] = {}
    lane_sort_passes: dict[int, int] = {}
    for group in schedule.groups:
        group_rows = len(group.widths)
        subcores = min(group_rows, _PAIRED_AIV_PER_AIC)
        split_row = _ceil_div(group_rows, subcores)
        for owner, segment in group.segments:
            aic_panels[owner] = aic_panels.get(owner, 0) + _ceil_div(len(segment), schedule.panel_rows)
            for subcore in range(subcores):
                lane_id = _PAIRED_AIV_PER_AIC * owner + subcore
                if lane_id in aiv_groups:
                    aiv_groups[lane_id] += 1
                else:
                    aiv_groups[lane_id] = 1
            for idx, group_width in enumerate(group.widths):
                valid = max(0, min(group_width, segment.stop) - segment.start)
                if valid:
                    lane_id = _PAIRED_AIV_PER_AIC * owner + (idx >= split_row)
                    sort_passes = _running_sort_passes(valid, schedule.panel_rows, spec.topk_items)
                    if lane_id in lane_sort_passes:
                        lane_sort_passes[lane_id] += sort_passes
                    else:
                        lane_sort_passes[lane_id] = sort_passes
    max_aic_panels = max(aic_panels.values(), default=1)
    max_aiv_groups = max(aiv_groups.values(), default=1)
    max_lane_sort_passes = max(lane_sort_passes.values(), default=0)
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
