# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed Lightning Indexer, DCP index remap, and index cache execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import (
    CANN_ATTENTION_MLA_TEMPLATES,
    CANN_NORM_QUANT_VEC_TEMPLATES,
    FLA_NPU_TORCH_NPU_TEMPLATES,
)
from mindie_agent.contracts.abi_registry import (
    symbols as cann_symbols,
)
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import (
    PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
    SCATTER_PA_KV_CACHE,
)
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CoreType,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    SparseIndexerKernelSpec,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, align_up, dtype_bytes
from mindie_agent.sim.schema.operators import operator_choice

HOST_BUFFER_POOLS: Final = 3
_HOST_ALIGNMENT_SLAB_BYTES: Final = 2 * 1024 ** 2


def sparse_kv_host_capacity_bytes(dram_pool_bytes: int, offload_layer_count: int) -> int:
    """Return allocatable MemFabric DRAM after reserving aligned host buffer pools."""
    reserve = offload_layer_count * HOST_BUFFER_POOLS * _HOST_ALIGNMENT_SLAB_BYTES
    return max(0, dram_pool_bytes - reserve)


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
ARCH22_K_PANEL_ROWS = 256  # lightning_indexer_service_cube_arch22.h:43


def _arch35_trunk_len(topk_items: int) -> int:
    # lightning_indexer_service_vector_arch35.h:200-202
    if topk_items > ARCH35_V1_TOPK_7K:
        return ARCH35_V1_TRUNK_LEN_2K
    if topk_items > ARCH35_V1_TOPK_5K:
        return ARCH35_V1_TRUNK_LEN_4K
    return ARCH35_V1_TRUNK_LEN


LIGHTNING_ABI = cann_symbols.LightningIndexer
QLI_V2_ABI = cann_symbols.QuantLightningIndexerV2
ARCH22_TOPK_LIMIT = 2048
SLOT_INDEX_BYTES = 8


# Upstream CANN 9.3 scatter_pa_kv_cache_normal_fully_load.h:229-241 (Arch35) &
# scatter_pa_kv_cache_normal.h:102-128 (Arch22): per-row CopyOut scalar slot
# decode (GetValue + bounds + int64 div/mod + stride) + MTE3 DataCopyPad issue;
# Arch22 additionally pays blocking GM slot GetValue + unpipelined MTE2<->MTE3
# row turnaround in ProcessFullyLoad/Process (units: P12 intracore flag).
SCATTER_COPYOUT_SLOT_ISSUE_FLAGS_PER_ROW_PLANE = 13
ARCH22_UNPIPELINED_ROW_TURN_FLAGS = 128
_ONLINE_TOPK = "indexer_online_ub_topk"
_CSA2 = "csa2_indexer_epilogue_fusion"
_SHARDED = "sfa_dcp_sharded_indexer"
_INDEX_PREPARATION_IDS = frozenset(
    alias
    for template in DEFAULT_ABI_REGISTRY.all_templates()
    if template.abi_id in {"SparseFlashMlaMetadata", "KeyPool"}
    for alias in template.aliases
    if alias.endswith(template.abi_id)
) | {
    "_prepare_nonempty_keypool_inputs_kernel", "_pack_indices_kernel", "_prepare_local_sort_inputs",
    "_pack_candidates", "_pack_sorted_candidates", "_merge_owner_prefix", "_merge_candidates",
    "_update_decode", "_update_prefill", "_update_verify", "_write_mxfp4_indexer_cache_kernel",
}
_FUSED_TOPK_INDEXER_IDS = frozenset(
    template.abi_id for template in CANN_ATTENTION_MLA_TEMPLATES
    if template.abi_id.endswith(("InnerLightningIndexerV2", "InnerQuantLightningIndexer"))
) | frozenset({
    LIGHTNING_ABI, QLI_V2_ABI, "bf16_lightning_indexer_v2", "VllmAscendQuantLightningIndexerV2",
})
_POOL_KEY_INDEXER_IDS = frozenset(
    alias
    for template in DEFAULT_ABI_REGISTRY.all_templates()
    if template.abi_id == "PoolKeyIndexer"
    for alias in template.aliases
)
_SCORE_IDS = _FUSED_TOPK_INDEXER_IDS | _POOL_KEY_INDEXER_IDS | {
    "lightning_indexer", "index_scores", "MsaIndexScore", "IndexerRegionScore",
    "npu_indexer_region_score", PACKAGED_QUANT_LIGHTNING_INDEXER,
    PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER,
}
_PAGED_KV_STORE_IDS = frozenset(
    template.abi_id for template in FLA_NPU_TORCH_NPU_TEMPLATES
    if template.family == "cache_store" and template.ecosystem == "torch_npu"
) | {SCATTER_PA_KV_CACHE, cann_symbols.ScatterPaKvCache, "ScatterPaCache"}
_CACHE_WRITER_IDS = frozenset(
    template.abi_id for template in CANN_NORM_QUANT_VEC_TEMPLATES
    if {"IndexerQuantCache", "KvCompressEpilog"}.intersection(template.aliases)
) | {"cann_indexer_quant_cache_c8", "_cache_update_kernel"} | _PAGED_KV_STORE_IDS
_CACHE_EXCHANGE_ID = "OffloadKVExchangeKernel"
_REMAP_ID = "_remap_sort"
_ACC_BYTES = 4
_QLI_SCORE_BYTES = 2
_INDEX_BYTES = 4
_REMAP_OPS_PER_INDEX = 10
_SORT32_WIDTH = 32
_SORT_MERGE_FAN_IN = 4
_MERGE_BUFFERS = 2
_MS_PER_SECOND = 1000
_NS_PER_MS = 1_000_000
_FLOPS_PER_TERAFLOP = 1_000_000_000_000
_CUBE_ROW_ALIGNMENT = 16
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


def _ceil_div(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _bytes(rows: int, width: int, dtype: str) -> int:
    return rows * ceil(width * dtype_bytes(dtype))


_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)


def _precision(dtype: str) -> ComputePrecision:
    aliases = {"fp8": "fp8_e4m3", "w8a8": "int8", "float16": "fp16", "bfloat16": "bf16", "mx_fp4": "mxfp4"}
    return operator_choice(aliases.get(dtype, dtype), _PRECISIONS)


def _floor_prefix(end: int, divisor: int) -> int:
    """Sum floor(i / divisor) for 0 <= i < end."""
    blocks, tail = divmod(end, divisor)
    return blocks * (blocks - 1) // 2 * divisor + blocks * tail


def _visibility_sum(start: int, end: int, divisor: int, limit: int) -> int:
    """Sum clipped causal visibility without walking the query tokens."""
    saturation = limit * divisor
    lo, hi = min(start, saturation), min(end, saturation)
    return _floor_prefix(hi, divisor) - _floor_prefix(lo, divisor) + (end - hi - start + lo) * limit


@dataclass(frozen=True, slots=True)
class _Scan:
    pairs: int
    issued_rows: int
    candidates: int
    largest: int
    key_bytes: int
    aligned_key_bytes: int
    reused_key_bytes: int
    page_entries: int
    sort_wave_passes: int
    spans: tuple[tuple[int, int], ...]


def _sort32_element_passes(width: int) -> int:
    runs = _ceil_div(width, _SORT32_WIDTH)
    padded = runs * _SORT32_WIDTH
    passes = tails = 0
    while runs > 1:
        full, tail = divmod(runs, _SORT_MERGE_FAN_IN)
        tails += bool(tail)
        runs = full + bool(tail)
        passes += 1
    # The running merge reads the final ping-pong destination directly.
    return padded * (1 + passes) + tails * _SORT32_WIDTH


def _running_sort_passes(width: int, tile: int, topk: int) -> int:
    full, tail = divmod(width, tile)
    passes = full * _sort32_element_passes(tile) + _sort32_element_passes(tail)
    # One streaming merge consumes the retained prefix and the next sorted run.
    updates = max(0, full - 1)
    growing = min(updates, topk // tile)
    passes += growing * (growing + 1) // 2 * tile + (updates - growing) * topk + updates * tile
    if full and tail:
        passes += min(topk, full * tile) + align_up(tail, _SORT32_WIDTH)
    return passes


def _scan(spec: SparseIndexerKernelSpec, sharded: bool, l2_bytes: int, key_row: int,
          sector: int, aiv_count: int, sort_tile: int) -> _Scan:
    if spec.request_spans:
        spans = spec.request_spans
    else:
        base, extra = divmod(spec.query_tokens, spec.batch_size)
        context = spec.scanned_rows * spec.compress_ratio + spec.residual_tokens
        spans = tuple((base + (request < extra), context) for request in range(spec.batch_size))
    if sum(queries for queries, _ in spans) != spec.query_tokens:
        raise ValueError("sparse_indexer_query_span_mismatch")
    # MSA emits block maxima. Lightning selects individual cache rows.
    block = spec.block_size if spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX.value else 1
    compression = spec.compress_ratio
    pairs = issued = candidates = largest = keys = aligned_keys = reused = pages = 0
    wave_passes = wave_width = retained_rows = 0
    free_lanes = aiv_count
    paged = spec.layout_key.startswith("PA_")
    page_bytes = spec.page_size * key_row
    aligned_page_bytes = align_up(page_bytes, sector)

    def aligned_extent(rows: int) -> int:
        if paged:
            full, tail = divmod(rows, spec.page_size)
            return full * aligned_page_bytes + align_up(tail * key_row, sector)
        return align_up(rows * key_row, sector)

    for queries, context in spans:
        rows = min(spec.scanned_rows, max(0, context) // compression)
        if not queries or not rows:
            continue
        padded_rows = _ceil_div(rows, 16)
        blocks = _ceil_div(rows, block)
        if spec.causal:
            start = max(1, context - queries + 1)
            end = context + 1
            pairs += _visibility_sum(start, end, compression, rows)
            shift = compression * 15
            issued += _visibility_sum(start + shift, end + shift, compression * 16, padded_rows) * 16
            shift = compression * (block - 1)
            candidates += _visibility_sum(start + shift, end + shift, compression * block, blocks)
        else:
            pairs += queries * rows
            issued += queries * padded_rows * 16
            candidates += queries * blocks
        keys += rows * key_row
        extent = aligned_extent(rows)
        aligned_keys += extent
        pages += _ceil_div(rows, spec.page_size)
        if spec.shared_prefix and not sharded:
            reused += aligned_extent(min(retained_rows, rows))
            retained_rows = max(retained_rows, rows) if extent <= l2_bytes else 0
        largest = max(largest, rows)

        # Each row's selection runs on one AIV. A wave drains when its
        # widest row is done, including a partially filled final wave.
        if not sort_tile:
            continue
        if spec.causal:
            first = max(0, queries - context + compression - 1)
            queries -= min(first, queries)
        completed, tail = divmod(queries + aiv_count - free_lanes, aiv_count)
        if completed and spec.causal:
            for wave in range(completed):
                last_position = context - queries + free_lanes + wave * aiv_count
                width = _ceil_div(min(rows, last_position // compression), block)
                wave_passes += _running_sort_passes(max(width, wave_width), sort_tile, spec.topk_items)
                wave_width = 0
        elif completed:
            wave_passes += (_running_sort_passes(max(blocks, wave_width), sort_tile, spec.topk_items)
                            + (completed - 1) * _running_sort_passes(blocks, sort_tile, spec.topk_items))
            wave_width = 0
        if tail:
            wave_width = max(wave_width, blocks)
        free_lanes = aiv_count - tail

    if wave_width:
        wave_passes += _running_sort_passes(wave_width, sort_tile, spec.topk_items)
    return _Scan(pairs, issued, candidates, largest, keys, aligned_keys, reused, pages, wave_passes, spans)


def _l2_residency_bytes(arch: DieMicroarchSpec) -> int:
    # An admitted hit needs an independently schedulable L2 service pipe.
    if any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s):
        arch.chip_pipe_rate("l2")
        return int(arch.l2_bytes * arch.l2_effective_fraction)
    return 0


def _qli_fixpipe_columns(rows: int) -> int:
    columns = align_up(rows, _FIXPIPE_N_ALIGNMENT)
    # Each ND block occupies one 256-byte bank in N; above one bank, issue two 64-column ND blocks.
    return columns if columns * _ACC_BYTES <= _QLI_FIXPIPE_BANK_BYTES else _QLI_TILE_ROWS


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _access(die: int, direction: Literal["read", "write"], size: int, sector: int, *,
            hit: int = 0, cube: bool = False, aligned_bytes: int | None = None,
            operand_port: Slot[PortName] = EMPTY_SLOT) -> tuple[DirectionalHbmAccess, ...]:
    if not size:
        return ()
    pipe: PipeName = "mte3" if direction == "write" else "mte2_aic" if cube else "mte2_aiv"
    aligned = size if aligned_bytes is None else aligned_bytes
    return (DirectionalHbmAccess(die, direction, size, aligned, hit, aligned - hit, sector, aligned - hit, pipe,
                                 operand_port=operand_port),)


def _input_metadata(
    op: PhysicalKernelOp, die: int, sector: int, weights: int, pages: int,
) -> tuple[DirectionalHbmAccess, ...]:
    ports = op.input_ports
    sizes: dict[Slot[PortName], int] = {}
    for size, port in (
        (weights, _operand_port(ports, "weights", "head_weights", "index_weights")),
        (pages, _operand_port(ports, "block_table", "page_table")),
        # Inline scales are sideband storage outside the payload's address range.
        (sum(port.scale_bytes for port in ports if not port.onchip_ub_resident), EMPTY_SLOT),
    ):
        sizes[port] = sizes.get(port, 0) + size
    return tuple(access for port, size in sizes.items()
                 for access in _access(die, "read", size, sector, operand_port=port))


def _index_output(
    op: PhysicalKernelOp, die: int, sector: int, output: int, *, fused: bool, value_bytes: int = 0,
) -> tuple[DirectionalHbmAccess, ...]:
    ports = op.output_ports
    scores = _operand_port(ports, "candidate_scores", "sparse_values", "values", "scores")
    if not fused:
        port = scores if scores.present else _operand_port(ports, "output", "out")
        return _access(die, "write", output, sector, operand_port=port)
    indices = _operand_port(ports, "sparse_indices", "indices", "topk_indices", "output", "out")
    if value_bytes and (indices.present or scores.present):
        return (*_access(die, "write", output - value_bytes, sector, operand_port=indices),
                *_access(die, "write", value_bytes, sector, operand_port=scores))
    return _access(die, "write", output, sector, operand_port=indices)


def _sort(stage_id: str, items: int, width: int, independent_rows: int,
          hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, *, bitonic: bool = False,
          wave_passes: int | None = None) -> LeafStageSpec:
    levels = (max(1, width) - 1).bit_length()
    if bitonic:
        comparisons = (items // max(1, width)) * (1 << levels) * levels * (levels + 1) // 4
    else:
        # Sort32 generates runs; each merge level selects from four run heads.
        sort_levels = _SORT32_WIDTH.bit_length() - 1
        merge_levels = _SORT_MERGE_FAN_IN.bit_length() - 1
        comparisons = items * (sort_levels * (sort_levels + 1) // 2
                               + (_SORT_MERGE_FAN_IN - 1)
                               * _ceil_div(max(0, levels - sort_levels), merge_levels))
    band = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv")
    latency = 0.0
    if items and band.found and band.value:
        rate = band.value
        if wave_passes is None:
            active = min(arch.aiv_count, independent_rows)
            latency = items * _MS_PER_SECOND / arch.resolve_chip_rate(rate, "per_aiv", active_units=Slot.of(active) if active is not None else Slot())
        else:
            latency = wave_passes * _MS_PER_SECOND / rate
    return LeafStageSpec(stage_id, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", comparisons),)),
                         latency_ms=latency, latency_from_first_service=True)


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
    group_queries = ARCH35_V1_S1_BASE_SMALL if spec.topk_items > ARCH22_TOPK_LIMIT else ARCH35_V1_S1_BASE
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
    if spec.topk_items <= ARCH22_TOPK_LIMIT:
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
    topk_ms = max(lane_ops) * _MS_PER_SECOND / vector_rate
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
    key_ms = tile * key_row * _MS_PER_SECOND / arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(1))
    cube_ms = 2 * m * align_up(tile, _CUBE_ROW_ALIGNMENT) * _MS_PER_SECOND * spec.index_dim / cube_rate
    fix_ms = m * align_up(tile, _FIXPIPE_N_ALIGNMENT) * _ACC_BYTES * _MS_PER_SECOND / arch.chip_pipe_rate(
        "fixpipe", active_units=Slot.of(1),
    )
    sync_bands: tuple[tuple[PrimitiveId, str], ...] = (
        ("P13_crosscore_sync", "mode4_intra_block_ns"),
        ("P12_intracore_flag", "flag_mte2_v_ns"),
        ("P12_intracore_flag", "flag_v_mte3_ns"),
    )
    sync_ns = sum(hw.primitive_band(primitive, band).value_or(0.0) for primitive, band in sync_bands)
    vec_ms = per_aiv * score_instructions * _MS_PER_SECOND / issue_rate + sync_ns / _NS_PER_MS
    # The cube loads the query once. The triply buffered key path and the
    # ping-pong score slots overlap different S2 panels in steady state.
    query_ms = len(widths) * heads * query_row * _MS_PER_SECOND / arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(1))
    score_ms = query_ms + key_ms + cube_ms + fix_ms + vec_ms
    score_ms += (n_tiles - 1) * max(key_ms, cube_ms, fix_ms, vec_ms)
    return _QueryGroupWork(score_ms, topk_ms, sum(lane_ops), len(widths) * n_tiles * tile * _ACC_BYTES)


def _arch35_groups(scan: _Scan, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
                   arch: DieMicroarchSpec, query_row: int, key_row: int) -> _QueryGroupWork:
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
    base, extra = divmod(len(groups), arch.aic_count)
    score_ms = topk_ms = 0.0
    offset = 0
    for owner in range(min(len(groups), arch.aic_count)):
        count = base + (owner < extra)
        owned = groups[offset:offset + count]
        score_ms = max(score_ms, sum(group.score_ms for group in owned))
        topk_ms = max(topk_ms, sum(group.topk_ms for group in owned))
        offset += count
    return _QueryGroupWork(score_ms, topk_ms, sum(group.topk_ops for group in groups),
                           sum(group.score_bytes for group in groups))


def _quant_prefill_score(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, arch: DieMicroarchSpec, scan: _Scan,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Arch35 QLI v2 streams four-query groups through the paired Cube/AIV pipeline."""
    s1, s2 = ARCH35_V1_S1_BASE, ARCH35_V1_TILE_ROWS
    trunk = QLI_TRUNKS_BY_TOPK[0][1]
    query_row = _bytes(1, spec.index_dim * spec.index_heads, spec.query_dtype)
    key_row = _bytes(1, spec.index_dim, spec.cache_dtype)
    key_rows = issued_pairs = cube_cells = fixpipe_cells = topk_ops = query_refills = 0
    for queries, context in scan.spans:
        rows = min(context, spec.scanned_rows)
        for start in range(0, queries, s1):
            stop = min(start + s1, queries)
            visible = min(rows, max(0, context - queries + stop))
            full, tail = divmod(visible, s2)
            tiles = full + bool(tail)
            group = stop - start
            key_rows += visible
            issued_pairs += group * tiles * s2
            cube_cells += group * (full * s2 + align_up(tail, _CUBE_ROW_ALIGNMENT))
            fixpipe_cells += group * (full * s2 + _qli_fixpipe_columns(tail))
            query_refills += group * tiles
            for position in range(start, stop):
                width = min(rows, max(0, context - queries + position + 1))
                topk_ops += _radix_topk_ops(width, spec.topk_items, trunk, radix_passes=DSL_RADIX_PASSES)

    # The accumulator is int32 until Vec1 applies the scales and writes a
    # uint16 sortable key. Each Cube reuses its score workspace for the next S1 group.
    score_bytes = issued_pairs * _QLI_SCORE_BYTES
    workspace = arch.aic_count * s1 * align_up(scan.largest, s2) * _QLI_SCORE_BYTES
    key_bytes = key_rows * key_row
    live_bytes = workspace + scan.key_bytes + arch.aic_count * s1 * query_row
    resident = live_bytes <= _l2_residency_bytes(arch)
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    key_aligned = align_up(key_bytes, sector)
    key_hit = max(0, key_aligned - scan.aligned_key_bytes) if resident else 0
    score_hit = score_bytes if resident else 0
    scores = issued_pairs * spec.index_heads
    output = _bytes(spec.query_tokens, spec.topk_items, spec.output_dtype)
    weights = _bytes(spec.query_tokens, spec.index_heads, spec.head_weight_dtype)
    pages = scan.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    q_port = _operand_port(op.input_ports, "query", "q", "index_q")
    k_port = _operand_port(op.input_ports, "key", "k", "cache", "index_k")
    cube_ops = 2 * cube_cells * spec.index_heads * align_up(spec.index_dim, _INT8_CUBE_K_ALIGNMENT)
    # Vec1 and TopK share AIV issue, while C1 overlaps them via the two accumulator slots.
    stages = (
        LeafStageSpec(
            "quant_score_select",
            ResourceWorkTerms(
                aic_flops=(("int8", cube_ops),),
                aiv_ops_by_dtype=(("fp32", scores * (2 + spec.has_head_weights) + topk_ops),),
                mte1_bytes=query_refills * query_row + key_bytes,
                fixpipe_bytes=fixpipe_cells * spec.index_heads * _ACC_BYTES,
            ),
            hbm_accesses=(
                *_access(die, "read", spec.query_tokens * query_row, sector, cube=True, operand_port=q_port),
                *_access(die, "read", key_bytes, sector, cube=True, aligned_bytes=key_aligned, hit=key_hit,
                         operand_port=k_port),
                *_input_metadata(op, die, sector, weights, pages),
                *_access(die, "write", score_bytes, sector, hit=score_hit),
                *_access(die, "read", score_bytes, sector, hit=score_hit),
            ),
        ),
        LeafStageSpec("store_index_output", hbm_accesses=_index_output(op, die, sector, output, fused=True)),
    )
    useful: tuple[tuple[ComputePrecision, float], ...] = (("int8", 2 * scan.pairs * spec.index_heads * spec.index_dim),)
    return stages, MemoryFootprintDelta(
        workspace_peak_bytes=workspace, l2_working_set_bytes=live_bytes if resident else 0,
    ), useful


def _score(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta,
                                            tuple[tuple[ComputePrecision, float], ...]]:
    flags = op.abi_binding.active_feature_flags
    die = op.occurrence_key[2]
    sector = arch.l2_sector_bytes
    precision = _precision(spec.query_dtype)
    query_row = _bytes(1, spec.index_dim, spec.query_dtype)
    key_row = _bytes(1, spec.index_dim, spec.cache_dtype)
    implementation = op.abi_binding.implementation_id
    msa = spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX.value
    fused = (spec.fused_topk or spec.variant == "lightning_indexer_fused_topk"
             or (spec.topk_items > 0 and implementation in _FUSED_TOPK_INDEXER_IDS and not msa))
    quant_prefill = (
        hw.soc_arch == "A5" and implementation == QLI_V2_ABI and arch.has_l0c_to_ub and fused
        and spec.query_dtype == spec.cache_dtype == "int8" and spec.causal and spec.compress_ratio == 1
        and 0 < spec.topk_items <= ARCH22_TOPK_LIMIT and not spec.return_values and _SHARDED not in flags
        and spec.index_heads % _CUBE_ROW_ALIGNMENT == 0
    )
    native = fused and not msa and spec.topk_items > 0 and implementation == LIGHTNING_ABI and arch.has_l0c_to_ub
    sort_tile = 0
    if fused and not (native or quant_prefill):
        pair_bytes = _ACC_BYTES + _INDEX_BYTES
        retained_bytes = align_up(spec.topk_items, _SORT32_WIDTH) * pair_bytes
        tile_capacity = (arch.ub_bytes // _MERGE_BUFFERS - retained_bytes) // pair_bytes
        ub_tile = tile_capacity // _SORT32_WIDTH * _SORT32_WIDTH
        if ub_tile < _SORT32_WIDTH:
            raise ValueError("sparse_indexer_topk_ub_capacity")
        sort_tile = min(ub_tile, spec.s2_tile_size or ub_tile)
    l2_bytes = _l2_residency_bytes(arch)
    scan = _scan(spec, _SHARDED in flags, l2_bytes, key_row, sector, arch.aiv_count, sort_tile)
    if quant_prefill:
        return _quant_prefill_score(op, spec, arch, scan)
    heads = spec.index_heads
    head_tiles = align_up(heads, 16)
    k_tile = 64 if precision in {"mxfp4", "fp4_e2m1", "int4"} else 32 if query_row == spec.index_dim else 16
    k_elements = align_up(spec.index_dim, k_tile)
    useful = ((precision, 2 * scan.pairs * heads * spec.index_dim),) if scan.pairs else ()
    cube = ((precision, 2 * scan.issued_rows * head_tiles * k_elements),) if scan.issued_rows else ()
    query = spec.query_tokens * heads * query_row
    key = scan.key_bytes
    reused = scan.reused_key_bytes
    weights = _bytes(spec.query_tokens * heads, 1, spec.head_weight_dtype) if spec.has_head_weights else 0
    scales = sum(port.scale_bytes for port in op.input_ports if not port.onchip_ub_resident)
    port_work = scan.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    scores = scan.pairs * heads
    fixpipe = scan.pairs * heads * _ACC_BYTES
    reduction = scores - scan.pairs
    if not msa:
        reduction += scores * (1 + spec.has_head_weights)
        if scales:
            reduction += scan.pairs
    reduction += scan.pairs - scan.candidates + scan.candidates * spec.has_mask3_sort
    online = fused and _ONLINE_TOPK in flags
    score_row = scan.candidates * _ACC_BYTES
    groups = _arch35_groups(scan, spec, hw, arch, query_row, key_row) if native else None
    spill = (groups.score_bytes if groups is not None else score_row) if fused and not online else 0
    value_bytes = spec.query_tokens * spec.topk_items * _ACC_BYTES if fused and spec.return_values else 0
    if fused:
        output = _bytes(spec.query_tokens, spec.topk_items, spec.output_dtype)
        output += value_bytes
    else:
        output = score_row
    inputs = (
        *_access(die, "read", query, sector, cube=True,
                 operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
        *_access(die, "read", key, sector, hit=reused, cube=True, aligned_bytes=scan.aligned_key_bytes,
                 operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
        *_input_metadata(op, die, sector, weights, port_work),
    )
    gm_handoff = 0 if arch.has_l0c_to_ub else fixpipe
    score_hit = 0
    stages: list[LeafStageSpec]
    if groups is not None:
        score_hit = spill if spill + weights <= l2_bytes else 0
        stages = [
            LeafStageSpec("scan_score_tiles", ResourceWorkTerms(
                aic_flops=cube, mte1_bytes=query + key, fixpipe_bytes=fixpipe,
                aiv_ops_by_dtype=(("fp32", reduction),),
            ), hbm_accesses=inputs + _access(die, "write", spill, sector, hit=score_hit),
                latency_ms=groups.score_ms, latency_from_first_service=True),
            LeafStageSpec("load_scores", hbm_accesses=_access(die, "read", spill, sector, hit=score_hit)),
            LeafStageSpec("select_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", groups.topk_ops),)),
                          latency_ms=groups.topk_ms, latency_from_first_service=True),
        ]
    else:
        fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
        fix_caps: tuple[PipeCapTerm, ...] = ()
        if fixpipe and fix_rate.found:
            tile_owners = _ceil_div(scan.largest, spec.s2_tile_size or ARCH22_K_PANEL_ROWS)
            active_aic = min(arch.aic_count, spec.query_tokens * max(1, tile_owners))
            chip_rate = arch.resolve_chip_rate(fix_rate.value, "per_aic", active_units=Slot.of(active_aic) if active_aic is not None else Slot())
            fix_caps = (PipeCapTerm("fixpipe", chip_rate / _MS_PER_SECOND, rate_scope="chip_total"),)
        stages = [
            LeafStageSpec("load_index_inputs", hbm_accesses=inputs),
            LeafStageSpec("score_qk", ResourceWorkTerms(aic_flops=cube, mte1_bytes=query + key)),
            LeafStageSpec("score_handoff", ResourceWorkTerms(fixpipe_bytes=fixpipe), caps=fix_caps,
                          hbm_accesses=_access(die, "write", gm_handoff, sector)),
            LeafStageSpec("reduce_scores", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", reduction),)),
                          hbm_accesses=_access(die, "read", gm_handoff, sector)),
        ]
        if fused:
            sort_width = min(sort_tile, _ceil_div(scan.largest, spec.block_size) if msa else scan.largest)
            stages += (
                LeafStageSpec("materialize_scores", hbm_accesses=_access(die, "write", spill, sector)),
                LeafStageSpec("load_scores", hbm_accesses=_access(die, "read", spill, sector)),
                _sort("select_topk", scan.candidates, sort_width, spec.query_tokens, hw, arch,
                      wave_passes=scan.sort_wave_passes),
            )
    stages.append(LeafStageSpec("store_index_output", hbm_accesses=_index_output(
        op, die, sector, output, fused=fused, value_bytes=value_bytes,
    )))
    return tuple(stages), MemoryFootprintDelta(workspace_peak_bytes=gm_handoff + spill,
                                               l2_working_set_bytes=scan.aligned_key_bytes - reused + score_hit), useful


def _remap(op: PhysicalKernelOp, spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[LeafStageSpec, ...]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    indices = spec.rows * spec.width
    load = _bytes(spec.rows, spec.width, spec.input_dtype)
    store = _bytes(spec.rows, spec.width, spec.output_dtype)
    global_indices = _operand_port(op.input_ports, "global_indices", "sparse_indices", "indices", "topk_indices")
    local_indices = _operand_port(op.output_ports, "local_indices", "sparse_indices", "indices", "output")
    # Owner, local slot, validity and original-position compaction are rank-local.
    return (
        LeafStageSpec("load_global_indices", hbm_accesses=_access(die, "read", load, sector, operand_port=global_indices)),
        LeafStageSpec("remap_index_owners", ResourceWorkTerms(aiv_ops_by_dtype=(("int8", _REMAP_OPS_PER_INDEX * indices),))),
        _sort("stable_position_sort", indices, spec.width, spec.rows, hw, arch, bitonic=True),
        LeafStageSpec("store_local_indices", hbm_accesses=_access(die, "write", store, sector, operand_port=local_indices)),
    )


# Approximate the fixed part of the sealed P01 cold small-copy ramp after
# first issue. Steady-state bytes are serviced separately by the copy pipes.
_SCATTER_COLD_ENTRY_CYCLES = 2100
_SCATTER_KV_PLANES = 2


def _cache(op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    single_plane = op.abi_binding.implementation_id == "ScatterPaCache"
    if single_plane and (spec.tokens < 0 or (spec.tokens and spec.row_bytes <= 0)):
        raise ValueError("scatter_pa_cache_invalid_row_geometry")
    output = spec.tokens * (spec.row_bytes + spec.scale_bytes_per_token)
    l2_limit = _l2_residency_bytes(arch)
    if spec.transfer.present:
        transfer = spec.transfer.value
        if not op.hccl_group.present or not hw.fabric.present:
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        group = op.hccl_group.value
        if group.fabric_tier == "infer":
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        lookup = hw.fabric.value.tier(group.fabric_tier)
        if not lookup.found:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        tier = lookup.value
        wire = transfer.wire_bytes
        source_port = _operand_port(op.input_ports, transfer.state_plane, "kv_cache", "cache")
        target_port = _operand_port(op.output_ports, transfer.state_plane, "kv_cache", "cache")
        read = (_access(die, "read", wire, sector, operand_port=source_port)
                if die in transfer.src_ranks and transfer.direction != "host_to_hbm" else ())
        write = (_access(die, "write", wire, sector, operand_port=target_port)
                 if die in transfer.dst_ranks and transfer.direction != "hbm_to_host" else ())
        return (
            LeafStageSpec("load_cache_transfer", hbm_accesses=read),
            LeafStageSpec("transfer_index_cache", ResourceWorkTerms(hccl_bytes=wire),
                          latency_ms=(tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us) / 1000,
                          caps=(PipeCapTerm("hccl", tier.service_bw_gbps * 1e6, rate_scope="chip_total"),)),
            LeafStageSpec("land_cache_transfer", hbm_accesses=write),
        ), MemoryFootprintDelta(workspace_peak_bytes=wire if write else 0)
    resident = spec.folded_with_prolog or (_CSA2 in op.abi_binding.active_feature_flags and
                                          any(port.onchip_ub_resident for port in op.input_ports))
    sources = tuple(
        (port.physical_bytes + port.scale_bytes, Slot.of(PortName(port.port_name))) for port in op.input_ports
        if (not single_plane or port.port_name not in {"cache", "kv_cache"})
        and (not port.onchip_ub_resident or not resident)
    )
    port_bytes = sum(size for size, _ in sources)
    source_bytes = port_bytes if op.input_ports else output if not resident else 0
    hit = min(output, l2_limit) if spec.dest_l2_resident else 0
    target_port = _operand_port(op.output_ports, spec.state_plane, "cache", "kv_cache", "index_cache", "key", "output")
    target = _access(die, "write", output, sector, hit=hit, operand_port=target_port)
    source = tuple(access for size, port in sources for access in _access(die, "read", size, sector, operand_port=port))
    if output and (single_plane or (spec.state_plane == "gqa_kv"
                                     and op.abi_binding.implementation_id in _PAGED_KV_STORE_IDS)):
        planes = 1 if single_plane else _SCATTER_KV_PLANES
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        cores = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        active = min(max(1, spec.tokens), len(cores))
        owners = cores[:active]
        # The graph can carry only the K dependency while the scatter reads both
        # source planes. Slot IDs may likewise be implicit in the ABI.
        slot_port = next((port for port in op.input_ports if port.port_name in {"slot_mapping", "slot_indices"}), None)
        slots = slot_port.physical_bytes if slot_port is not None else spec.tokens * SLOT_INDEX_BYTES
        source_dtype, cache_dtype = (
            "fp8_e4m3" if dtype == "fp8_e4m3fn" else dtype for dtype in (spec.source_dtype, spec.cache_dtype)
        )
        source_row = ceil(spec.row_bytes * dtype_bytes(source_dtype) / dtype_bytes(cache_dtype))
        if not resident:
            source_bytes = max(source_bytes, spec.tokens * (source_row + spec.scale_bytes_per_token)
                               + (slots if slot_port is not None else 0))
        if slot_port is None:
            source_bytes += slots

        reads = source + _access(die, "read", source_bytes - port_bytes, sector)
        if reads and spec.state_plane == "gqa_kv" and spec.variant == "scatter_pa_kv_cache":
            # The scatter model prices a cold CopyIn. Keep its transaction
            # rounding across the whole request when publishing separate ports.
            padding = align_up(source_bytes, arch.hbm_burst_granule_bytes) - source_bytes
            reads = (*(
                replace(access, l2_bypass=True) for access in reads[:-1]
            ), replace(reads[-1], l2_bypass=True, dram_service_bytes=reads[-1].dram_service_bytes + padding))

        # Each K/V row issues a separate CopyOut. P04 and the scattered HBM
        # surface bound the MTE3 and DRAM portions independently.
        slot_row_bytes = (spec.row_bytes + spec.scale_bytes_per_token) / planes
        scatter = hw.gather_cold_bw(slot_row_bytes, scatter=True)
        store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
        caps: tuple[PipeCapTerm, ...] = (
            (PipeCapTerm("mte3", store.value * active / _MS_PER_SECOND, rate_scope="chip_total"),) if store.found else ()
        )
        if scatter.found and output > hit:
            caps += (PipeCapTerm("hbm_w", scatter.value * active / (arch.aiv_count * _MS_PER_SECOND)),)

        # The first cold CopyIn and queue turnaround precede the steady-state
        # row loop. Extra Arch22 blocking slot read and MTE fences are charged
        # at entry. Scalar CopyOut issue repeats for each row on the busiest core.
        envelope = hw.dispatch_envelope
        dispatch = max(envelope.value.aiv_floor_ms(active), envelope.value.aiv_first_issue_ms) if envelope.present else 0.0
        cycle_ms = _MS_PER_SECOND / arch.nominal_clock_hz if arch.nominal_clock_hz else 0.0
        entry_ms = _SCATTER_COLD_ENTRY_CYCLES * cycle_ms
        flag_ms = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(cycle_ms * _NS_PER_MS) / _NS_PER_MS
        if not arch.simt_supported:
            entry_ms += ARCH22_UNPIPELINED_ROW_TURN_FLAGS * flag_ms
        row_ms = planes * SCATTER_COPYOUT_SLOT_ISSUE_FLAGS_PER_ROW_PLANE * flag_ms
        return (
            LeafStageSpec("load_index_cache_source", hbm_accesses=reads,
                          placement=(PipePlacement("mte2_aiv", owners),), latency_ms=dispatch + entry_ms),
            LeafStageSpec("store_index_cache", hbm_accesses=target,
                          placement=(PipePlacement("mte3", owners),), caps=caps,
                          latency_ms=_ceil_div(spec.tokens, active) * row_ms),
        ), MemoryFootprintDelta(l2_working_set_bytes=hit)
    return (
        LeafStageSpec("load_index_cache_source", hbm_accesses=source + _access(die, "read", source_bytes - port_bytes, sector)),
        LeafStageSpec("store_index_cache", hbm_accesses=target),
    ), MemoryFootprintDelta(l2_working_set_bytes=hit)


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
             stages: tuple[LeafStageSpec, ...], memory: MemoryFootprintDelta,
             useful: tuple[tuple[ComputePrecision, float], ...]) -> LeafExecutionProgram:
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    read = round(sum(access.dram_service_bytes for access in accesses if access.direction == "read"))
    write = round(sum(access.dram_service_bytes for access in accesses if access.direction == "write"))
    hits = sum(access.hit_bytes for access in accesses)
    cube = tuple(term for stage in stages for term in stage.work.aic_flops)
    vector = tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype if term[1])
    fixpipe = sum(stage.work.fixpipe_bytes for stage in stages)
    link = sum(stage.work.hccl_bytes for stage in stages)
    aiv_ops = sum(stage.work.aiv_ops for stage in stages)
    work = ResourceWorkTerms(aic_flops=cube, aiv_ops=aiv_ops, aiv_ops_by_dtype=vector,
                             hbm_read_bytes=read, hbm_write_bytes=write,
                             fixpipe_bytes=fixpipe, hccl_bytes=link, l2_bytes=hits,
                             mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
                             mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
                             mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
                             mte3_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"))
    vector_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
    cube_us = sum(flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in cube)
    fixpipe_us = fixpipe * 1e6 / arch.chip_pipe_rate("fixpipe") if fixpipe else 0.0
    mte1_us = work.mte1_bytes * 1e6 / arch.chip_pipe_rate("mte1") if work.mte1_bytes else 0.0
    compute_us = max(cube_us, vector_us, fixpipe_us, mte1_us)
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
    link_us = 0.0
    if link and op.hccl_group.present and hw.fabric.present:
        group = op.hccl_group.value
        if group.fabric_tier == "infer":
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        tier = hw.fabric.value.tier(group.fabric_tier)
        if not tier.found:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        peak = group.effective_rank_peak_gbps or tier.value.aggregate_physical_peak_gbps(len(group.ranks))
        link_us = link / (peak * 1000)
    core: CoreType = "HCCL" if link else "MIX" if cube and (vector or aiv_ops) else "AIC" if cube else "AIV"
    abi = op.abi_binding
    capture = op.capture_eligibility.value_or(CaptureEligibility(
        op.capture_mode != "eager", op.capture_mode,
        "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
    ))
    invocation = "cube" if cube else "vector"
    minimum_ms = next((entry.floor_ms for entry in arch.invocation_floor_entries
                       if entry.invocation_class.value == invocation), 0.0)
    launch_us = minimum_ms * 1000
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, core, capture,
        TheoreticalLowerBound(compute_us, hbm_us, link_us, launch_us,
                              l_star_us=max(compute_us, hbm_us, link_us, launch_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
        op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")),
        emitted_ports=op.output_ports, stages=stages,
        sync_edges=tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages)),
        floor=LowerBoundFloor(minimum_ms=minimum_ms, provenance="hardware_invocation"),
        memory_delta=replace(memory, l2_hit_bytes=hits, l2_miss_bytes=sum(a.miss_bytes for a in accesses),
                             hbm_read_bytes=read, hbm_write_bytes=write),
        useful_flops=Metric.present(useful),
    )


def _declared_stages(op: PhysicalKernelOp, arch: DieMicroarchSpec) -> tuple[LeafStageSpec, ...]:
    work = op.declared_work
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    inputs = tuple(port for port in op.input_ports if not port.onchip_ub_resident)
    outputs = tuple(port for port in op.output_ports if not port.onchip_ub_resident)
    load = _access(die, "read", ceil(work.hbm_read_bytes), sector, cube=bool(work.aic_flops),
                   operand_port=Slot.of(PortName(inputs[0].port_name)) if len(inputs) == 1 else EMPTY_SLOT)
    store = _access(die, "write", ceil(work.mte3_bytes), sector,
                    operand_port=Slot.of(PortName(outputs[0].port_name)) if len(outputs) == 1 else EMPTY_SLOT)
    return (
        LeafStageSpec("load_inputs", hbm_accesses=load),
        LeafStageSpec("compute", replace(work, hbm_read_bytes=0, hbm_write_bytes=0, mte3_bytes=0,
                                         aiv_ops=work.total_aiv_ops, aiv_ops_by_dtype=())),
        LeafStageSpec("store_outputs", hbm_accesses=store),
    )


@dataclass(frozen=True, slots=True)
class SparseIndexerLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        unsupported = op.abi_binding.active_feature_flags - SPARSE_INDEXER_LEAF.declared_feature_flags
        if unsupported:
            raise UnmodeledCapabilityError(
                capability="sparse_indexer",
                entry=op.occurrence_key[3],
                code="sparse_indexer_unsupported_feature_flags",
                message=f"{sorted(unsupported)}",
            )
        implementation = op.validate_executable_abi().implementation_id
        if implementation not in SPARSE_INDEXER_LEAF.owned_implementation_ids:
            raise ValueError(f"sparse_indexer_unsupported_binding:{op.spec.kind}:{implementation}")
        if not hw.microarch.present:
            raise ValueError("sparse_indexer_requires_microarchitecture")
        arch = hw.microarch.value
        useful: tuple[tuple[ComputePrecision, float], ...] = ()
        match op.spec:
            case VectorNormKernelSpec() as spec if implementation == _REMAP_ID:
                stages, memory = _remap(op, spec, hw, arch), MemoryFootprintDelta()
            case CacheCommitKernelSpec(transfer=Slot(entries=())) as spec if implementation in _CACHE_WRITER_IDS:
                stages, memory = _cache(op, spec, hw, arch)
            case CacheCommitKernelSpec() as spec if spec.transfer.present and implementation == _CACHE_EXCHANGE_ID:
                stages, memory = _cache(op, spec, hw, arch)
            case (SparseIndexerKernelSpec() | VectorNormKernelSpec() | CacheCommitKernelSpec()
                  ) if implementation in _INDEX_PREPARATION_IDS:
                stages, memory = _declared_stages(op, arch), MemoryFootprintDelta()
            case SparseIndexerKernelSpec() as spec if implementation not in _CACHE_WRITER_IDS | {
                _REMAP_ID, _CACHE_EXCHANGE_ID,
            }:
                stages, memory, useful = _score(op, spec, hw, arch)
            case VectorNormKernelSpec() if implementation != _CACHE_EXCHANGE_ID:
                stages, memory = _declared_stages(op, arch), MemoryFootprintDelta()
            case _:
                raise ValueError(f"sparse_indexer_unsupported_binding:{op.spec.kind}:{implementation}")
        return _program(op, hw, arch, stages, memory, useful)


SPARSE_INDEXER_LEAF = LeafKernelDescriptor(
    family_name="sparse_indexer",
    supported_spec_kinds=frozenset({"sparse_indexer", "cache_commit", "vector_norm"}),
    owned_implementation_ids=_SCORE_IDS | _CACHE_WRITER_IDS | _INDEX_PREPARATION_IDS | {
        _REMAP_ID, _CACHE_EXCHANGE_ID, "_glm5_next_lightning_indexer_score_kernel",
    },
    kernel=SparseIndexerLeaf(),
    declared_feature_flags=frozenset({_SHARDED, _ONLINE_TOPK, _CSA2, "sparse_kv_offload"}),
    upstream_sources=("ops-transformer/attention/lightning_indexer", "ops-transformer/attention/quant_lightning_indexer",
                      "ops/triton/sparse_index_remap.py"),
)
