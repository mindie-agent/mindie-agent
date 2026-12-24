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
from itertools import accumulate, islice, pairwise, repeat
from math import ceil, gcd, prod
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
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor, ResolvedAbiCapability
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
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CandidateMergeParams,
    SparseIndexerKernelSpec,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    sort32_topk_work,
)
from mindie_agent.sim.ir.op_enums import (
    FabricScope,
    IndexStage,
    IndexWrite,
    NativeImplementation,
    OperandName,
    PhysicalLayout,
    StateDirection,
    TransferPipe,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    CachePlane,
    CacheWrite,
    KernelVariant,
    PhysicalKernelOp,
    PhysicalPort,
    PlanCaptureMode,
    ScaleFormat,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    DirectedPeerFlow,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap
from mindie_agent.sim.prediction.operators.vector.leaf import (
    vector_program_ub_peak,
    vector_term_stages,
)
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, align_up, dtype_bytes
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .compressor import (
    _COMPRESSOR_POOL_REDUCTIONS,
    _QUANT_COMPRESSOR_IDS,
    _compressor,
    _find_port,
)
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
    _running_sort_passes,
    _Scan,
    _scan,
    _sort_latency_ms,
    compressor_metadata,
    compressor_pool_caps,
    compressor_transfer,
    pool_scale_traffic,
)
from .lightning import (
    ARCH35_V1_RADIX_PASSES,
    DSL_RADIX_PASSES,
    TRITON_POOL_SCORE,
    _arch22_lightning,
    _arch35_lightning,
    _arch35_trunk_len,
    _cube_read_caps,
    _paged_gather_caps,
    _quant_v2_reduction_score,
    _radix_topk_ops,
    quant_v2_cube_reduction,
    triton_pool_score,
)
from .scheduling import (
    V1_TOPK_LIMIT,
    compression_window,
)

HOST_BUFFER_POOLS: Final = 3
_HOST_ALIGNMENT_SLAB_BYTES: Final = 2 * 1024 ** 2


def sparse_kv_host_capacity_bytes(dram_pool_bytes: int, offload_layer_count: int) -> int:
    """Return allocatable MemFabric DRAM after reserving aligned host buffer pools."""
    reserve = offload_layer_count * HOST_BUFFER_POOLS * _HOST_ALIGNMENT_SLAB_BYTES
    return max(0, dram_pool_bytes - reserve)


ARCH22_K_PANEL_ROWS = 256  # lightning_indexer_service_cube_arch22.h:43


ARCH22_TOPK_LIMIT = V1_TOPK_LIMIT
LIGHTNING_ABI = cann_symbols.LightningIndexer
QLI_V2_ABI = cann_symbols.QuantLightningIndexerV2
_LI_HEAD_WIDTH = 128
_DSL_MX_HEADS = 32
_DSL_WEIGHTED_RELU_OPS = 3  # One max and a multiply-add per head.
# Packaged 32-head QLI uses an M192 query tile. This is independent
# of the proposal count. QSLI gathers a separate candidate list per query.
_DSL_QLI_QUERY_ROWS = 6
_DSL_QLI_PANEL = 256
_DSL_QSLI_PANEL = 512
_DSL_QSLI_STAGING_DEPTH = 4
_DSL_CANDIDATE_ROWS = 8
_DSL_RADIX_TRUNK = 16384
_DSL_MX_GROUP = 32
_QLI_ARCH22_REDUCTION_HEADS = 64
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
    "sharedkv_metadata", "_prepare_nonempty_keypool_inputs_kernel", "_pack_indices_kernel", "_prepare_local_sort_inputs",
    "_pack_candidates", "_pack_sorted_candidates", "_merge_owner_prefix", "_merge_candidates",
}
_METADATA_IDS = frozenset({"SparseFlashMlaMetadata", cann_symbols.SparseFlashMlaMetadata, "_C_ascend.npu_sparse_flash_mla_metadata",
                           cann_symbols.SparseAttnSharedkvMetadata})
_METADATA_SCALAR_INPUT_PORTS = frozenset({"cu_seqlens_q", "seqused_ori_kv", "seqused_kv", "ori_topk_length"})
_METADATA_BATCH_SCALARS: Final = 2
_KEYPOOL_IDS = frozenset({"KeyPool", cann_symbols.KeyPool})
_COMPRESSOR_IDS = frozenset({"Compressor", cann_symbols.Compressor})
_ALL_COMPRESSOR_IDS = _COMPRESSOR_IDS | _QUANT_COMPRESSOR_IDS
_FUSED_TOPK_INDEXER_IDS = frozenset(
    template.abi_id for template in CANN_ATTENTION_MLA_TEMPLATES
    if template.abi_id.endswith(("InnerLightningIndexerV2", "InnerQuantLightningIndexer"))
) | frozenset({
    LIGHTNING_ABI, QLI_V2_ABI, "bf16_lightning_indexer_v2", "VllmAscendQuantLightningIndexerV2",
    cann_symbols.CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35, cann_symbols.LightningIndexerV2,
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
) | {SCATTER_PA_KV_CACHE, cann_symbols.ScatterPaKvCache, "ScatterPaCache", "ScatterNdUpdateSk"}
_CACHE_WRITER_IDS = frozenset(
    template.abi_id for template in CANN_NORM_QUANT_VEC_TEMPLATES
    if {"IndexerQuantCache", "KvCompressEpilog"}.intersection(template.aliases)
) | {
    "cann_indexer_quant_cache_c8", "indexer_compress_epilog_v2",
    "_cache_update_kernel", "_write_keypool_caches_kernel", "index_scale_scatter",
    "_update_decode", "_update_prefill", "_update_verify", "_write_mxfp4_indexer_cache_kernel",
} | _PAGED_KV_STORE_IDS
_CACHE_EXCHANGE_ID = "OffloadKVExchangeKernel"
_REMAP_ID = "_remap_sort"

# Native KeyPool MM1 tiles and per-element ring normalization arithmetic.
_KEYPOOL_M_TILE = 256
_KEYPOOL_N_TILE = 128
_KEYPOOL_RING_OPS = 8  # APE plus seven normalized weighted-sum passes
_KEYPOOL_NORM_OPS = 7  # mean, centered variance, normalization, affine scale and bias
_POOL_HEAD_SCORE_OPS = 3  # ReLU, head weight and head accumulation.
_POOL_GM_LOAD_CYCLES = 200  # Compiler HardwareConfig scalar GM load response.
_BYTES_PER_GB = 1_000_000_000
_REMAP_OPS_PER_INDEX = 10
# Sharded candidate preparation & radix-pack arithmetic (vllm_ascend/ops/triton/sharded_indexer.py).
_SHARDED_PREPARE_OPS_PER_ELEM = 4
_SHARDED_PACK_OPS_PER_ELEM = 4
_SHARDED_RADIX_ID_BITS = 20
_SHARDED_RADIX_DIGIT_BITS = 13
_BF16_BIT_WIDTH = 16
_FP32_BIT_WIDTH = 32
_SHARDED_RADIX_GATHER_STREAMS = 2
_CANDIDATE_BLOCK_OPS_PER_ELEM = 2
_QSA_PACK_OPS_PER_ELEM = 1
_INDEX_PREP_TILE_ELEMS = 64


def _sort(stage_id: str, items: int, width: int, independent_rows: int,
          hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, *, bitonic: bool = False,
          wave_passes: int | None = None, min_ops: int = 0) -> LeafStageSpec:
    levels = (max(1, width) - 1).bit_length()
    if bitonic:
        comparisons = (items // max(1, width)) * (1 << levels) * levels * (levels + 1) // 4
    else:
        # Sort32 generates runs; each merge level selects from four run heads.
        sort_levels = _SORT32_WIDTH.bit_length() - 1
        merge_levels = _SORT_MERGE_FAN_IN.bit_length() - 1
        comparisons = max(min_ops, items * (sort_levels * (sort_levels + 1) // 2
                          + (_SORT_MERGE_FAN_IN - 1) * _ceil_div(max(0, levels - sort_levels), merge_levels)))
    band = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv")
    latency = 0.0
    if items and band.found and band.value:
        rate = band.value
        if wave_passes is None:
            active = min(arch.aiv_count, independent_rows)
            latency = items * MS_PER_SECOND / arch.resolve_chip_rate(rate, "per_aiv", active_units=Slot.of(active) if active is not None else Slot())
        else:
            latency = wave_passes * MS_PER_SECOND / rate
    return LeafStageSpec(stage_id, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", comparisons),)),
                         latency_ms=latency, latency_from_first_service=True)


def _arch22_ub_tile(spec: SparseIndexerKernelSpec, arch: DieMicroarchSpec) -> int:
    """Reserve UB for retained pairs, merge output, input queues and sort scratch."""
    retained = align_up(spec.topk_items, _SORT32_WIDTH) * _SCORE_INDEX_BYTES
    scratch = _SORT_MERGE_FAN_IN * _SORT32_WIDTH * _SCORE_INDEX_BYTES
    weights = _bytes(1, spec.index_heads, spec.head_weight_dtype) if spec.has_head_weights else 0
    queues_per_row = _MERGE_BUFFERS * ((spec.index_heads + 1) * _ACC_BYTES + _SCORE_INDEX_BYTES)
    capacity = (arch.ub_bytes - 2 * retained - scratch - _MERGE_BUFFERS * weights) // queues_per_row
    if spec.s2_tile_size > 0:
        capacity = min(capacity, spec.s2_tile_size)
    tile = capacity // _SORT32_WIDTH * _SORT32_WIDTH
    if tile < _SORT32_WIDTH:
        raise ValueError("sparse_indexer_topk_ub_capacity")
    return tile


def _arch22_owner_ranges(rows: int, max_owners: int) -> tuple[range, ...]:
    """Split consecutive Sort32 runs, keeping each candidate's request-global row index."""
    runs = _ceil_div(rows, _SORT32_WIDTH)
    owners = min(max_owners, runs)
    if not owners:
        return ()
    base, extra = divmod(runs, owners)
    stops = accumulate(((base + (owner < extra)) * _SORT32_WIDTH for owner in range(owners)), initial=0)
    return tuple(range(start, min(stop, rows)) for start, stop in pairwise(stops))


def _arch22_owner_limits(widths: tuple[int, ...], aiv_count: int) -> list[int]:
    """Share the available lanes, reassigning slots left by short or empty queries."""
    capacities = [_ceil_div(width, _SORT32_WIDTH) for width in widths]
    owners = [min(capacity, 1) for capacity in capacities]
    free = aiv_count - sum(owners)
    eligible = [query for query, capacity in enumerate(capacities) if capacity > 1]
    while free and eligible:
        base, extra = divmod(free, len(eligible))
        for rank, query in enumerate(eligible):
            added = min(capacities[query] - owners[query], base + (rank < extra))
            owners[query] += added
            free -= added
        eligible = [query for query in eligible if owners[query] < capacities[query]]
    return owners


@dataclass(frozen=True, slots=True)
class _Arch22Schedule:
    active_aic: int
    active_aiv: int
    merge_aiv: int
    tile_rows: int
    query_loads: int
    query_refills: int
    key_aligned_bytes: int
    handoff_aligned_bytes: int
    merge_items: int
    merge_aligned_bytes: int
    merge_peak_bytes: int
    vector_ops: int
    merge_passes: int
    stream_ms: float
    merge_ms: float


def _arch22_schedule(
    scan: _Scan, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    tile: int, precision: ComputePrecision, cube_flops_per_row: int, reduction_per_row: int, key_row: int,
    aic_count: int, aiv_count: int,
) -> _Arch22Schedule:
    """Price each wave by its busiest Cube and vector lanes."""
    sector = arch.l2_sector_bytes
    score_row = spec.index_heads * _ACC_BYTES
    cube_rate = hw.native_cube_peak_tflops(precision) * _FLOPS_PER_TERAFLOP / arch.aic_count
    fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value_or(
        arch.chip_pipe_rate("fixpipe", active_units=Slot.of(1)),
    )
    vector_rate = arch.chip_pipe_rate("vector", active_units=Slot.of(1))
    alu_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(vector_rate)
    sort_rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv").value_or(alu_rate)
    sort_levels = _SORT32_WIDTH.bit_length() - 1
    sort_ops_per_pass = sort_levels * (sort_levels + 1) // 2
    active_aic = active_aiv = merge_aiv = tile_rows = query_loads = query_refills = 0
    key_aligned = handoff_aligned = merge_items = merge_aligned = merge_peak = vector_ops = merge_passes = 0
    stream_ms = merge_ms = 0.0
    widths = (
        width
        for queries, context in scan.spans
        for width in (
            (min(spec.scanned_rows, max(0, position) // spec.compress_ratio)
             for position in range(context - queries + 1, context + 1))
            if spec.causal else repeat(min(spec.scanned_rows, max(0, context) // spec.compress_ratio), queries)
        )
    )
    wave = tuple(islice(widths, aiv_count))
    while wave:
        limits = _arch22_owner_limits(wave, aiv_count) if spec.query_tokens < aiv_count else repeat(1, len(wave))
        cube_rows = [0] * aic_count
        fix_bytes = [0] * aic_count
        owners = merged_queries = wave_merge_bytes = longest_merge = 0
        vector_seconds = 0.0
        for width, limit in zip(wave, limits, strict=True):
            if not width:
                continue
            ranges = _arch22_owner_ranges(width, limit)
            query_aic = min(len(ranges), aic_count)
            query_loads += query_aic
            query_refills += query_aic - 1
            key_aligned += _aligned_key_extent(spec, width, key_row, sector)
            for owned in ranges:
                rows = len(owned)
                aic = owners % aic_count
                cube_rows[aic] += align_up(rows, _CUBE_ROW_ALIGNMENT)
                fix_bytes[aic] += rows * score_row
                owners += 1
                tile_rows = max(tile_rows, min(rows, tile))
                full, tail = divmod(rows, tile)
                handoff_aligned += full * align_up(tile * score_row, sector) + align_up(tail * score_row, sector)
                passes = 0 if spec.pool_indexer.present else _running_sort_passes(rows, tile, spec.topk_items)
                reduction = rows * reduction_per_row
                vector_ops += reduction + passes * sort_ops_per_pass
                vector_seconds = max(vector_seconds, reduction / alu_rate + passes / sort_rate)
            if len(ranges) > 1 and not spec.pool_indexer.present:
                retained = tuple(min(len(owned), spec.topk_items) for owned in ranges)
                merge_items += sum(retained)
                wave_merge_bytes += sum(align_up(items * _SCORE_INDEX_BYTES, sector) for items in retained)
                passes = _arch22_merge_passes(retained, spec.topk_items)
                merge_passes += passes
                longest_merge = max(longest_merge, passes)
                merged_queries += 1
        active_aic = max(active_aic, min(owners, aic_count))
        active_aiv = max(active_aiv, owners)
        merge_aiv = max(merge_aiv, merged_queries)
        merge_aligned += wave_merge_bytes
        merge_peak = max(merge_peak, wave_merge_bytes)
        stream_ms += MS_PER_SECOND * max(
            max(cube_rows) * cube_flops_per_row / cube_rate, max(fix_bytes) / fix_rate, vector_seconds,
        )
        merge_ms += MS_PER_SECOND * longest_merge / sort_rate
        wave = tuple(islice(widths, aiv_count))
    return _Arch22Schedule(
        active_aic, active_aiv, merge_aiv, tile_rows, query_loads, query_refills, key_aligned, handoff_aligned,
        merge_items, merge_aligned, merge_peak, vector_ops, merge_passes, stream_ms, merge_ms,
    )


def _arch22_key_panel_bytes(spec: SparseIndexerKernelSpec, tile_rows: int, key_row: int, sector: int) -> int:
    """Bound the live key panel including a page or sector crossed by its starting offset."""
    if spec.layout_key.startswith("PA_"):
        offset = spec.page_size - gcd(spec.page_size, _SORT32_WIDTH)
        return _ceil_div(tile_rows + offset, spec.page_size) * align_up(spec.page_size * key_row, sector)
    offset = sector - gcd(sector, _SORT32_WIDTH * key_row)
    return align_up(tile_rows * key_row + offset, sector)


def _arch22_score(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    scan: _Scan, tile: int, precision: ComputePrecision, query_row: int, key_row: int,
    cube_flops_per_row: int, reduction_per_row: int, weights: int, pages: int, output: int, value_bytes: int,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    cube_cores = stream.aic_core_partition or tuple(range(arch.aic_count))
    vector_cores = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    output_stage = LeafStageSpec(
        "store_index_output",
        placement=(PipePlacement("mte3", vector_cores[:spec.query_tokens]),),
        hbm_accesses=_index_output(op, die, sector, output, fused=True, value_bytes=value_bytes),
    )
    if not scan.pairs:
        return (output_stage,), MemoryFootprintDelta()
    schedule = _arch22_schedule(
        scan, spec, hw, arch, tile, precision, cube_flops_per_row, reduction_per_row, key_row,
        len(cube_cores), len(vector_cores),
    )
    live_tiles = schedule.active_aic * _MERGE_BUFFERS
    score_row = spec.index_heads * _ACC_BYTES
    ring_bytes = live_tiles * align_up(schedule.tile_rows * score_row, sector)
    active_keys = min(scan.aligned_key_bytes, live_tiles * _arch22_key_panel_bytes(
        spec, schedule.tile_rows, key_row, sector,
    ))
    live_bytes = ring_bytes + active_keys
    l2_capacity = _l2_residency_bytes(arch)
    ring_resident = live_bytes <= l2_capacity
    merge_resident = live_bytes + schedule.merge_peak_bytes <= l2_capacity
    keys_resident = ring_bytes + schedule.merge_peak_bytes + scan.aligned_key_bytes <= l2_capacity
    query_bytes = spec.index_heads * query_row
    query = spec.query_tokens * query_bytes
    query_refills = schedule.query_refills * query_bytes
    query_resident = live_bytes + schedule.merge_peak_bytes + query <= l2_capacity
    key_refills = schedule.key_aligned_bytes - scan.aligned_key_bytes
    key_hit = key_refills + scan.reused_key_bytes if keys_resident else 0
    fixpipe = scan.pairs * score_row
    handoff_hit = schedule.handoff_aligned_bytes if ring_resident else 0
    handoff = _access(die, "write", fixpipe, sector, aligned_bytes=schedule.handoff_aligned_bytes, hit=handoff_hit)
    pair_bytes = schedule.merge_items * _SCORE_INDEX_BYTES
    merge_hit = schedule.merge_aligned_bytes if merge_resident else 0
    aic = cube_cores[:schedule.active_aic]
    aiv = vector_cores[:schedule.active_aiv]
    stages = [LeafStageSpec(
        "scan_score_tiles",
        ResourceWorkTerms(
            aic_flops=((precision, scan.issued_rows * cube_flops_per_row),),
            aiv_ops_by_dtype=(("fp32", schedule.vector_ops),),
            mte1_bytes=schedule.query_loads * query_bytes + scan.pairs * key_row,
            fixpipe_bytes=fixpipe,
        ),
        hbm_accesses=(
            *_access(die, "read", query, sector, cube=True,
                     operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
            *_access(die, "read", query_refills, sector, cube=True, hit=query_refills if query_resident else 0),
            *_access(die, "read", scan.pairs * key_row, sector, cube=True, aligned_bytes=schedule.key_aligned_bytes,
                     hit=key_hit, operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
            *_input_metadata(op, die, sector, weights, pages, inline_scales=not spec.pool_indexer.present),
            *(replace(access, copy_pipe="fixpipe") for access in handoff),
            *_access(die, "read", fixpipe, sector, aligned_bytes=schedule.handoff_aligned_bytes, hit=handoff_hit),
            *_access(die, "write", pair_bytes, sector, aligned_bytes=schedule.merge_aligned_bytes, hit=merge_hit),
        ),
        placement=(PipePlacement("aic", aic), PipePlacement("mte1", aic), PipePlacement("mte2_aic", aic),
                   PipePlacement("fixpipe", aic), PipePlacement("aiv", aiv), PipePlacement("mte2_aiv", aiv),
                   PipePlacement("mte3", aiv)),
        latency_ms=schedule.stream_ms, latency_from_first_service=True,
    )]
    if schedule.merge_aiv:
        merge_aiv = vector_cores[:schedule.merge_aiv]
        stages.append(LeafStageSpec(
            "merge_index_topk",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", schedule.merge_passes * _SORT_MERGE_FAN_IN),)),
            hbm_accesses=_access(die, "read", pair_bytes, sector, aligned_bytes=schedule.merge_aligned_bytes, hit=merge_hit),
            placement=(PipePlacement("aiv", merge_aiv), PipePlacement("mte2_aiv", merge_aiv)),
            latency_ms=schedule.merge_ms, latency_from_first_service=True,
        ))
    resident_bytes = (ring_bytes if ring_resident else 0) + (schedule.merge_peak_bytes if merge_resident else 0)
    resident_keys = scan.aligned_key_bytes if keys_resident else active_keys if active_keys <= l2_capacity else 0
    return (*stages, output_stage), MemoryFootprintDelta(
        workspace_peak_bytes=ring_bytes + schedule.merge_peak_bytes,
        l2_working_set_bytes=resident_bytes + resident_keys,
    )


def _metadata(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafStageSpec, ...]:
    # SharedKV builds and consumes the schedule on device. Its C++ binding
    # returns the tensor directly, with no host scalar read or D2H rendezvous.
    shared = op.abi_binding.aclnn_symbol == cann_symbols.SparseAttnSharedkvMetadata
    metric = "aicpu_base_ns" if shared else "eager_d2h_sync_ns"
    sync = hw.primitive_band("P17_aicpu_metadata_launch", metric)
    if not sync.found or not sync.value:
        raise ValueError("attention_metadata_requires_p17:" + metric)
    schedule_bytes = sum(port.physical_bytes for port in op.output_ports)
    scalar_ports = tuple(p for p in op.input_ports if p.port_name in _METADATA_SCALAR_INPUT_PORTS)
    if scalar_ports:
        read_bytes = float(sum(port.physical_bytes for port in scalar_ports))
    else:
        abi_attrs = op.logical_attrs.abi.value if op.logical_attrs.abi.present else None
        batch = ((abi_attrs.active_requests.value_or(0) if abi_attrs is not None else 0) or op.logical_attrs.sequence_count.value_or(0)
                 or (op.input_ports[0].logical_shape[0] if op.input_ports and op.input_ports[0].logical_shape else 0))
        rows = (abi_attrs.graph_active_query_rows.value_or(batch) if abi_attrs is not None else batch) or batch
        read_bytes = float((_METADATA_BATCH_SCALARS * batch + 1 + max(1, rows // batch)) * _INDEX_BYTES) if batch else 0.0
    return (
        LeafStageSpec("metadata_aicpu" if shared else "metadata_rendezvous", ResourceWorkTerms(aicpu_ms=sync.value / NS_PER_MS)),
        LeafStageSpec("read_sequence_lengths", ResourceWorkTerms(hbm_read_bytes=read_bytes)),
        LeafStageSpec("publish_core_schedule", ResourceWorkTerms(hbm_write_bytes=float(schedule_bytes))),
    )


def _key_pool(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
              arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    """KeyPool: two independent projections, per-key LayerNorm and gated pooling."""
    rows, width, hidden, pool = spec.query_tokens, spec.index_dim, spec.scanned_rows, spec.compress_ratio
    if min(rows, width, hidden, pool) <= 0:
        raise ValueError("key_pool_requires_projection_geometry")
    # prepare_keypool_state gathers [requests, pool, 2*D] FP32 rows.
    # Native lowering can retain the default ratio while binding this exact tensor.
    state = next((p for p in op.input_ports if len(p.logical_shape) == 3 and p.logical_shape[-1] == 2 * width
                  and p.dtype == DTypeCode.FP32), None)
    batch = len(spec.request_spans) or spec.batch_size
    if state is not None:
        batch, bound_pool, _ = state.logical_shape
        if (pool != 1 and pool != bound_pool) or (spec.request_spans and len(spec.request_spans) != batch):
            raise ValueError("key_pool_state_geometry_mismatch")
        pool = bound_pool
    if min(batch, pool) <= 0:
        raise ValueError("key_pool_invalid_state")
    base, extra = divmod(rows, batch)
    lengths = tuple(q for q, _ in spec.request_spans) or tuple(base + (i < extra) for i in range(batch))
    window = compression_window(
        tokens=rows, ratio=pool, expansion=1, page=pool, batch=batch, spans=spec.request_spans,
        declared=sum(q // pool for q in lengths), history=op.logical_attrs.history_tokens,
    )
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    m_tiles, n_tiles = _ceil_div(rows, _KEYPOOL_M_TILE), _ceil_div(width, _KEYPOOL_N_TILE)
    tiles = 2 * m_tiles * n_tiles
    cube, vector = aics[:tiles], aivs[:sum(q > 0 for q in lengths)]
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    m, n, k = (align_up(size, _CUBE_ROW_ALIGNMENT) for size in (rows, width, hidden))
    partials = rows * 2 * width * _ACC_BYTES
    flops = 2 * m * k * 2 * n
    elem = spec.query_dtype
    x_l0 = _bytes(2 * m * n_tiles, k, elem)
    w_l0 = _bytes(2 * n * m_tiles, k, elem)
    load_cap = matrix_load_cap(hw, arch, len(cube), a_bytes=x_l0, b_bytes=w_l0, transpose_b=True)
    fraction = tiles / (_ceil_div(tiles, len(cube)) * len(cube))
    x = next((p for p in op.input_ports if p.logical_shape == (rows, hidden)), None)
    x_bytes = _bytes(rows, hidden, elem)
    weights = _bytes(width, hidden, elem)
    l2 = _l2_residency_bytes(arch)
    hot = x_bytes + 2 * weights + partials <= l2
    inputs = (
        *compressor_transfer(die, arch, x, "read", x_bytes, copies=2 * n_tiles, reusable=x_bytes <= l2, cube=True),
        *(a for name in ("key_weight", "gate_weight") for a in compressor_transfer(
            die, arch, _find_port(op.input_ports, name), "read", weights, copies=m_tiles, reusable=hot, cube=True)),
    )
    handoff = _access(die, "write", partials, sector, hit=partials if hot else 0)
    projection = LeafStageSpec(
        "key_gate_projection", ResourceWorkTerms(
            aic_flops=((_precision(elem), flops),), fixpipe_bytes=partials,
            mte1_bytes=x_l0 + w_l0,
        ), hbm_accesses=(*inputs, *(replace(a, copy_pipe="fixpipe") for a in handoff)),
        placement=(PipePlacement("aic", cube), PipePlacement("mte1", cube),
                   PipePlacement("mte2_aic", cube), PipePlacement("fixpipe", cube)),
        caps=(*_cube_read_caps(hw, len(cube)), PipeCapTerm("aic", fraction * len(cube) / arch.aic_count),
              replace(load_cap, max_rate=load_cap.max_rate * fraction)),
    )
    # Mean, variance and affine normalization are per key. APE and
    # softmax-weighted pooling run only on complete groups.
    norm = rows * (_KEYPOOL_NORM_OPS * width + 2)
    exps = window.completed * pool * width
    work = norm + window.completed * width * (_KEYPOOL_RING_OPS * pool - _COMPRESSOR_POOL_REDUCTIONS)
    stride = 2 * width * _ACC_BYTES
    metadata = compressor_metadata(op, arch, window.pages, batch)
    tails = sum(min(pool, q) for q in lengths)
    coeffs = tuple(a for name in ("norm_weight", "norm_bias") for a in compressor_transfer(
        die, arch, _find_port(op.input_ports, name), "read", _bytes(1, width, elem)))
    ring = LeafStageSpec(
        "advance_token_ring", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work),)),
        placement=(PipePlacement("aiv", vector), PipePlacement("mte2_aiv", vector), PipePlacement("mte3", vector)),
        hbm_accesses=(
            *(replace(a, direction="read", copy_pipe="mte2_aiv") for a in handoff), *metadata, *coeffs,
            *compressor_transfer(die, arch, state, "read", window.history * stride),
            *compressor_transfer(die, arch, _find_port(op.input_ports, "ape"), "read", pool * width * _ACC_BYTES,
                                 copies=window.completed, reusable=hot),
            *compressor_transfer(die, arch, state, "write", tails * stride),
            *compressor_transfer(die, arch, _find_port(op.output_ports, "output", "out"), "write",
                                 _bytes(window.completed, width, elem)),
        ),
        caps=(*compressor_pool_caps(hw, arch, len(vector), work, exps),
              *_aiv_copy_caps(hw, arch, "read", len(vector)), *_aiv_copy_caps(hw, arch, "write", len(vector))),
    )
    paired = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)
    vec_barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    cube_barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(vec_barrier)
    stages = (
        projection, LeafStageSpec("projection_barrier", latency_ms=cube_barrier / NS_PER_MS),
        LeafStageSpec("projection_ready", latency_ms=paired / NS_PER_MS), ring,
        LeafStageSpec("ring_complete", latency_ms=vec_barrier / NS_PER_MS),
    )
    return stages, MemoryFootprintDelta(workspace_peak_bytes=partials)


def _pool_widths(spec: SparseIndexerKernelSpec) -> tuple[int, ...]:
    pool = spec.pool_indexer.value
    if spec.request_spans:
        return tuple(min(spec.scanned_rows, max(0, position) // spec.compress_ratio)
                     for queries, context in spec.request_spans
                     for position in (range(context - queries + 1, context + 1) if spec.causal else repeat(context, queries)))
    # Native captured calls append a sentinel row. Some older plans retain
    # only per-wave totals. Balance those totals over the live rows of the wave.
    widths: list[int] = []
    for index, scans in enumerate(pool.scanned_pools_by_wave):
        live = min(pool.wave_rows, max(0, pool.physical_rows - 1 - index * pool.wave_rows))
        if scans and not live:
            raise ValueError("pool_indexer_empty_wave_with_scans")
        base, tail = divmod(scans, max(1, live))
        widths.extend(base + (row < tail) for row in range(live))
    return (*widths, *((0,) * (pool.physical_rows - len(widths))))


def _pool_score(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
                arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta,
                                                 tuple[tuple[ComputePrecision, float], ...]]:
    pool = spec.pool_indexer.value
    widths = _pool_widths(spec)
    if len(widths) != pool.physical_rows or pool.physical_rows != spec.query_tokens:
        raise ValueError("pool_indexer_row_count_mismatch")
    # cann_keypool.pool_key_indexer_nonempty appends one physical row and
    # maps empty histories to a single pool. Packing drops those candidates.
    padded = bool(spec.request_spans and spec.request_spans[-1] == (1, 0) and spec.query_dtype != DTypeCode.INT8)
    score = replace(spec, topk_items=max(1, pool.sparse_count), causal=False, compress_ratio=1,
                    scanned_rows=max(int(padded), spec.scanned_rows),
                    request_spans=tuple((1, max(int(padded), width)) for width in widths))
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    key_row, query_row = _bytes(1, score.index_dim, score.cache_dtype), _bytes(1, score.index_dim, score.query_dtype)
    scan = _scan(score, False, _l2_residency_bytes(arch), key_row, sector, arch.aiv_count, 0)
    precision = _precision(score.query_dtype)
    heads = score.index_heads
    useful = ((precision, 2 * sum(widths) * heads * score.index_dim),) if any(widths) else ()
    output = pool.physical_rows * pool.index_columns * _INDEX_BYTES
    values = pool.physical_rows * pool.sparse_count * _ACC_BYTES if pool.return_values else 0
    # Each owner builds its split from cumulative Q and pooled KV lengths.
    requests = len(spec.request_spans) or spec.batch_size
    offsets = 2 * (2 * requests - 1 if arch.has_l0c_to_ub else requests)
    setup_ms = max(0, offsets) * _POOL_GM_LOAD_CYCLES * MS_PER_SECOND / arch.clock_hz
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    vector = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    stages = [LeafStageSpec("partition_requests", latency_ms=setup_ms, hbm_accesses=_access(
        die, "read", 2 * requests * _INDEX_BYTES, sector, aligned_bytes=align_up(2 * requests * _INDEX_BYTES, sector),
    ), placement=(PipePlacement("mte2_aiv", vector[:requests]),))]
    if arch.has_l0c_to_ub:
        # The pool selector consumes the same score and GM handoff as
        # Lightning. It replaces the token selector and publishes pool IDs.
        tiled, memory, _ = _arch35_lightning(op, score, hw, arch, scan, v2=False)
        scoring = tuple(stage for stage in tiled if stage.stage_id in {IndexStage.SCAN_SCORE_TILES.value, IndexStage.LOAD_SCORES.value})
    else:
        tiled, memory = _arch22_score(
            op, score, hw, arch, scan, _arch22_ub_tile(score, arch), precision, query_row, key_row,
            2 * align_up(heads, _CUBE_ROW_ALIGNMENT) * score.index_dim,
            _POOL_HEAD_SCORE_OPS * heads - 1, _bytes(score.query_tokens, heads, score.head_weight_dtype),
            scan.page_entries * _INDEX_BYTES, output + values, values,
        )
        scoring = tiled[:-1]
    scales = pool_scale_traffic(op, score, arch, scan.pairs)
    for stage in scoring:
        if stage.stage_id == IndexStage.SCAN_SCORE_TILES.value:
            work = stage.work
            if score.query_dtype in {DTypeCode.FP8_E4M3, DTypeCode.INT8}:
                operations = work.total_aiv_ops + scan.pairs * (heads + 1)
                work = replace(work, aiv_ops_by_dtype=(("fp32", operations),))
            active = next(len(p.units) for p in stage.placement if p.pipe == TransferPipe.AIC.value)
            extra_caps = () if arch.has_l0c_to_ub else _paged_gather_caps(hw, arch, key_row, active)
            stage = replace(stage, work=work, caps=(*stage.caps, *extra_caps), hbm_accesses=(*stage.hbm_accesses, *scales))
        stages.append(stage)
    if scoring:
        sync = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)
        stages.append(LeafStageSpec("scores_ready", latency_ms=sync / NS_PER_MS))
    selected = tuple(width for width in widths if width and width >= pool.sparse_count > 0)
    if selected:
        owners = vector[:len(selected)]
        critical = max(sum(selected[i::len(owners)]) for i in range(len(owners)))
        ops = sum(_radix_topk_ops(width, pool.sparse_count, _arch35_trunk_len(pool.sparse_count)) for width in selected)
        latency = _sort_latency_ms(critical * ARCH35_V1_RADIX_PASSES, hw, arch, 1)
        stages.append(LeafStageSpec("pool_radix_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
            latency_ms=latency, latency_from_first_service=True, placement=(PipePlacement("aiv", owners),),
            caps=_aiv_alu_caps(hw, arch, len(owners))))
    # One lane expands a winning pool to token IDs and fills tail/sentinel slots.
    publishers = vector[:pool.physical_rows]
    stages.append(LeafStageSpec(
        "store_index_output", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", 2 * pool.physical_rows * pool.index_columns),)),
        hbm_accesses=_index_output(op, die, sector, output + values, fused=True, value_bytes=values),
        placement=(PipePlacement("aiv", publishers), PipePlacement("mte3", publishers)),
        caps=(*_aiv_alu_caps(hw, arch, len(publishers)), *_aiv_copy_caps(hw, arch, "write", len(publishers))),
    ))
    return tuple(stages), memory, useful


def _aiv_owners(op: PhysicalKernelOp, arch: DieMicroarchSpec, units: int) -> tuple[int, ...]:
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    cores = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    return cores[:min(max(1, units), len(cores))]


def _aiv_alu_stage(
    name: str, ops: float, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, owners: tuple[int, ...],
    *, latency_ms: float = 0.0,
) -> LeafStageSpec:
    return LeafStageSpec(
        name, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)) if ops else ResourceWorkTerms(),
        placement=(PipePlacement("aiv", owners),), caps=_aiv_alu_caps(hw, arch, len(owners)),
        latency_ms=latency_ms, latency_from_first_service=bool(latency_ms),
    )


def bind_quant_indexer_reduction(
    spec: SparseIndexerKernelSpec, abi: ResolvedAbiCapability, arch: DieMicroarchSpec,
) -> SparseIndexerKernelSpec:
    """Bind the selected hardware reduction before sealing per-precision work."""
    if (not spec.fused_topk or spec.pool_indexer.present or not spec.has_head_weights
            or spec.topk_items <= 0 or _SHARDED in abi.active_feature_flags
            or spec.query_dtype != "int8" or spec.head_weight_dtype != "fp16"
            or abi.implementation_id not in {
                QLI_V2_ABI, cann_symbols.CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35,
                "VllmAscendQuantLightningIndexerV2",
            }):
        return spec
    if arch.has_l0c_to_ub:
        if spec.quant_v2_reduction.present:
            raise ValueError("quant_lightning_indexer_reduction_arch_mismatch")
        return replace(spec, quant_v2_vector_reduction=True)
    if spec.quant_v2_vector_reduction:
        raise ValueError("quant_lightning_indexer_reduction_arch_mismatch")
    if spec.index_heads != _QLI_ARCH22_REDUCTION_HEADS or not spec.request_spans:
        return spec
    # Clipping the visible count to 1 counts live queries. Clipping it to
    # topk counts non-sentinel output positions. Both sums are O(requests).
    active = replace(spec, scanned_rows=min(spec.scanned_rows, 1)).visible_pairs()
    retained = replace(spec, scanned_rows=min(spec.scanned_rows, spec.topk_items)).visible_pairs()
    reduction = quant_v2_cube_reduction(spec, pairs=spec.visible_pairs(), active_rows=active, retained=retained)
    if spec.quant_v2_reduction.present and spec.quant_v2_reduction.value != reduction:
        raise ValueError("quant_indexer_reduction_disagrees_with_visibility")
    return replace(spec, quant_v2_reduction=Slot.of(reduction))


def _packed_candidate_score(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, arch: DieMicroarchSpec, scan: _Scan,
    *, filtered: bool,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Packed QliFusedKernel / QsliFusedKernel: BF16 handoff and uint16 radix keys."""
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    heads, width = spec.index_heads, spec.index_dim
    panel = _DSL_QSLI_PANEL if filtered else _DSL_QLI_PANEL
    group = 1 if filtered else _DSL_QLI_QUERY_ROWS
    candidate_k = next((p.logical_shape[-1] for p in op.output_ports if p.port_name == "candidate_block_indices"), 0)
    cells = key_rows = block_scores = selection = 0
    for queries, end in scan.spans:
        for start in range(0, queries, group):
            count = min(group, queries - start)
            rows = 0
            # Dense QLI shares a K panel across the query tile. Sparse lists
            # can differ for every query, even within one verify request.
            for offset in range(count):
                visible = end - queries + start + offset + 1 if spec.causal else end
                rows = min(spec.scanned_rows, max(0, visible) // spec.compress_ratio)
                selection += _radix_topk_ops(rows, spec.topk_items, _DSL_RADIX_TRUNK, radix_passes=DSL_RADIX_PASSES)
                if candidate_k:
                    blocks = _ceil_div(rows, _DSL_CANDIDATE_ROWS)
                    block_scores += blocks
                    selection += _radix_topk_ops(blocks, candidate_k, _DSL_RADIX_TRUNK, radix_passes=DSL_RADIX_PASSES)
            key_rows += rows
            cells += count * align_up(rows, panel)
    packed = _payload_bytes(width, spec.cache_dtype)
    scale = _ceil_div(width, _DSL_MX_GROUP)
    key_bytes = key_rows * (packed + scale)
    # Explicit exponent ports are already present. Do not add inline scales again.
    reads = tuple(access for port in op.input_ports
                  if port.port_name not in {"folded_cache", "k", "k_descale"} and not port.onchip_ub_resident
                  for access in _access(die, "read", port.physical_bytes, sector,
                                        cube=port.port_name in {"q", "index_scales"},
                                        operand_port=Slot.of(PortName(port.port_name))))
    ring = 0
    if filtered:
        reads += _access(die, "read", key_bytes, sector, operand_port=_operand_port(op.input_ports, "folded_cache"))
        ring = min(key_bytes, arch.aic_count * _DSL_QSLI_STAGING_DEPTH * panel * (packed + scale))
        hit = key_bytes if ring + sum(a.aligned_bytes for a in reads) <= _l2_residency_bytes(arch) else 0
        reads += _access(die, "write", key_bytes, sector, hit=hit)
        reads += _access(die, "read", key_bytes, sector, hit=hit, cube=True)
    else:
        for name, size in (("k", packed), ("k_descale", scale)):
            reads += _access(die, "read", key_rows * size, sector, cube=True, operand_port=_operand_port(op.input_ports, name))
    # The cube and vector exchange double-buffered QK panels. The two
    # selectors start after the GM score stores, including block maxima.
    precision = _precision(spec.query_dtype)
    score_bytes = (scan.pairs + block_scores) * _QLI_SCORE_BYTES
    score_stride = align_up(scan.largest, panel)
    if candidate_k:
        score_stride += score_stride // _DSL_CANDIDATE_ROWS
    workspace = arch.aic_count * group * score_stride * _QLI_SCORE_BYTES
    reduction = cells * heads * _DSL_WEIGHTED_RELU_OPS + (scan.pairs - block_scores if candidate_k else 0)
    score = LeafStageSpec(
        "packed_score", ResourceWorkTerms(
            aic_flops=((precision, 2 * cells * heads * width),),
            fixpipe_bytes=_bytes(cells, heads, DTypeCode.BF16),
            mte1_bytes=(spec.query_tokens * heads + key_rows) * (packed + scale),
            aiv_ops_by_dtype=(("bf16", reduction),),
        ), hbm_accesses=(*reads, *_access(die, "write", score_bytes, sector)),
    )
    writes = tuple(access for port in op.output_ports if not port.onchip_ub_resident
                   for access in _access(die, "write", port.physical_bytes, sector,
                                         operand_port=Slot.of(PortName(port.port_name))))
    select = LeafStageSpec("packed_radix_select", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", selection),)),
                           hbm_accesses=(*_access(die, "read", score_bytes, sector), *writes))
    return (score, select), MemoryFootprintDelta(workspace_peak_bytes=ring + workspace), (
        (precision, 2 * scan.pairs * heads * width),
    )


def _score(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta,
                                            tuple[tuple[ComputePrecision, float], ...]]:
    if spec.pool_indexer.present:
        return _pool_score(op, spec, hw, arch)
    flags = op.abi_binding.active_feature_flags
    die = op.occurrence_key[2]
    sector = arch.l2_sector_bytes
    precision = _precision(spec.query_dtype)
    query_row = _payload_bytes(spec.index_dim, spec.query_dtype)
    key_row = _payload_bytes(spec.index_dim, spec.cache_dtype)
    implementation = op.abi_binding.implementation_id
    msa = spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX.value
    fused = (spec.fused_topk or spec.variant == "lightning_indexer_fused_topk"
             or (spec.topk_items > 0 and implementation in _FUSED_TOPK_INDEXER_IDS and not msa))
    v2 = implementation in {
        QLI_V2_ABI, cann_symbols.CANN_QUANT_LIGHTNING_INDEXER_V2_ARCH35,
        cann_symbols.LightningIndexerV2, "VllmAscendQuantLightningIndexerV2", "bf16_lightning_indexer_v2",
    }
    # A packed MX query with just the index result dispatches to QLI V2.
    # Candidate producers have additional outputs and need the block-selection kernel.
    if (implementation == PACKAGED_QUANT_LIGHTNING_INDEXER and arch.has_l0c_to_ub
            and spec.query_dtype == spec.cache_dtype == DTypeCode.MXFP4
            and tuple(port.port_name for port in op.output_ports) == ("sparse_indices",)):
        v2 = True
    native = (fused and not msa and spec.topk_items > 0 and _SHARDED not in flags
              and (v2 or implementation == LIGHTNING_ABI) and arch.has_l0c_to_ub)
    if ((spec.quant_v2_reduction.present and arch.has_l0c_to_ub)
            or (spec.quant_v2_vector_reduction and not native)):
        raise ValueError("quant_lightning_indexer_reduction_arch_mismatch")
    if not native and (spec.quant_v2_reduction.present or (
        v2 and fused and not arch.has_l0c_to_ub and spec.query_dtype in {"int8", "int4"}
        and _SHARDED not in flags and spec.index_heads == _QLI_ARCH22_REDUCTION_HEADS
    )):
        return _quant_v2_reduction_score(op, spec, hw, arch)
    streaming = (fused and not (arch.has_l0c_to_ub or msa)
                 and (implementation != "index_scores" or spec.variant == "lightning_indexer_fused_topk"))
    sort_tile = 0
    if streaming:
        sort_tile = _arch22_ub_tile(spec, arch)
    elif fused and not native:
        pair_bytes = _ACC_BYTES + _INDEX_BYTES
        retained_bytes = align_up(spec.topk_items, _SORT32_WIDTH) * pair_bytes
        tile_capacity = (arch.ub_bytes // _MERGE_BUFFERS - retained_bytes) // pair_bytes
        ub_tile = tile_capacity // _SORT32_WIDTH * _SORT32_WIDTH
        if ub_tile < _SORT32_WIDTH:
            raise ValueError("sparse_indexer_topk_ub_capacity")
        sort_tile = min(ub_tile, spec.s2_tile_size or ub_tile)
    l2_bytes = _l2_residency_bytes(arch)
    scan = _scan(spec, _SHARDED in flags, l2_bytes, key_row, sector, arch.aiv_count, 0 if streaming else sort_tile)
    if native:
        return _arch35_lightning(op, spec, hw, arch, scan, v2=v2)
    if (arch.has_l0c_to_ub and fused and _SHARDED not in flags and spec.index_heads == _DSL_MX_HEADS
            and spec.index_dim == _LI_HEAD_WIDTH and spec.query_dtype == spec.cache_dtype == DTypeCode.MXFP4
            and spec.layout_key == "PA_BBND" and not spec.return_values):
        filtered = implementation == PACKAGED_QUANT_SPARSE_LIGHTNING_INDEXER
        if filtered or (implementation == PACKAGED_QUANT_LIGHTNING_INDEXER
                        and any(p.port_name == "candidate_block_indices" for p in op.output_ports)):
            return _packed_candidate_score(op, spec, arch, scan, filtered=filtered)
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
    if msa:
        reduction = spec.block_max_work(scan.pairs, scan.candidates)
    else:
        reduction = scores - scan.pairs
        reduction += scores * (1 + spec.has_head_weights)
        if scales:
            reduction += scan.pairs
        reduction += scan.pairs - scan.candidates + scan.candidates * spec.has_mask3_sort
    online = fused and _ONLINE_TOPK in flags
    score_port = next((port for port in op.output_ports if port.port_name in _SCORE_PORT_NAMES), None)
    score_row = scan.candidates * _ACC_BYTES
    spill = score_row if fused and not online else 0
    value_bytes = 0
    if fused and (spec.return_values or score_port is not None):
        score_dtype = score_port.dtype if score_port is not None else "fp32"
        value_bytes = _bytes(spec.query_tokens, spec.topk_items, score_dtype)
    if fused:
        output = _bytes(spec.query_tokens, spec.topk_items, spec.output_dtype)
        output += value_bytes
    else:
        output = _bytes(scan.candidates, 1, score_port.dtype) if score_port is not None else score_row
    if streaming and implementation == LIGHTNING_ABI and spec.index_dim == _LI_HEAD_WIDTH:
        stages_streaming, memory = _arch22_lightning(
            op, spec, hw, arch, scan, precision, query_row, key_row, weights, port_work, output, value_bytes,
        )
        return stages_streaming, memory, useful
    if streaming:
        reduction_per_row = reduction // scan.pairs if scan.pairs else 0
        stages_streaming, memory = _arch22_score(
            op, spec, hw, arch, scan, sort_tile, precision, query_row, key_row,
            2 * head_tiles * k_elements, reduction_per_row, weights, port_work, output, value_bytes,
        )
        return stages_streaming, memory, useful
    inputs = (
        *_access(die, "read", query, sector, cube=True,
                 operand_port=_operand_port(op.input_ports, "query", "q", "index_q")),
        *_access(die, "read", key, sector, hit=reused, cube=True, aligned_bytes=scan.aligned_key_bytes,
                 operand_port=_operand_port(op.input_ports, "key", "k", "cache", "index_k")),
        *_input_metadata(op, die, sector, weights, port_work),
    )
    gm_handoff = 0 if arch.has_l0c_to_ub else fixpipe
    fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    fix_caps: tuple[PipeCapTerm, ...] = ()
    if fixpipe and fix_rate.found:
        tile_owners = _ceil_div(scan.largest, spec.s2_tile_size or ARCH22_K_PANEL_ROWS)
        active_aic = min(arch.aic_count, spec.query_tokens * max(1, tile_owners))
        chip_rate = arch.resolve_chip_rate(fix_rate.value, "per_aic", active_units=Slot.of(active_aic) if active_aic is not None else Slot())
        fix_caps = (PipeCapTerm("fixpipe", chip_rate / MS_PER_SECOND, rate_scope="chip_total"),)
    stages = [
        LeafStageSpec("load_index_inputs", hbm_accesses=inputs),
        LeafStageSpec("score_qk", ResourceWorkTerms(aic_flops=cube, mte1_bytes=query + key)),
        LeafStageSpec("score_handoff", ResourceWorkTerms(fixpipe_bytes=fixpipe), caps=fix_caps,
                      hbm_accesses=_access(die, "write", gm_handoff, sector)),
        LeafStageSpec("reduce_scores", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", reduction),)),
                      hbm_accesses=_access(die, "read", gm_handoff, sector)),
    ]
    if fused:
        blocks = _ceil_div(scan.largest, spec.block_size)
        sort_width = min(sort_tile, blocks if msa else scan.largest)
        stages += (
            LeafStageSpec("materialize_scores", hbm_accesses=_access(die, "write", spill, sector)),
            LeafStageSpec("load_scores", hbm_accesses=_access(die, "read", spill, sector)),
            _sort("select_topk", scan.candidates, sort_width, spec.query_tokens, hw, arch,
                  wave_passes=scan.sort_wave_passes, min_ops=sort32_topk_work(spec.query_tokens * heads, blocks) if msa and blocks else 0),
        )
    stages.append(LeafStageSpec("store_index_output", hbm_accesses=_index_output(
        op, die, sector, output, fused=fused, value_bytes=value_bytes,
    )))
    return tuple(stages), MemoryFootprintDelta(workspace_peak_bytes=gm_handoff + spill,
                                               l2_working_set_bytes=scan.aligned_key_bytes - reused), useful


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
_SCATTER_ARCH35_RESERVED_UB = 2 * 1024
_SCATTER_ARCH35_ALIGNMENT = 32


def _arch35_dual_queues(spec: CacheCommitKernelSpec, arch: DieMicroarchSpec, slot_width: int) -> bool:
    """TemplateNormal full-load path in scatter_pa_kv_cache_tiling_arch35.cpp."""
    size = spec.row_bytes // _SCATTER_KV_PLANES
    # Use the wider possible offset when only the slot map is bound.
    # Both widths give the same tiling for aligned, equal K/V rows.
    row = align_up(size, _SCATTER_ARCH35_ALIGNMENT) + slot_width + SLOT_INDEX_BYTES
    return spec.cache_layout in {"ND", "PA_BSND"} and row * _SCATTER_KV_PLANES < arch.ub_bytes - _SCATTER_ARCH35_RESERVED_UB


def _transfer_cache(
    op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv, die: int, sector: int,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    transfer = spec.transfer.value
    if not op.hccl_group.present or not hw.fabric.present or op.hccl_group.value.fabric_tier == FabricScope.INFER.value:
        raise ValueError("sparse_indexer_transfer_requires_fabric_group")
    group = op.hccl_group.value
    if not hw.fabric.value.tier(group.fabric_tier).found:
        raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
    route, wire = resolve_fabric_route(hw, group, local_die=die), transfer.wire_bytes
    source_port = _operand_port(op.input_ports, transfer.state_plane, "sparse_indices", "kv_cache", "cache")
    target_port = _operand_port(op.output_ports, transfer.state_plane, "sparse_indices", "kv_cache", "cache")
    is_tx = die in transfer.src_ranks and transfer.direction != StateDirection.HOST_TO_HBM.value
    is_rx = die in transfer.dst_ranks and transfer.direction != StateDirection.HBM_TO_HOST.value
    read = _access(die, "read", wire, sector, operand_port=source_port) if is_tx else ()
    write = _access(die, "write", wire, sector, operand_port=target_port) if is_rx else ()
    fallback_peer = next((r for r in route.ranks if r != die), die)
    tx_peer = next((r for r in transfer.dst_ranks if r in route.ranks and r != die), fallback_peer)
    rx_peer = next((r for r in transfer.src_ranks if r in route.ranks and r != die), fallback_peer)
    tx_flows = (DirectedPeerFlow(route.ranks.index(tx_peer), wire),) if (wire > 0 and (is_tx or not is_rx)) else ()
    rx_flows = (DirectedPeerFlow(route.ranks.index(rx_peer), wire),) if (wire > 0 and is_rx) else ()
    executor = resolve_hccl_executor(op, hw, route, collective="state_transfer", payload_bytes=wire, dtype=transfer.prefill_dtype)
    rd = WireRoundTraffic("transfer_index_cache", tx_flows, rx_flows, busiest_pair_bytes=wire,
                          busiest_endpoint_bytes=wire, wire_bytes=wire * (bool(tx_flows) + bool(rx_flows)))
    em = emit_wire_exchange_stages(route, executor, (rd,), WireExchangeOptions(
        collective="state_transfer", captured=(op.capture_mode == PlanCaptureMode.ACLGRAPH_FULL.value),
        charge_startup=False, charge_memory_copy=False,
    ))
    return (LeafStageSpec("load_cache_transfer", hbm_accesses=read), *em.stages,
            LeafStageSpec("land_cache_transfer", hbm_accesses=write)), MemoryFootprintDelta(workspace_peak_bytes=wire if write else 0)


def _cache_targets(
    op: PhysicalKernelOp, spec: CacheCommitKernelSpec, arch: DieMicroarchSpec, output: int, hit: int,
    *, paged_pair: bool, index_scatter: bool,
) -> tuple[DirectionalHbmAccess, ...]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    target_port = _operand_port(
        op.output_ports, spec.state_plane, "cache", "kv_cache", "index_cache", "key_cache", "key", "output",
    )
    if paged_pair and spec.cache_layout == PhysicalLayout.C8_MXFP.value and spec.tokens:
        # attention_c8_mxfp.py: scatter_pa_kv_cache writes only the two
        # payloads. K descale has its own scatter, V descale is prefilled.
        key_source = next((p for p in op.input_ports if p.port_name in {PhysicalPort.KEY.value, PhysicalPort.K.value}), None)
        payload = spec.tokens * spec.row_bytes
        # Each destination element occupies one byte, independent of
        # the source's width and of padding on its storage allocation.
        key_bytes = prod(key_source.logical_shape) if key_source is not None else payload // _SCATTER_KV_PLANES
        if not 0 < key_bytes < payload:
            raise ValueError("scatter_pa_mx_key_payload_extent_invalid")
        key_target = _operand_port((*op.output_ports, *op.input_ports), "key_cache", "key_out")
        val_target = _operand_port((*op.output_ports, *op.input_ports), "value_cache", "value_out")
        scales = output - payload
        target = (
            *_access(die, "write", key_bytes, sector, hit=min(key_bytes, hit),
                     operand_port=key_target if key_target.present else target_port),
            *_access(die, "write", payload - key_bytes, sector, hit=min(payload - key_bytes, max(0, hit - key_bytes)),
                     operand_port=val_target),
            *_access(die, "write", scales, sector, hit=max(0, hit - payload),
                     operand_port=_operand_port(op.output_ports, "key_scale", "scale_cache")),
        )
    elif (spec.index_write_kind in {IndexWrite.QUANTIZE.value, IndexWrite.MXFP4_QUANTIZE.value} and spec.scale_bytes_per_token
            and not spec.index_tail_rows):
        # Two independent page strides. In particular, a 128-channel MXFP4
        # index row stores 64 packed data bytes and four E8M0 group scales.
        payload = spec.tokens * spec.row_bytes
        scales = spec.tokens * spec.scale_bytes_per_token
        scale_port = _operand_port(op.output_ports, "scale_cache", "index_scales", "scales")
        if len(op.output_ports) == 1 and op.output_ports[0].scale_plane == ScaleFormat.PER_TOKEN_FP32.value:
            if op.output_ports[0].scale_bytes != scales:
                raise ValueError("index_cache_writer_scale_extent_mismatch")
            scale_port = target_port
        target = (
            *_access(die, "write", payload, sector, hit=min(payload, hit), operand_port=target_port),
            *_access(die, "write", scales, sector, hit=max(0, hit - payload), operand_port=scale_port),
        )
    else:
        target = _access(die, "write", output, sector, hit=hit, operand_port=target_port)
    if index_scatter or spec.index_write_kind == IndexWrite.MXFP4_QUANTIZE.value or (paged_pair and spec.cache_layout == PhysicalLayout.C8_MXFP.value):
        # Slots can be discontiguous. Preserve the actual copy size on MTE3,
        # charging transaction granularity only on a cold HBM service.
        target = tuple(replace(
            access, dram_service_bytes=align_up(access.miss_bytes, arch.hbm_burst_granule_bytes),
        ) for access in target)
    return target


def _cache(op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    roles = {port.port_name for port in op.input_ports}
    index_scatter = (
        op.abi_binding.implementation_id == NativeImplementation.SCATTER_ND_UPDATE_SK.value
        and {PhysicalPort.KEY_CACHE.value, PhysicalPort.SLOT_MAPPING.value} <= roles
        and op.logical_attrs.kv_plane_count == Slot.of(1)
    )
    single_plane = index_scatter or op.abi_binding.implementation_id == NativeImplementation.SCATTER_PA_CACHE.value or (
        spec.state_plane == CachePlane.INDEX_K.value and spec.index_write_kind == CacheWrite.SCATTER.value
        and op.logical_attrs.kv_plane_count == Slot.of(1)
    )
    if single_plane and (spec.tokens < 0 or (spec.tokens and spec.row_bytes <= 0)):
        raise ValueError("scatter_pa_cache_invalid_row_geometry")
    output = spec.tokens * (spec.row_bytes + spec.scale_bytes_per_token)
    if spec.index_tail_rows:
        output += ceil(spec.index_tail_rows * spec.index_payload_width * dtype_bytes(spec.source_dtype))
    l2_limit = _l2_residency_bytes(arch)
    if spec.transfer.present:
        return _transfer_cache(op, spec, hw, die, sector)
    resident = spec.folded_with_prolog or (_CSA2 in op.abi_binding.active_feature_flags and
                                          any(port.onchip_ub_resident for port in op.input_ports))
    paged_pair = not single_plane and spec.state_plane == CachePlane.GQA_KV.value and spec.variant == KernelVariant.SCATTER_PA_KV_CACHE.value
    sources = tuple(
        (port.physical_bytes + port.scale_bytes, Slot.of(PortName(port.port_name))) for port in op.input_ports
        if (not single_plane or port.port_name not in {OperandName.CACHE.value, OperandName.KV_CACHE.value, PhysicalPort.KEY_CACHE.value})
        and (not paged_pair or port.port_name not in {PhysicalPort.KEY_CACHE.value, PhysicalPort.VALUE_CACHE.value})
        and (not port.onchip_ub_resident or not resident)
    )
    port_bytes = sum(size for size, _ in sources)
    source_bytes = port_bytes if op.input_ports else output if not resident else 0
    slot_roles = {PhysicalPort.SLOT_MAPPING.value, OperandName.SLOT_INDICES.value, OperandName.SLOTS.value}
    if spec.index_write_kind == IndexWrite.MXFP4_QUANTIZE.value and roles.isdisjoint(slot_roles):
        # Each input row reads [page, offset] even if the mask suppresses
        # both writes. The op graph may carry this implicit slot table.
        source_bytes += spec.slot_count * SLOT_INDEX_BYTES
    hit = min(output, l2_limit) if spec.dest_l2_resident else 0
    target = _cache_targets(op, spec, arch, output, hit, paged_pair=paged_pair, index_scatter=index_scatter)
    source = tuple(access for size, port in sources for access in _access(die, "read", size, sector, operand_port=port))
    conversion = spec.conversion_work()
    arithmetic: tuple[LeafStageSpec, ...] = (LeafStageSpec("quantize_cache", ResourceWorkTerms(aiv_ops=conversion)),) if conversion else ()
    if output and (single_plane or (spec.state_plane == "gqa_kv"
                                     and op.abi_binding.implementation_id in _PAGED_KV_STORE_IDS)):
        planes = 1 if single_plane else _SCATTER_KV_PLANES
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        cores = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        # Both normal kernels assign a consecutive blockFactor of tokens
        # per core. The last active core may receive a shorter block.
        if paged_pair:
            active = _ceil_div(spec.tokens, _ceil_div(spec.tokens, len(cores)))
        else:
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
            if (paged_pair and hw.soc_arch == "A5" and slot_port is not None
                    and _arch35_dual_queues(spec, arch, slots // spec.tokens)):
                # DUAL_IN_OUT copies the same slot map into independent K and
                # V queues. The second load reuses the current block's slots.
                reads += _access(die, "read", slots, sector, hit=min(slots, l2_limit),
                                 operand_port=Slot.of(PortName(slot_port.port_name)))

        # Each K/V row issues a separate CopyOut. P04 and the scattered HBM
        # surface bound the MTE3 and DRAM portions independently.
        slot_row_bytes = (spec.row_bytes + spec.scale_bytes_per_token) / planes
        scatter = hw.gather_cold_bw(slot_row_bytes, scatter=True)
        store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
        caps: tuple[PipeCapTerm, ...] = (
            (PipeCapTerm("mte3", store.value * active / MS_PER_SECOND, rate_scope="chip_total"),) if store.found else ()
        )
        if scatter.found and output > hit:
            caps += (PipeCapTerm("hbm_w", scatter.value * active / (arch.aiv_count * MS_PER_SECOND)),)

        # The first cold CopyIn and queue turnaround precede the steady-state
        # row loop. Extra Arch22 blocking slot read and MTE fences are charged
        # at entry. Scalar CopyOut issue repeats for each row on the busiest core.
        cycle_ms = MS_PER_SECOND / arch.nominal_clock_hz if arch.nominal_clock_hz else 0.0
        entry_ms = _SCATTER_COLD_ENTRY_CYCLES * cycle_ms
        flag_ms = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(cycle_ms * NS_PER_MS) / NS_PER_MS
        if not arch.simt_supported:
            entry_ms += ARCH22_UNPIPELINED_ROW_TURN_FLAGS * flag_ms
        if paged_pair and spec.cache_layout == PhysicalLayout.C8_MXFP.value:
            planes = len(target)
            arithmetic = tuple(replace(stage, placement=(PipePlacement("aiv", owners),)) for stage in arithmetic)
        row_ms = planes * SCATTER_COPYOUT_SLOT_ISSUE_FLAGS_PER_ROW_PLANE * flag_ms
        return (
            LeafStageSpec("load_index_cache_source", hbm_accesses=reads,
                          placement=(PipePlacement("mte2_aiv", owners),), latency_ms=entry_ms, stage_role=StageRole.CACHE_LOAD),
            *arithmetic,
            LeafStageSpec("store_index_cache", hbm_accesses=target,
                          placement=(PipePlacement("mte3", owners),), caps=caps,
                          latency_ms=_ceil_div(spec.tokens, active) * row_ms, stage_role=StageRole.CACHE_STORE),
        ), MemoryFootprintDelta(l2_working_set_bytes=hit)
    owners = _aiv_owners(op, arch, max(1, spec.tokens, spec.index_input_rows))
    active = len(owners)
    if spec.variant == "index_cache_writer" and (work := spec.index_write_work()):
        arithmetic = (LeafStageSpec(
            "compute_index_cache", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work),)),
            placement=(PipePlacement("aiv", owners),), caps=_aiv_alu_caps(hw, arch, active),
        ),)
    return (
        LeafStageSpec(
            "load_index_cache_source",
            hbm_accesses=source + _access(die, "read", source_bytes - port_bytes, sector),
            placement=(PipePlacement("mte2_aiv", owners),),
            caps=_aiv_copy_caps(hw, arch, "read", active), stage_role=StageRole.CACHE_LOAD,
        ),
        *arithmetic,
        LeafStageSpec(
            "store_index_cache", hbm_accesses=target,
            placement=(PipePlacement("mte3", owners),),
            caps=_aiv_copy_caps(hw, arch, "write", active), stage_role=StageRole.CACHE_STORE,
        ),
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
    extended = tuple(term for stage in stages for term in stage.work.extended)
    link_tx = sum(term.amount for term in extended if term.pipe == "hccl_tx")
    link_rx = sum(term.amount for term in extended if term.pipe == "hccl_rx")
    link = sum(stage.work.hccl_bytes for stage in stages) + max(link_tx, link_rx)
    aiv_ops = sum(stage.work.aiv_ops for stage in stages)
    aicpu_ms = sum(stage.work.aicpu_ms for stage in stages)
    if aicpu_ms:
        read += round(sum(stage.work.hbm_read_bytes for stage in stages))
        write += round(sum(stage.work.hbm_write_bytes for stage in stages))
    work = ResourceWorkTerms(aicpu_ms=aicpu_ms, aic_flops=cube, aiv_ops=aiv_ops, aiv_ops_by_dtype=vector,
                             hbm_read_bytes=read, hbm_write_bytes=write,
                             fixpipe_bytes=fixpipe, hccl_bytes=link, l2_bytes=hits,
                             mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
                             mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
                             mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
                             mte3_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"),
                             extended=extended)
    vector_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
    cube_us = sum(flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in cube)
    fixpipe_us = fixpipe * 1e6 / arch.chip_pipe_rate("fixpipe") if fixpipe else 0.0
    mte1_us = work.mte1_bytes * 1e6 / arch.chip_pipe_rate("mte1") if work.mte1_bytes else 0.0
    compute_us = max(cube_us, vector_us, fixpipe_us, mte1_us, aicpu_ms * MS_PER_SECOND)
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
    link_us = 0.0
    if link and op.hccl_group.present and hw.fabric.present:
        group = op.hccl_group.value
        if group.fabric_tier == "infer":
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        if not hw.fabric.value.tier(group.fabric_tier).found:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        route = resolve_fabric_route(hw, group, local_die=op.occurrence_key[2])
        link_us = link / (route.endpoint_peak_gbps * 1_000.0)
    core: CoreType = "AICPU" if aicpu_ms else "HCCL" if link else "MIX" if cube and (vector or aiv_ops) else "AIC" if cube else "AIV"
    abi = op.abi_binding
    capture = op.capture_eligibility.value_or(CaptureEligibility(
        op.capture_mode != "eager", op.capture_mode,
        "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
    ))
    invocation = "aicpu" if aicpu_ms else "cube" if cube else "vector"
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


def _port_accesses(
    ports: tuple[tuple[PortName, TensorPortContract], ...], die: int, direction: Literal["read", "write"], sector: int,
) -> tuple[DirectionalHbmAccess, ...]:
    return tuple(
        access
        for port_name, port in ports
        if not port.onchip_ub_resident and (port.physical_bytes + port.scale_bytes) > 0
        for access in _access(die, direction, port.physical_bytes + port.scale_bytes, sector,
                              operand_port=Slot.of(port_name))
    )


def _aiv_io_stages(
    reads: tuple[DirectionalHbmAccess, ...], compute: tuple[LeafStageSpec, ...],
    writes: tuple[DirectionalHbmAccess, ...], hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, owners: tuple[int, ...],
) -> tuple[LeafStageSpec, ...]:
    active = len(owners)
    stages: list[LeafStageSpec] = []
    if reads:
        stages.append(LeafStageSpec(
            "load_index_prep_inputs", hbm_accesses=reads,
            placement=(PipePlacement("mte2_aiv", owners),), caps=_aiv_copy_caps(hw, arch, "read", active),
        ))
    stages.extend(compute)
    if writes:
        stages.append(LeafStageSpec(
            "store_index_prep_outputs", hbm_accesses=writes,
            placement=(PipePlacement("mte3", owners),), caps=_aiv_copy_caps(hw, arch, "write", active),
        ))
    return tuple(stages) or (LeafStageSpec("index_prep_empty", placement=(PipePlacement("aiv", owners),)),)


def _vector_ssa_stages(
    op: PhysicalKernelOp, program: VectorSemantics, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    elements = max((prod(term.iteration_shape) for term in program.terms), default=0)
    quantum = max((term.reduction_extent for term in program.terms), default=1)
    units = program.independent_rows or _ceil_div(elements, max(1, quantum))
    if not program.independent_rows and quantum <= 1:
        units = min(units, _ceil_div(elements, _INDEX_PREP_TILE_ELEMS))
    owners = _aiv_owners(op, arch, units)
    compute_stages, _, _ = vector_term_stages(program.terms, hw, owners)
    reads = _port_accesses(program.inputs, die, "read", sector)
    writes = _port_accesses(program.outputs, die, "write", sector)
    return _aiv_io_stages(reads, compute_stages, writes, hw, arch, owners), MemoryFootprintDelta(
        ub_peak_bytes=vector_program_ub_peak(program, len(owners), arch.ub_bytes),
    )


def _candidate_merge_stages(
    op: PhysicalKernelOp, merge: CandidateMergeParams, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    owners = _aiv_owners(op, arch, merge.tile_rows)
    active = len(owners)
    read_bytes, write_bytes, merge_ops = merge.work()
    in_port = Slot.of(PortName(op.input_ports[0].port_name)) if len(op.input_ports) == 1 else EMPTY_SLOT
    out_port = Slot.of(PortName(op.output_ports[0].port_name)) if len(op.output_ports) == 1 else EMPTY_SLOT
    workspace = l2_hit = 0
    unpack_accesses: tuple[DirectionalHbmAccess, ...] = ()
    if merge.route == "full_sort":
        workspace = merge.tile_rows * merge.top_k * _SCORE_INDEX_BYTES * merge.peers
        l2_hit = workspace if workspace <= _l2_residency_bytes(arch) else 0
        read_bytes, write_bytes = max(0, read_bytes - workspace), max(0, write_bytes - workspace)
        unpack_accesses = (*_access(die, "write", workspace, sector, hit=l2_hit),
                           *_access(die, "read", workspace, sector, hit=l2_hit))
    sort_ms = _sort_latency_ms(merge.tile_rows * merge.top_k * merge.peers, hw, arch, active) if merge.route == "full_sort" else 0.0
    read_caps, write_caps = _aiv_copy_caps(hw, arch, "read", active), _aiv_copy_caps(hw, arch, "write", active)
    alu_caps = _aiv_alu_caps(hw, arch, active)
    merge_placement = (
        (PipePlacement("aiv", owners), PipePlacement("mte2_aiv", owners), PipePlacement("mte3", owners))
        if unpack_accesses else (PipePlacement("aiv", owners),)
    )
    stages = (
        LeafStageSpec("load_candidates", hbm_accesses=_access(die, "read", read_bytes, sector, operand_port=in_port),
                      placement=(PipePlacement("mte2_aiv", owners),), caps=read_caps),
        LeafStageSpec("merge_candidates",
                      ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", merge_ops),)) if merge_ops else ResourceWorkTerms(),
                      hbm_accesses=unpack_accesses, placement=merge_placement,
                      caps=(*alu_caps, *read_caps, *write_caps) if unpack_accesses else alu_caps,
                      latency_ms=sort_ms, latency_from_first_service=True),
        LeafStageSpec("store_merged_indices", hbm_accesses=_access(die, "write", write_bytes, sector, operand_port=out_port),
                      placement=(PipePlacement("mte3", owners),), caps=write_caps),
    )
    return stages, MemoryFootprintDelta(workspace_peak_bytes=workspace, l2_working_set_bytes=l2_hit)


def _index_prep_stages(
    op: PhysicalKernelOp, spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    symbol, implementation = op.abi_binding.aclnn_symbol, op.abi_binding.implementation_id
    out_shape = op.output_ports[0].logical_shape if op.output_ports else ()
    rows = spec.rows or (out_shape[0] if out_shape else 0)
    width = spec.width or (prod(out_shape[1:]) if len(out_shape) > 1 else 0)
    elements, owners = rows * width, _aiv_owners(op, arch, rows)
    reads = _port_accesses(tuple((PortName(p.port_name), p) for p in op.input_ports), die, "read", sector)
    writes = _port_accesses(tuple((PortName(p.port_name), p) for p in op.output_ports), die, "write", sector)
    is_sharded = implementation in {"_prepare_local_sort_inputs", "_pack_candidates", "_pack_sorted_candidates"}
    if not reads and elements:
        in_bytes = elements * (_INDEX_BYTES + ceil(dtype_bytes(spec.input_dtype))) if is_sharded else _bytes(rows, width, spec.input_dtype)
        reads = _access(die, "read", in_bytes, sector)
    if symbol == "_pack_qsa_group_indices_kernel" and elements and not any(
        port.port_name in {"indices", "sparse_indices", "group_indices", "output"}
        or (len(port.logical_shape) >= 2 and port.dtype == "int32")
        for port in op.input_ports
    ):
        reads += _access(die, "read", elements * _INDEX_BYTES, sector)
    if not writes and elements:
        writes = _access(die, "write", elements * _SCORE_INDEX_BYTES if is_sharded else _bytes(rows, width, spec.output_dtype), sector)

    compute: list[LeafStageSpec] = []
    if implementation == "_pack_sorted_candidates" or symbol == "_pack_sorted_candidates":
        score_port = next(
            (port for port in op.input_ports if port.port_name in _SCORE_PORT_NAMES),
            op.input_ports[1] if len(op.input_ports) > 1 else None,
        )
        score_dtype = score_port.dtype if score_port is not None else spec.input_dtype
        score_bits = _BF16_BIT_WIDTH if score_dtype in {"bf16", "bfloat16", "fp16", "float16"} else _FP32_BIT_WIDTH
        radix_passes = _ceil_div(_SHARDED_RADIX_ID_BITS + score_bits, _SHARDED_RADIX_DIGIT_BITS)
        log_k = max(1, (max(2, width) - 1).bit_length())
        sort_ops = elements * radix_passes * ((log_k * (log_k + 1)) / 2 + _SHARDED_RADIX_GATHER_STREAMS)
        if sort_ops:
            compute.append(_aiv_alu_stage(
                "sort_local_candidates", sort_ops, hw, arch, owners,
                latency_ms=_sort_latency_ms(elements * radix_passes, hw, arch, len(owners)),
            ))
        if elements:
            compute.append(_aiv_alu_stage("pack_sorted_candidates", elements * _SHARDED_PACK_OPS_PER_ELEM, hw, arch, owners))
    elif implementation == "_prepare_local_sort_inputs" or symbol == "_prepare_local_sort_inputs":
        if elements:
            compute.append(_aiv_alu_stage("prepare_local_sort_inputs", elements * _SHARDED_PREPARE_OPS_PER_ELEM, hw, arch, owners))
    elif implementation == "_pack_candidates" or symbol == "_pack_candidates":
        if elements:
            compute.append(_aiv_alu_stage("pack_candidates", elements * _SHARDED_PACK_OPS_PER_ELEM, hw, arch, owners))
    elif symbol == "_prepare_indexer_indices_kernel":
        in_elems = prod(op.input_ports[0].logical_shape) if op.input_ports and op.input_ports[0].logical_shape else elements
        if in_elems:
            compute.append(_aiv_alu_stage("prepare_candidate_blocks", in_elems * _CANDIDATE_BLOCK_OPS_PER_ELEM, hw, arch, owners))
    elif symbol in {"_pack_qsa_group_indices_kernel", "_pack_indices_kernel"}:
        if elements:
            compute.append(_aiv_alu_stage("pack_index_entries", elements * _QSA_PACK_OPS_PER_ELEM, hw, arch, owners))
    elif symbol == "_fold_indexer_rows":
        if elements:
            compute.append(_aiv_alu_stage("fold_indexer_rows", elements, hw, arch, owners))
    else:
        raise ValueError(f"sparse_indexer_unsupported_binding:{op.spec.kind}:{implementation}")
    return _aiv_io_stages(reads, tuple(compute), writes, hw, arch, owners), MemoryFootprintDelta()


@dataclass(frozen=True, slots=True)
class SparseIndexerLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        unsupported = op.abi_binding.active_feature_flags - SPARSE_INDEXER_LEAF.declared_feature_flags
        if unsupported:
            raise UnmodeledCapabilityError(
                capability="sparse_indexer", entry=op.occurrence_key[3],
                code="sparse_indexer_unsupported_feature_flags", message=f"{sorted(unsupported)}",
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
            case CacheCommitKernelSpec(transfer=Slot(entries=())) as spec if (
                implementation in _CACHE_WRITER_IDS or op.abi_binding.aclnn_symbol == "_fold_indexer_rows"
            ):
                stages, memory = _cache(op, spec, hw, arch)
            case CacheCommitKernelSpec() as spec if spec.transfer.present and implementation == _CACHE_EXCHANGE_ID:
                stages, memory = _cache(op, spec, hw, arch)
            case VectorNormKernelSpec() if op.abi_binding.aclnn_symbol in _METADATA_IDS or implementation in _METADATA_IDS:
                stages, memory = _metadata(op, hw), MemoryFootprintDelta()
            case SparseIndexerKernelSpec() as spec if op.abi_binding.aclnn_symbol in _KEYPOOL_IDS or implementation in _KEYPOOL_IDS:
                stages, memory = _key_pool(op, spec, hw, arch)
                useful = ((_precision(spec.query_dtype), 4 * spec.query_tokens * spec.index_dim * spec.scanned_rows),)
            case SparseIndexerKernelSpec() as spec if implementation == TRITON_POOL_SCORE:
                stages, memory = triton_pool_score(op, spec, hw, arch)
            case (SparseIndexerKernelSpec() | VectorNormKernelSpec()) as comp_spec if (
                implementation in _ALL_COMPRESSOR_IDS or op.abi_binding.aclnn_symbol in _ALL_COMPRESSOR_IDS
            ):
                stages, memory, useful = _compressor(op, comp_spec, hw, arch)
            case VectorNormKernelSpec(vector_terms=Slot(entries=(VectorSemantics() as vec_prog,))):
                stages, memory = _vector_ssa_stages(op, vec_prog, hw, arch)
            case VectorNormKernelSpec(candidate_merge=Slot(entries=(CandidateMergeParams() as merge,))):
                stages, memory = _candidate_merge_stages(op, merge, hw, arch)
            case VectorNormKernelSpec() as spec if implementation in _INDEX_PREPARATION_IDS:
                stages, memory = _index_prep_stages(op, spec, hw, arch)
            case SparseIndexerKernelSpec() as spec if implementation not in _CACHE_WRITER_IDS | {_REMAP_ID, _CACHE_EXCHANGE_ID}:
                stages, memory, useful = _score(op, spec, hw, arch)
            case _:
                raise ValueError(f"sparse_indexer_unsupported_binding:{op.spec.kind}:{implementation}")
        return _program(op, hw, arch, stages, memory, useful)


SPARSE_INDEXER_LEAF = LeafKernelDescriptor(
    family_name="sparse_indexer", supported_spec_kinds=frozenset({"sparse_indexer", "cache_commit", "vector_norm"}),
    owned_implementation_ids=_SCORE_IDS | _CACHE_WRITER_IDS | _INDEX_PREPARATION_IDS | _ALL_COMPRESSOR_IDS | {
        _REMAP_ID, _CACHE_EXCHANGE_ID, TRITON_POOL_SCORE,
    },
    kernel=SparseIndexerLeaf(), declared_feature_flags=frozenset({_SHARDED, _ONLINE_TOPK, _CSA2, "sparse_kv_offload"}),
    upstream_sources=("ops-transformer/attention/lightning_indexer", "ops-transformer/attention/quant_lightning_indexer",
                      "ops/triton/sparse_index_remap.py", "ops/triton/glm5_next_lightning_indexer.py"),
)
