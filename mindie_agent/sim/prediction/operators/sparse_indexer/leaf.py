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
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    DirectedPeerFlow,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.vector.leaf import (
    vector_program_ub_peak,
    vector_term_stages,
)
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, align_up, dtype_bytes
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .index_traffic import (
    _ACC_BYTES,
    _CUBE_ROW_ALIGNMENT,
    _FLOPS_PER_TERAFLOP,
    _INDEX_BYTES,
    _MERGE_BUFFERS,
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
    _sort_latency_ms,
)
from .lightning import (
    ARCH35_V1_RADIX_PASSES,
    _arch22_lightning,
    _arch35_groups,
    _arch35_lightning,
    _arch35_trunk_len,
    _cube_read_caps,
    _quant_v2_reduction_score,
    _radix_topk_ops,
)
from .scheduling import V1_TOPK_LIMIT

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
_QUANT_COMPRESSOR_IDS = frozenset({
    "QuantCompressor",
    f"{cann_symbols.CANN_ENTRY_PREFIX}QuantCompressor",
})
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
    "cann_indexer_quant_cache_c8", "_cache_update_kernel", "_write_keypool_caches_kernel", "index_scale_scatter",
    "_update_decode", "_update_prefill", "_update_verify", "_write_mxfp4_indexer_cache_kernel",
} | _PAGED_KV_STORE_IDS
_CACHE_EXCHANGE_ID = "OffloadKVExchangeKernel"
_REMAP_ID = "_remap_sort"

# Native KeyPool MM1 tiles and per-element ring normalization arithmetic.
_KEYPOOL_M_TILE = 256
_KEYPOOL_N_TILE = 128
_KEYPOOL_RING_OPS = 8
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

# Fused Compressor / QuantCompressor tiling, workspace, and arithmetic constants
# (ops-transformer/experimental/attention/{compressor,quant_compressor}).
_COMPRESSOR_A3_FULL_M_BASE = 128
_COMPRESSOR_A5_M_BASE = 256
_COMPRESSOR_A3_NORMAL_D_BASE = 64
_COMPRESSOR_A5_NORMAL_D_BASE_NUM = 128
_COMPRESSOR_FULL_LOAD_N_BASE = 256
_COMPRESSOR_DB_RATIO = 2
_COMPRESSOR_N_SYNC_BLOCKS = 2
_COMPRESSOR_RING_OPS = 8
_COMPRESSOR_RMSNORM_OPS = 6
_COMPRESSOR_ROPE_OPS = 6
_COMPRESSOR_DEQUANT_OPS = 2
_COMPRESSOR_PAIR_STREAMS = 2
_COMPRESSOR_FULL_LOAD_MAX_SEQ_A3 = 16
_COMPRESSOR_FULL_LOAD_MAX_TOK_A3 = 128
_COMPRESSOR_FULL_LOAD_MAX_SEQ_A5 = 4
_COMPRESSOR_FULL_LOAD_MAX_TOK_A5 = 256
_COMPRESSOR_INT8_K_ALIGN = 32
_COMPRESSOR_DEFAULT_RATIO = 4
_COMPRESSOR_DUAL_GEMM_FLOP_FACTOR = 4  # 2 GEMMs (w_kv + w_gate) x 2 FLOPs/MAC.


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
            *_input_metadata(op, die, sector, weights, pages),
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


def _find_port(ports: tuple[TensorPortContract, ...], *names: str) -> TensorPortContract | None:
    return next((port for port in ports if port.port_name in names), None)


def _compressor(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec | VectorNormKernelSpec,
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Fused Cube+Vector Compressor / QuantCompressor (and AIV-only pool fallback) physics."""
    quantized = (
        op.abi_binding.implementation_id in _QUANT_COMPRESSOR_IDS
        or op.abi_binding.aclnn_symbol in _QUANT_COMPRESSOR_IDS
    )
    if quantized and not arch.has_l0c_to_ub:
        raise UnmodeledCapabilityError(
            capability="QuantCompressor", entry=op.occurrence_key[3],
            code="quant_compressor_requires_arch35",
            message="QuantCompressor requires Ascend A5 (Arch35) hardware",
        )
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    wkv_port = _find_port(op.input_ports, "w_kv", "wkv", "weight_kv")
    wgate_port = _find_port(op.input_ports, "w_gate", "wgate", "weight_gate")
    x_port = _find_port(op.input_ports, "x", "input", "hidden_states")
    out_port = _find_port(op.output_ports, "cmp_kv", "compressed_out", "output", "out")
    state_in_port = _find_port(op.input_ports, "state_cache", "state", "ring_state")
    state_out_port = _find_port(op.output_ports, "state_cache", "cache_out", "kv_cache")
    ape_port = _find_port(op.input_ports, "ape")
    norm_port = _find_port(op.input_ports, "norm_weight", "gamma")
    rope_sin_port = _find_port(op.input_ports, "rope_sin", "sin")
    rope_cos_port = _find_port(op.input_ports, "rope_cos", "cos")

    pool_params = None
    spec_output_dtype = spec.output_dtype
    match spec:
        case SparseIndexerKernelSpec():
            tokens = spec.query_tokens
            head_dim = spec.index_dim
            hidden = (
                x_port.logical_shape[-1] if x_port is not None and x_port.logical_shape
                else wkv_port.logical_shape[-1] if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else spec.scanned_rows
            )
            coff = (
                max(1, wkv_port.logical_shape[0] // max(1, head_dim))
                if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else max(1, spec.index_heads)
            )
            cmp_ratio = max(1, spec.compress_ratio)
            batch = max(1, len(spec.request_spans) or spec.batch_size)
            completed_rows = (
                prod(out_port.logical_shape[:-1]) if out_port is not None and len(out_port.logical_shape) >= 2
                else sum((ctx + q) // cmp_ratio - ctx // cmp_ratio for q, ctx in spec.request_spans)
                if spec.request_spans else max(1, _ceil_div(tokens, cmp_ratio))
            )
            in_dtype = str(spec.query_dtype)
            weight_dtype = str(wkv_port.dtype if wkv_port is not None else (spec.cache_dtype if quantized else spec.query_dtype))
            out_dtype = str(out_port.dtype if out_port is not None else (spec.query_dtype if spec_output_dtype == "int32" else spec_output_dtype))
            fused_cube = hidden > 0
        case VectorNormKernelSpec():
            pool_params = spec.compression_pool.value if spec.compression_pool.present else None
            tokens = (
                prod(x_port.logical_shape[:-1]) if x_port is not None and len(x_port.logical_shape) >= 2
                else max(spec.rows, pool_params.completed_rows if pool_params is not None else 0)
            )
            head_dim = pool_params.width if pool_params is not None else spec.width
            hidden = (
                x_port.logical_shape[-1] if x_port is not None and len(x_port.logical_shape) >= 2 and wkv_port is not None
                else wkv_port.logical_shape[-1] if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else 0
            )
            coff = (
                pool_params.expansion if pool_params is not None
                else max(1, wkv_port.logical_shape[0] // max(1, head_dim))
                if wkv_port is not None and len(wkv_port.logical_shape) >= 2 else 1
            )
            cmp_ratio = pool_params.ratio if pool_params is not None else _COMPRESSOR_DEFAULT_RATIO
            batch = max(
                1,
                x_port.logical_shape[0] if x_port is not None and len(x_port.logical_shape) == 3
                else op.logical_attrs.sequence_count.value_or(1),
            )
            completed_rows = (
                pool_params.completed_rows if pool_params is not None
                else prod(out_port.logical_shape[:-1]) if out_port is not None and len(out_port.logical_shape) >= 2
                else max(1, tokens)
            )
            in_dtype = str(spec.input_dtype)
            weight_dtype = str(wkv_port.dtype if wkv_port is not None else spec.input_dtype)
            out_dtype = str(out_port.dtype if out_port is not None else spec_output_dtype)
            fused_cube = hidden > 0 and wkv_port is not None

    if min(tokens, head_dim, coff, cmp_ratio) <= 0:
        raise ValueError("compressor_requires_positive_geometry")

    paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0) / NS_PER_MS
    aiv_barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    aic_barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(aiv_barrier_ms * NS_PER_MS) / NS_PER_MS

    if not fused_cube:
        # Projection-decoupled Compressor (AIV ring-pool + RMSNorm + HBM read/write).
        owners = _aiv_owners(op, arch, max(1, completed_rows, tokens))
        active_aiv = len(owners)
        ring_bytes = max(1, completed_rows) * cmp_ratio * _COMPRESSOR_PAIR_STREAMS * coff * head_dim * _ACC_BYTES
        reads = _port_accesses(tuple((PortName(p.port_name), p) for p in op.input_ports), die, "read", sector)
        if not reads:
            reads = _access(die, "read", _bytes(tokens, coff * head_dim * _COMPRESSOR_PAIR_STREAMS, in_dtype), sector)
        if state_in_port is None:
            reads += _access(die, "read", ring_bytes, sector)
        writes = _port_accesses(tuple((PortName(p.port_name), p) for p in op.output_ports), die, "write", sector)
        if not writes:
            writes = _access(die, "write", _bytes(completed_rows, head_dim, out_dtype), sector)
        if state_out_port is None:
            writes += _access(die, "write", ring_bytes, sector)
        pool_ops = float(pool_params.arithmetic()) if pool_params is not None else float(
            tokens * cmp_ratio * coff * head_dim * _COMPRESSOR_RING_OPS
        )
        norm_ops = float(0 if quantized else completed_rows * head_dim * _COMPRESSOR_RMSNORM_OPS)
        aiv_read_caps = _aiv_copy_caps(hw, arch, "read", active_aiv)
        aiv_write_caps = _aiv_copy_caps(hw, arch, "write", active_aiv)
        aiv_alu_caps = _aiv_alu_caps(hw, arch, active_aiv)
        stages_aiv = (
            LeafStageSpec(
                "compressor_ring_pool",
                ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", pool_ops + norm_ops),)),
                hbm_accesses=(*reads, *writes),
                placement=(PipePlacement("mte2_aiv", owners), PipePlacement("aiv", owners), PipePlacement("mte3", owners)),
                caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
            ),
            LeafStageSpec("compressor_vec_sync", stage_role=StageRole.SYNC, latency_ms=aiv_barrier_ms),
        )
        return stages_aiv, MemoryFootprintDelta(), ()

    # Full fused Cube + Vector Compressor / QuantCompressor (A3 & A5).
    precision = _precision(in_dtype)
    used_aic = len(aics)
    seq_per_req = _ceil_div(tokens, batch)
    full_load = (
        (seq_per_req <= _COMPRESSOR_FULL_LOAD_MAX_SEQ_A5 and tokens <= _COMPRESSOR_FULL_LOAD_MAX_TOK_A5)
        if arch.has_l0c_to_ub
        else (seq_per_req <= _COMPRESSOR_FULL_LOAD_MAX_SEQ_A3 and tokens <= _COMPRESSOR_FULL_LOAD_MAX_TOK_A3)
    )
    m_base = (
        _COMPRESSOR_A5_M_BASE if arch.has_l0c_to_ub
        else (_COMPRESSOR_A3_FULL_M_BASE if full_load or coff == 2 else _COMPRESSOR_A5_M_BASE)
    )
    d_base_raw = (
        _COMPRESSOR_FULL_LOAD_N_BASE // (coff * 2) if full_load
        else (_COMPRESSOR_A5_NORMAL_D_BASE_NUM // coff if arch.has_l0c_to_ub else _COMPRESSOR_A3_NORMAL_D_BASE)
    )
    d_base = max(1, min(head_dim, d_base_raw))
    d_base_num = _ceil_div(head_dim, d_base)
    m_base_num = _ceil_div(tokens, m_base)
    core_group_num = max(1, used_aic // d_base_num)
    k_base_num = core_group_num if (d_base_num * m_base_num < used_aic and d_base_num <= used_aic) else 1
    m_loop_num = 1 if k_base_num > 1 else _ceil_div(m_base_num, core_group_num)
    active_aic = min(used_aic, d_base_num * (k_base_num if k_base_num > 1 else m_base_num))
    active_aiv = min(len(aivs), max(1, 2 * active_aic))
    cube_owners = aics[:active_aic]
    vec_owners = aivs[:active_aiv]

    k_align = _COMPRESSOR_INT8_K_ALIGN if _payload_bytes(1, in_dtype) == 1 else _CUBE_ROW_ALIGNMENT
    useful_flops = float(_COMPRESSOR_DUAL_GEMM_FLOP_FACTOR * tokens * hidden * coff * head_dim)
    cube_flops = float(
        _COMPRESSOR_DUAL_GEMM_FLOP_FACTOR * align_up(tokens, _CUBE_ROW_ALIGNMENT)
        * align_up(hidden, k_align)
        * align_up(coff * head_dim, _CUBE_ROW_ALIGNMENT)
    )

    # Both A3 and A5 route Cube MM1 (KV + Gate) partials through FP32 GM workspace.
    mm1_per_group_bytes = m_base * head_dim * coff * _ACC_BYTES
    mm1_ws_peak = 2 * _COMPRESSOR_DB_RATIO * core_group_num * mm1_per_group_bytes
    tail_cache_peak = (2 * _COMPRESSOR_DB_RATIO * cmp_ratio * head_dim * _ACC_BYTES) if coff == 2 else 0
    vec1_res_peak = (
        0 if quantized
        else _COMPRESSOR_DB_RATIO * core_group_num * m_base * head_dim * _COMPRESSOR_N_SYNC_BLOCKS * _ACC_BYTES
    )
    ws_peak = mm1_ws_peak + tail_cache_peak + vec1_res_peak

    mm1_handoff_bytes = 2 * k_base_num * tokens * coff * head_dim * _ACC_BYTES
    vec1_handoff_bytes = 0 if quantized else completed_rows * head_dim * _ACC_BYTES

    x_bytes = x_port.physical_bytes if x_port is not None else _bytes(tokens, hidden, in_dtype)
    w_kv_bytes = wkv_port.physical_bytes if wkv_port is not None else _bytes(coff * head_dim, hidden, weight_dtype)
    w_gate_bytes = wgate_port.physical_bytes if wgate_port is not None else _bytes(coff * head_dim, hidden, weight_dtype)
    scale_bytes = sum(p.physical_bytes for p in op.input_ports if "scale" in p.port_name)
    ring_bytes = (
        state_in_port.physical_bytes if state_in_port is not None
        else tokens * cmp_ratio * _COMPRESSOR_PAIR_STREAMS * coff * head_dim * _ACC_BYTES
    )
    ape_bytes = ape_port.physical_bytes if ape_port is not None else cmp_ratio * coff * head_dim * _ACC_BYTES
    norm_weight_bytes = (
        0 if quantized else (norm_port.physical_bytes if norm_port is not None else _bytes(1, head_dim, out_dtype))
    )
    has_rope = (not quantized) and (rope_sin_port is not None or rope_cos_port is not None)
    rope_bytes = (
        (rope_sin_port.physical_bytes if rope_sin_port is not None else 0)
        + (rope_cos_port.physical_bytes if rope_cos_port is not None else 0)
    ) if has_rope else 0
    out_bytes = out_port.physical_bytes if out_port is not None else _bytes(completed_rows, head_dim, out_dtype)

    l2_cap = _l2_residency_bytes(arch)
    ws_live = mm1_handoff_bytes + vec1_handoff_bytes
    inputs_total = x_bytes + w_kv_bytes + w_gate_bytes + scale_bytes
    ws_resident = (ws_live + inputs_total) <= l2_cap
    ws_hit = mm1_handoff_bytes if ws_resident else 0
    vec1_hit = vec1_handoff_bytes if ws_resident else 0

    cube_caps = _cube_read_caps(hw, active_aic)
    fix_rate = _primitive_rate(hw, "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    if fix_rate > 0:
        cube_caps += (PipeCapTerm("fixpipe", fix_rate * active_aic / MS_PER_SECOND),)
    fix_setup_ms = _primitive_rate(hw, "P03_fixpipe", "setup_ns") / NS_PER_MS
    aiv_read_caps = _aiv_copy_caps(hw, arch, "read", active_aiv)
    aiv_write_caps = _aiv_copy_caps(hw, arch, "write", active_aiv)
    aiv_alu_caps = _aiv_alu_caps(hw, arch, active_aiv)

    x_op_port = Slot.of(PortName(x_port.port_name)) if x_port is not None else EMPTY_SLOT
    wkv_op_port = Slot.of(PortName(wkv_port.port_name)) if wkv_port is not None else EMPTY_SLOT
    wgate_op_port = Slot.of(PortName(wgate_port.port_name)) if wgate_port is not None else EMPTY_SLOT
    state_in_op_port = Slot.of(PortName(state_in_port.port_name)) if state_in_port is not None else EMPTY_SLOT
    state_out_op_port = Slot.of(PortName(state_out_port.port_name)) if state_out_port is not None else EMPTY_SLOT
    ape_op_port = Slot.of(PortName(ape_port.port_name)) if ape_port is not None else EMPTY_SLOT
    norm_op_port = Slot.of(PortName(norm_port.port_name)) if norm_port is not None else EMPTY_SLOT
    out_op_port = Slot.of(PortName(out_port.port_name)) if out_port is not None else EMPTY_SLOT

    splitk_reduce_ops = (k_base_num - 1) * 2 * tokens * coff * head_dim
    dequant_ops = (_COMPRESSOR_DEQUANT_OPS * tokens * coff * head_dim) if quantized else 0
    ring_ops = tokens * cmp_ratio * coff * head_dim * _COMPRESSOR_RING_OPS
    vec1_ops = float(splitk_reduce_ops + dequant_ops + ring_ops)
    vec2_ops = 0.0 if quantized else float(
        completed_rows * head_dim * (_COMPRESSOR_RMSNORM_OPS + (_COMPRESSOR_ROPE_OPS if has_rope else 0))
    )

    cube_stage = LeafStageSpec(
        "compressor_cube_proj",
        ResourceWorkTerms(
            aic_flops=((precision, cube_flops),),
            mte1_bytes=x_bytes * d_base_num + w_kv_bytes + w_gate_bytes,
            fixpipe_bytes=mm1_handoff_bytes,
        ),
        hbm_accesses=(
            *_access(die, "read", x_bytes, sector, cube=True, operand_port=x_op_port),
            *_access(die, "read", w_kv_bytes, sector, cube=True, operand_port=wkv_op_port),
            *_access(die, "read", w_gate_bytes, sector, cube=True, operand_port=wgate_op_port),
            *(replace(a, copy_pipe="fixpipe") for a in _access(die, "write", mm1_handoff_bytes, sector, hit=ws_hit)),
        ),
        placement=(PipePlacement("aic", cube_owners), PipePlacement("mte1", cube_owners),
                   PipePlacement("mte2_aic", cube_owners), PipePlacement("fixpipe", cube_owners)),
        caps=cube_caps,
        latency_ms=m_loop_num * fix_setup_ms, latency_from_first_service=True,
    )
    cv_sync_stage = LeafStageSpec(
        "compressor_cv_sync",
        stage_role=StageRole.SYNC,
        latency_ms=m_loop_num * (aic_barrier_ms + paired_ms + aiv_barrier_ms + paired_ms),
    )
    vec1_writes = (
        *_access(die, "write", ring_bytes, sector, operand_port=state_out_op_port),
        *(
            _access(die, "write", out_bytes, sector, operand_port=out_op_port)
            if quantized else _access(die, "write", vec1_handoff_bytes, sector, hit=vec1_hit)
        ),
    )
    vec1_stage = LeafStageSpec(
        "compressor_ring_pool",
        ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", vec1_ops),)),
        hbm_accesses=(
            *_access(die, "read", mm1_handoff_bytes, sector, hit=ws_hit),
            *_access(die, "read", scale_bytes, sector),
            *_access(die, "read", ring_bytes, sector, operand_port=state_in_op_port),
            *_access(die, "read", ape_bytes, sector, operand_port=ape_op_port),
            *vec1_writes,
        ),
        placement=(PipePlacement("mte2_aiv", vec_owners), PipePlacement("aiv", vec_owners),
                   PipePlacement("mte3", vec_owners)),
        caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
    )
    stages: list[LeafStageSpec] = [cube_stage, cv_sync_stage, vec1_stage]
    if not quantized:
        sync_rounds = max(1, _ceil_div(m_loop_num, _COMPRESSOR_N_SYNC_BLOCKS))
        stages.append(LeafStageSpec(
            "compressor_vec_sync", stage_role=StageRole.SYNC, latency_ms=sync_rounds * aiv_barrier_ms,
        ))
        stages.append(LeafStageSpec(
            "compressor_norm_rope",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", vec2_ops),)) if vec2_ops else ResourceWorkTerms(),
            hbm_accesses=(
                *_access(die, "read", vec1_handoff_bytes, sector, hit=vec1_hit),
                *_access(die, "read", norm_weight_bytes, sector, operand_port=norm_op_port),
                *_access(die, "read", rope_bytes, sector),
                *_access(die, "write", out_bytes, sector, operand_port=out_op_port),
            ),
            placement=(PipePlacement("mte2_aiv", vec_owners), PipePlacement("aiv", vec_owners),
                       PipePlacement("mte3", vec_owners)),
            caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
        ))
    useful: tuple[tuple[ComputePrecision, float], ...] = ((precision, useful_flops),)
    return tuple(stages), MemoryFootprintDelta(
        workspace_peak_bytes=ws_peak,
        l2_working_set_bytes=ws_live if ws_resident else 0,
    ), useful


def _key_pool(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
              arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    rows, width, hidden, pool = spec.query_tokens, spec.index_dim, spec.scanned_rows, spec.compress_ratio
    if min(rows, width, hidden, pool) <= 0:
        raise ValueError("key_pool_requires_projection_geometry")
    # The state gather supplies one FP32 [pool, key + gate] ring per request.
    batch = next((port.logical_shape[0] for port in op.input_ports
                  if port.logical_shape[1:] == (pool, 2 * width)), spec.batch_size)
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    tiles = 2 * _ceil_div(rows, _KEYPOOL_M_TILE) * _ceil_div(width, _KEYPOOL_N_TILE)
    cube, vector = aics[:tiles], aivs[:min(rows, batch)]
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    read = _bytes(rows + 2 * width, hidden, spec.query_dtype)
    partials = rows * 2 * width * _ACC_BYTES
    flops = 2 * align_up(rows, _CUBE_ROW_ALIGNMENT) * hidden * 2 * align_up(width, _CUBE_ROW_ALIGNMENT)
    read_rate = next((rate for name, rate in arch.service_mode_rates_per_s if name == "mte2_aic_dram"),
                     hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * _BYTES_PER_GB))
    paired = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)
    vec_barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    cube_barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(vec_barrier)
    ring_bytes = rows * pool * 2 * width * _ACC_BYTES
    # One owner advances each request in token order. Weighted normalization
    # reduces the gates, exponentiates them, and accumulates projected keys.
    work = rows * pool * width * _KEYPOOL_RING_OPS
    rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(
        arch.chip_pipe_rate("vector", active_units=Slot.of(1)))
    critical = _ceil_div(rows, len(vector)) * pool * width * _KEYPOOL_RING_OPS
    completed_pools = (sum((ctx + q) // pool - ctx // pool for q, ctx in spec.request_spans)
                       if spec.request_spans else batch * ((rows // max(1, batch)) // pool))
    writes = ring_bytes + _bytes(completed_pools, width, spec.query_dtype)
    stages = (
        LeafStageSpec("key_gate_projection", ResourceWorkTerms(
            aic_flops=((_precision(spec.query_dtype), flops),), mte1_bytes=read, fixpipe_bytes=partials),
            hbm_accesses=(*_access(die, "read", read, sector, cube=True),
                          *(replace(a, copy_pipe="fixpipe") for a in _access(die, "write", partials, sector))),
            placement=(PipePlacement("aic", cube), PipePlacement("mte1", cube),
                       PipePlacement("mte2_aic", cube), PipePlacement("fixpipe", cube)),
            caps=(PipeCapTerm("hbm_r", read_rate * len(cube) / arch.aic_count / MS_PER_SECOND),)),
        LeafStageSpec("projection_barrier", latency_ms=cube_barrier / NS_PER_MS),
        LeafStageSpec("projection_ready", latency_ms=paired / NS_PER_MS),
        LeafStageSpec("advance_token_ring", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", work),)),
            placement=(PipePlacement("aiv", vector), PipePlacement("mte2_aiv", vector), PipePlacement("mte3", vector)),
            hbm_accesses=(*_access(die, "read", partials + ring_bytes, sector),
                          *_access(die, "write", writes, sector)),
            latency_ms=critical * MS_PER_SECOND / rate, latency_from_first_service=True),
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
    score = replace(spec, topk_items=pool.sparse_count, causal=False, compress_ratio=1,
                    request_spans=tuple((1, width) for width in widths))
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    key_row, query_row = _bytes(1, score.index_dim, score.cache_dtype), _bytes(1, score.index_dim, score.query_dtype)
    scan = _scan(score, False, _l2_residency_bytes(arch), key_row, sector, arch.aiv_count, 0)
    precision = _precision(score.query_dtype)
    heads = score.index_heads
    useful = ((precision, 2 * scan.pairs * heads * score.index_dim),) if scan.pairs else ()
    output = pool.physical_rows * pool.index_columns * _INDEX_BYTES
    values = pool.physical_rows * pool.sparse_count * _ACC_BYTES if pool.return_values else 0
    # Each owner builds its split from cumulative Q and pooled KV lengths.
    # Arch35 differences adjacent GM entries; Arch22 caches each length once.
    requests = len(spec.request_spans) or spec.batch_size
    offsets = 2 * (2 * requests - 1 if arch.has_l0c_to_ub else requests)
    setup_ms = max(0, offsets) * _POOL_GM_LOAD_CYCLES * MS_PER_SECOND / arch.clock_hz
    stages = [LeafStageSpec("partition_requests", latency_ms=setup_ms)]
    scoring: tuple[LeafStageSpec, ...]
    if arch.has_l0c_to_ub:
        group = _arch35_groups(scan, score, hw, arch, query_row, key_row, cores=arch.aic_count)
        score_stage = LeafStageSpec("scan_score_tiles", ResourceWorkTerms(
            aic_flops=((precision, 2 * scan.issued_rows * align_up(heads, _CUBE_ROW_ALIGNMENT) * score.index_dim),),
            aiv_ops_by_dtype=(("fp32", _POOL_HEAD_SCORE_OPS * scan.pairs * heads),), fixpipe_bytes=scan.pairs * heads * _ACC_BYTES),
            latency_ms=group.score_ms, latency_from_first_service=True,
            hbm_accesses=(*_access(die, "read", scan.key_bytes, sector, cube=True),
                          *_access(die, "read", score.query_tokens * heads * query_row, sector, cube=True),
                          *_input_metadata(op, die, sector, score.query_tokens * heads * _ACC_BYTES,
                                           scan.page_entries * _INDEX_BYTES)))
        store = LeafStageSpec("store_index_output", hbm_accesses=_index_output(
            op, die, sector, output + values, fused=True, value_bytes=values))
        memory = MemoryFootprintDelta()
        scoring = (score_stage,)
    else:
        tiled, memory = _arch22_score(op, score, hw, arch, scan, _arch22_ub_tile(score, arch),
            precision, query_row, key_row, 2 * align_up(heads, _CUBE_ROW_ALIGNMENT) * score.index_dim,
            _POOL_HEAD_SCORE_OPS * heads, score.query_tokens * heads * _ACC_BYTES, scan.page_entries * _INDEX_BYTES, output + values, values)
        scoring, store = tiled[:-1], tiled[-1]
    gather = hw.gather_cold_bw(key_row)
    caps = (PipeCapTerm("hbm_r", gather.value / MS_PER_SECOND),) if gather.found else ()
    stages.extend(replace(stage, caps=(*stage.caps, *caps)) for stage in scoring)
    sync = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)
    stages.append(LeafStageSpec("scores_ready", latency_ms=sync / NS_PER_MS))
    selected = tuple(width for width in widths if width and width >= pool.sparse_count > 0)
    if selected:
        sort_rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv")
        owners = min(len(selected), arch.aiv_count)
        passes = ARCH35_V1_RADIX_PASSES
        critical = max(sum(selected[owner::owners]) for owner in range(owners))
        ops = sum(_radix_topk_ops(width, pool.sparse_count, _arch35_trunk_len(pool.sparse_count)) for width in selected)
        stages.append(LeafStageSpec("pool_radix_topk", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
            latency_ms=critical * passes * MS_PER_SECOND / sort_rate.value if sort_rate.found else 0.0,
            latency_from_first_service=True))
    stages.append(replace(store, work=ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", 2 * pool.physical_rows * pool.index_columns),))))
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


def _cache(op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    roles = {port.port_name for port in op.input_ports}
    index_scatter = (
        op.abi_binding.implementation_id == "ScatterNdUpdateSk"
        and {"key_cache", "slot_mapping"} <= roles
        and op.logical_attrs.kv_plane_count == Slot.of(1)
    )
    single_plane = index_scatter or op.abi_binding.implementation_id == "ScatterPaCache" or (
        spec.state_plane == "index_k" and spec.index_write_kind == "scatter"
        and op.logical_attrs.kv_plane_count == Slot.of(1)
    )
    if single_plane and (spec.tokens < 0 or (spec.tokens and spec.row_bytes <= 0)):
        raise ValueError("scatter_pa_cache_invalid_row_geometry")
    output = spec.tokens * (spec.row_bytes + spec.scale_bytes_per_token)
    if spec.index_tail_rows:
        output += ceil(spec.index_tail_rows * spec.index_payload_width * dtype_bytes(spec.source_dtype))
    l2_limit = _l2_residency_bytes(arch)
    if spec.transfer.present:
        transfer = spec.transfer.value
        if not op.hccl_group.present or not hw.fabric.present or op.hccl_group.value.fabric_tier == "infer":
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        group = op.hccl_group.value
        if not hw.fabric.value.tier(group.fabric_tier).found:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        route, wire = resolve_fabric_route(hw, group, local_die=die), transfer.wire_bytes
        source_port = _operand_port(op.input_ports, transfer.state_plane, "kv_cache", "cache")
        target_port = _operand_port(op.output_ports, transfer.state_plane, "kv_cache", "cache")
        is_tx = die in transfer.src_ranks and transfer.direction != "host_to_hbm"
        is_rx = die in transfer.dst_ranks and transfer.direction != "hbm_to_host"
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
            collective="state_transfer", captured=(op.capture_mode == "aclgraph_full"),
            charge_startup=False, charge_memory_copy=False,
        ))
        return (LeafStageSpec("load_cache_transfer", hbm_accesses=read), *em.stages,
                LeafStageSpec("land_cache_transfer", hbm_accesses=write)), MemoryFootprintDelta(workspace_peak_bytes=wire if write else 0)
    resident = spec.folded_with_prolog or (_CSA2 in op.abi_binding.active_feature_flags and
                                          any(port.onchip_ub_resident for port in op.input_ports))
    paged_pair = not single_plane and spec.state_plane == "gqa_kv" and spec.variant == "scatter_pa_kv_cache"
    sources = tuple(
        (port.physical_bytes + port.scale_bytes, Slot.of(PortName(port.port_name))) for port in op.input_ports
        if (not single_plane or port.port_name not in {"cache", "kv_cache", "key_cache"})
        and (not paged_pair or port.port_name not in {"key_cache", "value_cache"})
        and (not port.onchip_ub_resident or not resident)
    )
    port_bytes = sum(size for size, _ in sources)
    source_bytes = port_bytes if op.input_ports else output if not resident else 0
    if spec.index_write_kind == "mxfp4_quantize" and not any(name in roles for name in ("slot_mapping", "slot_indices", "slots")):
        # Each input row reads [page, offset] even if the mask suppresses
        # both writes. The op graph may carry this implicit slot table.
        source_bytes += spec.slot_count * SLOT_INDEX_BYTES
    hit = min(output, l2_limit) if spec.dest_l2_resident else 0
    target_port = _operand_port(
        op.output_ports, spec.state_plane, "cache", "kv_cache", "index_cache", "key_cache", "key", "output",
    )
    if (spec.index_write_kind in {"quantize", "mxfp4_quantize"} and spec.scale_bytes_per_token
            and not spec.index_tail_rows):
        # Two independent page strides. In particular, a 128-channel MXFP4
        # index row stores 64 packed data bytes and four E8M0 group scales.
        payload = spec.tokens * spec.row_bytes
        scales = spec.tokens * spec.scale_bytes_per_token
        scale_port = _operand_port(op.output_ports, "scale_cache", "index_scales", "scales")
        target = (
            *_access(die, "write", payload, sector, hit=min(payload, hit), operand_port=target_port),
            *_access(die, "write", scales, sector, hit=max(0, hit - payload), operand_port=scale_port),
        )
    else:
        target = _access(die, "write", output, sector, hit=hit, operand_port=target_port)
    if index_scatter or spec.index_write_kind == "mxfp4_quantize":
        # Slots can be discontiguous. Preserve the actual copy size on MTE3,
        # charging transaction granularity only on a cold HBM service.
        target = tuple(replace(
            access, dram_service_bytes=align_up(access.miss_bytes, arch.hbm_burst_granule_bytes),
        ) for access in target)
    source = tuple(access for size, port in sources for access in _access(die, "read", size, sector, operand_port=port))
    conversion = spec.conversion_work()
    arithmetic = (LeafStageSpec("quantize_cache", ResourceWorkTerms(aiv_ops=conversion)),) if conversion else ()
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
        _REMAP_ID, _CACHE_EXCHANGE_ID, "_glm5_next_lightning_indexer_score_kernel",
    },
    kernel=SparseIndexerLeaf(), declared_feature_flags=frozenset({_SHARDED, _ONLINE_TOPK, _CSA2, "sparse_kv_offload"}),
    upstream_sources=("ops-transformer/attention/lightning_indexer", "ops-transformer/attention/quant_lightning_indexer",
                      "ops/triton/sparse_index_remap.py"),
)
