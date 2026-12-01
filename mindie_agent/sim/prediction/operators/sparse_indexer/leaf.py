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

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import Literal, cast

from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CoreType,
    StreamOverlapContract,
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
from mindie_agent.sim.schema.common import align_up, dtype_bytes

_ONLINE_TOPK = "indexer_online_ub_topk"
_CSA2 = "csa2_indexer_epilogue_fusion"
_SHARDED = "sfa_dcp_sharded_indexer"
_REMAP_IDS = frozenset({"_remap_sort", "sparse_index_remap_composite"})
_ACC_BYTES = 4
_INDEX_BYTES = 4


def _ceil_div(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _bytes(rows: int, width: int, dtype: str) -> int:
    return rows * ceil(width * dtype_bytes(dtype))


def _precision(dtype: str) -> ComputePrecision:
    return cast(ComputePrecision, {"fp8": "fp8_e4m3", "w8a8": "int8", "float16": "fp16",
                                   "bfloat16": "bf16", "mx_fp4": "mxfp4"}.get(dtype, dtype))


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
    key_rows: int
    reused_key_rows: int
    page_entries: int


def _scan(spec: SparseIndexerKernelSpec, sharded: bool, l2_rows: int) -> _Scan:
    if spec.request_spans:
        spans = spec.request_spans
    else:
        base, extra = divmod(spec.query_tokens, spec.batch_size)
        context = spec.scanned_rows * spec.compress_ratio + spec.residual_tokens
        spans = tuple((base + (request < extra), context) for request in range(spec.batch_size))
    if sum(queries for queries, _ in spans) != spec.query_tokens:
        raise ValueError("sparse_indexer_query_span_mismatch")
    # MSA emits block maxima. Lightning selects individual cache rows.
    block = spec.block_size if spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX else 1
    compression = spec.compress_ratio
    pairs = issued = candidates = largest = keys = reused = pages = 0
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
        keys += rows
        pages += _ceil_div(rows, spec.page_size)
        if spec.shared_prefix and not sharded and rows <= l2_rows:
            reused += min(largest, rows)
        largest = max(largest, rows)
    return _Scan(pairs, issued, candidates, largest, keys, reused, pages)


def _l2_residency_bytes(arch: DieMicroarchSpec) -> int:
    # An admitted hit needs an independently schedulable L2 service pipe.
    return int(arch.l2_bytes * arch.l2_effective_fraction) if dict(arch.pipe_rates_per_s).get("l2") else 0


def _access(die: int, direction: Literal["read", "write"], size: int, sector: int, *,
            hit: int = 0, cube: bool = False) -> tuple[DirectionalHbmAccess, ...]:
    if not size:
        return ()
    pipe = "mte3" if direction == "write" else "mte2_aic" if cube else "mte2_aiv"
    return (DirectionalHbmAccess(die, direction, size, size, hit, size - hit, sector, size - hit, pipe),)


def _sort(stage_id: str, items: int, width: int, independent_rows: int,
          hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, *, bitonic: bool = False) -> LeafStageSpec:
    levels = (max(1, width) - 1).bit_length()
    if bitonic:
        comparisons = (items // max(1, width)) * (1 << levels) * levels * (levels + 1) // 4
    else:
        # Sort32 generates runs; each merge level selects from four run heads.
        comparisons = items * (15 + 3 * _ceil_div(max(0, levels - 5), 2))
    rate = hw.primitive_band("P10_sort_topk", "sort_elems_per_s_per_aiv")
    active = min(arch.aiv_count, independent_rows)
    latency = items * 1000 / (active * rate) if items and active and rate else 0.0
    return LeafStageSpec(stage_id, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", comparisons),)),
                         latency_ms=latency, latency_from_first_service=True)


def _score(op: PhysicalKernelOp, spec: SparseIndexerKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta,
                                            tuple[tuple[ComputePrecision, float], ...]]:
    flags = op.abi_binding.active_feature_flags
    die = op.occurrence_key[2]
    sector = arch.l2_sector_bytes
    precision = _precision(spec.query_dtype)
    query_row = _bytes(1, spec.index_dim, spec.query_dtype)
    key_row = _bytes(1, spec.index_dim, spec.cache_dtype)
    scan = _scan(spec, _SHARDED in flags, _l2_residency_bytes(arch) // key_row)
    heads = spec.index_heads
    head_tiles = align_up(heads, 16)
    k_tile = 64 if precision in {"mxfp4", "fp4_e2m1", "int4"} else 32 if query_row == spec.index_dim else 16
    k_elements = align_up(spec.index_dim, k_tile)
    useful = ((precision, 2 * scan.pairs * heads * spec.index_dim),) if scan.pairs else ()
    cube = ((precision, 2 * scan.issued_rows * head_tiles * k_elements),) if scan.issued_rows else ()
    query = spec.query_tokens * heads * query_row
    key = scan.key_rows * key_row
    reused = scan.reused_key_rows * key_row
    weights = _bytes(spec.query_tokens * heads, 1, spec.head_weight_dtype) if spec.has_head_weights else 0
    scales = sum(port.scale_bytes for port in op.input_ports if not port.onchip_ub_resident)
    port_work = scan.page_entries * _INDEX_BYTES if spec.layout_key.startswith("PA_") else 0
    scores = scan.pairs * heads
    fixpipe = scan.pairs * heads * _ACC_BYTES
    gm_handoff = 0 if arch.has_l0c_to_ub else fixpipe
    fix_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    active_aic = min(arch.aic_count, spec.query_tokens * max(1, _ceil_div(scan.largest, spec.s2_tile_size or 256)))
    fix_caps = (PipeCapTerm("fixpipe", fix_rate * active_aic / 1000),) if fix_rate and active_aic else ()
    msa = spec.variant == SpecializedVectorAbi.BLOCK_MAX_INDEX
    reduction = scores - scan.pairs
    if not msa:
        reduction += scores * (1 + spec.has_head_weights)
        if scales:
            reduction += scan.pairs
    reduction += scan.pairs - scan.candidates + scan.candidates * spec.has_mask3_sort
    fused = spec.fused_topk or spec.variant == "lightning_indexer_fused_topk"
    online = fused and _ONLINE_TOPK in flags
    score_row = scan.candidates * _ACC_BYTES
    spill = score_row if fused and not online else 0
    if fused:
        output = _bytes(spec.query_tokens, spec.topk_items, spec.output_dtype)
        if spec.return_values:
            output += spec.query_tokens * spec.topk_items * _ACC_BYTES
    else:
        output = score_row
    stages = (
        LeafStageSpec("load_index_inputs", hbm_accesses=(
            *_access(die, "read", query + key, sector, hit=reused, cube=True),
            *_access(die, "read", weights + scales + port_work, sector),
        )),
        LeafStageSpec("score_qk", ResourceWorkTerms(aic_flops=cube, mte1_bytes=query + key)),
        LeafStageSpec("score_handoff", ResourceWorkTerms(fixpipe_bytes=fixpipe), caps=fix_caps,
                      hbm_accesses=_access(die, "write", gm_handoff, sector)),
        LeafStageSpec("reduce_scores", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", reduction),)),
                      hbm_accesses=_access(die, "read", gm_handoff, sector)),
    )
    if fused:
        sort_width = _ceil_div(scan.largest, spec.block_size) if msa else scan.largest
        stages += (
            LeafStageSpec("materialize_scores", hbm_accesses=_access(die, "write", spill, sector)),
            LeafStageSpec("load_scores", hbm_accesses=_access(die, "read", spill, sector)),
            _sort("select_topk", scan.candidates, sort_width, spec.query_tokens, hw, arch),
        )
    stages += (LeafStageSpec("store_index_output", hbm_accesses=_access(die, "write", output, sector)),)
    return stages, MemoryFootprintDelta(workspace_peak_bytes=gm_handoff + spill,
                                        l2_working_set_bytes=key - reused), useful


def _remap(op: PhysicalKernelOp, spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[LeafStageSpec, ...]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    indices = spec.rows * spec.width
    load = _bytes(spec.rows, spec.width, spec.input_dtype)
    store = _bytes(spec.rows, spec.width, spec.output_dtype)
    # Owner, local slot, validity and original-position compaction are rank-local.
    return (
        LeafStageSpec("load_global_indices", hbm_accesses=_access(die, "read", load, sector)),
        LeafStageSpec("remap_index_owners", ResourceWorkTerms(aiv_ops_by_dtype=(("int8", 10 * indices),))),
        _sort("stable_position_sort", indices, spec.width, spec.rows, hw, arch, bitonic=True),
        LeafStageSpec("store_local_indices", hbm_accesses=_access(die, "write", store, sector)),
    )


def _cache(op: PhysicalKernelOp, spec: CacheCommitKernelSpec, hw: ResolvedHardwareEnv,
           arch: DieMicroarchSpec) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta]:
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    output = spec.tokens * (spec.row_bytes + spec.scale_bytes_per_token)
    l2_limit = _l2_residency_bytes(arch)
    if (transfer := spec.transfer) is not None:
        group = op.hccl_group
        fabric = hw.fabric
        if group is None or group.fabric_tier is None or fabric is None:
            raise ValueError("sparse_indexer_transfer_requires_fabric_group")
        tier = fabric.tier(group.fabric_tier)
        if tier is None:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        wire = transfer.wire_bytes
        read = _access(die, "read", wire, sector) if die in transfer.src_ranks and transfer.direction != "host_to_hbm" else ()
        write = _access(die, "write", wire, sector) if die in transfer.dst_ranks and transfer.direction != "hbm_to_host" else ()
        return (
            LeafStageSpec("load_cache_transfer", hbm_accesses=read),
            LeafStageSpec("transfer_index_cache", ResourceWorkTerms(hccl_bytes=wire),
                          latency_ms=(tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us) / 1000,
                          caps=(PipeCapTerm("hccl", tier.service_bw_gbps * 1e6),)),
            LeafStageSpec("land_cache_transfer", hbm_accesses=write),
        ), MemoryFootprintDelta(workspace_peak_bytes=wire if write else 0)
    resident = spec.folded_with_prolog or (_CSA2 in op.abi_binding.active_feature_flags and
                                          any(port.onchip_ub_resident for port in op.input_ports))
    port_bytes = sum(port.physical_bytes + port.scale_bytes for port in op.input_ports
                     if not port.onchip_ub_resident or not resident)
    read = port_bytes if op.input_ports else output if not resident else 0
    hit = min(output, l2_limit) if spec.dest_l2_resident else 0
    return (
        LeafStageSpec("load_index_cache_source", hbm_accesses=_access(die, "read", read, sector)),
        LeafStageSpec("store_index_cache", hbm_accesses=_access(die, "write", output, sector, hit=hit)),
    ), MemoryFootprintDelta(l2_working_set_bytes=hit)


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
             stages: tuple[LeafStageSpec, ...], memory: MemoryFootprintDelta,
             useful: tuple[tuple[ComputePrecision, float], ...]) -> LeafExecutionProgram:
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    read = sum(access.miss_bytes for access in accesses if access.direction == "read")
    write = sum(access.miss_bytes for access in accesses if access.direction == "write")
    hits = sum(access.hit_bytes for access in accesses)
    cube = tuple(term for stage in stages for term in stage.work.aic_flops)
    vector = tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype if term[1])
    fixpipe = sum(stage.work.fixpipe_bytes for stage in stages)
    link = sum(stage.work.hccl_bytes for stage in stages)
    work = ResourceWorkTerms(aic_flops=cube, aiv_ops_by_dtype=vector, hbm_read_bytes=read, hbm_write_bytes=write,
                             fixpipe_bytes=fixpipe, hccl_bytes=link, l2_bytes=hits,
                             mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
                             mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
                             mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
                             mte3_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"))
    vector_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
    cube_us = sum(flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, flops in cube)
    fixpipe_us = fixpipe * 1e6 / dict(arch.pipe_rates_per_s)["fixpipe"] if fixpipe else 0.0
    compute_us = max(cube_us, vector_us, fixpipe_us)
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
    group = op.hccl_group
    link_us = 0.0
    if link and group is not None and hw.fabric is not None and group.fabric_tier is not None:
        tier = hw.fabric.tier(group.fabric_tier)
        if tier is None:
            raise ValueError(f"sparse_indexer_transfer_fabric_tier_missing:{group.fabric_tier}")
        peak = group.effective_rank_peak_gbps or tier.aggregate_physical_peak_gbps(len(group.ranks))
        link_us = link / (peak * 1000)
    core: CoreType = "HCCL" if link else "MIX" if cube and vector else "AIC" if cube else "AIV"
    abi = op.abi_binding
    capture = op.capture_eligibility or CaptureEligibility(
        op.capture_mode != "eager", op.capture_mode,
        "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
    )
    minimum_ms = dict(arch.invocation_floors_ms).get("cube" if cube else "vector", 0.0)
    launch_us = minimum_ms * 1000
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, core, capture,
        TheoreticalLowerBound(compute_us, hbm_us, link_us, launch_us,
                              l_star_us=max(compute_us, hbm_us, link_us, launch_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
        op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"),
        emitted_ports=op.output_ports, stages=stages,
        sync_edges=tuple(SyncEdge(src.stage_id, dst.stage_id) for src, dst in pairwise(stages)),
        floor=LowerBoundFloor(minimum_ms=minimum_ms, provenance="hardware_invocation"),
        memory_delta=replace(memory, l2_hit_bytes=hits, l2_miss_bytes=read + write,
                             hbm_read_bytes=read, hbm_write_bytes=write),
        useful_flops=useful,
    )


@dataclass(frozen=True, slots=True)
class SparseIndexerLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        arch = hw.microarch
        if arch is None:
            raise ValueError("sparse_indexer_requires_microarchitecture")
        useful = ()
        match op.spec:
            case SparseIndexerKernelSpec() as spec:
                stages, memory, useful = _score(op, spec, hw, arch)
            case VectorNormKernelSpec() as spec if op.abi_binding.implementation_id in _REMAP_IDS:
                stages, memory = _remap(op, spec, hw, arch), MemoryFootprintDelta()
            case CacheCommitKernelSpec() as spec:
                stages, memory = _cache(op, spec, hw, arch)
            case _:
                raise ValueError(f"sparse_indexer_unsupported_spec:{op.spec.kind}")
        return _program(op, hw, arch, stages, memory, useful)


SPARSE_INDEXER_LEAF = LeafKernelDescriptor(
    family_name="sparse_indexer",
    supported_spec_kinds=frozenset({"sparse_indexer", "cache_commit", "vector_norm"}),
    owned_implementation_ids=_REMAP_IDS | {
        "sparse_indexer_composite", "indexer_composite", "lightning_indexer_composite", "pooled_indexer_composite",
        "aclnnLightningIndexer", "aclnnInnerLightningIndexerV2", "aclnnInnerQuantLightningIndexer",
        "aclnnQuantLightningIndexerV2", "VllmAscendQuantLightningIndexerV2", "MsaIndexScore", "IndexerRegionScore",
        "aclnnIndexerQuantCache", "index_cache_writer_composite", "sparse_kv_offload_composite",
    },
    kernel=SparseIndexerLeaf(),
    declared_feature_flags=frozenset({_SHARDED, _ONLINE_TOPK, _CSA2, "sparse_kv_offload"}),
    upstream_sources=("ops-transformer/attention/lightning_indexer", "ops-transformer/attention/quant_lightning_indexer",
                      "vllm_ascend/ops/triton/sparse_index_remap.py"),
)
