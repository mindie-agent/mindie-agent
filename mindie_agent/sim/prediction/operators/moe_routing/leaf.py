# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed execution programs for intra-die MoE gating, packing, and combining."""

from itertools import pairwise
from math import ceil
from typing import Literal, cast

from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec, SpecializedVectorAbi
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.runtime.primitive_program import (
    UB_BLOCK_BYTES,
    plan_sort32_mrgsort4,
)
from mindie_agent.sim.schema.common import align_up, dtype_bytes

_INDEX_BYTES = 4
_FP32_BYTES = 4
_ALU = ("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
_SFU = ("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
_REDUCE = ("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
_SORT = ("P10_sort_topk", "sort_elems_per_s_per_aiv")


def _service_ms(hw: ResolvedHardwareEnv, primitive: tuple[PrimitiveId, str],
                work_per_owner: float, *, mode: str | None = None) -> float:
    primitive_id, metric = primitive
    rate = hw.primitive_band(primitive_id, metric, mode=mode)
    if rate is None:
        rate = hw.primitive_band(primitive_id, metric, mode=mode, stat="certified_upper_capacity")
    # The typed vector work still runs on the physical vector pipe in bound-only mode.
    return 1_000 * work_per_owner / rate if rate else 0.0


def _vector(stage_id: str, ops: int, latency_ms: float = 0.0) -> LeafStageSpec:
    return LeafStageSpec(stage_id, ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                         latency_ms=latency_ms)


def _sort_ms(hw: ResolvedHardwareEnv, width: int, rows_per_owner: int) -> float:
    sort = plan_sort32_mrgsort4(width)
    return _service_ms(hw, _SORT, rows_per_owner * (sort.padded_n + sort.mrgsort4_beats),
                       mode="sort32_mrgsort4")


def _gating(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, owners: int):
    rows, experts, top_k = spec.tokens, spec.num_experts, spec.top_k
    groups, group_topk = spec.group_count, spec.group_topk
    if not (1 <= groups <= experts and experts % groups == 0
            and 1 <= group_topk <= groups and 1 <= top_k <= group_topk * (experts // groups)):
        raise ValueError("moe_gating_invalid_expert_groups_or_top_k")
    if spec.selection_mode == "score" and groups > 1 and experts // groups < 2:
        raise ValueError("moe_gating_group_top_two_requires_two_experts")
    rows_per_owner = ceil(rows / owners)
    reads = [ceil(rows * experts * dtype_bytes(spec.dtype))]
    if spec.selection_mode == "hash":
        reads.extend((rows * _INDEX_BYTES, rows * top_k * _INDEX_BYTES))

    # CANN evaluates scores in FP32 before group selection. The correction bias
    # affects ordering only. Returned weights are gathered from unbiased scores.
    match spec.norm_type:
        case "softmax":
            alu, sfu, reduce = 2 * experts, experts, 2 * (experts - 1)
        case "sigmoid" | "noaux_tc":
            alu, sfu, reduce = 3 * experts, experts, 0
        case "sqrtsoftplus":
            alu, sfu, reduce = 0, 3 * experts, 0
    alu += experts * spec.has_correction_bias
    score_ms = sum((
        _service_ms(hw, _ALU, rows_per_owner * alu),
        _service_ms(hw, _SFU, rows_per_owner * sfu),
        _service_ms(hw, _REDUCE, rows_per_owner * reduce),
    ))
    stages = [_vector("score", rows * (alu + sfu + reduce), score_ms)]
    if spec.selection_mode == "score":
        if groups > 1:
            group_width = experts // groups
            # Group scores use top-two values, followed by an expert mask.
            group_work = groups + experts
            stages.append(_vector(
                "group_select", rows * group_work,
                _sort_ms(hw, group_width, rows_per_owner * groups) + _sort_ms(hw, groups, rows_per_owner)
                + _service_ms(hw, _ALU, rows_per_owner * group_work),
            ))
        stages.append(LeafStageSpec("expert_topk", latency_ms=_sort_ms(hw, experts, rows_per_owner)))

    renorm = spec.renormalize or spec.norm_type in {"sigmoid", "noaux_tc", "sqrtsoftplus"}
    reduce = (top_k - 1) if renorm else 0
    alu = (top_k + 1 if renorm else 0) + (top_k if spec.routed_scaling_factor != 1.0 else 0)
    if alu or reduce:
        stages.append(_vector(
            "selected_weights", rows * (alu + reduce),
            _service_ms(hw, _ALU, rows_per_owner * alu) + _service_ms(hw, _REDUCE, rows_per_owner * reduce),
        ))
    writes = (ceil(rows * top_k * dtype_bytes(spec.output_dtype)), rows * top_k * _INDEX_BYTES)
    return tuple(reads), writes, tuple(stages)


def _pack(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, owners: int):
    routing = spec.routing
    rows, width, experts = spec.tokens, spec.hidden_size, spec.num_experts
    assignments = rows * spec.top_k
    local_experts = spec.expert_range_end - spec.expert_range_start or (
        len(routing.per_expert_token_counts) if routing else experts
    )
    if not 0 < local_experts <= experts or not 0 <= spec.expert_range_start < experts:
        raise ValueError("moe_init_routing_expert_range_invalid")
    packed = routing.local_received_tokens if routing else assignments
    if routing and routing.drop_pad_mode == "drop_pad":
        packed = min(packed, routing.dispatch_capacity_rows)
    # V3 full-load count sort uses a histogram, then a prefix sum and a scatter.
    # V2 and V3 cut paths sort the flattened expert IDs with Sort32/MrgSort4.
    count_sort = spec.variant == "moe_init_routing_v3" and spec.is_fullload and hw.soc_arch == "A5"
    if count_sort:
        work = 2 * assignments + local_experts - 1
        sort = _vector("count_sort", work, _service_ms(hw, _ALU, work))
    else:
        sort = LeafStageSpec("sort_expert_ids", latency_ms=_sort_ms(hw, assignments, 1))
    prefix_work = assignments + (local_experts - 1 if spec.expert_tokens_num_type == "cumsum" else 0)
    stages = [sort, _vector("expert_counts", prefix_work,
                            _service_ms(hw, _REDUCE, ceil(prefix_work / owners)))]
    reads = [assignments * _INDEX_BYTES, packed * ceil(width * dtype_bytes(spec.dtype))]
    counts = (2 * routing.active_experts_per_rank if routing else 2 * min(packed, local_experts)) \
        if spec.expert_tokens_num_type == "key_value" else local_experts
    writes = [assignments * _INDEX_BYTES, counts * _INDEX_BYTES]
    if spec.quant_mode == "none":
        writes.append(packed * ceil(width * dtype_bytes(spec.output_dtype)))
    else:
        if spec.quant_mode == "dynamic_int8":
            groups, scale_bytes, payload_bytes = 1, _FP32_BYTES, width
        else:
            groups = ceil(width / 32)
            scale_bytes = align_up(groups, 2)
            payload_bytes = ceil(width / 2) if spec.quant_mode == "dynamic_mxfp4" else width
        if spec.has_input_scale:
            reads.append(width * _FP32_BYTES)
        reduce = width - groups
        # Absolute value, maximum reduction, scale formation, multiply and cast.
        alu = 3 * width + groups + (width if spec.has_input_scale else 0)
        latency = (_service_ms(hw, _ALU, ceil(packed / owners) * alu)
                   + _service_ms(hw, _REDUCE, ceil(packed / owners) * reduce))
        stages.append(_vector("quantize_rows", packed * (alu + reduce), latency))
        writes.extend((packed * payload_bytes, packed * scale_bytes))
    return tuple(reads), tuple(writes), tuple(stages)


def _group_list(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv):
    experts = len(spec.routing.per_expert_token_counts) if spec.routing else spec.num_experts
    return ((experts * 8,), (experts * 8,),
            (_vector("inclusive_prefix", experts - 1, _service_ms(hw, _REDUCE, experts - 1)),))


def _unpermute(spec: MoeRoutingKernelSpec, hw: ResolvedHardwareEnv, owners: int):
    rows, width, top_k = spec.tokens, spec.hidden_size, spec.top_k
    choices = rows * top_k
    reads = (choices * ceil(width * dtype_bytes(spec.dtype)), choices * _INDEX_BYTES,
             choices * _FP32_BYTES)
    writes = (rows * ceil(width * dtype_bytes(spec.output_dtype)),)
    ops = width * (2 * top_k - 1)
    combine_ms = _service_ms(hw, _ALU, ceil(rows / owners) * ops)
    return reads, writes, (_vector("weighted_reduce", rows * ops, combine_ms),)


def _accesses(die: int, direction: Literal["read", "write"], planes: tuple[int, ...],
              arch: DieMicroarchSpec) -> tuple[DirectionalHbmAccess, ...]:
    pipe = "mte2_aiv" if direction == "read" else "mte3"
    sector = arch.l2_sector_bytes
    burst = arch.hbm_burst_granule_bytes
    return tuple(DirectionalHbmAccess(die, direction, size, align_up(size, UB_BLOCK_BYTES), 0,
                                      align_up(size, sector), sector, align_up(size, burst), pipe)
                 for size in planes if size)


def _bias_access(die: int, spec: MoeRoutingKernelSpec, arch: DieMicroarchSpec,
                 owners: int) -> tuple[DirectionalHbmAccess, ...]:
    """Each active AIV loads the bias once and reuses its UB copy across owned rows."""
    size = ceil(spec.num_experts * dtype_bytes(spec.dtype))
    cold, = _accesses(die, "read", (size,), arch)
    extra = min(spec.tokens, owners) - 1
    if extra == 0:
        return (cold,)
    # Admit shared-cache hits only when the bound hardware exposes an L2 service pipe.
    l2_rate = dict(arch.pipe_rates_per_s).get("l2", 0.0)
    resident = l2_rate > 0 and cold.miss_bytes <= arch.l2_bytes * arch.l2_effective_fraction
    other = DirectionalHbmAccess(
        die, "read", extra * size, extra * cold.aligned_bytes,
        extra * cold.miss_bytes if resident else 0,
        0 if resident else extra * cold.miss_bytes, cold.sector_bytes,
        0 if resident else extra * cold.dram_service_bytes, "mte2_aiv",
    )
    return cold, other


class MoeRoutingLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = cast(MoeRoutingKernelSpec, op.spec)
        arch = hw.microarch
        if arch is None:
            raise ValueError("moe_routing_requires_die_microarchitecture")
        if spec.tokens < 0 or spec.num_experts < 0 or spec.top_k < 1 or spec.hidden_size < 0:
            raise ValueError("moe_routing_invalid_shape")
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        owners = len(stream.aiv_core_partition) or arch.aiv_count
        stages = ()
        read = write = ()
        if spec.tokens or spec.variant == "moe_group_list":
            match spec.variant:
                case "moe_gating_topk" | SpecializedVectorAbi.ROUTER_SOFTMAX:
                    read, write, stages = _gating(spec, hw, owners)
                case "moe_init_routing_v2" | "moe_init_routing_v3":
                    if spec.num_experts < spec.top_k or spec.hidden_size < 1:
                        raise ValueError("moe_init_routing_invalid_shape")
                    read, write, stages = _pack(spec, hw, owners)
                case "moe_group_list":
                    if not spec.num_experts and spec.routing is None:
                        raise ValueError("moe_group_list_requires_experts")
                    read, write, stages = _group_list(spec, hw)
                case "moe_unpermute_finalize":
                    read, write, stages = _unpermute(spec, hw, owners)
        die = op.occurrence_key[2]
        load = _accesses(die, "read", read, arch)
        if spec.tokens and spec.has_correction_bias and spec.variant in {"moe_gating_topk", SpecializedVectorAbi.ROUTER_SOFTMAX}:
            load += _bias_access(die, spec, arch, owners)
        store = _accesses(die, "write", write, arch)
        if stages:
            stages = (LeafStageSpec("load", hbm_accesses=load), *stages,
                      LeafStageSpec("store", hbm_accesses=store))
        edges = tuple(SyncEdge(before.stage_id, after.stage_id) for before, after in pairwise(stages))
        hbm_read = int(sum(access.dram_service_bytes for access in load))
        hbm_write = int(sum(access.dram_service_bytes for access in store))
        miss_bytes = sum(access.miss_bytes for access in (*load, *store))
        l2_hits = sum(access.hit_bytes for access in load)
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype),
            mte2_aiv_bytes=sum(access.aligned_bytes for access in load),
            mte3_bytes=sum(access.aligned_bytes for access in store),
            hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write, l2_bytes=l2_hits,
        )
        compute_us = work.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us = hbm_read / (arch.hbm_read_gbps * 1_000)
        write_us = hbm_write / (arch.hbm_write_gbps * 1_000)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        minimum_ms = max((ms for key, ms in arch.invocation_floors_ms if key == "vector"), default=0.0)
        launch_us = minimum_ms * 1_000
        capture = op.capture_eligibility or CaptureEligibility(
            True, op.capture_mode, "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        )
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "AIV",
            capture, TheoreticalLowerBound(compute_us, hbm_us, 0.0, launch_us,
                                           l_star_us=max(compute_us, hbm_us, launch_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            floor=LowerBoundFloor(minimum_ms, provenance="hardware_invocation"),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                                              l2_working_set_bytes=miss_bytes, l2_miss_bytes=miss_bytes,
                                              l2_hit_bytes=l2_hits,
                                              hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write),
        )


MOE_ROUTING_DESCRIPTOR = LeafKernelDescriptor(
    "moe_routing", frozenset({"moe_routing"}), frozenset({
        "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing_v2", "moe_init_routing_v3",
        "ascend_moe_init_routing_v3_mxfp8", "expert_group_list_cumsum", "moe_unpermute_finalize",
    }), MoeRoutingLeaf(), upstream_sources=(
        "vllm_ascend/ops/fused_moe/router/fused_topk_router.py",
        "ops-transformer/moe/moe_gating_top_k", "ops-transformer/moe/moe_init_routing_v2",
    ),
)
