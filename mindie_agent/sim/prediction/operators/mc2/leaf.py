# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed MC2 dispatch, expert compute, and return transport."""

from collections import Counter
from dataclasses import dataclass
from math import ceil
from typing import cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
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
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

_GATHER = frozenset({"moe_allgather_dp_pcp", "moe_allgather_ep_sp"})
_SCATTER = frozenset({"moe_reduce_scatter_dp_pcp", "moe_reduce_scatter_ep_sp"})
_TP = frozenset({"mc2_all_gather_matmul", "mc2_matmul_reduce_scatter", "mc2_matmul_all_reduce"})
_FUSED = frozenset({"cann_megamoe_fusion", "dispatch_ffn_combine"})
_IMPLEMENTATIONS = (
    _GATHER
    | _SCATTER
    | _TP
    | _FUSED
    | frozenset(
        {
            "mc2_dispatch_arch22",
            "mc2_combine_arch22",
            "mc2_dispatch_arch35",
            "mc2_combine_arch35",
        }
    )
)


def _precision(dtype: str) -> ComputePrecision:
    normalized = canonical_format(dtype.strip().lower().replace("-", "_"))
    aliases = {
        "w8a8": "int8",
        "fp8": "fp8_e4m3",
        "fp4": "fp4_e2m1",
        "mx_fp4": "mxfp4",
        "mxfp4_e2m1": "mxfp4",
        "float4_e2m1fn_x2": "fp4_e2m1",
        "mx_fp8": "mxfp8",
        "mxfp8_e4m3": "mxfp8",
    }
    return cast(ComputePrecision, aliases.get(normalized, normalized))


def _row_bytes(width: int, dtype: str) -> int:
    precision = _precision(dtype)
    if precision in {"mxfp4", "mxfp8"}:
        payload = ceil(width / 2) if precision == "mxfp4" else width
        return payload + align_up(ceil(width / 32), 2)
    return ceil(width * dtype_bytes(precision))


@dataclass(frozen=True, slots=True)
class _Traffic:
    send: int = 0
    receive: int = 0
    busiest_peer: int = 0

    @property
    def directional_bytes(self) -> int:
        return max(self.send, self.receive)


def _routing_traffic(op, spec, row, *, combine, gather):
    group = op.hccl_group
    if group is None or len(group.ranks) < 2:
        if op.declared_work.hccl_bytes:
            raise ValueError("mc2_communication_requires_group")
        return _Traffic()
    if gather:
        total = row * spec.tokens * (len(group.ranks) - 1)
        return _Traffic(total, total, row * spec.tokens)
    routing = spec.routing
    if routing is None or not routing.ordered_routes:
        # A legacy compiled plan can still supply the admitted directional byte count.
        # Its histogram alone does not identify the busiest directed peer.
        total = round(op.declared_work.hccl_bytes)
        return _Traffic(total, total)
    if routing.ep_world_size != len(group.ranks):
        raise ValueError("mc2_routing_group_size_mismatch")
    local = group.ranks.index(op.occurrence_key[2])
    sends, receives = Counter(), Counter()
    for route in routing.ordered_routes:
        src, dst = route.source_rank, route.destination_rank
        if combine:
            src, dst = dst, src
        if src == dst:
            continue
        if src == local:
            sends[dst] += row
        if dst == local:
            receives[src] += row
    status = spec.status_bytes
    return _Traffic(
        sum(sends.values()) + status * len(sends),
        sum(receives.values()) + status * len(receives),
        max((*sends.values(), *receives.values()), default=0)
        + (status if sends or receives else 0),
    )


def _ports_bytes(ports, layouts):
    if ports:
        return sum(port.physical_bytes for port in ports if not port.onchip_ub_resident)
    return sum(layout.physical_bytes for layout in layouts)


def _transfer(op, hw, spec, traffic, stage_id, *, off_chip=True):
    amount = traffic.directional_bytes
    if not amount:
        return LeafStageSpec(stage_id, keep_empty=True), 0.0
    group = op.hccl_group
    if group is None or group.fabric_tier is None:
        raise ValueError("mc2_communication_requires_fabric_tier")
    fabric = hw.fabric.tier(group.fabric_tier) if hw.fabric is not None else None
    overlay = next((entry for entry in hw.links if entry.fabric_tier == group.fabric_tier), None)
    if fabric is None and overlay is None:
        raise ValueError(f"mc2_unknown_fabric_tier:{group.fabric_tier}")
    peak = group.effective_rank_peak_gbps or (
        (overlay.physical_peak_gbps or overlay.bw_gbps)
        if overlay
        else fabric.aggregate_physical_peak_gbps(len(group.ranks))
    )
    base_service = fabric.service_bw_gbps if fabric else overlay.bw_gbps
    latency_us = fabric.latency_us if fabric else overlay.latency_us
    rails = fabric.rails if fabric else overlay.rails
    peers = len(group.ranks) - 1
    fanout = peers if group.link_semantics == "per_pair" else 1
    if group.link_semantics == "shared":
        base_service /= len(group.ranks)
    primitive = hw.primitive_band(
        "P18_hccl_collective_band", "link_bytes_per_s", mode=group.fabric_tier
    )
    if primitive is not None:
        base_service = min(base_service, primitive / 1e9)
    service = min(peak, base_service * fanout * rails)
    if fanout > 1 and traffic.busiest_peer:
        service = min(service, base_service * rails * amount / traffic.busiest_peer)
    startup = (
        hw.primitive_band("P18_hccl_collective_band", "startup_ns", mode=group.fabric_tier) or 0.0
    )
    axis = group.group_id.partition(":")[0]
    window = hw.runtime_env.effective_buffsize_bytes(axis) if hw.runtime_env else amount
    rounds = max(1, spec.internal_chunks, ceil(amount / window))
    # The routed hierarchy has separate local aggregation and remote exchange barriers.
    hierarchy = op.abi_binding.mc2_comm_alg == "hierarchy" or spec.mc2_comm_alg == "hierarchy"
    hops = 2 if hierarchy else 1
    sync_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0
    read, write = (traffic.send, traffic.receive) if off_chip else (0, 0)
    work = ResourceWorkTerms(
        hccl_bytes=amount,
        hbm_read_bytes=read,
        hbm_write_bytes=write,
        mte2_aiv_bytes=read,
        mte3_bytes=write,
    )
    latency_ms = (
        rounds * (hops * max(latency_us, startup / 1000) + (hops - 1) * sync_ns / 1000) / 1000
    )
    floor_us = amount / (peak * 1000)
    if fanout > 1 and traffic.busiest_peer and fabric:
        floor_us = max(floor_us, traffic.busiest_peer / (fabric.physical_peak_gbps * rails * 1000))
    return LeafStageSpec(
        stage_id, work, latency_ms=latency_ms, caps=(PipeCapTerm("hccl", service * 1e6),)
    ), floor_us


def _sum_work(stages):
    work = tuple(stage.work for stage in stages)
    cube, vector = Counter(), Counter()
    for terms in work:
        for dtype, flops in terms.aic_flops:
            cube[dtype] += flops
        for dtype, ops in terms.aiv_ops_by_dtype:
            vector[dtype] += ops
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()),
        aiv_ops=sum(vector.values()),
        aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=sum(w.mte1_bytes for w in work),
        mte2_aic_bytes=sum(w.mte2_aic_bytes for w in work),
        mte2_aiv_bytes=sum(w.mte2_aiv_bytes for w in work),
        mte3_bytes=sum(w.mte3_bytes for w in work),
        fixpipe_bytes=sum(w.fixpipe_bytes for w in work),
        hbm_read_bytes=sum(w.hbm_read_bytes for w in work),
        hbm_write_bytes=sum(w.hbm_write_bytes for w in work),
        l2_bytes=sum(w.l2_bytes for w in work),
        hccl_bytes=sum(w.hccl_bytes for w in work),
    )


def _expert_stages(op, spec, hw):
    routing = spec.routing
    if routing is None or spec.intermediate_size <= 0:
        raise ValueError("mc2_fused_requires_expert_geometry")
    mode = op.abi_binding.fused_mc2_mode
    ep = routing.ep_world_size
    if op.abi_binding.implementation_id == "dispatch_ffn_combine":
        eligible = mode == 1 and hw.soc_arch == "A3" and 1 < ep <= 32
    else:
        runtime = hw.runtime_env
        if runtime is None or "cann_ops_transformer" not in runtime.installed_providers:
            raise ValueError("cann_megamoe_fusion:optional_package_unavailable")
        eligible = (
            mode in {2, 3}
            and hw.soc_arch in {"A3", "A5"}
            and 1 < ep <= 64
            and 1 <= routing.top_k <= 16
            and 1024 <= spec.hidden_size <= 8192
            and not spec.hidden_size % 512
            and 256 <= spec.intermediate_size <= 4096
            and not spec.intermediate_size % 128
            and op.abi_binding.mc2_comm_alg != "hierarchy"
            and spec.mc2_comm_alg != "hierarchy"
        )
        if mode == 3:
            eligible &= (hw.soc_arch == "A3" and _precision(spec.dispatch_dtype) == "int8") or (
                hw.soc_arch == "A5" and _precision(spec.dispatch_dtype) in {"mxfp4", "mxfp8"}
            )
    if not eligible or spec.has_lora or spec.has_shared_expert_overlap:
        raise ValueError("mc2_fused_ineligible_abi")
    rows, width, inter = routing.local_received_tokens, spec.hidden_size, spec.intermediate_size
    routed = _precision(spec.dispatch_dtype)
    weights = tuple(layout for layout in op.inputs if len(layout.logical_shape) >= 3)
    routed_weights = tuple(layout for layout in weights if not layout.name.startswith("shared"))
    shared_weights = tuple(layout for layout in weights if layout.name.startswith("shared"))
    weight_bytes = (
        sum(layout.physical_bytes for layout in routed_weights)
        if routed_weights
        else (
            3 * routing.active_experts_per_rank * width * _row_bytes(inter, spec.dtype)
            + spec.weight_scale_bytes
        )
    )
    shared_rows = spec.tokens if mode == 3 and shared_weights else 0
    shared = _precision(shared_weights[0].dtype) if shared_rows else routed
    weight_bytes += sum(layout.physical_bytes for layout in shared_weights) if shared_rows else 0
    dispatched = rows * _row_bytes(width, spec.dispatch_dtype) + shared_rows * _row_bytes(
        width, shared
    )
    intermediate = (rows + shared_rows) * _row_bytes(inter, spec.dispatch_dtype)
    gate_fixpipe = (rows + shared_rows) * inter * 2 * 4
    down_fixpipe = (rows + shared_rows) * width * 4
    gate = ResourceWorkTerms(
        aic_flops=tuple(
            (dtype, count * 4 * width * inter)
            for dtype, count in ((routed, rows), (shared, shared_rows))
            if count
        ),
        mte2_aic_bytes=weight_bytes,
        mte1_bytes=weight_bytes + dispatched,
        hbm_read_bytes=weight_bytes,
        fixpipe_bytes=gate_fixpipe,
    )
    # SwiGLU uses a negation, exp, addition, division and multiply per element.
    swiglu = (rows + shared_rows) * inter * 5
    activation = ResourceWorkTerms(
        aiv_ops=swiglu, aiv_ops_by_dtype=(("fp32", swiglu),), mte3_bytes=intermediate
    )
    down = ResourceWorkTerms(
        aic_flops=tuple(
            (dtype, count * 2 * width * inter)
            for dtype, count in ((routed, rows), (shared, shared_rows))
            if count
        ),
        mte1_bytes=intermediate,
        fixpipe_bytes=down_fixpipe,
    )
    return (
        LeafStageSpec("gate_up", gate),
        LeafStageSpec("swiglu", activation),
        LeafStageSpec("down", down),
    )


def _lineage(op, hw, total, link_us, floor_ms):
    abi = op.abi_binding
    arch = hw.microarch
    peaks = dict(hw.vector_peaks_tflops)
    cube_us = sum(
        amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in total.aic_flops
    )
    vector_us = total.vector_time_us(peaks)
    fixpipe_rate = dict(arch.pipe_rates_per_s).get("fixpipe", 0) if arch else 0
    compute = max(
        cube_us, vector_us, total.fixpipe_bytes * 1e6 / fixpipe_rate if fixpipe_rate else 0
    )
    read = total.hbm_read_bytes / ((arch.hbm_read_gbps if arch else hw.hbm_peak_gbps) * 1000)
    write = total.hbm_write_bytes / ((arch.hbm_write_gbps if arch else hw.hbm_peak_gbps) * 1000)
    alpha = arch.hbm_rw_alpha if arch else 1.0
    hbm = max(read + alpha * write, write + alpha * read)
    launch = floor_ms * 1000
    bound = TheoreticalLowerBound(
        compute, hbm, link_us, launch, l_star_us=max(compute, hbm, link_us, launch)
    )
    return CaptureAndCalibrationLineage(
        op.occurrence_key,
        op.source_logical_ids,
        op.family,
        abi.implementation_id,
        abi.aclnn_symbol,
        "MIX" if total.aic_flops else "AIV",
        op.capture_eligibility or CaptureEligibility(True, op.capture_mode, "device_kernel"),
        bound,
        hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )


def _wire_row_bytes(
    spec: MoeDispatchKernelSpec,
    hw: ResolvedHardwareEnv,
    mode: int,
    *,
    combine: bool,
    framed: bool,
) -> int:
    row_dtype = spec.combine_dtype if combine else spec.dispatch_dtype
    if mode == 4:
        if hw.soc_arch != "A5":
            raise ValueError("mc2_mx_communication_requires_a5")
        row_dtype = (
            "mxfp4" if not combine and _precision(row_dtype) in {"mxfp4", "fp4_e2m1"} else "mxfp8"
        )
    elif mode == 2 and not combine and _precision(row_dtype) in {"bf16", "fp16"}:
        row_dtype = "int8"
    row_bytes = _row_bytes(spec.hidden_size, row_dtype)
    scale = 4 if mode == 2 else 0
    if not combine and mode != 4 and spec.activation_scale_bytes and spec.tokens:
        scale = max(scale, ceil(spec.activation_scale_bytes / spec.tokens))
    wire = row_bytes + scale
    if framed:
        # The A5 fullmesh row carries a 3 x int32 dispatch record, with status in each frame.
        wire = (
            align_up(wire, 32) + (32 if not combine else 0)
            if hw.soc_arch == "A5"
            else wire + (12 if not combine else 0)
        )
        if hw.soc_arch == "A5":
            wire = ceil(wire / 480) * 512
    return wire


class Mc2PhysicsKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec = cast(MoeDispatchKernelSpec, op.spec)
        abi = op.abi_binding
        impl = abi.implementation_id
        fused = impl in _FUSED
        combine = spec.stage == "combine" or impl in _SCATTER or impl.startswith("mc2_combine_")
        gather = (
            impl in _GATHER
            or impl in _SCATTER
            or spec.variant
            in {
                "moe_allgather_dispatch",
                "moe_reducescatter_combine",
            }
        )
        tp = impl in _TP
        fp_row = _row_bytes(spec.hidden_size, spec.dtype)
        ingress = _ports_bytes(op.input_ports, op.inputs)
        if fused:
            ingress = _ports_bytes(op.input_ports[:1], op.inputs[:1])
        ingress = ingress if op.input_ports or op.inputs else spec.tokens * fp_row
        egress = (
            _ports_bytes(op.output_ports, op.outputs)
            if op.output_ports or op.outputs
            else (
                spec.tokens
                if combine or fused or spec.routing is None
                else spec.routing.local_received_tokens
            )
            * _row_bytes(
                spec.hidden_size, spec.combine_dtype if combine or fused else spec.dispatch_dtype
            )
        )
        mode = abi.comm_quant_mode if abi.comm_quant_mode is not None else spec.comm_quant_mode
        wire = _wire_row_bytes(spec, hw, mode, combine=combine, framed=not (gather or tp))
        traffic = _routing_traffic(op, spec, wire, combine=combine, gather=gather)
        transfer, link_us = _transfer(op, hw, spec, traffic, "peer_transfer", off_chip=not fused)
        routing = spec.routing
        top_k = routing.top_k if routing else 1
        reduction = spec.hidden_size * spec.tokens * (2 * top_k - 1) if combine or fused else 0
        # Scale generation and requantization are skipped for an already materialized port.
        materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
        quantize = 3 * spec.tokens * spec.hidden_size if mode in {2, 4} and not materialized else 0
        if combine and mode == 4:
            quantize += (
                routing.local_received_tokens if routing else spec.tokens
            ) * spec.hidden_size
        stages = [
            LeafStageSpec(
                "issue_done",
                ResourceWorkTerms(
                    hbm_read_bytes=ingress,
                    mte2_aiv_bytes=ingress,
                    aiv_ops=quantize,
                    aiv_ops_by_dtype=(("fp32", quantize),) if quantize else (),
                ),
            )
        ]
        compute = _expert_stages(op, spec, hw) if fused else ()
        if tp and impl not in {"mc2_all_gather_matmul"}:
            stages.extend(_tp_matmul(op))
        stages.append(transfer)
        stages.append(LeafStageSpec("peer_arrival", keep_empty=True))
        if tp and impl == "mc2_all_gather_matmul":
            stages.extend(_tp_matmul(op))
        stages.extend(compute)
        if fused:
            returned = _routing_traffic(
                op,
                spec,
                _row_bytes(spec.hidden_size, spec.combine_dtype),
                combine=True,
                gather=False,
            )
            return_stage, return_us = _transfer(
                op, hw, spec, returned, "return_transfer", off_chip=False
            )
            stages.append(return_stage)
            link_us += return_us
        stages.append(
            LeafStageSpec(
                "drain_done",
                ResourceWorkTerms(
                    aiv_ops=reduction,
                    aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
                    hbm_write_bytes=egress,
                    mte3_bytes=egress,
                ),
            )
        )
        stages.append(LeafStageSpec("consumer_ready", keep_empty=True))
        total = _sum_work(stages)
        envelope = hw.dispatch_envelope
        floor_ms = envelope.min_kernel_floor_ms if envelope else 0.0
        lineage = _lineage(op, hw, total, link_us, floor_ms)
        edges = tuple(
            SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages, stages[1:], strict=False)
        )
        overlap = op.stream_overlap or StreamOverlapContract(op.stream_id, "comm_hccl_ep_mc2")
        return LeafExecutionProgram(
            op.occurrence_key,
            op.family,
            impl,
            "dag",
            total,
            lineage,
            overlap,
            op.output_ports,
            stages=tuple(stages),
            sync_edges=edges,
            floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="p15_dispatch_envelope"),
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=op.workspace_bytes,
                l2_miss_bytes=round(total.total_hbm_bytes),
                hbm_read_bytes=round(total.hbm_read_bytes),
                hbm_write_bytes=round(total.hbm_write_bytes),
                persistent_delta_bytes=spec.symmetric_recv_buffer_bytes,
                persistent_pool="megamoe_symbuf" if spec.symmetric_recv_buffer_bytes else "none",
            ),
        )


def _tp_matmul(op):
    # TP GEMM tiling is bound by the compiler in the precision-tagged work vector.
    work = op.declared_work
    if not work.aic_flops:
        raise ValueError("mc2_tp_matmul_requires_tagged_cube_work")
    return (
        LeafStageSpec(
            "matmul",
            ResourceWorkTerms(
                aic_flops=work.aic_flops,
                mte1_bytes=work.mte1_bytes,
                fixpipe_bytes=work.fixpipe_bytes,
            ),
        ),
    )


MC2_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "mc2",
    frozenset({"moe_dispatch"}),
    _IMPLEMENTATIONS,
    Mc2PhysicsKernel(),
    frozenset(
        {"cann_megamoe_fusion", "dynamic_mc2_dispatch", "enable_prefill_mc2", "tp_mc2_overlap"}
    ),
    upstream_sources=("cann/ops-transformer/mc2", "vllm-ascend/vllm_ascend/ops/fused_moe"),
)
