# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A routed exchange physics and dispatch ABI ports."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from math import ceil
from types import MappingProxyType
from typing import Final, Generic, TypeVar, get_args

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import FabricPortKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    RoutingRealizationContract,
    StreamOverlapContract,
    TheoreticalLowerBound,
    UrmaQueueEntry,
    UrmaQueueTrace,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    NativePeerProtocolSpec,
    PipeCapTerm,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import MoeTransportGeometry, TensorGeometry
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    MoeStage,
    PhysicalFamily,
    PhysicalKernelOp,
    PhysicalPort,
    PlanCaptureMode,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    CollectiveKind,
    DirectedPeerFlow,
    FabricRouteBinding,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
    resolve_port_key,
)
from mindie_agent.sim.schema.abi import OperandPortSig, SocArch, validate_soc_arch
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.scenario_contracts import ResolvedLayerGeometry


class _EpBufferCall(StrEnum):
    DISPATCH = "EPBuffer.dispatch"
    COMBINE = "EPBuffer.combine"


class _AbiPrecision(StrEnum):
    FP8_E4M3FN = "fp8_e4m3fn"
    NONE = "none"


class _FabricTier(StrEnum):
    INFER = "infer"


class _Collective(StrEnum):
    ALLGATHER = "allgather"


class _Executor(StrEnum):
    AIV = "aiv"
    CCU_MS = "ccu_ms"
    CCU_SCHED = "ccu_sched"


class _Scope(StrEnum):
    NODE = "node"
    PACKAGE = "package"


class _RoutingPolicy(StrEnum):
    BALANCED = "balanced"
    SOURCE_FORCE_EPLB = "source_force_eplb"


class _Padding(StrEnum):
    DROPLESS = "dropless"
    DROP_PAD = "drop_pad"


class _Transport(StrEnum):
    URMA = "URMA"


class _LinkSemantics(StrEnum):
    PER_PAIR = "per_pair"


class _Protocol(StrEnum):
    URMA_PEER = "urma_peer"


class _Dispatch(StrEnum):
    MOE_ALLGATHER_DISPATCH = "moe_allgather_dispatch"
    MOE_REDUCESCATTER_COMBINE = "moe_reducescatter_combine"
    MOE_ALLTOALL = "moe_alltoall"
    MOE_ALLTOALLV = "moe_alltoallv"


class _Pipe(StrEnum):
    HCCL_TX = "hccl_tx"
    HCCL_RX = "hccl_rx"


_MX_GROUP_SIZE: Final = 32
_URMA_ROWS_PER_WQE: Final = 6
_URMA_WQEBB_BYTES: Final = 64
_URMA_RESERVED_WQEBBS_PER_WQE: Final = 4
_URMA_WQE_HEADER_BYTES: Final = 48
_URMA_DATA_DESCRIPTOR_BYTES: Final = 32
_ROUTE_ID_BYTES: Final = 4
_EXPERT_COUNT_BYTES: Final = 4
_MX_SCALE_PACK = 2
_SCALAR_SHAPE: Final[tuple[int, ...]] = ()
_DISPATCH_QUANT_PASSTHROUGH = 0
_DISPATCH_QUANT_INT8 = 2
_DISPATCH_QUANT_MXFP8 = 4
_ABI_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "fp8": "fp8_e4m3fn", "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn", "mxfp8": "fp8_e4m3fn", "mx_fp8": "fp8_e4m3fn", "mxfp8_e4m3": "fp8_e4m3fn",
    "e8m0": "fp8_e8m0", "fp8_e8m0": "fp8_e8m0",
})
_DENSE_FLOAT_DTYPES = frozenset({"bf16", "fp16"})
_MX_QUANT_TOKENS = frozenset({"mx", "mx_fp8", "mxfp8", "dynamic_mx32", "4"})
_INT8_QUANT_TOKENS = frozenset({"per_token", "per_token_int8", "dynamic_per_token", "int8", "2"})


def _scale_shape(rows: int, width: int, *, group: int, pack: int) -> tuple[int, ...]:
    groups, pack_width = max(1, math.ceil(width / max(1, int(group)))), max(1, int(pack))
    return (int(rows), math.ceil(groups / pack_width), pack_width) if pack_width > 1 else ((int(rows), groups) if groups > 1 else (int(rows),))


def _norm_abi_dtype(raw: str, default: str = "") -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if tok in _ABI_DTYPE_ALIASES:
        return _ABI_DTYPE_ALIASES[tok]
    return tok or default


def _resolve_dispatch_quant_inputs(
    op: LogicalOpNode, route: MoeTransportGeometry, x: TensorGeometry | None,
    scales: TensorGeometry | None, payload: TensorGeometry | None,
) -> tuple[str, str, str, bool, str, int, int]:
    """Resolve activation, payload, and scale representation for the native call."""
    quant = op.quant
    activation = next((p for p in op.ports.tensor_inputs if p.port.value == PhysicalPort.X.value and p.dtype.present), None)
    in_dt = _norm_abi_dtype(
        (x.dtype.value.value if x is not None and x.dtype.present else "")
        or (activation.dtype.value.value if activation is not None else "")
        or quant.input_format.text_or()
        or (quant.input_dtype.value.value if quant.input_dtype.present else "")
        or (quant.source_dtype.value.value if quant.source_dtype.present else "")
        or (quant.activation_format.value.value if quant.activation_format.present else "")
        or (op.logical_inputs[0].dtype.value if op.logical_inputs else "")
    )
    if not in_dt:
        raise ModelingError(f"moe_transport_dispatch_input_dtype_required:{op.op_id}")
    out_dt = _norm_abi_dtype(
        (payload.dtype.value.value if payload is not None and payload.dtype.present else "")
        or route.route_dtype.text_or()
        or (quant.output_format.value if quant.output_format.present else "")
        or (quant.payload_dtype.value.value if quant.payload_dtype.present else "")
        or (quant.dispatch_dtype.value.value if quant.dispatch_dtype.present else "")
        or in_dt,
        in_dt,
    )
    qmode = quant.dispatch_quant_mode.value_or("none").strip().lower()
    mx_group = max(1, quant.activation_group_size.value_or(0) or quant.scale_group.value_or(_MX_GROUP_SIZE))
    scale_shape = scales.shape.value_or(()) if scales is not None else ()
    mx_pack = scale_shape[-1] if len(scale_shape) >= 3 else _MX_SCALE_PACK
    if scales is not None and scales.dtype.present:
        scale_dtype = _norm_abi_dtype(scales.dtype.value.value)
    elif in_dt == _AbiPrecision.FP8_E4M3FN.value:
        scale_dtype = _norm_abi_dtype(
            quant.activation_scale_format.text_or()
            or (quant.scale_dtype.value.value if quant.scale_dtype.present else "")
        )
    else:
        scale_dtype = ""
    if scale_dtype == _AbiPrecision.NONE.value:
        scale_dtype = ""
    has_scales = scales is not None or bool(scale_dtype)
    return in_dt, out_dt, qmode, has_scales, (scale_dtype or "fp8_e8m0") if has_scales else "", mx_group, max(1, mx_pack)


def _dispatch_port(
    role: str, dtype: str, shape: tuple[int, ...], quant_mode: str = "none",
    group_shape: tuple[int, ...] = _SCALAR_SHAPE, scale_dtype: str = "none", scale_shape: tuple[int, ...] = _SCALAR_SHAPE,
) -> OperandPortSig:
    return OperandPortSig.create(
        role=role, dtype=dtype, layout="ND", transposed=False, shape=shape,
        quant_mode=quant_mode, group_shape=group_shape, scale_dtype=scale_dtype, scale_shape=scale_shape,
    )


def project_native_dispatch_ports(
    op: LogicalOpNode,
    *,
    geom: ResolvedLayerGeometry,
    world_size: int,
    soc_arch: SocArch,
) -> tuple[tuple[OperandPortSig, ...], tuple[OperandPortSig, ...], int]:
    """Project native DispatchV2/V3 ports for the caller's registry verification."""
    validate_soc_arch(soc_arch, "dispatch_ports_soc_arch_invalid")
    ws = max(1, int(world_size))
    moe, token_work = op.execution.moe, op.execution.token_work
    route = moe.moe_route.value_or(MoeTransportGeometry())
    native_call = op.execution.lowering.native_call
    native_inputs = native_call.value.inputs if native_call.present else ()
    native_outputs = native_call.value.outputs if native_call.present else ()
    x = next((p for p in native_inputs if p.port.value == PhysicalPort.X.value), None)
    if x is None:
        x = next((p for p in op.ports.tensor_inputs if p.port.value == PhysicalPort.X.value), None)
    scales = next((p for p in native_inputs if p.port.value == PhysicalPort.SCALES.value), None)
    payload = next((p for p in native_outputs if p.port.value == PhysicalPort.EXPAND_X.value), None)
    x_shape = x.shape.value_or(()) if x is not None else ()
    port_in_shape = (
        op.ports.tensor_inputs[0].shape.value_or(())
        if op.ports.tensor_inputs else ()
    )
    port_out_shape = (
        op.ports.tensor_outputs[0].shape.value_or(())
        if op.ports.tensor_outputs else op.ports.output_shape.value_or(())
    )
    fallback_shape = x_shape or port_in_shape or port_out_shape
    hidden = max(1, (
        route.width.value_or(0)
        or token_work.row_elements.value_or(0)
        or (fallback_shape[-1] if len(fallback_shape) >= 2 and fallback_shape[-1] > 0 else 0)
        or geom.hidden_size
    ))
    default_rows = max(1, fallback_shape[0]) if fallback_shape else 1
    m = max(1, math.ceil(route.logical_rows.value_or(0) or token_work.source_rows.value_or(0) or default_rows))
    experts = max(0, moe.num_experts.value_or(0) or geom.num_routed_experts)
    top_k = max(1, route.top_k.value_or(0) or moe.top_k.value_or(0) or geom.num_experts_per_tok or 1)
    per_rank = max(1, (experts + ws - 1) // ws) if experts > 0 else 1
    payload_shape = payload.shape.value_or(()) if payload is not None else ()
    declared_cap = max(route.physical_rows.value_or(0), payload_shape[0] if payload_shape else 0)
    cap = max(m * ws * min(per_rank, top_k), declared_cap)
    in_dt, out_dt, qmode_tok, has_in_scales, in_scale_dt, mx_group, mx_pack = _resolve_dispatch_quant_inputs(
        op, route, x, scales, payload,
    )
    in_scale_shape = (
        (scales.shape.value_or(()) if scales is not None else ())
        or op.quant.activation_scale_shape.value_or(())
        or _scale_shape(m, hidden, group=mx_group, pack=mx_pack)
    )
    out_mx_scale_shape = _scale_shape(cap, hidden, group=mx_group, pack=mx_pack)
    expert_ids = _dispatch_port("expert_ids", "int32", (m, top_k))
    dispatch_quant_mode = _DISPATCH_QUANT_PASSTHROUGH
    if in_dt == _AbiPrecision.FP8_E4M3FN.value:
        dyn_scale_dt = in_scale_dt if has_in_scales else "fp8_e8m0"
        x_port = _dispatch_port("x", in_dt, (m, hidden), "mx_fp8", (mx_group,),
                                in_scale_dt if has_in_scales else "none", in_scale_shape if has_in_scales else ())
        inputs: tuple[OperandPortSig, ...] = (x_port, expert_ids)
        if has_in_scales:
            inputs = (*inputs, _dispatch_port("scales", in_scale_dt, in_scale_shape))
        expand_x = _dispatch_port("expand_x", out_dt or in_dt, (cap, hidden), "mx_fp8",
                                  (mx_group,), dyn_scale_dt, out_mx_scale_shape)
        dyn_scales_shape = out_mx_scale_shape
    else:
        inputs = (_dispatch_port("x", in_dt, (m, hidden), "dense"), expert_ids)
        dyn_scales_shape = (cap,)
        if qmode_tok in _MX_QUANT_TOKENS or (in_dt in _DENSE_FLOAT_DTYPES and out_dt == _AbiPrecision.FP8_E4M3FN.value):
            dispatch_quant_mode = _DISPATCH_QUANT_MXFP8
            dyn_scale_dt = "fp8_e8m0"
            dyn_scales_shape = out_mx_scale_shape
            expand_x = _dispatch_port("expand_x", "fp8_e4m3fn", (cap, hidden), "mx_fp8",
                                      (mx_group,), dyn_scale_dt, dyn_scales_shape)
        elif qmode_tok in _INT8_QUANT_TOKENS or out_dt == DTypeCode.INT8:
            dispatch_quant_mode = _DISPATCH_QUANT_INT8
            dyn_scale_dt = "fp32"
            expand_x = _dispatch_port("expand_x", "int8", (cap, hidden), "per_token",
                                      scale_dtype=dyn_scale_dt, scale_shape=dyn_scales_shape)
        else:
            dyn_scale_dt = "fp32"
            expand_x = _dispatch_port("expand_x", out_dt or in_dt, (cap, hidden), "dense")

    outputs = (
        expand_x,
        _dispatch_port('dynamic_scales', dyn_scale_dt, dyn_scales_shape),
        _dispatch_port('assist_info_for_combine', 'int32', (cap,)),
        _dispatch_port('expert_token_nums', 'int64', (per_rank,)),
        _dispatch_port('ep_recv_counts', 'int32', (ws,)),
        _dispatch_port('tp_recv_counts', 'int32', (1,)),
        _dispatch_port('expand_scales', 'fp32', (cap,)),
    )
    return inputs, outputs, dispatch_quant_mode


# Caller citations used when projecting source evidence.
_CALLER_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/fused_moe/token_dispatcher.py",
    "aa39922b50f2ae0762cf97f4e450dc08d50681e2dd1ae9ddd78e84dc84bfa81e",
)
_EP_TRANSPORT_VARIANTS = frozenset({"moe_ep_alltoall_low_latency", "moe_ep_alltoall_normal"})
_COLLECTIVES = MappingProxyType({
    "alltoallv": "moe_alltoallv",
    "alltoall": "moe_alltoall",
    "allgather": "moe_allgather_dispatch",
    "reduce_scatter": "moe_reducescatter_combine",
})
_TRANSPORT_COLLECTIVES = MappingProxyType({
    f"moe_transport_{implementation}": variant for implementation, variant in _COLLECTIVES.items()
})
_EP_BUFFER_CALLS = frozenset(_EpBufferCall)
_EP_EXCHANGE_STAGES = MappingProxyType({
    "ep_alltoall_dispatch": MoeStage.DISPATCH.value,
    "ep_alltoall_combine": MoeStage.COMBINE.value,
    _EpBufferCall.DISPATCH.value: MoeStage.DISPATCH.value,
    _EpBufferCall.COMBINE.value: MoeStage.COMBINE.value,
})
_MX4 = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1"})
_MX4_BLOCK_BYTES = 16
_MX8_BLOCK_BYTES = 32
_MX8 = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3"})
_EP_ALIGNMENT_BYTES = 32
_EP_SLOT_FIELDS = 2  # Source token index and master top-k slot after the expert slots.
_EP_DISPATCH_ROUTE_FIELDS = 2  # Destination buffer slot and global SGE index.
_URMA_SQ_CAPACITY_BLOCKS = 65_536
_URMA_SQ_BLOCKS_PER_PEER_BATCH = 16
_URMA_SQ_TOKENS_PER_BATCH = 8
_URMA_SQ_RESERVED_BLOCKS = 4
_INDEX_BYTES = 4
_EXPERT_ID_BYTES = 8
_WEIGHT_BYTES = 4
_P11: Final = "P11_simt"
_P12: Final = "P12_intracore_flag"
_P13: Final = "P13_crosscore_sync"
_VARIANT_COLLECTIVES: Mapping[str, CollectiveKind] = MappingProxyType({
    "moe_alltoallv": "alltoallv",
    "moe_alltoall": "alltoall",
    "moe_allgather_dispatch": "allgather",
    "moe_reducescatter_combine": "reduce_scatter",
})


def _payload_row(spec: MoeDispatchKernelSpec, dtype: str, local_tokens: float) -> tuple[int, int]:
    if dtype in _MX4 | _MX8:
        blocks = ceil(spec.hidden_size / _MX_GROUP_SIZE)
        return blocks * (_MX4_BLOCK_BYTES if dtype in _MX4 else _MX8_BLOCK_BYTES), (align_up(blocks, 2) if spec.stage == MoeStage.DISPATCH.value else 0)
    if spec.stage == MoeStage.DISPATCH.value and spec.activation_scale_bytes_per_row.present:
        return ceil(spec.hidden_size * dtype_bytes(dtype)), spec.activation_scale_bytes_per_row.value
    scales = spec.activation_scale_bytes if spec.stage == MoeStage.DISPATCH.value else 0
    if scales and (not local_tokens or scales % local_tokens):
        raise ValueError("moe_transport_non_integral_scale_row")
    return ceil(spec.hidden_size * dtype_bytes(dtype)), int(scales // local_tokens) if scales else 0


_RowCount = TypeVar("_RowCount", int, float)


@dataclass(frozen=True, slots=True)
class _RankTraffic(Generic[_RowCount]):
    sent: tuple[_RowCount, ...]
    received: tuple[_RowCount, ...]
    local: float
    reductions: int = 0


def _resolve_route(
    hw: ResolvedHardwareEnv, group: HcclCommGroup | None, local_die: int,
) -> FabricRouteBinding | None:
    if group is None or group.fabric_tier == _FabricTier.INFER.value:
        return None
    if not hw.fabric.present:
        raise ValueError(f"moe_transport_unknown_fabric_tier:{group.fabric_tier}")
    return resolve_fabric_route(hw, group, local_die=local_die)


def _hccl_exchange_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, route: FabricRouteBinding | None,
    traffic: _RankTraffic[int] | _RankTraffic[float], name: str, row_bytes: int, collective: CollectiveKind, dtype: str,
    *, reduce_precision: ComputePrecision = "bf16", reduced_bytes: int = 0,
    reductions: tuple[tuple[ComputePrecision, float], ...] = (),
    read_override: float | None = None, write_override: float | None = None,
    exchange_role: StageRole = StageRole.WORK,
) -> tuple[tuple[LeafStageSpec, ...], float]:
    sent_rows, recv_rows = sum(traffic.sent), sum(traffic.received)
    local_bytes = traffic.local * row_bytes
    if not (sent_rows or recv_rows):
        read = read_override if read_override is not None else local_bytes
        write = write_override if write_override is not None else local_bytes
        return (LeafStageSpec(name, ResourceWorkTerms(
            aiv_ops_by_dtype=reductions, hbm_read_bytes=read, hbm_write_bytes=write,
        ), stage_role=exchange_role),), 0.0
    if route is None:
        raise ValueError("moe_transport_missing_fabric_binding")
    outgoing = tuple(DirectedPeerFlow(peer, round(cnt * row_bytes)) for peer, cnt in enumerate(traffic.sent) if cnt)
    incoming = tuple(DirectedPeerFlow(peer, round(cnt * row_bytes)) for peer, cnt in enumerate(traffic.received) if cnt)
    tx_total, rx_total = sum(f.byte_count for f in outgoing), sum(f.byte_count for f in incoming)
    max_peer = round(max(max(traffic.sent, default=0), max(traffic.received, default=0)) * row_bytes)
    exec_payload = round(local_bytes) if (collective == _Collective.ALLGATHER.value and local_bytes > 0) else (max_peer if collective == _Collective.ALLGATHER.value else max(tx_total, rx_total))
    executor = resolve_hccl_executor(op, hw, route, collective=collective, payload_bytes=exec_payload, dtype=dtype)
    is_aiv, is_ccu, captured = executor == _Executor.AIV.value, executor in (_Executor.CCU_MS.value, _Executor.CCU_SCHED.value), op.capture_mode == PlanCaptureMode.ACLGRAPH_FULL.value
    has_blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=route.tier.tier).found
    has_eager = hw.primitive_band("P18_hccl_collective_band", "startup_ns", mode=route.tier.tier).found
    aiv_local_tier = is_aiv and route.tier.scope in {_Scope.NODE.value, _Scope.PACKAGE.value}
    charge_startup = True if is_ccu else (False if aiv_local_tier else (has_blocked if captured else has_eager))
    rd = WireRoundTraffic(
        stage_prefix=name, outgoing=outgoing, incoming=incoming, reduced_bytes=reduced_bytes,
        busiest_pair_bytes=max_peer, busiest_endpoint_bytes=max(tx_total, rx_total), wire_bytes=tx_total + rx_total,
    )
    emission = emit_wire_exchange_stages(
        route, executor, (rd,),
        WireExchangeOptions(
            collective=collective, captured=captured, charge_startup=charge_startup, charge_memory_copy=True,
            reduce_precision=reduce_precision, aicpu_launch_floor_ms=route.aicpu_launch_floor_ms,
        ),
    )
    remapped: list[LeafStageSpec] = []
    if aiv_local_tier:
        ready_us = (
            route.startup_blocked_us if (captured and has_blocked)
            else route.aiv_barrier_us if captured
            else route.startup_eager_us if has_eager
            else route.aiv_barrier_us + route.event_us
        )
        remapped.append(LeafStageSpec(f"{name}_ready", latency_ms=ready_us / 1_000.0, keep_empty=True, stage_role=StageRole.LAUNCH))
    for stage in emission.stages:
        if stage.stage_role is StageRole.WIRE_LAUNCH:
            remapped.append(replace(stage, stage_id=f"{name}_{stage.stage_id}", work=ResourceWorkTerms(),
                                    latency_ms=stage.latency_ms + stage.work.aicpu_ms, stage_role=StageRole.LAUNCH))
        elif stage.stage_role in {StageRole.RANK_BARRIER, StageRole.WIRE_STARTUP, StageRole.CCU_PRESYNC}:
            remapped.append(replace(stage, stage_id=f"{name}_ready", stage_role=StageRole.LAUNCH))
        elif stage.stage_role is StageRole.WIRE_EXCHANGE:
            read_b = read_override if read_override is not None else float(tx_total) + local_bytes
            write_b = write_override if write_override is not None else float(max(0, rx_total - reduced_bytes)) + local_bytes
            aiv_ops = reductions if (reductions and not reduced_bytes) else stage.work.aiv_ops_by_dtype
            work = replace(stage.work, aiv_ops_by_dtype=aiv_ops, mte2_aiv_bytes=read_b if is_aiv else 0.0,
                           mte3_bytes=write_b if is_aiv else 0.0, hbm_read_bytes=read_b, hbm_write_bytes=write_b)
            remapped.append(replace(stage, stage_id=name, work=work, stage_role=exchange_role))
        elif stage.stage_role is StageRole.WIRE_REDUCE:
            work = replace(stage.work, aiv_ops_by_dtype=reductions if is_aiv else ()) if reductions else stage.work
            remapped.append(replace(stage, stage_id=f"{name}.reduce", work=work))
        else:
            remapped.append(replace(stage, stage_id=f"{name}_{stage.stage_id}"))
    return tuple(remapped), emission.link_floor_us


def _routed_traffic(spec: MoeDispatchKernelSpec, rank: int, peers: int) -> _RankTraffic[int]:
    routing = spec.routing.value if spec.routing.present else None
    deep = spec.variant in _EP_TRANSPORT_VARIANTS
    combine = spec.stage == MoeStage.COMBINE.value
    if routing and not routing.ordered_routes and (
        (deep and routing.deduplicated_peer_rows)
        or (not deep and routing.peer_assignment_rows)
        or routing.uniform_source_assignments
    ):
        if peers != routing.ep_world_size:
            raise ValueError("moe_transport_routing_group_size_mismatch")
        outgoing, incoming, reductions = routing.uniform_rank_traffic(rank, deduplicate=deep)
        sent, received = (incoming, outgoing) if combine else (outgoing, incoming)
        return _RankTraffic(
            tuple(0 if peer == rank else count for peer, count in enumerate(sent)),
            tuple(0 if peer == rank else count for peer, count in enumerate(received)),
            outgoing[rank], reductions if combine else 0,
        )
    if routing and not deep and 0 < len(routing.ordered_routes) < routing.global_routed_tokens:
        # A balanced aggregate can describe the full exchange alongside a partial
        # route witness. Complete its pair counts from the uniform split.
        choices = routing.local_input_tokens * routing.top_k
        if (routing.routing_policy == _RoutingPolicy.BALANCED.value and routing.drop_pad_mode == _Padding.DROPLESS.value
                and routing.global_routed_tokens == choices * peers
                and routing.local_received_tokens == routing.max_rank_received_tokens == choices):
            per_peer, remainder = divmod(choices, peers)
            outgoing = tuple(per_peer + ((peer - rank) % peers < remainder) for peer in range(peers))
            incoming = tuple(per_peer + ((rank - peer) % peers < remainder) for peer in range(peers))
            observed = Counter((r.source_rank, r.destination_rank) for r in routing.ordered_routes)
            if any(count > per_peer + ((dst - src) % peers < remainder)
                   for (src, dst), count in observed.items()):
                raise ValueError("moe_transport_balanced_sample_exceeds_pair_count")
            sent, received = (incoming, outgoing) if combine else (outgoing, incoming)
            return _RankTraffic(
                tuple(0 if peer == rank else count for peer, count in enumerate(sent)),
                tuple(0 if peer == rank else count for peer, count in enumerate(received)),
                outgoing[rank],
            )
    if routing is None or not routing.ordered_routes:
        if peers > 1 and (spec.tokens or (routing and routing.global_routed_tokens)):
            raise ValueError("moe_transport_requires_ordered_routes")
        local = routing.local_received_tokens if routing else spec.tokens
        return _RankTraffic((0,) * peers, (0,) * peers, local)

    outgoing_counts: Counter[int] = Counter()
    incoming_counts: Counter[int] = Counter()
    token_destinations: Counter[int] = Counter()
    seen = set()
    local = reductions = 0
    for route in routing.ordered_routes:
        src, dst = route.source_rank, route.destination_rank
        if rank not in (src, dst):
            continue
        if deep:
            key = src, route.token_index, dst
            if key in seen:
                reductions += int(combine and dst == rank)
                continue
            seen.add(key)
            if combine and src == rank:
                token_destinations[route.token_index] += 1
        if src == dst:
            local += 1
        elif src == rank:
            outgoing_counts[dst] += 1
        else:
            incoming_counts[src] += 1
    sent_counts, received_counts = (incoming_counts, outgoing_counts) if combine else (outgoing_counts, incoming_counts)
    reductions += sum(count - 1 for count in token_destinations.values())
    return _RankTraffic(tuple(sent_counts[i] for i in range(peers)),
                        tuple(received_counts[i] for i in range(peers)), local, reductions)


def _aiv_stage(
    name: str, read: float, write: float, *,
    reductions: tuple[tuple[ComputePrecision, float], ...] = (),
) -> LeafStageSpec:
    return LeafStageSpec(name, ResourceWorkTerms(
        mte2_aiv_bytes=read, mte3_bytes=write, hbm_read_bytes=read, hbm_write_bytes=write,
        aiv_ops_by_dtype=reductions,
    ))


@dataclass(frozen=True, slots=True)
class _EpSync:
    barrier_ms: float
    flag_ms: float
    simt_ms: float

    @classmethod
    def from_hardware(cls, hw: ResolvedHardwareEnv) -> _EpSync:
        return cls(
            (hw.primitive_band(_P13, "mode0_aiv_barrier_ns").value_or(0.0)) / 1e6,
            (hw.primitive_band(_P12, "flag_ns").value_or(0.0)) / 1e6,
            (hw.primitive_band(_P11, "simt_launch_ns").value_or(0.0)) / 1e6,
        )

    def peer_barrier_ms(self, route: FabricRouteBinding | None) -> float:
        # Core 0 launches the remote signal VF while other AIVs wait at SyncAll.
        hop_ms = route.physical_hop_us / 1_000.0 if route is not None else 0.0
        return self.simt_ms + hop_ms


def _local_ep_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, routing: RoutingRealizationContract,
    hw: ResolvedHardwareEnv, payload: int, scales: int,
) -> tuple[LeafStageSpec, ...]:
    groups = routing.local_token_groups()
    tokens = sum(groups.values())
    if not tokens:
        role = StageRole.DISPATCH_PAYLOAD if spec.stage == MoeStage.DISPATCH.value else StageRole.WORK
        return (LeafStageSpec(spec.stage, keep_empty=True, stage_role=role),)
    expanded = sum(choices * count for choices, count in groups.items())
    top_k = routing.top_k
    full_call = op.abi_binding.implementation_id in _EP_BUFFER_CALLS
    sync = _EpSync.from_hardware(hw)
    barrier_ms, flag_ms, simt_ms = sync.barrier_ms, sync.flag_ms, sync.simt_ms
    # STARS issues each device task once at the runtime boundary. Only the
    # two SyncAll barriers, the SIMT launch and its flag wait occur here.
    prologue = LeafStageSpec(
        "local_route_ready", latency_ms=barrier_ms + barrier_ms + simt_ms + flag_ms,
    )
    weight_row = top_k * _WEIGHT_BYTES
    source_metadata_row = (top_k + _EP_SLOT_FIELDS) * _INDEX_BYTES
    if spec.stage == MoeStage.COMBINE.value:
        # combine.hpp loads every expert slot and stores one reduced BF16 row
        # in the local receive window. combine_utils.hpp uses BF16 for two
        # contiguous slots and FP32 accumulation for longer lists.
        payload = int(spec.hidden_size * dtype_bytes("bf16"))
        bf16_adds = groups[2] * spec.hidden_size
        fp32_adds = sum((choices - 1) * count for choices, count in groups.items() if choices > 2) * spec.hidden_size
        precision_counts: tuple[tuple[ComputePrecision, float], ...] = (("bf16", bf16_adds), ("fp32", fp32_adds))
        reductions = tuple((precision, count) for precision, count in precision_counts if count)
        window_row = payload + align_up(weight_row, _EP_ALIGNMENT_BYTES)
        reduce = _aiv_stage(
            "local_expert_reduce",
            expanded * (payload + _WEIGHT_BYTES) + tokens * source_metadata_row + _INDEX_BYTES,
            tokens * window_row,
            reductions=reductions,
        )
        drain = LeafStageSpec("local_reduce_done", latency_ms=flag_ms)
        if not full_call:
            return prologue, reduce, drain
        # The wrapper launches the separate token-order epilogue afterwards.
        join = LeafStageSpec("local_epilogue_ready", latency_ms=barrier_ms + flag_ms)
        epilogue = _aiv_stage(
            "local_unpermute", tokens * (window_row + top_k * _EXPERT_ID_BYTES),
            tokens * (payload + weight_row),
        )
        return prologue, reduce, drain, join, epilogue

    cached = any(port.port_name == PhysicalPort.CACHED_HANDLE.value for port in op.input_ports)
    route_row = top_k * _EXPERT_ID_BYTES if not cached else 0
    metadata_row = weight_row + (
        align_up(route_row, _EP_ALIGNMENT_BYTES) + _INDEX_BYTES if not cached else 0
    )
    scratch_row = align_up(metadata_row, _EP_ALIGNMENT_BYTES) + align_up(scales, _EP_ALIGNMENT_BYTES)
    input_tokens = routing.local_input_tokens
    metadata_read = input_tokens * (route_row + weight_row + scales)
    metadata_write = input_tokens * scratch_row
    # dispatch.hpp:130-142, 174-179, 197, 224, 255, 281-298 and 775-810.
    # The worker publishes the slots while the scalar pipe prepares metadata.
    # The cached path loads both handle arrays instead of writing them.
    worker_sync_ms = (hw.primitive_band(_P11, "syncthreads_ns").value_or(0.0)) / 1e6
    route_barriers = 1 + 1  # Clear UB and publish local slots.
    handle_bytes = input_tokens * top_k * _EP_DISPATCH_ROUTE_FIELDS * _INDEX_BYTES
    handle_write = 0
    if cached:
        route_read = handle_bytes + expanded * _EXPERT_ID_BYTES
    else:
        route_read = input_tokens * top_k * _EXPERT_ID_BYTES
        handle_write = handle_bytes
        route_barriers += 1 + 1 + 1  # Histograms, count publication, rank prefixes.
    metadata = LeafStageSpec("local_dispatch_metadata", ResourceWorkTerms(
        mte2_aiv_bytes=metadata_read, mte3_bytes=metadata_write,
        hbm_read_bytes=metadata_read + route_read, hbm_write_bytes=metadata_write + handle_write,
    ), latency_ms=route_barriers * worker_sync_ms, latency_from_first_service=True)
    # dispatch.hpp copies the padded metadata from scratch and hidden data
    # through UB into the receive window once per destination token.
    copy = LeafStageSpec("local_dispatch_copy", ResourceWorkTerms(
        mte2_aiv_bytes=tokens * payload, mte3_bytes=tokens * payload,
        hbm_read_bytes=tokens * (payload + scratch_row), hbm_write_bytes=tokens * (payload + scratch_row),
    ))
    # Uncached dispatch publishes the expert counts and the rank/expert prefix
    # sums before the persistent worker signals the scalar pipe.
    experts = routing.num_physical_experts
    count_work = ResourceWorkTerms() if cached else ResourceWorkTerms(
        hbm_read_bytes=(experts + 1) * _INDEX_BYTES,
        hbm_write_bytes=(experts + experts + 1) * _INDEX_BYTES,
    )
    drain = LeafStageSpec("local_dispatch_done", count_work,
                          latency_ms=flag_ms + flag_ms + worker_sync_ms * (1 + 1 + (not cached)))
    if not full_call:
        return prologue, metadata, copy, drain
    join = LeafStageSpec("local_epilogue_ready", latency_ms=barrier_ms + barrier_ms + flag_ms)
    permuted_rows = routing.dispatch_capacity_rows if routing.drop_pad_mode == _Padding.DROP_PAD.value else expanded
    epilogue = _aiv_stage(
        "local_permute", tokens * (payload + scratch_row),
        max(expanded, permuted_rows) * (payload + scales + _WEIGHT_BYTES)
        + (tokens * source_metadata_row if not cached else 0),
    )
    return prologue, metadata, copy, drain, join, epilogue


def _deep_queue(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, group: HcclCommGroup,
    traffic: _RankTraffic[int], row: int, startup_ms: float,
) -> NativePeerProtocolSpec:
    # URMA WQEs reserve four 64 B blocks and encode up to six 32 B data descriptors.
    # UBMEM peer copies bypass SQ/CQ submission.
    urma = group.transport == _Transport.URMA.value
    submissions = []
    drains = []
    for peer_index, count in enumerate(traffic.sent):
        if not count:
            continue
        peer = group.ranks[peer_index]
        if not urma:
            submissions.append(UrmaQueueEntry(peer, peer, 0, 1, 1, peer, count * row, "UBMEM"))
            continue
        completion_count = ceil(count / _URMA_ROWS_PER_WQE)
        drains.append((peer, completion_count))
        for batch, start in enumerate(range(0, count, _URMA_ROWS_PER_WQE)):
            rows = min(_URMA_ROWS_PER_WQE, count - start)
            wqe_bytes = _URMA_WQE_HEADER_BYTES + _URMA_DATA_DESCRIPTOR_BYTES * rows
            submissions.append(UrmaQueueEntry(
                peer, peer, _URMA_RESERVED_WQEBBS_PER_WQE * batch,
                ceil(wqe_bytes / _URMA_WQEBB_BYTES), _URMA_RESERVED_WQEBBS_PER_WQE, peer, rows * row,
            ))
    mode = op.abi_binding.comm_quant_mode.value if op.abi_binding.comm_quant_mode.present else None
    return NativePeerProtocolSpec(
        "urma_peer" if urma else "ubmem_peer", group.ranks, op.occurrence_key[2], row,
        max(1, len(submissions)), startup_ms, spec.status_bytes,
        mode if mode is not None else spec.comm_quant_mode,
        spec.independent_buffers, Slot.of(UrmaQueueTrace(tuple(submissions), tuple(drains))),
        incoming_peer_ranks=tuple(peer for peer, count in zip(group.ranks, traffic.received, strict=True) if count),
    )


def _deep_exchange_demands(
    route: FabricRouteBinding | None, hw: ResolvedHardwareEnv, traffic: _RankTraffic[int], row: int,
) -> tuple[tuple[PipeWorkTerm, ...], tuple[PipeCapTerm, ...], float, float]:
    sent_rows, recv_rows = sum(traffic.sent), sum(traffic.received)
    if not (sent_rows or recv_rows):
        return (), (), 0.0, 0.0
    if route is None:
        raise ValueError("moe_transport_missing_fabric_binding")
    tx_ports: defaultdict[FabricPortKey, float] = defaultdict(float)
    rx_ports: defaultdict[FabricPortKey, float] = defaultdict(float)
    for peer_idx, count in enumerate(traffic.sent):
        if count:
            tx_ports[resolve_port_key(route, route.ranks[peer_idx], "tx")] += count * row
    for peer_idx, count in enumerate(traffic.received):
        if count:
            rx_ports[resolve_port_key(route, route.ranks[peer_idx], "rx")] += count * row
    demands = (
        *(fabric_pipe_work("hccl_tx", amount, port, 0.0) for port, amount in tx_ports.items()),
        *(fabric_pipe_work("hccl_rx", amount, port, 0.0) for port, amount in rx_ports.items()),
    )
    wire = max(sum(tx_ports.values()), sum(rx_ports.values()))
    max_peer = max(max(traffic.sent, default=0), max(traffic.received, default=0)) * row
    p19_bw = hw.primitive_band("P19_direct_peer_window", "peer_bytes_per_s", mode=route.tier.tier)
    single_bw = min(route.service_bw_gbps, p19_bw.value / 1_000_000_000.0) if p19_bw.found else route.service_bw_gbps
    endpoint_bw = min(route.endpoint_peak_gbps, route.endpoint_peak_gbps * (single_bw / route.tier.physical_peak_gbps))
    pair_bw = single_bw * route.tier.rails if route.tier.semantics == _LinkSemantics.PER_PAIR.value else 0.0
    eff_bw = min(endpoint_bw, wire * pair_bw / max_peer) if (pair_bw > 0.0 and max_peer > 0) else endpoint_bw
    startup_ms = max(route.physical_hop_us, route.status_sync_us) / 1_000.0
    link_floor_us = wire / (route.endpoint_peak_gbps * 1_000.0)
    return demands, (PipeCapTerm("hccl", eff_bw * 1_000_000.0, rate_scope="chip_total"),), startup_ms, link_floor_us


def _deep_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, group: HcclCommGroup | None,
    traffic: _RankTraffic[int], payload: int, scales: int, route: FabricRouteBinding | None, hw: ResolvedHardwareEnv,
) -> tuple[tuple[LeafStageSpec, ...], NativePeerProtocolSpec | None, float]:
    if not spec.routing.present:
        raise ValueError("ep_alltoall_requires_routing_realization")
    top_k = spec.routing.value.top_k
    cached = any(port.port_name == PhysicalPort.CACHED_HANDLE.value for port in op.input_ports)
    if spec.stage == MoeStage.COMBINE.value:
        row = 2 * spec.hidden_size + align_up(4 * top_k, 32)
        if group and group.transport == _Transport.URMA.value:
            peer_batches = (len(group.ranks) - 1) * ceil(spec.tokens / _URMA_SQ_TOKENS_PER_BATCH)
            required_blocks = _URMA_SQ_BLOCKS_PER_PEER_BATCH * peer_batches + _URMA_SQ_RESERVED_BLOCKS
            if required_blocks > _URMA_SQ_CAPACITY_BLOCKS:
                raise ValueError("ep_alltoall_combine_sq_capacity_exceeded")
    else:
        metadata_bytes = (_ROUTE_ID_BYTES * top_k if cached
                          else align_up(8 * top_k, 32) + _ROUTE_ID_BYTES * top_k + _EXPERT_COUNT_BYTES)
        row = payload + align_up(scales, 32) + align_up(metadata_bytes, 32)
    demands, caps, startup_ms, link_floor_us = _deep_exchange_demands(route, hw, traffic, row)
    read_bytes = (sum(traffic.sent) + traffic.local) * row
    write_bytes = (sum(traffic.received) + traffic.local) * row
    native = _deep_queue(op, spec, group, traffic, row, startup_ms) if group and demands else None
    submissions = native.queue_trace.value.submissions if native and native.protocol_kind == _Protocol.URMA_PEER.value else ()
    sync = _EpSync.from_hardware(hw)
    prologue = sync.barrier_ms + sync.barrier_ms + (sync.peer_barrier_ms(route) if group else 0.0)
    # Dispatch runs the persistent routing VF. Combine loads its peer table
    # in a VF before issuing the metadata/WQE tasks.
    prologue += sync.simt_ms + sync.flag_ms
    ready = LeafStageSpec("peer_routes_ready", latency_ms=prologue, keep_empty=True, stage_role=StageRole.LAUNCH)
    issue = LeafStageSpec("issue_done", ResourceWorkTerms(
        hbm_read_bytes=read_bytes, mte2_aiv_bytes=read_bytes,
        hbm_write_bytes=_URMA_WQEBB_BYTES * sum(entry.wqebb_count for entry in submissions),
    ))
    arrival = LeafStageSpec("peer_arrival", ResourceWorkTerms(extended=demands), latency_ms=startup_ms, caps=caps,
                            stage_role=StageRole.PEER_ARRIVAL)
    # The separate epilogues join the peer barrier after the incoming writes.
    # Dispatch sets kSyncAtStart, while combine starts at the store fence.
    finish = sync.flag_ms
    if op.abi_binding.implementation_id in _EP_BUFFER_CALLS:
        finish += sync.barrier_ms + (sync.peer_barrier_ms(route) if group else 0.0)
        if spec.stage == MoeStage.DISPATCH.value:
            finish += sync.barrier_ms
        if submissions:
            finish += sync.barrier_ms
    drain = LeafStageSpec("drain_done", ResourceWorkTerms(hbm_read_bytes=_URMA_WQEBB_BYTES * len(submissions)), latency_ms=finish)
    reductions: tuple[tuple[ComputePrecision, float], ...] = (("bf16", traffic.reductions * spec.hidden_size),) if traffic.reductions else ()
    consumer = LeafStageSpec("consumer_ready", ResourceWorkTerms(
        hbm_write_bytes=write_bytes, mte3_bytes=write_bytes, aiv_ops_by_dtype=reductions,
    ), keep_empty=True)
    return (ready, issue, arrival, drain, consumer), native, link_floor_us


_COMPUTE_PRECISIONS: Final[tuple[ComputePrecision, ...]] = get_args(ComputePrecision)
_REDUCTION_PRECISIONS: Final[Mapping[str, ComputePrecision]] = MappingProxyType({
    **{precision: precision for precision in _COMPUTE_PRECISIONS},
    "bfloat16": DTypeCode.BF16.value,
    "float16": DTypeCode.FP16.value,
})


def _reduction_precision(dtype: str) -> ComputePrecision:
    if dtype not in _REDUCTION_PRECISIONS:
        raise ValueError(f"moe_transport_reduction_dtype_unsupported:{dtype}")
    return _REDUCTION_PRECISIONS[dtype]


def _stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> tuple[tuple[LeafStageSpec, ...], NativePeerProtocolSpec | None, float]:
    group = op.hccl_group.value if op.hccl_group.present else None
    routing = spec.routing.value if spec.routing.present else None
    peers = len(group.ranks) if group else routing.ep_world_size if routing else 1
    rank = group.ranks.index(op.occurrence_key[2]) if group else 0
    if routing and peers != routing.ep_world_size:
        raise ValueError("moe_transport_ep_group_mismatch")
    if routing and (spec.is_draft_model or routing.is_draft_layer) and routing.routing_policy == _RoutingPolicy.SOURCE_FORCE_EPLB.value:
        raise ValueError("moe_transport_draft_force_eplb_realization")
    deep = spec.variant in _EP_TRANSPORT_VARIANTS
    route = _resolve_route(hw, group, op.occurrence_key[2])
    combining = spec.stage == MoeStage.COMBINE.value
    dtype = spec.combine_dtype if combining else spec.dispatch_dtype
    payload, scales = _payload_row(spec, dtype, routing.local_input_tokens if routing else spec.tokens)
    if combining:
        scales = scales if dtype in _MX4 | _MX8 else 0
    if deep and peers == 1 and routing:
        return _local_ep_stages(op, spec, routing, hw, payload, scales), None, 0.0
    if spec.variant in {_Dispatch.MOE_ALLGATHER_DISPATCH.value, _Dispatch.MOE_REDUCESCATTER_COMBINE.value}:
        rows = tuple(0 if index == rank else spec.tokens for index in range(peers))
        gather_traffic = _RankTraffic(rows, rows, spec.tokens)
        nreduce = sum(rows) * spec.hidden_size if combining else 0
        precision = _reduction_precision(dtype) if nreduce else "bf16"
        reductions: tuple[tuple[ComputePrecision, float], ...] = ((precision, nreduce),) if nreduce else ()
        row_bytes = payload + scales
        local_bytes = spec.tokens * row_bytes
        stages, floor_us = _hccl_exchange_stages(
            op, hw, route, gather_traffic, spec.variant, row_bytes,
            _VARIANT_COLLECTIVES[spec.variant], dtype,
            reduce_precision=precision,
            reduced_bytes=round(sum(rows) * row_bytes) if combining else 0,
            reductions=reductions,
            read_override=None if combining else local_bytes,
            write_override=local_bytes if combining else None,
        )
        return stages, None, floor_us

    traffic = _routed_traffic(spec, rank, peers)
    if deep:
        return _deep_stages(op, spec, group, traffic, payload, scales, route, hw)
    abi = op.abi_binding
    leaf_only = abi.aclnn_symbol == abi.implementation_id
    collective: CollectiveKind = "alltoall" if spec.variant == _Dispatch.MOE_ALLTOALL.value else "alltoallv"
    if spec.variant == _Dispatch.MOE_ALLTOALLV.value and not combining and routing and peers > 1:
        values, val_floor = _hccl_exchange_stages(op, hw, route, traffic, "values_alltoallv", payload, "alltoallv", dtype)
        if leaf_only:
            return values, None, val_floor
        has_external_counts_gather = any(port.port_name in {PhysicalPort.SEND_COUNTS.value, PhysicalPort.RECV_COUNTS.value} for port in op.input_ports)
        hist: tuple[LeafStageSpec, ...] = ()
        hist_floor = 0.0
        if not has_external_counts_gather:
            counts = tuple(int(peer != rank) for peer in range(peers))
            count_row = _EXPERT_COUNT_BYTES * routing.num_physical_experts
            hist, hist_floor = _hccl_exchange_stages(
                op, hw, route, _RankTraffic(counts, counts, 1), "expert_counts_allgather", count_row,
                "allgather", "int32", read_override=float(count_row),
            )
        scale_stages, scale_floor = (
            _hccl_exchange_stages(
                op, hw, route, traffic, "scales_alltoallv", scales, "alltoallv", "fp32",
                exchange_role=StageRole.DISPATCH_SCALES,
            )
            if scales else ((), 0.0)
        )
        return (*hist, *scale_stages, *values), None, hist_floor + scale_floor + val_floor
    stage_role = StageRole.DISPATCH_PAYLOAD if spec.stage == MoeStage.DISPATCH.value else StageRole.WORK
    stages, floor_us = _hccl_exchange_stages(
        op, hw, route, traffic, spec.stage, payload + scales, collective, dtype, exchange_role=stage_role,
    )
    return stages, None, floor_us


class MoeTransportLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        if not isinstance(op.spec, MoeDispatchKernelSpec):
            raise ValueError("moe_transport_requires_dispatch_spec")
        spec = op.spec
        impl = abi.implementation_id
        if spec.variant in _EP_TRANSPORT_VARIANTS and op.family == PhysicalFamily.MOE_TRANSPORT.value:
            matches = impl in _EP_EXCHANGE_STAGES and _EP_EXCHANGE_STAGES[impl] == spec.stage
        else:
            collectives = _COLLECTIVES if op.family == PhysicalFamily.COLLECTIVES.value else _TRANSPORT_COLLECTIVES
            matches = impl in collectives and collectives[impl] == spec.variant and spec.stage in {MoeStage.DISPATCH.value, MoeStage.COMBINE.value}
        if not matches:
            raise ValueError(f"moe_transport_unsupported_binding:{impl}:{spec.variant}:{spec.stage}")
        stages, native, wire_floor_us = _stages(op, spec, hw)
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages))
        hccl_bytes = sum(max(sum(t.amount for t in s.work.extended if t.pipe == _Pipe.HCCL_TX.value),
                             sum(t.amount for t in s.work.extended if t.pipe == _Pipe.HCCL_RX.value)) for s in stages)
        work = ResourceWorkTerms(
            aicpu_ms=sum(s.work.aicpu_ms for s in stages),
            aiv_ops_by_dtype=tuple(t for s in stages for t in s.work.aiv_ops_by_dtype),
            mte2_aiv_bytes=sum(s.work.mte2_aiv_bytes for s in stages), mte3_bytes=sum(s.work.mte3_bytes for s in stages),
            hbm_read_bytes=sum(s.work.hbm_read_bytes for s in stages), hbm_write_bytes=sum(s.work.hbm_write_bytes for s in stages),
            hccl_bytes=hccl_bytes, extended=tuple(t for s in stages for t in s.work.extended),
        )
        arch = hw.microarch.value if hw.microarch.present else None
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        read, write = work.hbm_read_bytes / (read_rate * 1000), work.hbm_write_bytes / (write_rate * 1000)
        hbm = hbm_service_time(read, write, alpha)
        vector = work.vector_time_us(dict(hw.vector_peaks_tflops))
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != PlanCaptureMode.EAGER.value, op.capture_mode,
            "aclgraph_replay" if op.capture_mode != PlanCaptureMode.EAGER.value else "eager_host_dispatch",
        ))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "HCCL" if work.hccl_bytes else "AIV", capture,
            TheoreticalLowerBound(vector, hbm, wire_floor_us, l_star_us=max(vector, hbm, wire_floor_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "native_peer" if native else "dag", work, lineage,
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_ep_mc2")),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges, native_peer=Slot.of(native) if native is not None else Slot.empty(),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                l2_miss_bytes=int(work.total_hbm_bytes), hbm_read_bytes=int(work.hbm_read_bytes),
                hbm_write_bytes=int(work.hbm_write_bytes)),
        )


MOE_TRANSPORT_DESCRIPTOR = LeafKernelDescriptor(
    "moe_transport", frozenset({"moe_dispatch"}),
    frozenset(_TRANSPORT_COLLECTIVES.keys() | _EP_EXCHANGE_STAGES.keys()),
    MoeTransportLeaf(),
    frozenset({"shared_expert_multistream_overlap", "sequence_parallel", "enable_shared_expert_dp",
               "eplb", "force_eplb", "ep_alltoall"}),
    upstream_sources=(_CALLER_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY.relative_path, "ep_alltoall-Ascend EPBuffer"),
)
