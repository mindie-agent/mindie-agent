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
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from types import MappingProxyType
from typing import Final, Generic, Literal, TypeVar

from mindie_agent.sim.ir import FabricPortKey, HcclOpExpansionMode, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PrimitiveId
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
    FabricPipeWork,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    NativePeerProtocolSpec,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.op_domain_contracts import MoeTransportGeometry, TensorGeometry
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.abi import OperandPortSig, SocArch, validate_soc_arch
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.scenario import ResolvedLayerGeometry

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
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8": "fp8_e4m3fn",
    "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "mxfp8": "fp8_e4m3fn",
    "mx_fp8": "fp8_e4m3fn",
    "mxfp8_e4m3": "fp8_e4m3fn",
    "e8m0": "fp8_e8m0",
    "fp8_e8m0": "fp8_e8m0",
})
_DENSE_FLOAT_DTYPES = frozenset({"bf16", "fp16"})
_MX_QUANT_TOKENS = frozenset({"mx", "mx_fp8", "mxfp8", "dynamic_mx32", "4"})
_INT8_QUANT_TOKENS = frozenset({"per_token", "per_token_int8", "dynamic_per_token", "int8", "2"})


def _scale_shape(rows: int, width: int, *, group: int, pack: int) -> tuple[int, ...]:
    groups = max(1, math.ceil(width / max(1, int(group))))
    pack_width = max(1, int(pack))
    if pack_width > 1:
        return int(rows), math.ceil(groups / pack_width), pack_width
    return (int(rows), groups) if groups > 1 else (int(rows),)


def _norm_abi_dtype(raw: str, default: str = "") -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if not tok:
        return default
    return _ABI_DTYPE_ALIASES.get(tok, tok)


def _resolve_dispatch_quant_inputs(
    op: OpSpec,
    route: MoeTransportGeometry,
    x: TensorGeometry | None,
    scales: TensorGeometry | None,
    payload: TensorGeometry | None,
) -> tuple[str, str, str, bool, str, int, int]:
    """Resolve activation, payload, and scale representation for the native call."""
    abi = op.precision_abi.value if op.precision_abi.present else None
    quant = op.quant
    in_dt = _norm_abi_dtype(
        (x.dtype.value.value if x is not None and x.dtype.present else "")
        or quant.input_format.text_or()
        or (quant.input_dtype.value.value if quant.input_dtype.present else "")
        or (quant.source_dtype.value.value if quant.source_dtype.present else "")
        or (abi.input_dtype if abi is not None else "")
        or (quant.activation_format.value.value if quant.activation_format.present else "")
        or op.dtype
    )
    if not in_dt:
        raise ModelingError(f"moe_transport_dispatch_input_dtype_required:{op.op_id}")
    out_dt = _norm_abi_dtype(
        (payload.dtype.value.value if payload is not None and payload.dtype.present else "")
        or route.route_dtype.text_or()
        or (quant.output_format.value if quant.output_format.present else "")
        or (quant.payload_dtype.value.value if quant.payload_dtype.present else "")
        or (quant.dispatch_dtype.value.value if quant.dispatch_dtype.present else "")
        or (abi.output_dtype if abi is not None else "")
        or in_dt,
        in_dt,
    )
    qmode = quant.dispatch_quant_mode.value_or("none").strip().lower()
    mx_group = max(1, quant.activation_group_size.value_or(0) or quant.scale_group.value_or(_MX_GROUP_SIZE))
    scale_shape = scales.shape.value_or(()) if scales is not None else ()
    mx_pack = scale_shape[-1] if len(scale_shape) >= 3 else _MX_SCALE_PACK
    if scales is not None and scales.dtype.present:
        scale_dtype = _norm_abi_dtype(scales.dtype.value.value)
    elif in_dt == "fp8_e4m3fn":
        scale_dtype = _norm_abi_dtype(
            quant.activation_scale_format.text_or()
            or (quant.scale_dtype.value.value if quant.scale_dtype.present else "")
            or (abi.act_scale_dtype if abi is not None else "")
        )
    else:
        scale_dtype = ""
    if scale_dtype == "none":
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
    op: OpSpec,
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
    native = native_call.value if native_call.present else None
    inputs_by_name = {item.port.value: item for item in native.inputs} if native is not None else {}
    outputs_by_name = {item.port.value: item for item in native.outputs} if native is not None else {}
    x = inputs_by_name.get("x")
    scales = inputs_by_name.get("scales")
    payload = outputs_by_name.get("expand_x")
    x_shape = x.shape.value_or(()) if x is not None else ()
    hidden = max(1, (
        route.width.value_or(0)
        or token_work.row_elements.value_or(0)
        or (x_shape[-1] if len(x_shape) >= 2 else 0)
        or (op.local_shape[-1] if len(op.local_shape) >= 2 and op.local_shape[-1] > 0 else 0)
        or geom.hidden_size
    ))
    default_rows = max(1, op.local_shape[0]) if op.local_shape else 1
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
    if in_dt == "fp8_e4m3fn":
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
        if qmode_tok in _MX_QUANT_TOKENS or (in_dt in _DENSE_FLOAT_DTYPES and out_dt == "fp8_e4m3fn"):
            dispatch_quant_mode = _DISPATCH_QUANT_MXFP8
            dyn_scale_dt = "fp8_e8m0"
            dyn_scales_shape = out_mx_scale_shape
            expand_x = _dispatch_port("expand_x", "fp8_e4m3fn", (cap, hidden), "mx_fp8",
                                      (mx_group,), dyn_scale_dt, dyn_scales_shape)
        elif qmode_tok in _INT8_QUANT_TOKENS or out_dt == "int8":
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
_CALLER_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/token_dispatcher.py', '')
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
_EP_EXCHANGE_STAGES = MappingProxyType({
    "ep_alltoall_dispatch": "dispatch",
    "ep_alltoall_combine": "combine",
    "EPBuffer.dispatch": "dispatch",
    "EPBuffer.combine": "combine",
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


# AICPU AllToAllV mesh cost model: twelve device control tasks at 2 us each.
_AICPU_MESH_CONTROL_TASKS = 12
_AICPU_CONTROL_TASK_US = 2.0
_AICPU_LOCAL_COPY_GBPS = 1_400.0


def _payload_row(spec: MoeDispatchKernelSpec, dtype: str, local_tokens: float) -> tuple[int, int]:
    if dtype in _MX4 | _MX8:
        blocks = ceil(spec.hidden_size / _MX_GROUP_SIZE)
        return blocks * (_MX4_BLOCK_BYTES if dtype in _MX4 else _MX8_BLOCK_BYTES), (align_up(blocks, 2) if spec.stage == "dispatch" else 0)
    if spec.stage == "dispatch" and spec.activation_scale_bytes and spec.activation_scale_bytes_per_row.present:
        return ceil(spec.hidden_size * dtype_bytes(dtype)), spec.activation_scale_bytes_per_row.value
    scales = spec.activation_scale_bytes if spec.stage == "dispatch" else 0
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

    def exchange(
        self, stage: str, row_bytes: int, link: _Link, *,
        reductions: tuple[tuple[ComputePrecision, float], ...] = (), native: bool = False,
    ) -> LeafStageSpec:
        sent, received = sum(self.sent), sum(self.received)
        read = (sent + self.local) * row_bytes
        write = (received + self.local) * row_bytes
        demands = link.demands(sent * row_bytes, received * row_bytes)
        wire = max((term.amount for term in demands), default=0)
        caps, startup = link.service(wire, max((*self.sent, *self.received), default=0) * row_bytes)
        # Charge the critical direction once on the shared full-duplex row.
        if demands and not native:
            link_cap = caps[0]
            caps += tuple(replace(link_cap, pipe=term.port.engine_resource_name) for term in demands)
        return LeafStageSpec(stage, ResourceWorkTerms(
            aiv_ops_by_dtype=reductions, hbm_read_bytes=read, hbm_write_bytes=write, extended=demands,
        ), latency_ms=startup, caps=caps)


@dataclass(frozen=True, slots=True)
class _Link:
    peak: float = 0.0
    rate: float = 0.0
    pair_rate: float = 0.0
    port_rate: float = 0.0
    startup: float = 0.0
    ports: tuple[FabricPortKey, FabricPortKey] | None = None
    hop: float = 0.0
    blocked_startup: float = 0.0

    def demands(self, sent: float, received: float) -> tuple[FabricPipeWork, ...]:
        if not (sent or received):
            return ()
        if self.ports is None:
            raise ValueError("moe_transport_missing_fabric_binding")
        tx, rx = self.ports
        return tuple(term for term in (
            FabricPipeWork("hccl_tx", sent, "bytes", tx, self.port_rate),
            FabricPipeWork("hccl_rx", received, "bytes", rx, self.port_rate),
        ) if term.amount)

    def service(self, wire: float, max_peer: float) -> tuple[tuple[PipeCapTerm, ...], float]:
        if not wire:
            return (), 0.0
        if not self.rate:
            raise ValueError("moe_transport_missing_fabric_binding")
        rate = min(self.rate, wire * self.pair_rate / max_peer) if self.pair_rate else self.rate
        return (PipeCapTerm("hccl", rate, rate_scope="chip_total"),), self.startup


def _link(
    hw: ResolvedHardwareEnv, group: HcclCommGroup | None, rank: int, deep: bool, *, eager: bool,
) -> _Link:
    if group is None or group.fabric_tier == "infer":
        return _Link()
    tier = None
    if hw.fabric.present:
        tier_slot = hw.fabric.value.tier(group.fabric_tier)
        if tier_slot.found:
            tier = tier_slot.value
    overlay = next((row for row in hw.links if row.fabric_tier == group.fabric_tier), None)
    if overlay is not None:
        nominal_peak = overlay.physical_peak_gbps or overlay.bw_gbps
    elif tier is not None:
        nominal_peak = tier.aggregate_physical_peak_gbps(len(group.ranks))
    else:
        raise ValueError(f"moe_transport_unknown_fabric_tier:{group.fabric_tier}")
    peak = group.effective_rank_peak_gbps or nominal_peak
    if tier is not None:
        single_rate = tier.service_bw_gbps
        rate = peak * single_rate / tier.physical_peak_gbps
        propagation = tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us
    elif overlay is not None:
        single_rate = rate = overlay.bw_gbps
        propagation = overlay.latency_us
    else:
        raise ValueError(f"moe_transport_unknown_fabric_tier:{group.fabric_tier}")
    primitive: PrimitiveId = "P19_direct_peer_window" if deep else "P18_hccl_collective_band"
    metric = "peer_bytes_per_s" if deep else "link_bytes_per_s"
    band = hw.primitive_band(primitive, metric, mode=group.fabric_tier)
    if band.found:
        measured = band.value / 1e9
        rate *= min(1.0, measured / single_rate)
        single_rate = min(single_rate, measured)
    startup_metric = "status_sync_ns" if deep else "startup_ns" if eager else "startup_blocked_ns"
    startup = hw.primitive_band(primitive, startup_metric, mode=group.fabric_tier)
    blocked = hw.primitive_band(primitive, "startup_blocked_ns", mode=group.fabric_tier) if not deep else None
    if not startup.found and blocked is not None and eager:
        startup = blocked
    pair_rate = single_rate * (tier.rails if tier else 1) if group.link_semantics == "per_pair" else 0.0
    # Per-pair dispatch aggregates independent links on one rank row. A port
    # shared with other collectives carries the tier's effective service rate.
    port_rate = peak if tier is None or tier.semantics == "per_pair" else tier.service_bw_gbps * tier.rails
    protocol = (tier.protocol.upper() if tier is not None else "")
    resource_kind: Literal["nic_port", "sio_link", "hccs_port", "switch_rail", "pcie_rc"]
    if protocol.startswith("SIO") or group.fabric_tier == "d2d_intra_package":
        resource_kind = "sio_link"
    elif protocol.startswith(("ROCE", "URMA")) or group.fabric_tier in {"d2d_inter_node", "d2d_inter_pod"}:
        resource_kind = "nic_port"
    elif protocol.startswith("PCIE"):
        resource_kind = "pcie_rc"
    elif protocol.startswith("HCCS"):
        resource_kind = "hccs_port"
    else:
        resource_kind = "switch_rail"
    ranks_per_node = hw.fabric.value.ranks_per_node if hw.fabric.present else hw.die_count_per_node
    node = rank // ranks_per_node
    endpoint = f"{group.fabric_tier}:{rank}"
    ports = (FabricPortKey(resource_kind, node, endpoint, "tx"), FabricPortKey(resource_kind, node, endpoint, "rx"))
    hop = propagation / 1e3
    return _Link(peak, min(peak, rate) * 1e6, pair_rate * 1e6, port_rate * 1e6,
                 startup=max(hop, startup.value_or(0.0) / 1e6), ports=ports, hop=hop,
                 blocked_startup=(blocked.value_or(0.0) if blocked is not None else 0.0) / 1e6)


def _routed_traffic(spec: MoeDispatchKernelSpec, rank: int, peers: int) -> _RankTraffic[int]:
    routing = spec.routing.value if spec.routing.present else None
    deep = spec.variant in _EP_TRANSPORT_VARIANTS
    combine = spec.stage == "combine"
    if routing and not routing.ordered_routes and routing.uniform_source_assignments:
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
        if (routing.routing_policy == "balanced" and routing.drop_pad_mode == "dropless"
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
    aiv_issue_ms: float

    @classmethod
    def from_hardware(cls, hw: ResolvedHardwareEnv) -> _EpSync:
        return cls(
            (hw.primitive_band(_P13, "mode0_aiv_barrier_ns").value_or(0.0)) / 1e6,
            (hw.primitive_band(_P12, "flag_ns").value_or(0.0)) / 1e6,
            (hw.primitive_band(_P11, "simt_launch_ns").value_or(0.0)) / 1e6,
            (hw.primitive_band("P15_rts_stars", "aiv_first_issue_ns").value_or(0.0)) / 1e6,
        )

    def peer_barrier_ms(self, link: _Link) -> float:
        # Core 0 launches the remote signal VF while other AIVs wait at SyncAll.
        return self.simt_ms + link.hop


def _local_ep_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, routing: RoutingRealizationContract,
    hw: ResolvedHardwareEnv, payload: int, scales: int,
) -> tuple[LeafStageSpec, ...]:
    groups = routing.local_token_groups()
    tokens = sum(groups.values())
    if not tokens:
        return (LeafStageSpec(spec.stage, keep_empty=True),)
    expanded = sum(choices * count for choices, count in groups.items())
    top_k = routing.top_k
    full_call = op.abi_binding.implementation_id.startswith("EPBuffer.")
    sync = _EpSync.from_hardware(hw)
    barrier_ms, flag_ms, simt_ms = sync.barrier_ms, sync.flag_ms, sync.simt_ms
    # InitSocState precedes both barriers and the SIMT launch. Charge first
    # AIV issue on this kernel as well as on a separately launched epilogue.
    prologue = LeafStageSpec(
        "local_route_ready", latency_ms=sync.aiv_issue_ms + barrier_ms + barrier_ms + simt_ms + flag_ms,
    )
    weight_row = top_k * _WEIGHT_BYTES
    source_metadata_row = (top_k + _EP_SLOT_FIELDS) * _INDEX_BYTES
    if spec.stage == "combine":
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
        join = LeafStageSpec("local_epilogue_ready", latency_ms=sync.aiv_issue_ms + barrier_ms + flag_ms)
        epilogue = _aiv_stage(
            "local_unpermute", tokens * (window_row + top_k * _EXPERT_ID_BYTES),
            tokens * (payload + weight_row),
        )
        return prologue, reduce, drain, join, epilogue

    cached = any(port.port_name == "cached_handle" for port in op.input_ports)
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
    join = LeafStageSpec("local_epilogue_ready", latency_ms=sync.aiv_issue_ms + barrier_ms + barrier_ms + flag_ms)
    permuted_rows = routing.dispatch_capacity_rows if routing.drop_pad_mode == "drop_pad" else expanded
    epilogue = _aiv_stage(
        "local_permute", tokens * (payload + scratch_row),
        max(expanded, permuted_rows) * (payload + scales + _WEIGHT_BYTES)
        + (tokens * source_metadata_row if not cached else 0),
    )
    return prologue, metadata, copy, drain, join, epilogue


def _hccl_payload(
    traffic: _RankTraffic[int], name: str, row: int, link: _Link, mode: HcclOpExpansionMode,
    *, staged_mesh: bool,
) -> tuple[LeafStageSpec, ...]:
    exchange = traffic.exchange(name, row, link)
    aiv = mode == "AIV"
    scratch = staged_mesh and mode in {"AI_CPU", "AIV"}
    if aiv:
        # In the AIV mesh the receiver issues the CCL-to-output copy.
        read = exchange.work.hbm_write_bytes if scratch else exchange.work.hbm_read_bytes
        exchange = replace(exchange, work=replace(
            exchange.work, mte2_aiv_bytes=read, mte3_bytes=exchange.work.hbm_write_bytes,
        ))
    if not exchange.work.extended:
        return (exchange,)
    # The scratch protocols exchange an ACK and a data-ready notification.
    # Each consumes a hop on the critical path within the P18 startup budget.
    setup = max(link.hop, exchange.latency_ms - link.hop) if scratch else exchange.latency_ms
    if scratch and not aiv and link.blocked_startup:
        # Preserve the eager/blocked launch delta and substitute the mesh's
        # device control path for the blocked collective's control budget.
        mesh_control = _AICPU_MESH_CONTROL_TASKS * _AICPU_CONTROL_TASK_US / 1_000
        setup += max(0.0, mesh_control - link.blocked_startup)
    ready = LeafStageSpec(f"{name}_ready", latency_ms=setup)
    exchange = replace(exchange, latency_ms=0.0)
    if not scratch:
        return ready, exchange
    arrived = LeafStageSpec(f"{name}_data_signal", latency_ms=link.hop)
    if aiv:
        # Producer copies to its local CCL buffer before the remote consumer
        # can read that buffer into its output.
        packed = (sum(traffic.sent) + traffic.local) * row
        return ready, _aiv_stage(f"{name}_input_to_ccl", packed, packed), arrived, exchange
    # AICPU mesh write sends user input directly into peer CCL scratch.
    # Local rows copy directly inside the exchange and bypass the post-copy.
    received = sum(traffic.received) * row
    postcopy = LeafStageSpec(f"{name}_ccl_to_output", ResourceWorkTerms(
        hbm_read_bytes=received, hbm_write_bytes=received,
    ), latency_ms=received / (_AICPU_LOCAL_COPY_GBPS * 1e6), latency_from_first_service=True)
    return ready, exchange, arrived, postcopy


def _deep_queue(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, group: HcclCommGroup,
    traffic: _RankTraffic[int], row: int, link: _Link,
) -> NativePeerProtocolSpec:
    # URMA WQEs reserve four 64 B blocks and encode up to six 32 B data descriptors.
    # UBMEM peer copies bypass SQ/CQ submission.
    urma = group.transport == "URMA"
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
        max(1, len(submissions)), link.startup, spec.status_bytes,
        mode if mode is not None else spec.comm_quant_mode,
        spec.independent_buffers, Slot.of(UrmaQueueTrace(tuple(submissions), tuple(drains))),
        incoming_peer_ranks=tuple(peer for peer, count in zip(group.ranks, traffic.received, strict=True) if count),
    )


def _deep_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, group: HcclCommGroup | None,
    traffic: _RankTraffic[int], payload: int, scales: int, link: _Link, hw: ResolvedHardwareEnv,
) -> tuple[tuple[LeafStageSpec, ...], NativePeerProtocolSpec | None]:
    if not spec.routing.present:
        raise ValueError("ep_alltoall_requires_routing_realization")
    top_k = spec.routing.value.top_k
    cached = any(port.port_name == "cached_handle" for port in op.input_ports)
    if spec.stage == "combine":
        row = 2 * spec.hidden_size + align_up(4 * top_k, 32)
        if group and group.transport == "URMA":
            peer_batches = (len(group.ranks) - 1) * ceil(spec.tokens / _URMA_SQ_TOKENS_PER_BATCH)
            required_blocks = _URMA_SQ_BLOCKS_PER_PEER_BATCH * peer_batches + _URMA_SQ_RESERVED_BLOCKS
            if required_blocks > _URMA_SQ_CAPACITY_BLOCKS:
                raise ValueError("ep_alltoall_combine_sq_capacity_exceeded")
    else:
        metadata_bytes = (_ROUTE_ID_BYTES * top_k if cached
                          else align_up(8 * top_k, 32) + _ROUTE_ID_BYTES * top_k + _EXPERT_COUNT_BYTES)
        row = payload + align_up(scales, 32) + align_up(metadata_bytes, 32)
    exchange = traffic.exchange("peer_arrival", row, link, native=True)
    work = exchange.work
    native = _deep_queue(op, spec, group, traffic, row, link) if group and work.extended else None
    submissions = native.queue_trace.value.submissions if native and native.protocol_kind == "urma_peer" else ()
    sync = _EpSync.from_hardware(hw)
    prologue = sync.barrier_ms + sync.barrier_ms + (sync.peer_barrier_ms(link) if group else 0.0)
    # Dispatch runs the persistent routing VF. Combine loads its peer table
    # in a VF before issuing the metadata/WQE tasks.
    prologue += sync.simt_ms + sync.flag_ms
    ready = LeafStageSpec("peer_routes_ready", latency_ms=prologue, keep_empty=True)
    issue = LeafStageSpec("issue_done", ResourceWorkTerms(
        hbm_read_bytes=work.hbm_read_bytes, mte2_aiv_bytes=work.hbm_read_bytes,
        hbm_write_bytes=_URMA_WQEBB_BYTES * sum(entry.wqebb_count for entry in submissions),
    ))
    arrival = replace(exchange, work=ResourceWorkTerms(extended=work.extended))
    # The separate epilogues join the peer barrier after the incoming writes.
    # Dispatch sets kSyncAtStart, while combine starts at the store fence.
    finish = sync.flag_ms
    if op.abi_binding.implementation_id.startswith("EPBuffer."):
        finish += sync.aiv_issue_ms + sync.barrier_ms + (sync.peer_barrier_ms(link) if group else 0.0)
        if spec.stage == "dispatch":
            finish += sync.barrier_ms
        if submissions:
            finish += sync.barrier_ms
    drain = LeafStageSpec("drain_done", ResourceWorkTerms(hbm_read_bytes=64 * len(submissions)), latency_ms=finish)
    reductions: tuple[tuple[ComputePrecision, float], ...] = (("bf16", traffic.reductions * spec.hidden_size),) if traffic.reductions else ()
    consumer = LeafStageSpec("consumer_ready", ResourceWorkTerms(
        hbm_write_bytes=work.hbm_write_bytes, mte3_bytes=work.hbm_write_bytes, aiv_ops_by_dtype=reductions,
    ), keep_empty=True)
    return (ready, issue, arrival, drain, consumer), native


def _reduction_precision(dtype: str) -> ComputePrecision:
    dtype = {"bfloat16": "bf16", "float16": "fp16"}.get(dtype, dtype)
    match dtype:
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4" | "fp8_e4m3"
              | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1") as precision:
            return precision
    raise ValueError(f"moe_transport_reduction_dtype_unsupported:{dtype}")


def _stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> tuple[tuple[LeafStageSpec, ...], NativePeerProtocolSpec | None, _Link]:
    group = op.hccl_group.value if op.hccl_group.present else None
    routing = spec.routing.value if spec.routing.present else None
    peers = len(group.ranks) if group else routing.ep_world_size if routing else 1
    rank = group.ranks.index(op.occurrence_key[2]) if group else 0
    if routing and peers != routing.ep_world_size:
        raise ValueError("moe_transport_ep_group_mismatch")
    if routing and (spec.is_draft_model or routing.is_draft_layer) and routing.routing_policy == "source_force_eplb":
        raise ValueError("moe_transport_draft_force_eplb_realization")
    deep = spec.variant in _EP_TRANSPORT_VARIANTS
    link = _link(hw, group, op.occurrence_key[2], deep, eager=op.capture_mode == "eager")
    combining = spec.stage == "combine"
    dtype = spec.combine_dtype if combining else spec.dispatch_dtype
    payload, scales = _payload_row(spec, dtype, routing.local_input_tokens if routing else spec.tokens)
    if combining:
        scales = scales if dtype in _MX4 | _MX8 else 0
    if deep and peers == 1 and routing:
        return _local_ep_stages(op, spec, routing, hw, payload, scales), None, link
    if spec.variant in {"moe_allgather_dispatch", "moe_reducescatter_combine"}:
        rows = tuple(0 if index == rank else spec.tokens for index in range(peers))
        gather_traffic = _RankTraffic(rows, rows, spec.tokens)
        nreduce = sum(rows) * spec.hidden_size if combining else 0
        precision = _reduction_precision(dtype) if nreduce else "bf16"
        reductions = ((precision, nreduce),) if nreduce else ()
        stage = gather_traffic.exchange(spec.variant, payload + scales, link, reductions=reductions)
        # AllGather reads its local shard once. ReduceScatter reads the full input
        # and writes only its local reduced shard.
        local_bytes = spec.tokens * (payload + scales)
        stage = replace(stage, work=replace(stage.work,
            hbm_read_bytes=stage.work.hbm_read_bytes if combining else local_bytes,
            hbm_write_bytes=local_bytes if combining else stage.work.hbm_write_bytes,
        ))
        return (stage,), None, link

    traffic = _routed_traffic(spec, rank, peers)
    if deep:
        stages, native = _deep_stages(op, spec, group, traffic, payload, scales, link, hw)
        return stages, native, link
    abi = op.abi_binding
    # A leaf-only binding names the primary HCCL call. The framework
    # dispatch expansion also owns its separate histogram/scale calls.
    leaf_only = abi.aclnn_symbol == abi.implementation_id
    mode = abi.hccl_expansion_mode.value if abi.hccl_expansion_mode.present else None
    if leaf_only and mode is None:
        mode = "AI_CPU"
    staged_mesh = bool(group and group.transport == "HCCS" and group.link_semantics == "per_pair"
                       and op.capture_mode == "eager")
    if spec.variant == "moe_alltoallv" and not combining and routing and peers > 1:
        values = (_hccl_payload(traffic, "values_alltoallv", payload, link, mode, staged_mesh=staged_mesh)
                  if mode else (traffic.exchange("values_alltoallv", payload, link),))
        if leaf_only:
            return values, None, link
        counts = tuple(int(peer != rank) for peer in range(peers))
        hist = _RankTraffic(counts, counts, 1).exchange("expert_counts_allgather", _EXPERT_COUNT_BYTES * routing.num_physical_experts, link)
        # AllGather reads the local count vector once even though all EP peers receive it.
        hist = replace(hist, work=replace(hist.work, hbm_read_bytes=_EXPERT_COUNT_BYTES * routing.num_physical_experts))
        scale_stage = (traffic.exchange("scales_alltoallv", scales, link),) if scales else ()
        return (hist, *scale_stage, *values), None, link
    if mode:
        return _hccl_payload(traffic, spec.stage, payload + scales, link, mode, staged_mesh=staged_mesh), None, link
    return (traffic.exchange(spec.stage, payload + scales, link),), None, link


class MoeTransportLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        if op.spec.kind != "moe_dispatch":
            raise ValueError("moe_transport_requires_dispatch_spec")
        spec = op.spec
        impl = abi.implementation_id
        if spec.variant in _EP_TRANSPORT_VARIANTS and op.family == "moe_transport":
            matches = _EP_EXCHANGE_STAGES.get(impl) == spec.stage
        else:
            collectives = _COLLECTIVES if op.family == "collectives" else _TRANSPORT_COLLECTIVES
            matches = collectives.get(impl) == spec.variant and spec.stage in {"dispatch", "combine"}
        if not matches:
            raise ValueError(f"moe_transport_unsupported_binding:{impl}:{spec.variant}:{spec.stage}")
        stages, native, link = _stages(op, spec, hw)
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages))
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype),
            mte2_aiv_bytes=sum(stage.work.mte2_aiv_bytes for stage in stages),
            mte3_bytes=sum(stage.work.mte3_bytes for stage in stages),
            hbm_read_bytes=sum(stage.work.hbm_read_bytes for stage in stages),
            hbm_write_bytes=sum(stage.work.hbm_write_bytes for stage in stages),
            hccl_bytes=sum(max((term.amount for term in stage.work.extended), default=0) for stage in stages),
            extended=tuple(term for stage in stages for term in stage.work.extended),
        )
        arch = hw.microarch.value if hw.microarch.present else None
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        read, write = work.hbm_read_bytes / (read_rate * 1000), work.hbm_write_bytes / (write_rate * 1000)
        hbm = max(read + alpha * write, write + alpha * read)
        vector = work.vector_time_us(dict(hw.vector_peaks_tflops))
        wire = work.hccl_bytes / (link.peak * 1000) if work.hccl_bytes else 0.0
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
        ))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "HCCL" if work.hccl_bytes else "AIV", capture,
            TheoreticalLowerBound(vector, hbm, wire, l_star_us=max(vector, hbm, wire)),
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
