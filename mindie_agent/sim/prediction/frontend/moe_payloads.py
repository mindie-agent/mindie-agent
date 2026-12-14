# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical expert payload and scale exchange operators."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.ir import op_enums, op_execution_contracts, op_extended_contracts
from mindie_agent.sim.ir.bindings import (
    CommunicatorId,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or, node_primary_dtype
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.tensors import TensorLayout

from .expert_overlap import (
    declare_received_value_logical,
    received_value_contract_logical,
    split_ep_alltoall_dispatch_overlap_logical,
)
from .expert_parallelism import (
    _matrix_traffic,
    scale_exchange_stages_logical,
)
from .moe_transport_config import ceil_rows, scale_tensor_geometry

if TYPE_CHECKING:
    from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.model_types import LayerPlan

    from .expert_overlap import _ReceivedValueContract
    from .expert_parallelism import _ExchangeOptions

    _ExchangeFields = Iterable[tuple[str, JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int]]]

_UPSTREAM_SOURCE_REV = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef("vllm-ascend", _UPSTREAM_SOURCE_REV, "vllm_ascend/ops/fused_moe/token_dispatcher.py",
              "6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb"),
    SourceRef("vllm-ascend", _UPSTREAM_SOURCE_REV, "vllm_ascend/ops/fused_moe/moe_comm_method.py",
              "b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39"),
)
_INDEX_BYTES = int(dtype_bytes("int32"))


class _PayloadTransport(Protocol):
    @property
    def kind(self) -> str: ...
    @property
    def payload_dtype(self) -> str: ...
    @property
    def scale_dtype(self) -> str: ...
    @property
    def dispatch_dtype(self) -> str: ...
    @property
    def scale_group(self) -> int: ...
    @property
    def scale_pack(self) -> int: ...
    @property
    def eplb_peak_to_avg(self) -> float: ...
    @property
    def quantized(self) -> bool: ...
    @property
    def inline_scales(self) -> bool: ...
    @property
    def mxfp8(self) -> bool: ...
    @property
    def payload_bytes(self) -> float: ...
    @property
    def return_bytes(self) -> float: ...
    def scale_bytes(self, width: int, /) -> float: ...
    def row_bytes(self, width: int, /) -> float: ...


class _SourceTraffic(Protocol):
    @property
    def basis(self) -> str: ...
    def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]: ...
    def to_dict(self) -> Mapping[str, str | int | tuple[int, ...] | Mapping[str, str | tuple[int, ...]]]: ...


_OpExec = op_execution_contracts.OpExecutionContract
_OpMoe = op_execution_contracts.OpMoeContract
_OpTokenWork = op_execution_contracts.OpTokenWorkContract
_OperandExec = op_extended_contracts.OperandExecutionDeclaration


def _ssa_role(mode: str) -> LogicalRole:
    match mode:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return mode
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{mode}")


def _resolve_receive_rows(
    quantized: LogicalOpNode | None, routing: tuple[tuple[tuple[int, ...], ...], int, str] | None,
    fallback_send_rows: float, receive_rows: int | None = None,
) -> int:
    """Resolve destination rank received rows (including diagonal local rows)."""
    if receive_rows is not None:
        return max(0, int(receive_rows))
    if routing is not None:
        cells, rank, _basis = routing
        return sum(int(cells[src][rank]) for src in range(len(cells)))
    if quantized is not None and quantized.execution.moe.routing_realization.present:
        return quantized.execution.moe.routing_realization.value.local_received_tokens
    return ceil_rows(fallback_send_rows)


def _peer_payload(
    cells: Sequence[Sequence[int]], row_bytes: float,
) -> tuple[tuple[tuple[float, ...], ...], float]:
    """Directed bytes for one representative source and its group mean."""
    size = len(cells)
    matrix = tuple(
        tuple(0.0 if source == destination else float(row_bytes) * cells[source][destination] for destination in range(size))
        for source in range(size)
    )
    total = math.fsum(value for row in matrix for value in row)
    return matrix, total / size


def _routing_peer_counts(node: LogicalOpNode) -> tuple[tuple[tuple[int, ...], ...], int, str] | None:
    moe = node.execution.moe
    basis = moe.peer_basis.text_or(moe.routing_basis.text_or(""))
    if moe.peer_counts.present and moe.peer_counts.value:
        return moe.peer_counts.value, moe.peer_rank.value_or(0), basis
    if moe.routing_realization.present and moe.routing_realization.value.ordered_routes:
        realization = moe.routing_realization.value
        counts = [[0] * realization.ep_world_size for _ in range(realization.ep_world_size)]
        for route in realization.ordered_routes:
            counts[route.source_rank][route.destination_rank] += 1
        return tuple(tuple(row) for row in counts), moe.peer_rank.value_or(0), basis or "explicit_token_routing_integer"
    return None


def _peer_traffic(
    routing: tuple[tuple[tuple[int, ...], ...], int, str] | None, row_bytes: float,
) -> tuple[Slot[PeerTraffic], float | None]:
    if routing is None:
        return EMPTY_SLOT, None
    matrix, link_bytes = _peer_payload(routing[0], row_bytes)
    return Slot.of(_matrix_traffic(matrix)), link_bytes


def _dtype(value: str) -> Slot[DTypeCode]:
    if not value:
        return EMPTY_SLOT
    return Slot.of(DTypeCode(canonical_format(value)))


def _source_controls(deps: Iterable[str]) -> Slot[tuple[ControlEdgeRecord, ...]]:
    return Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in deps))


def _ep_sharding(
    op_id: str, ep: int, partitions: int, *, traffic: Slot[PeerTraffic] = EMPTY_SLOT,
    basis: str = "uniform_peer_payload", reverse: str = "",
) -> OpShardingContract:
    return OpShardingContract(
        group_axis=Slot.of(AxisName("ep")), comm_axis=Slot.of(AxisName("ep")),
        collective_id=Slot.of(CommunicatorId(op_id)), comm_group_size=Slot.of(ep),
        ep=Slot.of(ep), local_tp_degree=Slot.of(partitions), traffic_model=Slot.of(op_enums.parse_moe_routing_basis(basis)),
        peer_traffic=traffic, reverse_of_collective=Slot.of(CommunicatorId(reverse)) if reverse else EMPTY_SLOT,
    )


def _ep_execution(
    *, row_bytes: float, source_rows: float, width: int, kind: str, effect: str,
    payload_kind: str, eplb: float = 1.0, routing: Slot[RoutingRealizationContract] = EMPTY_SLOT,
    peer_rank: int = 0, basis: str = "", experts: int | None = None,
    mask: Slot[NodeId] = EMPTY_SLOT, ffn_role: Slot[op_enums.FfnRole] = EMPTY_SLOT,
) -> op_execution_contracts.OpExecutionContract:
    return _OpExec(
        memory=op_execution_contracts.OpMemoryContract(row_bytes=Slot.of(row_bytes), payload_kind=Slot.of(op_enums.parse_cache_payload_kind(payload_kind))),
        moe=_OpMoe(
            moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(kind)), eplb_peak_to_avg=Slot.of(eplb), routing_realization=routing,
            peer_rank=Slot.of(peer_rank), routing_basis=Slot.of(op_enums.parse_moe_routing_basis(basis)) if basis else EMPTY_SLOT,
            mc2_active_mask_producer=mask, num_experts=Slot.of(experts) if experts is not None else EMPTY_SLOT, ffn_role=ffn_role,
        ),
        token_work=_OpTokenWork(source_rows=Slot.of(source_rows), row_elements=Slot.of(width)),
        fusion=op_execution_contracts.OpFusionContract(semantic_effects=(effect,)),
        transport=Slot.of(op_extended_contracts.TransportExecutionDeclaration(peer_volume_basis=Slot.of("group_mean"))),
    )


def _exchange_text(value: JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int] | None, default: str = "") -> str:
    return value if isinstance(value, str) else default


class _PeerRouteId(str):
    """Payload id carrying the compact route ledger to its inverse operator."""

    cells: tuple[tuple[int, ...], ...] | None
    rank: int
    basis: str
    routing: Slot[RoutingRealizationContract]
    dispatch_op_id: str
    reorder_op_id: str | None
    recv_rows: int

    def __new__(
        cls, op_id: str, cells: tuple[tuple[int, ...], ...] | None, rank: int, basis: str, *,
        routing: Slot[RoutingRealizationContract], dispatch_op_id: str, reorder_op_id: str | None, recv_rows: int,
    ) -> _PeerRouteId:
        value = super().__new__(cls, op_id)
        value.cells, value.rank, value.basis, value.routing = cells, rank, basis, routing
        value.dispatch_op_id, value.reorder_op_id, value.recv_rows = dispatch_op_id or op_id, reorder_op_id, recv_rows
        return value


def _peer_route(payload_id: str | None) -> _PeerRouteId | None:
    return payload_id if isinstance(payload_id, _PeerRouteId) else None


def _build_comm_node(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    mode: str, shape: tuple[int, ...], dtype: str, ep: int, ports: OpPortContract,
    sharding: OpShardingContract, quant: OpQuantContract, execution: op_execution_contracts.OpExecutionContract,
) -> LogicalOpNode:
    dt = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    src = builder.input("x", shape, dt, producer=NodeId(deps[0]) if deps else None)
    builder.collective(src, kind="alltoall", axis="ep", group_size=max(1, int(ep)), dim=0, name=op_id)
    (raw,) = builder.emit_logical_nodes()
    return replace(raw, data_deps=deps, ports=ports, sharding=sharding, quant=quant, execution=execution)


def _build_routing_node(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    mode: str, shape: tuple[int, ...], dtype: str, family: str, ports: OpPortContract,
    quant: OpQuantContract, sharding: OpShardingContract, execution: op_execution_contracts.OpExecutionContract,
    extra_outputs: tuple[TensorSpec, ...] = (),
) -> LogicalOpNode:
    dt = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    src = builder.input("x", shape, dt, producer=NodeId(deps[0]) if deps else None)
    builder.native_vector(
        ((PortName("x"), src),), family=OpFamilyId(family), output_dtype=Slot.of(dt),
        output_layout=Slot.of(TensorLayout.contiguous(shape)), name=op_id,
    )
    (raw,) = builder.emit_logical_nodes()
    in_fmt = quant.input_format if quant.input_format.present else Slot.of(op_enums.parse_numeric_format(dtype))
    out_fmt = quant.output_format if quant.output_format.present else Slot.of(op_enums.parse_numeric_format(dtype))
    exec_full = replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))))
    return replace(
        raw, data_deps=deps, logical_outputs=(*raw.logical_outputs, *extra_outputs),
        ports=ports, quant=replace(quant, input_format=in_fmt, output_format=out_fmt),
        sharding=sharding, execution=exec_full,
    )


def receive_reorder_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: Iterable[str],
    payload_id: str, width: int, recv_rows: int, local_experts: int, payload_dtype: str,
    payload_row_bytes: float, mode: str, scale_id: str | None = None,
    scale_dtype: str = "", scale_dimensions: tuple[int, ...] = (),
    scale_bytes_total: float = 0.0, scale_group: int = 0,
) -> LogicalOpNode:
    """Post-dispatch local-expert reorder SSA node retaining inverse map (and scales)."""
    unique_deps = tuple(dict.fromkeys(deps, False))
    reorder_scale_bytes = float(scale_bytes_total) if scale_id is not None else 0.0
    reorder_index_bytes = recv_rows * _INDEX_BYTES
    quant = OpQuantContract(payload_dtype=_dtype(payload_dtype))
    if scale_id is not None:
        quant = replace(
            quant, activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype)),
            activation_scale_shape=Slot.of(scale_dimensions),
            activation_scale_bytes=Slot.of(reorder_scale_bytes), activation_group_size=Slot.of(scale_group or width),
        )
    bindings = [PortBindingRecord(NodeId(payload_id), PortName("output"))]
    row_index_shape = Slot.of((recv_rows,))
    outputs: tuple[TensorGeometry, ...] = (
        TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode(payload_dtype)), shape=Slot.of((recv_rows, width))),
        TensorGeometry(PortName("inverse_reorder_map"), dtype=Slot.of(DTypeCode.INT32), shape=row_index_shape),
    )
    extra_specs: list[TensorSpec] = [TensorSpec("inverse_reorder_map", (recv_rows,), DTypeCode.INT32, reorder_index_bytes)]
    if scale_id is not None:
        bindings.append(PortBindingRecord(NodeId(scale_id), PortName("activation_scales")))
        outputs += (TensorGeometry(PortName("activation_scales"), dtype=Slot.of(DTypeCode(scale_dtype)), shape=Slot.of(scale_dimensions)),)
        extra_specs.append(TensorSpec("activation_scales", scale_dimensions, DTypeCode(scale_dtype), round(reorder_scale_bytes)))
    node = _build_routing_node(
        op_id=prefix + ".moe_receive_reorder", deps=unique_deps, stage=stage, layer=plan.index,
        requests=requests, mode=mode, shape=(recv_rows, width), dtype=payload_dtype, family="routing",
        ports=OpPortContract(
            payload_producer=Slot.of(NodeId(payload_id)), input_bindings=Slot.of(tuple(bindings)),
            control_edges=_source_controls(tuple(dep for dep in unique_deps if dep not in {payload_id, scale_id})),
            tensor_inputs=(TensorGeometry(PortName("expert_ids"), dtype=Slot.of(DTypeCode.INT32), shape=row_index_shape),),
            tensor_outputs=outputs,
        ),
        quant=quant, sharding=OpShardingContract(local_experts=Slot.of(local_experts)),
        execution=_OpExec(
            moe=_OpMoe(ffn_role=Slot.of("receive_reorder")),
            operands=Slot.of(_OperandExec(
                inverse_index_dtype=Slot.of(DTypeCode.INT32), inverse_index_bytes=Slot.of(reorder_index_bytes),
                activation_scale_producer=Slot.of(NodeId(scale_id)) if scale_id is not None else EMPTY_SLOT,
            )),
            token_work=_OpTokenWork(payload_rows=Slot.of(recv_rows), row_elements=Slot.of(width)),
        ),
        extra_outputs=tuple(extra_specs),
    )
    return declare_received_value_logical(
        node, dtype=payload_dtype, shape=(recv_rows, width), row_bytes=payload_row_bytes,
        storage=f"moe.reorder:{prefix}.moe_receive_reorder",
    )


def _masked_collective_logical(
    node: LogicalOpNode, source_traffic: _SourceTraffic | None, row_bytes: float, *, reverse: bool = False,
) -> LogicalOpNode:
    if source_traffic is None:
        return node
    matrix, basis = source_traffic.payload_matrix(row_bytes, reverse=reverse), source_traffic.basis
    basis_slot = Slot.of(op_enums.parse_moe_routing_basis(basis))
    sharding = replace(
        node.sharding, reverse_of_collective=EMPTY_SLOT, peer_traffic=Slot.of(_matrix_traffic(matrix)),
        traffic_model=basis_slot, collective=Slot.of("alltoallv"), transpose_of_source_assignments=Slot.of(reverse),
    )
    execution = replace(
        node.execution, memory=replace(node.execution.memory, row_bytes=Slot.of(row_bytes)),
        moe=replace(node.execution.moe, moe_transport_kind=EMPTY_SLOT, routing_basis=basis_slot),
    )
    source_rows = source_traffic.to_dict().get("valid_tokens_per_rank")
    if isinstance(source_rows, tuple):
        transport = execution.transport.value_or(op_extended_contracts.TransportExecutionDeclaration())
        execution = replace(execution, transport=Slot.of(replace(
            transport, mc2_phase=Slot.of(op_extended_contracts.Mc2RoutingDeclaration(source_token_mask=Slot.of(source_rows))),
        )))
    quant = node.quant
    if canonical_format(node_primary_dtype(node).value) in {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn", "fp8_e5m2"}:
        quant = replace(quant, comm_dtype=Slot.of(DTypeCode.INT8))
    return replace(node, semantic_kind="alltoallv", sharding=sharding, execution=execution, quant=quant)


def plain_dispatch_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: tuple[str, ...], mode: str,
    tokens: int, latent: int, ep: int, collective_meta: _ExchangeFields, dispatch_row_bytes: float,
    dispatch_exchange_bytes: float, dispatch_quant_meta: _ExchangeFields, mask_meta: _ExchangeFields,
    source_traffic: _SourceTraffic | None, exchange_options: _ExchangeOptions, exchange_factor: float,
    receive_rows: int, gate_row_cut: tuple[int, int] | None, received_dtype: str, received_row_bytes: float,
    needs_reorder: bool, phys_local_experts: int,
) -> tuple[tuple[LogicalOpNode, ...], str, str | None, _ReceivedValueContract, str | None]:
    """Canonical default MoE EP dispatch exchange in pure SSA ``LogicalOpNode`` form."""
    dispatch_id, dispatch_shape = prefix + ".dispatch", (int(tokens) * int(plan.top_k), latent)
    dispatch_link = 0.0 if int(ep) <= 1 else max(0.0, float(dispatch_exchange_bytes))
    collective, quant = dict(collective_meta), dict(dispatch_quant_meta)
    pv = lookup_or(collective, "source_assignment_partitions", ep)
    partitions = pv if isinstance(pv, int) else ep
    scale_dtype = _exchange_text(quant.get("scale_dtype"))
    scale_group = gv if isinstance((gv := quant.get("scale_group")), int) else latent
    scale_pack = kv if isinstance((kv := quant.get("scale_pack")), int) else 1
    mask_id = next((_exchange_text(v) for k, v in mask_meta if k == "mc2_active_mask_producer"), "")
    node = _masked_collective_logical(_build_comm_node(
        op_id=dispatch_id, deps=deps, stage=stage, layer=plan.index, requests=requests, mode=mode,
        shape=dispatch_shape, dtype=received_dtype, ep=ep,
        ports=OpPortContract(control_edges=_source_controls(deps[1:]), source_output=Slot.of(PortName("payload"))),
        sharding=_ep_sharding(dispatch_id, ep, partitions, basis=_exchange_text(collective.get("traffic_model"), "uniform_peer_payload")),
        quant=OpQuantContract(
            dispatch_dtype=_dtype(_exchange_text(quant.get("dispatch_dtype"))), payload_dtype=_dtype(received_dtype),
            scale_dtype=_dtype(scale_dtype), scale_group=Slot.of(scale_group) if scale_dtype else EMPTY_SLOT,
            dispatch_quant_mode=Slot.of(op_enums.parse_comm_quant_mode(_exchange_text(collective.get("moe_dispatch_quantization")))),
        ),
        execution=_ep_execution(
            row_bytes=dispatch_row_bytes, source_rows=float(dispatch_shape[0]), width=latent, kind="alltoall",
            effect="moe_dispatch", payload_kind="payload_rows", experts=int(plan.num_experts),
            basis=_exchange_text(collective.get("routing_basis")), mask=Slot.of(NodeId(mask_id)) if mask_id else EMPTY_SLOT,
            ffn_role=Slot.of("expert_dispatch"),
        ),
    ), source_traffic, dispatch_row_bytes)
    stages = scale_exchange_stages_logical(
        node, exchange_factor * exchange_options["eplb"], exchange_options, ep=ep, top_k=plan.top_k,
        num_experts=plan.num_experts, uniform_exchange_bytes=dispatch_link,
    )
    nodes: list[LogicalOpNode] = list(stages[:-1])
    rx = declare_received_value_logical(
        stages[-1], dtype=str(received_dtype), shape=(receive_rows, latent),
        row_bytes=received_row_bytes, storage=f"moe.rx:{prefix}.dispatch",
    )
    scale_bytes = 0.0
    if scale_dtype:
        scale_shape, scales_per_row = scale_tensor_geometry(receive_rows, latent, group=scale_group, pack=scale_pack)
        scale_bytes = receive_rows * scales_per_row * dtype_bytes(scale_dtype)
        rx = replace(
            rx, logical_outputs=(*rx.logical_outputs, TensorSpec("activation_scales", scale_shape, parse_dtype_code(scale_dtype), round(scale_bytes))),
            quant=replace(rx.quant, activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype)), activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes)),
        )
    dispatch_source = received_value_contract_logical(rx)
    ov_opts: dict[str, float | str] = {"overlap": exchange_options["overlap"], "ep_alltoall": exchange_options["ep_alltoall"]}
    if "ep" in exchange_options:
        ov_opts["ep"] = exchange_options["ep"]
    split_nodes, dispatch_overlap_id = split_ep_alltoall_dispatch_overlap_logical(rx, ov_opts, rows=receive_rows, row_bytes=received_row_bytes, row_cut=gate_row_cut)
    nodes.extend(split_nodes)
    last, default_reorder_id = split_nodes[0].op_id, None
    if needs_reorder:
        reorder = receive_reorder_logical(
            prefix=prefix, plan=plan, stage=stage, requests=requests, deps=(last, dispatch_overlap_id) if dispatch_overlap_id is not None else (last,),
            payload_id=last, width=latent, recv_rows=receive_rows, local_experts=phys_local_experts, payload_dtype=received_dtype,
            payload_row_bytes=received_row_bytes, mode=mode, scale_id=last if scale_dtype else None, scale_dtype=scale_dtype,
            scale_dimensions=rx.quant.activation_scale_shape.value_or(()), scale_bytes_total=scale_bytes, scale_group=scale_group,
        )
        nodes.append(reorder)
        last, default_reorder_id, dispatch_source = reorder.op_id, reorder.op_id, received_value_contract_logical(reorder)
    return tuple(nodes), last, dispatch_overlap_id, dispatch_source, default_reorder_id


def plain_combine_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str, mode: str,
    tokens: int, latent: int, ep: int, collective_meta: _ExchangeFields, combine_row_bytes: float,
    combine_quant_meta: _ExchangeFields, source_traffic: _SourceTraffic | None, activation_dtype: str,
) -> LogicalOpNode:
    """Canonical default MoE EP combine exchange in pure SSA ``LogicalOpNode`` form."""
    combine_id, combine_shape = prefix + ".combine", (tokens * plan.top_k, latent)
    collective, quant = dict(collective_meta), dict(combine_quant_meta)
    partition_value = lookup_or(collective, "source_assignment_partitions", ep)
    partitions = partition_value if isinstance(partition_value, int) else ep
    node = _build_comm_node(
        op_id=combine_id, deps=(deps,), stage=stage, layer=plan.index, requests=requests, mode=mode,
        shape=combine_shape, dtype=activation_dtype, ep=ep, ports=OpPortContract(),
        sharding=_ep_sharding(combine_id, ep, partitions, reverse=prefix + ".dispatch", basis=_exchange_text(collective.get("traffic_model"), "uniform_peer_payload")),
        quant=OpQuantContract(dispatch_dtype=_dtype(_exchange_text(quant.get("dispatch_dtype"))), combine_dtype=_dtype(_exchange_text(quant.get("combine_dtype"), activation_dtype)), payload_dtype=_dtype(_exchange_text(quant.get("payload_dtype"), activation_dtype))),
        execution=_ep_execution(row_bytes=combine_row_bytes, source_rows=float(combine_shape[0]), width=latent, kind="alltoall", effect="moe_reverse_transport", payload_kind="return_rows", basis=_exchange_text(collective.get("routing_basis")), ffn_role=Slot.of("expert_combine")),
    )
    return _masked_collective_logical(node, source_traffic, combine_row_bytes, reverse=True)


def _scale_view_logical(
    source: LogicalOpNode, *, op_id: str, source_output: str, dtype: str, shape: tuple[int, ...] | None,
) -> LogicalOpNode:
    """Reinterpret an E8M0 scale buffer as HCCL-supported signed bytes or back in pure SSA."""
    resolved_shape = shape if shape is not None else (0,)
    return _build_routing_node(
        op_id=op_id, deps=(source.op_id,), stage=source.stage, layer=source.layer_idx,
        requests=source.requests, mode=source.role, shape=resolved_shape, dtype=dtype, family="tensor_view",
        ports=OpPortContract(
            source_output=Slot.of(PortName(source_output)), materialized=Slot.of(False),
            alias_of=Slot.of(NodeId(source.op_id)),
        ),
        quant=OpQuantContract(), sharding=OpShardingContract(), execution=_OpExec(),
    )


def _dispatch_comm_node(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...], mode: str,
    send_shape: tuple[int, ...], recv_shape: tuple[int, ...], wire_dtype: str, ep: int, partitions: int,
    source_output: str, control_deps: Iterable[str], common_quant: OpQuantContract, peer: Slot[PeerTraffic],
    basis: str, row_bytes: float, source_rows: float, width: int, transport: _PayloadTransport, payload_kind: str,
    realization: Slot[RoutingRealizationContract], rank: int, ffn_role: op_enums.FfnRole,
) -> LogicalOpNode:
    node = _build_comm_node(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, mode=mode,
        shape=send_shape, dtype=wire_dtype, ep=ep,
        ports=OpPortContract(control_edges=_source_controls(control_deps), source_output=Slot.of(PortName(source_output))),
        quant=replace(common_quant, payload_dtype=_dtype(wire_dtype)),
        sharding=_ep_sharding(op_id, ep, partitions, traffic=peer, basis=basis),
        execution=_ep_execution(
            row_bytes=row_bytes, source_rows=source_rows, width=width, kind=transport.kind, effect="moe_dispatch",
            payload_kind=payload_kind, eplb=transport.eplb_peak_to_avg, routing=realization, peer_rank=rank,
            basis=basis, ffn_role=Slot.of(ffn_role),
        ),
    )
    return declare_received_value_logical(node, dtype=wire_dtype, shape=recv_shape, row_bytes=row_bytes, storage=f"moe.rx:{op_id}")


def dispatch_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], quantized: LogicalOpNode,
    transport: _PayloadTransport, rows: float, width: int, ep: int, partitions: int, mode: str,
    hist_gather: str | None = None, receive_rows: int | None = None, local_experts: int | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str | None, str | None]:
    """Block/row payload exchange in pure SSA, with scale exchange and multi-expert reorder."""
    if ep <= 1:
        return (), None, None
    nodes: list[LogicalOpNode] = []
    routing = _routing_peer_counts(quantized)
    realization = quantized.execution.moe.routing_realization
    recv_rows = _resolve_receive_rows(quantized, routing, rows, receive_rows=receive_rows)
    _, rank, basis = routing if routing is not None else (None, 0, "uniform_peer_payload")
    common_quant = OpQuantContract(
        dispatch_dtype=_dtype(transport.dispatch_dtype), scale_dtype=_dtype(transport.scale_dtype),
        scale_group=Slot.of(transport.scale_group),
    )
    scale: LogicalOpNode | None = None
    scale_receive: LogicalOpNode | None = None
    recv_scale_dimensions: tuple[int, ...] = ()
    scale_row_bytes = 0.0
    if transport.quantized and not transport.inline_scales:
        scale_row_bytes = transport.scale_bytes(width)
        scale_group = transport.scale_group or width
        send_scale_shape, _ = scale_tensor_geometry(ceil_rows(rows), width, group=scale_group, pack=transport.scale_pack)
        recv_scale_dimensions, _ = scale_tensor_geometry(recv_rows, width, group=scale_group, pack=transport.scale_pack)
        scale_source, scale_output, wire_dtype = quantized, "activation_scales", transport.scale_dtype
        if wire_dtype in {"e8m0", "fp8_e8m0"}:
            wire_dtype = "int8"
            scale_source = _scale_view_logical(quantized, op_id=prefix + ".moe_scale_bytes", source_output=scale_output, dtype=wire_dtype, shape=send_scale_shape)
            scale_output = "output"
            nodes.append(scale_source)
        scale_peer, _ = _peer_traffic(routing, scale_row_bytes)
        scale_id = prefix + ".moe_scale_dispatch"
        scale = _dispatch_comm_node(
            op_id=scale_id, deps=tuple({k: None for k in (scale_source.op_id,) + ((hist_gather,) if hist_gather else ())}),
            stage=stage, layer=plan.index, requests=requests, mode=mode, send_shape=send_scale_shape,
            recv_shape=recv_scale_dimensions, wire_dtype=wire_dtype, ep=ep, partitions=partitions,
            source_output=scale_output, control_deps=(hist_gather,) if hist_gather else (), common_quant=common_quant,
            peer=scale_peer, basis=basis, row_bytes=scale_row_bytes, source_rows=rows, width=width, transport=transport,
            payload_kind="block_scale" if transport.mxfp8 else "row_scale", realization=realization, rank=rank,
            ffn_role="expert_scale_dispatch",
        )
        nodes.append(scale)
        if wire_dtype != transport.scale_dtype:
            scale_receive = _scale_view_logical(scale, op_id=scale_id + ".decode_bytes", source_output="output", dtype=transport.scale_dtype, shape=recv_scale_dimensions)
            nodes.append(scale_receive)
    payload_row_bytes = transport.row_bytes(width)
    payload_peer, _ = _peer_traffic(routing, payload_row_bytes)
    payload = _dispatch_comm_node(
        op_id=prefix + ".moe_payload_dispatch",
        deps=tuple({k: None for k in (quantized.op_id,) + ((scale.op_id,) if scale else ()) + ((hist_gather,) if hist_gather else ())}),
        stage=stage, layer=plan.index, requests=requests, mode=mode, send_shape=(ceil_rows(rows), width),
        recv_shape=(recv_rows, width), wire_dtype=transport.payload_dtype, ep=ep, partitions=partitions,
        source_output="payload", control_deps=(d for d in (scale.op_id if scale else None, hist_gather) if d),
        common_quant=common_quant, peer=payload_peer, basis=basis, row_bytes=payload_row_bytes, source_rows=rows,
        width=width, transport=transport, payload_kind="quantized_rows" if transport.quantized else "payload_rows",
        realization=realization, rank=rank, ffn_role="expert_quantized_dispatch",
    )
    nodes.append(payload)
    eff_local_experts = int(local_experts) if local_experts is not None else math.ceil(int(plan.num_experts) / ep)
    reorder_id, out_payload_id = None, payload.op_id
    out_scale_id = scale_receive.op_id if scale_receive is not None else (scale.op_id if scale is not None else None)
    if eff_local_experts > 1:
        reorder = receive_reorder_logical(
            prefix=prefix, plan=plan, stage=stage, requests=requests,
            deps=(payload.op_id,) + ((out_scale_id,) if out_scale_id else ()),
            payload_id=payload.op_id, width=width, recv_rows=recv_rows, local_experts=eff_local_experts,
            payload_dtype=transport.payload_dtype, payload_row_bytes=payload_row_bytes, mode=mode,
            scale_id=out_scale_id, scale_dtype=transport.scale_dtype, scale_dimensions=recv_scale_dimensions,
            scale_bytes_total=float(recv_rows) * scale_row_bytes, scale_group=transport.scale_group or width,
        )
        nodes.append(reorder)
        reorder_id = out_payload_id = reorder.op_id
        if scale is not None:
            out_scale_id = reorder.op_id
    cells, rank, basis = routing if routing is not None else (None, 0, "")
    payload_id = _PeerRouteId(
        out_payload_id, cells, rank, basis,
        routing=realization, dispatch_op_id=payload.op_id, reorder_op_id=reorder_id, recv_rows=recv_rows,
    )
    return tuple(nodes), out_scale_id, payload_id


def _transposed_peer_payload(cells: Sequence[Sequence[int]], row_bytes: float) -> tuple[tuple[tuple[float, ...], ...], float]:
    return _peer_payload(tuple(tuple(cells[s][d] for s in range(len(cells))) for d in range(len(cells))), row_bytes)


def combine_unorder_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str,
    transport: _PayloadTransport | None, rows: float, width: int, ep: int, mode: str,
    payload_dispatch: str | None, receive_rows: int | None = None, local_experts: int | None = None,
    reorder_op_id: str | None = None, return_dtype: str = "bf16",
) -> LogicalOpNode | None:
    """Inverse local-expert reorder SSA node before combine when ``num_local_experts > 1``."""
    del transport
    eff_local = int(local_experts) if local_experts is not None else math.ceil(int(plan.num_experts) / ep)
    if ep <= 1 or eff_local <= 1:
        return None
    route = _peer_route(payload_dispatch)
    recv_rows = int(receive_rows) if receive_rows is not None else (int(route.recv_rows) if route is not None else ceil_rows(rows))
    reorder_id = reorder_op_id if reorder_op_id is not None else (route.reorder_op_id if route is not None else None)
    unorder_deps = tuple({key: None for key in (deps,) + ((reorder_id,) if reorder_id else ())})
    return _build_routing_node(
        op_id=prefix + ".moe_combine_unorder", deps=unorder_deps, stage=stage, layer=plan.index,
        requests=requests, mode=mode, shape=(recv_rows, width), dtype=return_dtype, family="routing",
        ports=OpPortContract(
            payload_producer=Slot.of(NodeId(deps)),
            input_bindings=Slot.of((PortBindingRecord(NodeId(reorder_id), PortName("inverse_reorder_map")),)) if reorder_id else EMPTY_SLOT,
        ),
        quant=OpQuantContract(payload_dtype=_dtype(return_dtype)),
        sharding=OpShardingContract(local_experts=Slot.of(eff_local)),
        execution=_OpExec(
            moe=_OpMoe(ffn_role=Slot.of("combine_unorder")),
            token_work=_OpTokenWork(payload_rows=Slot.of(recv_rows), row_elements=Slot.of(width)),
            operands=Slot.of(_OperandExec(
                inverse_index_producer=Slot.of(NodeId(reorder_id)) if reorder_id else EMPTY_SLOT,
                inverse_index_dtype=Slot.of(DTypeCode.INT32), inverse_index_bytes=Slot.of(recv_rows * _INDEX_BYTES),
            )),
        ),
    )


def combine_logical(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str,
    transport: _PayloadTransport, rows: float, width: int, ep: int, partitions: int, mode: str,
    payload_dispatch: str,
) -> LogicalOpNode | None:
    """BF16 return SSA node with dispatch source rows transposed before dtype conversion."""
    if ep <= 1:
        return None
    return_bytes, route = width * transport.return_bytes, _peer_route(payload_dispatch)
    reverse = route.dispatch_op_id if route is not None else payload_dispatch
    traffic: Slot[PeerTraffic] = EMPTY_SLOT
    basis = "transpose_dispatch_peer_rows"
    if route is not None and route.cells is not None:
        matrix, _ = _transposed_peer_payload(route.cells, return_bytes)
        basis, reverse, traffic = route.basis, "", Slot.of(replace(_matrix_traffic(matrix), direction="transpose"))
    combine_id = prefix + ".expert_combine"
    return _build_comm_node(
        op_id=combine_id, deps=(deps,), stage=stage, layer=plan.index, requests=requests, mode=mode,
        shape=(ceil_rows(rows), width), dtype="bf16", ep=ep, ports=OpPortContract(),
        sharding=_ep_sharding(combine_id, ep, partitions, traffic=traffic, basis=basis, reverse=reverse),
        quant=OpQuantContract(dispatch_dtype=_dtype(transport.dispatch_dtype), payload_dtype=Slot.of(DTypeCode.BF16), combine_dtype=Slot.of(DTypeCode.BF16)),
        execution=_ep_execution(
            row_bytes=return_bytes, source_rows=rows, width=width, kind=transport.kind,
            effect="moe_reverse_transport", payload_kind="bf16_return_rows", eplb=transport.eplb_peak_to_avg,
            routing=route.routing if route is not None else EMPTY_SLOT, peer_rank=route.rank if route is not None else 0,
            basis=basis, ffn_role=Slot.of("expert_combine"),
        ),
    )
