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

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CommunicatorId, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpMemoryContract,
    OpMoeContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef

from .expert_overlap import (
    declare_received_value as _declare_received_value,
)
from .expert_overlap import (
    received_value_contract as received_value_contract,
)
from .expert_overlap import (
    split_ep_alltoall_dispatch_overlap as split_ep_alltoall_dispatch_overlap,
)
from .expert_parallelism import _matrix_traffic
from .expert_parallelism import scale_exchange_stages as scale_exchange_stages
from .moe_transport_config import ceil_rows, scale_tensor_geometry

if TYPE_CHECKING:
    from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec

    from .expert_overlap import _ReceivedValueContract
    from .expert_parallelism import _ExchangeOptions

    # These records are supplied by the feedforward configuration boundary.
    _ExchangeFields = Iterable[tuple[str, JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int]]]

_UPSTREAM_SOURCE_REV = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/token_dispatcher.py",
        source_sha256="6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/moe_comm_method.py",
        source_sha256="b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
    ),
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


class _DeclareReceivedValue(Protocol):
    def __call__(
        self, op: OpSpec, *, dtype: str, shape: tuple[int, ...], row_bytes: float,
        storage: str, binding: str, binding_name: str,
    ) -> OpSpec: ...


declare_received_value: _DeclareReceivedValue = _declare_received_value


def _resolve_receive_rows(
    quantized: OpSpec | None, routing: tuple[tuple[tuple[int, ...], ...], int, str] | None,
    fallback_send_rows: float,
                          receive_rows: int | None = None) -> int:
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
    matrix = tuple(tuple(0 if source == destination else
                         float(row_bytes) * cells[source][destination]
                         for destination in range(size))
                   for source in range(size))
    total = math.fsum(value for row in matrix for value in row)
    return matrix, total / size


def _routing_peer_counts(op: OpSpec) -> tuple[tuple[tuple[int, ...], ...], int, str] | None:
    moe = op.execution.moe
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
    mask: Slot[NodeId] = EMPTY_SLOT,
) -> OpExecutionContract:
    return OpExecutionContract(
        memory=OpMemoryContract(row_bytes=Slot.of(row_bytes), payload_kind=Slot.of(op_enums.parse_cache_payload_kind(payload_kind))),
        moe=OpMoeContract(
            moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(kind)), eplb_peak_to_avg=Slot.of(eplb), routing_realization=routing,
            peer_rank=Slot.of(peer_rank), routing_basis=Slot.of(op_enums.parse_moe_routing_basis(basis)) if basis else EMPTY_SLOT,
            mc2_active_mask_producer=mask, num_experts=Slot.of(experts) if experts is not None else EMPTY_SLOT,
        ),
        token_work=OpTokenWorkContract(source_rows=Slot.of(source_rows), row_elements=Slot.of(width)),
        fusion=OpFusionContract(semantic_effects=(effect,)),
        transport=Slot.of(TransportExecutionDeclaration(peer_volume_basis=Slot.of("group_mean"))),
    )


def _exchange_text(value: JsonValue | tuple[int, ...] | tuple[str, ...] | Mapping[str, int] | None, default: str = "") -> str:
    return value if isinstance(value, str) else default


class _PeerRouteId(str):
    """Payload id carrying the compact route ledger to its inverse operator.

    The ordinary builder passes only op ids across the dispatch/combine
    boundary.  An explicit source route already owns the exact integer matrix,
    so that pairing carries it as an immutable attribute of the same string
    identity.  No global registry, history or module-level mutable state is
    involved; a caller that constructs combine directly still receives the
    old id-only contract.
    """

    cells: tuple[tuple[int, ...], ...] | None
    rank: int
    basis: str
    routing: Slot[RoutingRealizationContract]
    dispatch_op_id: str
    reorder_op_id: str | None
    recv_rows: int

    def __new__(
        cls, op_id: str, cells: tuple[tuple[int, ...], ...] | None, rank: int, basis: str, *,
        routing: Slot[RoutingRealizationContract], dispatch_op_id: str, reorder_op_id: str | None,
        recv_rows: int,
    ) -> _PeerRouteId:
        value = super().__new__(cls, op_id)
        value.cells = cells
        value.rank = rank
        value.basis = basis
        value.routing = routing
        value.dispatch_op_id = dispatch_op_id or op_id
        value.reorder_op_id = reorder_op_id
        value.recv_rows = recv_rows
        return value


def _peer_route(payload_id: str | None) -> _PeerRouteId | None:
    return payload_id if isinstance(payload_id, _PeerRouteId) else None


def receive_reorder(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: Iterable[str],
    payload_id: str, width: int,
    recv_rows: int, local_experts: int, payload_dtype: str,
    payload_row_bytes: float, mode: str, scale_id: str | None = None,
    scale_dtype: str = "", scale_dimensions: tuple[int, ...] = (),
    scale_bytes_total: float = 0.0, scale_group: int = 0,
) -> OpSpec:
    """Post-dispatch local-expert reorder retaining the inverse map (and scales)."""
    deps = tuple(dict.fromkeys(deps, False))
    reorder_payload_bytes = float(recv_rows) * width * dtype_bytes(payload_dtype)
    reorder_scale_bytes = float(scale_bytes_total) if scale_id is not None else 0.0
    reorder_index_bytes = float(recv_rows * _INDEX_BYTES)
    reorder_io = reorder_payload_bytes + reorder_scale_bytes + reorder_index_bytes
    returns = (
        ("inverse_reorder_map", "activation_scales")
        if scale_id is not None else ("inverse_reorder_map",)
    )
    quant = OpQuantContract(payload_dtype=_dtype(payload_dtype))
    if scale_id is not None:
        quant = replace(
            quant, activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype)), activation_scale_shape=Slot.of(scale_dimensions),
            activation_scale_bytes=Slot.of(reorder_scale_bytes), activation_group_size=Slot.of(scale_group or width),
        )
    bindings = [PortBindingRecord(NodeId(payload_id), PortName("output"))]
    row_index_shape = Slot.of((recv_rows,))
    outputs: tuple[TensorGeometry, ...] = (
        TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode(payload_dtype)), shape=Slot.of((recv_rows, width))),
        TensorGeometry(PortName("inverse_reorder_map"), dtype=Slot.of(DTypeCode.INT32), shape=row_index_shape),
    )
    if scale_id is not None:
        bindings.append(PortBindingRecord(NodeId(scale_id), PortName("activation_scales")))
        outputs += (TensorGeometry(PortName("activation_scales"), dtype=Slot.of(DTypeCode(scale_dtype)),
                                   shape=Slot.of(scale_dimensions)),)
    reorder = vector_op(
        op_id=prefix + ".moe_receive_reorder", deps=deps,
        stage=stage, layer=plan.index, requests=requests,
        elements=recv_rows, ops_per_element=0, vector_ops_override=Slot.of(recv_rows),
        dtype=payload_dtype, family="routing", phase=mode,
        recipe="moe_receive_reorder", shape=Slot.of((recv_rows, width)),
        read_bytes_override=Slot.of(reorder_io), write_bytes_override=Slot.of(reorder_io), returns=returns,
        ports=OpPortContract(
            payload_producer=Slot.of(NodeId(payload_id)), input_bindings=Slot.of(tuple(bindings)),
            control_edges=_source_controls(tuple(dep for dep in deps if dep not in {payload_id, scale_id})),
            # The caller supplies the expert labels in receive order.
            tensor_inputs=(TensorGeometry(PortName("expert_ids"), dtype=Slot.of(DTypeCode.INT32),
                                          shape=row_index_shape),),
            tensor_outputs=outputs,
        ),
        quant_contract=quant, sharding=OpShardingContract(local_experts=Slot.of(local_experts)),
        execution=OpExecutionContract(
            operands=Slot.of(OperandExecutionDeclaration(
                inverse_index_dtype=Slot.of("int32"), inverse_index_bytes=Slot.of(int(reorder_index_bytes)),
                activation_scale_producer=Slot.of(NodeId(scale_id)) if scale_id is not None else EMPTY_SLOT,
            )),
            token_work=OpTokenWorkContract(payload_rows=Slot.of(recv_rows), row_elements=Slot.of(width)),
        ),
    )
    return declare_received_value(
        reorder, dtype=payload_dtype, shape=(recv_rows, width),
        row_bytes=payload_row_bytes,
        storage=f"moe.reorder:{prefix}.moe_receive_reorder",
        binding="static", binding_name=f"{prefix}.moe_receive_reorder.rx")


def _masked_collective(
    op: OpSpec, source_traffic: _SourceTraffic | None, row_bytes: float, ep: int, *, reverse: bool = False,
) -> OpSpec:
    """Apply exact source-token traffic matrix when explicit peer routing is present."""
    if source_traffic is None:
        return op
    matrix = source_traffic.payload_matrix(row_bytes, reverse=reverse)
    basis = source_traffic.basis
    sharding = replace(
        op.sharding, reverse_of_collective=EMPTY_SLOT, peer_traffic=Slot.of(_matrix_traffic(matrix)),
        traffic_model=Slot.of(op_enums.parse_moe_routing_basis(basis)), collective=Slot.of("alltoallv"), transpose_of_source_assignments=Slot.of(reverse),
    )
    execution = replace(
        op.execution, memory=replace(op.execution.memory, row_bytes=Slot.of(row_bytes)),
        # The directed matrix already carries the payload, including scale bytes.
        moe=replace(op.execution.moe, moe_transport_kind=EMPTY_SLOT,
                    routing_basis=Slot.of(op_enums.parse_moe_routing_basis(basis))),
    )
    source_rows = source_traffic.to_dict().get("valid_tokens_per_rank")
    if isinstance(source_rows, tuple):
        transport = execution.transport.value_or(TransportExecutionDeclaration())
        valid_rows: tuple[int, ...] = source_rows
        execution = replace(execution, transport=Slot.of(replace(
            transport, mc2_phase=Slot.of(Mc2RoutingDeclaration(source_token_mask=Slot.of(valid_rows))),
        )))
    quant = op.quant
    if canonical_format(op.dtype) in {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn", "fp8_e5m2"}:
        quant = replace(quant, comm_dtype=Slot.of(DTypeCode.INT8))
    link_bytes = 0.0 if ep <= 1 else max(0.0, math.fsum(value for row in matrix for value in row) / ep)
    return replace(op, family="alltoallv", link_bytes=link_bytes, sharding=sharding, execution=execution, quant=quant)


def plain_dispatch(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: tuple[str, ...], mode: str, tokens: int, latent: int, ep: int,
    collective_meta: _ExchangeFields, dispatch_row_bytes: float, dispatch_exchange_bytes: float,
    dispatch_quant_meta: _ExchangeFields, mask_meta: _ExchangeFields,
    source_traffic: _SourceTraffic | None, exchange_options: _ExchangeOptions, exchange_factor: float, receive_rows: int,
    gate_row_cut: tuple[int, int] | None, received_dtype: str, received_row_bytes: float, needs_reorder: bool, phys_local_experts: int,
) -> tuple[list[OpSpec], str, str | None, _ReceivedValueContract, str | None]:
    """Canonical default (unselected-transport) MoE EP dispatch exchange."""
    dispatch_id = prefix + ".dispatch"
    dispatch_shape = (int(tokens) * int(plan.top_k), latent)
    dispatch_link_bytes = 0.0 if int(ep) <= 1 else max(0.0, float(dispatch_exchange_bytes))
    collective = dict(collective_meta)
    partition_value = collective.get("source_assignment_partitions", ep)
    partitions = partition_value if isinstance(partition_value, int) else ep
    quant = dict(dispatch_quant_meta)
    scale_dtype = _exchange_text(quant.get("scale_dtype"))
    group_value = quant.get("scale_group")
    scale_group = group_value if isinstance(group_value, int) else latent
    pack_value = quant.get("scale_pack")
    scale_pack = pack_value if isinstance(pack_value, int) else 1
    mask_id = next((_exchange_text(value) for key, value in mask_meta if key == "mc2_active_mask_producer"), "")
    op = _masked_collective(comm_op(
        op_id=dispatch_id, deps=deps, stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_dispatch", link_bytes=dispatch_link_bytes,
        shape=dispatch_shape, dtype=received_dtype,
        ports=OpPortContract(control_edges=_source_controls(deps[1:]), source_output=Slot.of(PortName("payload"))),
        sharding=_ep_sharding(dispatch_id, ep, partitions, basis=_exchange_text(
            collective.get("traffic_model"), "uniform_peer_payload")),
        quant_contract=OpQuantContract(
            dispatch_dtype=_dtype(_exchange_text(quant.get("dispatch_dtype"))), payload_dtype=_dtype(received_dtype),
            scale_dtype=_dtype(scale_dtype), scale_group=Slot.of(scale_group) if scale_dtype else EMPTY_SLOT,
            dispatch_quant_mode=Slot.of(op_enums.parse_comm_quant_mode(_exchange_text(collective.get("moe_dispatch_quantization")))),
        ),
        execution=_ep_execution(
            row_bytes=dispatch_row_bytes, source_rows=float(dispatch_shape[0]), width=latent, kind="alltoall",
            effect="moe_dispatch", payload_kind="payload_rows", experts=int(plan.num_experts),
            basis=_exchange_text(collective.get("routing_basis")), mask=Slot.of(NodeId(mask_id)) if mask_id else EMPTY_SLOT,
        ),
    ), source_traffic, dispatch_row_bytes, ep)
    eplb = exchange_options["eplb"]
    stages = scale_exchange_stages(op, exchange_factor * eplb, exchange_options, ep=ep, top_k=plan.top_k, num_experts=plan.num_experts)
    ops = list(stages[:-1])
    rx = declare_received_value(stages[-1], dtype=str(received_dtype), shape=(receive_rows, latent), row_bytes=received_row_bytes, storage=f"moe.rx:{prefix}.dispatch", binding="static", binding_name=f"{prefix}.dispatch.rx")
    scale_bytes = 0.0
    if scale_dtype:
        scale_shape, scales_per_row = scale_tensor_geometry(
            receive_rows, latent, group=scale_group, pack=scale_pack,
        )
        scale_bytes = receive_rows * scales_per_row * dtype_bytes(scale_dtype)
        # Receive the scale view alongside the payload. The collective's
        # traffic model already owns the row bytes for the exchange.
        rx = replace(
            rx,
            returns=(*rx.returns, "activation_scales"),
            quant=replace(rx.quant, activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_dtype)),
                          activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes)),
        )
    dispatch_source = received_value_contract(rx)
    overlap_options: dict[str, float | str] = {
        "overlap": exchange_options["overlap"],
        "ep_alltoall": exchange_options["ep_alltoall"],
    }
    if "ep" in exchange_options:
        overlap_options["ep"] = exchange_options["ep"]
    split_ops, dispatch_overlap_id = split_ep_alltoall_dispatch_overlap(
        rx, overlap_options, rows=receive_rows, row_bytes=received_row_bytes, row_cut=gate_row_cut,
    )
    ops.extend(split_ops)
    last, default_reorder_id = split_ops[0].op_id, None
    if needs_reorder:
        reorder_deps = (last, dispatch_overlap_id) if dispatch_overlap_id is not None else (last,)
        reorder = receive_reorder(
            prefix=prefix, plan=plan, stage=stage, requests=requests, deps=reorder_deps,
            payload_id=last, width=latent, recv_rows=receive_rows, local_experts=phys_local_experts,
            payload_dtype=received_dtype, payload_row_bytes=received_row_bytes, mode=mode,
            scale_id=last if scale_dtype else None, scale_dtype=scale_dtype,
            scale_dimensions=rx.quant.activation_scale_shape.value_or(()),
            scale_bytes_total=scale_bytes, scale_group=scale_group,
        )
        ops.append(reorder)
        last = default_reorder_id = reorder.op_id
        dispatch_source = received_value_contract(reorder)
    return ops, last, dispatch_overlap_id, dispatch_source, default_reorder_id


def plain_combine(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str, mode: str, tokens: int, latent: int, ep: int,
    collective_meta: _ExchangeFields, combine_row_bytes: float, combine_exchange_bytes: float,
    combine_quant_meta: _ExchangeFields, source_traffic: _SourceTraffic | None, activation_dtype: str,
) -> OpSpec:
    """Canonical default (unselected-transport) MoE EP combine exchange."""
    combine_id = prefix + ".combine"
    combine_shape = (tokens * plan.top_k, latent)
    combine_link_bytes = 0.0 if int(ep) <= 1 else max(0.0, float(combine_exchange_bytes))
    collective = dict(collective_meta)
    quant = dict(combine_quant_meta)
    partition_value = collective.get("source_assignment_partitions", ep)
    partitions = partition_value if isinstance(partition_value, int) else ep
    op = comm_op(
        op_id=combine_id, deps=(deps,), stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_combine", link_bytes=combine_link_bytes,
        shape=combine_shape, dtype=activation_dtype,
        sharding=_ep_sharding(combine_id, ep, partitions, reverse=prefix + ".dispatch",
                              basis=_exchange_text(collective.get("traffic_model"), "uniform_peer_payload")),
        quant_contract=OpQuantContract(
            dispatch_dtype=_dtype(_exchange_text(quant.get("dispatch_dtype"))),
            combine_dtype=_dtype(_exchange_text(quant.get("combine_dtype"), activation_dtype)),
            payload_dtype=_dtype(_exchange_text(quant.get("payload_dtype"), activation_dtype)),
        ),
        execution=_ep_execution(
            row_bytes=combine_row_bytes, source_rows=float(combine_shape[0]), width=latent, kind="alltoall",
            effect="moe_reverse_transport", payload_kind="return_rows", basis=_exchange_text(collective.get("routing_basis")),
        ),
    )
    return _masked_collective(op, source_traffic, combine_row_bytes, ep, reverse=True)


def _scale_view(
    source: OpSpec, *, op_id: str, source_output: str, dtype: str, shape: tuple[int, ...] | None,
) -> OpSpec:
    """Reinterpret an E8M0 scale buffer as HCCL-supported signed bytes or back."""
    return vector_op(
        op_id=op_id, deps=(source.op_id,), stage=source.stage, layer=source.layer,
        requests=source.requests, elements=0, ops_per_element=0, dtype=dtype,
        family="tensor_view", recipe="dtype_view", phase=source.phase, shape=Slot.of(shape) if shape is not None else EMPTY_SLOT,
        read_bytes_override=Slot.of(0), write_bytes_override=Slot.of(0),
        ports=OpPortContract(
            source_output=Slot.of(PortName(source_output)), materialized=Slot.of(False),
            alias_of=Slot.of(NodeId(source.op_id)),
        ),
    )


def dispatch(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], quantized: OpSpec,
    transport: _PayloadTransport, rows: float, width: int, ep: int, partitions: int, mode: str,
    hist_gather: str | None = None, receive_rows: int | None = None, local_experts: int | None = None,
) -> tuple[list[OpSpec], str | None, str | None]:
    """[Cohesive-Pipeline] Block/row payload exchange, with scale exchange and multi-expert reorder."""
    ops: list[OpSpec] = []
    if ep <= 1:
        return ops, None, None
    routing = _routing_peer_counts(quantized)
    realization = quantized.execution.moe.routing_realization
    recv_rows = _resolve_receive_rows(quantized, routing, rows, receive_rows=receive_rows)
    realized_remote_fraction = (ep - 1) / ep
    if routing is not None:
        cells_r, _, _ = routing
        total_cells = sum(sum(r) for r in cells_r)
        remote_cells = sum(
            cells_r[src_r][dst_r]
            for src_r in range(len(cells_r))
            for dst_r in range(len(cells_r))
            if src_r != dst_r
        )
        realized_remote_fraction = (remote_cells / total_cells) if total_cells > 0 else 0.0
    _, rank, basis = routing if routing is not None else (None, 0, "uniform_peer_payload")
    common_quant = OpQuantContract(
        dispatch_dtype=_dtype(transport.dispatch_dtype), scale_dtype=_dtype(transport.scale_dtype),
        scale_group=Slot.of(transport.scale_group),
    )
    scale: OpSpec | None = None
    scale_receive: OpSpec | None = None
    recv_scale_dimensions: tuple[int, ...] = ()
    scale_row_bytes = 0.0
    if transport.quantized and not transport.inline_scales:
        scale_row_bytes = transport.scale_bytes(width)
        scale_group = transport.scale_group or width
        send_scale_shape, _ = scale_tensor_geometry(
            ceil_rows(rows), width, group=scale_group, pack=transport.scale_pack)
        recv_scale_dimensions, _ = scale_tensor_geometry(
            recv_rows, width, group=scale_group, pack=transport.scale_pack)
        scale_source, scale_output, wire_dtype = quantized, "activation_scales", transport.scale_dtype
        if wire_dtype in {"e8m0", "fp8_e8m0"}:
            wire_dtype = "int8"
            scale_source = _scale_view(
                quantized, op_id=prefix + ".moe_scale_bytes", source_output=scale_output,
                dtype=wire_dtype, shape=send_scale_shape,
            )
            scale_output = "output"
            ops.append(scale_source)
        scale_peer, scale_link = _peer_traffic(routing, scale_row_bytes)
        scale_id = prefix + ".moe_scale_dispatch"
        raw_scale_bytes = (
            scale_link if scale_link is not None
            else rows * scale_row_bytes * (ep - 1) / ep
        )
        scale_link_bytes = (
            0.0 if (routing is not None and realized_remote_fraction == 0.0)
            else max(0.0, float(raw_scale_bytes))
        )
        scale = comm_op(
            op_id=scale_id,
            deps=tuple({key: None for key in (scale_source.op_id,) + ((hist_gather,) if hist_gather else ())}),
            stage=stage, layer=plan.index, requests=requests,
            family="alltoall", phase=mode, recipe="expert_scale_dispatch",
            link_bytes=scale_link_bytes,
            shape=send_scale_shape, dtype=wire_dtype,
            ports=OpPortContract(
                control_edges=_source_controls((hist_gather,) if hist_gather else ()),
                source_output=Slot.of(PortName(scale_output)),
            ),
            quant_contract=replace(common_quant, payload_dtype=_dtype(wire_dtype)),
            sharding=_ep_sharding(scale_id, ep, partitions, traffic=scale_peer, basis=basis),
            execution=_ep_execution(
                row_bytes=scale_row_bytes, source_rows=rows, width=width, kind=transport.kind, effect="moe_dispatch",
                payload_kind="block_scale" if transport.mxfp8 else "row_scale",
                eplb=transport.eplb_peak_to_avg, routing=realization, peer_rank=rank, basis=basis,
            ),
        )
        ops.append(scale)
        if wire_dtype != transport.scale_dtype:
            scale_receive = _scale_view(
                scale, op_id=scale_id + ".decode_bytes", source_output="output",
                dtype=transport.scale_dtype, shape=recv_scale_dimensions,
            )
            ops.append(scale_receive)
    payload_row_bytes = transport.row_bytes(width)
    payload_peer, payload_link = _peer_traffic(routing, payload_row_bytes)
    payload_op_id = prefix + ".moe_payload_dispatch"
    payload_shape = (ceil_rows(rows), width)
    raw_payload_bytes = (
        payload_link if payload_link is not None
        else rows * payload_row_bytes * (ep - 1) / ep
    )
    payload_link_bytes = (
        0.0 if (routing is not None and realized_remote_fraction == 0.0)
        else max(0.0, float(raw_payload_bytes))
    )
    payload = comm_op(
        op_id=payload_op_id,
        deps=tuple({key: None for key in (quantized.op_id,) + ((scale.op_id,) if scale else ()) + ((hist_gather,) if hist_gather else ())}),
        stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_quantized_dispatch",
        link_bytes=payload_link_bytes,
        shape=payload_shape, dtype=transport.payload_dtype,
        ports=OpPortContract(
            source_output=Slot.of(PortName("payload")),
            control_edges=_source_controls(dep for dep in (scale.op_id if scale else None, hist_gather) if dep),
        ),
        quant_contract=replace(common_quant, payload_dtype=_dtype(transport.payload_dtype)),
        sharding=_ep_sharding(payload_op_id, ep, partitions, traffic=payload_peer, basis=basis),
        execution=_ep_execution(
            row_bytes=payload_row_bytes, source_rows=rows, width=width, kind=transport.kind, effect="moe_dispatch",
            payload_kind="quantized_rows" if transport.quantized else "payload_rows",
            eplb=transport.eplb_peak_to_avg, routing=realization, peer_rank=rank, basis=basis,
        ),
    )
    ops.append(payload)
    # The received quantities are real output slots of this collective, sized
    # by destination received rows (including diagonal local assignments).
    if scale is not None:
        replaced = declare_received_value(
            scale, dtype=scale.dtype, shape=recv_scale_dimensions,
            row_bytes=scale_row_bytes,
            storage=f"moe.rx:{prefix}.moe_scale_dispatch",
            binding="static", binding_name=f"{prefix}.moe_scale_dispatch.rx")
        ops = [replaced if op.op_id == scale.op_id else op for op in ops]
        scale = replaced
    replaced = declare_received_value(
        payload, dtype=transport.payload_dtype, shape=(recv_rows, width),
        row_bytes=payload_row_bytes,
        storage=f"moe.rx:{prefix}.moe_payload_dispatch",
        binding="static", binding_name=f"{prefix}.moe_payload_dispatch.rx")
    ops = [replaced if op.op_id == payload.op_id else op for op in ops]
    payload = replaced
    eff_local_experts = (
        int(local_experts) if local_experts is not None
        else math.ceil(int(plan.num_experts) / ep)
    )
    reorder_id = None
    out_payload_id = payload.op_id
    out_scale_id = scale_receive.op_id if scale_receive is not None else scale.op_id if scale is not None else None
    if eff_local_experts > 1:
        # Upstream vllm-ascend TokenDispatcherWithAlltoAll reorders received
        # rows from rank-contiguous to expert-contiguous layout and retains
        # the inverse map for combine whenever num_local_experts > 1.
        reorder = receive_reorder(
            prefix=prefix, plan=plan, stage=stage, requests=requests,
            deps=(payload.op_id,) + ((out_scale_id,) if out_scale_id else ()),
            payload_id=payload.op_id, width=width, recv_rows=recv_rows,
            local_experts=eff_local_experts, payload_dtype=transport.payload_dtype,
            payload_row_bytes=payload_row_bytes, mode=mode,
            scale_id=out_scale_id,
            scale_dtype=transport.scale_dtype, scale_dimensions=recv_scale_dimensions,
            scale_bytes_total=float(recv_rows) * scale_row_bytes,
            scale_group=transport.scale_group or width,
        )
        ops.append(reorder)
        reorder_id = reorder.op_id
        out_payload_id = reorder.op_id
        if scale is not None:
            out_scale_id = reorder.op_id
    cells, rank, basis = routing if routing is not None else (None, 0, "")
    payload_id = _PeerRouteId(
        out_payload_id, cells, rank, basis,
        routing=realization, dispatch_op_id=payload.op_id,
        reorder_op_id=reorder_id, recv_rows=recv_rows,
    )
    return ops, out_scale_id, payload_id


def combine_unorder(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str,
    transport: _PayloadTransport | None, rows: float, width: int, ep: int, mode: str,
    payload_dispatch: str | None, receive_rows: int | None = None, local_experts: int | None = None,
    reorder_op_id: str | None = None, return_dtype: str = "bf16",
) -> OpSpec | None:
    """Inverse local-expert reorder before combine when num_local_experts > 1."""
    eff_local_experts = (
        int(local_experts) if local_experts is not None
        else math.ceil(int(plan.num_experts) / ep)
    )
    if ep <= 1 or eff_local_experts <= 1:
        return None
    route = _peer_route(payload_dispatch)
    recorded = route.recv_rows if route is not None else None
    if receive_rows is not None:
        recv_rows = int(receive_rows)
    elif recorded is not None:
        recv_rows = int(recorded)
    else:
        recv_rows = ceil_rows(rows)
    reorder_id = (
        reorder_op_id if reorder_op_id is not None
        else route.reorder_op_id if route is not None else None
    )
    unorder_deps = tuple({key: None for key in (deps,) + ((reorder_id,) if reorder_id else ())})
    elem_bytes = (
        transport.return_bytes if transport is not None
        else dtype_bytes(return_dtype)
    )
    payload_bytes = float(recv_rows) * width * elem_bytes
    index_bytes = float(recv_rows * _INDEX_BYTES)
    return vector_op(
        op_id=prefix + ".moe_combine_unorder",
        deps=unorder_deps, stage=stage, layer=plan.index, requests=requests,
        elements=recv_rows, ops_per_element=0, vector_ops_override=Slot.of(recv_rows),
        dtype=return_dtype, family="routing", phase=mode,
        recipe="moe_combine_unorder", shape=Slot.of((recv_rows, width)),
        read_bytes_override=Slot.of(payload_bytes + index_bytes),
        write_bytes_override=Slot.of(payload_bytes),
        ports=OpPortContract(
            payload_producer=Slot.of(NodeId(deps)),
            input_bindings=Slot.of((PortBindingRecord(NodeId(reorder_id), PortName("inverse_reorder_map")),))
            if reorder_id else EMPTY_SLOT,
        ),
        quant_contract=OpQuantContract(payload_dtype=_dtype(return_dtype)),
        sharding=OpShardingContract(local_experts=Slot.of(eff_local_experts)),
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(payload_rows=Slot.of(recv_rows), row_elements=Slot.of(width)),
            operands=Slot.of(OperandExecutionDeclaration(
                inverse_index_producer=Slot.of(NodeId(reorder_id)) if reorder_id else EMPTY_SLOT,
                inverse_index_dtype=Slot.of("int32"), inverse_index_bytes=Slot.of(int(index_bytes)),
            )),
        ),
    )


def combine(
    *, prefix: str, plan: LayerPlan, stage: int, requests: tuple[str, ...], deps: str,
    transport: _PayloadTransport, rows: float, width: int, ep: int, partitions: int, mode: str,
    payload_dispatch: str,
) -> OpSpec | None:
    """BF16 return with dispatch source rows transposed before dtype conversion."""
    if ep <= 1:
        return None
    return_bytes = width * transport.return_bytes
    route = _peer_route(payload_dispatch)
    dispatch_collective_id = route.dispatch_op_id if route is not None else payload_dispatch
    reverse = dispatch_collective_id
    traffic: Slot[PeerTraffic] = EMPTY_SLOT
    basis = "transpose_dispatch_peer_rows"
    if route is None or route.cells is None:
        link_bytes = rows * return_bytes * (ep - 1) / ep
    else:
        cells = route.cells
        matrix, link_bytes = _peer_payload(tuple(tuple(cells[src][dst] for src in range(len(cells)))
                                                for dst in range(len(cells))), return_bytes)
        basis = route.basis
        reverse = ""
        traffic = Slot.of(replace(_matrix_traffic(matrix), direction="transpose"))
    combine_id = prefix + ".expert_combine"
    combine_shape = (ceil_rows(rows), width)
    derived_link_bytes = max(0.0, float(link_bytes))
    return comm_op(
        op_id=combine_id, deps=(deps,), stage=stage,
        layer=plan.index, requests=requests, family="alltoall", phase=mode,
        recipe="expert_combine",
        link_bytes=derived_link_bytes,
        shape=combine_shape,
        dtype="bf16",
        sharding=_ep_sharding(combine_id, ep, partitions, traffic=traffic, basis=basis, reverse=reverse),
        quant_contract=OpQuantContract(
            dispatch_dtype=_dtype(transport.dispatch_dtype), payload_dtype=Slot.of(DTypeCode.BF16),
            combine_dtype=Slot.of(DTypeCode.BF16),
        ),
        execution=_ep_execution(
            row_bytes=return_bytes, source_rows=rows, width=width, kind=transport.kind,
            effect="moe_reverse_transport", payload_kind="bf16_return_rows", eplb=transport.eplb_peak_to_avg,
            routing=route.routing if route is not None else EMPTY_SLOT, peer_rank=route.rank if route is not None else 0,
            basis=basis,
        ),
    )
