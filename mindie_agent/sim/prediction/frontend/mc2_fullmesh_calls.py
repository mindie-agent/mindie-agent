# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build Arch35 MC2 call boundaries and publish their tensor and routing declarations."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MoeTransportGeometry,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.group_list_builders import bind_local_group_list
from mindie_agent.sim.prediction.frontend.moe_transport_builders import _MaskedSourceTraffic
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_output_spec,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.operators.mc2.leaf import (
    SOURCE,
    RowLayout,
    combine_layout,
    dispatch_layout,
    mx32_work,
)
from mindie_agent.sim.prediction.sharding.routing import ExplicitTokenRouting, SourceForceEplb
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import operator_choice

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

    class _ExactSourceRouting(Protocol):
        @property
        def peer_assignments(self) -> tuple[tuple[int, ...], ...]: ...

        @property
        def representative_rank(self) -> int: ...

_SourceRouting = ExplicitTokenRouting | SourceForceEplb | _MaskedSourceTraffic
_DispatchQuant = Literal["none", "mx", "per_token_int8"]
_RANK_2D = 2


class _FullmeshSelection(TypedDict, total=False):
    dispatch_quant: str
    global_bs: int | None
    enable_group_send: bool | None
    selection: str
    chunk_bytes: int | None
    hop_startup_us: float | None
    receive_capacity_bytes_per_peer: int | None

NO_ASSIGNMENTS = 0
MX_DISPATCH_GROUP = 32
_MX_E4M3_COMBINE_MODE = 4
# Ascend 950 fullmesh DispatchV3 reserves up to 128 INT32 slots for
# each assignment in assistInfoForCombine (ACLNN DispatchV3 example).
_COMBINE_ASSIST_WORDS = 128
SCALE_BYTES_MATCH_TOL = 1e-9


def _absorbed_quant_mode(routing: MoeTransportGeometry, payload: str, scale_format: str) -> _DispatchQuant:
    """Dispatch payload mode declared by one absorbed init-routing pack."""
    payload = payload or routing.route_dtype.text_or("")
    if payload in {"fp8_e4m3", "fp8_e5m2"} and scale_format in {"fp8_e8m0", "e8m0"}:
        return "mx"
    if payload == "int8":
        return "per_token_int8"
    raise ModelingError("mc2_init_routing_absorption_requires_mx_or_per_token_int8_payload")


def _received_quantizer_logical(
    pack_quant: LogicalOpNode, gate: LogicalOpNode, dispatch_id: str, rows: float, width: int,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """Keep receiver conversion as a pure SSA ``LogicalOpNode`` when dispatch publishes float rows."""
    source_rows = pack_quant.execution.token_work.source_rows.value_or(0)
    if source_rows <= NO_ASSIGNMENTS:
        raise ModelingError("mc2_pack_quantizer_requires_source_rows")
    scale = float(rows) / source_rows
    quant = pack_quant.quant
    _, *scale_tail = quant.activation_scale_shape.value
    rows_int = math.ceil(rows)
    scale_shape = (rows_int, *scale_tail)
    scale_bytes = quant.activation_scale_bytes.value_or(0.0) * scale
    quant = replace(
        quant, activation_scale_shape=Slot.of(scale_shape),
        activation_scale_bytes=Slot.of(scale_bytes),
        quantization_scope=Slot.of("moe_received_expert_input"),
    )
    in_dt = parse_dtype_code(quant.input_format.text_or(node_primary_dtype(pack_quant).value))
    out_dt = parse_dtype_code(quant.output_format.text_or(node_primary_dtype(pack_quant).value))
    builder = LogicalGraphBuilder(
        layer_idx=pack_quant.layer_idx, role=pack_quant.role,
        stage=pack_quant.stage, requests=pack_quant.requests,
    )
    src = builder.input("x", (rows_int, width), in_dt, producer=NodeId(dispatch_id))
    builder.native_vector(
        ((PortName("x"), src),), family=OpFamilyId(pack_quant.semantic_kind),
        output_dtype=Slot.of(out_dt), name=dispatch_id + ".received_quantize",
    )
    (emitted,) = builder.emit_logical_nodes(stage=pack_quant.stage, requests=pack_quant.requests)
    primary_name = pack_quant.logical_outputs[0].name.rsplit(".", 1)[-1] if pack_quant.logical_outputs else "payload"
    prim_spec = TensorSpec(
        primary_name, (rows_int, width), out_dt, round(rows_int * width * dtype_bytes(out_dt.value)),
    )
    out_specs: tuple[TensorSpec, ...] = (prim_spec,)
    if node_output_spec(pack_quant, "activation_scales") is not None:
        scale_dt = parse_dtype_code(quant.activation_scale_format.text_or("fp32"))
        out_specs = (
            *out_specs,
            TensorSpec("activation_scales", scale_shape, scale_dt, round(scale_bytes)),
        )
    quantizer = replace(
        emitted, logical_outputs=out_specs, ports=EMPTY_OP_PORT_CONTRACT, quant=quant,
        execution=replace(pack_quant.execution, token_work=replace(
            pack_quant.execution.token_work, source_rows=Slot.of(rows),
        )),
    )
    if (gate.quant.activation_format.value.value if gate.quant.activation_format.present else "") != quant.output_format.text_or(""):
        raise ModelingError("mc2_received_quantizer_format_mismatch")
    gate = _bind_activation_producer_logical(gate, quantizer.op_id)
    new_deps = tuple(quantizer.op_id if dep == dispatch_id else dep for dep in gate.data_deps)
    new_prods = tuple((idx, quantizer.op_id if prod == dispatch_id else prod, port) for idx, prod, port in gate.input_producers)
    return quantizer, replace(gate, data_deps=new_deps, input_producers=new_prods)


def _bind_activation_producer_logical(node: LogicalOpNode, producer: str) -> LogicalOpNode:
    producer_id = Slot.of(NodeId(producer))
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    return replace(
        node, ports=replace(node.ports, activation_producer=producer_id, payload_producer=producer_id),
        execution=replace(node.execution, operands=Slot.of(replace(
            operands, activation_scale_producer=producer_id,
        ))),
    )


def _node_dims_for_capacity(node: LogicalOpNode, suffix: str) -> tuple[int, ...]:
    if suffix in {".expert_up", ".expert_down"}:
        mat = node_matrix_shape(node)
        if mat:
            return mat
    return node_primary_shape(node)


def _combine_mode(runtime: Software, gate: LogicalOpNode | None) -> int:
    # TokenDispatcherWithMC2.get_combine_mc_kwargs uses a nonzero config
    # override first, then the communication method's explicit quant mode.
    if runtime.spine_contract.present:
        extra = runtime.spine_contract.value.requested_options.stack_extra_config
        if extra.present and (mode := extra.value.combine_quant_mode.value_or(0)):
            return mode
    if gate is None:
        return 0
    method = gate.quant.comm_quant_mode.text_or("")
    if method.isdecimal():
        return int(method)
    abi = gate.logical_attrs.abi
    ceil_scale = abi.present and abi.value.mx_scale_alg.text_or("") == "ceil"
    # MXFP4 weights and FP8 block scales also use FP8 activations. Only
    # W8A8 MXFP with the default exponent rule enables MXFP8 on return.
    return _MX_E4M3_COMBINE_MODE if gate.quant.linear_method.text_or("") == "mx_fp8" and not ceil_scale else 0


def lower_fullmesh_logical(
    nodes: Sequence[LogicalOpNode], *, selected: _FullmeshSelection, runtime: Software,
    prefix: str, tokens: int, top_k: int, width: int, experts: int, ep: int,
    source_partitions: int, received_assignments: float, dtype: str,
    source_routing: _SourceRouting | None = None, valid_tokens: float | None = None,
    source_rows_by_replica: Sequence[int] | None = None,
    destination_rows_by_rank: Sequence[int] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Lower EP alltoall MoE phases onto native Arch35 fullmesh SSA ``LogicalOpNode``s."""
    if (source_partitions < 1 or ep < _RANK_2D or dtype not in {"bf16", "fp16"}
            or runtime.moe_recipe != "alltoall"):
        raise ModelingError("mc2_fullmesh_requires_unpartitioned_float_rows_and_ep_alltoall")
    if runtime.kernels.get("moe_transport"):
        raise ModelingError("mc2_fullmesh_cannot_duplicate_separate_quantized_transport")
    by_id = {node.op_id: node for node in nodes}
    pack, dispatch, combine, unpack = (by_id[prefix + suffix]
                                      for suffix in (".pack", ".dispatch", ".combine", ".unpack"))
    pack_quant = by_id.get(prefix + ".pack.quantize")
    if pack_quant is not None and (
            pack_quant.source_boundary
            or pack_quant.data_deps != (pack.op_id,)
            or pack_quant.quant.quantization_scope.text_or("") != "moe_dispatch_expert_input"
            or any(pack_quant.op_id in item.data_deps and item.op_id != dispatch.op_id for item in nodes)):
        raise ModelingError("mc2_cannot_absorb_external_pack_quantizer")
    valid_source_tokens: float
    if source_routing is not None:
        routing_tokens: float = source_routing.valid_local_tokens
        valid_source_tokens = routing_tokens
    elif valid_tokens is not None:
        valid_source_tokens = valid_tokens
    else:
        valid_source_tokens = tokens
    if source_partitions > 1:
        tokens = math.ceil(tokens / source_partitions)
        if source_routing is None:
            valid_source_tokens = (valid_tokens / source_partitions
                                   if valid_tokens is not None else tokens)
    send = valid_source_tokens * top_k
    quant, absorbed = _dispatch_quant_mode_logical(selected, pack, pack_quant, by_id, prefix, dispatch, width)
    received_quant: LogicalOpNode | None = None
    if pack_quant is not None and quant == "none" and received_assignments:
        gate = by_id.get(prefix + ".expert_up")
        if gate is None or gate.data_deps != (dispatch.op_id,):
            raise ModelingError("mc2_received_quantizer_requires_direct_expert")
        received_quant, by_id[gate.op_id] = _received_quantizer_logical(
            pack_quant, gate, dispatch.op_id, received_assignments, width)
    payload_dtype = {"mx": "fp8_e4m3", "per_token_int8": "int8", "none": dtype}[quant]
    quant_mode = "per_token" if quant == "per_token_int8" else quant
    combine_mode = _combine_mode(runtime, by_id.get(prefix + ".expert_up"))
    layouts = (dispatch_layout(width, input_dtype=dtype, payload_dtype=payload_dtype,
                               quant_mode=quant_mode),
               combine_layout(width, dtype=dtype, comm_quant_mode=combine_mode))
    if quant in {"mx", "per_token_int8"}:
        _bind_quantized_expert_input_logical(
            by_id, prefix, dispatch, received_assignments, width, dtype,
            quant, payload_dtype, layouts,
        )
    ep_rank = _resolve_lowered_ep_rank_logical(
        pack, dispatch, unpack, by_id.get(prefix + ".expert_up"), source_routing,
    )
    declared_global_bs = selected.get("global_bs") if "global_bs" in selected else None
    if declared_global_bs is not None:
        if type(declared_global_bs) is not int or declared_global_bs < 0:
            raise ModelingError("arch35_fullmesh_global_bs_requires_nonnegative_integer")
        if declared_global_bs > 0:
            ep_total_bs = math.ceil(tokens) * int(ep)
            if declared_global_bs < ep_total_bs or declared_global_bs % int(ep) != 0:
                raise ModelingError("arch35_fullmesh_global_bs_invalid_for_batch_and_ep")
            has_active_mask = dispatch.execution.moe.mc2_active_mask_producer.present
            if has_active_mask and declared_global_bs > ep_total_bs:
                raise ModelingError("arch35_fullmesh_global_bs_incompatible_with_active_mask")
    declared_group_send = _declared_group_send(selected, runtime)
    forward, backward = _routing_contracts(
        source_routing, source_rows_by_replica, destination_rows_by_rank,
        ep, width, dtype, tokens, valid_source_tokens, top_k, experts,
        quant, payload_dtype, layouts, send, received_assignments,
        global_bs=declared_global_bs, enable_group_send=declared_group_send, combine_mode=combine_mode,
    )
    dispatch_node, combine_node = _native_dispatch_combine_logical(
        pack, dispatch, combine, unpack, dtype, width, ep, selected,
        quant, payload_dtype, layouts, received_assignments, absorbed, forward, backward,
        source_partitions, pack_quant=pack_quant, ep_rank=ep_rank,
    )
    capacity = _fullmesh_receive_capacity(forward, ep, experts, top_k, received_assignments)
    if capacity > 0:
        if received_quant is not None and len(node_primary_shape(received_quant)) >= _RANK_2D:
            rq_shape = node_primary_shape(received_quant)
            received_quant = _with_capacity_layout_logical(received_quant, capacity, rq_shape[0], rq_shape[-1])
        for suffix in (".expert_up", ".expert_act", ".expert_down.quantize", ".expert_down"):
            member = by_id.get(prefix + suffix)
            if member is not None:
                dims = _node_dims_for_capacity(member, suffix)
                if len(dims) >= _RANK_2D:
                    cols = width if suffix == ".expert_down" else (dims[1] if suffix == ".expert_up" else dims[-1])
                    by_id[member.op_id] = _with_capacity_layout_logical(member, capacity, dims[0], cols)
    for suffix in (".expert_up", ".expert_down"):
        if (member := by_id.get(prefix + suffix)) is not None:
            by_id[member.op_id] = bind_local_group_list(member, dispatch.op_id, experts // ep, capacity, "cumsum")
    return _replace_protocol_nodes_logical(
        nodes, by_id, pack, dispatch, combine, unpack, pack_quant,
        dispatch_node, combine_node, received_quant,
    )


def _dispatch_quant_mode_logical(
    selected: _FullmeshSelection, pack: LogicalOpNode, pack_quant: LogicalOpNode | None,
    by_id: Mapping[str, LogicalOpNode], prefix: str, dispatch: LogicalOpNode, width: int,
) -> tuple[_DispatchQuant, MoeTransportGeometry | None]:
    raw_requested = selected.get("dispatch_quant")
    requested = "none" if raw_requested is None else raw_requested
    if requested not in ("none", "mx", "per_token_int8"):
        raise ModelingError(f"mc2_dispatch_quantization_unsupported:{requested}")
    quant: _DispatchQuant = operator_choice(requested, ("none", "mx", "per_token_int8"))
    declaration = pack.execution.moe.moe_init_routing
    absorbed = declaration.value if declaration.present else None
    if absorbed is not None:
        if pack_quant is not None:
            raise ModelingError("mc2_init_routing_absorption_conflicts_with_pack_quantizer")
        absorbed_quant = _absorbed_quant_mode(absorbed, pack.quant.output_format.text_or(""), pack.quant.activation_scale_format.text_or(""))
        if quant not in {"none", absorbed_quant}:
            raise ModelingError("mc2_init_routing_absorption_conflicts_with_dispatch_quant")
        quant = absorbed_quant
    if (selected.get("selection") == "moe_comm_config"
            and "dispatch_quant" not in selected
            and pack_quant is not None
            and absorbed is None):
        pmeta = pack_quant.quant
        gate_cand = by_id.get(prefix + ".expert_up")
        gate_dims = _node_dims_for_capacity(gate_cand, ".expert_up") if gate_cand is not None else ()
        if (gate_cand is not None and gate_cand.data_deps == (dispatch.op_id,)
                and gate_dims and gate_dims[-1] == width):
            gmeta = gate_cand.quant
            if (pmeta.output_format.text_or("") in {"fp8_e4m3", "fp8_e5m2"}
                    and pmeta.activation_group_size.value_or(0) == MX_DISPATCH_GROUP
                    and pmeta.activation_scale_format.text_or("") in {"fp8_e8m0", "e8m0"}
                    and (gmeta.activation_format.value.value if gmeta.activation_format.present else "") == pmeta.output_format.text_or("")
                    and gmeta.activation_group_size.value_or(0) == MX_DISPATCH_GROUP
                    and gmeta.activation_scale_format.text_or("") == "fp8_e8m0"):
                quant = "mx"
            elif (pmeta.output_format.text_or("") == "int8"
                  and pmeta.activation_group_size.value_or(0) == width
                  and pmeta.activation_scale_format.text_or("") == "fp32"
                  and (gmeta.activation_format.value.value if gmeta.activation_format.present else "") == "int8"):
                quant = "per_token_int8"
    return quant, absorbed


def _bind_quantized_expert_input_logical(
    by_id: dict[str, LogicalOpNode], prefix: str, dispatch: LogicalOpNode, received_assignments: float,
    width: int, dtype: str, quant: str, payload_dtype: str,
    layouts: tuple[RowLayout, RowLayout],
) -> None:
    if quant == "mx":
        mx32_work(width, dtype, payload_dtype)
    gate = by_id.get(prefix + ".expert_up")
    if gate is None:
        if received_assignments:
            raise ModelingError("mc2_quantized_requires_direct_expert_input_consumer")
    else:
        fields = gate.quant
        gate_dims = _node_dims_for_capacity(gate, ".expert_up")
        direct = (gate.data_deps == (dispatch.op_id,) and bool(gate_dims) and gate_dims[-1] == width
                  and (fields.activation_format.value.value if fields.activation_format.present else "") == payload_dtype)
        if quant == "mx":
            matched = (fields.activation_group_size.value_or(0) == MX_DISPATCH_GROUP
                       and fields.activation_scale_format.text_or("") == "fp8_e8m0"
                       and fields.activation_scale_shape.value_or(())[1:] == (width // (_RANK_2D * MX_DISPATCH_GROUP), _RANK_2D))
            requirement = "matching_e4m3_e8m0_group32"
        else:
            matched = (fields.activation_group_size.value_or(0) == width
                       and fields.activation_scale_format.text_or("") == "fp32"
                       and fields.activation_scale_shape.value_or(()) == (math.ceil(received_assignments),))
            requirement = "matching_int8_fp32_per_row"
        scale_bytes = fields.activation_scale_bytes.value_or(0)
        expected_scale_bytes = float(received_assignments * layouts[0].scale_bytes)
        scale_bytes_ok = (
            not isinstance(scale_bytes, bool)
            and isinstance(scale_bytes, (int, float))
            and math.isfinite(float(scale_bytes))
            and math.isclose(
                float(scale_bytes), expected_scale_bytes,
                rel_tol=SCALE_BYTES_MATCH_TOL, abs_tol=SCALE_BYTES_MATCH_TOL,
            )
        )
        if not direct or not matched or not scale_bytes_ok:
            raise ModelingError(f"mc2_{quant}_expert_input_requires_{requirement}_producer")
        gate = _bind_activation_producer_logical(gate, dispatch.op_id)
        by_id[gate.op_id] = replace(gate, execution=replace(
            gate.execution, moe=replace(
                gate.execution.moe,
                moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(
                    "arch35_fullmesh_mx32" if quant == "mx" else "arch35_fullmesh_per_token_int8",
                )),
            ),
        ))
    down = by_id.get(prefix + ".expert_down")
    if down is not None and down.quant.output_format.text_or("") != dtype:
        raise ModelingError("mc2_quantized_combine_requires_declared_float_expert_return")


def _exact_source_routing(source_routing: _SourceRouting | None) -> _ExactSourceRouting | None:
    if isinstance(source_routing, (ExplicitTokenRouting, SourceForceEplb)):
        return source_routing
    return None


def _resolve_lowered_ep_rank_logical(
    pack: LogicalOpNode, dispatch: LogicalOpNode, unpack: LogicalOpNode, expert_up: LogicalOpNode | None,
    source_routing: _SourceRouting | None,
) -> int | None:
    """Resolve local EP rank from typed rank placement, even on empty banks."""
    for candidate in (unpack, expert_up, dispatch, pack):
        if candidate is not None and candidate.sharding.ep_rank.present:
            return candidate.sharding.ep_rank.value
    for candidate in (unpack, pack, dispatch):
        transport = candidate.execution.transport
        if transport.present and transport.value.representative_rank.present:
            return transport.value.representative_rank.value
    exact_routing = _exact_source_routing(source_routing)
    if exact_routing is not None:
        rep_rank = exact_routing.representative_rank
        if isinstance(rep_rank, int) and not isinstance(rep_rank, bool):
            return rep_rank
    return None


def _declared_group_send(selected: _FullmeshSelection, runtime: Software) -> bool | None:
    if "enable_group_send" in selected and selected["enable_group_send"] is not None:
        return bool(selected["enable_group_send"])
    if runtime.sharding_overrides.enable_group_send.present:
        return runtime.sharding_overrides.enable_group_send.value
    return None


def _routing_contracts(
    source_routing: _SourceRouting | None, source_rows_by_replica: Sequence[int] | None,
    destination_rows_by_rank: Sequence[int] | None, ep: int, width: int, dtype: str,
    tokens: int, valid_source_tokens: float, top_k: int, experts: int,
    quant: _DispatchQuant, payload_dtype: str, layouts: tuple[RowLayout, RowLayout],
    send: float, received_assignments: float, *, global_bs: int | None = None,
    enable_group_send: bool | None = None, combine_mode: int = 0,
) -> tuple[Mc2RoutingDeclaration, Mc2RoutingDeclaration]:
    exact_routing = _exact_source_routing(source_routing)
    masked_routing = source_routing if isinstance(source_routing, _MaskedSourceTraffic) else None
    if exact_routing is not None:
        peer_matrix = exact_routing.peer_assignments
        route_rank = exact_routing.representative_rank
    else:
        peer_matrix = None
        route_rank = 0
    payload_basis = source_routing.basis if source_routing is not None else "uniform_peer_payload"
    global_source_rows = None
    if (peer_matrix is None and source_routing is None
            and source_rows_by_replica is not None
            and len(source_rows_by_replica) == ep):
        global_source_rows = tuple(max(0, int(value)) for value in source_rows_by_replica)

    def raw_contract(
        kind: Literal["dispatch", "combine"], incoming: float, outgoing: float,
    ) -> Mc2RoutingDeclaration:
        routing = Mc2RoutingDeclaration(
            kind=Slot.of(kind), width=Slot.of(width), dtype=Slot.of(op_enums.parse_numeric_format(dtype)),
            source_tokens=Slot.of(float(tokens if kind == "dispatch" else valid_source_tokens)),
            valid_source_tokens=Slot.of(valid_source_tokens), top_k=Slot.of(top_k),
            source_assignments=Slot.of(incoming), received_assignments=Slot.of(outgoing),
            experts=Slot.of(experts), ep=Slot.of(ep),
            payload_basis=Slot.of(op_enums.parse_moe_routing_basis("actual_zero" if incoming <= 0 and source_routing is None else payload_basis)),
            dispatch_quant=Slot.of(quant) if kind == "dispatch" else EMPTY_SLOT,
            comm_quant_mode=Slot.of(combine_mode) if kind == "combine" else EMPTY_SLOT,
            payload_dtype=Slot.of(op_enums.parse_numeric_format(payload_dtype)) if kind == "dispatch" else EMPTY_SLOT,
            global_bs=Slot.of(global_bs) if global_bs is not None else EMPTY_SLOT,
            enable_group_send=Slot.of(enable_group_send) if enable_group_send is not None else EMPTY_SLOT,
            route_reverse=Slot.of(kind == "combine"),
        )
        layout = layouts[0] if kind == "dispatch" else layouts[1]
        if peer_matrix is not None:
            routing = replace(routing, route_matrix=peer_matrix, route_rank=Slot.of(route_rank))
        elif masked_routing is not None:
            expected_matrix: tuple[tuple[float, ...], ...] = masked_routing.payload_matrix(
                layout.packet_bytes, reverse=kind == "combine")
            routing = replace(routing, route_matrix_bytes=expected_matrix,
                              source_token_mask=Slot.of(tuple(masked_routing.partition.valid_per_rank)))
        elif global_source_rows is not None:
            source_values = tuple(float(rows * top_k) for rows in global_source_rows)
            total_source = sum(source_values)
            if (destination_rows_by_rank is not None
                    and len(destination_rows_by_rank) == ep):
                destination_values = tuple(float(max(0, int(value))) for value in destination_rows_by_rank)
            else:
                destination_values = ((total_source / float(ep),) * ep if total_source > 0 else (0.0,) * ep)
            matrix = []
            for source in range(ep):
                row = []
                for destination in range(ep):
                    s_value = source_values[destination] if kind == "combine" else source_values[source]
                    d_value = destination_values[source] if kind == "combine" else destination_values[destination]
                    expected = s_value * d_value / total_source if total_source > 0 else 0.0
                    row.append(expected * float(layout.packet_bytes))
                matrix.append(tuple(row))
            routing = replace(
                routing, route_matrix_bytes=tuple(matrix),
                moe_expected_pairing=Slot.of(op_enums.parse_moe_expected_pairing(
                    "conditional_source_destination_marginals"
                    if destination_rows_by_rank is not None else "conditional_uniform_destination",
                )),
            )
        else:
            routing = replace(routing, uniform_payload_bytes=Slot.of(float(incoming * layout.packet_bytes)))
        return routing

    return raw_contract("dispatch", send, received_assignments), raw_contract("combine", received_assignments, send)


def _with_capacity_layout_logical(node: LogicalOpNode, capacity: int, rows: int, cols: int) -> LogicalOpNode:
    layout = TensorLayoutDeclaration(shape=Slot.of((rows, cols)), storage_shape=Slot.of((capacity, cols)))
    return replace(node, ports=replace(node.ports, output_layout=Slot.of(layout)))


def _fullmesh_receive_capacity(
    forward: Mc2RoutingDeclaration, ep: int, experts: int, top_k: int, received_assignments: float,
) -> int:
    rows = math.ceil(received_assignments)
    if ep < 1 or experts < 1 or top_k < 1:
        return rows
    gbs = forward.global_bs.value if forward.global_bs.present and forward.global_bs.value > 0 else math.ceil(forward.source_tokens.value) * ep
    return max(rows, gbs * min(max(1, experts // ep), top_k))


def _native_dispatch_combine_logical(
    pack: LogicalOpNode, dispatch: LogicalOpNode, combine: LogicalOpNode, unpack: LogicalOpNode, dtype: str,
    width: int, ep: int, selected: _FullmeshSelection, quant: _DispatchQuant,
    payload_dtype: str, layouts: tuple[RowLayout, RowLayout], received_assignments: float,
    absorbed: MoeTransportGeometry | None, forward: Mc2RoutingDeclaration, backward: Mc2RoutingDeclaration,
    source_partitions: int, *, pack_quant: LogicalOpNode | None = None, ep_rank: int | None = None,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    rows = math.ceil(received_assignments)
    dispatch_dims = (rows, width)
    capacity = _fullmesh_receive_capacity(forward, ep, forward.experts.value_or(0), forward.top_k.value_or(0), received_assignments)
    view = dispatch.ports.native_tensor_view
    dispatch_ports = replace(
        dispatch.ports,
        tensor_inputs=(),
        tensor_outputs=(),
        output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(dispatch_dims), storage_shape=Slot.of((capacity, width)))),
        native_tensor_view=Slot.of(replace(view.value, dtype=Slot.of(DTypeCode(payload_dtype))))
        if view.present else EMPTY_SLOT,
    )
    dispatch_qmode: op_enums.CommQuantMode = (
        "mxfp8" if quant == "mx" else ("per_token_int8" if quant == "per_token_int8" else "none")
    )
    dispatch_quant = replace(
        dispatch.quant,
        source_dtype=Slot.of(parse_dtype_code(dtype)),
        input_format=Slot.of(op_enums.parse_numeric_format(dtype)),
        input_dtype=Slot.of(parse_dtype_code(dtype)),
        output_format=Slot.of(op_enums.parse_numeric_format(payload_dtype)),
        output_dtype=Slot.of(DTypeCode(payload_dtype)), payload_dtype=Slot.of(DTypeCode(payload_dtype)),
        dispatch_dtype=Slot.of(DTypeCode(payload_dtype)),
        dispatch_quant_mode=Slot.of(dispatch_qmode),
        activation_format=EMPTY_SLOT,
        activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
        activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
        scale_dtype=EMPTY_SLOT, scale_format=EMPTY_SLOT, scale_group=EMPTY_SLOT,
    )
    base_extra = tuple(spec for spec in dispatch.logical_outputs[1:] if spec.name != "activation_scales")
    primary_name = dispatch.logical_outputs[0].name if dispatch.logical_outputs else "output"
    primary_out = TensorSpec(
        primary_name, dispatch_dims, DTypeCode(payload_dtype), round(rows * width * dtype_bytes(payload_dtype)),
    )
    dispatch_outputs: tuple[TensorSpec, ...] = (primary_out, *base_extra)
    if quant == "mx":
        scale_format = DTypeCode.FP8_E8M0
        scale_shape: tuple[int, ...] = (rows, width // (_RANK_2D * MX_DISPATCH_GROUP), _RANK_2D)
        scale_group = MX_DISPATCH_GROUP
    elif quant == "per_token_int8":
        scale_format = DTypeCode.FP32
        scale_shape = (rows,)
        scale_group = width
    if quant != "none":
        scale_bytes = received_assignments * layouts[0].scale_bytes
        dispatch_quant = replace(
            dispatch_quant,
            activation_group_size=Slot.of(scale_group),
            activation_scale_format=Slot.of(scale_format),
            activation_scale_shape=Slot.of(scale_shape),
            activation_scale_bytes=Slot.of(scale_bytes),
        )
        dispatch_outputs = (
            *dispatch_outputs,
            TensorSpec("activation_scales", scale_shape, scale_format, round(scale_bytes)),
        )
    local_experts = forward.experts.value // ep
    dispatch_rows = math.ceil(forward.source_tokens.value)
    assist_words = max(dispatch_rows * forward.top_k.value, capacity * _COMBINE_ASSIST_WORDS)
    dispatch_outputs += (
        TensorSpec("assist_info_for_combine", (assist_words,), DTypeCode.INT32, assist_words * 4),
        TensorSpec("expert_token_nums", (local_experts,), DTypeCode.INT64, local_experts * 8),
        TensorSpec("ep_recv_counts", (ep * local_experts,), DTypeCode.INT32, ep * local_experts * 4),
        TensorSpec("expand_scales", (capacity,), DTypeCode.FP32, capacity * 4),
    )

    def geometry(spec: TensorSpec) -> TensorGeometry:
        storage_shape = (capacity, *spec.shape[1:]) if spec.name in {primary_name, "activation_scales"} else spec.shape
        layout = TensorLayoutDeclaration(shape=Slot.of(spec.shape), storage_shape=Slot.of(storage_shape))
        return TensorGeometry(PortName(spec.name), Slot.of(spec.dtype), Slot.of(spec.shape), layout=Slot.of(layout))

    dispatch_ports = replace(dispatch_ports, tensor_outputs=tuple(geometry(spec) for spec in dispatch_outputs))
    logical_rows = math.ceil(backward.source_tokens.value)
    physical_rows = max(logical_rows, math.ceil(forward.source_tokens.value))
    combine_logical_shape = (logical_rows, width)
    combine_physical_shape = (physical_rows, width)

    def bind(node: LogicalOpNode, phase: Mc2RoutingDeclaration, kernel: str, *, forward_phase: bool) -> LogicalOpNode:
        implementation = "arch35_fullmesh_unquantized_rows"
        if forward_phase and quant != "none":
            implementation = "arch35_fullmesh_mx32_bf16_e4m3" if quant == "mx" else "arch35_fullmesh_per_token_int8"
        effects = ("moe_dispatch",) if forward_phase else (
            "moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute",
        )
        return replace(
            node, semantic_kind="mc2_protocol", source_boundary="kernel",
            sharding=replace(
                node.sharding, group_axis=Slot.of(AxisName("ep")), comm_axis=Slot.of(AxisName("ep")),
                comm_group_size=Slot.of(ep), steps=Slot.of(max(0, ep - 1)),
                ep_rank=Slot.of(ep_rank) if ep_rank is not None else EMPTY_SLOT,
                traffic_model=phase.payload_basis, transpose_of_source_assignments=Slot.of(not forward_phase),
                local_tp_degree=Slot.of(source_partitions),
                reverse_of_collective=EMPTY_SLOT, reverse_of_collective_parts=(),
            ),
            execution=replace(
                node.execution,
                transport=Slot.of(replace(node.execution.transport.value_or(TransportExecutionDeclaration()),
                                          mc2_phase=Slot.of(phase))),
                lowering=replace(
                    node.execution.lowering, native_kind=Slot.of(SymbolName(kernel)),
                    implementation=Slot.of(implementation), invocation_class=Slot.of("vector"),
                    source=Slot.of(DeclarationSource(
                        kernel, repository=SOURCE["repository"], revision=SOURCE["revision"],
                        sha256=SOURCE["dispatch_sha256" if forward_phase else "combine_sha256"],
                    )),
                ),
                moe=replace(
                    node.execution.moe,
                    moe_init_routing=Slot.of(absorbed) if forward_phase and absorbed is not None else EMPTY_SLOT,
                    moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(f"arch35_fullmesh_{quant}" if forward_phase else "arch35_fullmesh")),
                ),
                fusion=replace(node.execution.fusion, semantic_effects=effects),
            ),
        )

    absorbed_ids = {pack.op_id}
    if pack_quant is not None:
        absorbed_ids.add(pack_quant.op_id)
    dispatch_extra_deps = tuple(dep for dep in dispatch.data_deps if dep not in absorbed_ids)
    dispatch_in_dt = parse_dtype_code(dtype)
    topk = forward.top_k.value
    ids_binding = tuple(
        PortBindingRecord(NodeId(producer), PortName(port))
        for idx, producer, port in pack.input_producers if idx == 1
    )
    dispatch_ports = replace(dispatch_ports, input_bindings=Slot.of(ids_binding) if ids_binding else EMPTY_SLOT)
    dispatch_inputs = (
        TensorSpec("x", (dispatch_rows, width), dispatch_in_dt, round(dispatch_rows * width * dtype_bytes(dtype))),
        TensorSpec("expert_ids", (dispatch_rows, topk), DTypeCode.INT32, dispatch_rows * topk * 4),
    )
    dispatch_node = replace(
        bind(dispatch, forward, "MoeDistributeDispatchV3", forward_phase=True),
        data_deps=tuple(dict.fromkeys(pack.data_deps + dispatch_extra_deps, False)),
        input_producers=(),
        logical_inputs=dispatch_inputs,
        logical_outputs=dispatch_outputs, ports=dispatch_ports, quant=dispatch_quant,
    )
    dispatch_node = replace(
        dispatch_node, execution=replace(dispatch_node.execution, moe=replace(
            dispatch_node.execution.moe,
            moe_route=Slot.of(replace(dispatch.execution.moe.moe_route.value_or(MoeTransportGeometry()),
                                      logical_rows=Slot.of(dispatch_rows), physical_rows=Slot.of(capacity),
                                      top_k=forward.top_k, width=forward.width)),
        )),
    )
    weight_deps = tuple(d for d in unpack.data_deps if d not in {pack.op_id, combine.op_id})
    final_deps = (dispatch.op_id, *(record.producer.value for record in ids_binding), *weight_deps)
    bound_combine = bind(combine, backward, "MoeDistributeCombineV3", forward_phase=False)
    combine_deps = tuple(dict.fromkeys(combine.data_deps + final_deps, False))
    dtype_code = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        layer_idx=bound_combine.layer_idx, role=bound_combine.role,
        stage=bound_combine.stage, requests=bound_combine.requests,
    )
    combine_src = builder.input(
        "x", (rows, width), dtype_code,
        producer=NodeId(combine_deps[0]) if combine_deps else None,
    )
    builder.moe_transport(
        combine_src, kind="mc2_protocol", axis="ep", world_size=ep, stage="combine",
        output_rows=Slot.of(logical_rows), capacity_rows=Slot.of(physical_rows),
        output_dtype=Slot.of(dtype_code), name=unpack.op_id,
        stream=bound_combine.stream, capture=bound_combine.capture,
    )
    (emitted_combine,) = builder.emit_logical_nodes(stage=bound_combine.stage, requests=bound_combine.requests)
    metadata = tuple(PortBindingRecord(NodeId(dispatch.op_id), PortName(name)) for name in (
        "assist_info_for_combine", "ep_recv_counts", "expand_scales",
    ))
    weights = tuple(PortBindingRecord(NodeId(producer), PortName("weights")) for producer in weight_deps)
    combine_ports = replace(
        combine.ports, input_bindings=Slot.of((*ids_binding, *weights, *metadata)),
        output_layout=Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(combine_logical_shape), storage_shape=Slot.of(combine_physical_shape),
        )),
        tensor_inputs=combine.ports.tensor_inputs or emitted_combine.ports.tensor_inputs,
    )
    combine_node = replace(
        emitted_combine,
        data_deps=combine_deps, source_boundary="kernel",
        logical_outputs=(emitted_combine.logical_outputs[0], *bound_combine.logical_outputs[1:]),
        sharding=bound_combine.sharding, execution=bound_combine.execution,
        quant=replace(
            combine.quant,
            source_dtype=Slot.of(dtype_code),
            input_format=Slot.of(op_enums.parse_numeric_format(dtype)),
            input_dtype=Slot.of(dtype_code),
            output_format=Slot.of(op_enums.parse_numeric_format(dtype)),
            output_dtype=Slot.of(dtype_code),
        ),
        ports=combine_ports, provenance=bound_combine.provenance,
    )
    return dispatch_node, combine_node


def _replace_protocol_nodes_logical(
    nodes: Sequence[LogicalOpNode], by_id: Mapping[str, LogicalOpNode],
    pack: LogicalOpNode, dispatch: LogicalOpNode, combine: LogicalOpNode, unpack: LogicalOpNode,
    pack_quant: LogicalOpNode | None, dispatch_node: LogicalOpNode, combine_node: LogicalOpNode,
    received_quant: LogicalOpNode | None,
) -> tuple[LogicalOpNode, ...]:
    redirect = {pack.op_id: dispatch.op_id, combine.op_id: unpack.op_id}
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id == dispatch.op_id:
            result.append(dispatch_node)
            if received_quant is not None:
                result.append(received_quant)
            continue
        if node.op_id == unpack.op_id:
            result.append(combine_node)
            continue
        if (node.op_id in {pack.op_id, combine.op_id}
                or (pack_quant is not None and node.op_id == pack_quant.op_id)):
            continue
        current = by_id[node.op_id]
        deps = tuple(redirect.get(d) or d for d in current.data_deps)
        if deps != current.data_deps:
            prods = tuple((idx, redirect.get(p) or p, port) for idx, p, port in current.input_producers)
            current = replace(current, data_deps=deps, input_producers=prods)
        result.append(current)
    return tuple(result)
