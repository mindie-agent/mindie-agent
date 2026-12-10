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
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MoeTransportGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.moe_transport_builders import _MaskedSourceTraffic
from mindie_agent.sim.prediction.operators.mc2.leaf import (
    SOURCE,
    RowLayout,
    combine_layout,
    dispatch_layout,
    mx32_work,
)
from mindie_agent.sim.prediction.sharding.routing import ExplicitTokenRouting, SourceForceEplb
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec, operator_choice

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

    class _ExactSourceRouting(Protocol):
        @property
        def peer_assignments(self) -> tuple[tuple[int, ...], ...]: ...

        @property
        def representative_rank(self) -> int: ...

_SourceRouting = ExplicitTokenRouting | SourceForceEplb | _MaskedSourceTraffic
_DispatchQuant = Literal["none", "mx", "per_token_int8"]


class _FullmeshSelection(TypedDict, total=False):
    dispatch_quant: str
    global_bs: int | None
    enable_group_send: bool | None
    selection: str
    chunk_bytes: int | None
    hop_startup_us: float | None
    receive_capacity_bytes_per_peer: int | None

RECIPE = "arch35_fullmesh_resource_phase"
NO_ASSIGNMENTS = 0
MX_DISPATCH_GROUP = 32
SCALE_BYTES_MATCH_TOL = 1e-9

def _absorbed_quant_mode(routing: MoeTransportGeometry, payload: str, scale_format: str) -> _DispatchQuant:
    """Dispatch payload mode declared by one absorbed init-routing pack."""
    payload = payload or routing.route_dtype.text_or("")
    if payload in {"fp8_e4m3", "fp8_e5m2"} and scale_format in {"fp8_e8m0", "e8m0"}:
        return "mx"
    if payload == "int8":
        return "per_token_int8"
    raise ModelingError("mc2_init_routing_absorption_requires_mx_or_per_token_int8_payload")


def _received_quantizer(
    pack_quant: OpSpec, gate: OpSpec, dispatch_id: str, rows: float, width: int,
) -> tuple[OpSpec, OpSpec]:
    """Keep receiver conversion when native dispatch publishes float rows."""
    from mindie_agent.sim.catalog.ops import vector_op

    source_rows = pack_quant.execution.token_work.source_rows.value_or(0)
    if source_rows <= NO_ASSIGNMENTS:
        raise ModelingError("mc2_pack_quantizer_requires_source_rows")
    scale = float(rows) / source_rows
    quant = pack_quant.quant
    _, *scale_tail = quant.activation_scale_shape.value
    quant = replace(
        quant, activation_scale_shape=Slot.of((math.ceil(rows), *scale_tail)),
        activation_scale_bytes=Slot.of(quant.activation_scale_bytes.value_or(0.0) * scale),
        quantization_scope=Slot.of("moe_received_expert_input"),
    )
    quantizer = vector_op(
        op_id=dispatch_id + ".received_quantize", deps=(dispatch_id,),
        stage=pack_quant.stage, layer=pack_quant.layer,
        requests=pack_quant.requests, phase=pack_quant.phase,
        family=pack_quant.family, recipe=pack_quant.recipe,
        dtype=pack_quant.dtype,
        elements=math.ceil(rows) * width, ops_per_element=NO_ASSIGNMENTS,
        vector_ops_override=Slot.of(pack_quant.vector_ops * scale),
        read_bytes_override=Slot.of(pack_quant.mte2_bytes * scale),
        write_bytes_override=Slot.of(pack_quant.mte3_bytes * scale),
        shape=Slot.of((math.ceil(rows), width)), returns=pack_quant.returns,
        quant_contract=quant,
        execution=replace(pack_quant.execution, token_work=replace(
            pack_quant.execution.token_work, source_rows=Slot.of(rows),
        )),
    )
    if (gate.quant.activation_format.value.value if gate.quant.activation_format.present else "") != quant.output_format.text_or(""):
        raise ModelingError("mc2_received_quantizer_format_mismatch")
    gate = _bind_activation_producer(gate, quantizer.op_id)
    return quantizer, replace(
        gate, deps=tuple(quantizer.op_id if dep == dispatch_id else dep for dep in gate.deps),
    )


def _bind_activation_producer(op: OpSpec, producer: str) -> OpSpec:
    producer_id = Slot.of(NodeId(producer))
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    return replace(
        op, ports=replace(op.ports, activation_producer=producer_id, payload_producer=producer_id),
        execution=replace(op.execution, operands=Slot.of(replace(
            operands, activation_scale_producer=producer_id,
        ))),
    )


def lower_fullmesh(
    ops: Sequence[OpSpec], *, selected: _FullmeshSelection, runtime: Software,
    prefix: str, tokens: int, top_k: int, width: int, experts: int, ep: int,
    source_partitions: int, received_assignments: float, dtype: str,
    source_routing: _SourceRouting | None = None, valid_tokens: float | None = None,
    source_rows_by_replica: Sequence[int] | None = None,
    destination_rows_by_rank: Sequence[int] | None = None,
) -> list[OpSpec]:
    if (source_partitions < 1 or ep < 2 or dtype not in {"bf16", "fp16"}
            or runtime.moe_recipe != "alltoall"):
        raise ModelingError("mc2_fullmesh_requires_unpartitioned_float_rows_and_ep_alltoall")
    if runtime.kernels.get("moe_transport"):
        raise ModelingError("mc2_fullmesh_cannot_duplicate_separate_quantized_transport")
    by_id = {op.op_id: op for op in ops}
    pack, dispatch, combine, unpack = (by_id[prefix + suffix]
                                      for suffix in (".pack", ".dispatch", ".combine", ".unpack"))
    pack_quant = by_id.get(prefix + ".pack.quantize")
    if pack_quant is not None and (
            pack_quant.plan_required
            or pack_quant.deps != (pack.op_id,)
            or pack_quant.quant.quantization_scope.text_or("")
            != "moe_dispatch_expert_input"
            or any(pack_quant.op_id in item.deps and item.op_id != dispatch.op_id
                   for item in ops)):
        raise ModelingError("mc2_cannot_absorb_external_pack_quantizer")
    # TPxDP without an explicit slice still publishes one source rank's rows.
    valid_source_tokens: float
    if source_routing is not None:
        routing_tokens: float = source_routing.valid_local_tokens
        valid_source_tokens = routing_tokens
    elif valid_tokens is not None:
        # The caller's actual logical rows, not a physical padding count.
        valid_source_tokens = valid_tokens
    else:
        valid_source_tokens = tokens
    if source_partitions > 1:
        tokens = math.ceil(tokens / source_partitions)
        if source_routing is None:
            valid_source_tokens = (valid_tokens / source_partitions
                                   if valid_tokens is not None else tokens)
    send = valid_source_tokens * top_k
    quant, absorbed = _dispatch_quant_mode(selected, pack, pack_quant, by_id, prefix, dispatch, width)
    received_quant = None
    if pack_quant is not None and quant == "none" and received_assignments:
        gate = by_id.get(prefix + ".expert_up")
        if gate is None or gate.deps != (dispatch.op_id,):
            raise ModelingError("mc2_received_quantizer_requires_direct_expert")
        received_quant, by_id[gate.op_id] = _received_quantizer(
            pack_quant, gate, dispatch.op_id, received_assignments, width)
    payload_dtype = {"mx": "fp8_e4m3", "per_token_int8": "int8"}.get(quant, dtype)
    quant_mode = "per_token" if quant == "per_token_int8" else quant
    layouts = (dispatch_layout(width, input_dtype=dtype, payload_dtype=payload_dtype,
                               quant_mode=quant_mode),
               combine_layout(width, dtype=dtype))
    if quant in {"mx", "per_token_int8"}:
        _bind_quantized_expert_input(
            by_id, prefix, dispatch, received_assignments, width, dtype,
            quant, payload_dtype, layouts,
        )
    ep_rank = _resolve_lowered_ep_rank(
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
        global_bs=declared_global_bs, enable_group_send=declared_group_send,
    )
    dispatch_op, combine_op = _native_dispatch_combine(
        pack, dispatch, combine, unpack, dtype, width, ep, selected,
        quant, payload_dtype, layouts, received_assignments, absorbed, forward, backward,
        source_partitions,
        pack_quant=pack_quant, ep_rank=ep_rank,
    )
    return _replace_protocol_ops(
        ops, by_id, pack, dispatch, combine, unpack, pack_quant,
        dispatch_op, combine_op, received_quant,
    )


def _dispatch_quant_mode(
    selected: _FullmeshSelection, pack: OpSpec, pack_quant: OpSpec | None,
    by_id: Mapping[str, OpSpec], prefix: str, dispatch: OpSpec, width: int,
) -> tuple[_DispatchQuant, MoeTransportGeometry | None]:
    requested = selected.get("dispatch_quant", "none")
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
        if (gate_cand is not None and gate_cand.deps == (dispatch.op_id,)
                and gate_cand.local_shape[-1] == width):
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


def _bind_quantized_expert_input(
    by_id: dict[str, OpSpec], prefix: str, dispatch: OpSpec, received_assignments: float,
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
        # This dispatch owns exactly this consumer's input representation.
        # A transport selection cannot suppress an unrelated conversion.
        direct = (gate.deps == (dispatch.op_id,) and gate.local_shape[-1] == width
                  and (fields.activation_format.value.value if fields.activation_format.present else "") == payload_dtype)
        if quant == "mx":
            matched = (fields.activation_group_size.value_or(0) == MX_DISPATCH_GROUP
                       and fields.activation_scale_format.text_or("") == "fp8_e8m0"
                       and fields.activation_scale_shape.value_or(())[1:] == (width // (2 * MX_DISPATCH_GROUP), 2))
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
                float(scale_bytes),
                expected_scale_bytes,
                rel_tol=SCALE_BYTES_MATCH_TOL,
                abs_tol=SCALE_BYTES_MATCH_TOL,
            )
        )
        if not direct or not matched or not scale_bytes_ok:
            raise ModelingError(f"mc2_{quant}_expert_input_requires_{requirement}_producer")
        # The fused dispatch owns the absorbed init-routing quantization,
        # so it publishes both the quantized payload and its scales.
        gate = _bind_activation_producer(gate, dispatch.op_id)
        by_id[gate.op_id] = gate.with_execution(replace(
            gate.execution, moe=replace(
                gate.execution.moe,
                moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind("arch35_fullmesh_mx32" if quant == "mx" else "arch35_fullmesh_per_token_int8")),
            ),
        ))
    down = by_id.get(prefix + ".expert_down")
    if down is not None and down.quant.output_format.text_or("") != dtype:
        raise ModelingError("mc2_quantized_combine_requires_declared_float_expert_return")


def _exact_source_routing(source_routing: _SourceRouting | None) -> _ExactSourceRouting | None:
    if isinstance(source_routing, (ExplicitTokenRouting, SourceForceEplb)):
        return source_routing
    return None


def _resolve_lowered_ep_rank(
    pack: OpSpec, dispatch: OpSpec, unpack: OpSpec, expert_up: OpSpec | None,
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
    flag = declared_field(runtime.metadata, "enable_group_send")
    if flag.present:
        return bool(flag.value)
    return None


def _routing_contracts(
    source_routing: _SourceRouting | None, source_rows_by_replica: Sequence[int] | None,
    destination_rows_by_rank: Sequence[int] | None, ep: int, width: int, dtype: str,
    tokens: int, valid_source_tokens: float, top_k: int, experts: int,
    quant: _DispatchQuant, payload_dtype: str, layouts: tuple[RowLayout, RowLayout],
    send: float, received_assignments: float, *, global_bs: int | None = None,
    enable_group_send: bool | None = None,
) -> tuple[Mc2RoutingDeclaration, Mc2RoutingDeclaration]:
    # An exact source force-EPLB ledger is a whole routed-row matrix.  It is
    # never synthesized from a statistical destination expectation.
    exact_routing = _exact_source_routing(source_routing)
    masked_routing = source_routing if isinstance(source_routing, _MaskedSourceTraffic) else None
    if exact_routing is not None:
        peer_matrix = exact_routing.peer_assignments
        route_rank = exact_routing.representative_rank
    else:
        peer_matrix = None
        route_rank = 0
    payload_basis = source_routing.basis if source_routing is not None else "uniform_peer_payload"
    # A complete TP1 DP cohort exposes one declared logical source row count
    # per EP rank.  Use that declared policy to build the SAME expected
    # assignment matrix for dispatch and its transpose for combine.  For a
    # wider TP group the vector is DP-scoped, not EP-scoped, and is ignored.
    global_source_rows = None
    if (peer_matrix is None and source_routing is None
            and source_rows_by_replica is not None
            and len(source_rows_by_replica) == ep):
        global_source_rows = tuple(
            max(0, int(value)) for value in source_rows_by_replica)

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
            payload_dtype=Slot.of(op_enums.parse_numeric_format(payload_dtype)) if kind == "dispatch" else EMPTY_SLOT,
            global_bs=Slot.of(global_bs) if global_bs is not None else EMPTY_SLOT,
            enable_group_send=Slot.of(enable_group_send) if enable_group_send is not None else EMPTY_SLOT,
            route_reverse=Slot.of(kind == "combine"),
        )
        layout = layouts[0] if kind == "dispatch" else layouts[1]
        if peer_matrix is not None:
            # One representation: the shared source->destination forward
            # matrix. route_reverse=True below is the combine transpose.
            routing = replace(routing, route_matrix=peer_matrix, route_rank=Slot.of(route_rank))
        elif masked_routing is not None:
            # Declared statistical destination policy: expected directed bytes,
            # never integer frame counts presented as observed peer traffic.
            expected_matrix: tuple[tuple[float, ...], ...] = masked_routing.payload_matrix(
                layout.packet_bytes, reverse=kind == "combine")
            routing = replace(routing, route_matrix_bytes=expected_matrix,
                              source_token_mask=Slot.of(tuple(masked_routing.partition.valid_per_rank)))
        elif global_source_rows is not None:
            # A source-blind two-way expectation conditional on the SAME
            # source and destination marginals used by F3:
            #   E[N_ij | s,d] = s_i * d_j / sum(s).
            # The matrix includes the local diagonal; native transport still
            # omits the local wire.  K3's all-one destination marginal keeps
            # the signed 31 off-diagonal assignments; DS's 12 occupied and 4
            # empty F3 ranks give .5 per occupied edge instead of .75*16.
            source_values = tuple(float(rows * top_k)
                                  for rows in global_source_rows)
            total_source = sum(source_values)
            if (destination_rows_by_rank is not None
                    and len(destination_rows_by_rank) == ep):
                destination_values = tuple(
                    float(max(0, int(value)))
                    for value in destination_rows_by_rank)
            else:
                destination_values = (
                    (total_source / float(ep),) * ep
                    if total_source > 0 else (0.0,) * ep)
            matrix = []
            for source in range(ep):
                row = []
                for destination in range(ep):
                    # Dispatch is [original source, expert destination].
                    # Combine is its transpose: [expert source, original
                    # destination], re-framed at the combine packet width.
                    s_value = (source_values[destination]
                               if kind == "combine" else source_values[source])
                    d_value = (destination_values[source]
                               if kind == "combine"
                               else destination_values[destination])
                    expected = (s_value * d_value / total_source
                                if total_source > 0 else 0.0)
                    row.append(expected * float(layout.packet_bytes))
                matrix.append(tuple(row))
            routing = replace(
                routing, route_matrix_bytes=tuple(matrix),
                moe_expected_pairing=Slot.of(op_enums.parse_moe_expected_pairing("conditional_source_destination_marginals"
                                             if destination_rows_by_rank is not None else "conditional_uniform_destination")),
            )
        else:
            routing = replace(routing, uniform_payload_bytes=Slot.of(float(incoming * layout.packet_bytes)))
        return routing

    return raw_contract("dispatch", send, received_assignments), raw_contract("combine", received_assignments, send)


def _native_dispatch_combine(
    pack: OpSpec, dispatch: OpSpec, combine: OpSpec, unpack: OpSpec, dtype: str,
    width: int, ep: int, selected: _FullmeshSelection, quant: _DispatchQuant,
    payload_dtype: str, layouts: tuple[RowLayout, RowLayout], received_assignments: float,
    absorbed: MoeTransportGeometry | None, forward: Mc2RoutingDeclaration, backward: Mc2RoutingDeclaration,
    source_partitions: int, *, pack_quant: OpSpec | None = None, ep_rank: int | None = None,
) -> tuple[OpSpec, OpSpec]:
    dispatch_returns = tuple(name for name in dispatch.returns if name != "activation_scales")
    rows = math.ceil(received_assignments)
    dispatch_dims = (rows, width)
    view = dispatch.ports.native_tensor_view
    dispatch_ports = replace(
        dispatch.ports,
        output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(dispatch_dims))),
        native_tensor_view=Slot.of(replace(view.value, dtype=Slot.of(DTypeCode(payload_dtype))))
        if view.present else EMPTY_SLOT,
    )
    dispatch_quant = replace(
        dispatch.quant, output_format=Slot.of(op_enums.parse_numeric_format(payload_dtype)),
        output_dtype=Slot.of(DTypeCode(payload_dtype)), payload_dtype=Slot.of(DTypeCode(payload_dtype)),
        dispatch_dtype=Slot.of(DTypeCode(payload_dtype)),
        activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
        activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
    )
    if quant != "none":
        scale_format: op_enums.ScaleFormat
        match quant:
            case "mx":
                scale_format = "fp8_e8m0"
            case "per_token_int8":
                scale_format = "fp32"
        dispatch_quant = replace(
            dispatch_quant,
            activation_group_size=Slot.of(MX_DISPATCH_GROUP if quant == "mx" else width),
            activation_scale_format=Slot.of(scale_format),
            activation_scale_shape=Slot.of((rows, width // (2 * MX_DISPATCH_GROUP), 2) if quant == "mx" else (rows,)),
            activation_scale_bytes=Slot.of(received_assignments * layouts[0].scale_bytes),
        )
        dispatch_returns = tuple(dict.fromkeys((*dispatch_returns, "activation_scales"), False))
    logical_rows = math.ceil(backward.source_tokens.value)
    physical_rows = max(logical_rows, math.ceil(forward.source_tokens.value))
    combine_logical_shape = (logical_rows, width)
    combine_physical_shape = (physical_rows, width)

    def bind(op: OpSpec, phase: Mc2RoutingDeclaration, kernel: str, *, forward_phase: bool) -> OpSpec:
        implementation = "arch35_fullmesh_unquantized_rows"
        if forward_phase and quant != "none":
            implementation = "arch35_fullmesh_mx32_bf16_e4m3" if quant == "mx" else "arch35_fullmesh_per_token_int8"
        effects = ("moe_dispatch",) if forward_phase else (
            "moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute",
        )
        return replace(
            op, dtype=dtype, family="mc2_protocol", recipe=RECIPE, source_boundary="kernel",
            sharding=replace(
                op.sharding, group_axis=Slot.of(AxisName("ep")), comm_axis=Slot.of(AxisName("ep")),
                comm_group_size=Slot.of(ep), steps=Slot.of(max(0, ep - 1)),
                ep_rank=Slot.of(ep_rank) if ep_rank is not None else EMPTY_SLOT,
                traffic_model=phase.payload_basis, transpose_of_source_assignments=Slot.of(not forward_phase),
                local_tp_degree=Slot.of(source_partitions),
                reverse_of_collective=EMPTY_SLOT, reverse_of_collective_parts=(),
            ),
            execution=replace(
                op.execution,
                transport=Slot.of(replace(op.execution.transport.value_or(TransportExecutionDeclaration()),
                                          mc2_phase=Slot.of(phase))),
                lowering=replace(
                    op.execution.lowering, native_kind=Slot.of(SymbolName(kernel)),
                    implementation=Slot.of(implementation), invocation_class=Slot.of("vector"),
                    source=Slot.of(DeclarationSource(
                        kernel, repository=SOURCE["repository"], revision=SOURCE["revision"],
                        sha256=SOURCE["dispatch_sha256" if forward_phase else "combine_sha256"],
                    )),
                ),
                moe=replace(
                    op.execution.moe,
                    moe_init_routing=Slot.of(absorbed) if forward_phase and absorbed is not None else EMPTY_SLOT,
                    moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(f"arch35_fullmesh_{quant}" if forward_phase else "arch35_fullmesh")),
                ),
                fusion=replace(op.execution.fusion, semantic_effects=effects),
            ),
        )

    absorbed_ids = {pack.op_id}
    if pack_quant is not None:
        absorbed_ids.add(pack_quant.op_id)
    dispatch_extra_deps = tuple(dep for dep in dispatch.deps if dep not in absorbed_ids)
    dispatch_op = replace(
        bind(dispatch, forward, "MoeDistributeDispatchV3", forward_phase=True),
        deps=tuple(dict.fromkeys(pack.deps + dispatch_extra_deps, False)),
        returns=dispatch_returns, ports=dispatch_ports, quant=dispatch_quant,
    )
    final_deps = (dispatch.op_id,) + tuple(d for d in unpack.deps if d not in {pack.op_id, combine.op_id})
    bound_combine = bind(combine, backward, "MoeDistributeCombineV3", forward_phase=False)
    combine_ports = replace(
        combine.ports,
        output_layout=Slot.of(
            TensorLayoutDeclaration(
                shape=Slot.of(combine_logical_shape),
                storage_shape=Slot.of(combine_physical_shape),
            ),
        ),
    )
    combine_op = replace(
        bound_combine,
        op_id=unpack.op_id, deps=tuple(dict.fromkeys(combine.deps + final_deps, False)),
        local_shape=combine_logical_shape, semantic_shape=combine_logical_shape,
        padded_shape=combine_physical_shape, launch_shape=combine_physical_shape,
        quant=replace(combine.quant, output_format=Slot.of(op_enums.parse_numeric_format(dtype))),
        ports=combine_ports,
    )
    return dispatch_op, combine_op


def _replace_protocol_ops(
    ops: Sequence[OpSpec], by_id: Mapping[str, OpSpec], pack: OpSpec, dispatch: OpSpec,
    combine: OpSpec, unpack: OpSpec, pack_quant: OpSpec | None,
    dispatch_op: OpSpec, combine_op: OpSpec, received_quant: OpSpec | None,
) -> list[OpSpec]:
    # One native call replaces its semantic phase operators; the original
    # pack/dispatch/combine/unpack aliases remain connected through the entry
    # and exit ids, never through duplicated scheduling.
    redirect = {pack.op_id: dispatch.op_id, combine.op_id: unpack.op_id}
    result = []
    for op in ops:
        if op.op_id == dispatch.op_id:
            result.append(dispatch_op)
            if received_quant is not None:
                result.append(received_quant)
            continue
        if op.op_id == unpack.op_id:
            result.append(combine_op)
            continue
        if (op.op_id in {pack.op_id, combine.op_id}
                or (pack_quant is not None and op.op_id == pack_quant.op_id)):
            continue
        current = by_id[op.op_id]
        deps = tuple(redirect.get(dependency, dependency)
                     for dependency in current.deps)
        if deps != current.deps:
            current = replace(current, deps=deps)
        result.append(current)
    return result
