# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build Arch22 MC2 calls with explicit output geometry and directed routing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, NodeId, PortName, SymbolName
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import MatmulParams, infer_outputs
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec

    class _SourceRouting(Protocol):
        @property
        def valid_local_tokens(self) -> int: ...

        def payload_matrix(self, row_bytes: float, *, reverse: bool = False) -> tuple[tuple[float, ...], ...]: ...


    class _NativeBuilder(Protocol):
        def __call__(
            self, kind: Literal["dispatch", "combine"], original: OpSpec, entry_id: str, exit_id: str,
            deps: tuple[str, ...], final_deps: tuple[str, ...],
        ) -> tuple[OpSpec, ...]: ...


LOCAL = "arch22_v2_caller_local"
NETWORK = "arch22_v2_declared_peer_channel"

_FP32_BYTES = 4
_INT32_BYTES = 4
_INT64_BYTES = 8
_ASSIST_INFO_COLUMNS = 3
_ASSIST_INFO_BYTES = _ASSIST_INFO_COLUMNS * _INT32_BYTES
_ASSIST_INFO_CAPACITY_STRIDE = 128
_ROW_QUANT_OPS_PER_ELEM = 7
_COMBINE_OPS_PER_ELEM = 3

_REPOSITORY = "cann/ops-transformer"
_REVISION = "a3925fd49cd256ad478d2faf983bf2961b8ae2c8"
_DISPATCH_SOURCE = DeclarationSource(
    "MoeDistributeDispatchV2", repository=_REPOSITORY, revision=_REVISION,
    path="mc2/moe_distribute_dispatch_v2/op_kernel/arch22/moe_distribute_dispatch_v2_a3.cpp",
    sha256="4b0ee2ecdb545444436caca4f4750e837f00fd8e841f96dc3822e11e4c09f4d7",
)
_COMBINE_SOURCE = DeclarationSource(
    "MoeDistributeCombineV2", repository=_REPOSITORY, revision=_REVISION,
    path="mc2/moe_distribute_combine_v2/op_kernel/arch22/moe_distribute_combine_v2_a3.cpp",
    sha256="d2c94c3be1da9568aaccc81c70fedc88ce398628aa323eca56a3d1470aa8cf59",
)


def receive_capacity(global_bs: int, tokens: int, ep: int, experts: int, top_k: int) -> int:
    """Return the expanded tensor extent from the DispatchV2 InferShape."""
    return (global_bs or tokens * ep) * min(experts // ep, top_k)


def _typed_expert(gate: OpSpec, dispatch_id: str, width: int, rows: float, capacity: int) -> OpSpec:
    quant = gate.quant
    if (gate.deps != (dispatch_id,) or gate.local_shape[-1] != width
            or quant.activation_format != Slot.of(DTypeCode.INT8)
            or quant.activation_group_size != Slot.of(width)
            or quant.activation_scale_format != Slot.of("fp32")
            or quant.activation_scale_shape != Slot.of((math.ceil(rows),))
            or quant.activation_scale_bytes != Slot.of(rows * _FP32_BYTES)):
        raise ModelingError("arch22_v2_expert_requires_direct_INT8_FP32_row_scale_consumer")
    producer = Slot.of(NodeId(dispatch_id))
    execution = gate.execution
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    in_val = TensorValue(dispatch_id, DTypeCode.INT8, TensorLayout.contiguous((capacity, width)))
    (inferred_out,) = infer_outputs(
        (in_val,),
        MatmulParams(
            (gate.local_shape[1], width),
            output_dtype=Slot.of(parse_dtype_code(gate.quant.output_format.text_or(gate.dtype))),
        ),
    )
    input_capacity = Slot.of(in_val.layout.shape)
    output_capacity = Slot.of(inferred_out.shape)
    return replace(
        gate,
        ports=replace(
            gate.ports, activation_producer=producer, payload_producer=producer,
            output_layout=Slot.of(TensorLayoutDeclaration(shape=output_capacity)),
        ),
        execution=replace(
            execution, moe=replace(execution.moe, moe_transport_kind=Slot.of("arch22_v2_per_token_int8")),
            matrix=Slot.of(replace(
                matrix, matrix_input_capacity_shape=input_capacity,
                matrix_output_capacity_shape=output_capacity,
            )),
            operands=Slot.of(replace(
                execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=producer,
            )),
        ),
    )


def lower_v2(
    ops: Sequence[OpSpec], *, selected: Mapping[str, int], runtime: Software,
    prefix: str, tokens: int, top_k: int, width: int, experts: int, ep: int,
    source_partitions: int, received_assignments: float, dtype: str,
    source_routing: _SourceRouting | None = None, valid_tokens: float | None = None,
) -> list[OpSpec]:
    if (source_partitions < 1 or ep < 2 or experts % ep or dtype not in {"bf16", "fp16"}
            or runtime.moe_recipe != "alltoall"):
        raise ModelingError("arch22_v2_requires_float_rows_and_unpartitioned_ep_alltoall")
    if runtime.kernels.get("moe_transport"):
        raise ModelingError("arch22_v2_cannot_duplicate_separate_transport_quantizer")
    by_id = {op.op_id: op for op in ops}
    pack, dispatch, combine, unpack = (by_id[prefix + suffix]
        for suffix in (".pack", ".dispatch", ".combine", ".unpack"))
    pack_quant = by_id.get(prefix + ".pack.quantize")
    if pack_quant is not None:
        pack_abi = pack_quant.quant
        if (pack_quant.plan_required
                or pack_quant.deps != (pack.op_id,)
                or pack_abi.quantization_scope != Slot.of("moe_dispatch_expert_input")
                or pack_abi.output_format != Slot.of("int8")
                or pack_abi.activation_group_size != Slot.of(width)
                or pack_abi.activation_scale_format != Slot.of("fp32")
                or any(pack_quant.op_id in item.deps and item.op_id != dispatch.op_id
                       for item in ops)):
            raise ModelingError("arch22_v2_cannot_absorb_external_pack_quantizer")
    # InferShape: a = globalBsReal * min(localExpertNum, topK). Capacity is
    # neither an observed group_list nor permission to load all padded rows.
    # TPxDP without an explicit slice still publishes one source rank's rows.
    if source_partitions > 1:
        valid_source_tokens = ((tokens / source_partitions) if source_routing is None
                               else source_routing.valid_local_tokens)
        tokens = math.ceil(tokens / source_partitions)
    else:
        valid_source_tokens = tokens if source_routing is None else source_routing.valid_local_tokens
    if valid_tokens is not None:
        valid_source_tokens = valid_tokens
    global_bs = selected.get("global_bs", 0) or tokens * ep
    capacity = receive_capacity(global_bs, tokens, ep, experts, top_k)
    if received_assignments > capacity:
        raise ModelingError("arch22_v2_received_rows_exceed_capacity_declare_global_bs")
    gate, down = by_id.get(prefix + ".expert_up"), by_id.get(prefix + ".expert_down")
    quantized = gate is not None and gate.quant.activation_format == Slot.of(DTypeCode.INT8)
    if gate is not None and quantized:
        by_id[gate.op_id] = _typed_expert(gate, dispatch.op_id, width, received_assignments, capacity)
    elif gate is None and received_assignments:
        raise ModelingError("arch22_v2_requires_expert_input_consumer")
    if pack_quant is not None and not quantized:
        raise ModelingError("arch22_v2_float_dispatch_cannot_absorb_pack_quantizer")
    if down is not None:
        out_format = down.quant.output_format
        if out_format != Slot.of(dtype):
            raise ModelingError("arch22_v2_requires_float_expert_return")
    activation = by_id.get(prefix + ".expert_act")
    full_activation = activation is not None and activation.local_shape[0] == capacity
    for name in (".expert_up", ".expert_act", ".expert_down"):
        op = by_id.get(prefix + name)
        if op is not None:
            matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
            if name == ".expert_up" and quantized:
                continue
            output_width = width if name == ".expert_down" else (
                op.local_shape[1] if name == ".expert_up" else op.local_shape[-1]
            )
            input_capacity = (
                Slot.of((capacity, width)) if name == ".expert_up" else
                Slot.of((capacity, op.local_shape[-1])) if name == ".expert_down" and full_activation else
                EMPTY_SLOT
            )
            if input_capacity.present:
                in_rows, in_cols = input_capacity.value
                op_abi = op.precision_abi.value if op.precision_abi.present else None
                in_dtype = parse_dtype_code(op.quant.input_format.text_or(op_abi.input_dtype if op_abi else op.dtype))
                out_dtype_code = parse_dtype_code(
                    op.quant.output_format.text_or(op_abi.output_dtype if op_abi else op.dtype),
                )
                in_val = TensorValue("", in_dtype, TensorLayout.contiguous((in_rows, in_cols)))
                (inferred_out,) = infer_outputs(
                    (in_val,), MatmulParams((output_width, in_cols), output_dtype=Slot.of(out_dtype_code)),
                )
                op_ports = replace(
                    op.ports, output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(inferred_out.shape))),
                )
            else:
                op_ports = op.ports
            by_id[op.op_id] = replace(
                op,
                ports=op_ports,
                execution=replace(
                    op.execution, moe=replace(op.execution.moe, moe_transport_kind=Slot.of("arch22_mc2_v2")),
                    matrix=Slot.of(replace(
                        matrix, matrix_output_capacity_shape=Slot.of((capacity, output_width)),
                        matrix_input_capacity_shape=input_capacity
                        if input_capacity.present else matrix.matrix_input_capacity_shape,
                    )),
                ),
            )
    native = _make_native_protocol_builder(
        prefix, tokens, top_k, width, experts, ep, dtype, source_partitions, received_assignments, source_routing, valid_source_tokens, global_bs, capacity, pack, dispatch, combine, unpack, quantized=quantized,
    )

    absorbed_ids = {item.op_id for item in (pack, pack_quant) if item is not None}
    dispatch_extra_deps = tuple(dep for dep in dispatch.deps if dep not in absorbed_ids)
    forward = native(
        "dispatch", dispatch, pack.op_id, dispatch.op_id,
        tuple({dep: None for dep in pack.deps + dispatch_extra_deps}), (),
    )
    weights = tuple(d for d in unpack.deps if d not in {pack.op_id, combine.op_id})
    backward = native("combine", combine, combine.op_id, unpack.op_id,
                      tuple({dep: None for dep in combine.deps + (dispatch.op_id,) + weights}), ())
    replacement = {pack.op_id: forward, dispatch.op_id: (),
                   combine.op_id: backward, unpack.op_id: ()}
    if pack_quant is not None:
        replacement[pack_quant.op_id] = ()
    return [item for op in ops for item in replacement.get(op.op_id, (by_id[op.op_id],))]


def _make_native_protocol_builder(
    prefix: str, tokens: int, top_k: int, width: int, experts: int, ep: int, dtype: str,
    source_partitions: int, received_assignments: float, source_routing: _SourceRouting | None,
    valid_source_tokens: float, global_bs: int, capacity: int, pack: OpSpec,
    dispatch: OpSpec, combine: OpSpec, unpack: OpSpec, *, quantized: bool,
) -> _NativeBuilder:
    valid = valid_source_tokens
    assignments, received = valid * top_k, received_assignments
    float_bytes = int(width * dtype_bytes(dtype))
    if quantized:
        dispatch_dtype = DTypeCode.INT8.value
        scale_bytes = _FP32_BYTES
    else:
        dispatch_dtype = dtype
        scale_bytes = 0
    forward_row = int(width * dtype_bytes(dispatch_dtype)) + scale_bytes + _ASSIST_INFO_BYTES
    reverse_row = float_bytes
    def tensor(name: str, shape: tuple[int, ...], dtype: str) -> TensorGeometry:
        return TensorGeometry(PortName(name), dtype=Slot.of(DTypeCode(dtype)), shape=Slot.of(shape))

    abi_outputs: tuple[TensorGeometry, ...] = (tensor("output", (capacity, width), dispatch_dtype),)
    if quantized:
        abi_outputs += (tensor("activation_scales", (capacity,), "fp32"),)
    abi_outputs += (
        tensor("assist_info", (capacity * _ASSIST_INFO_CAPACITY_STRIDE,), "int32"),
        tensor("expert_token_nums", (experts // ep,), "int64"),
        tensor("ep_send_counts", (experts,), "int32"),
        tensor("tp_recv_counts", (1,), "int32"),
        tensor("expand_scales", (capacity,), "fp32"),
    )

    def native(
        kind: Literal["dispatch", "combine"], original: OpSpec, entry_id: str, exit_id: str,
        deps: tuple[str, ...], final_deps: tuple[str, ...],
    ) -> tuple[OpSpec, ...]:
        dispatching = kind == "dispatch"
        kernel = "MoeDistributeDispatchV2" if dispatching else "MoeDistributeCombineV2"
        rows = math.ceil(received)
        out_dims = (rows, width) if dispatching else (tokens, width)
        outputs: tuple[TensorGeometry, ...] = abi_outputs if dispatching else (tensor("output", out_dims, dtype),)
        returns = tuple(output.port.value for output in outputs[1:])
        effects = (("moe_dispatch",) if dispatching else
                   ("moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute"))
        row_bytes = forward_row if dispatching else reverse_row
        if source_routing is not None:
            payload_matrix = source_routing.payload_matrix(row_bytes, reverse=not dispatching)
        else:
            assignments_per_source = assignments if dispatching else received
            peer_bytes = assignments_per_source * row_bytes / ep
            payload_matrix = tuple(
                tuple(peer_bytes if source != destination else 0.0 for destination in range(ep))
                for source in range(ep)
            )
        count_bytes = experts * _INT32_BYTES / ep if dispatching else 0.0
        native_peer_bytes = tuple(
            tuple(payload + count_bytes if source != destination else 0.0
                  for destination, payload in enumerate(row))
            for source, row in enumerate(payload_matrix)
        )
        shape = (tokens, width)
        execution = original.execution
        transport = execution.transport.value_or(TransportExecutionDeclaration())
        route = Mc2RoutingDeclaration(
            kind=Slot.of("dispatch" if dispatching else "combine"),
            width=Slot.of(width), experts=Slot.of(experts), ep=Slot.of(ep), top_k=Slot.of(top_k),
            global_bs=Slot.of(global_bs), enable_group_send=Slot.of(False),
            input_dtype=Slot.of(op_enums.parse_numeric_format(dtype)),
            dispatch_quant=Slot.of("per_token_int8" if quantized else "none"),
            source_assignments=Slot.of(assignments), received_assignments=Slot.of(received),
            source_tokens=Slot.of(float(tokens)), valid_source_tokens=Slot.of(valid),
            route_matrix_bytes=native_peer_bytes,
        )
        execution = replace(
            execution, transport=Slot.of(replace(transport, mc2_phase=Slot.of(route))),
            lowering=replace(
                execution.lowering, native_kind=Slot.of(SymbolName(kernel)),
                native_source=Slot.of(_DISPATCH_SOURCE if dispatching else _COMBINE_SOURCE),
            ),
            fusion=replace(execution.fusion, semantic_effects=effects,
                           fusion_group_key=Slot.of(prefix + ".mc2_v2_" + kind)),
            matrix=Slot.of(replace(
                execution.matrix.value_or(MatrixExecutionDeclaration()),
                matrix_input_capacity_shape=Slot.of((tokens if dispatching else capacity, width)),
                matrix_output_capacity_shape=Slot.of((capacity, width) if dispatching else out_dims),
            )),
            token_work=replace(execution.token_work, expected_rows=Slot.of(received)),
            moe=replace(execution.moe, moe_transport_kind=Slot.of("arch22_mc2_v2")),
        )
        out_dtype = dispatch_dtype if dispatching else dtype
        quant = replace(
            original.quant, output_format=Slot.of(op_enums.parse_numeric_format(out_dtype)),
            dispatch_dtype=Slot.of(DTypeCode(out_dtype)),
        )
        if dispatching and quantized:
            quant = replace(
                quant, activation_group_size=Slot.of(width), activation_scale_format=Slot.of("fp32"),
                activation_scale_shape=Slot.of((rows,)), activation_scale_bytes=Slot.of(received * _FP32_BYTES),
            )
        elif dispatching:
            quant = replace(
                quant, activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
                activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
            )
        sharding = replace(
            original.sharding, group_axis=Slot.of(AxisName("ep")),
            comm_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(ep),
            reverse_of_collective=Slot(), reverse_of_collective_parts=(),
        )
        ports = replace(
            original.ports,
            output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_dims))),
            tensor_outputs=outputs,
        )
        if not dispatching:
            ports = replace(ports, input_bindings=Slot.of((
                *ports.input_bindings.value_or(()),
                *(PortBindingRecord(NodeId(dispatch.op_id), PortName(name))
                  for name in ("assist_info", "ep_send_counts", "expand_scales")),
            )))
        return (replace(
            original, op_id=exit_id, deps=tuple(dict.fromkeys((*deps, *final_deps), False)),
            family="mc2_protocol", recipe=LOCAL, dtype=dtype, source_boundary="kernel",
            local_shape=shape, semantic_shape=shape, padded_shape=shape, launch_shape=shape,
            returns=returns, execution=execution, quant=quant, sharding=sharding, ports=ports,
        ),)

    return native
