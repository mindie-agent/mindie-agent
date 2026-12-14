# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve MoE caller geometry and bind its expert inputs and outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING, ClassVar, Literal

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import moe_communication
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.frontend.group_list_builders import bind_local_group_list
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    AllGatherExpertCaller,
    ssa_logical_role,
)
from mindie_agent.sim.prediction.frontend.moe_communication import (
    ALLGATHER,
    FUSED_MC2,
    MC2,
    MoeCommConfig,
    MoeSelectionFeatures,
    has_runtime_moe_comm,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import allgather_input_quantization
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
    from mindie_agent.sim.prediction.frontend.moe_communication import NativeMoeProtocol
    from mindie_agent.sim.prediction.frontend.moe_transport_config import AllGatherQuantization
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.stack import StackPairs, StackValue


MC2_PARTITION_KIND = "ascend_mc2_tp_slice"
ALLTOALL_KIND = "ascend_alltoall_tp_slice"
ALLGATHER_KIND = "ascend_allgather_caller"
_EXPLICIT_ROUTING_LOWERINGS = frozenset({"route_pack", "route_unpack", "moe_init_routing"})


def _mesh_axis(raw: str) -> MeshAxisName:
    match raw:
        case (
            "world" | "external_dp" | "dp" | "pp" | "cp" | "pcp" | "dcp"
            | "tp" | "ep" | "local_tp" | "expert_tp" | "expert_dp" | "replicated" | "custom_subgroup"
        ):
            return raw
        case "etp":
            return "expert_tp"
        case _:
            raise ModelingError(f"unsupported_ssa_collective_axis:{raw}")


_UNTYPED_MOE_COMM_KEYS = frozenset({
    "moe_route", "moe_comm_policy", "is_decode_only_node", "uniform_decode_query_len",
    "is_draft_model", "draft_quant_supported", "scheduler_config", "soc_arch", "soc_version",
    "enable_mega_moe", "enable_prefill_mc2", "fused_mc2_level", "stack_extra_config",
    "max_num_seqs", "max_num_batched_tokens",
})


def _normalize_soc_arch(raw: str) -> str:
    arch = raw.strip().upper()
    if arch in {"A2", "A3", "A5"}:
        return arch
    if arch.startswith("ASCEND910B"):
        return "A2"
    if arch.startswith("ASCEND910_93"):
        return "A3"
    if arch.startswith("ASCEND950"):
        return "A5"
    return ""


def _runtime_arch_and_mode(runtime: Software) -> tuple[str, str]:
    ctx = runtime.stack_context
    arch = ""
    for candidate in (ctx.target_arch, ctx.hardware_sku, ctx.va_profile_hardware_arch):
        if candidate:
            arch = _normalize_soc_arch(candidate)
            if arch:
                break
    return arch, runtime.sharding_overrides.moe_comm_mode.strip().lower()


def declared_names(value: JsonValue | tuple[FrozenJsonValue, ...] | None) -> set[str]:
    if isinstance(value, Mapping):
        return set(value)
    if not value:
        return set()
    if isinstance(value, (list, tuple, str)):
        return {item for item in value if isinstance(item, str)}
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def select_moe_comm(
    runtime: Software | None, features: MoeSelectionFeatures | None = None, *, tokens: int,
    top_k: int, experts: int, ep: int, phase: str = "",
) -> NativeMoeProtocol | None:
    """Explicit native declaration first, otherwise the common selector.

    The ordinary path and the piecewise families consume the same
    ``MoeCommConfig`` projection of the actual deployment feature record.  No
    model name, measured trace, or local heuristic selects MC2.
    """
    if runtime is None:
        return None
    kernels = runtime.kernels or {}
    arch, declared_mode = _runtime_arch_and_mode(runtime)
    if runtime.parallel.dp > 1 and arch == "A2" and declared_mode != "alltoall":
        return None
    force = kernels.get("force_eplb_source")
    if force == {"kind": "ascend_allgather_force_eplb", "global_bs": 0}:
        return None
    explicit = moe_communication.select_native_protocol(kernels)
    if explicit is not None:
        if arch == "A3" and explicit["kind"] == moe_communication.ARCH35_PROTOCOL:
            return {"kind": "arch22_v2_caller",
                    "global_bs": explicit.get("global_bs") or 0, "arch_family": arch}
        return explicit
    config = _dynamic_moe_config(runtime, features, top_k=top_k, experts=experts, ep=ep)
    if config is None:
        return None
    chosen = config.select(max(0, int(tokens)), phase=phase)
    if chosen not in {MC2, FUSED_MC2}:
        return None
    return moe_communication.common_native_protocol(chosen, config.fused_mc2_level, config)


def _typed_moe_runtime_fields(runtime: Software) -> dict[str, StackValue]:
    """Project typed ``Software`` subrecords consumed by ``MoeCommConfig``."""
    fields: dict[str, StackValue] = {}
    ctx = runtime.stack_context
    if ctx.stack_id:
        fields["stack_id"] = ctx.stack_id
    if ctx.feature_track:
        fields["feature_track"] = ctx.feature_track
    if ctx.stack_track:
        fields["stack_track"] = ctx.stack_track
    if ctx.deployment_role:
        fields["deployment_role"] = ctx.deployment_role
    if ctx.target_arch:
        fields["arch_family"] = ctx.target_arch
    if ctx.hardware_sku:
        fields["hardware_sku"] = ctx.hardware_sku
    if ctx.raw_eager:
        fields["raw_eager"] = True
    if ctx.va_profile_present:
        va_profile: dict[str, JsonValue] = {}
        if ctx.va_profile_name:
            va_profile["name"] = ctx.va_profile_name
        if ctx.va_profile_hardware_arch:
            va_profile["hardware_arch"] = ctx.va_profile_hardware_arch
        if ctx.va_profile_sp.present:
            va_profile["sp"] = ctx.va_profile_sp.value
        fields["va_profile"] = project_json(va_profile)
    if runtime.spine_contract.present:
        spine = runtime.spine_contract.value
        if spine.stack_track == "eager":
            fields["raw_eager"] = True
        if spine.stack_track and "stack_track" not in fields:
            fields["stack_track"] = spine.stack_track
        if spine.stack_id and "stack_id" not in fields:
            fields["stack_id"] = spine.stack_id
        if spine.deployment_mode and "deployment_role" not in fields:
            fields["deployment_role"] = spine.deployment_mode
    sharding = runtime.sharding_overrides
    if sharding.moe_comm_mode:
        fields["moe_comm_mode"] = sharding.moe_comm_mode
    if sharding.moe_dynamic_comm_enabled.present:
        fields["moe_dynamic_comm_enabled"] = sharding.moe_dynamic_comm_enabled.value
    if sharding.moe_dynamic_default_max_seqs > 0:
        fields["moe_dynamic_default_max_seqs"] = sharding.moe_dynamic_default_max_seqs
    if sharding.all2all_backend:
        fields["all2all_backend"] = sharding.all2all_backend
    if sharding.sp_enabled.present:
        fields["sp"] = sharding.sp_enabled.value
    if sharding.moe_mega_moe_supported.present:
        fields["moe_mega_moe_supported"] = sharding.moe_mega_moe_supported.value
    if runtime.resolved_moe_comm.present:
        rmc = runtime.resolved_moe_comm.value
        if rmc.enable_fused_mc2:
            fields["enable_fused_mc2"] = rmc.enable_fused_mc2
        if rmc.mega_moe_supported:
            fields["moe_mega_moe_supported"] = True
    draft_tokens = runtime.speculative_input.draft_proposal_count
    if draft_tokens > 0:
        fields["draft_proposal_tokens"] = draft_tokens
    elif runtime.dspark.present:
        fields["draft_proposal_tokens"] = runtime.dspark.value.draft_len
    exec_ov = runtime.execution_overrides
    if exec_ov.kv_transfer_config.present:
        fields["kv_transfer_config"] = project_json(exec_ov.kv_transfer_config.value.to_wire_dict())
    if exec_ov.lora.present and (exec_ov.lora.value.max_loras > 0 or exec_ov.lora.value.active_loras > 0):
        fields["lora"] = True
    return fields


def _dynamic_moe_config(
    runtime: Software, features: MoeSelectionFeatures | None, *, top_k: int, experts: int, ep: int,
) -> MoeCommConfig | None:
    kernels = runtime.kernels
    if (features is None
            or _EXPLICIT_ROUTING_LOWERINGS & declared_names(kernels.get("lowerings"))
            or kernels.get("moe_transport")
            or bool({"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes")))
            or runtime.moe_recipe != "alltoall"):
        return None
    runtime_fields: dict[str, StackValue] = {}
    if runtime.spine_contract.present:
        for req_key, req_val in runtime.spine_contract.value.requested_options_dict().items():
            if req_key in _UNTYPED_MOE_COMM_KEYS:
                runtime_fields[req_key] = req_val
    runtime_fields.update(_typed_moe_runtime_fields(runtime))
    feature_declaration: dict[str, StackValue] = {field.name: field.to_wire() for field in features.declarations}
    resolved = runtime.resolved_moe_comm
    if not ((resolved.present and resolved.value.enable_fused_mc2)
            or has_runtime_moe_comm(runtime_fields) or has_runtime_moe_comm(feature_declaration)):
        return None
    merged = {**runtime_fields, **feature_declaration}
    return MoeCommConfig.from_features(
        MoeSelectionFeatures((), features.graph_buckets, features.tp, resolved),
        ep=ep, top_k=top_k, experts=experts, raw_declarations=tuple(merged.items()),
    )


def configure_moe_caller(
    runtime: Software, model: ModelSpec, plan: LayerPlan, features: FeatureConfig | None, *,
    tokens: int, global_tokens: int | None, source_rows: Sequence[int] | None,
    sequence_plan: SequenceParallelPlan | None, phase: str,
) -> tuple[Software, LocalExpertReduce | None]:
    """Resolve the prepare/finalize wrapper before routing and dispatch are emitted."""
    p = runtime.parallel
    if plan.ffn != "moe" or p.ep < 2 or runtime.moe_recipe not in {"alltoall", "allgather"}:
        return runtime, None
    if runtime.kernels.get("moe_transport"):
        return runtime, None
    arch, declared_mode = _runtime_arch_and_mode(runtime)
    kernels = dict(runtime.kernels)
    sp_active = sequence_plan is not None and sequence_plan.applies_to_moe
    force_allgather = kernels.get("force_eplb_source") == {
        "kind": "ascend_allgather_force_eplb", "global_bs": 0,
    }
    selection_rows = max(source_rows or (), default=tokens)
    sel_features = (
        MoeSelectionFeatures(
            tuple(JsonField.snapshot(key, project_json(value)) for key, value in features.declarations),
            features.graph_buckets, features.tp, runtime.resolved_moe_comm,
        )
        if features is not None else None
    )
    fallback = (_dynamic_moe_config(runtime, sel_features, top_k=plan.top_k, experts=plan.num_experts, ep=p.ep)
                if arch == "A5" and moe_communication.select_native_protocol(kernels) is None else None)
    if (runtime.moe_recipe == "allgather" or force_allgather or declared_mode == ALLGATHER
            or (fallback is not None and fallback.select(selection_rows, phase=phase) == ALLGATHER)
            or (arch == "A2" and p.dp > 1 and declared_mode != "alltoall")):
        group = p.ep if sp_active else p.dp
        max_rows = max(source_rows or (), default=tokens)
        if global_tokens is not None and not source_rows:
            max_rows = max(max_rows, (global_tokens + group - 1) // group)
        rows = max(tokens, max_rows) if group > 1 else tokens
        kernels.pop("native_moe_protocol", None)
        if group > 1:
            kernels["moe_token_partition"] = {"kind": ALLGATHER_KIND, "rows_per_rank": rows}
        caller = AllGatherExpertCaller(
            rows * group, plan.top_k, plan.num_experts, p.ep, reduce_after_join=not sp_active,
        )
        if sp_active or arch == "A2" or allgather_input_quantization(model, plan) is None:
            return replace(
                runtime, kernels=kernels, moe_recipe="allgather",
                sharding_overrides=replace(runtime.sharding_overrides, moe_dispatch_quantization="none"),
            ), caller
        return replace(runtime, kernels=kernels, moe_recipe="allgather"), caller
    if (p.tp <= 1 or sp_active or kernels.get("moe_token_partition")
            or {"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes"))):
        return runtime, None
    selected = select_moe_comm(
        runtime, sel_features, tokens=selection_rows, top_k=plan.top_k,
        experts=plan.num_experts, ep=p.ep, phase=phase,
    )
    if selected is None and (not arch or declared_mode != "alltoall" or plan.attention == "mla"):
        return runtime, None
    if selected is not None and selected.get("selected_method") == FUSED_MC2:
        # The dedicated fused caller owns its own input geometry.
        return runtime, None
    kernels["moe_token_partition"] = {
        "kind": MC2_PARTITION_KIND if selected is not None else ALLTOALL_KIND,
        "padding": "right_to_tp",
    }
    return replace(runtime, kernels=kernels), None


def bind_allgather_expert_inputs_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, caller: LocalExpertReduce, ep_owner: int,
) -> tuple[LogicalOpNode, ...]:
    """Declare the local bank, assignment capacity and routed activation planes."""
    by_id = {node.op_id: node for node in nodes}
    scales = by_id.get(prefix + ".moe_scale_gather")
    pack = by_id.get(prefix + ".pack")
    gate = by_id.get(prefix + ".expert_up")
    if pack is None or gate is None:
        return tuple(nodes)
    gate_dims = node_matrix_shape(gate) or node_primary_shape(gate)
    rows, width = gate_dims[0], gate_dims[-1]
    # token_dispatcher.py dispatches only the contiguous local expert range.
    # The allocated outputs cover T*K assignments. Only the active rows of
    # expanded_x and expanded_scale reach GMM, with the same row order.
    hidden, ids = pack.logical_inputs
    tokens, top_k = ids.shape
    if top_k != caller.top_k or not 0 <= ep_owner < caller.ep:
        raise ModelingError("allgather_expert_partition_mismatch")
    capacity = tokens * top_k
    local = caller.local_bank
    begin = ep_owner * local
    mode: Literal["none", "dynamic_int8", "dynamic_mxfp8"] = "none"
    if scales is not None:
        hidden = by_id[pack.ports.payload_producer.value.value].logical_outputs[0]
        pack, gate = _bind_gathered_scale(pack, gate, hidden, scales, rows)
    elif pack.quant.quantization_scope.text_or("") == "absorbed_dispatch_expert_input":
        # Native V3 quantizes the selected BF16/FP16 rows inside routing.
        # Activation scales are a fourth output, without a scale input.
        match pack.quant.dispatch_quant_mode.text_or(""):
            case "1":
                mode = "dynamic_int8"
            case "2" | "3":
                mode = "dynamic_mxfp8"
            case _:
                raise ModelingError("allgather_dispatch_quant_mode_unsupported")
        pack = _bind_dispatch_scale(pack, gate, rows, capacity)
    payload_dt = hidden.dtype if mode == "none" else gate.quant.activation_format.value
    payload = TensorSpec("output", (rows, width), payload_dt, round(rows * width * dtype_bytes(payload_dt)))
    indices = TensorSpec("inverse_indices", (capacity,), DTypeCode.INT32, capacity * 4)
    counts = TensorSpec("expert_tokens_count", (local,), DTypeCode.INT64, local * 8)
    outputs = (payload, indices, counts, *pack.logical_outputs[1:])

    def routed_geometry(spec: TensorSpec) -> TensorGeometry:
        shape = spec.shape
        storage = (capacity, *shape[1:]) if spec.name in {"output", "activation_scales"} else shape
        layout = TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(storage))
        return TensorGeometry(PortName(spec.name), Slot.of(spec.dtype), Slot.of(shape), layout=Slot.of(layout))

    geos = tuple(routed_geometry(t) for t in outputs)
    kernel = MoeRoutingKernelSpec(
        variant="moe_init_routing_v3", tokens=tokens, top_k=top_k, hidden_size=width,
        num_experts=caller.experts, expert_range_start=begin, expert_range_end=begin + local,
        expert_tokens_num_type="count", has_input_scale=scales is not None,
        dtype=hidden.dtype, output_dtype=payload_dt, quant_mode=mode,
    )
    kernels = replace(pack.execution.kernels.value_or(KernelExecutionDeclarations()), routing=Slot.of(kernel))
    pack = replace(
        pack, logical_outputs=outputs, execution=replace(pack.execution, kernels=Slot.of(kernels)),
        ports=replace(pack.ports, tensor_outputs=geos, output_layout=geos[0].layout),
    )
    by_id[pack.op_id], by_id[gate.op_id] = pack, gate
    for key in (gate.op_id, prefix + ".expert_down"):
        if key in by_id:
            by_id[key] = bind_local_group_list(by_id[key], pack.op_id, local, capacity, "count")
    return tuple(by_id[n.op_id] for n in nodes)


def _bind_dispatch_scale(pack: LogicalOpNode, gate: LogicalOpNode, rows: int, capacity: int) -> LogicalOpNode:
    shape = gate.quant.activation_scale_shape.value
    dtype = gate.quant.activation_scale_format.value
    if (dtype == "none" or pack.quant.output_format != gate.quant.activation_format or not shape or shape[0] != rows
            or pack.quant.activation_scale_format != gate.quant.activation_scale_format
            or pack.quant.activation_scale_shape.value[1:] != shape[1:]):
        raise ModelingError("allgather_dispatch_quantization_mismatch")
    scale = TensorSpec("activation_scales", shape, dtype, round(prod(shape) * dtype_bytes(dtype)))
    operands = replace(pack.execution.operands.value, inverse_index_bytes=Slot.of(capacity * 4))
    return replace(
        pack, logical_outputs=(pack.logical_outputs[0], scale),
        quant=replace(pack.quant, activation_scale_shape=Slot.of(shape), activation_scale_bytes=Slot.of(float(scale.logical_bytes))),
        execution=replace(pack.execution, operands=Slot.of(operands)),
    )


def _bind_gathered_scale(
    pack: LogicalOpNode, gate: LogicalOpNode, hidden: TensorSpec, scales: LogicalOpNode, rows: int,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    """quant_mode=-1 permutes a prequantized payload and its scale together."""
    scale = scales.logical_outputs[0]
    scale_dims = (rows, *scale.shape[1:])
    if (hidden.dtype != gate.quant.activation_format.value or scale.shape[0] != hidden.shape[0]
            or scale_dims != gate.quant.activation_scale_shape.value
            or scale.dtype.value != gate.quant.activation_scale_format.text_or("")):
        raise ModelingError("allgather_expert_quantization_mismatch")
    scale_spec = TensorSpec("activation_scales", scale_dims, scale.dtype, round(prod(scale_dims) * dtype_bytes(scale.dtype)))
    payload_format = Slot.of(op_enums.parse_numeric_format(hidden.dtype.value))
    producer = Slot.of(NodeId(pack.op_id))
    pack = replace(
        pack, data_deps=(*pack.data_deps, scales.op_id), logical_outputs=(pack.logical_outputs[0], scale_spec),
        logical_inputs=(hidden, pack.logical_inputs[1], scale),
        input_producers=(*pack.input_producers, (2, scales.op_id, scale.name)),
        quant=replace(
            pack.quant, input_format=payload_format, output_format=payload_format,
            activation_scale_shape=Slot.of(scale_dims), activation_scale_format=gate.quant.activation_scale_format,
            activation_scale_bytes=Slot.of(float(scale_spec.logical_bytes)), activation_group_size=gate.quant.activation_group_size,
        ),
        execution=replace(pack.execution, operands=Slot.of(replace(
            pack.execution.operands.value_or(OperandExecutionDeclaration()),
            activation_scale_producer=Slot.of(NodeId(scales.op_id)),
        ))),
    )
    operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
    gate = replace(
        gate, ports=replace(gate.ports, activation_producer=producer, payload_producer=producer),
        execution=replace(gate.execution, operands=Slot.of(replace(operands, activation_scale_producer=producer))),
    )
    return pack, gate


def restore_expert_tp_output_logical(
    nodes: Sequence[LogicalOpNode], last: str, *, prefix: str, tokens: int, top_k: int,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Apply expert TP reduction after weighted token unpermutation on pure SSA nodes."""
    by_id = {node.op_id: node for node in nodes}
    reduce_id = prefix + ".expert_reduce"
    unpack_id = prefix + ".unpack"
    reduction, unpack = by_id.get(reduce_id), by_id.get(unpack_id)
    if reduction is None or unpack is None or reduce_id not in unpack.data_deps:
        return tuple(nodes), last
    width = node_primary_shape(reduction)[-1]
    out_dims = (tokens, width)
    reduce_dtype = node_primary_dtype(reduction)
    raw_axis = (
        reduction.sharding.comm_axis.value.value if reduction.sharding.comm_axis.present
        else reduction.sharding.group_axis.value.value if reduction.sharding.group_axis.present
        else "tp"
    )
    comm_axis = _mesh_axis(raw_axis)
    comm_group = reduction.sharding.comm_group_size.value
    payload = unpack.ports.payload_producer
    down_id = reduction.data_deps[0]
    in_dims = (tokens * top_k, width)
    unpack_deps = tuple(down_id if dep == reduce_id else dep for dep in unpack.data_deps)
    extra_unpack_deps = tuple(NodeId(dep) for dep in unpack_deps if dep != down_id)
    builder = LogicalGraphBuilder(
        layer_idx=reduction.layer_idx, role=reduction.role,
        stage=reduction.stage, requests=reduction.requests,
    )
    down_val = builder.input("x", in_dims, node_primary_dtype(unpack), producer=NodeId(down_id))
    unpack_out_geom = TensorGeometry(PortName("output"), dtype=Slot.of(reduce_dtype), shape=Slot.of(out_dims))
    (unpacked_val,) = builder.native_vector(
        ((PortName("x"), down_val),), family=OpFamilyId(unpack.semantic_kind),
        output_dtype=Slot.of(reduce_dtype),
        native_call=Slot.of(NativeCallDeclaration(outputs=(unpack_out_geom,))),
        extra_deps=extra_unpack_deps, name=unpack_id, stream=unpack.stream,
    )
    builder.collective(
        unpacked_val, kind="allreduce", axis=comm_axis, group_size=comm_group,
        name=reduce_id, stream=reduction.stream,
    )
    emitted_unpack, emitted_reduce = builder.emit_logical_nodes(stage=reduction.stage, requests=reduction.requests)
    new_unpack = replace(
        emitted_unpack, data_deps=unpack_deps,
        logical_outputs=(emitted_unpack.logical_outputs[0], *unpack.logical_outputs[1:]),
        source_boundary=unpack.source_boundary, semantics=unpack.semantics,
        sharding=unpack.sharding, quant=unpack.quant, execution=unpack.execution,
        capture=unpack.capture, provenance=unpack.provenance,
        ports=replace(
            emitted_unpack.ports,
            payload_producer=Slot.of(NodeId(down_id)) if payload.present else payload,
            topk_ids_producer=unpack.ports.topk_ids_producer,
            activation_producer=unpack.ports.activation_producer,
            primary_output=unpack.ports.primary_output,
            input_bindings=unpack.ports.input_bindings,
            control_edges=unpack.ports.control_edges,
            retained_ports=unpack.ports.retained_ports,
            alias_of=unpack.ports.alias_of,
            source_layout=unpack.ports.source_layout,
            output_layout=unpack.ports.output_layout,
            native_tensor_view=unpack.ports.native_tensor_view,
            native_tensor_views=unpack.ports.native_tensor_views,
            affine_realizations=unpack.ports.affine_realizations,
        ),
    )
    new_reduce = replace(
        emitted_reduce,
        sharding=replace(
            reduction.sharding,
            collective=reduction.sharding.collective if reduction.sharding.collective.present else emitted_reduce.sharding.collective,
        ),
        quant=reduction.quant, execution=reduction.execution,
        capture=reduction.capture, provenance=reduction.provenance,
        ports=replace(
            emitted_reduce.ports,
            input_bindings=reduction.ports.input_bindings,
            control_edges=reduction.ports.control_edges,
            tensor_inputs=reduction.ports.tensor_inputs,
            tensor_outputs=reduction.ports.tensor_outputs,
        ),
    )
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id == reduce_id:
            continue
        if node.op_id == unpack_id:
            result.extend((new_unpack, new_reduce))
        elif unpack_id in node.data_deps:
            new_deps = tuple(reduce_id if dep == unpack_id else dep for dep in node.data_deps)
            new_prods = tuple((idx, reduce_id if prod == unpack_id else prod, port) for idx, prod, port in node.input_producers)
            result.append(replace(node, data_deps=new_deps, input_producers=new_prods))
        else:
            result.append(node)
    return tuple(result), reduce_id if last == unpack_id else last


@dataclass(frozen=True, slots=True)
class AllGatherTokenPartition:
    """Gather a replica's inputs before local expert filtering."""

    full_rows: int
    local_rows: int
    tp: int
    axis: Literal["ep", "dp"]
    group_size: int
    rows_per_rank: int
    input_quant: AllGatherQuantization | None = None
    kind: ClassVar[str] = ALLGATHER_KIND
    caller: ClassVar[Literal["alltoall"]] = "alltoall"
    activation_tensor_rows: ClassVar[int] = 0

    @property
    def allocated_rows(self) -> int:
        return self.local_rows

    def metadata(self) -> StackPairs:
        return ()

    @property
    def valid_per_rank(self) -> tuple[int, ...]:
        return (self.local_rows,) * self.tp

    def expected_traffic(self, top_k: int) -> None:
        return None

    def prepare_logical(
        self, *, prefix: str, input_id: str, logits_id: str, width: int, experts: int,
        stage: int, layer: int, requests: tuple[str, ...], phase: str, dtype: str, logits_dtype: str,
    ) -> tuple[LogicalOpNode, ...]:
        """Emit pure SSA pad, optional dynamic quant, and allgather nodes."""
        role = ssa_logical_role(phase)
        pad_nodes: list[LogicalOpNode] = []

        def pad_node(name: str, source: str, columns: int, fmt: str) -> str:
            if self.rows_per_rank == self.full_rows:
                return source
            dt_code = parse_dtype_code(fmt)
            out_geom = TensorGeometry(
                PortName("output"), dtype=Slot.of(dt_code), shape=Slot.of((self.rows_per_rank, columns)),
            )
            pad_builder = LogicalGraphBuilder(
                layer_idx=layer, role=role, stage=stage, requests=requests,
            )
            src_v = pad_builder.input("x", (self.full_rows, columns), dt_code, producer=NodeId(source))
            pad_builder.native_vector(
                ((PortName("x"), src_v),), family=OpFamilyId("tensor_materialization"),
                output_dtype=Slot.of(dt_code),
                native_call=Slot.of(NativeCallDeclaration(outputs=(out_geom,))),
                name=f"{prefix}.moe_{name}_pad",
            )
            (emitted_pad,) = pad_builder.emit_logical_nodes(stage=stage, requests=requests)
            num_fmt = Slot.of(op_enums.parse_numeric_format(fmt))
            node = replace(
                emitted_pad, ports=EMPTY_OP_PORT_CONTRACT,
                quant=OpQuantContract(input_format=num_fmt, output_format=num_fmt),
                execution=OpExecutionContract(lowering=OpLoweringContract(
                    native_kind=Slot.of(SymbolName("PadV3")),
                    semantic_family=Slot.of(OpFamilyId("tensor_materialization")),
                )),
            )
            pad_nodes.append(node)
            return node.op_id

        hidden = pad_node("hidden", input_id, width, dtype)
        logits = pad_node("logits", logits_id, experts, logits_dtype)
        builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests,
        )
        hidden_val = builder.input(
            "hidden", (self.rows_per_rank, width), parse_dtype_code(dtype), producer=NodeId(hidden),
        )
        logits_val = builder.input(
            "logits", (self.rows_per_rank, experts), parse_dtype_code(logits_dtype), producer=NodeId(logits),
        )
        quant = self.input_quant
        if quant is not None:
            payload_dtype = parse_dtype_code(quant.payload_dtype)
            scale_dtype = parse_dtype_code(quant.scale_dtype)
            if quant.scale_dtype == "fp32":
                quant_pair = builder.dynamic_quant(
                    hidden_val, dtype=payload_dtype, scale_dtype=scale_dtype,
                    group=quant.group, pack=quant.pack, name="moe_input_quant",
                )
            else:
                quant_pair = builder.dynamic_mx_quant(
                    hidden_val, dtype=payload_dtype, scale_dtype=scale_dtype,
                    group=quant.group, pack=quant.pack, name="moe_input_quant",
                )
            hidden_val = quant_pair.payload
        builder.collective(
            hidden_val, kind="allgather", axis=self.axis,
            group_size=self.group_size, dim=0, name="moe_hidden_gather",
        )
        builder.collective(
            logits_val, kind="allgather", axis=self.axis,
            group_size=self.group_size, dim=0, name="moe_logits_gather",
        )
        if quant is not None:
            builder.collective(
                quant_pair.scale, kind="allgather", axis=self.axis,
                group_size=self.group_size, dim=0, name="moe_scale_gather",
            )
        normalized: list[LogicalOpNode] = []
        for node in builder.emit_logical_nodes(stage=stage, requests=requests):
            if node.semantic_kind == "allgather" and node.op_id in {
                f"{prefix}.moe_hidden_gather", f"{prefix}.moe_logits_gather",
            }:
                keep_bindings = quant is not None and node.op_id == f"{prefix}.moe_hidden_gather"
                if not keep_bindings:
                    node = replace(node, ports=replace(node.ports, input_bindings=EMPTY_SLOT))
            elif node.semantic_kind == "quantize":
                node = replace(node, ports=replace(node.ports, input_bindings=EMPTY_SLOT))
            normalized.append(node)
        return (*pad_nodes, *normalized)

    def finalize_logical(
        self, *, prefix: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[LogicalOpNode, ...]:
        """Emit pure SSA reduce_scatter and optional row-trim view nodes."""
        role = ssa_logical_role(phase)
        builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests,
        )
        source_val = builder.input(
            "x", (self.rows_per_rank * self.group_size, width), parse_dtype_code(dtype),
            producer=NodeId(source),
        )
        scattered = builder.collective(
            source_val, kind="reduce_scatter", axis=self.axis, group_size=self.group_size, dim=0,
            name=f"moe_{self.axis}_reduce_scatter",
        )
        if self.full_rows < self.rows_per_rank:
            trimmed = builder.narrow(scattered, axis=0, start=0, length=self.full_rows)
            builder.materialize_view(trimmed, name="moe_output_trim")
        emitted = builder.emit_logical_nodes(stage=stage, requests=requests)
        scatter_node = replace(emitted[0], ports=replace(emitted[0].ports, input_bindings=EMPTY_SLOT))
        if self.full_rows >= self.rows_per_rank:
            return (scatter_node,)
        trim_node = replace(
            emitted[1], semantic_kind="tensor_view",
            ports=replace(
                emitted[1].ports, materialization=Slot.of("view"),
                input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT,
            ),
        )
        return scatter_node, trim_node
