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
from typing import TYPE_CHECKING, ClassVar, Literal

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import moe_communication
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
from mindie_agent.sim.prediction.frontend.moe_transport_config import (
    allgather_input_quantization,
)
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.prediction.frontend.local_expert_reduce import LocalExpertReduce
    from mindie_agent.sim.prediction.frontend.moe_communication import (
        NativeMoeProtocol,
        _MoeFeatures,
    )
    from mindie_agent.sim.prediction.frontend.moe_transport_config import AllGatherQuantization
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackPairs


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


def _runtime_arch_and_mode(runtime: Software) -> tuple[str, str]:
    declarations = runtime.metadata
    arch = moe_communication.ascend_moe_arch(declarations)
    declared_mode = str(declared_field(declarations, "moe_comm_mode").value_or("") or "").strip().lower()
    return arch, declared_mode


def declared_names(value: JsonValue | tuple[FrozenJsonValue, ...] | None) -> set[str]:
    if isinstance(value, Mapping):
        return set(value)
    if not value:
        return set()
    if isinstance(value, (list, tuple, str)):
        return {item for item in value if isinstance(item, str)}
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def with_declared_field(
    entries: tuple[tuple[str, JsonValue], ...], name: str, value: JsonValue,
) -> tuple[tuple[str, JsonValue], ...]:
    """Replace a declaration while preserving the other entries in wire order."""
    return (*(entry for entry in entries if entry[0] != name), (name, value))


def select_moe_comm(
    runtime: Software | None, features: _MoeFeatures | MoeSelectionFeatures | None = None, *, tokens: int,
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


def _dynamic_moe_config(
    runtime: Software, features: _MoeFeatures | MoeSelectionFeatures | None, *, top_k: int, experts: int, ep: int,
) -> MoeCommConfig | None:
    kernels = runtime.kernels
    if (features is None
            or _EXPLICIT_ROUTING_LOWERINGS & declared_names(kernels.get("lowerings"))
            or kernels.get("moe_transport")
            or bool({"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes")))
            or runtime.moe_recipe != "alltoall"):
        return None
    runtime_fields = {key: value for key, value in runtime.metadata}
    if isinstance(features, MoeSelectionFeatures):
        feature_declaration = {field.name: field.to_wire() for field in features.declarations}
    else:
        feature_declaration = {key: project_json(value) for key, value in features.metadata}
    resolved = runtime.resolved_moe_comm
    if not ((resolved.present and resolved.value.enable_fused_mc2)
            or has_runtime_moe_comm(runtime_fields) or has_runtime_moe_comm(feature_declaration)):
        return None
    merged = {**runtime_fields, **feature_declaration}
    selection_features = MoeSelectionFeatures(
        tuple(JsonField.snapshot(key, value) for key, value in merged.items()),
        features.graph_buckets, features.tp, resolved,
    )
    return MoeCommConfig.from_features(selection_features, ep=ep, top_k=top_k, experts=experts)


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
    selection_features = MoeSelectionFeatures(
        tuple(JsonField.snapshot(name, project_json(value)) for name, value in features.declarations),
        features.graph_buckets, features.tp,
    ) if features is not None else None
    selection_rows = max(source_rows or (), default=tokens)
    fallback = (_dynamic_moe_config(runtime, selection_features, top_k=plan.top_k, experts=plan.num_experts, ep=p.ep)
                if arch == "A5" and moe_communication.select_native_protocol(kernels) is None else None)
    if (runtime.moe_recipe == "allgather" or force_allgather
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
        declarations = runtime.metadata
        if (sp_active or arch == "A2") and allgather_input_quantization(model, plan) is not None:
            declarations = with_declared_field(declarations, "moe_dispatch_quantization", "none")
        return replace(runtime, kernels=kernels, metadata=declarations, moe_recipe="allgather"), caller
    if (p.tp <= 1 or sp_active or kernels.get("moe_token_partition")
            or {"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes"))):
        return runtime, None
    selected = select_moe_comm(
        runtime, selection_features, tokens=selection_rows, top_k=plan.top_k,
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


def bind_allgather_expert_inputs(ops: Sequence[OpSpec], *, prefix: str) -> list[OpSpec]:
    """Declare the active local-bank payload and its gathered scales."""
    by_id = {op.op_id: op for op in ops}
    scales = by_id.get(prefix + ".moe_scale_gather")
    pack = by_id.get(prefix + ".pack")
    gate = by_id.get(prefix + ".expert_up")
    if pack is None or gate is None:
        return list(ops)
    pack_dims = (gate.local_shape[0], gate.local_shape[-1])
    pack = pack.with_ports(replace(
        pack.ports,
        output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(pack_dims))),
    ))
    if scales is None:
        return [pack if op.op_id == pack.op_id else op for op in ops]
    scale_geometry = gate.quant.activation_scale_shape
    if not scale_geometry.present:
        raise ModelingError("allgather_quantized_experts_require_scale_geometry")
    payload_dtype = gate.quant.activation_format.value.value
    producer = Slot.of(NodeId(pack.op_id))
    pack = replace(
        pack, deps=(*pack.deps, scales.op_id), returns=(*pack.returns, "activation_scales"),
        quant=replace(
            pack.quant, input_format=Slot.of(op_enums.parse_numeric_format(payload_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(payload_dtype)),
            activation_scale_shape=scale_geometry, activation_scale_format=gate.quant.activation_scale_format,
            activation_scale_bytes=gate.quant.activation_scale_bytes,
            activation_group_size=gate.quant.activation_group_size,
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
    return [pack if op.op_id == pack.op_id else gate if op.op_id == gate.op_id else op for op in ops]


def restore_expert_tp_output(
    ops: Sequence[OpSpec], last: str, *, prefix: str, tokens: int, top_k: int,
) -> tuple[list[OpSpec], str]:
    """Apply the expert TP reduction after weighted token unpermutation."""
    by_id = {op.op_id: op for op in ops}
    reduce_id = prefix + ".expert_reduce"
    unpack_id = prefix + ".unpack"
    reduction, unpack = by_id.get(reduce_id), by_id.get(unpack_id)
    if reduction is None or unpack is None or reduce_id not in unpack.deps:
        return list(ops), last
    width = reduction.local_shape[-1]
    out_dims = (tokens, width)
    reduce_dtype = parse_dtype_code(reduction.dtype)
    raw_axis = (
        reduction.sharding.comm_axis.value.value
        if reduction.sharding.comm_axis.present
        else reduction.sharding.group_axis.value.value
        if reduction.sharding.group_axis.present
        else "tp"
    )
    comm_axis = _mesh_axis(raw_axis)
    comm_group = reduction.sharding.comm_group_size.value
    payload = unpack.ports.payload_producer
    unpack = replace(
        unpack, deps=tuple(reduction.deps[0] if dep == reduce_id else dep for dep in unpack.deps),
        ports=replace(
            unpack.ports, payload_producer=Slot.of(NodeId(reduction.deps[0])) if payload.present else payload,
            input_shape=Slot.of((tokens * top_k, width)), output_shape=Slot.of(out_dims),
        ),
    )
    builder = LogicalGraphBuilder(
        layer_idx=reduction.layer, role=ssa_logical_role(reduction.phase),
        stage=reduction.stage, requests=reduction.requests,
    )
    reduce_src = builder.input("x", out_dims, reduce_dtype, producer=NodeId(unpack_id))
    builder.collective(
        reduce_src, kind="allreduce", axis=comm_axis, group_size=comm_group,
        name=reduce_id, recipe=reduction.recipe,
    )
    (bridged_reduce,) = builder.emit_op_spec_bridge()
    reduction = replace(
        bridged_reduce,
        phase=reduction.phase,
        notes=reduction.notes,
        layout=reduction.layout,
        stream=reduction.stream,
        sharding=reduction.sharding,
        quant=reduction.quant,
        execution=reduction.execution,
        capture=reduction.capture,
        provenance=reduction.provenance,
        ports=replace(
            bridged_reduce.ports,
            input_bindings=reduction.ports.input_bindings,
            control_edges=reduction.ports.control_edges,
            tensor_inputs=reduction.ports.tensor_inputs,
            tensor_outputs=reduction.ports.tensor_outputs,
        ),
    )
    result: list[OpSpec] = []
    for op in ops:
        if op.op_id == reduce_id:
            continue
        if op.op_id == unpack_id:
            result.extend((unpack, reduction))
        elif unpack_id in op.deps:
            result.append(replace(op, deps=tuple(reduce_id if dep == unpack_id else dep for dep in op.deps)))
        else:
            result.append(op)
    return result, reduce_id if last == unpack_id else last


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

    def prepare(
        self, *, prefix: str, input_id: str, logits_id: str, width: int, experts: int,
        stage: int, layer: int, requests: tuple[str, ...], phase: str, dtype: str, logits_dtype: str,
    ) -> tuple[OpSpec, ...]:
        pad_ops: list[OpSpec] = []

        def pad(name: str, source: str, columns: int, fmt: str) -> str:
            if self.rows_per_rank == self.full_rows:
                return source
            op = vector_op(
                op_id=f"{prefix}.moe_{name}_pad", deps=(source,), stage=stage, layer=layer,
                requests=requests, phase=phase, dtype=fmt, family="tensor_materialization",
                recipe="tensor_pad", elements=self.rows_per_rank * columns, ops_per_element=0,
                shape=Slot.of((self.rows_per_rank, columns)),
                read_bytes_override=Slot.of(self.full_rows * columns * dtype_bytes(fmt)),
                execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("PadV3")))),
            )
            pad_ops.append(op)
            return op.op_id

        hidden = pad("hidden", input_id, width, dtype)
        logits = pad("logits", logits_id, experts, logits_dtype)
        role = ssa_logical_role(phase)
        builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=role, stage=stage, requests=requests,
        )
        hidden_val = builder.input(
            "hidden", (self.rows_per_rank, width), parse_dtype_code(dtype), producer=NodeId(hidden),
        )
        logits_val = builder.input(
            "logits", (self.rows_per_rank, experts), parse_dtype_code(logits_dtype), producer=NodeId(logits),
        )
        gather_recipe = f"moe_{self.axis}_allgather"
        quant = self.input_quant
        if quant is not None:
            payload_dtype = parse_dtype_code(quant.payload_dtype)
            scale_dtype = parse_dtype_code(quant.scale_dtype)
            if quant.scale_dtype == "fp32":
                quant_pair = builder.dynamic_quant(
                    hidden_val, dtype=payload_dtype, scale_dtype=scale_dtype,
                    group=quant.group, pack=quant.pack,
                    name="moe_input_quant", recipe="dynamic_quantize",
                )
            else:
                quant_pair = builder.dynamic_mx_quant(
                    hidden_val, dtype=payload_dtype, scale_dtype=scale_dtype,
                    group=quant.group, pack=quant.pack,
                    name="moe_input_quant", recipe="dynamic_quantize",
                )
            builder.collective(
                quant_pair.scale, kind="allgather", axis=self.axis,
                group_size=self.group_size, dim=0,
                name="moe_scale_gather", recipe=gather_recipe,
            )
            hidden_val = quant_pair.payload
        builder.collective(
            hidden_val, kind="allgather", axis=self.axis,
            group_size=self.group_size, dim=0,
            name="moe_hidden_gather", recipe=gather_recipe,
        )
        builder.collective(
            logits_val, kind="allgather", axis=self.axis,
            group_size=self.group_size, dim=0,
            name="moe_logits_gather", recipe=gather_recipe,
        )
        bridged = list(builder.emit_op_spec_bridge())
        if phase != role:
            bridged = [replace(op, phase=phase) for op in bridged]
        # Preserve single-output collective port shape without extra external input bindings
        # when the producer is an external caller node (e.g. rmsnorm with "norm" output port).
        normalized: list[OpSpec] = []
        for op in bridged:
            if op.family == "allgather" and op.op_id in {
                f"{prefix}.moe_hidden_gather", f"{prefix}.moe_logits_gather",
            }:
                keep_bindings = quant is not None and op.op_id == f"{prefix}.moe_hidden_gather"
                op = op.with_ports(replace(
                    op.ports,
                    input_bindings=op.ports.input_bindings if keep_bindings else EMPTY_SLOT,
                    tensor_inputs=(),
                    tensor_outputs=(),
                ))
            elif op.family == "allgather":
                op = op.with_ports(replace(op.ports, tensor_inputs=(), tensor_outputs=()))
            elif op.family == "quantize":
                op = op.with_ports(replace(
                    op.ports, input_bindings=EMPTY_SLOT, tensor_inputs=(),
                ))
            normalized.append(op)
        return (*pad_ops, *normalized)

    def finalize(
        self, *, prefix: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[OpSpec, ...]:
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
            name=f"moe_{self.axis}_reduce_scatter", recipe=f"moe_{self.axis}_reduce_scatter",
        )
        if self.full_rows < self.rows_per_rank:
            trimmed = builder.narrow(scattered, axis=0, start=0, length=self.full_rows)
            builder.materialize_view(trimmed, name="moe_output_trim", recipe="moe_output_view")
        bridged = list(builder.emit_op_spec_bridge())
        if phase != role:
            bridged = [replace(op, phase=phase) for op in bridged]
        scatter_op = bridged[0].with_ports(replace(
            bridged[0].ports, input_bindings=EMPTY_SLOT, tensor_inputs=(), tensor_outputs=(),
        ))
        ops = [scatter_op]
        if self.full_rows < self.rows_per_rank:
            trim_op = bridged[1]
            ops.append(replace(
                trim_op, family="tensor_view",
                ports=replace(
                    trim_op.ports,
                    materialization=Slot.of("view"),
                    input_bindings=EMPTY_SLOT,
                    tensor_inputs=(),
                    tensor_outputs=(),
                    materialized=EMPTY_SLOT,
                ),
            ))
        return tuple(ops)
