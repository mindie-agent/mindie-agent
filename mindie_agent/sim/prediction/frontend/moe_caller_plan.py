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
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.ops import barrier_op, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import moe_communication
from mindie_agent.sim.prediction.frontend.local_expert_reduce import AllGatherExpertCaller
from mindie_agent.sim.prediction.frontend.moe_communication import (
    FUSED_MC2,
    MC2,
    MoeCommConfig,
    MoeSelectionFeatures,
    has_runtime_moe_comm,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import (
    allgather_input_quantization,
    scale_tensor_geometry,
)
from mindie_agent.sim.prediction.runtime.contracts import JsonField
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
_DYNAMIC_QUANT_OPS_PER_ELEM: Final[int] = 4
_EXPLICIT_ROUTING_LOWERINGS = frozenset({"route_pack", "route_unpack", "moe_init_routing"})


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
    arch = moe_communication.ascend_moe_arch(runtime.metadata)
    declared_mode = str(declared_field(runtime.metadata, "moe_comm_mode").value_or("") or "").strip().lower()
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
    if _EXPLICIT_ROUTING_LOWERINGS & declared_names(kernels.get("lowerings")):
        # An explicitly lowered routing/init kernel owns the expert input
        # representation; automatic MC2 selection must not replace it.
        return None
    if (features is None
            or kernels.get("moe_transport")
            or bool({"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes")))
            or runtime.moe_recipe != "alltoall"):
        return None
    runtime_fields = {key: value for key, value in runtime.metadata}
    if isinstance(features, MoeSelectionFeatures):
        feature_declaration = {field.name: field.to_wire() for field in features.declarations}
    else:
        feature_declaration = {key: project_json(value) for key, value in features.metadata}
    if not (has_runtime_moe_comm(runtime_fields) or has_runtime_moe_comm(feature_declaration)):
        return None
    merged = {**runtime_fields, **feature_declaration}
    selection_features = MoeSelectionFeatures(
        tuple(JsonField.snapshot(key, value) for key, value in merged.items()),
        features.graph_buckets, features.tp,
    )
    config = MoeCommConfig.from_features(
        selection_features, ep=ep, top_k=top_k, experts=experts)
    if config is None:
        return None
    chosen = config.select(max(0, int(tokens)), phase=phase)
    if chosen not in {MC2, FUSED_MC2}:
        return None
    return moe_communication.common_native_protocol(
        chosen, config.fused_mc2_level, config,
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
    arch = moe_communication.ascend_moe_arch(runtime.metadata)
    declared_mode = str(declared_field(runtime.metadata, "moe_comm_mode").value_or("") or "").strip().lower()
    kernels = dict(runtime.kernels)
    sp_active = sequence_plan is not None and sequence_plan.applies_to_moe
    force_allgather = kernels.get("force_eplb_source") == {
        "kind": "ascend_allgather_force_eplb", "global_bs": 0,
    }
    if (runtime.moe_recipe == "allgather" or force_allgather
            or (arch == "A2" and p.dp > 1 and declared_mode != "alltoall")):
        if kernels.get("moe_transport"):
            return runtime, None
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
        return replace(runtime, kernels=kernels, metadata=declarations), caller
    if (p.tp <= 1 or sp_active or kernels.get("moe_token_partition")
            or kernels.get("moe_transport")
            or {"expert_dispatch", "expert_combine"} & declared_names(kernels.get("recipes"))):
        return runtime, None
    selection_features = MoeSelectionFeatures(
        tuple(JsonField.snapshot(name, project_json(value)) for name, value in features.declarations),
        features.graph_buckets, features.tp,
    ) if features is not None else None
    selection_rows = max(source_rows or (), default=tokens)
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
    pack = pack.with_ports(replace(
        pack.ports, output_shape=Slot.of((gate.local_shape[0], gate.local_shape[-1])),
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
    shape = (tokens, width)
    payload = unpack.ports.payload_producer
    unpack = replace(
        unpack, deps=tuple(reduction.deps[0] if dep == reduce_id else dep for dep in unpack.deps),
        ports=replace(
            unpack.ports, payload_producer=Slot.of(NodeId(reduction.deps[0])) if payload.present else payload,
            input_shape=Slot.of((tokens * top_k, width)), output_shape=Slot.of(shape),
        ),
    )
    reduction = replace(
        reduction, deps=(unpack_id,), local_shape=shape, semantic_shape=shape, padded_shape=shape, launch_shape=shape,
        link_bytes=(2 * (reduction.sharding.comm_group_size.value - 1)
                    / reduction.sharding.comm_group_size.value * tokens * width
                    * dtype_bytes(reduction.dtype)),
        ports=replace(reduction.ports, input_shape=Slot.of(shape), output_shape=Slot.of(shape)),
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

    def _collective(
        self, *, op_id: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
        family: Literal["allgather", "reduce_scatter"], axis: Literal["dp", "ep", "tp"],
        group_size: int, shard_rows: int, output_rows: int, input_port: str = "",
    ) -> OpSpec:
        input_rows = shard_rows if family == "allgather" else shard_rows * group_size
        return comm_op(
            op_id=op_id, deps=(source,), stage=stage, layer=layer, requests=requests,
            family=family, phase=phase, recipe=f"moe_{axis}_{family}",
            link_bytes=(group_size - 1) * shard_rows * width * dtype_bytes(dtype),
            dtype=dtype, shape=(output_rows, width),
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)),
                collective=Slot.of(family), comm_group_size=Slot.of(group_size),
            ),
            ports=OpPortContract(
                input_shape=Slot.of((input_rows, width)),
                output_shape=Slot.of((output_rows, width)),
                input_bindings=(Slot.of((PortBindingRecord(NodeId(source), PortName(input_port)),))
                                if input_port else EMPTY_SLOT),
            ),
        ).with_semantics(CollectiveSemantics(collective_kind=family, comm_domain=axis, ordered_group_ranks=()))

    def prepare(
        self, *, prefix: str, input_id: str, logits_id: str, width: int, experts: int,
        stage: int, layer: int, requests: tuple[str, ...], phase: str, dtype: str, logits_dtype: str,
    ) -> tuple[OpSpec, ...]:
        ops: list[OpSpec] = []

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
            ops.append(op)
            return op.op_id

        hidden = pad("hidden", input_id, width, dtype)
        logits = pad("logits", logits_id, experts, logits_dtype)
        quant = self.input_quant
        if quant is not None:
            shape, scale_width = scale_tensor_geometry(
                self.rows_per_rank, width, group=quant.group, pack=quant.pack,
            )
            scale_bytes = self.rows_per_rank * scale_width * dtype_bytes(quant.scale_dtype)
            quantizer = vector_op(
                op_id=f"{prefix}.moe_input_quant", deps=(hidden,), stage=stage, layer=layer,
                requests=requests, phase=phase, dtype=dtype, family="quantize",
                recipe="dynamic_quantize", elements=self.rows_per_rank * width, ops_per_element=_DYNAMIC_QUANT_OPS_PER_ELEM,
                shape=Slot.of((self.rows_per_rank, width)), returns=("activation_scales",),
                write_bytes_override=Slot.of(self.rows_per_rank * width * dtype_bytes(quant.payload_dtype) + scale_bytes),
                quant_contract=OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(dtype)),
                    output_format=Slot.of(op_enums.parse_numeric_format(quant.payload_dtype)),
                    activation_group_size=Slot.of(quant.group), activation_scale_shape=Slot.of(shape),
                    activation_scale_format=Slot.of(op_enums.parse_scale_format(quant.scale_dtype)),
                    activation_scale_bytes=Slot.of(scale_bytes),
                ),
                execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(
                    "DynamicQuant" if quant.scale_dtype == "fp32" else "DynamicMxQuant"
                )))),
            )
            ops.append(quantizer)
            ops.append(self._collective(
                op_id=f"{prefix}.moe_scale_gather", source=quantizer.op_id, width=scale_width,
                stage=stage, layer=layer, requests=requests, phase=phase, dtype=quant.scale_dtype,
                family="allgather", axis=self.axis, group_size=self.group_size,
                shard_rows=self.rows_per_rank, output_rows=self.local_rows, input_port="activation_scales",
            ))
            hidden, dtype = quantizer.op_id, quant.payload_dtype
        for name, source, columns, fmt in (
            ("hidden", hidden, width, dtype), ("logits", logits, experts, logits_dtype),
        ):
            ops.append(self._collective(
                op_id=f"{prefix}.moe_{name}_gather", source=source, width=columns,
                stage=stage, layer=layer, requests=requests, phase=phase, dtype=fmt,
                family="allgather", axis=self.axis, group_size=self.group_size,
                shard_rows=self.rows_per_rank, output_rows=self.local_rows,
                input_port="payload" if name == "hidden" and quant is not None else "",
            ))
        return tuple(ops)

    def finalize(
        self, *, prefix: str, source: str, width: int, stage: int, layer: int,
        requests: tuple[str, ...], phase: str, dtype: str,
    ) -> tuple[OpSpec, ...]:
        scatter = self._collective(
            op_id=f"{prefix}.moe_{self.axis}_reduce_scatter", source=source, width=width,
            stage=stage, layer=layer, requests=requests, phase=phase, dtype=dtype,
            family="reduce_scatter", axis=self.axis, group_size=self.group_size,
            shard_rows=self.rows_per_rank, output_rows=self.rows_per_rank,
        )
        ops = [scatter]
        if self.full_rows < self.rows_per_rank:
            ops.append(replace(barrier_op(
                op_id=f"{prefix}.moe_output_trim", deps=(scatter.op_id,), stage=stage,
                layer=layer, requests=requests, phase=phase, recipe="moe_output_view",
                shape=(self.full_rows, width),
                ports=OpPortContract(
                    materialization=Slot.of("view"), input_shape=Slot.of((self.rows_per_rank, width)),
                    output_shape=Slot.of((self.full_rows, width)),
                ),
            ), family="tensor_view", dtype=dtype))
        return tuple(ops)
