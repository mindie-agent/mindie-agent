# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Small graph construction helpers for semantic extensions.

[Role] Build typed operators with one common placement and quantization context.
[Invariants] Helpers preserve work, dependencies and units.
[Timeouts & Locks] Pure, bounded by the generated graph.
[Side-Effect Policy] Appends only to a caller-owned list.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import cached_property
from math import ceil
from typing import TypedDict, TypeGuard, Unpack

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.ops import cache_store_op, gemm_op, vector_op
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, SymbolName
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import StackPairs, StackValue
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView


def is_raw_eager(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    if declared_field(runtime.metadata, "raw_eager").value_or(False):
        return True
    policy = declared_field(runtime.metadata, "execution_policy")
    if policy.present and _runtime_record(policy.value).get("raw_eager"):
        return True
    selected = declared_field(runtime.metadata, "single_spine")
    spine = _runtime_record(selected.value if selected.present else None)
    track = spine.get("track_spec")
    return _is_runtime_record(track) and str(track.get("track")).strip().lower() == "raw_eager"


def _is_runtime_record(value: StackValue | None) -> TypeGuard[Mapping[str, StackValue]]:
    return isinstance(value, Mapping)


def _runtime_record(value: StackValue | None) -> Mapping[str, StackValue]:
    if not value:
        return {}
    if _is_runtime_record(value):
        return value
    raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")


def _int_slot(value: int | None, current: Slot[int]) -> Slot[int]:
    return current if value is None else Slot.of(value)


def _declared_execution(
    declarations: Iterable[tuple[str, StackValue]], execution: OpExecutionContract,
) -> OpExecutionContract:
    """Decode the execution options still supplied by recurrent builder callers."""
    fields = dict(declarations)
    if not fields:
        return execution
    lowering, pointwise, recurrent = execution.lowering, execution.pointwise, execution.recurrent
    if isinstance(native_kind := fields.get("native_kind"), str) and native_kind:
        lowering = replace(lowering, native_kind=Slot.of(SymbolName(native_kind)))
    if isinstance(invocation := fields.get("invocation_class"), str):
        lowering = replace(lowering, invocation_class=Slot.of(op_enums.parse_invocation_class(invocation)))
    if isinstance(norm := fields.get("norm_kind"), str):
        pointwise = replace(pointwise, norm_type=Slot.of(op_enums.parse_norm_kind(norm)))
    if type(width := fields.get("norm_group_width")) is int:
        pointwise = replace(pointwise, reduction_width=Slot.of(width))
    norm_weight = fields.get("norm_has_weight")
    norm_bias = fields.get("norm_has_bias")
    gate = fields.get("gate_present")
    pointwise = replace(
        pointwise,
        norm_has_weight=Slot.of(norm_weight) if isinstance(norm_weight, bool) else pointwise.norm_has_weight,
        norm_has_bias=Slot.of(norm_bias) if isinstance(norm_bias, bool) else pointwise.norm_has_bias,
        gate_present=Slot.of(gate) if isinstance(gate, bool) else pointwise.gate_present,
    )
    if isinstance(kind := fields.get("recurrent_attention_kind"), str):
        recurrent = replace(recurrent, recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)))
    if isinstance(interleaved := fields.get("interleaved_qkvzba"), bool):
        kernels = replace(execution.kernels.value_or(KernelExecutionDeclarations()), interleaved_qkvzba=Slot.of(interleaved))
        execution = replace(execution, kernels=Slot.of(kernels))
    return replace(execution, lowering=lowering, pointwise=pointwise, recurrent=recurrent)


class BuilderCoordinates(TypedDict):
    stage: int
    layer: int
    requests: tuple[str, ...]
    phase: str


class _MatrixOptions(TypedDict, total=False):
    family: str
    semantic_family: str
    weight_count: int
    weight_rows: int
    weight_cols: int
    weight_bytes_override: Slot[float]
    semantic_shape: Slot[tuple[int, ...]]
    execution: OpExecutionContract
    ports: OpPortContract
    quant_contract: OpQuantContract
    sharding: OpShardingContract
    provenance: OpaqueProvenance
    activation_dtype: str
    output_dtype: str
    prequant_dtype: str
    notes: tuple[str, ...]


class _VectorOptions(TypedDict, total=False):
    dtype: str
    family: str
    semantic_family: str
    read_write: float
    shape: Slot[tuple[int, ...]]
    execution: OpExecutionContract
    ports: OpPortContract
    quant_contract: OpQuantContract
    sharding: OpShardingContract
    provenance: OpaqueProvenance
    hbm_bytes_override: Slot[float]
    read_bytes_override: Slot[float]
    write_bytes_override: Slot[float]
    vector_ops_override: Slot[float]
    returns: tuple[str, ...]
    notes: tuple[str, ...]


class Builder:
    l2_bytes: int

    def __init__(self, prefix: str, plan: LayerPlan, stage: int,
                 views: Iterable[RequestView], model: ModelSpec, mode: str) -> None:
        self.prefix, self.plan, self.model = prefix, plan, model
        self.common: BuilderCoordinates = {
            "stage": stage, "layer": plan.index,
            "requests": tuple(v.request_id for v in views), "phase": mode,
        }
        self.ops: list[OpSpec] = []

    @cached_property
    def quant(self) -> QuantSpec:
        # Vector-only callback builders have no model matrix representation.
        # Resolve per-layer projection precision only when a matrix needs it.
        return projection_quant(require_model_quant(self.model), self.plan)

    def add(self, op: OpSpec) -> str:
        self.ops.append(op)
        return op.op_id

    def matrix(self, name: str, deps: Iterable[str], m: int, n: int, k: int,
               category: str = "mla", *, metadata: StackPairs = (), **kwargs: Unpack[_MatrixOptions]) -> str:
        kwargs.setdefault("family", "gemm")
        kwargs["execution"] = _declared_execution(metadata, kwargs.get("execution", EMPTY_OP_EXECUTION_CONTRACT))
        return self.add(gemm_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), m=m, n=n, k=k,
            quant=self.quant, category=category, recipe=name, **self.common, **kwargs,
        ))

    def vector(self, name: str, deps: Iterable[str], elements: int, operations: float,
               *, metadata: StackPairs = (), **kwargs: Unpack[_VectorOptions]) -> str:
        op_id, dependencies = self.prefix + "." + name, tuple(deps)
        kwargs.setdefault("dtype", self.model.activation_dtype)
        kwargs.setdefault("family", "elementwise")
        kwargs["execution"] = _declared_execution(metadata, kwargs.get("execution", EMPTY_OP_EXECUTION_CONTRACT))
        return self.add(vector_op(
            op_id=op_id, deps=dependencies, elements=elements,
            ops_per_element=operations, recipe=name, **self.common, **kwargs,
        ))

    def parameter_view(self, name: str, shape: tuple[int, ...], dtype: str) -> str:
        """Reference an already resident parameter without issuing a kernel."""
        return self.work(
            name, (), shape, family="view", dtype=dtype,
            ports=OpPortContract(
                primary_output=Slot.of(PortName(name)),
                materialization=Slot.of("view"),
                source_input=Slot.of(PortName("model_parameter")),
            ),
        )

    def tensor_view(self, name: str, value: TensorValue) -> str:
        """Publish the shape and strides of a slice of an existing value."""
        layout = value.layout
        geometry = TensorGeometry(
            PortName("output"), dtype=Slot.of(DTypeCode(value.dtype)), shape=Slot.of(layout.shape),
            producer=Slot.of(NodeId(value.producer)), producer_port=Slot.of(PortName(str(value.output or "output"))),
            layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides, offset=layout.offset,
                storage_shape=Slot.of(layout.storage_shape),
            )),
        )
        return self.work(
            name, (value.producer,), layout.shape, family="view", dtype=value.dtype,
            ports=OpPortContract(
                tensor_outputs=(geometry,), alias_of=Slot.of(NodeId(value.producer)),
                materialized=Slot.of(False), materialization=Slot.of("view"),
            ),
        )

    def store(self, name: str, deps: Iterable[str], rows: int, row_bytes: float, dtype: str, *,
              cache_kind: op_enums.CacheKind) -> str:
        return self.add(cache_store_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), rows=rows,
            row_bytes=row_bytes, dtype=dtype, kind=cache_kind, recipe=name, **self.common,
        ))

    def communicate(self, name: str, deps: Iterable[str], volume: float, family: str,
                    axis: str = "tp", *, dtype: str | None = None,
                    shape: Iterable[int] | None = None,
                    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
                    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
                    pcp_peer_rows: int | None = None, source_stage: int | None = None,
                    destination_stage: int | None = None, comm_group_size: int | None = None,
                    local_tp_width: int | None = None, local_tp_stride: int | None = None,
                    steps: int | None = None, gdn_key_head_replication: int | None = None,
                    source: str = "") -> str:
        sharding = replace(
            sharding, group_axis=Slot.of(AxisName(axis)),
            pcp_peer_rows=_int_slot(pcp_peer_rows, sharding.pcp_peer_rows),
            source_stage=_int_slot(source_stage, sharding.source_stage),
            destination_stage=_int_slot(destination_stage, sharding.destination_stage),
            comm_group_size=_int_slot(comm_group_size, sharding.comm_group_size),
            local_tp_width=_int_slot(local_tp_width if local_tp_width is not None else gdn_key_head_replication, sharding.local_tp_width),
            local_tp_stride=_int_slot(local_tp_stride, sharding.local_tp_stride),
            steps=_int_slot(steps, sharding.steps),
        )
        if source:
            execution = replace(execution, lowering=replace(
                execution.lowering, source=Slot.of(DeclarationSource(name=name, path=source)),
            ))
        return self.add(comm_op(
            op_id=self.prefix + "." + name, deps=tuple(deps), link_bytes=volume,
            family=family, recipe=name, shape=(tuple(shape) if shape is not None else (ceil(volume),)),
            dtype=str(self.model.activation_dtype if dtype is None else dtype),
            sharding=sharding, execution=execution, **self.common,
        ))

    def work(self, name: str, deps: Iterable[str], shape: tuple[int, ...], *,
             flops: float = 0, matrix_flops: Iterable[tuple[str, float]] = (), vector: float = 0,
             read: float = 0, write: float = 0, hbm_read: float | None = None,
             family: str = "attention", dtype: str | None = None,
             recipe: str | None = None, metadata: Iterable[tuple[str, StackValue]] = (),
             ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
             execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
             provenance: OpaqueProvenance = EMPTY_PROVENANCE) -> str:
        # ``read`` is the operand-fetch service (MTE2).  ``hbm_read`` overrides
        # the external HBM component when one physical working set feeds many
        # private tile refills; it never changes the fetch service or output.
        hbm = read if hbm_read is None else hbm_read
        return self.add(OpSpec(
            op_id=self.prefix + "." + name, deps=tuple(deps), recipe=recipe or name, family=family,
            semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
            flops=flops, matrix_flops_typed=tuple(DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in matrix_flops), vector_ops=vector,
            hbm_bytes=hbm + write,
            mte2_bytes=read, mte3_bytes=write, dtype=dtype or self.model.compute_dtype,
            ports=ports, execution=_declared_execution(metadata, execution), provenance=provenance, **self.common,
        ))
