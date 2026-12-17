# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor descriptors and SSA LogicalOpNode output contracts.

[Role] Derive named output values, shapes, dtypes and layouts natively from
  ``LogicalOpNode`` SSA contracts.
[Invariants] Logical shapes, storage shapes and materialized writes retain
  their own meanings. Declared output and retained-port contracts take
  precedence over geometry derivation. Only one SSA core implementation exists.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Build immutable descriptors without mutating nodes.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import RetainedPortRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import AttentionSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.contracts import LoweringRole
from mindie_agent.sim.prediction.values.contracts import LoweringValue as LoweringValue
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue, parse_tensor_binding_kind

_NO_OUTPUT_KINDS = frozenset({"barrier", "token_commit", "recover_ssm_commit", "event", "iteration_input"})
_ATTENTION_OUTPUT_KINDS = frozenset({"attention", "mla", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv"})
_NON_QUERY_OUTPUTS = frozenset({"kv_cache", "cache", "k_cache", "v_cache", "indices", "topk_ids", "metadata"})
_NON_QUERY_DEP_SUFFIXES = (".cache", ".kv_store", ".kv_cache", ".topk", ".index", ".metadata", ".gbsa_metadata")
_NO_OPERAND_DECLARATION = OperandExecutionDeclaration()


def _strip_port_prefix(op_id: str, name: str) -> str:
    prefix = f"{op_id}."
    return name[len(prefix):] if name.startswith(prefix) else name


def _node_local_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return node.execution.matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k)
    return node.logical_outputs[0].shape if node.logical_outputs else (node.logical_inputs[0].shape if node.logical_inputs else ())


def _node_dtype(node: LogicalOpNode) -> str:
    return node.logical_outputs[0].dtype.value if node.logical_outputs else (node.logical_inputs[0].dtype.value if node.logical_inputs else "")


def _node_mte3_bytes(node: LogicalOpNode) -> float:
    work = node.execution.lowering.resource_work
    return float(work.value.mte3_bytes) if work.present and work.value.mte3_bytes > 0.0 else float(sum(s.logical_bytes for s in node.logical_outputs))


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    stride, strides = 1, []
    for size in reversed(shape):
        strides.append(stride)
        stride *= max(1, size)
    return tuple(reversed(strides))


def typed_value(
    *, producer: str, dtype: str, shape: Iterable[int],
    output: str | int, role: LoweringRole, source: str, quant: str = "",
    materialized: bool = True, layout_kind: str = "strided", storage: str = "",
    alias_of: str = "", state_version: int | None = None, binding: str = "static",
    binding_name: str = "", storage_shape: Iterable[int] | None = None,
    write_bytes: float | None = None, declared_bytes: float | None = None,
    contract: str = "", layout: TensorLayout | None = None,
    strides: Sequence[int] | None = None, offset: int = 0, semantic_producer: str = "",
    semantic_output: str | int = "", layout_name: str = "", source_format: str = "",
    consumer_field: str = "",
) -> LoweringValue:
    """Build a validated SSA descriptor with independent payload and storage extents."""
    if not isinstance(dtype, str) or not dtype:
        raise ModelingError(f"typed_value_dtype_required:{producer}:{output}")
    logical = tuple(shape)
    physical = tuple(storage_shape) if storage_shape else logical
    if any(s < 0 for s in logical) or (physical is not logical and any(s < 0 for s in physical)):
        raise ModelingError(f"typed_value_shape_negative:{producer}:{output}")
    if source == "physical_operand" and output == "prefix_out" and len(physical) == 2:
        physical = (math.prod(physical),)
    if len(physical) < len(logical) and math.prod(physical) != math.prod(logical):
        physical = logical
    if layout is not None:
        if any(s < 0 for s in layout.shape) or any(s < 0 for s in layout.storage_shape):
            raise ModelingError(f"typed_value_shape_negative:{producer}:{output}")
        logical, strides, offset = layout.shape, layout.strides, layout.offset
        physical = layout.storage_shape or physical
    strides = _contiguous_strides(logical) if strides is None else tuple(strides)
    if len(strides) != len(logical):
        raise ModelingError(f"typed_value_strides_rank_mismatch:{producer}:{output}")
    if not layout_kind:
        raise ValueError("tensor_value_layout_kind_requires_nonempty_string")
    value = TensorValue(
        producer=producer, dtype=parse_dtype_code(dtype),
        layout=TensorLayout(logical, strides, offset, physical if len(physical) == len(logical) else logical),
        output=output, quant=quant, layout_kind=op_enums.parse_operand_layout_kind(layout_kind), storage=storage,
        alias_of=alias_of, state_version=Slot.of(state_version) if state_version is not None else EMPTY_SLOT,
        binding=parse_tensor_binding_kind(binding), binding_name=binding_name,
    )
    item_bytes = dtype_bytes(value.dtype)
    logical_bytes = math.prod(logical) * item_bytes
    storage_bytes = logical_bytes if physical is logical else math.prod(physical) * item_bytes
    if write_bytes is None and materialized:
        write_bytes = logical_bytes
    return LoweringValue(
        value_id=f"{producer}.{output}", producer=value.producer, output=value.output, dtype=value.dtype,
        logical_shape=logical, storage_shape=physical, layout=value.layout, layout_kind=value.layout_kind,
        bytes=logical_bytes, storage_bytes=storage_bytes, materialized=materialized, role=role, source=source,
        semantic_producer=semantic_producer or producer, semantic_output=output if semantic_output == "" else semantic_output,
        layout_name=layout_name, quant=value.quant, storage=value.storage, alias_of=value.alias_of,
        state_version=value.state_version, binding=value.binding, binding_name=value.binding_name, contract=contract,
        write_bytes=Slot.of(float(write_bytes)) if write_bytes is not None else EMPTY_SLOT,
        declared_bytes=Slot.of(float(declared_bytes)) if declared_bytes is not None else EMPTY_SLOT,
        source_format=source_format, consumer_field=consumer_field,
    )


def _row_shape_logical(node: LogicalOpNode, shape: Sequence[int], *, query_output: bool = False) -> tuple[tuple[int, ...], tuple[int, ...]]:
    storage, cap, ops = tuple(shape), node.capture, node.execution.operands
    active = cap.value.graph_active_query_rows.value_or(-1) if cap.present else -1
    physical = cap.value.graph_physical_query_rows.value_or(-1) if cap.present else -1
    segmented = ops.present and bool(ops.value.activation_input_segments)
    if (storage and 0 <= active <= physical and storage[0] == physical
            and (query_output or (not node.execution.token_work.expected_rows.present and not node.execution.moe.routing_basis.present))
            and not node.quant.packed_layout.present and not segmented):
        return (active, *storage[1:]), storage
    return storage, storage


def _captured_storage(
    node: LogicalOpNode, logical: tuple[int, ...], storage: tuple[int, ...],
) -> tuple[int, ...]:
    """Allocate query-row buffers for a full replay without changing valid SSA rows."""
    if not node.capture.present or not logical or storage != logical or node.ports.alias_of.present:
        return storage
    cap = node.capture.value
    active, padded = cap.graph_active_query_rows.value_or(0), cap.graph_physical_query_rows.value_or(0)
    if not cap.graph_captured.value_or(False) or not 0 < active == logical[0] < padded:
        return storage
    # Routed, segmented and packed tensors have their own, independent
    # domains. A coincident number of rows does not make them queries.
    ex = node.execution
    if (ex.moe.routing_basis.present or ex.moe.routing_realization.present or node.quant.packed_layout.present
            or ex.operands.present and ex.operands.value.activation_input_segments):
        return storage
    family = node.semantic_kind
    query_rows = (
        family == "gemm" and node.layer_idx >= 0 and not (ex.matrix.present and ex.matrix.value.grouped.present)
        or family in {"gqa", "attention"} and len(logical) == 3
        or family in {"rmsnorm", "add_rmsnorm", "swiglu"} and len(logical) == 2 and not ex.moe.ffn_category.present
        or family in {"allreduce", "tp_allreduce"} and len(logical) >= 2 and node.sharding.group_axis.present and node.sharding.group_axis.value.value == "tp"
        or family == "elementwise" and len(logical) >= 2 and node.sharding.quantized_allreduce.value_or(False)
        or family == "tensor_copy" and ex.rewrite.present and ex.rewrite.value.owner_id.present
        or family in {"quantize", "dequant_swiglu_quant", "router", "sigmoid", "mul"}
        and ex.moe.ffn_category.present and ex.moe.ffn_category.value in {"dense_mlp", "shared_expert"}
    )
    return (padded, *logical[1:]) if query_rows else storage


def _primary_output_name_logical(node: LogicalOpNode) -> str:
    if node.ports.primary_output.present:
        return node.ports.primary_output.value.value
    if node.semantic_kind in {"quantize", "rmsnorm_quant", "add_rmsnorm_quant"}:
        return "payload"
    return "norm" if node.semantic_kind in {"rmsnorm", "add_rmsnorm", "layernorm", "normalization"} else "output"


def _row_geometry_logical(node: LogicalOpNode) -> tuple[int, ...]:
    shape, route, ffn_role = _node_local_shape(node), node.execution.moe.moe_init_routing, node.execution.moe.ffn_role
    width = route.value.width if route.present and route.value.width.present else node.execution.pointwise.hidden_size
    if (ffn_role == Slot.of("route_pack") or node.semantic_kind == "moe_init_routing" or route.present) and len(shape) == 2 and width.present:
        return math.prod(shape), width.value
    if (ffn_role == Slot.of("route_unpack") or "moe_weighted_unpermute" in node.execution.fusion.semantic_effects) and len(shape) == 3:
        return (shape[0], shape[-1])
    return shape[:2] if node.execution.lowering.program_kind.text_or("") == "matmul" and len(shape) >= 2 else shape


def _declared_output_geometry_logical(node: LogicalOpNode) -> tuple[tuple[int, ...] | None, TensorLayoutDeclaration | None, str]:
    ports = node.ports
    if ports.output_shape.present:
        lay = ports.output_layout.value if ports.output_layout.present else None
        return ports.output_shape.value, lay, lay.format if lay is not None else ""
    attn = node.execution.attention.attention_tensor_view
    if attn.present and attn.value.output.present and attn.value.output.value.shape.present:
        out = attn.value.output.value
        lay = out.layout.value if out.layout.present else None
        lname = (lay.format if lay is not None and lay.format else "") or (
            attn.value.query_layout.text_or("") if attn.value.kind.text_or("") in {"", "paged_gqa"} else ""
        )
        return out.shape.value, lay, lname
    for slot in (ports.output_layout, ports.target_layout):
        if slot.present and slot.value.shape.present:
            return slot.value.shape.value, slot.value, slot.value.format
    return None, None, ""


def _native_kind_logical(node: LogicalOpNode) -> str:
    if node.execution.lowering.native_kind.present:
        return node.execution.lowering.native_kind.value.value
    return node.logical_attrs.native_kind.value.value if node.logical_attrs.native_kind.present else ""


def _project_output_storage_logical(
    node: LogicalOpNode, logical: tuple[int, ...], storage: tuple[int, ...], declared_layout: Slot[TensorLayoutDeclaration],
) -> tuple[int, ...]:
    if declared_layout.present and declared_layout.value.storage_shape.present:
        ds = declared_layout.value.storage_shape.value
        if ds and (math.prod(ds) >= math.prod(storage) or math.prod(ds) == math.prod(logical)):
            storage = ds
    elif node.semantic_kind == "rotary" and node.ports.native_tensor_view.present and node.ports.native_tensor_view.value.shape.present:
        nv = node.ports.native_tensor_view.value.shape.value
        if nv and math.prod(nv) == math.prod(storage):
            storage = nv
    ni = node.execution.lowering.native_implementation
    if ni.present and ni.value.outputs and ni.value.outputs[0].shape.present:
        no = ni.value.outputs[0].shape.value
        if no and math.prod(no) == math.prod(storage):
            storage = no
    nk = _native_kind_logical(node)
    if node.semantic_kind == "mhc" and len(storage) == 2:
        hc_role = node.execution.pointwise.hc_role.text_or("")
        if hc_role in {"post_mix", "post_fused"}:
            hc, h = node.execution.pointwise.hc_mult.value_or(0), node.execution.pointwise.hidden_size.value_or(0)
            if hc > 1 and h > 0 and storage[1] == hc * h:
                return (1, storage[0], hc, h)
        elif hc_role in {"gate_mix", "text_gated_residual"}:
            return (1, storage[0], storage[1])
    if (node.semantic_kind == "attn_res_prefix" and nk.endswith("AttnResFwd") and len(storage) == 2) or (nk.endswith("RecurrentKda") and len(storage) >= 2):
        return (math.prod(storage),)
    return (storage[0], 1, storage[1]) if nk.endswith(("LightningIndexer", "LightningIndexerV2")) and len(storage) == 2 else storage


def index_selection_value_logical(node: LogicalOpNode, primary: LoweringValue) -> LoweringValue:
    """Expose the selected index tensor of a fused score-and-select LogicalOpNode."""
    selection = node.quant.selection_output_dtype
    if not selection.present or selection.value == primary.dtype:
        return primary
    rows = node.execution.attention.query_rows.value_or(
        node.ports.tensor_outputs[0].shape.value[0]
        if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present and node.ports.tensor_outputs[0].shape.value
        else _node_local_shape(node)[0],
    )
    ops = node.execution.operands
    width = (ops.value.selection_capacity.value_or(0) if ops.present else 0) or max(
        (r.tokens for r in node.execution.token_work.selected_tokens_by_request), default=0,
    )
    return typed_value(
        producer=node.op_id, dtype=selection.value, shape=(rows, width), output=primary.output,
        role="selection_indices", source=f"{node.op_id}:selection_output_dtype",
        materialized=True, write_bytes=_node_mte3_bytes(node),
    )


def transpose_batch_view(node: LogicalOpNode) -> bool:
    """The two transpose BMM entrypoints share the same permuted data views."""
    native = node.execution.lowering.native_implementation
    return native.present and (
        native.value.implementation.value_or("") == "TransposeBatchMatMul"
        or any(kind in {"TransposeBatchMatMul", "TransposeQuantBatchMatMul"} for kind in native.value.native_kinds)
    )


def batched_matrix_weight_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if not transpose_batch_view(node):
        return ()
    native = node.execution.lowering.native_implementation.value
    views = (*node.ports.native_tensor_views, *node.ports.tensor_inputs, *native.inputs)
    return next((v.shape.value for v in views if v.port.value == "weight" and v.shape.present and len(v.shape.value) == 3), ())


def project_matmul_input_view_logical(node: LogicalOpNode, value: LoweringValue, storage: tuple[int, ...]) -> LoweringValue:
    """Project primary matmul activation of a LogicalOpNode to its declared 3D/2D view."""
    p_storage = value.storage_shape
    if not p_storage or (p_numel := math.prod(p_storage)) <= 0:
        return value
    ni = node.execution.lowering.native_implementation
    for target in (
        node.ports.tensor_inputs[0].shape.value if node.ports.tensor_inputs and node.ports.tensor_inputs[0].shape.present else (),
        ni.value.inputs[0].shape.value if ni.present and ni.value.inputs and ni.value.inputs[0].shape.present else (),
        storage,
    ):
        if target and math.prod(target) == p_numel:
            return replace(value, storage_shape=target) if target != p_storage else value
    # A captured TND producer and the following 2D projection share the
    # padded backing, while the projection consumes only live token rows.
    if (len(p_storage) == 3 and len(storage) == 2 and p_storage[0] > storage[0]
            and p_storage[1] * p_storage[2] == storage[1]
            and _captured_storage(node, storage, storage)[0] == p_storage[0]):
        return replace(value, storage_shape=(p_storage[0], storage[1]))
    return value


def _consumer_view_target_logical(
    node: LogicalOpNode, p_storage: tuple[int, ...], p_numel: int, storage: tuple[int, ...],
) -> tuple[int, ...]:
    nk = _native_kind_logical(node)
    if node.semantic_kind == "mhc":
        hc_role = node.execution.pointwise.hc_role.text_or("")
        if hc_role in {"post_mix", "post_fused", "gate_mix", "text_gated_residual"} and len(p_storage) == 2:
            return (1, p_storage[0], p_storage[1])
        if hc_role in {"pre_mix", "pre_fused"}:
            hc, h = node.execution.pointwise.hc_mult.value_or(0), node.execution.pointwise.hidden_size.value_or(0)
            if hc > 1 and h > 0 and p_numel % (hc * h) == 0:
                return (p_numel // (hc * h), hc, h)
    if node.ports.native_tensor_view.present and node.ports.native_tensor_view.value.shape.present:
        return node.ports.native_tensor_view.value.shape.value
    if node.semantic_kind == "rmsnorm":
        out_geom = _declared_output_geometry_logical(node)[0]
        if out_geom is None and node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present:
            out_geom = node.ports.tensor_outputs[0].shape.value
        return out_geom or storage
    if node.semantic_kind == "mc2_protocol" and len(p_storage) == 3 and p_storage[0] == 1:
        return (p_storage[1], p_storage[2])
    if node.semantic_kind in {"quantize", "mc2_protocol"} and storage:
        return storage
    if ((node.semantic_kind == "recurrent_vector" and node.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn"
         and not node.execution.recurrent.recover_ssm.value_or(False) and len(p_storage) == 2)
            or (nk.endswith("RecurrentKda") and len(p_storage) >= 2)):
        return (p_numel,)
    return ()


def project_consumer_input_views_logical(
    node: LogicalOpNode, values: tuple[LoweringValue, ...], storage: tuple[int, ...],
) -> tuple[LoweringValue, ...]:
    """Return zero-copy consumer views without changing other uses of the producer."""
    if not values:
        return values
    if node.semantic_kind == "attention":
        q_idx = next(
            (i for i, v in enumerate(values) if v.consumer_field == "query" or v.output == "query"),
            next((i for i, v in enumerate(values)
                  if v.output not in _NON_QUERY_OUTPUTS and not v.producer.endswith(_NON_QUERY_DEP_SUFFIXES)), 0),
        )
        if q_idx > 0:
            values = (values[q_idx], *values[:q_idx], *values[q_idx + 1:])
        atv = node.execution.attention.attention_tensor_view
        if atv.present and atv.value.query.present and atv.value.query.value.shape.present:
            qs, vs = atv.value.query.value.shape.value, values[0].storage_shape
            if qs and vs and qs != vs and (math.prod(qs) == math.prod(vs) or qs[0] == vs[0]):
                return (replace(values[0], storage_shape=qs), *values[1:])
        return values
    p_storage = values[0].storage_shape
    if node.execution.moe.ffn_role == Slot.of("shared_gate") and len(values) >= 2:
        if values[1].storage_shape[-1:] == (1,) and p_storage and p_storage[-1] > 1:
            return (values[1], values[0], *values[2:])
        return values
    if not p_storage or (p_numel := math.prod(p_storage)) <= 0:
        return values
    if (node.semantic_kind in {"causal_conv", "short_convolution", "cast"}
            and len(storage) == 2 and len(p_storage) == 2 and storage[0] == p_storage[0] and 0 < storage[1] < p_storage[1]):
        return (replace(values[0], storage_shape=storage), *values[1:])
    target = _consumer_view_target_logical(node, p_storage, p_numel, storage)
    if target and target != p_storage and math.prod(target) == p_numel:
        return (replace(values[0], storage_shape=target), *values[1:])
    return values


def _retained_output_logical(
    node: LogicalOpNode, port: RetainedPortRecord, materialized: bool,
) -> LoweringValue:
    shape = port.shape
    if node.semantic_kind in {"add_rmsnorm", "add_rmsnorm_quant"} and port.port_id.value == "residual" and len(shape) == 1:
        residual = _node_local_shape(node)
        if len(residual) > 1 and math.prod(residual) == math.prod(shape):
            shape = residual
    return typed_value(
        producer=node.op_id, output=port.port_id.value, dtype=port.dtype, shape=shape,
        layout_name=port.layout, role="declared_output", source=node.op_id, materialized=materialized,
        declared_bytes=port.storage_bytes.value if port.storage_bytes.present else None,
    )


def _geometry_output_logical(
    node: LogicalOpNode, geometry: TensorGeometry, materialized: bool, *, is_primary: bool = False,
) -> LoweringValue:
    shape = geometry.shape.value if geometry.shape.present else _node_local_shape(node)
    lay = geometry.layout.value if geometry.layout.present else None
    logical, storage = _row_shape_logical(node, shape) if lay is None else (lay.shape.value_or(shape), lay.storage_shape.value_or(lay.shape.value_or(shape)))
    if is_primary or geometry.port.value == _primary_output_name_logical(node):
        storage = _project_output_storage_logical(node, logical, storage, Slot.of(lay) if lay is not None else node.ports.output_layout)
    if materialized and not geometry.data_version.present and not geometry.storage_bytes.present:
        storage = _captured_storage(node, logical, storage)
    ver = geometry.data_version.value if geometry.data_version.present else None
    val = typed_value(
        producer=node.op_id, output=geometry.port.value,
        dtype=geometry.dtype.value.value if geometry.dtype.present else _node_dtype(node),
        shape=logical, storage_shape=storage, strides=(lay.strides or None) if lay is not None else None,
        offset=lay.offset if lay is not None else 0, layout_name=lay.format if lay is not None else "",
        materialized=materialized, role="output", source=f"{node.op_id}:tensor_outputs",
        semantic_producer=geometry.producer.value.value if geometry.producer.present else node.op_id,
        state_version=ver if isinstance(ver, int) else None,
    )
    if geometry.storage_bytes.present:
        val = replace(val, storage_bytes=float(geometry.storage_bytes.value))
    if materialized and geometry.data_version.present:
        # A versioned output can publish more initialized rows than it just wrote.
        # Its accessible payload and its per-invocation write footprint are independent.
        for binding in node.port_geometries:
            if binding.port != geometry.port or binding.direction != "output":
                continue
            declared = binding.geometry
            backing, access = declared.allocated_storage, declared.step_access_footprint
            if backing.storage_scope != "transient_activation" or not backing.pool_id.present:
                continue
            if access.access_mode != "write" or declared.logical.dims != logical or backing.allocated_elements != math.prod(storage):
                raise ModelingError(f"versioned_output_geometry_mismatch:{node.op_id}:{geometry.port.value}")
            # Affine consumers use the allocation identity across all generations.
            pool = backing.pool_id.value.value
            written = math.ceil(access.accessed_elements * dtype_bytes(access.dtype)) * access.read_write_passes
            val = replace(val, storage=pool, alias_of=pool if pool != val.value_id else "", write_bytes=Slot.of(float(written)))
    return val


def _native_ssa_outputs(node: LogicalOpNode, materialized: bool | None) -> tuple[LoweringValue, ...]:
    is_mat = node.ports.materialized.value_or(True) if materialized is None else materialized
    is_unpack = node.execution.moe.ffn_role == Slot.of("route_unpack") or "moe_weighted_unpermute" in node.execution.fusion.semantic_effects
    quantization, alias_of = node.quant.quantization_scope.text_or(""), node.ports.alias_of.value.value if node.ports.alias_of.present else ""
    storage_mode, source_fmt = node.execution.memory.storage_mode.text_or(""), node.quant.input_format.text_or("")
    operands = node.execution.operands.value_or(_NO_OPERAND_DECLARATION)
    decl_geom, decl_lay, decl_layout_name = _declared_output_geometry_logical(node)
    layout_kind: op_enums.OperandLayoutKind = (
        operands.output_layout_kind.value if operands.output_layout_kind.present else "strided"
    )
    layout_name = (
        decl_layout_name
        or (decl_lay.format if decl_lay is not None else "")
        or operands.output_layout_name.text_or("")
        or operands.semantic_layout.text_or("")
    )
    out: list[LoweringValue] = []
    for idx, spec in enumerate(node.logical_outputs):
        pname = _strip_port_prefix(node.op_id, spec.name)
        base_sh = spec.shape
        if idx == 0:
            if decl_geom is not None:
                base_sh = decl_geom
            elif is_unpack and len(spec.shape) == 3:
                base_sh = (spec.shape[0], spec.shape[-1])
        logical, storage = _row_shape_logical(node, base_sh, query_output=(idx == 0 and is_unpack))
        if idx == 0:
            storage = _project_output_storage_logical(node, logical, storage, Slot.of(decl_lay) if decl_lay is not None else node.ports.output_layout)
            if decl_lay is not None:
                logical, storage = decl_lay.shape.value_or(logical), decl_lay.storage_shape.value_or(storage)
        if is_mat:
            storage = _captured_storage(node, logical, storage)
        role: LoweringRole = "activation" if idx == 0 else ("scale" if pname in {"activation_scales", "index_scales"} else ("auxiliary" if pname in {"rstd", "lse"} else "declared_output"))
        wb = (
            (float(math.prod(storage) * dtype_bytes(spec.dtype.value)) if logical != spec.shape else float(spec.logical_bytes))
            if is_mat else None
        )
        out.append(typed_value(
            producer=node.op_id, dtype=spec.dtype.value, shape=logical, storage_shape=storage, output=pname, role=role,
            source=f"{node.op_id}:logical_outputs", quant=quantization if idx == 0 else "", materialized=is_mat,
            layout_kind=layout_kind if idx == 0 else "strided",
            write_bytes=wb, declared_bytes=float(spec.logical_bytes),
            alias_of=alias_of if idx == 0 else "", storage=storage_mode if idx == 0 else "",
            strides=(decl_lay.strides or None) if (idx == 0 and decl_lay is not None) else None,
            offset=decl_lay.offset if (idx == 0 and decl_lay is not None) else 0,
            layout_name=layout_name if idx == 0 else "",
            source_format=source_fmt if idx == 0 else "", contract="logical_ssa_output",
        ))
    return tuple(out)


def _secondary_return_value(
    node: LogicalOpNode, returned: str, *, logical: tuple[int, ...], storage: tuple[int, ...],
    local_shape: tuple[int, ...], dtype: str, node_dtype: str, is_route_pack: bool,
    operands: OperandExecutionDeclaration, materialized: bool,
) -> LoweringValue:
    quant, src = node.quant, f"{node.op_id}:returns.{returned}"
    if returned == "activation_scales":
        if not (scale_dtype := quant.activation_scale_format.text_or("").strip()):
            raise ModelingError(f"typed_output_scale_dtype_required:{node.op_id}")
        l_sc, st_sc = _row_shape_logical(node, quant.activation_scale_shape.value_or((logical[0], 1) if logical else ()))
        return typed_value(producer=node.op_id, dtype=scale_dtype, shape=l_sc, storage_shape=st_sc, output=returned, role="scale", source=src, materialized=materialized, write_bytes=next(iter(quant.activation_scale_bytes.entries), None), contract="declared_scale_value")
    if returned == "rstd" or (returned == "lse" and node.semantic_kind == "attention"):
        a_sh = ((logical[0] if logical else 0),) if returned == "rstd" else logical[:-1]
        a_st = ((storage[0],) if storage else a_sh) if returned == "rstd" else storage[:-1]
        return typed_value(producer=node.op_id, dtype="fp32", shape=a_sh, storage_shape=a_st, output=returned, role="auxiliary", source=src, materialized=materialized, contract="declared_auxiliary_value")
    if returned == "index_scales" and quant.scale_shape.present:
        if not (idx_dtype := quant.scale_format.text_or("")) or idx_dtype == "none":
            raise ModelingError(f"typed_output_scale_dtype_required:{node.op_id}")
        s_shape = quant.scale_shape.value
        return typed_value(producer=node.op_id, dtype=idx_dtype, shape=s_shape, storage_shape=quant.native_scale_shape.value_or(s_shape), output=returned, role="scale", source=src, materialized=materialized, contract="declared_scale_value")
    r_shape = storage
    if is_route_pack:
        if returned in {"inverse_indices", "expanded_row_idx"}:
            r_shape = (math.prod(local_shape[:2]),)
        elif returned == "expert_tokens_count":
            tr = node.execution.transport
            r_shape = (len(tr.value.local_expert_rows.value_or(()) if tr.present else ()) or node.execution.moe.num_experts.value_or(0),)
    ret_logical, ret_storage = _row_shape_logical(node, r_shape)
    res_dt = (
        operands.residual_format.text_or("")
        or quant.input_format.text_or("")
        or (quant.activation_format.value.value if quant.activation_format.present else "")
        or node_dtype
    )
    ret_dtype = (
        res_dt if returned == "residual"
        else (quant.topk_ids_dtype.value.value if quant.topk_ids_dtype.present else "int32") if returned == "ids"
        else operands.inverse_index_dtype.value_or(DTypeCode.INT32) if returned == "inverse_indices"
        else "int32" if returned == "expanded_row_idx"
        else "int64" if returned == "expert_tokens_count"
        else quant.router_weight_dtype.value.value if returned == "weights" and quant.router_weight_dtype.present
        else dtype
    )
    write = operands.write_bytes
    ret_wb = next((i.bytes for i in write.value if i.port.value == returned), None) if write.present and isinstance(write.value, tuple) else None
    if returned == "inverse_indices" and ret_wb is None:
        ret_wb = next(iter(operands.inverse_index_bytes.entries), None)
    return typed_value(
        producer=node.op_id, dtype=ret_dtype, shape=ret_logical, storage_shape=ret_storage, output=returned,
        role="declared_output", source=src, materialized=materialized, write_bytes=ret_wb, contract="declared_return_value",
    )


def produced_values_logical(
    node: LogicalOpNode, *, materialized: bool | None = None,
) -> tuple[LoweringValue, ...]:
    """All actual values written by ``node``, with logical and storage shapes.

    [Cohesive-Pipeline] Single-pass SSA output-value derivation across operator
    families, retained ports, and quantized layouts.
    """
    quant, ports = node.quant, node.ports
    if ports.tensor_outputs:
        writes = ports.materialized.value_or(True) if materialized is None else materialized
        outputs = tuple(_geometry_output_logical(node, g, writes, is_primary=(i == 0)) for i, g in enumerate(ports.tensor_outputs))
        if node.semantic_kind == "native_fusion" and len(outputs) >= 2 and outputs[0].output == "norm" and outputs[1].output == "output__0":
            outputs = (outputs[1], outputs[0], *outputs[2:])
        return outputs
    if ports.retained_ports.present and ports.retained_ports.value:
        writes = True if materialized is None else materialized
        return tuple(_retained_output_logical(node, port, writes) for port in ports.retained_ports.value)
    if node.logical_outputs:
        return _native_ssa_outputs(node, materialized)
    local_shape, node_dtype, mte3_bytes = _node_local_shape(node), _node_dtype(node), _node_mte3_bytes(node)
    returns = tuple(s.name for s in node.logical_outputs[1:])
    if ((node.semantic_kind in _NO_OUTPUT_KINDS or node.op_id == "iteration_input") and not node_dtype and not mte3_bytes
            and not returns and not quant.output_format.present and not quant.output_dtype.present):
        return ()
    geometry, declared_layout, declared_layout_name = _declared_output_geometry_logical(node)
    if geometry is None and len(local_shape) == 5 and (
        node.execution.attention.sequences_include_query.value_or(False)
        or node.execution.attention.unabsorbed_mla_prefill.value_or(False)
        or node.execution.attention.kv_lora_rank.present
    ):
        geometry = (local_shape[0], local_shape[2], local_shape[4])
    if geometry is None and node.semantic_kind == "attention" and len(local_shape) == 4 and local_shape[0] and local_shape[2] and mte3_bytes:
        geometry = (local_shape[0], local_shape[2], int(mte3_bytes / (local_shape[0] * local_shape[2] * dtype_bytes(node_dtype))))
    geometry = geometry or _row_geometry_logical(node)
    if not geometry and node.semantic_kind in _ATTENTION_OUTPUT_KINDS:
        contract = node.execution.attention.attention_contract
        if contract.present and not contract.value.geometry.prolog.present:
            ag = contract.value.geometry
            if ag.query_tokens and ag.num_q_heads and ag.v_head_dim:
                geometry = (ag.query_tokens, ag.num_q_heads, ag.v_head_dim)
        elif node.semantics.present and isinstance(node.semantics.value, AttentionSemantics):
            sem, q_rows = node.semantics.value, node.execution.attention.query_rows.value_or(local_shape[0] if local_shape else 0)
            if q_rows and sem.q_heads_local and sem.v_head_dim:
                geometry = (q_rows, sem.q_heads_local, sem.v_head_dim)
    if not geometry:
        return ()
    operands, ffn_role = node.execution.operands.value_or(_NO_OPERAND_DECLARATION), node.execution.moe.ffn_role
    is_route_pack = ffn_role == Slot.of("route_pack") or node.semantic_kind == "moe_init_routing" or node.execution.moe.moe_init_routing.present
    is_route_unpack = ffn_role == Slot.of("route_unpack") or "moe_weighted_unpermute" in node.execution.fusion.semantic_effects
    logical, storage = _row_shape_logical(node, geometry, query_output=is_route_unpack)
    storage = _project_output_storage_logical(node, logical, storage, Slot.of(declared_layout) if declared_layout is not None else EMPTY_SLOT)
    meta_out = (quant.output_format.text_or("") or (quant.output_dtype.value.value if quant.output_dtype.present else "")).strip()
    if not (dtype := meta_out or node_dtype.strip()):
        raise ModelingError(f"typed_output_primary_dtype_unresolved:{node.op_id}")
    if node.execution.moe.router_topk_mode == Slot.of("expert_topk") and quant.topk_ids_dtype.present:
        dtype = quant.topk_ids_dtype.value.value
    name = _primary_output_name_logical(node)
    layout_kind: op_enums.OperandLayoutKind = operands.output_layout_kind.value if operands.output_layout_kind.present else "strided"
    layout_name = (declared_layout_name or (declared_layout.format if declared_layout is not None else "")
                   or operands.output_layout_name.text_or("") or operands.semantic_layout.text_or(""))
    is_mat = ports.materialized.value_or(True) if materialized is None else materialized
    exhaustive = bool(returns) and ports.output_count.value_or(0) == len(returns) and not ports.primary_output.present and name not in returns
    sec_mat = is_mat if exhaustive else (True if materialized is None else materialized)
    if is_route_pack:
        if not {"inverse_indices", "expanded_row_idx"}.intersection(returns):
            returns = (*returns, "inverse_indices")
        if node.execution.moe.num_experts.value_or(0) and "expert_tokens_count" not in returns:
            returns = (*returns, "expert_tokens_count")
    secondary = [
        _secondary_return_value(
            node, ret, logical=logical, storage=storage, local_shape=local_shape, dtype=dtype, node_dtype=node_dtype,
            is_route_pack=is_route_pack, operands=operands, materialized=sec_mat,
        ) for ret in returns if exhaustive or ret != name
    ]
    if exhaustive:
        return tuple(secondary)
    secondary_wb = sum(i.write_bytes.value_or(0.0) for i in secondary)
    write_bytes = next(iter(operands.primary_write_bytes.entries), None)
    if write_bytes is None and operands.write_bytes.present:
        raw = operands.write_bytes.value
        write_bytes = (
            next((i.bytes for i in raw if i.port.value == name), None) if isinstance(raw, tuple)
            else (raw - secondary_wb if secondary_wb > 0.0 and mte3_bytes > 0.0 and math.isclose(raw, mte3_bytes) and raw >= secondary_wb else raw)
        )
    if declared_layout is not None:
        logical, storage = declared_layout.shape.value_or(logical), declared_layout.storage_shape.value_or(storage)
    if write_bytes is None and is_mat:
        write_bytes = math.prod(storage) * dtype_bytes(dtype)
    primary = typed_value(
        producer=node.op_id, dtype=dtype, shape=logical, storage_shape=storage, output=name, role="activation",
        source=f"{node.op_id}:output_format", quant=quant.quantization_scope.text_or(""), materialized=is_mat,
        layout_kind=layout_kind, write_bytes=write_bytes, declared_bytes=mte3_bytes,
        alias_of=ports.alias_of.value.value if ports.alias_of.present else "",
        storage=node.execution.memory.storage_mode.text_or(""),
        strides=(declared_layout.strides or None) if declared_layout is not None else None,
        offset=declared_layout.offset if declared_layout is not None else 0,
        layout_name=layout_name, source_format=quant.input_format.text_or(""), contract="operator_output_contract",
    )
    if operands.source_outputs.present:
        primary = replace(primary, source_outputs=operands.source_outputs)
    if node.semantic_kind == "tensor_copy" and not (ports.source_layout.present or ports.source_views or ports.target_layout.present or ports.output_layout.present):
        primary = replace(primary, layout_gap="missing_source_layout")
    return (primary, *secondary)


def rebind_op_precision_logical(
    node: LogicalOpNode, precision_abi: TensorPrecisionABI, *, primary_output: str | None = None,
    typed_outputs_contract: Sequence[LoweringValue] | None = None,
) -> LogicalOpNode:
    """Atomically rebind precision, quant, backing, and SSA output contracts on a LogicalOpNode."""
    if not isinstance(precision_abi, TensorPrecisionABI):
        raise ModelingError(f"rebind_op_precision_abi_required:{node.op_id}")
    ports = replace(node.ports, primary_output=Slot.of(PortName(primary_output))) if primary_output else node.ports
    p_num, p_sc = op_enums.parse_numeric_format, op_enums.parse_scale_format
    quant = replace(
        node.quant, precision_abi_signature=Slot.of(precision_abi.abi_signature), input_format=Slot.of(p_num(precision_abi.input_dtype)),
        weight_format=Slot.of(p_num(precision_abi.weight_dtype)) if precision_abi.weight_dtype else EMPTY_SLOT,
        output_format=Slot.of(p_num(precision_abi.output_dtype)) if precision_abi.output_dtype else EMPTY_SLOT,
        weight_scale_format=Slot.of(p_sc(precision_abi.weight_scale_dtype)) if precision_abi.weight_scale_dtype else EMPTY_SLOT,
        activation_scale_format=Slot.of(p_sc(precision_abi.act_scale_dtype)) if precision_abi.act_scale_dtype else EMPTY_SLOT,
        activation_scale_bytes=node.quant.activation_scale_bytes if precision_abi.act_scale_dtype else EMPTY_SLOT,
        activation_scale_shape=node.quant.activation_scale_shape if precision_abi.act_scale_dtype else EMPTY_SLOT,
        weight_scale_bytes=node.quant.weight_scale_bytes if precision_abi.weight_scale_dtype else EMPTY_SLOT,
        weight_scale_shape=node.quant.weight_scale_shape if precision_abi.weight_scale_dtype else EMPTY_SLOT,
    )
    next_outputs = node.logical_outputs
    if typed_outputs_contract is not None:
        geometries, specs = [], []
        for val in typed_outputs_contract:
            lay = TensorLayoutDeclaration(
                shape=Slot.of(val.logical_shape), strides=val.layout.strides, storage_shape=Slot.of(val.storage_shape),
                format=op_enums.parse_tensor_layout(val.layout_name) if val.layout_name else "", offset=val.layout.offset,
            )
            geometries.append(TensorGeometry(
                PortName(str(val.output)), Slot.of(val.dtype), Slot.of(val.logical_shape), layout=Slot.of(lay),
                storage_bytes=Slot.of(int(val.storage_bytes)), producer=Slot.of(NodeId(val.producer)) if val.producer else EMPTY_SLOT,
                data_version=val.state_version,
            ))
            specs.append(TensorSpec(str(val.output), val.logical_shape, val.dtype, round(val.bytes)))
        ports = replace(ports, tensor_outputs=tuple(geometries))
        next_outputs = tuple(specs)
    elif node.logical_outputs:
        pname = primary_output or _primary_output_name_logical(node)
        rebound = []
        for idx, spec in enumerate(node.logical_outputs):
            short = _strip_port_prefix(node.op_id, spec.name)
            ndt = parse_dtype_code(precision_abi.output_dtype) if (idx == 0 or short == pname) and precision_abi.output_dtype else (parse_dtype_code(precision_abi.act_scale_dtype) if short == "activation_scales" and precision_abi.act_scale_dtype else spec.dtype)
            rebound.append(TensorSpec(spec.name, spec.shape, ndt, int(round(math.prod(spec.shape) * dtype_bytes(ndt.value)))) if ndt != spec.dtype else spec)
        next_outputs = tuple(rebound)
    execution = node.execution
    if execution.matrix.present or precision_abi.weight_offset_dtype:
        decl, off = execution.matrix.value_or(MatrixExecutionDeclaration()), precision_abi.weight_offset_dtype
        backing = replace(decl.backing.value_or(MatrixBackingDeclaration()), weight_offset_format=Slot.of(op_enums.parse_weight_offset_format(off)) if off else EMPTY_SLOT)
        execution = replace(execution, matrix=Slot.of(replace(decl, backing=Slot.of(backing))))
    updated = replace(node, logical_outputs=next_outputs, ports=ports, quant=quant, execution=execution)
    produced_values_logical(updated)
    return updated
