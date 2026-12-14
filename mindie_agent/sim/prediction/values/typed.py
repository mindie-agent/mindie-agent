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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypeAlias, TypedDict

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import AttentionSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue, parse_tensor_binding_kind

if TYPE_CHECKING:
    from mindie_agent.sim.schema.tensors import TensorLayoutFields

_WireValue: TypeAlias = "JsonValue | None | Sequence[_WireValue] | Mapping[str, _WireValue]"
_NO_OUTPUT_KINDS = frozenset({"barrier", "token_commit", "recover_ssm_commit", "event", "iteration_input"})
_ATTENTION_OUTPUT_KINDS = frozenset({"attention", "mla", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv"})
_NON_QUERY_OUTPUTS = frozenset({"kv_cache", "cache", "k_cache", "v_cache", "indices", "topk_ids", "metadata"})
_NON_QUERY_DEP_SUFFIXES = (".cache", ".kv_store", ".kv_cache", ".topk", ".index", ".metadata", ".gbsa_metadata")
_NO_OPERAND_DECLARATION = OperandExecutionDeclaration()


class LoweringValue(TypedDict):
    value_id: str
    logical_shape: tuple[int, ...] | list[int]
    storage_shape: tuple[int, ...] | list[int]
    layout_kind: str
    dtype: str
    bytes: float
    storage_bytes: float
    role: _WireValue
    producer: str
    output: str | int
    materialized: bool
    layout_name: NotRequired[str]
    consumer_field: NotRequired[str | int]
    quant: NotRequired[str]
    transposed: NotRequired[bool]
    shape: NotRequired[list[int]]
    layout: NotRequired[TensorLayoutFields]
    storage: NotRequired[str]
    alias_of: NotRequired[str]
    state_version: NotRequired[int | None]
    binding: NotRequired[str]
    binding_name: NotRequired[str]
    source: NotRequired[_WireValue]
    contract: NotRequired[_WireValue]
    semantic_producer: NotRequired[_WireValue]
    semantic_output: NotRequired[_WireValue]
    write_bytes: NotRequired[float]
    declared_bytes: NotRequired[float]
    semantic_layout: NotRequired[str]
    source_format: NotRequired[str]
    source_outputs: NotRequired[tuple[_WireValue, ...]]
    source_layouts: NotRequired[tuple[_WireValue, ...]]
    layout_gap: NotRequired[str]
    access_shape: NotRequired[list[int]]
    read_elements: NotRequired[int]
    repeats: NotRequired[int]
    base_read_bytes: NotRequired[float | None]
    read_bytes: NotRequired[float]
    consumer: NotRequired[str]


if TYPE_CHECKING:
    _OutputContract: TypeAlias = Sequence[Mapping[str, _WireValue | TensorLayout | None] | LoweringValue]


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


def _field_items(value: _WireValue | None) -> Iterable[_WireValue]:
    if isinstance(value, (list, tuple, str, dict, FrozenJsonMapping)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _int_field(value: _WireValue | None) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _float_field(value: _WireValue | None) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _string_field(value: _WireValue | None, name: str) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"tensor_value_{name}_requires_string")


def _wire_field(value: _WireValue | TensorLayout | None) -> _WireValue | None:
    if isinstance(value, TensorLayout):
        raise TypeError("tensor layout is only valid in the layout field")
    return value


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    stride, strides = 1, []
    for size in reversed(shape):
        strides.append(stride)
        stride *= max(1, size)
    return tuple(reversed(strides))


def typed_value(
    *, producer: str, dtype: _WireValue | None, shape: Iterable[_WireValue],
    output: str | int, role: _WireValue, source: _WireValue, quant: str = "",
    materialized: bool = True, layout_kind: str = "strided", storage: str = "",
    alias_of: str = "", state_version: int | None = None, binding: str = "static",
    binding_name: str = "", storage_shape: Iterable[_WireValue] | None = None,
    write_bytes: _WireValue | None = None, declared_bytes: _WireValue | None = None,
    contract: _WireValue = "", layout: TensorLayout | str | Mapping[str, _WireValue] | None = None,
    strides: Sequence[int] | None = None, offset: int = 0, semantic_producer: _WireValue = "",
    semantic_output: _WireValue = "", layout_name: _WireValue = "", source_format: _WireValue = "",
) -> LoweringValue:
    """One explicit value descriptor, independent of operator-level dtype."""
    if not isinstance(dtype, str) or not dtype:
        raise ModelingError(f"typed_value_dtype_required:{producer}:{output}")
    logical = tuple(_int_field(size) for size in shape)
    physical = tuple(_int_field(s) for s in storage_shape) if storage_shape and not (type(shape) is tuple and storage_shape is shape) else logical
    if any(s < 0 for s in logical) or (physical is not logical and any(s < 0 for s in physical)):
        raise ModelingError(f"typed_value_shape_negative:{producer}:{output}")
    if source == "physical_operand" and output == "prefix_out" and len(physical) == 2:
        physical = (math.prod(physical),)
    if len(physical) < len(logical) and math.prod(physical) != math.prod(logical):
        physical = logical
    if isinstance(layout, str):
        layout_name, layout = layout_name or layout, None
    match layout:
        case TensorLayout():
            logical, strides, offset = tuple(int(s) for s in layout.shape), tuple(int(s) for s in layout.strides), int(layout.offset)
            physical = tuple(int(s) for s in (layout.storage_shape or physical))
        case Mapping():
            if not layout_name:
                layout_name = next((str(v) for k in ("layout_name", "semantic_layout", "name", "layout") if isinstance(v := layout.get(k), str) and v), "")
            logical = tuple(_int_field(i) for i in _field_items(layout.get("shape") or logical))
            strides = tuple(_int_field(i) for i in _field_items(layout.get("strides") or _contiguous_strides(logical)))
            raw_off = layout.get("offset")
            offset = _int_field(0 if raw_off is None else raw_off)
            physical = tuple(_int_field(i) for i in _field_items(layout.get("storage_shape") or physical))
    strides = _contiguous_strides(logical) if strides is None else strides
    if len(strides) != len(logical):
        raise ModelingError(f"typed_value_strides_rank_mismatch:{producer}:{output}")
    if not layout_kind:
        raise ValueError("tensor_value_layout_kind_requires_nonempty_string")
    raw_dtype = dtype.value if isinstance(dtype, DTypeCode) else dtype
    value = TensorValue(
        producer=producer, dtype=parse_dtype_code(dtype),
        layout=TensorLayout(logical, tuple(strides), int(offset), physical if len(physical) == len(logical) else logical),
        output=output, quant=quant, layout_kind=op_enums.parse_operand_layout_kind(layout_kind), storage=storage,
        alias_of=alias_of, state_version=Slot.of(state_version) if state_version is not None else EMPTY_SLOT,
        binding=parse_tensor_binding_kind(binding), binding_name=binding_name,
    )
    item_bytes = dtype_bytes(dtype)
    logical_bytes = float(math.prod(logical) * item_bytes)
    storage_bytes = logical_bytes if physical is logical else float(math.prod(physical) * item_bytes)
    descriptor: LoweringValue = {
        "producer": value.producer, "dtype": raw_dtype, "layout": value.layout.to_dict(),
        "output": output, "quant": value.quant, "layout_kind": value.layout_kind,
        "storage": value.storage, "alias_of": value.alias_of,
        "state_version": value.state_version.value if value.state_version.present else None,
        "binding": value.binding, "binding_name": value.binding_name,
        "shape": list(logical), "logical_shape": list(logical), "storage_shape": list(physical),
        "role": role, "source": source, "materialized": bool(materialized), "contract": contract,
        "value_id": f"{producer}.{output}", "semantic_producer": semantic_producer or producer,
        "semantic_output": semantic_output or output, "bytes": logical_bytes, "storage_bytes": storage_bytes,
    }
    if write_bytes is not None:
        descriptor["write_bytes"] = _float_field(write_bytes)
    elif descriptor["materialized"]:
        descriptor["write_bytes"] = logical_bytes
    if declared_bytes is not None:
        descriptor["declared_bytes"] = _float_field(declared_bytes)
    if layout_name:
        descriptor["layout_name"] = descriptor["semantic_layout"] = str(layout_name)
    if source_format:
        descriptor["source_format"] = str(source_format)
    return descriptor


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
    if not selection.present or selection.value.value == primary["dtype"]:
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
        producer=node.op_id, dtype=selection.value.value, shape=(rows, width), output=primary["output"],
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


def project_matmul_input_view_logical(node: LogicalOpNode, value: LoweringValue, storage: tuple[int, ...]) -> None:
    """Project primary matmul activation of a LogicalOpNode to its declared 3D/2D view."""
    p_storage = tuple(value["storage_shape"])
    if (p_numel := math.prod(p_storage) if p_storage else 0) <= 0:
        return
    ni = node.execution.lowering.native_implementation
    for target in (
        node.ports.tensor_inputs[0].shape.value if node.ports.tensor_inputs and node.ports.tensor_inputs[0].shape.present else (),
        ni.value.inputs[0].shape.value if ni.present and ni.value.inputs and ni.value.inputs[0].shape.present else (),
        storage,
    ):
        if target and math.prod(target) == p_numel:
            if tuple(target) != p_storage:
                value["storage_shape"] = list(target)
            return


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


def project_consumer_input_views_logical(node: LogicalOpNode, values: list[LoweringValue], storage: tuple[int, ...]) -> None:
    """Apply zero-copy consumer `.view()` shapes and CANN primary-input ordering on LogicalOpNode."""
    if not values:
        return
    if node.semantic_kind == "attention":
        q_idx = next(
            (i for i, v in enumerate(values) if v.get("consumer_field") == "query" or v.get("output") == "query"),
            next((i for i, v in enumerate(values)
                  if v.get("output") not in _NON_QUERY_OUTPUTS and not str(v.get("producer") or "").endswith(_NON_QUERY_DEP_SUFFIXES)), 0),
        )
        if q_idx > 0:
            values.insert(0, values.pop(q_idx))
        atv = node.execution.attention.attention_tensor_view
        if atv.present and atv.value.query.present and atv.value.query.value.shape.present:
            qs, vs = atv.value.query.value.shape.value, values[0]["storage_shape"]
            if qs and vs and (math.prod(qs) == math.prod(vs) or qs[0] == vs[0]):
                values[0]["storage_shape"] = list(qs)
        return
    if node.execution.moe.ffn_role == Slot.of("shared_gate") and len(values) >= 2:
        if values[1]["storage_shape"][-1:] == [1] and (values[0]["storage_shape"][-1:] or [0])[0] > 1:
            values[0], values[1] = values[1], values[0]
        return
    p_storage = tuple(values[0]["storage_shape"])
    if (p_numel := math.prod(p_storage) if p_storage else 0) <= 0:
        return
    if (node.semantic_kind in {"causal_conv", "short_convolution", "cast"}
            and len(storage) == 2 and len(p_storage) == 2 and storage[0] == p_storage[0] and 0 < storage[1] < p_storage[1]):
        values[0]["storage_shape"] = list(storage)
        return
    target = _consumer_view_target_logical(node, p_storage, p_numel, storage)
    if target and math.prod(target) == p_numel and tuple(target) != p_storage:
        values[0]["storage_shape"] = list(target)


def _ordered_num(value: _WireValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError(f"expected a number, got '{type(value).__name__}'")


def _normalize_output_logical(
    value: Mapping[str, _WireValue | TensorLayout | None],
    node: LogicalOpNode, materialized: bool | None,
) -> LoweringValue:
    raw_layout = value.get("layout")
    layout_name = _wire_field(value.get("layout_name")) or _wire_field(value.get("semantic_layout")) or ""
    layout: TensorLayout | Mapping[str, _WireValue] | None = None
    match raw_layout:
        case str():
            layout_name = layout_name or raw_layout
        case Mapping():
            layout = raw_layout
            if not layout_name:
                layout_name = next((v for k in ("layout_name", "semantic_layout", "name", "layout") if isinstance(v := raw_layout.get(k), str) and v), "")
        case TensorLayout():
            layout = raw_layout
    logical = tuple(_field_items(_wire_field(value.get("logical_shape")) or _wire_field(value.get("shape")) or ()))
    storage = tuple(_field_items(_wire_field(value.get("storage_shape")) or ())) or logical
    if isinstance(layout, Mapping):
        logical = tuple(_field_items(layout["shape"])) if layout.get("shape") else logical
        storage = tuple(_field_items(layout["storage_shape"])) if layout.get("storage_shape") else storage
    residual_shape = _node_local_shape(node)
    if (node.semantic_kind in {"add_rmsnorm", "add_rmsnorm_quant"} and value.get("output") == "residual"
            and len(logical) == 1 and len(residual_shape) > 1
            and math.prod(_ordered_num(i) for i in logical) == math.prod(residual_shape) == math.prod(_ordered_num(i) for i in storage)):
        logical, storage, layout = residual_shape, residual_shape, None
    dtype = value.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ModelingError(f"typed_output_dtype_unresolved:{node.op_id}:{value.get('output')}")
    producer = _string_field(_wire_field(value.get("producer")) or node.op_id, "producer")
    output = _wire_field(value.get("output")) or "output"
    if not isinstance(output, (str, int)) or isinstance(output, bool):
        raise TypeError("tensor_value_output_requires_string_or_int")
    sv_raw = _wire_field(value.get("state_version"))
    sv = None if sv_raw is None or sv_raw is JsonNull.NULL else sv_raw
    if sv is not None and not isinstance(sv, int):
        raise ValueError("tensor_value_state_version_requires_nonnegative_int")
    b_raw, bn_raw = _wire_field(value.get("binding")), _wire_field(value.get("binding_name"))
    binding = "static" if b_raw is None or b_raw is JsonNull.NULL else (b_raw if isinstance(b_raw, (str, int, float, bool)) else str(b_raw))
    bname = "" if bn_raw is None or bn_raw is JsonNull.NULL else (bn_raw if isinstance(bn_raw, (str, int, float, bool)) else str(bn_raw))
    raw_mat = value.get("materialized")
    is_mat = True if raw_mat is None else bool(raw_mat)
    return typed_value(
        producer=producer, dtype=dtype, shape=logical, storage_shape=storage, output=output,
        role=_wire_field(value.get("role")) or "declared_output", source=_wire_field(value.get("source")) or node.op_id,
        quant=_string_field(_wire_field(value.get("quant")) or "", "quant"),
        materialized=is_mat if materialized is None else materialized,
        layout_kind=_string_field(_wire_field(value.get("layout_kind")) or "strided", "layout_kind"),
        storage=_string_field(_wire_field(value.get("storage")) or "", "storage"),
        alias_of=_string_field(_wire_field(value.get("alias_of")) or "", "alias_of"),
        state_version=sv, binding=_string_field(binding, "binding"), binding_name=_string_field(bname, "binding_name"),
        write_bytes=_wire_field(value.get("write_bytes")), declared_bytes=_wire_field(value.get("declared_bytes")),
        contract=_wire_field(value.get("contract")) or "", layout=layout,
        semantic_producer=_wire_field(value.get("semantic_producer")) or producer,
        semantic_output=_wire_field(value.get("semantic_output")) or output,
        layout_name=layout_name, source_format=_wire_field(value.get("source_format")) or "",
    )


def _geometry_output_logical(
    node: LogicalOpNode, geometry: TensorGeometry, materialized: bool, *, is_primary: bool = False,
) -> LoweringValue:
    shape = geometry.shape.value if geometry.shape.present else _node_local_shape(node)
    lay = geometry.layout.value if geometry.layout.present else None
    logical, storage = _row_shape_logical(node, shape) if lay is None else (lay.shape.value_or(shape), lay.storage_shape.value_or(lay.shape.value_or(shape)))
    if is_primary or geometry.port.value == _primary_output_name_logical(node):
        storage = _project_output_storage_logical(node, logical, storage, Slot.of(lay) if lay is not None else node.ports.output_layout)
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
        val["storage_bytes"] = float(geometry.storage_bytes.value)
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
        role = "activation" if idx == 0 else ("scale" if pname in {"activation_scales", "index_scales"} else ("auxiliary" if pname in {"rstd", "lse"} else "declared_output"))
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
        if node.semantic_kind == "native_fusion" and len(outputs) >= 2 and outputs[0].get("output") == "norm" and outputs[1].get("output") == "output__0":
            outputs = (outputs[1], outputs[0], *outputs[2:])
        return outputs
    if ports.retained_ports.present and ports.retained_ports.value:
        return tuple(_normalize_output_logical(
            {"output": rp.port_id.value, "value_id": rp.value_id.value, "dtype": rp.dtype.value, "shape": rp.shape, "layout": rp.layout, "public": rp.public, **({"declared_bytes": rp.storage_bytes.value} if rp.storage_bytes.present else {})},
            node, materialized,
        ) for rp in ports.retained_ports.value)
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
    secondary_wb = sum(float(i["write_bytes"]) for i in secondary if i.get("write_bytes") is not None)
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
        primary["source_outputs"] = operands.source_outputs.value
    if node.semantic_kind == "tensor_copy" and not (ports.source_layout.present or ports.source_views or ports.target_layout.present or ports.output_layout.present):
        primary["layout_gap"] = "missing_source_layout"
    return (primary, *secondary)


def rebind_op_precision_logical(
    node: LogicalOpNode, precision_abi: TensorPrecisionABI, *, primary_output: str | None = None,
    typed_outputs_contract: _OutputContract | None = None,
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
        for raw in typed_outputs_contract:
            fields: dict[str, _WireValue | TensorLayout] = {k: v if v is None or isinstance(v, TensorLayout) else project_json(v) for k, v in raw.items()}
            val = _normalize_output_logical(fields, node, None)
            sh, st, vl = tuple(val["logical_shape"]), tuple(val["storage_shape"]), val.get("layout")
            lay = TensorLayoutDeclaration(
                shape=Slot.of(sh), strides=tuple(vl["strides"]) if vl is not None else (),
                storage_shape=Slot.of(st),
                format=op_enums.parse_tensor_layout(ln) if (ln := val.get("layout_name")) else "",
                offset=vl["offset"] if vl is not None else 0,
            )
            ver, dt_code = val.get("state_version"), parse_dtype_code(val["dtype"])
            geometries.append(TensorGeometry(PortName(str(val["output"])), Slot.of(dt_code), Slot.of(sh), layout=Slot.of(lay), storage_bytes=Slot.of(int(val["storage_bytes"])), producer=Slot.of(NodeId(val["producer"])) if val["producer"] else EMPTY_SLOT, data_version=Slot.of(ver) if ver is not None else EMPTY_SLOT))
            specs.append(TensorSpec(str(val["output"]), sh, dt_code, int(round(val["bytes"]))))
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
