# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor descriptors and operator output contracts.

[Role] Derive named output values, shapes, dtypes and layout from operator data.
[Invariants] Logical shapes, storage shapes and materialized writes retain their
  own meanings. Declared output and audit contracts take precedence over defaults.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Build descriptors without mutating operators or metadata.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypeAlias, TypedDict, TypeVar

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import DTypeFlops
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.program.implementation_audit import _audit_outputs
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import OpSpec, TensorPrecisionABI
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue, parse_tensor_binding_kind

if TYPE_CHECKING:
    from mindie_agent.sim.schema.tensors import TensorLayoutFields

_Value = TypeVar("_Value")
_WireValue: TypeAlias = "JsonValue | None | Sequence[_WireValue] | Mapping[str, _WireValue]"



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


def _field_items(value: _WireValue | None) -> Iterable[_WireValue]:
    if isinstance(value, (list, tuple, str, dict, FrozenJsonMapping)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _int_field(value: _WireValue | None) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string, a bytes-like object or a real number, "
        f"not '{type(value).__name__}'"
    )


def _float_field(value: _WireValue | None) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _ordered_number(value: _WireValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError(f"expected a number, got '{type(value).__name__}'")


def _index_field(value: _WireValue | None) -> int:
    if isinstance(value, int):
        return value
    raise TypeError("slice indices must be integers or None or have an __index__ method")


def _shape(value: _WireValue | None) -> tuple[int, ...]:
    return tuple(_int_field(item) for item in _field_items(value))


def _string_field(value: _WireValue | None, name: str) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"tensor_value_{name}_requires_string")


def _tensor_layout(layout: TensorLayout, physical: tuple[int, ...]) -> (
    tuple[tuple[int, ...], tuple[int, ...], int, tuple[int, ...]]
):
    return (
        tuple(int(size) for size in layout.shape),
        tuple(int(size) for size in layout.strides),
        int(layout.offset),
        tuple(int(size) for size in (layout.storage_shape or physical)),
    )


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    stride = 1
    strides: list[int] = []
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
    """One explicit value descriptor, independent of the op-level ``dtype``.

    ``shape`` is the logical value shape.  ``storage_shape`` is the actual
    allocation view (for example four captured rows for three valid rows).
    A matmul output is the (M,N) value, not the operator's (M,N,K) geometry.
    """
    if not isinstance(dtype, str) or not dtype:
        raise ModelingError(f"typed_value_dtype_required:{producer}:{output}")
    logical = tuple(_int_field(size) for size in shape)
    physical = (
        tuple(_int_field(size) for size in storage_shape)
        if storage_shape and not (type(shape) is tuple and storage_shape is shape)
        else logical
    )
    if any(size < 0 for size in logical) or (physical is not logical and any(size < 0 for size in physical)):
        raise ModelingError(f"typed_value_shape_negative:{producer}:{output}")
    if len(physical) < len(logical):
        physical = logical
    if isinstance(layout, str):
        layout_name = layout_name or layout
        layout = None
    if isinstance(layout, TensorLayout):
        logical, strides, offset, physical = _tensor_layout(layout, physical)
    elif layout is not None:
        for key in ("layout_name", "semantic_layout", "name", "layout"):
            if not layout_name and isinstance(layout.get(key), str) and layout[key]:
                layout_name = str(layout[key])
        logical = _shape(layout.get("shape") or logical)
        strides = _shape(layout.get("strides") or _contiguous_strides(logical))
        offset = _int_field(layout.get("offset", 0) or 0)
        physical = _shape(layout.get("storage_shape") or physical)
    if strides is None:
        strides = _contiguous_strides(logical)
    if len(strides) != len(logical):
        raise ModelingError(f"typed_value_strides_rank_mismatch:{producer}:{output}")
    if not layout_kind:
        raise ValueError("tensor_value_layout_kind_requires_nonempty_string")
    raw_dtype = dtype.value if isinstance(dtype, DTypeCode) else dtype
    value = TensorValue(
        producer=producer, dtype=parse_dtype_code(dtype),
        layout=TensorLayout(logical, tuple(strides), int(offset), physical),
        output=output, quant=quant, layout_kind=op_enums.parse_operand_layout_kind(layout_kind), storage=storage,
        alias_of=alias_of, state_version=Slot.of(state_version) if state_version is not None else EMPTY_SLOT,
        binding=parse_tensor_binding_kind(binding),
        binding_name=binding_name)
    item_bytes = dtype_bytes(dtype)
    logical_bytes = float(math.prod(logical) * item_bytes)
    storage_bytes = logical_bytes if physical is logical else float(math.prod(physical) * item_bytes)
    descriptor: LoweringValue = {
        "producer": value.producer,
        "dtype": raw_dtype,
        "layout": value.layout.to_dict(),
        "output": output,
        "quant": value.quant,
        "layout_kind": value.layout_kind,
        "storage": value.storage,
        "alias_of": value.alias_of,
        "state_version": value.state_version.value if value.state_version.present else None,
        "binding": value.binding,
        "binding_name": value.binding_name,
        "shape": list(logical),
        "logical_shape": list(logical),
        "storage_shape": list(physical),
        "role": role,
        "source": source,
        "materialized": bool(materialized),
        "contract": contract,
        "value_id": f"{producer}.{output}",
        "semantic_producer": semantic_producer or producer,
        "semantic_output": semantic_output or output,
        "bytes": logical_bytes,
        "storage_bytes": storage_bytes,
    }
    if write_bytes is not None:
        descriptor["write_bytes"] = _float_field(write_bytes)
    elif descriptor["materialized"]:
        descriptor["write_bytes"] = logical_bytes
    if declared_bytes is not None:
        descriptor["declared_bytes"] = _float_field(declared_bytes)
    if layout_name:
        descriptor["layout_name"] = str(layout_name)
        descriptor["semantic_layout"] = str(layout_name)
    if source_format:
        descriptor["source_format"] = str(source_format)
    return descriptor


def _row_shape(
    op: OpSpec, shape: Sequence[int], *, query_output: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    storage = tuple(shape)
    capture = op.capture
    active = capture.value.graph_active_query_rows.value_or(-1) if capture.present else -1
    physical = capture.value.graph_physical_query_rows.value_or(-1) if capture.present else -1
    operands = op.execution.operands
    segmented = operands.present and bool(operands.value.activation_input_segments)
    if (storage and 0 <= active <= physical and storage[0] == physical
            and (query_output or (not op.execution.token_work.expected_rows.present
                                  and not op.execution.moe.routing_basis.present))
            and not op.quant.packed_layout.present and not segmented):
        return (active, *storage[1:]), storage
    return storage, storage


def _primary_output_name(op: OpSpec) -> str:
    if op.ports.primary_output.present:
        return op.ports.primary_output.value.value
    if op.recipe in {"dynamic_quantize", "rmsnorm_quantize",
                     "add_rmsnorm_quantize"} or op.family in {
            "quantize", "rmsnorm_quant", "add_rmsnorm_quant"}:
        return "payload"
    if op.family in {"rmsnorm", "add_rmsnorm", "layernorm", "normalization"}:
        return "norm"
    return "output"


def _row_geometry(op: OpSpec) -> tuple[int, ...]:
    shape = tuple(op.local_shape)
    width = op.execution.pointwise.hidden_size
    route = op.execution.moe.moe_init_routing
    if route.present and route.value.width.present:
        width = route.value.width
    if op.recipe in {"route_pack", "moe_init_routing_v3", "moe_init_routing"} and len(shape) == 2 and width.present:
        return math.prod(shape), width.value
    if op.recipe == "route_unpack" and len(shape) == 3:
        return (shape[0], shape[-1])
    kind = op.execution.lowering.program_kind
    if kind.text_or("") == "matmul" and len(shape) >= 2:
        return shape[:2]
    return shape


def _json_identity(
    value: _DeclarationValue, default: str | None = "static",
) -> str | int | float | None:
    if value is None or value is JsonNull.NULL:
        return default
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _declared_output_geometry(
    op: OpSpec,
) -> tuple[tuple[int, ...] | None, TensorLayoutDeclaration | None, str]:
    """Prefer declared output views over input or KV geometry."""
    ports = op.ports
    if ports.output_shape.present:
        layout = ports.output_layout.value if ports.output_layout.present else None
        return ports.output_shape.value, layout, layout.format if layout is not None else ""
    attention = op.execution.attention.attention_tensor_view
    if attention.present and attention.value.output.present:
        output = attention.value.output.value
        if output.shape.present:
            layout = output.layout.value if output.layout.present else None
            layout_name = (
                (layout.format if layout is not None and layout.format else "")
                or (
                    attention.value.query_layout.text_or("")
                    if attention.value.kind.text_or("") in {"", "paged_gqa"}
                    else ""
                )
            )
            return output.shape.value, layout, layout_name
    if ports.output_layout.present and ports.output_layout.value.shape.present:
        layout = ports.output_layout.value
        return layout.shape.value, layout, layout.format
    if ports.target_layout.present and ports.target_layout.value.shape.present:
        layout = ports.target_layout.value
        return layout.shape.value, layout, layout.format
    return None, None, ""


def index_selection_value(op: OpSpec, primary: LoweringValue) -> LoweringValue:
    """Expose the selected index tensor of a fused score-and-select producer."""
    selection = op.quant.selection_output_dtype
    if not selection.present or selection.value.value == primary["dtype"]:
        return primary
    dtype = selection.value.value
    rows = op.local_shape[0]
    operands = op.execution.operands
    capacity = operands.value.selection_capacity.value_or(0) if operands.present else 0
    width = capacity or max((record.tokens for record in op.execution.token_work.selected_tokens_by_request), default=0)
    return typed_value(
        producer=op.op_id, dtype=dtype, shape=(rows, width), output=primary["output"],
        role="selection_indices", source=f"{op.op_id}:selection_output_dtype",
        materialized=True, write_bytes=op.mte3_bytes,
    )


def _declared_field(value: _WireValue | TensorLayout | None) -> _WireValue | None:
    if isinstance(value, TensorLayout):
        raise TypeError("tensor layout is only valid in the layout field")
    return value


def _state_version(value: str | int | float | None) -> int | None:
    if value is None or isinstance(value, int):
        return value
    raise ValueError("tensor_value_state_version_requires_nonnegative_int")


def _normalize_output(
    value: Mapping[str, _WireValue | TensorLayout | None],
    op: OpSpec, materialized: bool | None, *, native: bool = False,
) -> LoweringValue:
    raw_layout = value.get("layout")
    layout_name = (_declared_field(value.get("layout_name")) or _declared_field(value.get("semantic_layout"))
                   or (raw_layout if isinstance(raw_layout, str) else ""))
    if not layout_name and isinstance(raw_layout, dict):
        for key in ("layout_name", "semantic_layout", "name", "layout"):
            if isinstance(raw_layout.get(key), str) and raw_layout[key]:
                layout_name = str(raw_layout[key])
                break
    layout = raw_layout if isinstance(raw_layout, (dict, TensorLayout)) else None
    logical = tuple(_field_items(_declared_field(value.get("logical_shape"))
                                 or _declared_field(value.get("shape")) or ()))
    storage = tuple(_field_items(_declared_field(value.get("storage_shape")) or ())) or logical
    if isinstance(layout, dict):
        logical = tuple(_field_items(layout.get("shape"))) if layout.get("shape") else logical
        storage = tuple(_field_items(layout.get("storage_shape"))) if layout.get("storage_shape") else storage
    residual_shape = tuple(op.local_shape)
    if (op.family in {"add_rmsnorm", "add_rmsnorm_quant"} and value.get("output") == "residual"
            and len(logical) == 1 and len(residual_shape) > 1
            and math.prod(_ordered_number(item) for item in logical) == math.prod(residual_shape)
            == math.prod(_ordered_number(item) for item in storage)):
        logical = storage = residual_shape
        layout = None
    dtype = value.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ModelingError(f"typed_output_dtype_unresolved:{op.op_id}:{value.get('output')}")
    declared_output = _declared_field(value.get("output"))
    if native:
        producer = op.op_id
        output = _declared_field(value.get("port")) or declared_output or "output"
        semantic_producer = (_declared_field(value.get("member"))
                             or _declared_field(value.get("producer")) or producer)
        semantic_output = declared_output or output
    else:
        producer = _string_field(_declared_field(value.get("producer")) or op.op_id, "producer")
        output = declared_output or "output"
        semantic_producer = _declared_field(value.get("semantic_producer")) or producer
        semantic_output = _declared_field(value.get("semantic_output")) or output
    if not isinstance(output, (str, int)) or isinstance(output, bool):
        raise TypeError("tensor_value_output_requires_string_or_int")
    binding = _json_identity(_declared_field(value.get("binding")), "static")
    binding_name = _json_identity(_declared_field(value.get("binding_name")), "")
    return typed_value(
        producer=producer, dtype=dtype, shape=logical,
        storage_shape=storage, output=output,
        role=_declared_field(value.get("role")) or "declared_output",
        source=_declared_field(value.get("source")) or op.op_id,
        quant=_string_field(_declared_field(value.get("quant")) or "", "quant"),
        materialized=bool(value.get("materialized", True)) if materialized is None else materialized,
        layout_kind=_string_field(_declared_field(value.get("layout_kind")) or "strided", "layout_kind"),
        storage=_string_field(_declared_field(value.get("storage")) or "", "storage"),
        alias_of=_string_field(_declared_field(value.get("alias_of")) or "", "alias_of"),
        state_version=_state_version(_json_identity(_declared_field(value.get("state_version")), None)),
        binding=_string_field(binding, "binding"),
        binding_name=_string_field(binding_name, "binding_name"),
        write_bytes=_declared_field(value.get("write_bytes")),
        declared_bytes=_declared_field(value.get("declared_bytes")),
        contract=_declared_field(value.get("contract")) or "",
        layout=layout,
        semantic_producer=semantic_producer,
        semantic_output=semantic_output,
        layout_name=layout_name,
        source_format=_declared_field(value.get("source_format")) or "",
    )


def _verified_precision_abi(op: OpSpec) -> TensorPrecisionABI | None:
    abi = op.precision_abi.value if op.precision_abi.present else None
    if not isinstance(abi, TensorPrecisionABI):
        return None
    signature = op.quant.precision_abi_signature
    declared_sig = signature.value_or("")
    if isinstance(declared_sig, str) and declared_sig and declared_sig != abi.abi_signature:
        raise ModelingError(f"typed_output_precision_abi_signature_drift:{op.op_id}")
    return abi


def _resolve_primary_dtype(
    op: OpSpec, abi: TensorPrecisionABI | None,
) -> str:
    quant = op.quant
    typed_dtype = quant.output_dtype.value.value if quant.output_dtype.present else ""
    meta_out = (quant.output_format.text_or("") or typed_dtype).strip()
    abi_out = str(abi.output_dtype).strip() if abi is not None and abi.output_dtype else ""
    if abi_out and meta_out and abi_out.lower() != meta_out.lower():
        raise ModelingError(
            f"typed_output_precision_abi_mismatch:{op.op_id}:abi={abi_out}:meta={meta_out}"
        )
    dtype = abi_out or meta_out or str(op.dtype or "").strip()
    if not dtype:
        raise ModelingError(f"typed_output_primary_dtype_unresolved:{op.op_id}")
    return dtype


def _check_explicit_precision_alignment(
    op: OpSpec,
    abi: TensorPrecisionABI | None,
    normalized: tuple[LoweringValue, ...],
) -> None:
    if abi is None or not normalized:
        return
    abi_out = str(abi.output_dtype or "").strip().lower()
    if abi_out:
        primary_name = _primary_output_name(op)
        primary = next(
            (v for v in normalized if v.get("output") == primary_name),
            normalized[0] if len(normalized) == 1 else None,
        )
        if primary is not None:
            exp_dtype = str(primary.get("dtype") or "").strip().lower()
            if exp_dtype and exp_dtype != abi_out:
                raise ModelingError(
                    f"typed_output_precision_abi_mismatch:{op.op_id}:abi={abi_out}:explicit={exp_dtype}"
                )
    abi_scale = str(abi.act_scale_dtype or "").strip().lower()
    if abi_scale:
        scale_val = next(
            (v for v in normalized if v.get("output") == "activation_scales"), None,
        )
        if scale_val is not None:
            exp_scale = str(scale_val.get("dtype") or "").strip().lower()
            if exp_scale and exp_scale != abi_scale:
                raise ModelingError(
                    f"typed_output_scale_abi_mismatch:{op.op_id}:abi={abi_scale}:explicit={exp_scale}"
                )


def _geometry_output(
    op: OpSpec, geometry: TensorGeometry, materialized: bool,
) -> LoweringValue:
    shape = geometry.shape.value if geometry.shape.present else op.local_shape
    layout = geometry.layout.value if geometry.layout.present else None
    if layout is None:
        logical, storage = _row_shape(op, shape)
    else:
        logical = layout.shape.value_or(shape)
        storage = layout.storage_shape.value_or(logical)
    output = geometry.port.value
    dtype = geometry.dtype.value.value if geometry.dtype.present else op.dtype
    version = geometry.data_version.value if geometry.data_version.present else None
    producer = geometry.producer.value.value if geometry.producer.present else op.op_id
    value = typed_value(
        producer=op.op_id, output=output, dtype=dtype, shape=logical,
        storage_shape=storage,
        strides=(layout.strides or None) if layout is not None else None,
        offset=layout.offset if layout is not None else 0,
        layout_name=layout.format if layout is not None else "",
        materialized=materialized, role="output", source=f"{op.op_id}:tensor_outputs",
        semantic_producer=producer, state_version=version if isinstance(version, int) else None,
    )
    if geometry.storage_bytes.present:
        value["storage_bytes"] = float(geometry.storage_bytes.value)
    return value


_NO_OPERAND_DECLARATION = OperandExecutionDeclaration()


def produced_values(op: OpSpec, *, materialized: bool | None = None) -> tuple[LoweringValue, ...]:
    """All actual values written by ``op``, with logical and storage shapes.

    [Cohesive-Pipeline] Single-pass output-value derivation across operator families and quantized layouts.

    Produced values are derived from the operator's real output contract:
    a matmul writes ``(M,N)`` even though its operand geometry is ``(M,N,K)``;
    quantized values carry the declared payload format, not the consumer's
    activation format; scales are separate values.
    """
    abi = _verified_precision_abi(op)
    quant = op.quant
    ports = op.ports
    if ports.tensor_outputs:
        writes = ports.materialized.value_or(True) if materialized is None else materialized
        outputs = tuple(_geometry_output(op, geometry, writes) for geometry in ports.tensor_outputs)
        _check_explicit_precision_alignment(op, abi, outputs)
        return outputs
    explicit = _audit_outputs(op)
    if explicit:
        normalized = tuple(_normalize_output(value, op, materialized, native=native)
                           for value, native in explicit)
        _check_explicit_precision_alignment(op, abi, normalized)
        return normalized
    if (
        (op.family in {"barrier", "token_commit", "recover_ssm_commit", "event", "iteration_input"}
         or op.op_id == "iteration_input")
        and not op.dtype
        and not op.mte3_bytes
        and not op.returns
        and not op.quant.output_format.present
        and not op.quant.output_dtype.present
        and (abi is None or not abi.output_dtype)
    ):
        return ()
    geometry, declared_layout, declared_layout_name = _declared_output_geometry(op)
    if geometry is None and len(op.local_shape) == 5 and (
        op.recipe == "latent_attention0" or op.execution.attention.unabsorbed_mla_prefill.value_or(False)
    ):
        rows, _, heads, _, value_width = op.local_shape
        geometry = (rows, heads, value_width)
    if geometry is None and op.family == "attention" and len(op.local_shape) == 4:
        rows, _cache_rows, heads, _key_width = op.local_shape
        if rows and heads and op.mte3_bytes:
            value_width = int(op.mte3_bytes / (rows * heads * dtype_bytes(op.dtype)))
            geometry = (rows, heads, value_width)
    geometry = geometry or _row_geometry(op)
    if not geometry:
        return ()
    operands = op.execution.operands.value_or(_NO_OPERAND_DECLARATION)
    # Unpermute's routing rows describe its expert inputs. It returns token rows.
    logical, storage = _row_shape(op, geometry, query_output=op.recipe == "route_unpack")
    dtype = _resolve_primary_dtype(op, abi)
    if op.recipe == "router_expert_topk":
        dtype = quant.topk_ids_dtype.value.value if quant.topk_ids_dtype.present else "int32"
    name = _primary_output_name(op)
    quantization = quant.quantization_scope.text_or("")
    layout_kind: op_enums.OperandLayoutKind = (
        operands.output_layout_kind.value
        if operands.output_layout_kind.present
        else (
            op.layout
            if op.layout not in {"", "contiguous", "strided"} and op_enums.is_operand_layout_kind(op.layout)
            else "strided"
        )
    )
    layout_name = (declared_layout_name
                   or (declared_layout.format if declared_layout is not None else "")
                   or operands.output_layout_name.text_or("")
                   or operands.semantic_layout.text_or(""))
    is_materialized = op.ports.materialized.value_or(True) if materialized is None else materialized
    alias = op.ports.alias_of
    alias_of = alias.value.value if alias.present else ""
    returns_are_exhaustive = (
        bool(op.returns)
        and op.ports.output_count.value_or(0) == len(op.returns)
        and not op.ports.primary_output.present
        and name not in op.returns
    )
    secondary_materialized = (
        is_materialized if returns_are_exhaustive
        else (True if materialized is None else materialized)
    )
    abi_scale = str(abi.act_scale_dtype).strip() if abi is not None and abi.act_scale_dtype else ""
    abi_input = str(abi.input_dtype).strip() if abi is not None and abi.input_dtype else ""
    secondary = []
    returns = op.returns
    if op.recipe in {"route_pack", "moe_init_routing_v3", "moe_init_routing"}:
        if not {"inverse_indices", "expanded_row_idx"}.intersection(returns):
            returns = (*returns, "inverse_indices")
        if op.execution.moe.num_experts.value_or(0) and "expert_tokens_count" not in returns:
            returns = (*returns, "expert_tokens_count")
    for returned in returns:
        if not returns_are_exhaustive and returned == name:
            continue
        if returned == "activation_scales":
            meta_scale = quant.activation_scale_format.text_or("").strip()
            if abi_scale and meta_scale and abi_scale.lower() != meta_scale.lower():
                raise ModelingError(
                    f"typed_output_scale_abi_mismatch:{op.op_id}:abi={abi_scale}:meta={meta_scale}"
                )
            scale_dtype = abi_scale or meta_scale
            if not scale_dtype:
                raise ModelingError(f"typed_output_scale_dtype_required:{op.op_id}")
            shape = quant.activation_scale_shape.value_or((logical[0], 1) if logical else ())
            logical_scale, storage_scale = _row_shape(op, shape)
            secondary.append(typed_value(
                producer=op.op_id, dtype=scale_dtype, shape=logical_scale,
                storage_shape=storage_scale, output=returned, role="scale",
                source=f"{op.op_id}:returns.{returned}",
                materialized=secondary_materialized,
                write_bytes=next(iter(quant.activation_scale_bytes.entries), None),
                contract="declared_scale_value"))
        elif returned == "rstd":
            rows = logical[0] if logical else 0
            secondary.append(typed_value(
                producer=op.op_id, dtype="fp32", shape=(rows,),
                storage_shape=(storage[0],) if storage else (rows,),
                output=returned, role="auxiliary",
                source=f"{op.op_id}:returns.{returned}",
                materialized=secondary_materialized,
                contract="declared_auxiliary_value"))
        elif returned == "lse" and op.family == "attention":
            secondary.append(typed_value(
                producer=op.op_id, dtype="fp32", shape=logical[:-1], storage_shape=storage[:-1],
                output=returned, role="auxiliary", source=f"{op.op_id}:returns.{returned}",
                materialized=secondary_materialized, contract="declared_auxiliary_value",
            ))
        elif returned == "index_scales" and quant.scale_shape.present:
            index_scale_dtype = quant.scale_format.text_or("")
            if not index_scale_dtype or index_scale_dtype == "none":
                raise ModelingError(f"typed_output_scale_dtype_required:{op.op_id}")
            scale_shape = quant.scale_shape.value
            secondary.append(typed_value(
                producer=op.op_id, dtype=index_scale_dtype, shape=scale_shape,
                storage_shape=quant.native_scale_shape.value_or(scale_shape),
                output=returned, role="scale", source=f"{op.op_id}:returns.{returned}",
                materialized=secondary_materialized, contract="declared_scale_value"))
        else:
            shape = storage
            if op.recipe in {"route_pack", "moe_init_routing_v3", "moe_init_routing"}:
                if returned in {"inverse_indices", "expanded_row_idx"}:
                    shape = (math.prod(op.local_shape[:2]),)
                elif returned == "expert_tokens_count":
                    transport = op.execution.transport
                    local_rows = transport.value.local_expert_rows.value_or(()) if transport.present else ()
                    shape = (len(local_rows) or op.execution.moe.num_experts.value_or(0),)
            ret_logical, ret_storage = _row_shape(op, shape)
            if returned == "residual":
                ret_dtype = (operands.residual_format.text_or("") or quant.input_format.text_or("")
                             or (quant.activation_format.value.value if quant.activation_format.present else "")
                             or abi_input or op.dtype)
            elif returned == "ids":
                ret_dtype = quant.topk_ids_dtype.value.value if quant.topk_ids_dtype.present else "int32"
            elif returned == "inverse_indices":
                ret_dtype = operands.inverse_index_dtype.value_or("int32")
            elif returned == "expanded_row_idx":
                ret_dtype = "int32"
            elif returned == "expert_tokens_count":
                ret_dtype = "int64"
            elif returned == "weights" and quant.router_weight_dtype.present:
                ret_dtype = quant.router_weight_dtype.value.value
            else:
                ret_dtype = dtype
            write = operands.write_bytes
            ret_write_bytes = next(
                (item.bytes for item in write.value if item.port.value == returned), None,
            ) if write.present and isinstance(write.value, tuple) else None
            if returned == "inverse_indices" and ret_write_bytes is None:
                ret_write_bytes = next(iter(operands.inverse_index_bytes.entries), None)
            secondary.append(typed_value(
                producer=op.op_id, dtype=ret_dtype, shape=ret_logical,
                storage_shape=ret_storage, output=returned,
                role="declared_output",
                source=f"{op.op_id}:returns.{returned}",
                materialized=secondary_materialized,
                write_bytes=ret_write_bytes,
                contract="declared_return_value"))
    if returns_are_exhaustive:
        return tuple(secondary)
    secondary_write_bytes = sum(
        float(item["write_bytes"])
        for item in secondary
        if item.get("write_bytes") is not None
    )
    write_bytes = next(iter(operands.primary_write_bytes.entries), None)
    if write_bytes is None and operands.write_bytes.present:
        raw = operands.write_bytes.value
        if isinstance(raw, tuple):
            write_bytes = next((item.bytes for item in raw if item.port.value == name), None)
        elif (secondary_write_bytes > 0.0 and op.mte3_bytes > 0.0
              and math.isclose(raw, op.mte3_bytes) and raw >= secondary_write_bytes):
            write_bytes = raw - secondary_write_bytes
        else:
            write_bytes = raw
    if declared_layout is not None:
        logical = declared_layout.shape.value_or(logical)
        storage = declared_layout.storage_shape.value_or(storage)
    if write_bytes is None and is_materialized:
        write_bytes = math.prod(storage) * dtype_bytes(dtype)
    primary = typed_value(
        producer=op.op_id, dtype=dtype, shape=logical, storage_shape=storage,
        output=name, role="activation", source=f"{op.op_id}:output_format",
        quant=quantization, materialized=is_materialized,
        layout_kind=layout_kind, write_bytes=write_bytes,
        declared_bytes=op.mte3_bytes, alias_of=alias_of,
        storage=op.execution.memory.storage_mode.text_or(""),
        strides=(declared_layout.strides or None) if declared_layout is not None else None,
        offset=declared_layout.offset if declared_layout is not None else 0,
        layout_name=layout_name,
        source_format=quant.input_format.text_or(""),
        contract="operator_output_contract")
    if operands.source_outputs.present:
        primary["source_outputs"] = operands.source_outputs.value
    if op.family == "tensor_copy" and not (
            ports.source_layout.present or ports.source_views or ports.target_layout.present or ports.output_layout.present):
        primary["layout_gap"] = "missing_source_layout"
    return (primary, *secondary)


if TYPE_CHECKING:
    _OutputContract: TypeAlias = Sequence[Mapping[str, _WireValue | TensorLayout | None] | LoweringValue]
    # Legacy audit payloads mix tuple geometry, mutable records and nullable fields.
    _DeclarationValue: TypeAlias = (
        _WireValue | LoweringValue | TensorLayout | None
        | Mapping[str, "_DeclarationValue"] | Mapping[str | int, "_DeclarationValue"]
        | tuple["_DeclarationValue", ...]
        | Sequence["_DeclarationValue"]
    )

def _retained_audit_records(
    raw: _WireValue | None, kind: str, op_id: str,
) -> tuple[Mapping[str, _WireValue], ...]:
    if raw is None or raw is JsonNull.NULL:
        return ()
    records: list[Mapping[str, _WireValue]] = []
    if not isinstance(raw, (tuple, list)):
        raise TypeError("fused origin scopes must be a sequence")
    records_wire: Sequence[_WireValue] = raw
    for record in records_wire:
        if not isinstance(record, (dict, FrozenJsonMapping)):
            raise TypeError("fused origin scope must be a record")
        fields: Mapping[str, _WireValue] = record
        if fields.get("kind") != kind or fields.get("op_id") != op_id:
            records.append(fields)
    return tuple(records)


def _source_value_contract(
    fields: Mapping[str, _DeclarationValue],
    op: OpSpec,
    typed_outputs_contract: _OutputContract,
    *,
    prepend: bool,
    origins: _WireValue | None,
) -> tuple[tuple[str, _DeclarationValue], ...]:
    """Keep the source contract at the requested position among audit records."""
    kind = "source_value_contract"
    retained = _retained_audit_records(origins, kind, op.op_id)
    record: dict[str, _DeclarationValue] = {
        "op_id": op.op_id,
        "kind": kind,
        "layer": op.layer,
        "stage": op.stage,
        "block": None,
        "role": None,
        "boundary": {"typed_outputs": tuple(typed_outputs_contract)},
    }
    updated: dict[str, _DeclarationValue] = {
        **fields, "fused_origin_scopes": (record, *retained) if prepend else (*retained, record),
    }
    return tuple(updated.items())


def rebind_op_precision(
    op: OpSpec,
    precision_abi: TensorPrecisionABI,
    *,
    op_dtype: str | None = None,
    returns: tuple[str, ...] | None = None,
    primary_output: str | None = None,
    typed_outputs_contract: _OutputContract | None = None,
    metadata: Mapping[str, _WireValue] | None = None,
) -> OpSpec:
    """Atomically rebind ``op.precision_abi``, ``matrix_flops``, precision metadata, and value contract.

    Prevents split-brain drift between ``op.precision_abi``, ``op.dtype``,
    ``op.matrix_flops``, ``op.quant`` precision/scale fields, and
    ``produced_values(op)`` when an operator lowering or rewrite changes
    operand/output precision.
    """
    if not isinstance(precision_abi, TensorPrecisionABI):
        raise ModelingError(f"rebind_op_precision_abi_required:{op.op_id}")
    # The source adapters supply their typed lowering on the operator.
    del metadata
    ports = (replace(op.ports, primary_output=Slot.of(PortName(primary_output)))
             if primary_output else op.ports)
    quant = replace(
        op.quant, precision_abi_signature=Slot.of(precision_abi.abi_signature),
        input_format=Slot.of(op_enums.parse_numeric_format(precision_abi.input_dtype)),
        weight_format=Slot.of(op_enums.parse_numeric_format(precision_abi.weight_dtype)) if precision_abi.weight_dtype else EMPTY_SLOT,
        output_format=Slot.of(op_enums.parse_numeric_format(precision_abi.output_dtype)) if precision_abi.output_dtype else EMPTY_SLOT,
        weight_scale_format=Slot.of(op_enums.parse_scale_format(precision_abi.weight_scale_dtype)) if precision_abi.weight_scale_dtype else EMPTY_SLOT,
        activation_scale_format=Slot.of(op_enums.parse_scale_format(precision_abi.act_scale_dtype)) if precision_abi.act_scale_dtype else EMPTY_SLOT,
        activation_scale_bytes=op.quant.activation_scale_bytes if precision_abi.act_scale_dtype else EMPTY_SLOT,
        activation_scale_shape=op.quant.activation_scale_shape if precision_abi.act_scale_dtype else EMPTY_SLOT,
        weight_scale_bytes=op.quant.weight_scale_bytes if precision_abi.weight_scale_dtype else EMPTY_SLOT,
        weight_scale_shape=op.quant.weight_scale_shape if precision_abi.weight_scale_dtype else EMPTY_SLOT,
    )
    is_matrix = bool(op.matrix_flops_typed or op.matrix_flops) or (
        op.execution.lowering.program_kind.text_or("") == "matmul"
    )
    if op_dtype is not None:
        next_dtype = op_dtype
    elif is_matrix:
        next_dtype = (
            precision_abi.compute_dtype
            or precision_abi.input_dtype
            or precision_abi.output_dtype
            or op.dtype
        )
    else:
        next_dtype = precision_abi.output_dtype or precision_abi.compute_dtype or op.dtype
    typed_work = op.matrix_flops_typed
    compute_dt = str(precision_abi.compute_dtype or op_dtype or "").strip()
    if compute_dt and typed_work:
        name = compute_dt.lower()
        code = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(name, name)
        typed_work = (DTypeFlops(DTypeCode(code), op.flops),)
    next_returns = tuple(returns) if returns is not None else op.returns
    if typed_outputs_contract is not None:
        geometries = []
        for raw in typed_outputs_contract:
            fields: dict[str, _WireValue | TensorLayout] = {
                key: item if item is None or isinstance(item, TensorLayout) else project_json(item)
                for key, item in raw.items()
            }
            value = _normalize_output(fields, op, None)
            shape = tuple(value["logical_shape"])
            storage = tuple(value["storage_shape"])
            value_layout = value.get("layout")
            layout = TensorLayoutDeclaration(
                shape=Slot.of(shape), storage_shape=Slot.of(storage),
                strides=tuple(value_layout["strides"]) if value_layout is not None else (),
                offset=value_layout["offset"] if value_layout is not None else 0,
                format=op_enums.parse_tensor_layout(layout_name) if (layout_name := value.get("layout_name")) else "",
            )
            version = value.get("state_version")
            geometries.append(TensorGeometry(
                port=PortName(str(value["output"])), dtype=Slot.of(DTypeCode(value["dtype"])),
                shape=Slot.of(shape), layout=Slot.of(layout),
                storage_bytes=Slot.of(int(value["storage_bytes"])),
                producer=Slot.of(NodeId(value["producer"])) if value["producer"] else EMPTY_SLOT,
                data_version=Slot.of(version) if version is not None else EMPTY_SLOT,
            ))
        ports = replace(ports, tensor_outputs=tuple(geometries))
    execution = op.execution
    matrix = execution.matrix
    if matrix.present or precision_abi.weight_offset_dtype:
        declaration = matrix.value_or(MatrixExecutionDeclaration())
        backing = declaration.backing.value_or(MatrixBackingDeclaration())
        offset = precision_abi.weight_offset_dtype
        backing = replace(backing, weight_offset_format=Slot.of(op_enums.parse_weight_offset_format(offset)) if offset else EMPTY_SLOT)
        execution = replace(execution, matrix=Slot.of(replace(declaration, backing=Slot.of(backing))))
    updated = replace(
        op, dtype=next_dtype,
        matrix_flops_typed=typed_work, returns=next_returns, precision_abi=Slot.of(precision_abi),
        ports=ports, quant=quant, execution=execution,
    )
    produced_values(updated)
    return updated


def typed_outputs(op: OpSpec, *, materialized: bool | None = True) -> tuple[LoweringValue, ...]:
    """Compatibility wrapper for the produced value contract."""
    return produced_values(op, materialized=materialized)


def first_value(values: Sequence[_Value]) -> _Value | None:
    return values[0] if values else None
