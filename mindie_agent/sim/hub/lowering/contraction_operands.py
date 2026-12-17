# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contraction operand binding for SSA matrix and projection nodes."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir.bindings import DTypeCode, domain_id_text, parse_dtype_code
from mindie_agent.sim.ir.logical_graph import LogicalOpNode as _LN
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_enums import OperandLayoutKind, parse_operand_layout_kind
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.semantic_regions import (
    tag_parameter_node_logical as _tag_parameter_node_logical,
)
from mindie_agent.sim.prediction.sharding import ports_geometry as _pg
from mindie_agent.sim.prediction.values.contracts import LoweringValue
from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype
from mindie_agent.sim.schema.stack_contracts import RuntimeQuantPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

_KNOWN_STRIDED_LAYOUTS = frozenset({
    "", "strided", "nd", "bf16", "fp16", "fp32", "int8", "uint8",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "float16", "bfloat16", "float32",
})
_KNOWN_PACKED_SUBBYTE_LAYOUTS = frozenset({"int4", "fp4", "fp4_e2m1", "w4a8", "mxfp4", "mx_fp4", "mxfp4_e2m1", "mxfp8", "mx_fp8", "mxfp8_e4m3", "packed_subbyte",})
_KNOWN_NZ_LAYOUT_PREFIXES = ("nz", "fractal_nz", "fractal")


def _merge_half_open_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return ()
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        if lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _elem_span_bytes(lo_el: int, hi_el: int, elem_bits: int) -> tuple[int, int]:
    return (lo_el * elem_bits) // _pg.BITS_PER_BYTE, (hi_el * elem_bits + _pg.BITS_PER_BYTE - 1) // _pg.BITS_PER_BYTE


def _byte_intervals_for_2d_view(shape: tuple[int, int], strides: tuple[int, int], offset: int, elem_bits: int,) -> tuple[tuple[int, int], ...]:
    u, k = int(shape[0]), int(shape[1])
    if u <= 0 or k <= 0 or elem_bits <= 0:
        return ()
    s_o, s_k, off = int(strides[0]), int(strides[1]), int(offset)
    if s_o == 0 and s_k == 0:
        lo_b, hi_b = _elem_span_bytes(off, off + 1, elem_bits)
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if (s_o == k and s_k == 1) or (s_k == u and s_o == 1) or (u == 1 and s_k == 1) or (k == 1 and s_o == 1):
        lo_b, hi_b = _elem_span_bytes(off, off + u * k, elem_bits)
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if s_k == 1 and s_o >= 0 and u <= _pg.MAX_EXPLICIT_STRIDE_ROWS:
        return _merge_half_open_intervals([_elem_span_bytes(off + idx * s_o, off + idx * s_o + k, elem_bits) for idx in range(u)])
    corners = (off, off + (u - 1) * s_o, off + (k - 1) * s_k, off + (u - 1) * s_o + (k - 1) * s_k)
    lo_el, hi_el = min(corners), max(corners) + 1
    return (_elem_span_bytes(lo_el, hi_el, elem_bits),) if lo_el >= 0 else ()


def _chase_value_alias(value: LoweringValue, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],) -> tuple[LoweringValue, int]:
    cur, total_offset = value, value.layout.offset
    seen: set[str] = set()
    while alias := cur.alias_of:
        # Pool and step-input names identify allocations outside the local SSA graph.
        if alias == cur.storage or alias == "analysis_input":
            break
        if alias in seen:
            raise ModelingError(f"contraction_alias_cycle:{value.value_id}:{alias}")
        seen.add(alias)
        if alias in outputs_by_id:
            targets = outputs_by_id[alias]
        else:
            # A qualified port can include a dotted producer ID.
            producer, _, port = alias.rpartition(".")
            if producer not in outputs_by_id:
                raise ModelingError(f"contraction_alias_producer_missing:{value.value_id}:{alias}")
            targets = tuple(v for v in outputs_by_id[producer] if str(v.output) == port)
        if not targets:
            raise ModelingError(f"contraction_alias_output_missing:{value.value_id}:{alias}")
        cur = targets[0]
        total_offset += cur.layout.offset
    return cur, max(0, total_offset)


_BackingKind = Literal["", "activation_producer", "checkpoint_weight"]


@dataclass(frozen=True, slots=True)
class _ContractionBinding:
    role: Literal["a", "b"]
    allocation_id: str
    version: int
    shape: tuple[int, int]
    strides: tuple[int, ...]
    offset: int
    dtype: DTypeCode
    elem_bits: int
    layout_kind: OperandLayoutKind
    byte_intervals: tuple[tuple[int, int], ...]
    tensor_value: TensorValue
    backing_kind: _BackingKind
    k_injective_map: bool
    broadcast: bool
    producer: str
    port: str
    linear_role: str = ""
    parameter_id: str = ""
    block_shape: tuple[int, int] | tuple[()] = ()


def _make_contraction_binding(
    *, role: Literal["a", "b"], alloc_id: str, version: int, shape: tuple[int, int], strides: tuple[int, ...],
    offset: int, dtype: str, elem_bits: int, layout_kind: str, byte_intervals: tuple[tuple[int, int], ...],
    backing_kind: _BackingKind, k_injective_map: bool, broadcast: bool, producer: str, port: str, quant: str = "",
    linear_role: str = "", parameter_id: str = "", block_shape: tuple[int, int] | tuple[()] = (),
) -> _ContractionBinding:
    tv_strides = (strides[0], strides[1]) if len(strides) == _pg.MATRIX_2D_RANK else (shape[1], 1)
    tv = TensorValue(
        producer=producer, dtype=parse_dtype_code(dtype), layout=TensorLayout(shape, tv_strides, offset, shape),
        output=port, quant=quant, layout_kind=parse_operand_layout_kind(layout_kind), storage=alloc_id, state_version=Slot.of(version),
    )
    return _ContractionBinding(
        role=role, allocation_id=alloc_id, version=version, shape=shape, strides=strides, offset=offset,
        dtype=tv.dtype, elem_bits=elem_bits, layout_kind=tv.layout_kind, byte_intervals=byte_intervals, tensor_value=tv,
        backing_kind=backing_kind, k_injective_map=k_injective_map, broadcast=broadcast, producer=producer, port=port,
        linear_role=linear_role, parameter_id=parameter_id, block_shape=block_shape,
    )


def _resolve_root_backing(
    value: LoweringValue, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]], default_version: int,
) -> tuple[str, str, str, int, int]:
    root, offset = _chase_value_alias(value, outputs_by_id)
    alloc_id = root.storage or f"act:{root.producer}:{root.output}"
    return alloc_id, root.producer, str(root.output), root.state_version.value_or(default_version), offset


def _bind_explicit_contraction_port(
    port: TensorGeometry, *, op_id: str, role: Literal["a", "b"], expected_shape: tuple[int, int],
    abi_dtype: str, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding:
    raw_prod = port.producer.value.value if port.producer.present else ""
    raw_port_name = port.producer_port.value.value if port.producer_port.present else port.port.value
    raw_version = port.data_version.value_or(0)
    version = raw_version if isinstance(raw_version, int) and raw_version >= 0 else 0
    dtype = _pg.require_port_dtype(port.dtype.value.value if port.dtype.present else abi_dtype, f"contraction_operand_dtype_required:{op_id}:{role}")
    elem_bits = _elem_bits_for_dtype(dtype)
    layout = port.layout.value_or(TensorLayoutDeclaration())
    raw_shape = port.shape.value_or(layout.shape.value_or(()))
    shape_2d = (raw_shape[0], raw_shape[1]) if len(raw_shape) == _pg.MATRIX_2D_RANK else expected_shape
    explicit_strides: tuple[int, int] | None = (layout.strides[0], layout.strides[1]) if len(layout.strides) == _pg.MATRIX_2D_RANK else None
    offset, layout_kind = layout.offset, (layout.format if layout.format else _pg.DEFAULT_LAYOUT_STRIDED)
    alloc_id = ""
    backing_kind: _BackingKind = ""
    if raw_prod and raw_prod != "analysis_input":
        if raw_prod not in outputs_by_id:
            raise ModelingError(f"contraction_producer_missing:{op_id}:{raw_prod}")
        candidates = outputs_by_id[raw_prod]
        if not candidates:
            raise ModelingError(f"contraction_producer_output_missing:{op_id}:{raw_prod}:{raw_port_name}")
        if port.producer_port.present:
            matched = next((c for c in candidates if str(c.output) == raw_port_name), None)
            if matched is None:
                raise ModelingError(f"contraction_producer_output_missing:{op_id}:{raw_prod}:{raw_port_name}")
        else:
            matched = next((c for c in candidates if str(c.output) == raw_port_name), candidates[0])
        alloc_id, _, _, version, chased_off = _resolve_root_backing(matched, outputs_by_id, version)
        backing_kind, offset = "activation_producer", offset + chased_off
        if explicit_strides is None and len(m_strides := matched.layout.strides) == _pg.MATRIX_2D_RANK:
            explicit_strides = (m_strides[0], m_strides[1])
    eff_strides: tuple[int, int] | tuple[()] = explicit_strides if explicit_strides is not None else ((shape_2d[1], 1) if layout_kind == _pg.DEFAULT_LAYOUT_STRIDED else ())
    if eff_strides:
        byte_intervals = _byte_intervals_for_2d_view(shape_2d, eff_strides, offset, elem_bits)
    else:
        span_b = (shape_2d[0] * shape_2d[1] * elem_bits + _pg.BITS_PER_BYTE - 1) // _pg.BITS_PER_BYTE
        base_b = (offset * elem_bits) // _pg.BITS_PER_BYTE
        byte_intervals = ((base_b, base_b + span_b),) if span_b > 0 else ()
    return _make_contraction_binding(
        role=role, alloc_id=alloc_id, version=version, shape=shape_2d, strides=eff_strides,
        offset=offset, dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind=backing_kind, k_injective_map=False, broadcast=any(s == 0 for s in eff_strides),
        producer=raw_prod, port=raw_port_name if raw_port_name else role,
    )


def _classify_weight_layout(
    raw_layout: str, *, wt_dtype: str, n: int, k: int, bits_b: int, weight_bytes: float,
) -> tuple[OperandLayoutKind, tuple[int, ...], tuple[int, int] | tuple[()], bool]:
    has_full_bytes = weight_bytes * _pg.BITS_PER_BYTE >= n * k * bits_b
    tok = str(raw_layout).strip().lower().replace("-", "_") if raw_layout else ""
    wt_tok = str(wt_dtype).strip().lower().replace("-", "_") if wt_dtype else ""
    if tok in _KNOWN_STRIDED_LAYOUTS and wt_tok not in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "strided", (k, 1), (), has_full_bytes
    if any(tok.startswith(prefix) for prefix in _KNOWN_NZ_LAYOUT_PREFIXES):
        c0 = lookup_or(_pg.FRACTAL_NZ_C0_BY_BITS, bits_b, _pg.FRACTAL_NZ_M0)
        if "_c0_" in tok and (tail := tok.rsplit("_c0_", 1)[-1]).isdigit() and int(tail) > 0:
            c0 = int(tail)
        return "fractal_nz", (), (_pg.FRACTAL_NZ_M0, c0), has_full_bytes
    if tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS or wt_tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "packed_subbyte", (k, 1), (), has_full_bytes
    return "opaque", (), (), False


def _bind_activation_from_producer_logical(
    node: _LN, *, m: int, k: int, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding | None:
    from mindie_agent.sim.prediction.values.uses import producer_input_values_logical

    act_val = next((v for v in producer_input_values_logical(node, outputs_by_id=outputs_by_id) if v.role == "activation"), None)
    if act_val is None or not act_val.producer or act_val.producer == "analysis_input":
        return None
    if act_val.producer not in outputs_by_id:
        raise ModelingError(f"contraction_producer_missing:{node.op_id}:{act_val.producer}")
    alloc_id, root_prod, root_out, version, chased_off = _resolve_root_backing(act_val, outputs_by_id, 0)
    dtype, layout, layout_kind = act_val.dtype, act_val.layout, act_val.layout_kind
    elem_bits = _elem_bits_for_dtype(dtype)
    strides: tuple[int, int] | tuple[()]
    if len(layout.strides) == _pg.MATRIX_2D_RANK and layout.shape == (m, k):
        strides = (layout.strides[0], layout.strides[1])
    elif layout_kind == _pg.DEFAULT_LAYOUT_STRIDED:
        strides = (k, 1)
    else:
        strides = ()
    byte_intervals = (
        _byte_intervals_for_2d_view((m, k), strides, chased_off, elem_bits) if strides
        else ((((chased_off * elem_bits) // _pg.BITS_PER_BYTE), ((chased_off + m * k) * elem_bits + _pg.BITS_PER_BYTE - 1) // _pg.BITS_PER_BYTE),)
    )
    return _make_contraction_binding(
        role="a", alloc_id=alloc_id, version=version, shape=(m, k), strides=strides, offset=chased_off,
        dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind="activation_producer", k_injective_map=layout_kind == _pg.DEFAULT_LAYOUT_STRIDED,
        broadcast=False, producer=root_prod, port=root_out,
    )


def _bind_placed_checkpoint_weight_logical(
    node: _LN, *, n: int, k: int, wt_dtype: str, op_scope: str, quant_plan: RuntimeQuantPlan | None,
) -> _ContractionBinding | None:
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    packed_wb = float(node.quant.packed_weight_bytes.value_or(0))
    has_wt = node.quant.weight_dtype.present or node.quant.weight_format.present
    weight_bytes = (
        packed_wb or operands.weight_bytes.value_or(0.0)
        or (float((n * k * _elem_bits_for_dtype(wt_dtype) + _pg.BITS_PER_BYTE - 1) // _pg.BITS_PER_BYTE) if has_wt and wt_dtype else 0.0)
    )
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    explicit_wid = backing.allocation_id.value.value if backing.allocation_id.present else ""
    cat = (domain_id_text(matrix.quant_category) or domain_id_text(node.execution.lowering.linear_role) or ("" if node.quant_role == "none" else node.quant_role))
    has_placement = bool(explicit_wid or (cat and weight_bytes > 0.0 and (isinstance(quant_plan, RuntimeQuantPlan) or has_wt)))
    if not has_placement or weight_bytes <= 0.0:
        return None
    problem = matrix.catlass_problem
    raw_base = problem.value.b_base_byte.value_or(0) if problem.present else 0
    raw_ver = problem.value.b_version.value_or(0) if problem.present else 0
    base_byte = raw_base if type(raw_base) is int and raw_base >= 0 else 0
    version = raw_ver if type(raw_ver) is int and raw_ver > 0 else backing.weight_tensor_version.value_or(backing.tensor_version.value_or(0))
    alloc_id = explicit_wid if explicit_wid else f"weight:{op_scope}:l{int(node.layer_idx)}:{cat}:{node.op_id}"
    dtype = _pg.require_port_dtype(wt_dtype, f"contraction_operand_dtype_required:{node.op_id}:b")
    elem_bits = _elem_bits_for_dtype(dtype)
    declared_layout = (node.quant.weight_layout.text_or("") or backing.weight_representation.text_or("") or backing.prepared_checkpoint_weight_layout.text_or(""))
    raw_layout = declared_layout if declared_layout else _pg.DEFAULT_LAYOUT_STRIDED
    layout_kind, strides, block_shape, k_injective_map = _classify_weight_layout(raw_layout, wt_dtype=dtype, n=n, k=k, bits_b=elem_bits, weight_bytes=weight_bytes)
    span_bytes = int(math.ceil(weight_bytes - _pg.CEIL_EPS))
    byte_intervals = ((base_byte, base_byte + span_bytes),) if span_bytes > 0 else ()
    offset_elems = (base_byte * _pg.BITS_PER_BYTE) // elem_bits if elem_bits > 0 else 0
    return _make_contraction_binding(
        role="b", alloc_id=alloc_id, version=version, shape=(n, k), strides=strides, offset=offset_elems,
        dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind="checkpoint_weight", k_injective_map=k_injective_map, broadcast=False, producer="", port="weight", quant=cat,
        linear_role=domain_id_text(node.execution.lowering.linear_role), parameter_id=domain_id_text(node.execution.token_work.parameter_id),
        block_shape=block_shape,
    )


def bind_contraction_operands_logical(
    nodes: Sequence[_LN], *, quant_plan: RuntimeQuantPlan | None = None, scope: _pg.ScopeKind = "target",
) -> dict[str, tuple[_ContractionBinding, _ContractionBinding]]:
    from mindie_agent.sim.prediction.values.typed import produced_values_logical

    if not nodes:
        return {}
    tagged = tuple(_tag_parameter_node_logical(node, scope=scope) for node in nodes)
    outputs_by_id: dict[str, tuple[LoweringValue, ...]] = {n.op_id: produced_values_logical(n) for n in tagged}
    bindings: dict[str, tuple[_ContractionBinding, _ContractionBinding]] = {}
    for node in tagged:
        if node.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        shape = _pg.explicit_matrix_shape(node)
        if len(shape) != _pg.GEMM_SHAPE_RANK:
            continue
        m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
        if m <= 0 or n <= 0 or k <= 0 or node.execution.lowering.matrix_groups.value_or(1) != 1:
            continue
        primary_dt = _pg.node_primary_dtype_text(node)
        act_dt = (
            (node.quant.activation_format.value.value if node.quant.activation_format.present else "")
            or node.quant.input_format.text_or("")
            or (node.quant.input_dtype.value.value if node.quant.input_dtype.present else "")
            or (node.logical_inputs[0].dtype.value if node.logical_inputs else primary_dt)
        )
        wt_dt = node.quant.weight_format.text_or("") or (node.quant.weight_dtype.value.value if node.quant.weight_dtype.present else "") or primary_dt
        explicit_ports = node.ports.tensor_inputs if node.ports.tensor_inputs else node.ports.input_port_versions
        if len(explicit_ports) >= _pg.PAIR_LEN:
            bindings[node.op_id] = (
                _bind_explicit_contraction_port(explicit_ports[0], op_id=node.op_id, role="a", expected_shape=(m, k), abi_dtype=act_dt, outputs_by_id=outputs_by_id),
                _bind_explicit_contraction_port(explicit_ports[1], op_id=node.op_id, role="b", expected_shape=(n, k), abi_dtype=wt_dt, outputs_by_id=outputs_by_id),
            )
            continue
        bind_a_opt = _bind_activation_from_producer_logical(node, m=m, k=k, outputs_by_id=outputs_by_id)
        bind_b_opt = _bind_placed_checkpoint_weight_logical(node, n=n, k=k, wt_dtype=wt_dt, op_scope=_pg.node_scope(node, default_scope=scope), quant_plan=quant_plan)
        if bind_a_opt is not None and bind_b_opt is not None:
            bindings[node.op_id] = (bind_a_opt, bind_b_opt)
    return bindings
