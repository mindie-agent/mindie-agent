# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Representation conversions and structural kernel fusion over SSA ``LogicalOpNode`` graphs."""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.ir import (
    ResolvedFeaturePlan,
    op_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
)
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend import moe_ffn_rewrite as mfr
from mindie_agent.sim.prediction.frontend import norm_quant_rewrite as nqr
from mindie_agent.sim.prediction.frontend.mla_resource_fusion import _capture_segment_key_logical
from mindie_agent.sim.prediction.frontend.shared_expert_builders import lower_shared_experts_logical
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import JsonValue
from mindie_agent.sim.schema.stack import STACK_HOOKS, StackValue

from . import rewrite_mhc_rules as mhc
from .sharding.local_tp import tp_mc2_overlap_fusion_logical

if TYPE_CHECKING:
    from .frontend.software_bindings import Selection


CaptureAssignment = tuple[bool | None, CaptureSegmentKey | None]
CaptureState = dict[str, CaptureAssignment]
_LogicalPass = Callable[[Sequence[LogicalOpNode], str], Sequence[LogicalOpNode]]


TORCH_COMPILE_PASSES = frozenset({"norm_quant", "activation_quant", "gmm_swiglu_quant", "moe_tail_residual"})
NPUGRAPH_EX_PASSES = frozenset({"gmm_swiglu_quant", "moe_tail_residual"})
NATIVE_EXCLUSION_ROLES = MappingProxyType({
    "activation_quant": frozenset({"situ_quant", "grouped_gate_up_situ_quant", "grouped_gate_up_activation_quant"}),
    "mhc_boundary_pr": frozenset({"hc_pre", "hc_post"}),
    "mhc_boundary_ideal": frozenset({"hc_pre", "hc_post"}),
})
_LOW_PRECISION_ACTIVATION_FORMATS = frozenset({"int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "fp4_e2m1", "mxfp8", "mxfp4"})
_STATIC_ACT_QUANT_PREFIX = "static_act_quant."
_STATIC_ROLE_BY_CATEGORY: Mapping[str, str] = MappingProxyType({
    "mla.q_a": "mla.q_a_proj", "mla.kv_a": "mla.kv_a_proj_with_mqa",
    "mla.q_b": "mla.q_b_proj", "mla.o": "mla.o_proj", "indexer.wq": "mla.q_b_proj",
})
_PHASE_DEP = re.compile(r"^(.*)\.(?:prefill|decode)_(\d+)(?:\.(.*))?$")
_SCALE_PORTS = frozenset({"activation_scales", "scale"})
_NON_ACTIVATION_PORTS = frozenset({"activation_scales", "scale", "group_list"})
_ROUTING_OUTPUT_PORTS = frozenset({"weights", "probs", "ids", "expert_idx", "inverse_indices", "group_list"})
NO_WORK, LOCAL_REDUCTION_SHARDS, COMPLETE_LOCAL_REDUCTION = 0, 1, "complete_local"


class _MatrixWrapperOptions:
    def __init__(self, options: Mapping[str, StackValue]) -> None:
        raw = options.get("projection_recipes", ())
        if not isinstance(raw, (list, tuple)):
            raise ModelingError("operator_array_expected:projection_recipes")
        if not all(isinstance(item, str) for item in raw):
            raise ModelingError("operator_text_expected:projection_recipes")
        self.projection_recipes = tuple(str(item) for item in raw)

    def text_list(self, key: str) -> tuple[str, ...]:
        if key == "projection_recipes":
            return self.projection_recipes
        raise ModelingError(f"matrix_wrapper_unknown_option:{key}")


@dataclass(frozen=True, slots=True)
class _ActivationScaleGeometry:
    group_size: int
    shape: tuple[int, ...]
    format: str
    byte_count: float


@dataclass(frozen=True, slots=True)
class _ResolvedMatmulInput:
    producer: str
    output_port: str
    read_dtype: str
    logical_shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    read_bytes: float
    state_key: tuple[Hashable, ...]


def _native_group_members_logical(nodes: Sequence[LogicalOpNode], roles: Collection[str]) -> frozenset[str]:
    if not roles:
        return frozenset()
    return frozenset(n.op_id for g, _, g_nodes in fr.resolve_subgraph_groups_logical(nodes) if g.role.text_or("") in roles for n in g_nodes)


def _rewrite_outside_native_groups_logical(
    fn: _LogicalPass, nodes: Sequence[LogicalOpNode], source_dtype: str, excluded: Collection[str],
) -> tuple[LogicalOpNode, ...]:
    kept = tuple(n for n in nodes if n.op_id not in excluded)
    transformed = tuple(fn(kept, source_dtype))
    t_by_id = {n.op_id: n for n in transformed}
    rep_of: dict[str, str] = {}
    for n in transformed:
        for origin in n.execution.fusion.fused_origin_scopes:
            if origin.op_id not in t_by_id:
                rep_of.setdefault(origin.op_id, n.op_id)
    rebuilt = [fr.lookup_or(t_by_id, n.op_id, n) for n in nodes if n.op_id in t_by_id or n.op_id in excluded]
    seen = {n.op_id for n in rebuilt}
    rebuilt.extend(n for n in transformed if n.op_id not in seen)
    aliased: list[LogicalOpNode] = []
    for n in rebuilt:
        deps = tuple(dict.fromkeys((fr.lookup_or(rep_of, dep, dep) for dep in n.data_deps), False))
        prods = tuple((i, fr.lookup_or(rep_of, p, p), port) for i, p, port in n.input_producers)
        if deps != n.data_deps or prods != n.input_producers:
            n = replace(n, data_deps=deps, input_producers=prods)
        aliased.append(n)
    removed = {n.op_id for n in kept} - set(t_by_id)
    return tuple(nodes) if any(d in removed for n in aliased for d in n.data_deps) else tuple(aliased)


def _clean_float_matmul_stale_scales_logical(node: LogicalOpNode) -> tuple[LogicalOpNode, bool]:
    if node.execution.lowering.program_kind.text_or("") != "matmul":
        return node, False
    q = node.quant
    act_fmt = q.activation_format.value.value if q.activation_format.present else fr.node_primary_dtype(node).value
    if act_fmt.lower().replace("-", "_") in _LOW_PRECISION_ACTIVATION_FORMATS:
        return node, False
    ex = node.execution
    if ex.operands.present and ex.operands.value.activation_scale_in_mte2.present:
        ex = replace(ex, operands=Slot.of(replace(ex.operands.value, activation_scale_in_mte2=EMPTY_SLOT)))
    return replace(node, execution=ex, quant=_clear_static_act_scales_logical(node).quant), True


def _clear_static_act_scales_logical(node: LogicalOpNode) -> LogicalOpNode:
    return replace(node, quant=replace(node.quant, activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT))


def _row_shape_logical(node: LogicalOpNode, shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cap = node.capture
    active = cap.value.graph_active_query_rows.value_or(-1) if cap.present else -1
    physical = cap.value.graph_physical_query_rows.value_or(-1) if cap.present else -1
    seg = node.execution.operands.present and bool(node.execution.operands.value.activation_input_segments)
    if (shape and 0 <= active <= physical and shape[0] == physical and not node.execution.token_work.expected_rows.present
            and not node.execution.moe.routing_basis.present and not node.quant.packed_layout.present and not seg):
        return (active, *shape[1:]), shape
    return shape, shape


def _select_node_output(node: LogicalOpNode | None, requested: str | None) -> tuple[TensorSpec | None, str]:
    """Bind the quantizer to the actual SSA result, including a plain norm's output."""
    if node is None or not node.logical_outputs:
        return None, ""
    primary = node.ports.primary_output
    port = requested or (primary.value.value if primary.present else "")
    spec = fr.node_output_spec(node, port)
    return (spec, spec.name) if spec is not None else (None, "")


def _resolve_matmul_input_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], source_dtype: str, shape_rows: int, expected_rows: float, cols: int,
) -> _ResolvedMatmulInput:
    operands = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration())
    if not node.data_deps and not (source_dtype or node.quant.input_format.present):
        raise ModelingError("activation_quantization_requires_typed_operand:" + node.op_id)
    grp_prod = operands.group_list_producer.value.value if operands.group_list_producer.present else ""
    act_deps = tuple(d for d in node.data_deps if d != grp_prod) or node.data_deps
    ports_by_dep: dict[str, list[str]] = {}
    for prod, port in (
        ((r.producer.value, r.port.value) for r in node.ports.input_bindings.value) if node.ports.input_bindings.present
        else ((p, pt) for _, p, pt in node.input_producers)
    ):
        ports_by_dep.setdefault(prod, []).append(port)
    scale_prod = operands.activation_scale_producer.value.value if operands.activation_scale_producer.present else next(
        (d for d in act_deps if d in ports_by_dep and any(p in _SCALE_PORTS for p in ports_by_dep[d])), "",
    )
    payload_prod = node.ports.payload_producer.value.value if node.ports.payload_producer.present else ""
    payload_out = node.ports.source_output.value.value if node.ports.source_output.present else ""

    def _selected(dep_id: str) -> tuple[TensorSpec | None, str]:
        prod_n = by_id.get(dep_id)
        if dep_id not in ports_by_dep:
            return _select_node_output(prod_n, None)
        dep_ports = ports_by_dep[dep_id]
        for p in sorted(dep_ports, key=_SCALE_PORTS.__contains__):
            if (res := _select_node_output(prod_n, p))[0] is not None:
                return res
        return _select_node_output(prod_n, None)

    if payload_prod:
        dep = payload_prod
    else:
        cands = tuple(d for d in act_deps if d != scale_prod) or act_deps
        port_dep = next((d for d in act_deps if d in ports_by_dep and any(p not in _NON_ACTIVATION_PORTS for p in ports_by_dep[d])), "")
        if node.semantic_kind in {"grouped_gemm", "grouped_moe"}:
            axis = -2 if operands.is_a_trans.value_or(False) else -1
            port_dep = next((d for d in cands if (s := _selected(d))[0] is not None and s[1] not in _ROUTING_OUTPUT_PORTS and len(s[0].shape) >= 2 and s[0].shape[axis] == cols), port_dep)
        dep = port_dep or (cands[0] if cands else "")
    spec, out_name = _select_node_output(by_id.get(dep), payload_out) if dep and payload_out else (None, "")
    if spec is None and dep:
        spec, out_name = _selected(dep)
    logical, storage = _row_shape_logical(node, (shape_rows, cols))
    exp_elems = expected_rows * cols if node.execution.token_work.expected_rows.present and expected_rows != shape_rows else None
    joined = operands.activation_concat_shape.present
    if operands.activation_concat_axis.present:
        view = node.ports.native_tensor_view
        if not view.present or not view.value.shape.present:
            raise ModelingError("activation_concat_requires_native_tensor_shape")
        logical, storage, joined = *_row_shape_logical(node, view.value.shape.value), True
    elif not joined and not payload_prod and len(act_deps) > 1 and (
        _PHASE_DEP.fullmatch(dep) or (node.role == "mixed" and domain_id_text(node.execution.matrix.value_or(op_extended_contracts.MatrixExecutionDeclaration()).quant_category) == "mla.o")
    ):
        joined = all(by_id.get(d) is not None and bool(by_id[d].logical_outputs) for d in dict.fromkeys(act_deps, False))
    strides: tuple[int, ...]
    state_key: tuple[Hashable, ...]
    if spec is None:
        read_dtype = (source_dtype if dep not in by_id and source_dtype else "") or node.quant.input_format.text_or("") or (node.quant.activation_format.value.value if node.quant.activation_format.present else "")
        if not read_dtype:
            raise ModelingError("activation_quantization_requires_typed_operand:" + node.op_id)
        out_name, strides, offset, lay_storage, state_key = "activation", (), 0, storage, (EMPTY_SLOT, EMPTY_SLOT)
    else:
        prod_node = by_id[dep]
        read_dtype, lay = spec.dtype.value, prod_node.ports.output_layout.value if prod_node.ports.output_layout.present else None
        strides, offset = (lay.strides, lay.offset) if lay is not None else ((), 0)
        lay_storage = lay.storage_shape.value if lay is not None and lay.storage_shape.present else storage
        state_key = (prod_node.ports.input_port_versions, prod_node.ports.materialization)
    read_bytes = (
        float(expected_rows * cols * dtype_bytes(read_dtype)) if (storage and logical and storage != logical and expected_rows == storage[0]) or not logical
        else (float(math.prod(logical)) if exp_elems is None else float(exp_elems)) * dtype_bytes(read_dtype)
    )
    return _ResolvedMatmulInput("" if joined else dep, out_name or "output", read_dtype, logical, lay_storage, strides, offset, read_bytes, state_key)


def _build_activation_quantizer_logical(
    node: LogicalOpNode, cols: int, shape_rows: int, expected_rows: float, resolved: _ResolvedMatmulInput,
    output_dtype: str, scale: _ActivationScaleGeometry, by_id: Mapping[str, LogicalOpNode], *, static_per_tensor: bool = False,
) -> LogicalOpNode:
    operands, src_low = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration()), node.execution.lowering
    deps = node.data_deps[:operands.activation_concat_inputs.value_or(len(node.data_deps))]
    if operands.group_list_producer.present and len(deps) > 1:
        deps = tuple(dep for dep in deps if dep != operands.group_list_producer.value.value)
    lowering = op_execution_contracts.OpLoweringContract(
        structure_block=src_low.structure_block, structure_role=src_low.structure_role,
        native_kind=Slot.of(SymbolName("AscendQuantV2")) if static_per_tensor else EMPTY_SLOT,
    )
    quant_contract = op_contracts.OpQuantContract(
        input_format=Slot.of(op_enums.parse_numeric_format(resolved.read_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
        activation_group_size=EMPTY_SLOT if static_per_tensor else Slot.of(scale.group_size),
        activation_scale_shape=EMPTY_SLOT if static_per_tensor else Slot.of(scale.shape),
        activation_scale_format=EMPTY_SLOT if static_per_tensor else Slot.of(op_enums.parse_scale_format(scale.format)),
        activation_scale_bytes=EMPTY_SLOT if static_per_tensor else Slot.of(scale.byte_count),
    )
    source_id = resolved.producer or (node.data_deps[0] if node.data_deps else "")
    source = by_id.get(source_id)
    sp_view = source is not None and source.sharding.sequence_parallel.present and source.ports.materialization.text_or("") == "view"
    in_b = () if sp_view else (op_contracts.PortBindingRecord(NodeId(source_id), PortName(resolved.output_port)),)
    source_shape = resolved.logical_shape
    payload_shape: tuple[int, ...] = (shape_rows, cols)
    native = src_low.native_implementation
    if native.present and "TransposeQuantBatchMatMul" in native.value.native_kinds:
        declared = native.value.inputs[0].shape.value
        if math.prod(declared) != shape_rows * cols or declared[-1] != cols:
            raise ModelingError(f"transpose_quant_activation_geometry:{node.op_id}")
        source_shape = payload_shape = declared
    in_spec = TensorSpec(resolved.output_port, source_shape, parse_dtype_code(resolved.read_dtype), round(resolved.read_bytes))
    out_specs: tuple[TensorSpec, ...] = (
        TensorSpec("payload", payload_shape, parse_dtype_code(output_dtype), round(expected_rows * cols * dtype_bytes(output_dtype))),
    )
    if not static_per_tensor:
        scale_shape = scale.shape or ((shape_rows,) if shape_rows else ())
        out_specs += (TensorSpec("activation_scales", scale_shape, parse_dtype_code(scale.format), round(scale.byte_count)),)
    return LogicalOpNode(
        op_id=node.op_id + ".quantize", semantic_kind="quantize", layer_idx=node.layer_idx, role=node.role,
        logical_inputs=() if sp_view else (in_spec,), logical_outputs=out_specs, data_deps=deps, control_deps=node.control_deps,
        quant_role=src_low.structure_role.value if src_low.structure_role.present else "quantize",
        input_producers=() if sp_view else ((0, source_id, resolved.output_port),), logical_attrs=LogicalOpAttributes(),
        ports=op_contracts.OpPortContract(
            primary_output=Slot.of(PortName("payload")), input_bindings=Slot.of(in_b) if in_b else EMPTY_SLOT,
            control_edges=node.ports.control_edges,
        ),
        quant=quant_contract, capture=node.capture, stage=node.stage, requests=node.requests, stream=node.stream,
        source_boundary="kernel" if static_per_tensor else "",
        execution=op_execution_contracts.OpExecutionContract(
            token_work=op_execution_contracts.OpTokenWorkContract(expected_rows=node.execution.token_work.expected_rows), lowering=lowering,
            operands=Slot.of(op_extended_contracts.OperandExecutionDeclaration(activation_concat_inputs=operands.activation_concat_inputs, activation_concat_shape=operands.activation_concat_shape)),
        ),
    )


def activation_quantization_logical(
    nodes: Sequence[LogicalOpNode], source_dtype: str, *, static_roles: Collection[str] = (),
) -> tuple[LogicalOpNode, ...]:
    """Insert deduplicated dynamic or static per-tensor activation quantizers in pure SSA."""
    result: list[LogicalOpNode] = []
    conversions: dict[tuple[Hashable, ...], LogicalOpNode] = {}
    by_id = {n.op_id: n for n in nodes}
    mlapo_members = (
        {m.value for it in nodes if it.execution.lowering.native_call.present
         and "MlaPreprocess" in it.execution.lowering.native_call.value.native_kinds
         for sg in it.execution.lowering.structure_subgraphs
         if sg.role.text_or("") == "mla_prolog" and sg.key.endswith(".mla_prolog") for m in sg.member_ids}
        if static_roles else set()
    )
    for node in nodes:
        node, is_float = _clean_float_matmul_stale_scales_logical(node)
        quant = node.quant
        scale_b = quant.activation_scale_bytes.value_or(0.0)
        if is_float or bool(node.source_boundary) or node.execution.lowering.program_kind.text_or("") != "matmul" or node.ports.activation_producer.present or not scale_b:
            result.append(node)
            continue
        rows, _, cols = fr.node_matrix_shape(node)
        decl_exp = node.execution.token_work.expected_rows
        expected_rows = decl_exp.value_or(float(rows))
        shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
        compute_dt = quant.compute_format.text_or(fr.node_primary_dtype(node).value)
        output_dtype = quant.activation_format.value.value if quant.activation_format.present else compute_dt
        scale = _ActivationScaleGeometry(quant.activation_group_size.value_or(0), quant.activation_scale_shape.value_or(()), quant.activation_scale_format.text_or(""), scale_b)
        resolved = _resolve_matmul_input_logical(node, by_id, source_dtype, shape_rows, expected_rows, cols)
        cat = domain_id_text(node.execution.matrix.value.quant_category) if node.execution.matrix.present else ""
        is_static = bool(static_roles) and output_dtype == "int8" and scale.group_size in (0, cols) and not node.ports.packed_projection_slices and _STATIC_ROLE_BY_CATEGORY.get(cat) in static_roles
        if is_static and node.op_id in mlapo_members:
            result.append(_clear_static_act_scales_logical(node))
            continue
        sig: tuple[Hashable, ...] = (
            node.data_deps, node.stage, node.role, node.layer_idx, node.requests, node.stream, rows, cols, compute_dt,
            source_dtype, resolved.read_dtype, output_dtype, scale, decl_exp.present, expected_rows, resolved.producer,
            resolved.output_port, resolved.strides, resolved.offset, resolved.storage_shape, resolved.state_key, resolved.read_bytes, is_static,
            node.control_deps, node.ports.control_edges,
        )
        if node.stream in {"dsa_kv_stream", "dsa_indexer_aux"} and sig not in conversions:
            # dsa_v41.forward shares a main-stream quantization before the fork.
            # A wait already dominated by the activation is redundant for this lookup
            # only. Keep all declared waits on the auxiliary matmul.
            edges = node.ports.control_edges.value_or(())
            ctrl = {e.predecessor.value for e in edges} | set(node.control_deps)
            source = by_id.get(resolved.producer)
            redundant = source is not None and ctrl.issubset((*source.data_deps, source.op_id)) and all(e.kind == "control_deps" for e in edges)
            waits = ((), EMPTY_SLOT) if redundant else sig[-2:]
            deps = tuple(d for d in node.data_deps if d not in ctrl or d == resolved.producer) if redundant else node.data_deps
            primary_sig = (deps, *sig[1:5], "", *sig[6:-2], *waits)
            if primary_sig in conversions:
                sig = primary_sig
        if sig not in conversions:
            q_new = _build_activation_quantizer_logical(node, cols, shape_rows, expected_rows, resolved, output_dtype, scale, by_id, static_per_tensor=is_static)
            result.append(q_new)
            conversions[sig] = q_new
        q_node = conversions[sig]
        old_prod = resolved.producer or (node.data_deps[0] if node.data_deps else "")
        operands = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration())
        part_cnt = operands.activation_concat_inputs.value_or(0)
        conv_deps = set(node.data_deps[:part_cnt]) if part_cnt else {old_prod}
        group_source = operands.group_list_producer.value.value if operands.group_list_producer.present else ""
        retained = tuple(dep for dep in node.data_deps if dep not in conv_deps or dep == group_source)
        ret_deps = tuple(dict.fromkeys((q_node.op_id, *retained), False))
        prod_id = NodeId(q_node.op_id)
        new_b = tuple(b for b in node.ports.input_bindings.value_or(()) if b.producer.value not in conv_deps)
        new_b += tuple(op_contracts.PortBindingRecord(prod_id, PortName(t.name)) for t in q_node.logical_outputs)
        kept = [(i, p, port) for i, p, port in node.input_producers if p not in conv_deps]
        new_in = [node.logical_inputs[i] for i, _, _ in kept if i < len(node.logical_inputs)]
        new_pr = [(idx, p, port) for idx, (_, p, port) in enumerate(kept)]
        for sp in q_node.logical_outputs:
            new_pr.append((len(new_in), q_node.op_id, sp.name))
            new_in.append(sp)
        consumer = replace(
            node, data_deps=ret_deps, logical_inputs=tuple(new_in), input_producers=tuple(new_pr),
            ports=replace(node.ports, activation_producer=Slot.of(prod_id), input_bindings=Slot.of(new_b)),
            execution=replace(node.execution, operands=Slot.of(replace(
                operands, activation_concat_inputs=EMPTY_SLOT, activation_concat_shape=EMPTY_SLOT,
                activation_scale_in_mte2=EMPTY_SLOT if is_static else operands.activation_scale_in_mte2,
            ))),
        )
        result.append(_clear_static_act_scales_logical(consumer) if is_static else consumer)
    return tuple(result)


def online_indexer_topk_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Contract single-shard local indexer score + topk pairs via ``ir.graph_rewriter``."""
    del source_dtype
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    rewrites: list[tuple[str, str, LogicalOpNode]] = []
    for topk in work:
        if topk.semantic_kind != "topk" or bool(topk.source_boundary) or len(topk.data_deps) != LOCAL_REDUCTION_SHARDS:
            continue
        score = by_id.get(topk.data_deps[NO_WORK])
        if score is None or bool(score.source_boundary) or score.semantic_kind != "indexer" or users[score.op_id] != [topk.op_id] or score.stage != topk.stage or score.stream != topk.stream:
            continue
        attn = score.execution.attention
        if (attn.index_score_shards.value_or(0) != LOCAL_REDUCTION_SHARDS or attn.index_context_partitions.value_or(0) != LOCAL_REDUCTION_SHARDS
                or attn.index_candidate_filter.value_or(False) or attn.index_head_reduction.text_or("") != COMPLETE_LOCAL_REDUCTION
                or _capture_segment_key_logical(score) != _capture_segment_key_logical(topk)):
            continue
        rewrites.append((score.op_id, topk.op_id, replace(
            topk, semantic_kind="indexer", data_deps=score.data_deps, control_deps=score.control_deps,
            logical_inputs=score.logical_inputs, input_producers=score.input_producers,
            ports=replace(topk.ports, input_bindings=score.ports.input_bindings),
            execution=fr.fold_fusion_execution_logical(topk, (score, topk), implementation="index_online_topk"),
            quant=replace(topk.quant, output_format=Slot.of(DTypeCode.INT32)), provenance=topk.provenance.merged(score.provenance),
        )))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for score_id, topk_id, fused in rewrites:
        cur = session.by_id
        if score_id not in cur or topk_id not in cur:
            continue
        cs, ct = cur[score_id], cur[topk_id]
        cf = replace(fused, data_deps=cs.data_deps, control_deps=cs.control_deps, logical_inputs=cs.logical_inputs, input_producers=cs.input_producers, ports=replace(fused.ports, input_bindings=cs.ports.input_bindings))
        out_map = {**{PortRef(NodeId(score_id), PortName(s.name)): PortRef(NodeId(topk_id), PortName(ct.logical_outputs[0].name)) for s in cs.logical_outputs}, **{PortRef(NodeId(topk_id), PortName(s.name)): PortRef(NodeId(topk_id), PortName(s.name)) for s in ct.logical_outputs}}
        fr.apply_subgraph_rewrite_session(session, (cs, ct), (cf,), out_map, preserve_shape=False, preserve_dtype=False, execution_aliases={score_id: topk_id, topk_id: topk_id})
    return session.result()


def _append_control_deps_logical(node: LogicalOpNode, preds: Iterable[str]) -> LogicalOpNode:
    edges = list(node.ports.control_edges.value_or(()))
    deps, ctrl, changed = list(node.data_deps), list(node.control_deps), False
    for pred in preds:
        if pred not in deps:
            deps.append(pred)
            changed = True
        if pred not in ctrl:
            ctrl.append(pred)
            changed = True
        if (edge := op_contracts.ControlEdgeRecord(NodeId(pred))) not in edges:
            edges.append(edge)
            changed = True
    return replace(node, data_deps=tuple(deps), control_deps=tuple(ctrl), ports=replace(node.ports, control_edges=Slot.of(tuple(edges)))) if changed else node


def insert_representations_logical(nodes: Sequence[LogicalOpNode], runtime: Software, source_dtype: str) -> tuple[tuple[LogicalOpNode, ...], bool]:
    """Insert representation/quantizer SSA nodes and DSA stream barriers."""
    inserted = False
    result = tuple(
        replace(n, stream="") if n.stream == "shared_stream" and (n.role == "draft" or (n.capture.present and n.capture.value.producer_scope == "draft")) else n
        for n in nodes
    )
    if any(n.stream == "dsa_kv_stream" for n in result):
        by_id = {n.op_id: n for n in result}
        result = tuple(
            _append_control_deps_logical(n, (hc_id,))
            if (n.stream == "dsa_kv_stream" and n.op_id.endswith((".kv_a", ".index_weights", ".compress_input_cast", ".compress_values", ".compress_gates"))
                and (norm := by_id.get(f"{n.op_id.rsplit('.', 1)[0]}.norm1")) is not None and norm.data_deps
                and (hc_id := norm.data_deps[0]).endswith(".attention.hc_mix") and hc_id in by_id)
            else n for n in result
        )
    static_roles = frozenset(k.removeprefix(_STATIC_ACT_QUANT_PREFIX) for k, v in runtime.tensor_layouts.items()
                             if isinstance(k, str) and k.startswith(_STATIC_ACT_QUANT_PREFIX) and v == "static_per_tensor")
    for name in runtime.lowering_passes:
        if name == "activation_quantization":
            result, inserted = activation_quantization_logical(result, source_dtype, static_roles=static_roles), True
    if any(n.stream == "dsa_kv_stream" for n in result):
        tails: dict[str, list[str]] = {}
        weights: dict[str, str] = {}
        for n in result:
            if n.stream == "dsa_kv_stream":
                pfx, _, sfx = n.op_id.rpartition(".")
                if sfx in {"index_weights", "index_weights_fp32", "index_weights_fp16", "index_weights_scale"}:
                    weights[pfx] = n.op_id
                elif sfx in {"kv_store", "compressed_store"}:
                    tails.setdefault(pfx, []).append(n.op_id)
        for pfx, w_id in weights.items():
            tails.setdefault(pfx, []).append(w_id)
        if tails:
            has_inv = {n.op_id.rpartition(".")[0] for n in result if n.op_id.endswith(".output_inverse_rotary")}
            seen, joined = set[str](), list[LogicalOpNode]()
            for n in result:
                pfx, _, sfx = n.op_id.rpartition(".")
                if (sfx == "output_inverse_rotary" if pfx in has_inv else sfx in {"grouped_output_a", "o_proj"}) and pfx in tails and pfx not in seen:
                    seen.add(pfx)
                    n = _append_control_deps_logical(n, tails[pfx])
                joined.append(n)
            result = tuple(joined)
    return result, inserted


def _resolve_runtime_arch_family(
    runtime: Software | None, machine: Hardware | Mapping[str, StackValue] | None = None,
) -> str:
    cands: list[StackValue | None] = []
    if machine is not None:
        cands.extend(
            (machine.get("arch_family"), machine.get("architecture"), machine.get("sku"))
            if isinstance(machine, Mapping)
            else (machine.arch_family, machine.sku)
        )
    if runtime is not None:
        ctx = runtime.stack_context
        cands.extend((ctx.target_arch, ctx.va_profile_hardware_arch, ctx.hardware_sku))
    for raw in cands:
        low = str(raw or "").strip().lower()
        if low in {"a5", "arch35", "dav_3510"} or low.startswith(("ascend950", "ascend910_95")):
            return "a5"
        if low in {"a3", "arch22"} or low.startswith("ascend910_93"):
            return "a3"
        if low in {"a2", "arch20"} or low.startswith("ascend910b"):
            return "a2"
    return ""


def _fp32_residual_enabled(runtime: Software) -> bool:
    report_slot = runtime.stack_context.feature_track_report
    if not report_slot.present:
        return False
    report = report_slot.value
    return any(
        entry.mechanism_id == "fp32_residual_norm_fusion"
        for entry in (*report.active_mechanisms, *report.unmerged_pr_mechanisms)
    )


def _validate_hccl_arch_compatibility(runtime: Software | None, machine: Hardware | Mapping[str, StackValue] | None = None) -> None:
    bindings = runtime.kernels.get("hccl") if runtime is not None else None
    if not isinstance(bindings, Mapping) or not bindings or (arch := _resolve_runtime_arch_family(runtime, machine=machine)) not in {"a2", "a3"}:
        return
    for coll, raw in bindings.items():
        if isinstance(raw, (dict, FrozenJsonMapping)) and (exp := str(raw.get("expansion") or "").strip().upper()).startswith("CCU"):
            raise ModelingError(f"hccl_ccu_unsupported_on_arch:{arch.upper()}:{coll}:{exp}")


def _resolve_native_fusion_options(
    runtime: Software, *, local_tokens: int | None, feature_plan: ResolvedFeaturePlan | None,
) -> Mapping[str, JsonValue] | None:
    from .frontend.software_bindings import select

    bindings = raw if isinstance((raw := runtime.kernels.get("lowerings")), Mapping) else {}
    native = select(bindings, "native_fusion")
    if native is None:
        return None
    spine_mode = runtime.spine_contract.value.deployment_mode if runtime.spine_contract.present else ""
    role = runtime.stack_context.deployment_role or spine_mode
    mla_enabled = feature_plan.fusions.mla_prolog_enabled if feature_plan is not None else role != "pd_prefill"
    suppressed = {"mla_prolog"} if not mla_enabled or local_tokens == 0 else set()
    dec_roles = native.options.get("roles")
    roles = tuple(r for r in dec_roles if isinstance(r, str)) if isinstance(dec_roles, (list, tuple)) else ()
    if suppressed.intersection(roles):
        opts = dict(native.options)
        roles = tuple(name for name in roles if name not in suppressed)
        if not roles:
            return None
        opts["roles"] = list(roles)
        for key in ("program_profiles", "program_options", "traffic_profile"):
            if isinstance((val := opts.get(key)), dict):
                opts[key] = {k: v for k, v in val.items() if k not in suppressed}
        return opts
    return native.options


def apply_resource_fusion_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, *, local_tokens: int | None = None,
    public_outputs: tuple[str, ...] = (), feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Contract declared native resource-fusion subgraphs on a pure SSA graph."""
    work = tuple(nodes)
    options = _resolve_native_fusion_options(runtime, local_tokens=local_tokens, feature_plan=feature_plan)
    if options is None:
        return work
    from .frontend.mla_resource_fusion import lower_native_fusions_logical

    return lower_native_fusions_logical(work, runtime, options, public_outputs=public_outputs,
                                        binding_required=binding_origin(runtime, "lowerings", "native_fusion") == "caller")


LOWERING_PASSES_LOGICAL: Mapping[str, _LogicalPass] = MappingProxyType({
    "activation_quantization": activation_quantization_logical,
    "norm_quant": nqr.norm_quant_logical,
    "residual_norm": nqr.residual_norm_logical,
    "indexer_online_topk": online_indexer_topk_logical,
    "mhc_boundary_pr": partial(mhc.mhc_boundary_fusion_overlap_logical, max_rows=mhc.MHC_DEFAULT_CUTOFF_ROWS, require_captured=True),
    "mhc_boundary_ideal": partial(mhc.mhc_boundary_fusion_overlap_logical, max_rows=0, require_captured=False),
    "activation_quant": mfr.activation_quant_fusion_logical,
    "gmm_swiglu_quant": mfr.gmm_swiglu_quant_fusion_logical,
    "qkv_norm_rope": mhc.qkv_norm_rope_fusion_logical,
    "kda_in_kernel_l2norm": mhc.kda_in_kernel_l2norm_logical,
    "gdn_projection_overlap": mhc.gdn_projection_overlap_logical,
    "moe_tail_residual": mfr.moe_tail_residual_fusion_logical,
    "tp_mc2_overlap": tp_mc2_overlap_fusion_logical,
})


def _after_lowering_passes_logical(
    nodes: tuple[LogicalOpNode, ...],
    runtime: Software,
    source_dtype: str,
    *,
    bindings: Mapping[str, StackValue],
    native_roles: set[str],
    shared_expert: Selection | None,
    shared_caller: bool,
    shared_done: bool,
    rev: str,
    act_q: bool,
    local_tokens: int | None,
    machine: Hardware | Mapping[str, StackValue] | None,
) -> tuple[LogicalOpNode, ...]:
    from .frontend.collective_builders import lower_hccl_logical
    from .frontend.context_parallel_geometry import rewrite_quantized_allreduce_logical
    from .frontend.software_bindings import lower_operators_logical, select

    work = lower_operators_logical(
        rewrite_quantized_allreduce_logical(nodes, runtime, source_dtype),
        bindings,
        activation_quantized=act_q,
        final=True,
    )
    if shared_caller and not shared_done and (act_q or shared_expert is not None):
        work = lower_shared_experts_logical(work, rev, explicit=shared_expert is not None)
    arch = _resolve_runtime_arch_family(runtime, machine=machine)
    workload_domain = runtime.spine_contract.value.workload_domain if runtime.spine_contract.present else ""
    work = nqr.lower_standalone_unit_offset_norms_logical(
        work,
        arch=arch,
        fp32_residual=_fp32_residual_enabled(runtime),
        mrope_qk_shift=(arch == "a5" or workload_domain == "vlm"),
    )
    if arch == "a5":
        from .frontend.gated_activation import expand_a5_clipped_swiglu_chain_logical

        work = expand_a5_clipped_swiglu_chain_logical(work)
    if (g_i8 := select(bindings, "grouped_int8_caller")) is not None:
        if g_i8.name == "ascend_grouped_int32_dequant_swiglu":
            from .frontend import grouped_int32_builders

            work = grouped_int32_builders.lower_logical(work, g_i8.options, native_roles)
        elif g_i8.name == "ascend_mc2_unfused_w8a8":
            from .frontend import mc2_unfused_builders

            work = mc2_unfused_builders.lower_logical(work, g_i8.options, native_roles)
        else:
            raise ModelingError(f"implementation_not_registered:grouped_int8_caller:{g_i8.name}")
    if select(bindings, "group_list_prefix") is not None:
        from .frontend import group_list_builders

        work = group_list_builders.lower_logical(work, native_roles)
    if (w := select(bindings, "matrix_wrapper")) is not None:
        from .frontend.matrix_wrapper_builders import apply_matrix_wrapper_logical

        work = apply_matrix_wrapper_logical(
            work, w.name, _MatrixWrapperOptions(w.options), runtime, local_tokens=local_tokens,
        )
    if (mx := select(bindings, "mx_matrix")) is not None:
        from .frontend import mx_matrix_builders

        work = mx_matrix_builders.apply_logical(work, mx, local_tokens=local_tokens)
    _validate_hccl_arch_compatibility(runtime, machine=machine)
    return lower_hccl_logical(work, runtime, source_dtype)


def lower_implementations_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, source_dtype: str, *,
    passes: Mapping[str, _LogicalPass] | None = None, resource_fusion: bool = True,
    local_tokens: int | None = None, replay_scope: str | None = None,
    capture_state: CaptureState | None = None,
    skip_passes: Collection[str] = (), preactivated: bool = False,
    machine: Hardware | Mapping[str, StackValue] | None = None, feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Single-truth lowering pass scheduler over SSA ``LogicalOpNode`` graphs."""
    from .frontend.software_bindings import lower_operators_logical, select
    from .program.implementation_audit import capture_partition

    work = tuple(nodes)
    bindings = raw if isinstance((raw := runtime.kernels.get("lowerings")), Mapping) else {}
    work = lower_operators_logical(work, bindings)
    if select(bindings, "moe_init_routing") is not None:
        from .frontend.moe_init_builders import apply_logical as apply_moe_init_logical

        work = apply_moe_init_logical(work, runtime)
    consumers, ext_out = nqr._norm_quant_domain(runtime.kernels)
    registry: dict[str, _LogicalPass] = {
        **LOWERING_PASSES_LOGICAL,
        "norm_quant": partial(nqr.norm_quant_logical, consumers=consumers, external_output=ext_out),
        **(passes or {}),
    }
    act_q = bool(preactivated)
    native = select(bindings, "native_fusion")
    sel_roles = native.options.get("roles") if native else None
    native_roles = {r for r in sel_roles if isinstance(r, str)} if isinstance(sel_roles, (list, tuple)) else set()
    en_compile = runtime.enable_torch_compile
    en_ex = en_compile and runtime.enable_npugraph_ex
    shared_expert = select(bindings, "shared_expert")
    spine_stack_id = runtime.spine_contract.value.stack_id if runtime.spine_contract.present else ""
    stack = feature_plan.stack_id if feature_plan is not None else (spine_stack_id or runtime.stack_impl)
    def_stack = STACK_HOOKS.get().default_stack_id.replace("_", "-")
    on_def = stack.replace("_", "-") == def_stack
    shared_caller = not is_raw_eager(runtime) and (shared_expert is not None or on_def)
    rev = runtime.stack_version.strip().lower().removeprefix(f"{def_stack}-") if on_def else runtime.stack_version
    rev = StackReleasePin.ASCEND_V0340RC1.value if on_def and rev in {"", "shipping"} else rev
    shared_done = False
    lpasses = tuple(runtime.lowering_passes)
    for idx, name in enumerate(lpasses):
        if name in skip_passes or (name in TORCH_COMPILE_PASSES and not en_compile) or (name in NPUGRAPH_EX_PASSES and not en_ex):
            continue
        if shared_caller and not shared_done and act_q and name in {"activation_quant", "gmm_swiglu_quant"}:
            shared_done = True
            work = lower_shared_experts_logical(work, rev, explicit=shared_expert is not None)
        ex_roles = NATIVE_EXCLUSION_ROLES.get(name)
        excluded = (
            _native_group_members_logical(work, NATIVE_EXCLUSION_ROLES[name])
            if name == "mhc_boundary_pr"
            else (_native_group_members_logical(work, ex_roles & native_roles) if ex_roles else frozenset())
        )
        act_q |= name == "activation_quantization"
        if name not in registry:
            continue
        if passes is None and name in {"norm_quant", "residual_norm"}:
            st = (
                {k: (c, s) for k, (c, s) in capture_state.items() if c is not None and s is not None}
                if capture_state is not None
                else capture_partition(work, runtime, replay_scope)
            )
            tx: Sequence[LogicalOpNode] = (
                nqr.norm_quant_logical(work, source_dtype, consumers=consumers, external_output=ext_out, capture_state=st)
                if name == "norm_quant"
                else nqr.residual_norm_logical(work, source_dtype, capture_state=st)
            )
        elif excluded:
            tx = _rewrite_outside_native_groups_logical(registry[name], work, source_dtype, excluded)
        else:
            tx = registry[name](work, source_dtype)
        work = tuple(tx)
        pend_res = (
            "residual_norm" in lpasses[idx + 1:]
            and "residual_norm" not in skip_passes
            and ("residual_norm" not in TORCH_COMPILE_PASSES or en_compile)
        )
        step_b = {k: v for k, v in bindings.items() if k != "rmsnorm_quant"} if (pend_res and "rmsnorm_quant" in bindings) else bindings
        work = lower_operators_logical(work, step_b, activation_quantized=act_q)
        if capture_state is not None and (gen := capture_partition(work, runtime, replay_scope)):
            for ident, val in gen.items():
                capture_state.setdefault(ident, val)
    work = _after_lowering_passes_logical(
        work, runtime, source_dtype, bindings=bindings, native_roles=native_roles,
        shared_expert=shared_expert, shared_caller=shared_caller, shared_done=shared_done,
        rev=rev, act_q=act_q, local_tokens=local_tokens, machine=machine,
    )
    return apply_resource_fusion_logical(work, runtime, local_tokens=local_tokens, feature_plan=feature_plan) if resource_fusion else work
