# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA RMSNorm + dynamic quantization and residual + RMSNorm fusion passes."""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import ResourceKey, SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend.native_norm_builders import (
    _GEMMA_NORM,
    _GEMMA_NORM_SOURCE,
    _QUANT_INPUT_DTYPES,
    GAMMA_SOURCE,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software

    _CaptureState = tuple[bool, CaptureSegmentKey]
    _CapturePartition = Mapping[str, _CaptureState]
    _ConsumerSelectors = Sequence[Mapping[str, str]]
    _KernelField = JsonValue | tuple["_KernelField", ...] | Mapping[str, "_KernelField"]

_OWNED_FUSION_ROLES = ("mla_prolog", "compressor")
_OPAQUE_ATTENTION_ROTARY_SYMBOL = Slot.of(SymbolName(cann_symbols.InplacePartialRotaryMul))
_SPLIT_QKV_1D_SYMBOL = Slot.of(SymbolName("split_qkv_rmsnorm_rope_kernel"))
_SPLIT_QKV_FUSED_IMPL = Slot.of("split_qkv_rmsnorm_mrope_fused")
_STATIC_QUANT_SYMBOL = Slot.of(SymbolName("AscendQuantV2"))
_GEMMA_NORM_SYMBOL = Slot.of(SymbolName(_GEMMA_NORM))
_LATENT_MOE_CATEGORY = Slot.of(ResourceKey("latent_moe"))
_MLA_QB_CATEGORY = Slot.of(ResourceKey("mla.q_b"))
_BINARY_RESIDUAL_INPUTS = 2
_RANK_3D = 3
_ASCEND_NATIVE_NORM_IMPL = "ascend_native_norm"
_NORM_FAMILIES = frozenset({"rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant"})
_NORM_QUANT_EXTERNAL_MODES = frozenset({
    "eliminate", "materialize", "native_eliminate", "native_add_eliminate", "native_add_materialize",
})


def _spec_geometry(spec: TensorSpec, port: str, storage_shape: Slot[tuple[int, ...]]) -> TensorGeometry:
    stor = storage_shape.value_or(spec.shape) or spec.shape
    return TensorGeometry(
        PortName(port), Slot.of(spec.dtype), Slot.of(spec.shape),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(spec.shape), storage_shape=Slot.of(stor))),
    )


def _node_storage_shape(node: LogicalOpNode, port: str) -> Slot[tuple[int, ...]]:
    for geo in node.ports.tensor_outputs:
        if geo.port.value == port and geo.layout.present and geo.layout.value.storage_shape.present:
            return geo.layout.value.storage_shape
    if node.ports.output_layout.present and node.ports.output_layout.value.storage_shape.present:
        return node.ports.output_layout.value.storage_shape
    return EMPTY_SLOT


def _parameter_read_bytes_node(node: LogicalOpNode) -> float:
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    typed_reads = operands.parameter_read_bytes.value_or(0.0)
    typed_gamma = node.execution.pointwise.norm_gamma_runtime_bytes.value_or(0.0)
    if isinstance(typed_reads, tuple):
        total = sum(item.bytes for item in typed_reads)
        if typed_gamma and not any(any(t in item.port.value.lower() for t in ("gamma", "weight")) for item in typed_reads):
            total += typed_gamma
    else:
        total = typed_reads
    return max(total, typed_gamma, operands.parameter_bytes.value_or(0.0))


def _parameter_reads_logical(left: LogicalOpNode, right: LogicalOpNode) -> Slot[float | tuple[PortByteCount, ...]]:
    lr = left.execution.operands.value_or(OperandExecutionDeclaration()).parameter_read_bytes
    rr = right.execution.operands.value_or(OperandExecutionDeclaration()).parameter_read_bytes
    if lr.present and rr.present and isinstance(lr.value, tuple) and isinstance(rr.value, tuple):
        return Slot.of(tuple({item.port: item for item in (*lr.value, *rr.value)}.values()))
    return Slot.of(_parameter_read_bytes_node(left) + _parameter_read_bytes_node(right))


def _declared_fusion_owns(node: LogicalOpNode) -> bool:
    return any(m.key.rsplit(".", 1)[-1] in _OWNED_FUSION_ROLES for m in node.execution.lowering.structure_subgraph_memberships)


def _opaque_custom_attention_layers_logical(nodes: Sequence[LogicalOpNode]) -> frozenset[tuple[int, int]]:
    return frozenset(
        (n.stage, n.layer_idx) for n in nodes
        if n.execution.attention.inverse == Slot.of(True) and n.execution.lowering.aclnn_symbol == _OPAQUE_ATTENTION_ROTARY_SYMBOL
    )


def _is_q_head_norm_node(node: LogicalOpNode) -> bool:
    return (
        node.semantic_kind == "rmsnorm" and len(fr.node_primary_shape(node)) == _RANK_3D
        and not node.execution.pointwise.norm_has_weight.value_or(False)
        and node.execution.lowering.structure_block == Slot.of("attention")
    )


def _is_standalone_rmsnorm_node(node: LogicalOpNode) -> bool:
    return (
        node.semantic_kind == "rmsnorm"
        and not node.execution.pointwise.hc_mult.present
        and node.execution.pointwise.norm_has_weight.value_or(False)
        and node.execution.pointwise.norm_gamma_runtime_bytes.present
    )


def _is_dynamic_quantize_node(node: LogicalOpNode) -> bool:
    return node.semantic_kind == "quantize" and not node.source_boundary and node.execution.lowering.native_kind != _STATIC_QUANT_SYMBOL


def _is_latent_norm_node(norm: LogicalOpNode, quant: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, list[str]]) -> bool:
    if (norm.semantic_kind != "rmsnorm" or not norm.execution.pointwise.norm_has_weight.value_or(False)
            or norm.execution.pointwise.norm_gamma_runtime_bytes.present or norm.execution.pointwise.hc_mult.present
            or len(fr.node_primary_shape(norm)) != _BINARY_RESIDUAL_INPUTS):
        return False
    prod_ok = any(
        (p := by_id.get(d)) is not None and p.execution.matrix.present and p.execution.matrix.value.quant_category == _LATENT_MOE_CATEGORY
        for d in norm.data_deps
    )
    cons_ok = any(
        (c := by_id.get(u)) is not None and c.execution.matrix.present and c.execution.matrix.value.quant_category == _LATENT_MOE_CATEGORY
        for u in fr.lookup_or(users, quant.op_id, ())
    )
    return prod_ok or cons_ok


def _is_q_norm_node(norm: LogicalOpNode, quant: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, list[str]]) -> bool:
    if (norm.semantic_kind != "rmsnorm" or norm.execution.lowering.structure_block != Slot.of("attention")
            or len(fr.node_primary_shape(norm)) != _BINARY_RESIDUAL_INPUTS
            or not norm.execution.pointwise.norm_has_weight.value_or(False) or norm.execution.pointwise.hc_mult.present):
        return False
    return any(
        (c := by_id.get(u)) is not None and c.execution.matrix.present and c.execution.matrix.value.quant_category == _MLA_QB_CATEGORY
        for u in fr.lookup_or(users, quant.op_id, ())
    )


def _binding_uses_ascend_native_norm(raw: _KernelField | None) -> bool:
    if isinstance(raw, str):
        return raw == _ASCEND_NATIVE_NORM_IMPL
    if not isinstance(raw, Mapping):
        return False
    if raw.get("implementation") == _ASCEND_NATIVE_NORM_IMPL:
        return True
    if "cases" in raw:
        cases = raw.get("cases") or ()
        if not isinstance(cases, (Sequence, Mapping)):
            raise TypeError("norm_quant_binding_cases_expected")
        if any(isinstance(c, Mapping) and _binding_uses_ascend_native_norm(c.get("binding")) for c in cases):
            return True
        return _binding_uses_ascend_native_norm(raw.get("otherwise"))
    return False


def _ascend_native_norm_quant_scopes(kernels: Mapping[str, _KernelField]) -> tuple[bool, bool]:
    lowerings = kernels.get("lowerings")
    if not isinstance(lowerings, Mapping):
        return False, False
    return _binding_uses_ascend_native_norm(lowerings.get("rmsnorm_quant")), _binding_uses_ascend_native_norm(lowerings.get("add_rmsnorm_quant"))


def _norm_quant_domain(kernels: Mapping[str, _KernelField]) -> tuple[tuple[dict[str, str], ...] | None, str]:
    domains = kernels.get("fusion_domains", {})
    if not isinstance(domains, Mapping) or set(domains) - {"norm_quant"}:
        raise ModelingError("fusion_domains_require_declared_norm_quant_consumer_domain")
    raw = domains.get("norm_quant")
    native_plain, native_add = _ascend_native_norm_quant_scopes(kernels)
    if raw is None:
        return None, ("native_eliminate" if native_plain else "native_add_eliminate" if native_add else "eliminate")
    if not isinstance(raw, Mapping) or set(raw) - {"consumers", "external_outputs"} or "consumers" not in raw:
        raise ModelingError("norm_quant_domain_requires_consumers")
    selectors = raw["consumers"]
    fields, error = {"recipe", "family", "structure_block", "structure_role"}, "norm_quant_consumers_require_semantic_recipe_family_or_structure_selectors"
    if not isinstance(selectors, (list, tuple)):
        raise ModelingError(error)
    rules: list[dict[str, str]] = []
    for item in selectors:
        if not isinstance(item, Mapping) or not item or set(item) - fields:
            raise ModelingError(error)
        rule: dict[str, str] = {}
        for k, v in item.items():
            if not isinstance(v, str) or not v:
                raise ModelingError(error)
            rule[k] = v
        rules.append(rule)
    external = raw.get("external_outputs", "eliminate")
    if not isinstance(external, str) or external not in {"eliminate", "materialize"}:
        raise ModelingError("norm_quant_external_output_mode_unknown")
    if native_plain:
        external = "native_eliminate"
    elif native_add:
        external = "native_add_materialize" if external == "materialize" else "native_add_eliminate"
    return tuple(rules), external


def _consumers_match_logical(consumer_ids: Sequence[str], by_id: Mapping[str, LogicalOpNode], selectors: _ConsumerSelectors | None) -> bool:
    if selectors is None:
        return True

    def matches(node: LogicalOpNode, rule: Mapping[str, str]) -> bool:
        low = node.execution.lowering
        blk, rol = low.structure_block.text_or(""), low.structure_role.text_or("")
        return (
            ("family" not in rule or rule["family"] == node.semantic_kind)
            and ("structure_block" not in rule or rule["structure_block"] == blk)
            and ("structure_role" not in rule or rule["structure_role"] == rol)
        )

    return bool(consumer_ids) and all(any(matches(by_id[nid], r) for r in selectors) for nid in consumer_ids)


def _capture_state(op_id: str, partition: _CapturePartition | None) -> _CaptureState | None:
    return partition.get(op_id) if partition is not None else None


def _is_sandwich_rmsnorm_boundary_logical(norm: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> bool:
    if (norm.source_boundary != "kernel" or not _is_standalone_rmsnorm_node(norm)
            or norm.execution.lowering.native_implementation.present or len(norm.data_deps) != 1):
        return False
    prod = by_id.get(norm.data_deps[0])
    return prod is not None and fr.is_sandwich_residual_node(prod)


def _has_unit_weight_offset_logical(norm: LogicalOpNode) -> bool:
    sem = norm.semantics.value if norm.semantics.present else None
    return norm.execution.pointwise.norm_weight_offset.value_or(0.0) != 0.0 or (isinstance(sem, NormPointwiseSemantics) and sem.gamma_offset != 0.0)


def _feeds_msa_packed_qkv_logical(quant: LogicalOpNode, users: Mapping[str, list[str]], by_id: Mapping[str, LogicalOpNode]) -> bool:
    q_users = fr.lookup_or(users, quant.op_id, ())
    return any(any(p.port.value == "index_query" for p in by_id[u].ports.packed_projection_slices) for u in q_users if u in by_id)


def _can_absorb_residual_logical(
    residual: LogicalOpNode | None, norm: LogicalOpNode, users: Mapping[str, list[str]], positions: Mapping[str, int],
    removed: Collection[str], capture_state: _CapturePartition | None, *, consumer_position: int,
) -> bool:
    return (
        residual is not None and not residual.source_boundary and fr.is_residual_add_node(residual)
        and residual.op_id not in removed and bool(residual.logical_outputs) and bool(norm.logical_outputs)
        and norm.stage == residual.stage and norm.stream == residual.stream
        and math.prod(fr.node_primary_shape(norm)) == math.prod(fr.node_primary_shape(residual))
        and all(u == norm.op_id or positions[u] >= consumer_position for u in fr.lookup_or(users, residual.op_id, ()))
        and _capture_state(norm.op_id, capture_state) == _capture_state(residual.op_id, capture_state)
    )


def _resolve_residual_norm_dep_logical(
    norm: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, list[str]], rebindable_native_norm: bool,
) -> tuple[str | None, str | None]:
    if len(norm.data_deps) == 1:
        return norm.data_deps[0], None
    if rebindable_native_norm and len(norm.data_deps) == _BINARY_RESIDUAL_INPUTS:
        gamma_id = norm.op_id + ".gamma_shift"
        gamma = by_id.get(gamma_id)
        if (gamma_id in norm.data_deps and gamma is not None and gamma.semantic_kind == "elementwise"
                and not gamma.data_deps and gamma.quant.weight_offset.value_or(0.0) != 0.0 and users.get(gamma_id) == [norm.op_id]):
            return next(d for d in norm.data_deps if d != gamma_id), gamma_id
    return None, None


def _gamma_shift_node(anchor: LogicalOpNode, width: int, shift: float, dtype: str, *, op_id: str | None = None) -> LogicalOpNode:
    dt = parse_dtype_code(dtype)
    nbytes = round(width * dtype_bytes(dt.value))
    low = anchor.execution.lowering
    return LogicalOpNode(
        op_id=op_id or (anchor.op_id + ".gamma_shift"), semantic_kind="elementwise",
        layer_idx=anchor.layer_idx, role=anchor.role,
        logical_inputs=(TensorSpec("x", (width,), dt, nbytes),),
        logical_outputs=(TensorSpec("output", (width,), dt, nbytes),),
        data_deps=(), control_deps=(), quant_role="elementwise",
        stage=anchor.stage, requests=anchor.requests, stream=anchor.stream, capture=anchor.capture,
        quant=OpQuantContract(weight_offset=Slot.of(shift)),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            native_source=Slot.of(GAMMA_SOURCE), structure_block=low.structure_block, structure_role=low.structure_role,
        )),
    )


def _declare_gemma_rmsnorm_node(node: LogicalOpNode, *, rows: int, width: int, gamma_dtype: str) -> LogicalOpNode:
    dt_str = fr.node_primary_dtype(node).value
    if dt_str != gamma_dtype or dt_str not in _QUANT_INPUT_DTYPES | {"fp32"}:
        return node
    dt, sh = Slot.of(DTypeCode(dt_str)), Slot.of((rows, width))
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.GemmaRmsNorm), source=Slot.of(_GEMMA_NORM_SOURCE), native_kinds=(_GEMMA_NORM,),
        inputs=(TensorGeometry(PortName("x"), dtype=dt, shape=sh), TensorGeometry(PortName("gamma"), dtype=dt, shape=Slot.of((width,)))),
        outputs=(TensorGeometry(PortName("y"), dtype=dt, shape=sh), TensorGeometry(PortName("rstd"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((rows, 1)))),
    )
    return replace(node, execution=replace(node.execution, lowering=replace(
        node.execution.lowering, native_implementation=Slot.of(call), native_kind=Slot.of(SymbolName(_GEMMA_NORM)),
        rms_norm_source_class=Slot.of("GemmaRMSNorm"),
    )))


def _ensure_dep_input_bound(node: LogicalOpNode, dep_id: str, producer: LogicalOpNode) -> LogicalOpNode:
    if dep_id not in node.data_deps or not producer.logical_outputs:
        return node
    if any(p == dep_id for _, p, _ in node.input_producers):
        return node
    bound = next((b.port.value for b in node.ports.input_bindings.value_or(()) if b.producer.value == dep_id), "")
    spec = (fr.node_output_spec(producer, bound) if bound else None) or producer.logical_outputs[0]
    if not node.input_producers and len(node.logical_inputs) == 1 and len(node.data_deps) == 1:
        return replace(node, logical_inputs=(spec,), input_producers=((0, dep_id, spec.name),))
    return replace(
        node,
        logical_inputs=(*node.logical_inputs, spec),
        input_producers=(*node.input_producers, (len(node.logical_inputs), dep_id, spec.name)),
    )


def _bind_node_deps(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> LogicalOpNode:
    updated = node
    for dep_id in updated.data_deps:
        if (producer := by_id.get(dep_id)) is not None:
            updated = _ensure_dep_input_bound(updated, dep_id, producer)
    return updated


def _bind_redirect_consumers(session: SubgraphRewriteSession, producer_id: str, *, exclude: Collection[str]) -> None:
    if (producer := session.by_id.get(producer_id)) is None or not producer.logical_outputs:
        return
    for cid in session.users_of(producer_id):
        if cid in exclude or (consumer := session.by_id.get(cid)) is None:
            continue
        updated = _ensure_dep_input_bound(consumer, producer_id, producer)
        if updated is not consumer:
            cpos = session.pos[cid]
            session.splice(cpos, cpos, (updated,))


def norm_quant_logical(
    nodes: Sequence[LogicalOpNode], _: str | Software | None, *, consumers: _ConsumerSelectors | None = None,
    external_output: str = "eliminate", capture_state: _CapturePartition | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Lower adjacent ``rmsnorm -> quantize`` into one SSA ``rmsnorm_quant`` node."""
    if external_output not in _NORM_QUANT_EXTERNAL_MODES:
        raise ModelingError("norm_quant_external_output_mode_unknown")
    work = tuple(nodes)
    if any(n.semantic_kind == "quantize" and canonical_format(n.quant.output_format.text_or(fr.node_primary_dtype(n).value)) == "int4" for n in work):
        return work
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    opaque_layers = _opaque_custom_attention_layers_logical(work)
    q_head_layers = frozenset((n.stage, n.layer_idx) for n in work if _is_q_head_norm_node(n))
    pos = {n.op_id: i for i, n in enumerate(work)}
    rewrites: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode, dict[PortRef, PortRef], dict[str, str]]] = []
    removed, residual_targets, fused_ids = set[str](), set[str](), set[str]()
    for quant in work:
        if quant.source_boundary or quant.semantic_kind != "quantize" or len(quant.data_deps) != 1:
            continue
        norm = by_id.get(quant.data_deps[0])
        sandwich = norm is not None and _is_sandwich_rmsnorm_boundary_logical(norm, by_id)
        q_fmt = canonical_format(quant.quant.output_format.text_or(fr.node_primary_dtype(quant).value))
        in_opaque = (
            norm is not None and (quant.stage, quant.layer_idx) in opaque_layers
            and (quant.execution.lowering.structure_block == Slot.of("attention") or norm.execution.lowering.structure_block == Slot.of("attention"))
            and not (q_fmt == "int8" and (quant.stage, quant.layer_idx) in q_head_layers)
        )
        norm_users = fr.lookup_or(users, norm.op_id, ()) if norm is not None else ()
        if (norm is None or (norm.source_boundary and not sandwich) or norm.semantic_kind != "rmsnorm"
                or (_has_unit_weight_offset_logical(norm) and _feeds_msa_packed_qkv_logical(quant, users, by_id))
                or fr.node_primary_shape(norm) != fr.node_primary_shape(quant)
                or norm.stage != quant.stage or norm.stream != quant.stream
                or _declared_fusion_owns(norm) or _declared_fusion_owns(quant)
                or in_opaque or quant.op_id not in norm_users):
            continue
        if not norm.logical_outputs or not quant.logical_outputs:
            continue
        external = [u for u in norm_users if u != quant.op_id]
        norm_primary = norm.logical_outputs[0].name
        norm_names = {s.name for s in norm.logical_outputs}
        ext_norm_outs: set[str] = set()
        for u in external:
            entries = tuple(b for b in by_id[u].ports.input_bindings.value_or(()) if b.producer.value == norm.op_id)
            if entries:
                ext_norm_outs.update(b.port.value if b.port.value in norm_names else norm_primary for b in entries)
            else:
                ext_norm_outs.add(norm_primary)
        ext_primary = norm_primary in ext_norm_outs
        residual = by_id.get(norm.data_deps[0]) if len(norm.data_deps) == 1 else None
        has_res = _can_absorb_residual_logical(residual, norm, users, pos, removed, capture_state, consumer_position=pos[quant.op_id])
        mx_res_bias = q_fmt == "fp8_e4m3" and quant.quant.activation_group_size.value_or(0) > 0 and has_res and not _has_unit_weight_offset_logical(norm)
        plain_int8 = (
            external_output == "native_eliminate" and _is_dynamic_quantize_node(quant)
            and (_is_latent_norm_node(norm, quant, by_id, users)
                 or (_is_q_norm_node(norm, quant, by_id, users) and (quant.stage, quant.layer_idx) in q_head_layers))
        )
        if q_fmt in {"int4", "fp4_e2m1"} or (q_fmt == "int8" and not has_res and not plain_int8) or mx_res_bias:
            continue
        native_applies = external_output == "native_eliminate" or (external_output in {"native_add_eliminate", "native_add_materialize"} and has_res)
        can_mat = external_output in {"materialize", "native_add_materialize"} and not native_applies
        q_users = fr.lookup_or(users, quant.op_id, ())
        if ((ext_primary and not can_mat) or (native_applies and (ext_primary or "rstd" in ext_norm_outs))
                or [u for u in norm_users if by_id[u].semantic_kind == "quantize"] != [quant.op_id]
                or any(pos[u] < pos[quant.op_id] for u in external)
                or _capture_state(norm.op_id, capture_state) != _capture_state(quant.op_id, capture_state)
                or not _consumers_match_logical(q_users, by_id, consumers)):
            continue
        out_geos: list[TensorGeometry] = []
        out_specs: list[TensorSpec] = []
        for idx, spec in enumerate(quant.logical_outputs):
            pname = "payload" if idx == 0 else spec.name
            out_geos.append(_spec_geometry(spec, pname, _node_storage_shape(quant, spec.name)))
            out_specs.append(replace(spec, name=pname))
        exposed_map: dict[str, str] = {}
        exposed_names: list[str] = []
        for spec in norm.logical_outputs:
            if spec.name not in ext_norm_outs:
                continue
            pname = "norm" if spec.name == norm_primary else spec.name
            exposed_map[spec.name] = pname
            exposed_names.append(pname)
            out_geos.append(_spec_geometry(spec, pname, _node_storage_shape(norm, spec.name)))
            out_specs.append(replace(spec, name=pname))
        execution = fr.fold_fusion_execution_logical(quant, (norm, quant), implementation="norm_quant")
        boundary = execution.fusion.fusion_boundary.value
        operands = execution.operands.value_or(OperandExecutionDeclaration())
        fused_id = norm.op_id if sandwich else quant.op_id
        norm_in_dt = fr.node_primary_dtype(norm)
        fused = replace(
            quant, op_id=fused_id, semantic_kind="rmsnorm_quant", data_deps=norm.data_deps, control_deps=norm.control_deps,
            logical_inputs=norm.logical_inputs, input_producers=norm.input_producers, logical_outputs=tuple(out_specs),
            ports=replace(quant.ports, primary_output=Slot.of(PortName("payload")), tensor_outputs=tuple(out_geos), input_bindings=norm.ports.input_bindings),
            quant=replace(
                quant.quant,
                source_dtype=quant.quant.source_dtype if quant.quant.source_dtype.present else Slot.of(norm_in_dt),
                norm_parameter_dtype=norm.quant.norm_parameter_dtype,
                norm_weight_dtype=norm.quant.norm_weight_dtype,
            ),
            execution=replace(
                execution, pointwise=norm.execution.pointwise,
                operands=Slot.of(replace(operands, parameter_read_bytes=_parameter_reads_logical(norm, quant))),
                fusion=replace(execution.fusion, fusion_boundary=Slot.of(replace(boundary, external_outputs=tuple(exposed_names)))),
            ),
        )
        out_map: dict[PortRef, PortRef] = {
            **{
                PortRef(NodeId(norm.op_id), PortName(s.name)): PortRef(
                    NodeId(fused_id), PortName(fr.lookup_or(exposed_map, s.name, "payload")),
                )
                for s in norm.logical_outputs
            },
            **{
                PortRef(NodeId(quant.op_id), PortName(s.name)): PortRef(
                    NodeId(fused_id), PortName("payload" if i == 0 else s.name),
                )
                for i, s in enumerate(quant.logical_outputs)
            },
        }
        aliases = {norm.op_id: fused_id, quant.op_id: fused_id}
        removed.add(quant.op_id if sandwich else norm.op_id)
        fused_ids.add(fused_id)
        if has_res and residual is not None:
            residual_targets.add(fused_id)
            removed.add(residual.op_id)
        rewrites.append((norm, quant, fused, out_map, aliases))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for norm, quant, fused, out_map, aliases in rewrites:
        cur = session.by_id
        if norm.op_id in cur and quant.op_id in cur:
            _bind_redirect_consumers(session, norm.op_id, exclude=(quant.op_id,))
            cur = session.by_id
            cur_norm = cur[norm.op_id]
            bound_norm = _bind_node_deps(cur_norm, cur)
            cur_fused = replace(
                fused, data_deps=bound_norm.data_deps, control_deps=bound_norm.control_deps,
                logical_inputs=bound_norm.logical_inputs, input_producers=bound_norm.input_producers,
                ports=replace(fused.ports, input_bindings=bound_norm.ports.input_bindings),
            )
            fr.apply_subgraph_rewrite_session(
                session, (cur_norm, cur[quant.op_id]), (cur_fused,), out_map,
                preserve_shape=False, preserve_dtype=False, execution_aliases=aliases,
            )
    work = fr.attach_quantized_ports_logical(session.result(), fused_ids)
    return residual_norm_logical(work, None, capture_state=capture_state, targets=residual_targets)


def residual_norm_logical(
    nodes: Sequence[LogicalOpNode], _: str | Software | None, *,
    capture_state: _CapturePartition | None = None, targets: Collection[str] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Fold ``residual_add -> rmsnorm[_quant]`` into one SSA ``add_rmsnorm[_quant]`` node."""
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    pos = {n.op_id: i for i, n in enumerate(work)}
    rewrites: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode | None, LogicalOpNode, dict[PortRef, PortRef]]] = []
    removed, emitted_gammas, fused_ids = set[str](), set[str](), set[str]()
    for norm in work:
        if targets is not None and norm.op_id not in targets:
            continue
        native = norm.execution.lowering.native_implementation
        rebindable = norm.semantic_kind == "rmsnorm_quant" and native.present and native.value.abi_id.value_or("") == "RmsNormDynamicMxQuant"
        if norm.source_boundary or (native.present and not rebindable) or norm.semantic_kind not in {"rmsnorm", "rmsnorm_quant"}:
            continue
        res_dep, gamma_dep = _resolve_residual_norm_dep_logical(norm, by_id, users, rebindable)
        residual = by_id.get(res_dep) if res_dep is not None else None
        if residual is None or not _can_absorb_residual_logical(residual, norm, users, pos, removed, capture_state, consumer_position=pos[norm.op_id]):
            continue
        quantized = norm.semantic_kind == "rmsnorm_quant"
        out_geos: list[TensorGeometry] = []
        out_specs: list[TensorSpec] = []
        for idx, spec in enumerate(norm.logical_outputs):
            pname = "norm" if idx == 0 and not quantized else spec.name
            out_geos.append(_spec_geometry(spec, pname, _node_storage_shape(norm, spec.name)))
            out_specs.append(replace(spec, name=pname))
        res_spec = residual.logical_outputs[0]
        out_geos.append(_spec_geometry(res_spec, "residual", _node_storage_shape(residual, res_spec.name)))
        out_specs.append(replace(res_spec, name="residual"))
        execution = fr.fold_fusion_execution_logical(norm, (residual, norm), implementation="residual_norm")
        boundary = execution.fusion.fusion_boundary.value
        operands = execution.operands.value_or(OperandExecutionDeclaration())
        ext_outs = ("residual",) + (("norm",) if not quantized or any(s.name == "norm" for s in norm.logical_outputs[1:]) else ())
        lowering, pointwise = execution.lowering, execution.pointwise
        fused_deps = residual.data_deps
        fused_inputs, fused_prods = list(residual.logical_inputs), list(residual.input_producers)
        gamma_node: LogicalOpNode | None = None
        norm_sh = fr.node_primary_shape(norm)
        if gamma_dep is not None:
            fused_deps = (*fused_deps, gamma_dep)
            g_spec = by_id[gamma_dep].logical_outputs[0]
            fused_prods.append((len(fused_inputs), gamma_dep, g_spec.name))
            fused_inputs.append(g_spec)
        elif pointwise.norm_weight_offset.value_or(0.0) == 1.0 and len(norm_sh) == _BINARY_RESIDUAL_INPUTS:
            gamma_id = norm.op_id + ".gamma_shift"
            if gamma_id not in by_id and gamma_id not in emitted_gammas:
                g_dt = str(norm.quant.norm_weight_dtype.value_or(fr.node_primary_dtype(residual)))
                gamma_node = _gamma_shift_node(norm, norm_sh[-1], 1.0, g_dt)
                emitted_gammas.add(gamma_id)
                fused_prods.append((len(fused_inputs), gamma_id, gamma_node.logical_outputs[0].name))
                fused_inputs.append(gamma_node.logical_outputs[0])
            fused_deps = (*fused_deps, gamma_id)
        # AscendGemmaRMSNorm.forward_oot adds one in the parameter
        # dtype before npu_add_rms_norm. Preserve the gamma read, but
        # do not apply the scalar again for each activation row.
        external_gamma = len(fused_deps) > len(residual.data_deps)
        if external_gamma:
            pointwise = replace(pointwise, norm_weight_offset=Slot.of(0.0))
        elif not quantized and pointwise.norm_weight_offset.value_or(0.0) == 0.0 and norm.role == "draft" and not lowering.native_kind.present:
            lowering = replace(lowering, native_kind=Slot.of(SymbolName("AddRmsNormBias")))
        if rebindable:
            lowering = replace(lowering, native_implementation=EMPTY_SLOT, native_source=EMPTY_SLOT, native_kind=EMPTY_SLOT)
            operands = replace(operands, native_norm_vector_ops=EMPTY_SLOT, native_norm_quant_vector_ops=EMPTY_SLOT, native_norm_extra_vector_ops=EMPTY_SLOT)
        sem = norm.semantics
        if sem.present and isinstance(sem.value, NormPointwiseSemantics) and (external_gamma or sem.value.gamma_offset == 1.0):
            sem = Slot.of(replace(
                sem.value, op_kind="add_rmsnorm", residual_order="pre_add_emit_both",
                gamma_offset=0.0 if external_gamma else sem.value.gamma_offset,
            ))
        fused_quant = norm.quant
        if quantized and not fused_quant.source_dtype.present:
            fused_quant = replace(fused_quant, source_dtype=Slot.of(fr.node_primary_dtype(residual)))
        fused = replace(
            norm, semantic_kind="add_rmsnorm_quant" if quantized else "add_rmsnorm",
            data_deps=fused_deps, control_deps=residual.control_deps,
            logical_inputs=tuple(fused_inputs), input_producers=tuple(fused_prods), logical_outputs=tuple(out_specs),
            semantics=sem,
            quant=fused_quant,
            ports=replace(norm.ports, primary_output=Slot.of(PortName("payload" if quantized else "norm")),
                          tensor_outputs=tuple(out_geos), input_bindings=residual.ports.input_bindings),
            execution=replace(
                execution, pointwise=pointwise, lowering=lowering,
                operands=Slot.of(replace(operands, parameter_read_bytes=_parameter_reads_logical(residual, norm))),
                fusion=replace(execution.fusion, fusion_boundary=Slot.of(replace(boundary, external_outputs=ext_outs))),
            ),
        )
        out_map: dict[PortRef, PortRef] = {
            PortRef(NodeId(norm.op_id), PortName(s.name)): PortRef(NodeId(norm.op_id), PortName("norm" if i == 0 and not quantized else s.name))
            for i, s in enumerate(norm.logical_outputs)
        }
        for s in residual.logical_outputs:
            out_map[PortRef(NodeId(residual.op_id), PortName(s.name))] = PortRef(NodeId(norm.op_id), PortName("residual"))
        removed.add(residual.op_id)
        fused_ids.add(norm.op_id)
        rewrites.append((residual, norm, gamma_node, fused, out_map))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for residual, norm, gamma_node, fused, out_map in rewrites:
        cur = session.by_id
        if residual.op_id in cur and norm.op_id in cur:
            _bind_redirect_consumers(session, residual.op_id, exclude=(norm.op_id,))
            cur = session.by_id
            cur_res, cur_norm = cur[residual.op_id], cur[norm.op_id]
            bound_res = _bind_node_deps(cur_res, cur)
            extra_deps = tuple(d for d in fused.data_deps if d not in residual.data_deps)
            cur_inputs = list(bound_res.logical_inputs)
            cur_prods = list(bound_res.input_producers)
            for idx, prod_id, port_name in fused.input_producers:
                if prod_id in extra_deps:
                    cur_prods.append((len(cur_inputs), prod_id, port_name))
                    cur_inputs.append(fused.logical_inputs[idx])
            cur_fused = replace(
                fused, data_deps=(*bound_res.data_deps, *extra_deps), control_deps=bound_res.control_deps,
                logical_inputs=tuple(cur_inputs), input_producers=tuple(cur_prods),
                ports=replace(fused.ports, input_bindings=bound_res.ports.input_bindings),
            )
            reps = (gamma_node, cur_fused) if gamma_node is not None else (cur_fused,)
            fr.apply_subgraph_rewrite_session(
                session, (cur_res, cur_norm), reps, out_map,
                preserve_shape=False, preserve_dtype=False, execution_aliases={residual.op_id: norm.op_id},
            )
    return fr.attach_quantized_ports_logical(session.result(), fused_ids)


def _qk_gamma_shifts_logical(
    node: LogicalOpNode, nodes: Sequence[LogicalOpNode], by_id: set[str], *, mrope_qk_shift: bool,
) -> tuple[LogicalOpNode, ...]:
    head_dim = node.execution.attention.head_dim.value_or(0)
    layer_nodes = tuple(x for x in nodes if x.stage == node.stage and x.layer_idx == node.layer_idx) if head_dim > 0 else ()
    standalone = any(x.execution.lowering.native_kind == _GEMMA_NORM_SYMBOL for x in layer_nodes)
    is_mrope = mrope_qk_shift and node.execution.lowering.native_kind != _SPLIT_QKV_1D_SYMBOL
    if not (layer_nodes and (is_mrope or standalone)) or (not standalone and not any(
        _has_unit_weight_offset_logical(x) or x.quant.weight_offset.value_or(0.0) == 1.0 for x in layer_nodes
    )):
        return ()
    ctrl = (node.data_deps[0],) if node.data_deps else ()
    ctrl_slot = Slot.of((ControlEdgeRecord(NodeId(node.data_deps[0])),)) if node.data_deps else EMPTY_SLOT
    roles = ("q", "k") if any(t.port.value == "key" for t in node.ports.tensor_outputs) else ("q",)
    dt = fr.node_primary_dtype(node).value
    return tuple(
        replace(s, control_deps=ctrl, ports=replace(s.ports, control_edges=ctrl_slot)) if ctrl else s
        for suffix in roles if (sid := f"{node.op_id}.{suffix}_norm.gamma_shift") not in by_id
        for s in (_gamma_shift_node(node, head_dim, 1.0, dt, op_id=sid),)
    )


def lower_standalone_unit_offset_norms_logical(
    nodes: Sequence[LogicalOpNode], *, arch: str, mrope_qk_shift: bool = True, fp32_residual: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Lower standalone unit-offset RMSNorms (A2/A3 GemmaRmsNorm, A5 Adds+RmsNorm) on SSA nodes."""
    work = tuple(nodes)
    if arch not in {"a2", "a3", "a5"}:
        return work
    first_l0_attn = {
        st: next((n.op_id for n in work if n.layer_idx == 0 and n.stage == st
                  and n.semantic_kind in _NORM_FAMILIES and n.execution.lowering.structure_block == Slot.of("attention")), "")
        for st in {n.stage for n in work if n.layer_idx == 0}
    }
    by_id, out, changed = {n.op_id for n in work}, list[LogicalOpNode](), False
    for node in work:
        bd = node.execution.fusion.fusion_boundary
        if (bd.present and bd.value.implementation == _SPLIT_QKV_FUSED_IMPL
                and (shifts := _qk_gamma_shifts_logical(node, work, by_id, mrope_qk_shift=mrope_qk_shift))):
            edges = (*node.ports.control_edges.value_or(()), *(ControlEdgeRecord(NodeId(s.op_id)) for s in shifts))
            out.extend((
                *shifts,
                replace(
                    node, control_deps=(*node.control_deps, *(s.op_id for s in shifts)),
                    ports=replace(node.ports, control_edges=Slot.of(edges)),
                ),
            ))
            by_id.update(s.op_id for s in shifts)
            changed = True
            continue
        sh = fr.node_primary_shape(node)
        if not _is_standalone_rmsnorm_node(node) or len(sh) != _BINARY_RESIDUAL_INPUTS or not _has_unit_weight_offset_logical(node):
            out.append(node)
            continue
        is_l0 = node.layer_idx == 0 and node.stage in first_l0_attn and node.op_id == first_l0_attn[node.stage]
        has_native = node.execution.lowering.native_implementation.present
        rows, width = sh
        gamma_dt = str(node.quant.norm_weight_dtype.value_or(fr.node_primary_dtype(node)))
        if arch == "a5" and not fp32_residual and (is_l0 or has_native):
            gamma_id = node.op_id + ".gamma_shift"
            if gamma_id not in by_id:
                out.append(_gamma_shift_node(node, width, 1.0, gamma_dt))
                by_id.add(gamma_id)
            sem = node.semantics
            if sem.present and isinstance(sem.value, NormPointwiseSemantics) and sem.value.gamma_offset != 0.0:
                sem = Slot.of(replace(sem.value, gamma_offset=0.0))
            out.append(replace(
                node, data_deps=node.data_deps if gamma_id in node.data_deps else (*node.data_deps, gamma_id), semantics=sem,
                execution=replace(
                    node.execution, pointwise=replace(node.execution.pointwise, norm_weight_offset=Slot.of(0.0)),
                    lowering=replace(node.execution.lowering, native_implementation=EMPTY_SLOT, native_kind=EMPTY_SLOT),
                ),
            ))
            changed = True
        elif arch in {"a2", "a3"} and is_l0 and not has_native:
            out.append(_declare_gemma_rmsnorm_node(node, rows=rows, width=width, gamma_dtype=gamma_dt))
            changed = True
        else:
            out.append(node)
    return tuple(out) if changed else work


__all__ = (
    "_norm_quant_domain",
    "lower_standalone_unit_offset_norms_logical",
    "norm_quant_logical",
    "residual_norm_logical",
)
