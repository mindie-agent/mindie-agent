# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pre-compilation pure-SSA contractions, logical projection, node enrichment, and ABI resolution.

[Role] Perform floating MLA transpose-BMM rebinding, grouped SwiGLU contraction, SiTU-MX
       contraction, logical projection, pre-compile node enrichment, and op-level ABI resolution.
[Invariants] Zero legacy ingress types, zero sibling private imports; verifies shipping ABI before contracting.
[Timeouts & Locks] Synchronous in-memory graph rewrites with no locks.
[Side-Effect Policy] Returns rewritten immutable tuples of LogicalOpNode and ResolvedAbiCapability records.
"""
from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from typing import Final, Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE_BF16
from mindie_agent.sim.catalog.ops import precision_abi_for_gemm
from mindie_agent.sim.hub import abi_resolver as _ar
from mindie_agent.sim.hub import graph_rewrite as _gr
from mindie_agent.sim.ir import affine_legalize as _af
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import domain_types as _dom
from mindie_agent.sim.ir import feature_plan as _fp
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_contracts as _oc
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_semantics as _sem
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir import subgraph_conservation as _sc
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend import gdn_call_builders
from mindie_agent.sim.prediction.frontend.gated_activation import situ_vector_semantics
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import grouped_swiglu_candidate_logical
from mindie_agent.sim.prediction.frontend.moe_router_builders import MX32_SCALE_GROUP
from mindie_agent.sim.prediction.frontend.native_norm_builders import rms_terms
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution_logical
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_SITU_IMPLEMENTATION
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL
from mindie_agent.sim.prediction.operators.rotary import common as _rot
from mindie_agent.sim.prediction.values.uses import consumer_index_logical
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import operator_choice

from . import abi_query as _aq
from . import semantics as _sm
from . import types as _t
from . import values as _v
from .specs_matrix_attn import matrix_spec
from .types import RANK_2, Node, Ports, lookup_or, matrix_execution, node_deps, node_dtype, unslot

_ABSORPTION_ROLES = frozenset({"key_absorption", "value_expansion"})
_GROUPED_OUT_CAT = "mla.o_a"
_CLIPPED_ACTS = frozenset({"swiglu_clamped", "swigluoai", "swiglustep"})
_MASKED_FILL_MAX_OPERANDS = 3
_FILL_DEVS = frozenset({"Fill", "InplaceFillScalar", "InplaceZero", "MemSet"})
_COPY_DEVS = frozenset({"TensorMove", "ViewCopy", "InplaceCopy", "Slice"})
_ArKind: TypeAlias = Literal["unary", "binary", "reduce"]
_ArOp: TypeAlias = Literal["mul", "sum", "max", "sub", "exp", "div"]


def updated_attrs(op: Node, node: Node, spec: _ls.LeafKernelSpec) -> _od.LogicalOpAttributes:
    if spec.kind == "attention":
        at = op.execution.attention
        tp = unslot(at.attention_traffic_plan)
        pairs = _t.first_slot(at.local_pairs, tp.local_pairs if tp is not None else EMPTY_SLOT, at.attention_score_pairs)
        return replace(node.logical_attrs, attention_local_pairs=pairs)
    if spec.kind == "moe_dispatch" and spec.stage == "mc2_gemm":
        return replace(
            node.logical_attrs,
            matrix_geometry=Slot.of(_od.LogicalMatrixGeometry(*_t.typed_matrix_mnk(op, op.semantic_kind))),
        )
    return node.logical_attrs


def project_logical_node(
    node: Node, by_id: _t.NodesById, values: _t.ValuesById, cache: _t.CacheAbi, *, role: _lg.LogicalRole,
    layer: LayerPlan | None = None, vocab: int = 0, spec_tokens: int = 0,
    join_rows: Slot[int] = EMPTY_SLOT, explicit_cast: bool = False, members: tuple[Node, ...] = ()
) -> Node:
    data, controls = _v.ordered_edges(node, by_id)
    kind, l_attn = _sm.semantic_kind(node), (layer.attention if layer is not None else None)
    if (
        _t.axis(node) == "dcp" or (kind == "mla" and node.sharding.dcp_degree.value_or(1) > 1)
        or kind in {"dcp_attention", "dcp_logsumexp_attention_update"}
    ):
        kind = "dcp"
    elif kind == "attention":
        kind = l_attn if l_attn in {"gqa", "mla"} else "gqa"
    elif kind in {"recurrent_vector", "recurrent_scan", "linear_attention"} and l_attn in {"kda", "gdn"}:
        kind = l_attn
    ins, outs, pub = _v.resolve_inputs(node, data, values, by_id), _v.tensors(values[node.op_id]), _v.caller_output_port(node)
    if _t.is_draft_context_query_ready(node) and pub == "draft_ready":
        outs = (_lg.TensorSpec("draft_ready", (0,), _b.DTypeCode.BOOL, 0),)
    sem = _sm.algebraic_semantics(node, cache, layer, vocab, spec_tokens)
    if explicit_cast and sem.present and isinstance(sem.value, _sem.LinearSemantics) and "cast" not in sem.value.epilogue_order:
        sem = Slot.of(replace(sem.value, epilogue_order=(*sem.value.epilogue_order, "cast")))
    return replace(
        node, semantic_kind=op_enums.parse_kernel_family(kind), role=role,
        logical_inputs=_v.tensors(ins), logical_outputs=outs, data_deps=data, control_deps=controls, semantics=sem,
        input_producers=tuple((i, v["producer"], v["value_id"]) for i, v in enumerate(ins) if v["producer"] in by_id),
        published_call_output_port=_t.slot_if(bool(pub), pub),
        logical_attrs=replace(_sm.logical_attributes(node, cache), iteration_attention_join_rows=join_rows),
        contraction_members=members or node.contraction_members,
    )


def standalone_logical_node(node: Node, cache: _t.CacheAbi) -> Node:
    by_id = {node.op_id: node}
    return project_logical_node(node, by_id, {node.op_id: _v.produced_values_for(node, by_id)}, cache, role=node.role)


def _control_predecessors(node: Node) -> tuple[str, ...]:
    return _t.dedupe_str((*(e.predecessor.value for e in node.ports.control_edges.value_or(())), *node.control_deps))


def _same_schedule_domain(member: Node, anchor: Node) -> bool:
    m_cap, a_cap = _t.node_capture(member), _t.node_capture(anchor)
    return (
        (member.stage, member.layer_idx, member.role, member.stream, m_cap.segment)
        == (anchor.stage, anchor.layer_idx, anchor.role, anchor.stream, a_cap.segment)
        and m_cap.graph_captured == a_cap.graph_captured
    )


def _member_blocked(m: Node, anchor: Node) -> bool:
    return bool(
        m.is_component_exit or m.ports.component_exit.value_or(False)
        or m.published_call_output_port.present or m.ports.published_call_output.present
        or m.source_boundary or _t.node_link_bytes(m) or not _same_schedule_domain(m, anchor)
    )


def enrich_node_for_compile(
    node: Node, by_id: _t.NodesById, case: Case, layer: LayerPlan | None, draft_active: bool, draft_rotary_dim: int
) -> Node:
    ex = node.execution
    attn, rec, shape = ex.attention, ex.recurrent, _t.node_shape(node)
    if layer is not None and layer.attention in {"kda", "gdn"} and node.semantic_kind in _t.RECURRENT_ABIS_FAMILIES:
        deps = node_deps(node)
        src = lookup_or(by_id, deps[0], node) if node.semantic_kind == "triangular_solve" and deps else node
        rec = replace(rec, recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(layer.attention)))
        _, heads, dk, dv = _t.node_recurrent_dims(src)
        if heads and dk and dv:
            rec, attn = replace(rec, dk=Slot.of(dk), dv=Slot.of(dv)), replace(attn, heads=Slot.of(heads))
    if draft_active and _t.is_draft_context_rope(node) and not attn.rotary_dim.present:
        attn = replace(attn, rotary_dim=Slot.of(draft_rotary_dim))
    is_1d_rot = (
        (node.semantic_kind == "rotary" and not _t.is_draft_context_rope(node))
        or (node.semantic_kind == "elementwise" and attn.rotary_dim.present and not ex.lowering.native_kind.present)
    )
    if is_1d_rot and len(shape) == 1 and 0 <= node.layer_idx < len(case.model.layer_plans):
        dim = attn.rotary_dim.value_or(case.model.layer_plans[node.layer_idx].qk_rope_head_dim)
        attn = replace(attn, rotary_dim=Slot.of(dim))
        deps, cap = node_deps(node), unslot(node.capture)
        toks = cap.graph_physical_query_rows.value_or(0) if cap is not None else 0
        if (
            node.role == "prefill" and layer is not None and layer.attention == "mla"
            and node.semantic_kind == "elementwise" and dim and toks and len(deps) == RANK_2
            and all(_t.node_shape(by_id[d])[:1] == (toks,) for d in deps if d in by_id)
            and (comb := _rot.combined_rotary_shape(shape[0], toks, dim)) is not None
        ):
            attn = replace(attn, prefill_rotary_shape=Slot.of(comb))
    if _t.is_short_convolution(node) and layer is not None and not rec.kernel_width.present:
        rec = replace(rec, kernel_width=Slot.of(layer.conv_kernel))
    if attn is ex.attention and rec is ex.recurrent:
        return node
    return replace(node, execution=replace(ex, attention=attn, recurrent=rec))


def resolve_op_abi(
    op: Node, abi_node: Node, query: AbiQueryKey | None, transfer: _af.AffineTransfer | None,
    vec_decl: _sem.VectorSemantics | None, hw: _t.HwEnv, policy: _t.Policy, snap: _t.AbiSnap,
    resolver: _t.PlanAbiResolver, feat: _t.FeatSlot, q_bind: _t.QuantBind, layer: LayerPlan | None,
    layout: str, inputs: _t.Values, in_ports: Ports, abi_out: _t.AbiPorts, out_ports: Ports, ideal: bool
) -> _t.AbiCap:
    low, loc_pol = op.execution.lowering, policy
    nat_call, nat_vec = unslot(low.native_call), unslot(low.native_implementation)
    if (
        not ideal and vec_decl is not None and nat_vec is not None
        and _ar._binding_for(policy.caller_pins, abi_node).value_or("") == ""
        and (pin := (query.abi_id if query is not None else nat_vec.abi_id.value_or("")))
    ):
        loc_pol = replace(policy, caller_pins=(*policy.caller_pins, _fp.AbiPinBinding(op.op_id, _dom.KernelId(pin))))
    rec_k = unslot(_t.kernels(op).recurrent)
    auto_pin = (
        not ideal and query is not None and _ar._binding_for(loc_pol.caller_pins, abi_node).value_or("") == ""
        and (
            _t.is_hc_native_op(op) or query.abi_id in {cann_symbols.MoeTokenUnpermute, "_swiglustep_kernel"}
            or (_t.sparse_mla_prefill(op) and query.abi_id == cann_symbols.SparseFlashAttention)
            or (rec_k is not None and rec_k.variant == "recover_ssm_verify" and rec_k.gdn.present)
        )
    )
    if auto_pin and query is not None:
        loc_pol = replace(loc_pol, caller_pins=(*loc_pol.caller_pins, _fp.AbiPinBinding(op.op_id, _dom.KernelId(query.abi_id))))
    if transfer is not None:
        return _gr.bind_affine_transfer(transfer, snap, hw.soc_arch, ideal=ideal)
    if (
        not ideal and vec_decl is not None and query is not None
        and (
            query.abi_id in {_t.SITU_MX, GROUPED_SITU_IMPLEMENTATION, cann_symbols.RmsNormDynamicMxQuant}
            or (nat_vec is not None and query.abi_id in _aq.VECTOR_NATIVE_PORTS)
        )
    ):
        return _aq.bind_vector_native_abi(query, snap, hw)
    if (
        not ideal and nat_call is not None and nat_call.abi_id.value_or("") == DISPATCH_FFN_COMBINE_BF16
        and _ar._binding_for(policy.caller_pins, abi_node).value_or(DISPATCH_FFN_COMBINE_BF16) == DISPATCH_FFN_COMBINE_BF16
    ):
        return _aq.bind_dispatch_ffn_bf16(op, query, q_bind)
    if query is not None and (mg := unslot(op.execution.moe.megamoe_geometry)) is not None and layer is not None:
        query = _aq.megamoe_query(query, mg.base, q_bind, layer)
    if ideal:
        abi_in = _v.ideal_input_ports(inputs, in_ports)
        abi_node = replace(
            abi_node,
            logical_inputs=tuple(_lg.TensorSpec(p.role, p.shape, _t.dt_code(p.dtype), pt.payload_bytes) for p, pt in zip(abi_in, in_ports, strict=True)),
            logical_outputs=tuple(_lg.TensorSpec(p.role, p.shape, _t.dt_code(p.dtype), pt.payload_bytes) for p, pt in zip(abi_out, out_ports, strict=True)),
        )
        query = replace(query, operands=abi_in, outputs=abi_out) if query is not None else None
    ev_q = gdn_call_builders.gdn_state_abi_evidence(query, _t.kernels(op).recurrent) if query and not ideal else query
    abi = resolver.resolve_abi(
        logical_op=abi_node, hw=hw, cann_abi_snapshot=snap, stack_policy=loc_pol,
        quant_binding=q_bind, requested_layout=layout, abi_query=_t.slot_opt(ev_q), feature_plan=feat,
    )
    if auto_pin and query is not None:
        impl = query.abi_id if query.abi_id == "_C_ascend.npu_hc_post" else abi.implementation_id
        abi = replace(abi, binding_origin="auto_default", implementation_id=impl)
    return replace(abi, abi_verification_basis="range_inferred_shipping") if ev_q is not query else abi


_HCCL_MODES: Final[tuple[_b.HcclOpExpansionMode, ...]] = ("AIV", "AI_CPU", "CCU_SCHED")


def finalize_op_abi(
    op: Node, abi: _t.AbiCap, query: AbiQueryKey | None, vec_d: _sem.VectorSemantics | None,
    c_grp: _t.CommSlot, hw: _t.HwEnv, prepared: _v.RankInputs, ins: _t.Values, in_p: _t.Ports,
    sh: _t.Shape, *, sp_pre: bool, ideal: bool,
) -> tuple[Node, _t.AbiCap, _t.CommSlot, _t.Values, _t.Ports, str]:
    low, nat_v = op.execution.lowering, unslot(op.execution.lowering.native_implementation)
    if not ideal and vec_d is not None and vec_d.situ.present and nat_v is not None:
        impl_id = GROUPED_SITU_IMPLEMENTATION if abi.aclnn_symbol == _t.GROUPED_SITU_MX else abi.implementation_id
        abi = replace(abi, device_kernel_expansion=nat_v.native_kinds, implementation_id=impl_id)
    if (
        low.native_kinds and _t.slot_text(low.aclnn_symbol) == abi.aclnn_symbol
        and abi.device_kernel_expansion == (abi.aclnn_symbol,) and abi.aclnn_symbol in {cann_symbols.Sigmoid, cann_symbols.Mul}
    ):
        abi = replace(abi, device_kernel_expansion=tuple(k.value for k in low.native_kinds))
    extra = (
        _gr.bound_operand("axis", "int64", (1,)) if op.semantic_kind == "embedding" and abi.device_kernel_expansion == ("GatherV2",)
        else _gr.bound_operand("fill_value", node_dtype(op), ())
        if op.execution.pointwise.vocab_mask.value_or(False) and abi.device_kernel_expansion == ("MaskedFill",) else None
    )
    if extra is not None:
        ins = (*ins, extra)
        in_p = (*in_p, *_v.tensor_ports((extra,), inputs=True))
    abs_c = (*(prepared.absorbed_conversions.get(op.op_id) or ()), *(prepared.affine.absorbed.get(op.op_id) or ()))
    _gr.validate_affine_contraction_logical(op, abi, abs_c, ins)
    if sp_pre and abi.implementation_id != PCP_SPARSE_PREFILL:
        abi = replace(abi, implementation_id=PCP_SPARSE_PREFILL)
    if c_grp.present:
        exp_r = _t.collective(op).hccl_expansion_mode.text_or("")
        exp = "AI_CPU" if exp_r == "AICPU" else exp_r
        hm = (
            Slot.of(operator_choice(exp, _HCCL_MODES)) if exp in _HCCL_MODES
            else (Slot.of(hw.runtime_env.value.hccl_op_expansion_mode) if hw.runtime_env.present else abi.hccl_expansion_mode)
        )
        abi = replace(abi, hccl_expansion_mode=hm)
        c_grp = Slot.of(replace(c_grp.value, comm_quant_mode=abi.comm_quant_mode.value if abi.comm_quant_mode.present else "default"))
    rot_c = "fp32"
    if abi.implementation_id == _rot.ROTARY_MUL_ABI and query is not None and (cf := next((p for p in query.operands if p.role == "r1"), None)) is not None:
        rot_c = cf.dtype
        if len(sh) == 1 and len(query.operands[0].shape) == RANK_2 and not op.execution.attention.prefill_rotary_shape.present:
            q0 = query.operands[0].shape
            op = replace(op, execution=replace(op.execution, attention=replace(op.execution.attention, prefill_rotary_shape=Slot.of((q0[0], 1, q0[1])))))
    return op, abi, c_grp, ins, in_p, rot_c


def bind_floating_mla_transpose_bmm(
    replica: int, nodes: tuple[Node, ...], hw: _t.HwEnv,
    witnesses: dict[tuple[int, str], _pp.FloatingTransposePrecision] | None = None
) -> tuple[Node, ...]:
    """Bind floating operands for MLA transpose BMM callers purely on LogicalOpNode."""
    by_id, bypassed, rebound = {n.op_id: n for n in nodes}, set[str](), False
    for node in nodes:
        matrix, q = matrix_execution(node), node.quant
        if _t.native_view_kind(node) != "transpose_batchmatmul" or not q.precision_abi_signature.present:
            continue
        in_dt, w_dt = q.input_format.text_or(""), q.weight_format.text_or("")
        out_dt, method = q.output_format.text_or(node_dtype(node)), q.linear_method.text_or("")
        fl_abs = (
            hw.soc_arch == "A5" and _t.slot_text(node.execution.lowering.linear_role) in _ABSORPTION_ROLES
            and in_dt == w_dt and (in_dt == "int8" or (in_dt == "fp8_e4m3" and method != "mx_fp8"))
        )
        fl_out = _b.domain_id_text(matrix.quant_category) == _GROUPED_OUT_CAT and (
            method == "w4a16"
            or (hw.soc_arch in {"A3", "A5"} and in_dt == "int8" and w_dt in {"int8", "int4"})
            or (hw.soc_arch == "A5" and in_dt == w_dt == "fp8_e4m3" and method != "mx_fp8")
        )
        if not (fl_abs or fl_out):
            continue
        data_deps, conv = node.data_deps, ""
        if data_deps and (
            _t.slot_text(node.ports.activation_producer) == "explicit_quantization"
            or ((prod_n := by_id.get(data_deps[0])) is not None and prod_n.semantic_kind == "quantize")
        ):
            conv, *other = data_deps
            data_deps = (*by_id[conv].data_deps, *other)
            bypassed.add(conv)
        rebound, dst_code = True, _t.dt_code(out_dt)
        if witnesses is not None:
            witnesses[replica, node.op_id] = _pp.FloatingTransposePrecision(
                _sc.PrecisionTransition(_t.dt_code(in_dt), dst_code), _sc.PrecisionTransition(_t.dt_code(w_dt), dst_code), conv,
            )
        m, n, k = _t.typed_matrix_mnk(node, node.semantic_kind)
        gw = next((v for v in node.ports.native_tensor_views if v.port.value == "weight"), None)
        grps = max(1, node.execution.lowering.matrix_groups.value_or(gw.shape.value[0] if gw and gw.shape.present else 1))
        w_b = ceil(grps * n * k * dtype_bytes(out_dt)) if m else 0
        q_spec = QuantSpec(name=out_dt, weight_format=out_dt, activation_format=out_dt, native_format=out_dt)
        p_abi = precision_abi_for_gemm(
            q_spec, _b.domain_id_text(matrix.quant_category),
            activation_dtype=out_dt, output_dtype=out_dt, compute_dtype=out_dt, prequant_dtype=out_dt,
        )
        nf = Slot.of(op_enums.parse_numeric_format(out_dt))
        dense_q = _oc.OpQuantContract(
            linear_method=Slot.of(p_abi.linear_method), precision_abi_signature=Slot.of(p_abi.abi_signature),
            weight_format=nf, weight_dtype=Slot.of(dst_code), activation_format=Slot.of(dst_code),
            input_format=nf, output_format=nf, compute_format=nf, compute_format_origin=Slot.of("catalog_default"),
            packed_weight_bytes=Slot.of(w_b), weight_payload_bytes=Slot.of(float(w_b)),
            accum_dtype=Slot.of(_b.DTypeCode.FP32), weight_layout=Slot.of("ND"), activation_quant_mode=Slot.of("none"),
        )
        low = node.execution.lowering
        if low.resource_work.present:
            flops = float(_t.FLOPS_PER_MAC * m * n * k)
            low = replace(low, resource_work=Slot.of(replace(
                low.resource_work.value, aic_flops=((_t.parse_compute_precision(dst_code.value), flops),), aiv_ops=0.0,
            )))
        outs = (
            (_lg.TensorSpec(node.logical_outputs[0].name, sh := node.logical_outputs[0].shape, dst_code,
                            ceil(prod(sh) * dtype_bytes(dst_code))), *node.logical_outputs[1:])
            if node.logical_outputs else ()
        )
        by_id[node.op_id] = replace(
            node, data_deps=data_deps, logical_outputs=outs, quant=dense_q,
            logical_attrs=replace(node.logical_attrs, view=EMPTY_SLOT),
            ports=replace(node.ports, activation_producer=EMPTY_SLOT),
            execution=replace(node.execution, lowering=low, matrix=Slot.of(replace(
                matrix, mx_quant=EMPTY_SLOT, matrix_output_contract=EMPTY_SLOT,
                activation_scale_pack=EMPTY_SLOT, weight_scale_pack=EMPTY_SLOT,
            ))),
        )
    if not rebound:
        return nodes
    consumed = {d for n in by_id.values() for d in node_deps(n)}
    return tuple(n for n in by_id.values() if n.op_id not in bypassed or n.op_id in consumed)


def _remap_control_aliases(
    nodes: tuple[Node, ...], removed: set[str], replacements: dict[str, Node], aliases: dict[str, str]
) -> tuple[Node, ...]:
    out: list[Node] = []
    for node in nodes:
        if node.op_id in removed:
            continue
        cur = lookup_or(replacements, node.op_id, node)
        if aliases:
            if any(d in aliases for d in cur.data_deps):
                cur = replace(cur, data_deps=_t.dedupe_str(t for d in cur.data_deps if (t := lookup_or(aliases, d, d)) != cur.op_id))
            if any(d in aliases for d in cur.control_deps):
                cur = replace(cur, control_deps=_t.dedupe_str(t for d in cur.control_deps if (t := lookup_or(aliases, d, d)) != cur.op_id))
            if cur.ports.control_edges.present and any(e.predecessor.value in aliases for e in cur.ports.control_edges.value):
                remapped = tuple(
                    ne for e in cur.ports.control_edges.value
                    if (ne := (replace(e, predecessor=_cs.NodeId(aliases[e.predecessor.value]), rewritten_from=Slot.of(e.predecessor))
                               if e.predecessor.value in aliases else e)).predecessor.value != cur.op_id
                )
                cur = replace(cur, ports=replace(cur.ports, control_edges=_t.slot_if(bool(remapped), remapped)))
        out.append(cur)
    return tuple(out)


def bind_grouped_swiglu(
    nodes: tuple[Node, ...], hw: _t.HwEnv, snap: _t.AbiSnap, graph: _t.Graph, symbols: frozenset[str]
) -> tuple[Node, ...]:
    """Contract closed grouped gate-up/activation/quantize chains with verified shipping ABI."""
    reg = _ar.resolve_abi_registry()
    entries_by_sym = {s: frozenset(r.entry_id for r in snap.entries if r.symbol_or_kernel == s) for s in symbols}
    by_id, consumers = consumer_index_logical(nodes)
    ctrl_sources = {d for n in nodes for d in _control_predecessors(n)}
    removed, ctrl_aliases, replacements = set[str](), dict[str, str](), dict[str, Node]()
    for gate in nodes:
        g_users = lookup_or(consumers, gate.op_id, ())
        rows, cols, k_dim = _t.typed_matrix_mnk(gate, gate.semantic_kind)
        if (
            gate.semantic_kind != "grouped_gemm" or gate.execution.moe.expert_slot_weight_kind != Slot.of("gate_up")
            or not gate.quant.precision_abi_signature.present or not (rows and cols and k_dim) or len(g_users) != 1
        ):
            continue
        _, act = g_users[0]
        act_users = [it for it in lookup_or(consumers, act.op_id, ()) if act.op_id in it[1].data_deps and act.op_id not in _control_predecessors(it[1])]
        scalar, in_abi = unslot(act.semantics), _t.abi_dtype(gate.quant.input_format.text_or(node_dtype(gate)))
        clipped = (
            isinstance(scalar, _sem.NormPointwiseSemantics)
            and ((hw.soc_arch == "A5" and in_abi == "fp8_e4m3fn") or (hw.soc_arch == "A3" and in_abi == "int8"))
            and scalar.activation.kind == "clipped_swiglu" and scalar.activation.alpha == 1.0 and scalar.activation.beta == 0.0
        )
        is_clipped = (
            (isinstance(scalar, _sem.NormPointwiseSemantics) and scalar.activation.kind == "clipped_swiglu")
            or act.execution.pointwise.activation.text_or("") in _CLIPPED_ACTS
        )
        if ((act.semantic_kind == "swiglu" and not is_clipped) or clipped) and len(act_users) == 1:
            _, tail = act_users[0]
            members: tuple[Node, ...] = (gate, act, tail)
        elif _t.is_swiglu_quantize(act):
            tail, members = act, (gate, act)
        else:
            continue
        in_grp = all(
            any(g.role.text_or("") == "grouped_gate_up_activation_quant" for g in m.execution.lowering.structure_subgraph_memberships)
            for m in members[:-1]
        )
        if (
            tail.semantic_kind != "quantize" or not in_grp
            or any(node_deps(r) != (lf.op_id,) for lf, r in zip(members[:-1], members[1:], strict=True))
            or any(_member_blocked(m, gate) for m in members[:-1])
            or tail.source_boundary or _t.node_link_bytes(tail) or not _same_schedule_domain(tail, gate)
        ):
            continue
        outputs = _v.produced_values_for(tail, by_id)
        if len(outputs) != RANK_2 or cols % RANK_2 or outputs[0]["logical_shape"] != [rows, cols // RANK_2] or outputs[1]["output"] not in _t.SCALE_OUTPUTS:
            continue
        fused = grouped_swiglu_candidate_logical(
            gate, tail, members, outputs, matrix_execution(gate),
            matrix_spec(gate, node_dtype(gate), EMPTY_SLOT, gate.semantic_kind).mx_quant.value_or(_ls.MxQuantEpilogueParams()),
            _t.scale_kind(outputs[0]["dtype"], "", Slot.of(outputs[1])), clipped_activation=act.semantics if clipped else EMPTY_SLOT,
        )
        wsf = unslot(gate.quant.weight_storage_format)
        if fused.quant.linear_method == Slot.of("mx_fp8") and wsf is not None and wsf.format_id == "fp8_block1x32_fp8_e8m0":
            fused = replace(fused, ports=replace(fused.ports, layout_b=Slot.of("NZ")), quant=replace(fused.quant, weight_layout=Slot.of("FRACTAL_NZ")))
        elif (
            fused.quant.linear_method == Slot.of("w8a8") and wsf is not None and wsf.format_id == "int8_per_channel"
            and wsf.scale_dtype == _b.DTypeCode.FP32 and fused.quant.matrix_epilogue.present and (wsb := fused.quant.weight_scale_bytes.value_or(0.0))
        ):
            sb, cb = int(dtype_bytes("fp32")), fused.quant.matrix_epilogue.value.column_scale_bytes
            delta, packed = cb * (sb / wsb - 1), fused.quant.packed_weight_bytes
            fused = replace(fused, ports=replace(fused.ports, layout_b=Slot.of("NZ")), quant=replace(
                fused.quant, weight_layout=Slot.of("FRACTAL_NZ"), weight_scale_format=Slot.of(_b.DTypeCode.FP32),
                weight_scale_bytes=Slot.of(float(sb)),
                matrix_epilogue=Slot.of(replace(fused.quant.matrix_epilogue.value, column_scale_bytes=cb + delta)),
                packed_weight_bytes=Slot.of(ceil(packed.value + delta)) if packed.present else packed,
            ))
        fused = replace(fused, logical_attrs=_sm.logical_attributes(fused, graph.checkpoint_quant.cache_state_abi))
        data, _ = _v.ordered_edges(fused, by_id)
        vals = {d: _v.produced_values_for(by_id[d], by_id) for d in data if d in by_id}
        ins: _t.Values = tuple({**v, "layout_name": "FRACTAL_NZ"} if v["role"] == "weight" else v for v in _v.resolve_inputs(fused, data, vals, by_id))
        query = _aq.build_abi_query(
            fused, hw, snap, graph, EMPTY_SLOT,
            tuple(_v.abi_ports(ins, tuple(_v.tensor_ports(ins, inputs=True)), matrix_inputs=True)),
            tuple(_v.abi_ports(outputs, tuple(_v.tensor_ports(outputs)))), by_id,
        )
        g_abi = _ar.grouped_swiglu_abi(hw.soc_arch, weight_dtype=_t.abi_dtype(gate.quant.weight_format.text_or(node_dtype(gate))))
        g_entries = entries_by_sym.get(g_abi.symbol) if g_abi is not None else None
        if not query.present or not g_entries:
            continue
        verdict = reg.verify(query.value, entry_ids=g_entries)
        if verdict.status == "admitted_shipping" and verdict.matched_entry_id in g_entries:
            replacements[tail.op_id] = fused
            for m in members[:-1]:
                removed.add(m.op_id)
                if m.op_id in ctrl_sources:
                    ctrl_aliases[m.op_id] = tail.op_id
    return _remap_control_aliases(nodes, removed, replacements, ctrl_aliases) if removed else nodes


def _bind_situ_tensor_capacity(node: Node, inputs: _t.Shape, outputs: _t.Shape) -> Node:
    matrix = replace(
        matrix_execution(node), matrix_capacity_rows=Slot.of(outputs[0]),
        matrix_input_capacity_shape=Slot.of(inputs), matrix_output_capacity_shape=Slot.of(outputs),
    )
    geos = tuple(
        replace(p, layout=Slot.of(_od.TensorLayoutDeclaration(shape=p.shape, storage_shape=Slot.of((outputs[0], *p.shape.value[1:])), format="ND")))
        for p in node.ports.tensor_outputs
    )
    return replace(node, ports=replace(node.ports, tensor_outputs=geos), execution=replace(node.execution, matrix=Slot.of(matrix)))


def bind_situ_mx(nodes: tuple[Node, ...], snap: _t.AbiSnap, model: ModelSpec) -> tuple[Node, ...]:
    """Contract admitted A5 SiTU callers and their E8M0 quantizers purely on LogicalOpNode."""
    by_id, consumers = consumer_index_logical(nodes)
    ctrl_sources = {d for n in nodes for d in _control_predecessors(n)}
    removed, replacements = set[str](), dict[str, Node]()
    for act in nodes:
        users, alg, shape, act_deps = consumers.get(act.op_id), unslot(act.semantics), _t.node_shape(act), node_deps(act)
        if (
            act.semantic_kind != "situ" or len(act_deps) != 1 or not users or len(users) != 1
            or not isinstance(alg, _sem.VectorSemantics) or not alg.situ.present or node_dtype(act) != "bf16" or len(shape) != RANK_2
        ):
            continue
        situ, (_, tail), gate = alg.situ.value, users[0], by_id.get(act_deps[0])
        if tail.semantic_kind != "quantize" or node_deps(tail) != (act.op_id,) or gate is None:
            continue
        outputs, (rows, width) = _v.produced_values_for(tail, by_id), shape
        ports = tuple(_v.tensor_ports(outputs))
        if (
            len(ports) != RANK_2 or ports[0].dtype not in {"fp8_e4m3", "fp8_e5m2"} or ports[1].dtype != "fp8_e8m0"
            or ports[0].logical_shape != (rows, width) or width % (RANK_2 * MX32_SCALE_GROUP)
            or ports[1].logical_shape != (rows, width // (RANK_2 * MX32_SCALE_GROUP), RANK_2)
        ):
            continue
        grouped, matrix, m_spec = False, matrix_execution(gate), None
        if (
            gate.semantic_kind == "grouped_gemm" and gate.quant.precision_abi_signature.present
            and len(consumers[gate.op_id]) == 1 and situ.linear_beta.value_or(0.0) > 0
        ):
            m_spec = matrix_spec(gate, node_dtype(gate), EMPTY_SLOT, gate.semantic_kind)
            grouped = (
                m_spec.grouped.present and m_spec.grouped.value.group_list_type != "key_value"
                and _t.abi_dtype(m_spec.dtype_a) == "fp8_e4m3fn" and _t.abi_dtype(m_spec.dtype_b) == "fp4_e2m1"
                and m_spec.n == RANK_2 * width and m_spec.mx_quant.present
                and m_spec.mx_quant.value.weight_scale_group_size == MX32_SCALE_GROUP and _t.GROUPED_SITU_MX in snap.available_symbols
            )
        members: tuple[Node, ...] = (gate, act, tail) if grouped else (act, tail)
        if any(m.op_id in ctrl_sources or _member_blocked(m, tail) for m in members[:-1]):
            continue
        symbol, device = (_t.GROUPED_SITU_MX, "GroupedMatmulSituQuant") if grouped else (_t.SITU_MX, "SituMxQuant")
        if symbol not in snap.available_symbols:
            continue
        p_sh = (rows, RANK_2 * width)
        p_b = prod(p_sh) * RANK_2
        packed = _ll.TensorPortContract("packed", "ND", _b.DTypeCode.BF16, p_sh, p_sh, p_b, p_b, onchip_ub_resident=grouped)
        vec = situ_vector_semantics(packed, ports[0], situ, scales=Slot.of(ports[1]), group_size=MX32_SCALE_GROUP)
        if grouped and m_spec is not None:
            fused = grouped_swiglu_candidate_logical(
                gate, tail, members, outputs, matrix, m_spec.mx_quant.value, "e8m0_block1x32", clipped_activation=Slot.of(vec),
            )
            f_mat = matrix_execution(fused)
            fused = replace(
                fused, ports=replace(fused.ports, layout_b=Slot.of("NZ")), quant=replace(fused.quant, weight_layout=Slot.of("FRACTAL_NZ")),
                execution=replace(fused.execution, matrix=Slot.of(replace(
                    f_mat, mx_quant=Slot.of(replace(
                        f_mat.mx_quant.value, epilogue_activation="situ",
                        act_mx_scaled=True, weight_mx_scaled=True, act_mx_padded=True, weight_mx_padded=True,
                    )),
                ))),
            )
            t_users = consumers.get(tail.op_id)
            if t_users and len(t_users) == 1:
                _, down = t_users[0]
                alloc = down.execution.moe.assignment_ledger
                if (
                    down.semantic_kind == "grouped_gemm" and node_deps(down) == (tail.op_id,)
                    and alloc.present and alloc.value.allocated_global_tokens.present and 0 <= down.layer_idx < len(model.layer_plans)
                ):
                    cap = alloc.value.allocated_global_tokens.value * model.layer_plans[down.layer_idx].top_k
                    if cap > rows:
                        fused = _bind_situ_tensor_capacity(fused, (cap, m_spec.k), (cap, width))
                        d_m, d_n, d_k = _t.typed_matrix_mnk(down, down.semantic_kind)
                        d_dt = down.quant.output_format.text_or(node_dtype(down))
                        out_g = _od.TensorGeometry(down.ports.primary_output.value_or(_cs.PortName("output")), Slot.of(_b.DTypeCode(d_dt)), Slot.of((d_m, d_n)))
                        d_upd = replace(down, ports=replace(down.ports, tensor_outputs=(out_g,)))
                        replacements[down.op_id] = _bind_situ_tensor_capacity(d_upd, (cap, d_k), (cap, d_n))
        else:
            fused = replace(
                tail, data_deps=act.data_deps, control_deps=act.control_deps, semantics=Slot.of(vec),
                execution=fold_fusion_execution_logical(tail, members, implementation=device),
            )
        replacements[tail.op_id] = replace(fused, execution=replace(fused.execution, lowering=replace(
            fused.execution.lowering, native_kind=Slot.of(_dom.SymbolName(device)),
            native_implementation=Slot.of(_od.NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(device,))),
        )))
        removed.update(m.op_id for m in members[:-1])
    if not removed:
        return nodes
    bound = {**by_id, **replacements}
    return tuple(bound[n.op_id] for n in nodes if n.op_id not in removed)


def _attn_res_vector(node: Node, geo: _ls.AttnResParams, ins: Ports, outs: Ports, eps: float) -> _sem.VectorSemantics:
    dims = outs[0].logical_shape if outs and len(outs[0].logical_shape) >= RANK_2 else (_t.typed_output_port_shape(node) or _t.node_shape(node))
    rows, w = dims[0], dims[1]
    row, fp32, dt, vt, vc = (rows, w), _b.DTypeCode.FP32, _sm.semantic_dtype(node_dtype(node)), _sem.VectorTermBinding, _ls.vector_cast
    rs, src = Slot.of(_sm.reduction_spec()), {p.port_name: p for p in ins}
    for opnd in node.ports.tensor_inputs:
        nm = opnd.port.value
        if nm not in src and opnd.shape.present and opnd.dtype.present:
            sh, sz = opnd.shape.value, ceil(prod(opnd.shape.value) * dtype_bytes(opnd.dtype.value))
            src[nm] = _ll.TensorPortContract(
                nm, "ND", opnd.dtype.value, sh, sh, sz, sz,
                producer_op_id=_t.slot_text(opnd.producer), producer_port_name=_t.slot_text(opnd.producer_port, "output"),
            )
    pfx, terms = "prefix_sum", list[_sem.VectorTermBinding]()
    if geo.fuse_add:
        terms.extend((
            vc("prefix32", pfx, row, dt, fp32), vc("addend32", "addend", row, dt, fp32),
            vt("updated_prefix", "binary", "add", ("prefix32", "addend32"), row, fp32),
            vc("raw_prefix", "updated_prefix", row, fp32, dt),
        ))
        pfx = "raw_prefix"
    res = pfx
    if geo.valid_history:
        bk, hist, sc = (rows, geo.valid_history, w), (rows, geo.valid_history + 1, w), (rows, geo.valid_history + 1)
        used = ceil(prod(bk) * dtype_bytes(dt))
        src["block_residual"] = replace(src["block_residual"], logical_shape=bk, physical_shape=bk, payload_bytes=used, physical_bytes=used)
        mix_rs = Slot.of(replace(_sm.reduction_spec(), axes=(-RANK_2,)))
        ar_terms: tuple[tuple[str, _ArKind, _ArOp, tuple[str, ...], _t.Shape, Slot[_sem.ReductionTreeSpec]], ...] = (
            ("project", "binary", "mul", ("score_norm", "proj_weight32"), hist, EMPTY_SLOT),
            ("scores", "reduce", "sum", ("project",), hist, rs), ("max_score", "reduce", "max", ("scores",), sc, rs),
            ("shift", "binary", "sub", ("scores", "max_score"), sc, EMPTY_SLOT),
            ("exp_scores", "unary", "exp", ("shift",), sc, EMPTY_SLOT), ("sum_scores", "reduce", "sum", ("exp_scores",), sc, rs),
            ("weights", "binary", "div", ("exp_scores", "sum_scores"), sc, EMPTY_SLOT),
            ("weighted", "binary", "mul", ("history32", "weights"), hist, EMPTY_SLOT),
            ("mixed", "reduce", "sum", ("weighted",), hist, mix_rs),
        )
        casts = (("history32", "history", hist), ("norm_weight32", "norm_weight", (w,)), ("proj_weight32", "proj_weight", (1, w)))
        terms.extend((
            vt("history", "indexed_move", "scatter", ("block_residual", pfx), hist, dt),
            *(vc(d, s, sh_t, dt, fp32) for d, s, sh_t in casts),
            *rms_terms("score_norm", "history32", "norm_weight32", hist, eps),
            *(vt(d, k, op, args, sh_t, fp32, reduction=r_s) for d, k, op, args, sh_t, r_s in ar_terms),
            vc("mixed_narrow", "mixed", row, fp32, dt),
        ))
        res = "mixed_narrow"
    hid = res
    if geo.output_norm:
        terms.extend((
            vc("norm_x", res, row, dt, fp32), vc("output_gamma", "output_norm_weight", (w,), dt, fp32),
            *rms_terms("output_norm", "norm_x", "output_gamma", row, eps), vc("hidden", "output_norm", row, fp32, dt),
        ))
        hid = "hidden"
    srcs = {opnd for t in terms for opnd in t.operands if isinstance(opnd, str)} | {"prefix_sum"}
    results = {"hidden_states": pfx if not geo.output_norm and res == pfx else hid, "materialized": res, "block_residual": pfx}
    if geo.fuse_add:
        results["prefix_out"] = pfx
    upds = {it.port.value: it for it in node.ports.tensor_outputs}
    out_p = tuple(
        (_cs.PortName(results[p.port_name]), p) for p in outs
        if p.port_name in results and not (p.port_name in upds and upds[p.port_name].producer_port.present)
    )
    return _sem.VectorSemantics(tuple((_cs.PortName(n), p) for n, p in src.items() if n in srcs), tuple(terms), out_p, independent_rows=rows)


def _pad_v3_vector(node: Node, ins: Ports, out: _ll.TensorPortContract, opnds: tuple[str, ...], dt: _b.DTypeCode) -> _t.VecSlot:
    src = node.ports.input_shape.value_or(_t.typed_input_port_shape(node) or ins[0].logical_shape)
    tl = unslot(node.ports.target_layout)
    dest = tl.storage_shape.value_or(out.physical_shape) if tl else out.physical_shape
    extra = prod(dest) - prod(src)
    if extra < 0 or any(lo > hi for lo, hi in zip(src, dest, strict=True)):
        raise ModelingError(f"vector_pad_source_outside_output:{node.op_id}")
    out = replace(out, physical_shape=dest, physical_bytes=ceil(prod(dest) * dtype_bytes(dt)))
    sz, bits = ceil(prod(src) * dtype_bytes(dt)), round(_t.BITS_PER_BYTE * dtype_bytes(dt))
    ref = replace(ins[0], logical_shape=src, payload_bytes=sz, physical_bytes=sz)
    place = Slot.of(_b.BitAffineIndexMap(src, 0, _b.BitAffineIndexMap.dense_strides(dest, bits), bits)) if 0 not in src else EMPTY_SLOT
    terms = (
        _sem.VectorTermBinding("padding", "fill", "constant", (0,), (extra,), dt),
        _sem.VectorTermBinding("result", "indexed_move", "pad", (opnds[0], "padding"), src, dt, result_shape=Slot.of(dest), destination_index=place),
    )
    return Slot.of(_sem.VectorSemantics(((_cs.PortName(opnds[0]), ref),), terms, ((_cs.PortName("result"), out),)))


def _wrap_vec(r: tuple[tuple[str, _ll.TensorPortContract], ...], ts: tuple[_sem.VectorTermBinding, ...], out: _ll.TensorPortContract) -> _t.VecSlot:
    return Slot.of(_sem.VectorSemantics(tuple((_cs.PortName(n), p) for n, p in r), ts, ((_cs.PortName("result"), out),)))


def _device_vector_binding(
    dev: str, node: Node, ins: Ports, out: _ll.TensorPortContract, values: _t.Values,
    refs: tuple[tuple[str, _ll.TensorPortContract], ...], opnds: tuple[str, ...], sh: _t.Shape, dt: _b.DTypeCode
) -> _t.VecSlot:
    vt, b_dt = _sem.VectorTermBinding, _b.DTypeCode.BOOL
    match dev:
        case "PadV3" if len(refs) == 1 and len(ins[0].logical_shape) == len(sh):
            return _pad_v3_vector(node, ins, out, opnds, dt)
        case ("Cast" | "CastV2") if len(refs) == 1:
            arith = node.quant.input_dtype.value_or(_sm.semantic_dtype(node.quant.input_format.text_or(node_dtype(node))))
            return _wrap_vec(refs, (_ls.vector_cast("result", opnds[0], sh, _sm.semantic_dtype(ins[0].dtype), dt, arithmetic_dtype=Slot.of(arith)),), out)
        case d if d in _FILL_DEVS:
            gl = unslot(matrix_execution(node).group_list_values)
            return _wrap_vec((), (vt("result", "fill", "constant", (gl[0] if gl else 0,), sh, dt),), out)
        case "BroadcastTo" if len(refs) == 1:
            if not values[0]["materialized"]:
                return Slot.of(_sem.VectorSemantics((), (), ()))
            return _wrap_vec(refs, (vt("result", "broadcast", "expand", opnds, sh, dt),), out)
        case ("MaskedFill" | "InplaceMaskedFillScalar") if len(refs) in {RANK_2, _MASKED_FILL_MAX_OPERANDS} and sum(p.dtype == "bool" for _, p in refs) == 1:
            kept = tuple((n, p) for n, p in refs if p.port_name != "fill_value")
            mask, pl = next(n for n, p in kept if p.dtype == "bool"), next(n for n, p in kept if p.dtype != "bool")
            ts = (vt("predicate", "broadcast", "expand", (mask,), sh, b_dt), vt("result", "select", "where", ("predicate", 0, pl), sh, dt))
            return _wrap_vec(kept, ts, out)
        case "LogicalNot" if len(refs) == 1:
            return _wrap_vec(refs, (vt("result", "unary", "not", opnds, sh, b_dt),), out)
        case "LogicalAnd" if len(refs) == RANK_2:
            return _wrap_vec(refs, (vt("result", "binary", "and", opnds, sh, b_dt),), out)
        case d if (
            d in _COPY_DEVS and len(refs) == 1 and ins[0].logical_shape == sh and ins[0].dtype == out.dtype
            and node.semantic_kind in _t.PURE_COPY_FAMILIES and _t.native_kind(node) != _t.QSA_MASK_COPY_NATIVE_KIND
        ):
            return _wrap_vec(refs, (vt("result", "indexed_move", "copy", opnds, sh, dt),), out)
    return EMPTY_SLOT


def bound_vector(node: Node, abi: _t.AbiCap, ins: Ports, outs: Ports, values: _t.Values, eps: float) -> _t.VecSlot:
    decl = unslot(node.semantics)
    if isinstance(decl, _sem.VectorSemantics):
        if abi.abi_id == "GroupedMatmulSituQuant":
            return Slot.of(decl)
        n_in, n_out = {p.port_name: p for p in ins}, {p.port_name: p for _, p in decl.outputs} | {p.port_name: p for p in outs}
        same_n = len(ins) == len(decl.inputs)
        return Slot.of(replace(
            decl,
            inputs=tuple((n, lookup_or(n_in, p.port_name, ins[i] if same_n else p)) for i, (n, p) in enumerate(decl.inputs)),
            outputs=tuple((n, n_out[p.port_name]) for n, p in decl.outputs),
        ))
    sym = abi.aclnn_symbol.removeprefix(cann_symbols.CANN_ENTRY_PREFIX)
    if (
        ("AttnResFwd" in abi.device_kernel_expansion or abi.aclnn_symbol == "_C_ascend.attn_res_fwd")
        and (hc := unslot(_t.kernels(node).hyper_connection)) is not None and hc.attn_res.present
    ):
        return Slot.of(_attn_res_vector(node, hc.attn_res.value, ins, outs, eps))
    if len(outs) != 1:
        return EMPTY_SLOT
    raw_dev = "PadV3" if "PadV3" in abi.device_kernel_expansion else (abi.device_kernel_expansion[-1] if abi.device_kernel_expansion else sym)
    out, = outs
    refs = tuple((f"input_{i}", p) for i, p in enumerate(ins))
    return _device_vector_binding(
        raw_dev.removeprefix(cann_symbols.CANN_ENTRY_PREFIX), node, ins, out, values,
        refs, tuple(n for n, _ in refs), out.logical_shape, _sm.semantic_dtype(out.dtype),
    )


def affine_vector_semantics(transfer: _af.AffineTransfer, ins: Ports, outs: Ports) -> _sem.VectorSemantics:
    src, dst = transfer.source, transfer.destination
    s_dt, o_dt = _sm.semantic_dtype(src.dtype), _sm.semantic_dtype(dst.dtype)
    term = (
        _ls.vector_cast("result", "src", dst.shape, s_dt, o_dt) if transfer.kind == "Cast"
        else _sem.VectorTermBinding("result", "indexed_move", "copy", ("src",), src.shape, s_dt, result_dtype=Slot.of(o_dt), result_shape=Slot.of(dst.shape))
    )
    term = replace(
        term,
        source_index=Slot.of(_b.BitAffineIndexMap(src.shape, src.offset_bits, src.strides_bits, src.elem_bits)) if 0 not in src.shape else EMPTY_SLOT,
        destination_index=Slot.of(_b.BitAffineIndexMap(dst.shape, dst.offset_bits, dst.strides_bits, dst.elem_bits)) if 0 not in dst.shape else EMPTY_SLOT,
    )
    return _sem.VectorSemantics(((_cs.PortName("src"), ins[0]),), (term,), ((_cs.PortName("result"), outs[0]),))
