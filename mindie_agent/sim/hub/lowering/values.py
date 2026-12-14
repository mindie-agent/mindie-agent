# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA edge ordering, value production, input resolution, stream overlap, and affine legalization.

[Role] Resolve per-rank SSA edges, produced values, consumer inputs, layouts, ABI ports, comm groups, and affine glue.
[Invariants] Pure LogicalOpNode SSA IR with zero sibling private imports and zero lambdas.
[Timeouts & Locks] Synchronous in-memory graph passes with no I/O or locks.
[Side-Effect Policy] Constructs immutable IR value, port, stream, and alias witness records.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.checkpoint_reader import bits_per_elem
from mindie_agent.sim.hub import graph_rewrite as _gr
from mindie_agent.sim.ir import affine_legalize as _af
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_contracts as _oc
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir import subgraph_conservation as _sc
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values import typed as _tv
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

from . import types as _t
from .types import RANK_2, Edges, Node, Shape, Values, abi_dtype, lookup_or, slot_text, unslot

_CONTROL_FAMS = frozenset({"event", "barrier"})
AFFINE_VIEW_FAMILIES: Final[frozenset[str]] = frozenset({"slice_view", "tensor_view"})
_AFFINE_COPY_REASONS = frozenset({"layout_conversion", "token_slice", "split_qkv_native_output"})
_SHARED_STREAMS = frozenset({"shared_expert", "compute_shared_expert", "aux", "shared_stream"})
_KDA_BFG_REASONS = frozenset({
    "packed_BFG_beta_Cast.AutoContiguous", "packed_BFG_beta_float", "packed_BFG_raw_gate_contiguous",
})
_SPARSE_REMAP_KERNEL = "_remap_sort"
_QUANT_DTYPES = frozenset({"int8", "int4", "fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
_STREAM_DOM_BY_AXIS: Final[Mapping[str, _ll.StreamDomain]] = MappingProxyType({
    "ep": "comm_hccl_ep_mc2", "pcp": "comm_hccl_cp_ring", "dcp": "comm_hccl_dcp",
    "pp": "comm_hccl_pp", "ulysses": "comm_hccl_ulysses",
})
_ABI_LAY_REMAP = MappingProxyType({"NZ": "FRACTAL_NZ", "PA_BSND": "PA_BBND"})


def _tval(
    producer: str, dtype: str, shape: Sequence[int], output: str | int, source: str, *,
    role: str = "input", materialized: bool = True, layout: TensorLayout | None = None, layout_kind: str = "strided",
) -> _tv.LoweringValue:
    return _tv.typed_value(
        producer=producer, dtype=dtype, shape=shape, output=output, role=role,
        source=source, materialized=materialized, layout=layout, layout_kind=layout_kind,
    )


def _explicit_producers(node: Node) -> set[str]:
    return {e.producer.value for e in node.ports.input_bindings.value_or(())}


def _with_input_ports(node: Node, extra: Sequence[tuple[str, str]]) -> Node:
    if not extra:
        return node
    bnds = list(node.ports.input_bindings.value_or(()))
    for pid, pname in extra:
        if (rec := _oc.PortBindingRecord(_cs.NodeId(pid), _cs.PortName(pname))) not in bnds:
            bnds.append(rec)
    return replace(node, ports=replace(node.ports, input_bindings=Slot.of(tuple(bnds))), input_producers=())


def _control_dep_names(node: Node, by_id: _t.NodesById) -> frozenset[str]:
    exp = _explicit_producers(node)
    nms = set(node.control_deps) | {e.predecessor.value for e in node.ports.control_edges.value_or(())}
    nms.update(
        d for d in _t.node_deps(node)
        if d.startswith(("control:", "event:", "barrier:"))
        or (d not in exp and (p := by_id.get(d)) is not None and p.semantic_kind in _CONTROL_FAMS
            and not (p.sharding.sequence_parallel.present and p.ports.materialization == Slot.of("view")))
    )
    return frozenset(nms - exp)


def ordered_edges(node: Node, by_id: _t.NodesById) -> Edges:
    deps, ctrls = _t.node_deps(node), set(_control_dep_names(node, by_id))
    if node.execution.attention.cache_kind.text_or("") == "index_store":
        ctrls.update(
            d for d in deps
            if (p := by_id.get(d)) is not None and p.execution.attention.cache_kind.text_or("") == "index_scale_store"
        )
    aliases: dict[str, str] = {}
    if node.role == "draft" and node.semantic_kind in {"rmsnorm", "add_rmsnorm", "elementwise"}:
        for d in deps:
            if (src := by_id.get(d)) is not None and src.execution.speculation.draft_vocab_size.present:
                while len(sd := _t.node_deps(src)) == 1 and (par := by_id.get(sd[0])) is not None:
                    if src.semantic_kind == "logits":
                        aliases[d] = par.op_id
                        ctrls.add(d)
                        break
                    src = par
    exp = _explicit_producers(node)
    if (
        (node.stream == "kda_bfg" and node.semantic_kind in {"view", "cast", "tensor_copy", "sigmoid"})
        or node.ports.materialization_reason.text_or("") in _KDA_BFG_REASONS
    ):
        ctrls.update(frozenset(deps[1:]) - exp)
    if node.semantic_kind == "rmsnorm" and node.op_id.endswith(".post_experts_norm"):
        pfx = node.op_id.removesuffix(".post_experts_norm")
        ctrls.update({f"{pfx}.pre_experts_norm", f"{pfx}.router_norm"}.intersection(deps) - exp)
    order = (*deps, *_t.dedupe_str(e.predecessor.value for e in node.ports.control_edges.value_or(())))
    return (
        _t.dedupe_str(lookup_or(aliases, d, d) for d in deps if d not in ctrls or d in aliases),
        _t.dedupe_str(d for d in order if d in ctrls),
    )


def _override_primary_output(node: Node, shape: Shape, *, dtype: Slot[_b.DTypeCode] = EMPTY_SLOT) -> Node:
    pt = replace(node.ports, output_shape=Slot.of(shape)) if shape else node.ports
    q = replace(node.quant, output_format=Slot.of(dtype.value)) if dtype.present else node.quant
    if not node.logical_outputs:
        return replace(node, ports=pt, quant=q)
    h = node.logical_outputs[0]
    n_sh, n_dt = shape or h.shape, dtype.value if dtype.present else h.dtype
    out0 = _lg.TensorSpec(h.name, n_sh, n_dt, ceil(prod(n_sh) * dtype_bytes(n_dt)))
    return replace(node, ports=pt, quant=q, logical_outputs=(out0, *node.logical_outputs[1:]))


def _port_write_bytes(opnds: _oe.OperandExecutionDeclaration, port_name: str) -> float | None:
    if opnds.primary_write_bytes.present:
        return float(opnds.primary_write_bytes.value)
    if not opnds.write_bytes.present:
        return None
    raw = opnds.write_bytes.value
    if isinstance(raw, tuple):
        return next((float(e.bytes) for e in raw if e.port.value == port_name), None)
    return float(raw)


def _enrich_native_outputs(node: Node, raw: Values) -> Values:
    pt = node.ports
    if not raw or pt.tensor_outputs or (pt.retained_ports.present and pt.retained_ports.value):
        return raw
    prim, opnds = raw[0].copy(), _t.operands(node)
    decl = unslot(_t.first_slot(pt.output_layout, pt.target_layout))
    if decl is not None and (decl.strides or decl.offset) and "layout" in prim:
        lay = prim["layout"].copy()
        lay["strides"] = tuple(decl.strides) if decl.strides else lay["strides"]
        lay["offset"] = int(decl.offset) if decl.offset else lay["offset"]
        prim["layout"] = lay
    lname = (decl.format if decl and decl.format else "") or (
        opnds.output_layout_name.text_or(opnds.semantic_layout.text_or("")) if not prim.get("layout_name") else ""
    )
    if lname:
        prim["layout_name"] = prim["semantic_layout"] = lname
    if opnds.output_layout_kind.present or node.logical_attrs.view.value_or(False):
        prim["layout_kind"] = opnds.output_layout_kind.value if opnds.output_layout_kind.present else "strided"
    if opnds.source_outputs.present:
        prim["source_outputs"] = opnds.source_outputs.value
    if (wb := _port_write_bytes(opnds, str(prim["output"]))) is not None:
        prim["write_bytes"] = wb
    if node.semantic_kind == "tensor_copy" and not (pt.source_layout.present or pt.source_views or decl is not None):
        prim["layout_gap"] = "missing_source_layout"
    sc_b, nat_sc = node.quant.activation_scale_bytes, node.quant.native_scale_shape
    rest: list[_tv.LoweringValue] = []
    for it in raw[1:]:
        if sc_b.present and it["output"] == "activation_scales":
            it = {**it, "write_bytes": float(sc_b.value)}
        elif nat_sc.present and it["output"] == "index_scales":
            it = {**it, "storage_shape": list(nat_sc.value), "storage_bytes": float(prod(nat_sc.value) * dtype_bytes(it["dtype"]))}
        rest.append(it)
    if _t.is_route_pack_op(node):
        nms = {str(it["output"]) for it in (prim, *rest)}
        rows, mat = (prim["storage_shape"][0] if prim["storage_shape"] else 0), bool(prim["materialized"])
        if not {"inverse_indices", "expanded_row_idx"} & nms:
            rest.append(_tval(node.op_id, "int32", (rows,), "inverse_indices", f"{node.op_id}:route_pack", role="declared_output", materialized=mat))
        if (exps := node.execution.moe.num_experts.value_or(0)) and "expert_tokens_count" not in nms:
            rest.append(_tval(node.op_id, "int64", (exps,), "expert_tokens_count", f"{node.op_id}:route_pack", role="declared_output", materialized=mat))
    return (prim, *rest)


def produced_values_for(node: Node, by_id: _t.NodesById) -> Values:
    ex, pt, q = node.execution, node.ports, node.quant
    kd, sh, deps = _t.kernels(node), _t.node_shape(node), _t.node_deps(node)
    topk = ex.attention.sel_topk.value_or(kd.sel_topk.value_or(0))
    si = unslot(kd.sparse_indexer)
    if kd.indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and topk:
        rows = si.query_tokens if si is not None else (sum(s.query for s in ex.attention.sequences) or (sh[0] if sh else 0))
        node = _override_primary_output(node, (rows, topk), dtype=Slot.of(_b.DTypeCode.INT32))
    elif (
        node.semantic_kind in _t.INDEXER_FAMILIES and si is not None and si.fused_topk
        and q.selection_output_dtype == Slot.of(_b.DTypeCode.INT32) and not pt.tensor_outputs
    ):
        node = _override_primary_output(node, (si.query_tokens, si.topk_items), dtype=Slot.of(_b.DTypeCode.INT32))
    elif node.semantic_kind in _t.AGMM_KINDS and all(mnk := _t.typed_matrix_mnk(node, node.semantic_kind)):
        node = _override_primary_output(node, (mnk[0], mnk[1]))
    elif (
        ((node.semantic_kind == "allreduce" and len(sh) == 1 and sh[0] == _t.node_link_bytes(node))
         or (ex.attention.inverse.value_or(False) and _t.native_kind(node) == "InplacePartialRotaryMul"
             and not pt.native_tensor_view.present))
        and len(deps) == 1 and (src := by_id.get(deps[0])) is not None
        and (node.semantic_kind != "allreduce" or src.semantic_kind != "allreduce")
        and (vals := _tv.produced_values_logical(src))
    ):
        node = _override_primary_output(node, tuple(vals[0]["logical_shape"]))
    elif (
        _t.is_route_pack_op(node) and pt.payload_producer.present
        and (src := by_id.get(pt.payload_producer.value.value)) is not None
        and (pl := _tv.produced_values_logical(src)) and pl[0]["logical_shape"]
    ):
        w = ex.pointwise.hidden_size.value_or(pl[0]["logical_shape"][-1])
        node = replace(node, execution=replace(ex, pointwise=replace(ex.pointwise, hidden_size=Slot.of(w))))
        decl_sh = pt.output_layout.value.shape.value if pt.output_layout.present and pt.output_layout.value.shape.present else ()
        if decl_sh:
            node = _override_primary_output(node, decl_sh)
        elif node.logical_outputs and len(node.logical_outputs[0].shape) == RANK_2 and node.logical_outputs[0].shape[1] != w:
            node = _override_primary_output(node, (prod(node.logical_outputs[0].shape), w))
    has_out = bool(node.logical_outputs or pt.tensor_outputs or pt.retained_ports.present or q.output_format.present or q.output_dtype.present)
    if ex.recurrent.state_contract.text_or("") == "state_publish" or not has_out:
        return ()
    return _enrich_native_outputs(node, _tv.produced_values_logical(node))


def tensors(values: Values) -> tuple[_lg.TensorSpec, ...]:
    return tuple(_lg.TensorSpec(v["value_id"], tuple(v["logical_shape"]), _t.dt_code(v["dtype"]), ceil(v["bytes"])) for v in values)


def _vision_input(
    name: str, dt: str, shape: Shape, *, src: Slot[_tv.LoweringValue] = EMPTY_SLOT, lay: Slot[TensorLayout] = EMPTY_SLOT
) -> _tv.LoweringValue:
    s = unslot(src)
    prod_id, out_nm = (s["producer"], s["output"]) if s is not None else ("", name)
    return {**_tval(prod_id, dt, shape, out_nm, "vision_operand", layout=unslot(lay)), "consumer_field": name}


def _routing_inputs(node: Node, data_deps: tuple[str, ...], values: _t.ValuesById) -> Values:
    is_g, is_p, pt = _t.is_router_weight_gather(node), _t.is_route_pack_op(node), node.ports
    if is_p or is_g:
        fields: tuple[tuple[str, tuple[str, ...], str], ...] = (
            (slot_text(pt.topk_ids_producer), ("ids", "expert_idx", "topk_ids"), "indices" if is_g else "expert_idx"),
            (slot_text(_t.operands(node).activation_scale_producer), ("activation_scales", "output"), "scale"),
        )
    else:
        w_dep = next((d for d in data_deps if any(v["output"] == "weights" for v in lookup_or(values, d, ()))), "")
        fields = (
            (slot_text(_t.operands(node).inverse_index_producer), ("inverse_indices", "expanded_row_idx"), "inverse_indices"),
            (w_dep, ("weights",), "weights"),
        )
    exp, ports, roles = _explicit_producers(node), list[tuple[str, str]](), dict[tuple[str, str | int], str]()
    for pid, outs, role in fields:
        if pid not in data_deps:
            continue
        prd = lookup_or(values, pid, ())
        sel = next((v for v in prd if v["output"] in outs), None) or (
            prd[0] if role in {"indices", "expert_idx"} and prd and abi_dtype(prd[0]["dtype"]) == "int32" else None
        )
        if sel is not None:
            if pid not in exp:
                ports.append((pid, str(sel["output"])))
            roles[pid, sel["output"]] = role
    if is_p and not node.execution.moe.moe_init_routing.present and slot_text(pt.payload_producer) in data_deps and roles:
        keep = {slot_text(pt.payload_producer), *exp, *(p for p, _ in roles)}
        node = replace(node, data_deps=tuple(d for d in data_deps if d in keep))
    raw = producer_input_values_logical(_with_input_ports(node, ports), values, _t.node_dtype(node))
    return tuple({**v, "consumer_field": r} if (r := roles.get((v["producer"], v["output"]))) else v for v in raw)


def _post_adjust_inputs(node: Node, ins: Values) -> Values:
    if _t.is_moe_receive_reorder(node):
        ids, = node.ports.tensor_inputs
        return (*ins, _gr.bound_operand(ids.port.value, ids.dtype.value.value, ids.shape.value))
    nk, sh = _t.native_kind(node), _t.node_shape(node)
    if nk == _t.QSA_MASK_PREP_NATIVE_KIND:
        c, c_sh = ins[0], node.ports.compact_indices_shape.value_or(())
        return (
            {**c, "logical_shape": list(c_sh), "bytes": prod(c_sh) * dtype_bytes(c["dtype"])},
            _tval("", "int32", (sh[0],), "visible_lens", "qsa_fia_caller"),
        )
    if nk == _t.QSA_MASK_SCATTER_NATIVE_KIND:
        dst, *upds = ins
        return ({**dst, "logical_shape": dst["storage_shape"], "bytes": dst["storage_bytes"]}, *upds)
    if nk == _t.QSA_MASK_COPY_NATIVE_KIND and node.semantic_kind == "copy":
        src, = ins
        lay = TensorLayout.contiguous(tuple(src["storage_shape"])).narrow(-1, 0, sh[-1])
        return (_tval(src["producer"], src["dtype"], sh, src["output"], "qsa_fia_mask_copy", layout=lay),)
    if node.semantic_kind == "o_projection" and _t.operands(node).activation_concat_axis.present:
        act, *params = ins
        rows, _, w = _t.typed_matrix_mnk(node, "o_projection")
        return ({**act, "logical_shape": [rows, w], "storage_shape": [rows, w]}, *params)
    return ins


def _vision_slice_input(node: Node, data_deps: tuple[str, ...], values: _t.ValuesById, sl_sh: Shape) -> Values:
    src, = (values[d][0] for d in data_deps)
    lay = TensorLayout.contiguous(src["logical_shape"])
    if node.ports.vision_slice_start.present:
        r, c = node.ports.vision_slice_start.value
        b, ln, h, d = sl_sh
        view = lay.narrow(0, r, b * ln).narrow(1, c, h * d).reshape_view(sl_sh)
        if not view.found:
            raise ModelingError(f"vision_qkv_slice_layout_invalid:{node.op_id}")
        lay = view.value
    else:
        lay = lay.narrow(-1, 0, sl_sh[-1])
    return (_vision_input("src", src["dtype"], sl_sh, src=Slot.of(src), lay=Slot.of(lay)),)


def _sparse_meta_inputs(node: Node, values: _t.ValuesById, by_id: _t.NodesById, dt: str, sparse_meta: bool) -> Values:
    out: list[_tv.LoweringValue] = []
    for v in producer_input_values_logical(node, values, dt):
        src = by_id.get(v["producer"])
        if src is not None and abi_dtype(v["dtype"]) == "int32" and (
            src.semantic_kind in _t.INDEXER_FAMILIES | {"topk"} or _t.kernels(src).candidate_merge.present
            or _t.operands(src).selection_capacity.present or slot_text(src.execution.lowering.kernel) == _SPARSE_REMAP_KERNEL
        ):
            v = {**v, "consumer_field": "sparse_indices"}
        elif src is not None and sparse_meta and src.semantic_kind in {"cache_store", "kv_cache_write"}:
            v = {**v, "consumer_field": "ori_kv"}
        out.append(v)
    return tuple(out)


def resolve_inputs(node: Node, data_deps: tuple[str, ...], values: _t.ValuesById, by_id: _t.NodesById) -> Values:
    pt, ex = node.ports, node.execution
    if data_deps != node.data_deps or (pt.source_output.present and node.input_producers):
        node = replace(node, data_deps=data_deps, input_producers=() if pt.source_output.present else node.input_producers)
    dt, sh = _t.node_dtype(node), _t.node_shape(node)
    if slot_text(ex.lowering.semantic_family) == "vision_position_embedding":
        rows, w = sh[:RANK_2]
        return (_vision_input("self", dt, (ex.token_work.pos_embed_tokens.value_or(0), w)), _vision_input("indices", "int32", (rows,)))
    if sl_sh := pt.vision_slice_shape.value_or(()):
        return _vision_slice_input(node, data_deps, values, sl_sh)
    if w := _t.kernels(node).vision_bias_width.value_or(0):
        act, = producer_input_values_logical(node, values, dt)
        return act, _vision_input("bias", dt, (w,))
    sp_meta = any(b.port.value == "metadata" for b in pt.input_bindings.value_or(()))
    if _t.kernels(node).paired_float_sfa.value_or(False) or _t.sparse_mla_prefill(node) or sp_meta:
        return _sparse_meta_inputs(node, values, by_id, dt, sp_meta)
    if node.semantic_kind == "elementwise" and "candidate_lengths" in _t.node_output_names(node) and len(data_deps) == 1:
        sel, = data_deps
        return producer_input_values_logical(node, {sel: (_tv.index_selection_value_logical(by_id[sel], values[sel][0]),)}, dt)
    if _t.is_route_pack_op(node) or _t.is_router_weight_gather(node) or _t.is_route_unpack_op(node):
        return _routing_inputs(node, data_deps, values)
    if (
        node.role == "draft" and node.layer_idx == -1 and node.semantic_kind == "gemm"
        and not ex.lowering.context_projection_mode.present
        and not (len(data_deps) == 1 and (dep := by_id.get(data_deps[0])) is not None
                 and dep.semantic_kind == "rmsnorm" and not dep.execution.lowering.native_implementation.present)
    ):
        return producer_input_values_logical(replace(node, data_deps=()), values, node.quant.input_format.text_or(""))
    if _t.native_kind(node) == cann_symbols.QuantSparseLightningIndexer and data_deps:
        node = _with_input_ports(node, ((data_deps[0], "payload"), (data_deps[0], "index_scales")))
    elif node.semantic_kind == "cast" and len(data_deps) == 1 and data_deps[0] in values and not pt.source_output.present and not _explicit_producers(node):
        src_dt = slot_text(node.quant.input_dtype, node.quant.input_format.text_or(""))
        hits = tuple(
            str(v["output"]) for v in values[data_deps[0]]
            if src_dt and abi_dtype(v["dtype"]) == abi_dtype(src_dt) and tuple(v["logical_shape"]) == sh
        )
        if len(hits) == 1:
            node = replace(node, ports=replace(pt, source_output=Slot.of(_cs.PortName(hits[0]))), input_producers=())
    elif node.semantic_kind == "add_rmsnorm":
        exp, n_dt = _explicit_producers(node), abi_dtype(dt)
        extra = [
            (d, "residual") for d in data_deps
            if d not in exp and (p := lookup_or(values, d, ())) and p[0]["output"] == "payload"
            and abi_dtype(p[0]["dtype"]) != n_dt and any(v["output"] == "residual" and abi_dtype(v["dtype"]) == n_dt for v in p)
        ]
        node = _with_input_ports(node, extra)
    if ex.lowering.program_kind == Slot.of("matmul") and ex.matrix.present and len(m_sh := ex.matrix.value.matrix_shape.value_or(())) > _t.RANK_3:
        m_decl = replace(ex.matrix.value, matrix_shape=Slot.of((prod(m_sh[:-RANK_2]), m_sh[-RANK_2], m_sh[-1])))
        node = replace(node, execution=replace(ex, matrix=Slot.of(m_decl)))
    return _post_adjust_inputs(node, producer_input_values_logical(node, values, dt))


def caller_output_port(node: Node) -> str:
    opnds = unslot(node.execution.operands)
    is_own = node.semantic_kind == "tensor_copy" and node.ports.materialization_reason.text_or("") == "caller_owned_output"
    tgt = opnds.target_output if (is_own and opnds) else EMPTY_SLOT
    cands = (
        node.published_call_output_port.value_or(""), slot_text(node.ports.published_call_output),
        tgt.value.value.removeprefix("caller:") if tgt.present and tgt.value.value.startswith("caller:") else "",
    )
    return next((p for p in cands if p), "")


def physical_layouts(values: Values) -> tuple[_pp.PhysicalTensorLayout, ...]:
    return tuple(_pp.PhysicalTensorLayout(
        v["value_id"], tuple(v["logical_shape"]), tuple(v["storage_shape"]),
        _pp.parse_physical_storage_format(v["layout_name"] if v.get("layout_name") else v["layout_kind"]),
        _t.dt_code(v["dtype"]), ceil(v["bytes"]), ceil(v["storage_bytes"]),
        ceil(v["storage_bytes"]) if v["role"] == "scale" else 0,
    ) for v in values)


def tensor_ports(values: Values, *, inputs: bool = False) -> Iterator[_ll.TensorPortContract]:
    scales = {v["producer"]: v for v in values if v["output"] in _t.SCALE_OUTPUTS}
    pl_prods = {v["producer"] for v in values if v["output"] not in _t.SCALE_OUTPUTS and v["producer"]}
    detached = tuple(v for v in values if inputs and v["output"] in _t.SCALE_OUTPUTS and v["producer"] not in pl_prods)
    for v, lay in zip(values, physical_layouts(values), strict=True):
        pid, nm, q = v["producer"], str(v["output"]), str(lookup_or(v, "quant", ""))
        live = bool(lay.logical_shape) and min(lay.logical_shape) > 0
        quant = live and bool(pid) and nm not in _t.SCALE_OUTPUTS and (bool(q) or abi_dtype(lay.dtype) in _QUANT_DTYPES)
        sc, is_det = (scales.get(pid) if quant else None), False
        if sc is None and inputs and detached and quant and nm != "weight" and v.get("consumer_field") != "weight":
            ms = tuple(c for c in detached if c["logical_shape"] and tuple(c["logical_shape"])[:1] == lay.logical_shape[:1])
            sc, is_det = (ms[0], True) if len(ms) == 1 else (None, False)
        plane = _t.scale_kind(lay.dtype, q, _t.slot_opt(sc))
        sc_p = str((sc.get("consumer_field") if inputs else None) or sc["output"]) if sc and not is_det else ""
        if plane == "e8m0_block1x32" and sc is not None:
            sc_e = prod(sc["logical_shape"])
            ext, rem = divmod(prod(lay.logical_shape), sc_e) if sc_e else (0, 0)
            grp = ext if ext >= _t.MX_SCALE_DEFAULT_GROUP and not rem else _t.MX_SCALE_DEFAULT_GROUP
        elif sc is not None and len(sc["logical_shape"]) == RANK_2 and lay.logical_shape:
            gs = sc["logical_shape"][-1]
            grp = lay.logical_shape[-1] // gs if gs > 0 and lay.logical_shape[-1] % gs == 0 else 0
        else:
            grp = 0
        p_sh, p_b = lay.physical_shape, lay.physical_bytes
        if nm in _t.SCALE_OUTPUTS and live and abi_dtype(lay.dtype) == "fp8_e8m0" and (pk := _t.pair_packed_e8m0_shape(p_sh)) != p_sh:
            p_sh, p_b = pk, ceil(prod(pk) * dtype_bytes(lay.dtype))
        if sc is not None:
            raw_sc = tuple(sc["storage_shape"])
            sc_sh = _t.pair_packed_e8m0_shape(raw_sc) if plane == "e8m0_block1x32" else raw_sc
            sc_b = ceil(prod(sc_sh) * dtype_bytes(sc["dtype"])) if sc_sh != raw_sc else ceil(sc["storage_bytes"])
        else:
            sc_sh, sc_b = (), (p_b if nm in _t.SCALE_OUTPUTS and live and p_sh != lay.physical_shape else (lay.scale_bytes if live else 0))
        yield _ll.TensorPortContract(
            str(lookup_or(v, "consumer_field", nm)) if inputs else nm, _t.storage_format(lay.storage_format), lay.dtype,
            lay.logical_shape, p_sh, lay.payload_bytes, p_b,
            scales=_ll.ScalePlane(plane, _b.parse_optional_dtype_code(sc["dtype"]) if sc else "", "", sc_sh, sc_b, grp, sc_p),
            producer_op_id=pid if inputs else "", producer_port_name=nm if inputs else "", quant_already_materialized=bool(q and v["materialized"]),
        )


def abi_ports(values: Values, ports: _t.Ports, *, matrix_inputs: bool = False, launch_rows: int = 0, launch_cols: int = 0) -> Iterator[_t.PortSig]:
    for v, pt in zip(values, ports, strict=True):
        if matrix_inputs and v["output"] in _t.SCALE_OUTPUTS:
            continue
        lay = lookup_or(_ABI_LAY_REMAP, raw := str(v.get("layout_name") or v["layout_kind"]).upper(), raw)
        abi_l = lay if _t.is_operand_layout(lay) else (pt.storage_format if _t.is_operand_layout(pt.storage_format) else "ND")
        sh, acc = pt.logical_shape, v.get("access_shape")
        if (
            matrix_inputs and v["role"] == "activation" and acc and sh and pt.physical_shape
            and sh[0] < pt.physical_shape[0] and prod(acc) == prod(pt.physical_shape)
        ):
            sh = pt.physical_shape
        if len(sh) == len(pt.physical_shape) >= RANK_2:
            rp = bool(launch_rows and sh[0] < launch_rows == pt.physical_shape[0])
            cp = bool(launch_cols and sh[-1] < launch_cols == pt.physical_shape[-1])
            if (rp and sh[1:] == pt.physical_shape[1:]) or (cp and (sh[:-1] == pt.physical_shape[:-1] or (rp and sh[1:-1] == pt.physical_shape[1:-1]))):
                sh = pt.physical_shape
        yield OperandPortSig.create(
            pt.port_name, abi_dtype(pt.dtype), abi_l, bool(v.get("transposed")), sh, str(v.get("quant") or "none"),
            (pt.scale_group_size,) if pt.scale_group_size else (), abi_dtype(pt.scale_dtype) if pt.scale_dtype else "none", pt.scale_shape,
        )


def ideal_input_ports(inputs: Values, ports: _t.Ports) -> _t.AbiPorts:
    cnts = Counter(p.port_name for p in ports)
    return tuple(replace(p, role=f"{i}:{p.role}") if cnts[p.role] > 1 else p for i, p in enumerate(abi_ports(inputs, ports)))


def materialization_inputs(node: Node, ins: _t.AbiPorts, output: _t.PortSig) -> _t.AbiPorts:
    if node.semantic_kind != "tensor_copy":
        return ins
    pt, reason = node.ports, node.ports.materialization_reason.text_or("")
    if reason == "concatenate":
        lays = tuple(v.layout.value for v in pt.source_views if v.layout.present)
        shs = tuple(lay.shape.value_or(()) for lay in lays)
        if shs and sum(prod(s) for s in shs) == prod(output.shape):
            s_in = ins * len(shs) if (len(ins) == 1 and all(lay.storage_shape.value_or(()) == ins[0].shape for lay in lays)) else ins
            return tuple(replace(p, shape=s) for p, s in zip(s_in, shs, strict=True)) if len(s_in) == len(shs) else ins
        return ins
    src_sh = _t.layout_shape(pt.source_layout)
    if not src_sh:
        return ins
    if not ins:
        return (_t.port("src", dt, src_sh),) if pt.source_input.present and (dt := node.quant.input_format.text_or("")) else ins
    if prod(src_sh) > prod(ins[0].shape):
        return ins
    src = replace(ins[0], shape=src_sh)
    dst_sh = _t.layout_shape(pt.target_layout) if len(ins) == RANK_2 and reason == "caller_owned_output" else ()
    return (src, replace(ins[1], shape=dst_sh)) if dst_sh and prod(dst_sh) <= prod(ins[1].shape) else (src, *ins[1:])


def _stream_domain(node: Node) -> _ll.StreamDomain:
    rules: tuple[tuple[bool, _ll.StreamDomain], ...] = (
        (node.stream in _SHARED_STREAMS, "compute_shared_expert"),
        (bool(_t.node_link_bytes(node)), lookup_or(_STREAM_DOM_BY_AXIS, _t.axis(node), "comm_hccl_tp_sp")),
        (node.semantic_kind.startswith("kv_offload"), "dma_cache_offload"),
        (node.semantic_kind == "attention_metadata", "aicpu_metadata"),
    )
    return next((dom for ok, dom in rules if ok), "compute_main")


def _stream_links(nodes: tuple[Node, ...], edges: Mapping[str, Edges], s_ids: Mapping[str, int], replica: int) -> dict[str, _ll.StreamOverlapContract]:
    doms, strms = {n.op_id: _stream_domain(n) for n in nodes}, {n.op_id: s_ids[n.stream or "main"] for n in nodes}
    sigs, waits = dict[str, _ll.StreamEventHandle](), defaultdict[str, list[_ll.StreamWaitHandle]](list)
    for cons, (data, ctrls) in edges.items():
        for pid in _t.dedupe_str((*data, *ctrls)):
            if pid in strms and strms[pid] != strms[cons]:
                sig = sigs.setdefault(pid, _ll.StreamEventHandle(f"r{replica}:{pid}", pid, strms[pid], doms[pid]))
                waits[cons].append(_ll.StreamWaitHandle(sig.event_id, strms[cons], doms[cons]))
    return {
        n.op_id: _ll.StreamOverlapContract(
            strms[n.op_id], doms[n.op_id], wait_events=tuple(waits[n.op_id]),
            signal_events=(sigs[n.op_id],) if n.op_id in sigs else (),
        )
        for n in nodes
    }


def communication_group(
    topology: Topology, replica: int, node: Node, hw: _t.HwEnv, *,
    owner_rank: int, comm_axis: str = "", link_scope: str = ""
) -> _t.CommSlot:
    if (d := _t.OFFLOAD_DIRECTIONS.get(node.semantic_kind)) is not None:
        tn: Literal["host_d2h", "host_h2d"] = "host_d2h" if d == "d2h" else "host_h2d"
        if not hw.fabric.present or not (ht := hw.fabric.value.tier(tn)).found:
            raise ModelingError(f"cache_offload_host_tier_missing:{node.op_id}:{tn}")
        if owner_rank not in topology.ranks(replica, node.stage):
            raise ModelingError(f"communication_group_owner_missing:{node.op_id}:{tn}:rank={owner_rank}")
        return Slot.of(_pp.HcclCommGroup(
            f"{tn}:{owner_rank}", (owner_rank,), "PCIe_D2H" if d == "d2h" else "PCIe_H2D",
            fabric_tier=tn, link_semantics=ht.value.semantics, effective_rank_peak_gbps=ht.value.aggregate_physical_peak_gbps(1),
        ))
    if not _t.node_link_bytes(node) and not comm_axis:
        return EMPTY_SLOT
    ax = comm_axis or _t.axis(node) or ("pp" if node.semantic_kind == "cache_transfer" else "tp")
    stg = node.sharding.source_stage.value_or(node.stage)
    if (ranks := next((g for g in topology.groups(ax, replica, stg, sharding=node.sharding) if owner_rank in g), None)) is None:
        raise ModelingError(f"communication_group_owner_missing:{node.op_id}:{ax}:rank={owner_rank}")
    fab, gid = unslot(hw.fabric), f"{ax}:{','.join(map(str, ranks))}"
    tk: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"] = "RoCE" if link_scope in {"inter_node", "roce"} else "HCCS"
    if fab is None:
        return Slot.of(_pp.HcclCommGroup(gid, ranks, tk))
    if node.semantic_kind == "engram_rh2d":
        tier, tk = (tr.value if (tr := fab.tier("host_h2d")).found else None), "PCIe_H2D"
    else:
        pw = unslot(fab.superpod_size) or fab.ranks_per_node
        tier = fab.resolve_tier_for_group(
            len(ranks), spans_packages=len({r // fab.dies_per_package for r in ranks}) > 1,
            spans_nodes=tk == "RoCE" or len({r // fab.ranks_per_node for r in ranks}) > 1,
            spans_pods=len({r // pw for r in ranks}) > 1,
        )
        tk = "URMA" if "URMA" in tier.protocol else ("RoCE" if "ROCE" in tier.protocol.upper() else tk)
    if tier is None:
        return Slot.of(_pp.HcclCommGroup(gid, ranks, tk))
    return Slot.of(_pp.HcclCommGroup(
        gid, ranks, tk, fabric_tier=tier.tier, link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    ))


@dataclass(frozen=True, slots=True)
class _AffineAbsorber:
    op_id: str
    abi_symbol: str


def _affine_glue(node: Node, ins: Values, outs: Values, *, absorber: _AffineAbsorber | None = None) -> _af.LegalizationVerdict | None:
    pt = node.ports
    view = node.semantic_kind in AFFINE_VIEW_FAMILIES
    copy = node.semantic_kind == "tensor_copy" and pt.materialization_reason.text_or("") in _AFFINE_COPY_REASONS
    src_l = unslot(_t.first_slot(pt.source_layout, pt.output_layout if view and pt.alias_of.present else EMPTY_SLOT))
    if not (view or copy or node.semantic_kind == "cast") or len(ins) != 1 or len(outs) != 1:
        return None
    strided, (par,) = _t.node_layout(node).strip().lower() == "strided", ins
    s_dt, d_dt = _t.dt_code(abi_dtype(par["dtype"])), _t.dt_code(abi_dtype(outs[0]["dtype"]))
    if src_l is None and view:
        return _af.MaterializeGlueOpWitness("Slice" if s_dt == d_dt else "Cast", s_dt, d_dt, "declared_strided_view") if strided else None
    p_lay = par.get("layout")
    if p_lay is None or (src_l is None and s_dt == d_dt):
        return None
    bits = int(_t.BITS_PER_BYTE * dtype_bytes(s_dt))
    align = max(_t.BITS_PER_BYTE, bits)
    sh, off, strides = (
        (src_l.shape.value_or(_t.node_shape(node)), src_l.offset, src_l.strides)
        if src_l else (p_lay["shape"], p_lay["offset"], p_lay["strides"])
    )
    if not strides and sh:
        if strided:
            return _af.MaterializeGlueOpWitness("Slice", s_dt, d_dt, "declared_strided_view")
        strides = TensorLayout.contiguous(sh).strides
    cap_b, decl_b = prod(p_lay["storage_shape"]) * bits, par.get("storage_bytes")
    alloc_b = min(cap_b, int(decl_b * _t.BITS_PER_BYTE)) if par.get("materialized") and isinstance(decl_b, (int, float)) and decl_b >= 0 else cap_b
    if par.get("materialized") and p_lay["offset"] == 0 and p_lay["storage_shape"] and par.get("write_bytes") == par.get("storage_bytes"):
        start, end = 0, alloc_b
    else:
        p_off = p_lay["offset"] * bits
        deltas = tuple((e - 1) * s * bits for e, s in zip(p_lay["shape"], p_lay["strides"], strict=True)) if 0 not in p_lay["shape"] else ()
        start, end = p_off + sum(min(0, d) for d in deltas), p_off + sum(max(0, d) for d in deltas) + (bits if 0 not in p_lay["shape"] else 0)
    conv: Literal["Slice", "Cast"] = "Slice" if s_dt == d_dt else "Cast"
    owner = absorber.op_id if absorber and absorber.abi_symbol in (_gr.QKV_AFFINE_ABIS if conv == "Slice" else _gr.CAST_ABSORBING_ABIS) else ""
    return _af.legalize_affine_edge(
        _af.BitAffineLayout(par["value_id"], alloc_b, align, off * bits, sh, tuple(s * bits for s in strides), bits, s_dt),
        _af.AuthorizedBitRegion(par["producer"], str(par["output"]), par.get("state_version") or 0, start, end),
        _af.ConsumerPortContract(node.op_id, "src", d_dt, align, absorbed_by_fused_op_id=owner, absorbed_conversion=conv if owner else ""),
    )


def _affine_fusion_owners(nodes: tuple[Node, ...], edges: Mapping[str, Edges]) -> dict[str, _AffineAbsorber]:
    owners, used, valid = dict[str, _AffineAbsorber](), {d for data, _ in edges.values() for d in data}, _gr.QKV_AFFINE_ABIS | _gr.CAST_ABSORBING_ABIS
    for node in nodes:
        opnds = frozenset(edges[node.op_id][0])
        for b in (*node.execution.fusion.fusion_boundary.entries, *node.execution.fusion.transform_boundary.entries):
            if (nat := _b.domain_id_text(b.native)) in valid:
                for src in b.replaced_occurrences:
                    if src in edges and src != node.op_id and src not in used and edges[src][0] and opnds.issuperset(edges[src][0]):
                        owners[src] = _AffineAbsorber(node.op_id, nat)
    return owners


def _rank_affine_edges(
    nodes: tuple[Node, ...], by_id: _t.NodesById, values: dict[str, Values], edges: Mapping[str, Edges]
) -> tuple[frozenset[str], dict[str, _af.MaterializeGlueOpWitness], dict[str, tuple[_af.AbsorbedByFusedKernelWitness, ...]]]:
    aliases, glue = set[str](), dict[str, _af.MaterializeGlueOpWitness]()
    absorbed, owners = defaultdict[str, list[_af.AbsorbedByFusedKernelWitness]](list), _affine_fusion_owners(nodes, edges)
    for node in nodes:
        fam = node.semantic_kind
        if (
            fam not in AFFINE_VIEW_FAMILIES | {"cast", "tensor_copy"}
            or (fam != "cast" and not node.ports.source_layout.present and _t.node_layout(node).strip().lower() != "strided")
        ):
            continue
        match _affine_glue(node, resolve_inputs(node, edges[node.op_id][0], values, by_id), values[node.op_id], absorber=owners.get(node.op_id)):
            case _af.ExplicitCapabilityGap() as gap:
                raise ModelingError(f"affine_legalization:{node.op_id}:{gap.reason}")
            case _af.AbsorbedByFusedKernelWitness() as abs_w:
                aliases.add(node.op_id)
                absorbed[abs_w.fused_op_id].append(abs_w)
            case _af.AliasZeroCopyWitness() if fam in AFFINE_VIEW_FAMILIES and not node.ports.materialized.value_or(False):
                aliases.add(node.op_id)
            case _af.MaterializeGlueOpWitness() as mat_w:
                glue[node.op_id] = mat_w
                if fam in AFFINE_VIEW_FAMILIES:
                    old, = values[node.op_id]
                    values[node.op_id] = (_tval(
                        node.op_id, old["dtype"], old["logical_shape"], old["output"], "affine_materialization",
                        role=str(old["role"]), layout_kind="ND",
                    ),)
    return frozenset(aliases), glue, {o: tuple(ws) for o, ws in absorbed.items()}


@dataclass(frozen=True, slots=True)
class RankInputs:
    values: _t.ValuesById
    edges: Mapping[str, Edges]
    executable_edges: Mapping[str, Edges]
    stream_ids: Mapping[str, int]
    overlaps: Mapping[str, _ll.StreamOverlapContract]
    replay_scope: str
    affine_glue: Mapping[str, _af.MaterializeGlueOpWitness]
    absorbed_conversions: Mapping[str, tuple[_af.AbsorbedByFusedKernelWitness, ...]]
    affine: _gr.AffineLogicalRankRewrite


def prepare_rank_inputs(replica: int, nodes: tuple[Node, ...]) -> RankInputs:
    by_id = {n.op_id: n for n in nodes}
    values = {n.op_id: produced_values_for(n, by_id) for n in nodes}
    for n in nodes:
        if _t.is_paired_mla_pool_anchor(n):
            values[n.op_id][0]["alias_of"] = n.ports.alias_of.value.value
    s_ids = {s: i for i, s in enumerate(_t.dedupe_str(("main", *(n.stream or "main" for n in nodes))))}
    edges = {n.op_id: ordered_edges(n, by_id) for n in nodes}
    aliases, glue, absorbed = _rank_affine_edges(nodes, by_id, values, edges)
    affine = _gr.prepare_affine_ports_logical(nodes, replica, by_id, values, edges, resolve_inputs, aliases, glue)
    executable = _gr.executable_edges_logical(affine.nodes, edges, aliases, glue)
    overlaps = _stream_links(tuple(n for n in affine.nodes if n.op_id in executable), executable, s_ids, replica)
    scope = next((s for n in affine.nodes if (s := _t.node_capture(n).graph_replay_scope.text_or(""))), "none")
    return RankInputs(values, edges, executable, s_ids, overlaps, scope, glue, absorbed, affine)


def operand_box(name: str, shape: Shape, views: Sequence[_od.TensorGeometry]) -> tuple[tuple[tuple[int, int], ...], Shape]:
    for v in views:
        if v.port.value != name or not v.layout.present:
            continue
        lay = v.layout.value
        full = lay.storage_shape.value_or(())
        strides = tuple(prod(full[i + 1:]) for i in range(len(shape))) if full and len(full) == len(shape) and min(full) > 0 else ()
        if not strides or (lay.strides and lay.strides != strides) or not 0 <= lay.offset < prod(full):
            continue
        bounds = tuple((s, s + e) for s, e in zip((lay.offset // st % ext for st, ext in zip(strides, full, strict=True)), shape, strict=True))
        if all(end <= ext for (_, end), ext in zip(bounds, full, strict=True)):
            return bounds, full
    return (), ()


def node_output_address_runs(node: Node, name: str, shape: Shape, dt: str, payload_bytes: int) -> tuple[_oe.RegionAddressRun, ...]:
    box, full_sh = operand_box(name, shape, (*node.ports.tensor_outputs, *node.ports.source_views))
    return _sc.tensor_address_runs(bits_per_elem(dt), payload_bytes, box, full_sh)


def structural_aliases(replica: int, nodes: tuple[Node, ...], prepared: RankInputs, topology: Topology) -> Iterator[_pp.StructuralAliasWitness]:
    by_id = {n.op_id: n for n in prepared.affine.nodes}
    for node in nodes:
        if node.op_id in prepared.executable_edges or node.ports.materialized.value_or(False):
            continue
        ins = prepared.affine.inputs.get(node.op_id)
        if ins is None:
            ins = resolve_inputs(node, prepared.edges[node.op_id][0], prepared.values, by_id)
        owner = topology.ranks(replica, node.stage)[0]
        if (len(node.logical_inputs) == 1 and slot_text(node.ports.alias_of) == "analysis_input"
                and node.input_producers == ((0, "analysis_input", node.logical_inputs[0].name),)):
            src, name, boundary = (replica, node.stage, owner, "analysis_input"), node.logical_inputs[0].name, Slot.of(node.logical_inputs[0])
        elif len(ins) == 1 and (par := by_id.get(ins[0]["producer"])) is not None:
            src = replica, par.stage, topology.ranks(replica, par.stage)[0], par.op_id
            name, boundary = str(ins[0]["output"]), EMPTY_SLOT
        else:
            continue
        for pt in tensor_ports(prepared.values[node.op_id]):
            yield _pp.StructuralAliasWitness(
                (replica, node.stage, owner, node.op_id), src, name, pt.port_name, pt.payload_bytes,
                node_output_address_runs(node, pt.port_name, pt.logical_shape, pt.dtype, pt.payload_bytes),
                _t.dt_code(pt.dtype), pt.logical_shape, boundary,
            )


def seal_affine_inputs(kernel: _pp.PhysicalKernelOp, rewrite: _gr.AffineLogicalRankRewrite) -> _pp.PhysicalKernelOp:
    op_id = kernel.occurrence_key[-1]
    if (tr := rewrite.transfers.get(op_id)) is not None:
        return replace(
            kernel,
            inputs=(replace(kernel.inputs[0], affine_view=Slot.of(tr.source), affine_version=Slot.of(tr.source_version)),),
            outputs=(replace(kernel.outputs[0], affine_view=Slot.of(tr.destination), affine_version=Slot.of(tr.destination_version)),),
            output_address_runs=(_pp.OutputAddressRunBinding(_cs.PortName("output"), _pp.affine_output_runs(tr.destination)),),
        )
    if op_id not in rewrite.inputs:
        return kernel
    lays = list(kernel.inputs)
    for idx, pt in enumerate(kernel.input_ports):
        if isinstance(ver := rewrite.verdicts.get((op_id, pt.port_name)), _af.AliasZeroCopyWitness):
            lays[idx] = replace(lays[idx], affine_view=Slot.of(ver.layout), affine_version=Slot.of(ver.auth.version))
        elif (cp := rewrite.transfers.get(pt.producer_op_id)) is not None:
            lays[idx] = replace(lays[idx], affine_view=Slot.of(cp.destination), affine_version=Slot.of(cp.destination_version))
    return replace(kernel, inputs=tuple(lays))


def affine_transfer_demands(replica: int, rewrite: _gr.AffineLogicalRankRewrite, topology: Topology) -> Iterator[_sc.SubgraphDemandEntry]:
    for node in rewrite.nodes:
        if (tr := rewrite.transfers.get(node.op_id)) is None:
            continue
        tgt, owner = tr.destination, (replica, node.stage, topology.ranks(replica, node.stage)[0])
        casts = prod(tgt.shape) if tr.kind == "Cast" else 0
        work = (
            (_sc.SemanticWorkItem(
                f"{node.op_id}:cast", "vector_alu", tr.source.dtype, casts, ("aiv_simd", "aiv_simt"),
                replica=owner[0], pp_stage=owner[1], die=owner[2],
            ),) if casts else ()
        )
        yield _sc.SubgraphDemandEntry(
            *owner, node.op_id, f"{node.op_id}:affine:output", required_aiv_ops=casts, required_payload_bytes=tgt.payload_bytes,
            address_runs=_pp.affine_output_runs(tgt), semantic_work=work,
            precision_transitions=(_sc.PrecisionTransition(tr.source.dtype, tgt.dtype),) if casts else (),
            payload_dtype=tgt.dtype, payload_shape=Slot.of(tgt.shape), bound_output_port="output",
        )
