# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical operand materialization, scale-plane binding, and quant resolution."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as _cs
from mindie_agent.sim.catalog.draft import draft_quant as _dq
from mindie_agent.sim.catalog.quant import apply_layer_quant_override as _aqo
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows as _vpr
from mindie_agent.sim.hub.abi.types import MXFP4_SLOT_COORDS
from mindie_agent.sim.hub.graph_rewrite import (
    attn_res_physical_inputs_logical as _ar_in,
)
from mindie_agent.sim.hub.graph_rewrite import (
    bound_operand as _bo,
)
from mindie_agent.sim.hub.graph_rewrite import (
    hc_physical_inputs_logical as _hc_in,
)
from mindie_agent.sim.hub.graph_rewrite import (
    rotary_physical_inputs_logical as _rot_in,
)
from mindie_agent.sim.ir import affine_legalize as _af
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.operators.mc2.row_layout import mega_layout as _ml
from mindie_agent.sim.prediction.values.contracts import LoweringValue
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes as _db
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format as _cf
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec

from . import ssa_ops as _sh
from . import types as _t
from .semantics import semantic_kind as _sk
from .types import RANK_2 as _R2
from .types import Node, NodesById, QuantBind, Values
from .types import dt_code as _dc
from .types import node_dtype as _ndt
from .types import slot_text as _st
from .values import RankInputs, operand_box

FUSED_MOE_MSD_SCALE_GROUP: Final[int] = 128
_L1 = 32
_L2 = 16
_FB = 128
_FM = 4
_MM = 3
_I8S = 2
_A22 = frozenset({"A2", "A3"})
_W4B = frozenset({"bias", "biases", "weight_assist_matrix", "weight_assist"})
_FDT = frozenset({"bf16", "fp16", "fp32"})
_MDT = frozenset({"e8m0", "fp8_e8m0", "ue8m0"})
_EWS = frozenset({"weight_scale", "weight_scales", "scale_b", "x2_scale", "antiquant_scale"})
_PERSISTENT_BUFFER_SOURCES: Final[frozenset[str]] = frozenset({"physical_operand", "index_cache_carry", "quant_indexer_v2_operand", "paired_mla_pool",})
_TRANSDATA_TOKENS: Final[tuple[str, ...]] = ("transdata", "format_cast")
_PR = MappingProxyType({
    "weight": "embedding_weight", "gamma": "norm_gamma", "k": "kv_cache", "k_descale": "kv_cache",
    "key_cache": "kv_cache", "value_cache": "kv_cache", "scale_cache": "kv_cache", "cos_sin_table": "rope_coefficients",
})
_NO_SC: Final[_ll.ScalePlane] = _ll.ScalePlane("none", "", "", (), 0, 0)


def _ge_in(_n: Node, ins: Values) -> Values:
    return tuple(replace(v, layout_name="FRACTAL_NZ") if v.role == "weight" else v for v in ins)


_BIN: Final[Mapping[str, Callable[[Node, Values], Values]]] = MappingProxyType({
    "shared_accumulator": _sh.shared_gate_inputs_logical,
    "grouped_epilogue": _ge_in,
})


def bind_implicit_weight_scale(kernel: _pp.PhysicalKernelOp, source: Node) -> _pp.PhysicalKernelOp:
    if (wt := next((p for p in kernel.input_ports if p.port_name == "weight"), None)) is None:
        return kernel
    bx, fl = operand_box(wt.port_name, wt.logical_shape, source.ports.tensor_inputs)
    dm = _pp.implicit_weight_scale_demand(kernel, wt, box=bx, full_shape=fl)
    return replace(kernel, implicit_weight_scale_bytes=dm.value.required_physical_scale_bytes) if dm.present else kernel


def persistent_port_role(port_name: str, producer: str, rank: int) -> str | None:
    if producer.startswith(f"r{rank}:{_t.PAIRED_MLA_BUFFER_PREFIX}") and port_name in {"src", "k_cache", "ckv_cache"}:
        return "kv_cache"
    return _PR.get(port_name)


def _vcs(n: Node, ins: Values, bid: NodesById, vals: _t.ValuesById, ed: Mapping[str, _t.Edges]) -> LoweringValue:
    if (nm := next((v for v in ins if v.output in {"value", "v"}), None)) is not None:
        return nm
    if len(pls := tuple(v for v in ins if v.output not in _t.SCALE_OUTPUTS)) == _R2:
        return pls[1]
    pd, sn = [ins[0].producer], set[str]()
    while pd:
        if (pid := pd.pop()) in sn or pid not in bid:
            continue
        sn.add(pid)
        av, src = vals[pid], bid[pid]
        if (nm := next((v for v in av if v.output in {"value", "v"}), None)) is not None:
            return nm
        if av and (
            src.semantic_kind == "qkv_projection"
            or (src.semantic_kind in _t.AGMM_KINDS and any(_st(o.family) == "qkv_projection" for o in src.execution.fusion.fused_origin_scopes))
        ):
            return av[0]
        pd.extend(reversed(ed[pid][0]))
    raise _ME(f"cache_write_value_producer_required:{n.op_id}")


def _cwo(n: Node, ins: Values, g: _t.Graph, rk: int, req: _t.Requests, bid: NodesById, prep: RankInputs, *, layer: LayerPlan | None,) -> Values:
    match True:
        case _ if (
            n.semantic_kind in {"indexer_quant_cache", "cache_store"}
            and n.execution.attention.cache_kind == Slot.of("index_store")
            and (
                n.quant.payload_dtype in {Slot.of(_b.DTypeCode.MXFP4), Slot.of(_b.DTypeCode.FP4_E2M1)}
                or n.quant.output_format == Slot.of(_b.DTypeCode.MXFP4)
            )
        ):
            # The Triton writer reads [page, offset] for *each input*, even
            # when both target planes are masked by the slot coordinates.
            match len(ins) == 1 and len(ins[0].logical_shape) == _R2 and n.quant.slot_dtype == Slot.of(_b.DTypeCode.INT32):
                case False:
                    raise _ME(f"mxfp4_indexer_cache_slots:{n.op_id}")
            return (replace(ins[0], consumer_field="input"), _bo("slots", "int32", (ins[0].logical_shape[0], MXFP4_SLOT_COORDS)))
        case _ if (
            n.semantic_kind == "indexer_quant_cache"
            and n.execution.attention.cache_kind == Slot.of("index_store")
            and n.quant.payload_dtype == Slot.of(_b.DTypeCode.FP8_E4M3)
            and n.quant.scale_dtype == Slot.of(_b.DTypeCode.FP32)
        ):
            # The destination page is written in place. IndexerQuantCache reads
            # only the source vectors and one flattened page slot per row.
            if (len(ins) == _R2 and n.logical_attrs.source.present
                    and n.logical_attrs.source.value.symbol == _pp.OperatorSymbol.C_ASCEND_INDEXER_COMPRESS_EPILOG_V2.value):
                source, indices = ins
                if (indices.dtype != _b.DTypeCode.INT32 or indices.producer or not source.logical_shape
                        or indices.logical_shape != (source.logical_shape[0],)
                        or indices.consumer_field != _pp.PhysicalPort.SLOT_MAPPING.value
                        or n.quant.slot_dtype != Slot.of(_b.DTypeCode.INT32)):
                    raise _ME(f"packed_indexer_cache_slots:{n.op_id}")
                return ins
            match len(ins) == 1 and bool(ins[0].logical_shape) and n.quant.slot_dtype == Slot.of(_b.DTypeCode.INT32):
                case False:
                    raise _ME(f"fp8_indexer_cache_slots:{n.op_id}")
            rows = n.execution.attention.valid_store_rows.value_or(ins[0].logical_shape[0])
            return (replace(ins[0], consumer_field="x"), _bo("slot_mapping", "int32", (rows,)))
    if not ins or n.semantic_kind not in {"cache_store", "kv_cache_write"}:
        return ins
    at = n.execution.attention
    plns = tuple((p.port.value, p.heads, p.width, p.dtype.value) for p in n.ports.kv_ports)
    sh, dt, kd = _t.node_shape(n), _ndt(n), at.cache_kind.text_or("")
    r = sh[0] if sh else 0
    if not plns:
        wb = _t.cache_write_bytes(n, by_id=bid)
        isc = _t.SCATTER_CACHE_NATIVE_KIND in {_st(at.cache_epilog), _t.native_kind(n)}
        if ((kd not in {"mla", "latent", "swa", "index_store", "index_scale_store"} and not isc) or not r or (not wb and kd not in {"index_store", "index_scale_store"})):
            return ins
        plns = (("key", 1, ceil(wb / (r * _db(dt))) if wb else max(1, prod(sh[1:])), dt),)
    ca = g.checkpoint_quant.cache_state_abi
    blk = ca.kv_block_size_tokens
    blks = (
        ca.kv_pool_num_blocks.value if kd in {"index_store", "index_scale_store"} and ca.kv_pool_num_blocks.value_or(0) > 0
        else max(1, sum(ceil((v.context + v.logical_q_len) / blk) for v in req if not v.padding), ceil(r / blk))
    )
    srcs: Values = (ins[0],) if len(plns) != _R2 else (ins[0], _vcs(n, ins, bid, prep.values, prep.edges))
    px = ("draft." if n.role == "draft" else "") + (
        ("index.scale." if kd == "index_scale_store" else "index.")
        if kd in {"index_store", "index_scale_store"} or (n.semantic_kind == "kv_cache_write" and not n.ports.kv_ports) else ""
    )
    pls: list[LoweringValue] = list(ins) if len(plns) == 1 else []
    dst: list[LoweringValue] = []
    for (rl, hd, w, pdt), s in zip(plns, srcs, strict=True):
        if len(plns) == _R2:
            op = _bo(rl, s.dtype, (r, hd, w), producer=s.producer, output=str(s.output))
            pls.append(replace(op, value_id=s.value_id))
        ly, ssh = at.kv_layout.value_or(ca.kv_layout), (blks, blk, hd, w)
        ln = _L1 if _db(pdt) == 1 else _L2
        st: tuple[int, ...]
        if kd == "gqa" and pdt == "int8" and ly in {"NZ", "PA_NZ"}:
            if w % ln:
                raise _ME(f"c8_scatter_unaligned_head:{n.op_id}:{rl}:{w}:{ln}")
            st, ly = (blks, hd, w // ln, blk, ln), "PA_NZ"
        else:
            st, ly = ((blks, ceil(hd * w / ln), blk, ln), "PA_NZ") if ly in {"NZ", "PA_NZ"} else (ssh, ly)
        dst.append(_bo(f"{rl}_cache", pdt, ssh, producer=f"r{rk}:{px}l{n.layer_idx}.{rl}_cache", layout=ly, storage_shape=st))
    if kd in {"index_store", "index_scale_store"} and layer is not None and layer.cache_kind == "window_compressed":
        return (*pls, *dst, _bo("slot_mapping", "int32", (r, 2)))
    return (*pls, *dst, _bo("slot_mapping", _st(n.quant.slot_dtype, "int64" if len(plns) == 1 else "int32"), (r,)))


def _ngs(n: Node) -> bool:
    return n.semantic_kind == "elementwise" and not n.data_deps and n.quant.weight_offset.value_or(0.0) != 0.0


def _dni(n: Node, dl: _od.NativeCallDeclaration, ins: Values, bid: NodesById, vals: _t.ValuesById, *, rk: int) -> Values:
    pos = len(ins) == len(dl.inputs) and not any(p.producer.present for p in dl.inputs)
    fdt, out = _ndt(n), list[LoweringValue]()
    for i, geo in enumerate(dl.inputs):
        pt, pid, onm = _t.native_tensor_port(geo, fdt), _st(geo.producer), _st(geo.producer_port)
        if pid in vals:
            if (src := next((v for v in vals[pid] if not onm or v.output == onm), None)) is None:
                raise _ME(f"native_operand_producer_port_missing:{n.op_id}:{pid}:{onm}")
        elif pid:
            if (src := next((v for v in ins if (p := bid.get(v.producer)) is not None and pid in _t.node_source_ids(p)), None)) is None:
                raise _ME(f"native_operand_producer_missing:{n.op_id}:{pid}")
        else:
            src = next((v for v in ins if v.consumer_field == pt.role or v.output == pt.role), ins[i] if pos else None)
        dt, sh = pt.dtype, pt.shape
        if src is not None:
            pid, onm = src.producer, str(src.output)
            if _t.abi_dtype(src.dtype) != dt and geo.producer_port.present:
                ssh = src.storage_shape
                if prod(ssh) * _db(src.dtype) != prod(sh) * _db(dt):
                    raise _ME(f"native_operand_view_size_mismatch:{n.op_id}:{pt.role}")
                dt, sh = src.dtype, ssh
        elif not pid and (
            n.semantic_kind == "indexer_quant_cache" and pt.role in {"key_cache", "scale_cache"}
            or pt.role == "key_cache" and _t.kernels(n).sparse_indexer.present
        ):
            # A native indexer reads the persistent page even on a step with no cache write.
            px = ("draft." if n.role == "draft" else "") + ("index.scale." if pt.role == "scale_cache" else "index.")
            pid, onm = f"r{rk}:{px}l{n.layer_idx}.{pt.role}", pt.role
        out.append(_bo(pt.role, dt, sh, layout=pt.layout, producer=pid, output=onm))
    return tuple(out)


def _kvr(n: Node, ins: Values, bid: NodesById, rk: int) -> Values:
    br = {v.consumer_field: v for v in ins if v.consumer_field}
    rp, lt = br["k_cache"], br["ckv_cache"]
    projection = next((
        v for v in ins
        if (parent := bid.get(v.producer)) is not None
        and parent.execution.lowering.linear_role == Slot.of(_b.OpFamilyId("mla.kv_a"))
    ), next(v for v in ins if v.consumer_field not in {"k_cache", "ckv_cache"}))
    norm = next((c.op_id for c in bid.values() if c.semantic_kind in _t.WEIGHTED_NORMS and projection.producer in c.data_deps), f"{n.op_id}.kv_norm")
    rows, dtype = _t.node_shape(n)[0], _ndt(n)
    latent, rotary = lt.logical_shape[-1], rp.logical_shape[-1]
    planes: Values = tuple(
        replace(plane, producer=f"r{rk}:{_t.PAIRED_MLA_BUFFER_PREFIX}{anchor.ports.alias_of.value.value}", source="paired_mla_pool")
        if _t.is_paired_mla_pool_anchor(anchor := bid[plane.producer]) else plane
        for plane in (rp, lt)
    )
    trig = (rows, 1, 1, rotary)
    return (
        _bo("kv", dtype, (rows, 1, 1, latent + rotary), producer=projection.producer, output=str(projection.output)),
        _bo("gamma", dtype, (latent,), producer=f"r{rk}:{norm}.gamma"),
        _bo("cos", dtype, trig), _bo("sin", dtype, trig), _bo("index", "int64", (rows,)), *planes,
    )


def _wni(n: Node, ins: Values, g: _t.Graph, rk: int, bid: NodesById, sh: _t.Shape, dt: str) -> Values:
    ins = tuple(replace(v, consumer_field="gamma") if (s := bid.get(v.producer)) is not None and _ngs(s) else v for v in ins)
    if not ins and not g.nodes_by_rank:
        idt = n.quant.input_format.text_or(dt)
        rls = ("x1", "x2") if n.semantic_kind in {"add_rmsnorm", "add_rmsnorm_quant"} else ("x",)
        ins = tuple(_bo(rl, idt, sh) for rl in rls)
    pw, q = n.execution.pointwise, n.quant
    if pw.norm_has_weight.value_or(True) and not any(v.input_name in {"gamma", "weight"} for v in ins):
        cs = (_st(q.norm_parameter_dtype), _st(q.norm_weight_dtype), _st(q.input_dtype), q.input_format.text_or(""), ins[0].dtype if ins else "", dt)
        gdt, gw = next((d for d in cs if d), dt), pw.reduction_width.value_or(pw.hidden_size.value_or(sh[-1]))
        ins = (*ins, _bo("gamma", gdt, (gw,), producer=f"r{rk}:{n.op_id}.gamma", output="weight"))
    return ins


def _emi(n: Node, ins: Values, rk: int, vsz: int, hsz: int, etp: int, sh: _t.Shape, dt: str) -> Values:
    w = sh[-1] if len(sh) > 1 else hsz
    vc = _vpr(vsz, 1 if n.sharding.replicated.value_or(False) else etp)
    bf = f"r{rk}:embedding_weight" if n.execution.token_work.embedding_role == Slot.of("vocab") else f"r{rk}:{n.op_id}.embedding_weight"
    ids = next((v for v in ins if v.dtype in {"int32", "int64"}), None)
    tv = _bo("token_ids", "int64", (prod(sh) // w,)) if ids is None else replace(ids, consumer_field="token_ids")
    return _bo("weight", dt, (vc, w), producer=bf), tv


def physical_inputs(
    node: Node, inputs: Values, graph: _t.Graph, rank: int, vocab_size: int, hidden_size: int,
    requests: _t.Requests, by_id: NodesById, prepared: RankInputs, *, embedding_tp: int, ideal: bool,
    layer: LayerPlan | None = None,
) -> Values:
    if _t.is_attn_res(node):
        return _ar_in(node, inputs, by_id, prepared.values)
    if _t.native_kind(node) == _cs.KvRmsNormRopeCacheV2:
        return _kvr(node, inputs, by_id, rank)
    ix = _t.kernels(node).sparse_indexer
    c_qli = (len(node.ports.source_views) >= 5 and tuple(v.port.value for v in node.ports.source_views[:5]) == _sh.QLI_V2_OPERANDS)
    if (
        not c_qli and ix.present and ix.value.s2_splits == 1 and len(inputs) == _sh.QLI_BASE_INPUTS
        and (
            tuple(p.port.value for p in node.ports.tensor_inputs) == _sh.QLI_V2_OPERANDS
            or (
                ix.value.query_dtype == ix.value.cache_dtype == _b.DTypeCode.FP8_E4M3
                and ix.value.head_weight_dtype == _b.DTypeCode.FP32
                and not ix.value.pool_indexer.present
                and (
                    _t.native_kind(node) == _cs.QuantLightningIndexerV2
                    or (
                        inputs[-1].producer in by_id
                        and by_id[inputs[-1].producer].semantic_kind == "indexer_quant_cache"
                        and by_id[inputs[-1].producer].quant.scale_dtype.present
                    )
                )
            )
        )
    ):
        return _sh.bind_indexer_v2_operands_logical(node, inputs, prepared.values, rank, by_id)
    if (_t.is_hc_native_op(node) or (node.semantic_kind in {"silu", "activation"} and len(inputs) == 1)) and (
        (rb := _hc_in(node, inputs, by_id, rank=rank)) is not inputs or _t.is_hc_native_op(node)
    ):
        return rb
    if _pp.is_dequant_swiglu(node.execution.matrix):
        return _sh.dequant_swiglu_inputs_logical(node, inputs)
    if (bfn := _BIN.get(_sh.swiglu_boundary_logical(node).text_or(""))) is not None:
        return bfn(node, inputs)
    if node.role == "decode" and _sk(node) in {"attention", "gqa"}:
        inputs = tuple(
            replace(v, consumer_field="kv_cache")
            if v.output == "output" and (p := by_id.get(v.producer)) is not None and p.semantic_kind == "cache_store" else v
            for v in inputs
        )
    elif node.semantic_kind in _t.INDEXER_FAMILIES and not c_qli:
        inputs = tuple(_sh.bind_indexer_cache_logical(v, s, ix, rank=rank, draft=node.role == "draft") if (s := by_id.get(v.producer)) is not None else v for v in inputs)
    sh, dt = _t.node_shape(node), _ndt(node)
    if node.semantic_kind == "embedding":
        return _emi(node, inputs, rank, vocab_size, hidden_size, embedding_tp, sh, dt)
    if _ngs(node):
        tgt = next((c.op_id for c in by_id.values() if c.semantic_kind in _t.WEIGHTED_NORMS and node.op_id in c.data_deps), node.op_id)
        return (*inputs, _bo("gamma", dt, sh, producer=f"r{rank}:{tgt}.gamma", output="weight"))
    if node.semantic_kind in _t.WEIGHTED_NORMS:
        inputs = _wni(node, inputs, graph, rank, by_id, sh, dt)
    nat = node.execution.lowering.native_implementation
    if ((not ideal or node.execution.pointwise.vocab_mask.value_or(False)) and nat.present and nat.value.abi_id.present and nat.value.inputs and nat.value.outputs):
        inputs = _dni(node, nat.value, inputs, by_id, prepared.values, rk=rank)
    return _cwo(node, inputs, graph, rank, requests, by_id, prepared, layer=layer)


def _is_td_prod(node: Node) -> bool:
    if node.semantic_kind == "Copy_Layout" or node.ports.materialization_reason == Slot.of("layout_conversion"):
        return True
    low = node.execution.lowering
    for txt in (
        _st(node.logical_attrs.native_kind),
        _st(low.native_kind),
        _st(low.abi_id),
        _st(low.kernel),
        _st(low.semantic_family),
        _st(low.native_implementation.value.abi_id) if low.native_implementation.present else "",
    ):
        low_txt = txt.casefold()
        if any(tok in low_txt for tok in _TRANSDATA_TOKENS):
            return True
    return False


def tag_port_producer_kinds(ports: _t.Ports, inputs: Values, node: Node, rank: int, by_id: NodesById) -> _t.Ports:
    input_boundary_source = f"{node.op_id}:input_format"
    tagged: list[_ll.TensorPortContract] = []
    for port, value in zip(ports, inputs, strict=True):
        pid = port.producer_op_id
        # Packed cache slots are the caller's integer scatter indices. The
        # argument name is a consumer field, never an SSA producer port.
        if (not pid and port.port_name == _pp.PhysicalPort.SLOT_MAPPING.value
                and node.logical_attrs.source.present
                and node.logical_attrs.source.value.symbol == _pp.OperatorSymbol.C_ASCEND_INDEXER_COMPRESS_EPILOG_V2.value):
            tagged.append(_ll.bind_external_boundary(replace(port, producer_port_name="")))
            continue
        if value.source == "cached_zero_slice":
            tagged.append(_ll.bind_external_boundary(port))
            continue
        if not pid or port.producer_kind != "op" or pid in by_id:
            tagged.append(port)
            continue
        sp = by_id.get(value.semantic_producer)
        is_persistent_source = value.source in _PERSISTENT_BUFFER_SOURCES or (
            sp is not None and (sp.semantic_kind == "indexer_quant_cache" or _t.is_paired_mla_pool_anchor(sp))
        )
        if is_persistent_source and persistent_port_role(port.port_name, pid, rank) is not None:
            tagged.append(_ll.bind_persistent_buffer(port, rank, pid))
        elif (pid in node.data_deps and (value.source == input_boundary_source or any(b.binding.source_kind == "step_input" for b in node.source_bindings))):
            tagged.append(replace(port, producer_kind="external_boundary", producer_rank=-1))
        else:
            tagged.append(port)
    return tuple(tagged)


def local_producer(port: _ll.TensorPortContract, node: Node, rank: int, by_id: NodesById, prepared: RankInputs) -> _ll.TensorPortContract:
    pid = port.producer_op_id
    match port.producer_kind, pid:
        case "persistent_buffer", _:
            return port
        case _, "":
            return port
        case "external_boundary", _:
            return _ll.bind_external_boundary(port)
    if pid not in by_id:
        raise _ME(f"input_port_producer_required:{node.op_id}:{port.port_name}:{pid}")
    if by_id[pid].stage != node.stage:
        return replace(port, producer_op_id="", producer_kind="op", producer_rank=-1)
    if pid not in prepared.executable_edges and not prepared.edges[pid][0]:
        src_node = by_id[pid]
        if any(b.binding.source_kind == "step_input" for b in src_node.source_bindings) or (
            src_node.ports.alias_of.present and src_node.ports.alias_of.value.value not in by_id
        ):
            return _ll.bind_external_boundary(port)
        return replace(port, producer_op_id="", producer_kind="op", producer_rank=-1)
    if pid in prepared.executable_edges:
        return _ll.bind_op_producer(port, pid, port.producer_port_name, transdata=_is_td_prod(by_id[pid]))
    ps = prepared.edges[pid][0]
    pa = next((d for d in ps if d in prepared.values and any(v.output == port.producer_port_name for v in prepared.values[d])), ps[0])
    if pa not in by_id:
        return _ll.bind_external_boundary(port)
    outs = {str(v.output) for v in prepared.values[pa]}
    declared = {str(o) for _, p, o in by_id[pid].input_producers if p == pa and str(o) in outs}
    match tuple(declared):
        case (rs,):
            pass
        case _ if port.producer_port_name in outs:
            rs = port.producer_port_name
        case ():
            rs = str(prepared.values[pa][0].output) if prepared.values[pa] else port.producer_port_name
        case _:
            rs = sorted(declared)[0]
    return local_producer(_ll.bind_op_producer(port, pa, rs), node, rank, by_id, prepared)


def _sp(k: _ll.ScalePlaneKind, dt: str, pk: str, sh: _t.Shape, grp: int, *, bk: Slot[tuple[int, ...]] = _ES,) -> _ll.ScalePlane:
    return _ll.ScalePlane(k, _dc(dt), pk, sh, ceil(prod(sh) * _db(dt)), grp, expert_banks=bk.value_or(()))


def _msp(r: int, c: int) -> _ll.ScalePlane:
    sh = (r, ceil(ceil(c / _t.MX_SCALE_DEFAULT_GROUP) / _t.MX_SCALE_PACK), _t.MX_SCALE_PACK)
    return _ll.ScalePlane("e8m0_block1x32", _b.DTypeCode.FP8_E8M0, "", sh, prod(sh), _t.MX_SCALE_DEFAULT_GROUP)


def _pt(nm: str, fm: _ll.StorageFormat, dt: str, sh: _t.Shape, sc: _ll.ScalePlane, *, ub: bool = False) -> _ll.TensorPortContract:
    pb = ceil(prod(sh) * _db(dt))
    return _ll.TensorPortContract(nm, fm, _dc(dt), sh, sh, pb, pb, scales=sc, onchip_ub_resident=ub)


def bind_matrix_scale_ports(node: Node, spec: _ls.LeafKernelSpec, ports: _t.Ports, inputs: Values) -> _t.Ports:
    if not isinstance(spec, _ls.MatrixKernelSpec) or not (spec.m and spec.n and spec.k) or any(p.port_name in _EWS for p in ports):
        return ports
    dt, blk = spec.weight_scale_format, node.quant.weight_block.value_or(())
    pkd, vld = dt in _MDT, dt in _MDT | _FDT
    ubk = len(blk) == _R2 and blk != (1, 1)
    slc = spec.grouped.present and any(
        p.port_name.startswith("weight_slice")
        or (p.port_name == "weight" and len(p.logical_shape) == len(v.storage_shape) == _t.RANK_3 and p.logical_shape[0] < v.storage_shape[0])
        for p, v in zip(ports, inputs, strict=True)
    )
    if slc:
        if not vld:
            return ports
        br, grp = (blk[0], blk[1]) if ubk else (1, _t.MX_SCALE_DEFAULT_GROUP if pkd else spec.k)
        grps = ceil(ceil(spec.k / grp) / _t.MX_SCALE_PACK) * _t.MX_SCALE_PACK if pkd else ceil(spec.k / grp)
        kd: _ll.ScalePlaneKind = "e8m0_block1x32" if pkd else "per_channel_fp32"
        op: list[_ll.TensorPortContract] = []
        for p, v in zip(ports, inputs, strict=True):
            if (p.port_name == "weight" or p.port_name.startswith("weight_slice")) and not p.scale_dtype:
                bs = v.storage_shape[1] * p.logical_shape[_R2]
                b0, st = v.layout.offset // bs, v.layout.strides[0] // bs
                bks = tuple(range(b0, b0 + p.logical_shape[0] * st, st))
                p = replace(p, scales=_sp(kd, dt, "block2d", (p.logical_shape[0], ceil(p.logical_shape[1] / br), grps), grp, bk=Slot.of(bks)))
            op.append(p)
        return tuple(op)
    if len(blk) == _R2 and blk[0] > 1 and vld:
        grps = ceil(ceil(spec.k / blk[1]) / _t.MX_SCALE_PACK) * _t.MX_SCALE_PACK if pkd else ceil(spec.k / blk[1])
        bkk: _ll.ScalePlaneKind = "e8m0_block1x32" if pkd else "per_channel_fp32"
        return tuple(
            replace(p, scales=_sp(bkk, dt, "block2d", (*p.logical_shape[:-_R2], ceil(spec.n / blk[0]), grps), blk[1]))
            if p.port_name == "weight" and not p.scale_dtype else p for p in ports
        )
    if pkd:
        grp = blk[-1] if ubk else _t.MX_SCALE_DEFAULT_GROUP
        prs = ceil(spec.k / (grp * _t.MX_SCALE_PACK))
        return tuple(
            replace(p, scales=_sp("e8m0_block1x32", dt, "block2d", (*p.logical_shape[:-_R2], prs, spec.n, _t.MX_SCALE_PACK), grp))
            if p.port_name == "weight" and not p.scale_dtype else p for p in ports
        )
    if dt not in _FDT:
        return ports
    grp = (blk[-1] if spec.dtype_b in {"int4", "fp8_e4m3", "fp8_e5m2"} and ubk else (spec.mx_quant.value.weight_scale_group_size if spec.mx_quant.present else 0))
    bc, sl = node.execution.lowering.matrix_groups.value_or(1), _I8S if node.quant.int8_weight_metadata.text_or("") == "scale_offset" else 1
    pk, cd = ("scale_offset" if sl > 1 and not grp else ""), (ceil(spec.k / grp) if grp else sl)
    return tuple(
        replace(p, scales=_sp("per_channel_fp32", dt, pk, (*(p.logical_shape[:-_R2] or ((bc,) if bc > 1 else ())), spec.n, cd), grp))
        if p.port_name == "weight" and not p.scale_dtype else p for p in ports
    )


def fused_expert_scale_ports(node: Node, spec: _ls.LeafKernelSpec, quant: QuantBind, layer: LayerPlan | None) -> _t.Ports:
    if not node.contraction_members or not isinstance(spec, _ls.MoeDispatchKernelSpec) or spec.stage != "fused_dispatch_ffn_combine" or layer is None:
        return ()
    geo, mx = node.execution.moe.megamoe_geometry.value, spec.fused_mc2_mode != 1 and spec.dispatch_dtype != "int8"
    if not mx and spec.dispatch_dtype in {"bf16", "fp16"}:
        return ()
    tk, w, it = round(spec.tokens), spec.hidden_size, spec.intermediate_size
    r, bk = spec.routing.value.local_received_tokens, spec.routing.value.active_experts_per_rank
    pl = {"mxfp4": "fp4_e2m1", "mxfp8": "fp8_e4m3"}
    rdt = _cf(quant.ffn_routed_weight)
    rdt, idt = LookupResult.find(pl, rdt).value_or(rdt), LookupResult.find(pl, spec.dispatch_dtype).value_or(spec.dispatch_dtype)
    ddt = "fp8_e4m3" if mx else idt
    ug = node.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"}
    uc, dc = (it if ug and not mx else _R2 * it), (_R2 * it if ug and geo.base.effective_enable_fused_mc2.value != 1 else it)
    es: list[tuple[str, str, int, int, int, bool]] = [
        ("weight1", rdt, bk * uc, w, FUSED_MOE_MSD_SCALE_GROUP if geo.gmm1_msd_w4a8 else 0, True),
        ("weight2", rdt, bk * w, dc, FUSED_MOE_MSD_SCALE_GROUP if geo.gmm2_msd_w4a8 else 0, True),
        ("dispatch_source", idt, tk * spec.top_k, w, 0, False),
        ("dispatch_received", idt, r, w, 0, False), ("down_activation", ddt, r, dc, 0, False),
    ]
    if sh := geo.shared_intermediate:
        sdt = _cf(quant.ffn_shared_weight)
        sdt = LookupResult.find(pl, sdt).value_or(sdt)
        es.extend((
            ("shared_weight1", sdt, _R2 * sh, w, 0, True), ("shared_weight2", sdt, w, sh, 0, True),
            ("shared_activation", idt, tk, w, 0, False), ("shared_down_activation", ddt, tk, sh, 0, False),
        ))
    out: list[_ll.TensorPortContract] = []
    for nm, pdt, rc, cl, grp, wt in es:
        if not (rc and cl):
            continue
        sc = _msp(rc, cl) if mx else _sp("per_channel_fp32" if wt else "per_token_fp32", "fp32", "", (rc, ceil(cl / grp)) if grp else (rc,), grp)
        out.append(_pt(nm, _ml(quant, nm), pdt, (rc, cl), sc, ub=True))
    return tuple(out)


def _arch22_w4a8_grouped_bias_ports(node: Node, spec: _ls.LeafKernelSpec, query: AbiQueryKey | None) -> _t.Ports:
    if (
        not isinstance(spec, _ls.MatrixKernelSpec) or not spec.grouped.present or spec.variant != "grouped_gemm"
        or spec.dtype_a != _b.DTypeCode.INT8 or spec.dtype_b != _b.DTypeCode.INT4 or spec.n <= 0 or spec.has_bias
        or query is None or query.soc_arch not in _A22 or any(p.role in _W4B for p in query.operands)
    ):
        return ()
    if spec.weight_scale_format not in _FDT and spec.activation_scale_format not in _FDT:
        return ()
    wo = next((p for p in query.operands if p.role in {"w", "weight"} and len(p.shape) == _t.RANK_3), None)
    bk = (wo.shape[0] if wo is not None and wo.shape[0] > 0 else node.execution.lowering.matrix_weight_bank_groups.value_or(node.execution.lowering.matrix_groups.value_or(1)))
    if bk <= 0:
        return ()
    return (_pt("bias", "ND", "fp32", (bk, spec.n), _NO_SC),)


def prolog_scale_ports(node: Node, spec: _ls.LeafKernelSpec, query: AbiQueryKey | None) -> _t.Ports:
    if isinstance(spec, _ls.MatrixKernelSpec):
        return _arch22_w4a8_grouped_bias_ports(node, spec, query)
    if not isinstance(spec, _ls.AttentionKernelSpec) or not spec.prolog.present or query is None:
        return ()
    cl = node.execution.lowering.native_call
    if cl.present and "MlaPreprocess" in cl.value.native_kinds:
        return tuple(_pt(p.role, _t.storage_format(p.layout), p.dtype, p.shape, _NO_SC) for p in query.operands[1:] if p.role not in {"sin_2", "cos_2"})
    pr, so = spec.prolog.value, node.quant.int8_weight_metadata.text_or("") == "scale_offset"
    sl, out = (_I8S if so else 1), list[_ll.TensorPortContract]()
    for op in query.operands:
        if len(op.shape) != _R2:
            continue
        rd, co = op.shape
        if op.role in {"weight_dq", "weight_dkv_kr", "weight_uq_qr"}:
            dt = "fp8_e4m3" if op.dtype == "fp8_e4m3fn" else _cf(op.dtype)
            pk, grp, sh = "", 0, op.scale_shape
            sdt: _b.DTypeCode | Literal[""] = "" if op.scale_dtype in {"", "none"} else _dc(op.scale_dtype)
            if pr.weight_quant_mode == _FM:
                grp, pk, sdt, sh = _FB, "block2d", _b.DTypeCode.FP32, (ceil(co / _FB), ceil(rd / _FB))
            elif op.group_shape:
                grp = op.group_shape[-1]
            elif so and dt == "int8" and sdt is _b.DTypeCode.FP32 and sh == (1, co):
                pk, sh = "scale_offset", (sl, co)
            sb = ceil(prod(sh) * _db(sdt)) if sh and sdt else 0
            kd: _ll.ScalePlaneKind = "none" if not sb else ("e8m0_block1x32" if sdt is _b.DTypeCode.FP8_E8M0 else "per_channel_fp32")
            out.append(_pt(op.role, "NZ", dt, (co, rd), _ll.ScalePlane(kd, sdt, pk, sh, sb, grp)))
    if not pr.emit_query_norm_out and (spec.query_dtype == "int8" or pr.weight_quant_mode in {_FM, _MM}):
        r, w = spec.query_tokens, pr.q_lora_rank
        qg = w if spec.query_dtype == "int8" else _FB
        sc = _msp(r, w) if pr.weight_quant_mode == _MM else _sp("per_token_fp32", "fp32", "", (r, ceil(w / qg)), qg)
        out.append(_pt("query_norm_out", "ND", spec.query_dtype, (r, w), sc, ub=True))
    return tuple(out)


def occurrence_quant(node: Node, layer_bindings: Mapping[int, QuantBind], model: ModelSpec, *, draft: DraftSpec | None = None, layer: LayerPlan | None = None,) -> QuantBind:
    if node.layer_idx != -1 and node.role != "draft" and not _t.is_vision_op(node):
        if node.layer_idx not in layer_bindings:
            raise _ME(f"layer_quant_binding_required:{node.op_id}:{node.layer_idx}")
        return layer_bindings[node.layer_idx]
    hp = node.quant.precision_abi_signature.present
    if not hp and node.role == "draft" and draft is not None and model.quant.present:
        dq = _aqo(_dq(model, draft), layer) if layer is not None else _dq(model, draft)
        qc, oc = ("mla", "mla.o") if layer is not None and layer.attention == "mla" else ("attn.qkv", "attn.o")
        qa, ra = _dc(dq.for_category(qc).activation_format), _dc(dq.for_category("routed_expert").activation_format)
        return QuantBind(
            node.layer_idx, dq.format_for(qc), dq.format_for(oc), dq.format_for("routed_expert"),
            dq.format_for("shared_expert"), qa, "stack_default", _ES,
            routed_activation_dtype=_t.slot_if(bool(layer and layer.num_experts and ra != qa), ra),
        )
    act = _dc((node.quant.input_format.text_or("") if hp else "") or _ndt(node) or model.activation_dtype)
    wt = (node.quant.weight_format.text_or("") if hp else "") or act.value
    return QuantBind(node.layer_idx, wt, wt, wt, wt, act, "stack_default")


def compile_physical_inputs(
    op: Node, ins: Values, graph: _t.Graph, rank: int, model: ModelSpec, draft: DraftSpec | None,
    requests: _t.Requests, by_id: NodesById, prepared: RankInputs,
    tr: _af.AffineTransfer | None, *, ideal: bool,
) -> Values:
    vsz = (draft.vocab_size if draft is not None else 0) or model.vocab_size
    hsz = (
        draft.markov_rank if draft is not None and op.semantic_kind == "embedding" and op.sharding.replicated.value_or(False)
        else (draft.hidden_size if draft is not None else model.hidden_size)
    )
    etp = graph.parallel.tp * op.sharding.local_tp_width.value_or(1)
    layers = draft.layer_plans if draft is not None else model.layer_plans
    layer = layers[op.layer_idx] if 0 <= op.layer_idx < len(layers) else None
    ins = physical_inputs(op, ins, graph, rank, vsz, hsz, requests, by_id, prepared, embedding_tp=etp, ideal=ideal, layer=layer)
    if _t.native_kind(op) == "_triton_rope":
        ins = _rot_in(op, ins, extent=model.max_position_embeddings)
    if tr is not None and len(ins) == 1 and (ps := by_id.get(ins[0].producer)) is not None and _t.is_paired_mla_pool_anchor(ps):
        ins = (replace(ins[0], producer=f"r{rank}:{_t.PAIRED_MLA_BUFFER_PREFIX}{tr.source.alloc_id}", source="paired_mla_pool"),)
    return ins
