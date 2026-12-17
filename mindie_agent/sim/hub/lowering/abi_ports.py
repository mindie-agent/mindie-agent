# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed-contract ABI port builders for hub lowering."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import replace as _rp
from math import ceil, prod
from types import MappingProxyType as _MP
from typing import Final, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as _cs
from mindie_agent.sim.catalog.cache_format import C8_MLA_SCALE_DTYPE, C8_MLA_SCALE_GROUP
from mindie_agent.sim.hub import abi_resolver as _ar
from mindie_agent.sim.hub.lowering.ssa_ops import KV_COPY_MIN_ENTRIES
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import op_execution_contracts as _ox
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.schema.abi import OperandLayout, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes

from . import types as _t
from .types import (
    RANK_2 as _R2,
)
from .types import (
    RANK_3 as _R3,
)
from .types import (
    AbiPorts,
    Node,
    port,
)
from .types import (
    abi_dtype as _ad,
)
from .types import (
    abi_port_list as _apl,
)
from .types import (
    kernels as _kr,
)
from .types import (
    node_dtype as _ndt,
)
from .types import (
    node_shape as _nsh,
)
from .types import (
    nq_port as _nq,
)
from .types import (
    slot_text as _st,
)
from .types import (
    tensor_port as _tp,
)
from .types import (
    unslot as _un,
)

MQSMLA_DSL_ABI: Final[str] = "tilelang_dsl.mixed_quant_sparse_flash_mla"
MQSMLA_ABIS: Final[frozenset[str]] = frozenset({MQSMLA_DSL_ABI, _cs.MixedQuantSparseFlashMla})
MQSMLA_ROPE_WIDTH: Final[int] = 64
QUANT_INDEXER_BASE_INPUTS: Final[int] = 3
QUANT_INDEXER_FILTERED_INPUTS: Final[int] = 4
_SCATTER_SK = frozenset({"ScatterNdUpdateSk", "_C_ascend.npu_scatter_nd_update_sk"})
_SC_STD = frozenset({"ScatterNdUpdate", _cs.ScatterNdUpdate})
SCATTER_ND_ALL_KINDS: Final[frozenset[str]] = _SCATTER_SK | _SC_STD

_QFA_PG = 512
_QFA_GRP = 32
_QFA_PAIR = 2
_QFA_FRAG = 16
_QFA_FP8 = frozenset({"fp8_e4m3fn", "fp8_e5m2"})
_MX_EQ = frozenset({"mxfp8", "fp8_e4m3", "fp8_e4m3fn"})
_SC_ROLES = frozenset({"scale", "mxscale", "activation_scales", "k_descale", "q_descale"})
_IN_ROLE: Final[Mapping[str, str]] = _MP({"q": "q", "query": "q", "k": "k", "key": "k", "v": "v", "value": "v"})
_ROLE_KV: Final[Mapping[str, str]] = _MP({"k": "key", "v": "value"})
_ROLE_PORTS: Final[Mapping[str, tuple[str, ...]]] = _MP({
    "q": ("y", "query", "output"), "k": ("y", "key", "key_cache", "output"), "v": ("y", "value", "value_cache", "output"),
})
_GDN_PREP_N = 5
_MX_RND = 31
_K5 = 584
_K3 = 608
_MQ_PG = 128
_MQ_META = 64
_MQ_FP8_B = 544
_MQ_FP4_B = 320
_MQ_FP8_G = 32
_MQ_FP4_G = 16
_MQ_PK_G = 64
_MQ_Q_FP8 = 1
_MQ_Q_MX8 = 2
_HC_PRE = "_C_ascend.hc_pre"
_SC_DTS = frozenset({"fp32", "bf16", "fp16", "uint64"})
_FLTS = frozenset({"bf16", "fp16", "fp32"})
_CACHE_KINDS = frozenset({"cache_store", "kv_store", "kv_cache_write"})
_KV_FAMS = _CACHE_KINDS | {"slice_view"}
_KDA_SLICE = _MP({"kda.f_b": "f_a", "kda.g_b": "g_a"})
MX_MODES: Final[Mapping[str, str]] = _MP({"fp4_e2m1": "mx_fp4", "fp8_e4m3fn": "mx_fp8", "fp8_e5m2": "mx_fp8"})
_SCALED_MODES: Final[Mapping[tuple[str, bool], str]] = _MP({
    ("int4", True): "w4a8_int", ("int8", True): "per_channel_int8",
    ("int4", False): "per_token_int8", ("int8", False): "per_token_int8",
    ("fp8_e4m3fn", True): "per_channel_fp8", ("fp8_e5m2", True): "per_channel_fp8",
    ("fp8_e4m3fn", False): "per_token_fp8", ("fp8_e5m2", False): "per_token_fp8",
})
_HC_POST_META: Final[Mapping[str, tuple[str, str]]] = _MP({"post_fused": ("_C_ascend.hc_post", "y"), "post_mix": ("_C_ascend.npu_hc_post", "out"),})
_OFF_SP = frozenset({_ar._OFFLOAD_SPARSE_KV.symbol, _ar._OFFLOAD_SPARSE_MOE.symbol, "MemFabricSparseCopy"})
_HcRes: TypeAlias = tuple[str, str, AbiPorts, AbiPorts, tuple[tuple[str, float], ...]]
_mk = OperandPortSig.create


def _rd(p: _t.PortSig, role: str, *, qm: str = "dense") -> _t.PortSig:
    return _rp(p, role=role, quant_mode=qm)


def _cd(a: int, b: int) -> int:
    return max(1, ceil(a / b))


def _matrix_quant_port(p: _t.PortSig, node: Node, *, weight: bool) -> _t.PortSig:
    q = node.quant
    w_sc, a_sc = q.weight_scale_format.text_or(""), q.activation_scale_format.text_or(q.scale_format.text_or(""))
    no_epi = _t.matrix_execution(node).matrix_output_contract.text_or("") == "int32_quant_matmul_without_epilogue"
    if q.precision_abi_signature.present and q.output_format.text_or("") == "int32" and (no_epi or not (w_sc if weight else a_sc)):
        return _rp(p, quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=())
    sc_dt = _ad(w_sc) if weight and w_sc else (_ad(a_sc) if not weight and p.scale_dtype == "none" and a_sc else p.scale_dtype)
    if sc_dt == "fp8_e8m0" and (mx := MX_MODES.get(p.dtype)) is not None:
        return _rp(p, quant_mode=mx, group_shape=(_t.MX_SCALE_DEFAULT_GROUP,), scale_dtype=sc_dt)
    mode = (_SCALED_MODES.get((p.dtype, weight)) if sc_dt in _SC_DTS else None) or ("dense" if p.dtype in _FLTS else p.quant_mode)
    return _rp(p, quant_mode=mode, scale_dtype=sc_dt)


def matrix_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById) -> tuple[AbiPorts, AbiPorts, bool]:
    g, pt, q = node.semantic_kind in {"grouped_gemm", "grouped_moe"}, node.ports, node.quant
    banks = node.execution.lowering.matrix_weight_bank_groups.value_or(0) if g else 0
    w_i = next((i for i, p in enumerate(ins) if p.role == "weight" or (banks and p.role.startswith("weight_slice"))), None)
    if len(ins) < _R2 or len(outs) != 1 or w_i is None:
        return ins, outs, False
    wts = {w_i} | ({i for i, p in enumerate(ins) if p.role.startswith("weight_slice")} if banks else set())
    wt, (ta, tb) = ins[w_i], _t.matrix_transposes(node)
    ek = wt.shape[-1 if tb else -_R2] if len(wt.shape) >= _R2 else None
    cands = tuple((i, p) for i, p in enumerate(ins) if i not in wts and len(p.shape) >= (_R2 if ta else 1) and p.role not in _t.MATRIX_AUXILIARY_ROLES)
    if not cands:
        return ins, outs, False
    a_i, act = next(((i, p) for i, p in cands if p.shape[-_R2 if ta else -1] == ek), cands[0])
    aux = tuple(p for i, p in enumerate(ins) if i not in wts and i != a_i and p.role not in _t.ROUTING_SIDE_ROLES | {"group_list"})
    out, bat = outs[0], _t.native_view_kind(node) == "transpose_batchmatmul"
    res = pt.layout_b.text_or("") or q.weight_layout.text_or("")
    if res and _t.storage_format(res) == "NZ":
        wt = _rp(wt, layout="FRACTAL_NZ")
    act, wt = _matrix_quant_port(act, node, weight=False), _matrix_quant_port(wt, node, weight=True)
    if banks and len(wt.shape) == _R3:
        ss = (banks, *wt.scale_shape[1:]) if len(wt.scale_shape) >= len(wt.shape) and wt.scale_shape[0] == wt.shape[0] else wt.scale_shape
        wt = _rp(wt, shape=(banks, wt.shape[1], wt.shape[2]), scale_shape=ss)
    act, wt, out = _rp(act, role="x" if g else "x1", transposed=ta), _rp(wt, role="w" if g else "x2", transposed=tb), _rp(out, role="y")
    mx, (m, n, k) = _t.matrix_execution(node), _t.typed_matrix_mnk(node, node.semantic_kind)
    h_mnk = m > 0 and n > 0 and k > 0
    match True:
        case _ if bat:
            nat = _un(node.execution.lowering.native_implementation)
            vs = (*pt.native_tensor_views, *pt.tensor_inputs, *((nat.inputs + nat.outputs) if nat else ()))

            def view_shape(role: str, declared: _t.Shape) -> _t.Shape:
                return next((v.shape.value for v in reversed(vs) if v.port.value == role and v.shape.present), declared)

            ash = view_shape("input", pt.input_shape.value_or(mx.matrix_input_capacity_shape.value_or(act.shape)))
            osh = view_shape("output", pt.output_shape.value_or(mx.matrix_output_capacity_shape.value_or(out.shape)))
            act = _rp(act, shape=ash, layout="ND", transposed=False)
            wt, out = _rp(wt, shape=view_shape("weight", wt.shape), layout="ND", transposed=tb), _rp(out, shape=osh, layout="ND")
        case _ if not g and len(act.shape) > _R3 and not act.transposed and act.shape[-1] == ek:
            act = _rp(act, shape=(prod(act.shape[:-1]), ek), layout="ND")
            if len(out.shape) > _R2 and prod(out.shape[:-1]) == act.shape[0]:
                out = _rp(out, shape=(act.shape[0], out.shape[-1]), layout="ND")
        case _ if not g and not act.transposed and ek and (len(act.shape) == 1 or (len(act.shape) >= _R3 and act.shape[-1] != ek)):
            rows, rem = divmod(prod(act.shape), ek)
            lead = {prod(act.shape[:ax]) for ax in range(len(act.shape))} | ({m} if h_mnk else set())
            if not rem and rows in lead:
                act, wn = _rp(act, shape=(rows, ek), layout="ND"), wt.shape[-_R2 if tb else -1]
                if len(out.shape) != _R2 and prod(out.shape) == rows * wn:
                    out = _rp(out, shape=(rows, wn), layout="ND")
        case _ if h_mnk:
            exp = (k, m) if act.transposed else (m, k)
            fac = _KDA_SLICE.get(_b.domain_id_text(mx.quant_category))
            pkd = fac is not None and any(p.port.value == fac and (p.rows.stop - p.rows.start, p.columns.stop - p.columns.start) == exp
                for d in _t.node_deps(node) if d in by_id for p in by_id[d].ports.packed_projection_slices)
            zp = g and bool(mx.zero_expert_num.value_or(0)) and len(act.shape) == _R2 and act.shape[1] == k and 0 < m <= act.shape[0] and out.shape[0] == m
            if pkd or zp or (not g and prod(act.shape) == prod(exp)):
                act = _rp(act, shape=exp, layout="ND" if act.layout == "TND" else act.layout)
                if node.semantic_kind in {"gemm", "matmul", "quant_matmul"} and len(out.shape) == _R2 and out.shape[0] != m and out.shape[1] == n:
                    out = _rp(out, shape=(m, out.shape[1]), layout="ND" if out.layout == "TND" else out.layout)
    if g and (cap := mx.matrix_input_capacity_shape).present:
        act, out = _rp(act, shape=cap.value), _rp(out, shape=mx.matrix_output_capacity_shape.value_or(out.shape))
    if not g and q.linear_method.text_or("") in {"w4a16", "w8a16"}:
        wt = _rp(wt, group_shape=q.weight_block.value_or(())[-1:])
    return (act, wt, *aux), (out,), bat


@dataclass(frozen=True, slots=True)
class ProducerPortResolution:
    query: _t.PortSig
    key: _t.PortSig
    value: _t.PortSig
    producer_deps: tuple[str, ...]
    query_scale_shape: _t.Shape
    key_scale_shape: _t.Shape
    warnings: tuple[str, ...]


def _prod_dtype(p: Node, role: str) -> str:
    pref, kv = LookupResult.find(_ROLE_PORTS, role).value_or(("y", "output")), _ROLE_KV.get(role)
    raw = (
        next((o.dtype.value.value for o in p.ports.tensor_outputs if o.port.value in pref and o.dtype.present), "")
        or next((pl.dtype.value for pl in p.ports.kv_ports if pl.port.value == kv), "")
        or next((s.dtype.value for s in p.logical_outputs if s.name in pref), "")
        or _st(p.quant.output_dtype) or (_st(p.quant.kv_cache_dtype) if kv is not None else "")
    )
    return _ad(raw) if raw else _ndt(p)


def _prod_layout(p: Node, role: str, fb: OperandLayout) -> OperandLayout:
    pref, ol, al = LookupResult.find(_ROLE_PORTS, role).value_or(("y", "output")), p.ports.output_layout, p.execution.attention.kv_layout
    fmt = (
        next((o.layout.value.format for o in p.ports.tensor_outputs if o.port.value in pref and o.layout.present and o.layout.value.format), "")
        or (ol.value.format if ol.present else "") or (al.value if role in _ROLE_KV and al.present else "")
    )
    return _t.declared_abi_layout(fmt) if fmt else fb


def _prod_scale_sh(p: Node) -> _t.Shape:
    e8 = _b.DTypeCode.FP8_E8M0
    return (next((o.shape.value for o in p.ports.tensor_outputs if (o.port.value in _SC_ROLES or o.dtype == Slot.of(e8)) and o.shape.present), ())
        or next((s.shape for s in p.logical_outputs if s.name in _SC_ROLES or s.dtype == e8), ()) or p.quant.scale_shape.value_or(()))


def _dt_warn(role: str, pdt: str, ddt: str) -> str:
    np, nd = (_ad(pdt), _ad(ddt)) if pdt and ddt else ("", "")
    return "" if not np or np == nd or (np in _MX_EQ and nd in _MX_EQ) else f"dtype_source_conflict:{role}:producer={np}:declared={nd}"


def _find_p(dn: tuple[Node, ...], bnd: Mapping[str, Node], role: str, nm: str, *, kv: bool = False, skip: Node | None = None) -> Node | None:
    hit = bnd.get(role) or next((d for d in dn if any(p.producer_port.present and p.producer_port.value.value == nm for p in d.ports.tensor_inputs)
         or (any(p.port.value == nm for p in d.ports.kv_ports) if kv else d.semantic_kind == "rotary")),
        None,)
    return hit or (next((d for d in dn if d.semantic_kind in _KV_FAMS and d is not skip), skip) if kv else None)


def resolve_qkv_producer_ports(node: Node, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById | None = None) -> ProducerPortResolution:
    del outs
    q, k, v = ins[:_R3]
    deps = _t.node_deps(node)
    bnd = {r: by_id[t.producer.value.value] for t in reversed(node.ports.tensor_inputs)
        if by_id is not None and t.producer.present and (r := _IN_ROLE.get(t.port.value)) is not None and t.producer.value.value in by_id}
    dn = tuple(by_id[d] for d in deps if d in by_id) if by_id is not None else ()
    qp = _find_p(dn, bnd, "q", "query") if by_id is not None else None
    kp = _find_p(dn, bnd, "k", "key", kv=True) if by_id is not None else None
    vp = _find_p(dn, bnd, "v", "value", kv=True, skip=kp) if by_id is not None else None
    qd, kvd = _st(node.quant.query_dtype), _st(node.quant.kv_cache_dtype)
    ps, ws = list[_t.PortSig](), list[str]()
    for p, pn, role, lbl, decl in ((q, qp, "q", "query", qd), (k, kp, "k", "key", kvd), (v, vp, "v", "value", kvd)):
        if pn is not None:
            dt = _prod_dtype(pn, role)
            ws.extend((w,) if (w := _dt_warn(lbl, dt, decl)) else ())
            p = _rp(p, dtype=dt, layout=_prod_layout(pn, role, p.layout))
        ps.append(p)
    rq, rk, rv = ps
    ws.extend((f"dtype_source_conflict:kv_pair:key={rk.dtype}:value={rv.dtype}",) if rk.dtype != rv.dtype else ())
    return ProducerPortResolution(rq, rk, rv, deps, _prod_scale_sh(qp) if qp is not None else (), _prod_scale_sh(kp) if kp is not None else (), _t.dedupe_str(ws),)


def qfa_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById | None = None) -> _t.PortPair:
    if len(ins) < _R3:
        return ins, outs
    res = resolve_qkv_producer_ports(node, ins, outs, by_id) if by_id is not None else None
    q, k, v = (res.query, res.key, res.value) if res is not None else ins[:_R3]
    if len(q.shape) != _R3:
        return ins, outs
    rows, h, w = q.shape
    geo, at = _un(_t.attention_geometry(node)), node.execution.attention
    kv_h = geo.num_kv_heads if geo else at.kv_heads.value_or(k.shape[-_R2] if len(k.shape) >= _R3 else 0)
    if not kv_h or k.dtype != v.dtype or k.dtype not in _QFA_FP8:
        return ins, outs
    pg = max(1, at.page_size.value_or(0) or at.kv_block_size.value_or(0) or _QFA_PG)
    lens = ((geo.sequences if geo else tuple((s.query, s.context) for s in at.sequences)) or tuple((rq, rq + rh) for rq, rh in _t.request_shapes(node))
        or ((rows, _t.typed_attention_geometry_tuple(node)[1]),))
    pages = tuple(_cd(kv, pg) for _, kv in lens)
    blks, max_q, vw = sum(pages), max(rq for rq, _ in lens), outs[0].shape[-1]
    sc_lay, q_sc = qfa_query_scale(rows, h, kv_h, w, max_q)
    use_r = res is not None and len(res.query_scale_shape) >= _R2 and res.query_scale_shape[-1] == _QFA_PAIR
    sc_g, sc_p = res.query_scale_shape[-_R2:] if (use_r and res is not None) else q_sc[-_R2:]
    q_sc, kg = ((*q_sc[:-_R2], sc_g, sc_p) if use_r else q_sc), _cd(w, _QFA_GRP)
    k_sh, v_sh = (blks, kv_h, kg, pg, _QFA_GRP), (blks, kv_h, _cd(vw, _QFA_GRP), pg, _QFA_GRP)
    k_sc = (blks, kv_h, _cd(pg, _QFA_FRAG), _cd(kg, _QFA_PAIR), _QFA_FRAG, sc_p)
    v_sc = (blks, kv_h, _cd(vw, _QFA_FRAG), _cd(pg, _QFA_GRP * sc_p), _QFA_FRAG, sc_p)
    scs = tuple(_nq(r, "fp8_e8m0", sh, lay) for r, sh, lay in (("q_descale", q_sc, sc_lay), ("k_descale", k_sc, "PA_NZ"), ("v_descale", v_sc, "PA_NZ")))
    pl = tuple(
        _rp(p, dtype=k.dtype, shape=sh, layout=_t.declared_abi_layout(ly), quant_mode="mx_fp8", group_shape=(_QFA_GRP,), scale_dtype=sc.dtype, scale_shape=sc.shape)
        for p, sh, ly, sc in zip((q, k, v), (q.shape, k_sh, v_sh), ("TND", "PA_NZ", "PA_NZ"), scs, strict=True)
    )
    return (*pl, *scs, _nq("block_table", "int32", (len(lens), max(pages)))), (_rp(outs[0], role="attn_out", layout="TND"),)


def attention_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById | None = None) -> _t.PortPair:
    at, dt, pt, q = node.execution.attention, _ndt(node), node.ports, node.quant
    vw, geo, sh = at.attention_tensor_view.value_or(_t.EMPTY_VIEW), _un(_t.attention_geometry(node)), _nsh(node)
    match True:
        case _ if vw.query.present and vw.key.present and vw.value.present:
            ins = tuple(_tp(t, r, dt) for r, t in (("q", vw.query.value), ("k", vw.key.value), ("v", vw.value.value)))
            if by_id is not None and len(ins) == _R3:
                res = resolve_qkv_producer_ports(node, ins, outs, by_id)
                ins = (res.query, res.key, res.value)
            if vw.output.present:
                return ins, (_tp(vw.output.value, "out", outs[0].dtype), *outs[1:])
        case _ if (_kr(node).mla_attention_mode.text_or("") == "unabsorbed_prefill" or at.unabsorbed_mla_prefill.value_or(False)) and (
            len(sh) == _t.RANK_5 or bool(pt.tensor_inputs) or at.v_head_dim.present):
            r, kv_r, h, kw, vwd = _t.typed_attention_geometry_tuple(node)
            ins = _apl((("q", dt, (r, h, kw)), ("k", dt, (kv_r, h, kw)), ("v", dt, (kv_r, h, vwd))))
            outs = (_rp(outs[0], shape=(r, h, vwd)), *outs[1:])
        case _ if vw.query.present and vw.key.present and not vw.value.present and not at.attention_contract.present:
            qp, key = _tp(vw.query.value, "q", dt), _tp(vw.key.value, "k", _st(q.kv_cache_dtype, dt))
            out = _tp(vw.output.value, "out", outs[0].dtype) if vw.output.present else _rp(outs[0], role="out")
            ki = _t.typed_input_port_shape(node, frozenset({"k", "key"}))
            kv_r = ((sum(ln for _, ln in geo.sequences) if geo else 0) or sum(s.context for s in at.sequences)
                or at.context_rows.value_or(0) or (ki[0] if ki else 0) or (sh[1] if len(sh) >= _t.RANK_4 else 0))
            if len(key.shape) == _R2 and kv_r:
                key = _rp(key, shape=(kv_r, *key.shape))
            return (qp, key, _rp(key, role="v", shape=(*key.shape[:-1], out.shape[-1]))), (out, *outs[1:])
        case _ if (node.semantic_kind not in _t.MLA_FAMILIES and not _kr(node).paired_float_sfa.value_or(False)
            and not (geo and geo.mla.present) and (len(sh) == _t.RANK_4 or bool(pt.tensor_inputs) or (at.heads.present and at.head_dim.present))):
            r, kv_r, h, w, t_vw = _t.typed_attention_geometry_tuple(node)
            match geo:
                case None:
                    w, h = at.head_dim.value_or(w), at.heads.value_or(h)
                    kv_h = pt.kv_ports[0].heads if pt.kv_ports else h
                    vwd = at.v_head_dim.value_or(outs[0].shape[-1] if outs and outs[0].shape else t_vw)
                case _:
                    w, h, kv_h, vwd = at.head_dim.value_or(geo.head_dim), at.heads.value_or(geo.num_q_heads), geo.num_kv_heads, at.v_head_dim.value_or(geo.v_head_dim)
            q_sh = vw.query.value.shape.value_or((r, h, w)) if vw.query.present else (r, h, w)
            if not all((kv_h, w, vwd, kv_r)):
                return ins, outs
            qry = next((p for p in ins if prod(p.shape) == prod(q_sh)), None)
            pkd = next((p for p in ins if p is not qry and len(p.shape) == _R2 and p.shape[-1] == kv_h * (w + vwd)), None)
            q_dt = _st(q.query_dtype, geo.query_dtype if geo else (qry.dtype if qry else dt))
            kv_dt = _st(q.kv_cache_dtype, geo.kv_dtype if geo else (pkd.dtype if pkd else ""))
            if not q_dt or not kv_dt:
                return ins, outs
            ekv = pkd.shape[0] if pkd else kv_r
            ins = (
                port("q", q_dt, q_sh),
                _tp(vw.key.value, "k", kv_dt) if vw.key.present else port("k", kv_dt, (ekv, kv_h, w)),
                _tp(vw.value.value, "v", kv_dt) if vw.value.present else port("v", kv_dt, (ekv, kv_h, vwd)),
            )
            if by_id is not None:
                res = resolve_qkv_producer_ports(node, ins, outs, by_id)
                ins = (res.query, res.key, res.value)
        case _:
            return ins, outs
    return ins, (_rp(outs[0], role="out", layout="ND"), *outs[1:])


def rotary_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts, kind: str) -> _t.PortPair:
    out, at = outs[0], node.execution.attention
    pr = _t.rotary_params(node, kind, 1, out.shape[-1] if out.shape else 0)
    if pr.partial_inplace:
        x = _rp(ins[0], role="x", layout="ND", quant_mode="dense")
        csh = (x.shape[0], *((1,) * (len(x.shape) - _R2)), pr.rotary_dim)
        return (x, port("cos", pr.coefficient_dtype, csh), port("sin", pr.coefficient_dtype, csh)), (_rp(x, quant_mode="none"), *outs[1:])
    sh = at.prefill_rotary_shape.value_or(()) or out.shape
    w = at.rotary_dim.value_or(pr.rotary_dim if at.rope_parameters.present else 0)
    if len(sh) == 1:
        r = next((p.shape[0] for p in ins if len(p.shape) >= _R2), 0)
        w = w or (sh[0] // r if r and sh[0] % r == 0 else 0)
        if not w or sh[0] % w:
            return ins, outs
        sh = (sh[0] // w, w)
    elif _R2 <= len(sh) <= _t.RANK_4:
        sh = (*sh[:-1], w or sh[-1])
    else:
        return ins, outs
    csh = (sh[0], *((1,) * (len(sh) - _R2)), sh[-1])
    x = port("x", out.dtype, sh)
    return (x, port("r1", out.dtype, csh), port("r2", out.dtype, csh)), (_rp(x, role="y", quant_mode="none"),)


def norm_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts) -> _t.PortPair:
    add = node.semantic_kind == "add_rmsnorm"
    rls, wr, out = (("x1", "x2") if add else ("self",)), {"gamma", "weight"}, outs[0]
    acts, sh, pw = tuple(p for p in ins if p.role not in wr), out.shape, node.execution.pointwise
    if not sh or pw.norm_weight_offset.value_or(0.0) or (pw.hc_mult.value_or(0) and pw.hidden_size.value_or(0)):
        return ins, outs
    if not add and len(acts) > 1 and node.quant.norm_weight_dtype.present and pw.reduction_width.present:
        acts = acts[:1]
    slc = pw.reduction_width.present or bool(node.ports.affine_realizations)

    def _ok(p: _t.PortSig) -> bool:
        sr = len(p.shape) >= _R2 and p.shape[0] == sh[0]
        return bool(p.shape) and p.dtype == out.dtype and (prod(p.shape) == prod(sh) or (not add and sr and (
                (slc and prod(p.shape[1:]) >= prod(sh[1:])) or (len(p.shape) == _R3 and len(sh) == _R2 and p.shape[-1] == sh[-1]))))

    if len(acts) != len(rls) or not all(_ok(p) for p in acts):
        return ins, outs
    ops = tuple(port(r, p.dtype, sh) for r, p in zip(rls, acts, strict=True))
    gm = next((p for p in ins if p.role in wr), None)
    gdt = _st(node.quant.norm_parameter_dtype) or _st(node.quant.norm_weight_dtype) or out.dtype
    gm = port("gamma", gdt, (sh[-1],)) if gm is None else _rd(gm, "gamma")
    res: AbiPorts = (_rp(out, role="y", layout="ND"), port("rstd", "fp32", (*sh[:-1], 1)))
    if add:
        res = (*res, _rp(next((p for p in outs if p.role == "residual"), out), role="x_out", shape=sh, layout="ND"))
    return (*ops, gm), res


def cache_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById | None = None) -> _t.PortPair:
    ex = node.execution
    qs, at = ex.memory.cache_source_residency.present, ex.attention
    roles = tuple(p.role for p in ins)
    match roles:
        case (_, "key_cache", "slot_mapping") if at.cache_kind.text_or("") in {"index_store", "index_scale_store"}:
            payload, cache, slots = ins
            if slots.shape == (payload.shape[0],):
                cache = _rp(cache, shape=(prod(cache.shape[:-1]), cache.shape[-1]), layout="ND")
                slots = _rp(slots, layout="ND", shape=(payload.shape[0], 1))
            elif slots.shape == (payload.shape[0], 2) and slots.dtype == "int32":
                cache = _rp(cache, shape=(*cache.shape[:2], prod(cache.shape[2:])), layout="ND")
                slots = _rp(slots, layout="ND")
            else:
                raise _ME(f"index_scatter_invalid_slot_geometry:{node.op_id}")
            return (cache, slots, _rp(payload, role="updates", layout="ND")), (cache,)
        case _ if at.packed_cache.present and at.kv_plane_count == Slot.of(1):
            payload, cache, slots = ins
            cache = _rp(cache, shape=(prod(cache.shape[:-1]), cache.shape[-1]))
            return (cache, _rp(slots, shape=(*slots.shape, 1)), payload), (cache,)
        case ("key", "value", "key_cache", "value_cache", "slot_mapping"):
            k, v, kc, vc, sl = ins
            if qs:
                k, v = _rp(k, dtype=kc.dtype), _rp(v, dtype=vc.dtype)
            return (k, v, kc, vc, sl), (kc, vc)
        case (*payload_roles, "key_cache" | "value_cache", "slot_mapping") if payload_roles:
            ins = ins[:-_R2]
    nk = _st(ex.lowering.native_kind)
    if len(ins) == 1 and (nk in {_t.FOLD_INDEXER_CACHE_SYMBOL, _t.SCATTER_CACHE_NATIVE_KIND, "ScatterPaCache"} or _st(ex.lowering.semantic_family) == "scatter_pa_kv_cache"):
        return (_rd(ins[0], "key"),), (_rp(outs[0], role="key_cache"), *outs[1:])
    if (node.semantic_kind in _CACHE_KINDS and len(ins) == len(outs) == 1
        and ins[0].role == "key" and outs[0].dtype in {"int8", "fp8_e4m3fn"} and ins[0].dtype in {"bf16", "fp16"}
    ):
        return (_rp(ins[0], role="key", dtype=outs[0].dtype),), outs
    pls = node.ports.kv_ports
    if (node.semantic_kind in _CACHE_KINDS and len(pls) == len(outs) == 1
        and ins and ins[0].dtype == "fp8_e4m3fn" and _ad(pls[0].dtype.value) == "fp8_e4m3fn"
        and (len(ins) == 1 or (len(ins) == _R2 and ins[1].dtype == "fp8_e8m0"))
    ):
        kp, cf = pls[0], _un(at.cache_format)
        grp = cf.group_size.value_or(_QFA_GRP) if cf is not None and cf.group_size.value_or(0) > 0 else _QFA_GRP
        sc = ins[1] if len(ins) == _R2 else port("scale", "fp8_e8m0", (*ins[0].shape[:-1], _cd(ins[0].shape[-1], grp)) if ins[0].shape else (1,))
        return (_rp(ins[0], role=kp.port.value), sc), (_rp(outs[0], role=f"{kp.port.value}_cache", dtype="fp8_e4m3fn"),)
    if len(ins) == _R3 and node.semantic_kind in _CACHE_KINDS and len(pls) == _R2:
        ns = tuple(p for p in ins if p.dtype != "fp8_e8m0" and p.role not in _SC_ROLES)
        ins = ns if len(ns) == _R2 else ins
    if len(ins) != _R2 or (node.semantic_kind not in _CACHE_KINDS and not (node.semantic_kind == "kv_compress" and pls)):
        return ins, outs
    ops: AbiPorts = (_rd(ins[0], "key"), _rd(ins[1], "value"))
    deps = _t.node_deps(node) if by_id is not None else ()
    if by_id is not None and len(deps) >= _R2 and deps[0] in by_id and deps[1] in by_id:
        ops = (_rp(ops[0], dtype=_prod_dtype(by_id[deps[0]], "k")), _rp(ops[1], dtype=_prod_dtype(by_id[deps[1]], "v")))
    if len(pls) == _R2:
        k, comb, vw = ops[0], ops[1], pls[1].heads * pls[1].width
        if len(comb.shape) == _R2 and comb.shape == (k.shape[0], k.shape[-1] + vw):
            ops = (k, _rp(comb, shape=(comb.shape[0], vw)))
        if len(outs) == 1:
            o0 = outs[0]
            outs = tuple(_rp(o0, role=f"{pl.port.value}_cache", dtype=_ad(pl.dtype.value), shape=(*o0.shape[:-_R2], pl.heads, pl.width)) for pl in pls)
    if qs and len(ops) == len(outs) and all(s.dtype in {"bf16", "fp16"} and t.dtype in {"int8", "fp8_e4m3fn"} for s, t in zip(ops, outs, strict=True)):
        ops = tuple(_rp(s, dtype=t.dtype) for s, t in zip(ops, outs, strict=True))
    return ops, outs


def _hc_pre(_id: str, ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts, _r: str) -> _HcRes:
    sp = ex.kernels.value.hyper_connection.value
    return (
        _HC_PRE, "mhc_pre", (_rp(ins[0], shape=(sp.tokens, sp.mhc.value.hc_mult, sp.hidden_size)), *ins[1:]),
        tuple(_rp(p, role=r) for p, r in zip(outs, ("y", "post", "comb_frag"), strict=True)), (),
    )


def _hc_post(_id: str, ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts, role: str) -> _HcRes:
    if len(ins) == _t.RANK_4:
        x, res, post, comb = ins
        r, br, h = *post.shape, ex.pointwise.hidden_size.value
        ins = (_rp(x, shape=(r, h)), _rp(res, shape=(r, br, h)), post, comb)
    sym, out_r = _HC_POST_META[role]
    return sym, "mhc_post", ins, (_rp(outs[0], role=out_r, shape=ins[1].shape),), ()


def _hc_text_gated(op_id: str, ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts, _r: str) -> _HcRes:
    sp = ex.kernels.value.hyper_connection.value
    txt, (x, dn, up, *opt), r = sp.text_gated.value, ins, outs[0].shape[0]
    exp = tuple(k for k, on in (("w_gate", txt.has_gate), ("gamma", txt.has_gamma)) if on)
    if tuple(p.role for p in opt) != exp or len(outs) != 1 + txt.has_gate:
        raise _ME(f"text_gated_residual_optional_ports:{op_id}")
    if txt.has_gate and (opt[0].shape != (txt.hc_mult, txt.d_dim) or opt[0].dtype != x.dtype or outs[1].shape != (r, txt.hc_mult) or outs[1].dtype != x.dtype):
        raise _ME(f"text_gated_residual_injection_signature:{op_id}")
    if txt.has_gamma and (opt[-1].shape != (txt.d_dim,) or opt[-1].dtype != "fp32"):
        raise _ME(f"text_gated_residual_gamma_signature:{op_id}")
    return (
        _cs.TextGatedResidual, "text_gated_residual", (_rp(x, shape=(1, r, txt.d_dim)), dn, up),
        (_rp(outs[0], role="mixed", shape=(1, r, sp.hidden_size)),), (("channels", float(txt.hc_mult)), ("eps", ex.pointwise.norm_eps.value)),
    )


def _hc_combine_norm(_id: str, _ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts, _r: str) -> _HcRes:
    nm, comb = outs
    return _pp.HC_COMBINE_NORM, "hc_combine_norm", ins, (comb, _rp(nm, role="normalized")), ()


def _hc_final(op_id: str, ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts, _r: str) -> _HcRes:
    if len(ins) == _R3:
        res, blk, inj = ins
        if inj.role != "injection" or inj.shape != (outs[0].shape[0], ex.pointwise.hc_mult.value):
            raise _ME(f"hc_final_injection_signature:{op_id}")
        ins = (res, blk) if inj.dtype == res.dtype else ins
    return _pp.HC_COMBINE_FINAL, "hc_post_mix", ins, outs, ()


_HC_H: Final[Mapping[str, Callable[[str, _ox.OpExecutionContract, AbiPorts, AbiPorts, str], _HcRes]]] = _MP({
    "pre_fused": _hc_pre, "post_fused": _hc_post, "post_mix": _hc_post,
    "text_gated_residual": _hc_text_gated, "combine_norm": _hc_combine_norm, "final_collapse_mix": _hc_final,
})


def hc_native_abi_ports(op_id: str, ex: _ox.OpExecutionContract, ins: AbiPorts, outs: AbiPorts) -> _HcRes:
    ins, role = tuple(_rp(p, layout="ND", quant_mode="dense") for p in ins), ex.pointwise.hc_role.text_or("")
    if (fn := _HC_H.get(role)) is not None:
        return fn(op_id, ex, ins, outs, role)
    return _pp.HC_COMBINE, "hc_combine", ins, outs, ()


def gdn_verify_abi_ports(call: _ls.RecurrentKernelSpec) -> AbiPorts:
    g, t, b = call.gdn.value, sum(call.lengths), len(call.lengths)
    return (
        *_apl((("q", call.dtype, (t, g.hq, g.dk)), ("k", call.dtype, (t, g.hk, g.dk)),
               ("v", call.dtype, (t, g.hv, g.dv)), ("state", call.state_dtype, (b, g.hv, g.dv, g.dk)))),
        _nq("query_start_loc", "int32", (b + 1,)),
    )


def routing_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts) -> tuple[str, str, AbiPorts, AbiPorts]:
    if _t.is_moe_receive_reorder(node):
        if len(ins) == len(outs) == _R2:
            return (_cs.MoeTokenPermute, "moe_token_permute", (_rd(ins[0], "x"), _rd(ins[1], "idx", qm="none")),
                    (_rp(outs[0], role="permute_tokens"), _rp(outs[1], role="sorted_indices")))
        if len(ins) == len(outs) == _R3:
            dst = port("self", outs[0].dtype, outs[0].shape)
            return _cs.InplaceCopy, "tensor_copy", (dst, port("src", ins[0].dtype, ins[0].shape)), (dst,)
    if _t.is_moe_combine_unorder(node) and len(ins) == _R2:
        return _cs.GatherV2, "gather", (_rd(ins[0], "self"), _rd(ins[1], "indices")), (_rp(outs[0], role="out"),)
    pl = next((p for p in ins if p.role not in _t.ROUTING_SIDE_ROLES and p.role != "scale"), None)
    if _t.is_route_unpack_op(node):
        idx = next((p for p in ins if p.role == "inverse_indices"), None)
        if pl is not None and idx is not None:
            ins, outs = (_rd(pl, "x"), _rd(idx, "idx", qm="none"), *(_rd(p, "probs") for p in ins if p.role == "weights")), (_rp(outs[0], role="y"),)
        return _cs.MoeTokenUnpermute, "moe_token_unpermute", ins, outs
    idx = next((p for p in ins if p.role == "expert_idx"), None)
    if pl is not None and idx is not None:
        ins = (_rd(pl, "x"), _rd(idx, "expert_idx"), *(_rd(p, "scale") for p in ins if p.role == "scale"))
    return _cs.MoeInitRoutingV3, "moe_init_routing_v3", ins, outs


def mqsmla_abi_ports(node: Node) -> tuple[str, str, AbiPorts, AbiPorts]:
    at = node.execution.attention
    c = at.attention_contract.value
    g, pg = c.geometry, _un(c.geometry.paged)
    qt, h, hd, b = max(1, g.query_tokens), max(1, g.num_q_heads), g.head_dim, max(1, g.batch_size)
    psz, topk, cr = ((max(1, pg.page_size), pg.selected_tokens.value_or(0), pg.cmp_ratio)
        if pg is not None else (max(1, at.page_size.value_or(_MQ_PG)), at.sel_topk.value_or(0), at.compress_ratio.value_or(0)))
    pgs = max(1, (max((q + k for q, k in g.sequences), default=psz) + psz - 1) // psz)
    if c.abi.value == MQSMLA_DSL_ABI:
        aid, mot = MQSMLA_DSL_ABI, "mixed_quant_sparse_flash_mla_dsl"
        ori = _mk("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (pgs, psz, 1, _MQ_FP8_B), "per_group_fp8", (_MQ_FP8_G,), "bf16", ())
        ckv = _mk("cmp_kv", "fp4_e2m1", "PA_BBND", False, (pgs, psz, 1, _MQ_FP4_B), "per_group_fp4", (_MQ_FP4_G,), "bf16", ())
    else:
        aid, mot = _cs.MixedQuantSparseFlashMla, "mixed_quant_sparse_flash_mla"
        pb, pm, ps = (_K5, "packed_kv_584", "fp8_e8m0") if c.quant_mode.value_or(_MQ_Q_FP8) == _MQ_Q_MX8 else (_K3, "packed_kv_608", "bf16")
        ori = _mk("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (pgs, psz, 1, pb), pm, (_MQ_PK_G,), ps, ())
        ckv = _rp(ori, role="cmp_kv")
    bt, cuq, sqo = _nq("ori_block_table", "int32", (b, pgs)), _nq("cu_seqlens_q", "int32", (b + 1,)), _nq("seqused_ori_kv", "int32", (b,))
    snk, mt = port("sinks", "fp32", (h,)), _nq("metadata", "int32", (_MQ_META,))
    tail: AbiPorts = (
        (ckv, *((_nq("cmp_sparse_indices", "int32", (qt, 1, topk)),) if topk > 0 else ()),
         bt, _nq("cmp_block_table", "int32", (b, pgs)), cuq, sqo, _nq("seqused_cmp_kv", "int32", (b,)), snk, mt)
        if cr > 0 else (bt, cuq, sqo, snk, mt))
    return aid, mot, (port("q", "bf16", (qt, h, hd)), ori, *tail), (port("attn_out", "bf16", (qt, h, hd)),)


def kv_compress_abi_ports(node: Node, hw: _t.HwEnv, graph: _t.Graph, src: _t.PortSig) -> _t.PortPair:
    ex, sh, dt = node.execution, _nsh(node), _ndt(node)
    r, ca = sh[0], graph.checkpoint_quant.cache_state_abi
    blk = ex.attention.kv_block_size.value_or(0) or ca.kv_block_size_tokens
    blks = _kr(node).num_blocks.value_or(0) or max(1, (max(r, graph.context_tokens) + blk - 1) // blk)
    kv_h, nk = (node.ports.kv_ports[0].heads if node.ports.kv_ports else 1), _st(ex.lowering.native_kind)
    r2d = len(src.shape) == _R2 or (len(src.shape) == _R3 and src.shape[1] == 1)
    if nk in SCATTER_ND_ALL_KINDS:
        w = src.shape[-1] if r2d else int(ex.memory.cache_row_bytes.value_or(0) // dtype_bytes(dt))
        dst = port("var", dt, (blks, blk, kv_h, w))
        return (dst, port("indices", "int64" if nk in _SC_STD else "int32", (r, _R2)), port("updates", dt, (r, w))), (dst,)
    if (
        node.semantic_kind in _CACHE_KINDS | {"kv_compress_epilog"}
        and not node.ports.kv_ports and not ex.attention.direct_cache_write.value_or(False) and src.dtype == dt == "bf16"
    ):
        w = int(ex.memory.cache_row_bytes.value_or(0) // dtype_bytes(dt))
        return (port("key", "bf16", (r, w)),), (port("key_cache", "bf16", (blks, blk, kv_h, w)),)
    rb = _t.declared_cache_row_bytes(node)
    w = (src.shape[-1] if r2d else prod(src.shape[1:]) if len(src.shape) > _R2
        else int(rb // dtype_bytes(src.dtype)) if rb else ceil(prod(src.shape) / r) if src.shape and r else max(1, prod(sh[1:])))
    r_b = max(_K5 if hw.soc_arch == "A5" else _K3, int(ex.memory.cache_row_bytes.value_or(0)))
    dst = _nq("cache", "uint8", (blks, blk, kv_h, r_b))
    return (dst, port("x", src.dtype, (r, w)), _nq("slot_mapping", "int32", (r,))), (dst,)


def mla_prolog_abi_ports(node: Node, geom: _ls.AttentionKernelSpec) -> _t.PortPair:
    pr, at, q, dt = geom.prolog.value, node.execution.attention, node.quant, _ndt(node)
    if (nat := _un(node.execution.lowering.native_call)) is not None and nat.inputs and nat.outputs:
        return tuple(_tp(t, t.port.value, dt) for t in nat.inputs), tuple(_tp(t, t.port.value, dt) for t in nat.outputs)
    toks, hid, h = geom.query_tokens, pr.hidden_size, at.prepared_heads.value_or(geom.num_q_heads)
    qr, lr, np_, rp_ = pr.q_lora_rank, pr.kv_lora_rank, pr.qk_nope_head_dim, pr.qk_rope_head_dim
    w_dt, nm, ca = _st(q.weight_dtype, dt), _st(q.norm_parameter_dtype, "bf16"), _st(q.kv_cache_dtype, "bf16")

    def proj(role: str, pdt: str, sh: _t.Shape, lay: str = "ND") -> _t.PortSig:
        p = port(role, pdt, sh, lay)
        if p.dtype == "fp8_e4m3fn":
            r, c = sh if role == "token_x" else sh[::-1]
            g = _t.MX_SCALE_DEFAULT_GROUP
            return _rp(p, quant_mode="mx_fp8", group_shape=(g,), scale_dtype="fp8_e8m0", scale_shape=(r, (c + _MX_RND) // g))
        if p.dtype == "int8":
            m, ss = ("per_token_int8", (toks, 1)) if role == "token_x" else ("per_channel_int8", (1, sh[-1]))
            return _rp(p, quant_mode=m, scale_dtype="fp32", scale_shape=ss)
        return p

    pkd = pr.cache_mode == "packed_latent" and _ad(ca) == "fp8_e4m3fn"
    rw = lr + int(rp_ * dtype_bytes("bf16") + ceil(lr / C8_MLA_SCALE_GROUP) * dtype_bytes(C8_MLA_SCALE_DTYPE))
    kvr = _apl((("kv_cache_ref", ca, (toks, 1, rw)), ("kr_cache_ref", "bf16", (0,))) if pkd else (("kv_cache_ref", ca, (toks, 1, lr)), ("kr_cache_ref", ca, (toks, 1, rp_))))
    ins: AbiPorts = (
        proj("token_x", geom.query_dtype, (toks, hid)), proj("weight_dq", w_dt, (hid, qr), "FRACTAL_NZ"),
        proj("weight_uq_qr", w_dt, (qr, h * (np_ + rp_)), "FRACTAL_NZ"), port("weight_uk", "bf16", (h, np_, lr)),
        proj("weight_dkv_kr", w_dt, (hid, lr + rp_), "FRACTAL_NZ"),
        *_apl((("rmsnorm_gamma_cq", nm, (qr,)), ("rmsnorm_gamma_ckv", nm, (lr,)))),
        *(_apl((("rope_sin", nm, (toks, rp_)), ("rope_cos", nm, (toks, rp_)))) if pr.do_rope else ()), *kvr,
    )
    qn = _ad(_st(q.query_dtype, "bf16"))
    dq_dt, dq_sh = ("fp8_e8m0", (toks, (qr + _MX_RND) // _t.MX_SCALE_DEFAULT_GROUP)) if qn == "fp8_e4m3fn" else ("fp32", (toks, 1))
    return ins, _apl((
        ("query_out", nm, (toks, h, lr)), ("query_rope_out", nm, (toks, h, rp_)),
        ("query_norm_out", qn, (toks, qr)), ("dequant_scale_q_norm_out", dq_dt, dq_sh),
    ))


def offload_abi_ports(node: Node) -> tuple[str, str, AbiPorts, AbiPorts]:
    decl, sh = _un(node.execution.memory.memfabric_call), _nsh(node)
    r = sh[0] if sh else 1
    ent, pl = (decl.entries.value_or(r) if decl else r), _t.offload_payload_bytes(node)
    if ent <= 0 or pl <= 0:
        raise _ME(f"cache_offload_descriptor_geometry_invalid:{node.op_id}")
    dst, sym = port("dst", "uint8", (pl,)), _st(node.execution.lowering.kernel)
    if sym == _ar._OFFLOAD_GATHER.symbol:
        return sym, "memfabric_entry_gather", _apl((("ids", "int64", (ent,)), ("dst", "uint8", (pl,)), ("count", "uint32", (1,)))), (dst,)
    if node.semantic_kind == "kv_offload_exchange":
        return _ar._OFFLOAD_EXCHANGE.symbol, "memfabric_kv_exchange", (port("metadata", "int64", (ent,)),), (dst,)
    if sym in _OFF_SP:
        aid = (_ar._OFFLOAD_SPARSE_KV if ent >= KV_COPY_MIN_ENTRIES else _ar._OFFLOAD_SPARSE_MOE).symbol
        sp = _apl((("src_ptrs", "uint64", (ent,)), ("dst_ptrs", "uint64", (ent,)), ("lengths", "uint32", (ent,)), ("count", "uint32", (1,))))
        return aid, "memfabric_sparse_copy", sp, (dst,)
    return _ar._SWAP_BLOCKS.symbol, "batch_block_transfer", _apl(tuple((k, "int64", (ent,)) for k in ("src_ptrs", "dst_ptrs", "sizes"))), (dst,)


def quant_indexer_v2_abi_ports(node: Node, graph: _t.Graph, ins: AbiPorts, outs: AbiPorts, by_id: _t.NodesById) -> AbiPorts:
    deps = _t.node_deps(node)
    if not deps or (src := by_id.get(deps[0])) is None:
        return ins
    q, w, k = ins[:QUANT_INDEXER_BASE_INPUTS]
    scs, ca = src.quant.scale_shape.value_or(()), graph.checkpoint_quant.cache_state_abi
    bt_ok = len(ins) == QUANT_INDEXER_BASE_INPUTS or (node.execution.attention.index_candidate_filter.value_or(False) and (cnd := by_id.get(deps[-1])) is not None
        and cnd.semantic_kind == "elementwise" and "candidate_lengths" in _t.node_output_names(cnd)
        and ins[-1].dtype == "int32" and len(ins[-1].shape) == _R2 and ins[-1].shape[0] == outs[0].shape[0]
    )
    if (
        bt_ok and (q.dtype, w.dtype, k.dtype) == ("int8", "fp16", "int8")
        and ca.index_scale_dtype == Slot.of(_b.DTypeCode.FP16) and src.quant.scale_format.text_or("") == "fp16"
        and q.shape and k.shape and scs == (*q.shape[:-1], 1)):
        return (
            _rp(q, role="q", quant_mode="per_token_int8", scale_dtype="fp16"),
            _rp(k, role="k", quant_mode="per_token_int8", scale_dtype="fp16"),
            _rd(w, "w"), port("q_descale", "fp16", q.shape[:-1]), port("k_descale", "fp16", k.shape[:-1]),
        )
    return ins


def kv_rmsnorm_rope_cache_abi_ports(ins: AbiPorts) -> tuple[str, str, AbiPorts, AbiPorts]:
    kv, gm, cos, sin, idx, rp_, lat = ins
    oi = (*(port(p.role, p.dtype, p.shape) for p in (kv, gm, cos, sin)),
        _rp(idx, quant_mode="none"), port(rp_.role, rp_.dtype, rp_.shape), port(lat.role, lat.dtype, lat.shape),
    )
    outs = (oi[-_R2], oi[-1], port("k_rope", rp_.dtype, cos.shape), port("c_kv", lat.dtype, (*cos.shape[:-1], lat.shape[-1])))
    return _cs.KvRmsNormRopeCacheV2, "kv_rmsnorm_rope_cache", oi, outs


def sparse_mla_prefill_abi_ports(node: Node, snap: _t.AbiSnap, graph: _t.Graph, ins: AbiPorts, outs: AbiPorts) -> tuple[str, str, AbiPorts, AbiPorts]:
    mkv, at = graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value, node.execution.attention
    if _kr(node).paired_float_sfa.value_or(False):
        std, od = _t.typed_output_storage_shape(node), _t.typed_output_port_shape(node) or (outs[0].shape if outs else ())
        if len(std) == _R3:
            r, h, lw = std
        else:
            ig = at.indexed_attention_geometry.value_or(_t.EMPTY_INDEX)
            r = ig.query_rows.value_or(0) or (od[0] if od else 0)
            h = ig.physical_heads.value_or(0) or at.heads.value_or(od[1] if len(od) >= _R3 else 0)
            lw = at.kv_lora_rank.value_or(od[-1] if len(od) >= _R3 else 0)
        kv_r, kv_dt = sum(q + h_ for q, h_ in _t.request_shapes(node)), mkv
    else:
        r, kv_r, h, _, lw = _t.typed_attention_geometry_tuple(node)
        kv_r, kv_dt = kv_r or sum(q + h_ for q, h_ in _t.request_shapes(node)), _st(node.quant.kv_cache_dtype, mkv)
    i32 = tuple(p for p in ins if p.dtype == "int32")
    idx = next((p for p in ins if p.role == "sparse_indices"), i32[0] if len(i32) == 1 else None)
    if idx is None:
        raise _ME(f"sparse_attention_indices_required:{node.op_id}")
    br, ksh = {p.role: p for p in ins}, (kv_r, 1, lw)
    r_in = (*_apl((
            ("query", _ndt(node), (r, h, lw)),
            ("key", kv_dt, br["key"].shape if "key" in br else ksh),
            ("value", kv_dt, br["value"].shape if "value" in br else ksh),
        )),
        _rd(idx, "sparse_indices", qm="none"),
    )
    r_out = (_rp(outs[0], role="attention_out"), *_apl((("softmax_max", "fp32", (r, h)), ("softmax_sum", "fp32", (r, h)))))
    syms = {e.symbol_or_kernel for e in snap.entries if e.graph_motif == "sparse_mla_attention" and e.symbol_or_kernel in snap.available_symbols}
    if len(syms) != 1:
        raise _ME("sparse_prefill_signature_unavailable")
    return next(iter(syms)), "sparse_mla_attention", r_in, r_out


def gdn_prepare_abi_ports(node: Node, ins: AbiPorts) -> AbiPorts:
    if vs := node.ports.source_views:
        return tuple(_tp(v, v.port.value, _ndt(node)) for v in vs)
    if len(ins) == _GDN_PREP_N:
        sh, ex = _nsh(node), node.execution
        t, h = sh[-_R2], ex.attention.heads.value_or(sh[-_R3])
        kh, dk, dv = _kr(node).key_heads.value_or(h), ex.recurrent.dk.value_or(0), ex.recurrent.dv.value_or(0)
        shs = ((1, t, kh, dk), (1, t, kh, dk), (1, t, h, dv), (1, t, h), (1, t, h))
        return tuple(_rp(p, role=r, shape=s) for p, r, s in zip(ins, ("q", "k", "v", "gate", "beta"), shs, strict=True))
    return ins


def gdn_packed_prefill_abi_ports(node: Node, graph: _t.Graph, _outs: AbiPorts) -> tuple[AbiPorts, AbiPorts, str]:
    kd = _kr(node)
    rec = _un(kd.recurrent)
    gdn = _un(rec.gdn) if rec else None
    t, h, dk, dv = _t.node_recurrent_dims(node)
    kh, sqs = kd.key_heads.value_or(gdn.hk if gdn else h), len(kd.lengths.value_or(rec.lengths if rec else ()))
    ssh, dt = (sqs, h, dv, dk), _ndt(node)
    sdt = _st(node.quant.state_dtype, rec.state_dtype if rec else graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype)
    ins = (
        *_apl((("query", dt, (t, kh, dk)), ("key", dt, (t, kh, dk)), ("value", dt, (t, h, dv)),
               ("beta", _st(node.quant.beta_dtype, "bf16"), (t, h)), ("initial_state", sdt, ssh))),
        _nq("actual_seq_lengths", "int32", (sqs,)),
    )
    return ins, _apl((("out", dt, (t, h, dv)), ("final_state", sdt, ssh))), "chunk_gdn"


def qsa_indexer_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts) -> _t.PortPair:
    q, k = ins
    sh, idx, at = _nsh(node), _un(_kr(node).sparse_indexer), node.execution.attention
    h, hd = (sh[1], sh[_R2]) if len(sh) == _R3 else ((idx.index_heads, idx.index_dim) if idx else (at.heads.value_or(0), at.head_dim.value_or(0)))
    r = q.shape[0]
    if prod(q.shape) != r * h * hd:
        return ins, outs
    osh = (r, at.sel_topk.value_or(0))
    return (
        (port("query", q.dtype, (r, h, hd)), _rp(k, role="key", layout="ND", quant_mode="dense"), port("weights", q.dtype, (r, h))),
        _apl((("sparse_indices", "int32", osh), ("sparse_values", "fp32", osh))),
    )


def gbsa_metadata_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts) -> _t.PortPair:
    call = _un(node.execution.lowering.metadata_call)
    match call:
        case None:
            r_in = ins
        case _ if len(ins[0].shape) == _R3 and (cnt := next((v for v in call.inputs if v.port.value == "select_num_idx"), None)) is not None:
            r_in = (_rd(ins[0], "sparse_block_idx", qm="none"), _rp(_tp(cnt, "sparse_block_count", "int32"), quant_mode="none"))
        case _ if bool(call.inputs):
            r_in = tuple(_rp(_tp(v, v.port.value, "int32"), quant_mode="none") for v in call.inputs)
        case _:
            r, tk = call.query_rows.value_or(ins[0].shape[0]), node.execution.attention.sel_topk.value_or(ins[0].shape[-1])
            h = node.ports.kv_ports[0].heads if node.ports.kv_ports else 1
            r_in = (_nq("sparse_block_idx", "int32", (r, tk)), _nq("sparse_block_count", "int32", (h, r)))
    return r_in, (_rp(outs[0], role="metadata"),)


def pool_key_indexer_abi_ports(node: Node, ins: AbiPorts, outs: AbiPorts) -> _t.PortPair:
    prep, sig = ins
    r, h, _ = prep.shape
    return (
        _rp(prep, role="query", dtype=_ad(_kr(node).score_dtype.text_or("")), quant_mode="dense"),
        _rd(sig, "key"), port("weights", prep.dtype, (r, h)),
    ), (_rp(outs[0], role="sparse_indices", dtype="int32"), *outs[1:])
