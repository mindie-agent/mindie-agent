# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""O(1) LeafKernelSpec projection and Triton profile binding."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.contracts.abi_registry import symbols as _cs
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import domain_types as _dt
from mindie_agent.sim.ir import feature_plan as _fp
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.operators.grouped_moe import leaf as _gm
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL as _PCP_SP
from mindie_agent.sim.prediction.operators.paged_mla import paged_mla_dispatch as _pmd
from mindie_agent.sim.prediction.operators.rotary.common import ROTARY_MUL_ABI as _ROT_ABI
from mindie_agent.sim.prediction.operators.triton import ALL_TRITON_IMPLEMENTATION_IDS as _TRI_IDS
from mindie_agent.sim.prediction.operators.triton import profiles as _tp
from mindie_agent.sim.prediction.operators.vector.leaf import engram_lookup_program
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes as _db
from mindie_agent.sim.schema.operators import operator_choice as _oc
from mindie_agent.sim.schema.runtime_contracts import Software

from . import specs_domain as _sd
from . import specs_matrix_attn as _sm
from . import types as _t
from .semantics import semantic_kind as _sk
from .ssa_ops import swiglu_boundary_logical as _swb
from .types import RANK_2 as _R2
from .types import RANK_3 as _R3
from .types import Graph, Node, Values
from .types import dt_code as _dc
from .types import node_shape as _ns
from .types import slot_text as _st
from .values import tensor_ports

_OF = Slot.of
_GDN_NKS = frozenset({"fused_qkvzba_split_reshape_cat", "fused_gdn_prepare_kernel"})
_ATTN_F = _t.MLA_FAMILIES | {"attention", "gqa", "qf", "mla_prolog"}
_MAT_F = (_t.MATRIX_KINDS - {"gemm", "matmul"}) | {"dequant_swiglu_quant"}
_KV_SRC = frozenset({"cache_store", "kv_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"})
_NON_SRC = frozenset({"slot_mapping", "slot_indices", "indices", "key_cache", "value_cache", "cache"})
_INT_DT = frozenset({"int32", "int64", "uint32", "uint64", "bool"})
_CVar: TypeAlias = Literal[
    "scatter_pa_kv_cache", "mla_latent_cache_store", "index_cache_writer",
    "sparse_kv_offload", "ssm_state_commit", "conv_state_commit", "pd_kv_handoff_cast",
]
_CPln: TypeAlias = Literal["gqa_kv", "mla_latent", "index_k", "ssm_state", "conv_state", "engram"]
_CVARS: Final[tuple[_CVar, ...]] = get_args(_CVar)
_CPLNS: Final[tuple[_CPln, ...]] = get_args(_CPln)
_NAT_VEC: Final[Mapping[str, _ls.VectorNormVariant]] = MappingProxyType({
    "_apply_global_rmsnorm_kernel": "qk_rmsnorm_rotary", _t.QSA_MASK_PREP_NATIVE_KIND: "qsa_mask_prep",
    _t.QSA_MASK_SCATTER_NATIVE_KIND: "qsa_mask_scatter", "_engram_req_index_kernel": "engram_request_index",
})
_NORM_RED = frozenset({"rmsnorm", "layernorm", "add_rmsnorm", "add_rmsnorm_quant", _ls.SpecializedVectorAbi.UNIT_OFFSET_RMS,})
_NRC_SYMS = frozenset({"RmsNormRopeConcatFused", _cs.NormRopeConcat})
_EV: Final[_t.ValuesById] = MappingProxyType({})
_EN: Final[_t.NodesById] = MappingProxyType({})
_HYP_F = frozenset({"mhc", "hyper_connections", *_sd.HYPER_FAMILIES})
_PAD_V3: Final[_dt.SymbolName] = _dt.SymbolName("PadV3")
_DUAL_PAD: Final[frozenset[str]] = frozenset({"MemSet", "PadV3"})


@dataclass(frozen=True, slots=True)
class _Ctx:
    n: Node
    f: str
    g: Graph
    b: _t.AbiCap
    im: str
    ca: _t.CacheAbi
    sp: _t.SpecSlot
    rt: _t.RouteSlot
    dt: str
    odt: str
    r: int
    w: int
    d: _oe.KernelExecutionDeclarations
    df: Slot[_fp.DiffusionFeatureConfig]
    runtime: Slot[Software]
    req: _t.Requests
    cg: _t.CommSlot
    re: _t.RuntimeSlot
    ly: _t.LayerSlot
    ins: Values
    outs: Values
    rcd: str
    vals: _t.ValuesById
    vec: _t.VecSlot
    bid: _t.NodesById
    ax: str


_Fn = Callable[[_Ctx], _ls.LeafKernelSpec | None]


def _vn(
    c: _Ctx, var: _ls.VectorNormVariant, *, r: int | None = None, w: int | None = None,
    sp: _t.SpecSlot = _ES, vt: _t.VecSlot = _ES,
    cp: Slot[_ls.CompressionPoolParams] = _ES, cm: Slot[_ls.CandidateMergeParams] = _ES,
) -> _ls.VectorNormKernelSpec:
    return _ls.VectorNormKernelSpec(
        variant=var, rows=c.r if r is None else r, width=c.w if w is None else w,
        input_dtype=_dc(c.dt), output_dtype=_dc(c.odt), speculative=sp,
        vector_terms=vt, compression_pool=cp, candidate_merge=cm,
    )


def _meta_red(c: _Ctx) -> _ls.VectorNormKernelSpec:
    n, b, ins, outs = c.n, c.b, c.ins, c.outs
    sh, dt = (outs[0].logical_shape if outs else _ns(n)), _t.node_dtype(n)
    odt = outs[0].dtype if outs else n.quant.output_format.text_or(dt)
    idt = ins[0].dtype if ins else n.quant.input_format.text_or(dt)
    if c.f == "attention_metadata" and (b.implementation_id == "gbsa_metadata" or b.aclnn_symbol in {_cs.SparseFlashMlaMetadata, _cs.SparseAttnSharedkvMetadata}):
        return _ls.VectorNormKernelSpec(variant="attention_metadata", input_dtype=_dc(idt), output_dtype=_dc(odt))
    if c.f == "reduce" and b.aclnn_symbol in {"ReduceSum", _cs.ReduceSum}:
        el, ext = prod(sh), n.execution.pointwise.reduction_width.value_or(0)
        if ins and el:
            ext, rem = divmod(prod(ins[0].logical_shape), el)
            if rem:
                raise _ME(f"reduce_sum_input_shape_mismatch:{n.op_id}")
        if ext > 0:
            return _ls.VectorNormKernelSpec(variant="reduce_sum", rows=el, width=1, reduction_extent=ext, input_dtype=_dc(idt), output_dtype=_dc(odt),)
    raise _ME(f"unmatched_lowering_op_family:{n.op_id}:{c.f}")


def _cache_sp(c: _Ctx) -> _ls.CacheCommitKernelSpec:
    n, f, ins, outs = c.n, c.f, c.ins, c.outs
    dt, odt, r, w, ca = c.dt, c.odt, c.r, c.w, c.ca
    var, pln = _t.CACHE_VARIANTS[f]
    if f == "cache_transfer" and len(n.logical_outputs) == 1 and n.logical_outputs[0].name == "sparse_indices":
        indices, = n.logical_outputs
        rows = indices.shape[0]
        return _ls.CacheCommitKernelSpec(
            variant="pd_kv_handoff_cast", state_plane="index_k", tokens=rows,
            row_bytes=indices.logical_bytes // rows, source_dtype=indices.dtype,
            cache_dtype=indices.dtype, cache_layout="ND", speculative=c.sp,
        )
    cdt = ca.prefill_kv_handoff_dtype.value if c.g.role == "pd_prefill" and ca.prefill_kv_handoff_dtype.present else None
    sh, q, ex = _ns(n), n.quant, n.execution
    sv = next((v for v in ins if v.input_name not in _NON_SRC and v.dtype not in _INT_DT), None)
    sdt = q.source_dtype.text_or(q.input_format.text_or(sv.dtype if sv is not None and f in _KV_SRC else dt))
    if ex.attention.cache_kind.text_or("") == "gqa" and n.ports.kv_ports:
        odt = n.ports.kv_ports[0].dtype.value
        if any(p.dtype.value != odt for p in n.ports.kv_ports):
            raise _ME(f"cache_store_plane_dtype_mismatch:{n.op_id}")
    if c.im == "ScatterPaCache":
        dt, odt = sdt, _st(q.kv_cache_dtype, odt)
        csh = next((v.logical_shape for v in ins if v.input_name in {"x", "key", "updates"}), sh)
        r = c.d.write_rows.value_or(csh[0] if len(csh) > 1 else int(bool(csh)))
        sz_dt, rsh = ("fp8_e4m3" if odt == "fp8_e4m3fn" else odt), (csh[1:] if len(csh) > 1 else csh)
        rb = round(ex.memory.cache_row_bytes.value) if ex.memory.cache_row_bytes.present else (ceil(prod(rsh) * _db(sz_dt)) if csh else 0)
    else:
        dt = sdt
        r = c.d.write_rows.value_or(sh[0] if len(sh) >= _R3 else r)
        wb = _t.declared_cache_write_bytes(n, by_id=c.bid, output_dtype=odt) if r else None
        rb = (
            0 if not r else round(wb / r) if wb is not None
            else round(sum(v.bytes for v in outs) / r) if outs
            else ceil(prod(sh[1:]) * _db(odt)) if len(sh) >= _R2 else 0
        )
    rep, nq = _t.unslot(ex.attention.cache_format), ex.attention.direct_cache_write.value_or(False)
    grp, cw = (rep.group_size.value_or(0), w if nq else w - rep.suffix_elements.value_or(0)) if rep is not None and rep.dtype.value != dt else (0, 0)
    if f == "kv_compress" and ex.attention.cache_kind == _OF("mla"):
        # The first output is the latent payload. Scales and the optional
        # rotary suffix have separate storage and are not quantized again.
        if rep is None or not outs or outs[0].dtype != rep.dtype or len(outs[0].logical_shape) < _R2:
            raise _ME(f"mla_compressed_cache_payload_required:{n.op_id}")
        var, pln = "mla_latent_cache_store", "mla_latent"
        cw = prod(outs[0].logical_shape[1:]) if grp else 0
    return _ls.CacheCommitKernelSpec(
        variant=_oc(var, _CVARS), state_plane=_oc(pln, _CPLNS),
        tokens=r, row_bytes=rb, source_dtype=_dc(dt), cache_dtype=_dc(cdt or odt),
        cache_layout=ca.kv_layout, cache_quant_group_size=grp, cache_quant_width=cw,
        native_cache_quantization=nq and bool(grp), speculative=c.sp,
    )


def _vec_sp(c: _Ctx) -> _ls.VectorNormKernelSpec:
    n, f, b, ins, outs = c.n, c.f, c.b, c.ins, c.outs
    dt, odt, r, w, d, im = c.dt, c.odt, c.r, c.w, c.d, c.im
    ex, q, sh = n.execution, n.quant, _ns(n)
    pw, nk = ex.pointwise, _st(ex.lowering.native_kind)
    pre_r = ex.attention.prefill_rotary_shape.value_or(())
    sqkv = _t.is_split_qkv_rope(n) or b.aclnn_symbol in _t.SPLIT_QKV_SYMBOLS
    pr = im in {_ls.ROTARY_PARTIAL_ABI, "v41_partial_rotary"} or b.abi_id == "InplacePartialRotaryMul"
    is_r = (im in {_ROT_ABI, _ls.ROTARY_PRECOMPUTE_ABI} | _t.TRITON_ROTARY_ABIS or bool(pre_r) or f in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"})
    hd = sh[-_R2] if is_r and len(sh) >= _R3 else 1
    if pre_r:
        tk, hd, w = pre_r
        r = tk * hd
    rot = _t.rotary_params(n, f, hd, w, coefficient_dtype=c.rcd) if is_r else None
    if rot is not None:
        if _t.is_draft_context_rope(n):
            w, r = rot.rotary_dim, sh[0] // rot.rotary_dim
            rot = replace(rot, head_dim=w, coefficient_dtype=_dc(dt))
        rot = replace(
            rot, partial_inplace=pr or rot.partial_inplace, interleaved=pr or rot.interleaved,
            coefficient_dtype=_dc(dt) if pre_r else rot.coefficient_dtype, split_qkv_fused=sqkv or rot.split_qkv_fused,
        )
    vc: tuple[tuple[bool, _ls.VectorNormVariant], ...] = (
        (sqkv, "triton" if im in _t.TRITON_ROTARY_ABIS else "split_qkv_rmsnorm_rope"),
        (rot is not None, "inplace_partial_rotary_mul" if rot is not None and rot.partial_inplace else "rotary_embedding"),
        (im in _TRI_IDS, "triton"),
        (f == "tensor_copy" and (d.interleaved_qkvzba.value_or(False) or nk in _GDN_NKS), "gdn_projection_split"),
        (ex.lowering.tensor_copy_kind == _OF("contiguous_copy"), "tensor_copy_alu"),
        (ex.recurrent.state_contract == _OF("commit_plan"), "kda_commit_plan"),
        *(((True, _NAT_VEC[nk]),) if nk in _NAT_VEC else ()),
        (f == "engram_query" and nk == "_ple_ngram_ids_kernel", "ple_ngram_ids"),
        (f == "engram_apply", "ple_gate" if nk == "_ple_gate_kernel" else "engram_gate_apply"),
        (ex.moe.ffn_role == _OF("route_normalize"), "route_normalize"),
    )
    rf = _st(ex.lowering.semantic_family, f) if f == "custom" else f
    var = next((v for h, v in vc if h), None) or _ls.resolve_vector_norm_variant(
        n.op_id, LookupResult.find(_t.VECTOR_FAMILY_ALIASES, rf).value_or(rf), implementation_id=im, aclnn_symbol=b.aclnn_symbol,
    )
    if var in {"engram_request_index", "pointwise_alu"} and ex.token_work.row_elements.present:
        r, w = ex.token_work.tokens.value_or(r), ex.token_work.row_elements.value_or(w)
    elif var == "gdn_projection_split" and len(outs) > 1:
        w = sum(o.logical_shape[-1] for o in outs if o.logical_shape)
    if var in {"pointwise_activation", "pointwise_alu"} and n.capture.present and outs and ins:
        cap = n.capture.value
        launch = cap.graph_physical_query_rows.value_or(0)
        if (cap.graph_captured.value_or(False) and r == cap.graph_active_query_rows.value_or(0) < launch
                and all(value.storage_shape[:1] == (launch,) for value in (ins[0], outs[0]))):
            r = launch
    if var in _NORM_RED and (rw := pw.reduction_width.value_or(pw.hidden_size.value_or(w))) and (r * w) % rw == 0:
        r, w = r * w // rw, rw
    idt = q.input_dtype.text_or(q.input_format.text_or(ins[0].dtype if ins else dt))
    act = pw.activation.value_or("none")
    gelu: Slot[Literal["gelu", "gelu_tanh"]] = _OF(act) if f in {"gelu", "activation"} and act in {"gelu", "gelu_tanh"} else _ES
    grp = q.activation_group_size.value_or(q.group_size.value_or(0))
    scv = next((v for v in outs if str(v.output) in _t.SCALE_OUTPUTS), None)
    scp = _t.scale_kind(odt, "group" if scv and scv.dtype == "fp16" and grp else "", _t.slot_opt(scv))
    ar = _t.slot_if(_t.is_dynamic_quantize(n), ex.token_work.expected_rows.value_or(float(r)))
    pg: Slot[tuple[int, int]] = _ES
    if _t.is_sp_right_pad(n):
        pi = n.ports.input_shape.value_or(_t.typed_input_port_shape(n) or (ins[0].logical_shape if ins else sh))
        pg = _OF((pi[0], (_t.typed_output_storage_shape(n) or sh)[0]))
    kgw = 0
    if n.semantic_kind == "elementwise" and ex.recurrent.dk.present and len(sh) == _R3:
        r, w, kgw = sh

    def _pdt(vs: Values, nms: frozenset[str]) -> _b.DTypeCode | Literal[""]:
        return _b.parse_optional_dtype_code(next((v.dtype for v in vs if v.input_name in nms), dt))

    gg = var == "gdn_gating"
    rh, rhd = (rot.num_heads, rot.head_dim) if rot is not None else (1, 0)
    return _ls.VectorNormKernelSpec(
        variant=var, rows=r, width=w,
        input_dtype=_dc(idt if var in {"cast", "quantize"} else q.input_format.text_or(dt)),
        output_dtype=_dc(q.output_dtype.text_or(odt)), num_heads=rh, head_dim=rhd,
        has_residual_add=f.startswith("add_rmsnorm"), has_bias=pw.norm_has_bias.value_or(False),
        has_norm_weight=pw.norm_has_weight.value_or(True), has_norm_weight_offset=bool(pw.norm_weight_offset.value_or(0.0)),
        gelu=gelu, quant_group_size=grp, quant_scale_plane=scp, active_rows=ar,
        dcp_lse_merge=d.dcp_lse_merge, pad_geometry=pg, kda_gate_width=kgw,
        reduction_extent=pw.reduction_width.value_or(0) if var == "topk_sort" else 0,
        decay_input_dtype=_pdt(ins, frozenset({"alpha", "a"})) if gg else "",
        beta_input_dtype=_pdt(ins, frozenset({"beta", "b"})) if gg else "",
        beta_output_dtype=_pdt(outs, frozenset({"bf16_beta", "activation_beta", "beta_output"})) if gg else "",
        rotary=_t.slot_opt(rot), kv_pointwise_kind=n.kv_pointwise_kind,
        router_topk_mode=ex.moe.router_topk_mode, clipped_swiglu_stage=pw.clipped_swiglu_stage,
        embedding_role=ex.token_work.embedding_role, fused_swiglu_quant=_t.is_swiglu_quantize(n),
        cast_arithmetic_in_output_dtype=pw.hc_role == _OF("values_fp32"), speculative=c.sp,
    )


def _mega_rt(n: Node, g: Graph, sp: _t.SpecSlot, ly: _t.LayerSlot) -> _t.RouteSlot:
    for m in n.contraction_members:
        if (r := _sm.routing_link(m, g.parallel, sp, grouped_matrix=True)).present:
            return r
    geo = n.execution.moe.megamoe_geometry.value
    ps, tk, tkp = geo.base.world_size.value, geo.base.logical_rows.value, geo.base.top_k.value
    cnt = n.sharding.group_rows or next(
        (er for m in n.contraction_members
         if m.execution.moe.expert_slot_weight_kind == _OF("gate_up")
         and (er := m.execution.lowering.matrix_group_rows or m.sharding.group_rows)),
        (),
    )
    if not cnt and ly.present:
        bk = ly.value.num_experts // ps
        act = next((ceil(m.execution.moe.expected_active_experts.value) for m in n.contraction_members if m.execution.moe.expected_active_experts.present), 0)
        cnt, _ = _pp.estimated_group_rows(round(geo.routed_rows), tk * ps, bk, bk, act)
    rv, mn = sum(cnt), tk * tkp
    mx = max(mn, rv)
    return _OF(_sm.make_routing_contract(
        f"{n.op_id}:probability_moments", "balanced" if mx == mn else "skewed", ps,
        len(cnt) * ps, tkp, mn * ps, tk, rv, cnt, sum(x > 0 for x in cnt),
        mn, mx, cnt if rv == mx else (), n.role == "draft", sp, tk * ps, (), (),
    ))


def _sp_pool(c: _Ctx) -> _ls.LeafKernelSpec:
    p = c.d.compression_pool.value
    if c.f == "index_pool" and c.outs and len(c.outs[0].logical_shape) == _R2:
        p = replace(p, completed_rows=c.outs[0].logical_shape[0], width=c.outs[0].logical_shape[1])
    return _vn(c, "index_pool" if c.f == "index_pool" else "compression_pool", r=p.completed_rows, w=p.width, cp=_OF(p))


def _sp_merge(c: _Ctx) -> _ls.LeafKernelSpec:
    mg = c.d.candidate_merge.value
    if cd := next((v.logical_shape for v in c.ins if len(v.logical_shape) == _t.RANK_4), ()):
        mg = replace(mg, peers=cd[0], tile_rows=cd[1], top_k=cd[_R2])
    if c.b.aclnn_symbol == "_merge_candidates":
        mg = replace(mg, route="presorted_merge")
    elif c.b.aclnn_symbol == "_unpack_candidates":
        mg = replace(mg, route="full_sort", sort_casts=any(k.value == "Cast" for k in c.n.execution.lowering.native_kinds))
    return _vn(c, "topk_sort", r=mg.tile_rows, w=mg.top_k, cm=_OF(mg))


def _sp_dq_sw(c: _Ctx) -> _ls.LeafKernelSpec:
    return _sm.matrix_spec(c.n, c.dt, c.rt, "dequant_swiglu_quant")


def _sp_gmoe(c: _Ctx) -> _ls.LeafKernelSpec:
    return _sm.matrix_spec(c.n, c.dt, c.rt, "grouped_moe")


def _sp_mat(c: _Ctx) -> _ls.LeafKernelSpec:
    return _sm.matrix_spec(c.n, c.dt, c.rt, c.f)


def _sp_vis(c: _Ctx) -> _ls.LeafKernelSpec:
    tk, _, hd, hdim, _ = _t.typed_attention_geometry_tuple(c.n)
    sq, dt = tuple((ln, ln) for ln in c.n.execution.attention.attention_seq_lens), _dc(c.dt)
    return _ls.AttentionKernelSpec(
        variant="gqa_prefill", phase="prefill", batch_size=len(sq), query_tokens=tk,
        num_q_heads=hd, num_kv_heads=hd, head_dim=hdim, v_head_dim=hdim,
        sequences=sq, causal=False, kv_layout="ND", kv_dtype=dt, query_dtype=dt, output_dtype=_dc(c.odt),
    )


def _sp_mega(c: _Ctx) -> _ls.LeafKernelSpec:
    return _sd.moe_dispatch_spec(c.n, c.b, c.f, c.rt, c.dt, c.odt, c.r, c.w, c.ly)


def _sp_mc2(c: _Ctx) -> _ls.LeafKernelSpec:
    m, n, k = _t.typed_matrix_mnk(c.n, c.f)
    mc, ga = _t.transport(c.n).mc2_contract.value_or(_oe.Mc2MatrixDeclaration()), c.f in _t.AGMM_KINDS
    return _ls.MoeDispatchKernelSpec(
        variant="mc2_all_gather_matmul" if ga else "mc2_matmul_reduce_scatter", stage="mc2_gemm",
        tokens=mc.tokens_local.value_or(m) if ga else m, hidden_size=k if ga else n,
        dtype=_dc(c.dt), dispatch_dtype=_dc(c.n.quant.input_format.text_or(c.dt)),
        combine_dtype=_dc(c.odt), internal_chunks=mc.internal_chunks.value_or(1),
        independent_buffers=mc.independent_buffers.value_or(False),
    )


def _sp_diff(c: _Ctx) -> _ls.LeafKernelSpec:
    return _sd.diffusion_spec(c.n, c.f, c.dt, c.odt, c.r, c.w, c.df)


def _sp_attn(c: _Ctx) -> _ls.LeafKernelSpec:
    f = "dsa_sparse_mla" if c.im == _PCP_SP and not c.d.pcp_sparse_prefill.value_or(False) else c.f
    return _sm.attention_spec(c.n, c.ca, c.g.parallel, c.sp, f, c.ly, c.im)


def _sp_cache(c: _Ctx) -> _ls.LeafKernelSpec:
    at = c.n.execution.attention
    if c.f == "indexer_quant_cache" or (at.packed_cache.present and at.kv_plane_count == _OF(1)) or c.b.aclnn_symbol == "_write_mxfp4_indexer_cache_kernel":
        return _sm.index_quant_cache_spec(c.n, c.b, c.ins, c.outs, c.sp)
    return _cache_sp(c)


def _sp_rec(c: _Ctx) -> _ls.LeafKernelSpec:
    rt = c.runtime
    f = "short_convolution" if _t.is_short_convolution(c.n) else c.f
    return _sd.recurrent_spec(c.n, c.g, rt, c.req, f, c.r, c.w, c.dt, c.sp, c.b)


def _sp_tri(c: _Ctx) -> _ls.LeafKernelSpec | None:
    return _sp_rec(c) if c.b.aclnn_symbol in _t.TRIANGULAR_SOLVE_ABIS else None


def _sp_idx(c: _Ctx) -> _ls.LeafKernelSpec:
    ix = _sm.sparse_indexer_spec(c.n, c.dt, c.w, c.r, c.ca)
    if not ix.pool_indexer.present:
        return ix
    if not {_cs.PoolKeyIndexer, "PoolKeyIndexer"} & {c.b.abi_id, c.b.aclnn_symbol, c.im}:
        raise _ME(f"pool_key_indexer_requires_selected_abi:{c.n.op_id}")
    if (io := next((v for v in c.outs if v.dtype == "int32"), None)) is None:
        raise _ME(f"pool_key_indexer_requires_index_output:{c.n.op_id}")
    pr, ic = io.logical_shape
    rv = any(v.output == "sparse_values" for v in c.outs)
    return replace(ix, query_tokens=pr, return_values=rv, pool_indexer=_OF(replace(ix.pool_indexer.value, physical_rows=pr, index_columns=ic, return_values=rv)),)


def _sp_kp(c: _Ctx) -> _ls.LeafKernelSpec | None:
    if c.b.abi_id != "KeyPool":
        return None
    at, sh, i0, os = c.n.execution.attention, _ns(c.n), c.ins[0], c.outs[0].logical_shape
    fb = sh[:_R3] if len(sh) >= _R3 else ((i0.storage_shape or i0.logical_shape)[0], os[-1], i0.logical_shape[-1])
    return _ls.SparseIndexerKernelSpec(
        variant="dsa_indexer_prolog", query_tokens=at.query_rows.value_or(fb[0]),
        index_dim=at.head_dim.value_or(fb[1]), scanned_rows=at.v_head_dim.value_or(fb[_R2]),
        compress_ratio=at.compress_ratio.value_or(1), query_dtype=_dc(c.dt),
    )


def _sp_mrt(c: _Ctx) -> _ls.LeafKernelSpec:
    spec = _sd.moe_routing_spec(c.n, c.f, c.rt, c.dt, c.odt, c.r, c.w)
    if c.b.aclnn_symbol == _cs.MoeInitRoutingV3 and spec.variant == "moe_init_routing_v2":
        return replace(spec, variant="moe_init_routing_v3")
    return spec


def _sp_ep(c: _Ctx) -> _ls.LeafKernelSpec:
    sr = c.n.execution.token_work.source_rows
    dr = round(sr.value) if sr.present else c.r
    rt = _sd.uniform_moe_routing(c.n, c.dt, dr, c.w, c.ly, c.g.parallel, c.sp) if not c.rt.present and c.f == "alltoall" else c.rt
    return _sd.moe_dispatch_spec(c.n, c.b, c.f, rt, c.dt, c.odt, dr, c.w, c.ly)


def _sp_col(c: _Ctx) -> _ls.LeafKernelSpec:
    if c.ax == "ep" and c.f in {"alltoall", "alltoallv", "allgather", "reduce_scatter"} and (
        c.rt.present or bool(c.n.execution.moe.moe_transport_kind.text_or("")) or _t.transport(c.n).moe_dispatch.present
    ):
        return _sp_ep(c)
    return _sd.collective_spec(c.n, LookupResult.find(_t.COLLECTIVE_FAMILY_ALIASES, c.f).value_or(c.f), c.ax, c.dt, c.cg, c.re, inputs=c.ins, outputs=c.outs, values=c.vals)


def _sp_hc_rms(c: _Ctx) -> _ls.LeafKernelSpec:
    ish = c.ins[0].logical_shape if c.ins and c.ins[0].logical_shape else ()
    return _vn(c, "hc_inv_rms", r=1, w=prod(ish) if ish else c.r * c.w)


def _gated_rms(c: _Ctx) -> bool:
    pw = c.n.execution.pointwise
    return (c.f in {"gated_rmsnorm", "norm_gate"} and (c.im == "_layer_norm_fwd_1pass_kernel_npu" or pw.gate_present.value_or(False))) or (
        pw.gate_present.value_or(False) and pw.norm_type == _OF("rmsnorm")
    )


_BY_IM: Final[Mapping[str, _Fn]] = MappingProxyType({
    **dict.fromkeys(_gm.DEQUANT_SWIGLU_IMPLEMENTATIONS, _sp_dq_sw),
    **dict.fromkeys(_gm.GROUPED_SWIGLU_IMPLEMENTATIONS, _sp_gmoe),
    _gm.GROUPED_SITU_IMPLEMENTATION: _sp_gmoe,
})
_BY_FAM: Final[Mapping[str, _Fn]] = MappingProxyType({
    **dict.fromkeys(_MAT_F, _sp_mat),
    **dict.fromkeys(_sd.DIFFUSION_FAMILIES, _sp_diff),
    **dict.fromkeys(_ATTN_F, _sp_attn),
    **dict.fromkeys(_t.CACHE_VARIANTS, _sp_cache),
    **dict.fromkeys(_t.RECURRENT_FAMILIES, _sp_rec),
    "triangular_solve": _sp_tri,
    **dict.fromkeys(_t.INDEXER_FAMILIES, _sp_idx),
    "key_pool": _sp_kp,
    **dict.fromkeys(_t.MOE_ROUTING_FAMILIES, _sp_mrt),
    **dict.fromkeys(("mc2", "mc2_protocol", "moe_transport"), _sp_ep),
    **dict.fromkeys(_t.COLLECTIVES | _t.OTHER_COLLECTIVES, _sp_col),
})


def _sp_pad_vector_terms(c: _Ctx) -> _t.VecSlot:
    if c.f != "pad" or not c.vec.present or not c.vec.value.terms:
        return c.vec
    v, pt = c.vec.value, c.vec.value.terms[-1]
    if (pt.kind, pt.operation) != ("indexed_move", "pad"):
        return c.vec
    if (
        c.n.execution.lowering.native_kinds == (_PAD_V3,)
        and any((source := c.bid.get(dep)) is not None and _dt.SymbolName("MemSet") in source.execution.lowering.native_kinds for dep in c.n.control_deps)
        and 0 not in pt.iteration_shape and isinstance(src := pt.operands[0], str)
    ):
        cp = _os.VectorTermBinding(
            pt.result, "indexed_move", "copy", (src,), pt.iteration_shape, pt.dtype,
            result_shape=_OF(pt.iteration_shape), destination_index=pt.destination_index,
        )
        return _OF(replace(v, terms=(cp,)))
    if (_DUAL_PAD.issubset(c.b.device_kernel_expansion) and len(v.terms) == _R2 and v.terms[0].kind == "fill" and prod(pt.output_shape) > prod(v.terms[0].iteration_shape)):
        return _OF(replace(v, terms=(replace(v.terms[0], iteration_shape=pt.output_shape), pt)))
    return c.vec


def _dispatch(c: _Ctx) -> _ls.LeafKernelSpec:
    n, d = c.n, c.d
    if c.im == _ls.SpecializedVectorAbi.ENGRAM_INT8_LOOKUP or (
        n.semantic_kind == "engram_gather" and c.b.aclnn_symbol == _cs.Embedding
    ):
        inputs = tuple(tensor_ports(c.ins, inputs=True))
        output, = tensor_ports(c.outs)
        work = n.execution.token_work
        program = engram_lookup_program(
            inputs, output, lookups=work.lookups.value, hits=work.charged_lookups.value,
            row_bytes=n.execution.memory.random_row_cache_line_bytes.value, op_id=n.op_id,
        )
        return _vn(c, "indexed_gather", vt=_OF(program))
    if (
        c.vec.present
        and not any((d.hyper_connection.present, d.compression_pool.present, d.candidate_merge.present, d.dcp_lse_merge.present))
        and not _t.is_matrix(c.f, n) and c.f not in _t.MOE_ROUTING_FAMILIES and c.im not in _t.VECTOR_TRITON_IDS
    ):
        return _vn(c, "ssa", vt=_sp_pad_vector_terms(c))
    match c.f, d.compression_pool.present, d.candidate_merge.present:
        case "attention_metadata" | "reduce", _, _:
            return _meta_red(c)
        case _, True, _:
            return _sp_pool(c)
        case _, _, True:
            return _sp_merge(c)
    if c.im in _t.VECTOR_TRITON_IDS:
        return _vn(c, "triton", sp=c.sp)
    if _t.is_moe_receive_reorder(n) or _t.is_moe_combine_unorder(n):
        return _vn(c, "token_permute" if _t.is_moe_receive_reorder(n) else "token_unpermute")
    if (fn := _BY_IM.get(c.im)) is not None and (res := fn(c)) is not None:
        return res
    if _t.is_vision_attention(n):
        return _sp_vis(c)
    match c.f, n.execution.lowering.program_kind.text_or(""):
        case "megamoe", _:
            return _sp_mega(c)
        case family, _ if family in _t.MC2_MATRIX_KINDS:
            return _sp_mc2(c)
        case _, "matmul":
            return _sp_mat(c)
    if c.b.aclnn_symbol in _NRC_SYMS or c.b.abi_id == "RmsNormRopeConcatFused" or c.im == "mindie_sd_norm_rope_concat":
        return _sd.diffusion_spec(n, "norm_rope_concat", c.dt, c.odt, c.r, c.w, c.df)
    if d.diffusion.present:
        return _sp_diff(c)
    if (fn := _BY_FAM.get(c.f)) is not None and (res := fn(c)) is not None:
        return res
    if _t.is_short_convolution(n):
        return _sp_rec(c)
    hr = {c.im, n.execution.pointwise.hc_role.text_or("")}
    if hr & {"hc_inv_rms", "inverse_rms"}:
        return _sp_hc_rms(c)
    if hr & {"hc_affine", "affine"}:
        return _vn(c, "hc_affine")
    if c.f in _HYP_F:
        return _sd.hyper_conn_spec(n, c.f, c.dt, c.r, c.w)
    if _gated_rms(c):
        return _vn(c, "gated_rmsnorm")
    return _vec_sp(c)


def build_kernel_spec(
    node: Node, graph: Graph, binding: _t.AbiCap, outputs: Values, runtime: Slot[Software] = _ES,
    requests: _t.Requests = (), *, feature_plan: _t.FeatSlot = _ES,
    comm_group: _t.CommSlot = _ES, runtime_env: _t.RuntimeSlot = _ES, layer: _t.LayerSlot = _ES,
    inputs: Values = (), rotary_coefficient_dtype: str = "fp32", values: _t.ValuesById = _EV,
    vector: _t.VecSlot = _ES, by_id: _t.NodesById = _EN,
) -> _ls.LeafKernelSpec:
    f, im = ("sparse_index_remap" if _t.is_sparse_index_remap(node) else _sk(node)), binding.implementation_id
    if f == "megamoe" and im.removeprefix(_cs.CANN_ENTRY_PREFIX) not in _pp.FUSED_MOE_IMPLEMENTATIONS:
        raise _ME(f"megamoe_compute_abi_required:{node.op_id}:{im}")
    if _swb(node).text_or("") == "grouped_epilogue" and im not in _gm.GROUPED_SWIGLU_IMPLEMENTATIONS | {_gm.GROUPED_SITU_IMPLEMENTATION}:
        raise _ME(f"grouped_swiglu_epilogue_abi_required:{node.op_id}:{im}")
    f = "gather_d" if _t.is_router_weight_gather(node) else ("topk" if _t.is_router_topk_stage(node) else f)
    ca, sp = graph.checkpoint_quant.cache_state_abi, _sm.speculative_link(node, graph, f, feature_plan)
    rt = _sm.routing_link(node, graph.parallel, sp, grouped_matrix=f in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"})
    if f == "megamoe" and not rt.present:
        rt = _mega_rt(node, graph, sp, layer)
    dt = _t.node_dtype(node) or _st(node.quant.comm_dtype) or (outputs[0].dtype if outputs else "")
    if not dt:
        raise _ME(f"kernel_tensor_dtype_required:{node.op_id}")
    r, w = _t.typed_rows_width(node, f, outputs)
    odt = outputs[0].dtype if outputs else node.quant.output_format.text_or(dt)
    if im in _pmd.FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS:
        f = "dsa_sparse_mla"
    elif im == "ScatterPaCache" and f not in _t.CACHE_VARIANTS:
        f = "cache_store"
    if f in {"native_fusion", "mla", "mla_prolog"} and ("mla_prolog" in im or "mlaprolog" in binding.aclnn_symbol.lower()):
        f = "mla_prolog"
    return _dispatch(_Ctx(
        node, f, graph, binding, im, ca, sp, rt, dt, odt, r, w, _t.kernels(node),
        feature_plan.value.diffusion if feature_plan.present else _ES, runtime, requests, comm_group,
        runtime_env, layer, inputs, outputs, rotary_coefficient_dtype, values, vector, by_id, _t.axis(node),
    ))


def validate_standalone_leaf_family(node: Node) -> None:
    if node.semantic_kind not in _t.STANDALONE_ABI_DISPATCH_FAMILIES | _sd.DIFFUSION_FAMILIES:
        rf = _st(node.execution.lowering.semantic_family, node.semantic_kind) if node.semantic_kind == "custom" else node.semantic_kind
        _ls.resolve_vector_norm_variant(node.op_id, rf)


def bind_triton_profile(op: _pp.PhysicalKernelOp, source: Node, stack_state: Slot[_dt.SealedStackState] = _ES,) -> _pp.PhysicalKernelOp:
    sp = op.spec
    if not isinstance(sp, (_ls.VectorNormKernelSpec, _ls.MoeRoutingKernelSpec, _ls.AttentionKernelSpec, _ls.RecurrentKernelSpec)):
        raise _ME(f"triton_invalid_profile_spec:{op.occurrence_key}:{sp.kind}")
    ln = _t.kernels(source).triton.value_or(_oe.TritonLaunchDeclaration())
    pg = _tp.triton_program_for_op(op, _tp.TritonLaunchGeometry(
        atomic_contention=ln.atomic_contention.value_or(1),
        ngram_scan_tile=ln.ngram_scan_tile.value_or(_tp.TritonLaunchGeometry().ngram_scan_tile),
        rows_per_program=ln.rows_per_program.value_or(1), rotary_dim=source.execution.attention.rotary_dim,
        q_width=ln.q_width, k_width=ln.k_width, v_width=ln.v_width,
    ), stack=_t.unslot(stack_state))
    bd: _ls.LeafKernelSpec
    match sp:
        case _ls.VectorNormKernelSpec() | _ls.MoeRoutingKernelSpec() | _ls.AttentionKernelSpec() | _ls.RecurrentKernelSpec():
            bd = replace(sp, triton_program=_OF(pg))
    return replace(op, spec=bd)
