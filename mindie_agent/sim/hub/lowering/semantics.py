# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Semantic classification, algebraic semantics, logical attributes, and vector synthesis.

[Role] Project LogicalOpNode onto OpAlgebraicSemantics, LogicalOpAttributes, and VectorSemantics.
[Invariants] Pure LogicalOpNode SSA IR with zero sibling private imports; preserves CollectiveSemantics backfill.
[Timeouts & Locks] Pure synchronous projections with no I/O or locks.
[Side-Effect Policy] Returns immutable semantics and attribute records.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from math import prod, sqrt
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.abi_resolver import SourceLogicalAbi
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import domain_types as _dt
from mindie_agent.sim.ir import hub_contracts as _hc
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_semantics as _sem
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary_logical
from mindie_agent.sim.prediction.operators.mc2.leaf import native_mc2_quant_mode
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import operator_choice

from . import types as _t
from .specs_matrix_attn import sparse_indexer_spec
from .types import Node, first_slot, kernels, lookup_or, node_dtype, node_shape, slot_if, unslot

_GQA_DUAL_KV_PLANES = 2
_KEYPOOL_WRITE_SYM: Final[_dt.SymbolName] = _dt.SymbolName("_write_keypool_caches_kernel")
_QSA_STORE_SYM: Final[_dt.SymbolName] = _dt.SymbolName("_store_qsa_rows_kernel")
_POOL_KERNEL_SYM: Final[_dt.SymbolName] = _dt.SymbolName("_pool_kernel")
_PLE_CONV_SYMS: Final[frozenset[_dt.SymbolName]] = frozenset({
    _dt.SymbolName("_ple_conv_decode_kernel"), _dt.SymbolName("_ple_conv_spec_kernel"),
})
_GQA_CACHE_SUFFIXES = (".cache", ".kv_store", ".context_kv_store")
_KEYPOOL_SUFFIXES = (".cann_keypool_cache_write", ".keypool_state_carry")
_DRAFT_PREFILL_PFXS = ("draft_prefill.", "draft_prefill_propose.")

_SEMANTIC_DTYPES: Final[Mapping[str, _b.DTypeCode]] = MappingProxyType({
    **{dt.value: dt for dt in _b.DTypeCode},
    "fp8": _b.DTypeCode.FP8_E4M3, "fp8_e4m3fn": _b.DTypeCode.FP8_E4M3, "fp4": _b.DTypeCode.FP4_E2M1,
    "e8m0": _b.DTypeCode.FP8_E8M0, "ue8m0": _b.DTypeCode.FP8_E8M0,
    "mx_fp4": _b.DTypeCode.MXFP4, "mx_fp8": _b.DTypeCode.MXFP8, "packed_int64_fp32": _b.DTypeCode.INT64,
})
_QuantStor: TypeAlias = Literal["nd", "nz", "fractal_z", "nc1hwc0", "packed_int4x2"]
_QuantSch: TypeAlias = Literal["unquantized", "per_tensor", "per_channel", "per_token", "per_group", "mx_block"]
_QUANT_STORAGE: Final[Mapping[str, _QuantStor]] = MappingProxyType({
    "NZ": "nz", "FRACTAL_NZ": "nz", "FRACTAL_Z": "fractal_z", "FRACTAL_ZN": "fractal_z", "NC1HWC0": "nc1hwc0",
})
_QUANT_SCHEME: Final[Mapping[str, _QuantSch]] = MappingProxyType({
    "per_token": "per_token", "per_row": "per_token", "per_channel": "per_channel",
})
_PwKind: TypeAlias = Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm", "pointwise", "cast"]
_PW_BY_FAM: Final[Mapping[str, _PwKind]] = MappingProxyType({
    "cast": "cast", "rmsnorm": "rmsnorm", "layernorm": "layernorm",
    "gated_rmsnorm": "gated_rmsnorm", "norm_gate": "gated_rmsnorm",
})
_SCORE_FN_MAP: Final[Mapping[str, Literal["softmax", "sigmoid", "identity"]]] = MappingProxyType({
    "sigmoid": "sigmoid", "linear": "identity", "identity": "identity",
})
_EpilogueStep: TypeAlias = Literal["bias", "activation", "scale", "zero_point", "quantize", "cast", "residual"]
_PackRole: TypeAlias = Literal["q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a"]
_ActKind: TypeAlias = Literal["none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus"]
_CollKind: TypeAlias = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer",
]
_PACKED_ROLES: Final[tuple[_PackRole, ...]] = get_args(_PackRole)
_ACT_KINDS: Final[tuple[_ActKind, ...]] = get_args(_ActKind)
_COLL_KINDS: Final[tuple[_CollKind, ...]] = get_args(_CollKind)
_MLA_LATENT_PKS = frozenset({"indexed_attention", "latent_attention", "dense_latent_attention_generic"})
_MLA_VARIANTS = frozenset({"mla_prefill", "mla_decode", "paged_mla", "flash_mla", "dsa_sparse_mla", "mqsmla_v41"})
_ATTN_ALG_FAMS = _t.MLA_FAMILIES | {"attention", "gqa", "compressed_attention"}
_ROT_ALG_FAMS = frozenset({"rotary", "rotary_embedding", "inplace_partial_rotary_mul"})
_XFER_ALG_FAMS = frozenset({"cache_transfer", "kv_offload_d2h", "kv_offload_h2d", "kv_offload_exchange"})
_LIN_ALG_FAMS = frozenset({"gemm", "router", "batch_matmul", "dequant_swiglu_quant"})
_PW_ALG_FAMS = (
    frozenset(_ls.VECTOR_NORM_VARIANTS) | frozenset(_ls.POINTWISE_VECTOR_VARIANTS)
    | {"activation", "elementwise", "vector", "gated_rmsnorm", "norm_gate", "sigmoid", "softmax"}
)
_MOE_COMM_FAMS = frozenset({
    "mc2", "mc2_protocol", "moe_transport", "alltoall", "alltoallv", "allgather", "reduce_scatter",
})
_XFER_TIERS: Final[Mapping[str, tuple[_sem.MemoryPoolTier, _sem.MemoryPoolTier]]] = MappingProxyType({
    "cache_transfer": (_sem.MemoryPoolTier.HBM, _sem.MemoryPoolTier.HBM),
    "kv_offload_h2d": (_sem.MemoryPoolTier.HOST_DRAM, _sem.MemoryPoolTier.HBM),
})
_S_SHARED_JOIN = Slot.of("shared_join")
_S_SHARED_GATE = Slot.of("shared_gate")
_S_RMSNORM = Slot.of("rmsnorm")
_S_INV_SQRT = Slot.of("inverse_sqrt_width")
_SEM_SPECIAL_FAMS = frozenset({
    "mla_prolog_composite", "topk", "elementwise", "kv_compress_epilog",
    "recurrent_scan", "copy", "attention", "multiply",
})


def _is_prefill_role(node: Node) -> bool:
    return node.role == "prefill" or (node.role == "draft" and node.op_id.rsplit(":", 1)[-1].startswith(_DRAFT_PREFILL_PFXS))


def semantic_dtype(value: str, default: _b.DTypeCode = _b.DTypeCode.BF16) -> _b.DTypeCode:
    return default if not value.strip() or value in {"none", "auto"} else lookup_or(_SEMANTIC_DTYPES, canonical_format(value.lower()), default)


def reduction_spec(
    dtype: _b.DTypeCode = _b.DTypeCode.FP32, *, order: _sem.ReductionOrderKind = _sem.ReductionOrderKind.PAIRWISE_TREE
) -> _sem.ReductionTreeSpec:
    return _sem.ReductionTreeSpec((-1,), order, 1, dtype, _sem.RoundingMode.RNE, _sem.SaturationMode.IEEE_OVERFLOW)


def semantic_kind(node: Node) -> str:
    ex = node.execution
    fam, sem = ex.fusion.fusion_role.text_or(node.semantic_kind), unslot(node.semantics)
    if isinstance(sem, _sem.VectorSemantics) and len(sem.terms) == 1 and (sem.situ.present or sem.terms[0].operation == "slice"):
        return _t.slot_text(ex.lowering.semantic_family, fam)
    rec, moe, pw, kd = ex.recurrent, ex.moe, ex.pointwise, kernels(node)
    rec_c, attn, nat = unslot(kd.recurrent), unslot(_t.attention_geometry(node)), _t.native_kind(node)
    if (
        fam not in _SEM_SPECIAL_FAMS and not rec.state_contract.present
        and not moe.megamoe_geometry.present and not moe.ffn_role.present
        and rec_c is None and attn is None and not nat
    ):
        return fam
    rules: tuple[tuple[bool, str], ...] = (
        (rec.state_contract.text_or("") == "state_publish" and rec.recurrent_attention_kind.text_or("") == "gdn", "ssm_state_commit"),
        (moe.megamoe_geometry.present, "megamoe"),
        (rec_c is not None and rec_c.variant == "recover_ssm_commit", "recover_ssm"),
        ((attn is not None and attn.prolog.present) or fam == "mla_prolog_composite" or nat in _t.MLA_PROLOG_NATIVE_KINDS, "mla_prolog"),
        (nat == "InplacePartialRotaryMul", "inplace_partial_rotary_mul"),
        (fam == "topk" and not _t.is_router_topk_stage(node) and (kd.routing.present or moe.score_function.present or "moegating" in nat.lower()),
         "moe_gating_topk_hash" if nat == cann_symbols.MoeGatingTopKHash else "moe_gating_topk"),
        (moe.ffn_role == _S_SHARED_JOIN or (fam == "elementwise" and moe.correction_bias_elements.present), "add"),
        (moe.ffn_role == _S_SHARED_GATE
         or (fam == "elementwise" and (moe.routed_scaling_factor.present or pw.normalization == _S_INV_SQRT)), "mul"),
        (fam == "elementwise" and ex.speculation.draft_vocab_size.present, "state_scatter"),
        (fam == "elementwise" and pw.norm_type == _S_RMSNORM and pw.gate_present.value_or(False), "gated_rmsnorm"),
        (fam == "elementwise" and not nat and ((rec_c is not None and rec_c.causal_conv.present) or rec.kernel_width.present), "short_convolution"),
        (fam == "kv_compress_epilog" and not ex.attention.direct_cache_write.value_or(False)
         and not ex.attention.cache_epilog.present and not nat, "cache_store"),
        (fam == "recurrent_scan" and nat == "RecurrentKda", "kda"),
        (fam == "copy" and kd.state_shape.present, "tensor_select"),
        (fam == "attention" and attn is not None and attn.variant in {"paged_mla", "flash_mla"}, "paged_mla"),
        (fam == "attention" and (ex.lowering.program_kind.text_or("") in _MLA_LATENT_PKS
         or kd.mla_attention_mode.present or (attn is not None and attn.mla.present)), "mla"),
        (fam == "multiply", "mul"),
    )
    return next((tgt for ok, tgt in rules if ok), fam)


def _quant_plane(
    dtype: _b.DTypeCode, scale: str = "", *, group_size: int = 0, layout: str = "", granularity: str = "", zero_point: str = ""
) -> _sem.QuantPlaneSpec:
    sc_dt = slot_if(bool(scale and scale != "none"), semantic_dtype(scale, _b.DTypeCode.FP32))
    scheme: _QuantSch = (
        "mx_block" if dtype in {_b.DTypeCode.MXFP4, _b.DTypeCode.MXFP8}
        else "per_group" if group_size
        else lookup_or(_QUANT_SCHEME, granularity, "per_tensor" if sc_dt.present else "unquantized")
    )
    stor: _QuantStor = "packed_int4x2" if dtype == _b.DTypeCode.INT4 else lookup_or(_QUANT_STORAGE, layout, "nd")
    return _sem.QuantPlaneSpec(
        scheme, dtype, sc_dt, slot_if(bool(zero_point), semantic_dtype(zero_point)),
        slot_if(bool(group_size), -1), group_size=slot_if(bool(group_size), group_size), storage_format=stor,
    )


def _packed_subregions(node: Node) -> tuple[_sem.PackedSubregionSpec, ...]:
    slices, (_, n_dim, _) = node.ports.packed_projection_slices, _t.typed_matrix_mnk(node)
    stride = n_dim if (n_dim > 0 and any(p.port.value in {"f_a", "g_a"} for p in slices)) else max((p.columns.stop for p in slices), default=0)
    return tuple(
        _sem.PackedSubregionSpec(operator_choice(role, _PACKED_ROLES), -1, 1, stride, p.columns.start, p.columns.stop - p.columns.start)
        for p in slices if (role := p.port.value) in _PACKED_ROLES and 0 <= p.columns.start < p.columns.stop
    )


_AlgSlot: TypeAlias = Slot[_sem.OpAlgebraicSemantics]


@dataclass(frozen=True, slots=True)
class _AlgCtx:
    node: Node
    family: str
    cache: _t.CacheAbi
    layer: LayerPlan | None
    vocab: int
    spec: int


def _linear_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, fam = ctx.node, ctx.family
    q, ex, mat = node.quant, node.execution, _t.matrix_execution(node)
    dt, acc = semantic_dtype(node_dtype(node)), q.accum_dtype.value_or(_b.DTypeCode.FP32)
    act = semantic_dtype(q.input_format.text_or(""), q.input_dtype.value_or(dt))
    wt = semantic_dtype(q.weight_format.text_or(""), q.weight_dtype.value_or(dt))
    out = semantic_dtype(q.output_format.text_or(""), q.output_dtype.value_or(dt))
    grouped = (
        mat.grouped.present or mat.group_list_values.present
        or bool(node.sharding.group_rows or ex.lowering.matrix_group_rows)
        or fam in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"}
    )
    ta, tb = _t.matrix_transposes(node)
    bias = ex.pointwise.bias.value_or(False)
    act_p = _quant_plane(
        act, q.activation_scale_format.text_or(q.scale_format.text_or("")),
        group_size=q.activation_group_size.value_or(0),
        granularity="per_token" if q.activation_quant_mode.value_or("none") == "dynamic_per_token" else "",
    )
    wb, bak, mx_q = q.weight_block.value_or(()), unslot(mat.backing), unslot(mat.mx_quant)
    wt_p = _quant_plane(
        wt, q.weight_scale_format.text_or(""), group_size=wb[-1] if wb else q.group_size.value_or(0),
        layout=node.ports.layout_b.value_or(q.weight_layout.value_or("ND")),
        granularity=q.scale_granularity.text_or(""), zero_point=bak.weight_offset_format.text_or("") if bak else "",
    )
    epi: tuple[tuple[bool, _EpilogueStep], ...] = (
        (bias, "bias"), (act_p.scale_dtype.present or wt_p.scale_dtype.present, "scale"),
        (fam == "dequant_swiglu_quant" or (mx_q is not None and mx_q.epilogue_activation == "swiglu"), "activation"),
    )
    g_mode: Literal["none", "batched", "grouped"] = "grouped" if grouped else ("batched" if fam == "batch_matmul" else "none")
    gl_enc: Literal["none", "cumsum", "count", "key_value"] = mat.grouped.value.group_list_type if mat.grouped.present else ("cumsum" if grouped else "none")
    return Slot.of(_sem.LinearSemantics(
        transpose_a=ta, transpose_b=tb, has_bias=bias, accum_dtype=acc, reduction=reduction_spec(acc),
        epilogue_order=tuple(s for ok, s in epi if ok), group_mode=g_mode, group_list_encoding=gl_enc,
        act_quant=act_p, weight_quant=wt_p, bias_quant=slot_if(bias, _quant_plane(acc)),
        output_quant=_quant_plane(out), packed_subregions=_packed_subregions(node),
    ))


def _attention_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, fam, cache, ly = ctx.node, ctx.family, ctx.cache, ctx.layer
    attn, geo = node.execution.attention, unslot(_t.attention_geometry(node))
    l_lat, l_rope, l_nope, l_qr, l_win, l_nc, l_v = (
        (ly.kv_lora_rank, ly.qk_rope_head_dim, ly.qk_nope_head_dim, ly.q_lora_rank, ly.window, ly.noncausal_attention, ly.v_head_dim)
        if ly is not None else (0, 0, 0, 0, 0, False, 0)
    )
    _, _, gh, gw, _ = _t.typed_attention_geometry_tuple(node)
    pre = _is_prefill_role(node)
    lay: str
    if geo is not None:
        mla, paged, par = unslot(geo.mla), unslot(geo.paged), unslot(geo.cp)
        heads, width, kv_heads = geo.num_q_heads, geo.head_dim, geo.num_kv_heads
        window, causal, lay, geo_kv, v_dim = geo.window_size, geo.causal, geo.kv_layout, geo.kv_dtype, geo.v_head_dim
        is_mla = bool(mla or attn.kv_lora_rank.value_or(l_lat) or fam in _t.MLA_FAMILIES)
        sparse = attn.indexed_attention_geometry.present or geo.variant in {"dsa_sparse_mla", "mqsmla_v41", "sharedkv"}
    else:
        mla = paged = par = None
        latent_tmp = attn.kv_lora_rank.value_or(l_lat)
        is_mla = bool(latent_tmp or fam in _t.MLA_FAMILIES)
        heads = attn.heads.value_or(node.sharding.local_heads.value_or(gh))
        width = attn.head_dim.value_or(gw)
        kv_heads = attn.kv_heads.value_or(node.ports.kv_ports[0].heads if node.ports.kv_ports else (1 if is_mla else heads))
        window, causal = l_win, not attn.noncausal.value_or(_t.is_vision_attention(node) or l_nc)
        view_lay = attn.attention_tensor_view.value_or(_t.EMPTY_VIEW).kv_layout.value_or(cache.kv_layout)
        lay, geo_kv = (attn.kv_layout.value if attn.kv_layout.present else view_lay), cache.main_kv_dtype
        v_dim = attn.v_head_dim.value_or(attn.value_head_dim.value_or(l_v or width))
        sparse = attn.indexed_attention_geometry.present
    if mla is not None:
        latent, rope, nope, q_rank, absorbed = mla.kv_lora_rank, mla.qk_rope_head_dim, mla.qk_nope_head_dim, mla.q_lora_rank, mla.absorbed
    else:
        latent, rope, q_rank = attn.kv_lora_rank.value_or(l_lat), attn.rotary_dim.value_or(l_rope), l_qr
        nope, absorbed = (l_nope if is_mla else 0) or max(0, width - rope), not attn.unabsorbed_mla_prefill.value_or(pre)
    c_dt = node.quant.kv_cache_dtype.value_or(semantic_dtype(geo_kv))
    if (rep := unslot(attn.cache_format)) is not None:
        kp = _quant_plane(rep.dtype, rep.scale_dtype.text_or(""), group_size=rep.group_size.value_or(0), layout=lay)
    else:
        kp = _quant_plane(c_dt, layout=lay)
    kv_m = {p.port.value: p.dtype for p in node.ports.kv_ports}
    k_dt, v_dt = kv_m.get("key") or kv_m.get("k"), kv_m.get("value") or kv_m.get("v")
    vp = replace(kp, storage_dtype=v_dt) if v_dt is not None else kp
    kp = replace(kp, storage_dtype=k_dt) if k_dt is not None else kp
    pcp, dcp, zz = (
        (par.pcp_degree, par.dcp_degree, par.dual_chunk_load_balanced) if par is not None
        else (node.sharding.pcp.value_or(1), node.sharding.dcp_degree.value_or(1), False)
    )
    cp: Slot[_sem.ContextParallelSemantics] = EMPTY_SLOT
    if max(pcp, dcp) > 1:
        cp_lay: Literal["contiguous_prefix", "ring_zigzag", "kv_head_striped"] = (
            "ring_zigzag" if zz else ("kv_head_striped" if dcp > 1 else "contiguous_prefix")
        )
        cp_msk: Literal["none", "varlen_prefix", "diagonal_two_chunk"] = (
            "diagonal_two_chunk" if zz else ("varlen_prefix" if causal else "none")
        )
        ord_k = _sem.ReductionOrderKind.CROSS_RANK_RING if pcp > 1 else _sem.ReductionOrderKind.CROSS_RANK_TREE
        cp = Slot.of(_sem.ContextParallelSemantics(pcp, dcp, cp_lay, reduction_spec(order=ord_k), cp_msk))
    owner = ly.kv_owner_layer_id if ly is not None and ly.kv_owner_layer_id >= 0 else node.layer_idx
    forms: tuple[tuple[bool, Literal["mha_gqa", "sparse_dsa_mla", "mla_absorbed_decode", "mla_lora_q", "mla_direct_q"]], ...] = (
        (not is_mla, "mha_gqa"), (sparse, "sparse_dsa_mla"), (absorbed and not pre, "mla_absorbed_decode"), (bool(q_rank), "mla_lora_q"),
    )
    a_form: Literal["mha_gqa", "sparse_dsa_mla", "mla_absorbed_decode", "mla_lora_q", "mla_direct_q"] = next((f for ok, f in forms if ok), "mla_direct_q")
    m_kind: Literal["none", "causal", "sliding_window"] = "none" if not causal else ("sliding_window" if window else "causal")
    is_pg = paged is not None or lay.startswith("PA_") or attn.attention_tensor_view.value_or(_t.EMPTY_VIEW).block_table.present
    return Slot.of(_sem.AttentionSemantics(
        a_form, heads, kv_heads, nope, rope, v_dim, slot_if(bool(latent), latent),
        attn.softmax_scale.value_or(1 / sqrt(max(1, nope + rope))), reduction_spec(), m_kind,
        slot_if(bool(window), window), paged is not None and paged.has_sinks,
        "paged_slot_index" if is_pg else "contiguous_offset", kp, vp, owner, cp,
    ))


def _recurrent_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, fam, cache, ly = ctx.node, ctx.family, ctx.cache, ctx.layer
    ex, kd = node.execution, kernels(node)
    rec, decl = ex.recurrent, unslot(kd.recurrent)
    gdn, kda, conv = (unslot(decl.gdn), unslot(decl.kda), unslot(decl.causal_conv)) if decl else (None, None, None)
    is_conv, pre = conv is not None or fam in _t.CONVOLUTIONS, _is_prefill_role(node)
    mech = rec.recurrent_attention_kind.text_or(ly.attention if ly else fam)
    heads = ex.attention.heads.value_or(node.sharding.local_heads.value_or(ly.linear_heads if ly else 0))
    kh = kd.key_heads.value_or(heads)
    if gdn is not None:
        q, k, v, dk, dv = gdn.hq, gdn.hk, gdn.hv, gdn.dk, gdn.dv
    elif kda is not None:
        q, k, v, dk, dv = kda.heads, kda.key_heads, kda.heads, kda.dk, kda.dv
    else:
        q, k, v = kh, kh, heads
        dk = rec.dk.value_or(ly.linear_key_head_dim if ly else 0)
        dv = rec.dv.value_or(ly.linear_head_dim if ly else 0)
    is_kda, is_mamba = kda is not None or mech == "kda", mech in {"mamba", "ssm"}
    st_dt = node.quant.state_dtype.value_or(semantic_dtype(decl.state_dtype if decl and decl.state_dtype else cache.mamba_ssm_state_dtype, _b.DTypeCode.FP32))
    state: Slot[_sem.RecurrentStatePlaneSpec] = EMPTY_SLOT
    if not is_conv and v and dk and dv:
        st_k: Literal["gdn_recurrent_ssm", "kda_recurrent_ssm", "mamba_ssm"] = (
            "kda_recurrent_ssm" if is_kda else ("mamba_ssm" if is_mamba else "gdn_recurrent_ssm")
        )
        state = Slot.of(_sem.RecurrentStatePlaneSpec(st_k, (v, dv, dk) if rec.state_layout.value_or("V,K") == "V,K" else (v, dk, dv), st_dt, node.layer_idx))
    sh, hist = node_shape(node), rec.history_shape.value_or(())
    kw, cw = (conv.kernel_width, conv.channels) if conv is not None else (rec.kernel_width.value_or(ly.conv_kernel if ly else 0), sh[-1] if sh else 0)
    h_sh = hist[-_t.RANK_2:] if len(hist) >= _t.RANK_2 else (max(0, kw - 1), cw)
    cst_dt = semantic_dtype(ly.conv_state_dtype if ly else cache.mamba_conv_state_dtype)
    conv_st = slot_if(is_conv and bool(kw), _sem.RecurrentStatePlaneSpec("short_conv_window", h_sh, cst_dt, node.layer_idx))
    forms: tuple[tuple[bool, Literal["short_conv_only", "kda_chunk", "mamba2_ssd", "gdn_chunk_delta", "gdn_recurrent_step"]], ...] = (
        (is_conv, "short_conv_only"), (is_kda, "kda_chunk"), (is_mamba, "mamba2_ssd"), (pre, "gdn_chunk_delta"),
    )
    return Slot.of(_sem.RecurrentSemantics(
        next((f for ok, f in forms if ok), "gdn_recurrent_step"), q, k, v, dk, dv,
        slot_if(bool(kw), kw), rec.wy_cube_speculative_verify.value_or(False) or (pre and gdn is not None), state, conv_st,
    ))


def _moe_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, fam, ly = ctx.node, ctx.family, ctx.layer
    moe = node.execution.moe
    real, rt = unslot(moe.routing_realization), unslot(kernels(node).routing)
    rt_exp, rt_tk, rt_grp, rt_gt, rt_cb, rt_rn, rt_rsf = (
        (rt.num_experts, rt.top_k, rt.group_count, rt.group_topk, rt.has_correction_bias, rt.renormalize, rt.routed_scaling_factor)
        if rt is not None else (0, 1, 1, 1, False, bool(ly.router_norm_topk) if ly else False, 1.0)
    )
    exps = moe.num_experts.value_or(real.num_logical_experts if real else (rt_exp or (ly.num_experts if ly else 0)))
    top_k = moe.top_k.value_or(real.top_k if real else (rt.top_k if rt else (ly.top_k if ly else 1)))
    score = moe.score_function.text_or(ly.router_mode if ly else "softmax")
    s_fn, grps = _t.lookup_typed(_SCORE_FN_MAP, score, "softmax"), moe.groups.value_or(rt_grp)
    corr = moe.correction_bias_elements.value_or(0) > 0 or rt_cb
    is_hash = (
        moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"}
        or (fam == "moe_gating_topk_hash" and moe.score_function.text_or("") != "sqrtsoftplus")
    )
    sel: _sem.MoeSelector = (
        _sem.HashTableIdSelector(hash_modulus=exps, top_k=top_k) if is_hash
        else _sem.GroupedTopkScoreSelector(
            score_fn=s_fn, num_expert_groups=grps, topk_group=moe.group_topk.value_or(rt_gt),
            use_correction_bias=corr, top_k=top_k,
        ) if grps > 1 and s_fn != "identity"
        else _sem.TopkScoreSelector(score_fn=s_fn, use_correction_bias=corr, top_k=top_k)
    )
    renorm = moe.renorm.value_or(rt_rn)
    phases: tuple[tuple[bool, Literal["gate_select", "permute_pack", "dispatch_comm", "combine_comm", "unpermute_unpack"]], ...] = (
        (fam == "moe_unpermute_finalize" or _t.is_route_unpack_op(node), "unpermute_unpack"),
        (fam in {"moe_init_routing", "moe_group_list"} or _t.is_route_pack_op(node), "permute_pack"),
        (fam in _MOE_COMM_FAMS and _t.is_ep_combine_op(node), "combine_comm"),
        (fam in _MOE_COMM_FAMS, "dispatch_comm"),
    )
    return Slot.of(_sem.MoeRoutingSemantics(
        next((p for ok, p in phases if ok), "gate_select"), exps, real.num_physical_experts if real else exps,
        _t.transport(node).representative_expert_ids.value_or(()), sel,
        _sem.ExpertLogitWeightLaw(
            score_fn="sqrtsoftplus" if score in {"hash", "sqrtsoftplus"} else s_fn, renormalize_selected=renorm,
            denom_mode="plain_sum" if renorm else "none", routed_scaling_factor=moe.routed_scaling_factor.value_or(rt_rsf),
        ),
        moe.zero_experts.value_or(0),
    ))


def _collective_algebra(node: Node, fam: str, group: _t.CommSlot) -> _sem.CollectiveSemantics:
    decl, sh = _t.collective(node), node.sharding
    proto = unslot(decl.protocol)
    fb_k: str = str(proto.collective) if proto else lookup_or(_t.COLLECTIVE_FAMILY_ALIASES, fam, fam)
    kind = sh.collective.text_or(decl.collective_op.text_or(fb_k))
    peer, mat = unslot(sh.peer_traffic), (proto.payload_matrix_bytes if proto else ())
    if not mat and peer is not None and kind == "alltoallv":
        mat = tuple(row.payload_bytes for row in peer.rows)
        if peer.direction == "transpose" and mat:
            mat = tuple(tuple(row[c] for row in mat) for c in range(len(mat[0])))
    c_axis = _t.axis(node) or ("pp" if fam == "pp_p2p" else "world")
    steps_n = sh.steps.value + 1 if sh.steps.present else 0
    fb_ranks = sh.group_ranks or decl.explicit_group_ranks.value_or(tuple(range(sh.comm_group_size.value_or(steps_n))))
    ord_k = _sem.ReductionOrderKind.CROSS_RANK_RING if (proto is None or proto.algorithm in {"auto", "ring"}) else _sem.ReductionOrderKind.CROSS_RANK_TREE
    red_dt = node.quant.accum_dtype.value_or(node.quant.comm_dtype.value_or(semantic_dtype(node_dtype(node))))
    return _sem.CollectiveSemantics(
        collective_kind=operator_choice(kind if kind in _t.COLLECTIVES else "direct_peer", _COLL_KINDS),
        comm_domain=c_axis if _t.is_mesh_axis(c_axis) else "custom_subgroup",
        ordered_group_ranks=group.value.ranks if group.present else fb_ranks,
        reduction=slot_if(kind in {"allreduce", "reduce_scatter"}, reduction_spec(red_dt, order=ord_k)),
        peer_bytes_matrix=tuple(tuple(round(sz) for sz in row) for row in mat),
    )


def _pointwise_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, fam = ctx.node, ctx.family
    pw, q = node.execution.pointwise, node.quant
    fb: _PwKind = _t.lookup_typed(_PW_BY_FAM, fam, "pointwise")
    kind: _PwKind = (
        ("add_rmsnorm_bias" if pw.norm_has_bias.value_or(False) else "add_rmsnorm")
        if fam in {"add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant"} else fb
    )
    norm, act, dt = kind not in {"pointwise", "cast"}, pw.activation.text_or(fam), semantic_dtype(node_dtype(node))
    act = "silu" if act == "swish" else act
    return Slot.of(_sem.NormPointwiseSemantics(
        kind, pw.norm_eps, pw.norm_weight_offset.value_or(0.0), pw.norm_has_weight.value_or(norm),
        pw.norm_has_bias.value_or(False), "pre_add_emit_both" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "none",
        "norm_before_gate" if kind == "gated_rmsnorm" else "none",
        slot_if(norm, reduction_spec(q.accum_dtype.value_or(_b.DTypeCode.FP32))),
        _sem.ActivationScalarSpec(operator_choice(act, _ACT_KINDS) if act in _ACT_KINDS else "none"),
        slot_if(kind == "cast", _sem.CastConversionSpec(
            q.input_dtype.value_or(semantic_dtype(q.input_format.text_or(""), dt)),
            q.output_dtype.value_or(semantic_dtype(q.output_format.text_or(""), dt)),
            _sem.RoundingMode.RNE, _sem.SaturationMode.IEEE_OVERFLOW,
        )),
    ))


def _indexer_algebra(ctx: _AlgCtx) -> _AlgSlot:
    node, cache, ly = ctx.node, ctx.cache, ctx.layer
    attn, sh = node.execution.attention, node_shape(node)
    idx_q = _t.typed_input_port_shape(node, frozenset({"q", "query"}))
    td, tr = (sh[-1], prod(sh[:-1])) if sh else (0, 0)
    idim = td if len(sh) == _t.RANK_3 else attn.head_dim.value_or(idx_q[-1] if idx_q else td)
    irows = tr if len(sh) == _t.RANK_3 else attn.query_rows.value_or(idx_q[0] if idx_q else tr)
    geo = sparse_indexer_spec(node, node_dtype(node), idim, irows, cache)
    owner = ly.index_k_owner_layer_id if ly is not None and ly.index_k_owner_layer_id >= 0 else node.layer_idx
    return Slot.of(_sem.SparseIndexerSemantics(
        "quant_lightning_int8" if attn.quant_indexer_work.present or semantic_dtype(geo.query_dtype) == _b.DTypeCode.INT8 else "lightning_fp16",
        geo.index_heads, geo.index_dim, geo.topk_items, geo.manager_block_size, owner, reduction_spec(),
    ))


def _rotary_algebra(ctx: _AlgCtx) -> _AlgSlot:
    sh = node_shape(ctx.node)
    w = (ctx.layer.qk_rope_head_dim if ctx.layer else 0) or (sh[-1] if sh else 0)
    rot = _t.rotary_params(ctx.node, ctx.family, 1, w)
    v_k: Literal["interleaved_1d", "neox_1d"] = "interleaved_1d" if rot.interleaved else "neox_1d"
    return Slot.of(_sem.RotaryPositionalSemantics(v_k, rot.rotary_dim, (rot.rotary_dim,), "cached_cos_sin_index"))


def _transfer_algebra(ctx: _AlgCtx) -> _AlgSlot:
    pl = round(_t.node_link_bytes(ctx.node)) if ctx.family == "cache_transfer" else _t.offload_payload_bytes(ctx.node)
    if pl <= 0:
        return EMPTY_SLOT
    src, dst = lookup_or(_XFER_TIERS, ctx.family, (_sem.MemoryPoolTier.HBM, _sem.MemoryPoolTier.HOST_DRAM))
    return Slot.of(_sem.TransferOffloadSemantics(logical_transfer=_sem.LogicalRegionTransfer(_sem.TransferPlaneKind.KV_CACHE, src, dst, pl, 0, 0)))


def _sampling_algebra(ctx: _AlgCtx) -> _AlgSlot:
    sp = ctx.node.execution.speculation
    props, rng = sp.draft_proposal_tokens.value_or(ctx.spec), sp.consumes_rng.value_or(False)
    draft = ctx.node.speculative_role.value_or("none") == "draft_step" or ctx.node.role == "draft"
    if not (draft or props):
        return EMPTY_SLOT
    ph: Literal["draft_propose", "rejection_resample", "target_verify"] = (
        "draft_propose" if draft else ("rejection_resample" if ctx.family == "acceptance" else "target_verify")
    )
    bonus: Literal["none", "target_sample", "target_greedy"] = "none" if draft else ("target_sample" if rng else "target_greedy")
    return Slot.of(_sem.SpeculationSamplingSemantics(phase=ph, consumes_rng=rng, bonus_token_policy=bonus, num_speculative_tokens=props))


def _embedding_algebra(ctx: _AlgCtx) -> _AlgSlot:
    tw = ctx.node.execution.token_work
    v = tw.vocab_size.value_or(ctx.node.execution.speculation.draft_vocab_size.value_or(ctx.vocab))
    return Slot.of(_sem.EmbeddingSemantics(
        vocab_start_index=0, vocab_end_index=v, padding_width=max(0, tw.vocab_padded_size.value_or(v) - v),
        is_output_head=ctx.family == "logits",
    ))


def _aux_algebra(ctx: _AlgCtx) -> _AlgSlot:
    tw = ctx.node.execution.token_work
    if ctx.family == "engram_gather" and tw.table_id.present:
        return Slot.of(_sem.AuxiliaryModelSemantics(aux_kind="engram_lookup"))
    if ctx.family == "vision_patch_embed" and tw.patch_embed_kind.present:
        return Slot.of(_sem.AuxiliaryModelSemantics(aux_kind="vit_patch_conv"))
    return slot_if(ctx.family == "vision_projector", _sem.AuxiliaryModelSemantics(aux_kind="vit_merger"))


_AlgFn = Callable[[_AlgCtx], _AlgSlot]
_ALG_GROUPS: Final[tuple[tuple[Iterable[str], _AlgFn], ...]] = (
    (_ATTN_ALG_FAMS, _attention_algebra), (_t.INDEXER_FAMILIES, _indexer_algebra),
    (_ROT_ALG_FAMS, _rotary_algebra), (_t.RECURRENT_FAMILIES, _recurrent_algebra),
    (_t.ROUTING_FAMILIES, _moe_algebra), (_XFER_ALG_FAMS, _transfer_algebra),
    (("sampling", "acceptance"), _sampling_algebra), (("embedding", "logits"), _embedding_algebra),
    (("engram_gather", "vision_patch_embed", "vision_projector"), _aux_algebra),
    (_LIN_ALG_FAMS, _linear_algebra)
)
_ALGEBRA_BY_FAMILY: Final[Mapping[str, _AlgFn]] = MappingProxyType({k: fn for keys, fn in _ALG_GROUPS for k in keys})


def algebraic_semantics(
    node: Node, cache: _t.CacheAbi, layer: LayerPlan | None = None,
    vocab_size: int = 0, speculative_tokens: int = 0, *, comm_group: _t.CommSlot = EMPTY_SLOT
) -> _AlgSlot:
    if node.semantics.present:
        sem = node.semantics.value
        if isinstance(sem, _sem.CollectiveSemantics) and (
            not sem.ordered_group_ranks
            or (sem.collective_kind in {"allreduce", "reduce_scatter"} and not sem.reduction.present)
            or (sem.collective_kind == "alltoallv" and not sem.peer_bytes_matrix)
        ):
            derived = _collective_algebra(node, semantic_kind(node), comm_group)
            return Slot.of(replace(
                sem, ordered_group_ranks=sem.ordered_group_ranks or derived.ordered_group_ranks,
                reduction=first_slot(sem.reduction, derived.reduction),
                peer_bytes_matrix=sem.peer_bytes_matrix or derived.peer_bytes_matrix,
            ))
        return node.semantics
    fam = semantic_kind(node)
    ctx = _AlgCtx(node, fam, cache, layer, vocab_size, speculative_tokens)
    if _t.is_vision_attention(node):
        return _attention_algebra(ctx)
    if fam in _ALGEBRA_BY_FAMILY:
        return _ALGEBRA_BY_FAMILY[fam](ctx)
    if _t.axis(node) == "ep" and fam in _t.COLLECTIVES and (node.execution.moe.routing_realization.present or node.execution.moe.moe_transport_kind.present):
        return _moe_algebra(ctx)
    if fam in _t.COLLECTIVES | _t.OTHER_COLLECTIVES:
        return Slot.of(_collective_algebra(node, fam, comm_group))
    if _t.is_matrix(fam, node):
        return _linear_algebra(ctx)
    return _pointwise_algebra(ctx) if fam in _PW_ALG_FAMS else EMPTY_SLOT


_CACHE_STORE_SK = frozenset({"view", "cache_store", "kv_cache_write", "indexer_quant_cache"})


def _derive_cache_store_kind(node: Node, plane_count: Slot[int], nk: Slot[_dt.SymbolName]) -> Slot[op_enums.CacheStoreKind]:
    sk = node.semantic_kind
    if sk not in _CACHE_STORE_SK:
        return EMPTY_SLOT
    attn, oid = node.execution.attention, node.op_id
    gqa = sk == "cache_store" and attn.cache_kind == Slot.of("gqa")
    names = frozenset(p.port.value for p in node.ports.kv_ports) if gqa else frozenset()
    rules: tuple[tuple[bool, op_enums.CacheStoreKind], ...] = (
        (sk == "view" and attn.cache_kind == Slot.of("index_store") and attn.valid_store_rows == Slot.of(0), "dsa_index_carry"),
        (sk == "cache_store" and (nk == Slot.of(_KEYPOOL_WRITE_SYM) or oid.endswith(_KEYPOOL_SUFFIXES)), "keypool_dual"),
        (gqa and ({"key", "value"} <= names or plane_count == Slot.of(_GQA_DUAL_KV_PLANES)), "gqa_kv"),
        (gqa and (names == {"key"} or oid.endswith(".cache_key")), "gqa_key"),
        (gqa and (names == {"value"} or oid.endswith(".cache_value")), "gqa_value"),
        (gqa and oid.endswith(_GQA_CACHE_SUFFIXES), "gqa_kv"),
        (sk == "kv_cache_write" and nk == Slot.of(_QSA_STORE_SYM), "qsa_index_dual"),
        (sk == "indexer_quant_cache" and not nk.present and attn.valid_store_rows.present, "region_summary_dual"),
    )
    return next((Slot.of(k) for ok, k in rules if ok), EMPTY_SLOT)


def _derive_barrier_role(node: Node) -> Slot[op_enums.BarrierRole]:
    if node.semantic_kind != "barrier":
        return EMPTY_SLOT
    if node.op_id.endswith(".kv_cache_ready"):
        return Slot.of("kv_cache_ready")
    if _t.is_draft_context_query_ready(node):
        return Slot.of("draft_ready")
    return slot_if(node.layer_idx == -1 and _t.node_deps(node) == ("iteration_input",), "input_ready")


def _pos(value: int) -> Slot[int]:
    return slot_if(value > 0, value)


def _norm_num_fmt(dt: _b.DTypeCode) -> op_enums.NumericFormat:
    return op_enums.parse_numeric_format(dt.value)


def logical_attributes(node: Node, cache: _t.CacheAbi) -> _od.LogicalOpAttributes:
    """Project a LogicalOpNode onto its LogicalOpAttributes and SourceLogicalAbi."""
    ex, q, sh, kd = node.execution, node.quant, node.sharding, kernels(node)
    attn, low, moe, pw, rec = ex.attention, ex.lowering, ex.moe, ex.pointwise, ex.recurrent
    geo, megamoe = unslot(_t.attention_geometry(node)), moe.megamoe_geometry.value_or(_t.EMPTY_FUSED_EXPERT_GEOMETRY)
    num_toks, loc_h, h_dim = ex.token_work.tokens, sh.local_heads, attn.head_dim
    if node.semantic_kind in {"attention", "gqa"}:
        shape = node_shape(node)
        if len(shape) == _t.RANK_4:
            num_toks, loc_h, h_dim = Slot.of(shape[0]), Slot.of(shape[_t.RANK_2]), Slot.of(shape[_t.RANK_3])
        else:
            rt, _, ht, wt, _ = _t.typed_attention_geometry_tuple(node) if not num_toks.present and node.ports.tensor_inputs else (0, 0, 0, 0, 0)
            num_toks, h_dim = first_slot(_pos(rt), num_toks), first_slot(h_dim, _pos(wt))
            loc_h = first_slot(loc_h, _pos(ht), attn.heads, _pos(geo.num_q_heads) if geo else EMPTY_SLOT)
    g_axis = first_slot(sh.group_axis, sh.comm_axis)
    norm_off = first_slot(pw.norm_weight_offset, slot_if(node.semantic_kind == "rmsnorm" and bool(pw.hc_mult.value_or(0) and pw.hidden_size.value_or(0)), 1.0))
    bf16_single = (
        node.semantic_kind in {"cache_store", "kv_store", "kv_compress_epilog"}
        and not node.ports.kv_ports and not attn.direct_cache_write.value_or(False) and node_dtype(node) == "bf16"
    )
    planes = first_slot(slot_if(bf16_single, 1), attn.kv_plane_count, slot_if(attn.cache_kind.text_or("") in {"index_store", "index_scale_store"}, 1))
    seq_cnt = Slot.of(len(kd.sequence_lengths.value)) if kd.packed_gdn_decode_inputs.value_or(False) and kd.sequence_lengths.present else EMPTY_SLOT
    nk = first_slot(
        low.native_kind,
        slot_if(node.semantic_kind == "elementwise" and rec.batch_chunk_norm.present, _dt.SymbolName("l2norm_fwd")),
        slot_if(node.semantic_kind == "elementwise" and moe.ffn_role == Slot.of("route_normalize"), _dt.SymbolName("RealDiv")),
    )
    v_kind, rec_v, tr, ncall = _t.native_view_kind(node), unslot(kd.recurrent), _t.transport(node), unslot(low.native_call)
    conv, kda = (unslot(rec_v.causal_conv), unslot(rec_v.kda)) if rec_v else (None, None)
    c_sr, c_hs, c_kw = (_pos(conv.state_rows), _pos(conv.state_history_slots), _pos(conv.kernel_width)) if conv else (EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT)
    disp, stage = unslot(tr.moe_dispatch), (tr.mc2_phase.value.kind if tr.mc2_phase.present else EMPTY_SLOT)
    d_stg, d_dq, d_lora, d_alg = (
        (Slot.of(op_enums.parse_comm_stage(disp.stage)), Slot.of(disp.comm_quant_mode > 0), Slot.of(disp.has_lora), Slot.of(disp.mc2_comm_alg))
        if disp is not None else (EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT)
    )
    sel_or, spec = attn.indexed_attention_geometry.value_or(_t.EMPTY_INDEX), ex.speculation
    m_val, d_val = q.comm_quant_mode.value_or(""), q.dispatch_quant_mode.value_or("")
    comm_qm = Slot.of(int(m_val)) if m_val.isdecimal() else native_mc2_quant_mode(tr.mc2_phase)
    disp_qm = Slot.of(int(d_val)) if d_val.isdecimal() else EMPTY_SLOT
    nat_nk: Slot[_dt.SymbolName] = EMPTY_SLOT
    norm_go: Slot[float] = EMPTY_SLOT
    samp_rng: Slot[bool] = EMPTY_SLOT
    samp_k: Slot[int] = EMPTY_SLOT
    lin_ta: Slot[bool] = EMPTY_SLOT
    lin_tb: Slot[bool] = EMPTY_SLOT
    match unslot(node.semantics):
        case _sem.NormPointwiseSemantics() as v_norm:
            nat_nk, norm_go = nk, Slot.of(v_norm.gamma_offset)
        case _sem.SpeculationSamplingSemantics() as v_samp:
            samp_rng, samp_k = Slot.of(v_samp.consumes_rng), Slot.of(v_samp.num_speculative_tokens)
        case _sem.LinearSemantics() as v_lin:
            lin_ta, lin_tb = Slot.of(v_lin.transpose_a), Slot.of(v_lin.transpose_b)
    is_mla_fb = slot_if(node.semantic_kind in {"attention", "mla"} and attn.kv_lora_rank.present, True)
    if geo is not None:
        is_mla_s = Slot.of(geo.mla.present or geo.variant in _MLA_VARIANTS) if geo.variant else is_mla_fb
        mrv2_s, win_s, kvh_s, causal_s = slot_if(geo.variant == "flash_mla", True), Slot.of(geo.window_size > 0), Slot.of(geo.num_kv_heads), Slot.of(geo.causal)
        max_q_s: Slot[int] = Slot.of(max((qq for qq, _ in geo.sequences), default=geo.query_tokens))
        gqa_r_s: Slot[int] = Slot.of(geo.num_q_heads // geo.num_kv_heads) if geo.num_kv_heads else EMPTY_SLOT
        prolog_lr: Slot[int] = Slot.of(geo.prolog.value.kv_lora_rank) if geo.prolog.present else EMPTY_SLOT
        paged_ps: Slot[int] = Slot.of(geo.paged.value.page_size) if geo.paged.present else EMPTY_SLOT
        ch_sha: Slot[str] = (
            Slot.of(_hc.canonical_sha256(tuple(p.to_dict() for p in geo.channel_quantization.value)))
            if geo.channel_quantization.present else EMPTY_SLOT
        )
    else:
        is_mla_s, mrv2_s, win_s, causal_s = is_mla_fb, EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
        max_q_s = gqa_r_s = kvh_s = prolog_lr = paged_ps = EMPTY_SLOT
        ch_sha = EMPTY_SLOT
    cap_or = _t.node_capture(node)
    cap_a, cap_g, cap_p = (
        (cap_or.graph_active_query_rows, cap_or.graph_captured, cap_or.graph_physical_query_rows)
        if node.capture.present else (EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT)
    )
    kind, mx_q, norm_fmt = semantic_kind(node), unslot(_t.matrix_execution(node).mx_quant), q.norm_parameter_dtype.map(_norm_num_fmt)
    is_conv_obl = (
        kd.compression_pool.present or low.kernel == Slot.of(_POOL_KERNEL_SYM)
        or (nk.present and nk.value in _PLE_CONV_SYMS)
        or (node.semantic_kind == "elementwise" and (ex.fusion.fusion_role == Slot.of("short_convolution") or conv is not None))
    )
    dcp_idx = (
        nk == Slot.of(_dt.SymbolName("VllmAscendQuantLightningIndexerV2"))
        or (nk == Slot.of(_dt.SymbolName(cann_symbols.QuantLightningIndexerV2))
            and any(b.port.value == "index_scales" for b in node.ports.input_bindings.value_or(())))
    )
    kda_pre = (kda is not None and kda.caller_variant == _ls.KdaCallerAbi.PREPROCESSED_FP32.value) or low.implementation.value_or("").endswith("arch35")
    abi = SourceLogicalAbi(
        rope_dim=attn.rotary_dim, rotary_dim=attn.rotary_dim, key_dim=rec.dk, value_dim=rec.dv,
        local_k_heads=kd.key_heads, local_v_heads=attn.heads, state_rows=first_slot(rec.state_rows, c_sr),
        state_history_slots=first_slot(rec.state_history_slots, c_hs), kernel_width=first_slot(rec.kernel_width, c_kw),
        noncausal=attn.noncausal, norm_has_weight=pw.norm_has_weight, packed_elements=q.packed_elements,
        pcp_peer_rows=sh.pcp_peer_rows, correction_bias_elements=moe.correction_bias_elements,
        recurrent_attention_kind=rec.recurrent_attention_kind, moe_transport_kind=moe.moe_transport_kind,
        valid_store_rows=attn.valid_store_rows, region_csa=attn.region_csa, norm_parameter_dtype=norm_fmt,
        graph_active_query_rows=first_slot(cap_a, attn.query_rows), graph_captured=cap_g,
        native_tensor_view_kind=Slot.of(op_enums.parse_attention_view_kind(v_kind)) if v_kind else EMPTY_SLOT,
        is_mla=is_mla_s, mrv2=mrv2_s, native_norm_kind=nat_nk,
        catlass_grouped_gemm=slot_if(_t.matrix_execution(node).catlass_problem.present, True),
        fuse_swiglu_quant=slot_if(bool(ex.fusion.fused_members), "swiglu" in ex.fusion.fused_members and "quantize" in ex.fusion.fused_members),
        windowed=win_s, max_query_tokens=max_q_s, local_gqa_ratio=gqa_r_s, kv_heads=kvh_s,
        kv_lora_rank=first_slot(attn.kv_lora_rank, prolog_lr), page_size=first_slot(attn.page_size, paged_ps),
        pcp=sh.pcp, dcp=sh.dcp_degree, vision_bias_width=kd.vision_bias_width, paired_float_sfa=kd.paired_float_sfa,
        sp=first_slot(sh.sp, slot_if(node.semantic_kind == "pad" and sh.sequence_parallel.present and sh.sequence_parallel.value.enabled, True)),
        native_quantize_and_scatter=attn.direct_cache_write, pcp_restore_idx=sh.pcp_restore,
        candidate_scores_dtype=kd.score_dtype, norm_has_bias=pw.norm_has_bias, reduction_width=pw.reduction_width,
        dcp_int8_indexer_ports=slot_if(dcp_idx, True), active_requests=kd.native_requests,
        token_aligned_rows=ex.token_work.token_aligned_rows, metadata_batch=low.metadata_batch,
        semantic_family=low.semantic_family, swiglu_boundary=swiglu_boundary_logical(node), output_format=q.output_format,
        kernel=first_slot(low.kernel.map(_t.enum_text), Slot.of(ncall.native_kinds[0]) if ncall is not None and len(ncall.native_kinds) == 1 else EMPTY_SLOT),
        activation_group_size=q.activation_group_size, linear_method=q.linear_method, graph_physical_query_rows=cap_p,
        value_head_dim=attn.value_head_dim, scale_count=q.scale_count, moe_comm_method=moe.moe_comm_mode,
        state_dtype=first_slot(q.state_dtype.map(_t.enum_text), Slot.of(rec_v.state_dtype) if rec_v is not None else EMPTY_SLOT),
        comm_stage=first_slot(d_stg, stage), kda_caller=slot_if(kda_pre, _ls.KdaCallerAbi.PREPROCESSED_FP32),
        dispatch_with_quant=d_dq, lora=d_lora, mc2_comm_alg=d_alg,
    )
    has_kpool = attn.pool_key_indexer.present or (attn.packed_cache.present and attn.packed_cache.value.region in {"index_pool", "index_pool_scale"})
    return _od.LogicalOpAttributes(
        abi=Slot.of(abi), activation_kind=pw.activation, barrier_role=_derive_barrier_role(node),
        block_size=first_slot(low.kernel_block_size, ncall.block_size if ncall else EMPTY_SLOT),
        cache_kind=attn.cache_kind, cache_store_kind=_derive_cache_store_kind(node, planes, nk),
        causal=causal_s, comm_dtype=q.comm_dtype, comm_quant_mode=comm_qm, destination_stage=sh.destination_stage,
        dispatch_quant_mode=disp_qm, enable_fused_mc2=first_slot(moe.fused_mc2_level, megamoe.base.effective_enable_fused_mc2),
        ep=first_slot(sh.ep, megamoe.base.world_size), fa_quant_mode=Slot.of(op_enums.parse_fa_quant_mode(cache.fa_quant_mode)),
        group_axis=g_axis, has_bias=pw.bias, head_dim=h_dim, hidden_size=pw.hidden_size, hc_mult=pw.hc_mult,
        has_active_mask=megamoe.base.use_active_mask, kv_dtype=first_slot(q.kv_cache_dtype, Slot.of(cache.main_kv_dtype)),
        kv_plane_count=planes, kv_pointwise_kind=node.kv_pointwise_kind, linear_role=low.linear_role,
        local_q_heads=loc_h, materialization_reason=node.ports.materialization_reason,
        projection_role=low.linear_role if g_axis == Slot.of(_dt.AxisName("local_tp")) else EMPTY_SLOT,
        megamoe_geometry_eligible=slot_if(moe.megamoe_geometry.present, True), native_kind=nk,
        norm_caller_weight_offset=norm_go, norm_weight_dtype=q.norm_weight_dtype, norm_gamma_runtime_format=norm_fmt,
        norm_weight_offset=norm_off, num_experts=moe.num_experts, num_tokens=num_toks,
        prefill_kv_handoff_dtype=cache.prefill_kv_handoff_dtype if node.semantic_kind == "cache_store" else EMPTY_SLOT,
        program_kind=low.program_kind, qk_rope_head_dim=attn.rotary_dim, sequence_count=seq_cnt,
        state_obligation_planes=("conv",) if is_conv_obl else (), vocab_size=ex.token_work.vocab_size,
        sample_probabilistic=samp_rng, k=first_slot(spec.draft_proposal_tokens, samp_k), max_n=spec.prompt_lookup_max,
        history_tokens=attn.context_rows, selection_index_read_bytes=attn.selection_index_read_bytes,
        sfa_dcp_active=sel_or.sharded_indexer, has_kpool_indexer=slot_if(has_kpool, True),
        source_views=node.ports.source_views, transpose_a=lin_ta, transpose_b=lin_tb,
        reduction_kind=Slot.of(_t.collective_reduction(node, kind)) if kind in {"allreduce", "reduce_scatter"} else sh.reduce_op,
        draft_quant_mode=q.linear_method.map(op_enums.parse_linear_quant_method) if node.role == "draft" else EMPTY_SLOT,
        is_act_and_mul=slot_if(mx_q is not None and mx_q.epilogue_activation in {"swiglu", "geglu", "situ"}, True),
        speculative_role=node.speculative_role, top_k=moe.top_k, weight_dtype=q.weight_dtype,
        channel_quantization_sha256=ch_sha,
    )
