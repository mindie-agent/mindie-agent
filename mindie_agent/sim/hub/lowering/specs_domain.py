# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent, MoE routing/dispatch, collective, hyper-connection, and diffusion LeafKernelSpec builders."""
from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.sim.catalog.speculative_state import record_head_bytes
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import feature_plan as _fp
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_contracts as _oc
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.operators.mc2.leaf import Mc2ProtocolDeclaration, native_peer_bytes
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.runtime_contracts import Software

from . import types as _t
from .specs_matrix_attn import make_routing_contract
from .types import RANK_4, Node, RouteSlot, dt_code, kernels, slot_text, unslot

_MAX_EXPLICIT_UNIFORM_ROUTES = 256
_GDN_SHORT_CHUNK_SIZE = 32
_GDN_DEFAULT_CHUNK_SIZE = 64
_EMPTY_VALS: Final[_t.ValuesById] = MappingProxyType({})
_ConvAct: TypeAlias = Literal["none", "silu", "swish"]
_MoeRtVar: TypeAlias = Literal[
    "moe_gating_topk", "moe_gating_topk_hash", "moe_gating_softmax_qwen",
    "moe_init_routing_v2", "moe_init_routing_v3", "moe_group_list", "moe_unpermute_finalize",
]
_MoeNorm: TypeAlias = Literal["softmax", "sigmoid", "noaux_tc", "sqrtsoftplus"]
_MoeDispVar: TypeAlias = Literal[
    "mc2_dispatch", "mc2_combine", "megamoe_fused", "dispatch_ffn_combine", "moe_alltoallv",
    "moe_alltoall", "moe_ep_alltoall_low_latency", "moe_ep_alltoall_normal",
    "moe_allgather_dispatch", "moe_reducescatter_combine",
]
_MoeStage: TypeAlias = Literal["dispatch", "combine", "fused_dispatch_ffn_combine"]
_Mc2Alg: TypeAlias = Literal["default", "fullmesh_v2", "hierarchy"]
_CollOp: TypeAlias = Literal["allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer",]
_CommAxis: TypeAlias = Literal["tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp", "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd",]
_HcclAlg: TypeAlias = Literal["auto", "ring", "hd", "fullmesh", "hierarchy", "nbtree", "direct"]
_HcVar: TypeAlias = Literal["mhc_pre_mix", "mhc_post_mix", "mhc_sinkhorn", "mhc_fused_native", "text_gated_residual", "attn_res_prefix", "engram_gate",]
_DiffVar: TypeAlias = Literal[
    "block_sparse", "rainfusion_attention", "ada_bsa", "eagle_bsa", "eagle_qbsa",
    "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",
]
_DiffAct: TypeAlias = Literal["none", "gelu", "silu", "swiglu"]

_CONV_ACTS: Final[tuple[_ConvAct, ...]] = get_args(_ConvAct)
_MOE_RT_VARS: Final[tuple[_MoeRtVar, ...]] = get_args(_MoeRtVar)
_MOE_NORMS: Final[tuple[_MoeNorm, ...]] = get_args(_MoeNorm)
_MOE_DISP_VARS: Final[tuple[_MoeDispVar, ...]] = get_args(_MoeDispVar)
_MOE_STAGES: Final[tuple[_MoeStage, ...]] = get_args(_MoeStage)
_MC2_ALGS: Final[tuple[_Mc2Alg, ...]] = get_args(_Mc2Alg)
_COLL_OPS: Final[tuple[_CollOp, ...]] = get_args(_CollOp)
_COMM_AXES: Final[tuple[_CommAxis, ...]] = get_args(_CommAxis)
_HCCL_ALGS: Final[tuple[_HcclAlg, ...]] = get_args(_HcclAlg)
_HC_VARS: Final[tuple[_HcVar, ...]] = get_args(_HcVar)
_DIFF_VARS: Final[tuple[_DiffVar, ...]] = get_args(_DiffVar)
_DIFF_ACTS: Final[tuple[_DiffAct, ...]] = get_args(_DiffAct)

HYPER_FAMILIES: Final[frozenset[str]] = frozenset({"attn_res_prefix", "engram_gate", "text_gated_residual", "mhc_pre_mix", "mhc_post_mix", "mhc_sinkhorn",})
_HC_ROLE_VARIANTS = MappingProxyType({
    "pre_fused": "mhc_fused_native", "pre_mix": "mhc_pre_mix", "gate_mix": "mhc_pre_mix",
    "post_mix": "mhc_post_mix", "post_fused": "mhc_post_mix", "post_collapse": "mhc_post_mix",
    "combine": "mhc_post_mix", "combine_norm": "mhc_post_mix", "final_collapse_mix": "mhc_post_mix",
    "sinkhorn": "mhc_sinkhorn", "text_gated_residual": "text_gated_residual",
})


class _HcCollapse(StrEnum):
    NONE = "none"
    POST = "post_collapse"
    FINAL_MIX = "final_mix"
    FINAL_SIGMOID = "final_sigmoid"


_HC_COLLAPSE_MODES = MappingProxyType({
    "post_collapse": _HcCollapse.POST,
    "final_collapse_mix": _HcCollapse.FINAL_MIX,
    "final_collapse_sigmoid": _HcCollapse.FINAL_SIGMOID,
})
_DIFFUSION_SPARSE = frozenset({"block_sparse", "eagle_bsa", "rainfusion_attention", "ada_bsa", "eagle_qbsa",})
DIFFUSION_FAMILIES: Final[frozenset[str]] = _DIFFUSION_SPARSE | {"diffusion", "norm_rope_concat", "adalayernorm", "laurel", "eagle_ffn", "quant_four_over_six_a5",}
_MOE_RT_SELF = frozenset({"moe_group_list", "moe_unpermute_finalize", "moe_gating_topk_hash"})
_MOE_DISPATCH_VARIANTS = MappingProxyType({
    "alltoall": "moe_alltoall", "alltoallv": "moe_alltoallv",
    "allgather": "moe_allgather_dispatch", "reduce_scatter": "moe_reducescatter_combine",
})
_HCCL_ALGO_ALIASES = MappingProxyType({"direct_mesh": "direct", "full_mesh": "fullmesh", "recursive_halving_doubling": "hd",})
_COMPUTE_MX_ALIASES = MappingProxyType({"fp8_e4m3": "mxfp8", "fp4_e2m1": "mxfp4"})


def recurrent_spec(
    node: Node, graph: _t.Graph, runtime: Slot[Software], requests: _t.Requests,
    family: str, rows: int, width: int, dtype: str, speculative: _t.SpecSlot, binding: _t.AbiCap
) -> _ls.RecurrentKernelSpec:
    k_decl = kernels(node)
    if k_decl.recurrent.present:
        declared = replace(k_decl.recurrent.value, speculative=speculative)
        if declared.variant == "recover_ssm_verify" and declared.kda.present:
            kda = declared.kda.value
            record = replace(
                declared.recover_ssm.value, record_dtype=_b.DTypeCode.FP32, kg_dtype=declared.dtype,
                record_bytes_per_token=kda.heads * record_head_bytes(kda.dk, kda.dv, declared.dtype.value),
            )
            declared = replace(declared, recover_ssm=Slot.of(record))
        return declared
    ex, cache, is_conv = node.execution, graph.checkpoint_quant.cache_state_abi, family in _t.CONVOLUTIONS
    rec, attn = ex.recurrent, ex.attention
    op_nm = rec.operation.text_or(slot_text(ex.lowering.native_kind, family))
    prefill = node.role == "prefill" or "prefill" in op_nm.lower()
    views = tuple(v for v in requests if not node.requests or v.request_id in node.requests)
    lengths = (k_decl.lengths.value_or(()) or k_decl.sequence_lengths.value_or(()) or attn.sequence_tokens or tuple(v.q_len for v in views) or (rows,))
    c_idx = tuple(Slot.of(i) if i >= 0 else _ES for i in rec.state_slots)
    if not c_idx and len(views) == len(lengths):
        c_idx = tuple(v.state_slot for v in views)
    hi = unslot(rec.has_initial_state)
    initial = ((hi,) * len(lengths) if hi is not None else (tuple(bool(v.context or v.state_version) for v in views) if len(views) == len(lengths) else ()))
    raw_st = cache.mamba_conv_state_dtype if is_conv else cache.mamba_ssm_state_dtype
    fb_st = raw_st if isinstance(raw_st, _b.DTypeCode) else (dt_code(dtype) if is_conv else _b.DTypeCode.FP32)
    base = _ls.RecurrentKernelSpec(
        lengths=lengths, dtype=dt_code(dtype), state_dtype=node.quant.state_dtype.value_or(fb_st),
        speculative=speculative, cache_indices=c_idx, has_initial_state=initial,
    )
    if is_conv:
        kw, hist = rec.kernel_width.value_or(1), rec.history_shape.value_or(())
        return replace(
            base, variant="causal_conv_prefill" if prefill else "causal_conv_update",
            causal_conv=Slot.of(_ls.CausalConvParams(
                width, kw, "varlen" if prefill else "incremental",
                has_bias=ex.pointwise.bias.value_or(False),
                activation=operator_choice(ex.pointwise.activation.value_or("none"), _CONV_ACTS),
                state_history_slots=rec.state_history_slots.value_or(hist[-2] if hist else max(0, kw - 1)),
                state_rows=rec.state_rows.value_or(hist[0] if len(hist) == _t.RANK_3 else 0),
                pad_slot_id=attn.pad_slot_id.value_or(-1), seq_lengths=lengths,
            )),
        )
    heads = attn.heads.value_or(1)
    keys, dk, dv = k_decl.key_heads.value_or(heads), rec.dk.value_or(width), rec.dv.value_or(width)
    chunk = rec.chunk.value_or(_GDN_SHORT_CHUNK_SIZE if "chunk32" in op_nm else _GDN_DEFAULT_CHUNK_SIZE)
    is_kda = family == "kda" or rec.recurrent_attention_kind.text_or("") == "kda" or "kda" in binding.aclnn_symbol.lower()
    gdn = _ls.GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk, checkpoint_workspace_enabled=cache.gdn_prefill_checkpoint_enabled,)
    kda = _ls.KdaParams(heads, keys, dk, dv, chunk, wy_cube_verify=rec.wy_cube_speculative_verify.value_or(False))
    if family == "recover_ssm" or rec.recover_ssm.value_or(False):
        verify, rt = node.role == "verify" or "verify" in op_nm.lower(), unslot(runtime)
        return replace(
            base, variant="recover_ssm_verify" if verify else "recover_ssm_commit",
            gdn=_t.slot_if(not is_kda, gdn), kda=_t.slot_if(is_kda, kda),
            recover_ssm=Slot.of(_ls.RecoverSsmParams(
                rt.max_num_seqs if rt is not None else len(lengths), 0,
                round(rec.state_write_bytes.value_or(0.0) / max(sum(lengths), 1)),
                dt_code(dtype), _b.DTypeCode.FP32, False, rec.async_recover_ssm_commit.value_or(False),
                "mrv2_aligned" if graph.speculative.mrv2_aligned_ssm_copy else "none",
            )),
        )
    if is_kda:
        kda_var: Literal["kda_prepare", "kda_state_gather_scatter", "kda_chunk_prefill", "kda_recurrent_decode"] = (
            "kda_prepare" if "prepare" in op_nm
            else "kda_state_gather_scatter" if ("gather" in op_nm or "scatter" in op_nm)
            else "kda_chunk_prefill" if prefill else "kda_recurrent_decode"
        )
        return replace(base, variant=kda_var, kda=Slot.of(kda))
    gdn_var: Literal["gdn_prefill_chunk32", "gdn_prefill_chunk64", "gdn_decode"] = (
        ("gdn_prefill_chunk32" if chunk == _GDN_SHORT_CHUNK_SIZE else "gdn_prefill_chunk64")
        if prefill else "gdn_decode"
    )
    return replace(base, variant=gdn_var, gdn=Slot.of(gdn))


def moe_routing_spec(node: Node, family: str, routing: RouteSlot, dtype: str, output_dtype: str, rows: int, width: int) -> _ls.MoeRoutingKernelSpec:
    if (declared := kernels(node).routing).present:
        return replace(declared.value, routing=routing)
    ex, rt = node.execution, unslot(routing)
    moe, geo = ex.moe, ex.moe.moe_init_routing.value_or(_t.EMPTY_MOE_GEOMETRY)
    sym = slot_text(ex.lowering.native_kind).lower()
    var_rules: tuple[tuple[bool, str], ...] = (
        ("initrouting" in sym or family == "moe_init_routing" or moe.moe_init_routing.present, "moe_init_routing_v3" if "v3" in sym else "moe_init_routing_v2"),
        ("unpermute" in sym or _t.is_route_unpack_op(node), "moe_unpermute_finalize"),
        ("softmax" in sym, "moe_gating_softmax_qwen"),
    )
    variant = next((v for hit, v in var_rules if hit), family if family in _MOE_RT_SELF else "moe_gating_topk")
    norm_raw = moe.score_function.text_or("softmax")
    norm = "noaux_tc" if moe.noaux_tc.value_or(False) else ("sqrtsoftplus" if norm_raw == "hash" else norm_raw)
    rt_exp, rt_tk = (rt.num_logical_experts, rt.top_k) if rt is not None else (0, 1)
    exps = moe.num_experts.value_or(rt_exp)
    groups = node.sharding.group_count.value_or(moe.groups.value_or(1)) or 1
    if groups < 1 or (exps and (groups > exps or exps % groups)):
        groups = 1
    h_fb = (exps or width) if family.startswith("moe_gating") else width
    return _ls.MoeRoutingKernelSpec(
        variant=operator_choice(variant, _MOE_RT_VARS), routing=routing,
        tokens=geo.logical_rows.value_or(ex.token_work.tokens.value_or(rows)),
        hidden_size=geo.width.value_or(ex.pointwise.hidden_size.value_or(h_fb)),
        num_experts=exps, top_k=geo.top_k.value_or(moe.top_k.value_or(rt_tk)),
        group_count=groups, group_topk=max(1, min(groups, moe.group_topk.value_or(1))),
        norm_type=operator_choice(norm, _MOE_NORMS),
        has_correction_bias=moe.correction_bias_elements.value_or(0) > 0,
        dtype=dt_code(dtype), output_dtype=dt_code(output_dtype),
        renormalize=moe.renorm.value_or(False), routed_scaling_factor=moe.routed_scaling_factor.value_or(1.0),
        selection_mode="hash" if moe.selection_mode.text_or("") in {"hash", "hash_table", "tid2eid"} else "score",
    )


def uniform_moe_routing(node: Node, dtype: str, rows: int, width: int, layer: _t.LayerSlot, parallel: _lg.ParallelTopology, speculative: _t.SpecSlot) -> RouteSlot:
    traffic, peers, ly = unslot(node.sharding.peer_traffic), parallel.ep, unslot(layer)
    if (ly is None or peers <= 1 or traffic is None or traffic.model.value_or("directed") != "uniform_peers" or node.semantic_kind != "alltoall"):
        return _ES
    src_b, top_k, exps = traffic.source_bytes, ly.top_k, ly.num_experts
    if len(src_b) != peers or not top_k or not width or exps < peers or exps % peers:
        return _ES
    if len(set(src_b)) == 1:
        tw = node.execution.token_work
        src_row = round(tw.source_rows.value) if tw.source_rows.present else tw.tokens.value_or(rows)
        src_rows = (src_row,) * peers
    else:
        rem_b = width * dtype_bytes(dtype) * top_k * (peers - 1) / peers
        src_rows = tuple(round(size / rem_b) * top_k for size in src_b)
    recv_slots, routes, total = [0] * peers, list[_ll.TokenRouteWitness](), sum(src_rows)
    for src, assigns in enumerate(src_rows):
        base, rem = divmod(assigns, peers)
        for off in range(peers):
            recv_slots[(src + off) % peers] += base + (off < rem)
    if total <= _MAX_EXPLICIT_UNIFORM_ROUTES:
        slots = [0] * peers
        for src, assigns in enumerate(src_rows):
            for slot in range(assigns):
                dst, (tok, choice) = (src + slot) % peers, divmod(slot, top_k)
                routes.append(_ll.TokenRouteWitness(src, tok, choice, dst, slots[dst], len(routes)))
                slots[dst] += 1
    epr = exps // peers

    def _bank(count: int) -> tuple[int, ...]:
        q, r = divmod(count, epr)
        return tuple(q + (i < r) for i in range(epr))

    loc_t, max_t = recv_slots[0], max(recv_slots)
    return Slot.of(make_routing_contract(
        f"{node.stage}:{node.layer_idx}:{node.role}:uniform_peer_payload:0",
        "skewed" if max_t - min(recv_slots) > 1 else "balanced", peers, exps, top_k, total,
        src_rows[0] // top_k, loc_t, _bank(loc_t), min(loc_t, epr), total / peers, max_t,
        _bank(max_t), node.role == "draft", speculative, total // top_k, tuple(routes), src_rows,
    ))


def _peer_payload_matrix(traffic: _oc.PeerTraffic) -> tuple[tuple[float, ...], ...]:
    mat = tuple(row.payload_bytes for row in traffic.rows)
    if traffic.model.value_or("directed") == "uniform_peers" and (sz := len(traffic.source_bytes)) > 1:
        mat = tuple(tuple(0.0 if i == j else tot / (sz - 1) for j in range(sz)) for i, tot in enumerate(traffic.source_bytes))
    if traffic.direction == "transpose" and mat:
        return tuple(tuple(row[col] for row in mat) for col in range(len(mat[0])))
    return mat


def moe_dispatch_spec(
    node: Node, binding: _t.AbiCap, family: str, routing: RouteSlot,
    dtype: str, output_dtype: str, rows: int, width: int, layer: _t.LayerSlot
) -> _ls.MoeDispatchKernelSpec:
    tr = _t.transport(node)
    if tr.moe_dispatch.present:
        return replace(tr.moe_dispatch.value, routing=routing, comm_quant_mode=binding.comm_quant_mode.value_or(0))
    ex, q, ly, moe = node.execution, node.quant, unslot(layer), node.execution.moe
    nat, kind = slot_text(ex.lowering.native_kind).lower(), moe.moe_transport_kind.text_or("")
    geo, ph = moe.megamoe_geometry.value_or(_t.EMPTY_FUSED_EXPERT_GEOMETRY), tr.mc2_phase.value_or(_oe.Mc2RoutingDeclaration())
    is_comb = _t.is_ep_combine_op(node) or "combine" in nat or "combine" in kind or node.semantic_kind in {"combine", "mc2_combine"} or moe.ffn_role.text_or("") in {"combine", "expert_combine"}
    stage: str = "fused_dispatch_ffn_combine" if family == "megamoe" else ph.kind.value_or("combine" if is_comb else "dispatch")
    ep_var = "moe_ep_alltoall_normal" if ("normal" in kind or tr.high_throughput.value_or(False)) else "moe_ep_alltoall_low_latency"
    var_rules: tuple[tuple[bool, str], ...] = (
        (family == "megamoe", "dispatch_ffn_combine" if binding.fused_mc2_mode == 1 else "megamoe_fused"),
        ("ep_alltoall" in kind or "ep_alltoall" in nat, ep_var),
    )
    variant = next((v for hit, v in var_rules if hit), _MOE_DISPATCH_VARIANTS.get(family) or ("mc2_combine" if stage == "combine" else "mc2_dispatch"),)
    peer_b: tuple[tuple[float, ...], ...] = ()
    comb_b: tuple[tuple[float, ...], ...] = ()
    fused = unslot(moe.megamoe_geometry)
    match True:
        case _ if ph.kind.present and kind.startswith("arch35_fullmesh"):
            raw_dq = ph.dispatch_quant.value_or("none")
            peer_b = native_peer_bytes(Mc2ProtocolDeclaration(
                ph.kind.value, ph.width.value_or(0), ph.dtype.text_or(dtype),
                ph.source_assignments.value_or(0.0), ph.received_assignments.value_or(0.0),
                ph.experts.value_or(0), ph.ep.value_or(0), ph.source_tokens, ph.top_k,
                ph.global_bs.value_or(0), ph.enable_group_send.value_or(False), ph.payload_dtype,
                "per_token" if raw_dq in {"per_token_int8", "per_token_fp8"} else raw_dq,
                ph.is_scaling_down.value_or(False), ph.shared_expert_ranks.value_or(0),
                ph.has_smooth_scale.value_or(False), ph.uniform_payload_bytes,
                ph.route_matrix, ph.route_matrix_bytes, ph.route_reverse.value_or(False), ph.comm_quant_mode.value_or(0),
            ))
        case _ if ph.kind.present and bool(ph.route_matrix_bytes):
            peer_b = ph.route_matrix_bytes
        case _ if fused is not None and not moe.routing_realization.present:
            peer_b = fused.dispatch_traffic.map(_peer_payload_matrix).value_or(())
            comb_b = fused.combine_traffic.map(_peer_payload_matrix).value_or(())
    cfg = tr.mc2_contract.value_or(_oe.Mc2MatrixDeclaration())
    comp_raw = slot_text(q.compute_dtype, q.compute_format.text_or("")) if family == "megamoe" else ""
    comp = LookupResult.find(_COMPUTE_MX_ALIASES, comp_raw).value_or(comp_raw)
    sc_sh, sc_fmt = q.activation_scale_shape.value_or(()), unslot(q.activation_scale_format)
    sc_b_row = Slot.of(round(prod(sc_sh[1:]) * dtype_bytes(sc_fmt))) if sc_sh and sc_fmt is not None else _ES
    d_dt = (
        slot_text(q.dispatch_dtype) or ph.payload_dtype.text_or("")
        or (q.input_format.text_or("") if family == "megamoe" and binding.fused_mc2_mode == 1 else comp)
        or (dtype if stage == "combine" else output_dtype)
    )
    c_dt = slot_text(q.combine_dtype) or slot_text(q.comm_dtype) or (output_dtype if stage == "combine" else dtype)
    inter, d_lnk, c_lnk = (
        (fused.intermediate, fused.dispatch_link_bytes, fused.combine_link_bytes)
        if fused is not None else (ly.moe_intermediate_size if ly is not None else 0, 0.0, 0.0)
    )
    return _ls.MoeDispatchKernelSpec(
        variant=operator_choice(variant, _MOE_DISP_VARS), stage=operator_choice(stage, _MOE_STAGES),
        routing=routing, tokens=ph.source_tokens.value_or(geo.base.logical_rows.value_or(ex.token_work.tokens.value_or(rows))),
        hidden_size=ph.width.value_or(geo.base.width.value_or(ex.pointwise.hidden_size.value_or(width))),
        intermediate_size=inter, dtype=dt_code(dtype), dispatch_dtype=dt_code(d_dt), combine_dtype=dt_code(c_dt),
        comm_quant_mode=binding.comm_quant_mode.value_or(0),
        fused_mc2_mode=moe.fused_mc2_level.value_or(geo.base.effective_enable_fused_mc2.value_or(binding.fused_mc2_mode)),
        mc2_comm_alg=operator_choice(binding.mc2_comm_alg, _MC2_ALGS),
        internal_chunks=cfg.internal_chunks.value_or(1), independent_buffers=cfg.independent_buffers.value_or(False),
        enable_group_send=ph.enable_group_send.value_or(False),
        activation_scale_bytes=round(q.activation_scale_bytes.value_or(0.0)),
        activation_scale_bytes_per_row=sc_b_row, weight_scale_bytes=round(q.weight_scale_bytes.value_or(0.0)),
        has_shared_expert_overlap=moe.multistream_overlap_shared_expert.value_or(False),
        is_sp_enabled=node.sharding.sp.value_or(False), is_draft_model=node.role == "draft",
        top_k=ph.top_k.value_or(geo.base.top_k.value_or(moe.top_k.value_or(ly.top_k if ly is not None else 1))),
        native_peer_bytes=peer_b, native_combine_peer_bytes=comb_b,
        dispatch_link_bytes=d_lnk, combine_link_bytes=c_lnk,
        mc2_experts=ph.experts, mc2_global_bs=ph.global_bs, mc2_scaling_down=ph.is_scaling_down.value_or(False),
        local_expert_rows=(ph.source_assignments if stage == "combine" else ph.received_assignments).map(ceil),
    )


def collective_spec(
    node: Node, family: str, comm_axis: str, dtype: str, group: _t.CommSlot, runtime_env: _t.RuntimeSlot, *,
    inputs: _t.Values = (), outputs: _t.Values = (), values: _t.ValuesById = _EMPTY_VALS
) -> _ls.CollectiveKernelSpec:
    decl, sh, grp = _t.collective(node), node.sharding, unslot(group)
    proto = unslot(decl.protocol)
    col = sh.collective.text_or(decl.collective_op.text_or(proto.collective if proto is not None else (family if family in _t.COLLECTIVES else "direct_peer"),))
    algo: str = proto.algorithm if proto is not None else "auto"
    if runtime_env.present:
        algo = next((nm for key, nm in reversed(runtime_env.value.hccl_algo_overrides) if key == col), algo)
    algo = LookupResult.find(_HCCL_ALGO_ALIASES, algo).value_or(algo)
    base = proto if proto is not None else _ls.CollectiveKernelSpec()
    mat = base.payload_matrix_bytes or (sh.peer_traffic.map(_peer_payload_matrix).value_or(()) if col == "alltoallv" else ())
    payload = base.payload_bytes if proto is not None else _t.node_link_bytes(node)
    if proto is None:
        if grp is not None and len(outputs) == 1 and col in {"allreduce", "broadcast"}:
            output = outputs[0]
            payload = output.bytes
            if col == "allreduce" and comm_axis == "tp" and node.capture.present:
                cap = node.capture.value
                extent = output.storage_shape
                if (cap.graph_captured.value_or(False) and len(extent) >= 2
                        and extent[0] == cap.graph_physical_query_rows.value_or(0)
                        and extent[1:] == output.logical_shape[1:]):
                    payload = output.storage_bytes
        elif grp is not None and len(outputs) == 1 and col == "reduce_scatter":
            payload = outputs[0].bytes * len(grp.ranks)
        if col == "alltoall":
            cnt = len(grp.ranks) if grp is not None else 1
            full_buf = (outputs or inputs)[0].bytes if (outputs or inputs) else payload
            if cnt > 1:
                full_buf = max(full_buf, inputs[0].bytes if inputs else 0, round(payload * cnt / (cnt - 1)))
            payload = node.execution.memory.api_bytes_per_rank.value_or(full_buf)
        elif col in {"allgather", "reduce_scatter"}:
            payload = node.execution.memory.api_bytes_per_rank.value_or(payload)
    alias = base.in_place_alias_witness
    if len(inputs) == len(outputs) == 1 and outputs[0].alias_of and not alias:
        src, tgt = inputs[0], outputs[0]
        if src.producer not in values:
            raise _ME(f"collective_alias_producer_missing:{node.op_id}:{src.producer}")
        cands, named = values[src.producer], tgt.alias_of
        hits = tuple(v for v in cands if named == v.value_id or (len(cands) == 1 and named == src.producer))
        alias = bool(
            len(hits) == 1 and hits[0].output == src.output and src.dtype == tgt.dtype
            and src.storage_bytes == tgt.storage_bytes and src.layout == tgt.layout
        )
    if base.ready_time_skew_ns and (grp is None or len(grp.ranks) < _t.RANK_2):
        raise _ME("collective_ready_skew_requires_multiple_group_ranks")
    eff_axis = comm_axis or _t.axis(node) or (proto.comm_axis if proto is not None else ("pp" if family == "pp_p2p" else "tp"))
    c_dt = slot_text(node.quant.comm_dtype, proto.dtype.value if proto is not None else dtype)
    return replace(
        base, collective=operator_choice(col, _COLL_OPS), comm_axis=operator_choice(eff_axis, _COMM_AXES),
        algorithm=operator_choice(algo, _HCCL_ALGS), payload_bytes=round(payload), dtype=dt_code(c_dt),
        remote_signal_enabled=base.remote_signal_enabled or family == "hccl_signal",
        payload_matrix_bytes=mat, send_counts=decl.send_split_sizes.value_or(base.send_counts),
        recv_counts=decl.recv_split_sizes.value_or(base.recv_counts), in_place_alias_witness=alias,
        reduction_op_kind=_t.collective_reduction(node, col), ready_time_skew_ns=base.ready_time_skew_ns,
    )


def hyper_conn_spec(node: Node, family: str, dtype: str, rows: int, width: int) -> _ls.HyperConnKernelSpec:
    k_decl = kernels(node)
    if k_decl.hyper_connection.present:
        return k_decl.hyper_connection.value
    ex, sh = node.execution, _t.node_shape(node)
    pw, hc_role = ex.pointwise, ex.pointwise.hc_role.text_or("")
    variant = _HC_ROLE_VARIANTS.get(hc_role) or (family if family in HYPER_FAMILIES else "mhc_fused_native")
    toks = ex.token_work.tokens.value_or(ex.attention.query_rows.value_or(sh[0] if sh else rows))
    width = pw.hidden_size.value_or(width)
    branches = pw.hc_mult.value_or(sh[-2] if len(sh) == _t.RANK_3 else 1)
    base = _ls.HyperConnKernelSpec(variant=operator_choice(variant, _HC_VARS), tokens=toks, hidden_size=width, dtype=dt_code(dtype),)
    if variant == "attn_res_prefix":
        return replace(base, attn_res=Slot.of(_ls.AttnResParams(0, 0, toks)))
    if variant == "engram_gate":
        act_t = sum(k_decl.active_mask.value) if k_decl.active_mask.present else toks
        return replace(base, engram_gate=Slot.of(_ls.EngramGateParams(act_t, width, branches)))
    if variant == "text_gated_residual":
        return replace(base, text_gated=Slot.of(_ls.TextGatedResidualParams(branches, width * branches, 0)))
    collapse = LookupResult.find(_HC_COLLAPSE_MODES, hc_role).value_or(_HcCollapse.NONE)
    return replace(base, mhc=Slot.of(_ls.MhcParams(
        branches, has_collapse=collapse is _HcCollapse.POST, collapse_mode=collapse.value,
    )))


def diffusion_spec(node: Node, family: str, dtype: str, output_dtype: str, rows: int, width: int, features: Slot[_fp.DiffusionFeatureConfig]) -> _ls.DiffusionKernelSpec:
    k_decl = kernels(node)
    if k_decl.diffusion.present:
        return replace(k_decl.diffusion.value, features=features)
    ex, q, ft = node.execution, node.quant, unslot(features)
    variant = slot_text(ex.lowering.semantic_family, family) if family == "diffusion" else family
    blk_q, blk_k = k_decl.block_shape.value_or((0, 0))
    sparse_step = node.role == "denoise" and k_decl.sparse_keep_blocks.present and bool(blk_q)
    if sparse_step:
        method = ft.sparse_attention_op if ft is not None else "block_sparse"
        variant = "rainfusion_attention" if method == "rainfusion" else method
    if variant not in DIFFUSION_FAMILIES or variant == "diffusion":
        variant = "eagle_bsa"
    cfg_b, uly_d, rng_d = (ft.cfg_branches, ft.ulysses_degree, ft.ring_degree) if ft is not None else (1, 1, 1)
    base = _ls.DiffusionKernelSpec(
        variant=operator_choice(variant, _DIFF_VARS), dtype=dt_code(dtype), output_dtype=dt_code(output_dtype),
        features=features, cfg_branches=cfg_b, ulysses_degree=uly_d, ring_degree=rng_d,
    )
    sh = k_decl.q_shape.value_or(_t.node_shape(node))
    if variant in _DIFFUSION_SPARSE:
        lay = _t.storage_format(_t.operands(node).semantic_layout.value_or("BNSD"))
        if sparse_step:
            seq, kv_seq, heads, width, _ = _t.typed_attention_geometry_tuple(node)
            if ex.attention.sequences:
                seq, kv_seq = ex.attention.sequences[0].query, ex.attention.sequences[0].context
            batch = ex.attention.attention_batch.value_or(1)
        elif len(sh) == RANK_4:
            batch, heads, seq, width = sh if lay == "BNSD" else (sh[0], sh[2], sh[1], sh[3])
            kv_sh = k_decl.kv_shape.value_or(())
            kv_seq = kv_sh[2 if lay == "BNSD" else 1] if len(kv_sh) == RANK_4 else (kv_sh[0] if kv_sh else seq)
        else:
            seq, heads = (*sh, 1, 1)[:2]
            batch, kv_seq = 1, seq
        keep = k_decl.sparse_keep_blocks.value_or(0)
        return replace(base, sparse_attn=Slot.of(_ls.DiffusionSparseAttnParams(
            batch, heads, width, seq, kv_seq, blk_q, blk_k,
            1 - keep * blk_k / kv_seq if sparse_step and kv_seq else 0.0,
            (seq // blk_q) * keep if sparse_step else 0,
            (seq // blk_q) * (kv_seq // blk_k) if sparse_step and blk_k else 0,
            lay, dt_code(slot_text(q.query_dtype, dtype)), dt_code(slot_text(q.kv_cache_dtype, dtype)),
            any("lse" in nm for nm in _t.node_output_names(node)), False,
        )))
    if variant == "norm_rope_concat":
        batch, seq, heads, dim = sh if len(sh) == RANK_4 else (1, rows, 1, width)
        enc = k_decl.encoder_q_shape.value_or(())
        return replace(base, norm_rope=Slot.of(_ls.DiffusionNormRopeParams(batch, heads, dim, seq, enc[1] if len(enc) > 1 else 0,)))
    return replace(base, block=Slot.of(_ls.DiffusionBlockParams(
        ex.token_work.tokens.value_or(rows), ex.pointwise.hidden_size.value_or(width), 0,
        activation=operator_choice(ex.pointwise.activation.value_or("gelu"), _DIFF_ACTS),
        quant_block_size=q.group_size.value_or(0), packed_weight_bytes=q.packed_weight_bytes.value_or(0),
    )))
