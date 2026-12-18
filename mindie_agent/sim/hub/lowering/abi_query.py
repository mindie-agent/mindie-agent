# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""O(1) table-driven ABI query construction and native/MegaMoE ABI binding from LogicalOpNode."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from mindie_agent.contracts.abi_registry import hccl_mc2 as _mc2
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.hub import abi_resolver as _ar
from mindie_agent.sim.hub.abi.signatures import (
    CHANNEL_REDUCE_CALLS,
    VECTOR_NATIVE_PORTS,
    bind_verified_vector,
)
from mindie_agent.sim.hub.lowering.ssa_ops import (
    grouped_situ_abi_query,
    swiglu_boundary_logical,
)
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import domain_types as _dt
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import LookupResult, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_SITU_IMPLEMENTATION
from mindie_agent.sim.prediction.operators.mc2.row_layout import mega_layout
from mindie_agent.sim.prediction.sharding.context_parallel import CHANNEL_REDUCE_SOURCE
from mindie_agent.sim.schema.abi import AbiQueryKey, resolve_l1_backend_kind
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import operator_choice

from . import abi_ports as _ap
from . import types as _t
from . import values as _v
from .types import RANK_2, AbiPorts, abi_port_list, kernels, node_dtype, nq_port, port, unslot

_MAX_TOPK_SCORE_OPERANDS = 2
_ROUTER_GROUP_TOP2 = 2
_TRANSPOSE_BMM_PERM_X1 = 102.0
_PACK_QSA_INDICES_SYM = "_pack_qsa_group_indices_kernel"
_DISPATCH_FFN_BF16_MAX_WS = 32
_MC2_DISPATCH_QUANT_MX = 4
_MC2_DISPATCH_QUANT_INT = 2
_MX_PAIR_PACK_ROUND = 63
_MX_PAIR_PACK_STRIDE = 64
_ATTN_RES_OUTPUTS = ("hidden_states", "prefix_out", "materialized")
_ACT_QUERY_FAMS = frozenset({"swiglu", "geglu", "gelu", "silu", "situ", "situglu", "dequant_swiglu_quant", "grouped_matmul_swiglu_quant",})
_BLOCK_QUANT_OUTS = frozenset({
    "float4_e2m1fn_x2", "float8_e4m3fn", "float8_e5m2", "fp4_e2m1",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "hifloat8", "mx_fp4", "mx_fp8", "mxfp4", "mxfp8",
})
_RankPlacement: TypeAlias = Literal[
    "local", "hccs_single_node", "hccs_supernode_a3", "a2_switched_multinode",
    "ub_ccu_intramachine", "ub_aicpu_supernode", "urma_cross_supernode",
    "layered_ub_roce", "roce_flat_cross_node",
]
_RANK_PLACEMENTS: Final[tuple[_RankPlacement, ...]] = get_args(_RankPlacement)
_NO_QUANT_VEC_ABIS = frozenset({"_fused_eh_norm_kernel", "_indexer_quant_cache_int8_kernel"})
_INT_DTYPES = frozenset({"int32", "int64", "uint32", "uint64", "bool"})
_MEGAMOE_ACT = MappingProxyType({"silu": "swiglu", "situ": "situglu", "none": "swiglu"})
_PLACE_BY_XPORT = MappingProxyType({"RoCE": "roce_flat_cross_node", "URMA": "urma_cross_supernode"})
_ATTN_Q_KINDS = frozenset({"attention", "gqa", "qf", "mla", "paged_mla", "paged_mla_attention"})
_KV_COMP_KINDS = frozenset({"cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"})
_SITU_MOTIF = MappingProxyType({"tanh": "tanh", "sigmoid": "sigmoid", "mul": "mul", "convert": "cast"})
_SITU_UNARY_MOTIF = MappingProxyType({**_SITU_MOTIF, "div": "situ_gate_div", "mul": "situ_gate_scale"})


def megamoe_query(query: AbiQueryKey, geometry: _od.MoeTransportGeometry, quant: _t.QuantBind, layer: LayerPlan) -> AbiQueryKey:
    if len(query.operands) != _t.RANK_3 or len(query.outputs) != 1:
        return query
    payload, ids, weights = query.operands
    x = replace(payload, role="x", quant_mode="dense")
    top_k, n_exps = geometry.top_k.value_or(layer.top_k), layer.num_experts
    loc_exps = n_exps // geometry.world_size.value_or(1)
    hid, inter = geometry.width.value_or(x.shape[-1]), layer.moe_intermediate_size
    act = LookupResult.find(_MEGAMOE_ACT, query.activation_kind).value_or(query.activation_kind)
    gate_w, w_dt = (inter if act == "gelu" else RANK_2 * inter), _t.abi_dtype(quant.ffn_routed_weight)
    ews = tuple(port(r, w_dt, (loc_exps, n, k), mega_layout(quant, r)) for r, n, k in (("weight1", gate_w, hid), ("weight2", hid, inter)))
    qm = "w4a8_int" if w_dt == "int4" else "per_channel_int8"
    if geometry.effective_enable_fused_mc2.value_or(0) == 1:
        ws = tuple(replace(p, layout="FRACTAL_NZ", quant_mode=qm, scale_dtype="fp32") for p in ews)
        scs = abi_port_list((("scale1", "fp32", (loc_exps, gate_w)), ("scale2", "fp32", (loc_exps, hid))))
        biases = tuple(replace(p, role=r) for r, p in zip(("bias1", "bias2"), scs, strict=True)) if w_dt == "int4" else ()
        return replace(
            query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=n_exps, activation_kind=act,
            operands=(x, *ws, replace(ids, role="expert_idx"), *scs, *biases, replace(weights, role="probs", dtype="fp32", quant_mode="dense"),),
            outputs=(replace(query.outputs[0], role="out"), port("expert_token_nums", "int64", (loc_exps,))),
        )
    mx_mode = _ap.MX_MODES.get(w_dt)
    if mx_mode:
        ews = tuple(replace(
                p, quant_mode=mx_mode, group_shape=(_t.MX_SCALE_DEFAULT_GROUP,), scale_dtype="fp8_e8m0",
                scale_shape=(*p.shape[:-1], (p.shape[-1] + _MX_PAIR_PACK_ROUND) // _MX_PAIR_PACK_STRIDE, RANK_2),) for p in ews)
    elif w_dt in {"int8", "int4"}:
        ews = tuple(replace(p, shape=(p.shape[-1], p.shape[-RANK_2]), scale_dtype="fp32", scale_shape=(p.shape[-RANK_2],), quant_mode=qm) for p in ews)
    dq = _MC2_DISPATCH_QUANT_MX if mx_mode else (_MC2_DISPATCH_QUANT_INT if w_dt in {"int8", "int4"} else 0)
    return replace(
        query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=n_exps, activation_kind=act, dispatch_quant_mode=dq,
        operands=(nq_port("context", "int32", (1,)), x, replace(ids, role="topk_ids"), replace(weights, role="topk_weights", dtype="fp32", quant_mode="dense"), *ews,),
        outputs=(replace(query.outputs[0], role="y"), port("expert_token_nums", "int32", (loc_exps,))),
    )


def bind_dispatch_ffn_bf16(node: _t.Node, query: AbiQueryKey | None, quant: _t.QuantBind) -> _t.AbiCap:
    call, geo = node.execution.lowering.native_call.value, node.execution.moe.megamoe_geometry.value
    level, out_sh = node.execution.moe.fused_mc2_level.value_or(0), (geo.base.logical_rows.value, geo.base.width.value)
    op0 = query.operands[0] if query is not None and query.operands else None
    in_r = op0.shape[0] if op0 is not None and op0.shape else 0
    if (
        query is None or op0 is None or query.soc_arch != "A3" or query.rank_placement != "hccs_single_node"
        or not 1 < query.world_size <= _DISPATCH_FFN_BF16_MAX_WS or query.world_size != geo.base.world_size.value_or(0)
        or level != 1 or quant.ffn_routed_weight != "bf16" or quant.activation_dtype != "bf16"
        or len(query.operands) != _t.RANK_3 or len(query.outputs) != 1 or not (0 < in_r <= out_sh[0])
        or (op0.dtype, op0.layout, op0.shape) != ("bf16", "ND", (in_r, out_sh[1]))
        or (query.outputs[0].dtype, query.outputs[0].layout, query.outputs[0].shape) != ("bf16", "ND", out_sh)
        or query.operands[1].shape != (in_r, geo.base.top_k.value) or query.operands[1].dtype != "int32"
        or query.operands[2].shape != query.operands[1].shape or query.operands[2].dtype not in {"bf16", "fp32"}
        or geo.shared_intermediate or geo.base.use_active_mask.value_or(False) or not call.source.present):
        raise ModelingError(f"dispatch_ffn_combine_bf16_ineligible_abi:{node.op_id}")
    src = call.source.value
    return _b.ResolvedAbiCapability(
        _mc2.DISPATCH_FFN_COMBINE_BF16, _mc2.DISPATCH_FFN_COMBINE_BF16, True, _ES, "ascend_custom_ops",
        "caller", Slot.of(0), fused_mc2_mode=level, abi_id=_mc2.DISPATCH_FFN_COMBINE_BF16,
        abi_verification_basis="caller_unverified", upstream_source_ref=f"{src.repository}@{src.revision}:{src.path}",
        device_kernel_expansion=(_mc2.DISPATCH_FFN_COMBINE_BF16_KERNEL,), l1_backend=resolve_l1_backend_kind("ascend_custom_ops"),
    )


def has_native_vector_ports(symbol: str, call: _od.NativeCallDeclaration | None) -> bool:
    if call is None or symbol not in VECTOR_NATIVE_PORTS:
        return False
    return (symbol not in {cann_symbols.Cast, cann_symbols.Divs} or call.caller == Slot.of(CHANNEL_REDUCE_SOURCE.symbol))


def bind_channel_reduce_call(query: AbiQueryKey, call: _od.NativeCallDeclaration, vec: _os.VectorSemantics, feat: _t.FeatSlot,) -> _t.AbiCap:
    symbol = query.abi_id
    src = unslot(call.source)
    if (symbol not in CHANNEL_REDUCE_CALLS or not feat.present or feat.value.parallel.quantized_allreduce_dtype != "int8"
            or query.rank_placement != "local" or query.world_size != 1
            or src != CHANNEL_REDUCE_SOURCE or call.caller != Slot.of(CHANNEL_REDUCE_SOURCE.symbol)
            or call.abi_id != Slot.of(symbol) or call.native_kinds != (symbol,)
            or any(p.layout != "ND" or p.transposed or not p.shape or min(p.shape) < 1
                   for p in (*query.operands, *query.outputs))):
        raise ModelingError(f"invalid_quantized_allreduce_caller:{symbol}")
    x, *aux = query.operands
    out, = query.outputs
    scales = tuple((p.shape, p.dtype) for p in aux)
    terms = tuple(t.operation for t in vec.terms)
    channel = (x.shape[-1],)
    if symbol == "torch.linalg.vector_norm":
        valid = (
            len(x.shape) == RANK_2 and not aux and out.shape == channel and x.dtype == out.dtype == "bf16"
            and terms == ("abs", "max") and vec.terms[-1].reduction.present
            and vec.terms[-1].reduction.value.axes == (0,))
    else:
        quantize = symbol == "torch_npu.npu_quantize"
        valid = (
            len(x.shape) >= RANK_2 and x.shape == out.shape and scales == ((channel, "fp32"),)
            and (x.dtype, out.dtype) == (("bf16", "int8") if quantize else ("int8", "bf16"))
            and terms == ("convert", "expand", "div" if quantize else "mul", "convert")
        )
    if not valid:
        raise ModelingError(f"invalid_quantized_allreduce_signature:{symbol}:{terms}")
    return _b.ResolvedAbiCapability(
        "ssa_vector", symbol, True, _ES, "torch_npu", "caller", _ES,
        upstream_source_ref=f"{src.repository}:{src.path}#{src.symbol}", abi_id=symbol,
        abi_verification_basis="caller_unverified", device_kernel_expansion=(symbol,),
        l1_backend=resolve_l1_backend_kind("torch_npu", symbol=symbol),
    )


def bind_vector_native_abi(query: AbiQueryKey, snap: _t.AbiSnap, hw: _t.HwEnv) -> _t.AbiCap:
    return bind_verified_vector(query, snap, hw, grouped_symbol=_t.GROUPED_SITU_MX,
                                grouped_implementation=GROUPED_SITU_IMPLEMENTATION)


@dataclass(frozen=True, slots=True)
class _ActParam:
    name: str
    value: float


@dataclass(frozen=True, slots=True)
class _QS:
    abi_id: str
    motif: str
    inputs: AbiPorts
    outputs: AbiPorts
    act_params: tuple[_ActParam, ...] = ()
    override: Slot[AbiQueryKey] = _ES


@dataclass(frozen=True, slots=True)
class _QEnv:
    node: _t.Node
    hw: _t.HwEnv
    snap: _t.AbiSnap
    graph: _t.Graph
    group: _t.CommSlot
    by_id: _t.NodesById
    nk: str
    boundary: str
    ideal: bool


_SpecFn = Callable[[_QEnv, _QS], _QS | None]


def _wp(s: _QS, pair: tuple[AbiPorts, AbiPorts]) -> _QS:
    return replace(s, inputs=pair[0], outputs=pair[1])


def _specialize_vector(e: _QEnv, vec: _os.VectorSemantics, s: _QS) -> _QS | None:
    nat = unslot(e.node.execution.lowering.native_implementation)
    nat_abi = nat.abi_id.value_or("") if nat is not None else ""
    if nat_abi == _t.GROUPED_SITU_MX:
        rows, cols, width = _t.typed_matrix_mnk(e.node)
        rows = _t.matrix_execution(e.node).matrix_capacity_rows.value_or(rows)
        exps = e.node.execution.lowering.matrix_weight_bank_groups.value_or(0) or next(p.shape[0] for p in s.inputs if p.role == "weight" and len(p.shape) == _t.RANK_3)
        return replace(s, override=Slot.of(grouped_situ_abi_query(sku=e.hw.canonical_sku, release=_ar._release(e.snap).raw_version, rows=rows,
            input_width=width, expert_width=cols // RANK_2, experts=exps, payload_dtype=_t.abi_dtype(vec.outputs[0][1].dtype),)))
    if nat_abi == _t.SITU_MX:
        (_, pl), (_, sc) = vec.outputs
        return _QS(
            _t.SITU_MX, "situ_mx_quant", (replace(s.inputs[0], role="x", layout="ND", quant_mode="dense"),),
            abi_port_list((("y", pl.dtype, pl.logical_shape), ("mxscale", sc.dtype, sc.logical_shape))),
        )
    if has_native_vector_ports(nat_abi, nat):
        roles, out_r, motif = VECTOR_NATIVE_PORTS[nat_abi]
        no_q = nat_abi in _NO_QUANT_VEC_ABIS
        ins = tuple(
            port(r, p.dtype, p.shape, quant_mode="none" if (p.dtype in _INT_DTYPES and no_q) or r in {"key_cache", "scale_cache"} else "dense")
            for r, p in zip(roles, s.inputs, strict=True))
        return _QS(nat_abi, motif, ins, tuple(port(r, p.dtype, p.shape) for r, p in zip(out_r, s.outputs, strict=True)))
    if nat_abi == cann_symbols.Slice:
        return _QS(cann_symbols.Slice, "slice", tuple(port("src", p.dtype, p.shape) for p in s.inputs), tuple(port("out", p.dtype, p.shape) for p in s.outputs))
    if vec.situ.present and len(vec.terms) == 1:
        op_n = vec.terms[0].operation
        motifs = _SITU_UNARY_MOTIF if len(vec.inputs) == 1 else _SITU_MOTIF
        motif = LookupResult.find(motifs, op_n).value_or(s.motif)
        return _QS(nat_abi, motif, tuple(replace(p, layout="ND", quant_mode="dense") for p in s.inputs), s.outputs)
    if e.node.execution.lowering.native_kind == Slot.of(_dt.SymbolName("RmsNormDynamicMxQuant")):
        n_pl, n_sc = next(p for p in s.outputs if p.dtype != "fp8_e8m0"), next(p for p in s.outputs if p.dtype == "fp8_e8m0")
        gm = next((p for role in ("gamma", "weight") for p in reversed(s.inputs) if p.role == role), None)
        if gm is None:
            gm = port("gamma", vec.inputs[1][1].dtype, (n_pl.shape[-1],))
        act = next(p for p in s.inputs if p.role not in {"gamma", "weight"})
        return _QS(
            cann_symbols.RmsNormDynamicMxQuant, "rmsnorm_dynamic_mx_quant",
            (replace(act, role="x"), replace(gm, role="gamma")),
            (replace(n_pl, role="y"), replace(n_sc, role="mxscale"), port("rstd", "fp32", (*n_pl.shape[:-1], 1))),
        )
    return None


def _specialize_matrix(e: _QEnv, s: _QS) -> _QS:
    node, ins, outs = e.node, s.inputs, s.outputs
    if e.boundary == "grouped_epilogue":
        f_pl, f_sc = outs
        ins, (f_pl,), _ = _ap.matrix_abi_ports(node, ins, (f_pl,), e.by_id)
        w_dt = ins[1].dtype if len(ins) >= RANK_2 else _t.slot_text(node.quant.weight_dtype)
        fused = _ar.grouped_swiglu_abi(e.hw.soc_arch, weight_dtype=w_dt)
        if fused is None:
            raise ModelingError(f"grouped_swiglu_unsupported_arch:{e.hw.soc_arch}")
        if fused.symbol == cann_symbols.GroupedMatmulSwigluQuant and len(ins) == RANK_2 and ins[0].scale_shape and len(ins[1].shape) == _t.RANK_3:
            _, cols, _ = _t.typed_matrix_mnk(node)
            exps = ins[1].shape[0]
            ins = (
                ins[0], replace(ins[1], role="weight"), port("weight_scale", ins[1].scale_dtype, (exps, cols)),
                port("x_scale", ins[0].scale_dtype, ins[0].scale_shape), nq_port("group_list", "int64", (exps,)),
            )
        return _QS(fused.symbol, "gmm_swiglu_quant", ins, (f_pl, replace(f_sc, role="y_scale")))
    ins, outs, batched = _ap.matrix_abi_ports(node, ins, outs, e.by_id)
    abi_id, motif, act_p = ((cann_symbols.QuantMatmulV5, "quant_matmul", s.act_params) if e.boundary == "shared_accumulator" else (s.abi_id, s.motif, s.act_params))
    if node.semantic_kind in _t.MC2_MATRIX_KINDS:
        motif = "allgather_matmul" if node.semantic_kind in _t.AGMM_KINDS else "matmul_reducescatter"
        pad = _t.transport(node).mc2_contract.value_or(_oe.Mc2MatrixDeclaration()).padding.value_or("none")
        if motif == "allgather_matmul" and pad == "right_to_tp" and e.group.present and len(ins) == RANK_2 and len(ins[0].shape) == RANK_2:
            shards = len(e.group.value.ranks)
            m = ins[0].shape[-1 if ins[0].transposed else -RANK_2] * shards
            if len(outs[0].shape) == RANK_2 and 0 <= m - outs[0].shape[0] < shards:
                outs = (replace(outs[0], shape=(m, outs[0].shape[1])),)
        if motif == "matmul_reducescatter" and len(ins) == RANK_2:
            m, n, k = _t.typed_matrix_mnk(node)
            shard = tuple(node.ports.output_shape.value_or(_t.typed_output_port_shape(node)))
            if (m and n and k and shard and e.group.present and shard == (m // len(e.group.value.ranks), n)
                and len(ins[0].shape) == RANK_2 and ins[0].shape[-1] == k and (ins[0].shape[0] == m or (pad == "right_to_tp" and ins[0].shape[0] < m))
            ):
                ins, outs = (replace(ins[0], shape=(m, k)), ins[1]), (replace(outs[0], shape=shard),)
    elif batched:
        scaled = "TransposeQuantBatchMatMul" in node.execution.lowering.native_implementation.value.native_kinds
        abi_id = cann_symbols.TransposeQuantBatchMatMul if scaled else cann_symbols.TransposeBatchMatMul
        if scaled and ins[0].scale_shape:
            ins = (*ins[:2], port("x1_scale", ins[0].scale_dtype, ins[0].scale_shape), *ins[2:])
        motif, act_p = "transpose_batchmatmul", (_ActParam("perm_x1", _TRANSPOSE_BMM_PERM_X1),)
    return _QS(abi_id, motif, ins, outs, act_p)


def _q_mul(_e: _QEnv, s: _QS) -> _QS | None:
    if len(s.inputs) == RANK_2 and len(s.outputs) == 1 and all(p.layout in {"ND", "TND"} and prod(p.shape) == prod(s.outputs[0].shape) for p in s.inputs):
        return replace(s, inputs=tuple(replace(p, layout="ND", shape=s.outputs[0].shape) for p in s.inputs))
    return None


def _q_msa_score(_e: _QEnv, s: _QS) -> _QS | None:
    if len(s.inputs) != RANK_2 or len(s.outputs) != 1:
        return None
    ins = (replace(s.inputs[0], role="q", quant_mode="dense"), replace(s.inputs[1], role="k", quant_mode="dense"))
    return replace(s, inputs=ins, outputs=(replace(s.outputs[0], role="scores"),))


def _q_embedding(_e: _QEnv, s: _QS) -> _QS:
    ins = (replace(s.inputs[0], role="x", quant_mode="dense"), replace(s.inputs[1], role="idx", quant_mode="none"))
    return replace(s, inputs=ins, outputs=(replace(s.outputs[0], role="y"),))


def _q_kv_rope_cache(_e: _QEnv, s: _QS) -> _QS:
    return _QS(*_ap.kv_rmsnorm_rope_cache_abi_ports(s.inputs))


def _q_pad(e: _QEnv, s: _QS) -> _QS | None:
    if not (len(s.inputs) == len(s.outputs) == 1):
        return None
    n = e.node
    src_sh = tuple(n.ports.input_shape.value_or(_t.typed_input_port_shape(n) or s.inputs[0].shape))
    tgt_sh = kernels(n).full_allocation_shape.value_or(_t.typed_output_storage_shape(n) if _t.is_sp_right_pad(n) else s.outputs[0].shape)
    return replace(s, inputs=(replace(s.inputs[0], shape=src_sh),), outputs=(replace(s.outputs[0], shape=tgt_sh),))


def _q_mla_prolog(e: _QEnv, s: _QS) -> _QS | None:
    g = unslot(_t.attention_geometry(e.node))
    return _wp(s, _ap.mla_prolog_abi_ports(e.node, g)) if g is not None and g.prolog.present else None


def _q_attention(e: _QEnv, s: _QS) -> _QS:
    a_in, a_out = _ap.attention_abi_ports(e.node, s.inputs, s.outputs)
    if e.node.logical_attrs.fa_quant_mode.text_or("") == "mxfp8_qfa" and e.node.semantic_kind in {"attention", "gqa", "qf"} and len(a_in) == _t.RANK_3:
        a_in, a_out = _ap.qfa_abi_ports(e.node, a_in, a_out)
    return replace(s, inputs=a_in, outputs=a_out)


def _q_gdn_gating(e: _QEnv, s: _QS) -> _QS | None:
    if not e.node.ports.tensor_inputs:
        return None
    by_p, dt = {v.port.value: v for v in e.node.ports.tensor_inputs}, node_dtype(e.node)
    return replace(s, inputs=tuple(_t.tensor_port(by_p[r], r, dt) for r in ("alpha", "beta")))


def _q_gdn_prepare(e: _QEnv, s: _QS) -> _QS:
    return replace(s, inputs=_ap.gdn_prepare_abi_ports(e.node, s.inputs))


def _q_recurrent_ports(e: _QEnv, s: _QS, mode: Literal["local", "scan", "output", "kda", "decode"]) -> _QS:
    dt, (toks, heads, dk, dv) = node_dtype(e.node), _t.node_recurrent_dims(e.node)
    kh, rec = kernels(e.node).key_heads.value_or(0 if mode in {"kda", "decode"} else heads), e.node.execution.recurrent
    qk, hv, th = (toks, kh, dk), (toks, heads, dv), (toks, heads)
    match mode:
        case "local":
            ins = abi_port_list((("k", dt, qk), ("beta", dt, th), ("g_cumsum", "fp32", th)))
            return replace(s, inputs=ins, outputs=(port("a", "fp32", (toks, heads, rec.chunk.value)),))
        case "scan":
            st_dt, st_sh = e.graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype, (heads, dk, dv)
            ins = abi_port_list((("k", dt, qk), ("v", dt, hv), ("w", dt, (toks, heads, dk)), ("g", "fp32", th), ("h0", st_dt, st_sh)))
            outs = abi_port_list((("h", dt, (rec.chunks.value_or(0), *st_sh)), ("v_new", dt, hv), ("ht", st_dt, st_sh)))
            return _QS(s.abi_id, "chunk_fwd_h", ins, outs)
        case "output":
            ch = rec.chunk.value_or(0)
            ins = abi_port_list((("q", dt, qk), ("k", dt, qk), ("v", dt, hv), ("h", dt, ((toks + ch - 1) // ch, heads, dk, dv)), ("g", "fp32", th)))
            return _QS(s.abi_id, "chunk_fwd_o", ins, (port("o", dt, hv),))
        case "kda":
            return _QS(s.abi_id, "recurrent_kda", abi_port_list((("q", dt, qk), ("k", dt, qk), ("v", dt, hv))), (port("out", dt, hv),))
        case "decode":
            return replace(s, inputs=abi_port_list((("query", dt, qk), ("key", dt, qk), ("value", dt, hv), ("beta", dt, th))))


def _q_recurrent(e: _QEnv, s: _QS) -> _QS | None:
    match e.nk, e.node.execution.recurrent.recurrent_attention_kind.text_or(""), e.node.semantic_kind:
        case "RecurrentKda", _, _:
            return _q_recurrent_ports(e, s, "kda")
        case _, "gdn", "recurrent_local" if not any(d in e.by_id and e.by_id[d].semantic_kind == "triangular_solve" for d in _t.node_deps(e.node)):
            return _q_recurrent_ports(e, s, "local")
        case _, "gdn", "recurrent_scan" if e.node.source_boundary == "kernel":
            return _q_recurrent_ports(e, s, "scan")
        case _, "gdn", "recurrent_output":
            return _q_recurrent_ports(e, s, "output")
    return None


def _q_gdn_packed(e: _QEnv, s: _QS) -> _QS | None:
    if not kernels(e.node).packed_gdn_prefill_inputs.value_or(False):
        return None
    ins, outs, motif = _ap.gdn_packed_prefill_abi_ports(e.node, e.graph, s.outputs)
    return _QS(s.abi_id, motif, ins, outs)


def _q_pack_qsa(e: _QEnv, s: _QS) -> _QS:
    return replace(
        s, inputs=(nq_port("raw_positions", "int64", (s.outputs[0].shape[0],)), nq_port("query_start_loc", "int32", (len(e.node.requests) + 1,))),
        outputs=(replace(s.outputs[0], role="group_indices"),),
    )


def _q_copy_select(e: _QEnv, s: _QS) -> _QS | None:
    st = unslot(kernels(e.node).state_shape)
    if st is None:
        return None
    ins = abi_port_list((("self", s.outputs[0].dtype, st), ("index", "int64", s.outputs[0].shape)))
    return replace(s, inputs=ins, outputs=(replace(s.outputs[0], role="out"),))


def _q_key_pool(e: _QEnv, s: _QS) -> _QS | None:
    if e.nk == _t.KEY_POOL_SYMBOL and len(s.inputs) == RANK_2:
        return replace(s, inputs=(replace(s.inputs[0], role="k", quant_mode="dense"),), outputs=(replace(s.outputs[0], role="pooled_k"),))
    return None


def _q_prepare_nonempty(e: _QEnv, s: _QS) -> _QS:
    reqs = kernels(e.node).native_requests.value_or(0)
    ins = (nq_port("raw_lengths", "int32", (reqs,)), nq_port("raw_positions", "int32", (reqs,)))
    return replace(s, inputs=ins, outputs=(port("nonempty_indices", "int32", (reqs,)),))


def _q_pool_key_indexer(e: _QEnv, s: _QS) -> _QS | None:
    return _wp(s, _ap.pool_key_indexer_abi_ports(e.node, s.inputs, s.outputs)) if len(s.inputs) == RANK_2 else None


def _q_attn_metadata(e: _QEnv, s: _QS) -> _QS | None:
    mc = unslot(e.node.execution.lowering.metadata_call)
    if (
        mc is not None and e.nk != cann_symbols.SparseFlashMlaMetadata and mc.abi_id != Slot.of("SparseFlashMlaMetadata")
        and not e.node.execution.attention.region_csa.value_or(False) and len(s.inputs) == len(s.outputs) == 1 and s.inputs[0].dtype == "int32"
    ):
        return _wp(s, _ap.gbsa_metadata_abi_ports(e.node, s.inputs, s.outputs))
    return None


def _q_draft_add(e: _QEnv, s: _QS) -> _QS | None:
    if e.node.role == "draft" and len(s.inputs) == 1 and any(d in e.by_id and _t.is_draft_context_query_ready(e.by_id[d]) for d in _t.node_deps(e.node)):
        return replace(s, inputs=(s.inputs[0], port("x2", s.outputs[0].dtype, s.inputs[0].shape)))
    return None


def _q_interleaved_qkvzba(e: _QEnv, s: _QS) -> _QS | None:
    return replace(s, inputs=(s.outputs[0],), outputs=(s.outputs[0],)) if kernels(e.node).interleaved_qkvzba.value_or(False) else None


def _q_norm(e: _QEnv, s: _QS) -> _QS:
    return _wp(s, _ap.norm_abi_ports(e.node, s.inputs, s.outputs))


def _q_layernorm(_e: _QEnv, s: _QS) -> _QS | None:
    if len(s.inputs) == len(s.outputs) == 1:
        return replace(s, inputs=(replace(s.inputs[0], role="x", layout="ND", quant_mode="dense"),), outputs=(replace(s.outputs[0], role="y", layout="ND"),))
    return None


def _q_quantize(e: _QEnv, s: _QS) -> _QS | None:
    if len(s.inputs) != 1:
        return None
    n = e.node
    outs = tuple(replace(p, role="scale" if p.role in _t.SCALE_OUTPUTS else "y") for p in s.outputs)
    ins, abi_id, motif = (replace(s.inputs[0], role="x", layout="ND", quant_mode="dense"),), s.abi_id, s.motif
    if (
        e.hw.soc_arch == "A5" and len(outs) == RANK_2 and outs[1].dtype == "fp8_e8m0"
        and (outs[0].dtype == "fp4_e2m1" or (outs[1].shape[-1:] == (RANK_2,) and len(outs[1].shape) > len(outs[0].shape))
             or (len(outs[0].shape) == len(outs[1].shape) == RANK_2
                 and outs[1].shape == (outs[0].shape[0], (outs[0].shape[1] + _t.MX_SCALE_DEFAULT_GROUP - 1) // _t.MX_SCALE_DEFAULT_GROUP)))):
        abi_id = cann_symbols.DynamicMxQuant
    elif (
        abi_id == n.semantic_kind and not e.nk and not _t.is_swiglu_quantize(n) and "situ" not in n.execution.fusion.member_recipes
        and (
            "activation_scales" in _t.node_output_names(n) or n.ports.primary_output == Slot.of(_dt.PortName("payload"))
            or n.quant.activation_scale_format.present) and outs and (outs[0].dtype in _BLOCK_QUANT_OUTS
            or (n.quant.activation_group_size.present and bool(outs[0].shape) and 0 < n.quant.activation_group_size.value < outs[0].shape[-1]))):
        abi_id = cann_symbols.DynamicBlockQuantV2
    return _QS(cann_symbols.SwiGluQuant, "swiglu_quant", ins, outs) if _t.is_swiglu_quantize(n) else _QS(abi_id, motif, ins, outs)


def _q_moe_gating(e: _QEnv, s: _QS) -> _QS | None:
    if not ({"weights", "ids"} <= set(_t.node_output_names(e.node))):
        return None
    ins, outs = s.inputs, s.outputs
    m_ins = (tuple(replace(p, role=r, quant_mode="dense") for p, r in zip(ins, ("x", "bias")[:len(ins)], strict=True)) if len(ins) <= _MAX_TOPK_SCORE_OPERANDS else ins)
    wp, ip = next((p for p in outs if p.role == "weights"), None), next((p for p in outs if p.role == "ids"), None)
    m_outs = (replace(wp, role="y"), replace(ip, role="expert_idx"), port("out", "fp32", m_ins[0].shape)) if wp and ip else outs
    return replace(s, inputs=m_ins, outputs=m_outs)


def _q_indexer_cache(e: _QEnv, s: _QS) -> _QS | None:
    n = e.node
    if e.nk not in {cann_symbols.IndexerQuantCache, _t.INDEXER_COMPRESS_EPILOG} or (
        e.nk == cann_symbols.IndexerQuantCache and n.quant.scale_dtype != Slot.of(_b.DTypeCode.FP32)
    ):
        return None
    vs = tuple(p.geometry.abi_physical_view for p in n.port_geometries if p.port.value == "index_cache" and p.direction == "inout")
    if len(vs) != 1 or tuple(p.role for p in s.inputs) != ("x", "slot_mapping"):
        raise ModelingError(f"indexer_cache_abi_requires_paged_pair:{n.op_id}")
    x, sl = s.inputs
    cs = vs[0].view_dims
    if len(cs) != _t.RANK_4 or len(x.shape) != RANK_2 or cs[-2] != 1 or sl.shape != (x.shape[0],) or sl.dtype != "int32":
        raise ModelingError(f"indexer_cache_abi_invalid_geometry:{n.op_id}")
    match e.nk:
        case _t.INDEXER_COMPRESS_EPILOG:
            width = x.shape[-1]
            pitch = width + int(dtype_bytes("fp32"))
            match True:
                case _ if (
                    width != _t.INDEXER_COMPRESS_GROUP or x.dtype not in {"bf16", "fp16"}
                    or n.quant.scale_count != Slot.of(1) or n.quant.scale_dtype != Slot.of(_b.DTypeCode.FP32)
                    or n.quant.payload_dtype != Slot.of(_b.DTypeCode.FP8_E4M3)
                    or len(n.ports.kv_ports) != 1 or n.ports.kv_ports[0].row_bytes != Slot.of(pitch)
                    or (vs[0].dtype, cs[-1]) not in {(_b.DTypeCode.FP8_E4M3, width), (_b.DTypeCode.UINT8, pitch)}
                ):
                    raise ModelingError(f"indexer_compress_epilog_invalid_byte_cache:{n.op_id}")
            c = nq_port("cache", "uint8", (cs[0], cs[1], cs[2], pitch))
            return replace(s, inputs=(c, replace(x, quant_mode="none"), sl), outputs=(c,))
        case _ if cs[-1] != x.shape[-1] or vs[0].dtype != _b.DTypeCode.FP8_E4M3:
            raise ModelingError(f"indexer_cache_abi_invalid_geometry:{n.op_id}")
    c = replace(nq_port("cache", "fp8_e4m3fn", cs), quant_mode="normal_block", scale_dtype="fp32")
    sc = nq_port("cache_scale", "fp32", (cs[0], cs[1], cs[2], 1))
    return replace(s, inputs=(c, sc, replace(x, quant_mode="normal_block", scale_dtype="fp32"), sl), outputs=(c, sc))


def _q_kv_cache(e: _QEnv, s: _QS) -> _QS:
    n, k = e.node, e.node.semantic_kind
    direct = n.execution.attention.direct_cache_write.value_or(False)
    epilog = (
        k in {"kv_compress", "kv_compress_epilog"}
        and (len(s.inputs[0].shape) in {RANK_2, _t.RANK_3} or direct or (not n.ports.kv_ports and s.inputs[0].dtype == node_dtype(n) == "bf16"))
        and (not n.ports.kv_ports or direct or e.nk in {"KvCompressEpilog", "KvCompressEpilogV2"})
    )
    if epilog or (e.nk in _ap.SCATTER_ND_ALL_KINDS and len(s.inputs) == 1):
        return _wp(s, _ap.kv_compress_abi_ports(n, e.hw, e.graph, s.inputs[0]))
    return _wp(s, _ap.cache_abi_ports(n, s.inputs, s.outputs))


def _q_rotary(e: _QEnv, s: _QS) -> _QS | None:
    n = e.node
    if _t.is_split_qkv_rope(n) or (n.semantic_kind == "elementwise" and not (n.execution.attention.rotary_dim.present and not e.nk)):
        return None
    return _wp(s, _ap.rotary_abi_ports(n, s.inputs, s.outputs, n.semantic_kind))


def _q_group_topk(e: _QEnv, s: _QS) -> _QS | None:
    if (
        e.node.execution.moe.router_topk_mode != Slot.of("group_score")
        or not (len(s.inputs) == len(s.outputs) == 1 and len(s.inputs[0].shape) == len(s.outputs[0].shape) == RANK_2)):
        return None
    r_n, exps, g_cnt = s.inputs[0].shape[0], s.inputs[0].shape[1], s.outputs[0].shape[1]
    if not g_cnt or exps % g_cnt != 0:
        return s
    v = replace(s.outputs[0], shape=(r_n * g_cnt, _ROUTER_GROUP_TOP2))
    return replace(s, inputs=(replace(s.inputs[0], shape=(r_n * g_cnt, exps // g_cnt)),), outputs=(v, replace(v, dtype="int64")))


def _q_native_mul(e: _QEnv, s: _QS) -> _QS | None:
    t_ins = e.node.ports.tensor_inputs
    if len(s.inputs) == len(s.outputs) == 1 and len(t_ins) == RANK_2 and t_ins[1].port.value == "x2" and t_ins[1].shape.present:
        x1 = replace(s.inputs[0], role="x1", shape=s.outputs[0].shape, quant_mode="dense")
        return replace(s, inputs=(x1, port("x2", s.inputs[0].dtype, t_ins[1].shape.value)))
    return None


def _q_recover_verify(e: _QEnv, s: _QS) -> _QS:
    return _QS(e.nk, "gdn_recoverssm_verify", _ap.gdn_verify_abi_ports(kernels(e.node).recurrent.value), s.outputs)


def _q_recover_commit(e: _QEnv, s: _QS) -> _QS:
    st_sh = (*s.outputs[0].shape, e.node.execution.recurrent.dk.value_or(0))
    st_p = port("state", _t.slot_text(e.node.quant.state_dtype), st_sh)
    ins = (st_p, port("replay", "fp32", st_sh), nq_port("state_indices", "int32", (kernels(e.node).active_sequences.value_or(0),)))
    return _QS(e.nk, s.motif, ins, (replace(st_p, role="state_out"),))


def _q_commit_plan(e: _QEnv, s: _QS) -> _QS:
    b = _t.node_shape(e.node)[0]
    return _QS(
        s.abi_id, "prepare_commit_plan",
        (*(nq_port(r, "int32", (b,)) for r in ("num_accepted", "request_indices", "state_indices")), nq_port("query_start_loc", "int32", (b + 1,))),
        abi_port_list((("commit_lens", "int32", (b,)), ("final_state_indices", "int32", (b,)))),
    )


def _q_diffusion_norm_rope(e: _QEnv, _s: _QS) -> _QS:
    diff = kernels(e.node).diffusion.value
    nrm = diff.norm_rope.value
    img = (nrm.batch_size, nrm.image_seq_len, nrm.num_heads, nrm.head_dim)
    res = (nrm.batch_size, nrm.image_seq_len + nrm.encoder_seq_len, nrm.num_heads, nrm.head_dim)
    qkv = ("query", "key", "value")
    return _QS("RmsNormRopeConcatFused", "norm_rope_concat", tuple(port(r, diff.dtype, img) for r in qkv), tuple(port(f"{r}_output", diff.output_dtype, res) for r in qkv),)


def _q_draft_scatter(e: _QEnv, s: _QS) -> _QS:
    out = s.outputs[0]
    r_n, vocab, dv = out.shape[0], out.shape[1], e.node.execution.speculation.draft_vocab_size.value_or(0)
    var = port("var", out.dtype, (r_n, vocab))
    ins = (var, port("indices", "int64", (r_n * dv, len(out.shape))), port("updates", var.dtype, (r_n * dv,)))
    return replace(s, inputs=ins, outputs=(replace(out, role="var"),))


def _prim_declared(e: _QEnv, s: _QS) -> _QS:
    nat = e.node.execution.lowering.native_implementation.value
    aid, dt = nat.abi_id.value_or(s.abi_id), node_dtype(e.node)
    # CANN entries such as Embedding can serve several motifs. Keep the
    # caller's semantic kind when the registry has no more specific motif.
    motif = next((r.graph_motif for r in e.snap.entries if r.graph_motif and aid in {r.symbol_or_kernel, r.abi_id}), s.motif)
    inputs = _t.native_input_ports(nat, dt)
    if (aid in {cann_symbols.SparseAttnSharedkv, cann_symbols.SparseAttnSharedkvMetadata}
            or e.node.execution.recurrent.state_contract.text_or("") in {"commit_plan", "conv_compact", "commit"}):
        inputs = tuple(replace(p, quant_mode="none") if p.dtype == "int32" else p for p in inputs)
    return _QS(aid, motif, inputs, tuple(_t.native_tensor_port(p, dt) for p in nat.outputs))


def _prim_attn_res(e: _QEnv, s: _QS) -> _QS:
    res_p, dt = {v.port.value: v for v in e.node.ports.tensor_inputs}, node_dtype(e.node)
    return replace(s, inputs=tuple(_t.tensor_port(res_p[r], r, dt) for r in _t.ATTN_RES_INPUTS if r in res_p),
        outputs=tuple(p for r in _ATTN_RES_OUTPUTS for p in s.outputs if p.role == r),)


_BY_HIGH_NK: Final[Mapping[str, _SpecFn]] = MappingProxyType({cann_symbols.MsaIndexScore: _q_msa_score, cann_symbols.KvRmsNormRopeCacheV2: _q_kv_rope_cache,})
_BY_TAIL_NK: Final[Mapping[str, _SpecFn]] = MappingProxyType({
    "RecurrentKda": _q_recurrent, _PACK_QSA_INDICES_SYM: _q_pack_qsa,
    _t.PREPARE_NONEMPTY_SYMBOL: _q_prepare_nonempty, _t.POOL_KEY_INDEXER_SYMBOL: _q_pool_key_indexer, "Mul": _q_native_mul,
})
_BY_REC_VARIANT: Final[Mapping[str, _SpecFn]] = MappingProxyType({"recover_ssm_verify": _q_recover_verify, "recover_ssm_commit": _q_recover_commit,})
_BY_SEMANTIC_KIND: Final[Mapping[str, _SpecFn]] = MappingProxyType({
    "embedding": _q_embedding, "pad": _q_pad, "mla_prolog": _q_mla_prolog,
    **dict.fromkeys(_ATTN_Q_KINDS, _q_attention),
    "gdn_gating": _q_gdn_gating, "gdn_prepare": _q_gdn_prepare, "gdn": _q_gdn_packed,
    **dict.fromkeys(("recurrent_local", "recurrent_scan", "recurrent_output"), _q_recurrent),
    "copy": _q_copy_select, "tensor_select": _q_copy_select, "key_pool": _q_key_pool,
    "attention_metadata": _q_attn_metadata, "add": _q_draft_add, "tensor_copy": _q_interleaved_qkvzba,
    "rmsnorm": _q_norm, "add_rmsnorm": _q_norm, "layernorm": _q_layernorm, "quantize": _q_quantize,
    "moe_gating_topk": _q_moe_gating, "moe_gating_topk_hash": _q_moe_gating,
    **dict.fromkeys(_KV_COMP_KINDS, _q_kv_cache),
    "indexer_quant_cache": _q_indexer_cache,
    "rotary": _q_rotary, "inplace_partial_rotary_mul": _q_rotary, "elementwise": _q_rotary, "topk": _q_group_topk,
})


def _specialize_primary(e: _QEnv, s: _QS, declared_ports: bool) -> _QS:
    n = e.node
    sk, k_decl = n.semantic_kind, kernels(n)
    if n.semantics.present and isinstance(vec := n.semantics.value, _os.VectorSemantics) and (res := _specialize_vector(e, vec, s)) is not None:
        return res
    if e.nk == _t.INDEXER_COMPRESS_EPILOG:
        # Packed index pages are in-place operands. Their ABI also carries
        # the destination byte page, beyond the two declared read views.
        packed = _q_indexer_cache(e, s)
        if packed is None:
            raise ModelingError(f"packed_indexer_cache_query_missing:{n.op_id}")
        return packed
    if declared_ports:
        return _prim_declared(e, s)
    if sk in _t.OFFLOAD_DIRECTIONS:
        return _QS(*_ap.offload_abi_ports(n))
    if sk == "mul" and (res := _q_mul(e, s)) is not None:
        return res
    if _t.is_vision_attention(n):
        sc = _ActParam("scale", n.execution.attention.softmax_scale.value_or(0.0))
        return replace(s, outputs=(replace(s.outputs[0], shape=s.inputs[0].shape),), act_params=(sc,))
    if (fn := _BY_HIGH_NK.get(e.nk)) is not None and (res := fn(e, s)) is not None:
        return res
    if (n.logical_attrs.native_kind == Slot.of(_dt.SymbolName(cann_symbols.QuantLightningIndexerV2))
        and len(s.inputs) == len(_t.node_deps(n)) and len(s.inputs) in {_ap.QUANT_INDEXER_BASE_INPUTS, _ap.QUANT_INDEXER_FILTERED_INPUTS}):
        return replace(s, inputs=_ap.quant_indexer_v2_abi_ports(n, e.graph, s.inputs, s.outputs, e.by_id))
    if not e.ideal and _t.is_hc_native_op(n):
        aid, motif, ins, outs, params = _ap.hc_native_abi_ports(n.op_id, n.execution, s.inputs, s.outputs)
        return _QS(aid, motif, ins, outs, tuple(_ActParam(k, v) for k, v in params))
    if _t.sparse_mla_prefill(n) or k_decl.paired_float_sfa.value_or(False):
        return _QS(*_ap.sparse_mla_prefill_abi_ports(n, e.snap, e.graph, s.inputs, s.outputs))
    if e.boundary == "grouped_epilogue" or _t.is_matrix(sk, n):
        return _specialize_matrix(e, s)
    ac = unslot(n.execution.attention.attention_contract)
    if not e.ideal and ac is not None and ac.abi.value in _ap.MQSMLA_ABIS:
        return _QS(*_ap.mqsmla_abi_ports(n))
    if _t.is_attn_res(n):
        return _prim_attn_res(e, s)
    rc = unslot(k_decl.recurrent)
    candidates = (_BY_SEMANTIC_KIND.get(sk), _BY_TAIL_NK.get(e.nk), _BY_REC_VARIANT.get(rc.variant) if rc is not None and rc.gdn.present else None,)
    for specialize in candidates:
        if specialize is not None and (res := specialize(e, s)) is not None:
            return res
    if k_decl.packed_gdn_decode_inputs.value_or(False):
        return _q_recurrent_ports(e, s, "decode")
    if k_decl.indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and len(s.inputs) == RANK_2:
        return _wp(s, _ap.qsa_indexer_abi_ports(n, s.inputs, s.outputs))
    if k_decl.diffusion.present and k_decl.diffusion.value.norm_rope.present:
        return _q_diffusion_norm_rope(e, s)
    if n.execution.recurrent.state_contract == Slot.of("commit_plan"):
        return _q_commit_plan(e, s)
    if n.execution.speculation.draft_vocab_size.present and len(s.inputs) == len(s.outputs) == 1:
        return _q_draft_scatter(e, s)
    return s


def _finalize_collectives_and_routing(e: _QEnv, s: _QS) -> tuple[_QS, str]:
    node, ins, outs = e.node, s.inputs, s.outputs
    abi_id, motif, act_p = s.abi_id, s.motif, s.act_params
    kind, disp = node.semantic_kind, "moe_dispatch" in node.execution.fusion.semantic_effects
    inline_sc = disp and len(outs) == RANK_2 and outs[1].role == "activation_scales"
    if inline_sc and kind in {"alltoall", "alltoallv"}:
        outs = (outs[0],)
    a2a_pl, a2av_d = kind == "alltoall" and len(ins) > 1 and len(outs) == 1, kind == "alltoallv" and (disp or inline_sc)
    if (a2a_pl or a2av_d) and outs[0].shape:
        pl = next((p for p in ins if p.role not in _t.MATRIX_AUXILIARY_ROLES and p.shape
            and p.shape[-1] == outs[0].shape[-1] and (a2a_pl or len(p.shape) == len(outs[0].shape))), None)
        if pl is not None:
            ins = (pl,)
    if kind in _t.COLLECTIVES | frozenset(_t.COLLECTIVE_FAMILY_ALIASES) and len(ins) == len(outs) == 1:
        ins, outs = (replace(ins[0], role="x", quant_mode="dense"),), (replace(outs[0], role="y"),)
        if kind == "engram_broadcast":
            motif = "catalog_engram_tp_broadcast"
        sp_on = node.sharding.sequence_parallel.value.enabled if node.sharding.sequence_parallel.present else node.sharding.sp.value_or(False)
        if (peer_r := kernels(node).kv_history_peer_rows).present:
            ins = (port("x", outs[0].dtype, (peer_r.value, *outs[0].shape[1:])),)
        elif (sp_on and (in_s := tuple(node.ports.input_shape.value_or(_t.layout_shape(node.ports.source_layout))))
            and (out_s := tuple(node.ports.output_shape.value_or(_t.layout_shape(node.ports.output_layout))))):
            ins, outs = (replace(ins[0], shape=in_s),), (replace(outs[0], shape=out_s),)
        if kind == "alltoall" and _t.axis(node) == "local_tp" and prod(ins[0].shape) == prod(outs[0].shape):
            el = prod(ins[0].shape)
            ins, outs = (replace(ins[0], shape=(el,), layout="ND"),), (replace(outs[0], shape=(el,), layout="ND"),)
    if _t.is_pcp_index_gather(node, e.by_id) and len(outs) == 1:
        ins, outs = (port("x", outs[0].dtype, (node.sharding.pcp_peer_rows.value_or(0), *outs[0].shape[1:])),), (replace(outs[0], role="y"),)
    elif _t.is_dcp_query_allgather(node) and e.group.present and len(e.group.value.ranks) > 1:
        r_n, heads, hw_d = _t.node_shape(node)[:_t.RANK_3]
        ranks, dt = len(e.group.value.ranks), node_dtype(node)
        if heads % ranks == 0:
            ins, outs = (port("x", dt, (r_n * (heads // ranks) * hw_d,)),), (port("y", dt, (r_n * heads * hw_d,)),)
    act_k = (
        "swiglu" if (e.boundary in {"shared_dequant", "grouped_epilogue"} or _t.is_swiglu_quantize(node))
        else (node.logical_attrs.activation_kind.value_or("none") if kind in _ACT_QUERY_FAMS else "none")
    )
    if (
        e.boundary == "grouped_epilogue" and node.semantics.present
        and isinstance(alg := node.semantics.value, _os.NormPointwiseSemantics) and alg.activation.clamp_limit.present):
        act_p = (_ActParam("swiglu_limit", alg.activation.clamp_limit.value),)
    if kind == "swiglu" and act_k == "swiglustep":
        abi_id, motif = "_swiglustep_kernel", "swiglustep"
        ins, outs = (replace(ins[0], role="x", quant_mode="dense"), *ins[1:]), (replace(outs[0], role="out"), *outs[1:])
    elif _t.is_route_pack_op(node) or _t.is_route_unpack_op(node) or _t.is_moe_receive_reorder(node) or _t.is_moe_combine_unorder(node):
        abi_id, motif, ins, outs = _ap.routing_abi_ports(node, ins, outs)
    return _QS(abi_id, motif, ins, outs, act_p), act_k


def build_abi_query(
    node: _t.Node, hw: _t.HwEnv, snap: _t.AbiSnap, graph: _t.Graph, group: _t.CommSlot,
    inputs: AbiPorts, outputs: AbiPorts, by_id: _t.NodesById, *, ideal: bool = False) -> Slot[AbiQueryKey]:
    nat, boundary = unslot(node.execution.lowering.native_implementation), swiglu_boundary_logical(node).text_or("")
    decl_p = not ideal and not boundary and nat is not None and nat.abi_id.present and bool(nat.inputs and nat.outputs)
    if outputs:
        inputs = outputs if node.semantic_kind == "fill" and len(outputs) == 1 else _v.materialization_inputs(node, inputs, outputs[0])
    if (not inputs or not outputs) and not decl_p and node.semantic_kind not in _t.OFFLOAD_DIRECTIONS:
        return _ES
    if len(inputs) == len(outputs) == 1 and node.semantic_kind == "elementwise" and node.ports.source_layout.present and not node.semantics.present:
        c_sh = _t.layout_shape(node.ports.source_layout)
        if c_sh == outputs[0].shape and prod(c_sh) <= prod(inputs[0].shape):
            inputs = (replace(inputs[0], shape=c_sh),)
    env = _QEnv(node, hw, snap, graph, group, by_id, _t.native_kind(node), boundary, ideal)
    prim = _specialize_primary(env, _QS(node.semantic_kind, node.semantic_kind, inputs, outputs), decl_p)
    if prim.override.present:
        return prim.override
    st, act_k = _finalize_collectives_and_routing(env, prim)
    attrs, grp = node.logical_attrs, unslot(group)
    width = len(grp.ranks) if grp is not None else 1
    dflt_pl = "ub_ccu_intramachine" if hw.soc_arch == "A5" else "hccs_single_node"
    place = "local" if width <= 1 or grp is None else LookupResult.find(_PLACE_BY_XPORT, grp.transport).value_or(dflt_pl)
    return Slot.of(AbiQueryKey.create(soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=st.abi_id, graph_motif=st.motif,
        model_scope="draft" if node.role == "draft" else "target", draft_quant_mode=attrs.draft_quant_mode.value_or("none"),
        pr_track="shipping", operands=st.inputs, outputs=st.outputs, rank_placement=operator_choice(place, _RANK_PLACEMENTS),
        world_size=width, comm_group_id=grp.group_id if grp is not None else "none", comm_domain_width=width,
        comm_dtype=attrs.comm_dtype.value.value if attrs.comm_dtype.present else "none",
        reduction_kind=attrs.reduction_kind.value_or("none"), activation_kind=act_k,
        activation_params=tuple((p.name, p.value) for p in st.act_params),
        has_bias=attrs.has_bias.value_or(False), has_active_mask=attrs.has_active_mask.value_or(False),
        dispatch_quant_mode=attrs.dispatch_quant_mode.value_or(-1),
        shared_experts_per_rank=attrs.shared_experts_per_rank.value_or(0), top_k=attrs.top_k.value_or(0),
        moe_expert_num=attrs.num_experts.value_or(0),
        qk_rope_head_dim=attrs.qk_rope_head_dim.value_or(_ap.MQSMLA_ROPE_WIDTH if st.abi_id in _ap.MQSMLA_ABIS else 0),
        mla_variant="latent_mla" if attrs.program_kind.text_or("") in {"indexed_attention", "latent_attention"} else "none",
        sfa_dcp_active=attrs.sfa_dcp_active.value_or(False), pcp_size=graph.parallel.pcp,
        kv_cache_dtype=graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value,
        has_kpool_indexer=attrs.has_kpool_indexer.value_or(False), dcp_size=graph.parallel.dcp,
        is_act_and_mul=attrs.is_act_and_mul.value_or(False), enabled_stack_passes=frozenset(),
        stack_or_cann_version=StackReleasePin.IDEAL_TARGET.value if ideal else _ar._release(snap).raw_version,
    ))
