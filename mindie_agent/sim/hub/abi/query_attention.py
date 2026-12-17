# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Attention, KV-cache, and recurrent caller query port projectors.

[Role]
  Register dict-dispatched domain port projectors (``ATTENTION_PROJECTORS``)
  for FIA, DSA, paired sparse MLA, TurboQuant, KV-cache scatter, and recurrent
  linear-attention / causal-convolution kernels.
[Invariants]
  Pure value transformations returning updated ``AbiQueryKey`` or ``None`` to
  fall through to declarative port-role specs; strictly Layer 3 acyclic.
[Timeouts & Locks]
  In-memory tuple/dataclass transforms only; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input queries or nodes.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SCATTER_PA_KV_CACHE
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

from .types import FLOAT16_DTYPES, AbiCallContext, AbiDescriptor, dense_port, project_ports

ProjectorFn = Callable[[AbiCallContext, AbiDescriptor, AbiQueryKey], AbiQueryKey | None]

_TQ4_ORI_WIDTH = 512
_TQ4_CMP_WIDTH = 258
_TQ4_ROPE_DIM = 64
_TQ4_PAGE_SIZE = 128
_TQ4_TOPK = 512
_PACKED_SFA_DTYPES = frozenset({"int8", "fp8_e4m3fn", "fp8_e5m2"})
_CACHE_DTYPE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "bfloat16": "bf16", "float16": "fp16", "float8_e4m3fn": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
})
_SCATTER_PA_FULL_ROLES = ("key", "value", "key_cache", "value_cache", "slot_mapping")
_CACHE_SCATTER_KINDS = frozenset({"cache_store", "kv_cache_write", "kv_store", "paged_cache_scatter"})
_RANK_3D = 3


def _ctrl(role: str, shape: tuple[int, ...], dtype: str = "int32") -> OperandPortSig:
    return OperandPortSig.create(role, dtype, "ND", False, shape, "none", (), "none", ())


def _fia_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if not query.outputs or len(query.operands) < 2:
        return query
    out, *stats = query.outputs
    if stats and (
        len(stats) != 1 or call.source.dcp.value_or(query.dcp_size) <= 1
        or len(out.shape) != _RANK_3D or stats[0].dtype != "fp32" or stats[0].shape != out.shape[:2]
    ):
        return query
    q_port = next((p for p in query.operands if p.role in {"q", "query"}), query.operands[0])
    kv = tuple(p for p in query.operands if p is not q_port)
    if query.mla_variant == "latent_mla" and call.op.logical_attrs.program_kind.text_or("") == "indexed_attention":
        payload = tuple(p for p in kv if p.dtype not in {"int32", "int64"})
        if tuple(p.role for p in payload) != ("k", "v"):
            if not payload or len(payload) > 2 or any(
                (p.dtype, p.scale_dtype, p.layout) != (payload[-1].dtype, payload[-1].scale_dtype, payload[-1].layout)
                for p in payload
            ):
                return query
            kv = (next((p for p in reversed(payload) if 0 not in p.shape), payload[-1]),)
        else:
            kv = payload
    if len(kv) not in {1, 2}:
        return query
    kv = (kv[0], kv[0]) if len(kv) == 1 else kv
    kv_ports = tuple(
        replace(p, layout="ND", quant_mode="per_channel_int8", scale_dtype="fp32")
        if p.dtype == "int8" and p.quant_mode == "dense" else replace(p, layout="ND")
        for p in kv
    )
    # npu_fused_infer_attention_score_v2 returns the per-head log-sum-exp
    # alongside the partial result when the DCP caller sets softmax_lse_flag.
    outputs = tuple(replace(port, layout="ND") for port in query.outputs)
    return project_ports(
        replace(query, operands=(replace(q_port, layout="ND"), *kv_ports), outputs=outputs),
        ("q", "k", "v"), ("out", "softmax_lse") if stats else ("out",),
    )


def _paired_float_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if query.abi_id == abi.symbol or query.world_size != 1 or tuple(p.role for p in query.operands) != ("query", "key", "value", "sparse_indices"):
        return query
    outputs = query.outputs[:1]
    if call.source.dcp.value_or(query.dcp_size) > 1:
        if len(query.outputs) != 3 or len(query.operands[0].shape) != _RANK_3D:
            raise ModelingError(f"sparse_mla_statistics_required:{call.op.op_id}")
        rows, heads, _ = query.operands[0].shape
        kv_heads = call.source.kv_heads.value_or(1)
        if not kv_heads or heads % kv_heads:
            raise ModelingError(f"sparse_mla_statistics_head_group_invalid:{call.op.op_id}")
        out, mx, tot = query.outputs
        stat_shape = (kv_heads, rows, heads // kv_heads)
        outputs = (out, replace(mx, shape=stat_shape), replace(tot, shape=stat_shape))
    return replace(query, outputs=outputs, graph_motif="custom_sparse_mla_attention")


def _paired_quant_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if (query.abi_id == abi.symbol or query.world_size != 1
            or tuple(p.role for p in query.operands[:4]) == ("query", "key", "value", "sparse_indices")
            or not query.operands or not query.outputs):
        return query
    out, q_port = query.outputs[0], query.operands[0]
    if len(query.outputs) == 3:
        if (call.source.dcp.value_or(query.dcp_size) <= 1 or len(out.shape) != _RANK_3D
                or any(stat.dtype != DTypeCode.FP32.value or stat.shape != out.shape[:2]
                       for stat in (query.outputs[1], query.outputs[2]))):
            return query
        if len(q_port.shape) == _RANK_3D and q_port.shape[:2] == out.shape[1::-1]:
            q_port = replace(q_port, shape=(*out.shape[:2], q_port.shape[-1]))
    elif len(query.outputs) != 1:
        return query
    raw_cache_dt = canonical_format(query.kv_cache_dtype)
    cache_dt = "fp8_e4m3fn" if raw_cache_dt in {"fp8", "fp8_e4m3"} else raw_cache_dt
    if (len(out.shape) != _RANK_3D or out.dtype != "bf16" or cache_dt not in _PACKED_SFA_DTYPES
            or q_port.dtype != "bf16" or len(q_port.shape) != _RANK_3D or q_port.shape[:2] != out.shape[:2]):
        return query
    rows, heads, latent = out.shape
    rope = query.qk_rope_head_dim or call.abi.rope_dim.value_or(0)
    if q_port.shape[-1] == latent and not rope:
        rope = next((p.shape[-1] - latent for p in query.operands[1:] if p.dtype == "bf16" and p.shape and p.shape[-1] > latent), 0)
    indices = next((p for p in query.operands if p.role == "sparse_indices"), None) or next((p for p in query.operands if p.dtype == "int32"), None)
    if indices is None:
        return query
    kv_heads = call.source.kv_heads.value_or(1)
    if not kv_heads or heads % kv_heads:
        raise ModelingError(f"sparse_mla_statistics_head_group_invalid:{call.op.op_id}")
    cache = OperandPortSig.create("key", cache_dt, "PA_BBND", False, (), "none", (), "none", ())
    stats = OperandPortSig.create("softmax_max", "fp32", "ND", False, (kv_heads, rows, heads // kv_heads), "none", (), "none", ())
    return replace(
        query,
        operands=(replace(dense_port(q_port, "query"), layout="TND", shape=(rows, heads, max(q_port.shape[-1], latent + rope))),
                  cache, replace(cache, role="value"), replace(indices, role="sparse_indices", quant_mode="none")),
        outputs=(replace(out, role="attention_out", layout="TND"), stats, replace(stats, role="softmax_sum")),
        graph_motif="packed_sparse_mla_attention",
    )


def _mqsmla_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if abi.implementation == "cann_mixed_quant_sparse_flash_mla" and call.op.logical_attrs.fa_quant_mode.text_or("") == "turboquant_v4":
        if len(query.operands) < _RANK_3D or len(query.outputs) not in {1, 2}:
            return query
        q_port, k_port = query.operands[0], query.operands[1]
        if q_port.dtype != "bf16" or k_port.dtype != "int4" or len(q_port.shape) != _RANK_3D:
            return query
        active_q, heads, _ = q_port.shape
        batch = max(1, call.abi.active_requests.value_or(active_q))
        page_size = max(1, call.source.page_size.value_or(_TQ4_PAGE_SIZE))
        pages = max(1, ceil((k_port.shape[0] if k_port.shape else page_size) / page_size))
        ori_kv = OperandPortSig.create("ori_kv", "bf16", "PA_BBND", False, (pages, page_size, 1, _TQ4_ORI_WIDTH), "tq4_ori", (), "none", ())
        cmp_kv = OperandPortSig.create("cmp_kv", "uint8", "PA_BBND", False, (pages, page_size, 1, _TQ4_CMP_WIDTH), "tq4_cmp", (), "none", ())
        sinks = OperandPortSig.create("sinks", "fp32", "ND", False, (heads,), "dense", (), "none", ())
        operands = (
            dense_port(q_port, "q"), ori_kv, cmp_kv, _ctrl("cmp_sparse_indices", (active_q, 1, _TQ4_TOPK)),
            _ctrl("ori_block_table", (batch, pages)), _ctrl("cmp_block_table", (batch, pages)),
            _ctrl("cu_seqlens_q", (batch + 1,)), _ctrl("seqused_ori_kv", (batch,)), _ctrl("seqused_cmp_kv", (batch,)),
            sinks, _ctrl("metadata", (1,)),
        )
        out0 = replace(query.outputs[0], role="attn_out", layout="ND")
        outs: tuple[OperandPortSig, ...] = (out0,) if len(query.outputs) == 1 else (out0, replace(query.outputs[1], role="softmax_lse", dtype="fp32", layout="ND"))
        return replace(query, operands=operands, outputs=outs, graph_motif="mixed_quant_sparse_flash_mla",
                       qk_rope_head_dim=query.qk_rope_head_dim or call.abi.rope_dim.value_or(_TQ4_ROPE_DIM))
    return replace(query, operands=tuple(
        replace(p, dtype="fp8_e4m3fn") if p.role in {"ori_kv", "cmp_kv"} and p.dtype in {"fp8_e4m3", "float8_e4m3fn"} else p
        for p in query.operands
    ))


def _turboquant_sfa_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) < _RANK_3D:
        return None
    mode = call.op.logical_attrs.fa_quant_mode.text_or("")
    q_port, k_port, v_port = query.operands[:3]
    out0 = replace(query.outputs[0], role="attention_out", layout="TND")
    outs: tuple[OperandPortSig, ...] = (out0,) if len(query.outputs) == 1 else (out0, replace(query.outputs[1], role="softmax_lse", dtype="fp32", layout="ND"))
    rope = query.qk_rope_head_dim or call.abi.rope_dim.value_or(_TQ4_ROPE_DIM)
    if mode == "turboquant_sfa":
        if len(query.outputs) not in {1, 2} or q_port.dtype != "bf16" or k_port.dtype != "int4" or v_port.dtype != "int4" or len(q_port.shape) != _RANK_3D:
            return query
        return replace(
            query, graph_motif="kv_quant_sfa", qk_rope_head_dim=rope, outputs=outs,
            operands=(
                replace(dense_port(q_port, "query"), layout="TND"),
                replace(k_port, role="key", layout="PA_BBND", quant_mode="tq4_sfa", group_shape=(), scale_dtype="none", scale_shape=()),
                replace(v_port, role="value", layout="PA_BBND", quant_mode="tq4_sfa", group_shape=(), scale_dtype="none", scale_shape=()),
            ),
        )
    if call.arch == "A3" and query.kv_cache_dtype == "int8":
        idx = next((p for p in query.operands if p.dtype == "int32"), _ctrl("sparse_indices", ()))
        return replace(
            query, graph_motif="kv_quant_sfa", qk_rope_head_dim=rope, outputs=outs,
            operands=(
                replace(dense_port(q_port, "query"), layout="TND"),
                replace(k_port, role="key", dtype="int8", layout="PA_BBND", quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=()),
                replace(v_port, role="value", dtype="int8", layout="PA_BBND", quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=()),
                replace(idx, role="sparse_indices", quant_mode="none"),
            ),
        )
    return None


def _dsa_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if not query.operands or len(query.outputs) not in {1, 2}:
        return None
    by_role = {p.role: p for p in query.operands}
    if "metadata" in by_role and len(query.operands) >= 4:
        out = query.outputs[0]
        lse = query.outputs[1] if len(query.outputs) == 2 else replace(out, dtype="fp32", shape=out.shape[:-1])
        ops_in = (query.operands[0], by_role["ori_kv"], by_role["sparse_indices"], by_role["metadata"]) if {
            "ori_kv", "sparse_indices", "metadata"
        } <= by_role.keys() else query.operands
        return project_ports(replace(query, operands=ops_in, outputs=(out, lse)),
                             ("q", "ori_kv", "-ori_sparse_indices", "-metadata"), ("attn_out", "softmax_lse"))
    q_port = by_role["q"] if "q" in by_role else query.operands[0]
    if "ori_kv" in by_role:
        kv_ports = [by_role["ori_kv"]]
        if "cmp_kv" in by_role:
            kv_ports.append(by_role["cmp_kv"])
    else:
        kv_ports = [p for p in query.operands[1:] if p.dtype == "bf16"][:2]
    ops_in = (q_port, *kv_ports)
    return project_ports(replace(query, operands=ops_in), ("q", "ori_kv", "cmp_kv")[:len(ops_in)],
                         ("attn_out", "softmax_lse")[:len(query.outputs)])


def _paged_cache_scatter_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    is_cache = call.op.semantic_kind in _CACHE_SCATTER_KINDS or call.op.logical_attrs.cache_kind.present
    if (call.op.logical_attrs.cache_kind == Slot.of("index_store") and call.op.logical_attrs.kv_plane_count == Slot.of(1)
            and len(query.operands) == _RANK_3D and len(query.outputs) == 1):
        cache, slots, key = query.operands
        if (cache.role, slots.role) == ("key_cache", "slot_mapping") and key.dtype == cache.dtype == "bf16" and slots.dtype in {"int32", "int64"}:
            return project_ports(replace(query, operands=(key,)), ("key",), ("key_cache",))
    if len(query.operands) >= 2 or is_cache:
        query = replace(
            query,
            operands=tuple(replace(p, dtype=dt if (dt := _CACHE_DTYPE_ALIASES.get(p.dtype)) is not None else p.dtype) for p in query.operands),
            outputs=tuple(replace(p, dtype=dt if (dt := _CACHE_DTYPE_ALIASES.get(p.dtype)) is not None else p.dtype) for p in query.outputs),
        )
    if call.op.logical_attrs.cache_kind == Slot.of("index_store") and len(query.operands) == 2 and len(query.outputs) == 1:
        payload, scale = query.operands
        if payload.dtype == query.outputs[0].dtype == "int8" and scale.dtype == "fp16":
            query = replace(query, operands=(replace(payload, role="key"),))
    if len(query.operands) == 1 and len(query.outputs) == 1 and query.operands[0].role in {"key", "output"}:
        planes = call.op.logical_attrs.kv_plane_count.value_or(2)
        if planes == 1:
            return project_ports(query, ("key",), ("key_cache",))
        key_port, kv_dt = dense_port(query.operands[0], "key"), query.outputs[0].dtype
        if planes != 2 or key_port.dtype != kv_dt or query.outputs[0].layout != "ND":
            return query
        val_dim = call.source.value_head_dim.value_or(0)
        val_shape = (*key_port.shape[:-1], val_dim) if val_dim > 0 and key_port.shape else key_port.shape
        k_out = replace(query.outputs[0], role="key_cache", dtype=kv_dt)
        projected = replace(query, operands=(key_port, replace(key_port, role="value", shape=val_shape)),
                            outputs=(k_out, replace(k_out, role="value_cache")))
    else:
        count = len(query.operands)
        if count not in {2, 3, 4, 5} or len(query.outputs) not in {1, 2}:
            return query
        key, value = query.operands[:2]
        if (key.role, value.role) != ("key", "value") and not is_cache:
            return query
        if count == len(_SCATTER_PA_FULL_ROLES) and tuple(p.role for p in query.operands) == _SCATTER_PA_FULL_ROLES:
            projected = project_ports(query, _SCATTER_PA_FULL_ROLES, ("key_cache", "value_cache"))
        else:
            if len(query.outputs) == 1:
                cache = query.outputs[0]
                if key.dtype != cache.dtype or value.dtype != cache.dtype:
                    return query
                query = replace(query, outputs=(cache, cache))
            if count == _RANK_3D and query.operands[-1].dtype in {"int32", "int64"} and (
                query.operands[-1].role in {"slot_mapping", "slots", "slot_ids"} or is_cache
            ):
                query = replace(query, operands=(key, value, *query.outputs, query.operands[-1]))
                count = len(_SCATTER_PA_FULL_ROLES)
            projected = project_ports(query, _SCATTER_PA_FULL_ROLES[:count], ("key_cache", "value_cache"))
    if abi.symbol == cann_symbols.ScatterPaKvCache and len(projected.operands) in (2, len(_SCATTER_PA_FULL_ROLES)):
        key, value = projected.operands[:2]
        key_cache, value_cache = projected.outputs
        slot = projected.operands[-1] if len(projected.operands) == len(_SCATTER_PA_FULL_ROLES) else _ctrl("slot_mapping", (key.shape[0],))
        return replace(projected, operands=(key, key_cache, slot, value, value_cache))
    return projected


def _gdn_gating_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) == 4 or not query.outputs or len(query.operands) not in {1, 2}:
        return query
    beta = next((p for p in query.outputs if p.role in {"beta", "beta_output", "bf16_beta"}), query.outputs[0])
    shape = (beta.shape[1], beta.shape[2]) if len(beta.shape) == _RANK_3D and beta.shape[0] == 1 else beta.shape
    if not shape or not shape[-1]:
        return query
    a = query.operands[0]
    if len(query.operands) == 1:
        if not a.shape or a.shape[:-1] != shape[:-1] or a.shape[-1] != 2 * shape[-1]:
            return query
        a = b = replace(a, shape=shape)
    else:
        b = query.operands[1]
        active, physical = call.abi.graph_active_query_rows.value_or(0), call.source.graph_physical_query_rows.value_or(0)
        if call.abi.graph_captured.value_or(False) and 0 < active < physical and shape[0] == active and a.shape == b.shape == (physical, *shape[1:]):
            a, b = replace(a, shape=shape), replace(b, shape=shape)
        if a.shape != shape or b.shape != shape:
            return query
    param = OperandPortSig.create("a_log", "fp32", "ND", False, (shape[-1],), "dense", (), "none", ())
    decay = next((p for p in query.outputs if p.role in {"decay", "g", "fp32_decay"}), None)
    g = replace(decay, role="g") if decay is not None else replace(beta, role="g", dtype="fp32")
    return replace(query, operands=(param, dense_port(a, "a"), dense_port(b, "b"), replace(param, role="dt_bias")),
                   outputs=(g, replace(beta, role="beta_output")))


def _causal_conv_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if call.op.semantic_kind not in {"short_convolution", "causal_conv1d_fn"} or not query.operands or len(query.outputs) != 1:
        return query
    ports = {p.role: p for p in query.operands}
    weight, state = ports.get("weight"), ports.get("conv_states")
    output = query.outputs[0]
    kernel, history, state_dt = call.abi.kernel_width.value_or(0), call.abi.state_history_slots.value_or(0), call.source.state_dtype.value_or("")
    if (weight is not None and state is not None) or not output.shape or (weight is None and kernel <= 0) or (state is None and (history <= 0 or not state_dt)):
        return query
    channels = output.shape[-1]
    act = ports.get("x")
    if act is None:
        act = query.operands[0]
        if act.role in {"weight", "conv_states"} or len(act.shape) != len(output.shape) or any(s < u for s, u in zip(act.shape, output.shape, strict=True)):
            return query
        act = replace(act, shape=output.shape)
    if weight is None:
        weight = OperandPortSig.create("weight", canonical_format(call.abi.prepared_weight_dtype.text_or(act.dtype).lower()), "ND", False, (kernel, channels), "dense", (), "none", ())
    if state is None:
        rows = call.abi.state_rows.value_or(0)
        st_shape = (rows, history, channels) if rows > 0 else (history, channels)
        state = OperandPortSig.create("conv_states", canonical_format(state_dt.lower()), "ND", False, st_shape, "dense", (), "none", ())
    return replace(query, operands=(dense_port(act, "x"), weight, state), outputs=(replace(output, role="y"),))


def _causal_conv_fn_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    kernel = call.abi.kernel_width.value_or(0)
    if not query.operands or any(p.role == "weight" for p in query.operands) or len(query.outputs) != 1 or kernel <= 0:
        return None
    x, out = query.operands[0], query.outputs[0]
    if len(x.shape) != 2:
        return None
    width = sum(p.shape[1] for p in query.operands) if (
        len(query.operands) == _RANK_3D and x.dtype in FLOAT16_DTYPES
        and all(len(p.shape) == 2 and p.shape[0] == x.shape[0] and p.dtype == x.dtype for p in query.operands)
    ) else x.shape[1]
    if out.shape not in {(x.shape[0] * width,), (x.shape[0], width)}:
        return None
    shape = (x.shape[0], width)
    wt = OperandPortSig.create("weight", x.dtype, "ND", False, (kernel, width), "dense", (), "none", ())
    return project_ports(replace(query, operands=(replace(x, shape=shape, layout="ND"), wt), outputs=(replace(out, shape=shape, layout="ND"),)), ("x", "weight"), ("y",))


def _recurrent_gdn_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 4 or len(query.outputs) != 1:
        return query
    q, k, v, b = query.operands
    tokens = call.op.logical_attrs.num_tokens.value_or(1)
    heads, dk, dv = call.abi.local_v_heads.value_or(0), call.abi.key_dim.value_or(0), call.abi.value_dim.value_or(0)
    st_dt = canonical_format(call.source.state_dtype.value_or("fp32").lower())
    st_shape = (tokens, heads, dk, dv) if heads and dk and dv else query.outputs[0].shape
    return replace(
        query,
        operands=(
            dense_port(q, "query"), dense_port(k, "key"), dense_port(v, "value"), dense_port(b, "beta"),
            OperandPortSig.create("state", st_dt, "ND", False, st_shape, "dense", (), "none", ()),
            _ctrl("actual_seq_lengths", (call.op.logical_attrs.sequence_count.value_or(1),)),
            _ctrl("ssm_state_indices", (tokens,)),
        ),
        outputs=(replace(query.outputs[0], role="out", dtype=v.dtype), _ctrl("state", st_shape, st_dt)),
    )


def _qsa_store_rows_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if not query.operands or len(query.outputs) not in {1, 2}:
        return None
    pooled = dense_port(query.operands[0], "pooled")
    rows = pooled.shape[0] if pooled.shape else 1
    slots = replace(query.operands[-1], role="slots", dtype="int32", quant_mode="none") if (
        len(query.operands) >= 2 and query.operands[-1].dtype in {"int32", "int64"}
    ) else _ctrl("slots", (rows,))
    return replace(query, operands=(pooled, slots), outputs=(replace(query.outputs[0], role="cache"),))


def _gdn_prepare_query(_call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if not query.operands or not query.outputs:
        return None
    is_split = abi.symbol == "fused_qkvzba_split_reshape_cat_kernel"
    roles = ("mixed_qkv", "z", "b", "a") if is_split else ("mixed_qkv", "b", "a", "core_attn_out")
    if len(query.operands) == 2 and len(query.outputs) == 4:
        qkv, z_out, b_out, a_out = query.outputs
        ordered = (qkv, z_out, b_out, a_out) if is_split else (qkv, b_out, a_out, z_out)
        return replace(
            query, graph_motif="gdn_prepare",
            operands=(replace(query.operands[0], role="mixed_qkvz", quant_mode="none"), replace(query.operands[1], role="mixed_ba", quant_mode="none")),
            outputs=tuple(replace(p, role=r) for p, r in zip(ordered, roles, strict=True)),
        )
    base, out = replace(query.operands[0], quant_mode="none"), replace(query.outputs[0], quant_mode="none")
    return replace(query, graph_motif="gdn_prepare",
                   operands=(replace(base, role="mixed_qkvz"), replace(base, role="mixed_ba")),
                   outputs=tuple(replace(out, role=r) for r in roles))


def _kda_verify_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if query.graph_motif != "recurrent_kda":
        return None
    if tuple(p.role for p in query.operands) != ("q", "k", "v") or len(query.outputs) != 1:
        return query
    q, k, v = query.operands
    reqs, st_dt = call.abi.active_requests.value_or(0), call.source.state_dtype.value_or("")
    if not reqs or st_dt != "fp32" or len(q.shape) != _RANK_3D or len(v.shape) != _RANK_3D:
        return query
    rows, heads, v_dim = v.shape
    return replace(query, graph_motif="kda_recoverssm_verify", operands=(
        q, k, v, replace(q, role="raw_g"), replace(q, role="raw_beta", shape=(rows, heads)),
        replace(q, role="state", dtype=st_dt, shape=(reqs, heads, v_dim, q.shape[-1])),
    ))


def _scatter_pa_cache_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.outputs) != 1:
        return None
    if tuple(p.role for p in query.operands) == ("key_cache", "slot_mapping", "updates"):
        cache, slots, key = query.operands
        rows, width = cache.shape
        cache = replace(cache, shape=(rows, 1, 1, width))
        key = replace(key, shape=(prod(slots.shape), 1, width))
        slots = replace(slots, shape=(prod(slots.shape),), quant_mode="none")
        query = replace(query, operands=(key, slots, cache), outputs=(cache,))
    return project_ports(query, ("key", "-slot_mapping", "key_cache"), ("key_cache",))


def _ring_or_pool_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    is_ring = abi.symbol == "_cache_update_kernel"
    if not is_ring and call.abi.token_aligned_rows.value_or(0) <= 0:
        return None
    if call.source.state_dtype.value_or("") != "fp32" or len(query.operands) < 2 or len(query.outputs) != 1:
        return query if is_ring else None
    kv, score = query.operands[:2]
    out = query.outputs[0]
    if kv.dtype == score.dtype == "fp32" and kv.shape == score.shape:
        controls = (_ctrl("meta", ()), _ctrl("block_table", ()))
        pair = (dense_port(kv, "kv"), dense_port(score, "score"))
        if is_ring and out.dtype == "fp32":
            return replace(query, operands=(*pair, *controls), outputs=(replace(out, role="cache"),))
        if out.dtype == "bf16" and prod(out.shape, start=1) == prod(kv.shape, start=1):
            out = replace(out, shape=kv.shape)
            cache = OperandPortSig.create("cache", "fp32", "ND", False, (), "dense", (), "none", ())
            return replace(query, operands=(*pair, cache, dense_port(out, "norm_w"), *controls), outputs=(replace(out, role="out"),))
    return query if is_ring else None


def _kda_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if tuple(p.dtype for p in query.operands) != ("bf16", "bf16", "bf16") or len(query.outputs) != 1:
        return None
    out = replace(query.outputs[0], layout="ND") if query.outputs[0].layout == "TND" else query.outputs[0]
    return project_ports(replace(query, outputs=(out,)), ("q", "k", "v"), ("out",))


ATTENTION_PROJECTORS: Mapping[str, ProjectorFn] = MappingProxyType({
    cann_symbols.FusedInferAttentionScore: _fia_query,
    cann_symbols.SparseFlashAttentionVllm: _paired_float_query,
    cann_symbols.KvQuantSparseFlashAttentionVllm: _paired_quant_query,
    cann_symbols.MixedQuantSparseFlashMla: _mqsmla_query,
    "tilelang_dsl.mixed_quant_sparse_flash_mla": _mqsmla_query,
    cann_symbols.KvQuantSparseFlashAttention: _turboquant_sfa_query,
    cann_symbols.SparseFlashMla: _dsa_query,
    SCATTER_PA_KV_CACHE: _paged_cache_scatter_query,
    cann_symbols.ScatterPaKvCache: _paged_cache_scatter_query,
    "fused_gdn_gating_kernel": _gdn_gating_query,
    cann_symbols.CausalConv1d: _causal_conv_query,
    cann_symbols.CausalConv1dFn: _causal_conv_fn_query,
    cann_symbols.RecurrentGatedDeltaRule: _recurrent_gdn_query,
    "_store_qsa_rows_kernel": _qsa_store_rows_query,
    "fused_gdn_prepare_kernel": _gdn_prepare_query,
    "fused_qkvzba_split_reshape_cat_kernel": _gdn_prepare_query,
    "_kda_recoverssm_verify_kernel": _kda_verify_query,
    "ScatterPaCache": _scatter_pa_cache_query,
    "_cache_update_kernel": _ring_or_pool_query,
    "_pool_kernel": _ring_or_pool_query,
    cann_symbols.RecurrentKda: _kda_query,
})
