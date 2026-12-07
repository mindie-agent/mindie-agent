# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Attention, absorbed MLA, sparse indexer, KV-cache and RoPE bench builders.

[Role]
  Implement the 21 canonical attention, MLA prolog/compressor, sparse indexer,
  paged KV-cache and fused RoPE builders with cold-ring KV/query rotation and
  fail-fast ``BenchUnmodeledOperatorError`` enforcement.

[Invariants]
  * ``absorbed_mla`` allocates a single ``1152 B/tok`` (``512 + 64``) BF16
    ``c_kv`` backing tensor per slot—never a fake 2-matmul composite.
  * Every builder dispatches to its real CANN / ``torch_npu`` /
    ``torch.ops._C_ascend`` kernel or raises ``BenchUnmodeledOperatorError``.

[Timeouts & Locks]
  Pure setup outside the timed window; no locks or threads.

[Side-Effect Policy]
  Allocates tensors only on the caller-provided ``torch`` handle.
"""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mindie_agent.profiler.sources.events import ProfilerUsageError

from .operators_common import (
    BFLOAT16,
    FA_CAUSAL_MASK_BYTES,
    FA_CAUSAL_MASK_SHAPE,
    FA_CAUSAL_SPARSE_MODE,
    FA_RIGHT_DOWN_CAUSAL_SPARSE_MODE,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    OP_CFG,
    UINT8,
    cast_weight_nz,
    causal_attention_pairs,
    charge_alloc_bytes,
    cold_ring_slot_count,
    device_of,
    device_values,
    dim_int,
    dims_2d,
    element_bytes,
    ensure_triton_device_properties,
    ensure_vllm_ascend_custom_ops,
    ones,
    raise_unmodeled,
    record_actual_shape,
    require_declared_dtype,
    require_kernel,
    require_npu_surface,
    resolve_case_dtype,
    resolve_head_count,
    resolve_indexer_head_dims,
    resolve_kv_sequence_geometry,
    resolve_nd_shape,
    resolve_op,
    resolve_stride_dims,
    resolve_topk_dim,
    resolved_kernel_name,
    right_aligned_causal_pairs,
    rotary_query_input,
    shape_of,
    slice_ring_tensors,
    torch_dtype,
    upstream_2d_input,
    wrap_ring_step,
    zeros,
)
from .operators_kv_cache import (
    build_kv_compress_epilog,
    build_scatter_pa_kv_cache,
    ensure_cann_ext_loaded,
)


def _attention_dims(
    shape: Mapping[str, Any],
    case: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> tuple[int, int, int, int]:
    tokens = dim_int(shape, "tokens")
    heads = (
        resolve_head_count(case, shape, context, default=1)
        if case is not None
        else dim_int(shape, "heads", dim_int(shape, "q_heads", dim_int(shape, "num_heads", 1)))
    )
    kv_heads = dim_int(
        shape, "kv_heads", dim_int(shape, "num_kv_heads", dim_int(shape, "key_heads", heads))
    )
    if "head_dim" in shape:
        head_dim = dim_int(shape, "head_dim", int(OP_CFG["attention_head_dim"]))
    else:
        stride_tail = resolve_stride_dims(case, context) if case is not None else None
        if stride_tail is not None and (
            "width" not in shape or stride_tail[-1] == dim_int(shape, "width")
        ):
            head_dim = stride_tail[-1]
        else:
            head_dim = int(OP_CFG["attention_head_dim"])
    return tokens, heads, kv_heads, head_dim


def _build_attention(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Unified Ascend flash/fused/paged attention tensor setup and ABI dispatch."""
    op = require_kernel(
        torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
    )
    resolved = resolved_kernel_name(torch, op, candidates, context)
    shape, device = shape_of(case), device_of(context)
    tokens, heads, kv_heads, head_dim = _attention_dims(shape, case, context)
    seq_mode = "tokens" if builder == "incre_flash_attention" else "one"
    geom = resolve_kv_sequence_geometry(case, context, default_sequences_mode=seq_mode)
    if len(geom.q_lens) != len(geom.kv_lens):
        raise ValueError("attention query and KV sequence counts differ")
    seq_len = geom.max_kv
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(require_declared_dtype(case))
    block_size = geom.block_size
    num_blocks = geom.pages_per_seq
    extra_actual: dict[str, Any] = {"total_kv_tokens": geom.total_kv_tokens}
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = seq_len
    if shape.get("is_prefill") is not None:
        extra_actual["is_prefill"] = int(shape["is_prefill"])
    exec_shape = (
        [geom.sequences, geom.max_q, heads * head_dim]
        if builder == "incre_flash_attention"
        else [tokens, heads, head_dim]
    )
    record_actual_shape(
        context, tokens=tokens, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, seq_len=seq_len,
        layout="BSH" if builder == "incre_flash_attention" else "TND",
        actual_executed_shape=exec_shape,
        **extra_actual,
    )
    if builder == "incre_flash_attention":
        batch = geom.sequences
        q_lens = list(geom.q_lens)
        max_q = geom.max_q
        kv_lens = list(geom.kv_lens)
        max_kv = geom.max_kv
        scale = 1.0 / math.sqrt(head_dim)
        if max_q > 1 and "fused_infer_attention" not in resolved:
            fia_op = resolve_op(
                torch, "npu_fused_infer_attention_score", context=context, allow_torch_attr=False
            )
            if callable(fia_op):
                op, resolved = fia_op, "npu_fused_infer_attention_score"
            else:
                raise_unmodeled(
                    case, builder=builder, upstream_abi=upstream_abi,
                    reason="incre_flash_attention_requires_fia_for_multi_query",
                    candidates=("npu_fused_infer_attention_score",), context=context,
                )
        record_actual_shape(
            context, sequences=batch, q_len=max_q,
            actual_seq_lengths=q_lens, actual_seq_lengths_kv=kv_lens,
        )
        fia_fb = "fused_infer_attention" in resolved
        ifa_causal = bool(case.get("causal")) and fia_fb and max_q > 1
        if ifa_causal:
            charge_alloc_bytes(context, FA_CAUSAL_MASK_BYTES, reason="compressed causal mask")
        slots = cold_ring_slot_count(
            case, context, (batch * max_q * heads + 2 * batch * max_kv * kv_heads) * head_dim * eb
        )
        q_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(batch, max_q, heads * head_dim), dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )
        k_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(batch, max_kv, kv_heads * head_dim),
            dtype=dtype, dtype_name=require_declared_dtype(case), device=device,
        )
        v_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(batch, max_kv, kv_heads * head_dim),
            dtype=dtype, dtype_name=require_declared_dtype(case), device=device,
        )
        ifa_kw: dict[str, Any] = (
            {
                "scale": scale,
                "actual_seq_lengths": q_lens,
                "actual_seq_lengths_kv": kv_lens,
            }
            if fia_fb else {"scale_value": scale, "actual_seq_lengths": kv_lens}
        )
        if ifa_causal:
            # In CANN right-aligned causal attention (sparse_mode=3), nonzero entries mask future keys.
            mask = ones(torch, *FA_CAUSAL_MASK_SHAPE, dtype=torch_dtype(torch, UINT8), device="cpu")
            mask = mask.triu_(diagonal=1).to(device)
            ifa_kw.update(atten_mask=mask, sparse_mode=FA_RIGHT_DOWN_CAUSAL_SPARSE_MODE)
            record_actual_shape(
                context,
                atten_mask_shape=list(mask.shape),
                atten_mask_dtype=UINT8,
                atten_mask_bytes=FA_CAUSAL_MASK_BYTES,
                sparse_mode=FA_RIGHT_DOWN_CAUSAL_SPARSE_MODE,
                query_key_pairs=sum(
                    right_aligned_causal_pairs(ql, kvl) for ql, kvl in zip(q_lens, kv_lens, strict=True)
                ),
            )
        return wrap_ring_step(
            slots,
            lambda s: op(
                q_ring[s], k_ring[s], v_ring[s], num_heads=heads,
                num_key_value_heads=kv_heads, input_layout="BSH", **ifa_kw,
            ),
            retain_outputs=True,
        )
    paged = builder == "fused_infer_attention" and (
        bool(case.get("paged")) or bool(shape.get("block_table"))
    )
    sequences = geom.sequences
    q_lens = list(geom.q_lens)
    actual_seq_q = list(geom.actual_seq_q_tnd)
    kv_lens = list(geom.kv_lens)
    actual_seq_kv = list(geom.actual_seq_kv_tnd)
    seq_actual: dict[str, Any] = {}
    if shape.get("sequences") is None or int(shape["sequences"]) == sequences:
        seq_actual["sequences"] = sequences
    if shape.get("q_len") is None or int(shape["q_len"]) == geom.max_q:
        seq_actual["q_len"] = geom.max_q
    record_actual_shape(context, actual_sequences=sequences, actual_q_len=geom.max_q, **seq_actual)
    total_blocks = geom.total_blocks
    if paged:
        record_actual_shape(context, block_size=block_size, block_table=[sequences, num_blocks])
        kv_dims = (total_blocks, kv_heads, block_size, head_dim)
        footprint = (
            tokens * heads + 2 * total_blocks * block_size * kv_heads
        ) * head_dim * eb
    else:
        kv_dims = (geom.total_kv_tokens, kv_heads, head_dim)
        footprint = (tokens * heads + 2 * geom.total_kv_tokens * kv_heads) * head_dim * eb
    causal = builder == "fusion_attention" and bool(case.get("causal"))
    if causal:
        charge_alloc_bytes(context, FA_CAUSAL_MASK_BYTES, reason="compressed causal mask")
    slots = cold_ring_slot_count(case, context, footprint)
    q_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, head_dim), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    k_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=kv_dims, dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    v_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=kv_dims, dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    if builder == "fusion_attention":
        fa_scale = 1.0 / math.sqrt(head_dim)
        causal_kwargs: dict[str, Any] = {}
        if causal:
            # In CANN's lower-triangular attention, nonzero entries mask future keys.
            mask = ones(torch, *FA_CAUSAL_MASK_SHAPE, dtype=torch_dtype(torch, UINT8), device="cpu")
            mask = mask.triu_(diagonal=1).to(device)
            causal_kwargs.update(atten_mask=mask, sparse_mode=FA_CAUSAL_SPARSE_MODE)
            record_actual_shape(
                context, atten_mask_shape=list(mask.shape), atten_mask_dtype=UINT8,
                atten_mask_bytes=FA_CAUSAL_MASK_BYTES, sparse_mode=FA_CAUSAL_SPARSE_MODE,
                query_key_pairs=sum(
                    causal_attention_pairs(ql, kvl) for ql, kvl in zip(q_lens, kv_lens, strict=True)
                ),
            )

        def _fa_step(s: int) -> Any:
            res = op(
                q_ring[s], k_ring[s], v_ring[s], heads, input_layout="TND",
                scale=fa_scale, keep_prob=1.0, gen_mask_parallel=False,
                actual_seq_qlen=actual_seq_q, actual_seq_kvlen=actual_seq_kv, **causal_kwargs,
            )
            return res[0] if isinstance(res, (tuple, list)) and res else res

        return wrap_ring_step(
            slots, _fa_step, retain_outputs=True,
            operands=lambda slot: {"query": q_ring[slot], "key": k_ring[slot], "value": v_ring[slot],
                                   **({"atten_mask": mask} if causal else {})},
        )
    if builder == "fused_infer_attention" and paged:
        block_table = device_values(
            torch,
            [list(range(idx * num_blocks, (idx + 1) * num_blocks)) for idx in range(sequences)],
            dtype=getattr(torch, INT32, None),
            device=device,
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                q_ring[s], k_ring[s], v_ring[s], num_heads=heads,
                num_key_value_heads=kv_heads, input_layout="TND",
                block_table=block_table, block_size=block_size,
                actual_seq_lengths=actual_seq_q,
                actual_seq_lengths_kv=kv_lens,
            ),
            retain_outputs=True,
        )
    return wrap_ring_step(
        slots,
        lambda s: op(
            q_ring[s], k_ring[s], v_ring[s], num_heads=heads, num_key_value_heads=kv_heads,
            input_layout="TND", actual_seq_lengths=actual_seq_q,
            actual_seq_lengths_kv=actual_seq_kv,
        ),
        retain_outputs=True,
    )


def build_absorbed_mla(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context,
        ("npu_fused_infer_attention_score", "npu_mla_paged_attention", "absorbed_mla"),
        builder="absorbed_mla", upstream_abi="aclnnFusedInferAttentionScoreV4",
    )
    shape, device = shape_of(case), device_of(context)
    layout = shape.get("input_layout") or shape.get("query_layout") or case.get("layout") or "TND"
    heads = resolve_head_count(case, shape, context, default=1)
    geom = resolve_kv_sequence_geometry(
        case, context, builder="absorbed_mla", default_sequences_mode="decode_tokens"
    )
    tokens = geom.tokens
    sequences = geom.sequences
    max_q = geom.max_q
    latent = dim_int(shape, "kv_lora_rank", dim_int(shape, "latent", int(OP_CFG["mla_latent_dim"])))
    rope = dim_int(shape, "qk_rope_head_dim", dim_int(shape, "rope", int(OP_CFG["mla_rope_dim"])))
    block_size = geom.block_size
    q_dims = (sequences, heads, max_q) if layout == "BNSD" else (tokens, heads)
    query_elements = sequences * max_q if layout == "BNSD" else tokens
    pages_per_seq = geom.pages_per_seq
    total_blocks = geom.total_blocks
    dtype = torch_dtype(torch, BFLOAT16)
    eb = element_bytes(BFLOAT16)
    slots = cold_ring_slot_count(
        case, context, (query_elements * heads + total_blocks * block_size) * (latent + rope) * eb
    )
    q_nope_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(*q_dims, latent), dtype=dtype,
        dtype_name=BFLOAT16, device=device,
    )
    q_rope_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(*q_dims, rope), dtype=dtype,
        dtype_name=BFLOAT16, device=device,
    )
    nope_elems = total_blocks * block_size * latent
    rope_elems = total_blocks * block_size * rope
    c_kv_flat = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(nope_elems + rope_elems,), dtype=dtype,
        dtype_name=BFLOAT16, device=device,
    )
    kv_nope = [
        buf.narrow(0, 0, nope_elems).view(total_blocks, block_size, latent)
        if callable(getattr(buf, "narrow", None)) and callable(getattr(buf, "view", None))
        else buf
        for buf in c_kv_flat
    ]
    k_rope = [
        buf.narrow(0, nope_elems, rope_elems).view(total_blocks, block_size, rope)
        if callable(getattr(buf, "narrow", None)) and callable(getattr(buf, "view", None))
        else buf
        for buf in c_kv_flat
    ]
    block_table = device_values(
        torch,
        [list(range(idx * pages_per_seq, (idx + 1) * pages_per_seq)) for idx in range(sequences)],
        dtype=getattr(torch, INT32, None),
        device=device,
    )
    actual_seq_q = list(geom.q_lens) if layout == "BNSD" else list(geom.actual_seq_q_tnd)
    actual_seq_kv = list(geom.kv_lens)
    recorded_head_dim = (latent + rope) if shape.get("head_dim") == latent + rope else latent
    extra_actual: dict[str, Any] = {"total_kv_tokens": geom.total_kv_tokens}
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = (
            geom.per_seq_kv_len if geom.kv_source == "kv_len_batch_total" else geom.max_kv
        )
    if geom.kv_source == "kv_len_batch_total":
        extra_actual["per_seq_kv_len"] = geom.per_seq_kv_len
        extra_actual["kv_len_semantics"] = "batch_total"
    if shape.get("is_prefill") is not None:
        extra_actual["is_prefill"] = int(shape["is_prefill"])
    record_actual_shape(
        context, tokens=tokens, sequences=sequences, q_len=max_q,
        seq_len=geom.max_kv, heads=heads, kv_heads=1, head_dim=recorded_head_dim,
        block_size=block_size, block_table=[sequences, pages_per_seq], latent=latent, rope=rope,
        kv_bytes_per_token=(latent + rope) * eb, layout=layout, input_layout=layout, query_layout=layout, single_backing=True,
        actual_executed_shape=[*q_dims, latent],
        **extra_actual,
    )
    return wrap_ring_step(
        slots,
        lambda s: op(
            q_nope_ring[s], kv_nope[s], kv_nope[s],
            query_rope=q_rope_ring[s], key_rope=k_rope[s],
            num_heads=heads, num_key_value_heads=1, input_layout=layout,
            block_table=block_table, block_size=block_size,
            actual_seq_lengths=actual_seq_q, actual_seq_lengths_kv=actual_seq_kv,
        ),
        retain_outputs=True,
    )


def _dsa_sparse_indices(
    torch: Any,
    *,
    tokens: int,
    kv_heads: int,
    seq_len: int,
    dsa_topk: int,
    int32_dt: Any,
    device: str,
) -> Any:
    """Build deterministic strided `[0..seq_len-1]` DSA indices padded with `-1`."""
    valid_k = min(seq_len, dsa_topk)
    step = max(1, seq_len // max(1, valid_k))
    row = [(idx * step) % seq_len for idx in range(valid_k)] + [-1] * (dsa_topk - valid_k)
    raw = device_values(torch, row * (tokens * kv_heads), dtype=int32_dt, device=device)
    viewer = getattr(raw, "view", None)
    return viewer(tokens, kv_heads, dsa_topk) if callable(viewer) else raw


def build_sparse_attention(
    *, builder: str, upstream_abi: str, candidates: Sequence[str]
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        shape, device = shape_of(case), device_of(context)
        tokens, heads, kv_heads, head_dim = _attention_dims(shape, case, context)
        geom = resolve_kv_sequence_geometry(case, context, default_sequences_mode="one")
        seq_len = geom.max_kv
        total_kv = geom.total_kv_tokens
        dtype = resolve_case_dtype(torch, case)
        dtype_name = require_declared_dtype(case)
        if resolved_kernel_name(torch, op, candidates, context) == "npu_block_sparse_attention":
            kv_label = case.get("kv_dtype") or shape.get("kv_dtype")
            if (
                dtype_name.lower() not in {"bf16", BFLOAT16, "fp16", "float16"}
                or (kv_label is not None and resolve_case_dtype(torch, {"dtype": kv_label}) != dtype)
            ):
                raise_unmodeled(
                    case, builder=builder, upstream_abi="npu_block_sparse_attention",
                    reason="native_block_sparse_attention_requires_matching_float_qkv", context=context,
                )
            block = geom.block_size
            mask_dims = (geom.sequences, heads, -(-geom.max_q // block), -(-seq_len // block))
            charge_alloc_bytes(context, math.prod(mask_dims) * element_bytes(INT8))
            mask = ones(torch, *mask_dims, dtype=resolve_case_dtype(torch, {"dtype": INT8}), device=device)
            slots = cold_ring_slot_count(
                case, context, (tokens * heads + 2 * total_kv * kv_heads) * head_dim * element_bytes(dtype_name)
            )
            q_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(tokens, heads, head_dim),
                dtype=dtype, dtype_name=dtype_name, device=device,
            )
            k_ring, v_ring = (
                slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(total_kv, kv_heads, head_dim),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                for _ in range(2)
            )
            record_actual_shape(
                context, tokens=tokens, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                seq_len=seq_len, block_size=block, kv_dtype=dtype_name,
                actual_executed_shape=[tokens, heads, head_dim],
            )
            soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
            scale = 1.0 / math.sqrt(head_dim)
            seq_q, seq_kv = list(geom.actual_seq_q_tnd), list(geom.actual_seq_kv_tnd)
            return wrap_ring_step(
                slots, lambda s: op(
                    q_ring[s], k_ring[s], v_ring[s], mask, [block, block],
                    q_input_layout="TND", kv_input_layout="TND", num_key_value_heads=kv_heads,
                    scale_value=scale, inner_precise=4 if soc_arch == "A5" else 0,
                    actual_seq_lengths=seq_q, actual_seq_lengths_kv=seq_kv,
                ), retain_outputs=True,
            )
        kv_name = INT8 if builder == "block_sparse_attention_c8" else dtype_name
        kv_dtype = getattr(torch, INT8, dtype) if kv_name == INT8 else dtype
        rope_dim = int(shape.get("qk_rope_head_dim") or (OP_CFG["mla_rope_dim"] if head_dim == int(OP_CFG["mla_latent_dim"]) else 0))
        slots = cold_ring_slot_count(
            case, context, (tokens * heads + total_kv * kv_heads) * (head_dim + rope_dim) * element_bytes(kv_name)
        )
        q_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, heads, head_dim), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        kv_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(total_kv, kv_heads, head_dim), dtype=kv_dtype,
            dtype_name=kv_name, device=device,
        )
        int32_dt = getattr(torch, INT32, None)
        scale = 1.0 / math.sqrt(head_dim + rope_dim)
        extra_kv: dict[str, Any] = {"total_kv_tokens": total_kv}
        if shape.get("kv_len") is not None:
            extra_kv["kv_len"] = seq_len
        if shape.get("is_prefill") is not None:
            extra_kv["is_prefill"] = int(shape["is_prefill"])
        if builder == "sparse_flash_attention":
            dsa_topk, topk_key = resolve_topk_dim(shape, int(OP_CFG["dsa_index_topk"]))
            if topk_key and topk_key != "top_k":
                extra_kv[topk_key] = dsa_topk
            record_actual_shape(
                context, tokens=tokens, sequences=geom.sequences, q_len=geom.max_q, seq_len=seq_len,
                heads=heads, kv_heads=kv_heads, head_dim=head_dim, top_k=dsa_topk,
                actual_executed_shape=[tokens, heads, head_dim], **extra_kv,
            )
            charge_alloc_bytes(
                context, tokens * kv_heads * dsa_topk * int(OP_CFG["float32_element_bytes"])
            )
            indices = _dsa_sparse_indices(
                torch, tokens=tokens, kv_heads=kv_heads, seq_len=seq_len,
                dsa_topk=dsa_topk, int32_dt=int32_dt, device=device,
            )
            seq_q = device_values(torch, list(geom.actual_seq_q_tnd), dtype=int32_dt, device=device)
            seq_kv = device_values(torch, list(geom.actual_seq_kv_tnd), dtype=int32_dt, device=device)
            q_rope_ring = (
                slice_ring_tensors(torch, context, num_slots=slots, dims=(tokens, heads, rope_dim), dtype=dtype, dtype_name=dtype_name, device=device)
                if rope_dim > 0 else ()
            )
            k_rope_ring = (
                slice_ring_tensors(torch, context, num_slots=slots, dims=(total_kv, kv_heads, rope_dim), dtype=dtype, dtype_name=dtype_name, device=device)
                if rope_dim > 0 else ()
            )
            return wrap_ring_step(
                slots,
                lambda s: op(
                    q_ring[s], kv_ring[s], kv_ring[s], indices, scale,
                    layout_query="TND", layout_kv="TND", attention_mode=2,
                    actual_seq_lengths_query=seq_q, actual_seq_lengths_kv=seq_kv,
                    **({"query_rope": q_rope_ring[s], "key_rope": k_rope_ring[s]} if rope_dim > 0 else {}),
                ),
                retain_outputs=True,
            )
        topk, topk_key = resolve_topk_dim(shape, int(OP_CFG["topk_gating_default"]))
        if topk_key and topk_key != "top_k":
            extra_kv[topk_key] = topk
        record_actual_shape(
            context, tokens=tokens, sequences=geom.sequences, q_len=geom.max_q, seq_len=seq_len,
            heads=heads, kv_heads=kv_heads, head_dim=head_dim, top_k=topk, dtype=dtype_name,
            actual_executed_shape=[tokens, heads, head_dim], **extra_kv,
        )
        indices = zeros(torch, tokens, topk, dtype=int32_dt, device=device)
        return wrap_ring_step(
            slots,
            lambda s: op(q_ring[s], kv_ring[s], kv_ring[s], indices, scale_value=scale),
            retain_outputs=True,
        )

    return build


def _mla_prolog_legal_he(width: int, latent: int, *, live_runtime: bool) -> int:
    """Align ``He`` to CANN ``MlaPrologV3`` legal multiples ``{1024..8192}``."""
    he_step = latent * 2
    max_he = he_step * int(OP_CFG["topk_gating_default"])
    if width == 7680:
        return width
    if width > max_he:
        return max_he
    if width >= he_step and width % he_step != 0:
        return max(he_step, (width // he_step) * he_step)
    if live_runtime and width < he_step:
        return he_step
    return width


def _read_internal_format_setting(
    npu_cfg: Any, context: Mapping[str, Any] | None
) -> bool | None:
    """Read the current ``allow_internal_format`` bool once, or ``None`` if unreadable."""
    prev_allow = vars(npu_cfg).get("allow_internal_format", vars(type(npu_cfg)).get("allow_internal_format"))
    if isinstance(prev_allow, bool):
        return prev_allow
    torch_npu_mod = (context or {}).get("torch_npu") or sys.modules.get("torch_npu")
    if torch_npu_mod is None:
        return None
    npu_c = vars(torch_npu_mod).get("_C")
    if npu_c is None:
        return None
    get_option = vars(npu_c).get("_npu_getOption")
    if get_option is None:
        return None
    raw_opt = get_option("ALLOW_INTERNAL_FORMAT")
    if isinstance(raw_opt, bytes):
        raw_opt = raw_opt.decode("ascii")
    if not isinstance(raw_opt, str):
        return None
    text = raw_opt.strip().lower()
    if text in {"enable", "1", "true"}:
        return True
    if text in {"disable", "0", "false"}:
        return False
    return None


def _cast_prolog_weight_nz(
    torch: Any, tensor: Any, context: Mapping[str, Any]
) -> Any:
    """Cast MLA prolog weight to ``FRACTAL_NZ`` with A3 internal-format guard."""
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    npu_cfg = getattr(getattr(torch, "npu", None), "config", None) if soc_arch != "A5" else None
    prev_allow = _read_internal_format_setting(npu_cfg, context) if npu_cfg is not None else None
    if npu_cfg is None or prev_allow is not False:
        return cast_weight_nz(torch, tensor, context)
    npu_cfg.allow_internal_format = True
    try:
        return cast_weight_nz(torch, tensor, context)
    finally:
        npu_cfg.allow_internal_format = prev_allow


def _mla_prolog_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str]
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        shape, device = shape_of(case), device_of(context)
        tokens = dim_int(shape, "tokens")
        width = dim_int(shape, "width", int(OP_CFG["mla_latent_dim"]))
        heads = resolve_head_count(case, shape, context, default=1)
        kv_heads = dim_int(
            shape, "kv_heads", dim_int(shape, "num_kv_heads", dim_int(shape, "key_heads", 1))
        )
        latent = int(OP_CFG["mla_latent_dim"])
        rope = dim_int(shape, "qk_rope_head_dim", dim_int(shape, "rope", int(OP_CFG["mla_rope_dim"])))
        qk_nope = dim_int(shape, "qk_nope_head_dim", int(OP_CFG["attention_head_dim"]))
        head_dim = dim_int(shape, "head_dim", qk_nope + rope)
        q_lora = dim_int(shape, "q_lora_rank", latent)
        kv_lora = dim_int(shape, "kv_lora_rank", latent)
        block_size = resolve_kv_sequence_geometry(
            case, context, builder=builder, tokens_override=tokens,
        ).block_size
        num_blocks = max(1, -(-tokens // block_size))
        dtype = resolve_case_dtype(torch, case)
        dtype_name = require_declared_dtype(case)
        live_runtime = isinstance(torch, types.ModuleType) and not bool((context or {}).get("allow_cpu_smoke"))
        eff_width = (
            _mla_prolog_legal_he(width, latent, live_runtime=live_runtime)
            if builder == "mla_prolog_v3"
            else width
        )
        hcq_lo, hcq_hi = latent * (2 + 1), latent * (2 + 2)
        eff_q_lora = (
            (hcq_lo if q_lora <= hcq_lo else hcq_hi)
            if builder == "mla_prolog_v3" and live_runtime and q_lora not in {hcq_lo, hcq_hi}
            else q_lora
        )
        raw_weight_dtype = str(case.get("weight_dtype") or "").strip().lower()
        quant_weights = (
            raw_weight_dtype in {"int8", "w8a8", "fp8", "fp8_e4m3", "float8_e4m3fn"}
            or dtype_name.lower() in {"int8", "w8a8"}
        )
        # CANN aclnnMlaPrologV3WeightNz OpDef does not support FP16 activations/weights;
        # fail closed with an unsupported receipt instead of substituting BF16 under dtype=fp16.
        if builder == "mla_prolog_v3" and dtype_name.lower() in {"fp16", "float16"}:
            raise_unmodeled(
                case,
                builder=builder,
                upstream_abi=upstream_abi,
                reason=f"mla_prolog_v3_dtype_unsupported:{dtype_name.lower()}",
                candidates=candidates,
                context=context,
            )
        act_dtype = dtype
        weight_dtype = getattr(torch, INT8, act_dtype) if quant_weights else act_dtype
        extra_actual: dict[str, Any] = {}
        if eff_width != width:
            extra_actual["eff_width"] = eff_width
        if eff_q_lora != q_lora:
            extra_actual["eff_q_lora_rank"] = eff_q_lora
        token_x = zeros(torch, tokens, eff_width, dtype=act_dtype, device=device)
        record_actual_shape(
            context, tokens=tokens, width=token_x.shape[-1], heads=heads, kv_heads=kv_heads,
            head_dim=head_dim, q_lora_rank=eff_q_lora, kv_lora_rank=kv_lora,
            block_size=block_size, dtype=dtype_name,
            actual_executed_shape=[tokens, eff_width], **extra_actual,
        )
        eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
        weight_dq = _cast_prolog_weight_nz(
            torch, zeros(torch, eff_width, eff_q_lora, dtype=weight_dtype, device=device), context
        )
        weight_uq_qr = _cast_prolog_weight_nz(
            torch, zeros(torch, eff_q_lora, heads * head_dim, dtype=weight_dtype, device=device),
            context,
        )
        # Upstream vllm_ascend keeps weight_uk in ND contiguous layout for MlaPrologV3.
        weight_uk_raw = zeros(torch, heads, qk_nope, kv_lora, dtype=weight_dtype, device=device)
        weight_uk = (
            weight_uk_raw
            if builder == "mla_prolog_v3"
            else _cast_prolog_weight_nz(torch, weight_uk_raw, context)
        )
        weight_dkv_kr = _cast_prolog_weight_nz(
            torch, zeros(torch, eff_width, kv_lora + rope, dtype=weight_dtype, device=device),
            context,
        )
        rmsnorm_gamma_cq = ones(torch, eff_q_lora, dtype=act_dtype, device=device)
        rmsnorm_gamma_ckv = ones(torch, kv_lora, dtype=act_dtype, device=device)
        rope_sin = ones(torch, tokens, rope, dtype=act_dtype, device=device)
        rope_cos = ones(torch, tokens, rope, dtype=act_dtype, device=device)
        kv_cache = zeros(
            torch, num_blocks, block_size, kv_heads, kv_lora, dtype=act_dtype, device=device
        )
        kr_cache = zeros(
            torch, num_blocks, block_size, kv_heads, rope, dtype=act_dtype, device=device
        )
        cache_index = zeros(torch, tokens, dtype=getattr(torch, INT64, None), device=device)
        v3_extra: dict[str, Any] = {}
        if builder == "mla_prolog_v3" and not quant_weights:
            v3_extra = {
                "query_norm_flag": True,
                "weight_quant_mode": 0,
                "kv_cache_quant_mode": 0,
                "query_quant_mode": 0,
                "ckvkr_repo_mode": 0,
                "quant_scale_repo_mode": 0,
                "tile_size": int(OP_CFG["attention_head_dim"]),
                "qc_qr_scale": 1.0,
                "kc_scale": 1.0,
            }
        return wrap_ring_step(
            1,
            lambda _s: op(
                token_x=token_x, weight_dq=weight_dq, weight_uq_qr=weight_uq_qr,
                weight_uk=weight_uk, weight_dkv_kr=weight_dkv_kr,
                rmsnorm_gamma_cq=rmsnorm_gamma_cq, rmsnorm_gamma_ckv=rmsnorm_gamma_ckv,
                rope_sin=rope_sin, rope_cos=rope_cos, cache_index=cache_index,
                kv_cache=kv_cache, kr_cache=kr_cache,
                rmsnorm_epsilon_cq=eps, rmsnorm_epsilon_ckv=eps, cache_mode="PA_BSND",
                **v3_extra,
            ),
            retain_outputs=True,
        )

    return build


def _infer_key_pool_dim(case: Mapping[str, Any], width: int) -> int:
    """Derive key-pool projected head dim from 3D input strides or default 128."""
    align = int(OP_CFG["mx_group_size"])
    default_dim = int(OP_CFG["attention_head_dim"])
    strides = case.get("strides")
    if isinstance(strides, Mapping):
        raw = strides.get("input")
        if isinstance(raw, (list, tuple)) and len(raw) == 2 + 1:
            s0, s1 = int(raw[0]), int(raw[1])
            if s1 == width and s0 > s1 and s0 % s1 == 0:
                cand = s0 // s1
                if cand >= align and cand % align == 0 and cand <= int(OP_CFG["mla_latent_dim"]):
                    return cand
    return default_dim


def build_key_pool(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Invoke ``cann_ops_transformer.key_pool`` (or mock ``npu_key_pool``)."""
    candidates = ("npu_key_pool", "key_pool")
    dtype_name = require_declared_dtype(case)
    if dtype_name.lower() not in {"bf16", BFLOAT16, "fp16", "float16"}:
        raise_unmodeled(
            case, builder="key_pool", upstream_abi="aclnnKeyPool",
            reason=f"key_pool_dtype_unsupported:{dtype_name}", candidates=candidates, context=context,
        )
    op = require_kernel(
        torch, case, context, candidates, builder="key_pool", upstream_abi="aclnnKeyPool"
    )
    resolved = resolved_kernel_name(torch, op, candidates, context)
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    geom = resolve_kv_sequence_geometry(
        case, context, builder="key_pool", tokens_override=tokens, default_sequences_mode="one"
    )
    if len(geom.q_lens) != len(geom.kv_lens):
        raise ValueError("key pool query and KV sequence counts differ")
    seq_len = geom.max_kv
    cache_rows = geom.total_kv_tokens
    dtype = resolve_case_dtype(torch, case)
    extra_actual: dict[str, Any] = {"total_kv_tokens": cache_rows}
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = seq_len
    if shape.get("sequences") is not None:
        extra_actual["sequences"] = geom.sequences
    record_actual_shape(
        context, tokens=tokens, width=width, seq_len=seq_len, dtype=dtype_name, **extra_actual
    )
    eb = element_bytes(dtype_name)
    if resolved == "key_pool":
        ensure_cann_ext_loaded(
            torch,
            "key_pool",
            "cann_ops_transformer.ops.attention.key_pool.key_pool",
            "key_pool_op_builder",
            context,
        )
        fp32 = resolve_case_dtype(torch, {"dtype": FLOAT32})
        int32_dt = resolve_case_dtype(torch, {"dtype": INT32})
        pool_dim = _infer_key_pool_dim(case, width)
        cmp_ratio = dim_int(
            shape, "cmp_ratio", dim_int(case, "cmp_ratio", int(OP_CFG["hc_pre_mult_default"]))
        )
        block_size = geom.block_size
        pages_per_seq = max(1, geom.pages_per_seq)
        usable_blocks = max(geom.total_blocks, geom.sequences * pages_per_seq)
        # CANN key_pool reserves physical block 0 against state writes; allocate
        # usable_blocks + 1 physical pages and map logical pages into [1, num_blocks - 1].
        num_blocks = usable_blocks + 1
        fp32_eb = int(OP_CFG["float32_element_bytes"])
        slots = cold_ring_slot_count(
            case,
            context,
            tokens * width * eb + num_blocks * block_size * 2 * pool_dim * fp32_eb,
        )
        hidden_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, width),
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        wk = zeros(torch, pool_dim, width, dtype=dtype, device=device)
        gate_weight = zeros(torch, pool_dim, width, dtype=dtype, device=device)
        ape = ones(torch, cmp_ratio, pool_dim, dtype=fp32, device=device)
        state_cache = zeros(torch, num_blocks, block_size, 2 * pool_dim, dtype=fp32, device=device)
        block_table = device_values(
            torch,
            [
                list(range(1 + idx * pages_per_seq, 1 + (idx + 1) * pages_per_seq))
                for idx in range(geom.sequences)
            ],
            dtype=int32_dt, device=device,
        )
        start_pos_vals = [max(0, kvl - ql) for ql, kvl in zip(geom.q_lens, geom.kv_lens, strict=True)]
        pooled_rows = sum(
            (start + q_len) // cmp_ratio - start // cmp_ratio
            for start, q_len in zip(start_pos_vals, geom.q_lens, strict=True)
        )
        record_actual_shape(context, q_len=geom.max_q, kv_lens=list(geom.kv_lens),
                            start_positions=start_pos_vals, pooled_rows=pooled_rows)
        start_pos = device_values(torch, start_pos_vals, dtype=int32_dt, device=device)
        norm_weight = ones(torch, pool_dim, dtype=fp32, device=device)
        norm_bias = zeros(torch, pool_dim, dtype=fp32, device=device)
        cu_seqlens = device_values(torch, list(geom.cu_q_lens), dtype=int32_dt, device=device)
        eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))

        def kp_source(slot: int) -> Any:
            return upstream_2d_input(
                context, hidden_ring[slot], (tokens, width), dtype=dtype, error="bench_kv_input_mismatch"
            )

        return wrap_ring_step(
            slots,
            lambda s: op(
                kp_source(s), wk, gate_weight, ape, state_cache, block_table, start_pos,
                norm_weight=norm_weight, norm_bias=norm_bias, cu_seqlens=cu_seqlens,
                cmp_ratio=cmp_ratio, norm_eps=eps, rotary_mode=1,
            ),
            retain_outputs=True,
        )
    slots = cold_ring_slot_count(case, context, (tokens + cache_rows) * width * eb)
    src_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    cache_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(cache_rows, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )

    def source(slot: int) -> Any:
        return upstream_2d_input(
            context, src_ring[slot], (tokens, width), dtype=dtype, error="bench_kv_input_mismatch"
        )

    return wrap_ring_step(slots, lambda s: op(source(s), cache_ring[s]), retain_outputs=True)


def build_indexer_quant_cache(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Invoke ``cann_ops_transformer.indexer_quant_cache`` (A5) or Triton ``indexer_quant_cache_int8`` (A3)."""
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    dtype_name = require_declared_dtype(case)
    lower_dt = dtype_name.lower()
    use_int8_first = lower_dt == "int8" or soc_arch in {"A2", "A3"}
    candidates = (
        ("npu_indexer_quant_cache", "indexer_quant_cache_int8", "indexer_quant_cache")
        if use_int8_first
        else ("npu_indexer_quant_cache", "indexer_quant_cache", "indexer_quant_cache_int8")
    )
    extra_mods = ("vllm_ascend.ops.triton.indexer_quant_cache_int8",)
    op = require_kernel(
        torch, case, context, candidates,
        builder="indexer_quant_cache", upstream_abi="aclnnIndexerQuantCache",
        extra_modules=extra_mods,
    )
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    geom = resolve_kv_sequence_geometry(
        case, context, builder="indexer_quant_cache", tokens_override=tokens, default_sequences_mode="one"
    )
    seq_len = geom.max_kv
    cache_rows = geom.total_kv_tokens
    dtype = resolve_case_dtype(torch, case)
    int32_dt = getattr(torch, INT32, None)
    fp32_dt = getattr(torch, FLOAT32, dtype)
    bf16_dt = torch_dtype(torch, BFLOAT16) or dtype
    align = int(OP_CFG["mx_group_size"])
    canon_dim = int(OP_CFG["attention_head_dim"])
    if resolved == "indexer_quant_cache_int8":
        if tokens > canon_dim:
            raise_unmodeled(
                case,
                builder="indexer_quant_cache",
                upstream_abi="aclnnIndexerQuantCache",
                reason="indexer_quant_cache_int8_tokens_exceed_single_kernel_limit",
                candidates=candidates,
                context=context,
            )
        eff_dim = canon_dim
    elif resolved == "indexer_quant_cache":
        eff_dim = width if width >= align and width % align == 0 else max(align, (width // align) * align)
    else:
        eff_dim = width
    extra_actual: dict[str, Any] = {"total_kv_tokens": cache_rows}
    if eff_dim != width:
        raise_unmodeled(
            case, builder="indexer_quant_cache", upstream_abi="aclnnIndexerQuantCache",
            reason=f"indexer_quant_cache_width_unsupported:{width}", candidates=candidates, context=context,
        )
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = seq_len
    if shape.get("sequences") is not None:
        extra_actual["sequences"] = geom.sequences
    record_actual_shape(
        context, tokens=tokens, width=width, seq_len=seq_len, dtype=dtype_name, **extra_actual
    )
    block_size = geom.block_size
    num_blocks = max(geom.total_blocks, max(1, -(-tokens // block_size)))
    total_slots = max(1, num_blocks * block_size)
    if resolved == "indexer_quant_cache_int8":
        ensure_triton_device_properties(torch, context)
        int8_dt = getattr(torch, INT8, dtype)
        fp16_dt = torch_dtype(torch, "float16") or bf16_dt
        slots = cold_ring_slot_count(
            case, context,
            tokens * eff_dim * element_bytes(BFLOAT16)
            + total_slots * eff_dim * element_bytes(INT8),
        )
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, eff_dim),
            dtype=bf16_dt, dtype_name=BFLOAT16, device=device,
        )
        key_cache_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(num_blocks, block_size, 1, eff_dim),
            dtype=int8_dt, dtype_name=INT8, device=device,
        )
        scale_cache_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(num_blocks, block_size, 1, 1),
            dtype=fp16_dt, dtype_name="fp16", device=device, fill_ones=True,
        )
        slot_idx = device_values(
            torch, [idx % total_slots for idx in range(tokens)], dtype=int32_dt, device=device
        )

        def iqc_int8_source(slot: int) -> Any:
            return upstream_2d_input(
                context, x_ring[slot], (tokens, eff_dim), dtype=bf16_dt, error="bench_kv_input_mismatch"
            )

        def iqc_int8_step(slot: int) -> Any:
            src = iqc_int8_source(slot)
            k_cache, s_cache = key_cache_ring[slot], scale_cache_ring[slot]
            out = op(k_cache, s_cache, src, slot_idx, quant_mode="int8", round_scale=False)
            return k_cache if out is None else out

        return wrap_ring_step(slots, iqc_int8_step)
    if resolved == "indexer_quant_cache":
        ensure_cann_ext_loaded(
            torch,
            "indexer_quant_cache",
            "cann_ops_transformer.ops.attention.indexer_quant_cache.indexer_quant_cache",
            "indexer_quant_cache_op_builder",
            context,
        )
        u8_dt = getattr(torch, UINT8, dtype)
        if lower_dt == "mxfp8":
            q_mode, cache_col, scale_col, scale_dt, scale_name = "mxfp8", eff_dim, max(1, eff_dim // align), u8_dt, UINT8
        elif lower_dt == "mxfp4":
            q_mode, cache_col, scale_col, scale_dt, scale_name = "mxfp4", max(1, eff_dim // 2), max(1, eff_dim // align), u8_dt, UINT8
        elif lower_dt in {"hif8", "hifloat8"}:
            q_mode, cache_col, scale_col, scale_dt, scale_name = "hifloat8", eff_dim, 1, fp32_dt, FLOAT32
        else:
            q_mode, cache_col, scale_col, scale_dt, scale_name = "fp8", eff_dim, 1, fp32_dt, FLOAT32
        slots = cold_ring_slot_count(
            case, context,
            tokens * eff_dim * element_bytes(BFLOAT16)
            + total_slots * cache_col * element_bytes(UINT8),
        )
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, eff_dim),
            dtype=bf16_dt, dtype_name=BFLOAT16, device=device,
        )
        cache_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(num_blocks, block_size, 1, cache_col),
            dtype=u8_dt, dtype_name=UINT8, device=device,
        )
        scale_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(num_blocks, block_size, 1, scale_col),
            dtype=scale_dt, dtype_name=scale_name, device=device, fill_ones=True,
        )
        slot_idx = device_values(
            torch, [idx % total_slots for idx in range(tokens)], dtype=int32_dt, device=device
        )

        def iqc_source(slot: int) -> Any:
            return upstream_2d_input(
                context, x_ring[slot], (tokens, eff_dim), dtype=bf16_dt, error="bench_kv_input_mismatch"
            )

        def iqc_step(slot: int) -> Any:
            out = op(cache_ring[slot], scale_ring[slot], iqc_source(slot), slot_idx, quant_mode=q_mode)
            return cache_ring[slot] if out is None else out

        return wrap_ring_step(slots, iqc_step)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, (tokens + cache_rows) * width * eb)
    src_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    cache_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(cache_rows, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )

    def source(slot: int) -> Any:
        return upstream_2d_input(
            context, src_ring[slot], (tokens, width), dtype=dtype, error="bench_kv_input_mismatch"
        )

    idx = zeros(torch, tokens, dtype=int32_dt, device=device)
    return wrap_ring_step(slots, lambda s: op(source(s), cache_ring[s], idx))


def _indexer_or_cache_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str]
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        shape, device = shape_of(case), device_of(context)
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
        tokens = tensor_dims[0]
        row_elems = math.prod(tensor_dims[1:])
        geom = resolve_kv_sequence_geometry(
            case, context, builder=builder, tokens_override=tokens, default_sequences_mode="one"
        )
        seq_len = geom.max_kv
        cache_rows = geom.total_kv_tokens
        dtype = resolve_case_dtype(torch, case)
        dtype_name = require_declared_dtype(case)
        extra_actual: dict[str, Any] = {"total_kv_tokens": cache_rows}
        if shape.get("kv_len") is not None:
            extra_actual["kv_len"] = seq_len
        if shape.get("sequences") is not None:
            extra_actual["sequences"] = geom.sequences
        record_actual_shape(
            context, seq_len=seq_len, dtype=dtype_name, **actual_meta, **extra_actual
        )
        eb = element_bytes(dtype_name)
        slots = cold_ring_slot_count(case, context, (tokens + cache_rows) * row_elems * eb)
        src_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        cache_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(cache_rows, *tensor_dims[1:]), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )

        def source(slot: int) -> Any:
            if len(tensor_dims) == 2:
                return upstream_2d_input(
                    context, src_ring[slot], (tokens, row_elems), dtype=dtype, error="bench_kv_input_mismatch",
                )
            return src_ring[slot]

        return wrap_ring_step(
            slots, lambda s: op(source(s), cache_ring[s]), retain_outputs=True
        )

    return build


def build_pool_key_indexer(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Bind CANN 9.3.0 ``pool_key_indexer`` with query, pool_key, weights, and pool_tail_k."""
    candidates = ("npu_pool_key_indexer", "pool_key_indexer")
    op = require_kernel(
        torch, case, context, candidates,
        builder="pool_key_indexer", upstream_abi="aclnnPoolKeyIndexer",
    )
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    heads, head_dim = resolve_indexer_head_dims(case, shape, width, context)
    geom = resolve_kv_sequence_geometry(
        case, context, builder="pool_key_indexer", tokens_override=tokens, default_sequences_mode="phase_aware"
    )
    pool_size = dim_int(shape, "pool_size", int(OP_CFG["pool_key_size_default"]))
    dtype_name = require_declared_dtype(case).lower()
    dtype = resolve_case_dtype(torch, case)
    fp32 = getattr(torch, FLOAT32, dtype)
    fp16 = getattr(torch, "float16", fp32)
    bf16 = getattr(torch, BFLOAT16, dtype)
    int32_dt = getattr(torch, INT32, None)
    int64_dt = getattr(torch, INT64, None)
    is_fp8 = dtype_name in {"fp8", "fp8_e4m3", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2"}
    is_int8 = dtype_name == INT8
    topk, topk_key = resolve_topk_dim(shape, min(geom.max_kv, int(OP_CFG["dsa_index_topk"])))
    if topk_key is None:
        topk = max(pool_size, ((topk + pool_size - 1) // pool_size) * pool_size)
        eff_kv_lens = [max(kvl, topk) for kvl in geom.kv_lens]
    else:
        eff_kv_lens = list(geom.kv_lens)
    seq_len = max(eff_kv_lens)
    pool_counts = [max(1, (kvl + pool_size - 1) // pool_size) for kvl in eff_kv_lens]
    total_pool_tokens = sum(pool_counts)
    cu_pool_k = [sum(pool_counts[: idx + 1]) for idx in range(len(pool_counts))]
    eb = element_bytes(dtype_name)
    extra_actual: dict[str, Any] = {"total_kv_tokens": sum(eff_kv_lens)}
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = seq_len
    if topk_key and topk_key != "top_k":
        extra_actual[topk_key] = topk
    record_actual_shape(
        context, tokens=tokens, width=dim_int(shape, "width", heads * head_dim),
        sequences=geom.sequences, q_len=geom.max_q, seq_len=seq_len,
        heads=heads, head_dim=head_dim, top_k=topk, dtype=dtype_name,
        actual_executed_shape=[tokens, heads, head_dim],
        **extra_actual,
    )
    slots = cold_ring_slot_count(case, context, (tokens * heads + total_pool_tokens) * head_dim * eb)
    q_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, head_dim), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    k_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(total_pool_tokens, 1, head_dim), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    weights = ones(torch, tokens, heads, dtype=fp16 if is_int8 else bf16, device=device)
    pool_tail_k = device_values(
        torch, [kvl % pool_size for kvl in eff_kv_lens], dtype=int64_dt, device=device
    )
    actual_seq_q = device_values(torch, list(geom.actual_seq_q_tnd), dtype=int32_dt, device=device)
    actual_seq_k = device_values(torch, cu_pool_k, dtype=int32_dt, device=device)
    extra_kw: dict[str, Any] = {
        "actual_seq_q": actual_seq_q,
        "actual_seq_k": actual_seq_k,
        "layout_q": "TND",
        "layout_k": "TND",
        "topk": topk,
        "pool_size": pool_size,
        "mask_mode": int(OP_CFG["pool_key_mask_mode_causal"]),
    }
    if is_fp8:
        extra_kw.update(
            q_descale=ones(torch, tokens, heads, dtype=fp32, device=device),
            k_descale=ones(torch, total_pool_tokens, 1, dtype=fp32, device=device),
            quant_mode=0,
        )
    elif is_int8:
        extra_kw.update(
            q_descale=ones(torch, tokens, heads, dtype=fp16, device=device),
            k_descale=ones(torch, total_pool_tokens, 1, dtype=fp16, device=device),
            quant_mode=2,
        )
    return wrap_ring_step(
        slots, lambda s: op(q_ring[s], k_ring[s], weights, pool_tail_k, **extra_kw),
        retain_outputs=True,
    )


def build_scatter_index_cache(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Bind CANN ``npu_scatter_nd_update(input, indices[T, 1], updates[T, D])``."""
    op = require_kernel(
        torch, case, context,
        ("npu_scatter_nd_update", "scatter_nd_update", "scatter_index_cache"),
        builder="scatter_index_cache", upstream_abi="aclnnScatterNdUpdate",
    )
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    tokens = tensor_dims[0]
    row_elems = math.prod(tensor_dims[1:])
    geom = resolve_kv_sequence_geometry(
        case, context, builder="scatter_index_cache", tokens_override=tokens, default_sequences_mode="one"
    )
    seq_len = geom.max_kv
    cache_rows = geom.total_kv_tokens
    dtype_name = require_declared_dtype(case).lower()
    dtype = resolve_case_dtype(torch, case)
    # CANN npu_scatter_nd_update supports fp32/fp16/bf16/int8/int64/bool; use 1-byte int8
    # carrier for 1-byte FP8/MXFP4 cache rows so byte footprint and scatter width match.
    if dtype_name in {"fp8", "fp8_e4m3", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2", "mxfp8", "mxfp4", "hif8"}:
        store_dtype = getattr(torch, INT8, dtype)
        store_name = INT8
    else:
        store_dtype = dtype
        store_name = dtype_name
    extra_actual: dict[str, Any] = {"total_kv_tokens": cache_rows}
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = seq_len
    if shape.get("sequences") is not None:
        extra_actual["sequences"] = geom.sequences
    record_actual_shape(
        context, seq_len=seq_len, dtype=dtype_name, **actual_meta, **extra_actual
    )
    eb = element_bytes(store_name)
    slots = cold_ring_slot_count(case, context, (tokens + cache_rows) * row_elems * eb)
    updates_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=store_dtype,
        dtype_name=store_name, device=device,
    )
    cache_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(cache_rows, *tensor_dims[1:]), dtype=store_dtype,
        dtype_name=store_name, device=device,
    )
    indices = device_values(
        torch, [[idx % cache_rows] for idx in range(tokens)],
        dtype=getattr(torch, INT32, None), device=device,
    )

    def updates(slot: int) -> Any:
        if len(tensor_dims) == 2:
            return upstream_2d_input(
                context, updates_ring[slot], (tokens, row_elems), dtype=store_dtype, error="bench_kv_input_mismatch",
            )
        return updates_ring[slot]

    return wrap_ring_step(slots, lambda s: op(cache_ring[s], indices, updates(s)), retain_outputs=True)


def _mqsmla_packed_geometry(
    shape: Mapping[str, Any], head_dim: int, rope_dim: int, *, kv_eb: int, q_eb: int
) -> tuple[int, int, int]:
    """Derive ``(q_dim, nope_dim, packed_kv_bytes)`` for ``cann_ops_transformer.mixed_quant_sparse_flash_mla``."""
    mla_total_dim = int(OP_CFG["mla_latent_dim"])
    if head_dim == mla_total_dim and "latent" not in shape and "kv_lora_rank" not in shape:
        q_dim = head_dim
        nope_dim = max(0, head_dim - rope_dim)
    else:
        nope_dim = head_dim
        q_dim = head_dim + rope_dim
    quant_group = int(OP_CFG["mla_rope_dim"])
    scale_groups = max(1, (nope_dim + quant_group - 1) // quant_group)
    raw_row_bytes = nope_dim * kv_eb + (rope_dim + scale_groups) * q_eb
    row_align = int(OP_CFG["mqsmla_record_align_bytes"])
    packed_kv_bytes = ((raw_row_bytes + row_align - 1) // row_align) * row_align
    return q_dim, nope_dim, packed_kv_bytes


def build_mixed_quant_sparse_mla(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Mixed-quant sparse MLA (c8/INT8 or A5 FP8/BF16 KV + rope + paged PA_BBND)."""
    shape, device = shape_of(case), device_of(context)
    q_dtype_name = require_declared_dtype(case).lower()
    bf16_aliases = frozenset({"bf16", BFLOAT16})
    query_dtypes = bf16_aliases | {"fp16", "float16"}
    quant_kv_dtypes = frozenset({"fp8_e4m3", "fp8", "float8_e4m3fn", "mxfp8", INT8})
    kv_name = None
    if shape.get("kv_dtype") is not None:
        kv_name = require_declared_dtype(shape, field="kv_dtype").lower()
    elif case.get("kv_dtype") is not None:
        kv_name = require_declared_dtype(case, field="kv_dtype").lower()
    explicit_mixed = (
        str(case.get("recipe") or "").strip().lower() == "aclnn_mixed_quant_sparse_flash_mla"
        or str(case.get("implementation") or "").strip() == "aclnnMixedQuantSparseFlashMla"
    )
    if kv_name is None and q_dtype_name in quant_kv_dtypes:
        # The quantized case label can describe packed KV. The kernel query is BF16.
        kv_name = q_dtype_name
    if kv_name is None and (explicit_mixed or q_dtype_name not in query_dtypes):
        raise ProfilerUsageError("bench_kv_dtype_missing: mixed_quant_sparse_mla requires explicit kv_dtype")
    if kv_name is not None and kv_name not in bf16_aliases | quant_kv_dtypes:
        raise ProfilerUsageError(f"bench_kv_dtype_unsupported: mixed_quant_sparse_mla: {kv_name}")
    if q_dtype_name not in query_dtypes | quant_kv_dtypes:
        raise ProfilerUsageError(f"bench_query_dtype_unsupported: mixed_quant_sparse_mla: {q_dtype_name}")
    dtypes = case.get("dtypes") or {}
    query_declared = next(
        (value for value in (case.get("query_dtype"), shape.get("query_dtype"), dtypes.get("query"))
         if value is not None), None,
    )
    if query_declared is not None:
        q_label = str(query_declared).strip().lower()
        if q_label not in query_dtypes:
            raise ProfilerUsageError(f"bench_query_dtype_unsupported: mixed_quant_sparse_mla: {q_label}")
    elif q_dtype_name in query_dtypes:
        q_label = q_dtype_name
    else:
        # A packed KV case label leaves the floating query at the kernel's BF16 default.
        q_label = BFLOAT16
    quant_requested = kv_name in quant_kv_dtypes
    extra_mods = ("cann_ops_transformer", "vllm_ascend.ops", "vllm_ascend.ops.attention")
    mixed_candidates = ("mixed_quant_sparse_flash_mla", "npu_mixed_quant_sparse_flash_mla")
    candidates = (
        (*mixed_candidates, "npu_sparse_flash_mla", "mixed_quant_sparse_mla")
        if quant_requested
        else ("npu_sparse_flash_mla", *mixed_candidates, "mixed_quant_sparse_mla")
    )
    op = require_kernel(
        torch,
        case,
        context,
        candidates,
        builder="mixed_quant_sparse_mla",
        upstream_abi="aclnnMixedQuantSparseFlashMla",
        extra_modules=extra_mods,
    )
    resolved_name = next(
        (
            c
            for c in candidates
            if resolve_op(torch, c, context=context, extra_modules=extra_mods, allow_torch_attr=False) is op
        ),
        str(getattr(op, "__name__", "")),
    )
    tokens, heads, kv_heads, _default_hd = _attention_dims(shape, case, context)
    head_dim = dim_int(
        shape, "head_dim",
        dim_int(shape, "kv_lora_rank", dim_int(shape, "latent", int(OP_CFG["mla_latent_dim"]))),
    )
    rope_dim = dim_int(
        shape, "qk_rope_head_dim", dim_int(shape, "rope", int(OP_CFG["mla_rope_dim"]))
    )
    geom = resolve_kv_sequence_geometry(
        case,
        context,
        default_sequences_mode="one",
        default_block_size=int(OP_CFG["smla_block_size"]),
    )
    sequences = geom.sequences
    q_len = geom.max_q
    raw_kv = shape.get("kv_len")
    seq_len = geom.max_kv
    sparse_count, _ = resolve_topk_dim(
        shape, int(OP_CFG["dsa_index_topk"]), keys=("sparse_count", "top_k", "topk")
    )
    q_dtype = resolve_case_dtype(torch, {"dtype": q_label})
    int32_dt = resolve_case_dtype(torch, {"dtype": INT32})
    q_eb = element_bytes(q_label)
    extra_actual: dict[str, Any] = {
        "sequences": sequences,
        "q_len": q_len,
        "total_kv_tokens": geom.total_kv_tokens,
        "query_dtype": q_label,
    }
    if "width" in shape:
        extra_actual["width"] = dim_int(shape, "width")
    if "latent" in shape:
        extra_actual["latent"] = head_dim
    if "kv_lora_rank" in shape:
        extra_actual["kv_lora_rank"] = head_dim
    if "rope" in shape:
        extra_actual["rope"] = rope_dim
    if raw_kv is not None:
        extra_actual["kv_len"] = seq_len
    if "is_prefill" in shape:
        extra_actual["is_prefill"] = int(shape["is_prefill"])
    block_size = geom.block_size
    kv_per_seq = geom.max_kv
    pages_per_seq = geom.pages_per_seq
    total_blocks = geom.total_blocks
    q_lens = list(geom.q_lens)
    cu_q_vals = list(geom.cu_q_lens)
    kv_lens = list(geom.kv_lens)
    if resolved_name == "npu_sparse_flash_mla":
        if quant_requested:
            raise_unmodeled(
                case,
                builder="mixed_quant_sparse_mla",
                upstream_abi="aclnnMixedQuantSparseFlashMla",
                reason=f"npu_sparse_flash_mla_bf16_only:quantized_kv_unsupported:{kv_name}",
                candidates=mixed_candidates,
                context=context,
            )
        total_dim = head_dim + rope_dim
        scale = 1.0 / math.sqrt(total_dim)
        record_actual_shape(
            context,
            tokens=tokens,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            qk_rope_head_dim=rope_dim,
            seq_len=seq_len,
            top_k=sparse_count,
            sparse_count=sparse_count,
            kv_dtype=q_label,
            kv_bytes_per_token=total_dim * q_eb,
            actual_executed_shape=[tokens, heads, total_dim],
            **extra_actual,
        )
        per_slot = (tokens * heads + total_blocks * block_size * kv_heads) * total_dim * q_eb
        slots = cold_ring_slot_count(case, context, per_slot)
        q_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, heads, total_dim),
            dtype=q_dtype, dtype_name=q_label, device=device,
        )
        ori_kv_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(total_blocks, block_size, kv_heads, total_dim),
            dtype=q_dtype, dtype_name=q_label, device=device,
        )
        cu_q = device_values(torch, cu_q_vals, dtype=int32_dt, device=device)
        seq_ori = device_values(torch, kv_lens, dtype=int32_dt, device=device)
        block_table = device_values(
            torch,
            [list(range(idx * pages_per_seq, (idx + 1) * pages_per_seq)) for idx in range(sequences)],
            dtype=int32_dt, device=device,
        )
        eff_topk = min(kv_per_seq, sparse_count)
        indices = _dsa_sparse_indices(
            torch, tokens=tokens, kv_heads=kv_heads, seq_len=kv_per_seq,
            dsa_topk=sparse_count, int32_dt=int32_dt, device=device,
        )
        ori_topk_len = device_values(torch, [eff_topk] * tokens, dtype=int32_dt, device=device)
        meta_op = resolve_op(
            torch, "npu_sparse_flash_mla_metadata", context=context, allow_torch_attr=False
        )
        smla_meta = (
            meta_op(
                heads, kv_heads, total_dim,
                cu_seqlens_q=cu_q, seqused_ori_kv=seq_ori,
                batch_size=sequences, max_seqlen_q=max(q_lens),
                max_seqlen_ori_kv=kv_per_seq, ori_topk=sparse_count,
                ori_topk_length=ori_topk_len, cmp_topk=0, cmp_ratio=0,
                ori_mask_mode=0, cmp_mask_mode=0,
                layout_q="TND", layout_kv="PA_BBND",
                has_ori_kv=True, has_cmp_kv=False,
            )
            if callable(meta_op) else None
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                q_ring[s],
                ori_kv=ori_kv_ring[s],
                ori_sparse_indices=indices,
                ori_topk_length=ori_topk_len,
                ori_block_table=block_table,
                cu_seqlens_q=cu_q,
                seqused_ori_kv=seq_ori,
                metadata=smla_meta,
                softmax_scale=scale,
                cmp_ratio=0,
                ori_mask_mode=0,
                cmp_mask_mode=0,
                layout_q="TND",
                layout_kv="PA_BBND",
                topk_value_mode=1,
                return_softmax_lse=False,
            ),
            retain_outputs=True,
        )
    if kv_name is None:
        raise ProfilerUsageError("bench_kv_dtype_missing: mixed_quant_sparse_mla requires explicit kv_dtype")
    kv_dtype = torch_dtype(torch, kv_name)
    if kv_dtype is None:
        raise_unmodeled(
            case,
            builder="mixed_quant_sparse_mla",
            upstream_abi="aclnnMixedQuantSparseFlashMla",
            reason=f"missing_native_dtype:{kv_name}",
            candidates=candidates,
            context=context,
        )
    kv_eb = element_bytes(kv_dtype)
    q_dim, _nope_dim, packed_kv_bytes = _mqsmla_packed_geometry(
        shape, head_dim, rope_dim, kv_eb=kv_eb, q_eb=q_eb
    )
    packed_kv_elems = max(1, packed_kv_bytes // kv_eb)
    quant_mode = int(OP_CFG["mqsmla_packed_quant_mode"])
    scale = 1.0 / math.sqrt(q_dim)
    record_actual_shape(
        context,
        tokens=tokens,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        qk_rope_head_dim=rope_dim,
        seq_len=seq_len,
        top_k=sparse_count,
        sparse_count=sparse_count,
        kv_dtype=kv_name,
        scale_dtype="bf16",
        quant_mode=quant_mode,
        kv_bytes_per_token=packed_kv_bytes,
        ori_kv_record_bytes=packed_kv_bytes,
        layout_q="TND",
        layout_kv="PA_BBND",
        actual_executed_shape=[tokens, heads, q_dim],
        **extra_actual,
    )
    per_slot = (
        tokens * heads * q_dim * q_eb
        + total_blocks * block_size * kv_heads * packed_kv_bytes
    )
    slots = cold_ring_slot_count(case, context, per_slot)
    q_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, q_dim),
        dtype=q_dtype, dtype_name=q_label, device=device,
    )
    ori_kv_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(total_blocks, block_size, kv_heads, packed_kv_elems),
        dtype=kv_dtype, dtype_name=kv_name, device=device,
    )
    cu_q = device_values(torch, cu_q_vals, dtype=int32_dt, device=device)
    seq_ori = device_values(torch, kv_lens, dtype=int32_dt, device=device)
    block_table = device_values(
        torch,
        [list(range(idx * pages_per_seq, (idx + 1) * pages_per_seq)) for idx in range(sequences)],
        dtype=int32_dt, device=device,
    )
    eff_topk = min(kv_per_seq, sparse_count)
    indices = _dsa_sparse_indices(
        torch, tokens=tokens, kv_heads=kv_heads, seq_len=kv_per_seq,
        dsa_topk=sparse_count, int32_dt=int32_dt, device=device,
    )
    ori_topk_len = device_values(torch, [eff_topk] * tokens, dtype=int32_dt, device=device).reshape(tokens, 1)
    sinks = zeros(torch, heads, dtype=resolve_case_dtype(torch, {"dtype": FLOAT32}), device=device)
    mq_meta_op = (
        resolve_op(
            torch, "mixed_quant_sparse_flash_mla_metadata",
            context=context, extra_modules=extra_mods, allow_torch_attr=False,
        )
        or resolve_op(
            torch, "npu_mixed_quant_sparse_flash_mla_metadata",
            context=context, extra_modules=extra_mods, allow_torch_attr=False,
        )
    )
    mq_meta = (
        mq_meta_op(
            num_heads_q=heads,
            num_heads_kv=kv_heads,
            head_dim=q_dim,
            cu_seqlens_q=cu_q,
            seqused_ori_kv=seq_ori,
            batch_size=sequences,
            max_seqlen_q=max(q_lens),
            max_seqlen_ori_kv=kv_per_seq,
            ori_topk=sparse_count,
            ori_topk_length=ori_topk_len,
            cmp_topk=0,
            cmp_ratio=1,
            quant_mode=quant_mode,
            rope_head_dim=rope_dim,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        if callable(mq_meta_op) else None
    )
    return wrap_ring_step(
        slots,
        lambda s: op(
            q_ring[s],
            ori_kv=ori_kv_ring[s],
            ori_sparse_indices=indices,
            ori_topk_length=ori_topk_len,
            ori_block_table=block_table,
            cu_seqlens_q=cu_q,
            seqused_ori_kv=seq_ori,
            sinks=sinks,
            metadata=mq_meta,
            quant_mode=quant_mode,
            rope_head_dim=rope_dim,
            softmax_scale=scale,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
        ),
        retain_outputs=True,
    )


def build_dcp_query_pack(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    candidates = ("npu_dcp_query_pack", "prep_query_head_major", "dcp_query_pack", "pack_dcp_query")
    extra_mods = (
        "vllm_ascend.ops.triton.query_gather_prep",
        "vllm_ascend.ops",
        "vllm_ascend.ops.context_parallel",
    )
    op = require_kernel(
        torch, case, context, candidates,
        builder="dcp_query_pack", upstream_abi="aclnnDcpQueryPack",
        extra_modules=extra_mods,
    )
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    shape, device = shape_of(case), device_of(context)
    tokens, heads, _kv_heads, _default_hd = _attention_dims(shape, case, context)
    rope_dim = dim_int(
        shape, "qk_rope_head_dim", dim_int(shape, "rope_dim", int(OP_CFG["mla_rope_dim"]))
    )
    raw_width = dim_int(shape, "width", _default_hd) if "width" in shape else None
    if "head_dim" in shape:
        head_dim = dim_int(shape, "head_dim", _default_hd)
    elif raw_width is not None and resolved == "prep_query_head_major" and raw_width > rope_dim:
        head_dim = raw_width - rope_dim
    else:
        head_dim = raw_width if raw_width is not None else _default_hd
    dcp = max(1, dim_int(shape, "dcp", dim_int(shape, "dcp_size", dim_int(shape, "partial_count", 2))))
    dtype = resolve_case_dtype(torch, case)
    dtype_name = require_declared_dtype(case)
    eb = element_bytes(dtype_name)
    record_actual_shape(
        context, tokens=tokens, heads=heads, head_dim=head_dim,
        width=raw_width if raw_width is not None else heads * head_dim,
        qk_rope_head_dim=rope_dim, dcp=dcp, dtype=dtype_name,
        actual_executed_shape=[tokens, heads, head_dim],
        q_rope_shape=[tokens, heads, rope_dim],
    )
    slots = cold_ring_slot_count(case, context, tokens * heads * (head_dim + rope_dim) * eb * 2)
    q_nope_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, head_dim),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    q_rope_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, rope_dim),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    if resolved == "prep_query_head_major":
        ensure_triton_device_properties(torch, context)
        return wrap_ring_step(slots, lambda s: op(q_nope_ring[s], q_rope_ring[s]), retain_outputs=True)
    return wrap_ring_step(slots, lambda s: op(q_nope_ring[s], q_rope_ring[s], dcp), retain_outputs=True)


def build_dcp_output_pack(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    candidates = ("npu_dcp_output_pack", "dcp_output_pack", "pack_dcp_output_lse", "pack_dcp_output")
    extra_mods = ("vllm_ascend.ops.triton.dcp.dcp_a2a", "vllm_ascend.ops", "vllm_ascend.ops.context_parallel")
    op = require_kernel(
        torch, case, context, candidates,
        builder="dcp_output_pack", upstream_abi="aclnnDcpOutputPack",
        extra_modules=extra_mods,
    )
    shape, device = shape_of(case), device_of(context)
    tokens, heads, _kv_heads, _default_hd = _attention_dims(shape, case, context)
    head_dim = dim_int(shape, "head_dim", dim_int(shape, "width", _default_hd))
    dcp = max(1, dim_int(shape, "dcp", dim_int(shape, "dcp_size", dim_int(shape, "partial_count", 2))))
    scatter_dim = int(shape.get("scatter_dim", 1))
    if scatter_dim == 1 and heads % dcp != 0:
        if tokens % dcp == 0:
            scatter_dim = 0
        else:
            dcp = 1
    elif scatter_dim == 0 and tokens % dcp != 0:
        dcp = 1
    dtype = resolve_case_dtype(torch, case)
    dtype_name = require_declared_dtype(case)
    fp32 = getattr(torch, FLOAT32, dtype)
    eb = element_bytes(dtype_name)
    fp32_eb = int(OP_CFG["float32_element_bytes"])
    record_actual_shape(
        context, tokens=tokens, heads=heads, head_dim=head_dim,
        width=dim_int(shape, "width", heads * head_dim),
        dcp=dcp, scatter_dim=scatter_dim, dtype=dtype_name,
        actual_executed_shape=[tokens, heads, head_dim],
    )
    slots = cold_ring_slot_count(case, context, tokens * heads * (head_dim * eb + fp32_eb) * 2)
    out_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, head_dim),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    lse_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, heads, 1),
        dtype=fp32, dtype_name=FLOAT32, device=device,
    )
    return wrap_ring_step(
        slots, lambda s: op(out_ring[s], lse_ring[s], dcp, scatter_dim), retain_outputs=True
    )


def build_dcp_lse_attention_merge(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    op = require_kernel(
        torch,
        case,
        context,
        (
            "npu_ring_attention_update",
            "npu_dcp_lse_attention_merge",
            "npu_lse_attention_merge",
            "dcp_lse_attention_merge",
        ),
        builder="dcp_lse_attention_merge",
        upstream_abi="aclnnRingAttentionUpdate",
    )
    shape, device = shape_of(case), device_of(context)
    tokens, heads, kv_heads, _default_hd = _attention_dims(shape, case, context)
    head_dim = dim_int(shape, "head_dim", dim_int(shape, "width", _default_hd))
    partial_count = max(
        2, dim_int(shape, "partial_count", dim_int(shape, "dcp", dim_int(shape, "dcp_size", 2)))
    )
    geom = resolve_kv_sequence_geometry(
        case, context, builder="dcp_lse_attention_merge", tokens_override=tokens, default_sequences_mode="one"
    )
    case_dtype = require_declared_dtype(case)
    record_actual_shape(
        context, tokens=tokens, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
        width=dim_int(shape, "width", heads * head_dim), sequences=geom.sequences, q_len=geom.max_q,
        partial_count=partial_count, dtype=case_dtype,
        actual_executed_shape=[tokens, heads, head_dim],
    )
    dtype = resolve_case_dtype(torch, case)
    fp32 = getattr(torch, FLOAT32, dtype)
    eb = element_bytes(case_dtype)
    slots = cold_ring_slot_count(case, context, tokens * heads * head_dim * eb * partial_count)
    outs = [
        slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, heads, head_dim), dtype=dtype,
            dtype_name=case_dtype, device=device,
        )
        for _ in range(partial_count)
    ]
    stat_width = int(OP_CFG["ring_attn_stat_width"])
    charge_alloc_bytes(
        context, tokens * heads * stat_width * int(OP_CFG["float32_element_bytes"]) * 2 * partial_count
    )
    maxes = [ones(torch, tokens, heads, stat_width, dtype=fp32, device=device) for _ in range(partial_count)]
    sums = [ones(torch, tokens, heads, stat_width, dtype=fp32, device=device) for _ in range(partial_count)]
    for idx in range(1, partial_count):
        if callable(getattr(maxes[idx], "fill_", None)):
            maxes[idx].fill_(idx + 1)
        if callable(getattr(sums[idx], "fill_", None)):
            sums[idx].fill_(idx + 1)
    actual_seq_qlen = device_values(
        torch, list(geom.cu_q_lens), dtype=getattr(torch, INT64, None), device=device
    )

    def _merge(s: int) -> Any:
        acc_o, acc_m, acc_s = outs[0][s], maxes[0], sums[0]
        out: Any = None
        for idx in range(1, partial_count):
            out = op(
                acc_o, acc_m, acc_s, outs[idx][s], maxes[idx], sums[idx],
                actual_seq_qlen=actual_seq_qlen,
                input_layout="TND",
                input_softmax_layout="TND",
            )
            if isinstance(out, (tuple, list)) and len(out) > 2:
                acc_o, acc_m, acc_s = out[0], out[1], out[2]
            elif out is not None:
                acc_o = out
        return out

    return wrap_ring_step(slots, _merge, retain_outputs=True)


def _reshape_rotary_query(
    context: Mapping[str, Any],
    fallback: Any,
    query_shape: tuple[int, int, int, int],
    target_shape: tuple[int, ...],
    *,
    dtype: Any,
) -> Any:
    """Bind and validate an upstream RoPE query tensor, reshaping to the kernel ABI."""
    query = rotary_query_input(context, fallback, query_shape, dtype=dtype)
    if query is fallback or tuple(query.shape) == target_shape:
        return query
    reshape = getattr(query, "reshape", None)
    return reshape(*target_shape) if callable(reshape) else query.view(*target_shape)


def build_rotary_embedding(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    base_candidates = (
        "npu_rotary_mul",
        "npu_apply_rotary_pos_emb",
        "npu_rotary_embedding",
        "rope_forward_triton",
        "rotary_embedding",
    )
    req_op = str(case.get("op") or "").strip()
    candidates = (
        (req_op, *(c for c in base_candidates if c != req_op))
        if req_op in {"npu_rotary_mul", "npu_apply_rotary_pos_emb", "npu_rotary_embedding", "rope_forward_triton"}
        else base_candidates
    )
    extra_mods = ("vllm_ascend.ops.triton.rope",)
    op = require_kernel(
        torch,
        case,
        context,
        candidates,
        builder="rotary_embedding",
        upstream_abi="aclnnApplyRotaryPosEmbV2",
        extra_modules=extra_mods,
    )
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    if resolved in {"npu_rotary_embedding", "rope_forward_triton"} or str(
        getattr(op, "__module__", "") or ""
    ).startswith("vllm_ascend"):
        ensure_triton_device_properties(torch, context)
    shape, device = shape_of(case), device_of(context)
    tokens = dim_int(shape, "tokens")
    heads = resolve_head_count(case, shape, context, default=1)
    kv_heads = dim_int(
        shape, "kv_heads", dim_int(shape, "num_kv_heads", dim_int(shape, "key_heads", heads))
    )
    stride_tail = resolve_stride_dims(case, context)
    rope_key = next(
        (k for k in ("rope_dim", "rotary_dim", "qk_rope_head_dim") if shape.get(k) is not None),
        None,
    )
    if "head_dim" in shape:
        head_dim = dim_int(shape, "head_dim", int(OP_CFG["mla_rope_dim"]))
    elif rope_key is not None:
        head_dim = dim_int(shape, rope_key, int(OP_CFG["mla_rope_dim"]))
    elif "width" in shape:
        raw_w = dim_int(shape, "width", int(OP_CFG["mla_rope_dim"]))
        if stride_tail is not None and stride_tail[-1] < raw_w and raw_w == heads * stride_tail[-1]:
            head_dim = stride_tail[-1]
        else:
            head_dim = raw_w
    elif stride_tail is not None:
        head_dim = stride_tail[-1]
    else:
        head_dim = int(OP_CFG["mla_rope_dim"])
    eff_tokens, eff_head_dim = tokens, head_dim
    rope_align = int(OP_CFG["mla_rope_dim"])
    if eff_head_dim == 1 and eff_tokens >= rope_align and eff_tokens % rope_align == 0:
        eff_tokens, eff_head_dim = eff_tokens // rope_align, rope_align
    eff_rope_dim = (
        min(eff_head_dim, dim_int(shape, rope_key, eff_head_dim))
        if rope_key is not None
        else eff_head_dim
    )
    dtype_name = require_declared_dtype(case)
    extra_rope_actual: dict[str, Any] = {}
    if "kv_heads" in shape:
        extra_rope_actual["kv_heads"] = kv_heads
    if rope_key is not None:
        extra_rope_actual[rope_key] = dim_int(shape, rope_key, eff_rope_dim)
    for alias_key in ("num_heads", "q_heads", "num_kv_heads"):
        if shape.get(alias_key) is not None:
            extra_rope_actual[alias_key] = dim_int(shape, alias_key, heads)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    query_shape = (1, eff_tokens, heads, eff_head_dim)
    if resolved == "npu_rotary_embedding":
        target_q_shape = (eff_tokens, heads * eff_head_dim)
        record_actual_shape(
            context, tokens=tokens, heads=heads, head_dim=head_dim,
            width=dim_int(shape, "width", heads * head_dim), dtype=dtype_name,
            actual_executed_shape=list(target_q_shape), **extra_rope_actual,
        )
        slots = cold_ring_slot_count(
            case, context, eff_tokens * (heads + kv_heads) * eff_head_dim * eb * 2
        )
        q_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=target_q_shape,
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        k_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(eff_tokens, kv_heads * eff_head_dim),
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        positions = device_values(
            torch, list(range(eff_tokens)), dtype=getattr(torch, INT64, None), device=device,
        )
        cos_sin_cache = ones(torch, eff_tokens, eff_rope_dim, dtype=dtype, device=device)
        return wrap_ring_step(
            slots,
            lambda s: op(
                positions,
                _reshape_rotary_query(context, q_ring[s], query_shape, target_q_shape, dtype=dtype),
                k_ring[s], cos_sin_cache,
                eff_head_dim, eff_rope_dim, True,
            ),
            retain_outputs=True,
        )
    if resolved == "rope_forward_triton":
        target_q_shape = (eff_tokens, heads, eff_head_dim)
        record_actual_shape(
            context, tokens=tokens, heads=heads, head_dim=head_dim,
            width=dim_int(shape, "width", heads * head_dim), dtype=dtype_name,
            actual_executed_shape=list(target_q_shape), **extra_rope_actual,
        )
        slots = cold_ring_slot_count(
            case, context, eff_tokens * (heads + kv_heads) * eff_head_dim * eb * 2
        )
        q_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=target_q_shape,
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        k_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(eff_tokens, kv_heads, eff_head_dim),
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        positions = device_values(
            torch, list(range(eff_tokens)), dtype=getattr(torch, INT64, None), device=device,
        )
        cos_sin_cache = ones(torch, eff_tokens, eff_rope_dim, dtype=dtype, device=device)
        return wrap_ring_step(
            slots,
            lambda s: op(
                _reshape_rotary_query(context, q_ring[s], query_shape, target_q_shape, dtype=dtype),
                k_ring[s], cos_sin_cache=cos_sin_cache, positions=positions,
                rope_dim=eff_rope_dim, is_neox_style=True,
            ),
            retain_outputs=True,
        )
    rot_q_shape = (1, eff_tokens, heads, eff_rope_dim)
    record_actual_shape(
        context, tokens=tokens, heads=heads, head_dim=head_dim,
        width=dim_int(shape, "width", heads * head_dim), dtype=dtype_name,
        actual_executed_shape=list(rot_q_shape), **extra_rope_actual,
    )
    pair_heads = (heads + kv_heads) if resolved == "npu_apply_rotary_pos_emb" else heads
    slots = cold_ring_slot_count(case, context, eff_tokens * pair_heads * eff_rope_dim * eb * 2)
    q_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=rot_q_shape, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    cos = ones(torch, 1, eff_tokens, 1, eff_rope_dim, dtype=dtype, device=device)
    sin = zeros(torch, 1, eff_tokens, 1, eff_rope_dim, dtype=dtype, device=device)
    if resolved == "npu_apply_rotary_pos_emb":
        key_shape = (1, eff_tokens, kv_heads, eff_rope_dim)
        k_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=key_shape, dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                rotary_query_input(context, q_ring[s], rot_q_shape, dtype=dtype),
                k_ring[s], cos, sin,
            ),
            retain_outputs=True,
        )
    return wrap_ring_step(
        slots, lambda s: op(rotary_query_input(context, q_ring[s], rot_q_shape, dtype=dtype), cos, sin),
        retain_outputs=True,
    )


def build_split_qkv_rmsnorm_rope(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    candidates = (
        "split_qkv_rmsnorm_rope",
        "npu_split_qkv_rmsnorm_rope",
        "split_qkv_rmsnorm_rope_impl",
        "qkv_rmsnorm_rope",
        "split_qkv_rmsnorm_mrope_kernel",
        "split_qkv_rmsnorm_rope_kernel",
    )
    extra_mods = ("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope",)
    op = require_kernel(
        torch,
        case,
        context,
        candidates,
        builder="split_qkv_rmsnorm_rope",
        upstream_abi="split_qkv_rmsnorm_mrope_kernel",
        extra_modules=extra_mods,
    )
    ensure_triton_device_properties(torch, context)
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    tokens = tensor_dims[0]
    width = math.prod(tensor_dims[1:])
    head_dim = dim_int(shape, "head_dim", int(OP_CFG["attention_head_dim"]))
    dtype_name = require_declared_dtype(case)
    dtype = resolve_case_dtype(torch, case)
    if resolved in {"split_qkv_rmsnorm_rope_impl", "qkv_rmsnorm_rope"}:
        min_sum = int(OP_CFG["split_qkv_min_heads_sum"])
        if width < head_dim * min_sum:
            head_dim = max(int(OP_CFG["split_qkv_min_head_dim"]), width // int(OP_CFG["split_qkv_kv_divisor"]))
        total = max(width, head_dim * min_sum)
        kv_heads = (
            dim_int(shape, "kv_heads", 1)
            if "kv_heads" in shape
            else max(1, (total // head_dim) // int(OP_CFG["split_qkv_kv_divisor"]))
        )
        kv_hidden = min(kv_heads * head_dim, max(head_dim, (total - head_dim) // 2))
        q_hidden = max(head_dim, total - 2 * kv_hidden)
        total = q_hidden + 2 * kv_hidden
        extra_split: dict[str, Any] = {"kv_heads": kv_heads} if "kv_heads" in shape else {}
        record_actual_shape(
            context, dtype=dtype_name,
            **{**actual_meta, "head_dim": head_dim, "actual_executed_shape": [tokens, total], **extra_split},
        )
        max_pos = max(tokens, int(OP_CFG["split_qkv_max_pos"]))
        eb = element_bytes(dtype_name)
        slots = cold_ring_slot_count(case, context, tokens * total * eb * 2)
        qkv_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, total), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        cos_sin = ones(torch, max_pos, head_dim, dtype=dtype, device=device)
        positions = device_values(
            torch, [idx % max_pos for idx in range(tokens)],
            dtype=getattr(torch, INT64, None), device=device,
        )
        q_w = ones(torch, head_dim, dtype=dtype, device=device)
        k_w = ones(torch, head_dim, dtype=dtype, device=device)
        eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
        return wrap_ring_step(
            slots,
            lambda s: op(qkv_ring[s], cos_sin, positions, q_w, k_w, q_hidden, kv_hidden, head_dim, eps),
            retain_outputs=True,
        )
    exec_w = max(width, head_dim * 2)
    record_actual_shape(
        context, dtype=dtype_name,
        **{**actual_meta, "head_dim": head_dim, "actual_executed_shape": [tokens, exec_w]},
    )
    qkv = zeros(torch, tokens, exec_w, dtype=dtype, device=device)
    q_w = ones(torch, head_dim, dtype=dtype, device=device)
    k_w = ones(torch, head_dim, dtype=dtype, device=device)
    cos = ones(torch, tokens, head_dim, dtype=dtype, device=device)
    sin = zeros(torch, tokens, head_dim, dtype=dtype, device=device)
    return wrap_ring_step(1, lambda _s: op(qkv, q_w, k_w, cos, sin), retain_outputs=True)


def build_indexer_topk(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="indexer_topk", upstream_abi="aclnnTopkV2")
    op = (
        resolve_op(torch, "npu_topk_v2", context=context, allow_torch_attr=False)
        or resolve_op(torch, "indexer_topk", context=context, allow_torch_attr=False)
        or resolve_op(torch, "topk", context=context, allow_torch_attr=True)
    )
    if not callable(op):
        op = require_kernel(
            torch,
            case,
            context,
            ("npu_topk_v2", "indexer_topk", "topk"),
            builder="indexer_topk",
            upstream_abi="aclnnTopkV2",
        )
    shape, device = shape_of(case), device_of(context)
    local = case.get("local_shape")
    has_1d_local = isinstance(local, (list, tuple)) and len(local) == 1
    if "width" not in shape and not has_1d_local and (
        shape.get("kv_len") is not None or shape.get("seq_len") is not None
    ):
        geom = resolve_kv_sequence_geometry(case, context, default_sequences_mode="one")
        tensor_dims: tuple[int, ...] = (geom.tokens, geom.max_kv)
        actual_meta: dict[str, Any] = {
            "tokens": geom.tokens,
            "width": geom.max_kv,
            "actual_executed_shape": list(tensor_dims),
        }
    else:
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
    last_dim = tensor_dims[-1]
    raw_topk, topk_key = resolve_topk_dim(shape, int(OP_CFG["topk_gating_default"]))
    top_k = max(1, min(last_dim, raw_topk))
    extra_actual: dict[str, Any] = {}
    if topk_key and topk_key != "top_k":
        extra_actual[topk_key] = top_k
    if shape.get("kv_len") is not None:
        extra_actual["kv_len"] = dim_int(shape, "kv_len", last_dim)
    if shape.get("seq_len") is not None:
        extra_actual["seq_len"] = dim_int(shape, "seq_len", last_dim)
    record_actual_shape(context, top_k=top_k, **actual_meta, **extra_actual)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(require_declared_dtype(case))
    slots = cold_ring_slot_count(case, context, math.prod(tensor_dims) * eb)
    scores = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    return wrap_ring_step(slots, lambda s: op(scores[s], top_k), retain_outputs=True)


def build_lightning_indexer(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Build paged/TND BF16 or quantized LightningIndexer step."""
    dtype_name = require_declared_dtype(case).lower()
    quant = dtype_name in {"fp8_e4m3", "float8_e4m3fn", "fp8", INT8, "hif8", "mxfp8", "mxfp4"}
    if dtype_name == INT8:
        scale_name = "fp16"
    elif quant or dtype_name in {"bf16", BFLOAT16, "fp16", "float16"}:
        scale_name = "fp32"
    else:
        raise ProfilerUsageError(f"bench_lightning_indexer_dtype_unsupported: {dtype_name}")
    if quant:
        ensure_vllm_ascend_custom_ops(torch, context)
    candidates = (
        ("npu_quant_lightning_indexer_v2", "npu_quant_lightning_indexer_v3",
         "npu_quant_lightning_indexer", "lightning_indexer")
        if quant else
        ("npu_lightning_indexer", "npu_quant_lightning_indexer_v3",
         "npu_quant_lightning_indexer", "lightning_indexer")
    )
    op = require_kernel(
        torch, case, context, candidates, builder="lightning_indexer",
        upstream_abi="aclnnQuantLightningIndexerV2" if quant else "aclnnLightningIndexer",
    )
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    heads, head_dim = resolve_indexer_head_dims(case, shape, width, context)
    canon_hd = int(OP_CFG["attention_head_dim"])
    live_runtime = isinstance(torch, types.ModuleType) and not bool((context or {}).get("allow_cpu_smoke"))
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    upstream_abi = "aclnnQuantLightningIndexerV2" if quant else "aclnnLightningIndexer"
    eff_heads, eff_head_dim = heads, head_dim
    # Fold flattened stride/width geometry into CANN's required head_dim == 128 when
    # heads/head_dim were not explicitly locked; never silently mutate requested operands.
    if (
        eff_head_dim != canon_hd
        and "heads" not in shape
        and "head_dim" not in shape
        and (eff_heads * eff_head_dim) % canon_hd == 0
    ):
        eff_heads = max(1, (eff_heads * eff_head_dim) // canon_hd)
        eff_head_dim = canon_hd
    if live_runtime:
        if eff_head_dim != canon_hd:
            raise_unmodeled(
                case, builder="lightning_indexer", upstream_abi=upstream_abi,
                reason=f"lightning_indexer_head_dim_unsupported:{head_dim}",
                candidates=candidates, context=context,
            )
        max_li_heads = int(OP_CFG["mla_rope_dim"])
        a5_head_step = int(OP_CFG["topk_gating_default"])
        a5_valid_heads = frozenset(
            (
                a5_head_step,
                a5_head_step * 2,
                a5_head_step * (2 + 1),
                int(OP_CFG["mx_group_size"]),
                max_li_heads,
            )
        )
        if eff_heads > max_li_heads or (not quant and soc_arch == "A5" and eff_heads not in a5_valid_heads):
            raise_unmodeled(
                case,
                builder="lightning_indexer",
                upstream_abi=upstream_abi,
                reason=f"lightning_indexer_heads_unsupported:{eff_heads}",
                candidates=candidates,
                context=context,
            )
    geom = resolve_kv_sequence_geometry(
        case,
        context,
        builder="lightning_indexer",
        tokens_override=tokens,
        default_sequences_mode="phase_aware",
        default_block_size=int(OP_CFG["qli_v2_block_size"]),
    )
    seq_len = geom.max_kv
    total_kv = geom.total_kv_tokens
    dtype = resolve_case_dtype(torch, case)
    scale_dt = resolve_case_dtype(torch, {"dtype": scale_name})
    eb = element_bytes(dtype_name)
    topk_limit = int(OP_CFG["dsa_index_topk"])
    block_topk, explicit_topk_key = resolve_topk_dim(
        shape, min(seq_len, topk_limit), keys=("sparse_count", "top_k", "topk")
    )
    actual_extra: dict[str, Any] = {"total_kv_tokens": total_kv}
    if explicit_topk_key in {"sparse_count", "topk"}:
        actual_extra[explicit_topk_key] = block_topk
    if shape.get("kv_len") is not None:
        actual_extra["kv_len"] = seq_len
    if eff_heads != heads:
        actual_extra["eff_heads"] = eff_heads
    if eff_head_dim != head_dim:
        actual_extra["eff_head_dim"] = eff_head_dim
    if quant:
        actual_extra.update(query_dequant_scale_dtype=scale_name, key_dequant_scale_dtype=scale_name)
    record_actual_shape(
        context, tokens=tokens, sequences=geom.sequences, q_len=geom.max_q, seq_len=seq_len,
        heads=heads, kv_heads=1, head_dim=head_dim, width=dim_int(shape, "width", heads * head_dim),
        top_k=block_topk, query_dtype=dtype_name, cache_dtype=dtype_name,
        actual_executed_shape=[tokens, eff_heads, eff_head_dim], **actual_extra,
    )
    kname = resolved_kernel_name(torch, op, candidates, context)
    int32_dt = getattr(torch, INT32, None)
    if kname in {"npu_quant_lightning_indexer_v2", "npu_quant_lightning_indexer_v3"}:
        q_mode = int(OP_CFG["qli_v2_int8_quant_mode"] if dtype_name == "int8" else OP_CFG["qli_v2_fp8_quant_mode"])
        mask_mode = int(OP_CFG["qli_v2_mask_mode_causal"])
        cu_q = device_values(torch, list(geom.cu_q_lens), dtype=int32_dt, device=device)
        seq_k = device_values(torch, list(geom.kv_lens), dtype=int32_dt, device=device)
        meta_op = resolve_op(
            torch, "npu_quant_lightning_indexer_v2_metadata", context=context, allow_torch_attr=False
        )
        weights = ones(torch, tokens, eff_heads, dtype=scale_dt, device=device)
        q_scale = ones(torch, tokens, eff_heads, dtype=scale_dt, device=device)
        if callable(meta_op):
            max_qli_block = int(OP_CFG["mla_latent_dim"]) * 2
            block_size = min(geom.block_size, max_qli_block)
            pages_per_seq = max(1, -(-seq_len // block_size)) if block_size != geom.block_size else geom.pages_per_seq
            num_blocks = (
                max(1, geom.sequences * pages_per_seq)
                if block_size != geom.block_size
                else geom.total_blocks
            )
            slots = cold_ring_slot_count(
                case, context, (tokens * eff_heads + num_blocks * block_size) * eff_head_dim * eb
            )
            src_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(tokens, eff_heads, eff_head_dim), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            k_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(num_blocks, block_size, 1, eff_head_dim), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            k_scale = ones(torch, num_blocks, block_size, 1, dtype=scale_dt, device=device)
            block_table = device_values(
                torch,
                [list(range(idx * pages_per_seq, (idx + 1) * pages_per_seq)) for idx in range(geom.sequences)],
                dtype=int32_dt, device=device,
            )
            qli_meta = meta_op(
                eff_heads, 1, eff_head_dim, block_topk, q_mode,
                cu_seqlens_q=cu_q, seqused_k=seq_k, batch_size=geom.sequences,
                max_seqlen_q=geom.max_q, max_seqlen_k=seq_len,
                layout_q="TND", layout_k="PA_BBND", mask_mode=mask_mode, cmp_ratio=1,
            )
            return wrap_ring_step(
                slots,
                lambda s: op(
                    src_ring[s], k_ring[s], weights,
                    query_dequant_scale=q_scale, key_dequant_scale=k_scale,
                    topk=block_topk, quant_mode=q_mode,
                    cu_seqlens_q=cu_q, seqused_k=seq_k, block_table=block_table,
                    metadata=qli_meta, layout_q="TND", layout_k="PA_BBND",
                    mask_mode=mask_mode, cmp_ratio=1, return_value=0,
                ),
                retain_outputs=True,
            )
        slots = cold_ring_slot_count(case, context, (tokens * eff_heads + total_kv) * eff_head_dim * eb)
        src_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, eff_heads, eff_head_dim), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        cache_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(total_kv, 1, eff_head_dim), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        k_scale = ones(torch, total_kv, 1, dtype=scale_dt, device=device)
        return wrap_ring_step(
            slots,
            lambda s: op(
                src_ring[s], cache_ring[s], weights,
                query_dequant_scale=q_scale, key_dequant_scale=k_scale,
                topk=block_topk, quant_mode=q_mode,
                cu_seqlens_q=cu_q, seqused_k=seq_k,
                layout_q="TND", layout_k="TND", mask_mode=mask_mode, cmp_ratio=1,
            ),
            retain_outputs=True,
        )
    slots = cold_ring_slot_count(case, context, (tokens * eff_heads + total_kv) * eff_head_dim * eb)
    src_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, eff_heads, eff_head_dim), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    cache_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(total_kv, 1, eff_head_dim), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    # CANN aclnnLightningIndexer requires weights dtype to match query/key (bf16/fp16).
    weights = ones(torch, tokens, eff_heads, dtype=scale_dt if quant else dtype, device=device)
    if kname.startswith("npu_"):
        seq_q = device_values(torch, list(geom.actual_seq_q_tnd), dtype=int32_dt, device=device)
        seq_k = device_values(torch, list(geom.actual_seq_kv_tnd), dtype=int32_dt, device=device)
        extra_kw: dict[str, Any] = {}
        if quant or kname.startswith("npu_quant_lightning_indexer"):
            extra_kw["query_dequant_scale"] = ones(torch, tokens, eff_heads, dtype=scale_dt, device=device)
            extra_kw["key_dequant_scale"] = ones(torch, total_kv, 1, dtype=scale_dt, device=device)
            if kname == "npu_quant_lightning_indexer":
                extra_kw["query_quant_mode"] = 0
                extra_kw["key_quant_mode"] = 0
        return wrap_ring_step(
            slots,
            lambda s: op(
                src_ring[s], cache_ring[s], weights,
                actual_seq_lengths_query=seq_q, actual_seq_lengths_key=seq_k,
                layout_query="TND", layout_key="TND", sparse_count=block_topk, **extra_kw,
            ),
            retain_outputs=True,
        )
    return wrap_ring_step(slots, lambda s: op(src_ring[s], cache_ring[s], weights, block_topk), retain_outputs=True)


ATTENTION_MLA_BUILDERS: dict[str, Callable[..., Callable[[], Any]]] = {
    "fusion_attention": lambda torch, case, context: _build_attention(
        torch, case, context, builder="fusion_attention",
        upstream_abi="aclnnFlashAttentionVarLenScoreV2",
        candidates=("npu_fusion_attention", "npu_prompt_flash_attention"),
    ),
    "fused_infer_attention": lambda torch, case, context: _build_attention(
        torch, case, context, builder="fused_infer_attention",
        upstream_abi="aclnnFusedInferAttentionScoreV3",
        candidates=("npu_fused_infer_attention_score",),
    ),
    "incre_flash_attention": lambda torch, case, context: _build_attention(
        torch, case, context, builder="incre_flash_attention",
        upstream_abi="aclnnFusedInferAttentionScoreV3",
        candidates=(
            ("npu_fused_infer_attention_score",)
            if str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper() == "A5"
            else ("npu_incre_flash_attention", "npu_fused_infer_attention_score")
        ),
    ),
    "absorbed_mla": build_absorbed_mla,
    "mla_prolog_v2": _mla_prolog_builder(
        builder="mla_prolog_v2", upstream_abi="aclnnMlaPrologV2WeightNz",
        candidates=("npu_mla_prolog_v2", "mla_prolog_v2"),
    ),
    "mla_prolog_v3": _mla_prolog_builder(
        builder="mla_prolog_v3", upstream_abi="aclnnMlaPrologV3WeightNz",
        candidates=("npu_mla_prolog_v3", "mla_prolog_v3"),
    ),
    "sparse_flash_attention": build_sparse_attention(
        builder="sparse_flash_attention", upstream_abi="aclnnSparseFlashAttention",
        candidates=("npu_sparse_flash_attention", "sparse_flash_attention"),
    ),
    "mixed_quant_sparse_mla": build_mixed_quant_sparse_mla,
    "dcp_query_pack": build_dcp_query_pack,
    "dcp_output_pack": build_dcp_output_pack,
    "mla_kv_compressor": _indexer_or_cache_builder(
        builder="mla_kv_compressor", upstream_abi="aclnnCompressor",
        candidates=("compressor_from_projected", "npu_mla_kv_compressor", "npu_compressor", "mla_kv_compressor"),
    ),
    "lightning_indexer": build_lightning_indexer,
    "pool_key_indexer": build_pool_key_indexer,
    "key_pool": build_key_pool,
    "indexer_quant_cache": build_indexer_quant_cache,
    "kv_compress_epilog": build_kv_compress_epilog,
    "block_sparse_attention_c8": build_sparse_attention(
        builder="block_sparse_attention_c8", upstream_abi="aclnnGenericBlockSparseAttention",
        candidates=("npu_generic_block_sparse_attention", "npu_block_sparse_attention", "block_sparse_attention_c8"),
    ),
    "dcp_lse_attention_merge": build_dcp_lse_attention_merge,
    "scatter_pa_kv_cache": build_scatter_pa_kv_cache,
    "scatter_index_cache": build_scatter_index_cache,
    "rotary_embedding": build_rotary_embedding,
    "split_qkv_rmsnorm_rope": build_split_qkv_rmsnorm_rope,
    "indexer_topk": build_indexer_topk,
}

__all__ = ["ATTENTION_MLA_BUILDERS"]


def build_kv_rmsnorm_rope_cache(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_kv_rmsnorm_rope_cache",),
        builder="kv_rmsnorm_rope_cache", upstream_abi="aclnnKvRmsNormRopeCache",
    )
    shape, device = shape_of(case), device_of(context)
    tokens, latent = dim_int(shape, "tokens"), dim_int(shape, "kv_lora_rank")
    rope, block = dim_int(shape, "rope_dim"), dim_int(shape, "block_size")
    dtype = resolve_case_dtype(torch, case)
    blocks = -(-tokens // block)
    kv = torch.ones((tokens, 1, 1, latent + rope), dtype=dtype, device=device)
    gamma = torch.ones((latent,), dtype=dtype, device=device)
    cos = torch.ones((tokens, 1, 1, rope), dtype=dtype, device=device)
    sin = torch.zeros_like(cos)
    idx = torch.arange(tokens, dtype=torch.int64, device=device)
    k_cache = torch.zeros((blocks, block, 1, rope), dtype=dtype, device=device)
    ckv_cache = torch.zeros((blocks, block, 1, latent), dtype=dtype, device=device)
    return lambda: op(kv, gamma, cos, sin, idx, k_cache, ckv_cache, cache_mode="PA")


def build_transpose_batchmatmul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_transpose_batchmatmul",),
        builder="transpose_batchmatmul", upstream_abi="aclnnTransposeBatchMatMul",
    )
    shape, device = shape_of(case), device_of(context)
    batch, heads = dim_int(shape, "batch"), dim_int(shape, "heads")
    k, n = dim_int(shape, "k"), dim_int(shape, "n")
    dtype = resolve_case_dtype(torch, case)
    x = torch.ones((batch, heads, k), dtype=dtype, device=device)
    weight = torch.ones((heads, k, n), dtype=dtype, device=device)
    # CANN aclnnTransposeBatchMatMul requires perm_y=(1, 0, 2) to restore [batch, heads, n].
    return lambda: op(x, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))


def build_paged_dsa(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    """Build the TND-query, PA_BSND-cache ABI for measured DSA suite cases."""
    builder = str(case["op"])
    indexer = builder == "lightning_indexer"
    candidates = ("npu_lightning_indexer",) if indexer else ("npu_sparse_flash_attention",)
    op = require_kernel(torch, case, context, candidates, builder=builder, upstream_abi=case["upstream_abi"])
    shape, device = shape_of(case), device_of(context)
    dtype = resolve_case_dtype(torch, case)
    tokens, heads, head_dim = (dim_int(shape, name) for name in ("tokens", "heads", "head_dim"))
    block, topk = (dim_int(shape, name) for name in ("block_size", "topk"))
    geom = resolve_kv_sequence_geometry(case, context, tokens_override=tokens)
    q = torch.ones((tokens, heads, head_dim), dtype=dtype, device=device)
    cache = torch.ones((geom.total_blocks, block, 1, head_dim), dtype=dtype, device=device)
    blocks = torch.arange(geom.sequences * geom.pages_per_seq, dtype=torch.int32, device=device)
    table = blocks.reshape(geom.sequences, geom.pages_per_seq)
    q_lens = device_values(torch, geom.actual_seq_q_tnd, dtype=torch.int32, device=device)
    kv_lens = device_values(torch, geom.kv_lens, dtype=torch.int32, device=device)
    if indexer:
        weights = torch.ones((tokens, heads), dtype=dtype, device=device)
        return lambda: op(
            q, cache, weights, actual_seq_lengths_query=q_lens, actual_seq_lengths_key=kv_lens,
            block_table=table, layout_query="TND", layout_key="PA_BSND", sparse_count=topk, sparse_mode=3,
        )
    indices = _dsa_sparse_indices(
        torch, tokens=tokens, kv_heads=1, seq_len=geom.max_kv, dsa_topk=topk,
        int32_dt=torch.int32, device=device,
    )
    return lambda: op(
        query=q, key=cache, value=cache, sparse_indices=indices, scale_value=1.0 / math.sqrt(head_dim),
        block_table=table, actual_seq_lengths_query=q_lens, actual_seq_lengths_kv=kv_lens,
        sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND", sparse_mode=3, attention_mode=2,
        return_softmax_lse=False,
    )
