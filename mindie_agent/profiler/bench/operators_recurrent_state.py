# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused GDN and KDA recurrent-state benchmark builders.

[Role]
  Prepare the query, sequence offsets and state pools used by the fused
  GDN and KDA kernels and enqueue their declared shapes.

[Invariants]
  Budget enforcement preserves the planned token and head counts. Indexed
  recurrent cases keep one sequence-length entry per logical request.
  3D/4D and v2 canonical_key recurrent cases never silently fall back to
  8 heads when head geometry is missing or unparseable, and recurrent state
  defaults to FP32 unless an explicit low-precision state dtype is declared.

[Timeouts & Locks]
  Allocates inputs before timing. Takes no locks.

[Side-Effect Policy]
  Allocates only on the caller's admitted device.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mindie_agent.profiler.sources.events import ProfilerUsageError

from .operators_common import (
    BFLOAT16,
    FLOAT32,
    INT32,
    INT64,
    OP_CFG,
    _lazy_module,
    charge_alloc_bytes,
    check_alloc_bytes,
    cold_ring_slot_count,
    device_of,
    device_values,
    dim_int,
    element_bytes,
    ensure_triton_device_properties,
    ones,
    raise_unmodeled,
    record_actual_shape,
    require_declared_dtype,
    require_kernel,
    require_npu_surface,
    resolve_case_dtype,
    resolve_op,
    shape_of,
    slice_ring_tensors,
    torch_dtype,
    wrap_ring_step,
    zeros,
)
from .operators_kv_cache import ensure_cann_ext_loaded


def _filled(torch: Any, dims: Sequence[int], val: float, *, dtype: Any, device: str) -> Any:
    t = ones(torch, *dims, dtype=dtype, device=device)
    if callable(getattr(t, "fill_", None)):
        t.fill_(val)
    return t


_KDA_MODULES = ("vllm_ascend.ops.triton.kda", "vllm_ascend.ops.triton.kda.kda")
_GDN_FLA_MODULES = ("fla.ops.gated_delta_rule",)
_FLA_NPU_MODULES = ("fla_npu.ops.ascendc",)
_QKV_TENSOR_COUNT = int(OP_CFG["binary_io_tensor_count"])
_RANK_2D = 2
_RANK_3D = int(OP_CFG["binary_io_tensor_count"])
_RANK_4D = int(OP_CFG["sim_batch_mla_min_stride_rank"])
_FP32_BYTES = int(OP_CFG["float32_element_bytes"])
_MAX_RECURRENT_HEADS = int(OP_CFG["attention_head_dim"]) * 2
_RECURRENT_GDN_MAX_SEQ_LEN = int(OP_CFG["recurrent_gdn_max_seq_len"])
_FLA_NPU_RECURRENT_HEAD_DIM = 128
_HEAD_COUNT_KEYS = ("heads", "num_heads", "v_heads", "value_heads", "k_heads", "key_heads")
_EXPLICIT_HEAD_DIM_KEYS = ("head_dim", "dv", "dk", "value_head_dim", "key_head_dim")
_HEAD_DIM_KEYS = (*_EXPLICIT_HEAD_DIM_KEYS, "width")
_BNSD_LAYOUTS = frozenset({"BNSD", "BHSD", "BHTD"})
_BSND_LAYOUTS = frozenset({"BSND", "BSHD", "BTHD"})
_STATE_DTYPE_MAP: dict[str, tuple[str, str]] = {
    "bf16": ("bf16", BFLOAT16),
    "bfloat16": ("bf16", BFLOAT16),
    "fp16": ("fp16", "float16"),
    "float16": ("fp16", "float16"),
    "fp32": ("fp32", FLOAT32),
    "float32": ("fp32", FLOAT32),
}
_FLA_NPU_SUBOPS = frozenset({
    "npu_chunk_gated_delta_rule_fwd_prepare",
    "npu_chunk_fwd_h",
    "npu_chunk_gated_delta_rule_fwd_h",
    "npu_chunk_fwd_o",
    "npu_chunk_kda_fwd_prepare",
    "npu_chunk_kda_fwd_finalize",
    "npu_recompute_w_u_fwd",
})


@dataclass(frozen=True)
class _RecurrentGeom:
    tokens: int
    heads: int
    head_dim: int
    eff_tokens: int
    eff_heads: int
    eff_head_dim: int
    heads_from_strides: bool
    matched_head_key: str | None


def _pos_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _canonical_maps(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    ckey = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    ck_shapes = ckey.get("canonical_shapes") if isinstance(ckey.get("canonical_shapes"), Mapping) else {}
    ck_attrs = ckey.get("op_attrs") if isinstance(ckey.get("op_attrs"), Mapping) else {}
    meta = (context or {}).get("_case_meta") if isinstance(context, Mapping) else None
    case_meta = meta if isinstance(meta, Mapping) else {}
    return ckey, ck_shapes, ck_attrs, case_meta


def _is_structured_v2_case(case: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> bool:
    ckey, _ck_shapes, _ck_attrs, case_meta = _canonical_maps(case, context)
    if ckey:
        return True
    meta_ckey = case_meta.get("canonical_key")
    return isinstance(meta_ckey, Mapping) and bool(meta_ckey)


def _extract_input_strides(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> tuple[Sequence[Any] | None, bool]:
    ckey, _ck_shapes, _ck_attrs, case_meta = _canonical_maps(case, context)
    for source in (case.get("strides"), ckey.get("strides"), case_meta.get("strides")):
        if isinstance(source, Mapping) and "input" in source:
            raw = source.get("input")
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
                return raw, True
            return None, True
    return None, False


def _extract_input_layout(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> str:
    ckey, _ck_shapes, _ck_attrs, _case_meta = _canonical_maps(case, context)
    for layouts in (case.get("layouts"), ckey.get("layouts")):
        if isinstance(layouts, Mapping) and layouts.get("input"):
            return str(layouts["input"]).strip().upper()
    return str(case.get("layout") or "").strip().upper()


def _extract_explicit_int(
    sources: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    *,
    strict_invalid_error: str | None = None,
) -> tuple[int | None, str | None]:
    for source in sources:
        for key in keys:
            if key not in source:
                continue
            raw = source.get(key)
            if raw is None:
                continue
            parsed = _pos_int(raw)
            if parsed is not None:
                return parsed, key
            if strict_invalid_error:
                raise ProfilerUsageError(f"{strict_invalid_error}: {key}={raw!r}")
    return None, None


def _extract_explicit_heads(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> tuple[int | None, str | None]:
    _ckey, ck_shapes, ck_attrs, case_meta = _canonical_maps(case, context)
    return _extract_explicit_int(
        (shape, case, ck_shapes, ck_attrs, case_meta),
        _HEAD_COUNT_KEYS,
        strict_invalid_error="bench_recurrent_heads_invalid",
    )


def _parse_pos_strides(raw: Sequence[Any]) -> tuple[int, ...] | None:
    parsed: list[int] = []
    for item in raw:
        val = _pos_int(item)
        if val is None:
            return None
        parsed.append(val)
    return tuple(parsed)


def _normalize_dtype_name(dtype: Any) -> str:
    return str(dtype).strip().lower().removeprefix("torch.")


def _resolve_state_dtype_spec(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> tuple[str, str, int]:
    """Resolve recurrent/SSM state dtype, using FP32 only when no field declares it."""
    ckey, ck_shapes, ck_attrs, case_meta = _canonical_maps(case, context)
    sources = (
        ("shape", shape, "state_dtype"),
        ("case", case, "state_dtype"),
        ("case.dtypes", case.get("dtypes"), "state"),
        ("canonical_key.dtypes", ckey.get("dtypes"), "state"),
        ("canonical_key.canonical_shapes", ck_shapes, "state_dtype"),
        ("canonical_key.op_attrs", ck_attrs, "state_dtype"),
        ("case_meta.dtypes", case_meta.get("dtypes"), "state"),
        ("case_meta", case_meta, "state_dtype"),
    )
    chosen: tuple[str, str] | None = None
    for location, source, key in sources:
        if not isinstance(source, Mapping) or key not in source:
            continue
        raw = source[key]
        resolved = _STATE_DTYPE_MAP.get(_normalize_dtype_name(raw))
        if resolved is None:
            raise ProfilerUsageError(f"bench_state_dtype_invalid: {location}.{key}={raw!r}")
        if chosen is not None and resolved != chosen:
            raise ProfilerUsageError(
                f"bench_state_dtype_conflict: {location}.{key}={raw!r} conflicts with {chosen[0]}"
            )
        chosen = resolved
    label, torch_name = chosen if chosen is not None else _STATE_DTYPE_MAP["fp32"]
    return label, torch_name, element_bytes(torch_name)


def _resolve_state_dtype(
    torch: Any,
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    builder: str,
    upstream_abi: str,
) -> tuple[str, Any, int]:
    label, torch_name, _ = _resolve_state_dtype_spec(case, shape, context)
    resolved_dt = torch_dtype(torch, torch_name)
    if _STATE_DTYPE_MAP.get(_normalize_dtype_name(resolved_dt)) != (label, torch_name):
        raise_unmodeled(
            case, builder=builder, upstream_abi=upstream_abi,
            reason=f"state_runtime_dtype_unavailable: {torch_name} (resolved {resolved_dt!r})",
            context=context,
        )
    return label, resolved_dt, element_bytes(resolved_dt)


def _alias_shape_fields(shape: Mapping[str, Any], heads: int) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    for key in _HEAD_COUNT_KEYS:
        if key != "heads" and key in shape:
            val = _pos_int(shape.get(key))
            extra[key] = val if val is not None else heads
    for key in _EXPLICIT_HEAD_DIM_KEYS:
        if key != "head_dim" and key in shape:
            val = _pos_int(shape.get(key))
            if val is not None:
                extra[key] = val
    return extra


def _decode_stride_dims(
    raw_stride: Sequence[Any],
    *,
    tokens: int,
    is_gdn_recurrent: bool,
    layout: str,
) -> tuple[int, int, int] | None:
    """Decode contiguous 3D ``(T, H, D)`` or 4D state/sequence strides into ``(eff_t, eff_h, stride_d)``."""
    vals = _parse_pos_strides(raw_stride)
    if vals is None:
        return None
    rank = len(vals)
    if rank == _RANK_3D:
        s0, s1, s2 = vals
        if s2 == 1 and s0 >= s1 and s0 % s1 == 0:
            cand_h = s0 // s1
            if 1 <= cand_h <= _MAX_RECURRENT_HEADS:
                return tokens, cand_h, s1
        return None
    if rank != _RANK_4D:
        return None
    s0, s1, s2, s3 = vals
    if s3 != 1 or s1 < s2 or s1 % s2 != 0 or s0 < s1 or s0 % s1 != 0:
        return None
    d1, d2, d3 = s0 // s1, s1 // s2, s2
    chunk_sz = int(OP_CFG["chunk_size_default"])
    if layout in _BNSD_LAYOUTS:
        return ((d2 if tokens == 1 else tokens), d1, d3) if 1 <= d1 <= _MAX_RECURRENT_HEADS else None
    if layout in _BSND_LAYOUTS:
        return ((d1 if tokens == 1 else tokens), d2, d3) if 1 <= d2 <= _MAX_RECURRENT_HEADS else None
    if is_gdn_recurrent:
        if d2 == d3 and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        if tokens > 1 and d1 == tokens and 1 <= d2 <= _MAX_RECURRENT_HEADS:
            return tokens, d2, d3
        if tokens > 1 and d2 == tokens and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        if d1 > _MAX_RECURRENT_HEADS and 1 <= d2 <= _MAX_RECURRENT_HEADS:
            return (d1 if tokens == 1 else tokens), d2, d3
        if d2 > _MAX_RECURRENT_HEADS and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return (d2 if tokens == 1 else tokens), d1, d3
        if 1 <= d2 <= _MAX_RECURRENT_HEADS:
            return (d1 if tokens == 1 else tokens), d2, d3
        return None
    if tokens > 1:
        if d1 == tokens and d2 != d3 and 1 <= d2 <= _MAX_RECURRENT_HEADS:
            return tokens, d2, d3
        if d2 == tokens and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        if d2 == d3 and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        if d1 > _MAX_RECURRENT_HEADS and 1 <= d2 <= _MAX_RECURRENT_HEADS:
            return tokens, d2, d3
        if d2 > _MAX_RECURRENT_HEADS and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        if d2 >= chunk_sz and d1 <= d2 and 1 <= d1 <= _MAX_RECURRENT_HEADS:
            return tokens, d1, d3
        return (tokens, d2, d3) if 1 <= d2 <= _MAX_RECURRENT_HEADS else None
    if d1 > _MAX_RECURRENT_HEADS and 1 <= d2 <= _MAX_RECURRENT_HEADS:
        return d1, d2, d3
    if d2 > _MAX_RECURRENT_HEADS and 1 <= d1 <= _MAX_RECURRENT_HEADS:
        return d2, d1, d3
    if d1 > _MAX_RECURRENT_HEADS or d2 > _MAX_RECURRENT_HEADS:
        return None
    if d2 >= chunk_sz and d1 <= d2:
        return d2, d1, d3
    return d1, d2, d3


def _resolve_recurrent_geometry(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
    *,
    is_gdn_recurrent: bool,
) -> _RecurrentGeom:
    """Resolve real recurrent ``(tokens, heads, head_dim)`` with fail-closed 3D/4D guards."""
    tokens = dim_int(shape, "tokens")
    _ckey, ck_shapes, ck_attrs, _case_meta = _canonical_maps(case, context)
    explicit_heads, matched_head_key = _extract_explicit_heads(case, shape, context)
    explicit_hd, matched_hd_key = _extract_explicit_int(
        (shape, case, ck_shapes, ck_attrs), _HEAD_DIM_KEYS
    )
    head_dim = explicit_hd if explicit_hd is not None else int(OP_CFG["attention_head_dim"])

    eff_tokens, eff_head_dim = tokens, head_dim
    eff_heads: int | None = explicit_heads
    heads_from_strides = False

    raw_stride, has_input_stride = _extract_input_strides(case, context)
    layout = _extract_input_layout(case, context)
    stride_rank = len(raw_stride) if raw_stride is not None else 0

    if raw_stride is not None and stride_rank >= _RANK_3D:
        decoded = _decode_stride_dims(
            raw_stride, tokens=tokens, is_gdn_recurrent=is_gdn_recurrent, layout=layout
        )
        if decoded is None:
            if explicit_heads is None:
                raise ProfilerUsageError(
                    f"bench_recurrent_heads_unresolved: invalid {stride_rank}D input strides"
                )
        else:
            st_tokens, st_heads, st_hd = decoded
            if explicit_heads is None:
                eff_heads = st_heads
                eff_tokens = st_tokens
                heads_from_strides = True
            elif not is_gdn_recurrent and tokens == 1 and st_tokens > 1 and st_heads == explicit_heads:
                eff_tokens = st_tokens
            if st_hd > 0 and (
                matched_hd_key is None
                or (matched_hd_key == "width" and (head_dim == 1 or head_dim % st_hd == 0))
            ):
                eff_head_dim = st_hd
    elif has_input_stride and raw_stride is None and explicit_heads is None:
        raise ProfilerUsageError("bench_recurrent_heads_unresolved: malformed input strides")

    if eff_heads is None:
        local = case.get("local_shape")
        if (
            isinstance(local, Sequence) and not isinstance(local, (str, bytes, bytearray))
            and len(local) in {_RANK_3D, _RANK_4D}
        ):
            h_idx = _RANK_2D if (len(local) == _RANK_4D and layout in _BSND_LAYOUTS) else 1
            loc_h = _pos_int(local[h_idx])
            if loc_h is None:
                raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid local_shape head dimension")
            eff_heads = loc_h
            heads_from_strides = True

    if eff_heads is None:
        if _is_structured_v2_case(case, context):
            raise ProfilerUsageError(
                "bench_recurrent_heads_unresolved: v2 canonical_key missing explicit heads and valid 3D/4D strides"
            )
        eff_heads = int(OP_CFG["topk_gating_default"])

    heads = explicit_heads if explicit_heads is not None else eff_heads
    return _RecurrentGeom(
        tokens=tokens,
        heads=heads,
        head_dim=head_dim,
        eff_tokens=eff_tokens,
        eff_heads=eff_heads,
        eff_head_dim=eff_head_dim,
        heads_from_strides=heads_from_strides,
        matched_head_key=matched_head_key,
    )


def _infer_recurrent_dims(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    is_gdn_recurrent: bool,
    context: Mapping[str, Any] | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(tokens, heads, head_dim, eff_tokens, eff_heads, eff_head_dim)``.

    Resolves explicit head aliases (``heads``/``num_heads``/``v_heads``/``k_heads``/
    ``value_heads``/``key_heads``) and 3D/4D ``strides["input"]`` without clamping
    real head counts or silently degrading structured 3D/4D cases to 8 heads.
    """
    geom = _resolve_recurrent_geometry(case, shape, context, is_gdn_recurrent=is_gdn_recurrent)
    return (
        geom.tokens,
        geom.heads,
        geom.head_dim,
        geom.eff_tokens,
        geom.eff_heads,
        geom.eff_head_dim,
    )


def _indexed_kda_buffer_bytes(
    tokens: int,
    batch: int,
    heads: int,
    head_dim: int,
    state_len: int,
    dtype: str,
    *,
    state_eb: int,
) -> tuple[int, int]:
    """Return shared state, gate and metadata bytes, and one Q/K/V/output size."""
    token_heads = tokens * heads
    fp32_bytes = element_bytes(FLOAT32)
    dtype_bytes = element_bytes(dtype)
    state_bytes = state_len * heads * head_dim * head_dim * state_eb
    gate_bytes = token_heads * head_dim * fp32_bytes
    beta_bytes = token_heads * dtype_bytes
    offsets_bytes = (batch + 1) * element_bytes(INT32)
    indices_bytes = tokens * element_bytes(INT64)
    shared_bytes = state_bytes + gate_bytes + beta_bytes + offsets_bytes + indices_bytes
    return shared_bytes, token_heads * head_dim * dtype_bytes


def indexed_kda_working_set_bytes(
    tokens: int,
    batch: int,
    heads: int,
    head_dim: int,
    state_len: int,
    dtype: str,
    *,
    state_dtype: str = FLOAT32,
) -> int:
    shared_bytes, tensor_bytes = _indexed_kda_buffer_bytes(
        tokens, batch, heads, head_dim, state_len, dtype, state_eb=element_bytes(state_dtype)
    )
    return shared_bytes + (_QKV_TENSOR_COUNT + 1) * tensor_bytes


def _resolve_fla_npu_recurrent_gdn(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Any:
    """Prefer ``fla_npu.ops.ascendc.npu_recurrent_gated_delta_rule`` on live NPU.

    Honors ``op_overrides``/``extra_ops`` and ``DEV-ZERO-CTX`` (``_lazy_module``
    skips real imports for stub torch objects unless ``extra_modules`` injects
    ``fla_npu.ops.ascendc`` explicitly).
    """
    if str(case.get("op") or "").strip() in {
        "npu_recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule",
    }:
        return None
    for table_key in ("op_overrides", "extra_ops"):
        overrides = context.get(table_key)
        if isinstance(overrides, Mapping) and any(
            callable(overrides.get(k))
            for k in ("npu_recurrent_gated_delta_rule", "recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule")
        ):
            return None
    mod = _lazy_module("fla_npu.ops.ascendc", {**context, "torch": torch})
    if mod is None:
        return None
    for attr in ("npu_recurrent_gated_delta_rule", "recurrent_gated_delta_rule"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    return None


def _recurrent_gdn_metadata(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], *,
    builder: str, upstream_abi: str, seq_lens: Sequence[int], indices: Sequence[int],
    state_dtype: str, head_dim: int, fla_npu: bool, device: str,
) -> dict[str, Any]:
    if fla_npu and (state_dtype not in {"bf16", "fp32"} or head_dim != _FLA_NPU_RECURRENT_HEAD_DIM):
        raise_unmodeled(
            case, builder=builder, upstream_abi=upstream_abi,
            reason=f"fla_npu_recurrent_geometry_unsupported:state_dtype={state_dtype}:head_dim={head_dim}",
            context=context,
        )
    int32_dt = resolve_case_dtype(torch, {"dtype": INT32})
    lengths = [0, *seq_lens] if fla_npu else seq_lens
    metadata = {
        "actual_seq_lengths": device_values(torch, lengths, dtype=int32_dt, device=device),
        "ssm_state_indices": device_values(torch, indices, dtype=int32_dt, device=device),
    }
    if max(seq_lens) > 1:
        # The native speculative ABI takes one accepted-token count per request,
        # including at its maximum sequence length of eight.
        metadata["num_accepted_tokens"] = device_values(
            torch, [1] * len(seq_lens), dtype=int32_dt, device=device,
        )
    return metadata


def _build_indexed_recurrent(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], *,
    builder: str, upstream_abi: str,
) -> Callable[[], Any]:
    """Use the indexed state-pool ABI for the declared batch and q length."""
    shape, device = shape_of(case), device_of(context)
    batch, q_len = dim_int(shape, "sequences"), dim_int(shape, "q_len")
    tokens, state_len = dim_int(shape, "tokens"), dim_int(shape, "state_len")
    geom = _resolve_recurrent_geometry(
        case, shape, context, is_gdn_recurrent=(builder != "fused_recurrent_kda")
    )
    heads, head_dim = geom.eff_heads, geom.eff_head_dim
    kda = builder == "fused_recurrent_kda"
    if tokens != batch * q_len or state_len < tokens or (kda and state_len == tokens):
        raise ProfilerUsageError("bench_recurrent_state_shape_invalid")
    fla_gdn = False
    fla_npu_op: Any = None
    if kda:
        require_npu_surface(torch, case, context, builder=builder, upstream_abi=upstream_abi)
        for module_name in _KDA_MODULES:
            module = _lazy_module(module_name, {**context, "torch": torch})
            op = getattr(module, builder, None)
            if callable(op):
                ensure_triton_device_properties(torch, context)
                break
        else:
            raise_unmodeled(case, builder=builder, upstream_abi=upstream_abi,
                            reason="missing_kernel:vllm_ascend.fused_recurrent_kda",
                            candidates=(builder,), context=context)
    elif q_len > _RECURRENT_GDN_MAX_SEQ_LEN:
        require_npu_surface(torch, case, context, builder=builder, upstream_abi=upstream_abi)
        explicit_native = str(case.get("op") or "").strip() == "npu_recurrent_gated_delta_rule"
        op = (
            None
            if explicit_native
            else resolve_op(
                torch, "fused_recurrent_gated_delta_rule",
                context=context, extra_modules=_GDN_FLA_MODULES, allow_torch_attr=False,
            )
        )
        if not callable(op):
            raise_unmodeled(
                case, builder=builder, upstream_abi=upstream_abi,
                reason=f"recurrent_gdn_seq_len_exceeds_native_limit:{q_len}>{_RECURRENT_GDN_MAX_SEQ_LEN}",
                candidates=("fused_recurrent_gated_delta_rule",), context=context,
            )
        fla_gdn = True
    else:
        fla_npu_op = _resolve_fla_npu_recurrent_gdn(torch, case, context)
        if callable(fla_npu_op):
            op = fla_npu_op
        else:
            op = require_kernel(torch, case, context, ("npu_recurrent_gated_delta_rule",),
                                builder=builder, upstream_abi=upstream_abi)
    dtype_name = require_declared_dtype(case)
    if not kda and not fla_gdn:
        # The native and fla_npu TND entry points read BF16 Q/K/V and beta.
        dtype_name = BFLOAT16
    dtype = resolve_case_dtype(torch, {"dtype": dtype_name})
    fp32 = getattr(torch, FLOAT32, dtype)
    state_dtype_name, state_dt, state_eb = _resolve_state_dtype(
        torch, case, shape, context, builder=builder, upstream_abi=upstream_abi
    )
    # Keep the reserved slot when space permits. A native pool can have exactly T slots.
    first_slot = int(state_len > tokens)
    indices = [first_slot + idx * (state_len - first_slot) // tokens for idx in range(tokens)]
    metadata: dict[str, Any] = {}
    if not kda and not fla_gdn:
        fla_npu = callable(fla_npu_op) or op.__module__.startswith("fla_npu")
        metadata = _recurrent_gdn_metadata(
            torch, case, context, builder=builder, upstream_abi=upstream_abi,
            seq_lens=[q_len] * batch, indices=indices, state_dtype=state_dtype_name,
            head_dim=head_dim, device=device, fla_npu=fla_npu,
        )
    dims = (1, tokens, heads, head_dim) if (kda or fla_gdn) else (tokens, heads, head_dim)
    slot_bytes = tokens * heads * head_dim * element_bytes(dtype_name) * _QKV_TENSOR_COUNT
    slots = cold_ring_slot_count(case, context, slot_bytes)
    if kda:
        shared_bytes, output_bytes = _indexed_kda_buffer_bytes(
            tokens, batch, heads, head_dim, state_len, dtype_name, state_eb=state_eb
        )
        # Outputs rotate with the inputs. The final state aliases the state pool.
        charge_alloc_bytes(context, shared_bytes + slots * output_bytes,
                           reason="indexed KDA state, metadata and outputs")
        ring_allocated = bool(getattr(context.get("ring"), "allocated", False))
        arena = context.get("_ring_arena") or {}
        if not ring_allocated or (not context.get("hot") and arena.get("max_ring_fit", 0) < slots):
            check_alloc_bytes(context, slots * slot_bytes, reason="indexed KDA operand buffers")
    else:
        state_bytes = state_len * heads * head_dim * head_dim * state_eb
        charge_alloc_bytes(context, state_bytes, reason="recurrent state pool")
    q, k, v = (
        slice_ring_tensors(torch, context, num_slots=slots, dims=dims, dtype=dtype,
                           dtype_name=dtype_name, device=device)
        for _ in ("query", "key", "value")
    )
    state = zeros(torch, state_len, heads, head_dim, head_dim, dtype=state_dt, device=device)
    rec_extra = _alias_shape_fields(shape, heads)
    if "width" in shape:
        rec_extra["width"] = dim_int(shape, "width", geom.head_dim)
    if geom.heads_from_strides:
        rec_extra["eff_heads"] = heads
    if head_dim != geom.head_dim:
        rec_extra["eff_head_dim"] = head_dim
    record_actual_shape(
        context,
        sequences=batch,
        q_len=q_len,
        tokens=tokens,
        state_len=state_len,
        heads=heads,
        head_dim=geom.head_dim,
        state_dtype=_verified_state_dtype(state, state_dtype_name),
        state_shape=list(state.shape),
        actual_executed_shape=list(dims),
        **rec_extra,
    )
    gate = _filled(torch, dims if kda else dims[:-1], float(OP_CFG["recurrent_gate_init"]),
                   dtype=fp32, device=device)
    beta = _filled(torch, dims[:-1], float(OP_CFG["recurrent_beta_init"]), dtype=dtype, device=device)
    int32 = getattr(torch, INT32, None)
    scale = 1.0 / math.sqrt(head_dim)
    if kda:
        offsets = device_values(torch, list(range(0, tokens + 1, q_len)), dtype=int32, device=device)
        index_grid = [indices[start:start + q_len] for start in range(0, tokens, q_len)]
        state_idx = device_values(torch, index_grid, dtype=getattr(torch, INT64, None), device=device)
        return wrap_ring_step(slots, lambda s: op(
            q[s], k[s], v[s], gate, beta, scale=scale, initial_state=state,
            cu_seqlens=offsets, ssm_state_indices=state_idx, inplace_final_state=True,
            use_qk_l2norm_in_kernel=False,
        ), retain_outputs=True)
    if fla_gdn:
        offsets = device_values(torch, list(range(0, tokens + 1, q_len)), dtype=int32, device=device)
        index_grid = [indices[start:start + q_len] for start in range(0, tokens, q_len)]
        state_idx = device_values(torch, index_grid, dtype=int32, device=device)
        accepted = device_values(torch, [1] * batch, dtype=int32, device=device)
        return wrap_ring_step(slots, lambda s: op(
            q=q[s], k=k[s], v=v[s], g=gate, beta=beta, scale=scale, initial_state=state,
            inplace_final_state=True, cu_seqlens=offsets, ssm_state_indices=state_idx,
            num_accepted_tokens=accepted,
        ), retain_outputs=True)
    return wrap_ring_step(slots, lambda s: op(
        q[s], k[s], v[s], state, g=gate, beta=beta, scale=scale, **metadata,
    ), retain_outputs=True)


def _tensor_dtype_name(tensor: Any) -> str:
    raw = _normalize_dtype_name(getattr(tensor, "dtype", ""))
    spec = _STATE_DTYPE_MAP.get(raw)
    return spec[0] if spec is not None else raw


def _verified_state_dtype(tensor: Any, expected: str) -> str:
    actual = _tensor_dtype_name(tensor)
    if actual != expected:
        raise ProfilerUsageError(f"bench_state_dtype_mismatch: expected {expected}, got {actual!r}")
    return actual


def _chunk_kda_beta_dtype(dtype: str) -> str:
    # The native CANN binding accepts BF16 or FP32 beta for either QKV dtype.
    if dtype in {"fp16", "float16"}:
        return FLOAT32
    if dtype in {"bf16", BFLOAT16}:
        return dtype
    raise ProfilerUsageError(f"bench_chunk_kda_dtype_unsupported: {dtype}")


def _chunk_kda_operands(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> tuple[tuple[int, int, int, int], str, str]:
    shape = shape_of(case)
    geom = _resolve_recurrent_geometry(case, shape, context, is_gdn_recurrent=False)
    dtype = require_declared_dtype(case).lower()
    return (1, geom.eff_tokens, geom.eff_heads, geom.eff_head_dim), dtype, _chunk_kda_beta_dtype(dtype)


def _chunk_kda_buffer_bytes(
    dims: tuple[int, int, int, int],
    dtype: str,
    beta_dtype: str,
    *,
    state_eb: int,
) -> tuple[int, int, int]:
    """Return shared input bytes, one Q/K/V/output size, and peak provider bytes."""
    batch, tokens, heads, head_dim = dims
    dtype_bytes, fp32_bytes = element_bytes(dtype), element_bytes(FLOAT32)
    token_heads = batch * tokens * heads
    tensor_bytes = token_heads * head_dim * dtype_bytes
    gate_bytes = token_heads * head_dim * fp32_bytes
    state_elements = batch * heads * head_dim * head_dim
    shared_bytes = gate_bytes + state_elements * state_eb + token_heads * element_bytes(beta_dtype)

    # vllm-ascend chunk_kda_fwd uses FLA_CHUNK_SIZE and fixed-length,
    # contiguous inputs here. L2 normalization and final-state output are off.
    chunk_size = int(OP_CFG["chunk_size_default"])
    chunks = -(-tokens // chunk_size)
    gram_elements = token_heads * chunk_size
    gram_bytes = gram_elements * fp32_bytes  # Each of A and Aqk.
    inverse_bytes = gram_elements * dtype_bytes
    w_bytes = u_bytes = kg_bytes = v_new_bytes = tensor_bytes
    wy_bytes = w_bytes + u_bytes + kg_bytes
    history_bytes = chunks * state_elements * dtype_bytes
    # The scaled FP32 gate remains live across all stages. The output aliases
    # V in vllm-ascend. Allow a separate output for the other bindings.
    workspace_bytes = gate_bytes + max(
        gate_bytes,  # Unscaled cumsum during the out-of-place multiply.
        2 * gram_bytes + inverse_bytes,  # Triangular solve.
        gram_bytes + inverse_bytes + wy_bytes,  # WY recomputation before del A.
        gram_bytes + wy_bytes + history_bytes + v_new_bytes,  # State update.
        gram_bytes + history_bytes + v_new_bytes + tensor_bytes,  # Output.
    )
    return shared_bytes, tensor_bytes, workspace_bytes


def chunk_kda_working_set_bytes(case: Mapping[str, Any]) -> int:
    shape = shape_of(case)
    _, _, state_eb = _resolve_state_dtype_spec(case, shape)
    shared_bytes, tensor_bytes, workspace_bytes = _chunk_kda_buffer_bytes(
        *_chunk_kda_operands(case), state_eb=state_eb
    )
    return shared_bytes + _QKV_TENSOR_COUNT * tensor_bytes + workspace_bytes


def _build_chunk_kda(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], op: Callable[..., Any],
) -> Callable[[], Any]:
    device = device_of(context)
    shape = shape_of(case)
    op_mod = str(getattr(op, "__module__", ""))
    if op_mod.startswith("cann_ops_transformer"):
        ensure_cann_ext_loaded(
            torch,
            "chunk_kda_fwd",
            "cann_ops_transformer.ops.linear_attention.chunk_kda_fwd.chunk_kda_fwd",
            "chunk_kda_fwd_op_builder",
            context,
        )
    geom = _resolve_recurrent_geometry(case, shape, context, is_gdn_recurrent=False)
    batch = 1
    tokens, head_dim = geom.tokens, geom.head_dim
    eff_tokens, eff_heads, eff_head_dim = geom.eff_tokens, geom.eff_heads, geom.eff_head_dim
    dtype_name = require_declared_dtype(case).lower()
    beta_dtype_name = _chunk_kda_beta_dtype(dtype_name)
    is_fla_npu = op_mod.startswith("fla_npu")
    if is_fla_npu:
        rope_dim = int(OP_CFG["mla_rope_dim"])
        canon_hd = int(OP_CFG["attention_head_dim"])
        eff_head_dim = rope_dim if eff_head_dim <= rope_dim else canon_hd
        beta_dtype_name = FLOAT32
    exec_dims = (batch, eff_tokens, eff_heads, eff_head_dim)
    dtype = resolve_case_dtype(torch, case)
    state_dtype_name, state_dt, state_eb = _resolve_state_dtype(
        torch, case, shape, context, builder="chunk_kda_fwd", upstream_abi="chunk_kda_fwd"
    )
    fp32 = resolve_case_dtype(torch, {"dtype": FLOAT32})
    beta_dtype = resolve_case_dtype(torch, {"dtype": beta_dtype_name})
    shared_bytes, tensor_bytes, workspace_bytes = _chunk_kda_buffer_bytes(
        exec_dims, dtype_name, beta_dtype_name, state_eb=state_eb
    )
    slot_bytes = _QKV_TENSOR_COUNT * tensor_bytes
    slots = cold_ring_slot_count(case, context, slot_bytes)
    # The ring wrapper may keep one output from each previously visited slot.
    persistent_bytes = shared_bytes + (slots - 1) * tensor_bytes
    ring_allocated = bool(getattr(context.get("ring"), "allocated", False))
    arena = context.get("_ring_arena") or {}
    if not ring_allocated or (not context.get("hot") and arena.get("max_ring_fit", 0) < slots):
        check_alloc_bytes(context, persistent_bytes + slots * slot_bytes,
                          reason="chunk KDA operands and workspace", workspace_bytes=workspace_bytes)
    charge_alloc_bytes(context, persistent_bytes, reason="chunk KDA shared operands and workspace",
                       workspace_bytes=workspace_bytes)
    q, k, v = (
        slice_ring_tensors(torch, context, num_slots=slots, dims=exec_dims, dtype=dtype,
                           dtype_name=dtype_name, device=device)
        for _ in ("query", "key", "value")
    )
    gate = _filled(torch, exec_dims, float(OP_CFG["recurrent_gate_init"]), dtype=fp32, device=device)
    beta = _filled(torch, exec_dims[:-1], float(OP_CFG["recurrent_beta_init"]), dtype=beta_dtype, device=device)
    state = zeros(torch, batch, eff_heads, eff_head_dim, eff_head_dim, dtype=state_dt, device=device)
    extra_kda = _alias_shape_fields(shape, eff_heads)
    if "width" in shape:
        extra_kda["width"] = dim_int(shape, "width", head_dim)
    if eff_tokens != tokens:
        extra_kda["eff_tokens"] = eff_tokens
    if geom.heads_from_strides:
        extra_kda["eff_heads"] = eff_heads
    if eff_head_dim != head_dim:
        extra_kda["eff_head_dim"] = eff_head_dim
    record_actual_shape(
        context,
        sequences=batch,
        tokens=batch * tokens,
        q_len=tokens,
        seq_len=tokens,
        heads=eff_heads,
        head_dim=head_dim,
        dtype=_tensor_dtype_name(q[0]),
        state_dtype=_verified_state_dtype(state, state_dtype_name),
        actual_executed_shape=list(exec_dims),
        **extra_kda,
    )
    for name, tensor in (
        ("q", q[0]), ("k", k[0]), ("v", v[0]), ("g", gate), ("beta", beta), ("state", state),
    ):
        record_actual_shape(
            context,
            **{f"{name}_shape": list(tensor.shape), f"{name}_dtype": _tensor_dtype_name(tensor)},
        )
    scale = 1.0 / math.sqrt(eff_head_dim)
    def operands(slot: int) -> dict[str, Any]:
        return {"q": q[slot], "k": k[slot], "v": v[slot], "g": gate, "beta": beta, "initial_state": state}

    if is_fla_npu:
        chunk_sz = int(OP_CFG["chunk_size_default"])
        return wrap_ring_step(slots, lambda s: op(
            q[s], k[s], v[s], gate, beta, scale, chunk_size=chunk_sz,
            layout="BSND", initial_state=state, output_final_state=False,
        ), retain_outputs=True, operands=operands)
    # Both provider entry points accept these arguments. The public wrapper's
    # additional normalization flag defaults to false, matching the raw fwd.
    return wrap_ring_step(slots, lambda s: op(
        q[s], k[s], v[s], gate, beta, scale=scale, initial_state=state, output_final_state=False,
    ), retain_outputs=True, operands=operands)


def _build_fla_npu_chunk_subop(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    resolved: str,
    geom: _RecurrentGeom,
    dtype: Any,
    fp32: Any,
    device: str,
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Build verified ``fla_npu.ops.ascendc`` GDN/KDA chunk sub-op step."""
    shape = shape_of(case)
    chunk_sz = int(OP_CFG["chunk_size_default"])
    canon_hd = int(OP_CFG["attention_head_dim"])
    # CANN 9.3.0 fla_npu chunk KDA/GDN sub-ops (incl. aclnnChunkKdaFwdPrepare &
    # aclnnChunkKdaFwdFinalize) strictly require K=V=128; plan shapes with width=64
    # encode chunk size BT, not head_dim, and fail EZ1001/161002 if clamped to 64.
    eff_hd = canon_hd
    eff_t = max(1, geom.eff_tokens)
    eff_heads = geom.eff_heads
    qkv_name = BFLOAT16
    qkv_dt = torch_dtype(torch, BFLOAT16) or dtype
    eb = element_bytes(qkv_name)
    extra_rec = _alias_shape_fields(shape, eff_heads)
    if "width" in shape:
        extra_rec["width"] = dim_int(shape, "width", geom.head_dim)
    if eff_t != geom.tokens:
        extra_rec["eff_tokens"] = eff_t
    if geom.heads_from_strides:
        extra_rec["eff_heads"] = eff_heads
    if eff_hd != geom.head_dim:
        extra_rec["eff_head_dim"] = eff_hd
    scale = 1.0 / math.sqrt(eff_hd)
    g_val = float(OP_CFG["recurrent_gate_init"])
    b_val = float(OP_CFG["recurrent_beta_init"])
    nt = max(1, -(-eff_t // chunk_sz))

    if resolved == "npu_chunk_kda_fwd_finalize":
        bnsd = (1, eff_heads, eff_t, eff_hd)
        aqk_dims = (1, eff_heads, eff_t, chunk_sz)
        h_dims = (1, nt, eff_heads, eff_hd, eff_hd)
        slots = cold_ring_slot_count(
            case, context, (2 * eff_t * eff_heads * eff_hd + eff_t * eff_heads * chunk_sz) * eb
        )
        qg = slice_ring_tensors(torch, context, num_slots=slots, dims=bnsd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        aqk = slice_ring_tensors(torch, context, num_slots=slots, dims=aqk_dims, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        v_new = slice_ring_tensors(torch, context, num_slots=slots, dims=bnsd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        charge_alloc_bytes(context, math.prod(h_dims) * eb)
        h_state = zeros(torch, *h_dims, dtype=qkv_dt, device=device)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
            actual_executed_shape=list(bnsd), state_dtype=_verified_state_dtype(h_state, "bf16"),
            state_shape=list(h_dims), **extra_rec,
        )
        return wrap_ring_step(slots, lambda s: op(qg[s], aqk[s], v_new[s], h_state, output_layout="BSND"), retain_outputs=True)

    if resolved == "npu_recompute_w_u_fwd":
        bsnd = (1, eff_t, eff_heads, eff_hd)
        a_dims = (1, eff_t, eff_heads, chunk_sz)
        slots = cold_ring_slot_count(
            case, context, (2 * eff_t * eff_heads * eff_hd + eff_t * eff_heads * chunk_sz) * eb
        )
        k_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        v_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        a_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=a_dims, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        charge_alloc_bytes(context, eff_t * eff_heads * _FP32_BYTES * 2)
        beta = _filled(torch, (1, eff_t, eff_heads), b_val, dtype=fp32, device=device)
        gated = _filled(torch, (1, eff_t, eff_heads), g_val, dtype=fp32, device=device)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
            actual_executed_shape=list(bsnd), dtype="bf16", **extra_rec,
        )
        return wrap_ring_step(slots, lambda s: op(k_ring[s], v_ring[s], beta, a_ring[s], chunk_sz, g=gated), retain_outputs=True)

    if resolved == "npu_chunk_kda_fwd_prepare":
        bsnd = (1, eff_t, eff_heads, eff_hd)
        slots = cold_ring_slot_count(case, context, eff_t * eff_heads * eff_hd * eb * _QKV_TENSOR_COUNT)
        q_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        k_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        v_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        charge_alloc_bytes(context, eff_t * eff_heads * (eff_hd + 1) * _FP32_BYTES)
        gated = _filled(torch, bsnd, g_val, dtype=fp32, device=device)
        beta = _filled(torch, (1, eff_t, eff_heads), b_val, dtype=fp32, device=device)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
            actual_executed_shape=list(bsnd), dtype="bf16", **extra_rec,
        )
        return wrap_ring_step(slots, lambda s: op(q_ring[s], k_ring[s], v_ring[s], gated, beta, scale, chunk_size=chunk_sz, layout="BSND"), retain_outputs=True)

    if resolved == "npu_chunk_gated_delta_rule_fwd_prepare":
        bsnd = (1, eff_t, eff_heads, eff_hd)
        slots = cold_ring_slot_count(case, context, eff_t * eff_heads * eff_hd * eb * _QKV_TENSOR_COUNT)
        q_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        k_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        v_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bsnd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        charge_alloc_bytes(context, eff_t * eff_heads * _FP32_BYTES * 2)
        gated = _filled(torch, (1, eff_t, eff_heads), g_val, dtype=fp32, device=device)
        beta = _filled(torch, (1, eff_t, eff_heads), b_val, dtype=fp32, device=device)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
            actual_executed_shape=list(bsnd), dtype="bf16", **extra_rec,
        )
        return wrap_ring_step(slots, lambda s: op(q_ring[s], k_ring[s], v_ring[s], gated, beta, chunk_size=chunk_sz), retain_outputs=True)

    # npu_chunk_fwd_h / npu_chunk_gated_delta_rule_fwd_h / npu_chunk_fwd_o (BNSD)
    bnsd = (1, eff_heads, eff_t, eff_hd)
    slots = cold_ring_slot_count(case, context, eff_t * eff_heads * eff_hd * eb * _QKV_TENSOR_COUNT)
    a_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bnsd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
    b_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bnsd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
    c_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=bnsd, dtype=qkv_dt, dtype_name=qkv_name, device=device)
    charge_alloc_bytes(context, eff_t * eff_heads * _FP32_BYTES)
    gated = _filled(torch, (1, eff_heads, eff_t), g_val, dtype=fp32, device=device)
    if resolved == "npu_chunk_fwd_o":
        h_dims = (1, nt, eff_heads, eff_hd, eff_hd)
        charge_alloc_bytes(context, math.prod(h_dims) * eb)
        h_state = zeros(torch, *h_dims, dtype=qkv_dt, device=device)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
            actual_executed_shape=list(bnsd), state_dtype=_verified_state_dtype(h_state, "bf16"),
            state_shape=list(h_dims), **extra_rec,
        )
        return wrap_ring_step(slots, lambda s: op(a_ring[s], b_ring[s], c_ring[s], h_state, scale, g=gated, chunk_size=chunk_sz, output_layout="BNSD"), retain_outputs=True)
    record_actual_shape(
        context, tokens=geom.tokens, heads=eff_heads, head_dim=geom.head_dim,
        actual_executed_shape=list(bnsd), dtype="bf16", **extra_rec,
    )
    return wrap_ring_step(slots, lambda s: op(a_ring[s], b_ring[s], c_ring[s], g=gated, chunk_size=chunk_sz), retain_outputs=True)


def _build_fused_gdn_gating(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    resolved: str,
    shape: Mapping[str, Any],
    dtype: Any,
    fp32: Any,
    device: str,
) -> Callable[[], Any]:
    tokens = dim_int(shape, "tokens")
    gdn_tokens = tokens
    explicit_heads, _ = _extract_explicit_heads(case, shape, context)
    width_val = _pos_int(shape.get("width"))
    raw_stride, has_input_stride = _extract_input_strides(case, context)
    gdn_heads: int | None = explicit_heads
    inferred_from_strides = False

    if raw_stride is not None and len(raw_stride) >= _RANK_3D:
        vals = _parse_pos_strides(raw_stride)
        valid_3d = (
            vals is not None
            and len(vals) == _RANK_3D
            and vals[2] == 1
            and vals[0] >= vals[1]
            and vals[0] % vals[1] == 0
            and 1 <= vals[1] <= _MAX_RECURRENT_HEADS
        )
        if not valid_3d:
            if explicit_heads is None:
                raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid fused_gdn_gating 3D strides")
        else:
            d1, d2 = vals[0] // vals[1], vals[1]
            if tokens == 1 and d1 > 1:
                gdn_tokens = d1
            if gdn_heads is None:
                gdn_heads = d2
                inferred_from_strides = True
    elif raw_stride is not None and len(raw_stride) == _RANK_2D:
        vals = _parse_pos_strides(raw_stride)
        if vals is not None and vals[1] == 1 and 1 <= vals[0] <= _MAX_RECURRENT_HEADS:
            if gdn_heads is None:
                gdn_heads = vals[0]
                inferred_from_strides = True
        elif explicit_heads is None:
            raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid fused_gdn_gating 2D strides")
    elif has_input_stride and raw_stride is None and explicit_heads is None:
        raise ProfilerUsageError("bench_recurrent_heads_unresolved: malformed fused_gdn_gating strides")

    if gdn_heads is None:
        if width_val is not None:
            gdn_heads = width_val
        elif _is_structured_v2_case(case, context):
            raise ProfilerUsageError(
                "bench_recurrent_heads_unresolved: fused_gdn_gating v2 canonical_key missing heads/width"
            )
        else:
            gdn_heads = int(OP_CFG["topk_gating_default"])

    dtype_name = require_declared_dtype(case)
    use_2d = resolved == "fused_gdn_gating_patch"
    if use_2d:
        ensure_triton_device_properties(torch, context)
    gdn_dims = (gdn_tokens, gdn_heads) if use_2d else (1, gdn_tokens, gdn_heads)
    rec_gdn = _alias_shape_fields(shape, gdn_heads)
    if "width" in shape:
        rec_gdn["width"] = dim_int(shape, "width", gdn_heads)
    if gdn_tokens != tokens:
        rec_gdn["eff_tokens"] = gdn_tokens
    if inferred_from_strides:
        rec_gdn["eff_heads"] = gdn_heads
    record_actual_shape(
        context,
        tokens=tokens,
        heads=gdn_heads,
        dtype=dtype_name,
        actual_executed_shape=list(gdn_dims),
        **rec_gdn,
    )
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, gdn_tokens * gdn_heads * (eb * _QKV_TENSOR_COUNT + _FP32_BYTES))
    a_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=gdn_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    b_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=gdn_dims, dtype=dtype,
        dtype_name=dtype_name, device=device, fill_ones=True,
    )
    charge_alloc_bytes(context, gdn_heads * _FP32_BYTES * 2, reason="fused_gdn_gating head params")
    a_log = zeros(torch, gdn_heads, dtype=fp32, device=device)
    dt_bias = zeros(torch, gdn_heads, dtype=fp32, device=device)
    return wrap_ring_step(slots, lambda s: op(a_log, a_ring[s], b_ring[s], dt_bias), retain_outputs=True)


def _build_tril_step(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    resolved: str,
    shape: Mapping[str, Any],
    geom: _RecurrentGeom,
    dtype: Any,
    fp32: Any,
    device: str,
) -> Callable[[], Any]:
    tile = dim_int(shape, "width", int(OP_CFG["tril_tile_dim"]))
    chunk_sz = int(OP_CFG["chunk_size_default"])
    eff_tokens, eff_heads = geom.eff_tokens, geom.eff_heads
    tril_extra = _alias_shape_fields(shape, eff_heads)
    if "width" in shape:
        tril_extra["width"] = tile
    if eff_tokens != geom.tokens:
        tril_extra["eff_tokens"] = eff_tokens
    if geom.heads_from_strides:
        tril_extra["eff_heads"] = eff_heads
    if resolved == "npu_solve_tri":
        dtype_name = require_declared_dtype(case).lower()
        if dtype_name not in {"bf16", BFLOAT16, "fp16", "float16"}:
            raise_unmodeled(
                case, builder="kda_triangular_solve", upstream_abi="npu_solve_tri",
                reason=f"npu_solve_tri_dtype_unsupported:{dtype_name}", candidates=(resolved,),
                context=context,
            )
        mat_dims = (1, eff_tokens, eff_heads, chunk_sz)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=tile,
            dtype=dtype_name, actual_executed_shape=list(mat_dims), **tril_extra,
        )
        slots = cold_ring_slot_count(case, context, eff_tokens * eff_heads * chunk_sz * element_bytes(dtype_name))
        mat = slice_ring_tensors(
            torch, context, num_slots=slots, dims=mat_dims,
            dtype=dtype, dtype_name=dtype_name, device=device,
        )
        return wrap_ring_step(slots, lambda s: op(mat[s], layout="bsnd"), retain_outputs=True)
    if resolved in {"solve_tril_kda", "solve_tril"}:
        ensure_triton_device_properties(torch, context)
        mat_dims = (1, eff_tokens, eff_heads, chunk_sz)
        record_actual_shape(
            context, tokens=geom.tokens, heads=eff_heads, head_dim=tile,
            dtype="fp32", actual_executed_shape=list(mat_dims), **tril_extra,
        )
        slots = cold_ring_slot_count(case, context, eff_tokens * eff_heads * chunk_sz * _FP32_BYTES)
        mat = slice_ring_tensors(
            torch, context, num_slots=slots, dims=mat_dims,
            dtype=fp32, dtype_name=FLOAT32, device=device,
        )
        return wrap_ring_step(slots, lambda s: op(mat[s]), retain_outputs=True)
    chunks = max(1, (eff_tokens + tile - 1) // tile)
    mat_dims_5d = (1, chunks, eff_heads, tile, tile)
    record_actual_shape(
        context, tokens=geom.tokens, heads=eff_heads, head_dim=tile,
        dtype="fp32", actual_executed_shape=list(mat_dims_5d), **tril_extra,
    )
    slots = cold_ring_slot_count(case, context, chunks * eff_heads * tile * tile * _FP32_BYTES)
    mat = slice_ring_tensors(
        torch, context, num_slots=slots, dims=mat_dims_5d,
        dtype=fp32, dtype_name=FLOAT32, device=device,
    )
    return wrap_ring_step(slots, lambda s: op(mat[s]), retain_outputs=True)


def _resolve_seq_lens(
    shape: Mapping[str, Any], *, run_tokens: int, is_gdn_recurrent: bool
) -> tuple[int, list[int], bool, bool]:
    has_seq = "sequences" in shape
    q_key = "length" if is_gdn_recurrent and "q_len" not in shape and "length" in shape else "q_len"
    has_q = q_key in shape
    if has_seq and has_q:
        batch = dim_int(shape, "sequences", 1)
        q_len = dim_int(shape, q_key, 1)
        if batch * q_len != run_tokens:
            raise ProfilerUsageError("bench_recurrent_state_shape_invalid")
        return batch, [q_len] * batch, has_seq, has_q
    if has_seq:
        batch = dim_int(shape, "sequences", 1)
        if batch > run_tokens:
            raise ProfilerUsageError("bench_recurrent_state_shape_invalid")
        base_q, rem_q = divmod(run_tokens, batch)
        return batch, [base_q + (1 if idx < rem_q else 0) for idx in range(batch)], has_seq, has_q
    if has_q:
        q_len = dim_int(shape, q_key, 1)
        if q_len > run_tokens or run_tokens % q_len != 0:
            raise ProfilerUsageError("bench_recurrent_state_shape_invalid")
        batch = run_tokens // q_len
        return batch, [q_len] * batch, has_seq, has_q
    batch = run_tokens if is_gdn_recurrent else 1
    seq_lens = [1] * run_tokens if is_gdn_recurrent else [run_tokens]
    return batch, seq_lens, has_seq, has_q


def recurrent_builder(
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
    extra_modules: Sequence[str],
    tril: bool = False,
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    """[Cohesive-Pipeline] Create GDN/KDA recurrent, chunk, gating, and tril bench builders."""
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        """[Cohesive-Pipeline] Dispatch GDN/KDA recurrent, chunk, gating and tril bench steps."""
        case_shape = shape_of(case)
        if (
            builder in {"recurrent_gated_delta_rule", "fused_recurrent_kda"}
            and "q_len" in case_shape
            and "state_len" in case_shape
        ):
            return _build_indexed_recurrent(torch, case, context, builder=builder, upstream_abi=upstream_abi)
        fla_npu_op: Any = None
        if builder in {"recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm"}:
            fla_npu_op = _resolve_fla_npu_recurrent_gdn(torch, case, context)
        if callable(fla_npu_op):
            op = fla_npu_op
            resolved = "npu_recurrent_gated_delta_rule"
        else:
            op = require_kernel(
                torch, case, context, candidates,
                builder=builder, upstream_abi=upstream_abi, extra_modules=extra_modules,
            )
            if builder == "chunk_kda_fwd":
                return _build_chunk_kda(torch, case, context, op)
            resolved = next((
                name for name in candidates
                if resolve_op(torch, name, context=context, extra_modules=extra_modules,
                              allow_torch_attr=False) is op
            ), str(getattr(op, "__name__", "") or ""))
        shape, device = case_shape, device_of(context)
        dtype = resolve_case_dtype(torch, case)
        fp32 = getattr(torch, FLOAT32, dtype)
        if builder == "fused_gdn_gating":
            return _build_fused_gdn_gating(
                torch, case, context, op,
                resolved=resolved, shape=shape, dtype=dtype, fp32=fp32, device=device,
            )
        is_gdn_recurrent = (
            resolved in {"recurrent_gated_delta_rule", "npu_recurrent_gated_delta_rule"}
            or resolved.startswith("npu_recurrent_gated_delta_rule")
            or builder in {"recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm"}
        )
        geom = _resolve_recurrent_geometry(case, shape, context, is_gdn_recurrent=is_gdn_recurrent)
        if tril:
            return _build_tril_step(
                torch, case, context, op,
                resolved=resolved, shape=shape, geom=geom, dtype=dtype, fp32=fp32, device=device,
            )
        if resolved in _FLA_NPU_SUBOPS:
            return _build_fla_npu_chunk_subop(
                torch, case, context, op,
                resolved=resolved, geom=geom, dtype=dtype, fp32=fp32, device=device,
            )
        chunk_op = (
            resolved.startswith("npu_chunk_gated_delta_rule")
            or builder == "chunk_gated_delta_rule"
        ) and "fwd_prepare" not in resolved
        fla_recurrent = is_gdn_recurrent and resolved == "fused_recurrent_gated_delta_rule"
        recurrent_op = is_gdn_recurrent and not fla_recurrent
        fla_npu_rgdr = recurrent_op and (
            callable(fla_npu_op)
            or str(getattr(op, "__module__", "")).startswith("fla_npu")
        )
        run_tokens, run_heads, run_head_dim = geom.eff_tokens, geom.eff_heads, geom.eff_head_dim
        chunk_tnd = chunk_op and builder == "chunk_gated_delta_rule"
        kda_shape = builder == "fused_recurrent_kda"
        batch, seq_lens, has_seq, has_q = _resolve_seq_lens(
            shape, run_tokens=run_tokens, is_gdn_recurrent=is_gdn_recurrent
        )
        max_q = max(seq_lens)
        if recurrent_op and max_q > _RECURRENT_GDN_MAX_SEQ_LEN:
            explicit_native = str(case.get("op") or "").strip() == "npu_recurrent_gated_delta_rule"
            fla_op = (
                None
                if explicit_native
                else resolve_op(
                    torch, "fused_recurrent_gated_delta_rule",
                    context=context, extra_modules=extra_modules, allow_torch_attr=False,
                )
            )
            if callable(fla_op) and fla_op is not op:
                op, resolved, recurrent_op, fla_recurrent = (
                    fla_op, "fused_recurrent_gated_delta_rule", False, True
                )
            else:
                raise_unmodeled(
                    case, builder=builder, upstream_abi=upstream_abi,
                    reason=f"recurrent_gdn_seq_len_exceeds_native_limit:{max_q}>{_RECURRENT_GDN_MAX_SEQ_LEN}",
                    candidates=("fused_recurrent_gated_delta_rule",), context=context,
                )
        qkv_name = BFLOAT16 if (chunk_tnd or recurrent_op) else require_declared_dtype(case)
        qkv_dt = getattr(torch, BFLOAT16, dtype) if (chunk_tnd or recurrent_op) else dtype
        state_dtype_name, state_dt, state_eb = _resolve_state_dtype(
            torch, case, shape, context, builder=builder, upstream_abi=upstream_abi
        )
        slot_indices = list(range(run_tokens)) if (recurrent_op or fla_recurrent) else []
        recurrent_metadata: dict[str, Any] = {}
        if recurrent_op:
            recurrent_metadata = _recurrent_gdn_metadata(
                torch, case, context, builder=builder, upstream_abi=upstream_abi,
                seq_lens=seq_lens, indices=slot_indices, state_dtype=state_dtype_name,
                head_dim=run_head_dim, fla_npu=fla_npu_rgdr, device=device,
            )
        tensor_dims = (
            (run_tokens, run_heads, run_head_dim)
            if (chunk_tnd or recurrent_op)
            else (1, run_tokens, run_heads, run_head_dim)
        )
        int32_dt = getattr(torch, INT32, None)
        vllm_kda = builder == "fused_recurrent_kda" and (
            str(getattr(op, "__module__", "")).startswith("vllm_ascend")
            or (resolve_op(torch, "fused_recurrent_kda", context=context, extra_modules=(), allow_torch_attr=False) is not op
                and resolve_op(torch, "fused_recurrent_kda", context=context,
                               extra_modules=("vllm_ascend.ops.triton.kda", "vllm_ascend.ops.triton.kda.kda"),
                               allow_torch_attr=False) is op)
        )
        rec_extra = _alias_shape_fields(shape, run_heads)
        if "width" in shape:
            rec_extra["width"] = dim_int(shape, "width", geom.head_dim)
        if has_seq:
            rec_extra["sequences"] = batch
        if has_q:
            rec_extra["q_len"] = max_q
        if "seq_len" in shape:
            rec_extra["seq_len"] = max_q
        if run_tokens != geom.tokens:
            rec_extra["eff_tokens"] = run_tokens
        if geom.heads_from_strides:
            rec_extra["eff_heads"] = run_heads
        if run_head_dim != geom.head_dim:
            rec_extra["eff_head_dim"] = run_head_dim
        state_rows = batch if (chunk_tnd or vllm_kda) else run_tokens
        state_dims = (state_rows, run_heads, run_head_dim, run_head_dim)
        record_actual_shape(
            context,
            tokens=geom.tokens,
            heads=run_heads,
            head_dim=geom.head_dim,
            state_dtype=state_dtype_name,
            state_shape=list(state_dims),
            actual_executed_shape=list(tensor_dims),
            **rec_extra,
        )
        state_bytes = state_rows * run_heads * run_head_dim * run_head_dim * state_eb
        kda_out_bytes = state_bytes if vllm_kda else 0
        ring_state_bytes = state_bytes if (vllm_kda or recurrent_op or fla_recurrent or chunk_tnd) else 0
        slots = cold_ring_slot_count(
            case, context,
            run_tokens * run_heads * run_head_dim * element_bytes(qkv_name) * _QKV_TENSOR_COUNT + ring_state_bytes,
        )
        q_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=tensor_dims, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        k_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=tensor_dims, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        v_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=tensor_dims, dtype=qkv_dt, dtype_name=qkv_name, device=device)
        scale = 1.0 / math.sqrt(run_head_dim)
        g_val = float(OP_CFG["recurrent_gate_init"])
        b_val = float(OP_CFG["recurrent_beta_init"])
        if chunk_tnd:
            charge_alloc_bytes(
                context,
                run_tokens * run_heads * (_FP32_BYTES + element_bytes(qkv_name)) + state_bytes,
            )
            seq_lengths = device_values(torch, seq_lens, dtype=int32_dt, device=device)
            gated = _filled(torch, (run_tokens, run_heads), g_val, dtype=fp32, device=device)
            beta = _filled(torch, (run_tokens, run_heads), b_val, dtype=qkv_dt, device=device)
            state = zeros(torch, *state_dims, dtype=state_dt, device=device)
            _verified_state_dtype(state, state_dtype_name)
            return wrap_ring_step(slots, lambda s: op(
                q_ring[s], k_ring[s], v_ring[s], g=gated, beta=beta,
                initial_state=state, actual_seq_lengths=seq_lengths, scale=scale,
            ), retain_outputs=True)
        if recurrent_op or fla_recurrent:
            charge_alloc_bytes(context, state_bytes)
            state = zeros(torch, *state_dims, dtype=state_dt, device=device)
            _verified_state_dtype(state, state_dtype_name)
            if fla_recurrent:
                gated = _filled(torch, (1, run_tokens, run_heads), g_val, dtype=fp32, device=device)
                beta = _filled(torch, (1, run_tokens, run_heads), b_val, dtype=qkv_dt, device=device)
                cu = [0]
                for sl in seq_lens:
                    cu.append(cu[-1] + sl)
                cu_seqlens = device_values(torch, cu, dtype=int32_dt, device=device)
                idx_vals: Any = (
                    [slot_indices[start:start + max_q] for start in range(0, run_tokens, max_q)]
                    if max_q > 1 and all(sl == max_q for sl in seq_lens)
                    else slot_indices
                )
                state_idx = device_values(torch, idx_vals, dtype=int32_dt, device=device)
                fla_spec: dict[str, Any] = {}
                if max_q > 1:
                    fla_spec["num_accepted_tokens"] = device_values(torch, [1] * batch, dtype=int32_dt, device=device)
                return wrap_ring_step(slots, lambda s: op(
                    q=q_ring[s], k=k_ring[s], v=v_ring[s], g=gated, beta=beta, scale=scale,
                    initial_state=state, inplace_final_state=True,
                    cu_seqlens=cu_seqlens, ssm_state_indices=state_idx, **fla_spec,
                ), retain_outputs=True)
            gated = _filled(torch, (run_tokens, run_heads), g_val, dtype=fp32, device=device)
            beta = _filled(torch, (run_tokens, run_heads), b_val, dtype=qkv_dt, device=device)
            return wrap_ring_step(slots, lambda s: op(
                q_ring[s], k_ring[s], v_ring[s], state, beta=beta, g=gated, scale=scale, **recurrent_metadata,
            ), retain_outputs=True)
        if batch > 1 and not vllm_kda:
            raise ProfilerUsageError("bench_recurrent_state_shape_invalid")
        g_dims = (1, run_tokens, run_heads, run_head_dim) if kda_shape else (1, run_tokens, run_heads)
        charge_alloc_bytes(context, math.prod(g_dims) * _FP32_BYTES + run_tokens * run_heads * element_bytes(qkv_name))
        gated = _filled(torch, g_dims, g_val, dtype=fp32, device=device)
        beta = _filled(torch, (1, run_tokens, run_heads), b_val, dtype=dtype, device=device)
        if vllm_kda:
            charge_alloc_bytes(context, state_bytes + kda_out_bytes * max(2, slots))
            init_h = zeros(torch, *state_dims, dtype=state_dt, device=device)
            _verified_state_dtype(init_h, state_dtype_name)
            kda_extra: dict[str, Any] = {}
            if batch > 1:
                cu = [0]
                for sl in seq_lens:
                    cu.append(cu[-1] + sl)
                kda_extra["cu_seqlens"] = device_values(torch, cu, dtype=int32_dt, device=device)
            return wrap_ring_step(slots, lambda s: op(q_ring[s], k_ring[s], v_ring[s], gated, beta, initial_state=init_h, inplace_final_state=False, **kda_extra), retain_outputs=True)
        return wrap_ring_step(slots, lambda s: op(q_ring[s], k_ring[s], v_ring[s], gated, beta), retain_outputs=True)

    return build


def _resolve_ssm_state_dims(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> tuple[int, int, tuple[int, ...], int | None, int | None, bool]:
    """Resolve SSM gather/scatter ``(tokens, batch_rows, inner_dims, heads, head_dim, heads_from_strides)``."""
    tokens = dim_int(shape, "tokens")
    _ckey, ck_shapes, ck_attrs, _case_meta = _canonical_maps(case, context)
    explicit_heads, _ = _extract_explicit_heads(case, shape, context)
    explicit_hd, matched_hd_key = _extract_explicit_int(
        (shape, case, ck_shapes, ck_attrs), _HEAD_DIM_KEYS
    )
    dv_val, _ = _extract_explicit_int((shape, case, ck_shapes, ck_attrs), ("dv", "value_head_dim"))
    dk_val, _ = _extract_explicit_int((shape, case, ck_shapes, ck_attrs), ("dk", "key_head_dim"))
    canon_hd = int(OP_CFG["attention_head_dim"])
    raw_stride, has_input_stride = _extract_input_strides(case, context)
    layout = _extract_input_layout(case, context)

    if raw_stride is not None and len(raw_stride) == _RANK_4D:
        vals = _parse_pos_strides(raw_stride)
        decoded = _decode_stride_dims(raw_stride, tokens=tokens, is_gdn_recurrent=True, layout=layout)
        if vals is None or decoded is None:
            if explicit_heads is None:
                raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid 4D ssm_state input strides")
            hd = dv_val or (explicit_hd if (explicit_hd is not None and (matched_hd_key != "width" or explicit_hd > 1)) else canon_hd)
            return tokens, dim_int(shape, "sequences", tokens), (explicit_heads, hd, dk_val or hd), explicit_heads, hd, False
        s0, s1, s2, _s3 = vals
        d1, d2, d3 = s0 // s1, s1 // s2, s2
        st_tokens, st_heads, st_hd = decoded
        eff_heads = explicit_heads if explicit_heads is not None else st_heads
        from_strides = explicit_heads is None
        if d2 == d3:
            dv, dk = dv_val or d2, dk_val or d3
            return tokens, dim_int(shape, "sequences", tokens), (eff_heads, dv, dk), eff_heads, dv, from_strides
        if (explicit_heads is not None and explicit_heads == d1) or (dv_val == d2 and dk_val == d3):
            return tokens, dim_int(shape, "sequences", tokens), (eff_heads, d2, d3), eff_heads, d2, from_strides
        eff_hd = dv_val or (explicit_hd if matched_hd_key in _EXPLICIT_HEAD_DIM_KEYS else st_hd)
        rows = dim_int(shape, "sequences", st_tokens if from_strides else tokens)
        return tokens, rows, (eff_heads, eff_hd, dk_val or eff_hd), eff_heads, eff_hd, from_strides

    if raw_stride is not None and len(raw_stride) == _RANK_3D:
        decoded = _decode_stride_dims(raw_stride, tokens=tokens, is_gdn_recurrent=True, layout=layout)
        if decoded is None:
            if explicit_heads is None:
                raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid 3D ssm_state input strides")
            hd = dv_val or (explicit_hd if matched_hd_key in _EXPLICIT_HEAD_DIM_KEYS else canon_hd)
            inner: tuple[int, ...] = (
                (explicit_heads, hd, dk_val or hd)
                if (dv_val is not None or dk_val is not None or matched_hd_key in _EXPLICIT_HEAD_DIM_KEYS)
                else (explicit_heads, hd)
            )
            return tokens, dim_int(shape, "sequences", tokens), inner, explicit_heads, hd, False
        _st_t, st_heads, st_hd = decoded
        eff_heads = explicit_heads if explicit_heads is not None else st_heads
        from_strides = explicit_heads is None
        if dv_val is not None and dk_val is not None:
            return tokens, dim_int(shape, "sequences", tokens), (eff_heads, dv_val, dk_val), eff_heads, dv_val, from_strides
        return tokens, dim_int(shape, "sequences", tokens), (eff_heads, st_hd), eff_heads, st_hd, from_strides

    if explicit_heads is None and (
        (has_input_stride and raw_stride is None) or (raw_stride is not None and len(raw_stride) > _RANK_4D)
    ):
        raise ProfilerUsageError("bench_recurrent_heads_unresolved: malformed ssm_state input strides")

    if explicit_heads is not None:
        hd = explicit_hd if (explicit_hd is not None and (matched_hd_key != "width" or explicit_hd > 1)) else canon_hd
        dv, dk = dv_val or hd, dk_val or hd
        return tokens, dim_int(shape, "sequences", tokens), (explicit_heads, dv, dk), explicit_heads, dv, False

    local = case.get("local_shape")
    if isinstance(local, Sequence) and not isinstance(local, (str, bytes, bytearray)) and len(local) in {_RANK_3D, _RANK_4D}:
        parsed_local = _parse_pos_strides(local)
        if parsed_local is None:
            raise ProfilerUsageError("bench_recurrent_heads_unresolved: invalid ssm_state local_shape")
        return tokens, dim_int(shape, "sequences", tokens), parsed_local[1:], parsed_local[1], parsed_local[-1], True

    if _is_structured_v2_case(case, context):
        raise ProfilerUsageError(
            "bench_recurrent_heads_unresolved: ssm_state v2 canonical_key missing explicit heads and valid 3D/4D strides"
        )
    width = dim_int(shape, "width", canon_hd)
    return tokens, dim_int(shape, "sequences", tokens), (width,), None, None, False


def ssm_state_builder(
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
    extra_modules: Sequence[str] = (),
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    """Build 3D/4D FP32-default ``ssm_state_gather`` and ``ssm_state_scatter`` bench steps."""
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi,
            extra_modules=extra_modules,
        )
        resolved = next(
            (c for c in candidates if resolve_op(torch, c, context=context, extra_modules=extra_modules, allow_torch_attr=False) is op),
            str(getattr(op, "__name__", "")),
        )
        ensure_triton_device_properties(torch, context)
        shape, device = shape_of(case), device_of(context)
        tokens, batch_rows, inner_dims, eff_heads, eff_hd, heads_from_strides = _resolve_ssm_state_dims(
            case, shape, context
        )
        state_dtype_name, state_dt, state_eb = _resolve_state_dtype(
            torch, case, shape, context, builder=builder, upstream_abi=upstream_abi
        )
        resolve_case_dtype(torch, case)
        pool_rows = max(batch_rows, dim_int(shape, "state_len", dim_int(shape, "rows", max(batch_rows, 2))))
        pool_dims = (pool_rows, *inner_dims)
        source_dims = (batch_rows, *inner_dims)
        row_elems = math.prod(inner_dims)
        slots = cold_ring_slot_count(case, context, (pool_rows + batch_rows) * row_elems * state_eb)
        pool_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=pool_dims, dtype=state_dt,
            dtype_name=state_dtype_name, device=device,
        )
        for pool in pool_ring:
            _verified_state_dtype(pool, state_dtype_name)
        actual_state_dtype = _tensor_dtype_name(pool_ring[0])
        idx = device_values(torch, list(range(batch_rows)), dtype=getattr(torch, INT32, None), device=device)
        rec: dict[str, Any] = {
            "tokens": tokens,
            "dtype": str(case.get("dtype") or state_dtype_name).strip() or state_dtype_name,
            "state_dtype": actual_state_dtype,
            "state_shape": list(source_dims),
            "pool_shape": list(pool_dims),
            "actual_executed_shape": list(source_dims),
        }
        if "width" in shape:
            rec["width"] = dim_int(shape, "width")
        if "sequences" in shape:
            rec["sequences"] = batch_rows
        if "state_len" in shape:
            rec["state_len"] = pool_rows
        if "rows" in shape:
            rec["rows"] = pool_rows
        if eff_heads is not None:
            rec["heads"] = eff_heads
            rec.update(_alias_shape_fields(shape, eff_heads))
            if heads_from_strides:
                rec["eff_heads"] = eff_heads
        if eff_hd is not None:
            rec["head_dim"] = eff_hd
        if batch_rows != tokens and "sequences" not in shape:
            rec["eff_tokens"] = batch_rows
        record_actual_shape(context, **rec)
        if resolved == "gather_ssm_states":
            has_init = ones(torch, batch_rows, dtype=getattr(torch, "bool", None), device=device)
            return wrap_ring_step(slots, lambda s: op(pool_ring[s], idx, has_init), retain_outputs=True)
        state_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=source_dims, dtype=state_dt,
            dtype_name=state_dtype_name, device=device,
        )

        for state in state_ring:
            _verified_state_dtype(state, state_dtype_name)

        def _scatter_step(slot: int) -> Any:
            res = op(pool_ring[slot], idx, state_ring[slot])
            return pool_ring[slot] if res is None else res

        return wrap_ring_step(slots, _scatter_step, retain_outputs=True)

    return build
