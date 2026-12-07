# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent GDN/KDA, mHC, PLE/Engram, sampling and elementwise bench builders.

[Role]
  Implement the 37 canonical GDN/KDA linear-attention, mHC / AttnRes,
  PLE / Engram host-offload, speculative/categorical sampling and elementwise
  builders with multi-slot cold-ring rotation and fail-fast kernel checks.

[Invariants]
  * ``ple_lookup`` and ``engram_uva_h2d`` never index a CPU tensor with an NPU
    index tensor; host slabs are indexed on CPU into pinned staging memory and
    copied asynchronously (``non_blocking=True``) to NPU buffers.
  * Every recurrent, mHC and sampling kernel is resolved explicitly without
    ``inspect.signature`` or unfused composite PyTorch fallbacks.

[Timeouts & Locks]
  Pure setup outside the timed window; no locks or threads.

[Side-Effect Policy]
  Allocates tensors only on the caller-provided ``torch`` handle.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mindie_agent.profiler.sources.events import ProfilerUsageError

from .operators_common import (
    BFLOAT16,
    DTYPE_NAMES,
    FLOAT32,
    INT32,
    INT64,
    OP_CFG,
    UINT8,
    _lazy_module,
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
    resolve_op,
    resolved_kernel_name,
    shape_of,
    slice_ring_tensors,
    torch_dtype,
    wrap_ring_step,
    zeros,
)
from .operators_recurrent_state import recurrent_builder, ssm_state_builder


def _conv1d_aligned_dims(tokens: int, width: int) -> tuple[int, int]:
    """Factor 1D flattened ``(tokens, 1)`` conv inputs into aligned ``(batch, dim)``."""
    align = int(OP_CFG["conv1d_align_dim"])
    fla_align = int(OP_CFG["conv1d_fla_align_dim"])
    if width != 1 or tokens < fla_align:
        return tokens, width
    for cand in OP_CFG["conv1d_width_candidates"]:
        dim = int(cand)
        if tokens >= dim and tokens % dim == 0:
            return max(1, tokens // dim), dim
    if tokens >= align and tokens % align == 0:
        return max(1, tokens // align), align
    if tokens % fla_align == 0:
        return max(1, tokens // fla_align), fla_align
    return tokens, width


def _is_prefill_causal_conv1d_case(case: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    """True when a conv1d case targets prefill ``aclnnCausalConv1d`` rather than decode update."""
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    key_attrs = key.get("op_attrs") if isinstance(key.get("op_attrs"), Mapping) else {}
    abi = str(case.get("upstream_abi") or key.get("upstream_abi") or "").strip()
    if abi == "aclnnCausalConv1d":
        return True
    if "update" in abi.lower():
        return False
    case_meta = context.get("_case_meta") if isinstance(context, Mapping) else {}
    phase = str(
        case.get("phase")
        or key_attrs.get("phase")
        or (case_meta.get("phase") if isinstance(case_meta, Mapping) else "")
        or ""
    ).strip().lower()
    op_name = str(case.get("op") or "").strip().lower()
    return phase == "prefill" and "update" not in op_name


def _case_boundary(case: Mapping[str, Any], context: Mapping[str, Any] | None) -> str:
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    case_meta = context.get("_case_meta") if isinstance(context, Mapping) else {}
    return str(
        case.get("boundary")
        or key.get("boundary")
        or (case_meta.get("boundary") if isinstance(case_meta, Mapping) else "")
        or "device_kernel"
    ).strip().lower()


def _conv1d_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str], update: bool
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        """[Cohesive-Pipeline] Bind causal_conv1d prefill/decode kernels per provider ABI and boundary."""
        eff_update = bool(update) and not _is_prefill_causal_conv1d_case(case, context)
        boundary = _case_boundary(case, context)
        if boundary == "device_kernel":
            extra_mods: tuple[str, ...] = (
                "fla_npu.ops.ascendc",
                "causal_conv1d",
                "fla.modules.convolution",
            )
        else:
            extra_mods = (
                "fla_npu.ops.ascendc",
                "causal_conv1d",
                "fla.modules.convolution",
                "vllm_ascend.ops.causal_conv1d",
            )
        eff_builder = builder if eff_update else "causal_conv1d_fn"
        eff_abi = upstream_abi if eff_update else "aclnnCausalConv1d"
        eff_candidates = candidates if eff_update else ("causal_conv1d_fn", "npu_causal_conv1d")
        op: Any = None
        has_override = any(
            isinstance(context.get(k), Mapping) and callable(context[k].get(eff_builder))
            for k in ("op_overrides", "extra_ops")
        )
        if not eff_update and not has_override:
            fla_mod = _lazy_module("fla_npu.ops.ascendc", {**context, "torch": torch})
            cand_fn = getattr(fla_mod, "causal_conv1d_fn", None) if fla_mod is not None else None
            if callable(cand_fn):
                op = cand_fn
        if op is None:
            op = require_kernel(
                torch, case, context, eff_candidates, builder=eff_builder, upstream_abi=eff_abi,
                extra_modules=extra_mods,
            )
        resolved = resolved_kernel_name(torch, op, eff_candidates, context, extra_modules=extra_mods)
        op_mod = str(getattr(op, "__module__", "") or "")
        is_fla_npu = op_mod.startswith("fla_npu")
        is_vllm_ascend = op_mod.startswith("vllm_ascend.ops.causal_conv1d")
        if is_vllm_ascend and boundary == "device_kernel":
            raise_unmodeled(
                case,
                builder=eff_builder,
                upstream_abi=eff_abi,
                reason=f"{eff_builder}_composite_disallowed_for_device_kernel",
                candidates=eff_candidates,
                context=context,
            )
        provider = (
            "fla_npu"
            if is_fla_npu
            else ("vllm_ascend" if is_vllm_ascend else (op_mod.split(".", 1)[0] if op_mod else "npu"))
        )
        shape, device = shape_of(case), device_of(context)
        tokens, width = dims_2d(case)
        eff_tokens, eff_width = _conv1d_aligned_dims(tokens, width)
        state_len = max(2, dim_int(shape, "state_len", int(OP_CFG["conv1d_state_len_default"])))
        kernel_w = max(
            int(OP_CFG["conv1d_fla_min_kernel_width"]),
            min(int(OP_CFG["conv1d_fla_max_kernel_width"]), state_len),
        )
        dtype_name = require_declared_dtype(case)
        record_actual_shape(
            context, tokens=tokens, width=width, state_len=state_len,
            conv_tokens=eff_tokens, conv_width=eff_width,
            conv_mode=("update" if eff_update else "prefill"),
            conv_kernel=resolved,
            conv_provider=provider,
            dtype=dtype_name,
        )
        dtype = resolve_case_dtype(torch, case)
        eb = element_bytes(dtype_name)
        slot_elems = (
            eff_tokens * eff_width * state_len
            if eff_update
            else (2 * eff_tokens + state_len) * eff_width
        )
        slots = cold_ring_slot_count(case, context, slot_elems * eb)
        int32_dt = getattr(torch, INT32, None)
        if eff_update:
            x_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(eff_tokens, eff_width), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            if resolved == "npu_fused_causal_conv1d":
                kernel_k = int(OP_CFG["conv1d_fused_kernel_size"])
                weight = zeros(torch, kernel_k, eff_width, dtype=dtype, device=device)
                st_ring = slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(eff_tokens, state_len, eff_width),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                q_start = device_values(torch, list(range(eff_tokens + 1)), dtype=int32_dt, device=device)
                c_idx = device_values(torch, list(range(eff_tokens)), dtype=int32_dt, device=device)
                return wrap_ring_step(
                    slots,
                    lambda s: op(
                        x_ring[s], weight, st_ring[s],
                        query_start_loc=q_start, cache_indices=c_idx,
                    ),
                    retain_outputs=True,
                )
            if is_fla_npu:
                weight = zeros(torch, kernel_w, eff_width, dtype=dtype, device=device)
                st_ring = slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(eff_tokens, state_len, eff_width),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                out_ring = slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(eff_tokens, eff_width),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                q_start = device_values(torch, list(range(eff_tokens + 1)), dtype=int32_dt, device=device)
                c_idx = device_values(torch, list(range(eff_tokens)), dtype=int32_dt, device=device)
                return wrap_ring_step(
                    slots,
                    lambda s: op(
                        x_ring[s], st_ring[s], weight,
                        activation="silu", conv_state_indices=c_idx,
                        query_start_loc=q_start, max_query_len=1, out=out_ring[s],
                    ),
                    retain_outputs=True,
                )
            weight = zeros(torch, eff_width, state_len, dtype=dtype, device=device)
            st_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(eff_tokens, eff_width, state_len), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            return wrap_ring_step(
                slots, lambda s: op(x_ring[s], st_ring[s], weight), retain_outputs=True
            )
        if is_vllm_ascend:
            x_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(eff_width, eff_tokens), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            weight = zeros(torch, eff_width, kernel_w, dtype=dtype, device=device)
            st_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(1, eff_width, state_len), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            has_init = zeros(torch, 1, dtype=getattr(torch, "bool", None), device=device)
            q_start = device_values(torch, [0, eff_tokens], dtype=int32_dt, device=device)
            c_idx = device_values(torch, [0], dtype=int32_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s],
                    weight,
                    bias=None,
                    activation="silu",
                    conv_states=st_ring[s],
                    has_initial_state=has_init,
                    cache_indices=c_idx,
                    query_start_loc=q_start,
                ),
                retain_outputs=True,
            )
        if is_fla_npu:
            x_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(eff_tokens, eff_width), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            weight = zeros(torch, kernel_w, eff_width, dtype=dtype, device=device)
            st_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(1, state_len, eff_width), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            q_start = device_values(torch, [0, eff_tokens], dtype=int32_dt, device=device)
            c_idx = device_values(torch, [0], dtype=int32_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s], weight, None, st_ring[s], q_start,
                    cache_indices=c_idx,
                ),
                retain_outputs=True,
            )
        weight = zeros(torch, eff_width, state_len, dtype=dtype, device=device)
        seq = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(1, eff_width, eff_tokens), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        return wrap_ring_step(slots, lambda s: op(seq[s], weight), retain_outputs=True)

    return build


_ssm_state_builder = ssm_state_builder


def _hc_factor_dims(tokens: int, width: int, streams: int) -> tuple[int, int]:
    """Factor 1D flattened ``(tokens, 1)`` mHC inputs into ``(rows, hidden_dim)``."""
    if width != 1 or tokens < streams:
        return tokens, width
    per_stream = tokens // streams if tokens % streams == 0 else tokens
    for cand in OP_CFG["hc_pre_width_candidates"]:
        dim = int(cand)
        if per_stream >= dim and per_stream % dim == 0:
            return max(1, per_stream // dim), dim
    return max(1, tokens // streams), streams


def _attn_res_factor_dims(tokens: int, width: int) -> tuple[int, int]:
    """Factor 1D flattened ``(tokens, 1)`` AttnRes inputs into ``(rows, hidden_dim)``."""
    if width != 1:
        return tokens, width
    for cand in OP_CFG["hc_pre_width_candidates"]:
        dim = int(cand)
        if tokens >= dim and tokens % dim == 0:
            return max(1, tokens // dim), dim
    return tokens, width


def build_attn_res_prefix(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Invoke ``_C_ascend::attn_res_fwd`` with its exact BF16 prefix/bank/weight ABI."""
    ensure_vllm_ascend_custom_ops(torch, context)
    candidates = ("npu_attn_res_fwd", "attn_res_fwd", "attn_res_prefix")
    op = require_kernel(
        torch, case, context, candidates,
        builder="attn_res_prefix", upstream_abi="aclnnAttnResFwd",
    )
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    eff_tokens, eff_width = _attn_res_factor_dims(tokens, width)
    default_blocks = int(OP_CFG["attn_res_blocks_default"])
    blocks = max(
        1,
        dim_int(
            shape,
            "blocks",
            dim_int(
                shape,
                "num_blocks",
                dim_int(shape, "bank_blocks", dim_int(shape, "streams", default_blocks)),
            ),
        ),
    )
    raw_valid = shape.get("num_valid_blocks", shape.get("valid_blocks", case.get("num_valid_blocks")))
    valid_blocks = blocks if raw_valid is None else max(0, min(blocks, int(raw_valid)))
    raw_write_idx = case.get("block_write_idx", shape.get("block_write_idx"))
    write_idx = -1 if raw_write_idx is None else int(raw_write_idx)
    if write_idx >= 0:
        if write_idx >= blocks:
            blocks = write_idx + 1
        if valid_blocks > write_idx:
            valid_blocks = write_idx
    dtype_name = require_declared_dtype(case)
    actual_extra: dict[str, Any] = {}
    for key in ("num_blocks", "bank_blocks"):
        if key in shape:
            actual_extra[key] = blocks
    if "streams" in shape:
        actual_extra["streams"] = dim_int(shape, "streams", blocks)
    if "valid_blocks" in shape:
        actual_extra["valid_blocks"] = valid_blocks
    record_actual_shape(
        context,
        tokens=tokens,
        width=width,
        blocks=blocks,
        num_valid_blocks=valid_blocks,
        dtype=dtype_name,
        **actual_extra,
    )
    bf16_dt = torch_dtype(torch, BFLOAT16) or resolve_case_dtype(torch, case)
    eb = element_bytes(BFLOAT16)
    fuse_add = bool(case.get("fuse_add") or case.get("with_add"))
    with_out_norm = bool(case.get("with_output_norm") or case.get("fuse_output_norm"))
    return_materialized = bool(case.get("return_materialized", False))
    mix = bool(case.get("mix", True))
    optimize_prefill = bool(case.get("optimize_prefill", False))
    norm_eps = float(case.get("norm_eps", case.get("epsilon", OP_CFG["rms_norm_epsilon"])))
    if norm_eps <= 0.0:
        norm_eps = float(OP_CFG["rms_norm_epsilon"])
    out_eps = float(case.get("output_norm_eps", OP_CFG["attn_res_output_norm_epsilon"]))
    if out_eps <= 0.0:
        out_eps = float(OP_CFG["attn_res_output_norm_epsilon"])
    slot_elems = eff_tokens * eff_width * (blocks + (2 if fuse_add else 1))
    slots = cold_ring_slot_count(case, context, slot_elems * eb)
    prefix_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(eff_tokens, eff_width),
        dtype=bf16_dt, dtype_name=BFLOAT16, device=device,
    )
    if write_idx >= 0:
        charge_alloc_bytes(
            context,
            slots * eff_tokens * blocks * eff_width * eb,
            reason="attn_res_prefix writable block bank",
        )
        block_ring = [
            zeros(torch, eff_tokens, blocks, eff_width, dtype=bf16_dt, device=device)
            for _ in range(slots)
        ]
    else:
        block_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(eff_tokens, blocks, eff_width),
            dtype=bf16_dt, dtype_name=BFLOAT16, device=device,
        )
    addend_ring = (
        slice_ring_tensors(
            torch, context, num_slots=slots, dims=(eff_tokens, eff_width),
            dtype=bf16_dt, dtype_name=BFLOAT16, device=device,
        )
        if fuse_add else None
    )
    proj_weight = zeros(torch, 1, eff_width, dtype=bf16_dt, device=device)
    norm_weight = ones(torch, eff_width, dtype=bf16_dt, device=device)
    output_norm_weight = ones(torch, eff_width, dtype=bf16_dt, device=device) if with_out_norm else None
    return wrap_ring_step(
        slots,
        lambda s: op(
            prefix_ring[s],
            addend_ring[s] if addend_ring is not None else None,
            block_ring[s],
            proj_weight,
            norm_weight,
            norm_eps,
            valid_blocks,
            output_norm_weight=output_norm_weight,
            output_norm_eps=out_eps,
            block_write_idx=write_idx,
            return_materialized=return_materialized,
            mix=mix,
            optimize_prefill=optimize_prefill,
        ),
        retain_outputs=True,
    )


def _build_hc_pre_step(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    resolved: str,
    tokens: int,
    width: int,
    streams: int,
    dtype: Any,
    dtype_name: str,
    fp32: Any,
    device: str,
) -> Callable[[], Any]:
    native = resolved == "npu_mhc_pre"
    hc_mult = streams if native else int(OP_CFG["hc_pre_mult_default"])
    mix_hc = hc_mult * (hc_mult + 2) if native else int(OP_CFG["hc_pre_mix_dim"])
    scale_dim = int(OP_CFG["hc_pre_scale_dim"])
    sinkhorn_iters = int(OP_CFG["hc_pre_sinkhorn_iters"])
    eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
    eff_tokens, eff_width = _hc_factor_dims(tokens, width, hc_mult)
    if native:
        x_label, x_dtype = dtype_name, dtype
    else:
        x_label = BFLOAT16
        x_dtype = resolve_case_dtype(torch, {"dtype": x_label})
    slots = cold_ring_slot_count(
        case, context, eff_tokens * hc_mult * eff_width * element_bytes(x_label)
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(eff_tokens, hc_mult, eff_width),
        dtype=x_dtype, dtype_name=x_label, device=device,
    )
    hc_fn = zeros(torch, mix_hc, hc_mult * eff_width, dtype=fp32, device=device)
    hc_scale = ones(torch, scale_dim, dtype=fp32, device=device)
    hc_base = zeros(torch, mix_hc, dtype=fp32, device=device)

    def operands(slot: int) -> dict[str, Any]:
        return {"x": x_ring[slot], "hc_fn": hc_fn, "hc_scale": hc_scale, "hc_base": hc_base}

    if native:
        return wrap_ring_step(
            slots,
            lambda s: op(x_ring[s], hc_fn, hc_scale, hc_base, norm_eps=eps, hc_eps=eps),
            retain_outputs=True, operands=operands,
        )
    if resolved == "npu_hc_pre_v3":
        return wrap_ring_step(
            slots,
            lambda s: op(
                x_ring[s], hc_fn, hc_scale, hc_base, None,
                hc_mult=hc_mult, hc_sinkhorn_iters=sinkhorn_iters, norm_eps=eps, hc_eps=eps,
            ),
            retain_outputs=True, operands=operands,
        )
    return wrap_ring_step(
        slots,
        lambda s: op(x_ring[s], hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps, eps),
        retain_outputs=True, operands=operands,
    )


def _build_hc_combine_norm_step(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    resolved: str,
    candidates: Sequence[str],
    tokens: int,
    width: int,
    streams: int,
    dtype: Any,
    dtype_name: str,
    eb: int,
    device: str,
) -> Callable[[], Any]:
    ensure_triton_device_properties(torch, context)
    if resolved == "_hc_combine_norm_kernel":
        raise_unmodeled(
            case,
            builder="hc_combine_norm",
            upstream_abi="_hc_combine_norm_kernel",
            reason="triton_jit_kernel_wrapper_required",
            candidates=candidates,
            context=context,
        )
    if width == 1:
        rows, group_dim = _hc_factor_dims(tokens, width, streams)
        hc_count = streams
        res_width = hc_count * group_dim
    elif width % streams == 0:
        rows, hc_count, group_dim, res_width = tokens, streams, width // streams, width
    else:
        rows, hc_count, group_dim, res_width = tokens, 1, width, width
    eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
    slots = cold_ring_slot_count(case, context, rows * (res_width + group_dim) * eb)
    res_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, res_width),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    blk_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, group_dim),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    norm_weight = ones(torch, group_dim, dtype=dtype, device=device)
    return wrap_ring_step(
        slots,
        lambda s: op(res_ring[s], blk_ring[s], None, norm_weight, eps, hc_count),
        retain_outputs=True,
    )


_HC_POST_FLOAT_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_NATIVE_MHC_OPS = {"hc_pre": "npu_mhc_pre", "hc_post": "npu_mhc_post"}


def _mhc_builder(
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
    extra_modules: Sequence[str] = (),
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        req_op = str(case.get("op") or "").strip()
        eff_candidates = candidates
        soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
        if builder in _NATIVE_MHC_OPS and soc_arch == "A5":
            # A5 ships the native mHC ABI. Legacy hc kernels target A3.
            eff_candidates = (_NATIVE_MHC_OPS[builder],)
        elif req_op in candidates and req_op != builder:
            eff_candidates = (req_op, *(c for c in candidates if c != req_op))
        op = require_kernel(
            torch, case, context, eff_candidates, builder=builder, upstream_abi=upstream_abi,
            extra_modules=extra_modules,
        )
        resolved = resolved_kernel_name(
            torch, op, eff_candidates, context, extra_modules=extra_modules
        )
        shape, device = shape_of(case), device_of(context)
        tokens, width = dims_2d(case)
        streams = max(1, dim_int(shape, "streams", int(OP_CFG["mhc_streams_default"])))
        dtype_name = require_declared_dtype(case)
        if builder == "hc_post" and dtype_name.lower() not in _HC_POST_FLOAT_DTYPES:
            raise_unmodeled(
                case, builder=builder, upstream_abi=upstream_abi,
                reason=f"hc_post_dtype_unsupported:{dtype_name}", candidates=eff_candidates,
                context=context,
            )
        native = resolved in {"npu_mhc_pre", "npu_mhc_post"}
        if native and dtype_name.lower() not in {"bf16", BFLOAT16, "fp16", "float16"}:
            raise_unmodeled(
                case, builder=builder, upstream_abi=resolved,
                reason=f"native_mhc_dtype_unsupported:{dtype_name}", candidates=eff_candidates, context=context,
            )
        dtype = resolve_case_dtype(torch, case)
        eb = element_bytes(dtype_name)
        if native:
            fp32 = resolve_case_dtype(torch, {"dtype": FLOAT32})
        else:
            fp32 = getattr(torch, FLOAT32, dtype)
        record_actual_shape(context, tokens=tokens, width=width, streams=streams, dtype=dtype_name)
        if builder == "hc_pre" or resolved in {"npu_hc_pre_v2", "npu_hc_pre_v3"}:
            return _build_hc_pre_step(
                torch, case, context, op, resolved=resolved,
                tokens=tokens, width=width, streams=streams, dtype=dtype, dtype_name=dtype_name,
                fp32=fp32, device=device,
            )
        if builder == "hc_combine_norm":
            return _build_hc_combine_norm_step(
                torch, case, context, op, resolved=resolved, candidates=eff_candidates,
                tokens=tokens, width=width, streams=streams,
                dtype=dtype, dtype_name=dtype_name, eb=eb, device=device,
            )
        if resolved in {"hc_gate_mix", "qwen4_exp_ascend_hc_gate_mix"}:
            ensure_triton_device_properties(torch, context)
            if width == 1:
                eff_tokens, eff_width = _hc_factor_dims(tokens, width, streams)
                dim = eff_width * streams if eff_width * streams <= tokens else eff_width
                rows = max(1, tokens // dim) if tokens >= dim else eff_tokens
            else:
                rows, dim = tokens, width * streams
            hc_count = streams if dim % streams == 0 else 1
            group_dim = dim // hc_count
            record_actual_shape(
                context,
                tokens=tokens,
                width=width,
                streams=streams,
                group_dim=group_dim,
                hc_input_dim=dim,
                dtype=dtype_name,
            )
            slots = cold_ring_slot_count(case, context, rows * dim * eb * 2)
            x_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(rows, dim), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            gate_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(rows, dim), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            row_block_min = int(OP_CFG["mla_latent_dim"]) * 2
            # On A5, hc_gate_mix selects _hc_gate_mix_row_block_kernel for rows >= 1024,
            # which hits a Triton 3.6.0 BiShengIR A5 regbase failure on fp32 with hc_count > 1.
            # Dispatch the companion 1D Triton kernel _hc_gate_mix_kernel from the same module.
            if dtype_name.lower() in {"fp32", "float32"} and hc_count > 1 and rows >= row_block_min:
                kernel_1d = resolve_op(
                    torch, "_hc_gate_mix_kernel",
                    context=context, extra_modules=extra_modules, allow_torch_attr=False,
                )
                if callable(getattr(kernel_1d, "__getitem__", None)):
                    group_dim = dim // hc_count
                    block_size = int(OP_CFG["mla_latent_dim"])
                    tiles = max(1, -(-group_dim // block_size))
                    out_ring = slice_ring_tensors(
                        torch, context, num_slots=slots, dims=(rows, group_dim), dtype=dtype,
                        dtype_name=dtype_name, device=device,
                    )

                    def _run_hc_1d(slot: int) -> Any:
                        xr, gr, outr = x_ring[slot], gate_ring[slot], out_ring[slot]
                        x_s0 = int(xr.stride(0)) if callable(getattr(xr, "stride", None)) else dim
                        g_s0 = int(gr.stride(0)) if callable(getattr(gr, "stride", None)) else dim
                        o_s0 = int(outr.stride(0)) if callable(getattr(outr, "stride", None)) else group_dim
                        kernel_1d[(rows, tiles)](
                            xr, gr, outr, x_s0, g_s0, o_s0,
                            GROUP_DIM=group_dim, HC_COUNT=hc_count, BLOCK_SIZE=block_size,
                        )
                        return outr

                    return wrap_ring_step(slots, _run_hc_1d, retain_outputs=True)
            return wrap_ring_step(
                slots, lambda s: op(x_ring[s], gate_ring[s], hc_count), retain_outputs=True,
            )
        if builder == "hc_post":
            eff_tokens, eff_width = _hc_factor_dims(tokens, width, streams)
            slots = cold_ring_slot_count(
                case, context, (eff_tokens * eff_width + eff_tokens * streams * eff_width) * eb
            )
            if native:
                x_ring = slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(eff_tokens, streams, eff_width),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                out_ring = slice_ring_tensors(
                    torch, context, num_slots=slots, dims=(eff_tokens, eff_width),
                    dtype=dtype, dtype_name=dtype_name, device=device,
                )
                h_res = ones(torch, eff_tokens, streams, streams, dtype=fp32, device=device)
                h_post = ones(torch, eff_tokens, streams, dtype=fp32, device=device)
                return wrap_ring_step(
                    slots, lambda s: op(x_ring[s], h_res, out_ring[s], h_post), retain_outputs=True,
                )
            x_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(1, eff_tokens, eff_width), dtype=dtype,
                dtype_name=dtype_name, device=device,
            )
            res_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(1, eff_tokens, streams, eff_width),
                dtype=dtype, dtype_name=dtype_name, device=device,
            )
            post_t = ones(torch, 1, eff_tokens, streams, dtype=fp32, device=device)
            comb_t = ones(torch, 1, eff_tokens, streams, streams, dtype=fp32, device=device)
            return wrap_ring_step(
                slots, lambda s: op(x_ring[s], res_ring[s], post_t, comb_t),
                retain_outputs=True,
            )
        slots = cold_ring_slot_count(case, context, tokens * streams * width * eb)
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, streams, width), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        mix = ones(torch, streams, streams, dtype=fp32, device=device)
        return wrap_ring_step(slots, lambda s: op(x_ring[s], mix), retain_outputs=True)

    return build


def _preallocated_step(
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    *,
    builder: str,
    upstream_abi: str,
    op: Any,
    slots: int,
    operands: Callable[[int], tuple[Any, ...]],
    outputs: Sequence[Any],
) -> Callable[[], Any]:
    if not callable(op):
        raise_unmodeled(
            case, builder=builder, upstream_abi=upstream_abi,
            reason="out_operator_missing", context=context,
        )

    def step(slot: int) -> Any:
        target = outputs[slot]
        try:
            result = op(*operands(slot), out=target)
        except (TypeError, RuntimeError) as exc:
            raise_unmodeled(
                case, builder=builder, upstream_abi=upstream_abi,
                reason=f"out_operator_failed: {exc}", context=context,
            )
        if result is not target:
            raise_unmodeled(
                case, builder=builder, upstream_abi=upstream_abi,
                reason="out_operator_returned_different_tensor", context=context,
            )
        return target

    # Exercise the exact binding on a real buffer before handing it to the timer.
    step(0)
    return wrap_ring_step(slots, step)


def build_ple_lookup(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="ple_lookup", upstream_abi="aclnnEmbedding")
    shape, device = shape_of(case), device_of(context)
    lookup = [int(item) for item in (case.get("lookup_ids") or ())]
    tokens = len(lookup) if lookup else dim_int(shape, "tokens")
    max_id = (max(lookup) + 1) if lookup else tokens
    rows = max(max_id, dim_int(shape, "rows", int(OP_CFG["engram_vocab_default"])))
    dtype_name = require_declared_dtype(case).lower()
    if dtype_name not in DTYPE_NAMES:
        raise ProfilerUsageError(f"bench_ple_dtype_unsupported: {dtype_name}")
    if "row_bytes" in shape:
        row_bytes = int(shape["row_bytes"])
    elif "width" in shape:
        row_bytes = dim_int(shape, "width") * element_bytes(dtype_name)
    elif dtype_name == "int8":
        row_bytes = int(OP_CFG["ple_int8_row_bytes"])
    elif dtype_name in {"bf16", BFLOAT16}:
        row_bytes = int(OP_CFG["ple_bf16_row_bytes"])
    else:
        raise ProfilerUsageError(f"bench_ple_row_bytes_missing: {dtype_name} requires row_bytes or width")
    path = str(case.get("path") or case.get("placement") or "hbm")
    record_actual_shape(context, tokens=tokens, row_bytes=row_bytes, width=row_bytes // element_bytes(dtype_name))
    reuse = str(case.get("reuse") or "repeated")
    base_ids = lookup if lookup else list(range(tokens))
    slot_map = case.get("slot_map")
    if isinstance(slot_map, Mapping):
        base_ids = [
            int(slot_map.get(str(item), slot_map.get(item, item))) for item in base_ids
        ]
    span = max(1, int(case.get("remap_span") or ((max(base_ids) + 1) if base_ids else rows)))
    span = min(span, rows)
    u8 = getattr(torch, UINT8, None)

    def ids_for(slot: int) -> list[int]:
        shift = slot if reuse == "rotating" else 0
        return [(int(item) + shift) % span for item in base_ids] or [0] * tokens

    int64_dt = resolve_case_dtype(torch, {"dtype": INT64})
    if path in {"host_pinned", "uva", "host_dram", "uva_gather", "pinned_h2d"}:
        host_table = zeros(torch, rows, row_bytes, dtype=u8, device="cpu")
        slots = cold_ring_slot_count(case, context, tokens * row_bytes * 2)
        dst_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, row_bytes),
            dtype=u8, dtype_name=UINT8, device=device,
        )
        count = slots if reuse == "rotating" else 1
        if path in {"uva_gather", "uva"}:
            gather_op = resolve_op(torch, "npu_uva_gather", context=context, allow_torch_attr=False)
            if not callable(gather_op):
                raise_unmodeled(
                    case, builder="ple_lookup", upstream_abi="npu_uva_gather",
                    reason="uva_operator_missing", context=context,
                )
            try:
                host_table = host_table.pin_memory()
                pinned_host = str(host_table.device) == "cpu" and host_table.is_pinned()
            except (AttributeError, TypeError, RuntimeError) as exc:
                raise_unmodeled(
                    case, builder="ple_lookup", upstream_abi="npu_uva_gather",
                    reason=f"uva_host_pin_failed: {exc}", context=context,
                )
            if not pinned_host:
                raise_unmodeled(
                    case, builder="ple_lookup", upstream_abi="npu_uva_gather",
                    reason="uva_source_requires_pinned_cpu_memory", context=context,
                )
            dev_idx = [device_values(torch, ids_for(slot), dtype=int64_dt, device=device)
                       for slot in range(count)]
            return _preallocated_step(
                case, context, builder="ple_lookup", upstream_abi="npu_uva_gather",
                op=gather_op, slots=slots, outputs=dst_ring,
                operands=lambda slot: (host_table, dev_idx[slot % count]),
            )
        cpu_idx_ring = [
            device_values(torch, ids_for(slot), dtype=int64_dt, device="cpu")
            for slot in range(count)
        ]
        staged_ring = []
        for _ in range(count):
            staged = zeros(torch, tokens, row_bytes, dtype=u8, device="cpu")
            pin = getattr(staged, "pin_memory", None)
            staged_ring.append(pin() if callable(pin) else staged)

        def host_step(slot: int) -> Any:
            index = slot % count
            gathered = host_table.index_select(0, cpu_idx_ring[index])
            staged_ring[index].copy_(gathered)
            dst_ring[slot].copy_(staged_ring[index], non_blocking=True)
            return dst_ring[slot]

        return wrap_ring_step(slots, host_step)
    slots = cold_ring_slot_count(case, context, (rows + tokens) * row_bytes)
    table_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, row_bytes),
        dtype=u8, dtype_name=UINT8, device=device,
    )
    count = slots if reuse == "rotating" else 1
    dev_idx_ring = [
        device_values(torch, ids_for(slot), dtype=int64_dt, device=device)
        for slot in range(count)
    ]
    out_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, row_bytes),
        dtype=u8, dtype_name=UINT8, device=device,
    )

    return _preallocated_step(
        case, context, builder="ple_lookup", upstream_abi="aclnnEmbedding",
        op=getattr(torch, "index_select", None), slots=slots, outputs=out_ring,
        operands=lambda slot: (table_ring[slot], 0, dev_idx_ring[slot % count]),
    )


def build_engram_uva_h2d(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(
        torch, case, context, builder="engram_uva_h2d", upstream_abi="aclrtMemcpyAsync"
    )
    device = device_of(context)
    tokens, width = dims_2d(case)
    dtype_name = require_declared_dtype(case)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    record_actual_shape(context, tokens=tokens, width=width, bytes=tokens * width * eb, dtype=dtype_name)
    staged = zeros(torch, tokens, width, dtype=dtype, device="cpu")
    staged = staged.pin_memory() if callable(getattr(staged, "pin_memory", None)) else staged
    slots = cold_ring_slot_count(case, context, tokens * width * eb * 2)
    dst_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    return wrap_ring_step(slots, lambda s: dst_ring[s].copy_(staged, non_blocking=True))


def build_engram_ngram_hash(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    candidates = ("npu_engram_ngram_ids", "engram_ngram_ids_kernel", "engram_ngram_hash", "_hash_ids_kernel")
    extra_mods = ("vllm_ascend.ops.triton.engram_hash",)
    op = require_kernel(
        torch,
        case,
        context,
        candidates,
        builder="engram_ngram_hash",
        upstream_abi="engram_ngram_ids_kernel",
        extra_modules=extra_mods,
    )
    ensure_triton_device_properties(torch, context)
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    shape, device = shape_of(case), device_of(context)
    tokens = dim_int(shape, "tokens")
    cols = dim_int(shape, "width", int(OP_CFG["engram_ngram_cols_default"]))
    record_actual_shape(context, tokens=tokens, width=cols)
    int32_dt = getattr(torch, INT32, None)
    int64_dt = getattr(torch, INT64, None)
    if resolved == "_hash_ids_kernel":
        if not callable(getattr(op, "__getitem__", None)):
            raise_unmodeled(
                case,
                builder="engram_ngram_hash",
                upstream_abi="engram_ngram_ids_kernel",
                reason="triton_jit_kernel_not_subscriptable",
                candidates=candidates,
                context=context,
            )
        bool_dt = getattr(torch, "bool", None)
        num_layers = int(OP_CFG["engram_num_layers"])
        max_ngram = next(
            (int(c) for c in OP_CFG["engram_max_ngram_candidates"] if cols % max(1, int(c) - 1) == 0),
            2,
        )
        num_heads = max(1, cols // max(1, max_ngram - 1))
        block_t = int(OP_CFG["engram_block_t"])
        block_h = 1 << (num_heads - 1).bit_length()
        vocab = int(OP_CFG["engram_vocab_default"])
        lookback_depth = int(OP_CFG["engram_lookback_depth"])
        num_warps = int(OP_CFG["engram_num_warps"])
        dead_id = int(OP_CFG["engram_dead_id"])
        input_ids = zeros(torch, tokens, dtype=int64_dt, device=device)
        token_map = zeros(torch, vocab, dtype=int32_dt, device=device)
        dead_mask = zeros(torch, tokens, dtype=bool_dt, device=device)
        positions = device_values(torch, list(range(tokens)), dtype=int64_dt, device=device)
        query_start_loc = device_values(torch, [0, tokens], dtype=int32_dt, device=device)
        req_ids = zeros(torch, tokens, dtype=int32_dt, device=device)
        multipliers = ones(torch, num_layers, max_ngram, dtype=int64_dt, device=device)
        primes = ones(torch, num_layers, max_ngram - 1, num_heads, dtype=int64_dt, device=device)
        offsets = zeros(torch, num_layers, max_ngram - 1, num_heads, dtype=int64_dt, device=device)
        lookback_ids = zeros(torch, 1, lookback_depth, dtype=int64_dt, device=device)
        lookback_mask = zeros(torch, 1, lookback_depth, dtype=bool_dt, device=device)
        output = zeros(torch, tokens, num_layers, (max_ngram - 1) * num_heads, dtype=int32_dt, device=device)
        req_kernel = resolve_op(
            torch, "_engram_req_index_kernel", context=context, extra_modules=extra_mods, allow_torch_attr=False
        )
        req_subscriptable = callable(getattr(req_kernel, "__getitem__", None))
        grid_t = (tokens + block_t - 1) // block_t
        q_stride = int(query_start_loc.stride(0)) if callable(getattr(query_start_loc, "stride", None)) else 1
        in_stride = int(input_ids.stride(0)) if callable(getattr(input_ids, "stride", None)) else 1
        m_stride = int(dead_mask.stride(0)) if callable(getattr(dead_mask, "stride", None)) else 1
        p_stride = int(positions.stride(0)) if callable(getattr(positions, "stride", None)) else 1
        lb_r = int(lookback_ids.stride(0)) if callable(getattr(lookback_ids, "stride", None)) else lookback_depth
        lb_c = int(lookback_ids.stride(1)) if callable(getattr(lookback_ids, "stride", None)) else 1
        lbm_r = int(lookback_mask.stride(0)) if callable(getattr(lookback_mask, "stride", None)) else lookback_depth
        lbm_c = int(lookback_mask.stride(1)) if callable(getattr(lookback_mask, "stride", None)) else 1

        def _run_engram(_s: int) -> Any:
            if req_kernel is not None and req_subscriptable:
                req_kernel[(grid_t,)](query_start_loc, req_ids, tokens, 1, q_stride, BLOCK_T=block_t)
            op[(grid_t, num_layers)](
                input_ids, token_map, dead_mask, positions, None, query_start_loc, req_ids,
                multipliers, primes, offsets, None, lookback_ids, lookback_mask, output,
                tokens, 0, 0,
                input_stride=in_stride, mask_stride=m_stride, position_stride=p_stride,
                table_stride=0, table_col_stride=0, query_stride=q_stride,
                num_table_rows=0, max_blocks=0, cache_block_size=1,
                MAX_NGRAM=max_ngram, num_heads=num_heads, BLOCK_T=block_t, BLOCK_H=block_h,
                dead_id=dead_id, lookback_depth=lookback_depth,
                lookback_row_stride=lb_r, lookback_col_stride=lb_c,
                lookback_mask_row_stride=lbm_r, lookback_mask_col_stride=lbm_c,
                num_warps=num_warps,
            )
            return output

        return wrap_ring_step(1, _run_engram, retain_outputs=True)
    ids = zeros(torch, tokens, dtype=int64_dt, device=device)
    return wrap_ring_step(1, lambda _s: op(ids, cols), retain_outputs=True)


def _unflatten_vocab_embedding_dims(
    case: Mapping[str, Any], shape: Mapping[str, Any], tokens: int, width: int
) -> tuple[int, int]:
    """Un-flatten legacy 1D ``(tokens * hidden, 1)`` vocab embedding shapes to ``(tokens, hidden)``."""
    min_h = int(OP_CFG["vocab_min_hidden"])
    max_h = int(OP_CFG["vocab_max_hidden"])
    align = int(OP_CFG["vocab_hidden_align"])
    if width != 1 or tokens < min_h:
        return tokens, width
    hint_h = int(case.get("hidden_size_hint") or 0)
    if min_h <= hint_h <= max_h and tokens >= hint_h and tokens % hint_h == 0:
        return max(1, tokens // hint_h), hint_h
    bucket = int(case.get("aclgraph_padded_bucket") or 0)
    if bucket <= 0:
        ckey = case.get("canonical_key")
        if isinstance(ckey, Mapping) and ckey.get("aclgraph_padded_bucket"):
            bucket = int(ckey["aclgraph_padded_bucket"])
    if bucket > 0 and tokens % bucket == 0:
        cand_w = tokens // bucket
        if min_h <= cand_w <= max_h and cand_w % align == 0:
            return bucket, cand_w
    if bucket > 0:
        for cand in OP_CFG["vocab_hidden_candidates"]:
            dim = int(cand)
            if tokens >= dim and tokens % dim == 0 and (tokens // dim) % bucket == 0:
                return max(1, tokens // dim), dim
    for cand in OP_CFG["vocab_hidden_candidates"]:
        dim = int(cand)
        if tokens >= dim and tokens % dim == 0:
            return max(1, tokens // dim), dim
    return tokens, width


def build_vocab_embedding(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(
        torch, case, context, builder="vocab_embedding", upstream_abi="aclnnEmbedding"
    )
    fn_mod = getattr(getattr(torch, "nn", None), "functional", None)
    emb_fn = resolve_op(torch, "npu_embedding", context=context, allow_torch_attr=False) or (
        getattr(fn_mod, "embedding", None) if fn_mod is not None else None
    )
    if not callable(emb_fn):
        emb_fn = require_kernel(
            torch, case, context, ("npu_embedding", "embedding"),
            builder="vocab_embedding", upstream_abi="aclnnEmbedding",
        )
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    eff_tokens, eff_width = _unflatten_vocab_embedding_dims(case, shape, tokens, width)
    vocab = max(2, dim_int(shape, "vocab_size", int(OP_CFG["vocab_size_default"])))
    dtype_name = require_declared_dtype(case)
    extra_rec: dict[str, Any] = {}
    if eff_tokens != tokens:
        extra_rec["eff_tokens"] = eff_tokens
    if eff_width != width:
        extra_rec["eff_width"] = eff_width
    record_actual_shape(
        context, tokens=tokens, width=width, vocab_size=vocab, dtype=dtype_name, **extra_rec
    )
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, (vocab + eff_tokens) * eff_width * eb)
    table = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(vocab, eff_width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    int64_dt = getattr(torch, INT64, None)
    step = max(1, vocab // max(1, eff_tokens))
    arange_fn = getattr(torch, "arange", None)
    if callable(arange_fn):
        idx = (arange_fn(eff_tokens, dtype=int64_dt, device=device) * step) % vocab
    else:
        idx = device_values(
            torch, [(i * step) % vocab for i in range(eff_tokens)], dtype=int64_dt, device=device
        )
    return wrap_ring_step(slots, lambda s: emb_fn(idx, table[s]), retain_outputs=True)


def _factor_categorical_dims(
    case: Mapping[str, Any], shape: Mapping[str, Any], tokens: int, width: int
) -> tuple[int, int]:
    """Factor flattened ``(tokens, 1)`` categorical logits into ``(rows, vocab)``."""
    if "width" not in shape:
        return tokens, int(OP_CFG["vocab_size_default"])
    if width != 1:
        return tokens, max(2, width)
    bucket = int(case.get("aclgraph_padded_bucket") or 0)
    if bucket > 0 and tokens >= bucket * 2 and tokens % bucket == 0:
        return bucket, tokens // bucket
    for cand in (
        int(OP_CFG["vocab_size_default"]),
        int(OP_CFG["dsa_index_topk"]),
        int(OP_CFG["mla_latent_dim"]),
        int(OP_CFG["attention_head_dim"]),
        int(OP_CFG["chunk_size_default"]),
        int(OP_CFG["mx_group_size"]),
    ):
        if tokens >= cand and tokens % cand == 0:
            return max(1, tokens // cand), cand
    return tokens, max(2, width)


def _factor_rejection_dims(
    case: Mapping[str, Any], shape: Mapping[str, Any], tokens: int, width: int
) -> tuple[int, int, int]:
    """Derive ``(num_reqs, spec_steps, eff_vocab)`` for ``rejection_sample``."""
    fallback_vocab = int(OP_CFG["attention_head_dim"])
    max_spec = int(OP_CFG["hc_pre_mult_default"])
    if width == 1:
        bucket = int(case.get("aclgraph_padded_bucket") or 0)
        if bucket > 0 and tokens >= bucket * 2 and tokens % bucket == 0:
            steps_plus_one = tokens // bucket
            return bucket, max(1, steps_plus_one - 1), fallback_vocab
        if bucket > 0 and tokens == bucket:
            return (max(1, bucket // 2) if bucket >= 2 else 1), 1, fallback_vocab
        spec_steps = max(1, min(max_spec, max(1, tokens - 1)))
        num_reqs = max(1, tokens // (spec_steps + 1))
        return num_reqs, spec_steps, fallback_vocab
    spec_steps = max(1, dim_int(shape, "spec_steps", dim_int(shape, "num_speculative_steps", 1)))
    num_reqs = max(1, -(-tokens // (spec_steps + 1)))
    eff_vocab = max(2, width if "width" in shape else fallback_vocab)
    return num_reqs, spec_steps, eff_vocab


def _sampler_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str], extra_modules: Sequence[str] = ()
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates,
            builder=builder, upstream_abi=upstream_abi, extra_modules=extra_modules,
        )
        resolved = resolved_kernel_name(
            torch, op, candidates, context, extra_modules=extra_modules
        )
        shape, device = shape_of(case), device_of(context)
        tokens = dim_int(shape, "tokens")
        vocab = max(1, dim_int(shape, "width", int(OP_CFG["vocab_size_default"])))
        fp32 = getattr(torch, FLOAT32, None)
        int32_dt = getattr(torch, INT32, None)
        int64_dt = getattr(torch, INT64, None)
        fp32_eb = int(OP_CFG["float32_element_bytes"])
        if builder == "categorical_sampler" and resolved == "categorical_sample":
            ensure_triton_device_properties(torch, context)
            eff_tokens, eff_vocab = _factor_categorical_dims(case, shape, tokens, vocab)
            extra_rec: dict[str, Any] = {}
            if eff_tokens != tokens:
                extra_rec["eff_tokens"] = eff_tokens
            if eff_vocab != vocab:
                extra_rec["eff_vocab"] = eff_vocab
            record_actual_shape(context, tokens=tokens, width=vocab, vocab_size=eff_vocab, **extra_rec)
            slots = cold_ring_slot_count(case, context, eff_tokens * eff_vocab * fp32_eb)
            logits_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(eff_tokens, eff_vocab),
                dtype=fp32, dtype_name=FLOAT32, device=device,
            )
            idx_map = device_values(torch, list(range(eff_tokens)), dtype=int32_dt, device=device)
            temperature = ones(torch, eff_tokens, dtype=fp32, device=device)
            seed = ones(torch, eff_tokens, dtype=int64_dt, device=device)
            pos = zeros(torch, eff_tokens, dtype=int64_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(logits_ring[s], idx_map, temperature, seed, pos, True, False),
                retain_outputs=True,
            )
        if builder == "rejection_sampler" and resolved == "rejection_sample":
            ensure_triton_device_properties(torch, context)
            num_reqs, spec_steps, eff_vocab = _factor_rejection_dims(case, shape, tokens, vocab)
            steps_plus_one = spec_steps + 1
            num_logits = num_reqs * steps_plus_one
            record_actual_shape(
                context, tokens=tokens, width=vocab, vocab_size=eff_vocab,
                num_reqs=num_reqs, spec_steps=spec_steps, num_logits=num_logits,
            )
            slots = cold_ring_slot_count(case, context, num_logits * eff_vocab * fp32_eb)
            target_ring = slice_ring_tensors(
                torch, context, num_slots=slots, dims=(num_logits, eff_vocab),
                dtype=fp32, dtype_name=FLOAT32, device=device,
            )
            draft_sampled = zeros(torch, num_logits, dtype=int64_dt, device=device)
            cu_vals = [req * steps_plus_one for req in range(num_reqs + 1)]
            cu_num_logits = device_values(torch, cu_vals, dtype=int32_dt, device=device)
            pos = zeros(torch, num_logits, dtype=int64_dt, device=device)
            idx_mapping = device_values(torch, list(range(num_reqs)), dtype=int32_dt, device=device)
            exp_idx = device_values(
                torch, [req for req in range(num_reqs) for _ in range(steps_plus_one)],
                dtype=int32_dt, device=device,
            )
            exp_pos = device_values(
                torch, [step for _ in range(num_reqs) for step in range(steps_plus_one)],
                dtype=int32_dt, device=device,
            )
            temperature = ones(torch, num_reqs, dtype=fp32, device=device)
            seed = ones(torch, num_reqs, dtype=int64_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    target_ring[s], None, draft_sampled, cu_num_logits, pos,
                    idx_mapping, exp_idx, exp_pos, temperature, seed, spec_steps,
                    use_entropy_verify=False,
                ),
                retain_outputs=True,
            )
        record_actual_shape(context, tokens=tokens, width=vocab, vocab_size=vocab)
        probs = ones(torch, tokens, vocab, dtype=fp32, device=device)
        if builder == "categorical_sampler":
            return wrap_ring_step(1, lambda _s: op(probs, 1), retain_outputs=True)
        draft_ids = zeros(torch, tokens, dtype=int32_dt, device=device)
        return wrap_ring_step(1, lambda _s: op(probs, draft_ids), retain_outputs=True)

    return build


def _binary_ew_builder(
    *, builder: str, upstream_abi: str, op_name: str
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        require_npu_surface(torch, case, context, builder=builder, upstream_abi=upstream_abi)
        op = resolve_op(torch, op_name, context=context, allow_torch_attr=True)
        if not callable(op):
            raise_unmodeled(case, builder=builder, upstream_abi=upstream_abi, reason=f"{op_name}_missing")
        device = device_of(context)
        tokens, width = dims_2d(case)
        record_actual_shape(context, tokens=tokens, width=width)
        dtype = resolve_case_dtype(torch, case)
        eb = element_bytes(require_declared_dtype(case))
        slots = cold_ring_slot_count(
            case, context, tokens * width * eb * int(OP_CFG["binary_io_tensor_count"])
        )
        a_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )
        b_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )
        out_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )

        return _preallocated_step(
            case, context, builder=builder, upstream_abi=upstream_abi,
            op=op, slots=slots, outputs=out_ring,
            operands=lambda slot: (a_ring[slot], b_ring[slot]),
        )

    return build


def _vector_pack_candidates(upstream_abi: str, *, explicit_abi: bool = True) -> tuple[str, ...]:
    if upstream_abi in {"_prepare_local_sort_inputs", "_local_sort_inputs"}:
        return (upstream_abi,)
    if upstream_abi == "_pack_candidates":
        return ("_pack_candidates",)
    if upstream_abi == "pack_local_candidates":
        return ("pack_local_candidates",)
    if explicit_abi:
        return ("_pack_sorted_candidates",)
    return ("_pack_sorted_candidates", "vector_pack_indices")


def _vector_pack_core_count(
    torch: Any, context: Mapping[str, Any], extra_mods: Sequence[str]
) -> int:
    for mod_name in ("vllm_ascend.ops.triton.triton_utils", *extra_mods):
        mod = _lazy_module(mod_name, {**context, "torch": torch})
        get_cores = getattr(mod, "get_vectorcore_num", None) if mod is not None else None
        if callable(get_cores):
            return max(1, int(get_cores()))
    return int(OP_CFG["vector_pack_default_cores"])


def build_vector_pack_indices(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """[Cohesive-Pipeline] Bind exact ``sharded_indexer`` bare Triton kernels (or explicit composite/gather ABI)."""
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    raw_abi = str(case.get("upstream_abi") or key.get("upstream_abi") or "").strip()
    upstream_abi = raw_abi or "_pack_sorted_candidates"
    if upstream_abi == "aclnnIndexSelect":
        return build_strided_gather(torch, case, context)
    boundary = _case_boundary(case, context)
    extra_mods = ("vllm_ascend.ops.triton.sharded_indexer",)
    candidates = _vector_pack_candidates(upstream_abi, explicit_abi=bool(raw_abi))
    if upstream_abi == "pack_local_candidates" and boundary == "device_kernel":
        raise_unmodeled(
            case,
            builder="vector_pack_indices",
            upstream_abi=upstream_abi,
            reason="composite_wrapper_disallowed_for_device_kernel",
            candidates=candidates,
            context=context,
        )
    op = require_kernel(
        torch, case, context, candidates,
        builder="vector_pack_indices", upstream_abi=upstream_abi,
        extra_modules=extra_mods,
    )
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    shape, device = shape_of(case), device_of(context)
    tokens, width = dims_2d(case)
    topk = max(1, dim_int(shape, "topk", width if width > 1 else int(OP_CFG["dsa_index_topk"])))
    rows = max(1, dim_int(shape, "rows", tokens))
    world_size = max(
        2,
        dim_int(shape, "world_size", int(case.get("world_size") or OP_CFG["vector_pack_default_world_size"])),
    )
    interleave = max(1, dim_int(shape, "interleave", 1))
    dtype_name = require_declared_dtype(case)
    if resolved == "_pack_sorted_candidates" and dtype_name.lower() in {"fp16", "float16", "half"}:
        raise_unmodeled(
            case, builder="vector_pack_indices", upstream_abi=upstream_abi,
            reason="pack_sorted_candidates_score_dtype_unsupported:fp16",
            candidates=candidates, context=context,
        )
    if dtype_name.lower() not in {"fp32", FLOAT32, "bf16", BFLOAT16}:
        raise_unmodeled(
            case, builder="vector_pack_indices", upstream_abi=upstream_abi,
            reason=f"vector_pack_indices_score_dtype_unsupported:{dtype_name}",
            candidates=candidates, context=context,
        )
    score_dt = resolve_case_dtype(torch, case)
    int32_dt = getattr(torch, INT32, None)
    eb = element_bytes(dtype_name)
    int32_eb = int(OP_CFG["float32_element_bytes"])
    actual_extra: dict[str, Any] = {}
    if "rows" in shape:
        actual_extra["rows"] = rows
    if resolved == "pack_local_candidates":
        actual_extra["composite_wrapper"] = True
    record_actual_shape(
        context,
        tokens=tokens,
        width=width,
        topk=topk,
        world_size=world_size,
        interleave=interleave,
        dtype=dtype_name,
        pack_kernel=resolved,
        **actual_extra,
    )
    slots = cold_ring_slot_count(case, context, rows * topk * (eb + int32_eb + int32_eb * 2))
    scores_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, 1, topk),
        dtype=score_dt, dtype_name=dtype_name, device=device,
    )
    indices_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, 1, topk),
        dtype=int32_dt, dtype_name=INT32, device=device,
    )
    arange_fn = getattr(torch, "arange", None)
    if callable(arange_fn):
        idx_base = arange_fn(topk, dtype=int32_dt, device=device).view(1, 1, topk).expand(rows, 1, topk)
        for slot_t in indices_ring:
            slot_t.copy_(idx_base)
    if resolved == "_local_sort_inputs":
        ensure_triton_device_properties(torch, context)
        return wrap_ring_step(
            slots, lambda s: op(indices_ring[s], scores_ring[s]), retain_outputs=True
        )
    if resolved == "_prepare_local_sort_inputs":
        ensure_triton_device_properties(torch, context)
        if not callable(getattr(op, "__getitem__", None)):
            raise_unmodeled(
                case,
                builder="vector_pack_indices",
                upstream_abi=upstream_abi,
                reason="triton_jit_kernel_not_subscriptable",
                candidates=candidates,
                context=context,
            )
        fp32_dt = getattr(torch, FLOAT32, score_dt)
        keys_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(rows, 1, topk),
            dtype=fp32_dt, dtype_name=FLOAT32, device=device,
        )
        vals_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(rows, 1, topk),
            dtype=fp32_dt, dtype_name=FLOAT32, device=device,
        )
        programs = min(rows, _vector_pack_core_count(torch, context, extra_mods))
        block = 1 << (topk - 1).bit_length()
        op_args = vars(op).get("arg_names", ())
        visible_args: tuple[Any, ...] = ()
        if "visible_lengths_ptr" in op_args:
            visible_lengths = device_values(torch, [topk] * rows, dtype=int32_dt, device=device)
            visible_args = (visible_lengths,)

        def _run_prepare(slot: int) -> Any:
            ind, scr, keys, vals = indices_ring[slot], scores_ring[slot], keys_ring[slot], vals_ring[slot]
            i_r = int(ind.stride(0)) if callable(getattr(ind, "stride", None)) else topk
            i_c = int(ind.stride(-1)) if callable(getattr(ind, "stride", None)) else 1
            s_r = int(scr.stride(0)) if callable(getattr(scr, "stride", None)) else topk
            s_c = int(scr.stride(-1)) if callable(getattr(scr, "stride", None)) else 1
            op[(programs,)](ind, scr, keys, vals, rows, i_r, i_c, s_r, s_c, topk, block, *visible_args)
            return keys, vals

        return wrap_ring_step(slots, _run_prepare, retain_outputs=True)
    if resolved == "_pack_candidates":
        ensure_triton_device_properties(torch, context)
        if not callable(getattr(op, "__getitem__", None)):
            raise_unmodeled(
                case,
                builder="vector_pack_indices",
                upstream_abi=upstream_abi,
                reason="triton_jit_kernel_not_subscriptable",
                candidates=candidates,
                context=context,
            )
        packed_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(rows, topk, 2),
            dtype=int32_dt, dtype_name=INT32, device=device,
        )
        block = int(OP_CFG["attention_head_dim"]) * 2
        rows_per_prog = int(OP_CFG["topk_gating_default"])
        grid_r = (rows + rows_per_prog - 1) // rows_per_prog
        grid_c = (topk + block - 1) // block

        def _run_pack_plain(slot: int) -> Any:
            ind, scr, out = indices_ring[slot], scores_ring[slot], packed_ring[slot]
            i_r = int(ind.stride(0)) if callable(getattr(ind, "stride", None)) else topk
            i_c = int(ind.stride(-1)) if callable(getattr(ind, "stride", None)) else 1
            s_r = int(scr.stride(0)) if callable(getattr(scr, "stride", None)) else topk
            s_c = int(scr.stride(-1)) if callable(getattr(scr, "stride", None)) else 1
            op[(grid_r, grid_c)](
                ind, scr, out, rows,
                i_r, s_r, i_c, s_c,
                topk, world_size, 0, interleave, block, rows_per_prog,
            )
            return out

        return wrap_ring_step(slots, _run_pack_plain, retain_outputs=True)
    if resolved == "_pack_sorted_candidates":
        ensure_triton_device_properties(torch, context)
        max_fused = int(OP_CFG["dsa_index_topk"])
        if not callable(getattr(op, "__getitem__", None)):
            raise_unmodeled(
                case,
                builder="vector_pack_indices",
                upstream_abi=upstream_abi,
                reason="triton_jit_kernel_not_subscriptable",
                candidates=candidates,
                context=context,
            )
        if topk < 2 or topk > max_fused or (topk & (topk - 1)) != 0:
            raise_unmodeled(
                case,
                builder="vector_pack_indices",
                upstream_abi=upstream_abi,
                reason="pack_sorted_candidates_topk_unsupported",
                candidates=candidates,
                context=context,
            )
        packed_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(rows, topk, 2),
            dtype=int32_dt, dtype_name=INT32, device=device,
        )
        cores = _vector_pack_core_count(torch, context, extra_mods)
        log_block = topk.bit_length() - 1
        score_bits = int(
            OP_CFG["vector_pack_score_bits_fp32"]
            if dtype_name.lower() in {"fp32", FLOAT32}
            else OP_CFG["vector_pack_score_bits_bf16"]
        )
        programs = min(rows, cores)

        def _run_pack_sorted(slot: int) -> Any:
            ind, scr, out = indices_ring[slot], scores_ring[slot], packed_ring[slot]
            i_r = int(ind.stride(0)) if callable(getattr(ind, "stride", None)) else topk
            i_c = int(ind.stride(-1)) if callable(getattr(ind, "stride", None)) else 1
            s_r = int(scr.stride(0)) if callable(getattr(scr, "stride", None)) else topk
            s_c = int(scr.stride(-1)) if callable(getattr(scr, "stride", None)) else 1
            arg_names = tuple(getattr(op, "arg_names", ()) or ())
            extra_kw: dict[str, Any] = {"SCORE_BITS": score_bits, "multibuffer": False}
            if "visible_lengths_ptr" in arg_names:
                extra_kw["visible_lengths_ptr"] = None
            op[(programs,)](
                ind, scr, out, rows,
                i_r, i_c, s_r, s_c,
                world_size, 0, interleave, log_block,
                **extra_kw,
            )
            return out

        return wrap_ring_step(slots, _run_pack_sorted, retain_outputs=True)
    if resolved == "pack_local_candidates":
        ensure_triton_device_properties(torch, context)
        return wrap_ring_step(
            slots,
            lambda s: op(
                indices_ring[s], scores_ring[s], world_size, 0, interleave,
                sort_candidates=True, fuse_sort=True,
            ),
            retain_outputs=True,
        )
    return wrap_ring_step(
        slots, lambda s: op(indices_ring[s], scores_ring[s]), retain_outputs=True
    )


def build_strided_gather(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(
        torch, case, context, builder="strided_gather", upstream_abi="aclnnIndexSelect"
    )
    device, shape = device_of(context), shape_of(case)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(require_declared_dtype(case))
    if "length" in shape:
        tokens = dim_int(shape, "length")
        row_bytes = dim_int(shape, "row_bytes", int(OP_CFG["gather_row_bytes"]))
        stride_bytes = dim_int(shape, "stride_bytes", int(OP_CFG["cacheline_bytes"]))
        width = max(1, row_bytes // eb)
        step_stride = max(1, stride_bytes // max(1, row_bytes))
        rows = max(tokens, tokens * step_stride)
    else:
        tokens, width = dims_2d(case)
        step_stride = 1
        rows = max(tokens, dim_int(shape, "rows", tokens * 2))
    record_actual_shape(context, length=tokens, tokens=tokens, rows=rows, width=width,
                        stride_bytes=step_stride * width * eb)
    slots = cold_ring_slot_count(case, context, (rows + tokens) * width * eb)
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, width), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    out_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    idx = (
        torch.tensor(
            [i * step_stride for i in range(tokens)],
            dtype=getattr(torch, INT64, None),
            device=device,
        )
        if step_stride > 1 and hasattr(torch, "tensor")
        else zeros(torch, tokens, dtype=getattr(torch, INT64, None), device=device)
    )

    return _preallocated_step(
        case, context, builder="strided_gather", upstream_abi="aclnnIndexSelect",
        op=getattr(torch, "index_select", None), slots=slots, outputs=out_ring,
        operands=lambda slot: (src[slot], 0, idx),
    )


def build_dtype_cast(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    src_name = require_declared_dtype(case)
    dst_raw = case.get("output_dtype")
    dtypes = case.get("dtypes")
    if dst_raw is None and isinstance(dtypes, Mapping):
        dst_raw = dtypes.get("output")
    if not isinstance(dst_raw, str) or not dst_raw.strip():
        raise ProfilerUsageError("bench_output_dtype_missing: dtype_cast requires explicit output_dtype")
    dst_name = dst_raw.strip()
    require_npu_surface(torch, case, context, builder="dtype_cast", upstream_abi="aclnnCast")
    device = device_of(context)
    tokens, width = dims_2d(case)
    src_dt = resolve_case_dtype(torch, case)
    dst_dt = resolve_case_dtype(torch, {"dtype": dst_name})
    record_actual_shape(context, tokens=tokens, width=width, dtype=src_name, output_dtype=dst_name)
    slots = cold_ring_slot_count(
        case, context, tokens * width * (element_bytes(src_name) + element_bytes(dst_name))
    )
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=src_dt,
        dtype_name=src_name, device=device,
    )
    dst = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dst_dt,
        dtype_name=dst_name, device=device,
    )
    return wrap_ring_step(slots, lambda s: dst[s].copy_(src[s]))


def build_tensor_copy(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(
        torch, case, context, builder="tensor_copy", upstream_abi="aclnnInplaceCopy"
    )
    device = device_of(context)
    tokens, width = dims_2d(case)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(context, tokens=tokens, width=width, dtype=dtype_name)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, tokens * width * eb * 2)
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    dst = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    return wrap_ring_step(slots, lambda s: dst[s].copy_(src[s]))


def build_tensor_fill(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(
        torch, case, context, builder="tensor_fill", upstream_abi="aclnnInplaceZero"
    )
    device = device_of(context)
    tokens, width = dims_2d(case)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(context, tokens=tokens, width=width, dtype=dtype_name)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, tokens * width * eb)
    dst = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    return wrap_ring_step(slots, lambda s: dst[s].zero_())


def build_tensor_pad(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="tensor_pad", upstream_abi="aclnnPadV3")
    fn_mod = getattr(getattr(torch, "nn", None), "functional", None)
    pad_fn = resolve_op(torch, "tensor_pad", context=context, allow_torch_attr=False) or resolve_op(
        torch, "constant_pad_nd", context=context, allow_torch_attr=True
    ) or (getattr(fn_mod, "pad", None) if fn_mod is not None else None)
    if not callable(pad_fn):
        pad_fn = require_kernel(
            torch, case, context, ("tensor_pad", "constant_pad_nd"),
            builder="tensor_pad", upstream_abi="aclnnPadV3",
        )
    device = device_of(context)
    tokens, width = dims_2d(case)
    pad_w = int(OP_CFG["pad_width_default"])
    dtype_name = require_declared_dtype(case)
    record_actual_shape(context, tokens=tokens, width=width, pad_width=pad_w, dtype=dtype_name)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, tokens * (width + pad_w) * eb * 2)
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    return wrap_ring_step(slots, lambda s: pad_fn(src[s], (0, pad_w)), retain_outputs=True)


def build_index_add(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="index_add", upstream_abi="aclnnIndexAdd")
    device, shape = device_of(context), shape_of(case)
    tokens, width = dims_2d(case)
    rows = max(1, dim_int(shape, "rows", tokens))
    record_actual_shape(context, tokens=tokens, width=width, rows=rows)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(require_declared_dtype(case))
    slots = cold_ring_slot_count(case, context, (rows + tokens) * width * eb)
    dst = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(rows, width), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, width), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    contention = str(case.get("contention") or "")
    if contention == "shared_cacheline":
        idx = zeros(torch, tokens, dtype=getattr(torch, INT64, None), device=device)
    else:
        stride = max(1, -(-int(OP_CFG["cacheline_bytes"]) // max(1, width * eb)))
        values = (
            [(item * stride) % rows for item in range(tokens)]
            if contention == "disjoint_cacheline" else [0] * tokens
        )
        idx = device_values(torch, values, dtype=getattr(torch, INT64, None), device=device)
    return wrap_ring_step(slots, lambda s: dst[s].index_add_(0, idx, src[s]))


RECURRENT_MHC_BUILDERS: dict[str, Callable[..., Callable[[], Any]]] = {
    "causal_conv1d_fn": _conv1d_builder(
        builder="causal_conv1d_fn", upstream_abi="aclnnCausalConv1d",
        candidates=("causal_conv1d_fn", "npu_causal_conv1d"), update=False,
    ),
    "causal_conv1d_update": _conv1d_builder(
        builder="causal_conv1d_update", upstream_abi="aclnnCausalConv1dUpdate",
        candidates=("npu_causal_conv1d_update", "npu_fused_causal_conv1d", "causal_conv1d_update"), update=True,
    ),
    "fused_gdn_gating": recurrent_builder(
        builder="fused_gdn_gating", upstream_abi="fused_gdn_gating_kernel",
        candidates=("npu_fused_gdn_gating", "fused_gdn_gating_patch", "fused_gdn_gating"),
        extra_modules=("vllm_ascend.ops.triton.fused_gdn_gating", "fla.ops.gated_delta_rule"),
    ),
    "chunk_gated_delta_rule": recurrent_builder(
        builder="chunk_gated_delta_rule", upstream_abi="aclnnChunkGatedDeltaRuleFwd",
        candidates=("npu_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
        extra_modules=("fla.ops.gated_delta_rule",),
    ),
    "chunk_gdn_fwd_prepare": recurrent_builder(
        builder="chunk_gdn_fwd_prepare", upstream_abi="aclnnChunkGatedDeltaRuleFwdPrepare",
        candidates=("npu_chunk_gated_delta_rule_fwd_prepare", "chunk_gdn_fwd_prepare"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.gated_delta_rule.chunk"),
    ),
    "chunk_gdn_fwd_h": recurrent_builder(
        builder="chunk_gdn_fwd_h", upstream_abi="aclnnChunkFwdH",
        candidates=("npu_chunk_fwd_h", "npu_chunk_gated_delta_rule_fwd_h", "chunk_gated_delta_rule_fwd_h", "chunk_gdn_fwd_h"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.common.chunk_delta_h"),
    ),
    "chunk_gdn_fwd_o": recurrent_builder(
        builder="chunk_gdn_fwd_o", upstream_abi="aclnnChunkFwdO",
        candidates=("npu_chunk_fwd_o", "chunk_fwd_o", "chunk_gdn_fwd_o"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.common.chunk_o"),
    ),
    "recurrent_gated_delta_rule": recurrent_builder(
        builder="recurrent_gated_delta_rule", upstream_abi="aclnnRecurrentGatedDeltaRule",
        candidates=("npu_recurrent_gated_delta_rule", "recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.gated_delta_rule"),
    ),
    "recurrent_gdn_recover_ssm": recurrent_builder(
        builder="recurrent_gdn_recover_ssm", upstream_abi="aclnnRecurrentGatedDeltaRule",
        candidates=(
            "npu_recurrent_gated_delta_rule",
            "recurrent_gated_delta_rule",
            "recurrent_gdn_recover_ssm",
            "fused_recurrent_gated_delta_rule",
        ),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.gated_delta_rule"),
    ),
    "chunk_kda_fwd": recurrent_builder(
        builder="chunk_kda_fwd", upstream_abi="aclnnChunkKdaFwd",
        candidates=("npu_chunk_kda_fwd", "chunk_kda_fwd", "chunk_kda"),
        extra_modules=("fla_npu.ops.ascendc", "vllm_ascend.ops.triton.kda", "vllm_ascend.ops.triton.kda.kda", "fla.ops.kda"),
    ),
    "kda_chunk_products": recurrent_builder(
        builder="kda_chunk_products", upstream_abi="aclnnChunkKdaFwdPrepare",
        candidates=("npu_chunk_kda_fwd_prepare", "chunk_kda_bwd_wy_intra", "kda_chunk_products"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.kda.chunk_intra"),
    ),
    "kda_chunk_output": recurrent_builder(
        builder="kda_chunk_output", upstream_abi="aclnnChunkKdaFwdFinalize",
        candidates=("npu_chunk_kda_fwd_finalize", "kda_chunk_output", "chunk_fwd_o"),
        extra_modules=("fla_npu.ops.ascendc", "fla.ops.kda", "fla.ops.common.chunk_o"),
    ),
    "kda_triangular_solve": recurrent_builder(
        builder="kda_triangular_solve", upstream_abi="solve_tril_16x16_kernel",
        candidates=("npu_solve_tri", "solve_tril_kda", "solve_tril", "npu_solve_tril", "kda_triangular_solve"),
        extra_modules=(
            "fla_npu.ops.ascendc",
            "vllm_ascend.ops.triton.kda.solve_tril",
            "vllm_ascend.ops.triton.fla.solve_tril",
            "fla.ops.utils.solve_tril",
        ),
        tril=True,
    ),
    "kda_wy_transform": recurrent_builder(
        builder="kda_wy_transform", upstream_abi="recompute_w_u_fwd_kernel",
        candidates=("npu_recompute_w_u_fwd", "recompute_w_u_fwd", "kda_wy_transform"),
        extra_modules=("fla_npu.ops.ascendc", "vllm_ascend.ops.triton.fla.wy_fast", "fla.ops.kda.wy_fast"),
    ),
    "fused_recurrent_kda": recurrent_builder(
        builder="fused_recurrent_kda", upstream_abi="aclnnRecurrentKda",
        candidates=("npu_recurrent_kda", "fused_recurrent_kda"),
        extra_modules=("vllm_ascend.ops.triton.kda", "vllm_ascend.ops.triton.kda.kda", "fla.ops.kda"),
    ),
    "ssm_state_gather": _ssm_state_builder(
        builder="ssm_state_gather", upstream_abi="_gather_ssm_states_kernel",
        candidates=("ssm_state_gather", "gather_ssm_states"),
        extra_modules=("vllm_ascend.ops.triton.mamba.state_index",),
    ),
    "ssm_state_scatter": _ssm_state_builder(
        builder="ssm_state_scatter", upstream_abi="_scatter_ssm_states_kernel",
        candidates=("ssm_state_scatter", "scatter_ssm_states_", "scatter_ssm_states"),
        extra_modules=("vllm_ascend.ops.triton.mamba.state_index",),
    ),
    "hc_pre": _mhc_builder(
        builder="hc_pre", upstream_abi="aclnnHcPre",
        candidates=("npu_hc_pre_v2", "npu_hc_pre_v3", "npu_hc_pre", "hc_pre", "npu_mhc_pre"),
    ),
    "hc_post": _mhc_builder(
        builder="hc_post", upstream_abi="aclnnHcPost", candidates=("npu_hc_post", "hc_post", "npu_mhc_post"),
    ),
    "hc_combine_norm": _mhc_builder(
        builder="hc_combine_norm", upstream_abi="_hc_combine_norm_kernel",
        candidates=("hc_combine_norm", "qwen4_exp_ascend_hc_combine_norm", "_hc_combine_norm_kernel"),
        extra_modules=("vllm_ascend.ops.triton.qwen4_exp.hc",),
    ),
    "mhc_stream_mix": _mhc_builder(
        builder="mhc_stream_mix", upstream_abi="mhc_hc_combine_kernel",
        candidates=("npu_mhc_stream_mix", "mhc_stream_mix", "hc_gate_mix", "qwen4_exp_ascend_hc_gate_mix"),
        extra_modules=("vllm_ascend.ops.triton.qwen4_exp.hc",),
    ),
    "attn_res_prefix": build_attn_res_prefix,
    "vocab_embedding": build_vocab_embedding,
    "ple_lookup": build_ple_lookup,
    "engram_ngram_hash": build_engram_ngram_hash,
    "engram_uva_h2d": build_engram_uva_h2d,
    "gated_mul_add": _binary_ew_builder(
        builder="gated_mul_add", upstream_abi="aclnnMul", op_name="mul"
    ),
    "rejection_sampler": _sampler_builder(
        builder="rejection_sampler", upstream_abi="rejection_sample_kernel",
        candidates=("npu_rejection_sample", "rejection_sample", "rejection_sampler"),
        extra_modules=("vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils",),
    ),
    "categorical_sampler": _sampler_builder(
        builder="categorical_sampler", upstream_abi="_categorical_sample_kernel",
        candidates=("npu_categorical_sampler", "categorical_sample", "categorical_sampler", "multinomial"),
        extra_modules=("vllm_ascend.ops.triton.sample.categorical_sample",),
    ),
    "vector_add": _binary_ew_builder(builder="vector_add", upstream_abi="aclnnAdd", op_name="add"),
    "vector_mul_gate": _binary_ew_builder(
        builder="vector_mul_gate", upstream_abi="aclnnMul", op_name="mul"
    ),
    "vector_pack_indices": build_vector_pack_indices,
    "dtype_cast": build_dtype_cast,
    "tensor_copy": build_tensor_copy,
    "tensor_fill": build_tensor_fill,
    "tensor_pad": build_tensor_pad,
    "strided_gather": build_strided_gather,
    "index_add": build_index_add,
}

__all__ = ["RECURRENT_MHC_BUILDERS"]
