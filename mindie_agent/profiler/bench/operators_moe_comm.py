# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense/quantized/grouped GEMM, MoE routing, MC2 and HCCL collective builders.

[Role]
  Implement the 24 canonical GEMM, MoE gating/routing, MC2, matmul-collective
  and HCCL collective builders (plus S0/collective microbench aliases) with
  ``ACL_FORMAT_FRACTAL_NZ`` (29) weight casting, dedicated ``w4a8`` INT4
  routing and multi-slot cold-ring rotation across inputs, weights and outputs.

[Invariants]
  * ``w4a8`` / ``int4`` never falls through to INT8 ``npu_quant_matmul``; it
    dispatches to ``npu_weight_quant_batchmatmul`` or INT4-packed
    ``npu_grouped_matmul`` with ``ACL_FORMAT_FRACTAL_NZ`` (29).
  * Collectives require an active ``torch.distributed`` process group or fused
    MC2/HCCL kernel; missing kernels raise ``BenchUnmodeledOperatorError``.

[Timeouts & Locks]
  Pure setup outside the timed window; no locks or threads.

[Side-Effect Policy]
  Allocates tensors and enqueues HCCL/NPU work only on the caller ``torch``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from typing import Any

from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerUsageError

from .operators_common import (
    A5_ONLY_FP8_DTYPES,
    BFLOAT16,
    DTYPE_NAMES,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    OP_CFG,
    UINT8,
    cast_weight_nz,
    charge_alloc_bytes,
    cold_ring_slot_count,
    device_of,
    device_values,
    dim_int,
    dims_2d,
    element_bytes,
    ensure_triton_device_properties,
    materialize_contiguous_zero_offset,
    ones,
    raise_unmodeled,
    record_actual_shape,
    require_declared_dtype,
    require_kernel,
    require_npu_surface,
    resolve_case_dtype,
    resolve_nd_shape,
    resolve_npu_dtype,
    resolve_op,
    resolve_stride_dims,
    resolve_topk_dim,
    resolved_kernel_name,
    shape_of,
    slice_ring_tensors,
    torch_dtype,
    upstream_2d_input,
    upstream_input,
    wrap_ring_step,
    zeros,
)


def _case_dtypes_map(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    ctx_meta = (context or {}).get("_case_meta")
    ckey = case.get("canonical_key")
    for source in (
        ctx_meta.get("dtypes") if isinstance(ctx_meta, Mapping) else None,
        ckey.get("dtypes") if isinstance(ckey, Mapping) else None,
        case.get("dtypes"),
    ):
        if isinstance(source, Mapping):
            for key, val in source.items():
                if key == "weight_scale" or (val is not None and str(val).strip()):
                    merged[str(key)] = val
    return merged

def _case_dtype_and_wfmt(
    case: Mapping[str, Any], context: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    dtype_str = str(case.get("dtype") or "").strip().lower()
    meta = case.get("metadata") if isinstance(case.get("metadata"), Mapping) else {}
    dtypes = _case_dtypes_map(case, context)
    wfmt = str(
        (meta or {}).get("weight_format")
        or case.get("weight_format")
        or case.get("weight_dtype")
        or dtypes.get("weight")
        or ""
    ).strip().lower()
    return dtype_str, wfmt

def _is_mxfp4(case: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> bool:
    dtype_str, wfmt = _case_dtype_and_wfmt(case, context)
    return dtype_str == "mxfp4" or wfmt == "mxfp4"

def _is_mxfp8(case: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> bool:
    dtype_str, wfmt = _case_dtype_and_wfmt(case, context)
    return dtype_str == "mxfp8" or wfmt == "mxfp8"

def _is_w4a16(case: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> bool:
    dtype_str, wfmt = _case_dtype_and_wfmt(case, context)
    layout = str(case.get("layout") or "").strip().lower()
    has_w4 = dtype_str in {"w4a16", "int4"} or wfmt in {"w4a16", "int4"} or "int4" in layout
    if not has_w4:
        return False
    if dtype_str == "w4a16" or wfmt == "w4a16":
        return True
    dtypes = _case_dtypes_map(case, context)
    in_dt = str(dtypes.get("input") or dtype_str).strip().lower()
    return in_dt in {"bf16", "bfloat16", "fp16", "float16", "half"} or "group32" in layout

def _is_w4a8(case: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> bool:
    if _is_w4a16(case, context):
        return False
    dtype_str, wfmt = _case_dtype_and_wfmt(case, context)
    layout = str(case.get("layout") or "").strip().lower()
    return dtype_str in {"w4a8", "int4"} or wfmt in {"w4a8", "int4"} or "int4" in layout

def _transpose_dims(tensor: Any, d0: int, d1: int) -> Any:
    tr = getattr(tensor, "transpose", None)
    if callable(tr):
        return tr(d0, d1)
    if d0 == 0 and d1 == 1:
        t_fn = getattr(tensor, "t", None)
        if callable(t_fn):
            return t_fn()
    return tensor

def _mx_aligned_k(k: int) -> int:
    align = int(OP_CFG["mx_group_size"]) * int(OP_CFG["mx_scale_pair_size"])
    if k < align or k % align != 0:
        return max(align, ((k + align - 1) // align) * align)
    return k

_QUANT_MATMUL_OUT_ALIASES: dict[str, str] = {
    "bf16": BFLOAT16,
    "bfloat16": BFLOAT16,
    "fp16": "fp16",
    "float16": "fp16",
    "half": "fp16",
    "int8": INT8,
    "int32": INT32,
}


_QUANT_MATMUL_SCALE_ALIASES: dict[str, tuple[str, str]] = {
    "bf16": (BFLOAT16, "bf16"),
    "bfloat16": (BFLOAT16, "bf16"),
    "fp16": ("fp16", "fp16"),
    "float16": ("fp16", "fp16"),
    "half": ("fp16", "fp16"),
    "fp32": (FLOAT32, "fp32"),
    "float32": (FLOAT32, "fp32"),
    "int64": (INT64, "int64"),
    "uint64": ("uint64", "uint64"),
}


def _resolve_quant_matmul_output_dtype(
    torch: Any,
    case: Mapping[str, Any],
    *,
    in_name: str,
    allowed: frozenset[str],
    context: Mapping[str, Any] | None = None,
) -> tuple[str, Any]:
    dtypes_map = _case_dtypes_map(case, context)
    raw_out = str(case.get("output_dtype") or dtypes_map.get("output") or "").strip().lower()
    if not raw_out:
        out_name = BFLOAT16
    else:
        out_name = _QUANT_MATMUL_OUT_ALIASES.get(raw_out, "")
        if out_name not in allowed:
            raise ProfilerUsageError(
                f"bench_quant_matmul_output_dtype_unsupported: output_dtype={raw_out!r} "
                f"is unsupported for {in_name} quant_matmul"
            )
    out_dt = torch_dtype(torch, out_name)
    if out_dt is None:
        raise ProfilerUsageError(
            f"bench_quant_matmul_output_dtype_unsupported: output_dtype={out_name!r} is unavailable"
        )
    return out_name, out_dt


def _resolve_quant_matmul_scale_dtype(
    torch: Any,
    dtypes_map: Mapping[str, Any],
) -> tuple[str, Any]:
    raw = require_declared_dtype(dtypes_map, field="weight_scale").lower()
    dt_key, label = _QUANT_MATMUL_SCALE_ALIASES.get(raw, (raw, raw))
    resolved = torch_dtype(torch, dt_key)
    if raw not in _QUANT_MATMUL_SCALE_ALIASES or resolved is None:
        raise ProfilerUsageError(f"bench_quant_matmul_weight_scale_dtype_unsupported: {raw}")
    return label, resolved


def _require_mx_dtype(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], name: str, *, grouped: bool = False
) -> Any:
    dtype = resolve_npu_dtype(torch, context, name)
    if dtype is None:
        builder = "grouped_matmul" if grouped else "quant_matmul"
        raise_unmodeled(
            case, builder=builder,
            upstream_abi="aclnnGroupedMatmulV5" if grouped else "aclnnQuantMatmulV5",
            reason=f"missing_native_dtype:{name}", candidates=(f"npu_{builder}",),
            context=context,
        )
    return dtype


def _mx_quant_matmul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], *, is_mxfp4: bool
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_quant_matmul",),
        builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5",
    )
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    k_eff = _mx_aligned_k(k)
    group_sz = int(OP_CFG["mx_group_size"])
    pair_sz = int(OP_CFG["mx_scale_pair_size"])
    k_groups = max(1, (k_eff + group_sz - 1) // group_sz)
    k_pairs = max(1, (k_groups + pair_sz - 1) // pair_sz)
    dtype_label = "mxfp4" if is_mxfp4 else "mxfp8"
    out_name, out_dt = _resolve_quant_matmul_output_dtype(
        torch, case, in_name=dtype_label, allowed=frozenset({BFLOAT16, "fp16"}), context=context,
    )
    out_label = "bf16" if out_name == BFLOAT16 else out_name
    out_bytes = m * n * element_bytes(out_name)
    u8_dt = getattr(torch, UINT8, None)
    e8m0_dt = _require_mx_dtype(torch, case, context, "float8_e8m0fnu")
    record_actual_shape(
        context, m=m, n=n, k=k, dtype=dtype_label,
        output_dtype=out_label, output_bytes=out_bytes,
        **({"k_eff": k_eff} if k_eff != k else {}),
    )
    if is_mxfp4:
        k_packed = max(1, k_eff // int(OP_CFG["mxfp4_pack_divisor"]))
        fp4_dt = _require_mx_dtype(torch, case, context, "float4_e2m1fn_x2")
        slots = cold_ring_slot_count(
            case, context,
            (m * k_packed + n * k_packed) * element_bytes(UINT8) + m * n * element_bytes(out_name),
        )
        x1_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(m, k_packed), dtype=u8_dt,
            dtype_name=UINT8, device=device,
        )
        raw_x2 = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(n, k_packed), dtype=u8_dt,
            dtype_name=UINT8, device=device,
        )
        x2_ring = [_transpose_dims(item, 0, 1) for item in raw_x2]
        x2_scale = _transpose_dims(ones(torch, n, k_pairs, pair_sz, dtype=u8_dt, device=device), 0, 1)
        x1_scale = ones(torch, m, k_pairs, pair_sz, dtype=u8_dt, device=device)
        extra_kw: dict[str, Any] = {"x1_dtype": fp4_dt, "x2_dtype": fp4_dt}
    else:
        fp8_dt = _require_mx_dtype(torch, case, context, "float8_e4m3fn")
        slots = cold_ring_slot_count(
            case, context,
            (m * k_eff + k_eff * n) * element_bytes("fp8_e4m3") + m * n * element_bytes(out_name),
        )
        x1_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(m, k_eff), dtype=fp8_dt,
            dtype_name="fp8_e4m3", device=device,
        )
        raw_x2 = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(k_eff, n), dtype=fp8_dt,
            dtype_name="fp8_e4m3", device=device,
        )
        use_nz = str(case.get("layout") or "").upper() == "FRACTAL_NZ"
        x2_ring = (
            [cast_weight_nz(torch, item, context, case=case, builder="quant_matmul", customize_dtype=fp8_dt) for item in raw_x2]
            if use_nz else raw_x2
        )
        x2_scale = ones(torch, k_pairs, n, pair_sz, dtype=u8_dt, device=device)
        x1_scale = ones(torch, m, k_pairs, pair_sz, dtype=u8_dt, device=device)
        extra_kw = {}
    return wrap_ring_step(
        slots,
        lambda s: op(
            x1_ring[s], x2_ring[s], x2_scale,
            scale_dtype=e8m0_dt, pertoken_scale=x1_scale, pertoken_scale_dtype=e8m0_dt,
            output_dtype=out_dt, group_sizes=[1, 1, group_sz], **extra_kw,
        ),
        retain_outputs=True,
    )

def _weight_quant_matmul(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="quant_matmul", upstream_abi="aclnnWeightQuantBatchMatmulV2")
    wq_op = resolve_op(torch, "npu_weight_quant_batchmatmul", context=context, allow_torch_attr=False)
    q_op = resolve_op(torch, "npu_quant_matmul", context=context, allow_torch_attr=False)
    gmm_op = resolve_op(torch, "npu_grouped_matmul", context=context, allow_torch_attr=False)
    if not callable(wq_op) and not callable(q_op) and not callable(gmm_op):
        require_kernel(
            torch, case, context,
            ("npu_weight_quant_batchmatmul", "npu_quant_matmul", "npu_grouped_matmul"),
            builder="quant_matmul", upstream_abi="aclnnWeightQuantBatchMatmulV2",
        )
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    nk = str(case.get("layout") or "") == "NK"
    quant_route = callable(q_op) and (
        not callable(wq_op) or str(case.get("op") or "") == "npu_quant_matmul"
    )
    soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
    needs_nz = str(case.get("layout") or "").upper() == "FRACTAL_NZ" or (
        case.get("format_code") == int(OP_CFG["nz_format_code"])
    )
    use_nd_weight = soc_arch == "A5" and (not quant_route or not needs_nz)
    dtype_str = require_declared_dtype(case).lower()
    float_activation = dtype_str in {"bf16", BFLOAT16, "fp16", "float16"}
    output_case = case
    if not quant_route and float_activation:
        dtypes = _case_dtypes_map(case, context)
        if not (case.get("output_dtype") or dtypes.get("output")):
            # The weight-only kernel returns the activation dtype.
            output_case = {**case, "output_dtype": dtype_str}
    out_name, out_dt = _resolve_quant_matmul_output_dtype(
        torch, output_case, in_name=dtype_str, allowed=frozenset({BFLOAT16, "fp16"}), context=context,
    )
    out_label = "bf16" if out_name == BFLOAT16 else out_name
    out_bytes = m * n * element_bytes(out_name)
    if quant_route and dtype_str in {INT8, "w4a8", "int4"} and not _is_w4a16(case, context):
        act_name = INT8
    elif not quant_route and float_activation:
        if _QUANT_MATMUL_OUT_ALIASES[dtype_str] != out_name:
            raise ProfilerUsageError(
                f"bench_weight_quant_output_dtype_mismatch: {dtype_str} activation with {out_name} output"
            )
        act_name = dtype_str
    elif not quant_route and dtype_str in {"w4a8", "w4a16", "int4"}:
        # The weight-only ABI takes floating activation and antiquant parameters.
        act_name = out_name
    else:
        raise ProfilerUsageError(f"bench_weight_quant_activation_dtype_unsupported: {dtype_str}")
    record_actual_shape(context, m=m, n=n, k=k, output_dtype=out_label, output_bytes=out_bytes)
    act_dtype = resolve_case_dtype(torch, {"dtype": act_name})
    int32_dt = getattr(torch, INT32, None)
    packed_n = max(1, n // int(OP_CFG["int4_pack_int32_divisor"]))
    pack_op = resolve_op(torch, "npu_convert_weight_to_int4pack", context=context, allow_torch_attr=False)
    w_dims = ((n, k) if nk else (k, n)) if callable(pack_op) else (
        (packed_n, k) if nk else (k, packed_n)
    )
    slots = cold_ring_slot_count(
        case, context,
        m * k * element_bytes(act_name) + k * packed_n * element_bytes(INT32) + out_bytes,
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, k), dtype=act_dtype,
        dtype_name=act_name, device=device,
    )
    raw_w = slice_ring_tensors(
        torch, context, num_slots=slots, dims=w_dims, dtype=int32_dt,
        dtype_name=INT32, device=device,
    )
    if nk:
        raw_w = [item.t() for item in raw_w]

    def prepare_weight(item: Any) -> Any:
        prepared = materialize_contiguous_zero_offset(item)
        packed = pack_op(prepared) if callable(pack_op) else prepared
        if use_nd_weight:
            return packed
        if soc_arch == "A5" and quant_route:
            # A packed INT32 carrier can realize a different NZ variant on A5.
            # Check the result before submitting a WeightNz case to CANN.
            return cast_weight_nz(
                torch, packed, context, case=case, builder="quant_matmul", required=True,
                require_exact_format=True,
            )
        return cast_weight_nz(torch, packed, context, case=case, builder="quant_matmul", required=True)

    w_ring = [prepare_weight(item) for item in raw_w]
    if quant_route:
        q_scale = ones(torch, n, dtype=getattr(torch, FLOAT32, None), device=device)
        return wrap_ring_step(
            slots,
            lambda s: q_op(x_ring[s], w_ring[s], q_scale, output_dtype=out_dt),
            retain_outputs=True,
        )
    scale = ones(torch, 1, n, dtype=act_dtype, device=device)
    offset = zeros(torch, 1, n, dtype=act_dtype, device=device)
    if callable(wq_op):
        return wrap_ring_step(
            slots,
            lambda s: wq_op(
                x_ring[s], w_ring[s], antiquant_scale=scale, antiquant_offset=offset
            ),
            retain_outputs=True,
        )
    group_list = zeros(torch, 1, dtype=getattr(torch, INT64, None), device=device)
    return wrap_ring_step(
        slots,
        lambda s: gmm_op(
            [x_ring[s]], [w_ring[s]], bias=None, scale=[scale], group_list=group_list,
            split_item=int(OP_CFG["megamoe_unpermute_mode"]) - 1, group_type=0, group_list_type=1,
            output_dtype=out_dt,
        ),
        retain_outputs=True,
    )

def build_matmul(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    dtype_name = require_declared_dtype(case).lower()
    if _is_mxfp4(case, context) or _is_mxfp8(case, context):
        return build_quant_matmul(torch, case, context)
    if _is_w4a8(case, context) or _is_w4a16(case, context):
        return _weight_quant_matmul(torch, case, context)
    if dtype_name == "int8":
        return build_quant_matmul(torch, case, context)
    require_npu_surface(torch, case, context, builder="matmul", upstream_abi="aclnnMatmul")
    mm_op = resolve_op(torch, "matmul", context=context, allow_torch_attr=True)
    if not callable(mm_op):
        raise_unmodeled(
            case, builder="matmul", upstream_abi="aclnnMatmul", reason="torch_matmul_missing"
        )
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    record_actual_shape(context, m=m, n=n, k=k, dtype=dtype_name)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, (m * k + k * n + m * n) * eb)
    left_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, k), dtype=dtype, dtype_name=dtype_name, device=device,
    )
    nk_layout = str(case.get("layout") or "") == "NK"
    raw_right = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(n, k) if nk_layout else (k, n),
        dtype=dtype, dtype_name=dtype_name, device=device,
    )
    explicit_nz = str(case.get("layout") or "") == "FRACTAL_NZ"
    use_nz = case.get("format_code") == int(OP_CFG["nz_format_code"]) or explicit_nz
    if use_nz:
        right_ring = [cast_weight_nz(torch, item, context, case=case, builder="matmul", required=explicit_nz) for item in raw_right]
    elif nk_layout:
        right_ring = [item.t() for item in raw_right]
    else:
        right_ring = raw_right
    out_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, n), dtype=dtype, dtype_name=dtype_name, device=device,
    )

    def left_operand(slot: int) -> Any:
        dynamic = upstream_input(case, context, m * k)
        if dynamic is None:
            return left_ring[slot]
        viewer = getattr(dynamic, "view", None)
        return viewer(m, k) if callable(viewer) else dynamic

    # Validate the out overload before returning an enqueue to the timer.
    mm_op(left_ring[0], right_ring[0], out=out_ring[0])

    def step(slot: int) -> Any:
        return mm_op(left_operand(slot), right_ring[slot], out=out_ring[slot])

    return wrap_ring_step(
        slots, step, operands=lambda slot: {
            "input": left_operand(slot), "weight": right_ring[slot], "output": out_ring[slot],
        },
    )

def build_quant_matmul(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    if _is_mxfp4(case, context):
        return _mx_quant_matmul(torch, case, context, is_mxfp4=True)
    if _is_mxfp8(case, context):
        return _mx_quant_matmul(torch, case, context, is_mxfp4=False)
    if _is_w4a8(case, context) or _is_w4a16(case, context):
        return _weight_quant_matmul(torch, case, context)
    op = require_kernel(
        torch, case, context, ("npu_quant_matmul",),
        builder="quant_matmul", upstream_abi="aclnnQuantMatmulWeightNz",
    )
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    raw_dt = require_declared_dtype(case).lower()
    soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
    native_fp8 = raw_dt in A5_ONLY_FP8_DTYPES
    if native_fp8:
        in_dt = torch_dtype(torch, raw_dt)
        if in_dt is None:
            raise_unmodeled(
                case, builder="quant_matmul", upstream_abi="aclnnQuantMatmulWeightNz",
                reason=f"missing_native_dtype:{raw_dt}", candidates=("npu_quant_matmul",),
                context=context,
            )
        in_name = raw_dt
    else:
        in_name = INT8
        in_dt = getattr(torch, INT8, None)
    dtypes_map = _case_dtypes_map(case, context)
    has_per_token = bool(case.get("per_token_scale")) or bool(dtypes_map.get("act_scale"))
    allowed_out = (
        frozenset({BFLOAT16, "fp16"})
        if (native_fp8 or has_per_token)
        else frozenset({BFLOAT16, "fp16", INT8, INT32})
    )
    out_name, out_dt = _resolve_quant_matmul_output_dtype(
        torch, case, in_name=in_name, allowed=allowed_out, context=context,
    )
    out_label = "bf16" if out_name == BFLOAT16 else out_name
    out_bytes = m * n * element_bytes(out_name)
    scale_label, scale_dt = _resolve_quant_matmul_scale_dtype(torch, dtypes_map)
    qm_extra_actual: dict[str, Any] = {"weight_scale_dtype": scale_label}
    if has_per_token:
        qm_extra_actual["act_scale_dtype"] = "fp32"
        qm_extra_actual["per_token_scale"] = True
    record_actual_shape(
        context, m=m, n=n, k=k, dtype=in_name,
        output_dtype=out_label, output_bytes=out_bytes,
        **qm_extra_actual,
    )
    in_eb = element_bytes(in_name)
    slots = cold_ring_slot_count(case, context, (m * k + k * n) * in_eb + out_bytes)
    left_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, k), dtype=in_dt,
        dtype_name=in_name, device=device,
    )
    nk_layout = str(case.get("layout") or "") == "NK"
    nd_fp8 = native_fp8 and str(case.get("layout") or "").upper() == "ND"
    raw_right = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(n, k) if nk_layout else (k, n),
        dtype=in_dt, dtype_name=in_name, device=device,
    )
    if nk_layout:
        right_ring = [item.t() for item in raw_right]
    elif nd_fp8:
        right_ring = raw_right
    else:
        right_ring = [
            cast_weight_nz(
                torch, item, context, case=case, builder="quant_matmul",
                required=not bool((context or {}).get("allow_cpu_smoke")),
                customize_dtype=in_dt if soc_arch == "A5" and in_name == INT8 else None,
                require_exact_format=soc_arch == "A5" and in_name == INT8,
            )
            for item in raw_right
        ]
    scale = (device_values(torch, (0x3F800000,) * n, dtype=scale_dt, device=device)
             if scale_label == "uint64" else ones(torch, n, dtype=scale_dt, device=device))
    if scale.dtype != scale_dt:
        raise ProfilerUsageError(f"bench_quant_matmul_realized_weight_scale_dtype: {scale.dtype}")
    per_token = (
        ones(torch, m, dtype=getattr(torch, FLOAT32, None), device=device)
        if has_per_token
        else None
    )

    def step(slot: int) -> Any:
        kwargs: dict[str, Any] = {"output_dtype": out_dt}
        if per_token is not None:
            kwargs["pertoken_scale"] = per_token
        return op(left_ring[slot], right_ring[slot], scale, **kwargs)

    def operands(slot: int) -> dict[str, Any]:
        values = {"input": left_ring[slot], "weight": right_ring[slot], "weight_scale": scale}
        if per_token is not None:
            values["pertoken_scale"] = per_token
        return values

    return wrap_ring_step(slots, step, retain_outputs=True, operands=operands)

def _expert_counts(case: Mapping[str, Any], m: int, experts: int) -> tuple[list[int], list[int]]:
    raw = [int(x) for x in (case.get("group_list") or ())]
    if raw:
        counts = (
            [raw[0], *(raw[i] - raw[i - 1] for i in range(1, len(raw)))]
            if int(case.get("group_list_type", 1)) == 0 else raw
        )
        if any(val < 0 for val in counts) or sum(counts) != m:
            raise ProfilerUsageError("bench_group_list_mismatch: declared group_list does not sum to M")
        if len(counts) < experts:
            counts = counts + [0] * (experts - len(counts))
    else:
        q, rem = divmod(m, experts)
        counts = [q + (1 if i < rem else 0) for i in range(experts)]
    return counts, list(accumulate(counts))


_MX_E4M3_ACTIVATIONS = frozenset({"mxfp8", "fp8", "fp8_e4m3", "float8_e4m3fn"})
_FRACTAL_NZ_C0_16 = 50
_E4M3_ONE = 0x38
_E2M1_PACKED_ONES = 0x22
_E8M0_ONE = 0x7F


def _mixed_mx_grouped_matmul(case: Mapping[str, Any], context: Mapping[str, Any]) -> bool:
    """Distinguish W4A8 MX from the symmetric W4A4 builder before allocating tensors."""
    dtype, weight = _case_dtype_and_wfmt(case, context)
    dtypes = _case_dtypes_map(case, context)
    activation = str(dtypes.get("input") or dtype).strip().lower()
    if weight != "mxfp4" and dtype != "mxfp4":
        return False
    if activation == "mxfp4" and dtype == "mxfp4" and weight in {"", "mxfp4"}:
        return False
    if activation not in _MX_E4M3_ACTIVATIONS or dtype not in _MX_E4M3_ACTIVATIONS or weight != "mxfp4":
        raise ProfilerUsageError("bench_mxfp4_gmm_input: specify E4M3 activations and MXFP4 weights")
    layouts = case.get("layouts")
    layout = layouts["weight"] if isinstance(layouts, Mapping) and "weight" in layouts else case.get("layout")
    if (str(layout).upper() != "FRACTAL_NZ"
            or ("format_code" in case and case["format_code"] != OP_CFG["nz_format_code"])):
        raise ProfilerUsageError("bench_mxfp4_gmm_layout: W4A8 requires FRACTAL_NZ weights")
    output = case["output_dtype"] if "output_dtype" in case else dtypes.get("output")
    if str(output).lower() not in {"bf16", BFLOAT16}:
        raise ProfilerUsageError("bench_mxfp4_gmm_output: W4A8 replay requires BF16")
    shape = shape_of(case)
    k = dim_int(shape, "k")
    if _mx_aligned_k(k) != k:
        raise ProfilerUsageError("bench_mxfp4_gmm_k: K must contain complete MX scale pairs")
    groups = case.get("group_list")
    kind = case.get("group_list_type")
    if (not isinstance(groups, (tuple, list)) or not groups
            or any(type(v) is not int for v in groups) or type(kind) is not int or kind not in (0, 1)
            or ("e" in shape and dim_int(shape, "e") != len(groups))):
        raise ProfilerUsageError("bench_mxfp4_gmm_groups: provide counts or prefix sums for every expert")
    return True


def _build_mixed_mx_grouped_matmul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], op: Callable[..., Any],
    *, m: int, n: int, k: int, experts: int, group_list: Any, group_list_type: int,
) -> Callable[[], Any]:
    """FP8 activations, two E2M1 weights per byte and E8M0 block scales."""
    device = device_of(context)
    fp8 = resolve_case_dtype(torch, {"dtype": "fp8_e4m3"})
    fp4 = _require_mx_dtype(torch, case, context, "float4_e2m1fn_x2", grouped=True)
    e8m0 = _require_mx_dtype(torch, case, context, "float8_e8m0fnu", grouped=True)
    if not hasattr(torch, "float8_e8m0fnu"):
        raise ProfilerUsageError("bench_mxfp4_gmm_scale: torch.float8_e8m0fnu is required")
    packed = k // int(OP_CFG["mxfp4_pack_divisor"])
    pair = int(OP_CFG["mx_scale_pair_size"])
    pairs = k // (int(OP_CFG["mx_group_size"]) * pair)
    weight_bytes = experts * n * packed
    slots = cold_ring_slot_count(
        case, context, m * k + weight_bytes + (m + experts * n) * pairs * pair + m * n * element_bytes(BFLOAT16),
    )

    def buffers(dims: tuple[int, ...], value: int) -> list[Any]:
        items = slice_ring_tensors(
            torch, context, num_slots=slots, dims=dims, dtype=torch.uint8, dtype_name=UINT8, device=device,
        )
        return [item.fill_(value) for item in items]

    # Byte 1 is not unity in any of these formats. Unit operands give a checkable BF16 sum of K.
    x = [t.view(fp8) for t in buffers((m, k), _E4M3_ONE)]
    charge_alloc_bytes(context, slots * weight_bytes, reason="packed MXFP4 NZ weights")
    # A5 reports C0_16 for this packed byte carrier even when the requested format is generic NZ.
    weights = [
        cast_weight_nz(
            torch, t, context, case=case, builder="grouped_matmul", customize_dtype=fp8,
            input_dtype=fp4, nz_variants=(_FRACTAL_NZ_C0_16,),
        ).transpose(1, 2)
        for t in buffers((experts, n, packed), _E2M1_PACKED_ONES)
    ]
    w_scale = [t.view(torch.float8_e8m0fnu).transpose(1, 2)
               for t in buffers((experts, n, pairs, pair), _E8M0_ONE)]
    x_scale = buffers((m, pairs, pair), _E8M0_ONE)
    record_actual_shape(
        context, m=m, n=n, k=k, e=experts, matrix_groups=experts, dtype="fp8_e4m3",
        weight_dtype="mxfp4", layout="FRACTAL_NZ", output_dtype=BFLOAT16, group_list_type=group_list_type,
    )

    def step(s: int) -> Any:
        lhs = upstream_2d_input(context, x[s], (m, k), dtype=fp8, error="bench_grouped_matmul_input_mismatch")
        return op(
            [lhs], [weights[s]], bias=None, scale=None, antiquant_scale=[w_scale[s]], per_token_scale=[x_scale[s]],
            group_list=group_list, split_item=2, group_type=0, group_list_type=group_list_type,
            output_dtype=torch.bfloat16, per_token_scale_dtype=e8m0, x_dtype=fp8, weight_dtype=fp4,
        )

    return wrap_ring_step(
        slots, step, retain_outputs=True,
        operands=lambda s: {"x": x[s], "weight": weights[s], "antiquant_scale": w_scale[s],
                            "per_token_scale": x_scale[s], "group_list": group_list},
    )


def _build_a5_fp_grouped_matmul(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    m: int,
    n: int,
    k: int,
    experts: int,
    group_list: Any,
    group_list_type: int,
    raw_dt: str,
    is_mxfp4: bool,
    is_mxfp8_nz: bool,
) -> Callable[[], Any]:
    device = device_of(context)
    split_item = int(OP_CFG["megamoe_unpermute_mode"]) - 1
    use_fp16 = str(case.get("output_dtype") or "").lower() in {"fp16", "float16", "half"}
    out_name = "fp16" if use_fp16 else BFLOAT16
    out_dt = torch_dtype(torch, out_name)
    out_eb = element_bytes(out_name)
    u8_dt = getattr(torch, UINT8, None)
    fp32_dt = getattr(torch, FLOAT32, out_dt)
    group_sz = int(OP_CFG["mx_group_size"])
    pair_sz = int(OP_CFG["mx_scale_pair_size"])
    if is_mxfp4:
        k_eff = _mx_aligned_k(k)
        k_packed = max(1, k_eff // int(OP_CFG["mxfp4_pack_divisor"]))
        k_pairs = max(1, ((k_eff + group_sz - 1) // group_sz + pair_sz - 1) // pair_sz)
        fp4_dt = _require_mx_dtype(torch, case, context, "float4_e2m1fn_x2", grouped=True)
        e8m0_dt = _require_mx_dtype(torch, case, context, "float8_e8m0fnu", grouped=True)
        slots = cold_ring_slot_count(
            case, context,
            (m * k_packed + experts * n * k_packed) * element_bytes(UINT8) + m * n * out_eb,
        )
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(m, k_packed), dtype=u8_dt,
            dtype_name=UINT8, device=device,
        )
        raw_w = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(experts, n, k_packed), dtype=u8_dt,
            dtype_name=UINT8, device=device,
        )
        w_ring = [_transpose_dims(item, 1, 2) for item in raw_w]
        w_scale = _transpose_dims(ones(torch, experts, n, k_pairs, pair_sz, dtype=u8_dt, device=device), 1, 2)
        x_scale = ones(torch, m, k_pairs, pair_sz, dtype=u8_dt, device=device)
        record_actual_shape(
            context, m=m, n=n, k=k, e=experts, matrix_groups=experts,
            dtype="mxfp4", weight_dtype="mxfp4", **({"k_eff": k_eff} if k_eff != k else {}),
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                [upstream_2d_input(context, x_ring[s], (m, k_packed), dtype=u8_dt, error="bench_grouped_matmul_input_mismatch")],
                [w_ring[s]], bias=None, scale=[w_scale], per_token_scale=[x_scale],
                group_list=group_list, split_item=split_item, group_type=0,
                group_list_type=group_list_type, output_dtype=out_dt,
                scale_dtype=e8m0_dt, per_token_scale_dtype=e8m0_dt,
                x_dtype=fp4_dt, weight_dtype=fp4_dt,
            ),
            retain_outputs=True,
        )
    fp8_key = "fp8_e5m2" if raw_dt in {"fp8_e5m2", "float8_e5m2"} else "fp8_e4m3"
    fp8_dt = torch_dtype(torch, fp8_key)
    if fp8_dt is None:
        raise_unmodeled(
            case, builder="grouped_matmul", upstream_abi="aclnnGroupedMatmulV5",
            reason=f"missing_native_dtype:{raw_dt}", candidates=("npu_grouped_matmul",),
            context=context,
        )
    if is_mxfp8_nz:
        k_eff = _mx_aligned_k(k)
        k_pairs = max(1, ((k_eff + group_sz - 1) // group_sz + pair_sz - 1) // pair_sz)
        e8m0_dt = _require_mx_dtype(torch, case, context, "float8_e8m0fnu", grouped=True)
        slots = cold_ring_slot_count(
            case, context,
            (m * k_eff + experts * k_eff * n) * element_bytes(fp8_key) + m * n * out_eb,
        )
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(m, k_eff), dtype=fp8_dt,
            dtype_name=fp8_key, device=device,
        )
        raw_w = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(experts, k_eff, n), dtype=fp8_dt,
            dtype_name=fp8_key, device=device,
        )
        use_nz = str(case.get("layout") or "").upper() == "FRACTAL_NZ"
        w_ring = (
            [cast_weight_nz(torch, item, context, case=case, builder="grouped_matmul", customize_dtype=fp8_dt) for item in raw_w]
            if use_nz else raw_w
        )
        w_scale = ones(torch, experts, k_pairs, n, pair_sz, dtype=u8_dt, device=device)
        x_scale = ones(torch, m, k_pairs, pair_sz, dtype=u8_dt, device=device)
        record_actual_shape(
            context, m=m, n=n, k=k, e=experts, matrix_groups=experts,
            dtype=raw_dt, weight_dtype=raw_dt, **({"k_eff": k_eff} if k_eff != k else {}),
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                [upstream_2d_input(context, x_ring[s], (m, k_eff), dtype=fp8_dt, error="bench_grouped_matmul_input_mismatch")],
                [w_ring[s]], bias=None, scale=[w_scale], per_token_scale=[x_scale],
                group_list=group_list, split_item=split_item, group_type=0,
                group_list_type=group_list_type, output_dtype=out_dt,
                scale_dtype=e8m0_dt, per_token_scale_dtype=e8m0_dt,
            ),
            retain_outputs=True,
        )
    # ND FP8 dynamic MoE (W8A8FP8_DYNAMIC): ND weights + float32 per-channel scale.
    slots = cold_ring_slot_count(
        case, context, (m * k + experts * k * n) * element_bytes(fp8_key) + m * n * out_eb,
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, k), dtype=fp8_dt, dtype_name=fp8_key, device=device,
    )
    w_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(experts, k, n), dtype=fp8_dt,
        dtype_name=fp8_key, device=device,
    )
    w_scale = ones(torch, experts, n, dtype=fp32_dt, device=device)
    x_scale = ones(torch, m, dtype=fp32_dt, device=device)
    record_actual_shape(
        context, m=m, n=n, k=k, e=experts, matrix_groups=experts,
        dtype=raw_dt, weight_dtype=raw_dt,
    )
    return wrap_ring_step(
        slots,
        lambda s: op(
            [upstream_2d_input(context, x_ring[s], (m, k), dtype=fp8_dt, error="bench_grouped_matmul_input_mismatch")],
            [w_ring[s]], bias=None, scale=[w_scale], per_token_scale=[x_scale],
            group_list=group_list, split_item=split_item, group_type=0,
            group_list_type=group_list_type, output_dtype=out_dt,
        ),
        retain_outputs=True,
    )


def _w4_weight_group_size(case: Mapping[str, Any], default: int) -> int:
    qmeta = case.get("quant_meta") if isinstance(case.get("quant_meta"), Mapping) else {}
    wblock = qmeta.get("weight_block") if isinstance(qmeta, Mapping) else None
    if isinstance(wblock, (list, tuple)) and wblock:
        try:
            cand = int(wblock[-1])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid quantization weight block size") from exc
        if cand > 1:
            return cand
    return default


def _pack_w4_3d_weight(
    torch: Any,
    context: Mapping[str, Any],
    *,
    slots: int,
    experts: int,
    k: int,
    n: int,
    device: str,
    pack_op: Callable[..., Any] | None,
) -> list[Any]:
    int32_dt = getattr(torch, INT32, None)
    packed_n = max(1, n // int(OP_CFG["int4_pack_int32_divisor"]))
    if not callable(pack_op):
        return slice_ring_tensors(
            torch, context, num_slots=slots, dims=(experts, k, packed_n),
            dtype=int32_dt, dtype_name=INT32, device=device,
        )
    # CANN npu_convert_weight_to_int4pack flattens 3D tensors to 2D; pack a 2D [K, N]
    # contiguous zero-offset expert slice and materialize distinct 3D [E, K, N // 8] storage.
    w2d_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(k, n),
        dtype=int32_dt, dtype_name=INT32, device=device,
    )
    packed_slots: list[Any] = []
    for raw_2d in w2d_ring:
        packed_2d = pack_op(materialize_contiguous_zero_offset(raw_2d))
        unsq = getattr(packed_2d, "unsqueeze", None)
        exp_fn = getattr(packed_2d, "expand", None)
        packed_3d = None
        if callable(unsq) and callable(exp_fn):
            expanded = unsq(0).expand(experts, k, packed_n)
            contig = getattr(expanded, "contiguous", None)
            cand = contig() if callable(contig) else expanded
            if tuple(getattr(cand, "shape", ())) == (experts, k, packed_n):
                packed_3d = cand
        if packed_3d is None:
            packed_3d = zeros(torch, experts, k, packed_n, dtype=int32_dt, device=device)
        packed_slots.append(packed_3d)
    return packed_slots


def _build_w4_grouped_matmul(
    torch: Any,
    case: Mapping[str, Any],
    context: Mapping[str, Any],
    op: Callable[..., Any],
    *,
    m: int,
    n: int,
    k: int,
    experts: int,
    group_list: Any,
    group_list_type: int,
    raw_dt: str,
    is_w4a16: bool,
) -> Callable[[], Any]:
    device = device_of(context)
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    split_item = int(OP_CFG["megamoe_unpermute_mode"]) - 1
    use_fp16_out = str(case.get("output_dtype") or "").lower() in {"fp16", "float16", "half"}
    if is_w4a16:
        act_name = "fp16" if raw_dt in {"fp16", "float16", "half"} else BFLOAT16
        act_dt = torch_dtype(torch, act_name)
        out_name = "fp16" if use_fp16_out else act_name
        out_dt = torch_dtype(torch, out_name)
        eb = element_bytes(act_name)
        w_bytes = experts * k * n // int(OP_CFG["int4_pack_divisor"])
        slots = cold_ring_slot_count(case, context, m * k * eb + w_bytes + m * n * element_bytes(out_name))
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(m, k), dtype=act_dt,
            dtype_name=act_name, device=device,
        )
        # W4A16 grouped_matmul uses 3D ND int32 [E, K, N // 8] with antiquant_scale/offset on A3 & A5.
        w_ring = _pack_w4_3d_weight(
            torch, context, slots=slots, experts=experts, k=k, n=n, device=device, pack_op=None,
        )
        group_sz = _w4_weight_group_size(case, int(OP_CFG["mx_group_size"]))
        k_groups = (k // group_sz) if (k >= group_sz and k % group_sz == 0) else 1
        aq_scale = ones(torch, experts, k_groups, n, dtype=act_dt, device=device)
        aq_offset = zeros(torch, experts, k_groups, n, dtype=act_dt, device=device)
        record_actual_shape(
            context, m=m, n=n, k=k, e=experts, matrix_groups=experts,
            dtype=act_name, weight_dtype="int4",
        )
        return wrap_ring_step(
            slots,
            lambda s: op(
                [upstream_2d_input(context, x_ring[s], (m, k), dtype=act_dt, error="bench_grouped_matmul_input_mismatch")],
                [w_ring[s]], bias=None, antiquant_scale=[aq_scale], antiquant_offset=[aq_offset],
                group_list=group_list, split_item=split_item, group_type=0,
                group_list_type=group_list_type, output_dtype=out_dt,
            ),
            retain_outputs=True,
        )
    # W4A8 (S8S4): 3D packed int32 [E, K, N // 8], int64 scale [E, Q, N], fp32 per_token_scale [M].
    out_name = "fp16" if use_fp16_out else BFLOAT16
    out_dt = torch_dtype(torch, out_name)
    in_dt = getattr(torch, INT8, None)
    fp32_dt = getattr(torch, FLOAT32, out_dt)
    int64_dt = getattr(torch, INT64, None)
    w_bytes = experts * k * n // int(OP_CFG["int4_pack_divisor"])
    slots = cold_ring_slot_count(
        case, context, m * k * element_bytes(INT8) + w_bytes + m * n * element_bytes(out_name)
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(m, k), dtype=in_dt, dtype_name=INT8, device=device,
    )
    pack_op = resolve_op(torch, "npu_convert_weight_to_int4pack", context=context, allow_torch_attr=False)
    w_ring = _pack_w4_3d_weight(
        torch, context, slots=slots, experts=experts, k=k, n=n, device=device, pack_op=pack_op,
    )
    s8s4_group = int(OP_CFG["attention_head_dim"]) * 2
    if soc_arch == "A5":
        q_groups = (k // s8s4_group) if (k >= s8s4_group and k % s8s4_group == 0) else 1
        fp32_dt = resolve_case_dtype(torch, {"dtype": FLOAT32})
        charge_alloc_bytes(context, experts * n * element_bytes(FLOAT32))
        bias_arg: list[Any] | None = [zeros(torch, experts, n, dtype=fp32_dt, device=device)]
    else:
        group_sz = _w4_weight_group_size(case, 1)
        q_groups = (k // group_sz) if (group_sz > 1 and k >= group_sz and k % group_sz == 0) else 1
        bias_arg = None
    w_scale = ones(torch, experts, q_groups, n, dtype=int64_dt, device=device)
    pt_scale = ones(torch, m, dtype=fp32_dt, device=device)
    record_actual_shape(
        context, m=m, n=n, k=k, e=experts, matrix_groups=experts,
        dtype=INT8, weight_dtype=INT32,
    )
    return wrap_ring_step(
        slots,
        lambda s: op(
            [upstream_2d_input(context, x_ring[s], (m, k), dtype=in_dt, error="bench_grouped_matmul_input_mismatch")],
            [w_ring[s]], bias=bias_arg, scale=[w_scale], per_token_scale=[pt_scale],
            group_list=group_list, split_item=split_item, group_type=0,
            group_list_type=group_list_type, output_dtype=out_dt,
        ),
        retain_outputs=True,
    )


def build_grouped_matmul(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    raw_dt = require_declared_dtype(case).lower()
    mixed_mx = _mixed_mx_grouped_matmul(case, context)
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    raw_gl = list(case.get("group_list") or ())
    experts = max(1, len(raw_gl) if raw_gl else dim_int(shape, "e", 1))
    counts, cumulative = _expert_counts(case, m, experts)
    op = require_kernel(torch, case, context, ("npu_grouped_matmul",),
                        builder="grouped_matmul", upstream_abi="aclnnGroupedMatmulV5")
    experts = len(counts)
    group_list_type = int(case.get("group_list_type", 1))
    gl_vals = cumulative if group_list_type == 0 else counts
    group_list = device_values(torch, gl_vals, dtype=resolve_case_dtype(torch, {"dtype": INT64}), device=device)
    if mixed_mx:
        record_actual_shape(context, active_experts=sum(v > 0 for v in counts), max_tokens_per_expert=max(counts))
        return _build_mixed_mx_grouped_matmul(
            torch, case, context, op, m=m, n=n, k=k, experts=experts,
            group_list=group_list, group_list_type=group_list_type,
        )
    is_mxfp4 = _is_mxfp4(case, context)
    is_mxfp8 = _is_mxfp8(case, context)
    is_fp8 = raw_dt in {"fp8", "fp8_e4m3", "float8_e4m3fn", "fp8_e5m2", "float8_e5m2"}
    if is_mxfp4 or is_mxfp8 or is_fp8:
        is_mxfp8_nz = is_mxfp8 or (is_fp8 and str(case.get("layout") or "").upper() == "FRACTAL_NZ")
        return _build_a5_fp_grouped_matmul(
            torch, case, context, op,
            m=m, n=n, k=k, experts=experts, group_list=group_list,
            group_list_type=group_list_type, raw_dt=raw_dt,
            is_mxfp4=is_mxfp4, is_mxfp8_nz=is_mxfp8_nz,
        )
    is_w4a16 = _is_w4a16(case, context)
    is_w4a8 = _is_w4a8(case, context)
    if is_w4a16 or is_w4a8:
        return _build_w4_grouped_matmul(
            torch, case, context, op,
            m=m, n=n, k=k, experts=experts, group_list=group_list,
            group_list_type=group_list_type, raw_dt=raw_dt, is_w4a16=is_w4a16,
        )
    native_fp8 = raw_dt in A5_ONLY_FP8_DTYPES
    if native_fp8:
        in_dt = torch_dtype(torch, raw_dt)
        if in_dt is None:
            raise_unmodeled(
                case, builder="grouped_matmul", upstream_abi="aclnnGroupedMatmulV5",
                reason=f"missing_native_dtype:{raw_dt}", candidates=("npu_grouped_matmul",),
                context=context,
            )
    elif raw_dt in {INT8, "bf16", BFLOAT16, "fp16", "float16", "fp32", FLOAT32}:
        in_dt = resolve_case_dtype(torch, case)
    else:
        raise ProfilerUsageError(f"bench_grouped_matmul_dtype_unsupported: {raw_dt}")
    quant = raw_dt == INT8 or native_fp8
    eb = element_bytes(raw_dt)
    out_eb = 2 if quant else eb
    w_bytes = experts * k * n * eb
    slots = cold_ring_slot_count(case, context, m * k * eb + w_bytes + m * n * out_eb)
    x_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=(m, k), dtype=in_dt, dtype_name=raw_dt, device=device)
    max_list_len = int(OP_CFG["cacheline_bytes"])
    soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
    a5_int8 = soc_arch == "A5" and raw_dt == INT8
    use_stacked_3d = experts == 1 or experts > max_list_len or a5_int8

    def _prepare_weight(item: Any) -> Any:
        if not quant:
            return item
        prepared = materialize_contiguous_zero_offset(item)
        if a5_int8:
            return prepared
        return cast_weight_nz(torch, prepared, context)

    if use_stacked_3d:
        stacked_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(experts, k, n), dtype=in_dt,
            dtype_name=raw_dt, device=device,
        )
        w_slots = [[_prepare_weight(item)] for item in stacked_ring]
    else:
        per_expert_rings = [
            slice_ring_tensors(torch, context, num_slots=slots, dims=(k, n), dtype=in_dt, dtype_name=raw_dt, device=device)
            for _ in range(experts)
        ]
        w_slots = [
            [_prepare_weight(per_expert_rings[e][s]) for e in range(experts)]
            for s in range(len(per_expert_rings[0]))
        ]
    split_item = int(OP_CFG["megamoe_unpermute_mode"]) - 1
    quant_kw: dict[str, Any] = {}
    if quant:
        use_fp16 = str(case.get("output_dtype") or "").lower() in {"fp16", "float16", "half"}
        out_dt = torch_dtype(torch, "fp16" if use_fp16 else BFLOAT16)
        fp32_dt = getattr(torch, FLOAT32, out_dt)
        scale_dt = fp32_dt if use_fp16 or a5_int8 else out_dt
        scale_list = (
            [ones(torch, experts, n, dtype=scale_dt, device=device)]
            if use_stacked_3d
            else [ones(torch, n, dtype=scale_dt, device=device) for _ in range(experts)]
        )
        quant_kw = {
            "scale": scale_list,
            "per_token_scale": [ones(torch, m, dtype=fp32_dt, device=device)],
            "output_dtype": out_dt,
        }
    record_actual_shape(context, m=m, n=n, k=k, e=experts, matrix_groups=experts, dtype=raw_dt, weight_dtype=raw_dt)
    return wrap_ring_step(slots, lambda s: op(
        [upstream_2d_input(context, x_ring[s], (m, k), dtype=in_dt, error="bench_grouped_matmul_input_mismatch")],
        w_slots[s], bias=None, group_list=group_list, split_item=split_item,
        group_type=0, group_list_type=group_list_type, **quant_kw,
    ), retain_outputs=True)

def build_grouped_matmul_swiglu_quant(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    native = "npu_grouped_matmul_swiglu_quant"
    candidates: tuple[str, ...] = (
        "npu_grouped_matmul_swiglu_quant_v2", "grouped_matmul_swiglu_quant_weight_nz",
        native, "grouped_matmul_swiglu_quant",
    )
    soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
    if case.get("op") == native:
        candidates = (native, *(candidate for candidate in candidates if candidate != native))
    op = require_kernel(
        torch, case, context, candidates,
        builder="grouped_matmul_swiglu_quant", upstream_abi="aclnnGroupedMatmulSwigluQuantWeightNZ",
    )
    resolved = next((c for c in candidates if resolve_op(torch, c, context=context, allow_torch_attr=False) is op), str(getattr(op, "__name__", "")))
    shape, device = shape_of(case), device_of(context)
    m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
    raw_gl = list(case.get("group_list") or ())
    experts = max(1, len(raw_gl) if raw_gl else dim_int(shape, "e", 1))
    _counts, cumulative = _expert_counts(case, m, experts)
    experts = len(cumulative)
    record_actual_shape(context, m=m, n=n, k=k, e=experts, matrix_groups=experts, dtype=INT8)
    int8_dt, fp32_dt = getattr(torch, INT8, None), getattr(torch, FLOAT32, None)
    slots = cold_ring_slot_count(case, context, m * k + experts * k * n + m * n)
    x_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=(m, k), dtype=int8_dt, dtype_name=INT8, device=device)
    group_list = device_values(torch, cumulative, dtype=resolve_case_dtype(torch, {"dtype": INT64}), device=device)
    x_scale = ones(torch, m, dtype=fp32_dt, device=device)
    if resolved in {"grouped_matmul_swiglu_quant_weight_nz", "npu_grouped_matmul_swiglu_quant"}:
        w_bank = [
            cast_weight_nz(
                torch, t, context, case=case, builder="grouped_matmul_swiglu_quant",
                customize_dtype=int8_dt if soc_arch == "A5" else None,
            )
            for t in slice_ring_tensors(
                torch, context, num_slots=slots, dims=(experts, k, n),
                dtype=int8_dt, dtype_name=INT8, device=device,
            )
        ]
        ws_bank = ones(torch, experts, n, dtype=fp32_dt, device=device)
        if resolved == "grouped_matmul_swiglu_quant_weight_nz":
            return wrap_ring_step(slots, lambda s: op(x=x_ring[s], weight=w_bank[s], weight_scale=ws_bank, x_scale=x_scale, group_list=group_list, bias=None, swiglu_limit=0.0), retain_outputs=True)
        return wrap_ring_step(slots, lambda s: op(x_ring[s], w_bank[s], group_list, ws_bank, x_scale), retain_outputs=True)
    if experts > int(OP_CFG["cacheline_bytes"]) or (soc_arch == "A5" and resolved == "npu_grouped_matmul_swiglu_quant_v2"):
        w_bank = [[cast_weight_nz(torch, t, context)] for t in slice_ring_tensors(torch, context, num_slots=slots, dims=(experts, k, n), dtype=int8_dt, dtype_name=INT8, device=device)]
        ws_list = [ones(torch, experts, n, dtype=fp32_dt, device=device)]
        return wrap_ring_step(slots, lambda s: op(x_ring[s], w_bank[s], ws_list, x_scale, group_list=group_list), retain_outputs=True)
    per_expert = [slice_ring_tensors(torch, context, num_slots=slots, dims=(k, n), dtype=int8_dt, dtype_name=INT8, device=device) for _ in range(experts)]
    w_list = [[cast_weight_nz(torch, per_expert[e][s], context) for e in range(experts)] for s in range(len(per_expert[0]))]
    ws_list = [ones(torch, n, dtype=fp32_dt, device=device) for _ in range(experts)]
    return wrap_ring_step(slots, lambda s: op(x_ring[s], w_list[s], ws_list, x_scale, group_list=group_list), retain_outputs=True)

def _moe_gating_builder(*, builder: str, upstream_abi: str, candidates: Sequence[str]) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        resolved = resolved_kernel_name(torch, op, candidates, context)
        shape, device = shape_of(case), device_of(context)
        tokens = dim_int(shape, "tokens")
        has_e = "e" in shape
        experts = max(
            2,
            dim_int(
                shape, "e",
                dim_int(
                    shape, "experts",
                    dim_int(shape, "num_experts", dim_int(shape, "width", int(OP_CFG["topk_gating_default"]))),
                ),
            ),
        )
        raw_topk, topk_key = resolve_topk_dim(shape, int(OP_CFG["topk_gating_default"]), keys=("top_k", "topk"))
        top_k = max(1, min(experts, raw_topk))
        stride_tail = resolve_stride_dims(case, context)
        outer_mult = 1
        if stride_tail is not None and len(stride_tail) >= 2 and stride_tail[-1] == experts:
            outer_mult = math.prod(stride_tail[:-1])
        elif shape.get("heads") is not None:
            outer_mult = dim_int(shape, "heads", 1)
        elif shape.get("groups") is not None:
            outer_mult = dim_int(shape, "groups", 1)
        eff_rows = tokens * outer_mult
        dtype_name = require_declared_dtype(case)
        gating_actual: dict[str, Any] = {
            "tokens": tokens, "e": experts, "top_k": top_k, "dtype": dtype_name,
            "actual_executed_shape": [eff_rows, experts],
        }
        if not has_e:
            gating_actual["width"] = experts
        if shape.get("experts") is not None:
            gating_actual["experts"] = experts
        if topk_key and topk_key != "top_k":
            gating_actual[topk_key] = top_k
        if outer_mult > 1 and shape.get("heads") is not None:
            gating_actual["heads"] = outer_mult
        record_actual_shape(context, **gating_actual)
        dtype = resolve_case_dtype(torch, case)
        slots = cold_ring_slot_count(
            case, context, eff_rows * experts * element_bytes(dtype_name)
        )
        logits = slice_ring_tensors(
            torch, context, num_slots=slots, dims=(eff_rows, experts), dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        if builder == "moe_gating_topk_hash" and resolved == "moe_gating_top_k_hash":
            bias = zeros(torch, experts, dtype=dtype, device=device)
            input_ids = zeros(torch, eff_rows, dtype=getattr(torch, INT32, None), device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    logits[s], top_k, bias, input_ids,
                    k_group=1, group_count=1, group_select_mode=1,
                    renorm=0, norm_type=2, out_flag=False, bias_vl=bias,
                ),
                retain_outputs=True,
            )
        return wrap_ring_step(slots, lambda s: op(logits[s], k=top_k), retain_outputs=True)

    return build

def build_moe_init_routing(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = require_kernel(
        torch,
        case,
        context,
        ("npu_moe_init_routing_v2", "npu_moe_init_routing_v3", "npu_moe_init_routing"),
        builder="moe_init_routing",
        upstream_abi="aclnnMoeInitRoutingV3",
    )
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    tokens = tensor_dims[0]
    hidden = math.prod(tensor_dims[1:])
    experts = max(
        1,
        dim_int(shape, "e", dim_int(shape, "experts", dim_int(shape, "num_experts", int(OP_CFG["topk_gating_default"])))),
    )
    raw_topk, topk_key = resolve_topk_dim(shape, 1, keys=("top_k", "topk"))
    top_k = max(1, min(experts, raw_topk))
    dtype_name = require_declared_dtype(case)
    extra_r: dict[str, Any] = {}
    if topk_key and topk_key != "top_k":
        extra_r[topk_key] = top_k
    if shape.get("experts") is not None:
        extra_r["experts"] = experts
    record_actual_shape(
        context, e=experts, top_k=top_k, dtype=dtype_name,
        **{**actual_meta, "actual_executed_shape": [tokens, hidden]}, **extra_r,
    )
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, tokens * hidden * eb * 2)
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, hidden), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    expert_idx = zeros(torch, tokens, top_k, dtype=getattr(torch, INT32, None), device=device)
    return wrap_ring_step(
        slots,
        lambda s: op(
            x_ring[s], expert_idx, active_num=tokens * top_k, expert_num=experts,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, experts], quant_mode=-1,
        ),
        retain_outputs=True,
    )

def build_moe_token_permute(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_moe_token_permute", "moe_token_permute"),
        builder="moe_token_permute", upstream_abi="aclnnMoeTokenPermute",
    )
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    tokens = tensor_dims[0]
    hidden = math.prod(tensor_dims[1:])
    top_k, topk_key = resolve_topk_dim(shape, 1, keys=("top_k", "topk"))
    dtype_name = require_declared_dtype(case)
    extra_p: dict[str, Any] = {topk_key: top_k} if (topk_key and topk_key != "top_k") else {}
    record_actual_shape(
        context, top_k=top_k, dtype=dtype_name,
        **{**actual_meta, "actual_executed_shape": [tokens, hidden]}, **extra_p,
    )
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, tokens * hidden * eb * 2)
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(tokens, hidden), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    indices = zeros(torch, tokens, top_k, dtype=getattr(torch, INT32, None), device=device)
    return wrap_ring_step(slots, lambda s: op(x_ring[s], indices), retain_outputs=True)

def build_moe_token_unpermute(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = require_kernel(
        torch,
        case,
        context,
        ("npu_moe_token_unpermute", "npu_moe_finalize_routing", "moe_token_unpermute"),
        builder="moe_token_unpermute",
        upstream_abi="aclnnMoeTokenUnpermute",
    )
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    tokens = tensor_dims[0]
    hidden = math.prod(tensor_dims[1:])
    top_k, topk_key = resolve_topk_dim(shape, 1, keys=("top_k", "topk"))
    dtype_name = require_declared_dtype(case)
    total_rows = tokens * top_k
    extra_u: dict[str, Any] = {topk_key: top_k} if (topk_key and topk_key != "top_k") else {}
    record_actual_shape(
        context, top_k=top_k, dtype=dtype_name,
        **{**actual_meta, "actual_executed_shape": [total_rows, hidden]}, **extra_u,
    )
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, total_rows * hidden * eb * 2)
    permuted_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(total_rows, hidden), dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    sorted_ids = device_values(
        torch, list(range(total_rows)), dtype=getattr(torch, INT32, None), device=device,
    )
    probs = ones(torch, tokens, top_k, dtype=dtype, device=device)
    return wrap_ring_step(
        slots, lambda s: op(permuted_ring[s], sorted_ids, probs=probs), retain_outputs=True
    )

def build_histogram_v2(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = require_kernel(
        torch,
        case,
        context,
        ("npu_histogram_v2", "npu_histogram", "histogram_v2", "histc"),
        builder="histogram_v2",
        upstream_abi="aclnnHistogramV2",
    )
    shape, device = shape_of(case), device_of(context)
    tokens = dim_int(shape, "tokens")
    bins = max(
        1,
        dim_int(shape, "e", dim_int(shape, "experts", dim_int(shape, "bins", int(OP_CFG["histogram_bins_default"])))),
    )
    stride_tail = resolve_stride_dims(case, context)
    total_elems = tokens * math.prod(stride_tail) if stride_tail is not None else tokens
    hist_actual: dict[str, Any] = {
        "tokens": tokens, "e": bins, "bins": bins, "actual_executed_shape": [total_elems],
    }
    if "width" in shape:
        hist_actual["width"] = dim_int(shape, "width", 1)
    if shape.get("experts") is not None:
        hist_actual["experts"] = bins
    record_actual_shape(context, **hist_actual)
    idx = zeros(torch, total_elems, dtype=getattr(torch, INT32, None), device=device)
    return wrap_ring_step(1, lambda _s: op(idx, bins), retain_outputs=True)


COLLECTIVE_OPS = (
    "all_reduce", "quantized_all_reduce", "all_gather", "all_gather_into_tensor",
    "reduce_scatter", "reduce_scatter_tensor", "all_to_all", "all_to_all_single",
    "all_to_all_v", "p2p_send_recv", "send", "recv", "send_recv",
    "npu_moe_distribute_dispatch_v2", "npu_moe_distribute_combine_v2",
)
COLLECTIVE_ALIASES: dict[str, str] = {
    "all_reduce": "all_reduce",
    "allreduce": "all_reduce",
    "all_gather": "all_gather_into_tensor",
    "allgather": "all_gather_into_tensor",
    "all_gather_into_tensor": "all_gather_into_tensor",
    "reduce_scatter": "reduce_scatter_tensor",
    "reducescatter": "reduce_scatter_tensor",
    "reduce_scatter_tensor": "reduce_scatter_tensor",
    "all_to_all": "all_to_all_single",
    "alltoall": "all_to_all_single",
    "all_to_all_single": "all_to_all_single",
    "all_to_all_v": "all_to_all_v",
    "alltoallv": "all_to_all_v",
    "send": "send",
    "recv": "recv",
}

def _declared_group_size(case: Mapping[str, Any], context: Mapping[str, Any], *, default: int = 1) -> int:
    shape = shape_of(case)
    declared = case.get("group_size") or shape.get("group_size") or context.get("group_size")
    try:
        return max(1, int(declared)) if declared is not None else default
    except (TypeError, ValueError):
        return default


def _group_for(case: Mapping[str, Any], context: Mapping[str, Any]) -> Any:
    if "_compiled_collective_group" in context:
        return context["_compiled_collective_group"]
    name = str(case.get("group") or case.get("route") or "")
    groups = context.get("groups")
    if isinstance(groups, Mapping):
        raw_ranks = case.get("group_ranks") or case.get("participants")
        if isinstance(raw_ranks, (list, tuple, set, frozenset)):
            ranks = sorted({int(x) for x in raw_ranks if isinstance(x, int) and not isinstance(x, bool)})
            if len(ranks) > 1:
                explicit_key = f"{name or 'group'}@{','.join(str(r) for r in ranks)}"
                if explicit_key in groups:
                    return groups[explicit_key]
                raise ProfilerUsageError(
                    f"bench_collective_group_missing: explicit group_ranks {ranks!r} "
                    f"for {name or 'group'!r} was not created for this rank"
                )
        if not name:
            return groups.get("tp")
        group_size = _declared_group_size(case, context)
        if group_size > 1 and f"{name}:{group_size}" in groups:
            return groups[f"{name}:{group_size}"]
        if name not in groups:
            raise ProfilerUsageError(
                f"bench_collective_group_missing: named axis group {name!r} was not "
                "created for this rank; refusing to fall through to WORLD"
            )
        return groups[name]
    return context.get("group")

def _default_splits(elements: int, group_size: int) -> list[int]:
    quotient, remainder = divmod(int(elements), max(1, int(group_size)))
    return [quotient + (1 if idx < remainder else 0) for idx in range(group_size)]

def _circulant_splits(
    member_index: int, group_size: int, elements: int, style: str
) -> tuple[list[int], list[int]]:
    base = _default_splits(elements, group_size)

    def _send_for(idx: int) -> list[int]:
        send = [base[(peer - idx) % group_size] for peer in range(group_size)]
        if style == "skew_circulant" and group_size >= 2:
            moved = send[(idx + 1) % group_size] // 2
            if moved:
                send[(idx + 1) % group_size] -= moved
                send[(idx + 2) % group_size] += moved
        return send

    send_c = _send_for(member_index)
    recv_c = [_send_for(src)[member_index] for src in range(group_size)]
    return send_c, recv_c

def _resolve_dist(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], kind: str) -> Any:
    injected = context.get("dist")
    if injected is not None:
        return injected
    dist = getattr(torch, "distributed", None)
    if dist is None or not getattr(dist, "is_initialized", lambda: False)():
        raise_unmodeled(
            case, builder=kind, upstream_abi=f"hccl_{kind}",
            reason="distributed_process_group_not_initialized",
        )
    return dist

def _require_collective_dtype(case: Mapping[str, Any], shape: Mapping[str, Any]) -> str:
    case_dtype = case.get("dtype")
    source = case if isinstance(case_dtype, str) and case_dtype.strip() else shape
    raw_dtype = source.get("dtype")
    if not isinstance(raw_dtype, str) or not raw_dtype.strip():
        raise ProfilerUsageError("bench_collective_dtype_missing: requires dtype in the case or shape")
    dtype_name = require_declared_dtype(source)
    if dtype_name.lower() not in DTYPE_NAMES:
        raise ProfilerUsageError(f"bench_collective_dtype_unsupported: {dtype_name}")
    return dtype_name


def _bind_collective(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], kind: str) -> Callable[[], Any]:
    """Bind one HCCL collective to its declared group and split matrices."""
    if kind not in {"all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor",
                    "all_to_all_single", "all_to_all_v", "send", "recv"}:
        raise ProfilerUsageError(f"bench_collective_unsupported: {kind}")
    shape, device = shape_of(case), device_of(context)
    dtype_name = _require_collective_dtype(case, shape)
    dist = _resolve_dist(torch, case, context, kind)
    group = _group_for(case, context)
    eb = element_bytes(dtype_name)
    raw_bytes = case.get("nbytes") if case.get("nbytes") is not None else shape.get("bytes")
    nbytes = max(eb, int(raw_bytes if raw_bytes is not None else OP_CFG["collective_default_bytes"]))
    elements = max(1, nbytes // eb)
    world_fn = getattr(dist, "get_world_size", None)
    default = 0 if kind in {"all_gather_into_tensor", "reduce_scatter_tensor"} else 1
    group_size = int(world_fn(group)) if callable(world_fn) else _declared_group_size(case, context, default=default)
    if group_size < 1:
        raise ProfilerUsageError("bench_collective_group_size_invalid")
    explicit_in = case.get("input_bytes") or shape.get("input_bytes")
    explicit_out = case.get("output_bytes") or shape.get("output_bytes")
    in_elements = max(1, int(explicit_in) // eb) if explicit_in is not None else elements
    if kind == "reduce_scatter_tensor":
        out_elements = (
            max(1, int(explicit_out) // eb)
            if explicit_out is not None
            else max(1, in_elements // group_size)
        )
        if explicit_in is None and explicit_out is not None:
            in_elements = out_elements * group_size
    elif kind == "all_gather_into_tensor":
        out_elements = (
            max(1, int(explicit_out) // eb)
            if explicit_out is not None
            else in_elements * group_size
        )
    elif kind == "all_to_all_single":
        req_a2a_bytes = (
            int(explicit_in)
            if explicit_in is not None
            else (int(raw_bytes) if raw_bytes is not None else nbytes)
        )
        divisor = eb * group_size if group_size > 1 else eb
        if req_a2a_bytes <= 0 or req_a2a_bytes % divisor != 0:
            raise ProfilerUsageError(
                f"bench_all_to_all_bytes_indivisible: requested {req_a2a_bytes} bytes "
                f"({dtype_name}, eb={eb}, group_size={group_size}) is not divisible by {divisor}"
            )
        in_elements = req_a2a_bytes // eb
        out_elements = in_elements
    elif kind == "all_to_all_v":
        out_elements = in_elements
    else:
        out_elements = 0
    in_bytes = in_elements * eb
    out_bytes = (out_elements or in_elements) * eb
    exec_bytes = (
        out_bytes
        if kind == "reduce_scatter_tensor" and explicit_out is not None
        else in_bytes
    )
    actual_extra: dict[str, Any] = {}
    if kind == "all_to_all_single":
        actual_extra["actual_bytes"] = exec_bytes
        actual_extra["actual_executed_shape"] = [in_elements]
    record_actual_shape(
        context,
        dtype=dtype_name,
        nbytes=exec_bytes,
        bytes=exec_bytes,
        input_bytes=in_bytes,
        output_bytes=out_bytes,
        elements=in_elements,
        output_elements=out_elements or in_elements,
        group_size=group_size,
        **actual_extra,
    )
    buf_dt = resolve_case_dtype(torch, {"dtype": dtype_name})
    slots = cold_ring_slot_count(case, context, (in_elements + out_elements) * eb)
    bufs = slice_ring_tensors(torch, context, num_slots=slots, dims=(in_elements,),
                              dtype=buf_dt, dtype_name=dtype_name, device=device)
    if kind == "all_reduce":
        return wrap_ring_step(slots, lambda s: (dist.all_reduce(bufs[s], group=group), bufs[s])[1])
    if kind == "all_gather_into_tensor":
        outs = slice_ring_tensors(torch, context, num_slots=slots, dims=(out_elements,),
                                  dtype=buf_dt, dtype_name=dtype_name, device=device)
        return wrap_ring_step(slots, lambda s: (
            dist.all_gather_into_tensor(outs[s], bufs[s], group=group), outs[s])[1])
    if kind == "reduce_scatter_tensor":
        outs = slice_ring_tensors(torch, context, num_slots=slots,
                                  dims=(out_elements,),
                                  dtype=buf_dt, dtype_name=dtype_name, device=device)
        return wrap_ring_step(slots, lambda s: (
            dist.reduce_scatter_tensor(outs[s], bufs[s], group=group), outs[s])[1])
    if kind in {"all_to_all_single", "all_to_all_v"}:
        outs = slice_ring_tensors(torch, context, num_slots=slots, dims=(in_elements,),
                                  dtype=buf_dt, dtype_name=dtype_name, device=device)
        if kind == "all_to_all_single":
            return wrap_ring_step(slots, lambda s: (
                dist.all_to_all_single(outs[s], bufs[s], group=group), outs[s])[1])
        style = str(case.get("split_style") or "")
        if style in {"uniform", "skew_circulant"} and not (case.get("recv_counts") or case.get("recv_splits")):
            raw_ranks = case.get("group_ranks") or case.get("participants") or ()
            rank = int(context.get("rank") or 0)
            member_idx = raw_ranks.index(rank) if isinstance(raw_ranks, (list, tuple)) and rank in raw_ranks else (rank % group_size)
            send_c, recv_c = _circulant_splits(member_idx, group_size, in_elements, style)
        else:
            send_c = [int(x) for x in (case.get("send_counts") or case.get("send_splits")
                                       or _default_splits(in_elements, group_size))]
            recv_c = [int(x) for x in (case.get("recv_counts") or case.get("recv_splits") or send_c)]
        return wrap_ring_step(slots, lambda s: (
            dist.all_to_all_single(outs[s], bufs[s], output_split_sizes=recv_c,
                                   input_split_sizes=send_c, group=group), outs[s])[1])
    peer = int(case.get("peer") or 0)
    if kind == "send":
        return wrap_ring_step(slots, lambda s: (dist.send(bufs[s], dst=peer, group=group), bufs[s])[1])
    return wrap_ring_step(slots, lambda s: (dist.recv(bufs[s], src=peer, group=group), bufs[s])[1])


def _pair_for_rank(pairs: Sequence[Any], rank: int) -> tuple[int, int] | None:
    for item in pairs:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            first, second = int(item[0]), int(item[1])
            if rank in (first, second):
                return first, second
    return None


def _noop_send_recv(case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    shape = shape_of(case)
    dtype_name = _require_collective_dtype(case, shape)
    eb = element_bytes(dtype_name)
    nbytes = max(eb, int(case.get("nbytes") or shape.get("bytes") or OP_CFG["collective_default_bytes"]))
    group_size = _declared_group_size(case, context, default=2)
    record_actual_shape(
        context, dtype=dtype_name, nbytes=nbytes, bytes=nbytes,
        elements=max(1, nbytes // eb), output_elements=max(1, nbytes // eb), group_size=group_size,
    )
    return lambda: None


def build_send_recv(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    rank = int(context.get("rank") or 0)
    pair_rounds = case.get("pair_rounds")
    if isinstance(pair_rounds, (list, tuple)) and pair_rounds:
        steps: list[Callable[[], Any]] = []
        for round_pairs in pair_rounds:
            active = _pair_for_rank(round_pairs, rank) if isinstance(round_pairs, (list, tuple)) else None
            if active is None:
                steps.append(_noop_send_recv(case, context))
                continue
            direction = "send" if rank == active[0] else "recv"
            peer = active[1] if rank == active[0] else active[0]
            steps.append(_bind_collective(torch, {**case, "direction": direction, "peer": peer}, context, direction))
        cursor = [0]

        def _round_step() -> Any:
            idx = cursor[0] % len(steps)
            cursor[0] += 1
            return steps[idx]()

        return _round_step
    pairs = case.get("pairs")
    if isinstance(pairs, (list, tuple)) and pairs:
        active = _pair_for_rank(pairs, rank)
        if active is None:
            return _noop_send_recv(case, context)
        direction = "send" if rank == active[0] else "recv"
        peer = active[1] if rank == active[0] else active[0]
        return _bind_collective(torch, {**case, "direction": direction, "peer": peer}, context, direction)
    direction = str(case.get("direction") or case.get("op") or "send")
    pair = case.get("pair")
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        first, second = int(pair[0]), int(pair[1])
        if rank not in (first, second):
            return _noop_send_recv(case, context)
        if direction not in {"send", "recv"}:
            direction = "send" if rank == first else "recv"
        if "peer" not in case:
            case = {**case, "peer": second if rank == first else first}
    elif direction not in {"send", "recv"}:
        direction = "send"
    return _bind_collective(torch, case, context, direction)

def _extract_input_stride_width(
    case: Mapping[str, Any], context: Mapping[str, Any] | None
) -> int | None:
    strides = case.get("strides")
    if not isinstance(strides, Mapping):
        ckey = case.get("canonical_key")
        strides = ckey.get("strides") if isinstance(ckey, Mapping) else None
    if not isinstance(strides, Mapping) and isinstance(context, Mapping):
        meta = context.get("_case_meta")
        strides = meta.get("strides") if isinstance(meta, Mapping) else None
    inp_stride = strides.get("input") if isinstance(strides, Mapping) else None
    if isinstance(inp_stride, (list, tuple)) and len(inp_stride) >= 2:
        try:
            cand = int(inp_stride[0])
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid input stride width") from exc
        if cand > 1:
            return cand
    return None


def _byte_sized_collective_dims(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    elem_bytes: int,
    context: Mapping[str, Any] | None,
    *,
    builder: str,
) -> tuple[int, int]:
    if "tokens" in shape and "width" in shape:
        tensor_dims, _ = resolve_nd_shape(case, context)
        return tensor_dims[0], math.prod(tensor_dims[1:])
    raw_bytes = case.get("nbytes") if case.get("nbytes") is not None else shape.get("bytes")
    if raw_bytes is None:
        return dims_2d(case)
    nbytes = int(raw_bytes)
    eb = max(1, int(elem_bytes))
    if nbytes <= 0 or nbytes % eb != 0:
        raise ProfilerUsageError(
            f"bench_collective_bytes_unrepresentable: {builder} cannot represent {nbytes} bytes "
            f"with element_bytes={eb}"
        )
    total_elements = nbytes // eb
    if "width" in shape:
        width = dim_int(shape, "width")
        if total_elements % width != 0:
            raise ProfilerUsageError(
                f"bench_collective_bytes_unrepresentable: {builder} bytes={nbytes} "
                f"incompatible with width={width}"
            )
        return total_elements // width, width
    if "tokens" in shape:
        tokens = dim_int(shape, "tokens")
        if total_elements % tokens != 0:
            raise ProfilerUsageError(
                f"bench_collective_bytes_unrepresentable: {builder} bytes={nbytes} "
                f"incompatible with tokens={tokens}"
            )
        return tokens, total_elements // tokens
    stride_w = _extract_input_stride_width(case, context)
    if stride_w is not None:
        if total_elements % stride_w != 0:
            raise ProfilerUsageError(
                f"bench_collective_bytes_unrepresentable: {builder} bytes={nbytes} "
                f"incompatible with stride width={stride_w}"
            )
        return total_elements // stride_w, stride_w
    default_w = int(OP_CFG["attention_head_dim"])
    if total_elements >= default_w and total_elements % default_w == 0:
        return total_elements // default_w, default_w
    return 1, total_elements


def build_quantized_all_reduce(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = resolve_op(torch, "npu_quant_all_reduce", context=context, allow_torch_attr=False) or resolve_op(
        torch, "quantized_all_reduce", context=context, allow_torch_attr=False
    )
    if not callable(op):
        op = require_kernel(
            torch,
            case,
            context,
            ("npu_quant_all_reduce", "quant_all_reduce", "quantized_all_reduce"),
            builder="quantized_all_reduce",
            upstream_abi="hcclAllReduceInt8",
        )
    shape, device = shape_of(case), device_of(context)
    dtype_name = require_declared_dtype(case).lower()
    buf_dt = resolve_case_dtype(torch, case)
    eb = element_bytes(buf_dt)
    tokens, width = _byte_sized_collective_dims(
        case, shape, eb, context, builder="quantized_all_reduce"
    )
    x = zeros(torch, tokens, width, dtype=buf_dt, device=device)
    actual_bytes = tokens * width * eb
    record_actual_shape(
        context, tokens=tokens, width=width, bytes=actual_bytes, nbytes=actual_bytes,
        group_size=_declared_group_size(case, context), dtype=dtype_name,
    )
    return wrap_ring_step(1, lambda _s: op(x), retain_outputs=True)

def build_p2p_send_recv(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    op = resolve_op(torch, "npu_p2p_send_recv", context=context, allow_torch_attr=False) or resolve_op(
        torch, "p2p_send_recv", context=context, allow_torch_attr=False
    )
    shape = shape_of(case)
    dtype_name = _require_collective_dtype(case, shape).lower()
    if callable(op):
        device = device_of(context)
        buf_dt = resolve_case_dtype(torch, {"dtype": dtype_name})
        eb = element_bytes(buf_dt)
        tokens, width = _byte_sized_collective_dims(
            case, shape, eb, context, builder="p2p_send_recv"
        )
        buf = zeros(torch, tokens, width, dtype=buf_dt, device=device)
        actual_bytes = tokens * width * eb
        record_actual_shape(
            context, tokens=tokens, width=width, bytes=actual_bytes, nbytes=actual_bytes,
            group_size=_declared_group_size(case, context, default=2), dtype=dtype_name,
        )
        return wrap_ring_step(1, lambda _s: op(buf), retain_outputs=True)
    dist = context.get("dist") or getattr(torch, "distributed", None)
    if dist is None or not getattr(dist, "is_initialized", lambda: False)():
        raise_unmodeled(
            case, builder="p2p_send_recv", upstream_abi="hcclSendRecv",
            reason="distributed_process_group_not_initialized",
        )
    group = context.get("group")
    world = max(2, int(context.get("group_size") or dist.get_world_size(group)))
    rank = int(getattr(dist, "get_rank", lambda _g=None: 0)(group))
    peer = (rank + 1) % world
    src = (rank - 1) % world
    buf_dt = resolve_case_dtype(torch, {"dtype": dtype_name})
    eb = element_bytes(buf_dt)
    raw_bytes = case.get("nbytes") if case.get("nbytes") is not None else shape.get("bytes")
    nbytes = int(OP_CFG["collective_default_bytes"]) if raw_bytes is None else int(raw_bytes)
    if nbytes <= 0 or nbytes % eb != 0:
        raise ProfilerUsageError(
            f"bench_collective_bytes_unrepresentable: p2p_send_recv cannot represent {nbytes} bytes "
            f"in {dtype_name}"
        )
    count = nbytes // eb
    actual_bytes = count * eb
    record_actual_shape(
        context, bytes=actual_bytes, nbytes=actual_bytes, elements=count, group_size=world, dtype=dtype_name,
    )
    device = device_of(context)
    send_buf = ones(torch, count, dtype=buf_dt, device=device)
    recv_buf = zeros(torch, count, dtype=buf_dt, device=device)

    def step(_slot: int) -> Any:
        ops = [
            dist.P2POp(dist.isend, send_buf, peer, group=group),
            dist.P2POp(dist.irecv, recv_buf, src, group=group),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        return recv_buf

    return wrap_ring_step(1, step)

def _mc2_dims(
    case: Mapping[str, Any], shape: Mapping[str, Any], elem_bytes: int,
    context: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    if "tokens" in shape and "width" in shape:
        tensor_dims, _ = resolve_nd_shape(case, context)
        return tensor_dims[0], math.prod(tensor_dims[1:])
    raw_bytes = case.get("nbytes") if case.get("nbytes") is not None else shape.get("bytes")
    if raw_bytes is None:
        return dims_2d(case)
    nbytes = int(raw_bytes)
    eb = max(1, int(elem_bytes)) * dim_int(shape, "top_k", 1)
    if nbytes <= 0 or nbytes % eb != 0:
        raise ProfilerUsageError(
            f"bench_mc2_bytes_unrepresentable: bytes={nbytes} not divisible by element_bytes={eb}"
        )
    total_elements = nbytes // eb
    if "width" in shape:
        width = dim_int(shape, "width")
        if total_elements % width != 0:
            raise ProfilerUsageError(
                f"bench_mc2_bytes_unrepresentable: bytes={nbytes} incompatible with width={width}"
            )
        return total_elements // width, width
    if "tokens" in shape:
        tokens = dim_int(shape, "tokens")
        if total_elements % tokens != 0:
            raise ProfilerUsageError(
                f"bench_mc2_bytes_unrepresentable: bytes={nbytes} incompatible with tokens={tokens}"
            )
        return tokens, total_elements // tokens
    min_w = int(OP_CFG["mc2_min_width"])
    max_w = int(OP_CFG["mc2_max_width"])
    align = int(OP_CFG["cacheline_bytes"])
    stride_w = _extract_input_stride_width(case, context)
    if stride_w is not None and total_elements % stride_w == 0:
        return total_elements // stride_w, stride_w
    for cand in OP_CFG["mc2_width_candidates"]:
        width = int(cand)
        if min_w <= width <= max_w and total_elements >= width and total_elements % width == 0:
            return total_elements // width, width
    if total_elements >= min_w:
        upper = min(max_w, total_elements)
        aligned_upper = (upper // align) * align
        for width in range(aligned_upper, min_w - 1, -align):
            if total_elements % width == 0:
                return total_elements // width, width
        for width in range(upper, min_w - 1, -1):
            if total_elements % width == 0:
                return total_elements // width, width
    raise ProfilerUsageError(
        f"bench_mc2_bytes_unrepresentable: bytes={nbytes} (elements={total_elements}) "
        f"cannot be factored without padding into CANN-legal MC2 width in [{min_w}, {max_w}]"
    )


def _mc2_factor_rows(
    tokens: int,
    top_k: int,
    moe_expert_num: int,
    ep_world: int,
    *,
    max_bs: int,
) -> tuple[int, int, int]:
    """Keep per-rank MC2 batch size within CANN A3/A5 limit (<= 512) by factoring expanded rows into top_k."""
    if tokens <= max_bs:
        return tokens, top_k, moe_expert_num
    total_rows = tokens * top_k
    min_k = max(top_k, (total_rows + max_bs - 1) // max_bs)
    eff_top_k = min_k
    bs = (total_rows + eff_top_k - 1) // eff_top_k
    for cand_k in range(min_k, min_k + max_bs + 1):
        if total_rows % cand_k == 0 and (total_rows // cand_k) <= max_bs:
            eff_top_k = cand_k
            bs = total_rows // cand_k
            break
    aligned_experts = ((max(moe_expert_num, eff_top_k, ep_world) + ep_world - 1) // ep_world) * ep_world
    return bs, eff_top_k, aligned_experts


def _resolve_mc2_comm_alg(
    case: Mapping[str, Any], shape: Mapping[str, Any], context: Mapping[str, Any]
) -> str:
    meta = case.get("metadata") if isinstance(case.get("metadata"), Mapping) else {}
    ctx_meta = context.get("_case_meta") if isinstance(context.get("_case_meta"), Mapping) else {}
    for source in (case, shape, meta, context, ctx_meta):
        if not isinstance(source, Mapping):
            continue
        for key in ("comm_alg", "mc2_comm_alg"):
            raw = str(source.get(key) or "").strip()
            if raw:
                return raw
    return ""

def _resolve_hccl_comm_name(torch: Any, group: Any, ep_rank: int, fallback: str) -> str:
    backend_fn = getattr(group, "_get_backend", None)
    if not callable(backend_fn):
        return fallback
    dev_ctor = getattr(torch, "device", None)
    backend_obj = backend_fn(dev_ctor("npu")) if callable(dev_ctor) else backend_fn()
    namer = getattr(backend_obj, "get_hccl_comm_name", None)
    return str(namer(ep_rank)) if callable(namer) else fallback

def _resolve_mc2_group(case: Mapping[str, Any], context: Mapping[str, Any]) -> Any:
    if "_compiled_collective_group" in context:
        return context["_compiled_collective_group"]
    groups = context.get("groups")
    if not isinstance(groups, Mapping):
        return None
    name = str(case.get("group") or case.get("route") or "")
    raw_ranks = case.get("group_ranks") or case.get("participants")
    if isinstance(raw_ranks, (list, tuple, set, frozenset)):
        ranks = sorted({int(x) for x in raw_ranks if isinstance(x, int) and not isinstance(x, bool)})
        if len(ranks) > 1:
            sig = ",".join(str(r) for r in ranks)
            for prefix in (name, "ep", "mc2", "group"):
                if prefix and f"{prefix}@{sig}" in groups:
                    return groups[f"{prefix}@{sig}"]
    declared_size = _declared_group_size(case, context)
    for prefix in (name, "ep", "mc2"):
        if prefix and f"{prefix}:{declared_size}" in groups:
            return groups[f"{prefix}:{declared_size}"]
    for prefix in (name, "ep", "mc2"):
        if prefix and prefix in groups:
            return groups[prefix]
    return None

def _mc2_expert_ids(
    torch: Any,
    tokens: int,
    top_k: int,
    moe_expert_num: int,
    device: str,
    *,
    ep_rank: int = 0,
    ep_world: int = 1,
) -> Any:
    int32 = getattr(torch, INT32, None)
    world = max(1, int(ep_world))
    rank = int(ep_rank) % world
    experts_per_rank = max(1, moe_expert_num // world)
    total = tokens * top_k
    if total > int(OP_CFG["mc2_expert_ids_python_limit"]):
        arange = getattr(torch, "arange", None)
        if callable(arange):
            try:
                flat = arange(total, dtype=int32, device=device)
                target_rank = (flat + rank) % world
                local_idx = (flat // world) % experts_per_rank
                eids = target_rank * experts_per_rank + local_idx
                view_fn = getattr(eids, "view", None)
                if callable(view_fn):
                    return view_fn(tokens, top_k)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _dfx_trace.record_degraded("mc2_expert_ids_device_build_failed", str(exc))
    eid_rows = [
        [
            (((t * top_k + k_idx) + rank) % world) * experts_per_rank
            + (((t * top_k + k_idx) // world) % experts_per_rank)
            for k_idx in range(top_k)
        ]
        for t in range(tokens)
    ]
    return device_values(torch, eid_rows, dtype=int32, device=device)

def _mc2_builder(*, builder: str, upstream_abi: str, candidates: Sequence[str]) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    """[Cohesive-Pipeline] Factory constructing MC2 MoE dispatch/combine collective builders across A3/A5 ABIs."""
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        """[Cohesive-Pipeline] Allocate MC2 dispatch/combine tensors and return the timed callable."""
        soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
        effective_candidates = candidates
        if soc_arch == "A5" and builder == "mc2_dispatch_v3":
            effective_candidates = (*candidates, "npu_moe_distribute_dispatch_v2")
        elif soc_arch == "A5" and builder == "mc2_combine_v3":
            effective_candidates = (*candidates, "npu_moe_distribute_combine_v2")
        op = require_kernel(
            torch, case, context, effective_candidates, builder=builder, upstream_abi=upstream_abi
        )
        shape, device = shape_of(case), device_of(context)
        raw_dt = require_declared_dtype(case).lower()
        eb = element_bytes(raw_dt)
        tokens, width = _mc2_dims(case, shape, eb, context)
        hcomm = str(context.get("hcomm_info") or case.get("group") or "tp")
        ep_world = max(1, int(context.get("ep_world_size") or case.get("group_size") or shape.get("group_size") or context.get("group_size") or 1))
        ep_rank = int(context.get("ep_rank_id") or context.get("rank") or case.get("ep_rank_id") or 0)
        group = _resolve_mc2_group(case, context)
        dist = context.get("dist") or getattr(torch, "distributed", None)
        if group is not None and dist is not None:
            rank_fn = getattr(dist, "get_rank", None)
            world_fn = getattr(dist, "get_world_size", None)
            if callable(rank_fn):
                ep_rank = int(rank_fn(group))
            if callable(world_fn):
                ep_world = int(world_fn(group))
            hcomm = _resolve_hccl_comm_name(torch, group, ep_rank, hcomm)
        raw_experts = dim_int(shape, "e", max(ep_world, int(OP_CFG["topk_gating_default"])))
        moe_expert_num = ((max(raw_experts, ep_world) + ep_world - 1) // ep_world) * ep_world
        top_k = max(1, min(moe_expert_num, dim_int(shape, "top_k", 1)))
        max_bs = int(OP_CFG["mc2_min_width"]) // 2
        if builder != "megamoe_fused_mc2":
            bs, eff_top_k, moe_expert_num = _mc2_factor_rows(
                tokens, top_k, moe_expert_num, ep_world, max_bs=max_bs,
            )
        else:
            bs, eff_top_k = tokens, top_k
        is_int8_comm = raw_dt == INT8
        is_fp8_comm = raw_dt in A5_ONLY_FP8_DTYPES
        resolved_op = resolved_kernel_name(torch, op, effective_candidates, context)
        combine_comm_quant_mode = 0
        if "combine" in builder:
            if is_fp8_comm:
                raise_unmodeled(
                    case, builder=builder, upstream_abi=upstream_abi,
                    reason=f"mc2_combine_comm_dtype_unsupported:{raw_dt}",
                    candidates=effective_candidates, context=context,
                )
            if is_int8_comm:
                if resolved_op == "npu_moe_distribute_combine":
                    raise_unmodeled(
                        case, builder=builder, upstream_abi=upstream_abi,
                        reason="mc2_combine_v1_int8_comm_unsupported",
                        candidates=("npu_moe_distribute_combine_v2", "npu_moe_distribute_combine_v3"),
                        context=context,
                    )
                combine_comm_quant_mode = int(OP_CFG["mc2_combine_comm_quant_int8_mode"])
        if is_int8_comm or is_fp8_comm:
            x_dtype = torch_dtype(torch, BFLOAT16) or resolve_case_dtype(torch, case)
            quant_mode = int(OP_CFG["mc2_dispatch_quant_int8_mode"])
            y_dtype = torch_dtype(torch, raw_dt) if is_fp8_comm else None
        else:
            x_dtype = resolve_case_dtype(torch, case)
            quant_mode = 0
            y_dtype = None
        fp32 = getattr(torch, FLOAT32, x_dtype)
        comm_alg = _resolve_mc2_comm_alg(case, shape, context)
        explicit_2d = "tokens" in shape and "width" in shape
        req_bytes = case.get("nbytes") if case.get("nbytes") is not None else shape.get("bytes")
        exec_bytes = bs * eff_top_k * width * eb
        if not explicit_2d and req_bytes is not None and exec_bytes != int(req_bytes):
            raise ProfilerUsageError(
                f"bench_mc2_bytes_unrepresentable: requested bytes={int(req_bytes)} "
                f"cannot be represented without padding (executed={exec_bytes})"
            )
        mc2_extra_actual: dict[str, Any] = {"actual_bytes": exec_bytes}
        if combine_comm_quant_mode:
            mc2_extra_actual["comm_quant_mode"] = combine_comm_quant_mode
        if comm_alg:
            mc2_extra_actual["comm_alg"] = comm_alg
        if bs != tokens or eff_top_k != top_k:
            mc2_extra_actual["actual_executed_shape"] = [bs, width]
            mc2_extra_actual["actual_top_k"] = eff_top_k
        record_actual_shape(
            context,
            tokens=tokens if "tokens" in shape else bs,
            width=width,
            e=raw_experts if "e" in shape else moe_expert_num,
            top_k=top_k if "top_k" in shape else eff_top_k,
            bytes=exec_bytes, nbytes=exec_bytes, group_size=ep_world, dtype=raw_dt,
            **mc2_extra_actual,
        )
        x = zeros(torch, bs, width, dtype=x_dtype, device=device)
        expert_ids = _mc2_expert_ids(
            torch, bs, eff_top_k, moe_expert_num, device, ep_rank=ep_rank, ep_world=ep_world,
        )
        scales = ones(torch, bs, eff_top_k, dtype=fp32, device=device)
        if "combine" in builder:
            dispatch_op = resolve_op(
                torch, "npu_moe_distribute_dispatch_v2", context=context, allow_torch_attr=False
            ) or resolve_op(
                torch, "npu_moe_distribute_dispatch", context=context, allow_torch_attr=False
            )
            expand_x = x
            assist_info = zeros(
                torch, bs, eff_top_k, dtype=getattr(torch, INT32, None), device=device
            )
            ep_counts = ones(torch, moe_expert_num, dtype=getattr(torch, INT32, None), device=device)
            combine_extra: dict[str, Any] = {}
            if combine_comm_quant_mode:
                combine_extra["comm_quant_mode"] = combine_comm_quant_mode
            if comm_alg:
                combine_extra["comm_alg"] = comm_alg
            if callable(dispatch_op) and group is not None:
                setup_dispatch_kw: dict[str, Any] = {
                    "x": x, "expert_ids": expert_ids, "group_ep": hcomm,
                    "ep_world_size": ep_world, "ep_rank_id": ep_rank,
                    "moe_expert_num": moe_expert_num,
                    "expert_shard_type": 0, "shared_expert_rank_num": 0,
                    "quant_mode": 0, "global_bs": 0,
                }
                if comm_alg:
                    setup_dispatch_kw["comm_alg"] = comm_alg
                disp_out = dispatch_op(**setup_dispatch_kw)
                min_out = int(OP_CFG["mc2_dispatch_min_outputs"])
                ep_idx = int(OP_CFG["mc2_dispatch_ep_counts_index"])
                sc_idx = int(OP_CFG["mc2_dispatch_scales_index"])
                if isinstance(disp_out, (tuple, list)) and len(disp_out) >= min_out:
                    expand_x = disp_out[0]
                    assist_info = disp_out[2]
                    ep_counts = disp_out[ep_idx]
                    if len(disp_out) > sc_idx and disp_out[sc_idx] is not None:
                        combine_extra["expand_scales"] = disp_out[sc_idx]
            return wrap_ring_step(
                1,
                lambda _s: op(
                    expand_x=expand_x, expert_ids=expert_ids,
                    assist_info_for_combine=assist_info, ep_send_counts=ep_counts,
                    expert_scales=scales, group_ep=hcomm, ep_world_size=ep_world,
                    ep_rank_id=ep_rank, moe_expert_num=moe_expert_num,
                    expert_shard_type=0, shared_expert_rank_num=0, global_bs=0,
                    **combine_extra,
                ),
                retain_outputs=True,
            )
        if "dispatch" in builder:
            dispatch_kw: dict[str, Any] = {
                "x": x, "expert_ids": expert_ids, "ep_world_size": ep_world,
                "ep_rank_id": ep_rank, "moe_expert_num": moe_expert_num,
                "group_ep": hcomm, "expert_scales": scales,
                "expert_shard_type": 0, "shared_expert_rank_num": 0,
                "quant_mode": quant_mode, "global_bs": 0,
            }
            if y_dtype is not None:
                dispatch_kw["y_dtype"] = y_dtype
            if comm_alg:
                dispatch_kw["comm_alg"] = comm_alg
            min_out = int(OP_CFG["mc2_dispatch_min_outputs"])
            dyn_scale_pos = int(OP_CFG["mc2_dispatch_dynamic_scales_index"])
            nums_pos = int(OP_CFG["mc2_dispatch_expert_nums_index"])
            ep_pos = int(OP_CFG["mc2_dispatch_ep_counts_index"])
            valid_rows = bs * eff_top_k

            def _active_rows(tensor: Any) -> Any:
                t_shape = getattr(tensor, "shape", None)
                if not t_shape or int(t_shape[0]) <= valid_rows:
                    return tensor
                narrow = getattr(tensor, "narrow", None)
                if callable(narrow):
                    return narrow(0, 0, valid_rows)
                try:
                    return tensor[:valid_rows]
                except (IndexError, TypeError):
                    return tensor

            def _run_dispatch(_s: int) -> Any:
                raw = op(**dispatch_kw)
                if isinstance(raw, (tuple, list)) and len(raw) >= min_out:
                    if quant_mode > 0:
                        return (
                            _active_rows(raw[0]),
                            _active_rows(raw[dyn_scale_pos]),
                            raw[nums_pos],
                            raw[ep_pos],
                        )
                    return (_active_rows(raw[0]), raw[nums_pos], raw[ep_pos])
                return raw

            return wrap_ring_step(1, _run_dispatch, retain_outputs=True)
        return wrap_ring_step(
            1, lambda _s: op(x, expert_ids, scales=scales), retain_outputs=True
        )

    return build

def _matmul_collective_builder(*, builder: str, upstream_abi: str, candidates: Sequence[str]) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        shape, device = shape_of(case), device_of(context)
        m, n, k = dim_int(shape, "m"), dim_int(shape, "n"), dim_int(shape, "k")
        dtype_name = require_declared_dtype(case)
        dtype = resolve_case_dtype(torch, case)
        x = zeros(torch, m, k, dtype=dtype, device=device)
        w = zeros(torch, k, n, dtype=dtype, device=device)
        hcomm = str(context.get("hcomm_info") or case.get("group") or "tp")
        world = max(1, int(context.get("group_size") or shape.get("group_size") or 1))
        record_actual_shape(context, m=m, n=n, k=k, group_size=world, dtype=dtype_name)
        return wrap_ring_step(1, lambda _s: op(x, w, hcomm, world), retain_outputs=True)

    return build

def build_muls_add(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
    candidates = ("muls_add", "muls_add_triton", "npu_muls_add", "muls_add_kernel", "addcmul")
    extra_mods = ("vllm_ascend.ops.triton.muls_add",)
    op = require_kernel(
        torch,
        case,
        context,
        candidates,
        builder="muls_add",
        upstream_abi="muls_add_kernel",
        extra_modules=extra_mods,
    )
    resolved = resolved_kernel_name(torch, op, candidates, context, extra_modules=extra_mods)
    device = device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(context, dtype=dtype_name, **actual_meta)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(
        case, context, math.prod(tensor_dims) * eb * int(OP_CFG["binary_io_tensor_count"])
    )
    a_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    b_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    if resolved in {"muls_add", "muls_add_triton"}:
        ensure_triton_device_properties(torch, context)
        scale = float(case.get("scale", OP_CFG["muls_add_scale_default"]))
        return wrap_ring_step(
            slots, lambda s: op(a_ring[s], b_ring[s], scale), retain_outputs=True
        )
    c_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    return wrap_ring_step(
        slots, lambda s: op(a_ring[s], b_ring[s], c_ring[s]), retain_outputs=True
    )


def build_moe_ffn(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Bind fused MoE FFN with explicit expert gate/up/down weights and group_list."""
    candidates = ("npu_moe_ffn", "npu_fused_moe_ffn", "moe_ffn")
    op = None
    for cand in candidates:
        op = resolve_op(torch, cand, context=context, allow_torch_attr=False)
        if op is not None:
            break
    if op is None:
        return build_grouped_matmul(torch, case, context)
    shape, device = shape_of(case), device_of(context)
    m = dim_int(shape, "m", dim_int(shape, "tokens", 1))
    k = dim_int(shape, "k", dim_int(shape, "width", int(OP_CFG["attention_head_dim"])))
    n = dim_int(shape, "n", k)
    experts = max(1, dim_int(shape, "e", 2))
    counts, _cum = _expert_counts(case, m, experts)
    dtype_name = require_declared_dtype(case)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, (m * k + experts * k * n * 2 + m * k) * eb)
    x_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=(m, k), dtype=dtype, dtype_name=dtype_name, device=device)
    w1_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=(experts, k, n), dtype=dtype, dtype_name=dtype_name, device=device)
    w2_ring = slice_ring_tensors(torch, context, num_slots=slots, dims=(experts, n, k), dtype=dtype, dtype_name=dtype_name, device=device)
    gl = device_values(torch, counts, dtype=resolve_case_dtype(torch, {"dtype": INT64}), device=device)
    record_actual_shape(context, m=m, n=n, k=k, e=len(counts), dtype=dtype_name)
    return wrap_ring_step(slots, lambda s: op(x_ring[s], w1_ring[s], w2_ring[s], gl), retain_outputs=True)


MOE_COMM_BUILDERS: dict[str, Callable[..., Callable[[], Any]]] = {
    "matmul": build_matmul, "quant_matmul": build_quant_matmul,
    "grouped_matmul": build_grouped_matmul,
    "grouped_matmul_swiglu_quant": build_grouped_matmul_swiglu_quant,
    "moe_gating_topk": _moe_gating_builder(
        builder="moe_gating_topk", upstream_abi="aclnnMoeGatingTopKSoftmaxV2",
        candidates=("npu_moe_gating_top_k_softmax", "npu_moe_gating_top_k")),
    "moe_gating_topk_hash": _moe_gating_builder(
        builder="moe_gating_topk_hash", upstream_abi="aclnnMoeGatingTopKHash",
        candidates=("npu_moe_gating_top_k_hash", "moe_gating_top_k_hash", "moe_gating_topk_hash")),
    "moe_init_routing": build_moe_init_routing,
    "moe_token_permute": build_moe_token_permute,
    "moe_token_unpermute": build_moe_token_unpermute,
    "histogram_v2": build_histogram_v2,
    "mc2_dispatch": _mc2_builder(
        builder="mc2_dispatch", upstream_abi="aclnnMoeDistributeDispatchV2",
        candidates=("npu_moe_distribute_dispatch_v2", "npu_moe_distribute_dispatch", "mc2_dispatch")),
    "mc2_combine": _mc2_builder(
        builder="mc2_combine", upstream_abi="aclnnMoeDistributeCombineV2",
        candidates=("npu_moe_distribute_combine_v2", "npu_moe_distribute_combine", "mc2_combine")),
    "mc2_dispatch_v3": _mc2_builder(
        builder="mc2_dispatch_v3", upstream_abi="aclnnMoeDistributeDispatchV3",
        candidates=("npu_moe_distribute_dispatch_v3", "mc2_dispatch_v3")),
    "mc2_combine_v3": _mc2_builder(
        builder="mc2_combine_v3", upstream_abi="aclnnMoeDistributeCombineV3",
        candidates=("npu_moe_distribute_combine_v3", "mc2_combine_v3")),
    "megamoe_fused_mc2": _mc2_builder(
        builder="megamoe_fused_mc2", upstream_abi="aclnnMegaMoe",
        candidates=("npu_megamoe", "megamoe_fused_mc2")),
    "moe_ffn": build_moe_ffn,
    "matmul_reduce_scatter": _matmul_collective_builder(
        builder="matmul_reduce_scatter", upstream_abi="aclnnMatmulReduceScatter",
        candidates=("npu_mm_reduce_scatter_base", "matmul_reduce_scatter")),
    "all_gather_matmul": _matmul_collective_builder(
        builder="all_gather_matmul", upstream_abi="aclnnAllGatherMatmul",
        candidates=("npu_all_gather_base_mm", "all_gather_matmul")),
    "quantized_all_reduce": build_quantized_all_reduce,
    "p2p_send_recv": build_p2p_send_recv,
    "send_recv": build_send_recv,
    "muls_add": build_muls_add,
    **{
        alias: (lambda t, c, ctx, _k=kind: _bind_collective(t, c, ctx, _k))
        for alias, kind in COLLECTIVE_ALIASES.items()
    },
}

__all__ = ["COLLECTIVE_ALIASES", "COLLECTIVE_OPS", "MOE_COMM_BUILDERS", "_bind_collective"]


def build_groupwise_w4a8_quant_matmul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    """Build packed W4 weights and K-group scales for the native A8W4 ABI."""
    from .l0_presets import evaluate_hardware_guards

    shape, device = shape_of(case), device_of(context)
    m, k, n = (dim_int(shape, axis) for axis in ("m", "k", "n"))
    group = case.get("group_size")
    arch = str(context["soc_arch"]).strip().upper()
    guards = evaluate_hardware_guards(arch, "w4a8_quant_matmul")
    pack_width = int(OP_CFG["int4_pack_int32_divisor"])
    a5 = arch == "A5"
    allowed_layouts = ("ND", "FRACTAL_NZ") if a5 else ("FRACTAL_NZ",)
    if (type(group) is not int or group <= 0 or k % group or n % pack_width
            or any(group != guard.required_value for guard in guards)
            or case["layout"] not in allowed_layouts):
        raise ProfilerUsageError("invalid groupwise W4A8 geometry, layout or group_size")
    out = resolve_case_dtype(torch, {"dtype": case["output_dtype"]})
    x = torch.ones((m, k), dtype=torch.int8, device=device)
    packed_one = int("1" * pack_width, 16)
    if a5:
        # CANN 9.3 aclnnQuantMatmulV5 rejects A8W4Int on Ascend 950 (EZ9903); A5 executes
        # per-group S8S4 (groupSize=256) via single-group npu_grouped_matmul with ND int32 weights.
        gmm = require_kernel(
            torch, case, context, ("npu_grouped_matmul",),
            builder="quant_matmul", upstream_abi="aclnnGroupedMatmul",
        )
        weight = torch.full((1, k, n // pack_width), packed_one, dtype=torch.int32, device=device)
        weight_scale = (
            torch.ones((1, k // group, n), dtype=torch.float32, device=device)
            .view(torch.int32)
            .to(torch.int64)
        )
        bias = torch.zeros((1, n), dtype=torch.float32, device=device)
        token_scale = torch.ones((m,), dtype=torch.float32, device=device)
        group_list = torch.tensor([m], dtype=torch.int64, device=device)
        return lambda: gmm(
            x=[x], weight=[weight], scale=[weight_scale], bias=[bias],
            per_token_scale=[token_scale], group_list=group_list,
            group_list_type=1, group_type=0, split_item=2, output_dtype=out,
        )[0]
    op = require_kernel(
        torch, case, context, ("npu_quant_matmul",),
        builder="quant_matmul", upstream_abi="aclnnQuantMatmulV5",
    )
    scale_pack = require_kernel(
        torch, case, context, ("npu_trans_quant_param",),
        builder="quant_matmul", upstream_abi="aclnnTransQuantParam",
    )
    packed = torch.full((k, n // pack_width), packed_one, dtype=torch.int32, device=device)
    weight = cast_weight_nz(
        torch, packed, context, case=case, builder="quant_matmul", required=True,
    )
    weight_scale = scale_pack(torch.ones((k // group, n), dtype=torch.float32, device=device))
    token_scale = torch.ones((m, 1), dtype=torch.float32, device=device)
    return lambda: op(
        x, weight, weight_scale, pertoken_scale=token_scale,
        group_sizes=[0, 0, group], output_dtype=out,
    )
