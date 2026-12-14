# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused normalization, activation and dynamic-quantization bench builders.

[Role]
  Implement the 20 canonical norm, activation and activation-quantization
  builders with per-repeat multi-slot cold-ring rotation across inputs,
  weights and outputs.

[Invariants]
  * Zero unfused PyTorch composite fallbacks (no ``pow/mean/rsqrt`` or
    ``F.silu(a) * b`` emulation); missing kernels raise
    ``BenchUnmodeledOperatorError`` carrying ``mindie-unmodeled-structure-hint/1``.
  * Cold-ring execution rotates ``slot = repeat_idx % num_slots`` inside the
    timed callable and retains ``num_slots - 1`` live outputs so
    ``NPUCachingAllocator`` cannot recycle L2-hot output buffers.

[Timeouts & Locks]
  Pure setup outside the timed window; no locks or threads.

[Side-Effect Policy]
  Allocates tensors only on the caller-provided ``torch`` handle.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mindie_agent.contracts.matrix import UNIT_OFFSET_RMS_NORM_BINDING
from mindie_agent.profiler.sources.events import ProfilerUsageError

from .operators_common import (
    BFLOAT16,
    FLOAT32,
    INT8,
    INT32,
    OP_CFG,
    UINT8,
    cold_ring_slot_count,
    device_of,
    dim_int,
    dims_2d,
    element_bytes,
    ensure_vllm_ascend_custom_ops,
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
    resolved_kernel_name,
    shape_of,
    slice_ring_tensors,
    upstream_2d_input,
    upstream_inputs,
    view_upstream_operand,
    wrap_ring_step,
    zeros,
)


def _upstream_nd_input(
    context: Mapping[str, Any],
    fallback: Any,
    target: tuple[int, ...],
    *,
    dtype: Any = None,
    error: str,
) -> Any:
    if len(target) == 2:
        return upstream_2d_input(context, fallback, (target[0], target[1]), dtype=dtype, error=error)
    inputs = upstream_inputs(context)
    if not inputs:
        return fallback
    if len(inputs) != 1:
        raise ProfilerUsageError(error)
    total_elems = math.prod(target)
    total_rows = math.prod(target[:-1])
    last_dim = target[-1]
    return view_upstream_operand(
        inputs[0],
        target,
        compatible=lambda dims: dims == (total_elems,) or (
            len(dims) > 1 and dims[-1] == last_dim and math.prod(dims[:-1]) == total_rows
        ) or (len(dims) == 2 and dims[0] == target[0] and dims[1] == math.prod(target[1:])),
        error=error,
        dtype=dtype,
    )


def _norm_builder(
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
    add: bool = False,
    quant: bool = False,
    gated: bool = False,
    l2: bool = False,
    extra_modules: Sequence[str] = (),
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        dynamic_add = None
        resolved_add = None
        if builder == "add_rms_norm_quant":
            for candidate in candidates:
                found = resolve_op(
                    torch, candidate, context=context, allow_torch_attr=False
                )
                if callable(found):
                    if "dynamic" in candidate:
                        dynamic_add = found
                        resolved_add = candidate
                    break
        effective_candidates = candidates
        effective_modules = extra_modules
        soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
        if builder == "rms_norm_quant":
            if soc_arch == "A5":
                if case.get("op") == "npu_rms_norm_quant":
                    effective_candidates = ("npu_rms_norm_quant",)
                else:
                    # The legacy _C_ascend binding passes the older, multi-output
                    # argument list to ACLNN. cann_ops_nn allocates y and scale
                    # for the A5 single-output quantization ABI.
                    effective_candidates = ("rms_norm_dynamic_quant",)
                    effective_modules = ("cann_ops_nn",)
            else:
                ensure_vllm_ascend_custom_ops(torch, context)
        op = dynamic_add if callable(dynamic_add) else require_kernel(
            torch,
            case,
            context,
            effective_candidates,
            builder=builder,
            upstream_abi=upstream_abi,
            extra_modules=effective_modules,
        )
        resolved = next((
            name for name in effective_candidates
            if resolve_op(
                torch, name, context=context, extra_modules=effective_modules, allow_torch_attr=False
            ) is op
        ), str(getattr(op, "__name__", "") or ""))
        dynamic = "dynamic" in resolved or "dynamic" in str(getattr(op, "__name__", "") or "")
        vllm_gated = gated and resolved == "rms_norm_gated" and (
            str(getattr(op, "__module__", "")).startswith("vllm_ascend")
            or (
                resolve_op(torch, "rms_norm_gated", context=context, extra_modules=(), allow_torch_attr=False) is not op
                and resolve_op(
                    torch, "rms_norm_gated", context=context,
                    extra_modules=("vllm_ascend.ops.triton.kda.kda", "vllm_ascend.ops.triton.kda"),
                    allow_torch_attr=False,
                ) is op
            )
        )
        device = device_of(context)
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
        last_dim = tensor_dims[-1]
        total_rows = math.prod(tensor_dims[:-1])
        total_elems = total_rows * last_dim
        record_actual_shape(context, **actual_meta)
        eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
        dtype = resolve_case_dtype(torch, case)
        eb = element_bytes(require_declared_dtype(case))
        io_tensors = int(OP_CFG["binary_io_tensor_count"]) if (add or gated) else 2
        slots = cold_ring_slot_count(case, context, total_elems * eb * io_tensors)
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )
        w_ring = slice_ring_tensors(
            torch,
            context,
            num_slots=slots,
            dims=(last_dim,),
            dtype=dtype,
            dtype_name=require_declared_dtype(case),
            device=device,
            fill_ones=True,
        )
        aux_ring = (
            slice_ring_tensors(
                torch,
                context,
                num_slots=slots,
                dims=tensor_dims,
                dtype=dtype,
                dtype_name=require_declared_dtype(case),
                device=device,
            )
            if (add or gated)
            else []
        )

        def compatible(shape: tuple[int, ...]) -> bool:
            if shape == (total_elems,):
                return True
            if len(shape) > 1 and shape[-1] == last_dim and math.prod(shape[:-1]) == total_rows:
                return True
            return (
                len(tensor_dims) > 2
                and len(shape) == 2
                and shape[0] == tensor_dims[0]
                and shape[1] == math.prod(tensor_dims[1:])
            )

        def norm_operand(output: Any) -> Any:
            return view_upstream_operand(
                output, tensor_dims, compatible=compatible, error="bench_norm_input_shape_mismatch"
            )

        def norm_input(slot: int) -> Any:
            inputs = upstream_inputs(context)
            if len(inputs) > 1:
                raise ProfilerUsageError("bench_norm_input_count_mismatch")
            return norm_operand(inputs[0]) if inputs else x_ring[slot]

        def norm_inputs(slot: int) -> tuple[Any, Any]:
            inputs = upstream_inputs(context)
            if len(inputs) > 2:
                raise ProfilerUsageError("bench_norm_input_count_mismatch")
            return (
                norm_operand(inputs[0]) if inputs else x_ring[slot],
                norm_operand(inputs[1]) if len(inputs) == 2 else aux_ring[slot],
            )

        def gated_step(slot: int) -> Any:
            x, z = norm_inputs(slot)
            if vllm_gated:
                if len(tensor_dims) == 2:
                    viewer_x = getattr(x, "view", None)
                    viewer_z = getattr(z, "view", None)
                    x3 = viewer_x(tensor_dims[0], 1, last_dim) if callable(viewer_x) else x
                    z3 = viewer_z(tensor_dims[0], 1, last_dim) if callable(viewer_z) else z
                    return op(x3, z3, w_ring[slot], None, activation="swish", eps=eps)
                return op(x, z, w_ring[slot], None, activation="swish", eps=eps)
            return op(x, w_ring[slot], z=z, eps=eps)

        if l2:
            return wrap_ring_step(slots, lambda s: op(norm_input(s), eps=eps), retain_outputs=True)
        if gated:
            return wrap_ring_step(slots, gated_step, retain_outputs=True)
        if add and quant:
            if callable(dynamic_add):
                options: dict[str, Any] = {"epsilon": eps}
                if soc_arch == "A5" and resolved_add == "npu_add_rms_norm_dynamic_quant":
                    options["output_mask"] = [True, False]
                return wrap_ring_step(
                    slots,
                    lambda s: op(*norm_inputs(s), w_ring[s], **options),
                    retain_outputs=True,
                )
            scales1 = ones(torch, last_dim, dtype=getattr(torch, FLOAT32, dtype), device=device)
            zero_points1 = zeros(torch, last_dim, dtype=getattr(torch, INT32, dtype), device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(*norm_inputs(s), w_ring[s], scales1, zero_points1, epsilon=eps),
                retain_outputs=True,
            )
        if add:
            return wrap_ring_step(
                slots, lambda s: op(*norm_inputs(s), w_ring[s], eps), retain_outputs=True
            )
        if quant:
            if dynamic:
                return wrap_ring_step(
                    slots,
                    lambda s: op(norm_input(s), w_ring[s], epsilon=eps),
                    retain_outputs=True,
                )
            beta = zeros(torch, last_dim, dtype=dtype, device=device)
            scale_dt = getattr(torch, FLOAT32, dtype) if soc_arch == "A5" else dtype
            scale = ones(torch, 1, dtype=scale_dt, device=device)
            offset_dt = getattr(torch, INT32 if soc_arch == "A5" else INT8, dtype)
            offset = zeros(torch, 1, dtype=offset_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(norm_input(s), w_ring[s], beta, scale, offset, epsilon=eps),
                retain_outputs=True,
            )
        return wrap_ring_step(
            slots, lambda slot: op(norm_input(slot), w_ring[slot], eps), retain_outputs=True,
            operands=lambda slot: {"input": norm_input(slot), "weight": w_ring[slot]},
        )

    return build


def build_layer_norm(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="layer_norm", upstream_abi="aclnnLayerNorm")
    fn_mod = getattr(getattr(torch, "nn", None), "functional", None)
    fn_ln = getattr(fn_mod, "layer_norm", None) if fn_mod is not None else None
    op = (
        resolve_op(torch, "layer_norm", context=context, allow_torch_attr=True)
        or fn_ln
        or resolve_op(torch, "npu_layer_norm_eval", context=context, allow_torch_attr=False)
    )
    if not callable(op):
        require_kernel(
            torch,
            case,
            context,
            ("layer_norm", "npu_layer_norm_eval"),
            builder="layer_norm",
            upstream_abi="aclnnLayerNorm",
        )
    device = device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    last_dim = tensor_dims[-1]
    total_elems = math.prod(tensor_dims)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(context, dtype=dtype_name, **actual_meta)
    eps = float(case.get("epsilon", OP_CFG["rms_norm_epsilon"]))
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(case, context, total_elems * eb * 2)
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    w_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(last_dim,), dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device, fill_ones=True,
    )
    return wrap_ring_step(
        slots, lambda s: op(x_ring[s], (last_dim,), w_ring[s], None, eps), retain_outputs=True
    )


def _gated_act_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str]
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        op = require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        device = device_of(context)
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
        in_dims = (*tensor_dims[:-1], tensor_dims[-1] * 2)
        total_elems = math.prod(tensor_dims)
        dtype = resolve_case_dtype(torch, case)
        dtype_name = require_declared_dtype(case)
        record_actual_shape(
            context, dtype=dtype_name, **{**actual_meta, "actual_executed_shape": list(in_dims)}
        )
        eb = element_bytes(dtype_name)
        slots = cold_ring_slot_count(
            case, context, total_elems * eb * int(OP_CFG["binary_io_tensor_count"])
        )
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=in_dims, dtype=dtype,
            dtype_name=dtype_name, device=device,
        )
        return wrap_ring_step(slots, lambda s: op(_upstream_nd_input(
            context, x_ring[s], in_dims, dtype=dtype, error="bench_swiglu_input_mismatch",
        )), retain_outputs=True)

    return build


def _unary_act_builder(
    *,
    builder: str,
    upstream_abi: str,
    candidates: Sequence[str],
    allow_aten: str | None = None,
    pass_dim: bool = False,
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        require_npu_surface(torch, case, context, builder=builder, upstream_abi=upstream_abi)
        op = None
        for cand in candidates:
            op = resolve_op(torch, cand, context=context, allow_torch_attr=False)
            if callable(op):
                break
        if op is None and allow_aten is not None:
            fn_mod = getattr(getattr(torch, "nn", None), "functional", None)
            op = resolve_op(torch, allow_aten, context=context, allow_torch_attr=True) or (
                getattr(fn_mod, allow_aten, None) if fn_mod is not None else None
            )
        if not callable(op):
            op = require_kernel(
                torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
            )
        device = device_of(context)
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
        total_elems = math.prod(tensor_dims)
        dtype_name = require_declared_dtype(case)
        record_actual_shape(context, dtype=dtype_name, **actual_meta)
        dtype = resolve_case_dtype(torch, case)
        eb = element_bytes(dtype_name)
        slots = cold_ring_slot_count(case, context, total_elems * eb * 2)
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=tensor_dims, dtype=dtype,
            dtype_name=require_declared_dtype(case), device=device,
        )
        if pass_dim:
            return wrap_ring_step(slots, lambda s: op(x_ring[s], -1), retain_outputs=True)
        return wrap_ring_step(slots, lambda s: op(x_ring[s]), retain_outputs=True)

    return build


def _quant_act_builder(
    *, builder: str, upstream_abi: str, candidates: Sequence[str], dequant: bool, dual: bool
) -> Callable[[Any, Mapping[str, Any], Mapping[str, Any]], Callable[[], Any]]:
    def build(torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], Any]:
        raw_dt = require_declared_dtype(case).lower()
        is_dyn_quant = (not dequant) and (not dual) and builder == "dynamic_quant"
        is_mxfp4 = is_dyn_quant and raw_dt == "mxfp4"
        is_mxfp8 = is_dyn_quant and raw_dt == "mxfp8"
        is_fp8 = is_dyn_quant and raw_dt in {"fp8", "fp8_e4m3", "float8_e4m3fn", "fp8_e5m2", "float8_e5m2"}
        is_hif8 = is_dyn_quant and raw_dt in {"hif8", "hifloat8"}
        is_quant_target = is_dyn_quant and (is_mxfp4 or is_mxfp8 or is_fp8 or is_hif8 or raw_dt == INT8)
        mx_op = (
            resolve_op(torch, "npu_dynamic_mx_quant", context=context, allow_torch_attr=False)
            if (is_mxfp4 or is_mxfp8) else None
        )
        if (is_mxfp4 or is_mxfp8) and not callable(mx_op):
            raise_unmodeled(
                case, builder=builder, upstream_abi="aclnnDynamicMxQuant",
                reason="missing_kernel:npu_dynamic_mx_quant",
                candidates=("npu_dynamic_mx_quant",), context=context,
            )
        op = mx_op if callable(mx_op) else require_kernel(
            torch, case, context, candidates, builder=builder, upstream_abi=upstream_abi
        )
        dst_dt: Any = None
        if callable(mx_op):
            mx_attr = "float4_e2m1fn_x2" if is_mxfp4 else "float8_e4m3fn"
            dst_dt = resolve_npu_dtype(torch, context, mx_attr)
            if dst_dt is None:
                raise_unmodeled(
                    case, builder=builder, upstream_abi="aclnnDynamicMxQuant",
                    reason=f"missing_native_dtype:{mx_attr}",
                    candidates=("npu_dynamic_mx_quant",), context=context,
                )
        elif is_fp8:
            fp8_attr = "float8_e5m2" if raw_dt in {"fp8_e5m2", "float8_e5m2"} else "float8_e4m3fn"
            dst_dt = resolve_npu_dtype(torch, context, fp8_attr, fallback_attr=fp8_attr)
            if dst_dt is None:
                raise_unmodeled(
                    case, builder=builder, upstream_abi=upstream_abi,
                    reason=f"missing_native_dtype:{fp8_attr}",
                    candidates=candidates, context=context,
                )
        elif is_hif8:
            dst_dt = resolve_npu_dtype(torch, context, "hifloat8")
            if dst_dt is None:
                raise_unmodeled(
                    case, builder=builder, upstream_abi=upstream_abi,
                    reason="missing_native_dtype:hifloat8",
                    candidates=candidates, context=context,
                )
        device = device_of(context)
        tensor_dims, actual_meta = resolve_nd_shape(case, context)
        last_dim = tensor_dims[-1]
        cols = last_dim * 2 if dual else last_dim
        in_dims = (*tensor_dims[:-1], cols)
        rows = math.prod(tensor_dims[:-1])
        soc_arch = str(context.get("soc_arch") or context.get("arch") or "").strip().upper()
        native_dequant_swiglu = dequant and builder == "dequant_swiglu_quant" and soc_arch == "A5"
        native_dequant_situ = dequant and builder == "dequant_situ_quant"
        float_inputs = {"bf16", BFLOAT16, "fp16", "float16", "fp32", FLOAT32}
        if dequant and raw_dt in {INT32, INT8, "bf16", BFLOAT16}:
            # The fused dequant kernel reads INT32 accumulators. Some cases label
            # the INT8 result or the BF16 benchmark family in the dtype field.
            in_name = INT32
        elif is_quant_target:
            # Dynamic-quant cases can declare the destination format as dtype.
            dtypes = case.get("dtypes") or {}
            declared = case.get("input_dtype") or shape_of(case).get("input_dtype") or dtypes.get("input")
            if declared is None:
                in_name = BFLOAT16
            else:
                in_name = str(declared).strip().lower()
                if in_name not in float_inputs:
                    raise ProfilerUsageError(f"bench_quant_activation_dtype_unsupported: {builder}: {in_name}")
        elif not dequant and raw_dt in float_inputs:
            in_name = raw_dt
        else:
            raise ProfilerUsageError(f"bench_quant_activation_dtype_unsupported: {builder}: {raw_dt}")
        record_actual_shape(
            context,
            dtype=raw_dt,
            input_dtype=in_name,
            **{**actual_meta, "actual_executed_shape": list(in_dims)},
        )
        in_dtype = resolve_case_dtype(torch, {"dtype": in_name})
        slots = cold_ring_slot_count(case, context, math.prod(in_dims) * element_bytes(in_name) * 2)
        x_ring = slice_ring_tensors(
            torch, context, num_slots=slots, dims=in_dims, dtype=in_dtype,
            dtype_name=in_name, device=device,
        )
        if native_dequant_swiglu:
            fp32_dt = resolve_case_dtype(torch, {"dtype": FLOAT32})
            int8_dt = resolve_case_dtype(torch, {"dtype": INT8})
            w_scale = ones(torch, cols, dtype=fp32_dt, device=device)
            a_scale = ones(torch, rows, 1, dtype=fp32_dt, device=device)
            q_scale = ones(torch, 1, last_dim, dtype=fp32_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s].reshape(rows, cols) if len(in_dims) > 2 else x_ring[s],
                    weight_scale=w_scale, activation_scale=a_scale,
                    quant_scale=q_scale, activate_left=True,
                    # CANN 9.3 accepts an offset only in static quantization.
                    quant_mode=1, dst_type=int8_dt,
                ),
                retain_outputs=True,
            )
        if native_dequant_situ:
            fp32_dt = resolve_case_dtype(torch, {"dtype": FLOAT32})
            w_scale = ones(torch, cols, dtype=fp32_dt, device=device)
            a_scale = ones(torch, rows, dtype=fp32_dt, device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s].reshape(rows, cols) if len(in_dims) > 2 else x_ring[s],
                    weight_scale=w_scale, activation_scale=a_scale,
                    activate_left=True, quant_mode="dynamic",
                ),
                retain_outputs=True,
            )
        if dequant:
            w_scale = ones(torch, cols, dtype=getattr(torch, FLOAT32, None), device=device)
            a_scale = ones(torch, *tensor_dims[:-1], dtype=getattr(torch, FLOAT32, None), device=device)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s], weight_scale=w_scale, activation_scale=a_scale, activate_left=True
                ),
                retain_outputs=True,
            )
        if callable(mx_op):
            if is_mxfp4:
                return wrap_ring_step(
                    slots,
                    lambda s: mx_op(x_ring[s], dst_type=dst_dt, round_mode="round"),
                    retain_outputs=True,
                )
            return wrap_ring_step(
                slots,
                lambda s: mx_op(x_ring[s], dst_type=dst_dt),
                retain_outputs=True,
            )
        if is_fp8 or is_hif8:
            return wrap_ring_step(
                slots, lambda s: op(x_ring[s], dst_type=dst_dt), retain_outputs=True,
            )
        if builder == "swiglu_dynamic_quant":
            smooth_scales = ones(
                torch, last_dim, dtype=getattr(torch, FLOAT32, in_dtype), device=device
            )
            int8_dt = getattr(torch, INT8, None)
            return wrap_ring_step(
                slots,
                lambda s: op(
                    x_ring[s], smooth_scales=smooth_scales, quant_mode=1, dst_type=int8_dt
                ),
                retain_outputs=True,
            )
        return wrap_ring_step(slots, lambda s: op(x_ring[s]), retain_outputs=True)

    return build


def build_situ_activation(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    candidates = (
        ("npu_situ", "situ", "situ_mx_quant")
        if soc_arch == "A5"
        else ("npu_situ", "situ", "dequant_situ_quant")
    )
    upstream_abi = "aclnnSitu" if soc_arch == "A5" else "aclnnDequantSituQuant"
    op = require_kernel(
        torch, case, context, candidates, builder="situ_activation", upstream_abi=upstream_abi
    )
    resolved = resolved_kernel_name(torch, op, candidates, context)
    device = device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    in_dims = (*tensor_dims[:-1], tensor_dims[-1] * 2)
    dtype = resolve_case_dtype(torch, case)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(
        context, dtype=dtype_name, **{**actual_meta, "actual_executed_shape": list(in_dims)}
    )
    eb = element_bytes(dtype_name)
    slots = cold_ring_slot_count(
        case, context, math.prod(tensor_dims) * eb * int(OP_CFG["binary_io_tensor_count"])
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=in_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )

    def _input(slot: int) -> Any:
        return _upstream_nd_input(
            context, x_ring[slot], in_dims, dtype=dtype,
            error="bench_situ_input_mismatch",
        )

    if resolved == "situ_mx_quant":
        return wrap_ring_step(
            slots, lambda s: op(_input(s), activate_left=True), retain_outputs=True
        )
    if resolved == "dequant_situ_quant":
        return wrap_ring_step(
            slots,
            lambda s: op(_input(s), activate_left=True, quant_mode="dynamic"),
            retain_outputs=True,
        )
    return wrap_ring_step(slots, lambda s: op(_input(s)), retain_outputs=True)


def build_silu_mul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="silu_mul", upstream_abi="aclnnSilu")
    fused = resolve_op(
        torch, "npu_swiglu", context=context, allow_torch_attr=False
    ) or resolve_op(torch, "npu_silu", context=context, allow_torch_attr=False)
    fn_mod = getattr(getattr(torch, "nn", None), "functional", None)
    silu_fn = fused or (getattr(fn_mod, "silu", None) if fn_mod is not None else None)
    if not callable(silu_fn):
        silu_fn = require_kernel(
            torch, case, context, ("npu_silu", "silu"), builder="silu_mul", upstream_abi="aclnnSilu"
        )
    shape, device = shape_of(case), device_of(context)
    tensor_dims, actual_meta = resolve_nd_shape(case, context)
    cols = tensor_dims[-1] * 2 if (fused is not None and shape.get("gated")) else tensor_dims[-1]
    in_dims = (*tensor_dims[:-1], cols)
    dtype_name = require_declared_dtype(case)
    record_actual_shape(
        context, dtype=dtype_name, **{**actual_meta, "actual_executed_shape": list(in_dims)}
    )
    dtype = resolve_case_dtype(torch, case)
    slots = cold_ring_slot_count(
        case, context, math.prod(in_dims) * element_bytes(dtype_name) * 2
    )
    x_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=in_dims, dtype=dtype,
        dtype_name=require_declared_dtype(case), device=device,
    )
    return wrap_ring_step(slots, lambda s: silu_fn(x_ring[s]), retain_outputs=True)


def build_tensor_slice(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    """Execute real CANN Slice (``npu_slice`` / ``slice_copy`` / ``narrow_copy``) across 2D/3D/4D."""
    require_npu_surface(torch, case, context, builder="tensor_slice", upstream_abi="aclnnSliceV2")
    shape, device = shape_of(case), device_of(context)
    out_dims, actual_meta = resolve_nd_shape(case, context)
    out_last = out_dims[-1]
    recipe = str(case.get("recipe") or "").strip().lower()
    raw_offset = shape.get("slice_offset")
    offset = max(0, int(raw_offset)) if raw_offset is not None else (
        out_last if "up_slice" in recipe else 0
    )
    default_src = max(offset + out_last, out_last * 2)
    src_last = max(
        offset + out_last,
        dim_int(shape, "src_width", dim_int(shape, "input_width", default_src)),
    )
    src_dims = (*out_dims[:-1], src_last)
    dtype_name = require_declared_dtype(case)
    dtype = resolve_case_dtype(torch, case)
    eb = element_bytes(dtype_name)
    record_actual_shape(
        context,
        dtype=dtype_name,
        slice_offset=offset,
        source_shape=list(src_dims),
        **{**actual_meta, "actual_executed_shape": list(out_dims)},
    )
    slots = cold_ring_slot_count(case, context, (math.prod(src_dims) + math.prod(out_dims)) * eb)
    src_ring = slice_ring_tensors(
        torch, context, num_slots=slots, dims=src_dims, dtype=dtype,
        dtype_name=dtype_name, device=device,
    )
    last_axis = len(out_dims) - 1
    soc_arch = str((context or {}).get("soc_arch") or (context or {}).get("arch") or "").strip().upper()
    # On Ascend 950 (A5), torch_npu.npu_slice is deprecated aclop-only and fails with ERR00007;
    # dispatch directly to aclnn slice_copy (aclnnSliceV2) on A5.
    is_a5 = soc_arch.startswith("A5") or "950" in soc_arch
    if not is_a5:
        npu_slice_fn = resolve_op(torch, "npu_slice", context=context, allow_torch_attr=False)
        if callable(npu_slice_fn):
            offsets = [0] * last_axis + [offset]
            sizes = list(out_dims)
            return wrap_ring_step(
                slots, lambda s: npu_slice_fn(src_ring[s], offsets, sizes), retain_outputs=True
            )
    slice_copy_fn = resolve_op(torch, "slice_copy", context=context, allow_torch_attr=True)
    if callable(slice_copy_fn):
        end = offset + out_last
        return wrap_ring_step(
            slots, lambda s: slice_copy_fn(src_ring[s], last_axis, offset, end), retain_outputs=True
        )
    narrow_copy_fn = resolve_op(torch, "narrow_copy", context=context, allow_torch_attr=True)
    if callable(narrow_copy_fn):
        return wrap_ring_step(
            slots,
            lambda s: narrow_copy_fn(src_ring[s], last_axis, offset, out_last),
            retain_outputs=True,
        )
    if callable(getattr(src_ring[0], "narrow", None)):
        return wrap_ring_step(
            slots,
            lambda s: src_ring[s].narrow(last_axis, offset, out_last).contiguous(),
            retain_outputs=True,
        )
    op = require_kernel(
        torch, case, context, ("npu_slice", "slice_copy", "narrow_copy"),
        builder="tensor_slice", upstream_abi="aclnnSliceV2",
    )
    return wrap_ring_step(
        slots, lambda s: op(src_ring[s], [0] * last_axis + [offset], list(out_dims)), retain_outputs=True
    )


def build_empty_launch(
    _torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    kernel = str(shape_of(case).get("kernel") or case.get("op") or "")
    launcher = (context.get("empty_launchers") or {}).get(kernel)
    if not callable(launcher):
        raise_unmodeled(
            case, builder="empty_launch", upstream_abi=kernel or "empty_launch",
            reason="empty_launch_unavailable", code=f"bench_empty_launch_unavailable: {kernel}",
        )
    record_actual_shape(context, kernel=kernel)
    return launcher


def build_empty_event_pair(_torch: Any, _case: Mapping[str, Any], context: Mapping[str, Any]) -> Callable[[], None]:
    record_actual_shape(context, events=2)
    return lambda: None


def build_mte2_transfer(
    _torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    direction = str(case.get("op") or "mte2_aic")
    probe = (context.get("native_probes") or {}).get(direction)
    if not callable(probe):
        raise_unmodeled(
            case, builder="mte2_transfer", upstream_abi=direction,
            reason="native_probe_absent",
            code=(
                f"bench_native_probe_absent: {direction} needs an ABI-matched native probe"
            ),
        )
    nbytes = int(shape_of(case).get("bytes") or 0)
    residency = str(case.get("residency") or "dram")
    owners = str(case.get("owners") or "one_owner")
    record_actual_shape(context, bytes=nbytes, residency=residency, owners=owners)
    return lambda: probe(nbytes, residency=residency, owners=owners)


def build_pinned_copy(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="pinned_copy", upstream_abi="aclrtMemcpyAsync")
    shape, device = shape_of(case), device_of(context)
    size = dim_int(shape, "bytes", int(OP_CFG["collective_default_bytes"]))
    u8 = getattr(torch, UINT8, None)
    empty_fn = getattr(torch, "empty", None)
    if callable(empty_fn):
        host = empty_fn(size, dtype=u8, device="cpu", pin_memory=True)
        target = empty_fn(size, dtype=u8, device=device)
    else:
        host = zeros(torch, size, dtype=u8, device="cpu")
        target = zeros(torch, size, dtype=u8, device=device)
    direction = str(case.get("direction") or shape.get("direction") or "h2d")
    record_actual_shape(context, bytes=size, direction=direction)
    if direction == "h2d":
        return lambda: target.copy_(host, non_blocking=True)
    return lambda: host.copy_(target, non_blocking=True)


def build_noop_probe(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="noop_probe", upstream_abi="aclnnInplaceFillScalar")
    record_actual_shape(context, elements=1, bytes=int(OP_CFG["float32_element_bytes"]))
    buf = zeros(torch, 1, dtype=getattr(torch, FLOAT32, None), device=device_of(context))
    if callable(getattr(buf, "fill_", None)):
        return lambda: buf.fill_(0.0)
    return lambda: torch.add(buf, buf, out=buf)


def build_stream_read_probe(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any]
) -> Callable[[], Any]:
    require_npu_surface(torch, case, context, builder="stream_read_probe", upstream_abi="aclnnInplaceCopy")
    shape, device = shape_of(case), device_of(context)
    nbytes = max(
        int(OP_CFG["cacheline_bytes"]),
        dim_int(shape, "bytes", int(OP_CFG["collective_default_bytes"])),
    )
    record_actual_shape(context, bytes=nbytes, nbytes=nbytes)
    u8 = getattr(torch, UINT8, None)
    slots = cold_ring_slot_count(case, context, nbytes * 2)
    src = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(nbytes,), dtype=u8, dtype_name=UINT8, device=device
    )
    dst = slice_ring_tensors(
        torch, context, num_slots=slots, dims=(nbytes,), dtype=u8, dtype_name=UINT8, device=device
    )
    return wrap_ring_step(slots, lambda s: dst[s].copy_(src[s]))


NORM_QUANT_BUILDERS: dict[str, Callable[..., Callable[[], Any]]] = {
    "empty_event_pair": build_empty_event_pair,
    "empty_launch": build_empty_launch,
    "mte2_transfer": build_mte2_transfer,
    "pinned_copy": build_pinned_copy,
    "noop_probe": build_noop_probe,
    "stream_read_probe": build_stream_read_probe,
    "rms_norm": _norm_builder(
        builder="rms_norm", upstream_abi="aclnnRmsNorm", candidates=("npu_rms_norm",)
    ),
    "add_rms_norm": _norm_builder(
        builder="add_rms_norm", upstream_abi="aclnnAddRmsNorm",
        candidates=("npu_add_rms_norm",), add=True,
    ),
    UNIT_OFFSET_RMS_NORM_BINDING[0]: _norm_builder(
        builder=UNIT_OFFSET_RMS_NORM_BINDING[0], upstream_abi=UNIT_OFFSET_RMS_NORM_BINDING[1],
        candidates=("npu_gemma_rms_norm", "gemma_rms_norm"),
    ),
    "layer_norm": build_layer_norm,
    "rms_norm_quant": _norm_builder(
        builder="rms_norm_quant", upstream_abi="aclnnRmsNormDynamicQuant",
        candidates=("npu_rms_norm_dynamic_quant", "npu_rms_norm_quant", "rms_norm_dynamic_quant"),
        quant=True,
    ),
    "add_rms_norm_quant": _norm_builder(
        builder="add_rms_norm_quant", upstream_abi="aclnnAddRmsNormDynamicQuantV2",
        candidates=(
            "npu_add_rms_norm_dynamic_quant",
            "add_rms_norm_dynamic_quant",
            "npu_add_rms_norm_quant",
        ),
        add=True, quant=True,
    ),
    "rms_norm_gated": _norm_builder(
        builder="rms_norm_gated", upstream_abi="_layer_norm_fwd_1pass_kernel_npu",
        candidates=("npu_rms_norm_gated", "rmsnorm_fn", "rms_norm_gated"),
        gated=True,
        extra_modules=("vllm_ascend.ops.triton.kda.kda", "vllm_ascend.ops.triton.kda", "fla.modules.layernorm_gated"),
    ),
    "l2_norm": _norm_builder(
        builder="l2_norm", upstream_abi="l2norm_fwd_kernel2",
        candidates=("npu_l2_norm", "l2norm_fwd", "l2_norm"),
        l2=True,
        extra_modules=(
            "vllm_ascend.ops.triton.fla.l2norm",
            "vllm.third_party.flash_linear_attention.ops.l2norm",
            "fla.modules.l2norm",
        ),
    ),
    "dynamic_quant": _quant_act_builder(
        builder="dynamic_quant", upstream_abi="aclnnDynamicQuantV2",
        candidates=("npu_dynamic_quant", "dynamic_quant"), dequant=False, dual=False,
    ),
    "swiglu": _gated_act_builder(
        builder="swiglu", upstream_abi="aclnnSwiGlu", candidates=("npu_swiglu",)
    ),
    "swiglu_oai": _gated_act_builder(
        builder="swiglu_oai", upstream_abi="aclnnSwiGluOai",
        candidates=("npu_clipped_swiglu", "npu_swiglu_oai", "swiglu_oai"),
    ),
    "swiglu_dynamic_quant": _quant_act_builder(
        builder="swiglu_dynamic_quant", upstream_abi="aclnnSwigluQuant",
        candidates=("npu_swiglu_quant", "swiglu_dynamic_quant"), dequant=False, dual=True,
    ),
    "dequant_swiglu_quant": _quant_act_builder(
        builder="dequant_swiglu_quant", upstream_abi="aclnnDequantSwigluQuant",
        candidates=("npu_dequant_swiglu_quant", "dequant_swiglu_quant"), dequant=True, dual=True,
    ),
    "dequant_situ_quant": _quant_act_builder(
        builder="dequant_situ_quant", upstream_abi="aclnnDequantSituQuant",
        candidates=("npu_dequant_situ_quant", "dequant_situ_quant"), dequant=True, dual=True,
    ),
    "situ_activation": build_situ_activation,
    "geglu": _gated_act_builder(
        builder="geglu", upstream_abi="aclnnGeGluV2", candidates=("npu_geglu",)
    ),
    "gelu": _unary_act_builder(
        builder="gelu", upstream_abi="aclnnGelu",
        candidates=("npu_gelu", "npu_fast_gelu", "fast_gelu"), allow_aten="gelu",
    ),
    "silu_mul": build_silu_mul,
    "sigmoid": _unary_act_builder(
        builder="sigmoid", upstream_abi="aclnnSigmoid",
        candidates=("npu_sigmoid",), allow_aten="sigmoid",
    ),
    "softmax": _unary_act_builder(
        builder="softmax", upstream_abi="aclnnSoftmaxV2",
        candidates=("npu_softmax", "softmax"), allow_aten="softmax", pass_dim=True,
    ),
    "tensor_slice": build_tensor_slice,
}

__all__ = ["NORM_QUANT_BUILDERS"]


def build_dynamic_mx_quant(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_dynamic_mx_quant",),
        builder="dynamic_mx_quant", upstream_abi="aclnnDynamicMxQuant",
    )
    if case["output_dtype"] != "mxfp8":
        raise ProfilerUsageError("profiled dynamic MX quant requires explicit mxfp8 output")
    tokens, width = dims_2d(case)
    x = torch.ones((tokens, width), dtype=resolve_case_dtype(torch, case), device=device_of(context))
    dst = resolve_npu_dtype(torch, context, "float8_e4m3fn")
    if dst is None:
        raise ProfilerUsageError("dynamic MX quant requires the native float8_e4m3fn dtype")
    return lambda: op(x, dst_type=dst)


def build_rmsnorm_matmul(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    op = require_kernel(
        torch, case, context, ("npu_rms_norm",),
        builder="rmsnorm_matmul", upstream_abi="aclnnRmsNorm",
    )
    tokens, width = dims_2d(case)
    dtype, device = resolve_case_dtype(torch, case), device_of(context)
    x = torch.ones((tokens, width), dtype=dtype, device=device)
    gamma = torch.ones((width,), dtype=dtype, device=device)
    weight = torch.ones((width, width), dtype=dtype, device=device)

    def enqueue() -> Any:
        normalized, _ = op(x, gamma, epsilon=1e-6)
        return torch.mm(normalized, weight)

    return enqueue
