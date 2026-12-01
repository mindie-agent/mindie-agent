# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared gated activations shared by dense, shared, and routed FFNs.

[Role] Preserve SiTU's clipping and FP32 expression separately from SwiGLU.
[Invariants] Parameters come from model configuration, never profiling shapes.
  Scalar expression counts are analytical work, not native instruction counts.
[Timeouts & Locks] Pure constant-time operator construction; no I/O or locks.
[Side-Effect Policy] Returns operator metadata and appends requested groups.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.prediction.structure_groups import declare_group


SITU_SOURCE = {
    "repository": "vllm", "base_revision": "58d3918e3ea0a544ffedadad2ba84559e9c51d8f",
    "source_state": "clean_at_revision",
    "path": "vllm/model_executor/layers/activation.py", "lines": [155, 184],
    "sha256": "157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3",
    "symbol": "SituAndMul.forward_native",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}
#: A clamped gated activation adds ``min(gate, limit)`` and the two-sided
#: ``clamp(up, -limit, limit)`` before the gate product.  ``swigluoai`` adds the
#: declared ``alpha * g`` scaling and ``(u + beta)`` offset on top of that.
SWIGLU_CLAMP_OPS_PER_ELEMENT = 3
SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT = 1
SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT = 1
SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT = 4
SWIGLU_PRODUCT_OPS_PER_ELEMENT = 2
_SWIGLU_OPS_PER_ELEMENT = 4
_GEGLU_OPS_PER_ELEMENT = 8
_SITU_OPS_PER_ELEMENT = 9
_SITU_UP_CLIP_OPS_PER_ELEMENT = 3
_FP32_BYTES = 4
_FUSED_GATED_HBM_MULTIPLIER = 3.0
_UNFUSED_CLIPPED_SWIGLU_HBM_MULTIPLIER = 9.0
_CLIPPED_GATE_CLAMP_OPS = 1
_CLIPPED_UP_CLAMP_OPS = 2
_CLIPPED_FINAL_MUL_OPS = 1
_SITU_EAGER_CAST_OPS = 1
_SITU_EAGER_SLICE_OPS = 1
_SITU_EAGER_DIV_OPS = 1
_SITU_EAGER_TANH_OPS = 2
_SITU_EAGER_MUL_OPS = 1
_SITU_EAGER_SIGMOID_OPS = 4
_SITU_EAGER_PAIR_TENSORS = 2
STEP5_SWIGLU_CLAMP_LIMIT = 7.0
STEP5_SWIGLU_KIND = "swiglustep"
CLAMPED_SWIGLU_KIND = "swiglu_clamped"
SITU_QUANT_SOURCE = {
    "repository": "vllm-ascend",
    "base_revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "source_state": "added_in_index",
    "path": "csrc/moe/situ_mx_quant/op_host/situ_mx_quant_def.cpp",
    "lines": [20, 64],
    "sha256": "c4c9e30dd13cf759fc036b188360cb022e167ac209eeb5f86a020256e7d07367",
    "symbol": "SituMxQuant",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


def _clamped_activation_ops(alpha: float, beta: float) -> int:
    """Exact scalar expression count of the declared clamped gate product."""
    return (SWIGLU_CLAMP_OPS_PER_ELEMENT
            + (SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT if alpha != 1.0 else 0)
            + SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT
            + (SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT if beta else 0)
            + SWIGLU_PRODUCT_OPS_PER_ELEMENT)


def gated_activation(*, plan, op_id, deps, rows, width, dtype, stage, requests,
                     phase, recipe):
    activation = plan.ffn_activation
    # Ascend AIV upcasts BF16/FP16 gated activations to FP32 (4B/elem) in UB.
    metadata = (
        ("activation_kind", activation),
        ("activation_compute_dtype", "fp32"),
        ("ub_working_bytes_per_elem", _FP32_BYTES),
    )
    if activation == "swigluoai" or (activation == "silu" and plan.swiglu_limit > 0):
        # Clamped gate: min(gate, limit), clamp(up, -limit, limit) and the
        # sigmoid gate.  Plain SiLU keeps alpha=1/beta=0; only ``swigluoai``
        # declares the OAI alpha/beta scalars.
        # The physical family stays the gated SwiGLU vector pipeline; the
        # recipe and metadata carry the exact OAI/clamped expression.
        family = "swiglu"
        alpha = float(plan.swiglu_alpha)
        beta = float(plan.swiglu_beta)
        limit = float(plan.swiglu_limit)
        if limit <= 0:
            raise ModelingError("clamped_ffn_activation_requires_positive_limit")
        if activation == "swigluoai" and not 0.0 < alpha:
            raise ModelingError("swigluoai_requires_positive_alpha")
        per_element = _clamped_activation_ops(alpha, beta)
        if activation == "swigluoai":
            clamped_kind = "swigluoai"
        elif math.isclose(limit, STEP5_SWIGLU_CLAMP_LIMIT):
            clamped_kind = STEP5_SWIGLU_KIND
        else:
            clamped_kind = CLAMPED_SWIGLU_KIND
        recipe = recipe.replace("swiglu", clamped_kind)
        metadata = (
            ("activation_kind", clamped_kind),
            ("activation_fusion_mode", "fused_aclnn_clipped_swiglu"),
            ("hbm_pass_multiplier", _FUSED_GATED_HBM_MULTIPLIER),
            ("activation_compute_dtype", "fp32"),
            ("ub_working_bytes_per_elem", _FP32_BYTES),
            ("vector_sfu_primitive", "P08_vec_sfu"),
            ("vector_launch_ownership", "row_owned"),
            ("activation_limit", limit),
            ("activation_alpha", alpha),
            ("activation_beta", beta),
            ("activation_params", {
                "activation": clamped_kind,
                "limit": limit,
                "alpha": alpha,
                "beta": beta,
            }),
            ("activation_expression",
             "min(gate,limit)*sigmoid(alpha*min(gate,limit))"
             "*(clamp(up,-limit,limit)+beta)"),
            ("vector_count_basis",
             "scalar_expression_ops; clamp_and_sigmoid_counted_once"),
        )
    elif activation == "silu":
        family, per_element = "swiglu", _SWIGLU_OPS_PER_ELEMENT
        metadata += (
            ("activation_fusion_mode", "fused_aclnn_swiglu"),
            ("hbm_pass_multiplier", _FUSED_GATED_HBM_MULTIPLIER),
            ("vector_sfu_primitive", "P08_vec_sfu"),
            ("vector_launch_ownership", "row_owned"),
            ("activation_params", {"activation": activation}),
        )
    elif activation in {"gelu", "geglu", "gelu_tanh", "gelu_pytorch_tanh"}:
        # Tanh-approximated GeGLU: cubic + scale + add + tanh + +1 + 0.5*gate
        # + gate*up.
        family, per_element = "geglu", _GEGLU_OPS_PER_ELEMENT
        metadata += (("activation_params", {"activation": activation}),)
    elif activation == "situ":
        if plan.activation_situ_beta <= 0 or (
                plan.activation_situ_linear_beta is not None
                and plan.activation_situ_linear_beta <= 0):
            raise ModelingError("situ_activation_parameters_must_be_positive")
        family = "situ"
        # Two input casts, output cast, divide/tanh/scale/sigmoid/products;
        # the optional up-branch soft clip adds divide, tanh and multiply.
        per_element = _SITU_OPS_PER_ELEMENT + (
            _SITU_UP_CLIP_OPS_PER_ELEMENT if plan.activation_situ_linear_beta is not None else 0)
        act_params: dict[str, Any] = {
            "activation": "situ",
            "beta": float(plan.activation_situ_beta),
        }
        if plan.activation_situ_linear_beta is not None:
            act_params["linear_beta"] = float(plan.activation_situ_linear_beta)
        metadata += (
            ("activation_beta", plan.activation_situ_beta),
            ("activation_linear_beta", plan.activation_situ_linear_beta),
            ("activation_params", act_params),
            ("activation_expression", "beta*tanh(gate/beta)*sigmoid(gate)*clipped_up"),
            ("vector_count_basis", "scalar_expression_ops; transcendental_counted_once"),
            ("native_source", SITU_SOURCE),
        )
    else:
        raise ModelingError(f"unsupported_gated_ffn_activation:{activation}")
    count = rows * width
    return vector_op(
        op_id=op_id, deps=tuple(deps), stage=stage, layer=plan.index, requests=requests,
        elements=math.ceil(count), ops_per_element=per_element,
        vector_ops_override=per_element * count, dtype=dtype, family=family,
        phase=phase, recipe=recipe.replace("swiglu", family),
        shape=(math.ceil(rows), width), metadata=metadata,
        read_bytes_override=2 * count * dtype_bytes(dtype),
        write_bytes_override=count * dtype_bytes(dtype),
    )


def clipped_swiglu_eager_chain(
    *, plan, op_id, deps, rows, width, dtype, stage, requests, phase, recipe,
):
    """Materialized 4-launch, 3-pass HBM eager chain for unfused ``swigluoai``/clamped SwiGLU.

    Keeps unfused eager ``ClipByValue`` + ``Sigmoid``/``Mul`` + ``Add``/``Mul``
    strictly distinct from fused ``aclnnSwiGlu`` / ``aclnnClippedSwiglu``:
    total HBM traffic is ``9 * rows * width * elem_bytes`` (3x fused ``3 * rows * width * elem_bytes``)
    across 4 kernel launches while conserving exact ``_clamped_activation_ops(alpha, beta)``.
    """
    activation = plan.ffn_activation
    alpha = float(plan.swiglu_alpha)
    beta = float(plan.swiglu_beta)
    limit = float(plan.swiglu_limit)
    if limit <= 0.0:
        raise ModelingError("clamped_ffn_activation_requires_positive_limit")
    if activation == "swigluoai" and not 0.0 < alpha:
        raise ModelingError("swigluoai_requires_positive_alpha")
    if activation == "swigluoai":
        clamped_kind = "swigluoai"
    elif math.isclose(limit, STEP5_SWIGLU_CLAMP_LIMIT):
        clamped_kind = STEP5_SWIGLU_KIND
    else:
        clamped_kind = CLAMPED_SWIGLU_KIND
    count = rows * width
    count_elems = math.ceil(count)
    row_dim = math.ceil(rows)
    elem_b = dtype_bytes(dtype)
    tensor_bytes = count * elem_b
    shared_meta = (
        ("activation_kind", clamped_kind),
        ("activation_fusion_mode", "unfused_clipped_swiglu_eager_chain"),
        ("hbm_pass_multiplier", _UNFUSED_CLIPPED_SWIGLU_HBM_MULTIPLIER),
        ("clipped_swiglu_unfused", True),
        ("activation_compute_dtype", "fp32"),
        ("ub_working_bytes_per_elem", _FP32_BYTES),
        ("activation_limit", limit),
        ("activation_alpha", alpha),
        ("activation_beta", beta),
        ("activation_params", {
            "activation": clamped_kind,
            "limit": limit,
            "alpha": alpha,
            "beta": beta,
        }),
    )
    clamp_gate = vector_op(
        op_id=f"{op_id}.clamp_gate",
        deps=tuple(deps),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=_CLIPPED_GATE_CLAMP_OPS,
        vector_ops_override=_CLIPPED_GATE_CLAMP_OPS * count,
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp_gate",
        shape=(row_dim, width),
        read_bytes_override=tensor_bytes,
        write_bytes_override=tensor_bytes,
        metadata=shared_meta + (
            ("native_kinds", ("ClipByValue",)),
            ("clipped_swiglu_stage", "clamp_gate"),
        ),
    )
    up_ops = _CLIPPED_UP_CLAMP_OPS + (SWIGLU_BETA_OFFSET_OPS_PER_ELEMENT if beta else 0)
    up_kinds = ("ClipByValue", "Add") if beta else ("ClipByValue",)
    clamp_up = vector_op(
        op_id=f"{op_id}.clamp_up",
        deps=tuple(deps),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=up_ops,
        vector_ops_override=up_ops * count,
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp_up",
        shape=(row_dim, width),
        read_bytes_override=tensor_bytes,
        write_bytes_override=tensor_bytes,
        metadata=shared_meta + (
            ("native_kinds", up_kinds),
            ("clipped_swiglu_stage", "clamp_up"),
        ),
    )
    gate_sig_ops = (
        SWIGLU_GATE_SIGMOID_OPS_PER_ELEMENT
        + (SWIGLU_ALPHA_SCALE_OPS_PER_ELEMENT if alpha != 1.0 else 0)
        + _CLIPPED_FINAL_MUL_OPS
    )
    gate_sigmoid = vector_op(
        op_id=f"{op_id}.gate_sigmoid",
        deps=(clamp_gate.op_id,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=gate_sig_ops,
        vector_ops_override=gate_sig_ops * count,
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_sigmoid",
        shape=(row_dim, width),
        read_bytes_override=tensor_bytes,
        write_bytes_override=tensor_bytes,
        metadata=shared_meta + (
            ("vector_sfu_primitive", "P08_vec_sfu"),
            ("vector_launch_ownership", "row_owned"),
            ("native_kinds", ("Mul", "Sigmoid", "Mul") if alpha != 1.0 else ("Sigmoid", "Mul")),
            ("clipped_swiglu_stage", "gate_sigmoid"),
        ),
    )
    prod_mul = vector_op(
        op_id=op_id,
        deps=(gate_sigmoid.op_id, clamp_up.op_id),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=count_elems,
        ops_per_element=_CLIPPED_FINAL_MUL_OPS,
        vector_ops_override=_CLIPPED_FINAL_MUL_OPS * count,
        dtype=dtype,
        family="swiglu",
        phase=phase,
        recipe=recipe.replace("swiglu", clamped_kind),
        shape=(row_dim, width),
        read_bytes_override=2 * tensor_bytes,
        write_bytes_override=tensor_bytes,
        metadata=shared_meta + (
            ("vector_launch_ownership", "row_owned"),
            ("native_kinds", ("Mul",)),
            ("clipped_swiglu_stage", "prod_mul"),
        ),
    )
    return (clamp_gate, clamp_up, gate_sigmoid, prod_mul)


def situ_eager_chain(*, plan, op_id, deps, rows, width, dtype, stage, requests, phase,
                     output_dtype: str | None = None):
    """Unfused PyTorch eager ``SituAndMul.forward_native`` FP32 ``aclnn*`` chain.

    Matches real ``torch_npu`` kernel dispatch (14 kernels with ``linear_beta``
    up-clipping, 11 without for BF16/FP16; 12 / 9 for FP32 where ``.float()``
    and ``.to(x.dtype)`` are no-ops): [Cast(in->f32) ->] Slice(gate) -> RealDiv
    -> Tanh -> Muls -> Slice(gate) -> Sigmoid -> Mul -> Slice(up) -> [RealDiv
    -> Tanh -> Muls] -> Mul [-> Cast(f32->out)].
    """
    if plan.activation_situ_beta <= 0 or (
            plan.activation_situ_linear_beta is not None
            and plan.activation_situ_linear_beta <= 0):
        raise ModelingError("situ_activation_parameters_must_be_positive")
    out_dtype = dtype if output_dtype is None else output_dtype
    in_is_fp32 = str(dtype).strip().lower() in {"fp32", "float32"}
    out_is_fp32 = str(out_dtype).strip().lower() in {"fp32", "float32"}
    count = rows * width
    count_elems = math.ceil(count)
    pair_elems = math.ceil(_SITU_EAGER_PAIR_TENSORS * count)
    row_dim = math.ceil(rows)
    act_bytes = dtype_bytes(dtype)
    out_bytes = dtype_bytes(out_dtype)
    fp32_half = count * _FP32_BYTES
    fp32_pair = _SITU_EAGER_PAIR_TENSORS * fp32_half
    act_pair = _SITU_EAGER_PAIR_TENSORS * count * act_bytes
    out_half = count * out_bytes
    act_params: dict[str, Any] = {
        "activation": "situ",
        "beta": float(plan.activation_situ_beta),
    }
    if plan.activation_situ_linear_beta is not None:
        act_params["linear_beta"] = float(plan.activation_situ_linear_beta)
    base_meta = (
        ("activation_kind", "situ"),
        ("activation_beta", plan.activation_situ_beta),
        ("activation_linear_beta", plan.activation_situ_linear_beta),
        ("activation_params", act_params),
        ("activation_compute_dtype", "fp32"),
        ("ub_working_bytes_per_elem", _FP32_BYTES),
        ("native_source", SITU_SOURCE),
    )

    def _emit(suffix, step_deps, *, family, recipe, elems, work_elems, ops_per_elem, step_dtype,
              read_bytes, write_bytes, shape, native_kind):
        return vector_op(
            op_id=f"{op_id}.{suffix}" if suffix else op_id,
            deps=tuple(step_deps), stage=stage, layer=plan.index, requests=requests,
            elements=elems, ops_per_element=ops_per_elem,
            vector_ops_override=ops_per_elem * work_elems, dtype=step_dtype,
            family=family, phase=phase, recipe=recipe, shape=shape,
            read_bytes_override=read_bytes, write_bytes_override=write_bytes,
            metadata=base_meta + (("native_kind", native_kind),),
        )

    ops = []
    if in_is_fp32:
        slice_deps = deps
    else:
        cast_in = _emit(
            "cast_in", deps, family="cast", recipe="situ_cast_fp32",
            elems=pair_elems, work_elems=_SITU_EAGER_PAIR_TENSORS * count,
            ops_per_elem=_SITU_EAGER_CAST_OPS,
            step_dtype="fp32", read_bytes=act_pair, write_bytes=fp32_pair,
            shape=(row_dim, _SITU_EAGER_PAIR_TENSORS * width), native_kind="Cast")
        ops.append(cast_in)
        slice_deps = (cast_in.op_id,)
    gate_slice = _emit(
        "gate_slice", slice_deps, family="tensor_copy", recipe="situ_gate_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    gate_div = _emit(
        "gate_div", (gate_slice.op_id,), family="elementwise", recipe="situ_gate_div",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_DIV_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="RealDiv")
    gate_tanh = _emit(
        "gate_tanh", (gate_div.op_id,), family="elementwise", recipe="situ_gate_tanh",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_TANH_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Tanh")
    gate_scale = _emit(
        "gate_scale", (gate_tanh.op_id,), family="elementwise", recipe="situ_gate_scale",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_MUL_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Mul")
    sig_slice = _emit(
        "sig_slice", slice_deps, family="tensor_copy", recipe="situ_sig_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    gate_sig = _emit(
        "gate_sigmoid", (sig_slice.op_id,), family="elementwise", recipe="situ_gate_sigmoid",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SIGMOID_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Sigmoid")
    gate_act = _emit(
        "gate_mul", (gate_scale.op_id, gate_sig.op_id), family="elementwise",
        recipe="situ_gate_mul", elems=count_elems, work_elems=count,
        ops_per_elem=_SITU_EAGER_MUL_OPS,
        step_dtype="fp32", read_bytes=fp32_pair, write_bytes=fp32_half,
        shape=(row_dim, width), native_kind="Mul")
    up_slice = _emit(
        "up_slice", slice_deps, family="tensor_copy", recipe="situ_up_slice",
        elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_SLICE_OPS, step_dtype="fp32",
        read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
        native_kind="Slice")
    ops.extend((gate_slice, gate_div, gate_tanh, gate_scale,
                sig_slice, gate_sig, gate_act, up_slice))
    up_ready = up_slice.op_id
    if plan.activation_situ_linear_beta is not None:
        up_div = _emit(
            "up_div", (up_ready,), family="elementwise", recipe="situ_up_div",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_DIV_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="RealDiv")
        up_tanh = _emit(
            "up_tanh", (up_div.op_id,), family="elementwise", recipe="situ_up_tanh",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_TANH_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="Tanh")
        up_scale = _emit(
            "up_scale", (up_tanh.op_id,), family="elementwise", recipe="situ_up_scale",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_MUL_OPS, step_dtype="fp32",
            read_bytes=fp32_half, write_bytes=fp32_half, shape=(row_dim, width),
            native_kind="Mul")
        ops.extend((up_div, up_tanh, up_scale))
        up_ready = up_scale.op_id
    prod = _emit(
        "" if out_is_fp32 else "prod_mul", (gate_act.op_id, up_ready), family="elementwise",
        recipe="situ_prod_mul", elems=count_elems, work_elems=count,
        ops_per_elem=_SITU_EAGER_MUL_OPS,
        step_dtype="fp32", read_bytes=fp32_pair, write_bytes=fp32_half,
        shape=(row_dim, width), native_kind="Mul")
    ops.append(prod)
    if not out_is_fp32:
        cast_out = _emit(
            "", (prod.op_id,), family="cast", recipe="situ_cast_out",
            elems=count_elems, work_elems=count, ops_per_elem=_SITU_EAGER_CAST_OPS,
            step_dtype=out_dtype,
            read_bytes=fp32_half, write_bytes=out_half, shape=(row_dim, width),
            native_kind="Cast")
        ops.append(cast_out)
    return tuple(ops)


def declare_situ_quant(ops, *, key, activation, consumer, runtime, rows, width):
    """The ordinary conversion pass supplies the output quantizer membership."""
    meta = dict(consumer.metadata)
    if (activation.family != "situ" or activation.dtype != "bf16" or not runtime
            or meta.get("activation_format") not in {"fp8_e4m3", "fp8_e5m2"}
            or meta.get("activation_scale_format") != "fp8_e8m0"
            or not meta.get("activation_scale_bytes")
            or "activation_quantization" not in runtime.lowering_passes):
        return
    for index, op in enumerate(ops):
        if op.op_id == consumer.op_id:
            ops[index] = replace(op, metadata=op.metadata + (
                ("input_conversion_subgraphs", (key,)),))
    declare_group(
        ops, key=key, role="situ_quant", family="situ",
        members=(activation.op_id,), entries=(activation.op_id,), anchor=activation.op_id,
        block="ffn", scope_role="body",
        view={"rows": rows, "width": width, "input_dtype": activation.dtype,
              "output_dtype": meta["activation_format"],
              "scale_dtype": meta["activation_scale_format"],
              "scale_shape": meta["activation_scale_shape"],
              "beta": dict(activation.metadata)["activation_beta"],
              "linear_beta": dict(activation.metadata)["activation_linear_beta"],
              "activate_left": True, "axis": -1},
        implementation={"native_kind": "SituMxQuant", "selection": None,
                        "conditions": {"scalar_activation_and_quantization_modes_not_observed": True}},
        source=SITU_QUANT_SOURCE,
        coverage={"kind": "complete_subgraph",
                  "limitations": ["native_scalar_parameters_and_quantization_layout_not_observed"]})
