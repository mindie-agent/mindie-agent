# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense and routed feed-forward programs.

[Role] Describe router, packing, dispatch, expert matrices, combine and shared work.
[Invariants] Routing conserves top-k assignments; zero-token experts do not read
  matrices. Expected routing is a declared probability model, not a measured
  efficiency. Expert and tensor parallelism shard different dimensions.
[Timeouts & Locks] O(experts) arithmetic per layer, no histories or I/O.
[Side-Effect Policy] Constructs operator records only.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.expert_slots import (
    FUSED_MC2_DISABLED,
    FUSED_MC2_MEGAMOE_SHARED,
    _normalize_arch_family,
    resolve_moe_route_policy,
)
from mindie_agent.sim.catalog.ops import barrier_op, comm_op, gemm_op, vector_op
from mindie_agent.sim.prediction.operators.moe_routing import moe_token_partition
from mindie_agent.sim.prediction.operators.moe_routing.moe_gating_fusion import (
    absorb_init_routing,
    build_selection,
    cann_native_active,
    dispatch_quantizes_internally,
)
from mindie_agent.sim.prediction.operators.moe_transport import deepep, moe_transport
from mindie_agent.sim.prediction.operators.moe_transport.deepep import (
    deepep_exchange_factor,
    resolve_exchange_options,
    scale_exchange_stages,
    split_deepep_combine_overlap,
    split_deepep_dispatch_overlap,
    split_deepep_down_overlap,
    split_deepep_up_overlap,
)
from mindie_agent.sim.prediction.operators.moe_transport.moe_callers import (
    RoutingPolicy,
    kernel_moe_token_unpermute_work,
    local_expert_reduce_recipe,
    tp_join_reduce,
)
from mindie_agent.sim.prediction.operators.vector.gated_activation import (
    declare_situ_quant,
    gated_activation,
    situ_eager_chain,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes, inclusion_probability

from .sharding.ffn_rules import (
    bind_expert_slots,
    bind_transport_gate,
    declare_gate_up_fusion_group,
    routed_expert_work,
    router_gemm,
)

INVERSE_INDEX_DTYPE = "int32"
_PACK_ROUTING_INDEX_BYTES = 4
def _resolve_alltoall_moe_route(model, plan, parallel, runtime, *, overlap_shared: bool):
    """Resolve effective MoE route & mutex once before shared-expert stream assignment."""
    meta = dict(getattr(runtime, "metadata", ()) or ()) if runtime is not None else {}
    additional = meta.get("additional_config")
    additional = dict(additional) if isinstance(additional, dict) else {}
    raw_mso = bool(
        overlap_shared or getattr(plan, "overlap_shared", False)
        or getattr(runtime, "multistream_overlap_shared_expert", False)
        or meta.get("overlap_shared_expert", False)
        or meta.get("enable_shared_expert_overlap", False)
    )
    arch = meta.get("arch_family") or (meta.get("va_profile") or {}).get("hardware_arch")
    raw_fused = additional.get("enable_fused_mc2")
    mega_req = bool(meta.get("moe_mega_moe_supported"))
    route = resolve_moe_route_policy(
        arch=arch,
        model=model,
        requested_fused_mc2=raw_fused,
        requested_mso=raw_mso,
        tp=int(getattr(parallel, "tp", 1) or 1),
        enable_shared_expert_dp=bool(meta.get("enable_shared_expert_dp", False)),
        strict_level3=(not _is_raw_eager(runtime) and raw_fused == FUSED_MC2_MEGAMOE_SHARED),
        mega_moe_requested=mega_req,
    )
    eff_mso = bool(route["effective_multistream_overlap_shared_expert"])
    eff_fused = route["effective_enable_fused_mc2"]
    eff_runtime = runtime
    if runtime is not None and eff_fused != raw_fused:
        updated_additional = dict(additional)
        updated_additional["enable_fused_mc2"] = eff_fused
        updated_meta = dict(meta)
        if eff_fused == FUSED_MC2_DISABLED:
            updated_meta.pop("moe_mega_moe_supported", None)
        updated_meta["additional_config"] = updated_additional
        eff_runtime = replace(runtime, metadata=tuple(updated_meta.items()))
    return eff_mso, eff_runtime


def _latent_norm(prefix, source, stage, plan, requests, tokens, latent, model, mode):
    return vector_op(
        op_id=prefix + ".latent_norm", deps=(source,), stage=stage, layer=plan.index,
        requests=requests, elements=tokens * latent, ops_per_element=5,
        dtype=model.activation_dtype, family="rmsnorm", phase=mode, recipe="latent_norm",
        shape=(tokens, latent),
        read_bytes_override=(tokens + 1) * latent * dtype_bytes(model.activation_dtype),
        write_bytes_override=tokens * latent * dtype_bytes(model.activation_dtype),
        metadata=(("reduction_width", latent), ("norm_has_weight", True),
                  ("norm_eps", model.norm_eps),
                  ("latent_norm_position", plan.expert_latent_norm_position)))


def _is_raw_eager(runtime) -> bool:
    if runtime is None:
        return False
    meta = dict(getattr(runtime, "metadata", ()) or ())
    policy = meta.get("execution_policy")
    return bool(
        meta.get("raw_eager", False)
        or (isinstance(policy, dict) and policy.get("raw_eager", False))
    )


def _runtime_arch_upper(runtime) -> str:
    if runtime is None:
        return ""
    meta = dict(getattr(runtime, "metadata", ()) or ())
    return _normalize_arch_family(meta.get("arch_family")).upper()


def validate_m10_moe_activation_legality(plan) -> None:
    """Enforce hardware-verified M10 MoE ``is_act_and_mul=False`` guard (e.g. ``relu2``)."""
    act = str(getattr(plan, "ffn_activation", "") or "").strip().lower()
    is_act_and_mul = getattr(plan, "is_act_and_mul", None)
    if (getattr(plan, "ffn", "") == "moe"
            and (act in {"relu2", "relu_squared"} or is_act_and_mul is False)):
        raise ModelingError(f"m10_moe_requires_is_act_and_mul:activation={act!r}")


_CLIPPED_CLAMP_OPS_PER_ELEM = 3
_CLIPPED_CLAMP_GATE_UP_FACTOR = 2
_CLIPPED_OAI_SIGMOID_OPS_PER_ELEM = 5
_CLIPPED_OAI_ALPHA_SCALE_OPS_PER_ELEM = 1
_FLOAT_LINEAR_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_SITU_UNFUSED_CLIPPED_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul",
    "Slice", "RealDiv", "Tanh", "Mul", "Mul", "Cast",
)
_SITU_UNFUSED_PLAIN_KERNELS: tuple[str, ...] = (
    "Cast", "Slice", "RealDiv", "Tanh", "Mul", "Slice", "Sigmoid", "Mul",
    "Slice", "Mul", "Cast",
)
_SITU_GATE_SLICE_RECIPES: frozenset[str] = frozenset({
    "situ_gate_slice", "situ_sig_slice", "situ_up_slice",
})
_SITU_FP32_DTYPES: frozenset[str] = frozenset({"fp32", "float32"})
_SITU_SLICE_AXIS = -1
_SITU_EAGER_RECIPE_ABI: dict[str, str] = {
    "situ_cast_fp32": "aclnnCast",
    "situ_gate_slice": "aclnnInplaceCopy",
    "situ_sig_slice": "aclnnInplaceCopy",
    "situ_up_slice": "aclnnInplaceCopy",
    "situ_gate_div": "aclnnDivs",
    "situ_up_div": "aclnnDivs",
    "situ_gate_tanh": "aclnnTanh",
    "situ_up_tanh": "aclnnTanh",
    "situ_gate_scale": "aclnnMuls",
    "situ_up_scale": "aclnnMuls",
    "situ_gate_sigmoid": "aclnnSigmoid",
    "situ_gate_mul": "aclnnMul",
    "situ_prod_mul": "aclnnMul",
    "situ_cast_out": "aclnnCast",
}


def _is_unquantized_linear(layer_quant, category: str) -> bool:
    """Return True iff both weight and activation formats for ``category`` are unquantized floats."""
    if layer_quant is None:
        return True
    from mindie_agent.sim.catalog.ops import compute_dtype_for

    q = layer_quant.for_category(category)
    wf = str(q.format_for(category) or "").strip().lower().replace("-", "_")
    _, act_raw = compute_dtype_for(q, category)
    af = str(act_raw or "").strip().lower().replace("-", "_")
    return wf in _FLOAT_LINEAR_FORMATS and af in _FLOAT_LINEAR_FORMATS


def _is_swigluoai_plan(plan) -> bool:
    """True when ``plan`` carries OAI alpha/beta SwiGLU scalars outside plain clipped SwiGLU."""
    act = str(getattr(plan, "ffn_activation", "") or "").strip().lower()
    alpha = float(getattr(plan, "swiglu_alpha", 1.0) or 1.0)
    beta = float(getattr(plan, "swiglu_beta", 0.0) or 0.0)
    return act == "swigluoai" or alpha != 1.0 or beta != 0.0


def _clipped_swiglu_eager_chain(
    *, plan, rows: int, width: int, op_id: str, deps: tuple[str, ...],
    stage: int, requests: tuple[str, ...], dtype: str, phase: str, recipe: str,
) -> tuple[Any, ...]:
    """Emit materialized unfused ``clipped_swiglu`` / ``swigluoai`` eager chain (``device_op.py:1525``).

    Conserves the exact total clamped expression vector ops across all emitted ops:
    * ``clamp_gate_up`` (``ClipByValue``, 4*T*W*dt HBM) charges ``SWIGLU_CLAMP_OPS_PER_ELEMENT = 3``.
    * When OAI ``alpha``/``beta`` scalars are active (``swigluoai``), an explicit
      ``gate_sigmoid`` stage (``Mul`` + ``Sigmoid`` + ``Mul``, 2*T*W*dt HBM) materializes
      the intermediate ``gate * sigmoid(alpha * gate)`` pass before the final ``(up + beta)``
      product pass (3*T*W*dt HBM), totaling 3 HBM round-trips (9*T*W*dt = 3x fused).
    * Plain clamped ``silu`` terminates directly in the downstream SwiGLU op (7*T*W*dt).
    """
    elem_b = dtype_bytes(dtype)
    out_elems = max(0, int(rows)) * max(0, int(width))
    gate_up_elems = out_elems * _CLIPPED_CLAMP_GATE_UP_FACTOR
    clamp = vector_op(
        op_id=op_id + ".clamp_gate_up",
        deps=deps,
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=out_elems,
        ops_per_element=_CLIPPED_CLAMP_OPS_PER_ELEM,
        dtype=dtype,
        family="elementwise",
        phase=phase,
        recipe="clipped_swiglu_clamp",
        shape=(int(rows), int(width) * _CLIPPED_CLAMP_GATE_UP_FACTOR),
        read_bytes_override=gate_up_elems * elem_b,
        write_bytes_override=gate_up_elems * elem_b,
        metadata=(
            ("native_kinds", ("ClipByValue",)),
            ("clipped_swiglu_stage", "clamp_gate_up"),
        ),
    )
    if _is_swigluoai_plan(plan):
        alpha = float(getattr(plan, "swiglu_alpha", 1.0) or 1.0)
        sig_ops = _CLIPPED_OAI_SIGMOID_OPS_PER_ELEM + (
            _CLIPPED_OAI_ALPHA_SCALE_OPS_PER_ELEM if alpha != 1.0 else 0
        )
        gate_sigmoid = vector_op(
            op_id=op_id + ".gate_sigmoid",
            deps=(clamp.op_id,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            elements=out_elems,
            ops_per_element=sig_ops,
            dtype=dtype,
            family="elementwise",
            phase=phase,
            recipe="clipped_swiglu_sigmoid",
            shape=(int(rows), int(width)),
            read_bytes_override=out_elems * elem_b,
            write_bytes_override=out_elems * elem_b,
            metadata=(
                ("native_kinds", ("Mul", "Sigmoid", "Mul")),
                ("vector_sfu_primitive", "P08_vec_sfu"),
                ("vector_launch_ownership", "row_owned"),
                ("clipped_swiglu_stage", "gate_sigmoid"),
            ),
        )
        act = gated_activation(
            plan=plan, rows=rows, width=width, op_id=op_id, deps=(gate_sigmoid.op_id,),
            stage=stage, requests=requests, dtype=dtype, phase=phase, recipe=recipe,
        )
        act = replace(
            act,
            vector_ops=max(
                0.0,
                float(act.vector_ops) - float(clamp.vector_ops) - float(gate_sigmoid.vector_ops),
            ),
        )
        return (clamp, gate_sigmoid, act)
    act = gated_activation(
        plan=plan, rows=rows, width=width, op_id=op_id, deps=(clamp.op_id,),
        stage=stage, requests=requests, dtype=dtype, phase=phase, recipe=recipe,
    )
    act = replace(act, vector_ops=max(0.0, float(act.vector_ops) - float(clamp.vector_ops)))
    return (clamp, act)


def _linear_act_dtype(layer_quant, category: str) -> str:
    """Return normalized activation format for ``category``."""
    if layer_quant is None:
        return "bf16"
    from mindie_agent.sim.catalog.ops import compute_dtype_for

    q = layer_quant.for_category(category)
    _, act_raw = compute_dtype_for(q, category)
    return str(act_raw or "").strip().lower().replace("-", "_")


_SITU_ABI_PROBE_DEFAULT_WIDTH = 256


def _verify_dequant_situ_quant_abi(
    reg, arch: str, *, width: int = _SITU_ABI_PROBE_DEFAULT_WIDTH, input_dtype: str = "bf16",
) -> bool:
    """Verify full input+output ``aclnnDequantSituQuant`` tuple via ``ProbedAbiRegistry.verify``."""
    from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

    sku_map = {"A2": "ascend910b2", "A3": "ascend910_9362", "A5": "ascend950dt_9582"}
    even_w = max(2, int(width) if int(width) % 2 == 0 else int(width) + 1)
    norm_in = str(input_dtype or "bf16").strip().lower().replace("-", "_")
    eff_in = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(norm_in, norm_in or "bf16")
    in_qmode = "per_token_int8" if eff_in in {"int8", "int32"} else "dense"
    in_scale = "fp32" if eff_in in {"int8", "int32"} else "none"
    in_scale_shape = (1,) if in_scale != "none" else ()
    query = AbiQueryKey(
        soc_arch=arch,  # type: ignore[arg-type]
        sku_id=sku_map[arch],
        abi_id="aclnnDequantSituQuant",
        graph_motif="dequant_situ_quant",
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=(OperandPortSig(
            role="x", dtype=eff_in, layout="ND", transposed=False,
            shape=(1, even_w), quant_mode=in_qmode, group_shape=(),
            scale_dtype=in_scale, scale_shape=in_scale_shape,
        ),),
        outputs=(
            OperandPortSig(
                role="y", dtype="int8", layout="ND", transposed=False,
                shape=(1, even_w // 2), quant_mode="per_token_int8", group_shape=(),
                scale_dtype="fp32", scale_shape=(1,),
            ),
            OperandPortSig(
                role="y_scale", dtype="fp32", layout="ND", transposed=False,
                shape=(1,), quant_mode="none", group_shape=(),
                scale_dtype="none", scale_shape=(),
            ),
        ),
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="situ",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=0,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=0,
        mla_variant="none",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="bf16",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=True,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=reg.get_snapshot(arch).stack_or_cann_version,
    )
    return reg.verify(query).status == "admitted_shipping"


def _activation_abi_lowering(
    plan, runtime, layer_quant, category: str, *,
    activation_dtype: str | None = None,
    output_dtype: str | None = None,
) -> tuple[bool, bool, tuple[tuple[str, object], ...]]:
    """Resolve shipping CANN vs unfused activation lowering strictly via ``ProbedAbiRegistry``.

    Returns ``(unfuse_situ, unfuse_clipped, extra_metadata)``.
    ``aclnnDequantSituQuant`` requires INT8 + FP32 quantized output ports
    (``dequant_situ_quant_def.cpp:61``) verified via ``ProbedAbiRegistry.verify()``
    and is NEVER claimed on BF16 dense or non-INT8 (MXFP4/FP8) down projections.
    """
    act = str(getattr(plan, "ffn_activation", "") or "").strip().lower()
    arch = _runtime_arch_upper(runtime)
    if not arch:
        return False, False, ()
    if arch not in {"A2", "A3", "A5"}:
        raise ModelingError(f"unsupported_activation_abi_arch:{arch!r}")
    reg = default_abi_registry()
    is_unquantized = _is_unquantized_linear(layer_quant, category)
    act_fmt = _linear_act_dtype(layer_quant, category)
    if act == "situ":
        inter_w = int(
            getattr(plan, "moe_intermediate_size", 0)
            or getattr(plan, "intermediate_size", 0)
            or _SITU_ABI_PROBE_DEFAULT_WIDTH
        )
        in_dtype = str(activation_dtype or act_fmt or "bf16").strip().lower()
        if (not is_unquantized
                and act_fmt == "int8"
                and _verify_dequant_situ_quant_abi(
                    reg, arch, width=inter_w * 2, input_dtype=in_dtype,
                )):
            return False, False, (
                ("aclnn_symbol", "aclnnDequantSituQuant"),
                ("native_kinds", ("DequantSituQuant",)),
                ("activation_output_dtypes", ("int8", "fp32")),
                ("activation_abi_shipping", True),
            )
        extra: tuple[tuple[str, object], ...] = (
            ("activation_abi_shipping", False),
            ("situ_bf16_unfused", bool(is_unquantized)),
        )
        if is_unquantized:
            has_linear_beta = getattr(plan, "activation_situ_linear_beta", None) is not None
            kernels = (
                _SITU_UNFUSED_CLIPPED_KERNELS
                if has_linear_beta
                else _SITU_UNFUSED_PLAIN_KERNELS
            )
            in_dtype = str(activation_dtype or act_fmt or "").strip().lower()
            out_dtype = str(output_dtype or activation_dtype or act_fmt or "").strip().lower()
            if in_dtype in _SITU_FP32_DTYPES and kernels and kernels[0] == "Cast":
                kernels = kernels[1:]
            if out_dtype in _SITU_FP32_DTYPES and kernels and kernels[-1] == "Cast":
                kernels = kernels[:-1]
            extra += (("native_kinds", kernels),)
        return bool(is_unquantized), False, extra
    has_clip = (
        act == "swigluoai"
        or (act == "silu" and float(getattr(plan, "swiglu_limit", 0) or 0) > 0.0)
    )
    if has_clip:
        abi_activation = "swigluoai" if act == "swigluoai" else "clipped_swiglu"
        if reg.is_shipping_available("aclnnClippedSwiglu", arch, activation=abi_activation):
            return False, False, (
                ("aclnn_symbol", "aclnnClippedSwiglu"),
                ("native_kinds", ("ClippedSwiglu",)),
                ("clipped_swiglu_unfused", False),
                ("activation_abi_shipping", True),
            )
        # When unfused into the eager chain, clamp_gate_up owns ClipByValue
        # (and gate_sigmoid owns Mul+Sigmoid+Mul for swigluoai); the downstream
        # activation owns only the remaining tail kernels (no double-counted kinds).
        if is_unquantized:
            tail_kinds = ("Add", "Mul") if _is_swigluoai_plan(plan) else ("Sigmoid", "Mul", "Add")
        else:
            tail_kinds = ("ClipByValue", "Sigmoid", "Mul", "Add")
        return False, is_unquantized, (
            ("clipped_swiglu_unfused", bool(is_unquantized)),
            ("native_kinds", tail_kinds),
            ("activation_abi_shipping", False),
        )
    return False, False, ()


def _activation_params_meta(plan) -> tuple[tuple[str, object], ...]:
    """Export canonical ``activation_params`` mapping for rewrite/algebra consumers."""
    act = str(getattr(plan, "ffn_activation", "") or "")
    params: dict[str, float] = {}
    if act == "situ":
        params["beta"] = float(plan.activation_situ_beta)
        if plan.activation_situ_linear_beta is not None:
            params["linear_beta"] = float(plan.activation_situ_linear_beta)
    elif act == "swigluoai" or (act == "silu" and float(getattr(plan, "swiglu_limit", 0) or 0) > 0):
        params["limit"] = float(plan.swiglu_limit)
        params["alpha"] = float(plan.swiglu_alpha)
        params["beta"] = float(plan.swiglu_beta)
    return (("activation_params", params),) if params else ()


def _bind_dequant_situ_quant_outputs(activation, *, rows, width):
    """Align native ``aclnnDequantSituQuant`` op to its INT8 payload + FP32 scale outputs."""
    meta = dict(activation.metadata)
    if (meta.get("aclnn_symbol") != "aclnnDequantSituQuant"
            or not meta.get("activation_abi_shipping")):
        return activation
    out_dtypes = tuple(meta.get("activation_output_dtypes") or ())
    if len(out_dtypes) != 2:
        return activation
    payload_dtype, scale_dtype = str(out_dtypes[0]), str(out_dtypes[1])
    shape_rows = math.ceil(rows)
    scale_bytes = float(rows * dtype_bytes(scale_dtype))
    write_bytes = float(rows * width * dtype_bytes(payload_dtype) + scale_bytes)
    meta.update({
        "output_format": payload_dtype,
        "primary_output": "payload",
        "activation_scale_format": scale_dtype,
        "activation_scale_shape": (shape_rows, 1),
        "activation_scale_bytes": scale_bytes,
    })
    returns = tuple(dict.fromkeys((*activation.returns, "activation_scales")))
    return replace(
        activation,
        returns=returns,
        mte3_bytes=write_bytes,
        hbm_bytes=float(activation.mte2_bytes) + write_bytes,
        metadata=tuple(meta.items()),
    )


def _bind_explicit_quantized_consumer(consumer, activation):
    """Mark a quantized matrix consumer as already fed by native ``aclnnDequantSituQuant``."""
    act_meta = dict(activation.metadata)
    cons_meta = dict(consumer.metadata)
    if (act_meta.get("aclnn_symbol") != "aclnnDequantSituQuant"
            or not act_meta.get("activation_abi_shipping")
            or cons_meta.get("activation_producer")
            or cons_meta.get("activation_format") != act_meta.get("output_format")):
        return consumer
    act_scale_fmt = str(act_meta.get("activation_scale_format") or "fp32").strip().lower()
    cons_scale_fmt = str(cons_meta.get("activation_scale_format") or act_scale_fmt).strip().lower()
    if cons_scale_fmt != act_scale_fmt:
        return consumer
    cons_group = cons_meta.get("activation_group_size")
    cols = int(consumer.local_shape[-1]) if getattr(consumer, "local_shape", ()) else 0
    if cons_group is not None and int(cons_group) > 0 and cols > 0 and int(cons_group) < cols:
        return consumer
    act_scale_shape = tuple(act_meta.get("activation_scale_shape") or ())
    cons_scale_shape = tuple(cons_meta.get("activation_scale_shape") or ())
    if (act_scale_shape and cons_scale_shape
            and math.prod(cons_scale_shape) != math.prod(act_scale_shape)):
        return consumer
    act_scale_bytes = act_meta.get("activation_scale_bytes")
    cons_scale_bytes = cons_meta.get("activation_scale_bytes")
    if (act_scale_bytes is not None and cons_scale_bytes is not None
            and not math.isclose(float(cons_scale_bytes), float(act_scale_bytes),
                                 rel_tol=1e-9, abs_tol=1e-9)):
        return consumer
    from .program.implementation_audit import input_ports
    from .values.rewrite import set_input_ports

    cons_meta["activation_producer"] = "explicit_quantization"
    updated = replace(consumer, metadata=tuple(cons_meta.items()))
    existing = [entry for entry in input_ports(updated) if entry.get("op") != activation.op_id]
    new_ports = [
        {"op": activation.op_id, "output": "payload", "source_op": activation.op_id},
        {"op": activation.op_id, "output": "activation_scales", "source_op": activation.op_id},
    ]
    return set_input_ports(updated, tuple(existing + new_ports))


def _strip_shipping_situ_meta(meta_items):
    """Strip fused ``aclnnDequantSituQuant`` claims when falling back to eager SiTU."""
    stripped = [
        item for item in meta_items
        if item[0] not in {
            "native_kinds", "aclnn_symbol", "activation_output_dtypes", "activation_abi_shipping",
        }
    ]
    stripped.append(("activation_abi_shipping", False))
    return tuple(stripped)


def _normalize_situ_eager_chain(
    act_ops: list,
    *,
    input_dtype: str,
    output_dtype: str,
    unfused_bf16: bool,
) -> list:
    """Bind canonical CANN ``aclnn*`` symbols and slice/cast metadata on eager SiTU ops.

    Preserves the exact ``SituAndMul.forward_native`` FP32 eager decomposition while
    ensuring strided slice materializations (``situ_{gate,sig,up}_slice``) stay
    explicitly bound to ``tensor_copy`` / ``aclnnInplaceCopy`` (never ``aclnnClamp``).
    """
    normalized = []
    for op in act_ops:
        meta = dict(op.metadata)
        aclnn_sym = _SITU_EAGER_RECIPE_ABI.get(op.recipe)
        if aclnn_sym:
            meta["aclnn_symbol"] = aclnn_sym
        meta["activation_fusion_mode"] = "unfused_situ_eager_chain"
        meta["activation_abi_shipping"] = False
        if unfused_bf16:
            meta["situ_bf16_unfused"] = True
        if op.recipe == "situ_cast_fp32":
            meta["input_format"] = input_dtype
            meta["output_format"] = "fp32"
        elif op.recipe == "situ_cast_out":
            meta["input_format"] = "fp32"
            meta["output_format"] = output_dtype
        else:
            meta["input_format"] = "fp32"
            meta["output_format"] = "fp32"
        if op.recipe in _SITU_GATE_SLICE_RECIPES:
            meta["tensor_copy_kind"] = "strided_slice"
            meta["slice_axis"] = _SITU_SLICE_AXIS
        normalized.append(replace(op, metadata=tuple(meta.items())))
    return normalized


def _dense_projection_quant_signature(layer_quant, category: str) -> tuple:
    resolved = layer_quant.for_category(category)
    return (
        resolved.format_for(category),
        resolved.source_format_for(category),
        resolved.activation_format,
        resolved.weight_block,
        resolved.expert_block,
        resolved.scale_format,
        resolved.scale_bytes,
        resolved.activation_group_size,
        resolved.activation_scale_format,
        resolved.activation_scale_pack,
        resolved.output_format,
        resolved.runtime_weight_scale_format,
        resolved.runtime_weight_scale_bytes,
        resolved.runtime_activation_scale_format,
        resolved.runtime_int8_weight_metadata,
        resolved.int8_weight_metadata,
        resolved.weight_symmetric,
    )


def _resolve_dense_ffn_categories(layer_quant, category: str) -> tuple[str, str, str, bool]:
    """Resolve ``(gate_cat, up_cat, down_cat, split_gate_up)`` preserving flat ``dense_mlp`` when uniform."""
    if category != "dense_mlp" or layer_quant is None:
        return category, category, category, False
    parent_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp")
    gate_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.gate")
    up_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.up")
    down_sig = _dense_projection_quant_signature(layer_quant, "dense_mlp.down")
    if gate_sig == up_sig == down_sig == parent_sig:
        return "dense_mlp", "dense_mlp", "dense_mlp", False
    return "dense_mlp.gate", "dense_mlp.up", "dense_mlp.down", gate_sig != up_sig


def _cast_split_branch(
    producer, *, suffix: str, src_dtype: str, dst_dtype: str,
    tokens, width: int, stage: int, layer: int, requests, phase: str,
):
    count = tokens * width
    return vector_op(
        op_id=producer.op_id + suffix,
        deps=(producer.op_id,),
        stage=stage,
        layer=layer,
        requests=requests,
        elements=math.ceil(count),
        ops_per_element=1,
        vector_ops_override=count,
        dtype=dst_dtype,
        family="cast",
        phase=phase,
        recipe="dense_gate_up_cast",
        shape=(math.ceil(tokens), width),
        read_bytes_override=count * dtype_bytes(src_dtype),
        write_bytes_override=count * dtype_bytes(dst_dtype),
        metadata=(("source_dtype", src_dtype), ("output_format", dst_dtype)),
    )


def dense(*, prefix, plan, deps, stage, requests, tokens, model, parallel, mode,
          category="dense_mlp", runtime=None, reduce_output=True, **_):
    # A declared selector is configuration even when this FFN is dense. Validate
    # it here so an unsupported declaration cannot sit silently unused.
    from mindie_agent.sim.catalog.quant import projection_quant

    moe_transport.select(runtime)
    layer_quant = projection_quant(model.quant, plan)
    width = math.ceil(plan.intermediate_size / parallel.tp)
    gate_cat, up_cat, down_cat, split_gate_up = _resolve_dense_ffn_categories(layer_quant, category)
    if split_gate_up:
        gate_proj = gemm_op(
            op_id=prefix + ".gate", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=width, k=model.hidden_size,
            quant=layer_quant, category=gate_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            metadata=(("ffn_role", "gate_up"), ("ffn_category", category)),
        )
        up_proj = gemm_op(
            op_id=prefix + ".up", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=width, k=model.hidden_size,
            quant=layer_quant, category=up_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            metadata=(("ffn_role", "gate_up"), ("ffn_category", category)),
        )
        gate_ops = [gate_proj, up_proj]
        gate_out = str(dict(gate_proj.metadata).get("output_format") or gate_proj.dtype or model.activation_dtype)
        up_out = str(dict(up_proj.metadata).get("output_format") or up_proj.dtype or model.activation_dtype)
        gate_dep_id, up_dep_id = gate_proj.op_id, up_proj.op_id
        if gate_out != up_out:
            gate_in_dtype = model.activation_dtype
            if gate_out != gate_in_dtype:
                gate_cast = _cast_split_branch(
                    gate_proj, suffix=".cast", src_dtype=gate_out, dst_dtype=gate_in_dtype,
                    tokens=tokens, width=width, stage=stage, layer=plan.index,
                    requests=requests, phase=mode,
                )
                gate_ops.append(gate_cast)
                gate_dep_id = gate_cast.op_id
            if up_out != gate_in_dtype:
                up_cast = _cast_split_branch(
                    up_proj, suffix=".cast", src_dtype=up_out, dst_dtype=gate_in_dtype,
                    tokens=tokens, width=width, stage=stage, layer=plan.index,
                    requests=requests, phase=mode,
                )
                gate_ops.append(up_cast)
                up_dep_id = up_cast.op_id
        else:
            gate_in_dtype = gate_out
        act_deps = (gate_dep_id, up_dep_id)
    else:
        gate = gemm_op(
            op_id=prefix + ".gate_up", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=2 * width, k=model.hidden_size,
            quant=layer_quant, category=gate_cat, phase=mode,
            family="gate_up_projection", recipe="dense_gate_up",
            metadata=(("ffn_role", "gate_up"), ("ffn_category", category)),
        )
        gate_ops = [gate]
        act_deps = (gate.op_id,)
        gate_in_dtype = str(dict(gate.metadata).get("output_format") or gate.dtype or model.activation_dtype)
    act_id = prefix + (".situ" if plan.ffn_activation == "situ" else ".swiglu")
    unfuse_situ, unfuse_clipped, abi_act_meta = _activation_abi_lowering(
        plan, runtime, layer_quant, down_cat,
        activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype,
    )
    act_extra_meta = (
        ("ffn_role", "activation"),
        ("ffn_category", category),
        *_activation_params_meta(plan),
        *abi_act_meta,
    )
    if plan.ffn_activation == "situ" and (_is_raw_eager(runtime) or unfuse_situ):
        act_ops = _normalize_situ_eager_chain(
            list(situ_eager_chain(
                plan=plan, rows=tokens, width=width, op_id=act_id,
                deps=act_deps, stage=stage, requests=requests,
                dtype=gate_in_dtype, output_dtype=model.activation_dtype, phase=mode,
            )),
            input_dtype=gate_in_dtype,
            output_dtype=model.activation_dtype,
            unfused_bf16=bool(unfuse_situ),
        )
        # situ_eager_chain already emits every individual kernel op; strip collapsed native_kinds
        # and fused DequantSituQuant ABI claims on the unfused eager path.
        eager_extra_meta = _strip_shipping_situ_meta(act_extra_meta)
        act_ops[-1] = replace(act_ops[-1], metadata=act_ops[-1].metadata + eager_extra_meta)
        activation = act_ops[-1]
    elif unfuse_clipped:
        act_ops = list(_clipped_swiglu_eager_chain(
            plan=plan, rows=tokens, width=width, op_id=act_id,
            deps=act_deps, stage=stage, requests=requests,
            dtype=model.activation_dtype, phase=mode, recipe="swiglu",
        ))
        act_ops[-1] = replace(act_ops[-1], metadata=act_ops[-1].metadata + act_extra_meta)
        activation = act_ops[-1]
    else:
        activation = gated_activation(
            plan=plan, rows=tokens, width=width, op_id=act_id,
            deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode, recipe="swiglu",
        )
        if dtype_bytes(gate_in_dtype) != dtype_bytes(model.activation_dtype):
            in_read = float(2 * tokens * width * dtype_bytes(gate_in_dtype))
            activation = replace(
                activation,
                mte2_bytes=in_read,
                hbm_bytes=in_read + float(activation.mte3_bytes),
            )
        activation = replace(activation, metadata=activation.metadata + act_extra_meta)
        activation = _bind_dequant_situ_quant_outputs(activation, rows=tokens, width=width)
        act_ops = [activation]
    down = gemm_op(
        op_id=prefix + ".down", deps=(activation.op_id,), stage=stage, layer=plan.index,
        requests=requests, m=tokens, n=model.hidden_size, k=width,
        quant=layer_quant, category=down_cat, phase=mode,
        family="down_projection", recipe="dense_down",
        metadata=(("ffn_role", "down"), ("ffn_category", category)),
    )
    down = _bind_explicit_quantized_consumer(down, activation)
    ops, last = [*gate_ops, *act_ops, down], down.op_id
    declare_situ_quant(ops, key=prefix + ".situ_quant", activation=activation,
                       consumer=down, runtime=runtime, rows=tokens, width=width)
    if parallel.tp > 1 and reduce_output:
        reduction = replace(
            comm_op(
                op_id=prefix + ".tp", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, family="allreduce", phase=mode, recipe="ring_allreduce",
                link_bytes=2 * (parallel.tp - 1) / parallel.tp * tokens * model.hidden_size
                           * dtype_bytes(model.activation_dtype), shape=(tokens, model.hidden_size),
                metadata=(("group_axis", "tp"), ("steps", 2 * (parallel.tp - 1))),
            ),
            dtype=model.activation_dtype,
        )
        ops.append(reduction)
        last = reduction.op_id
    return ops, last


def _zero_expert_count(plan, model) -> int:
    """Number of zero/identity MoE slots competing in routing (e.g. LongCat)."""
    facts = dict(getattr(model, "catalog_facts", ()) or {})
    return max(0, int(
        getattr(plan, "zero_expert_num", 0)
        or getattr(model, "zero_expert_num", 0)
        or facts.get("zero_expert_num", 0)
        or 0
    ))


_ROW_CEIL_REL_TOL = 1e-12


def _ceil_rows(value: float) -> int:
    """Integer row ceiling tolerating relative floating-point noise above an integer."""
    if value <= 0.0:
        return 0
    tol = _ROW_CEIL_REL_TOL * max(1.0, abs(value))
    return max(1, int(math.ceil(value - tol)))


def _route_expert_rows(
    plan, model, parallel, runtime, routing, routing_realization, *,
    caller, token_partition, sequence_plan, group_tokens, ep_owner, price_owner,
):
    local_experts = max(1, (int(plan.num_experts) + int(parallel.ep) - 1)
                        // int(parallel.ep))
    zero_experts = _zero_expert_count(plan, model)
    routing_group_tokens = (
        sequence_plan.valid_cohort_tokens
        if (routing_realization is None
            and sequence_plan is not None
            and sequence_plan.padding == "right_to_tp"
            and 0 < sequence_plan.valid_cohort_tokens < group_tokens)
        else group_tokens
    )
    partitions = (sequence_plan.source_partitions if sequence_plan else
                  getattr(routing_realization, "source_partitions",
                          min(parallel.tp, parallel.ep)))
    if caller is not None:
        # One replicated source owns the complete token selection; the native
        # ledger is projected onto this rank's contiguous expert bank.
        projected = caller.prepare(
            routing, model, plan, parallel, routing_group_tokens,
            routing_realization, runtime=runtime)
        routing_realization = projected.routing_realization
        local_rows, active = projected.local_rows, projected.active
        routing_metadata = projected.routing_metadata
        partitions = 1
    else:
        if token_partition:
            partitions = 1
            if routing_realization is not None:
                # Keep the cohort's integer expert counts; only source ownership
                # changes from implicit replicated assignment division to TP views.
                routing_realization = replace(routing_realization, source_partitions=1)
        if routing_realization is None and type(routing) is RoutingPolicy:
            local_rows, active = routing.local(
                model, plan, parallel, routing_group_tokens,
                owner=price_owner, runtime=runtime, zero_experts=zero_experts,
            )
        elif routing_realization is None:
            local_rows, active = routing.local(model, plan, parallel, routing_group_tokens)
            if zero_experts > 0 and int(plan.num_experts) > 0:
                total_experts = int(plan.num_experts) + zero_experts
                local_rows = float(local_rows) * (float(plan.num_experts) / float(total_experts))
                p_real = (
                    min(1.0, float(plan.top_k) / float(total_experts))
                    if int(plan.top_k) > 0 else 0.0
                )
                active = float(local_experts) * inclusion_probability(float(routing_group_tokens), p_real)
        else:
            local_rows, active = routing_realization.rows, routing_realization.active
        from mindie_agent.sim.prediction.operators.moe_transport.moe_callers import (
            _eplb_damping_active,
        )
        routing_metadata = (
            (("routing_basis", "probability_moments"), ("expected_rows", local_rows),
             ("expected_active_experts", active))
            if routing_realization is None else
            (("routing_basis", routing_realization.basis),
             ("routing_realization", routing_realization.to_dict())))
        routing_metadata += (
            ("routing_valid_tokens", int(routing_group_tokens)),
            ("routing_policy_kind", getattr(routing, "kind", type(routing).__name__)),
            ("routing_price_owner", int(price_owner) if price_owner is not None else None),
            ("routing_bank_ids", tuple(range(local_experts))),
            ("routing_eplb_active", bool(_eplb_damping_active(parallel, runtime))),
        )
        if zero_experts > 0:
            routing_metadata += (("zero_expert_num", zero_experts),)
    if token_partition:
        routing_metadata += token_partition.metadata()
    # The local EP owner this graph represents. Base and redundant physical
    # slots are a property of that owner, not of the logical expert ledger.
    local_ep_rank = int(
        getattr(routing_realization, "representative_rank", 0) or 0)
    if routing_realization is None and ep_owner is not None:
        # Probability routing has no explicit representative rank.  The
        # physical EP owner still decides which redundant slot bank this graph
        # represents; pricing every replica as owner zero is not a copy.
        local_ep_rank = int(ep_owner) % max(1, int(parallel.ep))
    destination_rows = (
        tuple(int(value) for value in routing_realization.rank_assignment_rows)
        if routing_realization is not None
        and getattr(routing_realization, "rank_assignment_rows", None) is not None
        else None)
    represented_ranks = (
        tuple(int(value) for value in
              (getattr(routing_realization, "represented_ep_ranks", None)
               or (local_ep_rank,)))
        if destination_rows is not None else ())
    receive_rows = (
        max((destination_rows[rank] for rank in represented_ranks
             if 0 <= rank < len(destination_rows)), default=0)
        if destination_rows is not None else _ceil_rows(local_rows))
    runtime_routing = dict(getattr(runtime, "routing", {}) or {})
    has_slots = (
        int(getattr(parallel, "redundant_experts_per_rank", 0) or 0) > 0
        or "expert_slot_map" in runtime_routing
        or (int(plan.num_experts) > 0 and int(parallel.ep) > 0
            and int(plan.num_experts) % int(parallel.ep) != 0))
    balanced = (routing_realization is not None
                and routing_realization.basis in {"forced_balanced_integer_counts",
                                                  "source_force_eplb_masked_integer_counts"})
    return (routing_realization, local_rows, active, routing_metadata, partitions,
            local_experts, local_ep_rank, receive_rows, runtime_routing, has_slots,
            balanced, destination_rows)


def _pack_routed_inputs(
    *, prefix, plan, stage, requests, model, parallel, mode, runtime,
    deps, tokens, full_tokens, hidden, latent, transport, token_partition, sequence_plan,
    routing_realization, local_rows, partitions, caller, routing_metadata, ep_owner=None,
    tp_lane=None,
):
    zero_experts = _zero_expert_count(plan, model)
    router_plan = (
        replace(plan, num_experts=int(plan.num_experts) + zero_experts)
        if zero_experts > 0 else plan
    )
    router_prefix, router, weight_dtype, weight_bytes = router_gemm(
        prefix=prefix, plan=router_plan, deps=deps, stage=stage, requests=requests,
        tokens=tokens, model=model, hidden=hidden, mode=mode)
    routed_input, logits_input = deps, router.op_id
    logits_dtype, logits_bytes = weight_dtype, weight_bytes
    partition_views = ()
    if token_partition:
        partition_views = token_partition.prepare(
            prefix=prefix, input_id=deps, logits_id=router.op_id, width=hidden,
            experts=router_plan.num_experts, stage=stage, layer=plan.index,
            requests=requests, phase=mode, dtype=model.activation_dtype,
            logits_dtype=weight_dtype)
        routed_input, logits_input = (op.op_id for op in partition_views[-2:])
        tokens = token_partition.local_rows
        if partition_views[-1].dtype:
            logits_dtype = partition_views[-1].dtype
            logits_bytes = dtype_bytes(logits_dtype)
    selection = build_selection(
        prefix=prefix, plan=router_plan, logits_input=logits_input,
        weight_dtype=logits_dtype, weight_bytes=logits_bytes, stage=stage,
        requests=requests, tokens=tokens, mode=mode, runtime=runtime)
    select_meta = dict(selection.select.metadata)
    weight_dtype = str(
        select_meta.get("router_weight_dtype")
        or select_meta.get("output_format")
        or logits_dtype
    )
    weight_bytes = dtype_bytes(weight_dtype)
    # An idle representative owns no local hidden-state row: its router and
    # selection calls are not scheduled, while the pack still names its
    # selection producer contract.
    ops = ([*router_prefix, router, *partition_views, *selection.ops]
           if tokens else [])
    select = selection.select
    ids_producer = selection.ids_producer if tokens else select.op_id
    weights_producer = selection.weights_producer if tokens else None
    exchange_options = resolve_exchange_options(runtime, transport, layer_scope=plan.scope)
    exchange_factor = deepep_exchange_factor(
        options=exchange_options, ep=parallel.ep, top_k=plan.top_k,
        tokens=tokens, hidden=latent,
        dtype_bytes_val=(transport.element_bytes(latent) if transport is not None
                         else dtype_bytes(model.activation_dtype)),
        num_experts=plan.num_experts)
    source_traffic, payload_tokens = source_issuance(
        routing_realization=routing_realization, token_partition=token_partition,
        sequence_plan=sequence_plan, plan=plan, tokens=tokens,
        full_tokens=full_tokens, ep_owner=ep_owner, tp_lane=tp_lane, parallel=parallel)
    transport_rows = None
    transport_histogram_gather = None
    if transport is not None:
        # Count/quantize the same valid source rows the pack and explicit peer
        # ledger use.  ``tokens`` may be a graph bucket while an exact route
        # owns fewer valid source rows; reusing the bucket multiplies both
        # histogram and FP32/INT8 scale work without any routed payload.
        transport_rows = moe_transport.source_rows(
            payload_tokens, plan.top_k, partitions)
        transport_ops, transport_histogram_gather = moe_transport.histogram(
            prefix=prefix, plan=plan, stage=stage, requests=requests,
            rows=transport_rows, ep=parallel.ep, deps=deps,
            ids_producer=ids_producer if tokens else None,
            realization=routing_realization, mode=mode, transport=transport)
        ops.extend(transport_ops)
    source = routed_input
    if latent != hidden and tokens:
        from mindie_agent.sim.catalog.quant import projection_quant

        layer_quant = projection_quant(model.quant, plan)
        projection = gemm_op(
            op_id=prefix + ".latent_down", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=latent, k=hidden, quant=layer_quant,
            category="latent_moe", phase=mode, family="projection", recipe="latent_projection",
        )
        ops.append(projection)
        source = projection.op_id
        if plan.expert_latent_norm_position == "pre":
            latent_norm = _latent_norm(
                prefix, source, stage, plan, requests, tokens, latent, model, mode)
            ops.append(latent_norm)
            source = latent_norm.op_id
    act_elem_bytes = dtype_bytes(model.activation_dtype)
    pack_read = payload_tokens * (latent * act_elem_bytes + plan.top_k * _PACK_ROUTING_INDEX_BYTES)
    pack_write = payload_tokens * plan.top_k * (latent * act_elem_bytes + _PACK_ROUTING_INDEX_BYTES)
    pack_ops = pack_extra = None
    if caller is not None:
        pack_read, pack_write, pack_ops = caller.pack_work(
            rows=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=weight_bytes, act_bytes=dtype_bytes(model.activation_dtype))
        pack_extra = caller.pack_metadata(local_rows)
    packing = vector_op(
        op_id=prefix + ".pack",
        deps=tuple(dict.fromkeys((source, select.op_id, ids_producer))) if tokens else (deps,),
        stage=stage, layer=plan.index, requests=requests,
        elements=payload_tokens * plan.top_k, ops_per_element=1,
        vector_ops_override=pack_ops,
        dtype=model.activation_dtype, family="routing", phase=mode, recipe="route_pack",
        read_bytes_override=pack_read, write_bytes_override=pack_write,
        shape=(tokens, plan.top_k),
        metadata=(
            ("topk_ids_producer", ids_producer),
            ("payload_producer", source),
            ("num_experts", plan.num_experts),
            ("top_k", plan.top_k),
            ("topk_ids_dtype", "int32"),
            ("packed_layout", "expert_grouped"),
            *((pack_extra or ())),
            *routing_metadata,
        ),
    )
    if transport_histogram_gather is not None:
        packing = replace(packing, deps=tuple(dict.fromkeys((
            *packing.deps, transport_histogram_gather))))
    ops.append(packing)
    last = packing.op_id
    return (ops, packing, last, tokens, weight_dtype, weight_bytes, weights_producer,
            exchange_options, exchange_factor, source_traffic, payload_tokens,
            transport_rows, transport_histogram_gather)


def _physical_local_experts(plan, parallel) -> int:
    ep = max(1, int(parallel.ep))
    return math.ceil(int(plan.num_experts) / ep) + int(
        getattr(parallel, "redundant_experts_per_rank", 0) or 0
    )


def _rescale_deepep_slot_weights(ops: list) -> list:
    """Preserve DeepEP row/column weight split scaling after bind_expert_slots."""
    updated = []
    for op in ops:
        meta = dict(op.metadata)
        scale = meta.get("deepep_weight_scale")
        if scale is None or float(scale) >= 1.0:
            updated.append(op)
            continue
        factor = float(scale)
        bound = float(meta.get("routed_weight_read_bytes", 0.0) or 0.0)
        if bound <= 0.0:
            updated.append(op)
            continue
        scaled = bound * factor
        delta = scaled - bound
        for key in (
            "packed_weight_bytes", "routed_weight_read_bytes",
            "physical_slot_weight_bytes", "physical_slot_mean_weight_bytes",
            "expert_slot_active_weight_bytes",
        ):
            if key in meta and isinstance(meta[key], (int, float)):
                meta[key] = float(meta[key]) * factor
        updated.append(replace(
            op,
            mte2_bytes=max(0.0, float(op.mte2_bytes) + delta),
            hbm_bytes=max(0.0, float(op.hbm_bytes) + delta),
            metadata=tuple(meta.items()),
        ))
    return updated


def _dispatch_explicit_transport(
    ops, packing, *, prefix, plan, stage, requests, parallel, mode,
    transport, transport_rows, transport_histogram_gather, latent, partitions,
    exchange_options, exchange_factor, receive_rows, phys_local_experts,
    mc2_mask_pad_id,
):
    """Lower explicit moe_transport quantize, scale/payload dispatch, and reorder."""
    mask_pad_consumed = False
    dispatch_overlap_id = None
    transport_quantized = moe_transport.quantize(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        pack=packing, transport=transport, rows=transport_rows,
        width=latent, partitions=partitions, mode=mode)
    if transport_quantized is not None:
        ops.append(transport_quantized)
    else:
        # Unquantized pass-through: declare packed activation output shape on
        # pack so downstream gate consumers see (rows, latent) instead of
        # routing index geometry (tokens, top_k).
        pack_rows = _ceil_rows(transport_rows)
        packing = replace(
            packing,
            metadata=packing.metadata + (("output_shape", (pack_rows, latent)),),
        )
        pack_idx = next(
            (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
            len(ops) - 1,
        )
        ops[pack_idx] = packing
    transport_input = transport_quantized if transport_quantized is not None else packing
    exchange_ops, transport_scale, transport_payload = moe_transport.dispatch(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        quantized=transport_input, transport=transport,
        rows=transport_rows, width=latent, ep=parallel.ep,
        partitions=partitions, mode=mode,
        hist_gather=transport_histogram_gather,
        receive_rows=receive_rows,
        local_experts=phys_local_experts)
    for exchange_op in exchange_ops:
        if mc2_mask_pad_id is not None and not mask_pad_consumed:
            exchange_op = replace(
                exchange_op,
                deps=tuple(dict.fromkeys((*exchange_op.deps, mc2_mask_pad_id))),
                metadata=exchange_op.metadata + (("mc2_active_mask_producer", mc2_mask_pad_id),),
            )
            mask_pad_consumed = True
        if exchange_op.recipe == "expert_scale_dispatch":
            stages = scale_exchange_stages(
                exchange_op, exchange_factor * exchange_options["eplb"],
                exchange_options, ep=parallel.ep, top_k=plan.top_k,
                num_experts=plan.num_experts)
            ops.extend(stages)
        elif exchange_op.recipe == "expert_quantized_dispatch":
            stages = scale_exchange_stages(
                exchange_op, exchange_factor * exchange_options["eplb"],
                exchange_options, ep=parallel.ep, top_k=plan.top_k,
                num_experts=plan.num_experts)
            ops.extend(stages[:-1])
            final_stage = stages[-1]
            transport_cut = deepep.overlap_row_cut(
                final_stage.local_shape[0], exchange_options["overlap"])
            split_ops, dispatch_overlap_id = split_deepep_dispatch_overlap(
                final_stage, exchange_options, row_cut=transport_cut)
            ops.extend(split_ops)
        elif exchange_op.recipe == "moe_receive_reorder":
            if dispatch_overlap_id is not None:
                exchange_op = replace(
                    exchange_op,
                    deps=tuple(dict.fromkeys((*exchange_op.deps, dispatch_overlap_id))),
                )
            ops.append(exchange_op)
        else:
            ops.append(exchange_op)
    if mc2_mask_pad_id is not None and not mask_pad_consumed:
        if transport_quantized is not None:
            transport_quantized = replace(
                transport_quantized,
                deps=tuple(dict.fromkeys((*transport_quantized.deps, mc2_mask_pad_id))),
                metadata=transport_quantized.metadata + (("mc2_active_mask_producer", mc2_mask_pad_id),),
            )
            ops[-1] = transport_quantized
        else:
            packing = replace(
                packing,
                deps=tuple(dict.fromkeys((*packing.deps, mc2_mask_pad_id))),
                metadata=packing.metadata + (("mc2_active_mask_producer", mc2_mask_pad_id),),
            )
            pack_idx = next(
                (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
                len(ops) - 1,
            )
            ops[pack_idx] = packing
        mask_pad_consumed = True
    last = str(transport_payload) if transport_payload is not None else transport_input.op_id
    return (packing, last, transport_scale, transport_payload, transport_quantized,
            dispatch_overlap_id, mask_pad_consumed)


def _dispatch_routed_inputs(
    ops, packing, last, *, prefix, plan, stage, requests, model, parallel, mode, runtime,
    transport, transport_rows, transport_histogram_gather, latent, tokens, payload_tokens,
    partitions, routing_realization, source_traffic, exchange, exchange_options,
    exchange_factor, local_rows, receive_rows, mc2_mask_pad_id=None,
    token_partition=None,
):
    transport_scale = transport_payload = transport_quantized = None
    dispatch_overlap_id = None
    dispatch_source = None
    gate_row_cut = None
    default_reorder_id = None
    mask_pad_consumed = False
    phys_local_experts = _physical_local_experts(plan, parallel)
    if transport is not None:
        (packing, last, transport_scale, transport_payload, transport_quantized,
         dispatch_overlap_id, mask_pad_consumed) = _dispatch_explicit_transport(
            ops, packing, prefix=prefix, plan=plan, stage=stage, requests=requests,
            parallel=parallel, mode=mode, transport=transport,
            transport_rows=transport_rows,
            transport_histogram_gather=transport_histogram_gather, latent=latent,
            partitions=partitions, exchange_options=exchange_options,
            exchange_factor=exchange_factor, receive_rows=receive_rows,
            phys_local_experts=phys_local_experts, mc2_mask_pad_id=mc2_mask_pad_id,
        )
    # One logical source assignment belongs to one local EP rank. Both routing
    # paths use the same token-to-EP-rank ownership, so the declared volume is
    # per physical source rank rather than a replicated TP total. ETP groups
    # still need their own copies; they are separate expert shards.
    source_partitions = partitions
    routing_basis = routing_realization.basis if routing_realization is not None else "probability_moments"
    dispatch_row_bytes, combine_row_bytes, dispatch_quant_meta, combine_quant_meta, pack_quant = (
        moe_transport.default_exchange_contract(
            model, runtime, plan, transport, latent, ep=parallel.ep, prefix=prefix,
            stage=stage, requests=requests, pack=packing, tokens=payload_tokens,
            partitions=partitions, mode=mode))
    absorbed_routing = None
    absorbed_routing_meta = None
    if pack_quant is not None:
        absorbed_pack, retired = (
            absorb_init_routing(
                pack=packing, quantizer=pack_quant, ep=parallel.ep,
                dispatch_owns_quant=dispatch_quantizes_internally(runtime),
                runtime=runtime,
            )
            if cann_native_active(runtime) else (packing, None))
        if retired is not None:
            pack_idx = next(
                (i for i in range(len(ops) - 1, -1, -1) if ops[i].op_id == packing.op_id),
                len(ops) - 1,
            )
            packing = absorbed_pack
            ops[pack_idx] = packing
            last = packing.op_id
            absorbed_routing = packing
            absorbed_routing_meta = dict(packing.metadata)
        else:
            ops.append(pack_quant)
            last = pack_quant.op_id
    # A declared source assignment is partitioned across its physical source
    # ranks for every routing path.  The old implicit min(tp, ep) special case
    # charged each replica the full assignment, multiplying the per-source
    # egress by the partition count.  The partition is the exact participant
    # count; no coefficient or operator special case.
    exchange_partitions = source_partitions
    ep_scale = tokens * plan.top_k * (parallel.ep - 1) / parallel.ep / exchange_partitions
    dispatch_exchange_bytes, combine_exchange_bytes = ep_scale * dispatch_row_bytes, ep_scale * combine_row_bytes
    collective_meta = (("group_axis", "ep"),
                       ("comm_axis", "ep"),
                       ("comm_group_size", int(parallel.ep)),
                       ("source_assignment_partitions", source_partitions),
                       ("traffic_model", "uniform_peer_payload"), ("routing_basis", routing_basis))
    if local_rows and exchange_options["overlap"] > 0.0:
        gate_row_cut = deepep.overlap_row_cut(
            _ceil_rows(local_rows), exchange_options["overlap"])
    if parallel.ep > 1 and transport is None and exchange:
        dispatch_deps = (
            tuple(dict.fromkeys((last, mc2_mask_pad_id)))
            if (mc2_mask_pad_id is not None and not mask_pad_consumed)
            else (last,)
        )
        mask_meta = (
            (("mc2_active_mask_producer", mc2_mask_pad_id),)
            if (mc2_mask_pad_id is not None and not mask_pad_consumed)
            else ()
        )
        if mc2_mask_pad_id is not None and not mask_pad_consumed:
            mask_pad_consumed = True
        quant_meta_map = dict(dispatch_quant_meta)
        received_dtype = (
            (absorbed_routing_meta or {}).get("activation_payload_format")
            or quant_meta_map.get("payload_dtype")
            or model.activation_dtype
        )
        received_row_bytes = (
            float(dispatch_row_bytes)
            if quant_meta_map
            else float(latent) * dtype_bytes(str(received_dtype))
        )
        plain_ops, last, dispatch_overlap_id, dispatch_source, default_reorder_id = (
            moe_transport.plain_dispatch(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=dispatch_deps, mode=mode, tokens=tokens, latent=latent,
                ep=parallel.ep, collective_meta=collective_meta, dispatch_row_bytes=dispatch_row_bytes,
                dispatch_exchange_bytes=dispatch_exchange_bytes, dispatch_quant_meta=dispatch_quant_meta,
                mask_meta=mask_meta, source_traffic=source_traffic, exchange_options=exchange_options,
                exchange_factor=exchange_factor, receive_rows=receive_rows, gate_row_cut=gate_row_cut,
                received_dtype=str(received_dtype), received_row_bytes=received_row_bytes,
                needs_reorder=bool(token_partition is not None and token_partition.kind == "vllm_ascend_alltoall_tp_slice" and phys_local_experts > 1),
                phys_local_experts=phys_local_experts,
            )
        )
        ops.extend(plain_ops)
    return (packing, last, transport_scale, transport_payload, transport_quantized,
            dispatch_overlap_id, dispatch_source, gate_row_cut, absorbed_routing,
            dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
            combine_exchange_bytes, collective_meta, mask_pad_consumed,
            default_reorder_id)


def _emit_routed_activation(
    *, plan, runtime, layer_quant, activation_rows, expert_width, prefix,
    act_deps, stage, requests, model, mode, gate_segments, token_partition,
    caller, local_rows,
):
    """Build routed MoE activation op chain with ABI lowering and segment metadata."""
    gate_in_dtype = (
        str(dict(gate_segments[0].metadata).get("output_format") or gate_segments[0].dtype or model.activation_dtype)
        if gate_segments else str(model.activation_dtype)
    )
    unfuse_situ, unfuse_clipped, abi_act_meta = _activation_abi_lowering(
        plan, runtime, layer_quant, "routed_expert",
        activation_dtype=gate_in_dtype, output_dtype=model.activation_dtype,
    )
    is_eager_situ = plan.ffn_activation == "situ" and (_is_raw_eager(runtime) or unfuse_situ)
    if is_eager_situ:
        act_ops = _normalize_situ_eager_chain(
            list(situ_eager_chain(
                plan=plan, rows=activation_rows, width=expert_width,
                op_id=prefix + ".expert_act", deps=act_deps, stage=stage,
                requests=requests, dtype=gate_in_dtype, output_dtype=model.activation_dtype,
                phase=mode,
            )),
            input_dtype=gate_in_dtype,
            output_dtype=model.activation_dtype,
            unfused_bf16=bool(unfuse_situ),
        )
    elif unfuse_clipped:
        act_ops = list(_clipped_swiglu_eager_chain(
            plan=plan, rows=activation_rows, width=expert_width,
            op_id=prefix + ".expert_act", deps=act_deps, stage=stage,
            requests=requests, dtype=model.activation_dtype, phase=mode,
            recipe="grouped_swiglu",
        ))
    else:
        act_ops = [gated_activation(
            plan=plan, rows=activation_rows, width=expert_width,
            op_id=prefix + ".expert_act", deps=act_deps,
            stage=stage, requests=requests, dtype=model.activation_dtype,
            phase=mode, recipe="grouped_swiglu",
        )]
    filtered_abi_meta = (
        _strip_shipping_situ_meta(abi_act_meta)
        if is_eager_situ else abi_act_meta
    )
    act_params_meta = _activation_params_meta(plan) + filtered_abi_meta
    if act_params_meta:
        act_ops[-1] = replace(act_ops[-1], metadata=act_ops[-1].metadata + act_params_meta)
    if not is_eager_situ and not unfuse_clipped:
        act_ops[-1] = _bind_dequant_situ_quant_outputs(
            act_ops[-1], rows=activation_rows, width=expert_width,
        )
    if gate_segments:
        elided_situ_cast = is_eager_situ and act_ops[0].recipe == "situ_gate_slice"
        consumer_indices = (
            tuple(idx for idx, op in enumerate(act_ops) if op.recipe in _SITU_GATE_SLICE_RECIPES)
            if elided_situ_cast else (0,)
        )
        width_divisor = 2 if elided_situ_cast else 1
        gate_accesses = tuple({
            "producer": op.op_id,
            "output": dict(op.metadata).get("primary_output") or "output",
            "direction": "read", "position": "local",
            "storage": f"moe.act:{op.op_id}",
            "bytes": float(
                int(op.local_shape[0]) * (int(op.local_shape[1]) // width_divisor)
                * dtype_bytes(dict(op.metadata).get("output_format") or model.activation_dtype)
            ),
            "span": ((0, int(op.local_shape[0])),),
            "last_use": prefix + ".expert_down",
            "purpose": "gate_output_rows",
        } for op in gate_segments)
        segment_meta = tuple(
            (op.op_id, dict(op.metadata).get("deepep_physical_row_start"),
             dict(op.metadata).get("deepep_physical_row_stop"),
             int(op.local_shape[0]), int(op.local_shape[1]) // width_divisor)
            for op in gate_segments)
        segment_bytes = sum(
            int(op.local_shape[0]) * (int(op.local_shape[1]) // width_divisor)
            * dtype_bytes(dict(op.metadata).get("output_format") or model.activation_dtype)
            for op in gate_segments)
        for idx in consumer_indices:
            act_ops[idx] = replace(act_ops[idx], metadata=act_ops[idx].metadata + (
                ("memory_accesses", gate_accesses),
                ("activation_input_segments", segment_meta),
                ("activation_input_bytes", segment_bytes),
            ))
    activation = act_ops[-1]
    if token_partition is not None and token_partition.activation_owners:
        activation = replace(activation, metadata=activation.metadata + (
            ("activation_owners", token_partition.activation_owners),
            ("activation_tensor_rows", activation_rows),
            ("activation_capacity_basis", "declared_unmasked_tensor_capacity")))
    if caller is not None:
        activation = caller.tag_activation(activation, local_rows)
    act_ops[-1] = activation
    return act_ops, activation


def _run_routed_experts(
    ops, last, *, prefix, plan, stage, requests, model, parallel, mode, runtime,
    local_rows, active, expert_width, latent, local_experts, local_ep_rank,
    routing_realization, routing_metadata, balanced, transport, transport_scale,
    transport_payload, transport_quantized, dispatch_quant_meta, absorbed_routing,
    dispatch_overlap_id, dispatch_source, gate_row_cut, exchange_options, token_partition,
    caller, reduce_after_join, exchange=True,
):
    if not local_rows:
        return last, None, None
    from mindie_agent.sim.catalog.quant import projection_quant

    layer_quant = projection_quant(model.quant, plan)
    gate_weight = layer_quant.matrix_bytes(2 * expert_width, latent, "routed_expert") * active
    down_weight = layer_quant.matrix_bytes(latent, expert_width, "routed_expert") * active
    common = dict(stage=stage, layer=plan.index, requests=requests,
                  quant=layer_quant, category="routed_expert", phase=mode, m=_ceil_rows(local_rows))
    expert_input_deps = (last,)
    quant_producer_id = transport_quantized.op_id if transport_quantized is not None else last
    if transport is not None and parallel.ep > 1:
        if getattr(transport_payload, "reorder_op_id", None):
            expert_input_deps = (str(transport_payload),)
        else:
            # Both received quantities are real inputs. The payload already
            # waits for scale completion, but the gate retains the direct edge.
            expert_input_deps = tuple(dict.fromkeys(
                dependency for dependency in
                (transport_scale, transport_payload,
                 transport_quantized.op_id if transport_quantized is not None else None)
                if dependency))
    gate = gemm_op(
        op_id=prefix + ".expert_up", deps=expert_input_deps, n=2 * expert_width, k=latent,
        family="grouped_gemm", recipe="grouped_gate_up", weight_bytes_override=gate_weight, **common,
    )
    down = gemm_op(
        op_id=prefix + ".expert_down", deps=(prefix + ".expert_act",), n=latent, k=expert_width,
        family="grouped_gemm", recipe="grouped_down", weight_bytes_override=down_weight, **common,
    )
    # Probability moments stay fractional; explicit realization counts stay
    # integer. Both paths price active experts without reading empty banks.
    routed_kwargs = dict(
        local_rows=local_rows, active_experts=active, local_experts=local_experts,
        local_ep_rank=local_ep_rank, routing_realization=routing_realization,
        routing_metadata=routing_metadata, balanced=balanced,
    )
    gate = routed_expert_work(gate, n=2 * expert_width, k=latent,
                              weights=gate_weight, weight_kind="gate_up", **routed_kwargs)
    down = routed_expert_work(down, n=latent, k=expert_width,
                              weights=down_weight, weight_kind="down", **routed_kwargs)
    if dispatch_quant_meta and transport is None:
        absorbed_meta = ((("activation_scale_producer", absorbed_routing.op_id),
                          ("activation_quantization_kernel", "aclnnMoeInitRoutingV3"))
                         if absorbed_routing is not None else ())
        gate = replace(gate, metadata=gate.metadata + (
            ("activation_producer", "explicit_transport_quantization"),
            ("activation_payload_producer", last),
            *absorbed_meta,
        ))
    if transport is not None:
        gate = bind_transport_gate(
            gate, down, transport=transport, latent=latent,
            local_rows=local_rows,
            payload=str(transport_payload) if transport_payload else quant_producer_id,
            scale=transport_scale or quant_producer_id)
    allow_up_split = not bool((getattr(runtime, "kernels", None) or {}).get("lowerings"))
    activation_rows = (
        token_partition.activation_tensor_rows
        if token_partition is not None and token_partition.activation_tensor_rows
        else (local_rows if caller is None else caller.activation_rows()))
    gate_ops, gate_last = split_deepep_up_overlap(
        gate, exchange_options, dispatch_overlap_id=dispatch_overlap_id,
        allow_split=allow_up_split, active_rows=activation_rows,
        source_contract=dispatch_source,
        row_cut=gate_row_cut, activation_id=prefix + ".expert_act")
    gate_segments = tuple(op for op in gate_ops if op.family == "grouped_gemm")
    act_deps = tuple(op.op_id for op in gate_segments) or (gate_last,)
    act_ops, activation = _emit_routed_activation(
        plan=plan, runtime=runtime, layer_quant=layer_quant,
        activation_rows=activation_rows, expert_width=expert_width,
        prefix=prefix, act_deps=act_deps, stage=stage, requests=requests,
        model=model, mode=mode, gate_segments=gate_segments,
        token_partition=token_partition, caller=caller, local_rows=local_rows,
    )
    down = _bind_explicit_quantized_consumer(down, activation)
    ops.extend((*gate_ops, *act_ops, down))
    declare_gate_up_fusion_group(
        ops=ops, runtime=runtime, prefix=prefix, activation=activation,
        gate_ops=gate_ops, gate=gate, down=ops[-1],
        local_experts=local_experts, latent=latent,
        expert_width=expert_width, routing_metadata=routing_metadata,
        model=model)
    down_ops, down_mid_id, last = split_deepep_down_overlap(
        ops.pop(), exchange_options, has_combine=(parallel.ep > 1 and exchange))
    down_column_split = (
        (int(down_ops[0].local_shape[1]), int(down_ops[1].local_shape[1]))
        if len(down_ops) == 2 else None
    )
    ops.extend(down_ops)
    if parallel.etp > 1 and not reduce_after_join:
        reduce = replace(
            comm_op(
                op_id=prefix + ".expert_reduce", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, family="allreduce", phase=mode, recipe="expert_tensor_reduce",
                link_bytes=2 * (parallel.etp - 1) / parallel.etp * local_rows * latent
                           * dtype_bytes(model.activation_dtype),
                shape=(_ceil_rows(local_rows), latent),
                metadata=(("group_axis", "etp"), ("comm_axis", "etp"),
                          ("comm_group_size", int(parallel.etp))),
            ),
            dtype=model.activation_dtype,
        )
        ops.append(reduce)
        last = reduce.op_id
        down_mid_id = reduce.op_id
    return last, down_mid_id, down_column_split


def _emit_combine_stages(
    ops, combine_stages, *, last, down_mid_id, dispatch_overlap_id,
    exchange_options, down_column_split,
):
    """Append causal 1-stage or 2-stage DeepEP combine ops with column overlap."""
    overlap_deps = tuple(dict.fromkeys(
        dep for dep in (down_mid_id, dispatch_overlap_id) if dep
    ))
    if len(combine_stages) == 2:
        intra_c, inter_c = combine_stages
        intra_ops, intra_last = split_deepep_combine_overlap(
            intra_c, exchange_options, overlap_deps=overlap_deps,
            main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id,
            column_split=down_column_split)
        ops.extend(intra_ops)
        if len(intra_ops) == 2:
            inter_ops, last = split_deepep_combine_overlap(
                inter_c, exchange_options,
                overlap_deps=(intra_ops[0].op_id,),
                main_deps=(intra_last,),
                dispatch_overlap_id=dispatch_overlap_id,
                column_split=down_column_split)
            ops.extend(inter_ops)
            return last
        inter_final = replace(inter_c, deps=(intra_last,))
        ops.append(inter_final)
        return inter_final.op_id
    combine_ops, last = split_deepep_combine_overlap(
        combine_stages[0], exchange_options, overlap_deps=overlap_deps,
        main_deps=(last,), dispatch_overlap_id=dispatch_overlap_id,
        column_split=down_column_split)
    ops.extend(combine_ops)
    return last


def _combine_routed_outputs(
    ops, packing, last, *, prefix, plan, stage, requests, model, parallel, mode,
    exchange, transport, transport_rows, transport_payload, latent, hidden, tokens,
    partitions, combine_exchange_bytes, collective_meta, combine_quant_meta,
    source_traffic, combine_row_bytes, exchange_factor, exchange_options,
    down_mid_id, dispatch_overlap_id, weights_producer, weight_dtype, weight_bytes,
    routing_metadata, routing_realization, local_rows, absorbed_routing, caller,
    token_partition, full_tokens, receive_rows=None, down_column_split=None,
    default_reorder_id=None,
):
    if parallel.ep > 1 and exchange:
        phys_local_experts = _physical_local_experts(plan, parallel)
        if transport is not None:
            unorder = moe_transport.combine_unorder(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=last, transport=transport, rows=transport_rows,
                width=latent, ep=parallel.ep, mode=mode,
                payload_dispatch=transport_payload, receive_rows=receive_rows,
                local_experts=phys_local_experts)
            if unorder is not None:
                ops.append(unorder)
                last = unorder.op_id
                down_mid_id = unorder.op_id
            combine = moe_transport.combine(
                prefix=prefix, plan=plan, stage=stage, requests=requests,
                deps=last, transport=transport, rows=transport_rows, width=latent,
                ep=parallel.ep, partitions=partitions,
                mode=mode, payload_dispatch=transport_payload)
        else:
            if default_reorder_id is not None:
                unorder = moe_transport.combine_unorder(
                    prefix=prefix, plan=plan, stage=stage, requests=requests,
                    deps=last, transport=None, rows=tokens * plan.top_k,
                    width=latent, ep=parallel.ep, mode=mode,
                    payload_dispatch=None, receive_rows=receive_rows,
                    local_experts=phys_local_experts,
                    reorder_op_id=default_reorder_id,
                    return_dtype=model.activation_dtype)
                if unorder is not None:
                    ops.append(unorder)
                    last = unorder.op_id
                    down_mid_id = unorder.op_id
            combine = moe_transport.plain_combine(
                prefix=prefix, plan=plan, stage=stage, requests=requests, deps=last, mode=mode, tokens=tokens,
                latent=latent, ep=parallel.ep, collective_meta=collective_meta, combine_row_bytes=combine_row_bytes,
                combine_exchange_bytes=combine_exchange_bytes, combine_quant_meta=combine_quant_meta,
                source_traffic=source_traffic, activation_dtype=model.activation_dtype,
            )
        combine_stages = scale_exchange_stages(
            combine, exchange_factor * exchange_options["eplb"],
            exchange_options, ep=parallel.ep, top_k=plan.top_k, is_combine=True,
            num_experts=plan.num_experts)
        last = _emit_combine_stages(
            ops, combine_stages, last=last, down_mid_id=down_mid_id,
            dispatch_overlap_id=dispatch_overlap_id,
            exchange_options=exchange_options, down_column_split=down_column_split,
        )
    unpack_inputs = tuple(dict.fromkeys(
        (last, packing.op_id) + ((weights_producer,) if weights_producer is not None else ())))
    unpack_metadata = [
        ("payload_producer", last), ("inverse_index_producer", packing.op_id),
        ("topk_weights_producer", weights_producer), ("input_layout", "expert_grouped"),
        ("topk_ids_dtype", "int32"),
        ("router_weight_dtype", weight_dtype if weights_producer is not None else None),
        ("has_expert_map", False), ("apply_router_weight_on_input", False),
        ("ep_degree", parallel.ep),
        ("semantic_effects", ("moe_weighted_unpermute",)),
        *routing_metadata,
    ]
    if routing_realization is not None:
        unpack_metadata.append(("input_rows", int(local_rows)))
    act_bytes = dtype_bytes(model.activation_dtype)
    unpack_extra = None
    if caller is not None:
        unpack_read, unpack_write, unpack_ops = caller.unpack_work(
            tokens=tokens, latent=latent, local_rows=local_rows,
            weight_bytes=weight_bytes, act_bytes=act_bytes)
        unpack_extra = caller.unpack_metadata(local_rows, weight_dtype)
    else:
        inverse_index_bytes = tokens * plan.top_k * dtype_bytes(INVERSE_INDEX_DTYPE)
        unpack_metadata.extend((("inverse_index_dtype", INVERSE_INDEX_DTYPE),
                                ("inverse_index_bytes", float(inverse_index_bytes))))
        unpack_read, unpack_write, unpack_ops = kernel_moe_token_unpermute_work(
            tokens=tokens,
            top_k=plan.top_k,
            latent=latent,
            local_rows=float(tokens * plan.top_k),
            weight_bytes=weight_bytes,
            act_bytes=act_bytes,
            allocated_rows=tokens * plan.top_k,
            include_inverse_index=True,
        )
    unpermute = vector_op(
        op_id=prefix + ".unpack", deps=unpack_inputs, stage=stage, layer=plan.index,
        requests=requests, elements=tokens * latent, ops_per_element=2 * plan.top_k,
        vector_ops_override=unpack_ops,
        dtype=model.activation_dtype, family="routing", phase=mode, recipe="route_unpack",
        read_bytes_override=unpack_read, write_bytes_override=unpack_write,
        shape=(tokens, plan.top_k, latent),
        metadata=tuple(unpack_metadata) + (unpack_extra or ()),
    )
    ops.append(unpermute)
    last = unpermute.op_id
    if latent != hidden and tokens:
        if plan.expert_latent_norm_position == "post":
            latent_norm = _latent_norm(
                prefix, last, stage, plan, requests, tokens, latent, model, mode)
            ops.append(latent_norm)
            last = latent_norm.op_id
        from mindie_agent.sim.catalog.quant import projection_quant

        projection = gemm_op(
            op_id=prefix + ".latent_up", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, m=tokens, n=hidden, k=latent,
            quant=projection_quant(model.quant, plan),
            category="latent_moe", phase=mode, family="projection", recipe="latent_projection",
        )
        ops.append(projection)
        last = projection.op_id
    routed_tokens = tokens
    if token_partition:
        gathered = token_partition.finalize(
            prefix=prefix, source=last, width=hidden, stage=stage, layer=plan.index,
            requests=requests, phase=mode, dtype=model.activation_dtype)
        ops.extend(gathered)
        last, tokens = gathered[-1].op_id, full_tokens
    return last, tokens, routed_tokens


def _join_routed_and_shared(
    ops, last, *, prefix, plan, stage, requests, model, parallel, mode, runtime,
    deps, tokens, hidden, sequence_plan, overlap_shared, reduce_after_join, caller,
):
    if plan.num_shared_experts and tokens:
        shared_dp = bool(dict(runtime.metadata).get("enable_shared_expert_dp", False)) if runtime is not None else False
        shared_input, shared_tokens, shared_prefix = deps, tokens, []
        if sequence_plan and not shared_dp:
            from .sharding.sequence_parallel import (
                allgather,
                emit_reduce_scatter_pad,
                reduce_scatter,
            )
            gathered = allgather(
                plan=sequence_plan, op_id=prefix + ".shared.sp_gather", deps=(deps,),
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                width=hidden, dtype=model.activation_dtype)
            shared_prefix.append(gathered)
            shared_tokens = (
                sequence_plan.valid_global
                if (sequence_plan.padding == "right_to_tp"
                    and 0 < sequence_plan.valid_global < sequence_plan.tokens_global)
                else sequence_plan.tokens_global
            )
            shared_input = gathered.op_id
        shared, shared_last = dense(
            prefix=prefix + ".shared", plan=replace(
                plan,
                intermediate_size=(plan.shared_intermediate_size
                                   or plan.num_shared_experts * plan.moe_intermediate_size),
                # The shared expert declares its own clamp scalar; an absent
                # shared limit inherits the routed-expert declaration.
                swiglu_limit=(plan.swiglu_shared_limit or plan.swiglu_limit)),
            deps=shared_input, stage=stage, requests=requests, tokens=tokens if shared_dp else shared_tokens, model=model,
            parallel=replace(parallel, tp=1) if shared_dp else parallel, mode=mode, category="shared_expert",
            runtime=runtime, reduce_output=not reduce_after_join and sequence_plan is None,
        )
        shared = shared_prefix + shared
        if sequence_plan and not shared_dp:
            scatter_deps = (shared_last,)
            shared_pad = emit_reduce_scatter_pad(
                plan=sequence_plan, op_id=prefix + ".shared.sp_scatter.pad",
                deps=scatter_deps, stage=stage, layer=plan.index,
                requests=requests, phase=mode, width=hidden,
                dtype=model.activation_dtype, source_rows=shared_tokens,
                target_rows=sequence_plan.tokens_global,
            )
            if shared_pad is not None:
                shared.append(shared_pad)
                scatter_deps = (shared_pad.op_id,)
            scattered = reduce_scatter(
                plan=sequence_plan, op_id=prefix + ".shared.sp_scatter", deps=scatter_deps,
                stage=stage, layer=plan.index, requests=requests, phase=mode,
                width=hidden, dtype=model.activation_dtype)
            shared.append(scattered)
            shared_last = scattered.op_id
        if plan.shared_expert_gate:
            from mindie_agent.sim.catalog.quant import projection_quant

            gate = gemm_op(
                op_id=prefix + ".shared_gate", deps=(deps,), stage=stage, layer=plan.index,
                requests=requests, m=tokens, n=1, k=hidden,
                quant=projection_quant(model.quant, plan),
                category="router", phase=mode, recipe="shared_gate", family="router")
            applied = vector_op(
                op_id=prefix + ".shared_gate_apply", deps=(shared_last, gate.op_id),
                stage=stage, layer=plan.index, requests=requests, elements=tokens * hidden,
                ops_per_element=2, dtype=model.activation_dtype, family="elementwise",
                phase=mode, recipe="shared_gate_apply")
            shared.extend((gate, applied))
            shared_last = applied.op_id
        if overlap_shared:
            shared = [replace(op, stream="shared_stream") for op in shared]
        ops.extend(shared)
        join = vector_op(
            op_id=prefix + ".join", deps=(last, shared_last), stage=stage, layer=plan.index,
            requests=requests, elements=tokens * hidden, ops_per_element=1,
            dtype=model.activation_dtype, family="elementwise", phase=mode, recipe="expert_add",
            shape=(tokens, hidden),
            read_bytes_override=2 * tokens * hidden * dtype_bytes(model.activation_dtype),
            write_bytes_override=tokens * hidden * dtype_bytes(model.activation_dtype),
            metadata=(("input_tensor_count", 2),),
        )
        ops.append(join)
        last = join.op_id
    if reduce_after_join and parallel.tp > 1 and tokens:
        reduction = replace(
            comm_op(
                op_id=prefix + ".moe_output_reduce", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, family="allreduce", phase=mode, recipe="moe_output_reduce",
                link_bytes=2 * (parallel.tp - 1) / parallel.tp * tokens * hidden
                           * dtype_bytes(model.activation_dtype),
                shape=(tokens, hidden),
                metadata=(("group_axis", "tp"), ("steps", 2 * (parallel.tp - 1)),
                          ("reduction_boundary", "token_rows_after_routed_shared_join")),
            ),
            dtype=model.activation_dtype,
        )
        if caller is not None:
            reduction = caller.tag_reduce(reduction)
        ops.append(reduction)
        last = reduction.op_id
    return last


def alltoall(*, prefix, plan, deps, stage, requests, tokens, model, parallel, mode,
        global_tokens=None, routing=RoutingPolicy(), routing_realization=None,
        overlap_shared=False, runtime=None, reduce_after_join=False, sequence_plan=None,
        caller=None, sp_tokens=None, features=None,
        source_rows_by_replica=None, destination_rows_by_rank=None,
        ep_owner=None, price_owner=None, tp_lane=None, **_):
    validate_m10_moe_activation_legality(plan)
    pre_sp_tokens = tokens
    if sp_tokens is not None:
        tokens = sp_tokens
    exchange = caller is None or caller.exchange
    reduce_after_join = reduce_after_join or (caller is not None and caller.reduce_after_join)
    hidden = model.hidden_size
    token_partition = moe_token_partition.select(
        runtime, parallel=parallel, plan=plan, model=model, tokens=tokens,
        sequence_plan=sequence_plan, reduce_after_join=reduce_after_join)
    full_tokens = tokens
    latent = plan.expert_latent_size or hidden
    expert_width = math.ceil(plan.moe_intermediate_size / parallel.etp)
    transport = moe_transport.select(runtime, layer_scope=plan.scope)
    if transport is not None:
        if getattr(runtime, "moe_recipe", "alltoall") not in {"alltoall", "tp_join_reduce"}:
            raise ModelingError("moe_transport_requires_alltoall_recipe")
        # Reject incompatible expert representations before building any graph.
        moe_transport.validate_contract(model, plan, transport)
    overlap_shared, runtime = _resolve_alltoall_moe_route(
        model, plan, parallel, runtime, overlap_shared=bool(overlap_shared),
    )
    group_tokens = global_tokens if global_tokens is not None else pre_sp_tokens
    (routing_realization, local_rows, active, routing_metadata, partitions,
     local_experts, local_ep_rank, receive_rows, runtime_routing, has_slots,
     balanced, destination_rows) = _route_expert_rows(
        plan, model, parallel, runtime, routing, routing_realization,
        caller=caller, token_partition=token_partition, sequence_plan=sequence_plan,
        group_tokens=group_tokens, ep_owner=ep_owner, price_owner=price_owner,
    )
    (ops, packing, last, tokens, weight_dtype, weight_bytes, weights_producer,
     exchange_options, exchange_factor, source_traffic, payload_tokens,
     transport_rows, transport_histogram_gather) = _pack_routed_inputs(
        prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        deps=deps, tokens=tokens, full_tokens=full_tokens, hidden=hidden, latent=latent,
        transport=transport, token_partition=token_partition, sequence_plan=sequence_plan,
        routing_realization=routing_realization, local_rows=local_rows, partitions=partitions,
        caller=caller, routing_metadata=routing_metadata, ep_owner=ep_owner,
        tp_lane=tp_lane,
    )
    mc2_mask_pad_id = None
    # Only emit mc2_mask_pad when an EP dispatch/transport consumer will actually receive it.
    if (parallel.ep > 1 and (transport is not None or exchange)
            and sequence_plan is not None and sequence_plan.mc2_active_mask_active):
        from .sharding.sequence_parallel import emit_mc2_mask_pad
        mask_pad = emit_mc2_mask_pad(
            plan=sequence_plan, op_id=prefix + ".mc2_mask_pad", deps=(deps,),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
        )
        if mask_pad is not None:
            ops.append(mask_pad)
            mc2_mask_pad_id = mask_pad.op_id
    (packing, last, transport_scale, transport_payload, transport_quantized,
     dispatch_overlap_id, dispatch_source, gate_row_cut, absorbed_routing,
     dispatch_quant_meta, combine_quant_meta, combine_row_bytes,
     combine_exchange_bytes, collective_meta, _mask_pad_consumed,
     default_reorder_id) = _dispatch_routed_inputs(
        ops, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        transport=transport, transport_rows=transport_rows,
        transport_histogram_gather=transport_histogram_gather, latent=latent,
        tokens=tokens, payload_tokens=payload_tokens, partitions=partitions,
        routing_realization=routing_realization, source_traffic=source_traffic,
        exchange=exchange, exchange_options=exchange_options, exchange_factor=exchange_factor,
        local_rows=local_rows, receive_rows=receive_rows,
        mc2_mask_pad_id=mc2_mask_pad_id,
        token_partition=token_partition,
    )
    last, down_mid_id, down_column_split = _run_routed_experts(
        ops, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        local_rows=local_rows, active=active, expert_width=expert_width, latent=latent,
        local_experts=local_experts, local_ep_rank=local_ep_rank,
        routing_realization=routing_realization, routing_metadata=routing_metadata,
        balanced=balanced, transport=transport, transport_scale=transport_scale,
        transport_payload=transport_payload, transport_quantized=transport_quantized,
        dispatch_quant_meta=dispatch_quant_meta, absorbed_routing=absorbed_routing,
        dispatch_overlap_id=dispatch_overlap_id, dispatch_source=dispatch_source,
        gate_row_cut=gate_row_cut, exchange_options=exchange_options,
        token_partition=token_partition, caller=caller, reduce_after_join=reduce_after_join,
        exchange=exchange,
    )
    last, tokens, routed_tokens = _combine_routed_outputs(
        ops, packing, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, exchange=exchange, transport=transport,
        transport_rows=transport_rows, transport_payload=transport_payload, latent=latent,
        hidden=hidden, tokens=tokens, partitions=partitions,
        combine_exchange_bytes=combine_exchange_bytes, collective_meta=collective_meta,
        combine_quant_meta=combine_quant_meta, source_traffic=source_traffic,
        combine_row_bytes=combine_row_bytes, exchange_factor=exchange_factor,
        exchange_options=exchange_options, down_mid_id=down_mid_id,
        dispatch_overlap_id=dispatch_overlap_id, weights_producer=weights_producer,
        weight_dtype=weight_dtype, weight_bytes=weight_bytes, routing_metadata=routing_metadata,
        routing_realization=routing_realization, local_rows=local_rows,
        absorbed_routing=absorbed_routing, caller=caller, token_partition=token_partition,
        full_tokens=full_tokens, receive_rows=receive_rows,
        down_column_split=down_column_split,
        default_reorder_id=default_reorder_id,
    )
    last = _join_routed_and_shared(
        ops, last, prefix=prefix, plan=plan, stage=stage, requests=requests,
        model=model, parallel=parallel, mode=mode, runtime=runtime,
        deps=deps, tokens=tokens, hidden=hidden, sequence_plan=sequence_plan,
        overlap_shared=overlap_shared, reduce_after_join=reduce_after_join, caller=caller,
    )
    if (has_slots and runtime is not None and int(plan.num_experts) > 0
            and routed_tokens > 0):
        # Redundant physical copies change residency and active weight reads,
        # never logical assignments or aggregate FLOPs. Bind the exact
        # per-owner slot bytes after routing and before native graph lowering.
        slot_barrier: bool | str = (
            ("rank" if (ep_owner is not None and bool(getattr(parallel, "ep_spans_dp", False))) else True)
            if (price_owner is None and routing_realization is None)
            else False
        )
        ops = bind_expert_slots(
            ops, model=model, plan=plan, parallel=parallel, routing=routing,
            runtime_routing=runtime_routing, routing_realization=routing_realization,
            group_tokens=group_tokens, expert_width=expert_width, latent=latent,
            barrier=slot_barrier)
        ops = _rescale_deepep_slot_weights(ops)
    if overlap_shared:
        ops = reorder_overlapped_shared(ops)
    from mindie_agent.sim.prediction.operators.mc2.mc2_graph import lower as lower_native_mc2
    ops = lower_native_mc2(
        ops, runtime=runtime, prefix=prefix, tokens=routed_tokens, top_k=plan.top_k,
        width=latent, experts=plan.num_experts, ep=parallel.ep,
        source_partitions=partitions, received_assignments=local_rows,
        dtype=model.activation_dtype, source_routing=source_traffic,
        valid_tokens=payload_tokens, features=features,
        source_rows_by_replica=source_rows_by_replica,
        destination_rows_by_rank=destination_rows,
        phase=mode, tp_scale=(sequence_plan.tp if sequence_plan is not None else 1))
    ops, last = _absorb_redundant_mc2_unpack(
        ops, last, prefix=prefix, runtime=runtime, parallel=parallel,
        transport=transport, caller=caller)
    return ops, last


def _combine_bound_to_mc2(combine, combine_meta: dict) -> bool:
    """True when a combine op is explicitly bound to ``MoeDistributeCombine*``."""
    group = combine_meta.get("device_kernel_group")
    group_kernel = str(group.get("kernel") or "") if isinstance(group, dict) else ""
    binding = getattr(combine, "kernel_binding", None)
    bind_kernel = (
        str(binding.get("kernel_id") or "")
        if isinstance(binding, dict)
        else str(getattr(binding, "kernel_id", "") or "")
    )
    candidates = (
        str(combine_meta.get("native_kind") or ""),
        str(combine_meta.get("native_kernel") or ""),
        group_kernel,
        bind_kernel,
    )
    return any("MoeDistributeCombine" in cand for cand in candidates)


def _absorb_redundant_mc2_unpack(ops, last, *, prefix, runtime, parallel, transport, caller):
    """Omit trailing route_unpack when MC2 combine returns weighted unpermuted output."""
    if parallel.ep <= 1 or transport is not None:
        return ops, last
    by_id = {op.op_id: op for op in ops}
    combine = by_id.get(prefix + ".combine")
    unpack = by_id.get(prefix + ".unpack")
    if combine is None or unpack is None or unpack.recipe != "route_unpack":
        return ops, last
    meta = dict(getattr(runtime, "metadata", ()) or ()) if runtime is not None else {}
    comm_mode = str(meta.get("moe_comm_mode") or "").strip().lower()
    combine_meta = dict(combine.metadata)
    is_mc2_combine = (
        _combine_bound_to_mc2(combine, combine_meta)
        or (
            caller is None
            and (
                getattr(runtime, "moe_recipe", "") == "mc2"
                or comm_mode == "mc2"
            )
        )
    )
    if not is_mc2_combine:
        return ops, last
    pack_id = prefix + ".pack"
    extra_deps = tuple(d for d in unpack.deps if d not in {combine.op_id, pack_id})
    merged_deps = tuple(dict.fromkeys((*combine.deps, *extra_deps)))
    combine_meta["absorbs_route_unpack"] = True
    combine_meta["semantic_effects"] = (
        "moe_fused_combine", "moe_reverse_transport", "moe_weighted_unpermute",
    )
    combine_meta["moe_transport_kind"] = "mc2"
    merged_combine = replace(combine, deps=merged_deps, metadata=tuple(combine_meta.items()))
    rebuilt = []
    for op in ops:
        if op.op_id == unpack.op_id:
            continue
        if op.op_id == combine.op_id:
            rebuilt.append(merged_combine)
            continue
        if unpack.op_id in op.deps:
            rebuilt.append(replace(
                op, deps=tuple(combine.op_id if d == unpack.op_id else d for d in op.deps)))
        else:
            rebuilt.append(op)
    return rebuilt, (combine.op_id if last == unpack.op_id else last)


def _resolve_tp_lane(*, tp: int, tp_lane=None, ep_owner=None, parallel=None) -> int:
    if tp <= 0:
        return 0
    if tp_lane is not None:
        return int(tp_lane) % tp
    if ep_owner is None:
        return 0
    rank_table = getattr(parallel, "rank_table", None) if parallel is not None else None
    if rank_table:
        lanes = {
            int(group[int(ep_owner)]) % tp
            for group in rank_table
            if 0 <= int(ep_owner) < len(group)
        }
        if len(lanes) == 1:
            return next(iter(lanes))
    return int(ep_owner) % tp


def source_issuance(*, routing_realization, token_partition, sequence_plan,
                    plan, tokens, full_tokens, ep_owner=None, tp_lane=None,
                    parallel=None):
    """Declared source-traffic view and the rows this owner really issues."""
    source_traffic = (
        routing_realization if getattr(routing_realization, "basis", "")
        in {"source_force_eplb_masked_integer_counts",
            "explicit_token_routing_integer"} else
        token_partition.expected_traffic(plan.top_k)
        if token_partition and token_partition.allocated_rows != full_tokens else None)
    if sequence_plan is not None and sum(sequence_plan.valid_per_tp) == 0:
        # This representative owns physical TP/EP participants but no valid
        # source row.  Keep their control/dummy participation; suppress only
        # the payload cell in the ordinary source ledger.
        issued = 0
    elif token_partition is not None:
        # An explicit TP caller owns this slice's actual outgoing rows.
        local_rank = _resolve_tp_lane(
            tp=token_partition.tp, tp_lane=tp_lane,
            ep_owner=ep_owner, parallel=parallel,
        )
        issued = token_partition.valid_per_rank[local_rank]
    elif source_traffic is not None:
        # A source-mask / exact token ledger owns its valid outgoing rows.
        issued = source_traffic.valid_local_tokens
    elif (sequence_plan is not None
          and sequence_plan.padding == "right_to_tp"
          and routing_realization is None
          and sequence_plan.valid_per_tp
          and 0 < sequence_plan.valid_global < sequence_plan.tokens_global):
        local_rank = _resolve_tp_lane(
            tp=sequence_plan.tp, tp_lane=tp_lane,
            ep_owner=ep_owner, parallel=parallel,
        )
        issued = sequence_plan.valid_per_tp[local_rank]
    else:
        # Ordinary balanced and probability plans route the physical graph
        # rows, including full-capture padding.  ``valid_local_tokens`` is a
        # separate logical-valid statistic and must not shrink that plan.
        issued = tokens
    return source_traffic, issued


def reorder_overlapped_shared(ops):
    """Place the shared-expert stream before the first dispatch collective or consumer."""
    shared_ops = [op for op in ops if op.stream == "shared_stream"]
    if not shared_ops:
        return ops
    routed = [op for op in ops if op.stream != "shared_stream"]
    shared_ids = {op.op_id for op in shared_ops}
    shared_ext_deps = {
        dep for op in shared_ops for dep in op.deps if dep not in shared_ids
    }
    first_consumer = next(
        (index for index, op in enumerate(routed)
         if any(dep in shared_ids for dep in op.deps)),
        len(routed),
    )
    last_producer = max(
        (index for index, op in enumerate(routed) if op.op_id in shared_ext_deps),
        default=-1,
    )
    if last_producer >= first_consumer:
        return ops
    dispatch_index = next(
        (index for index, op in enumerate(routed)
         if op.recipe == "expert_dispatch" or op.family == "alltoall"),
        len(routed),
    )
    insert_index = max(last_producer + 1, min(dispatch_index, first_consumer))
    return routed[:insert_index] + shared_ops + routed[insert_index:]


DEFAULT_MC2_CHUNKS = 4


def _partition_explicit_token_routing(realization, count: int) -> tuple:
    """Split an ``ExplicitTokenRouting`` into ``count`` disjoint per-chunk slices.

    Slices each source owner's tokens front-loaded (``n // count + (i < n % count)``)
    so every rank's per-chunk ``valid_local_tokens`` aligns with ``chunked_mc2``'s
    scheduled ``local = tokens // count + (i < tokens % count)`` rows while
    conserving ``expert_rows``, ``rank_expert_rows``, and ``peer_assignments``.
    """
    by_owner: dict[int, list[int]] = {}
    for tok_idx, owner in enumerate(realization.source_owners):
        by_owner.setdefault(int(owner), []).append(tok_idx)
    chunk_indices: list[list[int]] = [[] for _ in range(count)]
    for owner in sorted(by_owner):
        indices = by_owner[owner]
        base, rem = divmod(len(indices), count)
        pos = 0
        for chunk_idx in range(count):
            take = base + int(chunk_idx < rem)
            if take:
                chunk_indices[chunk_idx].extend(indices[pos:pos + take])
                pos += take
    ep = len(realization.peer_assignments)
    num_experts = len(realization.expert_rows)
    bank_widths = tuple(len(row) for row in realization.rank_expert_rows)
    total_tokens = realization.tokens
    has_req_ids = len(realization.request_ids) == total_tokens
    has_qpos = len(realization.query_positions) == total_tokens
    chunks_out = []
    for raw_idxs in chunk_indices:
        idxs = sorted(raw_idxs)
        chunk_topk = tuple(realization.topk_ids[i] for i in idxs)
        chunk_owners = tuple(realization.source_owners[i] for i in idxs)
        expert_rows = [0] * num_experts
        rank_expert_rows = [[0] * width for width in bank_widths]
        peer_assignments = [[0] * ep for _ in range(ep)]
        for src, experts in zip(chunk_owners, chunk_topk):
            for expert in experts:
                expert_rows[expert] += 1
                dst, bank = realization.expert_placement[expert]
                rank_expert_rows[dst][bank] += 1
                peer_assignments[src][dst] += 1
        chunks_out.append(replace(
            realization,
            tokens=len(idxs),
            topk_ids=chunk_topk,
            source_owners=chunk_owners,
            expert_rows=tuple(expert_rows),
            rank_expert_rows=tuple(tuple(row) for row in rank_expert_rows),
            peer_assignments=tuple(tuple(row) for row in peer_assignments),
            request_ids=(tuple(realization.request_ids[i] for i in idxs)
                         if has_req_ids else realization.request_ids),
            query_positions=(tuple(realization.query_positions[i] for i in idxs)
                             if has_qpos else realization.query_positions),
        ))
    return tuple(chunks_out)


def _partition_mc2_routing_realization(realization, count: int) -> tuple:
    """Partition an explicit routing realization across ``count`` MC2 chunks."""
    if realization is None or count <= 1:
        return (realization,) * count
    if getattr(realization, "basis", "") == "explicit_token_routing_integer":
        return _partition_explicit_token_routing(realization, count)
    topk_ids = getattr(realization, "topk_ids", None)
    if topk_ids is not None and getattr(realization, "basis", "") == "declared_integer_counts":
        num_experts = len(realization.expert_rows)
        total = len(topk_ids)
        chunks_out = []
        offset = 0
        for idx in range(count):
            take = total // count + int(idx < total % count)
            part_topk = tuple(topk_ids[offset:offset + take])
            offset += take
            counts = [0] * num_experts
            for experts in part_topk:
                for expert in experts:
                    counts[expert] += 1
            chunks_out.append(replace(
                realization, tokens=len(part_topk),
                expert_rows=tuple(counts), topk_ids=part_topk,
            ))
        return tuple(chunks_out)
    raise ModelingError("mc2_chunking_requires_explicit_token_routing_realization")


def chunked_mc2(*, prefix, tokens, global_tokens=None, chunks=DEFAULT_MC2_CHUNKS, **kwargs):
    """Finite dispatch/compute/combine chunks with separate ordered streams."""
    group = tokens if global_tokens is None else global_tokens
    count = min(chunks, max(1, group))
    realization = kwargs.get("routing_realization")
    has_explicit_source = (
        getattr(realization, "basis", "") == "explicit_token_routing_integer"
    )
    if global_tokens is not None and not has_explicit_source and (tokens % count or group % count):
        # Dividing the cohort total and then dividing each source are not
        # interchangeable at chunk tails. No source partition was supplied.
        raise ModelingError("mc2_cross_dp_tails_require_per_source_chunk_partitions")
    chunk_realizations = _partition_mc2_routing_realization(realization, count)
    ops, completions = [], []
    for index in range(count):
        local = tokens // count + int(index < tokens % count)
        chunk_realization = chunk_realizations[index]
        global_local = (
            chunk_realization.tokens
            if has_explicit_source
            else group // count + int(index < group % count)
        )
        chunk_kwargs = {**kwargs, "routing_realization": chunk_realization}
        part, last = alltoall(prefix=f"{prefix}.chunk{index}", tokens=local,
                              global_tokens=global_local, **chunk_kwargs)
        phase = "prepare"
        for op in part:
            if op.recipe == "expert_dispatch":
                phase = "dispatch"
            elif op.family == "grouped_gemm":
                phase = "experts"
            elif op.recipe == "expert_combine":
                phase = "combine"
            elif op.recipe == "route_unpack":
                phase = "finish"
            target_stream = (op.stream if op.stream == "shared_stream"
                             else f"mc2:{phase}")
            ops.append(replace(op, stream=target_stream))
        completions.append(last)
    joined = barrier_op(
        op_id=prefix + ".chunks_complete", deps=tuple(completions),
        stage=kwargs["stage"], layer=kwargs["plan"].index,
        requests=kwargs["requests"], phase=kwargs["mode"], recipe="mc2_join",
        shape=(tokens, kwargs["model"].hidden_size))
    ops.append(joined)
    return ops, joined.op_id


MOE_RECIPES = {"alltoall": alltoall, "mc2": chunked_mc2, "tp_join_reduce": tp_join_reduce,
               "local_expert_reduce": local_expert_reduce_recipe}


def moe(*, moe_recipe="alltoall", mc2_chunks=4, **kwargs):
    return MOE_RECIPES[moe_recipe](chunks=mc2_chunks, **kwargs)


FFN_BUILDERS = {"dense": dense, "moe": moe}
