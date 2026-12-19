# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""FFN projection, activation and matrix quantization contracts.

[Role] Resolve typed linear plans and epilogue bindings shared by dense,
  routed and shared experts.
[Invariants] Respect explicit presets, per-projection overrides and checkpoint
  formats before emitting a matrix or deciding on a communication path.
[Timeouts & Locks] In-memory policy evaluation.
[Side-Effect Policy] No graph or runtime mutations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.catalog.quant import (
    lookup_quant_recipe,
    projection_quant,
)
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
)
from mindie_agent.sim.ir.logical_graph import TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpQuantContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixEpilogueContract,
)
from mindie_agent.sim.ir.op_enums import (
    TensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    DynamicQuantParams,
    infer_quant_outputs,
    quant_output_contract,
)
from mindie_agent.sim.resolve.contracts import (
    MoeMechanismPolicy,
    QuantRequest,
    has_checkpoint_quantization,
)
from mindie_agent.sim.resolve.scenario import detect_checkpoint_quant_mismatch
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .common import ReplicaBuildContext
from .quantization import (
    ActivationQuant,
    DtypeAlias,
    Int8WeightMetadata,
    LinearMethod,
    Projection,
    ProjectionRole,
    QuantPreset,
    QuantSource,
    match_curated_quant_spec,
    uses_static_activation,
)

ScaleFormat = DTypeCode | Literal["none"]
ContractLinearMethod = Literal[
    "dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none",
]
FfnQuantCategory = Literal[
    "dense_mlp", "dense_mlp.gate_up", "dense_mlp.down", "mlp",
    "routed_expert", "shared_expert", "shared_expert.gate_up", "shared_expert.down", "latent_moe",
]

_FLOAT_QUANT_FORMATS: frozenset[str] = frozenset({
    DTypeCode.BF16, DtypeAlias.BFLOAT16, DTypeCode.FP16, DtypeAlias.FLOAT16, DTypeCode.FP32, DtypeAlias.FLOAT32, DtypeAlias.FLOAT,
})


def _guard_checkpoint_quant_mismatch(rctx: ReplicaBuildContext) -> None:
    if not is_set(rctx.scenario.spec.opt.quant) or is_set(rctx.scenario.spec.opt.quant_spec):
        return
    source_model = rctx.scenario.model_spec
    if not (
        source_model.quant.present
        and (
            has_checkpoint_quantization(source_model)
            or any(k == QuantSource.CHECKPOINT for k, _ in source_model.quant.value.source)
        )
    ):
        return
    raw_opt = rctx.scenario.spec.opt.quant
    mismatch = detect_checkpoint_quant_mismatch(
        QuantRequest.from_options(rctx.scenario.spec.opt), source_model.quant.value, raw_opt,
    )
    if mismatch.present:
        raise ModelingError(f"quant_checkpoint_mismatch:{mismatch.value.reason}")


@dataclass(frozen=True, slots=True)
class LinearQuantPlan:
    tag: str
    weight_dtype: DTypeCode
    act_quant_kind: Literal["none", "dynamic_quant", "static_quant", "dynamic_mx_quant"]
    quant_act_dtype: DTypeCode
    scale_dtype: Slot[DTypeCode]
    weight_layout: TensorLayout
    linear_method: ContractLinearMethod
    is_mx: bool
    weight_block: tuple[int, int] | tuple[()] = ()
    activation_group_size: int = 0
    weight_scale_bytes: float = 0.0
    int8_weight_metadata: Literal["", "scale_only", "scale_offset"] = ""
    weight_scale_dtype: Slot[DTypeCode] = EMPTY_SLOT


def ffn_quant_params(qplan: LinearQuantPlan) -> DynamicQuantParams:
    """Return the scale grouping and packing for an FFN activation."""
    if qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value:
        return DynamicQuantParams(qplan.quant_act_dtype, DTypeCode.FP8_E8M0, group=32, pack=2, mx_block=True)
    return DynamicQuantParams(qplan.quant_act_dtype, qplan.scale_dtype.value, group=qplan.activation_group_size)


@dataclass(frozen=True, slots=True)
class FfnQuantizedEpilogue:
    outputs: tuple[TensorSpec, TensorSpec]
    quant: OpQuantContract
    payload: TensorValue


def ffn_quantized_epilogue(
    producer: str, shape: tuple[int, int], activation: DTypeCode, plan: LinearQuantPlan,
) -> FfnQuantizedEpilogue:
    """Infer the result ports of a fused call without building a stand-in quantizer."""
    params = ffn_quant_params(plan)
    payload, scales = infer_quant_outputs(shape, params)
    y = TensorSpec(payload.port.value, payload.shape, payload.dtype, payload.logical_bytes)
    s = TensorSpec(scales.port.value, scales.shape, scales.dtype, scales.logical_bytes)
    return FfnQuantizedEpilogue(
        (y, s), quant_output_contract(activation, shape[-1], s, params),
        TensorValue(producer, payload.dtype, payload.layout, payload.port.value, layout_kind="ND"),
    )


def expert_group_encoding(
    qplan: LinearQuantPlan, mc2_capacity: int, group_rows: tuple[int, ...],
) -> Literal["none", "count", "cumsum"]:
    # MC2 returns expert_token_nums as prefix endpoints except for
    # per-channel W4A8. This is independent of host histogram availability.
    if mc2_capacity:
        return "count" if qplan.linear_method == LinearMethod.W4A8.value and not qplan.weight_block else "cumsum"
    return "count" if group_rows else "none"


def plan_from_token(
    token: str,
    *,
    act_dtype: DTypeCode,
    supports_fp8_block_quant: bool = False,
) -> LinearQuantPlan:
    key = token.strip().lower().replace("-", "_")
    if key in {QuantPreset.MXFP8, DtypeAlias.MX_FP8, QuantPreset.W8A8_MXFP8, QuantPreset.W8A8_MXFP}:
        return LinearQuantPlan("mxfp8", DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8", True, (1, 32), 32, 1.0)
    if key in {QuantPreset.W4A4_MXFP4}:
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP4_E2M1, Slot.of(DTypeCode.FP8_E8M0), "ND", "mx_fp4", True, (1, 32), 32, 1.0)
    if key in {QuantPreset.MXFP4, DtypeAlias.MX_FP4, DTypeCode.FP4_E2M1, DtypeAlias.FP4, QuantPreset.W4A8_MXFP4, QuantPreset.W4A8_MXFP}:
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp4", True, (1, 32), 32, 1.0)
    if key in {QuantPreset.W4A4, QuantPreset.W4A4_LAOS}:
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT4, Slot.of(DTypeCode.FP32), "NZ", "w4a4_laos", False, (), 0, 4.0)
    if key in {QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC, DTypeCode.INT4}:
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w4a8", False, (1, 128), 0, 4.0)
    if key == QuantPreset.W8A8_STATIC:
        return LinearQuantPlan("int8", DTypeCode.INT8, "static_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, 4.0, "scale_offset")
    if key in {QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC, DTypeCode.INT8}:
        return LinearQuantPlan("int8", DTypeCode.INT8, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, 4.0, "scale_offset")
    if key in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN, QuantPreset.FP8_DYNAMIC, QuantPreset.HF_FP8_BLOCK} and supports_fp8_block_quant:
        return LinearQuantPlan("fp8_e4m3", DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), "NZ", "fp8", False, (128, 128), 128, 4.0)
    if key in {DTypeCode.FP16, DtypeAlias.FLOAT16}:
        return LinearQuantPlan("fp16", DTypeCode.FP16, "none", DTypeCode.FP16, EMPTY_SLOT, "ND", "dense", False)
    return LinearQuantPlan(act_dtype.value, act_dtype, "none", act_dtype, EMPTY_SLOT, "ND", "dense", False)


def _effective_weight_block(cat_q: QuantSpec, category: str) -> tuple[int, int] | tuple[()]:
    if category == ProjectionRole.ROUTED_EXPERT.value and cat_q.expert_block > 1:
        return (1, cat_q.expert_block)
    wb = cat_q.weight_block
    return (wb[0], wb[1]) if (len(wb) == 2 and wb not in {(0, 0), (1, 1)}) else ()


def _plan_from_qspec(
    qspec: QuantSpec, plan: LayerPlan,
    category: FfnQuantCategory,
    *, act_dtype: DTypeCode, moe_policy: MoeMechanismPolicy, static_act: bool = False,
) -> LinearQuantPlan:
    layer_q = projection_quant(qspec, plan)
    excl = frozenset(layer_q.exclusions)
    eff_cat = "dense_mlp" if category == ProjectionRole.MLP.value else category
    parent_cat = eff_cat.split(".", 1)[0]
    fp8_block = moe_policy.supports_fp8_block_quant
    if parent_cat == ProjectionRole.DENSE_MLP.value and (excl & {"dense_mlp", "mlp", "dense", "ffn"}):
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
    if eff_cat in excl or parent_cat in excl:
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
    cat_q = layer_q.for_category(eff_cat)
    w_fmt = layer_q.format_for(eff_cat).strip().lower()
    if w_fmt in _FLOAT_QUANT_FORMATS:
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
    a_fmt = cat_q.activation_format.strip().lower()
    s_fmt = cat_q.execution_weight_scale_format().strip().lower()
    is_e8m0 = s_fmt in {DtypeAlias.E8M0, DTypeCode.FP8_E8M0, DtypeAlias.UE8M0}
    wb = _effective_weight_block(cat_q, parent_cat)
    if w_fmt in {QuantPreset.MXFP4, DtypeAlias.MX_FP4, DTypeCode.FP4_E2M1, DtypeAlias.FP4}:
        if not moe_policy.supports_mxfp_quant:
            return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
        a_dt = DTypeCode.FP4_E2M1 if a_fmt in {DTypeCode.FP4_E2M1, QuantPreset.MXFP4, DtypeAlias.MX_FP4, DtypeAlias.FP4} else DTypeCode.FP8_E4M3
        w_lay: TensorLayout = "ND" if a_dt == DTypeCode.FP4_E2M1 else "NZ"
        return LinearQuantPlan("mxfp4", DTypeCode.FP4_E2M1, "dynamic_mx_quant", a_dt, Slot.of(DTypeCode.FP8_E8M0), w_lay, "mx_fp4", True, wb or (1, 32), 32, 1.0)
    if w_fmt in {QuantPreset.MXFP8, DtypeAlias.MX_FP8} or (w_fmt in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN} and is_e8m0):
        if moe_policy.supports_mxfp_quant:
            return LinearQuantPlan("mxfp8", DTypeCode.FP8_E4M3, "dynamic_mx_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP8_E8M0), "NZ", "mx_fp8", True, wb or (1, 32), 32, 1.0)
        return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
    if w_fmt in {DTypeCode.INT4, QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC}:
        if a_fmt in {DTypeCode.INT4, QuantPreset.W4A4, QuantPreset.W4A4_LAOS}:
            return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT4, Slot.of(DTypeCode.FP32), "NZ", "w4a4_laos", False, (), 0, 4.0)
        return LinearQuantPlan("int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32), "NZ", "w4a8", False, wb, 0, 4.0)
    if w_fmt in {DTypeCode.INT8, QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC, QuantPreset.W8A8_STATIC}:
        is_static = static_act or w_fmt == QuantPreset.W8A8_STATIC or layer_q.name.strip().lower() == QuantPreset.W8A8_STATIC
        meta_raw = cat_q.execution_int8_weight_metadata()
        meta: Literal["", "scale_only", "scale_offset"] = "scale_only" if meta_raw == Int8WeightMetadata.SCALE_ONLY.value else "scale_offset"
        sc_b = float(cat_q.execution_weight_scale_bytes() or 4.0)
        w_sc_dt: Slot[DTypeCode] = (
            Slot.of(DTypeCode.BF16)
            if moe_policy.supports_bf16_int8_weight_scale and s_fmt in {DTypeCode.BF16, DtypeAlias.BFLOAT16}
            else EMPTY_SLOT
        )
        return LinearQuantPlan(
            "int8", DTypeCode.INT8, "static_quant" if is_static else "dynamic_quant", DTypeCode.INT8,
            Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, sc_b, meta, w_sc_dt,
        )
    if w_fmt in {DtypeAlias.FP8, DTypeCode.FP8_E4M3, DtypeAlias.FP8_E4M3FN, QuantPreset.FP8_DYNAMIC} and fp8_block:
        return LinearQuantPlan("fp8_e4m3", DTypeCode.FP8_E4M3, "dynamic_quant", DTypeCode.FP8_E4M3, Slot.of(DTypeCode.FP32), "NZ", "fp8", False, wb or (128, 128), cat_q.activation_group_size or 128, 4.0)
    if w_fmt not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO, DTypeCode.BF16, DtypeAlias.BFLOAT16}:
        return plan_from_token(w_fmt, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)
    return plan_from_token(act_dtype.value, act_dtype=act_dtype, supports_fp8_block_quant=fp8_block)


def resolve_linear_quant_plan(
    rctx: ReplicaBuildContext, plan: LayerPlan,
    category: FfnQuantCategory,
) -> LinearQuantPlan:
    policy_bundle = rctx.scenario.stack_policy_bundle
    moe_policy = policy_bundle.moe
    pref_hw = moe_policy.hardware_tier_id
    fp8_block = moe_policy.supports_fp8_block_quant
    eff_cat: FfnQuantCategory = "dense_mlp" if category == ProjectionRole.MLP.value else category
    static_act = uses_static_activation(rctx.runtime.tensor_layouts, eff_cat)
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    explicit_opt = is_set(rctx.scenario.spec.opt.quant)
    opt_qspec = rctx.scenario.spec.opt.quant_spec
    explicit_qspec = is_set(opt_qspec)
    if is_set(opt_qspec):
        return _plan_from_qspec(opt_qspec, plan, eff_cat, act_dtype=rctx.act_dtype, moe_policy=moe_policy, static_act=static_act)
    _guard_checkpoint_quant_mismatch(rctx)
    if explicit_opt and opt_method in _FLOAT_QUANT_FORMATS and not explicit_qspec:
        return plan_from_token(opt_method, act_dtype=rctx.act_dtype, supports_fp8_block_quant=fp8_block)
    if rctx.model.quant.present and any(k == QuantSource.CHECKPOINT for k, _ in rctx.model.quant.value.source):
        ckpt_qspec = rctx.model.quant.value
        return _plan_from_qspec(ckpt_qspec, plan, eff_cat, act_dtype=rctx.act_dtype, moe_policy=moe_policy, static_act=static_act)
    if explicit_opt and opt_method not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
        curated = match_curated_quant_spec(rctx.model.name, opt_method, Projection.FFN, hw_family=pref_hw)
        if curated.present:
            return _plan_from_qspec(curated.value, plan, eff_cat, act_dtype=rctx.act_dtype, moe_policy=moe_policy, static_act=static_act)
    if rctx.model.quant.present:
        return _plan_from_qspec(rctx.model.quant.value, plan, eff_cat, act_dtype=rctx.act_dtype, moe_policy=moe_policy, static_act=static_act)
    if explicit_opt and opt_method not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
        rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
        if rec.found:
            return _plan_from_qspec(rec.value.spec, plan, eff_cat, act_dtype=rctx.act_dtype, moe_policy=moe_policy, static_act=static_act)
        return plan_from_token(opt_method, act_dtype=rctx.act_dtype, supports_fp8_block_quant=fp8_block)
    return plan_from_token(rctx.act_dtype.value, act_dtype=rctx.act_dtype, supports_fp8_block_quant=fp8_block)


def scale_slot(qplan: LinearQuantPlan) -> Slot[ScaleFormat]:
    return Slot.of(qplan.scale_dtype.value) if qplan.scale_dtype.present else EMPTY_SLOT


def build_matrix_quant_contract(
    qplan: LinearQuantPlan, output_dtype: DTypeCode, *, m: int = 0, n: int = 0, k: int = 0, groups: int = 1,
) -> OpQuantContract:
    s_fmt = scale_slot(qplan)
    w_s_fmt: Slot[ScaleFormat] = (
        Slot.of(qplan.weight_scale_dtype.value)
        if groups == 1 and qplan.weight_scale_dtype.present else s_fmt
    )
    act_s_fmt: Slot[ScaleFormat] = EMPTY_SLOT if qplan.act_quant_kind == ActivationQuant.STATIC_QUANT.value else s_fmt
    sig = f"{qplan.linear_method}:{qplan.quant_act_dtype.value}x{qplan.weight_dtype.value}->{output_dtype.value}"
    wb: Slot[tuple[int, int]] = (
        Slot.of((qplan.weight_block[0], qplan.weight_block[1]))
        if len(qplan.weight_block) == 2 and qplan.weight_block not in {(0, 0), (1, 1)}
        else EMPTY_SLOT
    )
    ag = Slot.of(qplan.activation_group_size) if qplan.activation_group_size > 0 else EMPTY_SLOT
    wsb = Slot.of(qplan.weight_scale_bytes) if qplan.weight_scale_bytes > 0.0 else EMPTY_SLOT
    meta = Slot.of(qplan.int8_weight_metadata) if qplan.int8_weight_metadata else EMPTY_SLOT
    act_sc_sh: Slot[tuple[int, ...]] = EMPTY_SLOT
    act_sc_b: Slot[float] = EMPTY_SLOT
    if qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value and m > 0:
        if qplan.activation_group_size == 0:
            act_sc_sh = Slot.of((m,))
            act_sc_b = Slot.of(float(m * 4))
        elif k > 0:
            n_grp = math.ceil(k / qplan.activation_group_size)
            act_sc_sh = Slot.of((m, n_grp))
            act_sc_b = Slot.of(float(m * n_grp * 4))
    epi: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    packed: Slot[int] = EMPTY_SLOT
    if (
        groups == 1 and qplan.linear_method == LinearMethod.W8A8.value and m > 0 and n > 0 and k > 0
        and output_dtype in {DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32}
    ):
        meta_cols = 1 if qplan.int8_weight_metadata == Int8WeightMetadata.SCALE_ONLY.value else 2
        col_bytes = float(n * meta_cols) * (qplan.weight_scale_bytes or 4.0)
        row_bytes = float(m * 4) if qplan.act_quant_kind != ActivationQuant.STATIC_QUANT.value else 0.0
        epi = Slot.of(MatrixEpilogueContract(row_bytes, col_bytes, 4.0))
        packed = Slot.of(n * k + round(col_bytes))
    return OpQuantContract(
        weight_dtype=Slot.of(qplan.weight_dtype), weight_format=Slot.of(qplan.weight_dtype),
        input_format=Slot.of(qplan.quant_act_dtype), output_format=Slot.of(output_dtype),
        activation_format=Slot.of(qplan.quant_act_dtype),
        compute_dtype=Slot.of(qplan.quant_act_dtype), compute_format=Slot.of(qplan.quant_act_dtype),
        scale_format=s_fmt, weight_scale_format=w_s_fmt, activation_scale_format=act_s_fmt,
        activation_scale_shape=act_sc_sh, activation_scale_bytes=act_sc_b,
        weight_scale_bytes=wsb, int8_weight_metadata=meta,
        activation_group_size=ag, weight_block=wb,
        weight_layout=Slot.of(qplan.weight_layout), linear_method=Slot.of(qplan.linear_method),
        precision_abi_signature=Slot.of(sig), matrix_epilogue=epi, packed_weight_bytes=packed,
    )


def resolve_ffn_quant_plan(
    rctx: ReplicaBuildContext, plan: LayerPlan, category: FfnQuantCategory,
) -> LinearQuantPlan:
    """Resolve FFN quant plan, matching explicit ``w8a8`` preset precedence over curated checkpoints."""
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    eff_cat: FfnQuantCategory = "dense_mlp" if category == ProjectionRole.MLP.value else category
    parent_cat = eff_cat.split(".", 1)[0]
    opt_method = rctx.scenario.quant.quant_method.strip().lower()
    explicit_opt = is_set(rctx.scenario.spec.opt.quant)
    has_ckpt = rctx.model.quant.present and any(k == QuantSource.CHECKPOINT for k, _ in rctx.model.quant.value.source)
    _guard_checkpoint_quant_mismatch(rctx)
    if opt_method in {QuantPreset.W8A16, QuantPreset.W4A16} and not is_set(rctx.scenario.spec.opt.quant_spec) and not has_ckpt:
        w_dt = DTypeCode.INT4 if opt_method == QuantPreset.W4A16 else DTypeCode.INT8
        wb: tuple[int, int] | tuple[()] = (1, 128) if opt_method == QuantPreset.W4A16 else ()
        return LinearQuantPlan(
            w_dt.value, w_dt, "none", rctx.act_dtype, Slot.of(rctx.act_dtype),
            "ND", "w4a16" if opt_method == QuantPreset.W4A16 else "w8a16", False, wb, 0,
            float(dtype_bytes(rctx.act_dtype.value)), "scale_offset", Slot.of(rctx.act_dtype),
        )
    case_q = rctx.model.quant
    if case_q.present and any(cat in {eff_cat, parent_cat} for cat, _ in case_q.value.category_overrides):
        cat_q = projection_quant(case_q.value, plan).for_category(eff_cat)
        if cat_q.weight_format.strip().lower() == DTypeCode.INT4 and cat_q.activation_format.strip().lower() == DTypeCode.INT8:
            raw_wb = cat_q.weight_block
            wb_ov: tuple[int, int] | tuple[()] = (
                (raw_wb[0], raw_wb[1])
                if (len(raw_wb) == 2 and raw_wb not in {(0, 0), (1, 1)})
                else ()
            )
            return LinearQuantPlan(
                "int4", DTypeCode.INT4, "dynamic_quant", DTypeCode.INT8, Slot.of(DTypeCode.FP32),
                "NZ", "w4a8", False, wb_ov, 0, float(cat_q.execution_weight_scale_bytes() or 4.0),
            )
    if explicit_opt and not is_set(rctx.scenario.spec.opt.quant_spec) and not has_ckpt and opt_method == QuantPreset.W8A8:
        rec = lookup_quant_recipe("w8a8", native_dtype=rctx.act_dtype.value)
        if rec.found:
            layer_q = projection_quant(rec.value.spec, plan)
            excl = frozenset(layer_q.exclusions)
            if eff_cat not in excl and parent_cat not in excl:
                is_static = uses_static_activation(rctx.runtime.tensor_layouts, eff_cat)
                cat_q = layer_q.for_category(eff_cat)
                s_fmt = cat_q.execution_weight_scale_format().strip().lower()
                meta_raw = cat_q.execution_int8_weight_metadata()
                meta: Literal["", "scale_only", "scale_offset"] = "scale_only" if meta_raw == Int8WeightMetadata.SCALE_ONLY.value else "scale_offset"
                sc_b = float(cat_q.execution_weight_scale_bytes() or 4.0)
                w_sc_dt: Slot[DTypeCode] = (
                    Slot.of(DTypeCode.BF16)
                    if moe_policy.supports_bf16_int8_weight_scale and s_fmt in {DTypeCode.BF16, DtypeAlias.BFLOAT16}
                    else EMPTY_SLOT
                )
                return LinearQuantPlan(
                    "int8", DTypeCode.INT8, "static_quant" if is_static else "dynamic_quant", DTypeCode.INT8,
                    Slot.of(DTypeCode.FP32), "NZ", "w8a8", False, (), 0, sc_b, meta, w_sc_dt,
                )
    return resolve_linear_quant_plan(rctx, plan, category)


def resolve_proj_output_dtype(
    rctx: ReplicaBuildContext, plan: LayerPlan, category: str,
) -> DTypeCode:
    """Resolve explicit projection output_format override (e.g. W4A4 LAOS FP16 -> BF16 cast)."""
    opt_qspec = rctx.scenario.spec.opt.quant_spec
    qspec = None
    if is_set(opt_qspec):
        qspec = opt_qspec
    elif rctx.model.quant.present:
        qspec = rctx.model.quant.value
    else:
        opt_method = rctx.scenario.quant.quant_method.strip().lower()
        if opt_method not in {QuantPreset.UNSET, QuantPreset.NONE, QuantPreset.AUTO}:
            rec = lookup_quant_recipe(opt_method, native_dtype=rctx.act_dtype.value)
            if rec.found:
                qspec = rec.value.spec
    if qspec is None:
        return rctx.act_dtype
    layer_q = projection_quant(qspec, plan)
    out_fmt = layer_q.for_category(category).output_format.strip().lower()
    if not out_fmt and category == ProjectionRole.DENSE_MLP_GATE_UP.value:
        out_fmt = layer_q.for_category("dense_mlp.gate").output_format.strip().lower()
    if out_fmt in {DTypeCode.FP16, DtypeAlias.FLOAT16}:
        return DTypeCode.FP16
    if out_fmt in {DTypeCode.BF16, DtypeAlias.BFLOAT16}:
        return DTypeCode.BF16
    return rctx.act_dtype
