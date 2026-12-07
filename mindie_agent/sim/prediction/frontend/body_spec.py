# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model body block lowering, boundary descriptors and padding specs.

[Role] Own layer block lowering, stage boundaries, and body-level graph framing.
[Invariants] Conserves layer ordering and exact token padding contracts.
[Timeouts & Locks] Pure graph construction; no I/O or locks.
[Side-Effect Policy] Pure computation."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.ops import gemm_op, vector_op
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_groups import declare_group, source_reference
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model_types import norm_role

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec

    class _Placement(TypedDict):
        stage: int
        layer: int
        requests: tuple[str, ...]
        phase: str

    class _ResidualContext(TypedDict):
        prefix: str
        plan: LayerPlan
        stage: int
        requests: tuple[str, ...]
        tokens: int
        model: ModelSpec
        mode: str
        structure_block: NotRequired[str]
        residual_sources: NotRequired[tuple[str, ...]]
        features: NotRequired[Software | None]

_RMSNORM_OPS_PER_ELEMENT = 5
_HC_AFFINE_OPS_PER_ELEMENT = 5
_HC_INVERSE_RMS_FINALIZE_OPS = 3
_HC_AFFINE_SCALAR_PARAMETERS = 3
_HC_PROJECTION_ALIGNMENT = 16
_HC_SILU_OPS_PER_ELEMENT = 4
_HC_GATE_MIX_OPS_PER_STREAM = 4
_HC_COMBINE_OPS_PER_ELEMENT = 4
_RESIDUAL_SOFTMAX_OPS_PER_ELEMENT = 5
_FP32_BYTES = 4
FINAL_LAYER = -1

# Qwen4Exp's Ascend HC kernels are not yet in structure_groups' source
# registry; this release consumes the local worktree source directly.
_QWEN4_HC_SOURCE = {
    "repository": evidence.ASCEND_CALLER_REPOSITORY.reference,
    "base_revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "source_state": "local_worktree",
    "sha256": "28c6c8c6f26ff6c92023334eaed86d3c8606200dd27a67446cef1d624a0c1f91",
    "path": evidence.SOURCE_OPS_TRITON_QWEN4_EXP_HC_PY.reference,
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


def _qwen4_hc_source(symbol: str) -> dict[str, str]:
    return {**_QWEN4_HC_SOURCE, "symbol": symbol}


def norm(
    *, name: str, deps: Iterable[str], stage: int, layer: int,
    requests: tuple[str, ...], tokens: int, width: int, model: ModelSpec, mode: str,
) -> OpSpec:
    normalization = declared_field(model.catalog_facts, "normalization").value_or({})
    offset = normalization.get("norm_weight_offset", 0) if isinstance(normalization, dict) else 0
    if not isinstance(offset, (int, float)):
        raise ModelingError("invalid_norm_weight_offset")
    act_bytes = dtype_bytes(model.activation_dtype)
    if model.quant.present:
        role = norm_role(name)
        quant = model.quant.value
        gamma_runtime = quant.norm_gamma_bytes(width, role)
        gamma_format = quant.norm_gamma_format(role)
    else:
        gamma_runtime = width * act_bytes
        gamma_format = model.activation_dtype
    op = vector_op(
        op_id=name, deps=tuple(deps), stage=stage, layer=layer, requests=requests,
        elements=tokens * width, ops_per_element=_RMSNORM_OPS_PER_ELEMENT, dtype=model.activation_dtype,
        family="rmsnorm", phase=mode, recipe="rmsnorm", shape=Slot.of((tokens, width)),
        read_bytes_override=Slot.of(tokens * width * act_bytes + gamma_runtime),
        write_bytes_override=Slot.of(tokens * width * act_bytes),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(
            reduction_width=Slot.of(width), norm_has_weight=Slot.of(True),
            norm_eps=Slot.of(model.norm_eps), norm_gamma_runtime_bytes=Slot.of(gamma_runtime),
            norm_weight_offset=Slot.of(float(offset)),
        )),
        quant_contract=OpQuantContract(norm_weight_dtype=Slot.of(DTypeCode(gamma_format))),
    )
    return op.with_semantics(NormPointwiseSemantics(
        op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=float(offset),
        has_weight=True, has_norm_bias=False, residual_order="none", gated_norm_order="none",
        variance_reduction=EMPTY_SLOT, activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
    ))


def _gemm_quant(model: ModelSpec) -> QuantSpec:
    # An empty slot previously reached gemm_op as None. Preserve its failure.
    if not model.quant.present:
        raise AttributeError("'NoneType' object has no attribute 'for_category'")
    return model.quant.value


class Residual:
    def before(self, context: _ResidualContext, ready: str) -> tuple[list[OpSpec], str, str]:
        return [], ready, ready

    def after(self, context: _ResidualContext, output: str, saved: str) -> tuple[list[OpSpec], str]:
        c = context
        act_bytes = dtype_bytes(c["model"].activation_dtype)
        op = vector_op(
            op_id=c["prefix"] + ".residual", deps=(output, saved), stage=c["stage"],
            layer=c["plan"].index, requests=c["requests"], elements=c["tokens"] * c["model"].hidden_size,
            ops_per_element=1, dtype=c["model"].activation_dtype,
            family="elementwise", phase=c["mode"], recipe="residual_add",
            read_bytes_override=Slot.of(c["tokens"] * c["model"].hidden_size * 2 * act_bytes),
            write_bytes_override=Slot.of(c["tokens"] * c["model"].hidden_size * act_bytes),
        )
        return [op], op.op_id


class HyperConnection:
    def before(self, context: _ResidualContext, ready: str) -> tuple[list[OpSpec], str, tuple[str, str]]:
        c = context
        plan, model = c["plan"], c["model"]
        h, hc, tokens = model.hidden_size, plan.hc_mult, c["tokens"]
        mixed = (2 + hc) * hc
        common: _Placement = dict(stage=c["stage"], layer=plan.index, requests=c["requests"], phase=c["mode"])
        act_bytes = dtype_bytes(model.activation_dtype)
        values = vector_op(
            op_id=c["prefix"] + ".hc_values_fp32", deps=(ready,),
            elements=tokens * hc * h, ops_per_element=1, dtype="fp32",
            family="cast", recipe="hc_values_fp32", shape=Slot.of((tokens, hc * h)),
            read_bytes_override=Slot.of(tokens * hc * h * act_bytes),
            write_bytes_override=Slot.of(tokens * hc * h * _FP32_BYTES), **common,
        )
        project = gemm_op(
            op_id=c["prefix"] + ".hc_project", deps=(values.op_id,), m=tokens, n=mixed, k=hc * h,
            quant=_gemm_quant(model), category="mhc", recipe="hc_projection", family="gemm",
            activation_dtype="fp32", output_dtype="fp32", **common,
        )
        inverse_rms = vector_op(
            op_id=c["prefix"] + ".hc_inv_rms", deps=(values.op_id,),
            elements=tokens * hc * h, ops_per_element=2, dtype="fp32",
            vector_ops_override=Slot.of(tokens * (2 * hc * h + _HC_INVERSE_RMS_FINALIZE_OPS)),
            family="mhc", recipe="hc_inverse_rms", shape=Slot.of((tokens,)),
            read_bytes_override=Slot.of(tokens * hc * h * _FP32_BYTES),
            write_bytes_override=Slot.of(tokens * _FP32_BYTES), **common,
        )
        affine = vector_op(
            op_id=c["prefix"] + ".hc_affine", deps=(project.op_id, inverse_rms.op_id),
            elements=tokens * mixed, ops_per_element=_HC_AFFINE_OPS_PER_ELEMENT, dtype="fp32", family="mhc",
            recipe="hc_normalize_scale_bias_gate", shape=Slot.of((tokens, mixed)),
            read_bytes_override=Slot.of((tokens * (mixed + 1) + mixed + _HC_AFFINE_SCALAR_PARAMETERS) * _FP32_BYTES),
            write_bytes_override=Slot.of(tokens * mixed * _FP32_BYTES), **common,
        )
        sinkhorn = vector_op(
            op_id=c["prefix"] + ".hc_sinkhorn", deps=(affine.op_id,), elements=tokens * mixed,
            ops_per_element=4 * plan.hc_sinkhorn_iters, dtype="fp32", family="mhc",
            recipe="hc_sinkhorn", returns=("post", "comb"),
            read_bytes_override=Slot.of(tokens * mixed * _FP32_BYTES), **common,
        )
        mix = vector_op(
            op_id=c["prefix"] + ".hc_mix", deps=(ready, sinkhorn.op_id), elements=tokens * h,
            ops_per_element=2 * hc, dtype=model.activation_dtype, family="mhc",
            recipe="hc_pre_mix", read_bytes_override=Slot.of(tokens * hc * (h * act_bytes + _FP32_BYTES)),
            write_bytes_override=Slot.of(tokens * h * act_bytes), **common,
        )
        ops = [values, project, inverse_rms, affine, sinkhorn, mix]
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        declare_group(
            ops, key=c["prefix"] + ".hc_pre", role="hc_pre", family="mhc",
            members=tuple(op.op_id for op in ops), entries=(values.op_id,),
            anchor=mix.op_id, block=c.get("structure_block"), scope_role="residual",
            view={"tokens": tokens, "hidden": h, "hc": hc, "mixed": mixed,
                  "dtype": model.activation_dtype, "parameter_dtype": "fp32",
                  "sinkhorn_iters": plan.hc_sinkhorn_iters},
            implementation={"native_kind": "HcPre",
                            "conditions": {"scope": "projection_inverse_rms_affine_sinkhorn_mix"}},
            source=freeze_json(project_json(resolve_source(evidence.SOURCE_MODELS_DEEPSEEK_V4_MODEL_PY.reference, "DeepseekV4DecoderLayer.hc_pre"))),
            coverage={"kind": "complete_subgraph",
                      "limitations": ["epsilon_and_sinkhorn_scalar_not_observed"]},
        )
        return ops, mix.op_id, (ready, sinkhorn.op_id)

    def after(
        self, context: _ResidualContext, output: str, saved: Iterable[str],
    ) -> tuple[list[OpSpec], str]:
        c = context
        h, hc, tokens = c["model"].hidden_size, c["plan"].hc_mult, c["tokens"]
        act_bytes = dtype_bytes(c["model"].activation_dtype)
        op = vector_op(
            op_id=c["prefix"] + ".hc_post", deps=(output, *saved), stage=c["stage"],
            layer=c["plan"].index, requests=c["requests"], elements=tokens * hc * h,
            ops_per_element=2 * hc + 1, dtype=c["model"].activation_dtype,
            family="mhc", phase=c["mode"], recipe="hc_post_mix", shape=Slot.of((tokens, hc * h)),
            read_bytes_override=Slot.of(tokens * (h * act_bytes + hc * h * act_bytes + hc * _FP32_BYTES + hc * hc * _FP32_BYTES)),
            write_bytes_override=Slot.of(tokens * hc * h * act_bytes),
            execution=OpExecutionContract(
                pointwise=OpPointwiseContract(hidden_size=Slot.of(h), hc_mult=Slot.of(hc)),
                token_work=OpTokenWorkContract(tokens=Slot.of(tokens)),
            ),
        )
        ops = [op]
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        declare_group(
            ops, key=c["prefix"] + ".hc_post_group", role="hc_post", family="mhc",
            members=(op.op_id,), entries=(op.op_id,), anchor=op.op_id,
            block=c.get("structure_block"), scope_role="residual",
            view={"tokens": tokens, "hidden": h, "hc": hc,
                  "dtype": c["model"].activation_dtype, "coefficient_dtype": "fp32"},
            implementation={"native_kind": "HcPost"},
            source=freeze_json(project_json(resolve_source(evidence.SOURCE_MODELS_DEEPSEEK_V4_MODEL_PY.reference, "DeepseekV4DecoderLayer.hc_post"))),
            coverage={"kind": "complete_subgraph", "limitations": []},
        )
        return ops, op.op_id


class LowRankHyperConnection:
    """Qwen4Exp GatedResidual: grouped Gemma norm, low-rank injections."""

    def before(self, context: _ResidualContext, ready: str) -> tuple[list[OpSpec], str, tuple[str, str]]:
        c = context
        plan, model = c["plan"], c["model"]
        h = model.hidden_size
        hc = max(1, int(plan.hc_mult or 1))
        lr = int(plan.hc_lowrank or 0)
        tokens = c["tokens"]
        hc_dim = hc * h
        act_bytes = dtype_bytes(model.activation_dtype)
        down_out = ((lr + hc + _HC_PROJECTION_ALIGNMENT - 1)
                    // _HC_PROJECTION_ALIGNMENT) * _HC_PROJECTION_ALIGNMENT
        common: _Placement = dict(stage=c["stage"], layer=plan.index,
                      requests=c["requests"], phase=c["mode"])
        hc_norm = vector_op(
            op_id=c["prefix"] + ".hc_norm", deps=(ready,),
            elements=tokens * hc_dim, ops_per_element=_RMSNORM_OPS_PER_ELEMENT,
            dtype=model.activation_dtype, family="rmsnorm",
            recipe="grouped_gemma_rmsnorm", shape=Slot.of((tokens, hc_dim)),
            read_bytes_override=Slot.of((tokens * hc_dim + hc_dim) * act_bytes),
            write_bytes_override=Slot.of(tokens * hc_dim * act_bytes),
            execution=OpExecutionContract(
                pointwise=OpPointwiseContract(
                    hc_mult=Slot.of(hc),
                    hidden_size=Slot.of(h),
                ),
            ), **common)
        hc_down_inject = gemm_op(
            op_id=c["prefix"] + ".hc_down_inject", deps=(hc_norm.op_id,),
            m=tokens, n=down_out, k=hc_dim, quant=_gemm_quant(model), category="linear_param_bf16",
            recipe="hc_lowrank_down_inject", family="gemm", **common)
        hc_silu = vector_op(
            op_id=c["prefix"] + ".hc_silu", deps=(hc_down_inject.op_id,),
            elements=tokens * lr, ops_per_element=_HC_SILU_OPS_PER_ELEMENT,
            dtype=model.activation_dtype, family="activation",
            recipe="hc_silu", shape=Slot.of((tokens, lr)),
            read_bytes_override=Slot.of(tokens * lr * act_bytes),
            write_bytes_override=Slot.of(tokens * lr * act_bytes), **common)
        hc_up = gemm_op(
            op_id=c["prefix"] + ".hc_up", deps=(hc_silu.op_id,),
            m=tokens, n=hc_dim, k=lr, quant=_gemm_quant(model), category="linear_param_bf16",
            recipe="hc_lowrank_up", family="gemm", **common)
        hc_gate_mix = vector_op(
            op_id=c["prefix"] + ".hc_gate_mix", deps=(hc_norm.op_id, hc_up.op_id),
            elements=tokens * h, ops_per_element=_HC_GATE_MIX_OPS_PER_STREAM * hc,
            dtype=model.activation_dtype, family="mhc",
            recipe="hc_gate_mix", shape=Slot.of((tokens, h)),
            read_bytes_override=Slot.of(2 * tokens * hc_dim * act_bytes),
            write_bytes_override=Slot.of(tokens * h * act_bytes), **common)
        ops = [hc_norm, hc_down_inject, hc_silu, hc_up, hc_gate_mix]
        declare_group(
            ops, key=c["prefix"] + ".hc_pre", role="hc_pre", family="mhc",
            members=tuple(op.op_id for op in ops), entries=(hc_norm.op_id,),
            anchor=hc_gate_mix.op_id, block=c.get("structure_block"),
            scope_role="residual",
            view={"tokens": tokens, "hidden": h, "hc": hc,
                  "hc_lowrank": lr, "dtype": model.activation_dtype},
            implementation={"native_kind": "Qwen4ExpGatedResidualMix"},
            source=freeze_json(project_json(_qwen4_hc_source("hc_gate_mix"))),
            coverage={"kind": "complete_subgraph", "limitations": []},
        )
        return ops, hc_gate_mix.op_id, (ready, hc_down_inject.op_id)

    def after(
        self, context: _ResidualContext, output: str, saved: Iterable[str],
    ) -> tuple[list[OpSpec], str]:
        c = context
        h = c["model"].hidden_size
        hc = max(1, int(c["plan"].hc_mult or 1))
        tokens = c["tokens"]
        hc_dim = hc * h
        act_bytes = dtype_bytes(c["model"].activation_dtype)
        op = vector_op(
            op_id=c["prefix"] + ".hc_post", deps=(output, *saved),
            stage=c["stage"], layer=c["plan"].index, requests=c["requests"],
            elements=tokens * hc_dim, ops_per_element=_HC_COMBINE_OPS_PER_ELEMENT,
            dtype=c["model"].activation_dtype, family="mhc", phase=c["mode"],
            recipe="hc_combine", shape=Slot.of((tokens, hc_dim)),
            read_bytes_override=Slot.of(tokens * (hc_dim + h + hc) * act_bytes),
            write_bytes_override=Slot.of(tokens * hc_dim * act_bytes))
        ops = [op]
        declare_group(
            ops, key=c["prefix"] + ".hc_post_group", role="hc_post",
            family="mhc", members=(op.op_id,), entries=(op.op_id,),
            anchor=op.op_id, block=c.get("structure_block"),
            scope_role="residual",
            view={"tokens": tokens, "hidden": h, "hc": hc,
                  "dtype": c["model"].activation_dtype},
            implementation={"native_kind": "Qwen4ExpHcCombine"},
            source=freeze_json(project_json(_qwen4_hc_source("hc_combine"))),
            coverage={"kind": "complete_subgraph", "limitations": []},
        )
        return ops, op.op_id


def lowrank_hyper_final_mixer(
    *, prefix: str, deps: str | tuple[str, ...], stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, mode: str,
) -> tuple[list[OpSpec], str]:
    """Collapse the multi-stream residual to hidden before ``lm_head``."""
    hc = max((p.hc_mult for p in model.layer_plans), default=1)
    lr = max((p.hc_lowrank for p in model.layer_plans),
             default=1)
    h = model.hidden_size
    hc_dim = hc * h
    act_bytes = dtype_bytes(model.activation_dtype)
    ready = deps if isinstance(deps, tuple) else (deps,)
    common: _Placement = dict(stage=stage, layer=FINAL_LAYER, requests=requests, phase=mode)
    hc_head_norm = vector_op(
        op_id=prefix + ".hc_head_norm", deps=ready,
        elements=tokens * hc_dim, ops_per_element=_RMSNORM_OPS_PER_ELEMENT,
        dtype=model.activation_dtype, family="rmsnorm",
        recipe="grouped_gemma_rmsnorm", shape=Slot.of((tokens, hc_dim)),
        read_bytes_override=Slot.of((tokens * hc_dim + hc_dim) * act_bytes),
        write_bytes_override=Slot.of(tokens * hc_dim * act_bytes),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(
                hc_mult=Slot.of(hc),
                hidden_size=Slot.of(h),
            ),
        ), **common)
    hc_head_down = gemm_op(
        op_id=prefix + ".hc_head_down", deps=(hc_head_norm.op_id,),
        m=tokens, n=lr, k=hc_dim, quant=_gemm_quant(model), category="linear_param_bf16",
        recipe="hc_lowrank_head_down", family="gemm", **common)
    hc_head_silu = vector_op(
        op_id=prefix + ".hc_head_silu", deps=(hc_head_down.op_id,),
        elements=tokens * lr, ops_per_element=_HC_SILU_OPS_PER_ELEMENT,
        dtype=model.activation_dtype, family="activation", recipe="hc_silu",
        shape=Slot.of((tokens, lr)), read_bytes_override=Slot.of(tokens * lr * act_bytes),
        write_bytes_override=Slot.of(tokens * lr * act_bytes), **common)
    hc_head_up = gemm_op(
        op_id=prefix + ".hc_head_up", deps=(hc_head_silu.op_id,),
        m=tokens, n=hc_dim, k=lr, quant=_gemm_quant(model), category="linear_param_bf16",
        recipe="hc_lowrank_head_up", family="gemm", **common)
    hc_head_gate_mix = vector_op(
        op_id=prefix + ".hc_head_gate_mix", deps=(hc_head_norm.op_id, hc_head_up.op_id),
        elements=tokens * h, ops_per_element=_HC_GATE_MIX_OPS_PER_STREAM * hc,
        dtype=model.activation_dtype, family="mhc", recipe="hc_gate_mix",
        shape=Slot.of((tokens, h)), read_bytes_override=Slot.of(2 * tokens * hc_dim * act_bytes),
        write_bytes_override=Slot.of(tokens * h * act_bytes), **common)
    ops = [hc_head_norm, hc_head_down, hc_head_silu, hc_head_up, hc_head_gate_mix]
    return ops, hc_head_gate_mix.op_id


class AttentionResidual(Residual):
    def before(self, context: _ResidualContext, ready: str) -> tuple[list[OpSpec], str, str]:
        c = context
        model, tokens = c["model"], c["tokens"]
        unique_sources: dict[str, None] = dict.fromkeys((*c.get("residual_sources", ()), ready), None)
        sources = tuple(unique_sources)
        common: _Placement = dict(stage=c["stage"], layer=c["plan"].index,
                      requests=c["requests"], phase=c["mode"])
        elements = tokens * len(sources) * model.hidden_size
        act_bytes = dtype_bytes(model.activation_dtype)
        concat = vector_op(
            op_id=c["prefix"] + ".residual_concat", deps=sources,
            elements=elements, ops_per_element=1, dtype=model.activation_dtype,
            family="tensor_copy", recipe="attention_residual_concat",
            shape=Slot.of((tokens, len(sources), model.hidden_size)),
            read_bytes_override=Slot.of(elements * act_bytes),
            write_bytes_override=Slot.of(elements * act_bytes), **common)
        values = vector_op(
            op_id=c["prefix"] + ".residual_values_fp32", deps=(concat.op_id,),
            elements=elements, ops_per_element=1, dtype="fp32", family="cast",
            recipe="residual_values_fp32", shape=Slot.of((tokens, len(sources), model.hidden_size)),
            read_bytes_override=Slot.of(elements * act_bytes),
            write_bytes_override=Slot.of(elements * _FP32_BYTES), **common)
        normalized = norm(
            name=c["prefix"] + ".residual_norm", deps=(values.op_id,), stage=c["stage"],
            layer=c["plan"].index, requests=c["requests"], tokens=tokens * len(sources),
            width=model.hidden_size, model=replace(model, activation_dtype="fp32"), mode=c["mode"])
        scores = gemm_op(
            op_id=c["prefix"] + ".residual_scores", deps=(normalized.op_id,),
            stage=c["stage"], layer=c["plan"].index, requests=c["requests"],
            m=tokens * len(sources), n=1, k=model.hidden_size, quant=_gemm_quant(model),
            category="param_fp32", phase=c["mode"], recipe="attention_residual_scores", family="gemm")
        probabilities = vector_op(
            op_id=c["prefix"] + ".residual_probabilities", deps=(scores.op_id,),
            elements=tokens * len(sources), ops_per_element=_RESIDUAL_SOFTMAX_OPS_PER_ELEMENT, dtype="fp32",
            family="softmax", recipe="attention_residual_softmax",
            shape=Slot.of((tokens, len(sources))), **common)
        mix = vector_op(
            op_id=c["prefix"] + ".residual_mix", deps=(probabilities.op_id, values.op_id),
            stage=c["stage"], layer=c["plan"].index, requests=c["requests"],
            elements=tokens * model.hidden_size * len(sources), ops_per_element=2,
            dtype="fp32", family="elementwise", phase=c["mode"],
            recipe="attention_residual_mix",
            read_bytes_override=Slot.of(tokens * len(sources) * (model.hidden_size + 1) * _FP32_BYTES),
            write_bytes_override=Slot.of(tokens * model.hidden_size * _FP32_BYTES))
        output_cast = vector_op(
            op_id=c["prefix"] + ".residual_output_cast", deps=(mix.op_id,),
            elements=tokens * model.hidden_size, ops_per_element=1,
            dtype=model.activation_dtype, family="cast", recipe="attention_residual_output_cast",
            read_bytes_override=Slot.of(tokens * model.hidden_size * _FP32_BYTES),
            write_bytes_override=Slot.of(tokens * model.hidden_size * act_bytes),
            **common)
        ops = [concat, values, normalized, scores, probabilities, mix, output_cast]
        features = c.get("features")
        entries = features.metadata if features is not None else ()
        spine_value = declared_field(entries, "single_spine").value_or({})
        spine = spine_value if isinstance(spine_value, dict) else {}
        track_value = spine.get("track_spec")
        track_spec = track_value if isinstance(track_value, dict) else {}
        track = str(track_spec.get("track") or "").strip().lower()
        is_eager = track == "eager" or bool(declared_field(entries, "raw_eager").value_or(False))
        arch_fam = str(declared_field(entries, "arch_family").value_or("") or "").strip().upper()
        attn_res_fused = (not is_eager) and arch_fam in {"A3", "A5"}
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        declare_group(
            ops, key=c["prefix"] + ".attention_residual_group",
            role="attn_res_prefix_point", family="attn_res_prefix",
            members=tuple(op.op_id for op in ops), entries=(concat.op_id,),
            anchor=output_cast.op_id, block=c.get("structure_block"), scope_role="residual",
            view={"tokens": tokens, "hidden": model.hidden_size, "sources": len(sources),
                  "dtype": model.activation_dtype, "compute_dtype": "fp32"},
            implementation={"native_kind": "AttnResFwd",
                            "conditions": {"scope": "normalized_learned_residual_mixture"}},
            source=freeze_json(project_json(resolve_source(evidence.SOURCE_MODELS_KIMI_K3_PY.reference, "_apply_attention_residual"))),
            coverage={"kind": "complete_subgraph",
                      "limitations": ["native_residual_slot_order_requires_descriptor_evidence"]},
            fusion_status=("fused_existing" if attn_res_fused else "unfused_decomposed"),
            fusion_reason=(
                "shipping_attn_res_fwd_kernel"
                if attn_res_fused else "decomposed_attention_residual_fp32_chain"
            ),
            native_fusion_eligible=not is_eager,
        )
        return ops, output_cast.op_id, ready


RESIDUAL_BUILDERS = {"plain": Residual(), "hyper": HyperConnection(),
                     "lowrank_hyper": LowRankHyperConnection(),
                     "attention": AttentionResidual()}





#: Structural catalog reuse. The declared target graph is a pure function of
#: the case declaration and the probe geometry: no clock, request history or
#: measured value enters it. One probe of the same declaration re-executes every
#: operator through the Engine; only repeated frontend construction is skipped.
_GRAPH_CACHE_LIMIT = 2


def physical_global_ranks(
    runtime: Software, replicas: Iterable[int], *, machine: Hardware | None = None,
    stages: Iterable[int] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Global rank scope for DP replicas across declared stages via ``Topology.ranks``.

    The value is a scope, not an observed-owner substitution: W18F/W19F select
    the actual TP member (for example TP0 or TP2) from source provenance.
    """
    p = runtime.parallel
    tp = max(1, int(p.tp))
    dp = max(1, int(p.dp))
    pp = max(1, int(p.pp))
    pcp = max(1, int(p.pcp))
    stage_list = tuple(range(pp)) if stages is None else tuple(int(s) for s in stages)
    for stage in stage_list:
        if stage < 0 or stage >= pp:
            raise ModelingError(f"body_stage_outside_declared_pp:{stage}:{pp}")
    topo = None
    if machine is not None:
        from mindie_agent.sim.prediction.topology import Topology
        topo = Topology(machine, p)
    width = tp * pcp
    out = {}
    for replica in replicas:
        replica = int(replica)
        if replica < 0 or replica >= dp:
            raise ModelingError(f"body_replica_outside_declared_dp:{replica}:{dp}")
        if topo is not None:
            out[replica] = tuple(
                rank for stage in stage_list for rank in topo.ranks(replica, stage)
            )
        else:
            out[replica] = tuple(
                (replica * pp + stage) * width + offset
                for stage in stage_list
                for offset in range(width)
            )
    return out


def describe_included_components(
    case: Case | Mapping[str, JsonValue], *, scope: str = "body",
) -> dict[str, str | int | None]:
    """Return explicit component provenance so callers see body vs model/draft coverage."""
    parsed = parse_case(case)
    is_model_scope = str(scope) == "model"
    aux = parsed.model.auxiliary
    entries = parsed.runtime.metadata
    raw_proposals = declared_field(entries, "draft_proposal_tokens").value_or(0) or 0
    if not isinstance(raw_proposals, (str, int, float)):
        raise TypeError(
            "int() argument must be a string, a bytes-like object or a real number, "
            f"not '{type(raw_proposals).__name__}'"
        )
    proposals = int(raw_proposals)
    draft_layers = 0
    draft_kind: str | None = None
    if is_model_scope and proposals > 0 and aux.present:
        draft_mode = str(declared_field(entries, "draft_mode").value_or("") or "").strip().lower()
        # The coverage report selects the declared field even when its slot is
        # empty and reports zero layers for that slot, as in the legacy report.
        draft_kind = "mtp" if draft_mode == "mtp" else "dspark"
    return {
        "scope": str(scope),
        "target_layers": int(parsed.model.layers),
        "draft_layers": draft_layers,
        "draft_kind": draft_kind,
        "embedding_lm_head": is_model_scope,
    }
