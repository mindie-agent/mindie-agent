# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi-K3.1 DSpark silicon parity, typed Spine policy, and draft lowering regressions."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import fields, replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.draft_geometry import native_draft_layer_plans
from mindie_agent.sim.catalog.ops import _gemm_logical, _vector_logical
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.graph_rewrite import (
    AffineLogicalRankRewrite,
    prepare_affine_ports_logical,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, _speculative
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, SpeculativeExecutionPolicy
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.draft_builders import (
    rewrite_mla_draft_body_prolog_logical,
)
from mindie_agent.sim.prediction.frontend.dspark_draft_builders import (
    MARKOV_ARGMAX_ABI,
    MARKOV_ARGMAX_KERNEL,
    MARKOV_MASKED_FILL_ABI,
    MARKOV_MASKED_FILL_KERNEL,
    MARKOV_NE_ABI,
    MARKOV_NE_KERNEL,
    build_markov_sampling_logical,
    build_prolog_head_adjustment_logical,
    markov_sampling_abis_sealed,
)
from mindie_agent.sim.prediction.frontend.iteration import _configured_spec_k
from mindie_agent.sim.prediction.values.typed import LoweringValue, produced_values_logical
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    attach_default_speculative_companion,
    resolve_speculative_companion,
)

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_MLA_PREVIEW = "Inferact/Kimi-K3.1-Pro-DSpark-preview"
_BLOCK5_DRAFT = "Inferact/Kimi-K3-DSpark-Block5"
_K31_LAYERS = 13
_DRAFT_LAYERS = 5
_TP4 = 4
_EP4 = 4
_DCP4 = 4
_PROMPT_TOKENS = 4096
_OUTPUT_TOKENS = 8
_SWA_PROPOSALS = 7
_PREVIEW_PROPOSALS = 6
_SWA_ACCEPTANCE = 4.5
_PREVIEW_ACCEPTANCE = 4.0
_PREVIEW_HEADS = 96
_PREVIEW_BLOCK_SIZE = 7
_PREVIEW_MARKOV_RANK = 512
_BLOCK5_HEADS = 64
_LOCAL_HEADS_TP4 = 24
_PADDED_HEADS_TP4 = 32
_LOCAL_HEADS_TP1 = 96
_PADDED_HEADS_TP1 = 128
_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64
_TARGET_ATTNRES_COUNT = 27
_SWA_ATTNRES_COUNT = 32
_PREVIEW_PROLOG_COUNT = 10
_A5_MLA_PROLOG_COUNT = 13
_SWA_SCATTER_COUNT = 10
_A5_MLA_SCATTER_COUNT = 10
_SWA_DRAFT_TP_ALLREDUCE_COUNT = 10
_MARKOV_VOCAB = 163840
_MARKOV_ROWS = 1
_FAIL_CLOSED_PROPOSALS = 3
_EXPLICIT_K = 7
_SEALED_STACK_FIELDS = frozenset({
    "model", "stack", "stack_revision", "capture", "speculation", "sequence_parallel",
})


def _k31_case(hw: str, **options):
    return compose_case("kimi-k3.1", hw, options={
        "admission_mode": _PROBE,
        "layers": _K31_LAYERS,
        "tp": _TP4,
        "ep": _EP4,
        "graph_capture_mode": "none",
        "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        **options,
    })


def _compile_model(case):
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return spine, invocation, plan, plan.kernels_by_rank[0][1]


def test_spine_speculative_policy_is_typed_and_fails_closed():
    case = _k31_case(
        _A3, quant="bf16", spec_method="dspark",
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    spine = CanonicalOriginSpine(case)
    step = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    env = spine.resolve_environment(step)
    state = env.stack_state
    assert isinstance(state, SealedStackState)
    assert {item.name for item in fields(state)} == _SEALED_STACK_FIELDS
    assert state.speculation.value == env.feature_plan.essence.speculative
    assert state.speculation.value.method == "dspark"
    assert state.speculation.value.num_speculative_tokens == _PREVIEW_PROPOSALS
    assert env.feature_plan.serving.kv_pool_storage == "paged"
    assert env.feature_plan.essence.kv_cache.kv_pool_storage == "paged"

    # Fail-closed when proposals arrive without a declared speculative method (no silent "mtp" fallback).
    plain_case = _k31_case(_A3, quant="bf16")
    plain_spine = CanonicalOriginSpine(plain_case)
    plain_env = plain_spine.resolve_environment(step)
    view = RequestView.create(
        "req_fail_closed", 1, _PROMPT_TOKENS, True, "decode",
        draft_verify=True, draft_proposal_tokens=_FAIL_CLOSED_PROPOSALS,
    )
    fail_step = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", requests=(view,), admission_mode=_PROBE)
    with pytest.raises(ModelingError, match=r"^unsupported_speculative_method:none$"):
        _speculative(plain_case, fail_step, {0: (view,)}, plain_env.feature_plan)


def test_spine_flat_slab_and_iteration_spec_k_use_typed_policies():
    base = _k31_case(_A5, quant="w4a8_mxfp", kv_cache_dtype="fp8_e4m3", enable_force_eplb=False)
    flat_runtime = replace(
        base.runtime,
        execution_overrides=replace(base.runtime.execution_overrides, kv_pool_storage="flat_slab"),
    )
    flat_case = replace(base, runtime=flat_runtime)
    spine = CanonicalOriginSpine(flat_case)
    env = spine.resolve_environment(StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE))
    assert env.feature_plan.serving.kv_pool_storage == "flat_slab"
    assert env.feature_plan.essence.kv_cache.kv_pool_storage == "flat_slab"

    # `_configured_spec_k` reads typed `SpeculativeExecutionPolicy` directly (no `runtime.dspark`).
    typed_rt = replace(
        base.runtime,
        dspark=EMPTY_SLOT,
        engine_feature_essence=Slot.of(EngineFeatureEssenceIR(
            speculative=SpeculativeExecutionPolicy(
                method="dspark", draft_mode="dspark", num_speculative_tokens=_EXPLICIT_K,
                acceptance_mode="uniform_geometric",
            ),
        )),
    )
    assert _configured_spec_k(typed_rt) == _EXPLICIT_K
    disabled_rt = replace(
        typed_rt,
        engine_feature_essence=Slot.of(EngineFeatureEssenceIR(
            speculative=SpeculativeExecutionPolicy(method="none", draft_mode="none", num_speculative_tokens=0),
        )),
    )
    assert _configured_spec_k(disabled_rt) == 0


def test_default_k31_pro_companion_and_explicit_overrides():
    resolved = resolve_speculative_companion("kimi-k3.1", method=Slot.of("dspark"))
    assert resolved.draft_model == _MLA_PREVIEW

    omitted = _k31_case(
        _A3, quant="bf16", spec_method="dspark",
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    upgraded_draft = CanonicalOriginSpine(omitted).case.model.auxiliary.value.dspark.value
    assert upgraded_draft.checkpoint_repo == _MLA_PREVIEW
    assert upgraded_draft.num_heads == _PREVIEW_HEADS
    assert upgraded_draft.block_size == _PREVIEW_BLOCK_SIZE
    assert upgraded_draft.markov_rank == _PREVIEW_MARKOV_RANK

    # Explicit checkpoint overrides continue to bind their exact declared geometry.
    target = _k31_case(_A5, quant="w4a8_mxfp", enable_force_eplb=False).model
    swa = attach_default_speculative_companion(
        target, "dspark", hw_family="a5", tp=_TP4, proposals=_SWA_PROPOSALS, draft_model=Slot.of(_SWA_DRAFT),
    ).auxiliary.value.dspark.value
    assert swa.context_projection_mode == "fused_kv_bank"
    assert swa.markov_rank == _PREVIEW_MARKOV_RANK
    block5 = attach_default_speculative_companion(
        target, "dspark", hw_family="a5", tp=_TP4, proposals=_PREVIEW_PROPOSALS, draft_model=Slot.of(_BLOCK5_DRAFT),
    ).auxiliary.value.dspark.value
    assert block5.num_heads == _BLOCK5_HEADS


@pytest.mark.parametrize(
    ("hw", "quant", "kv_dtype", "extra"),
    [
        (_A3, "bf16", "int8", {"sp": True, "enable_flashcomm1": True}),
        (_A5, "w4a8_mxfp", "fp8_e4m3", {"enable_force_eplb": False}),
    ],
)
def test_dspark_swa2048_fused_kv_bank_no_sp_single_norm_and_32_attnres(hw, quant, kv_dtype, extra):
    case = _k31_case(
        hw, quant=quant, kv_cache_dtype=kv_dtype, dcp=_DCP4,
        spec_method="dspark", draft_model=_SWA_DRAFT,
        mtp_proposal_tokens=_SWA_PROPOSALS, mtp_acceptance_length=_SWA_ACCEPTANCE,
        **extra,
    )
    _, _, _, kernels = _compile_model(case)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    # Fix 2.1: 1x fused KV-bank MatMul + 1x coalesced RoPE (no per-layer qkv_proj).
    assert "draft0.context_kv_bank" in op_ids
    assert "draft0.context_k_rope" in op_ids
    assert not any(oid.startswith("draft0.context_kv") and oid.endswith(".qkv_proj") for oid in op_ids)
    assert symbols["ScatterPaKvCache"] == _SWA_SCATTER_COUNT

    # Fix 2.3: single post-projection RmsNorm (`main_norm`), no duplicate `context_norm`.
    assert "draft0.main_norm" in op_ids
    assert "draft0.context_norm" not in op_ids

    # Fix 2.4: zero SP collectives inside dense GQA draft body; 10 standard TP AllReduces.
    draft_kernels = [kernel for kernel in kernels if kernel.occurrence_key[-1].startswith("draft0.")]
    assert not any(
        symbol in {"hcom_reduceScatter_", "PadV3"}
        or kernel.occurrence_key[-1].endswith((".sp_gather", ".sp_shard", ".sp_output_gather"))
        for kernel in draft_kernels
        for symbol in kernel.abi_binding.device_kernel_expansion
    )
    draft_body_allreduces = [
        kernel for kernel in draft_kernels
        if ".s0.l" in kernel.occurrence_key[-1]
        and "hcom_allReduce_" in kernel.abi_binding.device_kernel_expansion
    ]
    assert len(draft_body_allreduces) == _SWA_DRAFT_TP_ALLREDUCE_COUNT

    # Fix 2.6a: 27 target + 5 GQA DSpark aux-layer tap AttnResFwd = 32 total.
    assert symbols["AttnResFwd"] == _SWA_ATTNRES_COUNT


def test_dspark_preview_mla_body_prolog_v3_head_padding_and_27_attnres():
    case = _k31_case(
        _A3, quant="bf16", sp=True, enable_flashcomm1=True,
        spec_method="dspark", mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    _, _, _, kernels = _compile_model(case)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    assert "draft0.main_norm" in op_ids
    assert "draft0.context_norm" not in op_ids
    assert symbols["AttnResFwd"] == _TARGET_ATTNRES_COUNT
    assert symbols["MlaPrologV3"] == _PREVIEW_PROLOG_COUNT

    for layer in range(_DRAFT_LAYERS):
        prefix = f"draft0.s0.l{layer}"
        prolog = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.mla_prolog_v3")
        assert prolog.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
        assert prolog.spec.num_q_heads == _PADDED_HEADS_TP4
        q_nope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_nope_slice.affine.before.query_out.0"
        )
        q_rope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_rope_slice.affine.before.query_rope_out.0"
        )
        q_rope_pad = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.q_rope_pad")
        q_nope_pad = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.q_nope_pad")
        assert q_nope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_nope_slice.spec.affine_transfer.present
        assert q_nope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP4, _KV_LORA_RANK)
        assert q_rope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_rope_slice.spec.affine_transfer.present
        assert q_rope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP4, _QK_ROPE_DIM)
        assert "PadV3" in q_rope_pad.abi_binding.device_kernel_expansion
        assert q_rope_pad.output_ports[0].logical_shape[1:] == (_PADDED_HEADS_TP4, _QK_ROPE_DIM)
        assert "PadV3" in q_nope_pad.abi_binding.device_kernel_expansion
        assert q_nope_pad.output_ports[0].logical_shape[1:] == (_PADDED_HEADS_TP4, _KV_LORA_RANK)
        assert f"{prefix}.qkv_a" not in op_ids
        assert f"{prefix}.q_b" not in op_ids


def test_dspark_a5_tp1_mla_body_prolog_v3_with_staging_scatter_and_slice_only():
    case = _k31_case(
        _A5, quant="w4a8_mxfp", kv_cache_dtype="bf16", tp=1, dp=4, ep=4, enable_force_eplb=False,
        spec_method="dspark", mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    _, _, _, kernels = _compile_model(case)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    assert symbols["MlaPrologV3"] == _A5_MLA_PROLOG_COUNT
    assert symbols["ScatterPaKvCache"] == _A5_MLA_SCATTER_COUNT
    assert symbols["AttnResFwd"] == _TARGET_ATTNRES_COUNT

    for layer in range(_DRAFT_LAYERS):
        prefix = f"draft0.s0.l{layer}"
        prolog = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.mla_prolog_v3")
        assert prolog.spec.num_q_heads == _PADDED_HEADS_TP1
        scatter = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.kv_scatter")
        assert scatter.abi_binding.device_kernel_expansion == ("ScatterPaKvCache",)
        q_nope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_nope_slice.affine.before.query_out.0"
        )
        q_rope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_rope_slice.affine.before.query_rope_out.0"
        )
        assert q_nope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_nope_slice.spec.affine_transfer.present
        assert q_nope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP1, _KV_LORA_RANK)
        assert q_rope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_rope_slice.spec.affine_transfer.present
        assert q_rope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP1, _QK_ROPE_DIM)
        assert f"{prefix}.q_nope_pad" not in op_ids
        assert f"{prefix}.q_rope_pad" not in op_ids


def test_draft_geometry_does_not_copy_target_mla_output_gate_onto_dspark():
    target = _k31_case(_A3, quant="bf16").model
    gated_layers = tuple(
        replace(layer, mla_output_gate=True, mla_use_nope=True)
        if layer.attention == "mla" else layer
        for layer in target.layer_plans
    )
    gated_target = replace(target, layer_plans=gated_layers)
    dspark_draft = DraftSpec(
        kind="dspark", layers=_DRAFT_LAYERS, hidden_size=target.hidden_size,
        intermediate_size=target.intermediate_size,
        num_heads=_PREVIEW_HEADS, num_kv_heads=1, head_dim=192,
        q_width=_PREVIEW_HEADS * 192, kv_width=_KV_LORA_RANK + _QK_ROPE_DIM,
        q_lora_rank=1536, kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=128, qk_rope_head_dim=_QK_ROPE_DIM, v_head_dim=128,
        attention_kind="mla", mla_variant="latent_mla",
        independent_context=True, context_projection_mode="mla_prolog",
    )
    dspark_plans = native_draft_layer_plans(gated_target, dspark_draft)
    assert all(not plan.mla_output_gate and not plan.mla_use_nope for plan in dspark_plans)

    mtp_draft = replace(dspark_draft, kind="mtp", independent_context=False, context_projection_mode="none")
    mtp_plans = native_draft_layer_plans(gated_target, mtp_draft)
    assert all(plan.mla_output_gate for plan in mtp_plans)


def _prepare_affine_logical(nodes: tuple[LogicalOpNode, ...]) -> AffineLogicalRankRewrite:
    by_id = {node.op_id: node for node in nodes}
    values = {node.op_id: produced_values_logical(node) for node in nodes}
    edges = {
        node.op_id: (tuple(d for d in node.data_deps if d not in node.control_deps), node.control_deps)
        for node in nodes
    }

    def _bind(
        node: LogicalOpNode,
        deps: tuple[str, ...],
        vals: Mapping[str, tuple[LoweringValue, ...]],
        _by_id: Mapping[str, LogicalOpNode],
    ) -> tuple[LoweringValue, ...]:
        return producer_input_values_logical(replace(node, data_deps=deps), vals)

    return prepare_affine_ports_logical(nodes, 0, by_id, values, edges, _bind, frozenset(), {})


def test_markov_sampling_ops_emit_typed_vector_ssa_and_bind_masked_fill():
    logits = _vector_logical(
        op_id="draft0.markov_bias_0", deps=(), stage=0, layer=-1, requests=("req0",),
        shape=(_MARKOV_ROWS, _MARKOV_VOCAB), dtype="bf16",
        family="elementwise", phase="draft",
    )
    ne_op, fill_op, argmax_op = build_markov_sampling_logical(
        logits_node=logits, step_index=0, prefix="draft0.",
        rows=_MARKOV_ROWS, vocab_size=_MARKOV_VOCAB, dtype="bf16",
        stage=0, requests=("req0",), phase="draft",
    )
    assert ne_op.execution.lowering.native_implementation.value.abi_id.value == MARKOV_NE_ABI
    assert ne_op.execution.lowering.native_implementation.value.native_kinds == (MARKOV_NE_KERNEL,)
    assert isinstance(ne_op.semantics.value, VectorSemantics)
    assert ne_op.semantics.value.terms[0].kind == "compare"
    assert ne_op.semantics.value.terms[0].operation == "ne"
    assert ne_op.semantics.value.terms[0].output_dtype == DTypeCode.BOOL

    assert fill_op.execution.lowering.native_implementation.value.abi_id.value == MARKOV_MASKED_FILL_ABI
    assert fill_op.execution.lowering.native_implementation.value.native_kinds == (MARKOV_MASKED_FILL_KERNEL,)
    assert isinstance(fill_op.semantics.value, VectorSemantics)
    assert tuple(term.operation for term in fill_op.semantics.value.terms) == ("expand", "where")

    assert argmax_op.execution.lowering.native_implementation.value.abi_id.value == MARKOV_ARGMAX_ABI
    assert argmax_op.execution.lowering.native_implementation.value.native_kinds == (MARKOV_ARGMAX_KERNEL,)
    assert isinstance(argmax_op.semantics.value, VectorSemantics)
    assert argmax_op.semantics.value.terms[0].kind == "reduce"
    assert argmax_op.semantics.value.terms[0].reduction.present
    assert argmax_op.semantics.value.terms[0].output_dtype == DTypeCode.INT64

    # Sealed MaskedFill ABI must match fill_op's exact draft port contract across A3 and A5.
    registry = resolve_abi_registry()
    fill_input_roles = tuple(port.port.value for port in fill_op.ports.tensor_inputs)
    fill_output_roles = tuple(port.port.value for port in fill_op.ports.tensor_outputs)
    assert fill_input_roles == ("self", "mask")
    assert fill_output_roles == ("self",)
    for arch in ("A3", "A5"):
        entries = registry.lookup(MARKOV_MASKED_FILL_ABI, arch)
        assert entries
        assert any(
            entry.device_kernel_expansion == (MARKOV_MASKED_FILL_KERNEL,)
            and "draft" in entry.allowed_model_scopes
            and ("self:bf16:ND:dense::none", "mask:bool:ND:dense::none") in entry.dtype_tuple
            and ("self:bf16:ND",) in entry.allowed_output_tuples
            for entry in entries
        )
        # Auto-expansion remains gated until Merge Gate 2 seals aclnnNeTensor & aclnnArgMax.
        assert markov_sampling_abis_sealed(arch) == bool(
            registry.lookup(MARKOV_NE_ABI, arch) and registry.lookup(MARKOV_ARGMAX_ABI, arch)
        )


def test_rewrite_mla_draft_body_prolog_preserves_scale_cache_controls_and_exits():
    case = _k31_case(
        _A3, quant="bf16", sp=True, enable_flashcomm1=True,
        spec_method="dspark", mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    spine = CanonicalOriginSpine(case)
    target = spine.case.model
    draft = target.auxiliary.value.dspark.value
    draft_plans = native_draft_layer_plans(target, draft)
    draft_model = replace(target, layers=len(draft_plans), layer_plans=draft_plans)
    plan = draft_plans[0]
    rows = 2
    common = {"stage": 0, "layer": 0, "requests": ("req0",), "phase": "draft"}
    prefix = "draft0.s0.l0"

    ext_gate = _vector_logical(
        op_id="draft0.ext_gate", deps=(), shape=(rows, draft.hidden_size),
        dtype="bf16", family="elementwise", stage=0, layer=-1, requests=("req0",), phase="draft",
    )
    norm1 = _vector_logical(
        op_id=f"{prefix}.norm1", deps=(ext_gate.op_id,), shape=(rows, draft.hidden_size),
        dtype="bf16", family="rmsnorm", **common,
    )
    qkv_a = _gemm_logical(
        op_id=f"{prefix}.qkv_a", deps=(norm1.op_id,), m=rows,
        n=plan.q_lora_rank + plan.kv_lora_rank + plan.qk_rope_head_dim, k=draft.hidden_size,
        quant=draft_model.quant.value, category="mla", family="gemm",
        ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(ext_gate.op_id)),))),
        **common,
    )
    q_absorb = _gemm_logical(
        op_id=f"{prefix}.q_absorb", deps=(qkv_a.op_id,), m=rows,
        n=_LOCAL_HEADS_TP4 * plan.kv_lora_rank, k=plan.q_lora_rank,
        quant=draft_model.quant.value, category="mla", family="gemm", **common,
    )
    rotary = _vector_logical(
        op_id=f"{prefix}.rotary", deps=(qkv_a.op_id,),
        shape=(rows, _LOCAL_HEADS_TP4, plan.qk_rope_head_dim),
        dtype="bf16", family="elementwise", **common,
    )
    scale_geom = TensorGeometry(PortName("scale_cache"), Slot.of(DTypeCode.FP16), Slot.of((rows, 1)))
    kv_store = _vector_logical(
        op_id=f"{prefix}.kv_store", deps=(rotary.op_id,),
        shape=(rows, plan.kv_lora_rank + plan.qk_rope_head_dim),
        dtype="bf16", family="kv_compress_epilog",
        returns=("scale_cache",),
        ports=OpPortContract(
            tensor_outputs=(scale_geom,),
            published_call_output=Slot.of(PortName("kv_published")),
            component_exit=Slot.of(True),
        ),
        **common,
    )
    attn = _vector_logical(
        op_id=f"{prefix}.latent_attention0", deps=(q_absorb.op_id, rotary.op_id, kv_store.op_id),
        shape=(rows, _LOCAL_HEADS_TP4, plan.kv_lora_rank), dtype="bf16", family="attention",
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId(kv_store.op_id), PortName("scale_cache")),)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId(kv_store.op_id)),)),
        ),
        **common,
    )
    observer = _vector_logical(
        op_id=f"{prefix}.after_kv", deps=(attn.op_id,), shape=(rows, draft.hidden_size),
        dtype="bf16", family="elementwise",
        ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId(kv_store.op_id)),))),
        **common,
    )
    rewritten = rewrite_mla_draft_body_prolog_logical(
        (ext_gate, norm1, qkv_a, q_absorb, rotary, kv_store, attn, observer),
        model=draft_model, runtime=spine.case.runtime, mode="draft",
        machine=spine.case.machine, target_model=target,
    )
    by_id = {op.op_id: op for op in rewritten}
    prolog = by_id[f"{prefix}.mla_prolog_v3"]
    assert prolog.ports.published_call_output == Slot.of(PortName("kv_published"))
    assert prolog.ports.component_exit == Slot.of(True)
    assert any(out.name == "scale_cache" for out in prolog.logical_outputs)
    assert any(geom.port == PortName("scale_cache") for geom in prolog.ports.tensor_outputs)
    assert prolog.ports.control_edges == Slot.of((ControlEdgeRecord(NodeId(ext_gate.op_id)),))

    rewired_attn = by_id[attn.op_id]
    assert rewired_attn.ports.input_bindings == Slot.of((
        PortBindingRecord(NodeId(prolog.op_id), PortName("scale_cache")),
    ))
    assert rewired_attn.ports.control_edges == Slot.of((
        ControlEdgeRecord(NodeId(prolog.op_id), "control_deps", Slot.of(NodeId(kv_store.op_id))),
    ))
    rewired_obs = by_id[observer.op_id]
    assert rewired_obs.ports.control_edges == Slot.of((
        ControlEdgeRecord(NodeId(prolog.op_id), "control_deps", Slot.of(NodeId(kv_store.op_id))),
    ))

    # Narrowed head views legalize to zero-copy alias at rows=1 and explicit Slice at rows=2.
    for test_rows, expected_slices in ((1, 0), (2, 2)):
        src = replace(
            prolog,
            ports=replace(
                prolog.ports,
                tensor_outputs=(
                    TensorGeometry(
                        PortName("output"), Slot.of(DTypeCode.BF16),
                        Slot.of((test_rows, plan.q_lora_rank + plan.kv_lora_rank + plan.qk_rope_head_dim)),
                    ),
                    TensorGeometry(
                        PortName("query_out"), Slot.of(DTypeCode.BF16),
                        Slot.of((test_rows, _PADDED_HEADS_TP4, _KV_LORA_RANK)),
                    ),
                    TensorGeometry(
                        PortName("query_rope_out"), Slot.of(DTypeCode.BF16),
                        Slot.of((test_rows, _PADDED_HEADS_TP4, _QK_ROPE_DIM)),
                    ),
                ),
            ),
        )
        head_ops, _, _ = build_prolog_head_adjustment_logical(
            layer_prefix=prefix, prolog_id=src.op_id, rows=test_rows,
            prepared_heads=_PADDED_HEADS_TP4, local_heads=_LOCAL_HEADS_TP4,
            kv_lora_rank=_KV_LORA_RANK, qk_rope_head_dim=_QK_ROPE_DIM,
            dtype="bf16", staging_scatter=True, layer_common=common,
        )
        assert all(op.semantic_kind == "view" and op.ports.affine_realizations for op in head_ops)
        affine = _prepare_affine_logical((src, *head_ops))
        slice_transfers = [t for t in affine.transfers.values() if t.kind == "Slice"]
        assert len(slice_transfers) == expected_slices


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_k31_dspark_markov_sampling_and_plan_on_live_sku() -> None:
    import torch
    import torch_npu
    from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
    from mindie_agent.sim.public.sdk import evaluate_step
    from mindie_agent.sim.schema.step import OriginStepEvaluation

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    dev = torch.device("npu:0")
    logits = torch.tensor([[0.1, 2.5, 1.3, 0.4]], device=dev, dtype=torch.float32)
    banned = torch.ne(torch.tensor([[0, 1, 0, 0]], device=dev, dtype=torch.int32), 0)
    masked = logits.masked_fill(banned, float("-inf"))
    selected = torch.argmax(masked, dim=-1)
    torch_npu.npu.synchronize()
    assert selected.cpu().tolist() == [2]

    case = compose_case("kimi-k3.1", sku, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "dp": 1, "ep": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
        "graph_capture_mode": "none", "prompt_tokens": 512, "output_tokens": 8,
    })
    request = StepRequest("decode", tokens=4, context=512, sequences=1, scope="model", admission_mode=_PROBE)
    ev = evaluate_step(case, request)
    assert isinstance(ev, OriginStepEvaluation)
    ev.physical_plan.validate_executable_abis()
    assert ev.physical_plan.hardware_env.canonical_sku == sku and ev.span_ms > 0.0
    kernels = ev.physical_plan.kernels_by_rank[0][1]
    assert any(k.occurrence_key[-1].startswith("draft0.") for k in kernels)
    assert all(k.family != "elementwise_generic" for k in kernels)
