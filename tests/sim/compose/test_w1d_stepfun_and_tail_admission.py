# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock admission tests for Step-3.5/3.7-Flash, MiniMax-M2 EAGLE3, and tail models."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.checkpoint_models import CHECKPOINT_MODELS
from mindie_agent.sim.catalog.quant import parse_quant_recipe
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose.inputs import validate_plane1_executable_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    RecoverSsmKvTransfer,
    validate_recover_ssm_eligibility,
)

_A3_SKU = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY.value
_DECODE_STEP = StepRequest("decode", tokens=1, context=136, sequences=1, scope="model", admission_mode=_PROBE)


@pytest.mark.parametrize(("model_key", "quant"), [
    ("step-3.5-flash", "bf16"),
    ("step-3.5-flash", "w8a8_dynamic"),
    ("step-3.7-flash", "w8a8_dynamic"),
])
def test_step_flash_models_achieve_complete_coverage_and_admit(model_key: str, quant: str) -> None:
    case = compose_case(
        model_key,
        _A3_SKU,
        options={
            "layers": 4,
            "tp": 1,
            "dp": 8,
            "ep": 8,
            "quant": quant,
            "kv_cache_dtype": "bf16",
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 8,
            "admission_mode": _PROBE,
            "stack_version": _NIGHTLY,
        },
    )
    assert case.model.coverage.status == "complete"
    assert not case.model.coverage.unmodeled_features
    moe_layers = [p for p in case.model.layer_plans if p.ffn == "moe"]
    assert moe_layers and all(p.router_mode == "sigmoid" for p in moe_layers)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(_DECODE_STEP)
    assert invocation.logical_graph.nodes_by_rank


def test_step_flash_router_activation_propagates_and_rejects_unknown() -> None:
    base = dict(CHECKPOINT_MODELS["step-3.5-flash"])
    soft = build_model_spec("step-3.5-flash-softmax", {**base, "moe_router_activation": "softmax"})
    assert soft.coverage.status == "complete"
    assert all(p.router_mode == "softmax" for p in soft.layer_plans if p.ffn == "moe")
    assert dict(soft.catalog_facts)["normalization"]["norm_weight_offset"] == 1.0
    with pytest.raises(ModelingError, match="model_config_step5_router_activation_unsupported"):
        build_model_spec("step-3.5-flash-bad", {**base, "moe_router_activation": "entmax"})


def test_step_37_flash_text_scope_rejects_visual_media() -> None:
    case = compose_case(
        "step-3.7-flash",
        _A3_SKU,
        options={"layers": 4, "tp": 1, "dp": 8, "ep": 8, "quant": "bf16", "prompt_tokens": 64, "output_tokens": 8, "admission_mode": _PROBE},
    )
    with pytest.raises(ModelingError, match="model_language_only_rejects_visual_media"):
        CanonicalOriginSpine(case).resolve_environment(
            replace(_DECODE_STEP, media_tokens_per_sequence=Slot.of(256)),
        )


@pytest.mark.parametrize("model_key", ["minimax-m2", "minimax-m2.5", "minimax-m2.7"])
def test_minimax_m2_eagle3_attaches_published_draft_and_resolves(model_key: str) -> None:
    plain = load_model(model_key)
    assert not plain.auxiliary.present
    case = compose_case(
        model_key,
        _A3_SKU,
        options={
            "layers": 4,
            "tp": 4,
            "dp": 2,
            "ep": 8,
            "quant": "w8a8_dynamic",
            "kv_cache_dtype": "bf16",
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 4,
            "spec_method": "eagle3",
            "mtp_proposal_tokens": 3,
            "mtp_acceptance_length": 2.5,
            "admission_mode": _PROBE,
            "stack_version": _NIGHTLY,
        },
    )
    assert case.model.auxiliary.present and case.model.auxiliary.value.mtp.present
    draft = case.model.auxiliary.value.mtp.value
    assert draft.kind == "eagle3"
    assert draft.checkpoint_repo == "thoughtworks/MiniMax-M2.5-Eagle3"
    assert (draft.layers, draft.hidden_size, draft.intermediate_size, draft.num_heads, draft.num_kv_heads) == (
        1, 3072, 8192, 24, 8,
    )
    assert draft.vocab_size == 32000
    assert draft.target_layer_ids == (1, 2, 3)
    invocation = CanonicalOriginSpine(case).resolve_invocation(_DECODE_STEP)
    assert invocation.logical_graph.nodes_by_rank


def test_qwen25_vl_72b_text_scopes_vision_window_gap_but_rejects_visual_and_non_vision_gaps() -> None:
    raw = load_model("qwen2.5-vl-72b")
    assert raw.coverage.unmodeled_features == ("vision_window_attention:full_attention_proxy",)

    # Real visual media without language_model_only must remain strictly rejected.
    with pytest.raises(ModelingError, match="model_coverage_incomplete:partial:qwen2.5-vl-72b"):
        validate_plane1_executable_model(raw, infer_text_scope=True, has_visual_media=True)

    # Non-vision coverage gaps alongside a vision gap must remain strictly rejected.
    coverage_with_extra_gap = replace(
        raw.coverage,
        unmodeled_features=(*raw.coverage.unmodeled_features, "unrecognized_config_field:custom_extra"),
    )
    with pytest.raises(ModelingError, match="model_coverage_incomplete:partial:qwen2.5-vl-72b"):
        validate_plane1_executable_model(
            replace(raw, coverage=coverage_with_extra_gap), infer_text_scope=True, has_visual_media=False,
        )

    # Text-only compose scopes cleanly and rejects subsequent visual media tokens.
    case = compose_case(
        "qwen2.5-vl-72b",
        _A3_SKU,
        options={
            "layers": 2,
            "tp": 4,
            "quant": "w8a8_dynamic",
            "kv_cache_dtype": "bf16",
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 1,
            "admission_mode": _PROBE,
            "stack_version": _NIGHTLY,
        },
    )
    assert case.model.coverage.status == "complete"
    spine = CanonicalOriginSpine(case)
    assert spine.resolve_invocation(_DECODE_STEP).logical_graph.nodes_by_rank
    with pytest.raises(ModelingError, match="model_language_only_rejects_visual_media"):
        spine.resolve_environment(replace(_DECODE_STEP, media_tokens_per_sequence=Slot.of(128)))


@pytest.mark.parametrize(("model_key", "quant", "kv", "expected_layers", "expected_experts"), [
    ("mixtral-8x7b", "bf16", "bf16", 32, 8),
    ("llama2-7b-hf", "fp16", "fp16", 32, 0),
])
def test_mixtral_and_llama2_registered_checkpoints_admit_and_resolve(
    model_key: str, quant: str, kv: str, expected_layers: int, expected_experts: int,
) -> None:
    loaded = load_model(model_key)
    assert loaded.layers == expected_layers
    assert loaded.num_experts == expected_experts
    assert loaded.coverage.status == "complete"
    case = compose_case(
        model_key,
        _A3_9382,
        options={
            "layers": 4,
            "tp": 1,
            "quant": quant,
            "kv_cache_dtype": kv,
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 1,
            "admission_mode": _PROBE,
            "stack_version": _NIGHTLY,
        },
    )
    assert CanonicalOriginSpine(case).resolve_invocation(_DECODE_STEP).logical_graph.nodes_by_rank


def test_qwen3_06b_w8a16_admits_plane1_while_w4a16_stays_strictly_rejected() -> None:
    assert parse_quant_recipe("w8a16").projection_preset == "w8a16"
    assert parse_quant_recipe("w4a16").projection_preset == "w4a16"

    case = compose_case(
        "qwen3-0.6b",
        _A3_9382,
        options={
            "layers": 4,
            "tp": 1,
            "quant": "w8a16",
            "kv_cache_dtype": "bf16",
            "prompt_tokens": 128,
            "output_tokens": 16,
            "concurrency": 1,
            "admission_mode": _PROBE,
            "stack_version": _NIGHTLY,
        },
    )
    assert case.model.quant.present and case.model.quant.value.weight_format == "int8"

    with pytest.raises(ModelingError, match=r"model_(quant_method|effective_quant)_unsupported:w4a16"):
        compose_case(
            "qwen3-0.6b",
            _A3_SKU,
            options={
                "layers": 4,
                "tp": 1,
                "quant": "w4a16",
                "kv_cache_dtype": "bf16",
                "prompt_tokens": 128,
                "output_tokens": 16,
                "concurrency": 1,
                "admission_mode": _PROBE,
                "stack_version": _NIGHTLY,
            },
        )


def test_gdn_recoverssm_rejects_non_mooncake_kv_connector_and_accepts_mooncake() -> None:
    model = load_model("qwen3.6-35b-a3b")
    parallel = ParallelSpec(tp=4, dp=1, pp=1, ep=4)

    bad_xfer = Slot.of(RecoverSsmKvTransfer(connector="AscendStoreConnector", role="kv_both"))
    with pytest.raises(ModelingError, match="gdn_recoverssm_unsupported_kv_connector:AscendStoreConnector"):
        validate_recover_ssm_eligibility(
            model,
            recover_ssm_arg=Slot.of(True),
            track="shipping",
            parallel=parallel,
            spec_method="ngram",
            proposal_count=3,
            enable_prefix_caching=True,
            mamba_cache_mode=Slot.of("align"),
            kv_transfer_config=bad_xfer,
        )

    ok_xfer = Slot.of(RecoverSsmKvTransfer(connector="MooncakeConnectorV2", role="kv_both"))
    elig = validate_recover_ssm_eligibility(
        model,
        recover_ssm_arg=Slot.of(True),
        track="shipping",
        parallel=parallel,
        spec_method="ngram",
        proposal_count=3,
        enable_prefix_caching=True,
        mamba_cache_mode=Slot.of("align"),
        kv_transfer_config=ok_xfer,
    )
    assert elig.enabled and elig.explicitly_requested and not elig.rejection_reason


def test_step_flash_curated_w8a8_gemma_norm_and_fused_moe_gating() -> None:
    """Step-3.7-Flash W8A8 preserves curated FLOAT projections, standalone GemmaRmsNorm, and MoeGatingTopK."""
    from collections import Counter

    from mindie_agent.sim.public.api_support import compile_origin_step
    from mindie_agent.sim.schema.workload import RequestView

    case = compose_case(
        "step-3.7-flash",
        _A3_SKU,
        options={
            "layers": 4, "tp": 4, "dp": 1, "ep": 4,
            "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16",
            "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
            "admission_mode": _PROBE,
        },
    )
    norm_facts = dict(case.model.catalog_facts)["normalization"]
    assert norm_facts["fp32_residual"] is False
    assert norm_facts["standalone_gemma_rmsnorm"] is True
    assert all(p.router_norm_topk for p in case.model.layer_plans if p.ffn == "moe")
    step = StepRequest(
        "decode", requests=(RequestView("r0", 128, 128, 1, "decode"),), admission_mode=_PROBE,
    )
    _, _, _, plan = compile_origin_step(case, step)
    l3 = Counter(op.abi_binding.aclnn_symbol for op in plan.kernels_by_rank[0][1] if ".l3." in op.occurrence_key[-1])
    assert l3["aclnnGemmaRmsNorm"] == 2
    assert l3["aclnnAddRmsNorm"] == 0
    assert l3["aclnnMoeGatingTopK"] == 1
    assert l3["aclnnTopk"] == 0
    assert l3["aclnnMatmul"] == 6
    assert l3["aclnnQuantMatmulV5"] == 0
    # Guard: MiniMax-M3, Stock-GDN, Gemma-4, and Step-5 must NOT set standalone_gemma_rmsnorm.
    for other in ("minimax-m3", "qwen3.5-35b-a3b", "gemma-4-26b-a4b", "step-5-preview"):
        other_norm = dict(load_model(other).catalog_facts).get("normalization") or {}
        assert not other_norm.get("standalone_gemma_rmsnorm"), other


def test_gemma4_a5_mxfp4_fuses_both_norm1_and_sandwich_norm2_with_binding() -> None:
    """Gemma-4-26B A5 w4a4_mxfp4 binds curated MXFP checkpoint and fuses norm1 + sandwich norm2."""
    from collections import Counter

    from mindie_agent.sim.public.api_support import compile_origin_step
    from mindie_agent.sim.schema.workload import RequestView

    case = compose_case(
        "gemma-4-26b-a4b",
        "Ascend950DT_9582",
        options={
            "tp": 2, "dp": 2, "ep": 4, "layers": 2, "n_routed_experts": 64,
            "quant": "w4a4_mxfp4", "enable_force_eplb": True,
            "sp": False, "enable_flashcomm1": False,
            "graph_capture_mode": "decode_only_graph_capture",
            "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
            "admission_mode": _PROBE,
        },
    )
    views = (RequestView("r0", 4096, 4096, 1, "decode"),)
    step = StepRequest(
        "decode", requests=views, requests_by_replica=((0, views), (1, views)), admission_mode=_PROBE,
    )
    _, _, prog, plan = compile_origin_step(case, step)
    l0 = Counter(op.abi_binding.aclnn_symbol for op in plan.kernels_by_rank[0][1] if ".l0." in op.occurrence_key[-1])
    assert l0["aclnnRmsNormDynamicMxQuant"] == 2
    norm2, = (node for node in prog.nodes_by_rank[0][1] if node.op_id == "s0.l0.norm2")
    assert tuple(item.binding.consumer_role for item in norm2.source_bindings) == ("pre_ffn_norm",)
    # Regression guard: BSPD16 sandwich residual_add keeps 2D (tokens, hidden) shape so UB tiling fits.
    from mindie_agent.sim.public.sdk import evaluate_step

    step_bs16 = StepRequest("decode", tokens=1, context=4096, sequences=(16, 16), scope="model", admission_mode=_PROBE)
    evaluate_step(case, step_bs16)


def test_qkv_norm_rope_tags_1d_text_while_preserving_mrope_and_quant_guards() -> None:
    """1D text stamps split_qkv_rmsnorm_rope_kernel native_kind; static W8A8/C8 checkpoints are never hijacked."""
    from mindie_agent.sim.public.api_support import compile_origin_step
    from mindie_agent.sim.schema.workload import RequestView

    views = (RequestView("r0", 128, 128, 1, "decode"),)
    step = StepRequest("decode", requests=views, admission_mode=_PROBE)

    q30b = compose_case(
        "qwen3-30b-a3b", _A3_SKU,
        options={"tp": 4, "dp": 1, "ep": 4, "layers": 2, "quant": "w8a8_dynamic",
                 "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "admission_mode": _PROBE},
    )
    assert q30b.model.quant.present and q30b.model.quant.value.name.upper() == "W8A8_DYNAMIC"
    _, _, prog_q30b, _ = compile_origin_step(q30b, step)
    rope_q30b = next(n for n in prog_q30b.nodes_by_rank[0][1] if n.op_id == "s0.l0.rope")
    assert rope_q30b.logical_attrs.native_kind.present
    assert rope_q30b.logical_attrs.native_kind.value.value == "split_qkv_rmsnorm_rope_kernel"

    q35 = compose_case(
        "qwen3.5-35b-a3b", _A3_SKU,
        options={"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16",
                 "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "admission_mode": _PROBE},
    )
    _, _, prog_q35, _ = compile_origin_step(q35, step)
    rope_q35 = next(n for n in prog_q35.nodes_by_rank[0][1] if n.op_id == "s0.l3.rope")
    assert not rope_q35.logical_attrs.native_kind.present or (
        rope_q35.logical_attrs.native_kind.value.value != "split_qkv_rmsnorm_rope_kernel"
    )

    q32b = compose_case(
        "qwen3-32b", _A3_SKU,
        options={"tp": 4, "dp": 1, "ep": 1, "layers": 2, "quant": "w8a8_dynamic",
                 "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "admission_mode": _PROBE},
    )
    assert q32b.model.kv_dtype == "bf16"
