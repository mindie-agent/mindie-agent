# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check packaged HotModels snapshots, checkpoint provenance and admission."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    CertificationScope,
    CertificationStatus,
    FiveTupleKey,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.catalog.loading import CONFIG_DIR, load_model
from mindie_agent.sim.catalog.model_validation import validate_plane1_executable_model
from mindie_agent.sim.catalog.npu_checkpoints import (
    resolve_checkpoint_metadata,
    resolve_default_checkpoint,
)
from mindie_agent.sim.catalog.weights import layer_weight_terms
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack_admission import (
    compute_model_checkpoint_fingerprint,
    evaluate_five_tuple_admission,
    load_five_tuple_ledger,
)

pytestmark = pytest.mark.tier1

PUBLISHER_CONFIGS = (
    ("glm-4.6", "zai-org/GLM-4.6", 92, 5120),
    ("glm-4.7", "zai-org/GLM-4.7", 92, 5120),
    ("qwen2.5-vl-72b", "Qwen/Qwen2.5-VL-72B-Instruct", 80, 8192),
    ("qwen3-0.6b", "Qwen/Qwen3-0.6B", 28, 1024),
    ("qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B", 40, 2048),
)


@pytest.mark.parametrize(("family", "repo", "layers", "hidden"), PUBLISHER_CONFIGS)
def test_packaged_publisher_checkpoint(family, repo, layers, hidden):
    model = load_model(family)
    # A publisher reference retains the repository ID on the catalog model.
    # All other fields, including every native layer, must match exactly.
    published = load_model(repo)
    assert published == replace(model, checkpoint_repo_id=repo)
    assert published.layer_plans is model.layer_plans
    assert (model.layers, model.body_layers, model.hidden_size) == (layers, layers, hidden)
    assert all(plan.index == index and plan.scope == "body" for index, plan in enumerate(model.layer_plans))
    provenance = lookup_curated_checkpoint(repo).value.provenance
    assert provenance.origin == "unquantized_native"
    assert provenance.descriptor_path == "config.json"
    assert len(provenance.source_revision) == 40
    config_bytes = (CONFIG_DIR / f"{family}.json").read_bytes()
    if family == "qwen2.5-vl-72b":
        config = json.loads(config_bytes)
        assert config.pop("qkv_bias") is True
        config_bytes = json.dumps(config, indent=2).encode()
    assert provenance.source_sha256 == sha256(config_bytes.removesuffix(b"\n")).hexdigest()
    validate_plane1_executable_model(model, language_model_only=model.vision.present)


def test_qwen_recurrent_sparse_vision_and_dense_geometry():
    model = load_model("qwen4-moe")
    assert model is load_model("qwen4_moe") is load_model("qwen4-35b-a3b")
    assert model is not load_model("qwen4-exp")
    assert dict(model.catalog_facts)["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert dict(model.catalog_facts)["max_position_embeddings"] == 1_048_576
    for index, plan in enumerate(model.layer_plans):
        assert (plan.num_experts, plan.top_k, plan.hc_lowrank) == (256, 8, 256)
        if index % 4 == 3:
            assert (plan.attention, plan.index_topk, plan.index_kpool) == ("gqa", 2048, 4)
            assert plan.index_kpool_compress and plan.index_k_owner_layer_id == index
        else:
            assert plan.attention == "gdn" and plan.recurrent_state_dtype == "fp32"
            assert plan.recurrent_state_elements == 32 * 128 * 128
    assert model.engram.present and model.vision.value.layers == 27
    assert model.auxiliary.value.mtp.value.layers == 1

    visual = load_model("qwen2.5-vl-72b")
    assert visual.vision.value.kind == "qwen2_5_vl" and visual.vision.value.layers == 32
    assert visual.lowering_hints.rope_parameters.value.mrope_section == Slot.of((16, 24, 24))
    assert all(plan.attention == "gqa" and plan.window == 0 for plan in visual.layer_plans)
    terms = layer_weight_terms(visual.layer_plans[0], visual)
    assert {term.name for term in terms if term.category == "qkv_bias"} == {
        "q_proj_bias", "k_proj_bias", "v_proj_bias",
    }

    dense = load_model("qwen3-0.6b")
    assert dense.tie_word_embeddings and not dense.vision.present and not dense.auxiliary.value.mtp.present
    assert all(plan.ffn == "dense" and plan.qk_norm for plan in dense.layer_plans)


@pytest.mark.parametrize("family", ("glm-4.6", "glm-4.7"))
def test_glm_rotary_and_router_geometry(family):
    model = load_model(family)
    assert [plan.ffn for plan in model.layer_plans] == ["dense"] * 3 + ["moe"] * 89
    assert all((plan.qk_rope_head_dim, plan.qk_nope_head_dim) == (64, 64) for plan in model.layer_plans)
    routed = model.layer_plans[3]
    assert routed.router_mode == "sigmoid" and routed.router_noaux_tc and routed.router_norm_topk
    assert (routed.num_experts, routed.top_k, routed.routed_scaling_factor) == (160, 8, 2.5)
    assert model.auxiliary.value.mtp.value.layers == 1


def test_deepseek_cache_ownership_and_kimi_draft_separation():
    deepseek = load_model("deepseek-v4-flash-0731")
    assert deepseek.layer_plans[0].cache_kind == "window_compressed"
    assert not deepseek.layer_plans[0].owns_index_k
    owner = deepseek.layer_plans[2]
    assert owner.owns_index_k and owner.index_k_owner_layer_id == owner.index

    kimi = load_model("kimi-k3")
    assert kimi.layer_plans[0].attention == "kda" and kimi.layer_plans[0].recurrent_state_elements > 0
    assert any(plan.attention == "mla" for plan in kimi.layer_plans)
    draft = kimi.auxiliary.value.dspark.value
    assert draft.kind == "dspark" and not draft.is_synthetic and draft.target_layer_ids


@pytest.mark.parametrize("family", ("minimax-m3", "minimax-m3.1-flash"))
def test_minimax_text_scope(family):
    model = load_model(family)
    with pytest.raises(ModelingError, match=f"^model_vision_unmodeled:{family}$"):
        validate_plane1_executable_model(model)
    validate_plane1_executable_model(model, language_model_only=True)
    with pytest.raises(ModelingError, match=f"^model_language_only_rejects_visual_media:{family}$"):
        validate_plane1_executable_model(model, language_model_only=True, has_visual_media=True)


@pytest.mark.parametrize(
    ("hw", "repo", "quant"),
    (
        ("a3", "Eco-Tech/Qwen4-35B-A3B-w4a8", "W8A8_DYNAMIC+W4A8_DYNAMIC"),
        ("a5", "Eco-Tech/Qwen4-35B-A3B-w4a8-mxfp", "W8A8_MXFP8+W4A8_MXFP"),
    ),
)
def test_qwen4_checkpoint_requires_preview_release(hw, repo, quant):
    default_ckpt = resolve_default_checkpoint("qwen4-moe", hw)
    assert default_ckpt.present
    assert default_ckpt.value.repo_id == repo
    assert default_ckpt.value.source_origin == "vllm_ascend_qwen4_preview_tutorial"
    assert not resolve_default_checkpoint("qwen4-moe", "a2").present
    resolved = resolve_checkpoint_metadata(repo, hw_family=hw)
    assert resolved.canonical_model == "qwen4-35b-a3b"
    assert resolved.quant_spec.value.name == quant
    assert resolved.checkpoint_quant_map.value.provenance.origin == "verified_checkpoint_descriptor"


def test_hotmodels_five_tuple_records_fail_closed():
    ledger = load_five_tuple_ledger()
    scope = CertificationScope("tp1", "decode", "eager", (), 1, (1, 1), (128, 128), (1, 1), (0, 0))
    families = {family for family, *_ in PUBLISHER_CONFIGS}
    entries = [entry for entry in ledger.entries if entry.family in families]
    assert {entry.family for entry in entries} == families
    for entry in entries:
        family = entry.family
        pin = StackReleasePin.ASCEND_QWEN4_PREVIEW if family == "qwen4-35b-a3b" else StackReleasePin.ASCEND_V0340RC1
        assert entry.stack_pin_and_cann == f"{pin.value}+{STAGE_E_OFFICIAL_TRACK_PINS[pin]}"
        fingerprint = compute_model_checkpoint_fingerprint(load_model(family))
        assert entry.model_checkpoint_fingerprint == fingerprint
        key = FiveTupleKey(family, fingerprint, entry.effective_quant_class, entry.hw_sku, entry.stack_pin_and_cann, scope)
        decision = evaluate_five_tuple_admission(
            key, ledger=ledger, admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
        )
        assert decision.status == entry.status == CertificationStatus.LOCKED
        assert decision.reason == "missing_scoped_clean_and_ood_calibration_evidence"
        with pytest.raises(ModelingError, match=decision.reason):
            evaluate_five_tuple_admission(key, ledger=ledger)
        if family == "qwen4-35b-a3b":
            for stock in (StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY):
                stock_key = replace(key, stack_pin_and_cann=f"{stock.value}+{STAGE_E_OFFICIAL_TRACK_PINS[stock]}")
                with pytest.raises(ModelingError, match="five_tuple_missing"):
                    evaluate_five_tuple_admission(stock_key, ledger=ledger)
