# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regressions for the W1c checkpoint, recurrent-cache and companion contracts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mindie_agent.sim import compose_case, parse_case
from mindie_agent.sim.catalog import load_model, normalize_model
from mindie_agent.sim.catalog.draft_weights import draft_terms
from mindie_agent.sim.catalog.npu_checkpoints import resolve_checkpoint_metadata
from mindie_agent.sim.catalog.speculative_state import speculative_state_plan
from mindie_agent.sim.catalog.weights import stage_weight_terms
from mindie_agent.sim.compose.inputs import prepare_speculation
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_quant
from mindie_agent.sim.model_catalog import load_model as model_catalog_load
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.stacks.vllm_ascend.checkpoint_registry import lookup_default_checkpoint_repo
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import build_cache_state_abis
from mindie_agent.sim.stacks.vllm_ascend.speculative import (
    attach_speculative_companion,
    resolve_speculative_companion,
)


def test_s2_01_pd_producer_and_consumer_allocate_their_own_dtype():
    model = load_model("qwen3-32b")
    producer = resolve_checkpoint_quant(model, hw_family="a3", role="pd_prefill", kv_cache_dtype="c8")
    consumer = resolve_checkpoint_quant(model, hw_family="a3", role="pd_decode", kv_cache_dtype="int8")
    assert (producer.cache_state_abi.main_kv_dtype, producer.cache_state_abi.prefill_kv_handoff_dtype) == ("bf16", "int8")
    assert (consumer.cache_state_abi.main_kv_dtype, consumer.cache_state_abi.prefill_kv_handoff_dtype) == ("int8", None)
    assert producer.quant_sha256 != consumer.quant_sha256

    options = dict(tp=4, layers=1, kv_cache_dtype="int8", prompt_tokens=64, output_tokens=2)
    prefill = compose_case("qwen3-32b", "a3", role="pd_prefill", ttft_slo_ms=100, **options)
    decode = compose_case("qwen3-32b", "a3", role="pd_decode", tpot_slo_ms=50, **options)
    assert Memory(parse_case(prefill)).cache_bytes(32768, phase="prefill") == (33554432,)
    assert Memory(parse_case(decode)).cache_bytes(32768, phase="decode") == (16777216,)


def test_s3_06_curated_precedes_stack_default_and_caller_quant_wins():
    model = load_model("kimi-k2-thinking")
    checkpoint = "Eco-Tech/KIMI-k2-Thinking-W8A8-QuaRot"
    assert lookup_default_checkpoint_repo(model.name, "a5") == checkpoint
    assert lookup_default_checkpoint_repo(model.name, "other") is None
    result = resolve_checkpoint_quant(model, hw_family="Ascend950DT_9582", stack_default="w4a16")
    assert result.curated_checkpoint_id == checkpoint
    assert {layer.quant_origin for layer in result.layer_bindings} == {"curated_checkpoint"}
    assert result.layer_bindings[-1].ffn_routed_weight == "int8"
    overridden = resolve_checkpoint_quant(model, hw_family="a5", runtime_quant="bf16", stack_default="w4a16")
    assert overridden.curated_checkpoint_id == checkpoint
    assert {layer.quant_origin for layer in overridden.layer_bindings} == {"runtime_override"}
    assert overridden.layer_bindings[-1].ffn_routed_weight == "bf16"
    assert overridden.quant_sha256 != result.quant_sha256


@pytest.mark.parametrize(
    ("model_id", "repo", "hw", "kv_dtype", "index_dtype"),
    [
        ("glm-5.2", "Eco-Tech/GLM-5.2-w4a8c8", "a2", "bf16", "int8"),
        ("glm-5.1", "Eco-Tech/GLM-5.1-w4a4c8-mxfp4", "a5", "fp8", "fp8"),
        ("minimax-m3.1-flash", "Eco-Tech/MiniMax-M3.1-Flash-w8a8-mxfp8", "a5", "bf16", "bf16"),
    ],
)
def test_s3_07_alias_and_repository_share_the_sealed_cache_contract(model_id, repo, hw, kv_dtype, index_dtype, tmp_path):
    model = load_model(model_id)
    alias = resolve_checkpoint_quant(model, hw_family=hw)
    exact = resolve_checkpoint_quant(model, hw_family=hw, model_id=repo.lower())
    assert alias == exact
    assert alias.quant_sha256 == exact.quant_sha256
    expected_payload_dtype = "fp8_e4m3" if kv_dtype == "fp8" else kv_dtype
    assert (alias.cache_state_abi.main_kv_dtype, alias.cache_state_abi.index_cache_dtype) == (expected_payload_dtype, index_dtype)
    for identifier in (model.name, repo):
        meta = resolve_checkpoint_metadata(identifier, hw_family=hw, allow_network=False, cache_dir=tmp_path)
        assert meta.repo_id == repo
        assert (meta.quant_spec.kv_dtype, meta.quant_spec.index_dtype) == (kv_dtype, index_dtype)


def test_hf_config_precedes_stack_defaults_and_layer_overrides_keep_separate_roles():
    model = load_model("qwen3-32b")
    kwargs = dict(hw_family="a5", model_id="custom-model", stack_default="w4a8_mxfp")
    stack = resolve_checkpoint_quant(model, **kwargs)
    hf = resolve_checkpoint_quant(
        model, hf_config={"model_type": "qwen3", "torch_dtype": "float16"}, **kwargs,
    )
    assert stack.layer_bindings[0].quant_origin == "stack_default"
    assert hf.layer_bindings[0].attn_qkv_weight == "fp16"
    assert hf.layer_bindings[0].quant_origin == "hf_config"
    quant = QuantSpec(
        "custom", weight_format="mxfp8", expert_weight_format="mxfp4",
        layer_quant_overrides={"layers": {"1": {"category_overrides": {
            "attn.o": {"weight_format": "bf16"},
        }}}},
    )
    mixed = resolve_checkpoint_quant(model, runtime_quant=quant, **kwargs)
    assert mixed.layer_bindings[1].attn_qkv_weight == "mxfp8"
    assert mixed.layer_bindings[1].attn_o_weight == "bf16"
    assert mixed.layer_bindings[1].ffn_routed_weight == "mxfp4"
    assert mixed.layer_bindings[1].ffn_shared_weight == "mxfp8"


@pytest.mark.parametrize("key", ["glm-5.3-flash", "qwen3.8-flash-next"])
def test_h1_2_01_mamba_overrides_both_state_planes_independently(key):
    model = load_model(key)
    parallel = ParallelSpec(tp=4)
    config = dict(mamba_cache_dtype="float16", mamba_ssm_cache_dtype="bfloat16")
    resolved = resolve_checkpoint_quant(model, hw_family="a3", parallel=parallel, **config)
    assert resolved.cache_state_abi.mamba_ssm_state_dtype == "bf16"
    assert resolved.cache_state_abi.mamba_conv_state_dtype == "fp16"
    metadata = resolve_checkpoint_metadata(key, hw_family="a3", allow_network=False)
    _, _, recurrent, *_ = build_cache_state_abis(
        model, metadata.checkpoint_quant_map, hw="a3", parallel=parallel, effective_opts=config,
        role="colocated", phase="decode", speculative_k=0, recoverssm_active=False,
    )
    state = next(abi for abi in recurrent if abi.component_role == "recurrent_state")
    assert tuple(plane.dtype for plane in state.planes) == ("bf16", "fp16")


def test_h1_2_03_one_fp32_workspace_for_identical_gdn_layers_on_a_stage():
    model = load_model("qwen3.5-27b")
    parallel = ParallelSpec(tp=4)
    config = dict(
        gdn_internal_prefill_checkpoints=True, mamba_cache_mode="align",
        max_num_seqs=32, mamba_ssm_cache_dtype="bfloat16",
    )
    assert resolve_checkpoint_quant(
        model, hw_family="a3", parallel=parallel, **{k: v for k, v in config.items() if k != "max_num_seqs"},
    ).cache_state_abi.gdn_prefill_checkpoint_enabled
    checkpoint = resolve_checkpoint_metadata(model.name, hw_family="a3", allow_network=False).checkpoint_quant_map

    def workspaces(role="colocated", **overrides):
        _, _, resident, *_ = build_cache_state_abis(
            model, checkpoint, hw="a3", parallel=parallel, effective_opts=config | overrides,
            role=role, phase="prefill", speculative_k=0, recoverssm_active=False,
        )
        return tuple(abi for abi in resident if abi.component_role == "transient_state")

    workspace, = workspaces()
    plane, = workspace.planes
    assert plane.physical_shape == (32, 12, 128, 128)
    assert (plane.dtype, plane.bytes_per_unit) == ("fp32", 25165824)
    assert workspaces(role="pd_prefill") == ()
    assert workspaces(mamba_cache_mode="none") == ()
    assert workspaces(use_eagle_block_drop=True) == ()
    assert workspaces(use_eagle_block_drop=True, num_hash_lookahead_tokens=1)


def test_h1_4_01_eagle3_companion_prepares_as_real_draft():
    model = load_model("qwen3-30b-a3b")
    resolved = resolve_speculative_companion(
        model.name, method="eagle3", hw_family="a3", target_tp=4, num_speculative_tokens=3,
    )
    assert resolved.draft_tensor_parallel_size == 4
    selected = attach_speculative_companion(model, resolved)
    assert prepare_speculation(selected, 3, spec_method="eagle3") is selected
    draft = selected.auxiliary.mtp
    assert (draft.kind, draft.layers, draft.num_heads, draft.num_kv_heads) == ("eagle3", 1, 32, 4)
    assert draft.draft_provenance == "real_checkpoint" and not draft.is_synthetic
    assert len(draft.layer_plans) == 1


@pytest.mark.parametrize(
    ("repo", "variant", "topk", "rank", "eager", "kv_heads", "head_dim"),
    [
        ("z-lab/Qwen3.8-27B-DFlash2", "dflash2", 16, 256, None, 8, 128),
        ("niannianxu/Qwen3.8-27B-LiLiCorr-block8-epoch0", "lilicorr", 8, 1024, True, 4, 256),
    ],
)
def test_h1_4_02_block_companions_keep_native_mtp_and_scorer_contract(
    repo, variant, topk, rank, eager, kv_heads, head_dim,
):
    model = load_model("qwen3.8-27b")
    resolved = resolve_speculative_companion(
        model.name, method="dflash", hw_family="a2", target_tp=2, num_speculative_tokens=7, draft_model=repo,
    )
    scorer = resolved.block_scorer
    assert (scorer.variant, scorer.candidate_topk, scorer.rank) == (variant, topk, rank)
    assert resolved.companion.requires_no_prefix_caching
    assert resolved.speculative_config.get("enforce_eager") is eager
    selected = attach_speculative_companion(model, resolved)
    assert prepare_speculation(selected, 7, spec_method="dflash") is selected
    assert selected.auxiliary.mtp is model.auxiliary.mtp
    draft = selected.auxiliary.dspark
    assert (draft.kind, draft.num_kv_heads, draft.head_dim, draft.block_size) == ("dflash", kv_heads, head_dim, 8)


def test_h1_4_03_kimi_a3_uses_selected_mla_companion_geometry():
    model = load_model("kimi-k3")
    resolved = resolve_speculative_companion(model.name, method="dspark", hw_family="a3")
    draft = attach_speculative_companion(model, resolved).auxiliary.dspark
    assert dict(draft.source)["checkpoint_repo"] == "Eco-Tech/Kimi-K3-DSpark-MLA-NPU"
    assert (draft.attention_kind, draft.context_projection_mode, draft.kv_cache_elements) == ("mla", "mla_prolog", 576)
    assert {plan.attention for plan in draft.layer_plans} == {"mla"}


def test_h1_4_04_kimi_mla_pp_embedding_is_owned_only_on_final_stage():
    model = load_model("kimi-k3.1")
    companion = resolve_speculative_companion(model.name, hw_family="a3", method="dspark")
    model = attach_speculative_companion(model, companion)
    stages = stage_weight_terms(
        model, ParallelSpec(tp=4, pp=4), include_draft=True, draft_kind="dspark",
        layer_partition=(24, 23, 23, 23),
    )
    assert all(term.name != "draft_embedding" for terms in stages[:-1] for term in terms)
    embedding, = (term for term in stages[-1] if term.name == "draft_embedding")
    assert embedding.source_owned
    assert embedding.logical_parameters * 2 == 2348810240
    single, = stage_weight_terms(model, ParallelSpec(tp=4), include_draft=True, draft_kind="dspark")
    assert all(term.name != "draft_embedding" for term in single)


def test_h1_4_06_gdn_tail_verify_keeps_configured_checkpoint_slots():
    model = load_model("qwen3.6-35b-a3b")
    gdn = next(plan for plan in model.layer_plans if plan.attention == "gdn")
    runtime = SimpleNamespace(metadata=(("spec_method", "mtp"), ("num_speculative_tokens", 3)))
    args = dict(query_tokens=2, recover_ssm=False, runtime=runtime)
    allocation = speculative_state_plan(model, gdn, ParallelSpec(tp=2), capacity_padded=True, **args)
    traffic = speculative_state_plan(model, gdn, ParallelSpec(tp=2), capacity_padded=False, **args)
    assert allocation.query_tokens == traffic.query_tokens == 2
    assert (allocation.state_slots, traffic.state_slots) == (4, 2)
    assert allocation.recurrent_bytes == 2 * traffic.recurrent_bytes
    assert allocation.conv_bytes == traffic.conv_bytes


def test_h1_4_08_glm53_flash_mtp_owns_replicated_projection_and_two_norms():
    model = load_model("glm-5.3-flash")
    draft = model.auxiliary.mtp
    assert draft.input_mode == "normalized_concat"
    terms = draft_terms(draft, model)
    projection, = (term for term in terms if term.name == "draft_eh_proj")
    assert (projection.shard, projection.logical_parameters) == ("replicated", 33554432)
    assert {"draft_enorm", "draft_hnorm"} <= {term.name for term in terms}


def test_h1_4_11_minimax_confidence_weights_reside_with_fixed_width_execution_off():
    model = load_model("minimax-m3.1-flash")
    draft = model.auxiliary.dspark
    assert draft.confidence_enabled and not draft.confidence_executes
    assert any(term.name.startswith("confidence") for term in draft_terms(draft, model))


def test_catalog_scc_and_forbidden_edges_absent():
    from runpy import run_path

    repo = Path(__file__).resolve().parents[2]
    audit = run_path(str(repo / "scripts/ci/check_sim_hub_dag.py"))["audit"]
    report = audit(repo, "hub")
    owned = (
        "mindie_agent.sim.catalog", "mindie_agent.sim.model_catalog",
        "mindie_agent.sim.hub.quant_resolver",
        "mindie_agent.sim.stacks.vllm_ascend.checkpoint_registry",
        "mindie_agent.sim.stacks.vllm_ascend.quant_policy",
        "mindie_agent.sim.stacks.vllm_ascend.speculative",
    )
    assert not report["scan_errors"], json.dumps(report["scan_errors"])
    assert not [
        component for component in report["hub_sccs"] if any(module.startswith(owned) for module in component)
    ]
    assert not [
        edge for edge in report["forbidden_edges"]
        if edge["src"].startswith(owned) or edge["dst"].startswith(owned)
    ]
    assert model_catalog_load is load_model
    assert normalize_model(load_model("qwen3-32b")).name == "qwen3-32b"
