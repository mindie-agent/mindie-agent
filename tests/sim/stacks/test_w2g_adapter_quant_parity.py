# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-2b structural parity tests for adapter, quant policy, fleet, and mechanisms."""
from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.feature_mechanisms import is_moe_only_sp_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import resolve_raw_tag_to_abi

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY.value


def _decode_symbols(case_obj: Case, *, tokens: int = 1, context: int = 512, sequences: int = 1) -> Counter[str]:
    spine = CanonicalOriginSpine(case_obj)
    req = StepRequest("decode", tokens, context, sequences, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    counts: Counter[str] = Counter()
    for kernel in plan.kernels_by_rank[0][1]:
        for sym in kernel.abi_binding.device_kernel_expansion:
            counts[sym] += 1
    return counts


def _rule_map(repo_id: str) -> dict[str, str]:
    entry = lookup_curated_checkpoint(repo_id)
    assert entry.present, repo_id
    return {rule.pattern: rule.raw_tag for rule in entry.value.rules}


def test_curated_checkpoints_qwen38_qwen4_and_glm_cache_free() -> None:
    q38_w8_entry = lookup_curated_checkpoint("Eco-Tech/Qwen3.8-2.4T-A95B-w8a8")
    assert q38_w8_entry.present
    q38_w8_rules = _rule_map("Eco-Tech/Qwen3.8-2.4T-A95B-w8a8")
    assert any("experts" in pat and tag == "W8A8_DYNAMIC" for pat, tag in q38_w8_rules.items())
    assert any("self_attn.q_proj" in pat and tag == "FLOAT" for pat, tag in q38_w8_rules.items())
    assert any("linear_attn" in pat and tag == "FLOAT" for pat, tag in q38_w8_rules.items())

    q38_27b_rules = _rule_map("Eco-Tech/Qwen3.8-27B-w8a8")
    for suffix in ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z"):
        assert any(pat.endswith(suffix) and tag == "FLOAT" for pat, tag in q38_27b_rules.items()), suffix
    assert any(pat.endswith("out_proj") and tag == "W8A8_DYNAMIC" for pat, tag in q38_27b_rules.items())

    q4_w8_rules = _rule_map("Eco-Tech/Qwen4-35B-A3B-w8a8")
    q4_mx_rules = _rule_map("Eco-Tech/Qwen4-35B-A3B-w8a8-mxfp8")
    assert any("experts" in pat and tag == "W8A8_DYNAMIC" for pat, tag in q4_w8_rules.items())
    assert any("self_attn.q_proj" in pat and tag == "W8A8_MXFP8" for pat, tag in q4_mx_rules.items())
    assert any("shared_expert" in pat and tag == "FLOAT" for pat, tag in q4_mx_rules.items())

    for repo in ("Eco-Tech/GLM-5.2-w4a4-mxfp4", "Eco-Tech/GLM-5.2-w4a8", "Eco-Tech/GLM-5.3-w8a8"):
        entry = lookup_curated_checkpoint(repo)
        assert entry.present, repo
        assert entry.value.cache_rule.kv_tag == ""


def test_quant_policy_a5_mxfp8_honors_use_nz_layout() -> None:
    nd_abi = resolve_raw_tag_to_abi("W8A8_MXFP8", hw_family="a5", native_float_dtype="bf16", use_nz=False)
    nz_abi = resolve_raw_tag_to_abi("W8A8_MXFP8", hw_family="a5", native_float_dtype="bf16", use_nz=True)
    assert nd_abi.weight_layout == "ND"
    assert nz_abi.weight_layout == "FRACTAL_NZ"


def test_modelslim_float_expertsw4a8_dict_quant_expands_non_expert_exclusions() -> None:
    raw_quant = {
        "name": "W4A8_DYNAMIC",
        "weight_format": "int8",
        "activation_format": "int8",
        "expert_weight_format": "int4",
        "native_format": "bf16",
        "kv_dtype": "bf16",
        "exclusions": ["norm", "router", "lm_head", "embedding", "gdn", "attention", "mla", "gqa"],
    }
    case = compose_case("qwen4-35b-a3b", _A3, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": raw_quant,
        "stack_version": StackReleasePin.ASCEND_QWEN4_PREVIEW.value, "admission_mode": _PROBE,
    })
    excl = set(case.model.quant.value.exclusions)
    assert {"attn", "indexer", "shared_expert", "engram", "ple", "dense_mlp"} <= excl


def test_dsv4_v41_rotary_and_a5_bf16_sparse_flash_mla() -> None:
    case = compose_case("deepseek-v4-flash", _A5, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "bf16",
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    syms = _decode_symbols(case, context=4096, sequences=2)
    assert syms["InplacePartialRotaryMul"] > 0
    assert syms["Neg"] >= 4
    assert syms["SparseFlashMla"] >= 4


def test_mla_prolog_glm52_a5_mxfp4_admitted_and_dsv32_a5_hf_fp8_guarded() -> None:
    glm_case = compose_case("glm-5.2", _A5, options={
        "layers": 4, "tp": 2, "dp": 2, "ep": 4, "quant": "w4a4_mxfp4", "kv_cache_dtype": "bf16",
        "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    glm_syms = _decode_symbols(glm_case, context=4096, sequences=2)
    assert glm_syms["MlaPrologV3"] >= 4

    dsv_case = compose_case("deepseek-v3.2", _A5, options={
        "layers": 4, "tp": 1, "dp": 4, "ep": 4, "quant": "fp8", "kv_cache_dtype": "bf16",
        "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    dsv_syms = _decode_symbols(dsv_case)
    assert "mla_prolog" not in (dsv_case.runtime.kernels.get("lowerings") or {})
    assert dsv_syms["MlaPrologV3"] == 0
    assert dsv_syms["ScatterPaKvCache"] >= 4


def test_flashcomm1_overrides_dense_gdn_pp2_moe_and_sp_polarity() -> None:
    dense_gdn = compose_case("qwen3.8-27b", _A3, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 1, "pp": 1, "quant": "bf16",
        "sp": False, "enable_flashcomm1": True, "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    assert "sequence_parallel" in dense_gdn.runtime.kernels
    dense_syms = _decode_symbols(dense_gdn)
    assert dense_syms["hcom_reduceScatter_"] > 0 and dense_syms["hcom_allGather_"] > 0

    pp2_moe = compose_case("minimax-m3.1-flash", _A3, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "pp": 2, "quant": "w8a8_dynamic",
        "sp": False, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert "sequence_parallel" in pp2_moe.runtime.kernels

    for moe_only_model in ("qwen3-30b-a3b", "glm-4.5", "gemma-4-26b-a4b", "minimax-m2"):
        assert is_moe_only_sp_model(load_model(moe_only_model)), moe_only_model
    for full_sp_model in ("minimax-m3", "step-3.7-flash", "deepseek-v4.1-flash", "glm-5.3-flash", "kimi-k3.1"):
        assert not is_moe_only_sp_model(load_model(full_sp_model)), full_sp_model

    q30b_sp = compose_case("qwen3-30b-a3b", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert q30b_sp.runtime.kernels["sequence_parallel"]["sp_scope"] == "moe_flashcomm1_only"

    step37 = compose_case("step-3.7-flash", _A3_9382, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": False, "enable_flashcomm1": False, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert "sequence_parallel" in step37.runtime.kernels


def test_tp_mc2_overlap_excluded_on_lowrank_gdn_and_a5_bf16_moe() -> None:
    qwen4_a5 = compose_case("qwen4-35b-a3b", _A5, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "bf16", "sp": True, "enable_flashcomm1": True,
        "stack_version": StackReleasePin.ASCEND_QWEN4_PREVIEW.value, "admission_mode": _PROBE,
    })
    assert "tp_mc2_overlap" not in qwen4_a5.runtime.lowering_passes

    m3_a5 = compose_case("minimax-m3", _A5, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16", "sp": True, "enable_flashcomm1": True,
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert "tp_mc2_overlap" not in m3_a5.runtime.lowering_passes


def test_nightly_qkv_norm_rope_gate_targets_full_rope_gqa_only() -> None:
    q30_nightly = compose_case("qwen3-30b-a3b", _A3_9382, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "bf16",
        "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    assert "qkv_norm_rope" not in q30_nightly.runtime.lowering_passes

    q30_rc1 = compose_case("qwen3-30b-a3b", _A3_9382, options={
        "layers": 4, "tp": 2, "dp": 1, "ep": 2, "quant": "bf16",
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert "qkv_norm_rope" in q30_rc1.runtime.lowering_passes

    glm45_nightly = compose_case("glm-4.5", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "stack_version": _NIGHTLY, "admission_mode": _PROBE,
    })
    assert "qkv_norm_rope" in glm45_nightly.runtime.lowering_passes


def test_minimax_m3_router_and_unit_offset_norm_quant_preserve_gemma4_sandwich() -> None:
    m3_case = compose_case("minimax-m3", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic",
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    moe_plans = [p for p in m3_case.model.layer_plans if p.ffn == "moe"]
    assert moe_plans and all(p.router_norm_topk and p.router_output_dtype == "fp32" for p in moe_plans)
    assert "norm_quant" not in m3_case.runtime.lowering_passes
    m3_syms = _decode_symbols(m3_case)
    assert m3_syms["MoeGatingTopK"] == len(moe_plans)
    assert m3_syms["aclnnTopk"] == 0
    assert m3_syms["AddRmsNormDynamicQuant"] == 0

    gemma4_case = compose_case("gemma-4-26b-a4b", _A5, options={
        "layers": 2, "tp": 2, "dp": 2, "ep": 4, "n_routed_experts": 64,
        "quant": "w4a4_mxfp4", "enable_force_eplb": True, "sp": False, "enable_flashcomm1": False,
        "graph_capture_mode": "decode_only_graph_capture",
        "stack_version": _RC1, "admission_mode": _PROBE,
    })
    assert "norm_quant" in gemma4_case.runtime.lowering_passes
    gemma4_syms = _decode_symbols(gemma4_case)
    assert gemma4_syms["RmsNormDynamicMxQuant"] > 0

    qwen4_model = load_model("qwen4-35b-a3b")
    assert not any(p.norm_unit_offset for p in qwen4_model.layer_plans)
