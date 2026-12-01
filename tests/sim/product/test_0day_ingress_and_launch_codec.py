# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bucket-A closure tests: 0-day ingress, hardware normalization, launch codec, calibration & profiler hygiene."""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata as importlib_metadata
import json
import sys
import threading
import types
from pathlib import Path

import pytest

from mindie_agent.sim.catalog.checkpoint_reader import iter_json_object_items
from mindie_agent.sim.catalog.config import _profile, flatten_config
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.compose.inputs import (
    _DEFAULT_SKU_BY_FAMILY,
    _resolve_model_spec,
    ensure_native_mla_draft,
    normalize_hardware_probe,
    resolve_hardware_sku,
)
from mindie_agent.sim.backends.ascend import ASCEND_TOPOLOGY_PRESETS
from mindie_agent.sim.public.errors import CapabilityGap
from mindie_agent.sim.schema.bench_matrix import BenchEnvFingerprint, compute_env_fingerprint_id
from mindie_agent.sim.solve import (
    _filter_stack_representable_solved,
    _is_vllm_ascend_parallel_representable,
    solve_deployment,
)
from mindie_agent.sim.stacks.registry import _validate_manifest_payload
from mindie_agent.sim.stacks.vllm_ascend.adapter import _infer_structural_spec_method
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import (
    LAUNCH_PLAN_SCHEMA,
    VllmAscendLaunchCodec,
)
from mindie_agent.sim.stacks.vllm_ascend.speculative import build_va_serving_rules

REPO_ROOT = Path(__file__).resolve().parents[3]


def _nova_hybrid_base() -> dict:
    return {
        "model_type": "nova_hybrid_moe",
        "architectures": ["NovaHybridMoEForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "head_dim": 128,
        "intermediate_size": 4096,
        "moe_intermediate_size": 1024,
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "vocab_size": 32768,
        "max_position_embeddings": 262144,
        "q_lora_rank": 512,
        "kv_lora_rank": 256,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "torch_dtype": "bfloat16",
    }


def test_a0day02_novel_hybrids_route_to_generic_without_hijack():
    v1 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "linear_attention", "mla", "linear_attention"],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    v4 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "gdn", "mla", "gdn"],
        "linear_attention_config": {
            "num_k_heads": 16, "num_v_heads": 16, "head_k_dim": 128, "head_v_dim": 128, "conv_kernel_size": 4,
        },
        "num_mtp_modules": 2,
    }
    v_step_generic = {
        "model_type": "acme_moe_x",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 4096,
        "vocab_size": 32768,
        "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention"],
        "moe_num_experts": 8,
        "top_k_experts": 2,
    }
    for cfg in (v1, v4, v_step_generic):
        merged, _, _ = flatten_config(cfg)
        assert _profile(cfg, merged) == "generic"

    # Genuine stripped configs still route to their native structural family.
    for fname, expected in (
        ("gemma-4-26b-a4b.json", "gemma4"),
        ("step-5-preview.json", "step5"),
        ("minimax-m3.json", "minimax_m3"),
        ("qwen3.5-35b-a3b.json", "qwen"),
    ):
        raw = json.loads((REPO_ROOT / 'mindie_agent/sim/model_configs' / fname).read_text(encoding="utf-8"))
        stripped = {k: v for k, v in raw.items() if k not in ("model_type", "architectures", "family")}
        if isinstance(stripped.get("text_config"), dict):
            stripped["text_config"] = {
                k: v for k, v in stripped["text_config"].items()
                if k not in ("model_type", "architectures", "family")
            }
        merged, _, _ = flatten_config(stripped)
        assert _profile(stripped, merged) == expected


def test_a0day03_composable_mla_linear_mamba_dsa_mtp_and_modelspec():
    # V5: full_attention + kv_lora_rank > 0 -> mla (not gqa)
    v5 = {
        **_nova_hybrid_base(),
        "layer_types": ["full_attention", "gdn", "full_attention", "gdn"],
        "linear_attention_config": {
            "num_k_heads": 16, "num_v_heads": 16, "head_k_dim": 128, "head_v_dim": 128, "conv_kernel_size": 4,
        },
    }
    spec_v5 = build_model_spec("nova-v5", v5)
    assert [p.attention for p in spec_v5.layer_plans] == ["mla", "gdn", "mla", "gdn"]
    assert spec_v5.mla is not None
    assert spec_v5.mla.kv_lora_rank == 256

    # V1: linear_attention + top-level linear_num_key_heads -> gdn
    v1 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "linear_attention", "mla", "linear_attention"],
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    spec_v1 = build_model_spec("nova-v1", v1)
    assert [p.attention for p in spec_v1.layer_plans] == ["mla", "gdn", "mla", "gdn"]
    assert spec_v1.layer_plans[1].recurrent_state_elements > 0

    # V3: mamba + top-level mamba_* -> mamba (not projection_only)
    v3 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "mamba", "mla", "mamba"],
        "mamba_num_heads": 32,
        "mamba_d_state": 128,
        "mamba_d_conv": 4,
    }
    spec_v3 = build_model_spec("nova-v3", v3)
    assert [p.attention for p in spec_v3.layer_plans] == ["mla", "mamba", "mla", "mamba"]
    assert spec_v3.layer_plans[1].recurrent_state_elements > 0

    # V2: DSA indexer + MTP parsed cleanly with zero unrecognized DSA fields
    v2 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "gdn", "mla", "gdn"],
        "linear_attention_config": {
            "num_k_heads": 16, "num_v_heads": 16, "head_k_dim": 128, "head_v_dim": 128, "conv_kernel_size": 4,
        },
        "index_topk": 2048,
        "index_n_heads": 32,
        "index_head_dim": 64,
        "num_nextn_predict_layers": 2,
    }
    spec_v2 = build_model_spec("nova-v2", v2)
    assert spec_v2.layer_plans[0].indexer is True
    assert spec_v2.layer_plans[0].owns_index_k is True
    assert spec_v2.auxiliary is not None and spec_v2.auxiliary.mtp is not None
    assert spec_v2.auxiliary.mtp.attention_kind == "mla"
    assert spec_v2.auxiliary.mtp.layers == 2
    meta_v2 = dict(spec_v2.metadata)
    assert "index_topk" not in meta_v2["unrecognized_config_fields"]
    # Adapter checks mtp.attention_kind ("mla") before body "gdn"
    assert _infer_structural_spec_method(spec_v2) == "deepseek_mtp"
    # _resolve_model_spec accepts ModelSpec directly
    assert _resolve_model_spec(spec_v2) is spec_v2

    # GQA + MoE with num_mtp_layers -> native GQA NextN draft via ensure_native_mla_draft
    gqa_mtp = {
        "model_type": "acme_gqa_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 4096,
        "moe_intermediate_size": 1024,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 32768,
        "num_mtp_layers": 2,
    }
    spec_gqa = build_model_spec("acme-gqa-mtp", gqa_mtp)
    assert spec_gqa.auxiliary is not None and spec_gqa.auxiliary.mtp is not None
    assert spec_gqa.auxiliary.mtp.attention_kind == "gqa"
    # Also verify ensure_native_mla_draft attaches GQA draft when auxiliary starts empty
    from dataclasses import replace
    stripped_gqa = replace(spec_gqa, auxiliary=None)
    restored = ensure_native_mla_draft(stripped_gqa, proposals=2)
    assert restored.auxiliary is not None and restored.auxiliary.mtp is not None
    assert restored.auxiliary.mtp.attention_kind == "gqa"


def test_a0day01_solve_deployment_inline_mapping_and_path_no_catalog_crash(tmp_path, monkeypatch):
    import mindie_agent.sim.sweep.pd as pd_mod

    cfg = {
        "model_type": "acme_inline_dense",
        "hidden_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 2048,
        "vocab_size": 32000,
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    seen_specs = []
    from mindie_agent.sim.compose.runtime import va_recommended_config as real_va_rec

    def _spy_va_rec(model_arg, sku, *args, **kwargs):
        seen_specs.append(model_arg)
        return real_va_rec(model_arg, sku, *args, **kwargs)

    # Patch only the heavy sweep search to verify A-0DAY-01 line 6211 directly on both Mapping and Path!
    monkeypatch.setattr('mindie_agent.sim.compose.runtime.va_recommended_config', _spy_va_rec)
    monkeypatch.setattr(
        pd_mod, "_search_single_pool_deployments",
        lambda *a, **k: ([], [], {"evaluated": 0}),
    )

    for model_input in (cfg, cfg_path):
        sol = solve_deployment(
            model_input, "Ascend910_9392",
            num_devices=8, prompt_tokens=512, output_tokens=64,
            tpot_slo_ms=50.0, deployment_mode="colocated",
            mode="simulation",
        )
        assert sol["schema"] == "mindie-sim.deployment-solution/1"
    from mindie_agent.sim.schema.model import ModelSpec
    assert len(seen_specs) == 2
    assert all(isinstance(item, ModelSpec) for item in seen_specs)


def test_checkpoint_reader_no_top_level_ijson_and_stdlib_fallback(tmp_path, monkeypatch):
    src = (REPO_ROOT / 'mindie_agent/sim/catalog/checkpoint_reader.py').read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        for sub in ast.walk(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            if isinstance(sub, ast.Import) and any(a.name == "ijson" for a in sub.names):
                pytest.fail("top-level import ijson found in checkpoint_reader.py")
            if isinstance(sub, ast.ImportFrom) and (sub.module or "").startswith("ijson"):
                pytest.fail("top-level from ijson import found in checkpoint_reader.py")

    sample = tmp_path / "quant_model_description.json"
    sample.write_text(json.dumps({"model_quant_type": "W8A8", "layer0.weight": "W8A8"}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "ijson", None)
    items_iter, hasher = iter_json_object_items(sample)
    items = dict(items_iter)
    assert items == {"model_quant_type": "W8A8", "layer0.weight": "W8A8"}
    assert len(hasher.hexdigest()) == 64


def test_aint05_hardware_normalization_matrix_and_310p_gap():
    cases = [
        ("Ascend 910B4", None, None, "Ascend910B4", 32.0),
        ("Ascend 910_9392", None, None, "Ascend910_9392", 64.0),
        ("Ascend 950DT_9582", None, None, "Ascend950DT_9582", 96.0),
        ("910B2C", None, None, "Ascend910B2C", None),
        ("910_9372", None, None, "Ascend910_9372", None),
        ("910_9381", None, None, "Ascend910_9381", None),
        ("910_9391", None, None, "Ascend910_9391", None),
        ("950DT_9581", None, None, "Ascend950DT_9581", None),
        ("950DT_9582", None, None, "Ascend950DT_9582", None),
        ("950PR_9579", None, None, "Ascend950PR_9579", None),
        ("910_9599", None, None, "Ascend950DT_9582", 96.0),
        ("9599", None, None, "Ascend950DT_9582", 96.0),
        ("Ascend910B", None, None, "Ascend910B4", 32.0),
        ("Ascend910C", None, None, "Ascend910_9392", 64.0),
        ("Ascend950", None, None, "Ascend950DT_9582", 96.0),
        ("910B4", "A2", 65536, "Ascend910B4-1", 64.0),
        ("910B4", "A2", 32768, "Ascend910B4", 32.0),
        ("", "A2", None, _DEFAULT_SKU_BY_FAMILY["A2"], 32.0),
        ("", "A3", None, _DEFAULT_SKU_BY_FAMILY["A3"], 64.0),
        ("", "A5", None, _DEFAULT_SKU_BY_FAMILY["A5"], 96.0),
    ]
    for soc, fam, hbm_mb, exp_sku, exp_gib in cases:
        res = normalize_hardware_probe(soc, chip_family=fam, hbm_per_die_mb=hbm_mb)
        assert res["sku"] == exp_sku, (soc, fam, hbm_mb, res)
        assert res["topology_preset"] in ASCEND_TOPOLOGY_PRESETS
        if exp_gib is not None:
            assert res["hbm_gib"] == pytest.approx(exp_gib, abs=0.5)
        if soc:
            assert resolve_hardware_sku(soc, hbm_per_die_mb=hbm_mb) == exp_sku

    assert normalize_hardware_probe("910_9599")["arch"] == "A5"
    for bad in ("310P3", "Ascend310P", "Ascend 310P3"):
        with pytest.raises(CapabilityGap) as exc_info:
            normalize_hardware_probe(bad)
        assert exc_info.value.kind == "unmodeled_capability"


def test_aint06_launch_codec_pd_plan_runtime_binding_0day_mtp_and_solver_ep(monkeypatch):
    from mindie_agent.check.env_check import validate_vllm_ascend_runtime_env
    from mindie_agent.sim.backends import abi_registry
    from mindie_agent.sim.primitives import loader as prim_loader

    if not abi_registry.default_abi_dir().exists():
        monkeypatch.setattr(
            abi_registry,
            "default_abi_dir",
            lambda: REPO_ROOT / 'mindie_agent/sim/_data/abi',
        )
        abi_registry.default_abi_registry.cache_clear()
    if not prim_loader.default_primitives_dir().exists():
        monkeypatch.setattr(
            prim_loader,
            "default_primitives_dir",
            lambda: REPO_ROOT / 'mindie_agent/sim/_data/primitives',
        )

    codec = VllmAscendLaunchCodec()

    # 1. Zero --deployment-mode flag + paired prefill/decode launch plan
    pd_facts = {
        "model_name": "nova-hybrid-moe",
        "model_ref": "/models/nova-hybrid-moe",
        "hardware_sku": "Ascend910_9392",
        "role": "pd_disaggregated",
        "tp": 4, "dp": 2, "ep": 8, "pp": 1,
        "prefill_parallel": {"tp": 4, "dp": 1, "ep": 4, "pp": 1},
        "decode_parallel": {"tp": 2, "dp": 4, "ep": 8, "pp": 1},
        "weight_format": "fp8_e4m3",
        "quant_source_format": "hf_quantization_config",
        "quant_method": "fp8",
        "enable_chunked_prefill": True,
    }
    single_script = codec.render_launch_config(pd_facts)
    assert "--deployment-mode" not in single_script
    assert "--quantization fp8" in single_script
    assert "--quantization ascend" not in single_script
    assert "--enable-chunked-prefill" in single_script

    plan = codec.render_launch_plan(pd_facts)
    assert plan["schema"] == LAUNCH_PLAN_SCHEMA
    assert "--deployment-mode" not in plan["prefill_script"]
    assert "--deployment-mode" not in plan["decode_script"]
    assert '"kv_role":"kv_producer"' in plan["prefill_script"]
    assert '"kv_role":"kv_consumer"' in plan["decode_script"]

    # 2. Multi-node runtime_binding passes check/env_check.py with 0 errors
    binding = {
        "visible_devices": [0, 1, 2, 3, 4, 5, 6, 7],
        "host": "0.0.0.0",
        "port": 8080,
        "nnodes": 2,
        "node_rank": 1,
        "ranks_per_node": 8,
        "nic_ifname": "eth0",
        "master_addr": "192.0.2.1",
        "data_parallel_rpc_port": 13345,
        "profiler_dir": "/tmp/vllm_prof",
        "source_cann_env": True,
    }
    mn_script = codec.render_launch_config(
        {
            "model_name": "qwen3-32b",
            "hardware_sku": "Ascend910_9392",
            "role": "colocated",
            "tp": 4, "dp": 4, "ep": 16, "pp": 1,
            "weight_format": "bf16",
        },
        runtime_binding=binding,
    )
    assert 'source "/usr/local/Ascend/ascend-toolkit/set_env.sh"' in mn_script
    assert 'export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"' in mn_script
    assert '--host "0.0.0.0"' in mn_script
    assert "--port 8080" in mn_script
    assert "--data-parallel-size-local 2" in mn_script
    assert "--data-parallel-start-rank 2" in mn_script
    assert "--headless" in mn_script
    assert "--profiler-config" in mn_script

    parsed_env = {}
    for line in mn_script.splitlines():
        if line.startswith("export ") and "=" in line:
            k, v = line[len("export "):].split("=", 1)
            parsed_env[k.strip()] = v.strip().strip('"')
    issues, _ = validate_vllm_ascend_runtime_env(parsed_env, multi_node=True, dynamic_shape_or_moe=True)
    errors = [i for i in issues if i.severity == "error"]
    assert errors == [], errors

    # 3. 0-day hybrid MLA+GDN+MTP ModelSpec does NOT crash launch_codec / speculative
    v2 = {
        **_nova_hybrid_base(),
        "layer_types": ["mla", "gdn", "mla", "gdn"],
        "linear_attention_config": {
            "num_k_heads": 16, "num_v_heads": 16, "head_k_dim": 128, "head_v_dim": 128, "conv_kernel_size": 4,
        },
        "num_nextn_predict_layers": 2,
    }
    spec_v2 = build_model_spec("nova-0day-mtp", v2)
    rules = build_va_serving_rules(
        spec_v2.name,
        hw_family="a5", tp=4, dp=2, ep=8,
        enable_speculative=True, spec_method="mtp", num_speculative_tokens=2,
        pd_disaggregated=True, pd_role="prefill",
        model_spec=spec_v2, is_multimodal=True,
    )
    assert rules.speculative_enabled is True
    assert rules.prefill_speculative_config["num_speculative_tokens"] == 2  # hybrid matching-K preserved!
    assert "--mm-processor-cache-gb 0" in rules.cli_flags

    mtp_script = codec.render_launch_config(
        {
            "model_name": spec_v2.name,
            "hardware_sku": "Ascend950DT_9582",
            "role": "pd_prefill",
            "tp": 4, "dp": 2, "ep": 8, "pp": 1,
            "spec_proposals": 2, "spec_method": "mtp",
            "weight_format": "bf16",
            "is_multimodal": True,
        },
        model=spec_v2,
    )
    assert "--speculative-config" in mtp_script
    assert "--mm-processor-cache-gb 0" in mtp_script

    # 4. Solver stack_representable_only partial-EP filter
    assert _is_vllm_ascend_parallel_representable({"dp": 4, "tp": 2, "ep": 8, "pcp": 1}) is True
    assert _is_vllm_ascend_parallel_representable({"dp": 4, "tp": 2, "ep": 1, "pcp": 1}) is True
    assert _is_vllm_ascend_parallel_representable({"dp": 4, "tp": 2, "ep": 4, "pcp": 1}) is False

    partial_row = {
        "deployment_mode": "colocated", "feasible": True,
        "parallel": {"dp": 4, "tp": 2, "ep": 4, "pp": 1, "pcp": 1, "cp": 1},
        "decode_tps_per_die": 120.0, "sustainable_tps_per_die": 120.0,
        "used_dies": 8, "effective_tpot_ms": 20.0, "b_vram_max": 16,
    }
    full_row = {
        "deployment_mode": "colocated", "feasible": True,
        "parallel": {"dp": 4, "tp": 2, "ep": 8, "pp": 1, "pcp": 1, "cp": 1},
        "decode_tps_per_die": 100.0, "sustainable_tps_per_die": 100.0,
        "used_dies": 8, "effective_tpot_ms": 22.0, "b_vram_max": 16,
    }
    filtered = _filter_stack_representable_solved(
        {
            "candidates": [partial_row, full_row],
            "best_configuration": partial_row,
            "best_colocated": partial_row,
            "winner_mode": "colocated",
            "feasible": True,
        },
        dep_norm="colocated",
        model=v2,
        hardware="Ascend910_9392",
        feature_track="shipping",
        compose_base_kw={"prompt_tokens": 512, "output_tokens": 64, "tpot_slo_ms": 50.0},
        output_tokens=64,
    )
    assert filtered["feasible"] is True
    assert filtered["best_configuration"]["parallel"]["ep"] == 8
    assert len(filtered["candidates"]) == 1


def test_aint10_stack_manifests_conforming():
    va_path = REPO_ROOT / 'mindie_agent/sim/_data/stacks/vllm_ascend.json'
    va_data = json.loads(va_path.read_text(encoding="utf-8"))
    assert va_data["stack_id"] == "vllm-ascend"
    validated = _validate_manifest_payload(va_data, va_path.name)
    assert validated["stack_id"] == "vllm-ascend"

    diff_path = REPO_ROOT / 'mindie_agent/sim/_data/stacks/diffusion_native.json'
    diff_data = json.loads(diff_path.read_text(encoding="utf-8"))
    assert diff_data["supported_hardware_backends"] == ["ascend", "generic"]
    assert "nvidia" not in diff_data["supported_hardware_backends"]


def test_acal04_bench_env_fingerprint_multi_framework_parity():
    from mindie_agent.profiler.bench.env_fingerprint import (
        compute_env_fingerprint_id as prof_compute_env_id,
    )

    base_kwargs = dict(
        sku="Ascend910_9392",
        soc_arch="A3",
        hw_geometry={"aic_count": 24, "aiv_count": 48, "l2_bytes": 192 * 1024 * 1024, "hbm_bytes": 64 * 1024**3},
        driver_version="25.2.0",
        cann_version="9.3.0",
        cann_innerversion="V100R001C21SPC001",
        cann_packages={"opp": "9.3.0"},
        torch_version="2.5.1",
        torch_npu_version="2.5.1.post1",
        va_commit="absent",
        triton_version="absent",
        custom_op_libs={},
        profiler_version="0.2.0",
        timing_protocol_id="cold_ring_v1",
    )
    legacy = BenchEnvFingerprint(**base_kwargs)
    assert legacy.framework_name == "absent"
    assert "framework_name" not in legacy.to_dict()
    assert legacy.env_fingerprint_id == prof_compute_env_id(legacy.to_dict())

    mindie_llm = BenchEnvFingerprint(**base_kwargs, framework_name="mindie-llm", framework_version="2.1.0", framework_commit="abc123")
    sglang = BenchEnvFingerprint(**base_kwargs, framework_name="sglang", framework_version="0.4.5", framework_commit="def456")
    assert mindie_llm.env_fingerprint_id != sglang.env_fingerprint_id
    assert mindie_llm.env_fingerprint_id != legacy.env_fingerprint_id
    assert mindie_llm.env_fingerprint_id == prof_compute_env_id(mindie_llm.to_dict())
    assert sglang.env_fingerprint_id == prof_compute_env_id(sglang.to_dict())
    # Round-trip from_mapping preserves framework fields and seal
    roundtripped = BenchEnvFingerprint.from_mapping(mindie_llm.to_dict())
    assert roundtripped == mindie_llm


def test_acal05_fabric_probe_physical_die_decoupled_from_vllm_ascend(monkeypatch):
    from mindie_agent.profiler import fabric_probe as fp

    plan = fp.build_fabric_probe_plan(
        world_size=2, ranks_per_node=2, sizes=[4096], ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1, iterations=2,
    )
    script = fp.emit_fabric_probe_script(plan)["script"]
    ns: dict = {}
    exec(compile(script, "<fabric_probe_script>", "exec"), ns)

    # 1. ASCEND_RT_VISIBLE_DEVICES resolves without vllm_ascend or npu-smi
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "12,13")
    monkeypatch.setitem(sys.modules, "vllm_ascend", None)
    monkeypatch.setattr(ns["subprocess"], "run", lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=""))
    assert ns["_check_physical_die"](0, [12, 13]) == {"physical_id": 12, "allowed": True}
    assert ns["_check_physical_die"](1, [12, 13]) == {"physical_id": 13, "allowed": True}

    # 2. 4-column npu-smi info -m (no Phy-ID column) resolves without vllm_ascend
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    four_col = "NPU ID  Chip ID  Chip Logic ID  Chip Name\n0       0        0              Ascend910B4\n1       0        1              Ascend910B4\n"
    monkeypatch.setattr(ns["subprocess"], "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=four_col))
    assert ns["_check_physical_die"](1, [0, 1]) == {"physical_id": 1, "allowed": True}

    # 3. 5-column npu-smi info -m (explicit Phy-ID column) resolves without vllm_ascend
    five_col = "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name\n0       0        0              12           Ascend910_9392\n0       1        1              13           Ascend910_9392\n"
    monkeypatch.setattr(ns["subprocess"], "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=five_col))
    assert ns["_check_physical_die"](0, [12, 13]) == {"physical_id": 12, "allowed": True}


def test_adfx02_observed_contracts_sha256_parity_and_specs_deleted():
    sys.path.insert(0, str(REPO_ROOT / "scripts/ci"))
    from check_license_headers import strip_license_header, validate_source

    assert not (REPO_ROOT / 'mindie_agent/profiler/knowledge/observed_contract_specs.json').exists()
    names = ("__init__.py", "attention.py", "fusion.py", "matrix.py", "moe.py", "signatures.py", "vocabulary.py")
    for name in names:
        sim_text = (REPO_ROOT / 'mindie_agent/sim/observed_contracts' / name).read_text(encoding="utf-8")
        prof_text = (REPO_ROOT / 'mindie_agent/profiler/observed_contracts' / name).read_text(encoding="utf-8")
        assert validate_source(prof_text, ".py") is None
        s_body = strip_license_header(sim_text)
        p_body = strip_license_header(prof_text)
        assert hashlib.sha256(p_body.encode("utf-8")).hexdigest() == hashlib.sha256(s_body.encode("utf-8")).hexdigest()


def test_adfx08_iso02_cli_advisor_and_sim_bridge_observed(monkeypatch):
    for rel in ('mindie_agent/profiler/cli_advisor.py', 'mindie_agent/profiler/sim_bridge_observed.py'):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'mindie_agent.sim.compose' not in src
        assert 'mindie_agent.sim.structure' not in src
        assert 'mindie_agent.sim.cohort_accuracy' not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mindie_sim"):
                assert node.module == 'mindie_agent.sim.public' or node.module.startswith('mindie_agent.sim.public.')
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mindie_sim" or alias.name.startswith('mindie_agent.sim.'):
                        assert alias.name == 'mindie_agent.sim.public' or alias.name.startswith('mindie_agent.sim.public.')

    from mindie_agent.profiler import cli_advisor

    fake_pub = types.ModuleType('mindie_agent.sim.public')
    fake_pub.probe_public_capabilities = lambda: {
        "structure_api_ready": True,
        "cohort_comparison_ready": True,
    }
    monkeypatch.setitem(sys.modules, 'mindie_agent.sim.public', fake_pub)
    monkeypatch.delitem(sys.modules, "mindie_sim", raising=False)

    def _fake_ver(dist_name: str) -> str:
        if dist_name == "mindie-sim":
            raise importlib_metadata.PackageNotFoundError(dist_name)
        if dist_name == "mindie-agent":
            return "0.2.0"
        raise importlib_metadata.PackageNotFoundError(dist_name)

    monkeypatch.setattr(importlib_metadata, "version", _fake_ver)
    facts = cli_advisor._sim_facts()
    assert facts["installed"] is True
    assert facts["version"] == "0.2.0"
    assert facts["structure_api_ready"] is True
    assert facts["cohort_comparison_ready"] is True


def test_adfx03_profiler_cache_immutability_and_repro_op_lock():
    from mindie_agent.profiler import op_api_registry, repro_op, sources_db_schema

    # sources_db_schema.load_mapping returns defensive copy
    m1 = sources_db_schema.load_mapping()
    m1["pmu_metrics"]["__injected__"] = {"db_metric": "bad", "unit": "x"}
    m2 = sources_db_schema.load_mapping()
    assert "__injected__" not in m2["pmu_metrics"]

    # op_api_registry caches return immutable MappingProxyType
    idx = op_api_registry._index()
    _, tables = op_api_registry._tables()
    with pytest.raises(TypeError):
        idx["path"] = "corrupted"  # type: ignore[index]
    with pytest.raises(TypeError):
        idx["aliases"]["__bad__"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        tables["abi_map"]["__bad__"] = ("op", "x")  # type: ignore[index]

    # repro_op module-level RLock exists and is re-entrant
    assert isinstance(repro_op._RENDER_STATE_LOCK, type(threading.RLock()))
    with repro_op._RENDER_STATE_LOCK:
        with repro_op._RENDER_STATE_LOCK:
            pass
