# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/1 verification of `mindie_sim.public.workflow_facade`, ISO-02 exports, and public DFX guards.

[Role] Exercise all 13 thin read-only workflow hooks, ISO-02 public re-exports,
  A-DFX-03 concurrent workspace import locking, A-DFX-07 redacted replay error
  preservation, and zero-peer/zero-torch/AG014 static invariants.
[Invariants] Strictly CPU-only (DEV-ZERO-CTX), zero writes to package `_data/`,
  isolated temporary directories only.
[Timeouts & Locks] Fast local Tier-0/1 tests (<10s total).
[Side-Effect Policy] Writes only under pytest `tmp_path`.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"

pytestmark = pytest.mark.tier0


@pytest.fixture(autouse=True)
def _patch_sim_bundled_data_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    'Point ABI/primitives loaders to `mindie_agent/sim/_data` if pre-merge defaults point elsewhere.'
    from mindie_agent.sim.backends import abi_registry
    from mindie_agent.sim.primitives import loader as prim_loader

    abi_dir = SIM_DATA_DIR / "abi"
    prim_dir = SIM_DATA_DIR / "primitives"
    if not abi_registry.default_abi_dir().is_dir() and abi_dir.is_dir():
        monkeypatch.setattr(abi_registry, "default_abi_dir", lambda: abi_dir)
        abi_registry.default_abi_registry.cache_clear()
    if not prim_loader.default_primitives_dir().is_dir() and prim_dir.is_dir():
        monkeypatch.setattr(prim_loader, "default_primitives_dir", lambda: prim_dir)


def test_workflow_facade_ast_purity_and_ag014_clean() -> None:
    path = REPO_ROOT / "mindie_agent" / "sim" / "public" / "workflow_facade.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    forbidden_prefixes = ("mindie_agent", "mindie_profiler", "torch", "torch_npu", "ijson", "numpy")
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert imported.isdisjoint(forbidden_prefixes), f"Forbidden imports found: {imported & set(forbidden_prefixes)}"

    # AG014: zero model-family name branching in workflow_facade.py
    model_name_re = re.compile(
        r"\b(?:qwen|deepseek|llama|glm|kimi|hunyuan|bailing|longcat|mistral|minimax|pangu)\b",
        re.IGNORECASE,
    )
    assert model_name_re.search(source) is None

    # Top-30-line governance header markers present
    head = "\n".join(source.splitlines()[:30])
    for marker in ("[Role]", "[Invariants]", "[Timeouts & Locks]", "[Side-Effect Policy]"):
        assert marker in head


def test_iso02_public_exports_and_capabilities() -> None:
    import mindie_agent.sim.public as pub

    expected_exports = (
        "compose_case",
        "export_structure",
        "compare_cohorts",
        "evaluate_subgraph_efficiency",
        "simulate_native_call",
        "list_model_catalog",
        "resolve_model_catalog_key",
        "list_ascend_profiles",
        "probe_public_capabilities",
        "load_calibration_bundle",
        "reconcile_calibration_bundle",
        "export_one_layer_probe_plan",
        "solve_deployment_public",
        "analyze_efficiency_4d",
        "compare_skus_public",
        "render_stack_launch_config",
        "list_catalog_models",
        "list_hardware_skus",
        "normalize_hardware_probe",
        "screen_candidate_public",
        "formulate_rsi_targets",
        "reconcile_service_observation",
    )
    for name in expected_exports:
        assert hasattr(pub, name), 'Missing mindie_agent.sim.public export: '
        assert name in pub.__all__, 'Missing from mindie_agent.sim.public.__all__: '

    caps = pub.probe_public_capabilities()
    assert caps["installed"] is True
    assert caps["structure_api_ready"] is True
    assert caps["cohort_comparison_ready"] is True
    assert caps["compose_ready"] is True
    assert caps["workflow_facade_ready"] is True
    assert caps["hardware_sku_count"] == 16
    assert len(caps["hooks"]) == 13

    catalog = pub.list_model_catalog()
    assert catalog["catalog_keys"]
    assert pub.resolve_model_catalog_key("qwen3-32b") is not None
    profiles = pub.list_ascend_profiles()
    assert len(profiles) == 16
    assert "Ascend910_9392" in profiles


def test_list_catalog_models_and_hardware_skus_are_read_only() -> None:
    from mindie_agent.sim.public import list_catalog_models, list_hardware_skus

    models = list_catalog_models()
    assert len(models) > 10
    first_key = models[0]["key"]
    models[0]["key"] = "mutated"
    assert list_catalog_models()[0]["key"] == first_key

    skus = list_hardware_skus()
    assert len(skus) == 16
    sku_names = {row["sku"] for row in skus}
    assert {"Ascend910B4", "Ascend910B4-1", "Ascend910_9392", "Ascend950DT_9582"} <= sku_names
    skus[0]["sku"] = "mutated"
    assert "mutated" not in {row["sku"] for row in list_hardware_skus()}


@pytest.mark.parametrize(
    ("raw", "kwargs", "exp_sku", "exp_arch", "exp_supported"),
    [
        ("Ascend910B1", {}, "Ascend910B1", "A2", True),
        ("Ascend910B2", {}, "Ascend910B2", "A2", True),
        ("Ascend910B2C", {}, "Ascend910B2C", "A2", True),
        ("Ascend910B3", {}, "Ascend910B3", "A2", True),
        ("Ascend910B4", {"hbm_per_die_mb": 32768}, "Ascend910B4", "A2", True),
        ("Ascend910B4", {"hbm_per_die_mb": 65536}, "Ascend910B4-1", "A2", True),
        ("Ascend 910B4", {"hbm_per_die_mb": 65536}, "Ascend910B4-1", "A2", True),
        ("Ascend910B4-1", {}, "Ascend910B4-1", "A2", True),
        ("Ascend910_9362", {}, "Ascend910_9362", "A3", True),
        ("Ascend910_9372", {}, "Ascend910_9372", "A3", True),
        ("Ascend910_9382", {}, "Ascend910_9382", "A3", True),
        ("Ascend910_9391", {}, "Ascend910_9391", "A3", True),
        ("Ascend 910_9392", {}, "Ascend910_9392", "A3", True),
        ("Ascend910C", {}, "Ascend910_9392", "A3", True),
        ("Ascend910_9599", {}, "Ascend950DT_9582", "A5", True),
        ("910_95", {}, "Ascend950DT_9582", "A5", True),
        ("Ascend950PR_9579", {}, "Ascend950PR_9579", "A5", True),
        ("Ascend950PR_958b", {}, "Ascend950PR_958b", "A5", True),
        ("Ascend950DT_9581", {}, "Ascend950DT_9581", "A5", True),
        ("Ascend310P", {}, "Ascend310P", "310P", False),
    ],
)
def test_normalize_hardware_probe_all_19_variants(
    raw: str,
    kwargs: dict[str, object],
    exp_sku: str,
    exp_arch: str,
    exp_supported: bool,
) -> None:
    from mindie_agent.sim.public import normalize_hardware_probe

    res = normalize_hardware_probe(raw, **kwargs)
    assert res["sku"] == exp_sku
    assert res["arch"] == exp_arch
    assert res["supported"] is exp_supported
    if exp_supported:
        assert res["capability_gap"] is None
        assert res["topology_preset"]
    else:
        assert res["capability_gap"] is not None
        assert "310p" in res["capability_gap"]["code"].lower()


def test_load_and_reconcile_calibration_bundle(tmp_path: Path) -> None:
    from mindie_agent.sim.public import load_calibration_bundle, reconcile_calibration_bundle

    curves_dir = tmp_path / "curves"
    curves_dir.mkdir(parents=True)
    matmul_jsonl = curves_dir / "l0_matmul.jsonl"
    matmul_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"p50_us": 115.0, "baseline_us": 100.0}),
                json.dumps({"p50_us": 225.0, "baseline_us": 200.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bundle_doc = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_version": 1,
        "bundle_tier": "phase_a_empirical",
        "stack_fingerprint": "cal-ascend910_9392-vllm_ascend-cann8.3-abcdef0123456789",
        "env_fingerprint_id": "env-a3-001",
        "target_stack": {
            "sku": "Ascend910_9392",
            "soc_arch": "A3",
        },
        "empirical_summary": {
            "l0_families": {
                "matmul": {"artifact": "curves/l0_matmul.jsonl", "qualified": 2},
                "norm": {"meas_p50_us": 10.2, "baseline_us": 10.0, "qualified": 1},
            }
        },
    }
    bundle_path = tmp_path / "calibration_bundle.v1.json"
    bundle_path.write_text(json.dumps(bundle_doc), encoding="utf-8")

    # Matching SKU loads cleanly
    loaded = load_calibration_bundle(bundle_path, target_sku="Ascend910_9392")
    assert loaded["provenance"] == "user-calibrated-bundle"
    assert loaded["bundle_tier"] == "phase_a_empirical"
    assert loaded["cross_sku_overlay"] is False
    assert set(loaded["covered_families"]) == {"matmul", "norm"}
    assert "fia" in loaded["baseline_fallback_families"]

    # SKU mismatch fails closed unless allow_cross_sku_overlay=True
    with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
        load_calibration_bundle(bundle_path, target_sku="Ascend950DT_9582")

    cross = load_calibration_bundle(
        bundle_path,
        target_sku="Ascend950DT_9582",
        allow_cross_sku_overlay=True,
    )
    assert cross["provenance"] == "user-calibrated-bundle-cross-sku-warning"
    assert cross["cross_sku_overlay"] is True
    assert cross["warnings"]

    # Pure-CPU parity reconciliation emits phase_b_sim_aligned + regression flags
    rec = reconcile_calibration_bundle(bundle_path, sku="Ascend910_9392")
    assert rec["schema"] == "mindie-sim.calibration-reconciliation/1"
    align = rec["sim_alignment"]
    assert align["phase"] == "phase_b_sim_aligned"
    assert set(align["covered_families"]) == {"matmul", "norm"}
    assert "matmul" in align["family_parity"]
    assert align["family_parity"]["matmul"]["regression_flag"] is True
    assert align["family_parity"]["norm"]["regression_flag"] is False
    assert align["sample_count"] == 3
    assert align["overall_mape_pct"] is not None


def test_export_one_layer_probe_plan_is_timing_free() -> None:
    from mindie_agent.sim.public import export_one_layer_probe_plan

    plan = export_one_layer_probe_plan(
        "qwen3-32b",
        sku="Ascend910_9392",
        stack="vllm-ascend",
        batch_size=2,
        input_len=1024,
        output_len=64,
    )
    assert plan["schema"] == "mindie-sim.one-layer-probe-summary/1"
    assert plan["sku"] == "Ascend910_9392"
    assert len(plan["cases"]) == 2
    phases = {c["phase"] for c in plan["cases"]}
    assert phases == {"prefill", "decode"}
    serialized = json.dumps(plan)
    assert "predicted_ms" not in serialized
    assert "predicted_metric" not in serialized


def test_screen_candidate_public_hbm_oom_and_direction_units() -> None:
    from mindie_agent.sim.public import screen_candidate_public

    # 1. Real HBM OOM: Qwen3-32B BF16 (~64 GB weights) on 1x 32 GiB Ascend910B4 MUST fail HBM!
    oom_res = screen_candidate_public(
        {
            "candidate_id": "oom-1",
            "model": "qwen3-32b",
            "sku": "Ascend910B4",
            "deployment_mode": "colocated",
            "tp": 1,
            "batch_size": 1,
            "input_len": 1024,
            "output_len": 128,
            "quant": "bf16",
        },
        metric_name="ttft_ms",
        direction="minimize",
    )
    assert oom_res["schema"] == "mindie-sim.screen-candidate/1"
    assert oom_res["hbm_feasible"] is False
    assert oom_res["hbm_used_gib"] > oom_res["hbm_budget_gib"]
    assert oom_res["predicted_metric"] is None
    assert oom_res["sim_provenance"]["sku"] == "Ascend910B4"

    # 2. Feasible candidate: Qwen3-32B (2-layer slice for fast unit runtime) on tp=4 Ascend910_9392
    ok_min = screen_candidate_public(
        {
            "candidate_id": "ok-1",
            "model": "qwen3-32b",
            "sku": "Ascend910_9392",
            "deployment_mode": "colocated",
            "tp": 4,
            "batch_size": 4,
            "input_len": 1024,
            "output_len": 128,
            "quant": "bf16",
            "layers": 2,
        },
        metric_name="tpot_ms",
        direction="minimize",
    )
    assert ok_min["hbm_feasible"] is True
    assert ok_min["predicted_metric"] == pytest.approx(ok_min["metrics"]["tpot_ms"])
    assert ok_min["predicted_metric"] > 0.0
    assert isinstance(ok_min["degraded"], bool)
    assert isinstance(ok_min["degraded_reasons"], list)

    ok_max = screen_candidate_public(
        {
            "candidate_id": "ok-2",
            "model": "qwen3-32b",
            "sku": "Ascend910_9392",
            "deployment_mode": "colocated",
            "tp": 4,
            "batch_size": 4,
            "input_len": 1024,
            "output_len": 128,
            "quant": "bf16",
            "layers": 2,
        },
        metric_name="throughput_tok_s",
        direction="maximize",
    )
    assert ok_max["hbm_feasible"] is True
    assert ok_max["predicted_metric"] == pytest.approx(ok_max["metrics"]["throughput_tok_s"])
    assert ok_max["predicted_metric"] > ok_min["predicted_metric"]


def test_efficiency_4d_solve_compare_and_render_launch_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mindie_agent.sim.solve as solve_mod
    from mindie_agent.sim.public import (
        CapabilityGap,
        analyze_efficiency_4d,
        compare_skus_public,
        render_stack_launch_config,
        solve_deployment_public,
    )

    eff = analyze_efficiency_4d(
        {"model": "qwen3-32b", "sku": "Ascend910_9392", "tp": 4, "batch_size": 4, "layers": 2},
        phase="decode",
        tokens=1,
        context=2048,
        sequences=4,
    )
    assert eff["schema"] == "mindie-sim.efficiency-4d/1"
    vec = eff["efficiency_4d"]
    for key in ("compute_eff", "memory_bw_eff", "comm_overlap_eff", "sched_batch_bubble_eff"):
        assert 0.0 <= vec[key] <= 1.0
    assert eff["roofline"]["realized_ms"] > 0.0
    assert eff["provenance"] == "sim-builtin-baseline"

    solve_calls: list[tuple[object, str, dict[str, object]]] = []

    def _fake_solve(model: object, hardware: str = "a3", **kw: object) -> dict[str, object]:
        solve_calls.append((model, hardware, dict(kw)))
        return {
            "schema": "mindie-sim.deployment-solution/1",
            "model": str(model),
            "hardware": hardware,
            "deployment_mode": kw.get("deployment_mode", "colocated"),
            "feasible": True,
            "recommended_deployment": {
                "best_configuration": {
                    "parallel": {"tp": 4, "dp": 2, "ep": 1, "pp": 1},
                    "effective_tpot_ms": 18.5,
                    "sustainable_tps_per_die": 120.0,
                }
            },
        }

    monkeypatch.setattr(solve_mod, "solve_deployment", _fake_solve)

    solved = solve_deployment_public(
        "qwen3-32b",
        sku="Ascend 910_9392",
        deployment_mode="colocated",
        stack="vllm-ascend",
        stack_representable_only=True,
        num_devices=8,
        prompt_tokens=2048,
        output_tokens=128,
        tpot_slo_ms=50.0,
        layers=2,
        pinned_parallel={"tp": 4, "dp": 2, "ep": 1, "pp": 1},
    )
    assert solved["provenance"] == "sim-builtin-baseline"
    assert solved["dev_zero_ctx_verified"] is True
    assert solved["normalized_hardware"]["sku"] == "Ascend910_9392"
    assert solve_calls and solve_calls[0][1] == "Ascend910_9392"

    # Unsupported 310P raises typed CapabilityGap
    with pytest.raises(CapabilityGap):
        solve_deployment_public(
            "qwen3-32b",
            sku="Ascend310P",
            deployment_mode="colocated",
            num_devices=8,
            prompt_tokens=2048,
            output_tokens=128,
            tpot_slo_ms=50.0,
        )

    # Launch config rendering never emits nonexistent `--deployment-mode pd_disaggregated`
    rendered_coloc = render_stack_launch_config(
        solved,
        stack="vllm-ascend",
        runtime_binding={"port": 31000, "ascend_rt_visible_devices": "0,1,2,3"},
    )
    assert rendered_coloc["schema"] == "mindie-sim.launch-config/1"
    assert "--deployment-mode" not in rendered_coloc["script"]
    assert "--port 31000" in rendered_coloc["script"]
    assert 'ASCEND_RT_VISIBLE_DEVICES="0,1,2,3"' in rendered_coloc["script"]
    assert "--tensor-parallel-size 4" in rendered_coloc["script"]

    rendered_pd = render_stack_launch_config(
        {
            "deployment_mode": "pd_disaggregated",
            "model": "qwen3-32b",
            "sku": "Ascend910_9392",
            "parallel": {"tp": 4, "dp": 1, "ep": 1},
        },
        stack="vllm-ascend",
    )
    assert "--deployment-mode pd_disaggregated" not in rendered_pd["script"]
    assert "prefill" in rendered_pd["scripts"] and "decode" in rendered_pd["scripts"]
    assert "--deployment-mode pd_disaggregated" not in rendered_pd["scripts"]["decode"]

    cmp_out = compare_skus_public(
        "qwen3-32b",
        skus=["Ascend910B3", "Ascend910_9392"],
        deployment_mode="colocated",
        num_devices=8,
        prompt_tokens=2048,
        output_tokens=128,
        tpot_slo_ms=50.0,
        layers=2,
        pinned_parallel={"tp": 4, "dp": 2, "ep": 1, "pp": 1},
    )
    assert cmp_out["schema"] == "mindie-sim.sku-comparison-public/1"
    assert cmp_out["skus"] == ["Ascend910B3", "Ascend910_9392"]
    assert set(cmp_out["comparison"]["per_sku"]) == {"Ascend910B3", "Ascend910_9392"}


def test_formulate_rsi_targets_and_reconcile_service_observation() -> None:
    from mindie_agent.sim.public import formulate_rsi_targets, reconcile_service_observation

    plan = formulate_rsi_targets(
        {"model": "qwen3-32b", "sku": "Ascend910_9392", "tp": 4, "batch_size": 4, "layers": 2},
        observed_profile={"tpot_p50_ms": 45.0, "step_cv_pct": 2.0},
        candidate_knobs=("aclgraph", "kv_cache_dtype", "quant"),
    )
    assert plan["schema"] == "mindie-sim.rsi-target-plan/1"
    assert plan["ranked_targets"]
    knob_ids = {t["knob_id"] for t in plan["ranked_targets"]}
    assert "aclgraph" in knob_ids
    assert plan["exp_gate_recommendation"]["recommended_min_speedup_ratio"] >= 1.01

    v_ok = reconcile_service_observation(
        {"tps": 100.0, "tpot_ms": 20.0, "hbm_used_gib": 40.0},
        {"tps": 103.0, "tpot_ms": 19.5, "hbm_used_gib": 41.0},
    )
    assert v_ok["schema"] == "mindie-sim.service-reconciliation/1"
    assert v_ok["status"] == "verified"

    v_host = reconcile_service_observation(
        {"tpot_ms": 20.0},
        {"tpot_ms": 32.0},
        profiler_summary={"host_share": 0.35, "dominant_bottleneck": "launch_host_bound"},
    )
    assert v_host["status"] == "host_bottleneck_rsi"

    v_drift = reconcile_service_observation(
        {"tpot_ms": 20.0},
        {"tpot_ms": 30.0},
        profiler_summary={"host_share": 0.05},
    )
    assert v_drift["status"] == "drift_calibrate_stack"

    v_hbm = reconcile_service_observation(
        {"hbm_used_gib": 40.0, "hbm_feasible": True},
        {"hbm_used_gib": 58.0, "oom": True},
    )
    assert v_hbm["status"] == "hbm_mismatch"

    v_empty = reconcile_service_observation({}, {})
    assert v_empty["status"] == "insufficient_observation"
    assert v_empty["warnings"] == ["no_comparable_kpis_provided"]


def test_contracts_workspace_import_lock_concurrent_and_api_support_redaction(tmp_path: Path) -> None:
    from mindie_agent.sim.public import api_support, contracts

    assert hasattr(contracts, "_WORKSPACE_IMPORT_LOCK")

    # Concurrent workspace loads must not corrupt sys.path / sys.meta_path
    ws_dirs: list[Path] = []
    for idx in range(4):
        ws = tmp_path / f"ws_{idx}"
        ws.mkdir()
        (ws / "helper_mod.py").write_text(f"VALUE = {idx}\n", encoding="utf-8")
        (ws / "mindie_ext.py").write_text(
            "import helper_mod\n"
            f"EXTENSION = {{'id': 'ext_{idx}', 'version': '1.0', 'providers': []}}\n",
            encoding="utf-8",
        )
        ws_dirs.append(ws)

    orig_path = list(sys.path)
    orig_meta_len = len(sys.meta_path)

    def _load(d: Path) -> str:
        ctx = contracts.load_extensions(paths=(d,))
        return ctx.extensions[0].id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(_load, ws_dirs))
    assert sorted(ids) == [f"ext_{i}" for i in range(4)]
    assert sys.path == orig_path
    assert len(sys.meta_path) == orig_meta_len

    # A-DFX-07: _ops_replay preserves redacted error summary instead of dropping failure reason
    class _BrokenOp:
        def to_dict(self) -> dict[str, object]:
            raise RuntimeError("boom at /Users/alice/secret/case.json")

    replay = api_support._ops_replay([_BrokenOp()])
    assert isinstance(replay, dict)
    assert replay["type"] == "list"
    assert "replay_error" in replay
    assert "RuntimeError" in replay["replay_error"]
    assert "/Users/alice" not in replay["replay_error"]
    assert "<redacted-home>" in replay["replay_error"]


_TINY_TEST_MODEL_CFG: dict[str, object] = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 1024,
    "intermediate_size": 2816,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "vocab_size": 32000,
    "max_position_embeddings": 8192,
    "torch_dtype": "bfloat16",
}


def test_p1_1_calibration_overlay_measurably_changes_solve_and_empty_bundle_unapplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: Real CPU solve with calibrated resource/fabric overlay measurably changes TPOT/TPS; empty bundle reports applied=False."""
    from mindie_agent.sim.public import solve_deployment_public

    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")

    solve_kw: dict[str, object] = {
        "sku": "Ascend910_9392",
        "deployment_mode": "colocated",
        "mode": "simulation",
        "num_devices": 4,
        "prompt_tokens": 256,
        "output_tokens": 32,
        "tpot_slo_ms": 50.0,
        "max_sequences_per_dp": 16,
        "pinned_parallel": {"tp": 4, "dp": 1, "ep": 1, "pp": 1},
        "granted_workers": 1,
    }
    base_res = solve_deployment_public(_TINY_TEST_MODEL_CFG, **solve_kw)
    assert base_res["provenance"] == "sim-builtin-baseline"
    base_cfg = base_res["recommended_deployment"]["best_configuration"]
    tpot_base = float(base_cfg["effective_tpot_ms"])
    tps_base = float(base_cfg["sustainable_tps_per_die"])
    assert tpot_base > 0.0 and tps_base > 0.0

    # 1. Matching-SKU bundle with scaled HBM/cube resource services + fabric profile
    cal_dir = tmp_path / "cal_bundle"
    (cal_dir / "sim_overlay").mkdir(parents=True)
    (cal_dir / "curves").mkdir(parents=True)
    (cal_dir / "sim_overlay" / "resource_services.json").write_text(
        json.dumps(
            {
                "schema": "mindie-sim.resource-service-profile/1",
                "hardware": "Ascend910_9392",
                "source": {"kind": "user", "label": "p1_1_test"},
                "services": [
                    {
                        "id": "cal:Ascend910_9392:matmul",
                        "scope": "independent_resource",
                        "resources": ["cube"],
                        "phase": "calibrated_l0",
                        "work_unit": "flops",
                        "boundary": "resource_phase",
                        "startup_us": 0.0,
                        "response_us": 0.0,
                        "rate_scope": "aggregate",
                        "active_units": 1,
                        "supply": {
                            "kind": "absolute_rate",
                            "rate": 5.0e13,
                            "nominal_rate": 1.0e14,
                            "source": "test_p1_1",
                        },
                        "conditions": {"hardware": "Ascend910_9392", "op_family": "matmul"},
                        "provenance": {"sample_count": 4, "signed_bias_pct": 100.0},
                    },
                    {
                        "id": "cal:Ascend910_9392:fia",
                        "scope": "independent_resource",
                        "resources": ["hbm"],
                        "phase": "calibrated_l0",
                        "work_unit": "bytes",
                        "boundary": "resource_phase",
                        "startup_us": 0.0,
                        "response_us": 0.0,
                        "rate_scope": "aggregate",
                        "active_units": 1,
                        "supply": {
                            "kind": "absolute_rate",
                            "rate": 5.0e11,
                            "nominal_rate": 1.0e12,
                            "source": "test_p1_1",
                        },
                        "conditions": {"hardware": "Ascend910_9392", "op_family": "fia"},
                        "provenance": {"sample_count": 4, "signed_bias_pct": 100.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (cal_dir / "curves" / "hccl_profile.json").write_text(
        json.dumps(
            {
                "schema": "mindie-calibrated-fabric-profile/3",
                "sku": "Ascend910_9392",
                "tiers": {
                    "intra_node_hccs": {"operations": {"allreduce": {"bandwidth_gbps": 20.0, "alpha_us": 12.0}}},
                    "intra_package_die": {"operations": {"allreduce": {"bandwidth_gbps": 20.0, "alpha_us": 8.0}}},
                },
            }
        ),
        encoding="utf-8",
    )
    cal_manifest = cal_dir / "calibration_bundle.v1.json"
    cal_manifest.write_text(
        json.dumps(
            {
                "schema": "mindie-calibration-bundle/1",
                "bundle_tier": "phase_b_sim_aligned",
                "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
                "sim_alignment": {
                    "present": True,
                    "phase": "phase_b_sim_aligned",
                    "covered_families": ["matmul", "fia", "hccl"],
                    "overlay_refs": {
                        "resource_services_profile": "sim_overlay/resource_services.json",
                        "fabric_profile": "curves/hccl_profile.json",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cal_res = solve_deployment_public(_TINY_TEST_MODEL_CFG, calibration_bundle=cal_manifest, **solve_kw)
    assert cal_res["provenance"] == "user-calibrated-bundle"
    assert cal_res["calibration_overlay"]["applied"] is True
    assert cal_res["calibration_overlay"]["applied_overrides"]
    cal_cfg = cal_res["recommended_deployment"]["best_configuration"]
    tpot_cal = float(cal_cfg["effective_tpot_ms"])
    tps_cal = float(cal_cfg["sustainable_tps_per_die"])
    assert tpot_cal != pytest.approx(tpot_base)
    assert tpot_cal > tpot_base
    assert tps_cal != pytest.approx(tps_base)
    assert tps_cal < tps_base

    # 2. Matching-SKU fabric-only bundle also measurably changes solve output
    fab_only_bundle = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_tier": "phase_a_empirical",
        "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
        "fabric_profile": {
            "schema": "mindie-fabric-profile/1",
            "sku": "Ascend910_9392",
            "allreduce_effective_gbps": 15.0,
            "startup_us": 15.0,
        },
    }
    fab_res = solve_deployment_public(_TINY_TEST_MODEL_CFG, calibration_bundle=fab_only_bundle, **solve_kw)
    assert fab_res["calibration_overlay"]["applied"] is True
    assert fab_res["provenance"] == "user-calibrated-bundle"
    tpot_fab = float(fab_res["recommended_deployment"]["best_configuration"]["effective_tpot_ms"])
    assert tpot_fab != pytest.approx(tpot_base)
    assert tpot_fab > tpot_base

    # 3. Empty/unaligned bundle with NO applicable overlay parameters reports applied=False
    empty_bundle = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_tier": "phase_a_empirical",
        "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
        "empirical_summary": {
            "l0_families": {
                "matmul": {"meas_p50_us": 42.0, "qualified": 2},
            },
            "hccl_summary": {},
        },
        "sim_alignment": {"present": False, "covered_families": []},
    }
    empty_res = solve_deployment_public(_TINY_TEST_MODEL_CFG, calibration_bundle=empty_bundle, **solve_kw)
    assert empty_res["calibration_overlay"]["applied"] is False
    assert empty_res["calibration_overlay"]["reason"] == "no_applicable_overlay_parameters"
    assert empty_res["provenance"] == "sim-builtin-baseline"
    assert "calibration_overlay_no_applicable_parameters" in empty_res["calibration_overlay"]["warnings"]
    tpot_empty = float(empty_res["recommended_deployment"]["best_configuration"]["effective_tpot_ms"])
    assert tpot_empty == pytest.approx(tpot_base)


def test_p1_3_reconcile_calibration_bundle_zero_samples_and_modeled_baselines(tmp_path: Path) -> None:
    """P1-3: Zero matched pairs MUST NOT fake present=True/covered; valid shapes compute real sim baselines."""
    from mindie_agent.sim.public import reconcile_calibration_bundle

    # (a) Measurement-only L0 & S4 without matchable shapes -> present=False, sample_count=0, covered=[]
    curves_dir = tmp_path / "no_shapes" / "curves"
    curves_dir.mkdir(parents=True)
    (curves_dir / "l0_matmul.jsonl").write_text(
        json.dumps({"op_family": "matmul", "p50_us": 85.0, "qualified": True}) + "\n",
        encoding="utf-8",
    )
    bundle_unmatched = tmp_path / "no_shapes" / "calibration_bundle.v1.json"
    bundle_unmatched.write_text(
        json.dumps(
            {
                "schema": "mindie-calibration-bundle/1",
                "bundle_tier": "phase_a_empirical",
                "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
                "empirical_summary": {
                    "l0_families": {"matmul": {"artifact": "curves/l0_matmul.jsonl", "qualified": 1}},
                },
                "sim_alignment": {"present": False, "covered_families": ["matmul"]},
            }
        ),
        encoding="utf-8",
    )
    rec_zero = reconcile_calibration_bundle(
        bundle_unmatched,
        sku="Ascend910_9392",
        observed_subgraphs=[{"case_id": "opaque_case", "observed_ms": 1.25}],
    )
    assert rec_zero["phase"] == "phase_a_empirical"
    assert rec_zero["bundle_tier"] == "phase_a_empirical"
    assert rec_zero["provenance"] == "user-calibrated-empirical"
    assert "sim_alignment_zero_matched_samples" in rec_zero["warnings"]
    align_zero = rec_zero["sim_alignment"]
    assert align_zero["present"] is False
    assert align_zero["phase"] == "phase_a_empirical"
    assert align_zero["sample_count"] == 0
    assert align_zero["covered_families"] == []
    assert "matmul" in align_zero["baseline_fallback_families"]

    # (b) Measurement-only L0 WITH valid matmul geometry + unmatched norm -> real sim baseline for matmul ONLY
    curves_shaped = tmp_path / "shaped" / "curves"
    curves_shaped.mkdir(parents=True)
    (curves_shaped / "l0_matmul.jsonl").write_text(
        json.dumps(
            {
                "op_family": "matmul",
                "dtype": "bf16",
                "m": 128,
                "n": 4096,
                "k": 4096,
                "p50_us": 42.0,
                "qualified": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (curves_shaped / "l0_norm.jsonl").write_text(
        json.dumps({"op_family": "norm", "p50_us": 9.5, "qualified": True}) + "\n",
        encoding="utf-8",
    )
    bundle_shaped = tmp_path / "shaped" / "calibration_bundle.v1.json"
    bundle_shaped.write_text(
        json.dumps(
            {
                "schema": "mindie-calibration-bundle/1",
                "bundle_tier": "phase_a_empirical",
                "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
                "empirical_summary": {
                    "l0_families": {
                        "matmul": {"artifact": "curves/l0_matmul.jsonl", "qualified": 1},
                        "norm": {"artifact": "curves/l0_norm.jsonl", "qualified": 1},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    rec_shaped = reconcile_calibration_bundle(bundle_shaped, sku="Ascend910_9392")
    assert rec_shaped["phase"] == "phase_b_sim_aligned"
    assert rec_shaped["bundle_tier"] == "phase_b_sim_aligned"
    assert rec_shaped["provenance"] == "user-calibrated-sim-aligned"
    align_shaped = rec_shaped["sim_alignment"]
    assert align_shaped["present"] is True
    assert align_shaped["sample_count"] == 1
    assert align_shaped["covered_families"] == ["matmul"]
    assert "norm" not in align_shaped["covered_families"]
    assert "norm" in align_shaped["baseline_fallback_families"]
    assert align_shaped["overall_mape_pct"] is not None

    # (c) Measurement-only S4 observed_subgraphs WITH valid model_spec_or_id + geometry -> modeled baseline
    bundle_s4 = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_tier": "phase_a_empirical",
        "target_stack": {"sku": "Ascend910_9392", "soc_arch": "A3"},
        "empirical_summary": {"l0_families": {}},
    }
    rec_s4 = reconcile_calibration_bundle(
        bundle_s4,
        model_spec_or_id=_TINY_TEST_MODEL_CFG,
        sku="Ascend910_9392",
        observed_subgraphs=[
            {
                "case_id": "1layer-decode-b1-c256",
                "phase": "decode",
                "layers": 1,
                "batch_size": 1,
                "input_len": 256,
                "observed_ms": 0.25,
            }
        ],
    )
    assert rec_s4["bundle_tier"] == "phase_b_sim_aligned"
    assert rec_s4["sim_alignment"]["present"] is True
    assert rec_s4["sim_alignment"]["sample_count"] == 1
    assert rec_s4["sim_alignment"]["subgraph_parity"]["sample_count"] == 1


def test_p2_1_calibration_bundle_strict_sku_guard() -> None:
    """P2-1: Reject missing SKU and unrecognized SKU (e.g. Ascend910B99) against Ascend910B4."""
    from mindie_agent.sim.public import load_calibration_bundle

    missing_sku_bundle = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_tier": "phase_a_empirical",
        "target_stack": {"soc_arch": "A2"},
    }
    with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
        load_calibration_bundle(missing_sku_bundle, target_sku="Ascend910B4")

    forced_missing = load_calibration_bundle(
        missing_sku_bundle,
        target_sku="Ascend910B4",
        allow_cross_sku_overlay=True,
    )
    assert forced_missing["cross_sku_overlay"] is True
    assert forced_missing["provenance"] == "user-calibrated-bundle-cross-sku-warning"
    assert any("missing_bundle_sku" in w for w in forced_missing["warnings"])

    unknown_sku_bundle = {
        "schema": "mindie-calibration-bundle/1",
        "bundle_tier": "phase_a_empirical",
        "target_stack": {"sku": "Ascend910B99", "soc_arch": "A2"},
    }
    with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
        load_calibration_bundle(unknown_sku_bundle, target_sku="Ascend910B4")

    forced_unknown = load_calibration_bundle(
        unknown_sku_bundle,
        target_sku="Ascend910B4",
        allow_cross_sku_overlay=True,
    )
    assert forced_unknown["cross_sku_overlay"] is True
    assert forced_unknown["bundle_sku"] == "Ascend910B99"
    assert forced_unknown["provenance"] == "user-calibrated-bundle-cross-sku-warning"
    assert any("Ascend910B99" in w for w in forced_unknown["warnings"])


def test_p2_6_mindie_sim_dfx_trace_redacts_rack_ids_and_ipv4() -> None:
    'P2-6: mindie_agent.sim.dfx_trace redacts rack IDs & IPv4s BEFORE emitting sentinel or error JSON.'
    private_ip = "10." + "20.30.40"
    fallback_ip = "192.168." + "1.55"

    import io

    from mindie_agent.sim import dfx_trace

    dfx_trace.reset(op_id=f"op-rack06-{private_ip}", active=True)
    dfx_trace.record_degraded("timeout_rack06", f"peer rack08 at {private_ip} and 9.82.100.12 (track06 ok, 127.0.0.1 ok)")
    dfx_trace.record_provenance(calibration_source="bundle-rack06", fallback_ops=[f"op_{fallback_ip}"])

    sentinel_buf = io.StringIO()
    sentinel_line = dfx_trace.emit_sentinel(stream=sentinel_buf, command="solve-rack08", exit_code=1)
    assert sentinel_line is not None
    assert "track06" in sentinel_line
    assert "127.0.0.1" in sentinel_line
    sentinel_without_benign = sentinel_line.replace("track06", "")
    for secret in ("rack06", "rack08", private_ip, "9.82.100.12", fallback_ip):
        assert secret not in sentinel_without_benign

    err_buf = io.StringIO()
    err_line = dfx_trace.emit_child_error(
        TimeoutError(f"SSH timeout to rack06 / rack08 at {private_ip}"),
        exit_code=124,
        stream=err_buf,
    )
    for secret in ("rack06", "rack08", private_ip):
        assert secret not in err_line
    parsed_err = json.loads(err_line)
    assert parsed_err["schema"] == "mindie-child-error/1"
    assert "[REDACTED:INTERNAL_HOST]" in parsed_err["message"]
    assert "[REDACTED:IP]" in parsed_err["message"]


def test_p2_7_readonly_public_solve_and_compare_reject_export_kwargs(tmp_path: Path) -> None:
    """P2-7: solve_deployment_public and compare_skus_public reject file-export kwargs with zero disk writes."""
    from mindie_agent.sim.public import compare_skus_public, solve_deployment_public

    xlsx_target = tmp_path / "leak.xlsx"
    trace_target = tmp_path / "leak.trace.json"
    out_target = tmp_path / "leak.json"

    for bad_kw in (
        {"xlsx_path": str(xlsx_target)},
        {"trace_path": str(trace_target)},
        {"output_path": str(out_target)},
    ):
        with pytest.raises(ValueError, match="Read-only public facade"):
            solve_deployment_public(
                _TINY_TEST_MODEL_CFG,
                sku="Ascend910_9392",
                deployment_mode="colocated",
                num_devices=4,
                prompt_tokens=256,
                output_tokens=32,
                tpot_slo_ms=50.0,
                **bad_kw,
            )
        with pytest.raises(ValueError, match="Read-only public facade"):
            compare_skus_public(
                _TINY_TEST_MODEL_CFG,
                skus=["Ascend910B4", "Ascend910_9392"],
                deployment_mode="colocated",
                num_devices=4,
                prompt_tokens=256,
                output_tokens=32,
                tpot_slo_ms=50.0,
                **bad_kw,
            )

    assert not xlsx_target.exists()
    assert not trace_target.exists()
    assert not out_target.exists()


def test_launch_script_overrides_reach_runtime_ingress(tmp_path: Path) -> None:
    from mindie_agent.sim.cli.report import _apply_script_overrides_to_case, parse_script_for_report
    from mindie_agent.sim.export.bundle import compose_export_case
    from mindie_agent.sim.prediction.structure import parse_case

    script = tmp_path / "serve.sh"
    script.write_text(
        'export HCCL_BUFFSIZE=128\n'
        'vllm serve /weights/Qwen3-32B --max-num-batched-tokens 512 '
        '--compilation-config \'{"cudagraph_mode":"PIECEWISE"}\'\n',
        encoding="utf-8",
    )
    case, _ = compose_export_case("qwen3-32b", "Ascend910_9392")
    ingress = parse_script_for_report(script)
    parsed = parse_case(_apply_script_overrides_to_case(case, ingress))
    metadata = dict(parsed.runtime.metadata)
    assert parsed.runtime.max_num_batched_tokens == 512
    assert parsed.runtime.graph_capture_mode == "piecewise"
    assert metadata["env_vars"]["HCCL_BUFFSIZE"] == "128"
    options = metadata["single_spine"]["contract_inputs"]["requested_options"]
    assert options["cudagraph_mode"] == "PIECEWISE"


def test_reconciliation_normalizes_versioned_device_duration(tmp_path: Path) -> None:
    from mindie_agent.sim.public.calibration_reconciliation import _read_jsonl_sample_pairs

    observations = tmp_path / "observations.jsonl"
    row = {
        "schema_version": "mindie-bench-observation/2", "duration_ms": 0.014,
        "baseline_us": 10.0, "qualified": True, "boundary": "device_kernel", "timing_mode": "msprof",
    }
    observations.write_text("\n".join(map(json.dumps, (row, {**row, "timing_mode": "host_fallback"}))), encoding="utf-8")
    assert _read_jsonl_sample_pairs(observations, []) == [(14.0, 10.0)]
