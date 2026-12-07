# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0 tests for mindie_profiler.bench profile_plans, env_fingerprint, and abi S1 helpers.

[Role]
  Verify pure-stdlib calibration profile plans (`quick`/`standard`/`full`),
  arch-gated dtype/fabric planning, sealed `mindie-bench-plan/2` emission,
  multi-framework stack fingerprinting, pure-CPU ABI summaries, ISO-02 isolation,
  and strict zero-magic-number compliance.
[Invariants]
  * Pure CPU execution (DEV-ZERO-CTX): zero torch/torch_npu/mindie_sim imports.
  * Zero mindie_agent imports in src/mindie_profiler/.
  * Zero JSON hardware parameter file modifications.
[Timeouts & Locks]
  Runs in < 5 s with bounded in-memory checks and a single magic-number gate subprocess.
[Side-Effect Policy]
  Writes only inside pytest tmp_path when testing temporary CANN layouts.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import types
from pathlib import Path

import pytest
from mindie_agent.profiler.bench import abi, env_fingerprint, profile_plans
from mindie_agent.profiler.bench.abi_portable import forbidden_prediction_keys, portable_violations
from mindie_agent.profiler.bench.campaign_store import PLAN_V2_SCHEMA, verify_seal
from mindie_agent.profiler.bench.operators import OPERATOR_BUILDERS
from mindie_agent.profiler.sources.events import ProfilerUsageError

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGIC_GATE = REPO_ROOT / "scripts" / "ci" / "profiler" / "check_no_magic_numbers.py"


@pytest.mark.tier0
def test_calibration_profile_plans_registry_and_monotonic_budgets() -> None:
    assert profile_plans.CALIBRATION_PROFILES == ("quick", "standard", "full")
    assert set(profile_plans.CALIBRATION_PROFILE_PLANS) == {"quick", "standard", "full"}

    quick = profile_plans.CALIBRATION_PROFILE_PLANS["quick"]
    standard = profile_plans.CALIBRATION_PROFILE_PLANS["standard"]
    full = profile_plans.CALIBRATION_PROFILE_PLANS["full"]

    assert isinstance(quick, profile_plans.ProfilePlan)
    assert isinstance(standard, profile_plans.ProfilePlan)
    assert isinstance(full, profile_plans.ProfilePlan)

    assert quick.capture_modes == ("eager",)
    assert "aclgraph" in standard.capture_modes
    assert "aclgraph" in full.capture_modes
    assert quick.max_cases_per_family <= standard.max_cases_per_family <= full.max_cases_per_family
    assert quick.unit_timeout_s <= standard.unit_timeout_s <= full.unit_timeout_s
    assert len(quick.op_families) <= len(standard.op_families) <= len(full.op_families)
    assert quick.include_one_layer_subgraph is False
    assert full.include_one_layer_subgraph is True
    assert "loaded" in full.fabric_regimes
    assert set(quick.fabric_size_buckets) == {"small", "medium", "large"}
    assert max(quick.fabric_size_buckets["large"]) < max(full.fabric_size_buckets["large"])

    # Frozen immutability check
    with pytest.raises(AttributeError):
        quick.profile = "mutated"  # type: ignore[misc]


@pytest.mark.tier0
def test_get_calibration_profile_plan_sku_arch_and_validation() -> None:
    a2_plan = profile_plans.get_calibration_profile_plan("quick", sku="Ascend910B4")
    assert a2_plan.soc_arch == "A2"
    assert any(tier.startswith("a2_hccs_mesh") for tier in a2_plan.fabric_tiers)
    assert "fp8_e4m3" not in a2_plan.dtypes

    a3_plan = profile_plans.get_calibration_profile_plan("standard", sku="Ascend910_9392")
    assert a3_plan.soc_arch == "A3"
    assert "intra_package_sio" in a3_plan.fabric_tiers
    assert "intra_node_hccs" in a3_plan.fabric_tiers

    a5_plan = profile_plans.get_calibration_profile_plan("standard", sku="Ascend950DT_9582")
    assert a5_plan.soc_arch == "A5"
    assert "fp8_e4m3" in a5_plan.dtypes
    assert any("a5_ub_mesh" in tier for tier in a5_plan.fabric_tiers)

    a2_multi = profile_plans.get_calibration_profile_plan(
        "standard", sku="Ascend910B4", multi_node=True
    )
    assert "inter_node_roce" in a2_multi.fabric_tiers

    a5_multi = profile_plans.get_calibration_profile_plan(
        "standard", sku="Ascend950DT_9582", multi_node=True
    )
    assert "inter_node_superpod" in a5_multi.fabric_tiers

    # A2 must reject native FP8 dtypes fail-closed
    with pytest.raises(ProfilerUsageError):
        profile_plans.get_calibration_profile_plan(
            "quick", sku="Ascend910B4", dtypes=("bf16", "fp8_e4m3")
        )

    # Invalid profile / op family / capture mode fail closed
    with pytest.raises(ProfilerUsageError):
        profile_plans.get_calibration_profile_plan("ultra_bogus")
    with pytest.raises(ProfilerUsageError):
        profile_plans.get_calibration_profile_plan("quick", ops=("nonexistent_family",))
    with pytest.raises(ProfilerUsageError):
        profile_plans.get_calibration_profile_plan("quick", capture_modes=("magic_graph",))


@pytest.mark.tier0
def test_build_calibration_plan_emits_sealed_v2_plans_for_all_op_families() -> None:
    for family in profile_plans.DEFAULT_OP_FAMILIES:
        plan = profile_plans.build_calibration_plan(
            "quick",
            family,
            sku="Ascend910_9392",
            dtypes=("bf16",),
            capture_modes=("eager",),
        )
        assert plan["schema"] == PLAN_V2_SCHEMA
        assert verify_seal(plan, "plan_sha256") is True
        assert forbidden_prediction_keys(plan) == []
        assert len(plan["cases"]) >= 1
        quick_cap = profile_plans.CALIBRATION_PROFILE_PLANS["quick"].max_cases_per_family
        assert len(plan["cases"]) <= quick_cap
        for case in plan["cases"]:
            assert case["nodes"]
            for node in case["nodes"]:
                assert node["builder"] in OPERATOR_BUILDERS, (
                    f"family={family} referenced unknown builder {node['builder']!r}"
                )


@pytest.mark.tier0
def test_profile_plans_and_bench_helpers_enforce_iso02_and_zero_magic_numbers() -> None:
    checked_files = (
        REPO_ROOT / "mindie_agent" / "profiler" / "bench" / "profile_plans.py",
        REPO_ROOT / "mindie_agent" / "profiler" / "bench" / "env_fingerprint.py",
        REPO_ROOT / "mindie_agent" / "profiler" / "bench" / "abi.py",
    )
    for py_path in checked_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        for module in imports:
            parts = module.split(".")
            assert parts[0] not in {"mindie_sim", "torch", "torch_npu"}, (py_path, module)
            if parts[0] == "mindie_agent":
                assert parts[1:2] in (["profiler"], ["contracts"], ["core"]), (py_path, module)
        # Strict magic-number check
        proc = subprocess.run(
            [sys.executable, "-B", str(MAGIC_GATE), "--root", f"profiler={py_path}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"{py_path.name} failed magic-number gate:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier0
def test_collect_stack_fingerprint_and_collect_abi_summary(tmp_path: Path) -> None:
    # Build fake CANN 8.2 install info to verify CANN 8.x records mspti_available=False cleanly
    cann8_root = tmp_path / "cann_8_2"
    arch_dir = cann8_root / "aarch64-linux"
    arch_dir.mkdir(parents=True)
    (arch_dir / "ascend_toolkit_install.info").write_text(
        "version=8.2.RC1\ninnerversion=V100R001C19\narch=aarch64\n",
        encoding="utf-8",
    )

    fp_vllm = env_fingerprint.collect_stack_fingerprint(
        framework="vllm-ascend@0.8.1",
        sku="Ascend910_9392",
        dies_per_package=2,
        cann_root=cann8_root,
        driver_info_path=tmp_path / "missing_driver.info",
        observed_clock_mhz=1650.0,
        nominal_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
        home=str(tmp_path),
    )
    assert fp_vllm["env_fingerprint_id"].startswith("env-ascend910_9392-cann8.2.rc1-")
    assert fp_vllm["stack_fingerprint"].startswith("cal-ascend910_9392-vllm_ascend_0_8_1-cann8_2_rc1-")
    assert fp_vllm["mspti_available"] is False
    assert fp_vllm["framework_name"] == "vllm-ascend"
    assert fp_vllm["framework_version"] == "0.8.1"
    assert portable_violations(fp_vllm, home=str(tmp_path)) == []

    # Volatile clock jitter must NOT change static env_fingerprint_id or stack_fingerprint
    fp_jitter = env_fingerprint.collect_stack_fingerprint(
        framework="vllm-ascend@0.8.1",
        sku="Ascend910_9392",
        dies_per_package=2,
        cann_root=cann8_root,
        driver_info_path=tmp_path / "missing_driver.info",
        observed_clock_mhz=1620.0,
        nominal_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        physical_id=7,
        environ={},
        home=str(tmp_path),
    )
    assert fp_jitter["env_fingerprint_id"] == fp_vllm["env_fingerprint_id"]
    assert fp_jitter["stack_fingerprint"] == fp_vllm["stack_fingerprint"]

    # Switching framework must produce distinct bucket and stack fingerprints
    fp_mindie = env_fingerprint.collect_stack_fingerprint(
        framework="mindie-llm@2.0.RC1",
        sku="Ascend910_9392",
        dies_per_package=2,
        cann_root=cann8_root,
        driver_info_path=tmp_path / "missing_driver.info",
        observed_clock_mhz=1650.0,
        nominal_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
        home=str(tmp_path),
    )
    assert fp_mindie["env_fingerprint_id"] != fp_vllm["env_fingerprint_id"]
    assert fp_mindie["stack_fingerprint"] != fp_vllm["stack_fingerprint"]

    # Pure-CPU static ABI summary
    static_summary = abi.collect_abi_summary(sku="Ascend910_9392")
    assert static_summary["schema"] == "mindie-bench-abi-summary/1"
    assert static_summary["probe_mode"] == "static_catalog"
    assert static_summary["degraded"] is False
    assert static_summary["supported_builders"] > 0
    assert static_summary["failed_canaries"] == 0

    # Pure-CPU namespace_probe contract with real Python module objects (zero torch_npu)
    def _quant_matmul_probe() -> list[str]:
        return ["default"]

    op_mod = types.ModuleType("probe_npu_quant_matmul")
    op_mod.__dict__["overloads"] = _quant_matmul_probe
    op_mod.__dict__["_schema"] = "npu_quant_matmul(Tensor x, Tensor per_token_scale) -> Tensor"
    npu_ns = types.ModuleType("probe_npu_ns")
    npu_ns.__dict__["npu_quant_matmul"] = op_mod
    empty_ns = types.ModuleType("probe_torch_npu_ns")
    ns_summary = abi.collect_abi_summary(
        namespaces={"npu": npu_ns, "torch_npu": empty_ns},
        sku="Ascend910_9392",
    )
    assert ns_summary["probe_mode"] == "namespace_probe"
    assert ns_summary["degraded"] is True
    assert "npu_quant_matmul" in ns_summary["available_targets"]
    assert ns_summary["supported_builders"] >= 1
    assert "torch_npu" not in sys.modules
