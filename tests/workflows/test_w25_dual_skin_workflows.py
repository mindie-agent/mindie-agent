# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression scenarios for the workflow calibration blockers."""

from __future__ import annotations

import base64
import io
import json
import shlex
from pathlib import Path

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
from mindie_agent.integrations.profiler_adapter import load_env_fingerprint
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.offload.router import LocalProbeSnapshot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.spec import HardwareTarget, OptimizationSpec, SimulationSpec, WorkloadSpec
from mindie_agent.workflows import calibrate_stack, cli, model_advisor, model_ceiling
from mindie_agent.workflows.api import (
    CampaignState,
    UnitState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import inspect_campaign

pytestmark = pytest.mark.tier1
_A3 = "Ascend910_9392"


def _report(tmp_path: Path, **kwargs) -> dict:
    out = tmp_path / "out"
    summary = model_ceiling.run_model_ceiling(
        options=WorkflowRunOptions(state_dir=tmp_path / "state"), out_dir=out,
        auto_calibration=False, **kwargs,
    )
    assert summary.state == CampaignState.SUCCEEDED, summary.to_dict()
    return json.loads((out / "ceiling_report.v1.json").read_text())


def test_s1_01_analytical_bf16_decode_respects_origin_capacity(tmp_path):
    report = _report(
        tmp_path, model="qwen3-32b", sku="Ascend910B4-1", quant="bf16", num_devices=1,
        contexts="4096:1024", deployment_mode="pd_decode", mode="analytical", tpot_sla_ms=1000,
    )
    point = report["points"][0]
    assert not point["feasible"]
    assert point["infeasible_reason"] == "decode_hbm_oom"
    assert point["metrics"]["max_batch_feasible"] == 0
    assert point["metrics"]["goodput_output_tps_per_die"] == 0


@pytest.fixture(scope="module")
def causal_point(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    from mindie_agent.offload import router

    route = router.route_workload

    def route_with_fixture(policy, **kwargs):
        def ram_checker(*, min_available_bytes):
            return LocalRamCheckResult(True, 48 * 1024**3, min_available_bytes, 64 * 1024**3, PlatformKind.LINUX)

        return route(policy, ram_checker=ram_checker, **kwargs)

    mp.setattr(router, "route_workload", route_with_fixture)
    try:
        yield _report(
            tmp_path_factory.mktemp("winner"), model="qwen3-32b", sku="a3-8p", num_devices=2,
            quant="bf16", contexts="64:16", layers=2, max_sequences_per_dp=4,
            pinned_parallel={"tp": 2, "dp": 1, "ep": 1, "pp": 1},
            deployment_mode="pd_decode", mode="simulation", tpot_sla_ms=1000,
            local_probe=LocalProbeSnapshot(
                cpu_count=16, total_ram_gib=64.0, available_ram_gib=48.0,
                c11_accel_available=True, c11_accel_active=True,
            ),
        )["points"][0]
    finally:
        mp.undo()


def test_s1_03_causal_roofline_has_winning_batch_geometry(causal_point):
    assert causal_point["metrics"]["max_batch_feasible"] == 4
    assert causal_point["roofline"]["decode"]["geometry"]["sequences"] == 4
    assert causal_point["efficiency_4d"]["decode"]["memory_bw_eff"] > 0


def test_s1_04_causal_used_hbm_excludes_capacity_reserve(causal_point):
    metrics = causal_point["metrics"]
    assert metrics["hbm_capacity_gib_per_die"] == 64
    assert metrics["hbm_usable_gib_per_die"] == pytest.approx(57.6)
    assert 0 < metrics["hbm_used_gib_per_die"] < 5
    assert metrics["hbm_utilization"] == pytest.approx(metrics["hbm_used_gib_per_die"] / 57.6, abs=0.0002)


def test_s1_05_decode_pool_emits_no_prefill_goodput(causal_point):
    assert causal_point["metrics"]["ttft_ms"] is None
    assert causal_point["metrics"]["goodput_prefill_tps_per_die"] == 0
    assert causal_point["metrics"]["goodput_output_tps_per_die"] > 0


@pytest.mark.parametrize("sku,gib", [("Ascend950PR_958b", 112), ("Ascend910B4-1", 64)])
def test_s3_01_advisor_hbm_is_canonical(sku, gib):
    profile = model_advisor.resolve_sku_profile(sku)
    assert profile.hbm_capacity_gib == gib
    assert profile.hbm_capacity_source == "sim.device.memory_bytes"


def test_s3_04_advisor_reads_a2_link_rates_from_the_hardware_catalog():
    sku = model_advisor.resolve_sku_profile("Ascend910B4")
    assert sku.intra_node_bytes_per_s == pytest.approx(18.2e9)
    assert sku.inter_node_bytes_per_s == pytest.approx(20e9)


@pytest.mark.parametrize(
    "name,full,recurrent,experts", [
        ("kimi-k3.1", 24, 69, 896), ("step-5-preview", 92, 0, 352),
        ("longcat-flash-lite", 28, 0, 256), ("bailing-v3", 16, 48, 256),
    ],
)
def test_s3_08_canonical_layer_plan_geometry(name, full, recurrent, experts):
    bp = model_advisor.inspect_model_blueprint(name)
    arc = bp.architecture
    assert len(arc["full_attn_layer_ids"]) == full
    assert len(arc["linear_attn_layer_ids"]) == recurrent
    assert arc["moe"]["n_routed_experts"] == experts
    assert bp.weight_accounting["total_params"] == int(load_model(name).to_dict()["catalog_facts"]["parameter_count_body"])


@pytest.mark.parametrize("name,fmt", [("kimi-k3.1", "mxfp4"), ("deepseek-v4-flash", "mxfp4"), ("qwen3-32b", "bf16")])
def test_s3_09_canonical_weight_payload_and_scales(name, fmt):
    bp = model_advisor.inspect_model_blueprint(name)
    model = load_model(name)
    assert bp.quantization["expert_weight_format"] == fmt
    assert bp.weight_accounting["total_bytes"] == pytest.approx(model.to_dict()["catalog_facts"]["resident_weight_bytes_body"], rel=0.005)
    if fmt == "mxfp4":
        assert bp.quantization["scale_and_zp_bytes"] > 0
    else:
        assert bp.quantization["scale_and_zp_bytes"] == 0


def test_s5_03_mxfp8_weight_alias_and_kv_are_independent():
    quant = model_advisor._map_quant_for_sim({"quantization": {"recipe": "BF16"}}, "auto", "W8A8_MXFP8")
    assert quant == "mxfp8"
    assert model_advisor._map_quant_for_sim({}, "auto", "W4A8") == "w4a8"
    with pytest.raises(model_advisor.AdvisorUsageError, match="W4A8C8"):
        model_advisor._map_quant_for_sim({}, "auto", "W4A8C8")
    assert model_advisor._map_kv_dtype_for_sim("int8") == "int8"
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        opt=OptimizationSpec(quant=quant, kv_cache_dtype="int8"),
        workload=WorkloadSpec(prompt_tokens=8, output_tokens=2),
        admission_tier="structural_probe",
    )
    case, *_ = bridge_scenario_to_contracts(resolve_scenario(spec))
    assert case.model.quant.present
    assert case.model.quant.value.weight_format == "mxfp8"
    assert case.model.quant.value.activation_format == "fp8_e4m3"
    assert case.model.quant.value.kv_dtype == "int8"


def test_s5_04_preserves_both_a3_topologies_and_pcie_sku():
    _, _, _, _, cells = model_ceiling.build_model_ceiling_campaign_spec(
        model="qwen3-32b", skus="a3-8p,a3-16p,a5-server-pr-pcie-16p", auto_calibration=False,
    )
    assert [(c.sku, c.topology_preset) for c in cells] == [
        (_A3, "a3_8p"), (_A3, "a3_16p"), ("Ascend950PR_9579", "a5_pcie_16p"),
    ]
    for cell in cells:
        alias = {"a3_8p": "a3-8p", "a3_16p": "a3-16p", "a5_pcie_16p": "a5-server-pr-pcie-16p"}[cell.topology_preset]
        profile = model_advisor.resolve_sku_profile(alias)
        assert (profile.sku, profile.topology_preset) == (cell.sku, cell.topology_preset)


def _phase_a_bundle(path: Path, driver: str) -> Path:
    path.parent.mkdir(parents=True)
    doc = {
        "schema": "mindie-calibration-bundle/1",
        "phase": "phase_a_empirical",
        "privacy_verified": True,
        "target_stack": {
            "sku": _A3,
            "soc_arch": "A3",
            "driver_version": driver,
            "framework": "vllm-ascend",
            "cann": "9.2.0",
        },
        "artifacts": [],
        "empirical_summary": {"l0_families": {"matmul": {"qualified": 1}}},
        "sim_alignment": {"present": False},
    }
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("driver", ["26.1.1", "V100R001C10SPC009B220"])
def test_s8_02_sealed_driver_identity_at_workflow_boundaries(tmp_path, driver):
    path = _phase_a_bundle(tmp_path / "calibrations" / "capture" / "calibration_bundle.v1.json", driver)
    assert calibrate_stack.discover_calibration_bundle(_A3, data_home=tmp_path) == path
    digest = calibrate_stack.load_calibration_bundle(path).bundle_sha256
    overlay = model_ceiling.validate_calibration_overlay(path, skus=(_A3,))
    assert overlay[_A3]["bundle_sha256"] == digest
    manifest = json.loads(path.read_text())
    manifest["target_stack"]["driver_version"] = "different"
    path.write_text(json.dumps(manifest))
    assert calibrate_stack.discover_calibration_bundle(_A3, data_home=tmp_path) is None
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="sha256_mismatch"):
        model_ceiling.validate_calibration_overlay(path, skus=(_A3,))
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="sha256_mismatch"):
        calibrate_stack.load_calibration_bundle(path)


def _environment(cann: str, driver: str) -> dict:
    env = {"sku": _A3, "soc_arch": "A3", "driver_version": driver, "cann_version": cann}
    fp = load_env_fingerprint()
    return {**env, "env_fingerprint_id": fp.compute_env_fingerprint_id(env), "stack_fingerprint": fp.compute_stack_fingerprint(env)}


def test_s8_03_resume_rejects_new_cann_driver_observations(tmp_path):
    original = _environment("9.2.0", "25.5.0")
    observed = original

    def runner(ctx):
        if ctx.unit_spec.stage_id == "env_abi":
            return {"env": original}
        if ctx.unit_spec.stage_id == "l0_curves":
            return {"observations": [{**observed, "status": "ok", "qualified": True, "p50_us": 12.0}]}
        if ctx.unit_spec.stage_id == "hccl_fabric":
            return {"samples": [{
                "op": ctx.unit_spec.params["collective"], "tier": ctx.unit_spec.params["tier"],
                "bytes": 4096, "latency_us": 12.0, "qualified": True, "validated": True,
                "timing_mode": "eager", "rank": 0, "group_size": 2,
            }]}
        raise AssertionError(ctx.unit_spec.stage_id)

    state = tmp_path / "state"
    out = tmp_path / "bundle"
    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend", cann="9.2.0", sku=_A3, ops=("matmul",), dtypes=("bf16",),
        out_dir=out, options=WorkflowRunOptions(state_dir=state), stage_runner=runner,
    )
    assert summary.state == CampaignState.SUCCEEDED
    manifest = out / "calibration_bundle.v1.json"
    original_manifest = manifest.read_bytes()
    observed = _environment("9.3.0", "26.2.0")
    calibrate_stack.resume_calibrate_stack(
        summary.campaign_id, options=WorkflowRunOptions(state_dir=state, from_stage="l0_curves"), stage_runner=runner,
    )
    inspected = inspect_campaign(state / summary.campaign_id)
    assert all(u["last_error_code"] == "CALIBRATION_ENVIRONMENT_CHANGED" for u in inspected["units"] if u["stage_id"] == "l0_curves")
    assert manifest.read_bytes() == original_manifest


def test_s5_11_remote_lease_uses_exact_collective_rank_count(tmp_path):
    spec = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="vllm-ascend", cann="9.2.0", sku=_A3, host="a3-test", profile="quick",
    )
    unit = next(u for u in spec.units if u.stage_id == "hccl_fabric" and u.params["tier"] == "intra_node_hccs")
    assert unit.params["rank_groups"] == [2, 4, 8]
    counts = []

    class Leases:
        def acquire(self, *, host, cards):
            counts.append(cards)
            return {"allowed_phy_ids": list(range(cards))}

    def capture(host, command, _cwd, _timeout_s):
        assert host == "a3-test"
        snippet = shlex.split(command)[-1]
        encoded_payload = snippet.split(" = '", 1)[1].split("'", 1)[0]
        payload = json.loads(base64.b64decode(encoded_payload))
        assert payload["rank_groups"] == [8]
        return RemoteExecResult(True, 0, json.dumps({"status": "ok", "rank_groups": [2]}), "")

    def npu_inventory(ctx):
        if ctx.unit_spec.stage_id == "env_abi":
            return {"env": _environment("9.2.0", "25.5.0")}
        if ctx.unit_spec.stage_id == "l0_curves":
            return {"observations": [{"status": "ok", "qualified": True, "p50_us": 12.0}]}
        return None

    state_dir = tmp_path / "state"
    result = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend", cann="9.2.0", sku=_A3, host="a3-test", profile="quick",
        ops=("matmul",), dtypes=("bf16",), out_dir=tmp_path / "bundle",
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="rank-mismatch", max_failures=64),
        stage_runner=dict.fromkeys(("env_abi", "l0_curves"), npu_inventory), remote_runner=capture, lease_manager=Leases(),
    )
    units = inspect_campaign(state_dir / "rank-mismatch", unit_id=unit.unit_id)["units"]
    (failed,) = units
    assert result.counts["failed_terminal"] >= 1
    assert counts == [8]
    assert failed["state"] == UnitState.FAILED_TERMINAL.value
    assert failed["last_error_code"] == "HCCL_RANK_COUNT_MISMATCH"


def test_s8_08_phase_a_bundle_admission_does_not_claim_applied(tmp_path):
    path = _phase_a_bundle(tmp_path / "l0" / "calibration_bundle.v1.json", "25.5.0")
    report = _report(
        tmp_path, model="qwen3-32b", sku=_A3, num_devices=2, contexts="32:4",
        deployment_mode="pd_decode", mode="analytical", layers=1, calibration_bundle=path,
        max_sequences_per_dp=2, pinned_parallel={"tp": 1, "dp": 1, "ep": 1, "pp": 1},
    )
    assert report["calibration_overlay"]["admitted"] is True
    assert report["points"][0]["calibration_overlay"]["applied"] is False
    assert report["calibration_overlay"]["applied"] is False
    assert report["confidence_tier"] == "causal_sim"
    assert report["provenance"] == "sim-builtin-baseline"
    stdout = io.StringIO()
    assert cli.main([
        "model-ceiling", "--model", "qwen3-32b", "--sku", _A3, "--analytical-preview", "--dry-run",
        "--calibration-bundle", str(path), "--json",
    ], stdout=stdout) == 0
    preview = json.loads(stdout.getvalue())["payload"]
    assert preview["workflow_type"] == "model-ceiling"
    assert preview["dry_run"] is True
    assert "confidence_tier" not in preview
