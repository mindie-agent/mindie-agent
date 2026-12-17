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
import json
import shlex
from pathlib import Path

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.integrations.profiler_adapter import load_env_fingerprint
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.sim.cli.ceiling import _load_calibration_for_sku
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import (
    CampaignState,
    UnitState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import inspect_campaign

pytestmark = pytest.mark.tier1
_A3 = "Ascend910_9392"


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
    _, _, overlay = _load_calibration_for_sku(str(path), sku=_A3, allow_cross_sku=False)
    assert overlay["bundle_sha256"] == digest
    manifest = json.loads(path.read_text())
    manifest["target_stack"]["driver_version"] = "different"
    path.write_text(json.dumps(manifest))
    assert calibrate_stack.discover_calibration_bundle(_A3, data_home=tmp_path) is None
    with pytest.raises(SimDiagnosticError, match="sha256_mismatch"):
        _load_calibration_for_sku(str(path), sku=_A3, allow_cross_sku=False)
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
