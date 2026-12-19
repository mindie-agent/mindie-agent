# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Check the Sim and Profiler adapters against bundled model and hardware data.
[Invariants] Adapters call the real engine APIs with CPU-only inputs.
[Timeouts & Locks] These catalog and policy lookups need no subprocesses or leases.
[Side-Effect Policy] Packaged resources are read-only and tests use the isolated environment.
"""

from __future__ import annotations

import json

import pytest
from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, PreconditionError
from mindie_agent.integrations.api import CatalogModelConfig, IntegrationOutcome, ProfilerHardware
from mindie_agent.integrations.profiler_adapter import describe_hardware, detect_visible_npu_count
from mindie_agent.integrations.sim_adapter import (
    _decode_worker_document,
    _sim_worker_acceleration_env,
    _sim_worker_error,
    list_sim_catalog_model_identities,
    load_catalog_config,
    validate_deployment_mode,
)
from mindie_agent.sim.model_catalog import load_model

pytestmark = pytest.mark.tier0


def test_placed_sim_retains_real_worker_diagnostics_only_for_matching_failures(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.sim.cli import main

    code = main(["predict", "--json", "--model", "missing-model-for-test", "--hardware", "a3",
                 "--num-devices", "4", "--step", "--bs", "8", "--ctx", "4096", "--stdout-only"])
    raw = json.loads(capsys.readouterr().out)
    assert code == ExitCode.USAGE_ERROR and raw["payload"] is None
    outcome = IntegrationOutcome(OutcomeState.FAILED, code, raw)
    assert _decode_worker_document("predict", outcome) is None
    error = _sim_worker_error(outcome)
    assert isinstance(error, MindieCoreError) and error.error_code == "INVALID_ARGUMENTS"
    assert str(error) == raw["message"] and "missing-model-for-test" in str(error)
    assert error.remediation == raw["remediation"]
    for change in ({"is_error": False}, {"outcome": "succeeded"}, {"exit_code": 1}, {"exit_code": "2"}):
        rejected = _sim_worker_error(IntegrationOutcome(OutcomeState.FAILED, code, {**raw, **change}))
        assert isinstance(rejected, MindieCoreError) and rejected.error_code == "SIM_EXECUTION_FAILED"
    transport = _sim_worker_error(IntegrationOutcome(OutcomeState.FAILED, code, raw, error_code="TRANSPORT"))
    assert isinstance(transport, MindieCoreError) and transport.error_code == "TRANSPORT"


def test_sim_worker_receives_explicit_backend_policy_without_host_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINDIE_SIM_ACCEL", raising=False)
    monkeypatch.delenv("MINDIE_SIM_DISABLE_ACCEL", raising=False)
    monkeypatch.setenv("MINDIE_SIM_ENGINE_BACKEND", "native")
    monkeypatch.setenv("MINDIE_SIM_NO_AUTO_BUILD", "1")
    monkeypatch.setenv("MINDIE_SIM_ACCEL_READ_ONLY", "1")
    monkeypatch.setenv("MINDIE_SIM_ACCEL_EPOCH", "0")
    monkeypatch.setenv("MINDIE_SIM_CC", "/coordinator/cc")
    assert dict(_sim_worker_acceleration_env()) == {
        "MINDIE_SIM_ACCEL": "c", "MINDIE_SIM_NO_AUTO_BUILD": "1",
        "MINDIE_SIM_ACCEL_READ_ONLY": "1", "MINDIE_SIM_ACCEL_EPOCH": "0",
    }
    monkeypatch.setenv("MINDIE_SIM_DISABLE_ACCEL", "yes")
    disabled = dict(_sim_worker_acceleration_env())
    assert disabled["MINDIE_SIM_ACCEL"] == "python"
    assert disabled["MINDIE_SIM_DISABLE_ACCEL"] == "1"


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("model", "layers"), [("qwen3-32b", 64), ("deepseek-v3", 61), ("kimi-k3", 93)])
def test_sim_catalog_config_and_advisor_agree_on_declared_geometry(model: str, layers: int) -> None:
    config = load_catalog_config(model)
    assert isinstance(config, CatalogModelConfig)
    assert config.key == model
    declared = json.loads(config.path.read_text(encoding="utf-8"))
    assert declared.get("text_config", declared)["num_hidden_layers"] == layers

    sim_model = load_model(model)
    assert sim_model.layers == layers


def test_sim_catalog_identity_resolves_a_declared_alias() -> None:
    identity = next(row for row in list_sim_catalog_model_identities() if row["key"] == "qwen3-32b")
    assert isinstance(identity["key"], str) and isinstance(identity["aliases"], tuple)
    alias = next(alias for alias in identity["aliases"] if alias != identity["key"])
    assert load_catalog_config(alias) == load_catalog_config(identity["key"])
    assert load_catalog_config("a-model-not-in-the-bundled-catalog") is None


def test_sim_deployment_mode_normalizes_values_and_returns_repair_hint() -> None:
    assert validate_deployment_mode(" PD_DECODE ", command_name="screen") == ("pd_decode", None)
    mode, hint = validate_deployment_mode("hybrid", command_name="screen")
    assert mode is None
    assert hint is not None
    assert hint.field == "--deployment-mode"
    assert "hybrid" in hint.problem
    assert "pd_decode" in hint.expected


def test_profiler_hardware_alias_projects_canonical_inventory() -> None:
    hardware = describe_hardware("800i-a3")
    assert isinstance(hardware, ProfilerHardware)
    assert hardware == describe_hardware("Ascend910_9392")
    assert hardware.sku == "Ascend910_9392"
    assert hardware.architecture == "A3"
    assert hardware.dies_per_package == 2
    assert hardware.l2_bytes_per_die == 192 * 1024**2
    assert hardware.hbm_bytes_per_s == pytest.approx(1.6e12)
    assert hardware.compute_peaks["bf16"] > hardware.compute_peaks["fp32"] > 0


def test_profiler_visible_device_mask_counts_physical_ids_and_rejects_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5,7")
    assert detect_visible_npu_count() == 3
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,2")
    with pytest.raises(PreconditionError) as rejected:
        detect_visible_npu_count()
    assert rejected.value.error_code == "NPU_DEVICE_COUNT_UNAVAILABLE"
