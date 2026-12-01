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
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.integrations.api import CatalogModelConfig, ProfilerHardware
from mindie_agent.integrations.profiler_adapter import describe_hardware, detect_visible_npu_count
from mindie_agent.integrations.sim_adapter import (
    list_sim_catalog_model_identities,
    load_catalog_config,
    validate_deployment_mode,
)
from mindie_agent.workflows.model_advisor import inspect_model_blueprint

pytestmark = pytest.mark.tier0


@pytest.mark.case_timeout(45)
@pytest.mark.parametrize(("model", "layers"), [("qwen3-32b", 64), ("deepseek-v3", 61), ("kimi-k3", 93)])
def test_sim_catalog_config_and_advisor_agree_on_declared_geometry(model: str, layers: int) -> None:
    config = load_catalog_config(model)
    assert isinstance(config, CatalogModelConfig)
    assert config.key == model
    declared = json.loads(config.path.read_text(encoding="utf-8"))
    assert declared.get("text_config", declared)["num_hidden_layers"] == layers

    blueprint = inspect_model_blueprint(model)
    assert blueprint.source["kind"] == "catalog_config"
    assert blueprint.architecture["num_hidden_layers"] == layers


def test_sim_catalog_identity_resolves_a_declared_alias() -> None:
    identity = next(row for row in list_sim_catalog_model_identities() if row["key"] == "qwen3-32b")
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
