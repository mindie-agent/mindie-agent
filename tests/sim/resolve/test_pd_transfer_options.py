# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""KV connector names and explicit PD transfer protocols at the deployment boundary."""

from __future__ import annotations

import json

import pytest
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import (
    _parse_pd_transfer_spec,
    read_case_contract,
    resolve_deployment,
)
from mindie_agent.sim.resolve.modes import DeploymentRole
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import from_launch

pytestmark = pytest.mark.tier1


@pytest.mark.parametrize(("connector", "role"), [
    ("AscendStoreConnector", DeploymentRole.COLOCATED),
    ("MultiConnector", DeploymentRole.PD_DECODE),
    ("MooncakeConnector", DeploymentRole.PD_DECODE),
    ("MooncakeConnectorV1", DeploymentRole.PD_DECODE),
    ("MooncakeConnectorV2", DeploymentRole.PD_DECODE),
    ("MooncakeConnectorStoreV1", DeploymentRole.COLOCATED),
    ("MooncakePullConnector", DeploymentRole.PD_DECODE),
    ("MooncakeLayerwiseConnector", DeploymentRole.PD_DECODE),
    ("OffloadingConnector", DeploymentRole.COLOCATED),
    ("AscendOffloadingConnector", DeploymentRole.COLOCATED),
    ("PreemptOffloadConnector", DeploymentRole.COLOCATED),
    ("PreemptOffloadConnectorV1", DeploymentRole.COLOCATED),
    ("UCMConnector", DeploymentRole.COLOCATED),
    ("UCMConnectorV1", DeploymentRole.COLOCATED),
    ("HiSparseConnector", DeploymentRole.COLOCATED),
    ("HiSparse", DeploymentRole.COLOCATED),
    ("LMCacheConnector", DeploymentRole.COLOCATED),
    ("LMCacheConnectorV1", DeploymentRole.COLOCATED),
])
def test_launch_connector_preserves_role_without_inferring_protocol(connector: str, role: DeploymentRole) -> None:
    config = json.dumps({"kv_connector": connector, "kv_role": "kv_consumer"})
    spec, _ = from_launch(
        ["vllm", "serve", "qwen3-8b", "--kv-transfer-config", config],
        hardware="Ascend910_9362", admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    assert scenario.serving.pd_kv_transfer == connector
    deployment = resolve_deployment(scenario)
    assert deployment.contract.deployment_mode == role.value
    transfer = deployment.contract.lowering_plan.scheduling.pd_kv_transfer.value
    assert transfer.protocol is None
    assert transfer == PdKvTransferSpec("blocking")
    request = StepRequest("decode", tokens=1, sequences=1, context=128)
    restored = read_case_contract(deployment.as_case(), request)
    assert restored.lowering_plan.scheduling.pd_kv_transfer.value == transfer


@pytest.mark.parametrize(("raw", "expected"), [
    ("v1:ubmem:ack", PdKvTransferSpec("blocking", protocol="v1", transport_path="ubmem", release_policy="ack")),
    (" V2 : RoCE : ACK ", PdKvTransferSpec("blocking", protocol="v2", transport_path="roce", release_policy="ack")),
    ("v1::delayed_free", PdKvTransferSpec("blocking", protocol="v1", release_policy="delayed_free")),
    ("MooncakeConnectorV2:roce:transfer_complete", PdKvTransferSpec("blocking", transport_path="roce")),
])
def test_explicit_transfer_fields(raw: str, expected: PdKvTransferSpec) -> None:
    assert _parse_pd_transfer_spec(raw, DeploymentRole.PD_DISAGGREGATED.value).value == expected


@pytest.mark.parametrize("raw", [
    "BogusConnector", "MooncakeConnectorV3", "v3", "v1:bogus:ack", "MultiConnector::bogus", "v2:roce:ack:extra",
])
def test_transfer_rejects_unknown_tokens(raw: str) -> None:
    with pytest.raises(ModelingError, match="^invalid_pd_transfer_options:"):
        _parse_pd_transfer_spec(raw, DeploymentRole.COLOCATED.value)


def test_connector_version_suffix_does_not_authorize_ack() -> None:
    with pytest.raises(ModelingError, match="^pd_transfer_release_policy_invalid:"):
        _parse_pd_transfer_spec("MooncakeConnectorV1:ubmem:ack", DeploymentRole.PD_DECODE.value)
