# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise engine resource guards and static launch ingress."""

from pathlib import Path

import pytest
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.integrations.api import IntegrationTarget
from mindie_agent.integrations.context import (
    default_hccl_expansion_mode,
    guard_resource_write,
    parse_launch_script,
    placement_target,
)

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    "resource",
    (
        "sim/_data", "sim/data", "sim/model_configs", "sim/backends/profiles",
        "profiler/_data", "profiler/data", "profiler/knowledge",
    ),
)
def test_resource_destination_rejected(tmp_path: Path, resource: str) -> None:
    destination = tmp_path / "mindie_agent" / resource / "overlay.json"
    with pytest.raises(InputPayloadError) as rejected:
        guard_resource_write(destination)
    assert rejected.value.error_code == "READ_ONLY_RESOURCE"
    assert str(destination.resolve()) in str(rejected.value)
    assert guard_resource_write(tmp_path / resource / "overlay.json") == (
        tmp_path / resource / "overlay.json"
    ).resolve()


@pytest.mark.tier1
def test_resource_destination_rejected_through_symlink(tmp_path: Path) -> None:
    resources = tmp_path / "mindie_agent" / "profiler" / "data"
    resources.mkdir(parents=True)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(resources, target_is_directory=True)
    except TimeoutError:
        raise
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows requires symlink permission for this case")
    with pytest.raises(InputPayloadError) as rejected:
        guard_resource_write(alias / "overlay.json")
    assert rejected.value.error_code == "READ_ONLY_RESOURCE"
    assert str(resources / "overlay.json") in str(rejected.value)


def test_placement_target_normalizes_host_and_force_local() -> None:
    assert placement_target(" asc-a3 ", force_local=False, tier="T2") == IntegrationTarget(
        host="asc-a3", tier="T2"
    )
    assert placement_target("auto", force_local=True, tier="T1") == IntegrationTarget(
        host="local", tier="T1"
    )


@pytest.mark.parametrize(("host", "force_local"), [("  ", False), ("asc-a3", True)])
def test_placement_target_rejects_invalid_flags(host: str, force_local: bool) -> None:
    with pytest.raises(InputPayloadError) as rejected:
        placement_target(host, force_local=force_local, tier="T1")
    assert rejected.value.error_code == "INVALID_ARGUMENTS"


def test_launch_script_expands_shell_values_and_preserves_runtime_settings() -> None:
    ingress = parse_launch_script(
        "TP=2\n"
        "export HCCL_OP_EXPANSION_MODE=CCU_SCHED\n"
        'vllm serve qwen3-32b -tp "$TP" --max-model-len 4096\n'
    )
    assert ingress.model_ref == "qwen3-32b"
    assert ingress.parallel.tp == 2
    assert dict(ingress.runtime_limits)["max_model_len"] == 4096
    env = dict(dict(ingress.raw_stack_flags)["env_vars"])
    assert env["HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"


@pytest.mark.parametrize(("arch", "mode"), [("A3", "AIV"), ("A5", "CCU_SCHED")])
def test_default_hccl_expansion_mode_matches_hardware_family(arch: str, mode: str) -> None:
    assert default_hccl_expansion_mode(arch) == mode
