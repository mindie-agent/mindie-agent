# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parameterized live patrol minimal suite covering M01..M30 across all 6 headless hosts."""

from __future__ import annotations

from types import ModuleType

import pytest

from .conftest import HEADLESS_HOST_IDS, PatrolSettings

_HOST_ONLY_CASES: tuple[str, ...] = (
    "M01",
    "M02",
    "M03",
    "M12",
    "M14",
    "M15",
    "M16",
    "M17",
    "M18",
    "M19",
    "M20",
    "M21",
    "M24",
    "M25",
    "M27",
    "M28",
    "M29",
)
_NPU_CASES: tuple[str, ...] = (
    "M04",
    "M05",
    "M06",
    "M07",
    "M08",
    "M09",
    "M10",
    "M11",
    "M13",
    "M22",
    "M23",
    "M26",
    "M30",
)
_GROUPS: tuple[str, ...] = HEADLESS_HOST_IDS


def _assert_group_enabled(group: str, patrol_settings: PatrolSettings) -> None:
    if group not in patrol_settings.groups:
        pytest.skip(f"Host group {group!r} not enabled in MINDIE_PATROL_GROUPS={patrol_settings.groups}")


@pytest.mark.live_host
@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("case_id", _HOST_ONLY_CASES)
def test_patrol_minimal_host(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """Verify atomic host/local minimal cases (17 cases in M01..M29) against isolated wheel venv."""
    _assert_group_enabled(group, patrol_settings)
    result = patrol_runner.run_minimal_case(
        patrol_env,
        group,
        case_id,
        secondary_probe_host=patrol_settings.secondary_probe_host,
    )
    if result.status == "SKIPPED":
        pytest.skip(result.evidence_summary)
    assert result.status == "PASS", (
        f"{group}:{case_id} failed ({result.status}): {result.evidence_summary}"
    )


@pytest.mark.live_host
@pytest.mark.live_npu
@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("case_id", _NPU_CASES)
def test_patrol_minimal_npu(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """Verify atomic remote/Ascend minimal cases (13 cases in M04..M30) with strict sandbox guards.

    Invariants enforced:
    - HostQueue cases use isolated `host_state_dir` under `/tmp/mindie-qa-*`, NEVER `/tmp/mindie-hostqueue`.
    - M07 verifies unconfirmed `npu_reset`/`mkfs` rejection and NEVER passes `confirm=True`.
    """
    _assert_group_enabled(group, patrol_settings)
    ws = patrol_env.groups[group]  # type: ignore[attr-defined]
    assert ws.remote_hq_dir not in patrol_runner.FORBIDDEN_SHARED_QUEUE_DIRS
    result = patrol_runner.run_minimal_case(
        patrol_env,
        group,
        case_id,
        secondary_probe_host=patrol_settings.secondary_probe_host,
    )
    if result.status == "SKIPPED":
        pytest.skip(result.evidence_summary)
    assert result.status == "PASS", (
        f"{group}:{case_id} failed ({result.status}): {result.evidence_summary}"
    )
