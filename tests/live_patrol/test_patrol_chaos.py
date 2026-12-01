# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parameterized live patrol chaos suite covering C01..C08 across all 6 headless hosts."""

from __future__ import annotations

from types import ModuleType

import pytest

from .conftest import HEADLESS_HOST_IDS, PatrolSettings

_HOST_ONLY_CASES: tuple[str, ...] = ("C02", "C03", "C05", "C06", "C07")
_NPU_CASES: tuple[str, ...] = ("C01", "C04", "C08")
_CHAOS_CASES: tuple[str, ...] = ("C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08")
_GROUPS: tuple[str, ...] = HEADLESS_HOST_IDS


def _assert_group_enabled(group: str, patrol_settings: PatrolSettings) -> None:
    if group not in patrol_settings.groups:
        pytest.skip(f"Host group {group!r} not enabled in MINDIE_PATROL_GROUPS={patrol_settings.groups}")


def _run_chaos_assertion(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    _assert_group_enabled(group, patrol_settings)
    ws = patrol_env.groups[group]  # type: ignore[attr-defined]
    assert ws.remote_hq_dir not in patrol_runner.FORBIDDEN_SHARED_QUEUE_DIRS
    result = patrol_runner.run_chaos_case(patrol_env, group, case_id)
    if result.status == "SKIPPED":
        pytest.skip(result.evidence_summary)
    assert result.status == "PASS", (
        f"{group}:{case_id} failed ({result.status}): {result.evidence_summary}"
    )


@pytest.mark.live_host
@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("case_id", _HOST_ONLY_CASES)
def test_patrol_chaos_host(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """Verify host-side fault injection & recovery chaos cases (C02, C03, C05, C06, C07)."""
    _run_chaos_assertion(group, case_id, patrol_runner, patrol_settings, patrol_env)


@pytest.mark.live_host
@pytest.mark.live_npu
@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("case_id", _NPU_CASES)
def test_patrol_chaos_npu(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """Verify remote/Ascend fault injection & recovery chaos cases (C01, C04, C08)."""
    _run_chaos_assertion(group, case_id, patrol_runner, patrol_settings, patrol_env)
