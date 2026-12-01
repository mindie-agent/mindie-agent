# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parameterized live patrol system suite covering S01..S20 across all 6 headless hosts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import ModuleType
from typing import Any

import pytest

from .conftest import HEADLESS_HOST_IDS, PatrolSettings, load_patrol_module, load_patrol_runner

_SYSTEM_CASES: tuple[str, ...] = tuple(f"S{idx:02d}" for idx in range(1, 21))
_GROUPS: tuple[str, ...] = HEADLESS_HOST_IDS
_DEFAULT_HOST_ONLY_SYSTEM_CASES: frozenset[str] = frozenset({"S03", "S05", "S06"})


def _extract_requires_npu(specs: Iterable[Any]) -> dict[str, bool]:
    resolved: dict[str, bool] = {}
    for item in specs:
        if isinstance(item, Mapping):
            case_id = item.get("id") or item.get("case_id")
            req_npu = item.get("requires_npu", True)
        else:
            case_id = getattr(item, "id", None) or getattr(item, "case_id", None)
            req_npu = getattr(item, "requires_npu", True)
        if isinstance(case_id, str) and case_id:
            resolved[case_id] = bool(req_npu)
    return resolved


def _build_system_case_params() -> tuple[Any, ...]:
    runner = load_patrol_runner()
    specs = getattr(runner, "SYSTEM_CASE_SPECS", None)
    if specs is None:
        try:
            specs = getattr(load_patrol_module("cases_system"), "SYSTEM_CASE_SPECS", ())
        except ImportError:
            specs = ()
    spec_map = _extract_requires_npu(specs)
    params: list[Any] = []
    for case_id in _SYSTEM_CASES:
        requires_npu = spec_map.get(case_id, case_id not in _DEFAULT_HOST_ONLY_SYSTEM_CASES)
        marks = (pytest.mark.live_npu,) if requires_npu else ()
        params.append(pytest.param(case_id, id=case_id, marks=marks))
    return tuple(params)


_SYSTEM_CASE_PARAMS: tuple[Any, ...] = _build_system_case_params()


def _assert_group_enabled(group: str, patrol_settings: PatrolSettings) -> None:
    if group not in patrol_settings.groups:
        pytest.skip(f"Host group {group!r} not enabled in MINDIE_PATROL_GROUPS={patrol_settings.groups}")


@pytest.mark.live_host
@pytest.mark.parametrize("group", _GROUPS)
@pytest.mark.parametrize("case_id", _SYSTEM_CASE_PARAMS)
def test_patrol_system_scenario(
    group: str,
    case_id: str,
    patrol_runner: ModuleType,
    patrol_settings: PatrolSettings,
    patrol_env: object,
) -> None:
    """Run autonomous end-to-end scenario S01..S20 across enabled headless host CLIs."""
    _assert_group_enabled(group, patrol_settings)
    ws = patrol_env.groups[group]  # type: ignore[attr-defined]
    assert ws.remote_hq_dir not in patrol_runner.FORBIDDEN_SHARED_QUEUE_DIRS
    result = patrol_runner.run_system_case(patrol_env, group, case_id)
    if result.status == "SKIPPED":
        pytest.skip(result.evidence_summary)
    assert result.status == "PASS", (
        f"{group}:{case_id} failed ({result.status}): {result.evidence_summary}"
    )
