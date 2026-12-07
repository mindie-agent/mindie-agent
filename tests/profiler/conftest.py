# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""pytest isolation for the standalone profiler test suite.

[Role] Isolate HOME/data/config roots and reclaim every test temp workspace.
[Invariants] Tests never inherit developer contribution or GitHub credentials.
[Timeouts & Locks] No locks, timers, sleeps, or background services.
[Side-Effect Policy] Monkeypatches process environment and owns temp cleanup.
"""
import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
for _entry in (_TESTS_DIR, _REPO_ROOT):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from temp_workspaces import (  # noqa: E402 - resolved via the tests path entry.
    make_temp_workspace,
    release_all_temp_workspaces,
    release_temp_workspace,
)


@pytest.fixture(scope="session")
def _session_sim_cache_home(tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    if "PYTEST_XDIST_WORKER" in os.environ:
        base = base.parent
    return str(base / "mindie-sim-cache")


@pytest.fixture(autouse=True)
def _temp_workspace_reaper():
    """Drain registered workspaces even when a test fails before its finally."""

    try:
        yield
    finally:
        release_all_temp_workspaces()


def _short_root_base(tmp_path: Path) -> str:
    env_tmp = os.environ.get("TMPDIR", "").strip()
    if env_tmp and env_tmp.isascii() and len(env_tmp.encode("utf-8")) <= 32:
        Path(env_tmp).mkdir(parents=True, exist_ok=True)
        return env_tmp
    if os.name == "nt" and tmp_path.anchor:
        win_tmp = Path(tmp_path.anchor) / "tmp"
        win_tmp.mkdir(parents=True, exist_ok=True)
        return str(win_tmp)
    Path("/tmp").mkdir(parents=True, exist_ok=True)
    return "/tmp"


@pytest.fixture(autouse=True)
def isolated_runtime(request, tmp_path, monkeypatch, _session_sim_cache_home):
    # Tests must not use a developer's real contribution or GitHub settings.
    # Setting (rather than deleting) also restores env changes made directly by
    # runner-under-test code, even when the original variable did not exist.
    for key in ('GH_TOKEN', 'GITHUB_TOKEN', 'MINDIE_COMMUNITY_POLICY'):
        monkeypatch.setenv(key, '')
    # CPU-only unit tests must not inherit the farm container's empty
    # ASCEND_RT_VISIBLE_DEVICES="" quarantine mask (which validate_capture_mask
    # treats as zero physical dies); live_npu tests keep their real die mask.
    if request.node.get_closest_marker('live_npu') is None:
        monkeypatch.delenv('ASCEND_RT_VISIBLE_DEVICES', raising=False)
    root = tmp_path.resolve()
    for key, name in (
        ('HOME', 'home'),
        ('USERPROFILE', 'home'),
        ('XDG_CONFIG_HOME', 'xdg-config'),
        ('XDG_CACHE_HOME', 'xdg-cache'),
        ('XDG_STATE_HOME', 'xdg-state'),
        ('LOCALAPPDATA', 'local-app-data'),
        ('MINDIE_CONFIG_HOME', 'mindie-config'),
        ('MINDIE_DATA_HOME', 'mindie-data'),
    ):
        monkeypatch.setenv(key, str(root / name))
    if not os.environ.get('MINDIE_CACHE_HOME'):
        monkeypatch.setenv('MINDIE_CACHE_HOME', _session_sim_cache_home)
    monkeypatch.setenv('MINDIE_DIAGNOSTICS_ROOT', str(root / 'isolated-diagnostics'))
    monkeypatch.setenv('MINDIE_DIAGNOSTICS_CONFIG', str(root / 'reporting.json'))
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(root / 'torchinductor-cache'))
    monkeypatch.setenv('TRITON_CACHE_DIR', str(root / 'triton-cache'))
    short_root = make_temp_workspace('mpr_', base=_short_root_base(tmp_path))
    monkeypatch.setenv('MINDIE_REPRO_SHORT_ROOT', str(short_root))
    try:
        yield
    finally:
        release_temp_workspace(short_root)
