# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify per-case pytest timeout enforcement and tiered default budgets."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.conftest import _HOST_CONFIG_ENV_KEYS


def test_case_timeout_enforces_perf_regression_fail_fast(tmp_path: Path) -> None:
    """Resolve named and positional budgets and exercise signal-based enforcement where available."""
    repo_root = Path(__file__).resolve().parents[2]
    sample = tmp_path / "test_slow_regression_probe.py"
    atomic_write_text(
        sample,
        "import os\n"
        "import time\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from tests.conftest import _HOST_CONFIG_ENV_KEYS, resolve_case_timeout_seconds\n\n"
        "@pytest.mark.case_timeout(seconds=0.5)\n"
        "def test_fast_passes(request, isolate_host_environment):\n"
        "    assert resolve_case_timeout_seconds(request.node) == 0.5\n"
        "    for name in ('HOME', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TMPDIR', 'UV_CACHE_DIR'):\n"
        "        assert Path(os.environ[name]).is_relative_to(isolate_host_environment)\n"
        "    assert not _HOST_CONFIG_ENV_KEYS.intersection(os.environ)\n"
        "    for name in ('MINDIE_OFFLINE', 'REMOTE_DEV_STATE_DIR', 'XDG_STATE_HOME'):\n"
        "        assert name not in os.environ\n\n"
        "@pytest.mark.case_timeout(0.15)\n"
        "def test_slow_triggers_timeout(request):\n"
        "    assert resolve_case_timeout_seconds(request.node) == 0.15\n"
        "    time.sleep(2.0)\n",
    )
    started = time.monotonic()
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "-c",
                str(repo_root / "pyproject.toml"),
                "-o",
                "addopts=-ra --strict-markers",
                "--basetemp",
                str(tmp_path / "nested_bt"),
                "-p",
                "tests.conftest",
                str(sample),
            ),
            cwd=repo_root,
            deadline=Deadline.from_timeout(15),
            env_overrides=(
                *((key, str(tmp_path / key.lower())) for key in sorted(_HOST_CONFIG_ENV_KEYS)),
                ("MINDIE_OFFLINE", "1"),
                ("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote")),
                ("XDG_STATE_HOME", str(tmp_path / "xdg-state")),
            ),
        )
    )
    elapsed = time.monotonic() - started
    combined = (proc.stdout + b"\n" + proc.stderr).decode("utf-8", errors="replace")
    if sys.platform == "win32":
        assert proc.exit_code == 0, combined
        assert "2 passed" in combined, combined
    else:
        assert proc.exit_code == 1, combined
        assert "1 failed, 1 passed" in combined, combined
        assert "PERF_TIMEOUT_REGRESSION" in combined, combined
        assert elapsed < 4.0, f"Timeout guard did not fail fast: elapsed={elapsed:.2f}s"
