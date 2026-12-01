# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-1 TRUE-RED gate tests for scripts/ci/check_cross_platform_safety.py (6th CI AST gate)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_cross_platform_safety.py"


def _load_gate() -> ModuleType:
    assert GATE_SCRIPT.is_file(), f"Missing 6th CI AST gate: {GATE_SCRIPT}"
    spec = importlib.util.spec_from_file_location("check_cross_platform_safety", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier0
def test_cross_platform_safety_catches_top_level_posix_imports_and_allows_guards() -> None:
    """XP-01: Ban unguarded top-level POSIX-only imports; permit platform/ImportError guards & 3 remote payloads."""
    gate = _load_gate()

    for mod_name in ("fcntl", "termios", "pty", "pwd", "grp", "resource", "posix", "syslog"):
        hits = gate.scan_source(f"import {mod_name}\n", 'mindie_agent/foo/bar.py')
        assert hits, f"Expected XP-01 violation for unguarded `import {mod_name}`"
        hits_from = gate.scan_source(f"from {mod_name} import x\n", 'mindie_agent/foo/bar.py')
        assert hits_from, f"Expected XP-01 violation for unguarded `from {mod_name} import x`"

    # Guarded imports are allowed
    guarded_platform = (
        "import sys\n"
        "if sys.platform != 'win32':\n"
        "    import fcntl\n"
    )
    assert gate.scan_source(guarded_platform, 'mindie_agent/core/locks.py') == []

    guarded_try = (
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
    )
    assert gate.scan_source(guarded_try, 'mindie_agent/foo/bar.py') == []

    # Standalone remote Linux scripts are explicitly exempt
    for remote_script in (
        'mindie_agent/remote/rpc_worker.py',
        'mindie_agent/remote/subreaper_daemon.py',
        'mindie_agent/coord/host_queue_remote.py',
    ):
        assert gate.scan_source("import fcntl\nimport pty\nimport termios\nimport grp\n", remote_script) == []


@pytest.mark.tier0
def test_cross_platform_safety_catches_import_time_posix_os_and_signal_attrs() -> None:
    """XP-02: Ban import-time os.setsid/os.getuid/signal.SIGKILL defaults & top-level evals; allow getattr."""
    gate = _load_gate()

    bad_default_setsid = (
        "import os\n"
        "def make_hook(setsid_fn=os.setsid):\n"
        "    return setsid_fn\n"
    )
    assert gate.scan_source(bad_default_setsid, 'mindie_agent/core/process.py')

    bad_top_sigkill = (
        "import signal, sys\n"
        "_SIG = signal.SIGKILL if sys.platform == 'linux' else None\n"
    )
    assert gate.scan_source(bad_top_sigkill, 'mindie_agent/core/process.py')

    bad_top_getuid = (
        "import os\n"
        "UID = os.getuid()\n"
    )
    assert gate.scan_source(bad_top_getuid, 'mindie_agent/remote/ssh_pool.py')

    # Safe lazy getattr / platform-guarded body is allowed
    safe_code = (
        "import os, signal, sys\n"
        "_SIG = getattr(signal, 'SIGKILL', None) if sys.platform == 'linux' else None\n"
        "def make_hook(setsid_fn=None):\n"
        "    fn = setsid_fn or getattr(os, 'setsid', None)\n"
        "    return fn\n"
    )
    assert gate.scan_source(safe_code, 'mindie_agent/core/process.py') == []


@pytest.mark.tier0
@pytest.mark.case_timeout(120)
def test_cross_platform_safety_production_package_zero_violations() -> None:
    """Check cross-platform import safety across all production modules."""
    violations = _load_gate().check_repo(REPO_ROOT)
    assert violations == [], "Cross-platform safety violations:\n" + "\n".join(violations)
