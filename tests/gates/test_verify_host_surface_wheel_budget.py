# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression gates for P1-8: 4-machine verifier wheel ceiling matches 12 MiB / 45 MiB Layout S1 budget."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_SCRIPT = REPO_ROOT / "scripts" / "verify_host_surface.py"
BUILD_RELEASE_SCRIPT = REPO_ROOT / "scripts" / "release" / "build_release.py"


def _load_script_module(name: str, path: Path) -> ModuleType:
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_stored_zip_wheel(path: Path, payload_bytes: int) -> Path:
    """Create a real ZIP wheel whose compressed and unpacked sizes closely match `payload_bytes`."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("mindie_agent/__init__.py", "__version__ = '0.2.0'\n")
        zf.writestr("mindie_agent/payload.bin", b"\x00" * payload_bytes)
    return path


def _make_deflated_zip_wheel(path: Path, unpacked_bytes: int) -> Path:
    """Create a real highly-compressible ZIP wheel with small compressed size and large unpacked size."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mindie_agent/__init__.py", "__version__ = '0.2.0'\n")
        zf.writestr("mindie_agent/inflated.bin", b"\x00" * unpacked_bytes)
    return path


@pytest.mark.tier0
def test_verify_host_surface_matches_build_release_s1_wheel_budgets() -> None:
    """verify_host_surface.py wheel ceilings MUST match build_release.py (12 MiB compressed / 45 MiB unpacked)."""
    verify_mod = _load_script_module("verify_host_surface_p1_8", VERIFY_SCRIPT)
    build_mod = _load_script_module("build_release_p1_8", BUILD_RELEASE_SCRIPT)

    assert verify_mod.MAX_WHEEL_BYTES == 12 * 1024 * 1024
    assert verify_mod.MAX_WHEEL_BYTES == build_mod.MAX_WHEEL_BYTES
    assert verify_mod.MAX_WHEEL_UNPACKED_BYTES == 45 * 1024 * 1024
    assert verify_mod.MAX_WHEEL_UNPACKED_BYTES == build_mod.MAX_WHEEL_UNPACKED_BYTES


@pytest.mark.tier0
def test_verify_host_surface_accepts_8_7_mib_unified_wheel_and_rejects_over_12_mib(tmp_path: Path) -> None:
    """Real 8.7 MiB Layout S1 unified wheel passes _check_wheel_install; >=12 MiB is rejected before install."""
    verify_mod = _load_script_module("verify_host_surface_p1_8_size", VERIFY_SCRIPT)

    calls: list[list[str]] = []

    def _ok_runner(
        argv: list[str],
        *,
        env: dict[str, str],
        input_bytes: bytes | None = None,
        cwd: Path | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[bytes]:
        del env, input_bytes, cwd, timeout
        cmd = [str(x) for x in argv]
        calls.append(cmd)
        if "doctor" in cmd:
            return subprocess.CompletedProcess(cmd, 0, b'{"ok": true}\n', b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    # 1. Unified 8.7 MiB wheel (> stale 5 MiB cap, < 12 MiB S1 ceiling) MUST PASS.
    s1_wheel = _make_stored_zip_wheel(tmp_path / "mindie_agent-0.2.0-py3-none-any.whl", payload_bytes=8_700_000)
    assert 5 * 1024 * 1024 < s1_wheel.stat().st_size < 12 * 1024 * 1024

    root_ok = tmp_path / "run_ok"
    root_ok.mkdir()
    env_ok = verify_mod._build_isolated_env(root_ok)
    res_ok, _, _ = verify_mod._check_wheel_install(
        verify_mod.VerifyConfig(profile="mac", wheel=s1_wheel),
        root_ok,
        env_ok,
        _ok_runner,
    )
    assert res_ok.status == "pass", f"8.7 MiB wheel should pass 12 MiB gate, got: {res_ok}"
    assert "12 MiB" in res_ok.summary
    assert res_ok.details["max_bytes"] == 12 * 1024 * 1024
    assert res_ok.details["wheel_bytes"] == s1_wheel.stat().st_size
    assert res_ok.details["unpacked_bytes"] < 45 * 1024 * 1024
    assert len(calls) > 0

    # 2. Wheel exceeding 12 MiB compressed ceiling MUST FAIL before invoking venv/pip.
    calls.clear()
    oversized_wheel = _make_stored_zip_wheel(
        tmp_path / "mindie_agent-0.2.0-oversized.whl",
        payload_bytes=12 * 1024 * 1024 + 4096,
    )
    assert oversized_wheel.stat().st_size > 12 * 1024 * 1024

    root_bad = tmp_path / "run_bad"
    root_bad.mkdir()
    env_bad = verify_mod._build_isolated_env(root_bad)
    res_bad, _, _ = verify_mod._check_wheel_install(
        verify_mod.VerifyConfig(profile="mac", wheel=oversized_wheel),
        root_bad,
        env_bad,
        _ok_runner,
    )
    assert res_bad.status == "fail"
    assert "12 MiB" in res_bad.summary
    assert res_bad.details["wheel_bytes"] == oversized_wheel.stat().st_size
    assert res_bad.details["max_bytes"] == 12 * 1024 * 1024
    assert calls == [], "Oversized wheel must be rejected before venv/pip invocation"


@pytest.mark.tier0
def test_verify_host_surface_rejects_wheel_exceeding_45_mib_unpacked(tmp_path: Path) -> None:
    """Wheel <12 MiB compressed but >=45 MiB unpacked is rejected consistently with build_release.py."""
    verify_mod = _load_script_module("verify_host_surface_p1_8_unpacked", VERIFY_SCRIPT)
    calls: list[list[str]] = []

    def _never_called(
        argv: list[str],
        *,
        env: dict[str, str],
        input_bytes: bytes | None = None,
        cwd: Path | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[bytes]:
        del env, input_bytes, cwd, timeout
        calls.append([str(x) for x in argv])
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    inflated = _make_deflated_zip_wheel(
        tmp_path / "mindie_agent-0.2.0-inflated.whl",
        unpacked_bytes=45 * 1024 * 1024,
    )
    assert inflated.stat().st_size < 12 * 1024 * 1024

    root: Path = tmp_path / "run_inflated"
    root.mkdir()
    env: dict[str, Any] = verify_mod._build_isolated_env(root)
    res, _, _ = verify_mod._check_wheel_install(
        verify_mod.VerifyConfig(profile="mac", wheel=inflated),
        root,
        env,
        _never_called,
    )
    assert res.status == "fail"
    assert "45 MiB" in res.summary
    assert res.details["unpacked_bytes"] >= 45 * 1024 * 1024
    assert res.details["max_unpacked_bytes"] == 45 * 1024 * 1024
    assert calls == []
