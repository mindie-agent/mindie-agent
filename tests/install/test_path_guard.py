# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for CLI PATH shadow guard, idempotent shell-RC wiring, doctor check, and remote drift warning."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.api import ContainerProvisionSpec, MachineRecord
from mindie_agent.coord.container_provision import (
    PROVISION_SCRIPT_MAX_BYTES,
    _local_mindie_fingerprint,
    build_provision_script,
    provision_container,
)
from mindie_agent.core.platform import PlatformKind
from mindie_agent.install.doctor import run_doctor_checks
from mindie_agent.install.path_guard import (
    SHELL_RC_END_MARKER,
    SHELL_RC_START_MARKER,
    clean_shadowed_cli_installs,
    detect_cli_path_shadows,
    ensure_managed_bin_in_shell_rc,
    remove_managed_bin_from_shell_rc,
)
from mindie_agent.install.shim import write_shim_and_wrapper


def _make_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bit & shell RC semantics")
def test_detect_cli_path_shadows_catches_pyenv_and_pip_and_clears_when_managed_first(tmp_path: Path) -> None:
    data_home = tmp_path / ".local" / "share" / "mindie-agent"
    managed_bin = data_home / "bin"
    _make_executable(managed_bin / "mindie", "#!/bin/sh\necho managed\n")
    _make_executable(managed_bin / "mindie-agent", "#!/bin/sh\necho managed\n")

    pyenv_shims = tmp_path / ".pyenv" / "shims"
    _make_executable(pyenv_shims / "mindie-agent", "#!/bin/sh\necho pyenv\n")
    venv_bin = tmp_path / "venv" / "bin"
    _make_executable(venv_bin / "mindie", f"#!{sys.executable}\nprint('old')\n")

    shadowed_path = os.pathsep.join([str(pyenv_shims), str(venv_bin), str(managed_bin)])
    audit = detect_cli_path_shadows(
        data_home,
        platform_kind=PlatformKind.DARWIN,
        current_path=shadowed_path,
        probe_login_shell=False,
    )
    by_cmd = {item.command: item for item in audit.shadows}
    assert set(by_cmd) == {"mindie", "mindie-agent"}
    assert by_cmd["mindie-agent"].kind == "pyenv_shim"
    assert by_cmd["mindie"].kind == "pip_env"
    assert by_cmd["mindie"].python_executable == Path(sys.executable)
    assert audit.managed_on_current_path is True

    # When managed bin precedes shims/venv, zero shadows are reported.
    clean_path = os.pathsep.join([str(managed_bin), str(pyenv_shims), str(venv_bin)])
    clean_audit = detect_cli_path_shadows(
        data_home,
        platform_kind=PlatformKind.DARWIN,
        current_path=clean_path,
        probe_login_shell=False,
    )
    assert clean_audit.shadows == ()
    assert clean_audit.managed_on_current_path is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell RC semantics")
def test_ensure_and_remove_managed_bin_in_shell_rc_idempotent_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("SHELL", "/bin/zsh")

    zshrc = fake_home / ".zshrc"
    original_rc = (
        '. "$HOME/.local/bin/env"\n'
        'export PYENV_ROOT="$HOME/.pyenv"\n'
        'eval "$(pyenv init - zsh)"\n'
    )
    zshrc.write_text(original_rc, encoding="utf-8")

    # 1. Custom data_home outside home_dir MUST NOT touch ~/.zshrc.
    outside_data = tmp_path / "outside_data"
    skipped = ensure_managed_bin_in_shell_rc(
        outside_data,
        platform_kind=PlatformKind.DARWIN,
        home_dir=fake_home,
    )
    assert skipped.skipped_reason == "data_home_outside_home"
    assert skipped.updated_files == ()
    assert zshrc.read_text(encoding="utf-8") == original_rc

    # 2. Default data_home under home_dir appends block at the END (after pyenv init).
    managed_data = fake_home / ".local" / "share" / "mindie-agent"
    first = ensure_managed_bin_in_shell_rc(
        managed_data,
        platform_kind=PlatformKind.DARWIN,
        home_dir=fake_home,
    )
    assert first.updated_files == (zshrc,)
    text_after = zshrc.read_text(encoding="utf-8")
    assert SHELL_RC_START_MARKER in text_after
    assert SHELL_RC_END_MARKER in text_after
    assert 'export PATH="$HOME/.local/share/mindie-agent/bin:$PATH"' in text_after
    assert text_after.index("pyenv init") < text_after.index(SHELL_RC_START_MARKER)

    # 3. Second call is strictly idempotent.
    second = ensure_managed_bin_in_shell_rc(
        managed_data,
        platform_kind=PlatformKind.DARWIN,
        home_dir=fake_home,
    )
    assert second.updated_files == ()
    assert zshrc.read_text(encoding="utf-8") == text_after

    # 4. Removal strips ONLY the managed block and restores original user content.
    removed_files, errors = remove_managed_bin_from_shell_rc(
        managed_data,
        platform_kind=PlatformKind.DARWIN,
        home_dir=fake_home,
    )
    assert removed_files == (zshrc,)
    assert errors == ()
    assert zshrc.read_text(encoding="utf-8") == original_rc


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable semantics")
def test_clean_shadowed_cli_installs_skips_non_python_binaries(tmp_path: Path) -> None:
    data_home = tmp_path / "data"
    managed_bin = data_home / "bin"
    _make_executable(managed_bin / "mindie-agent", "#!/bin/sh\necho managed\n")
    other_bin = tmp_path / "other" / "bin"
    _make_executable(other_bin / "mindie-agent", "#!/bin/sh\necho custom\n")

    audit = detect_cli_path_shadows(
        data_home,
        platform_kind=PlatformKind.LINUX,
        current_path=os.pathsep.join([str(other_bin), str(managed_bin)]),
        probe_login_shell=False,
    )
    res = clean_shadowed_cli_installs(audit, dry_run=True)
    assert res.cleaned_entries == ()
    assert len(res.skipped_entries) == 1
    assert res.errors == ()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable semantics")
def test_doctor_reports_cli_path_shadow_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"
    diag_root = tmp_path / "diag"
    slot_py = data_home / "runtime" / "runtimes" / "slot-1" / ".venv" / "bin" / "python"
    _make_executable(slot_py, f"#!{sys.executable}\n")
    ptrs = data_home / "runtime" / "pointers.json"
    ptrs.parent.mkdir(parents=True, exist_ok=True)
    ptrs.write_text(
        json.dumps(
            {
                "schema": "mindie-runtime-pointers/1",
                "current": "slot-1",
                "previous": None,
                "channel_revision": 1,
                "updated_at": "2026-12-17T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    write_shim_and_wrapper(
        data_home=data_home,
        signed_python=Path(sys.executable),
        platform_kind=PlatformKind.LINUX,
        config_home=cfg_home,
    )

    rogue_bin = tmp_path / "rogue" / "bin"
    _make_executable(rogue_bin / "mindie-agent", f"#!{sys.executable}\n")
    monkeypatch.setenv("PATH", os.pathsep.join([str(rogue_bin), str(data_home / "bin")]))
    monkeypatch.setenv("SHELL", "/bin/sh")

    report = run_doctor_checks(
        data_home=data_home,
        config_home=cfg_home,
        diagnostics_root=diag_root,
        host_installers=(),
        probe_remote_ssh=False,
        platform_kind=PlatformKind.LINUX,
    )
    shadow_items = [c for c in report.checks if c.name == "cli_path_shadow"]
    assert len(shadow_items) == 1
    assert shadow_items[0].status == "warn"
    assert shadow_items[0].error_code == "CLI_PATH_SHADOWED"
    assert str(rogue_bin / "mindie-agent") in shadow_items[0].details


def test_container_provision_warns_on_missing_or_stale_remote_opt_mindie_agent(tmp_path: Path) -> None:
    spec = ContainerProvisionSpec(
        host_alias="a5-dev",
        image="quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5",
        name="drift-test",
        bind=False,
    )
    script = build_provision_script(
        spec,
        resolved_image=spec.image,
        owner="tester",
        machine_type="ascend950",
        container_name="drift-test",
    )
    assert len(script.encode("utf-8")) < PROVISION_SCRIPT_MAX_BYTES
    assert "REMOTE_MINDIE_STATUS" in script
    assert "remote_mindie_status" in script

    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir(parents=True, exist_ok=True)
    (cfg_home / "machines.json").write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "machines": {
                    "a5-dev": {
                        "ssh_host": "192.0.2.10",
                        "ssh_user": "root",
                        "ssh_port": 22,
                        "machine_type": "ascend950",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cid = "a" * 64
    local_digest = _local_mindie_fingerprint()

    def _run_with_status(status: str, digest: str) -> Any:
        def _fake_runner(_rec: MachineRecord, cmd: str, _timeout: float, _tok: Any) -> tuple[int, str, str]:
            if "Fast Reuse Probe" in cmd:
                return 0, "STATUS=UNUSABLE_MISSING\n", ""
            payload = {
                "success": True,
                "container_id": cid,
                "container_name": "drift-test",
                "python_path": "/usr/bin/python3",
                "smoke_verified": True,
                "ssh_port": None,
                "ccache_dir": "/var/cache/mindie-ccache",
                "compile_cache_root": "/var/cache/mindie-compile",
                "pip_constraint_file": "/etc/mindie-pip-constraints.txt",
                "remote_mindie_status": status,
                "remote_mindie_digest": digest,
            }
            return 0, "__MINDIE_JSON__=" + json.dumps(payload) + "\n", ""

        return provision_container(
            spec,
            runner=_fake_runner,
            config_home=cfg_home,
        )

    matched_rcpt = _run_with_status("matched", local_digest)
    assert matched_rcpt.receipt_warning is None

    missing_rcpt = _run_with_status("missing", "")
    assert missing_rcpt.receipt_warning is not None
    assert "/opt/mindie-agent is missing" in missing_rcpt.receipt_warning

    stale_rcpt = _run_with_status("stale", "000000000000")
    assert stale_rcpt.receipt_warning is not None
    assert "differs from coordinator" in stale_rcpt.receipt_warning
