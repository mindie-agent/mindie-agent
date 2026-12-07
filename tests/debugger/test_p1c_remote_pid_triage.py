# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C TRUE-RED regressions for Codex #28 remote `dbg triage --pid` wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mindie_agent.debugger.triage import (
    triage_ascend_plog,
    verify_triage_payload_contract,
)


@pytest.mark.tier0
def test_remote_triage_wires_pid_into_payload_and_decodes_proc_audit(tmp_path: Path) -> None:
    """Codex #28: remote triage forwards --pid, audits /proc/<pid> remotely, redacts & decodes ProcAuditSummary."""
    github_pat = "ghp_" + "1234567890abcdefghijklmnopqrstuvwx"

    proc_root = tmp_path / "proc"
    pdir = proc_root / "4321"
    pdir.mkdir(parents=True)
    (pdir / "environ").write_bytes(
        b"ASCEND_LAUNCH_BLOCKING=1\x00"
        b"HCCL_SOCKET_IFNAME=lo\x00"
        b"ASCEND_RT_VISIBLE_DEVICES=0,1\x00"
        b"ASCEND_CUSTOM_OPP_PATH=/opt/secret_token=" + github_pat.encode() + b"\x00"
    )
    (pdir / "maps").write_text(
        "7f0000-7f1000 r-xp 00000000 08:01 123 /usr/local/Ascend/ascend-toolkit/lib64/libascendcl.so\n"
        "7f2000-7f3000 r-xp 00000000 08:01 124 /usr/local/Ascend/ascend-toolkit/lib64/libhccl.so\n",
        encoding="utf-8",
    )

    log_file = tmp_path / "remote.log"
    log_file.write_text("2026-11-29 10:00:01.000 [ERROR] pid=4321 EA0000 NPU out of memory\n", encoding="utf-8")

    captured_payload: dict[str, Any] = {}

    def _exec_remote(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        captured_payload.update(payload)
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_triage>", "exec"), ns)
        return ns["run"](payload)

    report = triage_ascend_plog(
        target_spec=f"npu-a3:{log_file}",
        pid=4321,
        proc_root=proc_root,
        remote_runner=_exec_remote,
    )
    verify_triage_payload_contract(report)
    assert captured_payload["pid"] == 4321
    assert report.executed_remotely is True
    assert report.proc_audit is not None
    assert report.proc_audit.pid == 4321
    assert ("ASCEND_RT_VISIBLE_DEVICES", "0,1") in report.proc_audit.ascend_env
    assert len(report.proc_audit.env_drift_warnings) == 2
    assert any("libascendcl.so" in lib for lib in report.proc_audit.loaded_ascend_libs)
    assert any("libhccl.so" in lib for lib in report.proc_audit.loaded_ascend_libs)
    # Verify token redaction ran on remote proc_audit
    env_dict = dict(report.proc_audit.ascend_env)
    assert github_pat not in env_dict.get("ASCEND_CUSTOM_OPP_PATH", "")


@pytest.mark.tier0
def test_remote_triage_pid_missing_proc_degrades_honestly_and_rejects_invalid_pid(
    tmp_path: Path,
) -> None:
    """Missing remote /proc/<pid> records a drift warning without dropping plog findings; pid<=0 rejected."""
    log_file = tmp_path / "remote.log"
    log_file.write_text("2026-11-29 10:00:01.000 [ERROR] pid=999999 507015 AICORE_ERROR VEC\n", encoding="utf-8")

    def _exec_remote(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_triage>", "exec"), ns)
        return ns["run"](payload)

    with pytest.raises(ValueError):
        triage_ascend_plog(
            target_spec=f"npu-a3:{log_file}",
            pid=0,
            remote_runner=_exec_remote,
        )

    rep = triage_ascend_plog(
        target_spec=f"npu-a3:{log_file}",
        pid=999999,
        proc_root=tmp_path / "empty_proc",
        remote_runner=_exec_remote,
    )
    assert rep.status == "diagnosed"
    assert rep.proc_audit is not None
    assert rep.proc_audit.pid == 999999
    assert rep.proc_audit.env_drift_warnings


@pytest.mark.tier0
def test_rt_live_015_local_triage_missing_pid_returns_pid_not_found_non_reportable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RT-LIVE-015: `dbg triage --pid <exited>` returns PID_NOT_FOUND, submission=not_sent, reportable=False."""
    import json

    from mindie_agent.debugger import cli as dbg_cli

    log_file = tmp_path / "sample_acl_err.log"
    log_file.write_text("2026-11-29 10:00:01.000 [ERROR] EZ9999 Inner Error\n", encoding="utf-8")

    rc = dbg_cli.cmd_triage(["--file", str(log_file), "--pid", "999999999", "--json"])
    assert rc == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["is_error"] is True
    assert doc["error_code"] == "PID_NOT_FOUND"
    assert doc["submission"] == "not_sent"
    assert doc["effect_state"] == "not_applied"
    assert doc["reportable"] is False
