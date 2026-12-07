# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C TRUE-RED regressions for Codex #29 diagnostics remediation, dead doctor CLI removal, and prefix."""

from __future__ import annotations

from pathlib import Path

import pytest
from mindie_agent import diagnostics
from mindie_agent.diagnostics import bundle_doctor, ring
from mindie_agent.diagnostics import cli as diag_cli


@pytest.mark.tier1
def test_bundle_doctor_remediation_uses_remote_flag_and_dead_doctor_cli_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex #29: remediation recommends `--remote <alias>` (never `--probe-remote`) and dead CLI deleted."""
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))
    monkeypatch.setenv("PATH", "")

    report = bundle_doctor.run_doctor(probe_remote=True)
    rem_check = next(c for c in report.checks if c.section == "remote_npu")
    assert rem_check.remediation is not None
    assert "--remote <alias>" in rem_check.remediation
    assert "--probe-remote" not in rem_check.remediation

    assert not hasattr(diag_cli, "run_doctor_cli")
    assert not hasattr(diag_cli, "register_doctor_subparser")
    assert "run_doctor_cli" not in diagnostics.__all__
    assert "register_doctor_subparser" not in diagnostics.__all__


@pytest.mark.tier0
def test_ring_warn_once_uses_unified_prefix(capsys: pytest.CaptureFixture[str]) -> None:
    """Ring warning prefix uses unified `mindie-agent diag:` rather than legacy `mindie-diagnostics:`."""
    ring._WARNED_KEYS.discard("p1c_prefix_test")
    ring._warn_once("p1c_prefix_test", "sample warning")
    ring._warn_once("p1c_prefix_test", "sample warning")
    text = capsys.readouterr().err
    assert text.count("sample warning") == 1
    assert "mindie-agent diag: sample warning" in text
    assert "mindie-diagnostics:" not in text
