# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit tests for RT-P2-023 (triage error code extraction/propagation) and RT-P2-013 (cmd_triage ring capture)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.debugger.cli import _format_triage_text
from mindie_agent.debugger.triage import (
    _decode_remote_triage_report,
    build_remote_triage_script,
    triage_ascend_plog,
)
from tests.debugger import run_remote_script


@pytest.mark.tier0
def test_triage_extracts_507015_across_multiline_and_wrapper_codes() -> None:
    """Real CANN/RTS code 507015 surfaces even when earlier line lacks code or generic EH9999 precedes it."""
    multiline = (
        "2026-04-01 12:00:00.000 [ERROR] [rank_id: 2] ReportExceptProc:Task exception! [aicore exception]\n"
        "2026-04-01 12:00:00.001 [ERROR] [rank_id: 2] EH9999: Inner Error! rtStreamSynchronize retCode=507015\n"
    )
    report = triage_ascend_plog(text=multiline)
    assert report.status == "diagnosed"
    assert report.root_cause_category == "aicore_exception"
    assert report.root_cause_code == "507015"
    assert report.root_cause_rank == 2
    rendered = _format_triage_text(report)
    assert "code=507015" in rendered
    assert "code=None" not in rendered

    # Lowercase CANN code & underscore-delimited RTS code both extract cleanly without false positives.
    rep_lower = triage_ascend_plog(text="2026-04-01 12:00:00 [ERROR] ea0000 NPU out of memory\n")
    assert rep_lower.root_cause_code == "EA0000"

    rep_under = triage_ascend_plog(text="2026-04-01 12:00:00 [ERROR] err_507015 aicore exception\n")
    assert rep_under.root_cause_code == "507015"

    # Generic wrapper alone still surfaces when no specific code exists.
    rep_generic = triage_ascend_plog(text="2026-04-01 12:00:00 [ERROR] EZ9999 Inner Error\n")
    assert rep_generic.root_cause_code == "EZ9999"


@pytest.mark.tier1
def test_remote_triage_script_matches_local_root_cause_code_resolution(tmp_path: Path) -> None:
    """Remote stdlib triage script resolves 507015 identically to local triage on multiline plogs."""
    log_path = tmp_path / "plog-rank1.log"
    log_path.write_text(
        "2026-04-01 12:00:00.000 [ERROR] [rank_id: 1] AICORE_ERROR detected\n"
        "2026-04-01 12:00:00.002 [ERROR] [rank_id: 1] EZ9999: Inner Error! retCode=507015\n",
        encoding="utf-8",
    )
    local_rep = triage_ascend_plog(files=[str(log_path)])
    assert local_rep.root_cause_code == "507015"

    script = build_remote_triage_script()
    proc = run_remote_script(script, {"files": [str(log_path)]})
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
    raw_remote = json.loads(proc.stdout)
    assert raw_remote["root_cause_code"] == "507015"
    decoded = _decode_remote_triage_report(raw_remote, include_guide=False)
    assert decoded.root_cause_code == "507015"


@pytest.mark.tier1
@pytest.mark.parametrize("unwritable", [False, True])
def test_cmd_triage_records_diagnostics_and_handles_unwritable_dir(
    tmp_path: Path, unwritable: bool
) -> None:
    diag_root = tmp_path / "diagnostics"
    diag_root.mkdir()
    if unwritable:
        diag_root.chmod(0o555)
    try:
        if unwritable and os.access(diag_root, os.W_OK):
            pytest.skip("requires a filesystem and user that enforce directory write permissions")
        proc = run_owned(ProcessSpec(
            argv=(
                sys.executable, "-m", "mindie_agent", "dbg", "triage", "--text",
                "2026-04-01 12:00:00 [ERROR] 507015 AICORE_ERROR", "--json",
            ),
            cwd=Path(__file__).resolve().parents[2],
            deadline=Deadline.from_timeout(20),
            env_overrides=(("MINDIE_DIAGNOSTICS_ROOT", str(diag_root)),),
        ))
        assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
        doc = json.loads(proc.stdout)
        assert doc["payload"]["root_cause_code"] == "507015"
        assert doc["receipt_unconfirmed"] is unwritable
        event_path = diag_root / "logs" / "debugger" / "slot-0.jsonl"
        if unwritable:
            assert "diagnostics ring" in doc["receipt_warning"].lower()
            assert "diagnostics_incident_id" not in doc["payload"]
            assert not event_path.exists()
        else:
            incident_id = doc["payload"]["diagnostics_incident_id"]
            events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
            (event,) = [event for event in events if event["incident_id"] == incident_id]
            assert event["operation"] == "dbg.triage"
            assert event["classification"]["reason_code"] == "507015"
            assert event["classification"]["reportable"] is False
    finally:
        if unwritable:
            diag_root.chmod(0o755)
