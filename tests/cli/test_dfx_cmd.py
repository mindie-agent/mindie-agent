# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Exercise the DFX command handler with real progress artifacts.
[Invariants] Status renders the selected run and reports invalid inputs using CLI exit codes.
[Timeouts & Locks] Progress writers stop before reads. Timeout propagation is tested without waiting.
[Side-Effect Policy] Fixture artifacts stay in pytest's temporary directory. Status reads leave them intact.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

import pytest
from mindie_agent.cli import dfx_cmd
from mindie_agent.core import dfx_progress
from mindie_agent.core.dfx_progress import ProgressTracker
from mindie_agent.core.outcome import ExitCode

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("argv", "help_entry"),
    [(["--help"], "status"), (["status", "--help"], "--tail")],
)
def test_dfx_help(argv: list[str], help_entry: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        dfx_cmd.run(argv)
    assert caught.value.code == ExitCode.OK
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("usage: mindie dfx")
    assert help_entry in captured.out


@pytest.mark.parametrize(
    ("source", "tail"), [("file", 2), ("progress-dir", 2), ("output-dir", 2), ("env", 2), ("cwd", 0)],
)
def test_dfx_status_json_path_resolution_and_tail(
    source: str, tail: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "output"
    progress_dir = output / ".mindie_dfx"
    status_path = progress_dir / "status.json"
    with ProgressTracker(
        "profiler", "analyze", dfx_dir=progress_dir, heartbeat_interval_s=60, stall_threshold_s=30,
    ) as progress:
        progress.stage("summarize", items_total=2)
        progress.advance(item="kernel-1")
        progress.advance(item="kernel-2")

    paths = {"file": status_path, "progress-dir": progress_dir, "output-dir": output}
    argv = ["status", "--json", "--tail", str(tail)]
    monkeypatch.chdir(output)
    monkeypatch.delenv("MINDIE_DFX_DIR", raising=False)
    if source == "env":
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MINDIE_DFX_DIR", str(progress_dir))
    elif source in paths:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MINDIE_DFX_DIR", str(tmp_path / "unused"))
        argv.extend(("--path", str(paths[source])))

    before = {path: path.read_bytes() for path in progress_dir.iterdir()}
    assert dfx_cmd.run(argv) == ExitCode.OK
    captured = capsys.readouterr()
    assert captured.err == ""
    status = json.loads(captured.out)
    assert status["schema"] == "mindie-dfx-progress/1"
    assert (status["domain"], status["command"], status["classification"]) == ("profiler", "analyze", "completed")
    assert (status["stage"], status["items_done"], status["items_total"]) == ("summarize", 2, 2)
    assert status["next_action"] == "Read the command receipt."
    assert [(event["event"], event["current_item"]) for event in status["tail_events"]] == (
        [("stage_end", "kernel-2"), ("completed", "kernel-2")] if tail else []
    )
    assert {path: path.read_bytes() for path in progress_dir.iterdir()} == before


def test_dfx_status_text_renders_failure_and_recent_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    with ProgressTracker(
        "sim", "solve", dfx_dir=tmp_path, heartbeat_interval_s=60, stall_threshold_s=30,
    ) as progress:
        progress.stage("lower", item="case-1")
        progress.fail("lowering failed")

    assert dfx_cmd.run(["status", "--path", str(tmp_path), "--tail", "1"]) == ExitCode.OK
    captured = capsys.readouterr()
    assert captured.err == ""
    summary, error, action, event = captured.out.splitlines()
    assert summary.startswith("sim.solve failed stage=lower progress=0/? heartbeat_age_s=")
    assert error == "lowering failed"
    assert action == "Check error_summary and the job logs."
    assert event == "failed lower case-1"


@pytest.mark.parametrize("status_bytes", [None, b'{"schema":"unsupported"}\n'], ids=["missing", "unsupported"])
def test_dfx_status_reports_unavailable_artifact(
    status_bytes: bytes | None, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    status_path = tmp_path / "status.json"
    if status_bytes is not None:
        status_path.write_bytes(status_bytes)

    assert dfx_cmd.run(["status", "--path", str(status_path), "--json"]) == ExitCode.USAGE_ERROR
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["schema"] == "mindie.result/1"
    assert result["is_error"] is True
    assert result["exit_code"] == ExitCode.USAGE_ERROR
    assert result["error_code"] == "DFX_STATUS_UNAVAILABLE"
    assert ("status.json" if status_bytes is None else "Unsupported DFX status schema") in result["message"]


def test_dfx_status_rejects_negative_tail(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        dfx_cmd.run(["status", "--tail", "-1", "--json"])
    assert caught.value.code == ExitCode.USAGE_ERROR
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    assert result["error_code"] == "INVALID_ARGUMENTS"
    assert result["message"] == "--tail must be non-negative"


def test_dfx_status_propagates_inspection_timeout(tmp_path: Path) -> None:
    if os.name == "posix":
        fifo_status = tmp_path / "status.json"
        os.mkfifo(fifo_status)

        def _alarm(_signum: int, _frame: object) -> None:
            raise TimeoutError("DFX inspection timed out")

        prev_handler = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        try:
            with pytest.raises(TimeoutError, match="DFX inspection timed out"):
                dfx_cmd.run(["status", "--path", str(fifo_status), "--json"])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
    else:
        status_path = tmp_path / "status.json"
        target_code = dfx_progress.inspect_run_status.__code__
        previous_profiler = sys.getprofile()

        def _watchdog(frame: object, event: str, _arg: object) -> None:
            if event == "call" and getattr(frame, "f_code", None) is target_code:
                raise TimeoutError("DFX inspection timed out")

        sys.setprofile(_watchdog)
        try:
            with pytest.raises(TimeoutError, match="DFX inspection timed out"):
                dfx_cmd.run(["status", "--path", str(status_path), "--json"])
        finally:
            sys.setprofile(previous_profiler)
