# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime parity for the strict-typed core runtime and CLI modules."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent.core import cli_kit, dfx_progress, dfx_trace, platform, process, redact, sqlite
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.result import ToolResult


@pytest.mark.skipif(sys.platform == "win32", reason="Exercises both POSIX dispatch paths")
@pytest.mark.parametrize("host", ["linux", "darwin"])
def test_owned_process_posix_runtime_parity(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    if host == "linux" and sys.platform != "linux":
        pytest.skip("Linux dispatch requires prctl and pidfd")
    argv = (
        sys.executable, "-c",
        "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.stderr.write('done')",
    )

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", host)
        result = process.run_owned(process.ProcessSpec(
            argv, Deadline.from_timeout(5), stdin_bytes=b"\x00\xffdata", display_max_bytes=4,
        ))
    assert result.outcome is OutcomeState.SUCCEEDED
    assert result.exit_code == 0
    assert result.stdout == b"\x00\xffda"
    assert result.stdout_truncated
    assert result.stderr == b"done"
    assert not result.stderr_truncated


def test_cli_json_file_and_namespace_preserve_explicit_flags(tmp_path: Path) -> None:
    parser = cli_kit.AgentArgumentParser(prog="sample")
    parser.add_argument("--limit", type=int, choices=[1, 2])
    parser.add_argument("--label")
    argv = ["--limit", "2"]
    namespace = parser.parse_args(iter(argv))
    input_file = tmp_path / "input.json"
    input_file.write_text('{"limit":1,"label":"café"}', encoding="utf-8-sig")

    merged = cli_kit.apply_input_file_defaults(parser, namespace, input_file, cli_argv=argv)
    assert merged is namespace
    assert (merged.limit, merged.label) == (2, "café")
    schema = cli_kit.build_parser_schema(parser)
    assert schema["options"][0]["choices"] == [1, 2]

    output = StringIO()
    result = ToolResult(OutcomeState.SUCCEEDED, "test-op", payload={"path": input_file})
    assert cli_kit.emit_tool_result(result, as_json=True, stdout=output) == 0
    assert json.loads(output.getvalue())["payload"] == {"path": str(input_file)}


def test_sqlite_factory_bindings_and_rollback_keep_wal(tmp_path: Path) -> None:
    class LabelCursor(sqlite3.Cursor):
        pass

    conn = sqlite.open_database(tmp_path / "state.db")
    assert conn is not None
    with closing(conn):
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)
        conn.execute("CREATE TABLE items (name TEXT)")
        with sqlite.transaction(conn):
            cursor = sqlite.execute_with_deadline(conn, "INSERT INTO items VALUES (:name)", {"name": "one"})
            cursor.close()
            conn.executemany("INSERT INTO items VALUES (?)", ((name,) for name in ("two", "three")))

        with pytest.raises(ValueError, match="abort"), sqlite.transaction(conn):
            conn.execute("INSERT INTO items VALUES ('discard')")
            raise ValueError("abort")
        with closing(conn.cursor(factory=LabelCursor)) as custom:
            assert isinstance(custom, LabelCursor)
        conn.row_factory = lambda _cursor, row: {"name": row[0]}
        rows = conn.execute("SELECT name FROM items ORDER BY rowid")
        assert rows.fetchmany() == [{"name": "one"}]
        assert next(rows) == {"name": "two"}
        assert rows.fetchall() == [{"name": "three"}]


def test_redaction_keeps_nested_shape_and_reports_findings() -> None:
    value = {"records": [{"message": "password=hunter42"}, "source=192.0.2.10"], "count": 2}
    findings: list[redact.RedactionFinding] = []

    assert redact.redact_json_value(value, on_finding=findings.append) == {
        "records": [{"message": "password=[REDACTED:PASSWORD]"}, "source=192.0.2.10"],
        "count": 2,
    }
    assert [finding.rule_id for finding in findings] == ["password_assignment"]
    assert value["records"][0] == {"message": "password=hunter42"}


@pytest.mark.skipif(sys.platform == "win32", reason="Mountinfo describes POSIX paths")
def test_platform_mount_escapes_and_windows_unc_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mount = tmp_path / "mount space"
    escaped = str(mount).replace(" ", r"\040")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"1 0 0:1 / / rw - ext4 root rw\n2 1 0:2 / {escaped} rw - 9p drive rw\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WSL_DISTRO_NAME", "sample")
    assert platform.is_wsl_drvfs(mount / "owned.db", mountinfo_path=mountinfo)
    assert not platform.is_wsl_drvfs(tmp_path, mountinfo_path=mountinfo)
    assert platform.is_subpath(mount / "owned.db", tmp_path)

    unc = r"\\files.example\share\owned.db"
    extended = platform.to_win_extended_path(unc, force=True, platform_override=platform.PlatformKind.WIN32)
    assert extended == r"\\?\UNC\files.example\share\owned.db"
    assert platform.strip_extended_path_prefix(extended) == unc


def test_progress_status_preserves_ranks_and_event_tail(tmp_path: Path) -> None:
    with dfx_progress.ProgressTracker("sim", "sample", dfx_dir=tmp_path, heartbeat_interval_s=60) as tracker:
        tracker.stage("evaluate", items_total=2)
        tracker.advance(item="case-a")
        heartbeat = dfx_progress.RankHeartbeat(1, "host", "case-a", 0, "", None, 0.0, "sample")
        dfx_progress.write_rank_heartbeat(tmp_path, heartbeat)
        assert dfx_progress.collect_rank_heartbeats(tmp_path) == (heartbeat,)
    status = dfx_progress.inspect_run_status(tmp_path, tail_events=2)

    assert status["classification"] == "completed"
    assert (status["items_done"], status["items_total"]) == (1, 2)
    assert status["rank_states"][0]["rank"] == 1
    assert [event["event"] for event in status["tail_events"]] == ["stage_end", "completed"]


def test_dfx_trace_trims_and_redacts_the_last_sentinel() -> None:
    event = dfx_trace.DfxTraceEvent(
        op_id="sample-op", ts_utc="2026-01-01T00:00:00Z", surface="cli",
        command_or_tool="sample", outcome="succeeded", total_ms=4.0, slow_threshold_ms=100,
        subprocess_summary=dfx_trace.SubprocessSummary(("sample",), 0, 1.0, "x" * 2000),
    )
    raw = event.to_json_line(max_bytes=1024)
    assert len(raw.encode("utf-8")) <= 1024
    assert json.loads(raw)["subprocess_summary"]["stderr_tail"] == "x" * 64

    stream = StringIO()
    dfx_trace.write_dfx_trace_sentinel({"op_id": "earlier-op"}, stream=stream)
    dfx_trace.write_dfx_trace_sentinel({"op_id": event.op_id, "detail": "password=hunter42"}, stream=stream)
    parsed = dfx_trace.parse_dfx_trace_sentinel(stream.getvalue())
    assert parsed == {"op_id": "sample-op", "detail": "password=[REDACTED:PASSWORD]"}
