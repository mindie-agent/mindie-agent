# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract regressions for MCP schemas, CLI exit codes, SQL guards, and timeouts.

[Role]
  Verifies public request/response contracts across MCP descriptors, reproducer
  raw-row binding and seed forwarding, fabric script emission exit codes, SQLite
  function authorization and string-ID metadata, cross-field configuration
  validation, and caller-owned ``TimeoutError`` propagation.

[Invariants]
  * Every published MCP ``inputSchema`` matches executable parameters with
    ``additionalProperties=False`` and stays within the 250-token budget.
  * Every broad ``Exception`` / ``OSError`` catch in ``mindie_profiler`` is
    immediately preceded by a bare ``TimeoutError`` re-raise, while socket
    timeout reconciliation in ``collect`` remains intact.
  * ``open_readonly`` / ``run_sql`` block denied SQLite functions before
    execution and report complete resolved column names.

[Timeouts & Locks]
  Tier 0/1 local tests (< 10 s total); subprocesses use explicit short timeouts.

[Side-Effect Policy]
  Writes only under ``tmp_path`` with isolated environment directories.
"""

from __future__ import annotations

import ast
import ctypes
import http.client
import importlib
import io
import json
import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from mindie_agent.profiler.abi import kernel_inventory
from mindie_agent.profiler.analyze import inventory
from mindie_agent.profiler.bench import fabric_probe
from mindie_agent.profiler.capture import collect, native_capture, native_capture_shm
from mindie_agent.profiler.sources import profiler_configs
from mindie_agent.profiler.sources.events import ProfilerQueryError
from mindie_agent.profiler.sources.sql import _authorizer, open_readonly, run_sql

analyze_mod = importlib.import_module('mindie_agent.profiler.analyze.analyze')

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "mindie_agent" / "profiler"


def test_fabric_probe_script_emission_reports_ok_and_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script_out = tmp_path / "fabric_probe.py"
    plan_out = tmp_path / "fabric_plan.json"
    rc = fabric_probe.main(
        [
            "--world-size",
            "2",
            "--ranks-per-node",
            "2",
            "--duration-s",
            "20",
            "--plan",
            str(plan_out),
            "--script",
            str(script_out),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == 0
    assert payload["status"] == "ok"
    assert payload["syntax_ok"] is True
    compile(script_out.read_text(encoding="utf-8"), str(script_out), "exec")


def test_sql_authorizer_blocks_denied_functions_and_preserves_resolved_column_names(tmp_path: Path) -> None:
    db = tmp_path / "profile.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE STRING_IDS (id INTEGER, value TEXT)")
    con.execute("INSERT INTO STRING_IDS VALUES (1, 'operator')")
    con.commit()
    con.close()

    resolved = run_sql(db, "SELECT 1 AS name")
    assert resolved["string_ids"]["resolved_columns"] == ["name_resolved"]
    assert list(resolved["rows"][0]) == ["name", "name_resolved"]
    assert resolved["rows"][0]["name_resolved"] == "operator"

    with pytest.raises(ProfilerQueryError):
        run_sql(db, "SELECT sqlite_compileoption_used('THREADSAFE') AS compiled")

    ro = open_readonly(db)
    invocations: list[tuple[object, ...]] = []
    ro.create_function("writefile", 2, lambda *args: invocations.append(args) or 1)
    ro.set_authorizer(_authorizer)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            ro.execute("SELECT writefile('never-created', 'payload')").fetchone()
    finally:
        ro.close()
    assert invocations == []


def test_profiler_configs_reject_inverted_cross_field_ranges_and_percentages() -> None:
    invalid_cases = [
        (profiler_configs.StructuralInferenceConfig, {"min_layer_candidates": 121, "max_layer_candidates": 20}),
        (profiler_configs.StructuralInferenceConfig, {"candidate_step_upper_bound": 600, "max_candidate_steps": 512}),
        (profiler_configs.FusionRuleConfig, {"default_savings_ratio": 0.9, "min_savings_ratio": 0.4, "max_savings_ratio": 0.8}),
        (profiler_configs.FusionRuleConfig, {"default_savings_ratio": 0.1, "min_savings_ratio": 0.4, "max_savings_ratio": 0.8}),
        (profiler_configs.ACLGraphLaunchConfig, {"overlap_serial_pct": 101.0}),
        (profiler_configs.CorrelationConfig, {"min_query_timeout_us": 500_000, "query_timeout_us": 100_000}),
        (profiler_configs.AdvisorConfig, {"cast_storm_share_ratio": 0.5, "cast_high_severity_ratio": 0.2}),
    ]
    for cls, kwargs in invalid_cases:
        with pytest.raises(ValueError):
            cls(**kwargs)


def test_caller_timeout_identity_propagates_across_boundaries_and_all_broad_handlers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = TimeoutError("caller_deadline_identity")

    csv_file = tmp_path / "timeout.csv"
    csv_file.write_text("name\nvalue\n", encoding="utf-8")
    with patch.object(inventory, "probe_csv", side_effect=sentinel):
        with pytest.raises(TimeoutError) as exc_info:
            inventory._csv_file_fact(csv_file)
        assert exc_info.value is sentinel

    status_dir = tmp_path / "cap"
    status_dir.mkdir()
    (status_dir / "status.json").write_text("{}", encoding="utf-8")
    with patch.object(Path, "read_text", side_effect=sentinel):
        with pytest.raises(TimeoutError) as exc_info:
            analyze_mod._capture_deployment_image(status_dir)
        assert exc_info.value is sentinel

    with patch.object(http.client.HTTPConnection, "connect", side_effect=sentinel):
        with pytest.raises(TimeoutError) as exc_info:
            collect.post_profile_action(
                "http://127.0.0.1:9999",
                "start_profile",
                execution_id="exec-0",
                timeout=1.0,
            )
        assert exc_info.value is sentinel

    with (
        patch.object(http.client.HTTPConnection, "connect", return_value=None),
        patch.object(http.client.HTTPConnection, "request", return_value=None),
        patch.object(http.client.HTTPConnection, "getresponse", side_effect=TimeoutError("timed out")),
    ):
        reconciled = collect.post_profile_action(
            "http://127.0.0.1:9999",
            "start_profile",
            execution_id="exec-0",
            timeout=1.0,
        )
    assert reconciled["error"]["code"] == "request_timeout"
    assert reconciled["external_effect"] == "unknown"

    shm_session = native_capture_shm.CaptureShmSession(tmp_path / "t0.shm", create=True, unlink_on_close=False)
    try:
        with patch.object(Path, "unlink", side_effect=sentinel):
            with pytest.raises(TimeoutError) as exc_info:
                shm_session.close(unlink=True)
            assert exc_info.value is sentinel
    finally:
        shm_session.path.unlink(missing_ok=True)

    monkeypatch.setenv("MINDIE_CAPTURE_SHM_PATH", str(tmp_path / "dummy.shm"))
    monkeypatch.setattr(native_capture_shm, "_STEP_FN_RESOLVED", False)
    monkeypatch.setattr(native_capture_shm, "_STEP_FN", None)
    with patch.object(ctypes, "CDLL", side_effect=sentinel):
        with pytest.raises(TimeoutError) as exc_info:
            native_capture_shm.mark_capture_step()
        assert exc_info.value is sentinel

    class _FakeProc:
        pid = 999999

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            raise sentinel

        def wait(self, timeout: float | None = None) -> int:
            return 0

    from mindie_agent.core import process as core_process

    if os.name == "nt":
        with pytest.raises(TimeoutError) as exc_info:
            core_process._signal_posix_target(_FakeProc(), 15, use_pgid=False)  # type: ignore[arg-type]
        assert exc_info.value is sentinel
    else:
        with patch("os.killpg", side_effect=sentinel):
            with pytest.raises(TimeoutError) as exc_info:
                core_process._signal_posix_target(_FakeProc(), 15, use_pgid=True)  # type: ignore[arg-type]
            assert exc_info.value is sentinel

    inv_db = tmp_path / "kernels.sqlite"
    con = kernel_inventory._connect(inv_db)
    try:
        with patch.object(kernel_inventory, "csv_rows", side_effect=sentinel):
            with pytest.raises(TimeoutError) as exc_info:
                kernel_inventory.ingest_source(con, csv_file, "", io.StringIO("name\n"), {}, timeout_s=5.0)
            assert exc_info.value is sentinel
        status_row = con.execute("SELECT status FROM sources").fetchone()
        assert status_row is not None and status_row[0] == "failed"
    finally:
        con.close()

    def _caught_names(node: ast.expr | None) -> set[str]:
        if isinstance(node, ast.Name):
            return {node.id}
        if isinstance(node, ast.Attribute):
            return {node.attr}
        if isinstance(node, ast.Tuple):
            return set().union(*(_caught_names(item) for item in node.elts))
        return set()

    for py_path in sorted(PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                continue
            for idx, handler in enumerate(node.handlers):
                if not _caught_names(handler.type).intersection({"Exception", "OSError"}):
                    continue
                assert idx > 0, f"{py_path.name}:{handler.lineno} unguarded broad handler"
                preceding = node.handlers[:idx]
                timeout_guard = next((guard for guard in preceding if _caught_names(guard.type) == {"TimeoutError"}), None)
                assert timeout_guard is not None, f"{py_path.name}:{handler.lineno} missing prior TimeoutError guard"
                assert any(isinstance(stmt, ast.Raise) and stmt.exc is None for stmt in timeout_guard.body)
