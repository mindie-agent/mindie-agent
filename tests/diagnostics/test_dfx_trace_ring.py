# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 RC3A TRUE-RED tests for unified DFX trace ring, trace_query, and diag trace/slow CLI.

Covers:
- PERF-017: ring.py delegates locking to core.locks; zero duplicate Win32 ctypes/LockFileEx code.
- RTA-01 / RTA-02 / G-DFX-09: unified logs/trace/trace-0..3.jsonl (4x1 MiB), lock wait hook,
  Layer-1 redaction (0 findings), <= 16 KiB line cap, isolation from fault bundles.
- MA-P0-01: _observability_sink captures coord.*/kb.*/slow spans & ring emits _warn_once on failure.
- DFX §2.3: diagnostics/trace_query.py + strictly read-only CLI `diag trace` / `diag slow`.
- bundle_doctor.py: strictly zero-write run_diag_status() and active trace-0.jsonl prune guard.
"""

from __future__ import annotations

import ast
import importlib
import io
import json
import os
import sqlite3
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from ipaddress import IPv4Address
from pathlib import Path

import pytest
from mindie_agent.core.dfx_trace import DfxTraceEvent
from mindie_agent.core.locks import FileLock, try_singleflight_lock
from mindie_agent.core.observability import (
    emit_event,
    record_degraded,
    record_phase_ms,
    record_subprocess_exec,
    set_trace_outcome,
    start_span,
    trace_operation,
)
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import redact_local
from mindie_agent.core.sqlite import open_database
from mindie_agent.diagnostics.outbox import Outbox

REPO_ROOT = Path(__file__).resolve().parents[2]
RING_PATH = REPO_ROOT / "mindie_agent" / "diagnostics" / "ring.py"


@pytest.fixture(autouse=True)
def _restore_ring_globals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate the diagnostics root and clean up installed sinks."""
    from mindie_agent.diagnostics import ring

    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))
    yield
    ring.uninstall_observability_sink()
    ring.close_all_recorders()


@pytest.mark.tier0
def test_ring_uses_core_locks_and_deletes_duplicate_win32_ctypes_perf017() -> None:
    """PERF-017: ring.py delegates locking to core.locks and deletes duplicate ctypes/LockFileEx code."""
    src = RING_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(RING_PATH))

    imported_modules: set[str] = set()
    core_locks_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
            if node.module == "mindie_agent.core.locks":
                core_locks_names.update(alias.name for alias in node.names)

    assert "mindie_agent.core.locks" in imported_modules, "ring.py must import mindie_agent.core.locks"
    assert core_locks_names & {"FileLock", "try_singleflight_lock"}, (
        f"ring.py must reuse FileLock or try_singleflight_lock from core.locks, got {core_locks_names}"
    )

    for forbidden_mod in ("ctypes", "fcntl", "msvcrt"):
        assert forbidden_mod not in imported_modules, (
            f"ring.py must not duplicate OS locking via `{forbidden_mod}`"
        )

    for forbidden_token in (
        "LockFileEx",
        "UnlockFileEx",
        "_WinOverlapped",
        "_win32_lock",
        "ctypes.windll",
    ):
        assert forbidden_token not in src, (
            f"PERF-017: duplicate Win32 lock symbol {forbidden_token!r} must be deleted from ring.py"
        )

    # PERF-017: _reset_after_fork must never be called while holding _LOCK (rebinds _LOCK inside with)
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            ctx_names = [
                item.context_expr.id
                for item in node.items
                if isinstance(item.context_expr, ast.Name)
            ]
            if "_LOCK" in ctx_names:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "_reset_after_fork"
                    ):
                        pytest.fail("ring.py calls _reset_after_fork() while holding _LOCK")


def _wait_for_outbox_signals(*paths: Path) -> None:
    deadline = Deadline.from_timeout(12)
    while not all(path.is_file() for path in paths):
        if deadline.is_expired():
            raise TimeoutError(f"Timed out waiting for outbox worker signals: {paths}")
        time.sleep(0.01)


def _enqueue_shared_fault(outbox: Outbox, sequence: int) -> bool:
    return outbox.enqueue(
        fingerprint="shared-fault",
        build_fingerprint="test-build",
        fault_signature="test-signature",
        incident_id=f"{sequence:032x}",
        component="diagnostics",
        operation="wal_contention",
        repository="Ascend/MindIE-Agent",
        provider="gitcode",
        consent_revision=1,
        consent_json="{}",
        payload_json="{}",
    )


def _write_outbox_batch(db_path: Path, worker: int) -> int:
    first = 1 + worker * 16
    with Outbox.open_writable(db_path) as outbox:
        (db_path.parent / f"ready-{worker}").touch()
        _wait_for_outbox_signals(db_path.parent / "attempt")
        with pytest.raises(sqlite3.OperationalError) as blocked:
            _enqueue_shared_fault(outbox, first)
        assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        (db_path.parent / f"blocked-{worker}").touch()

        _wait_for_outbox_signals(db_path.parent / "retry")
        return sum(_enqueue_shared_fault(outbox, sequence) for sequence in range(first, first + 32))


@pytest.mark.tier1
def test_outbox_wal_reader_and_two_writer_processes_recover_from_contention(tmp_path: Path) -> None:
    db_path = tmp_path / "reporter.sqlite3"
    with Outbox.open_writable(db_path) as outbox:
        assert _enqueue_shared_fault(outbox, 0)

    def process_writer(worker: int) -> int:
        script = (
            "import runpy, sys\n"
            "from pathlib import Path\n"
            "write = runpy.run_path(sys.argv[1])['_write_outbox_batch']\n"
            "print(write(Path(sys.argv[2]), int(sys.argv[3])))\n"
        )
        result = run_owned(
            ProcessSpec(
                argv=(
                    sys.executable, "-E", "-B", "-c", script, str(Path(__file__).resolve()),
                    str(db_path), str(worker),
                ),
                cwd=REPO_ROOT,
                deadline=Deadline.from_timeout(24),
            )
        )
        assert result.exit_code == 0 and not result.timed_out, result.stderr
        return int(result.stdout)

    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(process_writer, worker) for worker in range(2)]
        _wait_for_outbox_signals(tmp_path / "ready-0", tmp_path / "ready-1")
        conn = open_database(db_path)
        assert conn is not None
        try:
            assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE outbox SET occurrences = 999 WHERE fingerprint = 'shared-fault'")
            (tmp_path / "attempt").touch()
            _wait_for_outbox_signals(tmp_path / "blocked-0", tmp_path / "blocked-1")

            [committed] = Outbox.read_entries_readonly(db_path, deadline=Deadline.from_timeout(2))
            assert committed.occurrences == 1
            assert committed.incident_ids == (f"{0:032x}",)
            conn.execute("ROLLBACK")
        finally:
            conn.close()

        (tmp_path / "retry").touch()
        assert sum(task.result() for task in tasks) == 48

    [entry] = Outbox.read_entries_readonly(db_path)
    assert entry.fingerprint == "shared-fault"
    assert entry.state == "pending" and entry.attempts == 0
    assert entry.occurrences == len(entry.incident_ids) == 49
    assert set(entry.incident_ids) == {f"{sequence:032x}" for sequence in range(49)}


@pytest.mark.tier1
def test_ring_unified_trace_ring_rotation_redaction_and_lock_wait_hook(tmp_path: Path) -> None:
    """RTA-01/RTA-02/G-DFX-09: unified logs/trace/trace-0..3.jsonl, lock hook, redaction & isolation."""
    private_ip = "10." + "20.30.40"
    github_pat = "ghp_" + "1234567890abcdefghijklmnopqrstuvwx"
    sample_home = "/Users/" + "alice"
    password = "Fixture" + "Value99"

    from mindie_agent.diagnostics import bundle_doctor, ring

    diag_root = tmp_path / "diag"
    ring.close_all_recorders()
    ring.configure()
    try:
        assert hasattr(ring, "record_trace_event"), "ring.py must export record_trace_event()"
        lock_file = tmp_path / "probe.lock"

        # 1. trace_operation -> core.observability trace sink -> logs/trace/trace-0.jsonl + lock hook
        with trace_operation(
            "sim.report",
            surface="bridge",
            slow_threshold_ms=5000.0,
        ) as collector:
            record_phase_ms("solver_ms", 142.5)
            with FileLock(lock_file):
                pass
            record_degraded(
                "sim_accel_fallback",
                f"host={private_ip} token={github_pat} path={sample_home}/secret",
            )
            record_subprocess_exec(
                ("python3", "-m", 'mindie_agent.sim', "--host", private_ip),
                exit_code=0,
                duration_ms=140.0,
                stderr_tail=f"failed for password={password} at {sample_home}/work",
            )
            op_id = collector.op_id

        trace_dir = diag_root / "logs" / "trace"
        trace0 = trace_dir / "trace-0.jsonl"
        assert trace0.is_file(), f"Expected unified trace ring at {trace0}"
        raw_lines = [ln for ln in trace0.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lines) >= 1

        # G-DFX-09: Layer-1 redaction leaves 0 findings and line <= 16,384 B
        raw_line = raw_lines[-1]
        assert len(raw_line.encode("utf-8")) <= 16_384
        res, _ = redact_local(raw_line)
        assert not res.findings, f"Unredacted secret leaked into trace-0.jsonl: {res.findings}"
        for leaked in (private_ip, github_pat[:14], password, sample_home):
            assert leaked not in raw_line

        evt = json.loads(raw_line)
        assert evt["schema"] == "mindie-dfx-trace/1"
        assert evt["op_id"] == op_id
        assert evt["command_or_tool"] == "sim.report"
        assert evt["surface"] == "bridge"
        assert evt["phase_timings_ms"]["solver_ms"] == pytest.approx(142.5, abs=0.1)
        assert evt["lock_key"] == "[REDACTED:DIAGNOSTIC]"
        assert evt["lock_wait_ms"] >= 0

        # 2. Rotation strictly bounds trace-0..3.jsonl (4 slots, no trace-4.jsonl)
        from mindie_agent.core.dfx_trace import DfxTraceEvent

        small_cap = 2048
        for idx in range(28):
            ev = DfxTraceEvent(
                op_id=f"op_{idx:016x}",
                ts_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                surface="cli",
                command_or_tool=f"remote.read.{idx}",
                outcome="succeeded",
                total_ms=25.0 + idx,
                slow_threshold_ms=2000.0,
                phase_timings_ms=(("remote_exec_ms", 20.0 + idx), ("total_ms", 25.0 + idx)),
                bottleneck_phase="remote_exec_ms",
            )
            assert ring.record_trace_event(
                ev,
                diagnostics_root=diag_root,
                slot_max_bytes=small_cap,
            )

        assert (trace_dir / "trace-0.jsonl").is_file()
        assert (trace_dir / "trace-3.jsonl").is_file()
        assert not (trace_dir / "trace-4.jsonl").exists()
        total_trace_bytes = sum(p.stat().st_size for p in trace_dir.glob("trace-*.jsonl"))
        assert total_trace_bytes <= 4 * small_cap

        # 3. RTA-01 isolation: build_bundle & local_snapshot must not mix trace-*.jsonl into fault bundles
        receipt, _ = bundle_doctor.build_bundle(logs_root=diag_root / "logs", mode="public")
        assert receipt.events_included == 0
        snap = bundle_doctor.local_snapshot(logs_root=diag_root / "logs")
        assert snap == ()
    finally:
        ring.uninstall_observability_sink()
        ring.close_all_recorders()


@pytest.mark.tier1
def test_observability_sink_captures_coord_kb_slow_spans_and_warn_once_ma_p0_01(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MA-P0-01: _observability_sink captures coord.*/kb.*/slow spans & ring emits _warn_once on failure."""
    from mindie_agent.diagnostics import ring

    diag_root = tmp_path / "diag"
    ring.close_all_recorders()
    ring.configure()
    try:
        # 1. Fast succeeded span writes ZERO fault ring files
        with start_span("fast_ok"):
            pass
        assert not (diag_root / "logs" / "core" / "slot-0.jsonl").exists()

        # 2. coord.* event captured under logs/coord/slot-0.jsonl
        emit_event(
            "coord.lease_leak",
            "op_coord0001",
            (("category", "lease_leak"), ("host_alias", "a2-node"), ("error_code", "LEASE_LEAK")),
        )
        coord_slot = diag_root / "logs" / "coord" / "slot-0.jsonl"
        assert coord_slot.is_file(), "MA-P0-01: _observability_sink dropped coord.* event"
        assert "op_coord0001" in coord_slot.read_text(encoding="utf-8")

        # 3. kb.* event captured under logs/kb/slot-0.jsonl
        emit_event(
            "kb.state_store.symlink_disallowed",
            "op_kb0001",
            (("path", "/tmp/bad-symlink"),),
        )
        kb_slot = diag_root / "logs" / "kb" / "slot-0.jsonl"
        assert kb_slot.is_file(), "MA-P0-01: _observability_sink dropped kb.* event"

        # 4. Slow succeeded span (>= slow threshold) captured
        emit_event(
            "span.end",
            "op_slow0001",
            (
                ("component", "sim"),
                ("name", "sim.screen"),
                ("outcome", "succeeded"),
                ("elapsed_ms", "7500.0"),
            ),
        )
        sim_slot = diag_root / "logs" / "sim" / "slot-0.jsonl"
        assert sim_slot.is_file(), "MA-P0-01: _observability_sink dropped slow span.end"

        # 5. Return-value failure via set_trace_outcome(FAILED) inside start_span captured
        with start_span("return_error_op"):
            set_trace_outcome(OutcomeState.FAILED, error_code="RETURN_FAIL")
        assert (diag_root / "logs" / "core" / "slot-0.jsonl").is_file()

        # 6. Primary slot write failure triggers _warn_once (exactly 1 stderr line across repeated fails)
        broken_dir = diag_root / "logs" / "broken_comp" / "slot-0.jsonl"
        broken_dir.mkdir(parents=True, exist_ok=True)
        capsys.readouterr()

        from mindie_agent.core.outcome import MindieCoreError

        for operation in ("op1", "op2"):
            with pytest.raises(MindieCoreError) as failure:
                ring.record_failure("broken_comp", operation, RuntimeError(operation), diagnostics_root=diag_root)
            assert failure.value.error_code == "DIAG_INCIDENT_RECORDING_FAILED"
        assert broken_dir.is_dir() and not any(broken_dir.iterdir())

        warn_lines = [ln for ln in capsys.readouterr().err.splitlines() if "mindie-agent diag:" in ln]
        assert len(warn_lines) == 1, (
            f"Expected exactly 1 _warn_once line on primary ring write failure, got {warn_lines!r}"
        )
        rec = ring.get_recorder("broken_comp", diagnostics_root=diag_root)
        assert rec.logging_failed is True
        assert rec.dropped_records == 2
    finally:
        ring.uninstall_observability_sink()
        ring.close_all_recorders()


@pytest.mark.tier1
def test_trace_query_and_cli_diag_trace_slow_zero_write_and_waterfall(tmp_path: Path) -> None:
    """DFX §2.3: trace_query + `diag trace` / `diag slow` are 0-write and query trace-0..3.jsonl."""
    trace_query = importlib.import_module("mindie_agent.diagnostics.trace_query")
    from mindie_agent.core.dfx_trace import DfxTraceEvent
    from mindie_agent.diagnostics import ring
    from mindie_agent.diagnostics.cli import run_diag_cli

    # 1. Strictly ZERO files/dirs created when diagnostics root is absent
    empty_diag = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"])
    assert not empty_diag.exists()

    miss_view = trace_query.query_trace("last", diagnostics_root=empty_diag)
    assert miss_view["schema"] == "mindie-diag-trace-view/1"
    assert miss_view["found"] is False
    empty_slow = trace_query.query_slow_traces(diagnostics_root=empty_diag)
    assert empty_slow["schema"] == "mindie-diag-slow-view/1"
    assert empty_slow["matched_count"] == 0
    assert empty_slow["items"] == []

    out_miss = io.StringIO()
    err_miss = io.StringIO()
    rc_miss = run_diag_cli(["trace", "op_does_not_exist", "--json"], stdout=out_miss, stderr=err_miss)
    assert rc_miss == 2
    assert err_miss.getvalue() == ""
    miss_env = json.loads(out_miss.getvalue())
    assert miss_env["schema"] == "mindie.result/1"
    assert miss_env["is_error"] is True
    assert miss_env["exit_code"] == 2

    out_slow_empty = io.StringIO()
    err_slow_empty = io.StringIO()
    rc_slow_empty = run_diag_cli(["slow", "--json"], stdout=out_slow_empty, stderr=err_slow_empty)
    assert rc_slow_empty == 0
    assert err_slow_empty.getvalue() == ""
    assert json.loads(out_slow_empty.getvalue())["schema"] == "mindie-diag-slow-view/1"
    assert not empty_diag.exists(), "diag trace / diag slow must create ZERO directories or files"

    # 2. Populate trace-1.jsonl (rotated parent + corrupt line) and trace-0.jsonl (child + latest)
    now_dt = datetime.now(UTC)
    parent_op = "op_aaaa1111bbbb2222"
    child_op = "op_cccc3333dddd4444"
    fast_op = "op_eeee5555ffff6666"

    parent_ev = DfxTraceEvent(
        op_id=parent_op,
        ts_utc=(now_dt - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        surface="bridge",
        command_or_tool="sim.report",
        outcome="succeeded",
        total_ms=8691.0,
        slow_threshold_ms=5000.0,
        degraded=True,
        degraded_reasons=("sim_accel_python_fallback:missing_so",),
        phase_timings_ms=(
            ("model_load_ms", 182.4),
            ("solver_ms", 8412.6),
            ("total_ms", 8691.0),
        ),
        bottleneck_phase="solver_ms",
        lock_wait_ms=12.5,
        lock_key="sim:cache.lock",
    )
    child_ev = DfxTraceEvent(
        op_id=child_op,
        parent_op_id=parent_op,
        ts_utc=(now_dt - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        surface="sim",
        command_or_tool="sim.kernel_model",
        outcome="succeeded",
        total_ms=2400.0,
        slow_threshold_ms=1000.0,
        phase_timings_ms=(("solver_ms", 2300.0), ("total_ms", 2400.0)),
        bottleneck_phase="solver_ms",
    )
    fast_ev = DfxTraceEvent(
        op_id=fast_op,
        ts_utc=now_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        surface="cli",
        command_or_tool="kb.query",
        outcome="succeeded",
        total_ms=42.0,
        slow_threshold_ms=500.0,
        phase_timings_ms=(("kb_query_ms", 40.0), ("total_ms", 42.0)),
        bottleneck_phase="kb_query_ms",
    )

    trace_dir = empty_diag / "logs" / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "trace-1.jsonl").write_text(
        parent_ev.to_json_line() + "\n{corrupt_json_line\n",
        encoding="utf-8",
    )
    assert ring.record_trace_event(child_ev, diagnostics_root=empty_diag)
    assert ring.record_trace_event(fast_ev, diagnostics_root=empty_diag)

    # 3. `diag trace <parent_op> --include-children --json`
    out_t = io.StringIO()
    err_t = io.StringIO()
    rc_t = run_diag_cli(
        ["trace", parent_op, "--include-children", "--json"],
        stdout=out_t,
        stderr=err_t,
    )
    assert rc_t == 0
    assert err_t.getvalue() == ""
    t_view = json.loads(out_t.getvalue())
    assert t_view["schema"] == "mindie-diag-trace-view/1"
    assert t_view["found"] is True
    assert t_view["op_id"] == parent_op
    assert t_view["is_slow"] is True
    assert t_view["bottleneck_phase"] == "solver_ms"
    assert t_view["bottleneck_class"]
    assert t_view["phase_waterfall"][0]["phase"] == "solver_ms"
    assert t_view["lock_contention"]["contended"] is True
    assert len(t_view["children"]) == 1
    assert t_view["children"][0]["op_id"] == child_op

    # 4. `diag trace last --json` returns latest event (`fast_op`)
    out_last = io.StringIO()
    assert run_diag_cli(["trace", "last", "--json"], stdout=out_last) == 0
    assert json.loads(out_last.getvalue())["op_id"] == fast_op

    # 5. `diag slow --threshold-ms 1000 --surface bridge --limit 5 --json`
    out_slow = io.StringIO()
    err_slow = io.StringIO()
    rc_slow = run_diag_cli(
        ["slow", "--threshold-ms", "1000", "--surface", "bridge", "--limit", "5", "--json"],
        stdout=out_slow,
        stderr=err_slow,
    )
    assert rc_slow == 0
    assert err_slow.getvalue() == ""
    s_view = json.loads(out_slow.getvalue())
    assert s_view["schema"] == "mindie-diag-slow-view/1"
    assert s_view["scanned_files"] >= 2
    assert s_view["matched_count"] == 1
    assert s_view["items"][0]["op_id"] == parent_op
    assert f"diag trace {parent_op}" in s_view["items"][0]["inspect_command"]
    assert s_view["bottleneck_histogram"]


@pytest.mark.tier1
def test_bundle_doctor_zero_write_status_and_prune_protects_trace0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_diag_status() writes 0 dirs/files; prune_diagnostics() protects active trace-0.jsonl."""
    from mindie_agent.diagnostics import bundle_doctor

    monkeypatch.setenv("PATH", "")

    empty_cfg = tmp_path / "empty_cfg"
    empty_data = tmp_path / "empty_data"
    empty_diag = tmp_path / "empty_diag"

    report = bundle_doctor.run_diag_status(
        config_home=empty_cfg,
        data_home=empty_data,
        diagnostics_root=empty_diag,
    )
    assert report.schema == "mindie-doctor/1"
    assert not empty_cfg.exists()
    assert not empty_data.exists()
    assert not empty_diag.exists()

    # Active trace-0.jsonl protection during prune
    assert "trace-0.jsonl" in bundle_doctor._ACTIVE_SLOT_NAMES
    logs_root = tmp_path / "logs"
    trace_dir = logs_root / "trace"
    trace_dir.mkdir(parents=True)
    trace0 = trace_dir / "trace-0.jsonl"
    trace1 = trace_dir / "trace-1.jsonl"
    trace0.write_text('{"schema":"mindie-dfx-trace/1","op_id":"op_0"}\n', encoding="utf-8")
    trace1.write_text('{"schema":"mindie-dfx-trace/1","op_id":"op_1"}\n', encoding="utf-8")

    now = time.time()
    old_mtime = now - 10.0 * 86400.0
    os.utime(trace0, (old_mtime, old_mtime))
    os.utime(trace1, (old_mtime, old_mtime))

    held = try_singleflight_lock(trace_dir / ".ring.lock")
    assert held and held.lock_path == trace_dir / ".ring.lock"
    assert held.lock_path.is_file()
    try:
        receipt = bundle_doctor.prune_diagnostics(logs_root=logs_root, now=now)
    finally:
        held.close()

    assert trace0.exists(), "Active trace-0.jsonl must be protected while .ring.lock is held"
    assert not trace1.exists(), "Aged rotated trace-1.jsonl should be pruned"
    assert receipt.files_removed >= 1
    assert receipt.files_skipped_live_writer >= 1
    (trace_dir / ".ring.lock").unlink()
    receipt = bundle_doctor.prune_diagnostics(logs_root=logs_root, now=now)
    assert receipt.files_removed == 0 and receipt.files_skipped_live_writer == 1
    assert trace0.read_text(encoding="utf-8") == '{"schema":"mindie-dfx-trace/1","op_id":"op_0"}\n'
    assert not (trace_dir / ".ring.lock").exists()


@pytest.mark.tier0
def test_trace_slots_distinguish_missing_records_from_incomplete_coverage(tmp_path):
    from mindie_agent.diagnostics import ring
    from mindie_agent.diagnostics.trace_query import query_slow_traces, query_trace

    op_id = "a" * 32
    assert query_trace(op_id, diagnostics_root=tmp_path)["found"] is False
    trace_dir = tmp_path / "logs" / "trace"
    trace_dir.mkdir(parents=True)
    (trace_dir / "trace-1.jsonl").mkdir()
    missing = query_trace(op_id, diagnostics_root=tmp_path)
    assert missing["found"] is None
    assert missing["coverage_complete"] is False
    assert missing["unreadable_slots"] == ["trace-1.jsonl"]

    event = DfxTraceEvent(
        op_id=op_id, ts_utc=datetime.now(UTC).isoformat(), outcome="succeeded",
        surface="cli", command_or_tool="check env", total_ms=25.0,
        phase_timings_ms=(("remote_exec_ms", 20.0),), slow_threshold_ms=5.0,
    )
    assert ring.record_trace_event(event, diagnostics_root=tmp_path)
    found = query_trace(op_id, diagnostics_root=tmp_path)
    assert found["found"] is True and found["coverage_complete"] is False
    assert found["phase_waterfall"] == [{"phase": "remote_exec_ms", "ms": 20.0, "pct": 80.0}]
    slow = query_slow_traces(diagnostics_root=tmp_path, since_minutes=None, threshold_ms=0)
    assert slow["coverage_complete"] is False
    assert [item["op_id"] for item in slow["items"]] == [op_id]


@pytest.mark.tier0
@pytest.mark.parametrize("duration", [-3, "invalid", float("inf"), float("nan"), True])
def test_trace_waterfall_rejects_invalid_recorded_phase_duration(tmp_path, duration):
    from mindie_agent.diagnostics.trace_query import query_slow_traces, query_trace

    op_id = "b" * 32
    trace_dir = tmp_path / "logs" / "trace"
    trace_dir.mkdir(parents=True)
    event = {
        "schema": "mindie-dfx-trace/1", "op_id": op_id,
        "total_ms": 40.0, "phase_timings_ms": {"remote_exec_ms": 12.0, "parse_ms": duration},
    }
    (trace_dir / "trace-0.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    view = query_trace(op_id, diagnostics_root=tmp_path)
    assert view["found"] is True and view["outcome"] == "unknown"
    assert view["error"]["error_code"] == "TRACE_TIMINGS_INVALID"
    assert "parse_ms" in view["error"]["original_error"]
    slow = query_slow_traces(diagnostics_root=tmp_path, since_minutes=None, threshold_ms=0)
    assert slow["matched_count"] == 0
    assert slow["skipped_corrupt_lines"] == 1 and slow["coverage_complete"] is False


@pytest.mark.tier0
def test_encode_bounded_incident_redacts_evidence_exception_chain_and_stack_frames(tmp_path):
    from mindie_agent.diagnostics.api import (
        DiagnosticIncident,
        ExceptionEvidence,
        FaultClassification,
        StackFrameEvidence,
    )
    from mindie_agent.diagnostics.ring import get_recorder

    secret_token = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    private_ip = str(IPv4Address(bytes((10, 22, 33, 44))))
    secret_ssh = f"ssh opsuser@{private_ip}:2222 {secret_token}"
    ev = ExceptionEvidence(
        component="remote",
        stack_frames=(
            StackFrameEvidence(
                module=f"mod:{secret_ssh}",
                function=f"fn:{secret_token}",
                line=42,
                init=False,
            ),
        ),
        stack_fingerprint="fp-1",
        stack_truncated=False,
        stack_incomplete=False,
        exception_chain=(f"RuntimeError: {secret_ssh}",),
        errno=None,
        exit_code=1,
        reason_code="SSH_FAIL",
        substage=f"dial {secret_ssh}",
        contract_name=None,
        soc_generation=None,
    )
    incident = DiagnosticIncident(
        schema="mindie-diag-event/1",
        incident_id="c" * 32,
        component="remote",
        operation="run",
        status="error",
        timestamp_utc=datetime.now(UTC).isoformat(),
        classification=FaultClassification(
            category="network", reason_code="SSH_FAIL", reportable=True,
        ),
        evidence=ev,
        attributes=(("note", secret_ssh),),
    )
    assert get_recorder("remote", diagnostics_root=tmp_path).write_incident(
        incident, write_reportable=False,
    ) is True
    slot0 = (tmp_path / "logs" / "remote" / "slot-0.jsonl").read_text(encoding="utf-8")
    assert secret_token not in slot0
    assert private_ip not in slot0
    assert "opsuser" not in slot0
    rec = json.loads(slot0.strip())
    assert "[REDACTED" in rec["evidence"]["exception_chain"][0]
    assert "[REDACTED" in rec["evidence"]["stack_frames"][0]["module"]
    assert "[REDACTED" in rec["evidence"]["stack_frames"][0]["function"]
    assert "[REDACTED" in rec["evidence"]["substage"]
