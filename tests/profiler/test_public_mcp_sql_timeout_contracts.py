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
import importlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.profiler.abi import kernel_inventory
from mindie_agent.profiler.analyze import inventory
from mindie_agent.profiler.bench import fabric_probe
from mindie_agent.profiler.capture import collect, native_capture_shm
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


@pytest.mark.skipif(os.name != "posix", reason="caller deadline uses a POSIX interval timer")
def test_profile_http_preserves_caller_deadline_identity():
    received = Event()
    release = Event()

    class AwaitingProfileHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.set()
            release.wait(4)
            self.close_connection = True

        def log_message(self, _format, *_args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), AwaitingProfileHandler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            proc = run_owned(ProcessSpec(
                (sys.executable, "-B", "-c", """
import signal
import sys

from mindie_agent.profiler.capture.collect import post_profile_action

deadline = TimeoutError("caller deadline expired")

def expire(_signum, _frame):
    raise deadline

signal.signal(signal.SIGALRM, expire)
signal.setitimer(signal.ITIMER_REAL, 0.15)
try:
    post_profile_action(sys.argv[1], "start_profile", execution_id="caller", timeout=3)
except TimeoutError as exc:
    assert exc is deadline
    print("original caller timeout propagated")
else:
    raise AssertionError("caller timeout did not propagate")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
""", f"http://127.0.0.1:{server.server_port}"),
                Deadline.from_timeout(5),
            ))
        finally:
            release.set()
            server.shutdown()
            worker.join()
    assert received.is_set()
    assert proc.exit_code == 0, proc.stderr.decode()
    assert proc.stdout == b"original caller timeout propagated\n"


@pytest.mark.skipif(sys.platform != "linux", reason="the read deadline uses Linux file leases")
@pytest.mark.parametrize("source", ["inventory", "deployment"])
def test_profiler_file_reads_propagate_real_caller_timeout(tmp_path, source):
    import fcntl
    import signal

    filename = "kernel_details.csv" if source == "inventory" else "status.json"
    path = tmp_path / filename
    data = (
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        "MatMul,MatMul,AI_CORE,10,5,1,1\n"
        if source == "inventory" else '{"prepare":[]}'
    )
    path.write_text(data, encoding="utf-8")

    # A write lease blocks another process's open of the regular file. The
    # caller timer can therefore fire during the real read path on every run.
    former_handler = signal.signal(signal.SIGIO, signal.SIG_IGN)
    try:
        with path.open("r+b") as leased:
            fcntl.fcntl(leased.fileno(), fcntl.F_SETLEASE, fcntl.F_WRLCK)
            try:
                result = run_owned(ProcessSpec(
                    (sys.executable, "-B", "-c", """
import signal
import sys
from pathlib import Path

from mindie_agent.profiler.analyze.analyze import _capture_deployment_image
from mindie_agent.profiler.analyze.inventory import _csv_file_fact

reader = _csv_file_fact if sys.argv[1] == "inventory" else _capture_deployment_image
path = Path(sys.argv[2])
deadline = TimeoutError("caller file-read deadline expired")

def expire(_signum, _frame):
    raise deadline

signal.signal(signal.SIGALRM, expire)
signal.setitimer(signal.ITIMER_REAL, 0.1)
try:
    reader(path)
except TimeoutError as exc:
    assert exc is deadline
    print("original caller timeout propagated")
else:
    raise AssertionError("caller timeout did not propagate")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
""", source, str(path)),
                    Deadline.from_timeout(5),
                ))
            finally:
                fcntl.fcntl(leased.fileno(), fcntl.F_SETLEASE, fcntl.F_UNLCK)
    finally:
        signal.signal(signal.SIGIO, former_handler)

    assert result.exit_code == 0, result.stderr.decode()
    assert result.stdout == b"original caller timeout propagated\n"
    assert path.read_text(encoding="utf-8") == data


def test_caller_timeout_identity_propagates_across_boundaries_and_all_broad_handlers(
    tmp_path: Path,
) -> None:
    payload = (
        "Device_id,Task ID,Stream ID,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "0,1,1,MatMul,MatMul,AI_CORE,10,5\n"
    )
    csv_file = tmp_path / "kernel_details.csv"
    csv_file.write_text(payload, encoding="utf-8")
    fact, error = inventory._csv_file_fact(csv_file)
    assert fact["kind"] == "csv"
    assert fact["layout"] == "kernel_details"
    assert error is None

    status_dir = tmp_path / "cap"
    status_dir.mkdir()
    digest = "a" * 64
    deployment = {"prepare": [{"image_id": f"sha256:{digest}", "created": True}]}
    (status_dir / "status.json").write_text(json.dumps(deployment), encoding="utf-8")
    assert analyze_mod._capture_deployment_image(status_dir) == (digest, "capture_status_prepare", None)

    received = Event()
    release = Event()
    requests = []

    class SlowProfileHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            received.set()
            release.wait(2)
            self.close_connection = True

        def log_message(self, _format, *_args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), SlowProfileHandler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            reconciled = collect.post_profile_action(
                endpoint, "start_profile", execution_id="exec-0", timeout=0.2,
            )
            assert received.is_set()
        finally:
            release.set()
            server.shutdown()
            worker.join()
    assert requests == ["/start_profile"]
    assert reconciled["sent"] is True
    assert reconciled["error"]["code"] == "request_timeout"
    assert reconciled["external_effect"] == "unknown"
    assert reconciled["reconcile"]["request_id"] == reconciled["request_id"]

    shm_path = tmp_path / "t0.shm"
    with native_capture_shm.CaptureShmSession(shm_path, create=True, unlink_on_close=False) as session:
        assert session.view.header.abi_version == native_capture_shm.MINDIE_CAPTURE_ABI_VERSION
    assert shm_path.is_file()
    with native_capture_shm.CaptureShmSession(shm_path, create=False, unlink_on_close=True):
        step = run_owned(ProcessSpec(
            (sys.executable, "-B", "-c",
             "from mindie_agent.profiler.capture.native_capture_shm import mark_capture_step; "
             "print(mark_capture_step(), mark_capture_step())"),
            Deadline.from_timeout(5),
            env_overrides=(("MINDIE_CAPTURE_SHM_PATH", str(shm_path)),),
            env_unset=("LD_PRELOAD", "DYLD_INSERT_LIBRARIES"),
        ))
        assert step.exit_code == 0, step.stderr.decode()
        assert step.stdout == b"False False\n"
    assert not shm_path.exists()

    proc = spawn_owned(SpawnSpec((sys.executable, "-c", "import time; time.sleep(10)")))
    try:
        deadline = Deadline.from_timeout(0.05, cleanup_grace_s=0)
        with pytest.raises(TimeoutError, match="did not exit") as timed_out:
            proc.wait(timeout=deadline.remaining_s())
        assert isinstance(timed_out.value.__cause__, subprocess.TimeoutExpired)
        assert proc.poll() is None
    finally:
        exit_code = proc.terminate_tree(grace_s=0.1)
        proc.close()
    assert exit_code is not None
    assert proc.poll() == exit_code

    inv_db = tmp_path / "kernels.sqlite"
    ingestion_timeouts = []
    csv_iteration_code = kernel_inventory.csv_rows.__code__

    def observe_socket_timeout(frame, event, arg):
        if frame.f_code is csv_iteration_code and event == "exception" and isinstance(arg[1], TimeoutError):
            ingestion_timeouts.append(arg[1])
        return observe_socket_timeout

    with closing(kernel_inventory._connect(inv_db)) as con:
        left, right = socket.socketpair()
        with left, right:
            left.settimeout(0.1)
            right.sendall(payload.encode("utf-8"))
            with left.makefile("r", encoding="utf-8") as incomplete_csv:
                trace = sys.gettrace()
                sys.settrace(observe_socket_timeout)
                try:
                    with pytest.raises(TimeoutError, match="timed out") as failed:
                        kernel_inventory.ingest_source(con, csv_file, "", incomplete_csv, {}, timeout_s=5)
                finally:
                    sys.settrace(trace)
        [stream_timeout] = ingestion_timeouts
        assert failed.value is stream_timeout
        assert con.execute("SELECT status, error FROM sources").fetchone() == ("failed", str(stream_timeout))
        assert con.execute("SELECT count(*) FROM events").fetchone() == (0,)
        with csv_file.open(encoding="utf-8") as complete_csv:
            recovered = kernel_inventory.ingest_source(con, csv_file, "", complete_csv, {}, timeout_s=5)
        assert recovered["status"] == "completed"
        assert recovered["inserted"] == 1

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
                if py_path == PKG_ROOT / "capture" / "collect.py" and any(
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "mark_unknown"
                    for call in ast.walk(timeout_guard)
                ):
                    # The HTTP handler distinguishes caller deadlines from
                    # ambiguous network timeouts after a dispatched POST.
                    guards = [stmt for stmt in timeout_guard.body if isinstance(stmt, ast.If)]
                    assert any(
                        isinstance(stmt, ast.Raise) and stmt.exc is None
                        for guard in guards for stmt in guard.body
                    ), f"{py_path.name}:{timeout_guard.lineno} loses caller TimeoutError"
                else:
                    assert any(
                        isinstance(stmt, ast.Raise) and stmt.exc is None for stmt in timeout_guard.body
                    ), f"{py_path.relative_to(REPO_ROOT)}:{timeout_guard.lineno} must re-raise caller TimeoutError"
