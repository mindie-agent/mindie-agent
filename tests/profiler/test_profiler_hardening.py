# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import errno
import importlib
import json
import os
import shlex
import sqlite3
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent import profiler
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import open_database
from mindie_agent.integrations.profile_analysis import run_inplace_profile_analysis
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.offload.router import RemoteHostCandidate
from mindie_agent.profiler.analyze.report import write_report
from mindie_agent.profiler.analyze.sim_structure_ingress import _graph_summary_comparison
from mindie_agent.profiler.capture import collect, collector_evidence
from mindie_agent.profiler.cli import capture as capture_cli
from mindie_agent.profiler.cli.main import main as profiler_main
from mindie_agent.profiler.cli.workflow_analysis import (
    MAX_ANALYSIS_RETURN_BYTES,
    ROLLUP_PREVIEWS,
    bounded_analysis_json,
    summarize_profiler_report_to_rollup,
)
from mindie_agent.profiler.sources import sources_trace_stream as trace
from mindie_agent.profiler.sources.assets import write_json_atomic
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerSchemaError
from mindie_agent.profiler.sources.sql import run_sql
from mindie_agent.remote.api import JobLifecycleState, JobOutputChunk
from mindie_agent.workflows import profile_capture
from mindie_agent.workflows.api import UnitContext, WorkUnitSpec

pytestmark = pytest.mark.tier1


def _analyze(*args: str) -> str:
    stdout, stderr = StringIO(), StringIO()
    result = profiler_main(["analyze", *args], stdout=stdout, stderr=stderr, dfx_trace=False)
    assert result == 0, stderr.getvalue()
    return stdout.getvalue()


def test_worker_enforces_rollup_budget_and_output_receipt_keeps_hotspots(tmp_path, monkeypatch):
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Device_id,Task ID,Stream ID,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        + "".join(
            f"0,{index},1,Matmul_{index},MatMul,AI_CORE,{index * 20},10\n"
            for index in range(100)
        ),
        encoding="utf-8",
    )
    worker_stdout = []

    def runner(host, command, _cwd, _timeout_s):
        assert host == "a3-worker"
        tokens = shlex.split(command)
        args = tokens[tokens.index("analyze") + 1:]
        assert "--rollup" in args
        assert "MINDIE_PROFILER_MAX_RETURN_BYTES=2048" in tokens
        monkeypatch.setenv("MINDIE_PROFILER_MAX_RETURN_BYTES", "2048")
        stdout = _analyze(*args)
        worker_stdout.append(stdout)
        return RemoteExecResult(True, 0, stdout, "")

    result = run_inplace_profile_analysis(
        csv_path, host="a3-worker", full_range=True, top_n=100, max_return_bytes=2048,
        machines=[RemoteHostCandidate("a3-worker", "a3-worker", cpu_cores=256, ram_gib=128)],
        remote_runner=runner,
    )
    assert result["ok"], result
    assert result["location"] == "remote"
    assert len(worker_stdout[0].encode("utf-8")) <= 2048
    assert len(result["top_kernels"]) < 100
    assert result["top_kernels"][0]["total_ms"] == pytest.approx(0.010)
    assert result["top_kernels"][0]["share_pct"] == pytest.approx(1.0)

    analyze_args = ("--root", str(csv_path), "--full-range")
    report_path = tmp_path / "c7.json"
    receipt = json.loads(_analyze(*analyze_args, "--top", "1", "--output", str(report_path)))
    full = json.loads(_analyze(*analyze_args, "--top", "100", "--full-report"))
    default_stdout = _analyze(*analyze_args, "--top", "1")
    assert len(default_stdout.encode("utf-8")) <= 2048
    assert json.loads(default_stdout)["schema"] == "mindie-profile-analysis-rollup/1"
    saved = json.loads(report_path.read_text())
    assert saved["source_identity"]["sources"][0]["csv_candidates"] is None
    assert len(full["top_hotspot_kernels"]) == 100
    assert len(json.dumps(full).encode("utf-8")) > 35 * 1024
    hotspot = saved["top_hotspot_kernels"][0]
    assert hotspot["name"] == hotspot["kernel_name"]
    assert hotspot["total_ms"] == hotspot["measured_device_ms_total"]
    assert hotspot["call_count"] == 1
    assert receipt["top_kernels"] == [{
        "name": hotspot["name"], "kernel_name": hotspot["name"],
        "call_count": hotspot["call_count"],
        "total_ms": hotspot["total_ms"], "measured_device_ms_total": hotspot["total_ms"],
        "share_pct": hotspot["share_of_busy_pct"], "pct": hotspot["share_of_busy_pct"],
    }]


def test_rollup_requires_attributed_cross_rank_skew_and_projects_c7_fields():
    report = {
        "window_accounting": [
            {"rank_id": "rank_0", "observed_event_span_ms": 10.0},
            {"rank_id": "rank_0", "observed_event_span_ms": 20.0},
        ],
        "step_accounting": {"cross_rank": {"straggler_and_link_attribution": {"status": "detected"}}},
        "top_hotspot_kernels": [{"kernel_name": "Matmul", "measured_device_ms_total": 3.2, "pct": 32.0}],
        "findings": [{"finding_type": "memory", "summary": "Large allocation", "severity": "high"}],
        "degradation_reasons": [{"code": "collective_readiness_failed", "detail": "Collective read timed out"}],
    }

    def rollup():
        return summarize_profiler_report_to_rollup(report, trace_dir="trace", host="local", location="local", top_n=1)

    summary = rollup()
    assert summary["anomalies"] == [{"code": "memory", "detail": "Large allocation", "severity": "high"}]
    assert summary["top_kernels"] == [{
        "name": "Matmul", "kernel_name": "Matmul", "total_ms": 3.2,
        "measured_device_ms_total": 3.2, "share_pct": 32.0, "pct": 32.0,
    }]
    assert summary["degraded"]
    assert summary["degraded_reasons"] == report["degradation_reasons"]
    report["window_accounting"][1]["rank_id"] = "rank_1"
    assert rollup()["anomalies"][0]["code"] == "hccl_rank_skew"
    report["step_accounting"] = {}
    assert [row["code"] for row in rollup()["anomalies"]] == ["memory"]


@pytest.mark.parametrize("prefix", ["/home", "/Users"])
def test_rollup_redacts_local_account_from_trace_dir(prefix):
    summary = summarize_profiler_report_to_rollup(
        {}, trace_dir=f"{prefix}/local-audit-account/traces/run", host="local", location="local", top_n=1,
    )
    assert summary["trace_dir"] == f"{prefix}/[REDACTED:USER]/traces/run"


def test_rollup_preserves_top_three_positive_impacts_within_4_kib():
    name = "FlashAttention_" + "kernel_variant_" * 8
    report = {
        "top_hotspot_kernels": [
            {"name": name, "total_ms": 3.2, "share_pct": 32.0}
        ] * 100,
        "advisor_rules": {"findings": [
            {"finding_type": f"finding_{index}", "impact_ms": impact, "mutation_hint": "融合" * 100}
            for index, impact in enumerate([2.0, float("inf"), 9.0, 0.0, 5.0, 1.0])
        ]},
        "degradation_reasons": [
            {"code": f"degraded_{index}", "detail": "原因" * 100} for index in range(20)
        ],
    }
    payload = summarize_profiler_report_to_rollup(
        report, trace_dir="trace", host="worker", location="remote", top_n=100,
    )
    stdout = bounded_analysis_json(payload, MAX_ANALYSIS_RETURN_BYTES, preview_fields=ROLLUP_PREVIEWS)
    assert len(stdout.encode("utf-8")) <= 4096
    receipt = json.loads(stdout)
    assert [row["impact_ms"] for row in receipt["root_cause"]] == [9.0, 5.0, 2.0]
    assert receipt["top_kernels"][0]["name"] == name
    assert receipt["top_kernels"][0]["total_ms"] == 3.2


def test_inplace_auto_step_fallback_matches_the_remote_worker(tmp_path):
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        "RmsNorm,RmsNorm,AI_VECTOR_CORE,5,10,1,1\n",
        encoding="utf-8",
    )
    commands = []

    def runner(_host, command, _cwd, _timeout_s):
        tokens = shlex.split(command)
        args = tokens[tokens.index("analyze"):]
        commands.append(args)
        stdout, stderr = StringIO(), StringIO()
        code = profiler_main(args, stdout=stdout, stderr=stderr, dfx_trace=False)
        return RemoteExecResult(code == 0, code, stdout.getvalue(), stderr.getvalue())

    options = {
        "host": "a3-worker",
        "machines": [RemoteHostCandidate("a3-worker", "a3-worker", cpu_cores=64, ram_gib=128)],
        "remote_runner": runner,
    }
    local = run_inplace_profile_analysis(csv_path)
    remote = run_inplace_profile_analysis(csv_path, **options)
    assert local["ok"] is False and local["error_code"] == "INPLACE_ANALYSIS_USAGE_ERROR"
    assert remote["exit_code"] == 2
    assert "--auto-step" in commands[-1]
    assert "--auto-step-fallback" not in commands[-1]

    local_full = run_inplace_profile_analysis(csv_path, auto_step=False, full_range=True)
    remote_full = run_inplace_profile_analysis(csv_path, auto_step=False, full_range=True, **options)
    assert local_full["ok"] and remote_full["ok"]
    for field in ("degraded", "degraded_reasons", "decomposition", "top_kernels"):
        assert local_full[field] == remote_full[field]
    assert "--full-range" in commands[-1]


def test_transformer_operator_patterns_drive_semantic_breakdown_without_forward_endpoints(tmp_path):
    csv_path = tmp_path / "kernel_details.csv"
    layer = ("RmsNorm", "ReduceMean", "Add", "Rsqrt", "Mul", "MatMul", "MatMul", "MatMul",
             "BatchMatMul", "FlashAttentionScore", "BatchMatMul", "MatMul", "OpaqueKernel")
    csv_path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        + "".join(
            f"{operator}_{index},{operator},AI_CORE,{index * 20},10,1,{index}\n"
            for index, operator in enumerate(layer * 4)
        ),
        encoding="utf-8",
    )
    report = json.loads(_analyze("--root", str(csv_path), "--full-range", "--full-report"))
    blocks = {row["block"]: row for row in report["semantic_block_breakdown"]}
    assert blocks["Attention"]["busy_union_ms_p50"] > 0
    assert blocks["Norm"]["busy_union_ms_p50"] > 0
    assert blocks["Unclassified"]["share_of_busy_pct"] == pytest.approx(800 / 13)
    assert report["classified_pct"] == pytest.approx(1100 / 13)
    assert report["layer_count"] is report["model_structure"]["layer_count"] is None
    assert report["complete_forward_count"] == 0
    assert report["unsliceable_reason"] == "no_complete_layer"
    assert report["per_layer_breakdown"] == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker enforces the RSS ceiling")
def test_cli_streaming_reducer_keeps_exact_totals_under_worker_rss_ceiling(tmp_path):
    path = tmp_path / "kernel_details.csv"
    count = 60_000
    with path.open("w", encoding="utf-8") as handle:
        handle.write("Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n")
        for index in range(count):
            handle.write(f"FlashAttention,FlashAttention,AI_CORE,{index * 10},4,1,{index}\n")
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "mindie_agent.profiler", "analyze",
         "--root", str(path), "--full-range", "--full-report"),
        Deadline.from_timeout(30),
        env_overrides=(("MINDIE_PROFILER_MAX_RSS_MIB", "512"),),
    ))
    assert result.exit_code == 0, result.stderr.decode()
    report = json.loads(result.stdout)
    window, = report["window_accounting"]
    assert window["event_count"] == count
    assert window["device_busy_union_ms"] == pytest.approx(240)
    assert window["device_uncovered_ms"] == pytest.approx(359.994)
    read, = [row for row in report["source_identity"]["query_timings"] if row["phase"] == "read"]
    assert read["rows_selected"] == count
    assert 0 < read["retained_event_count"] <= 4096
    hotspot, = report["top_hotspot_kernels"]
    assert hotspot["total_ms"] == pytest.approx(240)
    assert hotspot["distribution_sample_count"] < hotspot["complete_call_count"] == count


@pytest.mark.skipif(os.name != "posix", reason="the msprof recorder uses an executable shebang")
@pytest.mark.parametrize("host", ["local", "a3-worker"])
@pytest.mark.parametrize(("capture_exit", "slow_export"), [(0, False), (0, True), (3, False)])
def test_capture_bounds_export_with_remaining_outer_budget(tmp_path, monkeypatch, host, capture_exit, slow_export):
    evidence = tmp_path / "phases.jsonl"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "msprof"
    executable.write_text(f"""#!{sys.executable}
import json
import sys
import time

export = "--export=on" in sys.argv[1:]
with open({str(evidence)!r}, "a", encoding="utf-8") as handle:
    print(json.dumps(sys.argv[1:]), file=handle)
if export:
    time.sleep({3 if slow_export else 0})
    raise SystemExit(7)
time.sleep(0.3)
raise SystemExit({capture_exit})
""", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    remote_runs = []
    dispatches = []

    def run_remote(target, command, _cwd, budget):
        argv = tuple(shlex.split(command))
        outcome = run_owned(ProcessSpec(argv, Deadline.from_timeout(budget, cleanup_grace_s=0.05)))
        remote_runs.append((target, budget, outcome))
        state = JobLifecycleState.COMPLETED if outcome.exit_code == 0 else JobLifecycleState.FAILED
        truncated = outcome.stdout_truncated or outcome.stderr_truncated
        drained = not truncated and not outcome.output_errors
        return JobOutputChunk(
            job_id=f"job-{outcome.pid}", state=state, stdout=outcome.stdout.decode(),
            stderr=outcome.stderr.decode(), cursor=len(outcome.stdout), eof=drained, truncated=truncated,
            exit_code=outcome.exit_code, drained_clean=drained,
        )

    plan = capture_cli.build_capture_command("msprof", output_dir=tmp_path, command=["app"],
                                             msprof_options={"export_db": True})
    ctx = UnitContext(
        "capture", tmp_path, tmp_path, tmp_path, WorkUnitSpec("capture", "s2"),
        "capture-1", 1, _pre_dispatch_cb=lambda **entry: dispatches.append(entry),
    )
    started = time.monotonic()
    result = profile_capture._execute_default_capture(
        ctx, {"mode": "msprof", "host": host, "output_dir": str(tmp_path),
              "timeouts": {"capture_s": 0.8, "export_s": 2.0, "outer_timeout_s": 1.1,
                           "cleanup_grace_s": 0.1}},
        {}, plan, remote_runner=run_remote,
    )
    elapsed = time.monotonic() - started
    assert evidence.exists(), result
    argv_rows = [json.loads(line) for line in evidence.read_text().splitlines()]
    assert argv_rows[0] == plan["argv"][1:]
    assert result["status"] == "failed"
    if capture_exit == 0:
        assert argv_rows[1:] == [plan["export_argv"][1:]]
        assert elapsed < 1.65
        if slow_export:
            if host == "local":
                assert result["error_code"] == "EXPORT_TIMEOUT"
                assert "Local export timed out" in result["message"]
            else:
                assert remote_runs[1][2].timed_out is True
        else:
            assert result["exit_code"] == 7
            if host == "local":
                assert result["error_code"] == "EXPORT_FAILED"
        if host == "a3-worker":
            assert [target for target, _budget, _outcome in remote_runs] == [host, host]
            assert remote_runs[0][1] == pytest.approx(0.8)
            assert 0 < remote_runs[1][1] < 0.7
            assert result["drained_clean"] is True
            assert result["remote_job_id"] == dispatches[-1]["remote_job_id"]
    else:
        assert len(argv_rows) == 1
        assert result["exit_code"] == capture_exit


def test_ignored_trace_values_are_streamed_with_a_refill_deadline(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '{"systemTraceEvents":"' + 'x' * (1024 * 1024) + '",'
        '"metadata":{"nested":[true,null,-1.12e-10,"\\u2603",{}]},"traceEvents":[{"name":"kernel"}]}',
        encoding="utf-8",
    )
    tracemalloc.start()
    try:
        events = list(trace.iter_trace_events(path, chunk_bytes=4096))
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert events == [{"name": "kernel"}]
    assert peak_bytes < 256 * 1024

    # The first event can be delivered immediately. Time spent consuming it
    # must still count when parsing resumes inside the same document.
    path.write_text(
        '{"traceEvents":[{"name":"kernel"}],"systemTraceEvents":"' + "x" * 40_000 + '"}',
        encoding="utf-8",
    )
    with trace._JsonStream(path, chunk_bytes=4096) as stream:
        stream.expect("{")
        assert stream.value() == "traceEvents"
        stream.expect(":")
        assert list(stream.iter_array()) == [{"name": "kernel"}]
        stream.expect(",")
        assert stream.value() == "systemTraceEvents"
        stream.expect(":")
        with pytest.raises(ProfilerQueryError, match="trace stream deadline exceeded"):
            stream.skip_value(deadline=time.perf_counter() - 0.001)


@pytest.mark.skipif(sys.platform != "linux", reason="the read deadline test uses a Linux FIFO")
def test_ignored_trace_value_checks_deadline_on_every_refill(tmp_path):
    path = tmp_path / "trace.fifo"
    os.mkfifo(path)
    prefix = b'{"systemTraceEvents":"'
    chunk_size = 4096
    with os.fdopen(os.open(path, os.O_RDWR), "wb", buffering=0) as writer:
        writer.write(prefix.ljust(chunk_size, b"x"))
        with trace._JsonStream(path, chunk_bytes=chunk_size) as stream:
            stream.expect("{")
            assert stream.value() == "systemTraceEvents"
            stream.expect(":")

            def resume_input():
                time.sleep(0.2)
                writer.write(b"x" * chunk_size)
                writer.write(b'","traceEvents":[]}')

            producer = threading.Thread(target=resume_input)
            producer.start()
            try:
                with pytest.raises(ProfilerQueryError, match="trace stream deadline exceeded"):
                    stream.skip_value(deadline=time.perf_counter() + 0.1)
            finally:
                producer.join()
            assert stream._consumed_chars == chunk_size


@pytest.mark.parametrize("content", ['[{"name":"a"}]', '{"traceEvents":[{"name":"a"}]}'])
def test_trace_rejects_trailing_data_in_legacy_and_ijson_replay(tmp_path, content):
    path = tmp_path / "trace.json"
    path.write_text(content + " \n\t" + " " * 4096 + "trailing", encoding="utf-8")

    assert not hasattr(trace, "iter_trace_events_legacy")
    events = trace.iter_trace_events(path, chunk_bytes=4096)
    assert next(events) == {"name": "a"}
    with pytest.raises(ProfilerSchemaError, match="trailing data"):
        next(events)
    with pytest.raises(ProfilerSchemaError, match="trailing data"):
        list(trace.iter_trace_events(path, chunk_bytes=8192))


def test_receipt_actions_refresh_state_under_the_same_file_lock(tmp_path):
    receipt = tmp_path / "receipt.json"
    dispatched = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    requests = []

    class ProfileHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(self.path)
            dispatched.set()
            release.wait(3)
            self.close_connection = True

        def log_message(self, _format, *_args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), ProfileHandler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            injection = collect.ProfileWindowInjection(
                enabled=True, framework="vllm", profiler="torch", profile_dir=str(tmp_path),
                endpoint=f"http://127.0.0.1:{server.server_port}", execution_id="capture-1",
                api_server_count=1, source="test",
            )
            first = collect.ProfileController(injection, receipt_path=receipt, timeout=3)
            second = collect.ProfileController.from_receipt(receipt, timeout=3)

            def start_second():
                second_entered.set()
                return second.start()

            with ThreadPoolExecutor(max_workers=2) as pool:
                one = pool.submit(first.start)
                try:
                    assert dispatched.wait(2)
                    two = pool.submit(start_second)
                    assert second_entered.wait(1)
                    with pytest.raises(TimeoutError):
                        two.result(timeout=0.05)
                finally:
                    release.set()
                first_result = one.result(timeout=3)
                second_result = two.result(timeout=3)
        finally:
            server.shutdown()
            thread.join()

    assert first_result["status"] == "unknown"
    assert first_result["error"]["code"] == "response_lost"
    assert second_result["error"]["code"] == "needs_reconciliation"
    assert second_result["sent"] is False
    assert requests == ["/start_profile"]
    assert collect.load_receipt(receipt)["pending_unknown"] == first_result["reconcile"]


def test_http_capture_reports_receipt_lock_contention(tmp_path, capsys):
    receipt = tmp_path / "state.json"
    with FileLock(tmp_path / "state.json.lock"):
        assert capture_cli.main([
            "http", "start", "--endpoint", "http://localhost:8000",
            "--receipt", str(receipt), "--timeout-s", "0.01",
        ]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_reason"].startswith("LOCK_DEFERRED:")
    assert not payload["request_dispatched"]
    assert not payload["retry_forbidden"]
    assert not receipt.exists()


def test_http_capture_rejects_and_scrubs_credentials_before_creating_receipt(tmp_path, capsys):
    state, output = tmp_path / "state.json", tmp_path / "output.json"
    assert capture_cli.main([
        "http", "start", "--endpoint", "http://some-user:some-password@localhost:8000",
        "--receipt", str(state), "--output", str(output),
    ]) == 1
    stdout = capsys.readouterr().out
    stored = output.read_text()
    for text in (stdout, stored):
        assert "some-user" not in text
        assert "some-password" not in text
        assert json.loads(text)["error_reason"].startswith("endpoint_userinfo:")
    assert not state.exists()


def test_capture_clock_ignores_empty_ranges_and_interrupts_an_expired_scan(tmp_path):
    db = tmp_path / "capture.db"
    base = 1_760_000_000_000_000_000
    con = open_database(db)
    assert con is not None
    step = {"step": 1, "wall_start_ns": base, "wall_end_ns": base + 10}
    try:
        con.execute("CREATE TABLE TASK(startNs INTEGER, endNs INTEGER)")
        con.executemany("INSERT INTO TASK VALUES(?, ?)", [(base + 5, base + 5), (base + 20, base + 21)])
        clock_range = collector_evidence.inspect_kernel_db_clock_range(db, active_steps=[step])
        assert clock_range["row_count"] == 1
        assert clock_range["min_ns"] == base + 20
        assert clock_range["active_step_observations"][0]["task_overlap_count"] == 0

        # Ten million logical rows, without recursion. A recursive view would
        # be denied at prepare time, before SQLite can interrupt the scan.
        con.executescript(f"""
            ALTER TABLE TASK RENAME TO sample;
            CREATE VIEW TASK(startNs, endNs) AS
            WITH digits(i) AS (VALUES (0),(1),(2),(3),(4),(5),(6),(7),(8),(9))
            SELECT {base} + a.i, {base} + a.i + 1
            FROM digits a CROSS JOIN digits b CROSS JOIN digits c CROSS JOIN digits d
            CROSS JOIN digits e CROSS JOIN digits f CROSS JOIN digits g;
        """)
    finally:
        con.close()

    with pytest.raises(collector_evidence.CollectorEvidenceError, match="timed out") as error:
        collector_evidence.inspect_kernel_db_clock_range(db, busy_timeout_ms=100, active_steps=[step])
    assert error.value.code == "db_clock_query_timeout"
    assert isinstance(error.value.__cause__, TimeoutError)
    interrupted = error.value.__cause__.__cause__
    assert interrupted.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT


def test_capture_clock_keeps_recursive_view_denial_distinct_from_timeout(tmp_path):
    db = tmp_path / "recursive.db"
    con = open_database(db)
    assert con is not None
    try:
        con.execute("""
            CREATE VIEW TASK(startNs, endNs) AS
            WITH RECURSIVE seq(i) AS (VALUES (1) UNION ALL SELECT i+1 FROM seq WHERE i < 2)
            SELECT i, i+1 FROM seq
        """)
    finally:
        con.close()

    with pytest.raises(collector_evidence.CollectorEvidenceError) as error:
        collector_evidence.inspect_kernel_db_clock_range(db)
    assert error.value.code == "db_clock_query_failed"
    assert isinstance(error.value.__cause__, sqlite3.DatabaseError)
    assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_AUTH


def test_profiler_public_exports_keep_analyze_as_a_subpackage():
    exports = {}
    exec("from mindie_agent.profiler import *", exports)
    assert all(exports[name] is not None for name in profiler.__all__)
    package = importlib.import_module("mindie_agent.profiler.analyze")
    module = importlib.import_module("mindie_agent.profiler.analyze.analyze")
    assert exports["analyze"] is profiler.analyze is package
    assert profiler.analyze_profile is module.analyze_profile


@pytest.mark.parametrize("measured", [None, 0.0, float("inf"), float("nan")])
def test_graph_comparison_requires_finite_timings(measured):
    result = _graph_summary_comparison({"duration_ms": 12.0}, {
        "step_accounting": {"observed_event_span_ms_p50": measured},
    })
    assert result["status"] == "unavailable"
    assert result["predicted_over_measured"] is None
    assert result["reason"]


def test_report_writer_streams_without_buffering_encoded_report(tmp_path):
    trace_dir = Path(__file__).parent / "fixtures" / "trace_structure" / "speculative"
    report = json.loads(_analyze("--root", str(trace_dir), "--auto-step", "--full-report"))
    # Repeat real measurements to grow the serialized data without retaining a large input.
    report["window_accounting"] *= 256
    path = tmp_path / "large.json"
    tracemalloc.start()
    try:
        write_report(report, path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < path.stat().st_size
    assert path.read_text(encoding="utf-8") == json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


@pytest.mark.skipif(os.name != "posix", reason="write failure uses POSIX RLIMIT_FSIZE")
@pytest.mark.parametrize("writer", [write_report, write_json_atomic])
def test_atomic_report_writer_cleans_up_when_fsync_times_out(tmp_path, writer):
    import resource

    path = tmp_path / "report.json"
    writer({"original": True}, path)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (64, limits[1]))
        with pytest.raises(OSError) as failed:
            writer({"payload": "x" * 8192}, path)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)

    assert failed.value.errno == errno.EFBIG
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == {"original": True}
    writer({"updated": True}, path)
    assert json.loads(path.read_text()) == {"updated": True}


def test_sql_serializes_blob_as_hex(tmp_path):
    db = tmp_path / "profile.db"
    con = open_database(db)
    assert con is not None
    con.close()
    result = run_sql(db, "SELECT X'DEADBEEF' AS blob")
    assert json.loads(json.dumps(result))["rows"] == [{"blob": "0xdeadbeef"}]


def test_fast_capture_dry_run_needs_no_export_budget(capsys):
    assert capture_cli.main([
        "--dry-run", "--gear", "fast", "--warmup-timeout-s", "2", "--capture-timeout-s", "3",
        "--cleanup-grace-s", "1", "--outer-timeout-s", "6", "--", sys.executable,
    ]) == 0
    timeouts = json.loads(capsys.readouterr().out)["timeouts"]
    assert timeouts["outer_timeout_s"] == 6.0
    assert timeouts["export_timeout_s"] == 0.0
