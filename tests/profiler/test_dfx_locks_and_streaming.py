# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRUE-RED -> GREEN behavioral tests for Stage 2A profiler DFX, locks, and streaming.

[Role]
  Verify all 6 PROF-P0 blockers (DFX child telemetry sentinel/error protocol,
  bounded cross-process locks without fake lock yield or raw os.kill(pid, 0),
  analyze Loud Fail & degraded reporting, bench timing stream isolation,
  bench ABI error honesty, and 50 MiB bounded trace streaming) plus Gate-7
  corrupt-DB and runtime-fault propagation contracts.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.core.dfx_trace import parse_dfx_trace_sentinel
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.analyze import analyze_windows
from mindie_agent.profiler.bench import (
    abi as bench_abi,
)
from mindie_agent.profiler.bench import (
    campaign_store,
    subgraph_runtime,
    timing_ring,
)
from mindie_agent.profiler.bench import (
    timing as bench_timing,
)
from mindie_agent.profiler.capture import cann_abi
from mindie_agent.profiler.sources import _dfx_trace, sources_trace_stream, storage_locks
from mindie_agent.profiler.sources import events as events_mod
from mindie_agent.profiler.sources import sql as sql_mod
from mindie_agent.profiler.sources.events import (
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    Window,
)
from tests.profiler.test_profiler_core import RANK0_ID, build_run

analyze_mod = importlib.import_module('mindie_agent.profiler.analyze.analyze')
cli_main = importlib.import_module('mindie_agent.profiler.cli.main')

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PROFILER = REPO_ROOT / "mindie_agent" / "profiler"

_LOCK_HOLDER_SCRIPT = """
import sys
from pathlib import Path
from mindie_agent.profiler.sources.storage_locks import exclusive_lock

path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
with exclusive_lock(path, blocking=True, require_os=True) as acquired:
    if not acquired:
        raise RuntimeError(f"could not lock {path}")
    print("LOCKED", flush=True)
    sys.stdin.readline()
"""


def _spawn_lock_holder(lock_path: Path) -> subprocess.Popen[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), env.get("PYTHONPATH", "")]
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER_SCRIPT, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line == "LOCKED", f"lock holder failed: {proc.stderr.read() if proc.stderr else ''}"
    return proc


def _stop_lock_holder(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        if proc.stdin is not None:
            try:
                proc.stdin.write("\n")
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# 1. PROF-P0-01: _dfx_trace.py Seam S1 & ProfilerLockTimeoutError
# ---------------------------------------------------------------------------


def test_dfx_trace_module_purity_line_budget_and_lock_error():
    dfx_path = SRC_PROFILER / "sources" / "_dfx_trace.py"
    assert dfx_path.is_file(), "_dfx_trace.py must exist"
    source = dfx_path.read_text(encoding="utf-8")
    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    assert lic_mod.validate_source(source, dfx_path.suffix) is None
    lines = lic_mod.strip_license_header(source).splitlines()
    assert len(lines) <= 120, f"_dfx_trace.py must be <= 120 business lines, got {len(lines)}"
    assert "StreamHandler" not in source

    tree = ast.parse(source, filename=str(dfx_path))
    allowed_mindie_imports = {"mindie_agent.core.dfx_trace", "mindie_agent.core.redact"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mindie_agent") or alias.name in allowed_mindie_imports
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("mindie_agent") or node.module in allowed_mindie_imports

    lock_err_cls = getattr(events_mod, "ProfilerLockTimeoutError", None)
    assert lock_err_cls is not None
    assert issubclass(lock_err_cls, ProfilerQueryError)


@pytest.mark.parametrize("env_var", ["MINDIE_DFX_TRACE", "MINDIE_DFX_TRACE_PROTOCOL"])
def test_dfx_trace_sentinel_seam_s1_and_size_cap(monkeypatch, env_var):
    from mindie_agent.profiler.sources import _dfx_trace

    monkeypatch.delenv("MINDIE_DFX_TRACE", raising=False)
    monkeypatch.delenv("MINDIE_DFX_TRACE_PROTOCOL", raising=False)
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-seam-s1-42")
    _dfx_trace.reset()

    # Inactive when neither env var is "1"
    inactive_buf = io.StringIO()
    assert _dfx_trace.emit_sentinel(stream=inactive_buf, command="analyze", exit_code=0) is None
    assert inactive_buf.getvalue() == ""

    # Activate via env_var="1"
    monkeypatch.setenv(env_var, "1")
    _dfx_trace.reset()
    _dfx_trace.record_phase("discover", 1.25)
    _dfx_trace.record_phase("schema_probe", 2.5)
    _dfx_trace.record_phase("window_read", 3.75)
    _dfx_trace.record_lock_wait("/tmp/fake-dir/.bucket.lock", 12.3)
    _dfx_trace.record_degraded("partial_coverage", "window truncated")
    _dfx_trace.record_integrity(
        dropped_records=3,
        dropped_reasons=["corrupt_entry"],
        skipped_corrupt_lines=1,
        missing_ranks=[2],
        incomplete_window=True,
        trace_files_found=1,
        kernels_parsed=42,
        alignment_confidence=0.95,
        index_rebuilt=False,
    )

    buf = io.StringIO()
    emitted = _dfx_trace.emit_sentinel(stream=buf, command="analyze", exit_code=0)
    assert emitted is not None
    raw = buf.getvalue()
    assert raw.startswith("__MINDIE_DFX_TRACE__ {")
    assert not raw.startswith("__MINDIE_DFX_TRACE__=")
    assert len(raw.encode("utf-8")) <= 2048

    parsed = parse_dfx_trace_sentinel(raw)
    assert parsed is not None
    assert parsed["schema"] == "mindie-dfx-child/1"
    assert parsed["component"] == "mindie_profiler"
    assert parsed["op_id"] == "op-seam-s1-42"
    assert set(parsed["phase_timings_ms"]) == {
        "discover",
        "schema_probe",
        "window_read",
        "accounting",
        "enrichment",
        "collective_readiness",
        "report_write",
    }
    assert parsed["lock_wait_ms"] >= 12.3
    assert parsed["degraded"] is True
    assert parsed["degraded_reasons"]
    integrity = parsed["profiler_integrity"]
    for key in (
        "dropped_records",
        "dropped_reasons",
        "skipped_corrupt_lines",
        "missing_ranks",
        "incomplete_window",
        "trace_files_found",
        "kernels_parsed",
        "alignment_confidence",
        "index_rebuilt",
    ):
        assert key in integrity
    assert integrity["dropped_records"] == 3
    assert integrity["kernels_parsed"] == 42

    # Stress byte cap <= 2,048 B with huge degraded/dropped reasons
    for idx in range(200):
        _dfx_trace.record_degraded(f"reason_{idx}", "x" * 100)
        _dfx_trace.record_integrity(dropped_reasons=[f"drop_{idx}_" + "y" * 60])
    big_buf = io.StringIO()
    _dfx_trace.emit_sentinel(stream=big_buf, command="analyze", exit_code=0)
    big_raw = big_buf.getvalue()
    assert len(big_raw.encode("utf-8")) <= 2048
    big_parsed = parse_dfx_trace_sentinel(big_raw)
    assert big_parsed is not None and big_parsed["op_id"] == "op-seam-s1-42"

    # Error sentinel format
    err_buf = io.StringIO()
    secret = "dfx-example-credential-873"
    _dfx_trace.emit_child_error(
        ProfilerQueryError(f"boom query password={secret}"), exit_code=1, stream=err_buf,
    )
    err_doc = json.loads(err_buf.getvalue().strip())
    assert err_doc["schema"] == "mindie-child-error/1"
    assert err_doc["component"] == "mindie_profiler"
    assert err_doc["op_id"] == "op-seam-s1-42"
    assert err_doc["error_type"] == "ProfilerQueryError"
    assert "boom query" in err_doc["message"]
    assert secret not in err_doc["message"]
    assert err_doc["exit_code"] == 1


# ---------------------------------------------------------------------------
# 2. PROF-P0-02 + Overlap O1/O3: storage_locks, campaign_store, cann_abi
# ---------------------------------------------------------------------------


def test_storage_locks_zero_raw_kill0_and_process_exited():
    source = (SRC_PROFILER / "sources" / "storage_locks.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "kill"
            and len(node.args) >= 2
        ):
            arg1 = node.args[1]
            assert not (isinstance(arg1, ast.Constant) and arg1.value == 0), (
                "storage_locks.py must not call os.kill(pid, 0)"
            )

    assert storage_locks.process_exited(0) is True
    assert storage_locks.process_exited(-5) is True
    assert storage_locks.process_exited(os.getpid()) is False

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    assert storage_locks.process_exited(child.pid) is True


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX flock on a closed descriptor")
def test_exclusive_lock_never_yields_true_on_os_error(tmp_path):
    lock_file = tmp_path / ".test.lock"
    lock_file.mkdir()
    regular_file = tmp_path / "regular"
    regular_file.touch()

    _dfx_trace.reset()
    for path in (lock_file, regular_file / ".lock"):
        for require_os in (False, True):
            with storage_locks.exclusive_lock(path, blocking=True, require_os=require_os) as locked:
                assert locked is False

    fd = os.open(regular_file, os.O_RDWR)
    os.close(fd)
    assert storage_locks.try_lock_fd(fd) is False
    reasons = _dfx_trace.get_state()["degraded_reasons"]
    assert any("lock_open_failed" in reason and "IsADirectoryError" in reason for reason in reasons)
    assert any("lock_open_failed" in reason and "NotADirectoryError" in reason for reason in reasons)
    assert any("lock_fd_acquire_failed" in reason and "Bad file descriptor" in reason for reason in reasons)


def test_exclusive_lock_bounded_timeout_and_nonblocking_contention(tmp_path, monkeypatch):
    from mindie_agent.profiler.sources import _dfx_trace
    from mindie_agent.profiler.sources.events import ProfilerLockTimeoutError

    monkeypatch.setenv("MINDIE_DFX_TRACE", "1")
    _dfx_trace.reset()
    lock_file = tmp_path / ".contended.lock"
    holder = _spawn_lock_holder(lock_file)
    try:
        with storage_locks.exclusive_lock(lock_file, blocking=False) as acquired:
            assert acquired is False

        with (
            pytest.raises(ProfilerLockTimeoutError),
            storage_locks.exclusive_lock(
                lock_file, blocking=True, require_os=True, timeout_s=0.08
            ),
        ):
            pytest.fail("must not enter locked body while another process holds the lock")

        state = _dfx_trace.get_state()
        assert state["lock_wait_ms"] > 0.0
        assert state["lock_key"]
        assert str(Path.home()) not in state["lock_key"]
    finally:
        _stop_lock_holder(holder)


@pytest.mark.skipif(sys.platform != "linux", reason="CANN shim compilation requires Linux")
def test_campaign_store_and_cann_abi_enforce_bounded_os_lock_and_host_exec(tmp_path):
    from mindie_agent.profiler.sources.events import ProfilerLockTimeoutError

    # Overlap O3: cann_abi must not invoke subprocess.run directly
    cann_src = (SRC_PROFILER / "capture" / "cann_abi.py").read_text(encoding="utf-8")
    cann_tree = ast.parse(cann_src)
    for node in ast.walk(cann_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subprocess"
            and node.func.attr in {"run", "Popen", "call", "check_call", "check_output"}
        ):
            pytest.fail(f"cann_abi.py must route subprocess.{node.func.attr} via _host_exec")

    # CampaignStore bounded lock timeout on contended .bucket.lock
    store = campaign_store.CampaignStore(tmp_path / "campaign", lock_timeout_s=0.08)
    env_fp = {
        "schema": campaign_store.ENV_SCHEMA,
        "sku": "Ascend910B4",
        "soc_arch": "DAV_2201",
        "cann_version": "8.0",
        "driver_version": "24.1",
        "torch_version": "2.6",
        "torch_npu_version": "2.6",
        "va_commit": "abc123",
        "cache_partition": "default",
    }
    env_id = campaign_store.compute_env_fingerprint_id(env_fp)
    bucket_lock = store._bucket_lock(env_id)
    holder = _spawn_lock_holder(bucket_lock)
    try:
        with pytest.raises(ProfilerLockTimeoutError):
            store.ensure_bucket(env_fp)
    finally:
        _stop_lock_holder(holder)

    # cann_abi bounded lock timeout on contended .cann_abi_build.lock
    cache = tmp_path / "shim_cache"
    cache.mkdir()
    build_lock = cache / cann_abi._BUILD_LOCK_NAME
    install = cann_abi.Cann9Installation(
        cann_root=(tmp_path / "cann"),
        arch_dir=(tmp_path / "cann/aarch64-linux"),
        arch="aarch64",
        version="9.0.0",
        major_version=9,
        minor_version=0,
        innerversion="test-sdk",
        acl_include_dir=(tmp_path / "cann/aarch64-linux/include"),
        mspti_include_dir=(tmp_path / "cann/tools/mspti/include"),
        libascendcl_so=(tmp_path / "cann/aarch64-linux/lib64/libascendcl.so"),
        libmsprofiler_so=(tmp_path / "cann/aarch64-linux/lib64/libmsprofiler.so"),
        libmspti_so=(tmp_path / "cann/tools/mspti/lib64/libmspti.so"),
        msprof_bin=(tmp_path / "cann/tools/profiler/bin/msprof"),
    )
    holder2 = _spawn_lock_holder(build_lock)
    try:
        with pytest.raises(ProfilerLockTimeoutError):
            cann_abi.ensure_capture_shim_binary(install, cache_root=cache, timeout_s=2, lock_timeout_s=0.08, compiler=sys.executable)
    finally:
        _stop_lock_holder(holder2)


# ---------------------------------------------------------------------------
# 3. PROF-P0-03: analyze Loud Fail, degraded fields, CLI exit split
# ---------------------------------------------------------------------------


def _rank0_database(root: Path) -> Path:
    return root / RANK0_ID / "ASCEND_PROFILER_OUTPUT" / "ascend_pytorch_profiler_0.db"


def _corrupt_btree_page(db: Path, page: int, page_size: int) -> None:
    # A SQLite b-tree starts with a one-byte page type. Leave the rest of the
    # database intact so failures occur only when the reader touches this tree.
    with db.open("r+b") as stream:
        stream.seek((page - 1) * page_size + (100 if page == 1 else 0))
        page_type = stream.read(1)
        assert page_type == b"\x0d"  # The fixture table fits on one leaf page.
        stream.seek(-1, os.SEEK_CUR)
        stream.write(b"\x00")


def test_analyze_cli_loud_fail_empty_windows_timeout_and_sentinel(tmp_path, monkeypatch, capsys):
    root = build_run(tmp_path)
    monkeypatch.setenv("MINDIE_DFX_TRACE", "1")
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-analyze-empty")

    # All-empty window -> Loud Fail exit 1 + degraded JSON + sentinel
    rc = cli_main.main(
        [
            "analyze",
            "--root",
            str(root),
            "--rank",
            RANK0_ID,
            "--step-window",
            "99=1000:1060",
            "--full-report",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1, "all-empty analyze must Loud Fail with exit 1"
    report = json.loads(captured.out)
    assert report["degraded"] is True
    assert any(item["code"] == "empty_window" for item in report["degraded_reasons"])
    sentinel = parse_dfx_trace_sentinel(captured.err)
    assert sentinel is not None
    assert sentinel["op_id"] == "op-analyze-empty"
    assert sentinel["exit_code"] == 1
    assert sentinel["degraded"] is True
    assert set(sentinel["phase_timings_ms"]) == {
        "discover",
        "schema_probe",
        "window_read",
        "accounting",
        "enrichment",
        "collective_readiness",
        "report_write",
    }

    # Healthy run on a clean DB does not bleed degraded state from previous failed run!
    clean_dir = tmp_path / "clean_run" / "rank_0"
    clean_dir.mkdir(parents=True)
    clean_db = clean_dir / "ascend_pytorch_profiler_0.db"
    con = sqlite3.connect(clean_db)
    try:
        con.executescript(
            """
            CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE META_DATA (name TEXT, value TEXT);
            CREATE TABLE TASK (
                startNs INTEGER, endNs INTEGER, deviceId INTEGER,
                connectionId INTEGER, globalTaskId INTEGER, streamId INTEGER,
                taskType INTEGER, taskId INTEGER, modelId INTEGER, contextId INTEGER
            );
            CREATE TABLE COMPUTE_TASK_INFO (
                name INTEGER, globalTaskId INTEGER, taskType INTEGER,
                opType INTEGER, blockDim INTEGER, inputShapes INTEGER,
                inputDataTypes INTEGER, inputFormats INTEGER
            );
            INSERT INTO META_DATA VALUES ('SCHEMA_VERSION', '1.2.0');
            INSERT INTO STRING_IDS VALUES (1, 'MatMulV2'), (2, 'MatMul'), (3, 'AI_CORE'), (4, '16,16'), (5, 'BF16'), (6, 'ND');
            INSERT INTO TASK VALUES (1000, 5000, 0, 10, 101, 0, 3, 1, 0, 0);
            INSERT INTO COMPUTE_TASK_INFO VALUES (1, 101, 3, 2, 8, 4, 5, 6);
            """
        )
        con.commit()
    finally:
        con.close()

    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-analyze-ok")
    rc_ok = cli_main.main(
        [
            "analyze",
            "--root",
            str(clean_dir),
            "--full-range",
            "--full-report",
        ]
    )
    cap_ok = capsys.readouterr()
    assert rc_ok == 0
    ok_report = json.loads(cap_ok.out)
    assert ok_report["degraded"] is False
    assert ok_report["degraded_reasons"] == []
    ok_sentinel = parse_dfx_trace_sentinel(cap_ok.err)
    assert ok_sentinel is not None
    assert ok_sentinel["op_id"] == "op-analyze-ok"
    assert ok_sentinel["degraded"] is False
    assert ok_sentinel["profiler_integrity"]["kernels_parsed"] > 0

    # Partial coverage / unresolved string IDs in build_run -> exit 0 with degraded=True
    rc_partial = cli_main.main(
        [
            "analyze",
            "--root",
            str(root),
            "--rank",
            RANK0_ID,
            "--step-window",
            "4=0:60",
            "--full-report",
        ]
    )
    cap_partial = capsys.readouterr()
    assert rc_partial == 0
    partial_report = json.loads(cap_partial.out)
    assert partial_report["degraded"] is True
    partial_codes = {item["code"] for item in partial_report["degraded_reasons"]}
    assert partial_codes & {"partial_window_coverage", "unresolved_string_ids"}
    partial_sentinel = parse_dfx_trace_sentinel(cap_partial.err)
    assert partial_sentinel["degraded"] is True
    assert partial_sentinel["profiler_integrity"]["kernels_parsed"] > 0

# A bounded scan that exceeds the SQLite VM deadline must fail loudly.
    timed = _rank0_database(root)
    with closing(sqlite3.connect(timed)) as con, con:
        con.execute(
            "WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<2000000) "
            "INSERT INTO TASK (globalTaskId,startNs,endNs,deviceId) SELECT 100+i,1000,2000,0 FROM n"
        )
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-analyze-timeout")
    rc_to = cli_main.main([
        "analyze", "--root", str(root), "--rank", RANK0_ID, "--window", "0:60",
        "--query-timeout-s", "0.001", "--full-report",
    ])
    captured_to = capsys.readouterr()
    assert rc_to == 1
    assert captured_to.out == ""
    timeout_doc = json.loads(captured_to.err.splitlines()[0])
    assert timeout_doc["schema"] == "mindie-child-error/1"
    assert "query exceeded" in timeout_doc["message"]
    timeout_trace = parse_dfx_trace_sentinel(captured_to.err)
    assert timeout_trace["op_id"] == "op-analyze-timeout"
    assert timeout_trace["exit_code"] == 1
    assert timeout_trace["degraded"] is True


def test_analyze_elevates_collective_readiness_failure_to_degraded(tmp_path):
    root = build_run(tmp_path)
    db = _rank0_database(root)
    with closing(sqlite3.connect(db)) as con, con:
        con.executescript(
            "CREATE TABLE ENUM_HCCL_TRANSPORT_TYPE(id INTEGER PRIMARY KEY, name TEXT);"
            "INSERT INTO ENUM_HCCL_TRANSPORT_TYPE VALUES(1, 'HCCS');"
        )
        page, = con.execute(
            "SELECT rootpage FROM sqlite_master WHERE name='ENUM_HCCL_TRANSPORT_TYPE'"
        ).fetchone()
        size, = con.execute("PRAGMA page_size").fetchone()
    _corrupt_btree_page(db, page, size)

    report = analyze_mod.analyze_profile(
        root,
        ranks=[RANK0_ID],
        windows=[Window(start_ns=0, end_ns=60_000, step=4, label="step_4")],
    )
    window, = report["window_accounting"]
    assert window["rank_id"] == RANK0_ID
    assert window["observed_event_span_ms"] > 0
    assert report["degraded"] is True
    assert any(item["code"] == "collective_readiness_failed" for item in report["degraded_reasons"])
    readiness = report["collective_readiness"]
    assert readiness["status"] == "error"
    assert readiness["error_type"] == "ProfilerQueryError"
    assert "malformed" in readiness["error"]
    assert readiness["calls"] == []


def test_cli_exit_code_split_and_child_error_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINDIE_DFX_TRACE", "1")
    monkeypatch.setenv("MINDIE_DFX_OP_ID", "op-err-split")

    # Usage error -> exit 2 + mindie-child-error/1 JSON on stderr
    rc_usage = cli_main.main(["--root", str(build_run(tmp_path)), "--rank", RANK0_ID])
    err_usage = capsys.readouterr().err
    assert rc_usage == 2
    usage_lines = [ln for ln in err_usage.splitlines() if ln.strip()]
    err_json = json.loads(usage_lines[0])
    assert err_json["schema"] == "mindie-child-error/1"
    assert err_json["exit_code"] == 2
    assert err_json["op_id"] == "op-err-split"
    assert "explicit" in err_json["message"]

# Real query-budget, schema, filesystem and lock errors all use exit 1.
    root = tmp_path / "run"
    db = _rank0_database(root)
    bad_root = tmp_path / "broken"
    bad_db = _rank0_database(bad_root)
    bad_db.parent.mkdir(parents=True)
    bad_db.write_bytes(b"invalid SQLite file")
    blocker = tmp_path / "not-a-directory"
    blocker.touch()
    cases = [
        (["sql", "--db", str(db), "--query", "SELECT startNs FROM TASK", "--limit", "1"], "1-row limit"),
        (["analyze", "--root", str(bad_root), "--full-range"], "not a database"),
        (["analyze", "--root", str(root), "--rank", RANK0_ID, "--full-range",
          "--output", str(blocker / "report.json")], "filesystem error"),
    ]
    for argv, message in cases:
        rc_fail = cli_main.main(argv)
        err_fail = capsys.readouterr().err
        assert rc_fail == 1, (argv, err_fail)
        doc = json.loads(err_fail.splitlines()[0])
        assert doc["schema"] == "mindie-child-error/1"
        assert doc["exit_code"] == 1
        assert doc["op_id"] == "op-err-split"
        assert message in doc["message"]
        sentinel = parse_dfx_trace_sentinel(err_fail)
        assert sentinel["exit_code"] == 1
        assert sentinel["degraded"] is True


# ---------------------------------------------------------------------------
# 4. PROF-P0-04: bench/timing.py stream isolation Loud Fail
# ---------------------------------------------------------------------------


def test_bench_timing_stream_isolation_failure_raises_no_silent_fallback():
    # With no runtime, stream operations must fail even for explicit CPU smoke.
    runtime = bench_timing.TorchTimingRuntime(None)
    assert runtime.available is False
    assert runtime.current_stream() is None
    with pytest.raises(ProfilerUsageError, match="bench_host_fallback_forbidden"):
        runtime.require_device_timing()
    with pytest.raises(ProfilerQueryError, match=r"npu_stream_isolation_failed: torch\.npu\.Stream"):
        runtime.new_stream()
    with pytest.raises(ProfilerQueryError, match=r"npu_stream_isolation_failed: torch\.npu\.stream"):
        runtime.stream_context("npu:0")

    cpu_smoke = bench_timing.TorchTimingRuntime(None, allow_cpu_smoke=True)
    assert cpu_smoke.require_device_timing() is None
    assert cpu_smoke.source == "perf_counter_host_fallback"
    with pytest.raises(ProfilerQueryError, match="npu_stream_isolation_failed"):
        cpu_smoke.new_stream()


@pytest.mark.live_npu
def test_bench_timing_isolates_a_real_npu_stream():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")

    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    runtime = bench_timing.TorchTimingRuntime(torch)
    runtime.require_device_timing()
    original = runtime.current_stream()
    isolated = runtime.new_stream()
    assert isolated != original
    with runtime.stream_context(isolated):
        assert runtime.current_stream() == isolated
        start, end = runtime.new_event(), runtime.new_event()
        runtime.record(start, isolated)
        assert torch.add(torch.ones(1, device="npu"), 1).item() == 2
        runtime.record(end, isolated)
        runtime.synchronize_event(end)
        assert start.elapsed_time(end) >= 0
    assert runtime.current_stream() == original


# ---------------------------------------------------------------------------
# 5. PROF-P0-05: bench/abi.py honest status & abi_errors
# ---------------------------------------------------------------------------


def test_bench_abi_records_import_and_schema_errors_and_never_hardcodes_ok(tmp_path):
    # Python's real native loader rejects a malformed optional-runtime library.
    library = tmp_path / "libascend_runtime.so"
    library.write_bytes(b"invalid shared object")
    (tmp_path / "torch.py").write_text(
        "import ctypes\nfrom pathlib import Path\n"
        "ctypes.CDLL(str(Path(__file__).with_name('libascend_runtime.so')))\n",
        encoding="utf-8",
    )
    cli = run_owned(ProcessSpec(
        argv=(sys.executable, "-B", "-m", "mindie_agent.profiler.bench.abi"),
        deadline=Deadline.from_timeout(5),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", os.pathsep.join((str(tmp_path), str(REPO_ROOT)))),),
    ))
    assert cli.exit_code == bench_abi._EXIT_UNAVAILABLE, cli
    unavailable = json.loads(cli.stdout)
    assert unavailable["schema"] == bench_abi.ABI_SCHEMA
    assert unavailable["status"] == "torch_npu_unavailable"
    assert library.name in unavailable["reason"]

    operators = bench_abi.inspect_operator_schemas({})
    assert operators["abi_errors"] == []
    assert operators["available"] == []
    assert "npu_quant_matmul" in operators["unavailable"]
    mismatch = bench_abi.run_numeric_canary("vector_add_unit", lambda: math.fsum((1, 1)), 3)
    assert mismatch["name"] == "vector_add_unit"
    assert mismatch["status"] == "mismatch"
    assert mismatch["actual"] == 2.0
    assert mismatch["expected"] == 3
    summary = bench_abi.collect_abi_summary(operators=operators, canaries=[mismatch])
    assert summary["status"] == "degraded"
    assert summary["degraded"] is True
    assert summary["failed_canaries"] == 1
    assert summary["abi_error_count"] == 0


def test_bench_abi_handles_incomplete_and_unregistered_dispatcher_schemas(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch = pytest.importorskip("torch")

    library = torch.library.Library("mindie_shard_abi", "DEF")
    try:
        library.define("npu_quant_matmul(Tensor x, Tensor w) -> Tensor")
        namespace = torch.ops.mindie_shard_abi
        operators = bench_abi.inspect_operator_schemas({"npu": namespace})
    finally:
        library._destroy()
    target, = [row for row in operators["targets"] if row["key"] == "npu_quant_matmul"]
    assert target["available"] is True
    assert target["overloads"] == ["default"]
    assert target["missing_arguments"] == ["pertoken_scale"]
    assert bench_abi.collect_abi_summary(operators=operators)["abi_error_count"] == 1

    # Removing the native registration leaves an already resolved packet
    # in the Python namespace until the library completes its cleanup.
    library = torch.library.Library("mindie_shard_retired_abi", "DEF")
    try:
        library.define("npu_quant_matmul(Tensor x, Tensor w) -> Tensor")
        retired = torch.ops.mindie_shard_retired_abi
        assert retired.npu_quant_matmul.overloads() == ["default"]
        library.m.reset()
        unreadable = bench_abi.inspect_operator_schemas({"npu": retired})
        error, = unreadable["abi_errors"]
        assert error["target"] == "npu_quant_matmul.default"
        assert error["stage"] == "schema"
        assert "default" in error["reason"]
        canaries = bench_abi._canaries(None, unreadable)
        failed, = [row for row in canaries if row["name"] == "schema:npu_quant_matmul"]
        assert failed == {
            "name": "schema:npu_quant_matmul", "status": "failed", "reason": "schema_query_failed",
        }
        summary = bench_abi.collect_abi_summary(operators=unreadable, canaries=canaries)
        assert summary["status"] == "degraded"
        assert summary["failed_canaries"] == 1
    finally:
        library._destroy()

    absent = bench_abi.inspect_operator_schemas({"npu": retired})
    assert "npu_quant_matmul" in absent["unavailable"]
    assert absent["abi_errors"] == []

    # CUDA memory discovery really fails for the CPU test runtime.
    memory = bench_abi.measure_memory(torch.cuda)
    assert memory["measured"] is False
    assert memory["free_bytes"] is None
    assert memory["total_bytes"] is None
    assert memory["missing"] == [memory["error"]]


@pytest.mark.live_npu
def test_bench_abi_inspects_real_npu_runtime_and_reports_a_broken_optional_import(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torch_npu = pytest.importorskip("torch_npu")

    optional = tmp_path / "flash_attn_npu.py"
    optional.write_text(
        "import ctypes\nfrom pathlib import Path\n"
        "ctypes.CDLL(str(Path(__file__).with_name('libmissing_flash_attention.so')))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    env = {**os.environ, "LOCAL_RANK": os.environ.get("LOCAL_RANK", "0")}
    receipt = bench_abi.build_abi_receipt(environ=env, torch=torch, torch_npu=torch_npu)
    assert receipt["status"] == "degraded"
    assert receipt["degraded"] is True
    assert receipt["optional_imports"]["flash_attn_npu"]["status"] == "error"
    assert any(item["target"] == "flash_attn_npu" and item["stage"] == "import"
               for item in receipt["abi_errors"])
    assert receipt["device_facts"]["memory"]["measured"] is True
    assert receipt["device_facts"]["memory"]["total_bytes"] > 0
    vector_add, = [row for row in receipt["canaries"] if row["name"] == "vector_add_unit"]
    assert vector_add["status"] == "ok"
    assert vector_add["actual"] == vector_add["expected"] == 2.0


# ---------------------------------------------------------------------------
# 6. Strict incremental trace parsing
# ---------------------------------------------------------------------------


def test_trace_stream_rejects_corruption_without_legacy_replay(tmp_path):
    from mindie_agent.profiler.sources import _dfx_trace

    assert not hasattr(sources_trace_stream, "_MAX_LEGACY_REPLAY_BYTES")
    assert not hasattr(sources_trace_stream, "_stream_with_legacy_replay")
    corrupt_trace = tmp_path / "corrupt.json"
    corrupt_trace.write_text(
        '[{"name":"k0","ph":"X","ts":1,"dur":1,"args":{"v":invalid}},'
        '{"name":"k1","ph":"X","ts":2,"dur":1}]\n',
        encoding="utf-8",
    )
    with pytest.raises(ProfilerSchemaError, match="invalid JSON trace"):
        list(sources_trace_stream.iter_trace_events(corrupt_trace))

    # Ignored top-level fields (e.g. huge systemTraceEvents) are skipped incrementally without materialization.
    obj_with_ignored = tmp_path / "obj_ignored.json"
    obj_with_ignored.write_text(
        '{"systemTraceEvents": "' + ("x" * 200_000) + '", '
        '"metadata": {"nested": [1, 2, {"k": "v"}], "flag": true}, '
        '"traceEvents": [{"name":"ev1","ph":"X","ts":1,"dur":2}]}\n',
        encoding="utf-8",
    )
    obj_rows = list(
        sources_trace_stream.iter_trace_events(obj_with_ignored, chunk_bytes=4096, max_value_bytes=8192)
    )
    assert [r["name"] for r in obj_rows] == ["ev1"]

    # Oversized single event exceeds max_value_bytes and fails loudly with ProfilerQueryError.
    giant_ev = tmp_path / "giant_event.json"
    giant_ev.write_text('[{"name": "' + ("y" * 20_000) + '"}]\n', encoding="utf-8")
    with pytest.raises(ProfilerQueryError, match="byte bound"):
        list(sources_trace_stream.iter_trace_events(giant_ev, chunk_bytes=4096, max_value_bytes=8192))

    _dfx_trace.reset()
    small_mixed = tmp_path / "small_mixed.json"
    small_mixed.write_text('[{"name":"ok_a"}, 123, {"name":"ok_b"}]\n', encoding="utf-8")
    fallback_rows = list(sources_trace_stream.iter_trace_events(small_mixed))
    assert [r["name"] for r in fallback_rows] == ["ok_a", "ok_b"]
    fb_state = _dfx_trace.get_state()
    assert fb_state["degraded"] is True
    assert fb_state["profiler_integrity"]["dropped_records"] >= 1


# ---------------------------------------------------------------------------
# 7. Gate-7 DFX: sql.py, analyze_windows.py, subgraph_runtime.py, timing_ring.py
# ---------------------------------------------------------------------------


def test_sql_string_ids_map_loud_fails_on_corrupt_db_and_empty_when_absent(tmp_path):
    db = tmp_path / "capture.db"
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE TASK (startNs INTEGER)")
        assert sql_mod.string_ids_map(con) == {}
        con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute("INSERT INTO STRING_IDS VALUES (25, 'MatMul')")
        assert sql_mod.string_ids_map(con) == {25: "MatMul"}
        page_size, = con.execute("PRAGMA page_size").fetchone()
        page, = con.execute("SELECT rootpage FROM sqlite_master WHERE name='STRING_IDS'").fetchone()

    _corrupt_btree_page(db, page, page_size)
    with (
        closing(sqlite3.connect(db)) as con,
        pytest.raises(ProfilerQueryError, match="STRING_IDS query failed:.*malformed") as error,
    ):
        sql_mod.string_ids_map(con)
    assert isinstance(error.value.__cause__, sqlite3.DatabaseError)


def test_analyze_windows_corrupt_db_loud_fails_vs_missing_table(tmp_path):
    root = build_run(tmp_path)
    missing = analyze_windows.format_missing_window_error(root, [RANK0_ID])
    assert "explicit" in missing
    assert "No native STEP_TIME / ProfilerStep# markers were found" in missing
    assert "--full-range" in missing

    corrupt = _rank0_database(root)
    corrupt.write_bytes(b"NOT A VALID SQLITE DATABASE!!!")
    with pytest.raises(ProfilerSchemaError, match="not a database"):
        analyze_mod.analyze_profile(root, ranks=[RANK0_ID], auto_step=True)
    with pytest.raises(ProfilerSchemaError, match="not a database"):
        guidance = analyze_windows.format_missing_window_error(root, [RANK0_ID])
        pytest.fail(f"Corrupt SQLite capture produced usage guidance: {guidance}")


def test_subgraph_same_outputs_reraises_runtime_faults(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    pytest.importorskip("torch")
    from tests.gates.isolated_python import check_in_fresh_python

    check_in_fresh_python(
        "from tests.profiler.test_dfx_locks_and_streaming import _check_output_faults; _check_output_faults()"
    )


def _check_output_faults():
    import torch

    cpu = torch.ones(2, dtype=torch.bfloat16)
    without_storage = torch.empty(2, dtype=torch.bfloat16, device="meta")
    with pytest.raises(RuntimeError, match="device"):
        subgraph_runtime._same_outputs(cpu, without_storage, torch)

    assert subgraph_runtime._same_outputs(cpu, torch.ones(3, dtype=cpu.dtype), torch) is False
    assert subgraph_runtime._same_outputs(cpu, torch.ones(2, dtype=torch.float16), torch) is False
    assert subgraph_runtime._same_outputs(cpu, cpu.clone(), torch) is True


def test_timing_ring_records_degraded_on_device_query_errors(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch = pytest.importorskip("torch")
    _dfx_trace.reset()

    # torch.cuda is a real implementation of the device property protocol.
    # This ordinal is invalid even on a host with accelerators.
    assert timing_ring.resolve_l2_bytes(sku="DAV_2201", torch_npu=torch.cuda, ordinal=65535) == 96 * timing_ring.MIB
    assert timing_ring._observed_clock_mhz(None) is None
    state = _dfx_trace.get_state()
    assert state["degraded"] is True
    assert any("timing_ring_device_properties_failed" in reason for reason in state["degraded_reasons"])
