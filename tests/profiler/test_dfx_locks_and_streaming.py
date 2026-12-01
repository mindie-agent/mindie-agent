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
import errno
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mindie_agent.core.dfx_trace import parse_dfx_trace_sentinel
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
from mindie_agent.profiler.sources import events as events_mod
from mindie_agent.profiler.sources import sources_trace_stream, storage_locks
from mindie_agent.profiler.sources import sql as sql_mod
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerSchemaError, Window
from tests.profiler.test_profiler_core import RANK0_ID, build_run

analyze_mod = importlib.import_module('mindie_agent.profiler.analyze.analyze')
cli_main = importlib.import_module('mindie_agent.profiler.cli.main')

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PROFILER = REPO_ROOT / "mindie_agent" / "profiler"

_LOCK_HOLDER_SCRIPT = """
import sys
from pathlib import Path
from mindie_agent.profiler.sources.storage_locks import exclusive_lock

with exclusive_lock(Path(sys.argv[1]), blocking=True, require_os=True):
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


def test_exclusive_lock_never_yields_true_on_os_error(tmp_path, monkeypatch):
    lock_file = tmp_path / ".test.lock"

    def deny_open(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(storage_locks.os, "open", deny_open)
    for require_os in (False, True):
        with storage_locks.exclusive_lock(lock_file, blocking=True, require_os=require_os) as locked:
            assert locked is False, "exclusive_lock must NEVER yield True when os.open fails"

    monkeypatch.undo()

    def fail_os_lock(*_args, **_kwargs):
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(storage_locks, "_os_lock", fail_os_lock)
    for require_os in (False, True):
        with storage_locks.exclusive_lock(lock_file, blocking=True, require_os=require_os) as locked:
            assert locked is False, "exclusive_lock must NEVER yield True when _os_lock fails"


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


def test_campaign_store_and_cann_abi_enforce_bounded_os_lock_and_host_exec(tmp_path, monkeypatch):
    from mindie_agent.profiler.sources.events import ProfilerLockTimeoutError

    monkeypatch.setattr(sys, "platform", "linux")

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
        cann_root=Path("/opt/fake-cann"),
        arch_dir=Path("/opt/fake-cann/aarch64-linux"),
        arch="aarch64",
        version="9.0.0",
        major_version=9,
        minor_version=0,
        innerversion="fake",
        acl_include_dir=Path("/opt/fake-cann/aarch64-linux/include"),
        mspti_include_dir=Path("/opt/fake-cann/tools/mspti/include"),
        libascendcl_so=Path("/opt/fake-cann/aarch64-linux/lib64/libascendcl.so"),
        libmsprofiler_so=Path("/opt/fake-cann/aarch64-linux/lib64/libmsprofiler.so"),
        libmspti_so=Path("/opt/fake-cann/tools/mspti/lib64/libmspti.so"),
        msprof_bin=Path("/opt/fake-cann/tools/profiler/bin/msprof"),
    )
    holder2 = _spawn_lock_holder(build_lock)
    try:
        with pytest.raises(ProfilerLockTimeoutError):
            cann_abi.ensure_capture_shim_binary(install, cache_root=cache, timeout_s=0.08)
    finally:
        _stop_lock_holder(holder2)


# ---------------------------------------------------------------------------
# 3. PROF-P0-03: analyze Loud Fail, degraded fields, CLI exit split
# ---------------------------------------------------------------------------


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

    # query_timeout limitation in report -> Loud Fail exit 1
    fake_timeout_report = dict(ok_report)
    fake_timeout_report["limitations"] = [
        {"code": "query_timeout", "scope": "rank_0", "detail": "timed out", "severity": "high"}
    ]
    monkeypatch.setattr(analyze_mod, "analyze_profile", lambda *_a, **_kw: fake_timeout_report)
    rc_to = cli_main.main(["analyze", "--root", str(root), "--full-range", "--full-report"])
    cap_to = capsys.readouterr()
    assert rc_to == 1
    assert json.loads(cap_to.out)["schema_version"] == ok_report["schema_version"]


def test_analyze_elevates_collective_readiness_failure_to_degraded(tmp_path, monkeypatch):
    root = build_run(tmp_path)
    from mindie_agent.profiler.analyze import collective_readiness

    def boom(*_args, **_kwargs):
        raise ProfilerQueryError("readiness db locked")

    monkeypatch.setattr(collective_readiness, "read_collective_readiness", boom)
    report = analyze_mod.analyze_profile(
        root,
        ranks=[RANK0_ID],
        windows=[Window(start_ns=0, end_ns=60_000, step=4, label="step_4")],
    )
    assert report["degraded"] is True
    assert any(item["code"] == "collective_readiness_failed" for item in report["degraded_reasons"])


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

    # Query/Lock/Schema/OS errors -> exit 1 + mindie-child-error/1 JSON + sentinel
    from mindie_agent.profiler.sources.events import ProfilerLockTimeoutError

    for exc_factory in (
        lambda: ProfilerQueryError("row limit exceeded"),
        lambda: ProfilerSchemaError("corrupt schema"),
        lambda: ProfilerLockTimeoutError("lock timeout"),
        lambda: OSError(errno.EIO, "disk io error"),
    ):
        monkeypatch.setattr(
            cli_main,
            "_run_analyze",
            lambda _rest, _make=exc_factory: (_ for _ in ()).throw(_make()),
        )
        rc_fail = cli_main.main(["analyze", "--root", str(tmp_path)])
        err_fail = capsys.readouterr().err
        assert rc_fail == 1
        lines = [ln for ln in err_fail.splitlines() if ln.strip()]
        doc = json.loads(lines[0])
        assert doc["schema"] == "mindie-child-error/1"
        assert doc["exit_code"] == 1
        assert doc["op_id"] == "op-err-split"
        sentinel = parse_dfx_trace_sentinel(err_fail)
        assert sentinel is not None and sentinel["exit_code"] == 1


# ---------------------------------------------------------------------------
# 4. PROF-P0-04: bench/timing.py stream isolation Loud Fail
# ---------------------------------------------------------------------------


def test_bench_timing_stream_isolation_failure_raises_no_silent_fallback():
    sentinel_stream = object()

    class BrokenNpu:
        def Event(self, enable_timing=False):
            return SimpleNamespace()

        def Stream(self):
            raise RuntimeError("aclrtCreateStream failed")

        def current_stream(self):
            return sentinel_stream

        def stream(self, _s):
            raise RuntimeError("aclrtSetStream failed")

    runtime = bench_timing.TorchTimingRuntime(SimpleNamespace(npu=BrokenNpu()))
    with pytest.raises(ProfilerQueryError, match="npu_stream_isolation_failed"):
        runtime.new_stream()
    with pytest.raises(ProfilerQueryError, match="npu_stream_isolation_failed"):
        runtime.stream_context(sentinel_stream)

    # S2A P1-4: missing Stream or missing stream() context API MUST raise ProfilerQueryError (never fall back).
    class EventOnlyNpu:
        def Event(self, enable_timing=False):
            return SimpleNamespace()

        def current_stream(self):
            return sentinel_stream

    event_only_rt = bench_timing.TorchTimingRuntime(SimpleNamespace(npu=EventOnlyNpu()))
    with pytest.raises(ProfilerQueryError, match="torch\\.npu\\.Stream"):
        event_only_rt.new_stream()
    with pytest.raises(ProfilerQueryError, match="torch\\.npu\\.stream"):
        event_only_rt.stream_context(sentinel_stream)


# ---------------------------------------------------------------------------
# 5. PROF-P0-05: bench/abi.py honest status & abi_errors
# ---------------------------------------------------------------------------


def test_bench_abi_records_import_and_schema_errors_and_never_hardcodes_ok(monkeypatch):
    class FakeNpu:
        def set_device(self, _ordinal):
            return None

        def get_device_properties(self, _ordinal):
            return SimpleNamespace(
                name="Ascend910B4",
                cube_core_num=24,
                vector_core_num=48,
                clock_rate=1800,
                total_memory=64 * bench_abi.GIB,
                l2_cache_size=96 * bench_abi.MIB,
            )

        def mem_get_info(self):
            return (24 * bench_abi.GIB, 64 * bench_abi.GIB)

    class BrokenOverload:
        @property
        def _schema(self):
            raise RuntimeError("C++ schema lookup segfault guard")

    class BrokenPacket:
        def overloads(self):
            return ["default"]

        default = BrokenOverload()

    fake_npu = FakeNpu()
    fake_torch = SimpleNamespace(
        __version__="2.6.0",
        npu=fake_npu,
        ops=SimpleNamespace(npu=SimpleNamespace(npu_quant_matmul=BrokenPacket())),
    )

    real_import = bench_abi.importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "vllm_ascend":
            raise ImportError("libhccl.so: undefined symbol: foo")
        if name in {"fla_npu", "flash_attn_npu", "vllm_ascend.platform"}:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(bench_abi.importlib, "import_module", fake_import)
    receipt = bench_abi.build_abi_receipt(
        environ={bench_abi.LOCAL_RANK_ENV: "0"},
        torch=fake_torch,
        torch_npu=fake_npu,
        resolver=lambda _ord: 0,
    )
    assert receipt["status"] == "degraded"
    assert receipt["degraded"] is True
    targets = {item["target"] for item in receipt["abi_errors"]}
    assert "vllm_ascend" in targets
    assert "npu_quant_matmul.default" in targets

    # S2A P1-5: mem_get_info failure and numerical canary mismatch MUST flip status='degraded' + abi_errors.
    def fake_import_absent_opt(name, *args, **kwargs):
        if name in {"vllm_ascend", "fla_npu", "flash_attn_npu", "vllm_ascend.platform"}:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(bench_abi.importlib, "import_module", fake_import_absent_opt)

    class FailingMemNpu(FakeNpu):
        def mem_get_info(self):
            raise RuntimeError("aclrtGetMemInfo error 507018")

    fail_mem_npu = FailingMemNpu()
    mem_receipt = bench_abi.build_abi_receipt(
        environ={bench_abi.LOCAL_RANK_ENV: "0"},
        torch=SimpleNamespace(__version__="2.6.0", npu=fail_mem_npu, ops=SimpleNamespace(npu=SimpleNamespace())),
        torch_npu=fail_mem_npu,
        resolver=lambda _ord: 0,
    )
    assert mem_receipt["status"] == "degraded"
    assert mem_receipt["degraded"] is True
    assert any(item["target"] == "mem_get_info" for item in mem_receipt["abi_errors"])

    # Numerical canary mismatch also flips status='degraded' while absent optional ops stay non-errors.
    class _Scalar:
        def __init__(self, v):
            self._v = v

        def item(self):
            return self._v

    healthy_npu = FakeNpu()
    mismatch_torch = SimpleNamespace(
        __version__="2.6.0",
        npu=healthy_npu,
        float32="float32",
        ones=lambda *_a, **_kw: _Scalar(1.0),
        add=lambda _a, _b: _Scalar(99.0),
        ops=SimpleNamespace(npu=SimpleNamespace()),
    )
    canary_receipt = bench_abi.build_abi_receipt(
        environ={bench_abi.LOCAL_RANK_ENV: "0"},
        torch=mismatch_torch,
        torch_npu=healthy_npu,
        resolver=lambda _ord: 0,
    )
    assert canary_receipt["status"] == "degraded"
    assert canary_receipt["degraded"] is True
    assert any(item["target"] == "canary:vector_add_unit" for item in canary_receipt["abi_errors"])
    assert not any("schema:" in item["target"] for item in canary_receipt["abi_errors"])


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


def test_sql_string_ids_map_loud_fails_on_corrupt_db_and_empty_when_absent():
    # Absent STRING_IDS -> {}
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE TASK (startNs INTEGER)")
        assert sql_mod.string_ids_map(con) == {}
    finally:
        con.close()

    # Corrupt DB / DatabaseError -> Loud Fail ProfilerQueryError (NOT {})
    class CorruptConn:
        def execute(self, _sql, *_args):
            raise sqlite3.DatabaseError("database disk image is malformed")

    with pytest.raises(ProfilerQueryError, match="malformed"):
        sql_mod.string_ids_map(CorruptConn())  # type: ignore[arg-type]


def test_analyze_windows_corrupt_db_loud_fails_vs_missing_table(tmp_path, monkeypatch):
    # Real corrupt DB file on disk -> Loud Fail ProfilerSchemaError
    corrupt_dir = tmp_path / "rank_0" / "ASCEND_PROFILER_OUTPUT"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "ascend_pytorch_profiler_0.db").write_bytes(b"NOT A VALID SQLITE DATABASE!!!")
    with pytest.raises(ProfilerSchemaError, match="not a database"):
        analyze_mod.analyze_profile(tmp_path, auto_step=True)

    # Missing optional table ("no such table") -> degrades cleanly without crashing
    monkeypatch.setattr(
        analyze_windows,
        "inventory_profile",
        lambda *_a, **_kw: {"ranks": [{"native_step_windows": []}]},
    )
    msg = analyze_windows.format_missing_window_error(tmp_path)
    assert "explicit" in msg

    # A schema failure raised by inventory must propagate through the usage guidance path.
    monkeypatch.setattr(
        analyze_windows,
        "inventory_profile",
        lambda *_a, **_kw: (_ for _ in ()).throw(ProfilerSchemaError("database disk image is malformed")),
    )
    with pytest.raises(ProfilerSchemaError, match="malformed"):
        analyze_windows.format_missing_window_error(tmp_path)


def test_subgraph_same_outputs_reraises_runtime_faults():
    class Shaped:
        def __init__(self, shape, dtype="bf16"):
            self.shape = shape
            self.dtype = dtype

    def crash(*_args, **_kwargs):
        raise RuntimeError("ACL NPU device crash")

    torch_crash = SimpleNamespace(allclose=crash)
    with pytest.raises(RuntimeError, match="ACL NPU device crash"):
        subgraph_runtime._same_outputs(Shaped((2,)), Shaped((2,)), torch_crash)

    # Shape/dtype mismatch still returns False
    assert subgraph_runtime._same_outputs(Shaped((2,)), Shaped((3,)), torch_crash) is False
    assert subgraph_runtime._same_outputs(Shaped((2,), "bf16"), Shaped((2,), "fp16"), torch_crash) is False


def test_timing_ring_records_degraded_on_device_query_errors():
    from mindie_agent.profiler.sources import _dfx_trace

    _dfx_trace.reset()

    class BrokenProps:
        def get_device_properties(self, _ordinal):
            raise RuntimeError("device query failed")

        def npu_get_clock_rate(self):
            raise RuntimeError("clock query failed")

    assert timing_ring.resolve_l2_bytes(None, sku="DAV_2201", torch_npu=BrokenProps()) == 96 * timing_ring.MIB
    assert timing_ring._observed_clock_mhz(BrokenProps()) is None
    state = _dfx_trace.get_state()
    assert state["degraded"] is True
    assert len(state["degraded_reasons"]) >= 2
