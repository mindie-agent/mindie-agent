# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Behavioral contract tests for PROF-G2 v0.2.0 CLI completion and safety locks.

[Role]
  Verify main CLI completion (`memory`, `capture http`, `aclgraph`, `camodel`),
  removed standalone `-m` entries, flag aliases (`--remote-root`, `--max-rows`,
  `--base-*`/`--cand-*`, `--shim-lru-max`), `compare` exit codes 3/4, `analyze`/
  `correlate` fail-fast exit 2 on absent explicit windows, triple read-only
  SQLite lock across `sql`/`analyze`/`correlate`, and zero-`ijson` `--help`.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import shutil
import socket
import socketserver
import sqlite3
import struct
import sys
import threading
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pathlib import Path as _ArchivePath
from shlex import quote

import mindie_agent.profiler as mindie_profiler
import pytest
import pytest as _archive_pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler import __main__ as cli_main
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.capture import cann_abi, collect, framework_capture, native_capture_shm
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerQueryError, Window
from mindie_agent.profiler.sources.sources_db_schema import _connect as analyze_db_connect
from mindie_agent.profiler.sources.sql import open_readonly, run_sql

SOURCE_RANK0 = Path(__file__).parent / "fixtures" / "profiler_core" / "rank_0"
SCENE = {
    "framework": "vllm-ascend",
    "phase": "decode",
    "tp": 1,
    "dp": 1,
    "graph_mode": "eager",
    "clock_domain": "aligned_syscnt",
    "input_signature": "prof-g2-cli-contract",
    "runtime": {"soc": "Ascend910B4", "framework": {"torch_npu": "2.10.0.post4"}},
    "device": {"card": 0, "host": "a3-165"},
    "model": "test-mlp",
    "shape": [8, 1024],
    "dtype": "float32",
}


def _posix_executable(directory: Path, name: str, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o700)
    return path


def _write_cann_tree(root: Path, *, version: str = "9.2.1") -> cann_abi.Cann9Installation:
    """Create the install layout read by discovery, with test-owned ABI libraries."""
    arch_dir = root / "aarch64-linux"
    files = {
        arch_dir / "ascend_toolkit_install.info": f"version={version}\narch=aarch64\ninnerversion=V100\n",
        arch_dir / "include/acl/acl_rt.h": "void aclrtApiInjectionSetFunc(void);\n",
        arch_dir / "include/acl/acl_prof.h": "#define ACL_PROF_AICORE_SHAPE 1\n",
        root / "tools/mspti/include/mspti.h": "/* ABI probe fixture */\n",
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return cann_abi.discover_cann9(root)


def _build_shared_library(cc: str, output: Path, symbols: tuple[str, ...]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_suffix(".c")
    source.write_text("".join(f"void {name}(void) {{}}\n" for name in symbols), encoding="utf-8")
    result = run_owned(ProcessSpec(
        (cc, "-shared", "-fPIC", str(source), "-o", str(output)), Deadline.from_timeout(10),
    ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")


def _install_capture_probe_libraries(cc: str, install: cann_abi.Cann9Installation) -> None:
    _build_shared_library(cc, install.libascendcl_so, ("aclrtApiInjectionSetFunc", "aclrtApiInjectionGetFunc"))
    _build_shared_library(cc, install.libmspti_so, (
        "msptiSubscribe", "msptiUnsubscribe", "msptiActivityRegisterCallbacks",
        "msptiActivityEnable", "msptiActivityDisable", "msptiActivityGetNextRecord",
        "msptiActivityFlushAll", "msptiGetTimestamp",
    ))


def _install_compiler_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, name: str = "gcc", isolated: bool = False,
) -> tuple[Path, Path]:
    """Build a loadable CPU library at the compiler's requested output path."""
    cc = shutil.which("gcc")
    if cc is None:
        pytest.skip("gcc is required to build the CPU test libraries")
    source = tmp_path / "cpu_shim.c"
    source.write_text("int mindie_test_shim(void) { return 17; }\n", encoding="utf-8")
    log = tmp_path / "compiler.log"
    compiler = _posix_executable(tmp_path / "bin", name, f"""
set -eu
printf '%s\\n' "$*" >> {quote(str(log))}
while [ "$1" != "-o" ]; do shift; done
shift
/bin/sleep "${{MINDIE_TEST_COMPILER_DELAY:-0}}"
exec {quote(cc)} -B{quote(str(Path(cc).parent) + "/")} -shared -fPIC {quote(str(source))} -o "$1"
""")
    monkeypatch.delenv("MINDIE_TEST_COMPILER_DELAY", raising=False)
    monkeypatch.setenv("PATH", str(compiler.parent), prepend=None if isolated else os.pathsep)
    return compiler, log


def _write_cpu_capture_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("MINDIE_LEASE_OWNER", "pytest-cpu-capture")
    path = tmp_path / "capture-lease.json"
    path.write_text(json.dumps({
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "cpu-capture-test",
        "fence_token": 1,
        "coordination_epoch": 1,
        "owner": "pytest-cpu-capture",
        "state": "active",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
        "resources_released": False,
        "receipt_unconfirmed": False,
        "allowed_phy_ids": [4],
        "ascend_rt_visible_devices": "4",
    }), encoding="utf-8")
    return path


def _install_idle_npu_smi(directory: Path) -> None:
    info = """| NPU ID | Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |
| | | Bus-Id | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
+======================+
| 0 | Ascend950DT | OK | 400.0 47 0 / 0 |
| | | NA | 0 0 / 0 4901 / 98304 |
+======================+
| No running processes found in NPU 0 |"""
    _posix_executable(directory, "npu-smi", f"""
case "$*" in
    info) printf '%s\\n' {quote(info)};;
    'info -m') printf '%s\\n' '0 0 0 4';;
    *) exit 2;;
esac
""")


@contextmanager
def _observe_read_offsets(path: Path):
    offsets: list[int] = []
    previous = sys.getprofile()

    def observe(_frame, event, function):
        if event == "c_return" and getattr(function, "__name__", "") == "read":
            handle = getattr(function, "__self__", None)
            if getattr(handle, "name", None) == str(path):
                offsets.append(os.lseek(handle.fileno(), 0, os.SEEK_CUR))

    sys.setprofile(observe)
    try:
        yield offsets
    finally:
        sys.setprofile(previous)


def _write_safetensors(path: Path, entries: list[tuple[str, str, list[int], int]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, dtype, shape, size in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)


def _create_minimal_profiler_db(path: Path) -> Path:
    con = sqlite3.connect(path)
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
    return path


class _HttpCaptureHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.server.requests.append(self.path)
        if self.server.drop_connection:
            self.connection.close()
            return
        if self.server.delay > 0:
            time.sleep(self.server.delay)
        body = self.server.body
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body) + self.server.missing_body_bytes))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def log_message(self, *_args: object) -> None:
        pass


class _LoopbackServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = int(self.server_address[1])

    def get_request(self):
        connection, address = super().get_request()
        self.connections.append(address)
        return connection, address


@pytest.fixture
def http_server():
    srv = _LoopbackServer(("127.0.0.1", 0), _HttpCaptureHandler)
    srv.daemon_threads = True
    srv.requests = []
    srv.connections = []
    srv.status = 200
    srv.delay = 0.0
    srv.drop_connection = False
    srv.body = b'{"ok":true}'
    srv.missing_body_bytes = 0
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_public_exports_and_removed_standalone_cli_entries():
    for symbol in ("start_profile", "stop_profile"):
        assert symbol in mindie_profiler.__all__
        assert callable(getattr(mindie_profiler, symbol))
    for mod in (collect, framework_capture):
        assert not hasattr(mod, "main")
        assert not hasattr(mod, "build_parser")


def test_capture_http_three_state_honesty_single_shot(http_server, capsys):
    endpoint = f"http://127.0.0.1:{http_server.server_port}"

    # 1. Explicit 2xx -> completed, exit 0
    assert cli_main.main(["capture", "http", "start", "--endpoint", endpoint, "--execution-id", "e1"]) == 0
    ok_doc = json.loads(capsys.readouterr().out)
    assert ok_doc["schema_version"] == "mindie-profiler-http-capture/1"
    assert ok_doc["status"] == "completed"
    assert ok_doc["request_dispatched"] is True
    assert ok_doc["retry_forbidden"] is True
    assert ok_doc["http_status"] == 200
    assert http_server.requests == ["/start_profile"]

    # 2. Explicit non-2xx -> failed, request_dispatched=True, exit 1
    http_server.status = 503
    assert cli_main.main(["capture", "http", "stop", "--endpoint", endpoint, "--execution-id", "e2"]) == 1
    rej_doc = json.loads(capsys.readouterr().out)
    assert rej_doc["status"] == "failed"
    assert rej_doc["request_dispatched"] is True
    assert rej_doc["http_status"] == 503
    assert http_server.requests == ["/start_profile", "/stop_profile"]

    # 3. Post-dispatch timeout -> unknown, request_dispatched=True, retry_forbidden=True, exit 11, exactly 1 request!
    http_server.status = 200
    http_server.delay = 0.4
    before = len(http_server.requests)
    assert cli_main.main(
        ["capture", "http", "start", "--endpoint", endpoint, "--execution-id", "e3", "--timeout-s", "0.05"]
    ) == 11
    unk_doc = json.loads(capsys.readouterr().out)
    assert unk_doc["schema_version"] == "mindie-profiler-http-capture/1"
    assert unk_doc["status"] == "unknown"
    assert unk_doc["request_dispatched"] is True
    assert unk_doc["retry_forbidden"] is True
    assert unk_doc["reconcile"] is not None
    assert len(http_server.requests) == before + 1

    # 4. Post-dispatch socket drop / EOF -> unknown, exit 11, 0 retries
    http_server.delay = 0.0
    http_server.drop_connection = True
    before = len(http_server.requests)
    assert cli_main.main(["capture", "http", "stop", "--endpoint", endpoint, "--execution-id", "e4"]) == 11
    eof_doc = json.loads(capsys.readouterr().out)
    assert eof_doc["status"] == "unknown"
    assert eof_doc["request_dispatched"] is True
    assert eof_doc["retry_forbidden"] is True
    assert len(http_server.requests) == before + 1

    # 5. Pre-dispatch failure (connect refused) -> failed, request_dispatched=False, exit 1
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        rc = cli_main.main(
            ["capture", "http", "start", "--endpoint", f"http://127.0.0.1:{closed_port}", "--timeout-s", "0.5"]
        )
    ref_doc = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert ref_doc["status"] == "failed"
    assert ref_doc["request_dispatched"] is False


def test_capture_http_short_content_length_is_unknown(http_server, capsys):
    http_server.body = b'{"status":"ok"'
    http_server.missing_body_bytes = 1
    assert cli_main.main([
        "capture", "http", "start", "--endpoint", f"http://127.0.0.1:{http_server.server_port}",
        "--execution-id", "audit-truncated", "--timeout-s", "0.5",
    ]) == 11
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["outcome"] == "unknown"
    assert receipt["request_dispatched"] is True
    assert receipt["retry_forbidden"] is True
    assert http_server.requests == ["/start_profile"]


def test_capture_shim_lru_max_flag_accepted():
    from mindie_agent.profiler.cli.capture import build_capture_parser

    ns = build_capture_parser().parse_args(["--shim-lru-max", "8", "--attach", "sess1"])
    assert ns.shim_lru_max == 8
    assert cli_main.main(["capture", "--shim-lru-max", "0", "--attach", "sess1"]) == 2


def test_aclgraph_t0_cli_subcommands_compact_and_rejects_legacy_shim(capsys):
    for bad in (
        ["aclgraph", "--tool", "aclgraph_sq_budget"],
        ["aclgraph", "--args-json", "{}"],
        ["aclgraph", "sq-budget", "--tool=foo"],
    ):
        assert cli_main.main(bad) == 2
        assert "retired" in capsys.readouterr().err

    region = {
        "name": "collapse",
        "nodes": [
            {"id": "a", "stream_id": 0, "start_us": 0, "duration_us": 10},
            {"id": "b", "stream_id": 0, "start_us": 10, "duration_us": 10},
        ],
    }
    cases = [
        (["aclgraph", "diagnose", "--region-json", json.dumps(region)], "A1", "code"),
        (["aclgraph", "diagnose", "--op-count", "100", "--graph-breaks", "2", "--eager-ms", "10", "--replay-ms", "8"], "degraded", "st"),
        (["aclgraph", "sq-budget", "--op-count", "2400", "--sq-limit", "2048"], True, "ovf"),
        (["aclgraph", "superkernel", "--static-decode", "--capturable-ops"], 1, "eligible"),
        (["aclgraph", "launch-floor", "--mode", "full", "--op-count", "100", "--device-us", "100.0"], "host", "bnd"),
    ]
    for argv, expected, key in cases:
        assert cli_main.main(argv) == 0
        raw = capsys.readouterr().out.strip()
        assert len(raw.encode("utf-8")) <= 250, f"output exceeded 250B: {raw}"
        doc = json.loads(raw)
        assert doc[key] == expected


@_archive_pytest.mark.archive_integration
@_archive_pytest.mark.skipif(not (_ArchivePath(__file__).parent / "fixtures" / "profiler_core").exists(), reason='stripped Tier-3 archive fixture: fixtures/profiler_core')
def test_cli_flag_aliases_and_mandatory_window_fail_fast(tmp_path, capsys):
    # 1. analyze & correlate fail-fast exit 2 when no explicit window / --full-range / --auto-step is provided
    assert cli_main.main(["analyze", "--remote-root", str(SOURCE_RANK0)]) == 2
    assert capsys.readouterr().err

    db_dir = tmp_path / "rank_0"
    db_dir.mkdir()
    db_path = _create_minimal_profiler_db(db_dir / "ascend_pytorch_profiler_0.db")

    assert cli_main.main(["correlate", "--remote-root", str(db_dir)]) == 2
    assert capsys.readouterr().err

    # 2. --remote-root alias works across inventory / analyze / correlate / sql / kernels / export-sim-case
    assert cli_main.main(["inventory", "--remote-root", str(db_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["rank_count"] == 1

    assert cli_main.main(["analyze", "--remote-root", str(db_dir), "--full-range", "--full-report"]) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == "mindie-profile-summary/1"

    assert cli_main.main(["correlate", "--remote-root", str(db_dir), "--full-range"]) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == "mindie-profiler-correlation/1"

    assert cli_main.main(["sql", "--remote-root", str(db_dir), "--query", "SELECT COUNT(*) AS n FROM TASK", "--max-rows", "5"]) == 0
    sql_doc = json.loads(capsys.readouterr().out)
    assert sql_doc["row_count"] == 1 and sql_doc["row_limit"] == 5

    # sql --max-rows overflow is a query error (exit 1 per PROF-P0-03), never silent truncation
    assert cli_main.main(["sql", "--db", str(db_path), "--query", "SELECT id FROM STRING_IDS", "--max-rows", "2"]) == 1
    assert capsys.readouterr().err

    # kernels --remote-root alias
    k_out = tmp_path / "kernels_out"
    assert cli_main.main(["kernels", "--remote-root", str(SOURCE_RANK0), "--output-dir", str(k_out)]) == 0
    k_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("{")]
    assert json.loads(k_lines[-1])["failures"] == []

    # export-sim-case --remote-root alias parses cleanly
    from mindie_agent.profiler.sim_export.sim_bridge import _parser as sim_case_parser

    parsed_esc = sim_case_parser().parse_args(["--remote-root", str(SOURCE_RANK0)])
    assert parsed_esc.input_option == str(SOURCE_RANK0)


@_archive_pytest.mark.archive_integration
@_archive_pytest.mark.skipif(not (_ArchivePath(__file__).parent / "fixtures" / "profiler_core").exists(), reason='stripped Tier-3 archive fixture: fixtures/profiler_core')
def test_compare_aliases_and_strict_exit_codes_3_and_4(tmp_path, capsys):
    base = analyze_profile(SOURCE_RANK0, ranks=["rank_0"], windows=[Window(0, 60_000, step=4)], scene=dict(SCENE))
    cand = analyze_profile(SOURCE_RANK0, ranks=["rank_0"], windows=[Window(0, 60_000, step=4)], scene=dict(SCENE))

    # Exit 0 via --base-summary / --cand-summary
    base_f = tmp_path / "base.json"
    cand_f = tmp_path / "cand.json"
    base_f.write_text(json.dumps(base), encoding="utf-8")
    cand_f.write_text(json.dumps(cand), encoding="utf-8")
    assert cli_main.main(["compare", "--base-summary", str(base_f), "--cand-summary", str(cand_f)]) == 0
    assert json.loads(capsys.readouterr().out)["comparable"] is True

    # Exit 3 (incomparable input_signature)
    cand_mismatch = json.loads(json.dumps(cand))
    cand_mismatch["scene"]["input_signature"] = "different-workload-sig"
    cand_bad_f = tmp_path / "cand_mismatch.json"
    cand_bad_f.write_text(json.dumps(cand_mismatch), encoding="utf-8")
    assert cli_main.main(["compare", "--base-summary", str(base_f), "--cand-summary", str(cand_bad_f)]) == 3
    assert json.loads(capsys.readouterr().out)["comparable"] is False

    # Exit 4 (declared p50 integrity contradiction)
    base_corrupt = json.loads(json.dumps(base))
    base_corrupt["step_accounting"]["wall_ms_p50"] = 999.0
    base_corrupt["step_accounting"]["observed_event_span_ms_p50"] = 999.0
    base_bad_f = tmp_path / "base_corrupt.json"
    base_bad_f.write_text(json.dumps(base_corrupt), encoding="utf-8")
    assert cli_main.main(["compare", "--base-summary", str(base_bad_f), "--cand-summary", str(cand_f)]) == 4
    out4 = json.loads(capsys.readouterr().out)
    assert out4["applicability"]["report_integrity"] == "failed"


def test_triple_readonly_sqlite_lock_enforced_across_sql_analyze_and_correlate(tmp_path):
    db_path = _create_minimal_profiler_db(tmp_path / "ascend_pytorch_profiler_0.db")

    # 1. sql path (allow_pragma=False): denies writes, DDL, ATTACH, and ALL PRAGMAs
    with pytest.raises((ProfilerQueryError, sqlite3.DatabaseError)):
        run_sql(db_path, "DELETE FROM TASK")
    with pytest.raises((ProfilerQueryError, sqlite3.DatabaseError)):
        run_sql(db_path, "ATTACH DATABASE ':memory:' AS x")
    con_sql = open_readonly(db_path, allow_pragma=False)
    try:
        for stmt in (
            "INSERT INTO STRING_IDS VALUES (99, 'bad')",
            "DROP TABLE TASK",
            "ATTACH DATABASE ':memory:' AS x",
            "PRAGMA query_only = OFF",
            "PRAGMA table_info(TASK)",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                con_sql.execute(stmt)
    finally:
        con_sql.close()

    # 2. analyze path (sources_db_schema._connect) & correlate path (open_readonly allow_pragma=True):
    #    mode=ro + PRAGMA query_only=ON + SQLite Authorizer (allows schema PRAGMA, blocks writes/DDL/ATTACH/write-PRAGMA)
    for opener in (
        lambda: analyze_db_connect(db_path, 5.0),
        lambda: open_readonly(db_path, timeout_s=5.0, allow_pragma=True),
    ):
        con = opener()
        try:
            assert con.execute("PRAGMA query_only").fetchone() == (1,)
            assert len(con.execute("PRAGMA table_info(TASK)").fetchall()) >= 1
            for forbidden in (
                "INSERT INTO STRING_IDS VALUES (99, 'bad')",
                "UPDATE STRING_IDS SET value = 'x' WHERE id = 1",
                "DELETE FROM TASK",
                "DROP TABLE TASK",
                "ATTACH DATABASE ':memory:' AS x",
                "PRAGMA query_only = OFF",
                "PRAGMA writable_schema = ON",
                "PRAGMA journal_mode = WAL",
            ):
                with pytest.raises(sqlite3.DatabaseError):
                    con.execute(forbidden)
        finally:
            con.close()


def test_cli_help_runs_without_ijson_or_torch_npu():
    repo_root = str(Path(__file__).resolve().parents[2])
    code = f"""
import importlib.util
import sys
sys.path.insert(0, {repo_root!r})
optional_modules = ("ijson", "torch", "torch_npu", "mindie_agent.sim")
assert all(importlib.util.find_spec(name) is None for name in optional_modules[:3])
from mindie_agent.profiler.__main__ import main
assert main(["--help"]) == 0
assert all(name not in sys.modules for name in optional_modules)
"""
    proc = run_owned(ProcessSpec((sys.executable, "-I", "-S", "-c", code), Deadline.from_timeout(15)))
    assert proc.exit_code == 0, proc.stderr
    assert {"aclgraph", "fabric-probe", "export-sim-case"} <= set(proc.stdout.decode().split())


@pytest.mark.parametrize("command", cli_main.SUBCOMMANDS)
def test_schema_precedes_dispatch_and_required_argument_parsing(command, monkeypatch, tmp_path):
    from copy import deepcopy
    from io import StringIO

    from mindie_agent.profiler.cli.main import main, run_cli

    monkeypatch.chdir(tmp_path)
    trace = _dfx_trace.get_state()
    snapshot = deepcopy(trace)
    output = tmp_path / "schema-must-not-write.json"
    for entrypoint in (main, run_cli):
        stdout, stderr = StringIO(), StringIO()
        assert entrypoint(
            [command, "--schema", "--output", str(output)],
            stdout=stdout,
            stderr=stderr,
        ) == 0
        schema = json.loads(stdout.getvalue())
        assert schema["schema"] == "mindie-cli-schema/1"
        assert schema["command"].replace("mindie-profiler", "mindie profiler") == f"mindie profiler {command}"
        assert stderr.getvalue() == ""
        assert _dfx_trace.get_state() is trace
        assert trace == snapshot
    assert list(tmp_path.iterdir()) == []


def test_rc5_capture_http_receipt_resume_invalid_port_and_stateless_config(http_server, tmp_path, capsys):
    endpoint = f"http://127.0.0.1:{http_server.server_port}"
    receipt = tmp_path / "window.json"

    # 1. Default stateful start -> stop resumes cleanly without explicit --execution-id
    assert cli_main.main(["capture", "http", "start", "--endpoint", endpoint, "--receipt", str(receipt)]) == 0
    start_doc = json.loads(capsys.readouterr().out)
    assert start_doc["status"] == "completed"
    assert start_doc["execution_id"].startswith("prof-")

    assert cli_main.main(["capture", "http", "stop", "--endpoint", endpoint, "--receipt", str(receipt)]) == 0
    stop_doc = json.loads(capsys.readouterr().out)
    assert stop_doc["status"] == "completed"
    assert stop_doc["execution_id"] == start_doc["execution_id"]
    assert http_server.requests == ["/start_profile", "/stop_profile"]

    # 2. Repeated stop on unopened window with default args returns exit 1 both times (not exit 2)
    unopened = tmp_path / "unopened.json"
    stop_argv = ["capture", "http", "stop", "--endpoint", "http://127.0.0.1:1", "--receipt", str(unopened)]
    assert cli_main.main(stop_argv) == 1
    first_stop = json.loads(capsys.readouterr().out)
    assert cli_main.main(stop_argv) == 1
    second_stop = json.loads(capsys.readouterr().out)
    assert second_stop["execution_id"] == first_stop["execution_id"]

    # 3. Conflicting explicit --execution-id or corrupt receipt exits 2
    assert cli_main.main([
        "capture", "http", "stop", "--endpoint", endpoint, "--receipt", str(receipt), "--execution-id", "wrong-id"
    ]) == 2
    assert "receipt does not match" in capsys.readouterr().err

    bad_receipt = tmp_path / "corrupt.json"
    bad_receipt.write_text("{not-json", encoding="utf-8")
    assert cli_main.main(["capture", "http", "stop", "--endpoint", endpoint, "--receipt", str(bad_receipt)]) == 2
    assert capsys.readouterr().err

    dir_receipt = tmp_path / "dir_receipt"
    dir_receipt.mkdir()
    assert cli_main.main(["capture", "http", "stop", "--endpoint", endpoint, "--receipt", str(dir_receipt)]) == 2
    assert capsys.readouterr().err

    # 4. Out-of-range and zero ports return failed-before-send JSON (exit 1), never uncaught ValueError
    for bad_ep in ("http://127.0.0.1:65536", "http://127.0.0.1:0"):
        assert cli_main.main(["capture", "http", "start", "--endpoint", bad_ep]) == 1
        bad_doc = json.loads(capsys.readouterr().out)
        assert bad_doc["status"] == "failed"
        assert bad_doc["request_dispatched"] is False

    # 5. Stateless invalid --profiler-config fails before send with 0 TCP connect attempts
    before_reqs = len(http_server.requests)
    before_connections = list(http_server.connections)
    for bad_cfg in ('{"profiler":"torch"}', "{bad"):
        assert cli_main.main([
            "capture", "http", "start", "--endpoint", endpoint, "--profiler-config", bad_cfg
        ]) == 1
        cfg_doc = json.loads(capsys.readouterr().out)
        assert cfg_doc["status"] == "failed"
        assert cfg_doc["request_dispatched"] is False
    assert len(http_server.requests) == before_reqs
    assert http_server.connections == before_connections

    # 6. Stateless valid --profiler-config dispatches normally
    valid_cfg = json.dumps({"profiler": "torch", "torch_profiler_dir": "./traces"})
    assert cli_main.main(["capture", "http", "start", "--endpoint", endpoint, "--profiler-config", valid_cfg]) == 0
    ok_cfg = json.loads(capsys.readouterr().out)
    assert ok_cfg["status"] == "completed"
    assert len(http_server.requests) == before_reqs + 1


def test_rc6_readonly_sqlite_lock_and_hash_filename_for_collector(tmp_path):
    from mindie_agent.profiler.capture.collector_evidence import _connect_ro as col_ev_ro
    from mindie_agent.profiler.capture.collector_evidence import inspect_kernel_db_clock_range

    task_hash = tmp_path / "kernel_task#3.db"
    _create_minimal_profiler_db(task_hash)

    with closing(col_ev_ro(task_hash, 2.0)) as conn:
        assert conn.execute("PRAGMA query_only").fetchone() == (1,), "collector_evidence"
        for forbidden in (
            "PRAGMA cache_size",
            "PRAGMA query_only = OFF",
            "ATTACH DATABASE ':memory:' AS x",
            "CREATE TABLE evil (id INTEGER)",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(forbidden)

    assert inspect_kernel_db_clock_range(task_hash)["row_count"] == 1


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN capture runs on Linux")
def test_rc10_capture_shim_lru_max_threads_and_prunes_on_build_and_hit(tmp_path, monkeypatch, capsys):
    cc = shutil.which("gcc")
    if cc is None:
        pytest.skip("gcc is required to build the CANN ABI probe libraries")
    install = _write_cann_tree(tmp_path / "cann9")
    _install_capture_probe_libraries(cc, install)
    compiler, log = _install_compiler_command(tmp_path, monkeypatch)
    _install_idle_npu_smi(compiler.parent)
    lease_path = _write_cpu_capture_lease(tmp_path, monkeypatch)
    cache = tmp_path / "shim_cache"
    cache.mkdir()
    old_shims = []
    for idx in range(4):
        old_so = cache / f"libmindie_cann9_capture_fast_9.0.{idx}_aarch64-linux_{idx:020x}.so"
        shutil.copyfile(install.libmspti_so, old_so)
        os.utime(old_so, (idx + 1, idx + 1))
        old_shims.append(old_so)

    args = [
        "--cann-root", str(install.cann_root),
        "--lease-file", str(lease_path),
        "--cache-root", str(cache),
        "--shm-dir", str(tmp_path / "shm"),
        "--output-dir", str(tmp_path / "out"),
    ]
    workload_marker = tmp_path / "workload-ran"
    assert cli_main.main([
        "capture", *args, "--shim-lru-max", "2", "--",
        sys.executable, "-c", f"from pathlib import Path; Path({str(workload_marker)!r}).touch()",
    ]) == 1
    capture = json.loads(capsys.readouterr().out)
    assert capture["status"] == "failed"
    assert capture["worker_count"] == 0
    assert capture["failure_class"] == "no_steps_detected"
    assert capture["process_exit_code"] == 0
    assert capture["lease"]["allowed_phy_ids"] == [4]
    assert workload_marker.is_file()
    built, = set(cache.glob("libmindie_cann9_capture_*.so")) - set(old_shims)
    assert set(cache.glob("libmindie_cann9_capture_*.so")) == {built, old_shims[-1]}
    compiler_runs = log.read_text(encoding="utf-8").splitlines()
    assert len(compiler_runs) == 1
    assert built.read_bytes().startswith(b"\x7fELF")

    assert cli_main.main(["capture", "--prepare-session", "lru_sess", *args, "--shim-lru-max", "1"]) == 0
    standby = json.loads(capsys.readouterr().out)
    assert standby["status"] == "standby_ready"
    assert Path(standby["shim_so"]) == built
    assert log.read_text(encoding="utf-8").splitlines() == compiler_runs
    assert list(cache.glob("libmindie_cann9_capture_*.so")) == [built]
    with native_capture_shm.CaptureShmSession(
        Path(standby["shm_path"]), create=False, unlink_on_close=True,
    ) as session:
        assert session.view.header.desired_phase == native_capture_shm.PHASE_STANDBY


def test_rc12_aclgraph_launch_floor_omitted_zero_and_negative_device_us(capsys):
    # Omitted --device-us: emits flr_us only without fabricating dev_us or bnd
    assert cli_main.main(["aclgraph", "launch-floor", "--op-count", "2"]) == 0
    raw_omitted = capsys.readouterr().out.strip()
    assert len(raw_omitted.encode("utf-8")) <= 250
    doc_omitted = json.loads(raw_omitted)
    assert doc_omitted["flr_us"] == 2.7
    assert "dev_us" not in doc_omitted
    assert "bnd" not in doc_omitted

    # Explicit --device-us 0 with positive flr_us reports bnd="host"
    assert cli_main.main(["aclgraph", "launch-floor", "--op-count", "2", "--device-us", "0"]) == 0
    raw_zero = capsys.readouterr().out.strip()
    assert len(raw_zero.encode("utf-8")) <= 250
    doc_zero = json.loads(raw_zero)
    assert doc_zero["flr_us"] == 2.7
    assert doc_zero["dev_us"] == 0.0
    assert doc_zero["bnd"] == "host"

    # Explicit --device-us > flr_us reports bnd="device"
    assert cli_main.main(["aclgraph", "launch-floor", "--op-count", "2", "--device-us", "10.0"]) == 0
    doc_dev = json.loads(capsys.readouterr().out.strip())
    assert doc_dev["bnd"] == "device"

    # Negative --device-us exits 2
    assert cli_main.main(["aclgraph", "launch-floor", "--op-count", "2", "--device-us", "-1"]) == 2
    assert capsys.readouterr().err
    assert cli_main.main(["aclgraph", "launch-floor", "--device-us", "-0.5"]) == 2
    assert capsys.readouterr().err


def test_rc5_r2_capture_http_invalid_url_and_receipt_output_collision(http_server, tmp_path, capsys):
    endpoint = f"http://127.0.0.1:{http_server.server_port}"
    for bad_endpoint in (
        f"{endpoint}/a b",
        f"http://bad host:{http_server.server_port}",
        f"{endpoint}/a\tb",
        f"{endpoint}/a\nb",
        f"{endpoint}/\x7fa",
    ):
        rc = cli_main.main(["capture", "http", "start", "--endpoint", bad_endpoint])
        doc = json.loads(capsys.readouterr().out)
        assert rc == 1, bad_endpoint
        assert doc["status"] == "failed", bad_endpoint
        assert doc["request_dispatched"] is False, bad_endpoint
        res = collect.post_profile_action(bad_endpoint, "start_profile", execution_id="exec-r2")
        assert res["status"] == "failed"
        assert res["sent"] is False
        assert res["error"]["code"] == "endpoint_invalid"
    assert http_server.connections == []
    assert http_server.requests == []

    same_file = tmp_path / "state.json"
    rel_same = tmp_path / "sub" / ".." / "state.json"
    for output in (same_file, rel_same):
        rc = cli_main.main([
            "capture", "http", "start", "--endpoint", endpoint,
            "--receipt", str(same_file), "--output", str(output),
        ])
        assert rc == 2
        assert "distinct files" in capsys.readouterr().err
        assert not same_file.exists()
    assert http_server.connections == []
    assert http_server.requests == []

    assert cli_main.main(["capture", "http", "start", "--endpoint", endpoint]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    assert len(http_server.connections) == 1
    assert http_server.requests == ["/start_profile"]


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN capture runs on Linux")
def test_rc10_r2_shim_cache_hit_refreshes_recency_for_true_lru(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    _, log = _install_compiler_command(tmp_path, monkeypatch)

    def use(version: str) -> Path:
        install = _write_cann_tree(tmp_path / version, version=version)
        return cann_abi.ensure_capture_shim_binary(install, cache_root=cache_root, shim_lru_max=2)

    a = use("9.0.1")
    b = use("9.0.2")
    os.utime(a, (1, 1))
    os.utime(b, (2, 2))
    install_a = cann_abi.discover_cann9(tmp_path / "9.0.1")
    assert cann_abi.ensure_capture_shim_binary(install_a, cache_root=cache_root, shim_lru_max=2) == a
    assert a.stat().st_mtime > b.stat().st_mtime
    c = use("9.0.3")
    assert set(cache_root.glob("libmindie_cann9_capture_*.so")) == {a, c}
    assert not b.exists()
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3

    # Missing cache leaves exercise the real utime error and its DFX receipt.
    cann_abi._touch_shim_recency(b)
    assert any("capture_shim_recency_update_failed" in reason
               for reason in _dfx_trace.get_state()["degraded_reasons"])
    # A timeout from a remote filesystem must escape the more general OSError handler.
    function = ast.parse(inspect.getsource(cann_abi._touch_shim_recency)).body[0]
    handlers = next(node.handlers for node in function.body if isinstance(node, ast.Try))
    assert handlers[0].type.id == "TimeoutError"
    assert isinstance(handlers[0].body[0], ast.Raise)


def test_rc12_r2_aclgraph_launch_floor_compares_unrounded_floor_against_device_us(capsys):
    assert cli_main.main([
        "aclgraph", "launch-floor",
        "--op-count", "1",
        "--launch-us-per-op", "4.504",
        "--device-us", "4.502",
    ]) == 0
    raw = capsys.readouterr().out.strip()
    assert len(raw.encode("utf-8")) <= 250
    doc = json.loads(raw)
    assert doc["bnd"] == "host"
    assert doc["flr_us"] == 4.5
    assert doc["dev_us"] == 4.5

    assert cli_main.main([
        "aclgraph", "launch-floor",
        "--op-count", "1",
        "--launch-us-per-op", "4.502",
        "--device-us", "4.504",
    ]) == 0
    doc_dev = json.loads(capsys.readouterr().out.strip())
    assert doc_dev["bnd"] == "device"

