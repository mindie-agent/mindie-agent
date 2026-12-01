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
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from pathlib import Path as _ArchivePath
from unittest.mock import patch

import mindie_agent.profiler as mindie_profiler
import pytest
import pytest as _archive_pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.core.safetensors_header import read_safetensors_header
from mindie_agent.profiler import __main__ as cli_main
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.capture import collect, framework_capture
from mindie_agent.profiler.cli import memory as memory_cli
from mindie_agent.profiler.memory import weight_inspector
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
        body = b'{"ok":true}'
        try:
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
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


@pytest.fixture
def http_server():
    srv = _LoopbackServer(("127.0.0.1", 0), _HttpCaptureHandler)
    srv.daemon_threads = True
    srv.requests = []
    srv.status = 200
    srv.delay = 0.0
    srv.drop_connection = False
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_public_exports_and_removed_standalone_cli_entries():
    for symbol in ("attribute_memory", "start_profile", "stop_profile"):
        assert symbol in mindie_profiler.__all__
        assert callable(getattr(mindie_profiler, symbol))
    for mod in (weight_inspector, collect, framework_capture):
        assert not hasattr(mod, "main")
        assert not hasattr(mod, "build_parser")


def test_memory_subcommands_weights_zero_io_attribute_forensics_compare(tmp_path, capsys):
    # 1. memory weights uses pure 8-byte header parsing with zero tensor payload I/O
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    st_path = model_dir / "model-00001.safetensors"
    _write_safetensors(
        st_path,
        [
            ("model.embed_tokens.weight", "BF16", [8, 4], 64),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", [8, 4], 64),
            ("model.norm.weight", "BF16", [8], 16),
        ],
    )
    read_sizes: list[int] = []
    orig_open = Path.open

    def tracking_open(self: Path, mode: str = "r", *args, **kwargs):
        fh = orig_open(self, mode, *args, **kwargs)
        if self == st_path and "b" in mode:
            orig_read = fh.read

            def wrapped_read(n: int = -1):
                data = orig_read(n)
                read_sizes.append(len(data))
                return data

            fh.read = wrapped_read  # type: ignore[method-assign]
        return fh

    with patch.object(Path, "open", tracking_open):
        assert cli_main.main(["memory", "weights", str(model_dir), "--tp", "2", "--ep", "1", "--no-tensors"]) == 0
    weights_out = json.loads(capsys.readouterr().out)
    assert weights_out["schema_version"] == "mindie-profiler-memory-weights/1"
    assert weights_out["zero_weight_io"] is True
    assert weights_out["total_weight_bytes"] == 144
    assert weights_out["tensor_count"] == 3
    assert weights_out["per_device_bytes"] == 80.0
    assert read_sizes[0] == 8  # 8-byte little-endian header length prefix
    assert sum(read_sizes) < st_path.stat().st_size * 2  # never read payload bytes (only 8B + header)
    assert "torch" not in sys.modules or "torch_npu" not in sys.modules

    # Single file with custom tensor name still succeeds via 8B header inspection
    custom_st = tmp_path / "custom.safetensors"
    _write_safetensors(custom_st, [("custom.opaque.tensor", "F16", [4], 8)])
    with patch.object(memory_cli, "read_safetensors_header", wraps=read_safetensors_header) as reader:
        assert cli_main.main(["memory", "weights", str(custom_st), "--tp", "2", "--ep", "2"]) == 0
    reader.assert_called_once_with(custom_st, max_header_bytes=weight_inspector.DEFAULT_MAX_HEADER_BYTES)
    custom_out = json.loads(capsys.readouterr().out)
    assert custom_out["status"] == "ok"
    assert custom_out["total_weight_bytes"] == 8
    assert custom_out["total_header_bytes"] == custom_st.stat().st_size - 8

    # 2. memory attribute
    manifest_path = tmp_path / "mem_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "tp": 1,
                "dp": 1,
                "baseline_hbm": {"0": {"used_bytes": 1_000_000_000, "source_kind": "npu_smi", "is_peak": False}},
                "after_ready_hbm": {"0": {"used_bytes": 2_000_000_000, "source_kind": "npu_smi", "is_peak": False}},
                "after_infer_hbm": {
                    "0": {
                        "used_bytes": 2_050_000_000,
                        "source_kind": "npu_smi",
                        "measurement_kind": "measured_peak",
                        "is_peak": True,
                    }
                },
                "vllm_info": {"weights_bytes": 800_000_000, "kv_cache_bytes": 200_000_000},
                "msprof_components": {"HCCL": {"bytes": 10_000_000}},
            }
        ),
        encoding="utf-8",
    )
    assert cli_main.main(["memory", "attribute", str(manifest_path), "--tp", "1", "--ep", "1"]) == 0
    attr_out = json.loads(capsys.readouterr().out)
    assert attr_out["schema_version"] == "mindie-memory-attribution/1"
    assert attr_out["status"] == "ok"

    # 3. memory forensics
    forensics_path = tmp_path / "forensics.json"
    forensics_path.write_text(
        json.dumps(
            {
                "step_snapshots": [
                    {"step": 0, "allocated_bytes": 10_000_000, "reserved_bytes": 20_000_000, "is_warmup": True},
                    {"step": 1, "allocated_bytes": 12_000_000, "reserved_bytes": 20_000_000},
                    {"step": 2, "allocated_bytes": 15_000_000, "reserved_bytes": 20_000_000},
                    {"step": 3, "allocated_bytes": 18_000_000, "reserved_bytes": 20_000_000},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main.main(["memory", "forensics", str(forensics_path), "--tp", "1", "--ep", "1"]) == 0
    for_out = json.loads(capsys.readouterr().out)
    assert for_out["schema_version"] == "mindie-memory-forensics/1"
    assert for_out["step_leak_analysis"]["leak_detected"] is True

    # 4. memory compare (comparable -> 0, phase mismatch -> 3)
    peak_a = tmp_path / "peak_a.json"
    peak_b = tmp_path / "peak_b.json"
    peak_c = tmp_path / "peak_c.json"
    peak_a.write_text(json.dumps({"bytes": 1000, "phase": "inference_peak", "scope": "device:0", "is_peak": True}))
    peak_b.write_text(json.dumps({"bytes": 1200, "phase": "inference_peak", "scope": "device:0", "is_peak": True}))
    peak_c.write_text(json.dumps({"bytes": 1200, "phase": "ready", "scope": "device:0", "is_peak": True}))
    assert cli_main.main(["memory", "compare", str(peak_a), str(peak_b)]) == 0
    assert json.loads(capsys.readouterr().out)["delta_bytes"] == 200
    assert cli_main.main(["memory", "compare", "--base", str(peak_a), "--cand", str(peak_c)]) == 3
    assert json.loads(capsys.readouterr().out)["comparable"] is False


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
    code = (
        f"import sys; sys.path.insert(0, {repo_root!r}); "
        "sys.modules['ijson'] = None; "
        "sys.modules['torch'] = None; "
        "sys.modules['torch_npu'] = None; "
        "sys.modules['mindie_agent.sim'] = None; "
        "from mindie_agent.profiler.__main__ import main; "
        "rc = main(['--help']); "
        "assert rc == 0"
    )
    proc = run_owned(ProcessSpec((sys.executable, "-I", "-c", code), Deadline.from_timeout(15)))
    assert proc.exit_code == 0, proc.stderr
    assert {"memory", "aclgraph", "camodel"} <= set(proc.stdout.decode().split())


@pytest.mark.parametrize("command", cli_main.SUBCOMMANDS)
def test_schema_precedes_dispatch_and_required_argument_parsing(command, monkeypatch, tmp_path):
    from io import StringIO

    from mindie_agent.profiler.cli.main import main, run_cli

    def unexpected(*args, **kwargs):
        pytest.fail("schema request reached command execution")

    monkeypatch.setattr("mindie_agent.profiler.cli.main._dispatch_command", unexpected)
    monkeypatch.setattr("mindie_agent.profiler.cli.main._run_public_route", unexpected)
    monkeypatch.setattr("mindie_agent.profiler.sources._dfx_trace.reset", unexpected)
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
    assert not output.exists()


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
    for bad_cfg in ('{"profiler":"torch"}', "{bad"):
        with patch("http.client.HTTPConnection.connect", side_effect=AssertionError("must not connect")):
            assert cli_main.main([
                "capture", "http", "start", "--endpoint", endpoint, "--profiler-config", bad_cfg
            ]) == 1
        cfg_doc = json.loads(capsys.readouterr().out)
        assert cfg_doc["status"] == "failed"
        assert cfg_doc["request_dispatched"] is False
    assert len(http_server.requests) == before_reqs

    # 6. Stateless valid --profiler-config dispatches normally
    valid_cfg = json.dumps({"profiler": "torch", "torch_profiler_dir": "./traces"})
    assert cli_main.main(["capture", "http", "start", "--endpoint", endpoint, "--profiler-config", valid_cfg]) == 0
    ok_cfg = json.loads(capsys.readouterr().out)
    assert ok_cfg["status"] == "completed"
    assert len(http_server.requests) == before_reqs + 1


@_archive_pytest.mark.archive_integration
@_archive_pytest.mark.skipif(not (_ArchivePath(__file__).parent / "fixtures" / "profiler_core").exists(), reason='stripped Tier-3 archive fixture: fixtures/profiler_core')
def test_rc6_readonly_sqlite_lock_and_hash_filename_across_memory_and_collector(tmp_path):
    from mindie_agent.profiler.capture.collector_evidence import _connect_ro as col_ev_ro
    from mindie_agent.profiler.capture.collector_evidence import inspect_kernel_db_clock_range
    from mindie_agent.profiler.memory.memory_db import _connect_ro as mem_db_ro
    from mindie_agent.profiler.memory.memory_db import load_npu_mem_sqlite
    from mindie_agent.profiler.memory.memory_evidence import (
        _read_only_connection,
        load_npu_module_mem_sqlite,
    )

    mod_fixture = Path(__file__).parent / "fixtures" / "profiler_core" / "memory_real_capture" / "npu_module_mem_slice.db"
    npu_fixture = Path(__file__).parent / "fixtures" / "profiler_core" / "memory_online_a3" / "npu_mem_slice.db"
    mod_hash = tmp_path / "npu_module_mem#1.db"
    npu_hash = tmp_path / "npu_mem#2.db"
    task_hash = tmp_path / "kernel_task#3.db"
    shutil.copyfile(mod_fixture, mod_hash)
    shutil.copyfile(npu_fixture, npu_hash)
    _create_minimal_profiler_db(task_hash)

    for label, conn in (
        ("memory_evidence", _read_only_connection(mod_hash, 2.0)),
        ("memory_db", mem_db_ro(npu_hash, 2.0)),
        ("collector_evidence", col_ev_ro(task_hash, 2.0)),
    ):
        with closing(conn):
            assert conn.execute("PRAGMA query_only").fetchone() == (1,), label
            for forbidden in (
                "PRAGMA cache_size",
                "PRAGMA query_only = OFF",
                "ATTACH DATABASE ':memory:' AS x",
                "CREATE TABLE evil (id INTEGER)",
            ):
                with pytest.raises(sqlite3.DatabaseError):
                    conn.execute(forbidden)

    assert load_npu_module_mem_sqlite(mod_hash)["rows"] > 0
    assert load_npu_mem_sqlite(npu_hash)["rows"] > 0
    assert inspect_kernel_db_clock_range(task_hash)["row_count"] == 1


def test_rc10_capture_shim_lru_max_threads_and_prunes_on_build_and_hit(tmp_path, monkeypatch, capsys):
    from mindie_agent.profiler.capture import cann_abi, native_capture

    monkeypatch.setattr(sys, "platform", "linux")

    # 1. Verify CLI passes --shim-lru-max into capture_profile
    seen_caps: list[int] = []
    orig_capture = native_capture.capture_profile

    def spy_capture(*args, **kwargs):
        seen_caps.append(int(kwargs["shim_lru_max"]))
        return orig_capture(*args, **kwargs)

    with patch('mindie_agent.profiler.cli.capture.capture_profile', side_effect=spy_capture):
        for cap in ("1", "8"):
            cli_main.main(["capture", "--attach", "review", "--cann-root", "/no-such-cann", "--shim-lru-max", cap])
            capsys.readouterr()
    assert seen_caps == [1, 8]

    # 2. Verify ensure_capture_shim_binary honors shim_lru_max on compile AND lowered-limit cache hit
    cann_root = tmp_path / "cann9"
    arch_dir = cann_root / "aarch64-linux"
    (arch_dir / "include" / "acl").mkdir(parents=True)
    (arch_dir / "lib64").mkdir(parents=True)
    (cann_root / "tools" / "mspti" / "include").mkdir(parents=True)
    (cann_root / "tools" / "mspti" / "lib64").mkdir(parents=True)
    (cann_root / "tools" / "profiler" / "bin").mkdir(parents=True)
    (arch_dir / "ascend_toolkit_install.info").write_text("version=9.2.1\narch=aarch64\ninnerversion=V100\n")
    (arch_dir / "include" / "acl" / "acl_rt.h").write_text("void aclrtApiInjectionSetFunc(void);\n")
    (arch_dir / "include" / "acl" / "acl_prof.h").write_text("#define ACL_PROF_AICORE_SHAPE 1\n")
    (cann_root / "tools" / "mspti" / "include" / "mspti.h").write_text("/* mspti */\n")
    (arch_dir / "lib64" / "libascendcl.so").write_bytes(b"\x7fELF")
    (arch_dir / "lib64" / "libmsprofiler.so").write_bytes(b"\x7fELF")
    (cann_root / "tools" / "mspti" / "lib64" / "libmspti.so").write_bytes(b"\x7fELF")
    (cann_root / "tools" / "profiler" / "bin" / "msprof").write_bytes(b"#!/bin/sh\n")
    install = cann_abi.discover_cann9(cann_root, host_machine="aarch64")

    cache = tmp_path / "shim_cache"
    cache.mkdir()
    now = time.time()
    for idx in range(4):
        old_so = cache / f"libmindie_cann9_capture_fast_9.0.{idx}_aarch64-linux_{idx:020x}.so"
        old_so.write_bytes(b"\x7fELF old")
        stamp = now - (10 - idx) * 60
        os.utime(old_so, (stamp, stamp))

    compile_calls = 0

    def fake_run(spec):
        nonlocal compile_calls
        cmd = spec.argv
        compile_calls += 1
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF built")
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b"", b"", False, False, False, False, 0.0)

    monkeypatch.setattr(cann_abi, "resolve_shim_compiler", lambda _name: "/usr/bin/gcc")
    monkeypatch.setattr(cann_abi, "run_owned", fake_run)

    # Cold compile with shim_lru_max=2 prunes 5 -> 2
    built = cann_abi.ensure_capture_shim_binary(install, cache_root=cache, shim_lru_max=2)
    assert compile_calls == 1
    assert len(list(cache.glob("libmindie_cann9_capture_*.so"))) == 2
    assert built.is_file()

    # Warm cache hit with lowered --shim-lru-max 1 via CLI --prepare-session prunes 2 -> 1 without recompiling
    monkeypatch.setattr(native_capture, "discover_cann9", lambda _root: install)
    monkeypatch.setattr(native_capture, "capability_matrix", lambda *_a, **_kw: {"native_shim": True})
    rc = cli_main.main([
        "capture", "--prepare-session", "lru_sess",
        "--cann-root", str(cann_root),
        "--cache-root", str(cache),
        "--shm-dir", str(tmp_path / "shm"),
        "--output-dir", str(tmp_path / "out"),
        "--shim-lru-max", "1",
    ])
    assert rc == 0
    capsys.readouterr()
    assert compile_calls == 1
    survivors = list(cache.glob("libmindie_cann9_capture_*.so"))
    assert survivors == [built]


def test_rc11_memory_compare_missing_device_id_never_substitutes_device_zero(tmp_path, capsys):
    from mindie_agent.profiler.cli.memory import _extract_peak_dict, attribute_memory, compare_peaks

    rep_base = attribute_memory({
        "after_infer_hbm": {"0": {"used_bytes": 100, "source_kind": "npu_smi", "measurement_kind": "measured_peak", "is_peak": True}}
    })
    rep_cand = attribute_memory({
        "after_infer_hbm": {"0": {"used_bytes": 150, "source_kind": "npu_smi", "measurement_kind": "measured_peak", "is_peak": True}}
    })

    # Direct extraction + compare_peaks must never substitute devices[0]
    extracted_base = _extract_peak_dict(rep_base, device_id=3)
    extracted_cand = _extract_peak_dict(rep_cand, device_id=3)
    assert extracted_base["missing_device_id"] == 3
    direct_cmp = compare_peaks(extracted_base, extracted_cand)
    assert direct_cmp["comparable"] is False
    assert direct_cmp["delta_bytes"] is None

    # CLI exits 3 with explicit device_id_3_missing reason
    base_file = tmp_path / "base_attr.json"
    cand_file = tmp_path / "cand_attr.json"
    base_file.write_text(json.dumps(rep_base), encoding="utf-8")
    cand_file.write_text(json.dumps(rep_cand), encoding="utf-8")
    assert cli_main.main(["memory", "compare", str(base_file), str(cand_file), "--device-id", "3"]) == 3
    cli_cmp = json.loads(capsys.readouterr().out)
    assert cli_cmp["comparable"] is False
    assert cli_cmp["delta_bytes"] is None
    assert any(item["code"] == "device_id_3_missing" for item in cli_cmp["reasons"])

    # Matching device_id=0 still compares cleanly with exit 0
    assert cli_main.main(["memory", "compare", str(base_file), str(cand_file), "--device-id", "0"]) == 0
    ok_cmp = json.loads(capsys.readouterr().out)
    assert ok_cmp["comparable"] is True
    assert ok_cmp["delta_bytes"] == 50.0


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


def test_rc14_safetensors_header_unbuffered_os_fd_offset_and_short_reads(tmp_path):
    shard = tmp_path / "model.safetensors"
    hdr = b'{"w":{"dtype":"U8","shape":[8192],"data_offsets":[0,8192]}}'
    hdr += b" " * (-len(hdr) % 8)
    expected_end = 8 + len(hdr)
    shard.write_bytes(len(hdr).to_bytes(8, "little") + hdr + bytes(8192))

    # 1. OS-level fd offset must stop at exact 8 + header_len (72), never 4096 buffered read-ahead
    fd_offsets: list[int] = []

    def _profile(_frame, event, arg):
        if event == "c_return" and getattr(arg, "__name__", "") == "read":
            owner = getattr(arg, "__self__", None)
            if owner is not None and getattr(owner, "name", None) == str(shard):
                fd_offsets.append(os.lseek(owner.fileno(), 0, os.SEEK_CUR))

    sys.setprofile(_profile)
    try:
        parsed, header_bytes, payload_bytes = weight_inspector.read_safetensors_header(shard, with_sizes=True)
    finally:
        sys.setprofile(None)

    assert header_bytes == expected_end == 72
    assert payload_bytes == 8192
    assert "w" in parsed
    assert fd_offsets == [8, expected_end]

    # 2. _read_exact handles short reads cleanly without over-reading
    class _ShortReader:
        def __init__(self, data: bytes, chunk: int = 3) -> None:
            self._data = data
            self._pos = 0
            self._chunk = chunk

        def read(self, n: int) -> bytes:
            take = min(n, self._chunk, len(self._data) - self._pos)
            out = self._data[self._pos : self._pos + take]
            self._pos += take
            return out

    reader = _ShortReader(b"0123456789abcdef", chunk=3)
    assert weight_inspector._read_exact(reader, 8) == b"01234567"
    assert reader._pos == 8


def test_rc5_r2_capture_http_invalid_url_and_receipt_output_collision(tmp_path, capsys):
    from http.client import HTTPConnection

    # 1. Whitespace/control chars in path or host fail before send (exit 1, request_dispatched=False, 0 sends)
    with patch.object(HTTPConnection, "connect"), patch.object(HTTPConnection, "send") as send:
        for bad_endpoint in (
            "http://localhost/a b",
            "http://bad host",
            "http://localhost/a\tb",
            "http://localhost/a\nb",
            "http://localhost/\x7fa",
        ):
            rc = cli_main.main(["capture", "http", "start", "--endpoint", bad_endpoint])
            doc = json.loads(capsys.readouterr().out)
            assert rc == 1, bad_endpoint
            assert doc["status"] == "failed", bad_endpoint
            assert doc["request_dispatched"] is False, bad_endpoint
        assert send.call_count == 0

        # Defense-in-depth: even if _endpoint_parts is bypassed, local InvalidURL never becomes exit 11 / sent=True
        with patch.object(collect, "_endpoint_parts", return_value=(collect.urlsplit("http://localhost/a b"), [])):
            res = collect.post_profile_action("http://localhost/a b", "start_profile", execution_id="exec-r2")
        assert res["status"] == "failed"
        assert res["sent"] is False
        assert res["error"]["code"] == "endpoint_invalid"
        assert send.call_count == 0

    # 2. --receipt and --output pointing to the same resolved file exit 2 before opening/writing or sending
    same_file = tmp_path / "state.json"
    with patch.object(collect.http.client, "HTTPConnection") as mock_http:
        rc_same = cli_main.main([
            "capture", "http", "start",
            "--endpoint", "http://localhost",
            "--receipt", str(same_file),
            "--output", str(same_file),
        ])
        assert rc_same == 2
        assert "distinct files" in capsys.readouterr().err
        assert mock_http.call_count == 0
        assert not same_file.exists()

    # Relative/different spellings resolving to the same file are also rejected
    rel_same = tmp_path / "sub" / ".." / "state.json"
    with patch.object(collect.http.client, "HTTPConnection") as mock_http:
        rc_rel = cli_main.main([
            "capture", "http", "start",
            "--endpoint", "http://localhost",
            "--receipt", str(same_file),
            "--output", str(rel_same),
        ])
        assert rc_rel == 2
        assert capsys.readouterr().err
        assert mock_http.call_count == 0


def test_rc10_r2_shim_cache_hit_refreshes_recency_for_true_lru(tmp_path, monkeypatch):
    from mindie_agent.profiler.capture import cann_abi as ca

    monkeypatch.setattr(sys, "platform", "linux")

    cann = tmp_path / "cann"
    (cann / "include").mkdir(parents=True)
    (cann / "lib64").mkdir(parents=True)
    cache_root = tmp_path / "cache"

    def _use(version: str) -> Path:
        inst = ca.Cann9Installation(
            cann, cann, "aarch64", version, 9, 0, "V1",
            cann / "include", cann / "include",
            cann / "lib64/a.so", cann / "lib64/p.so", cann / "lib64/m.so", cann / "msprof",
        )
        return ca.ensure_capture_shim_binary(inst, cache_root=cache_root, shim_lru_max=2)

    with patch.object(ca, "_compile_shim", side_effect=lambda *a, so_path, **k: so_path.write_bytes(b"x")):
        a = _use("9.0.1")
        b = _use("9.0.2")
        os.utime(a, (1, 1))
        os.utime(b, (2, 2))
        # Touch A via cache hit; then build C -> B (true LRU) must be evicted, A and C survive
        assert _use("9.0.1") == a
        c = _use("9.0.3")
        assert a.exists()
        assert not b.exists()
        assert c.exists()

    # TimeoutError from os.utime must propagate (never swallowed by OSError guard)
    with (
        patch.object(ca.os, "utime", side_effect=TimeoutError("utime timeout")),
        pytest.raises(TimeoutError, match="utime timeout"),
    ):
        _use("9.0.1")


def test_rc11_r2_memory_compare_rejects_mismatched_explicit_device_id_on_single_row_and_peak(tmp_path, capsys):
    from mindie_agent.profiler.cli import memory as mem

    sample = {"used_bytes": 100, "source_kind": "npu_smi", "measurement_kind": "measured_peak", "is_peak": True}
    row0 = mem.attribute_memory({"after_infer_hbm": {"0": sample}})["devices"][0]
    row2 = mem.attribute_memory({"after_infer_hbm": {"2": sample}})["devices"][0]

    # Single-device attribution row and standalone scoped peak both reject explicit --device-id 3
    for label, doc in (("row", row0), ("peak", row0["peak"])):
        base_f = tmp_path / f"{label}_base.json"
        cand_f = tmp_path / f"{label}_cand.json"
        base_f.write_text(json.dumps(doc), encoding="utf-8")
        cand_f.write_text(json.dumps(doc), encoding="utf-8")
        assert cli_main.main(["memory", "compare", str(base_f), str(cand_f), "--device-id", "3"]) == 3
        rep = json.loads(capsys.readouterr().out)
        assert rep["comparable"] is False
        assert rep["delta_bytes"] is None
        assert any(item["code"] == "device_id_3_missing" for item in rep["reasons"])

        # Matching explicit --device-id 0 compares cleanly
        assert cli_main.main(["memory", "compare", str(base_f), str(cand_f), "--device-id", "0"]) == 0
        ok_rep = json.loads(capsys.readouterr().out)
        assert ok_rep["comparable"] is True
        assert ok_rep["delta_bytes"] == 0.0

    # Omitting --device-id still compares single-device non-zero rows cleanly; explicit --device-id 0 rejects device 2
    row2_a = tmp_path / "row2_a.json"
    row2_b = tmp_path / "row2_b.json"
    row2_a.write_text(json.dumps(row2), encoding="utf-8")
    row2_b.write_text(json.dumps(row2), encoding="utf-8")
    assert cli_main.main(["memory", "compare", str(row2_a), str(row2_b)]) == 0
    assert json.loads(capsys.readouterr().out)["comparable"] is True
    assert cli_main.main(["memory", "compare", str(row2_a), str(row2_b), "--device-id", "0"]) == 3
    rep_dev0 = json.loads(capsys.readouterr().out)
    assert rep_dev0["comparable"] is False
    assert any(item["code"] == "device_id_0_missing" for item in rep_dev0["reasons"])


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


def test_rc17_r2_memory_weights_explicit_ep_degree_and_validation(tmp_path, capsys):
    model_dir = tmp_path / "moe_model"
    model_dir.mkdir()
    _write_safetensors(
        model_dir / "model.safetensors",
        [("model.layers.0.mlp.experts.0.gate_proj.weight", "U8", [16], 16)],
    )

    # Explicit --ep 2 divides expert weights by 2 (8.0 B), --ep 8 divides by 8 (2.0 B)
    assert cli_main.main(["memory", "weights", str(model_dir), "--tp", "2", "--dp", "4", "--ep", "2"]) == 0
    r_ep2 = json.loads(capsys.readouterr().out)
    assert r_ep2["ep"] == 2
    assert r_ep2["per_device_bytes"] == 8.0
    assert r_ep2["categories"][0]["per_device_bytes"] == 8.0

    assert cli_main.main(["memory", "weights", str(model_dir), "--tp", "2", "--dp", "4", "--ep", "8"]) == 0
    r_ep8 = json.loads(capsys.readouterr().out)
    assert r_ep8["ep"] == 8
    assert r_ep8["per_device_bytes"] == 2.0
    assert r_ep8["categories"][0]["per_device_bytes"] == 2.0

    # --enable-expert-parallel without --ep uses tp * dp = 8 (2.0 B)
    assert cli_main.main([
        "memory", "weights", str(model_dir), "--tp", "2", "--dp", "4", "--enable-expert-parallel"
    ]) == 0
    r_auto_ep = json.loads(capsys.readouterr().out)
    assert r_auto_ep["ep"] == 8
    assert r_auto_ep["per_device_bytes"] == 2.0
    assert r_auto_ep["categories"][0]["per_device_bytes"] == 2.0

    # Invalid --ep < 1 exits 2 on CLI and raises ValueError in weight_inspector APIs
    for bad_ep in ("0", "-2"):
        assert cli_main.main(["memory", "weights", str(model_dir), "--tp", "2", "--dp", "4", "--ep", bad_ep]) == 2
        assert capsys.readouterr().err

    with pytest.raises(ValueError, match="ep"):
        weight_inspector.compute_per_device_bytes([], tp=2, dp=4, ep=0)
    with pytest.raises(ValueError, match="ep"):
        weight_inspector.inspect_weights(model_dir, tp=2, dp=4, ep=0)

    # Direct Python API parity (including mixed attention + expert + norm tensors)
    direct_ep2 = weight_inspector.inspect_weights(model_dir, tp=2, dp=4, ep=2)
    direct_ep8 = weight_inspector.inspect_weights(model_dir, tp=2, dp=4, ep=8)
    direct_auto = weight_inspector.inspect_weights(model_dir, tp=2, dp=4, enable_expert_parallel=True)
    assert direct_ep2["per_device_bytes"] == 8.0 and direct_ep2["ep"] == 2
    assert direct_ep8["per_device_bytes"] == 2.0 and direct_ep8["ep"] == 8
    assert direct_auto["per_device_bytes"] == 2.0 and direct_auto["ep"] == 8

    mixed_dir = tmp_path / "mixed_moe"
    mixed_dir.mkdir()
    _write_safetensors(
        mixed_dir / "model.safetensors",
        [
            ("model.layers.0.self_attn.q_proj.weight", "U8", [16], 16),
            ("model.layers.0.mlp.experts.0.gate_proj.weight", "U8", [16], 16),
            ("model.norm.weight", "U8", [16], 16),
        ],
    )
    # q_proj: 16/tp(2)=8; expert: 16/ep(2)=8 vs 16/ep(8)=2; norm: 16
    assert weight_inspector.inspect_weights(mixed_dir, tp=2, dp=4, ep=2)["per_device_bytes"] == 32.0
    assert weight_inspector.inspect_weights(mixed_dir, tp=2, dp=4, ep=8)["per_device_bytes"] == 26.0
    assert weight_inspector.inspect_weights(mixed_dir, tp=2, dp=4, ep=1)["per_device_bytes"] == 40.0

