# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Focused regressions for the v0.5.17 coordinator-filtered deep audit.

Covers Seam 5A (profiler <-> sim SSOT, efficiency attribution, native
prediction) and Seam 5B (collection receipts, bounded source reads, trace/SQL
honesty, aclgraph accounting).  All work is in-memory or tempfile scoped.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import socket
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Thread

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.aclgraph_multistream import ParallelRegion, diagnose_region
from mindie_agent.profiler.analyze.advisor_rules_scanners import _canon_op_token
from mindie_agent.profiler.analyze.anomaly_discovery import KernelEvent
from mindie_agent.profiler.analyze.classify import classify_event
from mindie_agent.profiler.analyze.segment import (
    discover_rank_sources,
    is_capture_db_name,
    load_steps_file,
)
from mindie_agent.profiler.analyze.sim_structure_ingress import (
    _case_document,
    _case_hardware_peaks,
    _export_structure,
    _graph_declared,
    resolve_case_geometry,
    subgraph_efficiency_summary,
)
from mindie_agent.profiler.analyze.structure_cohorts import CohortAccumulator
from mindie_agent.profiler.analyze.structure_subgraphs import StructureTargets
from mindie_agent.profiler.analyze.wait_provenance import WaitOverlapIndex
from mindie_agent.profiler.capture import collect
from mindie_agent.profiler.capture.collect import (
    ProfileController,
    ProfileWindowInjection,
    post_profile_action,
)
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge_catalog import _resolve_hw_token
from mindie_agent.profiler.sources.events import (
    Event,
    Observation,
    ProfilerQueryError,
    ProfilerUsageError,
    QueryStats,
    SourceRef,
    Window,
)
from mindie_agent.profiler.sources.sources_trace_stream import _ns_from_us, iter_trace_events
from mindie_agent.profiler.sources.sql import open_readonly, string_ids_map


# ---------------------------------------------------------------- Seam 5A
def test_qualified_sku_beats_family_alias_and_unknown_stays_unknown():
    assert _resolve_hw_token("Ascend950PR_958b", strict=True) == "Ascend950PR_958b"
    assert _resolve_hw_token("950PR", strict=True) == "Ascend950PR_9579"
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized"):
        _resolve_hw_token("Ascend950PR_9999", strict=True)


def test_cann921_attention_names_and_fused_advisor_tokens():
    names = (
        "KeyPool", "PoolKeyIndexer", "aclnnIndexerQuantCache",
        "aclnnKvCompressEpilog", "aclnnScatterPaKvCache",
        "aclnnDynamicBlockQuant", "aclnnCompressor",
        "aclnnMixedQuantSparseFlashMla", "MixedQuantSparseFlashMla",
        "aclnnMlaPrologV4WeightNz", "InplacePartialRotaryMul",
    )
    for name in names:
        assert classify_event(name=name, op_type=name).block == "Attention", name
    assert classify_event(name="aclnnMhcPreSinkhorn").block != "Unclassified"
    assert _canon_op_token("MoeGatingTopK", "MoeGatingTopK") == "FusedMoeGatingTopK"
    assert _canon_op_token("aclnnScatterPaKvCache", "aclnnScatterPaKvCache") == "FusedCacheEpilog"
    assert _canon_op_token("aclnnKvCompressEpilog", "aclnnKvCompressEpilog") == "FusedCacheEpilog"
    assert _canon_op_token("aclnnIndexerQuantCache", "aclnnIndexerQuantCache") == "FusedCacheEpilog"


def test_case_accepts_three_required_keys_and_propagates_draft_prepare():
    raw = {"machine": {}, "model": {}, "runtime": {}}
    assert set(_case_document(raw)) == {"machine", "model", "runtime"}

    declared = _graph_declared(
        {"draft_prepare": True, "execution": {"phase": "prefill"}})
    assert declared["draft_prepare"] is True

    _parsed, geometry = resolve_case_geometry(
        raw, phase="prefill", tokens=4, sequences=1, context=0,
        declared={"draft_prepare": True})
    assert geometry["draft_prepare"] is True

    services = _sim_export_services()
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = services.compose_case(
        "deepseek-v3.2", "a3", tp=8, ep=8, prompt_tokens=64, output_tokens=4,
        layers=4, spec_method="mtp", mtp_proposal_tokens=1, admission_mode=probe,
    )
    with use_sim_export_services(services):
        structure = _export_structure(case, geometry)
    assert structure["source"] == {
        "kind": "mindie_profiler_case_ingress", "schema": "mindie-model-structure/1",
        "admission_mode": probe.value, "provenance_tier": "UNCERTIFIED_STRUCTURAL_PROBE",
    }
    assert structure["execution"]["draft_prepare"] is True
    assert any(
        node["op_id"].startswith("draft_prefill.") and node.get("contract")
        for node in structure["nodes"]
    )


def test_standalone_subgraph_efficiency_summary_and_stage_peaks():
    math_a = {
        "subgraph_id": "rank:0/subgraph:s0",
        "cube_flops": 2.0e12,
        "cube_flops_by_dtype": {"bf16": 2.0e12},
        "vector_flops": 0.0,
        "realized_hbm_bytes": 1.6e9,
        "theoretical_hbm_bytes": 1.6e9,
    }
    math_b = {**math_a, "subgraph_id": "rank:0/subgraph:s1"}
    math_c = {**math_a, "subgraph_id": "rank:0/subgraph:s2", "realized_hbm_bytes": 3.2e9}
    structure = {
        "subgraphs": [
            {"subgraph_id": "rank:0/subgraph:s0", "replica": 0, "stage": 0, "math_summary": math_a},
            {"subgraph_id": "rank:0/subgraph:s1", "replica": 0, "stage": 0, "math_summary": math_b},
            {"subgraph_id": "rank:0/subgraph:s2", "replica": 0, "stage": 1, "math_summary": math_c},
        ]
    }
    case = {
        "machine": {
            "sku": "Ascend910_9392",
            "num_devices": 2,
            "devices": [
                {"rank": 0, "rates": {"hbm": 1.6e12, "bf16": 313e12, "vector": 20e12}},
                {"rank": 1, "rates": {"hbm": 0.8e12, "bf16": 313e12, "vector": 20e12}},
            ],
        },
        "model": {"layers": 2},
        "runtime": {"parallel": {"tp": 1, "dp": 1, "pp": 2, "pcp": 1}},
    }
    assert _case_hardware_peaks(case, replica=0, stage=0)["hbm_peak_bytes_per_s"] == pytest.approx(1.6e12)
    assert _case_hardware_peaks(case, replica=0, stage=1)["hbm_peak_bytes_per_s"] == pytest.approx(0.8e12)
    assert _case_hardware_peaks(case, replica=0, stage=None) is None

    mapping = {"windows": [
        {"cohorts": [{
            "cohort_id": "hom",
            "target_ids": ["rank:0/subgraph:s0", "rank:0/subgraph:s1"],
            "busy_union_ns": 2_000_000,
            "complete_event_count": 1,
            "status_counts": {"candidate": 2},
        }]},
        {"cohorts": [{
            "target_ids": ["rank:0/subgraph:s2"],
            "busy_union_ns": 8_000_000,
            "complete_event_count": 1,
            "status_counts": {"bound": 1},
            "busy_union_basis": "complete_events_only",
        }]},
    ]}
    summary = subgraph_efficiency_summary(structure, mapping, case_doc=case)
    assert summary["status"] == "evaluated"
    assert summary["cohort_evaluation_count"] == 1
    assert summary["cohort_evaluations"][0]["metrics"]["realized_mbu"] == pytest.approx(0.5)
    stage1_rec = next(r for r in summary["records"] if r["subgraph_id"] == "rank:0/subgraph:s2")
    assert stage1_rec["status"] == "evaluated"
    assert stage1_rec["metrics"]["realized_mbu"] == pytest.approx(0.5)

    # Out-of-range replica projection returns hardware_peaks=None honestly.
    oob = subgraph_efficiency_summary(
        {"subgraphs": [], "execution": {"replica_projection": {"selected": [5]}}},
        {"windows": []},
        case_doc=case,
    )
    assert oob["hardware_peaks"] is None


def test_busy_union_uses_complete_events_only():
    target = "rank:0/subgraph:s0"
    node_id = "rank:0/node:mm"
    placement = {"replica": 0, "stage": 0, "phase": "decode", "layer": 0}
    row = {
        **placement, "subgraph_id": target, "node_ids": [node_id],
        "physical_signature": "sig", "physical_work": {"hbm_bytes": 10},
        "contract": {"shape": [1]}, "layer_ids": [0],
        "coverage": {"kind": "complete_subgraph"},
    }
    targets = StructureTargets({node_id: placement}, [row])
    event_fields = {
        "rank_id": "rank_0", "rank_index": 0, "name": "MatMul",
        "op_type": "MatMul", "task_type": "kernel", "core": "AI_CORE",
        "stream_id": "1", "device_id": "0", "source_kind": "db", "table": "TASK",
    }
    complete = Event(start_ns=100, end_ns=200, task_id="1", **event_fields)
    clipped = Event(start_ns=-50, end_ns=50, task_id="2", **event_fields)
    source = SourceRef("rank_0", 0, "db", "profile.db", "profile.db",
                       None, 0, "msprof", "task")
    observation = Observation(
        "rank_0", 0, Window(50, 400), None, [complete, clipped], source,
        QueryStats("rank_0", "decode"),
    )
    accumulator = CohortAccumulator("g", targets, observation)
    for event, interval in ((complete, (0, 100)), (clipped, (-50, 50))):
        accumulator.add(
            event, interval, status="bound", ids=[target], candidates=[target],
            basis="tensor_contract_only", contract={"shape": [1]},
        )
    [record] = accumulator.finish()
    assert record["complete_event_count"] == 1
    assert record["clipped_event_count"] == 1
    assert record["busy_union_ns"] == 100
    assert record["all_event_busy_union_ns"] == 150
    assert record["busy_union_basis"] == "complete_events_only"

# ---------------------------------------------------------------- Seam 5B
@contextmanager
def _profile_http_server(*, response="ack", on_post=None):
    requests = []

    class ProfileHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.command, self.path, self.headers["Content-Type"]))
            if on_post is not None:
                on_post(self.path)
            if response == "disconnect":
                self.close_connection = True
                return
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format, *_args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), ProfileHandler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def _window(endpoint, profile_dir):
    return ProfileWindowInjection(
        enabled=True, framework="vllm", profiler="torch", profile_dir=str(profile_dir),
        endpoint=endpoint, execution_id="exec", source="cli",
    )


def test_receipt_state_is_restored_before_persist_and_stop_is_sent(tmp_path):
    from mindie_agent.profiler.cli import capture as cli_capture

    receipt = tmp_path / "receipt.json"
    with _profile_http_server() as (endpoint, requests):
        controller = ProfileController(_window(endpoint, tmp_path), receipt_path=receipt)
        started = controller.start()
        assert started["http_status"] == 200
        assert started["external_effect"] == "acknowledged"

        restored = ProfileController.from_receipt(receipt)
        assert restored.state == "open"
        assert collect.load_receipt(receipt)["state"] == "open"
        assert cli_capture.main([
            "http", "stop", "--endpoint", endpoint, "--execution-id", "exec",
            "--profile-dir", str(tmp_path), "--receipt", str(receipt),
        ]) == 0

    assert requests == [
        ("POST", "/start_profile", "application/json"),
        ("POST", "/stop_profile", "application/json"),
    ]
    saved = collect.load_receipt(receipt)
    assert saved["state"] == "closed"
    assert [action["action"] for action in saved["actions"]] == ["start_profile", "stop_profile"]


def test_receipt_mismatch_is_explicit(tmp_path):
    from mindie_agent.profiler.cli import capture as cli_capture

    receipt = tmp_path / "receipt.json"
    controller = ProfileController(
        ProfileWindowInjection(
            enabled=True, framework="vllm", profiler="torch",
            profile_dir="/tmp/p", endpoint="http://127.0.0.1:9",
            execution_id="exec", source="cli"),
        receipt_path=receipt)
    controller.state = "open"
    controller._persist()
    with pytest.raises(ProfilerUsageError, match="receipt does not match"):
        cli_capture.main([
            "http", "stop", "--endpoint", "http://127.0.0.1:9", "--execution-id", "other",
            "--profile-dir", "/tmp/p", "--receipt", str(receipt)])


def test_lost_response_after_send_is_unknown():
    with _profile_http_server(response="disconnect") as (endpoint, requests):
        result = post_profile_action(endpoint, "start_profile", execution_id="exec", timeout=1)
    assert requests == [("POST", "/start_profile", "application/json")]
    assert result["status"] == "unknown"
    assert result["sent"] is True
    assert result["external_effect"] == "unknown"
    assert result["error"]["code"] == "response_lost"
    assert "RemoteDisconnected" in result["error"]["message"]
    assert result["reconcile"]["request_id"] == result["request_id"]


def test_msprof_db_discovery_and_explicit_trace_rejection(tmp_path):
    assert is_capture_db_name("ascend_pytorch_profiler_0.db")
    assert is_capture_db_name("msprof_20260427201914.db")
    assert not is_capture_db_name("msprof_20260427201914.db-wal")
    assert not is_capture_db_name("ascend_pytorch_profiler_index.db")

    rank = tmp_path / "rank0"
    rank.mkdir()
    sqlite3.connect(rank / "msprof_20260427201914.db").close()
    sources = discover_rank_sources(tmp_path)
    assert sources and Path(sources[0].db_path).name == "msprof_20260427201914.db"

    trace = tmp_path / "trace_view.json"
    trace.write_text("[]", encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match="trace subcommands"):
        discover_rank_sources(trace)


def test_steps_file_preserves_decimal_microsecond_boundaries(tmp_path):
    steps = tmp_path / "steps.json"
    steps.write_text(
        '{"steps":[{"step":1,"start_us":1794498607945364.529,'
        '"end_us":1794498607945365.529}]}', encoding="utf-8")
    window = load_steps_file(steps)[0]
    assert window.start_ns == 1794498607945364529
    assert window.end_ns == 1794498607945365529


def test_trace_points_and_numeric_string_ts_survive_streaming(tmp_path):
    trace = tmp_path / "trace_view.json"
    trace.write_text(json.dumps([
        {"name": "flow_start", "ph": "s", "ts": "1763456164889915.460",
         "pid": 1, "tid": 2},
        {"name": "flow_end", "ph": "f", "ts": "1763456164890000.000",
         "pid": 1, "tid": 2},
        {"name": "kernel", "ph": "X", "ts": 1763456164889915.460,
         "dur": 10, "pid": 1, "tid": 2},
    ]), encoding="utf-8")
    rows = list(iter_trace_events(trace))
    assert [row["name"] for row in rows] == ["flow_start", "flow_end", "kernel"]
    assert _ns_from_us(rows[0]["ts"]) == 1763456164889915460
    assert _ns_from_us(rows[1]["ts"]) == 1763456164890000000
    assert _ns_from_us(rows[2]["ts"]) == 1763456164889915500


def test_sql_interrupt_is_not_an_empty_string_map():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT)")
    con.executemany(
        "INSERT INTO STRING_IDS(id,value) VALUES(?,?)",
        [(index, "x" * 128) for index in range(200_000)])
    con.set_progress_handler(lambda: 1, 1000)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        string_ids_map(con)
    con.close()


def _sealed_wal_snapshot(directory):
    db = directory / "analysis.db"
    live = directory / "live.db"
    with closing(sqlite3.connect(live)) as writer:
        writer.execute("CREATE TABLE measurement(value INTEGER)")
        writer.execute("INSERT INTO measurement VALUES (42)")
        writer.commit()
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        shutil.copyfile(live, db)
        writer.execute("INSERT INTO measurement VALUES (99)")
        writer.commit()
        assert Path(f"{live}-wal").stat().st_size > 32
    return db


@pytest.mark.skipif(os.name != "posix", reason="the WAL fixture uses a dangling symlink")
def test_sealed_db_retries_with_immutable_open(tmp_path):
    db = _sealed_wal_snapshot(tmp_path)
    wal = Path(f"{db}-wal")
    # A dangling link cannot be opened/created as a WAL even as root, while
    # the sidecar has no file backing that could contain uncheckpointed data.
    wal.symlink_to(tmp_path / "unavailable" / "journal")
    assert not wal.exists()
    assert not Path(f"{db}-shm").exists()

    with (
        closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as ordinary,
        pytest.raises(sqlite3.OperationalError, match="unable to open database file") as error,
    ):
        ordinary.execute("SELECT value FROM measurement").fetchall()
    assert error.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN

    with closing(open_readonly(db, allow_pragma=True)) as immutable:
        assert immutable.execute("SELECT value FROM measurement").fetchall() == [(42,)]
        assert immutable.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            immutable.execute("INSERT INTO measurement VALUES (7)")


def test_wait_overlap_index_reads_incoming_correlations():
    scope = {"observation_id": "obs", "window_start_ns": 0,
             "window_end_ns": 1_000_000, "step": 1, "rank": 0, "device_id": "2"}
    anchor = KernelEvent("anchor", start_us=100.0, duration_us=100.0,
                         stream_id=7, event_id="anchor", **scope)
    peer = KernelEvent("peer", start_us=100.0, duration_us=100.0, stream_id=8,
                       event_id="peer", related_event_ids=("anchor",), **scope)
    index = WaitOverlapIndex([anchor, peer])
    assert WaitOverlapIndex([anchor]).find(anchor, (100.0, 200.0), min_overlap_ratio=0.5) is None
    assert index.find(anchor, (100.0, 200.0), min_overlap_ratio=0.5) == (peer, 1.0, 100_000)


def test_zero_duration_join_after_idle_gap_keeps_true_overlap():
    def node(identifier, stream, start, duration, deps=()):
        return {"id": identifier, "stream_id": stream, "duration_us": duration,
                "start_us": start, "dependencies": list(deps)}

    for join_at in (10, 30):
        region = ParallelRegion("r", nodes=(
            node("a", 0, 0, 10), node("b", 1, 0, 10), node("c", 2, 0, 10),
            node("join", 0, join_at, 0, ("a", "b", "c")),
        ), event_pairs=1, graph_mode="full")
        diagnostic = diagnose_region(region)
        assert diagnostic.code == "OK"
        assert diagnostic.overlap_pct == 100.0


@pytest.fixture
def cann_cpu_layout(tmp_path, monkeypatch):
    from mindie_agent.core.ascend_env import preferred_cann_arch_dirs
    from mindie_agent.profiler.capture.cann_abi import _INJECTION_SYMBOLS, _PROFILER_SYMBOLS

    if not (cc := shutil.which("cc") or shutil.which("gcc")):
        pytest.skip("a C compiler is required for the native ABI probe")

    root = tmp_path / "cann"
    arch = root / preferred_cann_arch_dirs()[0]
    headers = arch / "include" / "acl"
    headers.mkdir(parents=True)
    libraries = arch / "lib64"
    libraries.mkdir()
    (arch / "ascend_toolkit_install.info").write_text("version=9.2.1\n", encoding="utf-8")
    for header in (headers / "acl_rt.h", headers / "acl_prof.h", headers.parent / "mspti.h"):
        header.write_text("/* CPU ABI discovery fixture */\n", encoding="utf-8")
    source = tmp_path / "symbols.c"
    source.write_text(
        "".join(f"void {symbol}(void) {{}}\n" for symbol in (*_INJECTION_SYMBOLS, *_PROFILER_SYMBOLS["fast"])),
        encoding="utf-8",
    )
    library = libraries / "libascendcl.so"
    build = run_owned(ProcessSpec(
        (cc, "-shared", "-fPIC", str(source), "-o", str(library)), Deadline.from_timeout(10),
    ))
    assert build.exit_code == 0, build.stderr.decode()
    os.link(library, libraries / "libmspti.so")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    return root, bin_dir / "gcc", cc


@pytest.fixture
def capture_cpu_lease(cann_cpu_layout, monkeypatch):
    from mindie_agent.profiler.capture.lease_receipt import parse_lease_receipt

    _root, compiler, _cc = cann_cpu_layout
    # The controller runs the real npu-smi command boundary against a CPU
    # fixture with the same format as the vendor inventory.
    npu_smi = compiler.with_name("npu-smi")
    npu_smi.write_text("""#!/bin/sh
case "$*" in
    info)
        cat <<'INVENTORY'
| NPU Name    | Health       | Power(W) Temp(C) |
| Chip Phy-ID | Bus-Id       | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
+===+===+===+
| 0 910C      | OK           | 82.5 40                |
| 0 0         | 0000:C1:00.0 | 0 0/0 20/65536         |
| No running processes found in NPU 0 |
INVENTORY
        ;;
    *) exit 2 ;;
esac
""", encoding="utf-8")
    npu_smi.chmod(0o755)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("MINDIE_LEASE_OWNER", "profiler-test")
    expires = datetime.now(UTC) + timedelta(minutes=2)
    return parse_lease_receipt({
        "schema_version": "mindie-lease-receipt/1", "lease_id": "test-profiler-cpu",
        "owner": "profiler-test", "state": "active", "receipt_unconfirmed": False,
        "resources_released": False, "expires_at": expires.isoformat(),
        "fence_token": 1, "coordination_epoch": 1,
        "allowed_phy_ids": [0], "ascend_rt_visible_devices": "0",
    })


def _preload_compiler(path, program):
    path.write_text(f"#!{sys.executable}\n" + program, encoding="utf-8")
    path.chmod(0o755)


def _assert_cold_build_timeout(tmp_path, cann_cpu_layout, capture_cpu_lease, *,
                               requested_outer_s, upper_wall_s):
    from mindie_agent.profiler.capture.native_capture import capture_profile

    cann_root, compiler, _cc = cann_cpu_layout
    started_file, finished_file = tmp_path / "started", tmp_path / "finished"
    _preload_compiler(compiler,
        "from pathlib import Path\nimport sys, time\n"
        f"Path({str(started_file)!r}).write_text(' '.join(sys.argv[1:]))\n"
        f"time.sleep(3)\nPath({str(finished_file)!r}).touch()\n")
    cache = tmp_path / "cache"
    command_started = tmp_path / "command-started"
    report = capture_profile(
        command=[sys.executable, "-c", f"from pathlib import Path; Path({str(command_started)!r}).touch()"],
        cann_root=cann_root, cache_root=cache, output_dir=tmp_path / "capture", gear="fast",
        warmup_timeout_s=0.15, capture_timeout_s=0.15, export_timeout_s=0.0,
        cleanup_grace_s=0.1, outer_timeout_s=requested_outer_s,
        lease_overlay=capture_cpu_lease, extra_env=capture_cpu_lease["env"],
    )
    assert report["status"] == "failed"
    assert report["failure_class"] == "timeout"
    assert "shim build deadline" in report["notes"][0]
    assert "-DMINDIE_CAPTURE_MSPTI_ONLY" in started_file.read_text()
    assert not finished_file.exists()
    assert not command_started.exists()
    assert not list(cache.glob("*.so"))
    assert report["elapsed_ms"] < 1000 * upper_wall_s


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN ABI discovery requires Linux")
def test_shim_builder_reports_expired_budget_before_lock(tmp_path, cann_cpu_layout):
    from mindie_agent.profiler.capture import cann_abi

    root, _, compiler = cann_cpu_layout
    install = cann_abi.discover_cann9(root)
    cache = tmp_path / "cache"
    expired = Deadline.from_timeout(0.0, cleanup_grace_s=0.0)
    with pytest.raises(cann_abi.ShimBuildTimeoutError, match="before acquiring the shim build lock"):
        cann_abi.ensure_capture_shim_binary(install, cache_root=cache, compiler=compiler, deadline=expired)
    assert not list(cache.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN ABI discovery requires Linux")
def test_native_capture_caps_cold_shim_build_to_remaining_budget(tmp_path, cann_cpu_layout, capture_cpu_lease):
    _assert_cold_build_timeout(
        tmp_path, cann_cpu_layout, capture_cpu_lease, requested_outer_s=0.5, upper_wall_s=0.95,
    )

# ------------------------------------------------- Round-2 final audit closure
def test_compact_ascend_sku_normalizes_before_qualified_lookup():
    from mindie_agent.profiler.abi.hardware_presets import resolve_hardware_preset
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _detect_hardware

    expected = {
        "Ascend9109362": "Ascend910_9362",
        "Ascend9109382": "Ascend910_9382",
        "Ascend9109392": "Ascend910_9392",
        "Ascend950PR9579": "Ascend950PR_9579",
    }
    for compact, sku in expected.items():
        assert _resolve_hw_token(compact, strict=False) == sku
        assert _resolve_hw_token(compact, strict=True) == sku
    assert resolve_hardware_preset("Ascend910_9362").memory_bandwidth_bytes_per_s == 1.6e12
    assert _detect_hardware(
        None, {"host": "Ascend9109362"}, {}, {}, {}, None,
        []) == "Ascend910_9362"
    assert _detect_hardware(
        "Ascend9109362", {}, {}, {}, {}, None, []) == "Ascend910_9362"
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized"):
        _resolve_hw_token("Ascend9109999", strict=True)


def test_post_send_connection_refused_is_unknown():
    # A refusal from TCP connect is pre-send. A peer closing after receiving a
    # request, including a truncated response, cannot establish its effect.
    with socket.socket() as unopened:
        unopened.bind(("127.0.0.1", 0))
        refused_endpoint = f"http://127.0.0.1:{unopened.getsockname()[1]}"
    # Darwin can drop SYNs to bound, non-listening sockets. A closed port produces a real refusal.
    refused = post_profile_action(refused_endpoint, "start_profile", execution_id="exec", timeout=1)
    assert refused["sent"] is False
    assert refused["status"] == "failed"
    assert refused["error"]["code"] == "connect_failed"
    assert refused["reconcile"] is None

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(2)
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}"
        requests = []

        def send_partial_response():
            with listener.accept()[0] as conn, conn.makefile("rb") as request:
                conn.settimeout(2)
                requests.append(request.readline())
                while request.readline() not in (b"\r\n", b""):
                    pass
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n{}")

        peer = Thread(target=send_partial_response)
        peer.start()
        try:
            result = post_profile_action(endpoint, "start_profile", execution_id="exec", timeout=1)
        finally:
            peer.join(timeout=3)
    assert requests == [b"POST /start_profile HTTP/1.1\r\n"]
    assert result["sent"] is True
    assert result["status"] == "unknown"
    assert result["external_effect"] == "unknown"
    assert result["error"]["code"] == "response_lost"
    assert result["reconcile"]["request_id"] == result["request_id"]


def test_multi_window_pmu_cache_is_released_per_window(tmp_path):
    from mindie_agent.profiler.sources.sources_db import DbSource, probe_db
    from test_profiler_review_r1_contracts import _create_db, _Ids, _insert_pmu, _insert_task

    db_path = tmp_path / "multi_window_pmu.db"
    _create_db(db_path, indexed=False)
    with closing(sqlite3.connect(db_path)) as con:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_task(con, ids, 2, 101_000, 102_000)
        _insert_pmu(con, 1, ids("aic_mac_ratio"), 0.25)
        _insert_pmu(con, 2, ids("aic_mac_ratio"), 0.50)
        con.commit()

    source = DbSource(probe_db(db_path))
    windows = [Window(0, 3_000, step=0, label="0"),
               Window(100_000, 103_000, step=1, label="1")]
    cached_ids = []
    iter_code = DbSource.iter_window.__code__

    def observe_bind(frame, event, _arg):
        if event == "call" and frame.f_code is iter_code and frame.f_locals["self"] is source:
            cached_ids.append(set(source._pmu_cache or {}))

    previous = sys.getprofile()
    sys.setprofile(observe_bind)
    try:
        rows = source.iter_windows(windows, max_rows=500)
    finally:
        sys.setprofile(previous)
    assert cached_ids == [{1}, {2}]
    assert source._pmu_cache is None
    assert [stats.pmu_rows for _events, stats in rows] == [1, 1]
    assert [dict(ev.pmu) for events, _stats in rows for ev in events] == [
        {"aic_mac_ratio": 0.25}, {"aic_mac_ratio": 0.50},
    ]


@pytest.mark.skipif(os.name != "posix", reason="the WAL fixture uses a dangling symlink")
def test_deferred_sqlite_open_probe_retries_immutable(tmp_path):
    db = _sealed_wal_snapshot(tmp_path)
    wal = Path(f"{db}-wal")
    wal.mkdir()  # SQLite cannot open a directory as a WAL file.
    with (
        closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as deferred,
        pytest.raises(sqlite3.OperationalError, match="unable to open database file") as original,
    ):
        deferred.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    assert original.value.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN

    with pytest.raises(ProfilerQueryError, match="cannot open profiler db") as refused:
        open_readonly(db)
    assert refused.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN

    wal.rmdir()
    wal.symlink_to(tmp_path / "unavailable" / "journal")
    with closing(open_readonly(db)) as reopened:
        assert reopened.execute("SELECT value FROM measurement").fetchone() == (42,)
    assert not wal.exists()


def test_idle_join_keeps_ok_but_event_wait_consuming_gain_is_a4():
    def node(identifier, stream, start, duration):
        return {"id": identifier, "stream_id": stream,
                "duration_us": duration, "start_us": start}

    events = [{"id": "done_b", "record": "b", "wait": "join"},
              {"id": "done_c", "record": "c", "wait": "join"}]
    for join_at in (30, 31, 40):
        diagnostic = diagnose_region({
            "name": "idle-join", "nodes": [
                node("a", 0, 0, 10), node("b", 1, 0, 10),
                node("c", 2, 0, 10), node("join", 0, join_at, 0),
            ], "events": events,
        })
        assert diagnostic.code == "OK"
        assert diagnostic.overlap_pct == 100.0
        assert diagnostic.details["cross_stream_event_delays_us"] == {}

    eroded = diagnose_region({
        "name": "event-erosion", "nodes": [
            node("a", 0, 0, 10), node("b", 1, 8.5, 10),
            node("join", 0, 9, 0),
        ], "events": [{"id": "done_b", "record": "b", "wait": "join"}],
    })
    assert eroded.code == "A4"
    assert eroded.overlap_pct > 5.0
    assert eroded.net_speedup_us == 0.0
    assert eroded.details["solved_event_delay_us"] > 0.0
    assert eroded.details["event_loss_us"] > 0.0


def test_msprof_db_inside_mindstudio_output_is_a_single_prof_rank(tmp_path):
    rank = tmp_path / "PROF_0"
    mindstudio = rank / "mindstudio_profiler_output"
    mindstudio.mkdir(parents=True)
    sqlite3.connect(mindstudio / "msprof_20260427201914.db").close()

    source, = discover_rank_sources(tmp_path)
    assert Path(source.rank_dir) == rank.resolve()
    assert source.rank_id != "mindstudio_profiler_output"
    assert Path(source.db_path).name == "msprof_20260427201914.db"


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN ABI discovery requires Linux")
def test_worker_warmup_clock_starts_when_session_is_armed(tmp_path, cann_cpu_layout, capture_cpu_lease):
    from mindie_agent.profiler.capture.native_capture import capture_profile
    from mindie_agent.profiler.capture.native_capture_shm import (
        GEAR_FAST_MSPTI,
        PHASE_STOP_NOW,
        CaptureShmSession,
        resolve_shm_backing_path,
    )

    cann_root, compiler, cc = cann_cpu_layout
    ended = tmp_path / "compiler-finished"
    source = tmp_path / "capture-probe.c"
    source.write_text("void cpu_capture_probe(void) {}\n", encoding="utf-8")
    _preload_compiler(compiler,
        "from pathlib import Path\nimport subprocess, sys, time\n"
        "time.sleep(0.25)\n"
        f"subprocess.run([{cc!r}, '-shared', '-fPIC', {str(source)!r}, "
        "sys.argv[sys.argv.index('-o')], sys.argv[sys.argv.index('-o') + 1]], check=True)\n"
        f"Path({str(ended)!r}).write_text(str(time.monotonic_ns()))\n")
    session_id = "cap_warmup"
    shm = resolve_shm_backing_path(session_id, shm_dir=tmp_path)
    finished = ThreadEvent()
    stopped_at = []
    with CaptureShmSession(shm, create=True, unlink_on_close=True) as standby:
        standby.view.header.gear = GEAR_FAST_MSPTI

        def observe_stop():
            while not finished.is_set():
                if standby.view.header.desired_phase == PHASE_STOP_NOW:
                    stopped_at.append(standby.view.header.controller_stop_mono_ns)
                    return
                finished.wait(0.001)

        observer = Thread(target=observe_stop)
        observer.start()
        try:
            report = capture_profile(
                attach_session_id=session_id, cann_root=cann_root, shm_dir=tmp_path,
                cache_root=tmp_path / "cache", output_dir=tmp_path / "capture",
                warmup_timeout_s=0.2, capture_timeout_s=0.1, export_timeout_s=0,
                cleanup_grace_s=0.05, outer_timeout_s=2,
                lease_overlay=capture_cpu_lease, extra_env=capture_cpu_lease["env"],
            )
        finally:
            finished.set()
            observer.join()
        armed_at = standby.view.header.controller_arm_mono_ns
        assert standby.view.header.generation == 1
    [stop_at] = stopped_at
    assert int(ended.read_text()) < armed_at
    assert stop_at - armed_at >= 200_000_000
    assert report["cleanup_observed"] is True
    assert report["status"] == "failed"
    assert report["failure_class"] == "no_steps_detected"
    assert report["worker_count"] == 0
    assert "warmup_timeout_exceeded:0.2s" in report["notes"]


def test_oversized_pmu_window_streams_instead_of_retaining_raw_rows(tmp_path):
    from mindie_agent.profiler.sources.sources_db import _PMU_PRIME_ROW_CAP, DbSource, probe_db
    from test_profiler_review_r1_contracts import _create_db, _Ids, _insert_pmu, _insert_task

    db_path = tmp_path / "oversized_pmu.db"
    _create_db(db_path, indexed=False)
    with closing(sqlite3.connect(db_path)) as con:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_task(con, ids, 2, 2_000, 2_500)
        _insert_pmu(con, 1, ids("aic_mac_ratio"), 0.25)
        _insert_pmu(con, 1, ids("aic_mte2_ratio"), 0.50)
        repeated_metric = ids("aic_mac_ratio")
        con.executemany("INSERT INTO TASK_PMU_INFO VALUES (?, ?, ?)",
                        ((2, repeated_metric, 0.75) for _ in range(_PMU_PRIME_ROW_CAP - 1)))
        con.commit()

    source = DbSource(probe_db(db_path))
    window = Window(0, 3_000, step=0, label="0")
    max_rows = _PMU_PRIME_ROW_CAP
    with closing(open_readonly(db_path, allow_pragma=True)) as con:
        source._prime_pmu_cache(con, [window], max_rows=max_rows)
    assert source._pmu_cache is None

    [(events, stats)] = source.iter_windows([window], max_rows=max_rows)
    assert source._pmu_cache is None
    assert stats.pmu_rows == _PMU_PRIME_ROW_CAP + 1
    event, repeated = sorted(events, key=lambda item: item.start_ns)
    assert event.pmu_status == "bound"
    assert dict(event.pmu) == {"aic_mac_ratio": 0.25, "aic_mte2_ratio": 0.5}
    assert repeated.pmu_status == "duplicate_metric_rows"
    assert repeated.pmu == ()
    assert repeated.pmu_provenance["raw_rows"] == _PMU_PRIME_ROW_CAP - 1


def test_r2_compact_sku_inside_hostname_resolves_exact_profile():
    assert _resolve_hw_token("node-Ascend9109362") == "Ascend910_9362"
    assert _resolve_hw_token("node04-ascend950pr958b-n1") == "Ascend950PR_958b"


def test_r2_concurrent_iter_windows_share_dbsource_without_pmu_steal(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from mindie_agent.profiler.sources.sources_db import DbSource, probe_db
    from test_profiler_review_r1_contracts import (
        _create_db,
        _Ids,
        _insert_pmu,
        _insert_task,
    )

    db_path = tmp_path / "concurrent_pmu.db"
    _create_db(db_path, indexed=False)
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        _insert_task(con, ids, 1, 1_000, 2_000)
        _insert_task(con, ids, 2, 101_000, 102_000)
        _insert_pmu(con, 1, ids("aic_mac_ratio"), 0.25)
        _insert_pmu(con, 2, ids("aic_mac_ratio"), 0.50)
        con.commit()
    finally:
        con.close()

    source = DbSource(probe_db(db_path))
    windows = [Window(0, 3_000, step=0, label="0"),
               Window(100_000, 103_000, step=1, label="1")]
    for _ in range(16):
        with ThreadPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(
                lambda _: source.iter_windows(windows, max_rows=500), range(4)))
        for batch in runs:
            assert [ev.pmu_status for events, _ in batch for ev in events] == [
                "bound", "bound"
            ]


def test_r2_open_readonly_never_retries_sqlite_busy_as_immutable(tmp_path):
    db = tmp_path / "busy.db"
    writer = sqlite3.connect(db, isolation_level=None)
    try:
        writer.execute("PRAGMA journal_mode = DELETE")
        writer.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("CREATE TABLE measurement (value INTEGER)")
        writer.execute("INSERT INTO measurement VALUES (42)")
        with pytest.raises(ProfilerQueryError, match="locked"):
            open_readonly(db, timeout_s=0.1)
        writer.execute("COMMIT")
        reader = open_readonly(db)
        try:
            assert reader.execute("SELECT value FROM measurement").fetchall() == [(42,)]
        finally:
            reader.close()
    finally:
        writer.close()


def test_r2_cross_stream_event_reversing_parallel_gain_reports_a4():
    eroded = diagnose_region({
        "name": "producer-consumer-reversal",
        "nodes": [
            {"id": "consumer", "stream_id": 0, "start_us": 0.0, "duration_us": 4.0},
            {"id": "producer", "stream_id": 1, "start_us": 2.0, "duration_us": 2.0},
            {"id": "other", "stream_id": 1, "start_us": 4.0, "duration_us": 2.0},
        ],
        "events": [{"id": "ev", "record": "producer", "wait": "consumer"}],
    })
    assert eroded.code == "A4"
    assert eroded.wall_us == pytest.approx(9.5)
    assert eroded.details["potential_gain_us"] == pytest.approx(2.0)


def test_r2_recursive_inventory_discovers_db_only_mindstudio_capture(tmp_path):
    from mindie_agent.profiler.analyze.inventory import inventory_profile

    db = tmp_path / "PROF_0" / "mindstudio_profiler_output" / "msprof_1.db"
    db.parent.mkdir(parents=True)
    con = sqlite3.connect(db)
    try:
        con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute(
            "CREATE TABLE TASK (globalTaskId INTEGER, startNs INTEGER, endNs INTEGER,"
            " deviceId INTEGER, streamId INTEGER, taskId INTEGER)")
        con.commit()
    finally:
        con.close()
    inv = inventory_profile(tmp_path)
    assert inv["rank_count"] == 1


# ------------------------------------------------- Round-3 final gate closure
def test_r3_unregistered_qualified_sku_never_falls_back_to_default_bandwidth():
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _detect_hardware

    assert _detect_hardware(
        None, {"host": "node04-ascend950pr958b-n1"}, {}, {}, {}, None, []
    ) == "Ascend950PR_958b"
    with pytest.raises(ProfilerUsageError, match="unsupported or unrecognized hardware"):
        _detect_hardware(
            None, {"host": "node-Ascend9109999"}, {}, {}, {}, None, []
        )


def test_r3_hardware_spec_rejects_unimplemented_fp8_on_a3():
    from mindie_agent.profiler.abi.hardware_presets import HardwareSpec

    with pytest.raises(ProfilerUsageError, match="hardware_compute_dtype_unsupported"):
        HardwareSpec.from_sku("Ascend910_9392", dtype="fp8_e4m3")
    a5_fp8 = HardwareSpec.from_sku("Ascend950DT_9581", dtype="fp8_e4m3")
    assert a5_fp8.peak_flops_per_s > 0


@pytest.mark.skipif(os.name != "posix", reason="receipt write failure uses POSIX RLIMIT_FSIZE")
def test_r3_enospc_after_start_and_on_from_receipt_preserves_stop_path(tmp_path):
    import resource

    receipt = tmp_path / "receipt.json"
    open_receipt = tmp_path / "open_receipt.json"
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)

    def cap_receipt_after_post(path):
        if path == "/start_profile":
            # The pending receipt is already durable when the POST arrives.
            # Bound the next atomic write using the OS rather than the writer.
            resource.setrlimit(resource.RLIMIT_FSIZE, (512, limits[1]))

    with _profile_http_server(on_post=cap_receipt_after_post) as (endpoint, requests):
        injection = _window(endpoint, tmp_path)
        controller = ProfileController(injection, receipt_path=receipt)
        try:
            started = controller.start()
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)

        assert started["status"] == "ok"
        assert started["receipt_unconfirmed"] is True
        assert os.strerror(errno.EFBIG) in started["receipt_warning"]
        assert controller.state == "open"
        persisted = collect.load_receipt(receipt)
        assert persisted["state"] == "unknown"
        assert persisted["pending_unknown"]["request_id"] == started["request_id"]
        assert not list(tmp_path.glob(".receipt.json.*.tmp"))

        open_receipt.write_text(json.dumps({
            **persisted, "state": "open", "pending_unknown": None, "actions": [started],
        }), encoding="utf-8")
        stopped = controller.stop()
        assert stopped["status"] == "ok"
        assert collect.load_receipt(receipt)["state"] == "closed"
        restored = ProfileController.from_receipt(open_receipt)
        assert restored.state == "open"
        stopped2 = restored.stop()
        assert stopped2["status"] == "ok"
        assert collect.load_receipt(open_receipt)["state"] == "closed"
    assert [path for _method, path, _content_type in requests] == [
        "/start_profile", "/stop_profile", "/stop_profile",
    ]


def test_r3_sidecar_published_during_first_cantopen_blocks_immutable_retry(tmp_path):
    db = _sealed_wal_snapshot(tmp_path)
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", """
import json
import sqlite3
import sys
from pathlib import Path

from mindie_agent.profiler.sources.events import ProfilerQueryError
from mindie_agent.profiler.sources.sql import open_readonly

db = Path(sys.argv[1])
wal = Path(f"{db}-wal")
attempts = []

def publish_sidecar(event, args):
    if event == "sqlite3.connect":
        attempts.append(args[0])
        if len(attempts) == 1:
            wal.mkdir()

# Observe the first real connect, after the sealed check and before SQLite
# reads the schema with the newly published WAL path.
sys.addaudithook(publish_sidecar)
try:
    open_readonly(db).close()
except ProfilerQueryError as exc:
    print(json.dumps({"code": exc.__cause__.sqlite_errorcode, "attempts": attempts}))
else:
    raise AssertionError("a newly published sidecar must prevent immutable access")
""", str(db)),
        Deadline.from_timeout(5),
    ))
    assert result.exit_code == 0, result.stderr.decode()
    outcome = json.loads(result.stdout)
    assert outcome["code"] == sqlite3.SQLITE_CANTOPEN
    assert outcome["attempts"] == [db.resolve().as_uri() + "?mode=ro"]
    assert Path(f"{db}-wal").is_dir()


def test_r3_comm_schedule_row_retains_single_task_occurrence_count(tmp_path):
    from mindie_agent.profiler.sources.sources_db import DbSource, probe_db
    from test_profiler_review_r1_contracts import _create_db, _Ids

    db_path = tmp_path / "comm_sched_single.db"
    _create_db(db_path, indexed=False)
    con = sqlite3.connect(db_path)
    try:
        ids = _Ids(con)
        con.execute(
            "CREATE TABLE COMMUNICATION_SCHEDULE_TASK_INFO ("
            "globalTaskId INTEGER, name INTEGER, opType INTEGER, taskType INTEGER)"
        )
        con.execute(
            "INSERT INTO TASK (globalTaskId, startNs, endNs, deviceId, streamId, taskId) "
            "VALUES (3, 1000, 2000, 0, 1, 7)"
        )
        con.execute(
            "INSERT INTO COMMUNICATION_SCHEDULE_TASK_INFO VALUES (?, ?, ?, ?)",
            (3, ids("hcom_allReduce_"), ids("HcomAllReduce"), ids("Notify_Wait")),
        )
        con.commit()
    finally:
        con.close()
    source = DbSource(probe_db(db_path))
    events, _ = source.iter_window(Window(0, 5_000, step=0, label="0"))
    sched_ev = next(ev for ev in events if ev.table == "COMMUNICATION_SCHEDULE_TASK_INFO")
    assert sched_ev.task_occurrences_full_capture == 1


def test_r3_200_decode_rows_do_not_crowd_out_profiler_step_and_provenance(tmp_path):
    from mindie_agent.profiler.analyze.analyze_windows import resolve_auto_step_windows
    from mindie_agent.profiler.analyze.inventory import inventory_profile

    rank_dir = tmp_path / "rank_0"
    rank_dir.mkdir()
    db = rank_dir / "ascend_pytorch_profiler_0.db"
    con = sqlite3.connect(db)
    try:
        con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
        con.execute("INSERT INTO STRING_IDS VALUES (1, 'decode'), (2, 'ProfilerStep#1')")
        con.execute(
            "CREATE TABLE PYTORCH_API (name INTEGER, startNs INTEGER, endNs INTEGER, globalTid INTEGER)"
        )
        con.execute(
            "CREATE TABLE TASK (globalTaskId INTEGER, startNs INTEGER, endNs INTEGER,"
            " deviceId INTEGER, streamId INTEGER, taskId INTEGER)"
        )
        for idx in range(250):
            con.execute(
                "INSERT INTO PYTORCH_API VALUES (1, ?, ?, 10)",
                (100 + idx * 10, 105 + idx * 10),
            )
        con.execute("INSERT INTO PYTORCH_API VALUES (2, 10000, 20000, 10)")
        con.commit()
    finally:
        con.close()
    inv = inventory_profile(db)
    steps = inv["ranks"][0]["native_step_windows"]
    assert len(steps) == 1 and steps[0]["step"] == 1
    sources = discover_rank_sources(tmp_path, source="db")
    by_rank, prov = resolve_auto_step_windows(tmp_path, sources)
    assert len(by_rank["rank_0"]) == 1
    assert prov["source_table"] == "PYTORCH_API"
    assert prov["source_tables"] == {"rank_0": "PYTORCH_API"}


def test_r3_correlate_auto_step_ignores_skipped_second_rank_without_steps(tmp_path):
    from mindie_agent.profiler.analyze.correlate import correlate_profile

    for rank_idx, with_step in ((0, True), (1, False)):
        rdir = tmp_path / f"rank_{rank_idx}"
        rdir.mkdir()
        db = rdir / f"ascend_pytorch_profiler_{rank_idx}.db"
        con = sqlite3.connect(db)
        try:
            con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute("INSERT INTO STRING_IDS VALUES (1, 'ProfilerStep#1'), (2, 'MatMul')")
            con.execute(
                "CREATE TABLE PYTORCH_API ("
                "startNs INTEGER, endNs INTEGER, globalTid INTEGER, connectionId INTEGER, name INTEGER)"
            )
            con.execute(
                "CREATE TABLE TASK ("
                "startNs INTEGER, endNs INTEGER, deviceId INTEGER, connectionId INTEGER,"
                " globalTaskId INTEGER, streamId INTEGER, taskId INTEGER)"
            )
            con.execute("INSERT INTO TASK VALUES (1200, 1800, 0, 1, 1, 1, 1)")
            if with_step:
                con.execute("INSERT INTO PYTORCH_API VALUES (1000, 2000, 1, 1, 1)")
            con.commit()
        finally:
            con.close()
    result = correlate_profile(tmp_path, auto_step=True)
    assert result["rank_selection"]["selected_rank"] == "rank_0"
    assert result["rank_selection"]["skipped_ranks"] == ["rank_1"]


def test_r3_trace_instant_zero_dur_and_nan_decimal_timestamp(tmp_path):
    trace = tmp_path / "trace_view.json"
    trace.write_text(
        '[{"name":"inst","ph":"i","ts":10.0,"dur":0,"pid":1,"tid":1,'
        '"args":{"bad":NaN}},'
        '{"name":"exact","ph":"X","ts":1794498607945364.529,"dur":1.0,"pid":1,"tid":1}]\n',
        encoding="utf-8",
    )
    rows = list(iter_trace_events(trace))
    assert [row["name"] for row in rows] == ["inst", "exact"]
    assert _ns_from_us(rows[0]["ts"]) == 10_000
    assert _ns_from_us(rows[1]["ts"]) == 1794498607945364529


@pytest.mark.skipif(sys.platform != "linux", reason="native CANN ABI discovery requires Linux")
def test_r3_derived_outer_timeout_caps_cold_shim_compilation(tmp_path, cann_cpu_layout, capture_cpu_lease):
    _assert_cold_build_timeout(
        tmp_path, cann_cpu_layout, capture_cpu_lease, requested_outer_s=None, upper_wall_s=0.85,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="native compilation uses Linux process signals")
def test_native_capture_preserves_caller_deadline_during_shim_build(tmp_path, cann_cpu_layout, capture_cpu_lease):
    cann_root, compiler, _cc = cann_cpu_layout
    started = tmp_path / "compiler-was-running"
    # Deliver the caller deadline after the compiler has started. The tiny
    # compiler process then exits on its own even if its caller unwinds.
    _preload_compiler(compiler,
        "import os, signal, time\nfrom pathlib import Path\n"
        f"Path({str(started)!r}).touch()\n"
        "os.kill(os.getppid(), signal.SIGUSR1)\n"
        "time.sleep(0.05)\n")
    proc = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", """
import json
import signal
import sys
from pathlib import Path

from mindie_agent.profiler.capture.native_capture import capture_profile

deadline = TimeoutError("caller deadline expired while compiling the shim")

def expire(_signum, _frame):
    raise deadline

signal.signal(signal.SIGUSR1, expire)
root = Path(sys.argv[1])
lease = json.loads(sys.argv[2])
try:
    report = capture_profile(
        command=[sys.executable, "-c", "raise AssertionError('unexpected workload launch')"],
        cann_root=sys.argv[3], cache_root=root / "cache", output_dir=root / "capture",
        lease_overlay=lease, extra_env=lease["env"],
        warmup_timeout_s=0.25, capture_timeout_s=0.25, cleanup_grace_s=0.1,
        outer_timeout_s=2.0,
    )
except TimeoutError as exc:
    assert exc is deadline
    print("original caller timeout propagated")
else:
    failure = {field: report[field] for field in ("status", "failure_class", "notes")}
    raise AssertionError(f"caller TimeoutError was converted into a capture receipt: {failure}")
""", str(tmp_path), json.dumps(capture_cpu_lease), str(cann_root)),
        Deadline.from_timeout(5),
    ))
    assert started.is_file(), proc.stderr.decode()
    assert proc.exit_code == 0, proc.stderr.decode()
    assert proc.stdout == b"original caller timeout propagated\n"

# ------------------------------------------------- Round-4 over-correction fixes
def test_r4_sku_prefix_digit_host_and_token_range_description():
    from mindie_agent.profiler.sim_export.sim_bridge_catalog import _detect_hardware, _extract_facts
    from mindie_agent.profiler.sim_export.sim_bridge_observed import _bundle_from_mapping

    assert _detect_hardware(
        None, {"host": "node04ascend950pr_958b-n1"}, {}, {}, {}, None, []
    ) == "Ascend950PR_958b"
    bundle = _bundle_from_mapping(
        {
            "host": "node04-ascend950pr958b-n1",
            "description": "prompt range 950-1024 tokens",
            "model_name": "custom-inline",
            "model_config": {
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_hidden_layers": 2,
                "intermediate_size": 3072,
                "vocab_size": 1024,
            },
        },
        None,
    )
    facts = _extract_facts(bundle, {})
    assert facts["hardware"] == "Ascend950PR_958b"


def test_r4_mxfp8_resolves_fp8_cube_on_a5_and_fails_on_a3():
    from mindie_agent.profiler.abi.hardware_presets import HardwareSpec

    a5 = HardwareSpec.from_sku("Ascend950DT_9581", dtype="w8a8_mxfp8")
    assert a5.peak_flops_per_s == pytest.approx(865.0752e12)
    with pytest.raises(ProfilerUsageError, match="hardware_compute_dtype_unsupported"):
        HardwareSpec.from_sku("Ascend910_9392", dtype="w8a8_mxfp8")


def test_r4_batched_matmul_groups_and_qbmm_scale_epilogue():
    from mindie_agent.profiler.abi.native_abi_model import build_plan

    bmm_plan, bmm_err = build_plan({
        "api": {"entry": "aclnnMatmul"},
        "tensors": {
            "x1": {"shape": [8, 64, 64], "dtype": "bf16", "layout": "ND", "role": "input"},
            "x2": {"shape": [8, 64, 64], "dtype": "bf16", "layout": "ND", "role": "input"},
            "out": {"shape": [8, 64, 64], "dtype": "bf16", "layout": "ND", "role": "output"},
        },
    })
    assert bmm_err is None and bmm_plan is not None
    assert dict(bmm_plan.ops[0].metadata).get("matrix_groups") == 8

    # Broadcast [8, 64, 64] x [64, 64] keeps groups=1
    bcast_plan, bcast_err = build_plan({
        "api": {"entry": "aclnnMatmul"},
        "tensors": {
            "x1": {"shape": [8, 64, 64], "dtype": "bf16", "layout": "ND", "role": "input"},
            "x2": {"shape": [64, 64], "dtype": "bf16", "layout": "ND", "role": "input"},
            "out": {"shape": [8, 64, 64], "dtype": "bf16", "layout": "ND", "role": "output"},
        },
    })
    assert bcast_err is None and bcast_plan is not None
    assert dict(bcast_plan.ops[0].metadata).get("matrix_groups", 1) == 1

    plan, err = build_plan({
        "api": {"entry": "QuantBatchMatmulV3"},
        "tensors": {
            "x1": {"shape": [4, 64], "dtype": "int8", "layout": "ND", "role": "input"},
            "x2": {"shape": [64, 64], "dtype": "int8", "layout": "ND", "role": "input"},
            "scale": {"shape": [64], "dtype": "bf16", "layout": "ND", "role": "input"},
            "offset": {"present": False, "role": "input"},
            "pertoken_scale": {"shape": [4], "dtype": "fp32", "layout": "ND", "role": "input"},
            "bias": {"present": False, "role": "input"},
            "y": {"shape": [4, 64], "dtype": "bf16", "layout": "ND", "role": "output"},
        },
    })
    assert err is None and plan is not None
    op = plan.ops[0]
    ep = dict(op.metadata)["matrix_epilogue"]
    assert ep["kind"] == "row_column_scale"
    assert ep["row_scale_bytes"] == pytest.approx(16.0)
    assert ep["column_scale_bytes"] == pytest.approx(128.0)
    assert ep["operations_per_output"] == pytest.approx(2.0)
    assert op.mte2_bytes == pytest.approx(4 * 64 + 64 * 64 + 16 + 128)
    assert op.mte3_bytes == pytest.approx(4 * 64 * 2)
