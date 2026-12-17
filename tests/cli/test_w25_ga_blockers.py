# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""W2.5C regressions through the CLI, MCP protocol, and remote worker."""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import pytest
from mindie_agent import remote
from mindie_agent.core.dfx_progress import ProgressTracker
from mindie_agent.core.observability import register_trace_sink
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_machines_path
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.redact import redact_local
from mindie_agent.mcp import server
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.remote.ssh_pool import RpcConnectionPool

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.tier1
_PRIVATE_IP = "10." + "24.7.19"


def _run(*argv: str, cwd: Path = ROOT, env: tuple[tuple[str, str], ...] = ()) -> ProcessOutcome:
    return run_owned(ProcessSpec(argv, Deadline.from_timeout(15), cwd=cwd, env_overrides=env))


def _tool_result(response: dict) -> dict:
    return json.loads(response["content"][0]["text"])


def test_sim_json_trace_uses_shared_redaction(tmp_path):
    op_id = f"ascend-node-12/{_PRIVATE_IP}"
    run = _run(sys.executable, "-B", "-m", "mindie_agent", "sim", "predict", "--step", "--model", "qwen3-8b",
               "--hardware", "Ascend910_9362", "--prompt-tokens", "128", "--output-tokens", "8",
               "--layers", "1", "--admission-tier", "counterfactual_hypothesis", "--json",
               env=(("MINDIE_DFX_TRACE", "1"), ("MINDIE_DFX_DIR", str(tmp_path)),
                    ("MINDIE_DFX_OP_ID", op_id)))
    assert run.exit_code == 0, run.stderr
    assert isinstance(json.loads(run.stdout), dict)
    trace = next(line for line in run.stderr.splitlines() if line.startswith(b"__MINDIE_DFX_TRACE__ "))
    body = json.loads(trace.split(b" ", 1)[1])
    assert body["exit_code"] == 0
    assert body["op_id"] == redact_local(op_id)[0].redacted_text
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "completed"


def test_sim_child_trace_preserves_documentation_ips():
    from mindie_agent.sim.dfx_trace import redact_dfx_text

    docs = "192.0.2.0 198.51.100.123 203.0.113.255 127.0.0.1"
    assert redact_dfx_text(f"{docs} {_PRIVATE_IP} 8.8.8.8") == f"{docs} [REDACTED:IP] [REDACTED:IP]"


@pytest.mark.parametrize("error", [False, True])
def test_progress_terminal_snapshot_clears_stall(tmp_path, error):
    with ProgressTracker("sim", "compose", dfx_dir=tmp_path, stall_threshold_s=0) as progress:
        progress.stage("materialize_receipt")
        with progress._lock:
            progress._tick()
        assert json.loads((tmp_path / "status.json").read_text())["stall_suspected"]
        if error:
            progress.fail("receipt write failed")
    terminal = json.loads((tmp_path / "status.json").read_text())
    assert terminal["state"] == ("failed" if error else "completed")
    assert terminal["stall_suspected"] is False
    assert terminal["stall_diagnosis"] == ""
    assert '"event":"stall_warning"' in (tmp_path / "progress.jsonl").read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="Uses the Linux subreaper")
def test_remote_job_status_finds_exited_jobs_dfx_and_reports_probe_timeout(tmp_path, monkeypatch):
    from mindie_agent.remote.subreaper_daemon import SubreaperDaemon, uds_call

    cwd = tmp_path / "workspace"
    run_dir = tmp_path / "run"
    jobs_dir = tmp_path / "jobs"
    daemon = SubreaperDaemon(run_dir=run_dir, jobs_dir=jobs_dir)
    job = daemon._build_job_from_req({
        "job_id": "job-7", "command": "mindie profiler analyze --output 'run 1/report.json'",
        "cwd": str(cwd), "yield_ms": 0,
    })
    _, env = daemon._build_shell_argv_and_env(job)
    daemon._sel.close()
    assert Path(job.dfx_dir) == cwd / "run 1/.mindie_dfx"
    assert env["MINDIE_DFX_DIR"] == job.dfx_dir
    with ProgressTracker("profiler", "analyze", dfx_dir=job.dfx_dir):
        pass
    job.state = "completed"
    job.lease_heartbeat_error = "fence_mismatch"
    job.lease_error = "release_denied"
    job_dir = jobs_dir / job.job_id
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps(job.to_state_dict()), encoding="utf-8")

    # Forward the real worker bootstrap and RPC frames. Drop only the Python probe
    # after the marker is written, so the daemon status still arrives over SSH.
    hold_probe = tmp_path / "hold-probe"
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!{sys.executable}\n" + textwrap.dedent(f"""
        import struct
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        from mindie_agent.core.process import SpawnSpec, spawn_owned
        from mindie_agent.remote.ssh_pool import decode_frame_from_stream, decode_frame_payload, encode_frame

        assert sys.argv[-2].endswith("192.0.2.7"), sys.argv[1:]
        source = sys.stdin.buffer
        def forward(stream, destination):
            for chunk in iter(stream.read1, b""):
                destination.write(chunk)
                destination.flush()

        with ThreadPoolExecutor(max_workers=2) as threads, spawn_owned(SpawnSpec(
            ("/bin/sh", "-c", sys.argv[-1]),
        )) as worker:
            threads.submit(forward, worker.stdout, sys.stdout.buffer)
            threads.submit(forward, worker.stderr, sys.stderr.buffer)
            length = source.read(4)
            worker.stdin.write(length + source.read(struct.unpack("!I", length)[0]))
            worker.stdin.flush()
            while source.peek(1):
                frame = decode_frame_from_stream(source)
                metadata, _ = decode_frame_payload(frame)
                if Path({str(hold_probe)!r}).exists() and metadata.get("op") == "python":
                    continue
                worker.stdin.write(encode_frame(frame))
                worker.stdin.flush()
    """), encoding="utf-8")
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("PYTHONPATH", str(ROOT), prepend=os.pathsep)
    req = remote.RemoteJobRequest(
        action=remote.JobAction.STATUS, job_id=job.job_id,
        target=remote.TargetSpec("192.0.2.7", 22, "tester", root=str(cwd),
                                 default_python=sys.executable, source="ssh_config"),
    )
    pool = RpcConnectionPool()
    try:
        options = {
            "pool": pool, "state_dir": tmp_path / "state",
            "subreaper_run_dir": str(run_dir), "subreaper_jobs_dir": str(jobs_dir),
        }
        receipt = remote.remote_job(req, **options)
        assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
        assert receipt.payload["dfx_status"]["classification"] == "completed"
        assert receipt.payload["lease_heartbeat_error"] == "fence_mismatch"
        assert receipt.payload["lease_error"] == "release_denied"

        hold_probe.touch()
        receipt = remote.remote_job(req, **options)
        assert receipt.outcome is OutcomeState.SUCCEEDED, receipt
        assert receipt.payload["state"] == "completed"
        assert "dfx_status" not in receipt.payload
        assert receipt.payload["dfx_probe_error"]["error_code"] == "rpc_timeout"

        hold_probe.unlink()
        status_path = Path(job.dfx_dir) / "status.json"
        status = json.loads(status_path.read_bytes())
        status_path.write_text(json.dumps(status | {"rank_states": [{"rank": 0, _PRIVATE_IP: 0}]}), encoding="utf-8")
        receipt = remote.remote_job(req, **options)
        assert receipt.outcome is OutcomeState.SUCCEEDED, receipt
        probe_error = receipt.payload["dfx_probe_error"]
        assert probe_error["error_code"] == "TypeError"
        assert "[REDACTED:PRIVATE_IP]" in probe_error["message"]
    finally:
        pool.close_all()
        socket = run_dir / "daemon.sock"
        if socket.exists():
            uds_call(socket, {"op": "shutdown"}, timeout_s=2)


def _rpc_server(args, out, **kwargs):
    requests = (
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "dsh"}}},
        {"id": 2, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": args}},
    )
    raw = b"".join(json.dumps({"jsonrpc": "2.0", **msg}).encode() + b"\n" for msg in requests)
    return server.create_server(cli_host="dsh", surface="workflow", in_stream=io.BytesIO(raw),
                                out_stream=out, enable_update_check=False, **kwargs)


@pytest.mark.case_timeout(60)
def test_mcp_workflow_flags_and_uncertain_sync_receipt(tmp_path, monkeypatch):
    from mindie_agent.coord.api import HostProbeResult, MachineRecord
    from mindie_agent.coord.fleet_probe import _write_probe_cache, default_probe_cache_path
    from mindie_agent.coord.machines import upsert_machine
    from mindie_agent.workflows.api import FailureClass, UnitExecutionResult, UnitState
    from mindie_agent.workflows.calibrate_stack import build_calibrate_stack_campaign_spec
    from mindie_agent.workflows.kernel import CampaignKernel

    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    campaigns = tmp_path / "campaigns"
    compute = MachineRecord(alias="compute-host", ssh_host="192.0.2.12", ssh_user="tester")
    upsert_machine(compute)
    spec = build_calibrate_stack_campaign_spec(
        framework="vllm-ascend@0.11", sku="Ascend910B4-1", host=compute.alias,
        profile="quick", enable_phase_b=True, campaign_id="run-7",
    )

    def checkpoint_dispatch_lost(ctx):
        ctx.register_pre_dispatch(remote_job_id="checkpoint-read")
        return UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL, failure_class=FailureClass.UNKNOWN_EXTERNAL,
            error_code="CHECKPOINT_DISPATCH_LOST", message="Remote calibration host disconnected after dispatch",
            reconcile_hint={"job": "checkpoint-read"},
        )

    summary = CampaignKernel(state_dir=campaigns).run(spec, checkpoint_dispatch_lost)
    assert summary.state.value == "NEEDS_RECONCILE"
    diagnostics = tmp_path / "diagnostics"
    with ThreadPoolExecutor(max_workers=2) as readers, spawn_owned(SpawnSpec(
        (sys.executable, "-B", "-m", "mindie_agent", "mcp", "--host", "dsh", "--surface", "workflow"),
        cwd=ROOT,
        env_overrides=(("MINDIE_DATA_HOME", str(tmp_path)), ("MINDIE_DIAGNOSTICS_ROOT", str(diagnostics)),
                       ("MINDIE_DISABLE_UPDATE_CHECK", "1"), ("MINDIE_SIM_DISABLE_ACCEL", "1")),
    )) as proc:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        stderr = readers.submit(proc.stderr.read)

        def request(request_id, method, params):
            msg = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            proc.stdin.write(json.dumps(msg).encode() + b"\n")
            proc.stdin.flush()
            reply = readers.submit(proc.stdout.readline).result(timeout=35)
            assert reply, stderr.result(timeout=5)
            response = json.loads(reply)
            assert response.get("id") == request_id and "result" in response, response
            return response["result"]

        request(1, "initialize", {"clientInfo": {"name": "dsh"}})
        arguments = {
            "action": "start", "workflow": "calibrate-stack", "campaign_id": "run-7",
            "params": {"framework": "vllm-ascend@0.11", "sku": "Ascend910B4-1", "profile": "quick",
                       "host": "other-host", "target": "compute-host", "sync": True,
                       "enable_phase_b": True, "state_dir": str(campaigns)},
        }
        assert "--enable-phase-b" in server._build_workflow_cli_flags("calibrate-stack", arguments["params"])
        conflict = request(2, "tools/call", {"name": "mindie_workflow", "arguments": arguments})
        assert conflict["isError"]
        conflict_body = _tool_result(conflict)
        assert conflict_body["error_code"] == "invalid_argument", conflict_body
        assert "compute-host" in conflict_body["message"]

        # Give the valid request fresh capacity evidence without relying on the farm's local swap.
        probe_time = datetime.now(UTC)
        _write_probe_cache(default_probe_cache_path(), (HostProbeResult(
            alias=compute.alias, canonical_host_id=compute.canonical_host_id, reachable=True,
            probed_at=probe_time.isoformat(), latency_ms=1, cpu_cores=32,
            memory_total_mb=65536, memory_avail_mb=32768,
        ),), probe_time.timestamp())
        arguments["params"].pop("host")
        response = request(3, "tools/call", {"name": "mindie_workflow", "arguments": arguments})
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0, stderr.result(timeout=5)
    body = _tool_result(response)
    assert response["isError"] and body.get("exit_code") == 11 and body.get("persisted") is True, json.dumps(body)
    assert body["state"] == "NEEDS_RECONCILE"
    assert body["mode"] == "sync"
    assert body["reconcile_command"] == summary.reconcile_commands[0]
    assert body["outcome"] == body["effect_state"] == "unknown"

    trace, = [
        event for path in (diagnostics / "logs" / "trace").glob("trace-*.jsonl")
        for event in map(json.loads, path.read_bytes().splitlines()) if event["op_id"] == body["op_id"]
    ]
    assert trace["outcome"] == trace["effect_state"] == "unknown"


def test_mcp_watchdog_flushes_once_before_sending_timeout(tmp_path):
    snapshots = []
    release_worker = threading.Event()
    observed = []

    def blocked(_args, _op_id):
        assert release_worker.wait(3)
        return {"ok": True}

    class Output(io.BytesIO):
        def write(self, data):
            if b'"id":2' in data:
                observed.extend(snapshots)
                release_worker.set()
            return super().write(data)

    out = Output()
    register_trace_sink(snapshots.append)
    try:
        srv = _rpc_server({"action": "start", "workflow": "calibrate-stack"}, out, data_home=tmp_path,
                          workflow_handler=blocked, watchdog_override_s=(0.05, 0.15), eof_drain_s=1)
        assert srv.serve() == 0
    finally:
        release_worker.set()
        register_trace_sink(None)
    response, = [msg["result"] for msg in map(json.loads, out.getvalue().splitlines()) if msg["id"] == 2]
    op_id = _tool_result(response)["op_id"]
    snapshot, = [s for s in observed if s.op_id == op_id]
    assert response["isError"] and snapshot.error_code == "mcp_watchdog_timeout"
    assert snapshot.outcome.value == snapshot.effect_state.value == "unknown"
    assert [s for s in snapshots if s.op_id == op_id] == [snapshot]


@pytest.mark.skipif(os.name == "nt", reason="SSH fixture uses a POSIX executable script")
def test_agy_filters_before_pagination_and_kimi_include_ignored(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for i in range(101):
        (workspace / f"a{i:03}.txt").write_text("needle\n", encoding="utf-8", newline="\n")
    (workspace / "skip.py").write_text("needle\n", encoding="utf-8", newline="\n")
    (workspace / "z.py").write_text("needle\n", encoding="utf-8", newline="\n")
    (workspace / ".gitignore").write_text("ignored.log\n", encoding="utf-8", newline="\n")
    (workspace / "ignored.log").write_text("only_in_ignored\n", encoding="utf-8", newline="\n")
    (workspace / ".hidden.log").write_text("only_in_ignored\n", encoding="utf-8", newline="\n")
    assert _run("git", "init", "-q", cwd=workspace).exit_code == 0

    ssh = tmp_path / "ssh"
    ssh.write_text(
        '#!/bin/sh\nfor command in "$@"; do :; done\nexec /bin/sh -c "exec $command"\n',
        encoding="utf-8", newline="\n",
    )
    ssh.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    machines = resolve_machines_path()
    machines.parent.mkdir(parents=True)
    machines.write_text(json.dumps({
        "schema_version": "mindie-machines/2",
        "default_alias": "search-node",
        "machines": {"search-node": {
            "ssh_host": "192.0.2.20", "ssh_user": "operator",
            "default_python": sys.executable, "root": str(workspace),
        }},
    }), encoding="utf-8", newline="\n")

    pool = RpcConnectionPool()
    executor = InProcessKernelExecutor(rpc_pool=pool)
    try:
        agy = MCPRouter(executor=executor)
        agy.bind_session(resolve_host_session(cli_host="agy"))
        found = _tool_result(agy.call_tool("remote_find_by_name", {
            "Pattern": "*", "SearchDirectory": str(workspace), "Extensions": ["py"],
        }))
        assert found["total_matched"] == 2
        assert [match["rel_path"] for match in found["matches"]] == ["skip.py", "z.py"]
        if shutil.which("rg") is not None:
            result = _tool_result(agy.call_tool("remote_grep_search", {
                "Query": "needle", "SearchPath": str(workspace), "Includes": ["*.py", "*.log"],
                "Excludes": ["skip.py"], "MatchPerLine": False, "limit": 1,
            }))
            assert result["files"] == ["z.py"] and result["total_matches"] == 1

            kimi = MCPRouter(executor=executor)
            kimi.bind_session(resolve_host_session(cli_host="kimi"))
            args = {"pattern": "only_in_ignored", "path": str(workspace), "output_mode": "files_with_matches"}
            assert _tool_result(kimi.call_tool("remote_Grep", args))["files"] == []
            assert _tool_result(kimi.call_tool("remote_Grep", {**args, "include_ignored": True}))["files"] == ["ignored.log"]
    finally:
        pool.close_all()


def test_profile_analysis_step_window_uses_profiler_grammar(tmp_path):
    from mindie_agent.integrations.profile_analysis import run_inplace_profile_analysis

    (tmp_path / "kernel_details.csv").write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
        "before,MatMul,AI_CORE,100,75,1,1\n"
        "selected,MatMul,AI_CORE,1500,20,1,2\n"
        "after,MatMul,AI_CORE,3500,95,1,3\n", encoding="utf-8", newline="\n",
    )
    result = run_inplace_profile_analysis(tmp_path, step_window="8=1000:3000")
    assert result["ok"], result
    assert [(row["name"], row["total_ms"]) for row in result["top_kernels"]] == [
        ("selected", 0.020),
    ]
    invalid = run_inplace_profile_analysis(tmp_path, step_window="1000:3000")
    assert invalid["error_code"] == "INPLACE_ANALYSIS_USAGE_ERROR"


def test_upgrade_bootstrap_receipt_and_cold_cli(tmp_path):
    run = _run(sys.executable, "-B", str(ROOT / "scripts/install.py"), "--upgrade", "--dry-run", "--json",
               "--data-home", str(tmp_path / "uncreated"))
    assert run.exit_code == 0, run.stderr
    doc = json.loads(run.stdout)
    assert doc["schema"] == "mindie-install-receipt/1" and doc["dry_run"]
    assert doc["plan"]["schema"] == "mindie-install-plan/1"
    assert not (tmp_path / "uncreated").exists()
    imports = ast.parse((ROOT / "mindie_agent/cli/main.py").read_text()).body
    assert sum(isinstance(node, (ast.Import, ast.ImportFrom)) for node in imports) <= 4
    check = _run(sys.executable, "-B", "-c", "import sys; from mindie_agent.sim.cli import parser; "
                 "parser(); assert not any(name.startswith("
                 "('mindie_agent.sim.schema.runtime_contracts', 'mindie_agent.sim.schema.bench_matrix', "
                 "'mindie_agent.sim.ir', 'mindie_agent.sim.prediction')) for name in sys.modules)")
    assert check.exit_code == 0, check.stderr


def test_built_wheel_contains_distribution_license_and_notices(tmp_path):
    from scripts.release.build_release import _build_wheel_pure_stdlib

    wheel = _build_wheel_pure_stdlib(ROOT, tmp_path)
    with ZipFile(wheel) as archive:
        licenses = {
            name.rsplit("/", 1)[-1]: archive.read(name)
            for name in archive.namelist()
            if ".dist-info/licenses/" in name
        }
    assert licenses == {name: (ROOT / name).read_bytes() for name in ("LICENSE", "THIRD_PARTY_NOTICES.md")}


def test_stdlib_wheel_preserves_all_entry_point_groups(tmp_path):
    import tomllib
    from configparser import ConfigParser

    from scripts.release.build_release import _build_wheel_pure_stdlib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = {"console_scripts": project["scripts"], **project["entry-points"]}
    wheel = _build_wheel_pure_stdlib(ROOT, tmp_path)
    metadata = ConfigParser(interpolation=None, delimiters=("=",))
    metadata.optionxform = str
    with ZipFile(wheel) as archive:
        (entry_points,) = [name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")]
        metadata.read_string(archive.read(entry_points).decode("utf-8"))
    assert {group: dict(metadata[group]) for group in metadata.sections()} == expected


def test_debugger_isolation():
    from mindie_agent.debugger import storage_graph

    tree = ast.parse(Path(storage_graph.__file__).read_text())
    imports = (node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
    assert "torch" not in {alias.name for node in imports for alias in node.names}
    injected_torch = object()
    assert storage_graph.lazy_import_torch(injected_torch) is injected_torch


def test_generated_opencode_launcher_expands_user_home(tmp_path):
    from mindie_agent.install.plugins_gen import _render_oc_index_mjs, load_ssot

    node = shutil.which("node")
    if node is None:
        node = shutil.which("nodejs")
    if node is None:
        pytest.skip("The generated OpenCode launcher requires Node.js")
    launcher = tmp_path / "launcher.mjs"
    launcher.write_text(_render_oc_index_mjs(load_ssot(), "python", []), encoding="utf-8", newline="\n")
    check = _run(node, "--input-type=module", "-e", """
        import assert from 'node:assert/strict';
        import {resolveDataHome} from './launcher.mjs';
        assert.equal(resolveDataHome({HOME: '/fixture', MINDIE_DATA_HOME: '~/mindie'}, 'linux'), '/fixture/mindie');
        assert.equal(resolveDataHome({USERPROFILE: 'C:\\\\fixture', MINDIE_DATA_HOME: '~\\\\mindie'}, 'win32'),
                     'C:\\\\fixture\\\\mindie');
    """, cwd=tmp_path)
    assert check.exit_code == 0, check.stderr
