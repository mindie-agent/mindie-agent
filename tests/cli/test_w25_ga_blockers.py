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
import threading
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest
from mindie_agent import remote
from mindie_agent.core.dfx_progress import ProgressTracker
from mindie_agent.core.observability import register_trace_sink
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import resolve_machines_path
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.core.redact import redact_local
from mindie_agent.mcp import server
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.remote import ops_exec
from mindie_agent.remote.api import RpcResponse
from mindie_agent.remote.ssh_pool import RpcConnectionPool

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.tier1
_PRIVATE_IP = "10." + "24.7.19"


def _run(*argv: str, cwd: Path = ROOT, env: tuple[tuple[str, str], ...] = ()) -> ProcessOutcome:
    return run_owned(ProcessSpec(argv, Deadline.from_timeout(15), cwd=cwd, env_overrides=env))


def _tool_result(response: dict) -> dict:
    return json.loads(response["content"][0]["text"])


def test_sim_json_trace_uses_shared_redaction(tmp_path):
    model = ROOT / "tests/sim/fixtures/hf-standard-families/deepseek-v2-lite.json"
    op_id = f"ascend-node-12/{_PRIVATE_IP}"
    run = _run(sys.executable, "-B", "-m", "mindie_agent", "sim", "compose", "--model", str(model),
               "--hardware", "a3", "--prompt-tokens", "128", "--output-tokens", "8", "--json",
               env=(("MINDIE_DFX_TRACE", "1"), ("MINDIE_DFX_DIR", str(tmp_path)),
                    ("MINDIE_DFX_OP_ID", op_id)))
    assert run.exit_code == 0, run.stderr
    assert isinstance(json.loads(run.stdout), dict)
    trace = next(line for line in run.stderr.splitlines() if line.startswith(b"__MINDIE_DFX_TRACE__ "))
    body = json.loads(trace.split(b" ", 1)[1])
    assert body["exit_code"] == 0
    assert body["op_id"] == redact_local(op_id)[0].redacted_text
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "completed"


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
    from mindie_agent.remote.subreaper_daemon import SubreaperDaemon

    cwd = tmp_path / "workspace"
    daemon = SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    job = daemon._build_job_from_req({
        "job_id": "job-7", "command": "mindie profiler analyze --output 'run 1/report.json'",
        "cwd": str(cwd), "yield_ms": 0,
    })
    _, env = daemon._build_shell_argv_and_env(job)
    daemon._sel.close()
    assert job.dfx_dir == str(cwd / "run 1/.mindie_dfx")
    assert env["MINDIE_DFX_DIR"] == job.dfx_dir
    with ProgressTracker("profiler", "analyze", dfx_dir=job.dfx_dir):
        pass
    job.state = "completed"
    job.lease_heartbeat_error = "fence_mismatch"
    job.lease_error = "release_denied"
    monkeypatch.setattr(ops_exec, "_call_subreaper", lambda *a, **k: RpcResponse(1, True, {"job": job.to_state_dict()}))

    def local_probe(_target, script, payload, **kwargs):
        del kwargs
        run = run_owned(ProcessSpec((sys.executable, "-B", "-c", script), Deadline.from_timeout(2),
                                    stdin_bytes=json.dumps(payload).encode()))
        assert run.exit_code == 0, run.stderr
        return json.loads(run.stdout)

    monkeypatch.setattr(ops_exec, "run_remote_python_json", local_probe)
    req = remote.RemoteJobRequest(action=remote.JobAction.STATUS, job_id=job.job_id,
                                  target=remote.TargetSpec("test-host", 22, "test", root=str(cwd)))
    receipt = remote.remote_job(req, state_dir=tmp_path / "state")
    assert receipt.payload["dfx_status"]["classification"] == "completed"
    assert receipt.payload["lease_heartbeat_error"] == "fence_mismatch"
    assert receipt.payload["lease_error"] == "release_denied"

    def timed_out(*args, **kwargs):
        raise TimeoutError(f"Probe timed out at {_PRIVATE_IP}")

    monkeypatch.setattr(ops_exec, "run_remote_python_json", timed_out)
    receipt = remote.remote_job(req, state_dir=tmp_path / "state")
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.payload["state"] == "completed"
    assert "dfx_status" not in receipt.payload
    assert receipt.payload["dfx_probe_error"]["error_code"] == "TimeoutError"
    assert "[REDACTED:PRIVATE_IP]" in receipt.payload["dfx_probe_error"]["message"]


def _rpc_server(args, out, **kwargs):
    requests = (
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "dsh"}}},
        {"id": 2, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": args}},
    )
    raw = b"".join(json.dumps({"jsonrpc": "2.0", **msg}).encode() + b"\n" for msg in requests)
    return server.create_server(cli_host="dsh", surface="workflow", in_stream=io.BytesIO(raw),
                                out_stream=out, enable_update_check=False, **kwargs)


def test_mcp_advisor_flags_and_uncertain_sync_receipt(tmp_path, monkeypatch):
    def run_workflow(spec):
        assert spec.cancel_token is not None
        assert spec.argv[spec.argv.index("--host") + 1] == "checkpoint-host"
        assert spec.argv[spec.argv.index("--target") + 1] == "compute-host"
        assert "--force-local" in spec.argv and "--no-auto-calibration" in spec.argv
        doc = {
            "schema": "mindie.result/1", "op_id": "op_child", "exit_code": 11, "is_error": True,
            "submission": "uncertain", "outcome": "unknown", "effect_state": "unknown",
            "error_code": "UNKNOWN_EXTERNAL_RECONCILE_REQUIRED", "reconcile_command": "mindie workflow inspect run-7",
            "payload": {
                "schema": "mindie-workflow-summary/1", "campaign_id": "run-7", "workflow_type": "model-advisor",
                "state": "NEEDS_RECONCILE", "persisted": True, "dry_run": False, "corrupt": False,
                "exit_code": 11, "counts": {"UNKNOWN_EXTERNAL": 1},
            },
        }
        return run_owned(replace(spec, argv=(
            sys.executable, "-B", "-c", "import sys; print(sys.argv[1]); raise SystemExit(11)", json.dumps(doc),
        )))

    monkeypatch.setattr(server, "run_owned", run_workflow)
    out = io.BytesIO()
    snapshots = []
    register_trace_sink(snapshots.append)
    try:
        srv = _rpc_server({"action": "start", "workflow": "model-advisor", "campaign_id": "run-7",
                           "params": {"model": "checkpoint", "host": "checkpoint-host", "target": "compute-host",
                                      "sync": True, "force_local": True, "no_auto_calibration": True}},
                          out, data_home=tmp_path)
        assert srv.serve() == 0
    finally:
        register_trace_sink(None)
    response = next(msg["result"] for msg in map(json.loads, out.getvalue().splitlines()) if msg["id"] == 2)
    body = _tool_result(response)
    assert response["isError"] and body["exit_code"] == 11 and body["persisted"] is True
    assert body["state"] == "NEEDS_RECONCILE" and body["reconcile_command"] == "mindie workflow inspect run-7"
    assert body["outcome"] == body["effect_state"] == "unknown"
    snap = next(s for s in snapshots if s.op_id == body["op_id"])
    assert snap.outcome.value == snap.effect_state.value == "unknown"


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
        srv = _rpc_server({"action": "start", "workflow": "model-advisor"}, out, data_home=tmp_path,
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
        "kernel,MatMul,AI_CORE,1500,20,1,1\n", encoding="utf-8", newline="\n",
    )
    result = run_inplace_profile_analysis(tmp_path, step_window="8=1000:3000")
    assert result["ok"], result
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
                 "parser(); assert 'mindie_agent.sim.schema.case' not in sys.modules")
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
    assert node is not None, "Node.js is required to run the generated OpenCode launcher"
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
