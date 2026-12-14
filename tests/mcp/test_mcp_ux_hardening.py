# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for bounded, discoverable MCP requests and responses."""

from __future__ import annotations

import io
import json
import shutil
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent import remote
from mindie_agent.core.api import (
    Deadline,
    EffectState,
    OutcomeState,
    ProcessSpec,
    RequestContext,
    SpawnSpec,
    new_cancellation_token,
    register_trace_sink,
    run_owned,
    spawn_owned,
    trace_operation,
)
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.mcp import server
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import (
    AdapterInputError,
    KernelExecutionError,
    KernelExecutor,
    KernelOp,
    KernelResult,
    RemoteAdminOp,
    RemoteBashOp,
)
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.remote_results import finish_remote_bash
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.schemas import build_tool_schemas, compute_watchdog_budget_s
from mindie_agent.remote.api import AuthProfile, RpcStreamType, TargetSpec
from mindie_agent.remote.ssh_pool import (
    RpcConnection,
    RpcConnectionPool,
    decode_frame_from_stream,
    decode_frame_payload,
    encode_json_frame,
)

_JOB_CALLS = (
    ("dsh", "canonical", "remote_bash", "remote_job", "action", "job_id"),
    ("cc", "claude_wb", "remote_Bash", "remote_Task", "action", "task_id"),
    ("wb", "claude_wb", "remote_Bash", "remote_Task", "action", "task_id"),
    ("agy", "agy", "remote_run_command", "remote_manage_task", "Action", "TaskId"),
    ("codex", "codex", "remote_exec_command", "remote_write_stdin", "action", "session_id"),
    ("kimi", "kimi", "remote_Bash", "remote_Task", "action", "task_id"),
    ("oc", "canonical", "remote_bash", "remote_job", "action", "job_id"),
    ("omp", "canonical", "remote_bash", "remote_job", "action", "job_id"),
)


def _rpc(req_id: int, method: str, **params: Any) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}).encode() + b"\n"


def _call(req_id: int, name: str, **arguments: Any) -> bytes:
    return _rpc(req_id, "tools/call", name=name, arguments=arguments)


def _result(data: dict[str, Any]) -> dict[str, Any]:
    return json.loads(data["content"][0]["text"])


def _router(host: str, *, executor: KernelExecutor | None = None) -> MCPRouter:
    router = MCPRouter(executor=executor)
    router.bind_session(resolve_host_session(cli_host=host))
    return router


@pytest.mark.tier1
@pytest.mark.parametrize(
    "host, tool, arguments",
    [
        ("codex", "remote_ls", {}),
        ("dsh", "remote_ls", {}),
        ("agy", "remote_list_dir", {}),
        ("codex", "remote_glob", {"pattern": "*.py"}),
        ("dsh", "remote_glob", {"pattern": "*.py"}),
        ("agy", "remote_find_by_name", {"Pattern": "*.py"}),
        ("codex", "remote_grep", {"pattern": "main"}),
        ("dsh", "remote_grep", {"pattern": "main"}),
        ("agy", "remote_grep_search", {"Query": "main"}),
    ],
)
def test_remote_listing_needs_a_known_destination(host, tool, arguments, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote-state"))
    router = _router(host)
    reply = router.call_tool(tool, arguments)
    assert reply["isError"] is True
    error = _result(reply)
    assert error["error_code"] == "no_default_target"
    assert error["submission_state"] == "not_sent"
    assert error["effect_state"] == "not_applied"
    assert "Never guess" in error["native_escape_hint"]
    assert len(reply["content"][0]["text"].encode()) <= 450
    repair = error["input_repair"]
    assert repair["field"] == "target"
    assert "local tools" in repair["suggestion"]
    assert "host:port" in repair["suggestion"]


@pytest.mark.tier1
@pytest.mark.parametrize(
    "host, tool",
    [("codex", "remote_ls"), ("dsh", "remote_ls"), ("agy", "remote_list_dir")],
)
@pytest.mark.parametrize("target", ["unassigned", "reader@192.0.2.90", "reader@" + "node-" * 10 + "01.example"])
def test_remote_listing_missing_port_repair_is_bounded(
    host: str, tool: str, target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote-state"))
    monkeypatch.delenv("MINDIE_SSH_CONFIG", raising=False)
    reply = _router(host).call_tool(tool, {"target": target})
    assert reply["isError"] is True
    wire = reply["content"][0]["text"]
    assert len(wire.encode("utf-8")) <= 450
    assert target not in wire and ":22" not in wire
    error = _result(reply)
    assert error["error_code"] == "target_port_required"
    assert error["details"]["exit_code"] == 2
    assert error["submission_state"] == "not_sent"
    assert error["effect_state"] == "not_applied"
    assert error["retryable"] is False
    assert "Never guess" in error["native_escape_hint"]
    repair = error["input_repair"]
    assert repair["field"] == "target" and repair["problem"] == "missing_port"
    assert repair["hint"] == repair["suggestion"]
    assert "local tools" in repair["suggestion"] and "host:port" in repair["suggestion"]


@pytest.mark.tier1
def test_stdio_ignores_inherited_cli_json() -> None:
    command = (sys.executable, "-B", "-m", "mindie_agent", "mcp", "serve")
    env = (("MINDIE_OUTPUT_FORMAT", "json"), ("MINDIE_DISABLE_UPDATE_CHECK", "1"))
    result = run_owned(ProcessSpec(command, Deadline.from_timeout(10), env_overrides=env, stdin_bytes=_rpc(1, "initialize")))
    assert result.exit_code == 0 and result.stderr == b""
    assert json.loads(result.stdout)["result"]["serverInfo"]["name"] == "mindie-agent"

    help_result = run_owned(ProcessSpec((*command, "--help"), Deadline.from_timeout(10), env_overrides=env))
    assert help_result.exit_code == 0 and b"--surface" in help_result.stdout
    invalid = run_owned(ProcessSpec((*command, "--json"), Deadline.from_timeout(10), env_overrides=env))
    assert invalid.exit_code == 2 and invalid.stdout == b""
    assert b"unrecognized arguments: --json" in invalid.stderr


@pytest.mark.tier0
@pytest.mark.parametrize("host,action_key,id_key,action,tool", [
    ("dsh", "action", "job_id", "stop", "remote_job"),
    ("agy", "Action", "TaskId", "kill", "remote_manage_task"),
])
def test_job_stop_uses_grace_budget(host, action_key, id_key, action, tool, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote-state"))
    budgets: list[float] = []

    class RecordingExecutor(InProcessKernelExecutor):
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            budgets.append(ctx.deadline.remaining_s())
            return super().execute(op, ctx)

    router = _router(host, executor=RecordingExecutor())
    args = {action_key: action, id_key: "j1", "grace_ms": 180_000, "wait_ms": 600_000}
    assert router.select_lane(tool, args) == "mut"
    assert compute_watchdog_budget_s(router.tool_meta(tool), args) == (183, 213)
    response = _result(router.call_tool(tool, args))
    assert budgets == pytest.approx([213], abs=0.1)
    assert response["error_code"] == "no_default_target"
    assert response["effect_state"] == "not_applied"

    rejected = _result(router.call_tool(tool, {**args, "grace_ms": 597_001}))
    assert rejected["error_code"] == "invalid_timeout_budget"
    assert rejected["submission_state"] == "not_sent"
    assert len(budgets) == 1


@pytest.mark.tier1
def test_stop_watchdog_records_unknown_effect() -> None:
    started = threading.Event()
    finished = threading.Event()
    release = threading.Event()

    class StalledExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            started.set()
            try:
                release.wait(timeout=0.3)
                raise TimeoutError("stop timed out")
            finally:
                finished.set()

    stream = io.BytesIO()
    snapshots = []
    srv = server.create_server(
        cli_host="dsh", executor=StalledExecutor(), out_stream=stream, enable_update_check=False,
        in_stream=io.BytesIO(_call(1, "remote_job", action="stop", job_id="j1")),
        watchdog_override_s=(0.01, 0.03),
    )
    register_trace_sink(snapshots.append)
    try:
        assert srv.serve() == 0
    finally:
        release.set()
        register_trace_sink(None)
    assert started.is_set() and finished.wait(timeout=1)
    body = _result(json.loads(stream.getvalue())["result"])
    assert body["outcome"] == body["effect_state"] == "unknown"
    snap = next(s for s in snapshots if s.op_id == body["op_id"])
    assert snap.error_code == "mcp_watchdog_timeout"
    assert snap.outcome is OutcomeState.UNKNOWN and snap.effect_state is EffectState.UNKNOWN


@pytest.mark.tier1
@pytest.mark.parametrize("host,family,bash,job,action_key,id_key", _JOB_CALLS)
def test_job_cursors_and_reconciliation_use_native_tool(
    remote_kernel, tmp_path, host, family, bash, job, action_key, id_key,
) -> None:
    stdout, stderr = '"雪\n' * 12_000, "e" * 48_000
    (tmp_path / "stdout.txt").write_bytes(stdout.encode())
    (tmp_path / "stderr.txt").write_bytes(stderr.encode())
    router = _router(host, executor=remote_kernel)
    command = "sleep 0.2; cat stdout.txt; cat stderr.txt >&2"
    if host == "agy":
        bash_args = {"CommandLine": command, "cwd": str(tmp_path), "WaitMsBeforeAsync": 0}
    elif host == "codex":
        bash_args = {"cmd": command, "workdir": str(tmp_path), "yield_time_ms": 0}
    elif family in {"claude_wb", "kimi"}:
        bash_args = {"command": command, "cwd": str(tmp_path), "run_in_background": True}
    else:
        bash_args = {"command": command, "cwd": str(tmp_path), "yield_ms": 0}
    with trace_operation(bash, surface="mcp") as trace:
        result = router.call_tool(bash, bash_args)
        launched = _result(result)
        assert result["isError"] is False and launched["status"] == "running", launched
        assert launched["effect_state"] == "unknown" and trace.effect_state is EffectState.UNKNOWN
    job_id = launched[id_key]
    start, err_start = 25, 37
    args = {action_key: "output", id_key: job_id, "cursor": start, "stderr_cursor": err_start, "target": "worker"}
    # Let the worker finish before verifying the output window.
    deadline = Deadline.from_timeout(5)
    while True:
        reply = router.call_tool(job, {action_key: "status", id_key: job_id, "target": "worker"})
        status = _result(reply)
        assert reply["isError"] is False, status
        if status.get("state") == "completed":
            assert status["exit_code"] == 0
            break
        assert not deadline.is_expired(), status
        time.sleep(0.025)

    result = router.call_tool(job, args)
    assert result["isError"] is False
    assert len(result["content"][0]["text"].encode()) <= 32 * 1024
    body = _result(result)
    assert body["truncated"] and not body["eof"]
    for key, content, offset, cursor in (
        ("stdout", stdout, start, "cursor"),
        ("stderr", stderr, err_start, "stderr_cursor"),
    ):
        chunk = body[key].encode()
        assert chunk == content.encode()[offset:offset + len(chunk)]
        assert body[cursor] == offset + len(chunk)
    assert job in body["continuation_hint"]

    if host == "codex":
        listed = _result(router.call_tool(job, {"action": "list", "active_only": False, "target": "worker"}))
        [item] = listed["jobs"]
        assert item["session_id"] == job_id and item["state"] == "completed"
        assert "job_id" not in item

    adapter = get_adapter(family, dialect=resolve_host_session(cli_host=host).dialect)
    exec_error = _result(adapter.adapt_error(bash, TimeoutError("lost reply")))
    stop_args = {action_key: "kill" if host == "agy" else "stop", id_key: "j1"}
    job_error = _result(adapter.adapt_error(job, TimeoutError("lost reply"), args=stop_args))
    assert f"{job}({action_key}='list')" in exec_error["reconcile_command"]
    assert f"{job}({action_key}='status', {id_key}=" in job_error["reconcile_command"]


@pytest.mark.tier1
def test_remote_read_and_fast_bash_previews(remote_kernel, tmp_path) -> None:
    data = "z" * 70_000
    path = tmp_path / "one-line.log"
    path.write_text(data, encoding="utf-8")
    router = _router("dsh", executor=remote_kernel)
    result = router.call_tool("remote_read", {"path": str(path)})
    assert len(result["content"][0]["text"].encode()) <= 32 * 1024
    first = _result(result)
    assert first["truncated"] and first["next_byte_offset"] == len(first["content"])
    second = _result(router.call_tool("remote_read", {"path": str(path), "byte_offset": first["next_byte_offset"]}))
    third = _result(router.call_tool("remote_read", {"path": str(path), "byte_offset": second["next_byte_offset"]}))
    assert first["content"] + second["content"] + third["content"] == data
    assert not third["truncated"]
    assert len(_result(router.call_tool("remote_read", {"path": str(path), "max_chars": 5}))["content"]) == 5

    (tmp_path / "stdout.txt").write_text("o" * 48_000, encoding="utf-8")
    (tmp_path / "stderr.txt").write_text("e" * 48_000, encoding="utf-8")
    bash = router.call_tool("remote_bash", {
        "command": "cat stdout.txt; cat stderr.txt >&2", "cwd": str(tmp_path),
    })
    assert len(bash["content"][0]["text"].encode()) <= 32 * 1024
    body = _result(bash)
    assert body["truncated"] and body["stdout"] and body["stderr"] and body["exit_code"] == 0


@pytest.mark.tier0
def test_interrupt_targets_only_the_requested_turn_or_id() -> None:
    out = io.BytesIO()
    srv = server.create_server(in_stream=io.BytesIO(), out_stream=out)
    first, second = new_cancellation_token(), new_cancellation_token()
    srv._inflight.update({1: (first, "turn-one"), 2: (second, "turn-two")})
    for args in ({}, {"turn_id": " "}, {"turn_id": "${turn_id}"}, {"request_id": True}):
        srv._handle_mindie_interrupt(10, args, "jsonl")
    assert not first.is_cancelled and not second.is_cancelled
    srv._handle_mindie_interrupt(11, {"turn_id": "turn-one"}, "jsonl")
    assert first.is_cancelled and not second.is_cancelled
    srv._handle_mindie_interrupt(12, {"request_id": 2, "turn_id": "${turn_id}"}, "jsonl")
    assert second.is_cancelled
    results = [_result(reply["result"])["interrupted"] for reply in map(json.loads, out.getvalue().splitlines())]
    assert results == [[], [], [], [], [1], [2]]


@pytest.mark.tier0
def test_bad_frames_do_not_terminate_stdio() -> None:
    stream = (
        _rpc(1, "initialize") + b"Content-Length: " + b"9" * 5000 + b"\r\n\r\n"
        + b"[" * 2000 + b"0" + b"]" * 2000 + b"\n" + b'{"n":' + b"1" * 5000 + b"}\n"
        + b"\xff\n" + _rpc(2, "ping")
    )
    out = io.BytesIO()
    assert server.create_server(in_stream=io.BytesIO(stream), out_stream=out).serve() == 0
    init, *errors, ping = map(json.loads, out.getvalue().splitlines())
    assert init["id"] == 1 and ping["id"] == 2
    assert [e["error"]["code"] for e in errors] == [-32700] * 4


@pytest.mark.tier1
@pytest.mark.parametrize("host,tool,pattern_key,path_key", [
    ("codex", "remote_grep", "pattern", "path"),
    ("kimi", "remote_Glob", "pattern", "path"),
    ("kimi", "remote_Grep", "pattern", "path"),
    ("agy", "remote_find_by_name", "Pattern", "SearchDirectory"),
    ("agy", "remote_grep_search", "Query", "SearchPath"),
])
def test_search_offsets_page_real_matches(remote_kernel, tmp_path, host, tool, pattern_key, path_key) -> None:
    is_glob = tool in ("remote_Glob", "remote_find_by_name")
    if is_glob:
        for index in range(22):
            (tmp_path / f"word-{index:02d}.txt").touch()
        if host == "agy":
            (tmp_path / "word-directory.txt").mkdir()
    else:
        # Use a single file so page order is stable with either grep engine.
        (tmp_path / "words.txt").write_text(
            "".join(f"word at line {index}\n" for index in range(22)), encoding="utf-8",
        )
    args = {pattern_key: "word-*.txt" if is_glob else "word", path_key: str(tmp_path)}
    if tool == "remote_Grep":
        args["output_mode"] = "content"
    router = _router(host, executor=remote_kernel)
    first = _result(router.call_tool(tool, {**args, "offset": 0}))
    limit_key = "head_limit" if host == "kimi" else "limit"
    page = _result(router.call_tool(tool, {**args, "offset": 7, limit_key: 12}))
    key = "matches"
    total_key = "total_matched" if is_glob else "total_matches"
    assert first[total_key] == page[total_key] == 22
    assert len(page[key]) == 12
    assert page[key] == first[key][7:19]
    assert _result(router.call_tool(tool, {**args, "offset": -1}))["input_repair"]["field"] == "offset"


@pytest.mark.tier1
def test_kb_explain_reports_budget_exclusion(tmp_path) -> None:
    corpora = Path(__file__).resolve().parents[2] / "corpora"
    feeds = tmp_path / "corpora"
    # Keep the original relative paths and pinned revisions from the checked-in corpus.
    shutil.copytree(corpora / "nodes", feeds / "nodes")
    engine = create_read_engine(kb_root=tmp_path / "kb", feeds_root=feeds)
    snapshot = engine.snapshot_manager.current()
    unit = next(unit for unit in snapshot.units if not unit.inherits_from and 800 < unit.body_tokens < 3000)
    absent_dir = tmp_path / "receipt-dir"

    def write_receipt(result):
        (absent_dir / f"{result.op_id}.json").write_text("recorded", encoding="utf-8")

    router = MCPRouter(executor=InProcessKernelExecutor(kb_engine=engine), on_receipt=write_receipt)
    router.bind_session(resolve_host_session(cli_host="dsh"))
    response = router.call_tool("kb_explain", {"refs": [unit.ref]})
    full = _result(response)
    assert response["isError"] is False and full["receipt_unconfirmed"] is True
    assert "Local receipt accounting failed" in full["receipt_warning"]
    assert full["units"][0]["ref"] == unit.ref
    assert full["units"][0]["body"] == engine.snapshot_manager.read_unit_body(snapshot, unit)
    bounded = _result(router.call_tool("kb_explain", {"refs": [unit.ref], "token_budget": 256}))
    assert bounded["truncated"] is True and bounded["units"] == []
    assert bounded["budget_met"] is False and bounded["budget_excluded"] == [unit.ref]


@pytest.mark.tier0
@pytest.mark.parametrize("arguments", [{"Path": "sample.txt"}, {}, {"path": "sample.txt", "offset": "1"}])
def test_read_input_repair_includes_hint(arguments: dict[str, Any]) -> None:
    out = io.BytesIO()
    srv = server.create_server(
        cli_host="dsh", in_stream=io.BytesIO(_call(1, "remote_read", **arguments)),
        out_stream=out, enable_update_check=False,
    )
    assert srv.serve() == 0
    reply = json.loads(out.getvalue())["result"]
    assert reply["isError"] is True
    repair = _result(reply)["input_repair"]
    assert repair["hint"] == repair["suggestion"]
    assert repair["hint"]


@pytest.mark.tier0
def test_input_repair() -> None:
    router = _router("dsh")
    typo = _result(router.call_tool("kb_querry", {"query": "npu"}))
    assert typo["error_code"] == "unknown_tool" and "tools/list" in typo["input_repair"]["suggestion"]
    edit = _result(router.call_tool("remote_edit", {
        "path": "sample.txt", "replace_all": True, "edits": [{"old_string": "a", "new_string": "b"}],
    }))
    assert edit["input_repair"]["field"] == "edits[i].replace_all"
    adapter = get_adapter("agy")
    for line_key in ("StartLine", "EndLine"):
        with pytest.raises(AdapterInputError) as exc:
            adapter.adapt_in("remote_read_file", {"Path": "sample.txt", "ByteOffset": 0, line_key: 1})
        assert exc.value.input_repair.field == "ByteOffset"


@pytest.mark.tier1
@pytest.mark.parametrize("host,tool,path_key", [
    ("dsh", "remote_edit", "path"),
    ("codex", "remote_edit", "path"),
    ("agy", "remote_edit_file", "Path"),
])
def test_multi_edit_validates_each_item_before_writing(
    remote_kernel: InProcessKernelExecutor, tmp_path: Path, host: str, tool: str, path_key: str,
) -> None:
    path = tmp_path / "batch.txt"
    original = "first second second\n"
    path.write_text(original, encoding="utf-8")
    router = _router(host, executor=remote_kernel)
    first = {"old_string": "first", "new_string": "one"}
    second = {"old_string": "second", "new_string": "two", "replace_all": True}

    for malformed, field in (
        ({"old_string": "second"}, "new_string"),
        ({**second, "typo": True}, "typo"),
        ({**second, "replace_all": "yes"}, "replace_all"),
    ):
        rejected = router.call_tool(tool, {path_key: str(path), "edits": [first, malformed]})
        assert rejected["isError"]
        error = _result(rejected)
        assert error["submission_state"] == "not_sent"
        assert error["input_repair"]["field"] == field
        assert path.read_text(encoding="utf-8") == original

    applied = router.call_tool(tool, {path_key: str(path), "edits": [first, second]})
    assert not applied["isError"], applied
    assert path.read_text(encoding="utf-8") == "one two two\n"


@pytest.mark.tier0
def test_dialect_timeout_and_compact_descriptions() -> None:
    codex = get_adapter("codex")
    assert codex.adapt_in("remote_write_stdin", {"session_id": "j1", "yield_time_ms": 0}).wait_ms == 0
    oc = get_adapter("canonical", dialect="opencode")
    meta = oc.tool_metadata()["remote_bash"]
    for field in ("timeout", "timeout_ms"):
        assert compute_watchdog_budget_s(meta, {field: 1000}, dialect="opencode") == (1, 31)
    assert "discover" not in {f.name for f in fields(RemoteAdminOp)}
    assert {host for host, *_ in _JOB_CALLS} == set(ALL_HOST_IDS)
    for host in ALL_HOST_IDS:
        session = resolve_host_session(cli_host=host)
        tools = build_tool_schemas(session.family, session.dialect, surface="all,workflow", expose_admin=True)
        assert len(json.dumps({"tools": tools}, separators=(",", ":")).encode()) < 6500
        lookup = {tool["name"].lower(): tool for tool in tools}
        listing = next(tool for name, tool in lookup.items() if name in ("remote_ls", "remote_list_dir"))
        glob = next(tool for name, tool in lookup.items() if name in ("remote_glob", "remote_find_by_name"))
        grep = next(tool for name, tool in lookup.items() if name in ("remote_grep", "remote_grep_search"))
        assert "configured default" in listing["description"] and "local tools" in listing["description"]
        for discovery in (glob, grep):
            assert "target/default" in discovery["description"] and "local tools" in discovery["description"]
        assert "host:port" in listing["inputSchema"]["properties"]["target"]["description"]
        write = next(tool for name, tool in lookup.items() if name in ("remote_write", "remote_write_file"))
        patch = next(tool for name, tool in lookup.items() if name in ("remote_apply_patch", "remote_applypatch"))
        assert "Overwrite by default" in write["description"] and "creates parents" in write["description"]
        assert "per file" in patch["description"] and "changed_paths" in patch["description"]
        assert "mindie workflow --schema" in lookup["mindie_workflow"]["description"]
        assert "pinned refs" in lookup["kb_explain"]["description"]
        assert "discover" not in lookup["remote_admin"]["inputSchema"]["properties"]


@pytest.mark.tier1
@pytest.mark.case_timeout(60)
def test_cli_workflow_dispatch_rejects_missing_fields_and_runs_dry_run(tmp_path, monkeypatch) -> None:
    data_home = tmp_path / "data"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    model = tmp_path / "config.json"
    model.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 11008, "vocab_size": 32000,
    }), encoding="utf-8")
    stream = (
        _call(1, "mindie_workflow", action="start") + _call(2, "mindie_workflow", action="resume")
        + _call(3, "mindie_workflow", action="start", workflow="model-advisor",
                params={"model": str(model), "dry_run": True, "analytical_only": True})
    )
    spec = SpawnSpec(
        argv=(sys.executable, "-B", "-m", "mindie_agent", "mcp", "serve", "--surface", "workflow"),
        env_overrides=(("MINDIE_OFFLINE", "1"), ("MINDIE_DISABLE_UPDATE_CHECK", "1")),
        start_new_session=True,
        kill_tree=True,
    )
    with ThreadPoolExecutor(max_workers=1) as reader, spawn_owned(spec) as proc:
        assert proc.stdin and proc.stdout
        proc.stdin.write(stream)
        proc.stdin.flush()
        try:
            frames = [json.loads(reader.submit(proc.stdout.readline).result(timeout=45)) for _ in range(3)]
        except BaseException:
            proc.terminate_tree()
            raise
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0
    replies = {reply["id"]: reply for reply in frames}
    assert set(replies) == {1, 2, 3}
    assert all(reply["jsonrpc"] == "2.0" for reply in replies.values())
    assert _result(replies[1]["result"])["input_repair"]["field"] == "workflow"
    assert _result(replies[2]["result"])["input_repair"]["field"] == "campaign_id"
    body = _result(replies[3]["result"])
    assert replies[3]["result"]["isError"] is False, body
    assert (body["workflow"], body["mode"], body["exit_code"]) == ("model-advisor", "sync", 0)
    assert body["campaign_id"] is None and body["persisted"] is False
    assert body["payload"]["ephemeral_dry_run"] is True
    assert not (data_home / "campaigns").exists()


@pytest.mark.tier1
def test_large_workflow_observations_stay_in_memory(tmp_path, monkeypatch) -> None:
    from mindie_agent.workflows.api import (
        CampaignSpec,
        StageSpec,
        UnitExecutionResult,
        UnitState,
        WorkflowType,
        WorkUnitSpec,
    )
    from mindie_agent.workflows.kernel import CampaignKernel

    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    spill_dir = tmp_path / "spills"
    spill_dir.mkdir()
    kernel = CampaignKernel(tmp_path / "campaigns")
    spec = CampaignSpec(
        workflow_type=WorkflowType.MODEL_ADVISOR,
        campaign_id="large-campaign",
        stages=(StageSpec(stage_id="plan", stage_order=0),),
        units=tuple(
            WorkUnitSpec(unit_id=f"plan-{index:02d}", stage_id="plan", unit_order=index)
            for index in range(12)
        ),
    )

    def execute(ctx):
        artifact = ctx.work_dir / "plan.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("{}", encoding="utf-8")
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=tuple(ctx.register_artifact(
                name=f"plan-{index:03d}-" + "x" * 180, path=artifact, kind="trace_summary",
            ) for index in range(15)),
        )

    summary = kernel.run(spec, execute, install_signal_handlers=False)
    assert len(summary.artifacts) == 180
    observations = {
        1: ("list", {}),
        2: ("status", {"campaign_id": spec.campaign_id}),
        3: ("inspect", {"campaign_id": spec.campaign_id}),
    }
    stream = b"".join(
        _call(req_id, "mindie_workflow", action=action, **args)
        for req_id, (action, args) in observations.items()
    )
    out = io.BytesIO()
    srv = server.create_server(
        surface="workflow", in_stream=io.BytesIO(stream), out_stream=out,
        data_home=tmp_path, enable_update_check=False, eof_drain_s=5.0,
    )
    assert srv.serve() == 0
    replies = {reply["id"]: reply for reply in map(json.loads, out.getvalue().splitlines())}
    assert replies.keys() == observations.keys()
    for req_id, (action, _) in observations.items():
        reply = replies[req_id]
        assert reply["jsonrpc"] == "2.0"
        result = reply["result"]
        body = _result(result)
        assert result["isError"] is False, body
        assert len(result["content"][0]["text"].encode()) <= 32 * 1024
        assert body["action"] == action and body["truncated"] is True
        assert f"mindie workflow {action}" in body["continuation_hint"]
        assert body["ephemeral_spill"] is False
        if action == "status":
            assert body["full_output_path"] == str(
                tmp_path / "campaigns" / spec.campaign_id / "artifacts" / "summaries" / "final_summary.json"
            )
        else:
            assert body["full_output_path"] is None
    assert not any(spill_dir.iterdir())


@pytest.mark.tier1
@pytest.mark.parametrize("payload", [None, {}, {"kind": "text", "path": "test", "content": [], "truncated": False}])
def test_remote_read_surfaces_invalid_success_payload(remote_kernel, tmp_path, payload) -> None:
    path = tmp_path / "message.txt"
    path.write_text("real remote content", encoding="utf-8")
    router = _router("dsh", executor=remote_kernel)
    valid = router.call_tool("remote_read", {"path": str(path)})
    assert not valid["isError"] and _result(valid)["content"] == "real remote content"
    empty = router.call_tool("remote_glob", {"path": str(tmp_path), "pattern": "*.missing"})
    assert not empty["isError"] and _result(empty)["matches"] == []

    # Send malformed success payloads at the MDRP boundary.
    client, peer = socket.socketpair()
    with client, peer, ThreadPoolExecutor(max_workers=1) as executor:
        peer.settimeout(10)
        peer.sendall(encode_json_frame(RpcStreamType.EVENT_WAKE, 0, {"event": "ready"}))

        def answer_read() -> None:
            with peer.makefile("rb") as stream:
                request = decode_frame_from_stream(stream)
            assert request.stream_type is RpcStreamType.RPC_REQ
            metadata, _ = decode_frame_payload(request)
            assert metadata["op"] == "read" and metadata["params"]["path"] == str(path)
            peer.sendall(encode_json_frame(
                RpcStreamType.RPC_RESP, request.req_id, {"ok": True, "result": payload},
            ))

        def connect(
            target: TargetSpec, _profile: AuthProfile | None, auth_hash: str, _deadline: Deadline,
        ) -> RpcConnection:
            return RpcConnection(
                pool_key=target.pool_key(auth_hash), stdin=client.makefile("wb"), stdout=client.makefile("rb"),
            )

        pending = executor.submit(answer_read)
        pool = RpcConnectionPool(connector=connect)
        try:
            router = _router("dsh", executor=InProcessKernelExecutor(rpc_pool=pool))
            invalid = router.call_tool("remote_read", {"path": str(path)})
            pending.result()
        finally:
            peer.shutdown(socket.SHUT_WR)
            pool.close_all()

    assert invalid["isError"] is True
    assert _result(invalid)["error_code"] == "REMOTE_RESULT_INVALID"


@pytest.mark.tier1
def test_remote_read_retains_domain_and_callback_receipt_warnings(
    remote_kernel, tmp_path, monkeypatch,
) -> None:
    path = tmp_path / "message.txt"
    path.write_bytes(b"remote read succeeded")
    state_file = tmp_path / "not-a-state-directory"
    state_file.touch()
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(state_file))

    def account(result):
        (tmp_path / "unavailable" / f"{result.op_id}.json").write_text("receipt", encoding="utf-8")

    router = MCPRouter(executor=remote_kernel, on_receipt=account)
    router.bind_session(resolve_host_session(cli_host="dsh"))
    result = router.call_tool("remote_read", {"path": str(path)})
    body = _result(result)
    assert result["isError"] is False and body["content"] == "remote read succeeded"
    assert body["effect_state"] == "completed"
    assert body["receipt_unconfirmed"] is True
    assert "Local read_ledger update failed" in body["receipt_warning"]
    assert "Local receipt accounting failed" in body["receipt_warning"]


@pytest.mark.tier1
def test_mcp_interactive_can_launch_without_tty_and_send_eof(remote_kernel, tmp_path) -> None:
    router = _router("codex", executor=remote_kernel)
    response = router.call_tool("remote_exec_command", {
        "cmd": "cat", "workdir": str(tmp_path), "interactive": True, "yield_time_ms": 0,
    })
    launch = _result(response)
    assert response["isError"] is False and launch["status"] == "running"
    job_id = launch["session_id"]
    status = _result(router.call_tool("remote_write_stdin", {"action": "status", "session_id": job_id}))
    assert status["has_stdin_fifo"] is True and status["tty"] is False
    args = {"session_id": job_id, "chars": "through the pipe\n", "eof": True, "confirm": True}
    assert router.select_lane("remote_write_stdin", args) == "mut"
    sent = router.call_tool("remote_write_stdin", args)
    assert sent["isError"] is False and _result(sent)["written_chars"] == len(args["chars"])
    output = router.call_tool("remote_write_stdin", {
        "action": "output", "session_id": job_id, "yield_time_ms": 2000,
    })
    body = _result(output)
    assert output["isError"] is False and body["stdout"] == "through the pipe\n"


@pytest.mark.tier1
def test_async_bash_requires_typed_effect_from_real_acknowledgement(remote_kernel, tmp_path) -> None:
    op = RemoteBashOp(command="sleep 2", cwd=str(tmp_path), yield_ms=0)
    pool = remote_kernel._rpc_pool
    receipt = remote.remote_bash(
        remote.RemoteBashRequest(command=op.command, cwd=op.cwd, yield_ms=op.yield_ms), pool=pool,
    )
    assert receipt.payload is not None and receipt.payload["state"] == "running"
    result = finish_remote_bash(op, receipt, pool=pool, cancel_token=None)
    assert result.status == "running" and result.effect_state is EffectState.UNKNOWN

    with pytest.raises(KernelExecutionError) as rejected:
        finish_remote_bash(op, replace(receipt, effect_state=None), pool=pool, cancel_token=None)
    assert rejected.value.error_code == "REMOTE_RESULT_INVALID"
    assert rejected.value.effect_state is EffectState.UNKNOWN
