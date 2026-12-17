# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for remote job wait (until_exit), auto-wakeup receipts, and MCP schemas."""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest
from mindie_agent.core.api import Deadline, EffectState, ExitCode, SpawnSpec, spawn_owned
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import RemoteBashOp, RemoteExecResult
from mindie_agent.mcp.schemas import (
    MAX_TOOLS_LIST_BYTES,
    build_tool_schemas,
    compute_watchdog_budget_s,
)
from mindie_agent.remote.api import (
    AuthProfile,
    JobAction,
    JobLifecycleState,
    RemoteBashRequest,
    RemoteJobRequest,
    TargetSpec,
)
from mindie_agent.remote.cli import run as remote_cli_run
from mindie_agent.remote.ops_exec import remote_bash, remote_job
from mindie_agent.remote.ssh_pool import RpcConnection, RpcConnectionPool
from mindie_agent.remote.target import clear_caches, clear_target_resolvers

REPO_ROOT = Path(__file__).resolve().parents[2]
RPC_WORKER_PATH = REPO_ROOT / "mindie_agent" / "remote" / "rpc_worker.py"


@pytest.mark.tier0
def test_mcp_schemas_wait_action_and_byte_budget() -> None:
    for fam, dial in (
        ("canonical", "canonical"),
        ("canonical", "opencode"),
        ("claude_wb", "cc"),
        ("agy", "agy"),
        ("codex", "codex"),
        ("kimi", "kimi"),
    ):
        schemas = build_tool_schemas(fam, dial, surface="all")
        raw = json.dumps(list(schemas), separators=(",", ":")).encode("utf-8")
        assert len(raw) <= MAX_TOOLS_LIST_BYTES, f"{fam}/{dial} exceeded {MAX_TOOLS_LIST_BYTES}: {len(raw)}"
        for tool in schemas:
            enc = json.dumps(tool, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            assert len(enc) <= 450, f"{fam}/{dial}/{tool['name']}={len(enc)} B > 450 B"

        adapter = get_adapter(fam, dialect=dial)
        meta_map = adapter.tool_metadata(surface="all")
        if fam == "claude_wb":
            op = adapter.adapt_in("remote_Task", {"action": "wait", "task_id": "job_123"})
            assert op.action == "wait" and op.wait_ms == 600_000
            soft_s, hard_s = compute_watchdog_budget_s(
                meta_map["remote_Task"], {"action": "wait", "task_id": "job_123"}, family=fam, dialect=dial
            )
            assert soft_s == 600.0 and hard_s == 630.0
        elif fam == "canonical":
            op = adapter.adapt_in("remote_job", {"action": "wait", "job_id": "job_123"})
            assert op.action == "wait" and op.wait_ms == 600_000
        elif fam == "agy":
            op = adapter.adapt_in("remote_manage_task", {"Action": "wait", "TaskId": "job_123"})
            assert op.action == "wait" and op.wait_ms == 600_000
        elif fam == "codex":
            op = adapter.adapt_in("remote_write_stdin", {"action": "wait", "session_id": "job_123"})
            assert op.action == "wait" and op.wait_ms == 600_000
        elif fam == "kimi":
            op = adapter.adapt_in("remote_Task", {"action": "wait", "task_id": "job_123"})
            assert op.action == "wait" and op.wait_ms == 600_000

    # Host-aware MCP background next_step guidance (empirically verified per harness)
    sample_op = RemoteBashOp(command="sleep 10", target="a5-dev", yield_ms=0)
    sample_res = RemoteExecResult(
        op_id="op_bg_1",
        status="running",
        exit_code=None,
        stdout="",
        stderr="",
        truncated=False,
        job_id="job_abc",
        effect_state=EffectState.COMPLETED,
        payload={
            "mode": "background",
            "host_wakeup": False,
            "automatic_notification": False,
            "wait_command": "mindie-agent remote job wait --job-id job_abc --target a5-dev --json",
        },
    )
    for fam, dial, must_have in (
        ("claude_wb", "zcode", "run_in_background=true"),
        ("claude_wb", "cc", "run_in_background=true"),
        ("kimi", "kimi", "run_in_background=true"),
        ("canonical", "opencode", "run_in_background=true"),
        ("agy", "agy", "run_command(WaitMsBeforeAsync=500)"),
        ("codex", "codex", "do NOT end your turn"),
        ("canonical", "dsh", "do NOT end your turn"),
    ):
        out = get_adapter(fam, dialect=dial).adapt_out(sample_op, sample_res)
        body = json.loads(out["content"][0]["text"])
        assert body["host_wakeup"] is False
        assert body["automatic_notification"] is False
        assert must_have in body["next_step"], f"{fam}/{dial}: {body['next_step']}"


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon uses POSIX UDS")
def test_remote_bash_background_wakeup_receipt_and_job_wait_until_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    lock_dir = tmp_path / "locks"
    jobs_dir = str(tmp_path / "jobs")
    sr_run = Path(tempfile.mkdtemp(prefix="msrw-", dir="/tmp"))
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(home / ".mindie"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(state_dir))
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(state_dir / "remote-dev"))
    monkeypatch.setenv("MINDIE_REMOTE_LOCK_DIR", str(lock_dir))
    monkeypatch.setenv("MINDIE_SUBREAPER_RUN_DIR", str(sr_run))
    monkeypatch.setenv("MINDIE_DISABLE_FSYNC", "1")
    clear_caches()
    clear_target_resolvers()

    def _spawn_local_worker(
        target: TargetSpec,
        profile: AuthProfile | None,
        auth_hash: str,
        deadline: Deadline,
    ) -> RpcConnection:
        del profile, deadline
        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-u", str(RPC_WORKER_PATH)),
                env_overrides=(
                    ("MINDIE_REMOTE_LOCK_DIR", str(lock_dir)),
                    ("MINDIE_SUBREAPER_RUN_DIR", str(sr_run)),
                    ("MINDIE_DISABLE_FSYNC", "1"),
                    ("HOME", str(home)),
                ),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=target.pool_key(auth_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    pool = RpcConnectionPool(connector=_spawn_local_worker)
    target_str = f"root@127.0.0.1:22:{workspace}"
    try:
        # 1. Start a command that emits intermediate stdout before finishing after ~0.8s.
        cmd = (
            f"{sys.executable} -u -c "
            "\"import time, sys; print('step1', flush=True); time.sleep(0.4); "
            "print('step2', flush=True); time.sleep(0.4); print('done_ok', flush=True)\""
        )
        bg_res = remote_bash(
            RemoteBashRequest(command=cmd, target=target_str, cwd=str(workspace), yield_ms=0),
            pool=pool,
            state_dir=state_dir,
            subreaper_run_dir=str(sr_run),
            subreaper_jobs_dir=jobs_dir,
        )
        assert not bg_res.is_error and bg_res.payload is not None
        assert bg_res.payload["mode"] == "background"
        assert bg_res.payload["host_wakeup"] is False
        job_id = str(bg_res.payload["job_id"])
        assert f"mindie-agent remote job wait --job-id {job_id}" in bg_res.payload["wait_command"]
        assert "NOT auto-wake" in bg_res.payload["wakeup_note"]

        # 2. Wait with action=WAIT must NOT return early on 'step1' stdout; blocks until exit.
        t0 = time.monotonic()
        wait_res = remote_job(
            RemoteJobRequest(action=JobAction.WAIT, target=target_str, job_id=job_id, wait_ms=15_000),
            pool=pool,
            state_dir=state_dir,
            subreaper_run_dir=str(sr_run),
            subreaper_jobs_dir=jobs_dir,
        )
        elapsed = time.monotonic() - t0
        assert not wait_res.is_error and wait_res.payload is not None
        assert wait_res.payload["state"] == JobLifecycleState.COMPLETED.value
        assert wait_res.payload["exit_code"] == 0
        assert wait_res.payload["timed_out"] is False
        assert "step1" in wait_res.payload["stdout"]
        assert "step2" in wait_res.payload["stdout"]
        assert "done_ok" in wait_res.payload["stdout"]
        assert elapsed >= 0.5, f"wait returned prematurely before process exit ({elapsed:.2f}s)"

        # 3. Non-zero exit code reports FAILED + exit_code=7.
        fail_cmd = f"{sys.executable} -c \"import time, sys; time.sleep(0.2); sys.exit(7)\""
        bg_fail = remote_bash(
            RemoteBashRequest(command=fail_cmd, target=target_str, cwd=str(workspace), yield_ms=0),
            pool=pool,
            state_dir=state_dir,
            subreaper_run_dir=str(sr_run),
            subreaper_jobs_dir=jobs_dir,
        )
        assert not bg_fail.is_error and bg_fail.payload is not None
        fail_jid = str(bg_fail.payload["job_id"])
        fail_wait = remote_job(
            RemoteJobRequest(action=JobAction.WAIT, target=target_str, job_id=fail_jid, wait_ms=15_000),
            pool=pool,
            state_dir=state_dir,
            subreaper_run_dir=str(sr_run),
            subreaper_jobs_dir=jobs_dir,
        )
        assert not fail_wait.is_error and fail_wait.payload is not None
        assert fail_wait.payload["state"] == JobLifecycleState.FAILED.value
        assert fail_wait.payload["exit_code"] == 7

        # 4. Short wait timeout returns explicit ExitCode.TIMEOUT with wakeup fields.
        slow_cmd = f"{sys.executable} -c \"import time; time.sleep(5)\""
        bg_slow = remote_bash(
            RemoteBashRequest(command=slow_cmd, target=target_str, cwd=str(workspace), yield_ms=0),
            pool=pool,
            state_dir=state_dir,
            subreaper_run_dir=str(sr_run),
            subreaper_jobs_dir=jobs_dir,
        )
        assert not bg_slow.is_error and bg_slow.payload is not None
        slow_jid = str(bg_slow.payload["job_id"])
        try:
            to_res = remote_job(
                RemoteJobRequest(action=JobAction.WAIT, target=target_str, job_id=slow_jid, wait_ms=300),
                pool=pool,
                state_dir=state_dir,
                subreaper_run_dir=str(sr_run),
                subreaper_jobs_dir=jobs_dir,
            )
            assert to_res.is_error and to_res.exit_code is ExitCode.UNCERTAIN
            assert to_res.payload is not None and to_res.payload["timed_out"] is True
            assert to_res.payload["host_wakeup"] is False
            assert to_res.reconcile_command and slow_jid in to_res.reconcile_command
        finally:
            remote_job(
                RemoteJobRequest(action=JobAction.STOP, target=target_str, job_id=slow_jid, grace_ms=500),
                pool=pool,
                state_dir=state_dir,
                subreaper_run_dir=str(sr_run),
                subreaper_jobs_dir=jobs_dir,
            )

        # 5. CLI `remote bash` defaults to waiting until exit; `--background` detaches immediately.
        assert remote_cli_run(["job", "--help"]) == 0
        assert remote_cli_run(["bash", "--help"]) == 0
        monkeypatch.setenv("SUBREAPER_JOBS_DIR", jobs_dir)
        rc_bg = remote_cli_run(
            ["bash", "--target", target_str, "--cwd", str(workspace), "--background", "--json", "--command", f"{sys.executable} -c \"import time; time.sleep(0.2); print('bg_ok')\""],
            pool=pool,
        )
        assert rc_bg == 0
        rc_fg = remote_cli_run(
            ["bash", "--target", target_str, "--cwd", str(workspace), "--timeout", "15", "--json", "--command", f"{sys.executable} -c \"import time; time.sleep(0.2); print('fg_ok')\""],
            pool=pool,
        )
        assert rc_fg == 0

        # 6. Stale idle subreaper_daemon with mismatched source_sha256 is automatically overwritten & restarted.
        from mindie_agent.remote import rpc_worker as rw
        from mindie_agent.remote.subreaper_daemon import uds_call

        sock_path = sr_run / "daemon.sock"
        ping1 = uds_call(sock_path, {"op": "ping"}, timeout_s=2.0)
        assert ping1.get("ok") is True and "wait_until_exit" in (ping1.get("capabilities") or [])
        old_pid = int(ping1["pid"])
        old_sha = str(ping1.get("source_sha256") or "")
        assert len(old_sha) == 64

        patched_src = (REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py").read_text(encoding="utf-8") + "\n# auto-upgrade-marker\n"
        tok = rw.InflightToken(req_id=99)
        ping_res, _ = rw._op_subreaper(
            "subreaper.ping",
            {"subreaper_run_dir": str(sr_run), "subreaper_jobs_dir": jobs_dir, "subreaper_source": patched_src},
            tok,
        )
        assert ping_res.get("ok") is True
        assert int(ping_res["pid"]) != old_pid, "Idle subreaper_daemon was NOT recycled on source_sha256 mismatch!"
        assert ping_res.get("source_sha256") != old_sha
    finally:
        pool.close_all()
        sock = sr_run / "daemon.sock"
        if sock.exists():
            from mindie_agent.remote.subreaper_daemon import uds_call

            with contextlib.suppress(Exception):
                uds_call(sock, {"op": "shutdown"}, timeout_s=2.0)
        shutil.rmtree(sr_run, ignore_errors=True)
        clear_caches()
        clear_target_resolvers()
