# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Local MDRP transport for exercising the real MCP remote operations."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from mindie_agent.core.api import Deadline, SpawnSpec, spawn_owned
from mindie_agent.mcp.router import InProcessKernelExecutor
from mindie_agent.remote.api import AuthProfile, TargetSpec
from mindie_agent.remote.ssh_pool import RpcConnection, RpcConnectionPool

_RPC_WORKER = Path(__file__).resolve().parents[2] / "mindie_agent" / "remote" / "rpc_worker.py"


@pytest.fixture
def remote_kernel(
    tmp_path: Path,
    isolate_host_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[InProcessKernelExecutor]:
    if sys.platform == "win32":
        pytest.skip("The local RPC worker uses POSIX remote paths")
    from mindie_agent.remote.subreaper_daemon import uds_call

    run_dir = isolate_host_environment / "sr"
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "machines.json").write_text(json.dumps({
        "schema": "mindie-machines/1",
        "default_alias": "worker",
        "machines": {"worker": {
            "ssh_host": "192.0.2.40",
            "ssh_user": "tester",
            "ssh_port": 2222,
            "root": str(tmp_path),
            "cwd": str(tmp_path),
        }},
    }), encoding="utf-8")
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote-state"))

    def connect(target: TargetSpec, profile: AuthProfile | None, auth_hash: str, deadline: Deadline) -> RpcConnection:
        # Replace only the SSH hop. Requests and receipts still use MDRP v2 pipes.
        proc = spawn_owned(SpawnSpec(
            argv=(sys.executable, "-I", "-u", str(_RPC_WORKER)),
            env_overrides=(
                ("MINDIE_SUBREAPER_RUN_DIR", str(run_dir)),
                ("MINDIE_REMOTE_LOCK_DIR", str(isolate_host_environment / "locks")),
            ),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        ))
        assert proc.stdin and proc.stdout
        return RpcConnection(
            pool_key=target.pool_key(auth_hash), stdin=proc.stdin, stdout=proc.stdout,
            stderr=proc.stderr, process=proc,
        )

    pool = RpcConnectionPool(connector=connect)
    try:
        yield InProcessKernelExecutor(rpc_pool=pool)
    finally:
        try:
            sock = run_dir / "daemon.sock"
            if sock.exists():
                assert uds_call(sock, {"op": "shutdown"}, timeout_s=3)["ok"] is True
        finally:
            pool.close_all()
