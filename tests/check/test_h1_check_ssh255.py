# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check CLI receipts for transport failures before and after worker readiness."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from mindie_agent.check import cli as check_cli
from mindie_agent.core.platform import resolve_machines_path
from mindie_agent.remote.ops_files import get_rpc_worker_source
from mindie_agent.remote.ssh_pool import build_remote_worker_bootstrap, get_rpc_pool

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.skipif(sys.platform == "win32", reason="SSH fixture uses a POSIX executable script"),
]


@pytest.fixture
def preflight_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Use a local executable in place of the network transport."""
    machines_path = resolve_machines_path()
    machines_path.parent.mkdir(parents=True)
    machines_path.write_text(json.dumps({
        "schema_version": "mindie-machines/2",
        "machines": {
            "node-a": {"ssh_host": "192.0.2.10", "ssh_user": "operator", "default_python": sys.executable},
            "node-b": {"ssh_host": "192.0.2.11", "ssh_user": "operator", "default_python": sys.executable},
        },
    }), encoding="utf-8")
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    monkeypatch.setenv("PATH", str(ssh.parent))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    yield ssh
    get_rpc_pool().close_all()


@pytest.mark.parametrize(
    ("stderr", "error_code", "retryable"),
    [
        ("Connection refused", "ssh_connect_refused", True),
        ("Connection timed out", "tcp_unreachable", True),
        ("kex_exchange_identification: banner line contains invalid characters", "ssh_connect_uncertain", True),
        ("Permission denied (publickey).", "pubkey_auth_failed", False),
    ],
)
@pytest.mark.parametrize("command", ["env", "checkpoint", "preflight"])
def test_h1_check_cli_preconnect_ssh_255_never_wrapped_as_uncertain(
    preflight_ssh: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stderr: str,
    error_code: str,
    retryable: bool,
    command: str,
) -> None:
    attempts = tmp_path / "ssh-attempts"
    preflight_ssh.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"with Path({str(attempts)!r}).open('a') as log: log.write(sys.argv[-2] + '\\n')\n"
        f"print({stderr!r}, file=sys.stderr)\n"
        "raise SystemExit(255)\n",
        encoding="utf-8",
    )
    preflight_ssh.chmod(0o700)
    args = {
        "env": ["node-a"],
        "checkpoint": ["node-a:/models/qwen"],
        "preflight": ["--target", "node-a", "--model", "/models/qwen"],
    }
    assert check_cli.main([command, *args[command], "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    doc = json.loads(captured.out)
    assert doc["schema"] == "mindie.result/1"
    assert doc["is_error"] is True
    assert doc["outcome"] == "failed"
    assert doc["submission"] == "not_sent"
    assert doc["effect_state"] == "not_applied"
    assert doc["error_code"] == error_code
    assert doc["retryable"] is retryable
    assert attempts.read_text(encoding="utf-8").splitlines() == ["192.0.2.10"]


def test_h1_check_cli_preserves_true_post_connect_uncertain_error(
    preflight_ssh: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _, bootstrap = build_remote_worker_bootstrap(get_rpc_worker_source(), python_bin=sys.executable)
    preflight_ssh.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from mindie_agent.remote.ssh_pool import RpcStreamType, decode_frame_from_stream, encode_json_frame\n"
        f"sys.stdin.buffer.read({len(bootstrap or b'')})\n"
        "sys.stdout.buffer.write(encode_json_frame(RpcStreamType.EVENT_WAKE, 0, {'event': 'ready'}))\n"
        "sys.stdout.buffer.flush()\n"
        "request = decode_frame_from_stream(sys.stdin.buffer)\n"
        "assert request.stream_type is RpcStreamType.RPC_REQ and request.req_id > 0\n"
        "raise SystemExit(255)\n",
        encoding="utf-8",
    )
    preflight_ssh.chmod(0o700)
    assert check_cli.main(["env", "node-a", "--json"]) == 11
    captured = capsys.readouterr()
    assert captured.err == ""
    doc = json.loads(captured.out)
    assert doc["outcome"] == "unknown"
    assert doc["submission"] == "uncertain"
    assert doc["effect_state"] == "unknown"
    assert doc["error_code"] == "rpc_pipe_broken"
