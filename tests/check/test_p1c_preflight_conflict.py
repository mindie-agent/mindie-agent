# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Preflight target validation with a local checkpoint and real remote worker."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import pytest
from mindie_agent.check import cli as check_cli
from mindie_agent.core.process import SpawnSpec, spawn_owned

from .test_check import _write_safetensors
from .test_h1_check_ssh255 import preflight_ssh as preflight_ssh

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.skipif(sys.platform != "linux", reason="Remote preflight inspects Linux /proc process environments"),
]


@pytest.fixture
def preflight_model(tmp_path: Path) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"hidden_size": 512, "num_attention_heads": 4, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors(model_dir / "model.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [512, 512], bytes(512 * 512 * 2)),
    })
    return model_dir


@pytest.fixture
def ssh_log(preflight_ssh: Path, tmp_path: Path) -> Path:
    attempts = tmp_path / "ssh-attempts"
    preflight_ssh.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do previous=${last-}; last="$arg"; done\n'
        f'printf "%s\\n" "$previous" >> {shlex.quote(str(attempts))}\n'
        'exec /bin/sh -c "exec $last"\n',
        encoding="utf-8",
    )
    preflight_ssh.chmod(0o700)
    return attempts


@pytest.mark.parametrize(("command", "target"), [
    ("preflight", "node-a"),
    ("preflight", "local"),
    ("checkpoint", "node-a"),
])
def test_preflight_rejects_conflicting_target_and_model_before_probing(
    preflight_model: Path,
    ssh_log: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    target: str,
) -> None:
    model = f"node-b:{preflight_model}"
    model_args = ["--model", model] if command == "preflight" else [model]
    assert check_cli.main([command, "--target", target, *model_args, "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    doc = json.loads(captured.out)
    assert doc["is_error"] is True
    assert doc["error_code"] == "CONFLICTING_TARGET_SELECTORS"
    assert doc["submission"] == "not_sent"
    assert target in doc["message"] and "node-b" in doc["message"]
    assert not ssh_log.exists()


@pytest.mark.parametrize("target_args", [(), ("--target", "node-b")])
def test_preflight_resolves_single_target_when_target_omitted_or_matching(
    preflight_model: Path,
    ssh_log: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_args: tuple[str, ...],
) -> None:
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    workload = SpawnSpec(
        (sys.executable, "-u", "-c", "import sys; print('ready'); sys.stdin.buffer.read()"),
        env_overrides=(("HCCL_SOCKET_IFNAME", "eth0"), ("GLOO_SOCKET_IFNAME", "eth1")),
    )
    with spawn_owned(workload) as process:
        assert process.stdout and process.stdout.readline() == b"ready\n"
        assert check_cli.main([
            "preflight", *target_args, "--model", f"node-b:{preflight_model}",
            "--pid", str(process.pid), "--shm-dir", str(shm_dir), "--json",
        ]) == 3
        captured = capsys.readouterr()
        assert captured.err == ""
        doc = json.loads(captured.out)
        assert doc["error_code"] == "PREFLIGHT_FAILED"
        payload = doc["payload"]
        assert payload["target"] == "node-b"
        env = payload["env"]
        assert env["executed_remotely"] and env["target"] == "node-b" and env["pid_inspected"] == process.pid
        mismatch, = [issue for issue in env["conflicts"] if issue["code"] == "multinode_socket_ifname_mismatch"]
        assert set(mismatch["env_keys"]) >= {"HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"}
        assert "eth0" in mismatch["detail"] and "eth1" in mismatch["detail"]
        checkpoint = payload["checkpoint"]
        assert checkpoint["executed_remotely"] and checkpoint["target"] == "node-b"
        assert checkpoint["model_dir"] == str(preflight_model)
        assert checkpoint["valid"] and checkpoint["shard_count"] == 1
        assert checkpoint["head_dim"] == 128 and checkpoint["ub_32b_aligned"]
    assert ssh_log.read_text(encoding="utf-8").splitlines() == ["192.0.2.11"]
