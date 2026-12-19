# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED real business-guarding tests for `mindie_agent.remote` (`v0.2.0-rc3a`)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import socket
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Never

import pytest
from mindie_agent.core.api import Deadline, ProcessSpec, run_owned

if os.name == "posix":
    from tests.remote.test_remote_ops import isolated_env as isolated_env
    from tests.remote.test_remote_ops import local_worker_pool as local_worker_pool

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.tier1
def test_ops_patch_imports_without_fcntl_and_patches_win32_paths(tmp_path: Path) -> None:
    """RC2-WIN11-IMPORT-FCNTL-002 / PERF-002 / S12 / RT-13."""
    # 1. Real subprocess blocking `fcntl` via sys.meta_path simulates Win11 import.
    script = (
        "import sys\n"
        "import mindie_agent.core.api  # noqa: F401 (already Win32-guarded)\n"
        "class _BlockFcntl:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'fcntl':\n"
        "            raise ModuleNotFoundError(\"No module named 'fcntl'\")\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockFcntl())\n"
        "sys.modules.pop('fcntl', None)\n"
        "import mindie_agent.remote.ops_patch as mod\n"
        "assert hasattr(mod, 'apply_patch_local')\n"
    )
    proc = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-B", "-c", script),
            deadline=Deadline.from_timeout(10.0),
            cwd=REPO_ROOT,
            env_unset=("PYTHONPATH",),
        )
    )
    assert proc.exit_code == 0, f"ops_patch failed without fcntl:\n{proc.stderr!r}"

    # 2. Real FileLock atomic patch + cross-platform local path validation for Win32 paths.
    from mindie_agent.remote import ops_patch

    assert hasattr(ops_patch, "_validate_local_patch_path")
    win_resolved = ops_patch._validate_local_patch_path(
        r"sub\demo.py",
        root=r"C:\Users\dev\repo",
        cwd=r"C:\Users\dev\repo",
        is_windows=True,
    )
    assert win_resolved.startswith("C:\\") and win_resolved.endswith("demo.py")

    target_dir = tmp_path / "ws"
    target_dir.mkdir()
    (target_dir / "a.txt").write_text("hello\nworld\n", encoding="utf-8")
    patch_text = (
        "*** Begin Patch\n"
        "*** Update File: a.txt\n"
        "@@\n"
        " hello\n"
        "-world\n"
        "+ascend\n"
        "*** End Patch\n"
    )
    res = ops_patch.apply_patch_local(
        patch_text,
        root=str(target_dir),
        cwd=str(target_dir),
        lock_dir=tmp_path / "locks",
    )
    assert res["files_changed"][0]["action"] == "update"
    assert (target_dir / "a.txt").read_text(encoding="utf-8") == "hello\nascend\n"


@pytest.mark.tier1
def test_askpass_native_entrypoint_and_corrupt_state_and_lazy_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-006 / MA-P0-06 / MA-P0-07 / PERF-022."""
    # 1. pyproject.toml registers native `mindie-askpass` entrypoint (no `.cmd` %* RCE).
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts.get("mindie-askpass") == "mindie_agent.remote.auth:askpass_main"

    from mindie_agent.core.outcome import EffectState, StateCorruptError
    from mindie_agent.remote import auth as auth_mod
    from mindie_agent.remote import target as target_mod
    from mindie_agent.remote.api import (
        JobLifecycleState,
        ReadLedgerEntry,
        RemoteJobState,
    )

    # The isolated interpreter has its own adjacent executable search paths.
    env = tmp_path / "interpreter"
    created = run_owned(ProcessSpec(
        argv=(sys.executable, "-B", "-m", "venv", "--without-pip", "--system-site-packages", str(env)),
        deadline=Deadline.from_timeout(20),
    ))
    assert created.exit_code == 0, created.stderr
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    batch = bin_dir / "mindie-askpass.cmd"
    batch.write_text("@exit /b 1\n", encoding="utf-8")
    native_exe = python.with_name("mindie-askpass.exe")
    path_helper = bin_dir / ("mindie-askpass.exe" if os.name == "nt" else "mindie-askpass")

    script = """
from mindie_agent.core.platform import PlatformKind
from mindie_agent.remote.auth import create_askpass_context
from mindie_agent.remote.api import AuthError

try:
    with create_askpass_context("test-secret", platform_override=PlatformKind.WIN32) as pairs:
        print(dict(pairs)["SSH_ASKPASS"])
except AuthError as exc:
    print(exc.code)
"""
    def check_askpass(expected: str) -> None:
        result = run_owned(ProcessSpec(
            argv=(str(python), "-B", "-c", script),
            cwd=REPO_ROOT,
            env_overrides=(("PATH", str(bin_dir)),),
            env_unset=("PYTHONPATH",),
            deadline=Deadline.from_timeout(10),
        ))
        assert result.exit_code == 0, result.stderr
        assert result.stdout.decode().strip() == expected

    check_askpass("askpass_binary_missing")
    shutil.copy2(python, native_exe)
    check_askpass(str(native_exe))
    shutil.copy2(python, path_helper)
    check_askpass(str(path_helper))

    # 2. Corrupt credentials.json raises StateCorruptError without touching disk (MA-P0-06).
    auth_home = tmp_path / "auth"
    auth_home.mkdir()
    monkeypatch.setenv("REMOTE_DEV_AUTH_DIR", str(auth_home))
    cred_path = auth_home / "credentials.json"
    corrupt_bytes = b"{not-valid-json-credentials"
    cred_path.write_bytes(corrupt_bytes)
    with pytest.raises(StateCorruptError) as exc_cred:
        auth_mod.load_stored_secret("auth-1")
    assert exc_cred.value.error_code == "STATE_CORRUPT"
    assert exc_cred.value.effect_state is EffectState.NOT_APPLIED
    assert exc_cred.value.retryable is False
    with pytest.raises(StateCorruptError):
        auth_mod.store_secret("auth-1", "pw")
    assert cred_path.read_bytes() == corrupt_bytes

    # 3. Corrupt read_ledger.json & jobs_index.json raise StateCorruptError untouched (MA-P0-07).
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    bad_ledger = state_dir / "read_ledger.json"
    bad_ledger.write_bytes(b"{broken-ledger")
    with pytest.raises(StateCorruptError):
        target_mod.load_read_ledger(state_dir=state_dir)
    with pytest.raises(StateCorruptError):
        target_mod.record_read_entry(
            ReadLedgerEntry("ep", "/a.py", 10, 1, 1, None, time.time()),
            state_dir=state_dir,
        )
    assert bad_ledger.read_bytes() == b"{broken-ledger"

    bad_jobs = state_dir / "jobs_index.json"
    bad_jobs.write_bytes(b"{broken-jobs")
    with pytest.raises(StateCorruptError):
        target_mod.load_jobs_index(state_dir=state_dir)
    with pytest.raises(StateCorruptError):
        target_mod.upsert_job_state(
            RemoteJobState("j1", "ep", JobLifecycleState.RUNNING),
            state_dir=state_dir,
        )
    assert bad_jobs.read_bytes() == b"{broken-jobs"

    # 4. lazy_prune_state() is wired into write_receipt / upsert_job_state & caps read_ledger (PERF-022).
    clean_state = tmp_path / "clean_state"
    clean_state.mkdir()
    old_ts = time.time() - 30 * 86400
    stale_receipt = clean_state / "receipts" / "old.json"
    stale_receipt.parent.mkdir(parents=True)
    stale_receipt.write_text('{"ok":true}\n', encoding="utf-8")
    os.utime(stale_receipt, (old_ts, old_ts))
    target_mod.write_receipt("fresh", {"ok": True}, state_dir=clean_state)
    assert not stale_receipt.exists(), "write_receipt must trigger lazy_prune_state to remove stale receipts"
    assert getattr(target_mod, "MAX_READ_LEDGER_ENTRIES", 0) == 4096


@pytest.mark.tier1
def test_alias_target_key_and_run_remote_python_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC2-MAC-TARGETKEY-IPV4-001 / S11."""
    private_ip = "10." + "88.77.66"

    from mindie_agent.remote import ops_exec
    from mindie_agent.remote.api import RemoteError, TargetSpec
    from mindie_agent.remote.ops_files import get_rpc_worker_source
    from mindie_agent.remote.ssh_pool import RpcConnection, RpcConnectionPool
    from mindie_agent.remote.target import endpoint_key_for_target, resolve_target

    # 1. Alias-based target_key NEVER leaks raw IPv4.
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    machines_path = cfg / "machines.json"
    machines_path.write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "default_alias": "ascend-a3-lab",
                "machines": {
                    "ascend-a3-lab": {
                        "ssh_host": private_ip,
                        "ssh_port": 22,
                        "ssh_user": "root",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    spec = resolve_target("ascend-a3-lab", machines_path=machines_path)
    tkey = endpoint_key_for_target(spec)
    assert "ascend-a3-lab" in tkey
    assert private_ip not in tkey

    raw_ip_spec = TargetSpec(host=private_ip, port=22, user="root")
    raw_tkey = endpoint_key_for_target(raw_ip_spec)
    assert private_ip not in raw_tkey

    # 2. run_remote_python_json executes python3 -I, restores sys.stdin, unwraps mindie-remote-payload/1, caps 512 KiB.
    worker_path = tmp_path / "rpc_worker_local.py"
    worker_path.write_text(get_rpc_worker_source(), encoding="utf-8")

    def _local_connector(
        target: TargetSpec,
        _profile: Any,
        auth_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        from mindie_agent.core.api import SpawnSpec, spawn_owned

        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-u", str(worker_path)),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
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

    pool = RpcConnectionPool(connector=_local_connector)
    try:
        envelope_script = (
            "import json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "print(json.dumps({'schema': 'mindie-remote-payload/1', 'ok': True, "
            "'payload': {'isolated': sys.flags.isolated, 'echo': req['v']}}))\n"
        )
        out = ops_exec.run_remote_python_json(spec, envelope_script, {"v": 42}, pool=pool)
        assert out == {"isolated": 1, "echo": 42}

        big_script = "import json; print(json.dumps({'blob': 'x' * (600 * 1024)}))\n"
        with pytest.raises(RemoteError) as exc_big:
            ops_exec.run_remote_python_json(spec, big_script, {}, pool=pool)
        assert exc_big.value.code == "remote_python_stdout_too_large"
    finally:
        pool.close_all()


@pytest.mark.tier0
@pytest.mark.parametrize(
    "cmd",
    [
        "$'reboot'",
        "$'npu-smi' set -t reset",
        r"$'\x72eboot'",
        "! reboot",
        "if true; then reboot; fi",
        "for x in 1; do reboot; done",
        "bash --norc -c reboot",
        "sh -c -- reboot",
        "sudo -nu root reboot",
        "eval reboot",
        "su -c reboot",
        "setsid reboot",
        "flock /tmp/lock reboot",
        "doas reboot",
        "taskset -c 0 reboot",
        "numactl --interleave=all reboot",
        "nsenter -t 1 reboot",
        "chroot / reboot",
        "echo reboot | sh",
        "sh <<< 'reboot'",
        "bash <<EOF\nreboot\nEOF",
        "sh -c \"sh -c 'sh -c \\\"sh -c \\\\\\\"sh -c echo\\\\\\\"\\\"'\"",
        "dd if=/dev/zero of=//dev/sda",
        "cat /dev/zero > /dev/sda",
        "cat /dev/zero > //dev/sda",
        "echo x > /dev/./nvme0n1",
        "shred /dev/sda",
        "blkdiscard /dev/nvme0n1",
        "sgdisk -Z /dev/sda",
        "sfdisk /dev/sda",
        "sfdisk -Walways /dev/sda",
        "sfdisk -Xdos /dev/sda",
        "sfdisk -l --delete /dev/sda",
        "sfdisk -l -N 1 /dev/sda",
        "fdisk -c=dos /dev/sda",
        "fdisk -u=cylinders /dev/sda",
        "fdisk -Walways /dev/sda",
        "fdisk -l -w always /dev/sda",
        "cat /dev/zero >&/dev/nvme0n1",
        "cat /dev/zero >& /dev/sda",
        "cat /dev/zero >&'/dev/sda'",
        "mkswap /dev/sda1",
        "parted -l /dev/sda mklabel gpt",
        "shutdown -c -r now",
    ],
)
def test_command_policy_blocks_all_req008_bypass_vectors(cmd: str) -> None:
    """REQ-008: all 15+ empirically verified bypass vectors MUST require confirmation."""
    from mindie_agent.remote.command_policy import evaluate_command

    verdict = evaluate_command(cmd)
    assert verdict.allowed is False, f"Bypass succeeded for {cmd!r}: {verdict}"
    assert verdict.requires_confirm is True


@pytest.mark.tier0
@pytest.mark.parametrize(("command", "rule"), [
    ("npu-smi set -t power-mode", "npu_smi_set"),
    ("sudo env DEVICE=0 /usr/bin/npu-smi set -t power-mode", "npu_smi_set"),
    ("if true; then sh -c 'npu-smi set -t power-mode'; fi", "npu_smi_set"),
    ("npu-smi set -t reset", "npu_smi_set_reset"),
    ("npu-smi set -t=reset", "npu_smi_set_reset"),
])
def test_npu_smi_settings_use_explicit_confirmation(command, rule):
    from mindie_agent.remote.command_policy import evaluate_command

    blocked = evaluate_command(command)
    assert blocked.matched_rule == rule
    assert not blocked.allowed and blocked.requires_confirm
    confirmed = evaluate_command(command, confirm=True)
    assert confirmed.allowed and not confirmed.requires_confirm
    assert confirmed.matched_rule == rule


@pytest.mark.tier0
def test_npu_smi_settings_are_blocked_before_target_resolution(capsys):
    import io

    from mindie_agent.mcp.server import create_server
    from mindie_agent.remote import cli_run

    command = "npu-smi set -t power-mode"
    target = "unregistered-remote-setting-target"
    assert cli_run(["bash", "--target", target, "--command", command, "--json"]) == 10
    cli_error = json.loads(capsys.readouterr().out)
    assert cli_error["error_code"] == "dangerous_command_blocked"
    assert cli_error["submission"] == "not_sent"
    assert cli_error["effect_state"] == "not_applied"
    assert cli_error["payload"]["details"]["matched_rule"] == "npu_smi_set"

    server = create_server(cli_host="dsh", in_stream=io.BytesIO(), out_stream=io.BytesIO())
    server._ensure_session()
    reply = server.router.call_tool("remote_bash", {"target": target, "command": command})
    assert reply["isError"]
    error = json.loads(reply["content"][0]["text"])
    assert error["error_code"] == "dangerous_command_blocked"
    assert error["submission_state"] == "not_sent"
    assert error["effect_state"] == "not_applied"


@pytest.mark.tier0
def test_command_policy_still_allows_safe_redirects_and_readonly_ops() -> None:
    from mindie_agent.remote.command_policy import evaluate_command

    for safe in (
        "echo hello > /dev/null",
        "echo err >&2",
        "echo ok 2>&1",
        "echo ok >&-",
        "echo ok 2>&3-",
        "echo ok >& /dev/null",
        "dd if=/dev/zero of=/dev/null bs=1k count=1",
        "fdisk -l /dev/sda",
        "fdisk -lu /dev/sda",
        "fdisk -s /dev/sda",
        "sfdisk -l /dev/sda",
        "sfdisk -d /dev/sda",
        "sfdisk -Jl /dev/sda",
        "parted -l",
        "shutdown -c",
        "npu-smi info",
    ):
        v = evaluate_command(safe)
        assert v.allowed is True, f"False positive on safe command {safe!r}: {v}"


@pytest.mark.tier0
@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "rm -rf /*",
        "rm -rf --no-preserve-root /",
        "rm -fr /",
        "rm -rf /etc",
        "rm -rf /usr",
        "rm -rf /root",
        "rm -rf /var",
        "rm -rf /boot",
        "rm -rf /lib",
        "rm -rf /bin",
        "rm -rf /sbin",
        "rm -r -f /",
        "rm --recursive --force /etc",
        "rm -f -r /usr",
        "rm -R /var",
        "rm -rf -- /etc/",
        "rm /tmp/build_dir /etc -rf",
        "sudo '/bin/rm' -rf '/'",
        "printf ready && sudo rm -rf /",
        "sh -c 'rm -rf /'",
        "sudo sh -c 'printf ready; rm --force --recursive /etc'",
        "rm -rf //usr/./",
        "rm -rf /tmp/../etc",
        "rm -rf /etc/*",
        "rm -rf /lib*",
        "rm -rf /et[c]",
    ],
)
def test_root_removal_is_blocked_before_ssh(
    command: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.core.api import EffectState, ExitCode, SubmissionState
    from mindie_agent.remote.api import DangerCategory, RemoteBashRequest
    from mindie_agent.remote.command_policy import CONFIRM_ENV_VAR, evaluate_command
    from mindie_agent.remote.ops_exec import remote_bash
    from mindie_agent.remote.ssh_pool import RpcConnectionPool

    monkeypatch.delenv(CONFIRM_ENV_VAR, raising=False)

    def fail_on_connect(*_args: object) -> Never:
        pytest.fail("Blocked command attempted to open an SSH connection")

    verdict = evaluate_command(command)
    assert verdict.allowed is False
    assert verdict.requires_confirm is True
    assert verdict.category is DangerCategory.DISK_FORMAT
    assert verdict.matched_rule == "disk_rm_protected_root"
    assert evaluate_command(command, confirm=True).allowed is True

    result = remote_bash(
        RemoteBashRequest(command=command, target="tester@127.0.0.1:2222"),
        pool=RpcConnectionPool(connector=fail_on_connect),
    )
    assert result.error_code == "dangerous_command_blocked"
    assert result.exit_code == ExitCode.PRECONDITION_DENIED
    assert result.submission is SubmissionState.NOT_SENT
    assert result.effect_state is EffectState.NOT_APPLIED


@pytest.mark.tier0
@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /tmp/build_dir",
        "rm -rf /tmp/build_*",
        "rm -r -- /var/tmp/project",
        "sudo rm --recursive --force /opt/project/build",
        "sh -c 'rm -rf ./build'",
        "rm -rf /tmp/usr /tmp/etc",
        "rm -rf /etc-build /usr-workspace",
        "printf '%s\\n' 'rm -rf /etc'",
    ],
)
def test_root_removal_policy_allows_project_cleanup(command: str) -> None:
    from mindie_agent.remote.command_policy import evaluate_command

    verdict = evaluate_command(command)
    assert verdict.allowed is True
    assert verdict.requires_confirm is False
    assert verdict.matched_rule is None


@pytest.mark.tier1
def test_ssh_pool_hardening_perf_and_refused_classification(tmp_path: Path) -> None:
    """REQ-005 / MA-P0-04 / PERF-003 / 014 / 015 / 016 / 018 / 021 / 025 / RC2-MAC-SSH-REFUSED."""
    from mindie_agent.core.outcome import Deadline, SubmissionState
    from mindie_agent.remote import ssh_pool
    from mindie_agent.remote.api import ContainerMode, RemoteError, TargetSpec

    # 1. Reject -oProxyCommand= in host, user, identity_file (REQ-005).
    for bad_spec in (
        TargetSpec(host="-oProxyCommand=id", port=22, user="root"),
        TargetSpec(host="192.0.2.1", port=22, user="-oProxyCommand=id"),
        TargetSpec(host="192.0.2.1", port=22, user="root", identity_file="-oProxyCommand=id"),
        TargetSpec(host="192.0.2.1 evil", port=22, user="root"),
    ):
        with pytest.raises(RemoteError):
            ssh_pool.build_ssh_argv(bad_spec, "true", ssh_bin="/usr/bin/ssh")

    # 2. resolve_ssh_command_for_machine frozen contract + ConnectTimeout + ControlPath <= 52 B.
    assert hasattr(ssh_pool, "resolve_ssh_command_for_machine")
    key_file = tmp_path / "id_ed25519"
    key_file.write_text("PRIVATE-KEY-PLACEHOLDER\n", encoding="utf-8")

    argv_nomux = ssh_pool.resolve_ssh_command_for_machine(
        {
            "alias": "a3-node",
            "ssh_host": "192.0.2.9",
            "ssh_user": "ascend",
            "ssh_port": 2222,
            "identity_file": str(key_file),
        },
        "echo hi",
        connect_timeout_s=7.0,
        use_mux=False,
        ssh_bin="/usr/bin/ssh",
    )
    assert "ConnectTimeout=7" in argv_nomux
    assert "-i" in argv_nomux and str(key_file) in argv_nomux
    assert "--" in argv_nomux

    with pytest.raises(RemoteError) as exc_bad_host:
        ssh_pool.resolve_ssh_command_for_machine(
            {"ssh_host": "-oProxyCommand=id", "ssh_user": "root", "ssh_port": 22},
            "true",
            ssh_bin="/usr/bin/ssh",
        )
    assert exc_bad_host.value.submission_state is SubmissionState.NOT_SENT

    with pytest.raises(RemoteError) as exc_missing_key:
        ssh_pool.resolve_ssh_command_for_machine(
            {
                "ssh_host": "192.0.2.9",
                "ssh_user": "root",
                "ssh_port": 22,
                "identity_file": str(tmp_path / "does_not_exist_key"),
            },
            "true",
            ssh_bin="/usr/bin/ssh",
        )
    assert exc_missing_key.value.code == "SSH_IDENTITY_UNREADABLE"

    good_spec = TargetSpec(host="192.0.2.9", port=22, user="root")
    argv_mux = ssh_pool.build_ssh_argv(
        good_spec,
        "true",
        ssh_bin="/usr/bin/ssh",
        use_mux=True,
        disable_mux=False,
        connect_timeout_s=9,
    )
    assert "ConnectTimeout=9" in argv_mux
    cp_opt = next(a for a in argv_mux if a.startswith("ControlPath="))
    cp_val = cp_opt[len("ControlPath=") :]
    assert len(cp_val.encode("utf-8")) <= 52, f"ControlPath too long ({len(cp_val)}B): {cp_val}"

    # 3. Real TCP Connection refused -> NOT_SENT / FAILED (RC2-MAC-SSH-REFUSED-UNCERTAIN-001).
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    refused_dec = ssh_pool.classify_connect_failure(
        exit_code=255,
        stdout_bytes=0,
        ready_received=False,
        stderr_text=f"ssh: connect to host 127.0.0.1 port {closed_port}: Connection refused",
        repair_allowed_flag=True,
        has_fallback_cred=True,
        repair_attempt=0,
    )
    assert refused_dec.submission_state is SubmissionState.NOT_SENT
    assert refused_dec.should_repair is False

    # 4. PERF-003: >64KB bootstrap blob to a slow/unreading peer MUST NOT deadlock; honors deadline.
    # Spawn a subprocess that never reads stdin and exits after sleeping 2s; 128KB write must honor 0.5s deadline.
    from mindie_agent.core.api import SpawnSpec, spawn_owned

    slow_proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-c", "import time; time.sleep(2.0)"),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            kill_tree=True,
        )
    )
    assert slow_proc.stdin is not None and slow_proc.stdout is not None
    t0 = time.monotonic()
    conn = ssh_pool.RpcConnection(
        pool_key=("127.0.0.1", 22, "root", "h", None),
        stdin=slow_proc.stdin,
        stdout=slow_proc.stdout,
        stderr=slow_proc.stderr,
        process=slow_proc,
        bootstrap_blob=b"X" * (128 * 1024),
    )
    try:
        with pytest.raises((TimeoutError, Exception)):
            conn.wait_ready(Deadline.from_timeout(0.4))
    finally:
        conn.close()
    assert (time.monotonic() - t0) < 1.5, "Large bootstrap stdin write deadlocked past deadline!"

    # 5. PERF-015: RpcConnectionPool._cond MUST NOT be held during conn.close().
    lock_held_during_close: list[bool] = []
    pool = ssh_pool.RpcConnectionPool(idle_ttl_s=0.01)

    class _ProbeConn:
        def __init__(self) -> None:
            self.is_alive = True
            self.in_flight_count = 0
            self.last_used_mono = 0.0
            self.use_order = 1

        def close(self) -> None:
            # Try acquiring pool._cond from a helper thread: if held by caller, acquire(blocking=False) fails!
            acquired: list[bool] = []

            def _try() -> None:
                ok = pool._cond.acquire(blocking=False)
                if ok:
                    pool._cond.release()
                acquired.append(ok)

            th = threading.Thread(target=_try)
            th.start()
            th.join(timeout=1.0)
            lock_held_during_close.append(not acquired[0])

    probe_conn = _ProbeConn()
    key = good_spec.pool_key("default")
    pool._conns[key] = probe_conn  # type: ignore[assignment]
    pool.evict_target(good_spec, auth_identity_hash="default")
    assert lock_held_during_close == [False], "Pool _cond was still held during conn.close()!"

    # 6. PERF-016: ContainerIdCache.resolve_pinned_id singleflight collapses 6 concurrent calls into 1.
    cache = ssh_pool.ContainerIdCache()
    ctr_target = TargetSpec(
        host="192.0.2.9",
        port=22,
        user="root",
        container_mode=ContainerMode.DOCKER_EXEC,
        container_name="dev-ctr",
    )
    inspect_calls = 0
    inspect_lock = threading.Lock()
    valid_cid = "a" * 64

    def _slow_inspect(_t: TargetSpec) -> tuple[str, bool]:
        nonlocal inspect_calls
        with inspect_lock:
            inspect_calls += 1
        time.sleep(0.08)
        return (valid_cid, True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(cache.resolve_pinned_id, ctr_target, "h1", _slow_inspect) for _ in range(6)]
        results = [f.result(timeout=5.0) for f in futs]
    assert results == [valid_cid] * 6
    assert inspect_calls == 1, f"Expected singleflight=1 inspect call, got {inspect_calls}"

    # PERF-009: remote/__init__.py uses PEP 562 lazy __getattr__ (does not eagerly load ssh_pool).
    proc = run_owned(
        ProcessSpec(
            argv=(
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys, mindie_agent.remote; "
                    "assert 'mindie_agent.remote.ssh_pool' not in sys.modules; "
                    "assert 'mindie_agent.remote.rpc_worker' not in sys.modules"
                ),
            ),
            deadline=Deadline.from_timeout(10.0),
            cwd=REPO_ROOT,
            env_unset=("PYTHONPATH",),
        )
    )
    assert proc.exit_code == 0, f"remote/__init__.py eagerly imported heavy modules:\n{proc.stderr!r}"


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX executable fixtures")
def test_rpc_worker_reports_real_rg_failure_and_bounded_stderr(tmp_path, monkeypatch, local_worker_pool):
    from mindie_agent.remote.api import TargetSpec

    pool, _, workspace = local_worker_pool
    rg = tmp_path / "rg"
    rg.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "assert '--no-messages' not in sys.argv\n"
        "sys.stderr.write('rg: Permission denied\\n' * 8192)\n"
        "raise SystemExit(2)\n",
        encoding="utf-8",
    )
    rg.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    (workspace / "search.txt").write_text("visible\n", encoding="utf-8")
    response = pool.call_builtin(
        TargetSpec("build.example", 22, "tester"), "grep",
        {"path": str(workspace), "pattern": "visible"}, deadline=Deadline.from_timeout(5.0),
    )
    assert response.ok, response.error_message
    doc = response.result
    assert doc["incomplete"] is True
    assert doc["rg_exit_code"] == 2
    assert "Permission denied" in doc["stderr"]
    assert len(doc["stderr"].encode()) <= 16_384
    assert doc["stderr_truncated"] is True


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX subreaper")
def test_subreaper_sqlite_release_respects_lock_budget(tmp_path):
    from contextlib import closing

    from mindie_agent.coord import host_queue_remote
    from mindie_agent.coord.host_queue_client import load_host_queue_payload
    from mindie_agent.core.sqlite import SqlitePolicy, open_database
    from mindie_agent.remote.subreaper_daemon import SubreaperDaemon

    db = tmp_path / "queue" / "queue.sqlite3"
    req = {"protocol_version": 2, "host_state_dir": str(db.parent), "db_path": str(db)}
    journal_settings = []

    # The size limit is connection-local. Read it before HostQueue closes its connection.
    def observe_queue_connection(frame, event, conn):
        if event == "return" and frame.f_code is open_database.__code__ and conn is not None:
            journal_settings.append((
                conn.execute("PRAGMA journal_mode").fetchone(),
                conn.execute("PRAGMA journal_size_limit").fetchone(),
            ))

    previous = sys.getprofile()
    try:
        sys.setprofile(observe_queue_connection)
        acquired = host_queue_remote.handle_request(
            {**req, "action": "submit-acquire", "lease_id": "lease-locked", "mode": "compile", "compile_slots": 1},
            listening_ports=[],
            compile_budget_override={"memory_limit_mb": 8192, "cpu_quota_cores": 4.0, "total_workers": 4, "jobs_per_slot": 1},
        )
    finally:
        sys.setprofile(previous)
    assert journal_settings == [(("wal",), (16 * 1024 * 1024,))]
    lease = acquired["lease"]
    assert lease["state"] == "active"
    daemon = SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    hook = {
        "lease_id": lease["lease_id"], "fence_token": lease["fence_token"],
        "coordination_epoch": acquired["coordination_epoch"], "db_path": str(db),
    }
    hq_bin = tmp_path / "hq_bin.py"
    hq_bin.write_bytes(load_host_queue_payload().source_bytes)
    hq_bin.chmod(0o700)
    try:
        assert daemon._run_hostqueue_release_hook(hook, effective_quiet=True, timeout_s=0.05) == (
            "error", "host_queue_script_missing",
        )
        hook_with_script = {**hook, "host_queue_script": str(hq_bin), "host_state_dir": str(db.parent)}
        with closing(open_database(db, policy=SqlitePolicy(create=False))) as writer:
            writer.execute("BEGIN IMMEDIATE")
            started = time.monotonic()
            status, detail = daemon._run_hostqueue_release_hook(hook_with_script, effective_quiet=True, timeout_s=0.2)
            assert status == "error" and detail
            assert time.monotonic() - started < 2.0

        active = host_queue_remote.handle_request({**req, "action": "status", "lease_id": lease["lease_id"]})
        (observed,) = active["leases"]
        assert {field: observed[field] for field in lease} == lease
        assert daemon._run_hostqueue_release_hook(hook_with_script, effective_quiet=True, timeout_s=5.0)[0] == "ok"
        released = host_queue_remote.handle_request({**req, "action": "status", "lease_id": lease["lease_id"]})
        assert released["leases"][0]["state"] == "released"
        stale_binding = {**hook_with_script, "fence_token": lease["fence_token"] + 1}
        status, detail = daemon._run_hostqueue_release_hook(stale_binding, effective_quiet=True, timeout_s=5.0)
        assert status == "error" and detail
        missing_binding = {**hook_with_script, "lease_id": "missing"}
        status, detail = daemon._run_hostqueue_release_hook(missing_binding, effective_quiet=True, timeout_s=5.0)
        assert status == "error" and detail

        # Exercise readback using the shipped helper's durable queue row.
        mismatch_helper = tmp_path / "release-rejected.py"
        mismatch_helper.write_text(
            "import io, json, runpy, sys\n"
            "request = sys.stdin.read()\n"
            "if json.loads(request)['action'] == 'release':\n"
            "    print(json.dumps({'ok': False, 'error_code': 'fence_mismatch'}))\n"
            "    raise SystemExit(1)\n"
            "sys.stdin = io.TextIOWrapper(io.BytesIO(request.encode()))\n"
            f"runpy.run_path({str(hq_bin)!r}, run_name='__main__')\n",
            encoding="utf-8",
        )
        retry_hook = {**hook_with_script, "host_queue_script": str(mismatch_helper)}
        status, detail = daemon._run_hostqueue_release_hook(retry_hook, effective_quiet=True, timeout_s=5.0)
        assert status == "already_released"
        assert json.loads(detail)["leases"][0]["fence_token"] == lease["fence_token"]
        retry_stale = {**retry_hook, "fence_token": stale_binding["fence_token"]}
        status, detail = daemon._run_hostqueue_release_hook(retry_stale, effective_quiet=True, timeout_s=5.0)
        assert status == "error" and detail.startswith("stale_release_ownership:fence_mismatch:")
    finally:
        daemon._sel.close()


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX filenames, symlinks, and RPC pipes")
def test_bug63_artifact_pull_blocks_zip_slip_backslashes_drives_and_symlinks(
    tmp_path: Path, local_worker_pool,
) -> None:
    """BUG-63: artifact pulls reject unsafe destination paths before fetching or writing data."""
    import hashlib
    from contextlib import contextmanager

    from mindie_agent.remote import artifact_stream as art
    from mindie_agent.remote.api import PathPolicyError, TargetSpec

    dest = tmp_path / "dest_box"
    dest.mkdir()
    outside = tmp_path / "outside_box"
    outside.mkdir()
    outside_target = outside / "victim.txt"
    outside_target.write_text("untouched", encoding="utf-8")

    # Symlink parent and symlink leaf inside dest_box pointing outside.
    sym_parent = dest / "sub_link"
    sym_parent.symlink_to(outside, target_is_directory=True)
    sym_leaf = dest / "leaf_link.txt"
    sym_leaf.symlink_to(outside_target)

    # 1. Direct _resolve_safe_pull_dest matrix: all exploit vectors rejected, ..hidden accepted.
    unsafe_paths = (
        "a\\..\\..\\escaped_bs.txt",
        "C:\\Users\\testuser\\escaped_abs.txt",
        "C:/Users/testuser/escaped_abs.txt",
        "sub/C:evil.txt",
        "/etc/passwd",
        "../outside_box/escape.txt",
        "sub/../../outside_box/escape.txt",
        "sub\x00evil.txt",
        "sub_link/escaped_sym.txt",
        "leaf_link.txt",
    )
    for bad in unsafe_paths:
        with pytest.raises(PathPolicyError) as err:
            art._resolve_safe_pull_dest(dest, bad)
        assert err.value.code == "artifact_unsafe_rel_path", f"bad code for {bad!r}: {err.value.code}"

    # Single-file pull '.' refuses symlink destination itself.
    with pytest.raises(PathPolicyError) as err:
        art._resolve_safe_pull_dest(sym_leaf, ".")
    assert err.value.code == "artifact_unsafe_rel_path"

    # Legitimate filenames starting with '..' (not '..' segment) are allowed.
    assert art._resolve_safe_pull_dest(dest, "..hidden") == dest / "..hidden"
    assert art._resolve_safe_pull_dest(dest, "sub/..env") == dest / "sub" / "..env"

    # The real worker can list these POSIX names, but the client must reject them before a read RPC.
    pool, _, remote = local_worker_pool
    target = TargetSpec(host="192.0.2.63", user="ops", port=22, root=str(remote))
    conn = pool.acquire(target, deadline=Deadline.from_timeout(10))
    for index, bad in enumerate((r"a\..\..\escaped_bs.txt", r"C:\outside\evil.txt", "sub_link/escaped_sym.txt")):
        source = remote / f"case-{index}"
        candidate = source / bad
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(b"untrusted artifact")
        next_request = conn._next_req_id
        with pytest.raises(PathPolicyError) as err:
            art.artifact_pull(target, str(source), dest, overwrite=True, pool=pool)
        assert err.value.code == "artifact_unsafe_rel_path"
        assert conn._next_req_id == next_request + 1  # Only the manifest request was sent.

    @contextmanager
    def stream_with_wire(wire: bytes):
        request_fd, client_write_fd = os.pipe()
        client_read_fd, reply_fd = os.pipe()
        with (
            os.fdopen(request_fd, "rb") as requests,
            os.fdopen(client_write_fd, "wb") as client_in,
            os.fdopen(client_read_fd, "rb") as client_out,
        ):
            with os.fdopen(reply_fd, "wb") as reply:
                reply.write(wire)
            with art.ArtifactStream(stdin=client_in, stdout=client_out) as stream:
                yield stream, requests

    with stream_with_wire(b"") as (stream, requests):
        with pytest.raises(PathPolicyError) as err:
            stream.pull_files(str(remote), ["sub_link/escaped_sym.txt"], dest, overwrite=True)
        assert err.value.code == "artifact_unsafe_rel_path"
        os.set_blocking(requests.fileno(), False)
        with pytest.raises(BlockingIOError):
            os.read(requests.fileno(), 4096)

    # A safe get request can still receive an unsafe file header over the reply pipe.
    for bad in (r"a\..\..\escaped_bs.txt", "sub_link/escaped_sym.txt"):
        header = {"op": "file", "rel_path": bad, "size": 7, "mode": 0o644}
        wire = json.dumps(header).encode() + b"\n" + b"payload"
        with stream_with_wire(wire) as (stream, requests):
            with pytest.raises(PathPolicyError) as err:
                stream.pull_files(str(remote), ["safe.txt"], dest, overwrite=True)
            assert err.value.code == "artifact_unsafe_rel_path"
            assert json.loads(requests.readline())["entries"] == ["safe.txt"]

    good_data = b"hidden-ok"
    good_wire = (
        json.dumps({"op": "file", "rel_path": "..hidden", "size": len(good_data), "mode": 0o644}).encode()
        + b"\n" + good_data
        + json.dumps({
            "op": "file_end", "rel_path": "..hidden", "sha256": hashlib.sha256(good_data).hexdigest(),
            "bytes": len(good_data),
        }).encode()
        + b"\n" + json.dumps({"op": "get_done", "ok": True, "count": 1}).encode() + b"\n"
    )
    with stream_with_wire(good_wire) as (stream, _):
        result = stream.pull_files(str(remote), ["..hidden"], dest, overwrite=True)
    assert result.files_transferred == 1
    assert (dest / "..hidden").read_bytes() == good_data
    assert not (outside / "escaped_sym.txt").exists()
    assert not (tmp_path / "escaped_bs.txt").exists()
    assert outside_target.read_text(encoding="utf-8") == "untouched"


@pytest.mark.tier1
def test_bug85_apply_patch_local_blocks_directory_symlink_escapes(tmp_path: Path) -> None:
    """BUG-85: `apply_patch_local(..., root=workspace)` blocks directory-symlink & dangling-symlink root escapes across add/update/delete/move."""
    from mindie_agent.remote.api import PathPolicyError
    from mindie_agent.remote.ops_patch import _validate_local_patch_path, apply_patch_local

    ws = tmp_path / "workspace"
    outside = tmp_path / "outside_dir"
    locks = tmp_path / "locks"
    ws.mkdir()
    outside.mkdir()
    outside_secret = outside / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET\n", encoding="utf-8")
    (ws / "legit.txt").write_text("stay-in-root\n", encoding="utf-8")
    (ws / "real_sub").mkdir()
    (ws / "real_sub" / "ok.txt").write_text("before\n", encoding="utf-8")

    os.symlink(outside, ws / "evil_dir", target_is_directory=True)
    os.symlink(tmp_path / "nonexistent_outside", ws / "dangling_dir", target_is_directory=True)
    os.symlink(outside_secret, ws / "leaf_link.txt")
    os.symlink(ws / "real_sub", ws / "in_root_link", target_is_directory=True)

    # 1. Direct validator rejects escaping directory symlink and dangling escaping symlink.
    for bad in ("evil_dir/outside_secret.txt", "evil_dir/new_sub/escape.txt", "dangling_dir/x.txt"):
        with pytest.raises(PathPolicyError) as err:
            _validate_local_patch_path(bad, root=str(ws), cwd=str(ws))
        assert err.value.code == "path_outside_root"

    # 2. Update through escaping directory symlink is rejected and leaves outside secret intact.
    update_escape = (
        "*** Begin Patch\n"
        "*** Update File: evil_dir/outside_secret.txt\n"
        "@@\n"
        "-TOP_SECRET\n"
        "+PWNED_DIR_SYM\n"
        "*** End Patch\n"
    )
    with pytest.raises(PathPolicyError) as err:
        apply_patch_local(update_escape, root=str(ws), cwd=str(ws), lock_dir=locks)
    assert err.value.code == "path_outside_root"
    assert outside_secret.read_text(encoding="utf-8") == "TOP_SECRET\n"

    # 3. Add through escaping directory symlink (both direct and nested nonexistent subdir) is rejected.
    for target in ("evil_dir/new_escape.txt", "evil_dir/deep_new/new_escape.txt", "dangling_dir/new.txt"):
        add_escape = (
            "*** Begin Patch\n"
            f"*** Add File: {target}\n"
            "+escaped\n"
            "*** End Patch\n"
        )
        with pytest.raises(PathPolicyError) as err:
            apply_patch_local(add_escape, root=str(ws), cwd=str(ws), lock_dir=locks)
        assert err.value.code == "path_outside_root"
    assert not (outside / "new_escape.txt").exists()
    assert not (outside / "deep_new").exists()

    # 4. Delete through escaping directory symlink is rejected and preserves outside file.
    del_escape = (
        "*** Begin Patch\n"
        "*** Delete File: evil_dir/outside_secret.txt\n"
        "*** End Patch\n"
    )
    with pytest.raises(PathPolicyError) as err:
        apply_patch_local(del_escape, root=str(ws), cwd=str(ws), lock_dir=locks)
    assert err.value.code == "path_outside_root"
    assert outside_secret.exists()

    # 5. Move into escaping directory symlink is rejected and preserves legit source.
    move_escape = (
        "*** Begin Patch\n"
        "*** Update File: legit.txt\n"
        "*** Move to: evil_dir/stolen.txt\n"
        "@@\n"
        "-stay-in-root\n"
        "+stolen\n"
        "*** End Patch\n"
    )
    with pytest.raises(PathPolicyError) as err:
        apply_patch_local(move_escape, root=str(ws), cwd=str(ws), lock_dir=locks)
    assert err.value.code == "path_outside_root"
    assert (ws / "legit.txt").read_text(encoding="utf-8") == "stay-in-root\n"
    assert not (outside / "stolen.txt").exists()

    # 6. Leaf symlink remains blocked with refuse_overwrite_symlink.
    leaf_patch = (
        "*** Begin Patch\n"
        "*** Update File: leaf_link.txt\n"
        "@@\n"
        "-TOP_SECRET\n"
        "+PWNED_LEAF\n"
        "*** End Patch\n"
    )
    with pytest.raises(PathPolicyError) as err:
        apply_patch_local(leaf_patch, root=str(ws), cwd=str(ws), lock_dir=locks)
    assert err.value.code == "refuse_overwrite_symlink"
    assert outside_secret.read_text(encoding="utf-8") == "TOP_SECRET\n"

    # 7. Valid in-root directory symlink stays allowed (parity with remote rpc_worker).
    ok_patch = (
        "*** Begin Patch\n"
        "*** Update File: in_root_link/ok.txt\n"
        "@@\n"
        "-before\n"
        "+after\n"
        "*** End Patch\n"
    )
    res = apply_patch_local(ok_patch, root=str(ws), cwd=str(ws), lock_dir=locks)
    assert res["files_changed"][0]["action"] == "update"
    assert (ws / "real_sub" / "ok.txt").read_text(encoding="utf-8") == "after\n"
