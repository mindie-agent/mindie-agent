# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C TRUE-RED regressions for Day-0 host onboarding, schema descent, container bind, and multi-user leases."""

from __future__ import annotations

import getpass
import io
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.cli import CoordCliDeps, build_coord_parser
from mindie_agent.coord.cli import main as coord_main
from mindie_agent.coord.container_provision import ContainerProvisionError, bind_container
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    SshHostQueueTransport,
)
from mindie_agent.coord.machines import load_machines, machine_from_dict, upsert_machine
from mindie_agent.core.api import CancellationToken, Deadline, ProcessSpec, run_owned
from mindie_agent.offload.router import machines_to_candidates
from mindie_agent.remote.target import clear_caches

_FAKE_CID_64 = "b" * 64
_A2_NPU_SMI = (
    "+------------------------------------------------------------------------------------------------+\n"
    "| npu-smi 24.1.rc2                 Version: 24.1.rc2                                             |\n"
    "+---------------------------+---------------+----------------------------------------------------+\n"
    "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
    "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
    "+===========================+===============+====================================================+\n"
    "| 0     910B4               | OK            | 70.0        38                0    / 0             |\n"
    "| 0                         | 0000:C1:00.0  | 0           1000 / 15000      512  / 65536         |\n"
    "+===========================+===============+====================================================+\n"
)


def _run(argv: list[str], deps: CoordCliDeps) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    d = CoordCliDeps(
        config_home=deps.config_home,
        data_home=deps.data_home,
        machines_path=deps.machines_path,
        probe_runner=deps.probe_runner,
        command_runner=deps.command_runner,
        host_queue_client=deps.host_queue_client,
        subreaper_bridge=deps.subreaper_bridge,
        auth_setup_fn=deps.auth_setup_fn,
        stdout=out,
        stderr=err,
        stdin=deps.stdin,
    )
    rc = coord_main(argv, deps=d)
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.tier1
@pytest.mark.parametrize("override", [None, 2.5])
def test_host_add_probe_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: float | None) -> None:
    from mindie_agent.coord import cli
    from mindie_agent.coord.fleet_probe import probe_hosts

    observed: list[float] = []

    def probe(*args, timeout_s, **kwargs):
        observed.append(timeout_s)
        return probe_hosts(*args, timeout_s=timeout_s, **kwargs)

    monkeypatch.setattr(cli, "probe_hosts", probe)
    kwargs = [] if override is None else ["--timeout", str(override)]
    rc, out, _ = _run(
        ["host", "add", "probe-target", "--host", "203.0.113.3", "--json", *kwargs],
        CoordCliDeps(
            config_home=tmp_path / "cfg", data_home=tmp_path / "data",
            machines_path=tmp_path / "machines.json", probe_runner=lambda *_args: (1, "", "synthetic unreachable"),
        ),
    )
    assert rc == 0, out
    assert observed == [10.0 if override is None else override]


@pytest.mark.tier1
def test_host_add_ssh_config_import_default_user_auto_default_and_1rtt_probe(
    tmp_path: Path,
) -> None:
    """P0-5/P1-7: host add imports ~/.ssh/config, defaults user, promotes 1st host, probes hardware."""
    clear_caches()
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    key_with_space = tmp_path / "team keys" / "bastion_id"
    key_with_space.parent.mkdir(parents=True)
    key_with_space.write_text("KEY\n", encoding="utf-8")
    (ssh_dir / "config").write_text(
        f'Host ascend-bastion\n'
        f'  HostName 192.0.2.30\n'
        f'  User opsuser\n'
        f'  Port 2222\n'
        f'  ProxyJump jump-1.example\n'
        f'  IdentityFile "{key_with_space}"\n',
        encoding="utf-8",
    )

    mpath = tmp_path / "machines.json"
    probe_calls: list[str] = []

    def _probe_runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        probe_calls.append(machine.alias)
        return (
            0,
            "===NPU_SMI===\n"
            + _A2_NPU_SMI
            + "===NPU_SMI_RC===0\n"
            + "===SYS===\n96\n0.20 0.15 0.10 1/200 123\n"
            + "MemTotal: 536870912 kB\nMemAvailable: 400000000 kB\nOS_FAMILY=Linux\n",
            "",
        )

    deps = CoordCliDeps(
        config_home=tmp_path / "cfg",
        data_home=tmp_path / "data",
        machines_path=mpath,
        probe_runner=_probe_runner,
    )

    # 1. `host add ascend-bastion` without `--host` imports from ~/.ssh/config, preserves alias,
    #    auto-promotes to default_alias, and runs 1-RTT hardware probe!
    rc, out, _ = _run(["host", "add", "ascend-bastion", "--json"], deps)
    assert rc == 0, out
    doc = json.loads(out)
    assert doc["default"] is True
    assert doc["machine"]["ssh_host"] == "ascend-bastion"
    assert doc["machine"]["ssh_user"] == "opsuser"
    assert doc["machine"]["ssh_port"] == 2222
    assert doc["machine"]["identity_file"] == str(key_with_space)
    assert probe_calls == ["ascend-bastion"]
    assert doc["machine"]["hardware"]["cpu_cores"] == 96
    assert doc["machine"]["hardware"]["memory_total_mb"] == 524288
    assert doc["machine"]["machine_type"] == "A2"
    assert doc["probe"]["reachable"] is True
    assert doc["probe"]["os_family"] == "linux"

    # Verify offload candidate extraction immediately sees the probed host!
    reg = load_machines(path=mpath)
    cands = machines_to_candidates(reg)
    assert len(cands) == 1
    assert cands[0].host_id == "ascend-bastion"
    assert cands[0].cpu_cores == 96
    assert cands[0].ram_gib >= 500.0
    assert cands[0].os_family == "linux"

    # 2. Second host without `--user` defaults to local user (NOT hardcoded root!), does NOT steal default,
    #    and `--no-probe` skips probing.
    rc2, out2, _ = _run(
        ["host", "add", "second-box", "--host", "192.0.2.31", "--no-probe", "--json"],
        deps,
    )
    assert rc2 == 0, out2
    doc2 = json.loads(out2)
    assert doc2["default"] is False
    assert doc2["machine"]["ssh_user"] == getpass.getuser()
    assert probe_calls == ["ascend-bastion"]  # --no-probe skipped second-box

    # Verify machines.json default_alias stayed ascend-bastion
    raw_disk = json.loads(mpath.read_text(encoding="utf-8"))
    assert raw_disk["default_alias"] == "ascend-bastion"


@pytest.mark.tier1
def test_host_auth_supports_prompt_password_stdin_and_preserves_identity(tmp_path: Path) -> None:
    """P0-5 / Codex #20: host auth accepts --prompt / --password-stdin and forwards alias + identity_file."""
    mpath = tmp_path / "machines.json"
    key_path = tmp_path / "my folder" / "id_ed25519"
    key_path.parent.mkdir()
    key_path.write_text("KEY\n", encoding="utf-8")

    rec = machine_from_dict(
        "a3-key",
        {
            "ssh_host": "198.51.100.4",
            "ssh_port": 2222,
            "ssh_user": "ascend",
            "identity_file": str(key_path),
        },
    )
    assert rec.identity_file == str(key_path)
    upsert_machine(rec, path=mpath)

    captured: dict[str, Any] = {}

    def _fake_auth(target: str, **kwargs: Any) -> dict[str, Any]:
        captured["target"] = target
        captured["kwargs"] = kwargs
        return {"verified": True}

    deps = CoordCliDeps(
        config_home=tmp_path / "cfg",
        data_home=tmp_path / "data",
        machines_path=mpath,
        auth_setup_fn=_fake_auth,
        stdin=io.StringIO("s3cr3t-pass\n"),
    )
    rc, out, _ = _run(["host", "auth", "a3-key", "--password-stdin", "--json"], deps)
    assert rc == 0, out
    assert captured["target"] == "a3-key"
    assert captured["kwargs"]["password"] == "s3cr3t-pass"
    assert captured["kwargs"]["identity_file"] == str(key_path)
    assert captured["kwargs"]["machines_path"] == mpath


@pytest.mark.tier0
def test_coord_cli_leaf_schema_descent_probe_in_root_and_all_options_have_help(
    tmp_path: Path,
) -> None:
    """coord/cli.py:597 + P2-2: leaf --schema descends cleanly, probe in root parser, all opts have help."""
    deps = CoordCliDeps(config_home=tmp_path / "c", data_home=tmp_path / "d")

    # Top-level --schema includes probe
    rc_root, out_root, _ = _run(["--schema"], deps)
    assert rc_root == 0
    root_schema = json.loads(out_root)
    assert sorted(root_schema["subcommands"]) == ["container", "host", "lease", "probe"]

    # Leaf --schema descends for host/container/lease/probe
    for argv, expected_cmd, expected_flag in (
        (["host", "add", "--schema"], "mindie-agent host add", "--no-probe"),
        (["host", "auth", "--schema"], "mindie-agent host auth", "--password-stdin"),
        (["container", "bind", "--schema"], "mindie-agent container bind", "--python"),
        (["lease", "acquire", "--schema"], "mindie-agent lease acquire", "--count"),
        (["probe", "capacity", "--schema"], "mindie-agent probe capacity", "--min-hbm-mb"),
        (["probe", "--schema"], "mindie-agent probe", "--refresh"),
    ):
        rc, out, _ = _run(argv, deps)
        assert rc == 0, f"{argv}: rc={rc}"
        doc = json.loads(out)
        assert doc["command"] == expected_cmd, f"{argv} returned parent schema: {doc}"
        opt_names = {o["name"] for o in doc["options"]}
        assert expected_flag in opt_names, f"{argv} missing {expected_flag} in {opt_names}"

    # P2-2: Every option across build_coord_parser() has concise non-empty help text
    import argparse

    def _check_help(p: argparse.ArgumentParser, path: str) -> None:
        for action in p._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            if isinstance(action, argparse._SubParsersAction):
                for name, sp in action.choices.items():
                    _check_help(sp, f"{path} {name}")
                continue
            assert action.help and action.help.strip(), (
                f"Missing help= text on {path} -> {action.option_strings or action.dest}"
            )

    _check_help(build_coord_parser(), "mindie-agent")


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Container bind probes require POSIX shells")
@pytest.mark.parametrize(
    ("container", "python_path", "expected_error"),
    [
        ("broken-ctr", None, "container_exec_failed"),
        ("no-py-ctr", "/opt/missing python/python3", "container_python_not_found"),
        ("good-ctr", None, None),
    ],
)
def test_container_bind_probes_exec_and_python_before_persisting(
    tmp_path: Path, container: str, python_path: str | None, expected_error: str | None,
) -> None:
    mpath = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a3-bind", ssh_host="192.0.2.10", machine_type="A3"), path=mpath)
    original = mpath.read_bytes()
    python = tmp_path / "python3"
    python.symlink_to(sys.executable)
    (tmp_path / "sh").symlink_to("/bin/sh")
    fake_docker = """\
docker() {
    [ "$#" -ge 2 ] || return 97
    printf '%s\\n' "$@" >> docker.argv
    case "$1" in
        inspect)
            [ "$#" -eq 4 ] && [ "$2" = --format ] && [ "$4" = "$TEST_CONTAINER" ] || return 97
            printf '%s|true|quay.io/ascend/vllm-ascend:v0.9-a3|true|docker_exec|A3|ops\\n' "$TEST_CID"
            ;;
        exec)
            [ "$2" = "$TEST_CONTAINER" ] || return 97
            shift 2
            if [ "$*" = true ]; then
                [ "$TEST_CONTAINER" != broken-ctr ]
            elif [ "$TEST_CONTAINER" = no-py-ctr ]; then
                [ "$#" -eq 3 ] && [ "$1" = "$TEST_MISSING_PYTHON" ] && [ "$2" = -c ] || return 97
                return 127
            else
                [ "$#" -eq 3 ] && [ "$1" = sh ] && [ "$2" = -c ] || return 97
                "$@"
            fi
            ;;
        *) return 97 ;;
    esac
}
"""

    def runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        assert machine.alias == "a3-bind"
        for shell in ("sh", "bash"):
            shell_path = shutil.which(shell)
            assert shell_path is not None, f"{shell} is required to validate container bind probes"
            syntax = run_owned(ProcessSpec(
                argv=(shell_path, "-n"),
                stdin_bytes=script.encode("utf-8"),
                deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0),
                cancel_token=cancel_token,
            ))
            assert syntax.exit_code == 0, (shell, syntax.stderr.decode())
        result = run_owned(ProcessSpec(
            argv=("/bin/sh", "-s"),
            cwd=tmp_path,
            stdin_bytes=(fake_docker + script).encode("utf-8"),
            env_overrides=(
                ("PATH", str(tmp_path)),
                ("TEST_CID", _FAKE_CID_64),
                ("TEST_CONTAINER", container),
                ("TEST_MISSING_PYTHON", python_path or ""),
            ),
            deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=0),
            cancel_token=cancel_token,
        ))
        assert result.exit_code is not None and not result.timed_out, result
        return result.exit_code, result.stdout.decode(), result.stderr.decode()

    if expected_error is not None:
        with pytest.raises(ContainerProvisionError) as exc:
            bind_container("a3-bind", container, python_path=python_path, runner=runner, machines_path=mpath)
        assert exc.value.error_code == expected_error
        if python_path is not None:
            assert python_path in str(exc.value)
        assert mpath.read_bytes() == original
    else:
        receipt = bind_container("a3-bind", container, runner=runner, machines_path=mpath)
        assert receipt.python_path == str(python)
        saved = load_machines(path=mpath).get("a3-bind")
        assert saved is not None and saved.container is not None
        assert saved.container.python == str(python) and saved.container.container_id == _FAKE_CID_64

    argv = (tmp_path / "docker.argv").read_text(encoding="utf-8").splitlines()
    assert argv[:2] == ["inspect", "--format"]
    assert argv[3:7] == [container, "exec", container, "true"]
    if expected_error == "container_exec_failed":
        assert len(argv) == 7
    elif python_path is not None:
        assert argv[7:11] == ["exec", container, python_path, "-c"]
        assert len(argv) == 12
    else:
        assert argv[7:11] == ["exec", container, "sh", "-c"]
        assert len(argv) == 12


@pytest.mark.tier1
def test_host_queue_cold_upload_initializes_shared_dir_and_surfaces_permission_error(
    tmp_path: Path,
) -> None:
    """Codex #22: cold upload sets shared dir perms before writing scripts & surfaces PermissionError."""
    # 1. Verify ensure_non_sticky_state_dir fixes pre-existing 0755 state_dir/scripts created under umask 022
    state_dir = tmp_path / "hq_shared" / "v2"
    scripts_dir = state_dir / "scripts"
    old_umask = os.umask(0o022)
    try:
        scripts_dir.mkdir(parents=True, mode=0o755)
        os.chmod(state_dir, 0o755)
        os.chmod(scripts_dir, 0o755)
    finally:
        os.umask(old_umask)

    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("2\n", encoding="utf-8")
    hqr.ensure_non_sticky_state_dir(
        str(state_dir),
        protected_regular_path=str(prot_file),
        strip_sticky=True,
    )
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o777
    assert stat.S_IMODE(scripts_dir.stat().st_mode) == 0o777

    # 2. Verify SshHostQueueTransport cold upload bootstrap initializes shared dir perms BEFORE mkstemp
    #    and converts PermissionError stderr into `permission_denied` (not `host_queue_empty_response`)!
    captured_cmds: list[str] = []

    class _MockSshTransport(SshHostQueueTransport):
        def _run_ssh(
            self,
            machine: MachineRecord,
            remote_cmd: str,
            stdin_bytes: bytes,
            timeout_s: float,
        ) -> tuple[int, str, str, bool]:
            captured_cmds.append(remote_cmd)
            if len(captured_cmds) == 1:
                return (42, "", "", False)  # Cache miss -> trigger cold upload
            return (1, "", "PermissionError: [Errno 13] Permission denied: '/var/tmp/mindie-coord/v2/scripts'\n", False)

    mpath = tmp_path / "machines.json"
    rec = MachineRecord(alias="shared-a3", ssh_host="198.51.100.10", machine_type="A3")
    upsert_machine(rec, path=mpath)
    transport = _MockSshTransport()
    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir="/var/tmp/mindie-coord/v2",
        shared_group="ascend-dev",
    )
    with pytest.raises(HostQueueError) as exc_perm:
        client.status("shared-a3")
    assert exc_perm.value.error_code == "permission_denied"
    assert len(captured_cmds) == 2
    assert "umask" in captured_cmds[1] and ("0o2770" in captured_cmds[1] or "1528" in captured_cmds[1])
    assert "chmod" in captured_cmds[1]


@pytest.mark.tier1
def test_rt_live_007_cann_version_skips_comment_and_probe_persists_hardware(tmp_path: Path) -> None:
    """RT-LIVE-007: probe skips `# version: 1.0` comment in version.cfg & persists hardware/machine_type/soc_name."""
    from mindie_agent.coord.fleet_probe import parse_fleet_probe_output, probe_hosts

    live_a2_output = (
        "===NPU_SMI===\n"
        "+------------------------------------------------------------------------------------------------+\n"
        "| npu-smi 24.1.0                   Version: 24.1.0                                               |\n"
        "+---------------------------+---------------+----------------------------------------------------+\n"
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
        "+===========================+===============+====================================================+\n"
        "| 0     910B4               | OK            | 75.2        38                0    / 0             |\n"
        "| 0                         | 0000:C1:00.0  | 0           0    / 0          128  / 32768         |\n"
        "+===========================+===============+====================================================+\n"
        "| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |\n"
        "+===========================+===============+====================================================+\n"
        "| No running processes found in NPU 0                                                            |\n"
        "+===========================+===============+====================================================+\n"
        "===NPU_SMI_RC===0\n"
        "===DOCKER_PS===\n"
        "===PROC_NPU===\n"
        "===SYS===\n"
        "192\n"
        "0.42 0.35 0.28 1/900 12345\n"
        "MemTotal: 1585446912\n"
        "MemAvailable: 1400000000\n"
        "OS_FAMILY=Linux\n"
        "===DF===\n"
        "===TOP_CPU===\n"
        "===CANN_INFO===\n"
        "# version: 1.0\n"
        "runtime_running_version=[8.2.0.0.201:8.2.RC1]\n"
        "compiler_running_version=[8.2.0.0.201:8.2.RC1]\n"
        "DRIVER_READY=1\n"
        "===NPU_TOPO===\n"
    )
    mpath = tmp_path / "machines.json"
    rec = MachineRecord(alias="ascend-a2-live", ssh_host="203.0.113.40", ssh_user="root", machine_type="unknown")
    upsert_machine(rec, path=mpath)

    parsed = parse_fleet_probe_output(rec, live_a2_output)
    assert parsed.cann_version == "8.2.RC1", f"Must skip '# version: 1.0' comment, got {parsed.cann_version!r}"
    assert parsed.hardware is not None
    assert parsed.hardware.machine_type == "A2"
    assert "910B4" in parsed.hardware.soc_name
    assert parsed.hardware.cpu_cores == 192
    assert parsed.hardware.memory_total_mb == 1585446912 // 1024

    def _runner(
        machine: MachineRecord, script: str, timeout_s: float, cancel_token: CancellationToken
    ) -> tuple[int, str, str]:
        return (0, live_a2_output, "")

    reg = load_machines(path=mpath)
    probe_hosts(["ascend-a2-live"], registry=reg, runner=_runner, refresh=True, cache_path=tmp_path / "pc.json")

    persisted = load_machines(path=mpath).get("ascend-a2-live")
    assert persisted is not None
    assert persisted.cann_version == "8.2.RC1"
    assert persisted.machine_type == "A2"
    assert "910B4" in persisted.soc_name
    assert persisted.hardware is not None
    assert persisted.hardware.cpu_cores == 192
    assert persisted.hardware.memory_total_mb == 1585446912 // 1024
    assert dict(persisted.extra_fields).get("os_family") == "linux"
    assert "os:linux" in persisted.tags


@pytest.mark.tier1
def test_rt_live_008_host_add_proxy_jump_and_hq_sqlite_permissions(tmp_path: Path) -> None:
    """RT-LIVE-008 + HostQueue SQLite perms: --proxy-jump emits -J and queue.sqlite3 is 0666 shared."""
    from mindie_agent.coord import host_queue_remote as hqr
    from mindie_agent.remote.ssh_pool import resolve_ssh_command_for_machine

    mpath = tmp_path / "machines.json"
    deps = CoordCliDeps(config_home=tmp_path / "cfg", data_home=tmp_path / "data", machines_path=mpath)
    rc, out, _ = _run(
        [
            "host",
            "add",
            "jump-a2",
            "--host",
            "203.0.113.10",
            "--user",
            "ascend",
            "--proxy-jump",
            "ops@bastion.example",
            "--no-probe",
            "--json",
        ],
        deps,
    )
    assert rc == 0, out
    rec = load_machines(path=mpath).get("jump-a2")
    assert rec is not None
    assert dict(rec.extra_fields).get("proxy_jump") == "ops@bastion.example"
    argv = resolve_ssh_command_for_machine(rec, "uname -a", ssh_bin="/usr/bin/ssh")
    assert "-J" in argv and argv[argv.index("-J") + 1] == "ops@bastion.example"

    # Also verify SQLite queue.sqlite3 created by HostQueue is world-writable (0o666) without shared_group
    hq_dir = tmp_path / "hq_sqlite_perms"
    prot = tmp_path / "prot_reg"
    prot.write_text("2\n", encoding="utf-8")
    old_u = os.umask(0o022)
    try:
        res = hqr.handle_request(
            {
                "action": "housekeep",
                "protocol_version": 2,
                "host_state_dir": str(hq_dir),
            },
            now=1000.0,
            npu_smi_text="",
            listening_ports=[],
            protected_regular_path=str(prot),
        )
    finally:
        os.umask(old_u)
    assert res["ok"] is True
    db_file = hq_dir / "queue.sqlite3"
    assert db_file.is_file()
    assert stat.S_IMODE(db_file.stat().st_mode) == 0o666
