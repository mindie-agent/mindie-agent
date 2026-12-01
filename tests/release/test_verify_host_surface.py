# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline CLI planning, artifact rejection, and remote response checks for verify_host_surface.py."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_host_surface.py"


def _load_verify_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_host_surface", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def verify_mod() -> ModuleType:
    return _load_verify_module()


_VALID_WSL2_DRVFS_JSON: dict[str, Any] = {
    "ok": True,
    "live_wsl_mnt_c": True,
    "exit_code": 10,
    "zero_writes": True,
}

_VALID_PROBE_JSON: dict[str, Any] = {
    "ok": True,
    "command": "probe",
    "snapshot": {
        "hosts": [
            {
                "alias": "ascend-a3-demo",
                "reachable": True,
                "devices": [{"npu_id": 0}],
            }
        ]
    },
}

_VALID_CONTAINER_INSPECT_JSON: dict[str, Any] = {
    "ok": True,
    "command": "container inspect",
    "container": {
        "exists": True,
        "running": True,
        "container_name": "mindie-dev",
        "image": "mindie:test",
        "mode": "docker-exec",
    },
}

_VALID_CHECK_ENV_JSON: dict[str, Any] = {
    "schema": "mindie-env-preflight/1",
    "valid": True,
    "status": "ok",
    "framework": "vllm-ascend",
    "target": "ascend-a3-demo",
    "executed_remotely": True,
    "conflicts": [],
    "warnings": [],
    "stale_hccl_shm": [],
    "deletion_authorized": False,
}


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload) + "\n").encode("utf-8")


class _FakeRunner:
    """Subprocess boundary responses for remote, DrvFS, and deliberately malformed CLI output."""

    def __init__(
        self,
        *,
        mcp_stdout: bytes = b"",
        lease_status_rc: int = 0,
        pollute_host_id: str | None = None,
        drvfs_stdout: bytes | None = None,
        probe_stdout: bytes | None = None,
        container_stdout: bytes | None = None,
        check_env_stdout: bytes | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.mcp_stdout = mcp_stdout
        self.lease_status_rc = lease_status_rc
        self.pollute_host_id = pollute_host_id
        self.drvfs_stdout = (
            drvfs_stdout if drvfs_stdout is not None else _json_bytes(_VALID_WSL2_DRVFS_JSON)
        )
        self.probe_stdout = (
            probe_stdout if probe_stdout is not None else _json_bytes(_VALID_PROBE_JSON)
        )
        self.container_stdout = (
            container_stdout
            if container_stdout is not None
            else _json_bytes(_VALID_CONTAINER_INSPECT_JSON)
        )
        self.check_env_stdout = (
            check_env_stdout
            if check_env_stdout is not None
            else _json_bytes(_VALID_CHECK_ENV_JSON)
        )

    def __call__(
        self,
        argv: list[str],
        *,
        env: dict[str, str],
        input_bytes: bytes | None = None,
        cwd: Path | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[bytes]:
        cmd = [str(x) for x in argv]
        self.calls.append(cmd)

        if "mcp" in cmd and "serve" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.mcp_stdout, b"")

        if "install" in cmd and "--dry-run" in cmd:
            host_id = cmd[cmd.index("--host") + 1]
            if self.pollute_host_id == host_id:
                (Path(env["HOME"]) / "stray.txt").write_text("leaked", encoding="utf-8")
            hooks = 1 if host_id == "codex" else 0
            payload = {
                "schema": "mindie-install-receipt/1",
                "outcome": "succeeded",
                "dry_run": True,
                "plan": {
                    "host_plans": [
                        {
                            "host_id": host_id,
                            "hooks_count": hooks,
                            "mcp_command": [
                                f"{env['MINDIE_DATA_HOME']}/current/mindie_shim.py",
                                "mcp",
                                "serve",
                                "--host",
                                host_id,
                            ],
                        }
                    ]
                },
            }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload).encode("utf-8"), b"")

        if "-c" in cmd:
            code = cmd[cmd.index("-c") + 1]
            if "is_wsl_drvfs" in code or "DrvFSUnsupportedError" in code:
                return subprocess.CompletedProcess(cmd, 0, self.drvfs_stdout, b"")
            return subprocess.CompletedProcess(cmd, 0, b'{"ok": true}\n', b"")

        if "--help" in cmd:
            return subprocess.CompletedProcess(cmd, 0, b"usage: mindie-agent\n", b"")

        if "probe" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.probe_stdout, b"")
        if "container" in cmd and "inspect" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.container_stdout, b"")
        if "check" in cmd and "env" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.check_env_stdout, b"")

        if "lease" in cmd and "acquire" in cmd:
            payload = {
                "ok": True,
                "receipt": {
                    "lease_id": "lease-abc123",
                    "fence_token": 7,
                    "coordination_epoch": "epoch-unit-001",
                },
            }
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload).encode("utf-8"), b"")
        if "lease" in cmd and "status" in cmd:
            return subprocess.CompletedProcess(cmd, self.lease_status_rc, b'{"ok": true}\n', b"")
        if "lease" in cmd and "release" in cmd:
            return subprocess.CompletedProcess(cmd, 0, b'{"ok": true, "state": "released"}\n', b"")

        raise AssertionError(f"Unexpected mocked command: {cmd}")


@pytest.mark.tier0
def test_script_pure_stdlib_and_ci_hygiene() -> None:
    """Verify verify_host_surface.py is pure stdlib, zero raw kill(0), guards Windows, and has zero mock.patch."""
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_PATH))
    stdlib_names = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib_names, f"Non-stdlib import {top!r} forbidden"
                assert top != "unittest", f"Forbidden unittest import {alias.name!r} in verifier script"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib_names, f"Non-stdlib import {top!r} forbidden"
            assert top != "unittest", f"Forbidden unittest import {node.module!r} in verifier script"
    assert "CREATE_NO_WINDOW" in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "kill", "Forbidden os.kill() call found in verify_host_surface.py"
    assert "\r\n" not in source

    # BLOCKER-10b: Zero mock.patch / unittest.mock / from unittest import mock anywhere (including inline -c scripts).
    for forbidden_tok in ("mock.patch", "unittest.mock", "from unittest import mock"):
        assert forbidden_tok not in source, (
            f"Forbidden fake-mock token {forbidden_tok!r} found in verify_host_surface.py"
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "import " in node.value:
            try:
                inline_tree = ast.parse(textwrap.dedent(node.value))
            except SyntaxError:
                continue
            for sub in ast.walk(inline_tree):
                if isinstance(sub, ast.Import):
                    for alias in sub.names:
                        assert alias.name.split(".")[0] != "unittest", (
                            f"Forbidden inline unittest import {alias.name!r} in verify_host_surface.py"
                        )
                elif isinstance(sub, ast.ImportFrom) and sub.module:
                    assert sub.module.split(".")[0] != "unittest", (
                        f"Forbidden inline unittest import {sub.module!r} in verify_host_surface.py"
                    )


@pytest.mark.tier0
def test_cli_arg_parsing_and_invalid_profile(verify_mod: ModuleType) -> None:
    parser = verify_mod.build_arg_parser()
    ns = parser.parse_args(
        [
            "--profile",
            "ascend",
            "--wheel",
            "/tmp/mindie_agent-0.2.0-py3-none-any.whl",
            "--corpora",
            "/tmp/corpora",
            "--remote-host",
            "ascend-a3-a",
            "--dry-run",
            "--json",
            "--keep-temp",
        ]
    )
    assert ns.profile == "ascend"
    assert ns.remote_host == "ascend-a3-a"
    assert ns.dry_run is True
    assert ns.as_json is True
    assert ns.keep_temp is True

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--profile", "solaris", "--wheel", "x.whl"])
    assert exc.value.code == 2


@pytest.mark.tier0
@pytest.mark.parametrize("profile", ("mac", "wsl2", "win11", "ascend"))
def test_all_four_profiles_dry_run_json_schema(
    verify_mod: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    profile: str,
) -> None:
    wheel = tmp_path / "mindie_agent-0.2.0-py3-none-any.whl"
    rc = verify_mod.main(
        ["--profile", profile, "--wheel", str(wheel), "--dry-run", "--json"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["schema"] == "mindie-host-surface-verify/1"
    assert report["ok"] is True
    assert report["profile"] == profile
    assert report["dry_run"] is True
    assert report["temp_dir"] is None
    assert report["temp_cleaned"] is True
    assert report["hosts"] == list(verify_mod.PROFILE_HOSTS[profile])
    assert report["summary"]["failed"] == 0
    assert report["summary"]["dry_run"] == report["summary"]["total"]
    checks = {c["name"]: c for c in report["checks"]}
    assert checks["wheel_install"]["details"]["wheel_exists"] is False
    assert checks["cold_start"]["details"]["runs"] == 5
    assert checks["mcp_handshake"]["details"]["expected_tools"] == 11
    for host_id in verify_mod.PROFILE_HOSTS[profile]:
        details = checks[f"host_dry_run:{host_id}"]["details"]
        assert details["host_id"] == host_id
        assert details["expected_hooks"] == (1 if host_id == "codex" else 0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.tier0
def test_human_output_dry_run(
    verify_mod: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wheel = tmp_path / "mindie_agent-0.2.0-py3-none-any.whl"
    rc = verify_mod.main(["--profile", "mac", "--wheel", str(wheel), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "MindIE-Agent Host-Surface Verification (mac, dry_run=True)" in out
    assert "Result: PASS" in out


@pytest.mark.tier0
@pytest.mark.parametrize("shared", [False, True])
def test_ascend_lease_always_releases_on_status_failure_and_blocks_shared_dir(
    verify_mod: ModuleType, tmp_path: Path, shared: bool,
) -> None:
    cfg = verify_mod.VerifyConfig(
        profile="ascend", wheel=tmp_path / "unused.whl", remote_host="ascend-a3-demo",
        host_state_dir="/tmp/mindie-hostqueue" if shared else "/tmp/mindie-verify-safe/hq",
    )
    runner = _FakeRunner(lease_status_rc=1)
    checks = verify_mod._check_ascend_profile(cfg, tmp_path / "python", {}, runner)
    lease = next(check for check in checks if check.name == "ascend_hostqueue_lease_isolation")
    assert lease.status == "fail"
    lease_cmds = [cmd[cmd.index("lease") + 1] for cmd in runner.calls if "lease" in cmd]
    if shared:
        assert "Refusing shared HostQueue dir" in lease.summary
        assert lease_cmds == []
    else:
        assert lease_cmds == ["acquire", "status", "release"]


@pytest.mark.tier1
@pytest.mark.parametrize(("artifact", "keep_temp", "expected"), [
    ("missing", False, "does not exist"),
    ("oversized", False, "exceeds 12 MiB"),
    ("invalid", True, "Offline wheel install failed"),
])
def test_wheel_failure_guards_and_temp_cleanup(
    verify_mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    artifact: str, keep_temp: bool, expected: str,
) -> None:
    temp_parent = tmp_path / "verify temps"
    temp_parent.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_parent))
    monkeypatch.setenv("TEMP", str(temp_parent))
    monkeypatch.setenv("TMP", str(temp_parent))
    empty_bin = tmp_path / "no-uv"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    wheel = tmp_path / "mindie_agent-0.2.0-py3-none-any.whl"
    if artifact == "oversized":
        with wheel.open("wb") as stream:
            stream.truncate(verify_mod.MAX_WHEEL_BYTES)
    elif artifact == "invalid":
        wheel.write_bytes(b"truncated ZIP")

    report = verify_mod.run_verification(
        verify_mod.VerifyConfig(profile="mac", wheel=wheel, keep_temp=keep_temp),
    )
    assert report["ok"] is False
    assert report["summary"]["failed"] == 1
    check, = report["checks"]
    assert check["name"] == "wheel_install" and check["status"] == "fail"
    assert expected.lower() in check["summary"].lower()
    root = Path(report["temp_dir"])
    assert root.parent == temp_parent
    assert report["temp_cleaned"] == (not keep_temp)
    assert root.is_dir() == keep_temp
    if artifact == "invalid":
        assert "invalid" in check["details"]["stderr"].lower()


@pytest.mark.tier0
def test_host_verifier_detects_polluted_mcp_and_dry_run_writes(verify_mod: ModuleType, tmp_path: Path) -> None:
    cfg = verify_mod.VerifyConfig(profile="mac", wheel=tmp_path / "unused.whl")
    env = verify_mod._build_isolated_env(tmp_path)
    vpy = tmp_path / "python"
    runner = _FakeRunner(
        mcp_stdout=b"NOISE\n",
        pollute_host_id="codex",
    )
    mcp = verify_mod._check_mcp_handshake(cfg, vpy, env, runner)
    assert mcp.status == "fail" and "Polluted MCP first byte" in mcp.summary
    hosts = {item.name: item for item in verify_mod._check_host_dry_run_surfaces(cfg, vpy, env, runner)}
    codex = hosts["host_dry_run:codex"]
    assert codex.status == "fail" and "non-zero disk writes" in codex.summary
    assert not codex.details["zero_writes"]


@pytest.mark.tier0
def test_ascend_slim_moe_inline_probe_matches_real_signature(
    verify_mod: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Execute the actual Ascend inline slim-moe probe against real `build_remote_slim_moe_script()`."""
    captured_code: list[str] = []

    def _capture_runner(
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float = 30.0,
        input_bytes: bytes | None = None,
    ) -> object:
        del env, cwd, timeout, input_bytes
        if "-c" in argv:
            captured_code.append(argv[argv.index("-c") + 1])
        return subprocess.CompletedProcess(argv, 0, b'{"ok": true}\n', b"")

    cfg = verify_mod.VerifyConfig(profile="ascend", wheel=tmp_path / "dummy.whl")
    verify_mod._check_ascend_profile(cfg, tmp_path / "python", {}, _capture_runner)
    assert len(captured_code) == 1
    exec(compile(captured_code[0], "<ascend_slim_moe_probe>", "exec"), {})
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is True and out["script_bytes"] > 1000


@pytest.mark.tier0
def test_wsl2_drvfs_inline_probe_no_mock_and_honest_skip(
    verify_mod: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Execute the actual WSL2 DrvFS inline `-c` script: zero mock.patch and honest skip on non-WSL2."""
    captured_code: list[str] = []

    def _capture_runner(
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float = 30.0,
        input_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        del env, cwd, timeout, input_bytes
        if "-c" in argv:
            captured_code.append(argv[argv.index("-c") + 1])
        return subprocess.CompletedProcess(argv, 0, _json_bytes(_VALID_WSL2_DRVFS_JSON), b"")

    verify_mod._check_wsl2_profile(tmp_path / "python", {}, _capture_runner)
    drvfs_scripts = [c for c in captured_code if "is_wsl_drvfs" in c or "DrvFSUnsupportedError" in c]
    assert len(drvfs_scripts) == 1, f"Expected 1 WSL2 DrvFS inline script, found {len(drvfs_scripts)}"
    drvfs_code = drvfs_scripts[0]

    # 1. Zero mock.patch / unittest references inside the extracted inline script.
    assert "mock.patch" not in drvfs_code
    assert "unittest" not in drvfs_code
    inline_tree = ast.parse(textwrap.dedent(drvfs_code))
    for node in ast.walk(inline_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "unittest"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "unittest"

    # 2. Execute the actual inline script on this host; on non-WSL2 it MUST honestly skip.
    exec(compile(drvfs_code, "<wsl2_drvfs_probe>", "exec"), {})
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    is_live_wsl2 = Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists() and Path("/mnt/c").exists()
    if not is_live_wsl2:
        assert out.get("ok") is True
        assert out.get("skipped") is True, f"Non-WSL2 host must honestly skip, got {out!r}"
        runner = _FakeRunner(drvfs_stdout=_json_bytes(out))
        checks = verify_mod._check_wsl2_profile(tmp_path / "python", {}, runner)
        by_name = {c.name: c for c in checks}
        assert by_name["wsl2_drvfs_sqlite_guard"].status == "skipped"


@pytest.mark.tier0
def test_wsl2_drvfs_guard_json_contract_pass_skip_and_fail(
    verify_mod: ModuleType,
    tmp_path: Path,
) -> None:
    """Verify `_check_wsl2_profile` enforces live_wsl_mnt_c / exit_code==10 / zero_writes JSON contract."""
    # 1. Live WSL2 proof -> pass
    pass_runner = _FakeRunner(drvfs_stdout=_json_bytes(_VALID_WSL2_DRVFS_JSON))
    pass_checks = {c.name: c for c in verify_mod._check_wsl2_profile(tmp_path / "python", {}, pass_runner)}
    assert pass_checks["wsl2_drvfs_sqlite_guard"].status == "pass"

    # 2. Honest skip -> skipped
    skip_runner = _FakeRunner(
        drvfs_stdout=_json_bytes({"ok": True, "skipped": True, "reason": "not_wsl2_host"})
    )
    skip_checks = {c.name: c for c in verify_mod._check_wsl2_profile(tmp_path / "python", {}, skip_runner)}
    assert skip_checks["wsl2_drvfs_sqlite_guard"].status == "skipped"

    # 3. Missing fields, false flags, wrong exit_code, or malformed JSON (without skipped=True) -> fail
    bad_payloads: list[tuple[str, bytes]] = [
        ("malformed_non_json", b"not-json\n"),
        ("bare_ok_missing_fields", _json_bytes({"ok": True})),
        (
            "live_wsl_mnt_c_false",
            _json_bytes({"ok": True, "live_wsl_mnt_c": False, "exit_code": 10, "zero_writes": True}),
        ),
        (
            "wrong_exit_code",
            _json_bytes({"ok": True, "live_wsl_mnt_c": True, "exit_code": 1, "zero_writes": True}),
        ),
        (
            "zero_writes_false",
            _json_bytes({"ok": True, "live_wsl_mnt_c": True, "exit_code": 10, "zero_writes": False}),
        ),
        (
            "ok_false",
            _json_bytes({"ok": False, "live_wsl_mnt_c": True, "exit_code": 10, "zero_writes": True}),
        ),
    ]
    for label, stdout_bytes in bad_payloads:
        bad_runner = _FakeRunner(drvfs_stdout=stdout_bytes)
        checks = {c.name: c for c in verify_mod._check_wsl2_profile(tmp_path / "python", {}, bad_runner)}
        assert checks["wsl2_drvfs_sqlite_guard"].status == "fail", (
            f"Expected wsl2_drvfs_sqlite_guard to fail for case {label!r}"
        )


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("check_name", "runner_kwarg", "bad_stdout"),
    [
        # ascend_remote_probe: malformed, missing snapshot.hosts, empty hosts, ok=False, reachable=False
        ("ascend_remote_probe", "probe_stdout", b"not valid json\n"),
        ("ascend_remote_probe", "probe_stdout", _json_bytes({"ok": True})),
        (
            "ascend_remote_probe",
            "probe_stdout",
            _json_bytes({"ok": True, "command": "probe", "snapshot": {"hosts": []}}),
        ),
        (
            "ascend_remote_probe",
            "probe_stdout",
            _json_bytes(
                {
                    "ok": False,
                    "command": "probe",
                    "snapshot": {
                        "hosts": [{"alias": "ascend-a3-demo", "reachable": True, "devices": [{"npu_id": 0}]}]
                    },
                }
            ),
        ),
        (
            "ascend_remote_probe",
            "probe_stdout",
            _json_bytes(
                {
                    "ok": True,
                    "command": "probe",
                    "snapshot": {"hosts": [{"alias": "ascend-a3-demo", "reachable": False, "devices": []}]},
                }
            ),
        ),
        # ascend_container_readiness: malformed, missing container.exists, ok=False, exists=False
        ("ascend_container_readiness", "container_stdout", b"plain text\n"),
        ("ascend_container_readiness", "container_stdout", _json_bytes({"ok": True})),
        (
            "ascend_container_readiness",
            "container_stdout",
            _json_bytes(
                {
                    "ok": False,
                    "command": "container inspect",
                    "container": {
                        "exists": True,
                        "running": True,
                        "container_name": "mindie-dev",
                        "image": "mindie:test",
                        "mode": "docker-exec",
                    },
                }
            ),
        ),
        (
            "ascend_container_readiness",
            "container_stdout",
            _json_bytes(
                {
                    "ok": True,
                    "command": "container inspect",
                    "container": {
                        "exists": False,
                        "running": False,
                        "container_name": "mindie-dev",
                        "image": "mindie:test",
                        "mode": "docker-exec",
                    },
                }
            ),
        ),
        # ascend_remote_check_env: malformed, bare ok=True, wrong schema, valid=False
        ("ascend_remote_check_env", "check_env_stdout", b"not-json\n"),
        ("ascend_remote_check_env", "check_env_stdout", _json_bytes({"ok": True})),
        (
            "ascend_remote_check_env",
            "check_env_stdout",
            _json_bytes({"schema": "other-schema/1", "valid": True, "status": "ok"}),
        ),
        (
            "ascend_remote_check_env",
            "check_env_stdout",
            _json_bytes({**_VALID_CHECK_ENV_JSON, "valid": False, "status": "invalid"}),
        ),
    ],
)
def test_ascend_remote_checks_reject_malformed_or_invalid_json_on_rc_zero(
    verify_mod: ModuleType,
    tmp_path: Path,
    check_name: str,
    runner_kwarg: str,
    bad_stdout: bytes,
) -> None:
    """Verify probe, container inspect, and check env FAIL on rc==0 with bad or structurally invalid JSON."""
    runner = _FakeRunner(**{runner_kwarg: bad_stdout})
    cfg = verify_mod.VerifyConfig(
        profile="ascend",
        wheel=tmp_path / "dummy.whl",
        remote_host="ascend-a3-demo",
        host_state_dir="/tmp/mindie-verify-unit/hq",
    )
    checks = verify_mod._check_ascend_profile(cfg, tmp_path / "python", {}, runner)
    by_name = {c.name: c for c in checks}
    assert by_name[check_name].status == "fail", (
        f"Expected {check_name} to fail on rc=0 with stdout={bad_stdout!r}, got {by_name[check_name]}"
    )


@pytest.mark.tier0
def test_rc2_harness_surf_ascend_001_probe_spill_container_name_and_lease_epoch(
    verify_mod: ModuleType,
    tmp_path: Path,
) -> None:
    """RC2-HARNESS-SURF-ASCEND-001: follow full_output_path on 16-Die probe, pass --name & --epoch."""
    spilled_probe = tmp_path / "probe_full_16die.json"
    spilled_probe.write_text(
        json.dumps(
            {
                "ok": True,
                "command": "probe",
                "snapshot": {
                    "hosts": [
                        {
                            "alias": "ascend-a3-a",
                            "reachable": True,
                            "devices": [{"npu_id": i // 2, "chip_id": i % 2} for i in range(16)],
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    truncated_probe_summary = {
        "ok": True,
        "command": "probe",
        "truncated": True,
        "full_output_bytes": 18_432,
        "full_output_path": str(spilled_probe),
        "snapshot": {"hosts_total": 1, "details_spilled": True},
    }
    runner = _FakeRunner(probe_stdout=_json_bytes(truncated_probe_summary))
    cfg = verify_mod.VerifyConfig(
        profile="ascend",
        wheel=tmp_path / "dummy.whl",
        remote_host="ascend-a3-a",
        container_name="r9_1125_22489",
        host_state_dir="/tmp/mindie-verify-unit/hq",
    )
    checks = verify_mod._check_ascend_profile(cfg, tmp_path / "python", {}, runner)
    by_name = {c.name: c for c in checks}

    # 1. Truncated 16-Die probe follows full_output_path and PASSES.
    assert by_name["ascend_remote_probe"].status == "pass", by_name["ascend_remote_probe"]

    # 2. container inspect passes `--name r9_1125_22489`.
    ctr_calls = [c for c in runner.calls if "container" in c and "inspect" in c]
    assert ctr_calls, "container inspect was not invoked"
    assert "--name" in ctr_calls[0], f"Missing --name in container inspect argv: {ctr_calls[0]}"
    assert ctr_calls[0][ctr_calls[0].index("--name") + 1] == "r9_1125_22489"

    # 3. lease release passes `--epoch epoch-unit-001` alongside `--fence-token 7`.
    rel_calls = [c for c in runner.calls if "lease" in c and "release" in c]
    assert rel_calls, "lease release was not invoked"
    assert "--epoch" in rel_calls[0], f"Missing --epoch in lease release argv: {rel_calls[0]}"
    assert rel_calls[0][rel_calls[0].index("--epoch") + 1] == "epoch-unit-001"
    assert "--fence-token" in rel_calls[0]

