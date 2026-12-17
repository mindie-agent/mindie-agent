# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end tests for MindIE-Agent installer, <50L shim, channel, updater, and read-only doctor."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import shlex
import stat
import sys
import sysconfig
import tarfile
import time
import zipfile
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.consent import ConsentTier, read_consent, write_consent
from mindie_agent.core.locks import FileLock, is_generation_in_use
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    EffectState,
    ExitCode,
    LockContentionError,
    OutcomeState,
    PreconditionError,
)
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_wsl_drvfs,
    resolve_config_home,
    resolve_data_home,
)
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import channel, doctor, hosts, installer, shim, updater
from mindie_agent.install import cli as install_cli
from mindie_agent.install.api import ALL_HOST_IDS, HostId
from tests.gates.isolated_python import cold_commands

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.py"
EXPECTED_GITCODE_CHANNEL_URL = (
    "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json"
)


def _build_synthetic_wheel(
    dest_dir: Path,
    version: str,
    *,
    stdout_noise: str = "",
    inject_torch_npu: bool = False,
    omit_kb_tools: bool = False,
    use_content_length: bool = False,
    mcp_prelude: str = "",
    bundled_corpora: bool | str = False,
) -> Path:
    """Build a genuine PEP 427 pure-Python `mindie_agent` wheel for real `.venv` testing."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"mindie_agent-{version}-py3-none-any.whl"
    wheel_path = dest_dir / wheel_name
    dist_info = f"mindie_agent-{version}.dist-info"

    init_lines = ['"""Synthetic test wheel for mindie_agent."""\n']
    if inject_torch_npu:
        init_lines.append("import torch_npu\n")
    init_lines.append(f"__version__ = {version!r}\n")

    tools_list = (
        '[{"name": "only_other"}]'
        if omit_kb_tools
        else '[{"name": "kb_query"}, {"name": "kb_explain"}]'
    )
    emit_stmt = (
        "            body = json.dumps(resp).encode()\n"
        "            sys.stdout.buffer.write(f'Content-Length: {len(body)}\\r\\n\\r\\n'.encode() + body)\n"
        "            sys.stdout.buffer.flush()\n"
        if use_content_length
        else "            sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "            sys.stdout.flush()\n"
    )
    main_py = (
        "import json, sys\n"
        "from mindie_agent import __version__\n"
        "def main():\n"
        "    args = sys.argv[1:]\n"
        "    if args == ['--version']:\n"
        "        sys.stdout.write(f'mindie-agent {__version__}\\n')\n"
        "        return 0\n"
        "    if args and args[0] == 'hold-inuse':\n"
        "        sys.stdout.write('READY\\n')\n"
        "        sys.stdout.flush()\n"
        "        sys.stdin.readline()\n"
        "        return 0\n"
        "    if args[:2] == ['mcp', 'serve']:\n"
        + "".join(f"        {line}\n" for line in mcp_prelude.splitlines())
        + (f"        sys.stdout.write({stdout_noise!r})\n" if stdout_noise else "")
        + "        for raw in sys.stdin:\n"
        "            line = raw.strip()\n"
        "            if not line: continue\n"
        "            req = json.loads(line)\n"
        "            mid = req.get('id')\n"
        "            method = req.get('method')\n"
        "            if method == 'initialize':\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'mindie-agent', 'version': __version__}}}\n"
        "            elif method == 'tools/list':\n"
        f"                resp = {{'jsonrpc': '2.0', 'id': mid, 'result': {{'tools': {tools_list}}}}}\n"
        "            else:\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {}}\n"
        + emit_stmt
        + "        return 0\n"
        "    return 2\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )

    files: dict[str, bytes] = {
        "mindie_agent/__init__.py": "".join(init_lines).encode(),
        "mindie_agent/__main__.py": main_py.encode(),
        f"{dist_info}/entry_points.txt": b"[console_scripts]\nmindie-agent = mindie_agent.__main__:main\n",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: mindie-agent\nVersion: {version}\n"
        ).encode(),
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: mindie-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    if inject_torch_npu:
        files["torch_npu.py"] = b'"""Fixture module for the candidate import-purity check."""\n'
    if bundled_corpora == "targz":
        files["mindie_agent/_bundled/corpora.tar.gz"] = b"synthetic-targz"
    elif bundled_corpora:
        prefix = "mindie_agent/knowledge/_bundled/corpora"
        files[f"{prefix}/corpus-manifest.json"] = (REPO_ROOT / "corpora/corpus-manifest.json").read_bytes()
        files[f"{prefix}/nodes/unit.md"] = b"# Bundled test unit\n"

    record_lines: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(rel, content)
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(content)}")
        record_rel = f"{dist_info}/RECORD"
        record_lines.append(f"{record_rel},,")
        zf.writestr(record_rel, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return wheel_path


def _pack_wheelhouse_tar(wheel_dir: Path, archive_path: Path) -> tuple[str, int]:
    with tarfile.open(archive_path, "w:gz") as tf:
        for whl in sorted(wheel_dir.glob("*.whl")):
            tf.add(whl, arcname=whl.name)
    data = archive_path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _valid_channel_payload(
    *,
    version: str = "0.2.1",
    revision: int = 2,
    wheelhouse_url: str = "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.1/mindie-agent-0.2.1-wheelhouse.tar.gz",
    wheelhouse_sha256: str = "a" * 64,
    wheelhouse_bytes: int = 4_800_000,
    sha256sums_url: str = "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.1/SHA256SUMS",
    corpora_repo: str = "Ascend/MindIE-Agent",
    corpora_tag: str = "v0.2.1",
    bundle_url: str = "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v0.2.1/mindie-corpora-0.2.1.tar.gz",
    bundle_sha256: str = "b" * 64,
    bundle_bytes: int = 1_200_000,
    host_compat: dict[str, str] | None = None,
) -> dict[str, object]:
    compat = host_compat or {hid: ">=0.1.0,<2.0.0" for hid in ALL_HOST_IDS}
    return {
        "schema": "mindie-release-channel/1",
        "version": version,
        "revision": revision,
        "published_at": "2026-12-01T00:00:00Z",
        "package": {
            "wheelhouse_url": wheelhouse_url,
            "wheelhouse_sha256": wheelhouse_sha256,
            "wheelhouse_bytes": wheelhouse_bytes,
            "sha256sums_url": sha256sums_url,
        },
        "corpora": {
            "repo": corpora_repo,
            "snapshot_tag": corpora_tag,
            "bundle_url": bundle_url,
            "bundle_sha256": bundle_sha256,
            "bundle_bytes": bundle_bytes,
        },
        "host_compat": compat,
    }


_HOST_CONFIG_VARS: dict[HostId, str] = {
    "codex": "CODEX_HOME",
    "cc": "CLAUDE_CONFIG_DIR",
    "agy": "AGY_CONFIG_DIR",
    "dsh": "DSH_HOME",
    "kimi": "KIMI_CODE_HOME",
    "wb": "WORKBUDDY_HOME",
    "oc": "OPENCODE_CONFIG_DIR",
    "omp": "OMP_HOME",
    "zcode": "ZCODE_HOME",
}


def _host_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_id: HostId) -> Path:
    home = tmp_path / host_id
    monkeypatch.setenv(_HOST_CONFIG_VARS[host_id], str(home))
    return home


def _host_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir


def _host_command(bin_dir: Path, name: str, body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / f"{name}_cli.py"
    script.write_text(body, encoding="utf-8", newline="\n")
    if sys.platform == "win32":
        command = bin_dir / f"{name}.cmd"
        command.write_text(
            f'@"{sys.executable}" -B -X utf8 "%~dp0{script.name}" %*\r\n',
            encoding="utf-8", newline="",
        )
    else:
        command = bin_dir / name
        command.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -B {shlex.quote(str(script))} "$@"\n',
            encoding="utf-8",
        )
        command.chmod(0o755)
    return command


# ---------------------------------------------------------------------------
# 1. Shim tests (<50L, POSIX execv + .inuse lease, Win11 SAC wrapper, fallback)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_offline_update_of_identical_wheels_keeps_the_generation(tmp_path: Path) -> None:
    data = resolve_data_home()
    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0")
    archive = tmp_path / "mindie-agent-0.2.0-wheelhouse.tar.gz"
    _pack_wheelhouse_tar(wheelhouse, archive)
    initial = updater.apply_update(data_home=data, wheelhouse_dir=wheelhouse, no_uv=True)
    assert initial.outcome is OutcomeState.SUCCEEDED
    assert initial.channel_revision == 1
    pointers = data / "runtime" / "pointers.json"
    before = pointers.read_bytes()
    for source in (archive, wheelhouse):
        result = updater.apply_update(
            data_home=data, wheelhouse_dir=source, airgap=True, no_uv=True, skip_corpora=True,
        )
        assert result.exit_code == ExitCode.OK
        assert result.slot_id == initial.slot_id
        assert result.channel_revision == initial.channel_revision
        assert result.previous_slot_id is None
        assert pointers.read_bytes() == before
        assert [path.name for path in (pointers.parent / "runtimes").iterdir()] == [initial.slot_id]


@pytest.mark.tier1
def test_host_all_skips_missing_omp_but_explicit_omp_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host_bin(tmp_path, monkeypatch)
    for host_id in ALL_HOST_IDS:
        if host_id != "omp":
            _host_home(tmp_path, monkeypatch, host_id).mkdir()
    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0")
    result = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("all",), wheelhouse_dir=wheelhouse, no_uv=True, skip_corpora=True),
    )
    assert result.exit_code == ExitCode.OK
    assert [(entry["host_id"], entry["outcome"]) for entry in result.to_dict()["host_receipts"]] == [
        (host_id, "skipped" if host_id in ("cc", "omp") else "succeeded") for host_id in ALL_HOST_IDS
    ]
    omp = next(receipt for receipt in result.host_receipts if receipt.host_id == "omp")
    assert omp.skipped is True
    assert omp.written_paths == ()
    assert omp.verified is False
    assert "omp binary not found" in omp.message

    explicit, = installer.apply_hosts_only(hosts=("omp",))
    assert explicit.outcome is OutcomeState.FAILED
    assert explicit.skipped is False


@pytest.mark.tier1
@pytest.mark.parametrize("diagnostics_home", ["external", "inside-data", "default"])
def test_cli_full_purge_removes_diagnostics_without_recreating_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], diagnostics_home: str,
) -> None:
    data = resolve_data_home()
    diagnostics = tmp_path / "diagnostics" if diagnostics_home == "external" else data / "diagnostics"
    if diagnostics_home == "default":
        monkeypatch.delenv("MINDIE_DIAGNOSTICS_ROOT")
    else:
        monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diagnostics))
    shim.write_shim_and_wrapper(data_home=data)
    trace = diagnostics / "logs" / "trace"
    trace.mkdir(parents=True)
    (trace / ".ring.lock").write_text("", encoding="utf-8")
    (trace / "trace-0.jsonl").write_text('{"command_or_tool":"install"}\n', encoding="utf-8")
    args = ["uninstall", "--host", "all", "--purge-data", "--json"]
    assert cli_main([*args, "--dry-run"]) == ExitCode.OK
    preview = json.loads(capsys.readouterr().out)
    assert preview["removed_paths"].count(str(diagnostics)) == 1
    assert (trace / "trace-0.jsonl").is_file()

    assert cli_main(args) == ExitCode.OK
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["removed_paths"].count(str(diagnostics)) == 1
    assert not diagnostics.exists()
    assert not data.exists()


@pytest.mark.tier0
def test_shim_template_under_50_lines_and_wrappers(tmp_path: Path) -> None:
    src = shim.render_shim_source()
    lines = src.splitlines()
    assert len(lines) < 50, f"Expected <50 lines, got {len(lines)}"
    assert "\r\n" not in src
    assert "mindie-startup-error/1" in src
    assert "0x08000000" in src

    # Ensure scripts/install.py stays strictly synchronized with shim.py.
    install_src = INSTALL_SCRIPT.read_text(encoding="utf-8")
    assert 'mindie-startup-error/1' in install_src
    ns: dict[str, object] = {}
    exec(compile(install_src, str(INSTALL_SCRIPT), "exec"), ns)
    assert ns["_SHIM_TEMPLATE"] == src

    # Windows CLI wrapper must be 3-line CRLF using signed python.exe -B -X utf8.
    win_cmd = shim.render_cli_wrapper(
        signed_python=Path(r"C:\Python311\python.exe"),
        platform_kind=PlatformKind.WIN32,
    )
    assert win_cmd == (
        b"@echo off\r\n"
        b"setlocal\r\n"
        b'(goto) 2>nul & "C:\\Python311\\python.exe" -B -X utf8 "%~dp0..\\current\\mindie_shim.py" %*'
    )

    # Host MCP command contracts: POSIX vs Win11 SAC + generational path ban.
    s_path = tmp_path / "data" / "current" / "mindie_shim.py"
    win_mcp = shim.build_host_mcp_command(
        "omp",
        shim_path=s_path,
        signed_python=Path(r"C:\Python311\python.exe"),
        platform_kind=PlatformKind.WIN32,
    )
    assert win_mcp[:4] == (r"C:\Python311\python.exe", "-B", "-X", "utf8")
    assert win_mcp[-2:] == ("--host", "omp")

    posix_mcp = shim.build_host_mcp_command(
        "codex",
        shim_path=s_path,
        signed_python=Path("/usr/bin/python3"),
        surface="kb",
        platform_kind=PlatformKind.DARWIN,
    )
    assert posix_mcp == (str(Path("/usr/bin/python3")), "-B", "-X", "utf8", str(s_path), "mcp", "serve", "--host", "codex", "--surface", "kb")

    with pytest.raises(PreconditionError) as exc_info:
        shim.build_host_mcp_command(
            "cc",
            shim_path=tmp_path / "runtime" / "runtimes" / "slot-a" / "mindie_shim.py",
            signed_python=Path("/usr/bin/python3"),
        )
    assert exc_info.value.error_code == "GENERATIONAL_PATH_FORBIDDEN"

    # verify_shim_readonly performs zero writes on missing data_home.
    blank_data = tmp_path / "never_created_data"
    ver = shim.verify_shim_readonly(data_home=blank_data)
    assert not ver.ok and not ver.exists
    assert not blank_data.exists()


@pytest.mark.tier1
def test_shim_execv_inuse_lease_and_broken_current_fallback(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    wh1 = tmp_path / "wh1"
    wh2 = tmp_path / "wh2"
    _build_synthetic_wheel(wh1, "0.2.0")
    _build_synthetic_wheel(wh2, "0.2.1")

    res1 = updater.apply_update(data_home=data_home, wheelhouse_dir=wh1, channel_revision=1)
    assert res1.outcome is OutcomeState.SUCCEEDED
    res2 = updater.apply_update(data_home=data_home, wheelhouse_dir=wh2, channel_revision=2)
    assert res2.outcome is OutcomeState.SUCCEEDED
    assert res2.slot_id is not None and res2.previous_slot_id == res1.slot_id

    if os.name != "nt":
        # The POSIX wrapper can launch the slot's Python when the bootstrap Python is removed.
        installer_python = tmp_path / "installer-python"
        installer_python.symlink_to(sys.executable)
        shim.write_shim_and_wrapper(data_home=data_home, signed_python=installer_python)
        installer_python.unlink()

    ver = shim.verify_shim_readonly(data_home=data_home)
    assert ver.ok and ver.matches_template and ver.line_count < 50

    shim_command = (str(shim.cli_wrapper_path_for(data_home)),)
    alias = shim.cli_alias_wrapper_path_for(data_home)
    no_system_python = (("PATH", str(tmp_path / "empty-path")),)
    alias_proc = run_owned(ProcessSpec(
        (str(alias), "--version"), Deadline.from_timeout(5),
        env_unset=("PYTHONPATH",), env_overrides=no_system_python,
    ))
    assert alias_proc.exit_code == 0, alias_proc.stderr
    assert alias_proc.stdout.splitlines() == [b"mindie-agent 0.2.1"]

    # 1. Normal execution routes to current (0.2.1) with zero stderr noise.
    proc = run_owned(ProcessSpec(
        (*shim_command, "--version"), Deadline.from_timeout(5), env_unset=("PYTHONPATH",),
    ))
    assert proc.exit_code == 0, proc.stderr
    assert proc.stdout.splitlines() == [b"mindie-agent 0.2.1"]
    assert proc.stderr == b""

    # 2. Live child process holds inherited .inuse shared lock across os.execv.
    slot2_dir = data_home / "runtime" / "runtimes" / res2.slot_id
    with spawn_owned(SpawnSpec((*shim_command, "hold-inuse"), env_unset=("PYTHONPATH",))) as holder:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == b"READY"
        assert is_generation_in_use(slot2_dir) is True
        holder.stdin.write(b"quit\n")
        holder.stdin.flush()
        assert holder.wait(timeout=5) == 0
    assert is_generation_in_use(slot2_dir) is False

    # 3. Break current slot -> automatic fallback to previous (0.2.0) + mindie-startup-error/1 on stderr.
    cur_py = updater.slot_python_path(slot2_dir)
    cur_py.unlink()
    fb_proc = run_owned(ProcessSpec(
        (*shim_command, "--version"), Deadline.from_timeout(5),
        env_unset=("PYTHONPATH",), env_overrides=no_system_python,
    ))
    assert fb_proc.exit_code == 0
    assert fb_proc.stdout.splitlines() == [b"mindie-agent 0.2.0"]
    err_obj = json.loads(fb_proc.stderr.strip())
    assert err_obj["schema"] == "mindie-startup-error/1"
    assert err_obj["error_code"] == "RUNTIME_MISSING"
    assert err_obj["active_generation"] == res2.slot_id
    assert err_obj["reportable"] is False

    # 4. Break previous slot too -> exit 10, 0 bytes stdout, valid mindie-startup-error/1 on stderr.
    slot1_dir = data_home / "runtime" / "runtimes" / res1.slot_id  # type: ignore[operator]
    updater.slot_python_path(slot1_dir).unlink()
    dead_proc = run_owned(ProcessSpec(
        (*shim_command, "--version"), Deadline.from_timeout(5), env_unset=("PYTHONPATH",),
    ))
    assert dead_proc.exit_code == ExitCode.PRECONDITION_DENIED
    assert dead_proc.stdout == b""
    dead_err = json.loads(dead_proc.stderr.strip())
    assert dead_err["schema"] == "mindie-startup-error/1"
    assert dead_err["error_code"] == "RUNTIME_MISSING"
    assert dead_err["reportable"] is False

    for slot_dir in (slot1_dir, slot2_dir):
        damaged_python = updater.slot_python_path(slot_dir)
        if os.name == "nt":
            damaged_python.touch()
        else:
            damaged_python.write_bytes(b"#!/bin/sh\nexit 99\n")
            damaged_python.chmod(0o755)
    damaged = run_owned(ProcessSpec((*shim_command, "--version"), Deadline.from_timeout(5)))
    assert damaged.exit_code == ExitCode.PRECONDITION_DENIED
    assert json.loads(damaged.stderr)["schema"] == "mindie-startup-error/1"

    # 5. Corrupt pointers.json -> exit 10 with CONFIG_CORRUPT.
    pointers_file = data_home / "runtime" / "pointers.json"
    pointers_file.write_text("{not-valid-json", encoding="utf-8")
    corrupt_proc = run_owned(ProcessSpec(
        (*shim_command, "--version"), Deadline.from_timeout(5), env_unset=("PYTHONPATH",),
    ))
    assert corrupt_proc.exit_code == ExitCode.PRECONDITION_DENIED
    assert corrupt_proc.stdout == b""
    assert json.loads(corrupt_proc.stderr.strip())["error_code"] == "CONFIG_CORRUPT"


# ---------------------------------------------------------------------------
# 2. Channel tests (<30L consumer, HTTPS-only + redirect guard, SHA256SUMS, 128 MiB cap)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_channel_parser_validates_release_manifest() -> None:
    parsed = channel.parse_release_channel(json.dumps(_valid_channel_payload()))
    assert parsed.version == "0.2.1"
    assert parsed.revision == 2
    assert set(parsed.host_compat_map().keys()) == set(ALL_HOST_IDS)

    # HTTP URL rejected online.
    bad_http = _valid_channel_payload(wheelhouse_url="http://example.com/wh.tar.gz")
    with pytest.raises(channel.ChannelValidationError) as exc_http:
        channel.parse_release_channel(json.dumps(bad_http))
    assert exc_http.value.reportable is False

    # file:// rejected unless offline allow_file_url=True.
    file_payload = _valid_channel_payload(wheelhouse_url="file:///tmp/wh.tar.gz")
    with pytest.raises(channel.ChannelValidationError):
        channel.parse_release_channel(json.dumps(file_payload), allow_file_url=False)
    assert channel.parse_release_channel(json.dumps(file_payload), allow_file_url=True).version == "0.2.1"

    # >128 MiB hard cap rejected.
    oversized = _valid_channel_payload(wheelhouse_bytes=channel.MAX_DOWNLOAD_BYTES + 1)
    with pytest.raises(channel.ChannelValidationError):
        channel.parse_release_channel(json.dumps(oversized))

    # Missing host (`omp`) rejected; exact pin (`==1.0.0`) and min==max (`>=1.0.0,<=1.0.0`) rejected.
    missing_omp = {hid: ">=0.1.0,<2.0.0" for hid in ALL_HOST_IDS if hid != "omp"}
    with pytest.raises(channel.ChannelValidationError):
        channel.parse_release_channel(json.dumps(_valid_channel_payload(host_compat=missing_omp)))

    pinned = {hid: ">=0.1.0,<2.0.0" for hid in ALL_HOST_IDS}
    pinned["codex"] = "==1.0.0"
    with pytest.raises(channel.ChannelValidationError):
        channel.parse_release_channel(json.dumps(_valid_channel_payload(host_compat=pinned)))

    min_eq_max = {hid: ">=0.1.0,<2.0.0" for hid in ALL_HOST_IDS}
    min_eq_max["omp"] = ">=1.0.0,<=1.0.0"
    with pytest.raises(channel.ChannelValidationError):
        channel.parse_release_channel(json.dumps(_valid_channel_payload(host_compat=min_eq_max)))

    # Redirect downgrade guard rejects http:// and file://.
    handler = channel._HttpsOnlyRedirectHandler()
    with pytest.raises(channel.ChannelValidationError):
        handler.redirect_request(None, None, 302, "Found", {}, "http://downgraded.example/a.tar.gz")  # type: ignore[arg-type]
    with pytest.raises(channel.ChannelValidationError):
        handler.redirect_request(None, None, 302, "Found", {}, "file:///etc/passwd")  # type: ignore[arg-type]


@pytest.mark.tier0
def test_default_channel_url_points_to_single_gitcode_repo() -> None:
    """Single-repo GitCode authority for both channel.py and standalone scripts/install.py."""
    assert channel.DEFAULT_CHANNEL_URL == EXPECTED_GITCODE_CHANNEL_URL

    install_src = INSTALL_SCRIPT.read_text(encoding="utf-8")
    ns: dict[str, object] = {}
    exec(compile(install_src, str(INSTALL_SCRIPT), "exec"), ns)
    assert ns["DEFAULT_CHANNEL_URL"] == EXPECTED_GITCODE_CHANNEL_URL


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("corpora_zero_sha256", {"bundle_sha256": "0" * 64}),
        ("package_zero_sha256", {"wheelhouse_sha256": "0" * 64}),
        ("corpora_bytes_one", {"bundle_bytes": 1}),
        ("package_bytes_one", {"wheelhouse_bytes": 1}),
    ],
)
def test_channel_parser_rejects_zero_sha256_and_placeholder_bytes(
    label: str,
    overrides: dict[str, object],
) -> None:
    """Reject all-zero SHA-256 and <=1 byte placeholder payloads in release-channel.json."""
    payload = _valid_channel_payload(**overrides)  # type: ignore[arg-type]
    with pytest.raises(channel.ChannelValidationError) as exc_info:
        channel.parse_release_channel(json.dumps(payload))
    assert exc_info.value.reportable is False, f"{label} error must remain reportable=False"


def _caught_exception_names(handler: ast.ExceptHandler) -> set[str]:
    exc_type = handler.type
    if exc_type is None:
        return set()
    nodes = list(exc_type.elts) if isinstance(exc_type, ast.Tuple) else [exc_type]
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


@pytest.mark.tier0
def test_channel_ast_catches_timeout_error_before_os_error() -> None:
    """AST guard: every `try` handling `OSError` in channel.py must precede it with `TimeoutError`."""
    channel_src = (REPO_ROOT / "mindie_agent" / "install" / "channel.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(channel_src, filename="channel.py")
    os_error_blocks = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        os_indices = [
            idx for idx, h in enumerate(node.handlers) if "OSError" in _caught_exception_names(h)
        ]
        if not os_indices:
            continue
        os_error_blocks += 1
        first_os_idx = os_indices[0]
        timeout_indices = [
            idx
            for idx, h in enumerate(node.handlers[:first_os_idx])
            if "TimeoutError" in _caught_exception_names(h)
        ]
        assert timeout_indices, (
            f"channel.py line {node.lineno}: `except OSError` must be preceded by `except TimeoutError`"
        )
    assert os_error_blocks > 0, "Expected at least one `except OSError` handler in channel.py"


@pytest.mark.tier1
def test_channel_streaming_download_sha256sums_size_cap_and_timeout(tmp_path: Path) -> None:
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    artifact = mirror / "mindie-agent-0.2.1-wheelhouse.tar.gz"
    payload_bytes = b"mindie-wheelhouse-stream-payload" * 4096
    artifact.write_bytes(payload_bytes)
    digest = hashlib.sha256(payload_bytes).hexdigest()

    sums_file = mirror / "SHA256SUMS"
    sums_file.write_text(f"{digest}  {artifact.name}\n", encoding="utf-8")

    manifest_file = mirror / "release-channel.json"
    manifest_file.write_text(
        json.dumps(
            _valid_channel_payload(
                wheelhouse_url=artifact.as_uri(),
                wheelhouse_sha256=digest,
                wheelhouse_bytes=len(payload_bytes),
                sha256sums_url=sums_file.as_uri(),
                bundle_url=(mirror / "mindie-corpora-0.2.1.tar.gz").as_uri(),
            )
        ),
        encoding="utf-8",
    )

    ch, raw_json = channel.fetch_release_channel(manifest_file.as_uri(), allow_file_url=True)
    assert ch.version == "0.2.1"
    assert "mindie-release-channel/1" in raw_json

    out_dir = tmp_path / "downloads"
    verified = channel.download_channel_wheelhouse(ch, out_dir, allow_file_url=True)
    assert verified.sha256 == digest
    assert verified.size_bytes == len(payload_bytes)
    assert verified.verified_against_sums is True
    assert verified.path.read_bytes() == payload_bytes

    # Tampered SHA256SUMS fails cleanly without leaving .part files.
    tampered_digest = ("f" if digest[0] != "f" else "e") + digest[1:]
    bad_sums = {artifact.name: tampered_digest}
    with pytest.raises(channel.ChannelDownloadError) as exc_sum:
        channel.download_verified_artifact(
            artifact.as_uri(),
            out_dir / "bad.tar.gz",
            expected_sha256=digest,
            sha256sums=bad_sums,
            allow_file_url=True,
        )
    assert exc_sum.value.error_code == "CHECKSUM_MISMATCH"
    assert not list(out_dir.glob("*.part"))

    # Streaming size cap aborts & cleans temp file.
    with pytest.raises(channel.ChannelDownloadError) as exc_cap:
        channel.download_verified_artifact(
            artifact.as_uri(),
            out_dir / "capped.tar.gz",
            expected_sha256=digest,
            max_bytes=1024,
            allow_file_url=True,
        )
    assert exc_cap.value.error_code == "DOWNLOAD_SIZE_LIMIT"
    assert not (out_dir / "capped.tar.gz").exists()
    assert not list(out_dir.glob("*.part"))

    # Expired Deadline raises TimeoutError directly (never swallowed by OSError).
    expired = Deadline.from_timeout(0.0, cleanup_grace_s=0.0)
    with pytest.raises(TimeoutError):
        channel.download_verified_artifact(
            artifact.as_uri(),
            out_dir / "timed_out.tar.gz",
            expected_sha256=digest,
            allow_file_url=True,
            deadline=expired,
        )


# ---------------------------------------------------------------------------
# 3. Updater tests (n -> n+1 -> n+2 CAS, <1s probe, .inuse GC <=2 gens, 24h cache)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_updater_n_n1_n2_atomic_switch_inuse_gc_and_rollback(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    write_consent(tier=ConsentTier.DIAG_ONLY, updated_by="user", config_home=config_home)
    privacy_before = (config_home / "privacy.json").read_text(encoding="utf-8")
    machines_path = config_home / "machines.json"
    machines_path.write_text('{"machines": [{"name": "a3-node", "host": "192.0.2.10"}]}\n', encoding="utf-8")
    machines_before = machines_path.read_text(encoding="utf-8")

    wh0, wh1, wh2 = tmp_path / "wh0", tmp_path / "wh1", tmp_path / "wh2"
    _build_synthetic_wheel(wh0, "0.2.0")
    _build_synthetic_wheel(wh1, "0.2.1")
    _build_synthetic_wheel(wh2, "0.2.2")

    # Install slot n (0.2.0)
    r0 = updater.apply_update(data_home=data_home, wheelhouse_dir=wh0, channel_revision=1)
    assert r0.outcome is OutcomeState.SUCCEEDED
    assert r0.probe is not None and r0.probe.ok and r0.probe.elapsed_ms < 1000.0
    slot_n = r0.slot_id
    assert slot_n is not None

    # Launch long-lived active session A holding slot_n/.inuse via real mindie_shim.py!
    shim_file = shim.shim_path_for(data_home)
    with spawn_owned(SpawnSpec(
        (sys.executable, "-B", "-X", "utf8", str(shim_file), "hold-inuse"),
        env_unset=("PYTHONPATH",),
    )) as session_a:
        assert session_a.stdout is not None and session_a.stdin is not None
        assert session_a.stdout.readline().strip() == b"READY"
        assert is_generation_in_use(data_home / "runtime" / "runtimes" / slot_n)

        # Upgrade n -> n+1 (0.2.1)
        r1 = updater.apply_update(data_home=data_home, wheelhouse_dir=wh1, channel_revision=2)
        assert r1.outcome is OutcomeState.SUCCEEDED
        assert r1.previous_slot_id == slot_n
        slot_n1 = r1.slot_id
        assert slot_n1 is not None

        # Upgrade n+1 -> n+2 (0.2.2): slot_n is non-{current, previous} BUT held by session_a!
        r2 = updater.apply_update(data_home=data_home, wheelhouse_dir=wh2, channel_revision=3)
        assert r2.outcome is OutcomeState.SUCCEEDED
        slot_n2 = r2.slot_id
        assert slot_n2 is not None and r2.previous_slot_id == slot_n1
        assert r2.gc is not None
        assert slot_n in r2.gc.skipped_in_use
        assert (data_home / "runtime" / "runtimes" / slot_n).is_dir()

        # Session A exits cleanly, releasing slot_n/.inuse.
        session_a.stdin.write(b"done\n")
        session_a.stdin.flush()
        assert session_a.wait(timeout=5) == 0

    # Next GC pass retires slot_n to .trash/ and sweeps -> <=2 generations on disk.
    gc_after = updater.gc_retired_slots(data_home=data_home)
    assert slot_n in gc_after.retired
    assert gc_after.skipped_in_use == ()
    remaining = sorted(p.name for p in (data_home / "runtime" / "runtimes").iterdir() if p.is_dir())
    assert len(remaining) == 2
    assert set(remaining) == {slot_n1, slot_n2}

    # Updater never touched privacy.json or machines.json.
    assert (config_home / "privacy.json").read_text(encoding="utf-8") == privacy_before
    assert machines_path.read_text(encoding="utf-8") == machines_before

    # Explicit rollback swaps current back to slot_n1.
    rb = updater.rollback_pointers(data_home=data_home)
    assert rb.outcome is OutcomeState.SUCCEEDED
    assert rb.current_slot_id == slot_n1
    assert rb.previous_slot_id == slot_n2


@pytest.mark.tier1
def test_updater_probe_rejects_broken_candidate_without_touching_pointers(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    wh_ok = tmp_path / "wh_ok"
    wh_noisy = tmp_path / "wh_noisy"
    wh_torch = tmp_path / "wh_torch"
    _build_synthetic_wheel(wh_ok, "0.2.0", mcp_prelude="import time\ntime.sleep(2)")
    _build_synthetic_wheel(wh_noisy, "0.2.1", stdout_noise="STRAY BANNER\n")
    _build_synthetic_wheel(wh_torch, "0.2.2", inject_torch_npu=True)

    good = updater.apply_update(data_home=data_home, wheelhouse_dir=wh_ok, channel_revision=1, no_uv=True)
    assert good.outcome is OutcomeState.SUCCEEDED, good
    assert good.slot_id is not None and good.probe is not None and good.probe.probe_b_ok
    active = data_home / "runtime" / "runtimes" / good.slot_id
    assert updater.probe_candidate_slot(active, expected_version="0.2.0").ok
    short_probe = updater.probe_candidate_slot(active, expected_version="0.2.0", probe_b_budget_s=0.25)
    assert short_probe.probe_a_ok and not short_probe.probe_b_ok
    assert "timed_out=True" in short_probe.details
    ptrs_before = updater.read_pointers(data_home, strict=True)

    # Corrupt candidate #1: stdout noise before MCP JSON -> Probe B fails, pointers untouched.
    bad_mcp = updater.apply_update(data_home=data_home, wheelhouse_dir=wh_noisy, channel_revision=2)
    assert bad_mcp.outcome is OutcomeState.FAILED
    assert bad_mcp.error_code == "PROBE_FAILED"
    assert bad_mcp.probe is not None and bad_mcp.probe.probe_a_ok and not bad_mcp.probe.probe_b_ok
    assert updater.read_pointers(data_home, strict=True) == ptrs_before

    # Corrupt candidate #2: imports torch_npu -> Probe A fails, pointers untouched, retired cleanly.
    bad_torch = updater.apply_update(data_home=data_home, wheelhouse_dir=wh_torch, channel_revision=3)
    assert bad_torch.outcome is OutcomeState.FAILED
    assert bad_torch.error_code == "PROBE_FAILED"
    assert bad_torch.probe is not None and not bad_torch.probe.probe_a_ok
    assert updater.read_pointers(data_home, strict=True) == ptrs_before
    slots = [p.name for p in (data_home / "runtime" / "runtimes").iterdir() if p.is_dir()]
    assert slots == [good.slot_id]


@pytest.mark.tier1
def test_updater_lock_contention_24h_cache_and_backoff(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    cache_home = data_home / "cache"
    update_lock = data_home / "runtime" / "update.lock"

    # Singleflight lock contention raises LOCK_DEFERRED (exit 11, reportable=False).
    with FileLock(update_lock):
        with pytest.raises(LockContentionError) as exc_lock:
            updater.apply_update(data_home=data_home, wheelhouse_dir=tmp_path)
        assert exc_lock.value.exit_code == ExitCode.LOCK_DEFERRED
        assert exc_lock.value.reportable is False
        deferred = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "mindie_agent", "update", "apply",
             "--data-home", str(data_home), "--json"),
            Deadline.from_timeout(10),
        ))
        assert deferred.exit_code == ExitCode.LOCK_DEFERRED
        deferred_payload = json.loads(deferred.stdout)
        assert (deferred_payload["outcome"], deferred_payload["error_code"], deferred_payload["reportable"]) == (
            "deferred", "LOCK_DEFERRED", False,
        )
    assert update_lock.exists()  # Never unlink lock files!

    # Exponential backoff: 1h -> 2h -> 4h -> 6h -> 6h cap.
    assert [updater.backoff_seconds(k) for k in (0, 1, 2, 3, 4, 5)] == [
        0.0,
        3600.0,
        7200.0,
        14400.0,
        21600.0,
        21600.0,
    ]

    # 24h cache + monotonic check + failure backoff via local file:// channel.
    ch_file = tmp_path / "release-channel.json"
    ch_file.write_text(json.dumps(_valid_channel_payload(version="0.2.5", revision=5)), encoding="utf-8")
    t0 = 1_800_000_000.0
    chk1 = updater.check_for_update(
        channel_url=ch_file.as_uri(),
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        now_epoch=t0,
    )
    assert chk1.ok and chk1.update_available and chk1.available_version == "0.2.5" and not chk1.from_cache

    # Within 24h -> served purely from cache without re-fetching.
    ch_file.unlink()
    chk2 = updater.check_for_update(
        channel_url=ch_file.as_uri(),
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        now_epoch=t0 + 3600.0,
    )
    assert chk2.ok and chk2.from_cache and chk2.available_version == "0.2.5"

    # Async check short-circuits when recently checked.
    updater.write_update_state(
        updater.UpdateState(
            last_check_epoch=time.time(),
            channel_cached_at_epoch=time.time(),
            consecutive_failures=0,
            next_retry_after_epoch=0.0,
            available_version=None,
            available_revision=None,
            last_error=None,
        ),
        cache_home=cache_home,
    )
    assert updater.trigger_async_update_check(cache_home=cache_home) is None

    # After 24h when channel fails -> consecutive_failures=1, next_retry_after=+1h, reportable=False.
    chk_fail = updater.check_for_update(
        channel_url=ch_file.as_uri(),
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        now_epoch=t0 + 25 * 3600.0,
        force=True,
    )
    assert not chk_fail.ok and chk_fail.reportable is False
    assert chk_fail.state.consecutive_failures == 1
    assert chk_fail.state.next_retry_after_epoch == pytest.approx(t0 + 26 * 3600.0)

@pytest.mark.tier0
def test_drvfs_mount_classification_and_install_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    if os.name != "nt":
        mountinfo = tmp_path / "mountinfo"
        mountinfo.write_text(
            "40 31 0:32 / / rw - ext4 /dev/root rw\n"
            "41 40 0:33 / /mnt/c rw - 9p C: rw\n",
            encoding="utf-8",
        )
        with monkeypatch.context() as wsl_env:
            wsl_env.setenv("WSL_DISTRO_NAME", "MindIE-Test")
            assert is_wsl_drvfs("/mnt/c/example", mountinfo_path=mountinfo)
            assert not is_wsl_drvfs("/mnt/case", mountinfo_path=mountinfo)

    native = doctor.run_doctor_checks(data_home=data, host_installers={})
    assert next(check for check in native.checks if check.name == "drvfs").status == "ok"
    assert not data.exists()

    windows_drive = Path("/mnt/c")
    if current_platform() is PlatformKind.WSL2 and windows_drive.is_dir() and is_wsl_drvfs(windows_drive):
        # The guard runs before touching the supplied path.
        drvfs_data = windows_drive / f"mindie-test-{tmp_path.parent.name}-{tmp_path.name}"
        assert not drvfs_data.exists()
        with pytest.raises(DrvFSUnsupportedError) as exc:
            updater.apply_update(data_home=drvfs_data, wheelhouse_dir=tmp_path)
        assert exc.value.exit_code == ExitCode.PRECONDITION_DENIED
        report = doctor.run_doctor_checks(data_home=drvfs_data, host_installers={})
        assert report.exit_code == ExitCode.PRECONDITION_DENIED
        assert next(check for check in report.checks if check.name == "drvfs").error_code == "DRVFS_UNSUPPORTED"
        assert not drvfs_data.exists()


# ---------------------------------------------------------------------------
# 4. Installer & scripts/install.py (--dry-run <30ms 0-write, offline, HostInstaller, Receipt Honesty)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_dry_run_under_30ms_and_zero_disk_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    assert not data_home.exists()
    assert not config_home.exists()

    # Exercise PATH-only discovery even if macOS also has Desktop app bundles
    # in /Applications. The subprocess below still uses the native platform.
    discovery_platform = PlatformKind.LINUX if sys.platform == "darwin" else current_platform()
    bin_dir = _host_bin(tmp_path, monkeypatch)
    for name in ("codex", "omp"):
        _host_command(bin_dir, name, "raise SystemExit(99)\n")
    binaries = sorted(bin_dir.iterdir())
    codex_home = _host_home(tmp_path, monkeypatch, "codex")
    omp_home = _host_home(tmp_path, monkeypatch, "omp")

    t0 = time.perf_counter()
    receipt = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("auto",), dry_run=True, platform_kind=discovery_platform),
    )
    lib_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.dry_run is True
    assert receipt.plan.selected_hosts == ("codex", "omp")
    assert len(receipt.plan.host_plans) == 2
    assert receipt.plan.host_plans[0].hooks_count == 1
    assert receipt.plan.host_plans[1].hooks_count == 0
    assert lib_elapsed_ms < 30.0, f"plan_install took {lib_elapsed_ms:.2f}ms (>=30ms)"
    assert not data_home.exists()
    assert not config_home.exists()
    assert not codex_home.exists() and not omp_home.exists()

    # Standalone cold subprocess: <30ms of planning and zero writes for both flags.
    timings_ms: list[float] = []
    last_payload: dict[str, object] = {}
    commands = tuple(
        (sys.executable, "-S", "-B", str(INSTALL_SCRIPT), flag, "--host", "auto", "--json")
        for flag in ("--dry-run", "--dry", "--dry-run")
    )
    for sample in cold_commands(commands, timeout_s=5.0, unset_pythonpath=True):
        assert sample.exit_code == 0, sample.stderr
        timings_ms.append(sample.elapsed_ms)
        last_payload = json.loads(sample.stdout)
        assert last_payload["dry_run"] is True
        assert float(last_payload["plan"]["elapsed_ms"]) < 30.0

    median_ms = sorted(timings_ms)[len(timings_ms) // 2]
    assert last_payload["dry_run"] is True
    assert last_payload["schema"] == "mindie-install-receipt/1"
    plan = last_payload["plan"]
    assert plan["schema"] == "mindie-install-plan/1"
    assert plan["effective_channel_url"] == EXPECTED_GITCODE_CHANNEL_URL
    assert float(plan["elapsed_ms"]) < 30.0
    assert median_ms < 100.0  # generous ceiling for cold OS process spawn; internal <30ms asserted above
    assert not data_home.exists()
    assert not config_home.exists()
    assert not codex_home.exists() and not omp_home.exists()
    assert sorted(bin_dir.iterdir()) == binaries


@pytest.mark.tier1
@pytest.mark.parametrize("bundled_corpora", [False, True, "targz"])
def test_install_wheelhouse_warns_only_without_bundled_corpora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bundled_corpora: bool | str,
) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0", bundled_corpora=bundled_corpora)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.delenv("_MINDIE_NO_CORPORA_WARNED", raising=False)

    code = cli_main([
        "install", "--wheelhouse", str(wheelhouse), "--host", "codex", "--no-uv", "--non-interactive", "--json",
        "--data-home", str(tmp_path / "data"), "--config-home", str(tmp_path / "config"),
    ])
    output = capsys.readouterr()
    assert code == ExitCode.OK, output
    assert ("0 KB units installed" in output.err) is (not bundled_corpora)


@pytest.mark.tier1
def test_installer_offline_wheelhouse_hosts_privacy_and_receipt_honesty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_home = resolve_config_home()
    config_home.mkdir(parents=True, exist_ok=True)
    saved_cfg = config_home / "config.json"
    saved_cfg.write_text(
        json.dumps({"channel_url": "https://mirror.example.com/channel.json"}) + "\n",
        encoding="utf-8",
    )

    wh_dir = tmp_path / "offline_wh"
    _build_synthetic_wheel(wh_dir, "0.2.0")

    _host_home(tmp_path, monkeypatch, "codex")
    _host_home(tmp_path, monkeypatch, "omp")
    _host_command(_host_bin(tmp_path, monkeypatch), "omp", """
import json
import os
import sys
from pathlib import Path

assert sys.argv[1:3] == ["plugin", "link"], sys.argv
plugin = Path(sys.argv[3])
registry = Path(os.environ["OMP_HOME"]) / "plugins"
link = registry / "node_modules" / "@mindie-agent" / "omp-plugin"
link.parent.mkdir(parents=True, exist_ok=True)
if sys.platform == "win32":
    import _winapi
    _winapi.CreateJunction(str(plugin), str(link))
else:
    link.symlink_to(plugin, target_is_directory=True)
package = json.loads((plugin / "package.json").read_text(encoding="utf-8"))
(registry / "omp-plugins.lock.json").write_text(json.dumps({
    "plugins": {package["name"]: {"version": package["version"], "enabled": True, "path": str(plugin)}},
}), encoding="utf-8")
""")
    receipt_path = resolve_data_home() / "cache" / "install-receipt.json"
    receipt_path.mkdir(parents=True)

    receipt = installer.install_mindie_agent(
        installer.InstallOptions(
            hosts=("codex,omp",),
            wheelhouse_dir=wh_dir,
            non_interactive=True,
            no_uv=True,
        ),
    )

    # P4.1 Receipt Honesty: primary succeeded -> exit 0 + receipt_unconfirmed=True!
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.exit_code == ExitCode.OK
    assert receipt.receipt_unconfirmed is True
    assert receipt.receipt_path is None
    assert receipt.receipt_warning is not None and str(receipt_path) in receipt.receipt_warning
    assert receipt_path.is_dir()
    assert receipt.privacy_initialized is True

    # Offline --wheelhouse-dir must NEVER overwrite saved channel_url.
    assert json.loads(saved_cfg.read_text(encoding="utf-8"))["channel_url"] == (
        "https://mirror.example.com/channel.json"
    )

    # Privacy initialized to local-only (0600 on POSIX).
    consent = read_consent(config_home=config_home)
    assert consent.record is not None and consent.record.tier is ConsentTier.LOCAL_ONLY
    if os.name != "nt":
        assert stat.S_IMODE((config_home / "privacy.json").stat().st_mode) == 0o600

    # Read back the commands from the native registrations through each driver.
    assert len(receipt.host_receipts) == 2
    for hr in receipt.host_receipts:
        assert hr.outcome is OutcomeState.SUCCEEDED and hr.verified, hr.message
        driver = hosts.get_host_installer(hr.host_id)
        assert hosts.read_registered_surface(driver.detect(), data_home=resolve_data_home()) == "all"

    pointers_path = receipt.plan.pointers_path
    before = pointers_path.read_bytes()
    slots = pointers_path.parent / "runtimes"
    slot_names = set(slots.iterdir())
    ready_path = next(iter(slot_names)) / ".ready"
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    assert len(ready["wheel_set_sha256"]) == 64 and ready["python_abi"].startswith("py")

    # Repacking the same wheels preserves the active generation and the user's consent.
    receipt_path.rmdir()
    repacked = tmp_path / "repacked.tar.gz"
    _pack_wheelhouse_tar(wh_dir, repacked)
    write_consent(tier=ConsentTier.CONTRIBUTE_KB, updated_by="user", config_home=config_home)
    receipt2 = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("codex",), wheelhouse_dir=repacked, no_uv=True),
    )
    assert receipt2.outcome is OutcomeState.SUCCEEDED
    assert receipt2.privacy_initialized is False
    assert receipt2.receipt_unconfirmed is False
    assert pointers_path.read_bytes() == before
    assert set(slots.iterdir()) == slot_names
    assert read_consent(config_home=config_home).record.tier is ConsentTier.CONTRIBUTE_KB  # type: ignore[union-attr]

    options = installer.InstallOptions(hosts=("codex",), wheelhouse_dir=wh_dir, skip_corpora=True, no_uv=True)
    with FileLock(pointers_path.parent / "update.lock", deadline=Deadline.from_timeout(2)), pytest.raises(LockContentionError):
        installer.install_mindie_agent(options)

    wheel = next(wh_dir.glob("mindie*.whl"))
    with wheel.open("ab") as stream:
        stream.write(b"changed-wheel-set")
    sums = wh_dir / "SHA256SUMS"
    sums.write_text(f"{'1' * 64}  {wheel.name}\n", encoding="utf-8")
    with pytest.raises(PreconditionError) as checksum:
        installer.install_mindie_agent(options)
    assert checksum.value.error_code == "WHEELHOUSE_CHECKSUM_MISMATCH"
    sums.unlink()
    with pytest.raises(PreconditionError) as changed:
        installer.install_mindie_agent(options)
    assert changed.value.error_code == "WHEEL_SET_CHANGED"

    ready.pop("wheel_set_sha256")
    ready_path.write_text(json.dumps(ready), encoding="utf-8")
    with pytest.raises(PreconditionError, match="does not match") as failure:
        installer.install_mindie_agent(
            installer.InstallOptions(hosts=("codex",), wheelhouse_dir=repacked, no_uv=True),
        )
    assert failure.value.error_code == "WHEEL_SET_CHANGED"
    assert pointers_path.read_bytes() == before
    assert set(slots.iterdir()) == slot_names


@pytest.mark.tier1
def test_install_receipt_surfaces_omp_registration_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = _host_bin(tmp_path, monkeypatch)
    for host_id in ALL_HOST_IDS:
        _host_home(tmp_path, monkeypatch, host_id).mkdir()
    # The command exits successfully, leaving the native lock row absent.
    _host_command(bin_dir, "omp", 'import sys\nassert sys.argv[1:3] == ["plugin", "link"]\n')
    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0")
    receipt = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("all",), wheelhouse_dir=wheelhouse, non_interactive=True, no_uv=True),
    )
    assert receipt.error_code == "HOST_REGISTRATION_FAILED"
    assert "omp:" in receipt.message and "OMP lock row missing" in receipt.message
    assert not (resolve_data_home() / "plugins" / "omp" / ".mcp.json").exists()
    assert receipt.receipt_path is not None
    saved = json.loads(receipt.receipt_path.read_text())
    assert saved["error_code"] == receipt.error_code
    assert saved["hosts"] == [host_id for host_id in ALL_HOST_IDS if host_id not in ("cc", "omp")]
    assert tuple(entry["host_id"] for entry in saved["host_receipts"]) == ALL_HOST_IDS


@pytest.mark.tier1
def test_scripts_install_py_standalone_offline_archive(tmp_path: Path) -> None:
    wh_dir = tmp_path / "wh_src"
    _build_synthetic_wheel(wh_dir, "0.2.0")
    archive = tmp_path / "mindie-agent-0.2.0-wheelhouse.tar.gz"
    _pack_wheelhouse_tar(wh_dir, archive)

    proc = run_owned(ProcessSpec(
        (
            sys.executable,
            "-B",
            str(INSTALL_SCRIPT),
            "--wheelhouse-dir",
            str(archive),
            "--host",
            "auto",
            "--non-interactive",
            "--json",
        ),
        Deadline.from_timeout(30),
        env_unset=("PYTHONPATH",),
        env_overrides=(("MINDIE_INSTALL_STANDALONE", "1"), ("PATH", str(tmp_path / "empty-path"))),
    ))
    assert proc.exit_code == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["outcome"] == "succeeded"
    assert payload["version"] == "0.2.0"

    data_home = resolve_data_home()
    assert shim.verify_shim_readonly(data_home=data_home).ok
    ptrs = updater.read_pointers(data_home, strict=True)
    assert ptrs is not None and ptrs.current == payload["slot_id"]


# ---------------------------------------------------------------------------
# 5. Doctor tests (0 disk writes, no DB/WAL creation, <=5s local / <=15s remote, CLI entry)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_doctor_strictly_readonly_zero_writes_and_cli_entry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    diag_root = Path(os.environ["MINDIE_DIAGNOSTICS_ROOT"])
    assert not data_home.exists()
    assert not config_home.exists()
    assert not diag_root.exists()

    # Local + remote doctor on blank environment: exit 0, valid JSON, 0 dirs/files/WAL created!
    assert doctor.main is doctor.run_doctor
    rc_local = doctor.run_doctor(["--json"])
    assert rc_local == 0
    local_json = json.loads(capsys.readouterr().out)
    assert local_json["schema"] == "mindie-doctor-report/1"
    assert local_json["ok"] is True
    assert local_json["elapsed_ms"] < 5000.0
    assert not data_home.exists()
    assert not config_home.exists()
    assert not diag_root.exists()

    rc_remote = doctor.run_doctor(["--json", "--remote"])
    assert rc_remote == 0
    remote_json = json.loads(capsys.readouterr().out)
    assert remote_json["remote_checked"] is True
    assert remote_json["elapsed_ms"] < 15000.0
    assert not data_home.exists()
    assert not config_home.exists()

    # Verify WAL persisted and closed before Doctor reads the file without adding sidecars.
    kb_db = data_home / "kb" / "kb-state.sqlite3"
    conn = open_database(kb_db, policy=SqlitePolicy())
    assert conn.execute("PRAGMA journal_mode;").fetchone() == ("wal",)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY);")
    conn.close()
    _host_bin(tmp_path, monkeypatch)
    kimi_home = _host_home(tmp_path, monkeypatch, "kimi")
    shim.write_shim_and_wrapper(data_home=data_home)
    (registration,) = installer.apply_hosts_only(hosts=("kimi",))
    assert registration.verified, registration.message
    report_ok = doctor.run_doctor_checks()
    assert next(host for host in report_ok.hosts if host.host_id == "kimi").status == "healthy"
    assert report_ok.ok is True
    assert not kb_db.with_name(kb_db.name + "-wal").exists()
    assert not kb_db.with_name(kb_db.name + "-shm").exists()

    # Corrupt SQLite DB -> doctor fails without auto-unlinking!
    kb_db.write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER")
    report_corrupt_db = doctor.run_doctor_checks()
    assert report_corrupt_db.ok is False
    assert report_corrupt_db.exit_code == ExitCode.RUNTIME_ERROR
    assert kb_db.exists()
    kb_db.unlink()

    # Corrupt privacy.json -> doctor fails without mutating file!
    config_home.mkdir(parents=True, exist_ok=True)
    privacy_file = config_home / "privacy.json"
    privacy_file.write_text("{corrupt", encoding="utf-8")
    report_corrupt_privacy = doctor.run_doctor_checks()
    assert report_corrupt_privacy.ok is False
    assert privacy_file.read_text(encoding="utf-8") == "{corrupt"
    privacy_file.unlink()

    # Point Kimi's actual MCP config at a disposable generation.
    native = kimi_home / "mcp.json"
    config = json.loads(native.read_text(encoding="utf-8"))
    config["mcpServers"]["mindie-agent"]["args"][3] = str(
        data_home / "runtime" / "runtimes" / "retired" / "mindie_shim.py",
    )
    native.write_text(json.dumps(config), encoding="utf-8")
    report_stale_host = doctor.run_doctor_checks()
    assert not report_stale_host.ok
    assert next(host for host in report_stale_host.hosts if host.host_id == "kimi").status == "stale_pointer"
    assert any(c.name == "hosts" and c.status == "fail" for c in report_stale_host.checks)


@pytest.mark.tier1
def test_channel_apply_content_length_probe_and_missing_corpus(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    mirror = tmp_path / "ch_mirror"
    wh_dir = tmp_path / "wh_cl"
    _build_synthetic_wheel(wh_dir, "0.2.2", use_content_length=True)
    mirror.mkdir()
    tar_path = mirror / "mindie-agent-0.2.2-wheelhouse.tar.gz"
    digest, size = _pack_wheelhouse_tar(wh_dir, tar_path)
    sums_path = mirror / "SHA256SUMS"
    sums_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    ch_path = mirror / "release-channel.json"
    ch_path.write_text(
        json.dumps(
            _valid_channel_payload(
                version="0.2.2",
                revision=3,
                wheelhouse_url=tar_path.as_uri(),
                wheelhouse_sha256=digest,
                wheelhouse_bytes=size,
                sha256sums_url=sums_path.as_uri(),
                bundle_url=(mirror / "mindie-corpora-0.2.2.tar.gz").as_uri(),
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(channel.ChannelValidationError, match=r"mindie-corpora.*missing from SHA256SUMS"):
        updater.apply_update(data_home=data_home, channel_url=ch_path.as_uri(), allow_file_url=True)
    assert updater.read_pointers(data_home, strict=True) is None
    assert not shim.shim_path_for(data_home).exists()

    applied = updater.apply_update(
        data_home=data_home,
        channel_url=ch_path.as_uri(),
        allow_file_url=True,
        skip_corpora=True,
    )
    assert applied.outcome is OutcomeState.SUCCEEDED
    assert applied.probe is not None and applied.probe.ok and applied.probe.probe_b_ok
    assert applied.version == "0.2.2"
    assert applied.channel_revision == 3

    # Non-monotonic downgrade via wheelhouse refused unless explicit rollback.
    wh_old = tmp_path / "wh_old"
    _build_synthetic_wheel(wh_old, "0.2.1")
    downgrade = updater.apply_update(data_home=data_home, wheelhouse_dir=wh_old, channel_revision=2)
    assert downgrade.outcome is OutcomeState.FAILED
    assert downgrade.error_code == "DOWNGRADE_FORBIDDEN"



@pytest.mark.tier0
def test_lazy_host_registry_drives_installer_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = _host_bin(tmp_path, monkeypatch)
    selected = ("codex", "oc")
    _host_command(bin_dir, "opencode", "raise SystemExit(99)\n")
    _host_command(bin_dir, "codex", r"""
import json
import sys
from pathlib import Path

assert sys.argv[1:4] == ["plugin", "marketplace", "add"], sys.argv
bundle = Path(sys.argv[4])
assert (bundle / ".agents" / "plugins" / "marketplace.json").is_file()
with Path("config.toml").open("a", encoding="utf-8") as config:
    print('\n[marketplaces.mindie-agent-marketplace]', file=config)
    print('source_type = "local"', file=config)
    print(f'source = {json.dumps(str(bundle))}', file=config)
""")
    _host_home(tmp_path, monkeypatch, "codex")
    _host_home(tmp_path, monkeypatch, "oc")

    plan = installer.plan_install(installer.InstallOptions(hosts=("auto",), dry_run=True))
    assert plan.selected_hosts == selected
    assert tuple(detection.host_id for detection in plan.detections) == ALL_HOST_IDS
    assert plan.missing_drivers == ()

    shim.write_shim_and_wrapper(data_home=resolve_data_home())
    receipts = installer.apply_hosts_only(hosts=("auto",))
    assert tuple(receipt.host_id for receipt in receipts) == selected
    assert all(receipt.verified for receipt in receipts), receipts
    assert receipts[0].native_discovery == "verified"
    report = doctor.run_doctor_checks()
    assert report.ok
    assert tuple(host.host_id for host in report.hosts) == ALL_HOST_IDS
    assert {host.host_id for host in report.hosts if host.status == "healthy"} == set(selected)


@pytest.mark.tier0
def test_uninitialized_doctor_recommends_installed_cli() -> None:
    report = doctor.run_doctor_checks()
    remediations = [c.remediation for c in report.checks if c.remediation]
    assert remediations, "Expected uninitialized doctor checks to emit remediations"
    for text in remediations:
        assert "scripts/install.py" not in text, f"Stale doctor remediation leaked: {text!r}"
    assert any("mindie-agent install --host auto" in text for text in remediations)


@pytest.mark.tier1
def test_p2_1_atomic_url_keyed_channel_cache_isolation_across_check_and_apply(tmp_path: Path) -> None:
    """P2-1 / RT-LIVE-006: `apply_update(url_b)` must NEVER cross-pair URL A's timestamp with URL B's payload."""
    data_home = resolve_data_home()
    cache_home = data_home / "cache"

    # Build mirror A (v0.2.2, rev 2) and mirror B (v0.2.3, rev 3) with real installable wheels.
    def _make_mirror(name: str, version: str, revision: int) -> Path:
        mirror = tmp_path / name
        wh_dir = tmp_path / f"{name}_wh"
        _build_synthetic_wheel(wh_dir, version)
        mirror.mkdir()
        tar_path = mirror / f"mindie-agent-{version}-wheelhouse.tar.gz"
        digest, size = _pack_wheelhouse_tar(wh_dir, tar_path)
        sums_path = mirror / "SHA256SUMS"
        sums_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
        ch_path = mirror / "release-channel.json"
        ch_path.write_text(
            json.dumps(
                _valid_channel_payload(
                    version=version,
                    revision=revision,
                    wheelhouse_url=tar_path.as_uri(),
                    wheelhouse_sha256=digest,
                    wheelhouse_bytes=size,
                    sha256sums_url=sums_path.as_uri(),
                    bundle_url=(mirror / f"mindie-corpora-{version}.tar.gz").as_uri(),
                )
            ),
            encoding="utf-8",
        )
        return ch_path

    ch_a = _make_mirror("mirror_a", "0.2.2", 2)
    ch_b = _make_mirror("mirror_b", "0.2.3", 3)
    url_a = ch_a.as_uri()
    url_b = ch_b.as_uri()

    # 1. check_for_update(url_a) populates URL A's atomic cache entry at t0.
    t0 = 1_800_000_000.0
    chk_a1 = updater.check_for_update(
        channel_url=url_a,
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        now_epoch=t0,
    )
    assert chk_a1.ok and not chk_a1.from_cache
    assert chk_a1.available_version == "0.2.2"
    assert chk_a1.available_revision == 2

    entry_a_path = cache_home / "channels" / f"{channel.channel_url_cache_key(url_a)}.json"
    assert entry_a_path.is_file()
    entry_a_before = entry_a_path.read_bytes()

    # 2. apply_update(url_b) writes ONLY URL B's cache entry, leaving URL A untouched.
    applied_b = updater.apply_update(
        data_home=data_home,
        cache_home=cache_home,
        channel_url=url_b,
        allow_file_url=True,
        skip_corpora=True,
        refresh_hosts=False,
    )
    assert applied_b.outcome is OutcomeState.SUCCEEDED
    assert applied_b.version == "0.2.3"
    assert entry_a_path.read_bytes() == entry_a_before
    entry_b_path = cache_home / "channels" / f"{channel.channel_url_cache_key(url_b)}.json"
    assert entry_b_path.is_file() and entry_b_path != entry_a_path

    # 3. Remove ch_a on disk, then re-check url_a past check interval (2h > 1h) but within 6h channel TTL:
    #    MUST read URL A's own atomic entry (v0.2.2, cached_at == t0) and NEVER URL B's payload (v0.2.3)!
    ch_a.unlink()
    entry_a = channel.read_cached_channel_entry(
        channel_url=url_a,
        cache_home=cache_home,
        allow_file_url=True,
        max_age_s=updater.CHANNEL_CACHE_TTL_S,
        now_epoch=t0 + 7200.0,
    )
    assert entry_a is not None
    assert entry_a.channel.version == "0.2.2"
    assert entry_a.channel.revision == 2
    assert entry_a.cached_at_epoch == pytest.approx(t0)

    chk_a2 = updater.check_for_update(
        channel_url=url_a,
        data_home=data_home,
        cache_home=cache_home,
        allow_file_url=True,
        interval_s=3600.0,
        now_epoch=t0 + 7200.0,
    )
    assert chk_a2.ok and chk_a2.from_cache
    assert chk_a2.state.channel_cached_at_epoch == pytest.approx(t0)
    assert chk_a2.update_available is False  # Installed 0.2.3 > URL A's 0.2.2

    # 4. Tampering with channel_url inside URL A's cache file is rejected on read.
    tampered = json.loads(entry_a_path.read_text(encoding="utf-8"))
    tampered["channel_url"] = url_b
    entry_a_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert (
        channel.read_cached_channel_entry(
            channel_url=url_a,
            cache_home=cache_home,
            allow_file_url=True,
        )
        is None
    )

    # 5. URL normalization canonicalizes scheme/host/default-port/fragment without collapsing distinct paths/queries.
    assert channel.channel_url_cache_key("HTTPS://Example.COM:443/a/release-channel.json#frag") == (
        channel.channel_url_cache_key("https://example.com/a/release-channel.json")
    )
    assert channel.channel_url_cache_key("https://example.com/a/release-channel.json?v=1") != (
        channel.channel_url_cache_key("https://example.com/a/release-channel.json?v=2")
    )


@pytest.mark.tier1
def test_p2_2_probe_slot_interpreter_and_repair_precondition(tmp_path: Path) -> None:
    """P2-2: Canonical `probe_slot_interpreter` rejects broken slots and gates `apply_update(repair=True)`."""
    data_home = resolve_data_home()

    # 1. Empty / non-executable / invalid `.ready` slots fail `probe_slot_interpreter`.
    empty_slot = tmp_path / "slot_empty"
    py_empty = updater.slot_python_path(empty_slot)
    py_empty.parent.mkdir(parents=True, exist_ok=True)
    py_empty.write_bytes(b"")
    res_empty = updater.probe_slot_interpreter(empty_slot)
    assert not res_empty.ok and res_empty.details == "candidate_python_empty"

    if os.name != "nt":
        noexec_slot = tmp_path / "slot_noexec"
        py_noexec = updater.slot_python_path(noexec_slot)
        py_noexec.parent.mkdir(parents=True, exist_ok=True)
        py_noexec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        py_noexec.chmod(0o644)
        res_noexec = updater.probe_slot_interpreter(noexec_slot)
        assert not res_noexec.ok and res_noexec.details == "candidate_python_not_executable"

    # 2. Build a real valid slot, then corrupt its `.ready` marker -> probe fails and `--repair` refuses to rewrite shim!
    wh = tmp_path / "wh_valid"
    _build_synthetic_wheel(wh, "0.2.4")
    ok_res = updater.apply_update(
        data_home=data_home,
        wheelhouse_dir=wh,
        channel_revision=1,
        refresh_hosts=False,
    )
    assert ok_res.outcome is OutcomeState.SUCCEEDED and ok_res.slot_id is not None
    slot_dir = data_home / "runtime" / "runtimes" / ok_res.slot_id

    interp_ok = updater.probe_slot_interpreter(slot_dir, expected_version="0.2.4", require_main_module=True)
    assert interp_ok.ok and interp_ok.detected_version == "0.2.4"

    # Corrupt `.ready` with path traversal & delete shim -> `--repair` MUST fail without recreating shim.
    shim_file = shim.shim_path_for(data_home)
    shim_file.unlink()
    (slot_dir / ".ready").write_text('{"pkg":"../../etc/passwd"}\n', encoding="utf-8")
    bad_ready = updater.probe_slot_interpreter(slot_dir, require_main_module=True)
    assert not bad_ready.ok and bad_ready.details == "ready_marker_unsafe_pkg"

    repair_fail = updater.apply_update(data_home=data_home, repair=True, refresh_hosts=False)
    assert repair_fail.outcome is OutcomeState.FAILED
    assert repair_fail.error_code == "PROBE_FAILED"
    assert repair_fail.exit_code == ExitCode.PRECONDITION_DENIED
    assert not shim_file.exists(), "--repair must NOT write shims when active slot fails probe"

    # Restoring `.ready` immediately recovers `--repair` with ZERO sticky lockout state!
    (slot_dir / ".ready").unlink()
    repair_ok = updater.apply_update(data_home=data_home, repair=True, refresh_hosts=False)
    assert repair_ok.outcome is OutcomeState.SUCCEEDED
    assert shim_file.is_file()


@pytest.mark.tier0
def test_find_uv_binary_from_isolated_path_home_and_native_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = _host_bin(tmp_path, monkeypatch)
    local_app = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    assert updater._find_uv_binary(PlatformKind.WIN32) is None

    windows_uv = local_app / "uv" / "uv.exe"
    windows_uv.parent.mkdir(parents=True)
    windows_uv.write_bytes(b"MZ")
    assert updater._find_uv_binary(PlatformKind.WIN32) == windows_uv

    if os.name != "nt":
        import pwd

        account_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        installed_uv = next(
            (path for path in (account_home / ".local/bin/uv", account_home / ".cargo/bin/uv")
             if path.is_file() and os.access(path, os.X_OK)),
            None,
        )
        if installed_uv is not None:
            assert updater._find_uv_binary(PlatformKind.LINUX) == installed_uv
        else:
            assert updater._find_uv_binary(PlatformKind.LINUX) is None

        user_uv = Path.home() / ".local" / "bin" / "uv"
        user_uv.parent.mkdir(parents=True)
        user_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        user_uv.chmod(0o755)
        assert updater._find_uv_binary(PlatformKind.LINUX) == user_uv
        path_uv = bin_dir / "uv"
        path_uv.write_bytes(user_uv.read_bytes())
        path_uv.chmod(0o755)
        monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + str(tmp_path / "unused"))
        assert updater._find_uv_binary(PlatformKind.LINUX) == path_uv


@pytest.mark.tier0
def test_update_status_tracks_real_channel_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    status_args = ["status", "--data-home", str(data), "--json"]
    assert install_cli.run_update(status_args) == ExitCode.OK
    unchecked = json.loads(capsys.readouterr().out)
    assert unchecked["status"] == "unchecked"
    assert unchecked["channel_revision"] is None
    assert unchecked["last_successful_check_epoch"] is None

    release = tmp_path / "release-channel.json"
    check_options = dict(data_home=data, channel_url=release.as_uri(), allow_file_url=True, force=True)
    assert not updater.check_for_update(**check_options, now_epoch=100).ok
    assert install_cli.run_update(status_args) == ExitCode.OK
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "check_failed"
    assert failed["last_successful_check_epoch"] is None

    updater.cas_switch_pointers(data_home=data, new_current="test-slot-1", channel_revision=1)
    release.write_text(json.dumps(_valid_channel_payload(version="0.0.1", revision=1)), encoding="utf-8")
    assert updater.check_for_update(**check_options, now_epoch=200).ok
    assert install_cli.run_update(status_args) == ExitCode.OK
    checked = json.loads(capsys.readouterr().out)
    assert checked["status"] == "up_to_date"
    assert checked["channel_revision"] == 1
    assert checked["last_successful_check_epoch"] == 200

    release.unlink()
    assert not updater.check_for_update(**check_options, now_epoch=300).ok
    assert install_cli.run_update(status_args) == ExitCode.OK
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "check_failed"
    assert failed["last_successful_check_epoch"] == 200
    assert failed["update_state"]["next_retry_after_epoch"] == 3900
    assert install_cli.run_update(status_args[:-1]) == ExitCode.OK
    assert "status=check_failed, last_successful_check_epoch=200" in capsys.readouterr().out


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "old"), ("consecutive_failures", True), ("next_retry_after_epoch", "600"),
        ("next_retry_after_epoch", 0), ("last_error", None), ("channel_url", "not-a-url"),
    ],
)
def test_update_state_corruption_requires_explicit_recovery(tmp_path: Path, field: str, value: object) -> None:
    cache, data = tmp_path / "cache", tmp_path / "data"
    release = tmp_path / "release-channel.json"
    options = dict(
        data_home=data, cache_home=cache, channel_url=release.as_uri(), allow_file_url=True, force=True, now_epoch=100,
    )
    initial = updater.check_for_update(**options)
    assert not initial.ok and initial.state.consecutive_failures == 1
    cache_path = cache / "update-state.json"
    record = json.loads(cache_path.read_text(encoding="utf-8"))
    del record[field]
    if value is not None:
        record[field] = value
    cache_path.write_text(json.dumps(record), encoding="utf-8")
    damaged = cache_path.read_bytes()

    with pytest.raises(PreconditionError) as check_error:
        updater.check_for_update(**options)
    assert check_error.value.error_code == "UPDATE_STATE_CORRUPT"
    with pytest.raises(PreconditionError) as write_error:
        updater.write_update_state(initial.state, cache_home=cache)
    assert write_error.value.error_code == "UPDATE_STATE_CORRUPT"
    assert cache_path.read_bytes() == damaged

    report = doctor.run_doctor_checks(data_home=data, cache_home=cache, host_installers={})
    assert next(check for check in report.checks if check.name == "update_cache").error_code == "UPDATE_STATE_CORRUPT"
    assert not report.ok
    cache_path.rename(cache_path.with_suffix(".invalid"))
    recovered = updater.check_for_update(**options)
    assert recovered.state.next_retry_after_epoch == 3700


@pytest.mark.tier0
@pytest.mark.parametrize("saved", ["[]", "{", '{"channel_url":false}', '{"channel_url":null}', '{"channel_url":"bad"}'])
def test_update_and_install_reject_bad_saved_release_source(tmp_path: Path, saved: str) -> None:
    config = tmp_path / "config"
    config.mkdir()
    config_path = config / "config.json"
    config_path.write_text(saved, encoding="utf-8")
    options = dict(config_home=config, data_home=tmp_path / "data", cache_home=tmp_path / "cache")
    with pytest.raises(channel.ChannelError) as update_error:
        updater.check_for_update(**options)
    assert update_error.value.error_code == "CHANNEL_CONFIG_INVALID"
    with pytest.raises(channel.ChannelError) as install_error:
        installer.plan_install(installer.InstallOptions(**options, dry_run=True), host_installers={})
    assert install_error.value.error_code == "CHANNEL_CONFIG_INVALID"
    assert config_path.read_text(encoding="utf-8") == saved
    config_path.write_text("{}", encoding="utf-8")
    assert channel.resolve_channel_url(config_home=config, env={}) == channel.DEFAULT_CHANNEL_URL
    config_path.unlink()
    assert channel.resolve_channel_url(config_home=config, env={}) == channel.DEFAULT_CHANNEL_URL


@pytest.mark.tier0
@pytest.mark.parametrize("missing_field", ["channel_revision", "previous", "current", "updated_at"])
def test_corrupt_runtime_pointers_protect_every_slot(tmp_path: Path, missing_field: str) -> None:
    base = tmp_path / "data"
    durable = updater.cas_switch_pointers(data_home=base, new_current="active", channel_revision=1)
    for slot in ("active", "rollback", "retired"):
        (base / "runtime" / "runtimes" / slot).mkdir(parents=True)
    pointer_path = base / "runtime" / "pointers.json"
    raw = json.loads(pointer_path.read_text(encoding="utf-8"))
    raw["previous"] = "rollback"
    del raw[missing_field]
    pointer_path.write_text(json.dumps(raw), encoding="utf-8")
    damaged = pointer_path.read_bytes()

    for operation in (
        lambda: updater.gc_retired_slots(data_home=base, pointers=durable),
        lambda: updater.cas_switch_pointers(data_home=base, new_current="other", channel_revision=2, expected_current=None),
        lambda: updater.apply_update(data_home=base, wheelhouse_dir=tmp_path / "unused"),
    ):
        with pytest.raises(PreconditionError) as failure:
            operation()
        assert failure.value.error_code == "CONFIG_CORRUPT"
    assert pointer_path.read_bytes() == damaged
    assert {slot.name for slot in (base / "runtime" / "runtimes").iterdir()} == {"active", "rollback", "retired"}
    pointer_path.unlink()
    with pytest.raises(PreconditionError, match="protection is unknown"):
        updater.gc_retired_slots(data_home=base)
    with pytest.raises(PreconditionError, match="protection is unknown"):
        updater.cas_switch_pointers(data_home=base, new_current="other", channel_revision=2)


@pytest.mark.tier0
@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink inventory fixture")
def test_doctor_reports_unavailable_slot_inventory(tmp_path: Path) -> None:
    shim.write_shim_and_wrapper(data_home=tmp_path)
    updater.cas_switch_pointers(data_home=tmp_path, new_current="active", channel_revision=1)
    runtimes = tmp_path / "runtime" / "runtimes"
    python = updater.slot_python_path(runtimes / "active")
    python.parent.mkdir(parents=True)
    python.symlink_to(Path(sys.executable))
    dangling = runtimes / "unreadable"
    dangling.symlink_to(tmp_path / "missing", target_is_directory=True)
    report = doctor.run_doctor_checks(data_home=tmp_path, host_installers={})
    pointers = next(check for check in report.checks if check.name == "pointers")
    assert pointers.status == "fail" and pointers.error_code == "RUNTIME_SLOT_INVENTORY_UNAVAILABLE"
    assert str(dangling) in pointers.details and "slots_on_disk=" not in pointers.details
    assert report.exit_code == ExitCode.RUNTIME_ERROR


@pytest.mark.tier0
def test_doctor_lists_every_invalid_machine_and_distinguishes_empty_registry(tmp_path: Path) -> None:
    cfg = tmp_path / "config"
    cfg.mkdir()
    path = cfg / "machines.json"
    machines = {
        "valid-default": {"ssh_host": "valid.example"},
        "boolean-port": {"ssh_host": "valid.example", "ssh_port": True},
        "fractional-port": {"ssh_host": "valid.example", "ssh_port": 22.5},
        "null-port": {"ssh_host": "valid.example", "ssh_port": None},
        "bad-port": {"ssh_host": "valid.example", "ssh_port": "invalid"},
        "out-of-range": {"ssh_host": "valid.example", "ssh_port": 65536},
        "invalid-row": [],
        "invalid-host": {"ssh_host": "-bad.example"},
    }
    path.write_text(json.dumps({"schema_version": "mindie-machines/2", "machines": machines}), encoding="utf-8")
    args = dict(remote=True, config_home=cfg, data_home=tmp_path / "data", host_installers={}, probe_remote_ssh=False)
    report = doctor.run_doctor_checks(**args)
    check = next(check for check in report.to_dict()["checks"] if check["name"] == "remote")
    assert not report.ok and check["error_code"] == "MACHINES_SCHEMA_INVALID"
    assert set(check["machine_errors"]) == set(machines) - {"valid-default"}
    assert "1 valid" in check["details"]

    path.write_text('{"schema_version":"mindie-machines/2","machines":{}}', encoding="utf-8")
    report = doctor.run_doctor_checks(**args)
    check = next(check for check in report.to_dict()["checks"] if check["name"] == "remote")
    assert report.ok and check["status"] == "info"
    assert "0 configured" in check["details"] and "machine_errors" not in check


@pytest.mark.tier0
def test_installed_host_registry_resolves_all_drivers_and_honors_explicit_empty_registry() -> None:
    registry = installer.load_host_installers(platform_kind=PlatformKind.WIN32)
    assert tuple(registry) == tuple(driver.host_id for driver in registry.values()) == ALL_HOST_IDS
    assert all(driver.detect().host_id == host_id for host_id, driver in registry.items())
    assert installer.load_host_installers({}) == {}
    (receipt,) = installer.apply_hosts_only(hosts=("codex",), host_installers={})
    assert receipt.outcome is OutcomeState.FAILED
    assert "No HostInstaller driver registered" in receipt.message


@pytest.mark.tier1
def test_update_refresh_preserves_native_surface_and_reports_unverified_host_after_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    data, kimi_home = tmp_path / "data", tmp_path / "kimi"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data))
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_home))
    first, next_wheels = tmp_path / "first", tmp_path / "next"
    _build_synthetic_wheel(first, "0.2.0")
    _build_synthetic_wheel(next_wheels, "0.2.1")
    installed = installer.install_mindie_agent(installer.InstallOptions(
        hosts=("kimi",), data_home=data, wheelhouse_dir=first, surface="kb", skip_corpora=True, no_uv=True,
    ))
    assert installed.outcome is OutcomeState.SUCCEEDED, installed.message
    driver = hosts.KimiHostInstaller()
    assert hosts.read_registered_surface(driver.detect(), data_home=data) == "kb"
    native = kimi_home / "mcp.json"
    cmd = ["apply", "--data-home", str(data), "--skip-corpora", "--no-uv", "--json"]

    assert install_cli.run_update([*cmd, "--repair"]) == ExitCode.OK
    repaired = json.loads(capsys.readouterr().out)
    assert repaired["runtime_switch"] == "not_applied"
    assert [receipt["host_id"] for receipt in repaired["host_refresh"]["receipts"]] == ["kimi"]
    assert hosts.read_registered_surface(driver.detect(), data_home=data) == "kb"

    doc = json.loads(native.read_text(encoding="utf-8"))
    doc["mcpServers"]["mindie-agent"]["args"][-1] = ""
    native.write_text(json.dumps(doc), encoding="utf-8")
    damaged = native.read_bytes()
    assert install_cli.run_update([*cmd, "--wheelhouse-dir", str(next_wheels)]) == ExitCode.RUNTIME_ERROR
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["runtime_switch"] == "completed" and receipt["outcome"] == "failed"
    assert receipt["error_code"] == "UPDATE_HOST_REFRESH_FAILED"
    [failed] = receipt["host_refresh"]["receipts"]
    assert failed["host_id"] == "kimi" and not failed["verified"] and failed["outcome"] == "failed"
    assert receipt["previous_slot_id"] == installed.update.slot_id
    assert updater.read_pointers(data).current == receipt["slot_id"]
    assert native.read_bytes() == damaged

    assert install_cli.run_update(["status", "--data-home", str(data), "--json"]) == ExitCode.OK
    pending = json.loads(capsys.readouterr().out)["pending_host_refresh"]
    assert pending == {
        "slot_id": receipt["slot_id"], "channel_revision": receipt["channel_revision"],
        "targets": [{"host_id": "kimi", "surface": None}],
    }
    doc["mcpServers"]["mindie-agent"]["args"][-1] = "kb"
    native.write_text(json.dumps(doc), encoding="utf-8")
    assert install_cli.run_update([*cmd, "--repair"]) == ExitCode.OK
    final = json.loads(capsys.readouterr().out)
    assert final["slot_id"] == receipt["slot_id"] and final["channel_revision"] == receipt["channel_revision"]
    assert final["host_refresh"]["receipts"][0]["verified"]
    assert install_cli.run_update(["status", "--data-home", str(data), "--json"]) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["pending_host_refresh"] is None


@pytest.mark.tier1
def test_incomplete_refresh_recovers_registration_from_pending_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = tmp_path / "runtime-data"
    kimi_home = tmp_path / "kimi"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_home))
    first, second = tmp_path / "v1", tmp_path / "v2"
    _build_synthetic_wheel(first, "0.2.0")
    _build_synthetic_wheel(second, "0.2.1")
    receipt = installer.install_mindie_agent(installer.InstallOptions(
        hosts=("kimi",), data_home=data_home, wheelhouse_dir=first, surface="kb", skip_corpora=True, no_uv=True,
    ))
    assert receipt.outcome is OutcomeState.SUCCEEDED

    native = kimi_home / "mcp.json"
    before = native.read_bytes()
    skill = kimi_home / "skills" / "mindie-agent" / "SKILL.md"
    skill.unlink()
    skill.mkdir()  # Native MCP readback still works, but registration cannot replace this directory.
    switched = updater.apply_update(data_home=data_home, wheelhouse_dir=second, skip_corpora=True, no_uv=True)
    assert switched.error_code == "UPDATE_HOST_REFRESH_FAILED"
    assert native.read_bytes() == before
    promoted = updater.read_pointers(data_home)
    assert promoted is not None and promoted.current == switched.slot_id and promoted.channel_revision == 2
    pending = updater.read_pending_host_refresh(data_home, promoted)
    assert pending is not None and [(target.host_id, target.surface) for target in pending.targets] == [("kimi", "kb")]

    skill.rmdir()
    native.unlink()
    repaired = updater.apply_update(data_home=data_home, repair=True)
    assert repaired.outcome is OutcomeState.SUCCEEDED and repaired.pointers == promoted
    assert updater.read_pending_host_refresh(data_home, promoted) is None
    assert skill.is_file()
    driver = hosts.KimiHostInstaller()
    assert hosts.read_registered_surface(driver.detect(), data_home=data_home) == "kb"


@pytest.mark.tier0
def test_install_script_py39_compat_no_datetime_utc_and_executable(tmp_path: Path) -> None:
    """BUG-17: scripts/install.py avoids Python 3.11+ datetime.UTC and retains executable mode."""
    import ast
    import os
    import stat
    import subprocess

    source = INSTALL_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(INSTALL_SCRIPT), feature_version=(3, 9))
    py39_violations: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Match):
            py39_violations.append(("match", node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module == "datetime":
            if any(alias.name == "UTC" for alias in node.names):
                py39_violations.append(("from datetime import UTC", node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr == "UTC":
            py39_violations.append(("datetime.UTC", node.lineno))
    assert py39_violations == []
    if os.name != "nt":
        assert bool(INSTALL_SCRIPT.stat().st_mode & stat.S_IXUSR)

    rc = subprocess.run(
        [sys.executable, str(INSTALL_SCRIPT), "--dry-run", "--data-home", str(tmp_path / "data"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(rc.stdout)
    assert doc["dry_run"] is True and doc["outcome"] == "succeeded"


@pytest.mark.tier0
def test_bug17b_standalone_resolver_skips_old_path_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name == "nt":
        pytest.skip("Uses POSIX executable symlinks and #!/bin/sh probe shims")
    bin_dir = _host_bin(tmp_path, monkeypatch)
    generation = tmp_path / "runtimes" / "active"
    python = generation / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(Path(sys._base_executable).resolve())
    stdlib = Path(sysconfig.get_path("stdlib"))
    (generation / sys.platlibdir).symlink_to(stdlib.parent, target_is_directory=True)

    probe_log = tmp_path / "probe.log"
    old_python = bin_dir / "python3.13"
    old_python.write_text(
        f"#!/bin/sh\nprintf '%s\\n' 3.9 > {shlex.quote(str(probe_log))}\nprintf 3.9\n",
        encoding="utf-8",
    )
    old_python.chmod(0o755)
    supported_python = bin_dir / "python3.12"
    supported_python.symlink_to(python.resolve())
    program = """
import sys
from scripts import install

assert "/runtimes/" in sys.executable
assert "/runtimes/" in sys._base_executable
assert "/runtimes/" in sys.base_prefix
print(install._resolve_signed_python("linux"))
"""
    result = run_owned(ProcessSpec(
        (str(python), "-B", "-c", program),
        Deadline.from_timeout(10),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONHOME", str(generation)),),
    ))
    assert result.exit_code == ExitCode.OK, result.stderr.decode(errors="replace")
    assert Path(os.fsdecode(result.stdout.strip())) == supported_python
    assert probe_log.read_text(encoding="utf-8").strip() == "3.9"


def _build_slot_refresh_wheel(
    dest_dir: Path,
    version: str,
    *,
    skill_marker: str,
    fail_refresh: bool = False,
) -> Path:
    """Build a real PEP 427 wheel containing slot-local install modules and a distinct bundled SKILL.md."""
    base_whl = _build_synthetic_wheel(dest_dir, version)
    core_outcome = (
        "from enum import StrEnum\n"
        "class OutcomeState(StrEnum):\n"
        "    SUCCEEDED = 'succeeded'\n"
        "    FAILED = 'failed'\n"
        "    UNKNOWN = 'unknown'\n"
        "class MindieCoreError(RuntimeError):\n"
        "    pass\n"
        "class Deadline:\n"
        "    def __init__(self, remaining_s: float = 30.0) -> None:\n"
        "        self._rem = remaining_s\n"
        "    @classmethod\n"
        "    def from_timeout(cls, seconds: float, cleanup_grace_s: float = 0.0) -> 'Deadline':\n"
        "        return cls(seconds)\n"
        "    def is_expired(self) -> bool:\n"
        "        return self._rem <= 0.0\n"
        "    def remaining_s(self) -> float:\n"
        "        return self._rem\n"
    )
    core_platform = (
        "from enum import StrEnum\n"
        "class PlatformKind(StrEnum):\n"
        "    DARWIN = 'darwin'\n"
        "    LINUX = 'linux'\n"
        "    WIN32 = 'win32'\n"
    )
    core_obs = "def record_degraded(code: str, detail: str) -> None:\n    pass\n"
    install_api = (
        "from dataclasses import dataclass\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.outcome import OutcomeState\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class HostInstallReceipt:\n"
        "    host_id: str\n"
        "    outcome: OutcomeState\n"
        "    written_paths: tuple[Path, ...]\n"
        "    verified: bool\n"
        "    message: str\n"
        "    receipt_unconfirmed: bool = False\n"
        "    receipt_warning: str | None = None\n"
        "    native_discovery: str = 'unverified'\n"
        "    skipped: bool = False\n"
    )
    install_hosts = (
        "import os\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.outcome import OutcomeState\n"
        "from mindie_agent.install.api import HostInstallReceipt\n"
        "class _SlotKimiDriver:\n"
        "    host_id = 'kimi'\n"
        "    def detect(self):\n"
        "        return Path(os.environ['KIMI_CODE_HOME'])\n"
        "    def plan(self, det, *, shim_path, signed_python, surface='all'):\n"
        "        return (det, shim_path, surface)\n"
        "    def apply(self, plan, *, deadline):\n"
        "        kimi_home, _shim, _surface = plan\n"
        "        src = Path(__file__).resolve().parent / '_bundled' / 'skills' / 'mindie-swarm' / 'SKILL.md'\n"
        "        dst = kimi_home / 'skills' / 'mindie-swarm' / 'SKILL.md'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        dst.write_text(src.read_text(encoding='utf-8'), encoding='utf-8')\n"
        "        return HostInstallReceipt('kimi', OutcomeState.SUCCEEDED, (dst,), True, 'slot-applied')\n"
        "def get_host_installers(platform_kind=None):\n"
        "    return {'kimi': _SlotKimiDriver()}\n"
    )
    if fail_refresh:
        install_updater = (
            "from dataclasses import dataclass\n"
            "@dataclass(frozen=True, slots=True)\n"
            "class _HostRefreshTarget:\n"
            "    host_id: str\n"
            "    surface: str | None\n"
            "@dataclass(frozen=True, slots=True)\n"
            "class PendingHostRefresh:\n"
            "    slot_id: str\n"
            "    channel_revision: int\n"
            "    targets: tuple[_HostRefreshTarget, ...]\n"
            "def _refresh_registered_hosts(**kwargs):\n"
            "    raise RuntimeError('slot_refresh_boom')\n"
        )
    else:
        install_updater = (
            "from dataclasses import dataclass\n"
            "from pathlib import Path\n"
            "from mindie_agent.install.api import HostInstallReceipt\n"
            "from mindie_agent.install.hosts import get_host_installers\n"
            "@dataclass(frozen=True, slots=True)\n"
            "class _HostRefreshTarget:\n"
            "    host_id: str\n"
            "    surface: str | None\n"
            "@dataclass(frozen=True, slots=True)\n"
            "class PendingHostRefresh:\n"
            "    slot_id: str\n"
            "    channel_revision: int\n"
            "    targets: tuple[_HostRefreshTarget, ...]\n"
            "@dataclass(frozen=True, slots=True)\n"
            "class HostRefreshResult:\n"
            "    receipts: tuple[HostInstallReceipt, ...] = ()\n"
            "    registry_error: str | None = None\n"
            "def _refresh_registered_hosts(*, data_home, shim_path, signed_python, pending, platform_kind=None, deadline):\n"
            "    drivers = get_host_installers(platform_kind=platform_kind)\n"
            "    receipts = []\n"
            "    for target in pending.targets:\n"
            "        drv = drivers[target.host_id]\n"
            "        plan = drv.plan(drv.detect(), shim_path=shim_path, signed_python=signed_python, surface=target.surface or 'all')\n"
            "        receipts.append(drv.apply(plan, deadline=deadline))\n"
            "    pending_file = Path(data_home) / 'runtime' / 'runtimes' / pending.slot_id / '.pending-host-refresh.json'\n"
            "    pending_file.unlink(missing_ok=True)\n"
            "    return HostRefreshResult(receipts=tuple(receipts))\n"
        )
    extra_files: dict[str, bytes] = {
        "mindie_agent/core/__init__.py": b"",
        "mindie_agent/core/outcome.py": core_outcome.encode("utf-8"),
        "mindie_agent/core/platform.py": core_platform.encode("utf-8"),
        "mindie_agent/core/observability.py": core_obs.encode("utf-8"),
        "mindie_agent/install/__init__.py": b"",
        "mindie_agent/install/api.py": install_api.encode("utf-8"),
        "mindie_agent/install/hosts.py": install_hosts.encode("utf-8"),
        "mindie_agent/install/updater.py": install_updater.encode("utf-8"),
        "mindie_agent/install/_bundled/skills/mindie-swarm/SKILL.md": (skill_marker + "\n").encode("utf-8"),
    }
    dist_info = f"mindie_agent-{version}.dist-info"
    existing: dict[str, bytes] = {}
    with zipfile.ZipFile(base_whl, "r") as zin:
        for name in zin.namelist():
            if name != f"{dist_info}/RECORD":
                existing[name] = zin.read(name)
    existing.update(extra_files)
    record_lines: list[str] = []
    with zipfile.ZipFile(base_whl, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for rel, content in existing.items():
            zout.writestr(rel, content)
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(content)}")
        record_rel = f"{dist_info}/RECORD"
        record_lines.append(f"{record_rel},,")
        zout.writestr(record_rel, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return base_whl


@pytest.mark.tier1
def test_update_apply_and_install_upgrade_refresh_hosts_from_new_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = tmp_path / "data"
    kimi_home = tmp_path / "kimi"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_home))

    wh_v1, wh_v2, wh_v3, wh_v4 = (tmp_path / f"wh_v{i}" for i in (1, 2, 3, 4))
    _build_synthetic_wheel(wh_v1, "0.2.0")
    _build_slot_refresh_wheel(wh_v2, "0.2.1", skill_marker="SLOT_B_SKILL_V2")
    _build_slot_refresh_wheel(wh_v3, "0.2.2", skill_marker="SLOT_C_SKILL_V3")
    _build_slot_refresh_wheel(wh_v4, "0.2.3", skill_marker="SLOT_D_NEVER_USED", fail_refresh=True)

    installed = installer.install_mindie_agent(installer.InstallOptions(
        hosts=("kimi",), data_home=data_home, wheelhouse_dir=wh_v1,
        skip_corpora=True, no_uv=True,
    ))
    assert installed.outcome is OutcomeState.SUCCEEDED
    swarm_skill = kimi_home / "skills" / "mindie-swarm" / "SKILL.md"
    assert swarm_skill.is_file()
    assert "SLOT_B_SKILL_V2" not in swarm_skill.read_text(encoding="utf-8")

    # 1. `update apply` delegates host refresh to the newly activated slot (Slot B), not the stale caller!
    updated = updater.apply_update(
        data_home=data_home, wheelhouse_dir=wh_v2, skip_corpora=True, no_uv=True,
    )
    assert updated.outcome is OutcomeState.SUCCEEDED, updated.message
    assert updated.host_refresh is not None and updated.host_refresh.ok
    assert swarm_skill.read_text(encoding="utf-8").strip() == "SLOT_B_SKILL_V2"
    assert updater.read_pending_host_refresh(data_home, updated.pointers) is None

    # 2. `install --upgrade` also delegates host registration to the newly activated slot (Slot C)!
    upgraded = installer.install_mindie_agent(installer.InstallOptions(
        hosts=("kimi",), data_home=data_home, wheelhouse_dir=wh_v3,
        upgrade=True, skip_corpora=True, no_uv=True,
    ))
    assert upgraded.outcome is OutcomeState.SUCCEEDED, upgraded.message
    assert swarm_skill.read_text(encoding="utf-8").strip() == "SLOT_C_SKILL_V3"

    # 3. Failed delegated slot refresh surfaces UPDATE_HOST_REFRESH_FAILED without silently falling back to stale caller!
    failed = updater.apply_update(
        data_home=data_home, wheelhouse_dir=wh_v4, skip_corpora=True, no_uv=True,
    )
    assert failed.outcome is OutcomeState.FAILED
    assert failed.error_code == "UPDATE_HOST_REFRESH_FAILED"
    assert failed.runtime_switch is EffectState.COMPLETED
    assert swarm_skill.read_text(encoding="utf-8").strip() == "SLOT_C_SKILL_V3"
    assert updater.read_pending_host_refresh(data_home, failed.pointers) is not None
