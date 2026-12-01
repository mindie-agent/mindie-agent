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
import stat
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.core.consent import ConsentTier, read_consent, write_consent
from mindie_agent.core.locks import FileLock, is_generation_in_use
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    ExitCode,
    LockContentionError,
    OutcomeState,
    PreconditionError,
)
from mindie_agent.core.platform import PlatformKind, resolve_config_home, resolve_data_home
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import channel, doctor, hosts, installer, shim, updater
from mindie_agent.install import cli as install_cli
from mindie_agent.install.api import (
    ALL_HOST_IDS,
    HostDetection,
    HostHealthItem,
    HostId,
    HostInstallPlan,
    HostInstallReceipt,
)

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


@dataclass
class _StubHostDriver:
    """Test HostInstaller driver adhering strictly to `install.api.HostInstaller`."""

    host_id: HostId
    installed: bool
    config_dir: Path
    hooks_count: int = 0
    health_status: Literal["healthy", "not_installed", "misconfigured", "stale_pointer"] = "healthy"
    applied_plans: list[HostInstallPlan] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.applied_plans is None:
            self.applied_plans = []

    def detect(self) -> HostDetection:
        return HostDetection(
            host_id=self.host_id,
            installed=self.installed,
            binary_path=(self.config_dir / self.host_id) if self.installed else None,
            config_dir=self.config_dir if self.installed else None,
            detected_version="1.2.3" if self.installed else None,
        )

    def plan(
        self,
        detection: HostDetection,
        *,
        shim_path: Path,
        signed_python: Path,
        surface: Literal["all", "remote", "kb"] = "all",
    ) -> HostInstallPlan:
        cmd = shim.build_host_mcp_command(
            self.host_id,
            shim_path=shim_path,
            signed_python=signed_python,
            surface=surface,
        )
        target = self.config_dir / f"{self.host_id}_mcp.json"
        return HostInstallPlan(
            host_id=self.host_id,
            target_paths=(target,),
            mcp_command=cmd,
            hooks_count=self.hooks_count,
            skill_path=self.config_dir / "SKILL.md",
            actions=(f"write_mcp_config:{target}",),
        )

    def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
        assert not deadline.is_expired()
        self.applied_plans.append(plan)
        target = plan.target_paths[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"command": list(plan.mcp_command)}), encoding="utf-8")
        return HostInstallReceipt(
            host_id=self.host_id,
            outcome=OutcomeState.SUCCEEDED,
            written_paths=(target,),
            verified=True,
            message=f"Configured {self.host_id}",
        )

    def verify_readonly(self, detection: HostDetection) -> HostHealthItem:
        return HostHealthItem(
            host_id=self.host_id,
            status=self.health_status,
            details=f"status={self.health_status}",
            remediation="Re-run install" if self.health_status != "healthy" else None,
        )


# ---------------------------------------------------------------------------
# 1. Shim tests (<50L, POSIX execv + .inuse lease, Win11 SAC wrapper, fallback)
# ---------------------------------------------------------------------------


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
    assert posix_mcp == ("/usr/bin/python3", "-B", "-X", "utf8", str(s_path), "mcp", "serve", "--host", "codex", "--surface", "kb")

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

    shim_file = shim.shim_path_for(data_home)
    ver = shim.verify_shim_readonly(data_home=data_home)
    assert ver.ok and ver.matches_template and ver.line_count < 50

    shim_command = (sys.executable, "-B", "-X", "utf8", str(shim_file))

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
        (*shim_command, "--version"), Deadline.from_timeout(5), env_unset=("PYTHONPATH",),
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
def test_updater_lock_contention_24h_cache_backoff_and_drvfs_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = resolve_data_home()
    cache_home = data_home / "cache"
    update_lock = data_home / "runtime" / "update.lock"

    # Singleflight lock contention raises LOCK_DEFERRED (exit 11, reportable=False).
    with FileLock(update_lock):
        with pytest.raises(LockContentionError) as exc_lock:
            updater.apply_update(data_home=data_home, wheelhouse_dir=tmp_path)
        assert exc_lock.value.exit_code == ExitCode.LOCK_DEFERRED
        assert exc_lock.value.reportable is False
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

    # WSL2 DrvFS guard blocks writable update with exit 10.
    monkeypatch.setattr(updater, "is_wsl_drvfs", lambda _p: True)
    with pytest.raises(DrvFSUnsupportedError) as exc_drvfs:
        updater.apply_update(data_home=data_home, wheelhouse_dir=tmp_path)
    assert exc_drvfs.value.exit_code == ExitCode.PRECONDITION_DENIED


# ---------------------------------------------------------------------------
# 4. Installer & scripts/install.py (--dry-run <30ms 0-write, offline, HostInstaller, Receipt Honesty)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_dry_run_under_30ms_and_zero_disk_writes(tmp_path: Path) -> None:
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    assert not data_home.exists()
    assert not config_home.exists()

    # 1. Library plan_install with injected HostInstaller drivers: <30ms & 0 disk writes.
    drv_codex = _StubHostDriver("codex", True, tmp_path / "host_codex", hooks_count=1)
    drv_omp = _StubHostDriver("omp", True, tmp_path / "host_omp", hooks_count=0)
    drv_cc = _StubHostDriver("cc", False, tmp_path / "host_cc", hooks_count=0)

    t0 = time.perf_counter()
    receipt = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("auto",), dry_run=True),
        host_installers=[drv_codex, drv_omp, drv_cc],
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
    assert not (tmp_path / "host_codex").exists()
    assert not (tmp_path / "host_omp").exists()

    # 2. Standalone cold subprocess `scripts/install.py --dry-run` & `--dry`: <30ms median & 0 writes.
    timings_ms: list[float] = []
    last_payload: dict[str, object] = {}
    for flag in ("--dry-run", "--dry", "--dry-run"):
        s0 = time.perf_counter()
        proc = run_owned(ProcessSpec(
            (sys.executable, "-B", str(INSTALL_SCRIPT), flag, "--host", "auto", "--json"),
            Deadline.from_timeout(5),
            env_unset=("PYTHONPATH",),
        ))
        timings_ms.append((time.perf_counter() - s0) * 1000.0)
        assert proc.exit_code == 0, proc.stderr
        last_payload = json.loads(proc.stdout)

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


@pytest.mark.tier1
def test_installer_offline_wheelhouse_hosts_privacy_and_receipt_honesty(tmp_path: Path) -> None:
    config_home = resolve_config_home()
    config_home.mkdir(parents=True, exist_ok=True)
    saved_cfg = config_home / "config.json"
    saved_cfg.write_text(
        json.dumps({"channel_url": "https://mirror.example.com/channel.json"}) + "\n",
        encoding="utf-8",
    )

    wh_dir = tmp_path / "offline_wh"
    _build_synthetic_wheel(wh_dir, "0.2.0")

    drv_codex = _StubHostDriver("codex", True, tmp_path / "cfg_codex", hooks_count=1)
    drv_omp = _StubHostDriver("omp", True, tmp_path / "cfg_omp", hooks_count=0)

    def _failing_receipt_writer(_path: Path, _payload: dict[str, object]) -> None:
        raise PermissionError("simulated read-only receipt path")

    receipt = installer.install_mindie_agent(
        installer.InstallOptions(
            hosts=("codex,omp",),
            wheelhouse_dir=wh_dir,
            non_interactive=True,
        ),
        host_installers=[drv_codex, drv_omp],
        receipt_writer=_failing_receipt_writer,
    )

    # P4.1 Receipt Honesty: primary succeeded -> exit 0 + receipt_unconfirmed=True!
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.exit_code == ExitCode.OK
    assert receipt.receipt_unconfirmed is True
    assert receipt.receipt_warning is not None and "simulated read-only" in receipt.receipt_warning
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

    # Both HostInstallers applied with non-generational shim path.
    assert len(receipt.host_receipts) == 2
    for hr in receipt.host_receipts:
        assert hr.outcome is OutcomeState.SUCCEEDED and hr.verified
        cfg_obj = json.loads(hr.written_paths[0].read_text(encoding="utf-8"))
        assert "mindie_shim.py" in " ".join(cfg_obj["command"])
        assert "/runtimes/" not in " ".join(cfg_obj["command"])

    # Upgrading consent and reinstalling must NOT overwrite existing user privacy.json.
    write_consent(tier=ConsentTier.CONTRIBUTE_KB, updated_by="user", config_home=config_home)
    receipt2 = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("codex",), wheelhouse_dir=wh_dir),
        host_installers=[drv_codex, drv_omp],
    )
    assert receipt2.outcome is OutcomeState.SUCCEEDED
    assert receipt2.privacy_initialized is False
    assert receipt2.receipt_unconfirmed is False
    assert read_consent(config_home=config_home).record.tier is ConsentTier.CONTRIBUTE_KB  # type: ignore[union-attr]


@pytest.mark.tier1
def test_install_receipt_surfaces_omp_registration_failure(tmp_path: Path) -> None:
    class FailingOmpDriver(_StubHostDriver):
        def apply(self, plan: HostInstallPlan, *, deadline: Deadline) -> HostInstallReceipt:
            return HostInstallReceipt("omp", OutcomeState.FAILED, (), False, "omp link missing from lockfile")

    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0")
    receipt = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("omp",), wheelhouse_dir=wheelhouse, non_interactive=True),
        host_installers=[FailingOmpDriver("omp", True, tmp_path / "omp")],
    )
    assert receipt.error_code == "HOST_REGISTRATION_FAILED"
    assert "omp: omp link missing from lockfile" in receipt.message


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
        env_overrides=(("MINDIE_INSTALL_STANDALONE", "1"),),
    ))
    assert proc.exit_code == 0, proc.stderr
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
    report_ok = doctor.run_doctor_checks(
        host_installers=[_StubHostDriver("codex", True, tmp_path / "h_codex", health_status="healthy")]
    )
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

    # Stale host pointer fails doctor cleanly.
    report_stale_host = doctor.run_doctor_checks(
        host_installers=[_StubHostDriver("omp", True, tmp_path / "h_omp", health_status="stale_pointer")]
    )
    assert report_stale_host.ok is False
    assert any(c.name == "hosts" and c.status == "fail" for c in report_stale_host.checks)

    # WSL2 DrvFS hit fails doctor with exit code 10 (PRECONDITION_DENIED).
    monkeypatch.setattr(doctor, "is_wsl_drvfs", lambda _p: True)
    report_drvfs = doctor.run_doctor_checks()
    assert report_drvfs.ok is False
    assert report_drvfs.exit_code == ExitCode.PRECONDITION_DENIED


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
def test_lazy_hosts_module_plugin_seam_for_subwave_22(
    tmp_path: Path,
) -> None:
    """Verify Sub-Wave 2.2 `mindie_agent.install.hosts` plugs seamlessly into installer & doctor."""
    drivers = {
        hid: _StubHostDriver(hid, hid in ("codex", "omp"), tmp_path / f"h_{hid}", hooks_count=1 if hid == "codex" else 0)
        for hid in ALL_HOST_IDS
    }
    plan = installer.plan_install(
        installer.InstallOptions(hosts=("auto",), dry_run=True), host_installers=drivers,
    )
    assert plan.selected_hosts == ("codex", "omp")
    assert len(plan.detections) == 8
    assert plan.missing_drivers == ()

    report = doctor.run_doctor_checks(host_installers=drivers)
    assert report.ok is True
    assert len(report.hosts) == 8
    assert all(h.status == "healthy" for h in report.hosts)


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
def test_find_uv_binary_posix_pwd_fallback_and_win32_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_find_uv_binary` falls back to `pwd.getpwuid(os.getuid()).pw_dir` when `$HOME` is sandboxed, and stays Win32-safe."""
    sandbox_home = tmp_path / "sandbox_home"
    real_home = tmp_path / "real_home"
    sandbox_home.mkdir()
    real_uv = real_home / ".local" / "bin" / "uv"
    real_uv.parent.mkdir(parents=True, exist_ok=True)
    real_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    real_uv.chmod(0o755)

    monkeypatch.setenv("HOME", str(sandbox_home))
    monkeypatch.setenv("PATH", "/nonexistent_uv_test_dir")
    monkeypatch.setattr(updater, "which_native", lambda _name: None)

    class _FakePw:
        pw_dir = str(real_home)

    class _FakePwdMod:
        @staticmethod
        def getpwuid(_uid: int) -> _FakePw:
            return _FakePw()

    monkeypatch.setattr(updater, "pwd", _FakePwdMod)
    if os.name != "nt":
        found = updater._find_uv_binary(PlatformKind.LINUX)
        assert found == real_uv

    # Win32 path never invokes `pwd` even when `pwd` is None.
    monkeypatch.setattr(updater, "pwd", None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "no_localappdata"))
    assert updater._find_uv_binary(PlatformKind.WIN32) is None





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
def test_installed_host_registry_is_required_and_factory_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    assert installer.load_host_installers({}) == {}
    with monkeypatch.context() as absent:
        absent.delattr(hosts, "get_host_installers")
        with pytest.raises(PreconditionError) as missing:
            installer.load_host_installers()
        assert missing.value.error_code == "HOST_REGISTRY_INVALID"

    calls = []

    def broken_factory(*, platform_kind=None):
        calls.append(platform_kind)
        raise TypeError("driver construction failed")

    monkeypatch.setattr(hosts, "get_host_installers", broken_factory)
    with pytest.raises(PreconditionError, match="driver construction failed") as broken:
        installer.load_host_installers(platform_kind=PlatformKind.WIN32)
    assert broken.value.error_code == "HOST_REGISTRY_INVALID"
    assert calls == [PlatformKind.WIN32]

    monkeypatch.setattr(hosts, "get_host_installers", lambda *, platform_kind: {})
    with pytest.raises(PreconditionError, match="Installed host drivers must match"):
        installer.load_host_installers()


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
