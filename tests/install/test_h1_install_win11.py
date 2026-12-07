# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for Win11 MAX_PATH, signed Python, ASCII .cmd, standalone install.py, install.sh, verify_host_surface, and install --schema."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import shutil
import socket
import ssl
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.locks import try_acquire_generation_retirement_lease
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.platform import PlatformKind, which_native
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.install import cli as install_cli
from mindie_agent.install import shim
from mindie_agent.knowledge.maintenance import run_doctor
from mindie_agent.knowledge.snapshot import resolve_active_feeds_root

from scripts import install as inst
from scripts import verify_host_surface as verify_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "install.sh"
CORPORA_SRC = REPO_ROOT / "corpora"


def _create_venv(venv_dir: Path) -> Path:
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "venv", "--without-pip", str(venv_dir)),
        Deadline.from_timeout(10),
    ))
    assert result.exit_code == ExitCode.OK, result.stderr
    return verify_mod._venv_paths(venv_dir)[0]


def _write_venv_entry_point(python: Path, body: str) -> None:
    result = run_owned(ProcessSpec(
        (str(python), "-B", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"),
        Deadline.from_timeout(5),
    ))
    assert result.exit_code == ExitCode.OK, result.stderr
    package = Path(os.fsdecode(result.stdout.strip())) / "mindie_agent"
    package.mkdir(parents=True)
    (package / "__main__.py").write_text(body, encoding="utf-8")


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows LockFileEx and the Win32 runtime launcher")
def test_windows_runtime_shim_defers_and_releases_real_generation_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("MINDIE_SHIM_ACTIVE_SLOT", "")
    installed = shim.write_shim_and_wrapper(data_home=tmp_path)
    shim_source = installed.shim_path.read_text(encoding="utf-8")
    assert shim_source == inst._SHIM_TEMPLATE and len(shim_source.splitlines()) == 49

    runtime = tmp_path / "runtime"
    active = runtime / "runtimes" / "active"
    previous = runtime / "runtimes" / "previous"
    python = _create_venv(active / ".venv")
    _write_venv_entry_point(
        python,
        'import os, sys\nprint(os.environ["MINDIE_SHIM_ACTIVE_SLOT"])\nsys.exit(7)\n',
    )
    previous_python = previous / ".venv" / "Scripts" / "python.exe"
    previous_python.parent.mkdir(parents=True)
    shutil.copyfile(python, previous_python)
    (runtime / "pointers.json").write_text(
        json.dumps({"current": "active", "previous": "previous"}), encoding="utf-8",
    )

    def launch() -> ProcessOutcome:
        return run_owned(ProcessSpec(
            (sys.executable, "-B", str(installed.shim_path)),
            Deadline.from_timeout(5),
        ))

    lease = try_acquire_generation_retirement_lease(active)
    assert lease is not None
    with lease:
        deferred = launch()
        assert deferred.exit_code == ExitCode.LOCK_DEFERRED
        assert deferred.stdout == b""
        error = json.loads(deferred.stderr)
        assert error["error_code"] == "LOCK_DEFERRED"
        assert error["active_generation"] == "active"

    with pytest.raises(SystemExit) as launched:
        runpy.run_path(str(installed.shim_path), run_name="__main__")
    assert launched.value.code == 7
    captured = capfd.readouterr()
    assert captured.out.splitlines() == ["active"] and captured.err == ""
    lease = try_acquire_generation_retirement_lease(active)
    assert lease is not None
    lease.close()

    python.write_bytes(b"invalid executable")
    with pytest.raises(SystemExit) as failed:
        runpy.run_path(str(installed.shim_path), run_name="__main__")
    assert failed.value.code == ExitCode.RUNTIME_ERROR
    error = json.loads(capfd.readouterr().err)
    assert error["error_code"] == "RUNTIME_START_FAILED"
    assert error["active_generation"] == "active"
    assert not (previous / ".inuse").exists()

    lease = try_acquire_generation_retirement_lease(active)
    assert lease is not None
    lease.close()


def _make_exec(path: Path, body: str = "#!/usr/bin/env sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")
    if os.name != "nt":
        path.chmod(0o755)
    return path


def _build_minimal_corpora_tarball(archive_path: Path, *, corpus_version: str = "0.2.9") -> Path:
    """Create a valid minimal mindie-corpus/3 tarball accepted by kb index and kb doctor."""
    manifest = json.dumps(
        {
            "schema": "mindie-corpus/3",
            "corpus_version": corpus_version,
            "unit_schema": "mindie-graded-unit/1",
            "nodes_dir": "nodes",
            "vocab_dir": "vocab",
            "evidence_dir": "evidence",
        },
        indent=2,
    ).encode("utf-8")
    real_l1_rel = (
        "nodes/infer-core/concepts/models-and-modules/mla-dsa-indexer/"
        "unit-infer-core-mla-dsa-lightning-indexer-and-sparse-attention-axioms.md"
    )
    unit_md = (CORPORA_SRC / real_l1_rel).read_bytes()

    def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
        info = tarfile.TarInfo(arcname)
        info.size = len(data)
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(data))

    def _add_dir(tf: tarfile.TarFile, arcname: str) -> None:
        info = tarfile.TarInfo(arcname)
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        tf.addfile(info)

    with tarfile.open(archive_path, "w:gz") as tf:
        _add_bytes(tf, "corpus-manifest.json", manifest)
        _add_dir(tf, "evidence")
        _add_bytes(tf, real_l1_rel, unit_md)
        for vfile in sorted((CORPORA_SRC / "vocab").glob("*")):
            if vfile.is_file():
                _add_bytes(tf, f"vocab/{vfile.name}", vfile.read_bytes())
    return archive_path


def _generate_self_signed_cert(cert_dir: Path) -> tuple[Path, Path]:
    cert_dir.mkdir(parents=True, exist_ok=True)
    openssl_bin = shutil.which("openssl")
    assert openssl_bin is not None, "openssl binary required for local self-signed HTTPS test"
    cert_pem = cert_dir / "self.pem"
    key_pem = cert_dir / "self.key"
    cnf = cert_dir / "self.cnf"
    cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_req\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = 127.0.0.1\n"
        "[v3_req]\n"
        "basicConstraints = CA:FALSE\n"
        "subjectAltName = IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
        newline="\n",
    )
    result = run_owned(ProcessSpec(
        argv=(
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_pem),
            "-out",
            str(cert_pem),
            "-days",
            "2",
            "-config",
            str(cnf),
        ),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert result.exit_code == ExitCode.OK, result.stderr
    return cert_pem, key_pem


def _start_https_server(cert_pem: Path, key_pem: Path, body: bytes) -> tuple[HTTPServer, int]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_pem), keyfile=str(key_pem))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    port = int(srv.server_port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


# ---------------------------------------------------------------------------
# 1. RC3A-WIN11-INSTALL-PY-MAXPATH-001 (P0)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_standalone_long_paths_and_failed_archive_preserve_active_corpus(tmp_path: Path) -> None:
    assert inst.to_win_extended_path(r"C:\Users\dev\a\b", force=True) == r"\\?\C:\Users\dev\a\b"
    assert inst.to_win_extended_path(r"\\filesrv\share\dir\f.md", force=True) == r"\\?\UNC\filesrv\share\dir\f.md"
    assert inst.to_win_extended_path(r"\\?\C:\already\prefixed", force=True) == r"\\?\C:\already\prefixed"

    archive = _build_minimal_corpora_tarball(tmp_path / "c.tar.gz")
    out_dir = tmp_path / "extract_out"
    inst._safe_extract_standalone(archive, out_dir)
    assert any(out_dir.glob("nodes/**/*mla-dsa-lightning-indexer*.md"))
    data_home = tmp_path / "data"
    active = inst._ingest_corpora_standalone(archive, data_home)
    pointer = active.parents[1] / "active-pointer.json"
    before = pointer.read_bytes()

    unsafe_archive = tmp_path / "invalid.tar.gz"
    with tarfile.open(unsafe_archive, "w:gz") as tf:
        tf.add(out_dir / "corpus-manifest.json", arcname="corpus-manifest.json")
        tf.addfile(tarfile.TarInfo("nodes/CON.md"))
    with pytest.raises(inst._InstallCliError, match="Unsafe archive segment"):
        inst._ingest_corpora_standalone(unsafe_archive, data_home)
    assert list(active.parent.iterdir()) == [active]
    assert pointer.read_bytes() == before

    nested_archive = tmp_path / "nested.tar.gz"
    nested_member = f"{'a' * 150}/{'b' * 150}/unit.md"
    with tarfile.open(nested_archive, "w:gz") as tf:
        tf.addfile(tarfile.TarInfo(nested_member))
    nested_out = tmp_path / "nested_out"
    inst._safe_extract_standalone(nested_archive, nested_out)
    assert Path(inst.to_win_extended_path(nested_out / nested_member)).is_file()

    deep_archive = tmp_path / "deep.tar.gz"
    with tarfile.open(deep_archive, "w:gz") as tf:
        tf.addfile(tarfile.TarInfo(f"{'a' * 300}/unit.md"))
    with pytest.raises(inst._InstallCliError, match="LongPathsEnabled") as exc_info:
        inst._safe_extract_standalone(deep_archive, tmp_path / "deep_out")
    assert exc_info.value.error_code == "LONG_PATH_EXCEEDED"
    assert list((tmp_path / "deep_out").iterdir()) == []


# ---------------------------------------------------------------------------
# 2. RC3A-WIN11-SIGNED-PYTHON-GENPATH-002 (P0)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_02_resolve_signed_python_skips_generational_paths_and_windowsapps_stub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runtime venv and a WindowsApps alias must never become the host interpreter."""
    generation = tmp_path / "data" / "runtime" / "runtimes" / "active" / ".venv"
    generation_python = _create_venv(generation)
    windows_apps = tmp_path / "WindowsApps"
    alias = _make_exec(windows_apps / "python.exe", "")
    monkeypatch.setenv("PATH", str(windows_apps))

    assert which_native("python.exe") is None
    assert inst._which_native("python.exe", "win32") is None
    for preferred in (generation_python, alias):
        resolved = shim.resolve_signed_python(preferred=preferred, platform_kind=PlatformKind.WIN32)
        assert resolved == Path(sys.executable)

    data_home = tmp_path / "data"
    host_home = tmp_path / "workbuddy"
    monkeypatch.setenv("WORKBUDDY_HOME", str(host_home))
    program = """
import sys
from pathlib import Path
from mindie_agent.core.platform import PlatformKind
from mindie_agent.install import hosts, installer, shim
from mindie_agent.core.outcome import OutcomeState
from scripts import install

data_home = Path(sys.argv[1])
assert "/runtimes/" in sys.executable.replace(chr(92), "/")
base_python = Path(sys._base_executable)
assert "/runtimes/" not in str(base_python).replace(chr(92), "/")
assert shim.resolve_signed_python(platform_kind=PlatformKind.WIN32) == base_python
assert install._resolve_signed_python("win32") == base_python
shim.write_shim_and_wrapper(data_home=data_home, platform_kind=PlatformKind.WIN32)
(receipt,) = installer.apply_hosts_only(
    hosts=("wb",), data_home=data_home, platform_kind=PlatformKind.WIN32,
)
assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified, receipt.message
driver = hosts.WorkBuddyHostInstaller(platform_kind=PlatformKind.WIN32)
assert hosts.read_registered_surface(
    driver.detect(), data_home=data_home, platform_kind=PlatformKind.WIN32,
) == "all"
"""
    # The project and its already installed dependencies are visible to the isolated venv.
    result = run_owned(ProcessSpec(
        (str(generation_python), "-B", "-c", program, str(data_home)),
        Deadline.from_timeout(10),
        cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", os.pathsep.join(sys.path)),),
    ))
    assert result.exit_code == ExitCode.OK, result.stderr.decode(errors="replace")


# ---------------------------------------------------------------------------
# 3. RC3A-CORPORA-POINTER-MISMATCH-003 (P1 — standalone scripts/install.py)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_h1_03_standalone_corpora_writes_canonical_active_pointer_and_warms_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CORPORA-POINTER-MISMATCH-003: active-pointer.json schema + snapshot warm -> kb doctor unit_count > 0."""
    archive = _build_minimal_corpora_tarball(tmp_path / "mindie-corpora-0.2.9.tar.gz", corpus_version="0.2.9")
    expected_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    data_home = tmp_path / "data"

    rel_dir = inst._ingest_corpora_standalone(archive, data_home, expected_sha256=expected_sha)
    feeds_dir = data_home / "kb" / "feeds"
    pointer_path = feeds_dir / "active-pointer.json"
    assert pointer_path.is_file(), "Must write feeds/active-pointer.json (not active.json)"
    assert not (feeds_dir / "active.json").exists(), "Legacy feeds/active.json must NOT be written"

    ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert ptr["schema_version"] == "mindie-kb-feeds-pointer/1"
    assert ptr["release_sha"] == expected_sha
    assert ptr["release_dir"] == expected_sha[:16], f"release_dir must omit 'r/' prefix, got {ptr['release_dir']!r}"
    assert ptr["corpus_version"] == "0.2.9"
    assert ptr.get("updated_at")
    assert rel_dir == feeds_dir / "r" / expected_sha[:16]

    # Real knowledge/snapshot.py resolves active-pointer.json cleanly.
    resolved_root, resolved_sha, resolved_ver = resolve_active_feeds_root(
        data_home / "kb",
        allow_env_override=False,
        allow_repo_fallback=False,
    )
    assert resolved_root == rel_dir
    assert resolved_sha == expected_sha
    assert resolved_ver == "0.2.9"

    # Snapshot warming helper builds snapshot so kb doctor immediately sees unit_count > 0.
    assert hasattr(inst, "_warm_kb_snapshot_standalone"), "Missing _warm_kb_snapshot_standalone helper"
    warm_env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "MINDIE_DATA_HOME": str(data_home),
        "MINDIE_CONFIG_HOME": str(tmp_path / "cfg"),
    }
    warmed = inst._warm_kb_snapshot_standalone(Path(sys.executable), data_home, warm_env)
    assert warmed is True
    assert (data_home / "kb" / "snapshots" / "active-pointer.json").is_file()

    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT", raising=False)
    report = run_doctor(kb_root=data_home / "kb", config_home=tmp_path / "cfg")
    assert report.ok is True
    assert report.unit_count > 0, f"Expected unit_count > 0 after airgap corpora ingest, got {report.unit_count}"


# ---------------------------------------------------------------------------
# 4. Codex #5: 100% Pure ASCII .cmd Unicode Launcher for Chinese Usernames
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_04_win32_cmd_wrapper_pure_ascii_with_chinese_username(tmp_path: Path) -> None:
    """Codex #5: .cmd wrapper is 100% pure ASCII; UTF-8 non-ASCII Python path stored in UTF-8 sidecar."""
    cn_py = Path("C:\\Users\\" + "张三" + r"\AppData\Local\Programs\Python\Python312\python.exe")

    # 1. shim.render_cli_wrapper for non-ASCII Windows interpreter MUST be 100% ASCII bytes.
    cmd_bytes = shim.render_cli_wrapper(signed_python=cn_py, platform_kind=PlatformKind.WIN32)
    assert b"\r\n" in cmd_bytes
    cmd_text = cmd_bytes.decode("ascii")  # Strict ASCII check — fails if raw UTF-8 Chinese chars leak!
    assert "张三".encode() not in cmd_bytes
    assert "py.exe" not in cmd_text.lower()
    assert "powershell" in cmd_text.lower()
    assert "mindie-agent.launcher.ps1" in cmd_text
    assert cmd_text.splitlines()[-1].startswith('(goto) 2>nul & "')

    # 2. ASCII interpreter keeps exact fast 3-line CRLF wrapper (0 overhead).
    ascii_cmd = shim.render_cli_wrapper(
        signed_python=Path(r"C:\Python311\python.exe"),
        platform_kind=PlatformKind.WIN32,
    )
    assert ascii_cmd.decode("ascii")
    assert ascii_cmd == (
        b"@echo off\r\n"
        b"setlocal\r\n"
        b'(goto) 2>nul & "C:\\Python311\\python.exe" -B -X utf8 "%~dp0..\\current\\mindie_shim.py" %*'
    )

    # 3. write_shim_and_wrapper writes pure-ASCII .cmd + UTF-8 sidecar launcher JSON when path is non-ASCII.
    cn_data = tmp_path / "用户张三" / "data"
    unicode_python = _make_exec(tmp_path / "用户张三" / "Python312" / "python.exe", "MZ")
    res = shim.write_shim_and_wrapper(
        data_home=cn_data,
        signed_python=unicode_python,
        platform_kind=PlatformKind.WIN32,
    )
    written_cmd = res.cli_wrapper_path.read_bytes()
    written_cmd.decode("ascii")  # Must be 100% pure ASCII
    sidecar = res.cli_wrapper_path.parent / "mindie-agent.launcher.json"
    assert sidecar.is_file(), "Must write UTF-8 companion launcher JSON sidecar for non-ASCII Windows paths"
    sidecar_doc = json.loads(sidecar.read_text(encoding="utf-8"))
    assert sidecar_doc["python"] == str(unicode_python)

    # 4. Standalone scripts/install.py matches identical pure-ASCII .cmd + UTF-8 sidecar contract.
    assert hasattr(inst, "_write_win_cli_wrapper_standalone"), "Missing standalone Win32 ASCII wrapper helper"
    sa_bin = tmp_path / "sa_用户张三" / "bin" / "mindie-agent.cmd"
    inst._write_win_cli_wrapper_standalone(sa_bin, unicode_python)
    sa_bin.read_bytes().decode("ascii")
    sa_sidecar = sa_bin.parent / "mindie-agent.launcher.json"
    assert sa_sidecar.is_file()
    assert json.loads(sa_sidecar.read_text(encoding="utf-8"))["python"] == str(unicode_python)


# ---------------------------------------------------------------------------
# 5. Codex #6: sanitize_url() on ALL download errors in scripts/install.py
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_05_install_py_sanitize_url_strips_creds_and_query_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex #6: sanitize_url strips userinfo and query tokens on all human & JSON errors."""
    secret_pw = "Sup3rS3cr3tPw99"
    secret_tok = "glpat-TOK-987654321"
    dirty_http = f"http://corpuser:{secret_pw}@mirror.corp.example/release-channel.json?token={secret_tok}&sig=abc"
    dirty_https = f"https://corpuser:{secret_pw}@127.0.0.1:1/release-channel.json?token={secret_tok}"

    with pytest.raises(inst._InstallCliError) as e1:
        inst._download_https_standalone(dirty_http, allow_file_url=False, max_bytes=1024)
    assert secret_pw not in str(e1.value) and secret_tok not in str(e1.value)

    with pytest.raises(inst._InstallCliError) as e2:
        inst._download_https_standalone(dirty_https, allow_file_url=False, max_bytes=1024, airgap=True)
    assert secret_pw not in str(e2.value) and secret_tok not in str(e2.value)

    # JSON & human mode errors from main() must NEVER leak credentials or query tokens.
    rc_json = inst.main(["--channel-url", dirty_http, "--json"])
    out_json = capsys.readouterr()
    assert rc_json != 0
    assert secret_pw not in out_json.out and secret_tok not in out_json.out
    assert secret_pw not in out_json.err and secret_tok not in out_json.err

    rc_human = inst.main(["--channel-url", dirty_http])
    out_human = capsys.readouterr()
    assert rc_human != 0
    assert secret_pw not in out_human.err and secret_tok not in out_human.err


# ---------------------------------------------------------------------------
# 6. Codex #4: --airgap pip isolation in scripts/install.py
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_06_install_py_airgap_pip_isolation_strictly_scoped(tmp_path: Path) -> None:
    """Codex #4: --airgap clears PIP_* remote vars and sets PIP_CONFIG_FILE=os.devnull; online respects pip.conf."""
    assert hasattr(inst, "_build_slot_install_env"), "Missing _build_slot_install_env() helper"

    base_env = {
        "PATH": "/usr/bin:/bin",
        "PIP_FIND_LINKS": "https://packages.example/links",
        "PIP_INDEX_URL": "https://packages.example/simple",
        "PIP_EXTRA_INDEX_URL": "https://packages.example/extra",
        "PIP_REQUIREMENT": "/etc/corp/reqs.txt",
        "PIP_CONSTRAINT": "/etc/corp/constraints.txt",
        "PIP_CONFIG_FILE": "/etc/corp/pip.conf",
    }

    airgap_env = inst._build_slot_install_env(
        base_env=base_env,
        uv_cache=tmp_path / "uv",
        airgap=True,
        ca_bundle=None,
        index_url="https://should.be.ignored.in.airgap/simple",
    )
    for var in ("PIP_FIND_LINKS", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_REQUIREMENT", "PIP_CONSTRAINT"):
        assert var not in airgap_env, f"{var} leaked into --airgap pip env"
    assert airgap_env["PIP_CONFIG_FILE"] == os.devnull

    online_env = inst._build_slot_install_env(
        base_env=base_env,
        uv_cache=tmp_path / "uv",
        airgap=False,
        ca_bundle=None,
        index_url=None,
    )
    assert online_env["PIP_CONFIG_FILE"] == "/etc/corp/pip.conf"
    assert online_env["PIP_FIND_LINKS"] == "https://packages.example/links"


# ---------------------------------------------------------------------------
# 7. Codex #2 & #3 + P2-3: https:// proxy hint, opt-in --insecure, offline install.sh --help
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_h1_07_https_proxy_hint_and_opt_in_insecure_across_install_py_sh_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex #2 & #3 + P2-3: no https:// proxy pre-reject, TLS hint, opt-in --insecure, offline install.sh --help."""
    proxy_password = "ProxySecret" + "77"

    # A. scripts/install.py: https:// proxy pointing to TLS/EOF socket triggers hint (no pre-reject!)
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(pvar, raising=False)
    sock_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock_srv.bind(("127.0.0.1", 0))
    sock_srv.listen(4)
    sock_srv.settimeout(5.0)
    proxy_port = sock_srv.getsockname()[1]

    def _serve_plain_http_proxy() -> None:
        conn, _ = sock_srv.accept()
        with conn:
            conn.settimeout(5.0)
            conn.recv(1024)
            conn.sendall(b"\x15\x03\x03\x00\x02\x02\x46")

    t = threading.Thread(target=_serve_plain_http_proxy, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("HTTPS_PROXY", f"https://puser:{proxy_password}@127.0.0.1:{proxy_port}")
        monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
        with pytest.raises(inst._InstallCliError) as proxy_exc:
            inst._download_https_standalone(
                "https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json",
                allow_file_url=False,
                max_bytes=1024,
            )
        msg = str(proxy_exc.value)
        assert "HTTPS_PROXY=http://" in msg, f"Missing actionable https:// proxy hint: {msg}"
        assert "--airgap" in msg and "curl" in msg
        assert proxy_password not in msg, f"Proxy credential leaked: {msg}"
    finally:
        t.join(timeout=5.0)
        sock_srv.close()
        monkeypatch.delenv("HTTPS_PROXY", raising=False)

    # B. scripts/install.py: self-signed cert fails by default, succeeds with explicit --insecure / MINDIE_INSECURE_TLS=1 + [WARN]
    cert_pem, key_pem = _generate_self_signed_cert(tmp_path / "certs")
    srv, https_port = _start_https_server(cert_pem, key_pem, b'{"ok":true}')
    try:
        url = f"https://127.0.0.1:{https_port}/release-channel.json"
        with pytest.raises(inst._InstallCliError) as tls_exc:
            inst._download_https_standalone(url, allow_file_url=False, max_bytes=1024)
        assert tls_exc.value.error_code == "CORP_CA_UNTRUSTED"

        # Explicit insecure=True succeeds and emits stderr [WARN]
        capsys.readouterr()
        data = inst._download_https_standalone(url, allow_file_url=False, max_bytes=1024, insecure=True)
        err = capsys.readouterr().err
        assert json.loads(data.decode("utf-8")) == {"ok": True}
        assert "[WARN]" in err

        # Explicit MINDIE_INSECURE_TLS=1 succeeds and emits stderr [WARN]
        monkeypatch.setenv("MINDIE_INSECURE_TLS", "1")
        data2 = inst._download_https_standalone(url, allow_file_url=False, max_bytes=1024)
        err2 = capsys.readouterr().err
        assert json.loads(data2.decode("utf-8")) == {"ok": True}
        assert "[WARN]" in err2
        monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)

        # CLI parser accepts --insecure
        parsed_opts = inst._parse_cli_args(["--insecure", "--dry-run"])
        assert parsed_opts["insecure"] is True
    finally:
        srv.shutdown()
        srv.server_close()

    # C. install.sh: --help / -h works 100% offline with zero curl invocations!
    shell = which_native("sh")
    if shell is None and os.name == "nt":
        git = which_native("git")
        assert git is not None, "The install.sh test needs Git for Windows"
        shell = git.parent.parent / "usr" / "bin" / "sh.exe"
    assert shell is not None and shell.is_file(), "The install.sh test needs a POSIX shell"
    shim_bin = tmp_path / "shim_bin"
    curl_log = shim_bin / "curl.log"
    _make_exec(
        shim_bin / "curl",
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$0.log\"\nexit 99\n",
    )
    sh_env = {
        "PATH": os.pathsep.join((str(shim_bin), str(shell.parent), os.environ["PATH"])),
        "HOME": str(tmp_path / "sh_home"),
        "TMPDIR": str(tmp_path),
    }
    for hflag in ("--help", "-h"):
        p_help = run_owned(ProcessSpec(
            argv=(str(shell), str(INSTALL_SH), hflag),
            env_overrides=tuple(sh_env.items()),
            deadline=Deadline.from_timeout(10.0),
        ))
        assert p_help.exit_code == ExitCode.OK, f"install.sh {hflag} failed: {p_help.stderr}"
        assert b"usage" in p_help.stdout.lower()
        assert not curl_log.exists(), f"install.sh {hflag} must NEVER invoke curl"

    # D. install.sh: --insecure passes -k to curl ONLY when opted in, and prints [WARN] to stderr
    p_def = run_owned(ProcessSpec(
        argv=(str(shell), str(INSTALL_SH)),
        env_overrides=tuple(sh_env.items()),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert p_def.exit_code == 99, p_def.stderr
    assert curl_log.is_file()
    def_args = curl_log.read_text(encoding="utf-8")
    assert " -k " not in f" {def_args} ", f"Default install.sh must NOT pass -k to curl: {def_args}"
    assert b"[WARN]" not in p_def.stderr

    curl_log.unlink()
    p_ins = run_owned(ProcessSpec(
        argv=(str(shell), str(INSTALL_SH), "--insecure"),
        env_overrides=tuple(sh_env.items()),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert p_ins.exit_code == 99, p_ins.stderr
    ins_args = curl_log.read_text(encoding="utf-8")
    assert " -k " in f" {ins_args} ", f"install.sh --insecure must pass -k to curl: {ins_args}"
    assert b"[WARN]" in p_ins.stderr

    # E. install/cli.py: --insecure accepted on install, update check, update apply; sets env + stderr [WARN]
    ns_inst = install_cli._build_install_parser().parse_args(["--insecure"])
    assert ns_inst.insecure is True
    ns_chk = install_cli._build_update_parser().parse_args(["check", "--insecure"])
    assert ns_chk.insecure is True
    ns_app = install_cli._build_update_parser().parse_args(["apply", "--insecure"])
    assert ns_app.insecure is True

    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
    capsys.readouterr()
    rc_dry = install_cli.run_install(
        ["--insecure", "--dry-run", "--data-home", str(tmp_path / "cli_d"), "--config-home", str(tmp_path / "cli_c")]
    )
    dry_err = capsys.readouterr().err
    assert rc_dry == 0
    assert os.environ.get("MINDIE_INSECURE_TLS") == "1"
    assert "[WARN]" in dry_err
    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)


# ---------------------------------------------------------------------------
# 8. P2-6: RC3A-CTX05-INSTALL-SCHEMA-001 (< 2,048 B)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_08_install_schema_under_2048_bytes(capsys: pytest.CaptureFixture[str]) -> None:
    """RC3A-CTX05-INSTALL-SCHEMA-001: `mindie-agent install --schema` must be < 2,048 B with required fields."""
    rc = cli_main(["install", "--schema"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    raw_bytes = captured.out.encode("utf-8")
    assert len(raw_bytes) < 2048, f"install --schema is {len(raw_bytes)} B (must be < 2048 B)"
    doc = json.loads(captured.out)
    assert doc["schema"] == "mindie-cli-schema/1"
    assert doc["command"] == "mindie-agent install"
    opt_names = {opt["name"] for opt in doc["options"]}
    for required_opt in ("--host", "--dry-run", "--airgap", "--bundle-dir", "--ca-bundle", "--insecure", "--json"):
        assert required_opt in opt_names, f"Missing required option {required_opt} in install --schema"


# ---------------------------------------------------------------------------
# 9. P2-1: RC3A-WIN11-COLDSTART-EXE-005 (verify_host_surface.py)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_09_verify_host_surface_win11_coldstart_bypasses_exe_trampoline(tmp_path: Path) -> None:
    """The Win11 cold-start probe runs the venv's Python with the expected isolation flags."""
    venv_dir = tmp_path / "venv"
    vpy = _create_venv(venv_dir)
    _, vcli = verify_mod._venv_paths(venv_dir)
    _make_exec(vcli, "#!/bin/sh\nexit 99\n")
    argv_log = tmp_path / "cold-start.jsonl"
    _write_venv_entry_point(
        vpy,
        "import json, sys\n"
        f"with open({str(argv_log)!r}, 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps(sys.orig_argv[1:]) + '\\n')\n"
        "print('mindie-agent 0.2.0')\n",
    )

    cfg = verify_mod.VerifyConfig(
        profile="win11", wheel=tmp_path / "fixture.whl", cold_start_runs=2, cold_start_budget_ms=500,
    )
    res = verify_mod._check_cold_start(cfg, vpy, vcli, dict(os.environ), verify_mod._default_run_cmd)
    assert res.status == "pass", res.summary
    assert [json.loads(line) for line in argv_log.read_text(encoding="utf-8").splitlines()] == [
        ["-I", "-B", "-X", "utf8", "-m", "mindie_agent", "--version"],
        ["-I", "-B", "-X", "utf8", "-m", "mindie_agent", "--version"],
    ]


# ---------------------------------------------------------------------------
# 10. P2-2: RC3A-INSTALL-PY-DRYRUN-AIRGAP-006
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_10_install_py_dryrun_airgap_bundle_never_emits_gitcode_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RC3A-INSTALL-PY-DRYRUN-AIRGAP-006: --airgap --bundle-dir --dry-run --json plans offline bundle, not GitCode."""
    bundle_dir = tmp_path / "offline-bundle"
    bundle_dir.mkdir()
    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"

    monkeypatch.setenv("MINDIE_CHANNEL_URL", "https://mirror.example/release-channel.json")
    args = [
        "--airgap",
        "--bundle-dir",
        str(bundle_dir),
        "--dry-run",
        "--json",
        "--data-home",
        str(data_home),
        "--config-home",
        str(cfg_home),
    ]
    for entry_point in (inst.main, install_cli.run_install):
        assert entry_point(args) == ExitCode.OK
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["schema"] == "mindie-install-receipt/1"
        assert receipt["dry_run"] is True
        plan = receipt["plan"]
        assert plan["effective_channel_url"] is None
        assert plan["actions"][0] == f"install_offline_bundle:{bundle_dir}"
        assert not any(action.startswith("fetch_release_channel:") for action in plan["actions"])
        assert not data_home.exists() and not cfg_home.exists()
