# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for Track 1 Final Polish (install / shim / updater / R7 / CI / host-js)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import plistlib
import shutil
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind, current_platform
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install import shim, updater
from mindie_agent.knowledge.snapshot import resolve_active_feeds_root

from .test_install_and_updater import _build_synthetic_wheel

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_PY = REPO_ROOT / "scripts" / "install.py"
HOST_JS_DIR = REPO_ROOT / "packages" / "mindie-host-js"
CORPORA_SRC = REPO_ROOT / "corpora"


def _load_script_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_exec(path: Path, body: str = "#!/usr/bin/env sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")
    if os.name != "nt":
        path.chmod(0o755)
    return path


def _build_corpora_tarball(archive_path: Path, *, corpus_version: str, marker: str) -> tuple[Path, str]:
    """Create a valid minimal mindie-corpus/3 tarball with unique content for distinct SHA."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.dumps(
        {
            "schema": "mindie-corpus/3",
            "corpus_version": corpus_version,
            "marker": marker,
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
    sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    return archive_path, sha


# ---------------------------------------------------------------------------
# 1. LIVE P1 NEW-UV-OVERRIDE-SPACE-001 (install.py, updater.py, check_r7_wheel_smoke.py)
# ---------------------------------------------------------------------------


def _expect_uv_override_failure(backend: str, uv_bin: Path | str | None) -> bool:
    # All three offline consumers use the stdlib venv and pip on Windows.
    if backend == "pip-only" or sys.platform == "win32":
        return False
    if uv_bin is None and os.environ.get("CI"):
        pytest.fail("uv must be available to exercise the automatic offline backend in CI")
    if backend == "auto-conflicting-override" and uv_bin is None:
        pytest.skip("The conflicting requirements.txt override requires uv")
    return backend == "auto-conflicting-override"


@pytest.mark.tier1
@pytest.mark.parametrize("consumer", ["updater", "r7", "standalone"])
@pytest.mark.parametrize("backend", ["auto", "auto-conflicting-override", "pip-only"])
def test_offline_wheelhouse_installs_from_relative_cjk_paths(
    consumer: str, backend: str, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Leave room for the generation and ensurepip's nested paths under Windows MAX_PATH.
    workspace = tmp_path_factory.mktemp("cjk") / "测试 目录"
    wheelhouse = Path("wheel house")
    _build_synthetic_wheel(workspace / wheelhouse, "0.2.0")
    pip_only = backend == "pip-only"
    conflicting_override = backend == "auto-conflicting-override"
    pin = "9.9.9" if conflicting_override else "0.2.0"
    (workspace / wheelhouse / "requirements.txt").write_text(f"mindie-agent=={pin}\n", encoding="utf-8", newline="\n")
    temp_dir = workspace / "temp space"
    temp_dir.mkdir()
    monkeypatch.chdir(workspace)
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(temp_dir))
    monkeypatch.setenv("UV_CACHE_DIR", "uv cache")
    if pip_only:
        (workspace / "empty-bin").mkdir()
        monkeypatch.setenv("PATH", str(workspace / "empty-bin"))

    if consumer == "updater":
        failure = (
            pytest.raises(PreconditionError, match=r"Offline wheel install failed.*[\s\S]*9\.9\.9")
            if _expect_uv_override_failure(backend, updater._find_uv_binary(current_platform()))
            else nullcontext()
        )
        with failure as rejected:
            _, slot_dir = updater.build_candidate_slot(
                data_home=Path("upd data"),
                wheelhouse_dir=wheelhouse,
                version="0.2.0",
                airgap=True,
                no_uv=pip_only,
            )
        if rejected:
            assert not list(Path("upd data/runtime/runtimes").iterdir())
            return
        assert (slot_dir / ".ready").is_file()
        python = updater.slot_python_path(slot_dir)
    elif consumer == "r7":
        from scripts.release import check_r7_wheel_smoke as r7

        failure = (
            pytest.raises(r7.R7SmokeError, match=r"uv pip offline install failed.*[\s\S]*9\.9\.9")
            if _expect_uv_override_failure(backend, shutil.which("uv"))
            else nullcontext()
        )
        with failure as rejected:
            python, cli = r7._create_venv_and_install(Path("r7 venv"), wheelhouse, dict(os.environ))
        if rejected:
            return
        assert cli.is_file()
    else:
        inst = _load_script_module("_t1p_standalone_offline", INSTALL_PY)
        # This wheel exercises runtime installation and has no host-registration module.
        # Keep the real uv executable discoverable without exposing unrelated host binaries.
        installer_bin = workspace / "installer bin"
        installer_bin.mkdir()
        if not pip_only and sys.platform != "win32":
            uv_bin = inst._find_uv_binary_standalone(inst._current_platform())
            if uv_bin is not None:
                (installer_bin / "uv").symlink_to(uv_bin.resolve())
        monkeypatch.setenv("PATH", str(installer_bin))
        opts = inst._parse_cli_args(
            ["--airgap", "--wheelhouse", str(wheelhouse), "--skip-corpora",
             "--data-home", "sa data", "--config-home", "sa config", "--json"]
            + (["--no-uv"] if pip_only else [])
        )
        data_home = workspace / "sa data"
        failure = (
            pytest.raises(inst._InstallCliError, match=r"uv pip install failed.*[\s\S]*9\.9\.9")
            if _expect_uv_override_failure(backend, inst._find_uv_binary_standalone(inst._current_platform()))
            else nullcontext()
        )
        with failure as rejected:
            rc, receipt = inst._run_standalone_install(opts, 0.0)
        if rejected:
            assert updater.read_pointers(data_home, strict=True) is None
            return
        assert rc == 0 and receipt["version"] == "0.2.0", receipt
        pointers = updater.read_pointers(data_home, strict=True)
        assert pointers.current == receipt["slot_id"]
        python = updater.slot_python_path(data_home / "runtime" / "runtimes" / pointers.current)

    result = run_owned(ProcessSpec(
        (str(python.absolute()), "-I", "-B", "-m", "mindie_agent", "--version"),
        Deadline.from_timeout(15),
    ))
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == b"mindie-agent 0.2.0"
    assert list(temp_dir.iterdir()) == []


@pytest.mark.tier0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Exercises Linux host discovery without app bundles")
def test_standalone_auto_detects_linux_hosts_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inst = _load_script_module("_t1p_linux_host_discovery", INSTALL_PY)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    data_home = tmp_path / "data"
    config_home = tmp_path / "config"
    args = [
        "--host", "auto", "--dry-run", "--json",
        "--data-home", str(data_home), "--config-home", str(config_home),
    ]
    assert inst.main(args) == 0
    empty_plan = json.loads(capsys.readouterr().out)["plan"]
    assert empty_plan["selected_hosts"] == []
    assert all(item["binary_path"] is None for item in empty_plan["detections"])

    agy = _make_exec(bin_dir / "antigravity", "#!/bin/sh\nexit 0\n")
    wb = _make_exec(bin_dir / "workbuddy", "#!/bin/sh\nexit 0\n")
    assert inst.main(args) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["selected_hosts"] == ["agy", "wb"]
    assert {item["host_id"]: item["binary_path"] for item in plan["detections"] if item["installed"]} == {
        "agy": str(agy),
        "wb": str(wb),
    }
    assert not data_home.exists() and not config_home.exists()


def _require_macos_app_executable(app_name: str) -> Path:
    contents = Path("/Applications") / app_name / "Contents"
    manifest = contents / "Info.plist"
    if not manifest.is_file():
        pytest.skip(f"{app_name} is required in /Applications")
    return contents / "MacOS" / plistlib.loads(manifest.read_bytes())["CFBundleExecutable"]


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "darwin", reason="App bundle discovery requires a native macOS installation")
@pytest.mark.parametrize(("host_id", "app_name"), [("agy", "Antigravity.app"), ("wb", "WorkBuddy.app")])
def test_standalone_auto_detects_macos_app_bundles(
    host_id: str, app_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    executable = _require_macos_app_executable(app_name)
    assert executable.is_file() and os.access(executable, os.X_OK)

    inst = _load_script_module("_t1p_macos_host_discovery", INSTALL_PY)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    data_home = tmp_path / "data"
    config_home = tmp_path / "config"
    assert inst.main([
        "--host", "auto", "--dry-run", "--json",
        "--data-home", str(data_home), "--config-home", str(config_home),
    ]) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert host_id in plan["selected_hosts"]
    detection = next(item for item in plan["detections"] if item["host_id"] == host_id)
    assert detection["installed"] and Path(detection["binary_path"]) == executable
    assert not data_home.exists() and not config_home.exists()


# ---------------------------------------------------------------------------
# 2. H1H2 P2: Win32 non-ASCII CLI wrapper sidecar & exit-code propagation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_t1p_02_non_ascii_win32_wrapper_handoff_uses_signed_python_sidecar(
    tmp_path: Path,
) -> None:
    """The ASCII wrapper exits its batch context and delegates to the selected Python via the sidecar."""
    cn_py = _make_exec(tmp_path / "用户 张三" / "Python313" / "python.exe", "MZ")
    res = shim.write_shim_and_wrapper(
        data_home=tmp_path / "shim_data",
        signed_python=cn_py,
        platform_kind=PlatformKind.WIN32,
    )
    cmd_bytes = res.cli_wrapper_path.read_bytes()
    cmd_text = cmd_bytes.decode("ascii")
    assert "\r\n" in cmd_text
    assert "py.exe" not in cmd_text.lower()
    assert "mindie-agent.launcher.ps1" in cmd_text
    assert cmd_text.splitlines()[-1].startswith('(goto) 2>nul & "')

    ps1_text = (res.cli_wrapper_path.parent / "mindie-agent.launcher.ps1").read_text(encoding="ascii")
    assert "-ErrorAction Stop" in ps1_text
    assert "$cfg.python" in ps1_text
    assert "if ($null -eq $LASTEXITCODE)" in ps1_text
    assert "exit $LASTEXITCODE" in ps1_text

    launcher_meta = json.loads(
        (res.cli_wrapper_path.parent / "mindie-agent.launcher.json").read_text(encoding="utf-8")
    )
    assert launcher_meta["python"] == str(cn_py)

    # Standalone scripts/install.py matches shim.py byte-for-byte
    inst = _load_script_module("_t1p_install_mod_02", INSTALL_PY)
    sa_cmd = tmp_path / "sa_data" / "bin" / "mindie-agent.cmd"
    inst._write_win_cli_wrapper_standalone(sa_cmd, cn_py)
    assert sa_cmd.read_bytes() == cmd_bytes
    assert sa_cmd.with_suffix("").read_bytes() == res.cli_wrapper_path.with_suffix("").read_bytes()
    assert (sa_cmd.parent / "mindie-agent.launcher.ps1").read_bytes() == (
        res.cli_wrapper_path.parent / "mindie-agent.launcher.ps1"
    ).read_bytes()
    assert (sa_cmd.parent / "mindie-agent.launcher.json").read_bytes() == (
        res.cli_wrapper_path.parent / "mindie-agent.launcher.json"
    ).read_bytes()

    # Generated mindie_shim.py strictly < 50 lines and synced between shim.py and install.py
    shim_src = shim.render_shim_source()
    assert len(shim_src.splitlines()) < 50
    assert shim_src == inst._SHIM_TEMPLATE


# ---------------------------------------------------------------------------
# 3. H1H2 P2: scripts/install.py Windows \\?\ boundaries & pre-build validation
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_standalone_atomic_write_cleans_up_after_failed_replace(tmp_path: Path) -> None:
    inst = _load_script_module("_t1p_install_mod_03", INSTALL_PY)

    atomic_target = tmp_path / "nested" / "atomic.json"
    inst._atomic_write_bytes(atomic_target, b'{"ok":true}\n')
    assert json.loads(atomic_target.read_bytes()) == {"ok": True}

    blocked_target = atomic_target.with_name("existing-directory")
    blocked_target.mkdir()
    with pytest.raises(OSError):
        inst._atomic_write_bytes(blocked_target, b"replacement")
    assert blocked_target.is_dir()
    assert set(atomic_target.parent.iterdir()) == {atomic_target, blocked_target}


@pytest.mark.tier0
@pytest.mark.parametrize(("label", "limit"), [("venv_dir", 248), ("slot_python", 260)])
def test_standalone_windows_path_length_boundaries(label: str, limit: int) -> None:
    inst = _load_script_module("_t1p_win_path_boundaries", INSTALL_PY)
    parent = "C:\\workspace\\"
    leaf = "a" * (limit - len(parent) - 1)
    short_path = Path(inst.to_win_extended_path(parent + leaf, force=True))
    long_path = Path(inst.to_win_extended_path(parent + leaf + "a", force=True))
    assert str(long_path).startswith("\\\\?\\C:\\")
    inst._check_win_path_length(label, short_path, limit)
    with pytest.raises(inst._InstallCliError, match=rf"'{label}'.*\({limit} >= {limit} chars") as blocked:
        inst._check_win_path_length(label, long_path, limit)
    assert blocked.value.error_code == "LONG_PATH_EXCEEDED"
    assert blocked.value.exit_code == 10


@pytest.mark.tier0
def test_standalone_subprocess_path_validation_uses_native_policy(tmp_path: Path) -> None:
    inst = _load_script_module("_t1p_win_subprocess_paths", INSTALL_PY)

    def validate(root: Path) -> None:
        venv = root / "runtime" / "runtimes" / "win32-x86_64-py313-0.2.0-908c716d" / ".venv"
        inst._validate_win_subprocess_paths(
            venv_dir=venv,
            cand_py=venv / "Scripts" / "python.exe",
            signed_python=Path(r"C:\Python313\python.exe"),
            wh_dir=Path(r"C:\Temp\wh"),
            shim_path=root / "current" / "mindie_shim.py",
            wrapper_path=root / "bin" / "mindie-agent.cmd",
            uv_cache=root / "uv-cache",
            uv_bin=Path(r"C:\Tools\uv.exe"),
        )

    validate(Path("C:\\" + "a" * 98))
    deep_root = Path("C:\\" + "d" * 202)
    long_paths_enabled = True
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
            ) as key:
                long_paths_enabled = winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
        except FileNotFoundError:
            long_paths_enabled = False

    if long_paths_enabled:
        validate(deep_root)
        return

    with pytest.raises(inst._InstallCliError, match="'venv_dir'") as blocked:
        validate(deep_root)
    assert blocked.value.error_code == "LONG_PATH_EXCEEDED"
    assert blocked.value.exit_code == 10

    long_data = tmp_path / ("x" * max(1, 248 - len(str(tmp_path)) - 1))
    wheelhouse = tmp_path / "wheelhouse"
    _build_synthetic_wheel(wheelhouse, "0.2.0")
    opts = inst._parse_cli_args(
        [
            "--airgap", "--no-uv", "--skip-corpora", "--wheelhouse", str(wheelhouse),
            "--data-home", str(long_data), "--config-home", str(tmp_path / "config"),
        ]
    )
    with pytest.raises(inst._InstallCliError, match="'data_home'") as blocked:
        inst._run_standalone_install(opts, 0.0)
    assert blocked.value.error_code == "LONG_PATH_EXCEEDED"
    assert not long_data.exists()


# ---------------------------------------------------------------------------
# 4. H1H2 P2: Airgap PIP_* isolation in install.py & updater.py
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_airgap_isolates_pip_install_and_online_env_preserves_enterprise_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--airgap clears PIP_TARGET/PIP_PREFIX/PIP_USER/all PIP_*; non-airgap preserves intranet proxy/CA/TLS/pip."""
    inst = _load_script_module("_t1p_install_mod_04", INSTALL_PY)
    base_env = {
        "PATH": "/usr/bin:/bin",
        "HTTPS_PROXY": "https://proxy.example.com:8080",
        "SSL_CERT_FILE": "/etc/ssl/corp-ca.pem",
        "MINDIE_INSECURE_TLS": "1",
        "GIT_SSL_NO_VERIFY": "1",
        "PIP_TARGET": str(tmp_path / "pip target"),
        "PIP_PREFIX": "/tmp/evil-prefix",
        "PIP_USER": "1",
        "PIP_ROOT": "/tmp/evil-root",
        "PIP_CONFIG_FILE": "/etc/corp/pip.conf",
        "PIP_FIND_LINKS": "https://packages.example/links",
        "PIP_INDEX_URL": "https://packages.example/simple",
        "PIP_EXTRA_INDEX_URL": "https://packages.example/extra",
        "PIP_BREAK_SYSTEM_PACKAGES": "1",
        "pip_custom_flag": "yes",
    }

    # (a) scripts/install.py::_build_slot_install_env
    airgap_env = inst._build_slot_install_env(
        base_env=base_env,
        uv_cache=tmp_path / "uv",
        airgap=True,
        ca_bundle=None,
        index_url="https://ignored.example/simple",
    )
    for blocked in (
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_USER",
        "PIP_ROOT",
        "PIP_FIND_LINKS",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "PIP_BREAK_SYSTEM_PACKAGES",
        "pip_custom_flag",
    ):
        assert blocked not in airgap_env, f"{blocked} leaked into --airgap env"
    assert airgap_env["PIP_CONFIG_FILE"] == os.devnull
    assert airgap_env["PIP_NO_INDEX"] == "1"
    assert airgap_env["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"
    assert airgap_env["HTTPS_PROXY"] == "https://proxy.example.com:8080"
    assert airgap_env["MINDIE_INSECURE_TLS"] == "1"
    assert airgap_env["GIT_SSL_NO_VERIFY"] == "1"

    online_env = inst._build_slot_install_env(
        base_env=base_env,
        uv_cache=tmp_path / "uv",
        airgap=False,
        ca_bundle=None,
        index_url=None,
    )
    assert online_env["PIP_CONFIG_FILE"] == "/etc/corp/pip.conf"
    assert online_env["PIP_TARGET"] == str(tmp_path / "pip target")
    assert online_env["HTTPS_PROXY"] == "https://proxy.example.com:8080"
    assert online_env["SSL_CERT_FILE"] == "/etc/ssl/corp-ca.pem"
    assert online_env["MINDIE_INSECURE_TLS"] == "1"
    assert online_env["GIT_SSL_NO_VERIFY"] == "1"

    # An inherited PIP_TARGET can divert pip's install outside the candidate venv.
    wh_dir = tmp_path / "wh"
    _build_synthetic_wheel(wh_dir, "0.2.0")
    target = tmp_path / "pip target"
    monkeypatch.setenv("PIP_TARGET", str(target))
    monkeypatch.setenv("PIP_INDEX_URL", "https://packages.example/simple")
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)

    _, slot_dir = updater.build_candidate_slot(
        data_home=tmp_path / "upd_airgap",
        wheelhouse_dir=wh_dir,
        version="0.2.0",
        no_uv=True,
        airgap=True,
    )
    assert updater.probe_candidate_slot(slot_dir, expected_version="0.2.0").ok
    assert not target.exists()


# ---------------------------------------------------------------------------
# 5. H1H2 P2: updater.apply_update() stages corpus & publishes ONLY after activation
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("candidate", ["probe-a", "probe-b", "cas-race", "success"])
def test_update_activation_controls_corpus_publication(tmp_path: Path, candidate: str) -> None:
    data_home = tmp_path / "data"
    corp_v1, sha_v1 = _build_corpora_tarball(tmp_path / "v1.tar.gz", corpus_version="0.2.0", marker="v1")
    corp_v2, sha_v2 = _build_corpora_tarball(tmp_path / "v2.tar.gz", corpus_version="0.2.9", marker="v2")
    wh_v1 = tmp_path / "wh_v1"
    _build_synthetic_wheel(wh_v1, "0.2.0")
    initial = updater.apply_update(
        data_home=data_home, wheelhouse_dir=wh_v1, corpora_source=corp_v1,
        no_uv=True, airgap=True, refresh_hosts=False,
    )
    assert initial.outcome is OutcomeState.SUCCEEDED, initial
    runtime = data_home / "runtime"
    feeds = data_home / "kb" / "feeds"
    feeds_ptr = feeds / "active-pointer.json"
    snap_ptr = data_home / "kb" / "snapshots" / "active-pointer.json"
    v1_feeds_bytes = feeds_ptr.read_bytes()
    v1_snap_bytes = snap_ptr.read_bytes()
    v2_release = feeds / "r" / sha_v2[:16]
    shims_before = shim.shim_path_for(data_home).read_bytes()

    # The real MCP subprocess observes the staging directory before CAS. For the
    # race case it also publishes a competing, fully formed runtime pointer.
    mcp_prelude = (
        "from pathlib import Path\n"
        f"assert Path({str(feeds_ptr)!r}).read_bytes() == {v1_feeds_bytes!r}\n"
        f"assert Path({str(snap_ptr)!r}).read_bytes() == {v1_snap_bytes!r}\n"
        f"assert not Path({str(v2_release)!r}).exists()\n"
        f"stage, = Path({str(feeds / 'r')!r}).glob('.s-*')\n"
        "assert len(stage.name) <= 12\n"
        "assert (stage / 'compact-paths.json').is_file()\n"
    )
    if candidate == "cas-race":
        competing = updater.cas_switch_pointers(
            data_home=tmp_path / "competing", new_current="competing-slot", channel_revision=9,
        )
        competing_file = runtime / "competing.json"
        competing_file.write_bytes((tmp_path / "competing/runtime/pointers.json").read_bytes())
        mcp_prelude += f"Path({str(competing_file)!r}).replace({str(runtime / 'pointers.json')!r})\n"

    wh_v2 = tmp_path / "wh_v2"
    _build_synthetic_wheel(
        wh_v2, "0.2.1", inject_torch_npu=candidate == "probe-a",
        omit_kb_tools=candidate == "probe-b", mcp_prelude=mcp_prelude,
    )
    options = dict(
        data_home=data_home, wheelhouse_dir=wh_v2, corpora_source=corp_v2,
        no_uv=True, airgap=True, refresh_hosts=False,
    )
    if candidate == "cas-race":
        with pytest.raises(PreconditionError, match="competing-slot") as exc:
            updater.apply_update(**options)
        assert exc.value.error_code == "POINTER_CAS_MISMATCH"
        assert updater.read_pointers(data_home, strict=True) == competing
    else:
        update = updater.apply_update(**options)
        if candidate == "success":
            assert update.outcome is OutcomeState.SUCCEEDED and update.probe.ok, update
            assert update.previous_slot_id == initial.slot_id
            assert updater.read_pointers(data_home, strict=True).current == update.slot_id
            assert resolve_active_feeds_root(
                data_home / "kb", allow_env_override=False, allow_repo_fallback=False,
            ) == (v2_release, sha_v2, "0.2.9")
            assert snap_ptr.read_bytes() != v1_snap_bytes
            assert shim.verify_shim_readonly(data_home=data_home).ok
        else:
            assert update.outcome is OutcomeState.FAILED and update.error_code == "PROBE_FAILED", update
            assert update.probe.probe_a_ok == (candidate == "probe-b") and not update.probe.probe_b_ok
            if candidate == "probe-b":
                assert update.probe.details.startswith("mcp_missing_required_tools:"), update.probe.details
            assert updater.read_pointers(data_home, strict=True) == initial.pointers
            assert shim.shim_path_for(data_home).read_bytes() == shims_before

    if candidate != "success":
        assert feeds_ptr.read_bytes() == v1_feeds_bytes
        assert snap_ptr.read_bytes() == v1_snap_bytes
        assert {path.name for path in (feeds / "r").iterdir()} == {sha_v1[:16]}
        assert {path.name for path in (runtime / "runtimes").iterdir()} == {initial.slot_id}
    assert not list((feeds / "r").glob(".s-*"))


# ---------------------------------------------------------------------------
# 6. H1H2 P2: CI/Release license header gate wiring & host-js fileURLToPath
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1p_06_workflows_wire_license_headers_and_host_js_handles_spaces_and_cjk(
    tmp_path: Path,
) -> None:
    """ci.yml & release.yml run check_license_headers.py; host-js test.mjs uses fileURLToPath cleanly."""
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    rel_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "python3 scripts/ci/check_license_headers.py" in ci_text
    assert "python3 scripts/ci/check_license_headers.py" in rel_text

    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")

    # Copy packages/mindie-host-js into a directory with spaces and Chinese chars and run node --test
    cjk_pkg = tmp_path / "测试 目录" / "host js pkg"
    shutil.copytree(HOST_JS_DIR, cjk_pkg)
    proc = run_owned(ProcessSpec(
        (node_bin, "--test", str(cjk_pkg / "test.mjs")),
        Deadline.from_timeout(30),
        cwd=tmp_path,
    ))
    assert proc.exit_code == 0, (proc.stdout, proc.stderr)


@pytest.mark.tier1
def test_node_throttles_using_python_update_state(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")
    checked_at = 1_700_000_000.125
    state = updater.UpdateState(checked_at, checked_at, 0, 0.0, None, None, None)
    state_file = updater.write_update_state(state, cache_home=tmp_path / "更新 cache")
    due_at = checked_at + updater.UPDATE_CHECK_INTERVAL_S
    times = (due_at - 0.001, due_at)
    script = f"""
import {{ maybeTriggerAsyncUpdate }} from {json.dumps((HOST_JS_DIR / "index.mjs").as_uri())};
const [updateStateFile, ...times] = process.argv.slice(1);
const decisions = times.map(epoch => maybeTriggerAsyncUpdate({{
    env: {{}},
    dataDirs: {{ updateStateFile }},
    nowMs: Math.round(Number(epoch) * 1000),
    hasActiveWork: () => true,
}}));
console.log(JSON.stringify(decisions));
"""
    result = run_owned(ProcessSpec(
        (node_bin, "--input-type=module", "-e", script, str(state_file), *(str(epoch) for epoch in times)),
        Deadline.from_timeout(10),
        cwd=tmp_path,
    ))
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == [
        {
            "triggered": False,
            "reason": "active_work" if updater.should_check_for_update(state, now_epoch=epoch) else "throttled",
        }
        for epoch in times
    ]


@pytest.mark.tier1
@pytest.mark.parametrize("damage", ["compact-map", "missing-release"])
def test_doctor_uses_the_active_release_even_with_valid_local_units(tmp_path: Path, damage: str) -> None:
    from mindie_agent.install import doctor

    archive, digest = _build_corpora_tarball(tmp_path / "feed.tar.gz", corpus_version="0.2.9", marker="active")
    data = tmp_path / "data"
    release = updater.ingest_corpora_archive(archive, data_home=data, expected_sha256=digest)
    local = data / "kb" / "local"
    shutil.copytree(CORPORA_SRC / "nodes" / "infer-core" / "concepts" / "models-and-modules" / "mla-dsa-indexer",
                    local / "nodes" / "infer-core" / "concepts" / "models-and-modules" / "mla-dsa-indexer")
    report = doctor.run_doctor_checks(data_home=data, host_installers={})
    by_name = {check.name: check for check in report.checks}
    assert by_name["kb_corpora"].status == "ok" and str(release) in by_name["kb_corpora"].details
    assert by_name["kb_local"].status == "info" and "units=0," not in by_name["kb_local"].details

    if damage == "compact-map":
        (release / "compact-paths.json").write_text('{"files":null}', encoding="utf-8")
    else:
        release.rename(release.with_name("inactive-release"))
    report = doctor.run_doctor_checks(data_home=data, host_installers={})
    by_name = {check.name: check for check in report.checks}
    active = by_name["kb_corpora"]
    assert active.status == "fail" and active.error_code == "KB_FEED_INVALID"
    assert str(release) in active.details
    assert by_name["kb_local"].status == "info" and "units=0," not in by_name["kb_local"].details
    assert not report.ok


@pytest.mark.tier0
@pytest.mark.parametrize("consumer", ["updater", "bootstrap"])
@pytest.mark.parametrize("manifest", [None, b"null", b'{"schema":"mindie-corpus/3","corpus_version":"invalid"}'])
def test_verified_corpus_without_semantic_identity_is_never_published(
    tmp_path: Path, consumer: str, manifest: bytes | None,
) -> None:
    archive = tmp_path / "bad-corpus.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        unit = b"# corpus data"
        entry = tarfile.TarInfo("nodes/example/unit-example.md")
        entry.size = len(unit)
        bundle.addfile(entry, io.BytesIO(unit))
        if manifest is not None:
            entry = tarfile.TarInfo("corpus-manifest.json")
            entry.size = len(manifest)
            bundle.addfile(entry, io.BytesIO(manifest))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    data = tmp_path / "data"
    if consumer == "updater":
        ingest, error = updater.ingest_corpora_archive, PreconditionError
    else:
        bootstrap = _load_script_module("_route_c_bootstrap", INSTALL_PY)
        ingest, error = bootstrap._ingest_corpora_standalone, bootstrap._InstallCliError

    with pytest.raises(error) as checksum_error:
        ingest(archive, data_home=data, expected_sha256="f" * 64)
    assert checksum_error.value.error_code == "CHECKSUM_MISMATCH"
    with pytest.raises(error) as manifest_error:
        ingest(archive, data_home=data, expected_sha256=digest)
    assert manifest_error.value.error_code == "CORPORA_MANIFEST_INVALID"
    feeds = data / "kb" / "feeds"
    assert not (feeds / "active-pointer.json").exists()
    assert not list((feeds / "r").iterdir())
