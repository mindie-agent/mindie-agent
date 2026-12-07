# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Security and lifecycle regression tests for uninstall (P0-2, P1-1, P1-2), slot reuse (P2-2), and 49L shim."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from mindie_agent.core.locks import acquire_generation_lease
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind, current_platform
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.install import installer, shim, updater

from .test_install_and_updater import _host_command

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_probe_wheel(dest_dir: Path, version: str = "0.2.0") -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl = dest_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist_info = f"mindie_agent-{version}.dist-info"
    main_py = (
        "import json, sys\n"
        "from mindie_agent import __version__\n"
        "if __name__ == '__main__':\n"
        "    args = sys.argv[1:]\n"
        "    if args == ['--version']:\n"
        "        sys.stdout.write(f'mindie-agent {__version__}\\n')\n"
        "        raise SystemExit(0)\n"
        "    if args[:2] == ['mcp', 'serve']:\n"
        "        for raw in sys.stdin:\n"
        "            line = raw.strip()\n"
        "            if not line:\n"
        "                continue\n"
        "            req = json.loads(line)\n"
        "            mid, method = req.get('id'), req.get('method')\n"
        "            if method == 'initialize':\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'mindie-agent', 'version': __version__}}}\n"
        "            elif method == 'tools/list':\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': [{'name': 'kb_query'}, {'name': 'kb_explain'}]}}\n"
        "            else:\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {}}\n"
        "            sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "        raise SystemExit(0)\n"
        "    raise SystemExit(0)\n"
    )
    members = {
        "mindie_agent/__init__.py": f'__version__ = "{version}"\n'.encode(),
        "mindie_agent/__main__.py": main_py.encode(),
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\nName: mindie-agent\nVersion: {version}\n".encode(),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record_lines: list[str] = []
    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, payload in members.items():
            zf.writestr(rel, payload)
            digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
            record_lines.append(f"{rel},sha256={digest},{len(payload)}")
        rec_rel = f"{dist_info}/RECORD"
        record_lines.append(f"{rec_rel},,")
        zf.writestr(rec_rel, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return whl


@pytest.fixture
def isolated_host_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "host-bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir


def _seed_codex_config(home: Path) -> Path:
    config = home / ".codex" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        '[mcp_servers.user_tool]\ncommand = "user-tool"\n\n'
        '[mcp_servers.mindie_agent]\ncommand = "mindie-agent"\n',
        encoding="utf-8",
    )
    return config


def _seed_minimal_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    data_home = tmp_path / "mindie_data"
    config_home = tmp_path / "mindie_cfg"
    config_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(config_home))

    shim.write_shim_and_wrapper(data_home=data_home, config_home=config_home)
    shim.expose_posix_user_bin_symlinks(data_home)
    slot_dir = data_home / "runtime" / "runtimes" / "linux-x86_64-0.2.0-aaa11111"
    slot_dir.mkdir(parents=True, exist_ok=True)
    (slot_dir / "marker.txt").write_text("active\n", encoding="utf-8")
    (data_home / "runtime" / "pointers.json").write_text(
        json.dumps({"schema": "mindie-runtime-pointers/1", "current": slot_dir.name, "previous": None}) + "\n",
        encoding="utf-8",
    )
    (config_home / "privacy.json").write_text('{"schema": "mindie-consent/1", "tier": "local-only"}\n', encoding="utf-8")
    (config_home / "machines.json").write_text('{"machines": {}}\n', encoding="utf-8")
    return home, data_home, config_home, slot_dir


def _assert_shared_launchers(home: Path, data_home: Path) -> None:
    assert (data_home / "current" / "mindie_shim.py").is_file()
    assert (data_home / "bin" / "mindie").is_file()
    if os.name == "nt":
        assert (data_home / "bin" / "mindie.cmd").is_file()
        assert (data_home / "bin" / "mindie-agent.cmd").is_file()
    else:
        assert (home / ".local" / "bin" / "mindie").is_symlink()


# ---------------------------------------------------------------------------
# 1. P0-2: validate_uninstall_roots & managed-subpath purge
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize(
    "bad_root",
    [
        Path("/"),
        Path("/etc"),
        Path("/tmp"),
        Path("/usr"),
        Path("/usr/local"),
        Path("/var/tmp"),
        Path("/home/alice"),
        Path("/Users/alice"),
        Path("/Volumes/MacintoshHD"),
        Path("/home/alice/.local/share"),
        Path("/Users/alice/.config"),
    ],
)
def test_p0_2_rejects_broad_posix_roots(tmp_path: Path, bad_root: Path) -> None:
    safe_other = tmp_path / "safe_other"
    with pytest.raises(PreconditionError) as exc_data:
        installer.validate_uninstall_roots(bad_root, safe_other, purge_data=False)
    assert exc_data.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    with pytest.raises(PreconditionError) as exc_cfg:
        installer.validate_uninstall_roots(safe_other, bad_root, purge_data=True)
    assert exc_cfg.value.error_code == "UNSAFE_UNINSTALL_ROOT"


@pytest.mark.tier1
@pytest.mark.parametrize(
    "bad_win_root",
    [
        "C:\\",
        "C:\\Windows",
        "C:\\Windows\\System32",
        "C:\\Program Files",
        "C:\\ProgramData",
        "C:\\Users",
        "C:\\Users\\alice",
        "C:\\Users\\alice\\AppData",
        "C:\\Users\\alice\\AppData\\Local",
        "C:\\Users\\alice\\AppData\\Local\\Temp",
        "\\\\fileserver\\share",
    ],
)
def test_p0_2_rejects_broad_windows_roots(bad_win_root: str) -> None:
    safe_win = "C:\\Users\\alice\\AppData\\Local\\mindie-agent"
    safe_cfg = "C:\\Users\\alice\\.mindie"
    with pytest.raises(PreconditionError) as exc_d:
        installer.validate_uninstall_roots(
            bad_win_root, safe_cfg, purge_data=True, platform_kind=PlatformKind.WIN32
        )
    assert exc_d.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    with pytest.raises(PreconditionError) as exc_c:
        installer.validate_uninstall_roots(
            safe_win, bad_win_root, purge_data=True, platform_kind=PlatformKind.WIN32
        )
    assert exc_c.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    # Dedicated Windows MindIE dirs are accepted
    installer.validate_uninstall_roots(safe_win, safe_cfg, purge_data=True, platform_kind=PlatformKind.WIN32)


@pytest.mark.tier1
def test_p0_2_rejects_env_homes_git_symlinks_overlaps_and_live_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    xdg_data = tmp_path / "xdg_data"
    xdg_data.mkdir()
    safe_cfg = tmp_path / "safe_cfg"
    safe_data = tmp_path / "safe_data"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))

    # Rejects $HOME, ancestor of $HOME, and $XDG_DATA_HOME container
    for bad in (fake_home, tmp_path, xdg_data):
        with pytest.raises(PreconditionError) as exc:
            installer.validate_uninstall_roots(bad, safe_cfg, purge_data=False)
        assert exc.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    # Rejects .git repo root
    git_repo = tmp_path / "my_repo"
    (git_repo / ".git").mkdir(parents=True)
    with pytest.raises(PreconditionError) as exc_git:
        installer.validate_uninstall_roots(git_repo, safe_cfg, purge_data=False)
    assert exc_git.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    # Rejects symlink leaf on purge_data=True (leaving target untouched)
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    (real_target / "privacy.json").write_text('{"schema": "mindie-consent/1"}\n', encoding="utf-8")
    link_cfg = tmp_path / "cfg_link"
    link_cfg.symlink_to(real_target)
    with pytest.raises(PreconditionError) as exc_sym:
        installer.validate_uninstall_roots(safe_data, link_cfg, purge_data=True)
    assert exc_sym.value.error_code == "UNSAFE_UNINSTALL_ROOT"
    assert (real_target / "privacy.json").is_file()

    # Rejects overlapping roots: equal, config ancestor of data, config inside data/runtime
    for d_path, c_path in (
        (safe_data, safe_data),
        (safe_cfg / "nested_data", safe_cfg),
        (safe_data, safe_data / "runtime"),
        (safe_data, safe_data / "runtime" / "sub"),
    ):
        with pytest.raises(PreconditionError) as exc_ov:
            installer.validate_uninstall_roots(d_path, c_path, purge_data=False)
        assert exc_ov.value.error_code == "UNSAFE_UNINSTALL_ROOT"

    # Rejects root containing live package source outside runtime/runtimes/
    with pytest.raises(PreconditionError) as exc_live:
        installer.validate_uninstall_roots(REPO_ROOT, safe_cfg, purge_data=False)
    assert exc_live.value.error_code == "UNSAFE_UNINSTALL_ROOT"


@pytest.mark.tier1
@pytest.mark.usefixtures("isolated_host_bin")
def test_p0_2_rejects_unowned_dir_before_mutation_and_accepts_partial_mindie_without_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    codex_config = _seed_codex_config(home)
    original_config = codex_config.read_bytes()

    unowned_cfg = tmp_path / "unowned_cfg"
    unowned_cfg.mkdir()
    precious = unowned_cfg / "family_photos.txt"
    precious.write_text("keep me\n", encoding="utf-8")
    (unowned_cfg / "config.json").write_text('{"unrelated_app": true}\n', encoding="utf-8")

    safe_data = tmp_path / "safe_data"
    safe_data.mkdir()
    (safe_data / "campaigns").mkdir()

    with pytest.raises(PreconditionError) as exc_unowned:
        installer.uninstall_mindie_agent(
            installer.UninstallOptions(
                hosts=("all",),
                purge_data=True,
                data_home=safe_data,
                config_home=unowned_cfg,
            ),
        )
    assert exc_unowned.value.error_code == "UNOWNED_UNINSTALL_ROOT"
    assert codex_config.read_bytes() == original_config
    assert precious.is_file()

    # Partial/broken ~/.mindie (corrupt privacy.json, ZERO magic marker) MUST be accepted and purged!
    broken_cfg = tmp_path / "broken_cfg"
    broken_cfg.mkdir()
    (broken_cfg / "privacy.json").write_text("{corrupt-json", encoding="utf-8")
    broken_data = tmp_path / "broken_data"
    (broken_data / "runtime").mkdir(parents=True)
    (broken_data / "runtime" / "pointers.lock").write_text("", encoding="utf-8")

    rcpt = installer.uninstall_mindie_agent(
        installer.UninstallOptions(
            hosts=("all",),
            purge_data=True,
            data_home=broken_data,
            config_home=broken_cfg,
        ),
    )
    assert rcpt.outcome is OutcomeState.SUCCEEDED
    assert tomllib.loads(codex_config.read_text(encoding="utf-8"))["mcp_servers"] == {
        "user_tool": {"command": "user-tool"},
    }
    assert not broken_cfg.exists()
    assert not broken_data.exists()


@pytest.mark.tier1
@pytest.mark.usefixtures("isolated_host_bin")
def test_p0_2_managed_subpath_purge_preserves_unrelated_files_in_shared_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, data_home, config_home, _ = _seed_minimal_install(tmp_path, monkeypatch)
    codex_config = _seed_codex_config(home)
    original_config = codex_config.read_bytes()

    # Plant unrelated user files inside BOTH shared dirs
    user_cfg_note = config_home / "user_notes.txt"
    user_cfg_note.write_text("my notes\n", encoding="utf-8")
    user_unrelated_cfg = config_home / "config.json"
    user_unrelated_cfg.write_text('{"other_tool": 42}\n', encoding="utf-8")
    user_data_file = data_home / "my_precious_dataset.bin"
    user_data_file.write_bytes(b"dataset-bytes")
    cache_home = tmp_path / "external-cache"
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cache_home))
    (cache_home / "channels").mkdir(parents=True)
    cache_paths = (
        cache_home / "install-receipt.json",
        cache_home / "update-state.json",
        cache_home / "channels" / "aabb.json",
    )
    for path in cache_paths:
        path.write_bytes(b"{}\n")
    user_cache_file = cache_home / "other-tool.json"
    user_cache_file.write_bytes(b'{"owner":"other"}\n')
    (data_home / "campaigns" / "c1").mkdir(parents=True)
    (data_home / "campaigns" / "c1" / "state.json").write_text("{}\n", encoding="utf-8")

    # Dry-run purge touches nothing
    dry_rcpt = installer.uninstall_mindie_agent(
        installer.UninstallOptions(hosts=("all",), purge_data=True, dry_run=True, data_home=data_home, config_home=config_home),
    )
    assert dry_rcpt.outcome is OutcomeState.SUCCEEDED
    assert codex_config.read_bytes() == original_config
    codex_plan = next(receipt for receipt in dry_rcpt.host_receipts if receipt.host_id == "codex")
    assert codex_plan.written_paths == (codex_config,)
    assert (config_home / "privacy.json").is_file()
    assert (data_home / "campaigns" / "c1" / "state.json").is_file()
    assert config_home not in dry_rcpt.removed_paths
    assert data_home not in dry_rcpt.removed_paths
    assert all(path.is_file() for path in cache_paths)
    assert {cache_paths[0], cache_paths[1], cache_home / "channels"} <= set(dry_rcpt.removed_paths)

    # Real purge removes ONLY MindIE managed subpaths and preserves unrelated user files
    rcpt = installer.uninstall_mindie_agent(
        installer.UninstallOptions(hosts=("all",), purge_data=True, data_home=data_home, config_home=config_home),
    )
    assert rcpt.outcome is OutcomeState.SUCCEEDED
    assert "mindie_agent" not in tomllib.loads(codex_config.read_text(encoding="utf-8"))["mcp_servers"]
    assert not (config_home / "privacy.json").exists()
    assert not (config_home / "machines.json").exists()
    assert not (data_home / "campaigns").exists()
    assert not (data_home / "runtime").exists()
    assert not (data_home / "current").exists()
    assert user_cfg_note.is_file()
    assert user_unrelated_cfg.is_file()
    assert user_data_file.is_file()
    assert all(not path.exists() for path in cache_paths)
    assert user_cache_file.read_bytes() == b'{"owner":"other"}\n'


# ---------------------------------------------------------------------------
# 2. P1-1: Scoped --host & fail-fast HOST_UNINSTALL_FAILED
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.usefixtures("isolated_host_bin")
def test_p1_1_scoped_host_rejects_purge_and_preserves_shared_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, data_home, config_home, slot_dir = _seed_minimal_install(tmp_path, monkeypatch)
    codex_config = _seed_codex_config(home)
    original_codex = codex_config.read_bytes()
    claude_config = home / ".claude.json"
    claude_config.write_text('{"mcpServers": {"mindie-agent": {"command": "mindie-agent"}}}\n', encoding="utf-8")
    original_claude = claude_config.read_bytes()

    # Scoped --host + --purge-data MUST fail before touching anything
    with pytest.raises(PreconditionError) as exc_scoped:
        installer.uninstall_mindie_agent(
            installer.UninstallOptions(
                hosts=("codex",),
                purge_data=True,
                data_home=data_home,
                config_home=config_home,
            ),
        )
    assert exc_scoped.value.error_code == "SCOPED_HOST_PURGE_FORBIDDEN"
    assert codex_config.read_bytes() == original_codex
    assert claude_config.read_bytes() == original_claude

    # Scoped --host codex unregisters ONLY codex and leaves shared shims/symlinks/slots/data untouched!
    rcpt = installer.uninstall_mindie_agent(
        installer.UninstallOptions(
            hosts=("codex",),
            purge_data=False,
            data_home=data_home,
            config_home=config_home,
        ),
    )
    assert rcpt.outcome is OutcomeState.SUCCEEDED
    assert [receipt.host_id for receipt in rcpt.host_receipts] == ["codex"]
    assert tomllib.loads(codex_config.read_text(encoding="utf-8"))["mcp_servers"] == {
        "user_tool": {"command": "user-tool"},
    }
    assert claude_config.read_bytes() == original_claude
    assert rcpt.removed_paths == ()
    assert rcpt.removed_slots == ()
    _assert_shared_launchers(home, data_home)
    assert (data_home / "runtime" / "pointers.json").is_file()
    assert slot_dir.is_dir()
    assert (config_home / "privacy.json").is_file()


@pytest.mark.tier1
def test_p1_1_full_uninstall_aborts_before_shared_deletion_when_host_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_host_bin: Path,
) -> None:
    home, data_home, config_home, slot_dir = _seed_minimal_install(tmp_path, monkeypatch)
    codex_config = _seed_codex_config(home)
    bundle = codex_config.parent / "plugins" / "mindie-agent-bundle"
    bundle.mkdir(parents=True)
    codex_config.write_text(
        codex_config.read_text(encoding="utf-8")
        + '\n[marketplaces.mindie-agent-marketplace]\nsource_type = "local"\n'
        + f"source = {json.dumps(str(bundle))}\n",
        encoding="utf-8",
    )
    original_config = codex_config.read_bytes()
    _host_command(
        isolated_host_bin,
        "codex",
        "import sys\n"
        "if sys.argv[1:] != ['plugin', 'marketplace', 'remove', 'mindie-agent-marketplace']:\n"
        "    sys.exit(2)\n"
        "print('marketplace registry is locked', file=sys.stderr)\n"
        "sys.exit(23)\n",
    )

    rcpt = installer.uninstall_mindie_agent(
        installer.UninstallOptions(
            hosts=("all",),
            purge_data=True,
            data_home=data_home,
            config_home=config_home,
        ),
    )
    assert rcpt.outcome is OutcomeState.FAILED
    assert rcpt.error_code == "HOST_UNINSTALL_FAILED"
    codex_receipt = next(receipt for receipt in rcpt.host_receipts if receipt.host_id == "codex")
    assert codex_receipt.outcome is OutcomeState.FAILED
    assert "exit=23" in codex_receipt.message
    assert "marketplace registry is locked" in codex_receipt.message
    assert codex_config.read_bytes() == original_config
    assert bundle.is_dir()
    assert rcpt.removed_paths == ()
    assert rcpt.removed_slots == ()
    _assert_shared_launchers(home, data_home)
    assert (data_home / "runtime" / "pointers.json").is_file()
    assert slot_dir.is_dir()
    assert (config_home / "privacy.json").is_file()


# ---------------------------------------------------------------------------
# 3. P1-2: Race-free .inuse guard, self-running detection & deferred receipt
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.usefixtures("isolated_host_bin")
def test_p1_2_inuse_cross_process_and_self_running_slot_deferred_honestly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, data_home, config_home, active_slot = _seed_minimal_install(tmp_path / "managed data's root", monkeypatch)
    codex_config = _seed_codex_config(home)
    inactive_slot = data_home / "runtime" / "runtimes" / "linux-x86_64-0.1.0-old00000"
    inactive_slot.mkdir(parents=True, exist_ok=True)
    (inactive_slot / "old.txt").write_text("old\n", encoding="utf-8")

    # 1. Cross-process child holding a shared .inuse lease
    locker_code = (
        "import sys\n"
        "from mindie_agent.core.locks import acquire_generation_lease\n"
        "with acquire_generation_lease(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    with spawn_owned(SpawnSpec(
        (sys.executable, "-B", "-c", locker_code, str(active_slot)), cwd=REPO_ROOT,
    )) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        assert proc.stdout.readline().strip() == b"LOCKED"
        rcpt = installer.uninstall_mindie_agent(
            installer.UninstallOptions(
                hosts=("all",),
                purge_data=False,
                data_home=data_home,
                config_home=config_home,
            ),
        )
        proc.stdin.close()
        assert proc.wait(timeout=10) == ExitCode.OK

    assert rcpt.outcome is OutcomeState.SUCCEEDED
    assert "mindie_agent" not in tomllib.loads(codex_config.read_text(encoding="utf-8"))["mcp_servers"]
    assert active_slot.name in rcpt.skipped_in_use
    assert rcpt.deferred_cleanup_slots == (active_slot.name,)
    assert rcpt.deferred_cleanup_command is not None
    assert active_slot.name in rcpt.deferred_cleanup_command
    payload = rcpt.to_dict()
    assert payload["deferred_cleanup_slots"] == [active_slot.name]
    assert payload["deferred_cleanup_command"] == rcpt.deferred_cleanup_command
    assert active_slot.is_dir(), "Locked slot must stay intact on disk"
    assert not inactive_slot.exists(), "Unused sibling slot must be removed"
    assert not (data_home / "current" / "mindie_shim.py").exists()

    # 2. Self-running slot detected via MINDIE_SHIM_ACTIVE_SLOT even without external lock
    monkeypatch.setenv("MINDIE_SHIM_ACTIVE_SLOT", active_slot.name)
    rcpt_self = installer.uninstall_mindie_agent(
        installer.UninstallOptions(
            hosts=("all",),
            purge_data=False,
            data_home=data_home,
            config_home=config_home,
        ),
    )
    assert rcpt_self.outcome is OutcomeState.SUCCEEDED
    assert active_slot.name in rcpt_self.deferred_cleanup_slots
    assert active_slot.is_dir()

    # 3. Same-process GenerationLease also honored, then clean removal after release
    monkeypatch.delenv("MINDIE_SHIM_ACTIVE_SLOT", raising=False)
    with acquire_generation_lease(active_slot):
        rcpt_lease = installer.uninstall_mindie_agent(
            installer.UninstallOptions(hosts=("all",), data_home=data_home, config_home=config_home),
        )
        assert active_slot.name in rcpt_lease.skipped_in_use
        assert active_slot.is_dir()

    if os.name == "nt":
        powershell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        cleanup = run_owned(ProcessSpec(
            argv=(str(powershell), "-NoProfile", "-Command",
                  "$ErrorActionPreference = 'Stop'\n" + rcpt.deferred_cleanup_command),
            deadline=Deadline.from_timeout(10),
        ))
    else:
        rm = shutil.which("rm", path=os.defpath)
        assert rm is not None
        cleanup = run_owned(ProcessSpec(
            argv=("/bin/sh", "-c", rcpt.deferred_cleanup_command),
            deadline=Deadline.from_timeout(10),
            env_overrides=(("PATH", str(Path(rm).parent)),),
        ))
    assert cleanup.outcome is OutcomeState.SUCCEEDED, cleanup.stderr
    assert not active_slot.exists()
    assert not (data_home / "runtime" / "pointers.json").exists()
    assert (config_home / "privacy.json").is_file()

    rcpt_final = installer.uninstall_mindie_agent(
        installer.UninstallOptions(hosts=("all",), purge_data=True, data_home=data_home, config_home=config_home),
    )
    assert rcpt_final.outcome is OutcomeState.SUCCEEDED
    assert rcpt_final.deferred_cleanup_slots == ()
    assert rcpt_final.deferred_cleanup_command is None
    assert not active_slot.exists()
    assert not config_home.exists()


# ---------------------------------------------------------------------------
# 4. P2-2: _try_reuse_active_slot probes interpreter with zero lockout state
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.usefixtures("isolated_host_bin")
def test_p2_2_try_reuse_active_slot_rejects_broken_slot_statelessly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    data_home = tmp_path / "data"
    config_home = tmp_path / "cfg"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(config_home))
    platform = current_platform()

    # 1. Fresh install (no pointers.json) -> returns None
    assert (
        installer._try_reuse_active_slot(
            data_home=data_home,
            config_home=config_home,
            signed_python=Path(sys.executable),
            platform_kind=platform,
        )
        is None
    )

    # 2. Seed a broken slot whose python binary exists on disk (passes is_file!) but cannot import mindie_agent
    slot_id = f"{platform.value}-x86_64-0.2.0-broken01"
    slot_dir = data_home / "runtime" / "runtimes" / slot_id
    venv = run_owned(ProcessSpec(
        (sys.executable, "-B", "-m", "venv", "--without-pip", str(slot_dir / ".venv")),
        Deadline.from_timeout(10),
    ))
    assert venv.exit_code == ExitCode.OK, venv.stderr
    assert updater.slot_python_path(slot_dir, platform_kind=platform).is_file()
    (data_home / "runtime" / "pointers.json").write_text(
        json.dumps({
            "schema": "mindie-runtime-pointers/1", "current": slot_id, "previous": None,
            "channel_revision": 1, "updated_at": "2026-01-01T00:00:00Z",
        }) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(PreconditionError) as exc_broken:
        installer.install_mindie_agent(
            installer.InstallOptions(
                hosts=("codex",),
                data_home=data_home,
                config_home=config_home,
                skip_corpora=True,
            ),
        )
    assert exc_broken.value.error_code == "ACTIVE_SLOT_BROKEN"
    assert "probe_a_failed" in str(exc_broken.value)
    assert "repair" in exc_broken.value.remediation.lower() or "upgrade" in exc_broken.value.remediation.lower()
    assert not (data_home / "current" / "mindie_shim.py").exists(), "Must NOT rewrite shims on broken slot!"
    assert not (home / ".codex").exists(), "Must NOT activate hosts on broken slot!"

    # Zero persistent lockout files written anywhere under data_home or config_home
    all_names = {p.name.lower() for p in data_home.rglob("*")}
    assert not any("repair" in n or "fault" in n or "lockout" in n for n in all_names)

    # 3. Corrupt pointers surface the canonical configuration error.
    (data_home / "runtime" / "pointers.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(PreconditionError) as exc_corrupt:
        installer._try_reuse_active_slot(
            data_home=data_home,
            config_home=config_home,
            signed_python=Path(sys.executable),
            platform_kind=platform,
        )
    assert exc_corrupt.value.error_code == "CONFIG_CORRUPT"

    # Recover explicitly by removing the discarded test installation.
    (data_home / "runtime" / "pointers.json").unlink()
    shutil.rmtree(slot_dir)
    wh_dir = tmp_path / "wh"
    _build_probe_wheel(wh_dir, "0.2.0")
    rcpt_ok = installer.install_mindie_agent(
        installer.InstallOptions(
            hosts=("codex",),
            wheelhouse_dir=wh_dir,
            data_home=data_home,
            config_home=config_home,
            no_uv=True,
            skip_corpora=True,
        ),
    )
    assert rcpt_ok.outcome is OutcomeState.SUCCEEDED, rcpt_ok.message
    assert rcpt_ok.update is not None and rcpt_ok.update.slot_id is not None
    codex_config = tomllib.loads((home / ".codex" / "config.toml").read_text(encoding="utf-8"))
    assert "mindie_agent" in codex_config["mcp_servers"]

    # Healthy slot reuse works with network access blocked.
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    reused = installer._try_reuse_active_slot(
        data_home=data_home,
        config_home=config_home,
        signed_python=Path(sys.executable),
        platform_kind=platform,
    )
    assert reused is not None
    assert reused.outcome is OutcomeState.SUCCEEDED
    assert reused.slot_id == rcpt_ok.update.slot_id

    # Breaking .ready on that healthy slot makes _try_reuse_active_slot fail again cleanly
    good_slot_dir = data_home / "runtime" / "runtimes" / rcpt_ok.update.slot_id
    (good_slot_dir / ".ready").write_text('{"pkg": "../../etc/passwd"}', encoding="utf-8")
    with pytest.raises(PreconditionError) as exc_ready:
        installer._try_reuse_active_slot(
            data_home=data_home,
            config_home=config_home,
            signed_python=Path(sys.executable),
            platform_kind=platform,
        )
    assert exc_ready.value.error_code == "ACTIVE_SLOT_BROKEN"


# ---------------------------------------------------------------------------
# 5. 49L Shim Template Sync & Narrowed Exceptions
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metadata", ["{bad-json", "null", "{}", '{"schema": "wrong"}', "invalid-data-home", "relative-config-home"])
def test_shim_49l_rejects_corrupt_metadata_and_matches_bootstrap(tmp_path: Path, metadata: str) -> None:
    shim_src = shim.render_shim_source()
    lines = shim_src.splitlines()
    assert len(lines) == 49, f"Expected strictly 49 lines, got {len(lines)}"
    assert "except Exception" not in shim_src

    # Verify byte-for-byte identity with scripts/install.py::_SHIM_TEMPLATE
    inst_tree = ast.parse((REPO_ROOT / "scripts" / "install.py").read_text(encoding="utf-8"))
    script_shim = None
    for node in inst_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_SHIM_TEMPLATE":
            script_shim = ast.literal_eval(node.value)
    assert script_shim == shim_src

    data_home = tmp_path / "shim_data"
    shim.write_shim_and_wrapper(data_home=data_home)
    sidecar = data_home / "current" / "launcher.json"
    if metadata in ("invalid-data-home", "relative-config-home"):
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata == "invalid-data-home":
            record["data_home"] = 42
        else:
            record["config_home"] = "relative"
        metadata = json.dumps(record)
    sidecar.write_text(metadata, encoding="utf-8")
    (data_home / "runtime").mkdir(parents=True, exist_ok=True)
    (data_home / "runtime" / "pointers.json").write_text(
        '{"current":"available","previous":null}', encoding="utf-8",
    )

    env = {k: v for k, v in os.environ.items() if not k.startswith("MINDIE_")}
    proc = subprocess.run(
        [sys.executable, str(data_home / "current" / "mindie_shim.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 10
    assert proc.stdout == ""
    err_doc = json.loads(proc.stderr.strip().splitlines()[-1])
    assert err_doc["error_code"] == "CONFIG_CORRUPT"
    assert "launcher.json" in err_doc["message"]
