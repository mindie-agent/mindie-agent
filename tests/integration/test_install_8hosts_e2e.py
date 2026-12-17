# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""E2E integration Suite 4: one-step install, <50L shim, n->n+1->n+2 .inuse GC, and 8-host SSOT/OMP G1-G4."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import sys
import threading
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.consent import ConsentTier, read_consent
from mindie_agent.core.locks import is_generation_in_use
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind, resolve_config_home, resolve_data_home
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.install import hosts, installer, plugins_gen, shim, updater
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.mcp.schemas import build_tool_schemas

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGINS_ROOT = REPO_ROOT / "plugins"
GENERATED_ROOT = PLUGINS_ROOT / "generated"


def _build_pure_mindie_wheel(
    dest_dir: Path,
    version: str,
    *,
    stdout_noise: str = "",
) -> Path:
    """Build a real PEP 427 pure-Python `mindie_agent` wheel for isolated `.venv` testing."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = dest_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist_info = f"mindie_agent-{version}.dist-info"

    main_py = (
        "import json, os, sys\n"
        "from mindie_agent import __version__\n"
        "def main():\n"
        "    args = sys.argv[1:]\n"
        "    if args == ['--version']:\n"
        "        sys.stdout.write(f'mindie-agent {__version__}\\n')\n"
        "        sys.stdout.flush()\n"
        "        return 0\n"
        "    if args and args[0] == 'hold-inuse':\n"
        "        sys.stdout.write(f'READY {__version__} {os.environ[\"MINDIE_SHIM_ACTIVE_SLOT\"]}\\n')\n"
        "        sys.stdout.flush()\n"
        "        sys.stdin.readline()\n"
        "        return 0\n"
        "    if args[:2] == ['mcp', 'serve']:\n"
        + (f"        sys.stdout.write({stdout_noise!r})\n" if stdout_noise else "")
        + "        for raw in sys.stdin:\n"
        "            line = raw.strip()\n"
        "            if not line:\n"
        "                continue\n"
        "            req = json.loads(line)\n"
        "            mid = req.get('id')\n"
        "            method = req.get('method')\n"
        "            if method == 'initialize':\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'mindie-agent', 'version': __version__}}}\n"
        "            elif method == 'tools/list':\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': [{'name': 'kb_query'}, {'name': 'kb_explain'}]}}\n"
        "            else:\n"
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': 'Method not found'}}\n"
        "            sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "        return 0\n"
        "    return 2\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )

    files: dict[str, bytes] = {
        "mindie_agent/__init__.py": f"__version__ = {version!r}\n".encode(),
        "mindie_agent/__main__.py": main_py.encode("utf-8"),
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: mindie-agent\nVersion: {version}\n"
        ).encode(),
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: mindie-e2e\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }

    record_lines: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(rel, content)
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(content).digest())
                .rstrip(b"=")
                .decode("ascii")
            )
            record_lines.append(f"{rel},sha256={digest},{len(content)}")
        record_rel = f"{dist_info}/RECORD"
        record_lines.append(f"{record_rel},,")
        zf.writestr(record_rel, ("\n".join(record_lines) + "\n").encode("utf-8"))
    return wheel_path


def _install_host_cli_fixture(
    bin_dir: Path, name: str, script_body: str, monkeypatch: pytest.MonkeyPatch,
) -> Path:
    bin_dir.mkdir()
    script = bin_dir / f"{name}_fixture.py"
    script.write_text(script_body, encoding="utf-8", newline="\n")
    if sys.platform == "win32":
        launcher = bin_dir / f"{name}.cmd"
        monkeypatch.setenv("MINDIE_TEST_HOST_PYTHON", sys.executable)
        launcher.write_text(
            f'@echo off\n"%MINDIE_TEST_HOST_PYTHON%" -I -B -X utf8 "%~dp0{script.name}" %*\n',
            encoding="ascii",
            newline="\r\n",
        )
        monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    else:
        launcher = bin_dir / name
        launcher.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -B -X utf8 "
            f'{shlex.quote(str(script))} "$@"\n',
            encoding="utf-8",
            newline="\n",
        )
        launcher.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    return launcher


def _install_claude_cli_fixture(bin_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _install_host_cli_fixture(
        bin_dir,
        "claude",
        """import json
import os
import shutil
import sys
from pathlib import Path

config = Path(os.environ["CLAUDE_CONFIG_DIR"])
registry = config / "plugins"
known = registry / "known_marketplaces.json"
installed = registry / "installed_plugins.json"
settings = config / "settings.json"
marketplace = "mindie-agent-marketplace"
plugin_id = "mindie-agent@" + marketplace

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")

match sys.argv[1:]:
    case ["plugin", "validate", bundle]:
        manifest = Path(bundle) / ".claude-plugin"
        assert read(manifest / "marketplace.json")["name"] == marketplace
        assert read(manifest / "plugin.json")["name"] == "mindie-agent"
    case ["plugin", "marketplace", "add", bundle]:
        registry.mkdir(exist_ok=True)
        write(known, {marketplace: {"source": {"source": "directory", "path": bundle}}})
    case ["plugin", "install", "--scope", "user", name] if name == plugin_id:
        bundle = Path(read(known)[marketplace]["source"]["path"])
        version = read(bundle / ".claude-plugin" / "plugin.json")["version"]
        cache = registry / "cache" / marketplace / "mindie-agent" / version
        shutil.copytree(bundle, cache)
        record = {"scope": "user", "version": version, "installPath": str(cache)}
        write(installed, {"version": 2, "plugins": {plugin_id: [record]}})
        write(settings, {"enabledPlugins": {plugin_id: True}})
    case ["plugin", "list", "--json"]:
        records = read(installed)["plugins"][plugin_id]
        enabled = read(settings)["enabledPlugins"][plugin_id]
        print(json.dumps([dict(record, id=plugin_id, enabled=enabled) for record in records]))
    case args:
        raise SystemExit(f"Unexpected Claude arguments: {args!r}")
""",
        monkeypatch,
    )


def _install_omp_cli_fixture(bin_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OMP_FIXTURE_MODE", "ok")
    return _install_host_cli_fixture(
        bin_dir,
        "omp",
        """import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
if len(args) != 3 or args[:2] != ["plugin", "link"]:
    raise SystemExit(f"Unexpected OMP arguments: {args!r}")
plugin_dir = Path(args[2]).resolve(strict=True)
assert plugin_dir == Path.cwd().resolve()
plugins_dir = Path(os.environ["PI_CODING_AGENT_DIR"]) / "plugins"
plugins_dir.mkdir(parents=True, exist_ok=True)
lock_path = plugins_dir / "omp-plugins.lock.json"
plugins = {}
if os.environ["OMP_FIXTURE_MODE"] != "corrupt_readback":
    package = json.loads((plugin_dir / "package.json").read_text(encoding="utf-8"))
    assert package["name"] == "@mindie-agent/omp-plugin"
    plugins[package["name"]] = {"path": str(plugin_dir), "version": package["version"], "enabled": True}
    link = plugins_dir / "node_modules" / package["name"]
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(plugin_dir), str(link))
    else:
        link.symlink_to(plugin_dir, target_is_directory=True)
lock_path.write_text(json.dumps({"plugins": plugins}), encoding="utf-8", newline="\\n")
""",
        monkeypatch,
    )


def _run_shim_version(
    entry_path: Path,
    *,
    data_home: Path,
    via_python: bool = False,
) -> tuple[int, str, str]:
    argv = (
        (sys.executable, "-B", "-X", "utf8", str(entry_path), "--version")
        if via_python
        else (str(entry_path), "--version")
    )
    res = run_owned(
        ProcessSpec(
            argv=argv,
            env_overrides=(("MINDIE_DATA_HOME", str(data_home)), ("PYTHONPATH", "")),
            deadline=Deadline.from_timeout(15.0, cleanup_grace_s=1.0),
            max_capture_bytes=256 * 1024,
        )
    )
    return (
        int(res.exit_code),
        res.stdout.decode("utf-8").replace("\r\n", "\n"),
        res.stderr.decode("utf-8", errors="replace"),
    )


@contextlib.contextmanager
def _kimi_loopback_server() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Run a real local 127.0.0.1 HTTPServer implementing Kimi plugin registration endpoints."""
    received: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            if self.path == "/api/health":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/api/plugins/register":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                received.append(payload)
                manifest = payload["manifest"]
                mcp_count = len(manifest["mcpServers"])
                hook_count = len(manifest["hooks"])
                body = json.dumps(
                    {"ok": True, "mcpCount": mcp_count, "hookCount": hook_count}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


@pytest.mark.tier1
def test_one_step_install_stable_shim_n_n1_n2_inuse_gc_and_rollback_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install through the stable shim and retain a leased generation until its process exits."""
    # Ensure PATH finds python/uv but detects no ambient host binaries during core runtime install.
    data_home = tmp_path / "isolated_data"
    config_home = tmp_path / "isolated_config"
    cache_home = tmp_path / "isolated_cache"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(config_home))

    wh_v0 = tmp_path / "wh_0.2.0"
    wh_v1 = tmp_path / "wh_0.2.1"
    wh_v2 = tmp_path / "wh_0.2.2"
    wh_bad = tmp_path / "wh_bad"
    _build_pure_mindie_wheel(wh_v0, "0.2.0")
    _build_pure_mindie_wheel(wh_v1, "0.2.1")
    _build_pure_mindie_wheel(wh_v2, "0.2.2")
    _build_pure_mindie_wheel(wh_bad, "0.2.9", stdout_noise="NOISE_BEFORE_JSON\n")

    # 1. --dry-run must perform strictly 0 disk writes and create 0 directories.
    dry_opts = installer.InstallOptions(
        hosts=("codex", "cc", "omp"),
        dry_run=True,
        wheelhouse_dir=wh_v0,
        data_home=data_home,
        config_home=config_home,
        cache_home=cache_home,
    )
    dry_rcpt = installer.install_mindie_agent(dry_opts)
    assert dry_rcpt.outcome is OutcomeState.SUCCEEDED
    assert dry_rcpt.dry_run is True
    assert not data_home.exists()
    assert not config_home.exists()
    assert not cache_home.exists()

    # 2. Real one-step install of generation n (0.2.0) into isolated data_home.
    inst_opts = installer.InstallOptions(
        hosts=("auto",),
        wheelhouse_dir=wh_v0,
        data_home=data_home,
        config_home=config_home,
        cache_home=cache_home,
        probe_a_budget_s=2.0,
        probe_b_budget_s=3.0,
    )
    inst_rcpt = installer.install_mindie_agent(inst_opts, host_installers={})
    assert inst_rcpt.outcome is OutcomeState.SUCCEEDED, inst_rcpt.message
    assert inst_rcpt.update and inst_rcpt.update.version == "0.2.0"
    assert inst_rcpt.privacy_initialized is True
    assert inst_rcpt.receipt_unconfirmed is False
    assert inst_rcpt.receipt_path is not None and inst_rcpt.receipt_path.is_file()

    consent = read_consent(config_home=config_home)
    assert consent.record is not None and consent.record.tier is ConsentTier.LOCAL_ONLY

    slot_n = inst_rcpt.update.slot_id
    assert slot_n and slot_n.rsplit("-", 2)[-2] == "0.2.0"
    slot_n_dir = data_home / "runtime" / "runtimes" / slot_n
    assert slot_n_dir.is_dir()

    # 3. Verify <50L stable mindie_shim.py read-only + real subprocess execution.
    shim_ver = shim.verify_shim_readonly(data_home=data_home)
    assert shim_ver.ok is True, shim_ver.errors
    assert shim_ver.line_count < shim.MAX_SHIM_LINES
    assert shim_ver.matches_template is True
    assert shim_ver.executable is True
    assert shim_ver.wrapper_exists is True

    rc, out, err = _run_shim_version(shim_ver.shim_path, data_home=data_home, via_python=True)
    assert rc == 0 and out == "mindie-agent 0.2.0\n" and err == ""
    rc_w, out_w, err_w = _run_shim_version(shim_ver.wrapper_path, data_home=data_home)
    assert rc_w == 0 and out_w == "mindie-agent 0.2.0\n" and err_w == ""

    assert is_generation_in_use(slot_n_dir) is False
    inuse_proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-B", "-X", "utf8", str(shim_ver.shim_path), "hold-inuse"),
            stdin_pipe=True,
            stdout_pipe=True,
            kill_tree=True,
        )
    )
    ready_reader = ThreadPoolExecutor(max_workers=1)
    try:
        assert inuse_proc.stdout is not None and inuse_proc.stdin is not None
        ready_line = ready_reader.submit(inuse_proc.stdout.readline).result(timeout=5.0)
        assert ready_line.decode("utf-8").rstrip("\r\n") == f"READY 0.2.0 {slot_n}"
        assert is_generation_in_use(slot_n_dir) is True

        # 5. Upgrade n -> n+1 (0.2.1): CAS switch points current=n+1, previous=n.
        upd_n1 = updater.apply_update(
            data_home=data_home,
            cache_home=cache_home,
            wheelhouse_dir=wh_v1,
            channel_revision=2,
            probe_a_budget_s=2.0,
            probe_b_budget_s=3.0,
        )
        assert upd_n1.outcome is OutcomeState.SUCCEEDED, upd_n1.message
        slot_n1 = upd_n1.slot_id
        assert slot_n1 is not None and slot_n1 != slot_n
        assert upd_n1.previous_slot_id == slot_n
        rc1, out1, err1 = _run_shim_version(shim_ver.shim_path, data_home=data_home, via_python=True)
        assert rc1 == 0 and out1 == "mindie-agent 0.2.1\n" and err1 == ""

        # 6. Pre-switch Probe B rejects stdout-polluting wheel and preserves current pointer untouched.
        bad_upd = updater.apply_update(
            data_home=data_home,
            cache_home=cache_home,
            wheelhouse_dir=wh_bad,
            channel_revision=9,
            probe_a_budget_s=2.0,
            probe_b_budget_s=3.0,
        )
        assert bad_upd.outcome is OutcomeState.FAILED
        assert bad_upd.error_code == "PROBE_FAILED"
        ptrs_after_bad = updater.read_pointers(data_home=data_home, strict=True)
        assert ptrs_after_bad is not None and ptrs_after_bad.current == slot_n1

        # 7. Upgrade n+1 -> n+2 (0.2.2) while generation n still holds a live .inuse lease.
        upd_n2 = updater.apply_update(
            data_home=data_home,
            cache_home=cache_home,
            wheelhouse_dir=wh_v2,
            channel_revision=3,
            probe_a_budget_s=2.0,
            probe_b_budget_s=3.0,
        )
        assert upd_n2.outcome is OutcomeState.SUCCEEDED, upd_n2.message
        slot_n2 = upd_n2.slot_id
        assert slot_n2 is not None and slot_n2 not in (slot_n, slot_n1)
        assert upd_n2.previous_slot_id == slot_n1
        assert upd_n2.gc and slot_n in upd_n2.gc.skipped_in_use
        assert slot_n_dir.is_dir(), ".inuse lease MUST block GC while generation n process is alive"

        rc2, out2, err2 = _run_shim_version(shim_ver.shim_path, data_home=data_home, via_python=True)
        assert rc2 == 0 and out2 == "mindie-agent 0.2.2\n" and err2 == ""

        # 8. Exit the live generation n child -> OS releases .inuse lease -> GC retires n leaving <=2 slots.
        inuse_proc.stdin.write(b"\n")
        inuse_proc.stdin.flush()
        inuse_proc.stdin.close()
        assert inuse_proc.wait(timeout=5.0) == 0
    finally:
        if inuse_proc.poll() is None:
            inuse_proc.terminate_tree(grace_s=0.5)
        ready_reader.shutdown()
        inuse_proc.close()

    assert is_generation_in_use(slot_n_dir) is False
    gc_after = updater.gc_retired_slots(data_home=data_home)
    assert slot_n in gc_after.retired
    assert gc_after.skipped_in_use == ()
    assert not slot_n_dir.exists()
    runtimes_dir = data_home / "runtime" / "runtimes"
    remaining_slots = sorted(p.name for p in runtimes_dir.iterdir() if p.is_dir())
    assert remaining_slots == sorted([slot_n1, slot_n2])
    assert len(remaining_slots) <= 2

    # 9. CAS pointer mismatch guard & explicit rollback n+2 -> n+1.
    with pytest.raises(PreconditionError) as cas_exc:
        updater.cas_switch_pointers(
            data_home=data_home,
            new_current=slot_n1,
            channel_revision=4,
            expected_current="stale-slot-id",
        )
    assert cas_exc.value.error_code == "POINTER_CAS_MISMATCH"

    rb = updater.rollback_pointers(data_home=data_home)
    assert rb.outcome is OutcomeState.SUCCEEDED
    assert rb.current_slot_id == slot_n1
    assert rb.previous_slot_id == slot_n2
    rc_rb, out_rb, err_rb = _run_shim_version(shim_ver.shim_path, data_home=data_home, via_python=True)
    assert rc_rb == 0 and out_rb == "mindie-agent 0.2.1\n" and err_rb == ""

    # 10. Broken active slot triggers automatic shim fallback to previous + mindie-startup-error/1 on stderr.
    broken_py = updater.slot_python_path(runtimes_dir / slot_n1)
    broken_py.unlink()
    rc_fb, out_fb, err_fb = _run_shim_version(shim_ver.shim_path, data_home=data_home, via_python=True)
    assert rc_fb == 0
    assert out_fb == "mindie-agent 0.2.2\n"
    err_obj = json.loads(err_fb.strip())
    assert err_obj["schema"] == "mindie-startup-error/1"
    assert err_obj["error_code"] == "RUNTIME_MISSING"


@pytest.mark.tier1
def test_8hosts_ssot_plugins_and_omp_g1_g4_gates_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 8-host SSOT zero-drift compilation, 7 zero-hook + Codex 1 Interrupt, and OMP G1-G4."""
    # 1. SSOT compile check_only across all 8 hosts (zero drift, <=20L & <=600 tokens SKILL.md).
    report = plugins_gen.compile_all_plugins(check_only=True)
    assert report.ok is True, f"SSOT drift: drifted={report.drifted_files} extra={report.extra_files}"
    assert report.hosts_compiled == ALL_HOST_IDS
    assert report.drifted_files == ()
    assert report.extra_files == ()

    ssot = plugins_gen.load_ssot()
    assert tuple(ssot.hosts.keys()) == ALL_HOST_IDS
    for hid in ALL_HOST_IDS:
        hspec = ssot.hosts[hid]
        lines, toks = report.skill_metrics[hid]
        assert lines <= plugins_gen.MAX_SKILL_LINES
        assert toks <= plugins_gen.MAX_SKILL_TOKENS
        # Verify hook invariant: ONLY codex has 1 3s Interrupt hook; all other 7 hosts strictly have 0.
        if hid == "codex":
            assert len(hspec.hooks) == 1
            hk = hspec.hooks[0]
            assert (hk.event, hk.type, hk.server, hk.tool, hk.timeout_s) == (
                "Interrupt",
                "mcp_tool",
                "mindie-agent",
                "mindie_interrupt",
                3,
            )
        else:
            assert len(hspec.hooks) == 0, f"Host {hid!r} must have 0 hooks"

        # Verify SKILL.md mentions every tool in that host family's mcp.schemas.
        skill_text = plugins_gen.render_skill_md(hspec, ssot)
        expected_tools = [str(s["name"]) for s in build_tool_schemas(hspec.family, surface="all")]
        assert len(expected_tools) == 11
        for tool_name in expected_tools:
            assert f"`{tool_name}`" in skill_text

    # 2. OMP Gate G1: zero Windows blockers + zero generational paths across all 8 generated trees + Win32 plan.
    omp_dir = GENERATED_ROOT / "omp"
    forbidden_g1 = (
        "os." + "execve",
        '"' + "python3" + '"',
        "'" + "python3" + "'",
        ".local/" + "share",
        "SIG" + "TERM",
        "sys" + "temd",
    )
    for path in (*sorted(omp_dir.rglob("*")), REPO_ROOT / "mindie_agent" / "install" / "hosts.py"):
        if not path.is_file() or path.suffix.lower() == ".md":
            continue
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_g1:
            assert tok not in text, f"OMP G1 blocker {tok!r} in {path}"
    for path in sorted(GENERATED_ROOT.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "/runtimes/" not in text and "/generations/" not in text

    drv_win = hosts.OmpHostInstaller(platform_kind=PlatformKind.WIN32)
    monkeypatch.setenv("APPDATA", str(tmp_path / "win_appdata"))
    win_det = drv_win.detect()
    win_plan = drv_win.plan(
        win_det,
        shim_path=tmp_path / "local" / "mindie-agent" / "current" / "mindie_shim.py",
        signed_python=tmp_path / "Py311" / "python.exe",
    )
    assert win_plan.hooks_count == 0
    assert win_plan.mcp_command[1:4] == ("-B", "-X", "utf8")
    assert win_plan.mcp_command[4].endswith("mindie_shim.py")

    # 3. OMP Gate G2: 660000ms timeout + UTF-8/no-prompt env + enterprise TLS/proxy passthrough.
    omp_mcp = json.loads((omp_dir / ".mcp.json").read_text(encoding="utf-8"))
    omp_srv = omp_mcp["mcpServers"]["mindie-agent"]
    assert omp_srv["timeout"] == 660_000
    assert omp_srv["env"]["PYTHONUTF8"] == "1"
    assert omp_srv["env"]["PYTHONIOENCODING"] == "utf-8"
    assert omp_srv["env"]["GIT_TERMINAL_PROMPT"] == "0"
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        assert key in omp_srv["envVars"]

    # 4. OMP Gate G3: zero private dual-track tokens + zero hooks.json.
    assert not (omp_dir / "hooks.json").exists()
    forbidden_g3 = ("bun:" + "sqlite", "/mindie-" + "capture", "mindie_local_" + "search", "experience" + ".py")
    for path in sorted(omp_dir.rglob("*")):
        if path.is_file():
            txt = path.read_text(encoding="utf-8", errors="replace")
            for tok in forbidden_g3:
                assert tok not in txt

    # 5. OMP Gate G4: <10ms 8-host detect + an executable `omp plugin link` fixture + rollback on bad readback.
    node_bin = shutil.which("node")
    omp_home = tmp_path / "omp_home"
    empty_bin_dir = tmp_path / "empty_bin"
    empty_bin_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("OMP_HOME", str(omp_home))
    monkeypatch.setenv("PATH", str(empty_bin_dir))

    drivers = hosts.get_host_installers()
    _ = {hid: drv.detect() for hid, drv in drivers.items()}  # warm import/fs caches once
    samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        dets = {hid: drv.detect() for hid, drv in drivers.items()}
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(dets) == len(ALL_HOST_IDS)
    assert sorted(samples_ms)[len(samples_ms) // 2] < 10.0

    omp_executable = _install_omp_cli_fixture(tmp_path / "omp_bin", monkeypatch)

    data_home = resolve_data_home()
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    omp_drv = hosts.OmpHostInstaller()
    det = omp_drv.detect()
    assert det.installed is True
    assert det.binary_path == omp_executable
    plan = omp_drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    ok_rcpt = omp_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert ok_rcpt.outcome is OutcomeState.SUCCEEDED and ok_rcpt.verified is True, ok_rcpt.message
    assert omp_drv.verify_readonly(det).status == "healthy"

    # Deployed OMP plugin outside the repository must be self-contained: zero workspace:* (and runnable in Node when installed).
    deployed_omp_dir = data_home / "plugins" / "omp"
    assert not deployed_omp_dir.resolve().is_relative_to(REPO_ROOT.resolve())
    deployed_pkg_text = (deployed_omp_dir / "package.json").read_text(encoding="utf-8")
    assert '"workspace:*"' not in deployed_pkg_text, (
        "Deployed <data_home>/plugins/omp/package.json must not contain 'workspace:*'"
    )
    if node_bin and Path(node_bin).is_file():
        deployed_index_uri = (deployed_omp_dir / "index.ts").resolve().as_uri()
        omp_probe_script = f"""
import {{ MINDIE_OMP_PLUGIN, resolveOmpRuntime }} from {json.dumps(deployed_index_uri)};
const runtime = resolveOmpRuntime(
  {{
    MINDIE_DATA_HOME: "/mindie-isolated/data",
    MINDIE_CONFIG_HOME: "/mindie-isolated/config",
  }},
  "linux",
);
console.log(JSON.stringify({{ metadata: MINDIE_OMP_PLUGIN, runtime }}));
"""
        node_res = run_owned(
            ProcessSpec(
                argv=(node_bin, "--input-type=module", "-e", omp_probe_script),
                cwd=deployed_omp_dir,
                deadline=Deadline.from_timeout(15.0, cleanup_grace_s=1.0),
                max_capture_bytes=256 * 1024,
            )
        )
        assert node_res.outcome is OutcomeState.SUCCEEDED and node_res.exit_code == 0, (
            f"Deployed OMP index.ts failed in isolated Node (exit={node_res.exit_code}):\n"
            f"stdout={node_res.stdout.decode('utf-8', errors='replace')}\n"
            f"stderr={node_res.stderr.decode('utf-8', errors='replace')}"
        )
        omp_probe_out = json.loads(node_res.stdout.decode("utf-8"))
        assert omp_probe_out["metadata"]["name"] == "mindie-agent"
        assert omp_probe_out["metadata"]["hooksCount"] == 0
        assert omp_probe_out["runtime"]["dataHome"] == "/mindie-isolated/data"
        assert omp_probe_out["runtime"]["configHome"] == "/mindie-isolated/config"
        assert omp_probe_out["runtime"]["stablePython"] == "/mindie-isolated/data/current/bin/python"
        for field in ("dataHome", "configHome", "stablePython"):
            val = omp_probe_out["runtime"][field]
            assert "/runtimes/" not in val and "/generations/" not in val

    # Rollback verification: corrupted readback restores prior valid omp-plugins.lock.json cleanly.
    reg_path = omp_home / "plugins" / "omp-plugins.lock.json"
    prior_doc = json.dumps({"plugins": {"existing-plugin": {"path": "/opt/existing"}}}) + "\n"
    reg_path.write_text(prior_doc, encoding="utf-8", newline="\n")
    monkeypatch.setenv("OMP_FIXTURE_MODE", "corrupt_readback")
    fail_rcpt = omp_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert fail_rcpt.outcome is OutcomeState.FAILED
    assert "OMP lock row missing or disagrees with the active link" in fail_rcpt.message
    assert reg_path.read_text(encoding="utf-8") == prior_doc


@pytest.mark.tier1
def test_one_step_install_all_8_hosts_closed_loop_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One real `install_mindie_agent` call installs runtime + wires & verifies ALL 8 hosts end-to-end."""
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    cache_home = tmp_path / "cache"

    # Isolate all 8 host config homes and create multi-account WorkBuddy structure.
    host_homes = {
        "CODEX_HOME": tmp_path / "hosts" / "codex",
        "CLAUDE_CONFIG_DIR": tmp_path / "hosts" / "claude",
        "AGY_CONFIG_DIR": tmp_path / "hosts" / "agy",
        "DSH_CONFIG_DIR": tmp_path / "hosts" / "dsh",
        "KIMI_HOME": tmp_path / "hosts" / "kimi",
        "WORKBUDDY_HOME": tmp_path / "hosts" / "workbuddy",
        "OPENCODE_CONFIG_DIR": tmp_path / "hosts" / "opencode",
        "OMP_HOME": tmp_path / "hosts" / "omp",
        "ZCODE_HOME": tmp_path / "hosts" / "zcode",
    }
    for env_key, dir_path in host_homes.items():
        dir_path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_key, str(dir_path))
    (host_homes["WORKBUDDY_HOME"] / "accounts" / "acct-alpha").mkdir(parents=True, exist_ok=True)
    (host_homes["WORKBUDDY_HOME"] / "accounts" / "acct-beta").mkdir(parents=True, exist_ok=True)

    fixture_binaries = {
        "cc": _install_claude_cli_fixture(tmp_path / "claude_bin", monkeypatch),
        "omp": _install_omp_cli_fixture(tmp_path / "omp_bin", monkeypatch),
    }

    # Poison HTTP_PROXY/HTTPS_PROXY to prove Kimi loopback registration bypasses proxies cleanly.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

    wh_v0 = tmp_path / "wh_all8"
    _build_pure_mindie_wheel(wh_v0, "0.2.0")

    with _kimi_loopback_server() as (kimi_url, kimi_calls):
        monkeypatch.setenv("MINDIE_KIMI_WEB_URL", kimi_url)

        opts = installer.InstallOptions(
            hosts=ALL_HOST_IDS,
            wheelhouse_dir=wh_v0,
            data_home=data_home,
            config_home=config_home,
            cache_home=cache_home,
            probe_a_budget_s=2.0,
            probe_b_budget_s=3.0,
        )
        receipt = installer.install_mindie_agent(opts)

    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    assert len(receipt.host_receipts) == len(ALL_HOST_IDS)
    assert tuple(hr.host_id for hr in receipt.host_receipts) == ALL_HOST_IDS
    for hr in receipt.host_receipts:
        assert hr.outcome is OutcomeState.SUCCEEDED, f"host {hr.host_id} failed: {hr.message}"
        assert hr.verified is True

    # Verify plan invariants across all hosts: non-generational shim, zero-hook + Codex 1 Interrupt.
    assert len(receipt.plan.host_plans) == len(ALL_HOST_IDS)
    for hp in receipt.plan.host_plans:
        assert any(tok.endswith("mindie_shim.py") for tok in hp.mcp_command)
        assert not any("/runtimes/" in tok.replace("\\", "/") for tok in hp.mcp_command)
        assert hp.hooks_count == (1 if hp.host_id == "codex" else 0)

    # Verify Kimi loopback call received exactly 1 registration with mcpCount=1, hookCount=0.
    assert len(kimi_calls) == 1
    kimi_manifest = kimi_calls[0]["manifest"]
    assert list(kimi_manifest["mcpServers"].keys()) == ["mindie-agent"]
    assert kimi_manifest["hooks"] == []

    # Verify WorkBuddy marketplace manifest consistency cleanly.
    wb_home = host_homes["WORKBUDDY_HOME"]
    wb_marketplace = wb_home / "plugins" / "marketplaces" / hosts.WB_MARKETPLACE
    ok, detail = hosts.verify_wb_manifest_consistency(wb_marketplace, allow_placeholders=False)
    assert ok is True, f"WB marketplace {wb_marketplace} inconsistent: {detail}"

    # Verify ALL 8 hosts pass strictly read-only health verification (`status == "healthy"`).
    drivers = hosts.get_host_installers()
    for hid in ALL_HOST_IDS:
        drv = drivers[hid]
        det = drv.detect()
        assert det.installed is True, f"Expected {hid} to be detected"
        if hid in fixture_binaries:
            assert det.binary_path == fixture_binaries[hid]
        health = drv.verify_readonly(det)
        assert health.status == "healthy", f"Host {hid} unhealthy: {health.details}"

    # Verify stable shim passes read-only verification and executes cleanly.
    shim_check = shim.verify_shim_readonly(data_home=data_home)
    assert shim_check.ok is True and shim_check.line_count < 50
    rc, out, err = _run_shim_version(shim_check.shim_path, data_home=data_home, via_python=True)
    assert rc == 0 and out == "mindie-agent 0.2.0\n" and err == ""
