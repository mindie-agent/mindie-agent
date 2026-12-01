# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C Track 1 TRUE-RED regression suite for installer, uninstall, 8-host skills & activation."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.locks import acquire_generation_lease
from mindie_agent.core.net import sanitize_url
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import channel, doctor, hosts, installer, plugins_gen, shim, updater
from mindie_agent.install import cli as install_cli
from mindie_agent.install.api import ALL_HOST_IDS
from scripts.ci import check_enterprise_net_invariants as enterprise_net_gate

from scripts import install as standalone_install

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_PY = REPO_ROOT / "scripts" / "install.py"
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
HOST_JS_DIR = REPO_ROOT / "packages" / "mindie-host-js"
CORPORA_SRC = REPO_ROOT / "corpora"


def _make_exec(path: Path, body: str = "#!/usr/bin/env sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")
    if os.name != "nt":
        path.chmod(0o755)
    return path


def _build_probe_wheel(dest_dir: Path, version: str = "0.2.0") -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    whl = dest_dir / f"mindie_agent-{version}-py3-none-any.whl"
    dist_info = f"mindie_agent-{version}.dist-info"
    main_py = (
        "import json, os, sys\n"
        "from mindie_agent import __version__\n"
        "def main():\n"
        "    args = sys.argv[1:]\n"
        "    if args == ['--version']:\n"
        "        sys.stdout.write(f'mindie-agent {__version__}\\n')\n"
        "        return 0\n"
        "    if args == ['print-homes']:\n"
        "        sys.stdout.write(json.dumps({\n"
        "            'data_home': os.environ.get('MINDIE_DATA_HOME'),\n"
        "            'config_home': os.environ.get('MINDIE_CONFIG_HOME'),\n"
        "            'version': __version__,\n"
        "        }) + '\\n')\n"
        "        return 0\n"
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
        "                resp = {'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': 'Method not found'}}\n"
        "            sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "        return 0\n"
        "    return 2\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    members = {
        "mindie_agent/__init__.py": f'__version__ = "{version}"\n'.encode(),
        "mindie_agent/__main__.py": main_py.encode(),
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\nName: mindie-agent\nVersion: {version}\n".encode(),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: p1c\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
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


def _build_corpora_tarball(archive_path: Path, *, version: str = "0.2.0") -> tuple[Path, str]:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.dumps(
        {
            "schema": "mindie-corpus/3",
            "corpus_version": version,
            "unit_schema": "mindie-graded-unit/1",
            "nodes_dir": "nodes",
            "vocab_dir": "vocab",
            "evidence_dir": "evidence",
        }
    ).encode("utf-8")
    real_rel = (
        "nodes/infer-core/concepts/models-and-modules/mla-dsa-indexer/"
        "unit-infer-core-mla-dsa-lightning-indexer-and-sparse-attention-axioms.md"
    )
    unit_bytes = (CORPORA_SRC / real_rel).read_bytes()
    with tarfile.open(archive_path, "w:gz") as tf:
        for arcname, data in [("corpus-manifest.json", manifest), (real_rel, unit_bytes)]:
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
        ev_info = tarfile.TarInfo("evidence")
        ev_info.type = tarfile.DIRTYPE
        ev_info.mode = 0o755
        tf.addfile(ev_info)
        for vf in sorted((CORPORA_SRC / "vocab").glob("*")):
            if vf.is_file():
                data = vf.read_bytes()
                info = tarfile.TarInfo(f"vocab/{vf.name}")
                info.size = len(data)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
    return archive_path, hashlib.sha256(archive_path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Deliverable 1: Managed uninstall (`run_uninstall_cli`)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_01_managed_uninstall_hosts_shims_inuse_and_purge_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Managed uninstall cleans MindIE from hosts & shims, respects .inuse, preserves ~/.mindie unless --purge-data."""
    assert hasattr(install_cli, "run_uninstall_cli"), "Missing run_uninstall_cli in install/cli.py"

    fake_home = tmp_path / "home"
    data_home = tmp_path / "data"
    config_home = tmp_path / "cfg"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(config_home))

    # Set up isolated host homes with PRE-EXISTING user entries that MUST survive uninstall!
    codex_home = tmp_path / "h_codex"
    cc_home = tmp_path / "h_cc"
    agy_home = tmp_path / "h_agy"
    dsh_home = tmp_path / "h_dsh"
    kimi_home = tmp_path / "h_kimi"
    wb_home = tmp_path / "h_wb"
    oc_home = tmp_path / "h_oc"
    omp_home = tmp_path / "h_omp"
    for d in (codex_home, cc_home, agy_home, dsh_home, kimi_home, wb_home, oc_home, omp_home):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cc_home))
    monkeypatch.setenv("AGY_CONFIG_DIR", str(agy_home))
    monkeypatch.setenv("DSH_HOME", str(dsh_home))
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_home))
    monkeypatch.setenv("WORKBUDDY_HOME", str(wb_home))
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(oc_home))
    monkeypatch.setenv("OMP_HOME", str(omp_home))

    (codex_home / "config.toml").write_text('model = "gpt-5"\n\n[mcp_servers.user_tool]\ncommand = "/bin/echo"\n', encoding="utf-8")
    (cc_home / ".claude.json").write_text(json.dumps({"mcpServers": {"user_cc": {"command": "/bin/true"}}}) + "\n", encoding="utf-8")
    (agy_home / "mcp_config.json").write_text(json.dumps({"mcpServers": {"user_agy": {"command": "/bin/true"}}}) + "\n", encoding="utf-8")
    dsh_prof = dsh_home / "profiles" / "headless" / "cordis.patch.yml"
    dsh_prof.parent.mkdir(parents=True, exist_ok=True)
    dsh_prof.write_text("[{insert: [{id: user-existing, name: user-existing}]}]\n", encoding="utf-8")
    (kimi_home / "mcp.json").write_text(json.dumps({"mcpServers": {"user_kimi": {"command": "/bin/true"}}}) + "\n", encoding="utf-8")
    (wb_home / ".codebuddy-plugin").mkdir(parents=True, exist_ok=True)
    (wb_home / ".codebuddy-plugin" / "marketplace.json").write_text(
        json.dumps({"name": "corp", "plugins": [{"name": "user-wb", "source": "./plugins/user-wb"}]}) + "\n",
        encoding="utf-8",
    )
    (oc_home / "opencode.json").write_text(
        json.dumps({"plugins": ["/opt/user-oc-plugin"], "mcp": {"user_oc": {"type": "local", "command": ["/bin/true"]}}}) + "\n",
        encoding="utf-8",
    )

    # Plant mock omp binary
    bin_dir = tmp_path / "host_bins"
    _make_exec(
        bin_dir / "omp",
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
omp_home = Path(os.environ["OMP_HOME"])
omp_home.mkdir(parents=True, exist_ok=True)
reg = omp_home / "plugins" / "omp-plugins.lock.json"
reg.parent.mkdir(parents=True, exist_ok=True)
if len(args) == 3 and args[:2] == ["plugin", "link"]:
    data = json.loads(reg.read_text(encoding="utf-8")) if reg.is_file() else {{"plugins": {{}}}}
    data.setdefault("plugins", {{}})["mindie-agent"] = {{"path": args[2]}}
    reg.write_text(json.dumps(data), encoding="utf-8", newline="\\n")
    sys.exit(0)
raise SystemExit(f"Unexpected OMP arguments: {{args!r}}")
""",
    )
    native_omp_lock = omp_home / "plugins" / "omp-plugins.lock.json"
    native_omp_lock.parent.mkdir(parents=True)
    native_omp_lock.write_text(json.dumps({"plugins": {"user-omp": {"path": "/opt/user-omp"}}}) + "\n", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    # Install runtime + all 8 hosts
    wh_dir = tmp_path / "wh"
    _build_probe_wheel(wh_dir, "0.2.0")
    receipt = installer.install_mindie_agent(
        installer.InstallOptions(
            hosts=ALL_HOST_IDS,
            wheelhouse_dir=wh_dir,
            data_home=data_home,
            config_home=config_home,
            skip_corpora=True,
        )
    )
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    assert receipt.update is not None and receipt.update.slot_id is not None

    # Seed user config & campaign data that must survive default uninstall
    (config_home / "machines.json").write_text('{"machines": {"a3": {"ssh_host": "192.0.2.1"}}}\n', encoding="utf-8")
    campaign_marker = data_home / "campaigns" / "c1" / "state.json"
    campaign_marker.parent.mkdir(parents=True, exist_ok=True)
    campaign_marker.write_text('{"ok": true}\n', encoding="utf-8")

    # Also create an extra inactive slot that should be removed while active slot holds .inuse!
    inactive_slot = data_home / "runtime" / "runtimes" / "inactive-slot-old"
    inactive_slot.mkdir(parents=True, exist_ok=True)
    (inactive_slot / "marker.txt").write_text("old", encoding="utf-8")
    active_slot_dir = data_home / "runtime" / "runtimes" / receipt.update.slot_id

    # 1. --dry-run must perform 0 disk writes
    rc_dry = install_cli.run_uninstall_cli(
        ["--host", "all", "--dry-run", "--json", "--data-home", str(data_home), "--config-home", str(config_home)]
    )
    assert rc_dry == 0
    dry_doc = json.loads(capsys.readouterr().out)
    assert dry_doc["dry_run"] is True
    assert (data_home / "bin" / "mindie").exists()
    assert (data_home / "bin" / "mindie-agent").exists()

    # 2. Real uninstall while active_slot_dir holds a live .inuse lease
    with acquire_generation_lease(active_slot_dir):
        rc_un = install_cli.run_uninstall_cli(
            ["--host", "all", "--json", "--data-home", str(data_home), "--config-home", str(config_home)]
        )
        assert rc_un == 0
        un_doc = json.loads(capsys.readouterr().out)
        assert un_doc["outcome"] == "succeeded"
        assert receipt.update.slot_id in un_doc["skipped_in_use"]
        assert active_slot_dir.is_dir(), "In-use slot must NOT be deleted during uninstall"
        assert not inactive_slot.exists(), "Inactive slot must be removed"

    # Shims & user ~/.local/bin symlinks removed
    assert not (data_home / "bin" / "mindie").exists()
    assert not (data_home / "bin" / "mindie-agent").exists()
    assert not (data_home / "current" / "mindie_shim.py").exists()
    assert not (fake_home / ".local" / "bin" / "mindie").exists()
    assert not (fake_home / ".local" / "bin" / "mindie-agent").exists()

    # User data & config_home preserved without --purge-data
    assert (config_home / "machines.json").is_file()
    assert (config_home / "privacy.json").is_file()
    assert campaign_marker.is_file()

    # Every host unregistered MindIE while preserving user configs intact!
    codex_toml = tomllib.loads((codex_home / "config.toml").read_text(encoding="utf-8"))
    assert codex_toml["model"] == "gpt-5"
    assert "user_tool" in codex_toml["mcp_servers"]
    assert "mindie_agent" not in codex_toml["mcp_servers"]
    assert "mindie-agent" not in codex_toml["mcp_servers"]
    assert not (codex_home / "plugins" / "mindie-agent-bundle").exists()

    cc_doc = json.loads((cc_home / ".claude.json").read_text(encoding="utf-8"))
    assert "user_cc" in cc_doc["mcpServers"] and "mindie-agent" not in cc_doc["mcpServers"]

    agy_doc = json.loads((agy_home / "mcp_config.json").read_text(encoding="utf-8"))
    assert "user_agy" in agy_doc["mcpServers"] and "mindie-agent" not in agy_doc["mcpServers"]

    dsh_after = dsh_prof.read_text(encoding="utf-8")
    assert "user-existing" in dsh_after and "mindie-agent" not in dsh_after

    kimi_doc = json.loads((kimi_home / "mcp.json").read_text(encoding="utf-8"))
    assert "user_kimi" in kimi_doc["mcpServers"] and "mindie-agent" not in kimi_doc["mcpServers"]
    assert not (kimi_home / "skills" / "mindie-agent").exists()

    wb_mkt = json.loads((wb_home / ".codebuddy-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    wb_names = [p["name"] for p in wb_mkt["plugins"]]
    assert wb_names == ["user-wb"]

    oc_doc = json.loads((oc_home / "opencode.json").read_text(encoding="utf-8"))
    assert "/opt/user-oc-plugin" in oc_doc["plugins"]
    assert not any("mindie-agent" in str(p) for p in oc_doc["plugins"])
    assert "user_oc" in oc_doc["mcp"] and "mindie-agent" not in oc_doc["mcp"]

    omp_doc = json.loads(native_omp_lock.read_text(encoding="utf-8"))
    assert "user-omp" in omp_doc["plugins"] and "mindie-agent" not in omp_doc["plugins"]

    # 3. After releasing .inuse, --purge-data removes config_home & remaining data_home
    rc_purge = install_cli.run_uninstall_cli(
        ["--host", "all", "--purge-data", "--json", "--data-home", str(data_home), "--config-home", str(config_home)]
    )
    assert rc_purge == 0
    purge_doc = json.loads(capsys.readouterr().out)
    assert purge_doc["outcome"] == "succeeded"
    assert not config_home.exists()
    assert not active_slot_dir.exists()


# ---------------------------------------------------------------------------
# 2. Deliverable 2: Dual shims, ~/.local/bin, POSIX Python, custom homes, P2-1
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_02_dual_shims_posix_python_custom_homes_and_path_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dual bin/mindie & bin/mindie-agent, POSIX abs Python, custom home persistence, ~/.local/bin & PATH output."""
    shim_src = shim.render_shim_source()
    assert len(shim_src.splitlines()) < 50
    assert "scripts/install.py" not in shim_src, "P2-1: stale scripts/install.py text leaked in shim"

    # POSIX host MCP command must invoke resolved absolute Python (never bare #!/usr/bin/env python3)
    s_path = tmp_path / "data" / "current" / "mindie_shim.py"
    py_path = Path(sys.executable).resolve()
    posix_cmd = shim.build_host_mcp_command(
        "agy",
        shim_path=s_path,
        signed_python=py_path,
        platform_kind=PlatformKind.DARWIN,
    )
    assert posix_cmd[:4] == (str(py_path), "-B", "-X", "utf8")
    assert posix_cmd[4] == str(s_path)

    # Generational Python forbidden on POSIX too
    with pytest.raises(PreconditionError) as gen_exc:
        shim.build_host_mcp_command(
            "agy",
            shim_path=s_path,
            signed_python=tmp_path / "runtime" / "runtimes" / "slot-1" / ".venv" / "bin" / "python",
            platform_kind=PlatformKind.LINUX,
        )
    assert gen_exc.value.error_code == "GENERATIONAL_PATH_FORBIDDEN"

    # Standalone install with custom --data-home and --config-home creates dual shims,
    # ~/.local/bin symlinks, persists homes into launcher.json, and prints actionable PATH + next step!
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    custom_data = tmp_path / "custom_data"
    custom_cfg = tmp_path / "custom_cfg"
    wh_dir = tmp_path / "wh_homes"
    _build_probe_wheel(wh_dir, "0.2.0")

    env = {
        "PATH": os.path.dirname(sys.executable) + os.pathsep + "/usr/bin:/bin",
        "HOME": str(fake_home),
        "TMPDIR": str(tmp_path),
        "MINDIE_INSTALL_STANDALONE": "1",
    }
    proc = run_owned(ProcessSpec(
        argv=(
            sys.executable,
            "-B",
            str(INSTALL_PY),
            "--wheelhouse-dir",
            str(wh_dir),
            "--data-home",
            str(custom_data),
            "--config-home",
            str(custom_cfg),
            "--skip-corpora",
            "--non-interactive",
        ),
        env_overrides=tuple(env.items()),
        deadline=Deadline.from_timeout(60.0),
    ))
    assert proc.exit_code == ExitCode.OK, (proc.stdout, proc.stderr)
    assert (custom_data / "bin" / "mindie").is_file()
    assert (custom_data / "bin" / "mindie-agent").is_file()
    assert (fake_home / ".local" / "bin" / "mindie").is_symlink()
    assert (fake_home / ".local" / "bin" / "mindie-agent").is_symlink()

    # Human output must show shim path, export PATH (since not on PATH), and next step (`doctor`)
    assert b"mindie" in proc.stdout
    assert b"export PATH=" in proc.stdout
    assert b"doctor" in proc.stdout

    # Launching BOTH ~/.local/bin/mindie AND current/mindie_shim.py with ZERO MINDIE_* env vars
    # must propagate custom_data & custom_cfg to the slot runtime!
    bare_env = {"PATH": "/usr/bin:/bin", "HOME": str(fake_home)}
    for cmd in (
        [str(fake_home / ".local" / "bin" / "mindie"), "print-homes"],
        [str(custom_data / "bin" / "mindie-agent"), "print-homes"],
        [sys.executable, "-B", "-X", "utf8", str(custom_data / "current" / "mindie_shim.py"), "print-homes"],
    ):
        run = run_owned(ProcessSpec(
            argv=tuple(cmd),
            env_overrides=tuple(bare_env.items()),
            env_unset=tuple(key for key in os.environ if key.startswith("MINDIE_")),
            deadline=Deadline.from_timeout(15.0),
        ))
        assert run.exit_code == ExitCode.OK, f"cmd={cmd} failed: {run.stderr}"
        got = json.loads(run.stdout.strip())
        assert Path(got["data_home"]).resolve() == custom_data.resolve(), f"cmd={cmd} lost data_home: {got}"
        assert Path(got["config_home"]).resolve() == custom_cfg.resolve(), f"cmd={cmd} lost config_home: {got}"


# ---------------------------------------------------------------------------
# 3. Deliverable 3: Channel precedence, air-gap forwarding, install.ps1 parity
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_03_channel_precedence_airgap_forwarding_and_ps1_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unified channel precedence (--channel-url > MINDIE_CHANNEL_URL > saved > default), air-gap bundle forwarding & ps1 parity."""
    cfg_home = tmp_path / "cfg"
    cfg_home.mkdir()
    saved_url = "https://saved.example.com/release-channel.json"
    env_url = "https://env.example.com/release-channel.json"
    cli_url = "https://cli.example.com/release-channel.json"
    (cfg_home / "config.json").write_text(json.dumps({"channel_url": saved_url}) + "\n", encoding="utf-8")

    # 1. Unified channel precedence in installer, cli dry-run, and scripts/install.py
    monkeypatch.setenv("MINDIE_CHANNEL_URL", env_url)
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)

    plan_env = installer.plan_install(installer.InstallOptions(hosts=("codex",), dry_run=True, config_home=cfg_home))
    assert plan_env.effective_channel_url == env_url
    plan_cli = installer.plan_install(
        installer.InstallOptions(hosts=("codex",), dry_run=True, config_home=cfg_home, channel_url=cli_url)
    )
    assert plan_cli.effective_channel_url == cli_url

    assert install_cli.run_install(["--host", "codex", "--dry-run", "--json", "--config-home", str(cfg_home)]) == 0
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["plan"]["effective_channel_url"] == sanitize_url(env_url)

    opts_sa = standalone_install._parse_cli_args(["--dry-run", "--json", "--config-home", str(cfg_home)])
    sa_plan = standalone_install._build_dry_run_plan(opts_sa, 0.0)
    assert sa_plan["effective_channel_url"] == env_url

    # 2. install.sh: MINDIE_BUNDLE_DIR forwards --bundle-dir to install.py AND rejects incomplete bundle before curl!
    fake_bin = tmp_path / "fake_bin"
    curl_flag = tmp_path / "curl.flag"
    _make_exec(fake_bin / "curl", f"#!/usr/bin/env sh\ntouch {str(curl_flag)!r}\nexit 99\n")

    # 2a. Incomplete local bundle via MINDIE_BUNDLE_DIR -> exit 10, zero curl!
    incomplete_bundle = tmp_path / "incomplete_bundle"
    incomplete_bundle.mkdir()
    sh_env_inc = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path / "sh_home"),
        "TMPDIR": str(tmp_path),
        "MINDIE_PYTHON": sys.executable,
        "MINDIE_BUNDLE_DIR": str(incomplete_bundle),
    }
    p_inc = run_owned(ProcessSpec(
        argv=("sh", str(INSTALL_SH)),
        env_overrides=tuple(sh_env_inc.items()),
        deadline=Deadline.from_timeout(15.0),
    ))
    assert p_inc.exit_code == ExitCode.PRECONDITION_DENIED, p_inc.stderr
    assert not curl_flag.exists(), "Incomplete local bundle must NEVER fall back to online curl!"

    # 2b. Complete bundle via MINDIE_BUNDLE_DIR -> forwards --bundle-dir to install.py!
    good_bundle = tmp_path / "good_bundle"
    good_bundle.mkdir()
    argv_out = tmp_path / "forwarded_argv.json"
    stub_py = good_bundle / "install.py"
    stub_py.write_text(
        f"import json, sys\nfrom pathlib import Path\nPath({str(argv_out)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    stub_sha = hashlib.sha256(stub_py.read_bytes()).hexdigest()
    (good_bundle / "SHA256SUMS").write_text(f"{stub_sha}  install.py\n", encoding="utf-8")
    sh_env_ok = {**sh_env_inc, "MINDIE_BUNDLE_DIR": str(good_bundle)}
    p_fwd = run_owned(ProcessSpec(
        argv=("sh", str(INSTALL_SH), "--dry-run"),
        env_overrides=tuple(sh_env_ok.items()),
        deadline=Deadline.from_timeout(15.0),
    ))
    assert p_fwd.exit_code == ExitCode.OK, p_fwd.stderr
    assert not curl_flag.exists()
    fwd_argv = json.loads(argv_out.read_text(encoding="utf-8"))
    assert "--bundle-dir" in fwd_argv and str(good_bundle) in fwd_argv

    # 3. install.ps1 parity: LF-only, zero BOM, -h/--help, --insecure/MINDIE_INSECURE_TLS, lowercase proxies,
    #    --bundle-dir forwarding, incomplete bundle rejection, and 0 ENT001 violations!
    ps1_raw = INSTALL_PS1.read_bytes()
    assert b"\r\n" not in ps1_raw and not ps1_raw.startswith(b"\xef\xbb\xbf")
    ps1_text = ps1_raw.decode("utf-8")
    for required in (
        "-h",
        "--help",
        "--insecure",
        "MINDIE_INSECURE_TLS",
        "[WARN]",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "--bundle-dir",
    ):
        assert required in ps1_text, f"install.ps1 missing parity token {required!r}"
    assert enterprise_net_gate.scan_script_text(ps1_text, "install.ps1") == []


# ---------------------------------------------------------------------------
# 4. Deliverable 3b: Offline sibling corpora, doctor KB home/warn, --repair, --surface, --allow-root
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_04_offline_corpora_doctor_kb_repair_surface_and_allow_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline --wheelhouse-dir sibling corpora discovery, doctor MINDIE_KB_HOME & 0-unit warn, --repair host refresh, --surface all,workflow, --allow-root."""
    # 1. Offline --wheelhouse-dir <rel>/wheelhouse discovers sibling <rel>/mindie-corpora-0.2.0.tar.gz!
    rel_dir = tmp_path / "release_drop"
    wh_sub = rel_dir / "wheelhouse"
    _build_probe_wheel(wh_sub, "0.2.0")
    corp_tar, corp_sha = _build_corpora_tarball(rel_dir / "mindie-corpora-0.2.0.tar.gz", version="0.2.0")
    (rel_dir / "SHA256SUMS").write_text(f"{corp_sha}  {corp_tar.name}\n", encoding="utf-8")

    data_upd = tmp_path / "data_upd"
    upd_res = updater.apply_update(data_home=data_upd, wheelhouse_dir=wh_sub, allow_same_version=True)
    assert upd_res.outcome is OutcomeState.SUCCEEDED, upd_res.message
    assert (data_upd / "kb" / "feeds" / "active-pointer.json").is_file(), "updater failed to discover sibling corpora"

    # Standalone scripts/install.py also discovers sibling corpora & rejects tampered SHA256SUMS
    data_sa = tmp_path / "data_sa"
    cfg_sa = tmp_path / "cfg_sa"
    sa_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "sa_home"),
        "TMPDIR": str(tmp_path),
        "MINDIE_INSTALL_STANDALONE": "1",
    }
    p_sa = run_owned(ProcessSpec(
        argv=(
            sys.executable,
            "-B",
            str(INSTALL_PY),
            "--wheelhouse-dir",
            str(wh_sub),
            "--data-home",
            str(data_sa),
            "--config-home",
            str(cfg_sa),
            "--non-interactive",
            "--json",
        ),
        env_overrides=tuple(sa_env.items()),
        deadline=Deadline.from_timeout(60.0),
    ))
    assert p_sa.exit_code == ExitCode.OK, p_sa.stderr
    assert (data_sa / "kb" / "feeds" / "active-pointer.json").is_file(), "install.py failed to discover sibling corpora"

    # 2. doctor honors MINDIE_KB_HOME (not MINDIE_KB_ROOT) and warns when KB units == 0
    kb_custom = tmp_path / "custom_kb_home"
    kb_custom.mkdir()
    conn = open_database(kb_custom / "kb-state.sqlite3", policy=SqlitePolicy())
    assert conn.execute("PRAGMA journal_mode;").fetchone() == ("wal",)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.close()
    monkeypatch.setenv("MINDIE_KB_HOME", str(kb_custom))
    monkeypatch.delenv("MINDIE_KB_ROOT", raising=False)
    monkeypatch.delenv("MINDIE_KB_FEEDS_ROOT", raising=False)
    doc_rep = doctor.run_doctor_checks(data_home=tmp_path / "empty_doc_data", config_home=tmp_path / "empty_doc_cfg", host_installers={})
    by_name = {c.name: c for c in doc_rep.checks}
    assert "kb=ok" in by_name["sqlite"].details, f"doctor ignored MINDIE_KB_HOME: {by_name['sqlite']}"
    assert "kb_corpora" in by_name and by_name["kb_corpora"].status == "warn"
    remediation = by_name["kb_corpora"].remediation
    assert remediation is not None and "kb sync" in remediation

    # 3. updater --repair repairs missing shim even on same-version AND refreshes already-registered host!
    codex_home = tmp_path / "repair_codex"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_upd))
    shim_res = shim.write_shim_and_wrapper(data_home=data_upd)
    codex_drv = hosts.CodexHostInstaller()
    plan_c = codex_drv.plan(codex_drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert codex_drv.apply(plan_c, deadline=Deadline.from_timeout(15.0)).outcome is OutcomeState.SUCCEEDED
    # Break shim & delete one skill file -> run update apply --repair -> both must be repaired!
    shim_res.shim_path.unlink()
    opt_skill = codex_home / "skills" / "mindie-optimize" / "SKILL.md"
    if opt_skill.is_file():
        opt_skill.unlink()
    rc_rep = install_cli.run_update(
        ["apply", "--repair", "--data-home", str(data_upd), "--json"]
    )
    assert rc_rep == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["outcome"] == "succeeded"
    assert shim_res.shim_path.is_file(), "--repair must regenerate missing shim even on same-version"
    assert opt_skill.is_file(), "--repair must refresh already-registered host skills idempotently"

    # 4. Additive --surface all,workflow accepted & install --schema remains < 2,048 B
    assert install_cli.run_install(
        ["--host", "codex", "--surface", "all,workflow", "--dry-run", "--json", "--data-home", str(tmp_path / "sf_d")]
    ) == 0
    sf_doc = json.loads(capsys.readouterr().out)
    assert "--surface" in sf_doc["plan"]["host_plans"][0]["mcp_command"]
    assert "all,workflow" in sf_doc["plan"]["host_plans"][0]["mcp_command"]

    assert cli_main(["install", "--schema"]) == 0
    schema_bytes = capsys.readouterr().out.encode("utf-8")
    assert len(schema_bytes) < 2048, f"install --schema exceeded 2048 B: {len(schema_bytes)}"

    # 5. P0-6: sharing set accepts --allow-root alias
    ws_dir = tmp_path / "ws_project"
    ws_dir.mkdir()
    assert install_cli.run_sharing(
        ["set", "contribute-kb", "--allow-root", str(ws_dir), "--config-home", str(tmp_path / "sh_cfg"), "--json"]
    ) == 0
    sh_doc = json.loads(capsys.readouterr().out)
    assert str(ws_dir) in sh_doc["record"]["project_roots"]


# ---------------------------------------------------------------------------
# 5. Deliverable 4: All 3 skills on 8 hosts, SSOT paths, DSH YAML, OC/Codex/CC/AGY/Kimi, OMP Win
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_05_all_3_skills_8host_activation_dsh_yaml_and_omp_win_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 3 skills compiled & deployed to all 8 hosts, SSOT resolver parity, DSH flow YAML, OC dir, OMP Win entry."""
    # All 8 hosts compile all 3 skills & zero drift in plugins/generated/
    report = plugins_gen.compile_all_plugins(check_only=True)
    assert report.ok is True, f"plugins/generated drift: {report.drifted_files} {report.extra_files}"
    for hid in ALL_HOST_IDS:
        bundle = plugins_gen.compile_host_plugin(hid)
        skill_keys = [k for k in bundle if k.endswith("/SKILL.md")]
        names = {Path(k).parent.name for k in skill_keys}
        assert names == {"mindie-agent", "mindie-optimize", "mindie-workflows"}, (hid, names)

    # 3. Unified SSOT config-dir & binary parity across detect, dry-run, apply, doctor
    # 3a. WorkBuddy detects `codebuddy` binary
    orig_path = os.environ.get("PATH", "")
    cb_bin_dir = tmp_path / "cb_bin"
    _make_exec(cb_bin_dir / "codebuddy", "#!/usr/bin/env sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(cb_bin_dir))
    monkeypatch.delenv("WORKBUDDY_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty_home"))
    wb_det = hosts.WorkBuddyHostInstaller().detect()
    assert wb_det.installed is True and wb_det.binary_path == cb_bin_dir / "codebuddy"
    monkeypatch.setenv("PATH", orig_path)

    # 3b. AGY accepts an explicit config home and otherwise uses the current path.
    monkeypatch.delenv("AGY_CONFIG_DIR", raising=False)
    monkeypatch.setenv("AGY_HOME", str(tmp_path / "my_agy_home"))
    assert hosts.AntigravityHostInstaller()._config_dir() == tmp_path / "my_agy_home"
    monkeypatch.delenv("AGY_HOME", raising=False)
    fresh_home = tmp_path / "fresh_home"
    fresh_home.mkdir()
    monkeypatch.setenv("HOME", str(fresh_home))
    monkeypatch.setenv("USERPROFILE", str(fresh_home))
    assert hosts.AntigravityHostInstaller()._config_dir() == fresh_home / ".gemini" / "config"
    historical_agy = fresh_home / ".gemini" / "antigravity"
    historical_agy.mkdir(parents=True)
    for platform in (PlatformKind.LINUX, PlatformKind.WIN32):
        driver = hosts.AntigravityHostInstaller(platform_kind=platform)
        assert driver._config_dir() == fresh_home / ".gemini" / "config"
        with monkeypatch.context() as override:
            override.setenv("AGY_CONFIG_DIR", str(historical_agy))
            assert driver._config_dir() == historical_agy

    # 3c. Kimi uses ~/.kimi-code and accepts an explicit historical home.
    monkeypatch.delenv("KIMI_CODE_HOME", raising=False)
    monkeypatch.delenv("KIMI_HOME", raising=False)
    monkeypatch.delenv("KIMI_SHARE_DIR", raising=False)
    kimi_fresh_home = tmp_path / "kimi_fresh_home"
    kimi_fresh_home.mkdir()
    monkeypatch.setenv("HOME", str(kimi_fresh_home))
    monkeypatch.setenv("USERPROFILE", str(kimi_fresh_home))
    (kimi_fresh_home / ".kimi").mkdir()
    for platform in (PlatformKind.LINUX, PlatformKind.WIN32):
        assert hosts.KimiHostInstaller(platform_kind=platform)._config_dir() == kimi_fresh_home / ".kimi-code"
    monkeypatch.setenv("KIMI_HOME", str(kimi_fresh_home / ".kimi"))
    assert hosts.KimiHostInstaller()._config_dir() == kimi_fresh_home / ".kimi"

    # 3d. Windows config resolution agrees between install planning and host drivers.
    monkeypatch.setenv("APPDATA", str(tmp_path / "win_appdata"))
    monkeypatch.setenv("USERPROFILE", str(kimi_fresh_home))
    for var in ("DSH_HOME", "DSH_CONFIG_DIR", "WORKBUDDY_HOME", "OPENCODE_CONFIG_DIR", "XDG_CONFIG_HOME", "OMP_HOME"):
        monkeypatch.delenv(var, raising=False)
    for cls, expected in (
        (hosts.WorkBuddyHostInstaller, kimi_fresh_home / ".workbuddy"),
        (hosts.OpenCodeHostInstaller, kimi_fresh_home / ".config" / "opencode"),
        (hosts.DshHostInstaller, kimi_fresh_home / ".dsh"),
        (hosts.OmpHostInstaller, kimi_fresh_home / ".omp"),
    ):
        drv_win = cls(platform_kind=PlatformKind.WIN32)
        assert drv_win.detect().config_dir == expected

    # 4. DSH Cordis structural YAML merge preserves flow-style arrays + !!js tags and parses cleanly!
    flow_yaml = '[{insert: [{id: existing, name: existing, config: {expr: !!js "1 + 1"}}]}]\n'
    ssot = plugins_gen.load_ssot()
    patch_body = plugins_gen._render_dsh_cordis_patch_yml(ssot, ssot.hosts["dsh"])
    merged = hosts._merge_dsh_profile_patch(flow_yaml, patch_body)
    parsed = hosts._load_dsh_cordis_yaml(merged)
    assert isinstance(parsed, list)
    ids = [entry.get("id") for block in parsed if isinstance(block, dict) for entry in (block.get("insert") or []) if isinstance(entry, dict)]
    assert "existing" in ids and "mindie-agent-skill" in ids and "mindie-agent-host" in ids
    assert "!!js" in merged

    # 5. OpenCode registers plugin DIRECTORY (not index.mjs file) + native mcp + all 3 skills!
    oc_home = tmp_path / "oc_native"
    data_home = tmp_path / "data_native"
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(oc_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    oc_drv = hosts.OpenCodeHostInstaller()
    oc_plan = oc_drv.plan(oc_drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    oc_rcpt = oc_drv.apply(oc_plan, deadline=Deadline.from_timeout(15.0))
    assert oc_rcpt.outcome is OutcomeState.SUCCEEDED, oc_rcpt.message
    oc_cfg = json.loads((oc_home / "opencode.json").read_text(encoding="utf-8"))
    assert str(oc_home / "plugins" / "mindie-agent") in oc_cfg["plugins"]
    assert not any(str(p).endswith("index.mjs") for p in oc_cfg["plugins"])
    assert "mindie-agent" in oc_cfg.get("mcp", {}).get("servers", {})
    for sname in ("mindie-agent", "mindie-optimize", "mindie-workflows"):
        assert (oc_home / "skills" / sname / "SKILL.md").is_file()

    # 6. Kimi deploys ALL 3 skills into <KIMI_CODE_HOME>/skills/*
    kimi_home = tmp_path / "kimi_3skills"
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_home))
    kimi_drv = hosts.KimiHostInstaller()
    k_rcpt = kimi_drv.apply(
        kimi_drv.plan(kimi_drv.detect(), shim_path=shim_res.shim_path, signed_python=shim_res.signed_python),
        deadline=Deadline.from_timeout(15.0),
    )
    assert k_rcpt.outcome is OutcomeState.SUCCEEDED, k_rcpt.message
    for sname in ("mindie-agent", "mindie-optimize", "mindie-workflows"):
        assert (kimi_home / "skills" / sname / "SKILL.md").is_file()

    # 7. OMP Windows standalone resolveStableEntry resolves interpreter from current/launcher.json without current/python.exe
    node_bin = shutil.which("node")
    assert node_bin and Path(node_bin).is_file(), "node is required to run the host plugin"
    omp_win_data = tmp_path / "omp_win_data"
    (omp_win_data / "current").mkdir(parents=True)
    (omp_win_data / "current" / "mindie_shim.py").write_text("# shim\n", encoding="utf-8")
    real_win_py = tmp_path / "Python312" / "python.exe"
    real_win_py.parent.mkdir(parents=True)
    real_win_py.write_text("MZ-real-python", encoding="utf-8")
    (omp_win_data / "current" / "launcher.json").write_text(
        json.dumps({"schema": "mindie-shim-homes/1", "data_home": str(omp_win_data), "python": str(real_win_py)}),
        encoding="utf-8",
    )
    paths_uri = (HOST_JS_DIR / "paths.mjs").resolve().as_uri()
    js_probe = (
        f"import {{ resolveStableEntry }} from {json.dumps(paths_uri)};\n"
        f"const res = resolveStableEntry({{ env: {{ MINDIE_DATA_HOME: {json.dumps(str(omp_win_data))} }}, platform: 'win32' }});\n"
        "console.log(JSON.stringify(res));\n"
    )
    p_js = run_owned(ProcessSpec(
        argv=(node_bin, "--input-type=module", "-e", js_probe),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert p_js.exit_code == ExitCode.OK, p_js.stderr
    js_out = json.loads(p_js.stdout.strip())
    assert js_out["command"] == str(real_win_py), f"Expected launcher.json Python, got {js_out}"
    assert js_out["exists"] is True


# ---------------------------------------------------------------------------
# 6. Live QA Pass #1 Regressions (RT-LIVE-002..021 & RT-3 native activation)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_p1c_06_live_qa_pass1_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close RT-LIVE-002/003/004/005/006/012/013/021 and RT-3 live host registration defects."""
    # 1. RT-LIVE-004: install.sh --wheelhouse-dir <dir> --dry-run runs offline with ZERO curl calls!
    fake_bin = tmp_path / "fake_bin_wh"
    curl_flag = tmp_path / "curl_wh.flag"
    _make_exec(fake_bin / "curl", f"#!/usr/bin/env sh\ntouch {str(curl_flag)!r}\nexit 99\n")
    wh_drop = tmp_path / "wh_drop" / "wheelhouse"
    wh_drop.mkdir(parents=True)
    sh_env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path / "wh_home"),
        "TMPDIR": str(tmp_path),
        "MINDIE_PYTHON": sys.executable,
    }
    p_wh = run_owned(ProcessSpec(
        argv=("sh", str(INSTALL_SH), "--wheelhouse-dir", str(wh_drop), "--dry-run", "--json"),
        env_overrides=tuple(sh_env.items()),
        deadline=Deadline.from_timeout(15.0),
    ))
    assert p_wh.exit_code == ExitCode.OK, p_wh.stderr
    assert not curl_flag.exists(), "install.sh --wheelhouse-dir --dry-run must NEVER invoke curl"
    assert json.loads(p_wh.stdout)["dry_run"] is True

    # 2. RT-LIVE-005: _find_uv_binary locates ~/.local/bin/uv outside PATH & _format_proc_error surfaces stdout!
    uv_home = tmp_path / "uv_home"
    local_uv = _make_exec(uv_home / ".local" / "bin" / "uv", "#!/usr/bin/env sh\nexit 0\n")
    monkeypatch.setenv("HOME", str(uv_home))
    monkeypatch.setenv("PATH", "/nonexistent_path_for_test")
    found_uv = updater._find_uv_binary(PlatformKind.LINUX)
    assert found_uv == local_uv

    failed_venv = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-B", "-c", "print('ensurepip is not available'); raise SystemExit(1)"),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert failed_venv.exit_code == ExitCode.RUNTIME_ERROR and failed_venv.stderr == b""
    assert updater._format_proc_error(failed_venv) == "ensurepip is not available"

    # 3. RT-LIVE-006: update check --channel-url bypasses stale cached GitCode failure & keys cache by URL!
    cache_home = tmp_path / "ch_cache"
    data_ch = tmp_path / "ch_data"
    cache_home.mkdir()
    data_ch.mkdir()
    updater.write_update_state(
        updater.UpdateState(
            last_check_epoch=9_999_999_999.0,
            channel_cached_at_epoch=0.0,
            consecutive_failures=1,
            next_retry_after_epoch=10_000_003_599.0,
            available_version=None,
            available_revision=None,
            last_error="GITCODE_RELEASE_BLOCKED",
            channel_url=channel.DEFAULT_CHANNEL_URL,
        ),
        cache_home=cache_home,
    )
    ch_dir = tmp_path / "local_ch"
    ch_dir.mkdir()
    sums_p = ch_dir / "SHA256SUMS"
    wh_dummy = ch_dir / "mindie-agent-0.9.0-wheelhouse.tar.gz"
    wh_dummy.write_bytes(b"dummy")
    wh_sha = hashlib.sha256(wh_dummy.read_bytes()).hexdigest()
    corp_dummy = ch_dir / "mindie-corpora-0.9.0.tar.gz"
    corp_dummy.write_bytes(b"corpora-dummy")
    corp_sha = hashlib.sha256(corp_dummy.read_bytes()).hexdigest()
    sums_p.write_text(f"{wh_sha}  {wh_dummy.name}\n{corp_sha}  {corp_dummy.name}\n", encoding="utf-8")
    ch_file = ch_dir / "release-channel.json"
    ch_file.write_text(
        json.dumps(
            {
                "schema": "mindie-release-channel/1",
                "version": "0.9.0",
                "revision": 99,
                "published_at": "2026-11-30T00:00:00Z",
                "package": {
                    "wheelhouse_url": wh_dummy.resolve().as_uri(),
                    "wheelhouse_sha256": wh_sha,
                    "wheelhouse_bytes": wh_dummy.stat().st_size,
                    "sha256sums_url": sums_p.resolve().as_uri(),
                },
                "corpora": {
                    "repo": "https://gitcode.com/Ascend/mindie-agent",
                    "snapshot_tag": "v0.9.0",
                    "bundle_url": corp_dummy.resolve().as_uri(),
                    "bundle_sha256": corp_sha,
                    "bundle_bytes": corp_dummy.stat().st_size,
                },
                "host_compat": {hid: ">=0.1.0,<99.0.0" for hid in ALL_HOST_IDS},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    chk = updater.check_for_update(
        channel_url=ch_file.resolve().as_uri(),
        data_home=data_ch,
        cache_home=cache_home,
        allow_file_url=True,
    )
    assert chk.ok is True and chk.from_cache is False, chk
    assert chk.available_version == "0.9.0"
    assert chk.state.channel_url == ch_file.resolve().as_uri()

    # 4. RT-LIVE-012 & RT-3: install --host codex/cc/oc reuses active slot (0 network) & writes native configs + 3 skills!
    data_reuse = tmp_path / "reuse_data"
    cfg_reuse = tmp_path / "reuse_cfg"
    wh_reuse = tmp_path / "reuse_wh"
    _build_probe_wheel(wh_reuse, "0.2.0")
    corp_tar, corp_tar_sha = _build_corpora_tarball(tmp_path / "mindie-corpora-0.2.0.tar.gz", version="0.2.0")
    monkeypatch.setenv("HOME", str(tmp_path / "reuse_home"))
    monkeypatch.setenv("PATH", os.path.dirname(sys.executable) + os.pathsep + "/usr/bin:/bin")
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_reuse))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_reuse))

    # First install runtime + corpora (RT-LIVE-013: verify extended-path uninstall handles >260 char deep corpora paths!)
    r1 = installer.install_mindie_agent(
        installer.InstallOptions(
            hosts=("auto",),
            wheelhouse_dir=wh_reuse,
            corpora_path=corp_tar,
            data_home=data_reuse,
            config_home=cfg_reuse,
        )
    )
    assert r1.outcome is OutcomeState.SUCCEEDED, r1.message
    feeds_ptr = json.loads((data_reuse / "kb" / "feeds" / "active-pointer.json").read_text(encoding="utf-8"))
    assert feeds_ptr["release_dir"] == corp_tar_sha[:16]
    # Leave a deeply nested corpus file for the real uninstall path to remove.
    deep_probe_dir = data_reuse / "kb" / "feeds" / "r" / feeds_ptr["release_dir"] / ("d" * 70) / ("e" * 70) / ("f" * 70)
    deep_probe_dir.mkdir(parents=True, exist_ok=True)
    deep_file = deep_probe_dir / ("unit-" + "x" * 70 + ".md")
    deep_file.write_text("# deep\n", encoding="utf-8")
    assert len(str(deep_file)) > 260

    # Second call: `install --host codex,cc` with NO wheelhouse/bundle/channel MUST reuse active slot (0 network)!
    codex_dir = tmp_path / "rt3_codex"
    cc_dir = tmp_path / "rt3_cc"
    codex_dir.mkdir()
    cc_dir.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_dir))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cc_dir))

    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    r2 = installer.install_mindie_agent(
        installer.InstallOptions(hosts=("codex", "cc"), data_home=data_reuse, config_home=cfg_reuse)
    )
    assert r2.outcome is OutcomeState.SUCCEEDED, r2.message
    assert r2.update is not None and r2.update.slot_id == r1.update.slot_id

    # RT-3 native registrations + all 3 skills verified!
    ctoml = tomllib.loads((codex_dir / "config.toml").read_text(encoding="utf-8"))
    assert "mindie_agent" in ctoml["mcp_servers"]
    cjson = json.loads((cc_dir / ".claude.json").read_text(encoding="utf-8"))
    assert "mindie-agent" in cjson["mcpServers"]
    for hdir in (codex_dir, cc_dir):
        for sname in ("mindie-agent", "mindie-optimize", "mindie-workflows"):
            assert (hdir / "skills" / sname / "SKILL.md").is_file()

    removed = installer.uninstall_mindie_agent(
        installer.UninstallOptions(data_home=data_reuse, config_home=cfg_reuse, purge_data=True)
    )
    assert removed.outcome is OutcomeState.SUCCEEDED, removed
    assert data_reuse / "kb" in removed.removed_paths
    assert not deep_file.exists()

    # 5. RT-LIVE-021 / P1-10: DSH top-level mapping YAML migrates cleanly to top-level array for DSH 0.2.0-rc.2!
    ssot = plugins_gen.load_ssot()
    patch_body = plugins_gen._render_dsh_cordis_patch_yml(ssot, ssot.hosts["dsh"])
    mapping_yaml = "plugins:\n  user-plugin:\n    enabled: true\n"
    merged_map = hosts._merge_dsh_profile_patch(mapping_yaml, patch_body)
    parsed_map = hosts._load_dsh_cordis_yaml(merged_map)
    assert isinstance(parsed_map, list)
    ins_ids = [
        e.get("id")
        for blk in parsed_map
        if isinstance(blk, dict) and isinstance(blk.get("insert"), list)
        for e in blk["insert"]
        if isinstance(e, dict)
    ]
    assert "user-plugin" in ins_ids and "mindie-agent-skill" in ins_ids and "mindie-agent-host" in ins_ids
