# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""OMP G1-G4 hard gates, 8-host SSOT plugin verification, WB/OC/Kimi invariants, and CLI routing."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.cli.main import main as cli_main
from mindie_agent.core.consent import ConsentTier, read_consent
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import PlatformKind, resolve_config_home, resolve_data_home
from mindie_agent.install import hosts, installer, plugins_gen, shim
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.mcp.schemas import build_tool_schemas

from .test_install_and_updater import _host_command

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGINS_ROOT = REPO_ROOT / "plugins"
GENERATED_ROOT = PLUGINS_ROOT / "generated"
SRC_ROOT = REPO_ROOT / "src"


def _kimi_code_binary(bin_dir: Path) -> Path:
    if os.name != "nt":
        return _host_command(bin_dir, "kimi", "raise SystemExit(0)\n")
    bin_dir.mkdir(parents=True)
    executable = bin_dir / "kimi.exe"
    shutil.copyfile(sys.executable, executable)
    return executable


# ---------------------------------------------------------------------------
# 1. OMP Hard Gates G1 - G4
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_omp_gate_g1_zero_windows_blockers_and_win32_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    omp_dir = GENERATED_ROOT / "omp"
    assert omp_dir.is_dir()

    # Scan generated OMP artifacts and hosts.py for all 5 legacy Windows blockers (G1).
    forbidden_g1 = (
        "os." + "execve",
        '"' + "python3" + '"',
        "'" + "python3" + "'",
        ".local/" + "share",
        "SIG" + "TERM",
        "sys" + "temd",
    )
    scan_targets = [
        *(p for p in sorted(omp_dir.rglob("*")) if p.suffix != ".md"),
        SRC_ROOT / "mindie_agent" / "install" / "hosts.py",
    ]
    for path in scan_targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden_g1:
            assert token not in text, f"G1 blocker {token!r} found in {path.relative_to(REPO_ROOT)}"

    # Scan ALL 8 generated plugin trees for forbidden generational paths.
    for path in sorted(GENERATED_ROOT.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for gen_tok in ("/generations/", "/runtimes/"):
            assert gen_tok not in text, f"Generational path {gen_tok!r} in {path.relative_to(REPO_ROOT)}"

    # index.ts must delegate cross-platform dirs/paths/spawn/fake-bin filtering to a self-contained
    # relative mindie-host-js bundle (never a bare monorepo "mindie-host-js" package specifier).
    index_ts = (omp_dir / "index.ts").read_text(encoding="utf-8")
    for fn in (
        "resolveDataDirs",
        "spawnWindowless",
        "normalizeWinPath",
        "filterFakeBinaries",
        "maybeTriggerAsyncUpdate",
    ):
        assert fn in index_ts, f"omp/index.ts missing {fn}"
    assert 'from "mindie-host-js"' not in index_ts and "from 'mindie-host-js'" not in index_ts, (
        "omp/index.ts must not use bare monorepo package specifier 'mindie-host-js'"
    )
    assert 'from "./' in index_ts or "from './" in index_ts, (
        "omp/index.ts must import mindie-host-js via a self-contained relative path "
        "(e.g. ./vendor/mindie-host-js/index.mjs)"
    )

    omp_pkg_text = (omp_dir / "package.json").read_text(encoding="utf-8")
    assert '"workspace:*"' not in omp_pkg_text, (
        "plugins/generated/omp/package.json must not declare monorepo-only 'workspace:*' dependency"
    )
    omp_pkg = json.loads(omp_pkg_text)
    deps = omp_pkg.get("dependencies") or {}
    assert all(not str(v).startswith("workspace:") for v in deps.values()), (
        f"plugins/generated/omp/package.json contains workspace dependency: {deps}"
    )

    # Simulated Win32 plan uses signed python.exe -B -X utf8 <shim> and %USERPROFILE%\.omp (RT-LIVE-002).
    drv_win = hosts.OmpHostInstaller(platform_kind=PlatformKind.WIN32)
    monkeypatch.delenv("OMP_HOME", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "win_appdata"))
    det = drv_win.detect()
    assert det.config_dir == Path.home() / ".omp"
    win_shim = tmp_path / "localdata" / "mindie-agent" / "current" / "mindie_shim.py"
    win_py = tmp_path / "Python311" / "python.exe"
    plan = drv_win.plan(det, shim_path=win_shim, signed_python=win_py)
    assert plan.hooks_count == 0
    assert plan.mcp_command[0] == str(win_py)
    assert plan.mcp_command[1:4] == ("-B", "-X", "utf8")
    assert plan.mcp_command[4] == str(win_shim)
    assert "--host" in plan.mcp_command and "omp" in plan.mcp_command
    assert not any("/runtimes/" in tok.replace("\\", "/") for tok in plan.mcp_command)


@pytest.mark.tier0
def test_omp_gate_g2_mcp_json_timeout_and_enterprise_tls_utf8() -> None:
    mcp_path = GENERATED_ROOT / "omp" / ".mcp.json"
    doc = json.loads(mcp_path.read_text(encoding="utf-8"))
    servers = doc["mcpServers"]
    assert list(servers.keys()) == ["mindie-agent"]
    srv = servers["mindie-agent"]
    assert srv["timeout"] == 660_000
    assert "--host" in srv["args"]
    assert srv["args"][srv["args"].index("--host") + 1] == "omp"
    assert "/runtimes/" not in srv["command"] and "/generations/" not in srv["command"]
    assert srv["command"].lower() not in ("python", "python3", "python.exe")

    env = srv["env"]
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GCM_INTERACTIVE"] == "never"

    env_vars = set(srv["envVars"])
    assert "MINDIE_TASK_TARGET" in env_vars and "MINDIE_TASK_TARGET" not in env
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "UV_SYSTEM_CERTS",
        "UV_NATIVE_TLS",
    ):
        assert key in env_vars, f"OMP .mcp.json missing enterprise passthrough var {key}"


@pytest.mark.tier0
@pytest.mark.parametrize("platform_kind", [PlatformKind.LINUX, PlatformKind.WIN32, PlatformKind.WSL2])
def test_codex_target_selected_at_launch_after_install(platform_kind: PlatformKind) -> None:
    path = GENERATED_ROOT / "codex/plugins/mindie-agent/.mcp.json"
    entry = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["mindie_agent"]
    empty = hosts._render_codex_mcp_toml_block(entry, platform_kind=platform_kind, environ={})
    bound = hosts._render_codex_mcp_toml_block(
        entry, platform_kind=platform_kind, environ={"MINDIE_TASK_TARGET": "worker.example/job"}
    )
    assert empty == bound
    server = tomllib.loads(empty)["mcp_servers"]["mindie_agent"]
    assert "MINDIE_TASK_TARGET" in server["env_vars"]
    assert "MINDIE_TASK_TARGET" not in server.get("env", {})
    assert "worker.example/job" not in empty
    assert "SSH_AUTH_SOCK" not in server["env_vars"]


@pytest.mark.tier0
def test_omp_gate_g3_zero_private_dual_track_across_src_and_plugins() -> None:
    forbidden_g3 = (
        "bun:" + "sqlite",
        "/mindie-" + "capture",
        "mindie_local_" + "search",
        "experience" + ".py",
        "omp_transcript" + ".py",
    )
    for root in (SRC_ROOT, PLUGINS_ROOT):
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or not path.is_file() or path.is_symlink():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for token in forbidden_g3:
                assert token not in text, (
                    f"G3 forbidden dual-track token {token!r} found in {path.relative_to(REPO_ROOT)}"
                )

    assert not (GENERATED_ROOT / "omp" / "hooks.json").exists()
    pkg = json.loads((GENERATED_ROOT / "omp" / "package.json").read_text(encoding="utf-8"))
    assert pkg["omp"]["extensions"] == ["./index.ts"]


@pytest.mark.tier1
def test_omp_gate_g4_detect_under_10ms_dry_run_link_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. 8-host detect() runs in <10ms total with 0 disk writes.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    omp_home = tmp_path / "omp_home"
    monkeypatch.setenv("OMP_HOME", str(omp_home))
    monkeypatch.setenv("PATH", str(fake_bin))

    # Warm once then measure 5 rounds median across all 8 hosts.
    drivers = hosts.get_host_installers()
    assert tuple(drivers.keys()) == ALL_HOST_IDS
    samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        dets = {hid: drv.detect() for hid, drv in drivers.items()}
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(dets) == len(ALL_HOST_IDS)
    median_ms = sorted(samples_ms)[len(samples_ms) // 2]
    assert median_ms < 10.0, f"8-host detect median {median_ms:.2f}ms >= 10ms"

    # 2. `mindie-agent install --host omp --dry-run --json`: <30ms, exit 0, 0 writes.
    data_home = resolve_data_home()
    config_home = resolve_config_home()
    assert not data_home.exists() and not config_home.exists()
    rc = cli_main(["install", "--host", "omp", "--dry-run", "--json"])
    assert rc == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["plan"]["selected_hosts"] == ["omp"]
    assert dry_payload["plan"]["host_plans"][0]["hooks_count"] == 0
    assert float(dry_payload["plan"]["elapsed_ms"]) < 30.0
    assert not data_home.exists() and not config_home.exists() and not omp_home.exists()

    # 3. Mock `omp` CLI closed-loop link + JSON readback verification.
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    omp_bin_dir = tmp_path / "omp_bin"
    mock_omp = _host_command(
        omp_bin_dir, "omp",
        """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
omp_home = Path(os.environ["OMP_HOME"])
omp_home.mkdir(parents=True, exist_ok=True)
reg = omp_home / "plugins" / "omp-plugins.lock.json"
reg.parent.mkdir(parents=True, exist_ok=True)
mode = os.environ.get("MOCK_OMP_MODE", "ok")
if args[:2] == ["plugin", "link"] and len(args) == 3:
    if mode == "corrupt_readback":
        reg.write_text('{"plugins": {}}', encoding="utf-8")
        sys.exit(0)
    if mode == "fail_exit":
        sys.stderr.write("link error\\n")
        sys.exit(2)
    nm = reg.parent / "node_modules" / "@mindie-agent" / "omp-plugin"
    nm.parent.mkdir(parents=True, exist_ok=True)
    nm.unlink(missing_ok=True)
    nm.symlink_to(args[2], target_is_directory=True)
    reg.write_text(json.dumps({"plugins": {
        "@mindie-agent/omp-plugin": {"version": "0.2.0", "enabledFeatures": None, "enabled": True}
    }}), encoding="utf-8")
    sys.exit(0)
sys.exit(2)
""",
    )
    assert mock_omp.is_file()
    monkeypatch.setenv("PATH", str(omp_bin_dir))

    omp_drv = hosts.OmpHostInstaller()
    det_omp = omp_drv.detect()
    assert det_omp.installed is True
    assert det_omp.binary_path == mock_omp

    plan = omp_drv.plan(det_omp, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    receipt = omp_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.verified is True
    health = omp_drv.verify_readonly(det_omp)
    assert health.status == "healthy"

    # 4. Rollback test: pre-existing native lockfile restored when readback fails!
    registry_path = omp_home / "plugins" / "omp-plugins.lock.json"
    prior_content = json.dumps({"plugins": {"preexisting": {"path": "/opt/preexisting"}}}) + "\n"
    registry_path.write_text(prior_content, encoding="utf-8")
    monkeypatch.setenv("MOCK_OMP_MODE", "corrupt_readback")
    failed_receipt = omp_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert failed_receipt.outcome is OutcomeState.FAILED
    assert failed_receipt.verified is False
    assert registry_path.read_text(encoding="utf-8") == prior_content


@pytest.mark.tier1
def test_omp_standalone_isolated_node_esm_ts_runtime(tmp_path: Path) -> None:
    """Copied outside the repo, plugins/generated/omp/ must resolve & execute in real Node."""
    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")

    isolated_dir = tmp_path / "isolated_omp"
    shutil.copytree(GENERATED_ROOT / "omp", isolated_dir)
    assert not isolated_dir.resolve().is_relative_to(REPO_ROOT.resolve())

    pkg_text = (isolated_dir / "package.json").read_text(encoding="utf-8")
    index_uri = (isolated_dir / "index.ts").resolve().as_uri()
    data_home = tmp_path.resolve() / "data"
    config_home = tmp_path.resolve() / "config"
    script = f"""
import {{ MINDIE_OMP_PLUGIN, resolveOmpRuntime }} from {json.dumps(index_uri)};

const runtime = resolveOmpRuntime(
  {{
    MINDIE_DATA_HOME: {json.dumps(str(data_home))},
    MINDIE_CONFIG_HOME: {json.dumps(str(config_home))},
  }},
  process.platform,
);
console.log(JSON.stringify({{ metadata: MINDIE_OMP_PLUGIN, runtime }}));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(isolated_dir),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Isolated OMP index.ts failed to resolve/execute in Node (rc={proc.returncode}):\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert '"workspace:*"' not in pkg_text, (
        "Isolated OMP package.json must not contain monorepo-only 'workspace:*'"
    )
    payload = json.loads(proc.stdout)
    meta = payload["metadata"]
    runtime = payload["runtime"]
    assert meta["name"] == "mindie-agent"
    assert meta["hooksCount"] == 0
    assert meta["toolTimeoutMs"] == 660_000
    assert Path(runtime["dataHome"]) == data_home
    assert Path(runtime["configHome"]) == config_home
    stable_python = Path("python.exe") if os.name == "nt" else Path("bin/python")
    assert Path(runtime["stablePython"]) == data_home / "current" / stable_python
    for field in ("dataHome", "configHome", "stablePython"):
        val = runtime[field]
        assert isinstance(val, str) and Path(val).is_absolute()
        assert {"runtimes", "generations"}.isdisjoint(Path(val).parts)


# ---------------------------------------------------------------------------
# 2. 7-Host Zero-Hook + Codex 1 Interrupt Hook + SKILL.md + Zero Drift
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_zero_hook_7_hosts_codex_1_hook_skill_purity_and_zero_drift(tmp_path: Path) -> None:
    ssot = plugins_gen.load_ssot()

    # Zero-drift check against committed plugins/generated/.
    check_report = plugins_gen.compile_all_plugins(GENERATED_ROOT, check_only=True)
    assert check_report.ok is True, (
        f"plugins/generated drifted: drifted={check_report.drifted_files}, extra={check_report.extra_files}"
    )

    # Determinism / idempotency in fresh output dir.
    out_dir = tmp_path / "gen_out"
    r1 = plugins_gen.compile_all_plugins(out_dir, check_only=False)
    assert r1.ok is True and len(r1.files_written) > 0
    r2 = plugins_gen.compile_all_plugins(out_dir, check_only=False)
    assert r2.ok is True and r2.files_written == ()

    # Forbidden legacy files & directories absent across plugins/generated/.
    for path in GENERATED_ROOT.rglob("*"):
        assert path.name not in (
            "mindie_launch.py",
            "seed.pyz",
            "uv.lock",
            "harness-compatibility.json",
            "references",
        ), f"Forbidden legacy artifact in plugins/generated: {path}"

    # Verify all 8 hosts individually.
    for hid in ALL_HOST_IDS:
        host_dir = GENERATED_ROOT / hid
        assert host_dir.is_dir()

        # Hook count invariant: only codex has hooks.json (exact 1 Interrupt 3s hook).
        hook_files = [p for p in host_dir.rglob("hooks.json") if p.is_file()]
        if hid == "codex":
            assert len(hook_files) == 1
            hooks_doc = json.loads(hook_files[0].read_text(encoding="utf-8"))
            assert hooks_doc == {
                "hooks": {
                    "Interrupt": [
                        {
                            "hooks": [
                                {
                                    "type": "mcp_tool",
                                    "server": "mindie_agent",
                                    "tool": "mindie_interrupt",
                                    "arguments": {"turn_id": "${turn_id}"},
                                    "timeout": 3,
                                }
                            ]
                        }
                    ]
                }
            }
            codex_mcp = json.loads((host_dir / "plugins/mindie-agent/.mcp.json").read_text(encoding="utf-8"))
            srv = codex_mcp["mcpServers"]["mindie_agent"]
            assert srv["timeout"] == 660
            assert len(srv["env_vars"]) == 53
            assert len(set(srv["env_vars"])) == 53
            assert "MINDIE_TASK_TARGET" in srv["env_vars"]
            openai_cfg = yaml.safe_load(
                (host_dir / "plugins/mindie-agent/skills/mindie-agent/agents/openai.yaml").read_text(
                    encoding="utf-8"
                )
            )
            assert openai_cfg["policy"]["allow_implicit_invocation"] is True
            svg_size = (host_dir / "plugins/mindie-agent/assets/mindie-agent-logo.svg").stat().st_size
            assert 0 < svg_size < 20 * 1024
        else:
            assert hook_files == [], f"Host {hid} must have 0 hooks.json files"

        # Both skills (resident mindie-agent + manual-only mindie-swarm) compiled per host.
        skill_files = sorted(host_dir.rglob("SKILL.md"))
        skill_names = {p.parent.name for p in skill_files}
        assert skill_names == {"mindie-agent", "mindie-swarm"}, (
            f"{hid} missing required skills: got {skill_names}"
        )
        resident_skill = next(p for p in skill_files if p.parent.name == "mindie-agent")
        skill_text = resident_skill.read_text(encoding="utf-8")
        lines = skill_text.splitlines()
        tokens = plugins_gen.estimate_tokens(skill_text)
        assert len(lines) <= 20, f"{hid} SKILL.md {len(lines)}L > 20L"
        assert tokens <= 600, f"{hid} SKILL.md {tokens} tok > 600 tok"
        assert "disable-model-invocation" not in skill_text
        assert "/generations/" not in skill_text
        assert "/runtimes/" not in skill_text
        if hid in ("cc", "dsh", "wb"):
            assert "user-invocable: false" in skill_text
        if hid == "agy":
            assert "disable-slash-command: true" in skill_text

        swarm_skill = next(p for p in skill_files if p.parent.name == "mindie-swarm")
        swarm_text = swarm_skill.read_text(encoding="utf-8")
        swarm_fm = yaml.safe_load(swarm_text.split("---\n", 2)[1])
        assert swarm_fm["name"] == "mindie-swarm"
        assert "Manual-invocation only" in swarm_fm["description"]
        if hid in ("agy", "cc", "wb", "dsh", "zcode", "omp"):
            assert swarm_fm.get("disable-model-invocation") is True, (
                f"{hid} mindie-swarm must set disable-model-invocation: true"
            )
        else:
            assert "disable-model-invocation" not in swarm_fm
        if hid == "codex":
            swarm_openai = yaml.safe_load(
                (host_dir / "plugins/mindie-agent/skills/mindie-swarm/agents/openai.yaml").read_text(
                    encoding="utf-8"
                )
            )
            assert swarm_openai["policy"]["allow_implicit_invocation"] is False

        family = ssot.hosts[hid].family
        expected_tools = [s["name"] for s in build_tool_schemas(family, surface="all")]
        assert len(expected_tools) == 11
        for tool_name in expected_tools:
            assert f"`{tool_name}`" in skill_text, f"{hid} SKILL.md missing tool `{tool_name}`"


# ---------------------------------------------------------------------------
# 3. WB Multi-Manifest Consistency, OC <1ms Pure Node mtimeMs, Kimi Loopback
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_wb_multi_manifest_consistency_single_svg_and_registry_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok, detail = hosts.verify_wb_manifest_consistency(GENERATED_ROOT / "wb")
    assert ok is True, detail
    svg_files = list((GENERATED_ROOT / "wb").rglob("*.svg"))
    assert len(svg_files) == 1 and svg_files[0].stat().st_size < 20 * 1024

    wb_home = tmp_path / "wb_home"
    wb_home.mkdir()
    monkeypatch.setenv("WORKBUDDY_HOME", str(wb_home))

    data_home = resolve_data_home()
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    wb_drv = hosts.WorkBuddyHostInstaller()
    det = wb_drv.detect()
    assert det.installed is True
    plan = wb_drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    assert plan.hooks_count == 0
    receipt = wb_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified is True
    assert wb_drv.verify_readonly(det).status == "healthy"
    marketplace = wb_home / "plugins" / "marketplaces" / hosts.WB_MARKETPLACE
    ok, detail = hosts.verify_wb_manifest_consistency(marketplace)
    assert ok, detail

    known = wb_home / "plugins" / "known_marketplaces.json"
    prior_files = {path: path.read_bytes() for path in receipt.written_paths}
    missing = tmp_path / "missing" / "mindie_shim.py"
    registry = wb_home / "plugins" / "installed_plugins.json"
    registrations = registry.read_bytes()
    reapplied = wb_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert reapplied.outcome is OutcomeState.SUCCEEDED, reapplied.message
    assert registry.read_bytes() == registrations

    invalid_plan = wb_drv.plan(det, shim_path=missing, signed_python=shim_res.signed_python)
    failed = wb_drv.apply(invalid_plan, deadline=Deadline.from_timeout(15.0))
    assert failed.outcome is OutcomeState.FAILED and failed.verified is False
    assert ("MCP shim must be" in failed.message or "missing" in failed.message) and str(missing) in failed.message
    assert known in prior_files
    assert {path: path.read_bytes() for path in prior_files} == prior_files
    assert wb_drv.verify_readonly(det).status == "healthy"

    mcp = marketplace / "plugins" / "mindie-agent" / "mcp.json"
    doc = json.loads(mcp.read_bytes())
    doc["mcpServers"]["mindie-agent"]["timeout"] = 1
    mcp.write_text(json.dumps(doc), encoding="utf-8")
    drift = wb_drv.verify_readonly(det)
    assert drift.status == "misconfigured" and "timeout=1 != 660000" in drift.details


@pytest.mark.tier1
def test_oc_pure_node_mtimems_under_1ms_and_zero_static_mcp(tmp_path: Path) -> None:
    oc_dir = GENERATED_ROOT / "oc"
    assert not (oc_dir / ".mcp.json").exists()
    index_text = (oc_dir / "index.mjs").read_text(encoding="utf-8")
    assert "__mindie_oc_sid" not in index_text
    assert "mtimeMs" in index_text
    assert "ctx.mcp.transform" in index_text

    node_bin = shutil.which("node")
    if node_bin is None:
        node_bin = shutil.which("nodejs")
    if node_bin is None:
        pytest.skip("Node.js runtime not installed on PATH")

    temp_skill = tmp_path / "SKILL.md"
    temp_skill.write_text("# v1\n", encoding="utf-8", newline="\n")
    oc_uri = (oc_dir / "index.mjs").resolve().as_uri()
    script = f"""
import {{ performance }} from "node:perf_hooks";
import {{ writeFileSync, utimesSync }} from "node:fs";
import {{ createOpenCodePlugin, readSkillCached }} from {json.dumps(oc_uri)};

const skillPath = {json.dumps(str(temp_skill))};
const plugin = createOpenCodePlugin({{ skillPath, env: {{ MINDIE_DATA_HOME: "/tmp/mindie" }}, platform: "linux" }});
const transformed = {{ existing: {{ type: "local", command: ["x"] }} }};
const editorValues = {{}};
plugin.setup({{
  mcp: {{ transform: (fn) => fn({{ set: (k, v) => {{ transformed[k] = v; }} }}) }},
  editor: {{ set: (k, v) => {{ editorValues[k] = v; }} }},
}});

// Cache warmed by setup; benchmark 200 cached reads via mtimeMs cache.
const firstSystem = editorValues["skills.mindie-agent"];
const times = [];
for (let i = 0; i < 200; i++) {{
  const t0 = performance.now();
  const out = readSkillCached(skillPath);
  times.push(performance.now() - t0);
  if (out !== "# v1\\n") throw new Error("unexpected cached content");
}}
times.sort((a, b) => a - b);
const medianMs = times[Math.floor(times.length / 2)];

// Modify file + bump mtime to confirm immediate invalidation.
writeFileSync(skillPath, "# v2\\n", "utf8");
const future = new Date(Date.now() + 5000);
utimesSync(skillPath, future, future);
const updated = readSkillCached(skillPath);

console.log(JSON.stringify({{
  apiVersion: plugin.apiVersion,
  hooksCount: plugin.hooksCount,
  serverNames: Object.keys(transformed),
  mindie: transformed["mindie-agent"],
  medianMs,
  firstSystem,
  updated,
}}));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["apiVersion"] == 2
    assert result["hooksCount"] == 0
    assert "mindie-agent" in result["serverNames"] and "existing" in result["serverNames"]
    assert result["mindie"]["type"] == "local"
    assert result["mindie"]["timeout"] == {"startup": 660_000, "catalog": 660_000, "execution": 660_000}
    assert "--host" in result["mindie"]["command"] and "oc" in result["mindie"]["command"]
    assert result["firstSystem"] == "# v1\n"
    assert result["medianMs"] < 1.0, f"OC mtimeMs cache median {result['medianMs']:.4f}ms >= 1ms"
    assert result["updated"] == "# v2\n"


@pytest.mark.tier1
def test_kimi_dynamic_loopback_probe_proxy_bypass_and_prompt_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kimi_manifest = json.loads((GENERATED_ROOT / "kimi" / "kimi.plugin.json").read_text(encoding="utf-8"))
    prompt_bytes = len(kimi_manifest["systemPrompt"].encode("utf-8"))
    assert 0 < prompt_bytes <= 467
    assert list(kimi_manifest["mcpServers"].keys()) == ["mindie-agent"]
    assert kimi_manifest["hooks"] == []

    # Poison proxy env to prove ProxyHandler({}) + bypass_proxy_loopback works!
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    # 1. Real subprocess mock `kimi web --host 127.0.0.1 --port <p>` with <=3s cleanup check.
    fake_bin = tmp_path / "kimi_bin"
    pid_file = tmp_path / "kimi_web.pid"
    mock_kimi = _host_command(
        fake_bin, "kimi",
        f"""import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
with open({str(pid_file)!r}, "w", encoding="utf-8") as fh:
    fh.write(str(os.getpid()))
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a): pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{{"ok": true}}')
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        m = body["manifest"]
        resp = {{"ok": True, "mcpCount": len(m["mcpServers"]), "hookCount": len(m["hooks"])}}
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
""",
    )
    monkeypatch.setenv("PATH", str(fake_bin))
    monkeypatch.setenv("KIMI_HOME", str(tmp_path / "kimi_home"))
    data_home = resolve_data_home()
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)

    kimi_drv = hosts.KimiHostInstaller()
    det = kimi_drv.detect()
    assert det.installed is True and det.binary_path == mock_kimi
    plan = kimi_drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    t0 = time.monotonic()
    receipt = kimi_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    elapsed_s = time.monotonic() - t0
    assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified is True
    assert elapsed_s < 5.0
    assert not (tmp_path / "kimi_home" / "installed.json").exists()
    assert kimi_drv.verify_readonly(det).status == "healthy"

    # 2. Dynamic mismatch rejection test (legacy mcpCount=3, hookCount=2 must fail!).
    class _BadCountsHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            raw = b'{"ok": true, "mcpCount": 3, "hookCount": 2}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _BadCountsHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with pytest.raises(PreconditionError) as exc_info:
            hosts.register_kimi_via_loopback(
                tmp_path,
                kimi_manifest,
                kimi_binary=None,
                deadline=Deadline.from_timeout(5.0),
                base_url=url,
            )
        assert exc_info.value.error_code == "KIMI_REGISTRATION_MISMATCH"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.tier1
def test_kimi_231_code_home_and_default_kimi_code_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kimi 2.3.1 detection supports KIMI_CODE_HOME and ~/.kimi-code/bin/kimi via pure stat()."""
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("KIMI_HOME", raising=False)

    # 1. Explicit KIMI_CODE_HOME with executable <KIMI_CODE_HOME>/bin/kimi.
    kimi_code_home = tmp_path / "kimi-code"
    kimi_code_bin = _kimi_code_binary(kimi_code_home / "bin")
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_code_home))

    drv = hosts.KimiHostInstaller()
    det_env = drv.detect()
    assert det_env.installed is True
    assert det_env.binary_path == kimi_code_bin
    assert det_env.config_dir == kimi_code_home

    # 2. Both KIMI_HOME and KIMI_CODE_HOME unset; $HOME/.kimi-code/bin/kimi exists.
    monkeypatch.delenv("KIMI_CODE_HOME", raising=False)
    home_dir = Path(os.environ["HOME"])
    default_kimi_code_home = home_dir / ".kimi-code"
    default_kimi_code_bin = _kimi_code_binary(default_kimi_code_home / "bin")

    det_default = drv.detect()
    assert det_default.installed is True
    assert det_default.binary_path == default_kimi_code_bin
    assert det_default.config_dir == default_kimi_code_home

    # Pure stat() detection must preserve <10ms median across all 8 hosts.
    drivers = hosts.get_host_installers()
    _ = {hid: item.detect() for hid, item in drivers.items()}
    samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = {hid: item.detect() for hid, item in drivers.items()}
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = sorted(samples_ms)[len(samples_ms) // 2]
    assert median_ms < 10.0, f"8-host detect median {median_ms:.2f}ms >= 10ms"


@pytest.mark.tier1
def test_kimi_231_web_loopback_passes_no_open_and_dangerous_bypass_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kimi 2.3.1 requires --no-open and --dangerous-bypass-auth (otherwise 401 Unauthorized)."""
    monkeypatch.delenv("MINDIE_KIMI_WEB_URL", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    fake_bin = tmp_path / "kimi231_bin"
    recorded_args_file = tmp_path / "kimi231_web_args.json"
    mock_kimi_231 = _host_command(
        fake_bin, "kimi",
        f"""import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
if "web" in args and ("--help" in args or "-h" in args):
    sys.stdout.write(
        "Usage: kimi web [OPTIONS]\\n\\n"
        "Options:\\n"
        "  --host TEXT               Bind host\\n"
        "  --port INTEGER            Bind port\\n"
        "  --no-open                 Do not open browser automatically\\n"
        "  --dangerous-bypass-auth   Bypass authentication on loopback\\n"
        "  --help                    Show this message and exit.\\n"
    )
    sys.exit(0)

if not args or args[0] != "web" or "--port" not in args:
    sys.exit(2)

with open({str(recorded_args_file)!r}, "w", encoding="utf-8") as fh:
    json.dump(args, fh)

port = int(args[args.index("--port") + 1])
has_no_open = "--no-open" in args
has_bypass_auth = "--dangerous-bypass-auth" in args

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{{"ok": true}}')

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        if not has_bypass_auth:
            raw = b'{{"detail": "Unauthorized"}}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if not has_no_open:
            raw = b'{{"detail": "--no-open is required"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        m = body["manifest"]
        resp = {{"ok": True, "mcpCount": len(m["mcpServers"]), "hookCount": len(m["hooks"])}}
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

HTTPServer(("127.0.0.1", port), Handler).serve_forever()
""",
    )
    monkeypatch.setenv("PATH", str(fake_bin))
    monkeypatch.setenv("KIMI_HOME", str(tmp_path / "kimi231_home"))
    data_home = resolve_data_home()
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)

    kimi_drv = hosts.KimiHostInstaller()
    det = kimi_drv.detect()
    assert det.installed is True and det.binary_path == mock_kimi_231
    plan = kimi_drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    ssot = plugins_gen.load_ssot()
    bundle = plugins_gen.compile_host_plugin("kimi", ssot=ssot, mcp_command=plan.mcp_command)
    manifest = json.loads(bundle["kimi.plugin.json"])
    reg_resp = hosts.register_kimi_via_loopback(
        tmp_path / "kimi_plugin",
        manifest,
        kimi_binary=mock_kimi_231,
        deadline=Deadline.from_timeout(15.0),
    )
    assert reg_resp.get("ok") is True
    assert recorded_args_file.is_file()
    recorded_args = json.loads(recorded_args_file.read_text(encoding="utf-8"))
    assert "--no-open" in recorded_args, f"Expected --no-open in kimi web args: {recorded_args}"
    assert "--dangerous-bypass-auth" in recorded_args, (
        f"Expected --dangerous-bypass-auth in kimi web args: {recorded_args}"
    )
    receipt = kimi_drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified is True, receipt.message
    assert kimi_drv.verify_readonly(det).status == "healthy"


# ---------------------------------------------------------------------------
# 4. End-to-End CLI Routing (`install`, `update`, `sharing`, `doctor`) & Exports
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_cli_end_to_end_install_update_sharing_and_lazy_exports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Package lazy facade exports cleanly.
    import mindie_agent.install as install_pkg

    assert install_pkg.ALL_HOST_IDS == ALL_HOST_IDS
    assert set(install_pkg.get_host_installers().keys()) == set(ALL_HOST_IDS)
    assert set(installer.load_host_installers().keys()) == set(ALL_HOST_IDS)

    # 1. `mindie-agent install --help` & `--host all --dry-run --json` (all 8 hosts, 0 writes).
    assert cli_main(["install", "--help"]) == 0
    assert "install" in capsys.readouterr().out.lower()

    data_home = resolve_data_home()
    config_home = resolve_config_home()
    assert cli_main(["install", "--host", "all", "--dry-run", "--json"]) == 0
    inst_all = json.loads(capsys.readouterr().out)
    assert inst_all["dry_run"] is True
    assert tuple(inst_all["plan"]["selected_hosts"]) == ALL_HOST_IDS
    assert inst_all["plan"]["missing_drivers"] == []
    hooks_by_host = {hp["host_id"]: hp["hooks_count"] for hp in inst_all["plan"]["host_plans"]}
    assert hooks_by_host == {hid: (1 if hid == "codex" else 0) for hid in ALL_HOST_IDS}
    assert not data_home.exists() and not config_home.exists()

    # 2. `mindie-agent update --help`, `status`, `check`, and `rollback`.
    assert cli_main(["update", "--help"]) == 0
    assert "update" in capsys.readouterr().out.lower()

    assert cli_main(["update", "status", "--json"]) == 0
    upd_status = json.loads(capsys.readouterr().out)
    assert upd_status["schema"] == "mindie-update-status/1"
    assert upd_status["loaded_version"] == "0.2.0"
    assert not data_home.exists()

    ch_file = tmp_path / "release-channel.json"
    ssot = plugins_gen.load_ssot()
    ch_file.write_text(
        json.dumps(
            {
                "schema": "mindie-release-channel/1",
                "version": "0.2.5",
                "revision": 2,
                "published_at": "2026-12-01T00:00:00Z",
                "package": {
                    "wheelhouse_url": (tmp_path / "wh.tar.gz").as_uri(),
                    "wheelhouse_sha256": "a" * 64,
                    "wheelhouse_bytes": 1024,
                    "sha256sums_url": (tmp_path / "SHA256SUMS").as_uri(),
                },
                "corpora": {
                    "repo": "Ascend/mindie-corpora",
                    "snapshot_tag": "corpora-2026.12.01",
                    "bundle_url": (tmp_path / "corpora.tar.gz").as_uri(),
                    "bundle_sha256": "b" * 64,
                    "bundle_bytes": 1024,
                },
                "host_compat": ssot.host_compat_map(),
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "update",
                "check",
                "--channel-url",
                ch_file.as_uri(),
                "--allow-file-url",
                "--force",
                "--json",
            ]
        )
        == 0
    )
    chk_out = json.loads(capsys.readouterr().out)
    assert chk_out["ok"] is True
    assert chk_out["update_available"] is True
    assert chk_out["available_version"] == "0.2.5"

    # Rollback with no pointers fails cleanly with exit 10 (PRECONDITION_DENIED).
    rc_rb = cli_main(["update", "rollback", "--json"])
    assert rc_rb == 10
    rb_out = json.loads(capsys.readouterr().out)
    assert rb_out["outcome"] == "failed"

    # 3. `mindie-agent sharing` status / set / allow-root / revoke-root / revoke / corrupt safety.
    assert cli_main(["sharing", "--help"]) == 0
    assert "sharing" in capsys.readouterr().out.lower()

    assert cli_main(["sharing", "status", "--json"]) == 0
    sh0 = json.loads(capsys.readouterr().out)
    assert sh0["state"] == "withdrawn"
    assert sh0["tier"] == "local-only"
    assert not config_home.exists()

    proj_a = tmp_path / "repo_a"
    proj_b = tmp_path / "repo_b"
    proj_a.mkdir()
    proj_b.mkdir()
    assert cli_main(["sharing", "set", "contribute-kb", "--project-root", str(proj_a), "--json"]) == 0
    sh1 = json.loads(capsys.readouterr().out)
    assert sh1["record"]["tier"] == "contribute-kb"
    assert sh1["record"]["choice_revision"] == 1
    assert os.path.normcase(str(proj_a)) in sh1["record"]["project_roots"]
    if os.name != "nt":
        assert stat.S_IMODE((config_home / "privacy.json").stat().st_mode) == 0o600

    assert cli_main(["sharing", "allow-root", str(proj_b), "--json"]) == 0
    sh2 = json.loads(capsys.readouterr().out)
    assert sh2["record"]["choice_revision"] == 2
    assert len(sh2["record"]["project_roots"]) == 2

    assert cli_main(["sharing", "revoke-root", str(proj_a), "--json"]) == 0
    sh3 = json.loads(capsys.readouterr().out)
    assert sh3["record"]["choice_revision"] == 3
    assert sh3["record"]["project_roots"] == [os.path.normcase(str(proj_b))]

    assert cli_main(["sharing", "revoke", "--json"]) == 0
    sh4 = json.loads(capsys.readouterr().out)
    assert sh4["record"]["tier"] == "local-only"
    assert sh4["record"]["choice_revision"] == 4
    assert read_consent(config_home=config_home).record.tier is ConsentTier.LOCAL_ONLY  # type: ignore[union-attr]

    # Corrupt privacy.json stays untouched during `sharing status`!
    priv_file = config_home / "privacy.json"
    priv_file.write_text("{corrupt", encoding="utf-8")
    rc_corrupt = cli_main(["sharing", "status", "--json"])
    assert rc_corrupt == 1
    corrupt_out = json.loads(capsys.readouterr().out)
    assert corrupt_out["state"] == "unavailable"
    assert priv_file.read_text(encoding="utf-8") == "{corrupt"

    # 4. `mindie-agent doctor --json` loads all 8 real HostInstallers cleanly.
    priv_file.unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    assert cli_main(["doctor", "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["ok"] is True
    assert len(doc_out["hosts"]) == len(ALL_HOST_IDS)
    assert {h["host_id"] for h in doc_out["hosts"]} == set(ALL_HOST_IDS)


@pytest.mark.tier1
def test_codex_agy_dsh_oc_drivers_apply_and_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_home = resolve_data_home()
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    monkeypatch.setenv("AGY_CONFIG_DIR", str(tmp_path / "agy_home"))
    monkeypatch.setenv("DSH_CONFIG_DIR", str(tmp_path / "dsh_home"))
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "oc_home"))

    # WindowsApps 0B stub must be filtered out by OmpHostInstaller.detect().
    win_apps = tmp_path / "WindowsApps"
    win_apps.mkdir()
    zero_stub = win_apps / "omp"
    zero_stub.write_bytes(b"")
    if os.name != "nt":
        zero_stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(win_apps))
    monkeypatch.setenv("OMP_HOME", str(tmp_path / "absent_omp_home"))
    assert hosts.OmpHostInstaller().detect().installed is False

    for hid in ("codex", "agy", "dsh", "oc"):
        drv = hosts.get_host_installer(hid)
        det = drv.detect()
        plan = drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
        assert plan.hooks_count == (1 if hid == "codex" else 0)
        receipt = drv.apply(plan, deadline=Deadline.from_timeout(10.0))
        assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified is True, (hid, receipt.message)
        det_after = drv.detect()
        assert det_after.installed is True
        assert drv.verify_readonly(det_after).status == "healthy"

    # Verify AGY wrote an absolute non-generational path and native logo.
    agy_mcp = json.loads((tmp_path / "agy_home" / "plugins" / "mindie-agent" / "mcp_config.json").read_text(encoding="utf-8"))
    agy_cmd = agy_mcp["mcpServers"]["mindie-agent"]["command"]
    assert Path(agy_cmd).is_absolute()
    agy_plugin = json.loads((tmp_path / "agy_home" / "plugins" / "mindie-agent" / "plugin.json").read_text(encoding="utf-8"))
    assert agy_plugin["logo"] == "assets/logo.svg"

    # Verify DSH cordis.patch.yml sets watch: false and index.mjs strips CLAUDE_/CODEX_.
    dsh_patch = (tmp_path / "dsh_home" / "plugins" / "mindie-agent" / "cordis.patch.yml").read_text(encoding="utf-8")
    dsh_index = (tmp_path / "dsh_home" / "plugins" / "mindie-agent" / "index.mjs").read_text(encoding="utf-8")
    assert "watch: false" in dsh_patch
    assert "CLAUDE_" in dsh_index and "CODEX_" in dsh_index
