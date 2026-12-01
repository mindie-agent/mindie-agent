# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED business-guarding tests for SSOT v2, 8-host adapters, 49L shim, and doctor."""

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.platform import PlatformKind
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import cli as install_cli
from mindie_agent.install import doctor, hosts, plugins_gen, shim

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATED_ROOT = REPO_ROOT / "plugins" / "generated"


def _make_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o755)
    return path


@pytest.mark.tier0
def test_ug02_ssot_compiled_zero_dataclass_plain_mapping_and_dry_run_under_30ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UG-02: install/_ssot_compiled.py uses plain MappingProxyType/tuple (0 dataclass import) & <30ms dry-run."""
    compiled_path = REPO_ROOT / "mindie_agent" / "install" / "_ssot_compiled.py"
    assert compiled_path.is_file(), "install/_ssot_compiled.py must be compiled from plugins/ssot.yaml v2"
    src = compiled_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(compiled_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "dataclasses" for a in node.names), "_ssot_compiled.py must not import dataclasses"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "dataclasses", "_ssot_compiled.py must not import dataclasses"
        elif isinstance(node, ast.Name):
            assert node.id != "dataclass", "_ssot_compiled.py must not use @dataclass"

    mod = importlib.import_module("mindie_agent.install._ssot_compiled")
    assert hasattr(mod, "HOST_PROFILES")
    assert len(mod.HOST_PROFILES) == 8
    ssot = plugins_gen.load_ssot()
    assert ssot.schema == "mindie-plugins-ssot/2"
    assert ssot.hosts["omp"].semver_range == ">=0.1.0,<30.0.0"

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "HOME": str(tmp_path / "home"),
        "MINDIE_DATA_HOME": str(tmp_path / "data"),
        "MINDIE_CONFIG_HOME": str(tmp_path / "cfg"),
        "OMP_HOME": str(tmp_path / "omp"),
    }
    # Measure warm/median dry-run elapsed_ms reported by install --host omp --dry-run --json
    proc = subprocess.run(
        [sys.executable, "-m", "mindie_agent", "install", "--host", "omp", "--dry-run", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert float(payload["plan"]["elapsed_ms"]) < 30.0
    assert not (tmp_path / "data").exists()


@pytest.mark.tier1
def test_rc2_mac_kimi_install_001_mcp_json_and_kimi_code_home_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC2-MAC-KIMI-INSTALL-001: Kimi registers in <KIMI_CODE_HOME>/mcp.json (0 kimi web spawn) & dry-run honors KIMI_CODE_HOME."""
    data_home = tmp_path / "data"
    kimi_code_home = tmp_path / "custom_kimi_code"
    kimi_code_home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("KIMI_CODE_HOME", str(kimi_code_home))
    monkeypatch.delenv("KIMI_HOME", raising=False)
    monkeypatch.delenv("MINDIE_KIMI_WEB_URL", raising=False)

    # Plant a mock kimi binary that FAILS if `kimi web` is ever invoked!
    kimi_bin = _make_exec(
        kimi_code_home / "bin" / "kimi",
        f"#!{sys.executable}\nimport sys; sys.stderr.write('kimi web must NOT be spawned'); sys.exit(99)\n",
    )
    monkeypatch.setenv("PATH", str(kimi_bin.parent))

    # 1. Dry-run must honor KIMI_CODE_HOME
    buf_out: list[str] = []
    orig_write = sys.stdout.write
    monkeypatch.setattr(sys.stdout, "write", lambda s: (buf_out.append(s), len(s))[1])
    rc_dry = install_cli.run_install(["--host", "kimi", "--dry-run", "--json"])
    monkeypatch.setattr(sys.stdout, "write", orig_write)
    assert rc_dry == 0
    dry = json.loads("".join(buf_out))
    kimi_plan_targets = dry["plan"]["host_plans"][0]["target_paths"]
    assert any(str(kimi_code_home) in p and p.endswith("mcp.json") for p in kimi_plan_targets), (
        f"Kimi dry-run ignored KIMI_CODE_HOME: {kimi_plan_targets}"
    )

    # 2. Real KimiHostInstaller.apply() writes <KIMI_CODE_HOME>/mcp.json + skills/mindie-agent/SKILL.md
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.KimiHostInstaller()
    det = drv.detect()
    assert det.installed is True
    assert det.config_dir == kimi_code_home
    plan = drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    receipt = drv.apply(plan, deadline=Deadline.from_timeout(10.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    mcp_json = kimi_code_home / "mcp.json"
    assert mcp_json.is_file()
    doc = json.loads(mcp_json.read_text(encoding="utf-8"))
    srv = doc["mcpServers"]["mindie-agent"]
    assert srv["toolTimeoutMs"] == 660_000
    assert "${" not in srv["command"]
    assert Path(srv["command"]).is_absolute()
    assert (kimi_code_home / "skills" / "mindie-agent" / "SKILL.md").is_file()
    assert drv.verify_readonly(det).status == "healthy"


@pytest.mark.tier1
def test_rc2_omp_install_lockfile_abs_path_and_detect_home_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC2-OMP-SHIM-ENV-EXPAND-001, RC2-MAC-OMP-INSTALL-001, RC2-MAC-OMP-DETECT-LOG-001."""
    # 1. Checked-in plugins/generated/omp/.mcp.json must NOT contain unexpanded ${MINDIE_DATA_HOME}
    gen_omp_mcp = (GENERATED_ROOT / "omp" / ".mcp.json").read_text(encoding="utf-8")
    assert "${MINDIE_DATA_HOME}" not in gen_omp_mcp

    # 2. OmpHostInstaller.apply() accepts real OMP 19.3.0 omp-plugins.lock.json (no plugins.json needed!)
    #    and writes absolute shim path (zero ${MINDIE_DATA_HOME})
    fake_home = tmp_path / "omp_test_home"
    fake_home.mkdir(exist_ok=True)
    omp_home = tmp_path / "omp_home"
    data_home = tmp_path / "data"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("OMP_HOME", str(omp_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))

    omp_bin_dir = tmp_path / "omp_bin"
    _make_exec(
        omp_bin_dir / "omp",
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args == ["--version"]:
    # Real OMP 19.3.0 writes $HOME/.omp/logs unless HOME is isolated!
    (Path(os.environ["HOME"]) / ".omp" / "logs").mkdir(parents=True, exist_ok=True)
    print("19.3.0")
    sys.exit(0)
if args[:2] == ["plugin", "link"]:
    oh = Path(os.environ["OMP_HOME"])
    pdir = oh / "plugins"
    pdir.mkdir(parents=True, exist_ok=True)
    target = Path(args[2] if len(args) > 2 else os.getcwd()).resolve()
    nm = pdir / "node_modules" / "@mindie-agent" / "omp-plugin"
    nm.parent.mkdir(parents=True, exist_ok=True)
    if nm.exists() or nm.is_symlink():
        nm.unlink()
    nm.symlink_to(target)
    (pdir / "omp-plugins.lock.json").write_text(
        json.dumps({{"plugins": {{"@mindie-agent/omp-plugin": {{"source": str(target)}}}}}}),
        encoding="utf-8",
    )
    (pdir / "package.json").write_text(
        json.dumps({{"dependencies": {{"@mindie-agent/omp-plugin": f"file:{{target}}"}}}}),
        encoding="utf-8",
    )
    sys.exit(0)
sys.exit(2)
""",
    )
    monkeypatch.setenv("PATH", str(omp_bin_dir))
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    drv = hosts.OmpHostInstaller()
    det = drv.detect()
    assert not (fake_home / ".omp" / "logs").exists(), (
        "OmpHostInstaller.detect() must isolate HOME and never pollute $HOME/.omp/logs"
    )
    plan = drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    receipt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.message
    installed_mcp = (data_home / "plugins" / "omp" / ".mcp.json").read_text(encoding="utf-8")
    assert "${MINDIE_DATA_HOME}" not in installed_mcp
    assert str(shim_res.shim_path) in installed_mcp
    assert drv.verify_readonly(det).status == "healthy"


@pytest.mark.tier0
def test_ma_p0_02_check_command_health_rejects_placeholders_and_win32_bare_py() -> None:
    """MA-P0-02 / REQ-013: _check_command_health fails on ${...} placeholders AND Win32 bare .py."""
    st1, msg1 = hosts._check_command_health(
        "${MINDIE_DATA_HOME}/current/mindie_shim.py",
        ["mcp", "serve", "--host", "omp"],
        host_id="omp",
    )
    assert st1 == "misconfigured", f"Unexpanded placeholder must fail health check, got {st1}: {msg1}"

    st2, msg2 = hosts._check_command_health(
        "C:\\Users\\dev\\AppData\\Local\\mindie-agent\\current\\mindie_shim.py",
        ["mcp", "serve", "--host", "dsh"],
        host_id="dsh",
        platform_kind=PlatformKind.WIN32,
    )
    assert st2 == "misconfigured", f"Win32 bare .py command must fail health check, got {st2}: {msg2}"


@pytest.mark.tier1
@pytest.mark.parametrize("marker", ['null', '{"pkg":"../../outside.py"}'])
def test_shim_49_lines_synced_close_fds_and_ready_self_heal_fallback(tmp_path: Path, marker: str) -> None:
    """DFX §3.4 & RC2-WIN11-SHIM-CNW-STDIN-005: 49L synced shim, close_fds=False, .ready self-heal."""
    shim_src = shim.render_shim_source()
    lines = shim_src.splitlines()
    assert len(lines) == 49, f"Shim must be strictly 49L (<50L), got {len(lines)}L"
    assert "close_fds=False" in shim_src
    assert "fileno" in shim_src
    assert ".ready" in shim_src
    assert "MINDIE_SHIM_FALLBACK_FROM" in shim_src
    assert "MINDIE_SHIM_ACTIVE_SLOT" in shim_src

    # Must match scripts/install.py::_SHIM_TEMPLATE byte-for-byte
    inst_src = (REPO_ROOT / "scripts" / "install.py").read_text(encoding="utf-8")
    tree = ast.parse(inst_src)
    script_shim = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_SHIM_TEMPLATE":
            script_shim = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_SHIM_TEMPLATE":
                    script_shim = ast.literal_eval(node.value)
    assert script_shim == shim_src, "scripts/install.py::_SHIM_TEMPLATE drifted from install/shim.py"

    # Real runtime self-heal: current has corrupt .ready (path traversal / bad JSON) -> falls back to previous!
    data_home = tmp_path / "data"
    rt = data_home / "runtime"
    bad_slot = rt / "runtimes" / "slot-bad"
    good_slot = rt / "runtimes" / "slot-good"
    (bad_slot / ".venv" / "bin").mkdir(parents=True)
    (good_slot / ".venv" / "bin").mkdir(parents=True)
    (bad_slot / ".ready").write_text(marker, encoding="utf-8")
    _make_exec(bad_slot / ".venv" / "bin" / "python", f"#!{sys.executable}\nimport sys; sys.exit(99)\n")

    good_pkg = good_slot / ".venv" / "lib" / "mindie_agent" / "__init__.py"
    good_pkg.parent.mkdir(parents=True)
    good_pkg.write_text("", encoding="utf-8")
    (good_slot / ".ready").write_text(json.dumps({"pkg": ".venv/lib/mindie_agent/__init__.py"}), encoding="utf-8")
    _make_exec(
        good_slot / ".venv" / "bin" / "python",
        f"#!{sys.executable}\nimport json, os, sys; print(json.dumps({{'fb': os.environ.get('MINDIE_SHIM_FALLBACK_FROM'), 'active': os.environ.get('MINDIE_SHIM_ACTIVE_SLOT')}}))\n",
    )
    (rt / "pointers.json").write_text(
        json.dumps({"schema": "mindie-runtime-pointers/1", "current": "slot-bad", "previous": "slot-good"}),
        encoding="utf-8",
    )
    from mindie_agent.install.updater import probe_slot_interpreter

    rejected = probe_slot_interpreter(bad_slot)
    assert not rejected.ok and "ready_marker" in rejected.details
    shim_res = shim.write_shim_and_wrapper(data_home=data_home)
    proc = subprocess.run(
        [sys.executable, str(shim_res.shim_path), "--version"],
        env={**os.environ, "MINDIE_DATA_HOME": str(data_home)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out_obj = json.loads(proc.stdout.strip())
    assert out_obj == {"fb": "slot-bad", "active": "slot-good"}
    err_obj = json.loads(proc.stderr.strip().splitlines()[0])
    assert err_obj["schema"] == "mindie-startup-error/1"
    assert err_obj["degraded"] is True
    assert err_obj["fallback_slot"] == "slot-good"


@pytest.mark.tier0
def test_rc2_wsl2_fast_which_skips_mnt_before_stat(monkeypatch: pytest.MonkeyPatch) -> None:
    """The native preview driver skips WSL-mounted Windows PATH entries before searching."""
    searched: list[str] = []

    def which_native(path: str) -> None:
        searched.append(path)

    monkeypatch.setenv("PATH", os.pathsep.join(("/mnt/c/Windows", "/mnt/d/Tools", "/usr/bin")))
    monkeypatch.setattr(hosts, "which_native", which_native)
    driver = hosts.CodexHostInstaller(platform_kind=PlatformKind.WSL2)
    assert driver.detect().binary_path is None
    assert searched == [str(Path("/usr/bin") / name) for name in driver._binary_names]


@pytest.mark.tier1
def test_doctor_rt09_3_db_paths_perf019_parallel_ssh_req024_and_network_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Doctor checks 3 exact RT-09 DB paths, parallel build_ssh_argv SSH, diag/offload readiness, and --network."""
    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"
    diag_root = tmp_path / "diag"
    exp_db = tmp_path / "custom_exp" / "ledger.sqlite3"
    kb_db = data_home / "kb" / "kb-state.sqlite3"
    rep_db = diag_root / "state" / "reporter.sqlite3"
    for p in (kb_db, rep_db, exp_db):
        conn = open_database(p, policy=SqlitePolicy())
        assert conn.execute("PRAGMA journal_mode;").fetchone() == ("wal",)
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.close()

    monkeypatch.setenv("MINDIE_EXP_LEDGER", str(exp_db))
    monkeypatch.setenv("MINDIE_SHIM_FALLBACK_FROM", "slot-broken-1")
    monkeypatch.setenv("MINDIE_OFFLINE", "1")

    # Configure 5 machines with identity_file -> test parallel SSH & build_ssh_argv!
    key_file = cfg_home / "ssh" / "id_test"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text("dummy-key\n", encoding="utf-8")
    machines = {
        f"m{i}": {"ssh_host": f"192.0.2.{i}", "ssh_user": "ascend", "ssh_port": 2222, "identity_file": str(key_file)}
        for i in range(1, 6)
    }
    (cfg_home / "machines.json").write_text(
        json.dumps({"schema_version": "mindie-machines/2", "machines": machines}), encoding="utf-8",
    )

    seen_argvs: list[tuple[str, ...]] = []
    seen_lock = __import__("threading").Lock()
    in_flight = 0
    max_in_flight = 0
    probe_starts: list[float] = []
    probe_ends: list[float] = []

    def _fake_run_owned(spec: Any) -> Any:
        nonlocal in_flight, max_in_flight
        from mindie_agent.core.process import ProcessOutcome

        with seen_lock:
            seen_argvs.append(tuple(spec.argv))
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            probe_starts.append(time.perf_counter())
        try:
            time.sleep(0.25)
        finally:
            with seen_lock:
                probe_ends.append(time.perf_counter())
                in_flight -= 1
        return ProcessOutcome(
            outcome=OutcomeState.SUCCEEDED,
            exit_code=0,
            stdout=b"",
            stderr=b"",
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=False,
            elapsed_ms=250.0,
        )

    monkeypatch.setattr(doctor, "run_owned", _fake_run_owned)
    monkeypatch.setattr(doctor, "discover_ssh_binary", lambda: "ssh")
    report = doctor.run_doctor_checks(
        remote=True,
        network=True,
        data_home=data_home,
        config_home=cfg_home,
        diagnostics_root=diag_root,
        host_installers={},
    )
    assert len(seen_argvs) == 5
    ssh_wall_s = max(probe_ends) - min(probe_starts)
    assert max_in_flight >= 2, f"5 remote SSH probes ran serially (max_in_flight={max_in_flight})"
    assert ssh_wall_s < 1.1, f"5 remote SSH probes ran serially ({ssh_wall_s:.2f}s >= 1.1s)"
    for argv in seen_argvs:
        assert "-i" in argv and str(key_file) in argv, f"doctor SSH omitted identity_file: {argv}"

    by_name = {c.name: c for c in report.checks}
    assert "kb=ok" in by_name["sqlite"].details
    assert "diagnostics=ok" in by_name["sqlite"].details
    assert "exp=ok" in by_name["sqlite"].details
    assert "diagnostics" in by_name, "REQ-024: doctor must compose run_diag_status()"
    assert "offload_readiness" in by_name, "REQ-024: doctor must compose collect_doctor_readiness()"
    assert "network" in by_name, "doctor --network must emit enterprise network check"
    assert "shim_fallback" in by_name and by_name["shim_fallback"].status == "warn"


@pytest.mark.tier0
def test_skill_template_budget_and_plugins_generated_zero_drift() -> None:
    """SKILL.md.tmpl <= 20L / <= 600 tok and zero plugins/generated/** drift."""
    tmpl = (REPO_ROOT / "plugins" / "templates" / "SKILL.md.tmpl").read_text(encoding="utf-8")
    assert len(tmpl.splitlines()) <= 20
    assert plugins_gen.estimate_tokens(tmpl) <= 600
    assert "--schema" in tmpl, "Usability §3.3 golden escape hatch must mention --schema"
    report = plugins_gen.compile_all_plugins(GENERATED_ROOT, check_only=True)
    assert report.ok is True, f"Drifted: {report.drifted_files} Extra: {report.extra_files}"
