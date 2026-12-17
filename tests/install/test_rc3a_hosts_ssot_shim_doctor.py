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
import shutil
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.platform import PlatformKind
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.install import cli as install_cli
from mindie_agent.install import doctor, hosts, plugins_gen, shim
from mindie_agent.install.api import ALL_HOST_IDS

from .test_install_and_updater import _host_command

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATED_ROOT = REPO_ROOT / "plugins" / "generated"


def _make_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o755)
    return path


@pytest.mark.tier0
@pytest.mark.parametrize("dry_flag", ["--dry", "--dry-run"])
def test_ug02_ssot_compiled_zero_dataclass_plain_mapping_and_dry_run_under_30ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dry_flag: str,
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
    assert len(mod.HOST_PROFILES) == len(ALL_HOST_IDS)
    ssot = plugins_gen.load_ssot()
    assert ssot.schema == "mindie-plugins-ssot/2"
    assert ssot.hosts["omp"].semver_range == ">=0.1.0,<30.0.0"

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": str(tmp_path / "bin"),
        "HOME": str(tmp_path / "home"),
        "MINDIE_DATA_HOME": str(tmp_path / "data"),
        "MINDIE_CONFIG_HOME": str(tmp_path / "cfg"),
        "MINDIE_DIAGNOSTICS_ROOT": str(tmp_path / "diag"),
        "OMP_HOME": str(tmp_path / "omp"),
    }
    # Check the plan's own elapsed time with host discovery isolated from the machine's PATH.
    before = sorted(tmp_path.rglob("*"))
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "mindie_agent", "install", "--host", "omp", dry_flag, "--non-interactive", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert sorted(tmp_path.rglob("*")) == before
    assert float(payload["plan"]["elapsed_ms"]) < 30.0
    assert not (tmp_path / "data").exists()


@pytest.mark.tier1
def test_rc2_mac_kimi_install_001_mcp_json_and_kimi_code_home_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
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

    # Record any attempt to launch Kimi during local registration.
    launched = tmp_path / "kimi-launched"
    kimi_bin = _make_exec(
        tmp_path / "bin" / "kimi",
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(launched)!r}).touch()\nraise SystemExit(99)\n",
    )
    monkeypatch.setenv("PATH", str(kimi_bin.parent))

    # 1. Dry-run must honor KIMI_CODE_HOME
    assert install_cli.run_install(["--host", "kimi", "--dry-run", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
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
    assert not launched.exists()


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
    _host_command(
        omp_bin_dir, "omp",
        """import json, os, sys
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
    nm.symlink_to(target, target_is_directory=True)
    (pdir / "omp-plugins.lock.json").write_text(
        json.dumps({"plugins": {
            "@mindie-agent/omp-plugin": {"version": "0.2.0", "enabledFeatures": None, "enabled": True}
        }}),
        encoding="utf-8",
    )
    (pdir / "package.json").write_text(
        json.dumps({"dependencies": {"@mindie-agent/omp-plugin": f"file:{target}"}}),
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
    assert str(shim_res.shim_path) in json.loads(installed_mcp)["mcpServers"]["mindie-agent"]["args"]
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
    for slot in (bad_slot, good_slot):
        venv.create(slot / ".venv", with_pip=False)
    (bad_slot / ".ready").write_text(marker, encoding="utf-8")

    prefix = str(good_slot / ".venv")
    site_packages = Path(sysconfig.get_path("purelib", scheme="venv", vars={"base": prefix}))
    good_pkg = site_packages / "mindie_agent" / "__init__.py"
    good_pkg.parent.mkdir()
    good_pkg.write_text("", encoding="utf-8")
    (good_slot / ".ready").write_text(
        json.dumps({"pkg": good_pkg.relative_to(good_slot).as_posix()}), encoding="utf-8",
    )
    good_pkg.with_name("__main__.py").write_text(
        "import json, os\n"
        "print(json.dumps({'fb': os.environ['MINDIE_SHIM_FALLBACK_FROM'], "
        "'active': os.environ['MINDIE_SHIM_ACTIVE_SLOT']}))\n",
        encoding="utf-8",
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
@pytest.mark.skipif(sys.platform == "win32" or not Path("/mnt").is_dir(), reason="Requires a POSIX /mnt path")
def test_rc2_wsl2_host_discovery_skips_mnt_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mounted_codex = _make_exec(tmp_path / "windows" / "codex", "#!/bin/sh\nexit 0\n")
    native_codex = _make_exec(tmp_path / "bin" / "codex", "#!/bin/sh\nexit 0\n")
    # The alias starts with /mnt/ and resolves to a usable executable without creating files there.
    mounted_dir = "/mnt/.." + str(mounted_codex.parent.resolve())
    assert (Path(mounted_dir) / "codex").samefile(mounted_codex)
    monkeypatch.setenv("PATH", os.pathsep.join((mounted_dir, str(native_codex.parent))))
    assert hosts.CodexHostInstaller(platform_kind=PlatformKind.WSL2).detect().binary_path == native_codex


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="Requires a POSIX SSH script on PATH")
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

    probes = tmp_path / "probes"
    probes.mkdir()
    ssh = _make_exec(
        tmp_path / "bin" / "ssh",
        f"""#!{sys.executable}
import json
import os
import sys
import time
from pathlib import Path

probes = Path({str(probes)!r})
args_file = probes / f"{{os.getpid()}}.json"
pending = args_file.with_suffix(".tmp")
pending.write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
pending.replace(args_file)

# Every probe must start before any probe returns.
deadline = time.monotonic() + 3
while len(list(probes.glob("*.json"))) < {len(machines)}:
    if time.monotonic() >= deadline:
        raise SystemExit(1)
    time.sleep(0.01)
""",
    )
    monkeypatch.setenv("PATH", str(ssh.parent))
    report = doctor.run_doctor_checks(
        remote=True,
        network=True,
        data_home=data_home,
        config_home=cfg_home,
        diagnostics_root=diag_root,
        host_installers={},
    )
    calls = [json.loads(path.read_text(encoding="utf-8")) for path in probes.glob("*.json")]
    assert len(calls) == len(machines)
    for argv in calls:
        assert argv[argv.index("-i") + 1] == str(key_file)
        assert argv[argv.index("-l") + 1] == "ascend"
        assert argv[argv.index("-p") + 1] == "2222"
        assert argv[-1] == "true"
    assert {argv[-2] for argv in calls} == {f"192.0.2.{i}" for i in range(1, 6)}

    by_name = {c.name: c for c in report.checks}
    assert by_name["ssh_executable"].status == "ok"
    assert by_name["remote"].status == "ok"
    assert "authenticated SSH=5/5" in by_name["remote"].details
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


@pytest.mark.tier1
@pytest.mark.skipif(shutil.which("cc") is None, reason="The C11 accelerator needs a C compiler.")
@pytest.mark.skipif(os.name == "nt", reason="Requires a POSIX gh script on PATH")
def test_global_doctor_reports_native_backend_and_optional_gh(tmp_path, monkeypatch, capsys) -> None:
    from mindie_agent.diagnostics import bundle_doctor
    from mindie_agent.sim.prediction.runtime import accel_build

    launched = tmp_path / "gh-launched"
    gh = _make_exec(
        tmp_path / "bin" / "gh",
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(launched)!r}).touch()\nraise SystemExit(99)\n",
    )
    monkeypatch.setenv("PATH", str(gh.parent), prepend=os.pathsep)
    monkeypatch.setenv("GH_CONFIG_DIR", str(tmp_path / "gh-config"))
    assert bundle_doctor._probe_gh_cli_readonly() == (True, False, "gh_unauthenticated")
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path / "accel-cache"))
    status = accel_build.build_accel()
    assert status["library_ready"], status
    assert accel_build.build_accel(check_only=True)["backend"] == "c_native"

    assert doctor.run_doctor(["--json"]) == ExitCode.OK
    report = json.loads(capsys.readouterr().out)
    by_name = {item["name"]: item for item in report["checks"]}
    readiness = by_name["offload_readiness"]
    assert readiness["execution_backend"] == "c11"
    assert type(readiness["offload_recommended"]) is bool
    assert readiness["severity"] == readiness["status"]
    assert by_name["gh"]["details"] == "optional_unconfigured"
    assert not (tmp_path / "gh-config").exists()
    assert not launched.exists()


@pytest.mark.tier1
def test_bug39_doctor_corrupt_pointers_emits_full_doctor_report_and_zero_writes(
    tmp_path: Path,
) -> None:
    """BUG-39: corrupt runtime/pointers.json emits full mindie-doctor-report/1 with all checks (zero abort/writes)."""
    from mindie_agent.core.api import ProcessSpec, run_owned
    from mindie_agent.diagnostics.bundle_doctor import run_diag_status

    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"
    cache_home = tmp_path / "cache"
    diag_root = tmp_path / "diag"
    ptrs_path = data_home / "runtime" / "pointers.json"
    ptrs_path.parent.mkdir(parents=True)
    ptrs_path.write_text("{corrupt", encoding="utf-8")
    before_files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    # 1. Library API: run_doctor_checks emits complete DoctorReport without crashing.
    report = doctor.run_doctor_checks(
        data_home=data_home,
        config_home=cfg_home,
        cache_home=cache_home,
        diagnostics_root=diag_root,
        host_installers={},
    )
    assert report.schema == "mindie-doctor-report/1"
    assert report.ok is False
    assert report.exit_code == ExitCode.RUNTIME_ERROR
    by_name = {item.name: item for item in report.checks}
    for expected in (
        "version",
        "drvfs",
        "pointers",
        "shim",
        "sqlite",
        "kb_corpora",
        "kb_local",
        "privacy",
        "update_cache",
        "diagnostics",
        "offload_readiness",
        "hosts",
    ):
        assert expected in by_name, f"BUG-39 regression: missing check {expected!r} in doctor report"
    assert by_name["version"].status == "fail"
    assert by_name["version"].error_code == "STATE_CORRUPT"
    assert by_name["pointers"].status == "fail"
    assert by_name["pointers"].error_code == "CONFIG_CORRUPT"
    assert "diagnostics_status_unavailable" not in by_name["diagnostics"].details

    # 2. Companion diagnostics status API also survives corrupt pointers.json cleanly.
    diag_rep = run_diag_status(config_home=cfg_home, data_home=data_home, diagnostics_root=diag_root)
    assert diag_rep.overall_status == "degraded"
    assert any(c.check_id == "runtime_version_and_hosts" and c.status == "degraded" for c in diag_rep.checks)

    # 3. Live CLI subprocess: `mindie doctor --json` emits valid mindie-doctor-report/1 (never raw mindie.result/1).
    proc = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent", "doctor", "--json"),
            deadline=Deadline.from_timeout(15.0),
            cwd=REPO_ROOT,
            env_overrides=(
                ("PYTHONPATH", str(REPO_ROOT)),
                ("HOME", str(tmp_path)),
                ("MINDIE_DATA_HOME", str(data_home)),
                ("MINDIE_CONFIG_HOME", str(cfg_home)),
                ("MINDIE_CACHE_HOME", str(cache_home)),
                ("MINDIE_DIAGNOSTICS_ROOT", str(diag_root)),
                ("MINDIE_OFFLINE", "1"),
            ),
        )
    )
    assert proc.exit_code == int(ExitCode.RUNTIME_ERROR), proc.stderr.decode("utf-8", errors="replace")
    payload = json.loads(proc.stdout.decode("utf-8"))
    assert payload["schema"] == "mindie-doctor-report/1"
    assert payload["ok"] is False
    cli_checks = {item["name"]: item for item in payload["checks"]}
    assert cli_checks["version"]["status"] == "fail"
    assert cli_checks["version"]["error_code"] == "STATE_CORRUPT"
    assert cli_checks["pointers"]["status"] == "fail"
    assert cli_checks["pointers"]["error_code"] == "CONFIG_CORRUPT"
    assert len(cli_checks) >= 12
    # Zero side-effect invariant preserved even under corrupt pointers.json.
    after_files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert after_files == before_files


@pytest.mark.tier1
def test_bug42_symlinked_data_home_passes_apply_and_verify_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-42: symlinked MINDIE_DATA_HOME (e.g. /tmp -> /private/tmp) must stay healthy after apply()."""
    if os.name == "nt":
        pytest.skip("POSIX directory symlink test")
    real_data = tmp_path / "real_root" / "data"
    real_data.mkdir(parents=True)
    link_data = tmp_path / "symlink_data"
    link_data.symlink_to(real_data)

    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    agy_home = tmp_path / "agy_home"
    agy_home.mkdir()
    monkeypatch.setenv("MINDIE_DATA_HOME", str(link_data))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(agy_home))

    # 1. write_shim_and_wrapper returns canonical resolved shim_path matching launcher.json.
    shim_res = shim.write_shim_and_wrapper(data_home=link_data)
    assert shim_res.shim_path == shim.shim_path_for(real_data.resolve())

    # 2. Clean apply() -> verify_readonly() is healthy using returned shim_path.
    codex_drv = hosts.CodexHostInstaller()
    codex_det = codex_drv.detect()
    codex_plan = codex_drv.plan(codex_det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    codex_rcpt = codex_drv.apply(codex_plan, deadline=Deadline.from_timeout(15.0))
    assert codex_rcpt.outcome is OutcomeState.SUCCEEDED and codex_rcpt.verified is True
    assert codex_drv.verify_readonly(codex_det).status == "healthy"

    # 3. Even an unresolved symlink shim_path in an existing host config verifies healthy.
    unresolved_shim = shim.shim_path_for(link_data)
    assert str(unresolved_shim) != str(shim_res.shim_path)
    agy_drv = hosts.AntigravityHostInstaller()
    agy_det = agy_drv.detect()
    agy_plan = agy_drv.plan(agy_det, shim_path=unresolved_shim, signed_python=shim_res.signed_python)
    agy_rcpt = agy_drv.apply(agy_plan, deadline=Deadline.from_timeout(15.0))
    assert agy_rcpt.outcome is OutcomeState.SUCCEEDED and agy_rcpt.verified is True
    assert agy_drv.verify_readonly(agy_det).status == "healthy"

    # 4. Security invariant preserved: replacing mindie_shim.py itself with a symlink MUST fail verify_readonly.
    real_shim = shim_res.shim_path
    decoy = tmp_path / "decoy_shim.py"
    decoy.write_text(real_shim.read_text(encoding="utf-8"), encoding="utf-8")
    real_shim.unlink()
    real_shim.symlink_to(decoy)
    bad_health = agy_drv.verify_readonly(agy_det)
    assert bad_health.status == "misconfigured"
    assert "missing or redirected" in bad_health.details


@pytest.mark.tier1
def test_bug55_codex_and_dsh_utf8_bom_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex config.toml and DSH cordis.patch.yml with UTF-8 BOM must apply, verify, and uninstall cleanly."""
    import tomllib

    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir(parents=True)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_dir))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_dir))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    toml_path = codex_home / "config.toml"
    toml_path.write_bytes(b'\xef\xbb\xbfmodel = "o3"\r\n[profiles.dev]\r\napproval_policy = "never"\r\n')

    # Direct helper call with leading U+FEFF must strip BOM and produce valid TOML.
    merged_direct = hosts._merge_codex_config_toml(
        '\ufeffmodel = "o3"\n',
        {"command": "python3", "args": ["-m", "mindie_agent", "mcp", "serve"]},
    )
    assert tomllib.loads(merged_direct)["model"] == "o3"

    # Full Codex apply() -> verify_readonly() -> re-BOM verify_readonly() -> uninstall().
    shim_res = shim.write_shim_and_wrapper(data_home=data_dir)
    drv = hosts.CodexHostInstaller()
    det = drv.detect()
    plan = drv.plan(det, shim_path=shim_res.shim_path, signed_python=shim_res.signed_python)
    rcpt = drv.apply(plan, deadline=Deadline.from_timeout(15.0))
    assert rcpt.outcome is OutcomeState.SUCCEEDED and rcpt.verified is True, rcpt
    assert drv.verify_readonly(det).status == "healthy"
    assert tomllib.loads(toml_path.read_text(encoding="utf-8"))["model"] == "o3"

    # Simulate user re-saving config.toml in Windows Notepad/PowerShell with UTF-8 BOM.
    toml_path.write_bytes(b"\xef\xbb\xbf" + toml_path.read_bytes())
    assert drv.verify_readonly(det).status == "healthy"
    un_rcpt = drv.uninstall(det)
    assert un_rcpt.outcome is OutcomeState.SUCCEEDED, un_rcpt
    after_doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert after_doc["model"] == "o3"
    assert "mcp_servers" not in after_doc

    # Direct DSH profile patch helper also tolerates UTF-8 BOM.
    dsh_merged = hosts._merge_dsh_profile_patch(
        "\ufeff- op: add\n  path: /user\n  value: keep\n",
        "- op: add\n  path: /mcp/mindie\n  value: ok\n",
    )
    assert "keep" in dsh_merged and "mindie" in dsh_merged


@pytest.mark.tier0
def test_doctor_verifies_registered_host_under_tight_budget(tmp_path, monkeypatch):
    data_home = tmp_path / "data"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    launcher = shim.write_shim_and_wrapper(data_home=data_home)
    driver = hosts.CodexHostInstaller()
    plan = driver.plan(driver.detect(), shim_path=launcher.shim_path, signed_python=launcher.signed_python)
    receipt = driver.apply(plan, deadline=Deadline.from_timeout(5.0))
    assert receipt.verified, receipt

    report = doctor.run_doctor_checks(
        data_home=data_home,
        config_home=tmp_path / "cfg",
        cache_home=tmp_path / "cache",
        diagnostics_root=tmp_path / "diag",
        timeout_s=5.0,
    )
    assert report.ok is True, report
    check_names = [c.name for c in report.checks]
    assert check_names.index("offload_readiness") < check_names.index("gh") < check_names.index("hosts")
    by_host = {item.host_id: item for item in report.hosts}
    assert set(by_host) == set(plugins_gen.load_ssot().hosts)
    assert by_host["codex"].status == "healthy"
    assert all(h.status != "misconfigured" for h in report.hosts), report.hosts


@pytest.mark.tier0
def test_doctor_windows_runtime_check_and_drvfs_config_cache_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows runtime check (SAC/LongPaths/UTF-8) and extended DrvFS config/cache checks perform 0 disk writes."""
    from mindie_agent.core.platform import PlatformKind

    empty_root = tmp_path / "untouched_win"
    data_home = empty_root / "data"
    cfg_home = empty_root / "cfg"
    cache_home = empty_root / "cache"
    diag_root = empty_root / "diag"

    win_item = doctor._check_windows_runtime(data_home, PlatformKind.WIN32)
    assert win_item is not None
    assert win_item.name == "windows_runtime"
    assert "smart_app_control=" in win_item.details
    assert "long_paths=" in win_item.details
    assert "stdio=" in win_item.details
    assert doctor._check_windows_runtime(data_home, PlatformKind.LINUX) is None

    report = doctor.run_doctor_checks(
        data_home=data_home,
        config_home=cfg_home,
        cache_home=cache_home,
        diagnostics_root=diag_root,
        host_installers={},
        platform_kind=PlatformKind.WIN32,
    )
    by_name = {c.name: c for c in report.checks}
    assert "windows_runtime" in by_name
    assert by_name["windows_runtime"].status == win_item.status
    assert not empty_root.exists()

    # Extended DrvFS check catches config_home or cache_home residing on DrvFS using real mountinfo parsing.
    if sys.platform.startswith("linux"):
        mountinfo = tmp_path / "mountinfo"
        mountinfo.write_text(
            "40 31 0:32 / / rw - ext4 /dev/root rw\n"
            "41 40 0:33 / /mnt/c rw - 9p C: rw\n",
            encoding="utf-8",
        )
        with monkeypatch.context() as wsl_env:
            wsl_env.setenv("WSL_DISTRO_NAME", "MindIE-Test")
            drvfs_cfg = doctor._check_drvfs(
                Path("/home/user/.local/share/mindie"),
                Path("/home/user/.local/share/mindie/diag"),
                config_home=Path("/mnt/c/Users/demo/.mindie"),
                cache_home=Path("/home/user/.cache/mindie"),
                mountinfo_path=mountinfo,
            )
            assert drvfs_cfg.status == "fail"
            assert drvfs_cfg.error_code == "DRVFS_UNSUPPORTED"
            assert "MINDIE_CONFIG_HOME=" in drvfs_cfg.details
