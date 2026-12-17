# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Win11 console-popup closure, Gate-3 centralization, and cross-OS hardening tests."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core import io as core_io
from mindie_agent.core import process
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.profiler.capture import (
    collect,
    collector_evidence,
    framework_capture,
    native_capture,
    native_capture_shm,
)
from mindie_agent.profiler.capture.cann_abi import Cann9Installation
from mindie_agent.profiler.sources import _host_exec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OWNED_PROFILER_MODULES: tuple[str, ...] = (
    'mindie_agent/profiler/bench/env_fingerprint.py',
    'mindie_agent/profiler/capture/native_capture.py',
    'mindie_agent/profiler/capture/collect.py',
    'mindie_agent/profiler/capture/collector_evidence.py',
    'mindie_agent/profiler/capture/framework_capture.py',
    'mindie_agent/profiler/cli/advisor.py',
)


def _load_script_module(rel_path: str, module_name: str) -> Any:
    script_path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export_install(tmp_path: Path) -> Cann9Installation:
    cann_root = tmp_path / "cann"
    arch_dir = cann_root / "aarch64-linux"
    return Cann9Installation(
        cann_root=cann_root,
        arch_dir=arch_dir,
        arch="aarch64",
        version="9.0.0",
        major_version=9,
        minor_version=0,
        innerversion="V100R001C25SPC001",
        acl_include_dir=arch_dir / "include",
        mspti_include_dir=arch_dir / "include",
        libascendcl_so=arch_dir / "lib64" / "libascendcl.so",
        libmsprofiler_so=arch_dir / "lib64" / "libmsprofiler.so",
        libmspti_so=arch_dir / "lib64" / "libmspti.so",
        msprof_bin=arch_dir / "bin" / "msprof",
    )


def _function_ast(module: Any, name: str) -> ast.FunctionDef:
    path = Path(module.__file__)
    return next(
        node for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _python(script: str, *args: str, cwd: Path = _REPO_ROOT) -> dict[str, Any]:
    outcome = run_owned(ProcessSpec(
        argv=(sys.executable, "-S", "-B", "-c", script, *args),
        cwd=cwd,
        env_unset=("PYTHONPATH",),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert not outcome.timed_out
    assert outcome.exit_code == 0, outcome.stderr.decode(errors="replace")
    return json.loads(outcome.stdout)


def test_windows_process_flag_wiring() -> None:
    assert _host_exec.CREATE_NO_WINDOW == 0x08000000
    assert process._WIN_CREATE_NO_WINDOW == _host_exec.CREATE_NO_WINDOW
    expected = {"creationflags": _host_exec.CREATE_NO_WINDOW} if os.name == "nt" else {}
    assert _host_exec.no_window_kwargs() == expected
    merge = _function_ast(_host_exec, "_with_windows_creationflags")
    assert any(
        isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr)
        and ast.unparse(node.value) == "CREATE_NEW_PROCESS_GROUP"
        for node in ast.walk(merge)
    )
    for entry in ("run_subprocess", "popen_subprocess"):
        assert any(
            isinstance(node, ast.keyword) and node.arg is None
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_with_windows_creationflags"
            for node in ast.walk(_function_ast(_host_exec, entry))
        )
    for entry in ("_spawn_owned_win32", "_run_owned_win32"):
        tree = _function_ast(process, entry)
        calls = {ast.unparse(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
        create = next(call for name, call in calls.items() if name.endswith(".CreateProcessW"))
        assert any(isinstance(arg, ast.Name) and arg.id == "flags" for arg in create.args)
        assert any(
            isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "flags"
            and {"_WIN_CREATE_NO_WINDOW", "_WIN_CREATE_SUSPENDED"} <= {
                name.id for name in ast.walk(node.value) if isinstance(name, ast.Name)
            }
            for node in ast.walk(tree)
        )
        resume = next(call for name, call in calls.items() if name.endswith(".ResumeThread"))
        assert create.lineno < calls["_win32_assign_job"].lineno < resume.lineno
    job = _function_ast(process, "_win32_assign_job")
    assert any(
        isinstance(node, ast.Call) and ast.unparse(node.func) == "kernel32.AssignProcessToJobObject"
        for node in ast.walk(job)
    )


@pytest.mark.skipif(os.name == "nt", reason="Export fixture uses a POSIX executable")
def test_native_capture_routes_all_subprocesses_through_core_process(tmp_path: Path) -> None:
    # A real exporter command writes the CSV consumed by the real analyzer CLI.
    install = _export_install(tmp_path)
    install.msprof_bin.parent.mkdir(parents=True)
    install.msprof_bin.write_text(
        "#!/bin/sh\n"
        '[ "$#" = 2 ] && [ "$1" = "--export=on" ] || exit 2\n'
        'case "$2" in --output=*) out=${2#--output=} ;; *) exit 3 ;; esac\n'
        '[ "$ASCEND_HOME_PATH" = "${0%/aarch64-linux/bin/msprof}" ] || exit 4\n'
        'out="$out/mindstudio_profiler_output"\n'
        '/bin/mkdir -p "$out" || exit 5\n'
        'printf "%s\\n" "Op Name,Op Type,Task Type,Task Start Time(us),Task Duration(us)" '
        '"MatMulV2,MatMul,AI_CORE,100.0,1000.0" > "$out/op_summary_1.csv"\n',
        encoding="utf-8",
    )
    install.msprof_bin.chmod(0o755)
    worker = tmp_path / "rank_0_device_0_pid123_gen1"
    prof_dir = worker / "PROF_0001"
    prof_dir.mkdir(parents=True)
    gen_out_dir = tmp_path / "gen_1"
    gen_out_dir.mkdir()
    receipts, c7_report, errors = native_capture._export_and_analyze_gear2(
        install, [worker], gen_out_dir=gen_out_dir,
        export_deadline=time.monotonic() + 10.0, export_timeout_s=10.0, top_n=5,
    )
    assert errors == []
    receipt, = receipts
    assert receipt["returncode"] == 0
    assert receipt["prof_dir"] == str(prof_dir)
    assert (prof_dir / "mindstudio_profiler_output" / "op_summary_1.csv").is_file()
    assert c7_report is not None
    hotspot, = c7_report["top_hotspot_kernels"]
    assert hotspot["name"] == "MatMulV2"
    assert hotspot["total_ms"] == pytest.approx(1.0)
    source, = c7_report["source_identity"]["sources"]
    assert source["rank_id"] == "rank_0"
    assert source["path"] == str(prof_dir / "mindstudio_profiler_output" / "op_summary_1.csv")
    assert list(gen_out_dir.glob(".c7_analyze_*.json")) == []

    # Both stages pass the same absolute budget to the managed tool runner.
    export = _function_ast(native_capture, "_export_and_analyze_gear2")
    tool_calls = [
        node for node in ast.walk(export)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "_run_capture_tool"
    ]
    assert len(tool_calls) == 2
    assert {ast.unparse(call.args[2]) for call in tool_calls} == {"export_deadline"}
    outcome = native_capture._run_capture_tool(
        [sys.executable, "-c", "import time; time.sleep(30)"], os.environ, time.monotonic() + 0.15,
    )
    assert outcome.timed_out
    assert outcome.pid is not None
    assert not process.pid_is_alive(outcome.pid)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console state requires Win32")
def test_windows_managed_processes_have_no_console() -> None:
    command = (
        sys.executable, "-c",
        "import ctypes; print(ctypes.windll.kernel32.GetConsoleCP())",
    )
    result = _host_exec.run_subprocess(command, capture_output=True, check=True, timeout=5.0)
    assert result.stdout.strip() == b"0"
    outcome = run_owned(ProcessSpec(argv=command, deadline=Deadline.from_timeout(5.0)))
    assert outcome.exit_code == 0
    assert outcome.stdout.strip() == b"0"
    with spawn_owned(SpawnSpec(argv=command, stdin_pipe=False)) as child:
        assert child.wait(timeout=5.0) == 0
        assert child.stdout is not None
        assert child.stdout.read().strip() == b"0"


def test_native_capture_launch_uses_owned_process_and_real_shm(tmp_path: Path) -> None:
    capture = _function_ast(native_capture, "capture_profile")
    spawn = next(
        node for node in ast.walk(capture)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "spawn_owned"
    )
    spec = spawn.args[0]
    assert isinstance(spec, ast.Call) and ast.unparse(spec.func) == "SpawnSpec"
    assert {kw.arg: ast.unparse(kw.value) for kw in spec.keywords} == {
        "argv": "tuple(command)", "env_overrides": "tuple(launch_env.items())", "stdin_pipe": "False",
    }
    path = native_capture_shm.resolve_shm_backing_path("cpu-control", shm_dir=tmp_path)
    with native_capture_shm.CaptureShmSession(path, create=True, unlink_on_close=True) as session:
        generation = session.configure_run(
            session_id="cpu-control", output_dir=tmp_path, gear=native_capture_shm.GEAR_FAST_MSPTI,
            control_mode=native_capture_shm.MODE_AUTONOMOUS, desired_phase=native_capture_shm.PHASE_ARMED,
            min_warmup_steps=5, steady_window_steps=5, target_capture_steps=10, max_cv_ppm=150000,
        )
        launch = SpawnSpec(
            argv=(sys.executable, "-B", "-c",
                  "import json, os\n"
                  "from pathlib import Path\n"
                  "from mindie_agent.profiler.capture.native_capture_shm import CaptureShmSession\n"
                  "with CaptureShmSession(Path(os.environ['MINDIE_CAPTURE_SHM_PATH']), "
                  "create=False, unlink_on_close=False) as session:\n"
                  "    header = session.view.header\n"
                  "    print(json.dumps([header.generation, header.gear, header.desired_phase]))\n"),
            cwd=_REPO_ROOT, stdin_pipe=False, env_overrides=(("MINDIE_CAPTURE_SHM_PATH", str(path)),),
        )
        assert launch.kill_tree and launch.start_new_session
        with spawn_owned(launch) as child:
            assert child.stdin is None
            assert child.stdout is not None and child.stderr is not None
            assert child.wait(timeout=5.0) == 0, child.stderr.read()
            assert json.load(child.stdout) == [1, native_capture_shm.GEAR_FAST_MSPTI, native_capture_shm.PHASE_ARMED]
        assert child.stdout.closed and child.stderr.closed
        assert generation == 1
        assert session.snapshot_workers(generation=generation) == []
    assert not path.exists()

def test_owned_profiler_modules_have_zero_direct_subprocess_and_gate3_allows_host_exec(
    tmp_path: Path,
) -> None:
    'Gate-3 allows mindie_agent/profiler/sources/_host_exec.py and flags 0 violations on owned files.'
    gate = _load_script_module("scripts/ci/check_win_no_window.py", "check_win_no_window_gate")
    assert 'mindie_agent/profiler/sources/_host_exec.py' in gate.ALLOWED_PROCESS_MODULES

    for rel in _OWNED_PROFILER_MODULES:
        violations = gate._scan_python_file(_REPO_ROOT / rel, rel)
        assert violations == [], f"direct subprocess call remains in {rel}: {violations}"

    bad_probe = tmp_path / "bad_profiler_mod.py"
    bad_probe.write_text("import subprocess\nsubprocess.run(['echo', 'hi'])\n", encoding="utf-8")
    probe_hits = gate._scan_python_file(bad_probe, 'mindie_agent/profiler/bad_profiler_mod.py')
    assert len(probe_hits) == 1
    assert 'mindie_agent.profiler.sources._host_exec' in probe_hits[0]


def test_os_chmod_skipped_on_windows_for_collect_evidence_and_framework_capture(tmp_path: Path) -> None:
    valid_capture = {
        "status": "ok",
        "plan": {"capture": {"captured_step_ids": [1]}},
        "step_records": [{
            "step": 1, "segment": "active",
            "wall_start_ns": 1_700_000_000_000_000_000,
            "wall_end_ns": 1_700_000_000_010_000_000,
            "wall_start_ts": 1_700_000_000.0, "wall_end_ts": 1_700_000_000.01,
            "perf_start_ns": 1000, "perf_end_ns": 2000, "duration_ms": 10.0,
        }],
    }
    receipt_path = tmp_path / "receipt.json"
    steps_path = tmp_path / "steps.json"
    capture_path = tmp_path / "capture.json"
    collect._write_json_atomic(receipt_path, {"status": "completed"})
    steps = collector_evidence.write_steps_file(steps_path, valid_capture)
    framework_capture.write_capture_result(capture_path, {"status": "ok", "name": "算子"})

    assert json.loads(receipt_path.read_bytes()) == {"status": "completed"}
    assert json.loads(steps_path.read_bytes()) == steps
    step, = steps["steps"]
    assert step["step"] == 1
    assert step["end_ns"] - step["start_ns"] == 10_000_000
    assert step["clock_domain"] == "unix_wall"
    assert json.loads(capture_path.read_bytes()) == {"status": "ok", "name": "算子"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["capture.json", "receipt.json", "steps.json"]

    mode = 0o666 if os.name == "nt" else 0o600
    assert [stat.S_IMODE(path.stat().st_mode) for path in (receipt_path, steps_path, capture_path)] == [mode] * 3
    guards = [
        node for node in ast.walk(_function_ast(core_io, "atomic_write_bytes"))
        if isinstance(node, ast.If)
        and any(isinstance(call, ast.Call) and ast.unparse(call.func) == "os.chmod" for stmt in node.body
                for call in ast.walk(stmt))
    ]
    assert [ast.unparse(guard.test) for guard in guards] == ["mode is not None and os.name != 'nt'"]


def test_cli_advisor_single_wheel_metadata_fallback_and_ijson_absent(tmp_path: Path) -> None:
    dist = tmp_path / "mindie_agent-0.2.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mindie-agent\nVersion: 0.2.0\n", encoding="utf-8")
    trace = tmp_path / "trace.json"
    events = [{"name": "算子", "ph": "X", "ts": 27, "dur": 3}, {"name": "Add", "ph": "X", "ts": 30, "dur": 2}]
    trace.write_text(json.dumps({"metadata": {"padding": "a" * 5000}, "traceEvents": events}, ensure_ascii=False),
                     encoding="utf-8")
    script = """
import importlib.util
import json
import sys
from mindie_agent.profiler.cli.advisor import doctor_report
from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events

sys.path.insert(0, sys.argv[1])
report = doctor_report()
print(json.dumps({
    "report": report,
    "events": list(iter_trace_events(sys.argv[2], chunk_bytes=1024)),
    "ijson_available": importlib.util.find_spec("ijson") is not None,
    "sim_imports": sorted(name for name in sys.modules if name == "mindie_agent.sim" or
                          name.startswith("mindie_agent.sim.")),
}))
"""
    with_metadata = _python(script, str(tmp_path), str(trace))
    without_metadata = _python(script, str(tmp_path / "source_only"), str(trace))
    for outcome in (with_metadata, without_metadata):
        assert outcome["report"]["mindie_sim_bridge"]["installed"] is True
        assert outcome["report"]["mindie_sim_bridge"]["structure_api_ready"] is True
        assert outcome["sim_imports"] == []
        assert outcome["ijson_available"] is False
        assert outcome["report"]["ijson_backend"] == {"installed": False, "backend": None}
        assert outcome["events"] == events
    assert with_metadata["report"]["mindie_sim_bridge"]["version"] == "0.2.0"
    assert with_metadata["report"]["mindie_sim_bridge"]["version_source"] == "mindie-agent distribution metadata"
    assert without_metadata["report"]["mindie_sim_bridge"]["version_source"] == "__init__.py AST"
    version_path = _REPO_ROOT / "mindie_agent" / "sim" / "__init__.py"
    version, = (
        ast.literal_eval(node.value) for node in ast.parse(version_path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    )
    assert without_metadata["report"]["mindie_sim_bridge"]["version"] == version


def test_process_memory_windows_pure_stdlib_ctypes_no_psutil() -> None:
    from mindie_agent.profiler.sources import _host_exec

    pm_tree = ast.parse(Path(_host_exec.__file__).read_text(encoding="utf-8"))
    imports = {
        name for node in ast.walk(pm_tree)
        for name in (
            [alias.name for alias in node.names] if isinstance(node, ast.Import)
            else [node.module] if isinstance(node, ast.ImportFrom) else []
        )
    }
    assert "ctypes" in imports
    assert not any(name == "psutil" or name.startswith("psutil.") for name in imports)
    windows = _function_ast(_host_exec, "_windows_peak_rss_bytes")
    assert any(
        isinstance(node, ast.Attribute) and node.attr == "K32GetProcessMemoryInfo"
        for node in ast.walk(windows)
    )
    assert any(
        isinstance(node, ast.Attribute) and node.attr == "GetProcessMemoryInfo"
        for node in ast.walk(windows)
    )
    assert any(
        isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
        and ast.unparse(node.exc.func) == "RuntimeError"
        for node in ast.walk(windows)
    )
    rss = _python("""
import json
import mmap
from mindie_agent.profiler.sources._host_exec import peak_rss_bytes

before = peak_rss_bytes()
with mmap.mmap(-1, 32 << 20) as pages:
    for offset in range(0, len(pages), mmap.PAGESIZE):
        pages[offset] = 1
    during = peak_rss_bytes()
print(json.dumps({"before": before, "during": during, "after": peak_rss_bytes()}))
""")
    assert rss["before"] > 0
    assert rss["during"] >= rss["before"] + (16 << 20)
    assert rss["after"] >= rss["during"]


def test_owned_tests_have_zero_raw_os_kill0_and_zero_gate7_dfx_violations() -> None:
    """Owned test files have 0 raw os.kill(pid, 0) calls and owned src files have 0 Gate-7 hits."""
    kill0_gate = _load_script_module("scripts/ci/check_no_raw_kill0.py", "check_no_raw_kill0_gate")
    for rel in (
        "tests/profiler/test_win_wsl_audit.py",
        "tests/profiler/test_win_crossos_hardening.py",
    ):
        hits = kill0_gate._scan_file(_REPO_ROOT / rel, rel)
        assert hits == [], f"raw os.kill(pid, 0) remains in {rel}: {hits}"

    dfx_gate = _load_script_module(
        "scripts/ci/check_dfx_no_silent_suppression.py",
        "check_dfx_no_silent_suppression_gate",
    )
    for rel in _OWNED_PROFILER_MODULES:
        if (_REPO_ROOT / rel).is_file():
            dfx_hits = dfx_gate.scan_file(_REPO_ROOT / rel, rel)
            assert dfx_hits == [], f"Gate-7 DFX violation remains in {rel}: {dfx_hits}"
