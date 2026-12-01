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
import ctypes
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mindie_agent.core import io as core_io
from mindie_agent.core import process
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, SpawnSpec
from mindie_agent.profiler.bench import env_fingerprint, pr_overlay, pr_overlay_trials
from mindie_agent.profiler.capture import (
    collect,
    collector_evidence,
    framework_capture,
    native_capture,
)
from mindie_agent.profiler.capture.cann_abi import Cann9Installation
from mindie_agent.profiler.cli import advisor as cli_advisor
from mindie_agent.profiler.memory import process_memory
from mindie_agent.profiler.repro import repro_op
from mindie_agent.profiler.sources import _host_exec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OWNED_PROFILER_MODULES: tuple[str, ...] = (
    'mindie_agent/profiler/bench/pr_overlay_trials.py',
    'mindie_agent/profiler/bench/pr_overlay.py',
    'mindie_agent/profiler/bench/env_fingerprint.py',
    'mindie_agent/profiler/repro/repro_op.py',
    'mindie_agent/profiler/capture/native_capture.py',
    'mindie_agent/profiler/capture/collect.py',
    'mindie_agent/profiler/capture/collector_evidence.py',
    'mindie_agent/profiler/capture/framework_capture.py',
    'mindie_agent/profiler/cli/advisor.py',
    'mindie_agent/profiler/memory/process_memory.py',
)


def _load_script_module(rel_path: str, module_name: str) -> Any:
    script_path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_cann9_install(tmp_path: Path) -> Cann9Installation:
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


def test_pr_overlay_trials_win11_windowless_popen_and_taskkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pr_overlay_trials routes through core.process.spawn_owned with bounded capture and cleanup."""
    seen_specs: list[Any] = []

    class FakeOwned:
        def __init__(self) -> None:
            self.stdout = io.BytesIO(b'{"duration_ms": 1.25, "outputs_ok": true, "clock_source": "device_receipt"}\n')
            self.stderr = io.BytesIO(b"")
            self.closed = False

        def __enter__(self) -> "FakeOwned":
            return self

        def __exit__(self, *_exc: object) -> None:
            self.closed = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

    fake_proc = FakeOwned()

    def spy_spawn(spec: Any) -> FakeOwned:
        seen_specs.append(spec)
        return fake_proc

    monkeypatch.setattr(pr_overlay_trials, "spawn_owned", spy_spawn)
    runner = pr_overlay_trials.subprocess_trial_runner([sys.executable, "-c", "pass"], timeout_s=5.0)
    receipt = runner(
        arm="base",
        tree=str(tmp_path),
        pythonpath=str(tmp_path),
        env={},
        sequence=0,
        trial=1,
    )
    assert receipt["duration_ms"] == 1.25
    assert receipt["outputs_ok"] is True
    assert receipt["clock_source"] == "device_receipt"
    assert len(seen_specs) == 1
    assert seen_specs[0].cwd == tmp_path
    assert fake_proc.closed is True

def test_pr_overlay_env_fingerprint_and_repro_op_win11_windowless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlay and fingerprint use windowless wrappers, and repro uses the core Win32 runner."""
    monkeypatch.setattr(_host_exec, "_IS_WINDOWS_OVERRIDE", True)
    host_exec_calls: list[list[str]] = []
    subproc_calls: list[tuple[list[str], dict[str, Any]]] = []
    real_run_subprocess = _host_exec.run_subprocess

    def spy_run_subprocess(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        host_exec_calls.append(list(cmd))
        return real_run_subprocess(cmd, **kwargs)

    def fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        subproc_calls.append((list(cmd), dict(kwargs)))
        if kwargs.get("text"):
            return subprocess.CompletedProcess(cmd, 0, '{"ok": true}\n', "")
        return subprocess.CompletedProcess(cmd, 0, b"abc123\n", b"")

    overlay_specs: list[ProcessSpec] = []

    def spy_overlay_owned(spec: ProcessSpec) -> ProcessOutcome:
        overlay_specs.append(spec)
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b"abc123\n", b"", False, False, False, False, 0.0)

    monkeypatch.setattr(pr_overlay, "run_owned", spy_overlay_owned)
    monkeypatch.setattr(_host_exec, "run_subprocess", spy_run_subprocess)
    monkeypatch.setattr(subprocess, "run", fake_run)

    git_out = pr_overlay._git(tmp_path, ["rev-parse", "HEAD"], context="win-popup-test")
    assert git_out == b"abc123\n"
    assert len(overlay_specs) == 1

    env_specs: list[ProcessSpec] = []

    def spy_env_owned(spec: ProcessSpec) -> ProcessOutcome:
        env_specs.append(spec)
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b'{"ok": true}\n', b"", False, False, False, False, 0.0)

    monkeypatch.setattr(env_fingerprint, "run_owned", spy_env_owned)
    smi_out = env_fingerprint._bounded_run(["npu-smi", "info", "-m"])
    assert smi_out == '{"ok": true}\n'
    assert len(env_specs) == 1
    assert _host_exec.run_subprocess(["npu-smi", "info", "-m"], text=True).stdout == '{"ok": true}\n'

    core_calls: list[ProcessSpec] = []

    def fake_run_win32(spec: ProcessSpec, env: dict[str, str], _started: float) -> ProcessOutcome:
        core_calls.append(spec)
        assert env["MINDIE_TEST"] == "1"
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b'{"ok": true}\n', b"", False, False, False, False, 0.0)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(process, "_run_owned_win32", fake_run_win32)
    repro_res = repro_op._execute_repro_script(
        tmp_path / "repro.py",
        env={"MINDIE_TEST": "1"},
        dry_run=True,
        timeout_s=5.0,
    )
    assert repro_res["returncode"] == 0
    assert repro_res["result"] == {"ok": True}

    assert len(core_calls) == 1
    assert core_calls[0].argv == (sys.executable, str(tmp_path / "repro.py"), "--dry-run")
    assert len(host_exec_calls) == 1
    assert len(subproc_calls) == 1
    for cmd, kwargs in subproc_calls:
        assert int(kwargs.get("creationflags", 0)) & _host_exec.CREATE_NO_WINDOW == (
            _host_exec.CREATE_NO_WINDOW
        ), f"missing CREATE_NO_WINDOW for {cmd!r}"


def test_native_capture_routes_all_subprocesses_through_core_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_specs: list[ProcessSpec] = []
    launch_specs: list[SpawnSpec] = []

    def fake_run(spec: ProcessSpec) -> ProcessOutcome:
        run_specs.append(spec)
        if "--output" in spec.argv:
            c7_out = Path(spec.argv[spec.argv.index("--output") + 1])
            c7_out.write_text(
                json.dumps({
                    "limitations": [],
                    "source_identity": {"sources": [{"rank": 0}]},
                    "top_hotspot_kernels": [{"name": "MatMulV2", "total_ms": 1.0}],
                }),
                encoding="utf-8",
            )
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b"", b"", False, False, False, False, 0.0)

    class FakeOwnedProcess:
        returncode = 0
        stdout = None
        stderr = None

        def poll(self) -> int:
            return self.returncode

        def terminate_tree(self, *, grace_s: float) -> int:
            return self.returncode

    def fake_spawn(spec: SpawnSpec) -> FakeOwnedProcess:
        launch_specs.append(spec)
        return FakeOwnedProcess()

    monkeypatch.setattr(native_capture, "run_owned", fake_run)
    monkeypatch.setattr(native_capture, "spawn_owned", fake_spawn)

    install = _fake_cann9_install(tmp_path)
    worker_dir = tmp_path / "worker_0"
    (worker_dir / "PROF_0001").mkdir(parents=True)
    gen_out_dir = tmp_path / "gen_1"
    gen_out_dir.mkdir(parents=True)

    monkeypatch.setattr(native_capture, "build_cann_runtime_env", lambda _inst, base_env=None: {"PATH": "/usr/bin"})
    monkeypatch.setattr(native_capture, "discover_rank_sources", lambda _p: [object()])

    receipts, c7_report, errors = native_capture._export_and_analyze_gear2(
        install,
        [worker_dir],
        gen_out_dir=gen_out_dir,
        export_deadline=time.monotonic() + 30.0,
        export_timeout_s=30.0,
        top_n=5,
    )
    assert errors == []
    assert len(receipts) == 1
    assert c7_report is not None
    assert len(run_specs) == 2
    assert run_specs[0].argv[:2] == (str(install.msprof_bin), "--export=on")
    assert run_specs[1].argv[1:4] == ("-m", "mindie_agent.profiler", "analyze")
    assert run_specs[0].deadline.deadline_monotonic == run_specs[1].deadline.deadline_monotonic
    assert all(spec.kill_tree for spec in run_specs)

    class FakeShmSession:
        slot_overflow_count = 0

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.view = SimpleNamespace(header=SimpleNamespace(gear=0, generation=0))

        def __enter__(self) -> FakeShmSession:
            return self

        def __exit__(self, *_exc: Any) -> bool:
            return False

        def configure_run(self, **_kwargs: Any) -> int:
            return 1

        def snapshot_workers(self, *, generation: int) -> list[dict[str, Any]]:
            return []

    monkeypatch.setattr(native_capture, "require_linux_capture", lambda: None)
    monkeypatch.setattr(native_capture, "discover_cann9", lambda _root: install)
    monkeypatch.setattr(native_capture, "capability_matrix", lambda *_a, **_kw: {"native_shim": True})
    monkeypatch.setattr(native_capture, "ensure_capture_shim_binary", lambda *_a, **_kw: tmp_path / "shim.so")
    monkeypatch.setattr(native_capture, "CaptureShmSession", FakeShmSession)

    native_capture.capture_profile(
        command=[sys.executable, "-c", "pass"],
        output_dir=tmp_path / "out",
        shm_dir=tmp_path / "shm",
        gear="fast",
        warmup_timeout_s=1.0,
        capture_timeout_s=1.0,
        cleanup_grace_s=1.0,
    )
    assert len(launch_specs) == 1
    assert launch_specs[0].argv == (sys.executable, "-c", "pass")
    assert launch_specs[0].kill_tree and launch_specs[0].start_new_session
    assert not launch_specs[0].stdin_pipe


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


def test_os_chmod_skipped_on_windows_for_collect_evidence_and_framework_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """collect, collector_evidence, and framework_capture skip os.chmod(..., 0o600) on nt."""
    valid_capture = {
        "status": "ok",
        "plan": {"capture": {"captured_step_ids": [1]}},
        "step_records": [
            {
                "step": 1,
                "segment": "active",
                "wall_start_ns": 1_700_000_000_000_000_000,
                "wall_end_ns": 1_700_000_000_010_000_000,
                "wall_start_ts": 1_700_000_000.0,
                "wall_end_ts": 1_700_000_000.01,
                "perf_start_ns": 1000,
                "perf_end_ns": 2000,
                "duration_ms": 10.0,
            }
        ],
    }

    chmod_calls: list[tuple[str, int]] = []

    def record_chmod(path: str | os.PathLike[str], mode: int) -> None:
        chmod_calls.append((os.fspath(path), mode))

    # Preserve the host Path class so Path(x) remains constructible while os.name == "nt",
    # and scope os.name patching inside monkeypatch.context() so pytest teardown/formatting
    # always sees the real host os.name even when an assertion fails.
    host_path_cls = type(tmp_path)
    receipt_path = tmp_path / "receipt_nt.json"
    steps_path = tmp_path / "steps_nt.json"
    capture_path = tmp_path / "capture_nt.json"

    with monkeypatch.context() as mp:
        mp.setattr(core_io, "Path", host_path_cls)
        mp.setattr(core_io, "to_win_extended_path", os.fspath)
        mp.setattr(collector_evidence, "Path", host_path_cls)
        mp.setattr(framework_capture, "Path", host_path_cls)
        mp.setattr(os, "chmod", record_chmod)
        mp.setattr(os, "name", "nt")
        collect._write_json_atomic(receipt_path, {"status": "completed"})
        collector_evidence.write_steps_file(steps_path, valid_capture)
        framework_capture.write_capture_result(capture_path, {"status": "ok"})

    assert chmod_calls == []
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["status"] == "completed"
    assert json.loads(steps_path.read_text(encoding="utf-8"))["steps"][0]["step"] == 1
    assert json.loads(capture_path.read_text(encoding="utf-8"))["status"] == "ok"

    with monkeypatch.context() as mp:
        mp.setattr(collector_evidence, "Path", host_path_cls)
        mp.setattr(framework_capture, "Path", host_path_cls)
        mp.setattr(os, "chmod", record_chmod)
        mp.setattr(os, "name", "posix")
        collect._write_json_atomic(tmp_path / "receipt_posix.json", {"status": "completed"})
        collector_evidence.write_steps_file(tmp_path / "steps_posix.json", valid_capture)
        framework_capture.write_capture_result(tmp_path / "capture_posix.json", {"status": "ok"})
    assert [mode for _, mode in chmod_calls] == [0o600, 0o600, 0o600]


def test_cli_advisor_single_wheel_metadata_fallback_and_ijson_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """doctor resolves sim version under single-wheel mindie-agent without importing mindie_agent.sim."""
    monkeypatch.delitem(sys.modules, "mindie_agent.sim", raising=False)
    monkeypatch.delitem(sys.modules, "mindie_agent.sim.public.structure", raising=False)
    monkeypatch.delitem(sys.modules, "mindie_agent.sim.cohort_accuracy", raising=False)
    monkeypatch.setitem(sys.modules, "ijson", None)

    def fake_version_single_wheel(dist_name: str) -> str:
        if dist_name == "mindie-agent":
            return "0.2.0"
        raise importlib_metadata.PackageNotFoundError(dist_name)

    monkeypatch.setattr(importlib_metadata, "version", fake_version_single_wheel)
    report = cli_advisor.doctor_report()
    assert report["mindie_sim_bridge"]["installed"] is True
    assert report["mindie_sim_bridge"]["version"] == "0.2.0"
    assert report["mindie_sim_bridge"]["structure_api_ready"] is True
    assert "mindie_agent.sim" not in sys.modules
    assert report["ijson_backend"] == {"installed": False, "backend": None}

    # Case 2: All dists absent, fallback to static AST version parsing without importing sim.
    monkeypatch.setattr(
        importlib_metadata,
        "version",
        lambda name: (_ for _ in ()).throw(importlib_metadata.PackageNotFoundError(name)),
    )
    report2 = cli_advisor.doctor_report()
    assert report2["mindie_sim_bridge"]["installed"] is True
    assert isinstance(report2["mindie_sim_bridge"]["version"], str) and report2["mindie_sim_bridge"]["version"]
    assert "mindie_agent.sim" not in sys.modules

def test_process_memory_windows_pure_stdlib_ctypes_no_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process_memory.py must have 0 psutil imports and use Win32 ctypes K32GetProcessMemoryInfo."""
    pm_path = _REPO_ROOT / 'mindie_agent/profiler/memory/process_memory.py'
    pm_source = pm_path.read_text(encoding="utf-8")
    pm_tree = ast.parse(pm_source, filename=str(pm_path))
    for node in ast.walk(pm_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "psutil" and not alias.name.startswith("psutil.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "psutil" and not node.module.startswith("psutil.")
    assert "psutil" not in pm_source

    k32_calls: list[tuple[int, int]] = []

    def fake_k32_get_mem(handle: int, counters_ptr: Any, cb: int) -> int:
        k32_calls.append((handle, cb))
        struct_obj = counters_ptr._obj
        assert cb == ctypes.sizeof(struct_obj)
        struct_obj.PeakWorkingSetSize = 98_765_432
        return 1

    fake_windll = SimpleNamespace(
        kernel32=SimpleNamespace(
            GetCurrentProcess=lambda: 0x1234,
            K32GetProcessMemoryInfo=fake_k32_get_mem,
        ),
        psapi=SimpleNamespace(GetProcessMemoryInfo=lambda *_a: 0),
    )

    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setattr(os, "name", "nt")
        mp.setattr(ctypes, "windll", fake_windll, raising=False)
        k32_rss = process_memory.peak_rss_bytes()

    assert k32_rss == 98_765_432
    assert len(k32_calls) == 1
    assert k32_calls[0][0] == 0x1234

    # Fallback to psapi.GetProcessMemoryInfo when kernel32 lacks K32GetProcessMemoryInfo.
    def fake_psapi_get_mem(handle: int, counters_ptr: Any, cb: int) -> int:
        assert handle == 0x5678
        assert cb == ctypes.sizeof(counters_ptr._obj)
        counters_ptr._obj.PeakWorkingSetSize = 54_321_000
        return 1

    fake_windll_psapi = SimpleNamespace(
        kernel32=SimpleNamespace(GetCurrentProcess=lambda: 0x5678),
        psapi=SimpleNamespace(GetProcessMemoryInfo=fake_psapi_get_mem),
    )
    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setattr(os, "name", "nt")
        mp.setattr(ctypes, "windll", fake_windll_psapi, raising=False)
        psapi_rss = process_memory.peak_rss_bytes()
    assert psapi_rss == 54_321_000

    # Failure path raises RuntimeError loudly instead of returning 0.
    fake_windll_fail = SimpleNamespace(
        kernel32=SimpleNamespace(
            GetCurrentProcess=lambda: 0x9999,
            K32GetProcessMemoryInfo=lambda *_a: 0,
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(sys, "platform", "win32")
        mp.setattr(os, "name", "nt")
        mp.setattr(ctypes, "windll", fake_windll_fail, raising=False)
        with pytest.raises(RuntimeError):
            process_memory.peak_rss_bytes()


def test_owned_tests_have_zero_raw_os_kill0_and_zero_gate7_dfx_violations() -> None:
    """Owned test files have 0 raw os.kill(pid, 0) calls and owned src files have 0 Gate-7 hits."""
    kill0_gate = _load_script_module("scripts/ci/check_no_raw_kill0.py", "check_no_raw_kill0_gate")
    for rel in (
        "tests/profiler/test_bench_pr_overlay.py",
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
        dfx_hits = dfx_gate.scan_file(_REPO_ROOT / rel, rel)
        assert dfx_hits == [], f"Gate-7 DFX violation remains in {rel}: {dfx_hits}"
