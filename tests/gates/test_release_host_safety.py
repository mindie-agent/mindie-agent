# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify host process ownership and cleanup for release readiness."""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import (
    ProcessSpec,
    SpawnSpec,
    pid_is_alive,
    process_start_signature,
    run_owned,
    spawn_owned,
)
from mindie_agent.sim.sweep import mapreduce

pytestmark = pytest.mark.tier1
ROOT = Path(__file__).resolve().parents[2]
HARNESS = Path(__file__).resolve()
ORPHAN_TIMEOUT_S = 2.0
HEARTBEAT_SCHEMA = "mindie-sim-heartbeat/1"
HEARTBEAT_FIELDS = {
    "schema", "stage", "completed", "total", "elapsed_s", "eta_s", "active_workers", "rss_mb",
    "c11_active", "heartbeat_ts",
}


@pytest.fixture
def short_tempdir():
    # A farm TMPDIR can exceed the forkserver's Unix socket pathname limit.
    with tempfile.TemporaryDirectory(prefix="b4-pool-", dir="/tmp" if sys.platform == "linux" else None) as path:
        yield path


def _record_ready(directory, pid):
    pending = Path(directory, f"worker_{pid}.tmp")
    pending.write_text(str(pid), encoding="ascii")
    pending.replace(pending.with_suffix(".pid"))


def _sleeping_worker(directory):
    _record_ready(directory, os.getpid())
    time.sleep(60)


def _run_orphan_parent(mode, directory):
    if mode == "pool":
        with mapreduce.BoundedMapPool(granted_workers=4) as pool:
            pool.map_ordered(_sleeping_worker, [directory] * 4)
        return

    # The test process holds the FIFO open, so the real stage worker remains
    # blocked reading its request when its controller is killed.
    with ExitStack() as stack:
        workers = [
            stack.enter_context(spawn_owned(SpawnSpec(
                ("/bin/sh", "-c", 'exec "$1" -B -m mindie_agent.sim.sweep.stage < "$2"',
                 "stage", sys.executable, str(Path(directory) / "stage-input")),
                env_overrides=(("MINDIE_PARENT_PID", str(os.getpid())),),
                stdin_pipe=False, stdout_pipe=False, stderr_pipe=False, pdeathsig=None,
            )))
            for _ in range(2)
        ]
        for child in workers:
            _record_ready(directory, child.pid)
        for child in workers:
            child.wait(timeout=60)


def _linux_children(pid):
    children = set()
    for thread in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            children.update(map(int, thread.read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return children


def _windows_process_rows():
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
            ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
            ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
            ("image", wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    snapshot = kernel.CreateToolhelp32Snapshot
    snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    snapshot.restype = wintypes.HANDLE
    first, following = kernel.Process32FirstW, kernel.Process32NextW
    for call in (first, following):
        call.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
        call.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ProcessEntry(size=ctypes.sizeof(ProcessEntry))
        if not first(handle, ctypes.byref(entry)):
            raise ctypes.WinError(ctypes.get_last_error())
        while True:
            yield entry.pid, entry.parent
            if not following(handle, ctypes.byref(entry)):
                if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    raise ctypes.WinError(ctypes.get_last_error())
                break
    finally:
        kernel.CloseHandle(handle)


def _descendants(pid):
    if sys.platform == "linux":
        children = _linux_children
    else:
        if os.name == "nt":
            rows = _windows_process_rows()
        else:
            result = run_owned(ProcessSpec(("ps", "-axo", "pid=,ppid="), deadline=Deadline.from_timeout(1)))
            assert result.exit_code == 0 and not result.stdout_truncated, result.stderr
            rows = (tuple(map(int, row.split())) for row in result.stdout.splitlines())
        by_parent = {}
        for child, parent in rows:
            by_parent.setdefault(parent, set()).add(child)
        children = lambda parent: by_parent.get(parent, set())  # noqa: E731
    found = {pid}
    pending = [pid]
    while pending:
        unseen = children(pending.pop()) - found
        pending.extend(unseen)
        found.update(unseen)
    return found - {pid}


def _record_pids(identities, pids):
    for pid in pids - identities.keys():
        if (identity := process_start_signature(pid)) is not None:
            identities[pid] = identity


def _assert_reclaimed(identities, after):
    deadline = after + ORPHAN_TIMEOUT_S
    survivors = {pid for pid, identity in identities.items() if pid_is_alive(pid, expected_signature=identity)}
    while survivors and time.monotonic() < deadline:
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        survivors = {pid for pid in survivors if pid_is_alive(pid, expected_signature=identities[pid])}
    assert not survivors, f"live processes more than {ORPHAN_TIMEOUT_S}s after exit: {sorted(survivors)}"
    assert time.monotonic() <= deadline
    if sys.platform == "linux":
        for pid, identity in identities.items():
            # A reused PID belongs to another process and must be left alone.
            current = process_start_signature(pid)
            if current is not None and current != identity:
                continue
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
            except (FileNotFoundError, ProcessLookupError):
                continue
            assert stat.rsplit(")", 1)[-1].split()[0] in {"Z", "X"}, (pid, stat)


def _cleanup(identities):
    for pid, identity in identities.items():
        if pid_is_alive(pid, expected_signature=identity):
            try:
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except ProcessLookupError:
                continue


def _environment(short_tempdir):
    return (
        ("PYTHONPATH", os.pathsep.join((str(ROOT), str(HARNESS.parent)))),
        ("PYTHONDONTWRITEBYTECODE", "1"), ("TMPDIR", short_tempdir),
        ("MINDIE_SIM_DISABLE_ACCEL", "1"), ("MINDIE_SIM_ACCEL", "python"),
        ("MINDIE_SIM_ENGINE_BACKEND", "python"), ("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "0.2"),
        ("MINDIE_DFX_HEARTBEAT", "1"),
    )


@pytest.mark.parametrize(("mode", "workers"), [
    ("pool", 4),
    pytest.param("stage", 2, marks=pytest.mark.skipif(sys.platform != "linux", reason="Uses a Linux FIFO")),
])
def test_b4_13_1_sigkill_parent_zero_orphans_within_2s(tmp_path, short_tempdir, mode, workers):
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    identities = {}
    with ExitStack() as stack:
        if mode == "stage":
            fifo = tmp_path / "stage-input"
            os.mkfifo(fifo)
            # Keep both ends open across the controller's exit to prevent EOF.
            stack.callback(os.close, os.open(fifo, os.O_RDWR | os.O_NONBLOCK))
        parent = stack.enter_context(spawn_owned(SpawnSpec(
            (sys.executable, str(HARNESS), mode, str(tmp_path)), cwd=ROOT, kill_tree=False,
            env_overrides=_environment(short_tempdir), env_unset=(mapreduce.GRANTED_WORKERS_ENV,),
            stdin_pipe=False, stdout_pipe=False,
        )))
        try:
            deadline = time.monotonic() + 25
            ready = set()
            while len(ready) < workers and parent.poll() is None and time.monotonic() < deadline:
                ready = {int(path.read_text()) for path in tmp_path.glob("worker_*.pid")}
                _record_pids(identities, ready)
                time.sleep(0.025)
            if mode == "stage":
                # Wait for the parent-death watchdog thread to arm before killing the controller.
                while (len(ready) == workers and parent.poll() is None and time.monotonic() < deadline
                       and not all(len(list(Path(f"/proc/{pid}/task").iterdir())) >= 2 for pid in ready)):
                    time.sleep(0.025)
                assert time.monotonic() < deadline, ready
            assert parent.poll() is None and len(ready) == workers, (parent.returncode, ready)
            assert all(pid in identities and pid_is_alive(pid, expected_signature=identities[pid]) for pid in ready)
            _record_pids(identities, _descendants(parent.pid))
            if mode == "pool" and sys.platform == "linux":
                assert any(b"multiprocessing.forkserver" in Path(f"/proc/{pid}/cmdline").read_bytes()
                           for pid in identities.keys() - ready)
            killed_at = time.monotonic()
            parent.send_signal(sigkill)
            assert parent.wait(timeout=ORPHAN_TIMEOUT_S) == (-sigkill if os.name != "nt" else 137)
            _assert_reclaimed(identities, killed_at)
        finally:
            if parent.poll() is None:
                _record_pids(identities, _descendants(parent.pid))
                parent.terminate_tree(grace_s=0)
            _cleanup(identities)


def test_b4_13_2_host_admission_and_bounded_rss():
    from mindie_agent.sim.backends.abi_registry import default_abi_registry
    from mindie_agent.sim.prediction.engine_periodic.interner import _DEFAULT_INTERNER
    from mindie_agent.sim.prediction.spine import clear_evaluation_memos
    from mindie_agent.sim.resolve import resolve_scenario
    from mindie_agent.sim.spec import (
        ExpertOverrides,
        HardwareTarget,
        ParallelSpec,
        SimulationSpec,
        WorkloadSpec,
    )
    from mindie_agent.sim.sweep import pd

    telemetry = mapreduce.probe_host_memory_telemetry()
    assert 0 <= telemetry.available_gib <= telemetry.total_gib
    assert 0 <= telemetry.swap_used_pct <= 100
    assert 1 <= mapreduce.resolve_jobs("auto", task_count=32, c11_active=True) <= 32

    # A worker larger than the entire host must keep the pool on its serial path.
    sizing = {"task_count": 32, "per_worker_ram_gib": telemetry.total_gib + 1}
    workers = mapreduce.resolve_jobs("auto", **sizing)
    assert workers == mapreduce.resolve_jobs(8, **sizing) == 1
    with mapreduce.BoundedMapPool(granted_workers=workers) as pool:
        assert pool.map_ordered(lambda _: os.getpid(), [None] * 20) == [os.getpid()] * 20
        assert pool._pool is None

    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=ParallelSpec(tp=2, dp=1),
        workload=WorkloadSpec(prompt_tokens=128, output_tokens=4, concurrency=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.resolve import resolve_step
    from mindie_agent.sim.spec import DecodeRequest

    scenario = resolve_scenario(spec)
    registry = default_abi_registry()
    _DEFAULT_INTERNER.intern(("b4 reclaim witness",))
    assert _DEFAULT_INTERNER.stats()["templates"] > 0
    for context in range(128, 134):
        compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=context)), evaluate=True)
        span_ms = compiled.evaluated_origin.value.summary.step_span_us / 1000.0
        assert span_ms > 0
        pd._STEP_PROBE_CACHE[("b4_reclaim_witness", context)] = span_ms
    assert len(pd._STEP_PROBE_CACHE) >= 6
    try:
        clear_evaluation_memos()
        assert _DEFAULT_INTERNER.stats()["templates"] == 0
        assert default_abi_registry() is registry
        _DEFAULT_INTERNER.intern(("b4 sweep reclaim witness",))
    finally:
        pd._reclaim_sweep_memory()
    assert not pd._STEP_PROBE_CACHE
    assert _DEFAULT_INTERNER.stats()["templates"] == 0
    assert default_abi_registry() is registry
    with mapreduce.BoundedMapPool(granted_workers=2) as pool:
        executor = pool._ensure_pool(20)
        assert executor._max_tasks_per_child in {
            mapreduce.DEFAULT_MAX_TASKS_PER_CHILD_SMALL_RAM,
            mapreduce.DEFAULT_MAX_TASKS_PER_CHILD_LARGE_RAM,
        }
        import multiprocessing as _mp
        import tempfile as _tf
        _mp_tmp = _mp.current_process()._config.get("tempdir") or _tf.gettempdir()
        expected_method = (
            "forkserver"
            if sys.platform == "linux" and len(str(_mp_tmp).encode("utf-8", errors="surrogateescape")) <= 64
            else "spawn"
        )
        assert executor._mp_context.get_start_method() == expected_method


@pytest.fixture
def sweep_args():
    return (
        "sweep",
        "--model", "qwen3-8b",
        "--hardware", "Ascend910_9362",
        "--layers", "1",
        "--prompt-tokens", "512",
        "--output-tokens", "16",
        "--tp-grid", "1,2,4",
        "--dp-grid", "1,2,4,8",
        "--batch-grid", "1,2,4,8",
    )


def _run_cli(argv, short_tempdir, limit):
    started = time.monotonic()
    with spawn_owned(SpawnSpec(
        (sys.executable, "-B", "-m", "mindie_agent", "sim", *argv, "--json"), cwd=ROOT, stdin_pipe=False,
        env_overrides=_environment(short_tempdir), env_unset=("MINDIE_SIM_BUDGET_S", mapreduce.GRANTED_WORKERS_ENV),
    )) as child, ThreadPoolExecutor(max_workers=2) as readers:
        assert child.stdout is not None and child.stderr is not None
        stdout_reader = readers.submit(child.stdout.read)
        stderr = []

        def read_stderr():
            for line in child.stderr:
                stderr.append((time.monotonic(), line))

        drain = readers.submit(read_stderr)
        identities = {}
        try:
            while child.poll() is None and time.monotonic() < started + limit:
                _record_pids(identities, _descendants(child.pid))
                time.sleep(0.02)
            exited = time.monotonic()
            timed_out = child.poll() is None
            if not timed_out:
                _assert_reclaimed(identities, exited)
        finally:
            if child.poll() is None:
                _record_pids(identities, _descendants(child.pid))
                child.terminate_tree(grace_s=0)
            _cleanup(identities)
        drain.result(timeout=ORPHAN_TIMEOUT_S)
        stdout = stdout_reader.result(timeout=ORPHAN_TIMEOUT_S)
        assert not timed_out and exited - started < limit, (argv, exited - started, sorted(identities), stdout, stderr[-6:])
        return child.returncode, stdout, stderr, exited


def _payload(stdout, rc):
    envelope = json.loads(stdout)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["exit_code"] == rc
    assert envelope["is_error"] is (rc != 0)
    return envelope["payload"]


def _measure_cli_startup_s(short_tempdir):
    started = time.monotonic()
    res = run_owned(ProcessSpec(
        (sys.executable, "-c", "import mindie_agent.sim.cli, mindie_agent.sim.reporting"),
        cwd=str(ROOT),
        env_overrides=(("TMPDIR", short_tempdir), ("MINDIE_SIM_DISABLE_ACCEL", "1")),
        deadline=Deadline.from_timeout(15.0),
    ))
    assert res.exit_code == 0, res.stderr.decode(errors="replace")
    return max(time.monotonic() - started, 0.5)


def test_b4_13_3_pure_python_budget_circuit_breaker(sweep_args, short_tempdir):
    budget_s = 1e-6
    startup_s = _measure_cli_startup_s(short_tempdir)
    rc, stdout, _, _ = _run_cli(
        (*sweep_args, "--allow-slow-local", "--budget-s", str(budget_s)),
        short_tempdir, 10.0 + startup_s,
    )
    assert rc == 3, stdout.decode(errors="replace")
    payload = _payload(stdout, rc)
    receipt = payload.get("coverage_receipt", payload)
    assert receipt.get("budget_exceeded") is True and receipt.get("status") == "partial_budget_exceeded", payload
    assert 0 <= receipt["completed_candidates"] < receipt["total_candidates"] == 48
    assert float(receipt["budget_s"]) == pytest.approx(budget_s)

    # Also verify BoundedMapPool honors tight deadlines without hanging.
    deadline = Deadline.from_timeout(0.05)
    with mapreduce.BoundedMapPool(granted_workers=1, deadline=deadline) as pool:
        partial = pool.map_ordered(
            lambda idx: (time.sleep(0.04), idx)[1],
            list(range(10)),
            deadline=deadline,
            allow_partial_on_deadline=True,
        )
    assert partial.budget_exceeded is True
    assert 0 <= partial.completed < partial.total == 10


def test_b4_13_4_preflight_eta_offload_recommended_gate(sweep_args, short_tempdir):
    from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission

    pressured = mapreduce.HostMemoryTelemetry(16.0, 2.1, 8.0, 6.4, 80.0, "swap", "critical")
    admission = evaluate_preflight_admission(
        "sweep", candidate_count=48, safe_workers=1, c11_active=False, telemetry=pressured,
    )
    assert admission.status == "local_compute_insufficient"
    assert admission.decision == "offload_recommended"
    assert (admission.available_ram_gib, admission.swap_used_pct) == (2.1, 80.0)
    assert admission.safe_workers == 1 and admission.c11_active is False and admission.candidate_count == 48
    assert admission.estimated_local_eta_s > 120.0
    assert mapreduce.resolve_max_tasks_per_child(pressured) == 16
    actions = " ".join(admission.recommended_actions).lower()
    assert all(action in actions for action in (
        "--target auto", "mindie sim build-accel", "narrow the search space", "--allow-slow-local",
    ))

    admitted = evaluate_preflight_admission(
        "sweep", candidate_count=48, safe_workers=1, c11_active=False,
        telemetry=pressured, allow_slow_local=True, budget_s=0.05,
    )
    assert admitted.ok is True and admitted.decision == "local_admitted"

    rc, stdout, _, _ = _run_cli(
        (*sweep_args, "--allow-slow-local", "--budget-s", "0.000001"), short_tempdir, 15.0,
    )
    assert rc == 3, stdout.decode(errors="replace")
    receipt = _payload(stdout, rc)
    assert receipt.get("decision") != "offload_recommended", receipt
    assert receipt.get("coverage_receipt", {}).get("budget_exceeded") is True, receipt


def test_b4_13_5_live_stderr_heartbeats_zero_stdout_pollution(sweep_args, short_tempdir):
    # Verify real SimHeartbeatEmitter emits monotonic NDJSON heartbeats on stderr without stdout pollution.
    hb_script = (
        "import json, sys, time; "
        "from mindie_agent.core.dfx_progress import SimHeartbeatEmitter; "
        "hb = SimHeartbeatEmitter('sweep', total=48, active_workers=1, c11_active=False, heartbeat_interval_s=0.05); "
        "hb.__enter__(); "
        "hb.update(0, 48, 1); time.sleep(0.35); "
        "hb.update(24, 48, 1); time.sleep(0.35); "
        "hb.update(48, 48, 1); time.sleep(0.2); "
        "hb.__exit__(None, None, None); "
        "sys.stdout.write(json.dumps({'schema': 'mindie.result/1', 'exit_code': 0, 'is_error': False, 'payload': {'candidates': 48}}) + '\\n')"
    )
    started = time.monotonic()
    res = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", hb_script),
        cwd=str(ROOT),
        env_overrides=_environment(short_tempdir),
        deadline=Deadline.from_timeout(15.0),
    ))
    assert res.exit_code == 0, res.stderr.decode(errors="replace")
    stderr_lines = res.stderr.splitlines()
    rows = [json.loads(line) for line in stderr_lines if HEARTBEAT_SCHEMA.encode() in line]
    assert len(rows) >= 2, stderr_lines
    for row in rows:
        assert row.keys() >= HEARTBEAT_FIELDS and row["schema"] == HEARTBEAT_SCHEMA
        assert row["stage"] == "sweep" and row["c11_active"] is False
        assert 0 <= row["completed"] <= row["total"] == 48
        assert row["active_workers"] >= 0 and row["rss_mb"] >= 0 and (row["eta_s"] is None or row["eta_s"] >= 0)
    for field in ("completed", "elapsed_s", "heartbeat_ts"):
        values = [row[field] for row in rows]
        assert values == sorted(values), (field, values)
    assert HEARTBEAT_SCHEMA.encode() not in res.stdout and b'"heartbeat_ts"' not in res.stdout
    assert _payload(res.stdout, 0)["candidates"] == 48

    # Also verify real clean-sheet CLI sweep keeps stdout pure JSON.
    rc, stdout, _, _ = _run_cli(
        (*sweep_args, "--allow-slow-local", "--budget-s", "0.000001"),
        short_tempdir, max(8.0, 4.0 + _measure_cli_startup_s(short_tempdir)),
    )
    assert rc == 3, stdout.decode(errors="replace")
    payload = _payload(stdout, rc)
    assert HEARTBEAT_SCHEMA.encode() not in stdout and b'"heartbeat_ts"' not in stdout
    assert payload["coverage_receipt"]["budget_exceeded"] is True
    assert time.monotonic() - started < 20.0


if __name__ == "__main__":
    _run_orphan_parent(*sys.argv[1:])
