# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live progress exercised through subprocesses and the real remote job RPC."""

from __future__ import annotations

import ctypes
import json
import os
import shlex
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
from mindie_agent.core import dfx_progress
from mindie_agent.core.dfx_progress import (
    ProgressSnapshot,
    ProgressTracker,
    SimHeartbeatEmitter,
    collect_rank_heartbeats,
    emit_sim_heartbeat,
    inspect_run_status,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.remote.api import JobAction, RemoteBashRequest, RemoteJobRequest, TargetSpec
from mindie_agent.remote.ops_exec import remote_bash, remote_job
from tests.remote.test_remote_ops import isolated_env as isolated_env
from tests.remote.test_remote_ops import local_worker_pool as local_worker_pool

pytestmark = pytest.mark.tier1
_REPO = Path(__file__).resolve().parents[2]
_DFX_ENV = ("MINDIE_DFX_DIR", "MINDIE_DFX_TRACE", "MINDIE_DFX_TRACE_PROTOCOL", "MINDIE_DFX_PROGRESS",
            "MINDIE_DFX_STALL_THRESHOLD_S", "MINDIE_DFX_HEARTBEAT_INTERVAL_S", "MINDIE_OUTPUT_FORMAT")


@pytest.mark.parametrize(("status", "expected"), ((0, (64.0, 24.0)), (4, (512.0, 512.0))))
def test_darwin_rss_samples_resident_size_and_falls_back_on_mach_error(monkeypatch, status, expected):
    mib = 1024 * 1024
    resident_sizes = iter((64 * mib, 24 * mib))

    def task_info(task, flavor, words, count):
        assert (task.value, flavor, count._obj.value) == (7, 20, 12)
        info = ctypes.cast(words, ctypes.POINTER(dfx_progress._MachTaskBasicInfo)).contents
        info.resident_size = next(resident_sizes)
        info.resident_size_max = 512 * mib
        return status

    resource = SimpleNamespace(
        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=512 * mib),
    )
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "darwin")
        patch.setattr(ctypes, "CDLL", lambda _: SimpleNamespace(task_info=task_info))
        patch.setattr(ctypes.c_uint32, "in_dll", lambda *_: ctypes.c_uint32(7))
        patch.setitem(sys.modules, "resource", resource)
        assert (dfx_progress._current_rss_mb(), dfx_progress._current_rss_mb()) == expected


def test_sim_heartbeat_sidecar_with_legacy_status_reader(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "0.01")
    directory = tmp_path / ".mindie_dfx"
    with SimHeartbeatEmitter("evaluate_cases", out_dir=tmp_path, total=4, c11_active=False) as heartbeat:
        heartbeat.update(1, 4, 2)
        _wait_for(lambda: inspect_run_status(directory)["heartbeat_seq"] >= 2)
        heartbeat.update(4, 4, 2)
    final = inspect_run_status(directory)
    assert final["schema"] == "mindie-dfx-progress/1"
    assert final["state"] == "completed"
    assert final["heartbeat_interval_s"] == 0.1
    assert (final["items_done"], final["items_total"]) == (4, 4)
    assert (final["active_workers"], final["c11_active"]) == (2, False)
    events = [event for event in final["tail_events"] if event["event"] == "heartbeat"]
    streams = capsys.readouterr()
    assert streams.out == ""
    rows = [json.loads(line) for line in streams.err.splitlines()]
    assert len(rows) == len(events) >= 2
    for row, event in zip(rows, events, strict=True):
        assert {key: event[key] for key in row} == row


@pytest.mark.parametrize("quiet", [True, False])
def test_sim_heartbeat_opt_out(monkeypatch, tmp_path, capsys, quiet):
    if not quiet:
        monkeypatch.setenv("MINDIE_DFX_HEARTBEAT", "0")
    with SimHeartbeatEmitter("evaluate_cases", quiet=quiet, dfx_dir=tmp_path / "dfx") as heartbeat:
        heartbeat.update(1, 2, 1)
        assert heartbeat._thread is None
    snapshot = ProgressSnapshot(run_id="run", domain="sim", command="sweep", pid=os.getpid())
    emit_sim_heartbeat(snapshot, quiet=quiet)
    assert (snapshot.active_workers, snapshot.rss_mb, snapshot.c11_active) == (1, 0.0, None)
    assert capsys.readouterr() == ("", "")
    assert not (tmp_path / "dfx").exists()


@pytest.mark.parametrize(("requested", "expected"), [(0.1, 5.0), (7.0, 7.0), (20.0, 10.0)])
def test_sim_heartbeat_production_cadence(requested, expected):
    heartbeat = SimHeartbeatEmitter("evaluate_cases", quiet=True, heartbeat_interval_s=requested)
    assert heartbeat._status.heartbeat_interval_s == expected


def test_corrupt_rank_heartbeat_is_reported(tmp_path, caplog):
    (tmp_path / "rank_0.json").write_text("{", encoding="utf-8")
    assert collect_rank_heartbeats(tmp_path) == ()
    assert "Invalid rank heartbeat JSON" in caplog.text
    assert "rank_0.json" in caplog.text


def _cli(*args: str, env: tuple[tuple[str, str], ...] = ()):
    return run_owned(ProcessSpec(
        (sys.executable, "-m", "mindie_agent", *map(str, args)),
        cwd=_REPO, deadline=Deadline.from_timeout(45), env_unset=_DFX_ENV, env_overrides=env,
    ))


def _wait_for(check):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(.02)
    pytest.fail("Timed out waiting for the DFX condition")


@pytest.mark.case_timeout(60)
def test_sim_study_live_heartbeat_and_stage_timings(tmp_path):
    model = _REPO / "tests/sim/fixtures/hf-standard-families/deepseek-v2-lite.json"
    case_path = tmp_path / "case.json"
    composed = _cli("sim", "compose", "--model", model, "--hardware", "a3", "--layers", "4", "--prompt-tokens", "128",
                    "--output-tokens", "8", "--output", case_path, "--json")
    assert composed.exit_code == 0, (composed.stdout, composed.stderr)
    assert json.loads(composed.stdout)["schema"] == "mindie.result/1"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    manifest = tmp_path / "study.json"
    candidates = [{"id": f"candidate-{i}", "case": case} for i in range(4)]
    probes = [{"id": f"decode-{i}", "phase": "decode", "tokens": 1, "context": 128 * (i + 1)} for i in range(3)]
    manifest.write_text(json.dumps({"candidates": candidates, "probes": probes}), encoding="utf-8")
    directory = tmp_path / "dfx"
    env = (("MINDIE_DFX_DIR", str(directory)), ("MINDIE_DFX_HEARTBEAT_INTERVAL_S", ".05"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        command = executor.submit(_cli, "sim", "study", manifest, "--json", env=env)
        def live_status():
            if (directory / "status.json").exists():
                return inspect_run_status(directory, tail_events=0)
            if command.done():
                result = command.result()
                pytest.fail(f"Sim study exited before publishing DFX: {result.stdout[:1000]!r} {result.stderr!r}")
            return None

        assert _wait_for(live_status)["classification"] == "running_active"
        result = command.result()
    assert result.exit_code == 0, (result.stdout[:1000], result.stderr)
    assert result.stderr == b""
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "mindie.result/1"
    receipt = envelope["payload"]
    assert receipt["schema"] == "mindie-sim.study/1"
    evaluation_count = len(candidates) * len(probes)
    assert receipt["summary"]["modeled"] == evaluation_count, receipt["evaluations"][:1]
    timings = receipt["dfx_stage_timings_ms"]
    assert set(timings) >= {"load_model", "build_topology", "lower_subgraph", "evaluate_cases", "rank_pareto", "materialize_receipt"}
    assert timings["evaluate_cases"] > 0
    result = inspect_run_status(directory, tail_events=1000)
    assert result["classification"] == "completed"
    assert result["heartbeat_seq"] > 0
    events = result["tail_events"]
    assert any(event["event"] == "heartbeat" and event["stage"] in {"lower_subgraph", "evaluate_cases"} for event in events)
    items = [event for event in events if event["event"] == "item_done"]
    assert [event["items_done"] for event in items] == list(range(1, evaluation_count + 1))
    assert items[-1]["current_item"] == f"{candidates[-1]['id']}/{probes[-1]['id']}"
    assert events[-1]["event"] == "completed"


def test_multirank_stall_points_at_the_waiting_rank(tmp_path):
    code = """
import sys, time
from pathlib import Path
from mindie_agent.core.dfx_progress import RankHeartbeat, write_rank_heartbeat
rank, directory = int(sys.argv[1]), Path(sys.argv[2])
blocked = rank == 2
write_rank_heartbeat(directory, RankHeartbeat(rank, 'hccl_barrier_wait' if blocked else 'acked',
    'moe_a2a', 2, 'ep4' if blocked else '', rank, time.time(), 'ep4'))
if blocked:
    while not (directory / 'release').exists():
        time.sleep(.02)
    write_rank_heartbeat(directory, RankHeartbeat(rank, 'acked', 'moe_a2a', 2, '', rank, time.time(), 'ep4'))
"""
    with ProgressTracker("profiler", "bench.run-plan", dfx_dir=tmp_path,
                         heartbeat_interval_s=.05, stall_threshold_s=.4) as progress, ExitStack() as jobs:
        progress.stage("hccl_barrier_wait", item="moe_a2a", items_total=2)
        ranks = [jobs.enter_context(spawn_owned(SpawnSpec((sys.executable, "-c", code, str(rank), str(tmp_path)),
                                                         cwd=_REPO))) for rank in range(4)]
        _wait_for(lambda: len(list(tmp_path.glob("rank_*.json"))) == 4)

        def stalled():
            current = inspect_run_status(tmp_path, tail_events=100)
            return current if current["classification"] == "stalled" and current["stall_suspected"] else None

        result = _wait_for(stalled)
        diagnosis = result["stall_diagnosis"]
        assert 'rank=2 waiting_on_group="ep4" case=moe_a2a op=2 last_ack_age_s=' in diagnosis
        assert "acked ranks=[0, 1, 3]" in diagnosis
        assert ranks[2].poll() is None
        time.sleep(.15)
        events = inspect_run_status(tmp_path, tail_events=100)["tail_events"]
        assert sum(event["event"] == "stall_warning" for event in events) == 1
        assert any(event["event"] == "rank_update" for event in events)
        (tmp_path / "release").touch()
        assert ranks[2].wait(timeout=3) == 0
        progress.advance(item="moe_a2a")
        assert inspect_run_status(tmp_path)["classification"] == "running_active"
    assert not any(thread.name == "mindie-dfx-heartbeat" for thread in threading.enumerate())


def test_dead_run_and_dfx_status_cli(tmp_path):
    code = """
import os, sys
from mindie_agent.core.dfx_progress import ProgressTracker
with ProgressTracker('sim', 'solve', dfx_dir=sys.argv[1]) as progress:
    progress.stage('evaluate_cases', item='tp8_b64', items_total=12)
    os._exit(19)
"""
    result = run_owned(ProcessSpec((sys.executable, "-c", code, str(tmp_path)),
                                   cwd=_REPO, deadline=Deadline.from_timeout(10)))
    assert result.exit_code == 19
    status = inspect_run_status(tmp_path)
    assert status["state"] == "running"
    assert status["classification"] == "dead_without_exit"
    assert "crash" in status["next_action"]
    cli = _cli("dfx", "status", "--path", tmp_path, "--tail", "1", "--json")
    assert cli.exit_code == 0, cli.stdout
    assert cli.stderr == b""
    receipt = json.loads(cli.stdout)
    assert receipt["classification"] == "dead_without_exit"
    assert receipt["current_item"] == "tp8_b64"
    assert [event["event"] for event in receipt["tail_events"]] == ["stage_start"]


@pytest.mark.skipif(sys.platform != "linux", reason="subreaper and job PID probes require /proc")
def test_remote_job_status_reads_job_directory_and_worker_env(local_worker_pool, isolated_env):
    pool, _, workspace = local_worker_pool
    directory = workspace / "dfx"
    release = workspace / "release"
    code = """
import sys, time
from pathlib import Path
from mindie_agent.core.dfx_progress import ProgressTracker
with ProgressTracker('sim', 'solve', heartbeat_interval_s=.05) as progress:
    progress.stage('evaluate_cases', item='tp8', items_total=4)
    progress.advance(item='tp4')
    while not Path(sys.argv[1]).exists():
        time.sleep(.02)
"""
    target = TargetSpec(host="127.0.0.1", port=2222, user="tester", root=str(workspace))
    command = "exec " + shlex.join(("env", f"MINDIE_DFX_DIR={directory}", f"PYTHONPATH={_REPO}", sys.executable, "-c", code, str(release)))
    options = dict(pool=pool, state_dir=isolated_env / "state" / "remote-dev",
                   subreaper_run_dir=os.environ["MINDIE_SUBREAPER_RUN_DIR"],
                   subreaper_jobs_dir=str(isolated_env / "jobs"))
    started = remote_bash(RemoteBashRequest(command=command, target=f"tester@127.0.0.1:2222:{workspace}",
                                          cwd=str(workspace), yield_ms=0), **options)
    assert started.payload and started.payload["mode"] == "background", started
    job_id = started.payload["job_id"]
    request = RemoteJobRequest(action=JobAction.STATUS, target=target, job_id=job_id)
    try:
        def has_progress():
            if (directory / "status.json").exists():
                return inspect_run_status(directory, tail_events=0)["items_done"] == 1
            return False

        _wait_for(has_progress)
        live = remote_job(request, **options)
        assert live.payload and live.payload["dfx_status"]["classification"] == "running_active", live
        dfx = live.payload["dfx_status"]
        assert (dfx["stage"], dfx["items_done"], dfx["items_total"]) == ("evaluate_cases", 1, 4)
        release.touch()
        _wait_for(lambda: inspect_run_status(directory, tail_events=0)["classification"] == "completed")
        shutil.copytree(directory, isolated_env / "jobs" / job_id / ".mindie_dfx")
        completed = remote_job(request, **options)
        assert completed.payload and completed.payload["dfx_status"]["classification"] == "completed", completed
    finally:
        release.touch()


def test_profiler_analyze_advances_real_rank_csv_sources(tmp_path):
    root = tmp_path / "capture"
    for rank in (0, 1):
        rank_dir = root / f"rank_{rank}"
        rank_dir.mkdir(parents=True)
        (rank_dir / "kernel_details.csv").write_text(
            "Name,Start Time(us),Duration(us),Task Type\nMatMul,10,3,AI_CORE\n", encoding="utf-8",
        )
    output = tmp_path / "report.json"
    prof = _cli("profiler", "analyze", "--root", root, "--source", "csv", "--full-range", "--output", output, "--json")
    assert prof.exit_code == 0, (prof.stdout, prof.stderr)
    assert prof.stderr == b""
    assert json.loads(output.read_text())["step_accounting"]["rank_scope"]
    status = inspect_run_status(tmp_path, tail_events=100)
    assert status["domain"] == "profiler" and status["classification"] == "completed"
    events = status["tail_events"]
    assert [event["stage"] for event in events if event["event"] == "stage_start"] == [
        "discover", "parse_kernels", "align_topology", "build_report",
    ]
    assert {event["current_item"] for event in events if event["event"] == "item_done"} == {"rank_0", "rank_1"}



def test_dfx_help_and_schema_leave_artifacts_uncreated(tmp_path):
    directory = tmp_path / "dfx"
    env = (("MINDIE_DFX_DIR", str(directory)),)
    for args in (("--help",), ("dfx", "--help"), ("dfx", "status", "--schema"), ("sim", "--schema"), ("profiler", "--schema")):
        result = _cli(*args, env=env)
        assert result.exit_code == 0, (args, result.stdout, result.stderr)
        assert result.stderr == b""
    assert not directory.exists()


def test_running_slow_and_failed_status(tmp_path):
    with pytest.raises(ValueError, match="lowering failed"), ProgressTracker(
        "sim", "optimize", dfx_dir=tmp_path, heartbeat_interval_s=.05, stall_threshold_s=1,
    ) as progress:
        progress.stage("lower_subgraph", item="tp8")
        _wait_for(lambda: inspect_run_status(tmp_path)["classification"] == "running_slow")
        raise ValueError("lowering failed")
    status = inspect_run_status(tmp_path)
    assert status["classification"] == "failed"
    assert status["error_summary"] == "ValueError: lowering failed"
    assert status["tail_events"][-1]["event"] == "failed"
