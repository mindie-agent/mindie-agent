# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Linux control-plane failure injection with real processes and local state."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import select
import signal
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import asdict, replace
from pathlib import Path
from textwrap import dedent
from threading import Event
from typing import TypeVar

import pytest
from mindie_agent.coord.host_queue_remote import HOST_QUEUE_PROTOCOL_VERSION, handle_request
from mindie_agent.core.dfx_progress import (
    ProgressSnapshot,
    RankHeartbeat,
    classify_snapshot,
    collect_rank_heartbeats,
    write_rank_heartbeat,
)
from mindie_agent.core.outcome import Deadline, OutcomeState, SubmissionState
from mindie_agent.core.process import OwnedProcess, ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction
from mindie_agent.remote.api import UncertainSubmissionError
from mindie_agent.remote.ssh_pool import RpcConnection
from mindie_agent.workflows.api import (
    ArtifactRecord,
    CampaignLockedError,
    CampaignSpec,
    CampaignState,
    UnitContext,
    UnitExecutionResult,
    UnitRecord,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

pytestmark = [
    pytest.mark.tier1,
    pytest.mark.skipif(sys.platform != "linux", reason="requires Linux signals and /proc"),
]

_T = TypeVar("_T")
_READY_TIMEOUT = 3.0
_IDLE = "from threading import Event; Event().wait(8)"


@pytest.fixture(autouse=True)
def _isolate_chaos_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in tuple(os.environ):
        if key.startswith(("MINDIE_", "XDG_")):
            monkeypatch.delenv(key)
    paths = {
        "HOME": "home",
        "MINDIE_CONFIG_HOME": "config",
        "MINDIE_DATA_HOME": "data",
        "MINDIE_CACHE_HOME": "cache",
        "MINDIE_DFX_DIR": "dfx",
        "XDG_CONFIG_HOME": "xdg-config",
        "XDG_CONFIG_DIRS": "xdg-system-config",
        "XDG_DATA_HOME": "xdg-data",
        "XDG_DATA_DIRS": "xdg-system-data",
        "XDG_CACHE_HOME": "xdg-cache",
        "XDG_STATE_HOME": "xdg-state",
        "XDG_RUNTIME_DIR": "xdg-runtime",
        "TMPDIR": "tmp",
        "TMP": "tmp",
        "TEMP": "tmp",
    }
    for key, name in paths.items():
        path = tmp_path / name
        path.mkdir(mode=0o700, exist_ok=True)
        monkeypatch.setenv(key, str(path))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))


def _until(check: Callable[[], _T], timeout: float, description: str) -> _T:
    poll = Event()
    deadline = time.monotonic() + timeout
    while True:
        if result := check():
            return result
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"Timed out waiting for {description}"
        poll.wait(min(0.01, remaining))


def _proc_fields(pid: int) -> list[str]:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return []
    return stat.rsplit(")", 1)[1].split()


def _assert_reaped(pid: int) -> None:
    assert not (fields := _proc_fields(pid)), f"PID {pid} remains in /proc ({fields[0]})"
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def _assert_descendant_exited(pid: int) -> None:
    def exited() -> bool:
        fields = _proc_fields(pid)
        return not fields or fields[0] == "Z"

    _until(exited, 0.4, f"descendant {pid} to exit after its leader")


@contextmanager
def _adopt_for_cleanup(pid_file: Path) -> Iterator[None]:
    # Adopt orphans so the test can inspect and reap them even if WSL's PID 1 is slow.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    previous = ctypes.c_int()
    assert prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    try:
        yield
    finally:
        try:
            if pid_file.is_file():
                pid = int(pid_file.read_text(encoding="utf-8"))
                if _proc_fields(pid):
                    with suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                    _until(
                        lambda: os.waitpid(pid, os.WNOHANG)[0] == pid,
                        1.0,
                        f"adopted descendant {pid} to be reaped",
                    )
                _assert_reaped(pid)
        finally:
            assert prctl(36, previous.value, 0, 0, 0) == 0


def _python(source: str, *args: str) -> tuple[str, ...]:
    return (sys.executable, "-B", "-c", dedent(source), *args)


def _worker(function: Callable[..., None], *args: str) -> tuple[str, ...]:
    return _python(
        """
        import runpy
        import sys

        runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])
        """,
        str(Path(__file__).resolve()),
        function.__name__,
        *args,
    )


@contextmanager
def _child(argv: tuple[str, ...], cwd: Path) -> Iterator[OwnedProcess]:
    proc = spawn_owned(SpawnSpec(argv=argv, cwd=cwd))
    try:
        yield proc
    finally:
        try:
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=1.0)
        finally:
            proc.close()
        _assert_reaped(proc.pid)


def _read_child_line(proc: OwnedProcess) -> bytes:
    assert proc.stdout is not None
    ready, _, _ = select.select([proc.stdout], [], [], _READY_TIMEOUT)
    assert ready, f"PID {proc.pid} did not reach its checkpoint"
    line = proc.stdout.readline()
    if not line:
        proc.wait(timeout=1.0)
        assert proc.stderr is not None
        pytest.fail(f"PID {proc.pid} exited before its checkpoint: {proc.stderr.read().decode()}")
    return line


def _continue_child(proc: OwnedProcess) -> None:
    assert proc.stdin is not None
    proc.stdin.write(b"1")
    proc.stdin.flush()


def _kill_and_verify(proc: OwnedProcess) -> None:
    proc.send_signal(signal.SIGKILL)
    assert proc.wait(timeout=1.0) == -signal.SIGKILL
    _assert_reaped(proc.pid)


@pytest.mark.parametrize("close_stdio", [False, True], ids=["inherited-pipes", "closed-pipes"])
def test_run_owned_timeout_kills_process_tree(tmp_path: Path, close_stdio: bool) -> None:
    ready = tmp_path / "grandchild.pid"
    argv = _python(
        """
        import os
        import signal
        import sys
        from pathlib import Path
        from threading import Event

        if os.fork() == 0:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if sys.argv[2] == "True":
                os.closerange(0, 3)
            ready = Path(sys.argv[1])
            staging = ready.with_suffix(".tmp")
            staging.write_text(str(os.getpid()), encoding="utf-8")
            staging.replace(ready)
        Event().wait(8)
        """,
        str(ready),
        str(close_stdio),
    )
    with _adopt_for_cleanup(ready):
        started = time.monotonic()
        outcome = run_owned(
            ProcessSpec(
                argv=argv, cwd=tmp_path, deadline=Deadline.from_timeout(1.5, cleanup_grace_s=0.1)
            )
        )
        assert time.monotonic() - started < 3.0
        assert outcome.outcome is OutcomeState.FAILED
        assert outcome.timed_out and not outcome.cancelled
        assert outcome.exit_code in (-signal.SIGTERM, -signal.SIGKILL)
        assert outcome.pid is not None
        _assert_reaped(outcome.pid)
        assert ready.is_file(), "Grandchild never reached the SIGTERM-resistant checkpoint"
        _assert_descendant_exited(int(ready.read_text(encoding="utf-8")))


def test_rpc_worker_drop_returns_uncertain_and_kills_inflight_child(tmp_path: Path) -> None:
    ready = tmp_path / "rpc-child.pid"
    argv = (sys.executable, "-B", "-m", "mindie_agent.remote.rpc_worker")
    source = dedent(
        """
        import os
        from pathlib import Path
        from threading import Event

        ready = Path(ARGS["ready"])
        staging = ready.with_suffix(".tmp")
        staging.write_text(str(os.getpid()), encoding="utf-8")
        staging.replace(ready)
        Event().wait(8)
        """
    )
    with _adopt_for_cleanup(ready), _child(argv, tmp_path) as worker:
        assert worker.stdin is not None and worker.stdout is not None
        connection = RpcConnection(
            pool_key=("localhost", 22, "test", "host", None),
            stdin=worker.stdin,
            stdout=worker.stdout,
            stderr=worker.stderr,
            process=worker,
        )

        def drop_transport() -> None:
            _until(ready.is_file, _READY_TIMEOUT, "RPC child to start executing")
            _kill_and_verify(worker)

        try:
            connection.wait_ready(Deadline.from_timeout(_READY_TIMEOUT))
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=1) as executor:
                drop = executor.submit(drop_transport)
                with pytest.raises(UncertainSubmissionError) as broken:
                    connection.call_python(
                        source, args={"ready": str(ready)}, deadline=Deadline.from_timeout(4.0)
                    )
                drop.result(timeout=1.0)
            assert time.monotonic() - started < 4.0
            assert broken.value.code == "rpc_pipe_broken"
            assert broken.value.outcome is OutcomeState.UNKNOWN
            assert broken.value.submission_state is SubmissionState.UNCERTAIN
            assert connection.in_flight_count == 0
            assert not connection.is_alive
        finally:
            connection.close()
        _assert_descendant_exited(int(ready.read_text(encoding="utf-8")))


_CSV_HEADER = "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID\n"
_COMPLETE_ROW = "HcclAllReduce,AllReduce,COMMUNICATION,100,20,0,1\n"
_SHORT_TIMING = "HcclAllReduce,AllReduce,COMMUNICATION,130"
_SHORT_TAIL = "HcclAllReduce,AllReduce,COMMUNICATION,130,9000,0"
_CORRUPT_DURATION = "HcclAllReduce,AllReduce,COMMUNICATION,130,12ms,0,2\n"


def _write_capture(path: Path, text: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / "kernel_details.csv"
    csv_path.write_text(text, encoding="utf-8")
    return csv_path


def _analyze_capture(path: Path, *, jobs: int = 1) -> dict:
    from mindie_agent.profiler.analyze.analyze import analyze_profile

    return analyze_profile(path, source="csv", full_range=True, jobs=jobs, csv_timeout_s=1.0)


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("", "empty CSV"),
        ("Name,Duration(us)\nHcclAllReduce,20\n", "missing start_us"),
        ("Name,Start Time(us)\nHcclAllReduce,100\n", "missing duration_us or end_us"),
    ],
    ids=["zero-byte", "no-start", "no-duration"],
)
def test_csv_rejects_unusable_header(tmp_path: Path, content: str, error: str) -> None:
    from mindie_agent.profiler.sources.events import ProfilerSchemaError

    csv_path = _write_capture(tmp_path / "rank_0", content)
    with pytest.raises(ProfilerSchemaError) as rejected:
        _analyze_capture(csv_path)
    assert error in str(rejected.value)


@pytest.mark.parametrize(
    "damaged_row",
    [_SHORT_TIMING, _SHORT_TAIL, _CORRUPT_DURATION],
    ids=["truncated-timing", "truncated-after-duration", "corrupt-duration"],
)
def test_csv_bad_rows_are_excluded(tmp_path: Path, damaged_row: str) -> None:
    csv_path = _write_capture(tmp_path / "rank_0", _CSV_HEADER + _COMPLETE_ROW + damaged_row)
    report = _analyze_capture(csv_path)
    (read,) = (row for row in report["source_identity"]["query_timings"] if row["phase"] == "read")
    assert (read["rows_read"], read["rows_selected"], read["bad_rows"]) == (2, 1, 1)
    assert any(
        row["code"] == "bad_csv_rows" and row["scope"] == read["rank_id"]
        for row in report["limitations"]
    )
    (accounting,) = report["window_accounting"]
    assert accounting["event_count"] == 1
    assert accounting["observed_event_span_ms"] == pytest.approx(0.020)


def test_multirank_csv_reports_only_the_damaged_rank(tmp_path: Path) -> None:
    root = tmp_path / "capture"
    healthy = _CSV_HEADER + _COMPLETE_ROW
    _write_capture(root / "rank_0", healthy)
    _write_capture(root / "rank_1", healthy + _SHORT_TIMING)
    report = _analyze_capture(root, jobs=2)
    reads = {
        row["rank_id"]: (row["rows_read"], row["rows_selected"], row["bad_rows"])
        for row in report["source_identity"]["query_timings"]
        if row["phase"] == "read"
    }
    assert reads == {"rank_0": (1, 1, 0), "rank_1": (2, 1, 1)}
    assert {row["scope"] for row in report["limitations"] if row["code"] == "bad_csv_rows"} == {
        "rank_1"
    }
    assert all(row["comm_event_count"] == 1 for row in report["window_accounting"])
    cross_rank = report["step_accounting"]["cross_rank"]["straggler_and_link_attribution"]
    assert cross_rank["primary_straggler_rank_id"] is None
    assert cross_rank["primary_slow_link_ranks"] == []


def test_fresh_sibling_ack_does_not_mask_stalled_hccl_rank(tmp_path: Path) -> None:
    directory = tmp_path / "dfx"
    now = 1000.0
    status = asdict(
        ProgressSnapshot(
            run_id="hccl-test",
            domain="profiler",
            command="run-subgraph",
            pid=os.getpid(),
            stage="measure",
            last_advance_ts=now - 2,
            last_heartbeat_ts=now,
            stall_threshold_s=15,
        )
    )
    group = "all_reduce:0,1"
    completed = RankHeartbeat(0, "acked", "all_reduce", 3, "", 0, now - 20, group)
    waiting = RankHeartbeat(1, "device_wait", "all_reduce", 3, group, 1, now - 1, group)
    progressing = RankHeartbeat(2, "acked", "local_matmul", 7, "", 2, now - 1, "local")
    for rank in (completed, waiting, progressing):
        write_rank_heartbeat(directory, rank)
    healthy = classify_snapshot(status, collect_rank_heartbeats(directory), alive=True, now=now)
    assert healthy["classification"] == "running_active"
    assert not healthy["stall_suspected"]
    assert healthy["stall_diagnosis"] == ""

    write_rank_heartbeat(directory, replace(waiting, last_ack_ts=now - 20))
    stalled = classify_snapshot(status, collect_rank_heartbeats(directory), alive=True, now=now)
    assert stalled["classification"] == "stalled"
    assert stalled["stall_suspected"]
    assert "waiting ranks=[1]" in stalled["stall_diagnosis"]
    assert "rank=0" not in stalled["stall_diagnosis"]
    assert "rank=2" not in stalled["stall_diagnosis"]


class _ProbeRank:
    """Provide the probe supervisor's signal methods for an owned process."""

    def __init__(self, proc: OwnedProcess) -> None:
        self.pid = proc.pid
        self.poll = proc.poll
        self.wait = proc.wait
        self.proc = proc

    @property
    def returncode(self) -> int | None:
        return self.proc.returncode

    def terminate(self) -> None:
        self.proc.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.proc.send_signal(signal.SIGKILL)


def test_hccl_probe_timeout_reaps_only_the_hung_rank(tmp_path: Path) -> None:
    from mindie_agent.profiler.bench.fabric_probe_supervisor import supervise_probe_processes

    with ExitStack() as stack:
        healthy0 = stack.enter_context(_child(_python("pass"), tmp_path))
        hung = stack.enter_context(
            _child(
                _python(
                    """
            import signal
            from threading import Event

            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("waiting in collective", flush=True)
            Event().wait(8)
            """
                ),
                tmp_path,
            )
        )
        healthy2 = stack.enter_context(_child(_python("pass"), tmp_path))
        assert _read_child_line(hung).strip() == b"waiting in collective"
        assert healthy0.wait(timeout=1.0) == healthy2.wait(timeout=1.0) == 0
        assert hung.poll() is None
        ranks = [_ProbeRank(proc) for proc in (healthy0, hung, healthy2)]
        started = time.monotonic()
        result = supervise_probe_processes(ranks, wall_budget_s=1.0, poll_interval_s=0.01)
        assert time.monotonic() - started < 2.0
        assert result["status"] == "deadline_exceeded"
        assert result["exit_code"] != 0
        assert result["terminated_ranks"] == [1]
        assert result["exit_codes"] == {0: 0, 1: -signal.SIGKILL, 2: 0}
        for rank in ranks:
            _assert_reaped(rank.pid)


_CAMPAIGN = CampaignSpec(
    workflow_type=WorkflowType.CALIBRATE_STACK,
    campaign_id="chaos-resume",
    units=(WorkUnitSpec(unit_id="capture", stage_id="measure"),),
)
_JOB = "local-capture"
_RESULT = "capture complete\n"


def _crash_campaign(state_dir: str) -> None:
    def execute(ctx: UnitContext) -> UnitExecutionResult:
        ctx.register_pre_dispatch(remote_job_id=_JOB)
        (ctx.campaign_dir / "result.txt").write_text(_RESULT, encoding="utf-8")
        db = open_database(ctx.campaign_dir / "campaign.sqlite3")
        assert db is not None
        with closing(db), transaction(db, mode="IMMEDIATE"):
            db.execute(
                "UPDATE attempts SET error_message = ? WHERE attempt_id = ?",
                ("uncommitted write", ctx.attempt_id),
            )
            print(os.getpid(), flush=True)
            Event().wait(8)
            raise AssertionError("controller passed the crash checkpoint")

    CampaignKernel(state_dir).run(_CAMPAIGN, execute, install_signal_handlers=False)


def test_sigkill_campaign_releases_lock_and_adopts_committed_result(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    kernel = CampaignKernel(state_dir)
    campaign_dir = kernel.campaign_dir("chaos-resume")

    def reject_replay(ctx: UnitContext) -> UnitExecutionResult:
        pytest.fail(f"Unexpected replay of {ctx.unit_spec.unit_id}")

    with _child(_worker(_crash_campaign, str(state_dir)), tmp_path) as controller:
        assert int(_read_child_line(controller)) == controller.pid
        assert (campaign_dir / "campaign.sqlite3-wal").stat().st_size > 0
        with pytest.raises(CampaignLockedError):
            kernel.run(_CAMPAIGN, reject_replay, install_signal_handlers=False)
        _kill_and_verify(controller)

    crashed = kernel.inspect("chaos-resume")
    assert crashed["campaign"]["campaign_id"] == "chaos-resume"
    # Inspection detects the dead local controller without mutating its in-flight attempt.
    assert crashed["campaign"]["state"] == "PARTIAL"
    assert crashed["campaign"]["lease_status"] == "expired"
    (stale,) = crashed["units"][0]["attempts"]
    assert stale["state"] == "RUNNING" and stale["submission_state"] == "in_flight"
    assert stale["remote_job_id"] == _JOB
    assert stale["error_message"] is None
    result = campaign_dir / "result.txt"

    def reconcile(unit: UnitRecord) -> UnitExecutionResult:
        assert unit.submission_state == "in_flight" and unit.remote_job_id == _JOB
        assert result.read_text(encoding="utf-8") == _RESULT
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(ArtifactRecord(name="capture", path=str(result), kind="unit_report"),),
            remote_job_id=_JOB,
        )

    started = time.monotonic()
    resumed = kernel.run(
        _CAMPAIGN, reject_replay, reconcile_running_hook=reconcile, install_signal_handlers=False
    )
    assert time.monotonic() - started < 4.0
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.counts["succeeded"] == 1
    final = kernel.inspect("chaos-resume")
    assert final["campaign"]["campaign_id"] == "chaos-resume"
    assert final["campaign"]["state"] == "SUCCEEDED"
    (unit,) = final["units"]
    (attempt,) = unit["attempts"]
    assert unit["state"] == "SUCCEEDED"
    assert attempt["state"] == "ADOPTED_SUCCEEDED"
    assert attempt["submission_state"] == "committed"
    assert attempt["remote_job_id"] == _JOB
    assert attempt["error_message"] is None
    (artifact,) = unit["artifacts"]
    assert artifact["path"] == str(result)
    assert artifact["sha256"] == hashlib.sha256(_RESULT.encode()).hexdigest()
    db = open_database(
        campaign_dir / "campaign.sqlite3", policy=SqlitePolicy(create=False, readonly=True)
    )
    assert db is not None
    with closing(db):
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


_NPU_SMI = """\
| Chip | Bus-Id       | AICore(%) HBM-Usage(MB) |
+======+==============+=======================+
| 0 910B3 | OK           | 90.0 40 0 / 0      |
| 0       | 0000:01:00.0 | 0 1200 / 65536    |
"""
_PORT = 31000


def _queue(state_dir: str, action: str, *, now: float | None = None, **fields: object) -> dict:
    return handle_request(
        {
            "protocol_version": HOST_QUEUE_PROTOCOL_VERSION,
            "host_state_dir": state_dir,
            "budget_s": 1.0,
            "action": action,
            **fields,
        },
        now=now,
        npu_smi_text=_NPU_SMI,
        listening_ports=(),
    )


def _submit(state_dir: str, lease_id: str, *, now: float | None = None) -> dict:
    response = _queue(
        state_dir,
        "submit-acquire",
        now=now,
        lease_id=lease_id,
        owner=lease_id,
        mode="exclusive",
        requested_devices=[0],
        requested_ports=[_PORT],
        heartbeat_ttl_s=60.0,
    )
    assert response["ok"], response
    return response["lease"]


def _lease_rows(state_dir: str) -> dict[str, dict]:
    status = _queue(state_dir, "status")
    assert status["ok"], status
    return {lease["lease_id"]: lease for lease in status["leases"]}


def _activate_holder(state_dir: str, start_at: str = "1000") -> None:
    pid = os.getpid()
    now = float(start_at)
    lease = _submit(state_dir, "crashed-holder", now=now)
    assert lease["state"] == "active"
    epoch = _queue(state_dir, "status")["coordination_epoch"]
    response = _queue(
        state_dir,
        "anchor",
        now=now + 1,
        expected_epoch=epoch,
        lease_id=lease["lease_id"],
        fence_token=lease["fence_token"],
        anchor={
            "host_pid": pid,
            "start_ticks": int(_proc_fields(pid)[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip(),
        },
    )
    assert response["ok"], response
    print(json.dumps(response["lease"]), flush=True)
    Event().wait(8)
    raise AssertionError("lease holder passed the crash checkpoint")


@pytest.mark.parametrize("observe_live_expiry", [False, True], ids=["expired", "orphaned-busy"])
def test_hostqueue_reclaims_expired_lease_after_holder_sigkill(
    tmp_path: Path, observe_live_expiry: bool
) -> None:
    state_dir = str(tmp_path / "coord" / "host")
    with _child(_worker(_activate_holder, state_dir), tmp_path) as holder:
        stale = json.loads(_read_child_line(holder))
        expiry = stale["expires_at"]
        queued = _submit(state_dir, "successor", now=expiry - 1)
        assert queued["state"] == "queued" and queued["fence_token"] == 0
        if observe_live_expiry:
            live = _queue(state_dir, "housekeep", now=expiry + 1)
            assert live["ok"] and live["activated_leases"] == []
            assert _lease_rows(state_dir)["crashed-holder"]["state"] == "orphaned_busy"
        _kill_and_verify(holder)

    recovered = _queue(state_dir, "housekeep", now=expiry + 2)
    assert recovered["ok"] and recovered["activated_leases"] == ["successor"]
    rows = _lease_rows(state_dir)
    old, successor = rows["crashed-holder"], rows["successor"]
    assert old["state"] == ("released" if observe_live_expiry else "expired")
    assert old["service_ports"] == []
    assert successor["state"] == "active"
    assert successor["allowed_phy_ids"] == [0] and successor["service_ports"] == [_PORT]
    assert successor["fence_token"] > stale["fence_token"] > 0
    epoch = _queue(state_dir, "status")["coordination_epoch"]
    for lease_id in ("crashed-holder", "successor"):
        heartbeat = _queue(
            state_dir,
            "heartbeat",
            now=expiry + 3,
            expected_epoch=epoch,
            lease_id=lease_id,
            fence_token=stale["fence_token"],
        )
        assert not heartbeat["ok"] and heartbeat["error_code"] == "fence_mismatch"


def test_hostqueue_stale_release_cannot_free_a_live_orphan(tmp_path: Path) -> None:
    state_dir = str(tmp_path / "coord" / "host")
    previous = _submit(state_dir, "crashed-holder", now=1000)
    epoch = _queue(state_dir, "status")["coordination_epoch"]
    released = _queue(
        state_dir,
        "release",
        now=1001,
        lease_id=previous["lease_id"],
        fence_token=previous["fence_token"],
        expected_epoch=epoch,
        quiet=True,
    )
    assert released["ok"] and released["lease"]["state"] == "released"
    # The wire protocol permits the same explicit lease ID again after terminal pruning.
    pruned_at = 1002 + 7 * 86400
    assert _queue(state_dir, "housekeep", now=pruned_at)["ok"]
    assert not _lease_rows(state_dir)
    argv = _worker(_activate_holder, state_dir, str(pruned_at + 1))
    with _child(argv, tmp_path) as holder:
        current = json.loads(_read_child_line(holder))
        assert current["lease_id"] == previous["lease_id"]
        assert current["fence_token"] > previous["fence_token"]
        expiry = current["expires_at"]
        assert _queue(state_dir, "housekeep", now=expiry + 1)["ok"]
        assert _lease_rows(state_dir)[current["lease_id"]]["state"] == "orphaned_busy"
        delayed = _queue(
            state_dir,
            "release",
            now=expiry + 2,
            lease_id=previous["lease_id"],
            fence_token=previous["fence_token"],
            expected_epoch=epoch,
            quiet=True,
        )
        contender = _submit(state_dir, "contender", now=expiry + 3)
        assert holder.poll() is None
        assert contender["state"] == "queued", f"Double grant while the old holder lives: {delayed}"
        assert not delayed["ok"] and delayed["error_code"] == "fence_mismatch"
        _kill_and_verify(holder)


def _contend_for_lease(state_dir: str, lease_id: str) -> None:
    print(os.getpid(), flush=True)
    assert sys.stdin.buffer.read(1) == b"1"
    submitted = _submit(state_dir, lease_id)
    print(json.dumps(submitted), flush=True)
    assert sys.stdin.buffer.read(1) == b"1"

    def active_lease() -> dict | None:
        lease = _lease_rows(state_dir)[lease_id]
        return lease if lease["state"] == "active" else None

    active = _until(active_lease, _READY_TIMEOUT, f"{lease_id} to be granted")
    assert active is not None
    assert active["allowed_phy_ids"] == [0] and active["service_ports"] == [_PORT]
    token = active["fence_token"]
    epoch = _queue(state_dir, "status")["coordination_epoch"]
    renewed = _queue(state_dir, "heartbeat", lease_id=lease_id, fence_token=token, expected_epoch=epoch)
    assert renewed["ok"], renewed
    assert renewed["lease"]["state"] == "active" and renewed["lease"]["fence_token"] == token
    assert renewed["lease"]["expires_at"] > active["expires_at"]
    released = _queue(state_dir, "release", lease_id=lease_id, fence_token=token, expected_epoch=epoch)
    assert released["ok"], released
    assert released["lease"]["state"] == "released"
    print(token, flush=True)


def test_hostqueue_contended_grants_are_exclusive_and_fenced(tmp_path: Path) -> None:
    state_dir = str(tmp_path / "coord" / "host")
    # Start with an initialized WAL DB so this tests contention on lease operations.
    assert _queue(state_dir, "housekeep")["ok"]
    lease_ids = ("worker-a", "worker-b", "worker-c")
    with ExitStack() as stack:
        procs = [
            stack.enter_context(_child(_worker(_contend_for_lease, state_dir, lease_id), tmp_path))
            for lease_id in lease_ids
        ]
        for proc in procs:
            assert int(_read_child_line(proc)) == proc.pid
        for proc in procs:
            _continue_child(proc)
        submitted = [json.loads(_read_child_line(proc)) for proc in procs]
        assert sorted(row["state"] for row in submitted) == ["active", "queued", "queued"]
        (active,) = (row for row in submitted if row["state"] == "active")
        assert _queue(state_dir, "status")["ports"] == [
            {"port": _PORT, "lease_id": active["lease_id"]}
        ]
        started = time.monotonic()
        for proc in procs:
            _continue_child(proc)
        for proc in procs:
            assert proc.wait(timeout=max(0.0, 4.0 - (time.monotonic() - started))) == 0
            _assert_reaped(proc.pid)
        tokens = [int(_read_child_line(proc)) for proc in procs]

    db = open_database(
        Path(state_dir) / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True)
    )
    with closing(db):
        assert db.execute("SELECT min_protocol_version FROM meta WHERE id = 1").fetchone() == (2,)
        events = db.execute(
            "SELECT action, lease_id, detail_json FROM events "
            "WHERE action IN ('activated', 'released') ORDER BY seq"
        ).fetchall()
    assert [action for action, _, _ in events] == ["activated", "released"] * len(lease_ids)
    grants = events[::2]
    assert [lease for _, lease, _ in grants] == [lease for _, lease, _ in events[1::2]]
    assert {lease for _, lease, _ in grants} == set(lease_ids)
    fences = [json.loads(detail)["fence"] for _, _, detail in grants]
    assert all(left < right for left, right in zip(fences[:-1], fences[1:], strict=True))
    assert fences == sorted(tokens)
    final = _queue(state_dir, "status")
    assert final["ports"] == []
    assert {row["state"] for row in final["leases"]} == {"released"}
