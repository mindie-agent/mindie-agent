# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live progress artifacts for long-running sim and profiler commands."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Final, Literal, Protocol, Self, TextIO, TypeVar, cast
from uuid import uuid4

from mindie_agent.core.cli_kit import scan_cli_modes
from mindie_agent.core.io import atomic_write_text, read_text_utf8_sig
from mindie_agent.core.platform import _WINDOWS_CTYPES, _native_pointer, _NativeFunction
from mindie_agent.core.process import pid_is_alive, pid_start_token

SCHEMA: Final = "mindie-dfx-progress/1"
SIM_HEARTBEAT_SCHEMA = "mindie-sim-heartbeat/1"
_DEFAULT_HEARTBEAT_INTERVAL_S = 5.0
_MAX_HEARTBEAT_INTERVAL_S = 10.0
_MIN_ENV_HEARTBEAT_INTERVAL_S = 0.1
_BYTES_PER_MIB = 1024 * 1024
_MACH_TASK_BASIC_INFO = 20
_KERN_SUCCESS = 0
_LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class StageTiming:
    stage: str
    started_at: float
    finished_at: float | None
    duration_ms: float
    items_done: int
    items_total: int | None


@dataclass(frozen=True, slots=True)
class RankHeartbeat:
    rank: int
    phase: str
    case_id: str
    op_index: int | None
    waiting_on_group: str
    device_id: int | None
    last_ack_ts: float
    detail: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ProgressSnapshot:
    run_id: str
    domain: Literal["sim", "profiler"]
    command: str
    pid: int
    schema: Literal["mindie-dfx-progress/1"] = SCHEMA
    pid_start_token: str | None = None
    state: Literal["running", "completed", "failed"] = "running"
    stage: str = ""
    current_item: str = ""
    items_done: int = 0
    items_total: int | None = None
    elapsed_s: float = 0.0
    stage_elapsed_s: float = 0.0
    last_advance_ts: float = 0.0
    last_heartbeat_ts: float = 0.0
    heartbeat_seq: int = 0
    heartbeat_interval_s: float = 5.0
    stall_threshold_s: float = 30.0
    stall_suspected: bool = False
    stall_diagnosis: str = ""
    eta_s: float | None = None
    stage_timings: tuple[StageTiming, ...] = ()
    rank_states: tuple[RankHeartbeat, ...] = ()
    error_summary: str = ""
    active_workers: int = 1
    rss_mb: float = 0.0
    c11_active: bool | None = None


_T = TypeVar("_T", covariant=True)


class _ProgressRecordFactory(Protocol[_T]):
    def __call__(self, **fields: object) -> _T: ...


class _MachTaskBasicInfo(ctypes.Structure):
    resident_size: int

    # The Mach ABI packs this structure on four-byte boundaries.
    _pack_ = 4
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", ctypes.c_int32 * 2),
        ("system_time", ctypes.c_int32 * 2),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


def _select_darwin_rss_bytes(status: int, resident_size: int, fallback_maxrss: int) -> int:
    if status == _KERN_SUCCESS:
        return resident_size
    _LOGGER.debug("Could not read Mach task info: status %d", status)
    return fallback_maxrss


def _darwin_rss_bytes() -> int:
    import resource

    fallback = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        task = ctypes.c_uint32.in_dll(libsystem, "mach_task_self_")
        task_info = cast(_NativeFunction[int], libsystem.task_info)
        task_info.argtypes = [
            ctypes.c_uint32, ctypes.c_int32, _native_pointer(ctypes.c_int32),
            _native_pointer(ctypes.c_uint32),
        ]
        task_info.restype = ctypes.c_int32
        info = _MachTaskBasicInfo()
        pointer_cast = cast(Callable[[object, type[object]], object], ctypes.cast)
        words = pointer_cast(ctypes.byref(info), _native_pointer(ctypes.c_int32))
        count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_int32))
        status = task_info(task, _MACH_TASK_BASIC_INFO, words, ctypes.byref(count))
        return _select_darwin_rss_bytes(status, info.resident_size, fallback)
    except TimeoutError:
        raise
    except (OSError, AttributeError, ValueError) as exc:
        _LOGGER.debug("Could not load Mach task info: %s", exc)
    return fallback


class _WinProcessMemoryCounters(ctypes.Structure):
    cb: int
    WorkingSetSize: int

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _current_rss_mb() -> float:
    """Return current resident memory in MiB."""
    host_platform = sys.platform
    try:
        if host_platform.startswith("linux"):
            pages = Path("/proc/self/statm").read_text(encoding="ascii").split()
            return int(pages[1]) * os.sysconf("SC_PAGE_SIZE") / _BYTES_PER_MIB
        if host_platform == "darwin":
            return _darwin_rss_bytes() / _BYTES_PER_MIB
        if host_platform == "win32":
            current_process = cast(_NativeFunction[int | None], _WINDOWS_CTYPES.WinDLL("kernel32").GetCurrentProcess)
            current_process.restype = ctypes.c_void_p
            memory_info = cast(_NativeFunction[int], _WINDOWS_CTYPES.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo)
            memory_info.argtypes = [
                ctypes.c_void_p, _native_pointer(cast(type[ctypes.Structure], _WinProcessMemoryCounters)), ctypes.c_uint32,
            ]
            memory_info.restype = ctypes.c_int
            counters = _WinProcessMemoryCounters(cb=ctypes.sizeof(cast(type[ctypes.Structure], _WinProcessMemoryCounters)))
            if memory_info(current_process(), ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / _BYTES_PER_MIB
            _LOGGER.debug("Could not read Windows working set: %s", _WINDOWS_CTYPES.get_last_error())
    except TimeoutError:
        raise
    except (OSError, ValueError, IndexError, AttributeError) as exc:
        _LOGGER.debug("Could not read process RSS: %s", exc)
    return 0.0


def _sim_heartbeat_enabled(quiet: bool) -> bool:
    return not quiet and os.environ.get("MINDIE_DFX_HEARTBEAT") != "0"


def _sim_heartbeat_payload(snapshot: ProgressSnapshot) -> dict[str, str | int | float | bool | None]:
    return {
        "schema": SIM_HEARTBEAT_SCHEMA,
        "stage": snapshot.stage,
        "completed": snapshot.items_done,
        "total": snapshot.items_total,
        "elapsed_s": snapshot.elapsed_s,
        "eta_s": snapshot.eta_s,
        "active_workers": snapshot.active_workers,
        "rss_mb": snapshot.rss_mb,
        "c11_active": snapshot.c11_active,
        "heartbeat_ts": snapshot.last_heartbeat_ts,
    }


def emit_sim_heartbeat(snapshot: ProgressSnapshot, *, quiet: bool = False) -> None:
    """Write a structured sim heartbeat to stderr, including under --json."""
    if _sim_heartbeat_enabled(quiet):
        line = json.dumps(_sim_heartbeat_payload(snapshot), separators=(",", ":"), allow_nan=False)
        sys.stderr.write(line + "\n")
        sys.stderr.flush()

def resolve_progress_dir(dfx_dir: str | os.PathLike[str] | None = None, out_dir: str | os.PathLike[str] | None = None) -> Path | None:
    explicit = dfx_dir or os.environ.get("MINDIE_DFX_DIR")
    return Path(explicit).expanduser() if explicit else Path(out_dir) / ".mindie_dfx" if out_dir else None


def progress_stderr() -> bool:
    json_mode = scan_cli_modes(sys.argv[1:])[0]
    return os.environ.get("MINDIE_DFX_PROGRESS") == "1" or (not json_mode and cast(bool, sys.stderr.isatty()))


def write_rank_heartbeat(dfx_dir: str | Path, heartbeat: RankHeartbeat) -> None:
    directory = Path(dfx_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = cast(dict[str, object], asdict(heartbeat)) | {"updated_at": time.time()}
    atomic_write_text(directory / f"rank_{heartbeat.rank}.json", json.dumps(payload, separators=(",", ":")) + "\n")


def collect_rank_heartbeats(dfx_dir: str | Path, *, since: float = 0.0) -> tuple[RankHeartbeat, ...]:
    ranks: list[RankHeartbeat] = []
    for path in Path(dfx_dir).glob("rank_*.json"):
        try:
            row = cast(dict[str, object], json.loads(read_text_utf8_sig(path)))
        except FileNotFoundError:
            continue
        except json.JSONDecodeError as exc:
            _LOGGER.warning("Invalid rank heartbeat JSON in %s: %s", path, exc)
            continue
        if cast(float, row.pop("updated_at", row["last_ack_ts"])) >= since:
            ranks.append(cast(_ProgressRecordFactory[RankHeartbeat], RankHeartbeat)(**row))

    def rank_number(heartbeat: RankHeartbeat) -> int:
        return heartbeat.rank

    return tuple(sorted(ranks, key=rank_number))


def _overdue_waiting_ranks(
    ranks: tuple[RankHeartbeat, ...], threshold_s: float, now: float
) -> list[RankHeartbeat]:
    return [
        r for r in ranks
        if (r.waiting_on_group or r.phase == "device_wait") and now - r.last_ack_ts >= threshold_s
    ]


def _diagnose(status: ProgressSnapshot, age: float, now: float) -> str:
    head = f"{status.domain}.{status.command} stage={status.stage} stalled {age:.1f}s (threshold {status.stall_threshold_s:.1f}s)"
    waiting = [r for r in status.rank_states if r.waiting_on_group or r.phase == "device_wait"]
    if waiting:
        blocked = [r for r in waiting if now - r.last_ack_ts >= status.stall_threshold_s]
        blocked = blocked or waiting
        operations = {(r.case_id, r.op_index, r.waiting_on_group) for r in blocked}
        acked = [r.rank for r in status.rank_states if not r.waiting_on_group
                 and (r.case_id, r.op_index, r.detail) in operations]
        details = ", ".join(
            f'rank={r.rank} waiting_on_group="{r.waiting_on_group}" case={r.case_id} '
            f"op={r.op_index} last_ack_age_s={max(0., now - r.last_ack_ts):.1f} phase={r.phase}" for r in blocked
        )
        return f"{head}; waiting ranks={[r.rank for r in blocked]} ({details}); acked ranks={acked}"
    total = status.items_total if status.items_total is not None else "?"
    return f"{head}; item={status.current_item or '?'} progress={status.items_done}/{total} stage_elapsed_s={status.stage_elapsed_s:.1f}"


class ProgressTracker:
    """One status writer, with rank-specific files for other workers."""
    def __init__(self, domain: Literal["sim", "profiler"], command: str, *,
                 dfx_dir: str | os.PathLike[str] | None = None, out_dir: str | os.PathLike[str] | None = None,
                 heartbeat_interval_s: float | None = None, stall_threshold_s: float | None = None,
                 emit_stderr: bool = False) -> None:
        self.directory = resolve_progress_dir(dfx_dir, out_dir)
        self._emit_stderr = emit_stderr
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._events: TextIO | None = None
        self._started = self._stage_started = 0.0
        interval = float(os.environ.get("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "5")) if heartbeat_interval_s is None else heartbeat_interval_s
        threshold = float(os.environ.get("MINDIE_DFX_STALL_THRESHOLD_S", "30")) if stall_threshold_s is None else stall_threshold_s
        self._status = ProgressSnapshot(run_id=uuid4().hex, domain=domain, command=command, pid=os.getpid(),
                                        heartbeat_interval_s=max(.05, interval), stall_threshold_s=threshold)

    def __enter__(self) -> Self:
        self._started = time.time()
        if self._status.stage:
            self._stage_started = self._started
        self._status = replace(self._status, last_advance_ts=self._started, last_heartbeat_ts=self._started)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._status = replace(self._status, pid_start_token=pid_start_token(self._status.pid))
            self._events = (self.directory / "progress.jsonl").open("a", encoding="utf-8", newline="\n", buffering=1)
            try:
                self._publish()
            except TimeoutError:
                self._events.close()
                raise
            except (OSError, ValueError):
                self._events.close()
                raise
        if self.directory is not None or self._emit_stderr:
            self._thread = threading.Thread(target=self._beat, name="mindie-dfx-heartbeat", daemon=True)
            self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        try:
            self._end_stage()
            state: Literal["failed", "completed"] = "failed" if exc is not None or self._status.error_summary else "completed"
            summary = f"{cast(type[BaseException], exc_type).__name__}: {exc}"[:512] if exc is not None else self._status.error_summary
            self._status = replace(
                self._status, state=state, error_summary=summary,
                stall_suspected=False, stall_diagnosis="",
            )
            self._publish(state)
        finally:
            if self._events is not None:
                self._events.close()

    def fail(self, summary: str) -> None:
        with self._lock:
            self._status = replace(self._status, error_summary=summary)

    def stage(self, name: str, *, item: str = "", items_total: int | None = None,
              items_done: int = 0, carry_items: bool = False) -> None:
        with self._lock:
            if carry_items:
                item, items_done, items_total = item or self._status.current_item, self._status.items_done, self._status.items_total
            if self._status.stage == name and self._status.current_item == item:
                return
            self._end_stage()
            self._stage_started = time.time()
            self._status = replace(self._status, stage=name, current_item=item, items_done=items_done, items_total=items_total,
                                   last_advance_ts=self._stage_started, stall_suspected=False, stall_diagnosis="")
            self._publish("stage_start")

    def item(self, item: str) -> None:
        with self._lock:
            self._status = replace(self._status, current_item=item)
            self._publish()

    def advance(self, *, item: str, count: int = 1) -> None:
        with self._lock:
            self._status = replace(self._status, current_item=item, items_done=self._status.items_done + count,
                                   last_advance_ts=time.time(), stall_suspected=False, stall_diagnosis="")
            self._publish("item_done")

    def stage_timings_ms(self) -> dict[str, float]:
        return {stage.stage: round(stage.duration_ms, 3) for stage in self._status.stage_timings}

    def _timing(self, now: float, *, finished: bool) -> StageTiming:
        s = self._status
        return StageTiming(s.stage, self._stage_started, now if finished else None,
                           max(0., now - self._stage_started) * 1000, s.items_done, s.items_total)

    def _end_stage(self) -> None:
        if self._stage_started:
            timing = self._timing(time.time(), finished=True)
            stages = {row.stage: row for row in self._status.stage_timings}
            previous = stages.get(timing.stage)
            stages[timing.stage] = replace(timing, started_at=previous.started_at, duration_ms=previous.duration_ms + timing.duration_ms) if previous else timing
            self._status = replace(self._status, stage_timings=tuple(stages.values()), stage_elapsed_s=timing.duration_ms / 1000)
            self._stage_started = 0.0
            self._publish("stage_end")

    def _event(self, kind: str, **fields: object) -> None:
        if self._events is not None:
            s = self._status
            row: dict[str, object] = dict(event=kind, ts=time.time(), run_id=s.run_id, stage=s.stage,
                       current_item=s.current_item, items_done=s.items_done, items_total=s.items_total)
            row.update(fields)
            self._events.write(json.dumps(row, separators=(",", ":")) + "\n")

    def _publish(self, event: str = "") -> None:
        s, now = self._status, time.time()
        if self.directory is not None:
            stages = s.stage_timings
            elapsed = s.stage_elapsed_s
            if self._stage_started:
                timing = self._timing(now, finished=False)
                elapsed, stages = timing.duration_ms / 1000, (*stages, timing)
            eta = max(0., elapsed * (s.items_total / s.items_done - 1)) if s.items_total and s.items_done else None
            snapshot = replace(s, elapsed_s=max(0., now - self._started), stage_elapsed_s=elapsed,
                               eta_s=eta, stage_timings=stages)
            atomic_write_text(self.directory / "status.json", json.dumps(cast(dict[str, object], asdict(snapshot)), separators=(",", ":")) + "\n")
        if event:
            self._event(event, heartbeat_seq=s.heartbeat_seq, **({"error_summary": s.error_summary} if s.error_summary else {}))

    def _beat(self) -> None:
        while not self._stop.wait(self._status.heartbeat_interval_s):
            with self._lock:
                self._tick()

    def _tick(self) -> None:
        s, now = self._status, time.time()
        ranks = collect_rank_heartbeats(self.directory, since=self._started) if self.directory else ()
        previous = set(s.rank_states)
        for rank in ranks:
            if rank not in previous:
                self._event("rank_update", **cast(dict[str, object], asdict(rank)))
        rank_ack = max((r.last_ack_ts for r in ranks), default=0.)
        advance_age = now - max(s.last_advance_ts, rank_ack)
        overdue = _overdue_waiting_ranks(ranks, s.stall_threshold_s, now)
        age = max(advance_age, max((now - r.last_ack_ts for r in overdue), default=0.))
        stalled = advance_age >= s.stall_threshold_s or bool(overdue)
        elapsed = max(0., now - self._stage_started) if self._stage_started else 0.
        s = replace(s, rank_states=ranks, stage_elapsed_s=elapsed, last_heartbeat_ts=now, heartbeat_seq=s.heartbeat_seq + 1)
        diagnosis = _diagnose(s, age, now) if stalled else ""
        if stalled and not s.stall_suspected:
            self._event("stall_warning", stall_diagnosis=diagnosis)
        self._status = replace(s, stall_suspected=stalled, stall_diagnosis=diagnosis)
        self._publish("heartbeat")
        if self._emit_stderr:
            total = s.items_total if s.items_total is not None else "?"
            eta = f" eta={max(0., elapsed * (s.items_total / s.items_done - 1)):.0f}s" if s.items_total and s.items_done else ""
            print(f"[dfx {now - self._started:.1f}s] {s.domain}.{s.command} stage={s.stage} "
                  f"{s.items_done}/{total}{eta} item={s.current_item}", file=sys.stderr, flush=True)


def _sim_heartbeat_interval_s(interval_s: float) -> float:
    override = os.environ.get("MINDIE_DFX_HEARTBEAT_INTERVAL_S")
    if override is not None:
        try:
            interval = float(override)
        except ValueError:
            _LOGGER.debug("Invalid MINDIE_DFX_HEARTBEAT_INTERVAL_S: %r", override)
        else:
            if math.isfinite(interval):
                return min(_MAX_HEARTBEAT_INTERVAL_S, max(_MIN_ENV_HEARTBEAT_INTERVAL_S, interval))
    if not math.isfinite(interval_s):
        raise ValueError("heartbeat_interval_s must be finite")
    return min(_MAX_HEARTBEAT_INTERVAL_S, max(_DEFAULT_HEARTBEAT_INTERVAL_S, interval_s))


class SimHeartbeatEmitter(ProgressTracker):
    """Emit live sim progress, with ``update`` usable as a map progress callback."""

    def __init__(
        self,
        stage: str,
        *,
        total: int | None = None,
        active_workers: int = 1,
        c11_active: bool | None = None,
        quiet: bool = False,
        heartbeat_interval_s: float = _DEFAULT_HEARTBEAT_INTERVAL_S,
        dfx_dir: str | Path | None = None,
        out_dir: str | Path | None = None,
    ) -> None:
        enabled = _sim_heartbeat_enabled(quiet)
        super().__init__(
            "sim", stage, dfx_dir=dfx_dir, out_dir=out_dir,
            heartbeat_interval_s=_sim_heartbeat_interval_s(heartbeat_interval_s), emit_stderr=enabled,
        )
        if not enabled:
            self.directory = None
        self._status = replace(
            self._status, stage=stage, items_total=total, active_workers=active_workers,
            c11_active=c11_active,
        )
        self._monotonic_start = 0.0

    def __enter__(self) -> Self:
        self._monotonic_start = time.monotonic()
        return super().__enter__()

    def update(self, completed: int, total: int, active_workers: int) -> None:
        with self._lock:
            s = self._status
            self._status = replace(
                s, items_done=completed, items_total=total, active_workers=active_workers,
                last_advance_ts=time.time() if completed != s.items_done else s.last_advance_ts,
            )

    def _tick(self) -> None:
        s = self._status
        elapsed = time.monotonic() - self._monotonic_start
        eta = max(0.0, elapsed * (s.items_total / s.items_done - 1)) if s.items_total and s.items_done else None
        self._status = replace(
            s, elapsed_s=elapsed, eta_s=eta, rss_mb=_current_rss_mb(),
            last_heartbeat_ts=max(time.time(), s.last_heartbeat_ts), heartbeat_seq=s.heartbeat_seq + 1,
        )
        emit_sim_heartbeat(self._status)
        self._publish()
        if self._events is not None:
            self._event("heartbeat", heartbeat_seq=self._status.heartbeat_seq, **_sim_heartbeat_payload(self._status))


def classify_snapshot(
    status: dict[str, object], ranks: tuple[RankHeartbeat, ...], *, alive: bool, now: float,
) -> dict[str, object]:
    snapshot = cast(_ProgressRecordFactory[ProgressSnapshot], ProgressSnapshot)(**(status | {"rank_states": ranks}))
    heartbeat_age = max(0., now - snapshot.last_heartbeat_ts)
    advance_age = max(0., now - max(snapshot.last_advance_ts, *(r.last_ack_ts for r in ranks), 0.))
    overdue = _overdue_waiting_ranks(ranks, snapshot.stall_threshold_s, now)
    stall_age = max(advance_age, max((now - r.last_ack_ts for r in overdue), default=0.))
    stalled = (advance_age >= snapshot.stall_threshold_s or bool(overdue)) and snapshot.state == "running"
    classification: str = snapshot.state
    if snapshot.state == "running":
        classification = "dead_without_exit" if not alive else "stalled" if stalled else (
            "running_slow" if advance_age >= snapshot.stall_threshold_s / 2
            or heartbeat_age >= 3 * snapshot.heartbeat_interval_s else "running_active"
        )
    actions = {
        "completed": "Read the command receipt.", "failed": "Check error_summary and the job logs.",
        "dead_without_exit": "Check the job exit code and logs for a signal or runtime crash.",
        "stalled": "Check the reported stage and waiting ranks in the job logs.",
        "running_slow": "Check the current item and sample status again after the next heartbeat.",
        "running_active": "Sample status again as needed.",
    }
    return status | dict(classification=classification, heartbeat_age_s=heartbeat_age, advance_age_s=advance_age,
                         stall_suspected=stalled, stall_diagnosis=_diagnose(snapshot, stall_age, now) if stalled else "",
                         rank_states=[cast(dict[str, object], asdict(r)) for r in ranks], next_action=actions[classification])


def inspect_run_status(path_or_dir: str | Path, *, tail_events: int = 10) -> dict[str, object]:
    path = Path(path_or_dir).expanduser()
    if path.is_dir():
        nested = path / ".mindie_dfx" / "status.json"
        path = nested if nested.is_file() else path / "status.json"
    status = cast(dict[str, object], json.loads(read_text_utf8_sig(path)))
    if status["schema"] != SCHEMA:
        raise ValueError(f"Unsupported DFX status schema: {status['schema']}")
    now = time.time()
    stages = cast(Sequence[dict[str, object]], status["stage_timings"])
    since = cast(float, stages[0]["started_at"] if stages else status["last_advance_ts"])
    rank_rows = cast(Sequence[dict[str, object]], status["rank_states"])
    ranks = {
        cast(int, row["rank"]): cast(_ProgressRecordFactory[RankHeartbeat], RankHeartbeat)(**row)
        for row in rank_rows
    }
    for rank in collect_rank_heartbeats(path.parent, since=since):
        if rank.rank not in ranks or rank.last_ack_ts >= ranks[rank.rank].last_ack_ts:
            ranks[rank.rank] = rank
    pid, token = cast(int, status["pid"]), status.get("pid_start_token")
    alive = status["state"] == "running" and (pid_start_token(pid) == token if token else pid_is_alive(pid))
    result = classify_snapshot(status, tuple(ranks[key] for key in sorted(ranks)), alive=alive, now=now)
    events: deque[dict[str, object]] = deque(maxlen=max(0, tail_events))
    log = path.parent / "progress.jsonl"
    if tail_events > 0 and log.is_file():
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n") and (row := cast(dict[str, object], json.loads(line)))["run_id"] == status["run_id"]:
                    events.append(row)
    return result | {"tail_events": list(events)}
