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

import json
import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mindie_agent.core.cli_kit import scan_cli_modes
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.process import pid_is_alive, pid_start_token

SCHEMA = "mindie-dfx-progress/1"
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

def resolve_progress_dir(dfx_dir=None, out_dir=None) -> Path | None:
    explicit = dfx_dir or os.environ.get("MINDIE_DFX_DIR")
    return Path(explicit).expanduser() if explicit else Path(out_dir) / ".mindie_dfx" if out_dir else None


def progress_stderr() -> bool:
    json_mode = scan_cli_modes(sys.argv[1:])[0]
    return os.environ.get("MINDIE_DFX_PROGRESS") == "1" or (not json_mode and sys.stderr.isatty())


def write_rank_heartbeat(dfx_dir: str | Path, heartbeat: RankHeartbeat) -> None:
    directory = Path(dfx_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = asdict(heartbeat) | {"updated_at": time.time()}
    atomic_write_text(directory / f"rank_{heartbeat.rank}.json", json.dumps(payload, separators=(",", ":")) + "\n")


def collect_rank_heartbeats(dfx_dir: str | Path, *, since: float = 0.0) -> tuple[RankHeartbeat, ...]:
    ranks = []
    for path in Path(dfx_dir).glob("rank_*.json"):
        try:
            row = json.loads(path.read_bytes())
        except FileNotFoundError:
            continue
        except json.JSONDecodeError as exc:
            _LOGGER.warning("Invalid rank heartbeat JSON in %s: %s", path, exc)
            continue
        if row.pop("updated_at", row["last_ack_ts"]) >= since:
            ranks.append(RankHeartbeat(**row))
    return tuple(sorted(ranks, key=lambda rank: rank.rank))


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
    def __init__(self, domain: Literal["sim", "profiler"], command: str, *, dfx_dir=None, out_dir=None,
                 heartbeat_interval_s: float | None = None, stall_threshold_s: float | None = None,
                 emit_stderr: bool = False) -> None:
        self.directory = resolve_progress_dir(dfx_dir, out_dir)
        self._emit_stderr = emit_stderr
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._events = None
        self._started = self._stage_started = 0.0
        interval = float(os.environ.get("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "5")) if heartbeat_interval_s is None else heartbeat_interval_s
        threshold = float(os.environ.get("MINDIE_DFX_STALL_THRESHOLD_S", "30")) if stall_threshold_s is None else stall_threshold_s
        self._status = ProgressSnapshot(run_id=uuid4().hex, domain=domain, command=command, pid=os.getpid(),
                                        heartbeat_interval_s=max(.05, interval), stall_threshold_s=threshold)

    def __enter__(self) -> ProgressTracker:
        self._started = time.time()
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

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        try:
            self._end_stage()
            state = "failed" if exc is not None or self._status.error_summary else "completed"
            summary = f"{exc_type.__name__}: {exc}"[:512] if exc is not None else self._status.error_summary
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

    def _event(self, kind: str, **fields) -> None:
        if self._events is not None:
            s = self._status
            row = dict(event=kind, ts=time.time(), run_id=s.run_id, stage=s.stage,
                       current_item=s.current_item, items_done=s.items_done, items_total=s.items_total, **fields)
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
            atomic_write_text(self.directory / "status.json", json.dumps(asdict(snapshot), separators=(",", ":")) + "\n")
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
                self._event("rank_update", **asdict(rank))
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


def classify_snapshot(status: dict, ranks: tuple[RankHeartbeat, ...], *, alive: bool, now: float) -> dict:
    snapshot = ProgressSnapshot(**(status | {"rank_states": ranks}))
    heartbeat_age = max(0., now - snapshot.last_heartbeat_ts)
    advance_age = max(0., now - max(snapshot.last_advance_ts, *(r.last_ack_ts for r in ranks), 0.))
    overdue = _overdue_waiting_ranks(ranks, snapshot.stall_threshold_s, now)
    stall_age = max(advance_age, max((now - r.last_ack_ts for r in overdue), default=0.))
    stalled = (advance_age >= snapshot.stall_threshold_s or bool(overdue)) and snapshot.state == "running"
    classification = snapshot.state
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
                         rank_states=[asdict(r) for r in ranks], next_action=actions[classification])


def inspect_run_status(path_or_dir: str | Path, *, tail_events: int = 10) -> dict:
    path = Path(path_or_dir).expanduser()
    if path.is_dir():
        nested = path / ".mindie_dfx" / "status.json"
        path = nested if nested.is_file() else path / "status.json"
    status = json.loads(path.read_bytes())
    if status["schema"] != SCHEMA:
        raise ValueError(f"Unsupported DFX status schema: {status['schema']}")
    now = time.time()
    stages = status["stage_timings"]
    since = stages[0]["started_at"] if stages else status["last_advance_ts"]
    ranks = {row["rank"]: RankHeartbeat(**row) for row in status["rank_states"]}
    for rank in collect_rank_heartbeats(path.parent, since=since):
        if rank.rank not in ranks or rank.last_ack_ts >= ranks[rank.rank].last_ack_ts:
            ranks[rank.rank] = rank
    pid, token = status["pid"], status.get("pid_start_token")
    alive = status["state"] == "running" and (pid_start_token(pid) == token if token else pid_is_alive(pid))
    result = classify_snapshot(status, tuple(ranks[key] for key in sorted(ranks)), alive=alive, now=now)
    events = deque(maxlen=max(0, tail_events))
    log = path.parent / "progress.jsonl"
    if tail_events > 0 and log.is_file():
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n") and (row := json.loads(line))["run_id"] == status["run_id"]:
                    events.append(row)
    return result | {"tail_events": list(events)}
