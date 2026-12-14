# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Durable optimization handoffs for workers in different host sessions.

Tasks and ordered plans share the campaign ledger. All ownership decisions occur
after BEGIN IMMEDIATE. Expiry fences a worker but keeps its scopes reserved
until the coordinator confirms that its execution has stopped. No task
operation dispatches a job, allocates a device or approves an experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from mindie_agent.core.artifacts import validate_artifact_id
from mindie_agent.core.io import atomic_write_bytes, safe_read_bounded
from mindie_agent.core.outcome import PreconditionError, StateCorruptError
from mindie_agent.core.sqlite import transaction
from mindie_agent.exp.api import OptimizationPlan, OptimizationQueue, OptimizationTask, TaskDispatch
from mindie_agent.exp.ledger import ExperimentLedger

_MAX_HANDOFF_BYTES = 8 * 1024 * 1024
_CREATE_PLANS = """
    CREATE TABLE IF NOT EXISTS optimization_plans (
        campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
        plan_id TEXT NOT NULL,
        task_ids TEXT NOT NULL,
        PRIMARY KEY (campaign_id, plan_id)
    )
"""
_CREATE_TASKS = """
    CREATE TABLE IF NOT EXISTS optimization_tasks (
        campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id),
        task_id TEXT NOT NULL,
        brief TEXT NOT NULL,
        dependencies TEXT NOT NULL,
        scopes TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
        owner TEXT,
        expires_at REAL,
        sha256 TEXT,
        content BLOB,
        PRIMARY KEY (campaign_id, task_id),
        CHECK ((owner IS NULL AND expires_at IS NULL AND sha256 IS NULL) OR
               (owner IS NOT NULL AND attempt > 0 AND
                ((expires_at IS NOT NULL AND sha256 IS NULL) OR
                 (expires_at IS NULL AND sha256 IS NOT NULL)))),
        CHECK ((content IS NULL AND sha256 IS NULL) OR
               (content IS NOT NULL AND length(content) > 0 AND
                sha256 IS NOT NULL AND length(sha256) = 64))
    )
"""


def _conflict(code: str, reason: str) -> PreconditionError:
    return PreconditionError(
        code, reason,
        "Read the current campaign with exp task list. Requeue only after confirming the previous worker stopped.",
    )


def _label(value: str) -> str:
    if not value.strip() or value != value.strip() or not value.isprintable() or len(value) > 256:
        raise ValueError("Owner and scope labels must be 1..256 printable characters without outer whitespace")
    return value


def _expiry(ttl: int) -> float:
    if type(ttl) is not int or ttl <= 0:
        raise ValueError("Task TTL must be a positive integer in seconds")
    return time.time() + ttl


def _publish_once(src: str, dst: str) -> None:
    # A new link either publishes all the verified bytes or leaves the target untouched.
    os.link(src, dst)
    os.unlink(src)


class TaskBoard:
    """Campaign-scoped tasks, independent of any host's worker identifiers."""

    def __init__(self, ledger: ExperimentLedger, campaign_id: str) -> None:
        self.ledger = ledger
        self.campaign_id = validate_artifact_id(campaign_id)

    @contextmanager
    def _snapshot(
        self, *, readonly: bool = False,
    ) -> Iterator[tuple[sqlite3.Connection, dict[str, OptimizationTask]]]:
        with self.ledger._connect(create=False, readonly=readonly) as conn:
            if conn is None:
                raise KeyError(f"Ledger does not exist: {self.ledger.db_path}")
            with transaction(conn, mode="DEFERRED" if readonly else "IMMEDIATE"):
                self.ledger._fetch_campaign(conn, self.campaign_id)
                if readonly:
                    if not conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'optimization_tasks'"
                    ).fetchone():
                        yield conn, {}
                        return
                else:
                    conn.execute(_CREATE_TASKS)
                now = time.time()
                rows = conn.execute(
                    """SELECT task_id, brief, dependencies, scopes, attempt, owner, expires_at,
                              sha256, coalesce(length(content), 0)
                       FROM optimization_tasks WHERE campaign_id = ? ORDER BY rowid""",
                    (self.campaign_id,),
                )
                tasks = {}
                for task_id, brief, deps, scopes, attempt, owner, expiry, digest, size in rows:
                    tasks[task_id] = OptimizationTask(
                        self.campaign_id, task_id, brief, tuple(json.loads(deps)), tuple(json.loads(scopes)),
                        "submitted" if digest else "pending" if owner is None else
                        "reconcile" if expiry <= now else "claimed",
                        attempt, owner, expiry, digest, size,
                    )
                yield conn, tasks

    def _ordered(
        self, conn: sqlite3.Connection, tasks: dict[str, OptimizationTask], plan_id: str,
    ) -> tuple[OptimizationTask, ...]:
        row = None
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='optimization_plans'").fetchone():
            row = conn.execute(
                "SELECT task_ids FROM optimization_plans WHERE campaign_id=? AND plan_id=?",
                (self.campaign_id, validate_artifact_id(plan_id)),
            ).fetchone()
        if row is None:
            raise _conflict("PLAN_NOT_FOUND", f"Unknown plan {plan_id!r}")
        return tuple(self._find(tasks, key) for key in json.loads(row[0]))

    def list_tasks(
        self, *, task_id: str | None = None, plan_id: str | None = None,
    ) -> tuple[OptimizationTask, ...]:
        if task_id is not None and plan_id is not None:
            raise ValueError("Choose a single task or a ranked plan")
        with self._snapshot(readonly=True) as (conn, tasks):
            if plan_id is not None:
                return self._ordered(conn, tasks, plan_id)
            if task_id is not None:
                return (self._find(tasks, task_id),)
            return tuple(tasks.values())

    @staticmethod
    def _held_scopes(tasks: dict[str, OptimizationTask]) -> dict[str, str]:
        return {
            scope: task.task_id for task in tasks.values()
            if task.state in ("claimed", "reconcile") for scope in task.scopes
        }

    def _blocked(self, task: OptimizationTask, tasks: dict[str, OptimizationTask], held: dict[str, str]) -> bool:
        return (any(self._find(tasks, key).state != "submitted" for key in task.depends_on)
                or any(scope in held for scope in task.scopes))

    def queue(self) -> OptimizationQueue:
        """Show structural readiness without loading all briefs into a host conversation."""
        with self._snapshot(readonly=True) as (conn, tasks):
            plans = ()
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='optimization_plans'"
            ).fetchone():
                plans = tuple(row[0] for row in conn.execute(
                    "SELECT plan_id FROM optimization_plans WHERE campaign_id=? ORDER BY rowid", (self.campaign_id,),
                ))
            held = self._held_scopes(tasks)
            ready: list[str] = []
            blocked: list[str] = []
            for task in tasks.values():
                if task.state != "pending":
                    continue
                if self._blocked(task, tasks, held):
                    blocked.append(task.task_id)
                else:
                    ready.append(task.task_id)
            return OptimizationQueue(
                self.campaign_id, tuple(ready), tuple(blocked),
                tuple(t.task_id for t in tasks.values() if t.state == "claimed"),
                tuple(t.task_id for t in tasks.values() if t.state == "reconcile"),
                tuple(t.task_id for t in tasks.values() if t.state == "submitted"),
                plans,
            )

    def add(
        self, task_id: str, brief: str, *, depends_on: Sequence[str] = (), scopes: Sequence[str] = (),
    ) -> OptimizationTask:
        with self._snapshot() as (conn, tasks):
            return self._add(conn, tasks, task_id, brief, depends_on, scopes)

    def _add(
        self, conn: sqlite3.Connection, tasks: dict[str, OptimizationTask], task_id: str,
        brief: str, depends_on: Sequence[str], scopes: Sequence[str],
    ) -> OptimizationTask:
        task_id = validate_artifact_id(task_id)
        for name, values in (("depends_on", depends_on), ("scopes", scopes)):
            if (
                not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray))
                or not all(isinstance(value, str) for value in values)
            ):
                raise ValueError(f"{name} must be a sequence of strings")
        deps = tuple(sorted({validate_artifact_id(dep) for dep in depends_on}))
        labels = tuple(sorted({_label(scope) for scope in scopes}))
        pending = OptimizationTask(self.campaign_id, task_id, brief, deps, labels, "pending", 0, None, None, None, 0)
        if task_id in tasks:
            task = tasks[task_id]
            if (task.brief, task.depends_on, task.scopes) == (brief, deps, labels):
                if task.state == "submitted":
                    self._verified_content(conn, task)
                return task
            raise _conflict("TASK_ALREADY_EXISTS", f"Task {task_id} has a different assignment")
        # Immutable dependencies can only point to earlier tasks in this campaign.
        if unknown := set(deps).difference(tasks):
            raise _conflict("TASK_NOT_FOUND", f"Add predecessors first: {sorted(unknown)}")
        conn.execute(
            """INSERT INTO optimization_tasks (campaign_id, task_id, brief, dependencies, scopes)
               VALUES (?, ?, ?, ?, ?)""",
            (self.campaign_id, task_id, brief, json.dumps(deps), json.dumps(labels)),
        )
        return pending

    def enqueue(self, plan: OptimizationPlan) -> None:
        """Commit the ranked batch atomically. Re-import never resets a running or submitted task."""
        plan_id = validate_artifact_id(plan.plan_id)
        ids = [validate_artifact_id(point.task_id) for point in plan.points]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("An optimization plan needs distinct task IDs")
        with self._snapshot() as (conn, tasks):
            conn.execute(_CREATE_PLANS)
            key = (self.campaign_id, plan_id)
            prior = conn.execute(
                "SELECT task_ids FROM optimization_plans WHERE campaign_id=? AND plan_id=?", key,
            ).fetchone()
            if prior and json.loads(prior[0]) != ids:
                raise _conflict("PLAN_ALREADY_EXISTS", f"Plan {plan_id} has a different ordering")
            for point in plan.points:
                self._add(conn, tasks, point.task_id, point.brief, plan.depends_on, (point.scope,))
            if not prior:
                conn.execute("INSERT INTO optimization_plans VALUES (?, ?, ?)", (*key, json.dumps(ids)))

    @staticmethod
    def _find(tasks: dict[str, OptimizationTask], task_id: str) -> OptimizationTask:
        task_id = validate_artifact_id(task_id)
        if task_id not in tasks:
            raise _conflict("TASK_NOT_FOUND", f"Unknown task {task_id!r}")
        return tasks[task_id]

    def claim(self, task_id: str, owner: str, *, ttl: int = 900) -> OptimizationTask:
        with self._snapshot() as (conn, tasks):
            task = self._find(tasks, task_id)
            expires_at = _expiry(ttl)
            replay = task.state == "claimed" and task.owner == owner
            if task.state != "pending" and not replay:
                raise _conflict("TASK_NOT_PENDING", f"Task {task_id} is {task.state}")
            self._check_predecessors(conn, tasks, task)
            if replay:
                # Replaying a lost receipt never extends the lease or starts a new attempt.
                return task
            held = self._held_scopes(tasks)
            for label in task.scopes:
                if label in held:
                    raise _conflict("TASK_SCOPE_BUSY", f"Task {held[label]} still owns a requested scope")
            return self._assign(conn, task, owner, expires_at)

    def _check_predecessors(
        self, conn: sqlite3.Connection, tasks: dict[str, OptimizationTask], task: OptimizationTask,
    ) -> None:
        for prior in task.depends_on:
            predecessor = self._find(tasks, prior)
            if predecessor.state != "submitted":
                raise _conflict("TASK_DEPENDENCY_PENDING", f"Waiting for submission from {prior}")
            self._verified_content(conn, predecessor)

    def _assign(
        self, conn: sqlite3.Connection, task: OptimizationTask, owner: str, expires_at: float,
    ) -> OptimizationTask:
        claimed = replace(
            task, state="claimed", owner=_label(owner), attempt=task.attempt + 1, expires_at=expires_at,
        )
        self._update(conn, claimed)
        return claimed

    def claim_next(
        self, plan_id: str, owner: str, *, max_active: int = 2, ttl: int = 900,
    ) -> TaskDispatch:
        """Choose and claim one eligible point in a single write transaction."""
        if type(max_active) is not int or max_active < 1:
            raise ValueError("max_active must be a positive integer")
        _label(owner)
        with self._snapshot() as (conn, tasks):
            expires_at = _expiry(ttl)
            ordered = self._ordered(conn, tasks, plan_id)
            active = [t for t in ordered if t.state in ("claimed", "reconcile")]
            for task in active:
                if task.owner == owner:
                    if task.state == "reconcile":
                        return TaskDispatch("reconcile", task)
                    self._check_predecessors(conn, tasks, task)
                    return TaskDispatch("resume", task)
            if len(active) >= max_active:
                return TaskDispatch("capacity", None)
            held = self._held_scopes(tasks)
            for task in ordered:
                if task.state != "pending" or self._blocked(task, tasks, held):
                    continue
                self._check_predecessors(conn, tasks, task)
                return TaskDispatch("claimed", self._assign(conn, task, owner, expires_at))
            return TaskDispatch("complete" if all(t.state == "submitted" for t in ordered) else "blocked", None)

    @staticmethod
    def _fence(task: OptimizationTask, owner: str, attempt: int) -> None:
        if task.owner != owner or type(attempt) is not int or task.attempt != attempt:
            raise _conflict("TASK_STALE_ATTEMPT", f"Worker or attempt no longer owns {task.task_id}")

    @staticmethod
    def _update(conn: sqlite3.Connection, task: OptimizationTask, content: bytes | None = None) -> None:
        conn.execute(
            """UPDATE optimization_tasks SET attempt=?, owner=?, expires_at=?, sha256=?, content=?
               WHERE campaign_id=? AND task_id=?""",
            (task.attempt, task.owner, task.expires_at, task.sha256, content, task.campaign_id, task.task_id),
        )

    def renew(self, task_id: str, owner: str, attempt: int, *, ttl: int = 900) -> OptimizationTask:
        with self._snapshot() as (conn, tasks):
            task = self._find(tasks, task_id)
            self._fence(task, owner, attempt)
            if task.state != "claimed":
                raise _conflict("TASK_NOT_ACTIVE", f"Task {task_id} is {task.state}")
            renewed = replace(task, expires_at=_expiry(ttl))
            self._update(conn, renewed)
            return renewed

    def requeue(
        self, task_id: str, owner: str, attempt: int, *, confirmed_stopped: bool,
    ) -> OptimizationTask:
        if confirmed_stopped is not True:
            raise _conflict("TASK_UNRECONCILED", "Check that the previous worker and its jobs have stopped")
        with self._snapshot() as (conn, tasks):
            task = self._find(tasks, task_id)
            self._fence(task, owner, attempt)
            if task.state not in ("claimed", "reconcile"):
                raise _conflict("TASK_ALREADY_SUBMITTED", f"Submission for {task_id} is immutable")
            pending = replace(task, state="pending", owner=None, expires_at=None)
            self._update(conn, pending)
            return pending

    def submit(self, task_id: str, owner: str, attempt: int, path: Path) -> OptimizationTask:
        content = safe_read_bounded(path, root=path.parent, max_bytes=_MAX_HANDOFF_BYTES)
        if content.truncated or not content.data:
            raise ValueError(f"Task submission must be 1..{_MAX_HANDOFF_BYTES} bytes")
        digest = hashlib.sha256(content.data).hexdigest()
        with self._snapshot() as (conn, tasks):
            task = self._find(tasks, task_id)
            self._fence(task, owner, attempt)
            if task.state == "submitted" and task.sha256 == digest:
                self._verified_content(conn, task)
                return task
            if task.state != "claimed":
                raise _conflict("TASK_NOT_ACTIVE", f"Task {task_id} is {task.state}")
            submitted = replace(task, state="submitted", expires_at=None, sha256=digest, size_bytes=len(content.data))
            self._update(conn, submitted, content.data)
            return submitted

    def _verified_content(self, conn: sqlite3.Connection, task: OptimizationTask) -> bytes:
        content, = conn.execute(
            "SELECT content FROM optimization_tasks WHERE campaign_id=? AND task_id=?",
            (self.campaign_id, task.task_id),
        ).fetchone()
        if not isinstance(content, bytes) or hashlib.sha256(content).hexdigest() != task.sha256:
            raise StateCorruptError(self.ledger.db_path, f"Submission digest mismatch for {task.task_id}")
        return content

    def recover(self, task_id: str, output: Path) -> OptimizationTask:
        with self._snapshot(readonly=True) as (conn, tasks):
            task = self._find(tasks, task_id)
            if task.state != "submitted":
                raise _conflict("TASK_NOT_SUBMITTED", f"Task {task_id} is {task.state}")
            content = self._verified_content(conn, task)
        atomic_write_bytes(output, content, mode=0o600, replace_fn=_publish_once)
        return task
