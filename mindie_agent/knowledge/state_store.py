# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Single lightweight local write-state SQLite store (kb-state.sqlite3, <=400L).

[Invariants]
- Accessed strictly on cold CLI write/governance paths; never imported by read-only hot-path modules.
- All opens route through core.sqlite.open_database enforcing WSL2 DrvFS block (exit 10), single-shot
  WAL + busy_timeout=5000, and Deadline.
- Enforces 4-table DDL + irreversible trg_meta_local_only_immutable SQLite trigger.
- inspect_db_health() and *_readonly() helpers create strictly zero files on disk.
[Timeouts & Locks] Honors caller Deadline via core.sqlite progress handler and busy_timeout_ms.
[Side-Effect Policy] Zero side effects on import or read-only checks.
"""

from __future__ import annotations

import json
import sqlite3
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from mindie_agent.core.observability import (
    emit_event,
    generate_op_id,
    get_active_trace,
)
from mindie_agent.core.outcome import Deadline, StateCorruptError
from mindie_agent.core.platform import is_wsl_drvfs
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.knowledge.api import (
    ConditionalAvoidEntry,
    DbHealthState,
    ForgeKind,
    OriginTier,
    PublishIntent,
    PublishState,
)
from mindie_agent.knowledge.model import canonical_json, freeze_mapping

__all__ = (
    "SCHEMA_USER_VERSION",
    "KbStateStore",
    "SummaryLedgerState",
    "count_unresolved_intents_readonly",
    "inspect_db_health",
    "list_recent_rejected_readonly",
)

SCHEMA_USER_VERSION: int = 1
SummaryLedgerState = Literal["claimed", "invoking", "completed", "failed", "outcome_unknown"]
_INTENT_COLS = (
    "batch_id, target_repo, forge, branch_name, base_branch, expected_head, "
    "manifest_sha256, state, pr_url, pr_number, step_receipts_json, updated_at"
)
_REQUIRED_TABLES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "rejected_history": frozenset({"id", "scope_digest", "summary", "conditions_json", "reason", "recorded_at"}),
        "publish_intents": frozenset(
            {"batch_id", "target_repo", "forge", "branch_name", "base_branch", "expected_head", "manifest_sha256", "state"}
        ),
        "summary_ledger": frozenset({"request_digest", "state", "claimed_at", "updated_at"}),
        "meta": frozenset({"namespace", "key", "value_json", "updated_at"}),
    }
)
_DDL_SCRIPT: str = """
CREATE TABLE IF NOT EXISTS rejected_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, scope_digest TEXT NOT NULL, unit_id TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL CHECK (length(summary) <= 1024),
    conditions_json TEXT NOT NULL CHECK (length(conditions_json) <= 2048),
    reason TEXT NOT NULL CHECK (length(reason) <= 512), recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rejected_scope_time ON rejected_history (scope_digest, recorded_at DESC);
CREATE TABLE IF NOT EXISTS publish_intents (
    batch_id TEXT PRIMARY KEY, target_repo TEXT NOT NULL,
    forge TEXT NOT NULL CHECK (forge IN ('github', 'gitcode', 'gitlab', 'gitea', 'git')),
    branch_name TEXT NOT NULL, base_branch TEXT NOT NULL, expected_head TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('intent', 'submitted', 'updated', 'unchanged', 'failed', 'rejected', 'unknown')),
    pr_url TEXT, pr_number INTEGER, step_receipts_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_publish_state ON publish_intents (state, updated_at DESC);
CREATE TABLE IF NOT EXISTS summary_ledger (
    request_digest TEXT PRIMARY KEY,
    state TEXT NOT NULL CHECK (state IN ('claimed', 'invoking', 'completed', 'failed', 'outcome_unknown')),
    model_id TEXT NOT NULL DEFAULT '', output_sha256 TEXT, error_code TEXT,
    claimed_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    namespace TEXT NOT NULL CHECK (namespace IN ('unit_origin', 'sync_backoff', 'runtime')),
    key TEXT NOT NULL, value_json TEXT NOT NULL, updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE TRIGGER IF NOT EXISTS trg_meta_local_only_immutable
BEFORE UPDATE ON meta
WHEN OLD.namespace = 'unit_origin'
 AND json_extract(OLD.value_json, '$.origin_tier') = 'local-only'
 AND json_extract(NEW.value_json, '$.origin_tier') != 'local-only'
BEGIN
    SELECT RAISE(ABORT, 'origin_tier=local-only is irreversible and cannot be upgraded');
END;
"""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_schema_on_conn(conn: sqlite3.Connection) -> tuple[DbHealthState, str]:
    tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    missing = sorted(set(_REQUIRED_TABLES) - tables)
    if missing:
        return "corrupt", f"missing_required_tables:{','.join(missing)}"
    for tbl, req_cols in _REQUIRED_TABLES.items():
        cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
        miss_c = sorted(req_cols - cols)
        if miss_c:
            return "corrupt", f"missing_columns:{tbl}:{','.join(miss_c)}"
    return "ok", "healthy"


def _preflight_readonly_path(path: Path) -> tuple[DbHealthState, str] | None:
    if is_wsl_drvfs(path):
        return "drvfs_blocked", "wsl_drvfs_wal_unsupported"
    try:
        info = path.lstat()
    except TimeoutError:
        raise
    except FileNotFoundError:
        if Path(f"{path}-wal").exists() or Path(f"{path}-shm").exists():
            return "corrupt", "orphan_wal_without_main_db"
        return "missing", "not_initialized"
    except OSError as exc:
        return "corrupt", f"stat_failed:{type(exc).__name__}"
    if stat.S_ISLNK(info.st_mode):
        active = get_active_trace()
        op_id = active.op_id if active is not None else generate_op_id()
        emit_event(
            "kb.state_store.symlink_disallowed",
            op_id,
            (("severity", "warning"), ("path", str(path))),
        )
        return "corrupt", "symlink_disallowed"
    if not stat.S_ISREG(info.st_mode):
        return "corrupt", "not_a_regular_database_file"
    if info.st_size == 0:
        return "corrupt", "zero_byte_database"
    return None


def inspect_db_health(db_path: Path | str, *, deadline: Deadline | None = None) -> tuple[DbHealthState, str]:
    """Strictly read-only health check creating zero files or directories on disk."""
    path = Path(db_path)
    pre = _preflight_readonly_path(path)
    if pre is not None:
        return pre

    conn: sqlite3.Connection | None = None
    try:
        conn = open_database(
            path, policy=SqlitePolicy(create=False, readonly=True, busy_timeout_ms=250, sealed_snapshot=not Path(f'{path}-wal').exists() and not Path(f'{path}-shm').exists()), deadline=deadline
        )
        if conn is None:
            return "missing", "not_initialized"
        return _validate_schema_on_conn(conn)
    except TimeoutError:
        raise
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        return ("locked", str(exc)) if ("locked" in msg or "busy" in msg) else ("corrupt", str(exc))
    except sqlite3.DatabaseError as exc:
        return "corrupt", str(exc)
    finally:
        if conn is not None:
            conn.close()


@contextmanager
def _healthy_readonly_conn(db_path: Path | str, *, deadline: Deadline | None = None) -> Iterator[sqlite3.Connection | None]:
    path = Path(db_path)
    pre = _preflight_readonly_path(path)
    conn: sqlite3.Connection | None = None
    try:
        if pre is None:
            conn = open_database(
                path, policy=SqlitePolicy(create=False, readonly=True, busy_timeout_ms=250, sealed_snapshot=not Path(f'{path}-wal').exists() and not Path(f'{path}-shm').exists()), deadline=deadline
            )
            if conn is None:
                raise StateCorruptError(path, "database disappeared after preflight")
            health, detail = _validate_schema_on_conn(conn)
            if health != "ok":
                raise StateCorruptError(path, detail)
        elif pre[0] != "missing":
            raise StateCorruptError(path, pre[1])
        yield conn
    finally:
        if conn is not None:
            conn.close()


def count_unresolved_intents_readonly(db_path: Path | str, *, deadline: Deadline | None = None) -> int | None:
    """Count unresolved publish_intents strictly read-only without creating DB."""
    with _healthy_readonly_conn(db_path, deadline=deadline) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT COUNT(*) FROM publish_intents WHERE state IN ('intent', 'unknown')").fetchone()
        if row is None:
            raise StateCorruptError(db_path, "publish-intent count returned no row")
        return int(row[0])


def list_recent_rejected_readonly(
    db_path: Path | str, *, limit: int = 200, deadline: Deadline | None = None
) -> tuple[ConditionalAvoidEntry, ...]:
    """Project recent rejected_history entries read-only for snapshot conditional_avoid_pool."""
    with _healthy_readonly_conn(db_path, deadline=deadline) as conn:
        if conn is None:
            return ()
        rows = conn.execute(
            "SELECT scope_digest, summary, conditions_json, reason, recorded_at "
            "FROM rejected_history ORDER BY recorded_at DESC, id DESC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        return tuple(_row_to_avoid(r) for r in rows)


def _row_to_avoid(row: Sequence[Any]) -> ConditionalAvoidEntry:
    raw = json.loads(str(row[2]))
    if not isinstance(raw, Mapping):
        raise sqlite3.DatabaseError("rejected_history.conditions_json must be a JSON object")
    return ConditionalAvoidEntry(str(row[0]), str(row[1]), freeze_mapping(raw), str(row[3]), str(row[4]))


def _row_to_intent(row: Sequence[Any]) -> PublishIntent:
    steps_raw = json.loads(str(row[10])) if row[10] else []
    steps = tuple(freeze_mapping(s) for s in steps_raw if isinstance(s, Mapping))
    return PublishIntent(
        str(row[0]), str(row[1]), cast(ForgeKind, str(row[2])), str(row[3]), str(row[4]),
        str(row[5]), str(row[6]), cast(PublishState, str(row[7])),
        str(row[8]) if row[8] is not None else None, int(row[9]) if row[9] is not None else None,
        steps, str(row[11]),
    )


class KbStateStore:
    """Single cold-path SQLite state store managing kb-state.sqlite3."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _readonly_conn(self, *, deadline: Deadline | None = None) -> Iterator[sqlite3.Connection | None]:
        """Open strictly read-only without creating any directory, DB, WAL, or SHM file (PERF-008)."""
        if self._db_path.is_symlink():
            raise sqlite3.DatabaseError(f"Refusing symlink SQLite path: {self._db_path}")
        if not self._db_path.exists():
            yield None
            return
        conn = open_database(
            self._db_path, policy=SqlitePolicy(create=False, readonly=True, busy_timeout_ms=5000, sealed_snapshot=not Path(f'{self._db_path}-wal').exists() and not Path(f'{self._db_path}-shm').exists()), deadline=deadline
        )
        if conn is None:
            yield None
            return
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write_conn(self, *, deadline: Deadline | None = None) -> Iterator[sqlite3.Connection]:
        if self._db_path.is_symlink():
            raise sqlite3.DatabaseError(f"Refusing symlink SQLite path: {self._db_path}")
        conn = open_database(
            self._db_path, policy=SqlitePolicy(create=True, readonly=False, busy_timeout_ms=5000), deadline=deadline
        )
        assert conn is not None
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                raise StateCorruptError(self._db_path, f"expected WAL journal mode, got {mode!r}")
            ver = conn.execute("PRAGMA user_version").fetchone()
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if not (ver and int(ver[0]) == SCHEMA_USER_VERSION and set(_REQUIRED_TABLES).issubset(tables)):
                conn.executescript(_DDL_SCRIPT)
                conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")
            yield conn
        finally:
            conn.close()

    def initialize(self, *, deadline: Deadline | None = None) -> None:
        with self._write_conn(deadline=deadline):
            return

    def record_rejected(
        self, *, scope_digest: str, summary: str, conditions: Mapping[str, Any], reason: str,
        unit_id: str = "", recorded_at: str | None = None, deadline: Deadline | None = None,
    ) -> int:
        with self._write_conn(deadline=deadline) as conn:
            cur = conn.execute(
                "INSERT INTO rejected_history (scope_digest, unit_id, summary, conditions_json, reason, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (scope_digest, unit_id, summary[:1024], canonical_json(dict(conditions))[:2048], reason[:512], recorded_at or _utc_now()),
            )
            return int(cur.lastrowid or 0)

    def query_rejected(self, scope_digest: str, *, limit: int = 5, deadline: Deadline | None = None) -> tuple[ConditionalAvoidEntry, ...]:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return ()
            rows = conn.execute(
                "SELECT scope_digest, summary, conditions_json, reason, recorded_at FROM rejected_history "
                "WHERE scope_digest = ? ORDER BY recorded_at DESC, id DESC LIMIT ?",
                (scope_digest, max(1, limit)),
            ).fetchall()
            return tuple(_row_to_avoid(r) for r in rows)

    def list_recent_rejected(self, *, limit: int = 200, deadline: Deadline | None = None) -> tuple[ConditionalAvoidEntry, ...]:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return ()
            rows = conn.execute(
                "SELECT scope_digest, summary, conditions_json, reason, recorded_at FROM rejected_history "
                "ORDER BY recorded_at DESC, id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(_row_to_avoid(r) for r in rows)

    def create_publish_intent(
        self, *, batch_id: str, target_repo: str, forge: ForgeKind, branch_name: str, base_branch: str,
        expected_head: str, manifest_sha256: str, state: PublishState = "intent",
        step_receipts: Sequence[Mapping[str, Any]] = (), deadline: Deadline | None = None,
    ) -> PublishIntent:
        ts = _utc_now()
        with self._write_conn(deadline=deadline) as conn:
            conn.execute(
                "INSERT INTO publish_intents (batch_id, target_repo, forge, branch_name, base_branch, "
                "expected_head, manifest_sha256, state, pr_url, pr_number, step_receipts_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)",
                (batch_id, target_repo, forge, branch_name, base_branch, expected_head, manifest_sha256,
                 state, canonical_json([dict(s) for s in step_receipts]), ts, ts),
            )
        return PublishIntent(
            batch_id, target_repo, forge, branch_name, base_branch, expected_head, manifest_sha256, state,
            step_receipts=tuple(freeze_mapping(s) for s in step_receipts), updated_at=ts,
        )

    def transition_publish_state(
        self, batch_id: str, *, state: PublishState, pr_url: str | None = None, pr_number: int | None = None,
        append_receipt: Mapping[str, Any] | None = None, expected_head: str | None = None,
        deadline: Deadline | None = None,
    ) -> PublishIntent:
        ts = _utc_now()
        with self._write_conn(deadline=deadline) as conn:
            row = conn.execute(
                "SELECT step_receipts_json, pr_url, pr_number, expected_head FROM publish_intents WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown publish batch_id: {batch_id}")
            steps = json.loads(str(row[0])) if row[0] else []
            if append_receipt is not None:
                steps.append(dict(append_receipt))
            conn.execute(
                "UPDATE publish_intents SET state = ?, pr_url = ?, pr_number = ?, expected_head = ?, "
                "step_receipts_json = ?, updated_at = ? WHERE batch_id = ?",
                (state, pr_url if pr_url is not None else row[1], pr_number if pr_number is not None else row[2],
                 expected_head if expected_head is not None else str(row[3]), canonical_json(steps), ts, batch_id),
            )
            upd = conn.execute(f"SELECT {_INTENT_COLS} FROM publish_intents WHERE batch_id = ?", (batch_id,)).fetchone()
            assert upd is not None
            return _row_to_intent(upd)

    def get_publish_intent(self, batch_id: str, *, deadline: Deadline | None = None) -> PublishIntent | None:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return None
            row = conn.execute(f"SELECT {_INTENT_COLS} FROM publish_intents WHERE batch_id = ?", (batch_id,)).fetchone()
            return _row_to_intent(row) if row is not None else None

    def list_unresolved_intents(self, *, deadline: Deadline | None = None) -> tuple[PublishIntent, ...]:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return ()
            rows = conn.execute(
                f"SELECT {_INTENT_COLS} FROM publish_intents WHERE state IN ('intent', 'unknown') ORDER BY updated_at DESC"
            ).fetchall()
            return tuple(_row_to_intent(r) for r in rows)

    def claim_summary_call(
        self, request_digest: str, *, model_id: str = "", deadline: Deadline | None = None
    ) -> tuple[bool, SummaryLedgerState]:
        ts = _utc_now()
        with self._write_conn(deadline=deadline) as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO summary_ledger (request_digest, state, model_id, claimed_at, updated_at) "
                "VALUES (?, 'claimed', ?, ?, ?)",
                (request_digest, model_id, ts, ts),
            )
            if cur.rowcount == 1:
                return True, "claimed"
            row = conn.execute("SELECT state FROM summary_ledger WHERE request_digest = ?", (request_digest,)).fetchone()
            return False, cast(SummaryLedgerState, str(row[0]) if row else "outcome_unknown")

    def update_summary_call(
        self, request_digest: str, *, state: SummaryLedgerState, output_sha256: str | None = None,
        error_code: str | None = None, deadline: Deadline | None = None,
    ) -> None:
        with self._write_conn(deadline=deadline) as conn:
            conn.execute(
                "UPDATE summary_ledger SET state = ?, output_sha256 = COALESCE(?, output_sha256), "
                "error_code = COALESCE(?, error_code), updated_at = ? WHERE request_digest = ?",
                (state, output_sha256, error_code, _utc_now(), request_digest),
            )

    def record_unit_origin(
        self, unit_id: str, origin_tier: OriginTier, *, sticky: bool = True, deadline: Deadline | None = None
    ) -> OriginTier:
        with self._write_conn(deadline=deadline) as conn:
            existing = conn.execute("SELECT value_json FROM meta WHERE namespace = 'unit_origin' AND key = ?", (unit_id,)).fetchone()
            eff: OriginTier = origin_tier
            if sticky and existing is not None:
                prev = json.loads(str(existing[0]))
                if isinstance(prev, Mapping) and prev.get("origin_tier") == "local-only":
                    eff = "local-only"
            conn.execute(
                "INSERT INTO meta (namespace, key, value_json, updated_at) VALUES ('unit_origin', ?, ?, ?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                (unit_id, canonical_json({"origin_tier": eff}), _utc_now()),
            )
            return eff

    def get_unit_origin(self, unit_id: str, *, deadline: Deadline | None = None) -> OriginTier | None:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return None
            row = conn.execute("SELECT value_json FROM meta WHERE namespace = 'unit_origin' AND key = ?", (unit_id,)).fetchone()
            if row is None:
                return None
            tier = json.loads(str(row[0])).get("origin_tier")
            return cast(OriginTier, tier) if tier in ("public", "contribute", "local-only") else "local-only"

    def get_sync_backoff(self, *, deadline: Deadline | None = None) -> dict[str, Any] | None:
        with self._readonly_conn(deadline=deadline) as conn:
            if conn is None:
                return None
            row = conn.execute("SELECT value_json FROM meta WHERE namespace = 'sync_backoff' AND key = 'default'").fetchone()
            return dict(json.loads(str(row[0]))) if row is not None else None

    def set_sync_backoff(self, state: Mapping[str, Any], *, deadline: Deadline | None = None) -> None:
        with self._write_conn(deadline=deadline) as conn:
            conn.execute(
                "INSERT INTO meta (namespace, key, value_json, updated_at) VALUES ('sync_backoff', 'default', ?, ?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                (canonical_json(dict(state)), _utc_now()),
            )

    def clear_sync_backoff(self, *, deadline: Deadline | None = None) -> None:
        with self._write_conn(deadline=deadline) as conn:
            conn.execute("DELETE FROM meta WHERE namespace = 'sync_backoff' AND key = 'default'")
