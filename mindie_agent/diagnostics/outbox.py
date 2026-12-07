# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy-initialized 2-table WITHOUT ROWID SQLite Outbox (`reporter.sqlite3`).

[Role] Authoritative persistence layer for opt-in diagnostic issue reporting.
Strictly enforces the 2-table schema (`outbox` + `meta`, zero `cursors`/`publications`),
write-before-POST `begin_post -> uncertain + attempt_timestamp`, and exact 7-day
TTL limited solely to untouched pending rows (`state='pending' AND attempts=0`).
[Invariants]
- Opened exclusively via core.sqlite.open_database() (WSL2 DrvFS blocked, WAL+busy_timeout=5000).
- Read-only callers (`read_summary`) pass SqlitePolicy(create=False, readonly=True) -> 0 disk writes
  when absent, honest `outbox_corrupted` report (never recreating/wiping) when corrupt.
- `expire_stale_pending` NEVER expires `uncertain`, `retry`, `published`, or `withdrawn` rows.
- `begin_post` commits `state='uncertain'` and `attempt_timestamp` BEFORE any external POST.
[Timeouts & Locks] Initialization serialized by FileLock('<db>.init.lock'); all SQLite ops
honor Deadline via core.sqlite progress handler.
[Side-Effect Policy] Zero disk/SQLite side effects on import or read_summary on absent DB.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mindie_agent.core.api import readonly_snapshot_policy
from mindie_agent.core.locks import FileLock
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError, ExitCode, MindieCoreError
from mindie_agent.core.platform import is_wsl_drvfs, resolve_reporter_db_path
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.diagnostics.api import IssueProvider, OutboxEntry, OutboxState
from mindie_agent.diagnostics.context import is_valid_hex32

__all__ = (
    "ACTIVE_CAPACITY",
    "ACTIVE_STATES",
    "MAX_CONSENT_JSON_BYTES",
    "MAX_INCIDENT_IDS",
    "MAX_PAYLOAD_JSON_BYTES",
    "PENDING_TTL_SECONDS",
    "SCHEMA_VERSION",
    "TERMINAL_MAX_ROWS",
    "TERMINAL_RETENTION_SECONDS",
    "TERMINAL_STATES",
    "Outbox",
    "OutboxCorruptedError",
    "OutboxSummary",
    "QueueFullError",
    "expire_stale_pending",
)

SCHEMA_VERSION = "mindie-outbox/2"
ACTIVE_CAPACITY = 1000
PENDING_TTL_SECONDS = 7.0 * 24.0 * 3600.0
TERMINAL_RETENTION_SECONDS = 30.0 * 24.0 * 3600.0
TERMINAL_MAX_ROWS = 1000
MAX_INCIDENT_IDS = 256
MAX_CONSENT_JSON_BYTES = 8 * 1024
MAX_PAYLOAD_JSON_BYTES = 48 * 1024

ACTIVE_STATES: tuple[OutboxState, ...] = ("pending", "retry", "uncertain")
TERMINAL_STATES: tuple[OutboxState, ...] = (
    "published",
    "withdrawn",
    "expired",
    "exhausted",
    "blocked",
    "permanent-failed",
)
_PRUNABLE_TERMINAL_STATES: tuple[OutboxState, ...] = (
    "expired",
    "exhausted",
    "blocked",
    "permanent-failed",
)
_ALL_STATES_ORDER: tuple[OutboxState, ...] = (*ACTIVE_STATES, *TERMINAL_STATES)

_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS meta (
        key         TEXT PRIMARY KEY,
        value       TEXT NOT NULL,
        updated_at  REAL NOT NULL
    ) WITHOUT ROWID
    """,
    """
    CREATE TABLE IF NOT EXISTS outbox (
        fingerprint       TEXT PRIMARY KEY,
        build_fingerprint TEXT NOT NULL,
        fault_signature   TEXT NOT NULL,
        incident_id       TEXT NOT NULL,
        incident_ids_json TEXT NOT NULL DEFAULT '[]',
        component         TEXT NOT NULL,
        operation         TEXT NOT NULL,
        repository        TEXT NOT NULL,
        provider          TEXT NOT NULL DEFAULT 'gitcode' CHECK (provider IN ('github', 'gitcode')),
        consent_revision  INTEGER NOT NULL,
        consent_json      TEXT NOT NULL,
        payload_json      TEXT NOT NULL,
        first_seen        REAL NOT NULL,
        last_seen         REAL NOT NULL,
        occurrences       INTEGER NOT NULL DEFAULT 1 CHECK (occurrences >= 1),
        state             TEXT NOT NULL DEFAULT 'pending' CHECK (
                              state IN (
                                  'pending', 'retry', 'uncertain',
                                  'published', 'withdrawn', 'expired',
                                  'exhausted', 'blocked', 'permanent-failed'
                              )
                          ),
        attempts          INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
        next_attempt      REAL NOT NULL DEFAULT 0.0,
        lease_until       REAL NOT NULL DEFAULT 0.0,
        lease_token       TEXT,
        attempt_timestamp REAL,
        issue_number      INTEGER,
        issue_url         TEXT,
        last_error        TEXT,
        updated_at        REAL NOT NULL
    ) WITHOUT ROWID
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_outbox_drain_order
        ON outbox (state, next_attempt, first_seen)
        WHERE state IN ('pending', 'retry', 'uncertain')
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_outbox_terminal_prune
        ON outbox (state, last_seen)
        WHERE state IN ('published', 'withdrawn', 'expired', 'exhausted', 'blocked', 'permanent-failed')
    """,
)

_SELECT_COLUMNS = (
    "fingerprint, build_fingerprint, fault_signature, incident_id, incident_ids_json, "
    "component, operation, repository, provider, consent_revision, state, attempts, "
    "occurrences, first_seen, last_seen, next_attempt, attempt_timestamp, "
    "issue_number, issue_url, last_error, payload_json, lease_until"
)


class QueueFullError(RuntimeError):
    """Raised when active outbox capacity (1,000) is full; always reportable=False."""

    category = "prerequisite"
    code = "queue_full"
    reportable = False


class OutboxCorruptedError(MindieCoreError):
    """Existing outbox state cannot be trusted."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="OUTBOX_CORRUPTED",
                         exit_code=ExitCode.RUNTIME_ERROR, reportable=False)

    category = "prerequisite"
    code = "outbox_corrupted"
    reportable = False


@dataclass(frozen=True, slots=True)
class OutboxSummary:
    """Read-only summary of reporter.sqlite3 returned without ever writing to disk."""

    initialized: bool
    counts: tuple[tuple[OutboxState, int], ...] = ()
    corrupted: bool = False
    error: str | None = None


def _compact_receipt_json(
    *,
    build_fingerprint: str,
    fault_signature: str,
    component: str,
    operation: str,
    issue_url: str | None,
    incident_ids: Sequence[str],
) -> str:
    receipt = {
        "build_fingerprint": build_fingerprint,
        "fault_signature": fault_signature,
        "component": component,
        "operation": operation,
        "issue_url": issue_url,
        "incident_ids": list(incident_ids[:16]),
    }
    return json.dumps(receipt, ensure_ascii=True, separators=(",", ":"))


def _parse_incident_ids(raw: str, fingerprint: str) -> list[str]:
    message = f"Invalid incident IDs for outbox fingerprint {fingerprint}"
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise OutboxCorruptedError(message) from exc
    if (
        not isinstance(parsed, list)
        or not 1 <= len(parsed) <= MAX_INCIDENT_IDS
        or not all(isinstance(value, str) and is_valid_hex32(value) for value in parsed)
        or len(set(parsed)) != len(parsed)
    ):
        raise OutboxCorruptedError(message)
    return parsed


def _row_to_entry(row: tuple[object, ...]) -> OutboxEntry:
    inc_ids = tuple(_parse_incident_ids(str(row[4]), str(row[0])))
    return OutboxEntry(
        fingerprint=str(row[0]),
        build_fingerprint=str(row[1]),
        fault_signature=str(row[2]),
        incident_id=str(row[3]),
        incident_ids=inc_ids,
        component=str(row[5]),
        operation=str(row[6]),
        repository=str(row[7]),
        provider=str(row[8]),  # type: ignore[arg-type]
        consent_revision=int(row[9]),  # type: ignore[arg-type]
        state=str(row[10]),  # type: ignore[arg-type]
        attempts=int(row[11]),  # type: ignore[arg-type]
        occurrences=int(row[12]),  # type: ignore[arg-type]
        first_seen=float(row[13]),  # type: ignore[arg-type]
        last_seen=float(row[14]),  # type: ignore[arg-type]
        next_attempt=float(row[15]),  # type: ignore[arg-type]
        attempt_timestamp=float(row[16]) if row[16] is not None else None,  # type: ignore[arg-type]
        issue_number=int(row[17]) if row[17] is not None else None,  # type: ignore[arg-type]
        issue_url=str(row[18]) if row[18] is not None else None,
        last_error=str(row[19]) if row[19] is not None else None,
        payload_json=str(row[20]),
        lease_until=float(row[21]),
    )


def _chmod_dir_0700_best_effort(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(directory, 0o700)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("outbox_directory_chmod_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def _create_exclusive_db_file(db_path: Path) -> None:
    if db_path.exists():
        return
    if is_wsl_drvfs(db_path):
        raise DrvFSUnsupportedError(db_path, "drvfs")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_dir_0700_best_effort(db_path.parent)

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(db_path), flags, 0o600)
    except FileExistsError as exc:
        if not stat.S_ISREG(db_path.lstat().st_mode):
            raise OutboxCorruptedError(f"Invalid outbox database leaf: {db_path}") from exc
        return
    try:
        os.close(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("outbox_fd_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def _require_wal(conn: sqlite3.Connection) -> None:
    row = conn.execute("PRAGMA journal_mode").fetchone()
    if row is None or str(row[0]).lower() != "wal":
        raise OutboxCorruptedError("Outbox requires SQLite WAL journal mode")


def _verify_tables(conn: sqlite3.Connection) -> bool:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('meta', 'outbox')"
    ).fetchall()
    return {str(r[0]) for r in rows} == {"meta", "outbox"}


class Outbox:
    """Transactional 2-table WITHOUT ROWID SQLite Outbox."""

    __slots__ = ("db_path", "_conn", "_capacity")

    def __init__(
        self,
        db_path: Path,
        conn: sqlite3.Connection,
        *,
        capacity: int = ACTIVE_CAPACITY,
    ) -> None:
        self.db_path = db_path
        self._conn = conn
        self._capacity = capacity

    def close(self) -> None:
        try:
            self._conn.close()
        except TimeoutError:
            raise
        except (OSError, sqlite3.Error) as exc:
            record_degraded("OUTBOX_CLOSE_FAILED", f"{type(exc).__name__}: {exc}")
            return

    def __enter__(self) -> Outbox:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @classmethod
    def open_writable(
        cls,
        db_path: Path | str,
        *,
        deadline: Deadline | None = None,
        capacity: int = ACTIVE_CAPACITY,
    ) -> Outbox:
        """Lazily initialize reporter.sqlite3 under FileLock and open via core.sqlite."""
        path = Path(db_path)
        if is_wsl_drvfs(path):
            raise DrvFSUnsupportedError(path, "drvfs")

        init_lock = path.with_name(path.name + ".init.lock")
        with FileLock(init_lock, deadline=deadline):
            existed_nonempty = False
            try:
                if path.exists():
                    existed_nonempty = path.stat().st_size > 0
                else:
                    _create_exclusive_db_file(path)
            except TimeoutError:
                raise
            except OSError:
                raise

            conn = open_database(
                path,
                policy=SqlitePolicy(create=True, readonly=False),
                deadline=deadline,
            )
            assert conn is not None
            try:
                _require_wal(conn)
                now = time.time()
                now_iso = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if existed_nonempty and not _verify_tables(conn):
                        raise OutboxCorruptedError(
                            f"Existing outbox database is missing required tables: {path}"
                        )
                    for stmt in _DDL_STATEMENTS:
                        conn.execute(stmt)
                    conn.executemany(
                        "INSERT OR IGNORE INTO meta (key, value, updated_at) VALUES (?, ?, ?)",
                        (
                            ("schema_version", SCHEMA_VERSION, now),
                            ("active_capacity", str(capacity), now),
                            ("created_at", now_iso, now),
                        ),
                    )
                    conn.execute("COMMIT")
                except BaseException:
                    with suppress(sqlite3.Error):
                        conn.execute("ROLLBACK")
                    raise
            except BaseException:
                conn.close()
                raise
            return cls(path, conn, capacity=capacity)

    @classmethod
    def read_summary(
        cls,
        db_path: Path | str,
        *,
        deadline: Deadline | None = None,
    ) -> OutboxSummary:
        """Pure read-only inspection (0 disk writes when absent; honest error when corrupt)."""
        path = Path(db_path)
        try:
            if not path.exists():
                return OutboxSummary(initialized=False)
            st = path.stat()
            if st.st_size == 0:
                return OutboxSummary(initialized=True, corrupted=True, error="outbox_corrupted")
        except TimeoutError:
            raise
        except OSError as exc:
            return OutboxSummary(
                initialized=True,
                corrupted=True,
                error=f"outbox_unreadable:{type(exc).__name__}",
            )

        conn: sqlite3.Connection | None = None
        try:
            conn = open_database(
                path,
                policy=readonly_snapshot_policy(path, create=False),
                deadline=deadline,
            )
            if conn is None:
                return OutboxSummary(initialized=False)
            if not _verify_tables(conn):
                return OutboxSummary(initialized=True, corrupted=True, error="outbox_corrupted")
            rows = conn.execute(
                "SELECT state, COUNT(*) FROM outbox GROUP BY state"
            ).fetchall()
            counts_map = {str(r[0]): int(r[1]) for r in rows}
            ordered: list[tuple[OutboxState, int]] = [
                (st_name, counts_map[st_name])
                for st_name in _ALL_STATES_ORDER
                if counts_map.get(st_name, 0) > 0
            ]
            return OutboxSummary(initialized=True, counts=tuple(ordered))
        except TimeoutError:
            raise
        except sqlite3.Error:
            return OutboxSummary(initialized=True, corrupted=True, error="outbox_corrupted")
        finally:
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.close()

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _rollback_quiet(self) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
        except sqlite3.Error as exc:
            record_degraded("OUTBOX_ROLLBACK_FAILED", f"{type(exc).__name__}: {exc}")
            return

    def enqueue(
        self,
        *,
        fingerprint: str,
        build_fingerprint: str,
        fault_signature: str,
        incident_id: str,
        component: str,
        operation: str,
        repository: str,
        provider: IssueProvider,
        consent_revision: int,
        consent_json: str,
        payload_json: str,
        seen_at: float | None = None,
        captured_at: float | None = None,
    ) -> bool:
        """[Cohesive-Pipeline] Idempotently enqueue or aggregate an incident into outbox (active cap 1,000)."""
        if not is_valid_hex32(incident_id):
            raise ValueError(f"Invalid incident ID for outbox fingerprint {fingerprint}")
        if len(consent_json.encode("utf-8")) > MAX_CONSENT_JSON_BYTES:
            raise ValueError("consent_json exceeds 8 KiB bound")
        if len(payload_json.encode("utf-8")) > MAX_PAYLOAD_JSON_BYTES:
            raise ValueError("payload_json exceeds 48 KiB bound")

        now = time.time() if seen_at is None else float(seen_at)
        capture_time = now if captured_at is None else captured_at
        self._begin()
        try:
            row = self._conn.execute(
                "SELECT incident_ids_json, state, last_error, occurrences, last_seen "
                "FROM outbox WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()

            if row is not None:
                seen_ids = _parse_incident_ids(str(row[0]), fingerprint)
                cur_state = str(row[1])
                last_seen = float(row[4])
                if incident_id in seen_ids or (
                    cur_state == "expired" and capture_time <= last_seen
                ):
                    self._conn.execute("COMMIT")
                    return False

                seen_ids.append(incident_id)
                if len(seen_ids) > MAX_INCIDENT_IDS:
                    seen_ids = seen_ids[-MAX_INCIDENT_IDS:]
                ids_json = json.dumps(seen_ids, ensure_ascii=True, separators=(",", ":"))
                last_err = str(row[2]) if row[2] is not None else None
                next_last_seen = max(last_seen, now, capture_time)

                if cur_state in ("pending", "retry", "uncertain", "published", "withdrawn"):
                    self._conn.execute(
                        "UPDATE outbox "
                        "SET occurrences = occurrences + 1, "
                        "    last_seen = ?, "
                        "    incident_ids_json = ?, "
                        "    updated_at = ? "
                        "WHERE fingerprint = ?",
                        (next_last_seen, ids_json, now, fingerprint),
                    )
                    self._conn.execute("COMMIT")
                    return True

                if last_err == "submission_uncertain":
                    self._conn.execute(
                        "UPDATE outbox "
                        "SET occurrences = occurrences + 1, "
                        "    last_seen = ?, "
                        "    incident_ids_json = ?, "
                        "    updated_at = ? "
                        "WHERE fingerprint = ?",
                        (next_last_seen, ids_json, now, fingerprint),
                    )
                    self._conn.execute("COMMIT")
                    return True

                active_cnt = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM outbox WHERE state IN ('pending', 'retry', 'uncertain')"
                    ).fetchone()[0]
                )
                if active_cnt >= self._capacity:
                    raise QueueFullError(
                        f"Active outbox capacity reached ({active_cnt}/{self._capacity})"
                    )

                self._conn.execute(
                    "UPDATE outbox "
                    "SET build_fingerprint = ?, fault_signature = ?, incident_id = ?, "
                    "    incident_ids_json = ?, component = ?, operation = ?, "
                    "    repository = ?, provider = ?, consent_revision = ?, "
                    "    consent_json = ?, payload_json = ?, first_seen = ?, "
                    "    last_seen = ?, occurrences = occurrences + 1, "
                    "    state = 'pending', attempts = 0, next_attempt = 0.0, "
                    "    lease_until = 0.0, lease_token = NULL, attempt_timestamp = NULL, "
                    "    last_error = NULL, updated_at = ? "
                    "WHERE fingerprint = ?",
                    (
                        build_fingerprint,
                        fault_signature,
                        incident_id,
                        ids_json,
                        component,
                        operation,
                        repository,
                        provider,
                        consent_revision,
                        consent_json,
                        payload_json,
                        now,
                        next_last_seen,
                        now,
                        fingerprint,
                    ),
                )
                self._conn.execute("COMMIT")
                return True

            active_cnt = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM outbox WHERE state IN ('pending', 'retry', 'uncertain')"
                ).fetchone()[0]
            )
            if active_cnt >= self._capacity:
                raise QueueFullError(
                    f"Active outbox capacity reached ({active_cnt}/{self._capacity})"
                )

            ids_json = json.dumps([incident_id], ensure_ascii=True, separators=(",", ":"))
            self._conn.execute(
                "INSERT INTO outbox ("
                "  fingerprint, build_fingerprint, fault_signature, incident_id, "
                "  incident_ids_json, component, operation, repository, provider, "
                "  consent_revision, consent_json, payload_json, first_seen, last_seen, "
                "  occurrences, state, attempts, next_attempt, lease_until, lease_token, "
                "  attempt_timestamp, issue_number, issue_url, last_error, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'pending', 0, 0.0, "
                "  0.0, NULL, NULL, NULL, NULL, NULL, ?)",
                (
                    fingerprint,
                    build_fingerprint,
                    fault_signature,
                    incident_id,
                    ids_json,
                    component,
                    operation,
                    repository,
                    provider,
                    consent_revision,
                    consent_json,
                    payload_json,
                    now,
                    max(now, capture_time),
                    now,
                ),
            )
            self._conn.execute("COMMIT")
            return True
        except BaseException:
            self._rollback_quiet()
            raise

    def expire_stale_pending(self, *, now: float | None = None) -> int:
        """Expire strictly untouched pending rows (state='pending' AND attempts=0 AND age>=7d)."""
        cur_now = time.time() if now is None else float(now)
        cutoff = cur_now - PENDING_TTL_SECONDS

        self._begin()
        try:
            candidates = self._conn.execute(
                "SELECT fingerprint, build_fingerprint, fault_signature, component, operation, "
                "       issue_url, incident_ids_json "
                "FROM outbox "
                "WHERE state = 'pending' "
                "  AND attempts = 0 "
                "  AND attempt_timestamp IS NULL "
                "  AND first_seen <= ? AND lease_until <= ?",
                (cutoff, cur_now),
            ).fetchall()

            expired_count = 0
            for row in candidates:
                fp = str(row[0])
                compact = _compact_receipt_json(
                    build_fingerprint=str(row[1]),
                    fault_signature=str(row[2]),
                    component=str(row[3]),
                    operation=str(row[4]),
                    issue_url=str(row[5]) if row[5] is not None else None,
                    incident_ids=_parse_incident_ids(str(row[6]), fp),
                )
                cur = self._conn.execute(
                    "UPDATE outbox "
                    "SET state = 'expired', "
                    "    last_error = 'pending_ttl_7d_expired', "
                    "    payload_json = ?, "
                    "    lease_until = 0.0, "
                    "    lease_token = NULL, "
                    "    updated_at = ? "
                    "WHERE fingerprint = ? "
                    "  AND state = 'pending' "
                    "  AND attempts = 0 "
                    "  AND attempt_timestamp IS NULL "
                    "  AND first_seen <= ? AND lease_until <= ?",
                    (compact, cur_now, fp, cutoff, cur_now),
                )
                expired_count += cur.rowcount

            if expired_count > 0:
                self._compact_terminal_locked(cur_now)
            self._conn.execute("COMMIT")
            return expired_count
        except BaseException:
            self._rollback_quiet()
            raise

    def claim_batch(
        self,
        limit: int,
        *,
        lease_token: str,
        lease_ttl_s: float = 300.0,
        provider: IssueProvider | None = None,
        repository: str | None = None,
        expected_consent_revision: int | None = None,
        now: float | None = None,
    ) -> list[OutboxEntry]:
        """Lease up to `limit` eligible active outbox rows for bounded draining."""
        if limit <= 0:
            return []
        cur_now = time.time() if now is None else float(now)
        lease_until = cur_now + max(1.0, lease_ttl_s)

        where_parts = [
            "state IN ('pending', 'retry', 'uncertain')",
            "next_attempt <= ?",
            "lease_until <= ?",
        ]
        params: list[object] = [cur_now, cur_now]
        if provider is not None:
            where_parts.append("provider = ?")
            params.append(provider)
        if repository is not None:
            where_parts.append("repository = ?")
            params.append(repository)
        if expected_consent_revision is not None:
            where_parts.append("consent_revision = ?")
            params.append(int(expected_consent_revision))
        params.append(limit)

        query = (
            f"SELECT {_SELECT_COLUMNS} FROM outbox "
            f"WHERE {' AND '.join(where_parts)} "
            "ORDER BY CASE state WHEN 'uncertain' THEN 0 WHEN 'retry' THEN 1 ELSE 2 END, "
            "         next_attempt ASC, first_seen ASC "
            "LIMIT ?"
        )

        self._begin()
        try:
            # REQ-012: On consent revision advance, withdraw older-revision untouched pending rows
            if expected_consent_revision is not None:
                stale_rev_rows = self._conn.execute(
                    "SELECT fingerprint, build_fingerprint, fault_signature, component, operation, "
                    "       issue_url, incident_ids_json "
                    "FROM outbox "
                    "WHERE state = 'pending' AND consent_revision < ?",
                    (int(expected_consent_revision),),
                ).fetchall()
                for srow in stale_rev_rows:
                    compact = _compact_receipt_json(
                        build_fingerprint=str(srow[1]),
                        fault_signature=str(srow[2]),
                        component=str(srow[3]),
                        operation=str(srow[4]),
                        issue_url=str(srow[5]) if srow[5] is not None else None,
                        incident_ids=_parse_incident_ids(str(srow[6]), str(srow[0])),
                    )
                    self._conn.execute(
                        "UPDATE outbox "
                        "SET state = 'withdrawn', "
                        "    last_error = 'consent_revision_superseded', "
                        "    payload_json = ?, "
                        "    lease_until = 0.0, "
                        "    lease_token = NULL, "
                        "    updated_at = ? "
                        "WHERE fingerprint = ? AND state = 'pending' AND consent_revision < ?",
                        (compact, cur_now, str(srow[0]), int(expected_consent_revision)),
                    )

            rows = self._conn.execute(query, tuple(params)).fetchall()
            claimed: list[OutboxEntry] = []
            for row in rows:
                entry = _row_to_entry(row)
                self._conn.execute(
                    "UPDATE outbox SET lease_token = ?, lease_until = ?, updated_at = ? "
                    "WHERE fingerprint = ?",
                    (lease_token, lease_until, cur_now, entry.fingerprint),
                )
                claimed.append(entry)
            self._conn.execute("COMMIT")
            return claimed
        except BaseException:
            self._rollback_quiet()
            raise

    def release_lease(self, fingerprint: str, *, lease_token: str, now: float | None = None) -> None:
        """Release a claim lease without mutating outbox state or attempts (used by dry-run)."""
        cur_now = time.time() if now is None else float(now)
        self._begin()
        try:
            self._conn.execute(
                "UPDATE outbox SET lease_token = NULL, lease_until = 0.0, updated_at = ? "
                "WHERE fingerprint = ? AND lease_token = ?",
                (cur_now, fingerprint, lease_token),
            )
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_quiet()
            raise

    def begin_post(
        self,
        fingerprint: str,
        *,
        lease_token: str,
        now: float | None = None,
        check_consent: Callable[[], None] | None = None,
    ) -> OutboxEntry:
        """Commit the uncertain attempt before POST, rolling it back if consent changed."""
        cur_now = time.time() if now is None else float(now)
        self._begin()
        try:
            cur = self._conn.execute(
                "UPDATE outbox "
                "SET state = 'uncertain', "
                "    attempts = attempts + 1, "
                "    attempt_timestamp = COALESCE(attempt_timestamp, ?), "
                "    updated_at = ? "
                "WHERE fingerprint = ? "
                "  AND lease_token = ? "
                "  AND state IN ('pending', 'retry', 'uncertain')",
                (cur_now, cur_now, fingerprint, lease_token),
            )
            if cur.rowcount != 1:
                raise RuntimeError(
                    f"begin_post lost lease or state changed for fingerprint={fingerprint}"
                )
            row = self._conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM outbox WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if check_consent is not None:
                check_consent()
            self._conn.execute("COMMIT")
            assert row is not None
            return _row_to_entry(row)
        except BaseException:
            self._rollback_quiet()
            raise

    def mark_published(
        self,
        fingerprint: str,
        *,
        issue_number: int | None,
        issue_url: str | None,
        lease_token: str | None = None,
        now: float | None = None,
    ) -> None:
        """Mark row published, compact payload to minimal receipt, and prune stale terminals."""
        cur_now = time.time() if now is None else float(now)
        self._begin()
        try:
            row = self._conn.execute(
                "SELECT build_fingerprint, fault_signature, component, operation, incident_ids_json "
                "FROM outbox WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if row is None:
                self._conn.execute("COMMIT")
                return
            compact = _compact_receipt_json(
                build_fingerprint=str(row[0]),
                fault_signature=str(row[1]),
                component=str(row[2]),
                operation=str(row[3]),
                issue_url=issue_url,
                incident_ids=_parse_incident_ids(str(row[4]), fingerprint),
            )
            if lease_token is not None:
                self._conn.execute(
                    "UPDATE outbox "
                    "SET state = 'published', issue_number = ?, issue_url = ?, "
                    "    last_error = NULL, payload_json = ?, lease_until = 0.0, "
                    "    lease_token = NULL, updated_at = ? "
                    "WHERE fingerprint = ? AND (lease_token = ? OR lease_token IS NULL)",
                    (issue_number, issue_url, compact, cur_now, fingerprint, lease_token),
                )
            else:
                self._conn.execute(
                    "UPDATE outbox "
                    "SET state = 'published', issue_number = ?, issue_url = ?, "
                    "    last_error = NULL, payload_json = ?, lease_until = 0.0, "
                    "    lease_token = NULL, updated_at = ? "
                    "WHERE fingerprint = ?",
                    (issue_number, issue_url, compact, cur_now, fingerprint),
                )
            self._compact_terminal_locked(cur_now)
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_quiet()
            raise

    def mark_retry(
        self,
        fingerprint: str,
        *,
        next_attempt: float,
        last_error: str,
        keep_uncertain: bool = False,
        now: float | None = None,
    ) -> None:
        """Schedule backoff retry; keeps state='uncertain' when POST or window is uncertain."""
        cur_now = time.time() if now is None else float(now)
        target_state: OutboxState = "uncertain" if keep_uncertain else "retry"
        self._begin()
        try:
            self._conn.execute(
                "UPDATE outbox "
                "SET state = CASE WHEN state = 'uncertain' THEN 'uncertain' ELSE ? END, "
                "    next_attempt = ?, "
                "    last_error = ?, "
                "    lease_until = 0.0, "
                "    lease_token = NULL, "
                "    updated_at = ? "
                "WHERE fingerprint = ?",
                (target_state, float(next_attempt), last_error[:256], cur_now, fingerprint),
            )
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_quiet()
            raise

    def mark_terminal(
        self,
        fingerprint: str,
        *,
        state: OutboxState,
        last_error: str | None = None,
        now: float | None = None,
    ) -> None:
        """Transition row to a terminal state, compact payload, and run bounded terminal pruning."""
        if state not in TERMINAL_STATES:
            raise ValueError(f"Not a terminal outbox state: {state!r}")
        cur_now = time.time() if now is None else float(now)
        self._begin()
        try:
            row = self._conn.execute(
                "SELECT build_fingerprint, fault_signature, component, operation, "
                "       issue_url, incident_ids_json "
                "FROM outbox WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if row is None:
                self._conn.execute("COMMIT")
                return
            compact = _compact_receipt_json(
                build_fingerprint=str(row[0]),
                fault_signature=str(row[1]),
                component=str(row[2]),
                operation=str(row[3]),
                issue_url=str(row[4]) if row[4] is not None else None,
                incident_ids=_parse_incident_ids(str(row[5]), fingerprint),
            )
            self._conn.execute(
                "UPDATE outbox "
                "SET state = ?, last_error = ?, payload_json = ?, "
                "    lease_until = 0.0, lease_token = NULL, updated_at = ? "
                "WHERE fingerprint = ?",
                (state, last_error[:256] if last_error else None, compact, cur_now, fingerprint),
            )
            self._compact_terminal_locked(cur_now)
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_quiet()
            raise

    def _compact_terminal_locked(self, now: float) -> None:
        """Prune prunable terminal rows older than 30d or exceeding 1,000 rows (keep published/withdrawn)."""
        cutoff = now - TERMINAL_RETENTION_SECONDS
        self._conn.execute(
            "DELETE FROM outbox "
            "WHERE state IN ('expired', 'exhausted', 'blocked', 'permanent-failed') "
            "  AND last_seen <= ?",
            (cutoff,),
        )
        total_prunable = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM outbox "
                "WHERE state IN ('expired', 'exhausted', 'blocked', 'permanent-failed')"
            ).fetchone()[0]
        )
        overflow = total_prunable - TERMINAL_MAX_ROWS
        if overflow > 0:
            self._conn.execute(
                "DELETE FROM outbox WHERE fingerprint IN ("
                "  SELECT fingerprint FROM outbox "
                "  WHERE state IN ('expired', 'exhausted', 'blocked', 'permanent-failed') "
                "  ORDER BY last_seen ASC LIMIT ?"
                ")",
                (overflow,),
            )

    def get_entry(self, fingerprint: str) -> OutboxEntry | None:
        row = self._conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM outbox WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def list_entries(self, *, states: Sequence[OutboxState] | None = None) -> list[OutboxEntry]:
        if states:
            placeholders = ",".join("?" for _ in states)
            rows = self._conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM outbox WHERE state IN ({placeholders}) "
                "ORDER BY first_seen ASC",
                tuple(states),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM outbox ORDER BY first_seen ASC"
            ).fetchall()
        return [_row_to_entry(r) for r in rows]

    @classmethod
    def read_entries_readonly(
        cls,
        db_path: Path | str,
        *,
        deadline: Deadline | None = None,
    ) -> tuple[OutboxEntry, ...]:
        """Strictly read-only row fetch (0 disk writes when DB absent; used by --dry-run)."""
        path = Path(db_path)
        try:
            if not path.exists() and not path.is_symlink():
                return ()
            st = path.lstat()
        except TimeoutError:
            raise
        except OSError as exc:
            raise OutboxCorruptedError(f"Cannot inspect outbox: {type(exc).__name__}") from exc
        if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
            raise OutboxCorruptedError("Expected a nonempty regular outbox database")
        if is_wsl_drvfs(path):
            raise OutboxCorruptedError("Read-only outbox on WSL DrvFS is unsupported")

        conn: sqlite3.Connection | None = None
        try:
            conn = open_database(
                path,
                policy=readonly_snapshot_policy(path, create=False),
                deadline=deadline,
            )
            if conn is None or not _verify_tables(conn):
                raise OutboxCorruptedError("Read-only outbox schema unavailable")
            # An immutable SQLite handle reports DELETE even for a WAL database.
            # The on-disk SQLite read/write format bytes confirm WAL without opening a writer.
            with path.open("rb") as stream:
                header = stream.read(20)
            if not header.startswith(b"SQLite format 3\x00") or header[18:20] != b"\x02\x02":
                raise OutboxCorruptedError("Read-only outbox requires a WAL database")
            rows = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM outbox ORDER BY first_seen ASC"
            ).fetchall()
            return tuple(_row_to_entry(r) for r in rows)
        except TimeoutError:
            raise
        except (sqlite3.Error, OSError, DrvFSUnsupportedError) as exc:
            raise OutboxCorruptedError(f"Cannot read outbox: {type(exc).__name__}") from exc
        finally:
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.close()


def expire_stale_pending(
    *,
    db_path: Path | str | None = None,
    diagnostics_root: Path | str | None = None,
    now: float | None = None,
    deadline: Deadline | None = None,
) -> int:
    """Zero-create maintenance helper expiring untouched >7d pending rows only if reporter.sqlite3 exists."""
    target_db = Path(db_path) if db_path is not None else resolve_reporter_db_path(diagnostics_root)
    try:
        conn = open_database(
            target_db, policy=SqlitePolicy(create=False, readonly=False), deadline=deadline,
        )
        if conn is None:
            return 0
        with Outbox(target_db, conn) as outbox:
            if not _verify_tables(conn):
                raise OutboxCorruptedError("Existing outbox database is missing required tables")
            return outbox.expire_stale_pending(now=now)
    except sqlite3.Error as exc:
        raise OutboxCorruptedError("Unable to expire pending outbox rows") from exc
