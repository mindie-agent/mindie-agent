# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Authoritative SQLite database opener enforcing DrvFS, WAL size bounds, Deadline, and Cancellation.

[Role] Single sanctioned SQLite connection entrypoint (open_database) across mindie-agent.
[Invariants]
- Imports only Tier-0 core modules (outcome, platform) and Python stdlib.
- Read-only or create=False on a missing file returns None without creating files or dirs.
- Writable opens MUST call is_wsl_drvfs() first and raise DrvFSUnsupportedError on hit
  (never downgrading to DELETE mode).
- Configures WAL + wal_autocheckpoint + journal_size_limit + busy_timeout + synchronous +
  foreign_keys once on writable opens, or busy_timeout + query_only on read-only opens.
- Never auto-unlinks corrupt databases; sqlite3.DatabaseError propagates untouched.
[Timeouts & Locks] Honors Deadline and optional cancel_token via sqlite3 progress handler
translating interrupted queries into TimeoutError; sets PRAGMA busy_timeout once per connection.
[Side-Effect Policy] Zero side effects on import or when short-circuited on missing DB.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError, PreconditionError
from mindie_agent.core.platform import is_wsl_drvfs, sqlite_file_uri

__all__ = [
    "SqlitePolicy",
    "apply_deadline_busy_timeout",
    "execute_with_deadline",
    "open_database",
    "transaction",
]

_LOGGER = logging.getLogger(__name__)
_VALID_SYNCHRONOUS = frozenset({"NORMAL", "FULL"})
_VALID_JOURNAL_MODES = frozenset({"WAL"})
_VALID_TX_MODES = frozenset({"DEFERRED", "IMMEDIATE", "EXCLUSIVE"})


@dataclass(frozen=True, slots=True)
class SqlitePolicy:
    """Immutable policy governing SQLite connection creation, bounded WAL, and timeout."""

    create: bool = True
    readonly: bool = False
    busy_timeout_ms: int = 5000
    synchronous: Literal["NORMAL", "FULL"] = "NORMAL"
    journal_mode: Literal["WAL"] = "WAL"
    progress_steps: int = 1000
    wal_autocheckpoint: int = 1000
    journal_size_limit: int = 67_108_864
    # The caller guarantees a checkpointed snapshot with no writers for the connection lifetime.
    sealed_snapshot: bool = False


_DEFAULT_SQLITE_POLICY = SqlitePolicy()


def _remaining_seconds(deadline: Deadline | float | None) -> float | None:
    return None if deadline is None else Deadline.from_monotonic(deadline).remaining_s()


def _tighter_deadline(
    base: Deadline | None,
    override: Deadline | float | None,
) -> Deadline | None:
    if override is None:
        return base
    over_dl = Deadline.from_monotonic(override)
    return over_dl if base is None else base.tighter(over_dl)


def _check_cancel_token(cancel_token: Any | None, *, context: str) -> None:
    if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
        reason = getattr(cancel_token, "reason", None) or "cancelled"
        raise TimeoutError(f"SQLite {context} cancelled: {reason}")


def _set_raw_busy_timeout(conn: sqlite3.Connection, busy_ms: int) -> None:
    cur = sqlite3.Cursor(conn)
    prev = bool(getattr(conn, "_mindie_internal_busy_timeout", False))
    try:
        if isinstance(conn, _DeadlineConnection):
            conn._mindie_internal_busy_timeout = True
        cur.execute(f"PRAGMA busy_timeout = {int(busy_ms)};")
    finally:
        if isinstance(conn, _DeadlineConnection):
            conn._mindie_internal_busy_timeout = prev
        cur.close()


def apply_deadline_busy_timeout(
    conn: sqlite3.Connection,
    deadline_monotonic: Deadline | float | None,
    *,
    max_busy_timeout_ms: int = 5000,
) -> int:
    """Clamp connection PRAGMA busy_timeout to the remaining monotonic deadline (in ms).

    Raises `TimeoutError` immediately if `deadline_monotonic` has already expired.
    """
    if max_busy_timeout_ms < 0:
        raise ValueError("max_busy_timeout_ms must be >= 0")
    rem_s = _remaining_seconds(deadline_monotonic)
    if rem_s is None:
        busy_ms = int(max_busy_timeout_ms)
    else:
        if rem_s <= 0.0:
            raise TimeoutError("SQLite deadline already expired")
        busy_ms = min(int(max_busy_timeout_ms), max(1, int(rem_s * 1000)))
    _set_raw_busy_timeout(conn, busy_ms)
    return busy_ms


def _translate_operational_error(
    exc: sqlite3.OperationalError,
    *,
    deadline: Deadline | float | None,
    cancel_token: Any | None,
    clamped_by_deadline: bool,
) -> None:
    msg_lower = str(exc).lower()
    if "interrupted" in msg_lower or "locked" in msg_lower or "busy" in msg_lower:
        _check_cancel_token(cancel_token, context="operation")
        rem_s = _remaining_seconds(deadline)
        if rem_s is not None and (rem_s <= 0.0 or (clamped_by_deadline and rem_s <= 0.015)):
            raise TimeoutError("SQLite operation interrupted by deadline") from exc


class _DeadlineCursor(sqlite3.Cursor):
    """Cursor wrapper enforcing per-statement busy_timeout clamping and TimeoutError translation."""

    def _prepare_statement(self, sql: str | None = None) -> bool:
        cancel_token: Any = getattr(self.connection, "_mindie_cancel_token", None)
        _check_cancel_token(cancel_token, context="operation")
        deadline: Deadline | None = getattr(self.connection, "_mindie_deadline", None)
        if deadline is None:
            return False
        if deadline.is_expired():
            raise TimeoutError("SQLite operation deadline already expired")
        if sql is not None and sql.lstrip().lower().startswith("pragma busy_timeout"):
            return False
        policy_ms = int(getattr(self.connection, "_mindie_busy_timeout_ms", 5000))
        applied_ms = apply_deadline_busy_timeout(
            self.connection,
            deadline,
            max_busy_timeout_ms=policy_ms,
        )
        return applied_ms < policy_ms

    def _run_checked(
        self,
        fn: Any,
        *args: Any,
        sql: str | None = None,
        pre_clamped: bool = False,
        **kwargs: Any,
    ) -> Any:
        clamped = self._prepare_statement(sql=sql) if sql is not None else pre_clamped
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as exc:
            _translate_operational_error(
                exc,
                deadline=getattr(self.connection, "_mindie_deadline", None),
                cancel_token=getattr(self.connection, "_mindie_cancel_token", None),
                clamped_by_deadline=clamped,
            )
            raise

    def _execute_prepared(
        self,
        sql: str,
        parameters: Any = (),
        *,
        clamped: bool = False,
    ) -> _DeadlineCursor:
        return self._run_checked(super().execute, sql, parameters, sql=None, pre_clamped=clamped)

    def execute(self, sql: str, parameters: Any = ()) -> _DeadlineCursor:
        return self._run_checked(super().execute, sql, parameters, sql=sql)

    def executemany(self, sql: str, seq_of_parameters: Any) -> _DeadlineCursor:
        return self._run_checked(super().executemany, sql, seq_of_parameters, sql=sql)

    def executescript(self, sql_script: str) -> _DeadlineCursor:
        return self._run_checked(super().executescript, sql_script, sql=sql_script)

    def fetchone(self) -> Any:
        return self._run_checked(super().fetchone)

    def fetchmany(self, size: int | None = None) -> list[Any]:
        if size is None:
            return self._run_checked(super().fetchmany)
        return self._run_checked(super().fetchmany, size)

    def fetchall(self) -> list[Any]:
        return self._run_checked(super().fetchall)

    def __next__(self) -> Any:
        return self._run_checked(super().__next__)


class _DeadlineConnection(sqlite3.Connection):
    """Connection subclass wiring _DeadlineCursor for automatic TimeoutError translation."""

    _mindie_deadline: Deadline | None = None
    _mindie_cancel_token: Any = None
    _mindie_busy_timeout_ms: int = 5000
    _mindie_internal_busy_timeout: bool = False

    def set_authorizer(self, authorizer_callback: Any) -> None:
        if authorizer_callback is None:
            super().set_authorizer(None)
            return

        def _wrapped_authorizer(
            action_code: int,
            arg1: str | None,
            arg2: str | None,
            db_name: str | None,
            trigger_name: str | None,
        ) -> int:
            if (
                self._mindie_internal_busy_timeout
                and action_code == sqlite3.SQLITE_PRAGMA
                and (arg1 or "").lower() == "busy_timeout"
            ):
                return sqlite3.SQLITE_OK
            return int(authorizer_callback(action_code, arg1, arg2, db_name, trigger_name))

        super().set_authorizer(_wrapped_authorizer)

    def cursor(self, factory: Any = _DeadlineCursor) -> Any:
        return super().cursor(factory)

    def execute(self, sql: str, parameters: Any = ()) -> _DeadlineCursor:
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Any) -> _DeadlineCursor:
        return self.cursor().executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> _DeadlineCursor:
        return self.cursor().executescript(sql_script)


def execute_with_deadline(
    conn: sqlite3.Connection,
    sql: str,
    parameters: Any = (),
    *,
    deadline: Deadline | float | None = None,
    max_busy_timeout_ms: int | None = None,
) -> sqlite3.Cursor:
    """Execute a SQLite statement after clamping PRAGMA busy_timeout to the remaining deadline."""
    cancel_token: Any = getattr(conn, "_mindie_cancel_token", None)
    _check_cancel_token(cancel_token, context="execute")
    prev_deadline: Deadline | None = getattr(conn, "_mindie_deadline", None)
    eff_deadline = _tighter_deadline(prev_deadline, deadline)
    prev_busy_ms = int(getattr(conn, "_mindie_busy_timeout_ms", 5000))
    if max_busy_timeout_ms is not None and int(max_busy_timeout_ms) < 0:
        raise ValueError("max_busy_timeout_ms must be >= 0")
    cap_ms = int(max_busy_timeout_ms) if max_busy_timeout_ms is not None else prev_busy_ms
    clamped = False
    if eff_deadline is not None:
        applied = apply_deadline_busy_timeout(conn, eff_deadline, max_busy_timeout_ms=cap_ms)
        clamped = applied < cap_ms
    elif max_busy_timeout_ms is not None:
        apply_deadline_busy_timeout(conn, None, max_busy_timeout_ms=cap_ms)
    is_dl_conn = isinstance(conn, _DeadlineConnection)
    swapped_dl = is_dl_conn and eff_deadline is not prev_deadline
    swapped_busy = is_dl_conn and cap_ms != prev_busy_ms
    if swapped_dl:
        conn._mindie_deadline = eff_deadline
    if swapped_busy:
        conn._mindie_busy_timeout_ms = cap_ms
    try:
        if is_dl_conn:
            return conn.cursor()._execute_prepared(sql, parameters, clamped=clamped)
        return conn.execute(sql, parameters)
    except sqlite3.OperationalError as exc:
        _translate_operational_error(
            exc,
            deadline=eff_deadline,
            cancel_token=cancel_token,
            clamped_by_deadline=clamped,
        )
        raise
    finally:
        if swapped_dl:
            conn._mindie_deadline = prev_deadline
        if swapped_busy:
            conn._mindie_busy_timeout_ms = prev_busy_ms


@contextlib.contextmanager
def transaction(
    conn: sqlite3.Connection,
    *,
    mode: Literal["DEFERRED", "IMMEDIATE", "EXCLUSIVE"] = "IMMEDIATE",
    deadline: Deadline | float | None = None,
    max_busy_timeout_ms: int | None = None,
) -> Iterator[sqlite3.Connection]:
    """Run an explicit SQLite transaction clamping PRAGMA busy_timeout on BEGIN, statements, and COMMIT."""
    if mode not in _VALID_TX_MODES:
        raise ValueError(f"Unsupported SQLite transaction mode: {mode!r}")
    if max_busy_timeout_ms is not None and int(max_busy_timeout_ms) < 0:
        raise ValueError("max_busy_timeout_ms must be >= 0")
    cancel_token: Any = getattr(conn, "_mindie_cancel_token", None)
    _check_cancel_token(cancel_token, context="transaction")
    prev_deadline: Deadline | None = getattr(conn, "_mindie_deadline", None)
    eff_deadline = _tighter_deadline(prev_deadline, deadline)
    prev_busy_ms = int(getattr(conn, "_mindie_busy_timeout_ms", 5000))
    cap_ms = int(max_busy_timeout_ms) if max_busy_timeout_ms is not None else prev_busy_ms
    is_dl_conn = isinstance(conn, _DeadlineConnection)
    swapped_dl = is_dl_conn and eff_deadline is not prev_deadline
    swapped_busy = is_dl_conn and cap_ms != prev_busy_ms
    if swapped_dl:
        conn._mindie_deadline = eff_deadline
    if swapped_busy:
        conn._mindie_busy_timeout_ms = cap_ms
    try:
        execute_with_deadline(
            conn,
            f"BEGIN {mode};",
            deadline=eff_deadline,
            max_busy_timeout_ms=cap_ms,
        )
        try:
            yield conn
            execute_with_deadline(
                conn,
                "COMMIT;",
                deadline=eff_deadline,
                max_busy_timeout_ms=cap_ms,
            )
        except BaseException as exc:
            if not conn.in_transaction:
                raise
            raw_cur = sqlite3.Cursor(conn)
            if is_dl_conn:
                conn._mindie_deadline = None
                conn._mindie_cancel_token = None
            try:
                raw_cur.execute("ROLLBACK;")
            except sqlite3.Error as rb_exc:
                _LOGGER.warning("SQLite rollback failed after %s: %s", type(exc).__name__, rb_exc)
                exc.add_note(f"SQLite rollback failed: {rb_exc}")
            finally:
                if is_dl_conn:
                    conn._mindie_deadline = eff_deadline
                    conn._mindie_cancel_token = cancel_token
                raw_cur.close()
            raise
    finally:
        if swapped_dl:
            conn._mindie_deadline = prev_deadline
        if swapped_busy:
            conn._mindie_busy_timeout_ms = prev_busy_ms


def _validate_policy(policy: SqlitePolicy) -> None:
    if policy.sealed_snapshot and not policy.readonly:
        raise ValueError("SqlitePolicy.sealed_snapshot requires readonly=True")
    if policy.busy_timeout_ms < 0:
        raise ValueError("SqlitePolicy.busy_timeout_ms must be >= 0")
    if policy.progress_steps <= 0:
        raise ValueError("SqlitePolicy.progress_steps must be > 0")
    if policy.wal_autocheckpoint < 0:
        raise ValueError("SqlitePolicy.wal_autocheckpoint must be >= 0")
    if policy.journal_size_limit < 0:
        raise ValueError("SqlitePolicy.journal_size_limit must be >= 0")
    if policy.synchronous not in _VALID_SYNCHRONOUS:
        raise ValueError(f"Unsupported SqlitePolicy.synchronous: {policy.synchronous!r}")
    if policy.journal_mode not in _VALID_JOURNAL_MODES:
        raise ValueError(f"Unsupported SqlitePolicy.journal_mode: {policy.journal_mode!r}")


def open_database(
    path: Path | str,
    *,
    policy: SqlitePolicy = _DEFAULT_SQLITE_POLICY,
    deadline: Deadline | None = None,
    cancel_token: Any | None = None,
    mountinfo_path: Path | None = None,
) -> sqlite3.Connection | None:
    """Open a SQLite database enforcing zero-empty-DB, DrvFS blocking, bounded WAL, Deadline, and cancel_token."""
    _validate_policy(policy)
    db_path = Path(path)

    # Step 1: Zero empty DB short-circuit on readonly or create=False.
    if (policy.readonly or not policy.create) and not db_path.exists():
        return None

    # Step 2: Hard-block writable SQLite WAL on WSL2 DrvFS/9p (never downgrade to DELETE).
    if not policy.readonly:
        is_drvfs = (
            is_wsl_drvfs(db_path) if mountinfo_path is None
            else is_wsl_drvfs(db_path, mountinfo_path=mountinfo_path)
        )
        if is_drvfs:
            raise DrvFSUnsupportedError(db_path, "drvfs")

    if cancel_token is not None and bool(getattr(cancel_token, "is_cancelled", False)):
        reason = getattr(cancel_token, "reason", None) or "cancelled"
        raise TimeoutError(f"SQLite open cancelled: {reason}")
    if deadline is not None and deadline.is_expired():
        raise TimeoutError(f"SQLite open deadline already expired: {db_path}")

    if not policy.readonly and policy.create:
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        except TimeoutError:
            raise
        except OSError:
            raise

    # Step 3: Build Windows-long-path-safe file:// URI and open with autocommit.
    uri = sqlite_file_uri(db_path, readonly=policy.readonly)
    # The caller must guarantee the snapshot stays sealed for the connection's lifetime.
    if policy.sealed_snapshot and "immutable=" not in uri:
        uri += f"{'&' if '?' in uri else '?'}immutable=1"
    timeout_s = policy.busy_timeout_ms / 1000.0
    if deadline is not None:
        timeout_s = min(timeout_s, max(0.0, deadline.remaining_s()))

    conn: _DeadlineConnection = sqlite3.connect(
        uri,
        uri=True,
        timeout=timeout_s,
        isolation_level=None,
        factory=_DeadlineConnection,
    )
    try:
        # Step 4: Arm progress handler before PRAGMAs so even WAL init honors deadline/cancel_token.
        conn._mindie_busy_timeout_ms = int(policy.busy_timeout_ms)
        conn._mindie_deadline = deadline
        conn._mindie_cancel_token = cancel_token

        def _progress() -> int:
            active_token = conn._mindie_cancel_token
            active_deadline = conn._mindie_deadline
            if active_token is not None and bool(getattr(active_token, "is_cancelled", False)):
                return 1
            return int(active_deadline is not None and active_deadline.is_expired())

        conn.set_progress_handler(_progress, policy.progress_steps)

        # Step 5: Single PRAGMA setup matching writable vs read-only mode (PERF-025 WAL bounds).
        apply_deadline_busy_timeout(conn, deadline, max_busy_timeout_ms=int(policy.busy_timeout_ms))
        if policy.readonly:
            conn.execute("PRAGMA query_only = ON;")
            if not policy.sealed_snapshot:
                try:
                    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                except sqlite3.OperationalError as exc:
                    if (getattr(exc, "sqlite_errorcode", 0) & 0xFF) in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY) and not (Path(f"{db_path}-wal").exists() or Path(f"{db_path}-shm").exists()):
                        conn.close()
                        return open_database(db_path, policy=replace(policy, sealed_snapshot=True), deadline=deadline, cancel_token=cancel_token, mountinfo_path=mountinfo_path)
                    raise
        else:
            mode = conn.execute(f"PRAGMA journal_mode = {policy.journal_mode};").fetchone()
            if mode != ("wal",):
                raise PreconditionError(
                    "SQLITE_WAL_UNAVAILABLE", f"SQLite reported journal mode {mode!r} for {db_path}.",
                    "Use a database and filesystem that support writable SQLite WAL.",
                )
            conn.execute(f"PRAGMA wal_autocheckpoint = {int(policy.wal_autocheckpoint)};")
            conn.execute(f"PRAGMA journal_size_limit = {int(policy.journal_size_limit)};")
            conn.execute(f"PRAGMA synchronous = {policy.synchronous};")
            conn.execute("PRAGMA foreign_keys = ON;")
        return conn
    except BaseException:
        # Step 6: Never auto-unlink corrupt databases; close handle and re-raise verbatim.
        try:
            conn.close()
        except TimeoutError:
            raise
        except (OSError, sqlite3.Error) as close_exc:
            _ = close_exc
        raise
