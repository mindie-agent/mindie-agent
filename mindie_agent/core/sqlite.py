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
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, cast, overload

if TYPE_CHECKING:
    from typing import ParamSpec

from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError, PreconditionError
from mindie_agent.core.platform import is_wsl_drvfs, sqlite_file_uri
from mindie_agent.core.result import CancellationToken

__all__ = [
    "SqlitePolicy",
    "apply_deadline_busy_timeout",
    "execute_with_deadline",
    "open_database",
    "readonly_snapshot_policy",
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


def readonly_snapshot_policy(
    path: Path | str,
    *,
    create: bool = False,
    busy_timeout_ms: int = 5000,
    progress_steps: int = 1000,
) -> SqlitePolicy:
    """Return a read-only policy, sealing the snapshot only when WAL sidecars are absent."""
    db_path = Path(path)
    return SqlitePolicy(
        create=create,
        readonly=True,
        busy_timeout_ms=busy_timeout_ms,
        progress_steps=progress_steps,
        sealed_snapshot=not (Path(f"{db_path}-wal").exists() or Path(f"{db_path}-shm").exists()),
    )


if TYPE_CHECKING:
    _P = ParamSpec("_P")
_T = TypeVar("_T")
_CursorT = TypeVar("_CursorT", bound=sqlite3.Cursor)


class _FetchMany(Protocol):
    def __call__(self, size: int = 1, /) -> list[object]: ...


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


def _token_cancelled(cancel_token: object | None) -> bool:
    if cancel_token is None:
        return False
    try:
        is_cancelled = cast(CancellationToken, cancel_token).is_cancelled
    except AttributeError:
        # Callers can supply opaque tokens without a cancellation flag.
        is_cancelled = False
    return bool(is_cancelled)


def _check_cancel_token(cancel_token: object | None, *, context: str) -> None:
    if _token_cancelled(cancel_token):
        try:
            reason = cast(CancellationToken, cancel_token).reason
        except AttributeError:
            reason = "cancelled"
        raise TimeoutError(f"SQLite {context} cancelled: {reason or 'cancelled'}")


def _set_raw_busy_timeout(conn: sqlite3.Connection, busy_ms: int) -> None:
    cur = sqlite3.Cursor(conn)
    managed = conn if isinstance(conn, _DeadlineConnection) else None
    prev = bool(managed._mindie_internal_busy_timeout) if managed is not None else False
    try:
        if managed is not None:
            managed._mindie_internal_busy_timeout = True
        cur.execute(f"PRAGMA busy_timeout = {int(busy_ms)};")
    finally:
        if managed is not None:
            managed._mindie_internal_busy_timeout = prev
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
    cancel_token: object | None,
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
        conn = self.connection
        if not isinstance(conn, _DeadlineConnection):
            return False
        _check_cancel_token(conn._mindie_cancel_token, context="operation")
        deadline = conn._mindie_deadline
        if deadline is None:
            return False
        if deadline.is_expired():
            raise TimeoutError("SQLite operation deadline already expired")
        if sql is not None and sql.lstrip().lower().startswith("pragma busy_timeout"):
            return False
        policy_ms = int(conn._mindie_busy_timeout_ms)
        applied_ms = apply_deadline_busy_timeout(
            conn,
            deadline,
            max_busy_timeout_ms=policy_ms,
        )
        return applied_ms < policy_ms

    def _run_checked(
        self,
        sql: str | None,
        pre_clamped: bool,
        fn: Callable[_P, _T],
        /,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _T:
        clamped = self._prepare_statement(sql=sql) if sql is not None else pre_clamped
        try:
            return fn(*args, **kwargs)
        except sqlite3.OperationalError as exc:
            conn = self.connection
            if isinstance(conn, _DeadlineConnection):
                _translate_operational_error(
                    exc,
                    deadline=conn._mindie_deadline,
                    cancel_token=conn._mindie_cancel_token,
                    clamped_by_deadline=clamped,
                )
            raise

    def _execute_prepared(
        self,
        sql: str,
        parameters: object = (),
        *,
        clamped: bool = False,
    ) -> _DeadlineCursor:
        execute = cast(Callable[[str, object], _DeadlineCursor], super().execute)
        return self._run_checked(None, clamped, execute, sql, parameters)

    def execute(self, sql: str, parameters: object = ()) -> _DeadlineCursor:
        execute = cast(Callable[[str, object], _DeadlineCursor], super().execute)
        return self._run_checked(sql, False, execute, sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Iterable[object]) -> _DeadlineCursor:
        executemany = cast(Callable[[str, Iterable[object]], _DeadlineCursor], super().executemany)
        return self._run_checked(sql, False, executemany, sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> _DeadlineCursor:
        return cast(_DeadlineCursor, self._run_checked(sql_script, False, super().executescript, sql_script))

    def fetchone(self) -> object:
        return self._run_checked(None, False, cast(Callable[[], object], super().fetchone))

    def fetchmany(self, size: int | None = None) -> list[object]:
        fetchmany = cast(_FetchMany, super().fetchmany)
        if size is None:
            return self._run_checked(None, False, fetchmany)
        return self._run_checked(None, False, fetchmany, size)

    def fetchall(self) -> list[object]:
        return self._run_checked(None, False, cast(Callable[[], list[object]], super().fetchall))

    def __next__(self) -> object:
        return self._run_checked(None, False, cast(Callable[[], object], super().__next__))


class _DeadlineConnection(sqlite3.Connection):
    """Connection subclass wiring _DeadlineCursor for automatic TimeoutError translation."""

    _mindie_deadline: Deadline | None = None
    _mindie_cancel_token: object | None = None
    _mindie_busy_timeout_ms: int = 5000
    _mindie_internal_busy_timeout: bool = False

    def set_authorizer(
        self, authorizer_callback: Callable[[int, str | None, str | None, str | None, str | None], int] | None,
    ) -> None:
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

    @overload
    def cursor(self, factory: None = None) -> sqlite3.Cursor: ...

    @overload
    def cursor(self, factory: Callable[[sqlite3.Connection], _CursorT]) -> _CursorT: ...

    def cursor(
        self, factory: Callable[[sqlite3.Connection], sqlite3.Cursor] | None = _DeadlineCursor,
    ) -> sqlite3.Cursor:
        create_cursor = cast(
            Callable[[Callable[[sqlite3.Connection], sqlite3.Cursor] | None], sqlite3.Cursor],
            super().cursor,
        )
        return create_cursor(factory)

    def execute(self, sql: str, parameters: object = ()) -> _DeadlineCursor:
        return cast(_DeadlineCursor, self.cursor()).execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Iterable[object]) -> _DeadlineCursor:
        return cast(_DeadlineCursor, self.cursor()).executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> _DeadlineCursor:
        return cast(_DeadlineCursor, self.cursor()).executescript(sql_script)


def execute_with_deadline(
    conn: sqlite3.Connection,
    sql: str,
    parameters: object = (),
    *,
    deadline: Deadline | float | None = None,
    max_busy_timeout_ms: int | None = None,
) -> sqlite3.Cursor:
    """Execute a SQLite statement after clamping PRAGMA busy_timeout to the remaining deadline."""
    dl_conn = conn if isinstance(conn, _DeadlineConnection) else None
    cancel_token = dl_conn._mindie_cancel_token if dl_conn is not None else None
    _check_cancel_token(cancel_token, context="execute")
    prev_deadline = dl_conn._mindie_deadline if dl_conn is not None else None
    eff_deadline = _tighter_deadline(prev_deadline, deadline)
    prev_busy_ms = int(dl_conn._mindie_busy_timeout_ms) if dl_conn is not None else _DEFAULT_SQLITE_POLICY.busy_timeout_ms
    if max_busy_timeout_ms is not None and int(max_busy_timeout_ms) < 0:
        raise ValueError("max_busy_timeout_ms must be >= 0")
    cap_ms = int(max_busy_timeout_ms) if max_busy_timeout_ms is not None else prev_busy_ms
    clamped = False
    if eff_deadline is not None:
        applied = apply_deadline_busy_timeout(conn, eff_deadline, max_busy_timeout_ms=cap_ms)
        clamped = applied < cap_ms
    elif max_busy_timeout_ms is not None:
        apply_deadline_busy_timeout(conn, None, max_busy_timeout_ms=cap_ms)
    swapped_dl = eff_deadline is not prev_deadline
    swapped_busy = cap_ms != prev_busy_ms
    if dl_conn is not None:
        if swapped_dl:
            dl_conn._mindie_deadline = eff_deadline
        if swapped_busy:
            dl_conn._mindie_busy_timeout_ms = cap_ms
    try:
        if dl_conn is not None:
            return cast(_DeadlineCursor, dl_conn.cursor())._execute_prepared(sql, parameters, clamped=clamped)
        return cast(Callable[[str, object], sqlite3.Cursor], conn.execute)(sql, parameters)
    except sqlite3.OperationalError as exc:
        _translate_operational_error(
            exc,
            deadline=eff_deadline,
            cancel_token=cancel_token,
            clamped_by_deadline=clamped,
        )
        raise
    finally:
        if dl_conn is not None:
            if swapped_dl:
                dl_conn._mindie_deadline = prev_deadline
            if swapped_busy:
                dl_conn._mindie_busy_timeout_ms = prev_busy_ms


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
    dl_conn = conn if isinstance(conn, _DeadlineConnection) else None
    cancel_token = dl_conn._mindie_cancel_token if dl_conn is not None else None
    _check_cancel_token(cancel_token, context="transaction")
    prev_deadline = dl_conn._mindie_deadline if dl_conn is not None else None
    eff_deadline = _tighter_deadline(prev_deadline, deadline)
    prev_busy_ms = int(dl_conn._mindie_busy_timeout_ms) if dl_conn is not None else _DEFAULT_SQLITE_POLICY.busy_timeout_ms
    cap_ms = int(max_busy_timeout_ms) if max_busy_timeout_ms is not None else prev_busy_ms
    swapped_dl = eff_deadline is not prev_deadline
    swapped_busy = cap_ms != prev_busy_ms
    if dl_conn is not None:
        if swapped_dl:
            dl_conn._mindie_deadline = eff_deadline
        if swapped_busy:
            dl_conn._mindie_busy_timeout_ms = cap_ms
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
            if isinstance(conn, _DeadlineConnection):
                conn._mindie_deadline = None
                conn._mindie_cancel_token = None
            try:
                raw_cur.execute("ROLLBACK;")
            except sqlite3.Error as rb_exc:
                _LOGGER.warning("SQLite rollback failed after %s: %s", type(exc).__name__, rb_exc)
                add_note: object
                add_note = getattr(exc, "add_note", None)
                note = cast(object, add_note)
                if callable(note):
                    cast(Callable[[str], None], note)(f"SQLite rollback failed: {rb_exc}")
            finally:
                if dl_conn is not None:
                    dl_conn._mindie_deadline = eff_deadline
                    dl_conn._mindie_cancel_token = cancel_token
                raw_cur.close()
            raise
    finally:
        if dl_conn is not None:
            if swapped_dl:
                dl_conn._mindie_deadline = prev_deadline
            if swapped_busy:
                dl_conn._mindie_busy_timeout_ms = prev_busy_ms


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


def _is_sqlite_busy_or_locked(exc: sqlite3.OperationalError) -> bool:
    code: object
    code = getattr(exc, "sqlite_errorcode", None)
    error_code = cast(object, code)
    if isinstance(error_code, int) and error_code:
        return (error_code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    msg = str(exc).lower()
    return "database is locked" in msg or "database table is locked" in msg or "busy" in msg


def _ensure_wal_mode(
    conn: _DeadlineConnection,
    db_path: Path,
    policy: SqlitePolicy,
    deadline: Deadline | None,
    cancel_token: object | None,
) -> None:
    """Ensure writable WAL mode without redundant write-lock upgrades, retrying SQLITE_BUSY/LOCKED."""
    budget_s = max(0.0, policy.busy_timeout_ms / 1000.0)
    if deadline is not None:
        budget_s = min(budget_s, max(0.0, deadline.remaining_s()))
    wait_until = time.monotonic() + budget_s
    delay = 0.005
    attempt = 0
    while True:
        _check_cancel_token(cancel_token, context="open")
        if deadline is not None and deadline.is_expired():
            raise TimeoutError(f"SQLite WAL setup deadline expired: {db_path}")
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()
            if mode != ("wal",):
                mode = conn.execute(f"PRAGMA journal_mode = {policy.journal_mode};").fetchone()
            break
        except TimeoutError:
            raise
        except sqlite3.OperationalError as exc:
            if not _is_sqlite_busy_or_locked(exc):
                raise
            rem = wait_until - time.monotonic()
            if deadline is not None:
                rem = min(rem, deadline.remaining_s())
            if rem <= 0.0:
                if deadline is not None and deadline.is_expired():
                    raise TimeoutError(f"SQLite WAL setup deadline expired: {db_path}") from exc
                raise
            _LOGGER.debug("SQLite WAL setup lock retry attempt=%d for %s: %s", attempt + 1, db_path, exc)
            jitter_ms = (
                os.getpid() ^ threading.get_ident() ^ (time.monotonic_ns() >> 7) ^ (attempt * 13)
            ) & 15
            time.sleep(min(delay + jitter_ms * 0.001, rem))
            delay = min(delay * 2.0, 0.05)
            attempt += 1
            if deadline is not None:
                apply_deadline_busy_timeout(conn, deadline, max_busy_timeout_ms=int(policy.busy_timeout_ms))
    if mode != ("wal",):
        raise PreconditionError(
            "SQLITE_WAL_UNAVAILABLE",
            f"SQLite reported journal mode {mode!r} for {db_path}.",
            "Use a database and filesystem that support writable SQLite WAL.",
        )


def open_database(
    path: Path | str,
    *,
    policy: SqlitePolicy = _DEFAULT_SQLITE_POLICY,
    deadline: Deadline | None = None,
    cancel_token: object | None = None,
    mountinfo_path: Path | None = None,
    _uri_override: str | None = None,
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

    _check_cancel_token(cancel_token, context="open")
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
    uri = sqlite_file_uri(db_path, readonly=policy.readonly) if _uri_override is None else _uri_override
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
            return int(_token_cancelled(active_token) or (active_deadline is not None and active_deadline.is_expired()))

        conn.set_progress_handler(_progress, policy.progress_steps)

        # Step 5: Single PRAGMA setup matching writable vs read-only mode (PERF-025 WAL bounds).
        apply_deadline_busy_timeout(conn, deadline, max_busy_timeout_ms=int(policy.busy_timeout_ms))
        if policy.readonly:
            conn.execute("PRAGMA query_only = ON;")
            if not policy.sealed_snapshot:
                try:
                    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                except sqlite3.OperationalError as exc:
                    error_data = cast(Mapping[str, object], vars(exc))
                    sqlite_code = cast(int, error_data.get("sqlite_errorcode", 0))
                    if (sqlite_code & 0xFF) in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY) and not (Path(f"{db_path}-wal").exists() or Path(f"{db_path}-shm").exists()):
                        conn.close()
                        return open_database(db_path, policy=replace(policy, sealed_snapshot=True), deadline=deadline, cancel_token=cancel_token, mountinfo_path=mountinfo_path)
                    raise
        else:
            _ensure_wal_mode(conn, db_path, policy, deadline, cancel_token)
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
