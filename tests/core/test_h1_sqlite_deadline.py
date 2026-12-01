# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regression tests for core/sqlite.py deadline-clamped PRAGMA busy_timeout (Codex P1 #10)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from mindie_agent.core import sqlite as core_sqlite
from mindie_agent.core.outcome import Deadline


@pytest.mark.tier1
@pytest.mark.parametrize("connection_timeout", [None, 10.0])
def test_transaction_deadline_interrupts_query_and_rolls_back(
    tmp_path: Path, connection_timeout: float | None,
) -> None:
    connection_deadline = Deadline.from_timeout(connection_timeout) if connection_timeout else None
    conn = core_sqlite.open_database(
        tmp_path / "progress.sqlite3",
        policy=core_sqlite.SqlitePolicy(progress_steps=1),
        deadline=connection_deadline,
    )
    assert conn and not conn.in_transaction
    try:
        conn.execute("CREATE TABLE entries (value INTEGER)")
        with (
            pytest.raises(TimeoutError, match="interrupted by deadline"),
            core_sqlite.transaction(conn, deadline=Deadline.from_timeout(0.02)),
        ):
            conn.execute("INSERT INTO entries VALUES (1)")
            conn.execute(
                "WITH RECURSIVE seq(n) AS (VALUES(1) "
                "UNION ALL SELECT n + 1 FROM seq WHERE n < 100000) SELECT sum(n) FROM seq"
            ).fetchone()
        assert not conn.in_transaction
        assert conn.execute("SELECT count(*) FROM entries").fetchone() == (0,)
    finally:
        conn.close()


@pytest.mark.tier1
def test_open_database_clamps_pragma_busy_timeout_to_remaining_deadline(tmp_path: Path) -> None:
    """open_database() MUST clamp PRAGMA busy_timeout to remaining deadline, never overwrite with 5000ms."""
    db_path = tmp_path / "clamped.sqlite3"
    dl = Deadline.from_timeout(0.25, cleanup_grace_s=0.05)
    conn = core_sqlite.open_database(
        db_path,
        policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000),
        deadline=dl,
    )
    assert conn and not conn.in_transaction
    try:
        busy_ms = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert 1 <= busy_ms <= 300, f"Expected PRAGMA busy_timeout clamped to <=300ms, got {busy_ms}ms"
        conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT);")
    finally:
        conn.close()

    # Read-only open MUST also clamp PRAGMA busy_timeout to remaining deadline.
    ro_dl = Deadline.from_timeout(0.2, cleanup_grace_s=0.05)
    ro_conn = core_sqlite.open_database(
        db_path,
        policy=core_sqlite.SqlitePolicy(readonly=True, busy_timeout_ms=5000),
        deadline=ro_dl,
    )
    assert ro_conn and not ro_conn.in_transaction
    try:
        ro_busy_ms = int(ro_conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert 1 <= ro_busy_ms <= 250, f"Expected readonly busy_timeout clamped to <=250ms, got {ro_busy_ms}ms"
    finally:
        ro_conn.close()

    # Already-expired deadline raises TimeoutError immediately.
    expired = Deadline(deadline_monotonic=time.monotonic() - 0.1, cleanup_grace_s=0.0)
    with pytest.raises(TimeoutError):
        core_sqlite.open_database(db_path, deadline=expired)


@pytest.mark.tier1
def test_apply_deadline_busy_timeout_and_transaction_reclamp(tmp_path: Path) -> None:
    """apply_deadline_busy_timeout, transaction(), and execute_with_deadline() clamp per-statement."""
    db_path = tmp_path / "helper.sqlite3"
    conn = core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000))
    assert conn and not conn.in_transaction
    try:
        # 1. Raw monotonic float deadline clamps busy_timeout cleanly.
        dl_mono = time.monotonic() + 0.35
        applied = core_sqlite.apply_deadline_busy_timeout(conn, dl_mono, max_busy_timeout_ms=5000)
        observed = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert 1 <= applied <= 400
        assert observed == applied

        # 2. Expired deadline raises TimeoutError immediately.
        with pytest.raises(TimeoutError):
            core_sqlite.apply_deadline_busy_timeout(conn, time.monotonic() - 0.05, max_busy_timeout_ms=5000)

        # 3. transaction() clamps PRAGMA busy_timeout and commits cleanly on success.
        tx_dl = Deadline.from_timeout(0.4, cleanup_grace_s=0.05)
        with core_sqlite.transaction(conn, deadline=tx_dl):
            tx_busy = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
            assert 1 <= tx_busy <= 450
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT);")
            core_sqlite.execute_with_deadline(
                conn,
                "INSERT INTO items(val) VALUES (?);",
                ("ok",),
                deadline=tx_dl,
            )
        assert conn.execute("SELECT val FROM items;").fetchall() == [("ok",)]

        # 4. transaction() rolls back cleanly when an exception occurs inside the block.
        with (
            pytest.raises(RuntimeError, match="boom"),
            core_sqlite.transaction(conn, deadline=Deadline.from_timeout(1.0, cleanup_grace_s=0.05)),
        ):
            conn.execute("INSERT INTO items(val) VALUES (?);", ("rolled-back",))
            raise RuntimeError("boom")
        assert conn.execute("SELECT val FROM items;").fetchall() == [("ok",)]

        # 5. Tighter per-transaction deadline overrides a longer connection deadline without widening.
        long_conn = core_sqlite.open_database(
            db_path,
            policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000),
            deadline=Deadline.from_timeout(10.0, cleanup_grace_s=0.5),
        )
        assert long_conn and not long_conn.in_transaction
        try:
            short_dl = Deadline.from_timeout(0.25, cleanup_grace_s=0.05)
            with core_sqlite.transaction(long_conn, deadline=short_dl):
                assert long_conn.execute("SELECT count(*) FROM items;").fetchone() == (1,)
                inside_busy = int(long_conn.execute("PRAGMA busy_timeout;").fetchone()[0])
                assert 1 <= inside_busy <= 300
        finally:
            long_conn.close()
    finally:
        conn.close()


@pytest.mark.tier1
def test_contended_sqlite_write_lock_aborts_at_deadline_not_5s_policy(tmp_path: Path) -> None:
    """A contended BEGIN IMMEDIATE MUST fail at the ~150ms deadline, NOT wait 5000ms for policy busy_timeout."""
    db_path = tmp_path / "contended.sqlite3"
    init_conn = core_sqlite.open_database(db_path)
    assert init_conn and db_path.is_file()
    try:
        init_conn.execute("CREATE TABLE lock_test (id INTEGER PRIMARY KEY);")
    finally:
        init_conn.close()

    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def _holder() -> None:
        hconn = core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(create=False))
        assert hconn and not hconn.in_transaction
        try:
            hconn.execute("BEGIN IMMEDIATE;")
            hconn.execute("INSERT INTO lock_test DEFAULT VALUES;")
            lock_acquired.set()
            release_lock.wait(timeout=6.0)
            hconn.execute("ROLLBACK;")
        finally:
            hconn.close()

    holder_thread = threading.Thread(target=_holder, daemon=True)
    holder_thread.start()
    assert lock_acquired.wait(timeout=3.0), "Holder failed to acquire BEGIN IMMEDIATE lock"
    try:
        # Open connection with 5000ms policy but tight 180ms deadline, then wait 60ms before contending.
        dl = Deadline.from_timeout(0.22, cleanup_grace_s=0.02)
        waiter = core_sqlite.open_database(
            db_path,
            policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000),
            deadline=dl,
        )
        assert waiter and not waiter.in_transaction
        try:
            time.sleep(0.05)
            t0 = time.monotonic()
            with (
                pytest.raises(TimeoutError),
                core_sqlite.transaction(waiter, deadline=dl),
            ):
                waiter.execute("INSERT INTO lock_test DEFAULT VALUES;")
            elapsed = time.monotonic() - t0
            assert elapsed < 1.2, f"Contended write waited {elapsed:.2f}s (ignored clamped deadline!)"
        finally:
            waiter.close()
    finally:
        release_lock.set()
        holder_thread.join(timeout=3.0)
    assert not holder_thread.is_alive()
    reader = core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(readonly=True))
    assert reader and not reader.in_transaction
    try:
        assert reader.execute("SELECT count(*) FROM lock_test").fetchone() == (0,)
    finally:
        reader.close()
