# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P2-5 (core/sqlite.py COMMIT rollback & busy cap)."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.core import sqlite as core_sqlite
from mindie_agent.core.outcome import Deadline, PreconditionError


@pytest.mark.tier1
def test_t1p_transaction_rolls_back_when_deadline_expires_before_commit(tmp_path: Path) -> None:
    """H1H2 P2-5: Deadline expiring right before COMMIT MUST rollback and leave in_transaction=False."""
    db_path = tmp_path / "commit_rollback.sqlite3"
    conn = core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000))
    assert conn and db_path.is_file()
    try:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT);")
        conn.execute("INSERT INTO items(val) VALUES ('committed-before');")

        short_dl = Deadline.from_timeout(0.08, cleanup_grace_s=0.0)
        with (
            pytest.raises(TimeoutError),
            core_sqlite.transaction(conn, deadline=short_dl),
        ):
            conn.execute("INSERT INTO items(val) VALUES ('must-rollback');")
            # Let deadline expire right before exiting the context manager (before COMMIT).
            time.sleep(0.12)

        assert conn.in_transaction is False, "Failed COMMIT left connection stuck in_transaction=True!"
        rows = conn.execute("SELECT val FROM items ORDER BY id;").fetchall()
        assert rows == [("committed-before",)], f"Uncommitted write leaked after expired COMMIT: {rows}"
    finally:
        conn.close()


@pytest.mark.tier1
def test_t1p_execute_with_deadline_applies_explicit_busy_cap_once(tmp_path: Path) -> None:
    """H1H2 P2-5: Cursor preparation MUST NOT overwrite execute_with_deadline()'s explicit 5ms cap."""
    # 1. File-backed _DeadlineConnection with 5000ms policy and 2s deadline
    db_path = tmp_path / "busy_cap.sqlite3"
    conn = core_sqlite.open_database(
        db_path,
        policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000),
        deadline=Deadline.from_timeout(2.0, cleanup_grace_s=0.0),
    )
    assert conn and db_path.is_file()
    try:
        dl_2s = Deadline.from_timeout(2.0, cleanup_grace_s=0.0)
        row = core_sqlite.execute_with_deadline(
            conn,
            "SELECT 1;",
            deadline=dl_2s,
            max_busy_timeout_ms=5,
        ).fetchone()
        assert row == (1,)
        observed = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        assert observed == 5, f"Explicit 5ms busy cap was overwritten to {observed}ms!"

        # 2. Inside transaction(..., max_busy_timeout_ms=5), plain conn.execute() also honors 5ms cap
        with core_sqlite.transaction(conn, deadline=dl_2s, max_busy_timeout_ms=5):
            conn.execute("SELECT 1;").fetchone()
            tx_observed = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
            assert tx_observed == 5, f"Transaction 5ms busy cap was overwritten to {tx_observed}ms!"
    finally:
        conn.close()


@pytest.mark.tier1
def test_explicit_sealed_snapshot_does_not_create_sidecars(tmp_path: Path) -> None:
    db_path = tmp_path / "clean_closed.sqlite3"
    wconn = core_sqlite.open_database(db_path)
    assert wconn and db_path.is_file()
    try:
        wconn.execute("CREATE TABLE t (k TEXT PRIMARY KEY);")
        wconn.execute("INSERT INTO t(k) VALUES ('a');")
    finally:
        wconn.close()

    assert set(tmp_path.iterdir()) == {db_path}

    rconn = core_sqlite.open_database(
        db_path, policy=core_sqlite.SqlitePolicy(readonly=True, sealed_snapshot=True),
    )
    assert rconn and not rconn.in_transaction
    try:
        assert rconn.execute("SELECT k FROM t;").fetchall() == [("a",)]
        assert set(tmp_path.iterdir()) == {db_path}
    finally:
        rconn.close()


@pytest.mark.tier1
def test_live_readonly_connection_observes_writer_started_after_open(tmp_path: Path) -> None:
    db_path = tmp_path / "事件 ledger #%25.sqlite3"
    with closing(core_sqlite.open_database(db_path)) as writer:
        assert writer.execute("PRAGMA journal_mode;").fetchone() == ("wal",)
        writer.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY);")
        writer.execute("INSERT INTO events VALUES (1);")
    assert list(tmp_path.iterdir()) == [db_path]

    with closing(core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(readonly=True))) as reader:
        assert reader.execute("SELECT seq FROM events;").fetchall() == [(1,)]
        with closing(core_sqlite.open_database(db_path)) as writer:
            writer.execute("INSERT INTO events VALUES (2);")
            assert reader.execute("SELECT seq FROM events ORDER BY seq;").fetchall() == [(1,), (2,)]


@pytest.mark.tier1
def test_writable_open_rejects_real_sqlite_mode_without_wal(tmp_path: Path) -> None:
    db_path = tmp_path / "memory ledger.sqlite3"
    uri = f"{db_path.as_uri()}?mode=memory"
    with pytest.raises(PreconditionError, match="memory") as failure:
        core_sqlite.open_database(db_path, _uri_override=uri)
    assert failure.value.error_code == "SQLITE_WAL_UNAVAILABLE"
    assert not list(tmp_path.iterdir())


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX directory write permissions")
def test_clean_wal_readonly_open_in_chmod_0555_dir_succeeds_without_sidecars(
    tmp_path: Path,
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 0o555 does not restrict root UID 0")
    ro_dir = tmp_path / "ro_wal"
    ro_dir.mkdir()
    db_path = ro_dir / "clean.sqlite3"
    with closing(core_sqlite.open_database(db_path)) as writer:
        writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY);")
        writer.execute("INSERT INTO items VALUES (42);")
    assert set(ro_dir.iterdir()) == {db_path}
    os.chmod(ro_dir, 0o555)
    try:
        from mindie_agent.core.api import readonly_snapshot_policy
        pol = readonly_snapshot_policy(db_path)
        assert pol.sealed_snapshot is True
        with closing(core_sqlite.open_database(db_path, policy=pol)) as conn:
            assert conn is not None
            assert conn.execute("SELECT id FROM items;").fetchall() == [(42,)]
        # Also verify open_database(readonly=True) without sealed_snapshot recovers cleanly in 0o555 dir.
        with closing(core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(readonly=True))) as conn2:
            assert conn2 is not None
            assert conn2.execute("SELECT id FROM items;").fetchall() == [(42,)]
        assert set(ro_dir.iterdir()) == {db_path}
    finally:
        os.chmod(ro_dir, 0o755)


@pytest.mark.tier1
def test_bug52_concurrent_open_database_on_fresh_db_and_wal_skip_honor_deadline(tmp_path: Path) -> None:
    """BUG-52: concurrent open_database(fresh_db) retries DELETE->WAL lock contention and skips WAL write when set."""

    def worker(tid: int, db_path: Path, barrier: threading.Barrier) -> None:
        barrier.wait(timeout=5.0)
        with closing(core_sqlite.open_database(db_path)) as conn:
            assert conn is not None
            conn.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, tid INTEGER);")
            conn.execute("INSERT INTO items (tid) VALUES (?);", (tid,))

    # 1. 12 threads simultaneously opening a brand-new DB (3 rounds) -> 0 SQLITE_BUSY/LOCKED errors.
    for round_idx in range(3):
        db_path = tmp_path / f"fresh_{round_idx}.sqlite3"
        barrier = threading.Barrier(12)
        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(worker, tid, db_path, barrier) for tid in range(12)]
            for future in futures:
                future.result(timeout=15.0)
        with closing(core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(readonly=True))) as ro:
            assert ro is not None
            assert ro.execute("SELECT COUNT(*) FROM items;").fetchone() == (12,)

    # 2. Already-WAL DB skips redundant PRAGMA journal_mode = WAL write lock even under active reader.
    wal_db = tmp_path / "already_wal.sqlite3"
    with closing(core_sqlite.open_database(wal_db)) as init_conn:
        assert init_conn is not None
        init_conn.execute("CREATE TABLE t (x INTEGER);")
    with closing(core_sqlite.open_database(wal_db)) as conn2:
        assert conn2 is not None
        assert conn2.execute("PRAGMA journal_mode;").fetchone() == ("wal",)

    # 3. Exhausted deadline during persistent EXCLUSIVE lock raises TimeoutError cleanly (never hangs).
    locked_db = tmp_path / "locked_delete.sqlite3"
    raw = sqlite3.connect(str(locked_db), isolation_level=None)
    try:
        raw.execute("CREATE TABLE t (x INTEGER);")
        raw.execute("BEGIN EXCLUSIVE;")
        with pytest.raises(TimeoutError):
            core_sqlite.open_database(
                locked_db,
                policy=core_sqlite.SqlitePolicy(busy_timeout_ms=5000),
                deadline=Deadline.from_timeout(0.15, cleanup_grace_s=0.0),
            )
    finally:
        raw.execute("ROLLBACK;")
        raw.close()
