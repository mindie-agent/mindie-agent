# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-session handoffs on a real campaign database. No device access."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.outcome import PreconditionError, StateCorruptError
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.exp.tasks import TaskBoard


@pytest.fixture
def board(tmp_path: Path) -> TaskBoard:
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("C", max_card_seconds=90)
    return TaskBoard(ledger, "C")


def test_cli_handoff_survives_worker_retirement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], board: TaskBoard,
) -> None:
    def run(action: str, *flags: str) -> dict:
        rc = main(["exp", "task", action, "--campaign", " C ", "--ledger",
                   str(board.ledger.db_path), *flags, "--json"])
        response = json.loads(capsys.readouterr().out)
        assert rc == 0, response
        return response["payload"]

    before = board.ledger.get_campaign_status("C")
    assert run("list") == {"campaign_id": "C", "tasks": []}
    task = ("--task", "layout")
    worker = (*task, "--owner", "codex-a")
    run("add", *task, "--brief", "Check layout conversion on R0", "--scope", "layout")
    claim = run("claim", *worker, "--ttl", "30")
    assert claim["attempt"] == 1 and claim["state"] == "claimed"
    assert run("list")["tasks"] == [claim]
    assert run("claim", *worker, "--ttl", "3600") == claim
    renewed = run("renew", *worker, "--attempt", "1", "--ttl", "900")
    assert renewed["expires_at"] > claim["expires_at"]
    patch = tmp_path / "original.patch"
    data = b"diff --git a/layout.py b/layout.py\n--- a/layout.py\n+++ b/layout.py\n@@ -1 +1 @@\n-x\n+y\n"
    patch.write_bytes(data)
    submitted = run("submit", *worker, "--attempt", "1", "--file", str(patch))
    assert submitted["state"] == "submitted"
    assert submitted["sha256"] == hashlib.sha256(data).hexdigest()
    assert submitted["size_bytes"] == len(data)
    assert run("submit", *worker, "--attempt", "1", "--file", str(patch)) == submitted
    patch.unlink()
    assert run("list")["tasks"] == [submitted]
    recovered = tmp_path / "dsh-session" / "new.patch"
    assert run("recover", *task, "--output", str(recovered)) == submitted
    assert recovered.read_bytes() == data
    assert board.ledger.list_experiments("C") == ()
    assert board.ledger.get_campaign_status("C").budget == before.budget


def test_compact_queue_survives_truncated_briefs(
    board: TaskBoard, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    def listing(*options: str) -> dict:
        rc = main(["exp", "task", "list", "--campaign", "C", "--ledger",
                   str(board.ledger.db_path), "--data-home", str(tmp_path), *options, "--json"])
        response = json.loads(capsys.readouterr().out)
        assert rc == 0, response
        return response

    board.add("prepare", "Pin baseline")
    board.claim("prepare", "dsh")
    handoff = tmp_path / "pin"
    handoff.write_text("R0")
    board.submit("prepare", "dsh", 1, handoff)
    board.add("active", "Profile", depends_on=["prepare"], scopes=["trace"])
    active = board.claim("active", "agy")
    board.add("conflict", "Trace", scopes=["trace"])
    board.add("dependent", "Inspect", depends_on=["active"])
    ready = [f"kernel-{i}" for i in range(25)]
    for task_id in ready:
        board.add(task_id, "检查实测热点" * 90, depends_on=["prepare"])
    response = listing()
    assert response["truncated"] is True
    raw = Path(response["spill"]["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == response["spill"]["sha256"]
    assert len(json.loads(raw)["tasks"]) == 29
    queue = listing("--compact")
    assert not queue.get("truncated")
    assert queue["payload"] == {
        "campaign_id": "C", "ready": ready, "blocked": ["conflict", "dependent"],
        "claimed": ["active"], "reconcile": [], "submitted": ["prepare"], "plan_ids": [],
    }
    assert listing("--task", "active")["payload"]["tasks"][0]["owner"] == active.owner
    board.requeue("active", "agy", 1, confirmed_stopped=True)
    assert listing("--compact")["payload"]["ready"] == ["active", "conflict", *ready]
    board.claim("conflict", "codex")
    assert "active" in listing("--compact")["payload"]["blocked"]


@pytest.mark.parametrize("same_task", [True, False])
def test_two_claimants_cannot_share_a_task_or_scope(board: TaskBoard, same_task: bool) -> None:
    board.add("a", "Edit layout", scopes=["layout", "kernel"])
    board.add("b", "Edit scheduler", scopes=["batch", "kernel"])
    barrier = Barrier(2, timeout=5)

    def compete(task_id: str, worker: str) -> str:
        new_session = TaskBoard(ExperimentLedger(board.ledger.db_path), "C")
        barrier.wait()
        try:
            return new_session.claim(task_id, worker).state
        except PreconditionError as exc:
            return exc.error_code

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(compete, "a", "codex")
        second = pool.submit(compete, "a" if same_task else "b", "dsh")
        assert {first.result(), second.result()} == {
            "claimed", "TASK_NOT_PENDING" if same_task else "TASK_SCOPE_BUSY"
        }
    assert sorted(t.state for t in board.list_tasks()) == ["claimed", "pending"]


def test_task_collections_reject_scalar_strings(board: TaskBoard) -> None:
    board.add("a", "First")
    board.add("b", "Second")
    with pytest.raises(ValueError, match="depends_on"):
        board.add("dependent", "Requires ab", depends_on="ab")
    with pytest.raises(ValueError, match="scopes"):
        board.add("worker", "Needs layout", scopes="layout")
    assert [task.task_id for task in board.list_tasks()] == ["a", "b"]


def test_task_identifiers_are_canonical_across_attempts(board: TaskBoard, tmp_path: Path) -> None:
    task_id = " layout "
    initial = board.add(task_id, "Edit")
    assert initial.task_id == "layout"
    assert board.add("layout", "Edit") == initial
    session = TaskBoard(board.ledger, " C ")
    assert session.claim(task_id, "worker") == board.claim("layout", "worker")
    session.renew(task_id, "worker", 1)
    session.requeue(task_id, "worker", 1, confirmed_stopped=True)
    assert board.claim(task_id, "worker").attempt == 2
    artifact = tmp_path / "patch"
    artifact.write_bytes(b"layout")
    delivered = session.submit(task_id, "worker", 2, artifact)
    assert board.submit("layout", "worker", 2, artifact) == delivered
    assert session.recover(task_id, tmp_path / "copy") == delivered
    assert board.add("next", "Review", depends_on=[task_id]).depends_on == ("layout",)
    with pytest.raises(ValueError):
        session.claim("../layout", "worker")


def test_dependencies_and_rolling_refill(board: TaskBoard, tmp_path: Path) -> None:
    with pytest.raises(PreconditionError):
        board.add("self", "Loop", depends_on=["self"])
    board.add("a", "Layout", scopes=["op"])
    board.add("b", "Independent")
    board.add("c", "Consume layout", depends_on=["a"], scopes=["op"])
    board.add("d", "Join", depends_on=["b", "a"])
    board.claim("a", "codex")
    board.claim("b", "dsh")
    with pytest.raises(PreconditionError, match="Waiting"):
        board.claim("c", "agy")
    artifact = tmp_path / "a.txt"
    artifact.write_text("evidence from A")
    delivery = board.submit("a", "codex", 1, artifact)
    assert board.add("a", "Layout", scopes=["op"]) == delivery
    assert board.submit("a", "codex", 1, artifact) == delivery
    with pytest.raises(PreconditionError):
        board.add("a", "Mutated")
    with pytest.raises(PreconditionError):
        board.requeue("a", "codex", 1, confirmed_stopped=True)
    artifact.write_text("different")
    with pytest.raises(PreconditionError):
        board.submit("a", "codex", 1, artifact)
    assert board.claim("c", "agy").state == "claimed"
    with pytest.raises(PreconditionError, match="Waiting"):
        board.claim("d", "agy")
    board.submit("b", "dsh", 1, artifact)
    assert board.claim("d", "codex-2").state == "claimed"
    board.ledger.init_campaign("other")
    assert TaskBoard(board.ledger, "other").list_tasks() == ()


def test_expired_attempt_holds_scope_until_reconciled(board: TaskBoard, tmp_path: Path) -> None:
    board.add("first", "Stalled", scopes=["compile"])
    board.add("next", "Blocked", scopes=["compile"])
    board.claim("first", "worker")
    artifact = tmp_path / "result"
    artifact.write_bytes(b"old")
    conn = open_database(board.ledger.db_path, policy=SqlitePolicy(create=False))
    assert conn is not None
    with closing(conn):
        conn.execute("UPDATE optimization_tasks SET expires_at=1 WHERE task_id='first'")
    assert board.list_tasks()[0].state == "reconcile"
    queue = board.queue()
    assert queue.reconcile == ("first",) and queue.blocked == ("next",) and not queue.ready
    with pytest.raises(PreconditionError):
        board.claim("first", "other")
    with pytest.raises(PreconditionError):
        board.claim("first", "worker")
    with pytest.raises(PreconditionError):
        board.claim("next", "other")
    with pytest.raises(PreconditionError):
        board.renew("first", "worker", 1)
    with pytest.raises(PreconditionError):
        board.submit("first", "worker", 1, artifact)
    with pytest.raises(PreconditionError):
        board.requeue("first", "worker", 1, confirmed_stopped=False)
    board.requeue("first", "worker", 1, confirmed_stopped=True)
    assert board.claim("first", "worker").attempt == 2
    with pytest.raises(PreconditionError):
        board.submit("first", "worker", 1, artifact)
    with pytest.raises(PreconditionError):
        board.requeue("first", "worker", 1, confirmed_stopped=True)
    with pytest.raises(PreconditionError):
        board.submit("first", "wrong", 2, artifact)
    artifact.write_bytes(b"new")
    board.submit("first", "worker", 2, artifact)
    assert board.claim("next", "other").attempt == 1


def test_submission_size_integrity_and_non_overwrite(board: TaskBoard, tmp_path: Path) -> None:
    board.add("t", "Handoff")
    with pytest.raises(ValueError):
        board.claim("t", "codex", ttl=0)
    board.claim("t", "dsh")
    artifact = tmp_path / "file"
    for size in (0, 8*1024*1024+1):
        with artifact.open("wb") as out:
            out.truncate(size)
        with pytest.raises(ValueError):
            board.submit("t", "dsh", 1, artifact)
    artifact.write_bytes(b"verified")
    board.submit("t", "dsh", 1, artifact)
    artifact.write_bytes(b"newer local file")
    with pytest.raises(FileExistsError):
        board.recover("t", artifact)
    assert artifact.read_bytes() == b"newer local file"
    conn = open_database(board.ledger.db_path, policy=SqlitePolicy(create=False))
    assert conn is not None
    with closing(conn):
        conn.execute("UPDATE optimization_tasks SET content=? WHERE task_id='t'", (b"tampered",))
    missing = tmp_path / "recovered"
    with pytest.raises(StateCorruptError):
        board.recover("t", missing)
    artifact.write_bytes(b"verified")
    with pytest.raises(StateCorruptError):
        board.submit("t", "dsh", 1, artifact)
    assert not missing.exists()


def test_corrupt_predecessor_blocks_new_and_replayed_claims(
    board: TaskBoard, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    board.add("source", "Layout")
    board.claim("source", "worker")
    artifact = tmp_path / "patch"
    artifact.write_bytes(b"original")
    board.submit("source", "worker", 1, artifact)
    board.add("active", "Inspect", depends_on=["source"])
    board.add("pending", "Test", depends_on=["source"])
    active = board.claim("active", "reader")
    assert board.claim("active", "reader") == active
    before = board.list_tasks()
    conn = open_database(board.ledger.db_path, policy=SqlitePolicy(create=False))
    assert conn is not None
    with closing(conn):
        conn.execute("UPDATE optimization_tasks SET content=? WHERE task_id='source'", (b"modified",))
    with pytest.raises(StateCorruptError, match="source"):
        board.claim("pending", "tester")
    with pytest.raises(StateCorruptError, match="source"):
        board.claim("active", "reader")
    with pytest.raises(StateCorruptError, match="source"):
        board.add("source", "Layout")
    assert main(["exp", "task", "claim", "--campaign", "C", "--ledger", str(board.ledger.db_path),
                 "--task", "pending", "--owner", "tester", "--json"]) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "STATE_CORRUPT"
    assert response["effect_state"] == "not_applied"
    assert board.list_tasks() == before


def test_task_subcommand_schema_and_missing_requeue_confirmation(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["exp", "task", "submit", "--schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert {f["name"] for f in schema["options"] if f.get("required")} == {
        "--campaign", "--task", "--owner", "--attempt", "--file"
    }
    assert main(["exp", "task", "typo", "--schema", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGUMENTS"
    assert main(["exp", "task", "requeue", "--campaign", "C", "--task", "a",
                 "--owner", "worker", "--attempt", "1", "--json"]) == 2
    assert "confirmed-stopped" in capsys.readouterr().out
