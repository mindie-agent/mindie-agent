# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Plan from a CLI-produced C7 profile and dispatch against a shared SQLite ledger."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.core.task_target import TASK_TARGET_ENV
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.exp.planning import _read_preview
from mindie_agent.exp.tasks import TaskBoard

BASELINE = "sha256:" + hashlib.sha256(b"frozen worker revision").hexdigest()


@dataclass(frozen=True, slots=True)
class PlanCase:
    board: TaskBoard
    profile: Path
    capture: pytest.CaptureFixture[str]

    def run(self, action: str, *flags: str, reject: bool = False) -> dict:
        rc = main(["exp", "task", action, "--campaign", "C", "--ledger",
                   str(self.board.ledger.db_path), *flags, "--json"])
        result = json.loads(self.capture.readouterr().out)
        if reject:
            assert rc != 0 and result["error_code"], result
            return result
        assert rc == 0, result
        return result["payload"]

    def plan(self, *flags: str, top: int = 3, baseline: str = BASELINE, reject: bool = False) -> dict:
        return self.run("plan", "--profile", str(self.profile), "--baseline", baseline,
                        "--top", str(top), *flags, reject=reject)

    def dispatch(self, plan_id: str, owner: str, *flags: str, reject: bool = False) -> dict:
        return self.run("next", "--plan", plan_id, "--owner", owner, *flags, reject=reject)

    def analyze(self, root: Path) -> None:
        assert main(["profiler", "analyze", "--root", str(root), "--full-range", "--source", "csv",
                     "--hash", "--group-by", "variant", "--top", "20", "--output", str(self.profile)]) == 0
        self.capture.readouterr()


@pytest.fixture
def case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> PlanCase:
    root = tmp_path / "profile"
    csv = root / "rank_0" / "kernel_details.csv"
    csv.parent.mkdir(parents=True)
    # Neither MatMul variant (4.5 and 1.5 ms) beats the 5 ms gap in isolation.
    # Both gaps together take 6.25 ms, more than the combined MatMul cost.
    csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),"
        "Input Shapes,Input Data Types,Input Formats,Output Shapes,Output Data Types,Output Formats\n"
        "MatMulV3,MatMulV3,AI_CORE,0,3000,16;16,DT_BF16;DT_BF16,ND;ND,16,DT_BF16,ND\n"
        "MatMulV3,MatMulV3,AI_CORE,3000,1500,32;32,DT_BF16;DT_BF16,ND;ND,32,DT_BF16,ND\n"
        "RmsNorm,RmsNorm,AI_VECTOR_CORE,9500,2000,16,DT_BF16,ND,16,DT_BF16,ND\n"
        "MatMulV3,MatMulV3,AI_CORE,11500,1500,16;16,DT_BF16;DT_BF16,ND;ND,16,DT_BF16,ND\n"
        "Add,Add,AI_VECTOR_CORE,14250,500,16;16,DT_BF16;DT_BF16,ND;ND,16,DT_BF16,ND\n",
        encoding="utf-8",
    )
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("C", max_card_seconds=90)
    scenario = PlanCase(TaskBoard(ledger, "C"), tmp_path / "summary.json", capsys)
    scenario.analyze(root)
    data = json.loads(scenario.profile.read_bytes())
    assert data["source_identity"]["sources"][0]["sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    return scenario


def test_preview_needs_no_campaign_or_ledger(case: PlanCase, tmp_path: Path) -> None:
    db = tmp_path / "unused.sqlite3"
    argv = ["exp", "task", "plan", "--profile", str(case.profile), "--baseline", BASELINE,
            "--ledger", str(db), "--top", "3", "--json"]
    assert main(argv) == 0
    preview = json.loads(case.capture.readouterr().out)
    assert preview["effect_state"] == "not_applied"
    assert not db.exists()
    plan = _read_preview(preview, BASELINE, None, 3, ())
    assert plan.plan_id == preview["payload"]["plan_id"]
    assert plan.window.selection_basis == "whole_capture"
    assert plan.window.clipped_event_count == 0
    assert plan.window.largest_internal_bubble_ms == 5.0

    assert main([*argv, "--enqueue"]) == 2
    error = json.loads(case.capture.readouterr().out)
    assert "--campaign" in error["message"]
    assert not db.exists()
    assert case.plan("--enqueue") == preview["payload"]


def test_reviewed_analysis_cannot_be_substituted_during_handoff(case: PlanCase, tmp_path: Path) -> None:
    assert main(["profiler", "analyze", "--root", str(tmp_path / "profile"), "--full-range",
                 "--hash", "--output", str(case.profile), "--json"]) == 0
    receipt = tmp_path / "analysis.json"
    receipt.write_text(case.capture.readouterr().out)
    expected = case.plan()
    args = ["--from-analysis", str(receipt), "--baseline", BASELINE, "--top", "3"]
    assert case.run("plan", *args) == expected
    rejected = case.run("plan", *args, "--target", "other-host", "--enqueue", reject=True)
    assert "same data host" in rejected["message"]
    # Same pathname and valid C7, different bytes after an overwrite.
    case.profile.write_bytes(case.profile.read_bytes() + b"\n")
    rejected = case.run("plan", *args, "--enqueue", reject=True)
    assert "SHA-256 changed" in rejected["message"]
    assert case.board.list_tasks() == ()
    receipt.write_text(json.dumps({"schema_version": "mindie-profile-summary/1", "output": str(case.profile)}))
    assert "--hash" in case.run("plan", *args, reject=True)["message"]
    assert case.board.list_tasks() == ()


def test_bound_plan_checks_the_data_host_before_reading_or_claiming(
    case: PlanCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main(["profiler", "analyze", "--root", str(tmp_path / "profile"), "--full-range",
                 "--hash", "--output", str(case.profile), "--json"]) == 0
    receipt = tmp_path / "analysis.json"
    receipt.write_text(case.capture.readouterr().out)
    monkeypatch.setenv(TASK_TARGET_ENV, "worker/box")
    args = ["--baseline", BASELINE, "--enqueue"]
    for flags in ((), ("--target", "auto"), ("--target", "default")):
        error = case.run("plan", "--from-analysis", str(receipt), *args, *flags, reject=True)
        assert "same data host" in error["message"]
    for source in (("--from-analysis", str(receipt)), ("--profile", str(case.profile))):
        error = case.run("plan", *source, *args, "--target", "local", reject=True)
        assert error["error_code"] == "TASK_TARGET_LOCAL_FORBIDDEN"
    # A relative report path must be rejected before making any remote connection.
    error = case.run("plan", "--profile", case.profile.name, *args, reject=True)
    assert "absolute --profile" in error["message"]
    assert case.board.list_tasks() == ()


def test_foreign_or_partial_remote_preview_is_never_enqueued(case: PlanCase) -> None:
    args = ["exp", "task", "plan", "--profile", str(case.profile), "--target", "local",
            "--baseline", BASELINE, "--config-key", "fixed", "--top", "2", "--json"]
    assert main(args) == 0
    wire = json.loads(case.capture.readouterr().out)
    plan = _read_preview(wire, BASELINE, "fixed", 2, ())
    assert len(plan.points) == 2
    with pytest.raises(ValueError, match="requested experiment"):
        _read_preview(wire, BASELINE, "changed", 2, ())
    with pytest.raises(ValueError, match="truncated"):
        _read_preview(dict(wire, spill={"path": "remote.json"}), BASELINE, "fixed", 2, ())
    with pytest.raises(ValueError, match="truncated"):
        _read_preview(dict(wire, effect_state="completed"), BASELINE, "fixed", 2, ())
    wire["payload"]["points"][0]["scope"] = "different-writer"
    with pytest.raises(ValueError, match="assignment"):
        _read_preview(wire, BASELINE, "fixed", 2, ())
    assert case.board.list_tasks() == ()


def test_config_follows_dispatch_and_keeps_one_writer_per_implementation(case: PlanCase) -> None:
    old = case.plan("--enqueue", top=1)
    key = 'model=q4,precision=w4a8,profile="decode",tp=1'
    first = case.plan("--config-key", key, "--enqueue", top=1)
    other = case.plan("--config-key", key.replace("tp=1", "tp=2"), "--enqueue", top=1)
    assert first["config_key"] == key
    assert len({p["plan_id"] for p in (old, first, other)}) == 3
    assert len({p["points"][0]["task_id"] for p in (old, first, other)}) == 3
    assert len({p["points"][0]["scope"] for p in (old, first, other)}) == 1
    dispatch = case.dispatch(first["plan_id"], "codex")
    assert dispatch["state"] == "claimed"
    assert json.dumps(key) in dispatch["task"]["brief"]
    assert case.dispatch(other["plan_id"], "dsh")["state"] == "blocked"
    assert case.plan("--config-key", key, "--enqueue", top=1) == first
    resumed = case.dispatch(first["plan_id"], "codex")
    assert resumed["state"] == "resume" and resumed["task"] == dispatch["task"]
    assert case.plan("--enqueue", top=1) == old


@pytest.mark.parametrize("key", ["", " tp1", "tp1\nmtp3", "a" * 4096])
def test_invalid_config_key_cannot_create_unusable_handoff(case: PlanCase, key: str) -> None:
    for flags in ((), ("--enqueue",)):
        case.plan("--config-key", key, *flags, reject=True)
    assert case.board.list_tasks() == ()


def test_variant_totals_compete_with_largest_gap_before_top_k(case: PlanCase) -> None:
    preview = case.plan()
    assert case.board.list_tasks() == ()
    assert preview["baseline"] == BASELINE
    assert preview["profile_sha256"] == hashlib.sha256(case.profile.read_bytes()).hexdigest()
    points = preview["points"]
    assert [(p["kind"], p["rank_id"], p["measured_ms"]) for p in points] == [
        ("kernel", "rank_0", 6.0), ("framework", "rank_0", 5.0), ("kernel", "rank_0", 2.0),
    ]
    assert [(p["name"], p["calls"]) for p in points if p["kind"] == "kernel"] == [
        ("MatMulV3", 3), ("RmsNorm", 1),
    ]
    assert len({p["task_id"] for p in points}) == 3
    assert [p["measured_ms"] for p in case.plan(top=1)["points"]] == [6.0]
    assert case.board.list_tasks() == ()
    plan = case.plan("--enqueue")
    assert plan["plan_id"] == preview["plan_id"]
    assert plan["points"] == points
    assert case.run("list", "--compact")["plan_ids"] == [plan["plan_id"]]
    recovered = case.run("list", "--plan", plan["plan_id"])["tasks"]
    assert [t["task_id"] for t in recovered] == [p["task_id"] for p in points]
    assert all(p["semantic_block"] in t["brief"] for p, t in zip(points, recovered, strict=True))
    assert case.run("list", "--plan", "unknown", reject=True)["error_code"] == "PLAN_NOT_FOUND"
    assert [t.task_id for t in case.board.list_tasks()] == [p["task_id"] for p in points]
    assert case.board.ledger.list_experiments("C") == ()


def test_coordinator_selects_only_reviewed_leads_in_dispatch_order(case: PlanCase) -> None:
    preview = case.plan()
    for flags in (("--pick", "4"), ("--pick", "0"), ("--pick", "1", "--pick", "1")):
        assert "--pick" in case.plan(*flags, "--enqueue", reject=True)["message"]
        assert case.board.list_tasks() == ()
    selected = case.plan("--pick", "3", "--pick", "1", "--enqueue")
    assert selected["plan_id"] != preview["plan_id"]
    assert selected["points"] == [preview["points"][2], preview["points"][0]]
    assert len(case.board.list_tasks()) == 2
    first = case.dispatch(selected["plan_id"], "one")
    assert first["task"]["task_id"] == preview["points"][2]["task_id"]
    assert first["task"]["brief"] == selected["points"][0]["brief"]
    assert case.plan("--pick", "3", "--pick", "1", "--enqueue") == selected
    assert case.dispatch(selected["plan_id"], "one")["state"] == "resume"
    assert case.dispatch(selected["plan_id"], "two")["task"]["task_id"] == preview["points"][0]["task_id"]


def test_independent_ranks_use_the_most_exposed_rank_per_point(case: PlanCase, tmp_path: Path) -> None:
    root = tmp_path / "profile"
    other = root / "rank_1" / "kernel_details.csv"
    other.parent.mkdir()
    header = (root / "rank_0" / other.name).read_text(encoding="utf-8").splitlines()[0]
    other.write_text(
        header + "\n"
        "MatMulV3,MatMulV3,AI_CORE,0,4800,16;16,DT_BF16;DT_BF16,ND;ND,16,DT_BF16,ND\n"
        "RmsNorm,RmsNorm,AI_VECTOR_CORE,4800,3100,16,DT_BF16,ND,16,DT_BF16,ND\n",
        encoding="utf-8",
    )
    case.analyze(root)
    assert [(p["rank_id"], p["measured_ms"], p["calls"]) for p in case.plan()["points"]] == [
        ("rank_0", 6.0, 3), ("rank_0", 5.0, 1), ("rank_1", 3.1, 1),
    ]


def test_resume_at_capacity_then_retire_and_refill(case: PlanCase, tmp_path: Path) -> None:
    plan = case.plan("--enqueue")
    pid = plan["plan_id"]
    first, second, third = [p["task_id"] for p in plan["points"]]
    a = case.dispatch(pid, "codex", "--ttl", "90")
    b = case.dispatch(pid, "dsh")
    assert a["state"] == b["state"] == "claimed"
    assert (a["task"]["task_id"], b["task"]["task_id"]) == (first, second)
    assert a["task"]["attempt"] == 1
    before = case.board.list_tasks()
    assert case.plan("--enqueue")["plan_id"] == pid
    replay = case.dispatch(pid, "codex", "--ttl", "3600")
    assert replay["state"] == "resume" and replay["task"] == a["task"]
    full = case.dispatch(pid, "agy")
    assert full["state"] == "capacity" and full["task"] is None
    assert case.board.list_tasks() == before
    artifact = tmp_path / "review.md"
    for task, owner in ((first, "codex"), (second, "dsh"), (third, "agy")):
        artifact.write_text(f"Review of {task}", encoding="utf-8")
        case.board.submit(task, owner, 1, artifact)
        if task == first:
            refill = case.dispatch(pid, "agy")
            assert refill["state"] == "claimed" and refill["task"]["task_id"] == third
    assert case.plan("--enqueue")["plan_id"] == pid
    done = case.dispatch(pid, "new-session")
    assert done["state"] == "complete" and done["task"] is None
    assert all(t.state == "submitted" and t.attempt == 1 for t in case.board.list_tasks())


def test_dependencies_and_shared_scope_skip_only_held_points(case: PlanCase, tmp_path: Path) -> None:
    board = case.board
    board.add("source", "Collect evidence")
    board.claim("source", "collector")
    plan = case.plan("--enqueue", "--depends-on", "source")
    pid = plan["plan_id"]
    assert case.dispatch(pid, "codex")["state"] == "blocked"
    receipt = tmp_path / "evidence"
    receipt.write_bytes(case.profile.read_bytes())
    board.submit("source", "collector", 1, receipt)
    first, second, third = plan["points"]
    board.add("outside", "Independent campaign work", scopes=[first["scope"]])
    board.claim("outside", "external")
    assert case.dispatch(pid, "codex")["task"]["task_id"] == second["task_id"]
    assert case.dispatch(pid, "dsh")["task"]["task_id"] == third["task_id"]
    assert board.queue().blocked == (first["task_id"],)
    board.submit("outside", "external", 1, receipt)
    assert case.dispatch(pid, "agy", "--max-active", "3")["task"]["task_id"] == first["task_id"]


def test_simultaneous_new_sessions_obey_plan_capacity(case: PlanCase) -> None:
    pid = case.plan("--enqueue")["plan_id"]
    barrier = Barrier(4, timeout=5)

    def compete(owner: str) -> str:
        board = TaskBoard(ExperimentLedger(case.board.ledger.db_path), "C")
        barrier.wait()
        return board.claim_next(pid, owner, max_active=2).state

    with ThreadPoolExecutor(4) as pool:
        states = list(pool.map(compete, ("codex", "dsh", "agy", "second-codex")))
    assert sorted(states) == ["capacity", "capacity", "claimed", "claimed"]
    claimed = [t for t in case.board.list_tasks() if t.state == "claimed"]
    assert len({t.owner for t in claimed}) == 2
    assert [t.attempt for t in case.board.list_tasks()] == [1, 1, 0]


def test_expired_claim_retains_slot_until_explicit_requeue(case: PlanCase) -> None:
    pid = case.plan("--enqueue")["plan_id"]
    first = case.dispatch(pid, "codex", "--max-active", "1")["task"]
    conn = open_database(case.board.ledger.db_path, policy=SqlitePolicy(create=False))
    assert conn is not None
    with closing(conn):
        conn.execute("UPDATE optimization_tasks SET expires_at=1 WHERE task_id=?", (first["task_id"],))
    assert case.dispatch(pid, "codex", "--max-active", "1")["state"] == "reconcile"
    assert case.dispatch(pid, "dsh", "--max-active", "1")["state"] == "capacity"
    assert case.board.queue().reconcile == (first["task_id"],)
    case.board.requeue(first["task_id"], "codex", 1, confirmed_stopped=True)
    retry = case.dispatch(pid, "dsh", "--max-active", "1")
    assert retry["state"] == "claimed" and retry["task"]["attempt"] == 2
    assert retry["task"]["task_id"] == first["task_id"]


def test_late_task_id_conflict_rolls_back_entire_batch(case: PlanCase) -> None:
    last = case.plan()["points"][-1]["task_id"]
    original = case.board.add(last, "Unrelated existing assignment")
    case.plan("--enqueue", reject=True)
    assert case.board.list_tasks() == (original,)


def test_corrupt_profile_handoff_blocks_new_and_resuming_workers(case: PlanCase) -> None:
    board = case.board
    board.add("trace", "Recover the measured profile")
    board.claim("trace", "collector")
    board.submit("trace", "collector", 1, case.profile)
    pid = case.plan("--enqueue", "--depends-on", "trace")["plan_id"]
    assert case.dispatch(pid, "codex")["state"] == "claimed"
    conn = open_database(board.ledger.db_path, policy=SqlitePolicy(create=False))
    assert conn is not None
    with closing(conn):
        conn.execute("UPDATE optimization_tasks SET content=? WHERE task_id='trace'", (b"changed",))
    before = board.list_tasks()
    for owner in ("dsh", "codex"):
        assert case.dispatch(pid, owner, reject=True)["error_code"] == "STATE_CORRUPT"
    assert board.list_tasks() == before


@pytest.mark.parametrize("field", ["schema", "hash", "locator", "rank", "duration", "gap", "overlap"])
def test_inconsistent_profile_cannot_create_tasks(case: PlanCase, field: str) -> None:
    data = json.loads(case.profile.read_bytes())
    if field == "schema":
        data["schema_version"] = "mindie-profile-summary/0"
    elif field == "hash":
        data["source_identity"]["sources"][0]["sha256"] = hashlib.sha256(b"different").hexdigest()
    elif field == "locator":
        data["top_hotspot_kernels"][0]["evidence_locator"]["source_sha256"] = hashlib.sha256(b"other").hexdigest()
    elif field == "rank":
        data["top_hotspot_kernels"][0]["rank_id"] = "rank_9"
    elif field == "duration":
        data["top_hotspot_kernels"][0]["measured_device_ms_total"] = -1
    elif field == "gap":
        data["window_accounting"][0]["largest_internal_bubble_ms"] = -1
    else:
        data["window_accounting"].append(data["window_accounting"][0])
    case.profile.write_text(json.dumps(data), encoding="utf-8")
    case.plan("--enqueue", reject=True)
    assert case.board.list_tasks() == ()


def test_invalid_arguments_do_not_allocate_work(case: PlanCase) -> None:
    case.plan("--enqueue", top=0, reject=True)
    case.plan("--enqueue", baseline="sha256:" + "0" * 64, reject=True)
    case.plan("--enqueue", "--depends-on", "unknown", reject=True)
    assert case.board.list_tasks() == ()
    pid = case.plan("--enqueue")["plan_id"]
    before = case.board.list_tasks()
    case.dispatch(pid, "worker", "--ttl", "0", reject=True)
    case.dispatch(pid, "worker", "--max-active", "0", reject=True)
    assert case.board.list_tasks() == before


def test_exclude_wait_anchor_and_serialize_shared_kernel(case: PlanCase) -> None:
    report = json.loads(case.profile.read_bytes())
    hotspots = report["top_hotspot_kernels"]
    largest, other, smaller, _ = sorted(hotspots, key=lambda r: -r["measured_device_ms_total"])
    other["wait_anchor_false_hotspot"] = True
    smaller["semantic_block"] = "Attention"
    assert smaller["kernel_name"] == largest["kernel_name"] and smaller["semantic_block"] != largest["semantic_block"]
    case.profile.write_text(json.dumps(report), encoding="utf-8")
    plan = case.plan("--enqueue")
    assert plan["excluded_wait_anchors"] == 1
    first, second = [point for point in plan["points"] if point["kind"] == "kernel"]
    assert first["scope"] == second["scope"] and first["task_id"] != second["task_id"]
    pid = plan["plan_id"]
    assert case.dispatch(pid, "a")["state"] == "claimed"
    assert case.dispatch(pid, "b")["task"]["task_id"] == first["task_id"]
    assert case.dispatch(pid, "c", "--max-active", "3")["state"] == "blocked"
