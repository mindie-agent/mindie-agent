# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end tests for `mindie-agent exp journal` multi-island search ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.exp.cli import run_cli as exp_run


def _run_json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, dict[str, object]]:
    rc = exp_run([*argv, "--json"])
    raw = capsys.readouterr().out
    return rc, json.loads(raw)


def test_search_journal_premise_invalidation_tunnel_vision_and_critic_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db = str(tmp_path / "exp-ledger.sqlite3")
    camp = "camp-a3-opt"

    # 1. Seed structurally distinct islands; prune small-tp island under a falsifiable premise.
    rc, doc = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "topo-tp2", "--island", "small-tp-dp", "--layer", "framework",
        "--hypothesis", "TP2 DP8 EP16 avoids 4x KV replication and cuts TP collectives",
        "--status", "pruned",
        "--premise", "PLE table resident on NPU HBM (72 GB > 64 GiB)",
        "--prune-reason", "OOM when PLE resides in NPU HBM",
    ])
    assert rc == 0
    assert doc["payload"]["status"] == "pruned"  # type: ignore[index]

    # 2. Run 3 consecutive experiments inside a single island (tp8) -> tunnel-vision warning!
    for idx, (nid, hyp, metric) in enumerate((
        ("tp8-base", "TP8 EP8 canonical baseline", 217.0),
        ("tp8-mc2", "TP8 DP2 EP16 + prefill MC2", 468.6),
        ("tp8-fused", "TP8 DP2 EP16 + fused MC2", 806.8),
    ), start=1):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", "tp8-ep16", "--layer", "framework",
            "--hypothesis", hyp, "--status", "supported", "--metric", str(metric),
            *(["--parent", "tp8-base"] if idx > 1 else []),
        ])
        assert rc == 0

    rc, f1 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p1 = f1["payload"]
    assert isinstance(p1, dict)
    assert p1["single_island_tunnel_vision"] is True
    assert p1["tunnel_vision_island"] == "tp8-ep16"
    assert set(p1["untouched_layers"]) == {"kernel", "lower_layer"}
    assert p1["ready_to_stop"] is False
    assert "missing_critic_review" in p1["stop_blockers"]

    # 3. Empirical evidence invalidates the PLE-on-HBM premise -> auto-reopens topo-tp2!
    rc, inv = _run_json(capsys, [
        "journal", "invalidate", "--ledger", db, "--campaign", camp,
        "--premise", "PLE table resident on NPU",
        "--reason", "Host CPU offload verified with 1.9 TB RAM, freeing 51.2 GB/die at TP2",
    ])
    assert rc == 0
    inv_p = inv["payload"]
    assert isinstance(inv_p, dict)
    assert inv_p["reopened_islands"] == ["small-tp-dp"]
    assert len(inv_p["reopened_nodes"]) == 1
    assert inv_p["reopened_nodes"][0]["node_id"] == "topo-tp2"
    assert inv_p["reopened_nodes"][0]["status"] == "reopened"

    rc, f2 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p2 = f2["payload"]
    assert isinstance(p2, dict)
    assert p2["reopened_node_ids"] == ["topo-tp2"]
    assert any(b == "reopened_nodes_pending:topo-tp2" for b in p2["stop_blockers"])

    # 4. Paper-only `active` / `blocked` nodes MUST NOT clear untouched_layers!
    for nid, isl, layer, st in (
        ("kern-paper", "csrc-fusion", "kernel", "active"),
        ("ll-blocked", "comm-lower", "lower_layer", "blocked"),
    ):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", isl, "--layer", layer,
            "--hypothesis", "Paper-only unmeasured entry", "--status", st,
        ])
        assert rc == 0
    rc, f_paper = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    assert set(f_paper["payload"]["untouched_layers"]) == {"kernel", "lower_layer"}  # type: ignore[index]

    # 5. Empirically resolve the reopened island + kernel & lower_layer nodes (`supported`/`pruned`).
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "topo-tp2", "--status", "supported", "--metric", "1950.0",
        "--note", "Validated TP2 DP8 EP16 with PLE CPU offload",
    ])
    assert rc == 0
    for nid, isl, layer, hyp in (
        ("kern-textgr", "csrc-fusion", "kernel", "Compile fused AscendC residual kernel in vllm-ascend/csrc"),
        ("ll-hccl", "comm-lower", "lower_layer", "Tune HCCL collective algorithm from cann/hccl source"),
    ):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", isl, "--layer", layer,
            "--hypothesis", hyp, "--status", "supported", "--metric", "2200.0",
        ])
        assert rc == 0

    # 5. Record Critic 'continue' first (still blocks stop), then 'stop_converged' (unblocks stop!).
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "continue", "--summary", "Check one more crossover before wrap-up",
        "--gap", "Test TP2 + piecewise + fused kernel jointly",
    ])
    assert rc == 0
    rc, f3 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    assert f3["payload"]["ready_to_stop"] is False  # type: ignore[index]
    assert "critic_advised_continue" in f3["payload"]["stop_blockers"]  # type: ignore[index]

    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged",
        "--summary", "All 3 stack layers and reopened islands explored; cross-island plateau verified.",
    ])
    assert rc == 0
    rc, f4 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p4 = f4["payload"]
    assert isinstance(p4, dict)
    assert p4["untouched_layers"] == []
    assert p4["reopened_node_ids"] == []
    assert p4["ready_to_stop"] is True
    assert p4["stop_blockers"] == []


def test_search_journal_budget_stop_allows_explicit_remaining_backlog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db = str(tmp_path / "budget-ledger.sqlite3")
    camp = "camp-budget"

    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "serve-1", "--island", "dp-island", "--layer", "framework",
        "--hypothesis", "Initial serving baseline", "--status", "supported", "--metric", "500.0",
    ])
    assert rc == 0

    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_budget",
        "--summary", "Wall-clock budget exhausted; delivering verified serving frontier + ranked backlog.",
        "--gap", "Kernel-level fusion on residual chain remains unbuilt",
    ])
    assert rc == 0

    rc, f = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p = f["payload"]
    assert isinstance(p, dict)
    assert p["ready_to_stop"] is True
    assert p["latest_critic"]["verdict"] == "stop_budget"
    assert len(p["latest_critic"]["gaps"]) == 1


def test_search_journal_ceiling_convergence_ratio_gate_and_profile_wave(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    db = str(tmp_path / "ceiling-ledger.sqlite3")
    camp = "camp-ceiling"

    for nid, layer in (("fw-1", "framework"), ("k-1", "kernel"), ("ll-1", "lower_layer")):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", f"isl-{layer}", "--layer", layer,
            "--hypothesis", f"Measured wave-1 node on {layer}", "--status", "supported", "--metric", "13901.0",
        ])
        assert rc == 0

    # Claiming stop_converged at 0.39x of modeled ceiling blocks premature sign-off (< 0.65 default).
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged",
        "--achieved-ceiling-ratio", "0.39",
        "--profile-wave", "1",
        "--summary", "Local plateau after wave 1, still 39% of ceiling.",
    ])
    assert rc == 0
    rc, f_low = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_low = f_low["payload"]
    assert isinstance(p_low, dict)
    assert p_low["ready_to_stop"] is False
    assert p_low["latest_ceiling_ratio"] == pytest.approx(0.39)
    assert p_low["latest_profile_wave"] == 1
    assert "below_ceiling_convergence_ratio:0.39<0.65" in p_low["stop_blockers"]

    # Honest stop_budget at 0.39x is always permitted with explicit remaining backlog.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_budget",
        "--achieved-ceiling-ratio", "0.39",
        "--profile-wave", "2",
        "--summary", "Time budget reached at 39% of ceiling; delivering verified bundle + backlog.",
        "--gap", "Wider Cube+Vector fusion on residual/MoE chain",
    ])
    assert rc == 0
    rc, f_budget = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    assert f_budget["payload"]["ready_to_stop"] is True  # type: ignore[index]

    # Reaching >= 0.65x ceiling clears stop_converged cleanly without forced-fusion dogma.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged",
        "--achieved-ceiling-ratio", "0.68",
        "--profile-wave", "3",
        "--summary", "Reached 68% of hardware ceiling after wave-3 re-profiling.",
    ])
    assert rc == 0
    rc, f_ok = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_ok = f_ok["payload"]
    assert isinstance(p_ok, dict)
    assert p_ok["ready_to_stop"] is True
    assert p_ok["stop_blockers"] == []
    assert p_ok["latest_ceiling_ratio"] == pytest.approx(0.68)
    assert p_ok["latest_profile_wave"] == 3


def test_search_journal_migrates_legacy_6col_critic_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import sqlite3

    db = tmp_path / "legacy-ledger.sqlite3"
    # Initialize a valid ledger first, then replace search_journal_critics with the legacy 6-col schema.
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", str(db), "--campaign", "legacy-camp",
        "--node", "seed-1", "--island", "base", "--layer", "framework",
        "--hypothesis", "Seed node", "--status", "supported", "--metric", "100.0",
    ])
    assert rc == 0
    conn = sqlite3.connect(str(db))
    conn.execute("DROP TABLE search_journal_critics")
    conn.execute(
        """
        CREATE TABLE search_journal_critics (
            campaign_id    TEXT NOT NULL,
            review_id      TEXT NOT NULL,
            verdict        TEXT NOT NULL,
            summary        TEXT NOT NULL,
            gaps_json      TEXT NOT NULL DEFAULT '[]',
            created_at_utc TEXT NOT NULL,
            PRIMARY KEY (campaign_id, review_id)
        )
        """
    )
    conn.execute(
        "INSERT INTO search_journal_critics VALUES (?, ?, ?, ?, ?, ?)",
        ("legacy-camp", "critic-old", "stop_budget", "Legacy review", "[]", "2026-12-15T00:00:00.000000Z"),
    )
    conn.commit()
    conn.close()

    # Readonly frontier reads legacy 6-col schema cleanly.
    rc, f_legacy = _run_json(capsys, ["journal", "frontier", "--ledger", str(db), "--campaign", "legacy-camp"])
    assert rc == 0
    assert f_legacy["payload"]["latest_ceiling_ratio"] is None  # type: ignore[index]

    # Writing a new critic review migrates schema in place without losing prior rows.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", str(db), "--campaign", "legacy-camp",
        "--verdict", "stop_budget", "--achieved-ceiling-ratio", "0.52", "--profile-wave", "2",
        "--summary", "Migrated critic review",
    ])
    assert rc == 0
    rc, f_after = _run_json(capsys, ["journal", "frontier", "--ledger", str(db), "--campaign", "legacy-camp"])
    assert rc == 0
    assert f_after["payload"]["latest_ceiling_ratio"] == pytest.approx(0.52)  # type: ignore[index]
    assert f_after["payload"]["latest_profile_wave"] == 2  # type: ignore[index]
