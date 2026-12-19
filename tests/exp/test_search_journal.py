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
import sqlite3
import threading
from pathlib import Path

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.exp.api import (
    CriticReview,
    JournalEvidenceScope,
    JournalLayer,
    JournalPromotionStage,
    SearchJournalNode,
)
from mindie_agent.exp.cli import run_cli as exp_run
from mindie_agent.exp.journal import SearchJournal
from mindie_agent.exp.ledger import ExperimentLedger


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

    # 6. Critic 'continue' blocks stop; premature 'stop_converged' without ceiling ratio & with
    #    dangling active node `kern-paper` MUST also be blocked.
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
        "--summary", "Attempted stop_converged while kern-paper is still active and ratio omitted.",
    ])
    assert rc == 0
    rc, f_premature = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_prem = f_premature["payload"]
    assert isinstance(p_prem, dict)
    assert p_prem["ready_to_stop"] is False
    assert "missing_achieved_ceiling_ratio" in p_prem["stop_blockers"]
    assert "active_nodes_pending:kern-paper" in p_prem["stop_blockers"]

    # 7. Close the dangling active node and record honest ceiling ratio -> clears stop_converged!
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "kern-paper", "--status", "pruned",
        "--prune-reason", "Superseded by measured kern-textgr",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged",
        "--achieved-ceiling-ratio", "0.72",
        "--summary", "All 3 stack layers and reopened islands explored; cross-island plateau verified.",
    ])
    assert rc == 0
    rc, f4 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p4 = f4["payload"]
    assert isinstance(p4, dict)
    assert p4["untouched_layers"] == []
    assert p4["reopened_node_ids"] == []
    assert p4["active_node_ids"] == []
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

    cas_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-1", "framework"),
        ("k-1", "kernel"),
        ("ll-1", "lower_layer"),
    )
    for nid, layer in cas_layers:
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


def test_search_journal_mixed_units_and_workloads_never_compare_apples_to_oranges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex §9.6 #1: Mixing 29.85 ms (minimize) and 1.326x (maximize) must never pick 29.85 as best."""
    db = str(tmp_path / "mixed-metrics.sqlite3")
    camp = "v10-mp8"

    # 1. Serving latency (29.85 ms, minimize) + kernel speedup (1.326x, maximize) in same island.
    rc, n1 = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "serving-29ms", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Full serving benchmark with TPOT p50",
        "--status", "supported", "--metric", "29.85",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--workload-tag", "c384_n2160_exact95", "--evidence-scope", "full_target_serving",
        "--promotion-stage", "scale_up_justified", "--owner-role", "core_codesign",
        "--evidence-run-id", "run-serve-2985",
    ])
    assert rc == 0
    assert n1["payload"]["metric_unit"] == "ms"  # type: ignore[index]
    assert n1["payload"]["metric_direction"] == "minimize"  # type: ignore[index]
    assert n1["payload"]["evidence_run_id"] == "run-serve-2985"  # type: ignore[index]

    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "unit-132x", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Isolated microbenchmark kernel speedup",
        "--status", "supported", "--metric", "1.326",
        "--metric-name", "kernel_speedup", "--metric-unit", "x", "--metric-direction", "maximize",
        "--workload-tag", "gate1_real_cap", "--evidence-scope", "unit_op",
        "--promotion-stage", "candidate_stackable", "--owner-role", "fast_track",
        "--evidence-run-id", "run-op-1326",
    ])
    assert rc == 0

    # Unverified active node with lower latency (10.0 ms) MUST NOT rank as best_metric!
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "serving-active-10ms", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Unverified active trial",
        "--status", "active", "--metric", "10.0",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--workload-tag", "c384_n2160_exact95", "--evidence-scope", "full_target_serving",
    ])
    assert rc == 0

    # Without primary filter or campaign unit, conflicting units yield best_metric=None (never 29.85!).
    rc, f_ambig = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    isl_ambig = f_ambig["payload"]["islands"][0]  # type: ignore[index]
    assert isl_ambig["best_metric"] is None
    assert isl_ambig["best_node_id"] is None
    assert isl_ambig["metric_unit"] is None
    assert isl_ambig["metric_direction"] is None
    assert isl_ambig["mixed_metric_units"] == ["ms", "x"]
    assert isl_ambig["comparable_groups_count"] == 2

    # Add a better supported ms node on the same workload -> primary filter picks 24.10 ms (minimized!).
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "serving-24ms", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Improved full serving TPOT",
        "--status", "supported", "--metric", "24.10",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--workload-tag", "c384_n2160_exact95", "--evidence-scope", "full_target_serving",
    ])
    assert rc == 0

    rc, f_ms = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--primary-metric-unit", "ms",
    ])
    assert rc == 0
    isl_ms = f_ms["payload"]["islands"][0]  # type: ignore[index]
    assert isl_ms["best_metric"] == pytest.approx(24.10)
    assert isl_ms["best_node_id"] == "serving-24ms"
    assert isl_ms["metric_unit"] == "ms"
    assert isl_ms["metric_direction"] == "minimize"
    assert isl_ms["workload_tag"] == "c384_n2160_exact95"
    assert isl_ms["mixed_metric_units"] == ["ms", "x"]
    assert isl_ms["comparable_groups_count"] == 2

    # Add an incompatible workload (single_die_c52) with the same unit ms -> unit alone is ambiguous!
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "single-die-18ms", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Single-die min-group serving check",
        "--status", "supported", "--metric", "18.5",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--workload-tag", "single_die_c52", "--evidence-scope", "min_group_serving",
    ])
    assert rc == 0

    rc, f_wl_ambig = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--primary-metric-unit", "ms",
    ])
    assert rc == 0
    isl_wl_ambig = f_wl_ambig["payload"]["islands"][0]  # type: ignore[index]
    assert isl_wl_ambig["best_metric"] is None
    assert isl_wl_ambig["best_node_id"] is None
    assert isl_wl_ambig["comparable_groups_count"] == 3

    rc, f_wl_exact = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--primary-metric-unit", "ms", "--primary-workload-tag", "c384_n2160_exact95",
    ])
    assert rc == 0
    isl_wl_exact = f_wl_exact["payload"]["islands"][0]  # type: ignore[index]
    assert isl_wl_exact["best_metric"] == pytest.approx(24.10)
    assert isl_wl_exact["best_node_id"] == "serving-24ms"
    assert isl_wl_exact["workload_tag"] == "c384_n2160_exact95"

    # Campaign-primary unit/direction from `exp init` auto-selects when unambiguous!
    db2 = str(tmp_path / "campaign-primary.sqlite3")
    rc, _ = _run_json(capsys, [
        "init", "--ledger", db2, "--campaign", "camp-tpot",
        "--metric-name", "tpot_ms", "--unit", "ms", "--direction", "minimize",
    ])
    assert rc == 0
    for nid, val, unit, direc in (
        ("n-serve-hi", "29.85", "ms", "minimize"),
        ("n-serve-lo", "24.10", "ms", "minimize"),
        ("n-op-ratio", "1.326", "x", "maximize"),
    ):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db2, "--campaign", "camp-tpot",
            "--node", nid, "--island", "isl-a", "--layer", "kernel",
            "--hypothesis", f"Trial {nid}", "--status", "supported", "--metric", val,
            "--metric-unit", unit, "--metric-direction", direc,
        ])
        assert rc == 0
    rc, f_camp = _run_json(capsys, ["journal", "frontier", "--ledger", db2, "--campaign", "camp-tpot"])
    assert rc == 0
    isl_camp = f_camp["payload"]["islands"][0]  # type: ignore[index]
    assert isl_camp["best_metric"] == pytest.approx(24.10)
    assert isl_camp["best_node_id"] == "n-serve-lo"
    assert isl_camp["metric_unit"] == "ms"
    assert isl_camp["metric_direction"] == "minimize"
    assert isl_camp["mixed_metric_units"] == ["ms", "x"]
    assert isl_camp["comparable_groups_count"] == 2


def test_search_journal_compile_only_never_clears_layer_coverage_or_best_metric(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex §9.6 #2: compile_only nodes must not count as empirically explored or best_metric."""
    db = str(tmp_path / "compile-only.sqlite3")
    camp = "camp-compile"

    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "fw-ok", "--island", "isl-fw", "--layer", "framework",
        "--hypothesis", "Measured serving baseline", "--status", "supported", "--metric", "25.0",
        "--metric-unit", "ms", "--metric-direction", "minimize",
        "--evidence-scope", "full_target_serving",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "ll-ok", "--island", "isl-ll", "--layer", "lower_layer",
        "--hypothesis", "Measured HCCL tuning", "--status", "supported", "--metric", "24.5",
        "--metric-unit", "ms", "--metric-direction", "minimize",
        "--evidence-scope", "min_group_serving",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "kern-compile", "--island", "isl-kern", "--layer", "kernel",
        "--hypothesis", "AscendC kernel compiled cleanly but never executed on NPU",
        "--status", "supported", "--metric", "9999.0",
        "--metric-unit", "x", "--metric-direction", "maximize",
        "--evidence-scope", "compile_only",
    ])
    assert rc == 0

    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--achieved-ceiling-ratio", "0.70",
        "--summary", "Tried to claim 3-layer coverage with compile_only kernel.",
    ])
    assert rc == 0

    rc, f1 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p1 = f1["payload"]
    assert isinstance(p1, dict)
    assert dict(p1["layer_explored_counts"]) == {"framework": 1, "kernel": 0, "lower_layer": 1}
    assert p1["untouched_layers"] == ["kernel"]
    assert p1["ready_to_stop"] is False
    assert "untouched_stack_layers:kernel" in p1["stop_blockers"]
    kern_isl = next(i for i in p1["islands"] if i["island"] == "isl-kern")
    assert kern_isl["best_metric"] is None
    assert kern_isl["best_node_id"] is None
    assert kern_isl["comparable_groups_count"] == 0

    # Once measured as unit_op on real hardware, kernel layer clears and best_metric populates.
    rc, upd = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "kern-compile", "--evidence-scope", "unit_op",
        "--metric", "1.45", "--evidence-run-id", "run-npu-op-1",
    ])
    assert rc == 0
    assert upd["payload"]["evidence_scope"] == "unit_op"  # type: ignore[index]
    assert upd["payload"]["evidence_run_id"] == "run-npu-op-1"  # type: ignore[index]

    rc, f2 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p2 = f2["payload"]
    assert isinstance(p2, dict)
    assert p2["untouched_layers"] == []
    kern_isl2 = next(i for i in p2["islands"] if i["island"] == "isl-kern")
    assert kern_isl2["best_metric"] == pytest.approx(1.45)
    assert kern_isl2["best_node_id"] == "kern-compile"
    assert kern_isl2["metric_unit"] == "x"
    assert kern_isl2["metric_direction"] == "maximize"


def test_search_journal_stop_converged_blocks_missing_ratio_active_codesign_and_gaps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex §9.6 #3 & #4: Enforce ceiling_ratio presence, active nodes, core_codesign, and critic gaps."""
    db = str(tmp_path / "honest-stop.sqlite3")
    camp = "camp-honest-stop"

    # Empirically cover all 3 layers; fast-track wrapper landed while core_codesign stays open.
    for argv in (
        [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", "fw-fast", "--island", "megakernel", "--layer", "framework",
            "--hypothesis", "Fast-track wrapper", "--status", "supported", "--metric", "28.0",
            "--metric-unit", "ms", "--metric-direction", "minimize",
            "--evidence-scope", "full_target_serving",
            "--promotion-stage", "candidate_stackable", "--owner-role", "fast_track",
        ],
        [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", "kern-measured", "--island", "megakernel", "--layer", "kernel",
            "--hypothesis", "Measured kernel baseline", "--status", "supported", "--metric", "27.0",
            "--metric-unit", "ms", "--metric-direction", "minimize",
            "--evidence-scope", "full_target_serving",
            "--promotion-stage", "none", "--owner-role", "fast_track",
        ],
        [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", "kern-deep-codesign", "--island", "megakernel", "--layer", "kernel",
            "--hypothesis", "Deep Cube+Vector core codesign fusion", "--status", "open",
            "--owner-role", "core_codesign",
        ],
        [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", "ll-measured", "--island", "comm-island", "--layer", "lower_layer",
            "--hypothesis", "Measured collective overlap", "--status", "supported", "--metric", "26.5",
            "--metric-unit", "ms", "--metric-direction", "minimize",
            "--evidence-scope", "full_target_serving",
        ],
        [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", "ll-wip", "--island", "comm-island", "--layer", "lower_layer",
            "--hypothesis", "Active experiment still running", "--status", "active",
            "--owner-role", "infra",
        ],
    ):
        rc, _ = _run_json(capsys, argv)
        assert rc == 0

    # Record stop_converged omitting achieved_ceiling_ratio and leaving a critic gap.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged",
        "--summary", "Premature convergence sign-off with open codesign, active WIP, gap, and no ratio.",
        "--gap", "Core codesign kernel has not run end-to-end",
    ])
    assert rc == 0

    rc, f1 = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p1 = f1["payload"]
    assert isinstance(p1, dict)
    assert p1["ready_to_stop"] is False
    assert p1["goal_mode"] == "ceiling_ratio"
    assert "missing_achieved_ceiling_ratio" in p1["stop_blockers"]
    assert "active_nodes_pending:ll-wip" in p1["stop_blockers"]
    assert "open_core_codesign_tracks:kern-deep-codesign" in p1["stop_blockers"]
    assert "unresolved_critic_gaps" in p1["stop_blockers"]
    assert p1["active_node_ids"] == ["ll-wip"]
    assert p1["open_core_codesign_node_ids"] == ["kern-deep-codesign"]

    mega_isl = next(i for i in p1["islands"] if i["island"] == "megakernel")
    assert mega_isl["open_core_codesign_count"] == 1
    assert mega_isl["highest_promotion_stage"] == "candidate_stackable"

    # Resolve active node and core_codesign track.
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "ll-wip", "--status", "pruned", "--prune-reason", "No gain over ll-measured",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "kern-deep-codesign", "--status", "supported", "--metric", "21.5",
        "--metric-unit", "ms", "--metric-direction", "minimize",
        "--evidence-scope", "full_target_serving", "--promotion-stage", "goal_converged",
    ])
    assert rc == 0

    # Under explicit_target goal mode, stop_converged requires a structured target spec and clears
    # without achieved_ceiling_ratio once serving evidence meets the threshold (21.5 <= 22.0 ms).
    rc, c_exp = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--target-metric-unit", "ms", "--target-metric-direction", "minimize",
        "--target-threshold", "22.0", "--target-evidence-scope", "full_target_serving",
        "--summary", "Hit explicit TPOT target <= 22.0 ms with all tracks closed.",
    ])
    assert rc == 0
    assert c_exp["payload"]["goal_mode"] == "explicit_target"  # type: ignore[index]
    assert c_exp["payload"]["target_threshold"] == pytest.approx(22.0)  # type: ignore[index]

    rc, f_exp = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_exp = f_exp["payload"]
    assert isinstance(p_exp, dict)
    assert p_exp["ready_to_stop"] is True
    assert p_exp["stop_blockers"] == []
    assert p_exp["goal_mode"] == "explicit_target"
    assert p_exp["target_threshold"] == pytest.approx(22.0)
    assert p_exp["target_metric_unit"] == "ms"
    assert p_exp["target_metric_direction"] == "minimize"
    mega_isl2 = next(i for i in p_exp["islands"] if i["island"] == "megakernel")
    assert mega_isl2["open_core_codesign_count"] == 0
    assert mega_isl2["highest_promotion_stage"] == "goal_converged"
    assert mega_isl2["best_metric"] == pytest.approx(21.5)
    assert mega_isl2["best_node_id"] == "kern-deep-codesign"

    # Explicitly overriding frontier --goal-mode ceiling_ratio re-enforces missing_achieved_ceiling_ratio.
    rc, f_strict = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--goal-mode", "ceiling_ratio",
    ])
    assert rc == 0
    assert f_strict["payload"]["ready_to_stop"] is False  # type: ignore[index]
    assert "missing_achieved_ceiling_ratio" in f_strict["payload"]["stop_blockers"]  # type: ignore[index]

    # Weakening frontier --goal-mode exploratory without a fresh critic review is blocked (P0-4).
    rc, f_weak = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--goal-mode", "exploratory",
    ])
    assert rc == 0
    p_weak = f_weak["payload"]
    assert isinstance(p_weak, dict)
    assert p_weak["ready_to_stop"] is False
    assert p_weak["goal_mode"] == "explicit_target"
    assert "goal_mode_weakening_requires_fresh_critic:explicit_target->exploratory" in p_weak["stop_blockers"]

    # Exploratory mode permits stop_converged only after a fresh critic explicitly records it.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "exploratory",
        "--summary", "Fresh exploratory critic sign-off after all tracks and layers cleared.",
    ])
    assert rc == 0
    rc, f_exploratory = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
    ])
    assert rc == 0
    assert f_exploratory["payload"]["ready_to_stop"] is True  # type: ignore[index]
    assert f_exploratory["payload"]["goal_mode"] == "exploratory"  # type: ignore[index]


def test_search_journal_stop_interrupted_and_legacy_v10_schema_migration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex §9.6 #5: stop_interrupted works cleanly on migrated legacy DBs and preserves in-flight nodes."""
    db = tmp_path / "v10-legacy.sqlite3"
    camp = "v10_mp8"

    # Initialize a valid ExperimentLedger first (sets PRAGMA user_version + WAL), then replace both
    # journal tables with the exact pre-P0.4/P0.5 14-col nodes + 8-col 3-verdict critics schema.
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", str(db), "--campaign", camp,
        "--node", "bootstrap", "--island", "tmp", "--layer", "framework",
        "--hypothesis", "Bootstrap ledger user_version",
    ])
    assert rc == 0
    conn = sqlite3.connect(str(db))
    conn.execute("DROP TABLE search_journal_nodes")
    conn.execute("DROP TABLE search_journal_critics")
    conn.execute(
        """
        CREATE TABLE search_journal_nodes (
            campaign_id               TEXT NOT NULL,
            node_id                   TEXT NOT NULL,
            island                    TEXT NOT NULL,
            layer                     TEXT NOT NULL CHECK (layer IN ('framework', 'kernel', 'lower_layer')),
            hypothesis                TEXT NOT NULL,
            status                    TEXT NOT NULL CHECK (status IN (
                'open', 'active', 'supported', 'pruned', 'blocked', 'reopened'
            )),
            parent_node_id            TEXT,
            premises_json             TEXT NOT NULL DEFAULT '[]',
            invalidated_premises_json TEXT NOT NULL DEFAULT '[]',
            metric_value              REAL,
            prune_reason              TEXT,
            note                      TEXT NOT NULL DEFAULT '',
            created_at_utc            TEXT NOT NULL,
            updated_at_utc            TEXT NOT NULL,
            PRIMARY KEY (campaign_id, node_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE search_journal_critics (
            campaign_id            TEXT NOT NULL,
            review_id              TEXT NOT NULL,
            verdict                TEXT NOT NULL CHECK (verdict IN ('continue', 'stop_converged', 'stop_budget')),
            summary                TEXT NOT NULL,
            gaps_json              TEXT NOT NULL DEFAULT '[]',
            created_at_utc         TEXT NOT NULL,
            achieved_ceiling_ratio REAL,
            profile_wave           INTEGER,
            PRIMARY KEY (campaign_id, review_id)
        )
        """
    )
    conn.executemany(
        "INSERT INTO search_journal_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                camp, "serve-verified", "mp8-core", "framework", "Verified serving baseline",
                "supported", None, "[]", "[]", 29.85, None, "",
                "2026-12-16T01:00:00.000000Z", "2026-12-16T01:05:00.000000Z",
            ),
            (
                camp, "mega-wip", "mp8-core", "kernel", "In-flight megakernel compile/run",
                "active", "serve-verified", "[]", "[]", None, None, "running on die0",
                "2026-12-16T01:10:00.000000Z", "2026-12-16T01:12:00.000000Z",
            ),
            (
                camp, "tp2-reopened", "tp2-island", "framework", "Reopened topology branch",
                "reopened", None, '["HBM limit"]', '["HBM limit -> freed"]', None, "OOM", "",
                "2026-12-16T01:15:00.000000Z", "2026-12-16T01:16:00.000000Z",
            ),
        ],
    )
    conn.execute(
        "INSERT INTO search_journal_critics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            camp, "critic-legacy-1", "continue", "Wave 1 ongoing",
            '["Kernel fusion pending"]', "2026-12-16T01:20:00.000000Z", 0.41, 1,
        ),
    )
    conn.commit()
    conn.close()

    # 1. Readonly list & frontier load the unmigrated legacy 14-col / 8-col DB without error!
    rc, listed = _run_json(capsys, ["journal", "list", "--ledger", str(db), "--campaign", camp])
    assert rc == 0
    nodes = listed["payload"]["nodes"]  # type: ignore[index]
    assert len(nodes) == 3
    assert nodes[0]["metric_unit"] is None
    assert nodes[0]["owner_role"] is None

    rc, f_before = _run_json(capsys, ["journal", "frontier", "--ledger", str(db), "--campaign", camp])
    assert rc == 0
    assert f_before["payload"]["ready_to_stop"] is False  # type: ignore[index]
    assert f_before["payload"]["latest_critic"]["goal_mode"] == "ceiling_ratio"  # type: ignore[index]

    # 2. Recording stop_interrupted migrates both tables atomically and preserves prior critic rows!
    rc, c_int = _run_json(capsys, [
        "journal", "critic", "--ledger", str(db), "--campaign", camp,
        "--verdict", "stop_interrupted",
        "--summary", "Coordinator externally halted campaign due to cluster maintenance.",
        "--gap", "mega-wip and tp2-reopened paused mid-wave",
    ])
    assert rc == 0
    assert c_int["payload"]["verdict"] == "stop_interrupted"  # type: ignore[index]

    conn = sqlite3.connect(str(db))
    critic_rows = conn.execute(
        "SELECT review_id, verdict, goal_mode FROM search_journal_critics ORDER BY rowid"
    ).fetchall()
    conn.close()
    assert len(critic_rows) == 2
    assert critic_rows[0] == ("critic-legacy-1", "continue", "ceiling_ratio")
    assert critic_rows[1][1:] == ("stop_interrupted", "ceiling_ratio")

    # 3. Frontier reports clean closure while preserving last verified result and interrupted_node_ids!
    rc, f_int = _run_json(capsys, ["journal", "frontier", "--ledger", str(db), "--campaign", camp])
    assert rc == 0
    p_int = f_int["payload"]
    assert isinstance(p_int, dict)
    assert p_int["ready_to_stop"] is True
    assert p_int["stop_blockers"] == []
    assert p_int["latest_critic"]["verdict"] == "stop_interrupted"
    assert p_int["interrupted_node_ids"] == ["mega-wip"]
    assert p_int["active_node_ids"] == ["mega-wip"]
    assert p_int["reopened_node_ids"] == ["tp2-reopened"]
    core_isl = next(i for i in p_int["islands"] if i["island"] == "mp8-core")
    assert core_isl["best_metric"] is None
    assert core_isl["best_node_id"] is None
    assert core_isl["mixed_metric_units"] == ["untyped_legacy"]
    assert core_isl["comparable_groups_count"] == 0

    # 4. Human text renderers work cleanly for frontier and list.
    assert exp_run(["journal", "frontier", "--ledger", str(db), "--campaign", camp]) == 0
    text_frontier = capsys.readouterr().out
    assert "interrupted_nodes: mega-wip" in text_frontier
    assert "goal_mode=ceiling_ratio" in text_frontier
    assert exp_run(["journal", "list", "--ledger", str(db), "--campaign", camp]) == 0
    assert "serve-verified" in capsys.readouterr().out

    # 5. Mutating a node after stop_interrupted marks the critic review stale.
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", str(db), "--campaign", camp,
        "--node", "mega-wip", "--note", "touched after interrupt",
        "--owner-role", "core_codesign", "--evidence-scope", "unit_op",
        "--promotion-stage", "none",
    ])
    assert rc == 0
    rc, f_stale = _run_json(capsys, ["journal", "frontier", "--ledger", str(db), "--campaign", camp])
    assert rc == 0
    assert f_stale["payload"]["ready_to_stop"] is False  # type: ignore[index]
    assert "critic_review_stale" in f_stale["payload"]["stop_blockers"]  # type: ignore[index]


def test_search_journal_invalidate_preserves_typed_metadata_and_contract_validation(
    tmp_path: Path,
) -> None:
    """Premise invalidation preserves all typed metadata; invalid enum/metric values fail fast."""
    ledger = ExperimentLedger(tmp_path / "typed-meta.sqlite3")
    journal = SearchJournal(ledger, "camp-typed")

    journal.add_node(
        node_id="n-pruned",
        island="isl-1",
        layer="kernel",
        hypothesis="Fused op",
        status="pruned",
        premises=("CANN 8.0 lacks op",),
        prune_reason="Unsupported in CANN 8.0",
        metric_value=1.25,
        metric_name="kernel_speedup",
        metric_unit="x",
        metric_direction="maximize",
        workload_tag="gate1_real_cap",
        evidence_scope="unit_op",
        promotion_stage="candidate_stackable",
        owner_role="core_codesign",
        evidence_run_id="run-001",
    )
    receipt = journal.invalidate_premise(premise_query="CANN 8.0", reason="Upgraded to CANN 8.5")
    assert len(receipt.reopened_nodes) == 1
    revived = receipt.reopened_nodes[0]
    assert revived.status == "reopened"
    assert revived.metric_name == "kernel_speedup"
    assert revived.metric_unit == "x"
    assert revived.metric_direction == "maximize"
    assert revived.workload_tag == "gate1_real_cap"
    assert revived.evidence_scope == "unit_op"
    assert revived.promotion_stage == "candidate_stackable"
    assert revived.owner_role == "core_codesign"
    assert revived.evidence_run_id == "run-001"

    # Contract validation rejects bad enums, bool/non-finite metrics, and empty labels.
    with pytest.raises(ValueError, match="metric_value"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", metric_value=float("nan"),
        )
    with pytest.raises(ValueError, match="metric_value"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", metric_value=True,
        )
    with pytest.raises(ValueError, match="evidence_scope"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", evidence_scope="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="promotion_stage"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", promotion_stage="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="owner_role"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", owner_role="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="metric_unit"):
        SearchJournalNode(
            campaign_id="c", node_id="n", island="i", layer="kernel",
            hypothesis="h", status="open", metric_unit="   ",
        )
    with pytest.raises(ValueError, match="goal mode"):
        CriticReview(
            campaign_id="c", review_id="r", verdict="stop_interrupted",
            summary="s", goal_mode="bogus",  # type: ignore[arg-type]
        )


def test_p0_4_frontier_cannot_weaken_goal_mode_or_ceiling_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-4: Read-only frontier queries can tighten, never weaken, critic goal_mode or threshold."""
    db = str(tmp_path / "p0-4-goal-floor.sqlite3")
    camp = "camp-goal-floor"

    cas_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-1", "framework"),
        ("k-1", "kernel"),
        ("ll-1", "lower_layer"),
    )
    for nid, layer in cas_layers:
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", f"isl-{layer}", "--layer", layer,
            "--hypothesis", f"Measured {layer}", "--status", "supported", "--metric", "22.0",
            "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
            "--evidence-scope", "full_target_serving",
        ])
        assert rc == 0

    # Record stop_converged under ceiling_ratio without achieved_ceiling_ratio.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "ceiling_ratio",
        "--summary", "Attempted convergence without ceiling ratio.",
    ])
    assert rc == 0

    # Weakening via frontier --goal-mode exploratory or explicit_target MUST stay blocked and keep
    # missing_achieved_ceiling_ratio enforced!
    for weaker in ("exploratory", "explicit_target"):
        rc, f_weak = _run_json(capsys, [
            "journal", "frontier", "--ledger", db, "--campaign", camp,
            "--goal-mode", weaker,
        ])
        assert rc == 0
        p_weak = f_weak["payload"]
        assert isinstance(p_weak, dict)
        assert p_weak["ready_to_stop"] is False
        assert p_weak["goal_mode"] == "ceiling_ratio"
        assert "missing_achieved_ceiling_ratio" in p_weak["stop_blockers"]
        assert f"goal_mode_weakening_requires_fresh_critic:ceiling_ratio->{weaker}" in p_weak["stop_blockers"]

    # Record stop_converged with 0.45 (< default 0.65); weakening threshold via frontier MUST fail.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--achieved-ceiling-ratio", "0.45",
        "--summary", "Reached 45% ceiling.",
    ])
    assert rc == 0
    rc, f_low_thresh = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--ceiling-target-ratio", "0.40",
    ])
    assert rc == 0
    p_low = f_low_thresh["payload"]
    assert isinstance(p_low, dict)
    assert p_low["ready_to_stop"] is False
    assert p_low["ceiling_target_ratio"] == pytest.approx(0.65)
    assert "below_ceiling_convergence_ratio:0.45<0.65" in p_low["stop_blockers"]
    assert "ceiling_target_weakening_requires_fresh_critic:0.65->0.40" in p_low["stop_blockers"]

    # Tightening threshold via frontier IS allowed.
    rc, f_tight = _run_json(capsys, [
        "journal", "frontier", "--ledger", db, "--campaign", camp,
        "--ceiling-target-ratio", "0.80",
    ])
    assert rc == 0
    p_tight = f_tight["payload"]
    assert isinstance(p_tight, dict)
    assert p_tight["ready_to_stop"] is False
    assert p_tight["ceiling_target_ratio"] == pytest.approx(0.80)
    assert "below_ceiling_convergence_ratio:0.45<0.80" in p_tight["stop_blockers"]
    assert not any(b.startswith("ceiling_target_weakening_requires_fresh_critic") for b in p_tight["stop_blockers"])

    # A fresh critic review explicitly lowering the persisted target threshold clears frontier.
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--achieved-ceiling-ratio", "0.55",
        "--ceiling-target-ratio", "0.50",
        "--summary", "Fresh critic ratified 0.50 ceiling target for memory-bound decode regime.",
    ])
    assert rc == 0
    rc, f_ok = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_ok = f_ok["payload"]
    assert isinstance(p_ok, dict)
    assert p_ok["ready_to_stop"] is True
    assert p_ok["stop_blockers"] == []
    assert p_ok["ceiling_target_ratio"] == pytest.approx(0.50)


def test_p0_4_explicit_target_evidence_and_unmeasured_layer_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-4: Unscoped+unmeasured nodes never count as empirical coverage; explicit_target requires evidence."""
    db = str(tmp_path / "p0-4-explicit-target.sqlite3")
    camp = "camp-explicit"

    # 1. Paper-only supported/pruned nodes with evidence_scope=None and metric=None do NOT cover layers.
    for nid, layer, st in (
        ("fw-paper", "framework", "supported"),
        ("k-paper", "kernel", "pruned"),
        ("ll-paper", "lower_layer", "supported"),
    ):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", f"isl-{layer}", "--layer", layer,
            "--hypothesis", "Unmeasured paper note", "--status", st,
        ])
        assert rc == 0

    rc, f_unmeasured = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_unm = f_unmeasured["payload"]
    assert isinstance(p_unm, dict)
    assert dict(p_unm["layer_explored_counts"]) == {"framework": 0, "kernel": 0, "lower_layer": 0}
    assert p_unm["untouched_layers"] == ["framework", "kernel", "lower_layer"]

    # 2. Cover all 3 layers with unit_op evidence only -> explicit_target MUST still fail closed!
    for nid, layer in (("fw-op", "framework"), ("k-op", "kernel"), ("ll-op", "lower_layer")):
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db, "--campaign", camp,
            "--node", nid, "--island", f"isl-{layer}", "--layer", layer,
            "--hypothesis", f"Unit-op measurement on {layer}", "--status", "supported",
            "--metric", "1.40", "--metric-name", "op_speedup", "--metric-unit", "x",
            "--metric-direction", "maximize", "--evidence-scope", "unit_op",
        ])
        assert rc == 0

    # 2a. Explicit target without a structured target spec MUST fail closed with missing_explicit_target_spec!
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--summary", "Claimed explicit_target convergence without structured target definition.",
    ])
    assert rc == 0
    rc, f_no_spec = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_nospec = f_no_spec["payload"]
    assert isinstance(p_nospec, dict)
    assert p_nospec["untouched_layers"] == []
    assert p_nospec["ready_to_stop"] is False
    assert "missing_explicit_target_spec" in p_nospec["stop_blockers"]

    # 2b. Even with a structured target spec, unit_op-only evidence MUST fail closed!
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--target-metric-name", "tpot_p50", "--target-metric-unit", "ms",
        "--target-metric-direction", "minimize", "--target-threshold", "22.0",
        "--summary", "Claimed explicit_target convergence with only unit_op measurements.",
    ])
    assert rc == 0
    rc, f_no_serving = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_ns = f_no_serving["payload"]
    assert isinstance(p_ns, dict)
    assert p_ns["untouched_layers"] == []
    assert p_ns["ready_to_stop"] is False
    assert "missing_explicit_target_evidence" in p_ns["stop_blockers"]

    # 3. Untyped serving metric (missing metric_unit) STILL fails explicit_target!
    rc, _ = _run_json(capsys, [
        "journal", "add", "--ledger", db, "--campaign", camp,
        "--node", "serve-untyped", "--island", "isl-framework", "--layer", "framework",
        "--hypothesis", "Serving run missing unit", "--status", "supported",
        "--metric", "22.0", "--evidence-scope", "full_target_serving",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--summary", "Still untyped serving metric.",
    ])
    assert rc == 0
    rc, f_untyped_serve = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    assert f_untyped_serve["payload"]["ready_to_stop"] is False  # type: ignore[index]
    assert "missing_explicit_target_evidence" in f_untyped_serve["payload"]["stop_blockers"]  # type: ignore[index]

    # 4a. Missed explicit target (99.0 ms vs <= 22.0 ms) MUST fail closed with explicit_target_not_met!
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "serve-untyped", "--metric", "99.0",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--evidence-scope", "min_group_serving",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--target-metric-name", "tpot_p50", "--target-metric-unit", "ms",
        "--target-metric-direction", "minimize", "--target-threshold", "22.0",
        "--summary", "Incorrectly claimed convergence at 99.0 ms against <= 22.0 ms target.",
    ])
    assert rc == 0
    rc, f_missed = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    p_missed = f_missed["payload"]
    assert isinstance(p_missed, dict)
    assert p_missed["ready_to_stop"] is False
    assert "explicit_target_not_met:99.0vs22.0" in p_missed["stop_blockers"]

    # 4b. Typed min_group_serving / full_target_serving evidence meeting <= 22.0 ms clears explicit_target!
    rc, _ = _run_json(capsys, [
        "journal", "update", "--ledger", db, "--campaign", camp,
        "--node", "serve-untyped", "--metric", "21.8",
        "--metric-name", "tpot_p50", "--metric-unit", "ms", "--metric-direction", "minimize",
        "--evidence-scope", "min_group_serving",
    ])
    assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db, "--campaign", camp,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--summary", "Measured serving TPOT 21.8 ms <= 22.0 ms explicit target.",
    ])
    assert rc == 0
    rc, f_serving_ok = _run_json(capsys, ["journal", "frontier", "--ledger", db, "--campaign", camp])
    assert rc == 0
    assert f_serving_ok["payload"]["ready_to_stop"] is True  # type: ignore[index]
    assert f_serving_ok["payload"]["stop_blockers"] == []  # type: ignore[index]

    # 5. achieved_ceiling_ratio with unit_op-only evidence MUST NOT satisfy explicit_target!
    db_ratio = str(tmp_path / "p0-4-explicit-ratio.sqlite3")
    camp_r = "camp-explicit-ratio"
    cas_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-1", "framework"),
        ("k-1", "kernel"),
        ("ll-1", "lower_layer"),
    )
    for nid, layer in cas_layers:
        rc, _ = _run_json(capsys, [
            "journal", "add", "--ledger", db_ratio, "--campaign", camp_r,
            "--node", nid, "--island", f"isl-{layer}", "--layer", layer,
            "--hypothesis", "Unit-op coverage", "--status", "supported",
            "--metric", "1.5", "--metric-unit", "x", "--metric-direction", "maximize",
            "--evidence-scope", "unit_op",
        ])
        assert rc == 0
    rc, _ = _run_json(capsys, [
        "journal", "critic", "--ledger", db_ratio, "--campaign", camp_r,
        "--verdict", "stop_converged", "--goal-mode", "explicit_target",
        "--achieved-ceiling-ratio", "0.70",
        "--target-metric-unit", "x", "--target-metric-direction", "maximize",
        "--target-threshold", "1.4",
        "--summary", "Attempted explicit_target with only unit_op evidence + ceiling ratio.",
    ])
    assert rc == 0
    rc, f_ratio_blocked = _run_json(capsys, ["journal", "frontier", "--ledger", db_ratio, "--campaign", camp_r])
    assert rc == 0
    p_rb = f_ratio_blocked["payload"]
    assert isinstance(p_rb, dict)
    assert p_rb["ready_to_stop"] is False
    assert "missing_explicit_target_evidence" in p_rb["stop_blockers"]


def test_p0_4_compile_only_promotion_rejected_and_core_codesign_stays_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-4: compile_only cannot claim empirical promotion stages or close core_codesign tracks."""
    ledger = ExperimentLedger(tmp_path / "p0-4-compile-only.sqlite3")
    journal = SearchJournal(ledger, "camp-compile-gate")

    # 1. Direct contract + add_node + CLI reject compile_only claiming any empirical promotion_stage.
    empirical_stages: tuple[JournalPromotionStage, ...] = (
        "candidate_stackable", "scale_up_justified", "goal_converged",
    )
    for stage in empirical_stages:
        with pytest.raises(ValueError, match="compile_only"):
            SearchJournalNode(
                campaign_id="camp-compile-gate",
                node_id=f"bad-{stage}",
                island="megakernel",
                layer="kernel",
                hypothesis="Compiled ELF only",
                status="supported",
                evidence_scope="compile_only",
                promotion_stage=stage,
            )
        with pytest.raises(ValueError, match="compile_only"):
            journal.add_node(
                node_id=f"bad-{stage}",
                island="megakernel",
                layer="kernel",
                hypothesis="Compiled ELF only",
                status="supported",
                evidence_scope="compile_only",
                promotion_stage=stage,
            )

    rc, err_doc = _run_json(capsys, [
        "journal", "add", "--ledger", str(ledger.db_path), "--campaign", "camp-compile-gate",
        "--node", "cli-bad", "--island", "megakernel", "--layer", "kernel",
        "--hypothesis", "Compiled only claiming goal_converged",
        "--status", "supported", "--evidence-scope", "compile_only",
        "--promotion-stage", "goal_converged",
    ])
    assert rc == int(ExitCode.USAGE_ERROR)
    assert err_doc["is_error"] is True

    # 2. update_node also rejects promoting a compile_only node OR downgrading scope to compile_only.
    journal.add_node(
        node_id="kern-compile-only",
        island="megakernel",
        layer="kernel",
        hypothesis="Compiled core codesign kernel without NPU execution",
        status="supported",
        evidence_scope="compile_only",
        promotion_stage="none",
        owner_role="core_codesign",
    )
    with pytest.raises(ValueError, match="compile_only"):
        journal.update_node(node_id="kern-compile-only", promotion_stage="goal_converged")

    journal.add_node(
        node_id="kern-unit-promoted",
        island="megakernel",
        layer="kernel",
        hypothesis="Unit-op verified kernel",
        status="supported",
        metric_value=1.35,
        metric_name="kernel_speedup",
        metric_unit="x",
        metric_direction="maximize",
        evidence_scope="unit_op",
        promotion_stage="candidate_stackable",
        owner_role="fast_track",
    )
    with pytest.raises(ValueError, match="compile_only"):
        journal.update_node(node_id="kern-unit-promoted", evidence_scope="compile_only")

    # 3. Even when another node covers every stack layer, a `supported` compile_only core_codesign
    #    node MUST remain in open_core_codesign_node_ids and block stop_converged!
    other_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-ok", "framework"),
        ("ll-ok", "lower_layer"),
    )
    for nid, layer in other_layers:
        journal.add_node(
            node_id=nid,
            island=f"isl-{layer}",
            layer=layer,
            hypothesis=f"Measured {layer}",
            status="supported",
            metric_value=24.0,
            metric_name="tpot_p50",
            metric_unit="ms",
            metric_direction="minimize",
            evidence_scope="full_target_serving",
            owner_role="fast_track",
        )
    journal.record_critic(
        verdict="stop_converged",
        achieved_ceiling_ratio=0.75,
        summary="Tried to close with compile-only supported core_codesign track.",
    )
    f_blocked = journal.frontier()
    assert f_blocked.untouched_layers == ()
    assert f_blocked.open_core_codesign_node_ids == ("kern-compile-only",)
    assert f_blocked.ready_to_stop is False
    assert "open_core_codesign_tracks:kern-compile-only" in f_blocked.stop_blockers
    mega_isl = next(i for i in f_blocked.islands if i.island == "megakernel")
    assert mega_isl.open_core_codesign_count == 1
    assert mega_isl.highest_promotion_stage == "candidate_stackable"

    # 4. Once empirically verified on full_target_serving, core_codesign closes cleanly.
    journal.update_node(
        node_id="kern-compile-only",
        status="supported",
        metric_value=19.8,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        evidence_scope="full_target_serving",
        promotion_stage="goal_converged",
        evidence_run_id="run-core-verified",
    )
    journal.record_critic(
        verdict="stop_converged",
        achieved_ceiling_ratio=0.78,
        summary="Core codesign empirically verified on target serving workload.",
    )
    f_ok = journal.frontier()
    assert f_ok.open_core_codesign_node_ids == ()
    assert f_ok.ready_to_stop is True
    assert f_ok.stop_blockers == ()


def test_p1_5_metric_identity_legacy_quarantine_and_stale_metric_clearing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-5: TTFT vs TPOT and distinct evidence scopes never compete; untyped rows quarantined; stale cleared."""
    db = tmp_path / "p1-5-metrics.sqlite3"
    ledger = ExperimentLedger(db)
    camp = "camp-p1-5"
    journal = SearchJournal(ledger, camp)

    # 1. TTFT (ms, minimize, c384) and TPOT (ms, minimize, c384) in the SAME island MUST NOT compete!
    journal.add_node(
        node_id="ttft-120ms",
        island="decode-island",
        layer="framework",
        hypothesis="Prefill TTFT baseline",
        status="supported",
        metric_value=120.0,
        metric_name="ttft_p50",
        metric_unit="ms",
        metric_direction="minimize",
        workload_tag="c384",
        evidence_scope="full_target_serving",
    )
    journal.add_node(
        node_id="tpot-29ms",
        island="decode-island",
        layer="framework",
        hypothesis="Decode TPOT baseline",
        status="supported",
        metric_value=29.85,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        workload_tag="c384",
        evidence_scope="full_target_serving",
    )
    f_both = journal.frontier(primary_metric_unit="ms", primary_workload_tag="c384")
    isl_both = f_both.islands[0]
    assert isl_both.best_metric is None
    assert isl_both.best_node_id is None
    assert isl_both.comparable_groups_count == 2

    # Disambiguating by primary_metric_name selects TPOT cleanly.
    rc, f_tpot = _run_json(capsys, [
        "journal", "frontier", "--ledger", str(db), "--campaign", camp,
        "--primary-metric-name", "tpot_p50",
    ])
    assert rc == 0
    isl_tpot = f_tpot["payload"]["islands"][0]  # type: ignore[index]
    assert isl_tpot["best_metric"] == pytest.approx(29.85)
    assert isl_tpot["best_node_id"] == "tpot-29ms"
    assert isl_tpot["metric_name"] == "tpot_p50"
    assert isl_tpot["evidence_scope"] == "full_target_serving"

    # 2. Same metric_name/unit/direction/workload under different evidence_scope MUST NOT compete!
    journal.add_node(
        node_id="tpot-unit-12ms",
        island="decode-island",
        layer="kernel",
        hypothesis="Isolated unit_op latency (not full serving)",
        status="supported",
        metric_value=12.0,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        workload_tag="c384",
        evidence_scope="unit_op",
    )
    f_scope_ambig = journal.frontier(primary_metric_name="tpot_p50")
    assert f_scope_ambig.islands[0].best_metric is None
    assert f_scope_ambig.islands[0].comparable_groups_count == 3

    rc, f_scope_exact = _run_json(capsys, [
        "journal", "frontier", "--ledger", str(db), "--campaign", camp,
        "--primary-metric-name", "tpot_p50",
        "--primary-evidence-scope", "full_target_serving",
    ])
    assert rc == 0
    isl_scope = f_scope_exact["payload"]["islands"][0]  # type: ignore[index]
    assert isl_scope["best_metric"] == pytest.approx(29.85)
    assert isl_scope["best_node_id"] == "tpot-29ms"

    # 3. Two untyped legacy v10 rows (29.853546 ms vs 1.326x, both metric_unit=None) MUST be quarantined!
    camp_q = "camp-quarantine"
    j_q = SearchJournal(ledger, camp_q)
    j_q.add_node(
        node_id="legacy-tpot",
        island="v10-island",
        layer="framework",
        hypothesis="Legacy untyped TPOT 29.853546 ms",
        status="supported",
        metric_value=29.853546,
    )
    j_q.add_node(
        node_id="legacy-speedup",
        island="v10-island",
        layer="kernel",
        hypothesis="Legacy untyped kernel speedup 1.326x",
        status="supported",
        metric_value=1.326,
    )
    f_q = j_q.frontier()
    isl_q = f_q.islands[0]
    assert isl_q.best_metric is None
    assert isl_q.best_node_id is None
    assert isl_q.mixed_metric_units == ("untyped_legacy",)
    assert isl_q.comparable_groups_count == 0

    # Adding a typed node alongside untyped rows still refuses unscoped auto-ranking until filtered.
    j_q.add_node(
        node_id="typed-tpot",
        island="v10-island",
        layer="framework",
        hypothesis="Typed TPOT",
        status="supported",
        metric_value=24.10,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        evidence_scope="full_target_serving",
    )
    f_q_mixed = j_q.frontier()
    assert f_q_mixed.islands[0].best_metric is None
    assert f_q_mixed.islands[0].mixed_metric_units == ("ms", "untyped_legacy")
    f_q_ms = j_q.frontier(primary_metric_unit="ms")
    assert f_q_ms.islands[0].best_metric == pytest.approx(24.10)
    assert f_q_ms.islands[0].best_node_id == "typed-tpot"
    assert f_q_ms.islands[0].mixed_metric_units == ("ms", "untyped_legacy")

    # 4. update_node clears stale metric_value and evidence_run_id when meaning/scope changes!
    j_q.add_node(
        node_id="mutable-node",
        island="mut-island",
        layer="kernel",
        hypothesis="Initial unit-op run",
        status="supported",
        metric_value=1.326,
        metric_name="kernel_speedup",
        metric_unit="x",
        metric_direction="maximize",
        workload_tag="gate1_cap",
        evidence_scope="unit_op",
        evidence_run_id="run-op-1326",
    )
    # Non-meaning update preserves metric_value and evidence_run_id.
    same = j_q.update_node(node_id="mutable-node", note="double-checked")
    assert same.metric_value == pytest.approx(1.326)
    assert same.evidence_run_id == "run-op-1326"

    # Changing evidence_scope without new metric/run_id clears BOTH stale values.
    scope_changed = j_q.update_node(node_id="mutable-node", evidence_scope="full_target_serving")
    assert scope_changed.evidence_scope == "full_target_serving"
    assert scope_changed.metric_value is None
    assert scope_changed.evidence_run_id is None

    # Supplying a new metric with workload change keeps the new metric but clears stale evidence_run_id.
    re_measured = j_q.update_node(
        node_id="mutable-node",
        metric_value=29.85,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        evidence_run_id="run-serve-old",
    )
    assert re_measured.metric_value == pytest.approx(29.85)
    assert re_measured.evidence_run_id == "run-serve-old"

    wl_changed = j_q.update_node(
        node_id="mutable-node",
        workload_tag="c384_n2160",
        metric_value=24.10,
    )
    assert wl_changed.workload_tag == "c384_n2160"
    assert wl_changed.metric_value == pytest.approx(24.10)
    assert wl_changed.evidence_run_id is None

    # Changing metric_name without metric clears stale metric_value.
    name_changed = j_q.update_node(node_id="mutable-node", metric_name="ttft_p50")
    assert name_changed.metric_name == "ttft_p50"
    assert name_changed.metric_value is None


def test_p1_6_transactional_journal_rev_snapshot_frontier_and_persisted_interrupted_ids(
    tmp_path: Path,
) -> None:
    """P1-6: Monotonic journal_rev beats timestamp skew, snapshot frontier is atomic, interrupted IDs persist."""
    db = tmp_path / "p1-6-revisions.sqlite3"
    ledger = ExperimentLedger(db)
    camp = "camp-p1-6"
    journal = SearchJournal(ledger, camp)

    # 1. Monotonic updated_rev & reviewed_journal_rev drive critic_review_stale regardless of clock skew.
    n_fw = journal.add_node(
        node_id="fw-1", island="isl-fw", layer="framework", hypothesis="FW",
        status="supported", metric_value=25.0, metric_unit="ms", metric_direction="minimize",
        evidence_scope="full_target_serving",
    )
    n_k = journal.add_node(
        node_id="k-1", island="isl-k", layer="kernel", hypothesis="K",
        status="supported", metric_value=24.0, metric_unit="ms", metric_direction="minimize",
        evidence_scope="full_target_serving",
    )
    n_ll = journal.add_node(
        node_id="ll-1", island="isl-ll", layer="lower_layer", hypothesis="LL",
        status="supported", metric_value=23.0, metric_unit="ms", metric_direction="minimize",
        evidence_scope="full_target_serving",
    )
    assert (n_fw.updated_rev, n_k.updated_rev, n_ll.updated_rev) == (1, 2, 3)

    c1 = journal.record_critic(
        verdict="stop_converged",
        achieved_ceiling_ratio=0.72,
        summary="All 3 layers verified.",
    )
    assert c1.reviewed_journal_rev == 3

    # Skew node timestamps far into the future: rev 3 <= rev 3 MUST NOT trigger false staleness!
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE search_journal_nodes SET updated_at_utc = '2099-01-01T00:00:00.000000Z' WHERE campaign_id = ?",
        (camp,),
    )
    conn.commit()
    conn.close()
    f_not_stale = journal.frontier()
    assert f_not_stale.snapshot_journal_rev == 3
    assert f_not_stale.ready_to_stop is True
    assert "critic_review_stale" not in f_not_stale.stop_blockers

    # Mutate a node (rev 4) and skew its timestamp far into the past: rev 4 > rev 3 MUST trigger staleness!
    n_upd = journal.update_node(node_id="k-1", note="post-critic edit")
    assert n_upd.updated_rev == 4
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE search_journal_nodes SET updated_at_utc = '2020-01-01T00:00:00.000000Z' "
        "WHERE campaign_id = ? AND node_id = 'k-1'",
        (camp,),
    )
    conn.commit()
    conn.close()
    f_stale = journal.frontier()
    assert f_stale.ready_to_stop is False
    assert "critic_review_stale" in f_stale.stop_blockers

    # 2. Persisted interrupted_node_ids_json survives subsequent node status transitions!
    camp_int = "camp-p1-6-int"
    j_int = SearchJournal(ledger, camp_int)
    j_int.add_node(
        node_id="wip-a", island="isl-a", layer="kernel", hypothesis="WIP A", status="active",
    )
    j_int.add_node(
        node_id="wip-b", island="isl-b", layer="framework", hypothesis="WIP B", status="active",
    )
    j_int.add_node(
        node_id="queued-c", island="isl-c", layer="lower_layer", hypothesis="Queued C", status="open",
    )
    c_int = j_int.record_critic(
        verdict="stop_interrupted",
        summary="External maintenance stop while wip-a and wip-b were active.",
    )
    assert c_int.interrupted_node_ids == ("wip-a", "wip-b")
    f_int_before = j_int.frontier()
    assert f_int_before.ready_to_stop is True
    assert f_int_before.interrupted_node_ids == ("wip-a", "wip-b")

    # Mutate all three nodes after interruption: historical interrupted snapshot MUST remain ("wip-a", "wip-b")!
    j_int.update_node(node_id="wip-a", status="pruned", prune_reason="aborted")
    j_int.update_node(
        node_id="wip-b", status="supported", metric_value=20.0,
        metric_unit="ms", metric_direction="minimize", evidence_scope="full_target_serving",
    )
    j_int.update_node(node_id="queued-c", status="active")
    f_int_after = j_int.frontier()
    assert f_int_after.active_node_ids == ("queued-c",)
    assert f_int_after.interrupted_node_ids == ("wip-a", "wip-b")
    assert "critic_review_stale" in f_int_after.stop_blockers

    # Empty interrupted snapshot stays empty even when new active nodes are added later!
    j_empty = SearchJournal(ledger, "camp-p1-6-int-empty")
    j_empty.add_node(
        node_id="done-1", island="isl-a", layer="framework", hypothesis="Done", status="supported",
        metric_value=25.0, metric_unit="ms", metric_direction="minimize", evidence_scope="full_target_serving",
    )
    c_empty = j_empty.record_critic(verdict="stop_interrupted", summary="Stopped cleanly between waves.")
    assert c_empty.interrupted_node_ids == ()
    j_empty.add_node(
        node_id="later-active", island="isl-b", layer="kernel", hypothesis="Later WIP", status="active",
    )
    f_empty = j_empty.frontier()
    assert f_empty.active_node_ids == ("later-active",)
    assert f_empty.interrupted_node_ids == ()

    # 3. Additive migration of a 9-col critics table (already having stop_interrupted + goal_mode)
    #    adds reviewed_journal_rev / interrupted_node_ids_json / ceiling_target_ratio without losing rows!
    db_9col = tmp_path / "p1-6-9col.sqlite3"
    ledger_9col = ExperimentLedger(db_9col)
    j_9col = SearchJournal(ledger_9col, "camp-9col")
    j_9col.add_node(
        node_id="n1", island="isl-a", layer="framework", hypothesis="Seed", status="active",
    )
    conn = sqlite3.connect(str(db_9col))
    conn.execute("DROP TABLE search_journal_meta")
    conn.execute("DROP TABLE search_journal_critics")
    conn.execute(
        """
        CREATE TABLE search_journal_critics (
            campaign_id            TEXT NOT NULL,
            review_id              TEXT NOT NULL,
            verdict                TEXT NOT NULL CHECK (verdict IN (
                'continue', 'stop_converged', 'stop_budget', 'stop_interrupted'
            )),
            summary                TEXT NOT NULL,
            gaps_json              TEXT NOT NULL DEFAULT '[]',
            created_at_utc         TEXT NOT NULL,
            achieved_ceiling_ratio REAL,
            profile_wave           INTEGER,
            goal_mode              TEXT NOT NULL DEFAULT 'ceiling_ratio' CHECK (goal_mode IN (
                'ceiling_ratio', 'explicit_target', 'exploratory'
            )),
            PRIMARY KEY (campaign_id, review_id)
        )
        """
    )
    conn.execute(
        "INSERT INTO search_journal_critics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "camp-9col", "critic-9col-prior", "stop_interrupted", "Prior 9-col interrupt",
            "[]", "2026-12-17T00:00:00.000000Z", None, 1, "ceiling_ratio",
        ),
    )
    conn.commit()
    conn.close()

    # Readonly frontier on unmigrated 9-col DB falls back to active_ids for NULL interrupted_node_ids_json.
    f_9col_pre = j_9col.frontier()
    assert f_9col_pre.interrupted_node_ids == ("n1",)
    # Writing a new critic runs additive ALTER TABLE and preserves the prior row!
    c_9col_new = j_9col.record_critic(verdict="stop_interrupted", summary="Post-migration interrupt")
    assert c_9col_new.reviewed_journal_rev is not None
    assert c_9col_new.interrupted_node_ids == ("n1",)
    conn = sqlite3.connect(str(db_9col))
    rows_9col = conn.execute(
        "SELECT review_id, reviewed_journal_rev, interrupted_node_ids_json "
        "FROM search_journal_critics ORDER BY rowid"
    ).fetchall()
    conn.close()
    assert len(rows_9col) == 2
    assert rows_9col[0][0] == "critic-9col-prior"
    assert rows_9col[1][1] == c_9col_new.reviewed_journal_rev
    assert json.loads(str(rows_9col[1][2])) == ["n1"]

    # 4. Concurrent WAL writers + DEFERRED snapshot frontier reader never see a split node/critic state!
    db_wal = tmp_path / "p1-6-wal-snapshot.sqlite3"
    ledger_wal = ExperimentLedger(db_wal)
    camp_wal = "camp-wal"
    j_wal = SearchJournal(ledger_wal, camp_wal)
    j_wal.add_node(
        node_id="seed-0", island="isl-0", layer="framework", hypothesis="Seed", status="active",
    )
    errors: list[str] = []
    done_writing = threading.Event()

    def _writer() -> None:
        local_j = SearchJournal(ExperimentLedger(db_wal), camp_wal)
        for idx in range(1, 21):
            local_j.add_node(
                node_id=f"w-{idx}",
                island="isl-0",
                layer="kernel",
                hypothesis=f"Concurrent node {idx}",
                status="active",
            )
            local_j.record_critic(
                verdict="stop_interrupted",
                summary=f"Concurrent interrupt {idx}",
            )
        done_writing.set()

    def _reader() -> None:
        local_j = SearchJournal(ExperimentLedger(db_wal), camp_wal)
        while not done_writing.is_set():
            snap = local_j.frontier()
            if (
                snap.latest_critic is not None
                and snap.latest_critic.verdict == "stop_interrupted"
                and len(snap.interrupted_node_ids) > snap.total_nodes
            ):
                errors.append(
                    f"Split snapshot: {len(snap.interrupted_node_ids)} interrupted > {snap.total_nodes} total"
                )
                return

    t_write = threading.Thread(target=_writer)
    t_read = threading.Thread(target=_reader)
    t_write.start()
    t_read.start()
    t_write.join()
    t_read.join()
    assert errors == []
    final_snap = j_wal.frontier()
    assert final_snap.total_nodes == 21
    assert len(final_snap.interrupted_node_ids) == 21
    assert final_snap.ready_to_stop is True


def test_r2_p0_4_explicit_target_threshold_non_weakening_and_scope_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Astra R2 P0-4: Structured explicit_target threshold, non-weakening frontier, and serving-only scope."""
    db = tmp_path / "r2-p0-4-target.sqlite3"
    ledger = ExperimentLedger(db)
    camp = "camp-r2-target"
    journal = SearchJournal(ledger, camp)

    # 1. Non-serving target_evidence_scope strictly rejected at contract, API, and CLI boundaries.
    for bad_scope in ("unit_op", "compile_only"):
        with pytest.raises(ValueError, match="target_evidence_scope"):
            CriticReview(
                campaign_id=camp,
                review_id="r-bad",
                verdict="stop_converged",
                summary="bad scope",
                goal_mode="explicit_target",
                target_evidence_scope=bad_scope,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="target_evidence_scope"):
            journal.record_critic(
                verdict="stop_converged",
                summary="bad scope",
                goal_mode="explicit_target",
                target_metric_unit="ms",
                target_metric_direction="minimize",
                target_threshold=22.0,
                target_evidence_scope=bad_scope,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="target_evidence_scope"):
            journal.frontier(target_evidence_scope=bad_scope)  # type: ignore[arg-type]
        rc_cli_bad, err_cli_bad = _run_json(capsys, [
            "journal", "critic", "--ledger", str(db), "--campaign", camp,
            "--verdict", "stop_converged", "--goal-mode", "explicit_target",
            "--target-evidence-scope", bad_scope, "--summary", "cli bad scope",
        ])
        assert rc_cli_bad == int(ExitCode.USAGE_ERROR)
        assert err_cli_bad["is_error"] is True

    # 2. Populate empirical 3-layer coverage with serving TPOT = 99.0 ms (misses <= 22.0 ms target!).
    tpot_nodes: tuple[tuple[str, JournalLayer, float, JournalEvidenceScope], ...] = (
        ("fw-99", "framework", 99.0, "full_target_serving"),
        ("k-op", "kernel", 1.5, "unit_op"),
        ("ll-op", "lower_layer", 1.2, "unit_op"),
    )
    for nid, layer, val, scope in tpot_nodes:
        journal.add_node(
            node_id=nid,
            island=f"isl-{layer}",
            layer=layer,
            hypothesis=f"Measured {nid}",
            status="supported",
            metric_value=val,
            metric_name="tpot_p50" if scope == "full_target_serving" else "op_speedup",
            metric_unit="ms" if scope == "full_target_serving" else "x",
            metric_direction="minimize" if scope == "full_target_serving" else "maximize",
            workload_tag="c384_n2160",
            evidence_scope=scope,
        )

    # Spec-less explicit_target critic cannot be backfilled by read-only frontier flags!
    journal.record_critic(
        verdict="stop_converged",
        goal_mode="explicit_target",
        summary="Missing target spec on critic",
    )
    f_backfill = journal.frontier(
        target_metric_name="tpot_p50",
        target_metric_unit="ms",
        target_metric_direction="minimize",
        target_threshold=100.0,
    )
    assert f_backfill.ready_to_stop is False
    assert "missing_explicit_target_spec" in f_backfill.stop_blockers

    # Structured explicit_target <= 22.0 ms rejects 99.0 ms!
    journal.record_critic(
        verdict="stop_converged",
        goal_mode="explicit_target",
        target_metric_name="tpot_p50",
        target_metric_unit="ms",
        target_metric_direction="minimize",
        target_threshold=22.0,
        target_workload_tag="c384_n2160",
        target_evidence_scope="full_target_serving",
        summary="Claimed <= 22.0 ms target despite 99.0 ms serving measurement.",
    )
    f_miss = journal.frontier()
    assert f_miss.ready_to_stop is False
    assert "explicit_target_not_met:99.0vs22.0" in f_miss.stop_blockers

    # Frontier cannot weaken threshold (22.0 -> 100.0) or scope (full_target_serving -> min_group_serving)!
    rc_w, f_weak_doc = _run_json(capsys, [
        "journal", "frontier", "--ledger", str(db), "--campaign", camp,
        "--target-threshold", "100.0",
        "--target-evidence-scope", "min_group_serving",
    ])
    assert rc_w == 0
    pw = f_weak_doc["payload"]
    assert isinstance(pw, dict)
    assert pw["ready_to_stop"] is False
    assert pw["target_threshold"] == pytest.approx(22.0)
    assert pw["target_evidence_scope"] == "full_target_serving"
    assert "explicit_target_weakening_requires_fresh_critic:threshold:22.0->100.0" in pw["stop_blockers"]
    assert (
        "explicit_target_weakening_requires_fresh_critic:"
        "evidence_scope:full_target_serving->min_group_serving"
        in pw["stop_blockers"]
    )
    assert "explicit_target_not_met:99.0vs22.0" in pw["stop_blockers"]

    # Meeting the threshold (21.5 ms <= 22.0 ms) passes, while frontier tightening to 20.0 ms blocks!
    journal.update_node(
        node_id="fw-99",
        metric_value=21.5,
        evidence_run_id="run-serve-215",
    )
    journal.record_critic(
        verdict="stop_converged",
        goal_mode="explicit_target",
        summary="Verified 21.5 ms <= 22.0 ms on full_target_serving.",
    )
    f_met = journal.frontier()
    assert f_met.ready_to_stop is True
    assert f_met.stop_blockers == ()

    f_tight = journal.frontier(target_threshold=20.0)
    assert f_tight.ready_to_stop is False
    assert f_tight.target_threshold == pytest.approx(20.0)
    assert "explicit_target_not_met:21.5vs20.0" in f_tight.stop_blockers

    # 3. Maximize explicit_target (throughput >= 1000 tok/s) checks direction properly.
    j_max = SearchJournal(ledger, "camp-r2-max")
    max_nodes: tuple[tuple[str, JournalLayer, float, JournalEvidenceScope], ...] = (
        ("fw-tput", "framework", 800.0, "min_group_serving"),
        ("k-tput", "kernel", 1.3, "unit_op"),
        ("ll-tput", "lower_layer", 1.1, "unit_op"),
    )
    for nid, layer, val, scope in max_nodes:
        j_max.add_node(
            node_id=nid,
            island=f"isl-{layer}",
            layer=layer,
            hypothesis=f"Measured {nid}",
            status="supported",
            metric_value=val,
            metric_name="throughput" if scope == "min_group_serving" else "op_speedup",
            metric_unit="tok/s" if scope == "min_group_serving" else "x",
            metric_direction="maximize",
            evidence_scope=scope,
        )
    j_max.record_critic(
        verdict="stop_converged",
        goal_mode="explicit_target",
        target_metric_name="throughput",
        target_metric_unit="tok/s",
        target_metric_direction="maximize",
        target_threshold=1000.0,
        target_evidence_scope="min_group_serving",
        summary="Check maximize threshold.",
    )
    f_max_miss = j_max.frontier()
    assert f_max_miss.ready_to_stop is False
    assert "explicit_target_not_met:800.0vs1000.0" in f_max_miss.stop_blockers

    j_max.update_node(node_id="fw-tput", metric_value=1050.0, evidence_run_id="run-1050")
    j_max.record_critic(
        verdict="stop_converged",
        goal_mode="explicit_target",
        summary="Cleared 1050 >= 1000 tok/s.",
    )
    assert j_max.frontier().ready_to_stop is True
    # Tightening scope from min_group_serving -> full_target_serving rejects min_group-only evidence!
    f_scope_tight = j_max.frontier(target_evidence_scope="full_target_serving")
    assert f_scope_tight.ready_to_stop is False
    assert "missing_explicit_target_evidence" in f_scope_tight.stop_blockers


def test_r2_p0_4_scope_reclassification_clears_evidence_and_blocks_core_codesign(
    tmp_path: Path,
) -> None:
    """Astra R2 P0-4 & P1-5: Evidence-free reclassification clears metric/run/promotion & never covers."""
    ledger = ExperimentLedger(tmp_path / "r2-reclass.sqlite3")
    journal = SearchJournal(ledger, "camp-r2-reclass")

    base_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-1", "framework"),
        ("ll-1", "lower_layer"),
    )
    for nid, layer in base_layers:
        journal.add_node(
            node_id=nid,
            island=f"isl-{layer}",
            layer=layer,
            hypothesis=f"Measured {layer}",
            status="supported",
            metric_value=24.0,
            metric_name="tpot_p50",
            metric_unit="ms",
            metric_direction="minimize",
            evidence_scope="full_target_serving",
            evidence_run_id=f"run-{nid}",
        )

    # Compile-only core_codesign kernel with a synthetic metric & run_id.
    journal.add_node(
        node_id="kern-reclass",
        island="isl-kernel",
        layer="kernel",
        hypothesis="Compiled kernel awaiting NPU execution",
        status="supported",
        metric_value=5.0,
        metric_name="op_speedup",
        metric_unit="x",
        metric_direction="maximize",
        evidence_scope="compile_only",
        promotion_stage="none",
        owner_role="core_codesign",
        evidence_run_id="run-compile-only",
    )

    # Reclassifying compile_only -> unit_op WITHOUT fresh measurement clears metric, run_id, AND promotion_stage!
    reclassed = journal.update_node(node_id="kern-reclass", evidence_scope="unit_op")
    assert reclassed.evidence_scope == "unit_op"
    assert reclassed.metric_value is None
    assert reclassed.evidence_run_id is None
    assert reclassed.promotion_stage is None

    journal.record_critic(
        verdict="stop_converged",
        achieved_ceiling_ratio=0.75,
        summary="Tried to close using unmeasured reclassified unit_op node.",
    )
    f_unmeasured = journal.frontier()
    assert f_unmeasured.ready_to_stop is False
    assert f_unmeasured.untouched_layers == ("kernel",)
    assert f_unmeasured.open_core_codesign_node_ids == ("kern-reclass",)
    assert "untouched_stack_layers:kernel" in f_unmeasured.stop_blockers
    assert "open_core_codesign_tracks:kern-reclass" in f_unmeasured.stop_blockers

    # Promoting while changing meaning without fresh evidence MUST fail closed!
    with pytest.raises(ValueError, match="without fresh"):
        journal.update_node(
            node_id="kern-reclass",
            evidence_scope="full_target_serving",
            promotion_stage="goal_converged",
        )

    # Supplying real empirical measurement + promotion_stage succeeds and closes kernel & core_codesign.
    measured = journal.update_node(
        node_id="kern-reclass",
        evidence_scope="unit_op",
        metric_value=1.42,
        evidence_run_id="run-npu-measured",
        promotion_stage="candidate_stackable",
    )
    assert measured.metric_value == pytest.approx(1.42)
    assert measured.evidence_run_id == "run-npu-measured"
    assert measured.promotion_stage == "candidate_stackable"

    # Changing workload_tag without fresh measurement clears stale promotion_stage, metric, and run_id!
    wl_mutated = journal.update_node(node_id="kern-reclass", workload_tag="c384_n2160")
    assert wl_mutated.workload_tag == "c384_n2160"
    assert wl_mutated.metric_value is None
    assert wl_mutated.evidence_run_id is None
    assert wl_mutated.promotion_stage is None
    # Explicit non-empirical promotion_stage="none" is still allowed when meaning changes without metric.
    explicit_none = journal.update_node(
        node_id="kern-reclass",
        metric_unit="ms",
        promotion_stage="none",
    )
    assert explicit_none.promotion_stage == "none"
    assert explicit_none.metric_value is None


def test_r2_p1_5_missing_metric_direction_quarantined_unless_campaign_unambiguous(
    tmp_path: Path,
) -> None:
    """Astra R2 P1-5: 20 ms vs 30 ms without direction must quarantine, never default-maximize 30 ms."""
    ledger = ExperimentLedger(tmp_path / "r2-p1-5-direction.sqlite3")

    # 1. No campaign metadata -> missing direction quarantined cleanly!
    j_none = SearchJournal(ledger, "camp-no-dir")
    for nid, val in (("tpot-20ms", 20.0), ("tpot-30ms", 30.0)):
        j_none.add_node(
            node_id=nid,
            island="decode-isl",
            layer="framework",
            hypothesis=f"TPOT {val} ms without direction",
            status="supported",
            metric_value=val,
            metric_name="tpot_p50",
            metric_unit="ms",
            workload_tag="c384",
            evidence_scope="full_target_serving",
        )
    f_none = j_none.frontier()
    isl_none = f_none.islands[0]
    assert isl_none.best_metric is None
    assert isl_none.best_node_id is None
    assert isl_none.metric_direction is None
    assert isl_none.comparable_groups_count == 0
    assert "untyped_direction" in isl_none.mixed_metric_units

    # 2. Campaign initialized with default maximize + no unit (unspecified) MUST NOT default-maximize ms!
    ledger.init_campaign("camp-unspec-unit", metric_name="throughput_tok_s", direction="maximize")
    j_unspec = SearchJournal(ledger, "camp-unspec-unit")
    for nid, val in (("tpot-20ms", 20.0), ("tpot-30ms", 30.0)):
        j_unspec.add_node(
            node_id=nid,
            island="decode-isl",
            layer="framework",
            hypothesis=f"TPOT {val} ms with unspecified campaign unit",
            status="supported",
            metric_value=val,
            metric_unit="ms",
            workload_tag="c384",
            evidence_scope="full_target_serving",
        )
    f_unspec = j_unspec.frontier()
    isl_unspec = f_unspec.islands[0]
    assert isl_unspec.best_metric is None
    assert isl_unspec.best_node_id is None
    assert "untyped_direction" in isl_unspec.mixed_metric_units

    # 3. Campaign with matching explicit unit="ms" + direction="minimize" unambiguously inherits minimize!
    ledger.init_campaign(
        "camp-ms-min", metric_name="tpot_p50", unit="ms", direction="minimize",
    )
    j_min = SearchJournal(ledger, "camp-ms-min")
    for nid, val in (("tpot-20ms", 20.0), ("tpot-30ms", 30.0)):
        j_min.add_node(
            node_id=nid,
            island="decode-isl",
            layer="framework",
            hypothesis=f"TPOT {val} ms inheriting campaign minimize",
            status="supported",
            metric_value=val,
            metric_name="tpot_p50",
            metric_unit="ms",
            workload_tag="c384",
            evidence_scope="full_target_serving",
        )
    f_min = j_min.frontier()
    isl_min = f_min.islands[0]
    assert isl_min.best_metric == pytest.approx(20.0)
    assert isl_min.best_node_id == "tpot-20ms"
    assert isl_min.metric_direction == "minimize"
    assert isl_min.mixed_metric_units == ()


def test_r2_p1_6_stale_critic_submission_rejected_via_expected_journal_rev(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Astra R2 P1-6: Critic reading frontier at rev 3 cannot certify unseen node mutation at rev 4."""
    db = tmp_path / "r2-p1-6-cas.sqlite3"
    ledger = ExperimentLedger(db)
    camp = "camp-r2-cas"
    journal = SearchJournal(ledger, camp)

    cas_layers: tuple[tuple[str, JournalLayer], ...] = (
        ("fw-1", "framework"),
        ("k-1", "kernel"),
        ("ll-1", "lower_layer"),
    )
    for nid, layer in cas_layers:
        journal.add_node(
            node_id=nid,
            island=f"isl-{layer}",
            layer=layer,
            hypothesis=f"Measured {layer}",
            status="supported",
            metric_value=24.0,
            metric_name="tpot_p50",
            metric_unit="ms",
            metric_direction="minimize",
            evidence_scope="full_target_serving",
        )

    # 1. Critic reads frontier snapshot at revision 3.
    f_rev3 = journal.frontier()
    assert f_rev3.snapshot_journal_rev == 3

    # 2. Another worker mutates a supported measurement at revision 4.
    n_rev4 = journal.update_node(node_id="k-1", metric_value=45.0, note="concurrent regression")
    assert n_rev4.updated_rev == 4

    # 3. Stale critic submission referencing expected_journal_rev=3 MUST be rejected (API & CLI)!
    with pytest.raises(ValueError, match="stale_critic_revision: expected 3, current 4"):
        journal.record_critic(
            verdict="stop_converged",
            achieved_ceiling_ratio=0.75,
            summary="Stale review from rev 3",
            expected_journal_rev=3,
        )
    rc_stale, stale_doc = _run_json(capsys, [
        "journal", "critic", "--ledger", str(db), "--campaign", camp,
        "--verdict", "stop_converged", "--achieved-ceiling-ratio", "0.75",
        "--expected-journal-rev", "3",
        "--summary", "Stale CLI review from rev 3",
    ])
    assert rc_stale == int(ExitCode.USAGE_ERROR)
    assert stale_doc["is_error"] is True
    assert "stale_critic_revision: expected 3, current 4" in str(stale_doc["message"])

    # No critic review was written!
    f_after_reject = journal.frontier()
    assert f_after_reject.snapshot_journal_rev == 4
    assert f_after_reject.latest_critic is None

    # 4. Fresh critic reading snapshot_journal_rev=4 succeeds and stamps reviewed_journal_rev=4!
    rc_ok, c_doc = _run_json(capsys, [
        "journal", "critic", "--ledger", str(db), "--campaign", camp,
        "--verdict", "stop_converged", "--achieved-ceiling-ratio", "0.75",
        "--expected-journal-rev", "4",
        "--summary", "Fresh review audited at rev 4",
    ])
    assert rc_ok == 0
    assert c_doc["payload"]["reviewed_journal_rev"] == 4  # type: ignore[index]

    f_fresh = journal.frontier()
    assert f_fresh.snapshot_journal_rev == 4
    assert f_fresh.ready_to_stop is True
    assert f_fresh.stop_blockers == ()

    # 5. Any subsequent node write advances to rev 5 > 4 -> triggers critic_review_stale!
    n_rev5 = journal.update_node(node_id="ll-1", note="later edit")
    assert n_rev5.updated_rev == 5
    f_stale = journal.frontier()
    assert f_stale.snapshot_journal_rev == 5
    assert f_stale.ready_to_stop is False
    assert "critic_review_stale" in f_stale.stop_blockers


def test_r2_new_p1_legacy_4df562250_contradictory_row_readable_quarantined_and_repairable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Astra R2 NEW P1: Pre-existing 4df562250 compile_only+goal_converged rows stay readable & repairable."""
    db = tmp_path / "legacy-4df562250.sqlite3"
    camp = "camp-4df562250"

    # Bootstrap ExperimentLedger user_version, then construct exact 4df562250 journal tables
    # (WITHOUT the new compile_only CHECK constraint and WITHOUT explicit-target columns).
    ledger = ExperimentLedger(db)
    journal = SearchJournal(ledger, camp)
    journal.add_node(
        node_id="seed", island="tmp", layer="framework", hypothesis="Bootstrap",
    )
    conn = sqlite3.connect(str(db))
    conn.execute("DROP TABLE search_journal_meta")
    conn.execute("DROP TABLE search_journal_nodes")
    conn.execute("DROP TABLE search_journal_critics")
    conn.execute(
        """
        CREATE TABLE search_journal_meta (
            campaign_id          TEXT PRIMARY KEY,
            journal_rev          INTEGER NOT NULL DEFAULT 0,
            goal_mode            TEXT,
            ceiling_target_ratio REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE search_journal_nodes (
            campaign_id               TEXT NOT NULL,
            node_id                   TEXT NOT NULL,
            island                    TEXT NOT NULL,
            layer                     TEXT NOT NULL,
            hypothesis                TEXT NOT NULL,
            status                    TEXT NOT NULL,
            parent_node_id            TEXT,
            premises_json             TEXT NOT NULL DEFAULT '[]',
            invalidated_premises_json TEXT NOT NULL DEFAULT '[]',
            metric_value              REAL,
            prune_reason              TEXT,
            note                      TEXT NOT NULL DEFAULT '',
            created_at_utc            TEXT NOT NULL,
            updated_at_utc            TEXT NOT NULL,
            metric_name               TEXT,
            metric_unit               TEXT,
            metric_direction          TEXT,
            workload_tag              TEXT,
            evidence_scope            TEXT,
            promotion_stage           TEXT,
            owner_role                TEXT,
            evidence_run_id           TEXT,
            updated_rev               INTEGER,
            PRIMARY KEY (campaign_id, node_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE search_journal_critics (
            campaign_id               TEXT NOT NULL,
            review_id                 TEXT NOT NULL,
            verdict                   TEXT NOT NULL,
            summary                   TEXT NOT NULL,
            gaps_json                 TEXT NOT NULL DEFAULT '[]',
            created_at_utc            TEXT NOT NULL,
            achieved_ceiling_ratio    REAL,
            profile_wave              INTEGER,
            goal_mode                 TEXT NOT NULL DEFAULT 'ceiling_ratio',
            reviewed_journal_rev      INTEGER,
            interrupted_node_ids_json TEXT,
            ceiling_target_ratio      REAL,
            PRIMARY KEY (campaign_id, review_id)
        )
        """
    )
    conn.execute(
        "INSERT INTO search_journal_meta VALUES (?, ?, ?, ?)",
        (camp, 3, "ceiling_ratio", 0.65),
    )
    conn.executemany(
        "INSERT INTO search_journal_nodes VALUES (" + ",".join(["?"] * 23) + ")",
        [
            (
                camp, "fw-ok", "isl-fw", "framework", "Valid serving node", "supported",
                None, "[]", "[]", 24.0, None, "",
                "2026-12-17T01:00:00.000000Z", "2026-12-17T01:00:00.000000Z",
                "tpot_p50", "ms", "minimize", "c384", "full_target_serving", "scale_up_justified",
                "fast_track", "run-fw", 1,
            ),
            (
                camp, "ll-ok", "isl-ll", "lower_layer", "Valid lower layer node", "supported",
                None, "[]", "[]", 23.5, None, "",
                "2026-12-17T01:01:00.000000Z", "2026-12-17T01:01:00.000000Z",
                "tpot_p50", "ms", "minimize", "c384", "full_target_serving", "candidate_stackable",
                "fast_track", "run-ll", 2,
            ),
            (
                camp, "legacy-bad", "isl-kern", "kernel", "Pre-fix compile_only + goal_converged",
                "supported", None, "[]", "[]", 99.0, None, "",
                "2026-12-17T01:02:00.000000Z", "2026-12-17T01:02:00.000000Z",
                "op_speedup", "x", "maximize", "gate1", "compile_only", "goal_converged",
                "core_codesign", "run-compile", 3,
            ),
            (
                camp, "legacy-pruned-bad", "isl-kern", "kernel", "Pre-fix pruned compile_only",
                "pruned", None, '["CANN 8.0 missing op"]', "[]", None, "old compiler", "",
                "2026-12-17T01:02:30.000000Z", "2026-12-17T01:02:30.000000Z",
                None, None, None, None, "compile_only", "candidate_stackable",
                "fast_track", None, 3,
            ),
        ],
    )
    conn.execute(
        "INSERT INTO search_journal_critics VALUES (" + ",".join(["?"] * 12) + ")",
        (
            camp, "critic-4df", "stop_converged", "Pre-fix critic sign-off", "[]",
            "2026-12-17T01:05:00.000000Z", 0.72, 1, "ceiling_ratio", 3, None, 0.65,
        ),
    )
    conn.commit()
    conn.close()

    # 1. list_nodes() succeeds (API & CLI) and exposes quarantined_promotion_stage without crashing!
    listed = journal.list_nodes()
    bad_node = next(n for n in listed if n.node_id == "legacy-bad")
    assert bad_node.evidence_scope == "compile_only"
    assert bad_node.promotion_stage is None
    assert bad_node.quarantined_promotion_stage == "goal_converged"

    rc_list, list_doc = _run_json(capsys, ["journal", "list", "--ledger", str(db), "--campaign", camp])
    assert rc_list == 0
    assert len(list_doc["payload"]["nodes"]) == 4  # type: ignore[index]

    # 2. frontier() succeeds, quarantines both rows from coverage/promotion/closure, and flags blocker!
    f_quar = journal.frontier()
    assert f_quar.ready_to_stop is False
    assert f_quar.quarantined_node_ids == ("legacy-bad", "legacy-pruned-bad")
    assert (
        "legacy_contradictory_promotion_nodes:legacy-bad,legacy-pruned-bad"
        in f_quar.stop_blockers
    )
    assert f_quar.untouched_layers == ("kernel",)
    assert f_quar.open_core_codesign_node_ids == ("legacy-bad",)
    kern_isl = next(i for i in f_quar.islands if i.island == "isl-kern")
    assert kern_isl.best_metric is None
    assert kern_isl.highest_promotion_stage is None

    # Human text renderers work cleanly on quarantined legacy rows.
    assert exp_run(["journal", "frontier", "--ledger", str(db), "--campaign", camp]) == 0
    assert "quarantined_nodes: legacy-bad, legacy-pruned-bad" in capsys.readouterr().out
    assert exp_run(["journal", "list", "--ledger", str(db), "--campaign", camp]) == 0
    assert "quarantined_stage=goal_converged" in capsys.readouterr().out

    # 3. invalidate_premise() on a quarantined pruned row does not crash!
    inv = journal.invalidate_premise(premise_query="CANN 8.0", reason="Upgraded CANN")
    assert len(inv.reopened_nodes) == 1
    assert inv.reopened_nodes[0].node_id == "legacy-pruned-bad"
    assert inv.reopened_nodes[0].quarantined_promotion_stage == "candidate_stackable"

    # 4. Non-repair note edit preserves quarantine; re-asserting invalid combination still fails!
    triaged = journal.update_node(node_id="legacy-bad", note="scheduled for repair")
    assert triaged.promotion_stage is None
    assert triaged.quarantined_promotion_stage == "goal_converged"
    with pytest.raises(ValueError, match="compile_only"):
        journal.update_node(node_id="legacy-bad", promotion_stage="goal_converged")

    # 5. Transactional repair works cleanly via promotion_stage="none" OR fresh serving measurement!
    repaired_pruned = journal.update_node(
        node_id="legacy-pruned-bad",
        status="pruned",
        promotion_stage="none",
    )
    assert repaired_pruned.promotion_stage == "none"
    assert repaired_pruned.quarantined_promotion_stage is None

    repaired_core = journal.update_node(
        node_id="legacy-bad",
        status="supported",
        evidence_scope="full_target_serving",
        metric_value=21.2,
        metric_name="tpot_p50",
        metric_unit="ms",
        metric_direction="minimize",
        workload_tag="c384",
        promotion_stage="goal_converged",
        evidence_run_id="run-repaired-212",
    )
    assert repaired_core.evidence_scope == "full_target_serving"
    assert repaired_core.promotion_stage == "goal_converged"
    assert repaired_core.quarantined_promotion_stage is None

    # Fresh critic after repair migrates 4-col meta & 12-col critics tables and closes cleanly!
    f_pre_critic = journal.frontier()
    assert f_pre_critic.quarantined_node_ids == ()
    assert not any(
        b.startswith("legacy_contradictory_promotion_nodes:") for b in f_pre_critic.stop_blockers
    )
    journal.record_critic(
        verdict="stop_converged",
        achieved_ceiling_ratio=0.76,
        expected_journal_rev=f_pre_critic.snapshot_journal_rev,
        summary="Legacy contradictory rows repaired and verified on target serving.",
    )
    f_clean = journal.frontier()
    assert f_clean.ready_to_stop is True
    assert f_clean.stop_blockers == ()
    assert f_clean.quarantined_node_ids == ()
