# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive tests for `mindie_agent.exp` ledger, evaluator, AB/BA gates, HAR-33, and CLI.

Covers all AC-13 invariants:
1. Pre-submission deduplication prevents redundant NPU burn (0 card-seconds wasted).
2. COOE-05 linked-worktree source fingerprinting & COOE-06 strict non-zero `.so` SHA + env redaction.
3. SRS-EXP-F04 anti-unmeasured-speedup-multiplication guard (`UnmeasuredCompositeSpeedupError`) + SQLite CHECK.
4. HAR-33 `<5 ms` model-free stagnation detector separating infra faults from >=3 distinct refuted hashes.
5. SRS-EXP-F06 `sim-screen-result/1` import preserving `pending` infra errors (never falsely rejected).
6. 4-stage AB/BA (ABBA) statistical gate, budget gate, atomic `PROGRESS.md` Receipt Honesty & JSONL export.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.cli.main import main as top_cli_main
from mindie_agent.core.api import PreconditionError, SqlitePolicy, open_database
from mindie_agent.exp.api import (
    ExperimentBudget,
    ExperimentFingerprint,
    LoadedNativeLib,
    TrialMeasurement,
)
from mindie_agent.exp.evaluator import (
    UnmeasuredCompositeSpeedupError,
    assert_no_unmeasured_speedup_multiplication,
    assess_stagnation,
    evaluate_ab_gate,
    evaluate_budget_gate,
    flagged,
    guard_regression,
    parse_compare_trials,
    parse_pr_ab_trials,
    walk,
)
from mindie_agent.exp.ledger import (
    ExperimentLedger,
    build_experiment_fingerprint,
    canonical_conditions_json,
    parse_loaded_so_spec,
    sanitize_runtime_env,
)
from mindie_agent.integrations.api import SimScreenEntry, SimScreenResult


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _head(tag: str) -> str:
    return hashlib.sha1(tag.encode("utf-8")).hexdigest()


def _fp(
    tag: str,
    *,
    config_key: str = "tp=8,ep=8",
    loaded_libs: tuple[LoadedNativeLib, ...] = (),
    dirty: bool = False,
) -> ExperimentFingerprint:
    return ExperimentFingerprint(
        source_digest=f"sha256:{_sha(tag)}",
        git_head=_head(tag),
        dirty=dirty,
        config_key=config_key,
        loaded_so_sha256=loaded_libs,
    )


def _ab_ba_trials(
    b1: float = 100.0,
    c1: float = 112.0,
    b2: float = 100.0,
    c2: float = 110.0,
    *,
    card_seconds: float = 30.0,
    ev_tag: str = "ev",
) -> tuple[TrialMeasurement, ...]:
    return (
        TrialMeasurement(
            round_index=1,
            order="AB",
            baseline_metric=b1,
            candidate_metric=c1,
            evidence_sha256=_sha(f"{ev_tag}-1"),
            card_seconds=card_seconds,
        ),
        TrialMeasurement(
            round_index=2,
            order="BA",
            baseline_metric=b2,
            candidate_metric=c2,
            evidence_sha256=_sha(f"{ev_tag}-2"),
            card_seconds=card_seconds,
        ),
    )


@pytest.mark.tier1
def test_status_excludes_superseded_refutation_and_keeps_spent_budget(tmp_path: Path) -> None:
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("campaign", direction="maximize", max_runs=10)
    for index in range(3):
        ledger.record_experiment(
            "campaign",
            exp_id=f"exp-{index}",
            hypothesis="Improve throughput",
            fingerprint=_fp(f"source-{index}"),
            trials=_ab_ba_trials(c1=90, c2=90, ev_tag=f"run-{index}"),
            card_seconds=30,
        )

    assert ledger.get_campaign_status("campaign").stagnation.status == "stalled"
    rerun = _fp("source-2")
    ledger.record_experiment(
        "campaign",
        exp_id="retry",
        hypothesis="Repeat last run",
        fingerprint=rerun,
        run_status="compile_failed",
        card_seconds=5,
        supersedes_exp_id="exp-2",
    )

    status = ledger.get_campaign_status("campaign")
    gate = ledger.check_presubmit_gate(
        "campaign", source_digest=rerun.source_digest, config_key=rerun.config_key
    )
    assert gate.decision == "submit"
    assert not status.stagnation.algorithmic_stagnation
    assert status.stagnation.stalled_count == 2
    assert status.budget.spent_runs == 4
    assert status.budget.spent_card_seconds == 95


@pytest.mark.tier1
def test_ac13_1_dedup_presubmit_gate_blocks_redundant_burn(tmp_path: Path) -> None:
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("camp-dedup", goal="Speed up decode", max_runs=10)

    fp = _fp("src-v1", config_key="bs=32")
    gate_before = ledger.check_presubmit_gate(
        "camp-dedup",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        conditions={"sku": "910B"},
    )
    assert gate_before.decision == "submit"

    # Infra failure does NOT lock out retries of the same source
    ledger.record_experiment(
        "camp-dedup",
        exp_id="exp-infra",
        hypothesis="First try hits SSH timeout",
        fingerprint=fp,
        run_status="infra_failed",
        conditions={"sku": "910B"},
    )
    gate_after_infra = ledger.check_presubmit_gate(
        "camp-dedup",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        conditions={"sku": "910B"},
    )
    assert gate_after_infra.decision == "submit"

    # Once settled (supported / refuted / speedup_within_noise), duplicate is blocked
    receipt = ledger.record_experiment(
        "camp-dedup",
        exp_id="exp-1",
        hypothesis="Real AB/BA measurement",
        fingerprint=fp,
        trials=_ab_ba_trials(100.0, 112.0, 100.0, 110.0),
        conditions={"sku": "910B"},
    )
    assert receipt.record.gate_verdict.verdict == "supported"

    gate_dup = ledger.check_presubmit_gate(
        "camp-dedup",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        conditions={"sku": "910B"},
    )
    assert gate_dup.decision == "duplicate"
    assert gate_dup.prior_exp_id == "exp-1"
    assert gate_dup.prior_verdict == "supported"

    # Different scope/conditions is NOT treated as duplicate
    gate_other_scope = ledger.check_presubmit_gate(
        "camp-dedup",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        conditions={"sku": "910C"},
    )
    assert gate_other_scope.decision == "submit"


@pytest.mark.tier1
def test_ac13_2_cooe05_cooe06_fingerprint_and_zero_so_sha_rejection(
    tmp_path: Path, git_repo: tuple[Path, str],
) -> None:
    repo, head = git_repo
    fake_so = tmp_path / "libcustom_ops.so"
    fake_so.write_bytes(b"\x7fELF-ascend-kernel-binary-v1")

    # COOE-05 clean git repo + real .so + whitelisted env redaction
    env = {
        "ASCEND_RT_VISIBLE_DEVICES": "0,1",
        "MINDIE_TOKEN": "ghp_" + "1234567890abcdefghijklmnopqrstuvwxyz",
        "UNRELATED_SECRET": "must-not-be-collected",
    }
    fp_clean = build_experiment_fingerprint(
        repo,
        config_key="dflash2",
        native_libs=(fake_so,),
        env=env,
    )
    assert fp_clean.git_head == head
    assert fp_clean.dirty is False
    assert len(fp_clean.loaded_so_sha256) == 1
    assert fp_clean.loaded_so_sha256[0].sha256 == hashlib.sha256(fake_so.read_bytes()).hexdigest()

    env_map = dict(fp_clean.redacted_env)
    assert env_map["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert "UNRELATED_SECRET" not in env_map
    assert env["MINDIE_TOKEN"] not in env_map["MINDIE_TOKEN"]

    # Ledger files inside repo are ignored for source_digest stability
    (repo / "PROGRESS.md").write_text("# scratch\n", encoding="utf-8")
    (repo / "exp-ledger.sqlite3").write_bytes(b"sqlite")
    fp_with_ledger_files = build_experiment_fingerprint(
        repo, config_key="dflash2", native_libs=(fake_so,), env=env
    )
    assert fp_with_ledger_files.source_digest == fp_clean.source_digest
    assert fp_with_ledger_files.dirty is False

    # Dirty change & untracked file alter source_digest deterministically
    (repo / "kernel.py").write_text("def run():\n    return 2\n", encoding="utf-8")
    (repo / "extra_patch.py").write_text("X = 42\n", encoding="utf-8")
    fp_dirty = build_experiment_fingerprint(
        repo, config_key="dflash2", native_libs=(fake_so,), env=env
    )
    assert fp_dirty.dirty is True
    assert fp_dirty.untracked_files == 1
    assert fp_dirty.source_digest != fp_clean.source_digest

    # Non-git directory MUST fail honestly without fabricating zero SHA
    non_git = tmp_path / "not-a-repo"
    non_git.mkdir()
    with pytest.raises(PreconditionError):
        build_experiment_fingerprint(non_git, config_key="x")

    # Unreadable native lib MUST fail honestly
    with pytest.raises(ValueError, match="Native library hashing failed"):
        build_experiment_fingerprint(
            repo, config_key="x", native_libs=(tmp_path / "missing.so",)
        )

    # All-zero .so SHA rejected by DTO, parser, AND SQLite CHECK constraint
    with pytest.raises(ValueError, match="all-zero"):
        LoadedNativeLib(path="/usr/lib/libbad.so", sha256="0" * 64)
    with pytest.raises(ValueError, match="all-zero"):
        parse_loaded_so_spec(f"/usr/lib/libbad.so:{'0' * 64}")

    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("camp-so")
    ledger.record_experiment(
        "camp-so",
        exp_id="exp-so",
        hypothesis="Valid native lib",
        fingerprint=fp_clean,
        trials=_ab_ba_trials(),
    )
    conn = open_database(tmp_path / "exp-ledger.sqlite3", policy=SqlitePolicy(create=False))
    assert conn and conn.execute("PRAGMA user_version").fetchone() == (2,)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO loaded_native_libs (campaign_id, exp_id, lib_path, sha256) "
                "VALUES (?, ?, ?, ?)",
                ("camp-so", "exp-so", "/bad.so", "0" * 64),
            )
    finally:
        conn.close()


@pytest.mark.tier1
def test_ac13_3_no_unmeasured_composite_speedup_multiplication(tmp_path: Path) -> None:
    # Direct unit test of ~25L guard
    with pytest.raises(UnmeasuredCompositeSpeedupError, match="Multiplying"):
        assert_no_unmeasured_speedup_multiplication(
            parent_exp_ids=("exp-a", "exp-b"),
            is_stacked_patch=True,
            claimed_speedup_ratio=1.25,
            joint_measurement_digest=None,
            parent_measurement_digests=frozenset(),
            paired_rounds=0,
            estimated_by_product=True,
        )

    with pytest.raises(UnmeasuredCompositeSpeedupError, match="fresh joint"):
        assert_no_unmeasured_speedup_multiplication(
            parent_exp_ids=("exp-a", "exp-b"),
            is_stacked_patch=False,
            claimed_speedup_ratio=1.20,
            joint_measurement_digest=None,
            parent_measurement_digests=frozenset(),
            paired_rounds=2,
        )

    # Ledger-level enforcement with parent digest reuse detection
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("camp-comp")

    rec_a = ledger.record_experiment(
        "camp-comp",
        exp_id="exp-a",
        hypothesis="Opt A",
        fingerprint=_fp("opt-a"),
        trials=_ab_ba_trials(100.0, 110.0, 100.0, 110.0, ev_tag="pa"),
    ).record
    rec_b = ledger.record_experiment(
        "camp-comp",
        exp_id="exp-b",
        hypothesis="Opt B",
        fingerprint=_fp("opt-b"),
        trials=_ab_ba_trials(100.0, 112.0, 100.0, 112.0, ev_tag="pb"),
    ).record
    assert (rec_a.joint_measurement_digest or "").startswith("sha256:")
    assert len(rec_a.joint_measurement_digest or "") == 71
    assert (rec_b.joint_measurement_digest or "").startswith("sha256:")
    assert len(rec_b.joint_measurement_digest or "") == 71
    assert rec_a.joint_measurement_digest != rec_b.joint_measurement_digest

    # 1. Product estimation rejected
    with pytest.raises(UnmeasuredCompositeSpeedupError):
        ledger.record_experiment(
            "camp-comp",
            exp_id="exp-ab-product",
            hypothesis="Multiply A*B without running silicon",
            fingerprint=_fp("opt-ab"),
            parent_exp_ids=("exp-a", "exp-b"),
            estimated_by_product=True,
            claimed_speedup_ratio=1.232,
        )

    # 2. Reusing parent A's measurement digest rejected
    with pytest.raises(UnmeasuredCompositeSpeedupError, match="reuses a parent"):
        ledger.record_experiment(
            "camp-comp",
            exp_id="exp-ab-reused",
            hypothesis="Reuse parent digest",
            fingerprint=_fp("opt-ab"),
            parent_exp_ids=("exp-a", "exp-b"),
            trials=_ab_ba_trials(100.0, 120.0, 100.0, 121.0, ev_tag="pab-fake"),
            joint_measurement_digest=rec_a.joint_measurement_digest,
        )

    # 3. Fresh joint AB/BA measurement with fresh digest succeeds
    fresh_digest = f"sha256:{_sha('fresh-joint-ab')}"
    rec_ab = ledger.record_experiment(
        "camp-comp",
        exp_id="exp-ab-fresh",
        hypothesis="Fresh joint AB/BA measurement",
        fingerprint=_fp("opt-ab"),
        parent_exp_ids=("exp-a", "exp-b"),
        trials=_ab_ba_trials(100.0, 120.0, 100.0, 122.0, ev_tag="pab-fresh"),
        joint_measurement_digest=fresh_digest,
        ablation_retained=True,
    ).record
    assert rec_ab.gate_verdict.verdict == "supported"
    assert rec_ab.gate_verdict.joint_measurement_verified is True
    assert rec_ab.gate_verdict.distill_ready is True

    # 4. SQLite CHECK rejects supported row with NULL joint_measurement_digest
    conn = open_database(tmp_path / "exp-ledger.sqlite3", policy=SqlitePolicy(create=False))
    assert conn and conn.execute("PRAGMA user_version").fetchone() == (2,)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO experiments (
                    campaign_id, exp_id, hypothesis, source_digest, git_head, git_dirty,
                    config_key, conditions_json, redacted_env_json, parent_exp_ids_json,
                    joint_measurement_digest, run_status, run_ids_json, verdict, outcome,
                    gate_reached, speedup_ratio, card_seconds, gate_detail_json, created_at_utc
                ) VALUES (
                    'camp-comp', 'exp-bad-sql', 'bypass', ?, ?, 0,
                    'k', '{}', '{}', '[]',
                    NULL, 'completed', '[]', 'supported', 'verified',
                    4, 1.15, 0.0, '{}', '2026-11-29T00:00:00Z'
                )
                """,
                (f"sha256:{_sha('sql-bad')}", _head("sql-bad")),
            )
    finally:
        conn.close()


@pytest.mark.tier0
def test_ac13_4_har33_stagnation_detector_fault_separation_and_latency() -> None:
    # 1. Infra faults (SSH / OOM / thermal / compile) NEVER increment algorithmic stagnation
    infra_records = [
        {
            "exp_id": "e1",
            "source_digest": f"sha256:{_sha('i1')}",
            "run_status": "infra_failed",
            "verdict": "inconclusive",
            "outcome": "ssh_error",
        },
        {
            "exp_id": "e2",
            "source_digest": f"sha256:{_sha('i2')}",
            "run_status": "timeout",
            "verdict": "inconclusive",
            "outcome": "oom_collision",
        },
        {
            "exp_id": "e3",
            "source_digest": f"sha256:{_sha('i3')}",
            "run_status": "compile_failed",
            "verdict": "inconclusive",
            "outcome": "compile_failed",
        },
    ]
    v_infra = assess_stagnation(infra_records)
    assert v_infra.algorithmic_stagnation is False
    assert v_infra.stalled_count == 0
    assert v_infra.infra_failure_count == 3
    assert v_infra.status == "repair_execution_conditions"
    assert v_infra.recommended_action == "repair_environment"

    # 2. Same source_digest retried 3 times folds to 1 distinct hash -> NOT stalled
    same_hash = f"sha256:{_sha('same-src')}"
    same_retries = [
        {
            "exp_id": f"r{i}",
            "source_digest": same_hash,
            "run_status": "completed",
            "verdict": "refuted",
            "outcome": "speedup_below_target",
        }
        for i in range(3)
    ]
    v_same = assess_stagnation(same_retries)
    assert v_same.algorithmic_stagnation is False
    assert v_same.stalled_count == 1
    assert len(v_same.distinct_refuted_hashes) == 1
    assert v_same.status == "monitoring"

    # 3. 3 consecutive DISTINCT refuted/noise hashes (even with an infra fault in between) -> stalled
    distinct_refuted = [
        {
            "exp_id": "d1",
            "source_digest": f"sha256:{_sha('h1')}",
            "run_status": "completed",
            "verdict": "refuted",
            "outcome": "speedup_below_target",
        },
        {
            "exp_id": "d-infra",
            "source_digest": f"sha256:{_sha('h-infra')}",
            "run_status": "infra_failed",
            "verdict": "inconclusive",
            "outcome": "ssh_error",
        },
        {
            "exp_id": "d2",
            "source_digest": f"sha256:{_sha('h2')}",
            "run_status": "completed",
            "verdict": "inconclusive",
            "outcome": "speedup_within_noise",
        },
        {
            "exp_id": "d3",
            "source_digest": f"sha256:{_sha('h3')}",
            "run_status": "completed",
            "verdict": "refuted",
            "outcome": "oracle_failed",
        },
    ]
    v_stalled = assess_stagnation(distinct_refuted, consecutive_limit=3)
    assert v_stalled.algorithmic_stagnation is True
    assert v_stalled.promotion_ready is True
    assert v_stalled.status == "stalled"
    assert v_stalled.stalled_count == 3
    assert v_stalled.infra_failure_count == 1
    assert len(v_stalled.distinct_refuted_hashes) == 3
    assert v_stalled.recommended_action == "pivot_optimization_direction"

    # 4. Effective progress (supported / new_observation / divergent_layer_identified) resets streak
    with_progress = [
        *distinct_refuted[:3],
        {
            "exp_id": "d-obs",
            "source_digest": f"sha256:{_sha('h-obs')}",
            "run_status": "completed",
            "verdict": "refuted",
            "outcome": "speedup_below_target",
            "divergent_layer_identified": True,
        },
    ]
    v_prog = assess_stagnation(with_progress)
    assert v_prog.algorithmic_stagnation is False
    assert v_prog.stalled_count == 0
    assert v_prog.status == "progressing"

    # 5. Latency budget: <5 ms on 200 records
    bulk = [
        {
            "exp_id": f"e{i}",
            "source_digest": f"sha256:{_sha(f'bulk-{i}')}",
            "run_status": "completed",
            "verdict": "supported" if i % 4 == 0 else "refuted",
            "outcome": "verified" if i % 4 == 0 else "speedup_below_target",
        }
        for i in range(200)
    ]
    t0 = time.perf_counter()
    _ = assess_stagnation(bulk)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 5.0, f"assess_stagnation took {elapsed_ms:.2f}ms (budget <5ms)"


@pytest.mark.tier1
def test_ac13_5_sim_screen_import_preserves_pending_and_blocks_false_rejection(
    tmp_path: Path,
) -> None:
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3")
    ledger.init_campaign("camp-screen")

    screen_payload = {
        "schema_version": "sim-screen-result/1",
        "metric_name": "throughput_tok_s",
        "direction": "maximize",
        "baseline_metric": 100.0,
        "execution_backend": "c11",
        "candidates": [
            {
                "candidate_id": "cand-good",
                "config_key": "tp=8,good",
                "status": "pass",
                "hbm_feasible": True,
                "predicted_metric": 125.0,
            },
            {
                "candidate_id": "cand-oom",
                "config_key": "tp=1,oom",
                "status": "screened_out",
                "hbm_feasible": False,
                "predicted_metric": None,
                "reject_reason": "HBM 96 GiB > 64 GiB",
                "infra_error_reason": None,
            },
            {
                "candidate_id": "cand-infra-pending",
                "config_key": "tp=4,pending",
                "status": "pending",
                "hbm_feasible": None,
                "predicted_metric": None,
                "infra_error_reason": "SSH timeout connecting to remote sim host",
            },
        ],
    }

    summary = ledger.import_screen_result("camp-screen", screen_payload)
    assert summary.imported_total == 3
    assert summary.queued_count == 1
    assert summary.screened_out_count == 1
    assert summary.pending_preserved_count == 1

    # Pending infra error candidate is NEVER rejected by pre-submit gate
    dec_pending = ledger.check_presubmit_gate(
        "camp-screen",
        source_digest=f"sha256:{_sha('p1')}",
        config_key="tp=4,pending",
        candidate_id="cand-infra-pending",
    )
    assert dec_pending.decision == "submit"
    assert "pending" in dec_pending.reason.lower()

    # Mechanistically screened_out candidate IS blocked unless force_override_screened_out=True
    dec_oom = ledger.check_presubmit_gate(
        "camp-screen",
        source_digest=f"sha256:{_sha('o1')}",
        config_key="tp=1,oom",
        candidate_id="cand-oom",
    )
    assert dec_oom.decision == "screened_out"
    dec_override = ledger.check_presubmit_gate(
        "camp-screen",
        source_digest=f"sha256:{_sha('o1')}",
        config_key="tp=1,oom",
        candidate_id="cand-oom",
        force_override_screened_out=True,
    )
    assert dec_override.decision == "submit"

    # Anti-false-rejection: screened_out + infra_error_reason rejected at BOTH Python & SQLite
    bad_payload = {
        "schema_version": "sim-screen-result/1",
        "candidates": [
            {
                "candidate_id": "cand-illegal",
                "status": "screened_out",
                "hbm_feasible": None,
                "predicted_metric": None,
                "infra_error_reason": "CapabilityGap: unknown op",
            }
        ],
    }
    with pytest.raises(ValueError, match="pending"):
        ledger.import_screen_result("camp-screen", bad_payload)

    conn = open_database(tmp_path / "exp-ledger.sqlite3", policy=SqlitePolicy(create=False))
    assert conn and conn.execute("PRAGMA user_version").fetchone() == (2,)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO screen_candidates (
                    campaign_id, candidate_id, config_key, screen_state,
                    infra_error_reason, updated_at_utc
                ) VALUES ('camp-screen', 'sql-bad', 'k', 'screened_out', 'ssh err', '2026-11-29T00:00:00Z')
                """
            )
    finally:
        conn.close()

    # Typed SimScreenResult dataclass input also works cleanly
    typed_res = SimScreenResult(
        candidates=(
            SimScreenEntry(
                candidate_id="cand-typed",
                status="pass",
                hbm_feasible=True,
                predicted_metric=130.0,
            ),
        )
    )
    summary2 = ledger.import_screen_result("camp-screen", typed_res)
    assert summary2.queued_count == 1


@pytest.mark.tier0
def test_four_stage_ab_ba_gate_and_evidence_helpers() -> None:
    # Gate 1: compile failure & oracle/generalization failure
    g1_comp = evaluate_ab_gate((), compile_ok=False)
    assert g1_comp.verdict == "inconclusive" and g1_comp.gate_reached == 1

    g1_oracle = evaluate_ab_gate(_ab_ba_trials(), oracle_passed=False)
    assert g1_oracle.verdict == "refuted" and g1_oracle.outcome == "oracle_failed"

    g1_gen = evaluate_ab_gate(_ab_ba_trials(), generalization_ok=False)
    assert g1_gen.verdict == "refuted" and "hidden_input_generalization_failed" in g1_gen.problems

    # Gate 2: identical source_digest, thermal throttling, unbalanced AB/AB
    d = f"sha256:{_sha('same')}"
    g2_same = evaluate_ab_gate(_ab_ba_trials(), source_digest=d, baseline_source_digest=d)
    assert g2_same.verdict == "inconclusive" and g2_same.gate_reached == 2

    throttled = (
        TrialMeasurement(1, "AB", 100.0, 120.0, thermal_throttled=True),
        TrialMeasurement(2, "BA", 100.0, 120.0),
    )
    g2_throt = evaluate_ab_gate(throttled)
    assert g2_throt.verdict == "inconclusive" and g2_throt.measurement_passed is False

    unbalanced = (
        TrialMeasurement(1, "AB", 100.0, 115.0),
        TrialMeasurement(2, "AB", 100.0, 115.0),
    )
    g2_unbal = evaluate_ab_gate(unbalanced, require_paired_order=True)
    assert g2_unbal.verdict == "inconclusive" and g2_unbal.measurement_passed is False

    # Gate 3: ablation failure, guard regression, workspace hygiene
    g3_abl = evaluate_ab_gate(_ab_ba_trials(), ablation_retained=False)
    assert g3_abl.verdict == "refuted" and g3_abl.gate_reached == 3

    g3_guard = evaluate_ab_gate(
        _ab_ba_trials(),
        guard_workloads={"prefill_4k": {"regressed": True}},
    )
    assert g3_guard.verdict == "refuted" and g3_guard.outcome == "guard_regression"

    g3_ws = evaluate_ab_gate(
        _ab_ba_trials(), workspace_delta_bytes=2000, max_workspace_delta_bytes=1000
    )
    assert g3_ws.verdict == "refuted" and g3_ws.outcome == "workspace_hygiene_exceeded"

    # Gate 4: minimize direction, noise band, subtarget_valid, and k>=4 1% jitter suppression
    g4_min = evaluate_ab_gate(
        _ab_ba_trials(b1=20.0, c1=16.0, b2=20.0, c2=16.5),
        direction="minimize",
        min_speedup_ratio=1.10,
    )
    assert g4_min.verdict == "supported"
    assert (g4_min.speedup_ratio or 0) > 1.2

    g4_noise = evaluate_ab_gate(
        _ab_ba_trials(100.0, 100.5, 100.0, 99.8),
        noise_margin=0.01,
    )
    assert g4_noise.verdict == "inconclusive" and g4_noise.outcome == "speedup_within_noise"

    g4_sub = evaluate_ab_gate(
        _ab_ba_trials(100.0, 103.0, 100.0, 103.5),
        min_speedup_ratio=1.05,
        noise_margin=0.01,
    )
    assert g4_sub.verdict == "subtarget_valid"

    # k=4 rounds with one 1% jitter dip (0.99) and three strong wins (1.08-1.10) -> supported
    abba_jitter = (
        TrialMeasurement(1, "AB", 100.0, 99.0),
        TrialMeasurement(2, "BA", 100.0, 108.0),
        TrialMeasurement(3, "AB", 100.0, 109.0),
        TrialMeasurement(4, "BA", 100.0, 110.0),
    )
    g4_abba = evaluate_ab_gate(abba_jitter, min_speedup_ratio=1.05, noise_margin=0.01)
    assert g4_abba.verdict == "supported"
    assert (g4_abba.ci_lower_ratio or 0) > 1.0

    # Budget gate and evidence helpers
    ok_b, _ = evaluate_budget_gate(ExperimentBudget(max_runs=5, spent_runs=4))
    assert ok_b is True
    bad_b, _ = evaluate_budget_gate(ExperimentBudget(max_runs=5, spent_runs=5))
    assert bad_b is False
    bad_c, _ = evaluate_budget_gate(ExperimentBudget(max_card_seconds=100.0, spent_card_seconds=100.0))
    assert bad_c is False

    nested = {"a": [{"thermal_throttled": True, "ok": True}]}
    assert len(list(walk(nested))) >= 4
    assert flagged(nested, ("thermal_throttled",)) is True
    assert flagged(nested, ("missing_key",)) is False
    has_reg, reasons = guard_regression([{"name": "g1", "ratio": 0.92}], max_regression_pct=0.02)
    assert has_reg is True and reasons

    # Parsers for pr-ab and compare
    pr_trials = parse_pr_ab_trials(
        {
            "schema_version": "mindie-bench-pr-ab/1",
            "rounds": [
                {"round_index": 1, "order": "AB", "baseline_metric": 100, "candidate_metric": 110},
                {"round_index": 2, "order": "BA", "baseline_metric": 100, "candidate_metric": 112},
            ],
        }
    )
    assert len(pr_trials) == 2
    cmp_trials = parse_compare_trials({
        "order": "AB", "baseline_metric": 50.0, "candidate_metric": 60.0,
    })
    assert len(cmp_trials) == 1
    assert canonical_conditions_json({"b": "2", "a": "1"}) == '{"a":"1","b":"2"}'
    assert sanitize_runtime_env({"ASCEND_VISIBLE": "0", "OTHER": "x"}) == (("ASCEND_VISIBLE", "0"),)


@pytest.mark.tier1
def test_progress_md_recovery_block_receipt_honesty_and_jsonl_export(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "exp-ledger.sqlite3"
    progress_path = tmp_path / "PROGRESS.md"
    ledger = ExperimentLedger(db_path, progress_path=progress_path)
    ledger.init_campaign("camp-prog", goal="Reduce latency", direction="minimize", max_runs=3)

    # Inject a custom in_flight_runs recovery block into PROGRESS.md
    custom_recovery = (
        "<!-- mindie:in_flight_runs:start -->\n"
        "## In-Flight Runs (Recovery)\n\n"
        "- job_id=job-991 host=npu-a3\n"
        "<!-- mindie:in_flight_runs:end -->"
    )
    original = progress_path.read_text(encoding="utf-8")
    updated = original.replace(
        "<!-- mindie:in_flight_runs:start -->\n## In-Flight Runs (Recovery)\n\n_None_\n<!-- mindie:in_flight_runs:end -->",
        custom_recovery,
    )
    progress_path.write_text(updated, encoding="utf-8")

    rec1 = ledger.record_experiment(
        "camp-prog",
        exp_id="exp-1",
        hypothesis="Fuse RMSNorm",
        fingerprint=_fp("norm-1"),
        trials=_ab_ba_trials(20.0, 17.0, 20.0, 17.2),
    )
    assert rec1.progress_unconfirmed is False
    rendered = progress_path.read_text(encoding="utf-8")
    assert "job_id=job-991 host=npu-a3" in rendered
    assert "exp-1" in rendered

    # Export JSONL round-trip
    jsonl_path = tmp_path / "export.jsonl"
    jsonl_text = ledger.export_jsonl("camp-prog", jsonl_path)
    lines = [json.loads(line) for line in jsonl_text.strip().splitlines()]
    assert [line["exp_id"] for line in lines] == ["exp-1"]
    assert jsonl_path.read_text(encoding="utf-8") == jsonl_text


@pytest.mark.tier1
def test_exp_cli_end_to_end_all_7_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    git_repo: tuple[Path, str],
) -> None:
    repo, _ = git_repo
    db_path = tmp_path / "state" / "exp-ledger.sqlite3"

    def _run_json(argv: list[str]) -> tuple[int, dict[str, Any]]:
        rc = top_cli_main(["exp", *argv, "--ledger", str(db_path), "--json"])
        out = capsys.readouterr().out.strip()
        return rc, json.loads(out)

    # 1. init
    rc, res = _run_json(
        [
            "init",
            "--campaign",
            "c1",
            "--goal",
            "Throughput +10%",
            "--direction",
            "maximize",
            "--max-runs",
            "2",
        ]
    )
    assert rc == 0 and res["schema"] == "mindie.result/1"
    assert res["payload"]["campaign"]["campaign_id"] == "c1"

    # 2. screen-import with UTF-8 BOM file
    screen_file = tmp_path / "screen.json"
    screen_file.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {
                "schema_version": "sim-screen-result/1",
                "candidates": [
                    {
                        "candidate_id": "cand-a",
                        "config_key": "cfg-a",
                        "status": "pass",
                        "hbm_feasible": True,
                        "predicted_metric": 120.0,
                    },
                    {
                        "candidate_id": "cand-p",
                        "config_key": "cfg-p",
                        "status": "pending",
                        "hbm_feasible": None,
                        "predicted_metric": None,
                        "infra_error_reason": "SSH unreachable",
                    },
                ],
            }
        ).encode("utf-8")
    )
    rc, res = _run_json(["screen-import", "--campaign", "c1", "--screen-file", str(screen_file)])
    assert rc == 0
    assert res["payload"]["queued_count"] == 1
    assert res["payload"]["pending_preserved_count"] == 1

    # 3. propose
    rc, res = _run_json(
        [
            "propose",
            "--campaign",
            "c1",
            "--repo",
            str(repo),
            "--config-key",
            "cfg-a",
            "--hypothesis",
            "Enable fused attention",
        ]
    )
    assert rc == 0
    assert res["payload"]["gate"]["decision"] == "submit"

    # 4. gate -> submit (exit 0)
    rc, res = _run_json(["gate", "--campaign", "c1", "--repo", str(repo), "--config-key", "cfg-a"])
    assert rc == 0
    assert res["payload"]["decision"] == "submit"

    # 5. record with --pr-ab-file and valid --loaded-so
    evidence_file = tmp_path / "ev.json"
    evidence_file.write_text(
        json.dumps(
            {
                "hypothesis": "Enable fused attention",
                "run_status": "completed",
                "compile_ok": True,
                "oracle_passed": True,
                "generalization_ok": True,
                "config_key": "cfg-a",
                "candidate_id": "cand-a",
                "run_ids": ["run-1"],
            }
        ),
        encoding="utf-8",
    )
    pr_ab_file = tmp_path / "pr-ab.json"
    pr_ab_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-bench-pr-ab/1",
                "rounds": [
                    {
                        "round_index": 1,
                        "order": "AB",
                        "status": "paired",
                        "baseline_metric": 100.0,
                        "candidate_metric": 115.0,
                        "card_seconds": 12.0,
                    },
                    {
                        "round_index": 2,
                        "order": "BA",
                        "status": "paired",
                        "baseline_metric": 100.0,
                        "candidate_metric": 114.0,
                        "card_seconds": 12.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    valid_sha = _sha("libascend_fused.so")
    rc, res = _run_json(
        [
            "record",
            "--campaign",
            "c1",
            "--exp-id",
            "exp-1",
            "--repo",
            str(repo),
            "--evidence-file",
            str(evidence_file),
            "--pr-ab-file",
            str(pr_ab_file),
            "--loaded-so",
            f"/usr/local/Ascend/libfused.so:{valid_sha}",
        ]
    )
    assert rc == 0
    assert res["payload"]["record"]["gate_verdict"]["verdict"] == "supported"

    # Zero .so SHA rejected via CLI with exit 2
    rc_zero, res_zero = _run_json(
        [
            "record",
            "--campaign",
            "c1",
            "--exp-id",
            "exp-zero",
            "--repo",
            str(repo),
            "--evidence-file",
            str(evidence_file),
            "--pr-ab-file",
            str(pr_ab_file),
            "--loaded-so",
            f"/usr/local/Ascend/libfake.so:{'0' * 64}",
        ]
    )
    assert rc_zero == 2 and res_zero["is_error"] is True

    # Gate now rejects duplicate source+config with exit 3!
    rc_dup, res_dup = _run_json(
        ["gate", "--campaign", "c1", "--repo", str(repo), "--config-key", "cfg-a"]
    )
    assert rc_dup == 3
    assert res_dup["payload"]["decision"] == "duplicate"

    # 6. status
    rc, res = _run_json(["status", "--campaign", "c1"])
    assert rc == 0
    assert res["payload"]["best_supported"]["exp_id"] == "exp-1"
    assert res["payload"]["stagnation"]["status"] == "progressing"
    assert res["payload"]["measured_candidates"] == 1
    assert res["payload"]["pending_candidates"] == 1

    # 7. export (jsonl and progress)
    out_jsonl = tmp_path / "out.jsonl"
    rc, res = _run_json(
        ["export", "--campaign", "c1", "--format", "jsonl", "--output", str(out_jsonl)]
    )
    assert rc == 0 and out_jsonl.exists()
    assert len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()) == 1

    out_md = tmp_path / "out-progress.md"
    rc, res = _run_json(
        ["export", "--campaign", "c1", "--format", "progress", "--output", str(out_md)]
    )
    assert rc == 0 and "exp-1" in out_md.read_text(encoding="utf-8")


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("missing", "gate_evidence_incomplete"),
        ("missing_status", "unknown"),
        ("exploratory", "exploratory_measurement"),
        ("unbalanced", "measurement_invalid"),
        ("complete", "verified"),
    ],
)
def test_record_cli_commits_only_explicit_confirming_evidence(tmp_path, capsys, scenario, expected):
    from dataclasses import asdict

    from mindie_agent.exp.cli import run_cli

    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", data_home=tmp_path / "state")
    ledger.init_campaign("gate-proof", direction="maximize")
    evidence = {
        "fingerprint": asdict(_fp("ordered-candidate")),
        "run_status": "completed",
        "compile_ok": True,
        "oracle_passed": True,
        "generalization_ok": True,
        "trials": [
            {"order": "AB", "status": "paired", "baseline": 100, "candidate": 120},
            {"order": "BA", "status": "paired", "baseline": 100, "candidate": 118},
        ],
    }
    if scenario == "missing":
        del evidence["oracle_passed"]
    elif scenario == "missing_status":
        del evidence["run_status"]
    elif scenario in ("exploratory", "unbalanced"):
        evidence["trials"][1]["order"] = "AB"
        evidence["require_paired_order"] = scenario == "unbalanced"
    evidence_file = tmp_path / "evidence.json"
    cmd = [
        "record", "--campaign", "gate-proof", "--exp-id", "candidate",
        "--ledger", str(ledger.db_path), "--evidence-file", str(evidence_file), "--json",
    ]

    evidence_file.write_text(json.dumps({**evidence, "compile_ok": "false"}), encoding="utf-8")
    assert run_cli(cmd) != 0
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_GATE_EVIDENCE"
    assert ledger.list_experiments("gate-proof") == ()

    evidence_file.write_text(json.dumps(evidence), encoding="utf-8")
    assert run_cli(cmd) == 0
    output = json.loads(capsys.readouterr().out)["payload"]["record"]["gate_verdict"]
    [record] = ledger.list_experiments("gate-proof")
    assert output["outcome"] == record.gate_verdict.outcome == expected
    assert record.gate_verdict.verdict == ("supported" if scenario == "complete" else "inconclusive")
    assert record.gate_verdict.distill_ready is (scenario == "complete")
    if scenario == "missing":
        assert "missing_gate_evidence:oracle_passed" in record.gate_verdict.problems
        assert record.gate_verdict.oracle_passed is False


@pytest.mark.tier1
@pytest.mark.parametrize("invalid_detail", [{"oracle_passed": True}, {"compile_ok": True, "oracle_passed": "false"}])
def test_ledger_refuses_corrupt_persisted_gate_evidence(tmp_path, invalid_detail):
    from mindie_agent.core.outcome import MindieCoreError

    db = tmp_path / "ledger.sqlite3"
    ledger = ExperimentLedger(db, data_home=tmp_path / "state")
    ledger.init_campaign("gate-proof", direction="maximize")
    ledger.record_experiment(
        "gate-proof", exp_id="candidate", hypothesis="Improved attention",
        fingerprint=_fp("persisted-candidate"), trials=_ab_ba_trials(),
    )
    [record] = ledger.list_experiments("gate-proof")
    assert record.gate_verdict.oracle_passed and record.gate_verdict.compile_ok
    conn = open_database(db)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        conn.execute("UPDATE experiments SET gate_detail_json = ? WHERE exp_id = ?", (
            json.dumps(invalid_detail), record.exp_id,
        ))
    finally:
        conn.close()
    with pytest.raises(MindieCoreError, match="candidate") as exc:
        ledger.list_experiments("gate-proof")
    assert exc.value.error_code == "EXP_LEDGER_GATE_EVIDENCE_INCOMPLETE"


@pytest.mark.tier0
def test_pr_ab_trial_reader_requires_order_and_honors_exclusion():
    paired = {"status": "paired", "baseline": 100, "candidate": 120}
    with pytest.raises(ValueError, match="entry #1.*order"):
        parse_pr_ab_trials({"rounds": [paired]})
    with pytest.raises(ValueError, match="entry #1.*nonnegative"):
        parse_pr_ab_trials({"rounds": [{**paired, "sequence": -1}]})

    [unknown] = parse_pr_ab_trials({"rounds": [{"order": "AB", "baseline": 100, "candidate": 120}]})
    assert unknown.baseline_status == unknown.candidate_status == "unknown"
    runs = parse_pr_ab_trials({"rounds": [
        {**paired, "sequence": 0},
        {**paired, "sequence": 1, "status": "excluded_output_mismatch",
         "baseline_status": "completed", "candidate_status": "completed"},
    ]})
    assert runs[1].order == "BA"
    assert runs[1].baseline_status == runs[1].candidate_status == "measurement_invalid"
    verdict = evaluate_ab_gate(runs)
    assert verdict.outcome == "measurement_invalid" and verdict.measurement_passed is False


@pytest.mark.tier0
def test_compare_reader_rejects_failed_wrappers_and_malformed_trial_at_original_index():
    first = {"order": "AB", "status": "paired", "baseline": 100, "candidate": 120}
    second = {**first, "order": "BA"}
    payload = {"rounds": [first, second]}
    envelope = {
        "schema": "mindie.result/1", "outcome": "succeeded", "exit_code": 0,
        "is_error": False, "payload": payload,
    }
    assert evaluate_ab_gate(parse_compare_trials(envelope)).verdict == "supported"
    for change in (
        {"outcome": "unknown"}, {"exit_code": 1}, {"ok": False},
        {"compatibility": {"compatible": False}}, {"status": "failed"},
    ):
        with pytest.raises(ValueError):
            parse_compare_trials({**envelope, **change})
    with pytest.raises(ValueError, match="Unsupported compare result envelope"):
        parse_compare_trials({"result": payload, "ok": True})
    with pytest.raises(ValueError, match=r"compare trial entry #2"):
        parse_compare_trials({**envelope, "payload": {"rounds": [first, "invalid row", second]}})


@pytest.mark.tier1
def test_record_refuses_tampered_linked_trial_artifact(tmp_path, capsys):
    from dataclasses import asdict

    from mindie_agent.exp.cli import run_cli
    from mindie_agent.exp.ledger import link_run_artifact

    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", data_home=tmp_path)
    ledger.init_campaign("gate-proof")
    original = {
        "schema": "mindie-bench-pr-ab/1",
        "rounds": [
            {"order": "AB", "status": "paired", "baseline": 100, "candidate": 110},
            {"order": "BA", "status": "paired", "baseline": 100, "candidate": 111},
        ],
    }
    artifact = tmp_path / "measurements.json"
    artifact.write_text(json.dumps(original), encoding="utf-8")
    link_run_artifact(
        "candidate", kind="profiler_pr_ab", schema=original["schema"],
        path=artifact, campaign_id="gate-proof", data_home=tmp_path,
    )
    original["rounds"][0]["candidate"] = 125
    artifact.write_text(json.dumps(original), encoding="utf-8")
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({
        "fingerprint": asdict(_fp("candidate")),
        "run_status": "completed", "compile_ok": True, "oracle_passed": True, "generalization_ok": True,
    }), encoding="utf-8")
    assert run_cli([
        "record", "--campaign", "gate-proof", "--exp-id", "candidate",
        "--ledger", str(ledger.db_path), "--evidence-file", str(evidence), "--json",
    ]) != 0
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "MEASUREMENT_ARTIFACT_INVALID"
    assert "SHA-256" in response["message"]
    assert ledger.list_experiments("gate-proof") == ()
