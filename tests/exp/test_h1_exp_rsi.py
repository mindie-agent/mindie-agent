# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for exp upstream parsers (A-INT-02) and RSI headroom/knobs (A-INT-08)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.exp import evaluator as exp_eval
from mindie_agent.exp.api import (
    ExperimentFingerprint,
    LoadedNativeLib,
    ScreenCandidateRecord,
    TrialMeasurement,
)
from mindie_agent.exp.ledger import ExperimentLedger


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# A-INT-02: Real upstream pr-ab & compare parsers
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_a_int_02_parse_pr_ab_upstream_trials_differences_pairs() -> None:
    """A-INT-02: parse_pr_ab_trials parses real upstream mindie-bench-pr-ab/1 trials.differences.pairs."""
    upstream_payload: dict[str, Any] = {
        "schema": "mindie-bench-pr-ab/1",
        "plan": {"overlay_id": "pr-42"},
        "staging": None,
        "trials": {
            "schema": "mindie-bench-pr-ab-trials/1",
            "status": "completed",
            "records": [],
            "differences": {
                "pairs": [
                    {
                        "trial": 1,
                        "sequence": 0,
                        "status": "paired",
                        "base_ms": 12.5,
                        "pr_ms": 10.0,
                        "delta_ms": -2.5,
                        "relative": -0.2,
                        "direction": "faster",
                    },
                    {
                        "trial": 2,
                        "sequence": 1,
                        "status": "paired",
                        "base_ms": 12.4,
                        "pr_ms": 10.1,
                        "delta_ms": -2.3,
                        "relative": -0.185,
                        "direction": "faster",
                    },
                ],
                "eligible_pairs": 2,
            },
        },
    }
    trials = exp_eval.parse_pr_ab_trials(upstream_payload)
    assert len(trials) == 2
    assert trials[0].round_index == 1
    assert trials[0].order == "AB"
    assert trials[0].baseline_metric == pytest.approx(12.5)
    assert trials[0].candidate_metric == pytest.approx(10.0)
    assert trials[0].baseline_status == "completed"
    assert trials[0].candidate_status == "completed"

    assert trials[1].round_index == 2
    assert trials[1].order == "BA"
    assert trials[1].baseline_metric == pytest.approx(12.4)
    assert trials[1].candidate_metric == pytest.approx(10.1)

    # A partial worker execution cannot be consumed as confirming evidence.
    partial_payload = {
        "schema": "mindie-bench-pr-ab/1",
        "trials": {
            "status": "partial",
            "differences": {
                "pairs": [
                    {
                        "trial": 1,
                        "sequence": 0,
                        "status": "excluded_output_mismatch",
                        "base_ms": 12.5,
                        "pr_ms": 10.0,
                        "outputs_ok": False,
                    },
                    {
                        "trial": 2,
                        "sequence": 1,
                        "status": "unpaired",
                        "base_ms": 12.5,
                        "pr_ms": None,
                    },
                ]
            },
        },
    }
    with pytest.raises(ValueError, match="status is 'partial'"):
        exp_eval.parse_pr_ab_trials(partial_payload)


@pytest.mark.tier0
def test_h1_a_int_02_parse_compare_trials_profile_diff_bench_diff_and_bridge() -> None:
    """A-INT-02: parse_compare_trials parses compare_profile_summaries, mindie-profile-diff/1, and mindie-bench-diff/1."""
    # 1. profiler_bridge.compare_profile_summaries output
    bridge_diff = {
        "order": "AB",
        "ok": True,
        "exit_code": 0,
        "comparable": True,
        "base_total_ms": 100.0,
        "cand_total_ms": 80.0,
        "delta_ms": -20.0,
        "speedup_ratio": 1.25,
    }
    t_bridge = exp_eval.parse_compare_trials(bridge_diff)
    assert len(t_bridge) == 1
    assert t_bridge[0].candidate_status == "unknown"
    assert t_bridge[0].baseline_metric == pytest.approx(100.0)
    assert t_bridge[0].candidate_metric == pytest.approx(80.0)

    # 2. mindie-profile-diff/1 (and mindie-profile-comparison/1) with step_accounting.metrics
    profile_diff = {
        "order": "AB",
        "schema": "mindie-profile-diff/1",
        "status": "comparable",
        "comparable": True,
        "step_accounting": {
            "status": "comparable",
            "metrics": {
                "wall_ms_p50": {
                    "unit": "ms",
                    "status": "compared",
                    "baseline_p50": 50.0,
                    "candidate_p50": 42.0,
                    "delta": -8.0,
                }
            },
        },
    }
    t_prof = exp_eval.parse_compare_trials(profile_diff)
    assert len(t_prof) == 1
    assert t_prof[0].candidate_status == "unknown"
    assert t_prof[0].baseline_metric == pytest.approx(50.0)
    assert t_prof[0].candidate_metric == pytest.approx(42.0)

    # 3. mindie-bench-diff/1 with plan_weighted_deltas
    bench_diff_plan = {
        "order": "AB",
        "schema": "mindie-bench-diff/1",
        "status": "ok",
        "compared_count": 2,
        "kernels": [
            {"case_id": "k1", "base_p50_us": 20.0, "cand_p50_us": 15.0},
            {"case_id": "k2", "base_p50_us": 30.0, "cand_p50_us": 25.0},
        ],
        "plan_weighted_deltas": [
            {
                "model_id": "qwen",
                "base_linear_sum_us": 200.0,
                "cand_linear_sum_us": 160.0,
            }
        ],
    }
    t_bplan = exp_eval.parse_compare_trials(bench_diff_plan)
    assert len(t_bplan) == 1
    assert t_bplan[0].candidate_status == "unknown"
    assert t_bplan[0].baseline_metric == pytest.approx(200.0)
    assert t_bplan[0].candidate_metric == pytest.approx(160.0)

    # 4. mindie-bench-diff/1 with kernels only (no plan_weighted_deltas)
    bench_diff_kernels = {
        "order": "AB",
        "schema": "mindie-bench-diff/1",
        "status": "ok",
        "compared_count": 2,
        "kernels": [
            {"case_id": "k1", "base_p50_us": 20.0, "cand_p50_us": 15.0},
            {"case_id": "k2", "base_p50_us": 30.0, "cand_p50_us": 25.0},
        ],
    }
    t_bkern = exp_eval.parse_compare_trials(bench_diff_kernels)
    assert len(t_bkern) == 1
    assert t_bkern[0].candidate_status == "unknown"
    assert t_bkern[0].baseline_metric == pytest.approx(50.0)
    assert t_bkern[0].candidate_metric == pytest.approx(40.0)

    # 5. Incomparable diff MUST raise ValueError
    with pytest.raises(ValueError, match="comparable|ok"):
        exp_eval.parse_compare_trials(
            {"ok": False, "comparable": False, "base_total_ms": 100.0, "cand_total_ms": 80.0}
        )

    # 6. mindie-bench-diff/1 with status='ok' + matched kernels BUT compatibility.compatible=False MUST raise
    with pytest.raises(ValueError, match="compatibility"):
        exp_eval.parse_compare_trials(
            {
                "schema": "mindie-bench-diff/1",
                "status": "ok",
                "compatibility": {
                    "compatible": False,
                    "sku_compatible": True,
                    "clock_band_compatible": False,
                    "reasons": ["clock_band_mismatch:1200!=1650"],
                },
                "compared_count": 1,
                "kernels": [{"case_id": "k1", "base_p50_us": 20.0, "cand_p50_us": 15.0}],
            }
        )


# ---------------------------------------------------------------------------
# A-INT-08: target_knobs, sim_headroom_ratio & recommended_gate_from_sim()
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_h1_a_int_08_recommended_gate_from_sim_calibration() -> None:
    """A-INT-08: recommended_gate_from_sim calibrates min_speedup_ratio & noise_margin vs headroom + jitter."""
    assert hasattr(exp_eval, "recommended_gate_from_sim")

    # Tight sim headroom (1.04x) with low profiler jitter (0.5%) -> achievable gate < 1.04 and >= 1.0 + 2*jitter
    tight = exp_eval.recommended_gate_from_sim(1.04, profiler_jitter_ratio=0.005)
    assert 1.01 <= tight.min_speedup_ratio < 1.04
    assert tight.noise_margin == pytest.approx(0.005)

    # High profiler jitter (3%) overrides tight headroom so noise is NEVER approved
    noisy = exp_eval.recommended_gate_from_sim(1.04, profiler_jitter_ratio=0.03)
    assert noisy.min_speedup_ratio >= 1.06
    assert noisy.noise_margin >= 0.03

    # Large sim headroom (1.30x) with 1% jitter raises bar above 1.05 without exceeding headroom
    large = exp_eval.recommended_gate_from_sim(1.30, profiler_jitter_ratio=0.01)
    assert 1.05 < large.min_speedup_ratio <= 1.30
    assert large.noise_margin == pytest.approx(0.01)

    # None headroom preserves default 1.05 / 0.01 baseline
    default_g = exp_eval.recommended_gate_from_sim(None)
    assert default_g.min_speedup_ratio == pytest.approx(1.05)
    assert default_g.noise_margin == pytest.approx(0.01)


@pytest.mark.tier1
def test_h1_a_int_08_target_knobs_and_sim_headroom_persistence_and_v1_migration(
    tmp_path: Path,
) -> None:
    """A-INT-08: target_knobs & sim_headroom_ratio persist in ledger models/SQLite & migrate v1 DB cleanly."""
    # Optional fields on frozen API dataclasses
    fp = ExperimentFingerprint(
        source_digest=f"sha256:{_sha('src-knobs')}",
        git_head="a" * 40,
        dirty=False,
        config_key="tp8-ep8-fia",
        loaded_so_sha256=(LoadedNativeLib("/opt/libfia.so", _sha("libfia")),),
        target_knobs=(("chunk_size", "4096"), ("fia_version", "v3")),
    )
    assert fp.target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))

    sc = ScreenCandidateRecord(
        candidate_id="cand-knobs-1",
        status="pass",
        hbm_feasible=True,
        predicted_metric=120.0,
        target_knobs=(("chunk_size", "4096"),),
        sim_headroom_ratio=1.18,
    )
    assert sc.target_knobs == (("chunk_size", "4096"),)
    assert sc.sim_headroom_ratio == pytest.approx(1.18)

    db_path = tmp_path / "exp-ledger.sqlite3"
    ledger = ExperimentLedger(db_path)
    init_rcpt = ledger.init_campaign(
        "camp-rsi",
        goal="Optimize decode throughput",
        direction="maximize",
        target_knobs={"fia_version": "v3", "chunk_size": "4096"},
        sim_headroom_ratio=1.18,
    )
    assert init_rcpt.campaign.target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))
    assert init_rcpt.campaign.sim_headroom_ratio == pytest.approx(1.18)

    reloaded_camp = ledger.get_campaign("camp-rsi")
    assert reloaded_camp.target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))
    assert reloaded_camp.sim_headroom_ratio == pytest.approx(1.18)

    ledger.import_screen_result(
        "camp-rsi",
        {
            "schema_version": "sim-screen-result/1",
            "candidates": [
                {
                    "candidate_id": "cand-knobs-1",
                    "status": "pass",
                    "hbm_feasible": True,
                    "predicted_metric": 120.0,
                    "target_knobs": {"chunk_size": "4096"},
                    "sim_headroom_ratio": 1.18,
                }
            ],
        },
    )

    rec_rcpt = ledger.record_experiment(
        "camp-rsi",
        exp_id="exp-rsi-1",
        hypothesis="Use FIA v3 + 4096 chunk size",
        fingerprint=fp,
        trials=(
            TrialMeasurement(1, "AB", 100.0, 112.0, card_seconds=5.0),
            TrialMeasurement(2, "BA", 100.0, 113.0, card_seconds=5.0),
        ),
        run_ids=("run-rsi-1",),
        target_knobs={"chunk_size": "4096", "fia_version": "v3"},
        sim_headroom_ratio=1.18,
    )
    assert rec_rcpt.record.target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))
    assert rec_rcpt.record.sim_headroom_ratio == pytest.approx(1.18)

    loaded_exps = ledger.list_experiments("camp-rsi")
    assert len(loaded_exps) == 1
    assert loaded_exps[0].target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))
    assert loaded_exps[0].fingerprint.target_knobs == (("chunk_size", "4096"), ("fia_version", "v3"))
    assert loaded_exps[0].sim_headroom_ratio == pytest.approx(1.18)

    jsonl_doc = json.loads(ledger.export_jsonl("camp-rsi").strip())
    assert jsonl_doc["target_knobs"] == {"chunk_size": "4096", "fia_version": "v3"}
    assert jsonl_doc["sim_headroom_ratio"] == pytest.approx(1.18)

    # Backward-compatible read & migration of an existing user_version=1 SQLite database
    v1_db = tmp_path / "v1-legacy.sqlite3"
    conn = sqlite3.connect(str(v1_db))
    conn.executescript(
        """
        CREATE TABLE campaigns (
            campaign_id TEXT PRIMARY KEY,
            goal TEXT NOT NULL DEFAULT '',
            metric_name TEXT NOT NULL DEFAULT 'throughput_tok_s',
            direction TEXT NOT NULL,
            min_speedup_ratio REAL NOT NULL DEFAULT 1.05,
            noise_margin REAL NOT NULL DEFAULT 0.01,
            max_runs INTEGER,
            max_card_seconds REAL,
            created_at_utc TEXT NOT NULL
        );
        CREATE TABLE experiments (
            campaign_id TEXT NOT NULL, exp_id TEXT NOT NULL, supersedes_exp_id TEXT,
            hypothesis TEXT NOT NULL, source_digest TEXT NOT NULL, git_head TEXT NOT NULL,
            git_dirty INTEGER NOT NULL, config_key TEXT NOT NULL, conditions_json TEXT NOT NULL,
            redacted_env_json TEXT NOT NULL, parent_exp_ids_json TEXT NOT NULL DEFAULT '[]',
            baseline_exp_id TEXT, baseline_source_digest TEXT, joint_measurement_digest TEXT,
            run_status TEXT NOT NULL, run_ids_json TEXT NOT NULL, verdict TEXT NOT NULL,
            outcome TEXT NOT NULL, gate_reached INTEGER NOT NULL, speedup_ratio REAL,
            ci_lower_ratio REAL, baseline_median REAL, candidate_median REAL,
            card_seconds REAL NOT NULL DEFAULT 0.0, new_observation INTEGER NOT NULL DEFAULT 0,
            divergent_layer_found INTEGER NOT NULL DEFAULT 0, gate_detail_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL, PRIMARY KEY (campaign_id, exp_id)
        );
        CREATE TABLE loaded_native_libs (
            campaign_id TEXT NOT NULL, exp_id TEXT NOT NULL, lib_path TEXT NOT NULL, sha256 TEXT NOT NULL,
            PRIMARY KEY (campaign_id, exp_id, lib_path)
        );
        CREATE TABLE trial_measurements (
            campaign_id TEXT NOT NULL, exp_id TEXT NOT NULL, round_index INTEGER NOT NULL,
            pair_order TEXT NOT NULL, baseline_metric REAL NOT NULL, candidate_metric REAL NOT NULL,
            baseline_status TEXT NOT NULL, candidate_status TEXT NOT NULL, evidence_sha256 TEXT NOT NULL,
            thermal_throttled INTEGER NOT NULL DEFAULT 0, card_seconds REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (campaign_id, exp_id, round_index)
        );
        CREATE TABLE screen_candidates (
            campaign_id TEXT NOT NULL, candidate_id TEXT NOT NULL, source_digest TEXT,
            config_key TEXT NOT NULL, screen_state TEXT NOT NULL, hbm_feasible INTEGER,
            predicted_metric REAL, reject_reason TEXT, infra_error_reason TEXT,
            linked_exp_id TEXT, updated_at_utc TEXT NOT NULL,
            PRIMARY KEY (campaign_id, candidate_id)
        );
        INSERT INTO campaigns VALUES ('legacy-c', 'g', 'm', 'maximize', 1.05, 0.01, NULL, NULL, '2026-01-01T00:00:00Z');
        PRAGMA user_version = 1;
        """
    )
    conn.close()

    v1_ledger = ExperimentLedger(v1_db)
    # Read-only open on unmigrated v1 DB works without crashing
    legacy_camp = v1_ledger.get_campaign("legacy-c")
    assert legacy_camp.target_knobs == ()
    assert legacy_camp.sim_headroom_ratio is None
    assert v1_ledger.list_experiments("legacy-c") == ()
    # Writable op migrates v1 DB cleanly and persists new fields
    v1_ledger.init_campaign("v2-c", target_knobs={"ep": "8"}, sim_headroom_ratio=1.12)
    assert v1_ledger.get_campaign("v2-c").target_knobs == (("ep", "8"),)
    assert v1_ledger.get_campaign("v2-c").sim_headroom_ratio == pytest.approx(1.12)
