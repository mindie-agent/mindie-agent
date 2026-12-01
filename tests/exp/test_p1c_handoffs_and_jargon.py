# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C Track 4 regression tests for mindie.result/1 envelope piping & zero internal jargon."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.exp.cli import build_parser as build_exp_parser
from mindie_agent.exp.cli import main as exp_cli_main
from mindie_agent.exp.evaluator import parse_compare_trials, parse_pr_ab_trials
from mindie_agent.exp.ledger import validate_screen_result_payload
from mindie_agent.workflows.cli import (
    _build_calibrate_stack_parser,
    _build_model_advisor_parser,
    _build_model_ceiling_parser,
    _build_profile_capture_parser,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BANNED_INTERNAL_JARGON = (
    "HAR-33",
    "HAR-35",
    "COOE-05",
    "COOE-06",
    "SRS-EXP-F03",
    "SRS-EXP-F04",
    "SRS-EXP-F05",
    "SRS-EXP-F06",
    "S-EXIT-1",
    "DEV-ZERO-CTX",
    "Phase A",
    "Phase B",
    "use_sim=False",
    "pip install mindie-sim",
    "pip install mindie-profiler",
)


@pytest.mark.tier0
def test_exp_parsers_unwrap_mindie_result_envelopes_directly() -> None:
    """Direct stdout piping from `sim screen --json`, `profiler bench pr-ab --json`, and `profiler compare --json`."""
    wrapped_screen = {
        "schema": "mindie.result/1",
        "outcome": "succeeded",
        "is_error": False,
        "exit_code": 0,
        "payload": {
            "schema_version": "sim-screen-result/1",
            "metric_name": "throughput_tok_s",
            "direction": "maximize",
            "candidates": [
                {
                    "candidate_id": "cand-1",
                    "status": "pass",
                    "hbm_feasible": True,
                    "predicted_metric": 1250.0,
                }
            ],
        },
    }
    rec, _meta = validate_screen_result_payload(wrapped_screen)
    assert rec.schema_version == "sim-screen-result/1"
    assert len(rec.candidates) == 1 and rec.candidates[0].candidate_id == "cand-1"

    # Error envelope MUST fail clearly.
    with pytest.raises(ValueError, match="SIM_SCREEN_ALL_FAILED"):
        validate_screen_result_payload(
            {
                "schema": "mindie.result/1",
                "outcome": "failed",
                "is_error": True,
                "error_code": "SIM_SCREEN_ALL_FAILED",
                "message": "remote failed",
                "payload": None,
            }
        )

    wrapped_pr_ab = {
        "schema": "mindie.result/1",
        "outcome": "succeeded",
        "is_error": False,
        "payload": {
            "schema_version": "mindie-bench-pr-ab/1",
            "rounds": [
                {"round": 1, "order": "AB", "baseline": 100.0, "candidate": 112.0},
                {"round": 2, "order": "BA", "baseline": 101.0, "candidate": 113.0},
            ],
        },
    }
    pr_trials = parse_pr_ab_trials(wrapped_pr_ab)
    assert len(pr_trials) == 2
    assert pr_trials[0].baseline_metric == 100.0 and pr_trials[0].candidate_metric == 112.0

    wrapped_compare = {
        "schema": "mindie.result/1",
        "outcome": "succeeded",
        "is_error": False,
        "payload": {
            "ok": True,
            "comparable": True,
            "order": "AB",
            "base_total_ms": 200.0,
            "cand_total_ms": 175.0,
        },
    }
    cmp_trials = parse_compare_trials(wrapped_compare)
    assert len(cmp_trials) == 1
    assert cmp_trials[0].baseline_metric == 200.0 and cmp_trials[0].candidate_metric == 175.0


@pytest.mark.tier1
def test_cli_screen_import_accepts_mindie_result_wrapped_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end `exp init` + `exp screen-import` accepts unmodified `sim screen --json` stdout file."""
    db_path = tmp_path / "exp-ledger.sqlite3"
    rc_init = exp_cli_main(
        ["init", "--ledger", str(db_path), "--campaign", "pipe-camp", "--goal", "test", "--json"]
    )
    capsys.readouterr()
    assert rc_init == 0

    screen_file = tmp_path / "sim-screen-stdout.json"
    screen_file.write_text(
        json.dumps(
            {
                "schema": "mindie.result/1",
                "outcome": "succeeded",
                "is_error": False,
                "payload": {
                    "schema_version": "sim-screen-result/1",
                    "metric_name": "throughput_tok_s",
                    "direction": "maximize",
                    "candidates": [
                        {
                            "candidate_id": "c-pipe-1",
                            "status": "pass",
                            "hbm_feasible": True,
                            "predicted_metric": 2000.0,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    rc_imp = exp_cli_main(
        [
            "screen-import",
            "--ledger",
            str(db_path),
            "--campaign",
            "pipe-camp",
            "--screen-file",
            str(screen_file),
            "--json",
        ]
    )
    out_imp = capsys.readouterr().out
    assert rc_imp == 0, out_imp
    imp_doc = json.loads(out_imp)
    assert imp_doc["outcome"] == "succeeded"


@pytest.mark.tier0
def test_skills_and_cli_help_contain_zero_internal_jargon_and_valid_handoffs() -> None:
    """Verify both SKILL.md files & exp/workflow CLI help texts contain zero internal spec jargon."""
    opt_skill = (REPO_ROOT / "skills" / "mindie-optimize" / "SKILL.md").read_text(encoding="utf-8")
    wf_skill = (REPO_ROOT / "skills" / "mindie-workflows" / "SKILL.md").read_text(encoding="utf-8")

    # Verify T3 job-ID wait -> artifact fetch -> lease release handoff in mindie-optimize/SKILL.md.
    assert "lease acquire" in opt_skill
    assert "--lease-file lease.json" in opt_skill
    assert "lease release" in opt_skill
    assert "mindie.result/1" in opt_skill

    help_corpus = [
        ("skills/mindie-optimize/SKILL.md", opt_skill),
        ("skills/mindie-workflows/SKILL.md", wf_skill),
        ("exp --help", build_exp_parser().format_help()),
        ("workflow profile-capture --help", _build_profile_capture_parser().format_help()),
        ("workflow calibrate-stack --help", _build_calibrate_stack_parser().format_help()),
        ("workflow model-advisor --help", _build_model_advisor_parser().format_help()),
        ("workflow model-ceiling --help", _build_model_ceiling_parser().format_help()),
    ]
    for label, text in help_corpus:
        for token in BANNED_INTERNAL_JARGON:
            assert token not in text, f"Internal jargon {token!r} leaked into {label}"
