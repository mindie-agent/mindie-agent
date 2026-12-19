# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public experiment admission, scientific evidence, and custody regressions."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.sim_screen import SCREEN_RESULT_SCHEMA
from mindie_agent.core.artifacts import resolve_run_manifest_path
from mindie_agent.core.outcome import MindieCoreError
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp import ledger as ledger_module
from mindie_agent.exp.api import ExperimentFingerprint, TrialMeasurement
from mindie_agent.exp.evaluator import (
    assess_stagnation,
    evaluate_ab_gate,
    guard_regression,
    parse_compare_trials,
    parse_pr_ab_trials,
)
from mindie_agent.exp.ledger import ExperimentLedger, ExperimentNotFoundError
from mindie_agent.sim.agent import sweep as sim_sweep
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.spec import (
    ExpertOverrides,
    HardwareTarget,
    SimDiagnosticError,
    SimulationSpec,
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


BASELINE = "sha256:" + digest("unmodified source")
WORKLOAD = "decode-128-32"


def fingerprint(label: str, config: str = "tp=4") -> ExperimentFingerprint:
    return ExperimentFingerprint("sha256:" + digest(label), "a" * 40, False, config)


def qualified_trials(
    fp: ExperimentFingerprint, candidate: str, ratios=(1.2,) * 5, *,
    metric: str = "throughput_tok_s", direction: str = "maximize", unit: str = "tok/s",
    card_seconds: float | None = None,
) -> tuple[TrialMeasurement, ...]:
    return tuple(
        TrialMeasurement(
            index, "AB" if index % 2 else "BA", 100.0,
            100.0 * ratio if direction == "maximize" else 100.0 / ratio,
            card_seconds=card_seconds,
            baseline_evidence_sha256=digest(f"{candidate}-baseline-{index}"),
            candidate_evidence_sha256=digest(f"{candidate}-changed-{index}"),
            baseline_source_digest=BASELINE, candidate_source_digest=fp.source_digest,
            candidate_id=candidate, config_key=fp.config_key, workload_id=WORKLOAD,
            metric_name=metric, direction=direction, unit=unit,
            baseline_run_id=f"{candidate}-baseline-{index}", candidate_run_id=f"{candidate}-changed-{index}",
        )
        for index, ratio in enumerate(ratios, start=1)
    )


def evidence_payload(fp: ExperimentFingerprint, trials: tuple[TrialMeasurement, ...]) -> dict:
    return {
        "fingerprint": asdict(fp), "hypothesis": "Improve decode throughput", "run_status": "completed",
        "compile_ok": True, "oracle_passed": True, "generalization_ok": True,
        "baseline_source_digest": BASELINE, "workload_id": WORKLOAD,
        "build_purpose": "release",
        "run_ids": [row.candidate_run_id for row in trials], "trials": [asdict(row) for row in trials],
    }


def run_exp(capsys, ledger: ExperimentLedger, *args: str) -> tuple[int, dict]:
    code = main(["exp", *args, "--ledger", str(ledger.db_path), "--json"])
    return code, json.loads(capsys.readouterr().out)


def put_record(capsys, tmp_path: Path, ledger: ExperimentLedger, campaign: str, exp_id: str) -> Path:
    fp = fingerprint(f"{campaign}/{exp_id}")
    path = tmp_path / f"{campaign}-{exp_id}.json"
    path.write_text(json.dumps(evidence_payload(fp, qualified_trials(fp, exp_id))), encoding="utf-8")
    code, obj = run_exp(capsys, ledger, "record", "--campaign", campaign, "--exp-id", exp_id, "--input-file", str(path))
    assert code == 0, obj
    assert obj["payload"]["record"]["gate_verdict"]["verdict"] == "supported"
    return path


@pytest.mark.tier0
@pytest.mark.parametrize(("count", "order_statistic"), [(4, None), (5, 1), (7, 1), (8, 2), (11, 3)])
def test_exact_sign_test_uses_independent_block_order_statistic(count, order_statistic):
    fp = fingerprint("candidate")
    ratios = tuple(1.2 + index / 1000 for index in range(count))
    trials = qualified_trials(fp, "A", ratios)
    result = evaluate_ab_gate(
        trials[::-1], source_digest=fp.source_digest, baseline_source_digest=BASELINE,
        candidate_id="A", config_key=fp.config_key, workload_id=WORKLOAD, metric_name="throughput_tok_s",
        build_purpose="release",
    )
    assert result.confidence_level == 0.95
    assert result.independent_block_count == count
    assert result.pair_ratios[0] == pytest.approx((1, ratios[0]))
    if order_statistic is None:
        assert result.ci_lower_ratio is None
        assert "insufficient_independent_blocks:4<5" in result.problems
        assert result.verdict == "inconclusive"
    else:
        assert result.ci_lower_ratio == pytest.approx(ratios[order_statistic - 1])
        assert result.verdict == "supported"


@pytest.mark.tier0
@pytest.mark.parametrize(("bound", "verdict", "outcome", "ready", "problems"), [
    (0.99, "inconclusive", "speedup_within_noise", False, ("ci_lower_not_above_unity",)),
    (1.0, "inconclusive", "speedup_within_noise", False, ("ci_lower_not_above_unity",)),
    (1.01, "supported", "verified", True, ()),
])
def test_winner_gate_requires_a_lower_bound_strictly_above_unity(
    bound, verdict, outcome, ready, problems,
):
    fp = fingerprint("candidate")
    trials = qualified_trials(fp, "A", (bound, bound, 1.2, 1.2) * 2)
    gate = evaluate_ab_gate(
        trials, source_digest=fp.source_digest, baseline_source_digest=BASELINE,
        candidate_id="A", config_key=fp.config_key, workload_id=WORKLOAD,
        metric_name="throughput_tok_s", build_purpose="release",
    )
    assert gate.gate_reached == 4
    assert gate.independent_block_count == 8
    assert gate.ci_lower_ratio == bound
    assert gate.verdict == verdict
    assert gate.outcome == outcome
    assert gate.distill_ready is ready
    assert gate.problems == problems


@pytest.mark.tier0
@pytest.mark.parametrize(("defect", "reason"), [
    ("thermal", "thermal_throttled"),
    ("bad_output", "arm_status"),
    ("duplicate_run", "reused_physical_evidence"),
    ("duplicate_hash", "reused_physical_evidence"),
    ("different_workload", "workload_id_missing_or_mismatched"),
    ("different_build", "candidate_source_digest_missing_or_mismatched"),
    ("zero", "non_positive_or_non_finite_metric"),
    ("claimed_unpaired", "arm_status"),
    ("lost_metric", "arm_status"),
])
def test_invalid_sixth_pair_cannot_promote_five_remaining_wins(defect: str, reason: str) -> None:
    fp = fingerprint("mixed")
    rows = qualified_trials(fp, "mixed", (1.2,) * 6)
    bad = {
        "thermal": replace(rows[-1], thermal_throttled=True),
        "bad_output": replace(rows[-1], candidate_status="measurement_invalid"),
        "duplicate_run": replace(rows[-1], candidate_run_id=rows[0].candidate_run_id),
        "duplicate_hash": replace(rows[-1], baseline_evidence_sha256=rows[0].baseline_evidence_sha256),
        "different_workload": replace(rows[-1], workload_id="another-workload"),
        "different_build": replace(rows[-1], candidate_source_digest=digest("other")),
        "zero": replace(rows[-1], candidate_metric=0.0),
        "claimed_unpaired": replace(rows[-1], baseline_status="unpaired", candidate_status="unpaired"),
        "lost_metric": replace(rows[-1], baseline_status="unpaired", candidate_status="unpaired", candidate_metric=None),
    }[defect]
    gate = evaluate_ab_gate(
        (*rows[:-1], bad), source_digest=fp.source_digest, baseline_source_digest=BASELINE,
        candidate_id="mixed", config_key=fp.config_key, workload_id=WORKLOAD, metric_name="throughput_tok_s",
    )
    assert gate.paired_rounds == gate.independent_block_count == 5
    assert gate.speedup_ratio == pytest.approx(1.2)
    assert any(f"round_6_{reason}" in problem for problem in gate.problems)
    assert (gate.verdict, gate.outcome) == ("inconclusive", "measurement_invalid")
    assert not (gate.measurement_passed or gate.joint_measurement_verified or gate.distill_ready)


@pytest.mark.tier0
@pytest.mark.parametrize("guard", [
    {"mixed": {"baseline": 100, "candidate": 60, "candidate_metric": 120, "direction": "maximize"}},
    {"passed": True, "mixed": {"ratio": 0.6}},
    {"status": "completed", "mixed": {"passed": False}},
])
def test_ambiguous_guard_cannot_hide_regression(guard: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        guard_regression(guard, max_regression_pct=0.05)


@pytest.mark.tier0
@pytest.mark.parametrize("guard", [
    {"passed": True, "name": {"passed": False}},
    {"mixed": {"status": "ok", "name": {"regression_pct": 0.7}}},
    [{"name": " ", "ratio": 1.1}],
])
def test_guard_name_cannot_contain_another_workload(guard):
    with pytest.raises(ValueError, match="guard name"):
        guard_regression(guard)


@pytest.mark.tier0
@pytest.mark.parametrize("parse", [parse_pr_ab_trials, parse_compare_trials])
@pytest.mark.parametrize(("base_key", "cand_key"), [
    ("baseline_metric", "candidate_metric"), ("baseline", "candidate"), ("base_ms", "pr_ms"),
])
def test_unpaired_row_roundtrip_and_ambiguous_metrics(parse, base_key, cand_key):
    for base, cand in ((100.0, None), (None, 125.0)):
        raw = {"trial": 6, "sequence": 5, "status": "unpaired", base_key: base, cand_key: cand}
        row, = parse({"pairs": [raw]})
        assert row.baseline_status == row.candidate_status == "unpaired"
        assert parse({"trials": [asdict(row)]}) == (row,)
        aliases = {"baseline_metric", "baseline", "base_ms", "candidate_metric", "candidate", "pr_ms"}
        for key in aliases - raw.keys():
            with pytest.raises(ValueError, match="ambiguous"):
                parse({"pairs": [{**raw, key: 1}]})


@pytest.mark.tier0
@pytest.mark.parametrize("value", [True, float("inf"), float("nan"), 0])
def test_invalid_one_sided_metric_cannot_preserve_a_win(value):
    fp = fingerprint("source")
    rows = qualified_trials(fp, "candidate")
    extra = TrialMeasurement(6, "BA", value, None, "unpaired", "unpaired")
    gate = evaluate_ab_gate(
        (*rows, extra), source_digest=fp.source_digest, baseline_source_digest=BASELINE,
        candidate_id="candidate", config_key=fp.config_key, workload_id=WORKLOAD, metric_name="throughput_tok_s",
    )
    assert gate.paired_rounds == 5 and gate.verdict == "inconclusive"
    assert not gate.distill_ready


@pytest.mark.tier0
def test_block_order_effect_reused_arm_and_identity_checks():
    fp = fingerprint("candidate")
    rows = qualified_trials(fp, "A", (1.2, 1.21) * 5)
    blocked = tuple(replace(row, block_id=f"B{(row.round_index - 1) // 2}") for row in rows)
    kwargs = dict(
        source_digest=fp.source_digest, baseline_source_digest=BASELINE, candidate_id="A",
        config_key=fp.config_key, workload_id=WORKLOAD, metric_name="throughput_tok_s",
    )
    gate = evaluate_ab_gate(blocked, **kwargs)
    assert gate.independent_block_count == 5
    assert gate.ci_lower_ratio == pytest.approx((1.2 * 1.21) ** 0.5)
    assert gate == evaluate_ab_gate(blocked[::-1], **kwargs)

    borrowed = tuple(replace(
        t, baseline_evidence_sha256=rows[0].baseline_evidence_sha256,
        evidence_sha256=digest(f"new-wrapper-{t.round_index}"),
    ) for t in rows)
    gate = evaluate_ab_gate(borrowed, **kwargs)
    assert gate.independent_block_count == 1
    assert gate.ci_lower_ratio is None
    assert sum("reused_physical_evidence" in problem for problem in gate.problems) == 9

    mismatched = (
        replace(rows[0], candidate_source_digest=fingerprint("different").source_digest),
        replace(rows[1], baseline_source_digest=fingerprint("different").source_digest),
        replace(rows[2], config_key="unrelated"),
        replace(rows[3], workload_id="prefill"),
        replace(rows[4], direction="minimize"),
    )
    gate = evaluate_ab_gate(mismatched, **kwargs)
    assert gate.independent_block_count == 0
    assert len([problem for problem in gate.problems if "mismatched" in problem]) == 5

    carryover = qualified_trials(fp, "A", (1.24, 1.05) * 5)
    verdict = evaluate_ab_gate(carryover, **kwargs)
    assert verdict.verdict == "inconclusive"
    assert "material_ab_ba_order_effect" in verdict.problems


@pytest.mark.tier0
@pytest.mark.parametrize("bad", ["0.141", True, float("inf"), {"rounds": 3.5, "regression_pct": 0.14}, {}])
def test_guard_numbers_are_strict(bad):
    with pytest.raises(ValueError):
        guard_regression({"prefill": bad}, max_regression_pct=0.05)


@pytest.mark.tier0
def test_guard_workloads_use_fractional_latency_and_throughput_regressions():
    failed, reasons = guard_regression({
        "decode": 0.141,
        "ttft": {"baseline": 100, "candidate": 114.1, "direction": "minimize", "rounds": 4},
        "throughput": {"baseline": 100, "candidate": 85.9, "direction": "maximize", "rounds": 4},
        "nearby": 0.049,
    }, max_regression_pct=0.05)
    assert failed
    assert reasons == tuple(f"guard_regression:{name}:regression_pct=0.1410" for name in ("decode", "ttft", "throughput"))


@pytest.mark.tier1
def test_run_count_budget_reserves_runs_without_known_card_seconds(tmp_path):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    campaign = "camp-runs-only"
    ledger.init_campaign(campaign, max_runs=2, max_card_seconds=None)
    for outstanding in (1, 2):
        fp = fingerprint(f"candidate-{outstanding}")
        gate = ledger.check_presubmit_gate(
            campaign, source_digest=fp.source_digest, config_key=fp.config_key, duration_seconds=None,
        )
        assert gate.decision == "submit"
        assert gate.reserved_card_seconds is None
        assert gate.budget.outstanding_runs == outstanding

    fp = fingerprint("over-cap")
    gate = ledger.check_presubmit_gate(campaign, source_digest=fp.source_digest, config_key=fp.config_key)
    assert gate.decision == "budget_exhausted"
    assert gate.reason == "Campaign run budget exhausted"


@pytest.mark.tier1
def test_concurrent_gates_reserve_both_caps_and_record_actual_once(tmp_path):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("cap", max_runs=1, max_card_seconds=170)
    fps = (fingerprint("A"), fingerprint("B"))
    proposals = tuple(ledger.propose_experiment("cap", fingerprint=fp, hypothesis="Reduce latency") for fp in fps)
    assert ledger.propose_experiment("cap", fingerprint=fps[0], hypothesis="Reduce latency") == proposals[0]
    assert ledger.check_presubmit_gate("cap", exp_id=proposals[0].exp_id).decision == "budget_exhausted"

    barrier = Barrier(2)

    def admit(proposal):
        barrier.wait(timeout=5)
        return ExperimentLedger(ledger.db_path).check_presubmit_gate(
            "cap", exp_id=proposal.exp_id, slots=2, duration_seconds=85,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        admissions = tuple(pool.map(admit, proposals))
    assert {row.decision for row in admissions} == {"submit", "budget_exhausted"}
    index = next(i for i, row in enumerate(admissions) if row.decision == "submit")
    winner = admissions[index]
    assert (winner.budget.outstanding_runs, winner.reserved_card_seconds) == (1, 170)
    assert ledger.check_presubmit_gate("cap", exp_id=winner.exp_id, slots=2, duration_seconds=85).decision == "duplicate"

    record = dict(exp_id=winner.exp_id, fingerprint=fps[index], hypothesis="Reduce latency",
                  card_seconds=185, run_status="infra_failed")
    assert ledger.record_experiment("cap", **record).record.admission == "overrun"
    assert ledger.record_experiment("cap", **record).record.admission == "overrun"
    budget = ledger.get_campaign_status("cap").budget
    assert (budget.spent_runs, budget.spent_card_seconds, budget.outstanding_runs) == (1, 185, 0)
    with pytest.raises(ValueError, match="different content"):
        ledger.record_experiment("cap", **(record | {"card_seconds": 186}))
    with pytest.raises(ValueError, match="conflicts"):
        ledger.init_campaign("cap", exist_ok=True, max_runs=2, max_card_seconds=170)


@pytest.mark.tier1
def test_cross_campaign_fk_and_non_reopening(tmp_path):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    for campaign in ("a", "b"):
        ledger.init_campaign(campaign)
    fp = fingerprint("source")
    ledger.record_experiment("a", exp_id="prior", fingerprint=fp, hypothesis="test", compile_ok=True, oracle_passed=False, generalization_ok=True)
    for key, value in (
        ("baseline_exp_id", "prior"), ("parent_exp_ids", ("prior",)), ("supersedes_exp_id", "prior"),
    ):
        with pytest.raises(ExperimentNotFoundError):
            ledger.record_experiment("b", exp_id="candidate", fingerprint=fp, hypothesis="test", **{key: value})
    with pytest.raises(ValueError, match="itself"):
        ledger.record_experiment("a", exp_id="cycle", parent_exp_ids=("cycle",), fingerprint=fp, hypothesis="")
    with pytest.raises(ValueError, match="cannot supersede a settled"):
        ledger.record_experiment(
            "a", exp_id="later", supersedes_exp_id="prior", fingerprint=fp, hypothesis="", run_status="infra_failed",
        )
    ledger.record_experiment("a", exp_id="later", fingerprint=fp, hypothesis="", run_status="infra_failed")
    assert ledger.check_presubmit_gate("a", source_digest=fp.source_digest, config_key=fp.config_key).decision == "duplicate"
    with ledger._connect(readonly=True) as reader:
        assert reader.execute("PRAGMA foreign_keys").fetchone() == (1,)
    with ledger._connect() as writer:
        assert writer.execute("PRAGMA foreign_keys").fetchone() == (1,)
        with pytest.raises(sqlite3.IntegrityError):
            writer.execute("INSERT INTO selections VALUES ('b', 'prior', 1)")


@pytest.mark.tier1
@pytest.mark.parametrize("defect", ["thermal", "duplicate", "partial", "guard"])
def test_verified_candidate_cannot_reuse_a_tainted_persisted_winner(tmp_path, capsys, defect):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("a")
    fp = fingerprint("source")
    rows = qualified_trials(fp, "candidate", (1.2,) * 6)
    if defect == "thermal":
        rows = (*rows[:-1], replace(rows[-1], thermal_throttled=True))
    elif defect == "duplicate":
        rows = (*rows[:-1], replace(rows[-1], candidate_run_id=rows[0].candidate_run_id))
    elif defect == "partial":
        rows = (*rows[:-1], replace(rows[-1], candidate_status="measurement_invalid", candidate_metric=None))
    payload = evidence_payload(fp, rows)
    if defect == "guard":
        payload["guard_workloads"] = {"mixed": {"passed": False}}
    source = tmp_path / "evidence.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    code, result = run_exp(
        capsys, ledger, "record", "--campaign", "a", "--exp-id", "candidate", "--input-file", str(source),
    )
    assert code == 0 and result["payload"]["record"]["gate_verdict"]["verdict"] != "supported"
    # A persisted result alone cannot override the original measurements.
    with closing(open_database(ledger.db_path, policy=SqlitePolicy(create=False))) as db:
        assert db is not None
        db.execute(
            "UPDATE experiments SET verdict = 'supported', outcome = 'verified', gate_reached = 4, "
            "gate_detail_json = json_set(gate_detail_json, '$.distill_ready', json('true')), "
            "joint_measurement_digest = ?", ("sha256:" + digest("prior measurement"),),
        )
        db.commit()
    verification = ledger.verify_experiment("a", "candidate")
    assert not verification.verified
    if defect != "guard":
        assert verification.record.gate_verdict.verdict == "inconclusive"
        assert not verification.record.gate_verdict.distill_ready
    with pytest.raises(MindieCoreError, match="failed verification"):
        ledger.export_distill_candidate("a", "candidate", require_distill_ready=False)


@pytest.mark.tier1
def test_stdin_record_retry_repairs_manifest_and_progress(tmp_path, capsys, monkeypatch):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", data_home=tmp_path / "evidence-home")
    ledger.init_campaign("a")
    ledger.init_campaign("b")
    progress = ledger.campaign_progress_path("a")
    recovery = "<!-- mindie:in_flight_runs:start -->\npid 123\n<!-- mindie:in_flight_runs:end -->"
    progress.write_text(ledger.render_progress_markdown("a", existing_text=recovery), encoding="utf-8")
    fp = fingerprint("source")
    payload = evidence_payload(fp, qualified_trials(fp, "candidate"))
    payload["trials"].append({
        "round_index": 6, "order": "BA", "status": "unpaired", "baseline_metric": 100, "candidate_metric": None,
    })
    content = b"\xef\xbb\xbf" + json.dumps(payload).encode()
    args = ("record", "--campaign", "a", "--exp-id", "candidate", "--data-home", str(ledger.data_home), "--input-file", "-")
    manifest = resolve_run_manifest_path("candidate", campaign_id="a", data_home=ledger.data_home)
    manifest.mkdir(parents=True)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(content), encoding="utf-8"))
    code, obj = run_exp(capsys, ledger, *args)
    assert code == 0 and obj["receipt_unconfirmed"], obj
    manifest.rmdir()
    progress.unlink()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(content), encoding="utf-8"))
    code, obj = run_exp(capsys, ledger, *args)
    assert code == 0 and not obj["receipt_unconfirmed"]
    assert manifest.is_file() and progress.is_file()
    assert ledger.evidence_path(hashlib.sha256(content).hexdigest()).read_bytes() == content
    [record] = ledger.list_experiments("a")
    assert record.trials[-1].candidate_metric is None
    assert record.trials[-1].candidate_status == "unpaired"
    assert record.gate_verdict.paired_rounds == 5
    assert record.card_seconds is None
    assert ledger.verify_experiment("a", "candidate").verified
    code, verification = run_exp(
        capsys, ExperimentLedger(ledger.db_path), "verify", "--campaign", "a", "--exp-id", "candidate",
    )
    assert code == 0
    assert verification["payload"] == {
        "campaign_id": "a", "exp_id": "candidate", "verdict": "supported", "distill_ready": True,
        "artifacts_verified": 1, "artifact_mismatches": [], "loaded_so_verified": False,
    }

    progress.write_text(ledger.render_progress_markdown("a", existing_text=recovery), encoding="utf-8")
    assert recovery in ledger.render_progress_markdown("a")
    assert recovery not in ledger.render_progress_markdown("b")
    export = ledger.write_progress_markdown("a", tmp_path / "export.md")
    assert recovery in export.read_text(encoding="utf-8")
    code, text = run_exp(capsys, ledger, "export", "--campaign", "a", "--format", "progress", "--output", "-")
    assert code == 0 and recovery in text["payload"]["content"]


@pytest.mark.tier1
def test_common_custody_path_prevents_failed_distillation_and_isolates_campaigns(tmp_path, capsys):
    ledger = ExperimentLedger(tmp_path / "different" / "ledger.sqlite3")
    for campaign in ("a", "b"):
        ledger.init_campaign(campaign)
    source = put_record(capsys, tmp_path, ledger, "a", "candidate")
    put_record(capsys, tmp_path, ledger, "b", "candidate")
    def verify(campaign):
        return run_exp(capsys, ledger, "verify", "--campaign", campaign, "--exp-id", "candidate")

    code, result = verify("a")
    assert code == 0
    assert result["payload"]["campaign_id"] == "a"
    assert result["payload"]["artifacts_verified"] == 1
    assert result["payload"]["artifact_mismatches"] == []
    source.write_text('{"replaced": true}', encoding="utf-8")
    code, result = verify("a")
    assert code == 3
    assert result["error_code"] == "EXP_EVIDENCE_UNVERIFIED"
    assert result["payload"]["artifacts_verified"] == 0
    code, result = verify("b")
    assert code == 0
    assert result["payload"]["campaign_id"] == "b"
    assert result["payload"]["artifacts_verified"] == 1
    assert result["payload"]["artifact_mismatches"] == []
    out = tmp_path / "distilled.json"
    code, _ = run_exp(capsys, ledger, "export", "--campaign", "a", "--format", "distill-candidate",
                      "--exp-id", "candidate", "--output", str(out))
    assert code == 3 and not out.exists()
    kb = tmp_path / "kb"
    code, obj = run_exp(capsys, ledger, "promote-to-kb", "--campaign", "a", "--exp-id", "candidate",
                        "--kb-root", str(kb), "--allow-unverified")
    assert code == 3 and obj["error_code"] == "EXP_EVIDENCE_UNVERIFIED"
    assert not kb.exists()


@pytest.mark.tier1
def test_fingerprint_only_artifact_cannot_verify_a_supported_record(tmp_path, capsys):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("a")
    fp = fingerprint("source")
    ledger.record_experiment(
        "a", exp_id="candidate", hypothesis="Improve decode", fingerprint=fp,
        trials=qualified_trials(fp, "candidate"), baseline_source_digest=BASELINE, workload_id=WORKLOAD,
        compile_ok=True, oracle_passed=True, generalization_ok=True,
    )
    sha_only = tmp_path / "capture.json"
    sha_only.write_text(json.dumps({"fingerprint": asdict(fp)}), encoding="utf-8")
    ledger_module.link_run_artifact(
        "candidate", campaign_id="a", data_home=ledger.data_home, path=sha_only,
        kind="exp_evidence", schema="mindie-exp-record/1",
    )
    code, result = run_exp(capsys, ledger, "verify", "--campaign", "a", "--exp-id", "candidate")
    assert code == 3
    assert result["payload"]["artifacts_verified"] == 1
    assert result["payload"]["artifact_mismatches"] == ["no_verified_measurement_artifact"]


@pytest.mark.tier1
def test_distill_consumes_the_same_bytes_it_verified(tmp_path, capsys, monkeypatch):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("a")
    source = put_record(capsys, tmp_path, ledger, "a", "candidate")
    digest_before = hashlib.sha256(source.read_bytes()).hexdigest()
    verify = ledger_module.read_verified_run_artifact

    def change_after_read(ref, *, max_bytes):
        artifact = verify(ref, max_bytes=max_bytes)
        source.write_bytes(b'{"new_content": true}')
        return artifact

    monkeypatch.setattr(ledger_module, "read_verified_run_artifact", change_after_read)
    candidate = ledger.export_distill_candidate("a", "candidate")
    assert candidate["evidence_refs"] == [f"exp_evidence:sha256:{digest_before}"]
    with pytest.raises(MindieCoreError, match="sha256_mismatch"):
        ledger.export_distill_candidate("a", "candidate")


@pytest.mark.tier1
def test_worker_elf_load_receipt_matches_a_measured_worker(tmp_path, capsys):
    if not sys.platform.startswith("linux"):
        pytest.skip("worker loaded-library maps are Linux-specific")
    mappings = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    library = next(
        candidate for line in mappings
        if (candidate := Path(line.split()[-1])).name.startswith(("libc.so.", "ld-musl-"))
    ).resolve(strict=True)
    elf_digest = hashlib.sha256(library.read_bytes()).hexdigest()
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("a")
    fp = fingerprint("source")
    rows = qualified_trials(fp, "candidate")
    receipt = tmp_path / "worker.json"
    receipt.write_text(json.dumps({
        "schema": "mindie-worker-load-receipt/1", "run_id": rows[0].candidate_run_id,
        "worker_pid": os.getpid(), "loaded": True, "loaded_path": str(library),
        "elf_sha256": elf_digest,
    }), encoding="utf-8")
    payload = evidence_payload(fp, rows)
    source = tmp_path / "record.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    args = ("record", "--campaign", "a", "--exp-id", "candidate", "--input-file", str(source), "--require-loaded-so")
    code, mismatch = run_exp(capsys, ledger, *args[:-1], "--loaded-so", f"{library}:{'d' * 64}")
    assert code == 2 and "SHA-256 mismatch" in mismatch["message"]
    assert run_exp(capsys, ledger, *args, "--worker-load-receipt", str(receipt))[0] != 0
    assert not ledger.list_experiments("a")
    code, obj = run_exp(capsys, ledger, *args, "--worker-load-receipt", str(receipt), "--native-lib", str(library))
    assert code == 0, obj
    verified = ledger.verify_experiment("a", "candidate", require_loaded_so=True)
    assert verified.loaded_so_verified is True
    assert verified.problems == ()
    loaded, = verified.record.fingerprint.loaded_so_sha256
    assert (loaded.path, loaded.sha256) == (str(library), elf_digest)


@pytest.mark.tier1
def test_lifecycle_and_argument_hints_are_ledger_backed(tmp_path, capsys):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("a")
    source = put_record(capsys, tmp_path, ledger, "a", "first")
    put_record(capsys, tmp_path, ledger, "a", "second")
    _, listing = run_exp(capsys, ledger, "list", "--campaign", "a")
    assert {row["exp_id"] for row in listing["payload"]} == {"first", "second"}
    _, compared = run_exp(capsys, ledger, "compare", "--campaign", "a", "--baseline", "first", "--exp-id", "second")
    assert compared["payload"]["relative_speedup_ratio"] == pytest.approx(1.0)

    for exp_id in ("first", "second"):
        code, selection = run_exp(capsys, ledger, "promote", "--campaign", "a", "--exp-id", exp_id)
        assert code == 0 and selection["payload"]["exp_id"] == exp_id
    code, restored = run_exp(capsys, ledger, "rollback", "--campaign", "a")
    assert code == 0 and restored["payload"]["exp_id"] == "first"
    assert ledger.get_campaign_status("a").selected_exp_id == "first"

    code, typo = run_exp(capsys, ledger, "recrod")
    assert code == 2 and "recrod" in typo["message"] and "record" in typo["remediation"]
    for flags in (
        ("--evidence-file", str(source)),
        ("--pr-ab-file", str(source)),
        ("--compare-file", str(source)),
    ):
        code, conflict = run_exp(capsys, ledger, "record", "--campaign", "a", "--exp-id", "third",
                                 "--input-file", str(source), *flags)
        assert code == 2 and "Conflicting" in conflict["message"]


@pytest.mark.tier0
@pytest.mark.parametrize("verb", ["campaign", "evaluate"])
def test_campaign_and_evaluate_have_leaf_specific_schemas(capsys, verb):
    assert main(["exp", verb, "--schema"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "mindie-cli-schema/1"
    assert doc["command"] == f"mindie-agent exp {verb}"


@pytest.mark.tier1
@pytest.mark.parametrize("prior_winner", [False, True], ids=["fresh-record", "previous-verdict"])
def test_tied_signs_cannot_promote_or_export(tmp_path, capsys, prior_winner):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("boundary", min_speedup_ratio=1.05, noise_margin=0.02)
    campaign_args = ("--campaign", "boundary")
    code, campaign = run_exp(capsys, ledger, "campaign", *campaign_args)
    assert code == 0
    assert campaign["payload"] == run_exp(capsys, ledger, "status", *campaign_args)[1]["payload"]
    assert campaign["payload"]["total_experiments"] == 0
    code, empty = run_exp(capsys, ledger, "evaluate", *campaign_args)
    assert code == 0
    assert empty["payload"] == {}

    fp = fingerprint("tied4")
    trials = qualified_trials(fp, "tied4", (1.0, 1.0, 1.2, 1.2) * 2)
    source = tmp_path / "evidence.json"
    schema = "mindie-exp-record/1"
    evidence = dict(evidence_payload(fp, trials), schema=schema, schema_version=schema)
    source.write_text(json.dumps(evidence), encoding="utf-8")
    code, record = run_exp(
        capsys, ledger, "record", *campaign_args, "--exp-id", "tied4", "--evidence-file", str(source),
    )
    assert code == 0
    gate = record["payload"]["record"]["gate_verdict"]
    assert gate["ci_lower_ratio"] == 1.0
    assert gate["speedup_ratio"] == 1.1
    assert gate["independent_block_count"] == 8
    assert gate["verdict"] == "inconclusive"
    assert gate["distill_ready"] is False
    assert gate["problems"] == ["ci_lower_not_above_unity"]

    with closing(open_database(ledger.db_path, policy=SqlitePolicy(create=False))) as db:
        assert db is not None
        assert db.execute("SELECT verdict, ci_lower_ratio FROM experiments").fetchall() == [("inconclusive", 1.0)]
        if prior_winner:
            db.execute(
                "UPDATE experiments SET verdict = 'supported', outcome = 'verified', "
                "gate_detail_json = json_set(gate_detail_json, '$.distill_ready', json('true'), '$.problems', json('[]')), "
                "joint_measurement_digest = ?",
                ("sha256:" + digest("prior measurement"),),
            )
            db.execute("INSERT INTO selection_history VALUES ('boundary', 1, 'tied4', NULL)")
            db.execute("INSERT INTO selections VALUES ('boundary', 'tied4', 1)")
            db.commit()

        code, campaign = run_exp(capsys, ledger, "campaign", *campaign_args)
        assert code == 0
        assert campaign["payload"]["selected_exp_id"] is None
        assert campaign["payload"]["best_supported"] is None
        assert campaign["payload"]["total_experiments"] == 1
        code, evaluated = run_exp(capsys, ledger, "evaluate", *campaign_args)
        assert code == 0
        assert evaluated["effect_state"] == "not_applied"
        assert evaluated["payload"] == {"tied4": gate}
        target = tmp_path / "distill.json"
        for command in (
            ("promote", "--exp", "tied4"),
            ("export", "--exp-id", "tied4", "--format", "distill-candidate", "--output", str(target)),
        ):
            verb, *flags = command
            code, denied = run_exp(capsys, ledger, verb, *campaign_args, *flags)
            assert code == 3
            assert denied["error_code"] == "EXP_EVIDENCE_UNVERIFIED"
            assert denied["message"] == "Experiment 'tied4' failed verification: ci_lower_not_above_unity"
        assert not target.exists()
        assert db.execute("SELECT count(*) FROM trial_measurements").fetchone() == (8,)
        assert db.execute("SELECT * FROM selections").fetchall() == (
            [("boundary", "tied4", 1)] if prior_winner else []
        )
        assert db.execute("SELECT * FROM selection_history").fetchall() == (
            [("boundary", 1, "tied4", None)] if prior_winner else []
        )


@pytest.mark.tier1
@pytest.mark.parametrize(("declaration", "invalid_key"), [
    ({"schema": "bogus/9", "schema_version": "bogus/9"}, "schema"),
    ({"schema": "bogus/9", "schema_version": "mindie-exp-record/1"}, "schema"),
    ({"schema": "mindie-exp-record/1", "schema_version": "bogus/9"}, "schema_version"),
])
def test_record_rejects_unsupported_evidence_schema(tmp_path, capsys, declaration, invalid_key):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("schema")
    fp = fingerprint("candidate")
    evidence = evidence_payload(fp, qualified_trials(fp, "candidate", (1.2,) * 8))
    evidence.update(declaration)
    source = tmp_path / "evidence.json"
    trials = tmp_path / "trials.json"
    trials.write_text(json.dumps({"schema": "mindie-bench-pr-ab/1", "trials": evidence.pop("trials")}),
                      encoding="utf-8")
    source.write_text(json.dumps(evidence), encoding="utf-8")
    code, rejected = run_exp(
        capsys, ledger, "record", "--campaign", "schema", "--exp-id", "candidate",
        "--evidence-file", str(source), "--pr-ab-file", str(trials),
    )
    assert code == rejected["exit_code"] == 2
    assert rejected["schema"] == "mindie.result/1"
    assert rejected["error_code"] == "UNSUPPORTED_EVIDENCE_SCHEMA"
    assert rejected["effect_state"] == "not_applied"
    assert rejected["message"] == f"Unsupported record evidence {invalid_key} 'bogus/9'. Expected mindie-exp-record/1."
    with closing(open_database(ledger.db_path, policy=SqlitePolicy(create=False))) as db:
        assert db is not None
        assert db.execute("SELECT campaign_id FROM campaigns").fetchall() == [("schema",)]
        assert db.execute("SELECT * FROM experiments").fetchall() == []
        assert db.execute("SELECT * FROM trial_measurements").fetchall() == []
        assert db.execute("SELECT * FROM evidence_intents").fetchall() == []


@pytest.mark.tier1
@pytest.mark.parametrize("key", ["schema", "schema_version"])
def test_historical_record_schema_blocks_verification_and_publication(tmp_path, capsys, key):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("gate")
    source = tmp_path / "evidence.json"
    trials = tmp_path / "trials.json"
    exp_id = "schema_bypass"
    fp = fingerprint(exp_id)
    evidence = evidence_payload(fp, qualified_trials(fp, exp_id, (1.2,) * 8))
    trials.write_text(json.dumps({"schema": "mindie-bench-pr-ab/1", "trials": evidence.pop("trials")}),
                      encoding="utf-8")
    source.write_text(json.dumps(evidence), encoding="utf-8")
    campaign_args = ("--campaign", "gate")
    code, record = run_exp(capsys, ledger, "record", *campaign_args, "--exp-id", exp_id,
                           "--evidence-file", str(source), "--pr-ab-file", str(trials))
    assert code == 0
    assert record["payload"]["record"]["gate_verdict"]["verdict"] == "supported"
    manifest = resolve_run_manifest_path(exp_id, campaign_id="gate", data_home=ledger.data_home)
    raw_manifest = json.loads(manifest.read_bytes())
    [record_ref, trial_ref] = raw_manifest["refs"]
    assert (record_ref["kind"], record_ref["schema"], trial_ref["kind"]) == (
        "exp_evidence", "mindie-exp-record/1", "profiler_pr_ab",
    )
    evidence[key] = "bogus/9"
    source.write_text(json.dumps(evidence), encoding="utf-8")
    record_ref["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    raw_manifest["refs"] = [trial_ref, record_ref]
    manifest.write_text(json.dumps(raw_manifest), encoding="utf-8")
    with closing(open_database(ledger.db_path, policy=SqlitePolicy(create=False))) as db:
        assert db is not None
        db.execute("UPDATE evidence_intents SET ref_json = ? WHERE ordinal = 0", (json.dumps(trial_ref),))
        db.execute("UPDATE evidence_intents SET ref_json = ? WHERE ordinal = 1", (json.dumps(record_ref),))
        db.commit()
        problem = f"Unsupported record evidence {key} 'bogus/9'. Expected mindie-exp-record/1."
        code, verify = run_exp(capsys, ledger, "verify", *campaign_args, "--exp", exp_id)
        assert (code, verify["error_code"], verify["payload"]) == (3, "EXP_EVIDENCE_UNVERIFIED", {
            "campaign_id": "gate", "exp_id": exp_id, "verdict": "supported", "distill_ready": False,
            "artifacts_verified": 0, "artifact_mismatches": [f"artifact_invalid:{problem}"],
            "loaded_so_verified": False,
        })
        out = tmp_path / "distill.json"
        code, promote = run_exp(capsys, ledger, "promote", *campaign_args, "--exp", exp_id)
        assert (code, promote["error_code"], promote["message"]) == (
            3, "EXP_EVIDENCE_UNVERIFIED", f"Experiment {exp_id!r} failed verification: artifact_invalid:{problem}",
        )
        code, export = run_exp(capsys, ledger, "export", *campaign_args, "--format", "distill-candidate",
                               "--exp-id", exp_id, "--output", str(out))
        assert (code, export["error_code"], out.exists()) == (3, "EXP_EVIDENCE_UNVERIFIED", False)
        assert db.execute("SELECT * FROM selections").fetchall() == []
        assert db.execute("SELECT * FROM selection_history").fetchall() == []


@pytest.mark.tier0
def test_science_gaps_do_not_count_as_infrastructure_and_rsi_enforces_floor():
    rows = [
        {"exp_id": "a", "source_digest": "a", "run_status": "completed",
         "verdict": "refuted", "outcome": "oracle_failed"},
        {"exp_id": "b", "source_digest": "b", "run_status": "completed",
         "verdict": "inconclusive", "outcome": "gate_evidence_incomplete"},
    ]
    result = assess_stagnation(rows, consecutive_limit=1)
    assert result.consecutive_limit == 3 and result.infra_failure_count == 0
    assert not result.algorithmic_stagnation
    rows.append({
        "exp_id": "c", "source_digest": "c", "run_status": "completed",
        "verdict": "refuted", "outcome": "oracle_failed",
        "failure_evidence": {"logs": [{"stderr": "SSH connection reset by peer; NPU OOM collision"}]},
    })
    result = assess_stagnation(rows)
    assert result.infra_failure_count == 1 and result.distinct_refuted_hashes == ("a",)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("admission_tier", "expect_certified_failure"),
    [
        pytest.param(
            "certified_shipping",
            True,
            id="default-shipping-rejects-expert-override",
        ),
        pytest.param(
            "counterfactual_hypothesis",
            False,
            id="counterfactual-reaches-metric-selection",
        ),
    ],
)
def test_screen_cli_handoff_preserves_oom_pending_and_queued(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    admission_tier: str,
    expect_certified_failure: bool,
) -> None:
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3")
    ledger.init_campaign("latency", metric_name="e2e_ms", direction="minimize")
    candidates_specs = [
        (
            "model",
            SimulationSpec(
                model="qwen3.5-27b",
                hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
                expert=ExpertOverrides(layers=1),
                admission_tier=admission_tier,
            ),
        ),
        (
            "bad-sku",
            SimulationSpec(
                model="qwen3.5-27b",
                hardware=HardwareTarget(sku="unknown", num_devices=1),
                expert=ExpertOverrides(layers=1),
                admission_tier=admission_tier,
            ),
        ),
    ]
    sweep_result = sim_sweep(candidates_specs)
    points_by_label = {point.label: point for point in sweep_result.points}
    assert points_by_label["bad-sku"].status == "failed"
    assert points_by_label["bad-sku"].failure_reason
    if expect_certified_failure:
        with pytest.raises(SimDiagnosticError) as exc_info:
            resolve_scenario(candidates_specs[0][1], enforce_production_admission=True)
        model_reason = f"screen_failed:{exc_info.value.code}"
    else:
        assert points_by_label["model"].status == "ok"
        assert points_by_label["model"].prediction is not None
        model_reason = "unsupported_metric:e2e_ms"

    result = {
        "schema_version": SCREEN_RESULT_SCHEMA,
        "metric_name": "e2e_ms",
        "direction": "minimize",
        "unit": "ms",
        "candidates": [
            {
                "candidate_id": "model",
                "config_key": "model",
                "source_digest": fingerprint("model").source_digest,
                "status": "pending",
                "hbm_feasible": None,
                "predicted_metric": None,
                "reject_reason": None,
                "infra_error_reason": model_reason,
            },
            {
                "candidate_id": "bad-sku",
                "config_key": "bad-sku",
                "status": "pending",
                "hbm_feasible": None,
                "predicted_metric": None,
                "reject_reason": None,
                "infra_error_reason": f"screen_failed:{points_by_label['bad-sku'].failure_reason}",
            },
        ],
    }
    candidates = {row["candidate_id"]: row for row in result["candidates"]}
    assert candidates["model"]["status"] == "pending"
    assert candidates["model"]["infra_error_reason"] == model_reason
    assert candidates["model"]["predicted_metric"] is None
    assert candidates["bad-sku"]["status"] == "pending"
    output = tmp_path / "screen-output.json"
    output.write_text(json.dumps(result), encoding="utf-8")
    args = ("screen-import", "--campaign", "latency", "--input-file", str(output))
    code, imported = run_exp(capsys, ledger, *args)
    assert code == 0 and imported["payload"]["pending_preserved_count"] == 2
    # Both reasons for screening out a candidate survive an unrelated run and reimport.
    result["candidates"].extend([
        dict(candidate_id="oom", config_key="oom", status="screened_out", hbm_feasible=False,
             reject_reason="hbm_oom", predicted_metric=None),
        dict(candidate_id="slower", config_key="slower", status="screened_out", hbm_feasible=True,
             reject_reason="below_baseline", predicted_metric=110.0),
        dict(candidate_id="queued", config_key="queued", status="queued", hbm_feasible=None, predicted_metric=None),
    ])
    output.write_text(json.dumps(result), encoding="utf-8")
    code, imported = run_exp(capsys, ledger, *args)
    assert code == 0 and imported["payload"]["imported_total"] == 3
    assert run_exp(capsys, ledger, *args)[1]["payload"]["imported_total"] == 0
    ledger.record_experiment("latency", exp_id="unrelated", hypothesis="", fingerprint=fingerprint("other", "oom"))
    status = ledger.get_campaign_status("latency")
    assert (status.queued_candidates, status.pending_candidates, status.screened_out_candidates) == (1, 2, 2)


def test_exp_pr_overlay_trials_ingestion_v3_migration_and_historical_infra(tmp_path, capsys):
    """Lock mindie-pr-overlay-trials/1 parsing, SQLite v3->v4 migration, and historical infra reclassification."""
    import sqlite3 as _sqlite3

    from mindie_agent.exp.evaluator import parse_pr_ab_trials

    # (a) Direct mindie-pr-overlay-trials/1 container parsing
    pr_overlay = {
        "trials": {
            "schema": "mindie-pr-overlay-trials/1",
            "status": "completed",
            "differences": {
                "pairs": [
                    {
                        "pair_index": i,
                        "order": "AB" if i % 2 == 0 else "BA",
                        "status": "paired",
                        "baseline_metric": 10.0,
                        "candidate_metric": 8.0,
                        "baseline_artifact_sha256": "a" * 64,
                        "candidate_artifact_sha256": "b" * 64,
                    }
                    for i in range(6)
                ],
            },
        },
    }
    parsed = parse_pr_ab_trials(pr_overlay)
    assert len(parsed) == 6
    assert all(row.baseline_metric == 10.0 and row.candidate_metric == 8.0 for row in parsed)

    # (b) Live SQLite v3 -> v4 migration + below_baseline screened_out import
    ledger = ExperimentLedger(tmp_path / "v3_mig.sqlite3", data_home=tmp_path / "data")
    ledger.init_campaign("mig-camp", goal="latency", metric_name="tpot_ms", direction="minimize")
    with _sqlite3.connect(ledger.db_path) as conn:
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    screen_file = tmp_path / "screen_below.json"
    screen_file.write_text(
        json.dumps({
            "schema_version": "sim-screen-result/1",
            "metric_name": "tpot_ms",
            "direction": "minimize",
            "unit": "ms",
            "candidates": [{
                "candidate_id": "cand-below-base",
                "config_key": "cand-below-base",
                "status": "screened_out",
                "hbm_feasible": True,
                "predicted_metric": 110.0,
                "reject_reason": "below_baseline",
                "infra_error_reason": None,
            }],
        }),
        encoding="utf-8",
    )
    code, imported = run_exp(capsys, ledger, "screen-import", "--campaign", "mig-camp", "--screen-file", str(screen_file))
    assert code == 0 and imported["payload"]["imported_total"] == 1
    with _sqlite3.connect(ledger.db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 4

    # (c) Stored historical refuted row with nested SSH evidence_intents reclassifies as infra_failed
    ledger.record_experiment("mig-camp", exp_id="exp-hist-ssh", hypothesis="ssh test", fingerprint=fingerprint("src1", "cfg-ssh"))
    with _sqlite3.connect(ledger.db_path) as conn:
        conn.execute(
            "UPDATE experiments SET verdict = 'refuted' WHERE campaign_id = ? AND exp_id = ?",
            ("mig-camp", "exp-hist-ssh"),
        )
        conn.execute(
            """
            INSERT INTO evidence_intents (campaign_id, exp_id, ordinal, ref_json, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "mig-camp",
                "exp-hist-ssh",
                0,
                json.dumps({"kind": "exp_evidence"}),
                json.dumps({"failure_evidence": {"logs": [{"stderr": "SSH connection reset by peer"}]}}),
            ),
        )
        conn.commit()
    st = ledger.get_campaign_status("mig-camp")
    assert st.stagnation.infra_failure_count == 1
    assert st.stagnation.stalled_count == 0
