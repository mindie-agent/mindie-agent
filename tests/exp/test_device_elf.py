# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""The existing experiment ledger must re-read device proof on every promotion."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.artifacts import (
    RunArtifactRef,
    register_run_artifact,
    resolve_run_manifest_path,
)
from mindie_agent.core.outcome import MindieCoreError
from mindie_agent.core.sqlite import open_database
from mindie_agent.exp.api import EXP_RECORD_SCHEMA, ExperimentFingerprint, TrialMeasurement
from mindie_agent.exp.ledger import (
    EvidenceIntent,
    ExperimentLedger,
    ExperimentNotFoundError,
    bind_device_verifier,
)
from mindie_agent.integrations.kernel_bridge import read_bundle, verify_device_runs

from kernel.records import SOURCE, digest, run

BASELINE = "sha256:" + digest(b"reference")
FP = ExperimentFingerprint("sha256:" + SOURCE, "a" * 40, False, "ep1")
RUNS = tuple(f"run-{i}" for i in range(6))


def _record(ledger: ExperimentLedger, folder: Path, *, same_source=False, omit=(), stale=False,
            device_required=True, host_required=False, include_physics=True):
    baseline = FP.source_digest if same_source else BASELINE
    trials = []
    evidence = []
    for i, name in enumerate(RUNS):
        case = run(name, tick=i * 100_000)
        if stale and i == 5:
            windows = list(case.log.windows)
            windows[2] = replace(windows[2], key=replace(windows[2].key, graph_generation=1))
            case = replace(case, log=replace(case.log, windows=tuple(windows)))
        device = read_bundle(case.write(folder / name, include_physics=include_physics))
        if name not in omit:
            evidence.extend(EvidenceIntent(x.ref) for x in device)
        trials.append(TrialMeasurement(
            i+1, "AB" if i%2 == 0 else "BA", 100.0, 120.0,
            baseline_evidence_sha256=digest(f"control-{i}".encode()), candidate_evidence_sha256=digest(case.csv),
            baseline_source_digest=baseline, candidate_source_digest=FP.source_digest, candidate_id="target",
            config_key=FP.config_key, workload_id="decode", metric_name="throughput_tok_s", direction="maximize",
            unit="tok/s", baseline_run_id=f"baseline-{i}", candidate_run_id=name,
        ))
    raw = json.dumps({"schema_version": EXP_RECORD_SCHEMA, "trials": [asdict(t) for t in trials]}).encode()
    ref = RunArtifactRef("exp_evidence", EXP_RECORD_SCHEMA, str(ledger.evidence_path(digest(raw))), digest(raw), "")
    return ledger.record_experiment(
        "mk", exp_id="target", hypothesis="reduce launches", fingerprint=FP, trials=trials, run_ids=RUNS,
        oracle_passed=True, compile_ok=True, generalization_ok=True, baseline_source_digest=baseline,
        workload_id="decode", evidence=(EvidenceIntent(ref, raw), *evidence),
        require_device_elf=device_required, require_loaded_so=host_required,
        build_purpose="release",
    )


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[ExperimentLedger]:
    db = ExperimentLedger(tmp_path / "ledger.sqlite3")
    db.init_campaign("mk")
    with bind_device_verifier(verify_device_runs):
        yield db


def test_sealed_evidence_requires_verifier_on_reopen(tmp_path: Path, capsys):
    db = ExperimentLedger(tmp_path / "ledger.sqlite3")
    db.init_campaign("mk")
    with pytest.raises(ValueError, match="bind_device_verifier"):
        _record(db, tmp_path)
    with bind_device_verifier(verify_device_runs):
        _record(db, tmp_path)
    reopened = ExperimentLedger(db.db_path)
    assert not reopened.verify_experiment("mk", "target").verified
    with pytest.raises(MindieCoreError, match="device_elf"):
        reopened.select_experiment("mk", "target")
    args = ["exp", "verify", "--campaign", "mk", "--exp-id", "target", "--ledger", str(db.db_path), "--json"]
    assert main(args) == 0
    verified = json.loads(capsys.readouterr().out)["payload"]
    assert verified["artifacts_verified"] == 49 and not verified["loaded_so_verified"]
    assert not reopened.verify_experiment("mk", "target").verified  # CLI binding was scoped.
    (tmp_path / RUNS[-1] / "op_summary.csv").write_bytes(b"")
    assert main(args) != 0
    assert json.loads(capsys.readouterr().out)["payload"]["artifact_mismatches"]


def test_cannot_remove_device_requirement_by_losing_manifest_and_intents(ledger: ExperimentLedger, tmp_path: Path):
    _record(ledger, tmp_path)
    resolve_run_manifest_path("target", campaign_id="mk", data_home=ledger.data_home).unlink()
    assert ledger.verify_experiment("mk", "target").device_elf_verified
    conn = open_database(ledger.db_path)
    assert conn is not None
    with closing(conn):
        conn.execute("DELETE FROM evidence_intents WHERE json_extract(ref_json, '$.kind') != 'exp_evidence'")
        conn.commit()
    assert "changed device evidence" in ledger.verify_experiment("mk", "target").problems[0]
    with pytest.raises(MindieCoreError, match="device_elf"):
        ledger.select_experiment("mk", "target")


def test_record_verify_promote_and_reverify_device_bytes(ledger: ExperimentLedger, tmp_path: Path):
    result = _record(ledger, tmp_path)
    assert result.record.gate_verdict.verdict == "supported"
    verdict = ledger.verify_experiment("mk", "target")
    assert verdict.verified and verdict.device_elf_verified
    assert verdict.device and len(verdict.device.matches) == 36
    assert not verdict.loaded_so_verified
    assert not ledger.verify_experiment("mk", "target", require_loaded_so=True).verified
    assert ledger.select_experiment("mk", "target", require_device_elf=True).exp_id == "target"
    path = tmp_path / RUNS[-1] / "11.elf"
    path.write_bytes((path.parent / "18.elf").read_bytes())
    reopened = ExperimentLedger(ledger.db_path)
    invalid = reopened.verify_experiment("mk", "target")
    assert not invalid.verified and not invalid.device_elf_verified
    with pytest.raises(MindieCoreError, match="verification"):
        reopened.select_experiment("mk", "target")


def test_missing_run_stale_graph_or_host_proof_blocks_atomic_record(ledger: ExperimentLedger, tmp_path: Path):
    with pytest.raises(ValueError, match="fail_below_silicon_bar.*reject_serial_megakernel"):
        _record(ledger, tmp_path, include_physics=False)
    with pytest.raises(ValueError, match="every candidate run"):
        _record(ledger, tmp_path, omit=RUNS[1:])
    with pytest.raises(ValueError, match="every candidate run"):
        _record(ledger, tmp_path, omit=RUNS)
    with pytest.raises(ValueError, match="stale_graph_gen"):
        _record(ledger, tmp_path, device_required=False, stale=True)
    with pytest.raises(ValueError, match="worker load"):
        _record(ledger, tmp_path, host_required=True)
    with pytest.raises(ExperimentNotFoundError):
        ledger.verify_experiment("mk", "target")


def test_physics_is_sealed_and_rechecked_before_promotion(ledger: ExperimentLedger, tmp_path: Path):
    _record(ledger, tmp_path)
    verified = ledger.verify_experiment("mk", "target")
    assert verified.verified and verified.device
    assert len(verified.device.physics) == len(RUNS) and not verified.device.physics_failures
    path = tmp_path / RUNS[-1] / "physics.json"
    changed = json.loads(path.read_bytes())
    changed["regions"][0]["schedules"].pop()
    path.write_text(json.dumps(changed))
    reopened = ExperimentLedger(ledger.db_path)
    assert not reopened.verify_experiment("mk", "target").verified
    with pytest.raises(MindieCoreError, match="verification"):
        reopened.select_experiment("mk", "target")


def test_non_device_experiment_is_unchanged_and_cannot_claim_device(ledger: ExperimentLedger, tmp_path: Path):
    _record(ledger, tmp_path, device_required=False, omit=RUNS)
    result = ledger.verify_experiment("mk", "target")
    assert result.verified and not result.device_elf_verified
    assert not ledger.verify_experiment("mk", "target", require_device_elf=True).verified
    with pytest.raises(MindieCoreError, match="device_elf"):
        ledger.select_experiment("mk", "target", require_device_elf=True)


def test_same_source_ab_is_never_a_device_promotion(ledger: ExperimentLedger, tmp_path: Path):
    result = _record(ledger, tmp_path, same_source=True)
    assert result.record.gate_verdict.verdict != "supported"
    assert not ledger.verify_experiment("mk", "target").verified
    with pytest.raises(MindieCoreError, match="verification"):
        ledger.select_experiment("mk", "target")


def test_manifest_route_also_seals_and_checks_device_runs(ledger: ExperimentLedger, tmp_path: Path):
    for i, name in enumerate(RUNS):
        for item in read_bundle(run(name, tick=i * 100_000).write(tmp_path / name, include_physics=True)):
            register_run_artifact("target", item.ref, campaign_id="mk", data_home=ledger.data_home)
        if i == 0:
            with pytest.raises(ValueError, match="every candidate run"):
                _record(ledger, tmp_path, omit=RUNS, device_required=False)
    _record(ledger, tmp_path, omit=RUNS, device_required=False)
    result = ledger.verify_experiment("mk", "target")
    assert result.verified and result.device_elf_verified
    assert _record(ledger, tmp_path, omit=RUNS, device_required=False).record == result.record
    assert len(ledger.list_experiments("mk")) == 1


def test_reopened_record_uses_persisted_manifest_namespace(tmp_path: Path):
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", data_home=tmp_path / "other")
    ledger.init_campaign("mk")
    for item in read_bundle(run(RUNS[0]).write(tmp_path / RUNS[0])):
        register_run_artifact("target", item.ref, campaign_id="mk", data_home=ledger.data_home)
    with bind_device_verifier(verify_device_runs), pytest.raises(ValueError, match="every candidate run"):
        ExperimentLedger(ledger.db_path).record_experiment(
            "mk", exp_id="target", hypothesis="check persisted home", fingerprint=FP, run_ids=RUNS,
        )
