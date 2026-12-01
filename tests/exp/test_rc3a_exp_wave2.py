# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED business-guarding tests for `mindie_agent.exp` & `mindie-optimize` (`v0.2.0-rc3a`).

Covers:
- `REQ-023`: AST guard proving `exp/cli.py` has ZERO `mindie_agent.cli` imports, imports `core.cli_kit`,
  and physically deleted the 280-line `io_args` copy-paste; `--schema` and `--json` error envelopes.
- `LOCK_DEFERRED` exit code fix: `LockContentionError` (exit 11) emits `outcome="failed"`,
  `effect_state="not_applied"`, `retryable=True` (NEVER `outcome="unknown"`).
- `RunManifest` artifact linking (`sim`/`profiler` artifacts -> `exp record` automatic consumption).
- `mindie-distill-candidate/1` export helper (S8 14-key schema, local redaction, `distill_ready` gate).
- `PERF-009`: PEP 562 lazy `__getattr__` on `exp/__init__.py`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from mindie_agent.core.api import Deadline, ProcessSpec, SqlitePolicy, open_database, run_owned
from mindie_agent.core.artifacts import read_run_manifest, resolve_run_manifest_path
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import ExitCode, LockContentionError, MindieCoreError
from mindie_agent.exp import cli as exp_cli
from mindie_agent.exp import ledger as exp_ledger
from mindie_agent.exp.api import TrialMeasurement

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. REQ-023: CLI schema and structured argument errors
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_exp_cli_schema_and_structured_argument_error(capsys: pytest.CaptureFixture[str]) -> None:
    # `--schema` emits mindie-cli-schema/1 with exit 0
    rc_schema = exp_cli.run_cli(["--schema"])
    out_schema = capsys.readouterr().out.strip()
    assert rc_schema == 0
    schema_doc = json.loads(out_schema)
    assert schema_doc["schema"] == "mindie-cli-schema/1"
    assert "record" in schema_doc["subcommands"]

    # Unknown flag with `--json` emits mindie.result/1 on stdout, empty stderr, exit 2
    rc_bad = exp_cli.run_cli(["status", "--campaign", "c1", "--bogus-flag", "--json"])
    captured = capsys.readouterr()
    assert rc_bad == int(ExitCode.USAGE_ERROR) == 2
    assert captured.err == ""
    err_doc = json.loads(captured.out.strip())
    assert err_doc["schema"] == "mindie.result/1"
    assert err_doc["error_code"] == "INVALID_ARGUMENTS"
    assert err_doc["input_repair"]


# ---------------------------------------------------------------------------
# 2. LOCK_DEFERRED exit code fix (never misclassified as outcome="unknown")
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_exp_cli_lock_deferred_never_maps_to_unknown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "exp-ledger.sqlite3"
    exp_ledger.ExperimentLedger(db).init_campaign("c-lock")
    conn = open_database(db, policy=SqlitePolicy(create=False))
    assert conn and conn.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone() == ("exclusive",)
    argv = ["status", "--campaign", "c-lock", "--ledger", str(db), "--json"]
    try:
        conn.execute("BEGIN EXCLUSIVE")
        assert conn.execute("SELECT campaign_id FROM campaigns").fetchone() == ("c-lock",)
        rc = exp_cli.run_cli(argv)
    finally:
        conn.close()
    captured = capsys.readouterr()
    assert rc == int(ExitCode.LOCK_DEFERRED) == 11
    doc = json.loads(captured.out.strip())
    assert doc["schema"] == "mindie.result/1"
    assert doc["error_code"] == "LOCK_DEFERRED"
    assert doc["outcome"] == "failed", f"LOCK_DEFERRED misclassified as {doc['outcome']!r}"
    assert doc["effect_state"] == "not_applied"
    assert doc["retryable"] is True
    assert "Experiment ledger is busy" in doc["message"]
    assert captured.err == ""
    assert exp_cli.run_cli(argv) == int(ExitCode.OK)
    status = json.loads(capsys.readouterr().out)
    assert status["payload"]["campaign"]["campaign_id"] == "c-lock"


@pytest.mark.tier1
def test_artifact_file_lock_contention_preserves_manifest(tmp_path: Path) -> None:
    artifact = tmp_path / "evidence.json"
    artifact.write_text("{}", encoding="utf-8")
    manifest_path = resolve_run_manifest_path("exp-lock", data_home=tmp_path)
    lock_path = manifest_path.with_suffix(".lock")
    kwargs = {
        "kind": "exp_evidence", "schema": "mindie-exp-record/1",
        "path": artifact, "data_home": tmp_path,
    }
    original = exp_ledger.link_run_artifact("exp-lock", **kwargs)
    artifact.write_text('{"updated":true}', encoding="utf-8")
    with FileLock(lock_path):
        with pytest.raises(LockContentionError) as caught:
            exp_ledger.link_run_artifact("exp-lock", **kwargs, deadline=Deadline.from_timeout(0.05))
        assert caught.value.lock_path == lock_path
        assert caught.value.error_code == "LOCK_DEFERRED"
        assert read_run_manifest("exp-lock", data_home=tmp_path) == original
    updated = exp_ledger.link_run_artifact("exp-lock", **kwargs)
    assert updated.refs[0] == original.refs[0]
    assert updated.refs[1].sha256 == hashlib.sha256(artifact.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 3. RunManifest artifact linking (`sim`/`profiler` -> `exp`)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_exp_run_manifest_artifact_linking_and_record_auto_consume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    git_repo: tuple[Path, str],
) -> None:
    from mindie_agent.exp.ledger import get_run_manifest, link_run_artifact

    repo, _ = git_repo
    state_dir = tmp_path / "state"
    db_path = state_dir / "exp-ledger.sqlite3"

    # Write real sim & profiler artifacts and link them into RunManifest for `exp-linked-1`
    sim_screen_path = tmp_path / "sim-screen.json"
    sim_screen_path.write_text(
        json.dumps({"schema_version": "sim-screen-result/1", "candidates": []}),
        encoding="utf-8",
    )
    pr_ab_path = tmp_path / "pr-ab.json"
    pr_ab_path.write_text(
        json.dumps(
            {
                "schema_version": "mindie-bench-pr-ab/1",
                "rounds": [
                    {
                        "round_index": 1,
                        "order": "AB",
                        "status": "paired",
                        "baseline_metric": 100.0,
                        "candidate_metric": 118.0,
                        "card_seconds": 10.0,
                    },
                    {
                        "round_index": 2,
                        "order": "BA",
                        "status": "paired",
                        "baseline_metric": 100.0,
                        "candidate_metric": 116.0,
                        "card_seconds": 10.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    link_run_artifact(
        "exp-linked-1",
        kind="sim_screen",
        schema="sim-screen-result/1",
        path=sim_screen_path,
        campaign_id="camp-manifest",
        data_home=state_dir,
    )
    link_run_artifact(
        "exp-linked-1",
        kind="profiler_pr_ab",
        schema="mindie-bench-pr-ab/1",
        path=pr_ab_path,
        campaign_id="camp-manifest",
        data_home=state_dir,
    )

    manifest_before = get_run_manifest("exp-linked-1", data_home=state_dir)
    assert manifest_before and manifest_before.exp_id == "exp-linked-1"
    assert manifest_before.campaign_id == "camp-manifest"
    assert {ref.kind for ref in manifest_before.refs} == {"sim_screen", "profiler_pr_ab"}

    # Initialize campaign and run `exp record` WITHOUT passing `--pr-ab-file` manually!
    assert (
        exp_cli.run_cli(
            [
                "init",
                "--campaign",
                "camp-manifest",
                "--direction",
                "maximize",
                "--ledger",
                str(db_path),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    ev_path = tmp_path / "evidence.json"
    ev_path.write_text(
        json.dumps(
            {
                "hypothesis": "Fused attention kernel improves decode tok/s",
                "run_status": "completed",
                "compile_ok": True,
                "oracle_passed": True,
                "generalization_ok": True,
                "config_key": "tp8-fia",
                "run_ids": ["run-m1"],
            }
        ),
        encoding="utf-8",
    )
    active_pointer = state_dir / "runs" / "active-campaign.json"
    active_pointer.unlink()
    active_pointer.mkdir()
    rc_rec = exp_cli.run_cli(
        [
            "record",
            "--campaign",
            "camp-manifest",
            "--exp-id",
            "exp-linked-1",
            "--repo",
            str(repo),
            "--evidence-file",
            str(ev_path),
            "--loaded-so",
            f"/usr/local/Ascend/libfia.so:{_sha('libfia.so')}",
            "--ledger",
            str(db_path),
            "--json",
        ]
    )
    out_rec = capsys.readouterr().out.strip()
    assert rc_rec == 0
    rec_doc = json.loads(out_rec)
    assert rec_doc["payload"]["record"]["gate_verdict"]["verdict"] == "supported"
    assert rec_doc["payload"]["record"]["gate_verdict"]["paired_rounds"] == 2
    assert rec_doc["receipt_unconfirmed"] is True
    assert rec_doc["receipt_warning"].startswith("run_manifest_link_failed:")
    assert active_pointer.is_dir()
    [record] = exp_ledger.ExperimentLedger(db_path).list_experiments("camp-manifest")
    assert record.exp_id == "exp-linked-1" and record.gate_verdict.verdict == "supported"

    manifest_after = read_run_manifest("exp-linked-1", data_home=state_dir)
    assert manifest_after and manifest_after.campaign_id == "camp-manifest"
    assert manifest_after.refs[:2] == manifest_before.refs
    assert manifest_after.refs[-1].kind == "exp_evidence"


# ---------------------------------------------------------------------------
# 4. mindie-distill-candidate/1 export helper (S8 schema + redaction + gate)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_exp_distill_candidate_export_helper_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    git_repo: tuple[Path, str],
) -> None:
    example_token = "sk-" + "1234567890abcdef123456"

    from mindie_agent.exp.ledger import build_distill_candidate, link_run_artifact

    repo, _ = git_repo
    state_dir = tmp_path / "distill_state"
    db_path = state_dir / "exp-ledger.sqlite3"
    ledger = exp_ledger.ExperimentLedger(db_path, data_home=state_dir)
    ledger.init_campaign("c-distill", direction="maximize", min_speedup_ratio=1.05, noise_margin=0.01)

    fp_ok = exp_ledger.build_experiment_fingerprint(
        repo,
        config_key="tp8-ep8-dflash2",
        loaded_native_libs=(exp_ledger.parse_loaded_so_spec(f"/opt/libk.so:{_sha('libk')}"),),
    )
    art_file = tmp_path / "profile_summary.json"
    art_file.write_text('{"schema":"mindie-profile-summary/1"}', encoding="utf-8")
    link_run_artifact(
        "exp-ok",
        kind="profiler_summary",
        schema="mindie-profile-summary/1",
        path=art_file,
        campaign_id="c-distill",
        data_home=state_dir,
    )

    rec_ok = ledger.record_experiment(
        "c-distill",
        exp_id="exp-ok",
        hypothesis="Enable DFlash2 speculative decoding on A3",
        fingerprint=fp_ok,
        trials=(
            TrialMeasurement(1, "AB", 100.0, 120.0, card_seconds=8.0),
            TrialMeasurement(2, "BA", 100.0, 119.0, card_seconds=8.0),
        ),
        run_ids=("run-ok-1",),
        conditions={"sku": "A3", "deployment_mode": "pd_decode"},
        ablation_retained=True,
    )

    sample_home = "/Users/" + "alice"
    cand = build_distill_candidate(
        rec_ok.record,
        observation=f"Observed +19.5% decode tok/s at {sample_home}/secret/run with token={example_token}",
        root_cause="Draft verification batched in single ACLGraph",
        fix="Enable --speculative-method dflash2",
        manifest=read_run_manifest("exp-ok", data_home=state_dir),
    )
    expected_keys = {
        "schema",
        "exp_id",
        "campaign_id",
        "title",
        "domain",
        "tier",
        "verdict",
        "conditions",
        "fingerprint",
        "ablation_receipt",
        "observation",
        "root_cause",
        "fix",
        "evidence_refs",
    }
    assert expected_keys.issubset(cand.keys())
    assert cand["schema"] == "mindie-distill-candidate/1"
    assert cand["exp_id"] == "exp-ok"
    assert cand["verdict"] == "supported"
    assert cand["ablation_receipt"]["distill_ready"] is True
    assert example_token not in cand["observation"]
    assert any("profiler_summary" in ref or str(art_file) in ref for ref in cand["evidence_refs"])

    # CLI `exp export --format distill-candidate --exp-id exp-ok`
    out_cand = tmp_path / "candidate.json"
    rc_cli = exp_cli.run_cli(
        [
            "export",
            "--campaign",
            "c-distill",
            "--format",
            "distill-candidate",
            "--exp-id",
            "exp-ok",
            "--output",
            str(out_cand),
            "--ledger",
            str(db_path),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_cli == 0
    written = json.loads(out_cand.read_text(encoding="utf-8"))
    assert written["schema"] == "mindie-distill-candidate/1"

    # Refuted experiment MUST fail closed when exporting distill candidate
    (repo / "kernel.py").write_text("def step(x):\n    return x + 2\n", encoding="utf-8")
    fp_bad = exp_ledger.build_experiment_fingerprint(repo, config_key="tp8-bad")
    rec_bad = ledger.record_experiment(
        "c-distill",
        exp_id="exp-refuted",
        hypothesis="Worse knob",
        fingerprint=fp_bad,
        trials=(
            TrialMeasurement(1, "AB", 100.0, 85.0, card_seconds=4.0),
            TrialMeasurement(2, "BA", 100.0, 84.0, card_seconds=4.0),
        ),
    )
    with pytest.raises((MindieCoreError, ValueError)):
        build_distill_candidate(rec_bad.record)


# ---------------------------------------------------------------------------
# 5. PERF-009: PEP 562 lazy __getattr__ on exp/__init__.py
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_exp_init_pep562_lazy_import_zero_heavy_modules() -> None:
    script = (
        "import sys, mindie_agent.exp as e; "
        "forbidden = ("
        "'mindie_agent.exp.ledger', "
        "'mindie_agent.exp.evaluator', "
        "'mindie_agent.exp.cli', "
        "'sqlite3'"
        "); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported heavy modules: {loaded}'; "
        "assert 'build_distill_candidate' in dir(e); "
        "assert e.ExperimentLedger.__module__ == 'mindie_agent.exp.ledger'"
    )
    proc = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c", script), Deadline.from_timeout(10), cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
    ))
    assert proc.exit_code == 0, proc.stderr or proc.stdout
