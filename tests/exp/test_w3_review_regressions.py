# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for exp/ledger.py."""

from __future__ import annotations

import ast
import hashlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.core.api import PreconditionError
from mindie_agent.exp import ledger as l
from mindie_agent.exp.api import (
    ExperimentFingerprint,
    ScreenCandidateRecord,
    ScreenResultRecord,
    TrialMeasurement,
)
from mindie_agent.integrations.api import SimScreenEntry, SimScreenResult


@pytest.mark.tier1
def test_w3_ledger_fingerprint_and_supersede(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite3"
    prog_path = tmp_path / "PROGRESS.md"
    ledger = l.ExperimentLedger(db_path, progress_path=prog_path)
    ledger.init_campaign("audit", direction="maximize", min_speedup_ratio=1.05, noise_margin=0.01)

    fp = ExperimentFingerprint(
        "sha256:" + hashlib.sha256(b"src").hexdigest(),
        hashlib.sha1(b"head").hexdigest(),
        True,
        "k",
        untracked_files=7,
        submodules=2,
    )
    ledger.record_experiment(
        "audit",
        exp_id="orig",
        hypothesis="h1",
        fingerprint=fp,
        trials=(TrialMeasurement(1, "AB", 100.0, 120.0), TrialMeasurement(2, "BA", 100.0, 120.0)),
    )

    # 1. untracked_files & submodules must round-trip faithfully.
    stored = ledger.list_experiments("audit")[0].fingerprint
    assert (stored.untracked_files, stored.submodules) == (7, 2)

    # 2. Superseding orig with a refuted correction removes orig from best_supported.
    ledger.record_experiment(
        "audit",
        exp_id="fix",
        hypothesis="rerun",
        fingerprint=fp,
        supersedes_exp_id="orig",
        oracle_passed=False,
    )
    assert ledger.get_campaign_status("audit").best_supported is None


@pytest.mark.tier1
def test_unreadable_progress_preserves_recovery_and_commits_experiment(tmp_path: Path) -> None:
    progress = tmp_path / "PROGRESS.md"
    ledger = l.ExperimentLedger(tmp_path / "ledger.sqlite3", progress_path=progress)
    ledger.init_campaign("audit")
    template = progress.read_bytes()
    original = template.replace(b"_None_", b"- job_id=job-pending host=worker.example")
    assert original != template
    progress.write_bytes(original)
    if sys.platform == "win32" or os.geteuid() == 0:
        # Deny the read with an actual directory at the file path when mode bits cannot do so.
        progress.unlink()
        progress.mkdir()
        (progress / "recovery.txt").write_bytes(original)
        preserved = progress / "recovery.txt"
    else:
        progress.chmod(0o000)
        preserved = progress
    try:
        receipt = ledger.record_experiment(
            "audit", exp_id="retry", hypothesis="measure throughput",
            fingerprint=ExperimentFingerprint("sha256:" + "a" * 64, "b" * 40, False, "k"),
        )
    finally:
        if preserved == progress:
            progress.chmod(0o600)
    assert receipt.progress_unconfirmed
    assert receipt.progress_path == str(progress)
    assert (receipt.progress_warning or "").startswith("PROGRESS.md write failed:")
    assert preserved.read_bytes() == original
    [stored] = ledger.list_experiments("audit")
    assert stored.exp_id == "retry"


@pytest.mark.tier1
def test_fingerprint_rejects_real_truncated_git_diff(git_repo: tuple[Path, str]) -> None:
    repo, head = git_repo
    clean = l.build_experiment_fingerprint(repo, config_key="k", env={})
    assert clean.git_head == head and clean.dirty is False
    source = repo / "kernel.py"
    source.write_text("# changed\n", encoding="utf-8")
    dirty = l.build_experiment_fingerprint(repo, config_key="k", env={})
    assert dirty.git_head == head and dirty.dirty is True
    assert dirty.source_digest != clean.source_digest

    with source.open("w", encoding="utf-8") as file:
        line = "#" + "x" * 1022 + "\n"
        for _ in range(33):
            file.write(line * 1024)
    with pytest.raises(PreconditionError, match="git diff HEAD output exceeded capture limit") as caught:
        l.build_experiment_fingerprint(repo, config_key="k", env={})
    assert caught.value.error_code == "FINGERPRINT_OUTPUT_TRUNCATED"


@pytest.mark.tier0
def test_w3_exp_layering_and_structural_screen_result_decoupling(tmp_path: Path) -> None:
    """Ensure `exp` has zero imports of `cli` or `bridges` while accepting SimScreenResult structurally."""
    exp_dir = Path(__file__).resolve().parents[2] / "mindie_agent" / "exp"
    for py_path in sorted(exp_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            else:
                continue
            for target in targets:
                assert not target.startswith("mindie_agent.cli"), f"{py_path} imports {target}"
                assert not target.startswith(("mindie_agent.bridges", "mindie_agent.integrations")), (
                    f"{py_path} imports {target}"
                )

    # 1. Both live bridges.api.SimScreenResult and exp.api.ScreenResultRecord validate identically.
    bridge_obj = SimScreenResult(
        metric_name="throughput_tok_s",
        direction="maximize",
        baseline_metric=100.0,
        candidates=(
            SimScreenEntry(
                candidate_id="c-bridge",
                status="pass",
                hbm_feasible=True,
                predicted_metric=125.0,
            ),
            SimScreenEntry(
                candidate_id="c-pending",
                status="pending",
                hbm_feasible=None,
                predicted_metric=None,
                infra_error_reason="timeout: remote sim",
            ),
        ),
    )
    parsed_bridge, meta_bridge = l.validate_screen_result_payload(bridge_obj)
    assert isinstance(parsed_bridge, ScreenResultRecord)
    assert len(parsed_bridge.candidates) == 2
    assert meta_bridge["c-bridge"] == (None, "c-bridge")

    native_obj = ScreenResultRecord(
        candidates=(
            ScreenCandidateRecord(
                candidate_id="c-native",
                status="screened_out",
                hbm_feasible=False,
                predicted_metric=None,
                reject_reason="hbm_oom",
            ),
        )
    )
    parsed_native, _ = l.validate_screen_result_payload(native_obj)
    assert parsed_native == native_obj

    with pytest.raises(ValueError, match="schema_version"):
        l.validate_screen_result_payload(replace(bridge_obj, schema_version="sim-screen-result/99"))

    # JSON inputs can reach the coercion boundary with states the typed constructor rejects.
    with pytest.raises(ValueError, match="infra error must stay pending"):
        l.validate_screen_result_payload({
            "schema_version": "sim-screen-result/1",
            "candidates": [{
                "candidate_id": "c-bad", "status": "screened_out",
                "hbm_feasible": False, "infra_error_reason": "transport closed",
            }],
        })

    with pytest.raises(ValueError, match="finite"):
        replace(bridge_obj.candidates[0], predicted_metric=float("nan"))

    # 3. Ledger import still accepts live SimScreenResult seamlessly.
    ledger = l.ExperimentLedger(tmp_path / "exp-decoupled.sqlite3")
    ledger.init_campaign("decoupled")
    summary = ledger.import_screen_result("decoupled", bridge_obj)
    assert summary.queued_count == 1
    assert summary.pending_preserved_count == 1


@pytest.mark.tier1
def test_rc1_patrol_001_infra_failed_record_preserves_screened_out_state(tmp_path: Path) -> None:
    """RC1-PATROL-001: 0-trial infra_failed record must NEVER promote screened_out -> measured."""
    db_path = tmp_path / "rc1-patrol-001.sqlite3"
    ledger = l.ExperimentLedger(db_path)
    ledger.init_campaign("rc1-guard", direction="maximize", min_speedup_ratio=1.05, noise_margin=0.01)

    screen = ScreenResultRecord(
        candidates=(
            ScreenCandidateRecord(
                candidate_id="cand-oom-1",
                status="screened_out",
                hbm_feasible=False,
                predicted_metric=None,
                reject_reason="hbm_exceeded_64gb",
            ),
        )
    )
    imported = ledger.import_screen_result("rc1-guard", screen)
    assert imported.screened_out_count == 1

    fp = ExperimentFingerprint(
        "sha256:" + hashlib.sha256(b"src-oom").hexdigest(),
        hashlib.sha1(b"head-oom").hexdigest(),
        False,
        "cand-oom-1",
    )

    # Pre-condition: gate blocks screened_out candidate before any record.
    before = ledger.check_presubmit_gate(
        "rc1-guard",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        candidate_id="cand-oom-1",
    )
    assert before.decision == "screened_out"

    # Recording an infra_failed attempt with 0 trials MUST NOT flip screen_state to 'measured'.
    rec = ledger.record_experiment(
        "rc1-guard",
        exp_id="exp-infra-fail-0",
        hypothesis="infra failure before measurement",
        fingerprint=fp,
        candidate_id="cand-oom-1",
        run_status="infra_failed",
        trials=(),
    )
    assert rec.record.screen_state == "screened_out"

    # Gate/propose MUST STILL return screened_out (not bypassed to submit)!
    after = ledger.check_presubmit_gate(
        "rc1-guard",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        candidate_id="cand-oom-1",
    )
    assert after.decision == "screened_out"
    status = ledger.get_campaign_status("rc1-guard")
    assert status.screened_out_candidates == 1

    # Even a completed record with 0 trials must not promote screened_out -> measured.
    ledger.record_experiment(
        "rc1-guard",
        exp_id="exp-zero-trials",
        hypothesis="no trial data",
        fingerprint=fp,
        candidate_id="cand-oom-1",
        run_status="completed",
        trials=(),
    )
    after_zero = ledger.check_presubmit_gate(
        "rc1-guard",
        source_digest=fp.source_digest,
        config_key=fp.config_key,
        candidate_id="cand-oom-1",
    )
    assert after_zero.decision == "screened_out"

    # An unrelated completed record cannot overwrite the proved OOM state.
    real_rec = ledger.record_experiment(
        "rc1-guard",
        exp_id="exp-real-measured",
        hypothesis="explicit forced real measurement",
        fingerprint=fp,
        candidate_id="cand-oom-1",
        run_status="completed",
        trials=(
            TrialMeasurement(1, "AB", 100.0, 120.0),
            TrialMeasurement(2, "BA", 100.0, 122.0),
        ),
    )
    assert real_rec.record.screen_state == "screened_out"
    assert ledger.get_campaign_status("rc1-guard").screened_out_candidates == 1


@pytest.mark.tier1
def test_exp_ledger_clean_wal_readonly_in_chmod_0555_dir_creates_zero_sidecars(
    tmp_path: Path,
) -> None:
    ro_dir = tmp_path / "exp_ro"
    ro_dir.mkdir()
    db_path = ro_dir / "exp-ledger.sqlite3"
    progress_path = tmp_path / "PROGRESS.md"
    # Some SQLite builds leave an empty WAL and SHM after the last writer closes.
    # Establish the clean, closed input independently of the read-only operation.
    source = tmp_path / db_path.name
    ledger_init = l.ExperimentLedger(source, progress_path=progress_path, data_home=tmp_path)
    ledger_init.init_campaign("ro-camp")
    wal = source.with_name(source.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    source.rename(db_path)
    assert set(ro_dir.iterdir()) == {db_path}
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        os.chmod(ro_dir, 0o555)
    try:
        status = l.ExperimentLedger(db_path, progress_path=progress_path, data_home=tmp_path).get_campaign_status("ro-camp")
        assert status.campaign.campaign_id == "ro-camp"
        assert set(ro_dir.iterdir()) == {db_path}
    finally:
        os.chmod(ro_dir, 0o755)

