# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for mindie_agent.workflows frozen API and resumable CampaignKernel."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import DrvFSUnsupportedError, ExitCode
from mindie_agent.workflows import api as wf_api
from mindie_agent.workflows.api import (
    ArtifactRecord,
    CalibrationBundleManifest,
    CalibrationSimAlignment,
    CampaignLockedError,
    CampaignSpec,
    CampaignState,
    CampaignSummary,
    FailureClass,
    ModelBlueprint,
    ReconcileRequest,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitRecord,
    UnitState,
    WorkflowRegistry,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    abort_campaign,
    compute_idempotency_key,
    enforce_generation_retention,
    inspect_campaign,
    list_campaigns,
    reconcile_unit,
    status_campaign,
)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    """Return relative-path -> (size, mtime_ns) snapshot for zero-write assertions.

    Excludes mtime jitter on SQLite's transient `-shm` mmap index (touched by macOS libsqlite3
    read-mark locks under mode=ro) while still asserting exact file-set and size equality.
    """
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        st = item.stat()
        mtime = 0 if item.name.endswith("-shm") else st.st_mtime_ns
        snap[str(item.relative_to(root))] = (st.st_size, mtime)
    return snap


def _verify_receipts_jsonl(receipts_path: Path) -> list[dict[str, Any]]:
    """Parse receipts.jsonl and verify every line carries a valid per-line sha256 seal."""
    assert receipts_path.is_file()
    records: list[dict[str, Any]] = []
    for raw_line in receipts_path.read_text(encoding="utf-8").splitlines():
        assert raw_line.strip()
        obj = json.loads(raw_line)
        recorded = obj["sha256"]
        assert isinstance(recorded, str) and len(recorded) == 64
        body = {k: v for k, v in obj.items() if k != "sha256"}
        expected = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "utf-8"
            )
        ).hexdigest()
        assert recorded == expected
        records.append(obj)
    return records


def _simple_executor(
    counts: dict[str, int],
    *,
    write_payload: str = "ok",
    register_pre: bool = False,
) -> Any:
    def _run(ctx: UnitContext) -> UnitExecutionResult:
        uid = ctx.unit_spec.unit_id
        counts[uid] = counts.get(uid, 0) + 1
        if register_pre:
            ctx.register_pre_dispatch(
                remote_job_id=f"job-{uid}-a{ctx.attempt_no}",
                metadata={"unit": uid, "attempt": ctx.attempt_no},
            )
        out_path = ctx.work_dir / f"{uid}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"unit": uid, "payload": write_payload, "params": dict(ctx.unit_spec.params)}),
            encoding="utf-8",
        )
        art = ctx.register_artifact(name=f"{uid}_report", path=out_path, kind="unit_report")
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            artifacts=(art,),
            summary={"unit": uid, "status": "ok"},
            remote_job_id=f"job-{uid}-a{ctx.attempt_no}" if register_pre else None,
        )

    return _run


@pytest.mark.tier0
def test_api_contracts_are_frozen_slotted_and_zero_torch() -> None:
    dc_count = 0
    for obj in vars(wf_api).values():
        if isinstance(obj, type) and dataclasses.is_dataclass(obj):
            if obj.__module__ != wf_api.__name__:
                continue
            dc_count += 1
            assert obj.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
            assert "__slots__" in obj.__dict__
    assert dc_count >= 10
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules

    bundle = CalibrationBundleManifest(
        phase="phase_b_sim_aligned",
        target_stack={"sku": "Ascend950DT_9582", "soc_arch": "A5"},
        env_fingerprint_id="env-ascend950dt_9582-cann9.2-0123456789abcdef",
        sim_alignment=CalibrationSimAlignment(
            present=True,
            covered_families=("matmul", "gmm"),
            baseline_fallback_families=("mla",),
        ),
    )
    bundle_dict = bundle.to_dict()
    assert bundle_dict["schema_version"] == "mindie-calibration-bundle/1"
    assert bundle_dict["sim_alignment"]["covered_families"] == ["matmul", "gmm"]
    assert bundle_dict["sim_alignment"]["baseline_fallback_families"] == ["mla"]

    bp = ModelBlueprint(
        model_id="custom:acme-moe-180b",
        architecture={"architecture_family": "mla_moe", "hidden_size": 7168},
    )
    assert bp.to_dict()["schema_version"] == "mindie-model-blueprint/1"

    reg = WorkflowRegistry()
    reg.register(WorkflowType.MODEL_ADVISOR, lambda opts, params: CampaignSummary(
        campaign_id="c-reg",
        workflow_type=WorkflowType.MODEL_ADVISOR,
        state=CampaignState.SUCCEEDED,
        exit_code=ExitCode.OK,
        counts={"total": 0},
    ))
    assert WorkflowType.MODEL_ADVISOR in reg.list_registered()
    summary = reg.resolve(WorkflowType.MODEL_ADVISOR)(WorkflowRunOptions(), {})
    assert summary.campaign_id == "c-reg"


@pytest.mark.tier0
def test_idempotency_key_deterministic_and_excludes_volatile_jitter() -> None:
    k1 = compute_idempotency_key(
        WorkflowType.PROFILE_CAPTURE,
        "mindie-profile-capture-spec/1",
        "S3_CAPTURE",
        "env-ascend910_9392-cann9.1-abcd1234abcd1234",
        {"batch": 16, "seq": 2048, "pid": 1111, "timestamp": "2026-01-01T00:00:00Z", "lease_id": "L1"},
        upstream_digests=[{"kind": "env_abi", "sha256": "a" * 64}],
    )
    k2 = compute_idempotency_key(
        "profile-capture",
        "mindie-profile-capture-spec/1",
        "S3_CAPTURE",
        "env-ascend910_9392-cann9.1-abcd1234abcd1234",
        {"seq": 2048, "batch": 16, "pid": 9999, "timestamp": "2026-11-30T12:34:56Z", "lease_id": "L2", "fence_token": 42},
        upstream_digests=[("env_abi", "a" * 64)],
    )
    assert len(k1) == 64
    assert k1 == k2

    k_changed = compute_idempotency_key(
        WorkflowType.PROFILE_CAPTURE,
        "mindie-profile-capture-spec/1",
        "S3_CAPTURE",
        "env-ascend910_9392-cann9.1-abcd1234abcd1234",
        {"batch": 32, "seq": 2048},
        upstream_digests=[{"kind": "env_abi", "sha256": "a" * 64}],
    )
    assert k_changed != k1

    k_upstream_changed = compute_idempotency_key(
        WorkflowType.PROFILE_CAPTURE,
        "mindie-profile-capture-spec/1",
        "S3_CAPTURE",
        "env-ascend910_9392-cann9.1-abcd1234abcd1234",
        {"batch": 16, "seq": 2048},
        upstream_digests=[{"kind": "env_abi", "sha256": "b" * 64}],
    )
    assert k_upstream_changed != k1

    with pytest.raises(ValueError):
        compute_idempotency_key(
            WorkflowType.MODEL_CEILING,
            "v1",
            "S1",
            "env-x",
            {"bad": float("nan")},
        )


@pytest.mark.tier1
def test_happy_path_sqlite_schema_receipts_and_idempotent_resume(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-happy-01",
        env_fingerprint_id="env-ascend910_9392-cann9.1-1122334455667788",
        stages=(
            StageSpec(stage_id="S1_ENV", stage_order=0),
            StageSpec(stage_id="S2_SWEEP", stage_order=1, depends_on=("S1_ENV",)),
        ),
        units=(
            WorkUnitSpec(unit_id="u_env", stage_id="S1_ENV", unit_order=0, params={"probe": "env"}),
            WorkUnitSpec(
                unit_id="u_op1",
                stage_id="S2_SWEEP",
                unit_order=1,
                params={"op": "matmul", "m": 1024},
                upstream_unit_ids=("u_env",),
            ),
            WorkUnitSpec(
                unit_id="u_op2",
                stage_id="S2_SWEEP",
                unit_order=2,
                params={"op": "gmm", "m": 2048},
                upstream_unit_ids=("u_env",),
            ),
        ),
    )

    counts: dict[str, int] = {}
    kernel = CampaignKernel(state_dir=state_dir)
    summary = kernel.run(spec, _simple_executor(counts, register_pre=True))

    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    assert counts == {"u_env": 1, "u_op1": 1, "u_op2": 1}
    assert summary.counts["succeeded"] == 3
    assert summary.summary_path is not None
    summary_file = Path(summary.summary_path)
    assert summary_file.is_file()
    assert summary_file.stat().st_size < 64 * 1024

    cdir = state_dir / "camp-happy-01"
    # Verify SQLite 6 tables, WAL mode, user_version=1.
    conn = sqlite3.connect(str(cdir / "campaign.sqlite3"))
    try:
        user_ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        jmode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        assert user_ver == 1
        assert str(jmode).lower() == "wal"
        assert {
            "campaigns",
            "stages",
            "work_units",
            "attempts",
            "artifacts",
            "lease_heartbeats",
        }.issubset(tables)
    finally:
        conn.close()

    # Verify receipts.jsonl per-line sha256 seals and pre-dispatch barrier event.
    receipts = _verify_receipts_jsonl(cdir / "receipts.jsonl")
    events = [r["event"] for r in receipts]
    assert "unit_dispatched" in events
    assert "unit_finished" in events

    # Verify checkpoint.json mirror.
    ckpt = json.loads((cdir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["campaign_id"] == "camp-happy-01"
    assert ckpt["state"] == "SUCCEEDED"

    # Resume with identical spec -> ZERO duplicate executions!
    resumed = kernel.run(
        spec,
        _simple_executor(counts, register_pre=True),
        options=WorkflowRunOptions(campaign_id="camp-happy-01", resume=True),
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert counts == {"u_env": 1, "u_op1": 1, "u_op2": 1}

    # Tamper with u_op2 artifact -> resume MUST detect SHA-256 mismatch and re-run ONLY u_op2!
    op2_art = next(a for a in resumed.artifacts if a.unit_id == "u_op2")
    Path(op2_art.path).write_text("CORRUPTED", encoding="utf-8")
    resumed2 = kernel.run(
        spec,
        _simple_executor(counts, register_pre=True),
        options=WorkflowRunOptions(campaign_id="camp-happy-01", resume=True),
    )
    assert resumed2.state is CampaignState.SUCCEEDED
    assert counts == {"u_env": 1, "u_op1": 1, "u_op2": 2}


@pytest.mark.tier1
def test_readonly_observability_and_dry_run_perform_zero_disk_writes(tmp_path: Path) -> None:
    missing_dir = tmp_path / "never_created"
    assert status_campaign(missing_dir / "camp-missing") is None
    assert inspect_campaign(missing_dir / "camp-missing") is None
    assert list_campaigns(missing_dir) == ()
    assert not missing_dir.exists()

    # Dry-run creates zero files.
    spec = CampaignSpec(
        workflow_type=WorkflowType.MODEL_ADVISOR,
        campaign_id="camp-dry",
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", params={"x": 1}),),
    )
    counts: dict[str, int] = {}
    dry_summary = CampaignKernel(state_dir=missing_dir).run(
        spec,
        _simple_executor(counts),
        options=WorkflowRunOptions(dry_run=True),
    )
    assert dry_summary.dry_run is True
    assert dry_summary.exit_code is ExitCode.OK
    assert counts == {}
    assert not missing_dir.exists()

    # Run once, then verify status/list/inspect perform zero writes on existing campaign.
    state_dir = tmp_path / "existing"
    kernel = CampaignKernel(state_dir=state_dir)
    kernel.run(spec, _simple_executor(counts))
    before = _snapshot_tree(state_dir)

    st = status_campaign(state_dir / "camp-dry")
    assert st is not None and st.state is CampaignState.SUCCEEDED
    listed = list_campaigns(state_dir, workflow_type=WorkflowType.MODEL_ADVISOR)
    assert len(listed) == 1 and listed[0].campaign_id == "camp-dry"
    inspected = inspect_campaign(state_dir / "camp-dry", unit_id="u1")
    assert inspected is not None and len(inspected["units"]) == 1

    after = _snapshot_tree(state_dir)
    assert after == before


@pytest.mark.tier1
def test_monotone_oom_dominance_pruning_skips_dominated_without_counting_failures(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "oom_camp"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-oom",
        max_failures=2,
        units=(
            WorkUnitSpec(
                unit_id="u_small",
                stage_id="S3",
                unit_order=0,
                params={"b": 4, "s": 2048},
                oom_dominance_key=("tp8", 4, 2048),
            ),
            WorkUnitSpec(
                unit_id="u_oom",
                stage_id="S3",
                unit_order=1,
                params={"b": 8, "s": 2048},
                oom_dominance_key=("tp8", 8, 2048),
            ),
            WorkUnitSpec(
                unit_id="u_dom_seq",
                stage_id="S3",
                unit_order=2,
                params={"b": 8, "s": 4096},
                oom_dominance_key=("tp8", 8, 4096),
            ),
            WorkUnitSpec(
                unit_id="u_dom_both",
                stage_id="S3",
                unit_order=3,
                params={"b": 16, "s": 4096},
                oom_dominance_key=("tp8", 16, 4096),
            ),
            WorkUnitSpec(
                unit_id="u_smaller_batch_larger_seq",
                stage_id="S3",
                unit_order=4,
                params={"b": 4, "s": 4096},
                oom_dominance_key=("tp8", 4, 4096),
            ),
            WorkUnitSpec(
                unit_id="u_other_topo",
                stage_id="S3",
                unit_order=5,
                params={"b": 16, "s": 4096},
                oom_dominance_key=("tp16", 16, 4096),
            ),
        ),
    )

    executed: list[str] = []

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        uid = ctx.unit_spec.unit_id
        executed.append(uid)
        if uid == "u_oom":
            return UnitExecutionResult(
                state=UnitState.FAILED_TERMINAL,
                failure_class=FailureClass.TERMINAL_OOM,
                error_code="NPU_OOM",
                message="ACL_ERROR_RT_MEMORY_ALLOCATION",
            )
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    summary = CampaignKernel(state_dir=state_dir).run(spec, _exec)
    assert executed == [
        "u_small",
        "u_oom",
        "u_smaller_batch_larger_seq",
        "u_other_topo",
    ]
    assert summary.counts["succeeded"] == 3
    assert summary.counts["failed_terminal"] == 1
    assert summary.counts["skipped"] == 2
    assert summary.state is CampaignState.FAILED
    assert summary.exit_code is ExitCode.DOMAIN_GATE_4

    inspected = inspect_campaign(state_dir / "camp-oom")
    assert inspected is not None
    by_id = {u["unit_id"]: u for u in inspected["units"]}
    assert by_id["u_dom_seq"]["state"] == "SKIPPED"
    assert by_id["u_dom_seq"]["skip_reason"] == "oom_dominated"
    assert by_id["u_dom_both"]["state"] == "SKIPPED"
    assert by_id["u_dom_both"]["skip_reason"] == "oom_dominated"
    # Failure count must be 1 (only u_oom), not 3!
    assert inspected["campaign"]["failure_count"] == 1


@pytest.mark.tier1
def test_unknown_external_blocks_blind_retry_until_reconciled(tmp_path: Path) -> None:
    state_dir = tmp_path / "unknown_camp"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-unk",
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S3", unit_order=0, params={"p": 1}),
            WorkUnitSpec(unit_id="u2", stage_id="S3", unit_order=1, params={"p": 2}),
        ),
    )
    calls: dict[str, int] = {}

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        uid = ctx.unit_spec.unit_id
        calls[uid] = calls.get(uid, 0) + 1
        if uid == "u1" and calls[uid] == 1:
            ctx.register_pre_dispatch(remote_job_id="http-req-1")
            return UnitExecutionResult(
                state=UnitState.UNKNOWN_EXTERNAL,
                failure_class=FailureClass.UNKNOWN_EXTERNAL,
                error_code="HTTP_POST_DISPATCH_TIMEOUT",
                message="Timeout waiting for /start_profile response",
                reconcile_hint={"endpoint": "http://127.0.0.1:8000/start_profile", "job": "http-req-1"},
            )
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    kernel = CampaignKernel(state_dir=state_dir)
    first = kernel.run(spec, _exec)
    assert first.state is CampaignState.NEEDS_RECONCILE
    assert first.exit_code is ExitCode.UNCERTAIN
    assert first.unknown_unit_ids == ("u1",)

    # Blind resume (even with retry_failed=True) MUST halt with exit 11 and zero re-execution of u1!
    blocked = kernel.run(
        spec,
        _exec,
        options=WorkflowRunOptions(campaign_id="camp-unk", resume=True, retry_failed=True),
    )
    assert blocked.state is CampaignState.NEEDS_RECONCILE
    assert blocked.exit_code is ExitCode.UNCERTAIN
    assert calls["u1"] == 1

    # Explicit reconcile with evidence unblocks resume.
    req = ReconcileRequest(
        campaign_id="camp-unk",
        unit_id="u1",
        resolved_state=UnitState.FAILED_RETRYABLE,
        evidence="Checked server logs: /start_profile never opened session",
    )
    rec = reconcile_unit(
        state_dir / "camp-unk",
        req.unit_id,
        req.resolved_state,
        req.evidence,
    )
    assert rec.previous_state is UnitState.UNKNOWN_EXTERNAL
    assert rec.resolved_state is UnitState.FAILED_RETRYABLE

    second = kernel.run(
        spec,
        _exec,
        options=WorkflowRunOptions(campaign_id="camp-unk", resume=True, retry_failed=True),
    )
    assert second.state is CampaignState.SUCCEEDED
    assert second.exit_code is ExitCode.OK
    assert calls == {"u1": 2, "u2": 1}


@pytest.mark.tier1
def test_torn_receipts_quarantine_and_stale_running_adoption(tmp_path: Path) -> None:
    state_dir = tmp_path / "adopt_camp"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-adopt",
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S3", unit_order=0, params={"k": 1}),
            WorkUnitSpec(unit_id="u2", stage_id="S3", unit_order=1, params={"k": 2}),
        ),
    )
    cdir = state_dir / "camp-adopt"
    counts: dict[str, int] = {}
    kernel = CampaignKernel(state_dir=state_dir)
    kernel.run(spec, _simple_executor(counts, register_pre=True))

    # Simulate crash state: force u2 back to RUNNING with a dead PID and append a torn line to receipts.jsonl.
    conn = sqlite3.connect(str(cdir / "campaign.sqlite3"))
    try:
        conn.execute(
            "UPDATE work_units SET state='RUNNING' WHERE campaign_id='camp-adopt' AND unit_id='u2'"
        )
        conn.execute(
            "UPDATE attempts SET state='RUNNING', submission_state='in_flight', controller_pid=999999999 "
            "WHERE campaign_id='camp-adopt' AND unit_id='u2'"
        )
        conn.execute("UPDATE campaigns SET state='RUNNING' WHERE campaign_id='camp-adopt'")
        conn.commit()
    finally:
        conn.close()

    with (cdir / "receipts.jsonl").open("ab") as fh:
        fh.write(b'{"schema":"mindie-campaign-receipt/1","event":"truncated_sigk')

    # Write sealed artifact that the remote job produced before crash.
    adopted_file = cdir / "artifacts" / "adopted_u2.json"
    adopted_file.parent.mkdir(parents=True, exist_ok=True)
    adopted_file.write_text('{"adopted":true}', encoding="utf-8")
    adopted_sha = hashlib.sha256(adopted_file.read_bytes()).hexdigest()

    seen_stale: list[UnitRecord] = []

    def _adopt_hook(unit: UnitRecord) -> UnitExecutionResult | None:
        seen_stale.append(unit)
        return UnitExecutionResult(
            state=UnitState.SUCCEEDED,
            adopted=True,
            remote_job_id=unit.remote_job_id,
            artifacts=(
                ArtifactRecord(
                    name="u2_adopted",
                    path=str(adopted_file),
                    kind="unit_report",
                    sha256=adopted_sha,
                    size_bytes=adopted_file.stat().st_size,
                ),
            ),
        )

    counts_resume: dict[str, int] = {}
    resumed = kernel.run(
        spec,
        _simple_executor(counts_resume),
        options=WorkflowRunOptions(campaign_id="camp-adopt", resume=True),
        reconcile_running_hook=_adopt_hook,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert len(seen_stale) == 1 and seen_stale[0].unit_id == "u2"
    # Zero duplicate execution because u1 was cached and u2 was adopted!
    assert counts_resume == {}
    quarantined = list((cdir / "quarantine").glob("receipts_torn_*.txt"))
    assert len(quarantined) == 1
    assert b"truncated_sigk" in quarantined[0].read_bytes()
    _verify_receipts_jsonl(cdir / "receipts.jsonl")


@pytest.mark.tier1
def test_lock_contention_drvfs_receipt_honesty_generations_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "guards"
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-guard",
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"a": 1}),
            WorkUnitSpec(unit_id="u2", stage_id="S2", unit_order=1, params={"a": 2}, upstream_unit_ids=("u1",)),
        ),
    )
    cdir = state_dir / "camp-guard"
    cdir.mkdir(parents=True, exist_ok=True)
    lock_path = cdir / "campaign.lock"

    # 1. Lock contention -> CampaignLockedError (ExitCode.LOCK_DEFERRED = 11), never unlinks lock.
    with FileLock(lock_path):
        with pytest.raises(CampaignLockedError) as exc_info:
            CampaignKernel(state_dir=state_dir).run(spec, _simple_executor({}))
        assert exc_info.value.exit_code is ExitCode.LOCK_DEFERRED
    assert lock_path.exists()

    # 2. WSL2 DrvFS guard -> DrvFSUnsupportedError (ExitCode.PRECONDITION_DENIED = 10).
    monkeypatch.setattr("mindie_agent.core.sqlite.is_wsl_drvfs", lambda _p: True)
    with pytest.raises(DrvFSUnsupportedError) as drvfs_exc:
        CampaignKernel(state_dir=tmp_path / "drvfs_test").run(spec, _simple_executor({}))
    assert drvfs_exc.value.exit_code is ExitCode.PRECONDITION_DENIED
    monkeypatch.setattr("mindie_agent.core.sqlite.is_wsl_drvfs", lambda _p: False)

    # 3. Receipt Honesty: mirror checkpoint.json OSError after SQLite commit keeps OK + receipt_warning!
    from mindie_agent.workflows import kernel as wf_kernel

    real_atomic_write = wf_kernel.atomic_write_text

    def _fail_checkpoint(path: Path | str, text: str, *, mode: int | None = None) -> None:
        if Path(path).name == "checkpoint.json":
            raise OSError("simulated disk mirror write failure")
        real_atomic_write(path, text, mode=mode)

    monkeypatch.setattr(wf_kernel, "atomic_write_text", _fail_checkpoint)
    summary = CampaignKernel(state_dir=state_dir).run(spec, _simple_executor({}))
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    assert summary.receipt_unconfirmed is True
    assert summary.receipt_warning and "checkpoint.json" in summary.receipt_warning
    monkeypatch.setattr(wf_kernel, "atomic_write_text", real_atomic_write)

    # 4. Bounded Active + Rollback <= 2 generation retention.
    gen_root = cdir / "artifacts" / "generations"
    for g in (1, 2, 3, 4):
        (gen_root / f"gen_{g}").mkdir(parents=True, exist_ok=True)
    kept = enforce_generation_retention(cdir, keep=2)
    assert [p.name for p in kept] == ["gen_3", "gen_4"]
    assert not (gen_root / "gen_1").exists()
    assert not (gen_root / "gen_2").exists()

    # 5. Cancellation event returns ExitCode.CANCELLED (130) cleanly.
    cancel_ev = threading.Event()
    cancel_spec = CampaignSpec(
        workflow_type=WorkflowType.MODEL_CEILING,
        campaign_id="camp-cancel",
        units=(
            WorkUnitSpec(unit_id="c1", stage_id="S1", unit_order=0, params={"i": 1}),
            WorkUnitSpec(unit_id="c2", stage_id="S1", unit_order=1, params={"i": 2}),
        ),
    )
    ran: list[str] = []

    def _cancel_after_first(ctx: UnitContext) -> UnitExecutionResult:
        ran.append(ctx.unit_spec.unit_id)
        if ctx.unit_spec.unit_id == "c1":
            cancel_ev.set()
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    cancelled = CampaignKernel(state_dir=state_dir).run(
        cancel_spec,
        _cancel_after_first,
        cancel_event=cancel_ev,
        install_signal_handlers=False,
    )
    assert ran == ["c1"]
    assert cancelled.exit_code is ExitCode.CANCELLED
    assert int(cancelled.exit_code) == 130

    # 6. Abort transitions campaign to ABORTED cleanly.
    aborted = abort_campaign(state_dir / "camp-cancel")
    assert aborted.state is CampaignState.ABORTED


@pytest.mark.tier1
@pytest.mark.parametrize("retry_failed", [False, True])
def test_from_stage_invalidation_and_max_failures_retry_failed(tmp_path: Path, retry_failed: bool) -> None:
    state_dir = tmp_path / "stage_retry"
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-stage-retry",
        max_failures=1,
        stages=(
            StageSpec(stage_id="S1_ENV", stage_order=0),
            StageSpec(stage_id="S2_CURVES", stage_order=1, depends_on=("S1_ENV",)),
            StageSpec(stage_id="S3_FABRIC", stage_order=2, depends_on=("S2_CURVES",)),
        ),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1_ENV", unit_order=0, params={"s": 1}, max_retries=0),
            WorkUnitSpec(
                unit_id="u2",
                stage_id="S2_CURVES",
                unit_order=1,
                params={"s": 2},
                upstream_unit_ids=("u1",),
                max_retries=0,
            ),
            WorkUnitSpec(
                unit_id="u3",
                stage_id="S3_FABRIC",
                unit_order=2,
                params={"s": 3},
                upstream_unit_ids=("u2",),
                max_retries=0,
            ),
        ),
    )

    counts: dict[str, int] = {}
    fail_u2_once = True

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        nonlocal fail_u2_once
        uid = ctx.unit_spec.unit_id
        counts[uid] = counts.get(uid, 0) + 1
        if uid == "u2" and fail_u2_once:
            fail_u2_once = False
            return UnitExecutionResult(
                state=UnitState.FAILED_RETRYABLE,
                failure_class=FailureClass.RETRYABLE_TRANSIENT,
                error_code="TRANSIENT_SSH_DROP",
                message="SSH reset",
            )
        out_path = ctx.work_dir / f"{uid}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"uid": uid, "count": counts[uid]}), encoding="utf-8")
        art = ctx.register_artifact(name=f"{uid}_art", path=out_path, kind="stage_out")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,))

    kernel = CampaignKernel(state_dir=state_dir)
    # First run stops on u2 due to max_failures=1 -> PARTIAL (ExitCode.DOMAIN_GATE_3 = 3).
    first = kernel.run(spec, _exec)
    assert first.state is CampaignState.PARTIAL
    assert first.exit_code is ExitCode.DOMAIN_GATE_3
    assert counts == {"u1": 1, "u2": 1}

    # Both explicit replay modes rerun u2 and u3 after the failure budget is exhausted.
    second = kernel.run(
        spec,
        _exec,
        options=WorkflowRunOptions(
            campaign_id="camp-stage-retry", resume=True,
            retry_failed=retry_failed, from_stage=None if retry_failed else "S2_CURVES",
        ),
    )
    assert second.state is CampaignState.SUCCEEDED
    assert second.exit_code is ExitCode.OK
    assert counts == {"u1": 1, "u2": 2, "u3": 1}

    # --from-stage S2_CURVES preserves u1 (cached) and re-runs S2_CURVES + S3_FABRIC under gen_2!
    third = kernel.run(
        spec,
        _exec,
        options=WorkflowRunOptions(
            campaign_id="camp-stage-retry",
            resume=True,
            from_stage="S2_CURVES",
        ),
    )
    assert third.state is CampaignState.SUCCEEDED
    assert counts == {"u1": 1, "u2": 3, "u3": 2}
    gens = sorted(
        p.name for p in (state_dir / "camp-stage-retry" / "artifacts" / "generations").iterdir() if p.is_dir()
    )
    assert gens == (["gen_1", "gen_2"] if retry_failed else ["gen_1", "gen_2", "gen_3"])


@pytest.mark.tier1
def test_reusing_campaign_id_rejects_mismatched_workflow_and_incompatible_spec(tmp_path: Path) -> None:
    """P1-3: Reusing a campaign_id with a different workflow_type or spec MUST fail closed."""
    from mindie_agent.workflows.api import CampaignSpecMismatchError

    state_dir = tmp_path / "compat"
    kernel = CampaignKernel(state_dir=state_dir)
    spec_a = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-compat",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"batch": 1}),),
    )
    first = kernel.run(spec_a, _simple_executor({}), install_signal_handlers=False)
    assert first.state is CampaignState.SUCCEEDED

    # 1. Different workflow_type targeting the same campaign_id -> rejected without mutating SQLite.
    spec_wrong_wf = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-compat",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="cal_u1", stage_id="S1", unit_order=0, params={"op": "matmul"}),),
    )
    with pytest.raises(CampaignSpecMismatchError) as exc_wf:
        kernel.run(spec_wrong_wf, _simple_executor({}), install_signal_handlers=False)
    assert exc_wf.value.exit_code is ExitCode.USAGE_ERROR
    assert exc_wf.value.error_code == "CAMPAIGN_WORKFLOW_MISMATCH"

    # 2. Same workflow_type, incompatible unit/param identity -> rejected (live and dry-run).
    spec_altered = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-compat",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"batch": 8}),
            WorkUnitSpec(unit_id="u2", stage_id="S1", unit_order=1, params={"batch": 16}),
        ),
    )
    with pytest.raises(CampaignSpecMismatchError) as exc_spec:
        kernel.run(spec_altered, _simple_executor({}), install_signal_handlers=False)
    assert exc_spec.value.error_code == "CAMPAIGN_SPEC_MISMATCH"
    with pytest.raises(CampaignSpecMismatchError):
        kernel.run(
            spec_altered,
            _simple_executor({}),
            options=WorkflowRunOptions(campaign_id="camp-compat", dry_run=True),
            install_signal_handlers=False,
        )

    # Verify original SQLite ledger was never polluted with foreign units.
    inspected = inspect_campaign(state_dir / "camp-compat")
    assert inspected is not None
    assert inspected["campaign"]["workflow_type"] == WorkflowType.PROFILE_CAPTURE.value
    assert [u["unit_id"] for u in inspected["units"]] == ["u1"]


@pytest.mark.tier1
def test_repeated_from_stage_reruns_pin_live_upstream_generation_artifacts(tmp_path: Path) -> None:
    """P1-4: Repeated --from-stage reruns MUST pin live upstream artifact generations during GC."""
    state_dir = tmp_path / "pin_gc"
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-pin-gc",
        stages=(
            StageSpec(stage_id="S1_ENV", stage_order=0),
            StageSpec(stage_id="S2_CURVES", stage_order=1, depends_on=("S1_ENV",)),
            StageSpec(stage_id="S3_FABRIC", stage_order=2, depends_on=("S2_CURVES",)),
        ),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1_ENV", unit_order=0, params={"s": 1}),
            WorkUnitSpec(unit_id="u2", stage_id="S2_CURVES", unit_order=1, params={"s": 2}, upstream_unit_ids=("u1",)),
            WorkUnitSpec(unit_id="u3", stage_id="S3_FABRIC", unit_order=2, params={"s": 3}, upstream_unit_ids=("u2",)),
        ),
    )
    counts: dict[str, int] = {}

    def _exec(ctx: UnitContext) -> UnitExecutionResult:
        uid = ctx.unit_spec.unit_id
        counts[uid] = counts.get(uid, 0) + 1
        out_path = ctx.work_dir / f"{uid}_run{counts[uid]}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"uid": uid, "run": counts[uid]}), encoding="utf-8")
        art = ctx.register_artifact(name=f"{uid}_art", path=out_path, kind="stage_out")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,))

    kernel = CampaignKernel(state_dir=state_dir)
    first = kernel.run(spec, _exec, install_signal_handlers=False)
    assert first.state is CampaignState.SUCCEEDED
    assert counts == {"u1": 1, "u2": 1, "u3": 1}

    # Three --from-stage S2_CURVES reruns -> gen_2, gen_3, gen_4.
    last = first
    for _ in range(3):
        last = kernel.run(
            spec,
            _exec,
            options=WorkflowRunOptions(campaign_id="camp-pin-gc", resume=True, from_stage="S2_CURVES"),
            install_signal_handlers=False,
        )
        assert last.state is CampaignState.SUCCEEDED

    assert counts == {"u1": 1, "u2": 4, "u3": 4}
    gen_root = state_dir / "camp-pin-gc" / "artifacts" / "generations"
    existing_gens = sorted(p.name for p in gen_root.iterdir() if p.is_dir())
    # gen_1 MUST remain pinned for u1, gen_3 + gen_4 retained as Active+Rollback, gen_2 evicted.
    assert "gen_1" in existing_gens
    assert "gen_4" in existing_gens
    assert "gen_2" not in existing_gens

    # Every active artifact returned in summary MUST exist on disk and match its SHA-256.
    assert len(last.artifacts) == 3
    for art in last.artifacts:
        p = Path(art.path)
        assert p.is_file(), f"Pinned/live artifact missing on disk: {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == art.sha256


@pytest.mark.tier1
def test_list_campaigns_isolates_corrupt_sqlite_and_readonly_creates_no_wal_sidecars(tmp_path: Path) -> None:
    """P2-1: Corrupt SQLite entry is isolated in list_campaigns; read-only checks emit 0 WAL sidecars."""
    state_dir = tmp_path / "corrupt_list"
    kernel = CampaignKernel(state_dir=state_dir)
    for cid in ("camp-ok-1", "camp-ok-2"):
        spec = CampaignSpec(
            workflow_type=WorkflowType.PROFILE_CAPTURE,
            campaign_id=cid,
            units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"cid": cid}),),
        )
        res = kernel.run(spec, _simple_executor({}), install_signal_handlers=False)
        assert res.state is CampaignState.SUCCEEDED

    # Corrupt a third campaign ledger on disk.
    corrupt_dir = state_dir / "camp-broken"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "campaign.sqlite3").write_bytes(b"not a valid sqlite database payload!")

    listed = list_campaigns(state_dir)
    by_id = {c.campaign_id: c for c in listed}
    assert set(by_id) == {"camp-ok-1", "camp-ok-2", "camp-broken"}
    assert by_id["camp-ok-1"].corrupt is False
    assert by_id["camp-ok-2"].corrupt is False
    assert by_id["camp-broken"].corrupt is True
    assert by_id["camp-broken"].error_code == "LEDGER_CORRUPT"
    assert by_id["camp-broken"].to_dict()["corrupt"] is True

    # Ensure cleanly checkpointed DB with no WAL/SHM sidecars remains zero-write under read-only queries.
    cdir1 = state_dir / "camp-ok-1"
    for suffix in ("campaign.sqlite3-wal", "campaign.sqlite3-shm"):
        sidecar = cdir1 / suffix
        if sidecar.exists():
            sidecar.unlink()
    before = _snapshot_tree(cdir1)
    assert status_campaign(cdir1) is not None
    assert inspect_campaign(cdir1) is not None
    assert len(list_campaigns(state_dir)) == 3
    after = _snapshot_tree(cdir1)
    assert before == after
    assert not (cdir1 / "campaign.sqlite3-wal").exists()
    assert not (cdir1 / "campaign.sqlite3-shm").exists()


@pytest.mark.tier1
def test_post_commit_receipt_append_failure_honors_principle_14(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-3: Post-commit receipts.jsonl OSError keeps committed success + attaches receipt_warning."""
    from mindie_agent.workflows import kernel as wf_kernel

    state_dir = tmp_path / "receipt_honesty"
    kernel = CampaignKernel(state_dir=state_dir)
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-receipt-p14",
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"x": 1}),),
    )

    def _boom_receipt(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise OSError("simulated ENOSPC on receipts.jsonl")

    monkeypatch.setattr(wf_kernel, "_append_receipt", _boom_receipt)
    summary = kernel.run(spec, _simple_executor({}), install_signal_handlers=False)
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    assert summary.receipt_unconfirmed is True
    assert summary.receipt_warning and "receipts.jsonl" in summary.receipt_warning

    # Also verify reconcile_unit and abort_campaign preserve committed state under receipt append OSError.
    spec_unk = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-rec-p14",
        units=(WorkUnitSpec(unit_id="u_unk", stage_id="S1", unit_order=0, params={"x": 1}),),
    )
    unk_summary = kernel.run(
        spec_unk,
        lambda ctx: UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL,
            failure_class=FailureClass.UNKNOWN_EXTERNAL,
            error_code="AMBIGUOUS",
            message="ambiguous remote",
        ),
        install_signal_handlers=False,
    )
    assert unk_summary.state is CampaignState.NEEDS_RECONCILE
    rec = reconcile_unit(
        state_dir / "camp-rec-p14",
        "u_unk",
        UnitState.SUCCEEDED,
        "checked remote",
    )
    assert rec.resolved_state is UnitState.SUCCEEDED
    assert rec.receipt_unconfirmed is True
    assert rec.receipt_warning and "receipts.jsonl" in rec.receipt_warning

    # Terminal SUCCEEDED campaign stays SUCCEEDED when abort_campaign is called (zero silent state corruption).
    preserved = abort_campaign(state_dir / "camp-rec-p14", reason="late stop")
    assert preserved.state is CampaignState.SUCCEEDED
    assert preserved.exit_code is ExitCode.OK

    # Non-terminal PARTIAL campaign transitions to ABORTED and preserves committed state under receipt append OSError.
    spec_part = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-abort-p14",
        units=(
            WorkUnitSpec(unit_id="u_retry", stage_id="S1", unit_order=0, params={"x": 1}, max_retries=0),
            WorkUnitSpec(unit_id="u_pend", stage_id="S1", unit_order=1, params={"x": 2}, upstream_unit_ids=("u_retry",)),
        ),
    )
    part_summary = kernel.run(
        spec_part,
        lambda ctx: UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="TRANSIENT",
            message="transient err",
        ),
        install_signal_handlers=False,
    )
    assert part_summary.state is CampaignState.PARTIAL
    aborted = abort_campaign(state_dir / "camp-abort-p14", reason="operator test")
    assert aborted.state is CampaignState.ABORTED
    assert aborted.receipt_unconfirmed is True
    assert aborted.receipt_warning and "receipts.jsonl" in aborted.receipt_warning


@pytest.mark.tier1
def test_abort_campaign_preserves_terminal_states_and_cleans_cancel_signal(tmp_path: Path) -> None:
    """P1-3: abort_campaign never corrupts terminal SUCCEEDED/FAILED/ABORTED campaigns and clears stale cancel files."""
    from mindie_agent.workflows import kernel as wf_kernel

    state_dir = tmp_path / "terminal_abort"
    kernel = CampaignKernel(state_dir=state_dir)

    spec_ok = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-term-ok",
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"k": 1}),),
    )
    ok_sum = kernel.run(spec_ok, _simple_executor({}), install_signal_handlers=False)
    assert ok_sum.state is CampaignState.SUCCEEDED

    spec_fail = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-term-fail",
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"k": 2}, max_retries=0),),
    )
    fail_sum = kernel.run(
        spec_fail,
        lambda ctx: UnitExecutionResult(
            state=UnitState.FAILED_TERMINAL,
            failure_class=FailureClass.TERMINAL_CONFIG,
            error_code="BAD_CFG",
            message="invalid config",
        ),
        install_signal_handlers=False,
    )
    assert fail_sum.state is CampaignState.FAILED

    for cid, expected_state, expected_exit in (
        ("camp-term-ok", CampaignState.SUCCEEDED, ExitCode.OK),
        ("camp-term-fail", CampaignState.FAILED, ExitCode.DOMAIN_GATE_4),
    ):
        cdir = state_dir / cid
        wf_kernel.request_campaign_abort(cdir, reason="stale-signal")
        cancel_file = wf_kernel.cancel_request_path(cdir)
        assert cancel_file.name == "cancel.request.json"
        assert cancel_file.is_file()
        receipts_before = (cdir / "receipts.jsonl").read_text(encoding="utf-8")

        res1 = abort_campaign(cdir, reason="duplicate-stop")
        res2 = abort_campaign(cdir, reason="duplicate-stop-2")
        assert res1.state is expected_state
        assert res2.state is expected_state
        assert res1.exit_code is expected_exit
        assert res2.exit_code is expected_exit
        assert not cancel_file.exists()
        assert (cdir / "receipts.jsonl").read_text(encoding="utf-8") == receipts_before





@pytest.mark.tier1
def test_missing_prerequisite_ledger_row_blocks_dependent_dispatch(tmp_path: Path) -> None:
    from mindie_agent.core.sqlite import SqlitePolicy, open_database
    from mindie_agent.workflows.api import CampaignSpecMismatchError

    kernel = CampaignKernel(tmp_path)
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="missing-capture-prerequisite",
        stages=(StageSpec(stage_id="capture", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="prepare", stage_id="capture", unit_order=0),
            WorkUnitSpec(unit_id="capture", stage_id="capture", unit_order=1, upstream_unit_ids=("prepare",)),
        ),
    )
    calls: dict[str, int] = {}
    assert kernel.run(spec, _simple_executor(calls)).state is CampaignState.SUCCEEDED
    with open_database(tmp_path / spec.campaign_id / "campaign.sqlite3", policy=SqlitePolicy(create=False)) as conn:
        conn.execute("DELETE FROM work_units WHERE unit_id = 'prepare'")
        conn.execute("UPDATE work_units SET state = 'PENDING' WHERE unit_id = 'capture'")
        conn.commit()

    with pytest.raises(CampaignSpecMismatchError) as corrupt:
        kernel.run(spec, _simple_executor(calls), options=WorkflowRunOptions(resume=True))
    assert corrupt.value.error_code == "CAMPAIGN_LEDGER_CORRUPT"
    assert calls == {"prepare": 1, "capture": 1}
