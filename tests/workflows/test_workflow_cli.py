# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for the unified `mindie_agent.workflows.cli` surface."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import calibrate_stack, model_advisor, model_ceiling, profile_capture
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    CampaignSpec,
    CampaignState,
    CampaignSummary,
    FailureClass,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

EXPECTED_SUBCOMMANDS: tuple[str, ...] = (
    "abort",
    "calibrate-stack",
    "inspect",
    "list",
    "model-advisor",
    "model-ceiling",
    "profile-capture",
    "reconcile",
    "resume",
    "status",
)
UNIFIED_EXIT_CODES: list[int] = [0, 1, 2, 3, 4, 10, 11, 130]

SUBCOMMAND_REQUIRED_FLAGS: dict[str, set[str]] = {
    "profile-capture": {
        "--spec",
        "--mode",
        "--host",
        "--command",
        "--endpoint",
        "--shapes",
        "--out",
        "--state-dir",
        "--campaign-id",
        "--resume",
        "--max-failures",
        "--dry-run",
        "--json",
        "--schema",
    },
    "calibrate-stack": {
        "--framework",
        "--cann",
        "--sku",
        "--host",
        "--profile",
        "--out",
        "--allow-cross-sku-overlay",
        "--state-dir",
        "--campaign-id",
        "--resume",
        "--max-failures",
        "--from-stage",
        "--dry-run",
        "--json",
        "--schema",
    },
    "model-advisor": {
        "--model",
        "--host",
        "--sku",
        "--sku-memory-gb",
        "--num-cards",
        "--num-nodes",
        "--max-model-len",
        "--max-num-seqs",
        "--dtype",
        "--quant",
        "--kv-dtype",
        "--stack",
        "--out",
        "--state-dir",
        "--campaign-id",
        "--resume",
        "--dry-run",
        "--json",
        "--schema",
    },
    "model-ceiling": {
        "--model",
        "--sku",
        "--calibration-bundle",
        "--allow-cross-sku-overlay",
        "--solve-mode",
        "--budget-s",
        "--allow-slow-local",
        "--out",
        "--state-dir",
        "--campaign-id",
        "--dry-run",
        "--json",
        "--schema",
    },
    "status": {"--state-dir", "--json", "--schema"},
    "list": {"--state-dir", "--workflow-type", "--state", "--limit", "--json", "--schema"},
    "inspect": {"--state-dir", "--unit", "--json", "--schema"},
    "resume": {
        "--state-dir",
        "--retry-failed",
        "--max-failures",
        "--from-stage",
        "--reconcile-confirmed",
        "--json",
        "--schema",
    },
    "reconcile": {"--unit", "--resolved", "--evidence", "--state-dir", "--json", "--schema"},
    "abort": {"--reason", "--state-dir", "--json", "--schema"},
}

@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso"
    for key in tuple(os.environ):
        if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")):
            monkeypatch.delenv(key)
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "config"),
        ("MINDIE_DATA_HOME", "data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    monkeypatch.setenv("MINDIE_DISABLE_FSYNC", "1")
    return iso


def _invoke(argv: list[str]) -> tuple[int, str, str]:
    from mindie_agent.workflows import cli as wf_cli

    out = io.StringIO()
    err = io.StringIO()
    rc = wf_cli.main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _parse_result_json(out_text: str, err_text: str) -> dict[str, Any]:
    assert err_text == "", f"Expected zero stderr on --json, got: {err_text!r}"
    lines = [line for line in out_text.splitlines() if line.strip()]
    assert len(lines) == 1, f"Expected single JSON line on stdout, got: {out_text!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "mindie.result/1"
    return doc


def _seed_campaigns(state_dir: Path) -> dict[str, str]:
    kernel = CampaignKernel(state_dir=state_dir)

    # 1. Succeeded profile-capture campaign
    spec_ok = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-prof-ok",
        stages=(StageSpec(stage_id="S0_PREFLIGHT", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S0_PREFLIGHT", unit_order=0, params={"batch": 1}),
            WorkUnitSpec(unit_id="u2", stage_id="S0_PREFLIGHT", unit_order=1, params={"batch": 4}),
        ),
    )

    def _ok_exec(ctx: UnitContext) -> UnitExecutionResult:
        out_file = ctx.work_dir / f"{ctx.unit_spec.unit_id}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out_file, json.dumps({"unit": ctx.unit_spec.unit_id}))
        art = ctx.register_artifact(name=f"{ctx.unit_spec.unit_id}_out", path=out_file, kind="report")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,), summary={"ok": True})

    res_ok = kernel.run(spec_ok, _ok_exec, install_signal_handlers=False)
    assert res_ok.state is CampaignState.SUCCEEDED

    # 2. Needs-reconcile calibrate-stack campaign (UNKNOWN_EXTERNAL on u_unk)
    spec_unk = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-cal-unk",
        stages=(StageSpec(stage_id="S1_ENV", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u_unk", stage_id="S1_ENV", unit_order=0, params={"op": "matmul"}),
            WorkUnitSpec(
                unit_id="u_after",
                stage_id="S1_ENV",
                unit_order=1,
                params={"op": "hccl"},
                upstream_unit_ids=("u_unk",),
            ),
        ),
    )

    def _unk_exec(ctx: UnitContext) -> UnitExecutionResult:
        ctx.register_pre_dispatch(remote_job_id="job-unk-1", metadata={"endpoint": "/start_profile"})
        return UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL,
            failure_class=FailureClass.UNKNOWN_EXTERNAL,
            error_code="HTTP_TIMEOUT_AMBIGUOUS",
            message="Timed out waiting for remote response after dispatch",
            remote_job_id="job-unk-1",
            reconcile_hint={"remote_job_id": "job-unk-1"},
        )

    res_unk = kernel.run(spec_unk, _unk_exec, install_signal_handlers=False)
    assert res_unk.state is CampaignState.NEEDS_RECONCILE

    # 3. Partial model-advisor campaign
    spec_partial = CampaignSpec(
        workflow_type=WorkflowType.MODEL_ADVISOR,
        campaign_id="camp-adv-partial",
        max_failures=1,
        stages=(StageSpec(stage_id="S1_SCAN", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u_scan", stage_id="S1_SCAN", unit_order=0, params={"m": "demo"}, max_retries=0),
        ),
    )

    def _retry_exec(_ctx: UnitContext) -> UnitExecutionResult:
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="SSH_RESET",
            message="Transient SSH drop",
        )

    res_partial = kernel.run(spec_partial, _retry_exec, install_signal_handlers=False)
    assert res_partial.state is CampaignState.PARTIAL

    return {"ok": "camp-prof-ok", "unk": "camp-cal-unk", "partial": "camp-adv-partial"}


@pytest.mark.tier0
def test_root_and_subcommand_schemas_and_lazy_import_hygiene() -> None:
    rc, out, err = _invoke(["--schema"])
    assert rc == 0
    assert err == ""
    root_schema = json.loads(out)
    assert root_schema["schema"] == "mindie-cli-schema/1"
    assert root_schema["subcommands"] == list(EXPECTED_SUBCOMMANDS)
    assert root_schema["exit_codes"] == UNIFIED_EXIT_CODES

    for subcmd in EXPECTED_SUBCOMMANDS:
        sub_rc, sub_out, sub_err = _invoke([subcmd, "--schema"])
        assert sub_rc == 0, f"{subcmd} --schema failed: {sub_err}"
        assert sub_err == ""
        doc = json.loads(sub_out)
        assert doc["schema"] == "mindie-cli-schema/1"
        assert doc["exit_codes"] == UNIFIED_EXIT_CODES
        declared_flags = {flag for opt in doc["options"] for flag in opt.get("flags", [])}
        missing = SUBCOMMAND_REQUIRED_FLAGS[subcmd] - declared_flags
        assert not missing, f"{subcmd} missing required CLI flags: {sorted(missing)}"

    # Importing workflows.cli and emitting schemas must never pull heavy/device modules.
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_json_error_discipline_zero_stderr_and_input_repair() -> None:
    # Unknown subcommand under --json -> exit 2, canonical envelope, 0 stderr.
    rc, out, err = _invoke(["bogus-subcmd", "--json"])
    assert rc == int(ExitCode.USAGE_ERROR)
    doc = _parse_result_json(out, err)
    assert doc["outcome"] == "failed"
    assert doc["is_error"] is True
    assert doc["exit_code"] == 2
    assert doc["error_code"] == "INVALID_ARGUMENTS"
    assert doc["input_repair"]

    # Missing subcommand under --json -> exit 2, 0 stderr.
    rc2, out2, err2 = _invoke(["--json"])
    assert rc2 == int(ExitCode.USAGE_ERROR)
    doc2 = _parse_result_json(out2, err2)
    assert doc2["error_code"] == "INVALID_ARGUMENTS"

    # Unknown flag typo under --json -> exit 2, 0 stderr, difflib repair hint.
    rc3, out3, err3 = _invoke(["calibrate-stack", "--profil", "quick", "--json"])
    assert rc3 == int(ExitCode.USAGE_ERROR)
    doc3 = _parse_result_json(out3, err3)
    assert doc3["error_code"] == "INVALID_ARGUMENTS"
    assert doc3["input_repair"]

    # Invalid choice under --json -> exit 2, 0 stderr.
    rc4, out4, err4 = _invoke(["calibrate-stack", "--profile", "invalid", "--json"])
    assert rc4 == int(ExitCode.USAGE_ERROR)
    _parse_result_json(out4, err4)

    # Help without --json succeeds cleanly on stdout.
    rc_h, out_h, err_h = _invoke(["--help"])
    assert rc_h == 0
    assert err_h == ""
    assert "profile-capture" in out_h and "reconcile" in out_h


@pytest.mark.tier1
def test_status_list_inspect_reconcile_abort_against_real_kernel(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    ids = _seed_campaigns(state_dir)

    # 1. list (all, filtered by workflow-type, state, limit)
    rc, out, err = _invoke(["list", "--state-dir", str(state_dir), "--json"])
    assert rc == 0
    doc = _parse_result_json(out, err)
    assert doc["payload"]["total"] == 3
    assert doc["payload"]["returned"] == 3

    rc_wf, out_wf, err_wf = _invoke(
        ["list", "--state-dir", str(state_dir), "--workflow-type", "calibrate-stack", "--json"]
    )
    assert rc_wf == 0
    doc_wf = _parse_result_json(out_wf, err_wf)
    assert [c["campaign_id"] for c in doc_wf["payload"]["campaigns"]] == [ids["unk"]]

    rc_st, out_st, err_st = _invoke(
        ["list", "--state-dir", str(state_dir), "--state", "succeeded", "--json"]
    )
    assert rc_st == 0
    doc_st = _parse_result_json(out_st, err_st)
    assert [c["campaign_id"] for c in doc_st["payload"]["campaigns"]] == [ids["ok"]]

    rc_lim, out_lim, err_lim = _invoke(
        ["list", "--state-dir", str(state_dir), "--limit", "1", "--json"]
    )
    assert rc_lim == 0
    doc_lim = _parse_result_json(out_lim, err_lim)
    assert doc_lim["payload"]["total"] == 3
    assert doc_lim["payload"]["returned"] == 1
    assert doc_lim["payload"]["truncated"] is True

    # 2. status (existing + missing + path traversal guard)
    rc_s, out_s, err_s = _invoke(["status", ids["unk"], "--state-dir", str(state_dir), "--json"])
    assert rc_s == 0
    doc_s = _parse_result_json(out_s, err_s)
    assert doc_s["payload"]["state"] == "NEEDS_RECONCILE"
    assert doc_s["payload"]["unknown_unit_ids"] == ["u_unk"]
    assert doc_s["payload"]["reconcile_commands"]

    rc_miss, out_miss, err_miss = _invoke(
        ["status", "does-not-exist", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_miss == int(ExitCode.USAGE_ERROR)
    doc_miss = _parse_result_json(out_miss, err_miss)
    assert doc_miss["error_code"] == "CAMPAIGN_NOT_FOUND"

    rc_trav, out_trav, err_trav = _invoke(
        ["status", "../escape", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_trav == int(ExitCode.USAGE_ERROR)
    _parse_result_json(out_trav, err_trav)

    # 3. inspect (full + single unit + missing unit)
    rc_i, out_i, err_i = _invoke(
        ["inspect", ids["ok"], "--unit", "u2", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_i == 0
    doc_i = _parse_result_json(out_i, err_i)
    assert len(doc_i["payload"]["units"]) == 1
    assert doc_i["payload"]["units"][0]["unit_id"] == "u2"
    assert doc_i["payload"]["units"][0]["artifacts"]

    rc_iu, out_iu, err_iu = _invoke(
        ["inspect", ids["ok"], "--unit", "nonexistent", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_iu == int(ExitCode.USAGE_ERROR)
    doc_iu = _parse_result_json(out_iu, err_iu)
    assert doc_iu["error_code"] == "UNIT_NOT_FOUND"

    # 4. reconcile UNKNOWN_EXTERNAL unit cleanly (accepts shorthand "retryable" from reconcile_command)
    rc_rec, out_rec, err_rec = _invoke(
        [
            "reconcile",
            ids["unk"],
            "--unit",
            "u_unk",
            "--resolved",
            "retryable",
            "--evidence",
            "Verified server log: no session opened",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc_rec == 0
    doc_rec = _parse_result_json(out_rec, err_rec)
    assert doc_rec["payload"]["previous_state"] == "UNKNOWN_EXTERNAL"
    assert doc_rec["payload"]["resolved_state"] == "FAILED_RETRYABLE"

    # Reconciling again fails cleanly with exit 2 (unit is no longer UNKNOWN_EXTERNAL).
    rc_rec2, out_rec2, err_rec2 = _invoke(
        [
            "reconcile",
            ids["unk"],
            "--unit",
            "u_unk",
            "--resolved",
            "succeeded",
            "--evidence",
            "duplicate",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc_rec2 == int(ExitCode.USAGE_ERROR)
    _parse_result_json(out_rec2, err_rec2)

    # 5. Lock contention on abort returns ExitCode.LOCK_DEFERRED (11), outcome="failed" (NOT "unknown").
    with FileLock(state_dir / ids["partial"] / "campaign.lock"):
        rc_lk, out_lk, err_lk = _invoke(
            ["abort", ids["partial"], "--reason", "locked-test", "--state-dir", str(state_dir), "--json"]
        )
        assert rc_lk == int(ExitCode.LOCK_DEFERRED)
        doc_lk = _parse_result_json(out_lk, err_lk)
        assert doc_lk["outcome"] == "failed"
        assert doc_lk["error_code"] == "LOCK_DEFERRED"
        assert doc_lk["retryable"] is True

    # 6. abort succeeds cleanly once unlocked and persists ABORTED state.
    rc_ab, out_ab, err_ab = _invoke(
        ["abort", ids["partial"], "--reason", "operator stop", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_ab == 0
    doc_ab = _parse_result_json(out_ab, err_ab)
    assert doc_ab["payload"]["state"] == "ABORTED"

    rc_chk, out_chk, err_chk = _invoke(["status", ids["partial"], "--state-dir", str(state_dir), "--json"])
    assert rc_chk == 0
    assert _parse_result_json(out_chk, err_chk)["payload"]["state"] == "ABORTED"

    # 7. Non-JSON text rendering sanity checks.
    rc_txt, out_txt, err_txt = _invoke(["status", ids["ok"], "--state-dir", str(state_dir)])
    assert rc_txt == 0 and err_txt == "" and ids["ok"] in out_txt
    rc_ltxt, out_ltxt, err_ltxt = _invoke(["list", "--state-dir", str(state_dir)])
    assert rc_ltxt == 0 and err_ltxt == "" and ids["ok"] in out_ltxt


@pytest.mark.tier1
def test_model_ceiling_missing_runner_fails_closed_and_modeling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.delattr(model_ceiling, "run_model_ceiling")
        rc, out, err = _invoke(["model-ceiling", "--model", "deepseek-r1", "--sku", "Ascend910_9392", "--json"])
    assert rc == int(ExitCode.PRECONDITION_DENIED)
    doc = _parse_result_json(out, err)
    assert doc["outcome"] == "failed"
    assert doc["is_error"] is True
    assert doc["exit_code"] == 10
    assert doc["error_code"] == "SIM_ENGINE_UNAVAILABLE"
    assert doc["effect_state"] == "not_applied"
    assert "mindie doctor" in (doc["remediation"] or "")

    run_ceiling = model_ceiling.run_model_ceiling

    def bounded_run(**kwargs):
        options = kwargs["options"]
        assert options.budget_s == 30 and options.allow_slow_local is True
        return run_ceiling(**kwargs, solve_kwargs={"max_sequences_per_dp": 1, "jobs": 1})

    model_dir = tmp_path / "demo_model"
    model_dir.mkdir()
    atomic_write_text(
        model_dir / "config.json",
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1024,
                "torch_dtype": "bfloat16",
            }
        ),
    )
    out_file = tmp_path / "preview_out.json"
    state_dir = tmp_path / "ceil_state"
    with monkeypatch.context() as patch:
        patch.setattr(model_ceiling, "run_model_ceiling", bounded_run)
        rc_p, out_p, err_p = _invoke(
            [
                "model-ceiling",
                "--model",
                str(model_dir),
                "--sku",
                "Ascend910_9392",
                "--solve-mode", "modeling",
                "--budget-s", "30",
                "--allow-slow-local",
                "--target", "local",
                "--num-devices", "1",
                "--contexts", "32:8",
                "--state-dir",
                str(state_dir),
                "--out",
                str(out_file),
                "--json",
            ]
        )
    assert rc_p == 0, (out_p, err_p)
    doc_p = _parse_result_json(out_p, err_p)
    payload = doc_p["payload"]
    assert payload["workflow_type"] == "model-ceiling"
    assert payload["state"] == "SUCCEEDED" and payload["persisted"] is True
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["solve_mode"] == "modeling"
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules

    # 3. Calibration bundle SKU mismatch fails closed (exit 2 CALIBRATION_SKU_MISMATCH) without override.
    bundle_path = tmp_path / "calibration_bundle.v1.json"
    bundle = {
        "schema_version": "mindie-calibration-bundle/1",
        "phase": "phase_a_empirical",
        "privacy_verified": True,
        "artifacts": [],
        "stack_fingerprint": "vllm-ascend@0.11+cann9.1+Ascend910B4",
        "target_stack": {"sku": "Ascend910B4", "soc_arch": "A2", "driver_version": "25.5.0"},
        "sim_alignment": {"present": False, "covered_families": ["matmul"]},
    }
    bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
    atomic_write_text(bundle_path, json.dumps(bundle))
    rc_mm, out_mm, err_mm = _invoke(
        [
            "model-ceiling",
            "--model",
            "deepseek-r1",
            "--sku",
            "Ascend950DT_9582",
            "--calibration-bundle",
            str(bundle_path),
            "--solve-mode", "modeling",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_mm == int(ExitCode.USAGE_ERROR)
    doc_mm = _parse_result_json(out_mm, err_mm)
    assert doc_mm["error_code"] == "CALIBRATION_SKU_MISMATCH"

    # 4. Same mismatched bundle WITH --allow-cross-sku-overlay succeeds with explicit warning provenance.
    rc_ov, out_ov, err_ov = _invoke(
        [
            "model-ceiling",
            "--model",
            "deepseek-r1",
            "--sku",
            "Ascend950DT_9582",
            "--calibration-bundle",
            str(bundle_path),
            "--allow-cross-sku-overlay",
            "--solve-mode", "modeling",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_ov == 0
    doc_ov = _parse_result_json(out_ov, err_ov)
    ov_payload = doc_ov["payload"]
    assert ov_payload["ephemeral_dry_run"] is True
    cross = model_ceiling.validate_calibration_overlay(
        bundle_path, skus=("Ascend950DT_9582",), allow_cross_sku_overlay=True,
    )["Ascend950DT_9582"]
    assert cross["cross_sku_overlay"] is True
    assert any("cross_sku_calibration_overlay:" in w for w in cross["warnings"])

    # 5. Matching SKU bundle succeeds without cross-SKU warning.
    rc_match, out_match, err_match = _invoke(
        [
            "model-ceiling",
            "--model",
            "deepseek-r1",
            "--sku",
            "Ascend910B4",
            "--calibration-bundle",
            str(bundle_path),
            "--solve-mode", "modeling",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_match == 0
    doc_match = _parse_result_json(out_match, err_match)
    assert doc_match["payload"]["ephemeral_dry_run"] is True


@pytest.mark.tier1
def test_lazy_dispatch_for_run_and_resume_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "dispatch_state"
    ids = _seed_campaigns(state_dir)

    run_profile = create_autospec(
        profile_capture.run_profile_capture,
        return_value=CampaignSummary(
            campaign_id="prof-custom",
            workflow_type=WorkflowType.PROFILE_CAPTURE,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 2, "succeeded": 2},
            dry_run=True,
        ),
    )
    monkeypatch.setattr(profile_capture, "run_profile_capture", run_profile)

    run_calibration = create_autospec(
        calibrate_stack.run_calibrate_stack,
        return_value=CampaignSummary(
            campaign_id="cal-partial",
            workflow_type=WorkflowType.CALIBRATE_STACK,
            state=CampaignState.PARTIAL,
            exit_code=ExitCode.DOMAIN_GATE_3,
            counts={"total": 3, "succeeded": 2, "failed_retryable": 1},
            error_code="MAX_FAILURES_REACHED",
            resume_command="mindie-agent workflow resume cal-partial",
        ),
    )
    monkeypatch.setattr(calibrate_stack, "run_calibrate_stack", run_calibration)

    run_advisor = create_autospec(
        model_advisor.run_model_advisor,
        return_value=CampaignSummary(
            campaign_id="adv-1",
            workflow_type=WorkflowType.MODEL_ADVISOR,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 3, "succeeded": 3},
        ),
    )
    monkeypatch.setattr(model_advisor, "run_model_advisor", run_advisor)

    resume_advisor = create_autospec(
        model_advisor.resume_model_advisor,
        return_value=CampaignSummary(
            campaign_id=ids["partial"],
            workflow_type=WorkflowType.MODEL_ADVISOR,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 1, "succeeded": 1},
        ),
    )
    monkeypatch.setattr(model_advisor, "resume_model_advisor", resume_advisor)

    # 1. profile-capture dispatch
    rc1, out1, err1 = _invoke(
        [
            "profile-capture",
            "--mode",
            "msprof",
            "--host",
            "atlas-a3",
            "--command",
            "python3 bench.py",
            "--shapes",
            "1x1024,4x2048",
            "--campaign-id",
            "prof-custom",
            "--max-failures",
            "2",
            "--dry-run",
            "--json",
        ]
    )
    assert rc1 == 0
    doc1 = _parse_result_json(out1, err1)
    assert doc1["payload"]["campaign_id"] == "prof-custom"
    assert run_profile.call_count == 1
    profile_args = run_profile.call_args.kwargs
    assert profile_args["options"].campaign_id == "prof-custom"
    assert profile_args["options"].dry_run is True
    assert profile_args["options"].max_failures == 2
    assert profile_args["shapes"] == [{"batch": 1, "seq": 1024}, {"batch": 4, "seq": 2048}]

    # 2. calibrate-stack dispatch returning ExitCode.DOMAIN_GATE_3 (PARTIAL)
    rc2, out2, err2 = _invoke(
        [
            "calibrate-stack",
            "--framework",
            "vllm-ascend@0.11",
            "--cann",
            "9.1",
            "--sku",
            "Ascend910_9392",
            "--profile",
            "standard",
            "--allow-cross-sku-overlay",
            "--from-stage",
            "l0_curves",
            "--json",
        ]
    )
    assert rc2 == int(ExitCode.DOMAIN_GATE_3)
    doc2 = _parse_result_json(out2, err2)
    assert doc2["outcome"] == "failed"
    assert doc2["retryable"] is True
    assert run_calibration.call_count == 1
    assert run_calibration.call_args.kwargs["allow_cross_sku_overlay"] is True
    assert run_calibration.call_args.kwargs["options"].from_stage == "l0_curves"

    # 3. model-advisor dispatch
    rc3, out3, err3 = _invoke(
        [
            "model-advisor",
            "--model",
            "/models/demo",
            "--sku",
            "Ascend910B4-1",
            "--sku-memory-gb",
            "64",
            "--num-cards",
            "8",
            "--num-nodes",
            "2",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "128",
            "--dtype",
            "bf16",
            "--quant",
            "w8a8",
            "--kv-dtype",
            "int8",
            "--stack",
            "vllm-ascend",
            "--json",
        ]
    )
    assert rc3 == 0
    _parse_result_json(out3, err3)
    assert run_advisor.call_count == 1
    assert run_advisor.call_args.kwargs["sku_memory_gb"] == 64.0
    assert run_advisor.call_args.kwargs["num_cards"] == 8
    assert run_advisor.call_args.kwargs["num_nodes"] == 2

    # 4. resume dispatches by persisted workflow_type (model-advisor)
    rc4, out4, err4 = _invoke(
        ["resume", ids["partial"], "--state-dir", str(state_dir), "--retry-failed", "--max-failures", "2", "--json"]
    )
    assert rc4 == 0
    _parse_result_json(out4, err4)
    assert resume_advisor.call_count == 1
    assert resume_advisor.call_args.args == (ids["partial"],)
    assert resume_advisor.call_args.kwargs["options"].retry_failed is True
    assert resume_advisor.call_args.kwargs["options"].max_failures == 2

    # 5. resume on NEEDS_RECONCILE campaign without --reconcile-confirmed fails closed with exit 11!
    rc5, out5, err5 = _invoke(["resume", ids["unk"], "--state-dir", str(state_dir), "--json"])
    assert rc5 == int(ExitCode.UNCERTAIN)
    doc5 = _parse_result_json(out5, err5)
    assert doc5["outcome"] == "unknown"
    assert doc5["effect_state"] == "unknown"
    assert doc5["retryable"] is False
    assert doc5["reconcile_command"]

    # 6. Fallback to DEFAULT_WORKFLOW_REGISTRY when sibling entry points are unavailable.
    monkeypatch.delattr(profile_capture, "run_profile_capture")
    monkeypatch.delattr(profile_capture, "resume_profile_capture")
    reg_called: list[str] = []
    orig_runners = dict(DEFAULT_WORKFLOW_REGISTRY._runners)
    try:
        DEFAULT_WORKFLOW_REGISTRY.register(
            WorkflowType.PROFILE_CAPTURE,
            lambda opts, params: (
                reg_called.append(str(opts.campaign_id)),
                CampaignSummary(
                    campaign_id=str(opts.campaign_id),
                    workflow_type=WorkflowType.PROFILE_CAPTURE,
                    state=CampaignState.SUCCEEDED,
                    exit_code=ExitCode.OK,
                    counts={"total": 1, "succeeded": 1},
                ),
            )[1],
        )
        rc6, out6, err6 = _invoke(["resume", ids["ok"], "--state-dir", str(state_dir), "--json"])
        assert rc6 == 0
        _parse_result_json(out6, err6)
        assert reg_called == [ids["ok"]]

        # 7. Missing runner without registry entry fails closed with WORKFLOW_MODULE_UNAVAILABLE.
        DEFAULT_WORKFLOW_REGISTRY._runners.pop(WorkflowType.PROFILE_CAPTURE, None)
        rc7, out7, err7 = _invoke(["profile-capture", "--mode", "msprof", "--json"])
        assert rc7 == int(ExitCode.PRECONDITION_DENIED)
        doc7 = _parse_result_json(out7, err7)
        assert doc7["error_code"] == "WORKFLOW_MODULE_UNAVAILABLE"
    finally:
        DEFAULT_WORKFLOW_REGISTRY._runners.clear()
        DEFAULT_WORKFLOW_REGISTRY._runners.update(orig_runners)


@pytest.mark.tier1
def test_workflow_subcommand_resume_flag_loads_persisted_spec_and_summary_out_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3 + P1-6: `<workflow> --resume ID` loads persisted spec; `--summary-out` separates summary JSON."""
    state_dir = tmp_path / "cli_resume_state"
    ids = _seed_campaigns(state_dir)
    resume_profile = create_autospec(
        profile_capture.resume_profile_capture,
        return_value=CampaignSummary(
            campaign_id=ids["ok"],
            workflow_type=WorkflowType.PROFILE_CAPTURE,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 2, "succeeded": 2},
        ),
    )
    run_profile = create_autospec(profile_capture.run_profile_capture)
    monkeypatch.setattr(profile_capture, "run_profile_capture", run_profile)
    monkeypatch.setattr(profile_capture, "resume_profile_capture", resume_profile)

    run_calibration = create_autospec(
        calibrate_stack.run_calibrate_stack,
        return_value=CampaignSummary(
            campaign_id="cal-out-sep",
            workflow_type=WorkflowType.CALIBRATE_STACK,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 1, "succeeded": 1},
        ),
    )
    monkeypatch.setattr(calibrate_stack, "run_calibrate_stack", run_calibration)

    # 1. `profile-capture --resume <id>` dispatches to resume_profile_capture (persisted spec).
    rc1, out1, err1 = _invoke(["profile-capture", "--resume", ids["ok"], "--state-dir", str(state_dir), "--json"])
    assert rc1 == 0
    _parse_result_json(out1, err1)
    assert resume_profile.call_count == 1
    assert resume_profile.call_args.args == (ids["ok"],)
    assert resume_profile.call_args.kwargs["options"].state_dir == state_dir

    # 2. `profile-capture --resume <calibrate_id>` fails closed with CAMPAIGN_WORKFLOW_MISMATCH (exit 2).
    rc2, out2, err2 = _invoke(["profile-capture", "--resume", ids["unk"], "--state-dir", str(state_dir), "--json"])
    assert rc2 == int(ExitCode.USAGE_ERROR)
    doc2 = _parse_result_json(out2, err2)
    assert doc2["error_code"] == "CAMPAIGN_WORKFLOW_MISMATCH"

    # 3. `profile-capture --resume` without campaign ID fails closed with exit 2.
    rc3, out3, err3 = _invoke(["profile-capture", "--resume", "--state-dir", str(state_dir), "--json"])
    assert rc3 == int(ExitCode.USAGE_ERROR)
    doc3 = _parse_result_json(out3, err3)
    assert doc3["error_code"] == "INVALID_ARGUMENTS"
    assert resume_profile.call_count == 1
    run_profile.assert_not_called()

    # 4. `calibrate-stack --out <dir> --summary-out <file>` cleanly separates bundle dir vs summary JSON path.
    bundle_dir = tmp_path / "bundle_target"
    summary_file = tmp_path / "custom_summary.json"
    rc4, out4, err4 = _invoke(
        [
            "calibrate-stack",
            "--framework",
            "vllm-ascend@0.11",
            "--out",
            str(bundle_dir),
            "--summary-out",
            str(summary_file),
            "--json",
        ]
    )
    assert rc4 == 0
    _parse_result_json(out4, err4)
    assert run_calibration.call_count == 1
    assert run_calibration.call_args.kwargs["out_dir"] == bundle_dir
    assert run_calibration.call_args.kwargs["options"].out_path == summary_file

    # 5. Schema exposes --summary-out on all 4 workflow subcommands.
    for wf_cmd in ("profile-capture", "calibrate-stack", "model-advisor", "model-ceiling"):
        rc_s, out_s, err_s = _invoke([wf_cmd, "--schema"])
        assert rc_s == 0 and err_s == ""
        schema_doc = json.loads(out_s)
        flags = {f for opt in schema_doc["options"] for f in opt.get("flags", [])}
        assert "--summary-out" in flags, f"{wf_cmd} --schema missing --summary-out"


@pytest.mark.tier1
def test_p1_9_cli_resume_preserves_placement_and_forwards_explicit_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-9: CLI resume routes omit default placement (so persisted intent wins) and forward explicit overrides."""
    state_dir = tmp_path / "cli_p19_state"
    ids = _seed_campaigns(state_dir)

    # Also seed a model-ceiling campaign.
    kernel = CampaignKernel(state_dir=state_dir)
    spec_ceil = CampaignSpec(
        workflow_type=WorkflowType.MODEL_CEILING,
        campaign_id="camp-ceil-partial",
        stages=(StageSpec(stage_id="ceiling_eval", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u_c1", stage_id="ceiling_eval", unit_order=0, params={"sku": "Ascend910_9392"}),),
    )
    kernel.run(
        spec_ceil,
        lambda _ctx: UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="TRANSIENT",
            message="transient",
        ),
        install_signal_handlers=False,
    )

    def _make_summary(cid: str, wf: WorkflowType) -> CampaignSummary:
        return CampaignSummary(
            campaign_id=cid,
            workflow_type=wf,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 1, "succeeded": 1},
            resume_command=f"mindie-agent workflow resume {cid}",
        )

    resume_advisor = create_autospec(
        model_advisor.resume_model_advisor,
        return_value=_make_summary(ids["partial"], WorkflowType.MODEL_ADVISOR),
    )
    resume_ceiling = create_autospec(
        model_ceiling.resume_model_ceiling,
        return_value=_make_summary("camp-ceil-partial", WorkflowType.MODEL_CEILING),
    )
    monkeypatch.setattr(model_advisor, "resume_model_advisor", resume_advisor)
    monkeypatch.setattr(model_ceiling, "resume_model_ceiling", resume_ceiling)

    for command, campaign_id, flags, runner, placement in (
        (["resume"], ids["partial"], [], resume_advisor, {}),
        (["resume"], ids["partial"], ["--target", "gpu-box"], resume_advisor, {"target": "gpu-box"}),
        (["resume"], "camp-ceil-partial", ["--local"], resume_ceiling, {"force_local": True}),
        (["model-advisor", "--resume"], ids["partial"], [], resume_advisor, {}),
        (["model-advisor", "--resume"], ids["partial"], ["--local"], resume_advisor, {"force_local": True}),
        (["model-ceiling", "--resume"], "camp-ceil-partial", [], resume_ceiling, {}),
        (
            ["model-ceiling", "--resume"],
            "camp-ceil-partial",
            ["--target", "solver-host"],
            resume_ceiling,
            {"target": "solver-host"},
        ),
    ):
        resume_advisor.reset_mock()
        resume_ceiling.reset_mock()
        rc, out, err = _invoke([*command, campaign_id, "--state-dir", str(state_dir), *flags, "--json"])
        assert rc == ExitCode.OK, out
        assert _parse_result_json(out, err)["payload"]["campaign_id"] == campaign_id
        assert runner.call_count == 1
        assert runner.call_args.args == (campaign_id,)
        assert runner.call_args.kwargs["options"].state_dir == state_dir
        overrides = {key: value for key, value in runner.call_args.kwargs.items() if key in ("target", "force_local")}
        assert overrides == placement
        assert resume_advisor.call_count + resume_ceiling.call_count == 1

    # 7. `workflow resume <profile-capture> --target gpu-box` rejects placement override cleanly (exit 2).
    rc8, out8, err8 = _invoke(
        ["resume", ids["ok"], "--state-dir", str(state_dir), "--target", "gpu-box", "--json"]
    )
    assert rc8 == int(ExitCode.USAGE_ERROR)
    doc8 = _parse_result_json(out8, err8)
    assert doc8["error_code"] == "INVALID_ARGUMENTS"

