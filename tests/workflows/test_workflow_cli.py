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

import pytest
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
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
    "reconcile",
    "resume",
    "status",
)
UNIFIED_EXIT_CODES: list[int] = [0, 1, 2, 3, 4, 10, 11, 130]

SUBCOMMAND_REQUIRED_FLAGS: dict[str, set[str]] = {
    "calibrate-stack": {
        "--framework",
        "--cann",
        "--sku",
        "--host",
        "--profile",
        "--out",
        "--summary-out",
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

    # 1. Succeeded calibrate-stack campaign
    spec_ok = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-cal-ok",
        stages=(StageSpec(stage_id="S0_PREFLIGHT", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S0_PREFLIGHT", unit_order=0, params={"op": "matmul"}),
            WorkUnitSpec(unit_id="u2", stage_id="S0_PREFLIGHT", unit_order=1, params={"op": "rmsnorm"}),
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
        ctx.register_pre_dispatch(remote_job_id="job-unk-1", metadata={"endpoint": "/start_cal"})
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

    # 3. Partial calibrate-stack campaign
    spec_partial = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-cal-partial",
        max_failures=1,
        stages=(StageSpec(stage_id="S1_ENV", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u_scan", stage_id="S1_ENV", unit_order=0, params={"op": "gmm"}, max_retries=0),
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

    return {"ok": "camp-cal-ok", "unk": "camp-cal-unk", "partial": "camp-cal-partial"}


@pytest.mark.tier0
def test_root_and_subcommand_schemas_and_lazy_import_hygiene() -> None:
    from tests.gates.isolated_python import check_in_fresh_python

    check_in_fresh_python(
        "from tests.workflows.test_workflow_cli import _check_schema_imports; _check_schema_imports()"
    )


def _check_schema_imports() -> None:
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
    assert "calibrate-stack" in out_h and "reconcile" in out_h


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
    assert {c["campaign_id"] for c in doc_wf["payload"]["campaigns"]} == set(ids.values())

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


def _write_offline_fit_capture(path: Path, index: int) -> Path:
    doc = {
        "schema_version": "mindie-sim.primitive-fit-capture/1",
        "capture_uri": f"capture://archive/cli/{str(index) * 64}",
        "environment": {
            "sku": "Ascend950DT_9582",
            "cann_version": "9.3.0",
            "driver_version": "25.6.rc1",
            "env_fingerprint_id": "a5-cli-archive",
            "calibration_clock_mhz": 1650,
        },
        "primitives": [
            {
                "primitive": "P01_datacopy",
                "metric": "hbm_read_bytes_per_s",
                "value": 1e12 + index * 1e10,
                "l2_cached": False,
                "working_set_bytes": 1024**3,
            }
            for _ in range(5)
        ],
        "fabric": [
            {
                "tier": "d2d_intra_node",
                "collective": "allgather",
                "wire_bytes": index * 1048576,
                "duration_us": 10 + index * 20,
                "qualified": True,
                "timing_mode": "device_event",
            }
            for _ in range(5)
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.mark.tier1
def test_real_calibrate_stack_dispatch_dry_run_and_reconcile_guard(tmp_path: Path) -> None:
    """Real calibrate-stack CLI dispatch, dry-run preview, retired command errors, and reconcile guard."""
    state_dir = tmp_path / "dispatch_state"
    ids = _seed_campaigns(state_dir)

    # 1. Dry-run preview with --from-stage and --allow-cross-sku-overlay creates zero campaign files.
    dry_state = tmp_path / "dry_never_created"
    rc_dry, out_dry, err_dry = _invoke(
        [
            "calibrate-stack",
            "--framework",
            "vllm-ascend@0.11",
            "--cann",
            "9.1",
            "--sku",
            "Ascend910_9392",
            "--profile",
            "quick",
            "--allow-cross-sku-overlay",
            "--from-stage",
            "l0_curves",
            "--state-dir",
            str(dry_state),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_dry == 0
    doc_dry = _parse_result_json(out_dry, err_dry)
    assert doc_dry["payload"]["dry_run"] is True
    assert doc_dry["payload"]["state"] == "PENDING"
    assert doc_dry["payload"]["counts"]["would_execute"] > 0
    assert not dry_state.exists()

    # 2. Removed legacy workflows are rejected as invalid CLI arguments.
    for retired in ("model-advisor", "model-ceiling", "profile-capture"):
        rc_ret, out_ret, err_ret = _invoke([retired, "--json"])
        assert rc_ret == int(ExitCode.USAGE_ERROR)
        doc_ret = _parse_result_json(out_ret, err_ret)
        assert doc_ret["error_code"] == "INVALID_ARGUMENTS"

    # 3. resume on NEEDS_RECONCILE campaign without --reconcile-confirmed fails closed with exit 11.
    rc5, out5, err5 = _invoke(["resume", ids["unk"], "--state-dir", str(state_dir), "--json"])
    assert rc5 == int(ExitCode.UNCERTAIN)
    doc5 = _parse_result_json(out5, err5)
    assert doc5["outcome"] == "unknown"
    assert doc5["effect_state"] == "unknown"
    assert doc5["retryable"] is False
    assert doc5["reconcile_command"]


@pytest.mark.tier1
def test_workflow_subcommand_resume_flag_loads_persisted_spec_and_summary_out_flag(
    tmp_path: Path,
) -> None:
    """`calibrate-stack --resume ID` loads persisted spec cleanly; `--summary-out` separates summary JSON."""
    state_dir = tmp_path / "cli_resume_state"
    cap1 = _write_offline_fit_capture(tmp_path / "cap1.json", 1)
    cap2 = _write_offline_fit_capture(tmp_path / "cap2.json", 2)
    bundle_dir = tmp_path / "bundle_target"
    summary_file = tmp_path / "custom_summary.json"

    # 1. `calibrate-stack --out <dir> --summary-out <file>` separates bundle dir vs summary JSON path.
    rc_run, out_run, err_run = _invoke(
        [
            "calibrate-stack",
            "--offline",
            "--fit-capture",
            str(cap1),
            "--fit-capture",
            str(cap2),
            "--state-dir",
            str(state_dir),
            "--campaign-id",
            "cal-out-sep",
            "--out",
            str(bundle_dir),
            "--summary-out",
            str(summary_file),
            "--json",
        ]
    )
    assert rc_run == 0, out_run
    doc_run = _parse_result_json(out_run, err_run)
    assert doc_run["payload"]["campaign_id"] == "cal-out-sep"
    assert doc_run["payload"]["state"] == "SUCCEEDED"
    assert (bundle_dir / "calibration_bundle.v2.json").is_file()
    assert summary_file.is_file()
    summary_payload = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary_payload["campaign_id"] == "cal-out-sep"
    assert summary_payload["state"] == "SUCCEEDED"

    # 2. `calibrate-stack --resume <id>` loads persisted spec cleanly and skips already-succeeded units.
    rc1, out1, err1 = _invoke(
        ["calibrate-stack", "--resume", "cal-out-sep", "--state-dir", str(state_dir), "--json"]
    )
    assert rc1 == 0, out1
    doc1 = _parse_result_json(out1, err1)
    assert doc1["payload"]["campaign_id"] == "cal-out-sep"
    assert doc1["payload"]["state"] == "SUCCEEDED"

    # 3. `resume <id> --retry-failed --max-failures 2` also resumes persisted campaign cleanly.
    rc2, out2, err2 = _invoke(
        ["resume", "cal-out-sep", "--state-dir", str(state_dir), "--retry-failed", "--max-failures", "2", "--json"]
    )
    assert rc2 == 0, out2
    doc2 = _parse_result_json(out2, err2)
    assert doc2["payload"]["campaign_id"] == "cal-out-sep"
    assert doc2["payload"]["state"] == "SUCCEEDED"

    # 4. `calibrate-stack --resume` without campaign ID fails closed with exit 2.
    rc3, out3, err3 = _invoke(["calibrate-stack", "--resume", "--state-dir", str(state_dir), "--json"])
    assert rc3 == int(ExitCode.USAGE_ERROR)
    doc3 = _parse_result_json(out3, err3)
    assert doc3["error_code"] == "INVALID_ARGUMENTS"

    # 5. Schema exposes --summary-out on calibrate-stack.
    rc_s, out_s, err_s = _invoke(["calibrate-stack", "--schema"])
    assert rc_s == 0 and err_s == ""
    schema_doc = json.loads(out_s)
    flags = {f for opt in schema_doc["options"] for f in opt.get("flags", [])}
    assert "--summary-out" in flags

