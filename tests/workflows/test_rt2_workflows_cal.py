# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RT2 closure tests for workflows & calibration (RT-P2-011, RT-P2-012, RT-P2-015, RT-P2-023)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import cli as workflow_cli
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    StageSpec,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import discover_calibration_bundle
from mindie_agent.workflows.kernel import CampaignKernel, validate_workflow_model_target
from mindie_agent.workflows.model_advisor import AdvisorUsageError, run_model_advisor
from mindie_agent.workflows.model_ceiling import CeilingUsageError, run_model_ceiling

TINY_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 1,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 8192,
    "torch_dtype": "bfloat16",
}


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_tiny_ckpt(tmp_path: Path, name: str = "tiny_ckpt") -> Path:
    ckpt = tmp_path / name
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
    return ckpt


def _write_bundle_file(
    target_path: Path,
    *,
    sku: str,
    soc_arch: str = "A2",
    driver_version: str = "25.5.0",
    generated_at_utc: str = "2026-11-30T10:00:00Z",
    phase: str = "phase_b_sim_aligned",
    framework: str = "vllm-ascend@0.11.0",
    cann: str = "9.1",
    covered_families: list[str] | None = None,
    overlay_refs: dict[str, Any] | None = None,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    covered = covered_families if covered_families is not None else ["matmul", "hccl"]
    doc: dict[str, Any] = {
        "schema": "mindie-calibration-bundle/1",
        "schema_version": "mindie-calibration-bundle/1",
        "privacy_verified": True,
        "bundle_version": 1,
        "phase": phase,
        "bundle_tier": phase,
        "generated_at_utc": generated_at_utc,
        "stack_fingerprint": f"{framework}+cann@{cann}+{sku}",
        "target_stack": {
            "framework": framework,
            "cann": cann,
            "driver_version": driver_version,
            "sku": sku,
            "soc_arch": soc_arch,
        },
        "artifacts": [],
        "empirical_summary": {
            "l0_families": {
                fam: {"meas_p50_us": 42.0, "baseline_us": 40.0, "qualified": 3}
                for fam in covered
                if fam != "hccl"
            },
            "hccl_summary": {"allreduce_gbps": 152.0} if "hccl" in covered else {},
        },
        "sim_alignment": {
            "present": phase == "phase_b_sim_aligned",
            "phase": phase,
            "covered_families": covered,
            "baseline_fallback_families": ["fia"],
            "overlay_refs": overlay_refs if overlay_refs is not None else {},
        },
    }
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    target_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return target_path


def _run_wf_cli(argv: list[str]) -> tuple[int, dict[str, Any], str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc = workflow_cli.main(argv, stdout=out_buf, stderr=err_buf)
    parsed = json.loads(out_buf.getvalue().strip()) if out_buf.getvalue().strip() else {}
    return rc, parsed, err_buf.getvalue()


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso"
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
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    monkeypatch.delenv("MINDIE_OUTPUT_FORMAT", raising=False)
    return iso


# ---------------------------------------------------------------------------
# RT-P2-011: Model target validation across model-ceiling & model-advisor
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize(
    "argv",
    [
        ["model-ceiling", "--model", "bogus_catalog_model_xyz_999", "--sku", "Ascend910B4-1", "--dry-run", "--json"],
        [
            "model-ceiling",
            "--model",
            "bogus_catalog_model_xyz_999",
            "--sku",
            "Ascend910B4-1",
            "--analytical-preview",
            "--dry-run",
            "--json",
        ],
        ["model-advisor", "--model", "bogus_catalog_model_xyz_999", "--sku", "Ascend910B4-1", "--dry-run", "--json"],
        [
            "model-advisor",
            "--model",
            "bogus_catalog_model_xyz_999",
            "--sku",
            "Ascend910B4-1",
            "--analytical-only",
            "--dry-run",
            "--json",
        ],
    ],
)
def test_rt_p2_011_rejects_bogus_bare_model_id_rc2_zero_writes(
    argv: list[str], _isolate_env: Path
) -> None:
    rc, doc, err = _run_wf_cli(argv)
    assert rc == int(ExitCode.USAGE_ERROR), f"{argv} returned rc={rc} err={err!r} doc={doc}"
    assert doc["is_error"] is True
    assert doc["exit_code"] == int(ExitCode.USAGE_ERROR)
    expected_error = "INVALID_ARGUMENTS"
    assert doc["error_code"] == expected_error
    assert _snapshot_tree(_isolate_env) == {}


@pytest.mark.tier1
def test_rt_p2_011_python_api_and_allowed_model_targets(tmp_path: Path) -> None:
    state_dir = tmp_path / "unused_state"
    with pytest.raises(CeilingUsageError) as exc_ceil:
        run_model_ceiling(
            model="bogus_catalog_model_xyz_999",
            sku="Ascend910B4-1",
            options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
        )
    assert exc_ceil.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_ceil.value.error_code == "INVALID_ARGUMENTS"

    with pytest.raises(AdvisorUsageError) as exc_adv:
        run_model_advisor(
            model="bogus_catalog_model_xyz_999",
            sku="Ascend910B4-1",
            use_sim=False,
            options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
        )
    assert exc_adv.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_adv.value.error_code == "INVALID_ARGUMENTS"
    assert not state_dir.exists()

    # Allowed targets: existing local path, remote host:/path, catalog ID, --allow-unverified-model.
    ckpt_dir = _make_tiny_ckpt(tmp_path)
    assert validate_workflow_model_target(ckpt_dir).source_kind == "local_dir"
    assert validate_workflow_model_target(ckpt_dir / "config.json").source_kind == "local_file"

    remote_t = validate_workflow_model_target("asc-01:/models/qwen3")
    assert remote_t.source_kind == "remote_path"
    assert remote_t.remote_host == "asc-01" and remote_t.remote_path == "/models/qwen3"

    cat_t = validate_workflow_model_target("deepseek-r1")
    assert cat_t.source_kind == "catalog"

    unver_t = validate_workflow_model_target("bogus_catalog_model_xyz_999", allow_unverified_model=True)
    assert unver_t.source_kind == "unverified_identifier"

    # CLI acceptance across model-ceiling (--analytical-preview) and model-advisor (--analytical-only).
    for argv in (
        ["model-ceiling", "--model", str(ckpt_dir), "--sku", "Ascend910B4-1", "--analytical-preview", "--dry-run", "--json"],
        ["model-ceiling", "--model", "asc-01:/models/qwen3", "--sku", "Ascend910B4-1", "--analytical-preview", "--dry-run", "--json"],
        ["model-ceiling", "--model", "deepseek-r1", "--sku", "Ascend910B4-1", "--analytical-preview", "--dry-run", "--json"],
        [
            "model-ceiling",
            "--model",
            "bogus_catalog_model_xyz_999",
            "--sku",
            "Ascend910B4-1",
            "--analytical-preview",
            "--allow-unverified-model",
            "--dry-run",
            "--json",
        ],
        ["model-advisor", "--model", str(ckpt_dir), "--sku", "Ascend910B4-1", "--analytical-only", "--dry-run", "--json"],
        ["model-advisor", "--model", "asc-01:/models/qwen3", "--sku", "Ascend910B4-1", "--analytical-only", "--dry-run", "--json"],
        ["model-advisor", "--model", "deepseek-r1", "--sku", "Ascend910B4-1", "--analytical-only", "--dry-run", "--json"],
        [
            "model-advisor",
            "--model",
            "bogus_catalog_model_xyz_999",
            "--sku",
            "Ascend910B4-1",
            "--analytical-only",
            "--allow-unverified-model",
            "--dry-run",
            "--json",
        ],
    ):
        rc, doc, err = _run_wf_cli(argv)
        assert rc == 0, f"Expected rc=0 for {argv}, got rc={rc} err={err!r} doc={doc}"
        assert doc["is_error"] is False


# ---------------------------------------------------------------------------
# RT-P2-012: Unified calibration bundle auto-discovery (flat + nested + both workflows)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_rt_p2_012_discover_flat_and_nested_freshest_ignores_bad_bundles(_isolate_env: Path) -> None:
    data_home = _isolate_env / "data"
    cal_root = data_home / "calibrations"
    cal_root.mkdir(parents=True, exist_ok=True)

    # Distractors: corrupt JSON, wrong schema, broken overlay_ref, mismatched SKU.
    (cal_root / "corrupt.json").write_text("{not-json", encoding="utf-8")
    (cal_root / "wrong_schema.json").write_text(json.dumps({"schema": "other/1", "sku": "Ascend910B4-1"}), encoding="utf-8")
    _write_bundle_file(
        cal_root / "broken_overlay.json",
        sku="Ascend910B4-1",
        generated_at_utc="2026-12-31T23:59:59Z",
        overlay_refs={"fabric_profile": "curves/missing.json"},
    )
    _write_bundle_file(
        cal_root / "wrong_sku.json",
        sku="Ascend910_9392",
        soc_arch="A3",
        generated_at_utc="2026-12-31T23:59:59Z",
    )

    # Flat valid bundle (older) vs nested subdir valid bundle (fresher).
    flat_older = _write_bundle_file(
        cal_root / "flat_a2.json",
        sku="Ascend910B4-1",
        generated_at_utc="2026-11-29T08:00:00Z",
    )
    before_snap = _snapshot_tree(data_home)
    found_flat = discover_calibration_bundle("Ascend910B4-1", data_home=data_home)
    assert found_flat == flat_older
    assert _snapshot_tree(data_home) == before_snap  # Strictly read-only

    nested_fresher = _write_bundle_file(
        cal_root / "cluster_a" / "run_02" / "calibration_bundle.v1.json",
        sku="Ascend910B4-1",
        generated_at_utc="2026-11-30T12:00:00Z",
    )
    found_nested = discover_calibration_bundle("Ascend910B4-1", data_home=data_home)
    assert found_nested == nested_fresher

    # Flat bundle newer than nested must deterministically win.
    flat_newest = _write_bundle_file(
        cal_root / "flat_newest.json",
        sku="Ascend910B4-1",
        generated_at_utc="2026-11-30T18:30:00Z",
    )
    os.utime(flat_newest, (1_700_000_000, 1_700_000_000))  # Older mtime, newer generated_at_utc
    assert discover_calibration_bundle("Ascend910B4-1", data_home=data_home) == flat_newest


@pytest.mark.tier1
@pytest.mark.parametrize("layout", ["flat", "nested"])
def test_rt_p2_012_autodiscovery_and_override_in_both_workflows(
    layout: str, tmp_path: Path, _isolate_env: Path
) -> None:
    data_home = _isolate_env / "data"
    cal_root = data_home / "calibrations"
    ckpt_dir = _make_tiny_ckpt(tmp_path)

    if layout == "flat":
        auto_path = _write_bundle_file(cal_root / "auto_a2.json", sku="Ascend910B4-1")
    else:
        auto_path = _write_bundle_file(
            cal_root / "nested" / "sub" / "calibration_bundle.v1.json", sku="Ascend910B4-1"
        )
    # Add mismatched & invalid distractors in calibrations dir.
    _write_bundle_file(cal_root / "mismatched.json", sku="Ascend910_9392", soc_arch="A3")
    (cal_root / "bad.json").write_text("not json", encoding="utf-8")

    # 1. model-advisor (--analytical-only / use_sim=False) auto-discovers and emits applied=True + auto_discovered=True.
    adv_out = tmp_path / f"adv_out_{layout}"
    adv_sum = run_model_advisor(
        model=ckpt_dir,
        sku="Ascend910B4-1",
        num_cards=8,
        max_model_len=1024,
        max_num_seqs=16,
        use_sim=False,
        out_dir=adv_out,
        options=WorkflowRunOptions(state_dir=tmp_path / f"adv_state_{layout}"),
    )
    assert adv_sum.state is CampaignState.SUCCEEDED
    adv_rep = json.loads((adv_out / "advisor_report.v1.json").read_text(encoding="utf-8"))
    adv_cal = adv_rep["calibration_overlay"]
    assert adv_cal["admitted"] is True
    assert adv_cal["applied"] is False
    assert adv_cal["auto_discovered"] is True
    assert Path(adv_cal["bundle_path"]).resolve() == auto_path.resolve()

    # 2. model-ceiling (--analytical-preview CLI) auto-discovers and emits applied=True + auto_discovered=True.
    rc, preview_doc, err = _run_wf_cli(
        [
            "model-ceiling",
            "--model",
            str(ckpt_dir),
            "--sku",
            "Ascend910B4-1",
            "--analytical-preview",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0, err
    prev_cal = preview_doc["payload"]["calibration_overlay"]
    assert prev_cal["admitted"] is True
    assert prev_cal["applied"] is False
    assert prev_cal["auto_discovered"] is True
    assert Path(prev_cal["bundle_path"]).resolve() == auto_path.resolve()

    # 3. model-ceiling (full run_model_ceiling) auto-discovers and emits applied=True + auto_discovered=True.
    ceil_out = tmp_path / f"ceil_out_{layout}"
    ceil_sum = run_model_ceiling(
        model=ckpt_dir,
        sku="Ascend910B4-1",
        num_devices=2,
        contexts="256:32",
        mode="analytical",
        deployment_mode="colocated",
        out_dir=ceil_out,
        options=WorkflowRunOptions(state_dir=tmp_path / f"ceil_state_{layout}"),
    )
    assert ceil_sum.state is CampaignState.SUCCEEDED
    ceil_rep = json.loads((ceil_out / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    ceil_cal = ceil_rep["calibration_overlay"]
    assert ceil_cal["admitted"] is True
    assert ceil_cal["applied"] is False
    assert ceil_cal["auto_discovered"] is True
    assert Path(ceil_cal["bundle_path"]).resolve() == auto_path.resolve()

    # 4. Explicit --calibration-bundle override disables auto_discovered while keeping applied=True.
    explicit_path = _write_bundle_file(tmp_path / "explicit_a2.json", sku="Ascend910B4-1")
    rc_exp, exp_doc, err_exp = _run_wf_cli(
        [
            "model-ceiling",
            "--model",
            str(ckpt_dir),
            "--sku",
            "Ascend910B4-1",
            "--analytical-preview",
            "--calibration-bundle",
            str(explicit_path),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_exp == 0, err_exp
    exp_cal = exp_doc["payload"]["calibration_overlay"]
    assert exp_cal["admitted"] is True
    assert exp_cal["applied"] is False
    assert exp_cal["auto_discovered"] is False
    assert Path(exp_cal["bundle_path"]).resolve() == explicit_path.resolve()

    adv_exp_out = tmp_path / f"adv_exp_out_{layout}"
    run_model_advisor(
        model=ckpt_dir,
        sku="Ascend910B4-1",
        num_cards=8,
        max_model_len=1024,
        max_num_seqs=16,
        use_sim=False,
        calibration_bundle=explicit_path,
        out_dir=adv_exp_out,
        options=WorkflowRunOptions(state_dir=tmp_path / f"adv_exp_state_{layout}"),
    )
    adv_exp_cal = json.loads((adv_exp_out / "advisor_report.v1.json").read_text(encoding="utf-8"))["calibration_overlay"]
    assert adv_exp_cal["admitted"] is True
    assert adv_exp_cal["applied"] is False
    assert adv_exp_cal["auto_discovered"] is False
    assert Path(adv_exp_cal["bundle_path"]).resolve() == explicit_path.resolve()


# ---------------------------------------------------------------------------
# RT-P2-015: Ephemeral dry-run returns campaign_id=None, persisted=False, ephemeral_dry_run=True
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_rt_p2_015_ephemeral_dry_run_honesty_across_kernel_and_workflows(
    tmp_path: Path, _isolate_env: Path
) -> None:
    ckpt_dir = _make_tiny_ckpt(tmp_path)
    state_dir = tmp_path / "ephemeral_state"

    # 1. CampaignKernel unpersisted dry-run.
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="camp-not-persisted",
        stages=(StageSpec(stage_id="S0", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u0", stage_id="S0", unit_order=0),),
    )
    kernel = CampaignKernel(state_dir=state_dir)
    dry_sum = kernel.run(
        spec,
        lambda _ctx: UnitExecutionResult(state=UnitState.SUCCEEDED),
        options=WorkflowRunOptions(dry_run=True),
    )
    assert dry_sum.campaign_id is None
    assert dry_sum.persisted is False
    assert dry_sum.ephemeral_dry_run is True
    assert dry_sum.resume_command == ""
    assert dry_sum.state_dir == ""
    assert not state_dir.exists()
    d = dry_sum.to_dict()
    assert d["campaign_id"] is None and d["persisted"] is False and d["ephemeral_dry_run"] is True

    # 2. model-advisor & model-ceiling dry-run summaries.
    adv_dry = run_model_advisor(
        model=ckpt_dir,
        sku="Ascend910B4-1",
        use_sim=False,
        options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
    )
    assert adv_dry.campaign_id is None and adv_dry.persisted is False
    assert adv_dry.ephemeral_dry_run is True and adv_dry.resume_command == ""

    ceil_dry = run_model_ceiling(
        model=ckpt_dir,
        sku="Ascend910B4-1",
        options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
    )
    assert ceil_dry.campaign_id is None and ceil_dry.persisted is False
    assert ceil_dry.ephemeral_dry_run is True and ceil_dry.resume_command == ""
    assert not state_dir.exists()

    # 3. model-ceiling --analytical-preview --dry-run CLI payload.
    rc, prev_doc, err = _run_wf_cli(
        [
            "model-ceiling",
            "--model",
            str(ckpt_dir),
            "--sku",
            "Ascend910B4-1",
            "--analytical-preview",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0, err
    assert prev_doc["payload"]["campaign_id"] is None
    assert prev_doc["payload"]["persisted"] is False
    assert prev_doc["payload"]["ephemeral_dry_run"] is True

    # 4. Previewing an already-persisted campaign preserves campaign_id & persisted=True.
    live_sum = kernel.run(spec, lambda _ctx: UnitExecutionResult(state=UnitState.SUCCEEDED), install_signal_handlers=False)
    assert live_sum.campaign_id == "camp-not-persisted" and live_sum.persisted is True
    persisted_preview = kernel.run(
        spec,
        lambda _ctx: UnitExecutionResult(state=UnitState.SUCCEEDED),
        options=WorkflowRunOptions(dry_run=True),
    )
    assert persisted_preview.campaign_id == "camp-not-persisted"
    assert persisted_preview.persisted is True
    assert persisted_preview.ephemeral_dry_run is False
    assert "camp-not-persisted" in persisted_preview.resume_command


# ---------------------------------------------------------------------------
# RT-P2-023: --sku / --skus alias parity across workflows
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize(
    "argv",
    [
        ["model-advisor", "--model", "deepseek-r1", "--sku", "Ascend910B4-1", "--dry-run", "--json"],
        ["model-advisor", "--model", "deepseek-r1", "--skus", "Ascend910B4-1", "--dry-run", "--json"],
        ["calibrate-stack", "--profile", "quick", "--sku", "Ascend910B4-1", "--dry-run", "--json"],
        ["calibrate-stack", "--profile", "quick", "--skus", "Ascend910B4-1", "--dry-run", "--json"],
        ["model-ceiling", "--model", "deepseek-r1", "--sku", "Ascend910B4-1", "--analytical-preview", "--dry-run", "--json"],
        ["model-ceiling", "--model", "deepseek-r1", "--skus", "Ascend910B4-1,Ascend910_9392", "--analytical-preview", "--dry-run", "--json"],
    ],
)
def test_rt_p2_023_sku_and_skus_aliases_accepted_cleanly(argv: list[str]) -> None:
    rc, doc, err = _run_wf_cli(argv)
    assert rc == 0, f"Expected rc=0 for {argv}, got rc={rc} err={err!r} doc={doc}"
    assert doc["is_error"] is False
