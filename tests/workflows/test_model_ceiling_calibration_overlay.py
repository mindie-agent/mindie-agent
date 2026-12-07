# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for Workflow 3 (`model-ceiling`) calibration overlay honesty & zero `_data/` mutation."""

from __future__ import annotations

import base64
import json
import tarfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_sha256
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    CalibrationSkuMismatchError,
    CampaignState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.calibrate_stack import CalibrationBundleIntegrityError
from mindie_agent.workflows.model_ceiling import (
    CeilingUsageError,
    build_model_ceiling_campaign_spec,
    run_model_ceiling,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"
SIM_PROFILES_DIR = REPO_ROOT / "mindie_agent" / "sim" / "backends" / "profiles"

TINY_SYNTHETIC_MODEL: dict[str, Any] = {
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


def _seal_test_manifest(path: Path, doc: dict[str, Any]) -> None:
    doc.pop("bundle_sha256", None)
    doc["bundle_sha256"] = sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _write_calibration_bundle(
    bundle_dir: Path,
    *,
    sku: str,
    soc_arch: str,
    covered_families: list[str],
    fallback_families: list[str],
    phase: str = "phase_b_sim_aligned",
    include_fabric: bool = True,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    if include_fabric:
        curves_dir = bundle_dir / "curves"
        curves_dir.mkdir(parents=True, exist_ok=True)
        (curves_dir / "hccl_profile.json").write_text(
            json.dumps(
                {
                    "schema": "mindie-calibrated-fabric-profile/3",
                    "sku": sku,
                    "status": "calibrated",
                    "env_fingerprint_id": f"env-{sku.lower()}-cann9.1-0123456789abcdef",
                    "usable_for_link_override": True,
                    "tiers": {"d2d_intra_node": {"operations": {"allreduce": {
                        "qualified": True, "timing_mode": "device_event", "beta_ns_per_byte": 1 / 152.0, "alpha_us": 6.5,
                    }}}},
                    "allreduce_effective_gbps": 152.0,
                    "startup_us": 6.5,
                }
            ),
            encoding="utf-8",
        )
    doc: dict[str, Any] = {
        "schema": "mindie-calibration-bundle/1",
        "schema_version": "mindie-calibration-bundle/1",
        "bundle_version": 1,
        "phase": phase,
        "bundle_tier": phase,
        "stack_fingerprint": f"vllm-ascend@0.11.0+cann@9.1+{sku}",
        "env_fingerprint_id": f"env-{sku.lower()}-cann9.1-0123456789abcdef",
        "target_stack": {
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.1",
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": "25.5.0",
        },
        "empirical_summary": {
            "l0_families": {
                fam: {"meas_p50_us": 42.0, "baseline_us": 40.0, "qualified": 3}
                for fam in covered_families
                if fam != "hccl"
            },
            "hccl_summary": {"allreduce_gbps": 152.0} if "hccl" in covered_families else {},
        },
        "sim_alignment": {
            "present": phase == "phase_b_sim_aligned",
            "phase": phase,
            "covered_families": covered_families,
            "baseline_fallback_families": fallback_families,
            "overlay_refs": {
                "fabric_profile": "curves/hccl_profile.json" if include_fabric else None,
            },
        },
    }
    manifest_path = bundle_dir / "calibration_bundle.v1.json"
    doc["artifacts"] = [
        {"path": file.relative_to(bundle_dir).as_posix(), "sha256": sha256(file.read_bytes()).hexdigest()}
        for file in sorted(bundle_dir.rglob("*"))
        if file.is_file() and file.name != "calibration_bundle.v1.json"
    ]
    _seal_test_manifest(manifest_path, doc)
    return manifest_path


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


@pytest.mark.tier1
def test_no_bundle_stamps_sim_builtin_baseline_and_zero_data_mutation(tmp_path: Path) -> None:
    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    sim_prof_before = _snapshot_tree(SIM_PROFILES_DIR)

    out_dir = tmp_path / "baseline_out"
    state_dir = tmp_path / "baseline_state"
    # Keep the real two-phase solve within the test budget with a bounded batch.
    summary = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend910_9392",
        deployment_mode="colocated",
        num_devices=1,
        contexts="256:32",
        mode="analytical",
        calibration_bundle=None,
        out_dir=out_dir,
        solve_kwargs={"max_sequences_per_dp": 2},
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-cal-none"),
    )
    assert summary.state is CampaignState.SUCCEEDED
    report = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["calibration_overlay"]["applied"] is False
    assert report["points"][0]["provenance"] == "sim-builtin-baseline"

    md = (out_dir / "ceiling_summary.md").read_text(encoding="utf-8")
    assert "sim-builtin-baseline" in md
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before
    assert _snapshot_tree(SIM_PROFILES_DIR) == sim_prof_before


@pytest.mark.tier1
@pytest.mark.case_timeout(90)
def test_matching_sku_bundle_read_only_overlay_and_family_transparency(tmp_path: Path) -> None:
    """Apply a sealed fabric overlay to both real solves and verify its effect on the PD handoff."""
    from mindie_agent.integrations.sim_adapter import run_sim_model_ceiling
    from mindie_agent.sim.solve import solve_deployment

    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    sim_prof_before = _snapshot_tree(SIM_PROFILES_DIR)

    bundle_dir = tmp_path / "bundle_a3"
    _write_calibration_bundle(
        bundle_dir,
        sku="Ascend910_9392",
        soc_arch="A3",
        covered_families=["matmul", "hccl"],
        fallback_families=["gmm", "mla", "fia", "moe", "norm", "quant", "recurrent", "dma"],
    )
    bundle_before = _snapshot_tree(bundle_dir)

    model = tmp_path / "config.json"
    model.write_text(
        json.dumps({**TINY_SYNTHETIC_MODEL, "num_hidden_layers": 2}),
        encoding="utf-8", newline="\n",
    )
    baseline = solve_deployment(
        str(model), "Ascend910_9392", deployment_mode="pd_disaggregated",
        mode="simulation", runtime_stack="vllm-ascend", num_devices=2,
        prompt_tokens=128, output_tokens=16, ttft_slo_ms=2000.0, tpot_slo_ms=50.0,
        max_sequences_per_dp=4, granted_workers=1, kv_pooling=False,
    )
    assert baseline["feasible"] is True
    (baseline_handoff,) = baseline["recommended_deployment"]["best_configuration"]["pd_handoffs"]
    baseline_transfer_ms = baseline_handoff["complete_ms"] - baseline_handoff["transfer_submitted_ms"]

    for deployment_mode in ("colocated", "pd_disaggregated"):
        cell = run_sim_model_ceiling(
            model, sku="Ascend910_9392", deployment_mode=deployment_mode,
            calibration_bundle=bundle_dir, include_efficiency_4d=False,
            mode="simulation", num_devices=2, prompt_tokens=128, output_tokens=16,
            ttft_slo_ms=2000.0, tpot_slo_ms=50.0,
            max_sequences_per_dp=4, granted_workers=1,
        )
        assert cell["provenance"] == "user-calibrated-bundle"
        assert "fabric.d2d_intra_node.bw_gbps" in cell["calibration_overlay"]["applied_overrides"]
        recommendation = cell["solve"]["recommended_deployment"]
        assert recommendation["feasible"] is True
        assert recommendation["winner_mode"] == deployment_mode
        winner = recommendation["best_configuration"]
        assert winner["e2e_tps_per_die"] > 0
        if deployment_mode == "pd_disaggregated":
            assert winner["prefill_used_dies"] == winner["decode_used_dies"] == 1
            (handoff,) = winner["pd_handoffs"]
            assert 0 < baseline_transfer_ms < handoff["complete_ms"] - handoff["transfer_submitted_ms"]

    out_dir = tmp_path / "overlay_out"
    state_dir = tmp_path / "overlay_state"
    summary = run_model_ceiling(
        model=model,
        sku="Ascend910_9392",
        deployment_mode="colocated",
        num_devices=1,
        contexts="128:16",
        ttft_sla_ms=2000.0,
        tpot_sla_ms=50.0,
        mode="analytical",
        calibration_bundle=bundle_dir,
        allow_cross_sku_overlay=False,
        force_local=True,
        out_dir=out_dir,
        solve_kwargs={"max_sequences_per_dp": 2},
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-cal-match"),
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK

    report = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert report["provenance"] == "user-calibrated-bundle"
    assert report["confidence_tier"] == "calibrated"
    (point,) = report["points"]
    assert point["feasible"] is True
    assert point["provenance"] == "user-calibrated-bundle"

    cal = report["calibration_overlay"]
    assert cal["applied"] is True
    assert cal["cross_sku_overlay"] is False
    assert cal["bundle_sku"] == "Ascend910_9392"
    assert cal["covered_families"] == ["matmul", "hccl"]
    assert "mla" in cal["baseline_fallback_families"]
    assert "fia" in cal["baseline_fallback_families"]
    assert cal["warnings"] == []

    # Both covered_families and baseline_fallback_families MUST appear in ceiling_summary.md.
    md = (out_dir / "ceiling_summary.md").read_text(encoding="utf-8")
    assert "user-calibrated-bundle" in md
    assert "covered_families" in md and "matmul, hccl" in md
    assert "baseline_fallback_families" in md and "mla" in md and "fia" in md

    # Zero mutations to package _data/, profiles/, or the user bundle directory!
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before
    assert _snapshot_tree(SIM_PROFILES_DIR) == sim_prof_before
    assert _snapshot_tree(bundle_dir) == bundle_before


@pytest.mark.tier0
def test_sku_mismatch_fails_closed_exit_2_with_zero_disk_writes(tmp_path: Path) -> None:
    """Mismatched SKU bundle without --allow-cross-sku-overlay fails closed (exit 2) with 0 writes."""
    bundle_dir = tmp_path / "bundle_b4"
    manifest_path = _write_calibration_bundle(
        bundle_dir,
        sku="Ascend910B4",
        soc_arch="A2",
        covered_families=["matmul"],
        fallback_families=["mla", "hccl"],
    )
    state_dir = tmp_path / "mismatch_state"
    out_dir = tmp_path / "mismatch_out"

    # Single-SKU mismatch -> CalibrationSkuMismatchError (exit 2).
    with pytest.raises(CalibrationSkuMismatchError) as exc_info:
        run_model_ceiling(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend950DT_9582",
            calibration_bundle=manifest_path,
            allow_cross_sku_overlay=False,
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir),
        )
    assert exc_info.value.exit_code is ExitCode.USAGE_ERROR
    assert int(exc_info.value.exit_code) == 2
    assert exc_info.value.error_code == "CALIBRATION_SKU_MISMATCH"
    assert exc_info.value.bundle_sku == "Ascend910B4"
    assert exc_info.value.target_sku == "Ascend950DT_9582"
    assert not state_dir.exists()
    assert not out_dir.exists()

    # Multi-SKU grid containing one mismatched SKU also fails closed before any disk write!
    with pytest.raises(CalibrationSkuMismatchError) as multi_exc:
        run_model_ceiling(
            model=TINY_SYNTHETIC_MODEL,
            skus=["Ascend910B4", "Ascend950DT_9582"],
            calibration_bundle=manifest_path,
            allow_cross_sku_overlay=False,
            out_dir=out_dir,
            options=WorkflowRunOptions(state_dir=state_dir),
        )
    assert multi_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert multi_exc.value.error_code == "CALIBRATION_SKU_MISMATCH"
    assert not state_dir.exists()
    assert not out_dir.exists()


@pytest.mark.tier1
def test_cross_sku_bundle_is_admitted_for_diagnostics_with_warnings(tmp_path: Path) -> None:
    """Explicit admission preserves the diagnostics while the solve uses baseline hardware."""
    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    bundle_dir = tmp_path / "bundle_b4_cross"
    manifest_path = _write_calibration_bundle(
        bundle_dir,
        sku="Ascend910B4",
        soc_arch="A2",
        covered_families=["matmul", "norm"],
        fallback_families=["mla", "fia", "hccl"],
    )

    out_dir = tmp_path / "cross_out"
    state_dir = tmp_path / "cross_state"
    summary = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend950DT_9582",
        deployment_mode="colocated",
        num_devices=1,
        contexts="256:32",
        mode="analytical",
        calibration_bundle=manifest_path,
        allow_cross_sku_overlay=True,
        out_dir=out_dir,
        solve_kwargs={"max_sequences_per_dp": 2},
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-cal-cross"),
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK

    report = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert report["provenance"] == "sim-builtin-baseline"
    assert report["points"][0]["provenance"] == "sim-builtin-baseline"

    cal = report["calibration_overlay"]
    assert cal["admitted"] is True
    assert cal["applied"] is False
    assert cal["warnings"], "Expected non-empty calibration_overlay.warnings on cross-SKU overlay"
    assert any("cross_sku" in w for w in cal["warnings"])
    assert report["warnings"], "Expected non-empty report.warnings on cross-SKU overlay"
    assert cal["covered_families"] == ["matmul", "norm"]
    assert "hccl" in cal["baseline_fallback_families"]

    md = (out_dir / "ceiling_summary.md").read_text(encoding="utf-8")
    assert "sim-builtin-baseline" in md
    assert "cross_sku" in md
    assert "matmul, norm" in md
    assert "mla, fia, hccl" in md
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before


@pytest.mark.tier0
def test_phase_a_empirical_bundle_invalidation_and_malformed_bundle_fail_closed(
    tmp_path: Path,
) -> None:
    """Phase A empirical bundle loads cleanly, changes idempotency key, and bad JSON fails exit 2."""
    b_a = tmp_path / "phase_a_bundle"
    m_a = _write_calibration_bundle(
        b_a,
        sku="Ascend910_9392",
        soc_arch="A3",
        covered_families=[],
        fallback_families=[],
        phase="phase_a_empirical",
        include_fabric=True,
    )
    # Populate empirical_summary only (without sim_alignment.covered_families) to verify fallback inference.
    raw = json.loads(m_a.read_text(encoding="utf-8"))
    raw["empirical_summary"] = {
        "l0_families": {"matmul": {"meas_p50_us": 50.0}},
        "hccl_summary": {"allreduce_gbps": 150.0},
    }
    raw["sim_alignment"] = {"present": False}
    _seal_test_manifest(m_a, raw)

    spec_base, _, _, _, _ = build_model_ceiling_campaign_spec(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend910_9392",
        mode="analytical",
    )
    spec_cal, _, overlays, _, _ = build_model_ceiling_campaign_spec(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend910_9392",
        mode="analytical",
        calibration_bundle=m_a,
    )
    assert spec_base.env_fingerprint_id != spec_cal.env_fingerprint_id
    assert spec_base.units[0].params["calibration_bundle_sha256"] == "none"
    assert spec_cal.units[0].params["calibration_bundle_sha256"] != "none"
    assert set(overlays["Ascend910_9392"]["covered_families"]) == {"matmul", "hccl"}
    assert "mla" in overlays["Ascend910_9392"]["baseline_fallback_families"]

    # Corrupt JSON calibration bundle fails closed with exit 2 and 0 disk writes.
    bad_bundle = tmp_path / "corrupt_bundle.json"
    bad_bundle.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CalibrationBundleIntegrityError) as bad_exc:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9392",
            calibration_bundle=bad_bundle,
        )
    assert bad_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert bad_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"


@pytest.mark.tier1
def test_p1_5_remote_ceiling_stages_all_overlay_members_and_rejects_missing_or_escaped(
    tmp_path: Path,
) -> None:
    """P1-5: Remote model-ceiling stages resource/fabric/primitives overlays into real worker bundle dir."""
    import shlex
    import sys

    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned
    from mindie_agent.offload.executor import RemoteExecResult
    from mindie_agent.offload.router import LocalProbeSnapshot, RemoteHostCandidate

    bundle_dir = tmp_path / "ceil_full_bundle"
    manifest_path = _write_calibration_bundle(
        bundle_dir,
        sku="Ascend910_9382",
        soc_arch="A3",
        covered_families=["matmul", "hccl"],
        fallback_families=["mla", "fia", "moe", "gmm", "norm", "quant", "recurrent", "dma"],
        include_fabric=True,
    )
    rsp_dir = bundle_dir / "sim_overlay"
    rsp_dir.mkdir(parents=True, exist_ok=True)
    prim_dir = rsp_dir / "primitives_overlay"
    prim_dir.mkdir(parents=True, exist_ok=True)
    from mindie_agent.sim.primitives.loader import default_primitives_dir

    primitives = default_primitives_dir()
    primitive_doc = json.loads((primitives / "manifest.json").read_bytes())
    table = primitive_doc["tables"]["Ascend910_9382"]
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = table["file"]
    table_doc = json.loads((primitives / name).read_bytes())
    table_doc["cann_version"] = doc["target_stack"]["cann"]
    table_doc["provenance"].update(
        driver_version=doc["target_stack"]["driver_version"], env_fingerprint_id=doc["env_fingerprint_id"],
    )
    table_doc["envelope_sha256"] = canonical_sha256({k: v for k, v in table_doc.items() if k != "envelope_sha256"})
    table_bytes = json.dumps(table_doc).encode("utf-8")
    (prim_dir / name).write_bytes(table_bytes)
    table.update(cann_version=table_doc["cann_version"], envelope_sha256=table_doc["envelope_sha256"],
                 sha256=sha256(table_bytes).hexdigest())
    primitive_doc["tables"] = {"Ascend910_9382": table}
    (prim_dir / "manifest.json").write_text(json.dumps(primitive_doc), encoding="utf-8")
    (bundle_dir / "diff_report.md").write_text("Calibration run comparison", encoding="utf-8")
    (prim_dir / "cube_curve.json").write_text(json.dumps({"points": [1, 2]}, indent=2), encoding="utf-8")

    doc["sim_alignment"]["overlay_refs"] = {
        "fabric_profile": "curves/hccl_profile.json",
        "primitives_overlay_dir": "sim_overlay/primitives_overlay",
    }
    doc["artifacts"] = [
        {"path": file.relative_to(bundle_dir).as_posix(), "sha256": sha256(file.read_bytes()).hexdigest()}
        for file in sorted(bundle_dir.rglob("*"))
        if file.is_file() and file.name != "calibration_bundle.v1.json"
    ]
    _seal_test_manifest(manifest_path, doc)

    observed: dict[str, Any] = {}

    def _fake_remote_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        tokens = shlex.split(cmd)
        idx = tokens.index("--_sim-cell-worker-b64")
        worker_argv: list[str] = ["--_sim-cell-worker-b64"]
        for tok in tokens[idx + 1 :]:
            if tok in (")", "||", ";"):
                break
            worker_argv.append(tok)
        observed["wire_req"] = json.loads(base64.b64decode("".join(worker_argv[1:])).decode("utf-8"))
        proc = run_owned(ProcessSpec(
            (sys.executable, "-m", "mindie_agent.workflows.model_ceiling", *worker_argv),
            Deadline.from_timeout(timeout_s),
        ))
        assert proc.exit_code == 0, proc.stderr.decode(errors="replace")
        body = json.loads(proc.stdout)
        assert body["ok"] is True, body
        observed["worker_result"] = body["result"]
        return RemoteExecResult(True, 0, proc.stdout.decode(), proc.stderr.decode())

    tier_b = RemoteHostCandidate(
        "worker-a", "worker-a", cpu_cores=32, ram_gib=64.0, available_ram_gib=48.0, c11_accel_cached=True,
    )
    small_local = LocalProbeSnapshot(
        cpu_count=8,
        total_ram_gib=16.0,
        available_ram_gib=10.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    out_rem = tmp_path / "ceil_rem_overlay_out"
    s_rem = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend910_9382",
        deployment_mode="colocated",
        num_devices=2,
        contexts="128:16",
        solve_mode="modeling",
        calibration_bundle=manifest_path,
        target="worker-a",
        local_probe=small_local,
        offload_machines=(tier_b,),
        offload_remote_runner=_fake_remote_runner,
        out_dir=out_rem,
        solve_kwargs={"max_sequences_per_dp": 2},
        options=WorkflowRunOptions(state_dir=tmp_path / "ceil_rem_st", campaign_id="ceil-p15-rem"),
    )
    assert s_rem.state is CampaignState.SUCCEEDED, s_rem.message
    assert observed["wire_req"]["calibration_bundle"] is None
    assert set(observed["wire_req"]["calibration_bundle_stage"]["member_paths"]) == {
        "calibration_bundle.v1.json",
        "diff_report.md",
        "curves/hccl_profile.json",
        "sim_overlay/primitives_overlay/manifest.json",
        "sim_overlay/primitives_overlay/arch22_a3_9382.json",
        "sim_overlay/primitives_overlay/cube_curve.json",
    }
    report = json.loads((out_rem / "ceiling_report.v1.json").read_bytes())
    assert report["offload"]["location"] == "remote"
    assert report["calibration_overlay"]["bundle_sha256"] == json.loads(manifest_path.read_bytes())["bundle_sha256"]
    assert observed["worker_result"]["calibration_overlay"]["bundle_sha256"] == report["calibration_overlay"]["bundle_sha256"]
    (point,) = report["points"]
    assert point["calibration_overlay"]["applied"] is True
    assert observed["worker_result"]["solve"]["recommended_deployment"]["best_configuration"]["feasible"] is True

    # Missing declared overlay fails closed with exit 2.
    profile_path = bundle_dir / "curves" / "hccl_profile.json"
    profile_bytes = profile_path.read_bytes()
    profile_path.unlink()
    with pytest.raises(CalibrationBundleIntegrityError) as miss_exc:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9382",
            calibration_bundle=manifest_path,
        )
    assert miss_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert miss_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"

    # Escaped overlay path fails closed with exit 2.
    profile_path.write_bytes(profile_bytes)
    outside = tmp_path / "outside_hccl.json"
    outside.write_text("{}", encoding="utf-8")
    doc["sim_alignment"]["overlay_refs"]["fabric_profile"] = "../outside_hccl.json"
    _seal_test_manifest(manifest_path, doc)
    with pytest.raises(CalibrationBundleIntegrityError) as esc_exc:
        build_model_ceiling_campaign_spec(
            model=TINY_SYNTHETIC_MODEL,
            sku="Ascend910_9382",
            calibration_bundle=manifest_path,
        )
    assert esc_exc.value.exit_code is ExitCode.USAGE_ERROR
    assert esc_exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"


@pytest.mark.tier1
def test_p1_9_ceiling_persists_placement_and_restores_or_overrides_on_resume(
    tmp_path: Path,
) -> None:
    """P1-9: model-ceiling persists placement intent and restores it on resume unless explicitly overridden."""
    from mindie_agent.integrations.sim_adapter import run_sim_model_ceiling
    from mindie_agent.offload.executor import RemoteExecResult
    from mindie_agent.offload.router import LocalProbeSnapshot, RemoteHostCandidate
    from mindie_agent.workflows.kernel import inspect_campaign
    from mindie_agent.workflows.model_ceiling import resume_model_ceiling

    state_dir = tmp_path / "ceil_place_st"
    out_dir = tmp_path / "ceil_place_out"
    remote_hosts_called: list[str] = []
    solve_kwargs = {"max_sequences_per_dp": 2}
    result = run_sim_model_ceiling(
        TINY_SYNTHETIC_MODEL, sku="Ascend910_9392", num_devices=1, prompt_tokens=128, output_tokens=16,
        tpot_slo_ms=50.0, mode="modeling", allow_unbound_formula=True, granted_workers=1, **solve_kwargs,
    )
    payload = json.dumps({"ok": True, "result": result})

    def _remote_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        remote_hosts_called.append(host)
        return RemoteExecResult(True, 0, payload, "\n__MINDIE_SHM_CLEANED__=1\n")

    tier_b = RemoteHostCandidate(
        "worker-a", "worker-a", cpu_cores=32, ram_gib=64.0, available_ram_gib=48.0, c11_accel_cached=True,
    )
    tier_c = RemoteHostCandidate(
        "worker-b", "worker-b", cpu_cores=32, ram_gib=64.0, available_ram_gib=48.0, c11_accel_cached=True,
    )
    local_probe = LocalProbeSnapshot(
        cpu_count=16,
        total_ram_gib=64.0,
        available_ram_gib=48.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )

    s1 = run_model_ceiling(
        model=TINY_SYNTHETIC_MODEL,
        sku="Ascend910_9392",
        deployment_mode="colocated",
        num_devices=1,
        contexts="128:16",
        solve_mode="modeling",
        target="worker-a",
        local_probe=local_probe,
        offload_machines=(tier_b, tier_c),
        offload_remote_runner=_remote_runner,
        out_dir=out_dir,
        solve_kwargs=solve_kwargs,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="ceil-place-1"),
    )
    assert s1.state is CampaignState.SUCCEEDED
    assert remote_hosts_called == ["worker-a"]

    snap = inspect_campaign(state_dir / "ceil-place-1", include_attempts=False)
    assert snap["campaign"]["state"] == CampaignState.SUCCEEDED.value
    meta = json.loads(str(snap["campaign"]["spec_canonical_json"]))["metadata"]
    assert meta["placement"] == {
        "mode": "remote",
        "target": "worker-a",
        "target_host": "worker-a",
        "force_local": False,
    }

    # Resume with NO placement flags restores target='worker-a'!
    remote_hosts_called.clear()
    s2 = resume_model_ceiling(
        "ceil-place-1",
        local_probe=local_probe,
        offload_machines=(tier_b, tier_c),
        offload_remote_runner=_remote_runner,
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="ceiling_eval"),
    )
    assert s2.state is CampaignState.SUCCEEDED
    assert remote_hosts_called == ["worker-a"]

    # Resume with explicit target override routes to 'gpu-box-2'!
    remote_hosts_called.clear()
    s3 = resume_model_ceiling(
        "ceil-place-1",
        target="worker-b",
        local_probe=local_probe,
        offload_machines=(tier_b, tier_c),
        offload_remote_runner=_remote_runner,
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="ceiling_eval"),
    )
    assert s3.state is CampaignState.SUCCEEDED
    assert remote_hosts_called == ["worker-b"]

    # Resume with explicit force_local=True overrides remote target cleanly without conflict!
    remote_hosts_called.clear()
    s4 = resume_model_ceiling(
        "ceil-place-1",
        force_local=True,
        local_probe=local_probe,
        offload_machines=(tier_b, tier_c),
        offload_remote_runner=_remote_runner,
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="ceiling_eval"),
    )
    assert s4.state is CampaignState.SUCCEEDED
    assert remote_hosts_called == []
    rep_local = json.loads((out_dir / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert rep_local["offload"]["location"] == "local"

    assert rep_local["points"][0]["metrics"]["tpot_ms"] > 0

@pytest.mark.tier0
@pytest.mark.parametrize("workflow_module", ["model_ceiling", "model_advisor"])
def test_stage_includes_all_local_manifest_artifacts(tmp_path: Path, workflow_module: str) -> None:
    import importlib

    from mindie_agent.sim.primitives.loader import verify_calibration_bundle

    workflow = importlib.import_module(f"mindie_agent.workflows.{workflow_module}")
    manifest = _write_calibration_bundle(
        tmp_path, sku="Ascend910_9392", soc_arch="A3",
        covered_families=["hccl"], fallback_families=["matmul"],
    )
    doc = json.loads(manifest.read_bytes())
    contents = {
        "diff_report.md": b"Comparison",
        "env_abi.json": b"{}",
        "subgraph/one_layer_alignment.json": b"{}",
    }
    for name, content in contents.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        doc["artifacts"].append({"path": name, "sha256": sha256(content).hexdigest()})
    doc["artifacts"].append({"path": "remote-only.json", "location_type": "remote_ref"})
    _seal_test_manifest(manifest, doc)

    staged = workflow._build_calibration_bundle_stage(manifest)
    assert set(staged["member_paths"]) == {
        manifest.name, "curves/hccl_profile.json", *contents,
    }
    restored = workflow._extract_calibration_bundle_stage(staged, tmp_path / "restored")
    assert verify_calibration_bundle(restored).manifest_sha256 == doc["bundle_sha256"]


def test_staging_rejects_oversized_tar_members_before_publication(
    tmp_path: Path,
) -> None:
    from mindie_agent.workflows import calibration_staging, model_ceiling

    member = tarfile.TarInfo("calibration_bundle.v1.json")
    member.size = calibration_staging._MAX_BUNDLE_BYTES + 1
    oversized = tmp_path / "oversized.bin"
    archive_path = tmp_path / "oversized.tar.gz"
    with oversized.open("wb") as stream:
        stream.truncate(member.size)
    with tarfile.open(archive_path, mode="w:gz") as archive, oversized.open("rb") as stream:
        archive.addfile(member, stream)
    stage_doc = {
        "schema": "mindie-calibration-bundle-stage/1",
        "manifest_relpath": member.name,
        "archive_tar_gz_b64": base64.b64encode(archive_path.read_bytes()).decode("ascii"),
    }
    dest = tmp_path / "staging"
    with pytest.raises(CeilingUsageError, match="Extracted calibration bundle exceeds") as exc:
        model_ceiling._extract_calibration_bundle_stage(stage_doc, dest)

    assert exc.value.error_code == "CALIBRATION_BUNDLE_INVALID"
    assert not (dest / member.name).exists()
