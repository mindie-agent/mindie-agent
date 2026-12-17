# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import hashlib
import json
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent.core.outcome import ExitCode, PreconditionError
from mindie_agent.integrations.sim_adapter import load_sim_calibration_bundle
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.primitives.loader import load_primitives, verify_calibration_bundle
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import FailureClass, UnitState, WorkflowRunOptions
from mindie_agent.workflows.calibrate_stack import (
    CalibrationBundleIntegrityError,
    load_calibration_bundle,
    read_calibration_manifest,
    run_calibrate_stack,
)
from mindie_agent.workflows.cli import main
from mindie_agent.workflows.kernel import inspect_campaign


def _write_fit_capture(path: Path, index: int) -> str:
    doc = {
        "schema_version": "mindie-sim.primitive-fit-capture/1",
        "capture_uri": f"capture://archive/fixture/{str(index) * 64}",
        "environment": {
            "sku": "Ascend950DT_9582", "cann_version": "9.3.0", "driver_version": "25.6.rc1",
            "env_fingerprint_id": "a5-archive", "calibration_clock_mhz": 1650,
        },
        "primitives": [{
            "primitive": "P01_datacopy", "metric": "hbm_read_bytes_per_s",
            "value": 1e12 + index * 1e10, "l2_cached": False, "working_set_bytes": 1024**3,
        } for _ in range(5)],
        "fabric": [{
            "tier": "d2d_intra_node", "collective": "allreduce",
            "wire_bytes": index * 1048576, "duration_us": 10 + index * 20,
            "qualified": True, "timing_mode": "device_event",
        } for _ in range(5)],
    }
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.tier1
def test_offline_repeatable_captures_seal_primitive_and_fabric_members(tmp_path: Path) -> None:
    captures = [tmp_path / f"capture{index}.json" for index in (1, 2)]
    hashes = [_write_fit_capture(path, index) for index, path in enumerate(captures, 1)]
    state = tmp_path / "campaigns"
    output = tmp_path / "out"
    stdout = StringIO()
    result = main([
        "calibrate-stack", "--offline", "--fit-capture", str(captures[0]), "--fit-capture", str(captures[1]),
        "--state-dir", str(state), "--campaign-id", "archive", "--out", str(output), "--json",
    ], stdout=stdout)
    assert result == 0, stdout.getvalue()
    manifest = load_calibration_bundle(output, target_sku="a5")
    assert manifest.schema_version == "mindie-calibration-bundle/2"
    assert set(manifest.sim_alignment.overlay_refs) == {"primitives_overlay_dir", "fabric_profile"}
    raw_bundle, manifest_file = read_calibration_manifest(output, failure=ValueError)
    sim = load_sim_calibration_bundle(manifest_file, target_sku="Ascend950DT_9582")
    assert raw_bundle["fit_capture_hashes"] == sorted(hashes)
    assert raw_bundle["holdout_capture_hashes"] == []
    verified = verify_calibration_bundle(manifest_file)
    assert verified.primitives_overlay_dir.present
    bound_table = load_primitives(sim["sku_id"], primitives_dir=Slot.of(verified.primitives_overlay_dir.value))
    assert bound_table.provenance.calibrated
    snapshot = inspect_campaign(state / "archive")
    assert [unit["stage_id"] for unit in snapshot["units"]] == ["env_abi", "primitive_fit"]
    assert sum(artifact["schema_version"] == "mindie-sim.primitive-fit-capture/1"
               for artifact in snapshot["units"][1]["artifacts"]) == 2


@pytest.mark.tier0
def test_offline_fit_capture_rejects_directory(tmp_path: Path) -> None:
    stdout = StringIO()
    state = tmp_path / "campaigns"
    rc = main([
        "calibrate-stack", "--offline", "--fit-capture", str(tmp_path), "--state-dir", str(state), "--json",
    ], stdout=stdout)
    assert rc == ExitCode.USAGE_ERROR
    result = json.loads(stdout.getvalue())
    assert result["error_code"] == "CALIBRATION_USAGE_ERROR"
    assert "--fit-capture requires a file" in result["message"]
    assert not state.exists()


@pytest.mark.tier0
def test_calibrate_stack_classifies_failed_precondition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    capture = tmp_path / "capture.json"
    _write_fit_capture(capture, 1)

    def unavailable(*_args):
        raise PreconditionError("TORCH_NPU_UNAVAILABLE", "Unsupported runtime", "Install torch_npu.")

    monkeypatch.setattr(calibrate_stack, "_run_primitive_fit", unavailable)
    summary = run_calibrate_stack(
        offline=True, fit_captures=(capture,),
        options=WorkflowRunOptions(state_dir=tmp_path / "campaigns", campaign_id="unavailable"),
    )
    fit_unit = inspect_campaign(Path(summary.state_dir))["units"][1]
    assert fit_unit["stage_id"] == "primitive_fit"
    assert fit_unit["state"] == UnitState.FAILED_TERMINAL
    assert fit_unit["last_error_class"] == FailureClass.TERMINAL_CONFIG
    assert fit_unit["last_error_code"] == "TORCH_NPU_UNAVAILABLE"


@pytest.mark.tier1
@pytest.mark.parametrize("prohibited", ["per_op_lut", "resource_services_profile"])
def test_structured_holdout_custody_rejects_nested_blackbox(tmp_path: Path, prohibited: str) -> None:
    captures = [tmp_path / f"capture{index}.json" for index in (1, 2)]
    for index, path in enumerate(captures, 1):
        _write_fit_capture(path, index)
    observations = tmp_path / "observations.json"
    observations.write_text(json.dumps({
        "cases": [{"phase": "prefill", "elapsed_span_ms": 10, "nested": {prohibited: {"x": 1}}}],
    }), encoding="utf-8")
    output = tmp_path / "published"
    state_dir = tmp_path / "campaigns"
    with pytest.raises(CalibrationBundleIntegrityError) as error:
        run_calibrate_stack(
            offline=True, fit_captures=captures, s4_trace_dir=observations, require_sim_alignment=True, out_dir=output,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id="blackbox"),
        )
    assert error.value.error_code == "CALIBRATION_FIREWALL_BLACKBOX_REJECTED"
    assert not state_dir.exists()
    assert not output.exists()


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("elapsed", "placement", "matched"),
    [
        (None, {"rank_id": 0}, False),
        (10.0, {"rank_id": 0}, True),
        (10.0, {"rank_id": "0", "replica_id": "0"}, True),
        (10.0, {"rank_id": False}, False),
        (10.0, {"rank_id": 0, "dp": 2}, False),
        (10.0, {"rank_id": 0, "replica_id": 1}, False),
    ],
    ids=("None", "10.0", "explicit-replica", "bool-rank", "ambiguous-dp", "other-replica"),
)
def test_holdout_matches_device_elapsed_only(
    tmp_path: Path, elapsed: float | None, placement: dict[str, int | str], matched: bool,
) -> None:
    captures = [tmp_path / f"capture{index}.json" for index in (1, 2)]
    for index, path in enumerate(captures, 1):
        _write_fit_capture(path, index)
    model = {
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "vocab_size": 256,
        "hidden_size": 128, "head_dim": 32, "intermediate_size": 256,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "max_position_embeddings": 4096, "rope_theta": 10000, "torch_dtype": "bfloat16",
    }
    observations = tmp_path / "observations.json"
    observations.write_text(json.dumps({"cases": [{
        "model": model, "phase": "prefill", "scope": "model", "batch_size": 1,
        "input_len": 128, "output_len": 4, "elapsed_span_ms": elapsed,
        "busy_union_ms": 3.0, "step": 4, **placement,
        "measurement_basis": "device_elapsed", "window": {"start_ns": 0, "end_ns": 10_000_000},
    }]}), encoding="utf-8")
    output = tmp_path / "output"
    summary = run_calibrate_stack(
        offline=True, fit_captures=captures, s4_trace_dir=observations, require_sim_alignment=True,
        model_spec_or_id=model, out_dir=output,
        options=WorkflowRunOptions(state_dir=tmp_path / "campaigns", campaign_id="holdout"),
    )
    if not matched:
        assert summary.error_code == "ZERO_MATCHED_SIM_COMPARISONS"
        assert not output.exists()
        return
    assert elapsed is not None
    assert summary.exit_code is ExitCode.OK, summary.message
    bundle, manifest_file = read_calibration_manifest(output, failure=ValueError)
    load_sim_calibration_bundle(manifest_file, target_sku="Ascend950DT_9582")
    assert len(bundle["fit_capture_hashes"]) == 2
    assert bundle["holdout_capture_hashes"] == [hashlib.sha256(observations.read_bytes()).hexdigest()]
    paired, = bundle["sim_alignment"]["holdout_comparisons"]
    assert paired["measured_device_elapsed_ms"] == elapsed
    assert paired["changed_kernel_families"]
    assert paired["applied_metrics"] == {"P01_datacopy.hbm_read_bytes_per_s": pytest.approx(1.015e12)}
    assert paired["baseline_receipt_sha256"] != paired["calibrated_receipt_sha256"]
    assert paired["baseline_signed_residual_ms"] == pytest.approx(paired["baseline_device_elapsed_ms"] - elapsed)
