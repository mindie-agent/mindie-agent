# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify model-ceiling, calibrate-stack, and model-advisor through the top-level workflow CLI."""

from __future__ import annotations

import io
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.core.io import atomic_write_bytes, atomic_write_text
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows import cli as wf_cli
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CampaignState,
    CampaignSummary,
    WorkflowType,
)
from mindie_agent.workflows.kernel import inspect_campaign

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"

TINY_1LAYER_CONFIG: dict[str, Any] = {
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
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        st = item.stat()
        mtime = 0 if item.name.endswith("-shm") else st.st_mtime_ns
        snap[item.relative_to(root).as_posix()] = (st.st_size, mtime)
    return snap


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso_phase_b"
    for key in tuple(os.environ):
        if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")):
            monkeypatch.delenv(key)
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_cfg"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "mindie_cfg"),
        ("MINDIE_DATA_HOME", "mindie_data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "mindie_diag"),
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
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    return iso


def _invoke_wf(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = wf_cli.main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _parse_single_result(stdout: str, stderr: str) -> dict[str, Any]:
    assert stderr == "", f"Expected empty stderr on --json output, got: {stderr!r}"
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single JSON line on stdout, got: {stdout!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "mindie.result/1"
    return doc


def _write_safetensors_shard(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes = hbytes.ljust((len(hbytes) + 7) // 8 * 8, b" ")
    atomic_write_bytes(path, struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * offset))


def _make_tiny_1layer_checkpoint(base: Path, name: str = "llama_1l_phase_b") -> Path:
    model_dir = base / name
    model_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(model_dir / "config.json", json.dumps(TINY_1LAYER_CONFIG, indent=2))
    shard_name = "model-00001-of-00001.safetensors"
    tensors = {
        "model.embed_tokens.weight": ("BF16", [8, 4], 64),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [8, 4], 64),
        "model.layers.0.self_attn.k_proj.weight": ("BF16", [4, 8], 64),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [4, 8], 64),
        "lm_head.weight": ("BF16", [8, 4], 64),
    }
    _write_safetensors_shard(model_dir / shard_name, tensors)
    atomic_write_text(
        model_dir / "model.safetensors.index.json",
        json.dumps({"weight_map": {k: shard_name for k in tensors}}),
    )
    return model_dir


def _write_calibration_bundle(path: Path, *, sku: str, soc_arch: str) -> Path:
    doc = {
        "schema": "mindie-calibration-bundle/1",
        "privacy_verified": True,
        "bundle_version": 1,
        "bundle_tier": "phase_b_sim_aligned",
        "stack_fingerprint": f"cal-e2e-{sku.lower()}-cann9.2-0123456789abcdef",
        "env_fingerprint_id": f"env-{sku.lower()}-cann9.2-0123456789abcdef",
        "target_stack": {
            "sku": sku,
            "soc_arch": soc_arch,
            "driver_version": "25.5.0",
            "framework": "vllm-ascend@0.11.0",
            "cann": "9.2",
        },
        "empirical_summary": {
            "l0_families": {"matmul": {"meas_p50_us": 95.0, "baseline_us": 100.0, "qualified": 4}},
            "hccl_summary": {"allreduce_bw_gbps": 180.0},
        },
        "sim_alignment": {
            "present": True,
            "phase": "phase_b_sim_aligned",
            "covered_families": ["hccl", "matmul"],
            "baseline_fallback_families": ["dma", "fia", "gmm", "mla", "moe", "norm", "quant", "recurrent"],
        },
    }
    doc["artifacts"] = []
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(doc, indent=2))
    return path


@pytest.mark.tier0
def test_phase_b_cli_schemas_and_deployment_mode_fail_fast(tmp_path: Path) -> None:
    """Verify flag schema coverage and reject automatic placement before writing state."""
    expected_new_flags: dict[str, set[str]] = {
        "model-ceiling": {
            "--skus",
            "--deployment-mode",
            "--num-devices",
            "--contexts",
            "--ttft-sla-ms",
            "--tpot-sla-ms",
            "--quant",
            "--kv-cache-dtype",
            "--stack",
            "--solve-mode",
            "--resume",
            "--retry-failed",
            "--max-failures",
            "--analytical-preview",
            "--calibration-bundle",
            "--allow-cross-sku-overlay",
        },
        "calibrate-stack": {
            "--with-1layer",
            "--s4-capture-cmd",
            "--s4-trace-dir",
            "--enable-phase-b",
            "--require-sim-alignment",
            "--from-stage",
            "--allow-cross-sku-overlay",
        },
        "model-advisor": {
            "--calibration-bundle",
            "--allow-cross-sku-overlay",
            "--deployment-mode",
            "--analytical-only",
        },
    }
    for subcmd, req_flags in expected_new_flags.items():
        rc, out, err = _invoke_wf([subcmd, "--schema"])
        assert rc == 0 and err == ""
        doc = json.loads(out)
        flags = {f for opt in doc["options"] for f in opt.get("flags", [])}
        missing = req_flags - flags
        assert not missing, f"{subcmd} --schema missing Phase B flags: {sorted(missing)}"

    # Domain-1 fail-fast on model-ceiling --deployment-mode auto / invalid -> exit 2, 0 disk writes.
    never_created = tmp_path / "never_created"
    for bad_mode in ("auto", "bogus_mode"):
        rc_bad, out_bad, err_bad = _invoke_wf(
            [
                "model-ceiling",
                "--model",
                "deepseek-r1",
                "--sku",
                "Ascend910_9392",
                "--deployment-mode",
                bad_mode,
                "--state-dir",
                str(never_created),
                "--json",
            ]
        )
        assert rc_bad == int(ExitCode.USAGE_ERROR)
        doc_bad = _parse_single_result(out_bad, err_bad)
        assert doc_bad["error_code"] == "INVALID_DEPLOYMENT_MODE"
        assert not never_created.exists()


@pytest.mark.tier1
def test_e2e_cli_model_ceiling_phase_b_real_run_resume_and_calibration_overlay(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify model-ceiling execution, write-free dry runs, idempotent resume, and bundle SKU validation."""
    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    model_dir = _make_tiny_1layer_checkpoint(tmp_path, "tiny_ceil_model")
    state_dir = tmp_path / "ceil_state"
    out_dir = tmp_path / "ceil_out"
    dry_state = tmp_path / "ceil_dry_never"

    # 1. Multi-SKU + compare_colocated_vs_pd --dry-run writes 0 bytes and plans 4 cells (2 SKUs x 2 modes).
    rc_dry = cli_main(
        [
            "workflow",
            "model-ceiling",
            "--model",
            str(model_dir),
            "--skus",
            "Ascend910_9392,Ascend950DT_9582",
            "--deployment-mode",
            "compare_colocated_vs_pd",
            "--num-devices",
            "8",
            "--contexts",
            "2048:512",
            "--ttft-sla-ms",
            "2000",
            "--tpot-sla-ms",
            "50",
            "--quant",
            "from-blueprint",
            "--kv-cache-dtype",
            "auto",
            "--stack",
            "vllm-ascend",
            "--solve-mode",
            "analytical",
            "--state-dir",
            str(dry_state),
            "--dry-run",
            "--json",
        ]
    )
    cap_dry = capsys.readouterr()
    assert rc_dry == 0, f"stderr={cap_dry.err!r} stdout={cap_dry.out!r}"
    doc_dry = _parse_single_result(cap_dry.out, cap_dry.err)
    assert doc_dry["payload"]["dry_run"] is True
    assert doc_dry["payload"]["counts"]["total"] == 4
    assert not dry_state.exists()

    # 2. Real fast 1-cell analytical Phase B run via top-level CLI.
    rc1 = cli_main(
        [
            "workflow",
            "model-ceiling",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910_9392",
            "--deployment-mode",
            "colocated",
            "--num-devices",
            "1",
            "--contexts",
            "128:1",
            "--tpot-sla-ms",
            "50",
            "--solve-mode",
            "analytical",
            "--campaign-id",
            "ceil-e2e-pb-1",
            "--state-dir",
            str(state_dir),
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    cap1 = capsys.readouterr()
    assert rc1 == 0, f"stderr={cap1.err!r} stdout={cap1.out!r}"
    doc1 = _parse_single_result(cap1.out, cap1.err)
    assert doc1["outcome"] == "succeeded"
    assert doc1["payload"]["campaign_id"] == "ceil-e2e-pb-1"
    assert doc1["payload"]["workflow_type"] == WorkflowType.MODEL_CEILING.value
    assert doc1["payload"]["state"] == CampaignState.SUCCEEDED.value

    report_file = out_dir / "ceiling_report.v1.json"
    summary_md = out_dir / "ceiling_summary.md"
    pareto_csv = out_dir / "pareto_frontier.csv"
    assert report_file.is_file()
    assert summary_md.is_file()
    assert pareto_csv.is_file()
    assert len(summary_md.read_bytes()) < SUMMARY_MAX_BYTES
    report_doc = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_doc["schema"] == "mindie-workflow.ceiling-report/1"
    assert report_doc["dev_zero_ctx_verified"] is True
    assert len(report_doc["points"]) == 1

    before_snap = inspect_campaign(state_dir / "ceil-e2e-pb-1", include_attempts=True)
    assert before_snap["campaign"]["state"] == CampaignState.SUCCEEDED.value
    before_attempts = {str(u["unit_id"]): int(u["attempt_count"]) for u in before_snap["units"]}
    assert list(before_attempts.values()) == [1]
    assert before_snap["units"][0]["state"] == "SUCCEEDED"

    # 3. `workflow resume <id>` dispatches WorkflowType.MODEL_CEILING cleanly with 0 duplicate work.
    rc2 = cli_main(
        [
            "workflow",
            "resume",
            "ceil-e2e-pb-1",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    cap2 = capsys.readouterr()
    assert rc2 == 0, f"stderr={cap2.err!r} stdout={cap2.out!r}"
    doc2 = _parse_single_result(cap2.out, cap2.err)
    assert doc2["outcome"] == "succeeded"
    assert doc2["payload"]["workflow_type"] == WorkflowType.MODEL_CEILING.value
    after_snap = inspect_campaign(state_dir / "ceil-e2e-pb-1", include_attempts=True)
    assert after_snap["campaign"]["state"] == CampaignState.SUCCEEDED.value
    after_attempts = {str(u["unit_id"]): int(u["attempt_count"]) for u in after_snap["units"]}
    assert after_attempts == before_attempts

    # 4. `workflow model-ceiling --resume <id>` also resumes with 0 duplicate compute.
    rc3, out3, err3 = _invoke_wf(
        [
            "model-ceiling",
            "--resume",
            "ceil-e2e-pb-1",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc3 == 0, err3
    _parse_single_result(out3, err3)
    after_snap2 = inspect_campaign(state_dir / "ceil-e2e-pb-1", include_attempts=True)
    assert after_snap2["campaign"]["state"] == CampaignState.SUCCEEDED.value
    assert {str(u["unit_id"]): int(u["attempt_count"]) for u in after_snap2["units"]} == before_attempts

    # 5. Calibration bundle SKU mismatch fails closed (exit 2) vs --allow-cross-sku-overlay succeeds.
    bundle_a2 = _write_calibration_bundle(tmp_path / "a2_bundle" / "calibration_bundle.v1.json", sku="Ascend910B4", soc_arch="A2")
    rc_mm, out_mm, err_mm = _invoke_wf(
        [
            "model-ceiling",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend950DT_9582",
            "--solve-mode",
            "analytical",
            "--calibration-bundle",
            str(bundle_a2),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_mm == int(ExitCode.USAGE_ERROR)
    doc_mm = _parse_single_result(out_mm, err_mm)
    assert doc_mm["error_code"] == "CALIBRATION_SKU_MISMATCH"

    rc_ov, out_ov, err_ov = _invoke_wf(
        [
            "model-ceiling",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend950DT_9582",
            "--solve-mode",
            "analytical",
            "--calibration-bundle",
            str(bundle_a2),
            "--allow-cross-sku-overlay",
            "--num-devices",
            "1",
            "--contexts",
            "128:1",
            "--state-dir",
            str(tmp_path / "ceil_ov_state"),
            "--out",
            str(tmp_path / "ceil_ov_out"),
            "--json",
        ]
    )
    assert rc_ov == 0, f"stderr={err_ov!r} stdout={out_ov!r}"
    _parse_single_result(out_ov, err_ov)
    ov_report = json.loads((tmp_path / "ceil_ov_out" / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert ov_report["provenance"] == "sim-builtin-baseline"
    assert ov_report["calibration_overlay"]["admitted"] is True
    assert ov_report["calibration_overlay"]["applied"] is False
    assert "matmul" in ov_report["calibration_overlay"]["covered_families"]
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before


@pytest.mark.tier1
def test_e2e_cli_calibrate_stack_phase_b_flags_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`calibrate-stack` forwards --with-1layer, --enable-phase-b, --from-stage sim_reconcile cleanly."""
    run_calibration = create_autospec(
        calibrate_stack.run_calibrate_stack,
        return_value=CampaignSummary(
            campaign_id="cal-pb-1",
            workflow_type=WorkflowType.CALIBRATE_STACK,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 5, "succeeded": 5},
        ),
    )
    monkeypatch.setattr(calibrate_stack, "run_calibrate_stack", run_calibration)

    # 1. Omitted flags must NOT pass with_1layer/enable_phase_b so profile defaults apply.
    rc1, out1, err1 = _invoke_wf(["calibrate-stack", "--profile", "quick", "--json"])
    assert rc1 == 0
    _parse_single_result(out1, err1)
    assert run_calibration.call_count == 1
    assert "with_1layer" not in run_calibration.call_args.kwargs
    assert "enable_phase_b" not in run_calibration.call_args.kwargs

    # 2. Explicit --with-1layer, --s4-capture-cmd, --s4-trace-dir, --enable-phase-b, --require-sim-alignment, --from-stage forward cleanly.
    trace_stub = tmp_path / "s4_trace_stub"
    rc2, out2, err2 = _invoke_wf(
        [
            "calibrate-stack",
            "--profile",
            "standard",
            "--with-1layer",
            "--s4-capture-cmd",
            "python3 capture.py {output_dir}",
            "--s4-trace-dir",
            str(trace_stub),
            "--enable-phase-b",
            "--require-sim-alignment",
            "--from-stage",
            "sim_reconcile",
            "--json",
        ]
    )
    assert rc2 == 0
    _parse_single_result(out2, err2)
    assert run_calibration.call_count == 2
    forwarded = run_calibration.call_args.kwargs
    assert forwarded["with_1layer"] is True
    assert forwarded["s4_capture_cmd"] == "python3 capture.py {output_dir}"
    assert forwarded["s4_trace_dir"] == trace_stub
    assert forwarded["enable_phase_b"] is True
    assert forwarded["require_sim_alignment"] is True
    assert forwarded["options"].from_stage == "sim_reconcile"


@pytest.mark.tier1
def test_e2e_cli_calibrate_stack_phase_b_dry_run(tmp_path: Path) -> None:
    dry_state = tmp_path / "cal_pb_dry_never"
    base = [
        "calibrate-stack", "--profile", "quick", "--sku", "Ascend910_9392",
        "--state-dir", str(dry_state), "--dry-run", "--json",
    ]
    base_rc, base_out, base_err = _invoke_wf(base)
    assert base_rc == ExitCode.OK, base_out
    baseline = _parse_single_result(base_out, base_err)["payload"]
    assert baseline["dry_run"] is True
    assert baseline["counts"]["would_execute"] > 0
    assert not dry_state.exists()

    rc, out, err = _invoke_wf(
        [*base, "--with-1layer", "--enable-phase-b", "--from-stage", "sim_reconcile"]
    )
    assert rc == ExitCode.OK, out
    result = _parse_single_result(out, err)["payload"]
    assert result["dry_run"] is True
    assert result["counts"]["would_execute"] >= baseline["counts"]["would_execute"] + 2
    assert not dry_state.exists()


@pytest.mark.tier1
def test_e2e_cli_model_advisor_phase_b_real_1layer_and_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify one-layer model advice, analytical-only mode, and calibration and P/D flags."""
    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    model_dir = _make_tiny_1layer_checkpoint(tmp_path, "llama_1l_adv")

    # 1. Real Phase B 1-layer auto-upgrade via top-level CLI (no --analytical-only).
    pb_state = tmp_path / "adv_pb_state"
    pb_out = tmp_path / "adv_pb_out"
    rc_pb = cli_main(
        [
            "workflow",
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910_9392",
            "--num-cards",
            "1",
            "--max-model-len",
            "1024",
            "--max-num-seqs",
            "8",
            "--deployment-mode",
            "colocated",
            "--state-dir",
            str(pb_state),
            "--out",
            str(pb_out),
            "--json",
        ]
    )
    cap_pb = capsys.readouterr()
    assert rc_pb == 0, f"stderr={cap_pb.err!r} stdout={cap_pb.out!r}"
    doc_pb = _parse_single_result(cap_pb.out, cap_pb.err)
    assert doc_pb["outcome"] == "succeeded"
    rep_bytes = (pb_out / "advisor_report.v1.json").read_bytes()
    assert len(rep_bytes) < SUMMARY_MAX_BYTES
    rep_pb = json.loads(rep_bytes.decode("utf-8"))
    assert rep_pb["engine_tier"] == "phase_b_sim_causal"
    assert rep_pb["dev_zero_ctx_verified"] is True

    # 2. Explicit --analytical-only selects the canonical modeling mode.
    pa_state = tmp_path / "adv_pa_state"
    pa_out = tmp_path / "adv_pa_out"
    rc_pa, out_pa, err_pa = _invoke_wf(
        [
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend910_9392",
            "--num-cards",
            "2",
            "--max-num-seqs",
            "2",
            "--prompt-tokens",
            "128",
            "--output-tokens",
            "16",
            "--deployment-mode",
            "pd_disaggregated",
            "--analytical-only",
            "--state-dir",
            str(pa_state),
            "--out",
            str(pa_out),
            "--json",
        ]
    )
    assert rc_pa == 0, f"stderr={err_pa!r} stdout={out_pa!r}"
    _parse_single_result(out_pa, err_pa)
    rep_pa = json.loads((pa_out / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_pa["engine_tier"] == "phase_b_sim_causal"
    assert rep_pa["mode"] == "modeling"
    assert rep_pa["deployment_mode"] == "pd_disaggregated"

    # 3. Calibration bundle SKU mismatch fails closed (exit 2) vs --allow-cross-sku-overlay succeeds in Phase B.
    bundle_a2 = _write_calibration_bundle(
        tmp_path / "adv_bundle_a2" / "calibration_bundle.v1.json", sku="Ascend910B4", soc_arch="A2"
    )
    rc_mm, out_mm, err_mm = _invoke_wf(
        [
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend950DT_9582",
            "--calibration-bundle",
            str(bundle_a2),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_mm == int(ExitCode.USAGE_ERROR)
    doc_mm = _parse_single_result(out_mm, err_mm)
    assert doc_mm["error_code"] == "CALIBRATION_SKU_MISMATCH"

    rc_ok, out_ok, err_ok = _invoke_wf(
        [
            "model-advisor",
            "--model",
            str(model_dir),
            "--sku",
            "Ascend950DT_9582",
            "--num-cards",
            "1",
            "--max-model-len",
            "1024",
            "--max-num-seqs",
            "8",
            "--calibration-bundle",
            str(bundle_a2),
            "--allow-cross-sku-overlay",
            "--state-dir",
            str(tmp_path / "adv_cross_state"),
            "--out",
            str(tmp_path / "adv_cross_out"),
            "--json",
        ]
    )
    assert rc_ok == 0, f"stderr={err_ok!r} stdout={out_ok!r}"
    _parse_single_result(out_ok, err_ok)
    rep_cross = json.loads((tmp_path / "adv_cross_out" / "advisor_report.v1.json").read_text(encoding="utf-8"))
    assert rep_cross["provenance"] == "sim-builtin-baseline"
    assert rep_cross["calibration_overlay"]["admitted"] is True
    assert rep_cross["calibration_overlay"]["applied"] is False
    assert rep_cross["calibration_overlay"]["cross_sku_overlay"] is True
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before
    assert "torch" not in sys.modules and "torch_npu" not in sys.modules
