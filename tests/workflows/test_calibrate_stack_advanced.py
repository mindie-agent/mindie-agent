# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify one-layer probes, simulation reconciliation, and calibration resume.

[Role]
  Verify Stages 4 (`one_layer_subgraph`) and 5 (`sim_reconcile`) of
  `calibrate-stack`: strict lazy `sim_bridge` isolation (`ISO-03`/`ISO-04`/
  `ISO-05`), timing-free one-layer probe summary export,
  privacy-scrubbed `subgraph/one_layer_alignment.json` capture, graceful
  Stage 4/5 `SKIPPED` fallbacks (`disabled_by_profile` and `phase_a_sim_absent`),
  pure-CPU `sim_bridge.reconcile_sim_calibration_bundle` -> `phase_b_sim_aligned`
  atomic bundle upgrade with simulator-generated baseline receipts,
  `< 64 KiB` `diff_report.md`, `manifest.json` SHA-256 sealing, round-trip
  loading through both `calibrate_stack.load_calibration_bundle` and
  `sim_bridge.load_sim_calibration_bundle`, resume from a base calibration via
  `--from-stage sim_reconcile` / `--from-stage one_layer_subgraph` with zero
  duplicate Stage 1-3 calls, and zero package `_data/` writes.
[Invariants]
  * Pure CPU execution (DEV-ZERO-CTX): zero `torch`/`torch_npu` runtime usage.
  * Zero writes to `src/mindie_sim/_data` or `src/mindie_profiler/knowledge`.
[Timeouts & Locks]
  Runs in < 10 s on local CPU; all files confined to pytest `tmp_path`.
[Side-Effect Policy]
  Writes strictly inside isolated test directories.
"""

from __future__ import annotations

import ast
import builtins
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations import sim_adapter as sim_bridge
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CampaignState,
    UnitContext,
    UnitState,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import CampaignKernel

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"
PROF_KNOWLEDGE_DIR = REPO_ROOT / "mindie_agent" / "profiler" / "knowledge"
_CAPTURE_HOME = "~" + "/capture-user"
_CAPTURE_IP = "192.0.2.123"


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        st = item.stat()
        snap[str(item.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


def _collect_keys_recursive(obj: Any) -> set[str]:
    keys: set[str] = set()
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                keys.add(str(k))
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return keys


def _make_phase_b_stage_runner(
    *,
    sku: str = "Ascend910_9392",
    soc_arch: str = "A3",
    cann_version: str = "9.2.0",
    framework_name: str = "vllm-ascend",
    framework_version: str = "0.8.1",
    include_l0_geometry: bool = True,
    handle_stage4: bool = True,
    inject_privacy_traps: bool = False,
    exec_counts: dict[str, int] | None = None,
    captured_plans: dict[str, dict[str, Any]] | None = None,
) -> Any:
    counts = exec_counts if exec_counts is not None else {}
    plans_out = captured_plans if captured_plans is not None else {}

    def _runner(ctx: UnitContext) -> dict[str, Any]:
        uid = ctx.unit_spec.unit_id
        stage_id = ctx.unit_spec.stage_id
        params = dict(ctx.unit_spec.params)
        counts[uid] = counts.get(uid, 0) + 1

        if stage_id == "env_abi":
            from mindie_agent.profiler.bench.env_fingerprint import (
                compute_env_fingerprint_id,
                compute_stack_fingerprint,
            )

            env_doc = {
                "schema": "mindie-bench-env/1",
                "sku": sku,
                "soc_arch": soc_arch,
                "dies_per_package": 2 if soc_arch in {"A3", "A5"} else 1,
                "hw_geometry": {"aic_count": 24, "aiv_count": 48, "l2_bytes": 201326592, "hbm_bytes": 68719476736},
                "driver_version": "25.0.0",
                "cann_version": cann_version,
                "cann_innerversion": "V100R001C20",
                "cann_packages": {"ops_transformer": cann_version, "ops_nn": cann_version, "hccl": cann_version},
                "torch_version": "2.6.0",
                "torch_npu_version": "2.6.0.post1",
                "va_commit": "0c99d3fc",
                "triton_version": "absent",
                "custom_op_libs": {"catlass": "absent"},
                "profiler_version": "0.2.0",
                "timing_protocol_id": "certified_5w_3t_20r_3xl2_2p5ms",
                "cache_partition": "shared",
                "framework_name": framework_name,
                "framework_version": framework_version,
                "framework_commit": "0c99d3fc",
                "observed_clock_mhz": 1650.0,
                "nominal_clock_mhz": 1650.0,
                "clock_source": "npu-smi_cur_freq_mhz",
                "mspti_available": cann_version.startswith("9."),
            }
            env_doc["env_fingerprint_id"] = compute_env_fingerprint_id(env_doc)
            env_doc["stack_fingerprint"] = compute_stack_fingerprint(env_doc)
            return {
                "env": env_doc,
                "abi_summary": {
                    "schema": "mindie-bench-abi-summary/1",
                    "status": "ok",
                    "supported_builders": 90,
                    "unsupported_builders": 1,
                    "failed_canaries": 0,
                },
                "topology": {
                    "sku": sku,
                    "soc_arch": soc_arch,
                    "dies_per_package": env_doc["dies_per_package"],
                },
            }

        if stage_id == "l0_curves":
            family = str(params["op_family"])
            # Matmul timings differ from the simulated baseline while norm stays within tolerance.
            if family == "matmul":
                obs_rows = [
                    {
                        "schema": "mindie-bench-observation/2",
                        "op_family": family,
                        "case_id": f"{family}_{params['dtype']}_0",
                        "dtype": str(params["dtype"]),
                        "capture_mode": str(params["capture_mode"]),
                        "status": "ok",
                        "qualified": True,
                        "boundary": "device_kernel",
                        "timing_mode": str(params["capture_mode"]),
                        "duration_us": 116.0,
                        "p50_us": 116.0,
                        "cv_pct": 1.2,
                        **({"m": 128, "n": 128, "k": 128} if include_l0_geometry else {}),
                    },
                    {
                        "schema": "mindie-bench-observation/2",
                        "op_family": family,
                        "case_id": f"{family}_{params['dtype']}_1",
                        "dtype": str(params["dtype"]),
                        "capture_mode": str(params["capture_mode"]),
                        "status": "ok",
                        "qualified": True,
                        "boundary": "device_kernel",
                        "timing_mode": str(params["capture_mode"]),
                        "duration_us": 230.0,
                        "p50_us": 230.0,
                        "cv_pct": 1.5,
                        **({"m": 256, "n": 128, "k": 128} if include_l0_geometry else {}),
                    },
                ]
            else:
                obs_rows = [
                    {
                        "schema": "mindie-bench-observation/2",
                        "op_family": family,
                        "case_id": f"{family}_{params['dtype']}_0",
                        "dtype": str(params["dtype"]),
                        "capture_mode": str(params["capture_mode"]),
                        "status": "ok",
                        "qualified": True,
                        "boundary": "device_kernel",
                        "timing_mode": str(params["capture_mode"]),
                        "duration_us": 2.6,
                        "p50_us": 2.6,
                        "cv_pct": 0.9,
                        **({"m": 1, "n": 128} if include_l0_geometry else {}),
                    }
                ]
            return {
                "op_family": family,
                "dtype": str(params["dtype"]),
                "capture_mode": str(params["capture_mode"]),
                "observed_clock_mhz": 1650.0,
                "nominal_clock_mhz": 1650.0,
                "clock_source": "npu-smi_cur_freq_mhz",
                "observations": obs_rows,
                "qualified_cases": len(obs_rows),
            }

        if stage_id == "hccl_fabric":
            tier = str(params["tier"])
            collective = str(params["collective"])
            sizes = [int(s) for s in params.get("sizes_bytes") or (4096, 65536)]
            ranks = [0, 1]
            samples = [
                {
                    "schema": "mindie-fabric-probe-sample/3",
                    "tier": tier,
                    "op": collective,
                    "bytes": sz,
                    "latency_us": 3.5 + sz / 20_000.0,
                    "device_completion_us": 3.5 + sz / 20_000.0,
                    "validated": True,
                    "qualified": True,
                    "rank": rk,
                    "world_size": len(ranks),
                    "group_size": len(ranks),
                    "group_ranks": ranks,
                    "protocol": "HCCS",
                    "regime": "isolated",
                    "timing_mode": "eager",
                    "timer_source": "device_event",
                    "repeat_index": 0,
                    "run_id": f"run_{uid}",
                    "sku": sku,
                }
                for sz in sizes[:2]
                for rk in ranks
            ]
            return {
                "tier": tier,
                "collective": collective,
                "size_bucket": str(params["size_bucket"]),
                "rank_groups": [2],
                "samples": samples,
            }

        if stage_id == "one_layer_subgraph":
            arch = str(params.get("archetype") or "dense_gqa")
            plan_files = sorted(ctx.work_dir.glob("one_layer_probe_plan_*.json"))
            assert len(plan_files) == 1, f"Expected exported timing-free probe plan in {ctx.work_dir}"
            plan_doc = json.loads(plan_files[0].read_text(encoding="utf-8"))
            plans_out[arch] = plan_doc

            raw_capture_uri = (
                f"{_CAPTURE_HOME}/msprof/run_{_CAPTURE_IP}/trace.csv"
                if inject_privacy_traps
                else f"capture://calibrate-stack/{arch}/prefill"
            )
            kernel_note = (
                f"matmul_on_/dev/davinci7_from_{_CAPTURE_IP}_docker.io/corp/img@sha256:" + "a" * 64
                if inject_privacy_traps
                else "aclnnMatmul"
            )
            return {
                "capture_mode": "cann9_mspti_fast",
                "cases": [
                    {
                        "case_id": plan_doc["cases"][0]["case_id"],
                        "phase": "prefill",
                        "layers": 1,
                        "batch_size": 1,
                        "input_len": 2048,
                        "output_len": 128,
                        "busy_union_ms": 2.40,
                        "elapsed_span_ms": 2.65,
                        "stream_overlap_ratio": 1.18,
                        "aicpu_share": 0.02,
                        "kernel_breakdown": [
                            {"name": kernel_note, "family": "matmul", "duration_us": 1800.0, "count": 4},
                            {"name": "aclnnRmsNorm", "family": "norm", "duration_us": 600.0, "count": 2},
                        ],
                        "capture_uri": raw_capture_uri,
                    },
                    {
                        "case_id": plan_doc["cases"][1]["case_id"],
                        "phase": "decode",
                        "layers": 1,
                        "batch_size": 1,
                        "input_len": 2048,
                        "output_len": 128,
                        "busy_union_ms": 0.42,
                        "elapsed_span_ms": 0.50,
                        "stream_overlap_ratio": 1.05,
                        "aicpu_share": 0.04,
                        "kernel_breakdown": [
                            {"name": "aclnnFusedInferAttentionScore", "family": "fia", "duration_us": 260.0, "count": 1},
                            {"name": "aclnnMatmul", "family": "matmul", "duration_us": 160.0, "count": 3},
                        ],
                        "capture_uri": f"capture://calibrate-stack/{arch}/decode",
                    },
                ],
            }

        raise AssertionError(f"Unexpected custom stage {stage_id!r}")

    stages = ["env_abi", "l0_curves", "hccl_fabric"]
    if handle_stage4:
        stages.append("one_layer_subgraph")
    return dict.fromkeys(stages, _runner)


@pytest.mark.tier0
def test_calibration_reconciliation_isolation_and_no_package_writes(tmp_path: Path) -> None:
    """ISO-03/04/05: ZERO direct mindie_sim/torch/torch_npu imports anywhere; refuses _data/ writes."""
    src_path = REPO_ROOT / "mindie_agent" / "workflows" / "calibrate_stack.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))

    # Top-level: zero mindie_profiler, mindie_sim, torch, torch_npu, or sim_bridge eager imports
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                assert top not in {"mindie_profiler", "mindie_sim", "torch", "torch_npu"}
                assert not alias.name.startswith("mindie_agent.integrations")
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            assert top not in {"mindie_profiler", "mindie_sim", "torch", "torch_npu"}
            assert not stmt.module.startswith("mindie_agent.integrations")

    # Entire module AST: NEVER import mindie_sim, torch, or torch_npu directly
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in {"mindie_sim", "torch", "torch_npu"}, (
                    f"Forbidden direct import in calibrate_stack.py: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            assert top not in {"mindie_sim", "torch", "torch_npu"}, (
                f"Forbidden direct from-import in calibrate_stack.py: {node.module}"
            )

    # Refuses publishing into src/mindie_sim/_data
    forbidden_sim_dir = SIM_DATA_DIR / "evil_phase_b_bundle"
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="package|_data"):
        calibrate_stack.run_calibrate_stack(
            framework="vllm-ascend@0.8.1",
            cann="9.2.0",
            sku="Ascend910_9392",
            host="local",
            profile="quick",
            enable_phase_b=True,
            ops=("matmul",),
            dtypes=("bf16",),
            out_dir=forbidden_sim_dir,
            options=WorkflowRunOptions(state_dir=tmp_path / "forbid_state"),
            stage_runner=_make_phase_b_stage_runner(),
        )
    assert not forbidden_sim_dir.exists()


@pytest.mark.tier1
def test_stage4_one_layer_probe_plan_capture_scrubbing_and_stage5_real_sim_reconcile(
    tmp_path: Path,
) -> None:
    """Verify a timing-free probe plan, redacted one-layer alignment, reconciliation, and bundle round-trip."""
    sim_data_before = _snapshot_tree(SIM_DATA_DIR)
    prof_before = _snapshot_tree(PROF_KNOWLEDGE_DIR)

    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "phase_b_bundle"
    counts: dict[str, int] = {}
    plans: dict[str, dict[str, Any]] = {}

    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        archetypes=("dense_gqa", "mla_moe"),
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_phase_b_full"),
        stage_runner=_make_phase_b_stage_runner(
            handle_stage4=True,
            inject_privacy_traps=True,
            exec_counts=counts,
            captured_plans=plans,
        ),
    )

    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK

    # Stage 4 exports timing-free one-layer probe summaries.
    assert set(plans.keys()) == {"dense_gqa", "mla_moe"}
    for arch, plan_doc in plans.items():
        assert plan_doc["schema"] == "mindie-sim.one-layer-probe-summary/1"
        assert plan_doc["timing_free"] is True
        assert plan_doc["layers"] == 1
        assert plan_doc["sku"] == "Ascend910_9392"
        assert len(plan_doc["cases"]) == 2
        assert {c["phase"] for c in plan_doc["cases"]} == {"prefill", "decode"}
        all_keys = _collect_keys_recursive(plan_doc)
        assert not any(k.startswith("predicted_") for k in all_keys), (
            f"Probe plan for {arch} leaked predicted_* keys: {all_keys}"
        )

    # 2. Verify subgraph/one_layer_alignment.json exists, preserves metrics, and scrubs ALL privacy leaks!
    align_path = out_dir / "subgraph" / "one_layer_alignment.json"
    assert align_path.is_file()
    align_text = align_path.read_text(encoding="utf-8")
    assert _CAPTURE_IP not in align_text
    assert _CAPTURE_HOME not in align_text
    assert "/dev/davinci7" not in align_text
    assert "docker.io/" not in align_text
    assert "@sha256:" not in align_text
    align_doc = json.loads(align_text)
    assert align_doc["schema"] == calibrate_stack.ONE_LAYER_ALIGNMENT_SCHEMA
    assert set(align_doc["archetypes"]) == {"dense_gqa", "mla_moe"}
    assert len(align_doc["cases"]) == 4
    assert not any(k.startswith("predicted_") for k in _collect_keys_recursive(align_doc))
    for case in align_doc["cases"]:
        assert case["busy_union_ms"] > 0.0
        assert case["elapsed_span_ms"] >= case["busy_union_ms"]
        assert case["stream_overlap_ratio"] > 0.0
        assert isinstance(case["bubble_signature"], dict)
        assert case["kernel_breakdown"]
        assert str(case["capture_uri"]).startswith("capture://")

    assert not (out_dir / "sim_overlay" / "resource_services.json").exists()

    # 4. Verify diff_report.md (< 64 KiB) includes per-family MAPE/bias table, regressions, and Stage 4 summary
    report_path = out_dir / "diff_report.md"
    assert report_path.is_file()
    report_bytes = report_path.read_bytes()
    assert len(report_bytes) < SUMMARY_MAX_BYTES
    report_text = report_bytes.decode("utf-8")
    assert "phase_b_sim_aligned" in report_text
    assert "Stage 4: 1-Layer Subgraph Structural Alignment" in report_text
    assert "Stage 5: Simulator Baseline Parity Diff" in report_text
    assert "Regression Flags" in report_text
    assert "matmul" in report_text
    assert "dense_gqa" in report_text

    # 5. Verify manifest.json seals SHA-256 of EVERY file in the bundle
    manifest_doc = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sealed_files = set(manifest_doc["files"].keys())
    assert "env_abi.json" in sealed_files
    assert "curves/l0_matmul.jsonl" in sealed_files
    assert "curves/l0_norm.jsonl" in sealed_files
    assert "curves/hccl_profile.json" in sealed_files
    assert "subgraph/one_layer_alignment.json" in sealed_files
    assert "sim_overlay/resource_services.json" not in sealed_files
    assert "diff_report.md" in sealed_files

    # 6. Round-trip load via calibrate_stack.load_calibration_bundle()
    loaded = calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert loaded.phase == "phase_b_sim_aligned"
    assert loaded.provenance_tag == "user-calibrated-sim-aligned"
    assert loaded.privacy_verified is True
    assert loaded.stages["one_layer_subgraph"]["status"] == "SUCCEEDED"
    assert loaded.stages["one_layer_subgraph"]["artifact"] == "subgraph/one_layer_alignment.json"
    assert loaded.stages["sim_reconcile"]["status"] == "SUCCEEDED"
    assert loaded.sim_alignment.present is True
    assert loaded.sim_alignment.baseline_id == "sim-builtin:Ascend910_9392"
    assert loaded.sim_alignment.overall_mape_pct >= 0
    assert loaded.sim_alignment.overall_p90_ape_pct >= 0
    assert set(loaded.sim_alignment.covered_families) >= {"matmul", "norm"}
    assert loaded.sim_alignment.baseline_fallback_families
    assert loaded.sim_alignment.family_parity["matmul"]["regression_flag"] is True
    assert loaded.sim_alignment.family_parity["norm"]["regression_flag"] is False
    assert any(flag.startswith("matmul:") for flag in loaded.sim_alignment.regression_flags)
    assert "resource_services_profile" not in loaded.sim_alignment.overlay_refs
    assert loaded.sim_alignment.overlay_refs["fabric_profile"] == "curves/hccl_profile.json"

    # 7. Round-trip load via REAL sim_bridge.load_sim_calibration_bundle() (validates T06 load_user_profile!)
    sim_loaded = sim_bridge.load_sim_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert sim_loaded["bundle_tier"] == "phase_b_sim_aligned"
    assert sim_loaded["provenance"] == "user-calibrated-bundle"
    assert sim_loaded["fabric_profile"]["sku"] == "Ascend910_9392"

    # Tampering with the sealed observation fails custody validation.
    orig_align = align_path.read_bytes()
    align_path.write_bytes(orig_align + b"\n ")
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="sha256_mismatch"):
        calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    align_path.write_bytes(orig_align)

    # 9. Zero writes to package _data/ or mindie_profiler/knowledge
    assert _snapshot_tree(SIM_DATA_DIR) == sim_data_before
    assert _snapshot_tree(PROF_KNOWLEDGE_DIR) == prof_before


@pytest.mark.tier1
def test_stage4_graceful_skipped_disabled_by_profile_and_phase_a_sim_absent(
    tmp_path: Path,
) -> None:
    """Stage 4 cleanly SKIPPED on quick (disabled_by_profile) and when sim absent (phase_a_sim_absent)."""
    # 1. quick + enable_phase_b=True (without with_1layer=True) -> Stage 4 SKIPPED (disabled_by_profile), Stage 5 runs!
    out_quick_b = tmp_path / "quick_phase_b_no_s4"
    sum_quick_b = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        enable_phase_b=True,
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_quick_b,
        options=WorkflowRunOptions(state_dir=tmp_path / "s_quick_b", campaign_id="camp_quick_b"),
        stage_runner=_make_phase_b_stage_runner(),
    )
    assert sum_quick_b.state is CampaignState.SUCCEEDED
    assert sum_quick_b.exit_code is ExitCode.OK
    loaded_qb = calibrate_stack.load_calibration_bundle(out_quick_b, target_sku="Ascend910_9392")
    assert loaded_qb.phase == "phase_b_sim_aligned"
    assert loaded_qb.stages["one_layer_subgraph"]["status"] == "SKIPPED"
    assert loaded_qb.stages["one_layer_subgraph"]["reason"] == "disabled_by_profile"
    assert loaded_qb.stages["one_layer_subgraph"]["artifact"] is None
    assert not (out_quick_b / "subgraph" / "one_layer_alignment.json").exists()
    assert loaded_qb.stages["sim_reconcile"]["status"] == "SUCCEEDED"

    # Start a fresh interpreter with the optional Sim integration unavailable.
    out_absent = tmp_path / "sim_absent_bundle"
    child = """
import sys
from pathlib import Path
from workflows.test_calibrate_stack_advanced import _make_phase_b_stage_runner
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import WorkflowRunOptions

import importlib.util
find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a, **kw: (
    None if name == "mindie_agent.sim" else find_spec(name, *a, **kw)
)
state_dir, out_dir = map(Path, sys.argv[1:3])
summary = calibrate_stack.run_calibrate_stack(
    framework="vllm-ascend@0.8.1", cann="9.2.0", sku="Ascend910_9392",
    host="local", profile="quick", with_1layer=True, ops=("matmul",), dtypes=("bf16",),
    out_dir=out_dir, options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_sim_absent"),
    stage_runner=_make_phase_b_stage_runner(),
)
print(summary.state.value)
raise SystemExit(int(summary.exit_code))
"""
    state_dir = tmp_path / "s_absent"
    proc = run_owned(ProcessSpec(
        (sys.executable, "-c", child, str(state_dir), str(out_absent)),
        Deadline.from_timeout(30),
        env_overrides=(("PYTHONPATH", os.pathsep.join((str(REPO_ROOT), str(REPO_ROOT / "tests")))),),
    ))
    assert proc.exit_code == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout.decode().splitlines()[-1] == CampaignState.SUCCEEDED.value
    units = CampaignKernel(state_dir).inspect("camp_sim_absent")["units"]
    skipped = [unit for unit in units if unit["stage_id"] in {"one_layer_subgraph", "sim_reconcile"}]
    assert {unit["unit_id"] for unit in skipped} == {"s4_one_layer_dense_gqa", "s5_sim_reconcile"}
    assert {unit["last_error_code"] for unit in skipped} == {"PHASE_A_SIM_ABSENT"}
    loaded_abs = calibrate_stack.load_calibration_bundle(out_absent, target_sku="Ascend910_9392")
    assert loaded_abs.phase == "phase_a_empirical"
    assert loaded_abs.provenance_tag == "user-calibrated-empirical"
    assert loaded_abs.stages["one_layer_subgraph"]["status"] == "SKIPPED"
    assert loaded_abs.stages["one_layer_subgraph"]["reason"] == "phase_a_sim_absent"
    assert loaded_abs.stages["sim_reconcile"]["status"] == "PHASE_A_SEALED"
    assert not (out_absent / "sim_overlay" / "resource_services.json").exists()


@pytest.mark.tier1
def test_resume_phase_a_campaign_from_stage_sim_reconcile_and_one_layer_zero_duplicate_s1_s3(
    tmp_path: Path,
) -> None:
    """Resuming at reconciliation or one-layer capture skips the first three completed stages."""
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "upgraded_bundle"
    campaign_id = "camp_upgrade_a_to_b"
    kernel = CampaignKernel(state_dir)
    phase_a_stages = {"env_abi", "l0_curves", "hccl_fabric"}

    def phase_a_history() -> dict[str, Any]:
        return {
            unit["unit_id"]: (unit["attempts"], unit["artifacts"])
            for unit in kernel.inspect(campaign_id)["units"] if unit["stage_id"] in phase_a_stages
        }

    # Step 1: Run pure Phase A quick campaign (3 stages: env_abi, l0_curves, hccl_fabric)
    phase_a_sum = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=campaign_id),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    assert phase_a_sum.state is CampaignState.SUCCEEDED
    original_history = phase_a_history()
    assert {"s1_env_abi", "s2_l0_matmul_bf16_eager", "s2_l0_norm_bf16_eager"} <= original_history.keys()
    assert any(unit_id.startswith("s3_") for unit_id in original_history)
    assert all(len(attempts) == 1 for attempts, _artifacts in original_history.values())

    loaded_a = calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert loaded_a.phase == "phase_a_empirical"
    assert loaded_a.stages["sim_reconcile"]["status"] == "PHASE_A_SEALED"
    assert not (out_dir / "sim_overlay" / "resource_services.json").exists()

    # Step 2: Resume THAT exact Phase A campaign with --from-stage sim_reconcile on pure CPU (0 S1-S3 calls!)
    upgraded = calibrate_stack.resume_calibrate_stack(
        campaign_id,
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="sim_reconcile"),
    )
    assert upgraded.state is CampaignState.SUCCEEDED
    assert upgraded.exit_code is ExitCode.OK
    assert phase_a_history() == original_history

    loaded_b = calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert loaded_b.phase == "phase_b_sim_aligned"
    assert loaded_b.provenance_tag == "user-calibrated-sim-aligned"
    assert loaded_b.sim_alignment.present is True
    assert loaded_b.sim_alignment.overall_mape_pct >= 0
    assert loaded_b.stages["one_layer_subgraph"]["status"] == "SKIPPED"
    assert loaded_b.stages["one_layer_subgraph"]["reason"] == "disabled_by_profile"
    assert not (out_dir / "sim_overlay" / "resource_services.json").exists()
    sim_loaded = sim_bridge.load_sim_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert sim_loaded["bundle_tier"] == "phase_b_sim_aligned"

    # Step 3: Resume again with --from-stage 4 (alias for one_layer_subgraph, no explicit with_1layer) ->
    # STILL ZERO duplicate S1-S3 calls; runs Stage 4 + Stage 5 and adds subgraph/one_layer_alignment.json!
    capture = _make_phase_b_stage_runner()["one_layer_subgraph"]
    with_s4 = calibrate_stack.resume_calibrate_stack(
        campaign_id,
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="4"),
        stage_runner={"one_layer_subgraph": capture},
    )
    assert with_s4.state is CampaignState.SUCCEEDED
    assert phase_a_history() == original_history
    capture_units = [unit for unit in kernel.inspect(campaign_id)["units"] if unit["stage_id"] == "one_layer_subgraph"]
    assert any(unit["attempt_count"] and unit["state"] == UnitState.SUCCEEDED.value for unit in capture_units)

    loaded_b4 = calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend910_9392")
    assert loaded_b4.phase == "phase_b_sim_aligned"
    assert loaded_b4.stages["one_layer_subgraph"]["status"] == "SUCCEEDED"
    assert (out_dir / "subgraph" / "one_layer_alignment.json").is_file()
    assert not (out_dir / "sim_overlay" / "resource_services.json").exists()

    # Step 4: Pure default CPU resume (`stage_runner=None`) from an empirical-only Phase A campaign
    # Without L0 geometry, the empirical observations have no matched simulator comparisons.
    # while cross-SKU guard checks work on both phase_a_empirical and phase_b_sim_aligned bundles!
    emp_state = tmp_path / "emp_only_state"
    emp_out = tmp_path / "emp_only_bundle"
    calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=emp_out,
        options=WorkflowRunOptions(state_dir=emp_state, campaign_id="camp_emp_only"),
        stage_runner=_make_phase_b_stage_runner(sku="Ascend910B4", soc_arch="A2", include_l0_geometry=False),
    )
    cpu_reconciled = calibrate_stack.resume_calibrate_stack(
        "camp_emp_only",
        options=WorkflowRunOptions(state_dir=emp_state, from_stage="5"),
        stage_runner=None,
    )
    assert cpu_reconciled.state is CampaignState.SUCCEEDED
    assert cpu_reconciled.exit_code is ExitCode.OK
    loaded_emp_a = calibrate_stack.load_calibration_bundle(emp_out, target_sku="Ascend910B4")
    assert loaded_emp_a.phase == "phase_a_empirical"
    assert loaded_emp_a.provenance_tag == "user-calibrated-empirical"
    assert loaded_emp_a.sim_alignment.present is False
    assert loaded_emp_a.stages["sim_reconcile"]["status"] == "DEGRADED"
    assert loaded_emp_a.stages["sim_reconcile"]["reason"] == "zero_matched_sim_comparisons"
    assert not (emp_out / "sim_overlay" / "resource_services.json").exists()
    # Cross-SKU fail-closed + explicit allow_cross_sku_overlay opt-in on Phase B bundle
    from mindie_agent.workflows.api import CalibrationSkuMismatchError

    with pytest.raises(CalibrationSkuMismatchError):
        calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend950DT_9582")
    cross_b = calibrate_stack.load_calibration_bundle(
        out_dir,
        target_sku="Ascend950DT_9582",
        allow_cross_sku_overlay=True,
    )
    assert cross_b.provenance_tag == "user-calibrated-bundle-cross-sku-warning"


@pytest.mark.tier1
def test_standard_profile_defaults_to_5_stages_mindie_llm_stack_and_honest_cpu_stage4(
    tmp_path: Path,
) -> None:
    """standard profile compiles 5 stages by default; mindie-llm maps cleanly; CPU Stage 4 fails honestly."""
    spec_std = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="mindie-llm@2.0.RC1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="standard",
        ops=("matmul",),
        dtypes=("bf16",),
        capture_modes=("eager",),
    )
    assert tuple(s.stage_id for s in spec_std.resolved_stages()) == (
        "env_abi",
        "l0_curves",
        "hccl_fabric",
        "one_layer_subgraph",
        "sim_reconcile",
    )

    # Running with mindie-llm@2.0.RC1 cleanly maps probe stack to raw-eager while preserving mindie-llm identity
    out_mllm = tmp_path / "mindie_llm_bundle"
    plans_mllm: dict[str, dict[str, Any]] = {}
    sum_mllm = calibrate_stack.run_calibrate_stack(
        framework="mindie-llm@2.0.RC1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=out_mllm,
        options=WorkflowRunOptions(state_dir=tmp_path / "s_mllm"),
        stage_runner=_make_phase_b_stage_runner(
            framework_name="mindie-llm",
            framework_version="2.0.RC1",
            captured_plans=plans_mllm,
        ),
    )
    assert sum_mllm.state is CampaignState.SUCCEEDED
    assert plans_mllm["dense_gqa"]["stack"] == "raw-eager"
    loaded_mllm = calibrate_stack.load_calibration_bundle(out_mllm, target_sku="Ascend910_9392")
    assert loaded_mllm.target_stack["framework"]["name"] == "mindie-llm"
    assert loaded_mllm.phase == "phase_b_sim_aligned"

    # Default CPU Stage 4 (no custom Stage 4 capture runner, no torch_npu) exports probe plan & fails honestly!
    state_cpu_s4 = tmp_path / "s_cpu_s4"
    out_cpu_s4 = tmp_path / "cpu_s4_bundle"
    sum_cpu_s4 = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=out_cpu_s4,
        options=WorkflowRunOptions(state_dir=state_cpu_s4, campaign_id="camp_cpu_s4"),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    # Stage 4 failed honestly with TORCH_NPU_UNAVAILABLE while Stage 5 still reconciled S1-S3!
    assert sum_cpu_s4.counts["failed_terminal"] == 1
    insp = CampaignKernel(state_dir=state_cpu_s4).inspect("camp_cpu_s4", unit_id="s4_one_layer_dense_gqa")
    assert [u["unit_id"] for u in insp["units"]] == ["s4_one_layer_dense_gqa"]
    assert insp["units"][0]["state"] == UnitState.FAILED_TERMINAL.value
    expected_s4_error = (
        "ONE_LAYER_CAPTURE_RUNNER_REQUIRED"
        if importlib.util.find_spec("torch_npu") is not None
        else "TORCH_NPU_UNAVAILABLE"
    )
    assert insp["units"][0]["attempts"][-1]["error_code"] == expected_s4_error
    assert any(a["kind"] == "one_layer_probe_plan" for a in insp["units"][0]["artifacts"])
    # Bundle still upgrades S1-S3 via Stage 5 cleanly and records Stage 4 FAILED honestly
    loaded_cpu_s4 = calibrate_stack.load_calibration_bundle(out_cpu_s4, target_sku="Ascend910_9392")
    assert loaded_cpu_s4.phase == "phase_b_sim_aligned"
    assert loaded_cpu_s4.stages["one_layer_subgraph"]["status"] == "FAILED"


@pytest.mark.tier1
def test_p1_2_stock_standard_s4_degrades_cleanly_and_explicit_trace_cmd_ingests_e2e(
    tmp_path: Path,
) -> None:
    """P1-2: stock standard profile degrades S4 cleanly; --s4-trace-dir & --s4-capture-cmd ingest E2E."""
    fixture_csv = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service" / "kernel_details.csv"
    assert fixture_csv.is_file(), f"Missing profiler fixture CSV: {fixture_csv}"

    # 1. Stock `standard` profile WITHOUT --s4-capture-cmd / --s4-trace-dir / custom S4 runner:
    #    exports timing-free probe plan, degrades S4 with explicit reason, completes S1-S3 + S5 cleanly!
    std_state = tmp_path / "std_stock_state"
    std_out = tmp_path / "std_stock_bundle"
    sum_std = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="standard",
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        capture_modes=("eager",),
        out_dir=std_out,
        options=WorkflowRunOptions(state_dir=std_state, campaign_id="camp_p1_2_std_stock"),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    assert sum_std.state is CampaignState.SUCCEEDED
    assert sum_std.exit_code is ExitCode.OK
    assert sum_std.counts.get("failed_terminal", 0) == 0

    insp_std = CampaignKernel(state_dir=std_state).inspect("camp_p1_2_std_stock", unit_id="s4_one_layer_dense_gqa")
    assert [u["unit_id"] for u in insp_std["units"]] == ["s4_one_layer_dense_gqa"]
    u_std = insp_std["units"][0]
    assert u_std["state"] == UnitState.SKIPPED.value
    u_std_sum = json.loads(str(u_std["result_summary_json"]))
    assert u_std_sum["status"] == "DEGRADED"
    assert u_std_sum["degraded_reason"] == "s4_1layer_workload_not_provided"
    assert any(a["kind"] == "one_layer_probe_plan" for a in u_std["artifacts"])

    loaded_std = calibrate_stack.load_calibration_bundle(std_out, target_sku="Ascend910_9392")
    assert loaded_std.phase == "phase_b_sim_aligned"
    assert loaded_std.stages["one_layer_subgraph"]["status"] == "DEGRADED"
    assert loaded_std.stages["one_layer_subgraph"]["degraded_reason"] == "s4_1layer_workload_not_provided"
    assert loaded_std.stages["sim_reconcile"]["status"] == "SUCCEEDED"

    # 2. Explicit `--s4-trace-dir` ingests a real profiler trace directory end-to-end with NO custom S4 runner!
    trace_dir = tmp_path / "real_trace_dir"
    prefill_trace = trace_dir / "prefill"
    prefill_trace.mkdir(parents=True)
    (prefill_trace / "kernel_details.csv").write_text(
        fixture_csv.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with fixture_csv.open(encoding="utf-8", newline="") as stream:
        first_kernel = next(csv.DictReader(stream))
    (prefill_trace / "step_trace_time.csv").write_text(
        f"Step,Stage(us),start_us\n0,{first_kernel['Duration(us)']},{first_kernel['Start Time(us)'].strip()}\n",
        encoding="utf-8",
    )
    td_state = tmp_path / "s4_trace_state"
    td_out = tmp_path / "s4_trace_bundle"
    sum_td = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        s4_trace_dir=trace_dir,
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=td_out,
        options=WorkflowRunOptions(state_dir=td_state, campaign_id="camp_p1_2_trace_dir"),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    assert sum_td.state is CampaignState.SUCCEEDED
    assert sum_td.exit_code is ExitCode.OK
    loaded_td = calibrate_stack.load_calibration_bundle(td_out, target_sku="Ascend910_9392")
    assert loaded_td.stages["one_layer_subgraph"]["status"] == "SUCCEEDED"
    assert loaded_td.stages["one_layer_subgraph"]["case_count"] == 1
    td_align = json.loads((td_out / "subgraph" / "one_layer_alignment.json").read_text(encoding="utf-8"))
    assert td_align["cases"][0]["step"] == 0
    assert td_align["cases"][0]["measurement_basis"] == "device_elapsed"
    assert td_align["cases"][0]["busy_union_ms"] > 0.0
    assert td_align["cases"][0]["kernel_breakdown"]
    assert str(td_align["cases"][0]["capture_uri"]).startswith("capture://")

    # 3. Explicit `--s4-capture-cmd` executes command via core.process and ingests captured trace end-to-end!
    cap_script = tmp_path / "run_s4_capture.py"
    cap_script.write_text(
        "\n".join(
            [
                "import os, pathlib, shutil, sys",
                "out_dir = pathlib.Path(sys.argv[1])",
                "plan_path = pathlib.Path(os.environ['MINDIE_S4_PLAN_PATH'])",
                "assert plan_path.is_file(), f'missing plan {plan_path}'",
                f"shutil.copytree({str(prefill_trace)!r}, out_dir, dirs_exist_ok=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cmd_state = tmp_path / "s4_cmd_state"
    cmd_out = tmp_path / "s4_cmd_bundle"
    sum_cmd = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        s4_capture_cmd=f"{sys.executable} {cap_script} {{output_dir}}",
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=cmd_out,
        options=WorkflowRunOptions(state_dir=cmd_state, campaign_id="camp_p1_2_capture_cmd"),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    assert sum_cmd.state is CampaignState.SUCCEEDED
    assert sum_cmd.exit_code is ExitCode.OK
    loaded_cmd = calibrate_stack.load_calibration_bundle(cmd_out, target_sku="Ascend910_9392")
    assert loaded_cmd.stages["one_layer_subgraph"]["status"] == "SUCCEEDED"
    cmd_align = json.loads((cmd_out / "subgraph" / "one_layer_alignment.json").read_text(encoding="utf-8"))
    assert cmd_align["cases"][0]["step"] == 0
    assert cmd_align["cases"][0]["measurement_basis"] == "device_elapsed"
    assert cmd_align["cases"][0]["busy_union_ms"] > 0.0
    assert cmd_align["cases"][0]["kernel_breakdown"]

    # 4. Explicit missing --s4-trace-dir fails honestly (NEVER fabricates timings!).
    bad_state = tmp_path / "s4_missing_state"
    sum_bad = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        with_1layer=True,
        s4_trace_dir=tmp_path / "does_not_exist",
        archetypes=("dense_gqa",),
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=tmp_path / "s4_missing_bundle",
        options=WorkflowRunOptions(state_dir=bad_state, campaign_id="camp_p1_2_missing"),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
    )
    assert sum_bad.counts["failed_terminal"] == 1
    insp_bad = CampaignKernel(state_dir=bad_state).inspect("camp_p1_2_missing", unit_id="s4_one_layer_dense_gqa")
    assert [u["unit_id"] for u in insp_bad["units"]] == ["s4_one_layer_dense_gqa"]
    assert insp_bad["units"][0]["attempts"][-1]["error_code"] == "S4_TRACE_DIR_NOT_FOUND"


@pytest.mark.tier1
def test_p1_3_zero_comparisons_never_publishes_phase_b_or_nominal_services(
    tmp_path: Path,
) -> None:
    """P1-3: measurement-only L0/S4 with zero baseline comparisons stays phase_a_empirical with zero nominal services."""
    # Omit the L0 geometry and S4 model identity needed to pair the observations with simulated baselines.
    base_runner = _make_phase_b_stage_runner(
        sku="Ascend910B4",
        soc_arch="A2",
        include_l0_geometry=False,
        handle_stage4=True,
    )

    out_meas = tmp_path / "meas_only_bundle"
    state_meas = tmp_path / "meas_only_state"
    sum_meas = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="local",
        profile="quick",
        with_1layer=True,
        archetypes=("dense_gqa",),
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_meas,
        options=WorkflowRunOptions(state_dir=state_meas, campaign_id="camp_p1_3_meas_only"),
        stage_runner=base_runner,
    )
    assert sum_meas.state is CampaignState.SUCCEEDED
    assert sum_meas.exit_code is ExitCode.OK
    assert not (out_meas / "sim_overlay" / "resource_services.json").exists()

    loaded_meas = calibrate_stack.load_calibration_bundle(out_meas, target_sku="Ascend910B4")
    assert loaded_meas.phase == "phase_a_empirical"
    assert loaded_meas.provenance_tag == "user-calibrated-empirical"
    assert loaded_meas.sim_alignment.present is False
    assert loaded_meas.sim_alignment.covered_families == ()
    assert "resource_services_profile" not in loaded_meas.sim_alignment.overlay_refs
    assert loaded_meas.stages["sim_reconcile"]["status"] == "DEGRADED"
    assert loaded_meas.stages["sim_reconcile"]["degraded_reason"] == "zero_matched_sim_comparisons"

    # 3. With require_sim_alignment=True, zero comparisons fails Stage 5 cleanly with ZERO_MATCHED_SIM_COMPARISONS!
    req_state = tmp_path / "req_align_state"
    req_out = tmp_path / "req_align_bundle"
    sum_req = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="local",
        profile="quick",
        enable_phase_b=True,
        require_sim_alignment=True,
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=req_out,
        options=WorkflowRunOptions(state_dir=req_state, campaign_id="camp_p1_3_require"),
        stage_runner=base_runner,
    )
    assert sum_req.counts["failed_terminal"] == 1
    insp_req = CampaignKernel(state_dir=req_state).inspect("camp_p1_3_require", unit_id="s5_sim_reconcile")
    assert [u["unit_id"] for u in insp_req["units"]] == ["s5_sim_reconcile"]
    assert insp_req["units"][0]["state"] == UnitState.FAILED_TERMINAL.value
    assert insp_req["units"][0]["attempts"][-1]["error_code"] == "ZERO_MATCHED_SIM_COMPARISONS"
    assert not (req_out / "sim_overlay" / "resource_services.json").exists()


@pytest.mark.tier1
def test_p0_3_phase_b_unverified_inter_node_samples_never_claim_physical_verification(
    tmp_path: Path,
) -> None:
    """Inter-node samples without distinct host evidence stay physically unverified in the bundle."""
    base_runner = _make_phase_b_stage_runner(sku="Ascend910B4", soc_arch="A2")

    def _runner_unverified_roce(ctx: UnitContext) -> Any:
        if ctx.unit_spec.stage_id == "hccl_fabric" and str(ctx.unit_spec.params.get("tier") or "").startswith("inter_node"):
            return {
                "tier": str(ctx.unit_spec.params["tier"]),
                "collective": str(ctx.unit_spec.params["collective"]),
                "size_bucket": str(ctx.unit_spec.params["size_bucket"]),
                "rank_groups": [2],
                "samples": [
                    {
                        "schema": "mindie-fabric-probe-sample/3",
                        "tier": str(ctx.unit_spec.params["tier"]),
                        "op": str(ctx.unit_spec.params["collective"]),
                        "bytes": int(sz),
                        "latency_us": 22.0 + int(sz) / 1.0e5,
                        "device_completion_us": 22.0 + int(sz) / 1.0e5,
                        "rank": rk,
                        "world_size": 2,
                        "group_size": 2,
                        "group_ranks": [0, 1],
                        "protocol": "RoCE",
                        "regime": "isolated",
                        "timing_mode": "eager",
                        "timer_source": "device_event",
                        "repeat_index": 0,
                        "run_id": "roce-no-host",
                        "validated": True,
                        "qualified": True,
                    }
                    for sz in (4096, 65536)
                    for rk in (0, 1)
                ],
            }
        return base_runner[ctx.unit_spec.stage_id](ctx)

    out_dir = tmp_path / "phase_b_roce_unverified"
    state_dir = tmp_path / "pb_roce_state"
    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="local",
        profile="quick",
        enable_phase_b=True,
        with_1layer=False,
        ops=("matmul",),
        dtypes=("bf16",),
        multi_node_hosts=("node0", "node1"),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_pb_roce_unver"),
        stage_runner=dict.fromkeys(base_runner, _runner_unverified_roce),
    )
    assert summary.state is CampaignState.SUCCEEDED
    units = CampaignKernel(state_dir).inspect(summary.campaign_id)["units"]
    fabric_receipts = [
        json.loads(unit["result_summary_json"]) for unit in units if unit["stage_id"] == "hccl_fabric"
    ]
    inter_node_receipts = [receipt for receipt in fabric_receipts if receipt["tier"].startswith("inter_node")]
    assert inter_node_receipts
    assert all(receipt["sample_count"] > 0 and receipt["physical_verification"] is False for receipt in inter_node_receipts)
    assert not (out_dir / "curves" / "hccl_profile.json").exists()
    loaded = calibrate_stack.load_calibration_bundle(out_dir)
    assert loaded.sim_alignment.overlay_refs["fabric_profile"] is None
    assert loaded.empirical_summary["hccl_summary"] == {}

    # Device-timed samples from two ranks on the same physical host also fail verification.
    collapsed_samples = [
        {
            "schema": "mindie-fabric-probe-sample/3",
            "tier": "inter_node_roce",
            "op": "all_reduce",
            "bytes": sz,
            "latency_us": 20.0 + sz / 1.0e5,
            "device_completion_us": 20.0 + sz / 1.0e5,
            "rank": rk,
            "world_size": 2,
            "group_size": 2,
            "group_ranks": [0, 1],
            "protocol": "RoCE",
            "regime": "isolated",
            "timing_mode": "eager",
            "timer_source": "device_event",
            "repeat_index": 0,
            "run_id": "collapsed-1",
            "validated": True,
            "qualified": True,
            "hostname": "same-phys",
        }
        for sz in (4096, 65536)
        for rk in (0, 1)
    ]
    fitted_bad, _, _ = calibrate_stack._fit_hccl_summary_and_profile(
        samples=collapsed_samples,
        sku="Ascend910B4",
        env_fp_id="env-test",
        tier_ranks={"inter_node_roce": [0, 1]},
    )
    assert fitted_bad["physical_verification"] is False
    assert fitted_bad["physical_verification_reason"] == "inter_node_unverified"
    assert fitted_bad["topology_verified"] is False
    assert fitted_bad["usable_for_link_override"] is False


@pytest.mark.tier0
def test_primitive_capture_stages_custody_checked_members(tmp_path: Path) -> None:
    env = {
        "sku": "Ascend910_9382", "cann_version": "26.2.rc1", "driver_version": "26.2.rc1",
        "env_fingerprint_id": "env-primitive-test", "calibration_clock_mhz": 1650,
    }
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({
        "schema_version": "mindie-sim.primitive-fit-capture/1",
        "environment": env,
        "capture_uri": "capture://test/launch/" + "a" * 64,
        "launch": [{"mode": "eager_single", "elapsed_ns": 12000}],
    }), encoding="utf-8")
    units = [{"state": "SUCCEEDED", "artifacts": [{
        "kind": "primitive_fit_capture", "path": capture, "sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
    }]}]
    root = tmp_path / "fit"
    staged = calibrate_stack._stage_live_primitive_fit(units, root, campaign_id="test", env=env)
    assert staged is not None
    assert {member.relative_path for member in staged.verified_members} == {
        "primitives/manifest.json", "primitives/table.json",
    }
    manifest = root / "calibration_bundle.v2.json"
    custody = calibrate_stack.verify_workflow_calibration_bundle(manifest)
    assert custody.primitives_overlay_dir == root / "primitives"
    assert custody.env_fingerprint_id == env["env_fingerprint_id"]

    table = root / "primitives/table.json"
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="member_sha256_mismatch"):
        calibrate_stack.verify_workflow_calibration_bundle(manifest)


def _offline_fit_document():
    return {
        "schema_version": "mindie-sim.primitive-fit-capture/1",
        "environment": {
            "sku": "Ascend950DT_9582", "cann_version": "9.3.0", "driver_version": "25.6.rc1",
            "env_fingerprint_id": "fixture-a5", "calibration_clock_mhz": 1650,
        },
        "capture_uri": "capture://fixture/mmad/" + "a" * 64,
        "primitives": [{"primitive": "P06_mmad", "mode": "bf16", "metric": "cube_only_rate", "value": 12e12}],
    }


@pytest.mark.tier1
@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(("fault", "code"), [
    ("bad_lineage", "PRIMITIVE_FIT_CAPTURE_INVALID"),
    ("missing_lineage", "PRIMITIVE_FIT_CAPTURE_INVALID"),
    ("no_measurements", "CALIBRATION_NO_MEASURED_PRIMITIVES"),
])
def test_offline_fit_rejects_invalid_data_before_writing(tmp_path, dry_run, fault, code):
    document = _offline_fit_document()
    if fault == "bad_lineage":
        document["capture_uri"] = "invalid"
    elif fault == "missing_lineage":
        del document["capture_uri"]
    else:
        document["primitives"] = []
    capture = tmp_path / "fit.json"
    capture.write_text(json.dumps(document))
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError) as error:
        calibrate_stack.run_calibrate_stack(
            offline=True, fit_captures=(capture,), out_dir=tmp_path / "bundle",
            options=WorkflowRunOptions(state_dir=tmp_path / "state", dry_run=dry_run),
        )
    assert error.value.error_code == code
    assert list(tmp_path.iterdir()) == [capture]


@pytest.mark.tier1
def test_archived_holdout_keeps_batch_scope_and_rejects_foreign_sku(tmp_path):
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(_offline_fit_document()))
    archive = tmp_path / "archive"
    archive.mkdir()
    model = archive / "config.json"
    model.write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 36}))
    csv_path = archive / "kernel_details_rank0.csv"
    csv_path.write_text("Name,Type,Accelerator Core,Start Time(us),Duration(us)\nAdd,Add,AI_VECTOR_CORE,10,2\n")
    metadata = {
        "status": "ok", "hardware_sku": "Ascend950DT_9582", "parallel_strategy": {"tp": 1, "dp": 1},
        "batch_profile": {"max_tokens": 5}, "profiled_requests": [{}] * 16,
        "kernel_csvs": [{"file": csv_path.name, "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}],
    }
    manifest = archive / "capture_meta.json"
    manifest.write_text(json.dumps(metadata))
    geometry, selected = calibrate_stack._archived_s4_geometry(archive)
    assert selected == csv_path
    assert (geometry["batch_size"], geometry["layers"], geometry["phase"], geometry["scope"]) == (16, 36, "mixed", "model")
    spec = calibrate_stack.build_calibrate_stack_campaign_spec(
        offline=True, fit_captures=(fit,), s4_trace_dir=archive, profile="full",
    )
    stage4, = (unit for unit in spec.units if unit.stage_id == "one_layer_subgraph")
    assert stage4.params["archetype"] == "dense_gqa"

    manifest.write_text(json.dumps({**metadata, "hardware_sku": "Ascend910_9382"}))
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError) as error:
        calibrate_stack.run_calibrate_stack(
            offline=True, fit_captures=(fit,), s4_trace_dir=archive, allow_cross_sku_overlay=True,
            options=WorkflowRunOptions(state_dir=tmp_path / "state"), out_dir=tmp_path / "bundle",
        )
    assert error.value.error_code == "CALIBRATION_HOLDOUT_SKU_MISMATCH"
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "bundle").exists()


@pytest.mark.tier1
def test_offline_bundle_seals_holdout_evidence_and_measured_metric(tmp_path):
    fit, holdout = tmp_path / "fit.json", tmp_path / "holdout.json"
    fit.write_text(json.dumps(_offline_fit_document()))
    holdout.write_text(json.dumps({"sku": "Ascend950DT_9582", "cases": [{
        "model": "qwen3-8b", "phase": "prefill", "scope": "model", "layers": 1,
        "batch_size": 2, "input_len": 32, "output_len": 4, "rank_id": 0, "step": 0,
        "window": {"start_ns": 0, "end_ns": 1_000_000_000},
        "elapsed_span_ms": 1000.0, "measurement_basis": "device_elapsed",
    }]}))
    bundle_dir = tmp_path / "bundle"
    summary = calibrate_stack.run_calibrate_stack(
        offline=True, framework="vllm-ascend@0.11", fit_captures=(fit,), s4_trace_dir=holdout,
        require_sim_alignment=True, out_dir=bundle_dir,
        options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.exit_code == 0
    bundle_file = bundle_dir / "calibration_bundle.v2.json"
    bundle = json.loads(bundle_file.read_bytes())
    members = {Path(row["path"]).name: bundle_dir / row["path"] for row in bundle["artifacts"]}
    for row in bundle["artifacts"]:
        assert hashlib.sha256((bundle_dir / row["path"]).read_bytes()).hexdigest() == row["sha256"]
    comparison, = bundle["sim_alignment"]["holdout_comparisons"]
    assert bundle["sim_alignment"]["covered_families"] == ["model"]
    assert comparison["scope"] == "model"
    assert comparison["measured_device_elapsed_ms"] == 1000.0
    assert comparison["applied_metrics"] == {"P06_mmad.bf16.cube_only_rate": 12e12}
    for side in ("baseline", "calibrated"):
        digest = comparison[f"{side}_receipt_sha256"]
        receipt = json.loads(members[f"{digest}.json"].read_bytes())
        span = receipt["summary"]["step_span_us"] / 1000
        assert span == comparison[f"{side}_device_elapsed_ms"]
        assert span - 1000.0 == comparison[f"{side}_signed_residual_ms"]
    alignment = json.loads(members["one_layer_alignment_dense_gqa.json"].read_bytes())
    case, = alignment["cases"]
    assert (case["batch_size"], case["scope"], case["layers"]) == (2, "model", 1)
    reconciliation = json.loads(members["sim_reconcile_result.json"].read_bytes())["sim_alignment"]
    assert reconciliation["holdout_comparisons"] == [comparison]
    assert reconciliation["subgraph_parity"]["regression_flag"] is True
    assert bundle["sim_alignment"]["subgraph_parity"] == reconciliation["subgraph_parity"]
    report = members["diff_report.md"].read_text(encoding="utf-8")
    assert "Stage 5: Simulator Baseline Parity Diff" in report
    assert "Holdout baseline exceeds the Law 5 parity threshold." in report
    assert "all measured families within Law 5 parity threshold" not in report
    assert "`vllm-ascend@0.11` | CANN `9.3.0`" in report
    assert f"Artifact: `{members['one_layer_alignment_dense_gqa.json'].relative_to(bundle_dir).as_posix()}`" in report
    assert members["receipts.through-stage5.jsonl"].stat().st_size > 0


@pytest.mark.tier1
@pytest.mark.parametrize("source_identity", ["capture_uri", "source_sha256"])
def test_offline_fit_rejects_same_measurements_in_distinct_wrappers(tmp_path, source_identity):
    document = _offline_fit_document()
    digest = document["capture_uri"].rsplit("/", 1)[-1]
    if source_identity == "source_sha256":
        document["capture_uri"] = "capture://fixture/mmad/" + "b" * 64
        document["source_sha256"] = digest
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(document), encoding="utf-8")
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"cases": [{
        "capture_uri": f"capture://other/holdout/{digest}",
        "phase": "prefill", "scope": "model", "elapsed_span_ms": 10.0,
    }]}), encoding="utf-8")
    assert hashlib.sha256(fit.read_bytes()).hexdigest() != hashlib.sha256(holdout.read_bytes()).hexdigest()
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError) as error:
        calibrate_stack.run_calibrate_stack(
            offline=True, fit_captures=(fit,), s4_trace_dir=holdout, require_sim_alignment=True,
            out_dir=tmp_path / "bundle", options=WorkflowRunOptions(state_dir=tmp_path / "state"),
        )
    assert error.value.error_code == "CALIBRATION_HOLDOUT_SOURCE_OVERLAP"
    assert set(tmp_path.iterdir()) == {fit, holdout}


@pytest.mark.tier1
def test_stage4_rejects_unresolved_stage1_framework_before_capture_plan(tmp_path: Path) -> None:
    runner = _make_phase_b_stage_runner(sku="Ascend910B4", soc_arch="A2", framework_name="unidentified")
    capture_calls: list[str] = []

    def capture(ctx: UnitContext) -> dict[str, Any]:
        capture_calls.append(ctx.unit_spec.unit_id)
        return runner["one_layer_subgraph"](ctx)

    state = tmp_path / "state"
    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend", sku="Ascend910B4", cann="9.2.0", with_1layer=True,
        ops=("matmul",), dtypes=("bf16",), out_dir=tmp_path / "bundle",
        options=WorkflowRunOptions(state_dir=state), stage_runner={**runner, "one_layer_subgraph": capture},
    )
    unit = CampaignKernel(state).inspect(summary.campaign_id, unit_id="s4_one_layer_dense_gqa")["units"][0]
    assert unit["last_error_code"] == "INVALID_STAGE1_RECEIPT"
    assert not unit["artifacts"]
    assert not capture_calls


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("engine_present", "required", "expected_error"),
    [
        (False, False, "PHASE_A_SIM_ABSENT"),
        (False, True, "SIM_ENGINE_UNAVAILABLE"),
        (True, False, "ModuleNotFoundError"),
    ],
)
def test_stage5_distinguishes_absence_from_broken_import_and_enforces_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_present: bool, required: bool, expected_error: str,
) -> None:
    if engine_present:
        original_import = builtins.__import__

        def broken_facade(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "mindie_agent.sim.primitives":
                raise ModuleNotFoundError("injected primitives import failure", name=name)
            return original_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", broken_facade)
    else:
        import importlib.util

        original = importlib.util.find_spec

        def find_spec(name, *args, **kwargs):
            return None if name == "mindie_agent.sim" else original(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    state_dir = tmp_path / "state"
    out_dir = tmp_path / "bundle"
    summary = calibrate_stack.run_calibrate_stack(
        sku="Ascend910_9392", cann="9.2.0", profile="quick", enable_phase_b=None if required else True,
        require_sim_alignment=required, ops=("matmul",), dtypes=("bf16",),
        stage_runner=_make_phase_b_stage_runner(handle_stage4=False),
        options=WorkflowRunOptions(state_dir=state_dir), out_dir=out_dir,
    )
    unit = CampaignKernel(state_dir).inspect(summary.campaign_id, unit_id="s5_sim_reconcile")["units"][0]
    assert unit["last_error_code"] == expected_error
    if expected_error == "PHASE_A_SIM_ABSENT":
        assert unit["state"] == UnitState.SKIPPED.value
        assert calibrate_stack.load_calibration_bundle(out_dir).phase == "phase_a_empirical"
    else:
        assert unit["state"] in {UnitState.FAILED_TERMINAL.value, UnitState.FAILED_RETRYABLE.value}
        if required:
            assert not (out_dir / "calibration_bundle.v1.json").exists()


@pytest.mark.tier1
def test_stage5_cannot_attest_alignment_with_prebuilt_execution_result(tmp_path: Path) -> None:
    from mindie_agent.workflows.api import UnitExecutionResult

    runners = _make_phase_b_stage_runner(handle_stage4=False)
    runners["sim_reconcile"] = lambda _ctx: UnitExecutionResult(
        state=UnitState.SUCCEEDED, summary={"sim_aligned": True, "sample_count": 1},
    )
    state_dir = tmp_path / "state"
    out_dir = tmp_path / "bundle"
    summary = calibrate_stack.run_calibrate_stack(
        sku="Ascend910_9392", cann="9.2.0", profile="quick", enable_phase_b=True,
        require_sim_alignment=True, ops=("matmul",), dtypes=("bf16",), stage_runner=runners,
        options=WorkflowRunOptions(state_dir=state_dir), out_dir=out_dir,
    )
    unit = CampaignKernel(state_dir).inspect(summary.campaign_id, unit_id="s5_sim_reconcile")["units"][0]
    assert unit["last_error_code"] == "INVALID_CALIBRATION_STAGE_EVIDENCE"
    assert not (out_dir / "calibration_bundle.v1.json").exists()


@pytest.mark.tier1
def test_one_layer_plans_bind_inline_architectures_and_first_decode_context():
    from mindie_agent.integrations.sim_adapter import export_sim_one_layer_probe_plan

    plans = [
        export_sim_one_layer_probe_plan(config, sku="Ascend910_9392", batch_size=2, input_len=32, output_len=4)
        for config in calibrate_stack._ONE_LAYER_ARCHETYPE_CONFIGS.values()
    ]
    assert len({plan["plan_id"] for plan in plans}) == len(plans)
    for plan in plans:
        clean = calibrate_stack._verify_timing_free_probe_plan(plan)
        prefill, decode = clean["cases"]
        assert (prefill["phase"], prefill["tokens"], prefill["context"]) == ("prefill", 32, 0)
        assert (decode["phase"], decode["tokens"], decode["context"]) == ("decode", 1, 32)
        assert prefill["batch_size"] == decode["batch_size"] == 2
        assert prefill["graph_id"] != decode["graph_id"]
        assert prefill["kernel_count"] > 0 and decode["kernel_count"] > 0
        assert prefill["physical_plan_sha256"] != decode["physical_plan_sha256"]
