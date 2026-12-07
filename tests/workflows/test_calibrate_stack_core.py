# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify calibration setup, capture, analysis, and calibration_bundle/1.

[Role]
  Verify resumable S1-S3 campaign spec compilation, lazy mindie_profiler imports,
  portable user-space calibration_bundle.v1.json publishing (zero _data/ writes),
  per-unit OOM/ABI isolation, thermal & declared-stack fail-closed guards,
  SHA-256 + SKU-mismatch verification across calibration bundles,
  dry-run zero-write guarantees, and real SIGKILL -> --resume zero-duplicate work.
[Invariants]
  * Pure CPU execution (DEV-ZERO-CTX): zero torch/torch_npu/mindie_sim imports.
  * Zero writes outside isolated pytest tmp_path / MINDIE_DATA_HOME.
[Timeouts & Locks]
  Runs in < 10 s including a bounded real-SIGKILL child subprocess test.
[Side-Effect Policy]
  Writes strictly inside isolated test directories.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mindie_agent.contracts.calibration_custody import canonical_bundle_sha256
from mindie_agent.coord.api import LeaseReceipt, LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.integrations.calibration_worker import stage_script
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.remote.target import machines_json_path
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import (
    CalibrationBundleManifest,
    CalibrationSkuMismatchError,
    CampaignState,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
)
from mindie_agent.workflows.kernel import CampaignKernel

REPO_ROOT = Path(__file__).resolve().parents[2]

_ISOLATED_CPU_WORKER = """
import importlib.util
import sys

sys.path.insert(0, sys.argv[1])
original_find_spec = importlib.util.find_spec

def find_spec(name, package=None):
    if name == "torch_npu":
        return None
    return original_find_spec(name, package)

importlib.util.find_spec = find_spec
exec(compile(sys.argv[2], "<calibration-worker>", "exec"))
assert "torch_npu" not in sys.modules
"""


def _run_cpu_calibration_worker(
    script: str,
    *,
    cwd: Path,
    env_overrides: tuple[tuple[str, str], ...] = (),
    timeout_s: float = 15.0,
) -> RemoteExecResult:
    child = run_owned(ProcessSpec(
        (sys.executable, "-I", "-B", "-c", _ISOLATED_CPU_WORKER, str(REPO_ROOT), script),
        Deadline.from_timeout(timeout_s),
        cwd=cwd,
        env_overrides=(*env_overrides, ("PATH", str(cwd))),
    ))
    stderr = child.stderr.decode("utf-8", errors="replace")
    assert child.exit_code == 0 and not child.timed_out and not child.stdout_truncated, stderr
    return RemoteExecResult(True, child.exit_code, child.stdout.decode("utf-8"), stderr)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("stage", "payload", "expected_status"),
    [
        (1, {"framework": "vllm-ascend@0.8.1", "cann": "9.2.0", "sku": "Ascend910B4",
             "allow_npu_smi": False}, None),
        (2, {"plan": {"cases": []}}, "torch_npu_unavailable"),
        (3, {"tier": "intra_node", "nodes": 1}, "torch_npu_unavailable"),
        (3, {"tier": "inter_node_roce", "nodes": 1}, "inter_node_unverified"),
    ],
)
def test_calibration_worker_stage_receipts_in_isolated_python(
    tmp_path: Path, stage: int, payload: dict[str, Any], expected_status: str | None,
) -> None:
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    result = _run_cpu_calibration_worker(
        stage_script(stage), cwd=tmp_path, env_overrides=(("MINDIE_CAL_PAYLOAD_B64", encoded),),
    )
    receipt = json.loads(result.stdout)

    if stage == 1:
        from mindie_agent.profiler.bench.env_fingerprint import (
            compute_env_fingerprint_id,
            compute_stack_fingerprint,
        )

        env = receipt["env"]
        assert env["sku"] == "Ascend910B4"
        assert env["framework_name"] == "vllm-ascend"
        assert env["framework_version"] == "0.8.1"
        assert env["env_fingerprint_id"] == compute_env_fingerprint_id(env)
        assert env["stack_fingerprint"] == compute_stack_fingerprint(env)
        assert receipt["abi_summary"]["schema"] == "mindie-bench-abi-summary/1"
        assert receipt["topology"] == {"sku": "Ascend910B4", "soc_arch": "A2", "dies_per_package": 1}
        return

    assert receipt["status"] == expected_status
    if expected_status == "inter_node_unverified":
        assert receipt["reason"] == "inter_node_requires_multinode_launcher"
        assert receipt["physical_verification"] is False
        assert receipt["nnodes"] == payload["nodes"]
    else:
        assert "torch_npu is not installed" in receipt["reason"]
    if stage == 3:
        assert receipt["hostname"]
        assert receipt["node_rank"] == 0
    assert {"manifest", "observations", "samples"}.isdisjoint(receipt)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for item in sorted(root.rglob("*")):
        st = item.stat()
        snap[str(item.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


def _make_fake_stage_runner(
    *,
    sku: str = "Ascend910_9392",
    soc_arch: str = "A3",
    cann_version: str = "9.2.0",
    framework_name: str = "vllm-ascend",
    framework_version: str = "0.8.1",
    observed_clock_mhz: float = 1650.0,
    nominal_clock_mhz: float = 1650.0,
    oom_families: set[str] | None = None,
    abi_unsupported_families: set[str] | None = None,
    fail_unit_ids: set[str] | None = None,
    exec_counts: dict[str, int] | None = None,
) -> Any:
    oom_set = oom_families or set()
    abi_set = abi_unsupported_families or set()
    fail_set = fail_unit_ids if fail_unit_ids is not None else set()
    counts = exec_counts if exec_counts is not None else {}

    def _runner(ctx: UnitContext) -> dict[str, Any]:
        uid = ctx.unit_spec.unit_id
        stage_id = ctx.unit_spec.stage_id
        params = dict(ctx.unit_spec.params)
        counts[uid] = counts.get(uid, 0) + 1

        if uid in fail_set:
            raise ConnectionError(f"Transport disconnected during acquisition of {uid}")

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
                "cann_packages": {"ops_transformer": cann_version, "ops_nn": cann_version, "hccl": cann_version, "atb": "absent"},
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
                "observed_clock_mhz": observed_clock_mhz,
                "nominal_clock_mhz": nominal_clock_mhz,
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
                    "degraded": False,
                    "probe_mode": "mock",
                    "supported_builders": 88,
                    "unsupported_builders": 2,
                    "failed_canaries": 0,
                    "available_targets": ["npu_quant_matmul", "npu_grouped_matmul"],
                    "unavailable_targets": [],
                    "abi_error_count": 0,
                },
                "topology": {
                    "sku": sku,
                    "soc_arch": soc_arch,
                    "dies_per_package": env_doc["dies_per_package"],
                },
            }

        if stage_id == "l0_curves":
            family = str(params["op_family"])
            if family in oom_set:
                return {"observations": [{"status": "over_budget", "qualified": False}]}
            if family in abi_set:
                return {"observations": [{"status": "abi_unsupported", "qualified": False}]}
            return {
                "op_family": family,
                "dtype": str(params["dtype"]),
                "capture_mode": str(params["capture_mode"]),
                "observed_clock_mhz": observed_clock_mhz,
                "nominal_clock_mhz": nominal_clock_mhz,
                "clock_source": "npu-smi_cur_freq_mhz",
                "observations": [
                    {
                        "schema": "mindie-bench-observation/2",
                        "op_family": family,
                        "case_id": f"{family}_{params['dtype']}_0",
                        "dtype": str(params["dtype"]),
                        "capture_mode": str(params["capture_mode"]),
                        "status": "ok",
                        "qualified": True,
                        "p50_us": 42.5,
                        "min_us": 41.0,
                        "p90_us": 44.0,
                        "p99_us": 45.2,
                        "cv_pct": 1.4,
                        "observed_clock_mhz": observed_clock_mhz,
                        "clock_source": "npu-smi_cur_freq_mhz",
                    }
                ],
                "qualified_cases": 1,
                "abi_unsupported_cases": 0,
                "over_budget_cases": 0,
                "median_cv_pct": 1.4,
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
                    "group_size": len(ranks),
                    "group_ranks": ranks,
                    "protocol": "HCCS",
                    "regime": "isolated",
                    "timing_mode": "eager", "timer_source": "device_event",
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

        raise AssertionError(f"Unexpected stage_id: {stage_id}")

    return _runner


@pytest.mark.tier0
def test_calibrate_stack_exports_and_lazy_profiler_import_isolation() -> None:
    assert calibrate_stack.WORKFLOW_TYPE is WorkflowType.CALIBRATE_STACK
    assert calibrate_stack.CALIBRATION_BUNDLE_SCHEMA == "mindie-calibration-bundle/1"
    assert callable(calibrate_stack.build_calibrate_stack_campaign_spec)
    assert callable(calibrate_stack.run_calibrate_stack)
    assert callable(calibrate_stack.resume_calibrate_stack)
    assert callable(calibrate_stack.load_calibration_bundle)

    # AST verify ZERO top-level imports of mindie_profiler, mindie_sim, torch, or torch_npu
    src_path = REPO_ROOT / "mindie_agent" / "workflows" / "calibrate_stack.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                assert top not in {"mindie_profiler", "mindie_sim", "torch", "torch_npu"}, (
                    f"Forbidden top-level import in calibrate_stack.py: {alias.name}"
                )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            assert top not in {"mindie_profiler", "mindie_sim", "torch", "torch_npu"}, (
                f"Forbidden top-level from-import in calibrate_stack.py: {stmt.module}"
            )


@pytest.mark.tier0
def test_build_calibrate_stack_campaign_spec_shared_env_fp_and_unit_graph() -> None:
    spec_a = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
    )
    spec_b = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
    )
    spec_other_fw = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="mindie-llm@2.0.RC1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
    )

    assert spec_a.workflow_type is WorkflowType.CALIBRATE_STACK
    assert spec_a.env_fingerprint_id == spec_b.env_fingerprint_id
    assert spec_a.env_fingerprint_id.startswith("env-ascend910_9392-cann9.2.0-")
    assert spec_a.env_fingerprint_id != spec_other_fw.env_fingerprint_id

    stage_ids = tuple(s.stage_id for s in spec_a.resolved_stages())
    assert stage_ids == ("env_abi", "l0_curves", "hccl_fabric")

    l0_units = [u for u in spec_a.units if u.stage_id == "l0_curves"]
    hccl_units = [u for u in spec_a.units if u.stage_id == "hccl_fabric"]
    assert len(l0_units) >= 3
    assert len(hccl_units) >= 3
    for u in (*l0_units, *hccl_units):
        assert u.upstream_unit_ids == ("s1_env_abi",)
        assert u.outer_timeout_s >= u.cleanup_grace_s + 60.0


@pytest.mark.tier1
def test_run_calibrate_stack_publishes_portable_user_space_bundle(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    data_home = Path(os.environ["MINDIE_DATA_HOME"])
    pkg_knowledge = REPO_ROOT / "mindie_agent" / "profiler" / "knowledge"
    knowledge_before = _snapshot_tree(pkg_knowledge)

    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        options=WorkflowRunOptions(state_dir=state_dir),
        stage_runner=_make_fake_stage_runner(),
    )

    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    bundle_arts = [a for a in summary.artifacts if a.kind == "calibration_bundle"]
    assert len(bundle_arts) == 1
    bundle_json = Path(bundle_arts[0].path)
    assert bundle_json.is_file()
    assert str(bundle_json).startswith(str(data_home / "calibrations"))

    bundle_dir = bundle_json.parent
    assert (bundle_dir / "env_abi.json").is_file()
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "diff_report.md").is_file()
    assert (bundle_dir / "curves" / "l0_matmul.jsonl").is_file()
    assert (bundle_dir / "curves" / "l0_norm.jsonl").is_file()
    assert (bundle_dir / "curves" / "hccl_samples.jsonl").is_file()
    assert (bundle_dir / "curves" / "hccl_profile.json").is_file()
    assert len((bundle_dir / "diff_report.md").read_bytes()) < 64 * 1024

    # Installed package knowledge/_data untouched
    assert _snapshot_tree(pkg_knowledge) == knowledge_before

    # Load and verify through load_calibration_bundle (both dir and file paths)
    loaded_from_dir = calibrate_stack.load_calibration_bundle(bundle_dir, target_sku="Ascend910_9392")
    loaded_from_file = calibrate_stack.load_calibration_bundle(bundle_json, target_sku="Ascend910_9392")
    assert isinstance(loaded_from_dir, CalibrationBundleManifest)
    assert loaded_from_dir == loaded_from_file
    assert loaded_from_dir.phase == "phase_a_empirical"
    assert loaded_from_dir.schema_version == "mindie-calibration-bundle/1"
    assert loaded_from_dir.privacy_verified is True
    assert loaded_from_dir.stages["one_layer_subgraph"]["status"] == "SKIPPED"
    assert loaded_from_dir.stages["sim_reconcile"]["status"] == "PHASE_A_SEALED"
    assert set(loaded_from_dir.sim_alignment.covered_families) >= {"matmul", "norm"}


@pytest.mark.tier0
def test_calibrate_stack_dry_run_zero_disk_writes(tmp_path: Path) -> None:
    state_dir = tmp_path / "dry_state"
    out_dir = tmp_path / "dry_out"
    data_home = Path(os.environ["MINDIE_DATA_HOME"])
    before_data = _snapshot_tree(data_home)

    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
    )

    assert summary.dry_run is True
    assert summary.exit_code is ExitCode.OK
    assert not state_dir.exists()
    assert not out_dir.exists()
    assert _snapshot_tree(data_home) == before_data


@pytest.mark.tier1
def test_calibrate_stack_resume_zero_duplicate_work_and_from_stage(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "bundle_out"
    spec = calibrate_stack.build_calibrate_stack_campaign_spec(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_dir,
    )
    first_hccl_id = next(u.unit_id for u in spec.units if u.stage_id == "hccl_fabric")
    counts: dict[str, int] = {}
    failing_units: set[str] = {first_hccl_id}
    runner = _make_fake_stage_runner(fail_unit_ids=failing_units, exec_counts=counts)

    # First run fails transiently on first_hccl_id with max_failures=1 -> PARTIAL (exit 3)
    partial = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul", "norm"),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_resume_01", max_failures=1),
        stage_runner=runner,
    )
    assert partial.state is CampaignState.PARTIAL
    assert partial.exit_code is ExitCode.DOMAIN_GATE_3
    assert counts["s1_env_abi"] == 1
    assert counts["s2_l0_matmul_bf16_eager"] == 1
    assert counts["s2_l0_norm_bf16_eager"] == 1

    # Clear injected transient outage and resume with --retry-failed:
    # previously SUCCEEDED units MUST have 0 duplicate executions!
    failing_units.clear()
    resumed = calibrate_stack.resume_calibrate_stack(
        "camp_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir, retry_failed=True),
        stage_runner=runner,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.exit_code is ExitCode.OK
    assert counts["s1_env_abi"] == 1
    assert counts["s2_l0_matmul_bf16_eager"] == 1
    assert counts["s2_l0_norm_bf16_eager"] == 1
    assert (out_dir / "calibration_bundle.v1.json").is_file()

    # --from-stage hccl_fabric re-runs ONLY hccl_fabric, preserving S1 and S2 cache hits
    hccl_before = counts[first_hccl_id]
    rerun_hccl = calibrate_stack.resume_calibrate_stack(
        "camp_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir, from_stage="hccl_fabric"),
        stage_runner=runner,
    )
    assert rerun_hccl.state is CampaignState.SUCCEEDED
    assert counts["s1_env_abi"] == 1
    assert counts["s2_l0_matmul_bf16_eager"] == 1
    assert counts[first_hccl_id] == hccl_before + 1


@pytest.mark.tier1
def test_l0_oom_and_abi_errors_isolate_per_unit_without_aborting_siblings(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "isolated_bundle"
    counts: dict[str, int] = {}
    runner = _make_fake_stage_runner(
        oom_families={"mla"},
        abi_unsupported_families={"gmm"},
        exec_counts=counts,
    )

    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul", "gmm", "mla", "norm"),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir),
        stage_runner=runner,
    )

    # Sibling healthy families and HCCL units must all have executed despite mla OOM & gmm ABI failure
    assert counts["s2_l0_matmul_bf16_eager"] == 1
    assert counts["s2_l0_norm_bf16_eager"] == 1
    assert counts["s2_l0_mla_bf16_eager"] == 1
    assert counts["s2_l0_gmm_bf16_eager"] == 1
    assert summary.counts["failed_terminal"] == 2
    assert summary.counts["succeeded"] >= 4  # env_abi + matmul + norm + hccl units

    bundle_path = out_dir / "calibration_bundle.v1.json"
    assert bundle_path.is_file()
    loaded = calibrate_stack.load_calibration_bundle(bundle_path, target_sku="Ascend910_9392")
    assert set(loaded.stages["l0_curves"]["ops_completed"]) == {"matmul", "norm"}
    assert set(loaded.stages["l0_curves"]["ops_quarantined"]) == {"gmm", "mla"}
    assert set(loaded.sim_alignment.covered_families) >= {"matmul", "norm"}
    assert set(loaded.sim_alignment.baseline_fallback_families) >= {"gmm", "mla"}


@pytest.mark.tier1
def test_stage1_declared_mismatch_and_thermal_throttle_fail_closed(tmp_path: Path) -> None:
    # 1. Declared SKU contradicts probed live SKU -> Stage 1 fails closed and skips S2/S3
    counts_sku: dict[str, int] = {}
    summary_sku = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend950DT_9582",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=tmp_path / "sku_conflict",
        options=WorkflowRunOptions(state_dir=tmp_path / "s_sku"),
        stage_runner=_make_fake_stage_runner(sku="Ascend910B4", soc_arch="A2", exec_counts=counts_sku),
    )
    assert summary_sku.state is CampaignState.FAILED
    assert counts_sku == {"s1_env_abi": 1}
    assert not (tmp_path / "sku_conflict" / "calibration_bundle.v1.json").exists()

    # 2. Declared CANN contradicts probed CANN -> fails closed unless allow_declared_mismatch=True
    summary_cann = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.3.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=tmp_path / "cann_conflict",
        options=WorkflowRunOptions(state_dir=tmp_path / "s_cann"),
        stage_runner=_make_fake_stage_runner(cann_version="8.2.0"),
    )
    assert summary_cann.state is CampaignState.FAILED
    assert not (tmp_path / "cann_conflict" / "calibration_bundle.v1.json").exists()

    # 3. Thermal throttle (< 0.90x nominal) rejects L0 unit as FAILED_RETRYABLE (thermal_valid=False)
    kernel = CampaignKernel(state_dir=tmp_path / "s_thermal")
    summary_th = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=tmp_path / "thermal_out",
        options=WorkflowRunOptions(state_dir=tmp_path / "s_thermal", campaign_id="camp_thermal"),
        kernel=kernel,
        stage_runner=_make_fake_stage_runner(observed_clock_mhz=1200.0, nominal_clock_mhz=1650.0),
    )
    assert summary_th.counts["failed_retryable"] >= 1
    inspected = kernel.inspect("camp_thermal", unit_id="s2_l0_matmul_bf16_eager")
    assert inspected["campaign"]["workflow_type"] == WorkflowType.CALIBRATE_STACK.value
    assert inspected["units"][0]["state"] == UnitState.FAILED_RETRYABLE.value
    assert inspected["units"][0]["attempts"][-1]["thermal_valid"] == 0


@pytest.mark.tier0
def test_load_calibration_bundle_phase_a_phase_b_sha256_and_sku_guard(tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle_a"
    calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=tmp_path / "campaigns"),
        stage_runner=_make_fake_stage_runner(sku="Ascend910B4", soc_arch="A2"),
    )

    # Cross-SKU fails closed with CalibrationSkuMismatchError (exit 2, CALIBRATION_SKU_MISMATCH)
    with pytest.raises(CalibrationSkuMismatchError) as exc_info:
        calibrate_stack.load_calibration_bundle(out_dir, target_sku="Ascend950DT_9582")
    assert exc_info.value.exit_code is ExitCode.USAGE_ERROR
    assert exc_info.value.error_code == "CALIBRATION_SKU_MISMATCH"

    # Explicit cross-SKU opt-in succeeds and stamps warning provenance
    cross = calibrate_stack.load_calibration_bundle(
        out_dir, target_sku="Ascend950DT_9582", allow_cross_sku_overlay=True
    )
    assert cross.provenance_tag == "user-calibrated-bundle-cross-sku-warning"

    # Phase B bundle (phase_b_sim_aligned) accepted transparently
    phase_b_dir = tmp_path / "bundle_b"
    phase_b_dir.mkdir()
    overlay_dir = phase_b_dir / "evidence"
    overlay_dir.mkdir()
    res_file = overlay_dir / "alignment.json"
    res_file.write_text('{"schema":"mindie-sim.user-profile/2"}\n', encoding="utf-8")
    res_sha = hashlib.sha256(res_file.read_bytes()).hexdigest()
    phase_b_body: dict[str, Any] = {
        "schema": "mindie-calibration-bundle/1",
        "schema_version": "mindie-calibration-bundle/1",
        "bundle_version": 1,
        "phase": "phase_b_sim_aligned",
        "bundle_tier": "phase_b_sim_aligned",
        "provenance_tag": "user-calibrated-sim-aligned",
        "stack_fingerprint": "cal-ascend950dt_9582-vllm_ascend_0_8_1-cann9_2_0-0123456789abcdef",
        "env_fingerprint_id": "env-ascend950dt_9582-cann9.2.0-0123456789abcdef",
        "campaign_id": "camp_phase_b",
        "created_utc": "2026-11-30T00:00:00Z",
        "privacy_verified": True,
        "target_stack": {
            "sku": "Ascend950DT_9582", "soc_arch": "A5", "cann_version": "9.2.0", "driver_version": "25.6.rc1",
        },
        "stages": {"sim_reconcile": {"status": "SUCCEEDED"}},
        "empirical_summary": {},
        "artifacts": [
            {
                "artifact_id": "art_overlay",
                "name": "alignment",
                "path": "evidence/alignment.json",
                "kind": "sim_overlay",
                "schema_version": "mindie-sim.user-profile/2",
                "location_type": "local",
                "host_alias": None,
                "sha256": res_sha,
                "size_bytes": res_file.stat().st_size,
                "generation": 1,
                "quarantined": False,
                "qualified": True,
                "unit_id": None,
                "attempt_id": None,
                "created_at_utc": "2026-11-30T00:00:00Z",
            }
        ],
        "sim_alignment": {
            "present": True,
            "baseline_id": "sim-v0.2.0-a5",
            "overall_mape_pct": 4.2,
            "overall_p90_ape_pct": 8.1,
            "covered_families": ["matmul", "gmm"],
            "baseline_fallback_families": ["recurrent"],
            "family_parity": {"matmul": {"mape_pct": 3.5}},
            "regression_flags": [],
            "overlay_refs": {},
        },
    }
    canonical = json.dumps(phase_b_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    phase_b_body["bundle_sha256"] = hashlib.sha256(canonical).hexdigest()
    (phase_b_dir / "calibration_bundle.v1.json").write_text(
        json.dumps(phase_b_body, indent=2) + "\n", encoding="utf-8"
    )
    loaded_b = calibrate_stack.load_calibration_bundle(phase_b_dir, target_sku="Ascend950DT_9582")
    assert loaded_b.phase == "phase_b_sim_aligned"
    assert loaded_b.sim_alignment.present is True
    assert loaded_b.sim_alignment.overall_mape_pct == pytest.approx(4.2)

    # Tampering an artifact byte MUST fail closed on SHA-256 verification
    res_file.write_text('{"schema":"mindie-sim.user-profile/2","tampered":true}\n', encoding="utf-8")
    with pytest.raises((ValueError, Exception), match="SHA-256|sha256|integrity|mismatch"):
        calibrate_stack.load_calibration_bundle(phase_b_dir, target_sku="Ascend950DT_9582")

    # Tampering bundle_sha256 MUST fail closed
    tampered_bundle = dict(phase_b_body)
    tampered_bundle["bundle_sha256"] = "0" * 64
    (phase_b_dir / "calibration_bundle.v1.json").write_text(
        json.dumps(tampered_bundle, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="SHA-256|sha256"):
        calibrate_stack.load_calibration_bundle(phase_b_dir, target_sku="Ascend950DT_9582")

    # Path traversal in artifact path MUST fail closed
    trav_body = dict(phase_b_body)
    trav_body.pop("bundle_sha256", None)
    trav_art = dict(phase_b_body["artifacts"][0])
    trav_art["path"] = "../escape.json"
    trav_body["artifacts"] = [trav_art]
    trav_canonical = json.dumps(trav_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    trav_body["bundle_sha256"] = hashlib.sha256(trav_canonical).hexdigest()
    (phase_b_dir / "calibration_bundle.v1.json").write_text(
        json.dumps(trav_body, indent=2) + "\n", encoding="utf-8"
    )
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="traversal|escapes|member_path_invalid"):
        calibrate_stack.load_calibration_bundle(phase_b_dir, target_sku="Ascend950DT_9582")


@pytest.mark.tier1
def test_default_cpu_runner_fails_honestly_without_torch_npu_and_blocks_pkg_data_write(
    tmp_path: Path,
) -> None:
    # Default runner without torch_npu executes Stage 1 cleanly and marks S2/S3 TORCH_NPU_UNAVAILABLE
    summary = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="auto",
        sku="auto",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=tmp_path / "cpu_out",
        options=WorkflowRunOptions(state_dir=tmp_path / "cpu_campaigns", campaign_id="camp_cpu_honest"),
    )
    assert summary.counts["succeeded"] == 1  # s1_env_abi only; zero fabricated L0/HCCL timings!
    assert summary.counts["failed_terminal"] >= 1
    assert not (tmp_path / "cpu_out" / "calibration_bundle.v1.json").exists()

    # Refusing to publish inside mindie_profiler/knowledge (installed package data)
    forbidden_dir = REPO_ROOT / "mindie_agent" / "profiler" / "knowledge" / "evil_bundle"
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError, match="package"):
        calibrate_stack.run_calibrate_stack(
            framework="vllm-ascend@0.8.1",
            cann="9.2.0",
            sku="Ascend910_9392",
            host="local",
            profile="quick",
            ops=("matmul",),
            dtypes=("bf16",),
            out_dir=forbidden_dir,
            options=WorkflowRunOptions(state_dir=tmp_path / "forbidden_campaigns"),
            stage_runner=_make_fake_stage_runner(),
        )
    assert not forbidden_dir.exists()


@pytest.mark.tier1
def test_real_sigkill_mid_calibrate_stack_resume_zero_duplicate_work(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("SIGKILL child test is POSIX-only")

    state_dir = tmp_path / "sigkill_state"
    out_dir = tmp_path / "sigkill_bundle"
    marker_file = tmp_path / "u_matmul_started.flag"
    log_file = tmp_path / "exec_log.jsonl"

    child_code = f"""
import json, sys, time
from pathlib import Path
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows.api import UnitExecutionResult, UnitState, WorkflowRunOptions

log_path = Path({str(log_file)!r})
marker = Path({str(marker_file)!r})

def runner(ctx):
    uid = ctx.unit_spec.unit_id
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"uid": uid}}) + "\\n")
        fh.flush()
    if uid == "s1_env_abi":
        from mindie_agent.profiler.bench.env_fingerprint import compute_env_fingerprint_id, compute_stack_fingerprint
        env_doc = {{
            "schema": "mindie-bench-env/1", "sku": "Ascend910_9392", "soc_arch": "A3",
            "dies_per_package": 2, "hw_geometry": {{}}, "driver_version": "25.0.0",
            "cann_version": "9.2.0", "cann_innerversion": "V100R001C20",
            "cann_packages": {{}}, "torch_version": "2.6.0", "torch_npu_version": "2.6.0",
            "va_commit": "abc1234", "triton_version": "absent", "custom_op_libs": {{}},
            "profiler_version": "0.2.0", "timing_protocol_id": "certified_5w_3t_20r_3xl2_2p5ms",
            "cache_partition": "shared", "framework_name": "vllm-ascend",
            "framework_version": "0.8.1", "framework_commit": "abc1234",
            "observed_clock_mhz": 1650.0, "nominal_clock_mhz": 1650.0,
            "clock_source": "npu-smi_cur_freq_mhz", "mspti_available": True,
        }}
        env_doc["env_fingerprint_id"] = compute_env_fingerprint_id(env_doc)
        env_doc["stack_fingerprint"] = compute_stack_fingerprint(env_doc)
        return {{"env": env_doc, "abi_summary": {{"supported_builders": 10, "unsupported_builders": 0, "failed_canaries": 0}}, "topology": {{"dies_per_package": 2}}}}
    if uid == "s2_l0_norm_bf16_eager":
        (ctx.work_dir / "partial.tmp").write_text("torn", encoding="utf-8")
        marker.write_text("ready", encoding="utf-8")
        time.sleep(30.0)
    if ctx.unit_spec.stage_id == "l0_curves":
        return {{
            "op_family": ctx.unit_spec.params["op_family"],
            "dtype": ctx.unit_spec.params["dtype"],
            "capture_mode": ctx.unit_spec.params["capture_mode"],
            "observed_clock_mhz": 1650.0, "nominal_clock_mhz": 1650.0,
            "clock_source": "npu-smi_cur_freq_mhz",
            "observations": [{{"schema": "mindie-bench-observation/2", "op_family": ctx.unit_spec.params["op_family"], "case_id": uid, "status": "ok", "qualified": True, "p50_us": 12.0, "cv_pct": 1.0}}],
            "qualified_cases": 1, "abi_unsupported_cases": 0, "over_budget_cases": 0, "median_cv_pct": 1.0,
        }}
    return {{
        "tier": ctx.unit_spec.params["tier"],
        "collective": ctx.unit_spec.params["collective"],
        "size_bucket": ctx.unit_spec.params["size_bucket"],
        "rank_groups": [2],
        "samples": [],
    }}

calibrate_stack.run_calibrate_stack(
    framework="vllm-ascend@0.8.1",
    cann="9.2.0",
    sku="Ascend910_9392",
    host="local",
    profile="quick",
    ops=("matmul", "norm"),
    dtypes=("bf16",),
    out_dir={str(out_dir)!r},
    options=WorkflowRunOptions(state_dir={str(state_dir)!r}, campaign_id="camp_sigkill"),
    stage_runner=runner,
)
"""
    with spawn_owned(SpawnSpec(
        (sys.executable, "-c", child_code),
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        stdin_pipe=False, stdout_pipe=False, stderr_pipe=False,
    )) as proc:
        deadline = time.monotonic() + 10.0
        while not marker_file.is_file() and time.monotonic() < deadline:
            assert proc.poll() is None, "Child exited unexpectedly before marker"
            time.sleep(0.05)
        assert marker_file.is_file(), "Child never reached kill point"
        proc.send_signal(signal.SIGKILL)
        assert proc.wait(timeout=5.0) == -signal.SIGKILL

    # Resume in-process and verify exact zero duplicate work on s1_env_abi & s2_l0_matmul_bf16_eager
    resume_counts: dict[str, int] = {}
    resumed = calibrate_stack.resume_calibrate_stack(
        "camp_sigkill",
        options=WorkflowRunOptions(state_dir=state_dir),
        stage_runner=_make_fake_stage_runner(exec_counts=resume_counts),
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.exit_code is ExitCode.OK
    assert "s1_env_abi" not in resume_counts
    assert "s2_l0_matmul_bf16_eager" not in resume_counts
    assert resume_counts["s2_l0_norm_bf16_eager"] == 1
    assert (out_dir / "calibration_bundle.v1.json").is_file()
    # Partial .tmp file must have been quarantined on resume
    quarantine_files = list((state_dir / "camp_sigkill" / "quarantine").glob("*partial.tmp"))
    assert len(quarantine_files) == 1


@pytest.mark.tier1
@pytest.mark.parametrize("case", ["blocked_l0", "insufficient_devices", "unqualified_hccl", "qualified"])
def test_remote_acquisition_only_qualifies_measured_samples(tmp_path: Path, case: str) -> None:
    """Exercise real lease allocation, worker receipt handling, and bundle publication."""
    pytest.importorskip("fcntl", reason="The local host queue transport runs the POSIX worker")
    from coord.test_coord_queue_probe import SAMPLE_A2_IDLE_4_CARDS

    host = "calibration-worker"
    sku = "Ascend910B4"
    machines = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias=host, ssh_host="worker.example", machine_type="A2"), path=machines)
    client = HostQueueClient(
        registry=load_machines(path=machines), data_home=tmp_path / "data",
        host_state_dir=str(tmp_path / "queue"),
        transport=LocalHostQueueTransport(
            test_hooks={"_test_npu_smi_text": SAMPLE_A2_IDLE_4_CARDS, "_test_listening_ports": []},
            python_executable=sys.executable,
        ),
    )

    def acquire(*, host: str, cards: int) -> LeaseReceipt:
        receipt = client.submit_acquire(LeaseRequest(
            host_alias=host, owner="calibration-test", requested_count=cards,
        ))
        assert receipt.state == "active"
        return receipt

    def release(info: dict[str, Any]) -> None:
        receipt = client.release(
            host, lease_id=info["lease_id"], coordination_epoch=info["coordination_epoch"],
            fence_token=info["fence_token"], quiet=True,
        )
        assert receipt.resources_released

    def ssh_runner(target: str, command: str, _cwd: str | None, _timeout: float) -> RemoteExecResult:
        assert target == host
        tokens = shlex.split(command)
        snippet = tokens[-1]
        encoded_payload = snippet.split(" = '", 1)[1].split("'", 1)[0]
        request = json.loads(base64.b64decode(encoded_payload))
        if "plan" in request:
            assert "ASCEND_RT_VISIBLE_DEVICES=0" in tokens
            blocked = {"case_id": "matmul_blocked", "status": "blocked", "qualified": False}
            rows = [blocked]
            if case != "blocked_l0":
                rows.insert(0, {
                    "schema": "mindie-bench-observation/2",
                    "op_family": "matmul", "case_id": "matmul_measured",
                    "status": "ok", "qualified": True, "p50_us": 18.5, "cv_pct": 1.1,
                })
            body = {"rc": 0, "manifest": {"blocked_cases": [blocked]}, "observations": rows}
        elif case == "insufficient_devices":
            body = {"status": "insufficient_devices", "visible_npus": 1}
        else:
            (ranks,) = request["rank_groups"]
            assert ranks == 2
            samples = [
                {
                    "schema": "mindie-fabric-probe-sample/3",
                    "tier": request["tier"], "op": request["collective"],
                    "world_size": ranks, "rank": rank, "group_size": ranks, "group_ranks": list(range(ranks)),
                    "bytes": size, "latency_us": 10.0 + size / 1e5, "device_completion_us": 10.0 + size / 1e5,
                    "protocol": "HCCS", "regime": "isolated", "timing_mode": "eager", "timer_source": "device_event",
                    "repeat_index": 0, "run_id": "single-host-measurement",
                    "validated": True, "qualified": case != "unqualified_hccl",
                }
                for size in request["sizes_bytes"]
                for rank in range(ranks)
            ]
            body = {"status": "ok", "rc": 0, "rank_groups": [ranks], "samples": samples}
        return RemoteExecResult(True, 0, json.dumps(body), "")

    observe_environment = _make_fake_stage_runner(sku=sku, soc_arch="A2")

    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "bundle"
    result = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1", cann="9.2.0", sku=sku, host=host, profile="quick",
        ops=("matmul",), dtypes=("bf16",), ranks=(2,), out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="cal-measurements", max_failures=64),
        stage_runner={"env_abi": observe_environment}, remote_runner=ssh_runner,
        lease_manager=SimpleNamespace(acquire=acquire, release=release),
    )
    snapshot = CampaignKernel(state_dir).inspect("cal-measurements")
    l0 = next(unit for unit in snapshot["units"] if unit["unit_id"] == "s2_l0_matmul_bf16_eager")
    hccl = [unit for unit in snapshot["units"] if unit["stage_id"] == "hccl_fabric"]
    assert hccl
    assert {lease["state"] for lease in client.status(host)["leases"]} == {"released"}
    if case == "blocked_l0":
        assert result.state is CampaignState.FAILED
        assert l0["state"] == UnitState.FAILED_TERMINAL.value
        assert l0["attempts"][-1]["error_code"] == "L0_ALL_CASES_BLOCKED_OR_UNQUALIFIED"
        assert {artifact["kind"] for artifact in l0["artifacts"]} <= {"l0_campaign_manifest"}
        return

    assert l0["state"] == UnitState.SUCCEEDED.value
    curve = next(Path(art["path"]) for art in l0["artifacts"] if art["kind"] == "l0_curve")
    rows = [json.loads(line) for line in curve.read_text(encoding="utf-8").splitlines()]
    assert [(row["case_id"], row["qualified"]) for row in rows] == [
        ("matmul_measured", True), ("matmul_blocked", False),
    ]
    if case == "unqualified_hccl":
        assert result.counts["failed_retryable"] == len(hccl)
        assert {unit["last_error_code"] for unit in hccl} == {"HCCL_ZERO_QUALIFIED_SAMPLES"}
        assert all(not unit["artifacts"] for unit in hccl)
    else:
        assert result.state is CampaignState.SUCCEEDED
        bundle = calibrate_stack.load_calibration_bundle(out_dir, target_sku=sku)
        assert bundle.empirical_summary["l0_families"]["matmul"]["qualified"] == 1
        if case == "insufficient_devices":
            assert {unit["last_error_code"] for unit in hccl} == {"HCCL_INSUFFICIENT_DEVICES"}
        else:
            assert bundle.empirical_summary["hccl_summary"]
            assert all(unit["state"] == UnitState.SUCCEEDED.value for unit in hccl)


@pytest.mark.tier1
def test_calibrate_stack_atomic_staged_publish_inside_lock_and_out_dir_separation(tmp_path: Path) -> None:
    """P1-6: --out dir never collides with summary.json; staged publish swaps atomically inside lock."""
    state_dir = tmp_path / "atomic_state"
    out_dir = tmp_path / "fresh_bundle_dir"

    # 1. Passing same fresh directory to out_dir AND options.out_path writes bundle + summary.json cleanly.
    first = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910_9392",
        host="local",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_atomic", out_path=out_dir),
        stage_runner=_make_fake_stage_runner(),
    )
    assert first.state is CampaignState.SUCCEEDED
    assert first.exit_code is ExitCode.OK
    assert first.receipt_unconfirmed is False
    assert (out_dir / "calibration_bundle.v1.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert any(a.kind == "calibration_bundle" for a in first.artifacts)
    original_bundle_bytes = (out_dir / "calibration_bundle.v1.json").read_bytes()

    # Replay against an output path whose parent is a regular file.
    blocked_parent = tmp_path / "blocked_parent"
    blocked_parent.write_text("file occupying the directory", encoding="utf-8")
    with pytest.raises(OSError):
        calibrate_stack.resume_calibrate_stack(
            "camp_atomic", out_dir=blocked_parent / "bundle",
            options=WorkflowRunOptions(state_dir=state_dir, from_stage="hccl_fabric"),
            stage_runner=_make_fake_stage_runner(),
        )
    assert (out_dir / "calibration_bundle.v1.json").read_bytes() == original_bundle_bytes
    assert blocked_parent.read_text(encoding="utf-8") == "file occupying the directory"
    assert not list(tmp_path.glob(".*.stage.*"))
    assert CampaignKernel(state_dir).status("camp_atomic").state is CampaignState.FAILED


@pytest.mark.tier1
def test_p1_4_remote_stage_runtime_sync_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.offload import executor as offload_exec
    from mindie_agent.offload.api import WheelSyncReceipt

    host = "old-worker"
    upsert_machine(MachineRecord(alias=host, ssh_host="old-worker.example", ssh_user="tester"), path=machines_json_path())
    marker = tmp_path / "stage-dispatch"
    stage = f"from pathlib import Path; Path({str(marker)!r}).touch()"

    def old_python(target: str, command: str, _cwd: str | None, _timeout: float) -> RemoteExecResult:
        assert target == host
        assert "MINDIE_PY_PROBE" in command
        return RemoteExecResult(True, 0, "MINDIE_PY_PROBE|OLD|/usr/bin/python3.9|3.9.18\n", "")

    with monkeypatch.context() as ssh:
        ssh.setattr(offload_exec, "_default_remote_runner", old_python)
        data, code, message = calibrate_stack._run_remote_calibrate_python(host, stage, {}, timeout_s=10.0)
    assert (data, code) == (None, "REMOTE_PYTHON_TOO_OLD")
    assert "3.9" in message
    assert not marker.exists()

    synced = WheelSyncReceipt(
        package_name="mindie-profiler", mode="wheel_installed", target_host=host, target_container=None,
        required_specifier=">=0.2.0", installed_version="0.2.0", wheel_sha256=None,
        remote_pythonpath=None, import_smoke_passed=True, elapsed_ms=0, remote_python_bin=None,
    )
    cache_dir = offload_exec._resolve_remote_stage_cache_dir()
    digest = offload_exec._compute_local_package_tree_digest("mindie-profiler")
    offload_exec._write_stage_cache_receipt(cache_dir, synced, local_digest=digest)
    entry = offload_exec._stage_cache_entry_path(
        cache_dir, target_host=host, target_container=None, package_name="mindie-profiler", local_digest=digest,
    )
    assert json.loads(entry.read_bytes())["remote_python_bin"] is None

    def missing_python(target: str, command: str, _cwd: str | None, _timeout: float) -> RemoteExecResult:
        assert target == host
        assert "MINDIE_PY_PROBE" in command
        return RemoteExecResult(True, 0, "MINDIE_PY_PROBE|NONE||\n", "")

    monkeypatch.setattr(offload_exec, "_default_remote_runner", missing_python)
    data, code, message = calibrate_stack._run_remote_calibrate_python(host, stage, {}, timeout_s=10.0)
    assert (data, code) == (None, "REMOTE_PYTHON_NOT_FOUND")
    assert "Python" in message
    assert not marker.exists()


@pytest.mark.tier1
def test_p0_3_remote_multinode_roce_gang_lease_and_distinct_host_verification(
    tmp_path: Path,
) -> None:
    """P0-3: Remote inter-node RoCE uses gang lease + multi-node launcher and hard-rejects single-host collapse."""
    import re

    # Remote multi-node RoCE acquires gang lease, dispatches per-node with --nnodes/--node_rank/--rdzv_endpoint.
    def _decode_cmd(cmd: str) -> tuple[str, dict[str, Any]]:
        tokens = shlex.split(cmd)
        code = tokens[-1]
        m_p = re.search(r"MINDIE_CAL_PAYLOAD_B64'\] = '([A-Za-z0-9+/=]+)'", code)
        m_s = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", code)
        payload = json.loads(base64.b64decode(m_p.group(1)).decode("utf-8")) if m_p else {}
        src = base64.b64decode(m_s.group(1)).decode("utf-8") if m_s else ""
        return src, payload

    class _FakeGangLeaseMgr:
        def __init__(self) -> None:
            self.events: list[str] = []

        def acquire(self, *, host: str, cards: int) -> dict[str, Any]:
            self.events.append(f"acquire:{host}:{cards}")
            return {
                "lease_id": f"single-{host}-{cards}",
                "fence_token": 10,
                "coordination_epoch": "ep1",
                "allowed_phy_ids": list(range(cards)),
                "ascend_rt_visible_devices": ",".join(str(i) for i in range(cards)),
            }

        def acquire_gang(self, *, hosts: tuple[str, ...], cards_per_node: int) -> dict[str, Any]:
            self.events.append(f"acquire_gang:{','.join(hosts)}:{cards_per_node}")
            return {
                "lease_id": "gang-roce-1",
                "state": "active",
                "master_addr": "192.0.2.19",
                "master_port": 29600,
                "nnodes": len(hosts),
                "fence_token": 42,
                "coordination_epoch": "ep-gang",
                "nodes": [
                    {
                        "host": f"198.51.100.{idx + 1}",
                        "host_alias": alias,
                        "canonical_host_id": f"198.51.100.{idx + 1}:22",
                        "node_rank": idx,
                        "nproc_per_node": cards_per_node,
                        "lease_id": f"member-{alias}",
                        "coordination_epoch": "ep-gang",
                        "fence_token": 42 + idx,
                        "allowed_phy_ids": list(range(cards_per_node)),
                        "ascend_rt_visible_devices": ",".join(str(i) for i in range(cards_per_node)),
                        "service_ports": [29600 + idx],
                    }
                    for idx, alias in enumerate(hosts)
                ],
            }

        def release(self, info: Any) -> None:
            lid = info.get("lease_id") if isinstance(info, dict) else getattr(info, "lease_id", None)
            self.events.append(f"release:{lid}")

        def release_gang(self, info: Any) -> None:
            lid = info.get("lease_id") if isinstance(info, dict) else getattr(info, "lease_id", None)
            self.events.append(f"release_gang:{lid}")

    def _make_remote_runner(hostnames_by_alias: dict[str, str]) -> tuple[Any, list[tuple[str, str, dict[str, Any]]]]:
        calls: list[tuple[str, str, dict[str, Any]]] = []

        def _runner(host: str, cmd: str, _cwd: str | None, _timeout_s: float) -> dict[str, Any]:
            src, payload = _decode_cmd(cmd)
            calls.append((host, cmd, payload))
            if "fabric_probe" in src:
                tier = str(payload.get("tier") or "")
                op = str(payload.get("collective") or "all_reduce")
                sizes = [int(s) for s in (payload.get("sizes_bytes") or (4096, 65536))]
                nrank = int(payload.get("node_rank") or 0)
                nnodes = int(payload.get("nodes") or 1)
                obs_host = hostnames_by_alias[host]
                if tier.startswith("inter_node"):
                    assert nnodes == 2
                    assert payload.get("rdzv_endpoint") == "192.0.2.19:29600"
                    assert f"NODE_RANK={nrank}" in cmd
                    assert "NNODES=2" in cmd
                    assert "MINDIE_GANG_LEASE_ID=gang-roce-1" in cmd
                    assert "--nnodes=" in src and "--rdzv_endpoint=" in src
                    rk = nrank
                    return {
                        "ok": True,
                        "exit_code": 0,
                        "stdout": json.dumps({
                            "status": "ok", "rc": 0, "nnodes": 2, "node_rank": nrank,
                            "world_size": 2, "ranks_per_node": 1, "hostname": obs_host,
                            "rank_hosts": {str(rk): obs_host}, "rank_groups": [2],
                            "samples": [
                                {
                                    "schema": "mindie-fabric-probe-sample/3", "tier": tier, "op": op,
                                    "bytes": sz, "latency_us": 28.0 + sz / 1.0e5,
                                    "device_completion_us": 28.0 + sz / 1.0e5, "rank": rk,
                                    "world_size": 2, "group_size": 2, "group_ranks": [0, 1],
                                    "protocol": "RoCE", "regime": "isolated", "timing_mode": "eager", "timer_source": "device_event",
                                    "repeat_index": 0, "run_id": "roce-shared",
                                    "validated": True, "qualified": True, "hostname": obs_host,
                                    "multi_node_rendezvous": True, "realized_host_id": obs_host,
                                }
                                for sz in sizes
                            ],
                        }),
                        "stderr": "",
                    }
                return {
                    "ok": True,
                    "exit_code": 0,
                    "stdout": json.dumps({
                        "status": "ok", "rc": 0, "nnodes": 1, "node_rank": 0,
                        "hostname": obs_host, "rank_hosts": {"0": obs_host, "1": obs_host},
                        "rank_groups": [2],
                        "samples": [
                            {
                                "schema": "mindie-fabric-probe-sample/3", "tier": tier, "op": op,
                                "bytes": sz, "latency_us": 10.0 + sz / 1.0e5,
                                "device_completion_us": 10.0 + sz / 1.0e5, "rank": rk,
                                "world_size": 2, "group_size": 2, "group_ranks": [0, 1],
                                "protocol": "HCCS", "regime": "isolated", "timing_mode": "eager", "timer_source": "device_event",
                                "repeat_index": 0, "run_id": "intra-0",
                                "validated": True, "qualified": True,
                            }
                            for sz in sizes for rk in (0, 1)
                        ],
                    }),
                    "stderr": "",
                }
            return {"ok": True, "exit_code": 0, "stdout": "{}", "stderr": ""}

        return _runner, calls

    fake_base = _make_fake_stage_runner(sku="Ascend910B4", soc_arch="A2")

    _s1_s2_only = dict.fromkeys(("env_abi", "l0_curves"), fake_base)

    # 2a. Distinct physical hostnames ("phys-a", "phys-b") -> SUCCEEDED with verified physical_verification=True.
    mgr_ok = _FakeGangLeaseMgr()
    runner_ok, calls_ok = _make_remote_runner({"node0": "phys-a", "node1": "phys-b"})
    out_ok = tmp_path / "roce_ok_out"
    res_ok = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="node0",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        multi_node_hosts=("node0", "node1"),
        ranks=(2,),
        out_dir=out_ok,
        options=WorkflowRunOptions(state_dir=tmp_path / "s_roce_ok", campaign_id="camp_roce_ok"),
        stage_runner=_s1_s2_only,
        remote_runner=runner_ok,
        lease_manager=mgr_ok,
    )
    assert res_ok.state is CampaignState.SUCCEEDED
    assert any(ev.startswith("acquire_gang:node0,node1:") for ev in mgr_ok.events)
    assert "release_gang:gang-roce-1" in mgr_ok.events
    inter_hosts_called = {h for h, _c, p in calls_ok if str(p.get("tier") or "").startswith("inter_node")}
    assert inter_hosts_called == {"node0", "node1"}
    profile_ok = json.loads((out_ok / "curves" / "hccl_profile.json").read_text(encoding="utf-8"))
    assert profile_ok["physical_verification"] is True
    assert profile_ok["topology_verified"] is True

    # 2b. Collapsed single physical host (both aliases report "same-phys") -> HARD-REJECTED as INTER_NODE_UNVERIFIED!
    mgr_bad = _FakeGangLeaseMgr()
    runner_bad, _ = _make_remote_runner({"node0": "same-phys", "node1": "same-phys"})
    res_bad = calibrate_stack.run_calibrate_stack(
        framework="vllm-ascend@0.8.1",
        cann="9.2.0",
        sku="Ascend910B4",
        host="node0",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        multi_node_hosts=("node0", "node1"),
        ranks=(2,),
        out_dir=tmp_path / "roce_bad_out",
        options=WorkflowRunOptions(state_dir=tmp_path / "s_roce_bad", campaign_id="camp_roce_bad"),
        stage_runner=_s1_s2_only,
        remote_runner=runner_bad,
        lease_manager=mgr_bad,
    )
    assert res_bad.counts["failed_terminal"] >= 1
    insp_bad = CampaignKernel(state_dir=tmp_path / "s_roce_bad").inspect("camp_roce_bad")
    assert insp_bad["campaign"]["workflow_type"] == WorkflowType.CALIBRATE_STACK.value
    inter_u = next(u for u in insp_bad["units"] if "inter_node" in u["unit_id"])
    assert inter_u["attempts"][-1]["error_code"] == "INTER_NODE_UNVERIFIED"
    assert json.loads(inter_u["result_summary_json"])["physical_verification"] is False
    assert "release_gang:gang-roce-1" in mgr_bad.events





@pytest.mark.tier1
@pytest.mark.parametrize("status", [None, "okk", "hardware_lost"])
def test_l0_qualification_requires_successful_observation(tmp_path: Path, status: str | None) -> None:
    runner = _make_fake_stage_runner(sku="Ascend910B4", soc_arch="A2")

    def observe(ctx: UnitContext) -> dict[str, Any]:
        observation = runner(ctx)
        for row in observation["observations"]:
            if status is None:
                del row["status"]
            else:
                row["status"] = status
        return observation

    state_dir = tmp_path / "state"
    summary = calibrate_stack.run_calibrate_stack(
        sku="Ascend910B4", cann="9.2.0", ops=("matmul",), dtypes=("bf16",), host="local",
        stage_runner={"env_abi": runner, "l0_curves": observe, "hccl_fabric": runner},
        options=WorkflowRunOptions(state_dir=state_dir), out_dir=tmp_path / "bundle",
    )
    units = CampaignKernel(state_dir).inspect(summary.campaign_id)["units"]
    l0 = next(unit for unit in units if unit["stage_id"] == "l0_curves")
    assert l0["last_error_code"] == "L0_ZERO_QUALIFIED_CASES"
    assert all(artifact["kind"] != "l0_curve" for artifact in l0["artifacts"])


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("qualified", None, "CALIBRATION_ARTIFACT_QUALIFICATION_INVALID"),
        ("qualified", "true", "CALIBRATION_ARTIFACT_QUALIFICATION_INVALID"),
        ("acquisition_status", "failed", "CALIBRATION_ARTIFACT_QUALIFICATION_INVALID"),
        ("privacy_verified", None, "CALIBRATION_BUNDLE_PRIVACY_UNVERIFIED"),
        ("privacy_verified", "true", "CALIBRATION_BUNDLE_PRIVACY_UNVERIFIED"),
    ],
)
def test_valid_bundle_seal_does_not_replace_evidence_attestations(
    tmp_path: Path, field: str, value: Any, code: str,
) -> None:
    manifest_dir = tmp_path / "bundle"
    summary = calibrate_stack.run_calibrate_stack(
        sku="Ascend910B4", cann="9.2.0", ops=("matmul",), dtypes=("bf16",), host="local",
        stage_runner=_make_fake_stage_runner(sku="Ascend910B4", soc_arch="A2"),
        options=WorkflowRunOptions(state_dir=tmp_path / "state"), out_dir=manifest_dir,
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert calibrate_stack.load_calibration_bundle(manifest_dir).privacy_verified is True
    path = manifest_dir / "calibration_bundle.v1.json"
    doc = json.loads(path.read_bytes())
    evidence = doc if field == "privacy_verified" else doc["artifacts"][0]
    if value is None:
        del evidence[field]
    else:
        evidence[field] = value
    doc["bundle_sha256"] = canonical_bundle_sha256(doc)
    # Write the test revision beside its sealed members without the previous sibling seal.
    (manifest_dir / "manifest.json").unlink()
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert calibrate_stack.verify_workflow_calibration_bundle(path).bundle_sha256 == doc["bundle_sha256"]
    with pytest.raises(calibrate_stack.CalibrationBundleIntegrityError) as invalid:
        calibrate_stack.load_calibration_bundle(path)
    assert invalid.value.error_code == code


@pytest.mark.tier1
@pytest.mark.parametrize("override", [None, UnitExecutionResult(state=UnitState.SUCCEEDED)])
def test_stage_runner_requires_evidence_and_cannot_dispatch_default(tmp_path: Path, override: Any) -> None:
    calls = []

    def acquire(ctx: UnitContext) -> Any:
        calls.append(ctx.unit_spec.stage_id)
        return override

    state_dir = tmp_path / "state"
    summary = calibrate_stack.run_calibrate_stack(
        sku="Ascend910B4", host="remote.example", profile="quick", ops=("matmul",), dtypes=("bf16",),
        stage_runner={"env_abi": acquire}, options=WorkflowRunOptions(state_dir=state_dir),
    )
    assert calls == ["env_abi"]
    inspected = CampaignKernel(state_dir).inspect(summary.campaign_id)
    assert inspected["units"][0]["last_error_code"] == "INVALID_CALIBRATION_STAGE_EVIDENCE"
    assert summary.counts["succeeded"] == 0
