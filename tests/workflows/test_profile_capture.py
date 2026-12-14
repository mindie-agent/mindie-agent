# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRUE-RED -> GREEN tests for Workflow 1: resumable `profile-capture` campaign."""

from __future__ import annotations

import ast
import http.server
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.coord.api import LeaseReceipt, LeaseRequest, MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.core.io import atomic_write_bytes, atomic_write_text
from mindie_agent.core.outcome import ExitCode, TimeoutBudgetError
from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction
from mindie_agent.core.task_target import TASK_TARGET_ENV
from mindie_agent.remote.api import JobLifecycleState
from mindie_agent.remote.ssh_pool import get_rpc_pool
from mindie_agent.remote.target import machines_json_path
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CampaignState,
    FailureClass,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
)
from mindie_agent.workflows.kernel import CampaignKernel
from mindie_agent.workflows.profile_capture import (
    PROFILE_CAPTURE_SPEC_SCHEMA,
    STAGE_CAPTURE,
    STAGE_COLLECT,
    WORKFLOW_TYPE,
    _host_queue_target,
    build_profile_capture_campaign_spec,
    make_profile_capture_executor,
    parse_profile_capture_spec,
    resume_profile_capture,
    run_profile_capture,
)

if os.name == "posix":
    from remote.test_remote_ops import isolated_env as isolated_env
    from remote.test_remote_ops import loopback_ssh as loopback_ssh

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_CAPTURE_SRC = REPO_ROOT / "mindie_agent" / "workflows" / "profile_capture.py"
FIXTURE_SFA_CSV = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service" / "kernel_details.csv"


class _LoopbackHttpStub:
    """Real loopback HTTP server for online_http workflow tests."""

    def __init__(self, *, stop_hang_s: float = 0.0, start_status: int = 200, stop_status: int = 200) -> None:
        self.stop_hang_s = stop_hang_s
        self.start_status = start_status
        self.stop_status = stop_status
        self.calls: list[str] = []
        self.bodies: list[bytes] = []
        self._lock = threading.Lock()
        self._release = threading.Event()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                request_body = self.rfile.read(length) if length > 0 else b""
                with parent._lock:
                    parent.calls.append(self.path)
                    parent.bodies.append(request_body)
                if self.path.endswith("/stop_profile") and parent.stop_hang_s > 0:
                    parent._release.wait(timeout=parent.stop_hang_s)
                status = parent.start_status if self.path.endswith("/start_profile") else parent.stop_status
                body = json.dumps({"ok": 200 <= status < 300, "path": self.path}).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackHttpStub:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._release.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.mark.tier0
def test_profile_capture_exports_iso03_isolation_and_spec_parsing(tmp_path: Path) -> None:
    """Verify locked exports, ISO-03 isolation (zero mindie_profiler/torch imports), and YAML/JSON/override parsing."""
    assert WORKFLOW_TYPE is WorkflowType.PROFILE_CAPTURE
    assert PROFILE_CAPTURE_SPEC_SCHEMA == "mindie-profile-capture-spec/1"

    # ISO-03 / ISO-04 / ISO-05 static AST audit on profile_capture.py.
    tree = ast.parse(PROFILE_CAPTURE_SRC.read_text(encoding="utf-8"), filename=str(PROFILE_CAPTURE_SRC))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for forbidden in ("mindie_profiler", "mindie_sim", "torch", "torch_npu", "subprocess"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in imported), (
            f"Forbidden import {forbidden!r} in workflows/profile_capture.py"
        )
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules

    # Parse YAML spec + CLI overrides
    yaml_spec = tmp_path / "sweep.yaml"
    atomic_write_text(
        yaml_spec,
        yaml.safe_dump(
            {
                "schema": "mindie-profile-capture-spec/1",
                "campaign_name": "qwen3_a3_decode",
                "target": {"host": "atlas-a3-node01", "cards": 8},
                "capture": {
                    "mode": "offline_msprof",
                    "workload_command_template": ["python3", "bench.py", "--batch", "{batch_size}"],
                },
                "matrix": {
                    "mode": "cartesian",
                    "batch_size": [16, 4],
                    "prompt_len": [1024, 4096],
                    "decode_len": [128],
                    "tp": [8],
                    "ep": [1],
                },
                "analysis": {"enabled": True, "top_n": 10},
                "guards": {"thermal_check": True, "max_temp_c": 85},
            }
        ),
    )
    parsed = parse_profile_capture_spec(
        yaml_spec,
        mode="cann9_mspti_fast",
        host="atlas-950-node01",
        output_dir=str(tmp_path / "out"),
        analyze=False,
        thermal_guard=False,
        lease_required=True,
    )
    assert parsed["schema"] == PROFILE_CAPTURE_SPEC_SCHEMA
    assert parsed["mode"] == "cann9_mspti_fast"
    assert parsed["host"] == "atlas-950-node01"
    assert parsed["analyze"] is False
    assert parsed["thermal_guard"] is False
    assert parsed["lease_required"] is True
    assert len(parsed["matrix_cells"]) == 4
    # Sorted ascending for monotone OOM dominance pruning: (batch=4, seq=1152) before (batch=16, seq=4224)
    assert parsed["matrix_cells"][0]["batch_size"] == 4
    assert parsed["matrix_cells"][0]["seq_len"] == 1152
    assert parsed["matrix_cells"][-1]["batch_size"] == 16
    assert parsed["matrix_cells"][-1]["seq_len"] == 4224
    # Idempotent round-trip (required for resume_profile_capture spec persistence)
    assert parse_profile_capture_spec(parsed) == parsed

    # Invalid mode / schema / timeout budget rejected fail-fast
    with pytest.raises(ValueError, match="mode"):
        parse_profile_capture_spec({"mode": "invalid_mode"})
    with pytest.raises(ValueError, match="schema"):
        parse_profile_capture_spec({"schema": "wrong/99", "mode": "msprof"})
    with pytest.raises(TimeoutBudgetError):
        parse_profile_capture_spec(
            {
                "mode": "msprof",
                "timeouts": {"warmup_s": 100, "capture_s": 100, "export_s": 100, "cleanup_grace_s": 10, "outer_timeout_s": 50},
            }
        )


@pytest.mark.tier0
def test_profile_capture_inherits_task_target_and_preserves_explicit_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = {"command": ["python3", "bench.py"], "target": {"cards": 2}}
    assert parse_profile_capture_spec(raw)["host"] == "local"
    monkeypatch.setenv(TASK_TARGET_ENV, "node/worker")
    campaign = build_profile_capture_campaign_spec(raw)
    assert {unit.target_host for unit in campaign.units} == {"node/worker"}
    parsed = campaign.metadata["profile_capture_spec"]
    assert parsed["lease_required"] and parsed["analysis"]["in_place_remote"]
    assert parsed["cards"] == 2
    for implicit in ("auto", "default"):
        assert parse_profile_capture_spec(raw, target=implicit)["host"] == "node/worker"
    for explicit in ("other", "tester@host.example:2201/worker"):
        assert parse_profile_capture_spec(raw, host=explicit)["host"] == explicit
    monkeypatch.setenv(TASK_TARGET_ENV, "other")
    assert parse_profile_capture_spec(parsed) == parsed
    with pytest.raises(InputPayloadError) as exc:
        parse_profile_capture_spec(raw, host="local")
    assert exc.value.error_code == "TASK_TARGET_LOCAL_FORBIDDEN"


@pytest.mark.tier1
def test_profile_capture_host_queue_uses_registered_container_binding() -> None:
    from mindie_agent.coord.host_queue_client import HostQueueClient

    machines = machines_json_path()
    upsert_machine(MachineRecord(alias="node", ssh_host="capture.example", ssh_user="tester"), path=machines)
    doc = json.loads(machines.read_text(encoding="utf-8"))
    doc["machines"]["node"]["containers"] = {"worker": {"mode": "docker_exec", "name": "capture-box"}}
    atomic_write_text(machines, json.dumps(doc))
    alias, container = _host_queue_target("node/worker")
    assert (alias, container) == ("node", "capture-box")
    assert HostQueueClient().resolve_machine(alias).ssh_host == "capture.example"
    assert _host_queue_target("node/other") == ("node", "other")
    assert _host_queue_target("tester@host.example:2201/worker") == ("tester@host.example:2201/worker", None)


@pytest.mark.tier0
def test_build_campaign_spec_5_stage_dag_oom_keys_and_dry_run_zero_writes(tmp_path: Path) -> None:
    """Verify exact 5-stage DAG, oom_dominance_key tuple format, and zero-write --dry-run."""
    spec = build_profile_capture_campaign_spec(
        {
            "mode": "msprof",
            "host": "local",
            "command": ["python3", "bench.py"],
            "shapes": [
                {"batch": 16, "seq": 4096, "tp": 8},
                {"batch": 4, "seq": 1024, "tp": 8},
                {"batch": 8, "seq": 2048, "tp": 8},
            ],
            "output_dir": str(tmp_path / "out"),
            "lease_required": False,
        }
    )
    assert spec.workflow_type is WorkflowType.PROFILE_CAPTURE
    stage_ids = tuple(s.stage_id for s in spec.resolved_stages())
    assert stage_ids == (
        "S0_PREFLIGHT_ENV",
        "S1_PREPARE_AND_LEASE",
        "S2_CAPTURE_MATRIX",
        "S3_COLLECT_EVIDENCE",
        "S4_ANALYZE_AND_SUMMARIZE",
    )

    s2_units = [u for u in spec.units if u.stage_id == "S2_CAPTURE_MATRIX"]
    assert len(s2_units) == 3
    keys = [u.oom_dominance_key for u in s2_units]
    assert all(k is not None and len(k) == 3 for k in keys)
    # Ascending order by (batch, seq) inside same topology
    assert [(k[1], k[2]) for k in keys if k is not None] == [(4, 1024), (8, 2048), (16, 4096)]
    assert len({k[0] for k in keys if k is not None}) == 1

    # Dry-run creates zero files on disk
    state_dir = tmp_path / "dry_campaigns"
    summary = run_profile_capture(
        {
            "mode": "msprof",
            "host": "local",
            "command": ["python3", "bench.py"],
            "concurrency_grid": [1, 8, 16],
            "output_dir": str(tmp_path / "dry_out"),
            "lease_required": False,
        },
        options=WorkflowRunOptions(state_dir=state_dir, dry_run=True),
    )
    assert summary.dry_run is True
    assert summary.exit_code is ExitCode.OK
    assert not state_dir.exists()


@pytest.mark.tier1
@pytest.mark.parametrize(
    "mode",
    ["msprof", "framework_torch_npu", "cann9_mspti_fast", "cann9_aclprof_deep", "online_http"],
)
def test_all_5_capture_modes_happy_path_and_zero_raw_pull_rollup(
    mode: str,
    tmp_path: Path,
) -> None:
    """Verify every one of the 5 capture modes executes S0..S4 cleanly and emits < 64 KiB anomaly rollup."""
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / f"out_{mode}"

    def _capture_runner(
        ctx: UnitContext,
        cell: dict[str, Any],
        command_plan: dict[str, Any],
    ) -> dict[str, Any]:
        assert command_plan["mode"] == mode
        argv = command_plan["argv"]
        if mode == "msprof":
            assert argv[0] == "msprof"
            assert "--application=python3 bench.py --batch 8" in argv
            assert command_plan["export_argv"][:2] == ["msprof", "--export=on"]
        elif mode == "framework_torch_npu":
            assert argv == ["python3", "bench.py", "--batch", "8"]
            assert command_plan["env"]["MINDIE_PROFILE_START_STEP"] == "2"
            assert command_plan["env"]["MINDIE_PROFILE_END_STEP"] == "5"
        elif mode == "online_http":
            assert command_plan["transport"] == "http"
            assert command_plan["endpoint"] == "http://127.0.0.1:18000"
            assert argv[3:6] == ["capture", "http", "start"]
            assert command_plan["stop_argv"][3:6] == ["capture", "http", "stop"]
        else:
            expected_gear = "fast" if mode == "cann9_mspti_fast" else "deep"
            assert argv[3:6] == ["capture", "--gear", expected_gear]
            assert argv[-5:] == ["--", "python3", "bench.py", "--batch", "8"]
        trace_dir = ctx.work_dir / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            trace_dir / "kernel_details.csv",
            FIXTURE_SFA_CSV.read_text(encoding="utf-8"),
        )
        return {
            "status": "succeeded",
            "trace_dir": str(trace_dir),
            "exit_code": 0,
            "thermal_valid": True,
            "temp_c": 62.0,
            "clock_drift_pct": 0.4,
        }

    spec_dict: dict[str, Any] = {
        "mode": mode,
        "host": "local",
        "output_dir": str(out_dir),
        "shapes": [{"batch": 8, "seq": 1024}],
        "analyze": True,
        "analysis": {"auto_step": False, "full_range": True},
        "thermal_guard": True,
        "lease_required": False,
    }
    if mode == "online_http":
        spec_dict["endpoint"] = "http://127.0.0.1:18000"
    else:
        spec_dict["command"] = ["python3", "bench.py", "--batch", "{batch_size}"]

    summary = run_profile_capture(
        spec_dict,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id=f"camp_{mode}"),
        capture_runner=_capture_runner,
    )
    assert summary.state is CampaignState.SUCCEEDED
    assert summary.exit_code is ExitCode.OK
    assert len(json.dumps(summary.to_dict(), separators=(",", ":")).encode("utf-8")) < SUMMARY_MAX_BYTES

    rollup_arts = [a for a in summary.artifacts if a.kind == "anomaly_rollup"]
    assert len(rollup_arts) == 1
    rollup_path = Path(rollup_arts[0].path)
    assert rollup_path.is_file()
    assert rollup_path.stat().st_size < SUMMARY_MAX_BYTES
    rollup = json.loads(rollup_path.read_text(encoding="utf-8"))
    assert rollup["zero_raw_pull"] is True
    assert len(rollup["scaling_table"]) == 1
    row = rollup["scaling_table"][0]
    assert row["analysis_ok"] is True, row
    assert row["top_kernel"] == "KvQuantSparseFlashAttention"
    assert row["step_ms"] == pytest.approx(374.7802)
    assert row["bubble_pct"] == pytest.approx(99.352)
    assert any(flag["code"] == "high_host_bubble" for flag in rollup["anomalies"])


@pytest.mark.tier1
def test_multi_shape_oom_dominance_pruning_preserves_other_topos_and_analyzes_succeeded(
    tmp_path: Path,
) -> None:
    """OOM at (tp=4, batch=8, seq=2048) prunes dominated cells, keeps smaller/other-topo cells, and runs S3+S4."""
    state_dir = tmp_path / "campaigns"
    executed_cells: list[tuple[int, int, int]] = []

    def _capture_runner(
        ctx: UnitContext,
        cell: dict[str, Any],
        command_plan: dict[str, Any],
    ) -> dict[str, Any]:
        key = (int(cell["tp"]), int(cell["batch_size"]), int(cell["seq_len"]))
        executed_cells.append(key)
        if key == (4, 8, 2048):
            return {
                "status": "failed",
                "exit_code": 1,
                "stderr": "RuntimeError: ACL_ERROR_RT_MEMORY_ALLOCATION: NPU out of memory allocating 4.2 GiB",
            }
        trace_dir = ctx.work_dir / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(trace_dir / "kernel_details.csv", "Name,Duration(us)\nMatmulV3,100\n")
        return {"status": "succeeded", "trace_dir": str(trace_dir), "exit_code": 0}

    def _analyze_runner(
        ctx: UnitContext,
        evidence: dict[str, Any],
        parsed_spec: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "schema": "mindie-profile-analysis-rollup/1",
            "ok": True,
            "zero_raw_pull": True,
            "decomposition": {"step_ms": 12.0, "bubble_pct": 5.0, "hccl_pct": 8.0, "aicpu_pct": 0.0},
            "anomalies": [],
            "top_kernels": [{"name": "MatmulV3", "total_ms": 8.0}],
        }

    spec_dict = {
        "mode": "msprof",
        "host": "local",
        "command": ["python3", "bench.py"],
        "output_dir": str(tmp_path / "oom_out"),
        "lease_required": False,
        "max_failures": 3,
        "shapes": [
            {"tp": 4, "batch": 4, "seq": 1024},    # runs & succeeds
            {"tp": 4, "batch": 8, "seq": 2048},    # OOMs -> TERMINAL_OOM
            {"tp": 4, "batch": 16, "seq": 2048},   # DOMINATED -> auto-pruned (0 runs!)
            {"tp": 4, "batch": 16, "seq": 4096},   # DOMINATED -> auto-pruned (0 runs!)
            {"tp": 4, "batch": 32, "seq": 1024},   # NOT dominated (seq 1024 < 2048) -> runs & succeeds
            {"tp": 8, "batch": 16, "seq": 4096},   # Different topology (tp=8) -> runs & succeeds
        ],
    }

    kernel = CampaignKernel(state_dir=state_dir)
    summary = run_profile_capture(
        spec_dict,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_oom_prune"),
        kernel=kernel,
        capture_runner=_capture_runner,
        analyze_runner=_analyze_runner,
    )

    assert (4, 16, 2048) not in executed_cells
    assert (4, 16, 4096) not in executed_cells
    assert (4, 4, 1024) in executed_cells
    assert (4, 8, 2048) in executed_cells
    assert (4, 32, 1024) in executed_cells
    assert (8, 16, 4096) in executed_cells

    inspected = kernel.inspect("camp_oom_prune")
    assert inspected is not None
    by_uid = {u["unit_id"]: u for u in inspected["units"]}
    oom_units = [u for u in inspected["units"] if u["last_error_class"] == FailureClass.TERMINAL_OOM.value]
    pruned_units = [u for u in inspected["units"] if u["skip_reason"] == "oom_dominated"]
    assert len(oom_units) == 1
    assert len(pruned_units) == 2

    # S3 & S4 still succeeded and produced <64 KiB rollup covering all 3 succeeded shapes
    assert by_uid["collect_evidence"]["state"] == UnitState.SUCCEEDED.value
    assert by_uid["analyze_and_summarize"]["state"] == UnitState.SUCCEEDED.value
    assert summary.state is CampaignState.FAILED
    assert summary.exit_code is ExitCode.DOMAIN_GATE_4
    rollup_arts = [a for a in summary.artifacts if a.kind == "anomaly_rollup"]
    assert len(rollup_arts) == 1
    rollup = json.loads(Path(rollup_arts[0].path).read_text(encoding="utf-8"))
    assert rollup["succeeded_cells"] == 3


@pytest.mark.tier0
@pytest.mark.parametrize(("key", "value"), [("max_iterations", 0), ("delay_iterations", -1),
                                             ("max_iterations", True), ("delay_iterations", 2.5)])
def test_invalid_iteration_limits_rejected_before_online_capture(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        parse_profile_capture_spec({"mode": "online_http", "host": "local", "endpoint": "http://localhost",
                                    "shapes": [{"batch": 8, "seq": 1024}], "online_http": {key: value}})


@pytest.mark.tier1
def test_online_http_post_dispatch_timeout_unknown_external_and_reconcile(tmp_path: Path) -> None:
    """Real loopback HTTP timeout on /stop_profile -> UNKNOWN_EXTERNAL (exit 11), zero blind retries, resumes after reconcile."""
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "http_trace_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        out_dir / "kernel_details.csv",
        FIXTURE_SFA_CSV.read_text(encoding="utf-8"),
    )

    def _analyze_stub(ctx: UnitContext, evidence: dict[str, Any], parsed_spec: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": "mindie-profile-analysis-rollup/1",
            "ok": True,
            "zero_raw_pull": True,
            "decomposition": {"step_ms": 10.0, "bubble_pct": 4.0, "hccl_pct": 5.0, "aicpu_pct": 0.0},
            "anomalies": [],
            "top_kernels": [],
        }

    with _LoopbackHttpStub(stop_hang_s=2.0) as srv:
        kernel = CampaignKernel(state_dir=state_dir)
        spec_dict = {
            "mode": "online_http",
            "host": "local",
            "endpoint": srv.base_url,
            "online_http": {"delay_iterations": 2, "max_iterations": 12},
            "output_dir": str(out_dir),
            "lease_required": False,
            "shapes": [{"batch": 8, "seq": 1024}],
            "timeouts": {
                "prep_s": 1.0,
                "warmup_s": 1.0,
                "capture_s": 1.0,
                "export_s": 0.15,
                "analyze_s": 1.0,
                "cleanup_grace_s": 5.0,
                "outer_timeout_s": 15.0,
            },
        }
        summary = run_profile_capture(
            spec_dict,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_http_unk"),
            kernel=kernel,
            analyze_runner=_analyze_stub,
        )
        assert summary.state is CampaignState.NEEDS_RECONCILE
        assert summary.exit_code is ExitCode.UNCERTAIN
        assert summary.unknown_unit_ids == ("capture_000",)
        assert srv.calls.count("/stop_profile") == 1
        assert json.loads(srv.bodies[0]) == {"delay_iterations": 2, "max_iterations": 12}
        assert srv.bodies[1] == b""

        # Blind resume MUST NOT re-send /stop_profile!
        blocked = resume_profile_capture(
            "camp_http_unk",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
            analyze_runner=_analyze_stub,
        )
        assert blocked.state is CampaignState.NEEDS_RECONCILE
        assert blocked.exit_code is ExitCode.UNCERTAIN
        assert srv.calls.count("/stop_profile") == 1

        # Reconcile explicitly with operator evidence, then resume completes S3 + S4.
        rec = kernel.reconcile(
            "camp_http_unk",
            "capture_000",
            UnitState.SUCCEEDED,
            "verified trace files exported in output_dir",
        )
        assert rec.resolved_state is UnitState.SUCCEEDED

        resumed = resume_profile_capture(
            "camp_http_unk",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
            analyze_runner=_analyze_stub,
        )
        assert resumed.state is CampaignState.SUCCEEDED
        assert resumed.exit_code is ExitCode.OK
        assert srv.calls.count("/stop_profile") == 1


@pytest.mark.tier1
def test_cann9_strict_steady_state_thermal_guard_and_corrupt_db_quarantine(tmp_path: Path) -> None:
    """Verify transient_contaminated, thermal throttling (Never-Overwrite-Qualified), and corrupt DB quarantine."""
    state_dir = tmp_path / "campaigns"
    attempts: list[int] = []

    def _flaky_capture(
        ctx: UnitContext,
        cell: dict[str, Any],
        command_plan: dict[str, Any],
    ) -> dict[str, Any]:
        attempts.append(ctx.attempt_no)
        if ctx.attempt_no == 1:
            return {"status": "completed", "transient_contaminated": True, "notes": []}
        if ctx.attempt_no == 2:
            return {"status": "completed", "temp_c": 91.0, "clock_drift_pct": 8.5, "thermal_valid": False}
        trace_dir = ctx.work_dir / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        # Write a corrupt 0-byte .db alongside a valid csv to verify quarantine in S3
        atomic_write_bytes(trace_dir / "msprof_corrupt.db", b"")
        atomic_write_text(trace_dir / "kernel_details.csv", "Name,Duration(us)\nMatmulV3,50\n")
        return {"status": "completed", "trace_dir": str(trace_dir), "temp_c": 65.0, "clock_drift_pct": 0.5}

    kernel = CampaignKernel(state_dir=state_dir)
    summary = run_profile_capture(
        {
            "mode": "cann9_mspti_fast",
            "host": "local",
            "command": ["python3", "serve.py"],
            "output_dir": str(tmp_path / "c9_out"),
            "lease_required": False,
            "thermal_guard": True,
            "max_retries": 3,
            "shapes": [{"batch": 4, "seq": 1024}],
        },
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_guards"),
        kernel=kernel,
        capture_runner=_flaky_capture,
        analyze_runner=lambda ctx, ev, sp: {
            "schema": "mindie-profile-analysis-rollup/1",
            "ok": True,
            "zero_raw_pull": True,
            "decomposition": {"step_ms": 8.0, "bubble_pct": 2.0, "hccl_pct": 1.0, "aicpu_pct": 0.0},
            "anomalies": [],
            "top_kernels": [],
        },
    )
    assert attempts == [1, 2, 3]
    assert summary.state is CampaignState.SUCCEEDED
    index_arts = [a for a in summary.artifacts if a.kind == "evidence_index"]
    assert len(index_arts) == 1
    ev_index = json.loads(Path(index_arts[0].path).read_text(encoding="utf-8"))
    assert ev_index["corrupt_db_count"] == 1
    assert any("msprof_corrupt.db" in (db.get("path") or "") for db in ev_index["cells"][0]["corrupt_databases"])


@pytest.mark.tier1
def test_resume_profile_capture_zero_duplicate_execution_after_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupt after cell #1 -> resume_profile_capture executes cell #1 zero extra times and completes sweep."""
    state_dir = tmp_path / "campaigns"
    exec_counts: dict[str, int] = {}
    cancel_evt = threading.Event()

    def _capture_runner(
        ctx: UnitContext,
        cell: dict[str, Any],
        command_plan: dict[str, Any],
    ) -> dict[str, Any]:
        uid = ctx.unit_spec.unit_id
        exec_counts[uid] = exec_counts.get(uid, 0) + 1
        trace_dir = ctx.work_dir / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(trace_dir / "kernel_details.csv", "Name,Duration(us)\nMatmulV3,40\n")
        return {"status": "succeeded", "trace_dir": str(trace_dir), "exit_code": 0}

    def _analyze_runner(ctx: UnitContext, ev: dict[str, Any], sp: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": "mindie-profile-analysis-rollup/1",
            "ok": True,
            "zero_raw_pull": True,
            "decomposition": {"step_ms": 5.0, "bubble_pct": 3.0, "hccl_pct": 2.0, "aicpu_pct": 0.0},
            "anomalies": [],
            "top_kernels": [],
        }

    spec_dict = {
        "mode": "msprof",
        "host": "local",
        "command": ["python3", "bench.py"],
        "output_dir": str(tmp_path / "res_out"),
        "lease_required": False,
        "shapes": [
            {"batch": 4, "seq": 1024},
            {"batch": 8, "seq": 2048},
            {"batch": 16, "seq": 4096},
        ],
    }

    kernel = CampaignKernel(state_dir=state_dir)
    campaign_spec = build_profile_capture_campaign_spec(spec_dict)
    executor = make_profile_capture_executor(
        spec_dict,
        capture_runner=_capture_runner,
        analyze_runner=_analyze_runner,
    )
    def cancel_after_first_completed_capture(ctx: UnitContext) -> UnitExecutionResult:
        result = executor(ctx)
        if ctx.unit_spec.unit_id == "capture_000":
            cancel_evt.set()
        return result

    first = kernel.run(
        campaign_spec,
        cancel_after_first_completed_capture,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_resume_01"),
        cancel_event=cancel_evt,
    )
    assert first.exit_code is ExitCode.CANCELLED
    assert exec_counts == {"capture_000": 1}

    # A saved local campaign cannot bypass a new task's remote-only placement.
    with monkeypatch.context() as bound:
        bound.setenv(TASK_TARGET_ENV, "node/worker")
        with pytest.raises(InputPayloadError) as exc:
            resume_profile_capture("camp_resume_01", kernel=kernel)
        assert exc.value.error_code == "TASK_TARGET_LOCAL_FORBIDDEN"

    # Resume using ONLY campaign_id (no spec passed!): capture_000 MUST NOT re-execute!
    second = resume_profile_capture(
        "camp_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir),
        kernel=kernel,
        capture_runner=_capture_runner,
        analyze_runner=_analyze_runner,
    )
    assert second.state is CampaignState.SUCCEEDED
    assert second.exit_code is ExitCode.OK
    assert exec_counts == {"capture_000": 1, "capture_001": 1, "capture_002": 1}

    # Second resume: 0 additional executions (full idempotency cache hit).
    third = resume_profile_capture(
        "camp_resume_01",
        options=WorkflowRunOptions(state_dir=state_dir),
        kernel=kernel,
        capture_runner=_capture_runner,
        analyze_runner=_analyze_runner,
    )
    assert third.state is CampaignState.SUCCEEDED
    assert exec_counts == {"capture_000": 1, "capture_001": 1, "capture_002": 1}

    # Verify SQLite persistence intact.
    inspected = kernel.inspect("camp_resume_01")
    assert inspected is not None
    capture_units = [unit for unit in inspected["units"] if unit["stage_id"] == "S2_CAPTURE_MATRIX"]
    assert len(capture_units) == 3
    assert all(unit["state"] == UnitState.SUCCEEDED.value for unit in capture_units)


@pytest.mark.tier1
def test_online_http_crash_inflight_requires_reconcile_never_dispatches_attempt2(tmp_path: Path) -> None:
    """P1-1: Crash leaving online_http capture RUNNING+in_flight MUST transition to UNKNOWN_EXTERNAL."""
    state_dir = tmp_path / "campaigns"
    out_dir = tmp_path / "http_crash_out"
    out_dir.mkdir()
    atomic_write_text(out_dir / "kernel_details.csv", "Name,Duration(us)\nMatmulV3,10\n")

    with _LoopbackHttpStub() as srv:
        kernel = CampaignKernel(state_dir=state_dir)
        spec_dict = {
            "mode": "online_http",
            "host": "local",
            "endpoint": srv.base_url,
            "output_dir": str(out_dir),
            "lease_required": False,
            "shapes": [{"batch": 4, "seq": 512}],
            "timeouts": {
                "prep_s": 1.0,
                "warmup_s": 1.0,
                "capture_s": 0.2,
                "export_s": 1.0,
                "analyze_s": 1.0,
                "cleanup_grace_s": 5.0,
                "outer_timeout_s": 10.0,
            },
        }
        # First run completes S0/S1/S2 cleanly, then simulate a hard crash leaving capture_000 in_flight.
        initial = run_profile_capture(
            spec_dict,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_http_crash"),
            kernel=kernel,
            analyze_runner=lambda ctx, ev, sp: {
                "schema": "mindie-profile-analysis-rollup/1",
                "ok": True,
                "zero_raw_pull": True,
                "decomposition": {"step_ms": 5.0, "bubble_pct": 1.0, "hccl_pct": 1.0, "aicpu_pct": 0.0},
                "anomalies": [],
                "top_kernels": [],
            },
        )
        assert initial.state is CampaignState.SUCCEEDED
        calls_before = list(srv.calls)

        db_path = state_dir / "camp_http_crash" / "campaign.sqlite3"
        conn = open_database(db_path, policy=SqlitePolicy(create=False))
        assert conn is not None
        try:
            with transaction(conn, mode="IMMEDIATE"):
                conn.execute(
                    "UPDATE work_units SET state = 'RUNNING', reconcile_hint_json = ? WHERE unit_id = 'capture_000'",
                    (json.dumps({"endpoint": srv.base_url, "mode": "online_http"}),),
                )
                conn.execute(
                    "UPDATE attempts SET state = 'RUNNING', submission_state = 'in_flight', "
                    "effect_state = 'unknown', controller_pid = 9999999, finished_at_utc = NULL "
                    "WHERE unit_id = 'capture_000'"
                )
                conn.execute(
                    "UPDATE work_units SET state = 'PENDING' "
                    "WHERE unit_id IN ('collect_evidence', 'analyze_and_summarize')"
                )
                conn.execute("UPDATE campaigns SET state = 'RUNNING' WHERE campaign_id = 'camp_http_crash'")
        finally:
            conn.close()

        # Resume MUST transition capture_000 to UNKNOWN_EXTERNAL without dispatching attempt 2!
        recovered = resume_profile_capture(
            "camp_http_crash",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
        )
        assert recovered.state is CampaignState.NEEDS_RECONCILE
        assert recovered.exit_code is ExitCode.UNCERTAIN
        assert recovered.unknown_unit_ids == ("capture_000",)
        assert srv.calls == calls_before

        # Reconcile explicitly -> resume finishes S3+S4 cleanly with zero duplicate HTTP calls.
        kernel.reconcile("camp_http_crash", "capture_000", UnitState.SUCCEEDED, "verified server exported trace")
        finished = resume_profile_capture(
            "camp_http_crash",
            options=WorkflowRunOptions(state_dir=state_dir),
            kernel=kernel,
            analyze_runner=lambda ctx, ev, sp: {
                "schema": "mindie-profile-analysis-rollup/1",
                "ok": True,
                "zero_raw_pull": True,
                "decomposition": {"step_ms": 5.0, "bubble_pct": 1.0, "hccl_pct": 1.0, "aicpu_pct": 0.0},
                "anomalies": [],
                "top_kernels": [],
            },
        )
        assert finished.state is CampaignState.SUCCEEDED
        assert srv.calls == calls_before


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Loopback SSH and subreaper require POSIX")
@pytest.mark.usefixtures("loopback_ssh")
def test_named_host_lease_lifecycle_no_local_fallback_and_cancel_token(tmp_path: Path) -> None:
    """Exercise fenced leases and capture through the real remote job boundary."""
    import time

    from mindie_agent.remote.subreaper_daemon import uds_call

    from coord.test_t1p_lease_hardening import _make_local_hq

    host = "capture-host"
    state_dir = tmp_path / "campaigns"
    kernel = CampaignKernel(state_dir=state_dir)
    machines = machines_json_path()
    upsert_machine(MachineRecord(alias=host, ssh_host="capture.example", ssh_user="tester"), path=machines)
    client = _make_local_hq(tmp_path, machines, tmp_path / "data", tmp_path / "queue")
    pool = get_rpc_pool()
    daemon_socket = Path(os.environ["MINDIE_SUBREAPER_RUN_DIR"]) / "daemon.sock"

    class _NullLeaseMgr:
        def acquire(self, *, host: str, cards: int, ttl_s: float) -> dict[str, Any]:
            return {"lease_id": None}

    base = {
        "mode": "framework_torch_npu",
        "host": host,
        "command": [sys.executable, "-c", "raise SystemExit(8)"],
        "output_dir": str(tmp_path / "remote_out"),
        "lease_required": True,
        "lease_ttl_s": 15.0,
        "analyze": False,
        "max_retries": 0,
        "shapes": [{"batch": 1, "seq": 128}],
    }
    null_res = run_profile_capture(
        base,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_null_lease"),
        kernel=kernel,
        lease_manager=_NullLeaseMgr(),
    )
    assert null_res.state is CampaignState.FAILED
    prepare = kernel.inspect("camp_null_lease", unit_id="prepare_and_lease")["units"][0]
    assert prepare["attempts"][-1]["error_code"] == "HOST_LEASE_ACQUIRE_FAILED"

    class _TrackingLeaseMgr:
        heartbeat_interval_s = 0.05

        def __init__(self, renewal_marker: Path) -> None:
            self.renewal_marker = renewal_marker
            self.receipt: LeaseReceipt

        def acquire(self, *, host: str, cards: int, ttl_s: float) -> LeaseReceipt:
            self.receipt = client.submit_acquire(LeaseRequest(
                host_alias=host, owner="capture-test", requested_count=cards, heartbeat_ttl_s=ttl_s,
            ))
            return self.receipt

        def renew(self, *, host: str, lease_id: str, fence_token: int, coordination_epoch: str) -> None:
            renewed = client.heartbeat(
                host=host, lease_id=lease_id, fence_token=fence_token, coordination_epoch=coordination_epoch,
            )
            atomic_write_text(self.renewal_marker, renewed.lease_id)

        def release(self, *, host: str, lease_id: str, fence_token: int, coordination_epoch: str) -> None:
            client.release(
                host=host, lease_id=lease_id, fence_token=fence_token, coordination_epoch=coordination_epoch,
                quiet=True,
            )

    for child_exit in (0, 2):
        cid = f"camp_lease_{child_exit}"
        renewal = tmp_path / f"{cid}.renewed"
        trace_dir = tmp_path / cid
        captured_env = tmp_path / f"{cid}.json"
        mgr = _TrackingLeaseMgr(renewal)
        child = (
            "import json, os, sys, time; from pathlib import Path\n"
            "heartbeat, output = map(Path, sys.argv[1:3])\n"
            "deadline = time.monotonic() + 10\n"
            "while not heartbeat.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.025)\n"
            "assert heartbeat.exists()\n"
            "keys = ('MINDIE_LEASE_ID', 'MINDIE_FENCE_TOKEN', 'ASCEND_RT_VISIBLE_DEVICES')\n"
            "output.write_text(json.dumps({key: os.environ[key] for key in keys}), encoding='utf-8', newline='\\n')\n"
            "trace_dir = Path(sys.argv[4])\n"
            "(trace_dir / 'kernel_details.csv').write_bytes(b'Name,Duration(us)\\nMatmulV3,42\\n')\n"
            "raise SystemExit(int(sys.argv[3]))\n"
        )
        summary = run_profile_capture(
            {
                **base,
                "output_dir": str(trace_dir),
                "command": [sys.executable, "-c", child, str(renewal), str(captured_env), str(child_exit), "{output_dir}"],
            },
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            kernel=kernel,
            lease_manager=mgr,
        )
        if child_exit == 0:
            assert summary.state is CampaignState.SUCCEEDED
            assert summary.exit_code is ExitCode.OK
            daemon_state = JobLifecycleState.COMPLETED
        else:
            assert summary.state is CampaignState.FAILED
            assert summary.exit_code is ExitCode.DOMAIN_GATE_4
            daemon_state = JobLifecycleState.FAILED
        receipt = mgr.receipt
        assert renewal.read_text(encoding="utf-8") == receipt.lease_id
        assert json.loads(captured_env.read_bytes()) == {
            "MINDIE_LEASE_ID": receipt.lease_id,
            "MINDIE_FENCE_TOKEN": str(receipt.fence_token),
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        }
        captures = list((state_dir / cid).rglob("remote-run_*.json"))
        (remote_receipt,) = captures
        payload = json.loads(remote_receipt.read_bytes())
        assert payload["host"] == host and payload["remote_job_id"].startswith("job_")
        assert payload["drained_clean"] is True and payload["exit_code"] == child_exit
        assert payload["trace_dir"] == str(trace_dir)
        assert pool.pool_size() > 0
        job_id = payload["remote_job_id"]
        reply = uds_call(daemon_socket, {"op": "status", "job_id": job_id}, timeout_s=2.0)
        assert reply["ok"] is True, reply
        job = reply["job"]
        assert job["job_id"] == job_id
        assert job["state"] == daemon_state.value
        assert job["exit_code"] == child_exit
        assert job["drained"] is True and job["drained_clean"] is True
        assert (trace_dir / "kernel_details.csv").read_text(encoding="utf-8") == "Name,Duration(us)\nMatmulV3,42\n"
        (released,) = client.status(host, lease_id=receipt.lease_id)["leases"]
        assert released["state"] == "released"

    # A local subprocess still honors live cancellation.
    cancel_ev = threading.Event()
    timer = threading.Timer(0.25, cancel_ev.set)
    timer.start()
    try:
        t0 = time.monotonic()
        cancelled_res = run_profile_capture(
            {
                "mode": "framework_torch_npu",
                "host": "local",
                "command": [sys.executable, "-c", "import time; time.sleep(15)"],
                "output_dir": str(tmp_path / "cancel_out"),
                "lease_required": False,
                "shapes": [{"batch": 1, "seq": 64}],
            },
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_local_cancel"),
            kernel=kernel,
            cancel_event=cancel_ev,
        )
        elapsed = time.monotonic() - t0
    finally:
        timer.cancel()
    assert cancelled_res.exit_code is ExitCode.CANCELLED
    assert elapsed < 5.0


@pytest.mark.tier1
def test_capture_requires_trace_evidence_honest_thermal_and_analyze_failure_propagation(tmp_path: Path) -> None:
    """P1-7: rc=0 with 0 trace files fails; absent thermal -> None (never True); analyze ok=false fails."""
    state_dir = tmp_path / "campaigns"
    kernel = CampaignKernel(state_dir=state_dir)

    # 1. Local subprocess rc=0 producing ZERO trace files MUST fail with NO_TRACE_EVIDENCE.
    no_trace = run_profile_capture(
        {
            "mode": "framework_torch_npu",
            "host": "local",
            "command": [sys.executable, "-c", "print('ok but no trace written')"],
            "output_dir": str(tmp_path / "empty_trace"),
            "lease_required": False,
            "max_retries": 0,
            "shapes": [{"batch": 1, "seq": 128}],
        },
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_no_trace"),
        kernel=kernel,
    )
    assert no_trace.state is CampaignState.FAILED
    insp_nt = kernel.inspect("camp_no_trace", unit_id="capture_000")
    assert insp_nt["units"][0]["unit_id"] == "capture_000"
    assert insp_nt["units"][0]["state"] == UnitState.FAILED_TERMINAL.value
    assert insp_nt["units"][0]["attempts"][-1]["error_code"] == "NO_TRACE_EVIDENCE"

    # 2. Valid trace with absent thermal telemetry -> thermal_valid=None (SQLite NULL), NEVER True!
    #    AND analyze_runner returning ok=False -> ANALYSIS_FAILED in rollup + FAILED_TERMINAL unit!
    def _trace_no_thermal(ctx: UnitContext, _cell: dict[str, Any], _plan: dict[str, Any]) -> dict[str, Any]:
        trace_dir = ctx.work_dir / "trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(trace_dir / "kernel_details.csv", "Name,Duration(us)\nMatmulV3,42\n")
        return {"status": "succeeded", "trace_dir": str(trace_dir), "exit_code": 0}

    bad_ana = run_profile_capture(
        {
            "mode": "msprof",
            "host": "local",
            "command": ["python3", "bench.py"],
            "output_dir": str(tmp_path / "ana_fail_out"),
            "lease_required": False,
            "shapes": [{"batch": 2, "seq": 512}],
        },
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_ana_fail"),
        kernel=kernel,
        capture_runner=_trace_no_thermal,
        analyze_runner=lambda ctx, ev, sp: {
            "schema": "mindie-profile-analysis-rollup/1",
            "ok": False,
            "error_code": "NO_KERNELS_FOUND",
            "error_message": "Profiler CSV contained zero valid kernels",
        },
    )
    assert bad_ana.state is CampaignState.FAILED
    captured = kernel.inspect("camp_ana_fail", unit_id="capture_000")["units"][0]
    assert captured["attempts"][-1]["thermal_valid"] is None
    assert captured["state"] == UnitState.SUCCEEDED.value
    (receipt,) = [Path(art["path"]) for art in captured["artifacts"] if art["kind"] == "capture_receipt"]
    assert json.loads(receipt.read_bytes())["thermal_valid"] is None

    # Check analyze_and_summarize failed and rollup carries ANALYSIS_FAILED.
    insp_ana = kernel.inspect("camp_ana_fail", unit_id="analyze_and_summarize")
    assert insp_ana["units"][0]["unit_id"] == "analyze_and_summarize"
    assert insp_ana["units"][0]["state"] == UnitState.FAILED_TERMINAL.value
    assert insp_ana["units"][0]["attempts"][-1]["error_code"] == "NO_KERNELS_FOUND"
    rollups = list((state_dir / "camp_ana_fail").rglob("profile_capture_rollup.json"))
    assert rollups
    rollup_doc = json.loads(rollups[0].read_text(encoding="utf-8"))
    assert rollup_doc["analyzed_failed_cells"] == 1
    assert rollup_doc["scaling_table"][0]["status"] == "ANALYSIS_FAILED"
    assert rollup_doc["scaling_table"][0]["analysis_ok"] is False
    assert rollup_doc["analysis_errors"][0]["error_code"] == "NO_KERNELS_FOUND"


@pytest.mark.tier1
def test_windows_backslash_command_parsing_and_gbk_output_decoding(
    tmp_path: Path,
) -> None:
    """P2-2: Windows backslash paths survive command parsing; GBK child stderr decodes cleanly."""

    from mindie_agent.workflows import profile_capture as pc

    # 1. Windows drive paths and quoted paths preserve backslashes even when parsed on POSIX.
    tokens = pc._parse_command_tokens(r'python.exe C:\训练\bench.py --out "D:\结果\run 1"')
    assert tokens == ["python.exe", r"C:\训练\bench.py", "--out", r"D:\结果\run 1"]

    rel_tokens = pc._parse_command_tokens(r"\\files.example\bin\python.exe .\scripts\bench.py --tag 'a\b'")
    assert rel_tokens == [r"\\files.example\bin\python.exe", r".\scripts\bench.py", "--tag", r"a\b"]

    # 3. GBK diagnostics decode cleanly without mojibake.
    gbk_msg = "显存不足：无法分配 HBM"
    assert pc._decode_process_output(gbk_msg.encode("gbk")) == gbk_msg

    # 4. End-to-end local subprocess emitting GBK stderr preserves diagnostic text in attempt stderr_tail.
    state_dir = tmp_path / "campaigns"
    kernel = CampaignKernel(state_dir=state_dir)
    res = run_profile_capture(
        {
            "mode": "framework_torch_npu",
            "host": "local",
            "command": [
                sys.executable,
                "-c",
                f"import sys; sys.stderr.buffer.write({gbk_msg!r}.encode('gbk')); sys.exit(2)",
            ],
            "output_dir": str(tmp_path / "gbk_out"),
            "lease_required": False,
            "max_retries": 0,
            "shapes": [{"batch": 1, "seq": 128}],
        },
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="camp_gbk"),
        kernel=kernel,
    )
    assert res.state is CampaignState.FAILED
    insp = kernel.inspect("camp_gbk", unit_id="capture_000")
    assert insp["units"][0]["unit_id"] == "capture_000"
    stderr_tail = insp["units"][0]["attempts"][-1]["stderr_tail"] or ""
    assert gbk_msg in stderr_tail



@pytest.mark.tier1
def test_unconfirmed_synchronous_remote_capture_stays_unknown(tmp_path: Path) -> None:
    from mindie_agent.offload.executor import RemoteExecResult

    dispatched: list[str] = []

    def execute(host: str, _command: str, _cwd: str | None, _timeout: float) -> RemoteExecResult:
        dispatched.append(host)
        return RemoteExecResult(True, 0, "", "")

    kernel = CampaignKernel(tmp_path / "state")
    summary = run_profile_capture(
        {"mode": "framework_torch_npu", "host": "capture.example", "lease_required": False,
         "command": ["python3", "capture.py"], "shapes": [{"batch": 1, "seq": 64}]},
        kernel=kernel, remote_runner=execute,
    )
    assert summary.state is CampaignState.NEEDS_RECONCILE
    assert dispatched == ["capture.example"]
    capture = kernel.inspect(summary.campaign_id, unit_id="capture_000")["units"][0]
    assert capture["last_error_code"] == "REMOTE_CAPTURE_DRAIN_UNCONFIRMED"
    assert all(a["kind"] != "capture_receipt" for a in capture["artifacts"])


@pytest.mark.tier1
def test_injected_capture_still_requires_canonical_command_plan(tmp_path: Path) -> None:
    called: list[str] = []

    def runner(ctx: UnitContext, _cell: dict[str, Any], _plan: dict[str, Any]) -> dict[str, str]:
        called.append(ctx.unit_spec.unit_id)
        return {"status": "succeeded"}

    kernel = CampaignKernel(tmp_path / "state")
    summary = run_profile_capture(
        {"mode": "cann9_mspti_fast", "host": "local", "lease_required": False,
         "command": ["python3", "capture.py"], "native_cann9": {"gear": "unrecognized"},
         "shapes": [{"batch": 1, "seq": 64}]},
        kernel=kernel, capture_runner=runner,
    )
    assert summary.state is CampaignState.FAILED
    assert not called
    capture = kernel.inspect(summary.campaign_id, unit_id="capture_000")["units"][0]
    assert capture["last_error_code"] == "INVALID_CAPTURE_COMMAND"


@pytest.mark.tier1
def test_collection_ignores_trace_directory_without_current_attempt_receipt(tmp_path: Path) -> None:
    from mindie_agent.core.sqlite import SqlitePolicy, open_database

    trace = tmp_path / "trace"
    payload = (
        "import sys; from pathlib import Path; "
        "(Path(sys.argv[1]) / 'kernel_details.csv').write_bytes(b'Name,Duration(us)\\nMatmulV3,42\\n')"
    )
    kernel = CampaignKernel(tmp_path / "state")
    cid = "capture-custody-removed"
    original = run_profile_capture(
        {"mode": "framework_torch_npu", "host": "local", "lease_required": False,
         "command": [sys.executable, "-c", payload, "{output_dir}"],
         "output_dir": str(trace), "analyze": False, "shapes": [{"batch": 1, "seq": 64}]},
        kernel=kernel, options=WorkflowRunOptions(campaign_id=cid),
    )
    assert original.state is CampaignState.SUCCEEDED
    assert (trace / "kernel_details.csv").is_file()
    db = open_database(kernel.campaign_dir(cid) / "campaign.sqlite3", policy=SqlitePolicy(create=False))
    try:
        db.execute("DELETE FROM artifacts WHERE unit_id = 'capture_000' AND kind = 'capture_receipt'")
        db.commit()
    finally:
        db.close()

    resumed = resume_profile_capture(cid, kernel=kernel, options=WorkflowRunOptions(from_stage=STAGE_COLLECT))
    capture = kernel.inspect(cid, unit_id="capture_000")["units"][0]
    assert capture["attempt_count"] == 1
    evidence = next(a for a in resumed.artifacts if a.kind == "evidence_index")
    (cell,) = json.loads(Path(evidence.path).read_bytes())["cells"]
    assert (cell["qualified"], cell["error_code"], cell["trace_dir"]) == (False, "CAPTURE_RECEIPT_UNCONFIRMED", None)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("stage", "error"),
    [("preflight", "INVALID_PREFLIGHT_OBSERVATION"), ("capture", "INVALID_CAPTURE_OBSERVATION")],
)
def test_profile_runner_cannot_register_a_prebuilt_terminal_result(tmp_path: Path, stage: str, error: str) -> None:
    def bypass(*_args):
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    kernel = CampaignKernel(tmp_path / "state")
    summary = run_profile_capture(
        {"mode": "framework_torch_npu", "host": "local", "lease_required": False,
         "command": ["python3", "capture.py"], "shapes": [{"batch": 1, "seq": 64}]},
        kernel=kernel, **{f"{stage}_runner": bypass},
    )
    unit_id = "preflight_env" if stage == "preflight" else "capture_000"
    unit = kernel.inspect(summary.campaign_id, unit_id=unit_id)["units"][0]
    assert unit["last_error_code"] == error
    assert not unit["artifacts"]


@pytest.mark.tier1
def test_lease_release_typeerror_does_not_repeat_mutation(tmp_path: Path) -> None:
    release_calls: list[dict[str, Any]] = []

    class LeaseManager:
        def acquire(self, *, host: str, cards: int, ttl_s: float) -> dict[str, Any]:
            return {
                "lease_id": "test-lease", "fence_token": 17,
                "coordination_epoch": "test-epoch", "allowed_phy_ids": [0],
            }

        def release(self, **ownership: Any) -> None:
            release_calls.append(ownership)
            raise TypeError("release response could not be decoded after dispatch")

    def capture(ctx: UnitContext, _cell: dict[str, Any], _plan: dict[str, Any]) -> dict[str, Any]:
        trace = ctx.work_dir / "kernel_details.csv"
        atomic_write_text(trace, "Name,Duration(us)\nMatmulV3,42\n")
        return {"status": "succeeded", "trace_dir": str(trace), "exit_code": 0}

    kernel = CampaignKernel(tmp_path / "state")
    summary = run_profile_capture(
        {"mode": "framework_torch_npu", "host": "local", "lease_required": True,
         "command": ["python3", "capture.py"], "shapes": [{"batch": 1, "seq": 64}]},
        kernel=kernel, lease_manager=LeaseManager(), capture_runner=capture,
    )
    collect = kernel.inspect(summary.campaign_id, unit_id="collect_evidence")["units"][0]
    assert summary.state is CampaignState.NEEDS_RECONCILE
    assert collect["last_error_code"] == "HOST_LEASE_RELEASE_UNCONFIRMED"
    assert release_calls == [{
        "lease_id": "test-lease", "host": "local", "fence_token": 17, "coordination_epoch": "test-epoch",
    }]


@pytest.mark.tier1
@pytest.mark.parametrize("renew_error", [TimeoutError, RuntimeError])
def test_lease_heartbeat_failure_cancels_inflight_capture(
    tmp_path: Path, renew_error: type[Exception],
) -> None:
    capture_started = threading.Event()
    released = threading.Event()

    class LeaseManager:
        heartbeat_interval_s = 0.01

        def acquire(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "lease_id": "heartbeat-test",
                "fence_token": 4,
                "coordination_epoch": "test-epoch",
                "allowed_phy_ids": (0,),
            }

        def renew(self, **kwargs: Any) -> None:
            if capture_started.is_set():
                raise renew_error("cannot renew lease")

        def release(self, **kwargs: Any) -> None:
            released.set()

    def capture(ctx: UnitContext, *_args: Any) -> dict[str, Any]:
        capture_started.set()
        for _ in range(150):
            ctx.raise_if_cancelled()
            released.wait(0.02)
        pytest.fail("capture did not observe heartbeat failure")

    state_dir = tmp_path / "campaigns"
    kernel = CampaignKernel(state_dir=state_dir)
    summary = run_profile_capture(
        {
            "mode": "framework_torch_npu",
            "host": "local",
            "command": [sys.executable, "-c", "pass"],
            "lease_required": True,
            "output_dir": str(tmp_path / "capture"),
            "shapes": [{"batch": 1, "seq": 128}],
            "analyze": False,
        },
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="heartbeat_failure"),
        kernel=kernel,
        lease_manager=LeaseManager(),
        capture_runner=capture,
    )
    assert capture_started.is_set()
    assert released.is_set()
    assert summary.state is CampaignState.FAILED
    units = kernel.inspect("heartbeat_failure")["units"]
    captures = [unit for unit in units if unit["stage_id"] == STAGE_CAPTURE]
    assert captures
    assert captures[0]["attempts"][-1]["error_code"] == "HOST_LEASE_HEARTBEAT_FAILED"
