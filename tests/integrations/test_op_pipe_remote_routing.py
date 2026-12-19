# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock remote routing & wrong-path veto tests for ``mindie profiler op-pipe``."""

from __future__ import annotations

import json
import shlex
import sqlite3
import sys
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as mindie_main
from mindie_agent.contracts.op_pipe import OP_PIPE_RECEIPT_SCHEMA, OP_PIPE_SCHEMA
from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState
from mindie_agent.integrations.profile_analysis import (
    _REMOTE_RETURN_BYTES,
    _analysis_receipt,
    _data_paths,
    _execute_remote_analysis,
    _execute_remote_op_pipe_collect,
)
from mindie_agent.offload.api import OffloadDecision, OffloadPolicy, OffloadReceipt, WorkloadTier
from mindie_agent.offload.executor import RemoteExecResult, execute_offloaded
from mindie_agent.offload.router import RemoteHostCandidate, route_workload
from mindie_agent.profiler.cli.main import _op_pipe_parser
from mindie_agent.remote.api import (
    JobLifecycleState,
    LeaseAttachment,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)


def _create_biu_db(path: Path) -> Path:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE BiuInstrStatus ("
            "group_id INTEGER, core_type TEXT, block_id INTEGER, instruction TEXT, "
            "timestamp INTEGER, duration INTEGER, checkpoint_info INTEGER)"
        )
        conn.execute("INSERT INTO BiuInstrStatus VALUES (0, 'aic', 0, 'CUBE', 1000, 300, NULL)")
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.mark.tier0
def test_op_pipe_target_discoverable_and_data_paths_isolated() -> None:
    ns = _op_pipe_parser().parse_args(
        [
            "--biu-db",
            "/abs/biu.db",
            "--biu-timeline",
            "/abs/msprof_0.json",
            "--window-ns",
            "0:1000",
            "--hwts-freq-mhz",
            "1000",
            "--output",
            "/abs/out.json",
        ]
    )
    paths = _data_paths("op-pipe", ns)
    assert paths == ["/abs/biu.db", "/abs/msprof_0.json", "/abs/out.json"]
    assert not hasattr(ns, "root")

    # --lease-file is a coordinator-local receipt file and MUST NOT be included in remote _data_paths:
    ns_collect = _op_pipe_parser().parse_args(
        [
            "--collect",
            "npu-compute",
            "--output-dir",
            "/abs/out_dir",
            "--lease-file",
            "relative_local_lease.json",
            "--",
            "/abs/app",
        ]
    )
    assert _data_paths("op-pipe", ns_collect) == ["/abs/out_dir"]


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("args", "expected_reason"),
    [
        (["--biu-db", "relative/biu.db", "--output", "/abs/out.json"], "absolute"),
        (["--biu-db", "/abs/biu.db", "--output", "relative.json"], "absolute"),
        (["--cycle-ring", "/abs/ring.bin", "--cycle-meta", "relative_meta.json"], "absolute"),
        (["--ablation-json", "rel_ab.json"], "absolute"),
        (["--npu-rep", "rel.npu-rep"], "absolute"),
        (["--biu-db", "/abs/biu.db", "--full-report"], "--output"),
        (
            ["--collect", "npu-compute", "--output-dir", "/abs/out", "--", "/abs/app"],
            "--lease-file",
        ),
        (
            [
                "--collect",
                "npu-compute",
                "--output-dir",
                "relative_out",
                "--lease-file",
                "local_lease.json",
                "--",
                "/abs/app",
            ],
            "absolute",
        ),
    ],
)
def test_op_pipe_remote_placement_rejects_relative_paths_and_invalid_modes_before_dispatch(
    args: list[str],
    expected_reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if "--" in args:
        sep = args.index("--")
        rc = mindie_main(["profiler", "op-pipe", "--target", "data-host", *args[:sep], "--json", *args[sep:]])
    else:
        rc = mindie_main(["profiler", "op-pipe", *args, "--target", "data-host", "--json"])
    assert rc == 2
    doc = json.loads(capsys.readouterr().out)
    assert expected_reason in doc["message"]


@pytest.mark.tier0
def test_op_pipe_target_before_vs_after_double_dash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. --target AFTER '--' belongs to the child workload and MUST NOT trigger remote routing!
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    rc = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--output-dir",
            str(tmp_path / "out"),
            "--json",
            "--",
            "./app",
            "--target",
            "nonexistent-workload-flag",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    # Reached local collection path (tool_unavailable), NOT remote host routing!
    assert rc == 10
    assert out["verdict"] == "tool_unavailable"
    assert out["collection"]["command"] == ["./app", "--target", "nonexistent-workload-flag"]

    # 2. --target BEFORE '--' triggers remote routing while preserving --target AFTER '--':
    rc_remote = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--target",
            "data-host",
            "--collect",
            "npu-compute",
            "--output-dir",
            "relative_dir",
            "--lease-file",
            "/abs/lease.json",
            "--json",
            "--",
            "./app",
            "--target",
            "workload-arg",
        ]
    )
    assert rc_remote == 2
    assert "absolute" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.tier1
def test_veto_remote_op_pipe_receipt_rejects_wrong_path_raw_leak_c7_and_oversize(tmp_path: Path) -> None:
    """Slice 02 Veto #3: remote op-pipe receipt MUST reject wrong remote output path, C7 mix-up, raw leak, and oversize."""
    db_path = _create_biu_db(tmp_path / "biu_perf.db")
    out_path = tmp_path / "op_pipe_report.json"

    # Run REAL mindie_agent.profiler subprocess via execute_offloaded (T0) with bounded return env!
    cli_args = ("op-pipe", "--biu-db", str(db_path), "--output", str(out_path))
    policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain="profiler", command_name="op-pipe")
    receipt = execute_offloaded(
        policy,
        route_workload(policy),
        (sys.executable, "-B", "-m", "mindie_agent.profiler", *cli_args),
        env_overrides=(("MINDIE_PROFILER_MAX_RETURN_BYTES", str(_REMOTE_RETURN_BYTES)),),
    )
    options = _op_pipe_parser().parse_args(list(cli_args[1:]))
    validated = _analysis_receipt("op-pipe", options, receipt)
    assert validated["schema_version"] == OP_PIPE_RECEIPT_SCHEMA
    assert validated["report_schema_version"] == OP_PIPE_SCHEMA
    assert validated["output"] == str(out_path)
    assert "biu_perf" not in validated

    # Veto 3a: Wrong remote output path MUST be rejected!
    wrong_path_options = _op_pipe_parser().parse_args(["--biu-db", str(db_path), "--output", "/abs/expected_other.json"])
    with pytest.raises(MindieCoreError) as exc_info:
        _analysis_receipt("op-pipe", wrong_path_options, receipt)
    assert exc_info.value.error_code == "INVALID_PROFILE_RESPONSE"

    # Veto 3b: Missing expected lane returns exit 3 (attribution_unknown) and is preserved cleanly with exact path check:
    missing_args = (
        "op-pipe",
        "--biu-db",
        str(db_path),
        "--expected-lane",
        "0:aic",
        "--expected-lane",
        "0:aiv0",
        "--output",
        str(tmp_path / "missing_lane.json"),
    )
    receipt_missing = execute_offloaded(
        policy,
        route_workload(policy),
        (sys.executable, "-B", "-m", "mindie_agent.profiler", *missing_args),
        env_overrides=(("MINDIE_PROFILER_MAX_RETURN_BYTES", str(_REMOTE_RETURN_BYTES)),),
    )
    assert receipt_missing.exit_code == ExitCode.DOMAIN_GATE_3
    missing_opts = _op_pipe_parser().parse_args(list(missing_args[1:]))
    parsed_missing = _analysis_receipt("op-pipe", missing_opts, receipt_missing)
    assert parsed_missing["verdict"] == "attribution_unknown"
    assert parsed_missing["ok"] is False

    # Veto 3c: C7 summary response or raw dump leak MUST be rejected for op-pipe!
    t2_decision = OffloadDecision(
        tier=WorkloadTier.T2,
        location="remote",
        target_host="data-host",
        target_container=None,
        resolved_jobs=1,
        ram_clamped=False,
        remote_workdir=None,
        use_subreaper_background=False,
        lease_injection=None,
        severity="ok",
    )
    c7_receipt = OffloadReceipt(
        decision=t2_decision,
        outcome=OutcomeState.SUCCEEDED,
        exit_code=0,
        returned_bytes=128,
        peak_rss_mib=None,
        elapsed_ms=10,
        parsed_json={"schema_version": "mindie-profile-summary/1", "output": str(out_path)},
    )
    with pytest.raises(MindieCoreError) as exc_c7:
        _analysis_receipt("op-pipe", options, c7_receipt)
    assert exc_c7.value.error_code == "INVALID_PROFILE_RESPONSE"

    raw_leak_receipt = OffloadReceipt(
        decision=t2_decision,
        outcome=OutcomeState.SUCCEEDED,
        exit_code=0,
        returned_bytes=512,
        peak_rss_mib=None,
        elapsed_ms=10,
        parsed_json={
            "schema_version": OP_PIPE_RECEIPT_SCHEMA,
            "report_schema_version": OP_PIPE_SCHEMA,
            "mode": "analyze",
            "output": str(out_path),
            "verdict": "pass",
            "ok": True,
            "biu_perf": {"raw": "leaked"},
        },
    )
    with pytest.raises(MindieCoreError) as exc_leak:
        _analysis_receipt("op-pipe", options, raw_leak_receipt)
    assert exc_leak.value.error_code == "INVALID_PROFILE_RESPONSE"

    # Veto 3d: Oversized return MUST fail with REMOTE_OUTPUT_LIMIT_EXCEEDED!
    oversized_receipt = OffloadReceipt(
        decision=t2_decision,
        outcome=OutcomeState.SUCCEEDED,
        exit_code=0,
        returned_bytes=_REMOTE_RETURN_BYTES + 1,
        peak_rss_mib=None,
        elapsed_ms=10,
        parsed_json=dict(validated),
    )
    with pytest.raises(MindieCoreError) as exc_over:
        _analysis_receipt("op-pipe", options, oversized_receipt)
    assert exc_over.value.error_code == "REMOTE_OUTPUT_LIMIT_EXCEEDED"


@pytest.mark.tier0
def test_remote_op_pipe_collect_is_isolated_from_readonly_t2_analysis_process(tmp_path: Path) -> None:
    """Active --collect runs on leased T3 subreaper with coordinator-local --lease-file rewritten to remote --lease-json."""
    from mindie_agent.profiler.capture.lease_receipt import resolve_lease_overlay

    t2_commands: list[str] = []

    def capture_t2_runner(
        target_host: str,
        command: str,
        cwd: str | None,
        timeout_s: float,
    ) -> RemoteExecResult:
        t2_commands.append(command)
        body = {
            "schema_version": OP_PIPE_RECEIPT_SCHEMA,
            "report_schema_version": OP_PIPE_SCHEMA,
            "mode": "analyze",
            "output": "/abs/out.json",
            "output_dir": None,
            "verdict": "pass",
            "ok": True,
        }
        return RemoteExecResult(
            ok=True,
            exit_code=0,
            stdout=json.dumps(body) + "\n",
            stderr="",
            target_host=target_host,
        )

    machines = (
        RemoteHostCandidate(
            host_id="a5-dev",
            ssh_host="192.0.2.10",
            reachable=True,
            cpu_cores=64,
            ram_gib=256.0,
        ),
    )
    ro_receipt, ro_host = _execute_remote_analysis(
        ("op-pipe", "--biu-db", "/abs/biu.db", "--output", "/abs/out.json"),
        "a5-dev",
        60.0,
        _REMOTE_RETURN_BYTES,
        machines,
        capture_t2_runner,
    )
    assert ro_host == "a5-dev"
    assert ro_receipt.decision.tier is WorkloadTier.T2
    assert t2_commands, "expected T2 remote command to execute"
    ro_cmd = t2_commands[-1]
    assert "MINDIE_PROFILER_READONLY_SQLITE=1" in ro_cmd
    assert "MINDIE_PROFILER_MAX_RSS_MIB=512" in ro_cmd
    assert f"MINDIE_PROFILER_MAX_RETURN_BYTES={_REMOTE_RETURN_BYTES}" in ro_cmd

    # Now run active --collect via leased T3 subreaper path using a REAL coordinator-local --lease-file!
    t3_specs: list[SubreaperStartSpec] = []
    t3_attachments: list[LeaseAttachment | None] = []
    t3_hooks: list[tuple[SubreaperExitHook, ...]] = []

    def capture_prepare(target: str | TargetSpec, spec: SubreaperStartSpec) -> RemoteJobState:
        t3_specs.append(spec)
        return RemoteJobState(job_id=spec.job_id, target_key=str(target), state=JobLifecycleState.PREPARED)

    def capture_go(
        target: str | TargetSpec,
        job_id: str,
        extra_env: tuple[tuple[str, str], ...],
        attachment: LeaseAttachment | None,
        exit_hooks: tuple[SubreaperExitHook, ...],
    ) -> RemoteJobState:
        t3_attachments.append(attachment)
        t3_hooks.append(exit_hooks)
        return RemoteJobState(job_id=job_id, target_key=str(target), state=JobLifecycleState.RUNNING)

    local_lease_file = tmp_path / "coordinator_only_lease.json"
    local_lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-oppipe-t3-01",
                "host": "a5-dev",
                "allowed_phy_ids": [0],
                "ascend_rt_visible_devices": "0",
                "fence_token": 7,
                "coordination_epoch": "epoch-42",
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    collect_args = (
        "op-pipe",
        "--collect",
        "npu-compute",
        "--output-dir",
        "/abs/out_dir",
        "--lease-file",
        str(local_lease_file),
        "--",
        "/abs/app",
        "--lease-file",
        "child-flag-preserved",
    )
    coll_receipt, coll_host = _execute_remote_op_pipe_collect(
        collect_args,
        "a5-dev",
        60.0,
        _REMOTE_RETURN_BYTES,
        machines,
        lease_receipt=str(local_lease_file),
        prepare_fn=capture_prepare,
        go_fn=capture_go,
    )
    assert coll_host == "a5-dev"
    assert coll_receipt.decision.tier is WorkloadTier.T3
    assert coll_receipt.decision.use_subreaper_background is True
    assert len(t3_specs) == 1
    t3_env = dict(t3_specs[0].extra_env)
    assert "MINDIE_PROFILER_READONLY_SQLITE" not in t3_env
    assert "MINDIE_PROFILER_MAX_RSS_MIB" not in t3_env
    assert t3_env.get("MINDIE_PROFILER_MAX_RETURN_BYTES") == str(_REMOTE_RETURN_BYTES)
    assert t3_env.get("ASCEND_RT_VISIBLE_DEVICES") == "0"
    assert t3_env.get("MINDIE_LEASE_ID") == "lease-oppipe-t3-01"
    assert t3_attachments[0] is not None and t3_attachments[0].lease_id == "lease-oppipe-t3-01"
    assert t3_hooks[0] and t3_hooks[0][0].kind == "hostqueue_release"

    # Remote command MUST NOT reference the coordinator-local --lease-file path before '--';
    # instead it MUST forward validated --lease-json AND preserve child args after '--'!
    remote_tokens = shlex.split(t3_specs[0].command)
    sep = remote_tokens.index("--")
    remote_head = remote_tokens[:sep]
    remote_tail = remote_tokens[sep + 1 :]
    assert "--lease-file" not in remote_head
    assert str(local_lease_file) not in remote_head
    assert "--lease-json" in remote_head
    forwarded_json = remote_head[remote_head.index("--lease-json") + 1]
    overlay = resolve_lease_overlay({"lease_json": forwarded_json})
    assert overlay is not None
    assert overlay["lease_id"] == "lease-oppipe-t3-01"
    assert overlay["ascend_rt_visible_devices"] == "0"
    assert remote_tail == ["/abs/app", "--lease-file", "child-flag-preserved"]

    coll_opts = _op_pipe_parser().parse_args(list(collect_args[1:]))
    parsed_coll = _analysis_receipt("op-pipe", coll_opts, coll_receipt)
    assert parsed_coll["schema_version"] == OP_PIPE_RECEIPT_SCHEMA
    assert parsed_coll["mode"] == "collect"
    assert parsed_coll["submitted"] is True
    assert parsed_coll["remote_job_id"] == coll_receipt.remote_job_id
    assert parsed_coll["lease_id"] == "lease-oppipe-t3-01"
    assert parsed_coll["output_dir"] == "/abs/out_dir"

    # Veto: explicit --target differing from lease.host MUST fail closed before dispatch!
    with pytest.raises(MindieCoreError) as exc_mismatch:
        _execute_remote_op_pipe_collect(
            collect_args,
            "a3-dev",
            60.0,
            _REMOTE_RETURN_BYTES,
            machines,
            lease_receipt=str(local_lease_file),
            prepare_fn=capture_prepare,
            go_fn=capture_go,
        )
    assert exc_mismatch.value.error_code == "LEASE_TARGET_HOST_MISMATCH"
    assert len(t3_specs) == 1  # Never dispatched!


@pytest.mark.tier0
def test_remote_op_pipe_collect_cli_rejects_target_vs_lease_host_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI end-to-end veto: --target a3-dev with an a5-dev coordinator-local --lease-file fails closed (exit 2)."""
    lease_file = tmp_path / "a5_lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-mismatch-01",
                "host": "a5-dev",
                "allowed_phy_ids": [0],
                "ascend_rt_visible_devices": "0",
                "fence_token": 3,
                "coordination_epoch": "epoch-1",
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    rc = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--target",
            "a3-dev",
            "--collect",
            "npu-compute",
            "--output-dir",
            "/abs/out_dir",
            "--lease-file",
            str(lease_file),
            "--json",
            "--",
            "/abs/app",
        ]
    )
    assert rc == 2
    doc = json.loads(capsys.readouterr().out)
    assert doc["is_error"] is True
    assert doc["error_code"] == "LEASE_TARGET_HOST_MISMATCH"


@pytest.mark.tier0
def test_remote_op_pipe_unreachable_target_fails_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    rc = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--target",
            "unreachable-host-that-does-not-exist",
            "--biu-db",
            "/abs/biu.db",
            "--output",
            "/abs/out.json",
            "--json",
        ]
    )
    assert rc != 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["is_error"] is True
    assert doc["error_code"] is not None


@pytest.mark.tier0
def test_r2_32_serialize_lease_injection_preserves_expiry_and_passes_target_op_pipe_validator(
    tmp_path: Path,
) -> None:
    """R2-32: _serialize_lease_injection preserves expires_at + ownership fields and passes target-side validator."""
    from mindie_agent.integrations.profile_analysis import _serialize_lease_injection
    from mindie_agent.profiler.capture.lease_receipt import resolve_lease_overlay
    from mindie_agent.profiler.op_pipe import _validate_active_collect_lease_overlay
    from mindie_agent.profiler.sources.errors import ProfilerUsageError

    machines = (
        RemoteHostCandidate(
            host_id="a5-dev",
            ssh_host="192.0.2.10",
            reachable=True,
            cpu_cores=64,
            ram_gib=256.0,
            container_name="vllm-ascend",
        ),
    )
    source_receipt = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "lease-r2-32-e2e",
        "host": "a5-dev",
        "container": "vllm-ascend",
        "mode": "exclusive",
        "fault_isolated": False,
        "state": "active",
        "resources_released": False,
        "allowed_phy_ids": [0, 1],
        "devices": [0, 1],
        "ascend_rt_visible_devices": "0,1",
        "fence_token": 23,
        "coordination_epoch": "epoch-r2-32",
        "expires_at": "2099-06-15T12:00:00Z",
    }
    lease_file = tmp_path / "r2_32_lease.json"
    lease_file.write_text(json.dumps(source_receipt), encoding="utf-8")

    # 1. Direct _serialize_lease_injection() -> target-side resolve_lease_overlay -> _validate_active_collect_lease_overlay!
    policy = OffloadPolicy(
        tier=WorkloadTier.T3,
        command_domain="profiler",
        command_name="op-pipe-collect",
        target="a5-dev/vllm-ascend",
        requires_npu_lease=True,
        requires_zero_raw_pull=True,
    )
    decision = route_workload(policy, machines=machines, lease_receipt=lease_file)
    serialized = _serialize_lease_injection(decision, lease_receipt=lease_file)
    decoded = json.loads(serialized)
    assert decoded["expires_at"] == "2099-06-15T12:00:00Z"
    assert decoded["host"] == "a5-dev"
    assert decoded["container"] == "vllm-ascend"
    assert decoded["coordination_epoch"] == "epoch-r2-32"
    assert decoded["fence_token"] == 23
    assert decoded["lease_id"] == "lease-r2-32-e2e"
    assert decoded["devices"] == [0, 1]
    assert decoded["allowed_phy_ids"] == [0, 1]
    assert decoded["mode"] == "exclusive"

    overlay = resolve_lease_overlay({"lease_json": serialized})
    assert overlay is not None
    target_env = {
        "MINDIE_TARGET_HOST": "a5-dev",
        "MINDIE_TARGET_CONTAINER": "vllm-ascend",
        "MINDIE_COORDINATION_EPOCH": "epoch-r2-32",
        "MINDIE_LEASE_ID": "lease-r2-32-e2e",
        "MINDIE_FENCE_TOKEN": "23",
        "ASCEND_RT_VISIBLE_DEVICES": "0,1",
    }
    _validate_active_collect_lease_overlay(overlay, env=target_env)

    # 2. End-to-end through _execute_remote_op_pipe_collect() -> capture emitted command & env -> validate on target!
    captured_specs: list[SubreaperStartSpec] = []

    def cap_prepare(target: str | TargetSpec, spec: SubreaperStartSpec) -> RemoteJobState:
        captured_specs.append(spec)
        return RemoteJobState(job_id=spec.job_id, target_key=str(target), state=JobLifecycleState.PREPARED)

    def cap_go(
        target: str | TargetSpec,
        job_id: str,
        extra_env: tuple[tuple[str, str], ...],
        attachment: LeaseAttachment | None,
        exit_hooks: tuple[SubreaperExitHook, ...],
    ) -> RemoteJobState:
        return RemoteJobState(job_id=job_id, target_key=str(target), state=JobLifecycleState.RUNNING)

    _execute_remote_op_pipe_collect(
        ("op-pipe", "--collect", "npu-compute", "--output-dir", "/abs/out", "--lease-file", str(lease_file), "--", "/abs/app"),
        "a5-dev/vllm-ascend",
        60.0,
        _REMOTE_RETURN_BYTES,
        machines,
        lease_receipt=str(lease_file),
        prepare_fn=cap_prepare,
        go_fn=cap_go,
    )
    assert len(captured_specs) == 1
    remote_tokens = shlex.split(captured_specs[0].command)
    forwarded_json = remote_tokens[remote_tokens.index("--lease-json") + 1]
    forwarded_env = dict(captured_specs[0].extra_env)
    assert forwarded_env["MINDIE_TARGET_HOST"] == "a5-dev"
    assert forwarded_env["MINDIE_TARGET_CONTAINER"] == "vllm-ascend"
    assert forwarded_env["MINDIE_COORDINATION_EPOCH"] == "epoch-r2-32"

    forwarded_overlay = resolve_lease_overlay({"lease_json": forwarded_json})
    assert forwarded_overlay is not None
    _validate_active_collect_lease_overlay(forwarded_overlay, env=forwarded_env)

    # 3. Negative checks: wrong host / wrong container / stale epoch on target MUST reject forwarded receipt!
    with pytest.raises(ProfilerUsageError, match="does not match executing host"):
        _validate_active_collect_lease_overlay(
            forwarded_overlay,
            env={**forwarded_env, "MINDIE_TARGET_HOST": "other-host"},
        )
    with pytest.raises(ProfilerUsageError, match="does not match executing container"):
        _validate_active_collect_lease_overlay(
            forwarded_overlay,
            env={**forwarded_env, "MINDIE_TARGET_CONTAINER": "other-ctr"},
        )
    with pytest.raises(ProfilerUsageError, match="MINDIE_COORDINATION_EPOCH"):
        _validate_active_collect_lease_overlay(
            forwarded_overlay,
            env={**forwarded_env, "MINDIE_COORDINATION_EPOCH": "epoch-stale"},
        )

    # 4. Omitting source lease_receipt (missing expires_at) MUST fail closed!
    with pytest.raises(MindieCoreError) as exc_missing:
        _serialize_lease_injection(decision)
    assert exc_missing.value.error_code == "MISSING_LEASE_EXPIRY"
