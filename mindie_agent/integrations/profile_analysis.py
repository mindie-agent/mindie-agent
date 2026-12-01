# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Place profiler analysis and return bounded in-place workflow rollups."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindie_agent.core.dfx_trace import dfx_child_env
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.offload.api import OffloadPolicy, OffloadReceipt, WorkloadTier
from mindie_agent.offload.router import RemoteHostCandidate, route_workload

if TYPE_CHECKING:
    from mindie_agent.offload.executor import RemoteRunnerFn


def run_inplace_profile_analysis(
    trace_dir: str | Path,
    *,
    host: str = "local",
    auto_step: bool | None = None,
    full_range: bool = False,
    step_window: str | None = None,
    steps_file: str | Path | None = None,
    source: str = "auto",
    top_n: int = 12,
    group_by: str = "variant",
    request_wall_ms: float | None = None,
    timeout_s: float = 60.0,
    max_return_bytes: int = 35_840,
    machines: Sequence[RemoteHostCandidate] | Mapping[str, Any] | None = None,
    remote_runner: RemoteRunnerFn | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Run Zero-Raw-Pull in-place `mindie_profiler` analysis (local in-process OR remote T2)."""
    from mindie_agent.profiler.cli.workflow_analysis import (
        MAX_ANALYSIS_RETURN_BYTES,
        ROLLUP_PREVIEWS,
        bounded_analysis_json,
    )

    trace_str = str(trace_dir)
    is_local = (not host or host == "local") and remote_runner is None
    bounded_return = min(int(max_return_bytes), MAX_ANALYSIS_RETURN_BYTES)
    query_timeout_s = min(20.0, max(1.0, float(timeout_s)))
    choices = [
        flags for enabled, flags in (
            (auto_step is True, ("--auto-step",)),
            (full_range, ("--full-range",)),
            (step_window is not None, ("--step-window", step_window)),
            (steps_file is not None, ("--steps-file", str(steps_file))),
        )
        if enabled
    ]
    location = "local" if is_local else "remote"
    error_result = {
        "schema": "mindie-profile-analysis-rollup/1", "ok": False, "zero_raw_pull": True,
        "location": location, "host": host, "trace_dir": trace_str,
        "anomalies": [], "top_kernels": [],
    }
    if not choices and auto_step is None:
        choices = [("--auto-step",)]
    if len(choices) != 1:
        return dict(
            error_result, exit_code=2, error_code="INPLACE_ANALYSIS_USAGE_ERROR",
            error_message="Specify exactly one profiling window selection.",
        )
    window_args = choices[0]
    analysis_args = (
        "analyze", "--rollup", "--root", trace_str, *window_args,
        "--source", source, "--top", str(top_n), "--group-by", group_by,
        "--query-timeout-s", str(query_timeout_s),
    )
    if request_wall_ms is not None:
        analysis_args += ("--request-wall-ms", str(request_wall_ms))

    if is_local:
        from mindie_agent.profiler.cli.main import main as analyze_cli

        stdout, stderr = StringIO(), StringIO()
        try:
            exit_code = analyze_cli(
                analysis_args, stdout=stdout, stderr=stderr,
                deadline_monotonic=Deadline.from_timeout(timeout_s).deadline_monotonic,
            )
        except SystemExit as exc:
            exit_code = exc.code if type(exc.code) is int else 1
        outcome = OutcomeState.SUCCEEDED if exit_code == 0 else OutcomeState.FAILED
        try:
            rollup = json.loads(stdout.getvalue()) if stdout.getvalue() else None
        except json.JSONDecodeError as exc:
            return dict(error_result, error_code="ANALYSIS_RESULT_INVALID", error_message=str(exc))
        code = "INPLACE_ANALYSIS_USAGE_ERROR" if exit_code == 2 else "INPLACE_ANALYSIS_FAILED"
        message = stderr.getvalue().strip()
        result_host = "local"
    else:
        receipt, result_host = _execute_remote_analysis(
            analysis_args, host, timeout_s, bounded_return, machines, remote_runner,
        )
        rollup, exit_code, outcome = receipt.parsed_json, receipt.exit_code, receipt.outcome
        code = receipt.error_code or "REMOTE_ANALYSIS_FAILED"
        message = receipt.error_message or receipt.stderr_tail

    selection = window_args[0]
    if (
        outcome is not OutcomeState.SUCCEEDED or exit_code != 0
        or not isinstance(rollup, Mapping)
        or rollup.get("schema") != "mindie-profile-analysis-rollup/1"
        or rollup.get("ok") is not True
    ):
        return dict(
            error_result, host=result_host, explicit_window=selection, exit_code=exit_code or 1,
            error_code=code, error_message=message or "Profiler worker did not return a successful rollup",
        )
    if rollup.get("aggregate_only") is True and selection != "--full-range":
        return dict(
            error_result, host=result_host, explicit_window=selection, exit_code=2,
            error_code="INPLACE_ANALYSIS_USAGE_ERROR",
            error_message="Aggregate captures require explicit --full-range selection.",
        )
    rollup = dict(
        rollup, trace_dir=trace_str[:256], host=result_host[:96], location=location,
        explicit_window=selection,
    )
    return json.loads(bounded_analysis_json(rollup, bounded_return, preview_fields=ROLLUP_PREVIEWS))


def _execute_remote_analysis(
    analysis_args: tuple[str, ...],
    host: str,
    timeout_s: float,
    bounded_return: int,
    machines: Sequence[RemoteHostCandidate] | Mapping[str, Any] | None,
    remote_runner: RemoteRunnerFn | None,
) -> tuple[OffloadReceipt, str]:
    from mindie_agent.offload.executor import execute_offloaded

    policy = OffloadPolicy(
        tier=WorkloadTier.T2,
        command_domain="profiler",
        command_name="analyze",
        target=host,
        requires_zero_raw_pull=True,
        max_return_bytes=bounded_return,
        outer_timeout_s=max(30.0, float(timeout_s) + 15.0),
    )
    decision = route_workload(policy, machines=machines)
    op_id = generate_op_id()
    env_overrides = tuple(
        sorted(
            dfx_child_env(
                op_id,
                base_env={
                    "MINDIE_PROFILER_READONLY_SQLITE": "1",
                    "MINDIE_PROFILER_MAX_RSS_MIB": "512",
                    "MINDIE_PROFILER_MAX_RETURN_BYTES": str(bounded_return),
                },
            ).items()
        )
    )
    receipt = execute_offloaded(
        policy,
        decision,
        ("python3", "-m", "mindie_agent.profiler", *analysis_args),
        env_overrides=env_overrides,
        require_json_summary=True,
        remote_runner=remote_runner,
    )
    return receipt, decision.target_host or host
