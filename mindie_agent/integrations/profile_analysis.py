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
from argparse import Namespace
from collections.abc import Mapping, Sequence
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, TextIO

from mindie_agent.core.dfx_trace import dfx_child_env
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError, OutcomeState
from mindie_agent.offload.api import OffloadPolicy, OffloadReceipt, WorkloadTier
from mindie_agent.offload.router import RemoteHostCandidate, route_workload

if TYPE_CHECKING:
    from mindie_agent.offload.executor import RemoteRunnerFn

_REMOTE_RETURN_BYTES = 35_840
_CLI_TIMEOUT_S = 265.0  # Leave 15 seconds for worker cleanup inside the 280-second T2 deadline.


def run_inplace_profile_analysis(
    trace_dir: str | Path,
    *,
    host: str | None = None,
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
    from mindie_agent.core.task_target import resolve_task_target
    from mindie_agent.profiler.cli.workflow_analysis import (
        MAX_ANALYSIS_RETURN_BYTES,
        ROLLUP_PREVIEWS,
        bounded_analysis_json,
    )

    host = resolve_task_target(host) or "local"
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
        message: str | None = stderr.getvalue().strip()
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


def _data_paths(command: str, options: Namespace) -> list[str]:
    if command == "export-raw":
        return [options.root]
    if command == "sql":
        return [path for path in (options.db, options.query_file, options.output) if path]
    if command == "correlate":
        return [path for path in (options.root, options.steps_file, options.output) if path]
    if command == "kernels":
        inputs = [options.manifest] if options.manifest else options.root
        return [*inputs, options.output_dir]
    if command == "compare":
        comparison_paths = (
            *options.positional_reports, options.baseline_summary, options.baseline_root,
            options.baseline_steps_file, options.baseline_scene_file, options.baseline_structure_file,
            options.candidate_summary, options.candidate_root, options.candidate_steps_file,
            options.candidate_scene_file, options.candidate_structure_file, options.guard_reference, options.output,
            *(options.guard_logs or ()),
        )
        return [path for path in comparison_paths if path]
    paths = [options.root]
    if options.output:
        paths.append(options.output)
    if command == "inventory":
        if options.decode_requests:
            paths.append(options.decode_requests)
    else:
        paths.extend(path for path in (
            options.steps_file, options.capture_evidence, options.decode_requests,
            options.graph_task_time, options.graph_op_summary,
            options.sparse_geometry, options.scene_file, options.structure, options.sim_case, options.bindings,
            *options.correlation, *options.module_trace,
        ) if path)
    return paths


def _analysis_receipt(command: str, options: Namespace, receipt: OffloadReceipt) -> Mapping[str, object]:
    from mindie_agent.offload.executor import require_success_json
    from mindie_agent.profiler.analyze.inventory import INVENTORY_SCHEMA

    # Strict comparison has a useful negative answer. Keep its reason and exit code for the caller.
    if (command == "compare" and receipt.exit_code in {ExitCode.DOMAIN_GATE_3, ExitCode.DOMAIN_GATE_4}
            and receipt.outcome is OutcomeState.FAILED and receipt.returned_bytes <= _REMOTE_RETURN_BYTES
            and isinstance(receipt.parsed_json, Mapping)):
        result = receipt.parsed_json
    else:
        result = require_success_json(receipt)
    if command == "export-raw":
        valid = (isinstance(result.get("offline_exported_dirs"), list)
                 and isinstance(result.get("coverage_by_dir"), Mapping)
                 and all(type(result.get(key)) is int for key in ("csv_dir_count", "db_dir_count", "trace_view_dir_count"))
                 and (not options.db_only or result["db_dir_count"] == len(result["coverage_by_dir"]) > 0))
    elif command == "kernels":
        valid = (result.get("db") == str(PurePosixPath(options.output_dir) / "kernels.sqlite")
                 and result.get("failures") == [] and type(result.get("variants")) is int)
    elif command == "sql":
        valid = (set(result) == {"output", "row_count", "row_limit", "elapsed_ms"}
                 and result["output"] == options.output and result["row_limit"] == options.limit
                 and type(result["row_count"]) is int and 0 <= result["row_count"] <= options.limit)
    elif command == "correlate":
        from mindie_agent.profiler.analyze.correlate import CORRELATION_SCHEMA

        valid = (set(result) == {"output", "schema_version", "rank_id", "selected_task_count",
                                 "matched_task_count", "unmatched_ratio", "ambiguous_global_task_ids"}
                 and result["schema_version"] == CORRELATION_SCHEMA and result["output"] == options.output
                 and type(result["matched_task_count"]) is int and type(result["selected_task_count"]) is int
                 and 0 <= result["matched_task_count"] <= result["selected_task_count"])
    elif command == "compare" and options.request_kind is not None:
        service_metrics = {"common_tok_s", "e2e_tok_s", "p95_ttft_ms", "p95_tpot_ms"}
        valid = (result.get("mode") == "client_requests" and result.get("output") == options.output
                 and result.get("status") in ("comparable", "comparable_with_limitations", "not_comparable")
                 and result.get("matched_load") is (receipt.exit_code == ExitCode.OK)
                 and all(isinstance(metrics, Mapping) and set(metrics) == service_metrics
                         and all(value is None or type(value) in (int, float) for value in metrics.values())
                         for metrics in (result.get("baseline_metrics"), result.get("candidate_metrics")))
                 and set(result) <= {"output", "mode", "status", "first_reason", "matched_load", "accuracy",
                                     "baseline_tokens_per_s", "candidate_tokens_per_s", "observed_ratio", "guard",
                                     "baseline_metrics", "candidate_metrics",
                                     "baseline_requests", "candidate_requests", "missing_keys", "extra_keys",
                                     "input_mismatches", "matched_inputs", "length_mismatches", "output_mismatches",
                                     "matched_outputs", "first_output_difference"})
    elif command == "compare":
        valid = (isinstance(result.get("status"), str) and result.get("output") == options.output
                 and set(result) <= {"output", "status", "first_reason", "primary_interval_ms"})
    elif command == "advisor":
        valid = (result.get("output") == options.output and type(result.get("findings_count")) is int
                 and isinstance(result.get("suggestions"), list))
    elif command == "inventory":
        valid = result.get("schema_version") == INVENTORY_SCHEMA and result.get("output") == options.output
    elif not options.output or options.rollup:
        valid = result.get("schema") == "mindie-profile-analysis-rollup/1" and result.get("ok") is True
    else:
        valid = result.get("schema_version") == "mindie-profile-summary/1" and result.get("output") == options.output
    if not valid:
        raise MindieCoreError("Unexpected remote profiler response", error_code="INVALID_PROFILE_RESPONSE")
    return result


def run_analysis_cli(
    argv: tuple[str, ...], host: str, options: Namespace, *, as_json: bool, stdout: TextIO | None,
) -> int:
    """Leave C7 and all input files on the data host. Return only a bounded inventory or analysis receipt."""
    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result, emit_raw_json
    from mindie_agent.profiler.cli.main import _emit_readonly_result

    try:
        if any(not PurePosixPath(path).is_absolute() for path in _data_paths(argv[0], options)):
            raise InputPayloadError("Use absolute input and output paths on the data host")
        receipt, resolved = _execute_remote_analysis(argv, host, _CLI_TIMEOUT_S, _REMOTE_RETURN_BYTES, None, None)
        result = _analysis_receipt(argv[0], options, receipt)
        payload = dict(result, host=resolved, location="remote", zero_raw_pull=True)
        if argv[0] == "inventory" and as_json:
            return _emit_readonly_result(payload, stdout)
        emit_raw_json(payload, stdout=stdout)
        return receipt.exit_code
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=stdout)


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
        command_name=analysis_args[0],
        target=host,
        requires_zero_raw_pull=True,
        max_return_bytes=bounded_return,
        outer_timeout_s=max(30.0, float(timeout_s) + 15.0),
    )
    decision = route_workload(policy, machines=machines)
    op_id = generate_op_id()
    env = {"MINDIE_PROFILER_MAX_RETURN_BYTES": str(bounded_return)}
    if analysis_args[0] != "export-raw":
        # The offline vendor exporter writes DBs and loads torch_npu in its
        # child. Inheriting the SQLite reader's heap cap breaks that import.
        env["MINDIE_PROFILER_READONLY_SQLITE"] = "1"
        env["MINDIE_PROFILER_MAX_RSS_MIB"] = "512"
    env_overrides = tuple(sorted(dfx_child_env(op_id, base_env=env).items()))
    receipt = execute_offloaded(
        policy,
        decision,
        ("python3", "-m", "mindie_agent.profiler", *analysis_args),
        env_overrides=env_overrides,
        require_json_summary=True,
        remote_runner=remote_runner,
    )
    return receipt, decision.target_host or host
