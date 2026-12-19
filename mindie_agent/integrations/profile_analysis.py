# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Place profiler analysis and return bounded in-place analysis rollups."""

from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, TextIO

from mindie_agent.coord.api import LeaseReceipt
from mindie_agent.core.dfx_trace import dfx_child_env
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError, OutcomeState
from mindie_agent.offload.api import OffloadDecision, OffloadPolicy, OffloadReceipt, WorkloadTier
from mindie_agent.offload.router import RemoteHostCandidate, route_workload

if TYPE_CHECKING:
    from mindie_agent.offload.executor import GoGatedFn, PrepareGatedFn, RemoteRunnerFn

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
    if command == "op-pipe":
        # Note: --lease-file is a coordinator-local receipt file validated before T3 submission,
        # NOT a remote data-host path (it is forwarded remotely as validated --lease-json).
        op_pipe_paths = (
            options.biu_db,
            options.profile_dir,
            options.biu_timeline,
            options.npu_rep,
            options.ablation_json,
            options.cycle_ring,
            options.cycle_meta,
            options.provenance,
            options.binary,
            options.output,
            options.output_dir,
        )
        return [path for path in op_pipe_paths if path]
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
    from mindie_agent.contracts.op_pipe import OP_PIPE_RECEIPT_SCHEMA, OP_PIPE_SCHEMA
    from mindie_agent.offload.executor import require_success_json
    from mindie_agent.profiler.analyze.inventory import INVENTORY_SCHEMA

    if command == "op-pipe":
        if receipt.returned_bytes > _REMOTE_RETURN_BYTES or receipt.spill is not None:
            raise MindieCoreError(
                f"Remote op-pipe response exceeded {_REMOTE_RETURN_BYTES} byte return cap",
                error_code="REMOTE_OUTPUT_LIMIT_EXCEEDED",
            )
        expected_output = options.output
        expected_output_dir = options.output_dir
        collect_mode = options.collect
        if collect_mode is not None and receipt.decision.tier is WorkloadTier.T3:
            if (
                receipt.outcome is not OutcomeState.SUCCEEDED
                or receipt.exit_code != 0
                or not receipt.remote_job_id
            ):
                raise MindieCoreError(
                    receipt.error_message or "Remote T3 op-pipe collection submission failed",
                    error_code=receipt.error_code or "REMOTE_T3_SUBMISSION_FAILED",
                    exit_code=ExitCode.RUNTIME_ERROR,
                )
            inj = receipt.decision.lease_injection
            return {
                "schema_version": OP_PIPE_RECEIPT_SCHEMA,
                "report_schema_version": OP_PIPE_SCHEMA,
                "mode": "collect",
                "submitted": True,
                "remote_job_id": receipt.remote_job_id,
                "lease_id": inj.lease_id if inj is not None else None,
                "output": expected_output,
                "output_dir": expected_output_dir,
                "verdict": "pass",
                "ok": True,
            }
        if (
            receipt.exit_code in {ExitCode.DOMAIN_GATE_3, ExitCode.PRECONDITION_DENIED}
            and receipt.outcome is OutcomeState.FAILED
            and isinstance(receipt.parsed_json, Mapping)
        ):
            result = receipt.parsed_json
        else:
            result = require_success_json(receipt)
        expected_mode = "collect" if collect_mode is not None else "analyze"
        raw_leak_keys = {"biu_perf", "npu_rep", "cycle_ring", "pipe_ablation", "collection"}
        valid = (
            result.get("schema_version") == OP_PIPE_RECEIPT_SCHEMA
            and result.get("report_schema_version") == OP_PIPE_SCHEMA
            and result.get("mode") == expected_mode
            and result.get("output") == expected_output
            and (expected_output_dir is None or result.get("output_dir") == expected_output_dir)
            and result.get("verdict") in ("pass", "attribution_unknown", "tool_unavailable", "fail")
            and type(result.get("ok")) is bool
            and result["ok"] is (receipt.exit_code == ExitCode.OK)
            and not (set(result) & raw_leak_keys)
        )
        if not valid:
            raise MindieCoreError("Unexpected remote op-pipe response", error_code="INVALID_PROFILE_RESPONSE")
        return result

    # Strict comparison has a useful negative answer. Keep its reason and exit code for the caller.
    if (command == "compare" and receipt.exit_code in {ExitCode.DOMAIN_GATE_3, ExitCode.DOMAIN_GATE_4}
            and receipt.outcome is OutcomeState.FAILED and receipt.returned_bytes <= _REMOTE_RETURN_BYTES
            and isinstance(receipt.parsed_json, Mapping)):
        result = receipt.parsed_json
    else:
        result = require_success_json(receipt)
    if command == "export-raw":
        coverage = result.get("coverage_by_dir")
        valid = (isinstance(result.get("offline_exported_dirs"), list)
                 and isinstance(coverage, Mapping)
                 and all(type(result.get(key)) is int for key in ("csv_dir_count", "db_dir_count", "trace_view_dir_count"))
                 and (not options.db_only or result["db_dir_count"] == len(coverage) > 0))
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
        if argv[0] == "op-pipe" and options.collect is not None:
            lease_input = options.lease_json or options.lease_file
            receipt, resolved = _execute_remote_op_pipe_collect(
                argv,
                host,
                _CLI_TIMEOUT_S,
                _REMOTE_RETURN_BYTES,
                None,
                lease_receipt=lease_input,
            )
        else:
            receipt, resolved = _execute_remote_analysis(argv, host, _CLI_TIMEOUT_S, _REMOTE_RETURN_BYTES, None, None)
        result = _analysis_receipt(argv[0], options, receipt)
        payload = dict(result, host=resolved, location="remote", zero_raw_pull=True)
        if argv[0] == "inventory" and as_json:
            return _emit_readonly_result(payload, stdout)
        emit_raw_json(payload, stdout=stdout)
        return receipt.exit_code
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=stdout)


def _load_lease_receipt_source(source: str | Path) -> Mapping[str, object]:
    if isinstance(source, str) and source.strip().startswith("{"):
        try:
            loaded = json.loads(source.strip().lstrip("\ufeff"))
        except ValueError as exc:
            raise MindieCoreError(
                f"Malformed lease receipt JSON: {exc}",
                error_code="INVALID_LEASE_RECEIPT",
                exit_code=ExitCode.USAGE_ERROR,
            ) from exc
        if not isinstance(loaded, Mapping):
            raise MindieCoreError(
                "Lease receipt JSON must be an object",
                error_code="INVALID_LEASE_RECEIPT",
                exit_code=ExitCode.USAGE_ERROR,
            )
        return loaded
    path = Path(source).resolve(strict=True)
    bounded = safe_read_bounded(path, root=path.parent, max_bytes=1 << 20)
    if bounded.truncated:
        raise MindieCoreError(
            f"Lease receipt file {path} exceeds 1 MiB limit",
            error_code="INVALID_LEASE_RECEIPT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    loaded = json.loads(bounded.data.decode("utf-8-sig"))
    if not isinstance(loaded, Mapping):
        raise MindieCoreError(
            f"Lease receipt file {path} must contain a JSON object",
            error_code="INVALID_LEASE_RECEIPT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    return loaded


def _decode_source_lease_receipt(
    lease_receipt: LeaseReceipt | Mapping[str, object] | str | Path | None,
) -> Mapping[str, object] | None:
    """Decode and unwrap the validated source lease receipt mapping (raw, JSON string, file path, or envelope)."""
    if lease_receipt is None:
        return None
    if isinstance(lease_receipt, LeaseReceipt):
        raw: Mapping[str, object] = lease_receipt.to_receipt_dict()
    elif isinstance(lease_receipt, Mapping):
        raw = lease_receipt
    else:
        raw = _load_lease_receipt_source(lease_receipt)

    cur: Mapping[str, object] = raw
    payload_obj = cur.get("payload")
    if cur.get("schema") == "mindie.result/1" and isinstance(payload_obj, Mapping):
        cur = payload_obj
    receipt_obj = cur.get("receipt")
    if cur.get("schema_version") != "mindie-lease-receipt/1" and isinstance(receipt_obj, Mapping):
        cur = receipt_obj
    return cur


def _serialize_lease_injection(
    decision: OffloadDecision,
    *,
    lease_receipt: LeaseReceipt | Mapping[str, object] | str | Path | None = None,
) -> str:
    inj = decision.lease_injection
    if inj is None:
        raise MindieCoreError(
            "T3 op-pipe collection decision missing validated lease injection",
            error_code="MISSING_LEASE_RECEIPT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    raw_receipt = _decode_source_lease_receipt(lease_receipt)
    if raw_receipt is None:
        raise MindieCoreError(
            "T3 op-pipe collection forwarding requires the validated source lease receipt with expires_at",
            error_code="MISSING_LEASE_EXPIRY",
            exit_code=ExitCode.USAGE_ERROR,
        )
    raw_expires = raw_receipt.get("expires_at")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        raise MindieCoreError(
            "T3 op-pipe collection lease receipt missing mandatory ISO-8601 expires_at timestamp",
            error_code="MISSING_LEASE_EXPIRY",
            exit_code=ExitCode.USAGE_ERROR,
        )
    expires_at = raw_expires.strip()
    try:
        expires_dt = datetime.fromisoformat(expires_at)
    except ValueError as exc:
        raise MindieCoreError(
            f"T3 op-pipe collection lease receipt has invalid expires_at {expires_at!r}",
            error_code="INVALID_LEASE_RECEIPT",
            exit_code=ExitCode.USAGE_ERROR,
        ) from exc
    if expires_dt.tzinfo is None or expires_dt <= datetime.now(UTC):
        raise MindieCoreError(
            f"T3 op-pipe collection lease receipt expired or lacks timezone ({expires_at!r})",
            error_code="LEASE_EXPIRED",
            exit_code=ExitCode.USAGE_ERROR,
        )

    if raw_receipt.get("receipt_unconfirmed") is True:
        raise MindieCoreError(
            "T3 op-pipe collection lease receipt is unconfirmed",
            error_code="INVALID_LEASE_RECEIPT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    if raw_receipt.get("resources_released") is True:
        raise MindieCoreError(
            "T3 op-pipe collection lease resources were already released",
            error_code="LEASE_NOT_ACTIVE",
            exit_code=ExitCode.USAGE_ERROR,
        )
    raw_state = raw_receipt.get("state")
    if raw_state is not None and str(raw_state).strip().lower() != "active":
        raise MindieCoreError(
            f"T3 op-pipe collection lease receipt state is {raw_state!r}, expected 'active'",
            error_code="LEASE_NOT_ACTIVE",
            exit_code=ExitCode.USAGE_ERROR,
        )
    state_str = str(raw_state).strip().lower() if isinstance(raw_state, str) and raw_state.strip() else "active"

    raw_lease_id = str(raw_receipt.get("lease_id") or "").strip()
    if raw_lease_id and raw_lease_id != inj.lease_id:
        raise MindieCoreError(
            f"Source lease receipt lease_id {raw_lease_id!r} disagrees with decision {inj.lease_id!r}",
            error_code="LEASE_RECEIPT_CONFLICT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    raw_epoch = raw_receipt.get("coordination_epoch")
    if raw_epoch is not None and str(raw_epoch).strip() != str(inj.coordination_epoch).strip():
        raise MindieCoreError(
            f"Source lease receipt coordination_epoch {raw_epoch!r} disagrees with decision {inj.coordination_epoch!r}",
            error_code="LEASE_RECEIPT_CONFLICT",
            exit_code=ExitCode.USAGE_ERROR,
        )
    raw_host = str(raw_receipt.get("host_alias") or raw_receipt.get("host") or "").strip()
    if raw_host and raw_host != inj.host:
        raise MindieCoreError(
            f"Source lease receipt host {raw_host!r} disagrees with decision {inj.host!r}",
            error_code="LEASE_RECEIPT_CONFLICT",
            exit_code=ExitCode.USAGE_ERROR,
        )

    payload: dict[str, str | int | bool | list[int]] = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": inj.lease_id,
        "fence_token": inj.fence_token,
        "coordination_epoch": inj.coordination_epoch,
        "host": inj.host,
        "allowed_phy_ids": list(inj.allowed_phy_ids),
        "devices": list(inj.allowed_phy_ids),
        "ascend_rt_visible_devices": inj.ascend_rt_visible_devices,
        "expires_at": expires_at,
        "state": state_str,
        "resources_released": False,
    }
    raw_host_alias = raw_receipt.get("host_alias")
    if isinstance(raw_host_alias, str) and raw_host_alias.strip():
        payload["host_alias"] = raw_host_alias.strip()
    if inj.container is not None:
        payload["container"] = inj.container
    raw_mode = raw_receipt.get("mode")
    if isinstance(raw_mode, str) and raw_mode.strip():
        payload["mode"] = raw_mode.strip()
    raw_fault_iso = raw_receipt.get("fault_isolated")
    if type(raw_fault_iso) is bool:
        payload["fault_isolated"] = raw_fault_iso
    raw_owner = raw_receipt.get("owner")
    if isinstance(raw_owner, str) and raw_owner.strip():
        payload["owner"] = raw_owner.strip()
    if inj.local_rank is not None:
        payload["local_rank"] = inj.local_rank
    if inj.master_addr is not None:
        payload["master_addr"] = inj.master_addr
    if inj.master_port is not None:
        payload["master_port"] = inj.master_port
    if inj.nnodes > 1:
        payload["nnodes"] = inj.nnodes
        payload["node_rank"] = inj.node_rank
        payload["nproc_per_node"] = inj.nproc_per_node
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _rewrite_remote_collect_args(collect_args: tuple[str, ...], lease_json_str: str) -> tuple[str, ...]:
    """Replace coordinator-local --lease-file with validated inline --lease-json before '--'."""
    sep = collect_args.index("--") if "--" in collect_args else len(collect_args)
    head = collect_args[:sep]
    tail = collect_args[sep:]
    cleaned: list[str] = []
    idx = 0
    while idx < len(head):
        tok = head[idx]
        if tok in {"--lease-file", "--lease-json"}:
            idx += 2
            continue
        if tok.startswith(("--lease-file=", "--lease-json=")):
            idx += 1
            continue
        cleaned.append(tok)
        idx += 1
    cleaned.extend(["--lease-json", lease_json_str])
    return tuple(cleaned) + tail


def _execute_remote_op_pipe_collect(
    collect_args: tuple[str, ...],
    host: str,
    timeout_s: float,
    bounded_return: int,
    machines: Sequence[RemoteHostCandidate] | Mapping[str, object] | None,
    *,
    lease_receipt: Mapping[str, object] | str | Path | None = None,
    prepare_fn: PrepareGatedFn | None = None,
    go_fn: GoGatedFn | None = None,
) -> tuple[OffloadReceipt, str]:
    """Run active ``op-pipe --collect`` on a leased T3 target isolated from read-only T2 analysis."""
    from mindie_agent.offload.executor import execute_offloaded

    policy = OffloadPolicy(
        tier=WorkloadTier.T3,
        command_domain="profiler",
        command_name="op-pipe-collect",
        target=host,
        requires_npu_lease=True,
        requires_zero_raw_pull=True,
        max_return_bytes=bounded_return,
        outer_timeout_s=max(30.0, float(timeout_s) + 15.0),
    )
    decision = route_workload(policy, machines=machines, lease_receipt=lease_receipt)
    req_target = host.strip()
    if req_target and req_target != "auto":
        req_host, _, req_container = req_target.partition("/")
        if decision.target_host != req_host:
            raise MindieCoreError(
                f"Lease host {decision.target_host!r} does not match explicit --target {req_target!r}",
                error_code="LEASE_TARGET_HOST_MISMATCH",
                exit_code=ExitCode.USAGE_ERROR,
            )
        if req_container and decision.target_container != req_container:
            raise MindieCoreError(
                f"Lease container {decision.target_container!r} does not match explicit --target {req_target!r}",
                error_code="LEASE_TARGET_HOST_MISMATCH",
                exit_code=ExitCode.USAGE_ERROR,
            )
    forwarded_args = _rewrite_remote_collect_args(
        collect_args,
        _serialize_lease_injection(decision, lease_receipt=lease_receipt),
    )
    op_id = generate_op_id()
    env = {"MINDIE_PROFILER_MAX_RETURN_BYTES": str(bounded_return)}
    if decision.target_host:
        env["MINDIE_TARGET_HOST"] = decision.target_host
    if decision.target_container:
        env["MINDIE_TARGET_CONTAINER"] = decision.target_container
    env_overrides = tuple(sorted(dfx_child_env(op_id, base_env=env).items()))
    receipt = execute_offloaded(
        policy,
        decision,
        ("python3", "-m", "mindie_agent.profiler", *forwarded_args),
        env_overrides=env_overrides,
        prepare_fn=prepare_fn,
        go_fn=go_fn,
    )
    return receipt, decision.target_host or host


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
