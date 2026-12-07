# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Delegated command schemas and shared Sim CLI result projections."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol, TextIO, TypeAlias, TypeGuard, TypeVar

from mindie_agent.core.cli_kit import (
    SPILL_MAX_SUMMARY_BYTES,
    SPILL_THRESHOLD_BYTES,
    emit_tool_result,
    generic_summarize_payload,
    sanitize_argument_error,
    to_json_compatible,
)
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState, SubmissionState
from mindie_agent.core.redact import redact_json_value, redact_text_local
from mindie_agent.core.result import ToolResult, build_error_result
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_object,
    project_json,
    wire_mapping,
)

from .options import (
    CliSyntaxError,
    CliUsageError,
    SimulationStop,
    disable_output_paths,
    execution_environment,
    validate_output_paths,
)


def structure_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description='Export shared model and operator structure without executing a cost model.')
    parser.add_argument("case", type=Path)
    parser.add_argument("--phase", required=True, choices=("prefill", "decode"))
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--sequences", type=int, default=1)
    parser.add_argument("--scope", choices=("body", "model"), default="model")
    parser.add_argument("--media-tokens-per-sequence", type=int, default=None)
    parser.add_argument("--replicas", type=int, nargs="+",
                        help="Serialize these DP replicas after full-cohort traffic binding")
    parser.add_argument("--draft-prepare", action="store_true",
                        help="Include declared draft cache preparation after model prefill")
    parser.add_argument("--no-body-defaults", dest="apply_body_defaults", action="store_false")
    parser.add_argument("--no-expand-calls", dest="expand_calls", action="store_false")
    parser.add_argument("--output", type=Path)
    return parser


def compare_cohorts_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description='Cohort accuracy verification and simulated-vs-observed cohort comparison.')
    parser.add_argument("case", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    return parser


def scoreboard_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=("Project a profiler native comparison (formal/diagnostic "
                     "tolerance plus source coverage) into the sim scoreboard."))
    parser.add_argument(
        "comparison", type=Path, help="mindie-profiler-native-comparison/1 JSON")
    parser.add_argument("--inventory", type=Path, help="Operator-ledger inventory summary JSON")
    parser.add_argument("--captures", type=Path, help="capture recovery summary JSON")
    parser.add_argument("--captures-manifest", type=Path,
                        help="Capture manifest JSON (resolved runtime versions)")
    parser.add_argument("--ledger", type=Path, help="Operator-identity mapping CSV")
    parser.add_argument("--records", type=Path, help="Capture recovery metadata CSV")
    parser.add_argument("--record-dispositions", type=Path,
                        help="Capture record-disposition CSV")
    parser.add_argument("--record-sources", type=Path,
                        help="Capture record-to-source mapping CSV")
    parser.add_argument("--source-registry", type=Path,
                        help="Capture source registry CSV")
    parser.add_argument("--captures-index", type=Path,
                        help="Capture index CSV")
    parser.add_argument("--source-edges", type=Path,
                        help="declared item -> source_id/path edge JSON")
    parser.add_argument("--label", help="campaign label retained in the report")
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--markdown", type=Path)
    return parser


def bench_packets_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Compile profiler receipts (v1 and v2) into the four maintained MindIE-Sim packets.",
    )
    parser.add_argument("--receipts", nargs="+", required=True, help="One or more raw profiler/bench JSONL receipt files")
    parser.add_argument("--predictions", default=None, help="Frozen accuracy prediction JSON (list or predictions list)")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def diff_campaigns_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="Cross-version diff between two mindie-bench-campaign/1 manifests.")
    add_diff_campaign_arguments(parser)
    return parser


def add_diff_campaign_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline campaign_manifest.json")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate campaign_manifest.json")
    parser.add_argument("--out", "-o", dest="output", type=Path, default=None)


INLINE_LEAF_PARSERS = {
    "structure": structure_parser,
    "compare-cohorts": compare_cohorts_parser,
    "scoreboard": scoreboard_parser,
    "bench-packets": bench_packets_parser,
    "diff-campaigns": diff_campaigns_parser,
}


_SERVING_PLAN_INLINE_BYTES = 13_500
_INLINE_UNRESOLVED_LIMIT = 16
_INLINE_COMPARISON_LIMIT = 3
_RAMP_KEYFRAMES = ("b_prefix_max", "b_goodput_opt", "b_sla_max", "b_vram_max")
_WORKLOAD_SUMMARY_FIELDS = ("profile_id", "isl_p50", "isl_p90", "isl_p99", "osl_p50", "osl_p90", "osl_p99")
_BUDGET_FIELDS = (
    "status", "budget_exceeded", "completed_candidates", "total_candidates",
    "budget_s", "elapsed_s", "c11_active", "best_feasible_so_far", "remediation",
)


_PlainRecord: TypeAlias = dict[str, PlainJsonValue]
_PayloadT = TypeVar("_PayloadT")


def _is_payload_record(payload: _PayloadT) -> TypeGuard[Mapping[str, PlainJsonValue]]:
    # Command producers supply wire values. Keep mappings intact until emission.
    return isinstance(payload, Mapping)


def _is_simulation_stop(exc: Exception) -> TypeGuard[SimulationStop]:
    stop_type: type[Exception] = SimulationStop
    return isinstance(exc, stop_type)


def _require_record(value: _PayloadT) -> _PlainRecord:
    if not isinstance(value, dict):
        raise TypeError("expected a result record")
    record: _PlainRecord = value
    return record


def _json_bytes(payload: PlainJsonValue | Mapping[str, _PayloadT]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _limit_rows(row: _PlainRecord, key: str, limit: int, count_key: str) -> None:
    rows = row.get(key)
    if isinstance(rows, list) and len(rows) > limit:
        row.setdefault(count_key, len(rows) if count_key.endswith("_total") else len(rows) - limit)
        row[key] = rows[:limit]


def _compact_coverage(source: _PlainRecord, full_report_ref: str | None) -> _PlainRecord:
    coverage = dict(source)
    for key in ("unresolved_candidates", "unresolved_intervals"):
        _limit_rows(coverage, key, _INLINE_UNRESOLVED_LIMIT, key + "_total")
    if full_report_ref and coverage != source:
        coverage["full_report_ref"] = full_report_ref
    return coverage


def _compact_plan(source: _PlainRecord, full_report_ref: str | None) -> _PlainRecord:
    raw = _json_bytes(source)
    plan = dict(source)
    coverage = plan.get("coverage_receipt")
    if isinstance(coverage, dict):
        plan["coverage_receipt"] = _compact_coverage(coverage, full_report_ref)
    if len(raw) <= _SERVING_PLAN_INLINE_BYTES:
        return plan

    # S1 keeps the workload identity and distribution summaries.
    workload = plan.pop("workload_distribution", None)
    if isinstance(workload, dict):
        buckets = workload.get("buckets")
        if isinstance(buckets, (list, dict, str, tuple)):
            bucket_count = len(buckets)
        elif buckets:
            raise TypeError("expected workload buckets")
        else:
            bucket_count = 0
        plan["workload_fingerprint"] = {
            **{key: workload[key] for key in _WORKLOAD_SUMMARY_FIELDS if key in workload},
            "dataset_sha256": workload.get("dataset_fingerprint_sha256", workload.get("dataset_sha256")),
            "bucket_count": bucket_count,
            "full_workload_ref": full_report_ref,
        }
    if len(_json_bytes(plan)) <= _SERVING_PLAN_INLINE_BYTES:
        return plan

    # S2 retains the first point and the named concurrency keyframes.
    ramp = plan.get("concurrency_ramp")
    points = ramp.get("points") if isinstance(ramp, dict) else None
    if isinstance(ramp, dict) and isinstance(points, list):
        keep = (1, *(ramp.get(key, plan.get(key)) for key in _RAMP_KEYFRAMES))
        plan["concurrency_ramp"] = {**ramp, "points": [p for p in points if _require_record(p).get("b") in keep]}
    if len(_json_bytes(plan)) <= _SERVING_PLAN_INLINE_BYTES:
        return plan

    _limit_rows(plan, "challenger_comparison", _INLINE_COMPARISON_LIMIT, "omitted_challengers")
    if len(_json_bytes(plan)) <= _SERVING_PLAN_INLINE_BYTES:
        return plan

    for key in ("framework_capability_gaps", "feature_viabilities"):
        _limit_rows(plan, key, _INLINE_COMPARISON_LIMIT, f"omitted_{key}_count")
    plan["full_report_ref"] = full_report_ref
    if len(_json_bytes(plan)) <= _SERVING_PLAN_INLINE_BYTES:
        return plan
    return {
        "schema": source.get("schema"),
        "winner_origin_sha256": source.get("winner_origin_sha256"),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "full_report_ref": full_report_ref,
        "truncated": True,
        "remediation": "Use --output to publish the full result.",
    }


def _compact_payload(data: _PlainRecord, artifact_path: str | None) -> None:
    coverage = data.get("coverage_receipt")
    if isinstance(coverage, dict):
        data["coverage_receipt"] = _compact_coverage(coverage, artifact_path)
    plan = data.get("serving_plan")
    if isinstance(plan, dict):
        data["serving_plan"] = _compact_plan(plan, artifact_path)


def _result_payload(payload: _PayloadT, domain: str, artifact_path: str | None, *, read_only: bool) -> _PlainRecord:
    converted: PlainJsonValue = to_json_compatible(payload)
    data: _PlainRecord = dict(converted) if isinstance(converted, dict) else {"result": converted}
    data["domain_outcome"] = domain
    if read_only:
        data["artifact_availability"] = "not_published_stdout_only"
    if domain != "ok" or read_only:
        data = _require_record(redact_json_value(data))
    if read_only or artifact_path is not None:
        _compact_payload(data, artifact_path)
    _json_bytes(data)
    return data


def _summary(payload: _PlainRecord) -> _PlainRecord:
    summary: _PlainRecord = {key: payload[key] for key in (
        "schema", "schema_version", "command", "status", "ok", "feasible", "domain_outcome",
        "coverage_receipt", "infeasible_receipt", "artifact_availability", "artifact_set",
        "artifact_retention_class", "serving_plan", "model", "hardware", "num_devices", "deployment_mode",
        "summary", "dfx_stage_timings_ms",
    ) if key in payload}
    summarize: Callable[[_PlainRecord], tuple[_PlainRecord, tuple[str, ...]]] = generic_summarize_payload
    if not {"recommended_deployment", "serving_plan", "candidates", "ratios", "scenarios"} & payload.keys():
        combined: _PlainRecord = {**summary, **payload}
        return summarize(combined)[0]
    recommendation = payload.get("recommended_deployment")
    if _is_payload_record(recommendation):
        summary["recommended_deployment"] = {
            key: value for key, value in recommendation.items() if key not in {"runner_ups", "candidates"}
        }
    _compact_payload(summary, None)
    for key in ("rows", "candidates", "ratios"):
        rows = payload.get(key)
        if isinstance(rows, list):
            summary[key] = []
            summary[key + "_total"] = len(rows)
    scenarios = payload.get("scenarios")
    if isinstance(scenarios, list):
        fields = ("scenario_id", "feasible", "capacity_feasible", "b_feasible", "step_ms_feasible", "tps_feasible")
        summary["scenarios"] = [
            {key: row[key] for key in fields if key in row}
            for item in scenarios[:_INLINE_UNRESOLVED_LIMIT]
            for row in (_require_record(item),)
        ]
        summary["scenarios_total"] = len(scenarios)
    plan = summary.get("serving_plan")
    if len(_json_bytes(summary)) > SPILL_MAX_SUMMARY_BYTES and isinstance(plan, dict):
        summary["serving_plan"] = {
            key: plan[key] for key in ("schema", "winner_origin_sha256", "full_report_ref", "kpi_receipt")
            if key in plan
        }
    if len(_json_bytes(summary)) > SPILL_THRESHOLD_BYTES // 2 and "coverage_receipt" in summary:
        coverage = summary["coverage_receipt"]
        if _is_payload_record(coverage):
            summary["coverage_receipt"] = {
                key: value for key, value in coverage.items()
                if key not in {"unresolved_candidates", "unresolved_intervals", "best_feasible_so_far"}
            }
    if len(_json_bytes(summary)) > SPILL_MAX_SUMMARY_BYTES:
        return summarize(summary)[0]
    return summary


def _domain_outcome(payload: _PayloadT) -> str:
    if not _is_payload_record(payload):
        return "ok"
    domain = payload.get("domain_outcome")
    if domain in ("infeasible", "partial"):
        return domain
    status = payload.get("status")
    if payload.get("budget_exceeded") or status in ("partial", "partial_budget_exceeded"):
        return "partial"
    if payload.get("schema") == "mindie-sim.sku-comparison/1":
        rows = payload["skus"]
        if rows and isinstance(rows, (list, tuple)) and all(_require_record(row)["fits_hbm"] is False for row in rows):
            return "infeasible"
    if payload.get("feasible") is False or status == "infeasible":
        return "infeasible"
    return "ok"


def _emit_payload(
    payload: _PayloadT, *, as_json: bool, read_only: bool,
    forced_exit: ExitCode | None = None, artifact_path: str | Path | None = None,
) -> int:
    domain = _domain_outcome(payload)
    code = ExitCode.OK
    error_code: str | None = None
    if _is_payload_record(payload):
        record: Mapping[str, PlainJsonValue] = payload
        if domain == "infeasible" and record.get("schema") == "mindie-sim.sku-comparison/1":
            record = {**record, "hbm_feasible": False}
        raw_code = record.get("error_code")
        if isinstance(raw_code, str):
            error_code = raw_code
        if domain != "ok":
            code = ExitCode.DOMAIN_GATE_3
            if domain == "infeasible" and not _is_payload_record(record.get("infeasible_receipt")):
                reason = record.get("limiting_constraint")
                if not reason:
                    reason = "hbm_capacity_oom" if record.get("hbm_feasible") is False else "no_feasible_configuration"
                if not isinstance(reason, str):
                    raise TypeError("expected a limiting constraint string")
                error_code = error_code or (
                    "SIM_INFEASIBLE_HBM_OOM" if "oom" in reason or "hbm" in reason else "SIM_NO_ADMISSIBLE_PLACEMENT"
                )
                record = {**record, "infeasible_receipt": {"reason": reason}}
            elif domain == "partial":
                if not _is_payload_record(record.get("coverage_receipt")):
                    coverage = {key: record[key] for key in _BUDGET_FIELDS if key in record}
                    record = {**record, "coverage_receipt": coverage}
                error_code = error_code or (
                    "SIM_BUDGET_EXHAUSTED" if record.get("budget_exceeded") else "SIM_UNRESOLVED_TAIL"
                )
            error_code = error_code or "SIM_NO_ADMISSIBLE_PLACEMENT"
        elif record.get("status") == "local_compute_insufficient":
            domain, code = "runtime_error", ExitCode.DOMAIN_GATE_3
        elif record.get("status") == "failed" or (
            record.get("ok") is False and record.get("command") not in ("doctor", "remote-guide")
        ):
            code = ExitCode.RUNTIME_ERROR
        emitted: _PayloadT | Mapping[str, PlainJsonValue] = record
    else:
        emitted = payload
    code = forced_exit or code
    if code == ExitCode.USAGE_ERROR:
        domain, error_code = "usage_error", error_code or "INVALID_ARGUMENTS"
    elif code == ExitCode.RUNTIME_ERROR:
        domain, error_code = "runtime_error", error_code or "SIM_EXECUTION_FAILED"
    elif code == ExitCode.DOMAIN_GATE_4:
        domain = "runtime_error"
    if not as_json and code == ExitCode.OK:
        if artifact_path is None:
            print(json.dumps(emitted, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if artifact_path is not None and _is_payload_record(emitted):
        emitted = {**emitted, "artifact_retention_class": "user_deliverable_immutable"}
    result = ToolResult(
        op_id=generate_op_id(), submission=SubmissionState.NOT_SENT,
        outcome=OutcomeState.SUCCEEDED if code == ExitCode.OK else OutcomeState.FAILED,
        is_error=code != ExitCode.OK, exit_code=code, error_code=error_code,
        message=(_outcome_message(emitted, domain)
                 if code != ExitCode.OK and _is_payload_record(emitted) else None),
        payload=_result_payload(emitted, domain, str(artifact_path) if artifact_path is not None else None, read_only=read_only),
        reportable=False,
    )
    return emit_tool_result(result, as_json=as_json, read_only=read_only, artifact_path=artifact_path,
                            summary_builder=_summary)


def _outcome_message(payload: Mapping[str, PlainJsonValue], domain: str) -> str:
    if payload.get("error_code") == "SIM_INFEASIBLE_SLA":
        deployment = payload.get("deployment_outcome")
        if _is_payload_record(deployment) and "sla_dimensions" in deployment:
            dimensions = deployment["sla_dimensions"]
            if not isinstance(dimensions, (list, tuple)):
                raise TypeError("expected SLA dimensions")
            failed = []
            for item in dimensions:
                if not _is_payload_record(item):
                    raise TypeError("expected an SLA dimension record")
                if item["status"] != "FAIL":
                    continue
                observed, target = item["observed"], item["target"]
                if observed is not None and target is not None:
                    failed.append(f"{item['metric']} predicted {observed} ms (target {target:g} ms)")
            if failed:
                return ", ".join(failed)
    return str(payload.get("message") or payload.get("status") or domain)


class _ExceptionResultReplacement(Protocol):
    def __call__(
        self, result: ToolResult[None], /, *, error_code: str | None, payload: _PlainRecord,
    ) -> ToolResult[None]: ...


def _emit_exception(
    exc: BaseException, *, as_json: bool, error_code: str | None = None, stdout: TextIO | None = None,
) -> int:
    if isinstance(exc, (CliSyntaxError, CliUsageError, ValueError, FileNotFoundError)):
        message = str(exc)
        error_code = error_code or ("UNKNOWN_SUBCOMMAND" if message.startswith("argument command: invalid choice")
                                    else "INVALID_ARGUMENTS")
        message = sanitize_argument_error(message) if isinstance(exc, CliSyntaxError) else redact_text_local(message)
        exc = MindieCoreError(message, error_code=error_code,
                              exit_code=ExitCode.USAGE_ERROR, reportable=False)
    result = build_error_result(exc, op_id=generate_op_id())
    domain = {ExitCode.USAGE_ERROR: "usage_error", ExitCode.CANCELLED: "cancelled"}.get(
        result.exit_code, "runtime_error",
    )
    replace_result: _ExceptionResultReplacement = replace
    error_result = replace_result(
        result, error_code=error_code or result.error_code, payload={"domain_outcome": domain},
    )
    return emit_tool_result(error_result, as_json=as_json, read_only=True, stdout=stdout)


class _StandaloneArguments(Protocol):
    stdout_only: bool
    quiet: bool
    output: str | Path | None


class _ParserFactory(Protocol):
    def __call__(self, *, prog: str, description: str = ...) -> argparse.ArgumentParser: ...


def run_standalone(
    parser: argparse.ArgumentParser, argv: Sequence[str],
    execute: Callable[[argparse.Namespace], dict[str, _PayloadT]],
) -> int:
    """Run a delegated entrypoint through the shared Sim result ABI."""
    from mindie_agent.sim.optimization.framework_solver import SolveBudgetExhausted

    args = list(argv)
    stdout_only = "--stdout-only" in args
    as_json = "--json" in args or stdout_only
    args = [arg for arg in args if arg != "--json"]
    try:
        namespace = parser.parse_args(args)
        options: _StandaloneArguments = namespace
        stdout_only = options.stdout_only if "stdout_only" in namespace else False
        quiet = options.quiet if "quiet" in namespace else False
        with execution_environment(stdout_only=stdout_only, quiet=quiet):
            if stdout_only:
                disable_output_paths(namespace)
            validate_output_paths(namespace)
            payload = execute(namespace)
        markdown = payload.pop("_stdout_markdown", None)
        output = options.output if "output" in namespace else None
        if output:
            from mindie_agent.core.io import atomic_write_bytes

            atomic_write_bytes(output, _json_bytes(payload) + b"\n")
        if markdown and not as_json and _domain_outcome(payload) == "ok":
            print(markdown, end="")
            return 0
        return _emit_payload(payload, as_json=as_json, read_only=stdout_only, artifact_path=output)
    except SystemExit as exc:
        return int(exc.code or 0)
    except KeyboardInterrupt as exc:
        return _emit_exception(exc, as_json=as_json, error_code="INTERRUPTED")
    except Exception as exc:
        if _is_simulation_stop(exc):
            stopped = plain_json_object(wire_mapping(project_json(exc.payload), "simulation_stop_payload"))
            return _emit_payload(stopped, as_json=as_json, read_only=stdout_only)
        if isinstance(exc, SolveBudgetExhausted):
            return _emit_payload(exc.payload, as_json=as_json, read_only=stdout_only)
        return _emit_exception(exc, as_json=as_json)
