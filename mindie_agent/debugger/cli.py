# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-torch control-plane CLI for `mindie-agent debug {decode-code, triage, slim-moe, compare-traces, watch}`.

[Role] Dispatch control-plane debugging subcommands on `core/cli_kit.py` with strictly zero
`torch`/`torch_npu` imports, canonical `mindie.result/1` envelopes, bounded 4 MiB `--stdin`
streaming (`PERF-028`), and safe Windows `pythonw.exe` (`sys.stdin is None`) guards.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports anywhere in this module.
- Uses `core/cli_kit.py` (`AgentArgumentParser`, `--schema`, `--input-file`, `emit_tool_result`,
  `emit_error_result`) with zero raw stderr under `--json`.
- Unified exit codes `{0, 1, 2, 3, 4, 10, 11, 130}`: `0`=success, `2`=usage/validation/conflicting
  flags, `3`=domain gate (`UnsupportedExpertLayoutError`, `TraceSizeLimitExceededError`), `1`=I/O error.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure thin CLI dispatch.
[Side-Effect Policy] Writes to stdout/stderr (plus caller-specified `--output` / `slim-moe` output dir).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

from mindie_agent.core.cli_kit import (
    EXIT_USAGE_ERROR,
    AgentArgumentParser,
    InputPayloadError,
    apply_input_file_defaults,
    emit_error_result,
    emit_tool_result,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    scan_cli_modes,
    to_json_compatible,
    write_parser_schema,
)
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult
from mindie_agent.debugger.api import ErrorCodeDecodeResult, TriageReport
from mindie_agent.debugger.error_codes import decode_cann_error_code
from mindie_agent.debugger.slim_moe import (
    SlimMoeReport,
    UnsupportedExpertLayoutError,
    slim_moe_checkpoint,
)
from mindie_agent.debugger.trace_compare import (
    TraceCompareReport,
    TraceSizeLimitExceededError,
    WatchSummaryReport,
    compare_traces_json,
    summarize_watch_json,
)
from mindie_agent.debugger.triage import (
    DEFAULT_LATEST_FILES,
    DEFAULT_WINDOW_SEC,
    MAX_STDIN_BYTES,
    audit_proc_pid,
    redact_triage_report,
    triage_ascend_plog,
    triage_bounded_stream,
    verify_triage_payload_contract,
)

__all__ = (
    "cmd_compare_traces",
    "cmd_decode_code",
    "cmd_slim_moe",
    "cmd_triage",
    "cmd_watch",
    "main",
)


def _format_decode_text(result: ErrorCodeDecodeResult) -> str:
    lines = [
        f"{result.normalized_code or result.code} [{result.subsystem}] "
        f"(recognized={result.recognized}, documented={result.documented})",
        f"  summary: {result.summary}",
    ]
    if result.next_actions:
        lines.append("  next_actions:")
        for action in result.next_actions:
            lines.append(f"    - {action}")
    return "\n".join(lines) + "\n"


def _format_triage_text(report: TriageReport) -> str:
    lines = [
        f"triage: status={report.status} files={report.files_scanned} bytes={report.bytes_scanned}",
        (
            f"  root_cause={report.root_cause_category} code={report.root_cause_code} "
            f"rank={report.root_cause_rank} domain={report.domain}"
        ),
    ]
    for ev in report.top_events[:5]:
        lines.append(
            f"  [{ev.severity.upper()}] {ev.category} ({ev.source_file}:{ev.line_number}): {ev.summary}"
        )
    if report.proc_audit is not None:
        pa = report.proc_audit
        lines.append(
            f"  proc_audit: pid={pa.pid} ascend_env={len(pa.ascend_env)} "
            f"libs={len(pa.loaded_ascend_libs)} warnings={len(pa.env_drift_warnings)}"
        )
        for warn in pa.env_drift_warnings:
            lines.append(f"    [WARN] {warn}")
    if report.next_actions:
        lines.append("  next_actions:")
        for action in report.next_actions:
            lines.append(f"    - {action}")
    if report.remote_execution_guide:
        lines.append(report.remote_execution_guide)
    return "\n".join(lines) + "\n"


def _format_slim_text(report: SlimMoeReport) -> str:
    return (
        f"slim-moe: {report.input_dir} -> {report.output_dir}\n"
        f"  experts: {report.original_routed_experts} -> {report.target_routed_experts}\n"
        f"  shards: {report.shards_written}/{report.shards_processed} "
        f"tensors: kept={report.tensors_kept} sliced={report.tensors_sliced} dropped={report.tensors_dropped}\n"
        f"  bytes: {report.original_weight_bytes} -> {report.output_weight_bytes}\n"
    )


def _format_compare_text(report: TraceCompareReport) -> str:
    return (
        f"compare-traces: status={report.status} compared={report.total_compared} "
        f"diverged={report.diverged_count}\n"
        f"  first_divergent={report.first_divergent_name} ({report.first_divergent_issue})\n"
        f"  max_delta={report.max_delta} median_delta={report.median_delta}\n"
    )


def _format_watch_text(report: WatchSummaryReport) -> str:
    return (
        f"watch: records={report.total_records} nonfinite={report.nonfinite_records} "
        f"first_bad={report.first_bad_name}@{report.first_bad_step} ({report.first_bad_issue})\n"
    )


def _build_decode_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug decode-code",
        description="Decode Ascend CANN / RTS error codes in O(1) time (zero torch).",
    )
    parser.add_argument(
        "code",
        nargs="?",
        default=None,
        help="CANN (e.g. EZ9999, EL0004) or RTS (e.g. 507015) error code.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


class _TriageArgumentParser(AgentArgumentParser):
    def parse_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        argv = list(sys.argv[1:] if args is None else args)
        ns = super().parse_args(argv, namespace)
        try:
            if ns.input_file is not None:
                apply_input_file_defaults(self, ns, ns.input_file, cli_argv=argv)
                ns.input_file = None  # Defaults are resolved here for both triage entry points.
            sources = [
                label
                for label, present in (
                    ("--stdin", ns.stdin),
                    ("--text", ns.text is not None),
                    ("positional target", ns.target is not None),
                    ("--file", ns.files),
                    ("--root", ns.root is not None),
                )
                if present
            ]
            if len(sources) > 1 and (ns.stdin or ns.text is not None):
                raise InputPayloadError(
                    f"Conflicting triage log sources: {', '.join(sources)}.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Use --stdin or --text alone, or supply a log path.",
                )
        except InputPayloadError as exc:
            as_json = bool(ns.as_json or scan_cli_modes(argv)[0])
            raise SystemExit(emit_error_result(exc, as_json=as_json)) from exc
        return ns


def _build_triage_parser() -> AgentArgumentParser:
    parser = _TriageArgumentParser(
        prog="mindie-agent debug triage",
        description="Single-pass O(1)-memory streaming Ascend plog fault triage.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional local path, <target>, or <target>:<remote_path> (pair bare <target> with --root/--file).",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        dest="files",
        help="Log file(s) (local, or remote path(s) when paired with <target>).",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Log directory root (local, or remote directory when paired with <target>).",
    )
    parser.add_argument("--text", default=None, help="Inline log text to triage.")
    parser.add_argument("--stdin", action="store_true", help="Read log text from stdin (4 MiB cap).")
    parser.add_argument("--pid", type=int, default=None, help="Audit /proc/<pid>/{environ,maps}.")
    parser.add_argument(
        "--latest",
        type=int,
        default=DEFAULT_LATEST_FILES,
        help="Maximum recent log files to scan (default 32, hard cap 128).",
    )
    parser.add_argument(
        "--window-sec",
        type=int,
        default=DEFAULT_WINDOW_SEC,
        help="Time window relative to newest log file in seconds (default 600).",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Explicitly include remote NPU execution guide.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_slim_moe_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug slim-moe",
        description="Pure-stdlib 1 MiB streaming safetensors MoE checkpoint slicer.",
    )
    parser.add_argument("input_spec", nargs="?", default=None, help="Local dir or <target>:<remote_dir>.")
    parser.add_argument("output_dir", nargs="?", default=None, help="Destination directory for slimmed checkpoint.")
    parser.add_argument(
        "--experts",
        type=int,
        default=None,
        help="Target number of routed experts (must be <= original).",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_compare_traces_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug compare-traces",
        description="Compare baseline and target trace JSON files (<=50 MiB bounded read).",
    )
    parser.add_argument("baseline", nargs="?", default=None, help="Baseline trace JSON file.")
    parser.add_argument("target", nargs="?", default=None, help="Target trace JSON file.")
    parser.add_argument("--atol", type=float, default=1e-3, help="Absolute tolerance.")
    parser.add_argument("--rtol", type=float, default=1e-2, help="Relative L2 tolerance.")
    parser.add_argument("--output", default=None, help="Optional JSON output file path.")
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_watch_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug watch",
        description="Summarize watch-ring JSON records (<=50 MiB bounded read).",
    )
    parser.add_argument("records", nargs="?", default=None, help="Watch records JSON file.")
    parser.add_argument("--latch", action="store_true", help="Stop at first nonfinite record.")
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSON input file (or '-') supplying option defaults.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    return parser


def _build_root_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent debug",
        description="Zero-torch Ascend fault triage, error decoding, MoE slicing, and trace comparison.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--schema", action="store_true", help="Emit CLI schema JSON and exit.")
    sub = parser.add_subparsers(dest="subcommand")
    sub.add_parser("decode-code", help="Decode Ascend CANN / RTS error codes.")
    sub.add_parser("triage", help="Streaming Ascend plog fault triage.")
    sub.add_parser("slim-moe", help="Streaming safetensors MoE expert slicer.")
    sub.add_parser("compare-traces", help="Compare baseline and target trace JSON files.")
    sub.add_parser("watch", help="Summarize watch-ring JSON records.")
    return parser


def cmd_decode_code(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug decode-code <code> [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_decode_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if ns.code is None or not str(ns.code).strip():
            raise InputPayloadError(
                "debug decode-code error: error code must not be empty",
                error_code="INVALID_ARGUMENTS",
                remediation="Provide a CANN or RTS error code (e.g. EZ9999, 507015).",
                input_repair=(
                    InputRepairHint(
                        field="code",
                        problem="Error code is missing or empty",
                        expected="Non-empty CANN (EZ9999) or RTS (507015) code",
                        suggestion="Pass an error code positionally or via --input-file.",
                        example="mindie-agent debug decode-code 507015 --json",
                    ),
                ),
            )
        result = decode_cann_error_code(str(ns.code))
    except TimeoutError:
        raise
    except (MindieCoreError, ValueError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=result,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_decode_text)


def _record_triage_diagnostics(report: TriageReport) -> tuple[str | None, str | None]:
    """Best-effort record of a redacted triage report into the local diagnostics ring buffer."""
    try:
        from mindie_agent.core.runtime import write_triage_evidence

        return write_triage_evidence(
            status=report.status,
            root_cause_category=report.root_cause_category,
            root_cause_code=report.root_cause_code,
            root_cause_rank=report.root_cause_rank,
            root_cause_timestamp=report.root_cause_timestamp,
            domain=report.domain,
            files_scanned=report.files_scanned,
            bytes_scanned=report.bytes_scanned,
            executed_remotely=report.executed_remotely,
            top_events_count=len(report.top_events),
            top_event_summary=(report.top_events[0].summary if report.top_events else None),
            next_action=(report.next_actions[0] if report.next_actions else None),
        )
    except TimeoutError:
        raise
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        return None, f"diagnostics ring record failed ({type(exc).__name__}: {exc})"


def cmd_triage(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug triage` with bounded 4 MiB `--stdin` streaming (`PERF-028`)."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_triage_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.stdin:
            if sys.stdin is None:
                raise MindieCoreError(
                    "debug triage error: stdin is unavailable (pythonw / detached stream)",
                    error_code="STDIN_UNAVAILABLE",
                    remediation="Pass --file, --root, or --text instead of --stdin.",
                    reportable=False,
                    exit_code=ExitCode.RUNTIME_ERROR,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
            proc_audit = audit_proc_pid(ns.pid) if ns.pid is not None else None
            report = triage_bounded_stream(
                sys.stdin,
                max_bytes=MAX_STDIN_BYTES,
                source_name="<stdin>",
                include_guide=bool(ns.guide),
                proc_audit=proc_audit,
            )
        else:
            report = triage_ascend_plog(
                target_spec=ns.target,
                files=ns.files,
                root=ns.root,
                text=ns.text,
                pid=ns.pid,
                latest=int(ns.latest),
                window_sec=int(ns.window_sec),
                include_guide=bool(ns.guide),
            )
        report = redact_triage_report(report)
        verify_triage_payload_contract(report)
    except TimeoutError:
        raise
    except (MindieCoreError, FileNotFoundError, PermissionError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    diag_id, diag_warn = _record_triage_diagnostics(report)
    payload_obj: object = report
    if diag_id is not None:
        compat = to_json_compatible(report)
        if isinstance(compat, dict):
            compat["diagnostics_incident_id"] = diag_id
            payload_obj = compat

    is_err = report.status == "error"
    res = ToolResult(
        outcome=OutcomeState.FAILED if is_err else OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=payload_obj,
        submission=SubmissionState.COMMITTED,
        is_error=is_err,
        exit_code=ExitCode.RUNTIME_ERROR if is_err else ExitCode.OK,
        error_code="TRIAGE_ERROR" if is_err else None,
        message=(report.next_actions[0] if (is_err and report.next_actions) else None),
        remediation=(report.next_actions[0] if (is_err and report.next_actions) else None),
        reportable=False,
        receipt_unconfirmed=bool(diag_warn),
        receipt_warning=diag_warn,
        effect_state=EffectState.FAILED if is_err else EffectState.COMPLETED,
    )
    if not as_json and diag_warn:
        sys.stderr.write(f"dbg triage diagnostics warning: {diag_warn}\n")
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=lambda _p: _format_triage_text(report),
    )


def cmd_slim_moe(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug slim-moe <in> <out> --experts <K> [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_slim_moe_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.input_spec or not ns.output_dir or ns.experts is None:
            raise InputPayloadError(
                "Missing required arguments: input_spec, output_dir, and --experts",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent debug slim-moe --schema'.",
            )
        report = slim_moe_checkpoint(
            ns.input_spec,
            ns.output_dir,
            target_routed_experts=int(ns.experts),
        )
    except TimeoutError:
        raise
    except UnsupportedExpertLayoutError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="UNSUPPORTED_EXPERT_LAYOUT",
                remediation="Ensure stacked expert tensors place routed experts on dim-0.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, ValueError, RuntimeError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_slim_text)


def _finite_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    return value


def cmd_compare_traces(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug compare-traces <base.json> <tgt.json>`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_compare_traces_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.baseline or not ns.target:
            raise InputPayloadError(
                "Missing required arguments: baseline and target trace files",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent debug compare-traces --schema'.",
            )
        report = compare_traces_json(ns.baseline, ns.target, atol=float(ns.atol), rtol=float(ns.rtol))
        json_payload = _finite_json(to_json_compatible(report)) if as_json or ns.output else None
        if ns.output:
            atomic_write_text(
                ns.output, json.dumps(json_payload, ensure_ascii=False, allow_nan=False) + "\n",
            )
    except TimeoutError:
        raise
    except TraceSizeLimitExceededError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="TRACE_SIZE_LIMIT_EXCEEDED",
                remediation="Filter or trim the two trace JSON files to 50 MiB combined before comparing.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=json_payload if as_json else report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_compare_text)


def cmd_watch(argv: Sequence[str] | None = None) -> int:
    """Execute `mindie-agent debug watch <records.json> [--latch] [--json]`."""
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = scan_cli_modes(raw_argv)[0]
    parser = _build_watch_parser()
    ns = parse_with_exit_guard(parser, raw_argv)
    if isinstance(ns, int):
        return ns

    as_json = bool(ns.as_json or as_json)
    try:
        if ns.input_file is not None:
            apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=raw_argv)
        if not ns.records:
            raise InputPayloadError(
                "Missing required argument: records JSON file",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent debug watch --schema'.",
            )
        report = summarize_watch_json(ns.records, latch=bool(ns.latch))
    except TimeoutError:
        raise
    except TraceSizeLimitExceededError as exc:
        return emit_error_result(
            MindieCoreError(
                str(exc),
                error_code="TRACE_SIZE_LIMIT_EXCEEDED",
                remediation="Filter or trim watch-ring JSON file to <= 50 MiB.",
                reportable=False,
                exit_code=ExitCode.DOMAIN_GATE_3,
                effect_state=EffectState.NOT_APPLIED,
                retryable=False,
            ),
            as_json=as_json,
        )
    except (MindieCoreError, FileNotFoundError, ValueError, OSError, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        payload=report,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(res, as_json=as_json, text_renderer=_format_watch_text)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `mindie-agent debug {decode-code, triage, slim-moe, compare-traces, watch}`."""
    reconfigure_stdio_utf8()
    args = list(sys.argv[1:] if argv is None else argv)

    idx = next((i for i, token in enumerate(args) if token not in ("--json", "--schema")), len(args))
    remaining = args[idx:]
    as_json, has_schema = scan_cli_modes(args)
    if remaining and remaining[0] in ("-h", "--help"):
        sys.stdout.write(
            "usage: mindie-agent debug {decode-code,triage,slim-moe,compare-traces,watch} [options]\n"
        )
        return 0
    if has_schema and not remaining:
        write_parser_schema(_build_root_parser())
        return 0

    if not remaining:
        if as_json:
            return emit_error_result(
                InputPayloadError(
                    "Missing debug subcommand.",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie-agent debug --schema'.",
                ),
                as_json=True,
            )
        sys.stdout.write(
            "usage: mindie-agent debug {decode-code,triage,slim-moe,compare-traces,watch} [options]\n"
        )
        return 0

    sub, rest = remaining[0], args[:idx] + remaining[1:]

    dispatch = {
        "decode-code": cmd_decode_code,
        "triage": cmd_triage,
        "slim-moe": cmd_slim_moe,
        "compare-traces": cmd_compare_traces,
        "watch": cmd_watch,
    }
    handler = dispatch.get(sub)
    if handler is None:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem=f"Unknown debug subcommand: {sub!r}",
                expected=", ".join(dispatch),
                suggestion="Run 'mindie-agent debug --schema'.",
                example="mindie-agent debug triage --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"mindie-agent debug: unknown subcommand: {sub}",
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Choose one of: {', '.join(dispatch)}.",
                    input_repair=(hint,),
                ),
                as_json=True,
            )
        sys.stderr.write(f"mindie-agent debug: unknown subcommand: {sub}\n")
        return EXIT_USAGE_ERROR
    return handler(rest)
