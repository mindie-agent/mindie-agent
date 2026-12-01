# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI entrypoints for `mindie-agent diag {status,bundle,report,prune,trace,slow}` and `mindie-agent doctor`.

[Role] Agent-First CLI wiring built on `core/cli_kit.py` delegating strictly to
bundle_doctor.py, reporter.py, and trace_query.py with zero side effects on import.
[Invariants]
- `doctor`, `diag status`, `diag trace`, and `diag slow` trigger ZERO disk writes.
- `--json` errors (BundleRedactionError, trace miss, argparse errors) emit strictly
  one `mindie.result/1` JSON envelope on stdout with ZERO raw stderr.
- `diag report` defaults to `--provider gitcode`, enforces fail-closed Gitleaks
  (`--gitleaks-bin`), and honors P4.1 Receipt Honesty.
- `--batch` is clamped to `1 <= N <= 8` (`MAX_DRAIN_BATCH`).
[Timeouts & Locks] Delegates deadlines/locks to bundle_doctor, reporter, and trace_query.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from typing import Literal, TextIO

from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    emit_error_result,
    emit_raw_json,
    emit_tool_result,
    reconfigure_stdio_utf8,
    scan_cli_modes,
)
from mindie_agent.core.cli_kit import to_json_compatible as to_jsonable
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import EffectState, ExitCode, OutcomeState, SubmissionState
from mindie_agent.core.result import ToolResult
from mindie_agent.diagnostics.api import (
    BundleReceipt,
    DoctorReport,
    IssueProvider,
    PruneReceipt,
    ReportDrainReceipt,
)
from mindie_agent.diagnostics.bundle_doctor import (
    BundleRedactionError,
    build_bundle,
    prune_diagnostics,
    run_diag_status,
)
from mindie_agent.diagnostics.outbox import expire_stale_pending
from mindie_agent.diagnostics.reporter import (
    DEFAULT_REPOSITORY,
    MAX_DRAIN_BATCH,
    run_report_drain,
)
from mindie_agent.diagnostics.trace_query import (
    query_slow_traces,
    query_trace,
    render_slow_text,
    render_trace_text,
)

__all__ = (
    "main",
    "register_diag_subparser",
    "run_diag_cli",
    "to_jsonable",
)

_DIAG_SUBCOMMANDS: tuple[str, ...] = ("status", "bundle", "report", "prune", "trace", "slow")


def _render_doctor_text(report: DoctorReport) -> str:
    lines = [
        f"MindIE-Agent Doctor ({report.schema}): {report.overall_status} ({report.elapsed_ms} ms)",
    ]
    for item in report.checks:
        lines.append(f"  [{item.status}] {item.section}/{item.check_id}: {item.summary}")
        if item.remediation:
            lines.append(f"      remediation: {item.remediation}")
    if report.recent_failures:
        lines.append(f"  recent_failures ({len(report.recent_failures)}):")
        for fail in report.recent_failures:
            lines.append(
                f"    - {fail.timestamp_utc} {fail.component}.{fail.operation} "
                f"[{fail.category}/{fail.error_code}] eligibility={fail.reporting_eligibility}"
            )
    return "\n".join(lines) + "\n"


def _render_report_text(receipt: ReportDrainReceipt) -> str:
    lines = [
        f"diag report ({receipt.schema}): status={receipt.status} provider={receipt.provider} "
        f"repo={receipt.repository} dry_run={receipt.dry_run} "
        f"ingested={receipt.ingested_count} expired={receipt.expired_pending_count} "
        f"attempted={receipt.attempted_count}",
    ]
    if receipt.coalesced_reason:
        lines.append(f"  coalesced_reason: {receipt.coalesced_reason}")
    if receipt.receipt_unconfirmed:
        lines.append(f"  receipt_unconfirmed: true ({receipt.receipt_warning})")
    elif receipt.receipt_warning:
        lines.append(f"  warning: {receipt.receipt_warning}")
    for item in receipt.items:
        loc = f" -> {item.issue_url}" if item.issue_url else ""
        code = f" ({item.error_code})" if item.error_code else ""
        lines.append(f"  - {item.fault_signature[:12]}: {item.outcome}{code}{loc}")
        if item.outcome == "retry_scheduled" and item.error_code:
            if item.error_code == "gitleaks_missing" or item.error_code.startswith("gitleaks_version_"):
                lines.append(
                    "      Install gitleaks >= 8.30.1 or pass --gitleaks-bin <path>, then rerun diag report."
                )
            elif item.error_code.startswith("gitleaks_") or item.error_code == "outbound_redaction_blocked":
                lines.append(
                    "      Check that gitleaks >= 8.30.1 can run, then rerun diag report."
                )
    return "\n".join(lines) + "\n"


def _render_bundle_text(receipt: BundleReceipt) -> str:
    dest = receipt.output_path or "stdout"
    extra = ""
    if receipt.attachments_included or receipt.triage_included:
        extra = f" attachments={receipt.attachments_included} triage={receipt.triage_included}"
    return (
        f"diag bundle ({receipt.schema}): mode={receipt.mode} files={receipt.files_scanned} "
        f"events={receipt.events_included} dropped_redaction={receipt.events_dropped_redaction}"
        f"{extra} bytes={receipt.output_bytes} dest={dest} sha256={receipt.content_sha256[:16]}\n"
    )


def _render_prune_text(receipt: PruneReceipt) -> str:
    return (
        f"diag prune: scanned={receipt.files_scanned} removed={receipt.files_removed} "
        f"skipped_live={receipt.files_skipped_live_writer} bytes={receipt.bytes_reclaimed} "
        f"dirs_removed={receipt.dirs_removed} budget_exhausted={receipt.budget_exhausted}\n"
    )


def _configure_status_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")


def _configure_bundle_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mode",
        choices=("public", "issue"),
        default="public",
        help="Bundle export mode ('public' keeps redacted correlation/paths; 'issue' strips host PIDs/timestamps/paths).",
    )
    p.add_argument("--operation-id", default=None, help="Filter ring events to a single operation_id.")
    p.add_argument("--incident-id", default=None, help="Filter ring events to a single 32-hex incident_id.")
    p.add_argument(
        "--file",
        "--include-file",
        dest="include_files",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Attach a local log/text file directly into the bundle (repeatable; "
            "redacted through core.redact and size-bounded before packaging)."
        ),
    )
    p.add_argument(
        "--from-triage",
        dest="from_triage",
        action="append",
        default=[],
        metavar="JSON",
        help=(
            "Attach a `mindie dbg triage --json` report (JSON file path, '-' for stdin, or inline JSON; "
            "repeatable). Automatically unwraps `mindie.result/1` envelopes and redacts all fields."
        ),
    )
    p.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="PATH",
        help=(
            "Output file or directory path for the redacted JSON bundle. "
            "File paths are written directly (parent dirs created); existing directories or "
            "trailing-slash paths write 'mindie-diag-bundle-<sha12>.json' inside that directory. "
            "When omitted, emits bundle JSON to stdout (or BundleReceipt JSON with --json)."
        ),
    )
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit BundleReceipt JSON.")


def _configure_report_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--provider", choices=("gitcode", "github"), default="gitcode")
    p.add_argument("--repo", default=DEFAULT_REPOSITORY)
    p.add_argument("--batch", type=int, default=MAX_DRAIN_BATCH)
    p.add_argument("--gitleaks-bin", default=None, help="Explicit path to gitleaks >= 8.30.1 binary")
    p.add_argument("--project-path", default=None, help="Explicit project path for consent scope check")
    p.add_argument("--prune", action="store_true")
    p.add_argument("--json", action="store_true", dest="as_json")


def _configure_prune_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("--budget-sec", type=float, default=10.0)
    p.add_argument("--json", action="store_true", dest="as_json")


def _configure_trace_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("op_id", nargs="?", default="last", help="Operation ID or 'last'")
    p.add_argument("--include-children", action="store_true", help="Include child operations")
    p.add_argument("--json", action="store_true", dest="as_json")


def _configure_slow_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument("--threshold-ms", type=float, default=None)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument(
        "--surface",
        choices=("cli", "mcp", "sim", "profiler", "hook", "bridge"),
        default=None,
    )
    p.add_argument("--since-minutes", type=float, default=60.0)
    p.add_argument("--json", action="store_true", dest="as_json")


def _build_leaf_diag_parser(
    subcmd: str,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> AgentArgumentParser:
    help_map = {
        "status": "Read-only diagnostics & outbox status (0 disk writes)",
        "bundle": "Export <=1 MiB redacted offline diagnostic bundle",
        "report": "Explicit opt-in issue reporting drain (single-flight, max batch 8)",
        "prune": "Orphan-FD-safe retention cleanup for diagnostics logs",
        "trace": "Read-only phase waterfall lookup from unified trace ring (0 disk writes)",
        "slow": "Read-only slow/degraded operations query from unified trace ring (0 disk writes)",
    }
    p = AgentArgumentParser(
        prog=f"mindie-agent diag {subcmd}",
        description=help_map[subcmd],
        stdout=stdout,
        stderr=stderr,
    )
    cfg_map = {
        "status": _configure_status_parser,
        "bundle": _configure_bundle_parser,
        "report": _configure_report_parser,
        "prune": _configure_prune_parser,
        "trace": _configure_trace_parser,
        "slow": _configure_slow_parser,
    }
    cfg_map[subcmd](p)
    p.set_defaults(diag_command=subcmd)
    return p


def _add_diag_subcommands(
    diag_parser: argparse.ArgumentParser,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    sub = diag_parser.add_subparsers(dest="diag_command", required=True)
    specs = (
        ("status", "Read-only diagnostics & outbox status (0 disk writes)", _configure_status_parser),
        ("bundle", "Export <=1 MiB redacted offline diagnostic bundle", _configure_bundle_parser),
        (
            "report",
            "Explicit opt-in issue reporting drain (single-flight, max batch 8)",
            _configure_report_parser,
        ),
        ("prune", "Orphan-FD-safe retention cleanup for diagnostics logs", _configure_prune_parser),
        ("trace", "Read-only phase waterfall lookup (0 disk writes)", _configure_trace_parser),
        ("slow", "Read-only slow/degraded trace operations query (0 disk writes)", _configure_slow_parser),
    )
    for name, help_text, cfg_fn in specs:
        kwargs: dict[str, object] = {"help": help_text}
        if isinstance(diag_parser, AgentArgumentParser):
            kwargs["stdout"] = stdout
            kwargs["stderr"] = stderr
        sp = sub.add_parser(name, **kwargs)  # type: ignore[arg-type]
        cfg_fn(sp)


def register_diag_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach `diag` subcommand group onto a parent mindie-agent CLI parser."""
    diag_parser = subparsers.add_parser("diag", help="Local fault ring diagnostics & issue reporting")
    _add_diag_subcommands(diag_parser)
    diag_parser.set_defaults(_handler=_handle_diag_namespace)


def _handle_diag_namespace(
    ns: argparse.Namespace,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    cmd = ns.diag_command
    as_json = bool(getattr(ns, "as_json", False)) or scan_cli_modes(())[0]

    try:
        if cmd == "status":
            report = run_diag_status()
            if as_json:
                emit_raw_json(report, stdout=out)
            else:
                out.write(_render_doctor_text(report))
            return int(ExitCode.RUNTIME_ERROR if report.overall_status == "degraded" else ExitCode.OK)

        if cmd == "bundle":
            mode: Literal["public", "issue"] = ns.mode
            try:
                receipt, bundle_text = build_bundle(
                    mode=mode,
                    operation_id=ns.operation_id,
                    incident_id=ns.incident_id,
                    output_path=ns.output,
                    include_files=tuple(getattr(ns, "include_files", ()) or ()),
                    from_triage=tuple(getattr(ns, "from_triage", ()) or ()),
                )
            except BundleRedactionError as exc:
                res: ToolResult[None] = ToolResult(
                    outcome=OutcomeState.FAILED,
                    op_id=generate_op_id(),
                    submission=SubmissionState.NOT_SENT,
                    is_error=True,
                    exit_code=ExitCode.RUNTIME_ERROR,
                    error_code=getattr(exc, "error_code", "BUNDLE_REDACTION_BLOCKED"),
                    message=str(exc),
                    remediation="Remove or redact sensitive tokens before exporting a support bundle.",
                    reportable=False,
                    effect_state=EffectState.NOT_APPLIED,
                    original_error=str(exc),
                    retryable=False,
                )
                return emit_tool_result(res, as_json=as_json, stdout=out, stderr=err)
            if as_json:
                emit_raw_json(receipt, stdout=out)
            elif ns.output is None:
                out.write(bundle_text)
            else:
                out.write(_render_bundle_text(receipt))
            return int(ExitCode.OK)

        if cmd == "report":
            provider: IssueProvider = ns.provider
            receipt = run_report_drain(
                dry_run=bool(ns.dry_run),
                provider=provider,
                repository=str(ns.repo),
                batch=int(ns.batch),
                gitleaks_bin=ns.gitleaks_bin,
                project_path=ns.project_path,
                run_prune=bool(ns.prune),
            )
            if as_json:
                emit_raw_json(receipt, stdout=out)
            else:
                out.write(_render_report_text(receipt))
            return int(ExitCode.RUNTIME_ERROR if receipt.status == "error" else ExitCode.OK)

        if cmd == "prune":
            receipt = prune_diagnostics(budget_sec=float(ns.budget_sec))
            expire_stale_pending()
            if as_json:
                emit_raw_json(receipt, stdout=out)
            else:
                out.write(_render_prune_text(receipt))
            return int(ExitCode.OK)

        if cmd == "trace":
            view = query_trace(ns.op_id, include_children=bool(ns.include_children))
            found = view.get("found")
            timing_error = (view.get("error") or {}).get("error_code") == "TRACE_TIMINGS_INVALID"
            if found is not True or timing_error:
                code, message = {
                    True: ("TRACE_TIMINGS_INVALID", render_trace_text(view).strip()),
                    False: ("TRACE_NOT_FOUND", f"Trace not found for op_id={view.get('op_id')}"),
                    None: ("TRACE_COVERAGE_INCOMPLETE", render_trace_text(view).strip()),
                }[found]
                miss_res: ToolResult[dict[str, object]] = ToolResult(
                    outcome=OutcomeState.UNKNOWN if found is None else OutcomeState.FAILED,
                    op_id=generate_op_id(),
                    payload=view,
                    submission=SubmissionState.NOT_SENT,
                    is_error=True,
                    exit_code=ExitCode.USAGE_ERROR if found is False else ExitCode.RUNTIME_ERROR,
                    error_code=code,
                    message=message,
                    remediation="Run 'mindie-agent diag slow --json' to inspect trace coverage.",
                    reportable=False,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
                return emit_tool_result(miss_res, as_json=as_json, stdout=out, stderr=err)
            if as_json:
                emit_raw_json(view, stdout=out)
            else:
                out.write(render_trace_text(view))
            return int(ExitCode.OK)

        if cmd == "slow":
            limit_val = int(ns.limit)
            if limit_val < 1:
                raise ValueError("--limit must be >= 1")
            if ns.threshold_ms is not None and (
                not math.isfinite(float(ns.threshold_ms)) or float(ns.threshold_ms) < 0.0
            ):
                raise ValueError("--threshold-ms must be finite and >= 0")
            if ns.since_minutes is not None and (
                not math.isfinite(float(ns.since_minutes)) or float(ns.since_minutes) < 0.0
            ):
                raise ValueError("--since-minutes must be finite and >= 0")
            slow_view = query_slow_traces(
                threshold_ms=ns.threshold_ms,
                limit=limit_val,
                surface=ns.surface,
                since_minutes=ns.since_minutes,
            )
            if as_json:
                emit_raw_json(slow_view, stdout=out)
            else:
                out.write(render_slow_text(slow_view))
            return int(ExitCode.OK)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, stdout=out, stderr=err)

    return int(ExitCode.USAGE_ERROR)


def run_diag_cli(
    argv: Sequence[str],
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute `mindie-agent diag <subcommand>` with explicit argv list."""
    reconfigure_stdio_utf8(skip=(stdout is not None or stderr is not None))
    arg_list = list(argv)
    leading_json = False
    while arg_list and arg_list[0] == "--json":
        leading_json = True
        arg_list.pop(0)
    if arg_list and arg_list[0] in _DIAG_SUBCOMMANDS:
        subcmd = arg_list[0]
        rest = list(arg_list[1:])
        if leading_json and "--json" not in rest:
            rest = ["--json", *rest]
        leaf = _build_leaf_diag_parser(subcmd, stdout=stdout, stderr=stderr)
        try:
            ns = leaf.parse_args(rest)
        except SystemExit as exc:
            return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
        return _handle_diag_namespace(ns, stdout=stdout, stderr=stderr)
    if leading_json:
        arg_list = ["--json", *arg_list]

    parser = AgentArgumentParser(
        prog="mindie-agent diag",
        description="Local fault ring diagnostics, DFX traces, and issue reporting",
        stdout=stdout,
        stderr=stderr,
    )
    _add_diag_subcommands(parser, stdout=stdout, stderr=stderr)
    try:
        ns = parser.parse_args(arg_list)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
    return _handle_diag_namespace(ns, stdout=stdout, stderr=stderr)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Standalone CLI router supporting `diag ...`."""
    reconfigure_stdio_utf8(skip=(stdout is not None or stderr is not None))
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if arg_list and arg_list[0] == "diag":
        return run_diag_cli(arg_list[1:], stdout=stdout, stderr=stderr)

    parser = AgentArgumentParser(prog="mindie-agent", stdout=stdout, stderr=stderr)
    sub = parser.add_subparsers(dest="command", required=True)
    register_diag_subparser(sub)
    try:
        ns = parser.parse_args(arg_list)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
    handler = getattr(ns, "_handler", None)
    if handler is None:
        return int(ExitCode.USAGE_ERROR)
    return int(handler(ns, stdout=stdout, stderr=stderr))
