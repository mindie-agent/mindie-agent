# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified Layer-3 CLI surface for `mindie[-agent] workflow <subcommand>`.

[Role] Exposes the 7 resumable workflow subcommands (`calibrate-stack`, `status`,
`list`, `inspect`, `resume`, `reconcile`, `abort`) on `core.cli_kit` with canonical
`mindie.result/1` JSON output, zero-I/O `mindie-cli-schema/1`, and structured exit
codes `{0, 1, 2, 3, 4, 10, 11, 130}`.
[Invariants]
- Strictly lazy imports of `calibrate_stack` inside `def`.
- Zero `torch` / `torch_npu` / `mindie_sim` imports; zero `_data/` mutations.
- `status`, `list`, `inspect`, `--dry-run`, `--schema`, and `--help` perform 0 disk writes
  (including zero spill file creation even when `$MINDIE_DATA_HOME/campaigns` does not exist).
- `--json` errors emit a single valid `mindie.result/1` line on stdout with empty stderr.
- Every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Thin CLI dispatch; delegates locking and cancellation to `CampaignKernel`.
[Side-Effect Policy] Read-only subcommands and `--dry-run`/`--schema`/`--help` never touch disk.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from mindie_agent.core.cli_kit import (
    EXIT_USAGE_ERROR,
    AgentArgumentParser,
    InputPayloadError,
    emit_error_result,
    emit_tool_result,
    normalize_exit_code,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    scan_cli_modes,
    write_parser_schema,
)
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult
from mindie_agent.integrations.api import DEFAULT_SERVING_STACK
from mindie_agent.workflows.api import (
    DEFAULT_WORKFLOW_REGISTRY,
    SUMMARY_MAX_BYTES,
    CampaignNotFoundError,
    CampaignReconcileRequiredError,
    CampaignSpecMismatchError,
    CampaignState,
    CampaignSummary,
    ReconcileResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
)
from mindie_agent.workflows.kernel import (
    abort_campaign,
    inspect_campaign,
    list_campaigns,
    reconcile_unit,
    resolve_campaigns_root,
    status_campaign,
)

__all__ = (
    "SUBCOMMANDS",
    "build_root_parser",
    "main",
)

SUBCOMMANDS: tuple[str, ...] = (
    "calibrate-stack",
    "status",
    "list",
    "inspect",
    "resume",
    "reconcile",
    "abort",
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NO_SPILL_THRESHOLD: int = SUMMARY_MAX_BYTES + 4096
_CALIBRATE_PROFILES: tuple[str, ...] = ("quick", "standard", "full")
_WORKFLOW_TYPE_CHOICES: tuple[str, ...] = tuple(item.value for item in WorkflowType)
_CAMPAIGN_STATE_CHOICES: tuple[str, ...] = tuple(item.value for item in CampaignState)
_RESOLVED_STATE_MAP: Mapping[str, UnitState] = {
    "succeeded": UnitState.SUCCEEDED,
    "retryable": UnitState.FAILED_RETRYABLE,
    "failed_retryable": UnitState.FAILED_RETRYABLE,
    "terminal": UnitState.FAILED_TERMINAL,
    "failed_terminal": UnitState.FAILED_TERMINAL,
}
_ROOT_USAGE = (
    "usage: mindie-agent workflow <subcommand> [options]\n\n"
    "Resumable Ascend NPU calibration workflow.\n\n"
    "subcommands:\n"
    "  calibrate-stack  Resumable Framework x CANN x SKU calibration bundle pipeline\n"
    "  status           Read-only campaign status snapshot (0 disk writes)\n"
    "  list             Read-only list of campaigns under state-dir (0 disk writes)\n"
    "  inspect          Read-only campaign stages/units/attempts inspector (0 disk writes)\n"
    "  resume           Resume an interrupted or partial campaign with zero duplicate work\n"
    "  reconcile        Resolve an UNKNOWN_EXTERNAL unit with explicit operator evidence\n"
    "  abort            Abort a campaign cleanly while preserving completed receipts\n"
)


class _WorkflowArgumentParser(AgentArgumentParser):
    """AgentArgumentParser routing help and usage messages cleanly to injected stdio streams."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        if not message:
            return
        if file is sys.stderr:
            target = sys.stderr if self._agent_stderr is None else self._agent_stderr
        elif file is None or file is sys.stdout:
            target = sys.stdout if self._agent_stdout is None else self._agent_stdout
        else:
            target = file
        target.write(message)


def _has_explicit_flag(argv: Sequence[str], *flags: str) -> bool:
    """Return True if any of `flags` (or `<flag>=...`) was explicitly supplied before `--`."""
    flag_set = set(flags)
    prefixes = tuple(f"{flag}=" for flag in flags)
    for tok in argv:
        if tok == "--":
            break
        if tok in flag_set or tok.startswith(prefixes):
            return True
    return False


def _validate_identifier(value: str, *, field_name: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise InputPayloadError(
            f"Invalid {field_name}: {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Use an alphanumeric {field_name} containing only [A-Za-z0-9._-] without '..'.",
            input_repair=(
                InputRepairHint(
                    field=field_name,
                    problem=f"Invalid {field_name}: {value!r}",
                    expected="Alphanumeric identifier without path separators or '..'",
                    suggestion=f"Pass a valid {field_name}.",
                ),
            ),
        )
    return cleaned


def _validate_positive_int(value: int | None, *, flag: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or value < 1:
        raise InputPayloadError(
            f"{flag} must be an integer >= 1, got {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Pass a positive integer for {flag}.",
            input_repair=(
                InputRepairHint(
                    field=flag,
                    problem=f"Invalid value {value!r}",
                    expected="integer >= 1",
                    suggestion=f"Provide {flag} 1 or greater.",
                ),
            ),
        )
    return int(value)


def _validate_positive_float(value: float | None, *, flag: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise InputPayloadError(
            f"{flag} must be a finite number > 0, got {value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation=f"Pass a positive finite number for {flag}.",
            input_repair=(
                InputRepairHint(
                    field=flag,
                    problem=f"Invalid value {value!r}",
                    expected="finite number > 0",
                    suggestion=f"Provide a positive value for {flag}.",
                ),
            ),
        )
    return float(value)


def _resolve_resume_option(
    raw_resume: bool | str,
    campaign_id: str | None,
) -> tuple[bool, str | None]:
    resolved_id = _validate_identifier(campaign_id, field_name="--campaign-id") if campaign_id else None
    if isinstance(raw_resume, str):
        resume_id = _validate_identifier(raw_resume, field_name="--resume")
        if resolved_id is not None and resolved_id != resume_id:
            raise InputPayloadError(
                f"Conflicting --campaign-id ({resolved_id!r}) and --resume ({resume_id!r}).",
                error_code="INVALID_ARGUMENTS",
                remediation="Specify the same campaign ID or omit one of the flags.",
            )
        return True, resume_id
    return bool(raw_resume), resolved_id


def _parse_resolved_state(raw_value: str) -> UnitState:
    key = raw_value.strip().lower()
    mapped = _RESOLVED_STATE_MAP.get(key)
    if mapped is None:
        raise InputPayloadError(
            f"Invalid --resolved state: {raw_value!r}",
            error_code="INVALID_ARGUMENTS",
            remediation="Use one of: succeeded, retryable, terminal (or SUCCEEDED, FAILED_RETRYABLE, FAILED_TERMINAL).",
            input_repair=(
                InputRepairHint(
                    field="--resolved",
                    problem=f"Unsupported resolved state {raw_value!r}",
                    expected="succeeded | retryable | terminal",
                    suggestion="Pass --resolved succeeded, --resolved retryable, or --resolved terminal.",
                    example="mindie-agent workflow reconcile <id> --unit <u1> --resolved retryable --evidence '...'",
                ),
            ),
        )
    return mapped


def _parse_state_filter(raw_value: str) -> str:
    upper = raw_value.strip().upper()
    if upper not in _CAMPAIGN_STATE_CHOICES:
        raise argparse.ArgumentTypeError(
            f"invalid campaign state: {raw_value!r} (choose from {', '.join(_CAMPAIGN_STATE_CHOICES)})"
        )
    return upper


def _resolve_summary_out_path(
    out_arg: Path | None,
    summary_out_arg: Path | None,
) -> Path | None:
    """Resolve kernel summary JSON path cleanly separated from bundle/report --out directories."""
    from mindie_agent.integrations.context import guard_resource_write

    if summary_out_arg is not None:
        return guard_resource_write(summary_out_arg)
    if out_arg is None:
        return None
    out_p = guard_resource_write(out_arg)
    if out_p.suffix.lower() == ".json":
        return out_p.parent / "summary.json"
    return out_p / "summary.json"


def _add_common_output_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-dir", type=Path, default=None, help="Override campaigns state directory.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit canonical mindie.result/1 JSON.")
    parser.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 manifest and exit.")


def _build_calibrate_stack_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow calibrate-stack",
        description="Resumable Framework x CANN x SKU silicon calibration publishing user-space calibration_bundle/1.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--framework", default=DEFAULT_SERVING_STACK, help=f"Target inference framework (e.g. {DEFAULT_SERVING_STACK}@0.11).")
    p.add_argument("--cann", default="auto", help="CANN version tag or 'auto'.")
    p.add_argument("--sku", "--skus", dest="sku", default="auto", help="Target Ascend chip SKU or 'auto'.")
    p.add_argument("--host", "--target", dest="host", default="local", help="Target Ascend host alias or 'local'.")
    p.add_argument("--profile", choices=_CALIBRATE_PROFILES, default="quick", help="Calibration sweep depth.")
    p.add_argument("--out", "--output", dest="out", type=Path, default=None, help="Output directory for portable calibration bundle.")
    p.add_argument("--summary-out", type=Path, default=None, help="Explicit output path for campaign summary JSON.")
    p.add_argument(
        "--allow-cross-sku-overlay",
        action="store_true",
        help="Explicitly allow cross-SKU calibration overlay (emits warning provenance).",
    )
    p.add_argument(
        "--with-1layer",
        action="store_true",
        default=None,
        help="Enable Stage 4 1-layer subgraph capture (overrides profile default).",
    )
    p.add_argument(
        "--s4-capture-cmd",
        default=None,
        help="Workload capture command for Stage 4 1-layer alignment (supports {output_dir}, {plan_path}, {archetype}).",
    )
    p.add_argument(
        "--s4-trace-dir",
        type=Path,
        default=None,
        help="Existing profiler trace directory or alignment JSON file to ingest into Stage 4.",
    )
    p.add_argument(
        "--enable-phase-b",
        action="store_true",
        default=None,
        help="Enable Stage 5 simulation reconciliation (overrides profile default).",
    )
    p.add_argument(
        "--require-sim-alignment",
        action="store_true",
        default=False,
        help="Fail Stage 5 cleanly if zero matched baseline comparisons exist instead of falling back to empirical-only output.",
    )
    p.add_argument("--campaign-id", "--campaign", dest="campaign_id", default=None, help="Explicit campaign identifier.")
    p.add_argument("--resume", nargs="?", const=True, default=False, help="Resume existing campaign.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed units (>=1).")
    p.add_argument("--from-stage", default=None, help="Invalidate and re-run from the named stage ID.")
    p.add_argument("--dry-run", action="store_true", help="Validate calibration plan with 0 disk/NPU writes.")
    p.add_argument("--offline", action="store_true", help="Fit archived primitive measurements without live NPU probes.")
    p.add_argument("--fit-capture", type=Path, action="append", default=[], help="Qualified primitive capture archive file (repeatable).")
    p.add_argument("--model", help="Model configuration or catalog ID for Stage 4 comparison.")
    _add_common_output_flags(p)
    return p


def _build_status_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow status",
        description="Read-only campaign status snapshot (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to inspect.")
    _add_common_output_flags(p)
    return p


def _build_list_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow list",
        description="Read-only campaign listing under --state-dir or $MINDIE_DATA_HOME/campaigns (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("--workflow-type", choices=_WORKFLOW_TYPE_CHOICES, default=None, help="Filter by workflow type.")
    p.add_argument(
        "--state",
        type=_parse_state_filter,
        choices=_CAMPAIGN_STATE_CHOICES,
        default=None,
        help="Filter by aggregate campaign state.",
    )
    p.add_argument("--limit", type=int, default=50, help="Maximum number of campaigns to return (>=1).")
    _add_common_output_flags(p)
    return p


def _build_inspect_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow inspect",
        description="Read-only detailed campaign stage, unit, attempt, and artifact inspection (0 disk writes).",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to inspect.")
    p.add_argument("--unit", default=None, help="Optional single work-unit ID filter.")
    p.add_argument("--stage", default=None, help="Optional stage ID filter.")
    p.add_argument("--failed-only", action="store_true", help="Return only failed or unknown units.")
    _add_common_output_flags(p)
    return p


def _build_resume_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow resume",
        description="Resume an existing campaign by ID with zero duplicate execution on cached units.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to resume.")
    p.add_argument("--retry-failed", action="store_true", help="Re-queue FAILED_RETRYABLE units.")
    p.add_argument("--max-failures", type=int, default=None, help="Circuit-breaker max failed units (>=1).")
    p.add_argument("--from-stage", default=None, help="Invalidate and re-run from the named stage ID.")
    p.add_argument(
        "--reconcile-confirmed",
        action="store_true",
        help="Confirm operator reconciliation before resuming campaigns with reconciled external state.",
    )
    p.add_argument("--dry-run", action="store_true", help="Preview persisted cache and retry eligibility.")
    _add_common_output_flags(p)
    return p


def _build_reconcile_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow reconcile",
        description="Resolve an UNKNOWN_EXTERNAL unit with explicit operator evidence so --resume can proceed.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier containing the UNKNOWN_EXTERNAL unit.")
    p.add_argument("--unit", required=True, help="Work unit identifier in UNKNOWN_EXTERNAL state.")
    p.add_argument(
        "--resolved",
        required=True,
        help="Verified terminal/retryable state (succeeded|retryable|terminal).",
    )
    p.add_argument("--evidence", required=True, help="Non-empty audit evidence explaining verified external state.")
    _add_common_output_flags(p)
    return p


def _build_abort_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    p = _WorkflowArgumentParser(
        prog="mindie-agent workflow abort",
        description="Abort a campaign cleanly while preserving completed receipts and artifacts.",
        stdout=stdout,
        stderr=stderr,
    )
    p.add_argument("campaign_id", help="Campaign identifier to abort.")
    p.add_argument("--reason", default="aborted_by_user", help="Audit reason recorded on campaign abort.")
    _add_common_output_flags(p)
    return p


def build_root_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> _WorkflowArgumentParser:
    """Build top-level parser exposing the 7 calibration workflow subcommands for `--schema` and help."""
    root = _WorkflowArgumentParser(
        prog="mindie-agent workflow",
        description="Unified daemonless resumable Ascend NPU workflow CLI.",
        stdout=stdout,
        stderr=stderr,
    )
    root.add_argument("--json", action="store_true", dest="as_json", help="Emit canonical mindie.result/1 JSON.")
    root.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 manifest and exit.")
    subparsers = root.add_subparsers(dest="subcommand")
    for name in SUBCOMMANDS:
        subparsers.add_parser(name)
    return root


def _summary_to_tool_result(summary: CampaignSummary, *, op_id: str) -> ToolResult[dict[str, Any]]:
    payload = summary.to_dict()
    code = ExitCode(normalize_exit_code(summary.exit_code))
    if code is ExitCode.OK:
        return ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.NOT_SENT if summary.dry_run else SubmissionState.COMMITTED,
            is_error=False,
            exit_code=ExitCode.OK,
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.NOT_APPLIED if summary.dry_run else EffectState.COMPLETED,
        )
    if summary.state is CampaignState.NEEDS_RECONCILE or code is ExitCode.UNCERTAIN:
        rec_cmd = (
            summary.reconcile_commands[0]
            if summary.reconcile_commands
            else f"mindie-agent workflow inspect {summary.campaign_id}"
        )
        return ToolResult(
            outcome=OutcomeState.UNKNOWN,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.UNCERTAIN,
            is_error=True,
            exit_code=ExitCode.UNCERTAIN,
            error_code=summary.error_code or "UNKNOWN_EXTERNAL_RECONCILE_REQUIRED",
            message=summary.message or f"Campaign {summary.campaign_id} requires external reconciliation.",
            remediation=f"Verify external state and reconcile before resuming: {rec_cmd}",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.UNKNOWN,
            reconcile_command=rec_cmd,
            retryable=False,
        )
    if code is ExitCode.DOMAIN_GATE_3:
        resume_hint = summary.resume_command or f"mindie-agent workflow resume {summary.campaign_id}"
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.COMMITTED,
            is_error=True,
            exit_code=ExitCode.DOMAIN_GATE_3,
            error_code=summary.error_code or "CAMPAIGN_PARTIAL_RETRYABLE",
            message=summary.message or f"Campaign {summary.campaign_id} stopped with retryable/pending units.",
            remediation=f"Resume with `{resume_hint} --retry-failed`.",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.FAILED,
            retryable=True,
        )
    if code is ExitCode.CANCELLED:
        resume_hint = summary.resume_command or f"mindie-agent workflow resume {summary.campaign_id}"
        return ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            payload=payload,
            submission=SubmissionState.COMMITTED,
            is_error=True,
            exit_code=ExitCode.CANCELLED,
            error_code=summary.error_code or "CAMPAIGN_INTERRUPTED",
            message=summary.message or f"Campaign {summary.campaign_id} interrupted cleanly.",
            remediation=f"Resume cleanly with `{resume_hint}`.",
            reportable=False,
            receipt_unconfirmed=summary.receipt_unconfirmed,
            receipt_warning=summary.receipt_warning,
            effect_state=EffectState.NOT_APPLIED,
            retryable=True,
        )
    return ToolResult(
        outcome=OutcomeState.FAILED,
        op_id=op_id,
        payload=payload,
        submission=SubmissionState.COMMITTED,
        is_error=True,
        exit_code=code,
        error_code=summary.error_code or "CAMPAIGN_FAILED_TERMINAL",
        message=summary.message or f"Campaign {summary.campaign_id} failed ({summary.state.value}).",
        remediation=f"Inspect failure details with `mindie-agent workflow inspect {summary.campaign_id}`.",
        reportable=code is ExitCode.RUNTIME_ERROR,
        receipt_unconfirmed=summary.receipt_unconfirmed,
        receipt_warning=summary.receipt_warning,
        effect_state=EffectState.FAILED,
        retryable=False,
    )


def _format_summary_text(payload: Mapping[str, Any]) -> str:
    counts = payload.get("counts") or {}
    cid_label = payload.get("campaign_id") or "<ephemeral-dry-run>"
    lines = [
        f"campaign: {cid_label} ({payload.get('workflow_type')}) state={payload.get('state')}",
        (
            f"  units: total={counts.get('total', 0)} succeeded={counts.get('succeeded', 0)} "
            f"pending={counts.get('pending', 0)} skipped={counts.get('skipped', 0)} "
            f"retryable={counts.get('failed_retryable', 0)} terminal={counts.get('failed_terminal', 0)} "
            f"unknown={counts.get('unknown_external', 0)}"
        ),
    ]
    if payload.get("domain_verdict"):
        lines.append(f"  result={payload['domain_verdict']} exit={payload['domain_exit_code']}")
    for artifact in payload.get("artifacts", ()):
        if artifact["kind"] == "calibration_bundle":
            lines.append(f"  {artifact['kind']} {artifact['path']}")
    if payload.get("message"):
        lines.append(f"  message: {payload['message']}")
    if payload.get("resume_command"):
        lines.append(f"  resume: {payload['resume_command']}")
    for cmd in payload.get("reconcile_commands") or ():
        lines.append(f"  reconcile: {cmd}")
    return "\n".join(lines) + "\n"


def _format_list_text(payload: Mapping[str, Any]) -> str:
    items = payload.get("campaigns") or []
    if not items:
        return f"No campaigns found under {payload.get('state_dir')}.\n"
    lines = [f"campaigns ({payload.get('returned', len(items))}/{payload.get('total', len(items))}):"]
    for item in items:
        counts = item.get("counts") or {}
        corrupt_tag = "  [CORRUPT]" if item.get("corrupt") else ""
        lines.append(
            f"  {item.get('campaign_id')}  type={item.get('workflow_type')}  "
            f"state={item.get('state')}  ok={counts.get('succeeded', 0)}/{counts.get('total', 0)}{corrupt_tag}"
            + (f"  result={item['domain_verdict']} exit={item['domain_exit_code']}" if item.get("domain_verdict") else "")
        )
    return "\n".join(lines) + "\n"


def _format_inspect_text(payload: Mapping[str, Any]) -> str:
    camp = payload.get("campaign") or {}
    units = payload.get("units") or []
    lines = [
        f"campaign: {camp.get('campaign_id')} ({camp.get('workflow_type')}) state={camp.get('state')}",
        f"  stages={len(payload.get('stages') or [])} units={len(units)}",
    ]
    for unit in units:
        lines.append(
            f"  - {unit.get('unit_id')} [{unit.get('stage_id')}] state={unit.get('state')} "
            f"attempts={unit.get('attempt_count', 0)}"
        )
    return "\n".join(lines) + "\n"


def _format_reconcile_text(payload: Mapping[str, Any]) -> str:
    return (
        f"reconciled: {payload.get('campaign_id')} unit={payload.get('unit_id')} "
        f"{payload.get('previous_state')} -> {payload.get('resolved_state')} "
        f"(campaign_state={payload.get('campaign_state')})\n"
    )


def _bound_inspect_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Keep read-only inspect payloads strictly under SUMMARY_MAX_BYTES so zero spill writes occur."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) < SUMMARY_MAX_BYTES:
        return data

    bounded = dict(data)
    camp = dict(bounded.get("campaign") or {})
    if isinstance(camp.get("spec_canonical_json"), str) and len(camp["spec_canonical_json"]) > 1024:
        camp["spec_canonical_json"] = camp["spec_canonical_json"][:1024] + "...(truncated)"
    bounded["campaign"] = camp

    trimmed_units: list[dict[str, Any]] = []
    for unit in bounded.get("units") or []:
        item = dict(unit)
        for text_key in ("result_summary_json", "params_canonical_json", "last_error_message"):
            val = item.get(text_key)
            if isinstance(val, str) and len(val) > 512:
                item[text_key] = val[:512] + "...(truncated)"
        if "attempts" in item and isinstance(item["attempts"], list):
            item["attempts"] = [
                {
                    "attempt_id": att.get("attempt_id"),
                    "attempt_no": att.get("attempt_no"),
                    "state": att.get("state"),
                    "error_code": att.get("error_code"),
                    "duration_ms": att.get("duration_ms"),
                }
                for att in item["attempts"][-5:]
            ]
        trimmed_units.append(item)

    bounded["units"] = trimmed_units
    bounded["truncated"] = True
    while trimmed_units:
        encoded = json.dumps(bounded, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) < SUMMARY_MAX_BYTES - 1024:
            break
        trimmed_units.pop()
        bounded["units_omitted"] = int(bounded.get("units_omitted", 0)) + 1
    return bounded


def _import_workflow_callable(module_name: str, attr_name: str) -> Callable[..., CampaignSummary] | None:
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            return None
        raise
    fn = getattr(mod, attr_name, None)
    if not callable(fn):
        return None
    return fn


def _raise_module_unavailable(workflow_type: WorkflowType) -> None:
    raise PreconditionError(
        error_code="WORKFLOW_MODULE_UNAVAILABLE",
        message=f"Workflow implementation module for `{workflow_type.value}` is not installed.",
        remediation=(
            f"Ensure the `{workflow_type.value}` workflow module is present or register a runner in "
            "DEFAULT_WORKFLOW_REGISTRY."
        ),
    )


def _cmd_calibrate_stack(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_calibrate_stack_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        resume_flag, campaign_id = _resolve_resume_option(parsed.resume, parsed.campaign_id)
        if resume_flag and campaign_id is None:
            raise InputPayloadError(
                "--resume requires an explicit campaign ID (pass `--resume <campaign_id>` or `--campaign-id <id>`).",
                error_code="INVALID_ARGUMENTS",
                remediation="Run `mindie-agent workflow list` and pass `--resume <campaign_id>`.",
            )
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")
        from_stage = _validate_identifier(parsed.from_stage, field_name="--from-stage") if parsed.from_stage else None
        summary_out = _resolve_summary_out_path(parsed.out, parsed.summary_out)
        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            resume=resume_flag,
            max_failures=max_failures,
            from_stage=from_stage,
            dry_run=bool(parsed.dry_run),
            allow_cross_sku_overlay=bool(parsed.allow_cross_sku_overlay),
            out_path=summary_out,
        )
        call_kwargs: dict[str, Any] = {
            "framework": str(parsed.framework),
            "cann": str(parsed.cann),
            "sku": str(parsed.sku),
            "host": str(parsed.host),
            "profile": str(parsed.profile),
            "offline": parsed.offline,
            "fit_captures": tuple(parsed.fit_capture),
            "model_spec_or_id": parsed.model,
            "out_dir": parsed.out,
            "allow_cross_sku_overlay": bool(parsed.allow_cross_sku_overlay),
        }
        if parsed.with_1layer is not None:
            call_kwargs["with_1layer"] = bool(parsed.with_1layer)
        if parsed.s4_capture_cmd is not None:
            call_kwargs["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
        if parsed.s4_trace_dir is not None:
            call_kwargs["s4_trace_dir"] = parsed.s4_trace_dir
        if parsed.enable_phase_b is not None:
            call_kwargs["enable_phase_b"] = bool(parsed.enable_phase_b)
        if parsed.require_sim_alignment:
            call_kwargs["require_sim_alignment"] = True
        if resume_flag and campaign_id is not None:
            cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
            existing = status_campaign(cdir)
            if existing is None:
                raise CampaignNotFoundError(campaign_id, cdir)
            if existing.workflow_type is not WorkflowType.CALIBRATE_STACK:
                raise CampaignSpecMismatchError(
                    campaign_id,
                    f"existing campaign has workflow_type={existing.workflow_type.value!r}, expected 'calibrate-stack'",
                    error_code="CAMPAIGN_WORKFLOW_MISMATCH",
                )
            resumer = _import_workflow_callable("mindie_agent.workflows.calibrate_stack", "resume_calibrate_stack")
            if resumer is not None:
                res_kwargs: dict[str, Any] = {"options": options}
                if parsed.offline or parsed.fit_capture:
                    res_kwargs.update(offline=parsed.offline, fit_captures=tuple(parsed.fit_capture))
                if parsed.model is not None:
                    res_kwargs["model_spec_or_id"] = parsed.model
                if parsed.out is not None:
                    res_kwargs["out_dir"] = parsed.out
                if parsed.with_1layer is not None:
                    res_kwargs["with_1layer"] = bool(parsed.with_1layer)
                if parsed.s4_capture_cmd is not None:
                    res_kwargs["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
                if parsed.s4_trace_dir is not None:
                    res_kwargs["s4_trace_dir"] = parsed.s4_trace_dir
                if parsed.enable_phase_b is not None:
                    res_kwargs["enable_phase_b"] = bool(parsed.enable_phase_b)
                if parsed.require_sim_alignment:
                    res_kwargs["require_sim_alignment"] = True
                summary = resumer(campaign_id, **res_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.CALIBRATE_STACK):
                reg_params: dict[str, Any] = {"campaign_id": campaign_id, "resume": True, "out_dir": parsed.out}
                if parsed.with_1layer is not None:
                    reg_params["with_1layer"] = bool(parsed.with_1layer)
                if parsed.s4_capture_cmd is not None:
                    reg_params["s4_capture_cmd"] = str(parsed.s4_capture_cmd)
                if parsed.s4_trace_dir is not None:
                    reg_params["s4_trace_dir"] = parsed.s4_trace_dir
                if parsed.enable_phase_b is not None:
                    reg_params["enable_phase_b"] = bool(parsed.enable_phase_b)
                if parsed.require_sim_alignment:
                    reg_params["require_sim_alignment"] = True
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.CALIBRATE_STACK)(options, reg_params)
            else:
                _raise_module_unavailable(WorkflowType.CALIBRATE_STACK)
                raise AssertionError("unreachable")
        else:
            runner = _import_workflow_callable("mindie_agent.workflows.calibrate_stack", "run_calibrate_stack")
            if runner is not None:
                summary = runner(options=options, **call_kwargs)
            elif DEFAULT_WORKFLOW_REGISTRY.has(WorkflowType.CALIBRATE_STACK):
                summary = DEFAULT_WORKFLOW_REGISTRY.resolve(WorkflowType.CALIBRATE_STACK)(options, call_kwargs)
            else:
                _raise_module_unavailable(WorkflowType.CALIBRATE_STACK)
                raise AssertionError("unreachable")
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = _summary_to_tool_result(summary, op_id=op_id)
    threshold = _NO_SPILL_THRESHOLD if parsed.dry_run else SUMMARY_MAX_BYTES
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=threshold,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_status(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_status_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        summary = status_campaign(cdir)
        if summary is None:
            raise CampaignNotFoundError(campaign_id, cdir)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=summary.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_list(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_list_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        limit = _validate_positive_int(parsed.limit, flag="--limit") or 50
        root = resolve_campaigns_root(parsed.state_dir)
        summaries = list_campaigns(
            parsed.state_dir,
            workflow_type=parsed.workflow_type,
            state=parsed.state,
        )
        sliced = [s.to_dict() for s in summaries[:limit]]
        payload: dict[str, Any] = {
            "schema": "mindie-workflow-list/1",
            "state_dir": str(root),
            "total": len(summaries),
            "returned": len(sliced),
            "truncated": len(summaries) > len(sliced),
            "campaigns": sliced,
        }
        while sliced:
            if len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) < SUMMARY_MAX_BYTES:
                break
            sliced.pop()
            payload["returned"] = len(sliced)
            payload["truncated"] = True
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=payload,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_list_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_inspect(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_inspect_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        unit_filter = _validate_identifier(parsed.unit, field_name="--unit") if parsed.unit else None
        stage_filter = _validate_identifier(parsed.stage, field_name="--stage") if parsed.stage else None
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        data = inspect_campaign(cdir, unit_id=unit_filter, include_attempts=True)
        if data is None:
            raise CampaignNotFoundError(campaign_id, cdir)
        if unit_filter is not None and not data["units"]:
            raise InputPayloadError(
                f"Work unit {unit_filter!r} not found in campaign {campaign_id!r}.",
                error_code="UNIT_NOT_FOUND",
                remediation=f"Run `mindie-agent workflow inspect {campaign_id}` without --unit to list units.",
            )
        units = list(data["units"])
        if stage_filter is not None:
            units = [u for u in units if u.get("stage_id") == stage_filter]
        if parsed.failed_only:
            units = [
                u
                for u in units
                if u.get("state") in ("FAILED_RETRYABLE", "FAILED_TERMINAL", "UNKNOWN_EXTERNAL")
            ]
        data["units"] = units
        bounded = _bound_inspect_payload(data)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=bounded,
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_inspect_text,
        spill_threshold_bytes=_NO_SPILL_THRESHOLD,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_resume(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_resume_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        max_failures = _validate_positive_int(parsed.max_failures, flag="--max-failures")
        from_stage = _validate_identifier(parsed.from_stage, field_name="--from-stage") if parsed.from_stage else None
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        current = status_campaign(cdir)
        if current is None:
            raise CampaignNotFoundError(campaign_id, cdir)
        if current.unknown_unit_ids and not parsed.reconcile_confirmed:
            raise CampaignReconcileRequiredError(
                campaign_id,
                current.unknown_unit_ids,
                reconcile_command=current.reconcile_commands[0] if current.reconcile_commands else None,
            )

        options = WorkflowRunOptions(
            state_dir=parsed.state_dir,
            campaign_id=campaign_id,
            workers=1,
            resume=True,
            dry_run=parsed.dry_run,
            retry_failed=bool(parsed.retry_failed),
            max_failures=max_failures,
            from_stage=from_stage,
            reconcile_confirmed=bool(parsed.reconcile_confirmed),
        )
        resume_routes: Mapping[WorkflowType, tuple[str, str]] = {
            WorkflowType.CALIBRATE_STACK: ("mindie_agent.workflows.calibrate_stack", "resume_calibrate_stack"),
        }
        mod_name, attr_name = resume_routes[current.workflow_type]
        resumer = _import_workflow_callable(mod_name, attr_name)
        if resumer is not None:
            summary = resumer(campaign_id, options=options)
        elif DEFAULT_WORKFLOW_REGISTRY.has(current.workflow_type):
            summary = DEFAULT_WORKFLOW_REGISTRY.resolve(current.workflow_type)(
                options, {"campaign_id": campaign_id, "resume": True}
            )
        else:
            _raise_module_unavailable(current.workflow_type)
            raise AssertionError("unreachable")
        res = _summary_to_tool_result(summary, op_id=op_id)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_reconcile(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_reconcile_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        unit_id = _validate_identifier(str(parsed.unit), field_name="--unit")
        resolved_state = _parse_resolved_state(str(parsed.resolved))
        evidence = str(parsed.evidence).strip()
        if not evidence:
            raise InputPayloadError(
                "--evidence must be a non-empty audit explanation.",
                error_code="INVALID_ARGUMENTS",
                remediation="Provide verified evidence explaining the external unit outcome.",
            )
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        rec: ReconcileResult = reconcile_unit(cdir, unit_id, resolved_state, evidence)
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=rec.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        receipt_unconfirmed=rec.receipt_unconfirmed,
        receipt_warning=rec.receipt_warning,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_reconcile_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


def _cmd_abort(
    argv: Sequence[str], *, stdout: TextIO | None, stderr: TextIO | None
) -> int:
    as_json = scan_cli_modes(argv)[0]
    parser = _build_abort_parser(stdout=stdout, stderr=stderr)
    parsed = parse_with_exit_guard(parser, argv)
    if isinstance(parsed, int):
        return parsed
    as_json = bool(parsed.as_json or as_json)
    op_id = generate_op_id()
    try:
        campaign_id = _validate_identifier(str(parsed.campaign_id), field_name="campaign_id")
        cdir = resolve_campaigns_root(parsed.state_dir) / campaign_id
        summary = abort_campaign(cdir, reason=str(parsed.reason))
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id, stdout=stdout, stderr=stderr)

    res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=summary.to_dict(),
        submission=SubmissionState.COMMITTED,
        is_error=False,
        exit_code=ExitCode.OK,
        reportable=False,
        receipt_unconfirmed=summary.receipt_unconfirmed,
        receipt_warning=summary.receipt_warning,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_format_summary_text,
        spill_threshold_bytes=SUMMARY_MAX_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


_DISPATCH: Mapping[str, Callable[..., int]] = {
    "calibrate-stack": _cmd_calibrate_stack,
    "status": _cmd_status,
    "list": _cmd_list,
    "inspect": _cmd_inspect,
    "resume": _cmd_resume,
    "reconcile": _cmd_reconcile,
    "abort": _cmd_abort,
}


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entrypoint for `mindie[-agent] workflow <subcommand> [options]`."""
    reconfigure_stdio_utf8(skip=(stdout is not None or stderr is not None))
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    args = list(sys.argv[1:] if argv is None else argv)

    idx = next((i for i, token in enumerate(args) if token not in ("--json", "--schema")), len(args))
    remaining = args[idx:]
    as_json, has_schema = scan_cli_modes(args)
    if remaining and remaining[0] in ("-h", "--help"):
        out.write(_ROOT_USAGE)
        return 0
    if has_schema and not remaining:
        write_parser_schema(build_root_parser(stdout=out, stderr=err), stdout=out)
        return 0

    if not remaining:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem="Missing workflow subcommand.",
                expected=", ".join(SUBCOMMANDS),
                suggestion="Run 'mindie-agent workflow --schema'.",
                example="mindie-agent workflow list --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"Missing workflow subcommand (expected one of: {', '.join(SUBCOMMANDS)}).",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie-agent workflow --schema'.",
                    input_repair=(hint,),
                ),
                as_json=True,
                stdout=out,
                stderr=err,
            )
        out.write(_ROOT_USAGE)
        return 0

    sub, rest = remaining[0], args[:idx] + remaining[1:]

    handler = _DISPATCH.get(sub)
    if handler is None:
        if as_json:
            hint = InputRepairHint(
                field="subcommand",
                problem=f"Unknown workflow subcommand: {sub!r}",
                expected=", ".join(SUBCOMMANDS),
                suggestion="Run 'mindie-agent workflow --schema'.",
                example="mindie-agent workflow list --json",
            )
            return emit_error_result(
                InputPayloadError(
                    f"mindie-agent workflow: unknown subcommand: {sub}",
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Choose one of: {', '.join(SUBCOMMANDS)}.",
                    input_repair=(hint,),
                ),
                as_json=True,
                stdout=out,
                stderr=err,
            )
        err.write(
            f"mindie-agent workflow: unknown subcommand: {sub}\n"
            "Run 'mindie-agent workflow --help' for usage.\n"
        )
        return EXIT_USAGE_ERROR

    try:
        return normalize_exit_code(handler(rest, stdout=out, stderr=err))
    except KeyboardInterrupt as exc:
        return emit_error_result(exc, as_json=as_json, stdout=out, stderr=err)
    except MindieCoreError as exc:
        return emit_error_result(exc, as_json=as_json, stdout=out, stderr=err)
