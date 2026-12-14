# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lazy-loaded Agent-First CLI entrypoint for `mindie-agent kb <subcommand>`.

[Invariants]
- Built strictly on L1 core.cli_kit (AgentArgumentParser, emit_tool_result, emit_error_result,
  build_parser_schema, apply_input_file_defaults, reconfigure_stdio_utf8).
- All heavy domain modules import lazily inside subcommand handlers so `--help` and `--schema`
  stay zero-I/O and read-only subcommands never load sqlite3/state_store.
- Emits canonical 15-key mindie.result/1 JSON on stdout with zero raw stderr in `--json` mode.
- Uses unified exit codes strictly in {0, 1, 2, 3, 4, 10, 11, 130} (legacy exit 5 retired -> 10).
[Timeouts & Locks] Passes explicit Deadline to write/network subcommands.
[Side-Effect Policy] Read-only subcommands (query/explain/doctor/redact/publication-check/--schema)
perform zero disk writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    apply_input_file_defaults,
    emit_error_result,
    emit_tool_result,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    resolve_subparser,
    scan_cli_modes,
)
from mindie_agent.core.observability import generate_op_id, get_active_trace, register_trace_sink
from mindie_agent.core.outcome import (
    Deadline,
    EffectState,
    ExitCode,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.result import InputRepairHint, ToolResult
from mindie_agent.knowledge.api import MAX_EXPLAIN_TOKEN_BUDGET, MAX_QUERY_TOKEN_BUDGET

__all__ = (
    "build_parser",
    "main",
)


def _ok_result(
    payload: Any,
    *,
    message: str | None = None,
    receipt_unconfirmed: bool = False,
    receipt_warning: str | None = None,
    applied: bool = True,
) -> ToolResult[Any]:
    return ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=generate_op_id(),
        submission=SubmissionState.COMMITTED if applied else SubmissionState.NOT_SENT,
        is_error=False,
        exit_code=ExitCode.OK,
        payload=payload,
        message=message,
        receipt_unconfirmed=receipt_unconfirmed,
        receipt_warning=receipt_warning,
        effect_state=EffectState.COMPLETED if applied else EffectState.NOT_APPLIED,
    )


def _fail_result(
    payload: Any,
    *,
    exit_code: ExitCode,
    error_code: str,
    message: str,
    remediation: str | None = None,
    input_repair: tuple[InputRepairHint, ...] = (),
    outcome: OutcomeState = OutcomeState.FAILED,
    submission: SubmissionState = SubmissionState.NOT_SENT,
    effect_state: EffectState = EffectState.NOT_APPLIED,
    reportable: bool = False,
) -> ToolResult[Any]:
    return ToolResult(
        outcome=outcome,
        op_id=generate_op_id(),
        submission=submission,
        is_error=True,
        exit_code=exit_code,
        payload=payload,
        error_code=error_code,
        message=message,
        remediation=remediation,
        input_repair=input_repair,
        reportable=reportable,
        effect_state=effect_state,
        original_error=message,
    )


def _parse_json_mapping(raw: str | Mapping[str, Any] | None, *, flag: str = "--conditions") -> dict[str, Any] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, Mapping):
        return dict(raw)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object for {flag}")
    return parsed


_KB_PREVIEW_ARRAYS = (
    "revision_mismatches", "unresolved", "cards", "reference_cards", "top_events",
    "foundation_cards", "units", "requires", "stripped_l3_ids", "conditional_avoid",
    "known_ref_hits", "budget_excluded", "relocated_refs", "stale_ancestors",
)


def _kb_spill_preview(payload: Mapping[str, Any]) -> dict[str, Any]:
    preview = dict(payload)
    counts: dict[str, int] = {}
    preview["preview_counts"] = counts
    for key in _KB_PREVIEW_ARRAYS:
        if key in payload:
            counts[key] = len(payload[key])
            preview[key] = []
    for key in _KB_PREVIEW_ARRAYS[:5]:
        if key not in counts:
            continue
        for item in payload[key][:3]:
            preview[key].append(item)
            size = len(json.dumps(preview, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if size > 8 * 1024:
                preview[key].pop()
                break
    return preview


def _emit_read_response(response: Any, *, as_json: bool, message: str | None = None) -> int:
    if not response.budget_met and response.admitted_count == 0:
        return emit_tool_result(
            _fail_result(
                response,
                exit_code=ExitCode.USAGE_ERROR,
                error_code="KB_TOKEN_BUDGET_TOO_SMALL",
                message=f"Retry with at least {response.minimum_tokens} tokens.",
            ),
            as_json=as_json,
            summary_builder=_kb_spill_preview,
        )
    return emit_tool_result(
        _ok_result(response, message=message, applied=False),
        as_json=as_json,
        summary_builder=_kb_spill_preview,
    )


def _known_refs(args: argparse.Namespace) -> tuple[str, ...]:
    refs = args.known_refs
    if refs is None:
        return ()
    if not isinstance(refs, list) or not all(isinstance(ref, str) and ref.strip() for ref in refs):
        raise ValueError("known_refs must be an array of non-empty reference strings")
    return tuple(refs)


def _cmd_query(args: argparse.Namespace, leaf_parser: argparse.ArgumentParser, argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.api import KbQueryRequest
    from mindie_agent.knowledge.query_engine import create_read_engine

    if getattr(args, "input_file", None):
        apply_input_file_defaults(leaf_parser, args, args.input_file, cli_argv=argv)
    if not args.query or not str(args.query).strip():
        raise ValueError("kb query requires a non-empty query string (or 'query' in --input-file)")

    engine = create_read_engine(
        kb_root=args.kb_root,
        feeds_root=args.feeds_root,
        local_root=args.local_root,
    )
    nav_only = False if args.full else args.navigation_only

    req = KbQueryRequest(
        query=str(args.query),
        conditions=_parse_json_mapping(args.conditions),
        node_prefix=args.node_prefix,
        intent=args.intent,
        mode=args.mode,
        navigation_only=nav_only,
        known_refs=_known_refs(args),
        token_budget=args.token_budget,
    )
    resp = engine.kb_query(req)
    return _emit_read_response(resp, message=resp.remediation, as_json=as_json)


def _cmd_explain(args: argparse.Namespace, leaf_parser: argparse.ArgumentParser, argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.api import KbExplainRequest
    from mindie_agent.knowledge.query_engine import create_read_engine

    if getattr(args, "input_file", None):
        apply_input_file_defaults(leaf_parser, args, args.input_file, cli_argv=argv)
    raw_refs = tuple(args.refs or ())
    if not raw_refs:
        raise ValueError("kb explain requires at least one ref (or 'refs' in --input-file)")

    engine = create_read_engine(
        kb_root=args.kb_root,
        feeds_root=args.feeds_root,
        local_root=args.local_root,
    )
    req = KbExplainRequest(
        refs=raw_refs,
        conditions=_parse_json_mapping(args.conditions),
        intent=args.intent,
        known_refs=_known_refs(args),
        token_budget=args.token_budget,
    )
    resp = engine.kb_explain(req)
    return _emit_read_response(resp, as_json=as_json)


def _cmd_distill(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.api import QuickDistillInput
    from mindie_agent.knowledge.distill import (
        load_distill_payload,
        parse_distill_payload,
        run_distill,
        scaffold_distill_proposal,
    )
    from mindie_agent.knowledge.snapshot import SnapshotManager

    input_src = "-" if args.stdin else args.input_file
    has_quick = bool(args.title or args.observation)
    default_ws = Path(args.workspace_root).expanduser() if args.workspace_root else Path.cwd()
    payload = load_distill_payload(input_src) if input_src else None
    if payload is not None and args.update:
        payload["update_ref"] = args.update
    if payload is not None and args.force_new:
        payload["force_new"] = True
    if (args.update or (payload and payload.get("update_ref"))) and (
        args.force_new or (payload and payload.get("force_new"))
    ):
        raise ValueError("Choose either --update or --force-new.")
    existing_units = None
    if args.update or (payload is not None and payload.get("update_ref")):
        snapshot = SnapshotManager(kb_root=args.kb_root).current()
        existing_units = {unit.unit_id: unit for unit in snapshot.units}

    if payload is not None:
        task_state, ws_root, materials, proposal = parse_distill_payload(
            payload,
            default_workspace_root=default_ws,
            existing_units=existing_units,
        )
    elif has_quick:
        if not args.title or not args.observation:
            raise ValueError("Quick kb distill requires both --title and --observation")
        conds = _parse_json_mapping(args.conditions)
        quick = QuickDistillInput(
            title=args.title,
            observation=args.observation,
            root_cause=args.root_cause or "",
            fix=args.fix or "",
            domain=args.domain,
            tier=args.tier,
            evidence_paths=tuple(args.evidence or ()),
            conditions=conds or {},
            error_codes=tuple(args.error_code or ()),
            workspace_root=str(default_ws),
            update_ref=args.update,
            force_new=bool(args.force_new),
        )
        materials, proposal = scaffold_distill_proposal(
            quick, existing_units=existing_units, conditions_override=conds
        )
        task_state = "completed"
        ws_root = default_ws
    else:
        raise ValueError(
            "kb distill requires --title & --observation, or --input-file <path|->, or --stdin"
        )

    receipt = run_distill(
        task_state=task_state,
        workspace_root=ws_root,
        materials=materials,
        proposal=proposal,
        model_mode=args.model_mode,
        model_cmd=tuple(args.model_cmd) if args.model_cmd else None,
        kb_root=args.kb_root,
        config_home=args.config_home,
        dry_run=args.dry_run,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if receipt.ok:
        return emit_tool_result(
            _ok_result(receipt, message=receipt.reason, applied=receipt.action == "written"),
            as_json=as_json,
        )

    if receipt.reason.startswith("consent_denied:"):
        hint = InputRepairHint(
            field="privacy.json",
            problem=receipt.reason,
            expected="Authorized privacy tier and workspace root in privacy.json",
            suggestion=f"Authorize local capture with: mindie sharing allow-root {ws_root}",
            example=f"mindie sharing allow-root {ws_root}",
        )
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="CONSENT_DENIED",
                message=receipt.reason,
                remediation=hint.suggestion,
                input_repair=(hint,),
            ),
            as_json=as_json,
        )
    if receipt.reason == "redaction_blocked":
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.DOMAIN_GATE_3,
                error_code="REDACTION_BLOCKED",
                message="Track-1 local redaction blocked distillation due to sensitive content.",
            ),
            as_json=as_json,
        )
    remediation = None
    if receipt.action == "duplicate_detected":
        remediation = "Use --update with the current ref to revise this unit or --force-new to keep both."
    if receipt.reason in (
        "value_gate_rejected:l1_forbids_evidence_strength:single_observation",
        "value_gate_rejected:trivial_unreproduced_observation",
    ):
        remediation = "Supply supporting measurements with --evidence or submit an evidence-backed candidate."
    return emit_tool_result(
        _fail_result(
            receipt,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="DISTILL_REJECTED",
            message=receipt.reason or "Distillation rejected",
            remediation=remediation,
        ),
        as_json=as_json,
    )


def _cmd_sync(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.sync import run_sync

    receipt = run_sync(
        kb_root=args.kb_root,
        offline_bundle=args.offline_bundle,
        bundle_url=args.bundle_url,
        sha256sums_url=args.sha256sums_url,
        expected_sha256=args.expected_sha256,
        git_source=args.source,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if receipt.ok:
        return emit_tool_result(_ok_result(receipt, message=receipt.message), as_json=as_json)

    code = receipt.error_code or "SYNC_FAILED"
    if code in ("INCOMPLETE_AIRGAP_BUNDLE", "LONG_PATH_EXCEEDED"):
        exit_c = ExitCode.PRECONDITION_DENIED
    elif code in ("missing_sync_source", "sync_validation_failed"):
        exit_c = ExitCode.USAGE_ERROR
    else:
        exit_c = ExitCode.RUNTIME_ERROR
    return emit_tool_result(
        _fail_result(receipt, exit_code=exit_c, error_code=code, message=receipt.message or code),
        as_json=as_json,
    )


def _cmd_publish(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.publish import reconcile_intents, run_publish

    if args.reconcile and args.dry_run:
        raise ValueError("--dry-run cannot be combined with --reconcile")
    if args.reconcile:
        entries = reconcile_intents(
            kb_root=args.kb_root,
            batch_id=args.batch,
            mark_resolved=args.mark_resolved,
            mark_abandoned=args.mark_abandoned,
            deadline=Deadline.from_timeout(args.timeout),
        )
        return emit_tool_result(_ok_result({"ok": True, "reconciled": entries}), as_json=as_json)

    if not args.target_repo:
        raise ValueError("kb publish requires --target-repo unless --reconcile is passed")

    project_path = Path(args.workspace_root).expanduser() if args.workspace_root else Path.cwd()
    receipt = run_publish(
        target_repo=args.target_repo,
        forge=args.forge,
        base_branch=args.base_branch,
        unit_ids=tuple(args.unit_id) if args.unit_id else None,
        kb_root=args.kb_root,
        config_home=args.config_home,
        project_path=project_path,
        gitleaks_bin=args.gitleaks_bin,
        dry_run=args.dry_run,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if receipt.ok:
        return emit_tool_result(
            _ok_result(
                receipt,
                message=receipt.message,
                receipt_unconfirmed=receipt.receipt_unconfirmed,
                receipt_warning=receipt.receipt_warning,
                applied=receipt.state != "dry_run",
            ),
            as_json=as_json,
        )

    code = receipt.error_code or "PUBLISH_FAILED"
    if code in ("consent_denied", "local_only_unit_forbidden"):
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="SHARING_SCOPE_REQUIRED" if code == "consent_denied" else code.upper(),
                message=receipt.message,
            ),
            as_json=as_json,
        )
    if code == "outbound_redaction_blocked":
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.DOMAIN_GATE_3,
                error_code="OUTBOUND_REDACTION_BLOCKED",
                message=receipt.message,
            ),
            as_json=as_json,
        )
    if code == "unresolved_publish_intent":
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.DOMAIN_GATE_4,
                error_code="UNRESOLVED_PUBLISH_INTENT",
                message=receipt.message,
                remediation="Run `mindie-agent kb publish --reconcile` before retrying.",
            ),
            as_json=as_json,
        )
    if receipt.state == "unknown" or code in ("push_timeout_unknown", "forge_timeout_unknown"):
        return emit_tool_result(
            _fail_result(
                receipt,
                exit_code=ExitCode.UNCERTAIN,
                error_code=code.upper(),
                message=receipt.message,
                remediation="Run `mindie-agent kb publish --reconcile` to inspect remote state before retrying.",
                outcome=OutcomeState.UNKNOWN,
                submission=SubmissionState.UNCERTAIN,
                effect_state=EffectState.UNKNOWN,
            ),
            as_json=as_json,
        )
    if code in (
        "nothing_to_publish",
        "unit_not_found",
        "unit_too_large",
        "batch_too_large",
        "outbox_tampered",
        "outbox_schema_invalid",
        "outbox_dag_invalid",
        "invalid_branch_name",
        "invalid_target_repo",
    ):
        return emit_tool_result(
            _fail_result(receipt, exit_code=ExitCode.USAGE_ERROR, error_code=code.upper(), message=receipt.message),
            as_json=as_json,
        )
    return emit_tool_result(
        _fail_result(receipt, exit_code=ExitCode.RUNTIME_ERROR, error_code=code.upper(), message=receipt.message),
        as_json=as_json,
    )


def _cmd_redact(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.maintenance import run_redact_check

    repo_root = args.repo_root.resolve()
    report = run_redact_check(repo_root=repo_root, paths=args.paths)
    if report.ok:
        return emit_tool_result(_ok_result(report), as_json=as_json)
    return emit_tool_result(
        _fail_result(
            report,
            exit_code=ExitCode.DOMAIN_GATE_3,
            error_code="REDACTION_FINDINGS",
            message=f"Found {len(report.findings)} redaction finding(s).",
        ),
        as_json=as_json,
    )


def _cmd_lint(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.maintenance import run_lint

    report = run_lint(
        args.root,
        check_duplicates=args.check_duplicates,
        bump_revisions=args.bump_revisions,
        base_rev=args.base_rev,
        advisory_max_units=args.advisory_max_units,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if report.ok:
        return emit_tool_result(_ok_result(report), as_json=as_json)
    return emit_tool_result(
        _fail_result(report, exit_code=ExitCode.USAGE_ERROR, error_code="LINT_FAILED", message="KB lint failed."),
        as_json=as_json,
    )


def _cmd_publication_check(
    args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool
) -> int:
    from mindie_agent.knowledge.maintenance import run_publication_check

    report = run_publication_check(
        args.root,
        base_revision=args.base_revision,
        check_outbound_redaction=args.outbound_redaction,
        gitleaks_bin=args.gitleaks_bin,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if report.ok:
        return emit_tool_result(_ok_result(report), as_json=as_json)
    if report.redaction_blocked:
        return emit_tool_result(
            _fail_result(
                report,
                exit_code=ExitCode.DOMAIN_GATE_3,
                error_code="REDACTION_BLOCKED",
                message="Outbound publication check blocked by redaction gate.",
            ),
            as_json=as_json,
        )
    return emit_tool_result(
        _fail_result(
            report,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="PUBLICATION_CHECK_FAILED",
            message="Corpus publication check failed.",
        ),
        as_json=as_json,
    )


def _cmd_doctor(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.maintenance import run_doctor

    trace = get_active_trace()
    if trace is not None and trace.surface == "cli" and trace.command_or_tool == "kb":
        register_trace_sink(None)
    report = run_doctor(
        kb_root=args.kb_root,
        config_home=args.config_home,
        deadline=Deadline.from_timeout(args.timeout),
    )
    if report.ok:
        return emit_tool_result(_ok_result(report), as_json=as_json)
    if report.db_health == "drvfs_blocked":
        return emit_tool_result(
            _fail_result(
                report,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="DRVFS_UNSUPPORTED",
                message="KB state database resides on unsupported WSL2 DrvFS.",
            ),
            as_json=as_json,
        )
    if "corpora_empty" in report.warnings:
        return emit_tool_result(
            _fail_result(
                report,
                exit_code=ExitCode.RUNTIME_ERROR,
                error_code="CORPORA_EMPTY",
                message=report.remediation or "Knowledge base has 0 indexed units (corpora_empty).",
                remediation=report.remediation,
            ),
            as_json=as_json,
        )
    return emit_tool_result(
        _fail_result(
            report,
            exit_code=ExitCode.RUNTIME_ERROR,
            error_code="KB_DOCTOR_UNHEALTHY",
            message=f"KB doctor reported db_health={report.db_health}",
        ),
        as_json=as_json,
    )


def _cmd_index(args: argparse.Namespace, _leaf_parser: argparse.ArgumentParser, _argv: Sequence[str], as_json: bool) -> int:
    from mindie_agent.knowledge.snapshot import (
        build_snapshot,
        migrate_feed_pointer,
        resolve_kb_root,
        write_snapshot,
    )
    from mindie_agent.knowledge.state_store import list_recent_rejected_readonly

    kb_root = args.kb_root if args.kb_root is not None else resolve_kb_root()
    snapshots_dir = args.snapshots_dir if args.snapshots_dir is not None else (kb_root / "snapshots")
    if args.migrate_feed_pointer and any(
        path is not None for path in (args.feeds_root, args.local_root, args.snapshots_dir)
    ):
        raise ValueError("--migrate-feed-pointer requires the managed KB paths")
    avoid_pool = list_recent_rejected_readonly(kb_root / "kb-state.sqlite3", limit=200)
    feeds_root = migrate_feed_pointer(kb_root) if args.migrate_feed_pointer else args.feeds_root
    snap = build_snapshot(
        kb_root=kb_root if (args.feeds_root is None and args.local_root is None) else None,
        feeds_root=feeds_root,
        local_root=args.local_root,
        conditional_avoid_pool=avoid_pool,
    )
    out_path = write_snapshot(snap, snapshots_dir, migrating_feed_pointer=args.migrate_feed_pointer)
    payload = {
        "ok": True,
        "snapshot_file": str(out_path),
        "snapshot_digest": snap.snapshot_digest,
        "unit_count": len(snap.units),
        "vocab_digest": snap.vocab_digest,
    }
    return emit_tool_result(_ok_result(payload), as_json=as_json)


def _add_common_kb_flags(subparser: argparse.ArgumentParser) -> None:
    """Allow --json / --schema / --kb-root / --config-home after subcommands without clobbering prefix flags."""
    subparser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit mindie.result/1 JSON output.",
    )
    subparser.add_argument(
        "--schema",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit zero-I/O mindie-cli-schema/1 manifest and exit.",
    )
    subparser.add_argument(
        "--kb-root",
        type=Path,
        default=argparse.SUPPRESS,
        help="Override local KB root directory.",
    )
    subparser.add_argument(
        "--config-home",
        type=Path,
        default=argparse.SUPPRESS,
        help="Override config home (privacy.json).",
    )


def build_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-agent kb",
        description="Ascend L1-L4 graded knowledge engine and corpus governance CLI.",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit mindie.result/1 JSON output.")
    parser.add_argument("--schema", action="store_true", default=False, help="Emit zero-I/O CLI schema.")
    parser.add_argument("--kb-root", type=Path, default=None, help="Override local KB root directory.")
    parser.add_argument("--config-home", type=Path, default=None, help="Override config home (privacy.json).")

    sub = parser.add_subparsers(dest="subcommand", required=True)

    # query
    p_q = sub.add_parser("query", help="Search Ascend knowledge tree.")
    p_q.add_argument("query", nargs="?", default=None, help="Search query string.")
    p_q.add_argument("--input-file", default=None, help="JSON input file or '-' for flag defaults.")
    p_q.add_argument("--conditions", default=None, help="JSON object of observed conditions.")
    p_q.add_argument("--node-prefix", default=None, help="Optional directory node_path prefix.")
    p_q.add_argument("--intent", choices=("apply", "reference"), default="apply")
    p_q.add_argument("--mode", choices=("reuse", "explore"), default="reuse")
    nav_grp = p_q.add_mutually_exclusive_group()
    nav_grp.add_argument("--full", action="store_true", help="Include unit bodies (navigation_only=False).")
    nav_grp.add_argument(
        "--navigation-only",
        action="store_true",
        default=None,
        help="Return lightweight navigation cards only (disable adaptive inline expansion).",
    )
    p_q.add_argument("--known-ref", dest="known_refs", action="append", default=None, help="Known ref[@rev] to deduplicate.")
    p_q.add_argument(
        "--token-budget", type=int, default=None,
        help=f"Estimated output tokens (1..{MAX_QUERY_TOKEN_BUDGET}, default 8000).",
    )
    p_q.add_argument("--feeds-root", type=Path, default=None)
    p_q.add_argument("--local-root", type=Path, default=None)
    _add_common_kb_flags(p_q)
    p_q.set_defaults(handler=_cmd_query)

    # explain
    p_e = sub.add_parser("explain", help="Read full unit bodies and prerequisite closure by ref.")
    p_e.add_argument("refs", nargs="*", help="One or more canonical URIs, bare paths, or short slugs.")
    p_e.add_argument("--input-file", default=None, help="JSON input file or '-' for flag defaults.")
    p_e.add_argument("--conditions", default=None, help="JSON object of observed conditions.")
    p_e.add_argument("--intent", choices=("apply", "reference"), default="apply")
    p_e.add_argument("--known-ref", dest="known_refs", action="append", default=None)
    p_e.add_argument(
        "--token-budget", type=int, default=None,
        help=f"Estimated output tokens (1..{MAX_EXPLAIN_TOKEN_BUDGET}, default 16000).",
    )
    p_e.add_argument("--feeds-root", type=Path, default=None)
    p_e.add_argument("--local-root", type=Path, default=None)
    _add_common_kb_flags(p_e)
    p_e.set_defaults(handler=_cmd_explain)

    # distill (dual-mode: quick CLI flags + --input-file v1 / v2 / mindie-distill-candidate/1)
    p_d = sub.add_parser("distill", help="Active milestone C6 distillation into local/.")
    p_d.add_argument("--input-file", default=None, help="JSON payload file path or '-' for stdin.")
    p_d.add_argument("--stdin", action="store_true", help="Read JSON payload from stdin.")
    p_d.add_argument("--title", default=None, help="Quick-distill unit title.")
    p_d.add_argument("--observation", default=None, help="Quick-distill observed phenomenon/metric.")
    p_d.add_argument("--root-cause", default="", help="Quick-distill root cause.")
    p_d.add_argument("--fix", default="", help="Quick-distill verified fix or workaround.")
    p_d.add_argument("--domain", default=None, help="Target corpus node_path (e.g. vllm-ascend/aclgraph).")
    p_d.add_argument("--tier", choices=("auto", "L1", "L2", "L3", "L4"), default="auto")
    p_d.add_argument("--evidence", action="append", default=None, help="Local evidence file path(s).")
    p_d.add_argument("--conditions", default=None, help="JSON object of applicability conditions.")
    p_d.add_argument("--error-code", action="append", default=None, help="CANN/RTS error signature(s).")
    p_d.add_argument("--workspace-root", default=None, help="Workspace path for privacy consent scope.")
    p_d.add_argument("--update", default=None, help="Existing unit ref to update in place.")
    p_d.add_argument("--force-new", action="store_true", help="Bypass duplicate check and create new unit.")
    p_d.add_argument("--model-mode", choices=("off", "explicit"), default="off")
    p_d.add_argument("--model-cmd", nargs="*", default=None)
    p_d.add_argument("--dry-run", action="store_true")
    p_d.add_argument("--timeout", type=float, default=30.0)
    _add_common_kb_flags(p_d)
    p_d.set_defaults(handler=_cmd_distill)

    # sync
    p_s = sub.add_parser("sync", help="Atomically sync public corpora into feeds/ without touching local/.")
    p_s.add_argument("--offline-bundle", type=Path, default=None)
    p_s.add_argument("--bundle-url", default=None)
    p_s.add_argument("--sha256sums-url", default=None)
    p_s.add_argument("--expected-sha256", default=None)
    p_s.add_argument("--source", default=None, help="Optional shallow git URL.")
    p_s.add_argument("--timeout", type=float, default=120.0)
    _add_common_kb_flags(p_s)
    p_s.set_defaults(handler=_cmd_sync)

    # publish
    p_p = sub.add_parser("publish", help="Explicit outbound publish or read-only --reconcile.")
    p_p.add_argument("--target-repo", default="")
    p_p.add_argument("--forge", choices=("github", "gitcode", "gitlab", "gitea", "git"), default="git")
    p_p.add_argument("--base-branch", default="main")
    p_p.add_argument("--unit-id", action="append", default=None)
    p_p.add_argument("--workspace-root", "--project-path", dest="workspace_root", default=None)
    p_p.add_argument("--gitleaks-bin", type=Path, default=None)
    p_p.add_argument("--dry-run", action="store_true", help="Validate a publication without submitting it.")
    p_p.add_argument("--reconcile", action="store_true")
    p_p.add_argument("--batch", default=None)
    p_p.add_argument("--mark-resolved", action="store_true")
    p_p.add_argument("--mark-abandoned", action="store_true")
    p_p.add_argument("--timeout", type=float, default=120.0)
    _add_common_kb_flags(p_p)
    p_p.set_defaults(handler=_cmd_publish)

    # redact
    p_r = sub.add_parser("redact", help="Scan repo .py source files, docs, and corpora for secrets/PII.")
    p_r.add_argument("--check", action="store_true", default=True)
    p_r.add_argument("--repo-root", type=Path, default=Path("."))
    p_r.add_argument("--paths", nargs="*", default=None)
    _add_common_kb_flags(p_r)
    p_r.set_defaults(handler=_cmd_redact)

    # lint
    p_l = sub.add_parser("lint", help="Run static schema, graph, duplicate, and revision-bump lint.")
    p_l.add_argument("--root", type=Path, default=Path("."))
    p_l.add_argument("--check-duplicates", action="store_true")
    p_l.add_argument("--bump-revisions", action="store_true")
    p_l.add_argument("--base-rev", default=None)
    p_l.add_argument("--advisory-max-units", type=int, default=25)
    p_l.add_argument("--timeout", type=float, default=60.0)
    _add_common_kb_flags(p_l)
    p_l.set_defaults(handler=_cmd_lint)

    # publication-check
    p_pc = sub.add_parser("publication-check", help="Streaming zero-trust mindie-corpus/3 CI gate.")
    p_pc.add_argument("--root", type=Path, default=Path("."))
    p_pc.add_argument("--base-revision", default=None)
    p_pc.add_argument("--outbound-redaction", action="store_true")
    p_pc.add_argument("--gitleaks-bin", type=Path, default=None)
    p_pc.add_argument("--timeout", type=float, default=60.0)
    _add_common_kb_flags(p_pc)
    p_pc.set_defaults(handler=_cmd_publication_check)

    # doctor
    p_doc = sub.add_parser("doctor", help="Strictly read-only health check creating zero files/DBs.")
    p_doc.add_argument("--timeout", type=float, default=15.0)
    _add_common_kb_flags(p_doc)
    p_doc.set_defaults(handler=_cmd_doctor)

    # index
    p_idx = sub.add_parser("index", help="Build and atomically write mindie-graded-index/3 snapshot.")
    p_idx.add_argument("--feeds-root", type=Path, default=None)
    p_idx.add_argument("--local-root", type=Path, default=None)
    p_idx.add_argument("--snapshots-dir", type=Path, default=None)
    p_idx.add_argument(
        "--migrate-feed-pointer", action="store_true",
        help="Migrate the managed legacy feed pointer and rebuild its pinned snapshot.",
    )
    _add_common_kb_flags(p_idx)
    p_idx.set_defaults(handler=_cmd_index)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    reconfigure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json, _ = scan_cli_modes(raw_argv)
    parser = build_parser()
    leaf_parser = resolve_subparser(parser, raw_argv)
    if isinstance(leaf_parser, AgentArgumentParser):
        leaf_parser._agent_json_mode = as_json
    args = parse_with_exit_guard(parser, raw_argv)
    if isinstance(args, int):
        return args

    effective_json = bool(getattr(args, "json", False)) or as_json
    from mindie_agent.core.outcome import DrvFSUnsupportedError
    from mindie_agent.core.platform import is_wsl_drvfs
    from mindie_agent.knowledge.budget import KnowledgeBudgetError
    from mindie_agent.knowledge.snapshot import resolve_kb_root

    try:
        arg_map = vars(args)
        subcmd = arg_map.get("subcommand")
        if subcmd in ("query", "explain", "distill", "sync", "publish", "doctor", "index"):
            raw_kb_root = arg_map.get("kb_root")
            kb_root = (
                Path(raw_kb_root).expanduser()
                if raw_kb_root is not None
                else resolve_kb_root()
            )
            for cand in (
                kb_root,
                arg_map.get("feeds_root"),
                arg_map.get("local_root"),
                arg_map.get("snapshots_dir"),
            ):
                if cand is not None:
                    p = Path(cand).expanduser()
                    if is_wsl_drvfs(p):
                        raise DrvFSUnsupportedError(p, "drvfs")
        return int(args.handler(args, leaf_parser, raw_argv, effective_json))
    except KnowledgeBudgetError as exc:
        return emit_tool_result(
            _fail_result(
                {"budget_met": False, "minimum_tokens": exc.minimum_tokens},
                exit_code=ExitCode.USAGE_ERROR,
                error_code="KB_TOKEN_BUDGET_TOO_SMALL",
                message=str(exc),
            ),
            as_json=effective_json,
        )
    except BaseException as exc:
        return emit_error_result(exc, as_json=effective_json)
