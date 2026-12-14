# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Consolidated lazy L3 CLI workflow orchestrator (`<=250 L`, zero L2 cross-edges — `S7`/`RT-06`).

[Role] L3 compositions: `dbg triage` KB auto-match (<=3 refs), `exp verify|promote-to-kb`, universal `--schema`/`--json`.
[Invariants] Strictly <=250 L; zero L2 cycles; TimeoutError before OSError; zero silent suppression.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core import cli_kit
from mindie_agent.core.artifacts import read_active_campaign, read_run_manifest
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.platform import resolve_data_home
from mindie_agent.core.result import DegradedReason, ToolResult

__all__ = ("lookup_triage_kb_matches", "run_dbg_cli", "run_exp_cli", "wrap_json_cli_error")


def lookup_triage_kb_matches(terms: Sequence[str], *, kb_root: Path | None = None, limit: int = 3) -> tuple[list[dict[str, Any]], str | None]:
    """Read-only KB lookup returning <=3 compact KbMatchRef dicts (and optional degraded error)."""
    q = " ".join(t.strip() for t in terms if isinstance(t, str) and t.strip()).strip()
    if not q:
        return [], None
    cap = max(1, min(int(limit), 3))
    try:
        from mindie_agent.knowledge.api import KbQueryRequest
        from mindie_agent.knowledge.query_engine import create_read_engine
        resp = create_read_engine(kb_root=kb_root).kb_query(KbQueryRequest(query=q, intent="reference", mode="reuse", navigation_only=True))
        cards = resp.cards or resp.reference_cards
        return [{"ref": c.ref, "unit_id": c.unit_id, "title": c.title, "tier": c.tier, "score": round(float(c.score), 4)} for c in cards[:cap]], None
    except TimeoutError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        return [], f"{type(exc).__name__}: {exc}"


def run_dbg_cli(argv: Sequence[str] | None = None, *, kb_lookup: Callable[[Sequence[str]], tuple[list[dict[str, Any]], str | None]] | None = None) -> int:
    """L3 `dbg`/`debug` CLI wrapper enriching typed `TriageReport` with <=3 read-only KB matches before rendering."""
    from mindie_agent.debugger import cli as dbg_cli
    args = list(sys.argv[1:] if argv is None else argv)
    pre = args[: args.index("--")] if "--" in args else args
    idx = args.index("triage") if next((t for t in pre if not t.startswith("-")), "") == "triage" else -1
    if idx < 0 or any(t in ("-h", "--help", "--schema") for t in pre) or any(t != "--json" for t in args[:idx]):
        return int(dbg_cli.main(args))
    triage_args = args[:idx] + args[idx + 1 :]
    cli_kit.reconfigure_stdio_utf8()
    parser = dbg_cli._build_triage_parser()
    try:
        ns = parser.parse_args(triage_args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)
    as_json = bool(ns.as_json or cli_kit.scan_cli_modes(triage_args)[0])
    try:
        if ns.input_file is not None:
            cli_kit.apply_input_file_defaults(parser, ns, ns.input_file, cli_argv=triage_args)
        if ns.stdin and sys.stdin is None:
            raise MindieCoreError("debug triage error: stdin is unavailable (pythonw / detached stream)", error_code="STDIN_UNAVAILABLE", remediation="Pass --file, --root, or --text instead of --stdin.", reportable=False, exit_code=ExitCode.RUNTIME_ERROR, effect_state=EffectState.NOT_APPLIED, retryable=False)
        report = dbg_cli.redact_triage_report(dbg_cli.triage_bounded_stream(sys.stdin, max_bytes=dbg_cli.MAX_STDIN_BYTES, source_name="<stdin>", include_guide=bool(ns.guide), proc_audit=(dbg_cli.audit_proc_pid(ns.pid) if ns.pid is not None else None), tid=ns.tid) if ns.stdin else dbg_cli.triage_ascend_plog(target_spec=ns.target, files=ns.files, root=ns.root, text=ns.text, pid=ns.pid, tid=ns.tid, latest=int(ns.latest), window_sec=int(ns.window_sec), include_guide=bool(ns.guide)))
        dbg_cli.verify_triage_payload_contract(report)
    except TimeoutError:
        raise
    except (MindieCoreError, FileNotFoundError, PermissionError, ValueError, OSError, KeyboardInterrupt) as exc:
        return cli_kit.emit_error_result(exc, as_json=as_json)
    diag_id, diag_warn = dbg_cli._record_triage_diagnostics(report)
    terms = [str(v) for v in (report.root_cause_code, report.root_cause_category, report.domain) if v]
    matches, deg_err = (kb_lookup or lookup_triage_kb_matches)(terms) if terms else ([], None)
    payload = cli_kit.to_json_compatible(report)
    if isinstance(payload, dict):
        payload["kb_matches"] = list(matches[:3])
        if diag_id is not None:
            payload["diagnostics_incident_id"] = diag_id
    is_err, err_msg = report.status == "error", (report.next_actions[0] if (report.status == "error" and report.next_actions) else None)
    deg_reasons = (DegradedReason(code="kb_auto_match_failed", component="cli.workflows", fallback_used="none", original_error=deg_err, impact="kb_matches omitted"),) if deg_err else ()
    res = ToolResult(outcome=OutcomeState.FAILED if is_err else OutcomeState.SUCCEEDED, op_id=generate_op_id(), payload=payload, submission=SubmissionState.COMMITTED, is_error=is_err, exit_code=ExitCode.RUNTIME_ERROR if is_err else ExitCode.OK, error_code="TRIAGE_ERROR" if is_err else None, message=err_msg, remediation=err_msg, reportable=False, receipt_unconfirmed=bool(diag_warn), receipt_warning=diag_warn, effect_state=EffectState.FAILED if is_err else EffectState.COMPLETED, degraded=bool(deg_reasons), degraded_reasons=deg_reasons)
    if not as_json and deg_err and not matches:
        sys.stderr.write(f"dbg triage kb lookup warning: {deg_err}\n")
    if not as_json and diag_warn:
        sys.stderr.write(f"dbg triage diagnostics warning: {diag_warn}\n")
    return cli_kit.emit_tool_result(res, as_json=as_json, text_renderer=lambda _p: dbg_cli._format_triage_text(report).rstrip("\n") + ("\n  kb_matches:\n" + "\n".join(f"    - [{m.get('tier', 'L?')}] {m.get('title') or m.get('unit_id') or m.get('ref')} ({m.get('ref')})" for m in matches[:3]) if matches else "") + "\n")


def _parse_exp_args(p: cli_kit.AgentArgumentParser, rest: list[str]) -> argparse.Namespace | int:
    p.add_argument("--exp", "--exp-id", dest="exp_id", default=None)
    p.add_argument("--campaign", default=None)
    p.add_argument("--ledger", "--db", dest="ledger", type=Path, default=None)
    p.add_argument("--data-home", type=Path, default=None)
    p.add_argument("--json", dest="as_json", action="store_true")
    try:
        return p.parse_args(rest)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else int(ExitCode.USAGE_ERROR)


def _resolve_exp_ctx(exp_id: str | None, campaign_id: str | None, data_home: Path | None) -> tuple[str, str]:
    active = read_active_campaign(data_home=data_home) or {}
    exp = exp_id or active.get("exp_id")
    if not exp:
        raise cli_kit.InputPayloadError("Missing --exp <exp_id> (and no active-campaign.json found).", error_code="MISSING_EXP_ID")
    manifest = read_run_manifest(exp, data_home=data_home) if campaign_id is None else None
    camp = campaign_id or (manifest.campaign_id if manifest else None) or active.get("campaign_id")
    if not camp:
        raise cli_kit.InputPayloadError(f"Missing --campaign <id> for experiment {exp!r}.", error_code="MISSING_CAMPAIGN")
    return exp, camp


def _run_exp_promote_to_kb(rest: list[str], op_id: str) -> int:
    p = cli_kit.AgentArgumentParser(prog="mindie-agent exp promote-to-kb", description="Promote verified experiment to local KB via kb distill.")
    for name in ("--title", "--observation", "--root-cause", "--fix"):
        p.add_argument(name, default=None)
    p.add_argument("--domain", default="performance")
    p.add_argument("--tier", choices=("L1", "L2", "L3", "L4"), default="L2")
    for flag in ("--kb-root", "--config-home", "--workspace-root"):
        p.add_argument(flag, type=Path, default=None)
    for flag in ("--dry-run", "--allow-unverified"):
        p.add_argument(flag, action="store_true")
    ns = _parse_exp_args(p, rest)
    if isinstance(ns, int):
        return ns
    as_json, data_home = bool(ns.as_json or cli_kit.scan_cli_modes(rest)[0]), ns.data_home or resolve_data_home()
    from mindie_agent.exp.cli import _default_ledger_path
    from mindie_agent.exp.ledger import (
        ExperimentLedger,
        ExperimentNotFoundError,
        build_distill_candidate,
    )
    try:
        from mindie_agent.knowledge.distill import parse_distill_payload, run_distill
        exp_id, camp = _resolve_exp_ctx(ns.exp_id, ns.campaign, data_home)
        ledger_path = ns.ledger if ns.ledger is not None else _default_ledger_path()
        verified = ExperimentLedger(db_path=ledger_path, data_home=data_home).verify_experiment(camp, exp_id)
        cand = build_distill_candidate(
            verified, title=ns.title, domain=ns.domain, tier=ns.tier, observation=ns.observation,
            root_cause=ns.root_cause, fix=ns.fix, require_distill_ready=not ns.allow_unverified,
        )
        # The ledger always exports AB/BA statistics. KB reserves ablation_receipt
        # for an independently reproduced report. A verified single experiment
        # retains its fingerprint and artifact hashes as a single observation.
        gate = verified.record.gate_verdict
        kb_input = cand
        if (
            ns.tier in ("L2", "L3") and gate.distill_ready and gate.ablation_retained is None
            and len(verified.record.parent_exp_ids) < 2
            and not any(item.ref.schema.startswith("mindie-bench-ablation/") for item in verified.artifacts)
        ):
            kb_input = {**cand, "ablation_receipt": None}
        task_state, ws_root, materials, proposal = parse_distill_payload(
            kb_input, default_workspace_root=(ns.workspace_root.expanduser() if ns.workspace_root else Path.cwd())
        )
        rcpt = run_distill(task_state=task_state, workspace_root=ws_root, materials=materials, proposal=proposal, kb_root=ns.kb_root, config_home=ns.config_home, dry_run=ns.dry_run)
        payload = {"exp_id": exp_id, "campaign_id": camp, "candidate": kb_input, "distill_receipt": rcpt}
        if rcpt.ok:
            res: ToolResult[Any] = ToolResult(outcome=OutcomeState.SUCCEEDED, op_id=op_id, payload=payload, exit_code=ExitCode.OK)
        elif rcpt.reason.startswith("consent_denied:"):
            res = ToolResult(outcome=OutcomeState.FAILED, op_id=op_id, payload=payload, is_error=True, exit_code=ExitCode.PRECONDITION_DENIED, error_code="CONSENT_DENIED", message=rcpt.reason, remediation=f"mindie sharing allow-root {ws_root}", effect_state=EffectState.NOT_APPLIED)
        elif rcpt.reason == "value_gate_rejected:ablation_requires_verified_hash_linked_evidence":
            res = ToolResult(
                outcome=OutcomeState.FAILED, op_id=op_id, payload=payload, is_error=True,
                exit_code=ExitCode.USAGE_ERROR, error_code="DISTILL_REJECTED", message=rcpt.reason,
                remediation=(
                    "Supply a mindie-distill-candidate/1 containing the full mindie-bench-ablation/1 "
                    "report in ablation_receipt, its evidence/... path in evidence_refs and the "
                    "report file SHA-256 in fingerprint.source_digest. Validate with "
                    "mindie kb distill --input-file candidate.json --dry-run --json"
                ),
                effect_state=EffectState.NOT_APPLIED,
            )
        else:
            ec = ExitCode.DOMAIN_GATE_3 if rcpt.reason == "redaction_blocked" else ExitCode.RUNTIME_ERROR
            res = ToolResult(outcome=OutcomeState.FAILED, op_id=op_id, payload=payload, is_error=True, exit_code=ec, error_code=rcpt.reason.upper(), message=rcpt.reason, effect_state=EffectState.NOT_APPLIED)
        return cli_kit.emit_tool_result(res, as_json=as_json, data_home=data_home)
    except ExperimentNotFoundError as exc:
        err: ToolResult[None] = ToolResult(outcome=OutcomeState.FAILED, op_id=op_id, submission=SubmissionState.NOT_SENT, is_error=True, exit_code=ExitCode.PRECONDITION_DENIED, error_code="EXPERIMENT_NOT_FOUND", message=str(exc), remediation=f"Check recorded experiments via `mindie exp status --campaign {exc.campaign_id}`.", reportable=False, effect_state=EffectState.NOT_APPLIED)
        return cli_kit.emit_tool_result(err, as_json=as_json)
    except KeyError as exc:
        err = ToolResult(outcome=OutcomeState.FAILED, op_id=op_id, submission=SubmissionState.NOT_SENT, is_error=True, exit_code=ExitCode.USAGE_ERROR, error_code="CAMPAIGN_NOT_FOUND", message=str(exc.args[0]) if exc.args else str(exc), remediation="Initialize the campaign first via `mindie exp init --campaign <id>`.", reportable=False, effect_state=EffectState.NOT_APPLIED)
        return cli_kit.emit_tool_result(err, as_json=as_json)
    except Exception as exc:
        return cli_kit.emit_error_result(exc, as_json=as_json, op_id=op_id)


def _run_remote_plan(target: str, preview_args: tuple[str, ...]) -> Mapping[str, object]:
    """Only send a read-only planning command to the host that owns the C7 report."""
    from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
    from mindie_agent.offload.executor import execute_offloaded, require_success_json
    from mindie_agent.offload.router import route_workload

    policy = OffloadPolicy(tier=WorkloadTier.T2, command_domain="exp", command_name="task",
                           target=target, requires_zero_raw_pull=True)
    argv = ("python3", "-m", "mindie_agent", "exp", "task", "plan", *preview_args)
    receipt = execute_offloaded(policy, route_workload(policy), argv, require_json_summary=True)
    return require_success_json(receipt)


def run_exp_cli(argv: Sequence[str] | None = None) -> int:
    """L3 `exp` CLI orchestrator for `promote-to-kb`, delegating all else to `exp.cli`."""
    from mindie_agent.exp import cli as exp_cli
    cli_kit.reconfigure_stdio_utf8()
    args = list(sys.argv[1:] if argv is None else argv)
    pre = args[: args.index("--")] if "--" in args else args
    first = next((t for t in pre if not t.startswith("-")), "")
    if first == "promote-to-kb" and "--schema" not in pre:
        idx = args.index(first)
        return _run_exp_promote_to_kb(args[:idx] + args[idx + 1 :], generate_op_id())
    return int(exp_cli.run_cli(args, run_remote_plan=_run_remote_plan))


def wrap_json_cli_error(parser: argparse.ArgumentParser, rc: int, captured_out: str, captured_err: str) -> int:
    """Normalize legacy argparse/coord exit-2 errors into canonical 15-key `mindie.result/1` with 0 stderr."""
    msg, err_code, remed, payload = captured_err.strip() or f"Invalid arguments for {parser.prog!r}.", "INVALID_ARGUMENTS", f"Run '{parser.prog} --schema'.", None
    if captured_out.strip():
        try:
            parsed = json.loads(captured_out)
        except json.JSONDecodeError as exc:
            parsed = {"raw_output": captured_out.strip(), "parse_error": str(exc)}
        if isinstance(parsed, dict):
            payload = parsed
            msg, err_code, remed = str(parsed.get("message") or msg), str(parsed.get("error_code") or err_code).upper(), str(parsed.get("remediation") or remed)
    hint = cli_kit.build_cli_repair_hint(parser, msg)
    res: ToolResult[Any] = ToolResult(outcome=OutcomeState.FAILED, op_id=generate_op_id(), submission=SubmissionState.NOT_SENT, is_error=True, exit_code=ExitCode.USAGE_ERROR if rc == 2 else ExitCode.RUNTIME_ERROR, payload=payload, error_code=err_code, message=msg, remediation=remed, input_repair=(hint,), reportable=False, effect_state=EffectState.NOT_APPLIED, original_error=msg, retryable=False)
    return cli_kit.emit_tool_result(res, as_json=True)
