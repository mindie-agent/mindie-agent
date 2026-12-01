# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy CLI entrypoint for `mindie-agent exp {init,propose,screen-import,record,gate,status,export}`.

[Role] Expose T0 local experiment ledger management wired directly onto L1 `core.cli_kit`
(`AgentArgumentParser`, `--schema`, `--json`, `--input-file`, valid-JSON spill, Receipt Honesty)
and L1 `core.artifacts` (`RunManifest` linking & `mindie-distill-candidate/1` export).
[Invariants]
- Zero resident MCP tools; zero torch/torch_npu imports; zero `mindie_agent.cli` or `mindie_agent.integrations` imports.
- Zero copy-pasted `io_args` helpers; all parsing, JSON framing, and error envelopes live in `core.cli_kit`.
- `LOCK_DEFERRED` (`LockContentionError`, exit 11) maps to `outcome="failed"`, `effect_state="not_applied"`, `retryable=True`.
- `exp gate` exits 0 on `submit`, 3 (`ExitCode.DOMAIN_GATE_3`) on `duplicate`/`screened_out`/`budget_exhausted`.
- `exp record` fails fast (exit 2) on all-zero `.so` SHA or unmeasured speedup multiplication.
- `PROGRESS.md` or `RunManifest` write failure preserves DB commit with exit 0 and `receipt_unconfirmed=True`.
[Timeouts & Locks] Local SQLite + git operations governed by `Deadline` in `exp.ledger`.
[Side-Effect Policy] Only mutates configured `--ledger` SQLite DB, sibling `PROGRESS.md`, `RunManifest`, and export files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.artifacts import read_active_campaign
from mindie_agent.core.cli_kit import (
    DEFAULT_MAX_INPUT_BYTES,
    AgentArgumentParser,
    InputPayloadError,
    build_parser_schema,
    emit_error_result,
    emit_tool_result,
    load_json_input_file,
    parse_with_exit_guard,
    reconfigure_stdio_utf8,
    resolve_subparser,
    scan_cli_modes,
    write_parser_schema,
)
from mindie_agent.core.io import safe_read_bounded, sha256_file
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    LockContentionError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.platform import resolve_data_home, resolve_exp_ledger_path
from mindie_agent.core.result import ToolResult, attach_receipt_warning
from mindie_agent.exp.api import (
    ExperimentFingerprint,
    LoadedNativeLib,
    TrialMeasurement,
)
from mindie_agent.exp.evaluator import (
    UnmeasuredCompositeSpeedupError,
    parse_compare_trials,
    parse_pr_ab_trials,
    parse_run_status,
)
from mindie_agent.exp.ledger import (
    ExperimentLedger,
    build_experiment_fingerprint,
    get_run_manifest,
    link_run_artifact,
    parse_loaded_so_spec,
    sanitize_runtime_env,
)

__all__ = ("build_parser", "main", "run", "run_cli")

# The L3 promote-to-KB route still imports this name.
_default_ledger_path = resolve_exp_ledger_path


def _make_ledger(args: argparse.Namespace) -> ExperimentLedger:
    db_path = Path(args.ledger) if args.ledger else resolve_exp_ledger_path()
    progress_path = Path(args.progress) if args.progress else db_path.parent / "PROGRESS.md"
    data_home = Path(args.ledger).parent if args.ledger else None
    return ExperimentLedger(db_path, progress_path=progress_path, data_home=data_home)


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ledger",
        default=None,
        help="Path to exp-ledger.sqlite3 (default: $MINDIE_EXP_LEDGER or $MINDIE_DATA_HOME/exp-ledger.sqlite3)",
    )
    parser.add_argument(
        "--progress",
        default=None,
        help="Path to PROGRESS.md (default: sibling of --ledger)",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit single structured mindie.result/1 JSON object to stdout",
    )
    parser.add_argument(
        "--input-file",
        dest="input_file",
        default=None,
        help="Read UTF-8/UTF-8-SIG JSON payload from file path or '-' (stdin)",
    )


def build_parser() -> AgentArgumentParser:
    """Build `AgentArgumentParser` for `mindie-agent exp` subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    _add_common_flags(common)

    parser = AgentArgumentParser(
        prog="mindie-agent exp",
        description="Unified scientific experiment ledger, AB/BA gates, and model-free stagnation detection.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # init
    p_init = sub.add_parser("init", parents=[common], help="Initialize an optimization campaign")
    p_init.add_argument("--campaign", required=True, help="Unique campaign identifier")
    p_init.add_argument("--goal", default="", help="Campaign optimization goal")
    p_init.add_argument("--metric-name", default="throughput_tok_s", help="Primary metric name")
    p_init.add_argument(
        "--direction",
        choices=("maximize", "minimize"),
        default="maximize",
        help="Metric optimization direction",
    )
    p_init.add_argument("--min-speedup", type=float, default=1.05, help="Minimum speedup ratio")
    p_init.add_argument("--noise-margin", type=float, default=0.01, help="Half-width of noise band")
    p_init.add_argument("--max-runs", type=int, default=None, help="Hard cap on campaign runs")
    p_init.add_argument(
        "--max-card-seconds", type=float, default=None, help="Hard cap on NPU card seconds"
    )
    p_init.add_argument(
        "--exist-ok", action="store_true", help="Succeed idempotently if campaign already exists"
    )

    # propose
    p_prop = sub.add_parser(
        "propose",
        parents=[common],
        help="Compute source fingerprint and preview pre-submission dedup/screen/budget gate",
    )
    p_prop.add_argument("--campaign", required=True, help="Campaign identifier")
    p_prop.add_argument("--repo", required=True, help="Target Git repository or worktree path")
    p_prop.add_argument("--config-key", required=True, help="Canonical runtime/model config key")
    p_prop.add_argument("--hypothesis", required=True, help="Falsifiable experiment hypothesis")
    p_prop.add_argument("--scope-json", default=None, help="Optional JSON file of scope conditions")
    p_prop.add_argument("--candidate-id", default=None, help="Optional sim screen candidate_id")
    p_prop.add_argument(
        "--native-lib",
        action="append",
        default=[],
        help="Local native .so path to hash (repeatable)",
    )
    p_prop.add_argument(
        "--loaded-so",
        action="append",
        default=[],
        help="Remote verified `<path>:<sha256>` native library proof (repeatable)",
    )

    # screen-import
    p_scr = sub.add_parser(
        "screen-import",
        parents=[common],
        help="Import sim-screen-result/1 candidates (infra errors strictly preserved as pending)",
    )
    p_scr.add_argument("--campaign", required=True, help="Campaign identifier")
    p_scr.add_argument(
        "--screen-file",
        default=None,
        help="Path to sim-screen-result/1 JSON file or '-' (falls back to --input-file)",
    )

    # gate
    p_gate = sub.add_parser(
        "gate",
        parents=[common],
        help="Run hard pre-submission gate (exit 0=submit, 3=duplicate/screened_out/budget_exhausted)",
    )
    p_gate.add_argument("--campaign", required=True, help="Campaign identifier")
    p_gate.add_argument("--repo", default=None, help="Target Git repository or worktree path")
    p_gate.add_argument(
        "--source-digest",
        default=None,
        help="Precomputed sha256:<64hex> source digest (alternative to --repo)",
    )
    p_gate.add_argument("--config-key", required=True, help="Canonical runtime/model config key")
    p_gate.add_argument("--scope-json", default=None, help="Optional JSON file of scope conditions")
    p_gate.add_argument("--candidate-id", default=None, help="Optional sim screen candidate_id")
    p_gate.add_argument(
        "--force-override",
        action="store_true",
        help="Explicitly override a screened_out sim pre-screen verdict",
    )

    # record
    p_rec = sub.add_parser(
        "record",
        parents=[common],
        help="Validate native library proofs, anti-multiply guard, and 4-stage AB/BA gate and commit experiment",
    )
    p_rec.add_argument("--campaign", required=True, help="Campaign identifier")
    p_rec.add_argument("--exp-id", required=True, help="Unique experiment identifier")
    p_rec.add_argument(
        "--evidence-file",
        default=None,
        help="Path to evidence JSON file or '-' (falls back to --input-file)",
    )
    p_rec.add_argument(
        "--pr-ab-file", default=None, help="Optional mindie-bench-pr-ab/1 JSON file"
    )
    p_rec.add_argument(
        "--compare-file", default=None, help="Optional profiler compare / bench-diff JSON file"
    )
    p_rec.add_argument(
        "--loaded-so",
        action="append",
        default=[],
        help="Verified `<path>:<sha256>` native library proof (repeatable; zero SHA rejected)",
    )
    p_rec.add_argument(
        "--native-lib",
        action="append",
        default=[],
        help="Local native .so path to hash (repeatable)",
    )
    p_rec.add_argument(
        "--repo",
        default=None,
        help="Optional Git repo path when fingerprint is not embedded in evidence JSON",
    )
    p_rec.add_argument(
        "--require-loaded-so",
        action="store_true",
        help="Require at least one verified loaded native library SHA-256",
    )

    # status
    p_stat = sub.add_parser(
        "status",
        parents=[common],
        help="Show best supported candidate, budget usage, screen queue, and stagnation verdict",
    )
    p_stat.add_argument("--campaign", required=True, help="Campaign identifier")
    p_stat.add_argument(
        "--consecutive-limit",
        type=int,
        default=3,
        help="Distinct refuted source-hash threshold for algorithmic stagnation (>=3)",
    )

    # export
    p_exp = sub.add_parser(
        "export",
        parents=[common],
        help="Export campaign experiments as JSONL, PROGRESS.md, or mindie-distill-candidate/1",
    )
    p_exp.add_argument("--campaign", required=True, help="Campaign identifier")
    p_exp.add_argument(
        "--format",
        dest="export_format",
        choices=("jsonl", "progress", "distill-candidate"),
        required=True,
        help="Export format",
    )
    p_exp.add_argument(
        "--output",
        required=True,
        help="Destination file path or '-' for stdout",
    )
    p_exp.add_argument(
        "--exp-id",
        default=None,
        help="Target experiment ID (required for --format distill-candidate)",
    )
    p_exp.add_argument("--title", default=None, help="Optional title override for distill-candidate")
    p_exp.add_argument("--domain", default="performance", help="Domain tag for distill-candidate")
    p_exp.add_argument(
        "--tier",
        choices=("L1", "L2", "L3", "L4"),
        default="L2",
        help="Knowledge tier for distill-candidate",
    )
    p_exp.add_argument("--observation", default=None, help="Optional observation text")
    p_exp.add_argument("--root-cause", default=None, help="Optional root cause text")
    p_exp.add_argument("--fix", default=None, help="Optional fix text")

    # verify
    p_ver = sub.add_parser(
        "verify",
        parents=[common],
        help="Verify linked manifest artifact SHA-256 hashes and experiment verdict",
    )
    p_ver.add_argument("--exp", "--exp-id", dest="exp_id", default=None, help="Experiment identifier")
    p_ver.add_argument("--campaign", default=None, help="Campaign identifier")
    p_ver.add_argument("--data-home", type=Path, default=None, help="Override MindIE data home directory")

    # promote-to-kb
    p_prom = sub.add_parser(
        "promote-to-kb",
        parents=[common],
        help="Promote verified experiment to local KB via kb distill",
    )
    p_prom.add_argument("--exp", "--exp-id", dest="exp_id", default=None, help="Experiment identifier")
    p_prom.add_argument("--campaign", default=None, help="Campaign identifier")
    p_prom.add_argument("--data-home", type=Path, default=None, help="Override MindIE data home directory")
    p_prom.add_argument("--title", default=None, help="Optional title override for distilled unit")
    p_prom.add_argument("--domain", default="performance", help="Domain tag for distilled unit")
    p_prom.add_argument(
        "--tier",
        choices=("L1", "L2", "L3", "L4"),
        default="L2",
        help="Knowledge tier for distilled unit",
    )
    p_prom.add_argument("--observation", default=None, help="Optional observation text")
    p_prom.add_argument("--root-cause", default=None, help="Optional root cause text")
    p_prom.add_argument("--fix", default=None, help="Optional fix text")
    p_prom.add_argument("--kb-root", type=Path, default=None, help="Override local KB root directory")
    p_prom.add_argument("--config-home", type=Path, default=None, help="Override MindIE config home directory")
    p_prom.add_argument("--workspace-root", type=Path, default=None, help="Workspace root for sharing consent check")
    p_prom.add_argument("--dry-run", action="store_true", help="Preview promotion without writing KB files")
    p_prom.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow promoting an experiment that is not yet marked distill_ready",
    )

    return parser


def _load_scope_conditions(
    scope_json: str | None, input_file: str | None
) -> Mapping[str, Any] | None:
    target = scope_json or input_file
    if not target:
        return None
    data = load_json_input_file(target)
    if not isinstance(data, Mapping):
        raise InputPayloadError(
            "Scope conditions payload must be a JSON object.",
            error_code="INVALID_SCOPE_JSON",
        )
    return data


def _extract_fingerprint_from_evidence(
    evidence: Mapping[str, Any],
    *,
    cli_loaded_so: Sequence[LoadedNativeLib],
    cli_native_libs: Sequence[str],
    cli_repo: str | None,
) -> ExperimentFingerprint:
    fp_raw = evidence.get("fingerprint")
    if isinstance(fp_raw, Mapping):
        merged_libs: dict[str, LoadedNativeLib] = {}
        raw_libs = fp_raw.get("loaded_so_sha256", evidence.get("loaded_native_libs", ()))
        if isinstance(raw_libs, Sequence) and not isinstance(raw_libs, (str, bytes)):
            for item in raw_libs:
                if isinstance(item, Mapping):
                    lib = LoadedNativeLib(
                        path=str(item.get("path", "")),
                        sha256=str(item.get("sha256", "")),
                    )
                elif isinstance(item, str):
                    lib = parse_loaded_so_spec(item)
                else:
                    raise ValueError(f"Unsupported loaded_so_sha256 entry: {item!r}")
                merged_libs[lib.path] = lib
        for lib in cli_loaded_so:
            merged_libs[lib.path] = lib

        raw_env = fp_raw.get("redacted_env")
        if isinstance(raw_env, Mapping):
            redacted_env = sanitize_runtime_env({str(k): str(v) for k, v in raw_env.items()})
        elif isinstance(raw_env, Sequence) and not isinstance(raw_env, (str, bytes)):
            redacted_env = sanitize_runtime_env(
                {str(pair[0]): str(pair[1]) for pair in raw_env if len(pair) == 2}
            )
        else:
            redacted_env = sanitize_runtime_env()

        return ExperimentFingerprint(
            source_digest=str(fp_raw.get("source_digest", "")),
            git_head=str(fp_raw.get("git_head", "")),
            dirty=bool(fp_raw.get("dirty", False)),
            config_key=str(fp_raw.get("config_key", evidence.get("config_key", "default"))),
            loaded_so_sha256=tuple(merged_libs[k] for k in sorted(merged_libs)),
            redacted_env=redacted_env,
            untracked_files=int(fp_raw.get("untracked_files", 0)),
            submodules=int(fp_raw.get("submodules", 0)),
        )

    repo_path = cli_repo or evidence.get("repo")
    if repo_path:
        cfg_key = str(evidence.get("config_key", "default"))
        return build_experiment_fingerprint(
            str(repo_path),
            config_key=cfg_key,
            native_libs=cli_native_libs,
            loaded_native_libs=cli_loaded_so,
        )

    raise InputPayloadError(
        "Evidence payload must contain a 'fingerprint' object or provide '--repo <path>'.",
        error_code="MISSING_FINGERPRINT",
    )


def _read_manifest_trials(
    exp_id: str, *, data_home: Path | None,
) -> tuple[TrialMeasurement, ...]:
    """Read the preferred linked measurement and verify the bytes given to its parser."""
    manifest = get_run_manifest(exp_id, data_home=data_home)
    if manifest is None:
        return ()

    refs = tuple(reversed(manifest.refs))
    pr_ab = next((ref for ref in refs if (
        ref.schema == "mindie-bench-pr-ab/1" or ref.kind in ("profiler_pr_ab", "pr_ab")
    )), None)
    compare = next((ref for ref in refs if (
        ref.schema in ("mindie-bench-diff/1", "mindie-profile-summary/1")
        or ref.kind in ("profiler_compare", "profiler_diff")
    )), None)
    ref = pr_ab if pr_ab is not None else compare
    if ref is None:
        return ()

    path = Path(ref.path)
    error_code = "MEASUREMENT_ARTIFACT_INVALID"
    try:
        evidence = safe_read_bounded(path, root=path.parent, max_bytes=DEFAULT_MAX_INPUT_BYTES)
    except TimeoutError:
        raise
    except OSError as exc:
        raise InputPayloadError(
            f"Cannot read linked measurement artifact: {ref.kind}", error_code=error_code,
        ) from exc
    if evidence.truncated or hashlib.sha256(evidence.data).hexdigest() != ref.sha256:
        raise InputPayloadError(
            f"Linked measurement artifact exceeds its bound or fails SHA-256: {ref.kind}",
            error_code=error_code,
        )

    try:
        data = json.loads(evidence.data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputPayloadError(
            f"Linked measurement artifact is not valid JSON: {ref.kind}", error_code=error_code,
        ) from exc
    if not isinstance(data, Mapping):
        raise InputPayloadError(
            f"Linked measurement artifact must be a JSON object: {ref.kind}", error_code=error_code,
        )
    return parse_pr_ab_trials(data) if pr_ab is not None else parse_compare_trials(data)


def _extract_trials(
    evidence: Mapping[str, Any],
    *,
    pr_ab_file: str | None,
    compare_file: str | None,
    exp_id: str | None = None,
    data_home: Path | None = None,
) -> tuple[TrialMeasurement, ...]:
    if pr_ab_file:
        data = load_json_input_file(pr_ab_file)
        if not isinstance(data, Mapping):
            raise InputPayloadError("--pr-ab-file must contain a JSON object")
        return parse_pr_ab_trials(data)
    if compare_file:
        data = load_json_input_file(compare_file)
        if not isinstance(data, Mapping):
            raise InputPayloadError("--compare-file must contain a JSON object")
        return parse_compare_trials(data)
    if "trials" in evidence or "rounds" in evidence:
        return parse_pr_ab_trials(evidence)
    if "baseline_metric" in evidence and "candidate_metric" in evidence:
        return parse_compare_trials(evidence)
    return _read_manifest_trials(exp_id, data_home=data_home) if exp_id else ()


def _handle_init(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    receipt = ledger.init_campaign(
        args.campaign,
        goal=args.goal,
        metric_name=args.metric_name,
        direction=args.direction,
        min_speedup_ratio=args.min_speedup,
        noise_margin=args.noise_margin,
        max_runs=args.max_runs,
        max_card_seconds=args.max_card_seconds,
        exist_ok=args.exist_ok,
    )
    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=receipt,
        exit_code=ExitCode.OK,
        effect_state=EffectState.COMPLETED,
    )
    if receipt.progress_unconfirmed and receipt.progress_warning:
        res = attach_receipt_warning(res, receipt.progress_warning)
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda r: (
            f"campaign={r.campaign.campaign_id} created={r.created} "
            f"direction={r.campaign.direction} progress={r.progress_path}"
        ),
    )


def _handle_propose(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    loaded_so = tuple(parse_loaded_so_spec(spec) for spec in args.loaded_so)
    fp = build_experiment_fingerprint(
        args.repo,
        config_key=args.config_key,
        native_libs=args.native_lib,
        loaded_native_libs=loaded_so,
    )
    conditions = _load_scope_conditions(args.scope_json, args.input_file)
    decision = ledger.check_presubmit_gate(
        args.campaign,
        source_digest=fp.source_digest,
        config_key=args.config_key,
        conditions=conditions,
        candidate_id=args.candidate_id,
    )
    payload = {
        "campaign_id": args.campaign,
        "hypothesis": args.hypothesis,
        "fingerprint": fp,
        "gate": decision,
    }
    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=payload,
        exit_code=ExitCode.OK,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda p: (
            f"decision={p['gate'].decision} source_digest={p['fingerprint'].source_digest} "
            f"reason={p['gate'].reason}"
        ),
    )


def _handle_screen_import(args: argparse.Namespace, op_id: str) -> int:
    target_file = args.screen_file or args.input_file
    if not target_file:
        raise InputPayloadError(
            "screen-import requires --screen-file <path|-> or --input-file <path|->.",
            error_code="MISSING_SCREEN_FILE",
        )
    data = load_json_input_file(target_file)
    ledger = _make_ledger(args)
    summary = ledger.import_screen_result(args.campaign, data)
    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=summary,
        exit_code=ExitCode.OK,
        effect_state=EffectState.COMPLETED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda s: (
            f"campaign={s.campaign_id} imported={s.imported_total} "
            f"queued={s.queued_count} screened_out={s.screened_out_count} "
            f"pending_preserved={s.pending_preserved_count}"
        ),
    )


def _handle_gate(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    if args.source_digest:
        source_digest = str(args.source_digest).strip()
    elif args.repo:
        fp = build_experiment_fingerprint(args.repo, config_key=args.config_key)
        source_digest = fp.source_digest
    else:
        raise InputPayloadError(
            "gate requires either --repo <path> or --source-digest <sha256:...>",
            error_code="MISSING_SOURCE_TARGET",
        )
    conditions = _load_scope_conditions(args.scope_json, args.input_file)
    decision = ledger.check_presubmit_gate(
        args.campaign,
        source_digest=source_digest,
        config_key=args.config_key,
        conditions=conditions,
        candidate_id=args.candidate_id,
        force_override_screened_out=args.force_override,
    )
    is_submit = decision.decision == "submit"
    exit_code = ExitCode.OK if is_submit else ExitCode.DOMAIN_GATE_3
    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=decision,
        is_error=False,
        exit_code=exit_code,
        message=None if is_submit else decision.reason,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda d: f"decision={d.decision} reason={d.reason}",
    )


def _handle_record(args: argparse.Namespace, op_id: str) -> int:
    evidence_target = args.evidence_file or args.input_file
    if not evidence_target:
        raise InputPayloadError(
            "record requires --evidence-file <path|-> or --input-file <path|->.",
            error_code="MISSING_EVIDENCE_FILE",
        )
    evidence = load_json_input_file(evidence_target)
    if not isinstance(evidence, Mapping):
        raise InputPayloadError(
            "Evidence file must contain a JSON object.",
            error_code="INVALID_EVIDENCE_JSON",
        )

    ledger = _make_ledger(args)
    cli_loaded_so = tuple(parse_loaded_so_spec(spec) for spec in args.loaded_so)
    fp = _extract_fingerprint_from_evidence(
        evidence,
        cli_loaded_so=cli_loaded_so,
        cli_native_libs=args.native_lib,
        cli_repo=args.repo,
    )
    trials = _extract_trials(
        evidence,
        pr_ab_file=args.pr_ab_file,
        compare_file=args.compare_file,
        exp_id=args.exp_id,
        data_home=ledger.data_home,
    )
    def gate_bool(source: Mapping[str, Any], key: str) -> bool | None:
        if key not in source:
            return None
        value = source[key]
        if type(value) is not bool:
            raise InputPayloadError(f"{key} must be a JSON boolean", error_code="INVALID_GATE_EVIDENCE")
        return value

    run_status = parse_run_status(evidence.get("run_status", "unknown"), "run_status")
    compile_ok = gate_bool(evidence, "compile_ok")
    oracle_passed = gate_bool(evidence, "oracle_passed")
    gen_ok = gate_bool(evidence, "generalization_ok")
    hidden = evidence.get("hidden_input_summary")
    if "hidden_input_summary" in evidence:
        if not isinstance(hidden, Mapping):
            raise InputPayloadError(
                "hidden_input_summary must be a JSON object", error_code="INVALID_GATE_EVIDENCE",
            )
        hidden_ok = gate_bool(hidden, "generalization_ok")
        if hidden_ok is not None:
            gen_ok = hidden_ok if gen_ok is None else gen_ok and hidden_ok
    require_paired = gate_bool(evidence, "require_paired_order")

    raw_parents = evidence.get("parent_exp_ids", ())
    parents = (
        tuple(str(p) for p in raw_parents)
        if isinstance(raw_parents, Sequence) and not isinstance(raw_parents, (str, bytes))
        else ()
    )
    raw_run_ids = evidence.get("run_ids", ())
    run_ids = (
        tuple(str(r) for r in raw_run_ids)
        if isinstance(raw_run_ids, Sequence) and not isinstance(raw_run_ids, (str, bytes))
        else ()
    )

    receipt = ledger.record_experiment(
        args.campaign,
        exp_id=args.exp_id,
        hypothesis=str(evidence.get("hypothesis", "")),
        fingerprint=fp,
        trials=trials,
        run_status=run_status,
        run_ids=run_ids,
        conditions=evidence.get("conditions"),
        parent_exp_ids=parents,
        is_stacked_patch=bool(evidence.get("is_stacked_patch", False)),
        estimated_by_product=bool(evidence.get("estimated_by_product", False)),
        claimed_speedup_ratio=(
            float(evidence["claimed_speedup_ratio"])
            if evidence.get("claimed_speedup_ratio") is not None
            else None
        ),
        baseline_exp_id=(
            str(evidence["baseline_exp_id"])
            if evidence.get("baseline_exp_id") is not None
            else None
        ),
        baseline_source_digest=(
            str(evidence["baseline_source_digest"])
            if evidence.get("baseline_source_digest") is not None
            else None
        ),
        joint_measurement_digest=(
            str(evidence["joint_measurement_digest"])
            if evidence.get("joint_measurement_digest") is not None
            else None
        ),
        compile_ok=compile_ok,
        oracle_passed=oracle_passed,
        generalization_ok=gen_ok,
        ablation_retained=evidence.get("ablation_retained"),
        require_ablation=bool(evidence.get("require_ablation", False)),
        guard_workloads=evidence.get("guard_workloads"),
        max_guard_regression_pct=float(evidence.get("max_guard_regression_pct", 0.0)),
        workspace_delta_bytes=(
            int(evidence["workspace_delta_bytes"])
            if evidence.get("workspace_delta_bytes") is not None
            else None
        ),
        max_workspace_delta_bytes=(
            int(evidence["max_workspace_delta_bytes"])
            if evidence.get("max_workspace_delta_bytes") is not None
            else None
        ),
        require_paired_order=require_paired is not False,
        min_paired_rounds=int(evidence.get("min_paired_rounds", 1)),
        require_loaded_so=args.require_loaded_so or bool(evidence.get("require_loaded_so", False)),
        candidate_id=(
            str(evidence["candidate_id"]) if evidence.get("candidate_id") is not None else None
        ),
        card_seconds=(
            float(evidence["card_seconds"]) if evidence.get("card_seconds") is not None else None
        ),
        supersedes_exp_id=(
            str(evidence["supersedes_exp_id"])
            if evidence.get("supersedes_exp_id") is not None
            else None
        ),
        new_observation=bool(evidence.get("new_observation", False)),
        divergent_layer_identified=bool(evidence.get("divergent_layer_identified", False)),
    )

    warnings: list[str] = []
    if receipt.progress_unconfirmed and receipt.progress_warning:
        warnings.append(receipt.progress_warning)

    # Link committed evidence file into L1 RunManifest (Receipt Honesty: never fails committed DB write).
    if evidence_target != "-" and Path(evidence_target).is_file():
        try:
            link_run_artifact(
                args.exp_id,
                kind="exp_evidence",
                schema="mindie-exp-record/1",
                path=evidence_target,
                campaign_id=args.campaign,
                run_id=run_ids[-1] if run_ids else None,
                data_home=ledger.data_home,
            )
        except TimeoutError:
            raise
        except (LockContentionError, OSError, ValueError) as exc:
            warnings.append(f"run_manifest_link_failed:{exc}")

    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=receipt,
        exit_code=ExitCode.OK,
        effect_state=EffectState.COMPLETED,
    )
    if warnings:
        res = attach_receipt_warning(res, "; ".join(warnings))
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda r: (
            f"exp_id={r.record.exp_id} verdict={r.record.gate_verdict.verdict} "
            f"outcome={r.record.gate_verdict.outcome} "
            f"speedup={r.record.gate_verdict.speedup_ratio}"
        ),
    )


def _handle_status(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    status = ledger.get_campaign_status(
        args.campaign, consecutive_limit=args.consecutive_limit
    )
    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=status,
        exit_code=ExitCode.OK,
        effect_state=EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda s: (
            f"campaign={s.campaign.campaign_id} experiments={s.total_experiments} "
            f"best={s.best_supported.exp_id if s.best_supported else 'none'} "
            f"stagnation={s.stagnation.status} action={s.stagnation.recommended_action}"
        ),
    )


def _handle_export(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    output_target = str(args.output)
    if args.export_format == "distill-candidate":
        if not args.exp_id:
            raise InputPayloadError(
                "--format distill-candidate requires --exp-id <exp_id>.",
                error_code="MISSING_EXP_ID",
            )
        cand = ledger.export_distill_candidate(
            args.campaign,
            args.exp_id,
            title=args.title,
            domain=args.domain,
            tier=args.tier,
            observation=args.observation,
            root_cause=args.root_cause,
            fix=args.fix,
            output_path=None if output_target == "-" else output_target,
        )
        content = json.dumps(cand, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if output_target == "-" and not args.as_json:
            sys.stdout.write(content)
            return int(ExitCode.OK)
        payload: dict[str, Any] = {
            "campaign_id": args.campaign,
            "exp_id": args.exp_id,
            "format": args.export_format,
            "output": output_target,
            "bytes": len(content.encode("utf-8")),
            "candidate": cand,
        }
    elif args.export_format == "jsonl":
        content = ledger.export_jsonl(
            args.campaign, output_path=None if output_target == "-" else output_target
        )
        if output_target == "-" and not args.as_json:
            sys.stdout.write(content)
            return int(ExitCode.OK)
        payload = {
            "campaign_id": args.campaign,
            "format": args.export_format,
            "output": output_target,
            "bytes": len(content.encode("utf-8")),
            "content": content if output_target == "-" else None,
        }
    else:
        if output_target == "-":
            content = ledger.render_progress_markdown(args.campaign)
        else:
            written = ledger.write_progress_markdown(args.campaign, output_target)
            content = written.read_text(encoding="utf-8")
        if output_target == "-" and not args.as_json:
            sys.stdout.write(content)
            return int(ExitCode.OK)
        payload = {
            "campaign_id": args.campaign,
            "format": args.export_format,
            "output": output_target,
            "bytes": len(content.encode("utf-8")),
            "content": content if output_target == "-" else None,
        }

    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=payload,
        exit_code=ExitCode.OK,
        effect_state=EffectState.COMPLETED if output_target != "-" else EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda p: (
            f"exported format={p['format']} campaign={p['campaign_id']} "
            f"output={p['output']} bytes={p['bytes']}"
        ),
    )


def _resolve_exp_and_campaign(
    exp_id: str | None, campaign_id: str | None, data_home: Path | None
) -> tuple[str, str]:
    active = read_active_campaign(data_home=data_home) or {}
    resolved_exp = exp_id or active.get("exp_id")
    if not resolved_exp:
        raise InputPayloadError(
            "Missing --exp <exp_id> (and no active-campaign.json found).",
            error_code="MISSING_EXP_ID",
        )
    manifest = get_run_manifest(resolved_exp, data_home=data_home)
    resolved_camp = (
        campaign_id
        or (manifest.campaign_id if manifest is not None else None)
        or active.get("campaign_id")
    )
    if not resolved_camp:
        raise InputPayloadError(
            f"Missing --campaign <id> for experiment {resolved_exp!r}.",
            error_code="MISSING_CAMPAIGN",
        )
    return str(resolved_exp), str(resolved_camp)


def _handle_verify(args: argparse.Namespace, op_id: str) -> int:
    data_home = args.data_home or resolve_data_home()
    exp_id, camp = _resolve_exp_and_campaign(args.exp_id, args.campaign, data_home)
    manifest = get_run_manifest(exp_id, data_home=data_home)
    verified = 0
    mismatches: list[str] = []
    for ref in (manifest.refs if manifest is not None else ()):
        ref_path = Path(ref.path)
        try:
            if not ref_path.is_file():
                mismatches.append(f"missing:{ref.kind}:{ref.path}")
            elif sha256_file(ref_path) != ref.sha256:
                mismatches.append(f"sha256_mismatch:{ref.kind}:{ref.path}")
            else:
                verified += 1
        except TimeoutError:
            raise
        except OSError:
            mismatches.append(f"unreadable:{ref.kind}:{ref.path}")
    ledger = _make_ledger(args)
    rec = next((r for r in ledger.list_experiments(camp) if r.exp_id == exp_id), None)
    if rec is None:
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=op_id,
                is_error=True,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="EXPERIMENT_NOT_FOUND",
                message=f"Experiment {exp_id!r} not found in campaign {camp!r}.",
                effect_state=EffectState.NOT_APPLIED,
            ),
            as_json=args.as_json,
        )
    verdict = rec.gate_verdict.verdict
    ok = (not mismatches) and verdict == "supported"
    payload = {
        "exp_id": exp_id,
        "campaign_id": camp,
        "verdict": verdict,
        "distill_ready": rec.gate_verdict.distill_ready,
        "artifacts_verified": verified,
        "artifact_mismatches": mismatches,
    }
    err_code = "ARTIFACT_SHA256_MISMATCH" if mismatches else (None if ok else "EXPERIMENT_NOT_SUPPORTED")
    return emit_tool_result(
        ToolResult(
            outcome=OutcomeState.SUCCEEDED if ok else OutcomeState.FAILED,
            op_id=op_id,
            payload=payload,
            is_error=not ok,
            exit_code=ExitCode.OK if ok else ExitCode.DOMAIN_GATE_3,
            error_code=err_code,
            message=(f"Artifact integrity failed: {', '.join(mismatches)}" if mismatches else None),
            effect_state=EffectState.NOT_APPLIED,
        ),
        as_json=args.as_json,
    )


def _handle_promote_to_kb(args: argparse.Namespace, op_id: str) -> int:
    """L2 stub: `promote-to-kb` requires L3 `cli.workflows.run_exp_cli` (zero L2->knowledge edge)."""
    return emit_tool_result(
        ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            is_error=True,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="L3_ORCHESTRATOR_REQUIRED",
            message=(
                "`exp promote-to-kb` composes the experiment ledger with local KB distillation "
                "and must be invoked via the top-level CLI (`mindie exp promote-to-kb ...`)."
            ),
            remediation="Run `mindie exp promote-to-kb --exp <id> --campaign <id>` via the top-level CLI.",
            effect_state=EffectState.NOT_APPLIED,
        ),
        as_json=args.as_json,
    )


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Lazy entrypoint for `mindie-agent exp`."""
    reconfigure_stdio_utf8()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    as_json, has_schema = scan_cli_modes(raw_args)
    op_id = generate_op_id()
    parser = build_parser()
    leaf = resolve_subparser(parser, raw_args)

    if has_schema:
        pre_args = raw_args[: raw_args.index("--")] if "--" in raw_args else raw_args
        pos_tokens = [tok for tok in pre_args if not tok.startswith("-")]
        unknown_flags = [tok for tok in pre_args if tok.startswith("-") and tok not in ("--schema", "--json")]
        valid_subcommands = build_parser_schema(parser)["subcommands"]
        unknown_subcommand = pos_tokens and pos_tokens[0] not in valid_subcommands
        if len(pos_tokens) > 1 or unknown_flags or unknown_subcommand:
            bad_tok = pos_tokens[0] if unknown_subcommand else (
                unknown_flags[0] if unknown_flags else " ".join(pos_tokens)
            )
            valid_cmds = ", ".join(valid_subcommands)
            return emit_error_result(
                InputPayloadError(
                    f"Unknown or invalid argument {bad_tok!r} with --schema. Valid exp subcommands: {valid_cmds}.",
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Run `mindie exp --schema` or `mindie exp <subcommand> --schema` with one of: {valid_cmds}.",
                ),
                as_json=as_json,
                op_id=op_id,
            )
        write_parser_schema(leaf)
        return int(ExitCode.OK)

    if isinstance(leaf, AgentArgumentParser):
        leaf._agent_json_mode = as_json
    args = parse_with_exit_guard(parser, raw_args)
    if isinstance(args, int):
        return args
    args.as_json = args.as_json or as_json

    try:
        handlers = {
            "init": _handle_init,
            "propose": _handle_propose,
            "screen-import": _handle_screen_import,
            "gate": _handle_gate,
            "record": _handle_record,
            "status": _handle_status,
            "export": _handle_export,
            "verify": _handle_verify,
            "promote-to-kb": _handle_promote_to_kb,
        }
        return handlers[args.subcommand](args, op_id)
    except KeyError as exc:
        err: ToolResult[None] = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="CAMPAIGN_NOT_FOUND",
            message=str(exc),
            remediation="Initialize the campaign first via `mindie-agent exp init --campaign <id>`.",
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )
        return emit_tool_result(err, as_json=args.as_json)
    except UnmeasuredCompositeSpeedupError as exc:
        err = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="UNMEASURED_COMPOSITE_SPEEDUP",
            message=str(exc),
            remediation="Run a fresh joint AB/BA measurement on the combined source and provide joint_measurement_digest.",
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )
        return emit_tool_result(err, as_json=args.as_json)
    except KeyboardInterrupt:
        return emit_error_result(KeyboardInterrupt(), as_json=as_json, op_id=op_id)
    except Exception as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id)


run = run_cli
main = run_cli
