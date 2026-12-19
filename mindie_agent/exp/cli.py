# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy CLI entrypoint for the `mindie-agent exp` experiment lifecycle.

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
import re
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from mindie_agent.core.artifacts import (
    RunArtifactRef,
    read_active_campaign,
    read_verified_run_artifact,
    validate_artifact_id,
)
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
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.platform import resolve_exp_ledger_path
from mindie_agent.core.result import ToolResult, attach_receipt_warning
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.exp.api import (
    CRITIC_VERDICTS,
    EXP_RECORD_SCHEMA,
    EXPERIMENT_CLASSES,
    GOAL_MODES,
    JOURNAL_EVIDENCE_SCOPES,
    JOURNAL_LAYERS,
    JOURNAL_NODE_STATUSES,
    JOURNAL_OWNER_ROLES,
    JOURNAL_PROMOTION_STAGES,
    JOURNAL_SERVING_EVIDENCE_SCOPES,
    METRIC_DIRECTIONS,
    VALID_BUILD_PURPOSE_TAGS,
    AbGateVerdict,
    ExperimentClass,
    ExperimentFingerprint,
    ExperimentRecord,
    LoadedNativeLib,
    PersistedBuildPurposeTag,
    SearchFrontier,
    SpecializedSourceSet,
    TrialMeasurement,
)
from mindie_agent.exp.evaluator import (
    UnmeasuredCompositeSpeedupError,
    classify_record_run_status,
    parse_compare_trials,
    parse_pr_ab_trials,
    parse_run_status,
    validate_record_evidence_schema,
)
from mindie_agent.exp.factor_contrast import (
    FactorContrastStore,
    list_canonical_factors_payload,
    load_canonical_factor_corpus,
    parse_factor_contrast_spec_payload,
    parse_serving_acceptance_spec_payload,
)
from mindie_agent.exp.journal import SearchJournal
from mindie_agent.exp.ledger import (
    CampaignSelection,
    EvidenceIntent,
    ExperimentComparison,
    ExperimentLedger,
    ExperimentNotFoundError,
    build_experiment_fingerprint,
    get_run_manifest,
    normalize_conditions_tuple,
    parse_loaded_so_spec,
    sanitize_runtime_env,
)
from mindie_agent.exp.planning import PlanPreviewRunner, profile_plan, select_plan_points
from mindie_agent.exp.tasks import TaskBoard

__all__ = ("build_parser", "main", "run", "run_cli")

# The L3 promote-to-KB route still imports this name.
_default_ledger_path = resolve_exp_ledger_path


def _make_ledger(args: argparse.Namespace) -> ExperimentLedger:
    db_path = Path(args.ledger) if args.ledger else resolve_exp_ledger_path(args.data_home)
    return ExperimentLedger(db_path, progress_path=args.progress, data_home=args.data_home)


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ledger", "--db",
        default=None,
        help="Path to exp-ledger.sqlite3 (default: $MINDIE_EXP_LEDGER or $MINDIE_DATA_HOME/exp-ledger.sqlite3)",
    )
    parser.add_argument(
        "--progress",
        default=None,
        help="Explicit progress projection path (defaults to the campaign directory)",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit single structured mindie.result/1 JSON object to stdout",
    )
    parser.add_argument("--data-home", type=Path, default=None, help="Override the evidence data home")


def _add_input_file(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-file", help="Read JSON from a file or '-' for stdin")


def _task_parser(parser: argparse.ArgumentParser, common: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("plan", "Preview observations ranked by measured time or enqueue them in a campaign"),
        ("next", "Claim the next eligible investigation in a ranked plan"),
        ("add", "Define one optimization point in an existing campaign"),
        ("list", "Read task ownership, dependencies, expiry and delivery digests"),
        ("claim", "Exclusively claim a pending task and its scopes"),
        ("renew", "Renew a live task attempt"),
        ("submit", "Save a worker's handoff file without recording a performance verdict"),
        ("recover", "Restore a verified submission to a new file"),
        ("requeue", "Return a stopped attempt to the queue after explicit reconciliation"),
    ):
        p = actions.add_parser(action, parents=[common], help=help_text)
        if action == "plan":
            p.add_argument("--campaign", type=validate_artifact_id, help="Required only with --enqueue")
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--profile", type=Path, help="Full profiler analyze --hash --output report")
            source.add_argument(
                "--from-analysis", metavar="FILE",
                help="Read the small profiler analyze --hash --output receipt locally (or '-' for stdin). "
                     "Check the host and report SHA-256 before dispatch.",
            )
            p.add_argument(
                "--target", metavar="HOST",
                help="Read and rank on HOST (default MINDIE_TASK_TARGET, otherwise local). "
                     "Keep the campaign and task board on the coordinator.",
            )
            p.add_argument("--baseline", required=True, help="Baseline source fingerprint sha256:<hex>")
            p.add_argument(
                "--config-key",
                help="Non-secret baseline config key from exp propose. Included in task identity and worker briefs.",
            )
            p.add_argument("--top", type=int, default=4, help="Maximum distinct points in the plan (1..32)")
            p.add_argument("--pick", action="append", type=int, metavar="N",
                           help="Select 1-based positions from the ranked preview in dispatch order (repeatable)")
            p.add_argument("--depends-on", action="append", default=[], help="Require predecessor delivery (repeatable)")
            p.add_argument("--enqueue", action="store_true", help="Atomically add the plan. Default is preview only.")
            continue
        p.add_argument("--campaign", required=True)
        if action == "next":
            p.add_argument("--plan", required=True, help="Plan ID returned by plan --enqueue")
            p.add_argument("--max-active", type=int, default=2, help="Plan concurrency including expired assignments")
        elif action == "list":
            view = p.add_mutually_exclusive_group()
            view.add_argument("--compact", action="store_true", help="Group task IDs by readiness and state")
            view.add_argument("--task", help="Show the full assignment for one task ID")
            view.add_argument("--plan", help="Show assignments in the original plan order")
        else:
            p.add_argument("--task", required=True, help="Stable campaign-local task ID")
        if action in ("next", "claim", "renew", "submit", "requeue"):
            p.add_argument("--owner", required=True, help="Worker assignment label")
        if action in ("renew", "submit", "requeue"):
            p.add_argument("--attempt", type=int, required=True, help="Attempt returned by claim")
        if action in ("next", "claim", "renew"):
            p.add_argument("--ttl", type=int, default=900, help="Ownership duration in seconds (default 900)")
        if action == "add":
            p.add_argument("--brief", required=True, help="Goal, baseline, evidence and expected handoff")
            p.add_argument("--depends-on", action="append", default=[], help="Require a predecessor submission (repeatable)")
            p.add_argument("--scope", action="append", default=[], help="Exact exclusive resource label (repeatable)")
        elif action == "submit":
            p.add_argument("--file", type=Path, required=True, help="Handoff file up to 8 MiB")
        elif action == "recover":
            p.add_argument("--output", type=Path, required=True, help="New file path, never overwritten")
        elif action == "requeue":
            p.add_argument("--confirmed-stopped", action="store_true", required=True,
                           help="Confirm that this worker and its outstanding jobs have stopped")


def _journal_parser(parser: argparse.ArgumentParser, common: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("add", "Add a hypothesis node to a multi-island optimization journal"),
        ("update", "Update status, metric, premises, or prune reason of a journal node"),
        ("invalidate", "Invalidate an empirical premise and auto-reopen pruned/blocked nodes"),
        ("list", "List journal nodes filtered by island or status"),
        ("frontier", "Summarize island portfolio, 3-layer stack coverage, and stopping readiness"),
        ("critic", "Record an independent Red-Team Critic checkpoint verdict"),
    ):
        p = actions.add_parser(action, parents=[common], help=help_text)
        p.add_argument("--campaign", required=True, help="Campaign identifier")
        if action in ("add", "update"):
            p.add_argument("--node", required=True, help="Unique node ID within the campaign")
            p.add_argument(
                "--status",
                choices=JOURNAL_NODE_STATUSES,
                default="open" if action == "add" else None,
                help="Node lifecycle status",
            )
            p.add_argument("--metric", type=float, default=None, help="Observed primary metric value")
            p.add_argument(
                "--metric-name",
                dest="metric_name",
                default=None,
                help="Typed metric name (e.g. tpot_p50, throughput, kernel_speedup)",
            )
            p.add_argument(
                "--metric-unit",
                dest="metric_unit",
                default=None,
                help="Typed metric unit (e.g. ms, tok/s, x, us)",
            )
            p.add_argument(
                "--metric-direction",
                dest="metric_direction",
                choices=METRIC_DIRECTIONS,
                default=None,
                help="Metric optimization direction (maximize or minimize)",
            )
            p.add_argument(
                "--workload-tag",
                dest="workload_tag",
                default=None,
                help="Workload or regime tag bounding metric comparability (e.g. c384_n2160_exact95)",
            )
            p.add_argument(
                "--evidence-scope",
                dest="evidence_scope",
                choices=JOURNAL_EVIDENCE_SCOPES,
                default=None,
                help="Verification scope of this node's evidence",
            )
            p.add_argument(
                "--promotion-stage",
                dest="promotion_stage",
                choices=JOURNAL_PROMOTION_STAGES,
                default=None,
                help="Decoupled promotion decision stage",
            )
            p.add_argument(
                "--owner-role",
                dest="owner_role",
                choices=JOURNAL_OWNER_ROLES,
                default=None,
                help="Track owner role (fast_track, core_codesign, infra, unspecified)",
            )
            p.add_argument(
                "--evidence-run-id",
                dest="evidence_run_id",
                default=None,
                help="Exact experiment or benchmark run ID that produced the metric",
            )
            p.add_argument(
                "--premise",
                action="append",
                default=[],
                help="Falsifiable premise this node or pruning decision depends on (repeatable)",
            )
            p.add_argument("--prune-reason", default=None, help="Why a node was pruned or blocked")
            p.add_argument("--note", default="" if action == "add" else None, help="Concise structured note")
        if action == "add":
            p.add_argument("--island", required=True, help="Structurally distinct paradigm/island label")
            p.add_argument("--layer", choices=JOURNAL_LAYERS, required=True, help="Stack layer targeted")
            p.add_argument("--hypothesis", required=True, help="Falsifiable optimization hypothesis")
            p.add_argument("--parent", default=None, help="Optional parent node ID in the search tree")
        elif action == "update":
            p.add_argument(
                "--expected-journal-rev",
                dest="expected_journal_rev",
                type=int,
                default=None,
                help="Optimistic-concurrency journal revision; fails closed on stale revision",
            )
        elif action == "invalidate":
            p.add_argument("--premise", required=True, help="Premise substring or key invalidated by evidence")
            p.add_argument("--reason", required=True, help="Observed empirical fact invalidating the premise")
        elif action == "list":
            p.add_argument("--island", default=None, help="Filter by island label")
            p.add_argument(
                "--status",
                choices=JOURNAL_NODE_STATUSES,
                default=None,
                help="Filter by status",
            )
        elif action == "frontier":
            p.add_argument(
                "--direction",
                choices=METRIC_DIRECTIONS,
                default="maximize",
                help="Primary metric optimization direction",
            )
            p.add_argument(
                "--ceiling-target-ratio",
                dest="ceiling_target_ratio",
                type=float,
                default=None,
                help=(
                    "Tighten hardware-ceiling fraction required before stop_converged clears "
                    "(defaults to persisted/Critic target or 0.65; cannot weaken without a fresh Critic)"
                ),
            )
            p.add_argument(
                "--primary-metric-name",
                dest="primary_metric_name",
                default=None,
                help="Select island best_metric strictly from nodes matching this metric name",
            )
            p.add_argument(
                "--primary-metric-unit",
                dest="primary_metric_unit",
                default=None,
                help="Select island best_metric strictly from nodes matching this metric unit",
            )
            p.add_argument(
                "--primary-workload-tag",
                dest="primary_workload_tag",
                default=None,
                help="Select island best_metric strictly from nodes matching this workload tag",
            )
            p.add_argument(
                "--primary-evidence-scope",
                dest="primary_evidence_scope",
                choices=JOURNAL_EVIDENCE_SCOPES,
                default=None,
                help="Select island best_metric strictly from nodes matching this evidence scope",
            )
            p.add_argument(
                "--goal-mode",
                dest="goal_mode",
                choices=GOAL_MODES,
                default=None,
                help=(
                    "Tighten stopping goal mode (defaults to persisted/Critic goal_mode or ceiling_ratio; "
                    "cannot weaken without a fresh Critic review)"
                ),
            )
            p.add_argument(
                "--target-metric-name",
                dest="target_metric_name",
                default=None,
                help="Tighten/verify explicit_target metric name (cannot weaken persisted Critic target)",
            )
            p.add_argument(
                "--target-metric-unit",
                dest="target_metric_unit",
                default=None,
                help="Tighten/verify explicit_target metric unit (cannot weaken persisted Critic target)",
            )
            p.add_argument(
                "--target-metric-direction",
                dest="target_metric_direction",
                choices=METRIC_DIRECTIONS,
                default=None,
                help="Tighten/verify explicit_target metric direction (cannot weaken persisted Critic target)",
            )
            p.add_argument(
                "--target-threshold",
                dest="target_threshold",
                type=float,
                default=None,
                help="Tighten explicit_target numeric threshold (cannot weaken persisted Critic target)",
            )
            p.add_argument(
                "--target-workload-tag",
                dest="target_workload_tag",
                default=None,
                help="Tighten/verify explicit_target workload tag (cannot weaken persisted Critic target)",
            )
            p.add_argument(
                "--target-evidence-scope",
                dest="target_evidence_scope",
                choices=JOURNAL_SERVING_EVIDENCE_SCOPES,
                default=None,
                help=(
                    "Tighten explicit_target required serving evidence scope "
                    "(min_group_serving or full_target_serving; cannot weaken persisted Critic target)"
                ),
            )
        elif action == "critic":
            p.add_argument(
                "--verdict",
                choices=CRITIC_VERDICTS,
                required=True,
                help="Independent Critic stopping verdict",
            )
            p.add_argument("--summary", required=True, help="Concise Critic assessment summary")
            p.add_argument(
                "--gap",
                action="append",
                default=[],
                help="Unexplored high-leverage direction or remaining gap (repeatable)",
            )
            p.add_argument(
                "--achieved-ceiling-ratio",
                dest="achieved_ceiling_ratio",
                type=float,
                default=None,
                help="Measured achieved / modeled-ceiling fraction (e.g. 0.42) audited by the Critic",
            )
            p.add_argument(
                "--profile-wave",
                dest="profile_wave",
                type=int,
                default=None,
                help="Continuous re-profiling wave index audited by this Critic checkpoint (>= 1)",
            )
            p.add_argument(
                "--goal-mode",
                dest="goal_mode",
                choices=GOAL_MODES,
                default="ceiling_ratio",
                help="Campaign stopping goal mode audited by this Critic checkpoint (default: ceiling_ratio)",
            )
            p.add_argument(
                "--ceiling-target-ratio",
                dest="ceiling_target_ratio",
                type=float,
                default=None,
                help="Hardware-ceiling convergence threshold persisted by this Critic checkpoint (default: 0.65)",
            )
            p.add_argument(
                "--target-metric-name",
                dest="target_metric_name",
                default=None,
                help="Structured explicit_target metric name audited by this Critic checkpoint",
            )
            p.add_argument(
                "--target-metric-unit",
                dest="target_metric_unit",
                default=None,
                help="Structured explicit_target metric unit audited by this Critic checkpoint",
            )
            p.add_argument(
                "--target-metric-direction",
                dest="target_metric_direction",
                choices=METRIC_DIRECTIONS,
                default=None,
                help="Structured explicit_target optimization direction (maximize or minimize)",
            )
            p.add_argument(
                "--target-threshold",
                dest="target_threshold",
                type=float,
                default=None,
                help="Structured explicit_target numeric threshold that serving evidence must clear",
            )
            p.add_argument(
                "--target-workload-tag",
                dest="target_workload_tag",
                default=None,
                help="Optional workload tag required for explicit_target serving evidence matching",
            )
            p.add_argument(
                "--target-evidence-scope",
                dest="target_evidence_scope",
                choices=JOURNAL_SERVING_EVIDENCE_SCOPES,
                default=None,
                help="Optional serving evidence scope required for explicit_target (min_group_serving or full_target_serving)",
            )
            p.add_argument(
                "--expected-journal-rev",
                dest="expected_journal_rev",
                type=int,
                default=None,
                help="Optimistic-concurrency journal revision read from frontier; rejects stale submissions",
            )


def _factor_contrast_parser(parser: argparse.ArgumentParser, common: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("factors", "List canonical single-factor ablation IDs and aliases from the Ascend corpus"),
        ("record", "Record a single-factor F vs F-i contrast and atomically bind SearchJournal revision"),
        ("list", "List recorded single-factor contrasts in a campaign"),
        ("show", "Show one recorded single-factor contrast"),
        ("serving-accept", "Evaluate and atomically bind a serving AB/BA + rollback acceptance gate"),
    ):
        p = actions.add_parser(action, parents=[common], help=help_text)
        if action == "factors":
            p.add_argument(
                "--verify-corpus",
                action="store_true",
                help="Also read and verify 1:1 parity against the canonical l4-deepgemm-ascend corpus JSON",
            )
            continue
        p.add_argument("--campaign", required=True, help="Campaign identifier")
        if action in ("record", "serving-accept"):
            _add_input_file(p)
            p.add_argument(
                "--spec-file",
                default=None,
                help="Path to JSON spec file or '-' (falls back to --input-file)",
            )
            p.add_argument("--node", default=None, help="Optional SearchJournal node ID to bind atomically")
            p.add_argument(
                "--idempotency-key",
                dest="idempotency_key",
                default=None,
                help="Stable idempotency key preventing duplicate rows on retry",
            )
            p.add_argument(
                "--expected-journal-rev",
                dest="expected_journal_rev",
                type=int,
                default=None,
                help="Required optimistic-concurrency journal revision guard (flag or spec JSON); fails closed if omitted or stale",
            )
            if action == "record":
                p.add_argument("--contrast-id", dest="contrast_id", default=None, help="Optional contrast ID")
            else:
                p.add_argument(
                    "--acceptance-id", dest="acceptance_id", default=None, help="Optional acceptance ID"
                )
        elif action == "list":
            p.add_argument("--factor", default=None, help="Filter by canonical factor ID or registered alias")
            p.add_argument("--node", default=None, help="Filter by bound SearchJournal node ID")
        elif action == "show":
            p.add_argument("--contrast-id", dest="contrast_id", required=True, help="Recorded contrast ID")


def build_parser() -> AgentArgumentParser:
    """Build `AgentArgumentParser` for `mindie-agent exp` subcommands."""
    common = AgentArgumentParser(add_help=False)
    _add_common_flags(common)

    parser = AgentArgumentParser(
        prog="mindie-agent exp",
        description="Unified scientific experiment ledger, AB/BA gates, and model-free stagnation detection.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    _task_parser(sub.add_parser("task", help="Coordinate optimization handoffs across host sessions"), common)
    _journal_parser(
        sub.add_parser("journal", help="Multi-island hypothesis journal, premise invalidation, and Critic gate"),
        common,
    )
    _factor_contrast_parser(
        sub.add_parser(
            "factor-contrast",
            help="Single-factor F vs F-i ablation contrasts, serving AB/BA rollback acceptance, and journal binding",
        ),
        common,
    )

    # init
    p_init = sub.add_parser("init", parents=[common], help="Initialize an optimization campaign")
    p_init.add_argument("--campaign", required=True, help="Unique campaign identifier")
    p_init.add_argument("--goal", default="", help="Campaign optimization goal")
    p_init.add_argument("--metric-name", default="throughput_tok_s", help="Primary metric name")
    p_init.add_argument("--unit", help="Primary metric unit")
    p_init.add_argument("--target-knob", action="append", default=[], metavar="KEY=VALUE")
    p_init.add_argument("--sim-headroom-ratio", type=float)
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
        help="Persist a source and configuration fingerprint and return its experiment ID",
    )
    _add_input_file(p_prop)
    p_prop.add_argument("--campaign", required=True, help="Campaign identifier")
    p_prop.add_argument("--repo", required=True, help="Target Git repository or worktree path")
    p_prop.add_argument("--config-key", required=True, help="Canonical runtime/model config key")
    p_prop.add_argument("--hypothesis", required=True, help="Falsifiable experiment hypothesis")
    p_prop.add_argument("--retry-of", help="Start a new attempt for a recorded unsettled experiment")
    p_prop.add_argument("--preview", action="store_true", help="Calculate the proposal without persisting it")
    p_prop.add_argument("--target-knob", action="append", default=[], metavar="KEY=VALUE")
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
    _add_input_file(p_scr)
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
    _add_input_file(p_gate)
    p_gate.add_argument("--campaign", required=True, help="Campaign identifier")
    p_gate.add_argument("--repo", default=None, help="Target Git repository or worktree path")
    p_gate.add_argument(
        "--source-digest",
        default=None,
        help="Precomputed sha256:<64hex> source digest (alternative to --repo)",
    )
    p_gate.add_argument("--config-key", help="Canonical runtime/model config key")
    p_gate.add_argument("--exp-id", help="Experiment ID returned by propose")
    p_gate.add_argument("--slots", type=int, default=1, help="Number of cards reserved by this run")
    p_gate.add_argument("--duration-seconds", type=float, help="Maximum run duration for the requested slots")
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
        help="Commit experiment evidence and evaluate an AB/BA comparison",
        epilog=(
            "Guard regression limits are fractions. A regression of 0.141 is 14.1% and exceeds 0.05. "
            "A worker load receipt identifies the run, worker PID, loaded path, and SHA-256 of the ELF."
        ),
    )
    _add_input_file(p_rec)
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

    p_rec.add_argument("--worker-load-receipt", help="Worker JSON receipt proving which ELF was loaded")
    p_rec.add_argument(
        "--build-purpose",
        dest="build_purpose",
        choices=sorted(VALID_BUILD_PURPOSE_TAGS),
        default=None,
        help="Build purpose tag (release vs diagnostic pipe_drop/debug_trace/sanitizer/cycle_trace)",
    )
    p_rec.add_argument(
        "--experiment-class",
        dest="experiment_class",
        choices=EXPERIMENT_CLASSES,
        default=None,
        help="Experiment category (standard, config_only, pipe_drop_diagnostic, single_factor_contrast, serving_ab_rollback)",
    )

    for verb, help_text in (
        ("list", "List committed campaign experiments"),
        ("evaluate", "Show the recorded gate verdict for each campaign experiment"),
        ("compare", "Compare two committed experiments in the same campaign"),
        ("promote", "Select a verified campaign experiment"),
        ("rollback", "Restore the previous campaign selection"),
    ):
        command = sub.add_parser(verb, parents=[common], help=help_text)
        command.add_argument("--campaign", required=True)
        if verb == "compare":
            command.add_argument("--baseline", "--baseline-exp-id", dest="baseline", required=True)
        if verb in ("compare", "promote"):
            command.add_argument("--exp", "--exp-id", dest="exp_id", required=True)
        if verb == "promote":
            command.add_argument(
                "--require-serving-acceptance",
                dest="require_serving_acceptance",
                action="store_true",
                help="Require a verified serving AB/BA + rollback acceptance record bound to the current comparison identity",
            )
            command.add_argument(
                "--promotion-scope",
                dest="promotion_scope",
                choices=("unit_op", "serving"),
                default=None,
                help="Explicit promotion scope separating unit_op selection from serving promotion",
            )
            command.add_argument(
                "--baseline",
                "--baseline-exp-id",
                dest="baseline_exp_id",
                default=None,
                help="Expected baseline experiment ID bound to serving acceptance comparison",
            )
            command.add_argument(
                "--launch-cmd-sha256",
                dest="launch_cmd_sha256",
                default=None,
                help="Expected launch command SHA-256 bound to serving acceptance comparison",
            )
            command.add_argument(
                "--workload-digest",
                dest="workload_digest",
                default=None,
                help="Expected serving workload digest bound to serving acceptance comparison",
            )
            command.add_argument(
                "--overlay-sha256",
                dest="overlay_sha256",
                default=None,
                help="Expected overlay SHA-256 bound to serving acceptance comparison",
            )
            command.add_argument(
                "--evidence-rev",
                dest="evidence_rev",
                type=int,
                default=None,
                help="Expected serving acceptance evidence revision",
            )

    for verb in ("status", "campaign"):
        p_stat = sub.add_parser(
            verb, parents=[common],
            help="Show best supported candidate, budget usage, screen queue, and stagnation verdict",
        )
        p_stat.add_argument("--campaign", required=True, help="Campaign identifier")
        p_stat.add_argument(
            "--consecutive-limit",
            type=int,
            default=3,
            help="Distinct refuted source-hash threshold for algorithmic stagnation",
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
    p_ver.add_argument("--require-loaded-so", action="store_true", help="Verify a worker load receipt and its ELF bytes")

    # promote-to-kb
    p_prom = sub.add_parser(
        "promote-to-kb",
        help="Promote verified experiment to local KB via kb distill",
    )
    p_prom.add_argument("--ledger", "--db", type=Path, default=None, help="Experiment ledger path")
    p_prom.add_argument("--data-home", type=Path, default=None, help="Override the evidence data home")
    p_prom.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON")
    p_prom.add_argument("--exp", "--exp-id", dest="exp_id", default=None, help="Experiment identifier")
    p_prom.add_argument("--campaign", default=None, help="Campaign identifier")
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
        help="Allow bypassing the distill-ready policy for an experiment with verified custody",
    )

    return parser


def _load_scope_conditions(
    scope_json: str | None, input_file: str | None
) -> Mapping[str, Any] | None:
    target = _input_source(scope_json, input_file)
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
    evidence: Mapping[str, Any], *, cli_loaded_so: Sequence[LoadedNativeLib], cli_repo: str | None,
) -> ExperimentFingerprint:
    raw = evidence.get("fingerprint")
    declared_config = evidence.get("config_key")
    repo_path = _input_source(cli_repo, evidence.get("repo"))
    if raw is None:
        if not repo_path or type(declared_config) is not str or not declared_config.strip():
            raise InputPayloadError(
                "Supply a fingerprint or provide a repository and config_key.",
                error_code="MISSING_FINGERPRINT",
            )
        return build_experiment_fingerprint(repo_path, config_key=declared_config, loaded_native_libs=cli_loaded_so)
    if not isinstance(raw, Mapping):
        raise ValueError("fingerprint must be an object")
    config = raw.get("config_key")
    if type(config) is not str or not config.strip() or (declared_config is not None and config != declared_config):
        raise ValueError("Record requires a consistent fingerprint config_key")
    source, head, dirty = raw.get("source_digest"), raw.get("git_head"), raw.get("dirty")
    if type(source) is not str or type(head) is not str or type(dirty) is not bool:
        raise ValueError("Fingerprint requires source_digest, git_head, and a boolean dirty marker")
    raw_libs = raw.get("loaded_so_sha256", ())
    if not isinstance(raw_libs, (list, tuple)):
        raise ValueError("loaded_so_sha256 must be an array")

    libraries: dict[str, LoadedNativeLib] = {}
    for item in raw_libs:
        if isinstance(item, str):
            lib = parse_loaded_so_spec(item)
        elif isinstance(item, Mapping):
            lib = LoadedNativeLib(item.get("path", ""), item.get("sha256", ""))
        else:
            raise ValueError("Invalid loaded_so_sha256 entry")
        if lib.path in libraries:
            raise ValueError("Fingerprint lists a library path more than once")
        libraries[lib.path] = lib
    for lib in cli_loaded_so:
        if lib.path in libraries and libraries[lib.path] != lib:
            raise ValueError("Loaded library digest conflicts with the fingerprint")
        libraries[lib.path] = lib

    counts = [raw.get(key, 0) for key in ("untracked_files", "submodules")]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("Fingerprint file and submodule counts must be nonnegative integers")
    raw_sss = raw.get("specialized_source_set")
    parsed_sss = SpecializedSourceSet.from_mapping(raw_sss) if raw_sss is not None else None
    fingerprint = ExperimentFingerprint(
        source_digest=source, git_head=head, dirty=dirty, config_key=config,
        loaded_so_sha256=tuple(libraries[k] for k in sorted(libraries)),
        redacted_env=sanitize_runtime_env(dict(raw.get("redacted_env", ()))),
        untracked_files=counts[0], submodules=counts[1],
        target_knobs=normalize_conditions_tuple(raw.get("target_knobs")),
        specialized_source_set=parsed_sss,
    )
    if repo_path:
        observed = build_experiment_fingerprint(
            repo_path, config_key=config, specialized_source_set=parsed_sss,
        )
        if observed.source_digest != fingerprint.source_digest or observed.git_head != fingerprint.git_head:
            raise ValueError("Repository source does not match the evidence fingerprint")
    return fingerprint


def _input_source(*sources: str | None) -> str | None:
    selected = [source for source in sources if source is not None]
    if len(selected) > 1:
        raise InputPayloadError("Conflicting input sources. Supply one source for each payload.")
    return selected[0] if selected else None


def _input_bytes(source: str, *, limit: int = DEFAULT_MAX_INPUT_BYTES) -> bytes:
    if source == "-":
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        raw = stream.read(limit + 1)
        data = raw.encode("utf-8") if isinstance(raw, str) else raw
        if len(data) > limit:
            raise InputPayloadError("stdin exceeds the input size limit")
        return data
    path = Path(source).resolve()
    read = safe_read_bounded(path, root=path.parent, max_bytes=limit)
    if read.truncated:
        raise InputPayloadError("File exceeds the input size limit")
    return read.data


def _json_object(data: bytes, source: str) -> Mapping[str, Any]:
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise InputPayloadError(f"{source} must be valid UTF-8 JSON") from exc
    if not isinstance(raw, Mapping):
        raise InputPayloadError(f"{source} must contain a JSON object")
    return raw


def _evidence_intent(
    ledger: ExperimentLedger, source: str, data: bytes, *, kind: str, schema: str, exp_id: str,
    run_id: str | None = None,
) -> EvidenceIntent:
    digest = hashlib.sha256(data).hexdigest()
    path = ledger.evidence_path(digest) if source == "-" else Path(source).resolve()
    return EvidenceIntent(
        RunArtifactRef(kind, schema, str(path), digest, "", exp_id=exp_id, run_id=run_id),
        data if source == "-" else None,
    )


def _extract_trials(
    evidence: Mapping[str, Any], *, pr_ab_file: str | None, compare_file: str | None,
    exp_id: str, campaign_id: str, ledger: ExperimentLedger,
) -> tuple[tuple[TrialMeasurement, ...], EvidenceIntent | None]:
    inline_trials = bool(evidence.keys() & {"trials", "rounds", "pairs", "differences"})
    inline_compare = bool(evidence.keys() & {"baseline_metric", "candidate_metric"})
    if sum((inline_trials, inline_compare, pr_ab_file is not None, compare_file is not None)) > 1:
        raise InputPayloadError("Conflicting trial sources. Supply inline trials, --pr-ab-file, or --compare-file.")
    source = pr_ab_file if pr_ab_file is not None else compare_file
    if source is not None:
        data = _input_bytes(source)
        raw = _json_object(data, "external trial evidence")
        if pr_ab_file is not None:
            trials = parse_pr_ab_trials(raw)
            kind, schema = "profiler_pr_ab", "mindie-bench-pr-ab/1"
        else:
            trials = parse_compare_trials(raw)
            kind, schema = "profiler_compare", "mindie-profile-diff/1"
        return trials, _evidence_intent(ledger, source, data, kind=kind, schema=schema, exp_id=exp_id)
    if inline_trials:
        return parse_pr_ab_trials(evidence, schema=EXP_RECORD_SCHEMA), None
    if inline_compare:
        return parse_compare_trials(evidence), None

    manifest = get_run_manifest(exp_id, campaign_id=campaign_id, data_home=ledger.data_home)
    if manifest is None:
        return (), None
    sources = tuple(ref for ref in manifest.refs if ref.kind in (
        "profiler_pr_ab", "pr_ab", "profiler_compare", "profiler_diff",
    ))
    if len(sources) > 1:
        raise InputPayloadError("Manifest links multiple trial sources. Select a trial file explicitly.")
    if not sources:
        return (), None
    ref = sources[0]
    try:
        verified = read_verified_run_artifact(ref, max_bytes=DEFAULT_MAX_INPUT_BYTES)
    except TimeoutError:
        raise
    except (OSError, MindieCoreError, ValueError) as exc:
        raise InputPayloadError(
            f"Linked measurement artifact failed SHA-256 custody: {exc}",
            error_code="MEASUREMENT_ARTIFACT_INVALID",
        ) from exc
    raw = _json_object(verified.content, "linked trial evidence")
    trials = parse_pr_ab_trials(raw) if ref.kind in ("profiler_pr_ab", "pr_ab") else parse_compare_trials(raw)
    return trials, EvidenceIntent(ref)


def _target_knobs(items: Sequence[str]) -> dict[str, str]:
    knobs = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key or not value or key in knobs:
            raise InputPayloadError("--target-knob requires unique KEY=VALUE entries")
        knobs[key] = value
    return knobs


def _handle_init(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    receipt = ledger.init_campaign(
        args.campaign,
        goal=args.goal,
        metric_name=args.metric_name,
        unit=args.unit,
        target_knobs=_target_knobs(args.target_knob),
        sim_headroom_ratio=args.sim_headroom_ratio,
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
        target_knobs=_target_knobs(args.target_knob),
    )
    proposal = ledger.propose_experiment(
        args.campaign, fingerprint=fp, hypothesis=args.hypothesis,
        conditions=_load_scope_conditions(args.scope_json, args.input_file),
        candidate_id=args.candidate_id, preview=args.preview, retry_of=args.retry_of,
    )
    return emit_tool_result(
        ToolResult(
            outcome=OutcomeState.SUCCEEDED, op_id=op_id, payload=proposal, exit_code=ExitCode.OK,
            effect_state=EffectState.NOT_APPLIED if args.preview else EffectState.COMPLETED,
        ),
        as_json=args.as_json, data_home=ledger.data_home,
        text_renderer=lambda p: f"exp_id={p.exp_id} source_digest={p.fingerprint.source_digest}",
    )


def _handle_screen_import(args: argparse.Namespace, op_id: str) -> int:
    target_file = _input_source(args.screen_file, args.input_file)
    if not target_file:
        raise InputPayloadError(
            "screen-import requires --screen-file <path|-> or --input-file <path|->.",
            error_code="MISSING_SCREEN_FILE",
        )
    data = load_json_input_file(target_file)
    ledger = _make_ledger(args)
    if not isinstance(data, Mapping):
        raise ValueError("sim screen result must be an object")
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
    _input_source(args.repo, args.source_digest)
    source_digest = args.source_digest
    if args.repo:
        if not args.config_key:
            raise InputPayloadError("--repo requires --config-key")
        fp = build_experiment_fingerprint(args.repo, config_key=args.config_key)
        source_digest = fp.source_digest
    conditions = _load_scope_conditions(args.scope_json, args.input_file)
    decision = ledger.check_presubmit_gate(
        args.campaign,
        source_digest=source_digest,
        config_key=args.config_key,
        conditions=conditions,
        candidate_id=args.candidate_id,
        force_override_screened_out=args.force_override, exp_id=args.exp_id,
        slots=args.slots, duration_seconds=args.duration_seconds,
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
        effect_state=EffectState.COMPLETED if is_submit else EffectState.NOT_APPLIED,
    )
    return emit_tool_result(
        res,
        as_json=args.as_json,
        data_home=ledger.data_home,
        text_renderer=lambda d: f"decision={d.decision} exp_id={d.exp_id} reason={d.reason}",
    )


def _handle_record(args: argparse.Namespace, op_id: str) -> int:
    evidence_target = _input_source(args.evidence_file, args.input_file)
    if not evidence_target:
        raise InputPayloadError(
            "record requires --evidence-file <path|-> or --input-file <path|->.",
            error_code="MISSING_EVIDENCE_FILE",
        )
    if (evidence_target, args.pr_ab_file, args.compare_file, args.worker_load_receipt).count("-") > 1:
        raise InputPayloadError("stdin can supply only one evidence payload")
    evidence_bytes = _input_bytes(evidence_target)
    evidence = _json_object(evidence_bytes, "record evidence")
    try:
        validate_record_evidence_schema(evidence)
    except ValueError as exc:
        raise InputPayloadError(
            str(exc),
            error_code="UNSUPPORTED_EVIDENCE_SCHEMA",
            remediation=f"Use {EXP_RECORD_SCHEMA} for the record evidence declaration.",
        ) from exc
    ledger = _make_ledger(args)
    ledger.resolve_evidence_home()
    cli_loaded_so = tuple(parse_loaded_so_spec(spec) for spec in args.loaded_so)
    for lib in cli_loaded_so:
        loaded_path = Path(lib.path).expanduser()
        if loaded_path.exists() and (
            not loaded_path.is_file() or sha256_file(loaded_path) != lib.sha256.removeprefix("sha256:").lower()
        ):
            raise ValueError(f"Local loaded library SHA-256 mismatch: {lib.path}")
    fp = _extract_fingerprint_from_evidence(
        evidence, cli_loaded_so=cli_loaded_so, cli_repo=args.repo,
    )
    trials, trial_intent = _extract_trials(
        evidence, pr_ab_file=args.pr_ab_file, compare_file=args.compare_file,
        exp_id=args.exp_id, campaign_id=args.campaign, ledger=ledger,
    )
    intents = [_evidence_intent(
        ledger, evidence_target, evidence_bytes, kind="exp_evidence",
        schema=EXP_RECORD_SCHEMA, exp_id=args.exp_id,
    )]
    if trial_intent is not None:
        intents.append(trial_intent)
    if args.worker_load_receipt:
        data = _input_bytes(args.worker_load_receipt)
        worker = _json_object(data, "worker load receipt")
        intents.append(_evidence_intent(
            ledger, args.worker_load_receipt, data, kind="worker_load_receipt",
            schema="mindie-worker-load-receipt/1", exp_id=args.exp_id, run_id=worker.get("run_id"),
        ))
    libraries = {lib.path: lib for lib in fp.loaded_so_sha256}
    for source in args.native_lib:
        path = str(Path(source).resolve())
        snapshot = _input_bytes(path, limit=256 * 1024 * 1024)
        intent = _evidence_intent(ledger, path, snapshot, kind="loaded_so", schema="elf", exp_id=args.exp_id)
        lib = LoadedNativeLib(path, intent.ref.sha256)
        if path in libraries and libraries[path] != lib:
            raise ValueError("Supplied ELF bytes conflict with the fingerprint")
        libraries[path] = lib
        intents.append(intent)
    fp = replace(fp, loaded_so_sha256=tuple(libraries.values()))

    def gate_bool(source: Mapping[str, Any], key: str) -> bool | None:
        if key not in source:
            return None
        value = source[key]
        if type(value) is not bool:
            raise InputPayloadError(f"{key} must be a JSON boolean", error_code="INVALID_GATE_EVIDENCE")
        return value

    run_status = classify_record_run_status(
        evidence, parse_run_status(evidence.get("run_status", "unknown"), "run_status"),
    )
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

    def identifiers(key: str) -> tuple[str, ...]:
        raw = evidence.get(key, ())
        if not isinstance(raw, (list, tuple)) or any(type(value) is not str or not value.strip() for value in raw):
            raise InputPayloadError(f"{key} must be an array of nonempty strings")
        return tuple(raw)

    def identifier(key: str) -> str | None:
        value = evidence.get(key)
        if value is not None and (type(value) is not str or not value.strip()):
            raise InputPayloadError(f"{key} must be a nonempty string")
        return value

    parents = identifiers("parent_exp_ids")
    run_ids = identifiers("run_ids")

    ev_purpose = identifier("build_purpose")
    if args.build_purpose is not None and ev_purpose is not None and args.build_purpose != ev_purpose:
        raise InputPayloadError(
            f"--build-purpose {args.build_purpose!r} conflicts with evidence build_purpose {ev_purpose!r}"
        )
    raw_purpose = args.build_purpose or ev_purpose or "unknown"
    resolved_purpose: PersistedBuildPurposeTag
    if raw_purpose == "release":
        resolved_purpose = "release"
    elif raw_purpose == "debug_trace":
        resolved_purpose = "debug_trace"
    elif raw_purpose == "pipe_drop":
        resolved_purpose = "pipe_drop"
    elif raw_purpose == "sanitizer":
        resolved_purpose = "sanitizer"
    elif raw_purpose == "cycle_trace":
        resolved_purpose = "cycle_trace"
    elif raw_purpose == "unknown":
        resolved_purpose = "unknown"
    else:
        raise InputPayloadError(f"Unsupported build_purpose: {raw_purpose!r}")

    ev_class = identifier("experiment_class")
    if args.experiment_class is not None and ev_class is not None and args.experiment_class != ev_class:
        raise InputPayloadError(
            f"--experiment-class {args.experiment_class!r} conflicts with evidence experiment_class {ev_class!r}"
        )
    raw_class = args.experiment_class or ev_class or "standard"
    resolved_class: ExperimentClass
    if raw_class == "standard":
        resolved_class = "standard"
    elif raw_class == "config_only":
        resolved_class = "config_only"
    elif raw_class == "pipe_drop_diagnostic":
        resolved_class = "pipe_drop_diagnostic"
    elif raw_class == "single_factor_contrast":
        resolved_class = "single_factor_contrast"
    elif raw_class == "serving_ab_rollback":
        resolved_class = "serving_ab_rollback"
    else:
        raise InputPayloadError(f"Unsupported experiment_class: {raw_class!r}")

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
        baseline_exp_id=identifier("baseline_exp_id"),
        baseline_source_digest=identifier("baseline_source_digest"),
        joint_measurement_digest=identifier("joint_measurement_digest"),
        compile_ok=compile_ok,
        oracle_passed=oracle_passed,
        generalization_ok=gen_ok,
        ablation_retained=evidence.get("ablation_retained"),
        require_ablation=gate_bool(evidence, "require_ablation") is True,
        guard_workloads=evidence.get("guard_workloads"),
        max_guard_regression_pct=evidence.get("max_guard_regression_pct", 0.0),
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
        min_paired_rounds=evidence.get("min_paired_rounds", 1),
        require_loaded_so=args.require_loaded_so or gate_bool(evidence, "require_loaded_so") is True,
        candidate_id=identifier("candidate_id"),
        card_seconds=evidence.get("card_seconds"),
        supersedes_exp_id=identifier("supersedes_exp_id"),
        new_observation=bool(evidence.get("new_observation", False)),
        divergent_layer_identified=bool(evidence.get("divergent_layer_identified", False)),
        workload_id=identifier("workload_id"),
        target_knobs=evidence.get("target_knobs"),
        sim_headroom_ratio=evidence.get("sim_headroom_ratio"),
        build_purpose=resolved_purpose,
        experiment_class=resolved_class,
        evidence=tuple(intents),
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
    if exp_id is not None and campaign_id is not None:
        return exp_id, campaign_id
    active = read_active_campaign(data_home=data_home) or {}
    if exp_id is not None and exp_id != active.get("exp_id"):
        raise InputPayloadError("Supply --campaign for this experiment", error_code="MISSING_CAMPAIGN")
    if campaign_id is not None and campaign_id != active.get("campaign_id"):
        raise InputPayloadError("Supply --exp-id for this campaign", error_code="MISSING_EXP_ID")
    if "exp_id" not in active or "campaign_id" not in active:
        raise InputPayloadError("Supply --exp-id and --campaign", error_code="MISSING_EXPERIMENT_CONTEXT")
    return active["exp_id"], active["campaign_id"]


def _handle_verify(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    exp_id, camp = _resolve_exp_and_campaign(args.exp_id, args.campaign, ledger.resolve_evidence_home())
    result = ledger.verify_experiment(camp, exp_id, require_loaded_so=args.require_loaded_so)
    gate = result.record.gate_verdict
    payload = {
        "exp_id": exp_id, "campaign_id": camp, "verdict": gate.verdict,
        "distill_ready": gate.distill_ready and result.verified, "artifacts_verified": len(result.artifacts),
        "artifact_mismatches": result.problems, "loaded_so_verified": result.loaded_so_verified,
    }
    return emit_tool_result(
        ToolResult(
            outcome=OutcomeState.SUCCEEDED if result.verified else OutcomeState.FAILED,
            op_id=op_id, payload=payload, is_error=not result.verified,
            exit_code=ExitCode.OK if result.verified else ExitCode.DOMAIN_GATE_3,
            error_code=("EXP_EVIDENCE_UNVERIFIED" if result.problems else "EXPERIMENT_NOT_SUPPORTED")
            if not result.verified else None,
            message=", ".join(result.problems) if result.problems else None,
            effect_state=EffectState.NOT_APPLIED,
        ),
        as_json=args.as_json,
    )


def _analysis_source(path: str, target: str) -> tuple[Path, str]:
    """Receipts name a report. The caller chooses the data host and the planner re-reads the C7."""
    raw = load_json_input_file(path)
    if not isinstance(raw, dict) or raw.get("schema_version") != "mindie-profile-summary/1":
        raise InputPayloadError("--from-analysis expects the stdout of profiler analyze --hash --output")
    output, digest = raw.get("output"), raw.get("profile_sha256")
    if not isinstance(output, str) or not output.strip() or not isinstance(digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", digest,
    ):
        raise InputPayloadError("Missing output or profile_sha256. Run profiler analyze --hash --output.")
    if raw.get("host", "local") != target or raw.get("location", "local") != (
        "local" if target == "local" else "remote"
    ):
        raise InputPayloadError("Use --target with the same data host named in the analysis receipt")
    return Path(output).expanduser() if target == "local" else Path(output), digest


def _handle_task(args: argparse.Namespace, op_id: str, run_remote_plan: PlanPreviewRunner | None) -> int:
    ledger = _make_ledger(args)
    if args.action == "plan":
        if args.enqueue and args.campaign is None:
            raise InputPayloadError("--enqueue requires --campaign. Omit --enqueue to preview the plan.")
        target = resolve_task_target(args.target) or "local"
        profile, expected = (_analysis_source(args.from_analysis, target)
                             if args.from_analysis is not None else (args.profile, None))
        plan = profile_plan(
            profile, args.baseline, config_key=args.config_key, top=args.top, depends_on=args.depends_on,
            target=target, run_remote=run_remote_plan,
        )
        if expected is not None and plan.profile_sha256 != expected:
            raise InputPayloadError("Report SHA-256 changed since analysis. Re-analyze into a fresh output path.")
        if args.pick is not None:
            plan = select_plan_points(plan, args.pick)
        if args.enqueue:
            TaskBoard(ledger, args.campaign).enqueue(plan)
        return emit_tool_result(
            ToolResult(outcome=OutcomeState.SUCCEEDED, op_id=op_id, payload=plan,
                       effect_state=EffectState.COMPLETED if args.enqueue else EffectState.NOT_APPLIED),
            as_json=args.as_json, data_home=ledger.data_home,
        )

    board = TaskBoard(ledger, args.campaign)
    effect = EffectState.COMPLETED
    if args.action == "list":
        effect = EffectState.NOT_APPLIED
        payload: object = board.queue() if args.compact else {
            "campaign_id": board.campaign_id, "tasks": board.list_tasks(task_id=args.task, plan_id=args.plan),
        }
    elif args.action == "next":
        dispatch = board.claim_next(args.plan, args.owner, max_active=args.max_active, ttl=args.ttl)
        if dispatch.state != "claimed":
            effect = EffectState.NOT_APPLIED
        payload = dispatch
    elif args.action == "add":
        payload = board.add(args.task, args.brief, depends_on=args.depends_on, scopes=args.scope)
    elif args.action == "claim":
        payload = board.claim(args.task, args.owner, ttl=args.ttl)
    elif args.action == "renew":
        payload = board.renew(args.task, args.owner, args.attempt, ttl=args.ttl)
    elif args.action == "submit":
        payload = board.submit(args.task, args.owner, args.attempt, args.file)
    elif args.action == "recover":
        payload = board.recover(args.task, args.output)
    elif args.action == "requeue":
        payload = board.requeue(args.task, args.owner, args.attempt, confirmed_stopped=args.confirmed_stopped)
    else:
        raise ValueError(f"Unknown task action {args.action!r}")
    return emit_tool_result(
        ToolResult(outcome=OutcomeState.SUCCEEDED, op_id=op_id, payload=payload, effect_state=effect),
        as_json=args.as_json, data_home=ledger.data_home,
    )


def _handle_lifecycle(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    verb = args.subcommand
    payload: tuple[ExperimentRecord, ...] | dict[str, AbGateVerdict] | ExperimentComparison | CampaignSelection
    if verb == "list":
        payload = ledger.list_experiments(args.campaign)
    elif verb == "evaluate":
        payload = {record.exp_id: record.gate_verdict for record in ledger.list_experiments(args.campaign)}
    elif verb == "compare":
        payload = ledger.compare_experiments(args.campaign, args.baseline, args.exp_id)
    else:
        payload = ledger.select_experiment(
            args.campaign,
            args.exp_id if verb == "promote" else None,
            require_serving_acceptance=bool(args.require_serving_acceptance) if verb == "promote" else False,
            promotion_scope=args.promotion_scope if verb == "promote" else None,
            expected_baseline_exp_id=args.baseline_exp_id if verb == "promote" else None,
            expected_launch_command_sha256=args.launch_cmd_sha256 if verb == "promote" else None,
            expected_workload_digest=args.workload_digest if verb == "promote" else None,
            expected_overlay_sha256=args.overlay_sha256 if verb == "promote" else None,
            expected_evidence_rev=args.evidence_rev if verb == "promote" else None,
        )
    effect = EffectState.COMPLETED if verb in ("promote", "rollback") else EffectState.NOT_APPLIED
    return emit_tool_result(
        ToolResult(outcome=OutcomeState.SUCCEEDED, op_id=op_id, payload=payload, effect_state=effect),
        as_json=args.as_json, data_home=ledger.data_home,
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


def _render_frontier_text(frontier: SearchFrontier) -> str:
    layers_str = ", ".join(f"{layer}={count}" for layer, count in frontier.layer_explored_counts)
    lines = [
        f"campaign={frontier.campaign_id} nodes={frontier.total_nodes} "
        f"islands={len(frontier.islands)} rev={frontier.snapshot_journal_rev} "
        f"goal_mode={frontier.goal_mode} ready_to_stop={frontier.ready_to_stop}",
        f"layers_explored: {layers_str}",
    ]
    if frontier.untouched_layers:
        lines.append(f"untouched_layers: {', '.join(frontier.untouched_layers)}")
    if frontier.quarantined_node_ids:
        lines.append(f"quarantined_nodes: {', '.join(frontier.quarantined_node_ids)}")
    if frontier.reopened_node_ids:
        lines.append(f"reopened_nodes: {', '.join(frontier.reopened_node_ids)}")
    if frontier.active_node_ids:
        lines.append(f"active_nodes: {', '.join(frontier.active_node_ids)}")
    if frontier.open_core_codesign_node_ids:
        lines.append(f"open_core_codesign_nodes: {', '.join(frontier.open_core_codesign_node_ids)}")
    if frontier.interrupted_node_ids:
        lines.append(f"interrupted_nodes: {', '.join(frontier.interrupted_node_ids)}")
    if frontier.single_island_tunnel_vision:
        lines.append(f"tunnel_vision_warning: recent_trials_concentrated_in={frontier.tunnel_vision_island}")
    for isl in frontier.islands:
        if isl.best_metric is not None:
            unit_suffix = f" {isl.metric_unit}" if isl.metric_unit else ""
            best = f"{isl.best_metric}{unit_suffix} ({isl.best_node_id})"
        elif isl.mixed_metric_units:
            best = f"incomparable({','.join(isl.mixed_metric_units)})"
        elif isl.comparable_groups_count > 1:
            best = f"incomparable({isl.comparable_groups_count}_groups)"
        else:
            best = "-"
        extra_parts: list[str] = []
        if isl.mixed_metric_units and isl.best_metric is not None:
            extra_parts.append(f"mixed_units={','.join(isl.mixed_metric_units)}")
        if isl.open_core_codesign_count > 0:
            extra_parts.append(f"open_core_codesign={isl.open_core_codesign_count}")
        if isl.highest_promotion_stage is not None:
            extra_parts.append(f"promotion={isl.highest_promotion_stage}")
        extra = f" {' '.join(extra_parts)}" if extra_parts else ""
        lines.append(
            f"  island={isl.island} total={isl.total} open={isl.open_count} active={isl.active_count} "
            f"supported={isl.supported_count} pruned={isl.pruned_count} reopened={isl.reopened_count} "
            f"best={best}{extra}"
        )
    if frontier.latest_ceiling_ratio is not None or frontier.latest_profile_wave is not None:
        ratio_str = f"{frontier.latest_ceiling_ratio:.2f}x" if frontier.latest_ceiling_ratio is not None else "-"
        wave_str = str(frontier.latest_profile_wave) if frontier.latest_profile_wave is not None else "-"
        lines.append(
            f"ceiling_progress: achieved={ratio_str} target={frontier.ceiling_target_ratio:.2f}x profile_wave={wave_str}"
        )
    if frontier.stop_blockers:
        lines.append(f"stop_blockers: {', '.join(frontier.stop_blockers)}")
    return "\n".join(lines)


def _render_journal_added(node: Any) -> str:
    return f"added node={node.node_id} island={node.island} layer={node.layer} status={node.status}"


def _render_journal_updated(node: Any) -> str:
    return f"updated node={node.node_id} status={node.status} metric={node.metric_value}"


def _render_journal_invalidated(receipt: Any) -> str:
    return (
        f"invalidated={receipt.premise_query!r} reopened={len(receipt.reopened_nodes)} "
        f"islands={','.join(receipt.reopened_islands) or 'none'}"
    )


def _render_journal_list(data: Any) -> str:
    lines: list[str] = []
    for n in data["nodes"]:
        metric_str = f"{n.metric_value}" if n.metric_value is not None else "None"
        if n.metric_value is not None and n.metric_unit:
            metric_str = f"{n.metric_value} {n.metric_unit}"
        meta = ""
        if n.evidence_scope:
            meta += f" scope={n.evidence_scope}"
        if n.promotion_stage:
            meta += f" stage={n.promotion_stage}"
        if n.quarantined_promotion_stage:
            meta += f" quarantined_stage={n.quarantined_promotion_stage}"
        if n.owner_role:
            meta += f" role={n.owner_role}"
        lines.append(
            f"{n.node_id} [{n.status}] island={n.island} layer={n.layer} metric={metric_str}{meta} :: {n.hypothesis}"
        )
    return "\n".join(lines) or "(empty)"


def _render_journal_critic(critic: Any) -> str:
    extra = ""
    if critic.achieved_ceiling_ratio is not None:
        extra += f" ceiling={critic.achieved_ceiling_ratio:.2f}x"
    if critic.profile_wave is not None:
        extra += f" wave={critic.profile_wave}"
    return (
        f"critic={critic.review_id} verdict={critic.verdict} "
        f"goal_mode={critic.goal_mode} gaps={len(critic.gaps)}{extra}"
    )


def _handle_journal(args: argparse.Namespace, op_id: str) -> int:
    ledger = _make_ledger(args)
    journal = SearchJournal(ledger, args.campaign)
    effect = EffectState.COMPLETED
    if args.action == "add":
        payload: Any = journal.add_node(
            node_id=args.node,
            island=args.island,
            layer=args.layer,
            hypothesis=args.hypothesis,
            status=args.status,
            parent_node_id=args.parent,
            premises=args.premise,
            metric_value=args.metric,
            prune_reason=args.prune_reason,
            note=args.note,
            metric_name=args.metric_name,
            metric_unit=args.metric_unit,
            metric_direction=args.metric_direction,
            workload_tag=args.workload_tag,
            evidence_scope=args.evidence_scope,
            promotion_stage=args.promotion_stage,
            owner_role=args.owner_role,
            evidence_run_id=args.evidence_run_id,
        )
        renderer: Any = _render_journal_added
    elif args.action == "update":
        payload = journal.update_node(
            node_id=args.node,
            status=args.status,
            metric_value=args.metric,
            premises=args.premise or None,
            prune_reason=args.prune_reason,
            note=args.note,
            metric_name=args.metric_name,
            metric_unit=args.metric_unit,
            metric_direction=args.metric_direction,
            workload_tag=args.workload_tag,
            evidence_scope=args.evidence_scope,
            promotion_stage=args.promotion_stage,
            owner_role=args.owner_role,
            evidence_run_id=args.evidence_run_id,
            expected_journal_rev=args.expected_journal_rev,
        )
        renderer = _render_journal_updated
    elif args.action == "invalidate":
        payload = journal.invalidate_premise(premise_query=args.premise, reason=args.reason)
        renderer = _render_journal_invalidated
    elif args.action == "list":
        effect = EffectState.NOT_APPLIED
        payload = {"campaign_id": args.campaign, "nodes": journal.list_nodes(island=args.island, status=args.status)}
        renderer = _render_journal_list
    elif args.action == "frontier":
        effect = EffectState.NOT_APPLIED
        payload = journal.frontier(
            direction=args.direction,
            ceiling_target_ratio=args.ceiling_target_ratio,
            primary_metric_name=args.primary_metric_name,
            primary_metric_unit=args.primary_metric_unit,
            primary_workload_tag=args.primary_workload_tag,
            primary_evidence_scope=args.primary_evidence_scope,
            goal_mode=args.goal_mode,
            target_metric_name=args.target_metric_name,
            target_metric_unit=args.target_metric_unit,
            target_metric_direction=args.target_metric_direction,
            target_threshold=args.target_threshold,
            target_workload_tag=args.target_workload_tag,
            target_evidence_scope=args.target_evidence_scope,
        )
        renderer = _render_frontier_text
    elif args.action == "critic":
        payload = journal.record_critic(
            verdict=args.verdict,
            summary=args.summary,
            gaps=args.gap,
            achieved_ceiling_ratio=args.achieved_ceiling_ratio,
            profile_wave=args.profile_wave,
            goal_mode=args.goal_mode,
            ceiling_target_ratio=args.ceiling_target_ratio,
            target_metric_name=args.target_metric_name,
            target_metric_unit=args.target_metric_unit,
            target_metric_direction=args.target_metric_direction,
            target_threshold=args.target_threshold,
            target_workload_tag=args.target_workload_tag,
            target_evidence_scope=args.target_evidence_scope,
            expected_journal_rev=args.expected_journal_rev,
        )
        renderer = _render_journal_critic
    else:
        raise InputPayloadError(f"Unsupported journal action: {args.action!r}")

    res: ToolResult[Any] = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id=op_id,
        payload=payload,
        exit_code=ExitCode.OK,
        effect_state=effect,
    )
    return emit_tool_result(res, as_json=args.as_json, data_home=ledger.data_home, text_renderer=renderer)


def _handle_factor_contrast(args: argparse.Namespace, op_id: str) -> int:
    if args.action == "factors":
        if args.verify_corpus:
            load_canonical_factor_corpus()
        payload: Any = list_canonical_factors_payload()
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=payload,
                exit_code=ExitCode.OK,
                effect_state=EffectState.NOT_APPLIED,
            ),
            as_json=args.as_json,
            text_renderer=lambda d: "\n".join(
                f"{f['factor_id']} ({f['kind']}): {f['hypothesis']}" for f in d["factors"]
            ),
        )

    ledger = _make_ledger(args)
    store = FactorContrastStore(ledger, args.campaign)
    if args.action == "list":
        contrasts = store.list_contrasts(factor_id=args.factor, node_id=args.node)
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload={"campaign_id": args.campaign, "contrasts": contrasts},
                exit_code=ExitCode.OK,
                effect_state=EffectState.NOT_APPLIED,
            ),
            as_json=args.as_json,
            data_home=ledger.data_home,
            text_renderer=lambda d: "\n".join(
                f"{c.contrast_id} factor={c.factor_id} retained={c.ablation_retained} "
                f"mechanism={c.mechanism_status} rev={c.bound_journal_rev}"
                for c in d["contrasts"]
            )
            or "(empty)",
        )
    if args.action == "show":
        contrast = store.get_contrast(args.contrast_id)
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=contrast,
                exit_code=ExitCode.OK,
                effect_state=EffectState.NOT_APPLIED,
            ),
            as_json=args.as_json,
            data_home=ledger.data_home,
            text_renderer=lambda c: (
                f"{c.contrast_id} factor={c.factor_id} retained={c.ablation_retained} "
                f"mechanism={c.mechanism_status} rev={c.bound_journal_rev}"
            ),
        )

    source = _input_source(args.spec_file, args.input_file)
    if not source:
        raise InputPayloadError(
            f"factor-contrast {args.action} requires --spec-file <path|-> or --input-file <path|->.",
            error_code="MISSING_SPEC_FILE",
        )
    raw_doc = _json_object(_input_bytes(source), f"factor-contrast {args.action} spec")
    spec_base_dir = Path(source).expanduser().resolve().parent if source != "-" else None

    if args.action == "record":
        spec = parse_factor_contrast_spec_payload(raw_doc, base_dir=spec_base_dir)
        idem = args.idempotency_key or spec["idempotency_key"]
        if not idem:
            raise InputPayloadError(
                "factor-contrast record requires --idempotency-key or 'idempotency_key' in spec JSON.",
                error_code="MISSING_IDEMPOTENCY_KEY",
            )
        exp_rev = (
            args.expected_journal_rev
            if args.expected_journal_rev is not None
            else spec["expected_journal_rev"]
        )
        if exp_rev is None:
            raise InputPayloadError(
                "factor-contrast record requires --expected-journal-rev or 'expected_journal_rev' in spec JSON.",
                error_code="MISSING_EXPECTED_JOURNAL_REV",
            )
        node_id = args.node if args.node is not None else spec["node_id"]
        contrast_id = args.contrast_id if args.contrast_id is not None else spec["contrast_id"]
        receipt = store.record_and_bind_contrast(
            factor_id=spec["factor_id"],
            baseline_exp_id=spec["baseline_exp_id"],
            candidate_exp_id=spec["candidate_exp_id"],
            changed_parameters=spec["changed_parameters"],
            idempotency_key=str(idem),
            expected_journal_rev=exp_rev,
            node_id=node_id,
            contrast_id=contrast_id,
            build_purpose=spec["build_purpose"],
            trials=spec["trials"],
            trials_evidence_path=spec["trials_evidence_path"],
            baseline_op_pipe_ref=spec["baseline_op_pipe_ref"],
            candidate_op_pipe_ref=spec["candidate_op_pipe_ref"],
            workload_id=spec["workload_id"],
            update_node_status=spec["update_node_status"],
        )
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=receipt,
                exit_code=ExitCode.OK,
                effect_state=(
                    EffectState.NOT_APPLIED if receipt.idempotent_replay else EffectState.COMPLETED
                ),
            ),
            as_json=args.as_json,
            data_home=ledger.data_home,
            text_renderer=lambda r: (
                f"contrast={r.contrast.contrast_id} factor={r.contrast.factor_id} "
                f"retained={r.contrast.ablation_retained} mechanism={r.contrast.mechanism_status} "
                f"journal_rev={r.journal_rev} replay={r.idempotent_replay}"
            ),
        )

    if args.action == "serving-accept":
        spec = parse_serving_acceptance_spec_payload(raw_doc, base_dir=spec_base_dir)
        idem = args.idempotency_key or spec["idempotency_key"]
        if not idem:
            raise InputPayloadError(
                "factor-contrast serving-accept requires --idempotency-key or 'idempotency_key' in spec JSON.",
                error_code="MISSING_IDEMPOTENCY_KEY",
            )
        exp_rev = (
            args.expected_journal_rev
            if args.expected_journal_rev is not None
            else spec["expected_journal_rev"]
        )
        if exp_rev is None:
            raise InputPayloadError(
                "factor-contrast serving-accept requires --expected-journal-rev or 'expected_journal_rev' in spec JSON.",
                error_code="MISSING_EXPECTED_JOURNAL_REV",
            )
        node_id = args.node if args.node is not None else spec["node_id"]
        acceptance_id = args.acceptance_id if args.acceptance_id is not None else spec["acceptance_id"]
        s_receipt = store.record_and_bind_serving_acceptance(
            baseline_exp_id=spec["baseline_exp_id"],
            candidate_exp_id=spec["candidate_exp_id"],
            launch_command_sha256=spec["launch_command_sha256"],
            overlay_sha256=spec["overlay_sha256"],
            weights_sha256=spec["weights_sha256"],
            state_format=spec["state_format"],
            request_stream_sha256=spec["request_stream_sha256"],
            baseline_trials_path=spec["baseline_trials_path"],
            candidate_trials_path=spec["candidate_trials_path"],
            baseline_trace_paths=spec["baseline_trace_paths"],
            candidate_trace_paths=spec["candidate_trace_paths"],
            candidate_hit_receipt_paths=spec["candidate_hit_receipt_paths"],
            candidate_kernel_id=spec["candidate_kernel_id"],
            candidate_expected_sha256=spec["candidate_expected_sha256"],
            baseline_expected_sha256=spec["baseline_expected_sha256"],
            comparison_manifest=spec["comparison_manifest"],
            comparison_id=spec["comparison_id"],
            baseline_run_id=spec["baseline_run_id"],
            candidate_run_id=spec["candidate_run_id"],
            rollback_run_id=spec["rollback_run_id"],
            baseline_overlay_sha256=spec["baseline_overlay_sha256"],
            rollback_receipt_path=spec["rollback_receipt_path"],
            expected_baseline_trials_sha256=spec["expected_baseline_trials_sha256"],
            expected_candidate_trials_sha256=spec["expected_candidate_trials_sha256"],
            expected_baseline_trace_sha256s=spec["expected_baseline_trace_sha256s"],
            expected_candidate_trace_sha256s=spec["expected_candidate_trace_sha256s"],
            expected_rollback_receipt_sha256=spec["expected_rollback_receipt_sha256"],
            baseline_steps=spec["baseline_steps"],
            candidate_steps=spec["candidate_steps"],
            expected_ranks=spec["expected_ranks"],
            local_speedup_x=spec["local_speedup_x"],
            idempotency_key=str(idem),
            expected_journal_rev=exp_rev,
            node_id=node_id,
            acceptance_id=acceptance_id,
            build_purpose=spec["build_purpose"],
            max_latency_regression_pct=spec["max_latency_regression_pct"],
            max_tail_regression_pct=spec["max_tail_regression_pct"],
            max_throughput_regression_pct=spec["max_throughput_regression_pct"],
            max_error_rate_increase=spec["max_error_rate_increase"],
            max_hbm_increase_bytes=spec["max_hbm_increase_bytes"],
            max_quality_drop=spec["max_quality_drop"],
            rollback_tolerance_pct=spec["rollback_tolerance_pct"],
        )
        accepted = s_receipt.acceptance.promotion_allowed
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=op_id,
                payload=s_receipt,
                is_error=False,
                exit_code=ExitCode.OK if accepted else ExitCode.DOMAIN_GATE_3,
                message=None if accepted else ", ".join(s_receipt.acceptance.problems) or s_receipt.acceptance.verdict,
                effect_state=(
                    EffectState.NOT_APPLIED if s_receipt.idempotent_replay else EffectState.COMPLETED
                ),
            ),
            as_json=args.as_json,
            data_home=ledger.data_home,
            text_renderer=lambda r: (
                f"acceptance={r.acceptance.acceptance_id} verdict={r.acceptance.verdict} "
                f"promotion_allowed={r.acceptance.promotion_allowed} "
                f"journal_rev={r.journal_rev} replay={r.idempotent_replay}"
            ),
        )
    raise InputPayloadError(f"Unsupported factor-contrast action: {args.action!r}")


def run_cli(argv: Sequence[str] | None = None, *, run_remote_plan: PlanPreviewRunner | None = None) -> int:
    """Lazy entrypoint for `mindie-agent exp`."""
    reconfigure_stdio_utf8()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    as_json, has_schema = scan_cli_modes(raw_args)
    op_id = generate_op_id()
    parser = build_parser()
    leaf = resolve_subparser(parser, raw_args)
    verbs = build_parser_schema(parser)["subcommands"]
    if not isinstance(verbs, list) or not all(isinstance(verb, str) for verb in verbs):
        raise TypeError("Expected a list of subcommand names in the experiment CLI schema")
    leading = next((token for token in raw_args if token != "--json"), None)
    if leading and not leading.startswith("-") and leading not in verbs:
        close = get_close_matches(leading, verbs, n=1)
        remediation = f"Did you mean '{close[0]}'?" if close else "Run `mindie exp --help`."
        name = (
            leading if close and leading.isascii() and leading.isalpha() and abs(len(leading) - len(close[0])) <= 1
            else "supplied command"
        )
        return emit_error_result(
            InputPayloadError(
                f"Invalid experiment command {name!r}. {remediation}",
                error_code="INVALID_ARGUMENTS", remediation=remediation,
            ),
            as_json=as_json, op_id=op_id,
        )

    if has_schema:
        pre_args = raw_args[: raw_args.index("--")] if "--" in raw_args else raw_args
        pos_tokens = [tok for tok in pre_args if not tok.startswith("-")]
        unknown_flags = [tok for tok in pre_args if tok.startswith("-") and tok not in ("--schema", "--json")]
        unknown_subcommand = pos_tokens and pos_tokens[0] not in verbs
        if leaf.prog != " ".join((parser.prog, *pos_tokens)) or unknown_flags or unknown_subcommand:
            bad_tok = pos_tokens[0] if unknown_subcommand else (
                unknown_flags[0] if unknown_flags else " ".join(pos_tokens)
            )
            valid_cmds = ", ".join(verbs)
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

    args = parse_with_exit_guard(parser, raw_args)
    if isinstance(args, int):
        return args
    args.as_json = args.as_json or as_json

    try:
        if args.subcommand == "task":
            return _handle_task(args, op_id, run_remote_plan)
        if args.subcommand == "journal":
            return _handle_journal(args, op_id)
        if args.subcommand == "factor-contrast":
            return _handle_factor_contrast(args, op_id)
        handlers = {
            "init": _handle_init,
            "propose": _handle_propose,
            "screen-import": _handle_screen_import,
            "gate": _handle_gate,
            "record": _handle_record,
            "status": _handle_status,
            "campaign": _handle_status,
            "export": _handle_export,
            "verify": _handle_verify,
            "list": _handle_lifecycle,
            "evaluate": _handle_lifecycle,
            "compare": _handle_lifecycle,
            "promote": _handle_lifecycle,
            "rollback": _handle_lifecycle,
            "promote-to-kb": _handle_promote_to_kb,
        }
        return handlers[args.subcommand](args, op_id)
    except ExperimentNotFoundError as exc:
        err: ToolResult[None] = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="EXPERIMENT_NOT_FOUND",
            message=str(exc),
            remediation=f"Check recorded experiments via `mindie exp status --campaign {exc.campaign_id}`.",
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
        )
        return emit_tool_result(err, as_json=args.as_json)
    except KeyError as exc:
        err = ToolResult(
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
    except TimeoutError as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id)
    except (MindieCoreError, OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        return emit_error_result(exc, as_json=as_json, op_id=op_id)


run = run_cli
main = run_cli
