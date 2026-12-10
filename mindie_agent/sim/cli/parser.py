# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified CLI route resolver and argument parser for ``mindie sim``.

[Role] Define ``CliRoute``, ``resolve_route`` and ``build_parser`` covering
  turnkey commands (``report``, ``quickstart``, ``solve``, ``export``,
  ``catalog``), all legacy commands, and canonical multi-word subcommands
  (``predict service|step|tiers|call``, ``inspect case|structure``, ``compare
  cohorts|skus|study``, ``obs ...``, ``calibrate record|bind-profiler``,
  ``doctor remote``), organized into 4 workflow groups in ``--help``.
[Invariants] Canonical subcommand tokens are reserved before argument parsing.
  Use ``--`` before a flat prediction or inspection path matching a subcommand.
[Timeouts & Locks] Pure argument-vector parsing; no I/O or locks.
[Side-Effect Policy] Zero side effects.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from mindie_agent.sim.schema.defaults import (
    DEFAULT_WATERFALL_CONTEXT,
    DEFAULT_WATERFALL_SEQUENCES,
)

from .delegated_schema import add_diff_campaign_arguments
from .export import add_export_commands
from .extensions import add_prediction_extension_arguments
from .matrix import add_matrix_arguments
from .onboarding import add_onboarding_commands, onboarding_owns_target
from .options import (
    MTP_ACCEPT_HELP,
    STEP_PHASES,
    SimArgumentParser,
    add_admission_mode,
    add_execution_arguments,
    add_runtime_arguments,
    add_stdout_only_argument,
    parse_mtp_accept,
    positive_budget,
)
from .report_arguments import REPORT_CACHE_DTYPES, normalize_kv_cache_dtype
from .sku import add_sku_commands

_ParserT = TypeVar("_ParserT", bound=argparse.ArgumentParser)

DEFAULT_TRACE_LIMIT = 2
DEFAULT_PROFILER_ROW_LIMIT = 50
DEFAULT_MAX_PREDICTIONS = 512
DEFAULT_MAX_CONDITIONS = 4096
DEFAULT_SWEEP_MAX_SEQUENCES = 256
DEFAULT_EFF_CONTEXT = 4096
DEFAULT_OPTIMIZE_MAX_TRIALS = 16

CLI_HELP_DESCRIPTION = (
    "MindIE-Sim — Causal Ascend NPU Performance Engine (A2 / A3 / A5)\n\n"
    "Workflow Groups:\n"
    "  1. Turnkey Evaluation & Export (start here):\n"
    "       report        One-shot deployment solve + Before/After .xlsx, trace_view.json & agent_brief.json\n"
    "       solve         Deployment solver (colocated or P/D disaggregated) with HBM budget & latency breakdown\n"
    "       export        Fixed-parallelism scenario export (.html, .xlsx, or msprof trace_view.json)\n"
    "       matrix        Multi-model operator matrix, msprof trace bundle & deduplicated benchmark plan\n"
    "       quickstart    Compact golden commands, quantization defaults & 2-pass agent optimization loop\n"
    "       catalog       List built-in models, hardware SKUs (--hardware), presets (--presets) & quant (--quant)\n"
    "  2. Calibration & Hardware Onboarding:\n"
    "       onboard-sku / onboard-operator / observations / accuracy / validate / obs / calibrate\n"
    "  3. Solvers & Comparative Analysis:\n"
    "       sweep / sla / screen / efficiency / feature-tracks / compare (skus|study|cohorts) / optimize / headroom\n"
    "  4. Low-Level Primitives & Readiness:\n"
    "       compose / predict (service|step|tiers|call) / graph / operators / inspect (case|structure) / build-accel / doctor / remote-guide / extensions"
)

CLI_HELP_EPILOG = "Run 'mindie sim quickstart' for complete report commands with their inputs."

PUBLIC_COMMANDS = frozenset({
    "extensions", "structure", "compare-cohorts", "headroom",
})

DELEGATED_COMMANDS = frozenset({
    "structure", "compare-cohorts", "extensions",
    "scoreboard", "subgraph-parity",
    "bench-packets",
})


@dataclass(frozen=True, slots=True)
class CliRoute:
    """Resolved CLI route mapping user argv tokens to one internal command."""

    path: tuple[str, ...]
    command: str


def _split_double_dash(argv: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    for idx, tok in enumerate(argv):
        if tok == "--":
            return tuple(argv[:idx]), tuple(argv[idx:])
    return tuple(argv), ()


def resolve_route(argv: Sequence[str], /, *, describe: bool = False) -> tuple[CliRoute, tuple[str, ...]]:
    """Resolve canonical and legacy command paths without touching the filesystem."""
    head, tail = _split_double_dash(argv)
    command_index = 0
    while command_index < len(head):
        flag = head[command_index]
        if flag in {"--local", "--force-local", "--quiet", "--stdout-only"} or flag.startswith("--target="):
            command_index += 1
        elif flag == "--target" and command_index + 1 < len(head) and not head[command_index + 1].startswith("-"):
            command_index += 2
        else:
            break
    prefix, head = head[:command_index], head[command_index:]
    if not head:
        return CliRoute((), ""), ()
    first = head[0]
    rest = (*prefix, *head[1:], *tail)

    if first == "predict" and len(head) >= 2:
        sub, after = head[1], (*prefix, *head[2:], *tail)
        predict_map = {"service": "predict-service", "step": "predict-step", "tiers": "predict-tiers", "call": "call"}
        if sub in predict_map:
            return CliRoute(("predict", sub), predict_map[sub]), after

    if first == "inspect" and len(head) >= 2:
        sub, after = head[1], (*prefix, *head[2:], *tail)
        if sub == "case":
            return CliRoute(("inspect", "case"), "inspect"), after
        if sub == "structure":
            return CliRoute(("inspect", "structure"), "structure"), after

    if first == "compare" and len(head) >= 2:
        sub, after = head[1], (*prefix, *head[2:], *tail)
        compare_map = {"cohorts": "compare-cohorts", "skus": "compare-skus", "study": "study"}
        if sub in compare_map:
            return CliRoute(("compare", sub), compare_map[sub]), after

    if first == "obs" and len(head) >= 2:
        sub, after = head[1], (*prefix, *head[2:], *tail)
        if sub == "find":
            route = CliRoute(("obs", "find"), "observations")
            if describe:
                return route, after
            if len(head) >= 4:
                return route, (*prefix, head[2], "--find", head[3], *head[4:], *tail)
        obs_map = {
            "compare-calls": "compare-calls", "inventory": "observations",
            "index": "observations", "rows": "profiler-rows",
            "validate": "validate", "accuracy": "accuracy",
            "scoreboard": "scoreboard", "subgraph-parity": "subgraph-parity",
            "bench-packets": "bench-packets",
            "diff-campaigns": "diff-campaigns",
        }
        if sub in obs_map:
            return CliRoute(("obs", sub), obs_map[sub]), after

    if first == "calibrate" and len(head) >= 2 and head[1] in {"record", "bind-profiler"}:
        return CliRoute(("calibrate", head[1]), "calibrate"), rest

    if first == "doctor" and len(head) >= 2 and head[1] == "remote":
        return CliRoute(("doctor", "remote"), "remote-guide"), (*prefix, *head[2:], *tail)

    return CliRoute((first,), first), rest




def _add_step_request_arguments(parser: argparse.ArgumentParser, *, serving: bool = False) -> None:
    parser.add_argument("--phase", choices=STEP_PHASES)
    parser.add_argument("--tokens", type=int, help="target verification rows per sequence")
    parser.add_argument("--context", type=int)
    parser.add_argument("--sequences", type=int, help="sequences per participating DP replica")
    scopes = ("body", "model", "serving") if serving else ("body", "model")
    parser.add_argument("--scope", choices=scopes)
    parser.add_argument("--step-id", help="select a saved profiler step from the Case")
    add_admission_mode(parser)


def _add_prediction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("case")
    parser.add_argument("--primitives")
    parser.add_argument("--event-limit", type=int, default=0, help="Limit captured events in serving replay")
    parser.add_argument("--trace-limit", type=int, default=DEFAULT_TRACE_LIMIT,
                        help="Display at most this many saved serving step traces")
    _add_step_request_arguments(parser, serving=True)
    parser.add_argument("--output", "-o")


def _add_sdk_step_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    pred_svc = sub.add_parser("predict-service", help="evaluate serving workload via SDK")
    _add_prediction_arguments(pred_svc)

    pred_step = sub.add_parser("predict-step", help="evaluate fixed step via PredictionSpine")
    pred_step.add_argument("case")
    _add_step_request_arguments(pred_step)
    add_prediction_extension_arguments(pred_step)
    pred_step.add_argument("--media-tokens-per-sequence", type=int)
    pred_step.add_argument("--draft-prepare", action="store_true")
    pred_step.add_argument("--view", choices=("step", "operators", "graph", "efficiency"), default="step")
    pred_step.add_argument("--isolated", action="store_true", help="Include isolated costs in the graph view")
    pred_step.add_argument("--include-submission", action="store_true",
                           help="Include submission costs in the graph and efficiency views")
    pred_step.add_argument("--event-limit", type=int, default=0, help="Limit captured events in the graph view")
    pred_step.add_argument("--primitives")
    pred_step.add_argument("--output", "-o")

    pred_tiers = sub.add_parser(
        "predict-tiers",
        help="evaluate unmerge / mainline / constructive should_achieve via PredictionSpine",
    )
    pred_tiers.add_argument("case")
    _add_step_request_arguments(pred_tiers)
    pred_tiers.add_argument("--isolated", action="store_true")
    pred_tiers.add_argument("--event-limit", type=int, default=0)
    pred_tiers.add_argument("--primitives")
    pred_tiers.add_argument("--output", "-o")

    opt = sub.add_parser("optimize", help="solve the certified 5-level primal-dual optimization ladder")
    opt.add_argument("case")
    opt.add_argument("--phase", choices=STEP_PHASES, default="decode")
    opt.add_argument("--tokens", type=int, default=1)
    opt.add_argument("--context", type=int, default=0)
    opt.add_argument("--sequences", type=int, default=1)
    opt.add_argument("--scope", choices=("body", "model"), default="model")
    opt.add_argument("--stack", default=None, help="runtime stack name or manifest path (domain-aware default when omitted)")
    opt.add_argument("--max-trials", type=int, default=DEFAULT_OPTIMIZE_MAX_TRIALS)
    opt.add_argument("--isolated", action="store_true")
    opt.add_argument("--event-limit", type=int, default=0)
    opt.add_argument("--primitives")
    opt.add_argument("--output", "-o")
    add_admission_mode(opt)

    headroom = sub.add_parser("headroom", help="compare simulator latency, ideal-target latency, and the physical roofline")
    headroom.add_argument("--model", required=True)
    headroom.add_argument("--hardware", required=True)
    headroom.add_argument("--phase", choices=STEP_PHASES, default="decode")
    headroom.add_argument("--tokens", type=int, default=1)
    headroom.add_argument("--context", type=int, default=0)
    headroom.add_argument("--sequences", type=int, default=1)
    headroom.add_argument("--scope", choices=("body", "model"), default="model")
    for flag in ("--tp", "--dp", "--ep", "--pp"):
        headroom.add_argument(flag, type=int, default=1)
    headroom.add_argument("--quant")
    headroom.add_argument("--language-model-only", action="store_true")
    headroom.add_argument("--json", action="store_true", help="emit the result as JSON")
    add_admission_mode(headroom)


def _add_kv_transfer_rate(parser: argparse.ArgumentParser) -> None:
    rate = parser.add_mutually_exclusive_group()
    rate.add_argument("--kv-transfer-bw-gbps", type=positive_budget, help="override the KV transfer rate in decimal GB/s")
    rate.add_argument("--kv-transfer-bytes-per-s", type=positive_budget, help="override the KV transfer rate in bytes/s")


def _add_speculation_method(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spec-method")


def _add_catalog_and_solve_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    solve = sub.add_parser(
        "solve",
        help="one-shot deployment solver: capacity ledger, PD/colocated optimum, 4-track waterfall, roofline",
    )
    solve.add_argument("--model", required=True)
    add_admission_mode(solve)
    solve.add_argument("--hardware", default="a3")
    solve.add_argument("--num-devices", type=int, default=None)
    solve.add_argument("--prompt-tokens", type=int, default=None)
    solve.add_argument("--output-tokens", type=int, default=None)
    solve.add_argument("--tpot-slo-ms", type=float, default=None)
    solve.add_argument("--ttft-slo-ms", type=float, default=None)
    solve.add_argument("--mtp-tokens", type=int, default=None)
    solve.add_argument("--mtp-accept", type=parse_mtp_accept, help=MTP_ACCEPT_HELP)
    _add_speculation_method(solve)
    solve.add_argument("--kv-pooling", dest="kv_pooling", default="auto",
                       help="KV pooling mode: auto|off|pooled_dram_ssd|layerwise_overlap_d2d|direct_blocking_d2d")
    solve.add_argument("--no-kv-pooling", dest="kv_pooling", action="store_const", const="off")
    solve.add_argument(
        "--deployment", "--deployment-mode", dest="deployment",
        choices=("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"), default=None,
    )
    solve.add_argument("--stack", default=None, help="runtime stack name or manifest path (domain-aware default when omitted)")
    solve.add_argument("--quant", default=None)
    solve.add_argument("--kv-cache-dtype", type=normalize_kv_cache_dtype, choices=REPORT_CACHE_DTYPES)
    solve.add_argument("--indexer-kv-dtype", default=None)
    solve.add_argument("--topology-preset", default=None)
    solve.add_argument("--ranks-per-node", type=int, default=None)
    solve.add_argument("--layers", type=int, default=None)
    solve.add_argument("--max-sequences-per-dp", type=int, default=None)
    solve.add_argument("--max-concurrency", type=int, help="maximum active requests across the fleet")
    solve.add_argument("--pool-dram-ratio", type=float, default=None)
    solve.add_argument("--pool-ssd-ratio", type=float, default=0.0)
    solve.add_argument("--pool-prefix-hit-ratio", type=float, default=0.0)
    solve.add_argument("--ddr-bw-gbps", type=float, default=None)
    solve.add_argument("--ssd-bw-gbps", type=float, default=None)
    _add_kv_transfer_rate(solve)
    solve.add_argument("--arrival-rps", type=positive_budget, help="offered PD request arrivals per second")
    solve.add_argument("--raw-eager", action="store_true")
    solve.add_argument("--ablate-prs", action="store_true")
    solve.add_argument("--xlsx", default=None, help="optional Before-vs-After comparison .xlsx output path")
    solve.add_argument("--trace", default=None, help="optional msprof trace_view.json output path")
    solve.add_argument("--compare-track", default=None,
                       choices=("eager", "shipping", "proposed", "target"))
    solve.add_argument("--target-track", default=None,
                       choices=("eager", "shipping", "proposed", "target"))
    solve.add_argument("--mode", choices=("modeling", "simulation"), default="modeling",
                       help="modeling (Before sim vs After SLA target ceiling) or simulation (Layer-2 bound ops only)")
    solve.add_argument("--rewrite-plan", default=None,
                       help="optional Pass-2 Agent semantic rewrite plan JSON")
    solve.add_argument("--jobs", default=None,
                       help="worker budget for parallel candidate evaluation (positive integer or 'auto')")
    solve.add_argument("--output", "-o")
    add_execution_arguments(solve)

    catalog = sub.add_parser("catalog", help="list models, hardware SKUs, topology presets, and quant modes")
    catalog.add_argument("name", nargs="?")
    catalog.add_argument("--hardware", action="store_true", help="list hardware SKUs with HBM GiB, peaks, and aliases")
    catalog.add_argument("--presets", action="store_true", help="list topology presets and link fabrics")
    catalog.add_argument("--quant", action="store_true", help="list quantization presets and aliases")
    catalog.add_argument("--output", "-o")


def _add_eval_and_obs_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    _add_prediction_arguments(sub.add_parser("predict"))
    inspect = sub.add_parser("inspect", help="inspect case|structure")
    inspect.add_argument("case")
    inspect.add_argument("--output", "-o")

    operators = sub.add_parser("operators", help="isolated target-body device program costs")
    operators.add_argument("case")
    operators.add_argument("--phase", choices=STEP_PHASES, required=True)
    operators.add_argument("--tokens", type=int, required=True)
    operators.add_argument("--sequences", type=int, default=1)
    operators.add_argument("--scope", choices=("body", "model"), default="model")
    operators.add_argument("--context", type=int, default=0)
    operators.add_argument("--media-tokens-per-sequence", type=int)
    operators.add_argument("--draft-prepare", action="store_true",
                           help="include declared draft cache preparation after model prefill")
    operators.add_argument("--no-body-defaults", dest="apply_body_defaults", action="store_false")
    operators.add_argument("--output", "-o")

    graph = sub.add_parser("graph", help="compose a pure target graph on shared device resources")
    graph.add_argument("case")
    graph.add_argument("--phase", choices=STEP_PHASES, required=True)
    graph.add_argument("--tokens", type=int, required=True, help="tokens per sequence")
    graph.add_argument("--sequences", type=int, default=1, help="sequences per participating DP replica")
    graph.add_argument("--scope", choices=("body", "model"), default="model")
    graph.add_argument("--context", type=int, default=0)
    graph.add_argument("--media-tokens-per-sequence", type=int)
    graph.add_argument("--draft-prepare", action="store_true",
                       help="include declared draft cache preparation after model prefill")
    graph.add_argument("--input-ready-ms", type=float, default=0)
    graph.add_argument("--include-submission", action="store_true")
    graph.add_argument("--replay-scope", choices=("none", "full", "piecewise"),
                       help="override the target frontend's selected capture scope")
    graph.add_argument("--skip-isolated", action="store_true")
    graph.add_argument("--primitives")
    graph.add_argument("--event-limit", type=int, default=0)
    graph.add_argument("--no-body-defaults", dest="apply_body_defaults", action="store_false")
    graph.add_argument("--export-structure", help="also write the same geometry's structure export JSON here")
    graph.add_argument("--output", "-o")

    structure = sub.add_parser("structure", help="export declared operator structure without timing", add_help=False)
    structure.add_argument("arguments", nargs=argparse.REMAINDER)
    cohorts = sub.add_parser("compare-cohorts", help="compare declared cohort variants of one case", add_help=False)
    cohorts.add_argument("arguments", nargs=argparse.REMAINDER)
    scoreboard = sub.add_parser("scoreboard", help="project a profiler native comparison into the sim scoreboard", add_help=False)
    scoreboard.add_argument("arguments", nargs=argparse.REMAINDER)
    subgraph_parity = sub.add_parser("subgraph-parity", help="verify causal 3-layer Ascend NPU subgraph parity", add_help=False)
    subgraph_parity.add_argument("arguments", nargs=argparse.REMAINDER)
    bench_packets = sub.add_parser("bench-packets", help="compile profiler observation JSONL into fit/calibrate/accuracy packets", add_help=False)
    bench_packets.add_argument("arguments", nargs=argparse.REMAINDER)
    observations = sub.add_parser("observations")
    observations.add_argument("index")
    scan_default: list[str] = []
    observations.add_argument("--scan", action="append", default=scan_default)
    observations.add_argument("--attach-profiler")
    observations.add_argument("--find")
    observations.add_argument("--output", "-o")

    rows = sub.add_parser("profiler-rows")
    rows.add_argument("source")
    rows.add_argument("--after")
    rows.add_argument("--limit", type=int, default=DEFAULT_PROFILER_ROW_LIMIT)
    rows.add_argument("--output", "-o")

    calibration = sub.add_parser("calibrate", help="record samples or bind profiler observations")
    verbs = calibration.add_subparsers(dest="calibration_verb", required=True)
    calibrate = verbs.add_parser("record")
    calibrate.add_argument("store")
    calibrate.add_argument("samples", help="JSONL: key, duration_ms, run_id, repeat_index, source, split")
    calibrate.add_argument("--output", "-o")

    bind = verbs.add_parser("bind-profiler")
    bind.add_argument("catalogue")
    bind.add_argument("store")
    bind.add_argument("bindings", help="JSONL with variant, key, run_id, split")
    bind.add_argument("--output", "-o")

    validate = sub.add_parser("validate")
    validate.add_argument("prediction")
    validate.add_argument("observation")
    validate.add_argument("--boundary", required=True)
    validate.add_argument("--output", "-o")


    study = sub.add_parser("study", help="compare explicit candidates across operator or graph probes")
    study.add_argument("manifest")
    add_admission_mode(study, default=None)
    study.add_argument("--primitives")
    study.add_argument("--output", "-o")

    accuracy = sub.add_parser("accuracy", help="independent matched-boundary accuracy and trend report")
    accuracy.add_argument("packet")
    accuracy.add_argument("--output", "-o")

    call = sub.add_parser("call", help="compose a complete declared callback and repetition protocol")
    call.add_argument("case")
    call.add_argument("declaration", help="builder, arguments and optional protocol mapping")
    add_prediction_extension_arguments(call)
    call.add_argument("--include-submission", action="store_true")
    call.add_argument("--output", "-o")

    alignment = sub.add_parser("compare-calls", help="conditional historical event/call boundary comparison")
    alignment.add_argument("case")
    alignment.add_argument("protocol")
    alignment.add_argument("--root", default=".", help="base for protocol source paths")
    alignment.add_argument("--include-submission", action="store_true",
                           help="also evaluate a separately declared host submission scenario")
    alignment.add_argument("--submission", help="JSON host submission declaration, never a timing fit")
    alignment.add_argument("--max-predictions", type=int, default=DEFAULT_MAX_PREDICTIONS)
    alignment.add_argument("--max-conditions", type=int, default=DEFAULT_MAX_CONDITIONS)
    alignment.add_argument("--output", "-o")


def _add_compose_and_waterfall_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    compose = sub.add_parser("compose", help="deterministically synthesize a complete simulation Case")
    compose.add_argument("--model")
    compose.add_argument("--hardware")
    compose.add_argument("--language-model-only", action="store_true")
    add_admission_mode(compose)
    for flag in ("--tp", "--dp", "--ep", "--pp", "--pcp", "--dcp", "--concurrency"):
        compose.add_argument(flag, type=int)
    compose.add_argument("--sp", action=argparse.BooleanOptionalAction, default=None)
    for flag in ("--num-devices", "--ranks-per-node", "--layers", "--max-num-seqs",
                 "--max-num-batched-tokens", "--max-model-len"):
        compose.add_argument(flag, type=int)
    compose.add_argument("--quant", "--quant-scheme")
    compose.add_argument("--experts", type=int, dest="experts")
    compose.add_argument("--top-k", type=int, dest="top_k")
    compose.add_argument("--prompt-tokens", type=int, default=None)
    compose.add_argument("--output-tokens", type=int, default=None)
    compose.add_argument("--prefix-tokens", type=int)
    compose.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=None)
    compose.add_argument("--graph-mode", choices=("none", "full", "piecewise"), default=None)
    compose.add_argument("--mtp-tokens", type=int, default=None)
    compose.add_argument("--mtp-accept", type=parse_mtp_accept, help=MTP_ACCEPT_HELP)
    _add_speculation_method(compose)
    compose.add_argument("--ttft-slo-ms", type=float, default=None)
    compose.add_argument("--tpot-slo-ms", type=float, default=None)
    compose.add_argument("--va-recommended", action=argparse.BooleanOptionalAction, default=None,
                         help="enable or disable the recommended serving-stack preset (default ON)")
    compose.add_argument("--raw-eager", action="store_true",
                         help="disable all optional production fusions and offloading")
    compose.add_argument("--engram-cpu-offload", action=argparse.BooleanOptionalAction, default=None)
    compose.add_argument("--multistream-overlap-shared-expert", action=argparse.BooleanOptionalAction, default=None)
    compose.add_argument("--enable-shared-expert-dp", action=argparse.BooleanOptionalAction, default=None)
    compose.add_argument("--parallel", choices=("auto", "fixed"), default=None)
    compose.add_argument(
        "--deployment", "--deployment-mode", dest="deployment",
        choices=("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"), default=None,
    )
    compose.add_argument("--role", choices=("colocated", "pd_prefill", "pd_decode"), default=None)
    compose.add_argument("--topology-preset", default=None)
    compose.add_argument("--kv-cache-dtype", type=normalize_kv_cache_dtype, choices=REPORT_CACHE_DTYPES)
    compose.add_argument("--indexer-kv-dtype", default=None)
    compose.add_argument("--structure-only", action="store_true",
                         help="allow graph/structure composition without serving prompt/output lengths")
    compose.add_argument("--stack", default=None, help="registered runtime stack name or manifest path (domain-aware default when omitted)")
    compose.add_argument("--stack-manifest", default=None, help="explicit JSON stack manifest path")
    compose.add_argument("--feature-track", default="shipping",
                         choices=("eager", "shipping", "proposed", "target"))
    enable_opt_default: list[str] = []
    compose.add_argument("--enable-opt", action="append", default=enable_opt_default, help="enable individual OptimizationMechanism ID")
    disable_opt_default: list[str] = []
    compose.add_argument("--disable-opt", action="append", default=disable_opt_default, help="exclude individual OptimizationMechanism ID")
    compose.add_argument("--block-size", type=int, default=None, help="explicit KV block size (auto-resolved when omitted)")
    compose.add_argument("--output", "-o")
    add_stdout_only_argument(compose)
    add_runtime_arguments(compose, command="compose")

    ft = sub.add_parser("feature-tracks", help="4-level waterfall (eager -> shipping -> proposed -> target -> roofline)")
    add_admission_mode(ft)
    ft.add_argument("--model", required=True)
    ft.add_argument("--hardware", default="a3")
    ft.add_argument("--stack", default=None)
    ft.add_argument("--stack-manifest", default=None)
    ft.add_argument("--phase", choices=STEP_PHASES, default="decode")
    ft.add_argument("--tokens", type=int, default=1)
    ft.add_argument("--context", type=int, default=DEFAULT_WATERFALL_CONTEXT)
    ft.add_argument("--sequences", type=int, default=DEFAULT_WATERFALL_SEQUENCES)
    ft.add_argument("--scope", choices=("body", "model"), default="model")
    for flag in ("--tp", "--dp", "--ep", "--pp", "--pcp", "--dcp",
                 "--num-devices", "--ranks-per-node", "--layers", "--mtp-tokens"):
        ft.add_argument(flag, type=int, default=None)
    ft.add_argument("--mtp-accept", type=parse_mtp_accept, help=MTP_ACCEPT_HELP)
    _add_speculation_method(ft)
    ft.add_argument("--quant", default=None)
    ft.add_argument("--kv-cache-dtype", type=normalize_kv_cache_dtype, choices=REPORT_CACHE_DTYPES)
    ft.add_argument("--indexer-kv-dtype", default=None)
    ft.add_argument("--topology-preset", default=None)
    ft.add_argument("--no-ablate-prs", dest="ablate_prs", action="store_false")
    ft.add_argument("--output", "-o")


def _add_sweep_efficiency_sla_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    sweep = sub.add_parser("sweep", help="multi-topology parallel sharding and P/D disaggregation Pareto solver")
    sweep.add_argument("case")
    sweep.add_argument("--mode", choices=("topology", "pd", "auto"), default="topology")
    sweep.add_argument("--decode-case")
    sweep.add_argument("--num-devices", type=int, default=None)
    sweep.add_argument("--sla-ms", type=float, default=None)
    sweep.add_argument("--ttft-sla-ms", type=float, default=None)
    sweep.add_argument("--tpot-sla-ms", type=float, default=None)
    sweep.add_argument("--context", type=int, default=None)
    sweep.add_argument("--prompt-tokens", type=int, default=None)
    sweep.add_argument("--output-tokens", type=int, default=None)
    sweep.add_argument("--output-budget", type=int, default=None)
    sweep.add_argument(
        "--deployment", "--deployment-mode", dest="deployment",
        choices=("colocated", "pd_disaggregated", "pd_prefill", "pd_decode"), default=None,
    )
    sweep.add_argument("--pd-transfer-mode",
                       choices=("auto", "direct_blocking_d2d", "layerwise_overlap_d2d", "pooled_dram_ssd"), default=None)
    _add_kv_transfer_rate(sweep)
    sweep.add_argument("--arrival-rps", type=positive_budget, help="offered PD request arrivals per second")
    sweep.add_argument("--pool-dram-ratio", type=float, default=None)
    sweep.add_argument("--pool-ssd-ratio", type=float, default=0.0)
    sweep.add_argument("--pool-prefix-hit-ratio", type=float, default=0.0)
    sweep.add_argument("--ddr-bw-gbps", type=float, default=None)
    sweep.add_argument("--ssd-bw-gbps", type=float, default=None)
    sweep.add_argument("--phase", choices=STEP_PHASES, default="decode")
    sweep.add_argument("--scope", choices=("body", "model"), default="model")
    sweep.add_argument("--allow-pp", dest="allow_pp", action="store_true", default=True)
    sweep.add_argument("--no-pp", dest="allow_pp", action="store_false")
    sweep.add_argument("--allow-pcp", dest="allow_pcp", action="store_true", default=True)
    sweep.add_argument("--no-pcp", dest="allow_pcp", action="store_false")
    sweep.add_argument("--allow-dcp", dest="allow_dcp", action="store_true", default=True)
    sweep.add_argument("--no-dcp", dest="allow_dcp", action="store_false")
    sweep.add_argument("--dcp-candidates", default=None, help="comma-separated DCP degrees")
    sweep.add_argument("--num-devices-grid", default=None, help="comma-separated device counts, e.g. 2,4,8")
    sweep.add_argument("--tokens-per-seq", type=int)
    sweep.add_argument("--max-sequences-per-dp", type=int, default=DEFAULT_SWEEP_MAX_SEQUENCES)
    sweep.add_argument("--candidates", default=None, help="JSON list of explicit candidate mappings")
    sweep.add_argument("--two-stage", dest="two_stage", action="store_true", default=True)
    sweep.add_argument("--no-two-stage", dest="two_stage", action="store_false")
    sweep.add_argument("--finalist-top-k", type=int, default=None)
    sweep.add_argument("--candidate-timeout-s", type=float, default=None)
    sweep.add_argument("--output-jsonl", default=None)
    sweep.add_argument("--checkpoint-jsonl", default=None)
    sweep.add_argument("--isolate-workers", action="store_true")
    sweep.add_argument("--resume", action="store_true")
    sweep.add_argument("--progress", action="store_true")
    sweep.add_argument("--output", "-o")
    add_runtime_arguments(sweep, command="sweep")
    sweep.add_argument("--jobs", default="auto", help="worker budget for independent topology candidates")
    sweep.add_argument("--hardware-derivations", default=None, help="JSON file with named derivation records")
    add_execution_arguments(sweep)
    add_admission_mode(sweep)

    eff = sub.add_parser("efficiency", help="operator-level MBU/MFU decomposition and physical roofline analysis")
    eff.add_argument("case")
    eff.add_argument("--phase", choices=STEP_PHASES, default="decode")
    eff.add_argument("--tokens", type=int, default=1)
    eff.add_argument("--context", type=int, default=DEFAULT_EFF_CONTEXT)
    eff.add_argument("--sequences", type=int, default=1)
    eff.add_argument("--scope", choices=("body", "model"), default="model")
    eff.add_argument("--fit-targets", action="store_true")
    eff.add_argument("--observed-durations")
    eff.add_argument("--pmu")
    eff.add_argument("--skip-graph", action="store_true")
    eff.add_argument("--output", "-o")
    add_admission_mode(eff)

    sla = sub.add_parser("sla", help="SLA-constrained concurrency and hardware scaling solver")
    sla.add_argument("case")
    sla.add_argument("--sla-ms", type=float, default=None)
    sla.add_argument("--context", type=int, default=None)
    sla.add_argument("--phase", choices=STEP_PHASES, default="decode")
    sla.add_argument("--scope", choices=("body", "model"), default="model")
    sla.add_argument("--tokens-per-seq", type=int)
    sla.add_argument("--emitted-tokens-per-seq", type=float)
    sla.add_argument("--max-sequences-per-dp", type=int, default=DEFAULT_SWEEP_MAX_SEQUENCES)
    sla.add_argument("--output-budget", type=int, default=None)
    for flag in ("--hbm-bw-scale", "--cube-flops-scale", "--vector-ops-scale",
                 "--link-bw-scale", "--hbm-capacity-scale"):
        sla.add_argument(flag, type=float)
    sla.add_argument("--scenarios")
    sla.add_argument("--sensitivity", choices=("baseline", "full"), default="baseline",
                     help="baseline = one counterfactual (fast default); full = all documented counterfactuals")
    sla.add_argument("--jobs", default="auto", help="worker budget for the flat (sku, scenario) pool")
    sla.add_argument("--output", "-o")
    add_runtime_arguments(sla, command="sla")
    add_execution_arguments(sla)
    add_admission_mode(sla)


def parse_placement(command: str, rest: Sequence[str]) -> tuple[argparse.Namespace, tuple[str, ...]]:
    """Consume product placement flags without loading the placement service."""
    head, tail = _split_double_dash(rest)
    parser = SimArgumentParser(add_help=False)
    parser.set_defaults(target=None)
    if not onboarding_owns_target(command, head):
        parser.add_argument("--target")
    parser.add_argument("--force-local", "--local", action="store_true")
    placement, native = parser.parse_known_args(head)
    return placement, (*native, *tail)


def _add_report_and_matrix_parsers(sub: argparse._SubParsersAction[_ParserT]) -> None:
    add_export_commands(sub)
    export = sub.choices["export"]
    export.add_argument("--accept-len", "--mtp-accept", dest="accept_len", default=1.0,
                        type=parse_mtp_accept, help=MTP_ACCEPT_HELP)
    for command in ("export", "export-xlsx"):
        leaf = sub.choices[command]
        cache = leaf._option_string_actions["--cache-dtype"]
        cache.option_strings = [*cache.option_strings, "--kv-cache-dtype"]
        leaf._option_string_actions["--kv-cache-dtype"] = cache
        cache.type = normalize_kv_cache_dtype
        cache.choices = REPORT_CACHE_DTYPES
    proposals = export._option_string_actions["--spec-tokens"]
    proposals.option_strings = [*proposals.option_strings, "--mtp-tokens"]
    export._option_string_actions["--mtp-tokens"] = proposals
    export._option_string_actions["--spec-method"].choices = None
    matrix = sub.add_parser("matrix", help="multi-model operator matrix and bench-plan export", conflict_handler="resolve")
    add_matrix_arguments(matrix)
    matrix.add_argument("--mtp-accept", type=parse_mtp_accept, help=MTP_ACCEPT_HELP)
    report_accept = sub.choices["report"]._option_string_actions["--mtp-accept"]
    report_accept.type = parse_mtp_accept
    report_accept.help = MTP_ACCEPT_HELP
    report = sub.choices["report"]
    report._option_string_actions["--spec-method"].choices = None
    report.add_argument("--no-kv-pooling", dest="kv_pooling", action="store_const", const="off")


def build_parser(*, prog: str = "mindie sim") -> argparse.ArgumentParser:
    """Build the complete argument parser organized with turnkey commands first."""
    root = SimArgumentParser(
        prog=prog,
        description=CLI_HELP_DESCRIPTION,
        epilog=CLI_HELP_EPILOG.replace("mindie sim", prog),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = root.add_subparsers(dest="command", required=True)
    _add_report_and_matrix_parsers(sub)
    screen = sub.add_parser("screen", help="screen candidate configurations against modeled capacity and timing")
    add_admission_mode(screen)
    screen.add_argument("--input-file", required=True, help="JSON candidate array or '-' for stdin")
    screen.add_argument("--metric-name", default="throughput_tok_s")
    screen.add_argument("--direction", choices=("maximize", "minimize"), default="maximize")
    screen.add_argument("--unit")
    screen.add_argument("--calibration-profile", type=Path)
    screen.add_argument("--json", action="store_true")
    screen.add_argument("--output", "-o", help="write a screening result for experiment import")
    _add_catalog_and_solve_parsers(sub)
    add_onboarding_commands(sub)
    add_sku_commands(sub)
    _add_sweep_efficiency_sla_parsers(sub)
    _add_compose_and_waterfall_parsers(sub)
    _add_sdk_step_parsers(sub)
    _add_eval_and_obs_parsers(sub)
    add_diff_campaign_arguments(sub.add_parser("diff-campaigns", help="compare two sealed benchmark campaigns"))
    for command in ("reconcile", "diff-trace"):
        reconcile = sub.add_parser(command, help="compare a canonical step with a scoped profiler capture")
        case_input = reconcile.add_mutually_exclusive_group(required=True)
        case_input.add_argument("case", nargs="?", help="JSON simulation case")
        case_input.add_argument("--case", dest="case_option", help="JSON simulation case")
        reconcile.add_argument("--kernel-csv", required=True, help="profiler kernel_details.csv")
        reconcile.add_argument("--capture", required=True, help="JSON capture boundary and accounting metadata")
        reconcile.add_argument("--trace", help="optional trace_view.json with event and region metadata")
        reconcile.add_argument("--phase", choices=STEP_PHASES, required=True)
        reconcile.add_argument("--scope", choices=("model", "body"), default="model")
        reconcile.add_argument("--tokens", type=int, required=True)
        reconcile.add_argument("--context", type=int, required=True)
        reconcile.add_argument("--sequences", type=int, default=1)
        fit_capture_default: list[str] = []
        reconcile.add_argument("--fit-capture", action="append", default=fit_capture_default, help="capture URI used for calibration")
        reconcile.add_argument(
            "--dvfs-mode", choices=("auto", "piecewise", "scalar_callback"), default="auto",
            help="choose how to replay the expected step at the observed clock",
        )
        reconcile.add_argument("--no-scorecard", action="store_true", help="omit the 3D scorecard")
        reconcile.add_argument("--quiet", action="store_true", help="disable progress heartbeats")
        add_stdout_only_argument(reconcile)
        reconcile.add_argument("--output", "-o")

    for command, choices in (
        ("compare", ("skus", "study", "cohorts")),
        ("obs", ("inventory", "index", "find", "rows", "validate", "accuracy", "compare-calls", "scoreboard",
                 "subgraph-parity", "bench-packets", "diff-campaigns")),
    ):
        group = sub.add_parser(command, help=f"Available {command} routes: {', '.join(choices)}")
        group.add_argument("subcommand", choices=choices)

    accel = sub.add_parser("build-accel", help="compile or verify the C11 runtime kernel")
    accel.add_argument("--force", action="store_true", help="recompile even when cached")
    accel.add_argument("--check", action="store_true", help="verify cached artifact without compiling")
    accel.add_argument("--output", "-o")
    return root


__all__ = [
    "CliRoute",
    "DELEGATED_COMMANDS",
    "build_parser",
    "resolve_route",
]
