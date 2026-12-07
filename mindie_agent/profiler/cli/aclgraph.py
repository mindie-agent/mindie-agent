# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ACLGraph capture evidence, measured replay comparisons, and resource estimates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.core.cli_kit import AgentArgumentParser, InputPayloadError, load_json_input_file
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.redact import redact_absolute_paths

from ..abi.token_budget import MAX_ENVELOPE_BYTES, bounded_mcp_envelope
from ..analyze.aclgraph_dag import scan_rank_graph
from ..analyze.aclgraph_multistream import (
    ACLGraphModelError,
    ParallelRegion,
    check_capture_budget,
    check_superkernel_eligibility,
    diagnose_region,
    effective_launch_floor_us,
)
from ..analyze.scene_detector import capture_scene
from ..analyze.segment import resolve_capture
from ..sources.assets import MAX_JSON_INPUT_BYTES as _MAX_JSON_INPUT_BYTES
from ..sources.capture_bundle import read_capture_evidence
from ..sources.events import ProfilerError, ProfilerUsageError
from ..sources.profiler_configs import DEFAULT_ACLGRAPH_LAUNCH_CONFIG
from .comm import add_capture_read_arguments
from .main import load_cli_contracts, write_json_report

ACLGRAPH_SUBCOMMANDS = ("diagnose", "sq-budget", "superkernel", "launch-floor")


def _cfg() -> Mapping[str, Any]:
    return load_cli_contracts()["aclgraph"]


def _has_legacy_shim_flag(argv: Sequence[str]) -> bool:
    for token in argv:
        if token in {"--tool", "--args-json"}:
            return True
        if token.startswith("--tool=") or token.startswith("--args-json="):
            return True
    return False


def _emit(
    payload: dict[str, Any], output: str | None, *,
    required: tuple[str, ...] = (), detail: dict[str, Any] | None = None,
) -> int:
    limit = min(int(_cfg()["max_output_bytes"]), MAX_ENVELOPE_BYTES)
    payload.setdefault("ok", 1)
    card = bounded_mcp_envelope(payload, limit=limit, required=required) if required else payload
    encoded = json.dumps(card, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if required and len(encoded.encode("utf-8")) > limit:
        raise ProfilerUsageError("aclgraph compact JSON exceeded maximum byte ceiling")
    if output:
        write_json_report({**card, **detail} if detail is not None else card, output)
    print(encoded)
    return int(ExitCode.OK) if card["ok"] != 0 else int(ExitCode.RUNTIME_ERROR)


def _load_region_mapping(region_file: str | None, region_json: str | None) -> Mapping[str, Any]:
    if region_file and region_json:
        raise ProfilerUsageError("aclgraph diagnose accepts either --region-file or --region-json, not both")
    if region_file:
        target = Path(region_file).expanduser()
        try:
            if not target.is_file():
                raise ProfilerUsageError(f"region file not found: {target}")
            raw_obj = load_json_input_file(target.absolute(), max_bytes=_MAX_JSON_INPUT_BYTES)
        except InputPayloadError as exc:
            raise ProfilerUsageError(f"invalid --region-file JSON: {exc}") from exc
    else:
        try:
            raw_obj = json.loads(str(region_json))
        except ValueError as exc:
            raise ProfilerUsageError(f"invalid --region-json: {exc}") from exc
    if not isinstance(raw_obj, Mapping):
        raise ProfilerUsageError("region specification must be a JSON object")
    if "region" in raw_obj and isinstance(raw_obj["region"], Mapping) and len(raw_obj) == 1:
        return raw_obj["region"]
    return raw_obj


def _diagnose_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph diagnose",
        description="Diagnose multi-stream ACLGraph overlap (A1-A5) or compact replay metrics (<=250 B).",
        allow_abbrev=False,
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--root", help="measure streams and graph occurrences from a capture")
    inputs.add_argument("--region-file", help="JSON file describing a ParallelRegion")
    inputs.add_argument("--region-json", help="inline JSON object describing a ParallelRegion")
    add_capture_read_arguments(parser)
    parser.add_argument("--op-count", type=int, default=None, help="captured operator count for metric-summary mode")
    parser.add_argument("--graph-breaks", type=int, default=None, help="observed graph break count")
    parser.add_argument("--eager-ms", type=float, default=None, help="eager step latency (ms)")
    parser.add_argument("--replay-ms", type=float, default=None, help="ACLGraph replay latency (ms)")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    return parser


def _run_diagnose(argv: Sequence[str]) -> int:
    args = _diagnose_parser().parse_args(list(argv))
    cfg = _cfg()
    metrics = (args.op_count, args.graph_breaks, args.eager_ms, args.replay_ms)
    if (args.root or args.region_file or args.region_json) and any(value is not None for value in metrics):
        raise ProfilerUsageError("choose a capture root, a region, or a measured eager/replay pair")
    if args.root:
        bundle = resolve_capture(args.root, source=args.source, ranks=args.rank)
        capture = bundle.evidence
        ranks = bundle.ranks
        by_rank = {}
        for source in ranks:
            facts = scan_rank_graph(source, max_rows=args.max_rows, timeout_s=args.timeout_s)
            by_rank[source.rank_id] = {
                "rows": facts.rows, "stream_count": facts.stream_count,
                "wall_us": facts.wall_ns / 1_000 if facts.wall_ns is not None else None,
                "multistream_overlap_us": (facts.multistream_overlap_ns / 1_000
                                           if facts.multistream_overlap_ns is not None else None),
                "graph_occurrence_count": len(facts.occurrences),
                "incomplete_graph_occurrences": facts.incomplete_occurrences,
            }
        return _emit({"r": "diagnose", "capture_id": capture.capture_id, "ranks": by_rank,
                      "graph_mode": capture.launch.graph_mode if capture.launch else None,
                      "brk": None, "eager_ms": None, "replay_ms": None}, args.output)

    if args.region_file or args.region_json:
        region_map = _load_region_mapping(args.region_file, args.region_json)
        try:
            parsed = ParallelRegion.from_mapping(region_map)
            result = diagnose_region(parsed)
        except (ACLGraphModelError, KeyError, TypeError, ValueError) as exc:
            raise ProfilerUsageError(f"aclgraph diagnose: {exc}") from exc
        payload = {
            "ok": 1,
            "r": "diagnose",
            "code": result.code,
            "ov": round(result.overlap_pct, 2),
            "ov_us": round(result.details["overlap_us"], 2),
            "net": round(result.net_speedup_us, 2),
            "wall": round(result.wall_us, 2),
            "cause": result.cause,
            "grade": result.evidence_grade,
            "rec": list(result.recommendations[:2]),
        }
        return _emit(payload, args.output,
                     required=("ok", "r", "code", "cause", "grade", "ov", "ov_us", "net", "wall"))

    if args.eager_ms is None or args.replay_ms is None:
        raise ProfilerUsageError("supply both --eager-ms and --replay-ms, a capture root, or a region")
    if any(not math.isfinite(value) or value <= 0 for value in (args.eager_ms, args.replay_ms)):
        raise ProfilerUsageError("eager and replay latencies must be finite and positive")
    if any(value is not None and value < 0 for value in (args.op_count, args.graph_breaks)):
        raise ProfilerUsageError("operator and graph-break counts must be non-negative")
    gain = round(args.eager_ms / args.replay_ms, int(cfg["gain_round_digits"]))
    if args.graph_breaks:
        status = "degraded"
    elif args.graph_breaks == 0 and gain >= float(cfg["diagnose_healthy_gain"]):
        status = "healthy"
    else:
        status = "neutral"
    return _emit({
        "r": "diagnose", "st": status, "ops": args.op_count, "brk": args.graph_breaks,
        "gain": gain, "eager_ms": args.eager_ms, "replay_ms": args.replay_ms,
    }, args.output)


def _sq_budget_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph sq-budget",
        description="Check Ascend 207008 SQ/CQ stream-queue capture budget (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--captured-batch-sizes", type=int, default=None, help="captured batch-size buckets")
    parser.add_argument("--subgraphs-per-step", type=int, default=None, help="subgraphs per decode step")
    parser.add_argument("--active-streams-per-graph", type=int, default=None, help="active streams per graph")
    parser.add_argument("--op-count", type=int, default=None,
                        help="direct required SQ/CQ slot count (shorthand for batch*subgraphs*streams)")
    parser.add_argument("--root", help="capture root for saved SKU, mode, and failure evidence")
    parser.add_argument("--sku", help="device SKU or product family")
    parser.add_argument("--cann-version", help="runtime version for supplied capacity measurements")
    parser.add_argument("--capacity", "--stream-limit", dest="stream_limit", type=int, help="total stream limit")
    parser.add_argument("--sq-limit", type=int, help="total submission queue limit")
    parser.add_argument("--cq-limit", type=int, help="total completion queue limit")
    parser.add_argument("--available-streams", type=int, help="measured available stream capacity")
    parser.add_argument("--available-sq", type=int, help="measured available submission queues")
    parser.add_argument("--available-cq", type=int, help="measured available completion queues")
    parser.add_argument("--allocated-streams", type=int, help="observed existing stream allocations")
    parser.add_argument("--reserved-streams", type=int, help="additional stream reservations")
    parser.add_argument("--error-code", help="observed runtime error code")
    parser.add_argument("--mode", help="ACLGraph mode (eager/piecewise/full/full_decode_only)")
    parser.add_argument("--output", "-o", help="atomically write the detailed capacity report to path")
    return parser


def _documented_stream_limit(sku: str | None) -> int | None:
    if not sku:
        return None
    family = sku.casefold().replace(" ", "")
    if family.startswith(("atlas200i", "atlas500a2")):
        return 512
    if family.startswith(("atlasa3", "atlasa2")) or detect_chip_family(sku) in {"A2", "A3", "A5"}:
        return DEFAULT_ACLGRAPH_LAUNCH_CONFIG.documented_stream_limit
    return None


def _saved_value(provided: str | None, saved: str | None, field: str) -> str | None:
    if provided is not None and saved is not None and provided.casefold() != saved.casefold():
        raise ProfilerUsageError(f"{field} disagrees with saved capture evidence")
    return provided if provided is not None else saved


def _run_sq_budget(argv: Sequence[str]) -> int:
    args = _sq_budget_parser().parse_args(list(argv))
    capture = read_capture_evidence(args.root) if args.root else None
    launch = capture.launch if capture else None
    sku = _saved_value(args.sku, capture.sku if capture else None, "--sku")
    cann = _saved_value(args.cann_version, capture.cann_version if capture else None, "--cann-version")
    mode = _saved_value(args.mode, launch.graph_mode if launch else None, "--mode")
    mode = "full_decode_only" if mode and mode.casefold() == "full_decode" else (mode or "piecewise")
    mode = check_capture_budget(0, 0, 0, mode=mode).mode
    factors = (args.captured_batch_sizes, args.subgraphs_per_step, args.active_streams_per_graph)
    factor_count = sum(value is not None for value in factors)
    if args.op_count is not None and factor_count:
        raise ProfilerUsageError("choose --op-count or the three demand factors")
    if factor_count not in (0, len(factors)):
        raise ProfilerUsageError("supply --captured-batch-sizes, --subgraphs-per-step, and --active-streams-per-graph together")
    confirmed = args.error_code == "207008" or bool(capture and capture.confirmed_stream_exhaustion)
    demand = None
    if args.op_count is not None:
        demand = check_capture_budget(args.op_count, 1, 1, mode=mode).required
    elif factor_count:
        demand = check_capture_budget(*factors, mode=mode).required
    elif mode in ("eager", "none"):
        demand = 0
    elif not confirmed and not sku and not args.root:
        raise ProfilerUsageError("supply a capture, SKU, graph demand, or observed runtime error")

    documented = _documented_stream_limit(sku)
    totals = (args.stream_limit if args.stream_limit is not None else documented, args.sq_limit, args.cq_limit)
    free = (args.available_streams, args.available_sq, args.available_cq)
    allocations = (args.allocated_streams, args.reserved_streams)
    if any(value is not None and value <= 0 for value in totals):
        raise ProfilerUsageError("resource limits must be positive")
    if any(value is not None and value < 0 for value in (*free, *allocations)):
        raise ProfilerUsageError("resource measurements must be non-negative")
    if any(total is not None and available is not None and available > total
           for total, available in zip(totals, free, strict=True)):
        raise ProfilerUsageError("available capacity exceeds the corresponding total limit")
    fits = None
    if demand == 0:
        fits = True
    elif demand is not None and any(value is not None and demand > value for value in (*totals, *free)):
        fits = False
    elif demand is not None and free[0] is not None and all(
        available is not None or total is None
        for total, available in zip(totals[1:], free[1:], strict=True)
    ):
        fits = True
    capacity = next((limit for limit in totals if limit is not None), None)
    card = {
        "r": "sq-budget", "need": demand, "cap": capacity, "fits": fits,
        "ovf": not fits if fits is not None else None, "err": "207008" if confirmed else None,
        "mode": mode, "documented_stream_limit": documented,
    }
    return _emit(card, args.output, required=("ok", "r", "need", "cap", "fits", "ovf", "err"), detail={
        "sku": sku, "cann_version": cann,
        "total_limits": dict(zip(("streams", "sq", "cq"), totals, strict=True)),
        "available_capacity": dict(zip(("streams", "sq", "cq"), free, strict=True)),
        "allocated_streams": allocations[0], "reserved_streams": allocations[1],
        "capacity_evidence": "available_capacity_measurement" if any(value is not None for value in free)
        else "available_capacity_unmeasured",
    })


def _superkernel_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph superkernel",
        description="Check SuperKernel device-loop fusion eligibility (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--baseline-root", help="capture with saved SuperKernel disabled")
    parser.add_argument("--candidate-root", help="capture with saved SuperKernel enabled")
    add_capture_read_arguments(parser)
    parser.add_argument("--static-decode", action=argparse.BooleanOptionalAction, default=None,
                        help="static decode shape eligibility flag")
    parser.add_argument("--capturable-ops", action=argparse.BooleanOptionalAction, default=None,
                        help="all operators capturable without AI-CPU sync")
    parser.add_argument("--dynamic-tiling-host-sync", action=argparse.BooleanOptionalAction, default=None,
                        help="whether dynamic tiling requires host synchronization")
    parser.add_argument("--op-count", type=int, default=None, help="optional total operator count for density estimate")
    parser.add_argument("--fusable-ops", type=int, default=None, help="optional fusable operator count")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    return parser


def _measured_superkernel(args: argparse.Namespace) -> int:
    if not args.baseline_root or not args.candidate_root:
        raise ProfilerUsageError("supply both --baseline-root and --candidate-root")
    captures = [read_capture_evidence(root) for root in (args.baseline_root, args.candidate_root)]
    baseline, candidate = captures
    if (baseline.launch is None or candidate.launch is None or baseline.launch.superkernel is not False
            or candidate.launch.superkernel is not True):
        raise ProfilerUsageError("saved launch flags must establish SuperKernel off on baseline and on on candidate")
    left, right = map(capture_scene, captures)
    required = ("model", "checkpoint_identity", "device", "runtime", "graph_mode", "tp", "dp", "shape")
    if any(key not in left or key not in right for key in required):
        raise ProfilerUsageError("SuperKernel comparison requires saved model, hardware, graph mode and matched request evidence")
    fields = (left.keys() | right.keys()) - {"superkernel"}
    mismatches = sorted(key for key in fields if left.get(key) != right.get(key))
    if mismatches:
        raise ProfilerUsageError(f"SuperKernel capture workload or launch mismatch: {', '.join(mismatches)}")

    def measure(capture, root: str) -> dict:
        ranks = resolve_capture(root, source=args.source, ranks=args.rank).ranks
        by_rank = {}
        for source in ranks:
            graph = scan_rank_graph(source, max_rows=args.max_rows, timeout_s=args.timeout_s)
            rows = graph.occurrences
            by_rank[source.rank_id] = {
                "graph_occurrence_count": len(rows),
                "graph_row_count_p50": median(row.row_count for row in rows) if rows else None,
                "device_graph_span_us_p50": median(row.span_us for row in rows) if rows else None,
                "incomplete_graph_occurrences": graph.incomplete_occurrences,
            }
        tpot = [request.tpot_ms for batch in capture.requests for request in batch.requests
                if request.tpot_ms is not None]
        return {"capture_id": capture.capture_id, "superkernel": capture.launch.superkernel,
                "ranks": by_rank, "request_tpot_ms_p50": median(tpot) if tpot else None,
                "request_tpot_count": len(tpot)}

    return _emit({
        "r": "superkernel",
        "baseline": measure(baseline, args.baseline_root), "candidate": measure(candidate, args.candidate_root),
        "graph_occurrence_basis": "exported_model_id_and_repeated_task_sequence",
        "fusion_density": None, "dcci": None,
    }, args.output)


def _run_superkernel(argv: Sequence[str]) -> int:
    args = _superkernel_parser().parse_args(list(argv))
    cfg = _cfg()
    toggles = (args.static_decode, args.capturable_ops, args.dynamic_tiling_host_sync)
    counts = (args.op_count, args.fusable_ops)
    if args.baseline_root or args.candidate_root:
        if any(value is not None for value in (*toggles, *counts)):
            raise ProfilerUsageError("choose measured captures or explicit eligibility inputs")
        return _measured_superkernel(args)
    if all(value is None for value in (*toggles, *counts)):
        raise ProfilerUsageError("superkernel requires explicit eligibility inputs or two captures")
    if (args.op_count is None) != (args.fusable_ops is None):
        raise ProfilerUsageError("fusion density requires both --op-count and --fusable-ops")
    result = check_superkernel_eligibility(
        static_decode=args.static_decode is not False,
        capturable_ops=args.capturable_ops is not False,
        dynamic_tiling_host_sync=args.dynamic_tiling_host_sync is True,
    )
    payload: dict[str, Any] = {"r": "superkernel", "eligible": int(result.eligible),
                               "static": int(result.static_decode), "dcci": result.dcci_after_kernel_end, "reason": result.reason}
    if args.op_count is not None:
        if not 0 <= args.fusable_ops <= args.op_count or args.op_count == 0:
            raise ProfilerUsageError("operator counts must satisfy 0 <= fusable <= total, with a positive total")
        density = round(args.fusable_ops / args.op_count, int(cfg["ratio_round_digits"]))
        payload.update(ops=args.op_count, fus=args.fusable_ops, den=density)
    return _emit(payload, args.output)


def _launch_floor_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph launch-floor",
        description="Return per-kernel ACLGraph/eager Host launch floor in microseconds (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--mode", default=None,
                        help="launch mode (full/piecewise/full_decode/full_decode_only/superkernel/none)")
    parser.add_argument("--superkernel", action="store_true", default=False,
                        help="evaluate with SuperKernel device-loop enabled")
    parser.add_argument("--op-count", type=int, default=None, help="optional op count for total launch floor")
    parser.add_argument("--launch-us-per-op", type=float, default=None,
                        help="optional override launch cost per op (us)")
    parser.add_argument("--device-us", type=float, help="measured device span (us)")
    parser.add_argument("--host-submit-us", type=float, help="measured elapsed host submission span (us)")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    return parser


def _run_launch_floor(argv: Sequence[str]) -> int:
    args = _launch_floor_parser().parse_args(list(argv))
    cfg = _cfg()
    measured = (args.host_submit_us, args.device_us)
    values = (args.launch_us_per_op, *measured)
    if not args.mode and not args.superkernel and args.op_count is None and all(value is None for value in values):
        raise ProfilerUsageError("launch-floor requires a launch mode or operator count")
    if args.op_count is None and (args.launch_us_per_op is not None or args.host_submit_us is not None):
        raise ProfilerUsageError("launch costs and measurements require --op-count for the same scope")
    if args.op_count is not None and args.op_count < 0:
        raise ProfilerUsageError("--op-count must be non-negative")
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in values):
        raise ProfilerUsageError("launch and device timing values must be finite and non-negative")
    mode = args.mode or "full"
    configured = effective_launch_floor_us(mode, superkernel=args.superkernel)
    per_op = args.launch_us_per_op if args.launch_us_per_op is not None else configured
    digits = int(cfg["us_round_digits"])
    payload = {
        "r": "launch-floor", "mode": mode.strip().lower(), "us": per_op,
        "sk": int(args.superkernel or mode.strip().lower() in ("superkernel", "aclgraph_superkernel")),
        "basis": "provided_prior" if args.launch_us_per_op is not None else "configured_prior",
    }
    if args.op_count is not None:
        floor = args.op_count * per_op
        payload["flr_us"] = round(floor, digits)
        if args.device_us is not None:
            payload["dev_us"] = round(args.device_us, digits)
            if args.host_submit_us is None:
                payload["bnd"] = "host" if floor >= args.device_us else "device"
            else:
                payload["bnd"] = "host" if args.host_submit_us > args.device_us else (
                    "device" if args.device_us > args.host_submit_us else "equal")
    if args.host_submit_us is not None:
        payload["host_submit_us"] = args.host_submit_us
    return _emit(payload, args.output)


def _root_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph",
        description="Inspect ACLGraph captures and model graph resource and launch costs.",
        allow_abbrev=False,
    )
    parser.add_argument("rule", choices=ACLGRAPH_SUBCOMMANDS, help="ACLGraph rule subcommand")
    return parser


def _schema_parser(rest: Sequence[str]) -> tuple[argparse.ArgumentParser, Sequence[str]]:
    parsers = {
        "diagnose": _diagnose_parser,
        "sq-budget": _sq_budget_parser,
        "superkernel": _superkernel_parser,
        "launch-floor": _launch_floor_parser,
    }
    if rest and rest[0] in parsers:
        return parsers[rest[0]](), ()
    return _root_parser(), ACLGRAPH_SUBCOMMANDS


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv or ())
    if _has_legacy_shim_flag(raw):
        print(
            "mindie profiler aclgraph: legacy --tool / --args-json MCP dispatcher was retired; "
            "use native subcommands: diagnose | sq-budget | superkernel | launch-floor.",
            file=sys.stderr,
        )
        return int(ExitCode.USAGE_ERROR)
    if not raw or raw[0] in {"-h", "--help"}:
        _root_parser().print_help()
        return int(ExitCode.OK)
    rule = raw[0]
    handlers = {
        "diagnose": _run_diagnose, "sq-budget": _run_sq_budget,
        "superkernel": _run_superkernel, "launch-floor": _run_launch_floor,
    }
    if rule not in handlers:
        message = redact_absolute_paths(f"unknown subcommand {rule!r}", "[path]")
        print(f"mindie profiler aclgraph: {message}", file=sys.stderr)
        return int(ExitCode.USAGE_ERROR)
    try:
        return handlers[rule](raw[1:])
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        message = redact_absolute_paths(str(exc), "[path]")
        print(f"mindie profiler aclgraph {rule}: {message}", file=sys.stderr)
        return int(ExitCode.USAGE_ERROR)


__all__ = ["ACLGRAPH_SUBCOMMANDS", "main"]
