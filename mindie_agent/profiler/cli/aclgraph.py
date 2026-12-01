# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""T0 pure-in-memory CLI for ``mindie-profiler aclgraph {diagnose|sq-budget|superkernel|launch-floor}``.

[Role]
  Expose deterministic ACLGraph multi-stream overlap diagnosis (A1-A5), SQ/CQ
  capture-budget checks (207008), SuperKernel eligibility, and host launch-floor
  rules as clean T0 CLI subcommands emitting compact JSON strictly <= 250 UTF-8
  bytes.

[Invariants]
  * Legacy ``--tool`` / ``--args-json`` MCP shim flags are explicitly rejected
    with exit code 2.
  * Pure in-memory T0 rules: zero ``torch``/``torch_npu``/``mindie_sim`` imports,
    zero device calls, and zero MCP tool schemas.
  * Every emitted JSON response stays strictly <= 250 UTF-8 bytes in default
    concise mode.

[Timeouts & Locks]
  Pure in-memory deterministic computation; no locks, network, or subprocesses.

[Side-Effect Policy]
  Reads only an optional ``--region-file`` JSON; writes only an optional
  ``--output`` JSON path.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.cli_kit import AgentArgumentParser, InputPayloadError, load_json_input_file
from mindie_agent.core.outcome import ExitCode

from ..abi.token_budget import MAX_ENVELOPE_BYTES, bounded_mcp_envelope
from ..analyze.aclgraph_multistream import (
    SQ_CQ_DEFAULT_CAPACITY,
    ACLGraphModelError,
    ParallelRegion,
    check_capture_budget,
    check_superkernel_eligibility,
    diagnose_region,
    effective_launch_floor_us,
)
from ..sources.assets import MAX_JSON_INPUT_BYTES as _MAX_JSON_INPUT_BYTES
from ..sources.events import ProfilerUsageError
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


def _emit_compact(payload: dict[str, Any], required: tuple[str, ...], output: str | None) -> int:
    limit = min(int(_cfg()["max_output_bytes"]), MAX_ENVELOPE_BYTES)
    payload.setdefault("ok", 1)
    bounded = bounded_mcp_envelope(payload, limit=limit, required=required)
    encoded = json.dumps(bounded, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > limit:
        raise ProfilerUsageError("aclgraph compact JSON exceeded maximum byte ceiling")
    if output:
        write_json_report(bounded, output)
    print(encoded)
    return int(ExitCode.OK) if bounded.get("ok") != 0 else int(ExitCode.RUNTIME_ERROR)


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


def _run_diagnose(argv: Sequence[str]) -> int:
    cfg = _cfg()
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph diagnose",
        description="Diagnose multi-stream ACLGraph overlap (A1-A5) or compact replay metrics (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--region-file", default=None, help="JSON file describing a ParallelRegion")
    parser.add_argument("--region-json", default=None, help="inline JSON object describing a ParallelRegion")
    parser.add_argument("--op-count", type=int, default=None, help="captured operator count for metric-summary mode")
    parser.add_argument("--graph-breaks", type=int, default=None, help="observed graph break count")
    parser.add_argument("--eager-ms", type=float, default=None, help="eager step latency (ms)")
    parser.add_argument("--replay-ms", type=float, default=None, help="ACLGraph replay latency (ms)")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    args = parser.parse_args(list(argv))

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
            "net": round(result.net_speedup_us, 2),
            "wall": round(result.wall_us, 2),
            "cause": result.cause,
            "grade": result.evidence_grade,
            "rec": list(result.recommendations[:2]),
        }
        return _emit_compact(payload, ("ok", "r", "code", "cause", "grade", "ov", "net", "wall"), args.output)

    if (
        args.op_count is None
        and args.graph_breaks is None
        and args.eager_ms is None
        and args.replay_ms is None
    ):
        raise ProfilerUsageError(
            "aclgraph diagnose requires --region-file/--region-json or explicit metric flags "
            "(--op-count, --graph-breaks, --eager-ms, --replay-ms)"
        )
    op_count = 0 if args.op_count is None else args.op_count
    graph_breaks = 0 if args.graph_breaks is None else args.graph_breaks
    eager_ms = 0.0 if args.eager_ms is None else args.eager_ms
    replay_ms = 0.0 if args.replay_ms is None else args.replay_ms
    if op_count < 0 or graph_breaks < 0 or eager_ms < 0 or replay_ms < 0:
        raise ProfilerUsageError("aclgraph diagnose metric counts and latencies must be non-negative")
    gain_digits = int(cfg["gain_round_digits"])
    healthy_gain = float(cfg["diagnose_healthy_gain"])
    gain = round(eager_ms / replay_ms, gain_digits) if (eager_ms > 0 and replay_ms > 0) else 0.0
    status = "degraded" if graph_breaks > 0 else ("healthy" if gain >= healthy_gain else "neutral")
    payload = {
        "ok": 1,
        "r": "diagnose",
        "st": status,
        "ops": op_count,
        "brk": graph_breaks,
        "gain": gain,
    }
    return _emit_compact(payload, ("ok", "r", "st", "ops", "brk", "gain"), args.output)


def _run_sq_budget(argv: Sequence[str]) -> int:
    cfg = _cfg()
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
    parser.add_argument("--capacity", "--sq-limit", dest="capacity", type=int,
                        default=None, help=f"SQ/CQ stream-queue capacity (default: {SQ_CQ_DEFAULT_CAPACITY})")
    parser.add_argument("--mode", default=None, help="ACLGraph mode (piecewise/full/full_decode_only/none)")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    args = parser.parse_args(list(argv))

    if (
        args.op_count is None
        and args.captured_batch_sizes is None
        and args.subgraphs_per_step is None
        and args.active_streams_per_graph is None
        and args.capacity is None
        and args.mode is None
    ):
        raise ProfilerUsageError(
            "aclgraph sq-budget requires explicit input flags "
            "(--op-count, --captured-batch-sizes, --subgraphs-per-step, "
            "--active-streams-per-graph, --capacity/--sq-limit, or --mode)"
        )
    capacity = SQ_CQ_DEFAULT_CAPACITY if args.capacity is None else args.capacity
    mode = "piecewise" if args.mode is None else args.mode
    try:
        if args.op_count is not None:
            budget = check_capture_budget(args.op_count, 1, 1, capacity=capacity, mode=mode)
        else:
            budget = check_capture_budget(
                1 if args.captured_batch_sizes is None else args.captured_batch_sizes,
                1 if args.subgraphs_per_step is None else args.subgraphs_per_step,
                1 if args.active_streams_per_graph is None else args.active_streams_per_graph,
                capacity=capacity,
                mode=mode,
            )
    except (ACLGraphModelError, ValueError) as exc:
        raise ProfilerUsageError(f"aclgraph sq-budget: {exc}") from exc

    ratio_digits = int(cfg["ratio_round_digits"])
    payload = {
        "ok": 1,
        "r": "sq-budget",
        "need": budget.required,
        "cap": budget.capacity,
        "util": round(budget.required / budget.capacity, ratio_digits),
        "fits": int(budget.fits),
        "ovf": not budget.fits,
        "err": budget.error_code,
        "rec": budget.recommendation,
    }
    return _emit_compact(payload, ("ok", "r", "need", "cap", "fits", "ovf", "err"), args.output)


def _run_superkernel(argv: Sequence[str]) -> int:
    cfg = _cfg()
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph superkernel",
        description="Check SuperKernel device-loop fusion eligibility (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--static-decode", action=argparse.BooleanOptionalAction, default=None,
                        help="static decode shape eligibility flag")
    parser.add_argument("--capturable-ops", action=argparse.BooleanOptionalAction, default=None,
                        help="all operators capturable without AI-CPU sync")
    parser.add_argument("--dynamic-tiling-host-sync", action=argparse.BooleanOptionalAction, default=None,
                        help="whether dynamic tiling requires host synchronization")
    parser.add_argument("--op-count", type=int, default=None, help="optional total operator count for density estimate")
    parser.add_argument("--fusable-ops", type=int, default=None, help="optional fusable operator count")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    args = parser.parse_args(list(argv))

    if (
        args.static_decode is None
        and args.capturable_ops is None
        and args.dynamic_tiling_host_sync is None
        and args.op_count is None
        and args.fusable_ops is None
    ):
        raise ProfilerUsageError(
            "aclgraph superkernel requires explicit input flags "
            "(--static-decode/--no-static-decode, --capturable-ops/--no-capturable-ops, "
            "--dynamic-tiling-host-sync, --op-count, or --fusable-ops)"
        )
    static_decode = True if args.static_decode is None else bool(args.static_decode)
    capturable_ops = True if args.capturable_ops is None else bool(args.capturable_ops)
    dynamic_tiling_host_sync = (
        False if args.dynamic_tiling_host_sync is None else bool(args.dynamic_tiling_host_sync)
    )
    try:
        result = check_superkernel_eligibility(
            static_decode=static_decode,
            capturable_ops=capturable_ops,
            dynamic_tiling_host_sync=dynamic_tiling_host_sync,
        )
    except ACLGraphModelError as exc:
        raise ProfilerUsageError(f"aclgraph superkernel: {exc}") from exc

    payload: dict[str, Any] = {
        "ok": 1,
        "r": "superkernel",
        "eligible": int(result.eligible),
        "static": int(result.static_decode),
        "dcci": int(result.dcci_after_kernel_end),
        "reason": result.reason,
    }
    if args.op_count is not None or args.fusable_ops is not None:
        ops = max(1, int(args.op_count if args.op_count is not None else 1))
        fusable = max(0, int(args.fusable_ops if args.fusable_ops is not None else 0))
        density = round(min(1.0, fusable / ops), int(cfg["ratio_round_digits"]))
        payload.update({
            "ops": ops,
            "fus": fusable,
            "den": density,
            "rec": bool(result.eligible and density >= float(cfg["superkernel_min_density"])),
        })
    return _emit_compact(payload, ("ok", "r", "eligible", "static", "dcci"), args.output)


def _run_launch_floor(argv: Sequence[str]) -> int:
    cfg = _cfg()
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph launch-floor",
        description="Return per-kernel ACLGraph/eager Host launch floor in microseconds (<=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("--mode", default=None,
                        help="launch mode (full/piecewise/full_decode_only/superkernel/none)")
    parser.add_argument("--superkernel", action="store_true", default=False,
                        help="evaluate with SuperKernel device-loop enabled")
    parser.add_argument("--op-count", type=int, default=None, help="optional op count for total launch floor")
    parser.add_argument("--launch-us-per-op", type=float, default=None,
                        help="optional override launch cost per op (us)")
    parser.add_argument("--device-us", type=float, default=None,
                        help="optional device busy duration (us) for host/device bound classification")
    parser.add_argument("--output", "-o", default=None, help="atomically write JSON output to path")
    args = parser.parse_args(list(argv))

    if (
        args.mode is None
        and not args.superkernel
        and args.op_count is None
        and args.launch_us_per_op is None
        and args.device_us is None
    ):
        raise ProfilerUsageError(
            "aclgraph launch-floor requires explicit input flags "
            "(--mode, --superkernel, --op-count, --launch-us-per-op, or --device-us)"
        )
    mode = "full" if args.mode is None else args.mode
    try:
        floor_us = effective_launch_floor_us(mode, superkernel=bool(args.superkernel))
    except ACLGraphModelError as exc:
        raise ProfilerUsageError(f"aclgraph launch-floor: {exc}") from exc

    if args.device_us is not None and (not math.isfinite(args.device_us) or args.device_us < 0):
        raise ProfilerUsageError("--device-us must be a non-negative finite number")
    if args.launch_us_per_op is not None and (
        not math.isfinite(args.launch_us_per_op) or args.launch_us_per_op < 0
    ):
        raise ProfilerUsageError("--launch-us-per-op must be a non-negative finite number")

    payload: dict[str, Any] = {
        "ok": 1,
        "r": "launch-floor",
        "mode": str(mode).strip().lower(),
        "us": floor_us,
        "sk": int(bool(args.superkernel)),
    }
    if args.op_count is not None:
        if args.op_count < 0:
            raise ProfilerUsageError("--op-count must be non-negative")
        per_op = float(args.launch_us_per_op) if args.launch_us_per_op is not None else float(floor_us)
        us_digits = int(cfg["us_round_digits"])
        raw_floor = args.op_count * per_op
        payload["flr_us"] = round(raw_floor, us_digits)
        if args.device_us is not None:
            dev_us = float(args.device_us)
            payload["dev_us"] = round(dev_us, us_digits)
            payload["bnd"] = "host" if raw_floor >= dev_us else "device"
    return _emit_compact(payload, ("ok", "r", "mode", "us", "sk"), args.output)


def _root_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler aclgraph",
        description="Pure in-memory T0 ACLGraph performance rules (compact JSON <=250 B).",
        allow_abbrev=False,
    )
    parser.add_argument("rule", choices=ACLGRAPH_SUBCOMMANDS, help="ACLGraph rule subcommand")
    return parser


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
    rest = raw[1:]
    if rule == "diagnose":
        return _run_diagnose(rest)
    if rule == "sq-budget":
        return _run_sq_budget(rest)
    if rule == "superkernel":
        return _run_superkernel(rest)
    if rule == "launch-floor":
        return _run_launch_floor(rest)
    print(
        f"mindie profiler aclgraph: unknown subcommand {rule!r} "
        f"(choose from {', '.join(ACLGRAPH_SUBCOMMANDS)})",
        file=sys.stderr,
    )
    return int(ExitCode.USAGE_ERROR)


__all__ = ["ACLGRAPH_SUBCOMMANDS", "main"]
