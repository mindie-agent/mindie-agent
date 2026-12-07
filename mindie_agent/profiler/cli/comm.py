# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Report collective counts, transport measurements, and rank-local overlap."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from mindie_agent.contracts.communication import RankPlacement
from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    InputPayloadError,
    emit_raw_json,
    load_json_input_file,
)
from mindie_agent.core.io import sha256_file_with_size
from mindie_agent.core.outcome import ExitCode

from ..analyze.collective_readiness import read_collective_readiness
from ..analyze.segment import load_steps_file, resolve_capture
from ..sources.assets import MAX_JSON_INPUT_BYTES
from ..sources.errors import ProfilerError, ProfilerUsageError
from .main import write_json_report


def add_capture_read_arguments(parser: argparse.ArgumentParser) -> None:
    """Define common bounded capture reader arguments for evidence commands."""
    parser.add_argument("--rank", action="append", help="rank ID or index (repeatable)")
    parser.add_argument("--source", choices=("auto", "csv", "db", "trace"), default="auto")
    parser.add_argument("--timeout-s", type=float, default=60.0, help="capture read budget in seconds")
    parser.add_argument("--max-rows", type=int, default=5_000_000, help="maximum rows read per rank")


def _parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler comm",
        description="Summarize rank-local collective operations and transport evidence.",
        allow_abbrev=False,
    )
    parser.add_argument("--root", required=True, help="capture root, rank directory, or profiler source")
    add_capture_read_arguments(parser)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--full-range", action="store_true", help="measure all captured operations")
    scope.add_argument("--steps-file", help="profile step window JSON")
    parser.add_argument("--rank-map", help="JSON object with a ranks array of rank_id, replica, local_rank and optional device")
    parser.add_argument("--output", "-o", help="atomically write the communication report")
    return parser


def _read_rank_map(path: str | None) -> tuple[RankPlacement, ...]:
    if path is None:
        return ()
    try:
        document = load_json_input_file(Path(path).expanduser().absolute(), max_bytes=MAX_JSON_INPUT_BYTES)
    except InputPayloadError as exc:
        raise ProfilerUsageError(f"--rank-map: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("ranks"), list) or not document["ranks"]:
        raise ProfilerUsageError("--rank-map must contain a non-empty ranks array")
    placements = []
    for row in document["ranks"]:
        if not isinstance(row, dict):
            raise ProfilerUsageError("--rank-map entries must be objects")
        rank_id, replica, local_rank, device = (row.get(key) for key in ("rank_id", "replica", "local_rank", "device"))
        numbers = (replica, local_rank) if device is None else (replica, local_rank, device)
        if not isinstance(rank_id, str) or not rank_id or any(type(value) is not int or value < 0 for value in numbers):
            raise ProfilerUsageError("--rank-map entries require a rank_id and non-negative integer coordinates")
        placements.append(RankPlacement(rank_id, device, local_rank, replica, "explicit_rank_map"))
    return tuple(placements)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.max_rows <= 0 or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
            raise ProfilerUsageError("--max-rows and --timeout-s must be positive")
        bundle = resolve_capture(args.root, source=args.source, ranks=args.rank)
        windows = load_steps_file(args.steps_file) if args.steps_file else ()
        result = read_collective_readiness(
            args.root, windows=[(item.start_ns, item.end_ns) for item in windows],
            resolved_sources=bundle.ranks, source=args.source, rank_map=_read_rank_map(args.rank_map),
            timeout_s=args.timeout_s, max_rows=args.max_rows,
        )["communication"]
        if args.output:
            write_json_report(result, args.output)
            digest = sha256_file_with_size(Path(args.output))[0]
            emit_raw_json({"output": args.output, "status": result["status"], "sha256": digest})
        else:
            emit_raw_json(result)
    except TimeoutError:
        raise
    except (ProfilerError, OSError, ValueError) as exc:
        print(f"mindie profiler comm: {exc}", file=sys.stderr)
        return int(ExitCode.USAGE_ERROR)
    return int(ExitCode.OK) if result["status"] != "unavailable" else int(ExitCode.DOMAIN_GATE_3)


if __name__ == "__main__":
    raise SystemExit(main())
