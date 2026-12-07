# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone device benchmark suite: ABI, SKU, subgraph and PR overlay A/B.

[Role]
  Dispatch the four ``bench`` subcommands.  ``abi`` admits one die and inspects
  the installed operator surface, ``sku`` runs the five S0 domains, ``subgraph``
  replays exported S0/S1 plans, and ``pr-ab`` runs an ephemeral PR overlay
  A/B on a serving checkout.  The package is importable and runnable inside an
  A2/A3 container with no ``mindie-sim`` installation.

[Invariants]
  * Importing ``mindie_profiler.bench`` imports neither ``torch``, ``torch_npu``
    nor ``mindie_sim``; each subcommand imports its own runtime lazily.
  * A missing runtime is an explicit ``torch_npu_unavailable`` status with a
    non-zero exit code, never a silent fallback to modeled numbers.
  * Every subcommand accepts an explicit output path and writes atomically.

[Timeouts & Locks]
  Delegated to each subcommand; the package layer starts no thread and takes no
  lock.

[Side-Effect Policy]
  Delegated to each subcommand.  This module only parses ``argv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from mindie_agent.core.cli_kit import AgentArgumentParser, emit_raw_json
from mindie_agent.core.io import atomic_write_text

from .l0_presets import BENCH_SUITES
from .operators_common import (
    UNMODELED_HINT_SCHEMA,
    BenchUnmodeledOperatorError,
    UnmodeledCapabilityError,
)

BENCH_SCHEMA = "mindie-bench/1"
SUBCOMMANDS = ("abi", "run-plan", "sku", "suite", "subgraph")
SUBCOMMAND_SUMMARIES = {
    "abi": "bind LOCAL_RANK, verify the physical die, inspect operator ABIs, or --export-builders",
    "run-plan": "execute a mindie-bench-plan/2 or /1 incrementally inside a campaign store",
    "sku": "run minimal L0 SKU microbench presets via campaign_runner (thin alias)",
    "suite": "run real-silicon A3/A5 operator or P15 launch-floor profiled microbench suites",
    "subgraph": "replay exported S0 local chains or S1 joined subgraphs",
}

_DISPATCH = {
    "abi": (".abi", "main"),
    "run-plan": (".campaign_runner", "main"),
    "sku": (".campaign_runner", "main_sku"),
    "subgraph": (".campaign_runner", "main_subgraph"),
}


def _suite_parser() -> argparse.ArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie profiler bench",
        description=(
            "Run real-silicon A3/A5 operator and P15 launch-floor microbench suites "
            "with default-ON PipeUtilization profiling, hardware guards, and idle-die receipts."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--suite",
        required=True,
        help=(
            "turnkey microbench suite or comma-separated list of suites "
            f"(valid: {', '.join(BENCH_SUITES)})"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("eager", "aclgraph"),
        default="eager",
        help="execution mode for microbench cases (default: eager)",
    )
    parser.add_argument(
        "--aic-metrics",
        default="PipeUtilization",
        help="torch_npu AiCMetrics group to collect during profiling (default: PipeUtilization)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for kernel_details.csv, trace_view.json, capture_meta.json, and SHA256SUMS",
    )
    parser.add_argument(
        "--sku",
        default=None,
        help="declared Ascend SKU (auto-detected from torch_npu when omitted on live silicon)",
    )
    parser.add_argument(
        "--devices",
        "--allowed-phy-ids",
        dest="devices",
        default=None,
        help="comma-separated physical NPU die IDs (e.g. 1 or 1,2)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="warmup iterations executed outside torch_npu.profiler (default: 3)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="profiled iterations per case (default: 8)",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="optional cap on the number of suite cases executed",
    )
    parser.add_argument(
        "--require-idle-dies",
        action="store_true",
        help="verify npu-smi info reports no running processes on target dies before launch",
    )
    parser.add_argument(
        "--emit-release-receipt",
        action="store_true",
        help="write atomic npu_smi_release_receipt.json after exit confirming zero residual PIDs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="emit the sealed suite plan and hardware capability guards without importing torch_npu",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="optional path to write the JSON suite receipt atomically",
    )
    return parser


def _run_suite_cli(argv: Sequence[str]) -> int:
    from ..sources.events import ProfilerUsageError
    from .timing import run_profiled_bench_suite

    args = _suite_parser().parse_args(list(argv))
    if not args.dry_run and not args.output_dir:
        raise ProfilerUsageError("--suite requires --output-dir unless --dry-run is set")
    out_dir = Path(args.output_dir) if args.output_dir else Path(".")
    receipt = run_profiled_bench_suite(
        args.suite,
        output_dir=out_dir,
        mode=args.mode,
        aic_metrics=args.aic_metrics,
        sku=args.sku,
        devices=args.devices,
        require_idle_dies=bool(args.require_idle_dies),
        emit_release_receipt=bool(args.emit_release_receipt),
        warmup_iters=args.warmup,
        profiled_iters=args.iterations,
        max_cases=args.max_cases,
        dry_run=bool(args.dry_run),
    )
    if args.output:
        atomic_write_text(
            args.output,
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    else:
        emit_raw_json(receipt, indent=2)
    return 0 if receipt.get("status") in {"ok", "dry_run"} else 1


def usage() -> str:
    lines = [
        "usage: mindie profiler bench <command> [options]",
        f"   or: mindie profiler bench --suite {{{','.join(BENCH_SUITES)}}} --mode {{eager,aclgraph}} [options]",
        "",
        "commands:",
    ]
    for name in SUBCOMMANDS:
        lines.append(f"  {name:<10} {SUBCOMMAND_SUMMARIES[name]}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in {"-h", "--help"}:
        print(usage())
        return 0 if raw else 2
    if raw[0] in {"-V", "--version"}:
        from .. import __version__

        print(f"mindie-profiler bench {__version__}")
        return 0
    if raw[0] == "suite":
        return _run_suite_cli(raw[1:])
    if any(token == "--suite" or token.startswith("--suite=") for token in raw):
        return _run_suite_cli(raw)
    command = raw[0]
    if command not in SUBCOMMANDS:
        print(
            f"mindie_profiler bench: unknown command {command!r} "
            f"(choose from {', '.join(SUBCOMMANDS)}, or pass --suite)",
            file=sys.stderr,
        )
        return 2
    from importlib import import_module

    module_name, entry = _DISPATCH[command]
    module = import_module(module_name, __name__)
    return int(getattr(module, entry)(raw[1:]))


__all__ = [
    "BENCH_SCHEMA",
    "BENCH_SUITES",
    "BenchUnmodeledOperatorError",
    "SUBCOMMANDS",
    "SUBCOMMAND_SUMMARIES",
    "UNMODELED_HINT_SCHEMA",
    "UnmodeledCapabilityError",
    "_suite_parser",
    "main",
    "usage",
]


if __name__ == "__main__":
    raise SystemExit(main())
