# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI for offline captured-kernel inventory.

[Role] Load an explicit source manifest and invoke the streaming inventory.
[Invariants] Errors remain nonzero; existing captures are never modified.
[Timeouts & Locks] Per-source budget is passed to the importer; no device work.
[Side-Effect Policy] Writes only --output-dir; reads only declared inputs.
"""
from __future__ import annotations

from pathlib import Path

from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    InputPayloadError,
    emit_raw_json,
    load_json_input_file,
)
from mindie_agent.core.outcome import ExitCode

from ..sources.events import ProfilerUsageError
from .main import add_analysis_target


def _parser():
    parser = AgentArgumentParser(
        prog="mindie profiler kernels",
        description="Stream-extract a deduplicated kernel and tensor-shape catalogue from existing captures.",
    )
    add_analysis_target(parser)
    parser.add_argument("--manifest", default=None, help="read-only source manifest JSON (<= 1 MiB)")
    parser.add_argument("--root", "--remote-root", dest="root", action="append", default=[], metavar="DIR",
                        help="capture root (repeatable); synthesizes an in-memory manifest")
    parser.add_argument("--output-dir", required=True, help="destination directory for kernels.sqlite and variants.jsonl")
    parser.add_argument("--source-timeout-s", type=float, default=300, help="per-source scan deadline in seconds (default: 300)")
    return parser


def main(argv=None):
    from ..abi.kernel_inventory import build_inventory

    args = _parser().parse_args(argv)
    if args.target != "local":
        raise ProfilerUsageError("Use mindie-agent profiler kernels to route to a data host")
    if args.manifest and args.root:
        raise ProfilerUsageError("--manifest and --root are mutually exclusive")
    if not args.manifest and not args.root:
        raise ProfilerUsageError("kernels requires --manifest or at least one --root")
    if args.root:
        manifest = {"roots": [str(Path(root).expanduser().resolve()) for root in args.root]}
    else:
        try:
            manifest = load_json_input_file(Path(args.manifest).absolute(), max_bytes=1024 * 1024)
        except InputPayloadError as exc:
            if exc.error_code == "INPUT_TOO_LARGE":
                raise ProfilerUsageError("kernel manifest exceeds 1 MiB") from exc
            if exc.error_code == "INVALID_JSON":
                raise ProfilerUsageError(f"invalid kernel manifest: {exc}") from exc
            if isinstance(exc.__cause__, (OSError, UnicodeError)):
                raise exc.__cause__ from None
            raise
    summary = build_inventory(manifest, args.output_dir, timeout_s=args.source_timeout_s)
    emit_raw_json(dict(sorted(summary.items())))
    return int(ExitCode.USAGE_ERROR if summary["failures"] else ExitCode.OK)
