# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI subparser & execution wrapper for `mindie kernel jit` bounded in-process hot-swap sessions."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mindie_agent.cli.kernel_requests import ResolvedJitRequest


def add_jit_subparser(commands: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Attach the `mindie kernel jit` subcommand to the `mindie kernel` subparser group."""
    jit = commands.add_parser(
        "jit",
        help="Run a bounded single-worker in-process A/B/A JIT hot-swap session or probe launcher capabilities",
    )
    jit.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="Path to mindie.jit-session-plan/1 JSON file defining candidates and swap sequence",
    )
    jit.add_argument(
        "--probe-capabilities",
        action="store_true",
        help="Read-only target SDK capability probe (capture_get_info, destroy_register_callback, hot-swap readiness)",
    )
    jit.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write the mindie.jit-session-report/1 JSON report atomically",
    )
    jit.add_argument(
        "--launcher-so",
        type=Path,
        default=None,
        help="Optional precompiled libmindie_acl_elf*.so shared library path",
    )
    jit.add_argument(
        "--benchmark-samples",
        type=int,
        default=None,
        help="Repeat bounded warm/new-tile swap iterations N times for p50/p95 10s/15s latency summaries",
    )
    jit.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate plan symbols, non-collision, and dual-residency HBM peaks offline without loading on NPU",
    )
    jit.add_argument(
        "--no-graph-capture",
        action="store_true",
        help="Run eager-only shadow validation and step execution without ACLGraph capture",
    )
    jit.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Override bounded session wall-clock limit in seconds (must satisfy 0 < timeout <= 600)",
    )
    return jit


def execute_jit_command(req: ResolvedJitRequest) -> tuple[bool, Mapping[str, object]]:
    """Execute validated `mindie kernel jit` request via the lazy integrations bridge."""
    from mindie_agent.integrations.kernel_bridge import run_jit_cli

    return run_jit_cli(
        mode=req.mode,
        plan_path=req.plan,
        out_path=req.out,
        launcher_so=req.launcher_so,
        benchmark_samples=req.benchmark_samples,
        capture_graph=not req.no_graph_capture,
        timeout_s=req.timeout_s,
    )


__all__ = (
    "add_jit_subparser",
    "execute_jit_command",
)
