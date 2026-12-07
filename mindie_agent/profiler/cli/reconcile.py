# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parse profiler reconciliation requests and dispatch through the bound bridge."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TextIO

from ..sources.errors import ProfilerUsageError

SimReconcileBridge = Callable[[argparse.Namespace], dict[str, object]]
_bridge: ContextVar[SimReconcileBridge | None] = ContextVar("sim_reconcile_bridge", default=None)


@contextmanager
def use_sim_reconcile_bridge(fn: SimReconcileBridge) -> Iterator[None]:
    """Bind the product reconciliation handler for this execution context."""
    token = _bridge.set(fn)
    try:
        yield
    finally:
        _bridge.reset(token)


def run_reconcile(args: argparse.Namespace) -> dict[str, object]:
    bridge = _bridge.get()
    if bridge is None:
        raise ProfilerUsageError("Use the product entry point: 'mindie profiler reconcile ...'.")
    return bridge(args)


def add_reconcile_replay_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dvfs-mode", choices=("auto", "piecewise", "scalar_callback"), default="auto",
        help="choose how to replay the expected step at the observed clock",
    )
    parser.add_argument("--no-scorecard", action="store_true", help="omit the 3D scorecard")


def build_reconcile_parser(
    *, stdout: TextIO | None = None, stderr: TextIO | None = None,
) -> argparse.ArgumentParser:
    from .main import _StreamArgumentParser

    parser = _StreamArgumentParser(
        prog="mindie profiler reconcile", description="Compare a canonical step with a scoped profiler capture.",
        allow_abbrev=False, out_stream=stdout, err_stream=stderr,
    )
    case_input = parser.add_mutually_exclusive_group(required=True)
    case_input.add_argument("case", nargs="?", help="JSON simulation case")
    case_input.add_argument("--case", dest="case_option", help="JSON simulation case")
    parser.add_argument("--kernel-csv", required=True, help="profiler kernel_details.csv")
    parser.add_argument("--capture", required=True, help="JSON capture boundary and accounting metadata")
    parser.add_argument("--trace", help="optional trace_view.json with event and region metadata")
    parser.add_argument("--phase", choices=("prefill", "decode", "denoise_step"), required=True)
    parser.add_argument("--scope", choices=("model", "body"), default="model")
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--sequences", type=int, default=1)
    parser.add_argument("--fit-capture", action="append", default=[], help="capture URI used for calibration")
    parser.add_argument("--output", "-o")
    add_reconcile_replay_arguments(parser)
    parser.add_argument("--json", action="store_true", help="emit a structured JSON result")
    return parser
