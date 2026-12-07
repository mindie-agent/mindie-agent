# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Trace the simulator module entrypoint and delegate CLI routing to ``.cli``."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from functools import partial

from mindie_agent.core.dfx_progress import ProgressTracker

from . import dfx_trace
from .cli import _main, parser, run
from .cli.commands import (
    MAX_CLI_JSON_BYTES,
    CliUsageError,
    dispatch,
    emit,
    load_cli_json,
    read_json,
)
from .cli.parser import resolve_route

__all__ = [
    "CliUsageError",
    "MAX_CLI_JSON_BYTES",
    "emit",
    "load_cli_json",
    "main",
    "parser",
    "read_json",
    "run",
]


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the shared CLI with process-level tracing."""
    raw = list(sys.argv[1:] if argv is None else argv)
    head = raw[:raw.index("--")] if "--" in raw else raw
    route, _ = resolve_route([token for token in head if token not in {"--json", "--schema"}])
    tracker: ProgressTracker | None = None

    def capture_tracker(progress: ProgressTracker) -> None:
        nonlocal tracker
        tracker = progress

    execute = partial(dispatch, on_tracker=capture_tracker)
    with dfx_trace.dfx_cli_scope(command=route.command) as trace:
        try:
            trace["exit_code"] = _main(raw, execute=execute)
            return trace["exit_code"]
        finally:
            if tracker is not None:
                dfx_trace.get_state()["phase_timings_ms"].update(tracker.stage_timings_ms())


if __name__ == "__main__":
    raise SystemExit(main())
