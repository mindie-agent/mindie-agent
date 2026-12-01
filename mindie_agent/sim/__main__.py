# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Module entrypoint delegating verbatim to ``mindie_sim.cli``.

[Role] Ensure ``python -I -X utf8 -m mindie_sim`` executes the exact same
  argument route, emitter and exit codes as the ``mindie-sim`` console script.
[Invariants] Zero duplicate parser, dispatch or I/O code resides here; re-exports
  the live callables from ``mindie_sim.cli`` and ``mindie_sim.cli.commands``.
[Timeouts & Locks] Pure module re-export; no I/O or locks on import.
[Side-Effect Policy] Zero side effects on import; executes CLI only when run
  as ``__main__``.
"""
from __future__ import annotations

from .cli import main, parser, run
from .cli.commands import (
    CliUsageError,
    MAX_CLI_JSON_BYTES,
    emit,
    load_cli_json,
    read_json,
)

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

if __name__ == "__main__":
    raise SystemExit(main())
