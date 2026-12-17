# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet permanent CLI package for ``mindie sim`` (zero legacy shells).

[Role] Expose the canonical 9-subcommand CLI (``explain``, ``predict``,
  ``compare``, ``reconcile``, ``sweep``, ``catalog``, ``calibrate``, ``ceiling``, ``formula-score``) and its
  typed parser/runner entry points for ``mindie_agent.sim.__main__``,
  ``mindie_agent.cli.main``, and ``mindie_agent.integrations.sim_adapter``.
[Invariants] Strictly L7 surface; zero imports of deleted ``compose/``,
  ``public/``, ``stacks/``, or ``schema/{case,scenario,stack}``; heavy command
  handlers load lazily so ``--help`` and ``--schema`` stay fast (<150ms cold).
[Timeouts & Locks] Pure package exports; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from .parser import SIM_SUBCOMMANDS, SimCliArgs, build_parser, parse_cli_args, parser
from .runner import _main, main, run, run_cli


def _load_export(name: str) -> object:
    match name:
        case "CliCommandOutput":
            from .commands import CliCommandOutput

            return CliCommandOutput
        case "execute_command":
            from .commands import execute_command

            return execute_command
        case "run_calibrate":
            from .commands import run_calibrate

            return run_calibrate
        case "run_catalog":
            from .commands import run_catalog

            return run_catalog
        case "run_ceiling":
            from .commands import run_ceiling

            return run_ceiling
        case "run_formula_score":
            from .commands import run_formula_score

            return run_formula_score
        case "run_compare":
            from .commands import run_compare

            return run_compare
        case "run_explain":
            from .commands import run_explain

            return run_explain
        case "run_predict":
            from .commands import run_predict

            return run_predict
        case "run_reconcile":
            from .commands import run_reconcile

            return run_reconcile
        case "run_sweep":
            from .commands import run_sweep

            return run_sweep
        case "CliUsageError":
            from .inputs import CliUsageError

            return CliUsageError
        case "load_cli_json":
            from .inputs import load_cli_json

            return load_cli_json
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__getattr__ = _load_export


__all__ = [
    "SIM_SUBCOMMANDS",
    "CliCommandOutput",
    "CliUsageError",
    "SimCliArgs",
    "_main",
    "build_parser",
    "execute_command",
    "load_cli_json",
    "main",
    "parse_cli_args",
    "parser",
    "run",
    "run_calibrate",
    "run_catalog",
    "run_ceiling",
    "run_formula_score",
    "run_cli",
    "run_compare",
    "run_explain",
    "run_predict",
    "run_reconcile",
    "run_sweep",
]
