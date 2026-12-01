# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single authoritative CLI entrypoint routing console script and ``-m mindie_sim``.

[Role] Resolve canonical and legacy command routes through ``cli_parser``,
  dispatch through ``cli_commands`` / ``api`` / ``PredictionSpine``, and emit
  JSON output with consistent error handling and exit codes.
[Invariants] Both ``mindie-sim`` (console script) and ``python -m mindie_sim``
  execute the exact same ``_main`` argv route. ``TimeoutError`` is never
  swallowed by ``except OSError:``.
[Timeouts & Locks] Delegates bounded execution to command handlers; no locks.
[Side-Effect Policy] Writes only stdout/stderr or explicitly requested output
  paths.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence

from .parser import DELEGATED_COMMANDS, CliSyntaxError, build_parser, parse_placement, resolve_route
from .parser import PUBLIC_COMMANDS as PUBLIC_COMMANDS

__all__ = ["PUBLIC_COMMANDS", "_main", "main", "parser", "run"]


def parser() -> argparse.ArgumentParser:
    """Return the shared argument parser."""
    return build_parser(prog="mindie sim")


def run(args: argparse.Namespace) -> object:
    """Dispatch a parsed ``argparse.Namespace`` and return the report object."""
    from .commands import dispatch

    return dispatch(args)


def _delegate(command: str, rest: tuple[str, ...], *, prog: str) -> int | None:
    if command == "extensions":
        from .extensions import extensions_main
        return extensions_main(rest, prog=prog + " extensions")
    if command == "structure":
        from mindie_agent.sim.public.structure import main as structure_main
        return structure_main(list(rest))
    if command == "compare-cohorts":
        from mindie_agent.sim.cohort_accuracy import main as cohorts_main
        return cohorts_main(list(rest))
    if command == "scoreboard":
        from mindie_agent.sim.observations.scoreboard import main as scoreboard_main
        return scoreboard_main(list(rest), prog=f"{prog} obs scoreboard")
    if command == "subgraph-parity":
        from mindie_agent.sim.observations.subgraph_parity import main as subgraph_parity_main
        return subgraph_parity_main(list(rest), prog=f"{prog} obs subgraph-parity")
    if command == "bench-packets":
        from mindie_agent.sim.observations.bench_packets import main as bench_packets_main
        return bench_packets_main(list(rest), prog=f"{prog} obs bench-packets")
    if command == "reconcile-campaign":
        from mindie_agent.sim.observations.campaign_reconcile import reconcile_main
        return reconcile_main(list(rest), prog=f"{prog} obs reconcile-campaign")
    if command == "diff-campaigns":
        from mindie_agent.sim.observations.campaign_reconcile import diff_main
        return diff_main(list(rest), prog=f"{prog} obs diff-campaigns")
    if command == "matrix":
        from .matrix import matrix_main
        return matrix_main(list(rest), prog=f"{prog} matrix")
    return None


def _delegated_parser(command: str, *, prog: str) -> argparse.ArgumentParser:
    path = f"{prog} obs {command}" if command in {
        "scoreboard", "subgraph-parity", "bench-packets", "reconcile-campaign", "diff-campaigns",
    } else f"{prog} {command}"
    if command == "matrix":
        from .matrix import build_matrix_parser

        return build_matrix_parser(prog=path)
    if command == "subgraph-parity":
        from mindie_agent.sim.observations.subgraph_parity import _build_parity_arg_parser

        return _build_parity_arg_parser(path)
    if command in {"extensions", "profile"}:
        from .extensions import _extensions_parser, _profile_parser

        factory = _extensions_parser if command == "extensions" else _profile_parser
        return factory(path)
    from .delegated_schema import INLINE_LEAF_PARSERS

    return INLINE_LEAF_PARSERS[command](path)


def _print_markdown(text: str) -> None:
    try:
        print(text, end="")
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), end="")


def _main(
    argv: Sequence[str], /, *, prog: str = "mindie sim",
    preflight: Callable[[argparse.Namespace], None] | None = None,
    run_placed: Callable[..., int] | None = None,
    execute: Callable[[argparse.Namespace], object] = run,
) -> int:
    raw = list(argv)
    head = raw[:raw.index("--")] if "--" in raw else raw
    tail = raw[len(head):]
    as_json = "--json" in head
    schema = "--schema" in head
    raw = [token for token in head if token not in {"--json", "--schema"}] + tail
    if not raw or raw[0] in {"-h", "--help"}:
        root = build_parser(prog=prog)
        if schema:
            return _print_schema(root)
        root.print_help()
        return 0
    route, rest = resolve_route(raw, describe=schema)
    try:
        placement = None
        if run_placed is not None and route.command not in DELEGATED_COMMANDS and not route.command.startswith("onboard-"):
            placement, rest = parse_placement(rest)
        args = _parse_route(route.command, rest, prog=prog, as_json=as_json, schema=schema)
    except CliSyntaxError as exc:
        from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result

        return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"), as_json=as_json)
    if isinstance(args, int):
        return args
    if preflight is not None:
        preflight(args)
    if run_placed is not None and placement is not None and (
        placement.target != "auto" or args.command in {"sweep", "optimize"}
    ):
        return run_placed(
            (args.command, *rest), placement.target,
            force_local=placement.force_local, as_json=as_json,
        )
    from .commands import CliUsageError, emit

    try:
        result = execute(args)
        md_text = result.pop("_stdout_markdown", None) if isinstance(result, dict) else None
        out_path = vars(args).get("output")
        if md_text is not None and not as_json:
            if out_path:
                emit(result, out_path)
            _print_markdown(str(md_text))
        else:
            emit(result, out_path)
        if (
            args.command in {"study", "compare-calls"}
            and isinstance(result, dict)
            and result.get("status") != "completed"
        ):
            return 2
        if (
            args.command in {"build-accel", "onboard-sku", "onboard-operator"}
            and isinstance(result, dict)
            and result.get("ok") is False
        ):
            return 2
    except TimeoutError:
        raise
    except (CliUsageError, TypeError, ValueError, OverflowError, OSError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 2
    return 0


def _print_schema(parser: argparse.ArgumentParser) -> int:
    from mindie_agent.core.cli_kit import build_parser_schema

    print(json.dumps(build_parser_schema(parser), ensure_ascii=False))
    return 0


def _parse_route(
    command: str, rest: tuple[str, ...], *, prog: str, as_json: bool, schema: bool,
) -> argparse.Namespace | int:
    try:
        if command in DELEGATED_COMMANDS and not schema:
            if not as_json:
                return _delegate(command, rest, prog=prog) or 0
            from contextlib import redirect_stderr
            from io import StringIO

            errors = StringIO()
            try:
                with redirect_stderr(errors):
                    return _delegate(command, rest, prog=prog) or 0
            except SystemExit as exc:
                if exc.code == 0:
                    return 0
                raise CliSyntaxError(errors.getvalue().strip().rsplit("error:", 1)[-1].strip()) from exc
        if schema:
            from mindie_agent.core.cli_kit import resolve_subparser

            if command in DELEGATED_COMMANDS:
                return _print_schema(resolve_subparser(_delegated_parser(command, prog=prog), rest))
            return _print_schema(resolve_subparser(build_parser(prog=prog), (command, *rest)))
        return build_parser(prog=prog).parse_args([command, *rest])
    except CliSyntaxError as exc:
        from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result

        return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"), as_json=as_json)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI process entrypoint for ``mindie-sim`` and ``python -m mindie_sim``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    return _main(raw, prog="mindie sim")


if __name__ == "__main__":
    raise SystemExit(main())
