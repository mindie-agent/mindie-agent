# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single authoritative CLI entrypoint for ``mindie sim``.

[Role] Resolve canonical and legacy command routes through ``cli_parser``,
  dispatch through ``cli_commands`` / ``api`` / ``PredictionSpine``, and emit
  JSON output with consistent error handling and exit codes.
[Invariants] Both ``mindie sim`` and ``python -m mindie_agent sim``
  execute the exact same ``_main`` argv route. ``TimeoutError`` is never
  swallowed by ``except OSError:``.
[Timeouts & Locks] Delegates bounded execution to command handlers; no locks.
[Side-Effect Policy] Writes only stdout/stderr or explicitly requested output
  paths.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import Protocol, TypeGuard, runtime_checkable

from mindie_agent.core.cli_kit import SPILL_THRESHOLD_BYTES, emit_cli_completion_trace
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import ExitCode, normalize_exit_code
from mindie_agent.core.redact import redact_json_value, redact_text_local
from mindie_agent.core.task_target import resolve_task_target, task_target
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)

from .delegated_schema import _domain_outcome, _emit_exception, _emit_payload, _is_simulation_stop
from .options import (
    CliSyntaxError,
    CliUsageError,
    disable_output_paths,
    execution_environment,
    explicit_budget,
    validate_mtp_arguments,
    validate_output_paths,
)
from .parser import DELEGATED_COMMANDS, build_parser, parse_placement, resolve_route
from .parser import PUBLIC_COMMANDS as PUBLIC_COMMANDS
from .sku import SKU_COMMANDS, run_sku_command

__all__ = ["PUBLIC_COMMANDS", "_main", "main", "parser", "run"]

# These routes own their own local file, onboarding, or delegated CLI protocol.
# They cannot return a placement receipt through the Sim worker transport.
_CHECKOUT_COMMANDS = (DELEGATED_COMMANDS - {"extensions"}) | {
    "matrix", "headroom", "onboard", "onboard-sku", "onboard-operator", "probe-soc",
    "diff-campaigns", "profiler-rows",
}
# doctor and remote-guide probe the selected worker and can compile its C11 accelerator.
_INFORMATION_COMMANDS = {"catalog", "quickstart", "extensions"}


def parser() -> argparse.ArgumentParser:
    """Return the shared argument parser."""
    return build_parser(prog="mindie sim")


def run(args: argparse.Namespace) -> object:
    """Dispatch a parsed ``argparse.Namespace`` and return the report object."""
    command: str = args.command
    if command in SKU_COMMANDS:
        return run_sku_command(args)

    from .commands import dispatch

    return dispatch(args)


def _delegate(command: str, rest: tuple[str, ...], *, prog: str) -> int | None:
    if command == "extensions":
        from .extensions import extensions_main
        return extensions_main(rest, prog=prog + " extensions")
    if command == "structure":
        from mindie_agent.sim.public.structure import main as structure_main
        entrypoint: Callable[[list[str]], int] = structure_main
        return entrypoint(list(rest))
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
    return None


def _delegated_parser(command: str, *, prog: str) -> argparse.ArgumentParser:
    path = f"{prog} obs {command}" if command in {
        "scoreboard", "subgraph-parity", "bench-packets", "diff-campaigns",
    } else f"{prog} {command}"
    if command == "subgraph-parity":
        from mindie_agent.sim.observations.subgraph_parity import _build_parity_arg_parser

        return _build_parity_arg_parser(path)
    if command == "extensions":
        from .extensions import _extensions_parser

        return _extensions_parser(path)
    from .delegated_schema import INLINE_LEAF_PARSERS

    return INLINE_LEAF_PARSERS[command](path)


def _print_markdown(text: str) -> None:
    try:
        print(text, end="")
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), end="")


class _PlacedRunner(Protocol):
    def __call__(self, argv: tuple[str, ...], target: str, /, *, force_local: bool, as_json: bool) -> int: ...


class _PlacementArguments(Protocol):
    force_local: bool
    target: str | None


class _RouteArguments(Protocol):
    command: str
    deployment: str | None
    placement_target: str | None
    budget_s: float | None
    from_script: str | Path | None
    output: str | Path | None


@runtime_checkable
class _StructuredFailure(Protocol):
    @property
    def payload(self) -> object: ...


def _is_result_mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


def _main(
    argv: Sequence[str], /, *, prog: str = "mindie sim",
    preflight: Callable[[argparse.Namespace], None] | None = None,
    run_placed: _PlacedRunner | None = None,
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
    stdout_only = "--stdout-only" in head
    as_json = as_json or stdout_only
    # The module entrypoint owns its child trace. The product route supplies preflight.
    trace = preflight is not None and not schema and not any(flag in head for flag in ("-h", "--help")) and (
        os.environ.get("MINDIE_DFX_TRACE") == "1" or os.environ.get("MINDIE_DFX_TRACE_PROTOCOL") == "1"
    )
    started = perf_counter() if trace else 0.0
    code = _run_command(raw, prog=prog, as_json=as_json, schema=schema, stdout_only=stdout_only,
                        preflight=preflight, run_placed=run_placed, execute=execute)
    if trace:
        route, _ = resolve_route(raw)
        emit_cli_completion_trace(component="mindie_sim", command=route.command, exit_code=code,
                                  elapsed_ms=(perf_counter() - started) * 1000)
    return code


def _run_command(
    raw: list[str], *, prog: str, as_json: bool, schema: bool, stdout_only: bool,
    preflight: Callable[[argparse.Namespace], None] | None, run_placed: _PlacedRunner | None,
    execute: Callable[[argparse.Namespace], object],
) -> int:
    head = raw[:raw.index("--")] if "--" in raw else raw
    try:
        with execution_environment(stdout_only=stdout_only, quiet="--quiet" in head):
            return _run_route(raw, prog=prog, as_json=as_json, schema=schema, stdout_only=stdout_only,
                              preflight=preflight, run_placed=run_placed, execute=execute)
    except KeyboardInterrupt as exc:
        return _emit_exception(exc, as_json=as_json, error_code="INTERRUPTED")
    except CliSyntaxError as exc:
        if not as_json and (schema or any(flag in head for flag in ("-h", "--help"))):
            return _emit_exception(exc, as_json=True, stdout=sys.stderr)
        return _emit_exception(exc, as_json=as_json)
    except Exception as exc:
        if _is_simulation_stop(exc):
            stopped = plain_json_object(wire_mapping(project_json(exc.payload), "simulation_stop_payload"))
            if as_json and stopped.get("status") == "local_compute_insufficient":
                print(f"{stopped['command']}: local compute insufficient. Use --target auto to offload.", file=sys.stderr)
            return _emit_payload(stopped, as_json=as_json, read_only=stdout_only)
        # The product integration raises with a structured domain result so its
        # placement adapter can forward the same worker receipt.
        match exc:
            case _StructuredFailure(payload=payload) if (
                _is_result_mapping(payload) and payload.get("domain_outcome") in {"infeasible", "partial"}
            ):
                return _emit_payload(payload, as_json=as_json, read_only=stdout_only)
        return _emit_exception(exc, as_json=as_json)


def _run_route(
    raw: list[str], *, prog: str, as_json: bool, schema: bool, stdout_only: bool,
    preflight: Callable[[argparse.Namespace], None] | None, run_placed: _PlacedRunner | None,
    execute: Callable[[argparse.Namespace], object],
) -> int:
    head = raw[:raw.index("--")] if "--" in raw else raw
    show_help = "-h" in head or "--help" in head
    route, rest = resolve_route(raw, describe=schema or show_help)
    command = route.command
    if not (schema or show_help) and command in _CHECKOUT_COMMANDS and (host := task_target()):
        raise CliUsageError(
            f"Sim {command} has no remote placement adapter. Run this command in the checkout on "
            f"{host} with MINDIE_TASK_TARGET cleared in that worker process."
        )
    if command in DELEGATED_COMMANDS:
        if schema or show_help:
            from mindie_agent.core.cli_kit import resolve_subparser

            leaf = resolve_subparser(_delegated_parser(command, prog=prog), rest)
            if schema:
                return _print_schema(leaf)
            leaf.print_help()
            return 0
        return _run_delegated(command, rest, prog=prog, as_json=as_json, stdout_only=stdout_only)

    placement_args, rest = parse_placement(command, rest)
    placement: _PlacementArguments = placement_args
    root = build_parser(prog=prog)
    if schema:
        from mindie_agent.core.cli_kit import resolve_subparser

        try:
            leaf = resolve_subparser(root, (command, *rest), strict=True)
        except argparse.ArgumentError as exc:
            raise CliSyntaxError(str(exc)) from exc
        return _print_schema(leaf)
    try:
        args = root.parse_args([command, *rest])
    except SystemExit as exc:
        return int(exc.code or 0)
    target = placement.target
    if command not in _INFORMATION_COMMANDS or target not in (None, "local"):
        target = resolve_task_target(target, force_local=placement.force_local)
    args.placement_target = "local" if placement.force_local else target
    options: _RouteArguments = args
    if command == "solve" and options.deployment is None:
        raise CliUsageError("solve requires --deployment")
    budget = explicit_budget(args) if "budget_s" in args else None
    if "emit_json" in args:
        args.emit_json = as_json
    if stdout_only:
        disable_output_paths(args)
    validate_mtp_arguments(args)
    validate_output_paths(args)
    if preflight is not None:
        preflight(args)
    if run_placed is not None and not placement.force_local and (
        target not in (None, "local") or (target is None and command == "optimize")
    ):
        if budget is not None and options.budget_s is None:
            rest = ("--budget-s", str(budget), *rest)
        argv = (command, *rest)
        target = target or "auto"
        if as_json:
            return _forward_placed_result(run_placed, argv, target)
        return run_placed(argv, target, force_local=False, as_json=False)
    if run_placed is None and options.placement_target not in (None, "local"):
        raise CliUsageError(
            "remote --target requires the mindie sim entrypoint. Run the same command through mindie sim "
            "or from the task host checkout with MINDIE_TASK_TARGET cleared there."
        )

    result = run(args) if stdout_only and "from_script" in args and options.from_script == "-" else execute(args)
    markdown = None
    if _is_result_mapping(result):
        record = dict(result)
        markdown = record.pop("_stdout_markdown", None)
        result = record
    output = options.output if "output" in args else None
    if output:
        from .commands import emit

        emit(plain_json_value(project_json(result)), output)
    if options.command in {"study", "compare-calls"} and _is_result_mapping(result) and result.get("status") != "completed":
        return _emit_payload(result, as_json=as_json, read_only=stdout_only, forced_exit=ExitCode.USAGE_ERROR)
    if markdown and not as_json and _domain_outcome(result) == "ok":
        _print_markdown(str(markdown))
        return 0
    emit_json = as_json or _domain_outcome(result) == "partial"
    return _emit_payload(result, as_json=emit_json, read_only=stdout_only, artifact_path=output)


def _forward_placed_result(run_placed: _PlacedRunner, argv: tuple[str, ...], target: str) -> int:
    output = StringIO()
    with redirect_stdout(output):
        status = run_placed(argv, target, force_local=False, as_json=True)
    try:
        receipt: PlainJsonValue = json.loads(output.getvalue())
    except json.JSONDecodeError:
        raise RuntimeError("Placed Sim execution returned an invalid result") from None
    if not isinstance(receipt, dict) or receipt.get("schema") != "mindie.result/1":
        raise RuntimeError("Placed Sim execution returned an invalid result schema")
    rendered_receipt = redact_json_value(receipt) if receipt.get("is_error") else receipt
    text = json.dumps(rendered_receipt, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(text.encode("utf-8")) + 1 > SPILL_THRESHOLD_BYTES:
        raise RuntimeError("Placed Sim result exceeds the inline JSON budget")
    print(text)
    return normalize_exit_code(status)


def _run_delegated(command: str, rest: tuple[str, ...], *, prog: str, as_json: bool, stdout_only: bool) -> int:
    if not as_json or any(flag in rest for flag in ("-h", "--help")):
        try:
            return _delegate(command, rest, prog=prog) or 0
        except SystemExit as exc:
            return int(exc.code or 0)
    output, errors = StringIO(), StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        try:
            status = _delegate(command, rest, prog=prog) or 0
        except SystemExit as exc:
            status = int(exc.code or 0)
            if status == ExitCode.USAGE_ERROR:
                raise CliSyntaxError(errors.getvalue().strip().rsplit("error:", 1)[-1].strip()) from None
    if detail := errors.getvalue():
        sys.stderr.write(redact_text_local(detail))
    rendered = output.getvalue()
    try:
        payload: PlainJsonValue = None
        if rendered:
            payload = json.loads(rendered)
    except json.JSONDecodeError:
        record_degraded("SIM_DELEGATE_TEXT_RESULT", command, component="sim.cli", fallback_used="wrapped_text")
        payload = {"text": rendered}
    return _emit_payload(payload, as_json=True, read_only=stdout_only,
                         forced_exit=ExitCode(normalize_exit_code(status)) if status else None)


def _print_schema(parser: argparse.ArgumentParser) -> int:
    from mindie_agent.core.cli_kit import build_parser_schema

    schema = build_parser_schema(parser)
    print(json.dumps(schema, ensure_ascii=False))
    return 0



def main(argv: Sequence[str] | None = None) -> int:
    """CLI process entrypoint for ``mindie sim`` and ``python -m mindie_agent sim``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    return _main(raw, prog="mindie sim")


if __name__ == "__main__":
    raise SystemExit(main())
