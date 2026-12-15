# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI lifecycle runner handling ``--schema``, ``--json``, ``--out``, and diagnostics.

[Role] Execute parsed ``mindie sim`` commands with unified ``mindie.result/1``
  JSON envelopes, ``mindie-cli-schema/1`` schema emission, atomic ``--out``
  writes, and structured ``SimDiagnosticError`` guidance.
[Invariants] Strictly typed (zero ``Any``); heavy ``sim.*`` engine imports are
  deferred past ``--help`` / ``--schema`` / argparse so cold CLI help stays
  fast (<150ms); never swallows ``TimeoutError``; ``--stdout-only`` suppresses
  disk writes and spill files; ``SimDiagnosticError`` always exits 2.
[Timeouts & Locks] Pure local dispatch; no locks.
[Side-Effect Policy] Writes only to explicit ``--out`` path when requested and
  not ``--stdout-only``.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from .parser import SimCliArgs, build_parser, parse_cli_args

if TYPE_CHECKING:
    from mindie_agent.core.dfx_progress import ProgressTracker
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.json_wire import PlainJsonValue
    from mindie_agent.sim.spec import SimDiagnosticError

    from .commands import CliCommandOutput
    from .render import PlainJsonObject


class _PlacedRunner(Protocol):
    def __call__(self, argv: tuple[str, ...], host: str, *, force_local: bool, as_json: bool) -> int: ...


_ExecutePayload: TypeAlias = (
    "CliCommandOutput | Mapping[str, PlainJsonValue] | Mapping[str, JsonValue] | None"
)

_RenderFmt = Literal["text", "md", "json"]
_NO_SPILL_BYTES: int = 10 ** 9
_DEFAULT_SPILL_BYTES: int = 16_384


def _dfx_trace_enabled() -> bool:
    return (
        os.environ.get("MINDIE_DFX_TRACE") == "1"
        or os.environ.get("MINDIE_DFX_TRACE_PROTOCOL") == "1"
    )


def _scan_mode_flags(argv: Sequence[str]) -> tuple[bool, bool]:
    as_json = False
    as_schema = False
    for tok in argv:
        if tok == "--":
            break
        if tok == "--json":
            as_json = True
        elif tok == "--schema":
            as_schema = True
    return as_json, as_schema


def run(args: SimCliArgs) -> PlainJsonObject:
    """Execute one parsed ``SimCliArgs`` command and return its canonical JSON payload."""
    from mindie_agent.core.io import atomic_write_text

    from .commands import execute_command

    output = execute_command(args)
    if (
        args.out is not None
        and not args.stdout_only
        and not (args.command == "calibrate" and args.fit_captures)
    ):
        atomic_write_text(Path(args.out).expanduser(), output.rendered + "\n")
    return output.payload


def _emit_diagnostic(exc: SimDiagnosticError, *, as_json: bool, fmt: _RenderFmt) -> int:
    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result
    from mindie_agent.core.outcome import ExitCode
    from mindie_agent.core.result import InputRepairHint

    from .render import render_diagnostic_error

    if as_json:
        hint = InputRepairHint(
            field=exc.field_path,
            problem=exc.reason,
            expected=exc.suggested_fix or "Canonical SimulationSpec value.",
            suggestion=exc.suggested_fix,
        )
        err = InputPayloadError(
            str(exc),
            error_code="INVALID_ARGUMENTS",
            remediation=exc.suggested_fix,
            input_repair=(hint,),
        )
        return emit_error_result(err, as_json=True, read_only=True)
    rendered = render_diagnostic_error(exc, fmt=fmt)
    if fmt == "json":
        sys.stdout.write(rendered + "\n")
    else:
        sys.stderr.write(rendered + "\n")
    return int(ExitCode.USAGE_ERROR)


def _emit_cli_output(output: CliCommandOutput, *, args: SimCliArgs, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_tool_result
    from mindie_agent.core.io import atomic_write_text
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import ExitCode, OutcomeState, SubmissionState
    from mindie_agent.core.result import ToolResult

    if (
        args.out is not None
        and not args.stdout_only
        and not (args.command == "calibrate" and args.fit_captures)
    ):
        atomic_write_text(Path(args.out).expanduser(), output.rendered + "\n")
    if as_json:
        is_domain_fail = output.exit_code != 0 or output.domain_error_code is not None
        tool_res = ToolResult(
            outcome=OutcomeState.FAILED if is_domain_fail else OutcomeState.SUCCEEDED,
            op_id=generate_op_id(),
            submission=SubmissionState.NOT_SENT,
            payload=output.payload,
            is_error=is_domain_fail,
            exit_code=ExitCode(output.exit_code),
            error_code=output.domain_error_code,
            message=(
                f"Simulation {output.command} returned {output.domain_error_code}."
                if is_domain_fail
                else None
            ),
            reportable=False,
        )
        return emit_tool_result(
            tool_res,
            as_json=True,
            spill_threshold_bytes=_NO_SPILL_BYTES if args.stdout_only else _DEFAULT_SPILL_BYTES,
            read_only=args.stdout_only,
        )
    sys.stdout.write(output.rendered + "\n")
    return output.exit_code


def _extract_format_flag(argv: Sequence[str]) -> _RenderFmt:
    for idx, tok in enumerate(argv):
        if tok == "--":
            break
        if tok.startswith("--format="):
            val = tok.split("=", 1)[1].strip()
            if val == "md":
                return "md"
            if val == "json":
                return "json"
        elif tok == "--format" and idx + 1 < len(argv):
            val = argv[idx + 1].strip()
            if val == "md":
                return "md"
            if val == "json":
                return "json"
    return "text"


def _main(
    argv: Sequence[str] | None = None,
    *,
    preflight: Callable[[SimCliArgs], None] | None = None,
    run_placed: _PlacedRunner | None = None,
    execute: Callable[[SimCliArgs], _ExecutePayload] | None = None,
) -> int:
    """Main CLI lifecycle entry point with optional integration preflight/execute hooks."""
    del run_placed
    raw = list(sys.argv[1:] if argv is None else argv)
    as_json, as_schema = _scan_mode_flags(raw)
    fmt = _extract_format_flag(raw)

    if as_schema:
        from mindie_agent.core.cli_kit import (
            InputPayloadError,
            emit_error_result,
            resolve_subparser,
            write_parser_schema,
        )

        root_parser = build_parser()
        try:
            target = resolve_subparser(root_parser, raw, strict=True)
        except ValueError as exc:
            err = InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS")
            return emit_error_result(err, as_json=as_json, read_only=True)
        write_parser_schema(target)
        return 0

    if not raw:
        build_parser().print_help(sys.stdout)
        return 0

    try:
        parsed = parse_cli_args(raw)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2

    if not parsed.command:
        build_parser().print_help(sys.stdout)
        return 0

    trace_enabled = _dfx_trace_enabled()
    dfx_dir_raw = "" if parsed.stdout_only or "MINDIE_DFX_DIR" not in os.environ else os.environ["MINDIE_DFX_DIR"].strip()
    started = perf_counter() if trace_enabled else 0.0
    exit_code = 1
    try:
        with ExitStack() as stack:
            tracker: ProgressTracker | None = None
            if dfx_dir_raw:
                from mindie_agent.core.dfx_progress import ProgressTracker, progress_stderr

                tracker = stack.enter_context(
                    ProgressTracker(
                        "sim",
                        parsed.command,
                        dfx_dir=dfx_dir_raw,
                        emit_stderr=progress_stderr(),
                    )
                )
                tracker.stage(
                    "execute",
                    item=parsed.model or parsed.from_script or parsed.command,
                    items_total=1,
                )

            if preflight is not None:
                preflight(parsed)

            from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result
            from mindie_agent.core.outcome import ExitCode
            from mindie_agent.sim.agent.intervene import CounterfactualAdmissionError
            from mindie_agent.sim.ir.bindings import ModelingError
            from mindie_agent.sim.schema.json_wire import normalize_json, plain_json_value
            from mindie_agent.sim.spec import SimDiagnosticError

            from .commands import CliCommandOutput, execute_command
            from .inputs import CliUsageError
            from .render import format_json_document

            try:
                if execute is not None:
                    raw_payload = execute(parsed)
                    if isinstance(raw_payload, CliCommandOutput):
                        exit_code = _emit_cli_output(raw_payload, args=parsed, as_json=as_json)
                    elif isinstance(raw_payload, Mapping):
                        plain = plain_json_value(normalize_json(raw_payload))
                        out_obj: PlainJsonObject = plain if isinstance(plain, dict) else {}
                        rendered = format_json_document(out_obj)
                        exit_code = _emit_cli_output(
                            CliCommandOutput(command=parsed.command, payload=out_obj, rendered=rendered),
                            args=parsed,
                            as_json=as_json,
                        )
                    else:
                        output = execute_command(parsed)
                        exit_code = _emit_cli_output(output, args=parsed, as_json=as_json)
                else:
                    output = execute_command(parsed)
                    exit_code = _emit_cli_output(output, args=parsed, as_json=as_json)
            except SimDiagnosticError as exc:
                exit_code = _emit_diagnostic(exc, as_json=as_json, fmt=fmt)
            except (CliUsageError, CounterfactualAdmissionError, ModelingError, ValueError) as exc:
                err = InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS")
                if as_json:
                    exit_code = emit_error_result(err, as_json=True, read_only=True)
                else:
                    sys.stderr.write(f"mindie sim {parsed.command}: {exc}\n")
                    exit_code = int(ExitCode.USAGE_ERROR)

            if tracker is not None:
                if exit_code != 0:
                    tracker.fail(f"mindie sim {parsed.command} exited with status {exit_code}")
                else:
                    tracker.advance(item=parsed.model or parsed.from_script or parsed.command)
        return exit_code
    finally:
        if trace_enabled:
            from mindie_agent.core.cli_kit import emit_cli_completion_trace

            emit_cli_completion_trace(
                component="mindie_sim",
                command=parsed.command,
                exit_code=exit_code,
                elapsed_ms=(perf_counter() - started) * 1000.0,
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Public CLI entry point for ``python3 -m mindie_agent.sim``."""
    return _main(argv)


run_cli = main

__all__ = [
    "_main",
    "main",
    "run",
    "run_cli",
]
