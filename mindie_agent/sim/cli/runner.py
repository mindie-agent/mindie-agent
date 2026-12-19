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

from .parser import OutputFormat, SimCliArgs, SimCommand, build_parser, parse_cli_args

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
_ACCEL_COMPUTE_COMMANDS: frozenset[str] = frozenset({
    "explain",
    "predict",
    "compare",
    "reconcile",
    "sweep",
    "ceiling",
})


def _ensure_c11_accel_ready(command: str) -> None:
    """Auto-build and cache C11 ``_engine_accel`` once before heavy compute commands."""
    if command not in _ACCEL_COMPUTE_COMMANDS:
        return
    from mindie_agent.core.observability import record_degraded
    from mindie_agent.sim.prediction.runtime import accel_build, accel_sync

    if not accel_sync.auto_build_allowed() or accel_sync.resolve_mode() == "python":
        return
    try:
        status = accel_build.build_accel(check_only=True)
        lib_ready = "library_ready" in status and bool(status["library_ready"])
        tool_ready = "toolchain_ready" in status and bool(status["toolchain_ready"])
        if not lib_ready and tool_ready:
            built = accel_build.build_accel()
            if not ("ok" in built and bool(built["ok"])):
                reason = (
                    str(built["reason"])
                    if "reason" in built and built["reason"]
                    else str(built["detail"])
                    if "detail" in built and built["detail"]
                    else "unknown"
                )
                record_degraded("sim_c11_auto_build_failed", reason)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        record_degraded("sim_c11_auto_build_failed", str(exc))


def _capability_gap_remediation(exc: BaseException) -> str:
    detail = str(exc)
    if any(tok in detail for tok in ("executable_abi_unavailable", "rejected_dtype", "unmodeled")):
        return (
            "1) Verify whether the target serving stack / CANN release supports this operator+dtype ABI on hardware. "
            "2) If supported (or after implementing the kernel), add and certify it in sim via the onboarding SDK "
            "`mindie_agent.sim.onboarding` (`scaffold_operator`, `validate_operator_contract`, "
            "`generate_operator_cliff_plan`, `bench_and_score_operator`, `certify_operator`, `run_operator_onboarding`; "
            "see `mindie-agent guide show model`). "
            "3) For interim exploratory modeling on currently cataloged ABIs, check `mindie sim catalog` "
            "or pass `--admission-tier structural_probe`."
        )
    return (
        "Check supported hardware/quant/ABI combinations via `mindie sim catalog`, pass "
        "`--admission-tier structural_probe` for exploratory runs, or onboard a missing operator/SKU "
        "via `mindie_agent.sim.onboarding` (`run_operator_onboarding` / `run_sku_onboarding`; "
        "see `mindie-agent guide show model`)."
    )


def _dfx_trace_enabled() -> bool:
    return (
        ("MINDIE_DFX_TRACE" in os.environ and os.environ["MINDIE_DFX_TRACE"] == "1")
        or ("MINDIE_DFX_TRACE_PROTOCOL" in os.environ and os.environ["MINDIE_DFX_TRACE_PROTOCOL"] == "1")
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


def _partial_grid(args: SimCliArgs, output: CliCommandOutput) -> bool:
    from mindie_agent.core.outcome import ExitCode

    return args.command in (SimCommand.SWEEP, SimCommand.CEILING) and output.exit_code == ExitCode.DOMAIN_GATE_3


def _publish_output(args: SimCliArgs, output: CliCommandOutput) -> None:
    from mindie_agent.core.io import atomic_write_text

    from .render import format_json_document

    if args.out is None or args.stdout_only or (args.command == SimCommand.CALIBRATE and args.fit_captures):
        return
    path = Path(args.out).expanduser()
    artifact = output.rendered
    if (args.command == SimCommand.SWEEP or _partial_grid(args, output)) and path.suffix[1:].casefold() == OutputFormat.JSON:
        artifact = format_json_document(output.payload)
    atomic_write_text(path, artifact + "\n")


def run(args: SimCliArgs) -> PlainJsonObject:
    """Execute one parsed ``SimCliArgs`` command and return its canonical JSON payload."""
    from .commands import execute_command

    output = execute_command(args)
    _publish_output(args, output)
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
    if fmt == OutputFormat.JSON.value:
        sys.stdout.write(rendered + "\n")
    else:
        sys.stderr.write(rendered + "\n")
    return int(ExitCode.USAGE_ERROR)


def _emit_cli_output(output: CliCommandOutput, *, args: SimCliArgs, as_json: bool) -> int:
    from mindie_agent.core.cli_kit import emit_tool_result
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.outcome import ExitCode, OutcomeState, SubmissionState
    from mindie_agent.core.result import ToolResult

    _publish_output(args, output)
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
            spill_threshold_bytes=_NO_SPILL_BYTES if args.stdout_only or _partial_grid(args, output) else _DEFAULT_SPILL_BYTES,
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
            if val == OutputFormat.MARKDOWN:
                return "md"
            if val == OutputFormat.JSON:
                return "json"
        elif tok == "--format" and idx + 1 < len(argv):
            val = argv[idx + 1].strip()
            if val == OutputFormat.MARKDOWN:
                return "md"
            if val == OutputFormat.JSON:
                return "json"
    return "text"


def _main(
    argv: Sequence[str] | None = None,
    *,
    standalone: bool = False,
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
        import argparse

        from mindie_agent.core.cli_kit import (
            InputPayloadError,
            emit_error_result,
            resolve_subparser,
            write_parser_schema,
        )

        root_parser = build_parser()
        try:
            target = resolve_subparser(root_parser, raw, strict=True)
        except (argparse.ArgumentError, ValueError) as exc:
            err = InputPayloadError(
                str(exc),
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie sim --help' to list valid subcommands.",
            )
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

    parsed.as_json = as_json
    trace_enabled = _dfx_trace_enabled()
    dfx_dir_raw = "" if parsed.stdout_only or "MINDIE_DFX_DIR" not in os.environ else os.environ["MINDIE_DFX_DIR"].strip()
    started = perf_counter() if trace_enabled else 0.0
    exit_code = 1
    try:
        with ExitStack() as stack:
            if standalone and parsed.command in _ACCEL_COMPUTE_COMMANDS:
                # Only a standalone CLI process owns its collector. An embedded
                # CLI or library call must leave process-wide thresholds alone.
                import gc

                from mindie_agent.sim.sweep.mapreduce import _WORKER_GC_THRESHOLDS

                previous = gc.get_threshold()
                if previous[0] and gc.isenabled():
                    stack.callback(gc.set_threshold, *previous)
                    gc.set_threshold(*_WORKER_GC_THRESHOLDS)

            tracker: ProgressTracker | None = None
            if dfx_dir_raw and parsed.command != SimCommand.SWEEP:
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

            _ensure_c11_accel_ready(parsed.command)

            from mindie_agent.core.cli_kit import emit_error_result
            from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError
            from mindie_agent.sim.agent.intervene import CounterfactualAdmissionError
            from mindie_agent.sim.ir.bindings import ModelingError
            from mindie_agent.sim.schema.common import CapabilityGap
            from mindie_agent.sim.schema.json_wire import normalize_json_object, plain_json_object
            from mindie_agent.sim.spec import SimDiagnosticError

            from .commands import CliCommandOutput, execute_command
            from .inputs import CliUsageError
            from .render import format_json_document

            try:
                if execute is not None:
                    raw_payload = execute(parsed)
                    if isinstance(raw_payload, CliCommandOutput):
                        exit_code = _emit_cli_output(raw_payload, args=parsed, as_json=as_json)
                    elif raw_payload is not None:
                        out_obj = plain_json_object(normalize_json_object(raw_payload))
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
            except CapabilityGap as exc:
                remediation = _capability_gap_remediation(exc)
                gap_err = MindieCoreError(
                    str(exc),
                    error_code="SIM_CAPABILITY_GAP",
                    remediation=remediation,
                    reportable=False,
                    exit_code=ExitCode.USAGE_ERROR,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
                if as_json:
                    exit_code = emit_error_result(gap_err, as_json=True, read_only=True)
                else:
                    sys.stderr.write(f"mindie sim {parsed.command}: {exc}\nremediation: {remediation}\n")
                    exit_code = int(ExitCode.USAGE_ERROR)
            except ModelingError as exc:
                model_err = MindieCoreError(
                    str(exc),
                    error_code="SIM_MODELING_ERROR",
                    remediation=(
                        f"Inspect the model, hardware SKU, quantization, and flags; "
                        f"run 'mindie sim {parsed.command} --help' or 'mindie sim catalog'."
                    ),
                    reportable=False,
                    exit_code=ExitCode.USAGE_ERROR,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
                if as_json:
                    exit_code = emit_error_result(model_err, as_json=True, read_only=True)
                else:
                    sys.stderr.write(f"mindie sim {parsed.command}: {exc}\n")
                    exit_code = int(ExitCode.USAGE_ERROR)
            except (CliUsageError, CounterfactualAdmissionError, ValueError) as exc:
                usage_err = MindieCoreError(
                    str(exc),
                    error_code="INVALID_ARGUMENTS",
                    remediation=f"Check CLI arguments and run 'mindie sim {parsed.command} --help'.",
                    reportable=False,
                    exit_code=ExitCode.USAGE_ERROR,
                    effect_state=EffectState.NOT_APPLIED,
                    retryable=False,
                )
                if as_json:
                    exit_code = emit_error_result(usage_err, as_json=True, read_only=True)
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
