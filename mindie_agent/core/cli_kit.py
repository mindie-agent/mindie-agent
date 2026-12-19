# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strictly-lazy Tier-2 universal Agent-First CLI kit (`mindie.result/1`, `--schema`, `--input-file`, valid-JSON spill).

[Role] Unified L1 CLI argument parsing, dual-mode `--input-file` loader, compact `mindie.result/1`
emission, >16 KiB valid-JSON spill with triple-capped GC, and structured `InputRepairHint` errors.
[Invariants]
- Strictly lazy Tier-2 L1 module: NEVER imported by core/__init__.py, core/api.py, or cli/main.py.
- UG-01: NEVER imports `mindie_agent.core.api` barrel; imports direct leaf core modules only.
- `--json` emits strictly one valid UTF-8 JSON object to stdout (empty stderr on parse errors).
- >16 KiB spill ALWAYS produces valid JSON preserving domain summaries & DFX keys; OSError degrades
  honestly (receipt_unconfirmed=True, degraded=True) and NEVER slices JSON mid-payload.
- LockContentionError (LOCK_DEFERRED / exit 11) NEVER maps to outcome='unknown'.
- Always handles TimeoutError before OSError.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol, TextIO, TypeAlias, TypeVar, cast, overload

from mindie_agent.core.outcome import (
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
    normalize_exit_code,
)

if TYPE_CHECKING:
    from mindie_agent.core.result import InputRepairHint, SpillPointer, ToolResult

_JsonValue: TypeAlias = None | bool | int | float | str | list["_JsonValue"] | dict[str, "_JsonValue"]
_NamespaceT = TypeVar("_NamespaceT")
_PayloadT = TypeVar("_PayloadT")
_SummaryInput = TypeVar("_SummaryInput")


class _ReconfigureStream(Protocol):
    def __call__(self, *, encoding: str, errors: str) -> None: ...


class _ParserInitializer(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> None: ...


class _InputBuffer(Protocol):
    def read(self, size: int, /) -> str | bytes | bytearray | memoryview: ...


__all__ = (
    "DEFAULT_MAX_INPUT_BYTES",
    "EXIT_CANCELLED",
    "EXIT_DOMAIN_GATE_3",
    "EXIT_DOMAIN_GATE_4",
    "EXIT_LOCK_DEFERRED",
    "EXIT_OK",
    "EXIT_PRECONDITION_DENIED",
    "EXIT_RUNTIME_ERROR",
    "EXIT_UNCERTAIN",
    "EXIT_USAGE_ERROR",
    "SPILL_GC_MAX_UNLINKS_PER_CALL",
    "SPILL_MAX_FILES",
    "SPILL_MAX_SUMMARY_BYTES",
    "SPILL_MAX_TOTAL_BYTES",
    "SPILL_THRESHOLD_BYTES",
    "SPILL_TTL_S",
    "UNIFIED_EXIT_CODES",
    "AgentArgumentParser",
    "BoundedAgentText",
    "InputPayloadError",
    "apply_input_file_defaults",
    "bound_agent_text_output",
    "build_parser_schema",
    "build_cli_repair_hint",
    "emit_raw_json",
    "format_decimal_6",
    "parse_with_exit_guard",
    "read_owned_spill",
    "scan_cli_modes",
    "truncate_utf8",
    "write_parser_schema",
    "decode_output_object",
    "emit_error_result",
    "emit_cli_completion_trace",
    "emit_tool_result",
    "fold_head_tail_text",
    "generic_summarize_payload",
    "guard_cli_deliverable_path",
    "load_input_payload",
    "load_json_input_file",
    "normalize_exit_code",
    "output_artifact_path",
    "reconfigure_stdio_utf8",
    "resolve_subparser",
    "sweep_spill_dir",
    "to_json_compatible",
)

DEFAULT_MAX_INPUT_BYTES: int = 32 * 1024 * 1024
AGENT_TEXT_MAX_BYTES: int = 24 * 1024
SPILL_THRESHOLD_BYTES: int = 16_384
SPILL_MAX_SUMMARY_BYTES: int = 12_288
SPILL_MAX_FILES: int = 64
SPILL_MAX_TOTAL_BYTES: int = 64 * 1024 * 1024
SPILL_TTL_S: float = 86_400.0
SPILL_GC_MAX_UNLINKS_PER_CALL: int = 20

EXIT_OK: int = int(ExitCode.OK)
EXIT_RUNTIME_ERROR: int = int(ExitCode.RUNTIME_ERROR)
EXIT_USAGE_ERROR: int = int(ExitCode.USAGE_ERROR)
EXIT_DOMAIN_GATE_3: int = int(ExitCode.DOMAIN_GATE_3)
EXIT_DOMAIN_GATE_4: int = int(ExitCode.DOMAIN_GATE_4)
EXIT_PRECONDITION_DENIED: int = int(ExitCode.PRECONDITION_DENIED)
EXIT_UNCERTAIN: int = int(ExitCode.UNCERTAIN)
EXIT_LOCK_DEFERRED: int = int(ExitCode.LOCK_DEFERRED)
EXIT_CANCELLED: int = int(ExitCode.CANCELLED)

UNIFIED_EXIT_CODES: frozenset[int] = frozenset(
    {
        EXIT_OK,
        EXIT_RUNTIME_ERROR,
        EXIT_USAGE_ERROR,
        EXIT_DOMAIN_GATE_3,
        EXIT_DOMAIN_GATE_4,
        EXIT_PRECONDITION_DENIED,
        EXIT_UNCERTAIN,
        EXIT_CANCELLED,
    }
)

_PS51_UTF8_HINT = (
    "Ensure UTF-8 encoding. On Windows PowerShell 5.1 run "
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8 or write UTF-8 via --input-file."
)
_PRESERVED_SUMMARY_KEYS: tuple[str, ...] = (
    "summary",
    "timing_summary",
    "op_id",
    "action",
    "workflow",
    "workflow_type",
    "campaign_id",
    "persisted",
    "ephemeral_dry_run",
    "next_action",
    "state",
    "exit_code",
    "outcome",
    "error",
    "error_code",
    "message",
    "degraded",
    "degraded_reasons",
    "effect_state",
    "original_error",
    "native_escape_hint",
    "reconcile_command",
    "retryable",
    "status",
    "ok",
    "counts",
)
_FLAG_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_./-])(--?[A-Za-z][A-Za-z0-9_-]*)")
_ARG_NAME_RE = re.compile(r"\bargument\s+([^:\s]+):")
_EPHEMERAL_NAME = re.compile(r"[0-9]{19}-[A-Za-z0-9._-]{1,48}-op_[0-9a-f]{16}\.(?:json|spill)")


class InputPayloadError(MindieCoreError):
    """Structured usage error for invalid, oversized, or unreadable `--input-file` payloads."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INPUT_PAYLOAD_INVALID",
        remediation: str | None = None,
        input_repair: tuple[InputRepairHint, ...] = (),
    ) -> None:
        resolved_remediation = (
            remediation
            if remediation is not None
            else (
                "Provide a valid UTF-8 file path or '-' via --input-file."
                if error_code.startswith("INPUT_PAYLOAD")
                else ""
            )
        )
        super().__init__(
            message,
            error_code=error_code,
            remediation=resolved_remediation,
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        )
        self.input_repair = input_repair


def reconfigure_stdio_utf8(*, skip: bool = False) -> None:
    """Force UTF-8 stdio encoding to prevent Windows PowerShell 5.1 CP936 mojibake."""
    if skip:
        return
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconf: object
        reconf = getattr(stream, "reconfigure", None)
        reconfigure = cast(object, reconf)
        if callable(reconfigure):
            try:
                cast(_ReconfigureStream, reconfigure)(encoding="utf-8", errors="replace")
            except TimeoutError:
                raise
            except (AttributeError, OSError, ValueError) as exc:
                from mindie_agent.core.observability import record_degraded

                record_degraded("stdio_reconfigure_failed", f"{type(exc).__name__} (errno={exc.errno if isinstance(exc, OSError) else None})")
                continue


def load_input_payload(
    path_or_dash: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_INPUT_BYTES,
    stdin: TextIO | None = None,
) -> str:
    """Read UTF-8-SIG text from a file path or '-' (stdin) with BOM stripping and byte cap."""
    if max_bytes <= 0:
        raise InputPayloadError(
            f"max_bytes must be > 0, got {max_bytes}",
            error_code="INVALID_MAX_BYTES",
        )

    raw_target = str(path_or_dash)
    if raw_target == "-":
        stream = sys.stdin if stdin is None else stdin
        buf: object
        buf = getattr(stream, "buffer", None)
        buffer = cast(_InputBuffer | None, buf)
        if buffer is not None:
            try:
                data = buffer.read(max_bytes + 1)
            except TimeoutError:
                raise
            except OSError as exc:
                raise InputPayloadError(
                    f"Failed reading --input-file from stdin: {exc}",
                    error_code="STDIN_READ_ERROR",
                ) from exc
            raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
            if len(raw_bytes) > max_bytes:
                raise InputPayloadError(
                    f"Stdin input exceeds limit of {max_bytes} bytes.",
                    error_code="INPUT_TOO_LARGE",
                    remediation=f"Keep --input-file payload <= {max_bytes} bytes.",
                )
            try:
                return raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise InputPayloadError(
                    f"Stdin payload is not valid UTF-8: {exc}",
                    error_code="INVALID_UTF8",
                    remediation=_PS51_UTF8_HINT,
                ) from exc

        try:
            text = cast(str, stream.read(max_bytes + 1))
        except TimeoutError:
            raise
        except OSError as exc:
            raise InputPayloadError(
                f"Failed reading --input-file from stdin: {exc}",
                error_code="STDIN_READ_ERROR",
            ) from exc
        if len(text.encode("utf-8")) > max_bytes:
            raise InputPayloadError(
                f"Stdin input exceeds limit of {max_bytes} bytes.",
                error_code="INPUT_TOO_LARGE",
                remediation=f"Keep --input-file payload <= {max_bytes} bytes.",
            )
        return text.removeprefix("\ufeff")

    file_path = Path(path_or_dash)
    try:
        with file_path.open("rb") as handle:
            raw_bytes = handle.read(max_bytes + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        raise InputPayloadError(
            f"Cannot read input file {file_path}: {exc}",
            error_code="INPUT_FILE_UNREADABLE",
        ) from exc

    if len(raw_bytes) > max_bytes:
        raise InputPayloadError(
            f"Input file {file_path} exceeds limit of {max_bytes} bytes.",
            error_code="INPUT_TOO_LARGE",
            remediation=f"Keep --input-file payload <= {max_bytes} bytes.",
        )

    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputPayloadError(
            f"Input file {file_path} is not valid UTF-8: {exc}",
            error_code="INVALID_UTF8",
            remediation=_PS51_UTF8_HINT,
        ) from exc


def load_json_input_file(
    path_or_dash: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_INPUT_BYTES,
    stdin: TextIO | None = None,
) -> _JsonValue:
    """Read and parse a UTF-8 (or UTF-8-SIG with BOM) JSON payload from file or '-'."""
    text = load_input_payload(path_or_dash, max_bytes=max_bytes, stdin=stdin)
    try:
        return cast(_JsonValue, json.loads(text))
    except json.JSONDecodeError as exc:
        raise InputPayloadError(
            f"Invalid JSON in {path_or_dash}: {exc.msg} (line {exc.lineno}, col {exc.colno})",
            error_code="INVALID_JSON",
            remediation="Ensure the input file contains valid UTF-8 JSON.",
        ) from exc


def _is_class(value: object) -> bool:
    return isinstance(value, cast(type[object], type))


def to_json_compatible(value: object) -> _JsonValue:
    """Recursively convert frozen dataclasses, Enums, Paths, and collections for JSON output."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return cast(_JsonValue, value.value)
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not _is_class(value):
        return {
            f.name: to_json_compatible(cast(Callable[[object], object], attrgetter(f.name))(value))
            for f in cast(tuple[dataclasses.Field[object], ...], dataclasses.fields(value))
        }
    if isinstance(value, Mapping):
        return {str(k): to_json_compatible(v) for k, v in cast(Mapping[object, object], value).items()}
    if isinstance(value, (list, tuple)):
        return [to_json_compatible(item) for item in cast(Sequence[object], value)]
    if isinstance(value, (set, frozenset)):
        return sorted((to_json_compatible(item) for item in cast(Iterable[object], value)), key=str)
    return str(value)


def _action_type_name(action: argparse.Action) -> str:
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "boolean"
    action_type = cast(object, action.type)
    if action_type is int:
        return "integer"
    if action_type is float:
        return "number"
    return "string"


def build_parser_schema(parser: argparse.ArgumentParser) -> dict[str, object]:
    """Build a compact zero-I/O `mindie-cli-schema/1` manifest omitting redundant defaults."""
    options: list[dict[str, object]] = []
    positionals: list[dict[str, object]] = []
    subcommands: list[str] = []

    for action in parser._actions:
        choices = cast(Iterable[object] | None, action.choices)
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            if isinstance(choices, Mapping):
                subcommands.extend(sorted(str(k) for k in cast(Mapping[object, object], choices)))
            continue
        if action.option_strings:
            primary = max(action.option_strings, key=len)
            implied_dest = primary.lstrip("-").replace("-", "_")
            entry: dict[str, object] = {
                "name": primary,
                "type": _action_type_name(action),
            }
            if action.dest != implied_dest:
                entry["dest"] = action.dest
            entry["flags"] = list(action.option_strings)
        else:
            entry = {
                "name": action.dest,
                "type": _action_type_name(action),
            }
        if bool(action.required):
            entry["required"] = True
        if choices is not None:
            entry["choices"] = [to_json_compatible(c) for c in choices]
        default = cast(object, action.default)
        if (
            default is not None
            and default is not argparse.SUPPRESS
            and default is not False
            and default != []
        ):
            entry["default"] = to_json_compatible(default)
        if action.help and action.help is not argparse.SUPPRESS:
            entry["help"] = action.help
        if action.option_strings:
            options.append(entry)
        else:
            positionals.append(entry)

    return {
        "schema": "mindie-cli-schema/1",
        "command": parser.prog,
        "description": parser.description or "",
        "options": options,
        "positionals": positionals,
        "subcommands": subcommands,
        "exit_codes": sorted(UNIFIED_EXIT_CODES),
    }


def resolve_subparser(
    parser: argparse.ArgumentParser,
    argv: Sequence[str],
    *,
    strict: bool = False,
) -> argparse.ArgumentParser:
    """Descend recursively into matching argparse subparsers for zero-I/O leaf `--schema`."""
    current = parser
    tokens = list(argv[: argv.index("--")]) if "--" in argv else list(argv)
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            action = current._option_string_actions.get(flag)
            if action is not None and "=" not in tok and action.nargs != 0:
                idx += 2
                continue
            idx += 1
            continue
        sub_action: argparse.Action | None = next(
            (a for a in current._actions if isinstance(a, argparse._SubParsersAction)),
            None,
        )
        sub_choices = cast(object, sub_action.choices) if sub_action is not None else None
        if isinstance(sub_choices, Mapping):
            choice_map = cast(Mapping[object, object], sub_choices)
            child = choice_map.get(tok)
            if isinstance(child, cast(type[object], argparse.ArgumentParser)):
                current = cast(argparse.ArgumentParser, child)
                idx += 1
                continue
            if strict:
                choices = ", ".join(repr(choice) for choice in choice_map)
                raise argparse.ArgumentError(sub_action, f"invalid choice: {tok!r} (choose from {choices})")
        break
    return current


def scan_cli_modes(argv: Sequence[str], *, honor_env: bool = True) -> tuple[bool, bool]:
    """Return (JSON mode, schema mode) for flags before `--`.

    Pass honor_env=False when forwarding only explicitly supplied flags.
    """
    has_json = False
    has_schema = False
    for tok in argv:
        if tok == "--":
            break
        if tok == "--json":
            has_json = True
        elif tok == "--schema":
            has_schema = True
    env_json = honor_env and os.environ.get("MINDIE_OUTPUT_FORMAT", "").strip().lower() == "json"
    return has_json or env_json, has_schema


def build_cli_repair_hint(
    parser: argparse.ArgumentParser,
    message: str,
    *,
    field: str | None = None,
    choices: Sequence[str] | None = None,
    invalid_value: str | None = None,
    example: str | None = None,
) -> InputRepairHint:
    import difflib

    from mindie_agent.core.result import InputRepairHint

    all_flags: list[str] = []
    pos_choices: dict[str, list[str]] = {}
    for action in parser._actions:
        if action.option_strings:
            all_flags.extend(action.option_strings)
        elif (action_choices := cast(Iterable[object] | None, action.choices)) is not None:
            pos_choices[action.dest] = [str(c) for c in action_choices]

    arg_match = _ARG_NAME_RE.search(message)
    if field is not None:
        bad_flag = field
    elif arg_match:
        raw_field = cast(str, arg_match.group(1)).split("/", 1)[0]
        bad_flag = raw_field
    else:
        matches = cast(list[str], _FLAG_TOKEN_RE.findall(message))
        bad_flag = matches[0] if matches else "arguments"

    if choices is not None:
        closest = difflib.get_close_matches(invalid_value, choices, n=3, cutoff=0.45) if invalid_value else []
        expected_str = ", ".join(choices[:12])
    elif bad_flag.startswith("-"):
        closest = difflib.get_close_matches(bad_flag, all_flags, n=3, cutoff=0.5) if all_flags else []
        expected_str = ", ".join(sorted(set(all_flags))[:12]) if all_flags else "valid arguments"
    elif bad_flag in pos_choices:
        quoted = re.search(r"invalid choice:\s*'([^']+)'", message)
        bad_val = cast(str, quoted.group(1)) if quoted else ""
        choices = pos_choices[bad_flag]
        closest = difflib.get_close_matches(bad_val, choices, n=3, cutoff=0.45) if bad_val else []
        expected_str = ", ".join(choices[:12])
    else:
        closest = []
        expected_str = ", ".join(sorted(set(all_flags))[:12]) if all_flags else "valid arguments"

    schema_cmd = f"Run '{parser.prog} --schema'"
    if closest:
        suggestion = f"Did you mean {', '.join(closest)}? {schema_cmd}"
        default_example = f"{parser.prog} {closest[0]} ..."
    else:
        suggestion = f"Check required flags and valid choices. {schema_cmd}"
        default_example = f"{parser.prog} --schema"
    return InputRepairHint(
        field=bad_flag,
        problem=message,
        expected=expected_str,
        suggestion=suggestion,
        example=example if example is not None else default_example,
    )


def sanitize_argument_error(message: str) -> str:
    """Preserve the argument name and declared choices while masking rejected values."""
    if message.startswith("unrecognized arguments:"):
        _, _, raw = message.partition(":")
        flags = [match.group(0) for word in raw.split() if (match := _FLAG_TOKEN_RE.match(word))]
        message = f"unrecognized arguments: {' '.join(flags)}" if flags else "unrecognized arguments"
    elif ": invalid " in message:
        argument, _, detail = message.partition(": ")
        kind, separator, values = detail.partition(": ")
        if (
            (argument.startswith("argument ") or _FLAG_TOKEN_RE.fullmatch(argument))
            and separator and values.startswith(("'", '"'))
        ):
            message = f"{argument}: {kind}: [redacted]"
            if kind == "invalid choice":
                _, choices, known = values.rpartition(" (choose from ")
                message += choices + known
    from mindie_agent.core.redact import redact_text_local

    return redact_text_local(message)


class AgentArgumentParser(argparse.ArgumentParser):
    """Agent-First ArgumentParser supporting --json anywhere, zero-I/O --schema, and difflib repairs."""

    def __init__(
        self,
        *args: object,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        **kwargs: object,
    ) -> None:
        cast(_ParserInitializer, super().__init__)(*args, **kwargs)
        self._agent_stdout = stdout
        self._agent_stderr = stderr
        self._agent_json_mode = False
        self._agent_last_argv: tuple[str, ...] = ()

    def _effective_json_mode(self, argv: Sequence[str]) -> bool:
        return scan_cli_modes(argv)[0]

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: None = None,
    ) -> tuple[argparse.Namespace, list[str]]: ...

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None, namespace: _NamespaceT,
    ) -> tuple[_NamespaceT, list[str]]: ...

    @overload
    def parse_known_args(self, *, namespace: _NamespaceT) -> tuple[_NamespaceT, list[str]]: ...

    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: object = None,
    ) -> tuple[object, list[str]]:
        raw_argv = list(sys.argv[1:] if args is None else args)
        self._agent_last_argv = tuple(raw_argv)
        self._agent_json_mode = self._agent_json_mode or self._effective_json_mode(raw_argv)
        return super().parse_known_args(raw_argv, namespace=namespace)

    @overload
    def parse_args(
        self, args: Iterable[str] | None = None, namespace: None = None,
    ) -> argparse.Namespace: ...

    @overload
    def parse_args(
        self, args: Iterable[str] | None, namespace: _NamespaceT,
    ) -> _NamespaceT: ...

    @overload
    def parse_args(self, *, namespace: _NamespaceT) -> _NamespaceT: ...

    def parse_args(
        self, args: Iterable[str] | None = None, namespace: object = None,
    ) -> object:
        raw_argv = list(sys.argv[1:] if args is None else args)
        self._agent_last_argv = tuple(raw_argv)
        _, has_schema = scan_cli_modes(raw_argv)
        self._agent_json_mode = self._effective_json_mode(raw_argv)

        if has_schema:
            out = sys.stdout if self._agent_stdout is None else self._agent_stdout
            target_parser = resolve_subparser(self, raw_argv)
            write_parser_schema(target_parser, stdout=out)
            raise SystemExit(0)

        return super().parse_args(raw_argv, namespace=namespace)

    def error(self, message: str) -> NoReturn:
        message = sanitize_argument_error(message)
        if self._agent_json_mode:
            from mindie_agent.core.observability import generate_op_id
            from mindie_agent.core.result import ToolResult

            hint_parser = resolve_subparser(self, self._agent_last_argv) if self._agent_last_argv else self
            hint = build_cli_repair_hint(hint_parser, message)
            res: ToolResult[None] = ToolResult(
                outcome=OutcomeState.FAILED,
                op_id=generate_op_id(),
                submission=SubmissionState.NOT_SENT,
                is_error=True,
                exit_code=ExitCode.USAGE_ERROR,
                error_code="INVALID_ARGUMENTS",
                message=message,
                remediation=hint.suggestion,
                input_repair=(hint,),
                reportable=False,
                effect_state=EffectState.NOT_APPLIED,
                original_error=message,
                retryable=False,
            )
            emit_tool_result(
                res,
                as_json=True,
                stdout=self._agent_stdout,
                stderr=self._agent_stderr,
            )
            raise SystemExit(EXIT_USAGE_ERROR)
        super().error(message)


def apply_input_file_defaults(
    leaf_parser: argparse.ArgumentParser,
    namespace: argparse.Namespace,
    payload_or_path: str | Path | Mapping[str, object],
    *,
    cli_argv: Sequence[str] | None = None,
    stdin: TextIO | None = None,
) -> argparse.Namespace:
    """Apply JSON object keys onto a leaf parser Namespace; CLI flags override JSON; reject unknown keys."""
    if isinstance(payload_or_path, Mapping):
        data = dict(payload_or_path)
    else:
        loaded = load_json_input_file(payload_or_path, stdin=stdin)
        if not isinstance(loaded, dict):
            raise InputPayloadError(
                f"Expected JSON object in --input-file, got {type(loaded).__name__}",
                error_code="INVALID_JSON_OBJECT",
            )
        data = cast(dict[str, object], loaded)

    valid_dests: dict[str, argparse.Action] = {}
    flag_to_dest: dict[str, str] = {}
    for action in leaf_parser._actions:
        if isinstance(action, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        valid_dests[action.dest] = action
        for opt in action.option_strings:
            flag_to_dest[opt] = action.dest

    explicit_dests: set[str] = set()
    if cli_argv is not None:
        for tok in cli_argv:
            if tok == "--":
                break
            flag_name = tok.split("=", 1)[0]
            if flag_name in flag_to_dest:
                explicit_dests.add(flag_to_dest[flag_name])

    all_keys = sorted(valid_dests.keys())
    for raw_key, raw_val in data.items():
        norm_key = str(raw_key).replace("-", "_")
        if norm_key not in valid_dests:
            import difflib

            from mindie_agent.core.result import InputRepairHint

            closest = difflib.get_close_matches(norm_key, all_keys, n=3, cutoff=0.5)
            sugg = (
                f"Did you mean {', '.join(closest)}? Run '{leaf_parser.prog} --schema'."
                if closest
                else f"Valid fields: {', '.join(all_keys[:12])}. Run '{leaf_parser.prog} --schema'."
            )
            hint = InputRepairHint(
                field=str(raw_key),
                problem=f"Unknown --input-file field: {raw_key!r}",
                expected=", ".join(all_keys[:12]),
                suggestion=sugg,
            )
            raise InputPayloadError(
                f"Unknown --input-file field: {raw_key!r}",
                error_code="UNKNOWN_INPUT_FIELD",
                remediation=sugg,
                input_repair=(hint,),
            )
        if norm_key not in explicit_dests:
            setattr(namespace, norm_key, raw_val)
    return namespace


def _canonical_spill_dir(data_home: Path | None = None) -> Path:
    from mindie_agent.core.platform import resolve_data_home

    base = resolve_data_home() if data_home is None else Path(data_home)
    return base / "spills"


def guard_cli_deliverable_path(path: str | Path) -> None:
    """Keep caller-owned deliverables outside the maintenance spill namespace."""
    destination = Path(path).expanduser()
    if _EPHEMERAL_NAME.fullmatch(destination.name) and destination.resolve().parent == _canonical_spill_dir().resolve():
        raise InputPayloadError(
            "Choose a deliverable path outside the CLI spill namespace.",
            error_code="ARTIFACT_PATH_COLLISION",
        )


@dataclasses.dataclass(frozen=True, slots=True)
class BoundedAgentText:
    text: str
    truncated: bool = False
    omitted_bytes: int = 0
    full_output_path: str | None = None
    spill: SpillPointer | None = None

    @property
    def ephemeral_spill(self) -> bool:
        return self.spill is not None


def _omission_marker(omitted: int, path: str | None, *, ephemeral: bool) -> str:
    if path is None:
        return f"\n... ({omitted} bytes omitted) ...\n"
    location = f"saved to {path} (ephemeral)" if ephemeral else f"at {path} (retained)"
    return f"\n... [omitted {omitted} bytes · full output {location}] ...\n"


def _fold_head_tail_bytes(
    raw: bytes, *, head_bytes: int, tail_bytes: int, path: str | None, ephemeral: bool,
) -> tuple[str, int]:
    head = raw[:head_bytes].decode("utf-8", errors="ignore")
    tail = raw[len(raw) - tail_bytes:].decode("utf-8", errors="ignore")
    omitted = len(raw) - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
    return head + _omission_marker(omitted, path, ephemeral=ephemeral) + tail, omitted


def fold_head_tail_text(
    text: str, *, head_bytes: int, tail_bytes: int, full_output_path: str | Path | None = None,
) -> tuple[str, bool, int]:
    """Return the preview, truncation flag and omitted UTF-8 byte count."""
    if min(head_bytes, tail_bytes) < 0:
        raise ValueError("head_bytes and tail_bytes must be non-negative")
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= head_bytes + tail_bytes:
        return text, False, 0
    preview, omitted = _fold_head_tail_bytes(
        raw, head_bytes=head_bytes, tail_bytes=tail_bytes,
        path=str(full_output_path) if full_output_path is not None else None, ephemeral=False,
    )
    return preview, True, omitted


def decode_output_object(text: str) -> dict[str, _JsonValue] | None:
    """Decode a structured output object, if the text contains one."""
    if not text.lstrip().startswith("{"):
        return None
    try:
        value = cast(_JsonValue, json.loads(text))
    except (ValueError, RecursionError) as exc:
        from mindie_agent.core.observability import record_degraded

        record_degraded("output_json_invalid", type(exc).__name__)
        return None
    return value if isinstance(value, dict) else None


def output_artifact_path(payload: object) -> str | None:
    """Find the published output path in a result or its payload envelope."""
    if not isinstance(payload, Mapping):
        return None
    payload = cast(Mapping[object, object], payload)
    path = (
        payload.get("artifact_path")
        or payload.get("full_output_path")
        or payload.get("summary_path")
        or payload.get("output_path")
        or payload.get("export_path")
        or payload.get("study_path")
        or payload.get("report_path")
        or payload.get("capture_path")
        or payload.get("log_path")
        or payload.get("stdout_path")
        or payload.get("stderr_path")
    )
    if isinstance(path, (str, Path)) and path:
        return str(path)
    if isinstance(payload.get("content"), str) and isinstance(payload.get("path"), str):
        return cast(str, payload["path"]) or None
    return (
        output_artifact_path(payload.get("payload"))
        or output_artifact_path(payload.get("details"))
        or output_artifact_path(payload.get("campaign"))
        or output_artifact_path(payload.get("structuredContent"))
    )


def bound_agent_text_output(
    text: str,
    *,
    max_bytes: int = AGENT_TEXT_MAX_BYTES,
    op_id: str | None = None,
    artifact_path: str | Path | None = None,
    read_only: bool = False,
    data_home: Path | None = None,
) -> BoundedAgentText:
    """Keep small output verbatim and bound oversized output with its ownership-aware pointer."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return BoundedAgentText(text)
    path = None
    spill = None
    if artifact_path is None:
        artifact_path = output_artifact_path(decode_output_object(text))
    if artifact_path is not None:
        path = str(artifact_path)
    elif not read_only:
        from mindie_agent.core.observability import generate_op_id

        spill = _write_spill_payload(
            raw, op_id=op_id or generate_op_id(), preview_fields=(), threshold_bytes=max_bytes,
            data_home=data_home, suffix=".json" if text.lstrip().startswith(("{", "[")) else ".spill",
        )
        path = spill.path

    marker_bytes = len(_omission_marker(len(raw), path, ephemeral=spill is not None).encode("utf-8"))
    if marker_bytes > max_bytes:
        # The pointer is still available separately when a caller sets a very small text budget.
        marker_bytes = len(_omission_marker(len(raw), None, ephemeral=False).encode("utf-8"))
        if marker_bytes > max_bytes:
            tail = raw[len(raw) - max_bytes:].decode("utf-8", errors="ignore")
            return BoundedAgentText(tail, True, len(raw) - len(tail.encode("utf-8")), path, spill)
        preview_path = None
    else:
        preview_path = path
    available = max_bytes - marker_bytes
    head_bytes = available * 2 // 5
    preview, omitted = _fold_head_tail_bytes(
        raw, head_bytes=head_bytes, tail_bytes=available - head_bytes,
        path=preview_path, ephemeral=spill is not None,
    )
    return BoundedAgentText(preview, True, omitted, path, spill)


def _owned_spill_location(path: Path) -> Path:
    # Normalize without resolving a caller-supplied link or a path containing `..`.
    if ".." in path.parts:
        raise ValueError("Parent traversal in spill path")
    return path.absolute()


def read_owned_spill(
    spill: SpillPointer | Path | str, *, data_home: Path | None = None,
    max_bytes: int = SPILL_MAX_TOTAL_BYTES,
) -> bytes:
    """Read a bounded Tier-A spill and verify receipt metadata when supplied."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")
    import hashlib

    from mindie_agent.core.result import SpillPointer

    pointer = spill if isinstance(spill, SpillPointer) else None
    path = _owned_spill_location(Path(pointer.path if pointer else cast(str | Path, spill)))
    if path.parent != _canonical_spill_dir(data_home).absolute() or not _EPHEMERAL_NAME.fullmatch(path.name):
        raise PermissionError(f"Path is outside owned spill storage: {path}")
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise PermissionError(f"Path is not an owned regular spill: {path}")
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Spill exceeds {max_bytes} bytes")
    if pointer is not None and (len(data) != pointer.bytes or hashlib.sha256(data).hexdigest() != pointer.sha256):
        raise ValueError("Spill does not match its receipt")
    return data


def sweep_spill_dir(
    *,
    data_home: Path | None = None,
    max_files: int = SPILL_MAX_FILES,
    max_total_bytes: int = SPILL_MAX_TOTAL_BYTES,
    ttl_s: float = SPILL_TTL_S,
    max_unlinks: int = SPILL_GC_MAX_UNLINKS_PER_CALL,
) -> int:
    """Apply TTL and retention caps to owned spills."""
    import stat

    now = time.time()
    removed = 0
    directory = _canonical_spill_dir(data_home)
    if directory.is_symlink():
        raise PermissionError(f"Spill directory is a symlink: {directory}")
    if not directory.exists():
        return 0
    entries = list(directory.iterdir())

    kept: list[tuple[Path, float, int]] = []
    for entry in entries:
        if removed >= max_unlinks:
            break
        if not _EPHEMERAL_NAME.fullmatch(entry.name):
            continue
        try:
            st = entry.lstat()
            if not stat.S_ISREG(st.st_mode):
                continue
            if now - st.st_mtime > ttl_s:
                entry.unlink()
                removed += 1
            else:
                kept.append((entry, st.st_mtime, st.st_size))
        except FileNotFoundError:
            continue

    def spill_mtime(item: tuple[Path, float, int]) -> float:
        return item[1]

    kept.sort(key=spill_mtime)
    total_bytes = sum(item[2] for item in kept)
    count = len(kept)
    for entry, _, size in kept:
        if removed >= max_unlinks or (count <= max_files and total_bytes <= max_total_bytes):
            break
        try:
            entry.unlink()
            removed += 1
        except FileNotFoundError:
            pass  # Another sweep already removed this entry.
        count -= 1
        total_bytes -= size
    return removed

def _trim_value_for_summary(
    val: object, *, max_list: int = 5, max_str: int = 256, depth: int = 0,
) -> _JsonValue:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return fold_head_tail_text(val, head_bytes=max_str * 2 // 5, tail_bytes=max_str * 3 // 5)[0]
    if depth >= 2:
        if isinstance(val, list):
            return {"_truncated_list_len": len(val)}
        if isinstance(val, Mapping):
            return {"_truncated_keys": list(cast(Mapping[_JsonValue, object], val).keys())[:10]}
        return str(val)[:max_str]
    if isinstance(val, list):
        preview = [_trim_value_for_summary(x, max_list=max_list, max_str=max_str, depth=depth + 1) for x in cast(list[object], val)[:max_list]]
        if len(val) > max_list:
            return {"items_preview": preview, "total_items": len(val), "truncated": True}
        return preview
    if isinstance(val, Mapping):
        mapping = cast(Mapping[object, object], val)
        out: dict[str, _JsonValue] = {}
        for k in list(mapping.keys())[:16]:
            out[str(k)] = _trim_value_for_summary(mapping[k], max_list=max_list, max_str=max_str, depth=depth + 1)
        if len(val) > 16:
            out["_omitted_keys"] = len(val) - 16
        return out
    return str(val)[:max_str]


def generic_summarize_payload(
    payload_obj: object,
    *,
    max_bytes: int = SPILL_MAX_SUMMARY_BYTES,
) -> tuple[dict[str, _JsonValue], tuple[str, ...]]:
    """Build a bounded valid-JSON summary preserving domain summary & DFX keys."""
    summary: dict[str, _JsonValue]
    if not isinstance(payload_obj, Mapping):
        trimmed = _trim_value_for_summary(payload_obj)
        summary = {"preview": trimmed, "spilled": True}
        return summary, ("preview",)

    def size(value: object) -> int:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    # Reserve space for each status and diagnostic field when retaining them verbatim would overflow.
    payload = cast(Mapping[object, _JsonValue], payload_obj)
    summary = {key: payload[key] for key in _PRESERVED_SUMMARY_KEYS if key in payload}
    if size(summary) > max_bytes:
        field_bytes = max_bytes // len(summary) - 32
        for key, val in summary.items():
            if size(val) > field_bytes:
                preview = _trim_value_for_summary(val, max_list=3, max_str=128)
                if size(preview) > field_bytes:
                    raw = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                    preview = bound_agent_text_output(raw, max_bytes=max(0, field_bytes // 6 - 2), read_only=True).text
                summary[key] = preview

    remaining = max_bytes - size(summary)
    for raw_key, val in payload.items():
        if raw_key not in summary and remaining > 0:
            candidate = _trim_value_for_summary(val)
            candidate_size = size({str(raw_key): candidate}) - 1
            if candidate_size <= remaining:
                summary[str(raw_key)] = candidate
                remaining -= candidate_size
    return summary, tuple(summary)


def _write_spill_payload(
    payload_bytes: bytes,
    *,
    op_id: str,
    preview_fields: tuple[str, ...],
    threshold_bytes: int,
    data_home: Path | None = None,
    suffix: str = ".json",
) -> SpillPointer:
    import hashlib

    from mindie_agent.core.io import atomic_write_bytes
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.result import SpillPointer

    safe_op = re.sub(r"[^A-Za-z0-9._-]", "_", op_id)[:48] or "op"
    path = _canonical_spill_dir(data_home) / f"{time.time_ns()}-{safe_op}-{generate_op_id()}{suffix}"
    sweep_spill_dir(
        data_home=data_home, max_files=SPILL_MAX_FILES - 1,
        max_total_bytes=max(0, SPILL_MAX_TOTAL_BYTES - len(payload_bytes)),
    )
    atomic_write_bytes(path, payload_bytes, mode=0o600)
    return SpillPointer(
        path=str(path),
        bytes=len(payload_bytes),
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        preview_fields=preview_fields,
        threshold_bytes=threshold_bytes,
    )


def _serialize_tool_result(
    result: ToolResult[_PayloadT],
) -> dict[str, _JsonValue]:
    data: dict[str, _JsonValue] = {
        "schema": result.schema,
        "outcome": result.outcome.value,
        "op_id": result.op_id,
        "submission": result.submission.value,
        "is_error": result.is_error,
        "exit_code": int(result.exit_code),
        "payload": to_json_compatible(result.payload),
        "spill": to_json_compatible(result.spill),
        "error_code": result.error_code,
        "message": result.message,
        "remediation": result.remediation,
        "input_repair": to_json_compatible(result.input_repair),
        "reportable": result.reportable,
        "receipt_unconfirmed": result.receipt_unconfirmed,
        "receipt_warning": result.receipt_warning,
        "degraded": result.degraded,
        "degraded_reasons": to_json_compatible(result.degraded_reasons),
        "effect_state": result.effect_state.value if result.effect_state is not None else None,
        "original_error": result.original_error,
        "native_escape_hint": result.native_escape_hint,
        "reconcile_command": result.reconcile_command,
        "retryable": result.retryable,
    }
    return data


def _encode_cli_result(serialized: dict[str, _JsonValue]) -> str:
    def encode() -> str:
        return json.dumps(serialized, ensure_ascii=False, separators=(",", ":"))

    text = encode()
    payload = serialized.get("payload")
    artifact_set = cast(Mapping[str, _JsonValue], payload).get("artifact_set") if isinstance(payload, Mapping) else None
    if not isinstance(artifact_set, dict) or "envelope_bytes" not in artifact_set:
        return text
    while artifact_set["envelope_bytes"] != (size := len(text.encode("utf-8")) + 1):
        artifact_set["envelope_bytes"] = size
        text = encode()
    return text


def emit_cli_completion_trace(*, component: str, command: str, exit_code: int, elapsed_ms: float) -> None:
    """Write a redacted process trace using the shared CLI sentinel format."""
    from mindie_agent.core.dfx_trace import write_dfx_trace_sentinel
    from mindie_agent.core.redact import redact_text_local

    write_dfx_trace_sentinel({
        "schema": "mindie-dfx-child/1",
        "component": redact_text_local(component)[:64],
        "command": redact_text_local(command)[:64],
        "op_id": redact_text_local(os.environ.get("MINDIE_DFX_OP_ID", ""))[:64],
        "exit_code": exit_code,
        "phase_timings_ms": {"cli_total": round(elapsed_ms, 3)},
    })


def _bound_cli_json(
    serialized: dict[str, _JsonValue],
    text: str,
    result: ToolResult[_PayloadT],
    *,
    summary_builder: Callable[[_SummaryInput], object] | None,
    spill_threshold_bytes: int,
    artifact_path: str | Path | None,
    read_only: bool,
    data_home: Path | None,
) -> str:
    payload = serialized["payload"]
    payload_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    payload_size = len(payload_text.encode("utf-8"))
    spill_payload_only = (
        payload_size > spill_threshold_bytes
        and len(text.encode("utf-8")) - payload_size <= SPILL_THRESHOLD_BYTES // 4
    )
    summary: _JsonValue
    if summary_builder is None:
        summary, fields = generic_summarize_payload(payload, max_bytes=SPILL_MAX_SUMMARY_BYTES // 2)
    else:
        summary = to_json_compatible(summary_builder(cast(_SummaryInput, payload)))
        fields = tuple(cast(Mapping[str, object], summary))[:16] if isinstance(summary, Mapping) else ()

    existing_spill = result.spill
    path = artifact_path or output_artifact_path(payload)
    if path is None and existing_spill is not None:
        path = existing_spill.path
    full_text = payload_text if spill_payload_only else text
    try:
        bounded = bound_agent_text_output(
            full_text, max_bytes=min(spill_threshold_bytes, 1024), op_id=result.op_id,
            artifact_path=path, read_only=read_only, data_home=data_home,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        from mindie_agent.core.result import (
            DegradedReason,
            attach_degraded_reason,
            attach_receipt_warning,
        )

        warn_msg = f"spill_write_failed: {type(exc).__name__}: {exc}"
        result = attach_receipt_warning(result, warn_msg)
        result = attach_degraded_reason(
            result,
            DegradedReason(
                code="spill_write_failed",
                component="cli_kit",
                fallback_used="inline_bounded_summary",
                original_error=f"{type(exc).__name__}: {exc}",
                impact="full output not persisted to spill file",
            ),
        )
        serialized.update(_serialize_tool_result(result))
        bounded = bound_agent_text_output(full_text, max_bytes=1024, read_only=True)

    spill = bounded.spill
    if spill is not None:
        spill = dataclasses.replace(spill, preview_fields=fields, threshold_bytes=spill_threshold_bytes)
    elif existing_spill is not None and bounded.full_output_path == existing_spill.path:
        spill = existing_spill
    if not spill_payload_only:
        for key, value in serialized.items():
            if key != "payload" and len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > 1024:
                serialized[key] = _trim_value_for_summary(value, max_list=3, max_str=128)
    serialized.update(
        payload=summary if payload is not None else None,
        spill=to_json_compatible(spill),
        truncated=True,
        preview=bounded.text,
        full_output_path=bounded.full_output_path,
        ephemeral_spill=spill is not None,
        continuation_hint=(
            "Open full_output_path for the full output."
            if bounded.full_output_path is not None else "Use a narrower request for more detail."
        ),
    )
    return _encode_cli_result(serialized)


def emit_tool_result(
    result: ToolResult[_PayloadT],
    *,
    as_json: bool,
    text_renderer: Callable[[_PayloadT], str] | None = None,
    summary_builder: Callable[[_SummaryInput], object] | None = None,
    spill_threshold_bytes: int = SPILL_THRESHOLD_BYTES,
    artifact_path: str | Path | None = None,
    read_only: bool = False,
    data_home: Path | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Emit a ToolResult in compact JSON (with >16KiB valid-JSON spill) or human text."""
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr

    if result.is_error:
        from mindie_agent.core.redact import redact_optional_text

        result = dataclasses.replace(
            result,
            message=redact_optional_text(result.message),
            original_error=redact_optional_text(result.original_error),
            remediation=redact_optional_text(result.remediation),
            native_escape_hint=redact_optional_text(result.native_escape_hint),
            reconcile_command=redact_optional_text(result.reconcile_command),
        )
    if as_json:
        serialized = _serialize_tool_result(result)
        text = _encode_cli_result(serialized)
        if len(text.encode("utf-8")) + 1 > spill_threshold_bytes:
            text = _bound_cli_json(
                serialized, text, result, summary_builder=summary_builder,
                spill_threshold_bytes=spill_threshold_bytes, artifact_path=artifact_path,
                read_only=read_only, data_home=data_home,
            )
        if len(text.encode("utf-8")) + 1 > spill_threshold_bytes:
            # A custom summary builder or oversized outer metadata can exceed the
            # budget even after the first bounding pass.
            for key in serialized:
                if key not in {
                    "schema", "op_id", "outcome", "submission", "is_error",
                    "exit_code", "error_code", "effect_state", "retryable",
                    "receipt_unconfirmed", "receipt_warning", "degraded", "degraded_reasons",
                }:
                    serialized[key] = None
            serialized["input_repair"] = []
            serialized["message"] = "Result exceeds the inline JSON budget."
            serialized["truncated"] = True
            text = _encode_cli_result(serialized)
        out.write(text + "\n")
    else:
        def _emit_text(stream: TextIO, text: str) -> None:
            path = artifact_path or output_artifact_path(result.payload)
            try:
                bounded = bound_agent_text_output(
                    text, op_id=result.op_id, artifact_path=path, read_only=read_only, data_home=data_home,
                )
            except TimeoutError:
                raise
            except OSError as exc:
                err.write(f"warning (receipt_unconfirmed): spill_write_failed: {exc}\n")
                bounded = bound_agent_text_output(text, read_only=True)
            stream.write(bounded.text)

        if result.is_error or result.outcome is not OutcomeState.SUCCEEDED:
            code_tag = f"[{result.error_code}] " if result.error_code else ""
            msg = result.message or result.outcome.value
            error_text = f"error: {code_tag}{msg}\n"
            if result.remediation:
                error_text += f"remediation: {result.remediation}\n"
            _emit_text(err, error_text)
        if result.payload is not None and not result.is_error:
            if text_renderer is not None:
                rendered = text_renderer(result.payload)
            else:
                rendered = json.dumps(
                    to_json_compatible(result.payload), ensure_ascii=False, indent=2
                )
            if rendered and not rendered.endswith("\n"):
                rendered += "\n"
            _emit_text(out, rendered)
        if result.receipt_unconfirmed and result.receipt_warning:
            err.write(f"warning (receipt_unconfirmed): {result.receipt_warning}\n")

    return normalize_exit_code(result.exit_code)


def emit_error_result(
    exc: BaseException,
    *,
    as_json: bool,
    op_id: str | None = None,
    read_only: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Convert an exception into a unified mindie.result/1 envelope (LOCK_DEFERRED != unknown)."""
    from mindie_agent.core.observability import generate_op_id
    from mindie_agent.core.result import build_error_result

    resolved_op_id = op_id or generate_op_id()
    result = build_error_result(exc, op_id=resolved_op_id)
    return emit_tool_result(result, as_json=as_json, read_only=read_only, stdout=stdout, stderr=stderr)


def parse_with_exit_guard(parser: argparse.ArgumentParser, argv: Sequence[str]) -> argparse.Namespace | int:
    """Convert argparse SystemExit into a command return code."""
    try:
        return parser.parse_args(argv)
    except SystemExit as exc:
        code = cast(object, exc.code)
        return normalize_exit_code(code) if code is None or isinstance(code, int) else EXIT_USAGE_ERROR


def emit_raw_json(
    value: object, *, stdout: TextIO | None = None, indent: int | None = None,
    ensure_ascii: bool = False, allow_nan: bool = False, flush: bool = False,
) -> None:
    """Write a raw JSON report with a final newline."""
    out = sys.stdout if stdout is None else stdout
    text = json.dumps(
        to_json_compatible(value), indent=indent, ensure_ascii=ensure_ascii,
        allow_nan=allow_nan, separators=(",", ":") if indent is None else None,
    )
    out.write(text + "\n")
    if flush:
        out.flush()


def write_parser_schema(
    parser: argparse.ArgumentParser, *, stdout: TextIO | None = None,
    overrides: Mapping[str, object] | None = None,
) -> None:
    schema = build_parser_schema(parser)
    if overrides is not None:
        schema.update(overrides)
    emit_raw_json(schema, stdout=stdout)


def format_decimal_6(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.6f}"


def truncate_utf8(text: str, max_bytes: int, *, suffix: str = "...", strip_newline: bool = False) -> str:
    """Cap UTF-8 bytes while keeping the retained prefix and suffix well-formed."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")
    if strip_newline:
        text = text.rstrip("\r\n")
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return raw.decode("utf-8")
    ending = suffix.encode("utf-8", errors="replace")[:max_bytes].decode("utf-8", errors="ignore")
    prefix_size = max_bytes - len(ending.encode("utf-8"))
    return raw[:prefix_size].decode("utf-8", errors="ignore") + ending
