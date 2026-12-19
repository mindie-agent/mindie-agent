# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ultra-thin fully lazy top-level CLI router for `mindie-agent` (`mindie`).

[Role] Route canonical subcommands and aliases via static string specs
with zero heavy top-level imports so `--version`/`--help` cold start stays <25ms and <18 MiB.
[Invariants]
- Top-level imports strictly limited to `importlib`, `os`, `sys` (never `json`/`argparse`/`pathlib`).
- Zero upward static imports into vertical subsystems (lazy `importlib.import_module` only on match).
- `mcp` skips stdio reconfiguration so raw protocol FDs remain untouched.
- `host`/`probe`/`container`/`lease` forward `[subcmd, *rest]` to `mindie_agent.coord.cli:main`.
- Lazily calls `diagnostics.ring.configure()` ONLY on operational subcommands (never on
  `--version`, `--help`, `doctor`, `diag trace|slow|status`, `workflow status|list|inspect`,
  `--dry-run`, or `--schema`).
[Timeouts & Locks] None; delegates to target vertical CLI.
[Side-Effect Policy] Zero disk/network/SQLite side effects on `--version`/`--help`/`--schema`/`doctor`/`--dry-run`/`workflow status|list|inspect`.
"""

from __future__ import annotations

import importlib
import os
import sys

__all__ = ("SUBCOMMAND_ROUTES", "main", "run_help", "run_version")

_DEFAULT_VERSION = "0.2.0"

# Exact static string dispatch table covering all canonical subcommands + aliases + `help`.
SUBCOMMAND_ROUTES: dict[str, str] = {
    # Subsystem 1: Lifecycle & health checks
    "install": "mindie_agent.install.cli:run_install",
    "uninstall": "mindie_agent.install.cli:run_uninstall_cli",
    "update": "mindie_agent.install.cli:run_update",
    "doctor": "mindie_agent.install.doctor:run_doctor",
    "sharing": "mindie_agent.install.cli:run_sharing",
    "version": "mindie_agent.cli.main:run_version",
    "help": "mindie_agent.cli.main:run_help",
    "guide": "mindie_agent.cli.guide:run",
    # Subsystem 2: Aggregated MCP gateway
    "mcp": "mindie_agent.mcp.__main__:main",
    # Subsystem 3: Remote operations
    "remote": "mindie_agent.remote.cli:run",
    # Subsystem 4: Daemonless cluster coordination & container provisioning
    "host": "mindie_agent.coord.cli:main",
    "probe": "mindie_agent.coord.cli:main",
    "container": "mindie_agent.coord.cli:main",
    "lease": "mindie_agent.coord.cli:main",
    # Subsystem 5: Knowledge governance
    "kb": "mindie_agent.knowledge.cli:main",
    "knowledge": "mindie_agent.knowledge.cli:main",
    # Subsystem 6: Diagnostics, shared preflight checks, zero-context debugger (L3 KB auto-match)
    "diag": "mindie_agent.diagnostics.cli:run_diag_cli",
    "dfx": "mindie_agent.cli.dfx_cmd:run",
    "diagnostics": "mindie_agent.diagnostics.cli:run_diag_cli",
    "check": "mindie_agent.check.cli:main",
    "dbg": "mindie_agent.cli.workflows:run_dbg_cli",
    "debug": "mindie_agent.cli.workflows:run_dbg_cli",
    "debugger": "mindie_agent.cli.workflows:run_dbg_cli",
    # Subsystem 7: Simulation / profiling bridges, scientific ledger & resumable workflows
    "sim": "mindie_agent.integrations.sim_adapter:run_cli",
    "kernel": "mindie_agent.cli.kernel:run",
    "profiler": "mindie_agent.integrations.profiler_adapter:run_cli",
    "prof": "mindie_agent.integrations.profiler_adapter:run_cli",
    "exp": "mindie_agent.cli.workflows:run_exp_cli",
    "workflow": "mindie_agent.workflows.cli:main",
    "wf": "mindie_agent.workflows.cli:main",
}

_CANONICAL_ALIAS_MAP: dict[str, str] = {
    "prof": "profiler",
    "wf": "workflow",
    "debug": "dbg",
    "debugger": "dbg",
    "diagnostics": "diag",
    "knowledge": "kb",
}

_PREFIX_PASSTHROUGH_SUBCOMMANDS: frozenset[str] = frozenset(
    {"host", "probe", "container", "lease"}
)
_RAW_STDIO_SUBCOMMANDS: frozenset[str] = frozenset({"mcp"})
_ROUTED_SCHEMA_SUBCOMMANDS = frozenset(
    {"install", "uninstall", "update", "sharing", "doctor", "remote", "guide", "kernel"}
)
_PARSER_ROUTES = {
    "install": "mindie_agent.install.cli:_build_install_parser",
    "uninstall": "mindie_agent.install.cli:_build_uninstall_parser",
    "update": "mindie_agent.install.cli:_build_update_parser",
    "sharing": "mindie_agent.install.cli:_build_sharing_parser",
    "doctor": "mindie_agent.install.doctor:build_doctor_parser",
    "remote": "mindie_agent.remote.cli:_build_parser",
    "guide": "mindie_agent.cli.guide:_build_guide_parser",
    "kernel": "mindie_agent.cli.kernel:parser",
    "sim": "mindie_agent.sim.cli:parser",
    "profiler": "mindie_agent.profiler.cli.main:_root_parser",
    **dict.fromkeys(_PREFIX_PASSTHROUGH_SUBCOMMANDS, "mindie_agent.coord.cli:build_coord_parser"),
}
_JSON_GUARD_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "install",
        "uninstall",
        "update",
        "sharing",
        "doctor",
        "remote",
        "guide",
        "kernel",
        "sim",
        "profiler",
        "prof",
        "host",
        "probe",
        "container",
        "lease",
    }
)
_READONLY_WORKFLOW_SUBCOMMANDS: frozenset[str] = frozenset({"status", "list", "inspect"})
_NON_OPERATIONAL_FLAGS: frozenset[str] = frozenset({"--help", "-h", "--schema", "--dry-run", "--stdout-only"})
_SIM_FAST_SUBCOMMANDS: frozenset[str] = frozenset(
    {"explain", "predict", "compare", "reconcile", "sweep", "catalog", "calibrate", "ceiling", "formula-score"}
)

_HELP_TEXT = """usage: mindie-agent <command> [args...]

MindIE-Agent Ascend NPU engineering CLI.

commands:
  install     Install or configure host integration shims
  uninstall   Remove host integration shims and optional local runtime state
  update      Update runtime generations atomically
  doctor      Read-only environment and fleet health check
  sharing     Manage outbound diagnostics/knowledge sharing consent
  mcp         Run aggregated MCP gateway (`mcp serve`)
  remote      Remote SSH auth, probe, artifacts, and validation
  host        Manage Ascend hosts (`add|list|show|remove|mesh`)
  probe       Probe cluster NPU/HBM capacity
  container   Manage Ascend containers (`create|bind|unbind|list|inspect|remove`)
  lease       Acquire and manage NPU/compile/gang leases
  kb          Ascend engineering knowledge corpus search, distillation, sync, and lint (alias: knowledge)
  kernel      Scaffold, check, build and verify Direct-ELF kernels
  dfx         Inspect live progress artifacts for long-running simulation and profiling jobs
  diag        Zero-daemon diagnostics, health bundles, and trace inspection (alias: diagnostics)
  check       Preflight checkpoint and environment checks
  dbg         Zero-device-context Ascend fault triage and numerical precision tools (aliases: debug, debugger)
  sim         Causal Ascend NPU performance simulator, counterfactual comparator, and trace reconciler
  profiler    Remote Ascend NPU profiler, operator benchmarker, and trace analyzer (alias: prof)
  exp         Scientific experiment ledger with paired A/B evaluation gates
  workflow    Resumable hardware stack calibration workflow (calibrate-stack) (alias: wf)
  guide       Progressive on-demand tool guides for optimization workers (`list|show <topic>`)
  version     Print mindie-agent version (--version, -V)
  help        Show this help message (--help, -h)
"""

_VERSION_SCHEMA_JSON = (
    '{"schema":"mindie-cli-schema/1","command":"mindie-agent version",'
    '"description":"Print mindie-agent version (--version, -V).",'
    '"options":[{"dest":"as_json","type":"boolean","required":false,'
    '"help":"Emit canonical 15-key mindie.result/1 JSON.","name":"--json","flags":["--json"]}],'
    '"positionals":[],"subcommands":[],"exit_codes":[0,1,2,3,4,10,11,130]}\n'
)

_HELP_SCHEMA_JSON = (
    '{"schema":"mindie-cli-schema/1","command":"mindie-agent help",'
    '"description":"Show CLI help (--help, -h).",'
    '"options":[{"dest":"as_json","type":"boolean","required":false,'
    '"help":"Emit JSON errors if invalid arguments are supplied.","name":"--json","flags":["--json"]}],'
    '"positionals":[{"dest":"command","type":"string","required":false,'
    '"help":"Optional subcommand name.","name":"command"}],'
    '"subcommands":[],"exit_codes":[0,1,2,3,4,10,11,130]}\n'
)

_ROOT_SCHEMA_JSON = (
    '{"schema":"mindie-cli-schema/1","command":"mindie-agent",'
    '"description":"MindIE-Agent Ascend NPU engineering CLI.",'
    '"options":['
    '{"dest":"help","type":"boolean","required":false,"help":"Show CLI help and exit.","name":"--help","flags":["-h","--help"]},'
    '{"dest":"version","type":"boolean","required":false,"help":"Print mindie-agent version and exit.","name":"--version","flags":["-V","--version"]},'
    '{"dest":"schema","type":"boolean","required":false,"help":"Emit unified mindie-cli-schema/1 JSON and exit.","name":"--schema","flags":["--schema"]},'
    '{"dest":"as_json","type":"boolean","required":false,"help":"Emit canonical 15-key mindie.result/1 JSON.","name":"--json","flags":["--json"]}'
    '],'
    '"positionals":[{"dest":"command","type":"string","required":false,'
    '"help":"Canonical subcommand name.","name":"command"}],'
    '"subcommands":["check","container","dbg","dfx","diag","doctor","exp","guide","help","host","install",'
    '"kb","kernel","lease","mcp","probe","profiler","remote","sharing","sim","uninstall",'
    '"update","version","workflow"],'
    '"exit_codes":[0,1,2,3,4,10,11,130]}\n'
)


def _cold_args_before_separator(args: list[str]) -> list[str]:
    if "--" in args:
        return args[: args.index("--")]
    return args


def _cold_json_mode(pre: list[str]) -> bool:
    if "--json" in pre:
        return True
    return os.environ.get("MINDIE_OUTPUT_FORMAT", "").strip().lower() == "json"


def _json_escape(text: str) -> str:
    # Keep version/help independent of the json module at cold start.
    return "".join(
        f"\\u{ord(char):04x}" if ord(char) < 0x20 or 0xD800 <= ord(char) <= 0xDFFF
        else "\\" + char if char in ('"', "\\") else char
        for char in text
    )


def _emit_builtin_usage_error(cmd: str, bad_tokens: list[str], *, as_json: bool) -> int:
    msg = f"Unrecognized arguments for '{cmd}': {' '.join(bad_tokens)}"
    remed = f"Run 'mindie-agent {cmd} --schema'."
    if as_json:
        op_id = f"op_{os.urandom(6).hex()}"
        field = _json_escape(bad_tokens[0] if bad_tokens else "arguments")
        esc_msg = _json_escape(msg)
        esc_rem = _json_escape(remed)
        esc_cmd = _json_escape(cmd)
        sys.stdout.write(
            '{"schema":"mindie.result/1","outcome":"failed",'
            f'"op_id":"{op_id}","submission":"not_sent","is_error":true,"exit_code":2,'
            '"payload":null,"spill":null,"error_code":"INVALID_ARGUMENTS",'
            f'"message":"{esc_msg}","remediation":"{esc_rem}",'
            f'"input_repair":[{{"field":"{field}","problem":"{esc_msg}",'
            f'"expected":"--json, --schema, --help","suggestion":"{esc_rem}",'
            f'"example":"mindie-agent {esc_cmd} --schema"}}],'
            '"reportable":false,"receipt_unconfirmed":false,"receipt_warning":null,'
            '"degraded":false,"degraded_reasons":[],"effect_state":"not_applied",'
            f'"original_error":"{esc_msg}","native_escape_hint":null,'
            '"reconcile_command":null,"retryable":false}\n'
        )
        return 2
    sys.stderr.write(f"mindie-agent {cmd}: {msg}\n{remed}\n")
    return 2


def _configure_cold_stdio() -> None:
    """Configure cold-path UTF-8 stdio for PowerShell 5.1."""
    os.environ.setdefault("PYTHONUTF8", "1")
    for name, stream in (("stdin", sys.stdin), ("stdout", sys.stdout), ("stderr", sys.stderr)):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except TimeoutError:
                raise
            except (AttributeError, OSError, ValueError) as exc:
                import warnings

                warnings.warn(
                    f"stdio_reconfigure_failed ({name}): {type(exc).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )


def _package_version() -> str:
    pkg = sys.modules.get("mindie_agent")
    version = getattr(pkg, "__version__", None)
    if isinstance(version, str) and version:
        return version
    return _DEFAULT_VERSION


def run_version(argv: list[str] | None = None) -> int:
    """Zero-heavy-import version handler (`--version`, `-V`, `version`)."""
    args = [] if argv is None else list(argv)
    pre = _cold_args_before_separator(args)
    if "--schema" in pre:
        sys.stdout.write(_VERSION_SCHEMA_JSON)
        return 0
    if "-h" in pre or "--help" in pre:
        sys.stdout.write("usage: mindie-agent version [--json] [--schema]\n")
        return 0

    as_json = _cold_json_mode(pre)
    unknown = [tok for tok in args if tok not in ("--json", "--version", "-V")]
    if unknown:
        return _emit_builtin_usage_error("version", unknown, as_json=as_json)

    ver = _package_version()
    if as_json:
        op_id = f"op_{os.urandom(6).hex()}"
        esc_ver = _json_escape(ver)
        sys.stdout.write(
            '{"schema":"mindie.result/1","outcome":"succeeded",'
            f'"op_id":"{op_id}","submission":"not_sent","is_error":false,"exit_code":0,'
            f'"payload":{{"version":"{esc_ver}"}},"spill":null,"error_code":null,'
            '"message":null,"remediation":null,"input_repair":[],'
            '"reportable":false,"receipt_unconfirmed":false,"receipt_warning":null,'
            '"degraded":false,"degraded_reasons":[],"effect_state":"not_applied",'
            '"original_error":null,"native_escape_hint":null,'
            '"reconcile_command":null,"retryable":false}\n'
        )
        return 0
    sys.stdout.write(f"mindie-agent {ver}\n")
    return 0


def run_help(argv: list[str] | None = None) -> int:
    """Zero-heavy-import help handler (`--help`, `-h`, `help`)."""
    args = [] if argv is None else list(argv)
    pre = _cold_args_before_separator(args)
    if "--schema" in pre:
        sys.stdout.write(_HELP_SCHEMA_JSON)
        return 0

    as_json = _cold_json_mode(pre)
    unknown_flags = [tok for tok in pre if tok.startswith("-") and tok not in ("-h", "--help", "--json")]
    if unknown_flags:
        return _emit_builtin_usage_error("help", unknown_flags, as_json=as_json)

    positional = [tok for tok in pre if not tok.startswith("-")]
    if positional:
        target = positional[0]
        if target == "version":
            return run_version(["--help"])
        if target in SUBCOMMAND_ROUTES and target != "help":
            return _dispatch_subcommand(target, [*positional[1:], "--help", *(["--json"] if as_json and target not in _RAW_STDIO_SUBCOMMANDS else [])])
        if target not in SUBCOMMAND_ROUTES:
            return _emit_builtin_usage_error("help", positional, as_json=as_json)
    sys.stdout.write(_HELP_TEXT)
    return 0


def _resolve_target(route_spec: str) -> object:
    mod_path, _, attr_name = route_spec.partition(":")
    if not mod_path or not attr_name:
        raise RuntimeError(f"Malformed CLI route spec: {route_spec!r}")
    module = importlib.import_module(mod_path)
    return getattr(module, attr_name)


def _is_operational(subcmd: str, pre: list[str]) -> bool:
    canon = _CANONICAL_ALIAS_MAP.get(subcmd, subcmd)
    if canon in ("version", "help", "guide", "doctor", "dfx", "diag", "mcp"):
        return False
    if any(tok in _NON_OPERATIONAL_FLAGS for tok in pre):
        return False
    leaf = next((tok for tok in pre if not tok.startswith("-")), "")
    if canon == "sim" and leaf in {"catalog"}:
        return False
    if canon == "profiler" and leaf in {"doctor", "version"}:
        return False
    return not (canon == "workflow" and (not leaf or leaf in _READONLY_WORKFLOW_SUBCOMMANDS))


def _resolve_binding(subcmd: str, route_spec: str, *, parser: bool = False):
    from mindie_agent.core.outcome import PreconditionError

    role = "parser" if parser else "handler"
    code = "UNINSTALL_UNAVAILABLE" if subcmd == "uninstall" else "CLI_BINDING_UNAVAILABLE"
    message = f"The {subcmd!r} command {role} is unavailable in this installation."
    remediation = "Repair or upgrade mindie-agent."
    try:
        target = _resolve_target(route_spec)
    except (AttributeError, ImportError) as exc:
        raise PreconditionError(code, message, remediation) from exc
    if not callable(target):
        raise PreconditionError(code, message, remediation)
    return target


def _live_parser(subcmd: str, argv: list[str]):
    from mindie_agent.core.cli_kit import resolve_subparser

    canon = _CANONICAL_ALIAS_MAP.get(subcmd, subcmd)
    parser = _resolve_binding(canon, _PARSER_ROUTES[canon], parser=True)()
    return resolve_subparser(parser, argv)


def _validate_handler_result(subcmd: str, result: object) -> int:
    from mindie_agent.core.outcome import ExitCode, MindieCoreError, normalize_exit_code

    if not isinstance(result, int) or isinstance(result, bool):
        raise MindieCoreError(
            f"CLI handler for {subcmd!r} returned {type(result).__name__}; expected an explicit integer exit code.",
            error_code="CLI_HANDLER_RESULT_INVALID",
            exit_code=ExitCode.RUNTIME_ERROR,
        )
    return normalize_exit_code(result)


def _invoke_handler(subcmd: str, handler, forward_argv: list[str]) -> int:
    try:
        if subcmd == "exp" and _is_operational(subcmd, _cold_args_before_separator(forward_argv)):
            from mindie_agent.exp.ledger import bind_device_verifier
            from mindie_agent.integrations.kernel_bridge import verify_device_runs

            with bind_device_verifier(verify_device_runs):
                result = handler(forward_argv)
        else:
            result = handler(forward_argv)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            sys.stderr.write(f"{exc.code}\n")
            return 1
        result = exc.code
    return _validate_handler_result(subcmd, result)


_WIN32_HELP_PUNCTUATION: tuple[tuple[str, str], ...] = (
    ("\u2014", "--"),
    ("\u2013", "-"),
    ("\u2011", "-"),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2026", "..."),
    ("\u00b7", "."),
    ("\u2192", "->"),
    ("\u2264", "<="),
    ("\u2265", ">="),
    ("\u00d7", "x"),
)


def _normalize_win32_help_text(text: str) -> str:
    for src, dst in _WIN32_HELP_PUNCTUATION:
        if src in text:
            text = text.replace(src, dst)
    return text


def _invoke_with_win32_help_ascii(subcmd: str, handler, forward_argv: list[str]) -> int:
    """Keep human `--help` output free of CP936-breaking typographic punctuation on Windows."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    buf_out, buf_err = StringIO(), StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = _invoke_handler(subcmd, handler, forward_argv)
    out_text, err_text = buf_out.getvalue(), buf_err.getvalue()
    if out_text:
        sys.stdout.write(_normalize_win32_help_text(out_text))
    if err_text:
        sys.stderr.write(_normalize_win32_help_text(err_text))
    return rc


def _invoke_with_json_guard(subcmd: str, handler, forward_argv: list[str]) -> int:
    """Capture legacy argparse/coord output and emit canonical JSON for usage errors."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    buf_out, buf_err = StringIO(), StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = _invoke_handler(subcmd, handler, forward_argv)

    out_text, err_text = buf_out.getvalue(), buf_err.getvalue()
    if rc == 2 and '"mindie.result/1"' not in out_text:
        wf = importlib.import_module("mindie_agent.cli.workflows")
        return wf.wrap_json_cli_error(_live_parser(subcmd, forward_argv), rc, out_text, err_text)
    if out_text:
        sys.stdout.write(out_text)
    if err_text:
        sys.stderr.write(err_text)
    return rc


def _persist_dispatch_trace(snapshot) -> None:
    from contextlib import redirect_stderr
    from io import StringIO
    from logging import getLogger

    from mindie_agent.core.outcome import ExitCode
    from mindie_agent.diagnostics.ring import _trace_sink

    if snapshot.surface != "cli":
        _trace_sink(snapshot)
    elif snapshot.error_code != ExitCode.USAGE_ERROR.name:
        # Contain warnings from the best-effort ring flush, leaving handler stderr alone.
        try:
            with redirect_stderr(StringIO()):
                _trace_sink(snapshot)
        except TimeoutError:
            getLogger(__name__).debug("CLI trace persistence exceeded its time budget")


def _invoke_with_trace(subcmd: str, invoke, handler, argv: list[str]) -> int:
    from enum import StrEnum
    from functools import partial

    from mindie_agent.core.observability import (
        phase_timer,
        register_trace_sink,
        set_trace_outcome,
        trace_operation,
    )
    from mindie_agent.core.outcome import ExitCode, MindieCoreError, OutcomeState

    class ParsedDispatch(StrEnum):
        SIM = "sim"

    def configure_dispatch() -> None:
        from mindie_agent.diagnostics.ring import configure

        configure()
        register_trace_sink(_persist_dispatch_trace)

    command = _CANONICAL_ALIAS_MAP.get(subcmd, subcmd)
    if command == ParsedDispatch.SIM:
        # Sim validates argv before preflight. Skip all ring setup on
        # usage errors while tracing the entire operational dispatch.
        handler = partial(handler, on_dispatch=configure_dispatch)
    else:
        configure_dispatch()
    with trace_operation(command, surface="cli"), phase_timer("dispatch_ms"):
        try:
            rc = invoke(subcmd, handler, argv)
        except (MindieCoreError, ValueError) as exc:
            if isinstance(exc, ValueError) or exc.exit_code == ExitCode.USAGE_ERROR:
                set_trace_outcome(OutcomeState.FAILED, error_code=ExitCode.USAGE_ERROR.name)
            raise
        outcome = {
            ExitCode.OK: OutcomeState.SUCCEEDED,
            ExitCode.UNCERTAIN: OutcomeState.UNKNOWN,
        }.get(rc, OutcomeState.FAILED)
        set_trace_outcome(outcome, error_code=ExitCode.USAGE_ERROR.name if rc == ExitCode.USAGE_ERROR else None)
        return rc


def _configure_stdio_utf8() -> None:
    """Force UTF-8 stdio on operational subcommands without eagerly loading core.cli_kit."""
    from io import TextIOWrapper

    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except TimeoutError:
                raise
            except (AttributeError, OSError, ValueError) as exc:
                from mindie_agent.core.observability import record_degraded

                record_degraded(
                    "stdio_reconfigure_failed",
                    f"{type(exc).__name__} (errno={exc.errno if isinstance(exc, OSError) else None})",
                )
                continue


def _dispatch_subcommand(subcmd: str, rest: list[str], *, standalone: bool = False) -> int:
    if subcmd == "version":
        return run_version(rest)
    if subcmd == "help":
        return run_help(rest)

    pre = _cold_args_before_separator(rest)
    raw_stdio = subcmd in _RAW_STDIO_SUBCOMMANDS
    as_json = (not raw_stdio) and _cold_json_mode(pre)
    as_schema = "--schema" in pre
    route_spec = SUBCOMMAND_ROUTES[subcmd]
    if subcmd in {"prof", "profiler"} and all(token in {"--help", "-h", "--schema", "--json"} for token in rest):
        route_spec = "mindie_agent.profiler.cli.main:run_cli"
    elif (
        subcmd == "sim"
        and (not rest or as_schema or "-h" in pre or "--help" in pre)
        and not any(tok in {"--target", "--force-local"} or tok.startswith("--target=") for tok in pre)
    ):
        first_pos = next((tok for tok in pre if not tok.startswith("-")), None)
        if first_pos is None or first_pos in _SIM_FAST_SUBCOMMANDS:
            route_spec = "mindie_agent.sim.cli:run_cli"
    forward_argv = [subcmd, *rest] if subcmd in _PREFIX_PASSTHROUGH_SUBCOMMANDS else rest

    try:
        handler = _resolve_binding(subcmd, route_spec)
        if standalone and route_spec == SUBCOMMAND_ROUTES["sim"]:
            from functools import partial

            # Both traced and --stdout-only invocations own this process.
            handler = partial(handler, standalone=True)
        if as_schema and subcmd in _ROUTED_SCHEMA_SUBCOMMANDS:
            from mindie_agent.core.cli_kit import write_parser_schema

            write_parser_schema(_live_parser(subcmd, forward_argv))
            return 0
        if subcmd == "uninstall":
            _resolve_binding(subcmd, _PARSER_ROUTES[subcmd], parser=True)
        invoke = _invoke_handler
        is_help_request = "-h" in pre or "--help" in pre
        if as_json and subcmd in _JSON_GUARD_SUBCOMMANDS and not (is_help_request or "--schema" in pre):
            invoke = _invoke_with_json_guard
        elif sys.platform == "win32" and not as_json and not as_schema and not raw_stdio and is_help_request:
            invoke = _invoke_with_win32_help_ascii
        if not _is_operational(subcmd, pre):
            return invoke(subcmd, handler, forward_argv)
        return _invoke_with_trace(subcmd, invoke, handler, forward_argv)
    except KeyboardInterrupt:
        if as_json:
            from mindie_agent.core.cli_kit import emit_error_result

            return emit_error_result(KeyboardInterrupt(), as_json=True)
        sys.stderr.write("mindie-agent: interrupted\n")
        return 130
    except Exception as exc:
        from mindie_agent.core.cli_kit import emit_error_result

        return emit_error_result(exc, as_json=as_json)


def main(argv: list[str] | None = None) -> int:
    """Lazy top-level CLI entrypoint (`mindie-agent`)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:2] == ["coord", "lease"]:
        args = args[1:]
    first = args[0] if args else ""

    if first in ("", "--help", "-h", "help", "--version", "-V", "version", "--schema"):
        _configure_cold_stdio()
    elif first not in _RAW_STDIO_SUBCOMMANDS:
        _configure_stdio_utf8()

    if not args or first in ("--help", "-h"):
        return run_help(args[1:])
    if first in ("--version", "-V"):
        return run_version(args[1:])
    if first == "--schema":
        sys.stdout.write(_ROOT_SCHEMA_JSON)
        return 0

    if first in SUBCOMMAND_ROUTES:
        return _dispatch_subcommand(first, args[1:], standalone=argv is None)

    difflib_mod = importlib.import_module("difflib")
    all_commands = sorted(SUBCOMMAND_ROUTES)
    canonical_commands = sorted(k for k in SUBCOMMAND_ROUTES if k not in _CANONICAL_ALIAS_MAP)
    suggestions = difflib_mod.get_close_matches(first, all_commands, n=3, cutoff=0.5)
    hint_parts: list[str] = []
    if suggestions:
        hint_parts.append(f"Did you mean: {', '.join(suggestions)}?")
    hint_parts.append(f"Valid commands: {', '.join(canonical_commands)}.")
    hint_parts.append("Run 'mindie-agent --help' for usage.")
    remediation = " ".join(hint_parts)

    from mindie_agent.core.cli_kit import InputPayloadError, emit_error_result, scan_cli_modes

    if scan_cli_modes(args)[0]:
        from mindie_agent.core.result import InputRepairHint

        hint = InputRepairHint(
            field="command",
            problem=f"Unrecognized command: {first}",
            expected=", ".join(canonical_commands),
            suggestion=remediation,
            example=(f"mindie {suggestions[0]} --help" if suggestions else "mindie --help"),
        )
        err = InputPayloadError(
            f"Unrecognized command: {first}",
            error_code="UNKNOWN_COMMAND",
            remediation=remediation,
            input_repair=(hint,),
        )
        return emit_error_result(err, as_json=True)

    sys.stderr.write(f"mindie-agent: unrecognized command: {first}\n{remediation}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
else:
    from types import ModuleType

    # Importing the dispatcher also binds it as cli.main on the package.
    class _CallableMainModule(ModuleType):
        def __call__(self, argv: list[str] | None = None) -> int:
            return main(argv)

    _module = sys.modules[__name__]
    _module.__class__ = _CallableMainModule
