# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI entrypoint for `python -m mindie_agent.mcp` and `mindie-agent mcp [serve]`.

[Role] Isolate MCP protocol stdio streams via core.observability.protocol_streams() as the
first action on server launch, parse the `mcp serve` arguments, and emit structured
single-line `mindie-startup-error/1` JSON to diagnostic stderr on pre-loop startup faults.
MCPStdioServer owns the protocol stream.
[Invariants]
- Exposes main(argv=None) -> int (aliases: run, run_cli).
- Zero bytes ever written to protocol stdout on startup errors or stray library prints.
- Opt-in `--surface workflow` uses the server's default handler with zero static
  `mindie_agent.workflows` imports.
[Timeouts & Locks] Delegates .inuse lease and pool shutdown to MCPStdioServer.serve().
[Side-Effect Policy] Redirects fd 1 to stderr via protocol_streams() on server launch.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Literal, TextIO

from mindie_agent.core.api import (
    DrvFSUnsupportedError,
    ExitCode,
    PreconditionError,
    StartupErrorEnvelope,
    StateCorruptError,
    current_platform,
    protocol_streams,
    record_degraded,
    runtime_version_info,
)
from mindie_agent.mcp.host_detect import (
    VALID_EXPLICIT_HOSTS,
    VALID_SURFACES,
    parse_explicit_host,
    parse_surface,
)

__all__ = (
    "main",
    "run",
    "run_cli",
    "build_parser",
)

_StartupCode = Literal[
    "RUNTIME_MISSING",
    "DRVFS_UNSUPPORTED",
    "PROBE_FAILED",
    "CONFIG_CORRUPT",
    "PERMISSION_DENIED",
    "GENERATION_LEASE_UNAVAILABLE",
]


class _SilentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser raising ValueError instead of printing to stdout/stderr or exiting."""

    def error(self, message: str) -> None:
        raise ValueError(message)


def _emit_startup_error(
    err_stream: TextIO,
    *,
    error_code: _StartupCode,
    message: str,
    remediation: str,
) -> None:
    active_gen: str | None = None
    try:
        active_gen = runtime_version_info().active_slot_id
    except TimeoutError:
        raise
    except (OSError, StateCorruptError, UnicodeError):
        active_gen = None
    env = StartupErrorEnvelope(
        error_code=error_code,  # type: ignore[arg-type]  # MCP also reports generation lease failure.
        message=message,
        remediation=remediation,
        active_generation=active_gen,
        platform=current_platform(),
    )
    err_stream.write(env.to_json_line() + "\n")
    err_stream.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = _SilentArgumentParser(prog="mindie-agent mcp", description="Run the MindIE-Agent MCP stdio gateway.")
    parser.add_argument("command", nargs="?", choices=("serve",), help="Serve tools over stdio.")
    parser.add_argument("--host", help=f"Explicit host ID ({', '.join(sorted(VALID_EXPLICIT_HOSTS))}).")
    parser.add_argument(
        "--surface", default="all",
        help=f"Tool surface ({', '.join(sorted(VALID_SURFACES))}). Use commas to combine surfaces.",
    )
    parser.add_argument("--schema", action="store_true", help="Emit the CLI schema.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the MindIE-Agent MCP stdio gateway."""
    args = list(sys.argv[1:] if argv is None else argv)
    pre = args[:args.index("--")] if "--" in args else args
    parser = build_parser()
    if "--schema" in pre:
        from mindie_agent.core.cli_kit import write_parser_schema

        write_parser_schema(parser)
        return int(ExitCode.OK)
    if "-h" in pre or "--help" in pre:
        parser.print_help()
        return int(ExitCode.OK)

    streams = protocol_streams()
    try:
        ns = parser.parse_args(args)
        cli_host, surface = parse_explicit_host(ns.host), parse_surface(ns.surface)
    except ValueError as exc:
        _emit_startup_error(
            streams.diagnostic_err,
            error_code="CONFIG_CORRUPT",
            message=str(exc),
            remediation="Pass valid --host and --surface options; run `mindie-agent mcp --help`.",
        )
        return int(ExitCode.USAGE_ERROR)

    try:
        try:
            import importlib

            importlib.import_module("mindie_agent.diagnostics.ring").configure()
        except Exception as exc:
            record_degraded("MCP_DIAGNOSTICS_RING_INIT_FAILED", f"{type(exc).__name__}: {exc}")
        from mindie_agent.mcp.server import serve_stdio

        return serve_stdio(
            cli_host=cli_host,
            surface=surface,
            in_stream=getattr(streams.proto_in, "buffer", streams.proto_in),
            out_stream=getattr(streams.proto_out, "buffer", streams.proto_out),
        )
    except DrvFSUnsupportedError as exc:
        _emit_startup_error(
            streams.diagnostic_err,
            error_code="DRVFS_UNSUPPORTED",
            message=str(exc),
            remediation=exc.remediation,
        )
        return int(ExitCode.PRECONDITION_DENIED)
    except PreconditionError as exc:
        code = "GENERATION_LEASE_UNAVAILABLE" if exc.error_code == "GENERATION_LEASE_UNAVAILABLE" else "PROBE_FAILED"
        _emit_startup_error(
            streams.diagnostic_err, error_code=code, message=str(exc), remediation=exc.remediation,
        )
        return int(exc.exit_code)
    except PermissionError as exc:
        _emit_startup_error(
            streams.diagnostic_err,
            error_code="PERMISSION_DENIED",
            message=str(exc),
            remediation="Check filesystem permissions for MINDIE_DATA_HOME and runtime generation slot.",
        )
        return int(ExitCode.PRECONDITION_DENIED)
    except (ImportError, ModuleNotFoundError) as exc:
        _emit_startup_error(
            streams.diagnostic_err,
            error_code="RUNTIME_MISSING",
            message=str(exc),
            remediation="Reinstall or repair mindie-agent runtime via `mindie-agent doctor`.",
        )
        return int(ExitCode.PRECONDITION_DENIED)
    except KeyboardInterrupt:
        return int(ExitCode.CANCELLED)
    except Exception as exc:
        _emit_startup_error(
            streams.diagnostic_err,
            error_code="PROBE_FAILED",
            message=f"{type(exc).__name__}: {exc}",
            remediation="Run `mindie-agent doctor` to inspect runtime health.",
        )
        return int(ExitCode.PRECONDITION_DENIED)


run = main
run_cli = main

if __name__ == "__main__":
    raise SystemExit(main())
