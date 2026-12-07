# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI diagnostics for extension discovery.

[Role]
  Expose one-shot load/inspect commands shared by the sim and profiler
  frontends.  These are diagnostics; ordinary Python callers do not need a
  separate discover/inspect/activate sequence.

[Invariants]
  * Output is the same context description consumed by Python callers.
  * A missing/invalid source or unknown extension ID is a non-zero result.
  * Loading does not start simulation, read device state or write the profile.

[Timeouts & Locks]
  Delegates the bounded local reads to the loader; no lock or network.

[Side-Effect Policy]
  Reads explicit sources; writes only the requested output file.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack

from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    plain_json_object,
    project_json,
    wire_mapping,
)

from .delegated_schema import _require_record

if TYPE_CHECKING:
    from ..prediction.program.primitives import PrimitiveStore
    from ..primitives.schema import PrimitiveTable
    from ..public.contracts import ExtensionContext
    from ..schema.physical_mechanisms import StreamPlan
    from ..schema.step import CaseInput, ReplayOptions, StepRequest


class _StepOptions(TypedDict, total=False):
    replay: ReplayOptions
    primitives: PrimitiveStore | None
    primitive_table: PrimitiveTable | Literal[False] | None
    streams: tuple[StreamPlan, ...]


class _ExtensionArguments(Protocol):
    extension_path: list[str]
    extension_package: list[str]
    extension_entry_point: list[str]
    discover_installed: bool
    provider: str | None
    include_submission: bool


class _InspectArguments(Protocol):
    path: list[str]
    package: list[str]
    entry_point: list[str]
    discover_installed: bool
    action: str
    id: str
    output: str | None


def _emit(payload: dict[str, PlainJsonValue], output: str | None) -> int:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if output:
        path = Path(output).expanduser()
        path.write_text(rendered + "\n", encoding="utf-8")
        receipt: dict[str, str] = {"output": str(path), "status": "completed"}
        print(json.dumps(receipt))
    else:
        print(rendered)
    return 0


def _load_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--path", action="append", default=list[str](),
                        help="workspace directory or explicit mindie_ext.py")
    parser.add_argument("--package", action="append", default=list[str](),
                        help='installed distribution with mindie_agent.sim.extensions entry points')
    parser.add_argument("--entry-point", action="append", default=list[str](),
                        help="explicit module:factory entry point")
    parser.add_argument("--discover-installed", action="store_true",
                        help='load every installed mindie_agent.sim.extensions entry point')
    parser.add_argument("--output", "-o", help="write JSON here; otherwise print it")


def add_prediction_extension_arguments(parser: argparse.ArgumentParser) -> None:
    """Register extension sources separately from the case and call positionals."""
    parser.add_argument("--extension-path", "--extension", "--extensions", action="append", default=list[str](),
                        help="extension workspace or explicit mindie_ext.py")
    parser.add_argument("--extension-package", action="append", default=list[str](),
                        help="installed extension distribution")
    parser.add_argument("--extension-entry-point", action="append", default=list[str](),
                        help="explicit extension module:factory entry point")
    parser.add_argument("--discover-installed", action="store_true",
                        help="load installed mindie_agent.sim.extensions entry points")
    parser.add_argument("--provider", help="provider name or core")


def prediction_extension_context(args: argparse.Namespace) -> ExtensionContext:
    """Load one immutable context for dispatch through the public SDK."""
    from ..public.contracts import load_extensions

    options: _ExtensionArguments = args
    return load_extensions(
        paths=options.extension_path, packages=options.extension_package,
        entry_points=options.extension_entry_point, discover_installed=options.discover_installed,
    )


def evaluate_prediction_step(args: argparse.Namespace, case: CaseInput, request: StepRequest,
                             **options: Unpack[_StepOptions]) -> dict[str, PlainJsonValue]:
    from ..public.sdk import evaluate_step
    from ..schema.step import json_payload

    provider: str | None = args.provider
    return _require_record(json_payload(evaluate_step(
        case, request, extensions=prediction_extension_context(args), provider=provider, **options,
    )))


def evaluate_prediction_call(args: argparse.Namespace, case: CaseInput, declaration: dict[str, PlainJsonValue]) -> dict[str, PlainJsonValue]:
    from ..public.api import predict_call

    options: _ExtensionArguments = args
    payload = predict_call(
        case, declaration, include_submission=options.include_submission,
        extensions=prediction_extension_context(args), provider=options.provider,
    )
    return plain_json_object(wire_mapping(project_json(payload), "prediction_call_report"))


def _extensions_parser(prog: str) -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog=prog, description="Load once, then list or inspect the fixed context.",
        allow_abbrev=False)
    sub = root.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list", allow_abbrev=False)
    _load_arguments(listing)
    inspect = sub.add_parser("inspect", allow_abbrev=False)
    inspect.add_argument("id")
    _load_arguments(inspect)
    return root


def extensions_main(argv: Sequence[str] | None = None, *,
                    prog: str = "mindie sim extensions") -> int:
    from ..public.contracts import ExtensionNotLoaded, load_extensions
    from ..public.errors import ExtensionError

    args: _InspectArguments = _extensions_parser(prog).parse_args(argv)
    try:
        context = load_extensions(
            paths=args.path, packages=args.package,
            entry_points=args.entry_point,
            discover_installed=args.discover_installed,
        )
        extension_id = None
        if args.action == "inspect":
            extension_id = args.id
        payload: dict[str, PlainJsonValue] = context.describe(extension_id)
        if extension_id is not None:
            payload["inspection"] = {"id": extension_id}
        return _emit(payload, args.output)
    except ExtensionNotLoaded as exc:
        details: Mapping[str, PlainJsonValue] = exc.to_dict()
        failed: dict[str, PlainJsonValue] = {"status": "failed", "message": str(exc), **details}
        print(json.dumps(failed))
        return 2
    except TimeoutError:
        raise
    except (ExtensionError, OSError, ValueError) as exc:
        failure: dict[str, str] = {"status": "failed", "error": str(exc)}
        print(json.dumps(failure), file=sys.stderr)
        return 2
