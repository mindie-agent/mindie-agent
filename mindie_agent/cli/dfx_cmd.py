# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read live DFX progress artifacts."""

from argparse import ArgumentParser


def _parser(parser_type: type[ArgumentParser]) -> ArgumentParser:
    parser = parser_type(prog="mindie dfx", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    status = subcommands.add_parser("status", help="Inspect progress, heartbeat and stall diagnosis")
    status.add_argument("--path", help="Path to status.json, its directory, or the output directory")
    status.add_argument("--tail", type=int, default=10, help="Number of recent progress events")
    status.add_argument("--json", action="store_true", help="Emit a JSON status object")
    return parser


def run(argv: list[str]) -> int:
    if argv in (["--help"], ["-h"], ["status", "--help"], ["status", "-h"]):
        _parser(ArgumentParser).parse_args(argv)
        return 0

    import os

    from mindie_agent.core.cli_kit import (
        AgentArgumentParser,
        InputPayloadError,
        emit_error_result,
        emit_raw_json,
        scan_cli_modes,
    )
    from mindie_agent.core.dfx_progress import inspect_run_status

    parser = _parser(AgentArgumentParser)
    args = parser.parse_args(argv)
    if args.tail < 0:
        parser.error("--tail must be non-negative")

    as_json = scan_cli_modes(argv)[0]
    try:
        result = inspect_run_status(args.path or os.environ.get("MINDIE_DFX_DIR") or ".", tail_events=args.tail)
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return emit_error_result(InputPayloadError(str(exc), error_code="DFX_STATUS_UNAVAILABLE"), as_json=as_json)
    if as_json:
        emit_raw_json(result, allow_nan=True)
        return 0
    total = result["items_total"] if result["items_total"] is not None else "?"
    print(f"{result['domain']}.{result['command']} {result['classification']} stage={result['stage']} "
          f"progress={result['items_done']}/{total} heartbeat_age_s={result['heartbeat_age_s']:.1f}")
    for text in (result["stall_diagnosis"], result["error_summary"], result["next_action"]):
        if text:
            print(text)
    for event in result["tail_events"]:
        print(f"{event['event']} {event['stage']} {event['current_item']}".rstrip())
    return 0
