# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Progressive on-demand tool guides for optimization workers across all harnesses.

[Role] Keep the public Skill catalog minimal by serving detailed Bootstrap, Profiling,
Modeling, Open-Source Stack Discovery, Replay, and Verification tool recipes strictly on
demand via `mindie-agent guide`.
[Invariants] Pure stdlib + core CLI envelopes, zero disk writes, identical across all 8 hosts.
[Timeouts & Locks] None; local package resource reads only.
[Side-Effect Policy] Zero disk/network/SQLite writes.
"""

from __future__ import annotations

import os
from argparse import ArgumentParser
from pathlib import Path

__all__ = ("GUIDE_TOPICS", "list_guides", "load_guide", "run")

GUIDE_TOPICS: tuple[tuple[str, str], ...] = (
    ("bootstrap", "Autonomously discover host/stack, build honest workload/SLO/holdout harness, and capture Stock baseline."),
    ("profile", "Extract real hotspots, shapes, repeated chains, and callers from Ascend profiling DBs."),
    ("model", "Run three-layer silicon ceiling reconciliation and query Ascend engineering KB."),
    ("stack", "Locate open-source Ascend/CANN repos (ops, HCCL, IR, GE, Triton, vLLM) and build isolated overlays."),
    ("replay", "Build fast small-scale NPU/CPU microbenchmarks and subgraph replays before full serving."),
    ("verify", "Run fair SLO-constrained full-serving A/B, blind holdout accuracy, and combine verified winners."),
)

_GUIDE_MAP: dict[str, str] = dict(GUIDE_TOPICS)
_GUIDES_DIR = Path(__file__).resolve().parent.parent / "_guides"


def list_guides() -> list[dict[str, str]]:
    return [{"topic": topic, "summary": summary} for topic, summary in GUIDE_TOPICS]


def load_guide(topic: str) -> str:
    key = topic.strip().lower()
    if key not in _GUIDE_MAP:
        valid = ", ".join(_GUIDE_MAP)
        raise ValueError(f"Unknown guide topic '{topic}'. Available topics: {valid}")
    path = _GUIDES_DIR / f"{key}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Bundled guide missing: {path}")
    return path.read_text(encoding="utf-8")


def _build_guide_parser(parser_type: type[ArgumentParser] = ArgumentParser) -> ArgumentParser:
    parser = parser_type(
        prog="mindie-agent guide",
        description="Progressive on-demand tool guides for optimization workers.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="list",
        help="Action ('list', 'show') or a guide topic name (bootstrap, profile, model, stack, replay, verify).",
    )
    parser.add_argument(
        "topic",
        nargs="?",
        default=None,
        help="Guide topic when action is 'show' (bootstrap, profile, model, stack, replay, verify).",
    )
    parser.add_argument("--json", action="store_true", help="Emit canonical 15-key mindie.result/1 JSON.")
    parser.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 JSON and exit.")
    return parser


def _render_list(payload: dict[str, object]) -> str:
    topics = payload["topics"]
    assert isinstance(topics, list)
    return "".join(f"{item['topic']:<12} {item['summary']}\n" for item in topics)


def _render_show(payload: dict[str, object]) -> str:
    content = str(payload["content"])
    return content if content.endswith("\n") else content + "\n"


def run(argv: list[str]) -> int:
    if argv in (["--help"], ["-h"]):
        _build_guide_parser(ArgumentParser).parse_args(argv)
        return 0

    from mindie_agent.core.cli_kit import (
        AgentArgumentParser,
        InputPayloadError,
        emit_error_result,
        emit_tool_result,
        scan_cli_modes,
    )
    from mindie_agent.core.outcome import OutcomeState
    from mindie_agent.core.result import ToolResult

    as_json = scan_cli_modes(argv)[0]
    parser = _build_guide_parser(AgentArgumentParser)
    args = parser.parse_args(argv)

    action = str(args.action).strip().lower()
    if action == "list":
        if args.topic is not None:
            return emit_error_result(
                InputPayloadError(
                    f"Unexpected argument for 'guide list': {args.topic}",
                    error_code="INVALID_ARGUMENTS",
                    remediation="Run 'mindie-agent guide list' or 'mindie-agent guide show <topic>'.",
                ),
                as_json=as_json,
            )
        payload: dict[str, object] = {"topics": list_guides()}
        return emit_tool_result(
            ToolResult(
                outcome=OutcomeState.SUCCEEDED,
                op_id=f"op_{os.urandom(6).hex()}",
                payload=payload,
            ),
            as_json=as_json,
            text_renderer=_render_list,
            read_only=True,
        )

    topic = args.topic if action == "show" else args.action
    if not topic:
        return emit_error_result(
            InputPayloadError(
                "Missing guide topic name.",
                error_code="UNKNOWN_GUIDE_TOPIC",
                remediation="Run 'mindie-agent guide list' to see available topics.",
            ),
            as_json=as_json,
        )
    if action != "show" and args.topic is not None:
        return emit_error_result(
            InputPayloadError(
                f"Unexpected arguments for 'guide': {args.action} {args.topic}",
                error_code="INVALID_ARGUMENTS",
                remediation="Run 'mindie-agent guide show <topic>'.",
            ),
            as_json=as_json,
        )

    try:
        content = load_guide(str(topic))
    except (ValueError, FileNotFoundError) as exc:
        return emit_error_result(
            InputPayloadError(
                str(exc),
                error_code="UNKNOWN_GUIDE_TOPIC",
                remediation="Run 'mindie-agent guide list' to see valid topics.",
            ),
            as_json=as_json,
        )

    key = str(topic).strip().lower()
    show_payload: dict[str, object] = {
        "topic": key,
        "summary": _GUIDE_MAP[key],
        "content": content,
    }
    return emit_tool_result(
        ToolResult(
            outcome=OutcomeState.SUCCEEDED,
            op_id=f"op_{os.urandom(6).hex()}",
            payload=show_payload,
        ),
        as_json=as_json,
        text_renderer=_render_show,
        read_only=True,
    )
