# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check documented Sim command names and the public clean-sheet CLI ABI."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import NotRequired, TypedDict, cast

ROOT = Path(__file__).resolve().parents[2]
CANONICAL_COMMANDS = {
    "explain",
    "predict",
    "compare",
    "reconcile",
    "sweep",
    "catalog",
    "calibrate",
    "ceiling",
    "formula-score",
}
SCENARIO_INPUT_COMMANDS = {"explain", "predict", "compare", "reconcile", "sweep"}
HOST_SAFETY_COMMANDS = {"sweep", "ceiling"}
STDOUT_ONLY_COMMANDS = CANONICAL_COMMANDS
UNIFIED_OUTPUT_FLAGS = {"--format", "--out", "--json", "--stdout-only", "--schema"}
SCENARIO_INPUT_FLAGS = {"--from-script", "--model", "--hardware"}
EXPLAIN_REQUIRED_FLAGS = {"--against-trace", "--spec-field", "--kernel-id", "--bottleneck"}
FORMULA_REQUIRED_FLAGS = {"--formula-json", "--hardware", "--measured-us", "--tier"}
PREDICT_REQUIRED_FLAGS = {"--step", "--service"}
CLI_DOC_PATHS = (
    ROOT / "docs" / "cli-and-mcp.md",
    ROOT / "docs" / "cli-and-mcp.en.md",
)
UNIFIED_CODES = {0, 1, 2, 3, 4, 10, 11, 130}


class _Option(TypedDict):
    flags: list[str]
    default: NotRequired[object]


def _extract_documented_commands(doc_path: Path) -> set[str]:
    content = doc_path.read_text(encoding="utf-8")
    row = next((line for line in content.splitlines() if line.startswith("| **Simulator**")), "")
    if not row:
        return set()
    parts = row.split("`", 4)
    if len(parts) < 4:
        return set()
    return set(re.findall(r"[a-z]+(?:-[a-z]+)*", parts[3]))


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from mindie_agent.core.cli_kit import (
        UNIFIED_EXIT_CODES,
        build_parser_schema,
        resolve_subparser,
    )
    from mindie_agent.sim.cli import parser

    root = parser()
    commands = set(cast(list[str], build_parser_schema(root)["subcommands"]))
    errors: list[str] = []

    missing_cli = sorted(CANONICAL_COMMANDS - commands)
    extra_cli = sorted(commands - CANONICAL_COMMANDS)
    for command in missing_cli:
        errors.append(f"{command} is missing from the CLI")
    for command in extra_cli:
        errors.append(f"{command} is an undeclared subcommand in the CLI")

    for doc_path in CLI_DOC_PATHS:
        rel_doc = doc_path.relative_to(ROOT).as_posix()
        documented = _extract_documented_commands(doc_path)
        for command in sorted(CANONICAL_COMMANDS - documented):
            errors.append(f"{command} must appear in {rel_doc} Simulator reference")
        for command in sorted(documented - CANONICAL_COMMANDS):
            errors.append(f"stale command {command} must be removed from {rel_doc} Simulator reference")

    for command in sorted(CANONICAL_COMMANDS & commands):
        leaf = build_parser_schema(resolve_subparser(root, (command,)))
        rows = cast(list[_Option], leaf["options"])
        options = {flag: option for option in rows for flag in option["flags"]}
        if not options.keys() >= UNIFIED_OUTPUT_FLAGS:
            missing = sorted(UNIFIED_OUTPUT_FLAGS - options.keys())
            errors.append(f"{command} is missing unified output flags: {', '.join(missing)}")
        if "--format" not in options or options["--format"].get("default") != "text":
            errors.append(f"{command} must default --format to 'text'")
        if command in SCENARIO_INPUT_COMMANDS and not options.keys() >= SCENARIO_INPUT_FLAGS:
            missing = sorted(SCENARIO_INPUT_FLAGS - options.keys())
            errors.append(f"{command} is missing unified scenario input flags: {', '.join(missing)}")
        if command in HOST_SAFETY_COMMANDS and not options.keys() >= {"--budget-s", "--allow-slow-local"}:
            errors.append(f"{command} must expose the host safety flags")
        if command == "explain" and not options.keys() >= EXPLAIN_REQUIRED_FLAGS:
            missing = sorted(EXPLAIN_REQUIRED_FLAGS - options.keys())
            errors.append(f"explain is missing causal attribution flags: {', '.join(missing)}")
        if command == "formula-score" and not options.keys() >= FORMULA_REQUIRED_FLAGS:
            missing = sorted(FORMULA_REQUIRED_FLAGS - options.keys())
            errors.append(f"formula-score is missing kernel scoring flags: {', '.join(missing)}")
        if command == "predict" and not options.keys() >= PREDICT_REQUIRED_FLAGS:
            missing = sorted(PREDICT_REQUIRED_FLAGS - options.keys())
            errors.append(f"predict is missing step/service mode flags: {', '.join(missing)}")
        if "--prefix-hit-rate" in options:
            errors.append(f"{command} still exposes the retired scalar prefix flag")

    if UNIFIED_EXIT_CODES != UNIFIED_CODES:
        errors.append("The CLI exit-code ABI changed")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
