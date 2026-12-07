# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check documented Sim command names and the public CLI ABI."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST_SAFETY_COMMANDS = {"solve", "sweep", "sla", "matrix", "export"}
PUBLIC_EXPORT_COMMANDS = {"report", "export", "export-xlsx"}
STDOUT_ONLY_COMMANDS = HOST_SAFETY_COMMANDS | {"compose", "report"}
UNIFIED_CODES = {0, 1, 2, 3, 4, 10, 11, 130}


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from mindie_agent.core.cli_kit import UNIFIED_EXIT_CODES, build_parser_schema, resolve_subparser
    from mindie_agent.sim.cli import parser

    content = (ROOT / "docs" / "cli-and-mcp.md").read_text(encoding="utf-8")
    row = next((line for line in content.splitlines() if line.startswith("| **Simulator**")), "")
    documented = set(re.findall(r"[a-z]+(?:-[a-z]+)*", row.split("`", 4)[3])) if row else set()
    root = parser()
    commands = set(build_parser_schema(root)["subcommands"])
    errors = []
    for command in sorted(HOST_SAFETY_COMMANDS | {"report", "compose", "predict"}):
        if command not in documented or command not in commands:
            errors.append(f"{command} must appear in the CLI and Simulator reference")
    for command in sorted(STDOUT_ONLY_COMMANDS | PUBLIC_EXPORT_COMMANDS):
        if command not in commands:
            errors.append(f"{command} is missing from the CLI")
            continue
        leaf = build_parser_schema(resolve_subparser(root, (command,)))
        options = {flag: option for option in leaf["options"] for flag in option["flags"]}
        if command in HOST_SAFETY_COMMANDS and not {"--budget-s", "--allow-slow-local"} <= options.keys():
            errors.append(f"{command} must expose the host safety flags")
        if command in STDOUT_ONLY_COMMANDS and "--stdout-only" not in options:
            errors.append(f"{command} must expose --stdout-only")
        if command in PUBLIC_EXPORT_COMMANDS and options.get("--lang", {}).get("default") != "both":
            errors.append(f"{command} must default to bilingual export")
        if "--prefix-hit-rate" in options:
            errors.append(f"{command} still exposes the retired scalar prefix flag")
    if UNIFIED_EXIT_CODES != UNIFIED_CODES:
        errors.append("The CLI exit-code ABI changed")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
