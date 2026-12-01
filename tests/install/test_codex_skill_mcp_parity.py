# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the generated Codex skill against the live MCP server.

[Role] Exercise the Codex MCP launch arguments and JSON-RPC stdio handshake.
[Invariants] The skill documents exactly the exposed remote and knowledge tool names.
[Timeouts & Locks] The owned subprocess has a 10-second deadline.
[Side-Effect Policy] Use isolated test paths and query tool metadata only.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install.plugins_gen import CODEX_MCP_SERVER_KEY

REPO_ROOT = Path(__file__).resolve().parents[2]
CODEX_PLUGIN = REPO_ROOT / "plugins/generated/codex/plugins/mindie-agent"
TOOL_PREFIXES = ("remote_", "kb_")


@pytest.mark.tier1
def test_codex_skill_tools_match_live_mcp_stdio(tmp_path: Path) -> None:
    skill = (CODEX_PLUGIN / "skills/mindie-agent/SKILL.md").read_text(encoding="utf-8")
    documented = {
        name for name in re.findall(r"`(\w+)`", skill) if name.startswith(TOOL_PREFIXES)
    }
    assert {"remote_exec_command", "remote_write_stdin"} <= documented

    manifest = json.loads((CODEX_PLUGIN / ".mcp.json").read_text(encoding="utf-8"))
    launch = manifest["mcpServers"][CODEX_MCP_SERVER_KEY]
    protocol_version = "2025-11-25"
    requests = (
        {
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "skill-parity-test", "version": "1"},
            },
        },
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
    )
    stdin = "".join(json.dumps({"jsonrpc": "2.0", **request}) + "\n" for request in requests)
    process = run_owned(
        ProcessSpec(
            (sys.executable, "-B", "-m", "mindie_agent", *launch["args"]),
            Deadline.from_timeout(10),
            cwd=REPO_ROOT,
            env_unset=tuple(
                name for name in os.environ if name.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_"))
            ),
            env_overrides=(
                *launch["env"].items(),
                ("MINDIE_CONFIG_HOME", str(tmp_path / "config")),
                ("MINDIE_DATA_HOME", str(tmp_path / "data")),
                ("MINDIE_DISABLE_UPDATE_CHECK", "1"),
                ("MINDIE_OFFLINE", "1"),
            ),
            stdin_bytes=stdin.encode("utf-8"),
        )
    )
    assert (process.outcome, process.exit_code) == (OutcomeState.SUCCEEDED, ExitCode.OK), process

    responses = [json.loads(line) for line in process.stdout.splitlines()]
    assert [response["id"] for response in responses] == [1, 2], responses
    assert all(response["jsonrpc"] == "2.0" and "error" not in response for response in responses), responses
    initialized, listed = (response["result"] for response in responses)
    assert initialized["protocolVersion"] == protocol_version
    assert initialized["serverInfo"]["hostId"] == "codex"
    assert initialized["serverInfo"]["adapterFamily"] == "codex"

    exposed = {
        tool["name"] for tool in listed["tools"] if tool["name"].startswith(TOOL_PREFIXES)
    }
    assert documented == exposed, (
        f"Missing from tools/list: {sorted(documented - exposed)}; "
        f"missing from Codex SKILL.md: {sorted(exposed - documented)}"
    )
