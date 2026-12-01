# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-binding MCP gateway and 5-family pure host adapters.

[Role] Lightweight lazy public facade exporting create_server and serve_stdio with zero
heavy imports at module load time.
[Invariants] Importing mindie_agent.mcp never imports remote, knowledge, or torch.
[Timeouts & Locks] None.
[Side-Effect Policy] Zero side effects on import.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MCPStdioServer": ("mindie_agent.mcp.server", "MCPStdioServer"),
    "MCPRouter": ("mindie_agent.mcp.router", "MCPRouter"),
    "create_server": ("mindie_agent.mcp.server", "create_server"),
    "get_adapter": ("mindie_agent.mcp.adapters", "get_adapter"),
    "resolve_host_session": ("mindie_agent.mcp.host_detect", "resolve_host_session"),
    "serve_stdio": ("mindie_agent.mcp.server", "serve_stdio"),
}

__all__: tuple[str, ...] = (
    "MCPRouter",
    "MCPStdioServer",
    "create_server",
    "get_adapter",
    "resolve_host_session",
    "serve_stdio",
)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        return getattr(importlib.import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
