# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic 3-layer runtime harness detection for Plan delta MCP sessions.

[Role] Resolve and freeze immutable ResolvedHostSession during MCP `initialize`:
  Layer 1: explicit CLI `--host <id>` (immune to upstream clientInfo renames)
  Layer 2: MCP `initialize.params.clientInfo.name` normalized signature table
  Layer 3: `canonical` fallback for unknown/third-party MCP clients.
[Invariants] Pure in-memory lookup (<0.1ms), zero I/O, zero mutable globals.
[Timeouts & Locks] None.
[Side-Effect Policy] Strictly read-only pure function.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from mindie_agent.mcp.api import (
    AdapterFamily,
    DialectVariant,
    ExplicitHostId,
    HostId,
    ResolutionSource,
    ResolvedHostSession,
    SurfaceMode,
)

__all__ = (
    "EXPLICIT_HOST_MAP",
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "VALID_EXPLICIT_HOSTS",
    "VALID_SURFACES",
    "normalize_protocol_version",
    "parse_explicit_host",
    "parse_surface",
    "resolve_host_session",
    "resolve_surface_flags",
    "surface_includes_workflow",
)

PROTOCOL_VERSION: str = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {
        "2024-11-05",
        "2025-03-26",
        "2025-06-18",
        "2025-11-25",
    }
)

EXPLICIT_HOST_MAP: Mapping[ExplicitHostId, tuple[AdapterFamily, DialectVariant]] = MappingProxyType(
    {
        "codex": ("codex", "codex"),
        "cc": ("claude_wb", "cc"),
        "wb": ("claude_wb", "wb"),
        "agy": ("agy", "agy"),
        "kimi": ("kimi", "kimi"),
        "oc": ("canonical", "opencode"),
        "dsh": ("canonical", "dsh"),
        "omp": ("canonical", "omp"),
        "zcode": ("claude_wb", "zcode"),
    }
)

VALID_EXPLICIT_HOSTS: frozenset[str] = frozenset(EXPLICIT_HOST_MAP.keys())
VALID_SURFACES: frozenset[str] = frozenset({"all", "remote", "kb", "workflow"})


def parse_explicit_host(raw: str | None) -> ExplicitHostId | None:
    """Validate and normalize CLI `--host <id>`; raise ValueError on unknown host."""
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in EXPLICIT_HOST_MAP:
        return norm  # type: ignore[return-value]
    allowed = ", ".join(sorted(EXPLICIT_HOST_MAP))
    raise ValueError(f"Unsupported --host {raw!r}; expected one of: {allowed}")


def resolve_surface_flags(raw: str | None) -> tuple[bool, bool, bool]:
    """Parse CLI `--surface` (single or comma-separated additive) into (has_kb, has_remote, has_workflow)."""
    if raw is None:
        return (True, True, False)
    norm = raw.strip().lower()
    if norm == "workflow-only":
        return (False, False, True)
    allowed = ", ".join(sorted(VALID_SURFACES))
    if not norm:
        raise ValueError(f"Unsupported --surface {raw!r}; expected one or more of: {allowed}")
    tokens = [tok.strip() for tok in norm.split(",")]
    if any(not tok or tok not in VALID_SURFACES for tok in tokens):
        raise ValueError(f"Unsupported --surface {raw!r}; expected one or more of: {allowed}")
    parts = set(tokens)
    has_kb = "kb" in parts or "all" in parts
    has_remote = "remote" in parts or "all" in parts
    has_workflow = "workflow" in parts
    return (has_kb, has_remote, has_workflow)


def parse_surface(raw: str | None) -> SurfaceMode:
    """Validate and normalize CLI `--surface` (e.g. `all`, `workflow`, `all,workflow`); raise ValueError otherwise."""
    has_kb, has_remote, has_workflow = resolve_surface_flags(raw)
    if has_kb and has_remote:
        return "all,workflow" if has_workflow else "all"
    if has_remote:
        return "remote,workflow" if has_workflow else "remote"
    if has_kb:
        return "kb,workflow" if has_workflow else "kb"
    return "workflow"


def surface_includes_workflow(surface: str | None) -> bool:
    """Return True when the surface specification exposes `mindie_workflow`."""
    return resolve_surface_flags(surface)[2]


def normalize_protocol_version(requested: Any) -> str:
    """Negotiate MCP protocolVersion against supported dates, defaulting to 2025-11-25."""
    if isinstance(requested, str):
        norm = requested.strip()
        if norm in SUPPORTED_PROTOCOL_VERSIONS:
            return norm
    return PROTOCOL_VERSION


def _match_client_info_name(raw_name: str) -> tuple[HostId, AdapterFamily, DialectVariant] | None:
    """Layer-2 deterministic normalization of MCP initialize.params.clientInfo.name."""
    norm = raw_name.strip().lower()
    if not norm:
        return None
    if norm == "codex-mcp-client" or norm.startswith("codex"):
        return ("codex", "codex", "codex")
    if norm in ("claude-code", "claude") or norm.startswith(
        ("claude-code", "claude-cli", "claude_code")
    ):
        return ("cc", "claude_wb", "cc")
    if norm.startswith(("workbuddy", "codebuddy")):
        return ("wb", "claude_wb", "wb")
    if norm.startswith(("antigravity", "agy")):
        return ("agy", "agy", "agy")
    if norm in ("kimi-code", "kimi") or norm.startswith("kimi"):
        return ("kimi", "kimi", "kimi")
    if norm.startswith("opencode"):
        return ("oc", "canonical", "opencode")
    if norm in ("dsh-mcp-client", "dsh") or norm.startswith("dsh-"):
        return ("dsh", "canonical", "dsh")
    if norm in ("omp", "oh-my-pi") or norm.startswith(("omp-", "omp_", "oh-my-pi")):
        return ("omp", "canonical", "omp")
    if norm == "zcode" or norm.startswith(("zcode-", "zcode_")):
        return ("zcode", "claude_wb", "zcode")
    return None


def _opt_nonempty_str(mapping: Mapping[str, Any] | None, key: str) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    val = mapping.get(key)
    if isinstance(val, str):
        stripped = val.strip()
        return stripped if stripped else None
    return None


def resolve_host_session(
    *,
    cli_host: str | None = None,
    client_info: Mapping[str, Any] | None = None,
    protocol_version: Any = PROTOCOL_VERSION,
    surface: str = "all",
    expose_admin: bool = False,
    conn_id: str | None = None,
) -> ResolvedHostSession:
    """Resolve immutable session identity via L1 (--host) -> L2 (clientInfo) -> L3 (canonical)."""
    valid_surface = parse_surface(surface)
    client_name = _opt_nonempty_str(client_info, "name")
    client_version = _opt_nonempty_str(client_info, "version")

    explicit = parse_explicit_host(cli_host)
    if explicit is not None:
        host_id: HostId = explicit
        family, dialect = EXPLICIT_HOST_MAP[explicit]
        source: ResolutionSource = "cli_flag"
    elif client_name is not None and (matched := _match_client_info_name(client_name)) is not None:
        host_id, family, dialect = matched
        source = "client_info"
    else:
        host_id = "unknown"
        family = "canonical"
        dialect = "canonical"
        source = "fallback"

    resolved_conn = conn_id if isinstance(conn_id, str) and conn_id else uuid.uuid4().hex
    return ResolvedHostSession(
        host_id=host_id,
        family=family,
        dialect=dialect,
        resolution_source=source,
        client_name=client_name,
        client_version=client_version,
        protocol_version=normalize_protocol_version(protocol_version),
        surface=valid_surface,
        expose_admin=bool(expose_admin),
        conn_id=resolved_conn,
        default_session_id=f"{host_id}-conn-{resolved_conn[:12]}",
    )
