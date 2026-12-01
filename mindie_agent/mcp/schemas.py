# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSOT 5-family compact MCP JSON Schema generator, <0.1ms validator, and input_repair table.

[Role] Build immutable tool schemas and ToolMetadata for all 5 adapter families
(canonical/+opencode, claude_wb, agy, codex, kimi), directly consuming
mindie_agent.knowledge.api.generate_mcp_tool_schemas() for kb_query + kb_explain (<=954 B),
and perform pure in-memory argument validation with deterministic O(1) input_repair hints.
[Invariants]
- All 5 families (+opencode) tools/list compact JSON stay <= 6,500 B and <= 1,800 tokens.
- kb_query + kb_explain combined MCP schema stays <= 954 B from knowledge.api SSOT.
- Every tool sets additionalProperties=False and exposes zero _mindie_* or forbidden host keys.
- Zero I/O, zero subprocesses, zero mutable module globals.
[Timeouts & Locks] None (pure in-memory validation <0.1ms).
[Side-Effect Policy] Strictly pure and read-only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from mindie_agent.core.api import InputRepairHint
from mindie_agent.knowledge.api import generate_mcp_tool_schemas
from mindie_agent.mcp.api import (
    AdapterFamily,
    AdapterInputError,
    DialectVariant,
    SurfaceMode,
    ToolMetadata,
)
from mindie_agent.mcp.host_detect import resolve_surface_flags

__all__ = (
    "FORBIDDEN_HOST_CONTROLS",
    "MAX_TOOLS_LIST_BYTES",
    "MAX_TOOLS_LIST_TOKENS",
    "MAX_WATCHDOG_HARD_S",
    "build_tool_metadata",
    "build_tool_schemas",
    "compute_watchdog_budget_s",
    "lookup_repair_hint",
    "validate_strict_bool",
    "validate_tool_args",
)

MAX_TOOLS_LIST_BYTES: int = 6_500
MAX_TOOLS_LIST_TOKENS: int = 1_800
MAX_WATCHDOG_HARD_S: float = 630.0

FORBIDDEN_HOST_CONTROLS: frozenset[str] = frozenset(
    {
        "dangerouslyDisableSandbox",
        "sandbox_permissions",
        "additional_permissions",
        "prefix_rule",
        "justification",
        "password",
        "ssh_password",
    }
)

_S: Mapping[str, Any] = MappingProxyType({"type": "string"})
_I: Mapping[str, Any] = MappingProxyType({"type": "integer"})
_NONNEG_I: Mapping[str, Any] = MappingProxyType({"type": "integer", "minimum": 0})
_B: Mapping[str, Any] = MappingProxyType({"type": "boolean"})
_SA: Mapping[str, Any] = MappingProxyType({"type": "array", "items": {"type": "string"}})
_TARGET_WITH_FORMAT: Mapping[str, Any] = MappingProxyType(
    {"type": "string", "description": "<registered-alias> or [user@]host:port[/container][:cwd]"}
)
_EDITS_PROP: Mapping[str, Any] = MappingProxyType(
    {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["old_string", "new_string"],
            "additionalProperties": False,
            "properties": {
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
        },
    }
)
_WRITE_MODES: tuple[str, ...] = ("overwrite", "create_only", "append")
_WRITE_DESCRIPTION = "Overwrite by default, creates parents. Use create_only to prevent replacement."
_PATCH_DESCRIPTION = "Apply patch per file. On timeout, inspect changed_paths before retrying."
_JOB_CONTROL_PROPS = {
    "cursor": _I, "stderr_cursor": _I, "eof": _B, "tail_lines": _I, "grace_ms": _I, "confirm": _B,
}
_JOB_ACTIONS: tuple[str, ...] = ("status", "output", "stdin", "stop", "list")
_TASK_ACTIONS: tuple[str, ...] = ("output", "status", "stdin", "stop", "list")


def _enum(values: Sequence[str], desc: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string", "enum": list(values)}
    if desc:
        out["description"] = desc
    return out


def _copy_schema(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _copy_schema(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy_schema(v) for v in obj]
    return obj


def _tool(
    name: str,
    desc: str,
    props: Mapping[str, Mapping[str, Any]],
    required: Sequence[str] = (),
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {k: _copy_schema(v) for k, v in props.items()},
    }
    if required:
        schema["required"] = list(required)
    return {"name": name, "description": desc, "inputSchema": schema}


def _admin_tool_schema() -> dict[str, Any]:
    return _tool(
        "remote_admin",
        "Restricted remote admin (probe/auth_status/artifact transfer; no passwords).",
        {
            "action": _enum(("probe", "auth_status", "artifact_pull", "artifact_push")),
            "target": _S,
            "remote_path": _S,
            "local_path": _S,
            "overwrite": _B,
        },
        ("action",),
    )


def _canonical_remote_schemas(dialect: DialectVariant) -> tuple[dict[str, Any], ...]:
    bash_props: dict[str, Mapping[str, Any]] = {
        "command": _S, "target": _TARGET_WITH_FORMAT, "cwd": _S,
        "yield_ms": _I, "timeout_ms": _I,
        "tty": _B, "interactive": _B, "confirm": _B,
        "description": _S,
    }
    if dialect == "opencode":
        bash_props["timeout"] = {"type": "integer", "description": "Hard kill timeout (ms)"}
    return (
        _tool(
            "remote_read",
            "Read remote text lines or image (1-based offset; negative reads tail).",
            {"path": _S, "target": _TARGET_WITH_FORMAT, "offset": _I, "limit": _I, "max_chars": _I, "byte_offset": _NONNEG_I},
            ("path",),
        ),
        _tool(
            "remote_write",
            _WRITE_DESCRIPTION,
            {
                "path": _S,
                "content": _S,
                "target": _S,
                "mode": _enum(_WRITE_MODES),
                "create_dirs": _B,
                "require_prior_read": _B,
                "expected_sha256": _S,
            },
            ("path", "content"),
        ),
        _tool(
            "remote_edit",
            "Replace exact text. start_line/end_line narrow the search window.",
            {
                "path": _S,
                "target": _S,
                "old_string": _S,
                "new_string": _S,
                "replace_all": _B,
                "edits": _EDITS_PROP,
                "start_line": _I,
                "end_line": _I,
                "require_prior_read": _B,
                "expected_sha256": _S,
            },
            ("path",),
        ),
        _tool(
            "remote_apply_patch",
            _PATCH_DESCRIPTION,
            {"patch": _S, "target": _S},
            ("patch",),
        ),
        _tool(
            "remote_glob",
            "Find remote files matching glob pattern.",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "limit": _I,
                "offset": _I,
                "respect_gitignore": _B,
                "excludes": _SA,
                "max_depth": _I,
            },
            ("pattern",),
        ),
        _tool(
            "remote_grep",
            "Search remote files by regex or fixed string.",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "glob": _S,
                "output_mode": _enum(("content", "files", "count")),
                "case_insensitive": _B,
                "fixed_strings": _B,
                "context_lines": _I,
                "limit": _I,
                "offset": _I,
            },
            ("pattern",),
        ),
        _tool(
            "remote_ls",
            "List remote directory entries.",
            {
                "target": _S,
                "path": _S,
                "all": _B,
                "max_depth": _I,
                "limit": _I,
                "ignore_globs": _SA,
            },
        ),
        _tool(
            "remote_bash",
            "Run remote shell command (yield_ms auto-backgrounds; 0=immediate).",
            bash_props,
            ("command",),
        ),
        _tool(
            "remote_job",
            "Inspect or control remote jobs.",
            {
                "action": _enum(_JOB_ACTIONS),
                "target": _S,
                "job_id": _S,
                "wait_ms": _I,
                "chars": _S,
                **_JOB_CONTROL_PROPS,
                "filter": _S,
                "full": _B,
                "active_only": _B,
            },
            ("action",),
        ),
    )


def _claude_wb_remote_schemas() -> tuple[dict[str, Any], ...]:
    return (
        _tool(
            "remote_Read",
            "Read remote file lines or image (1-based offset; negative reads tail).",
            {"file_path": _S, "target": _TARGET_WITH_FORMAT, "offset": _I, "limit": _I, "max_chars": _I},
            ("file_path",),
        ),
        _tool(
            "remote_Write",
            _WRITE_DESCRIPTION + " Overwrite/append require prior Read.",
            {
                "file_path": _S,
                "content": _S,
                "target": _S,
                "mode": _enum(_WRITE_MODES),
                "create_dirs": _B,
            },
            ("file_path", "content"),
        ),
        _tool(
            "remote_Edit",
            "Atomic exact replacement or multi-edit on remote file (prior Read required).",
            {
                "file_path": _S,
                "target": _S,
                "old_string": _S,
                "new_string": _S,
                "replace_all": _B,
                "edits": _EDITS_PROP,
            },
            ("file_path",),
        ),
        _tool(
            "remote_ApplyPatch",
            _PATCH_DESCRIPTION,
            {"patch": _S, "target": _S},
            ("patch",),
        ),
        _tool(
            "remote_Glob",
            "Find remote files matching glob pattern.",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "limit": _I,
                "offset": _I,
                "respect_gitignore": _B,
            },
            ("pattern",),
        ),
        _tool(
            "remote_Grep",
            "Search remote files (defaults to files_with_matches).",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "glob": _S,
                "output_mode": _enum(("files_with_matches", "content", "count")),
                "-i": _B,
                "-C": _I,
                "fixed_strings": _B,
                "head_limit": _I,
                "offset": _I,
            },
            ("pattern",),
        ),
        _tool(
            "remote_Ls",
            "List remote directory entries.",
            {"target": _S, "path": _S, "all": _B, "max_depth": _I, "limit": _I},
        ),
        _tool(
            "remote_Bash",
            "Run remote shell command (timeout ms auto-backgrounds; never hard-kills).",
            {
                "interactive": _B,
                "command": _S,
                "target": _TARGET_WITH_FORMAT,
                "cwd": _S,
                "timeout": _I,
                "run_in_background": _B,
                "description": _S,
                "confirm": _B,
            },
            ("command",),
        ),
        _tool(
            "remote_Task",
            "Manage remote background tasks (output/status/stdin/stop/list).",
            {
                "action": _enum(_TASK_ACTIONS),
                "target": _S,
                "task_id": _S,
                "block": _B,
                "timeout": _I,
                "chars": _S,
                **_JOB_CONTROL_PROPS,
                "filter": _S,
                "full": _B,
                "active_only": _B,
            },
            ("action",),
        ),
    )


def _agy_remote_schemas() -> tuple[dict[str, Any], ...]:
    return (
        _tool(
            "remote_read_file",
            "Read remote file (inclusive 1-based StartLine..EndLine) or image.",
            {"Path": _S, "target": _TARGET_WITH_FORMAT, "StartLine": _I, "EndLine": _I, "ByteOffset": _I},
            ("Path",),
        ),
        _tool(
            "remote_write_file",
            "Overwrite by default, creates parents. Use Overwrite=false to prevent replacement.",
            {"Path": _S, "Content": _S, "target": _S, "Overwrite": _B, "Append": _B},
            ("Path", "Content"),
        ),
        _tool(
            "remote_edit_file",
            "Replace exact Target/Replacement or atomic edits[] in remote file.",
            {
                "Path": _S,
                "target": _S,
                "Target": _S,
                "Replacement": _S,
                "replace_all": _B,
                "edits": _EDITS_PROP,
            },
            ("Path",),
        ),
        _tool(
            "remote_apply_patch",
            _PATCH_DESCRIPTION,
            {"patch": _S, "target": _S},
            ("patch",),
        ),
        _tool(
            "remote_find_by_name",
            "Find remote files/directories by glob pattern.",
            {
                "Pattern": _S,
                "target": _S,
                "SearchDirectory": _S,
                "Extensions": _SA,
                "Excludes": _SA,
                "MaxDepth": _I,
                "Type": {**_enum(("file", "directory", "any")), "default": "file"},
                "limit": _I,
                "offset": _NONNEG_I,
            },
            ("Pattern",),
        ),
        _tool(
            "remote_grep_search",
            "Search remote files by query (regex by default).",
            {
                "Query": _S,
                "target": _S,
                "SearchPath": _S,
                "Includes": _SA,
                "Excludes": _SA,
                "CaseInsensitive": _B,
                "IsRegex": _B,
                "MatchPerLine": _B,
                "limit": _I,
                "offset": _NONNEG_I,
            },
            ("Query",),
        ),
        _tool(
            "remote_list_dir",
            "List entries in a remote directory.",
            {"target": _S, "DirectoryPath": _S, "all": _B, "max_depth": _I, "limit": _I},
        ),
        _tool(
            "remote_run_command",
            "Run a remote command.",
            {
                "interactive": _B,
                "CommandLine": _S,
                "target": _TARGET_WITH_FORMAT,
                "cwd": _S,
                "WaitMsBeforeAsync": _I,
                "IsDaemon": _B,
                "confirm": _B,
            },
            ("CommandLine",),
        ),
        _tool(
            "remote_manage_task",
            "Control remote tasks.",
            {
                "Action": _enum(("list", "status", "output", "send_input", "kill")),
                "target": _S,
                "TaskId": _S,
                "Input": _S,
                **_JOB_CONTROL_PROPS,
                "wait_ms": _I,
                "filter": _S,
                "full": _B,
            },
            ("Action",),
        ),
    )


def _codex_remote_schemas() -> tuple[dict[str, Any], ...]:
    return (
        _tool(
            "remote_read",
            "Read remote file lines or image (1-based offset; negative reads tail).",
            {"path": _S, "target": _TARGET_WITH_FORMAT, "offset": _I, "limit": _I, "max_chars": _I},
            ("path",),
        ),
        _tool(
            "remote_write",
            _WRITE_DESCRIPTION,
            {
                "path": _S,
                "content": _S,
                "target": _S,
                "mode": _enum(_WRITE_MODES),
                "create_dirs": _B,
            },
            ("path", "content"),
        ),
        _tool(
            "remote_edit",
            "Replace exact text in a remote file.",
            {
                "path": _S,
                "target": _S,
                "old_string": _S,
                "new_string": _S,
                "replace_all": _B,
                "edits": _EDITS_PROP,
            },
            ("path",),
        ),
        _tool(
            "remote_apply_patch",
            _PATCH_DESCRIPTION,
            {"patch": _S, "target": _S},
            ("patch",),
        ),
        _tool(
            "remote_glob",
            "Find remote files matching glob pattern.",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "limit": _I,
                "offset": _I,
                "respect_gitignore": _B,
            },
            ("pattern",),
        ),
        _tool(
            "remote_grep",
            "Search remote files by regex or literal.",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "glob": _S,
                "output_mode": _enum(("content", "files", "count")),
                "case_insensitive": _B,
                "fixed_strings": _B,
                "context_lines": _I,
                "limit": _I,
                "offset": _NONNEG_I,
            },
            ("pattern",),
        ),
        _tool(
            "remote_ls",
            "List remote directory entries.",
            {"target": _S, "path": _S, "all": _B, "max_depth": _I, "limit": _I},
        ),
        _tool(
            "remote_exec_command",
            "Run remotely (yield_time_ms auto-backgrounds).",
            {
                "interactive": _B,
                "cmd": _S,
                "target": _TARGET_WITH_FORMAT,
                "workdir": _S,
                "yield_time_ms": _I,
                "tty": _B,
                "shell": _S,
                "login": _B,
                "confirm": _B,
            },
            ("cmd",),
        ),
        _tool(
            "remote_write_stdin",
            "Poll output, send input, or close stdin with eof=true.",
            {
                "session_id": {"type": ["string", "integer"]},
                "target": _S,
                "action": _enum(("stdin", "output", "status", "stop", "list")),
                "chars": _S,
                **_JOB_CONTROL_PROPS,
                "yield_time_ms": _I,
                "filter": _S,
                "full": _B,
                "active_only": _B,
            },
        ),
    )


def _kimi_remote_schemas() -> tuple[dict[str, Any], ...]:
    return (
        _tool(
            "remote_Read",
            "Read remote file lines or image (non-zero line_offset; negative reads tail).",
            {"path": _S, "target": _TARGET_WITH_FORMAT, "line_offset": _I, "n_lines": _I, "max_chars": _I},
            ("path",),
        ),
        _tool(
            "remote_Write",
            _WRITE_DESCRIPTION,
            {
                "path": _S,
                "content": _S,
                "target": _S,
                "mode": _enum(("overwrite", "append", "create_only")),
                "create_dirs": _B,
            },
            ("path", "content"),
        ),
        _tool(
            "remote_Edit",
            "Atomic exact replacement or multi-edit on a remote file.",
            {
                "path": _S,
                "target": _S,
                "old_string": {"type": "string", "minLength": 1},
                "new_string": _S,
                "replace_all": _B,
                "edits": _EDITS_PROP,
            },
            ("path",),
        ),
        _tool(
            "remote_ApplyPatch",
            _PATCH_DESCRIPTION,
            {"patch": _S, "target": _S},
            ("patch",),
        ),
        _tool(
            "remote_Glob",
            "Find remote files matching glob pattern (head_limit=0 -> 1000).",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "head_limit": _I,
                "offset": _NONNEG_I,
                "include_ignored": _B,
            },
            ("pattern",),
        ),
        _tool(
            "remote_Grep",
            "Search remote files (defaults to files_with_matches).",
            {
                "pattern": _S,
                "target": _S,
                "path": _S,
                "glob": _S,
                "output_mode": _enum(("files_with_matches", "content", "count_matches")),
                "-i": _B,
                "-C": _I,
                "head_limit": _I,
                "offset": _NONNEG_I,
                "include_ignored": _B,
            },
            ("pattern",),
        ),
        _tool(
            "remote_Ls",
            "List remote directory entries.",
            {"target": _S, "path": _S, "all": _B, "max_depth": _I, "limit": _I},
        ),
        _tool(
            "remote_Bash",
            "Run remotely (timeout in seconds). disable_timeout applies to background runs.",
            {
                "interactive": _B,
                "command": _S,
                "target": _TARGET_WITH_FORMAT,
                "cwd": _S,
                "timeout": _I,
                "run_in_background": _B,
                "disable_timeout": _B,
                "description": _S,
                "confirm": _B,
            },
            ("command",),
        ),
        _tool(
            "remote_Task",
            "Manage remote background tasks (output/status/stdin/stop/list).",
            {
                "action": _enum(_TASK_ACTIONS),
                "target": _S,
                "task_id": _S,
                "wait_ms": _I,
                "chars": _S,
                **_JOB_CONTROL_PROPS,
                "filter": _S,
                "full": _B,
                "active_only": _B,
            },
            ("action",),
        ),
    )


_KB_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "kb_query": "Search KB",
        "kb_explain": "KB apply(condition)/reference(@REV). Split pinned refs by budget.",
    }
)
_KB_PROP_DESCRIPTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "kb_query": MappingProxyType({"conditions": "soc/cann"}),
        "kb_explain": MappingProxyType({"refs": "id@REV"}),
    }
)
_KB_TOKEN_BUDGET_MINIMUM: int = 256


def _build_kb_tool_schemas() -> tuple[dict[str, Any], ...]:
    """Enrich SSOT KB tool schemas with searchable keywords, property hints, token_budget min (<=954 B)."""
    enriched: list[dict[str, Any]] = []
    for raw in generate_mcp_tool_schemas():
        item = _copy_schema(raw)
        name = str(item.get("name", ""))
        if name in _KB_DESCRIPTIONS:
            item["description"] = _KB_DESCRIPTIONS[name]
        props = item.get("inputSchema", {}).get("properties", {})
        if isinstance(props, dict):
            props["intent"].pop("type")
            if isinstance(props.get("token_budget"), dict):
                props["token_budget"]["minimum"] = _KB_TOKEN_BUDGET_MINIMUM
            for prop_key, prop_desc in _KB_PROP_DESCRIPTIONS.get(name, {}).items():
                if isinstance(props.get(prop_key), dict):
                    props[prop_key]["description"] = prop_desc
        enriched.append(item)
    return tuple(enriched)


_WORKFLOW_ACTIONS: tuple[str, ...] = ("start", "status", "list", "resume", "inspect", "reconcile", "abort")
_WORKFLOW_NAMES: tuple[str, ...] = ("profile-capture", "calibrate-stack", "model-ceiling", "model-advisor")


def _workflow_tool_schema() -> dict[str, Any]:
    """Opt-in `--surface workflow` tool schema (<= 450 B serialized tools/list envelope)."""
    return _tool(
        "mindie_workflow",
        "`mindie workflow <cmd> --schema`",
        {
            "action": _enum(_WORKFLOW_ACTIONS),
            "workflow": _enum(_WORKFLOW_NAMES),
            "campaign_id": _S,
            "params": {"type": "object"},
        },
        ("action",),
    )


def build_tool_schemas(
    family: AdapterFamily,
    dialect: DialectVariant = "canonical",
    *,
    surface: SurfaceMode = "all",
    expose_admin: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Generate compact SSOT MCP tool schemas for the given family, dialect, and surface."""
    has_kb, has_remote, has_workflow = resolve_surface_flags(surface)
    tools: list[dict[str, Any]] = []
    if has_kb:
        tools.extend(_build_kb_tool_schemas())
    if has_remote:
        if family == "canonical":
            tools.extend(_canonical_remote_schemas(dialect))
        elif family == "claude_wb":
            tools.extend(_claude_wb_remote_schemas())
        elif family == "agy":
            tools.extend(_agy_remote_schemas())
        elif family == "codex":
            tools.extend(_codex_remote_schemas())
        elif family == "kimi":
            tools.extend(_kimi_remote_schemas())
        else:
            raise ValueError(f"Unsupported adapter family: {family!r}")
        if expose_admin:
            tools.append(_admin_tool_schema())
    if has_workflow:
        tools.append(_workflow_tool_schema())
    return tuple(tools)


_FAMILY_TOOL_SPECS: Mapping[AdapterFamily, tuple[tuple[str, str, bool, frozenset[str], str, bool], ...]] = (
    MappingProxyType(
        {
            "canonical": (
                ("remote_read", "read", True, frozenset(), "action", False),
                ("remote_write", "write", False, frozenset(), "action", False),
                ("remote_edit", "edit", False, frozenset(), "action", False),
                ("remote_apply_patch", "apply_patch", False, frozenset(), "action", False),
                ("remote_glob", "glob", True, frozenset(), "action", False),
                ("remote_grep", "grep", True, frozenset(), "action", False),
                ("remote_ls", "ls", True, frozenset(), "action", False),
                ("remote_bash", "bash", False, frozenset(), "action", False),
                ("remote_job", "job", False, frozenset({"status", "output", "list"}), "action", False),
            ),
            "claude_wb": (
                ("remote_Read", "read", True, frozenset(), "action", False),
                ("remote_Write", "write", False, frozenset(), "action", False),
                ("remote_Edit", "edit", False, frozenset(), "action", False),
                ("remote_ApplyPatch", "apply_patch", False, frozenset(), "action", False),
                ("remote_Glob", "glob", True, frozenset(), "action", False),
                ("remote_Grep", "grep", True, frozenset(), "action", False),
                ("remote_Ls", "ls", True, frozenset(), "action", False),
                ("remote_Bash", "bash", False, frozenset(), "action", False),
                ("remote_Task", "job", False, frozenset({"status", "output", "list"}), "action", False),
            ),
            "agy": (
                ("remote_read_file", "read", True, frozenset(), "action", False),
                ("remote_write_file", "write", False, frozenset(), "action", False),
                ("remote_edit_file", "edit", False, frozenset(), "action", False),
                ("remote_apply_patch", "apply_patch", False, frozenset(), "action", False),
                ("remote_find_by_name", "glob", True, frozenset(), "action", False),
                ("remote_grep_search", "grep", True, frozenset(), "action", False),
                ("remote_list_dir", "ls", True, frozenset(), "action", False),
                ("remote_run_command", "bash", False, frozenset(), "action", False),
                ("remote_manage_task", "job", False, frozenset({"status", "output", "list"}), "Action", False),
            ),
            "codex": (
                ("remote_read", "read", True, frozenset(), "action", False),
                ("remote_write", "write", False, frozenset(), "action", False),
                ("remote_edit", "edit", False, frozenset(), "action", False),
                ("remote_apply_patch", "apply_patch", False, frozenset(), "action", False),
                ("remote_glob", "glob", True, frozenset(), "action", False),
                ("remote_grep", "grep", True, frozenset(), "action", False),
                ("remote_ls", "ls", True, frozenset(), "action", False),
                ("remote_exec_command", "bash", False, frozenset(), "action", False),
                (
                    "remote_write_stdin",
                    "job",
                    False,
                    frozenset({"status", "output", "list"}),
                    "action",
                    True,
                ),
            ),
            "kimi": (
                ("remote_Read", "read", True, frozenset(), "action", False),
                ("remote_Write", "write", False, frozenset(), "action", False),
                ("remote_Edit", "edit", False, frozenset(), "action", False),
                ("remote_ApplyPatch", "apply_patch", False, frozenset(), "action", False),
                ("remote_Glob", "glob", True, frozenset(), "action", False),
                ("remote_Grep", "grep", True, frozenset(), "action", False),
                ("remote_Ls", "ls", True, frozenset(), "action", False),
                ("remote_Bash", "bash", False, frozenset(), "action", False),
                ("remote_Task", "job", False, frozenset({"status", "output", "list"}), "action", False),
            ),
        }
    )
)


def build_tool_metadata(
    family: AdapterFamily,
    dialect: DialectVariant = "canonical",
    *,
    surface: SurfaceMode = "all",
    expose_admin: bool = False,
) -> Mapping[str, ToolMetadata]:
    """Return immutable ToolMetadata lookup table driving lane selection and timeouts."""
    del dialect  # Routing metadata is identical for canonical and opencode dialects.
    has_kb, has_remote, has_workflow = resolve_surface_flags(surface)
    meta: dict[str, ToolMetadata] = {}
    if has_kb:
        meta["kb_query"] = ToolMetadata(
            name="kb_query",
            canonical_op="kb_query",
            read_only=True,
            default_timeout_s=30.0,
            cleanup_grace_s=10.0,
            max_timeout_s=30.0,
        )
        meta["kb_explain"] = ToolMetadata(
            name="kb_explain",
            canonical_op="kb_explain",
            read_only=True,
            default_timeout_s=30.0,
            cleanup_grace_s=10.0,
            max_timeout_s=30.0,
        )
    if has_remote:
        for name, op, ro, ro_acts, act_param, imp_read in _FAMILY_TOOL_SPECS[family]:
            max_s = 600.0 if op in ("bash", "job") else 120.0
            meta[name] = ToolMetadata(
                name=name,
                canonical_op=op,
                read_only=ro,
                readonly_actions=ro_acts,
                action_param=act_param,
                default_timeout_s=120.0,
                cleanup_grace_s=30.0,
                max_timeout_s=max_s,
                implicit_read_when_chars_empty=imp_read,
            )
        if expose_admin:
            meta["remote_admin"] = ToolMetadata(
                name="remote_admin",
                canonical_op="admin",
                read_only=False,
                readonly_actions=frozenset({"probe", "auth_status", "artifact_manifest", "artifact_pull"}),
                action_param="action",
                default_timeout_s=120.0,
                cleanup_grace_s=30.0,
                max_timeout_s=120.0,
            )
    if has_workflow:
        meta["mindie_workflow"] = ToolMetadata(
            name="mindie_workflow",
            canonical_op="workflow",
            read_only=False,
            readonly_actions=frozenset({"status", "list", "inspect"}),
            action_param="action",
            default_timeout_s=30.0,
            cleanup_grace_s=10.0,
            max_timeout_s=120.0,
        )
    return MappingProxyType(meta)


def job_stop_timeout_s(meta: ToolMetadata, grace_ms: int) -> float:
    return max(meta.default_timeout_s, (grace_ms + 3000) / 1000.0)


def compute_watchdog_budget_s(
    meta: ToolMetadata,
    args: Mapping[str, Any] | None = None,
    *,
    family: str | None = None,
    dialect: str | None = None,
) -> tuple[float, float]:
    """Compute (soft_cancel_s, hard_watchdog_s <= 630.0) honoring 30s host margin (DFX §3.1 / PERF-020)."""
    grace = float(meta.cleanup_grace_s)
    if meta.canonical_op not in ("bash", "job"):
        soft_s = min(float(meta.default_timeout_s), MAX_WATCHDOG_HARD_S - grace)
        hard_s = min(soft_s + grace, MAX_WATCHDOG_HARD_S)
        return (soft_s, hard_s)

    wait_s = 0.0
    cap_s: float | None = None
    if meta.canonical_op == "job" and args and args.get(meta.action_param) == (
        "kill" if meta.action_param == "Action" else "stop"
    ):
        raw_grace = args.get("grace_ms")
        if type(raw_grace) is int and 0 <= raw_grace <= meta.max_timeout_s * 1000:
            wait_s = job_stop_timeout_s(meta, raw_grace)
    elif isinstance(args, Mapping):
        for ms_key in ("yield_ms", "yield_time_ms", "WaitMsBeforeAsync", "wait_ms"):
            raw = args.get(ms_key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                wait_s = max(wait_s, float(raw) / 1000.0)
        raw_t = args.get("timeout")
        if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and raw_t > 0:
            if dialect == "opencode" or family in ("oc", "opencode"):
                cap_s = max(1.0, float(raw_t) / 1000.0)
            else:
                is_ms_family = family in ("claude_wb", "cc", "wb")
                wait_s = max(wait_s, float(raw_t) / 1000.0 if is_ms_family else float(raw_t))
        raw_tm = args.get("timeout_ms")
        if isinstance(raw_tm, (int, float)) and not isinstance(raw_tm, bool) and raw_tm > 0:
            cap_s = max(1.0, float(raw_tm) / 1000.0)

    inner_s = min(max(float(meta.default_timeout_s), wait_s), float(meta.max_timeout_s))
    if cap_s is not None:
        inner_s = min(inner_s, cap_s)
    hard_s = min(inner_s + grace, MAX_WATCHDOG_HARD_S)
    soft_s = min(inner_s, max(1.0, hard_s - grace))
    return (soft_s, hard_s)


# ---------------------------------------------------------------------------
# O(1) Static input_repair Hint Table & <0.1ms Pure In-Memory Validator
# ---------------------------------------------------------------------------

_FAMILY_PATH_KEY: Mapping[AdapterFamily, str] = MappingProxyType(
    {
        "canonical": "path",
        "claude_wb": "file_path",
        "agy": "Path",
        "codex": "path",
        "kimi": "path",
    }
)

_REPAIR_HINTS: Mapping[tuple[str, str], tuple[str, str, str]] = MappingProxyType(
    {
        ("read", "column_offset"): (
            "invalid_argument",
            "<omit>",
            "Dropped in v0.2.0; use line range params (or mindie-agent remote artifact pull for PDF).",
        ),
        ("read", "pages"): (
            "invalid_argument",
            "<omit>",
            "Dropped in v0.2.0; use line range params (or mindie-agent remote artifact pull for PDF).",
        ),
        ("read", "outline"): (
            "invalid_argument",
            "<omit>",
            "Dropped in v0.2.0; use line range params (or mindie-agent remote artifact pull for PDF).",
        ),
        ("bash", "environment_id"): (
            "invalid_argument",
            "target",
            'Combine endpoint into single target="<registered-alias>" or "[user@]host:port[/container][:cwd]".',
        ),
    }
)

_ENDPOINT_KEYS: frozenset[str] = frozenset({"host", "port", "user", "container"})
_PATH_CROSS_KEYS: frozenset[str] = frozenset({"file_path", "filePath", "Path", "path"})
_READ_START_KEYS: frozenset[str] = frozenset({"StartLine", "line_offset", "offset"})
_READ_LIMIT_KEYS: frozenset[str] = frozenset({"EndLine", "n_lines", "limit"})
_WRITE_MODE_KEYS: frozenset[str] = frozenset({"overwrite", "append", "mode"})
_EDIT_OLD_KEYS: frozenset[str] = frozenset({"Target", "oldString", "old_string"})
_EDIT_NEW_KEYS: frozenset[str] = frozenset({"Replacement", "newString", "new_string"})
_BASH_CMD_KEYS: frozenset[str] = frozenset({"cmd", "command", "CommandLine"})
_BASH_TIMEOUT_KEYS: frozenset[str] = frozenset(
    {"timeout", "timeoutMs", "yield_time_ms", "yield_ms", "WaitMsBeforeAsync", "background", "run_in_background"}
)
_JOB_WAIT_KEYS: frozenset[str] = frozenset({"wait", "wait_ms", "timeout", "yield_time_ms"})

_FAMILY_READ_RANGE_KEYS: Mapping[AdapterFamily, tuple[str, str, str]] = MappingProxyType(
    {
        "canonical": ("offset", "limit", "Use offset and limit (1-based; negative offset reads tail)."),
        "claude_wb": ("offset", "limit", "Use offset and limit (1-based; negative offset reads tail)."),
        "agy": ("StartLine", "EndLine", "Use inclusive 1-based StartLine and EndLine."),
        "codex": ("offset", "limit", "Use offset and limit (1-based; negative offset reads tail)."),
        "kimi": ("line_offset", "n_lines", "Use non-zero line_offset and n_lines (negative reads tail)."),
    }
)
_FAMILY_BASH_CMD_KEY: Mapping[AdapterFamily, str] = MappingProxyType(
    {
        "canonical": "command",
        "claude_wb": "command",
        "agy": "CommandLine",
        "codex": "cmd",
        "kimi": "command",
    }
)
_FAMILY_BASH_TIMEOUT_HINT: Mapping[AdapterFamily, tuple[str, str]] = MappingProxyType(
    {
        "canonical": ("yield_ms", "Use yield_ms (ms before backgrounding; 0=immediate) or timeout_ms (hard kill)."),
        "claude_wb": ("timeout", "Use timeout (ms) or run_in_background=true."),
        "agy": ("WaitMsBeforeAsync", "Use WaitMsBeforeAsync (ms before backgrounding; 0=immediate)."),
        "codex": ("yield_time_ms", "Use yield_time_ms (ms before backgrounding; 0=immediate)."),
        "kimi": ("timeout", "Use timeout (seconds) or run_in_background=true."),
    }
)
_FAMILY_JOB_WAIT_HINT: Mapping[AdapterFamily, tuple[str, str]] = MappingProxyType(
    {
        "canonical": ("wait_ms", "Pass wait_ms>0 (ms) for event-driven long wait."),
        "claude_wb": ("timeout", "Pass timeout (ms) with block=true for event-driven long wait."),
        "agy": ("wait_ms", "Pass wait_ms>0 (ms) for event-driven long wait."),
        "codex": ("yield_time_ms", "Pass yield_time_ms>0 (ms) for event-driven long wait."),
        "kimi": ("wait_ms", "Pass wait_ms>0 (ms) for event-driven long wait."),
    }
)


def lookup_repair_hint(
    canonical_op: str,
    offending_key: str,
    *,
    family: AdapterFamily = "canonical",
) -> tuple[str, InputRepairHint]:
    """O(1) deterministic error_code + InputRepairHint lookup for rejected keys."""
    if offending_key.startswith("_mindie_"):
        return (
            "forbidden_reserved_key",
            InputRepairHint(
                field=offending_key,
                problem="undeclared_reserved_key",
                expected="<omit>",
                suggestion="Remove undeclared _mindie_* internal keys; standard tools need no session binding.",
            ),
        )
    if offending_key in FORBIDDEN_HOST_CONTROLS:
        is_pw = "password" in offending_key
        return (
            "forbidden_host_control",
            InputRepairHint(
                field=offending_key,
                problem="forbidden_host_control",
                expected="<omit>",
                suggestion=(
                    "Never pass passwords over MCP; run mindie remote auth setup <target> --prompt or --password-stdin."
                    if is_pw
                    else "Local host sandbox escalation controls are rejected remotely."
                ),
            ),
        )
    if offending_key in _ENDPOINT_KEYS and not canonical_op.startswith("kb_"):
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="split_endpoint_field",
                expected="target",
                suggestion='Combine endpoint into single target="<registered-alias>" or "[user@]host:port[/container][:cwd]".',
            ),
        )
    if canonical_op in ("read", "write", "edit") and offending_key in _PATH_CROSS_KEYS:
        expected = _FAMILY_PATH_KEY[family]
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="cross_family_path_key",
                expected=expected,
                suggestion=f"Use {expected} instead of {offending_key}.",
            ),
        )
    if canonical_op == "read" and offending_key in (_READ_START_KEYS | _READ_LIMIT_KEYS):
        start_k, limit_k, suggestion = _FAMILY_READ_RANGE_KEYS[family]
        expected = start_k if offending_key in _READ_START_KEYS else limit_k
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    if canonical_op == "write" and offending_key in _WRITE_MODE_KEYS:
        if family == "agy":
            expected = "Append" if offending_key == "append" else "Overwrite"
            suggestion = "Use Overwrite=true|false or Append=true (mutually exclusive)."
        else:
            expected = "mode"
            suggestion = 'Use mode="overwrite"|"create_only"|"append".'
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    if canonical_op == "edit" and offending_key in (_EDIT_OLD_KEYS | _EDIT_NEW_KEYS):
        if family == "agy":
            expected = "Target" if offending_key in _EDIT_OLD_KEYS else "Replacement"
            suggestion = "Use Target and Replacement (or edits[] for atomic multi-edit)."
        else:
            expected = "old_string" if offending_key in _EDIT_OLD_KEYS else "new_string"
            suggestion = "Use old_string and new_string (or edits[] for atomic multi-edit)."
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    if canonical_op == "bash" and offending_key in _BASH_CMD_KEYS:
        expected = _FAMILY_BASH_CMD_KEY[family]
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=f"Use {expected} instead of {offending_key}.",
            ),
        )
    if canonical_op == "bash" and offending_key in _BASH_TIMEOUT_KEYS:
        expected, suggestion = _FAMILY_BASH_TIMEOUT_HINT[family]
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    if canonical_op == "job" and offending_key in _JOB_WAIT_KEYS:
        expected, suggestion = _FAMILY_JOB_WAIT_HINT[family]
        return (
            "invalid_argument",
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    entry = _REPAIR_HINTS.get((canonical_op, offending_key))
    if entry is not None:
        code, expected, suggestion = entry
        return (
            code,
            InputRepairHint(
                field=offending_key,
                problem="unsupported_parameter",
                expected=expected,
                suggestion=suggestion,
            ),
        )
    return (
        "invalid_argument",
        InputRepairHint(
            field=offending_key,
            problem="unknown_property",
            expected="<omit>",
            suggestion=f"Remove unknown parameter {offending_key!r} (additionalProperties is false).",
        ),
    )


def _matches_json_type(val: Any, expected: str | Sequence[str]) -> bool:
    if isinstance(expected, (list, tuple)):
        return any(_matches_json_type(val, t) for t in expected)
    if expected == "string":
        return isinstance(val, str)
    if expected == "integer":
        return isinstance(val, int) and type(val) is not bool
    if expected == "boolean":
        return type(val) is bool
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, Mapping)
    if expected == "number":
        return isinstance(val, (int, float)) and type(val) is not bool
    return True


def validate_strict_bool(raw: Any, *, field: str, default: bool = False) -> bool:
    """Strictly validate a JSON boolean parameter; reject all non-bool types without coercion."""
    if raw is None:
        return default
    if _matches_json_type(raw, "boolean"):
        return raw
    raise AdapterInputError(
        f"Field {field!r} must have type 'boolean', got {type(raw).__name__} ({raw!r})",
        error_code="invalid_argument",
        input_repair=InputRepairHint(
            field=field,
            problem="type_mismatch",
            expected="boolean",
            suggestion=f"Provide {field!r} as JSON boolean true or false (strings and numbers are not accepted).",
        ),
    )


def _validate_value(
    field_name: str,
    val: Any,
    prop_schema: Mapping[str, Any],
    *,
    canonical_op: str,
    family: AdapterFamily,
) -> None:
    expected_type = prop_schema.get("type")
    if expected_type is not None and not _matches_json_type(val, expected_type):
        raise AdapterInputError(
            f"Field {field_name!r} must have type {expected_type!r}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field_name,
                problem="type_mismatch",
                expected=str(expected_type),
                suggestion=f"Provide {field_name!r} as {expected_type!r}.",
            ),
        )
    allowed_enum = prop_schema.get("enum")
    if allowed_enum is not None and val not in allowed_enum:
        raise AdapterInputError(
            f"Field {field_name!r} must be one of {allowed_enum!r}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field_name,
                problem="invalid_enum",
                expected="|".join(str(x) for x in allowed_enum),
                suggestion=f"Use one of {allowed_enum!r} for {field_name!r}.",
            ),
        )
    min_len = prop_schema.get("minLength")
    if isinstance(min_len, int) and isinstance(val, str) and len(val) < min_len:
        raise AdapterInputError(
            f"Field {field_name!r} must have length >= {min_len}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field_name,
                problem="too_short",
                expected=f"len>={min_len}",
                suggestion=f"Provide a non-empty string for {field_name!r}.",
            ),
        )
    if isinstance(val, list):
        min_items = prop_schema.get("minItems")
        if isinstance(min_items, int) and len(val) < min_items:
            raise AdapterInputError(
                f"Field {field_name!r} must contain at least {min_items} item(s)",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=field_name,
                    problem="too_few_items",
                    expected=f"len>={min_items}",
                    suggestion=f"Provide at least {min_items} item(s) in {field_name!r}.",
                ),
            )
        item_schema = prop_schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(val):
                item_name = f"{field_name}[{idx}]"
                if item_schema.get("type") == "object":
                    if not isinstance(item, Mapping):
                        raise AdapterInputError(
                            f"Field {item_name!r} must be an object",
                            error_code="invalid_argument",
                        )
                    validate_tool_args(
                        item,
                        item_schema,
                        canonical_op=canonical_op,
                        family=family,
                    )
                else:
                    _validate_value(
                        item_name,
                        item,
                        item_schema,
                        canonical_op=canonical_op,
                        family=family,
                    )
    elif isinstance(val, Mapping) and isinstance(prop_schema.get("properties"), Mapping):
        validate_tool_args(
            val,
            prop_schema,
            canonical_op=canonical_op,
            family=family,
        )


def validate_tool_args(
    args: Mapping[str, Any],
    input_schema: Mapping[str, Any],
    *,
    canonical_op: str,
    family: AdapterFamily = "canonical",
) -> None:
    """Pure in-memory JSON Schema validator (<0.1ms) enforcing additionalProperties=False."""
    if not isinstance(args, Mapping):
        raise AdapterInputError(
            "Tool arguments must be a JSON object",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="arguments",
                problem="type_mismatch",
                expected="object",
                suggestion="Pass a JSON object for tool arguments.",
            ),
        )
    props: Mapping[str, Any] = input_schema.get("properties", {})
    for key in args:
        if not isinstance(key, str):
            raise AdapterInputError("Argument keys must be strings", error_code="invalid_argument")
        if key not in props:
            code, hint = lookup_repair_hint(canonical_op, key, family=family)
            raise AdapterInputError(
                f"Unexpected parameter {key!r} on {canonical_op}",
                error_code=code,
                input_repair=hint,
            )
    for req_key in input_schema.get("required", ()):
        if req_key not in args or args[req_key] is None:
            raise AdapterInputError(
                f"Missing required parameter {req_key!r}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=req_key,
                    problem="missing_required",
                    expected=str(props.get(req_key, {}).get("type", "value")),
                    suggestion=f"Provide required field {req_key!r}.",
                ),
            )
    for key, val in args.items():
        if val is None:
            continue
        _validate_value(
            key,
            val,
            props[key],
            canonical_op=canonical_op,
            family=family,
        )
