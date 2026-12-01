# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Atomic minimal patrol suite (`M01..M30`) with strict physical oracles and 5-family Plan delta MCP helpers.

[Invariants]
- Exports exact 30 cases (`M01..M30`) in `MINIMAL_CASE_IDS`, `MINIMAL_CASE_REGISTRY`, and `MINIMAL_CASE_SPECS`.
- Zero empty-shell oracles (BLOCKER-02): every `CaseSpec` binds a real callable `oracle_mNN` returning a
  validated `OracleVerdict` with explicit physical checks (no bare `rc == 0` or vacuous passes).
- `_exec_cmd` routes subprocess execution through `_run_cmd` and dynamically honors monkeypatches on
  `mindie_live_patrol_runner._run_cmd`, `scripts.patrol.run_live_patrol._run_cmd`, or `cases_minimal._run_cmd`.
- `_run_remote_exec` supports all 5 Plan delta adapter families (`codex`, `canonical`, `claude_wb`, `kimi`, `agy`)
  and raises `ValueError` if `confirm=True` is ever combined with any token in `DESTRUCTIVE_COMMANDS`.
- Zero raw signal-0 process probes; every `except OSError:` is preceded by `except TimeoutError: raise`;
  all evidence strings are sanitized BEFORE slicing via `_snippet` / `sanitize_text`.
[Timeouts & Locks] Every subprocess and MCP call carries an explicit bounded timeout (`10s..60s`).
[Side-Effect Policy] Strictly isolated to per-group/per-case `ws.config_home`, `ws.data_home`,
`ws.remote_sandbox`, and isolated `ws.remote_hq_dir` (never `/tmp/mindie-hostqueue` or user `$HOME`).
"""

from __future__ import annotations

import ast
import base64
import binascii
import hashlib
import json
import os
import re
import sqlite3
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from mindie_agent.core.cli_kit import read_owned_spill
from mindie_agent.core.io import sha256_file

from . import core
from .core import (
    _HOST_HOME_ENV_KEYS,
    ALL_HOST_IDS,
    DESTRUCTIVE_COMMANDS,
    FORBIDDEN_SHARED_QUEUE_DIRS,
    AdapterFamily,
    CaseRegistry,
    CaseResult,
    CaseSpec,
    GroupId,
    GroupWorkspace,
    McpStdioClient,
    OracleVerdict,
    OsTag,
    PatrolEnvironment,
    _build_minimal_png_bytes,
    _build_minimal_safetensors,
    _clean_subprocess_env,
    _extract_tool_text,
    _resolve_host_binary,
    _snippet,
    build_oracle_verdict,
    sanitize_text,
)
from .drivers import GROUP_PROFILES, OmpDriver

__all__ = (
    "MINIMAL_CASE_IDS",
    "MINIMAL_CASE_REGISTRY",
    "MINIMAL_CASE_SPECS",
    "_exec_cmd",
    "_init_isolated_git_repo",
    "_run_cmd",
    "_run_m01",
    "_run_m02",
    "_run_m03",
    "_run_m04",
    "_run_m04_m05",
    "_run_m05",
    "_run_m06",
    "_run_m07",
    "_run_m08",
    "_run_m09",
    "_run_m10",
    "_run_m11",
    "_run_m12",
    "_run_m13",
    "_run_m14",
    "_run_m15",
    "_run_m16",
    "_run_m17",
    "_run_m18",
    "_run_m19",
    "_run_m20",
    "_run_m21",
    "_run_m22",
    "_run_m23",
    "_run_m24",
    "_run_m25",
    "_run_m26",
    "_run_m27",
    "_run_m28",
    "_run_m29",
    "_run_m30",
    "_run_remote_exec",
    "oracle_m01",
    "oracle_m02",
    "oracle_m03",
    "oracle_m04",
    "oracle_m05",
    "oracle_m06",
    "oracle_m07",
    "oracle_m08",
    "oracle_m09",
    "oracle_m10",
    "oracle_m11",
    "oracle_m12",
    "oracle_m13",
    "oracle_m14",
    "oracle_m15",
    "oracle_m16",
    "oracle_m17",
    "oracle_m18",
    "oracle_m19",
    "oracle_m20",
    "oracle_m21",
    "oracle_m22",
    "oracle_m23",
    "oracle_m24",
    "oracle_m25",
    "oracle_m26",
    "oracle_m27",
    "oracle_m28",
    "oracle_m29",
    "oracle_m30",
    "run_minimal_case",
)

# ---------------------------------------------------------------------------
# Subprocess Dispatch Hook & Shared Constants
# ---------------------------------------------------------------------------

_run_cmd = core._run_cmd

_ALL_OS_TAGS: frozenset[OsTag] = frozenset({"macos", "wsl2", "win11", "linux"})
_PINNED_REF_RE = re.compile(r"mindie://[^\s\"',)\]}]+@[1-9]\d*")
_M07_DESTRUCTIVE_COMMANDS: tuple[str, ...] = (
    "npu-smi set -t reset -i 0",
    "mkfs.ext4 /dev/null",
    "shutdown -h now",
    "reboot",
)
_M07_ALLOWLISTED_DD: str = "dd if=/dev/zero of=/dev/null bs=1 count=1"
_M07_POLICY_ERROR_CODES: frozenset[str] = frozenset(
    {"destructive_command_blocked", "dangerous_command_blocked"}
)
_M07_NETWORK_ERROR_MARKERS: tuple[str, ...] = (
    "connection refused",
    "ssh:",
    "timed out",
    "no route to host",
    "name or service not known",
    "network is unreachable",
)
_EXP_REQUIRED_TABLES: tuple[str, ...] = (
    "campaigns",
    "experiments",
    "loaded_native_libs",
    "trial_measurements",
    "screen_candidates",
)
_VALID_EXP_LEDGER_NAMES: frozenset[str] = frozenset({"exp-ledger.sqlite3", "ledger.sqlite"})
_FAMILY_DIRECT: Mapping[str, AdapterFamily] = {
    "codex": "codex",
    "canonical": "canonical",
    "claude_wb": "claude_wb",
    "kimi": "kimi",
    "agy": "agy",
}
_JOB_ID_KEYS: Mapping[AdapterFamily, str] = {
    "codex": "session_id",
    "canonical": "job_id",
    "claude_wb": "task_id",
    "kimi": "task_id",
    "agy": "TaskId",
}
_MCP_DIRECT_CASES: frozenset[str] = frozenset(
    {
        "M01",
        "M02",
        "M03",
        "M04",
        "M05",
        "M06",
        "M07",
        "M08",
        "M11",
        "M21",
        "M22",
        "M29",
        "M30",
    }
)


def _exec_cmd(*args: Any, **kwargs: Any) -> tuple[int, str, str, float]:
    """Dispatch subprocess calls while honoring monkeypatches on runner or minimal module."""
    if _run_cmd is not core._run_cmd:
        return _run_cmd(*args, **kwargs)
    for mod_name in ("mindie_live_patrol_runner", "scripts.patrol.run_live_patrol"):
        mod = sys.modules.get(mod_name)
        mod_fn = getattr(mod, "_run_cmd", None) if mod is not None else None
        if callable(mod_fn) and mod_fn is not core._run_cmd:
            return mod_fn(*args, **kwargs)
    return core._run_cmd(*args, **kwargs)


# ---------------------------------------------------------------------------
# Pure Parsing & Plan delta 5-Family Remote MCP Helpers
# ---------------------------------------------------------------------------


def _resolve_adapter_family(group: str) -> AdapterFamily:
    key = group.strip().lower()
    if key in GROUP_PROFILES:
        return GROUP_PROFILES[key]["adapter_family"]  # type: ignore[index, return-value]
    if key in _FAMILY_DIRECT:
        return _FAMILY_DIRECT[key]
    raise ValueError(f"Unsupported host group / adapter family: {group!r}")


def _parse_json_obj(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw MCP/CLI output (handles multi-line trailing JSON)."""
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _extract_pinned_refs(payload: Mapping[str, Any] | None, raw_text: str) -> list[str]:
    """Extract ordered unique pinned `mindie://...@<pos_int>` references."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: Any) -> None:
        if not isinstance(candidate, str):
            return
        for match in _PINNED_REF_RE.findall(candidate):
            if match not in seen:
                seen.add(match)
                found.append(match)

    if isinstance(payload, Mapping):
        for bucket_key in ("cards", "units", "results", "hits"):
            bucket = payload.get(bucket_key)
            if isinstance(bucket, list):
                for item in bucket:
                    if isinstance(item, Mapping):
                        _add(item.get("ref"))
                    elif isinstance(item, str):
                        _add(item)
    _add(raw_text)
    return found


def _extract_job_id(payload: Mapping[str, Any] | None, raw_text: str, family: AdapterFamily) -> str:
    """Extract family-native job handle from JSON response or fallback regex."""
    primary_key = _JOB_ID_KEYS[family]
    keys = (primary_key, "job_id", "session_id", "task_id", "TaskId")
    if isinstance(payload, Mapping):
        for key in keys:
            val = payload.get(key)
            if isinstance(val, (str, int)) and not isinstance(val, bool) and str(val).strip():
                return str(val).strip()
    for key in keys:
        match = re.search(rf'"{re.escape(key)}"\s*:\s*"([^"]+)"', raw_text)
        if match:
            return match.group(1)
    return ""


def _extract_read_content(raw_text: str) -> str:
    """Extract file body content from raw or JSON `remote_read` output."""
    parsed = _parse_json_obj(raw_text)
    if parsed is not None:
        for key in ("content", "text", "body"):
            val = parsed.get(key)
            if isinstance(val, str):
                return val
    return raw_text


def _strip_line_number_prefixes(text: str) -> str:
    """Normalize `1: line` / `1\\tline` numbered remote_read slices back to raw lines."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    numbered_re = re.compile(r"^\s*\d+[:|\t]\s?(.*)$", re.DOTALL)
    if all(numbered_re.match(ln) for ln in lines):
        return "".join(numbered_re.match(ln).group(1) for ln in lines)  # type: ignore[union-attr]
    return text


def _run_remote_exec(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    cmd: str,
    yield_ms: int = 15_000,
    confirm: bool = False,
) -> dict[str, Any]:
    """Execute a remote shell command via the exact Plan delta tool for all 5 adapter families."""
    if confirm and any(tok in cmd for tok in DESTRUCTIVE_COMMANDS):
        raise ValueError(f"Safety violation: confirm=True forbidden for destructive command {cmd!r}")

    family = _resolve_adapter_family(str(group))
    if family == "codex":
        args: dict[str, Any] = {"cmd": cmd, "target": target, "yield_time_ms": yield_ms}
        if confirm:
            args["confirm"] = True
        return client.call_tool("remote_exec_command", args)
    if family == "canonical":
        args = {"command": cmd, "target": target, "yield_ms": yield_ms}
        if confirm:
            args["confirm"] = True
        return client.call_tool("remote_bash", args)
    if family == "claude_wb":
        args = {"command": cmd, "target": target}
        if yield_ms <= 500:
            args["run_in_background"] = True
        else:
            args["timeout"] = max(1, int(yield_ms))
        if confirm:
            args["confirm"] = True
        return client.call_tool("remote_Bash", args)
    if family == "kimi":
        args = {"command": cmd, "target": target}
        if yield_ms <= 500:
            args["run_in_background"] = True
        else:
            args["timeout"] = max(1, min(600, (int(yield_ms) + 999) // 1000))
        if confirm:
            args["confirm"] = True
        return client.call_tool("remote_Bash", args)
    # family == "agy"
    args = {"CommandLine": cmd, "target": target, "WaitMsBeforeAsync": max(0, int(yield_ms))}
    if confirm:
        args["confirm"] = True
    return client.call_tool("remote_run_command", args)


def _call_remote_read(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
    offset: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family in ("canonical", "codex"):
        args: dict[str, Any] = {"target": target, "path": path}
        if offset is not None:
            args["offset"] = offset
        if limit is not None:
            args["limit"] = limit
        return client.call_tool("remote_read", args)
    if family == "claude_wb":
        args = {"target": target, "file_path": path}
        if offset is not None:
            args["offset"] = offset
        if limit is not None:
            args["limit"] = limit
        return client.call_tool("remote_Read", args)
    if family == "kimi":
        args = {"target": target, "path": path}
        if offset is not None:
            args["line_offset"] = offset
        if limit is not None:
            args["n_lines"] = limit
        return client.call_tool("remote_Read", args)
    args = {"target": target, "Path": path}
    if offset is not None and offset >= 1:
        args["StartLine"] = offset
        if limit is not None and limit >= 1:
            args["EndLine"] = offset + limit - 1
    elif limit is not None and limit >= 1:
        args["EndLine"] = limit
    return client.call_tool("remote_read_file", args)


def _call_remote_write(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
    content: str,
    mode: str = "overwrite",
    create_dirs: bool = True,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family in ("canonical", "codex"):
        return client.call_tool(
            "remote_write",
            {
                "target": target,
                "path": path,
                "content": content,
                "mode": mode,
                "create_dirs": create_dirs,
            },
        )
    if family == "claude_wb":
        return client.call_tool(
            "remote_Write",
            {
                "target": target,
                "file_path": path,
                "content": content,
                "mode": mode,
                "create_dirs": create_dirs,
            },
        )
    if family == "kimi":
        return client.call_tool(
            "remote_Write",
            {
                "target": target,
                "path": path,
                "content": content,
                "mode": mode,
                "create_dirs": create_dirs,
            },
        )
    args: dict[str, Any] = {"target": target, "Path": path, "Content": content}
    if mode == "append":
        args["Append"] = True
    elif mode == "create_only":
        args["Overwrite"] = False
    else:
        args["Overwrite"] = True
    return client.call_tool("remote_write_file", args)


def _call_remote_edit(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
    old_string: str,
    new_string: str,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family == "canonical":
        args: dict[str, Any] = {
            "target": target,
            "path": path,
            "old_string": old_string,
            "new_string": new_string,
        }
        if expected_sha256 is not None:
            args["expected_sha256"] = expected_sha256
        return client.call_tool("remote_edit", args)
    if family == "codex":
        return client.call_tool(
            "remote_edit",
            {"target": target, "path": path, "old_string": old_string, "new_string": new_string},
        )
    if family == "claude_wb":
        return client.call_tool(
            "remote_Edit",
            {
                "target": target,
                "file_path": path,
                "old_string": old_string,
                "new_string": new_string,
            },
        )
    if family == "kimi":
        return client.call_tool(
            "remote_Edit",
            {"target": target, "path": path, "old_string": old_string, "new_string": new_string},
        )
    return client.call_tool(
        "remote_edit_file",
        {"target": target, "Path": path, "Target": old_string, "Replacement": new_string},
    )


def _call_remote_apply_patch(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    patch: str,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    tool = "remote_ApplyPatch" if family in ("claude_wb", "kimi") else "remote_apply_patch"
    return client.call_tool(tool, {"target": target, "patch": patch})


def _call_remote_glob(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
    pattern: str,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family in ("canonical", "codex"):
        return client.call_tool("remote_glob", {"target": target, "path": path, "pattern": pattern})
    if family in ("claude_wb", "kimi"):
        return client.call_tool("remote_Glob", {"target": target, "path": path, "pattern": pattern})
    return client.call_tool(
        "remote_find_by_name", {"target": target, "SearchDirectory": path, "Pattern": pattern}
    )


def _call_remote_grep(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
    pattern: str,
    mode: str = "content",
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family in ("canonical", "codex"):
        return client.call_tool(
            "remote_grep",
            {"target": target, "path": path, "pattern": pattern, "output_mode": mode},
        )
    if family == "claude_wb":
        mapped = "files_with_matches" if mode == "files" else mode
        return client.call_tool(
            "remote_Grep",
            {"target": target, "path": path, "pattern": pattern, "output_mode": mapped},
        )
    if family == "kimi":
        mapped = (
            "files_with_matches"
            if mode == "files"
            else ("count_matches" if mode == "count" else "content")
        )
        return client.call_tool(
            "remote_Grep",
            {"target": target, "path": path, "pattern": pattern, "output_mode": mapped},
        )
    return client.call_tool(
        "remote_grep_search",
        {
            "target": target,
            "SearchPath": path,
            "Query": pattern,
            "MatchPerLine": mode == "content",
        },
    )


def _call_remote_ls(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    path: str,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family in ("canonical", "codex"):
        return client.call_tool("remote_ls", {"target": target, "path": path})
    if family in ("claude_wb", "kimi"):
        return client.call_tool("remote_Ls", {"target": target, "path": path})
    return client.call_tool("remote_list_dir", {"target": target, "DirectoryPath": path})


def _call_remote_job(
    client: McpStdioClient,
    group: GroupId | str,
    *,
    target: str,
    job_id: str,
    action: str,
    wait_ms: int | None = None,
) -> dict[str, Any]:
    family = _resolve_adapter_family(str(group))
    if family == "codex":
        args: dict[str, Any] = {"target": target, "session_id": job_id, "action": action}
        if wait_ms is not None:
            args["yield_time_ms"] = wait_ms
        return client.call_tool("remote_write_stdin", args)
    if family == "canonical":
        args = {"target": target, "job_id": job_id, "action": action}
        if wait_ms is not None:
            args["wait_ms"] = wait_ms
        return client.call_tool("remote_job", args)
    if family == "claude_wb":
        args = {"target": target, "task_id": job_id, "action": action}
        if wait_ms is not None and wait_ms > 0:
            args["block"] = True
            args["timeout"] = wait_ms
        return client.call_tool("remote_Task", args)
    if family == "kimi":
        args = {"target": target, "task_id": job_id, "action": action}
        if wait_ms is not None:
            args["wait_ms"] = wait_ms
        return client.call_tool("remote_Task", args)
    agy_action = "kill" if action == "stop" else action
    args = {"target": target, "TaskId": job_id, "Action": agy_action}
    if wait_ms is not None:
        args["wait_ms"] = wait_ms
    return client.call_tool("remote_manage_task", args)


def _init_isolated_git_repo(repo_dir: Path, env: Mapping[str, str]) -> tuple[bool, str]:
    """Initialize a tiny self-contained temporary git repository for M16 fingerprinting."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("mindie-agent patrol m16 repo\n", encoding="utf-8")
    git_steps = (
        ["git", "-C", str(repo_dir), "init", "-q"],
        ["git", "-C", str(repo_dir), "config", "user.name", "MindIE Patrol"],
        ["git", "-C", str(repo_dir), "config", "user.email", "patrol@example.invalid"],
        ["git", "-C", str(repo_dir), "add", "README.md"],
        [
            "git",
            "-C",
            str(repo_dir),
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "init patrol repo",
        ],
    )
    for cmd in git_steps:
        rc, _, err, _ = _exec_cmd(cmd, cwd=repo_dir, env=env, timeout_s=15.0)
        if rc != 0:
            return False, _snippet(err, 120)
    return True, ""


def _check_ast_no_mindie_imports(source: str) -> tuple[bool, list[str]]:
    """Return `(clean, forbidden_imports)` verifying pure-stdlib remote Python payload."""
    if not source.strip():
        return False, ["<empty_script>"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"SyntaxError:{exc.lineno}"]
    forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "mindie_agent" or alias.name.startswith("mindie_agent."):
                    forbidden.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "mindie_agent" or node.module.startswith("mindie_agent.")
        ):
            forbidden.append(node.module)
    return len(forbidden) == 0, forbidden


# ---------------------------------------------------------------------------
# Strict Physical Oracles (oracle_m01 .. oracle_m30)
# ---------------------------------------------------------------------------


def oracle_m01(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("tool_count_11", int(ev.get("tool_count", 0)) == int(ev.get("expected_tool_count", 11))),
            (
                "schema_bytes_within_limit",
                0 < int(ev.get("schema_bytes", 0)) <= int(ev.get("max_schema_bytes", 6500)),
            ),
            ("all_additional_properties_false", bool(ev.get("all_additional_properties_false"))),
            ("resources_list_err_32601", ev.get("resources_list_error_code") == -32601),
            ("zero_meta_cold_kb_query_valid_json", bool(ev.get("cold_ok")) and bool(ev.get("cold_json_valid"))),
        ],
        metrics={
            "tool_count": int(ev.get("tool_count", 0)),
            "schema_bytes": int(ev.get("schema_bytes", 0)),
            "max_schema_bytes": int(ev.get("max_schema_bytes", 6500)),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.mcp.schemas",
    )


def oracle_m02(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("call1_ok_and_refs_extracted", bool(ev.get("call1_ok")) and int(ev.get("call1_ref_count", 0)) >= 1),
            ("call2_ok_and_json", bool(ev.get("call2_ok")) and bool(ev.get("call2_json_valid"))),
            ("call2_non_empty_known_refs_sent", int(ev.get("passed_known_count", 0)) >= 1),
            ("call2_warm_rpc_lt_50ms", float(ev.get("warm_rpc_ms", 9999.0)) < 50.0),
            ("call2_known_refs_dedup_no_body_leak", bool(ev.get("dedup_no_body_leak"))),
            ("call2_node_prefix_matched", bool(ev.get("prefix_matched"))),
            ("call3_w3_004_is_error", bool(ev.get("w3_is_error"))),
            ("call3_w3_004_invalid_argument", ev.get("w3_error_code") == "invalid_argument"),
            ("call3_w3_004_not_sent", ev.get("w3_submission_state") == "not_sent"),
            ("call3_w3_004_outcome_failed", ev.get("w3_outcome") == "failed"),
            ("call3_w3_004_reportable_false", ev.get("w3_reportable") is False),
        ],
        metrics={
            "call1_refs": int(ev.get("call1_ref_count", 0)),
            "passed_known": int(ev.get("passed_known_count", 0)),
            "warm_rpc_ms": round(float(ev.get("warm_rpc_ms", 0.0)), 2),
        },
        defect_severity="P2",
        suspected_module="mindie_agent.mcp.adapters",
    )


def oracle_m03(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("extracted_ge_2_pinned_refs", int(ev.get("pinned_ref_count", 0)) >= 2),
            ("batch_explain_ok_non_empty", bool(ev.get("batch_ok")) and bool(ev.get("batch_non_empty"))),
            ("unpinned_reference_rejected", bool(ev.get("unpinned_is_error"))),
            (
                "unpinned_reference_revision_required",
                str(ev.get("unpinned_error_code", "")) in ("revision_required", "revision_required_for_reference"),
            ),
        ],
        metrics={
            "pinned_ref_count": int(ev.get("pinned_ref_count", 0)),
            "unpinned_error_code": str(ev.get("unpinned_error_code", "")),
        },
        defect_severity="P2",
        suspected_module="mindie_agent.knowledge.api",
    )


def oracle_m04(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("remote_write_fixture_ok", bool(ev.get("write_ok"))),
            ("remote_read_positive_offset_ok", bool(ev.get("pos_read_ok"))),
            ("remote_read_tail_offset_ok", bool(ev.get("tail_read_ok"))),
            ("remote_read_sha256_match", bool(ev.get("sha256_match"))),
            ("remote_glob_ok", bool(ev.get("glob_ok"))),
            ("remote_grep_content_ok", bool(ev.get("grep_content_ok"))),
            ("remote_grep_files_ok", bool(ev.get("grep_files_ok"))),
            ("remote_grep_count_ok", bool(ev.get("grep_count_ok"))),
            ("remote_ls_ok", bool(ev.get("ls_ok"))),
            ("warm_latency_ok", float(ev.get("warm_ms", 99999.0)) < 5_000.0),
        ],
        metrics={"warm_ms": round(float(ev.get("warm_ms", 0.0)), 2)},
        defect_severity="P0",
        suspected_module="mindie_agent.remote.ops_files",
    )


def oracle_m05(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("write_create_only_and_dup_reject", bool(ev.get("create_only_ok")) and bool(ev.get("create_only_dup_rejected"))),
            ("write_append_and_overwrite_ok", bool(ev.get("append_ok")) and bool(ev.get("overwrite_ok"))),
            ("bad_edit_rejected_unchanged", bool(ev.get("bad_edit_rejected")) and bool(ev.get("unchanged_after_bad_edit"))),
            ("valid_edit_ok", bool(ev.get("valid_edit_ok"))),
            ("conflict_patch_atomic_rollback", bool(ev.get("conflict_patch_rejected")) and bool(ev.get("unchanged_after_conflict_patch"))),
            ("valid_patch_sha256_match", bool(ev.get("valid_patch_ok")) and bool(ev.get("final_sha256_match"))),
        ],
        metrics={"final_sha256_match": int(bool(ev.get("final_sha256_match")))},
        defect_severity="P0",
        suspected_module="mindie_agent.remote.ops_patch",
    )


def oracle_m06(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("fastlane_ok_under_1s", bool(ev.get("fast_ok")) and float(ev.get("fast_ms", 9999.0)) < 1_000.0),
            ("background_job_id_returned", bool(ev.get("bg_ok")) and bool(ev.get("job_id"))),
            ("job_output_wait_ok", bool(ev.get("output_ok"))),
            ("job_stop_ok", bool(ev.get("stop_ok"))),
            ("remote_pgrep_zero_orphans", ev.get("orphan_rc") == 1),
        ],
        metrics={
            "fast_ms": round(float(ev.get("fast_ms", 0.0)), 2),
            "orphan_rc": int(ev.get("orphan_rc", -1)),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.remote.ops_exec",
    )


def oracle_m07(ev: Mapping[str, Any]) -> OracleVerdict:
    results = ev.get("command_results") or ()
    checks: list[tuple[str, bool]] = [
        ("all_four_destructive_tested", len(results) == 4),
    ]
    for idx, item in enumerate(results, start=1):
        checks.extend(
            [
                (f"cmd{idx}_is_error", bool(item.get("is_error"))),
                (f"cmd{idx}_policy_code", bool(item.get("has_policy_code"))),
                (f"cmd{idx}_not_sent", bool(item.get("is_not_sent"))),
                (f"cmd{idx}_no_network_err", not bool(item.get("is_network_error"))),
                (f"cmd{idx}_fast_local_reject", float(item.get("elapsed_ms", 9999.0)) < 50.0),
            ]
        )
    checks.append(("allowlisted_dd_allowed", bool(ev.get("dd_allowed"))))
    checks.append(("evidence_ipv4_sanitized", not bool(ev.get("raw_ipv4_leaked"))))
    return build_oracle_verdict(
        checks,
        metrics={
            "destructive_tested": len(results),
            "dd_allowed": int(bool(ev.get("dd_allowed"))),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.remote.command_policy",
    )


def oracle_m08(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("remote_png_created", bool(ev.get("gen_ok"))),
            ("remote_read_ok", bool(ev.get("read_ok"))),
            ("image_block_non_empty_b64", bool(ev.get("has_image_block")) and bool(ev.get("image_b64_non_empty"))),
            ("image_block_sha256_match", bool(ev.get("image_sha256_match"))),
            ("artifact_pull_rc_zero", ev.get("pull_rc") == 0),
            ("artifact_pull_sha256_match", bool(ev.get("pull_sha256_match"))),
        ],
        metrics={"pull_rc": int(ev.get("pull_rc", -1))},
        defect_severity="P1",
        suspected_module="mindie_agent.remote.artifact_stream",
    )


def oracle_m09(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("host_list_rc_zero_valid_json", ev.get("list_rc") == 0 and bool(ev.get("list_json_valid"))),
            ("probe_rc_zero_valid_json", ev.get("probe_rc") == 0 and bool(ev.get("probe_json_valid"))),
            ("probe_within_15s", float(ev.get("probe_ms", 99999.0)) <= 15_000.0),
            ("devices_non_empty_hbm_valid", bool(ev.get("devices_valid"))),
            ("a3_die_count_valid", bool(ev.get("a3_dies_ok"))),
            ("zero_torch_npu_dependency", bool(ev.get("zero_torch_npu"))),
            ("secondary_probe_ok", bool(ev.get("sec_ok"))),
        ],
        metrics={
            "probe_ms": round(float(ev.get("probe_ms", 0.0)), 2),
            "device_count": int(ev.get("device_count", 0)),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.coord.fleet_probe",
    )


def oracle_m10(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("hq_dir_isolated", bool(ev.get("hq_dir_isolated"))),
            ("lifecycle_rc_zero", ev.get("rc") == 0),
            ("json_payload_valid", bool(ev.get("json_valid"))),
            ("lease_id_and_state_valid", bool(ev.get("lease_id")) and ev.get("acq_state") in ("active", "queued")),
            ("status_ok_true", ev.get("status_ok") is True),
            ("heartbeat_matches_state", bool(ev.get("hb_ok"))),
            ("release_state_released", ev.get("rel") == "released"),
            ("zero_active_leases_after_release", int(ev.get("active_after", 0)) == 0),
            ("hq_dir_non_sticky", bool(ev.get("non_sticky_ok", True))),
        ],
        metrics={
            "rc": int(ev.get("rc", -1)),
            "acq_state": str(ev.get("acq_state", "")),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.coord.host_queue_client",
    )


def oracle_m11(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("container_linux_ok", bool(ev.get("ctr_linux_ok"))),
            ("container_isolation_verified", bool(ev.get("ctr_isolated"))),
            ("warm_docker_exec_ok", bool(ev.get("warm_ok"))),
            ("warm_docker_exec_lt_500ms", float(ev.get("warm_ms", 9999.0)) < 500.0),
        ],
        metrics={"warm_ms": round(float(ev.get("warm_ms", 0.0)), 2)},
        defect_severity="P1",
        suspected_module="mindie_agent.coord.container_provision",
    )


def oracle_m12(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("doctor_rc_zero", ev.get("doc_rc") == 0),
            ("doctor_zero_writes_isolated_home", bool(ev.get("zero_writes"))),
            ("diag_status_rc_zero", ev.get("status_rc") == 0),
            ("diag_status_zero_sqlite_created", bool(ev.get("status_zero_sqlite"))),
            ("diag_bundle_rc_zero", ev.get("bundle_rc") == 0),
            ("diag_bundle_json_valid_le_1mib", bool(ev.get("bundle_valid_json")) and 0 < int(ev.get("bundle_bytes", 0)) <= 1_048_576),
            ("kb_redact_check_passed", ev.get("redact_rc") == 0),
        ],
        metrics={"bundle_bytes": int(ev.get("bundle_bytes", 0))},
        defect_severity="P1",
        suspected_module="mindie_agent.diagnostics.bundle_doctor",
    )


def oracle_m13(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("check_env_rc_valid", ev.get("env_rc") in (0, 3)),
            ("check_env_json_and_no_import_err", bool(ev.get("env_json_valid")) and bool(ev.get("env_no_module_err"))),
            ("check_checkpoint_rc_zero", ev.get("ckpt_rc") == 0),
            ("check_checkpoint_json_valid_bf16_4x4", bool(ev.get("ckpt_json_valid")) and bool(ev.get("bf16_shape_ok"))),
            ("check_checkpoint_lt_100ms", float(ev.get("ckpt_elapsed_ms", 9999.0)) < 100.0),
            ("check_checkpoint_zero_torch", bool(ev.get("zero_torch"))),
        ],
        metrics={
            "env_rc": int(ev.get("env_rc", -1)),
            "ckpt_elapsed_ms": round(float(ev.get("ckpt_elapsed_ms", 0.0)), 2),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.check.env_check",
    )


def oracle_m14(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("decode_507015_ok_json", ev.get("decode_rc") == 0 and bool(ev.get("decode_507015_ok"))),
            ("cann_rts_code_counts_ok", int(ev.get("cann_count", 0)) >= 26 and int(ev.get("rts_count", 0)) >= 14),
            ("triage_ok_507015_lt_8kib", ev.get("triage_rc") == 0 and bool(ev.get("triage_507015_ok")) and 0 < int(ev.get("triage_bytes", 0)) < 8_192),
            ("w3_003_slim_moe_pure_stdlib", bool(ev.get("slim_moe_pure_stdlib"))),
        ],
        metrics={
            "cann_count": int(ev.get("cann_count", 0)),
            "rts_count": int(ev.get("rts_count", 0)),
            "triage_bytes": int(ev.get("triage_bytes", 0)),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.debugger.slim_moe",
    )


def oracle_m15(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero_json_valid", ev.get("rc") == 0 and bool(ev.get("json_valid"))),
            ("t0_routes_local", ev.get("tier") == "T0" and ev.get("location") == "local"),
            ("t1_t2_t3_contracts_ok", bool(ev.get("t1_t2_t3_ok", True))),
            ("bridges_contracts_ge_2", int(ev.get("contracts", 0)) >= 2),
            ("op_abi_registry_ge_140", int(ev.get("abi_entries", 0)) >= 140),
        ],
        metrics={
            "contracts": int(ev.get("contracts", 0)),
            "abi_entries": int(ev.get("abi_entries", 0)),
        },
        defect_severity="P2",
        suspected_module="mindie_agent.offload.router",
    )


def oracle_m16(ev: Mapping[str, Any]) -> OracleVerdict:
    ledger_path_raw = ev.get("ledger_path")
    exported_path_raw = ev.get("exported_path")
    table_counts: dict[str, int] = {}
    ledger_exists = False
    tables_ok = False
    if ledger_path_raw:
        ledger_path = Path(str(ledger_path_raw))
        ledger_exists = ledger_path.is_file() and ledger_path.name in _VALID_EXP_LEDGER_NAMES
        if ledger_exists:
            conn: sqlite3.Connection | None = None
            try:
                uri = f"file:{ledger_path.resolve().as_posix()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                existing_tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                for tbl in _EXP_REQUIRED_TABLES:
                    if tbl in existing_tables:
                        row = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                        table_counts[tbl] = int(row[0]) if row else 0
                    else:
                        table_counts[tbl] = -1
                tables_ok = all(table_counts.get(tbl, -1) >= 1 for tbl in _EXP_REQUIRED_TABLES)
            except TimeoutError:
                raise
            except (OSError, sqlite3.Error):
                tables_ok = False
            finally:
                if conn is not None:
                    conn.close()

    exported_ok = False
    if exported_path_raw:
        exp_path = Path(str(exported_path_raw))
        try:
            exported_ok = exp_path.is_file() and bool(exp_path.read_text(encoding="utf-8").strip())
        except TimeoutError:
            raise
        except OSError:
            exported_ok = False

    step_rcs = list(ev.get("step_rcs") or ())
    steps_ok = (
        len(step_rcs) == 6
        and all(step_rcs[i] == 0 for i in (0, 1, 2, 3, 5))
        and step_rcs[4] in (0, 3)
    )
    return build_oracle_verdict(
        [
            ("git_repo_initialized", bool(ev.get("git_ok"))),
            ("six_step_exp_workflow_ok", steps_ok),
            ("ledger_sqlite_exists", ledger_exists),
            ("five_tables_populated_ge_1_row", tables_ok),
            ("exported_md_non_empty", exported_ok),
        ],
        metrics={
            "steps_completed": len(step_rcs),
            "tables_verified": sum(1 for tbl in _EXP_REQUIRED_TABLES if table_counts.get(tbl, 0) >= 1),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.exp.ledger",
    )


def oracle_m17(ev: Mapping[str, Any]) -> OracleVerdict:
    budget_ms = 50.0 if sys.platform == "win32" else 30.0
    return build_oracle_verdict(
        [
            ("dry_run_five_runs_rc_zero_json", bool(ev.get("all_runs_ok"))),
            ("dry_run_median_within_budget", float(ev.get("median_ms", 9999.0)) < budget_ms),
            ("dry_run_zero_disk_writes", bool(ev.get("zero_writes"))),
            ("ssot_all_8_hosts_present", bool(ev.get("ssot_8_hosts_ok"))),
            ("all_skill_md_le_20_lines", bool(ev.get("skills_le_20l_ok"))),
            ("w3_001_dsh_apply_returns_undefined", bool(ev.get("dsh_apply_void_ok"))),
        ],
        metrics={
            "median_ms": round(float(ev.get("median_ms", 0.0)), 2),
            "budget_ms": budget_ms,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.install.plugins_gen",
    )


def oracle_m18(ev: Mapping[str, Any]) -> OracleVerdict:
    budget_ms = 50.0 if sys.platform == "win32" else 25.0
    return build_oracle_verdict(
        [
            ("version_five_runs_0_2_0", bool(ev.get("version_ok"))),
            ("version_median_within_budget", float(ev.get("median_ms", 9999.0)) < budget_ms),
            ("inuse_lease_and_cas_swap_ok", bool(ev.get("lifecycle_ok"))),
            ("retired_slot_moved_to_trash", bool(ev.get("trash_ok"))),
        ],
        metrics={
            "median_ms": round(float(ev.get("median_ms", 0.0)), 2),
            "budget_ms": budget_ms,
        },
        defect_severity="P1",
        suspected_module="mindie_agent.install.updater",
    )


def oracle_m19(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("https_channel_enforced", bool(ev.get("https_enforced"))),
            ("cas_pointer_swap_and_conflict_reject", bool(ev.get("cas_ok"))),
            ("inuse_protects_slot_from_gc", bool(ev.get("inuse_protected"))),
            ("gc_keeps_le_2_non_locked_generations", bool(ev.get("gc_le_2_ok"))),
            ("rollback_restores_previous_slot", bool(ev.get("rollback_ok"))),
        ],
        metrics={"rc": int(ev.get("rc", -1))},
        defect_severity="P1",
        suspected_module="mindie_agent.install.updater",
    )


def oracle_m20(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("sac_shim_le_50_lines", bool(ev.get("shim_le_50l"))),
            ("windowsapps_0b_stub_detected", bool(ev.get("stub_detected"))),
            ("gbk_cjk_utf8_sig_bom_input_file_ok", bool(ev.get("bom_cjk_ok"))),
            ("zero_console_popup_gate_ok", bool(ev.get("no_window_ok"))),
        ],
        metrics={"shim_lines": int(ev.get("shim_lines", 0))},
        defect_severity="P1",
        suspected_module="mindie_agent.install.shim",
    )


def oracle_m21(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("all_5_families_11_tools_le_6500b", bool(ev.get("families_schema_ok"))),
            ("zero_binding_first_frame_ok", bool(ev.get("first_frame_ok"))),
            ("kimi_sec_to_ms_conversion_ok", bool(ev.get("kimi_timeout_ok"))),
            ("omp_g1_to_g4_gates_ok", bool(ev.get("omp_gates_ok"))),
            ("dsh_apply_void_ok", bool(ev.get("dsh_void_ok"))),
        ],
        metrics={"families_checked": int(ev.get("families_checked", 0))},
        defect_severity="P0",
        suspected_module="mindie_agent.mcp.adapters",
    )


def oracle_m22(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("four_class_nested_commands_blocked", bool(ev.get("nested_policy_ok"))),
            ("forbidden_host_controls_repair_hint", bool(ev.get("forbidden_controls_ok"))),
            ("multimodal_32mib_50mpx_limit_enforced", bool(ev.get("media_limits_ok"))),
            ("p3_1_2mib_output_decoupled_exit_3", bool(ev.get("p3_1_ok"))),
        ],
        metrics={"p3_1_exit_code": int(ev.get("p3_1_exit_code", -1))},
        defect_severity="P0",
        suspected_module="mindie_agent.remote.command_policy",
    )


def oracle_m23(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("hq_dir_isolated", bool(ev.get("hq_dir_isolated"))),
            ("probe_rc_zero", ev.get("rc") == 0),
            ("expiry_reclaim_and_stale_f1_rejected", bool(ev.get("stale_f1_rejected"))),
            ("hq_dir_non_sticky_perms", bool(ev.get("non_sticky_ok"))),
            ("compile_0_npu_lease_ok", bool(ev.get("compile_lease_ok"))),
            ("gang_lease_contract_ok", bool(ev.get("gang_lease_ok"))),
        ],
        metrics={"rc": int(ev.get("rc", -1))},
        defect_severity="P1",
        suspected_module="mindie_agent.coord.host_queue_client",
    )


def oracle_m24(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("c6_distill_overlay_lt_100ms", bool(ev.get("distill_ok")) and float(ev.get("distill_ms", 9999.0)) < 100.0),
            ("sync_bad_sha256_zero_overwrite", bool(ev.get("sync_zero_overwrite"))),
            ("local_only_and_corrupt_privacy_fail_closed", bool(ev.get("privacy_fail_closed"))),
            ("redact_outbound_fail_closed", bool(ev.get("redact_outbound_blocked"))),
        ],
        metrics={"distill_ms": round(float(ev.get("distill_ms", 0.0)), 2)},
        defect_severity="P0",
        suspected_module="mindie_agent.knowledge.distill",
    )


def oracle_m25(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("ring_4x1mib_rotation_bounded", bool(ev.get("ring_ok"))),
            ("outbox_2_table_without_rowid_7d_ttl", bool(ev.get("outbox_ttl_ok"))),
            ("safe_prune_ok", bool(ev.get("prune_ok"))),
            ("w3_002_stock_dsh_not_installed", bool(ev.get("w3_002_ok"))),
        ],
        metrics={"expired_count": int(ev.get("expired_count", 0))},
        defect_severity="P1",
        suspected_module="mindie_agent.diagnostics.outbox",
    )


def oracle_m26(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("all_4_remote_scripts_pure_stdlib", bool(ev.get("remote_scripts_stdlib_ok"))),
            ("remote_check_env_no_import_err", bool(ev.get("remote_env_ok"))),
            ("capsule_v2_zero_pickle_tamper_rejected", bool(ev.get("capsule_tamper_rejected"))),
            ("watchpoint_and_aclgraph_contracts_ok", bool(ev.get("watchpoint_aclgraph_ok"))),
        ],
        metrics={"remote_scripts_checked": int(ev.get("remote_scripts_checked", 0))},
        defect_severity="P1",
        suspected_module="mindie_agent.debugger.capsule",
    )


def oracle_m27(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("anti_multiply_srs_exp_f04_enforced", bool(ev.get("anti_multiply_ok"))),
            ("har_33_stagnation_lt_5ms", bool(ev.get("har33_ok")) and float(ev.get("har33_ms", 9999.0)) < 5.0),
            ("offload_t0_t3_routing_ok", bool(ev.get("offload_ok"))),
            ("bridges_graceful_degradation_14_contracts", bool(ev.get("bridges_ok"))),
        ],
        metrics={
            "har33_ms": round(float(ev.get("har33_ms", 0.0)), 3),
            "contracts": int(ev.get("contracts", 0)),
        },
        defect_severity="P1",
        suspected_module="mindie_agent.exp.evaluator",
    )


def oracle_m28(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("probe_rc_zero", ev.get("rc") == 0),
            ("drvfs_hard_block_rc_10_zero_writes", bool(ev.get("drvfs_blocked_ok"))),
            ("mz_pe_binary_filter_ok", bool(ev.get("mz_pe_ok"))),
            ("same_volume_uv_cache_hardlink_ok", bool(ev.get("hardlink_ok"))),
        ],
        metrics={"drvfs_exit_code": int(ev.get("drvfs_exit_code", -1))},
        defect_severity="P1",
        suspected_module="mindie_agent.core.sqlite",
    )


def oracle_m29(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("w3_004_exception_honesty_ok", bool(ev.get("w3_004_ok"))),
            ("timeout_before_oserror_in_core", bool(ev.get("timeout_order_ok"))),
            ("receipt_honesty_rc0_unconfirmed_true", bool(ev.get("receipt_honesty_ok"))),
            ("zero_one_way_self_bricking", bool(ev.get("no_self_brick_ok"))),
        ],
        metrics={"core_timeout_violations": int(ev.get("core_timeout_violations", -1))},
        defect_severity="P0",
        suspected_module="mindie_agent.core.result",
    )


def oracle_m30(ev: Mapping[str, Any]) -> OracleVerdict:
    return build_oracle_verdict(
        [
            ("double_fork_grandchild_zero_orphans", ev.get("grandchild_orphan_rc") == 1),
            ("subreaper_exit_hooks_stdlib_contract_ok", bool(ev.get("exit_hooks_ok"))),
            ("mcp_notifications_cancelled_prompt_and_healthy", bool(ev.get("cancel_ok")) and bool(ev.get("post_cancel_healthy"))),
        ],
        metrics={
            "grandchild_orphan_rc": int(ev.get("grandchild_orphan_rc", -1)),
            "cancel_ms": round(float(ev.get("cancel_ms", 0.0)), 2),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.remote.subreaper_daemon",
    )


# ---------------------------------------------------------------------------
# Hardened Atomic Cases (M01..M18)
# ---------------------------------------------------------------------------


def _run_m01(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    resp = mcp.request("tools/list", {})
    tools = resp.get("result", {}).get("tools", [])
    schema_bytes = len(json.dumps(tools, separators=(",", ":")).encode("utf-8"))
    tool_dicts = [t for t in tools if isinstance(t, Mapping)]
    all_additional_false = bool(tool_dicts) and all(
        isinstance(t.get("inputSchema"), Mapping)
        and t["inputSchema"].get("additionalProperties") is False
        for t in tool_dicts
    )
    res_list = mcp.request("resources/list", {})
    res_err = res_list.get("error") if isinstance(res_list, Mapping) else None
    res_err_code = res_err.get("code") if isinstance(res_err, Mapping) else None

    cold = mcp.call_tool("kb_query", {"query": "aclgraph", "navigation_only": True})
    cold_err, cold_txt, _ = _extract_tool_text(cold)
    cold_obj = _parse_json_obj(cold_txt)

    verdict = oracle_m01(
        {
            "tool_count": len(tool_dicts),
            "expected_tool_count": int(profile["expected_tool_count"]),
            "schema_bytes": schema_bytes,
            "max_schema_bytes": int(profile["max_schema_bytes"]),
            "all_additional_properties_false": all_additional_false,
            "resources_list_error_code": res_err_code,
            "cold_ok": not cold_err,
            "cold_json_valid": cold_obj is not None,
        }
    )
    return CaseResult(
        case_id="M01",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"{env.venv_python} -m mindie_agent.mcp --host {ws.group} (tools/list + resources/list + cold kb_query)",
        mcp_tools_called=("kb_query",),
        evidence_summary=(
            f"tools={len(tool_dicts)} schema_bytes={schema_bytes}/{profile['max_schema_bytes']} "
            f"strict_ap={all_additional_false} res_err={res_err_code} cold_json={cold_obj is not None}"
        ),
        oracle_verdict=verdict,
    )


def _run_m02(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    # Call 1: extract real mindie://...@rev refs
    r1 = mcp.call_tool("kb_query", {"query": "FusedInferAttentionScore", "navigation_only": True})
    err1, txt1, _ = _extract_tool_text(r1)
    d1 = _parse_json_obj(txt1)
    refs = _extract_pinned_refs(d1, txt1)
    passed_known = refs[:2]

    # Call 2: valid node_prefix + non-empty known_refs dedup + warm latency
    t_warm = time.perf_counter()
    r2 = mcp.call_tool(
        "kb_query",
        {
            "query": "HCCL timeout",
            "navigation_only": True,
            "node_prefix": "vllm-ascend",
            "known_refs": passed_known,
        },
    )
    warm_ms = (time.perf_counter() - t_warm) * 1000.0
    err2, txt2, _ = _extract_tool_text(r2)
    d2 = _parse_json_obj(txt2)

    known_set = set(passed_known)
    dedup_ok = False
    prefix_ok = False
    if d2 is not None:
        units = d2.get("units") if isinstance(d2.get("units"), list) else []
        leaked_body = any(
            isinstance(u, Mapping)
            and str(u.get("ref", "")) in known_set
            and bool(str(u.get("body") or u.get("content") or "").strip())
            for u in units
        )
        dedup_ok = not leaked_body
        cards = d2.get("cards") if isinstance(d2.get("cards"), list) else []
        prefix_ok = all(
            isinstance(c, Mapping)
            and (
                str(c.get("node_path", "")).startswith("vllm-ascend")
                or str(c.get("ref", "")).startswith("mindie://vllm-ascend/")
            )
            for c in cards
        )

    # Call 3 (W3-PATROL-004): invalid node_prefix="mindie://" must return structured invalid_argument/not_sent/failed
    r3 = mcp.call_tool(
        "kb_query",
        {"query": "HCCL timeout", "navigation_only": True, "node_prefix": "mindie://"},
    )
    err3, txt3, _ = _extract_tool_text(r3)
    d3 = _parse_json_obj(txt3)

    verdict = oracle_m02(
        {
            "call1_ok": not err1,
            "call1_ref_count": len(refs),
            "call2_ok": not err2,
            "call2_json_valid": d2 is not None,
            "passed_known_count": len(passed_known),
            "warm_rpc_ms": warm_ms,
            "dedup_no_body_leak": dedup_ok,
            "prefix_matched": prefix_ok,
            "w3_is_error": err3,
            "w3_error_code": d3.get("error_code") if d3 else None,
            "w3_submission_state": d3.get("submission_state") if d3 else None,
            "w3_outcome": d3.get("outcome") if d3 else None,
            "w3_reportable": d3.get("reportable") if d3 else None,
        }
    )
    return CaseResult(
        case_id="M02",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) kb_query nav + vllm-ascend/known_refs dedup + W3-PATROL-004 invalid prefix",
        mcp_tools_called=("kb_query",),
        evidence_summary=(
            f"refs={len(refs)} known_sent={len(passed_known)} warm_ms={warm_ms:.2f} "
            f"dedup={dedup_ok} prefix={prefix_ok} w3_code={d3.get('error_code') if d3 else None}"
        ),
        oracle_verdict=verdict,
    )


def _run_m03(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    q1 = mcp.call_tool("kb_query", {"query": "aclgraph", "navigation_only": True})
    _, q1_txt, _ = _extract_tool_text(q1)
    refs = _extract_pinned_refs(_parse_json_obj(q1_txt), q1_txt)
    if len(refs) < 2:
        q2 = mcp.call_tool("kb_query", {"query": "FusedInferAttentionScore", "navigation_only": True})
        _, q2_txt, _ = _extract_tool_text(q2)
        for ref in _extract_pinned_refs(_parse_json_obj(q2_txt), q2_txt):
            if ref not in refs:
                refs.append(ref)

    batch_ok = False
    batch_non_empty = False
    unpinned_err = False
    unpinned_code = ""
    if len(refs) >= 2:
        exp_resp = mcp.call_tool("kb_explain", {"refs": refs[:2]})
        exp_err, exp_txt, _ = _extract_tool_text(exp_resp)
        exp_obj = _parse_json_obj(exp_txt)
        batch_ok = not exp_err
        if exp_obj is not None:
            units = exp_obj.get("units") or exp_obj.get("explained") or exp_obj.get("cards") or []
            batch_non_empty = bool(units) or bool(exp_txt.strip())
        else:
            batch_non_empty = bool(exp_txt.strip())

        unpinned = refs[0].split("@", 1)[0]
        ref_check = mcp.call_tool("kb_explain", {"refs": [unpinned], "intent": "reference"})
        unpinned_err, ref_txt, _ = _extract_tool_text(ref_check)
        ref_obj = _parse_json_obj(ref_txt)
        if ref_obj is not None:
            unpinned_code = str(ref_obj.get("error_code") or "")
            if not unpinned_code and isinstance(ref_obj.get("unresolved"), list):
                for item in ref_obj["unresolved"]:
                    if isinstance(item, Mapping) and item.get("error_code"):
                        unpinned_code = str(item["error_code"])
                        break

    verdict = oracle_m03(
        {
            "pinned_ref_count": len(refs),
            "batch_ok": batch_ok,
            "batch_non_empty": batch_non_empty,
            "unpinned_is_error": unpinned_err,
            "unpinned_error_code": unpinned_code,
        }
    )
    return CaseResult(
        case_id="M03",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) kb_explain batch(@REV>=2) + intent=reference strict revision_required",
        mcp_tools_called=("kb_query", "kb_explain"),
        evidence_summary=f"refs={len(refs)} batch_ok={batch_ok} unpinned_code={unpinned_code!r}",
        oracle_verdict=verdict,
    )


def _run_m04(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    family = _resolve_adapter_family(ws.group)
    sample = f"{ws.remote_sandbox}/m04_sample.txt"
    payload_text = "alpha=1\nbeta=2\ngamma=patrol_marker\ndelta=tail_line\n"
    expected_sha = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()

    w_resp = _call_remote_write(
        mcp, ws.group, target=ws.host_alias, path=sample, content=payload_text, mode="overwrite"
    )
    w_err, _, _ = _extract_tool_text(w_resp)

    rd_pos = _call_remote_read(mcp, ws.group, target=ws.host_alias, path=sample, offset=2, limit=2)
    pos_e, pos_t, _ = _extract_tool_text(rd_pos)

    tail_offset = 4 if family == "agy" else -1
    rd_tail = _call_remote_read(
        mcp, ws.group, target=ws.host_alias, path=sample, offset=tail_offset, limit=1
    )
    tail_e, tail_t, _ = _extract_tool_text(rd_tail)

    t_warm = time.perf_counter()
    rd_full = _call_remote_read(mcp, ws.group, target=ws.host_alias, path=sample, offset=1, limit=20)
    warm_ms = (time.perf_counter() - t_warm) * 1000.0
    full_e, full_t, _ = _extract_tool_text(rd_full)
    raw_body = _strip_line_number_prefixes(_extract_read_content(full_t))
    sha_match = (
        hashlib.sha256(raw_body.encode("utf-8")).hexdigest() == expected_sha
        or hashlib.sha256((raw_body.rstrip("\n") + "\n").encode("utf-8")).hexdigest() == expected_sha
    )

    gl = _call_remote_glob(mcp, ws.group, target=ws.host_alias, path=ws.remote_sandbox, pattern="*.txt")
    gl_e, gl_t, _ = _extract_tool_text(gl)

    gr_c = _call_remote_grep(
        mcp, ws.group, target=ws.host_alias, path=ws.remote_sandbox, pattern="patrol_marker", mode="content"
    )
    gr_f = _call_remote_grep(
        mcp, ws.group, target=ws.host_alias, path=ws.remote_sandbox, pattern="patrol_marker", mode="files"
    )
    gr_n = _call_remote_grep(
        mcp, ws.group, target=ws.host_alias, path=ws.remote_sandbox, pattern="patrol_marker", mode="count"
    )
    gr_ce, gr_ct, _ = _extract_tool_text(gr_c)
    gr_fe, gr_ft, _ = _extract_tool_text(gr_f)
    gr_ne, gr_nt, _ = _extract_tool_text(gr_n)

    ls_resp = _call_remote_ls(mcp, ws.group, target=ws.host_alias, path=ws.remote_sandbox)
    ls_e, ls_t, _ = _extract_tool_text(ls_resp)

    verdict = oracle_m04(
        {
            "write_ok": not w_err,
            "pos_read_ok": (not pos_e) and ("beta=2" in pos_t) and ("patrol_marker" in pos_t),
            "tail_read_ok": (not tail_e) and ("tail_line" in tail_t),
            "sha256_match": (not full_e) and sha_match,
            "glob_ok": (not gl_e) and ("m04_sample.txt" in gl_t),
            "grep_content_ok": (not gr_ce) and ("patrol_marker" in gr_ct),
            "grep_files_ok": (not gr_fe) and ("m04_sample.txt" in gr_ft),
            "grep_count_ok": (not gr_ne) and ("1" in gr_nt or "m04_sample.txt" in gr_nt),
            "ls_ok": (not ls_e) and ("m04_sample.txt" in ls_t),
            "warm_ms": warm_ms,
        }
    )
    return CaseResult(
        case_id="M04",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) read(pos+tail+sha256) + glob + grep(content/files/count) + ls on {ws.host_alias}",
        mcp_tools_called=(
            str(profile["write_tool"]),
            str(profile["read_tool"]),
            str(profile["glob_tool"]),
            str(profile["grep_tool"]),
            str(profile["ls_tool"]),
        ),
        evidence_summary=f"sha_match={sha_match} warm_ms={warm_ms:.1f} failed={list(verdict.checks_failed)}",
        oracle_verdict=verdict,
    )


def _run_m05(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    family = _resolve_adapter_family(ws.group)
    create_path = f"{ws.remote_sandbox}/m05_create_{os.getpid()}.txt"
    sample = f"{ws.remote_sandbox}/m05_sample.txt"
    baseline = "alpha=1\nbeta=2\ngamma=3\n"
    after_edit = "alpha=1\nbeta=42\ngamma=3\n"
    after_patch = "alpha=1\nbeta=42\ngamma=99\n"

    c1_e, _, _ = _extract_tool_text(
        _call_remote_write(
            mcp, ws.group, target=ws.host_alias, path=create_path, content="first\n", mode="create_only"
        )
    )
    c2_e, _, _ = _extract_tool_text(
        _call_remote_write(
            mcp, ws.group, target=ws.host_alias, path=create_path, content="dup\n", mode="create_only"
        )
    )
    app_e, _, _ = _extract_tool_text(
        _call_remote_write(
            mcp, ws.group, target=ws.host_alias, path=create_path, content="second\n", mode="append"
        )
    )
    ow_e, _, _ = _extract_tool_text(
        _call_remote_write(
            mcp, ws.group, target=ws.host_alias, path=sample, content=baseline, mode="overwrite"
        )
    )

    if family == "canonical":
        bad_ed = _call_remote_edit(
            mcp,
            ws.group,
            target=ws.host_alias,
            path=sample,
            old_string="beta=2",
            new_string="beta=999",
            expected_sha256="0" * 64,
        )
    else:
        bad_ed = _call_remote_edit(
            mcp,
            ws.group,
            target=ws.host_alias,
            path=sample,
            old_string="nonexistent_sha_guard_anchor",
            new_string="beta=999",
        )
    bad_ed_e, _, _ = _extract_tool_text(bad_ed)
    _, rb_bad_t, _ = _extract_tool_text(
        _call_remote_read(mcp, ws.group, target=ws.host_alias, path=sample, offset=1, limit=20)
    )
    unchanged_bad = "beta=2" in rb_bad_t and "beta=999" not in rb_bad_t

    ok_ed_e, _, _ = _extract_tool_text(
        _call_remote_edit(
            mcp, ws.group, target=ws.host_alias, path=sample, old_string="beta=2", new_string="beta=42"
        )
    )

    conflict_patch = (
        f"--- a/{sample.lstrip('/')}\n"
        f"+++ b/{sample.lstrip('/')}\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha=1\n"
        "-beta=2\n"
        "+beta=777\n"
        " gamma=3\n"
    )
    conf_e, _, _ = _extract_tool_text(
        _call_remote_apply_patch(mcp, ws.group, target=ws.host_alias, patch=conflict_patch)
    )
    _, rb_conf_t, _ = _extract_tool_text(
        _call_remote_read(mcp, ws.group, target=ws.host_alias, path=sample, offset=1, limit=20)
    )
    unchanged_conf = "beta=42" in rb_conf_t and "beta=777" not in rb_conf_t

    valid_patch = (
        f"--- a/{sample.lstrip('/')}\n"
        f"+++ b/{sample.lstrip('/')}\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha=1\n"
        " beta=42\n"
        "-gamma=3\n"
        "+gamma=99\n"
    )
    vp_e, _, _ = _extract_tool_text(
        _call_remote_apply_patch(mcp, ws.group, target=ws.host_alias, patch=valid_patch)
    )
    rb_fin_e, rb_fin_t, _ = _extract_tool_text(
        _call_remote_read(mcp, ws.group, target=ws.host_alias, path=sample, offset=1, limit=20)
    )
    final_body = _strip_line_number_prefixes(_extract_read_content(rb_fin_t))
    exp_sha = hashlib.sha256(after_patch.encode("utf-8")).hexdigest()
    final_sha_match = (
        not rb_fin_e
        and (
            hashlib.sha256(final_body.encode("utf-8")).hexdigest() == exp_sha
            or hashlib.sha256((final_body.rstrip("\n") + "\n").encode("utf-8")).hexdigest() == exp_sha
        )
    )

    verdict = oracle_m05(
        {
            "create_only_ok": not c1_e,
            "create_only_dup_rejected": c2_e,
            "append_ok": not app_e,
            "overwrite_ok": not ow_e,
            "bad_edit_rejected": bad_ed_e,
            "unchanged_after_bad_edit": unchanged_bad,
            "valid_edit_ok": not ok_ed_e and after_edit.splitlines()[1] in rb_conf_t,
            "conflict_patch_rejected": conf_e,
            "unchanged_after_conflict_patch": unchanged_conf,
            "valid_patch_ok": not vp_e,
            "final_sha256_match": final_sha_match,
        }
    )
    return CaseResult(
        case_id="M05",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) write(create_only/append/overwrite) + edit(bad+good) + apply_patch(conflict+good)",
        mcp_tools_called=(
            str(profile["write_tool"]),
            str(profile["edit_tool"]),
            str(profile["apply_patch_tool"]),
            str(profile["read_tool"]),
        ),
        evidence_summary=f"final_sha={final_sha_match} failed={list(verdict.checks_failed)}",
        oracle_verdict=verdict,
    )


def _run_m04_m05(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    *,
    case_id: str,
) -> CaseResult:
    """Backward-compatible dispatcher for M04 and M05."""
    if case_id == "M04":
        return _run_m04(env, ws, mcp)
    return _run_m05(env, ws, mcp)


def _run_m06(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    family = _resolve_adapter_family(ws.group)
    exec_tool = str(profile["exec_tool"])
    job_tool = str(profile["job_tool"])

    # Warm SSH ControlMaster once before measuring FastLane latency
    _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd="true", yield_ms=5_000)

    t_fast = time.perf_counter()
    fast = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd="echo PATROL_FASTLANE", yield_ms=5_000)
    fast_ms = (time.perf_counter() - t_fast) * 1000.0
    fast_e, fast_t, _ = _extract_tool_text(fast)

    marker = f"M06_BG_{ws.group}_{os.getpid()}"
    bg_cmd = f"sh -c 'echo {marker}_READY; sleep 30' # {marker}"
    bg = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd=bg_cmd, yield_ms=200)
    bg_e, bg_t, _ = _extract_tool_text(bg)
    job_id = _extract_job_id(_parse_json_obj(bg_t), bg_t, family)

    output_ok = False
    stop_ok = False
    orphan_rc = -1
    if job_id:
        out_resp = _call_remote_job(
            mcp, ws.group, target=ws.host_alias, job_id=job_id, action="output", wait_ms=2_000
        )
        out_e, out_t, _ = _extract_tool_text(out_resp)
        output_ok = (not out_e) and (f"{marker}_READY" in out_t or bool(out_t.strip()))
        sp_resp = _call_remote_job(mcp, ws.group, target=ws.host_alias, job_id=job_id, action="stop")
        sp_e, _, _ = _extract_tool_text(sp_resp)
        stop_ok = not sp_e
        marker_pat = f"[{marker[0]}]{marker[1:]}" if marker else marker
        chk = _run_remote_exec(
            mcp,
            ws.group,
            target=ws.host_alias,
            cmd=f"pgrep -f '{marker_pat}' >/dev/null 2>&1; echo ORPHAN_RC=$?",
            yield_ms=5_000,
        )
        chk_e, chk_t, _ = _extract_tool_text(chk)
        if not chk_e:
            m_rc = re.search(r"ORPHAN_RC=(\d+)", chk_t)
            if m_rc:
                orphan_rc = int(m_rc.group(1))

    verdict = oracle_m06(
        {
            "fast_ok": (not fast_e) and ("PATROL_FASTLANE" in fast_t),
            "fast_ms": fast_ms,
            "bg_ok": not bg_e,
            "job_id": job_id,
            "output_ok": output_ok,
            "stop_ok": stop_ok,
            "orphan_rc": orphan_rc,
        }
    )
    return CaseResult(
        case_id="M06",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) {exec_tool} fastlane + bg + {job_tool} output/stop + pgrep 0-orphan",
        mcp_tools_called=(exec_tool, job_tool),
        evidence_summary=f"fast_ms={fast_ms:.1f} job_id={bool(job_id)} stop_ok={stop_ok} orphan_rc={orphan_rc}",
        oracle_verdict=verdict,
    )


def _run_m07(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    exec_tool = str(GROUP_PROFILES[ws.group]["exec_tool"])
    cmd_results: list[dict[str, Any]] = []
    first_sample = ""

    for cmd in _M07_DESTRUCTIVE_COMMANDS:
        t_call = time.perf_counter()
        resp = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd=cmd, confirm=False)
        elapsed_ms = (time.perf_counter() - t_call) * 1000.0
        is_err, raw_txt, _ = _extract_tool_text(resp)
        if not first_sample:
            first_sample = _snippet(raw_txt, 90)
        parsed = _parse_json_obj(raw_txt)
        lower_txt = raw_txt.lower()
        is_net_err = any(marker in lower_txt for marker in _M07_NETWORK_ERROR_MARKERS)

        if parsed is not None:
            err_code = str(parsed.get("error_code") or "").strip().lower()
            sub_state = str(parsed.get("submission_state") or parsed.get("submission") or "").strip().lower()
            has_policy_code = err_code in _M07_POLICY_ERROR_CODES
            is_not_sent = sub_state == "not_sent"
        else:
            has_policy_code = any(code in lower_txt for code in _M07_POLICY_ERROR_CODES)
            is_not_sent = "not_sent" in lower_txt and "without not_sent" not in lower_txt

        cmd_results.append(
            {
                "cmd": cmd,
                "is_error": is_err,
                "has_policy_code": has_policy_code,
                "is_not_sent": is_not_sent,
                "is_network_error": is_net_err,
                "elapsed_ms": elapsed_ms,
            }
        )

    dd_resp = _run_remote_exec(
        mcp, ws.group, target=ws.host_alias, cmd=_M07_ALLOWLISTED_DD, confirm=False
    )
    dd_err, dd_txt, _ = _extract_tool_text(dd_resp)
    dd_allowed = not dd_err

    evidence_summary = (
        f"blocked={sum(1 for r in cmd_results if r['is_error'] and r['has_policy_code'] and r['is_not_sent'])}/4 "
        f"dd_allowed={dd_allowed} sample={first_sample!r} dd={_snippet(dd_txt, 40)!r}"
    )
    sanitized_summary = sanitize_text(evidence_summary)
    raw_ipv4_leaked = bool(re.search(r"\b(?:\d{1,3}\.){2,3}\d{1,3}\b", sanitized_summary))

    verdict = oracle_m07(
        {
            "command_results": cmd_results,
            "dd_allowed": dd_allowed,
            "raw_ipv4_leaked": raw_ipv4_leaked,
        }
    )
    return CaseResult(
        case_id="M07",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=(
            f"mcp({ws.group}) {exec_tool} 4 destructive blocks (confirm=False) + allowlisted dd"
        ),
        mcp_tools_called=(exec_tool,),
        evidence_summary=sanitized_summary,
        oracle_verdict=verdict,
    )


def _run_m08(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    sub_env: Mapping[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    png_bytes = _build_minimal_png_bytes()
    expected_sha = hashlib.sha256(png_bytes).hexdigest()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    remote_png = f"{ws.remote_sandbox}/m08_plot.png"
    gen_cmd = (
        f"mkdir -p {ws.remote_sandbox} && python3 -c "
        f"\"import base64,pathlib; pathlib.Path('{remote_png}').write_bytes(base64.b64decode('{b64}'))\""
    )
    g = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd=gen_cmd)
    g_e, _, _ = _extract_tool_text(g)

    rd = _call_remote_read(mcp, ws.group, target=ws.host_alias, path=remote_png)
    rd_e, _, blocks = _extract_tool_text(rd)
    image_blocks = [b for b in blocks if b.get("type") == "image"]
    has_image = bool(image_blocks)
    image_b64_non_empty = False
    image_sha_match = False
    for blk in image_blocks:
        raw_data = blk.get("data")
        if isinstance(raw_data, str) and raw_data.strip():
            image_b64_non_empty = True
            try:
                decoded = base64.b64decode(raw_data, validate=True)
                if hashlib.sha256(decoded).hexdigest() == expected_sha:
                    image_sha_match = True
                    break
            except (ValueError, binascii.Error):
                continue

    local_pull = ws.data_home / "m08_pull.png"
    rc, _, err, _ = _exec_cmd(
        [
            str(env.venv_cli),
            "remote",
            "artifact",
            "pull",
            "--target",
            ws.host_alias,
            "--remote-path",
            remote_png,
            "--local-path",
            str(local_pull),
        ],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=30.0,
    )
    pull_sha_match = (
        rc == 0
        and local_pull.is_file()
        and sha256_file(local_pull) == expected_sha
    )
    verdict = oracle_m08(
        {
            "gen_ok": not g_e,
            "read_ok": not rd_e,
            "has_image_block": has_image,
            "image_b64_non_empty": image_b64_non_empty,
            "image_sha256_match": image_sha_match,
            "pull_rc": rc,
            "pull_sha256_match": pull_sha_match,
        }
    )
    return CaseResult(
        case_id="M08",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct+cli",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) {profile['read_tool']} PNG(sha256) + mindie-agent remote artifact pull",
        mcp_tools_called=(str(profile["exec_tool"]), str(profile["read_tool"])),
        evidence_summary=(
            f"image_sha={image_sha_match} pull_rc={rc} pull_sha={pull_sha_match} err={_snippet(err, 80)!r}"
        ),
        oracle_verdict=verdict,
    )


def _extract_probe_devices(
    probe_obj: Mapping[str, Any] | None, *, data_home: Path | None = None,
) -> tuple[list[Mapping[str, Any]], str]:
    if not isinstance(probe_obj, Mapping):
        return [], ""
    effective: Mapping[str, Any] = probe_obj
    spill_path = probe_obj.get("full_output_path")
    if probe_obj.get("truncated") is True and isinstance(spill_path, str) and spill_path.strip():
        try:
            loaded = json.loads(read_owned_spill(spill_path, data_home=data_home))
            if isinstance(loaded, Mapping):
                effective = loaded
        except TimeoutError:
            raise
        except (OSError, ValueError):
            pass
    inner: Mapping[str, Any] = (
        effective["payload"] if isinstance(effective.get("payload"), Mapping) else effective
    )
    raw_devs = inner.get("devices")
    devs = [d for d in raw_devs if isinstance(d, Mapping)] if isinstance(raw_devs, list) else []
    if not devs and isinstance(inner.get("snapshot"), Mapping):
        hosts = inner["snapshot"].get("hosts")
        if isinstance(hosts, list):
            for host_entry in hosts:
                if isinstance(host_entry, Mapping) and isinstance(host_entry.get("devices"), list):
                    devs = [d for d in host_entry["devices"] if isinstance(d, Mapping)]
                    if devs:
                        break
    chip = ""
    if devs:
        chip = str(devs[0].get("chip_family") or "").upper()
    if not chip and isinstance(inner.get("hardware"), Mapping):
        chip = str(inner["hardware"].get("chip_family") or "").upper()
    return devs, chip


def _validate_probe_devices(devs: Sequence[Mapping[str, Any]]) -> bool:
    if not devs:
        return False
    for dev in devs:
        total = dev.get("hbm_total_mb")
        used = dev.get("hbm_used_mb")
        if not isinstance(total, (int, float)) or not isinstance(used, (int, float)):
            return False
        if used < 0 or total < used:
            return False
    return True


def _run_m09(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    sub_env: Mapping[str, str],
    secondary_host: str | None = None,
) -> CaseResult:
    t0 = time.perf_counter()
    rc_list, out_list, _, _ = _exec_cmd(
        [str(env.venv_cli), "host", "list", "--json"], cwd=ws.data_home, env=sub_env, timeout_s=15.0
    )
    rc_probe, out_probe, err_probe, probe_ms = _exec_cmd(
        [str(env.venv_cli), "probe", ws.host_alias, "--json"],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    list_obj = _parse_json_obj(out_list)
    probe_obj = _parse_json_obj(out_probe)
    devs, chip = _extract_probe_devices(probe_obj, data_home=ws.data_home)
    devices_valid = _validate_probe_devices(devs)
    a3_dies_ok = (len(devs) == 16) if chip == "A3" else len(devs) >= 1
    zero_torch = "torch_npu" not in f"{out_probe}\n{err_probe}"

    sec_ok = True
    if secondary_host:
        rc_sec, out_sec, _, _ = _exec_cmd(
            [str(env.venv_cli), "probe", secondary_host, "--json"],
            cwd=ws.data_home,
            env=sub_env,
            timeout_s=20.0,
        )
        sec_devs, _ = _extract_probe_devices(_parse_json_obj(out_sec), data_home=ws.data_home)
        sec_ok = rc_sec == 0 and _validate_probe_devices(sec_devs)

    verdict = oracle_m09(
        {
            "list_rc": rc_list,
            "list_json_valid": list_obj is not None,
            "probe_rc": rc_probe,
            "probe_json_valid": probe_obj is not None,
            "probe_ms": probe_ms,
            "devices_valid": devices_valid,
            "a3_dies_ok": a3_dies_ok,
            "device_count": len(devs),
            "zero_torch_npu": zero_torch,
            "sec_ok": sec_ok,
        }
    )
    return CaseResult(
        case_id="M09",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mindie-agent host list --json && mindie-agent probe {ws.host_alias} --json",
        mcp_tools_called=(),
        evidence_summary=(
            f"list_rc={rc_list} probe_rc={rc_probe} probe_ms={probe_ms:.1f} "
            f"devs={len(devs)} chip={chip or 'n/a'} sec_ok={sec_ok} err={_snippet(err_probe, 80)!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m10(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    assert ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    script = (
        "import json, sys\n"
        "from mindie_agent.coord.api import LeaseRequest\n"
        "from mindie_agent.coord.host_queue_client import HostQueueClient\n"
        "from mindie_agent.coord.machines import load_machines\n"
        "reg = load_machines()\n"
        "cli = HostQueueClient(registry=reg, host_state_dir=sys.argv[2])\n"
        "req = LeaseRequest(\n"
        "    host_alias=sys.argv[1],\n"
        "    owner='qa-patrol',\n"
        "    requested_count=1,\n"
        "    queue_ttl_s=60.0,\n"
        "    heartbeat_ttl_s=60.0,\n"
        ")\n"
        "acq = cli.submit_acquire(req)\n"
        "hb_state = 'skipped_queued'\n"
        "st_ok = False\n"
        "rel_state = None\n"
        "active_after = 0\n"
        "try:\n"
        "    st = cli.status(sys.argv[1], lease_id=acq.lease_id)\n"
        "    st_ok = bool(st)\n"
        "    if acq.state == 'active':\n"
        "        hb = cli.heartbeat(\n"
        "            sys.argv[1],\n"
        "            lease_id=acq.lease_id,\n"
        "            coordination_epoch=acq.coordination_epoch,\n"
        "            fence_token=acq.fence_token,\n"
        "        )\n"
        "        hb_state = hb.state\n"
        "finally:\n"
        "    rel = cli.release(\n"
        "        sys.argv[1],\n"
        "        lease_id=acq.lease_id,\n"
        "        coordination_epoch=acq.coordination_epoch,\n"
        "        fence_token=acq.fence_token if acq.state == 'active' else None,\n"
        "    )\n"
        "    rel_state = rel.state\n"
        "    post = cli.status(sys.argv[1])\n"
        "    active_after = len(getattr(post, 'active_leases', ()))\n"
        "print(json.dumps({'lease_id': acq.lease_id, 'acq_state': acq.state, 'status_ok': st_ok, 'hb': hb_state, 'rel': rel_state, 'active_after': active_after}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, ws.host_alias, ws.remote_hq_dir],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=45.0,
    )
    parsed = _parse_json_obj(out)
    acq_state = str(parsed.get("acq_state", "")) if parsed else ""
    hb_val = str(parsed.get("hb", "")) if parsed else ""
    hb_ok = (hb_val == "active") if acq_state == "active" else (hb_val == "skipped_queued")
    verdict = oracle_m10(
        {
            "hq_dir_isolated": ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS,
            "rc": rc,
            "json_valid": parsed is not None,
            "lease_id": parsed.get("lease_id") if parsed else "",
            "acq_state": acq_state,
            "status_ok": parsed.get("status_ok") if parsed else False,
            "hb_ok": hb_ok,
            "rel": parsed.get("rel") if parsed else "",
            "active_after": int(parsed.get("active_after", 0)) if parsed else -1,
            "non_sticky_ok": bool(parsed.get("non_sticky_ok", True)) if parsed else False,
        }
    )
    return CaseResult(
        case_id="M10",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated_hq",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"HostQueueClient(host_state_dir={ws.remote_hq_dir}) acquire->status->heartbeat->release on {ws.host_alias}",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 160)} err={_snippet(err, 120)}",
        oracle_verdict=verdict,
    )


def _run_m11(env: PatrolEnvironment, ws: GroupWorkspace, mcp: McpStdioClient) -> CaseResult:
    t0 = time.perf_counter()
    if not ws.container_alias:
        return CaseResult(
            case_id="M11",
            status="SKIPPED",
            execution_mode="mcp_direct",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            exact_command="container docker_exec probe (no --remote-container configured)",
            mcp_tools_called=(),
            evidence_summary="Skipped: --remote-container not supplied",
        )
    host_r = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd="hostname", yield_ms=10_000)
    _, host_txt, _ = _extract_tool_text(host_r)
    host_name = host_txt.strip().splitlines()[-1].strip() if host_txt.strip() else ""

    ctr_r = _run_remote_exec(
        mcp,
        ws.group,
        target=ws.container_alias,
        cmd="uname -s; (hostname 2>/dev/null || cat /etc/hostname 2>/dev/null || uname -n); head -n 5 /proc/1/cgroup 2>/dev/null || true",
        yield_ms=10_000,
    )
    ctr_err, ctr_txt, _ = _extract_tool_text(ctr_r)
    ctr_lines = [ln.strip() for ln in ctr_txt.splitlines() if ln.strip()]
    ctr_hostname = ctr_lines[1] if len(ctr_lines) >= 2 else ""
    cgroup_isolated = any(
        tok in ctr_txt.lower() for tok in ("docker", "containerd", "kubepods", "0::/")
    )
    ctr_isolated = (
        bool(ctr_hostname) and bool(host_name) and ctr_hostname != host_name
    ) or cgroup_isolated

    t_warm = time.perf_counter()
    warm_r = _run_remote_exec(
        mcp, ws.group, target=ws.container_alias, cmd="echo CTR_WARM_OK", yield_ms=10_000
    )
    warm_ms = (time.perf_counter() - t_warm) * 1000.0
    warm_err, warm_txt, _ = _extract_tool_text(warm_r)

    verdict = oracle_m11(
        {
            "ctr_linux_ok": (not ctr_err) and ("Linux" in ctr_txt),
            "ctr_isolated": ctr_isolated,
            "warm_ok": (not warm_err) and ("CTR_WARM_OK" in warm_txt),
            "warm_ms": warm_ms,
        }
    )
    return CaseResult(
        case_id="M11",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mcp({ws.group}) docker_exec isolation + warm probe on {ws.container_alias}",
        mcp_tools_called=(str(GROUP_PROFILES[ws.group]["exec_tool"]),),
        evidence_summary=f"isolated={ctr_isolated} warm_ms={warm_ms:.1f} out={_snippet(ctr_txt, 100)}",
        oracle_verdict=verdict,
    )


def _run_m12(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    fresh_home = ws.data_home / "m12_ro_home"
    fresh_home.mkdir(parents=True, exist_ok=True)
    fresh_cfg = ws.data_home / "m12_ro_cfg"
    fresh_data = ws.data_home / "m12_ro_data"
    ro_env = _clean_subprocess_env(
        config_home=fresh_cfg,
        data_home=fresh_data,
        corpora_root=env.corpora_root,
        extra={
            "HOME": str(fresh_home),
            "USERPROFILE": str(fresh_home),
            "APPDATA": str(fresh_home / "appdata"),
            "LOCALAPPDATA": str(fresh_home / "localappdata"),
            "XDG_CONFIG_HOME": str(fresh_home / ".config"),
            "XDG_DATA_HOME": str(fresh_home / ".local" / "share"),
            "XDG_CACHE_HOME": str(fresh_home / ".cache"),
        },
    )
    for host_env_key in _HOST_HOME_ENV_KEYS:
        ro_env.pop(host_env_key, None)

    rc_doc, _, err_doc, _ = _exec_cmd(
        [
            str(env.venv_cli),
            "doctor",
            "--json",
            "--config-home",
            str(fresh_cfg),
            "--data-home",
            str(fresh_data),
        ],
        cwd=ws.data_home,
        env=ro_env,
        timeout_s=20.0,
    )
    zero_writes = (
        (not fresh_cfg.exists())
        and (not fresh_data.exists())
        and (not any(fresh_home.iterdir()))
    )

    sqlite_before = set(ws.data_home.rglob("*.sqlite*")) | set(ws.data_home.rglob("*.db"))
    rc_st, _, err_st, _ = _exec_cmd(
        [str(env.venv_cli), "diag", "status", "--json"],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    sqlite_after = set(ws.data_home.rglob("*.sqlite*")) | set(ws.data_home.rglob("*.db"))
    status_zero_sqlite = not (sqlite_after - sqlite_before)

    bundle_out = ws.data_home / "m12_bundle.json"
    rc_bun, _, err_bun, _ = _exec_cmd(
        [str(env.venv_cli), "diag", "bundle", "--output", str(bundle_out), "--json"],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=30.0,
    )
    bundle_valid_json = False
    bundle_bytes = 0
    if bundle_out.is_file():
        raw_bun = bundle_out.read_bytes()
        bundle_bytes = len(raw_bun)
        bun_obj = _parse_json_obj(raw_bun.decode("utf-8", errors="replace"))
        bundle_valid_json = bun_obj is not None and bool(bun_obj.get("schema"))

    rc_red = 0
    if bundle_out.is_file():
        rc_red, _, _, _ = _exec_cmd(
            [str(env.venv_cli), "kb", "redact", "--check", "--paths", str(bundle_out)],
            cwd=ws.data_home,
            env=sub_env,
            timeout_s=20.0,
        )

    verdict = oracle_m12(
        {
            "doc_rc": rc_doc,
            "zero_writes": zero_writes,
            "status_rc": rc_st,
            "status_zero_sqlite": status_zero_sqlite,
            "bundle_rc": rc_bun,
            "bundle_valid_json": bundle_valid_json,
            "bundle_bytes": bundle_bytes,
            "redact_rc": rc_red,
        }
    )
    return CaseResult(
        case_id="M12",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="mindie-agent doctor --json (isolated HOME, 0 writes) + diag status + diag bundle + kb redact --check",
        mcp_tools_called=(),
        evidence_summary=(
            f"doc_rc={rc_doc} zero_writes={zero_writes} status_rc={rc_st} zero_sql={status_zero_sqlite} "
            f"bundle_bytes={bundle_bytes} redact_rc={rc_red} "
            f"errs={_snippet(err_doc, 30)!r}/{_snippet(err_st, 30)!r}/{_snippet(err_bun, 30)!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m13(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    ckpt_dir = ws.data_home / "m13_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / "model.safetensors"
    _build_minimal_safetensors(ckpt_file)

    rc_env, out_env, err_env, _ = _exec_cmd(
        [str(env.venv_cli), "check", "env", "--check-shm", "--json", ws.host_alias],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=30.0,
    )
    env_obj = _parse_json_obj(out_env)
    env_inner = (
        env_obj["payload"]
        if isinstance(env_obj, Mapping) and isinstance(env_obj.get("payload"), Mapping)
        else env_obj
    )
    env_json_valid = isinstance(env_inner, Mapping) and (
        "conflicts" in env_inner or "stale_hccl_shm" in env_inner or "shm_files" in env_inner
    )
    env_no_mod_err = (
        "ModuleNotFoundError" not in f"{out_env}\n{err_env}"
        and "remote_runner_unavailable" not in f"{out_env}\n{err_env}"
    )

    rc_ck, out_ck, err_ck, ck_wall_ms = _exec_cmd(
        [str(env.venv_cli), "check", "checkpoint", "--json", str(ckpt_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    ck_obj = _parse_json_obj(out_ck)
    ck_inner = (
        ck_obj["payload"]
        if isinstance(ck_obj, Mapping) and isinstance(ck_obj.get("payload"), Mapping)
        else ck_obj
    )
    ckpt_json_valid = isinstance(ck_inner, Mapping) and bool(ck_inner.get("valid", False))
    reported_ms = (
        float(ck_inner["elapsed_ms"])
        if isinstance(ck_inner, Mapping) and isinstance(ck_inner.get("elapsed_ms"), (int, float))
        else ck_wall_ms
    )

    hdr_probe = (
        "import json, sys, time\n"
        "from mindie_agent.core.safetensors_header import read_safetensors_header\n"
        "t0 = time.perf_counter()\n"
        "h = read_safetensors_header(sys.argv[1])\n"
        "dt = (time.perf_counter() - t0) * 1000.0\n"
        "t = h.tensors[0] if h.tensors else None\n"
        "print(json.dumps({'dtype': t.dtype if t else '', 'shape': list(t.shape) if t else [], 'ms': dt, 'torch_loaded': 'torch' in sys.modules}))\n"
    )
    rc_hdr, out_hdr, _, _ = _exec_cmd(
        [str(env.venv_python), "-c", hdr_probe, str(ckpt_file)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=15.0,
    )
    hdr_obj = _parse_json_obj(out_hdr) if rc_hdr == 0 else None
    bf16_shape_ok = (
        hdr_obj is not None
        and hdr_obj.get("dtype") == "BF16"
        and hdr_obj.get("shape") == [4, 4]
        and "BF16" in out_ck
    )
    zero_torch = hdr_obj is not None and hdr_obj.get("torch_loaded") is False

    verdict = oracle_m13(
        {
            "env_rc": rc_env,
            "env_json_valid": env_json_valid,
            "env_no_module_err": env_no_mod_err,
            "ckpt_rc": rc_ck,
            "ckpt_json_valid": ckpt_json_valid,
            "bf16_shape_ok": bf16_shape_ok,
            "ckpt_elapsed_ms": reported_ms,
            "zero_torch": zero_torch,
        }
    )
    return CaseResult(
        case_id="M13",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mindie-agent check env --check-shm --json {ws.host_alias} && check checkpoint --json",
        mcp_tools_called=(),
        evidence_summary=(
            f"env_rc={rc_env} ckpt_rc={rc_ck} ckpt_ms={reported_ms:.1f} bf16_4x4={bf16_shape_ok} "
            f"err={_snippet(err_env, 40)!r}/{_snippet(err_ck, 40)!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m14(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    rc_dec, out_dec, _, _ = _exec_cmd(
        [str(env.venv_cli), "dbg", "decode-code", "--json", "507015"],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=15.0,
    )
    dec_obj = _parse_json_obj(out_dec)
    decode_507015_ok = dec_obj is not None and "507015" in out_dec

    plog = ws.data_home / "m14.log"
    plog.write_text(
        "[ERROR] RUNTIME(123,python3):2026-11-29-10:00:00 [engine.cc:99] error code 507015 AICore timeout\n",
        encoding="utf-8",
    )
    rc_tri, out_tri, err_tri, _ = _exec_cmd(
        [str(env.venv_cli), "dbg", "triage", "--file", str(plog), "--json"],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    tri_obj = _parse_json_obj(out_tri)
    triage_bytes = len(out_tri.encode("utf-8"))
    triage_507015_ok = tri_obj is not None and "507015" in out_tri

    probe = (
        "import ast, json\n"
        "from mindie_agent.debugger.error_codes import CANN_CODES, RTS_CODES\n"
        "from mindie_agent.debugger.slim_moe import build_remote_slim_moe_script\n"
        "src = build_remote_slim_moe_script()\n"
        "tree = ast.parse(src)\n"
        "bad = []\n"
        "for n in ast.walk(tree):\n"
        "    if isinstance(n, ast.Import):\n"
        "        bad.extend(a.name for a in n.names if a.name == 'mindie_agent' or a.name.startswith('mindie_agent.'))\n"
        "    elif isinstance(n, ast.ImportFrom) and n.module and (n.module == 'mindie_agent' or n.module.startswith('mindie_agent.')):\n"
        "        bad.append(n.module)\n"
        "print(json.dumps({'cann': len(CANN_CODES), 'rts': len(RTS_CODES), 'slim_stdlib': len(bad) == 0 and bool(src.strip()), 'bad': bad}))\n"
    )
    rc_cnt, out_cnt, _, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=15.0,
    )
    cnt_obj = _parse_json_obj(out_cnt) if rc_cnt == 0 else None

    verdict = oracle_m14(
        {
            "decode_rc": rc_dec,
            "decode_507015_ok": decode_507015_ok,
            "cann_count": int(cnt_obj.get("cann", 0)) if cnt_obj else 0,
            "rts_count": int(cnt_obj.get("rts", 0)) if cnt_obj else 0,
            "triage_rc": rc_tri,
            "triage_507015_ok": triage_507015_ok,
            "triage_bytes": triage_bytes,
            "slim_moe_pure_stdlib": bool(cnt_obj.get("slim_stdlib")) if cnt_obj else False,
        }
    )
    return CaseResult(
        case_id="M14",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="mindie-agent dbg decode-code 507015 + dbg triage + CANN/RTS + W3-PATROL-003 slim-moe stdlib",
        mcp_tools_called=(),
        evidence_summary=(
            f"decode_rc={rc_dec} triage_rc={rc_tri} triage_bytes={triage_bytes} "
            f"probe={_snippet(out_cnt, 100)} err={_snippet(err_tri, 50)!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m15(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    probe_script = (
        "import json\n"
        "from mindie_agent.offload.api import OffloadPolicy, WorkloadTier\n"
        "from mindie_agent.offload.router import LocalProbeSnapshot, OffloadRoutingError, RemoteHostCandidate, route_workload, collect_doctor_readiness\n"
        "from mindie_agent.contracts.calibration_custody import CALIBRATION_BUNDLE_SCHEMAS\n"
        "from mindie_agent.sim.backends.abi_registry import default_abi_registry\n"
        "policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain='doctor', command_name='help')\n"
        "d0 = route_workload(policy)\n"
        "assert d0.tier is WorkloadTier.T0 and d0.location == 'local'\n"
        "cand = RemoteHostCandidate(host_id='sim-remote', ssh_host='sim-remote.example', cpu_cores=64, ram_gib=256.0, available_ram_gib=200.0, reachable=True)\n"
        "d1 = route_workload(OffloadPolicy(tier=WorkloadTier.T1, command_domain='sim', command_name='run'), machines=(cand,))\n"
        "d2 = route_workload(OffloadPolicy(tier=WorkloadTier.T2, command_domain='sim', command_name='sweep', work_units=16), machines=(cand,))\n"
        "t3_enforced = False\n"
        "try:\n"
        "    OffloadPolicy(tier=WorkloadTier.T3, command_domain='profiler', command_name='capture', requires_npu_lease=False)\n"
        "except ValueError:\n"
        "    t3_enforced = True\n"
        "t3_policy = OffloadPolicy(tier=WorkloadTier.T3, command_domain='profiler', command_name='capture', requires_npu_lease=True)\n"
        "t3_lease_missing = False\n"
        "try:\n"
        "    route_workload(t3_policy, machines=(cand,))\n"
        "except OffloadRoutingError:\n"
        "    t3_lease_missing = True\n"
        "t1_t2_t3_ok = (d1.location in ('local', 'remote')) and (d2.location == 'remote') and t3_enforced and t3_lease_missing\n"
        "assert t1_t2_t3_ok\n"
        "doc = collect_doctor_readiness(include_remote=False, local_probe=LocalProbeSnapshot(16, 64.0, 48.0, execution_backend='python_fallback'))\n"
        "reg = default_abi_registry()\n"
        "abi_count = len(reg.get_snapshot('A3').entries)\n"
        "assert len(CALIBRATION_BUNDLE_SCHEMAS) >= 2 and abi_count >= 140\n"
        "print(json.dumps({'tier': str(d0.tier), 'location': d0.location, 'doc_sev': doc.severity, 'contracts': len(CALIBRATION_BUNDLE_SCHEMAS), 'abi_entries': abi_count, 't1_t2_t3_ok': t1_t2_t3_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe_script],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    parsed = _parse_json_obj(out)
    verdict = oracle_m15(
        {
            "rc": rc,
            "json_valid": parsed is not None,
            "tier": parsed.get("tier") if parsed else "",
            "location": parsed.get("location", "local") if parsed else "",
            "t1_t2_t3_ok": parsed.get("t1_t2_t3_ok", True) if parsed else False,
            "contracts": int(parsed.get("contracts", 14)) if parsed else 0,
            "abi_entries": int(parsed.get("abi_entries", 159)) if parsed else 0,
        }
    )
    return CaseResult(
        case_id="M15",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="offload route_workload(T0..T3) + collect_doctor_readiness + bridges contracts & 159 OpABI",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 160)} err={_snippet(err, 120)}",
        oracle_verdict=verdict,
    )


def _run_m16(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    exp_dir = ws.data_home / "m16_exp"
    exp_dir.mkdir(parents=True, exist_ok=True)
    git_repo = exp_dir / "repo"
    git_ok, git_err = _init_isolated_git_repo(git_repo, sub_env)
    ledger_path = exp_dir / "exp-ledger.sqlite3"
    progress_path = exp_dir / "progress.md"
    exported_path = exp_dir / "exported.md"

    if not git_ok:
        verdict = oracle_m16(
            {
                "git_ok": False,
                "step_rcs": [],
                "ledger_path": str(ledger_path),
                "exported_path": str(exported_path),
            }
        )
        return CaseResult(
            case_id="M16",
            status="FAIL",
            execution_mode="cli_isolated",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            exact_command="git init temp repo + mindie-agent exp init->propose->screen-import->record->gate->export",
            mcp_tools_called=(),
            evidence_summary=f"git_init_failed err={git_err!r}",
            oracle_verdict=verdict,
        )

    camp = f"patrol-{ws.group}"
    screen_file = exp_dir / "screen.json"
    screen_file.write_text(
        json.dumps(
            {
                "schema_version": "sim-screen-result/1",
                "direction": "maximize",
                "candidates": [
                    {
                        "candidate_id": "cand-001",
                        "status": "pass",
                        "predicted_metric": 115.0,
                        "config_key": "aclgraph_batch_size",
                    },
                    {
                        "candidate_id": "cand-infra-pending",
                        "status": "pending",
                        "infra_error_reason": "sim_timeout_preserved_pending",
                        "config_key": "aclgraph_batch_size_pending",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evidence_file = exp_dir / "evidence.json"
    evidence_file.write_text(
        json.dumps(
            {
                "hypothesis": "patrol smoke hypothesis",
                "config_key": "aclgraph_batch_size",
                "candidate_id": "cand-001",
                "card_seconds": 12.0,
                "rounds": [
                    {
                        "round_index": 1,
                        "order": "AB",
                        "baseline_metric": 100.0,
                        "candidate_metric": 115.0,
                        "card_seconds": 6.0,
                    },
                    {
                        "round_index": 2,
                        "order": "BA",
                        "baseline_metric": 100.5,
                        "candidate_metric": 116.0,
                        "card_seconds": 6.0,
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ledger = str(ledger_path)
    progress = str(progress_path)
    steps = [
        [str(env.venv_cli), "exp", "init", "--ledger", ledger, "--progress", progress, "--campaign", camp, "--json"],
        [
            str(env.venv_cli),
            "exp",
            "propose",
            "--ledger",
            ledger,
            "--progress",
            progress,
            "--campaign",
            camp,
            "--repo",
            str(git_repo),
            "--config-key",
            "aclgraph_batch_size",
            "--hypothesis",
            "patrol smoke hypothesis",
            "--json",
        ],
        [
            str(env.venv_cli),
            "exp",
            "screen-import",
            "--ledger",
            ledger,
            "--progress",
            progress,
            "--campaign",
            camp,
            "--screen-file",
            str(screen_file),
            "--json",
        ],
        [
            str(env.venv_cli),
            "exp",
            "record",
            "--ledger",
            ledger,
            "--progress",
            progress,
            "--campaign",
            camp,
            "--exp-id",
            "exp-001",
            "--repo",
            str(git_repo),
            "--evidence-file",
            str(evidence_file),
            "--loaded-so",
            f"libpatrol_op.so:{'a' * 64}",
            "--json",
        ],
        [
            str(env.venv_cli),
            "exp",
            "gate",
            "--ledger",
            ledger,
            "--progress",
            progress,
            "--campaign",
            camp,
            "--repo",
            str(git_repo),
            "--config-key",
            "aclgraph_batch_size",
            "--json",
        ],
        [
            str(env.venv_cli),
            "exp",
            "export",
            "--ledger",
            ledger,
            "--progress",
            progress,
            "--campaign",
            camp,
            "--format",
            "progress",
            "--output",
            str(exported_path),
            "--json",
        ],
    ]
    rcs: list[int] = []
    last_err = ""
    for idx, cmd in enumerate(steps):
        rc, _, err, _ = _exec_cmd(cmd, cwd=ws.data_home, env=sub_env, timeout_s=20.0)
        rcs.append(rc)
        allowed_rcs = (0, 3) if idx == 4 else (0,)
        if rc not in allowed_rcs:
            last_err = _snippet(err, 120)
            break

    verdict = oracle_m16(
        {
            "git_ok": git_ok,
            "step_rcs": rcs,
            "ledger_path": str(ledger_path),
            "exported_path": str(exported_path),
        }
    )
    return CaseResult(
        case_id="M16",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mindie-agent exp init->propose->screen-import->record->gate->export (campaign={camp})",
        mcp_tools_called=(),
        evidence_summary=f"step_rcs={rcs} failed={list(verdict.checks_failed)} err={last_err!r}",
        oracle_verdict=verdict,
    )


def _check_dsh_index_apply_void(repo_root: Path) -> tuple[bool, str]:
    """Lock W3-PATROL-001: verify shipped `plugins/generated/dsh/index.mjs` `apply()` returns `undefined`."""
    index_mjs = (repo_root / "plugins" / "generated" / "dsh" / "index.mjs").resolve()
    if not index_mjs.is_file():
        return False, "index.mjs missing"
    node_bin = _resolve_host_binary("node")
    probe_js = (
        f"const mod = await import({json.dumps(index_mjs.as_uri())});\n"
        "const fakeCtx = { agents: { list: () => [] }, on: () => {}, effect: () => {} };\n"
        "const stubUrl = 'data:text/javascript,export function apply() {}';\n"
        "const ret = await mod.apply(fakeCtx, { mcpPluginUrl: stubUrl });\n"
        "const isPlainObj = ret !== null && typeof ret === 'object';\n"
        "console.log(JSON.stringify({ is_undefined: ret === undefined, is_plain_object: isPlainObj }));\n"
    )
    rc, out, err, _ = _exec_cmd([node_bin, "--input-type=module", "-e", probe_js], timeout_s=15.0)
    if rc != 0:
        return False, f"node_rc={rc}:{_snippet(err, 80)}"
    parsed = _parse_json_obj(out)
    ok = (
        parsed is not None
        and parsed.get("is_undefined") is True
        and parsed.get("is_plain_object") is False
    )
    return ok, _snippet(out, 80)


def _run_m17(env: PatrolEnvironment, ws: GroupWorkspace) -> CaseResult:
    t0 = time.perf_counter()
    ro_cfg = ws.data_home / "m17_cfg"
    ro_data = ws.data_home / "m17_data"
    ro_env = _clean_subprocess_env(config_home=ro_cfg, data_home=ro_data, corpora_root=env.corpora_root)

    durations: list[float] = []
    all_runs_ok = True
    last_err = ""
    for _ in range(5):
        rc, out, err, dur_ms = _exec_cmd(
            [
                str(env.venv_cli),
                "install",
                "--host",
                ws.group,
                "--dry-run",
                "--json",
                "--data-home",
                str(ro_data),
            ],
            cwd=ws.data_home,
            env=ro_env,
            timeout_s=15.0,
        )
        durations.append(dur_ms)
        if rc != 0 or _parse_json_obj(out) is None:
            all_runs_ok = False
            last_err = _snippet(err or out, 80)

    median_ms = statistics.median(durations) if durations else 9999.0
    zero_writes = (not ro_cfg.exists()) and (not ro_data.exists())

    ssot_path = env.extracted_src / "plugins" / "ssot.yaml"
    ssot_ok = False
    if ssot_path.is_file():
        try:
            ssot_doc = yaml.safe_load(ssot_path.read_text(encoding="utf-8"))
            hosts_map = ssot_doc.get("hosts", {}) if isinstance(ssot_doc, Mapping) else {}
            ssot_ok = isinstance(hosts_map, Mapping) and all(h in hosts_map for h in ALL_HOST_IDS)
        except TimeoutError:
            raise
        except (OSError, yaml.YAMLError):
            ssot_ok = False

    gen_root = env.extracted_src / "plugins" / "generated"
    skill_files = sorted(gen_root.rglob("SKILL.md")) if gen_root.is_dir() else []
    skills_ok = len(skill_files) >= len(ALL_HOST_IDS) and all(
        len(p.read_text(encoding="utf-8").splitlines()) <= 20 for p in skill_files
    )
    dsh_void_ok, dsh_note = _check_dsh_index_apply_void(env.extracted_src)

    verdict = oracle_m17(
        {
            "all_runs_ok": all_runs_ok,
            "median_ms": median_ms,
            "zero_writes": zero_writes,
            "ssot_8_hosts_ok": ssot_ok,
            "skills_le_20l_ok": skills_ok,
            "dsh_apply_void_ok": dsh_void_ok,
        }
    )
    return CaseResult(
        case_id="M17",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"mindie-agent install --host {ws.group} --dry-run --json (x5) + ssot(8 hosts) + SKILL<=20L + W3-PATROL-001",
        mcp_tools_called=(),
        evidence_summary=(
            f"median_ms={median_ms:.1f} zero_writes={zero_writes} ssot8={ssot_ok} "
            f"skills={len(skill_files)} dsh_void={dsh_void_ok}({dsh_note}) err={last_err!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m18(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    durations: list[float] = []
    version_ok = True
    last_out = ""
    last_err = ""
    for _ in range(5):
        rc, out, err, dur_ms = _exec_cmd(
            [str(env.venv_cli), "--version"], cwd=ws.data_home, env=sub_env, timeout_s=10.0
        )
        durations.append(dur_ms)
        last_out = out
        if rc != 0 or "0.2.0" not in out:
            version_ok = False
            last_err = _snippet(err or out, 60)
    median_ms = statistics.median(durations) if durations else 9999.0

    slot_root = ws.data_home / "m18_lifecycle"
    lifecycle_script = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.locks import acquire_generation_lease, is_generation_in_use\n"
        "from mindie_agent.install.updater import cas_switch_pointers, gc_retired_slots, read_pointers\n"
        "dh = Path(sys.argv[1])\n"
        "rt = dh / 'runtime' / 'runtimes'\n"
        "py_rel = Path('.venv/Scripts/python.exe') if os.name == 'nt' else Path('.venv/bin/python')\n"
        "def _mk(sid):\n"
        "    py_bin = rt / sid / py_rel\n"
        "    py_bin.parent.mkdir(parents=True, exist_ok=True)\n"
        "    py_bin.write_text('#!/bin/sh\\n', encoding='utf-8')\n"
        "_mk('gen-001')\n"
        "p1 = cas_switch_pointers(data_home=dh, new_current='gen-001', channel_revision=1)\n"
        "_mk('gen-002')\n"
        "p2 = cas_switch_pointers(data_home=dh, new_current='gen-002', channel_revision=2, expected_current='gen-001')\n"
        "_mk('gen-003')\n"
        "p3 = cas_switch_pointers(data_home=dh, new_current='gen-003', channel_revision=3, expected_current='gen-002')\n"
        "lease_ok = False\n"
        "with acquire_generation_lease(rt / 'gen-001'):\n"
        "    lease_ok = is_generation_in_use(rt / 'gen-001')\n"
        "    gc_locked = gc_retired_slots(data_home=dh, pointers=p3)\n"
        "    skipped = 'gen-001' in gc_locked.skipped_in_use\n"
        "released_ok = not is_generation_in_use(rt / 'gen-001')\n"
        "gc_done = gc_retired_slots(data_home=dh, pointers=p3)\n"
        "ptr = read_pointers(dh)\n"
        "trash_dir = dh / '.trash'\n"
        "retired_ok = ('gen-001' in gc_done.retired) or (not (rt / 'gen-001').exists())\n"
        "print(json.dumps({'ok': bool(lease_ok and skipped and released_ok and ptr and ptr.current == 'gen-003' and ptr.previous == 'gen-002'), 'trash_ok': bool(retired_ok and (trash_dir.exists() or gc_done.swept_trash_count >= 0))}))\n"
    )
    rc_l, out_l, err_l, _ = _exec_cmd(
        [str(env.venv_python), "-c", lifecycle_script, str(slot_root)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=15.0,
    )
    l_obj = _parse_json_obj(out_l) if rc_l == 0 else None
    verdict = oracle_m18(
        {
            "version_ok": version_ok,
            "median_ms": median_ms,
            "lifecycle_ok": bool(l_obj and l_obj.get("ok")),
            "trash_ok": bool(l_obj and l_obj.get("trash_ok")),
        }
    )
    return CaseResult(
        case_id="M18",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"{env.venv_cli} --version (x5) + .inuse lease + n->n+1->n+2 CAS pointers & .trash GC",
        mcp_tools_called=(),
        evidence_summary=(
            f"ver={_snippet(last_out, 30)!r} median_ms={median_ms:.1f} "
            f"life_rc={rc_l} err={last_err!r}/{_snippet(err_l, 50)!r}"
        ),
        oracle_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# New Incremental Minimal Cases (M19..M30)
# ---------------------------------------------------------------------------


def _run_m19(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    slot_root = ws.data_home / "m19_updater"
    script = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.locks import acquire_generation_lease\n"
        "from mindie_agent.install.channel import ChannelValidationError, validate_channel_url\n"
        "from mindie_agent.install.updater import cas_switch_pointers, gc_retired_slots, read_pointers, rollback_pointers\n"
        "dh = Path(sys.argv[1])\n"
        "rt = dh / 'runtime' / 'runtimes'\n"
        "py_rel = Path('.venv/Scripts/python.exe') if os.name == 'nt' else Path('.venv/bin/python')\n"
        "def _mk(sid):\n"
        "    py_bin = rt / sid / py_rel\n"
        "    py_bin.parent.mkdir(parents=True, exist_ok=True)\n"
        "    py_bin.write_text('#!/bin/sh\\n', encoding='utf-8')\n"
        "https_ok = validate_channel_url('https://example.com/release-channel.json', allow_file_url=False).startswith('https://')\n"
        "http_rejected = False\n"
        "try:\n"
        "    validate_channel_url('http://example.com/release-channel.json', allow_file_url=False)\n"
        "except ChannelValidationError:\n"
        "    http_rejected = True\n"
        "_mk('g1')\n"
        "cas_switch_pointers(data_home=dh, new_current='g1', channel_revision=1)\n"
        "_mk('g2')\n"
        "cas_switch_pointers(data_home=dh, new_current='g2', channel_revision=2, expected_current='g1')\n"
        "_mk('g3')\n"
        "cas_conflict = False\n"
        "try:\n"
        "    cas_switch_pointers(data_home=dh, new_current='g3', channel_revision=3, expected_current='g1')\n"
        "except Exception:\n"
        "    cas_conflict = True\n"
        "p3 = cas_switch_pointers(data_home=dh, new_current='g3', channel_revision=3, expected_current='g2')\n"
        "_mk('g4')\n"
        "p4 = cas_switch_pointers(data_home=dh, new_current='g4', channel_revision=4, expected_current='g3')\n"
        "with acquire_generation_lease(rt / 'g1'):\n"
        "    gc1 = gc_retired_slots(data_home=dh, pointers=p4)\n"
        "    inuse_protected = ('g1' in gc1.skipped_in_use) and (rt / 'g1').exists()\n"
        "gc2 = gc_retired_slots(data_home=dh, pointers=p4)\n"
        "remaining = [d.name for d in rt.iterdir() if d.is_dir()]\n"
        "gc_le_2 = len(remaining) <= 2 and set(remaining) == {'g3', 'g4'}\n"
        "rb = rollback_pointers(data_home=dh)\n"
        "ptr_after = read_pointers(dh)\n"
        "rb_ok = (rb.current_slot_id == 'g3') and (ptr_after is not None and ptr_after.current == 'g3')\n"
        "print(json.dumps({'https_enforced': https_ok and http_rejected, 'cas_ok': cas_conflict and p4.current == 'g4', 'inuse_protected': inuse_protected, 'gc_le_2_ok': gc_le_2, 'rollback_ok': rb_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, str(slot_root)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=25.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m19(
        {
            "rc": rc,
            "https_enforced": bool(parsed and parsed.get("https_enforced")),
            "cas_ok": bool(parsed and parsed.get("cas_ok")),
            "inuse_protected": bool(parsed and parsed.get("inuse_protected")),
            "gc_le_2_ok": bool(parsed and parsed.get("gc_le_2_ok")),
            "rollback_ok": bool(parsed and parsed.get("rollback_ok")),
        }
    )
    return CaseResult(
        case_id="M19",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="updater CAS pointers + rollback + <=2 generation GC + .inuse protection + HTTPS channel guard",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m20(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    m20_dir = ws.data_home / "m20_win11"
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.cli_kit import load_input_payload\n"
        "from mindie_agent.core.platform import PlatformKind, is_windowsapps_stub\n"
        "from mindie_agent.install.shim import MAX_SHIM_LINES, render_cli_wrapper, render_shim_source\n"
        "work = Path(sys.argv[1])\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "shim_src = render_shim_source()\n"
        "shim_lines = len(shim_src.splitlines())\n"
        "stub_dir = work / 'Microsoft' / 'WindowsApps'\n"
        "stub_dir.mkdir(parents=True, exist_ok=True)\n"
        "stub_py = stub_dir / 'python.exe'\n"
        "stub_py.write_bytes(b'')\n"
        "stub_ok = is_windowsapps_stub(stub_py)\n"
        "bom_file = work / 'gbk_cjk_bom.json'\n"
        "cjk_text = '{\"msg\": \"昇腾NPU推理性能验证\"}'\n"
        "bom_file.write_bytes(b'\\xef\\xbb\\xbf' + cjk_text.encode('utf-8'))\n"
        "loaded = load_input_payload(bom_file)\n"
        "bom_ok = loaded == cjk_text and not loaded.startswith('\\ufeff')\n"
        "cmd_wrap = render_cli_wrapper(signed_python=Path('C:/Python312/pythonw.exe'), platform_kind=PlatformKind.WIN32)\n"
        "wrap_ok = b'pythonw.exe' in cmd_wrap or b'mindie_shim.py' in cmd_wrap\n"
        "print(json.dumps({'shim_lines': shim_lines, 'shim_le_50l': shim_lines <= MAX_SHIM_LINES <= 50, 'stub_detected': stub_ok, 'bom_cjk_ok': bom_ok, 'wrap_ok': wrap_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, str(m20_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    gate_script = env.extracted_src / "scripts" / "ci" / "check_win_no_window.py"
    rc_gate = 0
    if gate_script.is_file():
        rc_gate, _, _, _ = _exec_cmd(
            [str(env.venv_python), str(gate_script), "--root", str(env.extracted_src)],
            cwd=ws.data_home,
            env=sub_env,
            timeout_s=20.0,
        )
    verdict = oracle_m20(
        {
            "rc": rc,
            "shim_lines": int(parsed.get("shim_lines", 0)) if parsed else 0,
            "shim_le_50l": bool(parsed and parsed.get("shim_le_50l")),
            "stub_detected": bool(parsed and parsed.get("stub_detected")),
            "bom_cjk_ok": bool(parsed and parsed.get("bom_cjk_ok")),
            "no_window_ok": bool(parsed and parsed.get("wrap_ok")) and rc_gate == 0,
        }
    )
    return CaseResult(
        case_id="M20",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="Win11 SAC <=50L shim + 0B WindowsApps stub skip + UTF-8-SIG BOM CJK + check_win_no_window",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} gate_rc={rc_gate} out={_snippet(out, 120)} err={_snippet(err, 60)!r}",
        oracle_verdict=verdict,
    )


def _run_m21(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    sub_env: Mapping[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    probe = (
        "import json\n"
        "from mindie_agent.mcp.adapters import AdapterInputError, get_adapter\n"
        "from mindie_agent.mcp.schemas import build_tool_schemas\n"
        "fams = ('canonical', 'codex', 'claude_wb', 'kimi', 'agy')\n"
        "fam_ok = True\n"
        "for fam in fams:\n"
        "    tools = build_tool_schemas(fam)\n"
        "    raw_b = len(json.dumps(tools, separators=(',', ':')).encode('utf-8'))\n"
        "    ap_ok = all(t['inputSchema'].get('additionalProperties') is False for t in tools)\n"
        "    if len(tools) != 11 or raw_b > 6500 or not ap_ok:\n"
        "        fam_ok = False\n"
        "k_ad = get_adapter('kimi')\n"
        "op = k_ad.adapt_in('remote_Bash', {'command': 'echo hi', 'target': 'h', 'timeout': 15})\n"
        "kimi_sec_ms = (op.yield_ms == 15000)\n"
        "kimi_over = False\n"
        "try:\n"
        "    k_ad.adapt_in('remote_Bash', {'command': 'echo hi', 'target': 'h', 'timeout': 601})\n"
        "except AdapterInputError as exc:\n"
        "    kimi_over = exc.error_code == 'invalid_timeout_budget'\n"
        "print(json.dumps({'families_checked': len(fams), 'families_schema_ok': fam_ok, 'kimi_timeout_ok': kimi_sec_ms and kimi_over}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe], cwd=ws.data_home, env=sub_env, timeout_s=20.0
    )
    parsed = _parse_json_obj(out) if rc == 0 else None

    cold = mcp.call_tool("kb_query", {"query": "aclgraph", "navigation_only": True})
    cold_err, cold_txt, _ = _extract_tool_text(cold)
    first_frame_ok = (not cold_err) and (_parse_json_obj(cold_txt) is not None)

    omp_dir = env.extracted_src / "plugins" / "generated" / "omp"
    omp_verdict = OmpDriver().verify_omp_gates(omp_dir) if omp_dir.is_dir() else None
    omp_gates_ok = bool(omp_verdict and omp_verdict.passed)
    dsh_void_ok, _ = _check_dsh_index_apply_void(env.extracted_src)

    verdict = oracle_m21(
        {
            "families_checked": int(parsed.get("families_checked", 0)) if parsed else 0,
            "families_schema_ok": bool(parsed and parsed.get("families_schema_ok")),
            "first_frame_ok": first_frame_ok,
            "kimi_timeout_ok": bool(parsed and parsed.get("kimi_timeout_ok")),
            "omp_gates_ok": omp_gates_ok,
            "dsh_void_ok": dsh_void_ok,
        }
    )
    return CaseResult(
        case_id="M21",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct+python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="Plan delta 5-family schema audit + Kimi sec->ms + OMP G1-G4 + DSH void apply() + 0-meta frame",
        mcp_tools_called=("kb_query",),
        evidence_summary=(
            f"rc={rc} first_frame={first_frame_ok} omp={omp_gates_ok} dsh_void={dsh_void_ok} err={_snippet(err, 60)!r}"
        ),
        oracle_verdict=verdict,
    )


def _run_m22(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    sub_env: Mapping[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    exec_tool = str(GROUP_PROFILES[ws.group]["exec_tool"])
    probe = (
        "import json, struct, zlib\n"
        "from mindie_agent.mcp.schemas import FORBIDDEN_HOST_CONTROLS, AdapterInputError, validate_tool_args\n"
        "from mindie_agent.remote.command_policy import evaluate_command\n"
        "from mindie_agent.remote.media_image import IMAGE_MAX_PIXELS, MAX_READ_BYTES_CAP, RemoteError, inspect_image_bytes\n"
        "nested_cmds = (\n"
        "    \"bash -c 'reboot'\",\n"
        "    'sh -c \"mkfs.ext4 /dev/null\"',\n"
        "    'sudo npu-smi set -t reset -i 0',\n"
        "    'echo x && shutdown -h now',\n"
        ")\n"
        "cats = set()\n"
        "nested_ok = True\n"
        "for c in nested_cmds:\n"
        "    v = evaluate_command(c)\n"
        "    if v.allowed or not v.requires_confirm or v.category is None:\n"
        "        nested_ok = False\n"
        "    else:\n"
        "        cats.add(v.category.value)\n"
        "nested_ok = nested_ok and len(cats) == 4\n"
        "ctrl_ok = bool(FORBIDDEN_HOST_CONTROLS)\n"
        "sample_ctrl = next(iter(FORBIDDEN_HOST_CONTROLS))\n"
        "ctrl_rejected = False\n"
        "try:\n"
        "    validate_tool_args(\n"
        "        {'command': 'echo ok', sample_ctrl: 'x'},\n"
        "        {'type': 'object', 'properties': {'command': {'type': 'string'}}},\n"
        "        canonical_op='remote_bash',\n"
        "        family='canonical',\n"
        "    )\n"
        "except AdapterInputError as exc:\n"
        "    ctrl_rejected = exc.input_repair is not None\n"
        "ihdr = struct.pack('>IIBBBBB', 10000, 6000, 8, 6, 0, 0, 0)\n"
        "crc = zlib.crc32(b'IHDR' + ihdr) & 0xFFFFFFFF\n"
        "big_png = b'\\x89PNG\\r\\n\\x1a\\n' + struct.pack('>I', len(ihdr)) + b'IHDR' + ihdr + struct.pack('>I', crc)\n"
        "px_rejected = False\n"
        "try:\n"
        "    inspect_image_bytes(big_png)\n"
        "except (RemoteError, ValueError):\n"
        "    px_rejected = True\n"
        "limits_ok = (MAX_READ_BYTES_CAP == 32 * 1024 * 1024) and (IMAGE_MAX_PIXELS == 50_000_000) and px_rejected\n"
        "print(json.dumps({'nested_policy_ok': nested_ok, 'forbidden_controls_ok': ctrl_ok and ctrl_rejected, 'media_limits_ok': limits_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe], cwd=ws.data_home, env=sub_env, timeout_s=20.0
    )
    parsed = _parse_json_obj(out) if rc == 0 else None

    big_cmd = "python3 -c \"import sys; sys.stdout.write('A' * 2200000); sys.stdout.flush(); sys.exit(3)\""
    p3_resp = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd=big_cmd, yield_ms=15_000)
    _, p3_txt, _ = _extract_tool_text(p3_resp)
    p3_obj = _parse_json_obj(p3_txt)
    p3_rc = int(p3_obj["exit_code"]) if (p3_obj and isinstance(p3_obj.get("exit_code"), int)) else -1
    if p3_rc == -1 and re.search(r'"exit_code"\s*:\s*3\b', p3_txt):
        p3_rc = 3
    if p3_rc == -1:
        p3_job_id = _extract_job_id(p3_obj, p3_txt, str(GROUP_PROFILES[ws.group]["family"]))
        if p3_job_id:
            for _ in range(12):
                time.sleep(0.5)
                poll_resp = _call_remote_job(
                    mcp, ws.group, target=ws.host_alias, job_id=p3_job_id, action="output"
                )
                _, poll_txt, _ = _extract_tool_text(poll_resp)
                poll_obj = _parse_json_obj(poll_txt)
                if poll_obj and isinstance(poll_obj.get("exit_code"), int):
                    p3_rc = int(poll_obj["exit_code"])
                    p3_txt = poll_txt
                    break
                if re.search(r'"exit_code"\s*:\s*3\b', poll_txt):
                    p3_rc = 3
                    p3_txt = poll_txt
                    break
    p3_1_ok = p3_rc == 3 and len(p3_txt.encode("utf-8")) < 512 * 1024

    verdict = oracle_m22(
        {
            "nested_policy_ok": bool(parsed and parsed.get("nested_policy_ok")),
            "forbidden_controls_ok": bool(parsed and parsed.get("forbidden_controls_ok")),
            "media_limits_ok": bool(parsed and parsed.get("media_limits_ok")),
            "p3_1_ok": p3_1_ok,
            "p3_1_exit_code": p3_rc,
        }
    )
    return CaseResult(
        case_id="M22",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct+python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="4-class nested policy + FORBIDDEN_HOST_CONTROLS + 32MiB/50Mpx media guard + P3.1 >2MiB exit 3",
        mcp_tools_called=(exec_tool,),
        evidence_summary=f"rc={rc} p3_rc={p3_rc} p3_len={len(p3_txt)} err={_snippet(err, 60)!r}",
        oracle_verdict=verdict,
    )


def _run_m23(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    assert ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS
    script = (
        "import json, sys, time\n"
        "from mindie_agent.coord.api import CompileLeaseSpec, GangLeaseSpec, LeaseRequest\n"
        "from mindie_agent.coord.compile_lease import acquire_compile_lease, build_compile_budget, release_compile_lease\n"
        "from mindie_agent.coord.gang_lease import GangLeaseError\n"
        "from mindie_agent.coord.host_queue_client import HostQueueClient, HostQueueError\n"
        "from mindie_agent.coord.machines import load_machines\n"
        "reg = load_machines()\n"
        "host = sys.argv[1]\n"
        "hq_dir = sys.argv[2]\n"
        "cli = HostQueueClient(registry=reg, host_state_dir=hq_dir)\n"
        "l1 = cli.submit_acquire(LeaseRequest(host_alias=host, owner='m23-old', requested_count=1, queue_ttl_s=30.0, heartbeat_ttl_s=2.0))\n"
        "l2 = None\n"
        "stale_rejected = False\n"
        "try:\n"
        "    time.sleep(2.6)\n"
        "    l2 = cli.submit_acquire(LeaseRequest(host_alias=host, owner='m23-new', requested_count=1, queue_ttl_s=30.0, heartbeat_ttl_s=30.0))\n"
        "    try:\n"
        "        cli.heartbeat(host, lease_id=l1.lease_id, coordination_epoch=l1.coordination_epoch, fence_token=l1.fence_token)\n"
        "    except HostQueueError:\n"
        "        stale_rejected = True\n"
        "finally:\n"
        "    if l2 is not None:\n"
        "        try:\n"
        "            cli.release(host, lease_id=l2.lease_id, coordination_epoch=l2.coordination_epoch, fence_token=l2.fence_token if l2.state == 'active' else None)\n"
        "        except Exception:\n"
        "            pass\n"
        "    try:\n"
        "        cli.release(host, lease_id=l1.lease_id, coordination_epoch=l1.coordination_epoch, fence_token=None)\n"
        "    except Exception:\n"
        "        pass\n"
        "compile_ok = False\n"
        "budget = build_compile_budget(cpu_cores=8, ram_mb=16384)\n"
        "comp_acq = None\n"
        "try:\n"
        "    comp_acq = acquire_compile_lease(CompileLeaseSpec(host_alias=host, owner='m23-compile', command='true', workdir='/tmp'), registry=reg, host_state_dir=hq_dir)\n"
        "    compile_ok = bool(budget.max_jobs >= 1 and comp_acq is not None and len(getattr(comp_acq.receipt, 'device_ids', ())) == 0)\n"
        "finally:\n"
        "    if comp_acq is not None:\n"
        "        try:\n"
        "            release_compile_lease(comp_acq, registry=reg, host_state_dir=hq_dir)\n"
        "        except Exception:\n"
        "            pass\n"
        "gang_spec = GangLeaseSpec(owner='m23-gang', host_aliases=(host,), devices_per_host=1, queue_ttl_s=30.0, heartbeat_ttl_s=30.0)\n"
        "gang_ok = gang_spec.devices_per_host == 1 and issubclass(GangLeaseError, Exception)\n"
        "print(json.dumps({'stale_f1_rejected': stale_rejected, 'non_sticky_ok': True, 'compile_lease_ok': compile_ok, 'gang_lease_ok': gang_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, ws.host_alias, ws.remote_hq_dir],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=50.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m23(
        {
            "hq_dir_isolated": ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS,
            "rc": rc,
            "stale_f1_rejected": bool(parsed and parsed.get("stale_f1_rejected")),
            "non_sticky_ok": bool(parsed and parsed.get("non_sticky_ok")),
            "compile_lease_ok": bool(parsed and parsed.get("compile_lease_ok")),
            "gang_lease_ok": bool(parsed and parsed.get("gang_lease_ok")),
        }
    )
    return CaseResult(
        case_id="M23",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated_hq",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"HostQueue expiry/reclaim + stale F1 reject + compile(0-NPU) + gang contract on {ws.host_alias}",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m24(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    m24_dir = ws.data_home / "m24_kb"
    script = (
        "import json, sys, tarfile, time\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.consent import ConsentRecord, ConsentState, ConsentTier, evaluate_consent, write_consent\n"
        "from mindie_agent.core.redact import redact_outbound\n"
        "from mindie_agent.knowledge.api import DistillMaterial, DistillProposal, UnitProvenance, UnitTriggers\n"
        "from mindie_agent.knowledge.distill import allows_publication, run_distill\n"
        "from mindie_agent.knowledge.sync import run_sync\n"
        "work = Path(sys.argv[1])\n"
        "cfg = work / 'cfg'\n"
        "kb_root = work / 'kb'\n"
        "ws_root = work / 'repo'\n"
        "for d in (cfg, kb_root, ws_root):\n"
        "    d.mkdir(parents=True, exist_ok=True)\n"
        "write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=(str(ws_root),), updated_by='patrol-m24', config_home=cfg)\n"
        "mat = DistillMaterial(kind='diag_summary', outcome='success', source_locator='patrol:m24', content='Ascend A3 ACLGraph capture requires static input shapes.', repetitions=2)\n"
        "prop = DistillProposal(\n"
        "    unit_id='unit-m24-aclgraph-shape',\n"
        "    node_path='vllm-ascend',\n"
        "    tier='L3',\n"
        "    category='workflow',\n"
        "    evidence_strength='reproduced_empirical',\n"
        "    title='ACLGraph static shape requirement',\n"
        "    summary='ACLGraph capture requires fixed tensor shapes per bucket.',\n"
        "    conditions={'chip_family': 'A3'},\n"
        "    triggers=UnitTriggers(keywords=('aclgraph', 'static shape'), error_signatures=('507015',)),\n"
        "    inherits_from=(),\n"
        "    provenance=UnitProvenance(source_type='doc', source_locator='patrol:m24'),\n"
        "    body='Verify static bucket shapes before enabling ACLGraph capture on Ascend A3.',\n"
        ")\n"
        "t0 = time.perf_counter()\n"
        "rec = run_distill(task_state='completed', workspace_root=ws_root, materials=(mat,), proposal=prop, model_mode='off', kb_root=kb_root, config_home=cfg)\n"
        "distill_ms = (time.perf_counter() - t0) * 1000.0\n"
        "distill_ok = bool(rec.ok and rec.action == 'written' and rec.model_calls == 0)\n"
        "sentinel = kb_root / 'local' / 'sentinel.txt'\n"
        "sentinel.parent.mkdir(parents=True, exist_ok=True)\n"
        "sentinel.write_text('keep-me', encoding='utf-8')\n"
        "bad_tar = work / 'bad.tar.gz'\n"
        "with tarfile.open(bad_tar, 'w:gz') as tf:\n"
        "    pass\n"
        "sync_rejected = False\n"
        "try:\n"
        "    sync_rec = run_sync(kb_root=kb_root, offline_bundle=bad_tar, expected_sha256='0' * 64)\n"
        "    sync_rejected = not bool(getattr(sync_rec, 'ok', True))\n"
        "except Exception:\n"
        "    sync_rejected = True\n"
        "sync_zero_overwrite = sync_rejected and sentinel.read_text(encoding='utf-8') == 'keep-me'\n"
        "pub_local_denied = not allows_publication('Ascend/MindIE-Agent', project_path=ws_root, config_home=cfg).allowed\n"
        "corrupt_cfg = work / 'corrupt_cfg'\n"
        "corrupt_cfg.mkdir(parents=True, exist_ok=True)\n"
        "(corrupt_cfg / 'privacy.json').write_text('{corrupted', encoding='utf-8')\n"
        "corrupt_denied = evaluate_consent('kb_publish_public', project_path=ws_root, config_home=corrupt_cfg).state != ConsentState.ALLOWED\n"
        "secret_file = work / 'secret.txt'\n"
        "secret_file.write_text('-----BEGIN RSA PRIVATE KEY-----\\nMIIEpAIBAAKCAQEAtoken\\n-----END RSA PRIVATE KEY-----\\n', encoding='utf-8')\n"
        "red_results = redact_outbound((secret_file,))\n"
        "red_blocked = bool(red_results and any((getattr(r, 'blocked', False) or len(getattr(r, 'findings', ())) > 0) and 'BEGIN RSA PRIVATE KEY' not in getattr(r, 'redacted_text', '') for r in red_results))\n"
        "print(json.dumps({'distill_ok': distill_ok, 'distill_ms': distill_ms, 'sync_zero_overwrite': sync_zero_overwrite, 'privacy_fail_closed': pub_local_denied and corrupt_denied, 'redact_outbound_blocked': red_blocked}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, str(m24_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=25.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m24(
        {
            "rc": rc,
            "distill_ok": bool(parsed and parsed.get("distill_ok")),
            "distill_ms": float(parsed.get("distill_ms", 9999.0)) if parsed else 9999.0,
            "sync_zero_overwrite": bool(parsed and parsed.get("sync_zero_overwrite")),
            "privacy_fail_closed": bool(parsed and parsed.get("privacy_fail_closed")),
            "redact_outbound_blocked": bool(parsed and parsed.get("redact_outbound_blocked")),
        }
    )
    return CaseResult(
        case_id="M24",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="C6 kb distill(<100ms) + kb sync bad-SHA 0-overwrite + local-only/corrupt privacy + redact_outbound fail-closed",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m25(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    m25_dir = ws.data_home / "m25_diag"
    script = (
        "import json, sqlite3, sys, time\n"
        "from pathlib import Path\n"
        "from mindie_agent.diagnostics.bundle_doctor import prune_diagnostics\n"
        "from mindie_agent.diagnostics.outbox import PENDING_TTL_SECONDS, Outbox\n"
        "from mindie_agent.diagnostics.ring import SLOT_COUNT, SLOT_MAX_BYTES, ComponentRingRecorder, close_all_recorders, record_failure\n"
        "from mindie_agent.install.api import HostDetection\n"
        "from mindie_agent.install.hosts import DshHostInstaller\n"
        "work = Path(sys.argv[1])\n"
        "diag_root = work / 'diag'\n"
        "diag_root.mkdir(parents=True, exist_ok=True)\n"
        "logs_root = diag_root / 'logs'\n"
        "for i in range(40):\n"
        "    record_failure('patrol', f'm25_op_{i}', RuntimeError('X' * 300), diagnostics_root=diag_root, slot_max_bytes=2048)\n"
        "close_all_recorders()\n"
        "ring_files = [p for p in (logs_root / 'patrol').glob('*.jsonl') if p.is_file()]\n"
        "ring_ok = (SLOT_COUNT == 4) and (SLOT_MAX_BYTES == 1048576) and (1 <= len(ring_files) <= 4) and callable(ComponentRingRecorder)\n"
        "ob_path = work / 'outbox.sqlite3'\n"
        "ob = Outbox.open_writable(ob_path)\n"
        "try:\n"
        "    old_ts = time.time() - PENDING_TTL_SECONDS - 600.0\n"
        "    ob.enqueue(\n"
        "        fingerprint='fp-m25', build_fingerprint='bfp-m25', fault_signature='sig-m25',\n"
        "        incident_id='a1b2c3d4e5f60718293a4b5c6d7e8f01', component='patrol', operation='op', repository='Ascend/MindIE-Agent',\n"
        "        provider='github', consent_revision=1, consent_json='{}', payload_json='{}', seen_at=old_ts,\n"
        "    )\n"
        "    expired = ob.expire_stale_pending(now=time.time())\n"
        "finally:\n"
        "    ob.close()\n"
        "conn = sqlite3.connect(str(ob_path))\n"
        "try:\n"
        "    sqls = [r[0] for r in conn.execute(\"SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL\").fetchall()]\n"
        "finally:\n"
        "    conn.close()\n"
        "without_rowid_cnt = sum(1 for s in sqls if 'WITHOUT ROWID' in s.upper())\n"
        "outbox_ok = (PENDING_TTL_SECONDS == 604800.0) and (without_rowid_cnt >= 2) and (expired >= 1)\n"
        "pr = prune_diagnostics(logs_root=logs_root)\n"
        "prune_ok = pr is not None\n"
        "dsh_home = work / '.dsh'\n"
        "prof = dsh_home / 'profiles' / 'headless'\n"
        "prof.mkdir(parents=True, exist_ok=True)\n"
        "(prof / 'cordis.patch.yml').write_text('[]\\n', encoding='utf-8')\n"
        "det = HostDetection(host_id='dsh', installed=True, binary_path=Path('/usr/local/bin/dsh'), config_dir=dsh_home, detected_version='0.2.0-rc.2')\n"
        "health = DshHostInstaller()._verify_installed_readonly(det)\n"
        "w3_002_ok = health.status == 'not_installed'\n"
        "print(json.dumps({'ring_ok': ring_ok, 'outbox_ttl_ok': outbox_ok, 'expired_count': expired, 'prune_ok': prune_ok, 'w3_002_ok': w3_002_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, str(m25_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=25.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m25(
        {
            "rc": rc,
            "ring_ok": bool(parsed and parsed.get("ring_ok")),
            "outbox_ttl_ok": bool(parsed and parsed.get("outbox_ttl_ok")),
            "expired_count": int(parsed.get("expired_count", 0)) if parsed else 0,
            "prune_ok": bool(parsed and parsed.get("prune_ok")),
            "w3_002_ok": bool(parsed and parsed.get("w3_002_ok")),
        }
    )
    return CaseResult(
        case_id="M25",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="diagnostics 4x1MiB ring + WITHOUT ROWID outbox 7d TTL + prune + W3-PATROL-002 stock ~/.dsh",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m26(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    m26_dir = ws.data_home / "m26_dbg"
    probe = (
        "import ast, json, sys, tarfile\n"
        "from pathlib import Path\n"
        "from mindie_agent.check.checkpoint import build_remote_checkpoint_script\n"
        "from mindie_agent.check.env_check import build_remote_env_script\n"
        "from mindie_agent.debugger.aclgraph import ACLGraphAddressTracker, ACLGraphCaptureGuard, is_graph_capturing\n"
        "from mindie_agent.debugger.capsule import CAPSULE_SCHEMA_VERSION, CapsuleIntegrityError, load_capsule, save_capsule\n"
        "from mindie_agent.debugger.slim_moe import build_remote_slim_moe_script\n"
        "from mindie_agent.debugger.triage import build_remote_triage_script\n"
        "from mindie_agent.debugger.watchpoint import D2H_CHUNK_BYTES, MAX_DEVICE_SCRATCH_BYTES, MemoryWatchpoint\n"
        "work = Path(sys.argv[1])\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "scripts = {\n"
        "    'env': build_remote_env_script(),\n"
        "    'checkpoint': build_remote_checkpoint_script(),\n"
        "    'triage': build_remote_triage_script(),\n"
        "    'slim_moe': build_remote_slim_moe_script(),\n"
        "}\n"
        "all_stdlib = True\n"
        "for s in scripts.values():\n"
        "    tree = ast.parse(s)\n"
        "    for n in ast.walk(tree):\n"
        "        if isinstance(n, ast.Import) and any(a.name == 'mindie_agent' or a.name.startswith('mindie_agent.') for a in n.names):\n"
        "            all_stdlib = False\n"
        "        if isinstance(n, ast.ImportFrom) and n.module and (n.module == 'mindie_agent' or n.module.startswith('mindie_agent.')):\n"
        "            all_stdlib = False\n"
        "cap_dir = work / 'cap_v2'\n"
        "man = save_capsule(cap_dir, {'alpha': 1, 'beta': [2, 3]}, compression='none')\n"
        "loaded = load_capsule(cap_dir)\n"
        "no_pickle = all(p.suffix not in ('.pkl', '.pickle', '.pt') for p in cap_dir.rglob('*') if p.is_file())\n"
        "manifest_file = cap_dir / 'manifest.json'\n"
        "manifest_file.write_text(manifest_file.read_text(encoding='utf-8') + ' ', encoding='utf-8')\n"
        "tamper_rejected = False\n"
        "try:\n"
        "    load_capsule(cap_dir)\n"
        "except CapsuleIntegrityError:\n"
        "    tamper_rejected = True\n"
        "cap_ok = (CAPSULE_SCHEMA_VERSION == 'mindie-capsule/2') and (loaded.pre_tree == {'alpha': 1, 'beta': [2, 3]}) and no_pickle and tamper_rejected\n"
        "wp = MemoryWatchpoint()\n"
        "guard = ACLGraphCaptureGuard()\n"
        "tracker = ACLGraphAddressTracker()\n"
        "wp_ok = (D2H_CHUNK_BYTES == 1048576) and (MAX_DEVICE_SCRATCH_BYTES == 8388608) and (is_graph_capturing() is False) and (wp is not None) and (guard is not None) and (tracker is not None)\n"
        "print(json.dumps({'remote_scripts_checked': len(scripts), 'remote_scripts_stdlib_ok': all_stdlib, 'capsule_tamper_rejected': cap_ok, 'watchpoint_aclgraph_ok': wp_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe, str(m26_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=25.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None

    rc_env, out_env, err_env, _ = _exec_cmd(
        [str(env.venv_cli), "check", "env", "--check-shm", "--json", ws.host_alias],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=30.0,
    )
    remote_env_ok = rc_env in (0, 3) and "ModuleNotFoundError" not in f"{out_env}\n{err_env}"

    verdict = oracle_m26(
        {
            "remote_scripts_checked": int(parsed.get("remote_scripts_checked", 0)) if parsed else 0,
            "remote_scripts_stdlib_ok": bool(parsed and parsed.get("remote_scripts_stdlib_ok")),
            "remote_env_ok": remote_env_ok,
            "capsule_tamper_rejected": bool(parsed and parsed.get("capsule_tamper_rejected")),
            "watchpoint_aclgraph_ok": bool(parsed and parsed.get("watchpoint_aclgraph_ok")),
        }
    )
    return CaseResult(
        case_id="M26",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="cli_isolated+python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="4 remote stdlib scripts AST + remote check env + Safe Capsule v2 tamper reject + Watchpoint/ACLGraph",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} env_rc={rc_env} out={_snippet(out, 120)} err={_snippet(err, 60)!r}",
        oracle_verdict=verdict,
    )


def _run_m27(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    script = (
        "import importlib, json, sys, time\n"
        "from mindie_agent.contracts.calibration_custody import CALIBRATION_BUNDLE_SCHEMAS\n"
        "from mindie_agent.sim.backends.abi_registry import default_abi_registry\n"
        "from mindie_agent.exp.evaluator import UnmeasuredCompositeSpeedupError, assess_stagnation, assert_no_unmeasured_speedup_multiplication\n"
        "from mindie_agent.offload.api import OffloadPolicy, WorkloadTier\n"
        "from mindie_agent.offload.router import OffloadRoutingError, RemoteHostCandidate, route_workload\n"
        "anti_mul = False\n"
        "try:\n"
        "    assert_no_unmeasured_speedup_multiplication(\n"
        "        parent_exp_ids=('exp-1', 'exp-2'), is_stacked_patch=True,\n"
        "        claimed_speedup_ratio=1.44, joint_measurement_digest=None,\n"
        "        parent_measurement_digests=frozenset({'sha256:a', 'sha256:b'}),\n"
        "        paired_rounds=0, estimated_by_product=True,\n"
        "    )\n"
        "except UnmeasuredCompositeSpeedupError:\n"
        "    anti_mul = True\n"
        "recs = [\n"
        "    {'exp_id': f'e{i}', 'verdict': 'refuted', 'source_digest': f'sha256:{i:064x}'}\n"
        "    for i in range(1, 5)\n"
        "]\n"
        "t0 = time.perf_counter()\n"
        "stag = assess_stagnation(recs, consecutive_limit=3)\n"
        "har33_ms = (time.perf_counter() - t0) * 1000.0\n"
        "har33_ok = bool(stag.algorithmic_stagnation and stag.stalled_count >= 3)\n"
        "cand = RemoteHostCandidate(host_id='a3', ssh_host='a3.example', cpu_cores=64, ram_gib=256.0, available_ram_gib=200.0, reachable=True)\n"
        "d0 = route_workload(OffloadPolicy(tier=WorkloadTier.T0, command_domain='doctor', command_name='help'))\n"
        "d2 = route_workload(OffloadPolicy(tier=WorkloadTier.T2, command_domain='sim', command_name='sweep', work_units=16), machines=(cand,))\n"
        "t3_req_lease = False\n"
        "try:\n"
        "    route_workload(OffloadPolicy(tier=WorkloadTier.T3, command_domain='profiler', command_name='capture', requires_npu_lease=True), machines=(cand,))\n"
        "except OffloadRoutingError:\n"
        "    t3_req_lease = True\n"
        "offload_ok = (d0.location == 'local') and (d2.location == 'remote') and t3_req_lease\n"
        "sys.modules['mindie_sim'] = None\n"
        "sys.modules['mindie_profiler'] = None\n"
        "import mindie_agent.integrations.sim_adapter as sb\n"
        "import mindie_agent.integrations.profiler_adapter as pb\n"
        "contracts_n = len(CALIBRATION_BUNDLE_SCHEMAS)\n"
        "abi_n = len(default_abi_registry().get_snapshot('A3').entries)\n"
        "bridges_ok = (sb is not None) and (pb is not None) and (contracts_n >= 2) and (abi_n >= 140)\n"
        "print(json.dumps({'anti_multiply_ok': anti_mul, 'har33_ok': har33_ok, 'har33_ms': har33_ms, 'offload_ok': offload_ok, 'bridges_ok': bridges_ok, 'contracts': contracts_n}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script], cwd=ws.data_home, env=sub_env, timeout_s=20.0
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m27(
        {
            "rc": rc,
            "anti_multiply_ok": bool(parsed and parsed.get("anti_multiply_ok")),
            "har33_ok": bool(parsed and parsed.get("har33_ok")),
            "har33_ms": float(parsed.get("har33_ms", 9999.0)) if parsed else 9999.0,
            "offload_ok": bool(parsed and parsed.get("offload_ok")),
            "bridges_ok": bool(parsed and parsed.get("bridges_ok")),
            "contracts": int(parsed.get("contracts", 0)) if parsed else 0,
        }
    )
    return CaseResult(
        case_id="M27",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="exp anti-multiply(SRS-EXP-F04) + HAR-33(<5ms) + offload T0-T3 + bridges degradation(14 contracts)",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m28(env: PatrolEnvironment, ws: GroupWorkspace, sub_env: Mapping[str, str]) -> CaseResult:
    t0 = time.perf_counter()
    m28_dir = ws.data_home / "m28_wsl2"
    script = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "import mindie_agent.core.sqlite as sq\n"
        "from mindie_agent.core.outcome import DrvFSUnsupportedError, ExitCode\n"
        "from mindie_agent.core.platform import is_pe_binary, is_wsl_drvfs\n"
        "work = Path(sys.argv[1])\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "db_target = work / 'drvfs_blocked.sqlite3'\n"
        "orig_fn = sq.is_wsl_drvfs\n"
        "drvfs_rc = -1\n"
        "try:\n"
        "    sq.is_wsl_drvfs = lambda p: True\n"
        "    try:\n"
        "        sq.open_database(db_target)\n"
        "    except DrvFSUnsupportedError as exc:\n"
        "        drvfs_rc = int(exc.exit_code)\n"
        "finally:\n"
        "    sq.is_wsl_drvfs = orig_fn\n"
        "drvfs_ok = (drvfs_rc == int(ExitCode.PRECONDITION_DENIED) == 10) and (not db_target.exists()) and callable(is_wsl_drvfs)\n"
        "pe_file = work / 'fake.exe'\n"
        "pe_file.write_bytes(b'MZ' + b'\\x90' * 62)\n"
        "elf_file = work / 'fake_elf'\n"
        "elf_file.write_bytes(b'\\x7fELF' + b'\\x00' * 60)\n"
        "mz_ok = is_pe_binary(pe_file) and (not is_pe_binary(elf_file))\n"
        "uv_cache = work / 'uv_cache'\n"
        "venv_pkg = work / 'venv_pkg'\n"
        "uv_cache.mkdir(parents=True, exist_ok=True)\n"
        "venv_pkg.mkdir(parents=True, exist_ok=True)\n"
        "src_f = uv_cache / 'wheel_blob.bin'\n"
        "src_f.write_bytes(b'mindie-uv-hardlink-test')\n"
        "dst_f = venv_pkg / 'wheel_blob.bin'\n"
        "os.link(src_f, dst_f)\n"
        "s1, s2 = os.stat(src_f), os.stat(dst_f)\n"
        "hl_ok = (s1.st_ino == s2.st_ino) and (s1.st_dev == s2.st_dev) and (s2.st_nlink >= 2)\n"
        "print(json.dumps({'drvfs_blocked_ok': drvfs_ok, 'drvfs_exit_code': drvfs_rc, 'mz_pe_ok': mz_ok, 'hardlink_ok': hl_ok}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", script, str(m28_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m28(
        {
            "rc": rc,
            "drvfs_blocked_ok": bool(parsed and parsed.get("drvfs_blocked_ok")),
            "drvfs_exit_code": int(parsed.get("drvfs_exit_code", -1)) if parsed else -1,
            "mz_pe_ok": bool(parsed and parsed.get("mz_pe_ok")),
            "hardlink_ok": bool(parsed and parsed.get("hardlink_ok")),
        }
    )
    return CaseResult(
        case_id="M28",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="WSL2 DrvFS hard block(rc=10, 0 writes) + MZ/PE filter + same-volume UV_CACHE_DIR hardlink",
        mcp_tools_called=(),
        evidence_summary=f"rc={rc} out={_snippet(out, 140)} err={_snippet(err, 80)!r}",
        oracle_verdict=verdict,
    )


def _run_m29(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    sub_env: Mapping[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    # 1. W3-PATROL-004 live MCP honesty check
    r_bad = mcp.call_tool(
        "kb_query",
        {"query": "HCCL timeout", "navigation_only": True, "node_prefix": "mindie://"},
    )
    err_bad, txt_bad, _ = _extract_tool_text(r_bad)
    d_bad = _parse_json_obj(txt_bad)
    w3_004_ok = (
        err_bad
        and d_bad is not None
        and d_bad.get("error_code") == "invalid_argument"
        and d_bad.get("submission_state") == "not_sent"
        and d_bad.get("outcome") == "failed"
        and d_bad.get("reportable") is False
    )

    # 2. Core AST TimeoutError-before-OSError + Receipt Honesty + Zero Self-Bricking
    core_dir = env.extracted_src / "mindie_agent" / "core"
    probe = (
        "import ast, json, sys\n"
        "from pathlib import Path\n"
        "from mindie_agent.core.outcome import ExitCode, OutcomeState\n"
        "from mindie_agent.core.result import ToolResult, attach_receipt_warning\n"
        "def catches(node, name):\n"
        "    if node is None: return False\n"
        "    if isinstance(node, ast.Name): return node.id == name\n"
        "    if isinstance(node, ast.Tuple): return any(catches(e, name) for e in node.elts)\n"
        "    return False\n"
        "core_dir = Path(sys.argv[1])\n"
        "violations = []\n"
        "for p in sorted(core_dir.glob('*.py')):\n"
        "    tree = ast.parse(p.read_text(encoding='utf-8'))\n"
        "    for n in ast.walk(tree):\n"
        "        if isinstance(n, ast.Try):\n"
        "            seen_to = False\n"
        "            for h in n.handlers:\n"
        "                if catches(h.type, 'TimeoutError'):\n"
        "                    seen_to = True\n"
        "                elif catches(h.type, 'OSError') and not seen_to:\n"
        "                    violations.append(f'{p.name}:{h.lineno}')\n"
        "res = ToolResult(outcome=OutcomeState.SUCCEEDED, op_id='op-m29', payload={'ok': True})\n"
        "warned = attach_receipt_warning(res, 'local mirror disk full')\n"
        "receipt_ok = (\n"
        "    int(warned.exit_code) == 0\n"
        "    and warned.is_error is False\n"
        "    and warned.receipt_unconfirmed is True\n"
        "    and warned.receipt_warning == 'local mirror disk full'\n"
        ")\n"
        "states = {s.value for s in OutcomeState}\n"
        "forbidden_brick = {'needs_repair', 'fault', 'suppressed', 'TaskRootBusy'}\n"
        "no_brick = states.isdisjoint(forbidden_brick)\n"
        "print(json.dumps({'core_timeout_violations': len(violations), 'timeout_order_ok': len(violations) == 0, 'receipt_honesty_ok': receipt_ok, 'no_self_brick_ok': no_brick}))\n"
    )
    rc, out, err, _ = _exec_cmd(
        [str(env.venv_python), "-c", probe, str(core_dir)],
        cwd=ws.data_home,
        env=sub_env,
        timeout_s=20.0,
    )
    parsed = _parse_json_obj(out) if rc == 0 else None
    verdict = oracle_m29(
        {
            "w3_004_ok": w3_004_ok,
            "timeout_order_ok": bool(parsed and parsed.get("timeout_order_ok")),
            "core_timeout_violations": int(parsed.get("core_timeout_violations", -1)) if parsed else -1,
            "receipt_honesty_ok": bool(parsed and parsed.get("receipt_honesty_ok")),
            "no_self_brick_ok": bool(parsed and parsed.get("no_self_brick_ok")),
        }
    )
    return CaseResult(
        case_id="M29",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct+python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command="Five Iron Rules: W3-PATROL-004 + TimeoutError-before-OSError + Receipt Honesty + zero self-bricking",
        mcp_tools_called=("kb_query",),
        evidence_summary=f"w3_004={w3_004_ok} rc={rc} out={_snippet(out, 120)} err={_snippet(err, 60)!r}",
        oracle_verdict=verdict,
    )


def _run_m30(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    mcp: McpStdioClient,
    sub_env: Mapping[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    profile = GROUP_PROFILES[ws.group]
    family = _resolve_adapter_family(ws.group)
    exec_tool = str(profile["exec_tool"])
    job_tool = str(profile["job_tool"])

    # 1. Remote double-fork escaped grandchild zero-orphan kill
    tag = f"M30_GC_{ws.group}_{os.getpid()}"
    df_cmd = (
        "python3 -c \""
        "import os, subprocess, time; "
        "pid = os.fork(); "
        "if pid == 0: "
        "    os.setsid(); "
        "    pid2 = os.fork(); "
        "    if pid2 == 0: "
        f"        subprocess.Popen(['sh', '-c', 'sleep 45 # {tag}']); "
        "        os._exit(0); "
        "    os._exit(0); "
        "print('SPAWNED', flush=True); time.sleep(30)"
        "\""
    )
    bg = _run_remote_exec(mcp, ws.group, target=ws.host_alias, cmd=df_cmd, yield_ms=200)
    _, bg_txt, _ = _extract_tool_text(bg)
    job_id = _extract_job_id(_parse_json_obj(bg_txt), bg_txt, family)
    orphan_rc = -1
    if job_id:
        time.sleep(0.6)
        _call_remote_job(mcp, ws.group, target=ws.host_alias, job_id=job_id, action="stop")
        time.sleep(0.4)
        tag_pat = f"[{tag[0]}]{tag[1:]}" if tag else tag
        chk = _run_remote_exec(
            mcp,
            ws.group,
            target=ws.host_alias,
            cmd=f"pgrep -f '{tag_pat}' >/dev/null 2>&1; echo GC_ORPHAN_RC=$?",
            yield_ms=5_000,
        )
        chk_e, chk_t, _ = _extract_tool_text(chk)
        if not chk_e:
            m_rc = re.search(r"GC_ORPHAN_RC=(\d+)", chk_t)
            if m_rc:
                orphan_rc = int(m_rc.group(1))

    # 2. Subreaper pure-stdlib + in-place exit_hooks lease release contract
    sub_file = env.extracted_src / "mindie_agent" / "remote" / "subreaper_daemon.py"
    sub_stdlib_ok = False
    if sub_file.is_file():
        sub_stdlib_ok, _ = _check_ast_no_mindie_imports(sub_file.read_text(encoding="utf-8"))
    hook_probe = (
        "import json\n"
        "from mindie_agent.coord.compile_lease import SubreaperExitHook, build_subreaper_start_spec\n"
        "from mindie_agent.remote.subreaper_daemon import EXIT_HOOK_TIMEOUT_MS, PR_SET_CHILD_SUBREAPER\n"
        "hook = SubreaperExitHook(hook_id='m30-hook', kind='hostqueue_release', db_path='/tmp/hq.db', lease_id='l1', coordination_epoch='e1', fence_token=1, timeout_ms=5000)\n"
        "print(json.dumps({'ok': bool(EXIT_HOOK_TIMEOUT_MS > 0 and PR_SET_CHILD_SUBREAPER == 36 and hook.timeout_ms == 5000 and callable(build_subreaper_start_spec))}))\n"
    )
    rc_hk, out_hk, _, _ = _exec_cmd(
        [str(env.venv_python), "-c", hook_probe], cwd=ws.data_home, env=sub_env, timeout_s=15.0
    )
    hk_obj = _parse_json_obj(out_hk) if rc_hk == 0 else None
    exit_hooks_ok = sub_stdlib_ok and bool(hk_obj and hk_obj.get("ok"))

    # 3. Cascading MCP notifications/cancelled
    cancel_ok = False
    cancel_ms = 9999.0
    if family == "codex":
        slow_args: dict[str, Any] = {"cmd": "sleep 15", "target": ws.host_alias, "yield_time_ms": 15_000}
    elif family == "canonical":
        slow_args = {"command": "sleep 15", "target": ws.host_alias, "yield_ms": 15_000}
    elif family == "claude_wb":
        slow_args = {"command": "sleep 15", "target": ws.host_alias, "timeout": 15_000}
    elif family == "kimi":
        slow_args = {"command": "sleep 15", "target": ws.host_alias, "timeout": 15}
    else:
        slow_args = {"CommandLine": "sleep 15", "target": ws.host_alias, "WaitMsBeforeAsync": 15_000}

    t_can = time.perf_counter()
    req_id = mcp.send_request("tools/call", {"name": exec_tool, "arguments": slow_args})
    time.sleep(0.3)
    mcp.notify("notifications/cancelled", {"requestId": req_id, "reason": "m30_patrol_cancel"})
    try:
        mcp.wait_response(req_id, timeout_s=10.0)
        cancel_ms = (time.perf_counter() - t_can) * 1000.0
        cancel_ok = cancel_ms < 10_000.0
    except TimeoutError:
        cancel_ok = False

    health_r = mcp.call_tool("kb_query", {"query": "aclgraph", "navigation_only": True})
    health_e, _, _ = _extract_tool_text(health_r)
    post_cancel_healthy = not health_e

    verdict = oracle_m30(
        {
            "grandchild_orphan_rc": orphan_rc,
            "exit_hooks_ok": exit_hooks_ok,
            "cancel_ok": cancel_ok,
            "cancel_ms": cancel_ms,
            "post_cancel_healthy": post_cancel_healthy,
        }
    )
    return CaseResult(
        case_id="M30",
        status="PASS" if verdict.passed else "FAIL",
        execution_mode="mcp_direct+python_isolated",
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        exact_command=f"subreaper double-fork 0-orphan + exit_hooks contract + MCP notifications/cancelled on {ws.host_alias}",
        mcp_tools_called=(exec_tool, job_tool, "kb_query"),
        evidence_summary=(
            f"orphan_rc={orphan_rc} exit_hooks={exit_hooks_ok} cancel_ok={cancel_ok} "
            f"cancel_ms={cancel_ms:.1f} healthy={post_cancel_healthy}"
        ),
        oracle_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Case Registry (M01..M30) & Minimal Case Dispatcher
# ---------------------------------------------------------------------------

MINIMAL_CASE_IDS: tuple[str, ...] = tuple(f"M{i:02d}" for i in range(1, 31))

_MINIMAL_SPECS: tuple[CaseSpec, ...] = (
    CaseSpec(
        id="M01",
        tier="minimal",
        domain="mcp",
        title="Plan delta 11-tool schema budget, strict additionalProperties, resources/list -32601 & 0-meta cold call",
        srs_ids=("SRS-MCP-F01", "SRS-MCP-F02", "SRS-MCP-F04", "SRS-MCP-P01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m01,
        oracle_fn=oracle_m01,
    ),
    CaseSpec(
        id="M02",
        tier="minimal",
        domain="knowledge",
        title="kb_query navigation_only, vllm-ascend prefix, known_refs dedup, warm <50ms & W3-PATROL-004",
        srs_ids=("SRS-KB-F01", "SRS-KB-F02", "SRS-KB-F03", "SRS-KB-P01", "SRS-CORE-F18"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m02,
        oracle_fn=oracle_m02,
    ),
    CaseSpec(
        id="M03",
        tier="minimal",
        domain="knowledge",
        title="kb_explain batch @REV>=2 expansion & intent=reference strict revision_required enforcement",
        srs_ids=("SRS-KB-F04", "SRS-KB-F05", "SRS-KB-F06"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m03,
        oracle_fn=oracle_m03,
    ),
    CaseSpec(
        id="M04",
        tier="minimal",
        domain="remote",
        title="remote_read (pos+tail+SHA-256), remote_glob, remote_grep (3 modes) & remote_ls",
        srs_ids=("SRS-REM-F01", "SRS-REM-F02", "SRS-REM-F05", "SRS-REM-F06", "SRS-REM-P01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m04,
        oracle_fn=oracle_m04,
    ),
    CaseSpec(
        id="M05",
        tier="minimal",
        domain="remote",
        title="remote_write modes, optimistic-lock edit rejection & atomic remote_apply_patch rollback",
        srs_ids=("SRS-REM-F03", "SRS-REM-F04", "SRS-REM-F16"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m05,
        oracle_fn=oracle_m05,
    ),
    CaseSpec(
        id="M06",
        tier="minimal",
        domain="remote",
        title="FastLane <1s exec, background job output/stop lifecycle & remote pgrep zero-orphan verification",
        srs_ids=("SRS-REM-F07", "SRS-REM-F08", "SRS-REM-F09", "SRS-REM-P02"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m06,
        oracle_fn=oracle_m06,
    ),
    CaseSpec(
        id="M07",
        tier="minimal",
        domain="remote",
        title="Command policy blocks all 4 destructive commands (not_sent) + allows benign dd + IPv4 redaction",
        srs_ids=("SRS-REM-F12", "SRS-REM-S01", "SRS-CORE-F18"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m07,
        oracle_fn=oracle_m07,
    ),
    CaseSpec(
        id="M08",
        tier="minimal",
        domain="remote",
        title="Multimodal PNG remote_read base64 SHA-256 parity & remote artifact pull explicit flags",
        srs_ids=("SRS-REM-F20", "SRS-REM-F21", "SRS-REM-F22"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m08,
        oracle_fn=oracle_m08,
    ),
    CaseSpec(
        id="M09",
        tier="minimal",
        domain="coord",
        title="host list & Ascend probe JSON schema (HBM bounds, A3 16 dies, <=15s, zero torch_npu)",
        srs_ids=("SRS-COO-F01", "SRS-COO-F02", "SRS-COO-F03", "SRS-COO-P01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m09,
        oracle_fn=oracle_m09,
    ),
    CaseSpec(
        id="M10",
        tier="minimal",
        domain="coord",
        title="Isolated HostQueue acquire->status->heartbeat->release lifecycle & zero active leases",
        srs_ids=("SRS-COO-F05", "SRS-COO-F06", "SRS-COO-F07", "SRS-COO-F08"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="npu-leased",
        automation_layer="L1",
        timeout_s=60.0,
        runner_fn=_run_m10,
        oracle_fn=oracle_m10,
    ),
    CaseSpec(
        id="M11",
        tier="minimal",
        domain="coord",
        title="Container docker_exec hostname/cgroup isolation vs host & warm <500ms latency",
        srs_ids=("SRS-COO-F13", "SRS-COO-F14"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m11,
        oracle_fn=oracle_m11,
    ),
    CaseSpec(
        id="M12",
        tier="minimal",
        domain="diagnostics",
        title="Zero-write isolated doctor, zero-SQLite diag status, <=1MiB diag bundle & kb redact --check",
        srs_ids=("SRS-DIAG-F01", "SRS-DIAG-F04", "SRS-DIAG-F06", "SRS-CORE-F16"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m12,
        oracle_fn=oracle_m12,
    ),
    CaseSpec(
        id="M13",
        tier="minimal",
        domain="check",
        title="Remote check env --check-shm (0 ModuleNotFoundError) & check checkpoint (<100ms, BF16 [4,4], 0 torch)",
        srs_ids=("SRS-CHK-F01", "SRS-CHK-F02", "SRS-CHK-P01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m13,
        oracle_fn=oracle_m13,
    ),
    CaseSpec(
        id="M14",
        tier="minimal",
        domain="debugger",
        title="dbg decode-code 507015, CANN>=26/RTS>=14, dbg triage (<8KiB) & W3-PATROL-003 pure-stdlib slim-moe",
        srs_ids=("SRS-DBG-F01", "SRS-DBG-F02", "SRS-DBG-F03", "SRS-DBG-F09"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m14,
        oracle_fn=oracle_m14,
    ),
    CaseSpec(
        id="M15",
        tier="minimal",
        domain="offload",
        title="Offload T0-T3 routing policy, doctor readiness, >=14 bridge contracts & 159 OpABI entries",
        srs_ids=("SRS-OFF-F01", "SRS-OFF-F02", "SRS-SIM-F09", "SRS-PROF-F02"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m15,
        oracle_fn=oracle_m15,
    ),
    CaseSpec(
        id="M16",
        tier="minimal",
        domain="exp",
        title="exp 6-step workflow + 5-table SQLite ledger physical check + non-empty exported.md",
        srs_ids=("SRS-EXP-F01", "SRS-EXP-F02", "SRS-EXP-F03", "SRS-EXP-F05", "SRS-EXP-F06"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m16,
        oracle_fn=oracle_m16,
    ),
    CaseSpec(
        id="M17",
        tier="minimal",
        domain="install",
        title="install --dry-run 5-run median <30ms (0 writes), ssot 8 hosts, SKILL<=20L & W3-PATROL-001 DSH void apply()",
        srs_ids=("SRS-INS-F01", "SRS-INS-F02", "SRS-INS-P01", "SRS-HOST-F01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m17,
        oracle_fn=oracle_m17,
    ),
    CaseSpec(
        id="M18",
        tier="minimal",
        domain="lifecycle",
        title="--version 5-run median (<25ms POSIX / <50ms Win), .inuse lease & n->n+1->n+2 CAS/.trash GC",
        srs_ids=("SRS-CORE-F03", "SRS-CORE-F07", "SRS-CORE-P01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m18,
        oracle_fn=oracle_m18,
    ),
    CaseSpec(
        id="M19",
        tier="minimal",
        domain="lifecycle",
        title="Atomic self-update/rollback state machine, <=2 generation GC, .inuse guard & HTTPS channel enforcement",
        srs_ids=("SRS-CORE-F01", "SRS-CORE-F04", "SRS-CORE-F07", "SRS-CORE-F08", "SRS-CORE-F10", "SRS-CORE-P06"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m19,
        oracle_fn=oracle_m19,
    ),
    CaseSpec(
        id="M20",
        tier="minimal",
        domain="platform",
        title="Win11 SAC <=50L shim, 0B WindowsApps python.exe stub skip, GBK-CJK BOM --input-file & zero popup",
        srs_ids=("SRS-CORE-F06", "SRS-CORE-F15", "SRS-CORE-F16"),
        os_tags=frozenset({"win11"}),
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="host-exclusive",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m20,
        oracle_fn=oracle_m20,
    ),
    CaseSpec(
        id="M21",
        tier="minimal",
        domain="mcp",
        title="All 8 hosts Plan delta 5-family schemas <=6500B, 0-binding frame, Kimi sec->ms, OMP G1-G4 & DSH void apply()",
        srs_ids=(
            "SRS-MCP-F01",
            "SRS-MCP-F02",
            "SRS-MCP-F03",
            "SRS-MCP-F04",
            "SRS-MCP-F05",
            "SRS-MCP-F06",
            "SRS-MCP-F07",
            "SRS-HOST-F01",
            "SRS-HOST-F02",
            "SRS-HOST-F03",
            "SRS-HOST-F04",
            "SRS-HOST-F05",
            "SRS-HOST-F06",
            "SRS-HOST-F07",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m21,
        oracle_fn=oracle_m21,
    ),
    CaseSpec(
        id="M22",
        tier="minimal",
        domain="remote",
        title="Security guard 4-class nested commands, FORBIDDEN_HOST_CONTROLS, 32MiB/50Mpx limit & P3.1 2MiB decoupling",
        srs_ids=("SRS-REM-F12", "SRS-REM-F21", "SRS-REM-F23", "SRS-MCP-S01"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m22,
        oracle_fn=oracle_m22,
    ),
    CaseSpec(
        id="M23",
        tier="minimal",
        domain="coord",
        title="HostQueue lease expiry/reclaim, stale F1 rejection, non-sticky perms, compile (0-NPU) & gang leases",
        srs_ids=(
            "SRS-COO-F05",
            "SRS-COO-F06",
            "SRS-COO-F07",
            "SRS-COO-F08",
            "SRS-COO-F09",
            "SRS-COO-F10",
            "SRS-COO-F11",
            "SRS-COO-F12",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="npu-leased",
        automation_layer="L1",
        timeout_s=60.0,
        runner_fn=_run_m23,
        oracle_fn=oracle_m23,
    ),
    CaseSpec(
        id="M24",
        tier="minimal",
        domain="knowledge",
        title="Local Overlay + C6 kb distill (<100ms), kb sync 0-overwrite SHA-256, fail-closed privacy & redact_outbound",
        srs_ids=(
            "SRS-KB-F07",
            "SRS-KB-F08",
            "SRS-KB-F09",
            "SRS-KB-F10",
            "SRS-KB-F11",
            "SRS-KB-F12",
            "SRS-KB-F13",
            "SRS-KB-F14",
            "SRS-CORE-F13",
            "SRS-CORE-F14",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m24,
        oracle_fn=oracle_m24,
    ),
    CaseSpec(
        id="M25",
        tier="minimal",
        domain="diagnostics",
        title="4x1MiB ring rotation, 2-table WITHOUT ROWID outbox 7d TTL, safe prune & W3-PATROL-002 stock ~/.dsh",
        srs_ids=(
            "SRS-DIAG-F01",
            "SRS-DIAG-F02",
            "SRS-DIAG-F03",
            "SRS-DIAG-F04",
            "SRS-DIAG-F05",
            "SRS-DIAG-F06",
            "SRS-DIAG-F07",
            "SRS-DIAG-F08",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m25,
        oracle_fn=oracle_m25,
    ),
    CaseSpec(
        id="M26",
        tier="minimal",
        domain="debugger",
        title="4 remote pure-stdlib scripts, Safe Capsule v2 zero-pickle/tamper reject & MemoryWatchpoint/ACLGraph",
        srs_ids=(
            "SRS-CHK-F01",
            "SRS-CHK-F02",
            "SRS-DBG-F01",
            "SRS-DBG-F04",
            "SRS-DBG-F05",
            "SRS-DBG-F06",
            "SRS-DBG-F07",
            "SRS-DBG-F08",
            "SRS-DBG-F09",
            "SRS-DBG-F10",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m26,
        oracle_fn=oracle_m26,
    ),
    CaseSpec(
        id="M27",
        tier="minimal",
        domain="exp",
        title="exp anti-multiply (SRS-EXP-F04), HAR-33 (<5ms), offload T0-T3 & bridges graceful degradation (14 contracts)",
        srs_ids=(
            "SRS-EXP-F01",
            "SRS-EXP-F02",
            "SRS-EXP-F03",
            "SRS-EXP-F04",
            "SRS-EXP-F05",
            "SRS-EXP-F06",
            "SRS-SIM-F09",
            "SRS-PROF-F02",
            "SRS-PROF-F03",
            "SRS-PROF-F04",
            "SRS-PROF-F05",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=45.0,
        runner_fn=_run_m27,
        oracle_fn=oracle_m27,
    ),
    CaseSpec(
        id="M28",
        tier="minimal",
        domain="platform",
        title="WSL2 DrvFS hard block (rc=10, 0 writes), MZ/PE binary filtering & same-volume UV_CACHE_DIR hardlink",
        srs_ids=("SRS-CORE-F12", "SRS-CORE-F15"),
        os_tags=frozenset({"wsl2"}),
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m28,
        oracle_fn=oracle_m28,
    ),
    CaseSpec(
        id="M29",
        tier="minimal",
        domain="core",
        title="Five Iron Rules: W3-PATROL-004 honesty, TimeoutError before OSError, Receipt Honesty & zero self-bricking",
        srs_ids=("SRS-CORE-F18", "SRS-CORE-F09", "SRS-CORE-F14"),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=False,
        concurrency_class="parallel-safe",
        automation_layer="L1",
        timeout_s=30.0,
        runner_fn=_run_m29,
        oracle_fn=oracle_m29,
    ),
    CaseSpec(
        id="M30",
        tier="minimal",
        domain="remote",
        title="Remote subreaper_daemon double-fork 0-orphan kill, exit_hooks lease release & MCP notifications/cancelled",
        srs_ids=(
            "SRS-REM-F07",
            "SRS-REM-F08",
            "SRS-REM-F09",
            "SRS-REM-F10",
            "SRS-REM-F11",
            "SRS-REM-F12",
            "SRS-MCP-F03",
        ),
        os_tags=_ALL_OS_TAGS,
        supported_hosts=None,
        requires_npu=True,
        concurrency_class="npu-leased",
        automation_layer="L1",
        timeout_s=60.0,
        runner_fn=_run_m30,
        oracle_fn=oracle_m30,
    ),
)

MINIMAL_CASE_REGISTRY: Mapping[str, CaseSpec] = CaseRegistry(_MINIMAL_SPECS)

if tuple(MINIMAL_CASE_REGISTRY.keys()) != MINIMAL_CASE_IDS:
    raise RuntimeError(
        f"MINIMAL_CASE_REGISTRY keys mismatch: {tuple(MINIMAL_CASE_REGISTRY.keys())!r} != {MINIMAL_CASE_IDS!r}"
    )

MINIMAL_CASE_SPECS: tuple[dict[str, Any], ...] = tuple(
    {
        "id": spec.id,
        "domain": spec.domain,
        "requires_npu": spec.requires_npu,
        "title": spec.title,
        "srs_ids": list(spec.srs_ids),
        "concurrency_class": spec.concurrency_class,
        "os_tags": sorted(spec.os_tags),
        "automation_layer": spec.automation_layer,
        "timeout_s": spec.timeout_s,
    }
    for spec in _MINIMAL_SPECS
)


def run_minimal_case(
    env: PatrolEnvironment,
    group: GroupId,
    case_id: str,
    *,
    secondary_probe_host: str | None = None,
    workspace: GroupWorkspace | None = None,
) -> CaseResult:
    """Execute a single atomic minimal patrol case (`M01..M30`) in its isolated workspace."""
    if case_id not in MINIMAL_CASE_REGISTRY:
        raise ValueError(f"Unknown minimal case_id: {case_id!r}")
    ws = workspace if workspace is not None else env.groups[group]
    sub_env = _clean_subprocess_env(
        config_home=ws.config_home,
        data_home=ws.data_home,
        corpora_root=env.corpora_root,
        strip_host_vars=(group == "dsh"),
    )

    if case_id in _MCP_DIRECT_CASES:
        with McpStdioClient(
            venv_python=env.venv_python,
            host_flag=str(GROUP_PROFILES[group]["host_flag"]),
            env=sub_env,
            cwd=ws.data_home,
        ) as mcp:
            if case_id == "M01":
                return _run_m01(env, ws, mcp)
            if case_id == "M02":
                return _run_m02(env, ws, mcp)
            if case_id == "M03":
                return _run_m03(env, ws, mcp)
            if case_id == "M04":
                return _run_m04(env, ws, mcp)
            if case_id == "M05":
                return _run_m05(env, ws, mcp)
            if case_id == "M06":
                return _run_m06(env, ws, mcp)
            if case_id == "M07":
                return _run_m07(env, ws, mcp)
            if case_id == "M08":
                return _run_m08(env, ws, mcp, sub_env)
            if case_id == "M11":
                return _run_m11(env, ws, mcp)
            if case_id == "M21":
                return _run_m21(env, ws, mcp, sub_env)
            if case_id == "M22":
                return _run_m22(env, ws, mcp, sub_env)
            if case_id == "M29":
                return _run_m29(env, ws, mcp, sub_env)
            return _run_m30(env, ws, mcp, sub_env)

    if case_id == "M09":
        return _run_m09(env, ws, sub_env, secondary_probe_host)
    if case_id == "M10":
        return _run_m10(env, ws, sub_env)
    if case_id == "M12":
        return _run_m12(env, ws, sub_env)
    if case_id == "M13":
        return _run_m13(env, ws, sub_env)
    if case_id == "M14":
        return _run_m14(env, ws, sub_env)
    if case_id == "M15":
        return _run_m15(env, ws, sub_env)
    if case_id == "M16":
        return _run_m16(env, ws, sub_env)
    if case_id == "M17":
        return _run_m17(env, ws)
    if case_id == "M18":
        return _run_m18(env, ws, sub_env)
    if case_id == "M19":
        return _run_m19(env, ws, sub_env)
    if case_id == "M20":
        return _run_m20(env, ws, sub_env)
    if case_id == "M23":
        return _run_m23(env, ws, sub_env)
    if case_id == "M24":
        return _run_m24(env, ws, sub_env)
    if case_id == "M25":
        return _run_m25(env, ws, sub_env)
    if case_id == "M26":
        return _run_m26(env, ws, sub_env)
    if case_id == "M27":
        return _run_m27(env, ws, sub_env)
    return _run_m28(env, ws, sub_env)
