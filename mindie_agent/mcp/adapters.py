# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Absolute pure-function 5-family bidirectional semantic adapters (Plan delta).

[Role] Translate native tool calls across all 5 adapter families (canonical/+opencode,
claude_wb, agy, codex, kimi) into immutable canonical KernelOp values and project
KernelResult / errors back into standard MCP JSON payloads with family-native job ID keys.
[Invariants]
- 0 I/O, 0 subprocesses, 0 network, 0 disk locks, 0 polling, 0 mutable global state.
- AST-enforced purity: never imports os/io/pathlib/subprocess/socket/urllib/http/
  sqlite3/threading/multiprocessing/fcntl/msvcrt/time or calls open().
- Single stateless adapt_out() / adapt_error() shared across all 5 families.
[Timeouts & Locks] None (pure in-memory transformations <0.1ms).
[Side-Effect Policy] Strictly pure functions.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from mindie_agent.core.api import (
    EffectState,
    InputRepairHint,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
)
from mindie_agent.core.result import build_error_result
from mindie_agent.mcp.api import (
    AdapterFamily,
    AdapterInputError,
    DialectVariant,
    EditSpec,
    EntryType,
    GrepOutputMode,
    HarnessAdapter,
    JobAction,
    KbExplainOp,
    KbQueryOp,
    KbResult,
    KernelExecutionError,
    KernelOp,
    KernelResult,
    RemoteAdminOp,
    RemoteApplyPatchOp,
    RemoteBashOp,
    RemoteEditOp,
    RemoteExecResult,
    RemoteGlobOp,
    RemoteGrepOp,
    RemoteImageResult,
    RemoteJobOp,
    RemoteJobResult,
    RemoteLsOp,
    RemoteReadOp,
    RemoteTextResult,
    RemoteWriteOp,
    SurfaceMode,
    ToolMetadata,
    WriteMode,
)
from mindie_agent.mcp.schemas import (
    build_tool_metadata,
    build_tool_schemas,
    validate_strict_bool,
    validate_tool_args,
)

__all__ = (
    "AgyAdapter",
    "CanonicalAdapter",
    "ClaudeWbAdapter",
    "CodexAdapter",
    "KimiAdapter",
    "get_adapter",
    "translate_request",
    "translate_response",
)

_MAX_SAFE_JS_INT: int = (1 << 53) - 1
_MAX_WAIT_MS: int = 600_000
_MCP_TEXT_BYTES: int = 32 * 1024
_MAX_READ_CHARS: int = 500_000
_PINNED_REF_RE = re.compile(r"@([1-9]\d*)$")
_NODE_SEGMENT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_WINDOWS_RESERVED_NODE_NAMES: frozenset[str] = frozenset(
    (
        "con",
        "prn",
        "aux",
        "nul",
        "conin$",
        "conout$",
        "com1",
        "com2",
        "com3",
        "com4",
        "com5",
        "com6",
        "com7",
        "com8",
        "com9",
        "lpt1",
        "lpt2",
        "lpt3",
        "lpt4",
        "lpt5",
        "lpt6",
        "lpt7",
        "lpt8",
        "lpt9",
    )
)

_JOB_ID_KEY: Mapping[AdapterFamily, str] = MappingProxyType(
    {
        "canonical": "job_id",
        "claude_wb": "task_id",
        "kimi": "task_id",
        "agy": "TaskId",
        "codex": "session_id",
    }
)

_FAMILY_ALIASES: Mapping[str, AdapterFamily] = MappingProxyType(
    {
        "canonical": "canonical",
        "claude_wb": "claude_wb",
        "cc_wb": "claude_wb",
        "agy": "agy",
        "codex": "codex",
        "kimi": "kimi",
    }
)

_DEFAULT_DIALECT: Mapping[AdapterFamily, DialectVariant] = MappingProxyType(
    {
        "canonical": "canonical",
        "claude_wb": "cc",
        "agy": "agy",
        "codex": "codex",
        "kimi": "kimi",
    }
)

_AGY_TASK_ACTION_MAP: Mapping[str, JobAction] = MappingProxyType(
    {
        "list": "list",
        "status": "status",
        "output": "output",
        "wait": "wait",
        "send_input": "stdin",
        "kill": "stop",
    }
)

_CLAUDE_GREP_MODE_MAP: Mapping[str, GrepOutputMode] = MappingProxyType(
    {
        "files_with_matches": "files",
        "content": "content",
        "count": "count",
    }
)

_KIMI_GREP_MODE_MAP: Mapping[str, GrepOutputMode] = MappingProxyType(
    {
        "files_with_matches": "files",
        "content": "content",
        "count_matches": "count",
    }
)


# ---------------------------------------------------------------------------
# Pure Validation & Conversion Primitives
# ---------------------------------------------------------------------------


def _nonempty_str(val: Any, *, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AdapterInputError(
            f"Field {field!r} must be a non-empty string",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field,
                problem="empty_string",
                expected="non-empty string",
                suggestion=f"Provide a non-empty string for {field!r}.",
            ),
        )
    return val


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    return None


def _require_pos_int(val: Any, *, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise AdapterInputError(
            f"Field {field!r} must be a positive integer",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field,
                problem="non_positive_integer",
                expected="integer >= 1",
                suggestion=f"Provide an integer >= 1 for {field!r}.",
            ),
        )
    return val


def _require_nonneg_int(val: Any, *, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise AdapterInputError(
            f"Field {field!r} must be a non-negative integer",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field,
                problem="negative_integer",
                expected="integer >= 0",
                suggestion=f"Provide an integer >= 0 for {field!r}.",
            ),
        )
    return val


def _check_budget_ms(val: int, *, field: str, cap: int = _MAX_WAIT_MS) -> int:
    if val < 0:
        raise AdapterInputError(
            f"Field {field!r} must be >= 0",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=field,
                problem="negative_timeout",
                expected=f"0..{cap}",
                suggestion=f"Pass {field} between 0 and {cap} ms.",
            ),
        )
    if val > cap:
        raise AdapterInputError(
            f"Field {field!r}={val} exceeds maximum budget {cap} ms (outer 660s = 600s + 60s grace)",
            error_code="invalid_timeout_budget",
            input_repair=InputRepairHint(
                field=field,
                problem="timeout_budget_exceeded",
                expected=f"0..{cap}",
                suggestion=f"Keep {field} <= {cap} ms; use remote job wait/output for longer tasks.",
            ),
        )
    return val


def _clamp_head_limit(raw: Any, *, default: int, field: str = "head_limit") -> int:
    if raw is None:
        return default
    val = _require_nonneg_int(raw, field=field)
    return 1000 if val == 0 else min(val, 1000)


def _clamp_pos(raw: Any, *, default: int, cap: int, field: str) -> int:
    if raw is None:
        return default
    return min(_require_pos_int(raw, field=field), cap)


def _parse_edit_op(
    args: Mapping[str, Any],
    *,
    path: str,
    old_key: str,
    new_key: str,
    require_prior_read: bool | None,
    min_old_len: int = 0,
    start_line: int | None = None,
    end_line: int | None = None,
    expected_sha256: str | None = None,
) -> RemoteEditOp:
    has_single = (args.get(old_key) is not None) or (args.get(new_key) is not None)
    raw_edits = args.get("edits")
    has_multi = raw_edits is not None
    if has_single and has_multi:
        raise AdapterInputError(
            f"Cannot specify both {old_key}/{new_key} and edits[]",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="edits",
                problem="mutually_exclusive_edit_modes",
                expected=f"either {old_key}+{new_key} or edits[]",
                suggestion=f"Pass either ({old_key}, {new_key}) or edits[], never both.",
            ),
        )
    if not has_single and not has_multi:
        raise AdapterInputError(
            f"Must specify either ({old_key}, {new_key}) or non-empty edits[]",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=old_key,
                problem="missing_edit_spec",
                expected=f"{old_key}+{new_key} or edits[]",
                suggestion=f"Provide {old_key} and {new_key}, or an edits[] list.",
            ),
        )
    if start_line is not None:
        _require_pos_int(start_line, field="start_line")
    if end_line is not None:
        _require_pos_int(end_line, field="end_line")
    if start_line is not None and end_line is not None and end_line < start_line:
        raise AdapterInputError(
            "end_line must be >= start_line",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="end_line",
                problem="inverted_line_range",
                expected=f">={start_line}",
                suggestion="Ensure end_line >= start_line (1-based inclusive).",
            ),
        )
    if has_single:
        old_val = args.get(old_key)
        new_val = args.get(new_key)
        if not isinstance(old_val, str) or not isinstance(new_val, str):
            raise AdapterInputError(
                f"Both {old_key!r} and {new_key!r} are required for single-hunk edit",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=new_key if isinstance(old_val, str) else old_key,
                    problem="incomplete_single_edit",
                    expected="string",
                    suggestion=f"Provide both {old_key!r} and {new_key!r}.",
                ),
            )
        if len(old_val) < min_old_len:
            raise AdapterInputError(
                f"{old_key!r} must have length >= {min_old_len}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=old_key,
                    problem="too_short",
                    expected=f"string with length >= {min_old_len}",
                    suggestion=f"Provide a non-empty {old_key!r} of at least {min_old_len} character(s).",
                ),
            )
        if old_val == new_val:
            raise AdapterInputError(
                f"{old_key!r} and {new_key!r} must differ",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=new_key,
                    problem="noop_edit",
                    expected=f"string != {old_key}",
                    suggestion="Provide a replacement string different from the target text.",
                ),
            )
        return RemoteEditOp(
            path=path,
            target=_opt_str(args.get("target")),
            old_string=old_val,
            new_string=new_val,
            replace_all=validate_strict_bool(args.get("replace_all"), field="replace_all", default=False),
            start_line=start_line,
            end_line=end_line,
            normalize_crlf=True,
            require_prior_read=require_prior_read,
            expected_sha256=expected_sha256,
        )

    if not isinstance(raw_edits, list) or len(raw_edits) == 0:
        raise AdapterInputError(
            "edits[] must be a non-empty array",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="edits",
                problem="empty_edits",
                expected="non-empty list of {old_string, new_string}",
                suggestion="Provide at least one replacement item in edits[].",
            ),
        )
    if "replace_all" in args:
        raise AdapterInputError(
            "Set replace_all on individual edits when using edits[]",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="edits[i].replace_all",
                problem="misplaced_replace_all",
                expected="boolean on each edit",
                suggestion="Remove the top-level replace_all and set it on each applicable edit.",
            ),
        )
    specs: list[EditSpec] = []
    for idx, item in enumerate(raw_edits):
        o = item["old_string"]
        n = item["new_string"]
        if len(o) < min_old_len:
            raise AdapterInputError(
                f"edits[{idx}].old_string must have length >= {min_old_len}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=f"edits[{idx}].old_string",
                    problem="too_short",
                    expected=f"string with length >= {min_old_len}",
                    suggestion=f"Provide a non-empty old_string of at least {min_old_len} character(s).",
                ),
            )
        if o == n:
            raise AdapterInputError(
                f"edits[{idx}] old_string and new_string must differ",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=f"edits[{idx}].new_string",
                    problem="noop_edit",
                    expected="new_string != old_string",
                    suggestion="Provide a replacement string different from old_string.",
                ),
            )
        specs.append(
            EditSpec(
                old_string=o,
                new_string=n,
                replace_all=validate_strict_bool(item.get("replace_all"), field=f"edits[{idx}].replace_all", default=False),
            )
        )
    return RemoteEditOp(
        path=path,
        target=_opt_str(args.get("target")),
        edits=tuple(specs),
        start_line=start_line,
        end_line=end_line,
        normalize_crlf=True,
        require_prior_read=require_prior_read,
        expected_sha256=expected_sha256,
    )


def _validate_node_prefix(raw_prefix: Any) -> str | None:
    if raw_prefix is None:
        return None
    if not isinstance(raw_prefix, str):
        raise AdapterInputError(
            f"node_prefix must be a string, got {type(raw_prefix).__name__}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="node_prefix",
                problem="invalid_type",
                expected="relative slash-separated node path prefix (e.g. 'vllm-ascend')",
                suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                example="vllm-ascend",
            ),
        )
    raw = raw_prefix.strip()
    if raw.lower().startswith("mindie://"):
        raw = raw[9:]
        if raw.startswith("nodes/"):
            raw = raw[6:]
        if not raw.strip("/"):
            raise AdapterInputError(
                f"Invalid node_prefix {raw_prefix!r}: empty path after mindie:// scheme",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field="node_prefix",
                    problem="empty_mindie_uri",
                    expected="relative slash-separated node path prefix (e.g. 'vllm-ascend')",
                    suggestion="Pass a non-empty node path such as 'vllm-ascend' or 'mindie://vllm-ascend/oom'.",
                    example="vllm-ascend",
                ),
            )
    if "://" in raw:
        raise AdapterInputError(
            f"Invalid node_prefix {raw_prefix!r}: must not include a URI scheme",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="node_prefix",
                problem="uri_scheme_not_allowed",
                expected="relative slash-separated node path prefix without URI scheme",
                suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                example="vllm-ascend",
            ),
        )
    if "\\" in raw or "\x00" in raw:
        raise AdapterInputError(
            f"Invalid node_prefix {raw_prefix!r}: contains forbidden backslash or NUL",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="node_prefix",
                problem="forbidden_character",
                expected="normalized relative POSIX path prefix",
                suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                example="vllm-ascend",
            ),
        )
    stripped = raw.strip("/")
    if not stripped:
        return None
    if "//" in stripped:
        raise AdapterInputError(
            f"Invalid node_prefix {raw_prefix!r}: contains empty path segment '//'",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="node_prefix",
                problem="invalid_node_prefix",
                expected="normalized relative POSIX path prefix",
                suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                example="vllm-ascend",
            ),
        )
    parts = stripped.split("/")
    last_idx = len(parts) - 1
    for idx, seg in enumerate(parts):
        if seg in (".", ".."):
            raise AdapterInputError(
                f"Invalid node_prefix {raw_prefix!r}: contains path traversal segment {seg!r}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field="node_prefix",
                    problem="path_traversal",
                    expected="relative node path prefix without '.' or '..'",
                    suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                    example="vllm-ascend",
                ),
            )
        if seg == "_common":
            if idx != last_idx:
                raise AdapterInputError(
                    f"Invalid node_prefix {raw_prefix!r}: '_common' may only appear as the final segment",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="node_prefix",
                        problem="misplaced_common_segment",
                        expected="node path with '_common' only at leaf",
                        suggestion="Remove intermediate '_common' segments or pass a prefix like 'vllm-ascend'.",
                        example="vllm-ascend",
                    ),
                )
            continue
        if not _NODE_SEGMENT_RE.match(seg):
            raise AdapterInputError(
                f"Invalid node_prefix segment {seg!r} in {raw_prefix!r}: must match {_NODE_SEGMENT_RE.pattern!r}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field="node_prefix",
                    problem="invalid_segment",
                    expected="lowercase alphanumeric/hyphen segments separated by '/'",
                    suggestion="Pass a slash-separated node path prefix without URI scheme, e.g. 'vllm-ascend' or 'vllm-ascend/oom'.",
                    example="vllm-ascend",
                ),
            )
        stem = seg.rstrip(" .").split(".", 1)[0].lower()
        if stem in _WINDOWS_RESERVED_NODE_NAMES:
            raise AdapterInputError(
                f"Invalid node_prefix segment {seg!r}: collides with a Windows reserved device name",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field="node_prefix",
                    problem="reserved_segment_name",
                    expected="non-reserved lowercase node path segment",
                    suggestion="Pass a valid knowledge tree prefix such as 'vllm-ascend' or 'vllm-ascend/oom'.",
                    example="vllm-ascend",
                ),
            )
    return stripped


def _adapt_kb_query(args: Mapping[str, Any]) -> KbQueryOp:
    query = _nonempty_str(args.get("query"), field="query").strip()
    node_prefix = _validate_node_prefix(args.get("node_prefix"))
    cond = args.get("conditions")
    return KbQueryOp(
        query=query,
        conditions=dict(cond) if isinstance(cond, Mapping) else None,
        node_prefix=node_prefix,
        intent=args.get("intent", "apply"),
        mode=args.get("mode", "reuse"),
        navigation_only=validate_strict_bool(args.get("navigation_only"), field="navigation_only", default=True),
        known_refs=tuple(str(r) for r in (args.get("known_refs") or ())),
        token_budget=args.get("token_budget"),
    )


def _adapt_kb_explain(args: Mapping[str, Any]) -> KbExplainOp:
    raw_refs = args.get("refs")
    if not isinstance(raw_refs, list) or not raw_refs:
        raise AdapterInputError(
            "refs must be a non-empty array",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="refs",
                problem="empty_refs",
                expected="non-empty array of unit ref strings",
                suggestion="Pass at least one ref returned by kb_query in refs[].",
            ),
        )
    refs = tuple(_nonempty_str(r, field="refs").strip() for r in raw_refs)
    intent = args.get("intent", "apply")
    if intent == "reference":
        for ref in refs:
            if _PINNED_REF_RE.search(ref) is None:
                raise AdapterInputError(
                    f"Reference {ref!r} must include pinned @<positive_int> when intent='reference'",
                    error_code="revision_required_for_reference",
                    input_repair=InputRepairHint(
                        field="refs",
                        problem="missing_pinned_revision",
                        expected="<unit_ref>@<positive_int>",
                        suggestion="Pin each ref with @<revision> (e.g. unit_id@1) for intent='reference'.",
                    ),
                )
    cond = args.get("conditions")
    return KbExplainOp(
        refs=refs,
        conditions=dict(cond) if isinstance(cond, Mapping) else None,
        intent=intent,
        known_refs=tuple(str(r) for r in (args.get("known_refs") or ())),
        token_budget=args.get("token_budget"),
    )


def _adapt_remote_admin(args: Mapping[str, Any]) -> RemoteAdminOp:
    action = args["action"]
    remote_path = _opt_str(args.get("remote_path"))
    local_path = _opt_str(args.get("local_path"))
    if action in ("artifact_pull", "artifact_push") and (not remote_path or not local_path):
        raise AdapterInputError(
            f"remote_admin action={action!r} requires both remote_path and local_path",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="remote_path" if not remote_path else "local_path",
                problem="missing_artifact_path",
                expected="non-empty path",
                suggestion=f"Provide both remote_path and local_path for {action}.",
            ),
        )
    return RemoteAdminOp(
        action=action,
        target=_opt_str(args.get("target")),
        remote_path=remote_path,
        local_path=local_path,
        overwrite=validate_strict_bool(args.get("overwrite"), field="overwrite", default=False),
    )


def _adapt_canonical_read(
    args: Mapping[str, Any], *, path_key: str = "path", default_max_chars: int | None = None
) -> RemoteReadOp:
    path = _nonempty_str(args.get(path_key), field=path_key)
    raw_offset = args.get("offset", 1)
    offset = 1 if raw_offset == 0 else int(raw_offset)
    limit = _clamp_pos(args.get("limit"), default=200, cap=2000, field="limit")
    raw_mc = args.get("max_chars")
    max_chars = min(_require_pos_int(raw_mc, field="max_chars"), _MAX_READ_CHARS) if raw_mc is not None else default_max_chars
    byte_offset = args.get("byte_offset")
    if byte_offset is not None:
        _require_nonneg_int(byte_offset, field="byte_offset")
    return RemoteReadOp(
        path=path,
        target=_opt_str(args.get("target")),
        offset=offset,
        limit=limit,
        max_chars=max_chars,
        byte_offset=byte_offset,
    )


def _adapt_canonical_ls(args: Mapping[str, Any], *, path_key: str = "path") -> RemoteLsOp:
    return RemoteLsOp(
        target=_opt_str(args.get("target")),
        path=_opt_str(args.get(path_key)),
        all=validate_strict_bool(args.get("all"), field="all", default=False),
        max_depth=_require_pos_int(args.get("max_depth", 1), field="max_depth"),
        limit=_clamp_pos(args.get("limit"), default=200, cap=1000, field="limit"),
        ignore_globs=tuple(str(g) for g in (args.get("ignore_globs") or ())),
    )


def _adapt_canonical_glob(
    args: Mapping[str, Any], *, default_respect_gitignore: bool = True
) -> RemoteGlobOp:
    max_depth = args.get("max_depth")
    if max_depth is not None:
        _require_nonneg_int(max_depth, field="max_depth")
    return RemoteGlobOp(
        pattern=_nonempty_str(args.get("pattern"), field="pattern"),
        target=_opt_str(args.get("target")),
        path=_opt_str(args.get("path")),
        limit=_clamp_pos(args.get("limit"), default=100, cap=1000, field="limit"),
        offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
        respect_gitignore=validate_strict_bool(
            args.get("respect_gitignore"), field="respect_gitignore", default=default_respect_gitignore
        ),
        excludes=tuple(str(x) for x in (args.get("excludes") or ())),
        max_depth=max_depth,
    )


def _adapt_canonical_grep(args: Mapping[str, Any]) -> RemoteGrepOp:
    return RemoteGrepOp(
        pattern=_nonempty_str(args.get("pattern"), field="pattern"),
        target=_opt_str(args.get("target")),
        path=_opt_str(args.get("path")),
        glob=_opt_str(args.get("glob")),
        output_mode=args.get("output_mode", "content"),
        case_insensitive=validate_strict_bool(args.get("case_insensitive"), field="case_insensitive", default=False),
        fixed_strings=validate_strict_bool(args.get("fixed_strings"), field="fixed_strings", default=False),
        context_lines=_require_nonneg_int(args.get("context_lines", 0), field="context_lines"),
        limit=_clamp_pos(args.get("limit"), default=200, cap=1000, field="limit"),
        offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
    )


def _require_job_fields(
    action: JobAction,
    job_id: str | None,
    chars: str | None,
    *,
    id_field: str,
    chars_field: str,
    eof: bool,
) -> None:
    if action != "list" and not job_id:
        raise AdapterInputError(
            f"{id_field!r} is required for action={action!r}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=id_field,
                problem="missing_job_id",
                expected="non-empty job id",
                suggestion=f"Provide {id_field!r} for action={action!r}.",
            ),
        )
    if action == "stdin" and not (chars or eof):
        raise AdapterInputError(
            f"{chars_field!r} or eof is required for stdin action",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=chars_field,
                problem="missing_stdin_chars",
                expected="non-empty string",
                suggestion=f"Provide {chars_field!r} or set eof=true when sending stdin.",
            ),
        )


def _job_controls(args: Mapping[str, Any]) -> dict[str, Any]:
    cursor = args.get("cursor")
    stderr_cursor = args.get("stderr_cursor")
    tail_lines = args.get("tail_lines")
    grace_ms = args.get("grace_ms")
    return {
        "cursor": None if cursor is None else _require_nonneg_int(cursor, field="cursor"),
        "stderr_cursor": None if stderr_cursor is None else _require_nonneg_int(stderr_cursor, field="stderr_cursor"),
        "eof": validate_strict_bool(args.get("eof"), field="eof", default=False),
        "confirm": validate_strict_bool(args.get("confirm"), field="confirm", default=False),
        "tail_lines": None if tail_lines is None else _require_nonneg_int(tail_lines, field="tail_lines"),
        "grace_ms": None if grace_ms is None else _check_budget_ms(grace_ms, field="grace_ms"),
    }


# ---------------------------------------------------------------------------
# Base Stateless Adapter & Shared adapt_out / adapt_error
# ---------------------------------------------------------------------------


_NATIVE_ESCAPE_HINTS: Mapping[str, str] = MappingProxyType(
    {
        "kb_query": "Use shell/logs/npu-smi.",
        "kb_explain": "Use shell/logs/npu-smi.",
        "read": "ssh <target> 'sed -n \"<offset>,<end>p\" <path>'",
        "glob": "ssh <target> 'find <path>'",
        "grep": "ssh <target> 'rg -n <pattern> <path>'",
        "ls": "ssh <target> 'ls <path>'",
        "write": "scp <local> <target>:<path> or ssh <target> 'cat > <path>.tmp && mv <path>.tmp <path>'",
        "edit": "ssh <target> 'git -C <dir> diff' or apply edit via native ssh + python3",
        "apply_patch": "ssh <target> 'git -C <dir> apply --check' via native ssh",
        "bash": "ssh <target> '<cmd>'",
        "job": "ssh <target> 'ps -ef' or run command directly via native ssh",
        "admin": "ssh <target> 'npu-smi info && docker ps'",
        "workflow": "Run `mindie workflow <subcommand>` directly via CLI.",
    }
)

_RECONCILE_COMMANDS: Mapping[str, str] = MappingProxyType(
    {
        "write": "ssh <target> 'ls -la <path> && sha256sum <path>'",
        "edit": "ssh <target> 'git -C <dir> status -s && sha256sum <path>'",
        "apply_patch": "ssh <target> 'git -C <dir> status -s && git -C <dir> diff --stat'",
        "admin": "ssh <target> 'ls -la <remote_path> && sha256sum <remote_path>'",
        "workflow": "mindie workflow inspect <campaign_id> && mindie workflow reconcile <campaign_id> --unit <id> --resolved <state> --evidence '...'",
    }
)


def _receipt_fields(result: KernelResult) -> dict[str, Any]:
    if result.receipt_unconfirmed or result.receipt_warning is not None:
        return {"receipt_unconfirmed": True, "receipt_warning": result.receipt_warning}
    return {}


def _degraded_fields(result: KernelResult) -> dict[str, Any]:
    if not getattr(result, "degraded", False):
        return {}
    reasons = getattr(result, "degraded_reasons", ())
    return {
        "degraded": True,
        "degraded_reasons": [
            {
                "code": r.code,
                "component": r.component,
                "fallback_used": r.fallback_used,
                "original_error": r.original_error,
                "impact": r.impact,
                "stage": r.stage,
            }
            for r in reasons
        ],
    }


_EFFECT_READONLY_ACTIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "job": frozenset({"list", "status", "output", "wait"}),
        "admin": frozenset({"probe", "auth_status", "artifact_manifest", "artifact_pull"}),
        "workflow": frozenset({"list", "status", "inspect"}),
    }
)


def _is_effective_readonly(
    meta: ToolMetadata | None,
    *,
    op: KernelOp | None,
    args: Mapping[str, Any] | None,
) -> bool:
    if meta is None:
        return False
    if meta.read_only:
        return True
    ro_actions = _EFFECT_READONLY_ACTIONS.get(meta.canonical_op)
    if not ro_actions:
        return False
    if isinstance(op, (RemoteJobOp, RemoteAdminOp)):
        return op.action in ro_actions
    if isinstance(args, Mapping):
        raw_act = args.get(meta.action_param)
        if isinstance(raw_act, str) and raw_act.strip().lower() in ro_actions:
            return True
        if raw_act is None and meta.implicit_read_when_chars_empty:
            return not (args.get("chars") or args.get("eof"))
    return False


def _json_text_size(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _text_prefix(text: str, budget: int) -> str:
    """Clip text at a character boundary within its serialized JSON byte budget."""
    prefix = text[:budget]
    if _json_text_size(prefix) <= budget:
        return prefix
    lo, hi = 0, len(prefix)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _json_text_size(prefix[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return prefix[:lo]


def _background_next_step(dialect: DialectVariant) -> str:
    """Return host-aware auto-wakeup guidance for remote background MCP jobs."""
    if dialect in ("zcode", "cc", "wb", "kimi", "opencode"):
        return (
            "NO AUTO-WAKEUP: MCP background jobs will NOT wake an ended turn. "
            "Run wait_command via your local Bash tool with run_in_background=true for automatic wakeup, "
            "or run long commands via 'mindie-agent remote bash'/'lease run'/'lease compile' inside local Bash(run_in_background=true)."
        )
    if dialect == "agy":
        return (
            "NO AUTO-WAKEUP: MCP background jobs will NOT wake an ended turn. "
            "Run wait_command via local run_command(WaitMsBeforeAsync=500) for automatic wakeup, "
            "or block with remote_manage_task(Action='wait')."
        )
    return (
        "NO AUTO-WAKEUP: do NOT end your turn waiting for this job. "
        "Block until completion via action='wait' (or run wait_command synchronously via local shell)."
    )


def _bound_stream_preview(body: dict[str, Any]) -> tuple[str, str] | None:
    stdout, stderr = body.get("stdout", ""), body.get("stderr", "")
    budget = _MCP_TEXT_BYTES - 1024
    if len(stdout) + len(stderr) <= budget and _json_text_size(stdout) + _json_text_size(stderr) <= budget:
        return None
    err_preview = _text_prefix(stderr, budget // 2)
    out_preview = _text_prefix(stdout, budget - _json_text_size(err_preview))
    body["stdout"] = out_preview
    body["stderr"] = _text_prefix(stderr, budget - _json_text_size(out_preview))
    body["truncated"] = True
    return stdout, stderr


def _bound_read_preview(op: RemoteReadOp, body: dict[str, Any]) -> None:
    content = body.get("content")
    if content is None:
        return
    budget = max(_MCP_TEXT_BYTES, op.max_chars or 0) - 1024
    preview = _text_prefix(content, budget)
    if preview != content:
        body["content"] = preview
        body["truncated"] = True
    if not preview or not body.get("truncated"):
        return

    start_byte = op.byte_offset
    if start_byte is None and body.get("start_line", op.offset) == 1:
        start_byte = 0
    if start_byte is not None and "\ufffd" not in preview:
        encoding = body.get("encoding", "utf-8")
        if start_byte and encoding == "utf-8-sig":
            encoding = "utf-8"
        body["next_byte_offset"] = start_byte + len(preview.encode(encoding))
        body["continuation_hint"] = "Pass next_byte_offset as byte_offset to continue."
    else:
        body["next_offset"] = body.get("start_line", op.offset) + len(preview.splitlines()) - (
            0 if preview.endswith("\n") else 1
        )
        body["continuation_hint"] = "Use next_offset to resume by line. Increase max_chars for a partial line."


_KB_COMPACT_MAX_BYTES: int = 450


def _json_len(obj: Mapping[str, Any]) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _compact_kb_body(op: KernelOp, result: KbResult) -> dict[str, Any]:
    payload = result.payload
    tail = {"effect_state": str(result.effect_state), **_receipt_fields(result), **_degraded_fields(result)}
    if isinstance(op, KbQueryOp) and op.navigation_only and op.token_budget is None:
        # Exploration can return only promoted foundations. Reference-only
        # matches must stay explicitly separate from applicable direct hits.
        raw_cards: list[tuple[str, Mapping[str, Any]]] = []
        for group in ("cards", "reference_cards", "foundation_cards"):
            entries = payload.get(group)
            if isinstance(entries, list):
                raw_cards.extend((group, item) for item in entries if isinstance(item, Mapping))
        hits_val = payload.get("known_ref_hits")
        raw_hits: list[Any] = hits_val if isinstance(hits_val, list) else []
        total_cards = len(raw_cards) + int(payload.get("omitted_count") or 0)
        body: dict[str, Any] = {"op_id": result.op_id}
        if "schema" in payload:
            body["schema"] = payload["schema"]
        body["cards"] = []
        kept_count = 0
        for group, item in raw_cards:
            card = {"ref": str(item.get("ref") or ""), "unit_id": str(item.get("unit_id") or "")}
            title = str(item.get("title") or "")
            options = [{**card, "title": title}, card] if title else [card]
            if not kept_count:
                options.append({"ref": card["ref"]})
            for option in options:
                kept = [*body.get(group, ()), option]
                probe = {**body, group: kept, **tail}
                more = total_cards - kept_count - 1
                if more > 0 or result.truncated:
                    probe["truncated"] = True
                    if more > 0:
                        probe["more"] = more
                if _json_len(probe) <= _KB_COMPACT_MAX_BYTES:
                    body[group] = kept
                    kept_count += 1
                    break
            else:
                break
        more_cards = max(0, total_cards - kept_count)
        if more_cards > 0 or result.truncated:
            body["truncated"] = True
            if more_cards > 0:
                body["more"] = more_cards
        if not kept_count and raw_hits:
            kept_hits: list[str] = []
            for hit in raw_hits:
                hit_s = str(hit)
                probe_h = {**body, "known_ref_hits": [*kept_hits, hit_s], **tail}
                if len(raw_hits) > len(kept_hits) + 1:
                    probe_h["truncated"] = True
                    probe_h["more_hits"] = len(raw_hits) - len(kept_hits) - 1
                if _json_len(probe_h) <= _KB_COMPACT_MAX_BYTES or not kept_hits:
                    kept_hits.append(hit_s)
                else:
                    break
            body["known_ref_hits"] = kept_hits
            if len(raw_hits) > len(kept_hits):
                body["truncated"] = True
                body["more_hits"] = len(raw_hits) - len(kept_hits)
        return body
    if (
        isinstance(op, KbExplainOp)
        and op.token_budget is None
        and not payload.get("units")
        and isinstance(payload.get("unresolved"), list)
        and payload.get("unresolved")
    ):
        raw_unres = payload["unresolved"]
        kept_unres: list[dict[str, Any]] = []
        base: dict[str, Any] = {"op_id": result.op_id}
        if "schema" in payload:
            base["schema"] = payload["schema"]
        base["ready_to_apply"] = False
        base["units"] = []
        base["unresolved"] = []
        for item in raw_unres:
            if not isinstance(item, Mapping):
                continue
            entry: dict[str, Any] = {
                "ref": str(item.get("ref") or ""),
                "error_code": str(item.get("error_code") or "not_found"),
            }
            sugs_val = item.get("suggestions")
            sugs: list[Any] = sugs_val if isinstance(sugs_val, list) else []
            kept_sugs: list[str] = []
            for s in sugs:
                cand_entry = {**entry, "suggestions": [*kept_sugs, str(s)]}
                if _json_len({**base, "unresolved": [*kept_unres, cand_entry], **tail}) <= _KB_COMPACT_MAX_BYTES:
                    kept_sugs.append(str(s))
                else:
                    break
            if kept_sugs:
                entry["suggestions"] = kept_sugs
            if _json_len({**base, "unresolved": [*kept_unres, entry], **tail}) <= _KB_COMPACT_MAX_BYTES or not kept_unres:
                kept_unres.append(entry)
            else:
                break
        base["unresolved"] = kept_unres
        if len(raw_unres) > len(kept_unres):
            base["truncated"] = True
        return base
    body = {"op_id": result.op_id, **payload}
    if result.truncated:
        body["truncated"] = True
    return body


class _BaseAdapter:
    """Shared stateless HarnessAdapter mechanics (0 I/O, 0 mutable state)."""

    __slots__ = ("_dialect", "_family", "_meta_cache", "_schema_cache")

    def __init__(self, family: AdapterFamily, dialect: DialectVariant) -> None:
        self._family: AdapterFamily = family
        self._dialect: DialectVariant = dialect
        # Precompute immutable schemas/metadata for all canonical (surface, expose_admin) combos.
        schemas: dict[tuple[SurfaceMode, bool], tuple[dict[str, Any], ...]] = {}
        metas: dict[tuple[SurfaceMode, bool], Mapping[str, ToolMetadata]] = {}
        all_surfaces: tuple[SurfaceMode, ...] = (
            "all",
            "remote",
            "kb",
            "workflow",
            "all,workflow",
            "remote,workflow",
            "kb,workflow",
        )
        for surf in all_surfaces:
            for adm in (False, True):
                schemas[(surf, adm)] = build_tool_schemas(family, dialect, surface=surf, expose_admin=adm)
                metas[(surf, adm)] = build_tool_metadata(family, dialect, surface=surf, expose_admin=adm)
        self._schema_cache: Mapping[tuple[SurfaceMode, bool], tuple[dict[str, Any], ...]] = MappingProxyType(schemas)
        self._meta_cache: Mapping[tuple[SurfaceMode, bool], Mapping[str, ToolMetadata]] = MappingProxyType(metas)

    @property
    def family(self) -> AdapterFamily:
        return self._family

    @property
    def dialect(self) -> DialectVariant:
        return self._dialect

    def list_tools(
        self, *, surface: SurfaceMode = "all", expose_admin: bool = False
    ) -> tuple[dict[str, Any], ...]:
        cached = self._schema_cache.get((surface, bool(expose_admin)))
        if cached is not None:
            return cached
        return build_tool_schemas(self._family, self._dialect, surface=surface, expose_admin=bool(expose_admin))

    def tool_metadata(
        self, *, surface: SurfaceMode = "all", expose_admin: bool = False
    ) -> Mapping[str, ToolMetadata]:
        cached = self._meta_cache.get((surface, bool(expose_admin)))
        if cached is not None:
            return cached
        return build_tool_metadata(self._family, self._dialect, surface=surface, expose_admin=bool(expose_admin))

    def _validate_and_lookup(self, tool_name: str, args: Mapping[str, Any]) -> str:
        all_tools = self._schema_cache[("all", True)]
        all_meta = self._meta_cache[("all", True)]
        meta = all_meta.get(tool_name)
        if meta is None:
            raise AdapterInputError(
                f"Unknown tool {tool_name!r} for adapter family {self._family!r}",
                error_code="unknown_tool",
                input_repair=InputRepairHint(
                    field="name",
                    problem="unknown_tool",
                    expected="|".join(sorted(all_meta)),
                    suggestion="Call tools/list to inspect available tool names for this host.",
                ),
            )
        schema = next(t["inputSchema"] for t in all_tools if t["name"] == tool_name)
        validate_tool_args(args, schema, canonical_op=meta.canonical_op, family=self._family)
        return meta.canonical_op

    def adapt_in(self, tool_name: str, args: Mapping[str, Any]) -> KernelOp:
        canonical_op = self._validate_and_lookup(tool_name, args)
        clean = {k: v for k, v in args.items() if v is not None}
        if canonical_op == "kb_query":
            return _adapt_kb_query(clean)
        if canonical_op == "kb_explain":
            return _adapt_kb_explain(clean)
        if canonical_op == "admin":
            return _adapt_remote_admin(clean)
        return self._adapt_remote(canonical_op, clean)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        raise AdapterInputError(f"Unsupported op {canonical_op!r}", error_code="unknown_tool")

    def _job_call(self, action: str, job_id: str | None = None) -> str:
        meta = self._meta_cache[("all", False)]
        job = next(tool for tool in meta.values() if tool.canonical_op == "job")
        job_arg = f", {_JOB_ID_KEY[self._family]}={job_id!r}" if job_id is not None else ""
        return f"{job.name}({job.action_param}={action!r}{job_arg})"

    def _bound_job_preview(self, op: RemoteJobOp, body: dict[str, Any]) -> None:
        streams = _bound_stream_preview(body)
        if streams is None:
            if body.get("truncated") and body.get("eof") is False:
                call = self._job_call("output", op.job_id)
                body.setdefault("continuation_hint", f"Pass cursor and stderr_cursor to {call} to continue.")
            return
        body["eof"] = False
        call = self._job_call("output", op.job_id)
        if (op.cursor is None and op.stderr_cursor is None) or op.filter:
            body["continuation_hint"] = f"Use {call} with cursor=0 and stderr_cursor=0 to page through the logs."
            return
        for field, key, text in zip(("stdout", "stderr"), ("cursor", "stderr_cursor"), streams, strict=True):
            omitted = text[len(body[field]):]
            end = body.get(key)
            if end is not None and omitted and "\ufffd" not in text:
                body[key] = end - len(omitted.encode("utf-8"))
        body["continuation_hint"] = f"Pass cursor and stderr_cursor to {call} to continue."

    def adapt_out(self, op: KernelOp, result: KernelResult) -> dict[str, Any]:
        if isinstance(result, RemoteImageResult):
            meta: dict[str, Any] = {
                "op_id": result.op_id,
                **result.metadata,
                "effect_state": str(result.effect_state),
            }
            meta.update(_receipt_fields(result))
            meta.update(_degraded_fields(result))
            return {
                "content": [
                    {"type": "image", "data": result.data_base64, "mimeType": result.mime_type},
                    {"type": "text", "text": json.dumps(meta, ensure_ascii=False, separators=(",", ":"))},
                ],
                "isError": False,
            }

        jid_key = _JOB_ID_KEY[self._family]
        if isinstance(result, RemoteExecResult):
            body: dict[str, Any] = dict(result.payload)
            body["op_id"] = result.op_id
            body["status"] = result.status
            body["exit_code"] = result.exit_code
            body["stdout"] = result.stdout
            body["stderr"] = result.stderr
            body["truncated"] = result.truncated
            if result.job_id is not None:
                if jid_key != "job_id":
                    body.pop("job_id", None)
                body[jid_key] = result.job_id
            if body.get("host_wakeup") is False or body.get("mode") == "background":
                body["automatic_notification"] = False
                body["host_wakeup"] = False
                body["next_step"] = _background_next_step(self._dialect)
            if _bound_stream_preview(body) is not None:
                body["continuation_hint"] = "For full output, redirect stdout and stderr to remote files during execution."
        elif isinstance(result, RemoteJobResult):
            body = {"op_id": result.op_id, "action": result.action, **result.payload}
            raw_jid = body.get("job_id")
            if raw_jid is not None:
                if jid_key != "job_id":
                    body.pop("job_id", None)
                body[jid_key] = str(raw_jid)
            if body.get("host_wakeup") is False:
                body["automatic_notification"] = False
                body["next_step"] = _background_next_step(self._dialect)
            if jid_key != "job_id" and isinstance(body.get("jobs"), list):
                body["jobs"] = [
                    ({**{k: v for k, v in item.items() if k != "job_id"}, jid_key: str(item["job_id"])} if isinstance(item, Mapping) and "job_id" in item else item)
                    for item in body["jobs"]
                ]
            if isinstance(op, RemoteJobOp) and op.action in ("output", "wait"):
                self._bound_job_preview(op, body)
        elif isinstance(result, KbResult):
            body = _compact_kb_body(op, result)
        elif isinstance(result, RemoteTextResult):
            body = {"op_id": result.op_id, **result.payload}
            if self._family == "canonical" and isinstance(op, RemoteReadOp):
                _bound_read_preview(op, body)
        else:
            body = {"op_id": result.op_id, "action": result.action, **result.payload}
        body["effect_state"] = str(result.effect_state)
        body.update(_receipt_fields(result))
        body.update(_degraded_fields(result))

        return {
            "content": [{"type": "text", "text": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}],
            "isError": False,
        }

    def adapt_error(
        self,
        tool_name: str,
        err: BaseException,
        *,
        op: KernelOp | None = None,
        op_id: str | None = None,
        args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta = self._meta_cache[("all,workflow", True)].get(tool_name)
        is_read_only = _is_effective_readonly(meta, op=op, args=args)
        canon_op = meta.canonical_op if meta is not None else "bash"
        raw_msg = str(err) or type(err).__name__
        hint: InputRepairHint | None = None
        retryable = False
        effect_state = EffectState.FAILED

        if isinstance(err, AdapterInputError):
            payload: dict[str, Any] = {
                "error_code": err.error_code,
                "message": str(getattr(err, "message", None) or raw_msg),
                "submission_state": str(err.submission_state),
                "outcome": str(OutcomeState.FAILED),
                "reportable": False,
            }
            effect_state = EffectState.NOT_APPLIED
            hint = err.input_repair
        elif isinstance(err, KernelExecutionError):
            eff_unknown = not is_read_only and (
                err.outcome is OutcomeState.UNKNOWN
                or err.submission_state is SubmissionState.UNCERTAIN
                or err.effect_state is EffectState.UNKNOWN
            )
            eff_outcome = OutcomeState.UNKNOWN if eff_unknown else (OutcomeState.FAILED if is_read_only and err.outcome is OutcomeState.UNKNOWN else err.outcome)
            eff_sub = SubmissionState.NOT_SENT if is_read_only and err.submission_state is SubmissionState.UNCERTAIN else err.submission_state
            payload = {
                "error_code": err.error_code,
                "message": str(getattr(err, "message", None) or raw_msg),
                "submission_state": str(eff_sub),
                "outcome": str(eff_outcome),
                "reportable": bool(err.reportable),
            }
            if err.details:
                payload["details"] = dict(err.details)
            if isinstance(err.effect_state, EffectState):
                effect_state = (
                    EffectState.FAILED
                    if (is_read_only and err.effect_state is EffectState.UNKNOWN)
                    else err.effect_state
                )
            else:
                effect_state = (
                    EffectState.UNKNOWN
                    if eff_unknown
                    else (EffectState.NOT_APPLIED if eff_sub is SubmissionState.NOT_SENT else EffectState.FAILED)
                )
            retryable = (not eff_unknown) and err.error_code in ("mcp_pool_saturated", "timeout", "lock_contention")
            hint = err.input_repair
        elif isinstance(err, MindieCoreError):
            base = build_error_result(err, op_id=op_id or "")
            effect_state = err.effect_state or (base.effect_state if base.outcome is OutcomeState.UNKNOWN else EffectState.NOT_APPLIED)
            if is_read_only and effect_state is EffectState.UNKNOWN:
                effect_state = EffectState.FAILED
            retryable = bool(base.retryable)
            payload = {
                "error_code": base.error_code,
                "message": base.message or raw_msg,
                "submission_state": str(SubmissionState.UNCERTAIN if effect_state is EffectState.UNKNOWN else SubmissionState.NOT_SENT),
                "outcome": str(OutcomeState.UNKNOWN if effect_state is EffectState.UNKNOWN else OutcomeState.FAILED),
                "reportable": base.reportable,
            }
            if base.remediation and base.remediation.strip():
                payload["remediation"] = base.remediation.strip()
            payload["original_error"] = raw_msg
            hint = base.input_repair[0] if base.input_repair else None
        elif isinstance(err, ValueError) and is_read_only:
            payload = {
                "error_code": "invalid_argument",
                "message": raw_msg,
                "submission_state": str(SubmissionState.NOT_SENT),
                "outcome": str(OutcomeState.FAILED),
                "reportable": False,
            }
            effect_state = EffectState.NOT_APPLIED
        elif isinstance(err, TimeoutError):
            effect_state = EffectState.FAILED if is_read_only else EffectState.UNKNOWN
            retryable = is_read_only
            payload = {
                "error_code": "timeout",
                "message": str(err) or "Operation timed out",
                "submission_state": str(
                    SubmissionState.NOT_SENT if is_read_only else SubmissionState.UNCERTAIN
                ),
                "outcome": str(OutcomeState.FAILED if is_read_only else OutcomeState.UNKNOWN),
                "reportable": False,
            }
        else:
            effect_state = EffectState.FAILED if is_read_only else EffectState.UNKNOWN
            payload = {
                "error_code": "internal_error",
                "message": raw_msg,
                "submission_state": str(
                    SubmissionState.NOT_SENT if is_read_only else SubmissionState.UNCERTAIN
                ),
                "outcome": str(OutcomeState.FAILED if is_read_only else OutcomeState.UNKNOWN),
                "reportable": True,
            }

        if op_id:
            payload["op_id"] = op_id
        payload["effect_state"] = str(effect_state)
        if effect_state is not EffectState.NOT_APPLIED or raw_msg != payload["message"]:
            payload["original_error"] = raw_msg
        payload["retryable"] = bool(retryable and effect_state is not EffectState.UNKNOWN)
        escape = getattr(err, "native_escape_hint", None) or _NATIVE_ESCAPE_HINTS.get(
            canon_op, "Continue directly via native shell/ssh."
        )
        if payload["error_code"] in {"no_default_target", "target_port_required"}:
            escape = "Never guess a target."
        payload["native_escape_hint"] = str(escape)
        if effect_state is EffectState.UNKNOWN:
            reconcile = _RECONCILE_COMMANDS.get(canon_op, "Inspect remote target state via native ssh before retrying.")
            if canon_op == "bash":
                reconcile = f"Call {self._job_call('list')} or inspect the command via native SSH."
            elif canon_op == "job":
                reconcile = f"Call {self._job_call('status', '<job_id>')} or inspect the process via native SSH."
            payload["reconcile_command"] = str(
                getattr(err, "reconcile_command", None) or reconcile
            )

        if hint is not None:
            repair: dict[str, Any] = {
                "field": hint.field,
                "problem": hint.problem,
                "suggestion": hint.suggestion,
                "hint": hint.suggestion,
            }
            if hint.expected:
                repair["expected"] = hint.expected
            if hint.example is not None:
                repair["example"] = hint.example
            payload["input_repair"] = repair
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
            "isError": True,
        }


# ---------------------------------------------------------------------------
# 5 Concrete Pure Adapter Families
# ---------------------------------------------------------------------------


class CanonicalAdapter(_BaseAdapter):
    """Family 5: canonical (DSH / OMP / OpenCode / unknown fallback)."""

    def __init__(self, dialect: DialectVariant = "canonical") -> None:
        super().__init__("canonical", dialect)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        if canonical_op == "read":
            return _adapt_canonical_read(args, default_max_chars=_MCP_TEXT_BYTES)
        if canonical_op == "write":
            mode: WriteMode = args.get("mode", "overwrite")
            return RemoteWriteOp(
                path=_nonempty_str(args.get("path"), field="path"),
                content=args["content"],
                target=_opt_str(args.get("target")),
                mode=mode,
                create_dirs=validate_strict_bool(args.get("create_dirs"), field="create_dirs", default=True),
                require_prior_read=(
                    validate_strict_bool(args["require_prior_read"], field="require_prior_read")
                    if "require_prior_read" in args and args["require_prior_read"] is not None
                    else None
                ),
                expected_sha256=_opt_str(args.get("expected_sha256")),
            )
        if canonical_op == "edit":
            return _parse_edit_op(
                args,
                path=_nonempty_str(args.get("path"), field="path"),
                old_key="old_string",
                new_key="new_string",
                require_prior_read=(
                    validate_strict_bool(args["require_prior_read"], field="require_prior_read")
                    if "require_prior_read" in args and args["require_prior_read"] is not None
                    else None
                ),
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
                expected_sha256=_opt_str(args.get("expected_sha256")),
            )
        if canonical_op == "apply_patch":
            return RemoteApplyPatchOp(
                patch=_nonempty_str(args.get("patch"), field="patch"),
                target=_opt_str(args.get("target")),
            )
        if canonical_op == "glob":
            return _adapt_canonical_glob(args, default_respect_gitignore=True)
        if canonical_op == "grep":
            return _adapt_canonical_grep(args)
        if canonical_op == "ls":
            return _adapt_canonical_ls(args)
        if canonical_op == "bash":
            yield_ms = _check_budget_ms(int(args.get("yield_ms", 30_000)), field="yield_ms")
            raw_to = args.get("timeout_ms")
            timeout_ms = _require_pos_int(raw_to, field="timeout_ms") if raw_to is not None else None
            if self._dialect == "opencode" and args.get("timeout") is not None:
                oc_ms = _require_pos_int(args["timeout"], field="timeout")
                if timeout_ms is not None and timeout_ms != oc_ms:
                    raise AdapterInputError(
                        "Conflicting timeout and timeout_ms",
                        error_code="invalid_argument",
                        input_repair=InputRepairHint(
                            field="timeout",
                            problem="conflicting_timeout_fields",
                            expected="timeout_ms",
                            suggestion="Pass either timeout or timeout_ms (ms).",
                        ),
                    )
                timeout_ms = oc_ms
            return RemoteBashOp(
                command=_nonempty_str(args.get("command"), field="command"),
                target=_opt_str(args.get("target")),
                cwd=_opt_str(args.get("cwd")),
                yield_ms=yield_ms,
                timeout_ms=timeout_ms,
                interactive=validate_strict_bool(args.get("interactive"), field="interactive", default=False),
                tty=validate_strict_bool(args.get("tty"), field="tty", default=False),
                confirm=validate_strict_bool(args.get("confirm"), field="confirm", default=False),
                description=_opt_str(args.get("description")),
            )
        action: JobAction = args["action"]
        job_id = _opt_str(args.get("job_id"))
        chars = args.get("chars")
        controls = _job_controls(args)
        _require_job_fields(action, job_id, chars, id_field="job_id", chars_field="chars", eof=controls["eof"])
        default_wait = _MAX_WAIT_MS if action == "wait" else 0
        wait_ms = _check_budget_ms(int(args.get("wait_ms", default_wait)), field="wait_ms")
        return RemoteJobOp(
            action=action,
            target=_opt_str(args.get("target")),
            job_id=job_id,
            wait_ms=wait_ms,
            chars=chars,
            **controls,
            filter=_opt_str(args.get("filter")),
            full=validate_strict_bool(args.get("full"), field="full", default=False),
            active_only=validate_strict_bool(args.get("active_only"), field="active_only", default=True),
        )


class ClaudeWbAdapter(_BaseAdapter):
    """Family 1: claude_wb (Claude Code & WorkBuddy)."""

    def __init__(self, dialect: DialectVariant = "cc") -> None:
        super().__init__("claude_wb", dialect)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        if canonical_op == "read":
            return _adapt_canonical_read(args, path_key="file_path", default_max_chars=262_144)
        if canonical_op == "write":
            mode: WriteMode = args.get("mode", "overwrite")
            return RemoteWriteOp(
                path=_nonempty_str(args.get("file_path"), field="file_path"),
                content=args["content"],
                target=_opt_str(args.get("target")),
                mode=mode,
                create_dirs=validate_strict_bool(args.get("create_dirs"), field="create_dirs", default=True),
                require_prior_read=(mode != "create_only"),
            )
        if canonical_op == "edit":
            return _parse_edit_op(
                args,
                path=_nonempty_str(args.get("file_path"), field="file_path"),
                old_key="old_string",
                new_key="new_string",
                require_prior_read=True,
            )
        if canonical_op == "apply_patch":
            return RemoteApplyPatchOp(
                patch=_nonempty_str(args.get("patch"), field="patch"),
                target=_opt_str(args.get("target")),
            )
        if canonical_op == "glob":
            return _adapt_canonical_glob(args, default_respect_gitignore=False)
        if canonical_op == "grep":
            raw_mode = args.get("output_mode", "files_with_matches")
            return RemoteGrepOp(
                pattern=_nonempty_str(args.get("pattern"), field="pattern"),
                target=_opt_str(args.get("target")),
                path=_opt_str(args.get("path")),
                glob=_opt_str(args.get("glob")),
                output_mode=_CLAUDE_GREP_MODE_MAP[raw_mode],
                case_insensitive=validate_strict_bool(args.get("-i"), field="-i", default=False),
                fixed_strings=validate_strict_bool(args.get("fixed_strings"), field="fixed_strings", default=False),
                context_lines=_require_nonneg_int(args.get("-C", 0), field="-C"),
                limit=_clamp_head_limit(args.get("head_limit"), default=200),
                offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
            )
        if canonical_op == "ls":
            return _adapt_canonical_ls(args)
        if canonical_op == "bash":
            cmd = _nonempty_str(args.get("command"), field="command")
            if validate_strict_bool(args.get("run_in_background"), field="run_in_background", default=False):
                yield_ms = 0
            else:
                raw_t = args.get("timeout", 120_000)
                t = _require_pos_int(raw_t, field="timeout")
                yield_ms = _check_budget_ms(t, field="timeout")
            return RemoteBashOp(
                command=cmd,
                target=_opt_str(args.get("target")),
                cwd=_opt_str(args.get("cwd")),
                yield_ms=yield_ms,
                timeout_ms=None,
                interactive=validate_strict_bool(args.get("interactive"), field="interactive", default=False),
                confirm=validate_strict_bool(args.get("confirm"), field="confirm", default=False),
                description=_opt_str(args.get("description")),
            )
        action: JobAction = args["action"]
        job_id = _opt_str(args.get("task_id"))
        chars = args.get("chars")
        controls = _job_controls(args)
        _require_job_fields(action, job_id, chars, id_field="task_id", chars_field="chars", eof=controls["eof"])
        if action == "wait":
            raw_to = args.get("timeout", _MAX_WAIT_MS)
            wait_ms = min(_require_nonneg_int(raw_to, field="timeout"), _MAX_WAIT_MS)
        elif validate_strict_bool(args.get("block"), field="block", default=False):
            raw_to = args.get("timeout", 30_000)
            wait_ms = min(_require_nonneg_int(raw_to, field="timeout"), _MAX_WAIT_MS)
        else:
            wait_ms = 0
        return RemoteJobOp(
            action=action,
            target=_opt_str(args.get("target")),
            job_id=job_id,
            wait_ms=wait_ms,
            chars=chars,
            **controls,
            filter=_opt_str(args.get("filter")),
            full=validate_strict_bool(args.get("full"), field="full", default=False),
            active_only=validate_strict_bool(args.get("active_only"), field="active_only", default=True),
        )


class AgyAdapter(_BaseAdapter):
    """Family 2: agy (Google Antigravity)."""

    def __init__(self, dialect: DialectVariant = "agy") -> None:
        super().__init__("agy", dialect)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        if canonical_op == "read":
            path = _nonempty_str(args.get("Path"), field="Path")
            start = args.get("StartLine")
            end = args.get("EndLine")
            byte_offset = args.get("ByteOffset")
            if byte_offset is not None and (start is not None or end is not None):
                raise AdapterInputError(
                    "ByteOffset cannot be combined with StartLine or EndLine",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="ByteOffset",
                        problem="mutually_exclusive_read_ranges",
                        expected="ByteOffset or StartLine/EndLine",
                        suggestion="Use ByteOffset alone for byte continuation, or omit it to read a line range.",
                    ),
                )
            if start is not None:
                _require_pos_int(start, field="StartLine")
            if end is not None:
                _require_pos_int(end, field="EndLine")
            if start is not None and end is not None:
                if end < start:
                    raise AdapterInputError(
                        "EndLine must be >= StartLine",
                        error_code="invalid_argument",
                        input_repair=InputRepairHint(
                            field="EndLine",
                            problem="inverted_line_range",
                            expected=f">={start}",
                            suggestion="Ensure EndLine >= StartLine (1-based inclusive).",
                        ),
                    )
                offset, limit = start, min(end - start + 1, 2000)
            elif start is not None:
                offset, limit = start, 200
            elif end is not None:
                offset, limit = 1, min(end, 2000)
            else:
                offset, limit = 1, 200
            if byte_offset is not None:
                _require_nonneg_int(byte_offset, field="ByteOffset")
            return RemoteReadOp(
                path=path,
                target=_opt_str(args.get("target")),
                offset=offset,
                limit=limit,
                byte_offset=byte_offset,
            )
        if canonical_op == "write":
            append = validate_strict_bool(args.get("Append"), field="Append", default=False)
            if "Overwrite" in args and args["Overwrite"] is not None:
                overwrite = validate_strict_bool(args["Overwrite"], field="Overwrite")
                if append and overwrite:
                    raise AdapterInputError(
                        "Overwrite=true and Append=true are mutually exclusive",
                        error_code="invalid_argument",
                        input_repair=InputRepairHint(
                            field="Overwrite",
                            problem="mutually_exclusive_write_flags",
                            expected="Overwrite or Append",
                            suggestion="Overwrite=true and Append=true are mutually exclusive; omit Overwrite when Append=true.",
                        ),
                    )
            else:
                overwrite = not append
            mode: WriteMode = "append" if append else ("overwrite" if overwrite else "create_only")
            return RemoteWriteOp(
                path=_nonempty_str(args.get("Path"), field="Path"),
                content=args["Content"],
                target=_opt_str(args.get("target")),
                mode=mode,
                create_dirs=True,
                require_prior_read=False,
            )
        if canonical_op == "edit":
            return _parse_edit_op(
                args,
                path=_nonempty_str(args.get("Path"), field="Path"),
                old_key="Target",
                new_key="Replacement",
                require_prior_read=False,
            )
        if canonical_op == "apply_patch":
            return RemoteApplyPatchOp(
                patch=_nonempty_str(args.get("patch"), field="patch"),
                target=_opt_str(args.get("target")),
            )
        if canonical_op == "glob":
            max_depth = args.get("MaxDepth")
            if max_depth is not None:
                _require_nonneg_int(max_depth, field="MaxDepth")
            entry_type: EntryType = args.get("Type", "file")
            return RemoteGlobOp(
                pattern=_nonempty_str(args.get("Pattern"), field="Pattern"),
                target=_opt_str(args.get("target")),
                path=_opt_str(args.get("SearchDirectory")),
                limit=_clamp_pos(args.get("limit"), default=100, cap=1000, field="limit"),
                offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
                respect_gitignore=True,
                excludes=tuple(str(x) for x in (args.get("Excludes") or ())),
                extensions=tuple(str(x) for x in (args.get("Extensions") or ())),
                max_depth=max_depth,
                entry_type=entry_type,
            )
        if canonical_op == "grep":
            return RemoteGrepOp(
                pattern=_nonempty_str(args.get("Query"), field="Query"),
                target=_opt_str(args.get("target")),
                path=_opt_str(args.get("SearchPath")),
                includes=tuple(str(x) for x in (args.get("Includes") or ())),
                excludes=tuple(str(x) for x in (args.get("Excludes") or ())),
                output_mode=(
                    "content"
                    if validate_strict_bool(args.get("MatchPerLine"), field="MatchPerLine", default=True)
                    else "files"
                ),
                case_insensitive=validate_strict_bool(args.get("CaseInsensitive"), field="CaseInsensitive", default=False),
                fixed_strings=not validate_strict_bool(args.get("IsRegex"), field="IsRegex", default=True),
                limit=_clamp_pos(args.get("limit"), default=200, cap=1000, field="limit"),
                offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
            )
        if canonical_op == "ls":
            return _adapt_canonical_ls(args, path_key="DirectoryPath")
        if canonical_op == "bash":
            wait = args.get("WaitMsBeforeAsync")
            if wait is not None:
                _check_budget_ms(int(wait), field="WaitMsBeforeAsync")
            daemon = validate_strict_bool(args.get("IsDaemon"), field="IsDaemon", default=False)
            if daemon:
                yield_ms = min(int(wait) if wait is not None else 500, 30_000)
            else:
                yield_ms = int(wait) if wait is not None else 10_000
            return RemoteBashOp(
                command=_nonempty_str(args.get("CommandLine"), field="CommandLine"),
                target=_opt_str(args.get("target")),
                cwd=_opt_str(args.get("cwd")),
                yield_ms=yield_ms,
                timeout_ms=None,
                interactive=validate_strict_bool(args.get("interactive"), field="interactive", default=False),
                confirm=validate_strict_bool(args.get("confirm"), field="confirm", default=False),
            )
        action = _AGY_TASK_ACTION_MAP[args["Action"]]
        job_id = _opt_str(args.get("TaskId"))
        chars = args.get("Input")
        controls = _job_controls(args)
        _require_job_fields(action, job_id, chars, id_field="TaskId", chars_field="Input", eof=controls["eof"])
        default_wait = _MAX_WAIT_MS if action == "wait" else 0
        wait_ms = _check_budget_ms(int(args.get("wait_ms", default_wait)), field="wait_ms")
        return RemoteJobOp(
            action=action,
            target=_opt_str(args.get("target")),
            job_id=job_id,
            wait_ms=wait_ms,
            chars=chars,
            **controls,
            filter=_opt_str(args.get("filter")),
            full=validate_strict_bool(args.get("full"), field="full", default=False),
        )


class CodexAdapter(_BaseAdapter):
    """Family 3: codex (OpenAI Codex)."""

    def __init__(self, dialect: DialectVariant = "codex") -> None:
        super().__init__("codex", dialect)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        if canonical_op == "read":
            return _adapt_canonical_read(args)
        if canonical_op == "write":
            mode: WriteMode = args.get("mode", "overwrite")
            return RemoteWriteOp(
                path=_nonempty_str(args.get("path"), field="path"),
                content=args["content"],
                target=_opt_str(args.get("target")),
                mode=mode,
                create_dirs=validate_strict_bool(args.get("create_dirs"), field="create_dirs", default=True),
                require_prior_read=False,
            )
        if canonical_op == "edit":
            return _parse_edit_op(
                args,
                path=_nonempty_str(args.get("path"), field="path"),
                old_key="old_string",
                new_key="new_string",
                require_prior_read=False,
            )
        if canonical_op == "apply_patch":
            return RemoteApplyPatchOp(
                patch=_nonempty_str(args.get("patch"), field="patch"),
                target=_opt_str(args.get("target")),
            )
        if canonical_op == "glob":
            return _adapt_canonical_glob(args, default_respect_gitignore=True)
        if canonical_op == "grep":
            return _adapt_canonical_grep(args)
        if canonical_op == "ls":
            return _adapt_canonical_ls(args)
        if canonical_op == "bash":
            raw_yt = args.get("yield_time_ms")
            if raw_yt is None:
                yield_ms = 10_000
            else:
                yt = _require_nonneg_int(raw_yt, field="yield_time_ms")
                yield_ms = 0 if yt == 0 else max(250, min(yt, 30_000))
            return RemoteBashOp(
                command=_nonempty_str(args.get("cmd"), field="cmd"),
                target=_opt_str(args.get("target")),
                cwd=_opt_str(args.get("workdir")),
                yield_ms=yield_ms,
                timeout_ms=None,
                interactive=validate_strict_bool(args.get("interactive"), field="interactive", default=False),
                tty=validate_strict_bool(args.get("tty"), field="tty", default=False),
                shell=_opt_str(args.get("shell")),
                login=validate_strict_bool(args.get("login"), field="login", default=True),
                confirm=validate_strict_bool(args.get("confirm"), field="confirm", default=False),
            )
        raw_sid = args.get("session_id")
        job_id: str | None = None
        if raw_sid is not None:
            if isinstance(raw_sid, bool):
                raise AdapterInputError(
                    "session_id cannot be boolean",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="session_id",
                        problem="invalid_type",
                        expected="non-empty string or non-negative integer",
                        suggestion="Pass the job/session ID string or integer returned by remote_exec_command.",
                    ),
                )
            if isinstance(raw_sid, int):
                if raw_sid < 0 or raw_sid > _MAX_SAFE_JS_INT:
                    raise AdapterInputError(
                        "Integer session_id must be in 0..2^53-1",
                        error_code="invalid_argument",
                        input_repair=InputRepairHint(
                            field="session_id",
                            problem="out_of_range",
                            expected="integer in 0..9007199254740991",
                            suggestion="Pass a valid session_id returned by remote_exec_command.",
                        ),
                    )
                job_id = str(raw_sid)
            else:
                job_id = _nonempty_str(raw_sid, field="session_id").strip()
        raw_yt = args.get("yield_time_ms")
        if raw_yt is not None:
            _require_nonneg_int(raw_yt, field="yield_time_ms")
        chars = args.get("chars")
        controls = _job_controls(args)
        explicit_action: JobAction | None = args.get("action")
        if explicit_action is not None:
            _require_job_fields(explicit_action, job_id, chars, id_field="session_id", chars_field="chars", eof=controls["eof"])
            action: JobAction = explicit_action
            default_yt = _MAX_WAIT_MS if action == "wait" else 0
            wait_ms = max(0, min(int(raw_yt if raw_yt is not None else default_yt), _MAX_WAIT_MS))
        else:
            if not job_id:
                raise AdapterInputError(
                    "session_id is required when action is omitted",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="session_id",
                        problem="missing_session_id",
                        expected="string job_id",
                        suggestion="Provide session_id or pass action='list'.",
                    ),
                )
            if chars or controls["eof"]:
                action, default_ms, cap_ms = "stdin", 250, 30_000
            else:
                action, default_ms, cap_ms = "output", 5_000, 300_000
            requested_ms = default_ms if raw_yt is None else int(raw_yt)
            wait_ms = max(250, min(requested_ms, cap_ms)) if requested_ms else 0
        return RemoteJobOp(
            action=action,
            target=_opt_str(args.get("target")),
            job_id=job_id,
            wait_ms=wait_ms,
            chars=chars,
            **controls,
            filter=_opt_str(args.get("filter")),
            full=validate_strict_bool(args.get("full"), field="full", default=False),
            active_only=validate_strict_bool(args.get("active_only"), field="active_only", default=True),
        )


class KimiAdapter(_BaseAdapter):
    """Family 4: kimi (Kimi Code)."""

    def __init__(self, dialect: DialectVariant = "kimi") -> None:
        super().__init__("kimi", dialect)

    def _adapt_remote(self, canonical_op: str, args: Mapping[str, Any]) -> KernelOp:
        if canonical_op == "read":
            line_offset = int(args.get("line_offset", 1))
            if line_offset == 0:
                raise AdapterInputError(
                    "line_offset must be non-zero (1-based or negative from EOF)",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="line_offset",
                        problem="zero_line_offset",
                        expected="non-zero integer",
                        suggestion="Use line_offset >= 1 (1-based) or negative to read from EOF.",
                    ),
                )
            limit = _clamp_pos(args.get("n_lines"), default=200, cap=2000, field="n_lines")
            max_chars = _clamp_pos(args.get("max_chars"), default=100_000, cap=500_000, field="max_chars")
            return RemoteReadOp(
                path=_nonempty_str(args.get("path"), field="path"),
                target=_opt_str(args.get("target")),
                offset=line_offset,
                limit=limit,
                max_chars=max_chars,
            )
        if canonical_op == "write":
            mode: WriteMode = args.get("mode", "overwrite")
            return RemoteWriteOp(
                path=_nonempty_str(args.get("path"), field="path"),
                content=args["content"],
                target=_opt_str(args.get("target")),
                mode=mode,
                create_dirs=validate_strict_bool(args.get("create_dirs"), field="create_dirs", default=True),
                require_prior_read=False,
            )
        if canonical_op == "edit":
            return _parse_edit_op(
                args,
                path=_nonempty_str(args.get("path"), field="path"),
                old_key="old_string",
                new_key="new_string",
                require_prior_read=False,
                min_old_len=1,
            )
        if canonical_op == "apply_patch":
            return RemoteApplyPatchOp(
                patch=_nonempty_str(args.get("patch"), field="patch"),
                target=_opt_str(args.get("target")),
            )
        if canonical_op == "glob":
            return RemoteGlobOp(
                pattern=_nonempty_str(args.get("pattern"), field="pattern"),
                target=_opt_str(args.get("target")),
                path=_opt_str(args.get("path")),
                limit=_clamp_head_limit(args.get("head_limit"), default=100),
                offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
                respect_gitignore=not validate_strict_bool(
                    args.get("include_ignored"), field="include_ignored", default=False
                ),
            )
        if canonical_op == "grep":
            raw_mode = args.get("output_mode", "files_with_matches")
            return RemoteGrepOp(
                pattern=_nonempty_str(args.get("pattern"), field="pattern"),
                target=_opt_str(args.get("target")),
                path=_opt_str(args.get("path")),
                glob=_opt_str(args.get("glob")),
                output_mode=_KIMI_GREP_MODE_MAP[raw_mode],
                case_insensitive=validate_strict_bool(args.get("-i"), field="-i", default=False),
                context_lines=_require_nonneg_int(args.get("-C", 0), field="-C"),
                respect_gitignore=not validate_strict_bool(
                    args.get("include_ignored"), field="include_ignored", default=False
                ),
                limit=_clamp_head_limit(args.get("head_limit"), default=200),
                offset=_require_nonneg_int(args.get("offset", 0), field="offset"),
            )
        if canonical_op == "ls":
            return _adapt_canonical_ls(args)
        if canonical_op == "bash":
            cmd = _nonempty_str(args.get("command"), field="command")
            background = validate_strict_bool(args.get("run_in_background"), field="run_in_background", default=False)
            disable_timeout = validate_strict_bool(args.get("disable_timeout"), field="disable_timeout", default=False)
            raw_s = args.get("timeout")
            if not background:
                t_s = 60 if raw_s is None else _require_pos_int(raw_s, field="timeout")
                if t_s > 600:
                    raise AdapterInputError(
                        f"Foreground timeout={t_s}s exceeds 600s budget",
                        error_code="invalid_timeout_budget",
                        input_repair=InputRepairHint(
                            field="timeout",
                            problem="timeout_budget_exceeded",
                            expected="1..600 (seconds)",
                            suggestion="Use timeout <= 600s or set run_in_background=true.",
                        ),
                    )
                yield_ms = t_s * 1000
                timeout_ms: int | None = None
            else:
                yield_ms = 0
                if raw_s is not None and not disable_timeout:
                    t_s = _require_pos_int(raw_s, field="timeout")
                    if t_s > 86_400:
                        raise AdapterInputError(
                            f"Background timeout={t_s}s exceeds 86400s ceiling",
                            error_code="invalid_timeout_budget",
                            input_repair=InputRepairHint(
                                field="timeout",
                                problem="budget_too_large",
                                expected="integer seconds <= 86400",
                                suggestion="Pass timeout <= 86400 or omit timeout for default background ceiling.",
                            ),
                        )
                    timeout_ms = t_s * 1000
                else:
                    timeout_ms = None
            return RemoteBashOp(
                command=cmd,
                target=_opt_str(args.get("target")),
                cwd=_opt_str(args.get("cwd")),
                yield_ms=yield_ms,
                timeout_ms=timeout_ms,
                interactive=validate_strict_bool(args.get("interactive"), field="interactive", default=False),
                confirm=validate_strict_bool(args.get("confirm"), field="confirm", default=False),
                description=_opt_str(args.get("description")),
            )
        action: JobAction = args["action"]
        job_id = _opt_str(args.get("task_id"))
        chars = args.get("chars")
        controls = _job_controls(args)
        _require_job_fields(action, job_id, chars, id_field="task_id", chars_field="chars", eof=controls["eof"])
        default_wait = _MAX_WAIT_MS if action == "wait" else 0
        wait_ms = _check_budget_ms(int(args.get("wait_ms", default_wait)), field="wait_ms")
        return RemoteJobOp(
            action=action,
            target=_opt_str(args.get("target")),
            job_id=job_id,
            wait_ms=wait_ms,
            chars=chars,
            **controls,
            filter=_opt_str(args.get("filter")),
            full=validate_strict_bool(args.get("full"), field="full", default=False),
            active_only=validate_strict_bool(args.get("active_only"), field="active_only", default=True),
        )


# ---------------------------------------------------------------------------
# Factory & Pure Function Convenience Entrypoints
# ---------------------------------------------------------------------------


def get_adapter(
    family: str,
    dialect: DialectVariant | None = None,
) -> HarnessAdapter:
    """Instantiate a pure stateless HarnessAdapter for the given family & dialect."""
    norm_fam = _FAMILY_ALIASES.get(family.strip().lower())
    if norm_fam is None:
        raise ValueError(f"Unsupported adapter family: {family!r}")
    resolved_dialect: DialectVariant = dialect if dialect is not None else _DEFAULT_DIALECT[norm_fam]
    if norm_fam == "canonical":
        return CanonicalAdapter(resolved_dialect)
    if norm_fam == "claude_wb":
        return ClaudeWbAdapter(resolved_dialect)
    if norm_fam == "agy":
        return AgyAdapter(resolved_dialect)
    if norm_fam == "codex":
        return CodexAdapter(resolved_dialect)
    return KimiAdapter(resolved_dialect)


def translate_request(
    adapter_or_family: HarnessAdapter | str,
    tool_name: str,
    args: Mapping[str, Any],
    *,
    dialect: DialectVariant | None = None,
) -> KernelOp:
    """Pure-function entrypoint translating (tool_name, args) into canonical KernelOp."""
    adapter = (
        get_adapter(adapter_or_family, dialect=dialect)
        if isinstance(adapter_or_family, str)
        else adapter_or_family
    )
    return adapter.adapt_in(tool_name, args)


def translate_response(
    adapter_or_family: HarnessAdapter | str,
    op: KernelOp,
    result: KernelResult,
    *,
    dialect: DialectVariant | None = None,
) -> dict[str, Any]:
    """Pure-function entrypoint projecting (op, KernelResult) into an MCP response dict."""
    adapter = (
        get_adapter(adapter_or_family, dialect=dialect)
        if isinstance(adapter_or_family, str)
        else adapter_or_family
    )
    return adapter.adapt_out(op, result)
