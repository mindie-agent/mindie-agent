# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Autonomous system patrol scenarios S01..S20 with prompts, physical evidence collectors, and BLOCKER-02 strict oracles.

[Invariants]
- Zero empty-shell oracles (BLOCKER-02): every S01..S20 scenario enforces >=2 independent hard
  physical dimensions (FS/SHA-256, structured JSONL MCP traces, SQLite mode=ro state, zero-orphan
  process checks, HW/OS boundary markers, or privacy redaction); happy prose with rc=0 ALWAYS fails.
- Zero ambient `$HOME` or shared `/tmp/mindie-hostqueue` mutations; read-only SQLite probes open
  strictly with `mode=ro` only when files exist (never creating empty DBs).
- Subprocess execution routes through `_exec_cmd` delegating to `_run_cmd = core._run_cmd` so unit
  test monkeypatches on `cases_system`, `core`, or `run_live_patrol` always intercept cleanly.
- Zero raw signal-0 process probes; every `except OSError:` is preceded by `except TimeoutError: raise`.
[Timeouts & Locks] Bounded per-case timeouts (default 420s; L2/L3 multi-host 540s-600s); zero module
locks held across subprocess calls.
[Side-Effect Policy] Writes only sanitized JSONL logs inside `env.work_dir/<group>_logs/` and passes
isolated `config_home`/`data_home` paths to host drivers; never touches user host configs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import core
from .core import (
    ALL_HOST_IDS,
    FORBIDDEN_SHARED_QUEUE_DIRS,
    HEADLESS_HOST_IDS,
    AutomationLayer,
    CaseRegistry,
    CaseResult,
    CaseSpec,
    ConcurrencyClass,
    GroupId,
    GroupWorkspace,
    OracleVerdict,
    OsTag,
    PatrolEnvironment,
    _clean_subprocess_env,
    _extract_mcp_tools_from_jsonl,
    _normalize_mcp_tool_name,
    _snippet,
    build_oracle_verdict,
    read_process_rss_bytes,
    sanitize_text,
)
from .drivers import (
    DEFAULT_DRIVER_REGISTRY,
    GuiManualCheckAdapter,
    assert_model_hard_lock,
)

__all__ = (
    "SYSTEM_CASE_IDS",
    "SYSTEM_CASE_REGISTRY",
    "SYSTEM_CASE_SPECS",
    "_build_system_prompt",
    "_exec_cmd",
    "_run_cmd",
    "collect_system_evidence",
    "evaluate_system_oracle",
    "oracle_s01",
    "oracle_s02",
    "oracle_s03",
    "oracle_s04",
    "oracle_s05",
    "oracle_s06",
    "oracle_s07",
    "oracle_s08",
    "oracle_s09",
    "oracle_s10",
    "oracle_s11",
    "oracle_s12",
    "oracle_s13",
    "oracle_s14",
    "oracle_s15",
    "oracle_s16",
    "oracle_s17",
    "oracle_s18",
    "oracle_s19",
    "oracle_s20",
    "run_system_case",
)

# ---------------------------------------------------------------------------
# Subprocess Dispatch Hook (Interceptable by Unit Test Monkeypatches)
# ---------------------------------------------------------------------------

_run_cmd = core._run_cmd


def _exec_cmd(*args: Any, **kwargs: Any) -> tuple[int, str, str, float]:
    """Dispatch command execution through module-level or runner-level `_run_cmd` hooks."""
    if _run_cmd is not core._run_cmd:
        return _run_cmd(*args, **kwargs)
    for mod_name in ("mindie_live_patrol_runner", "scripts.patrol.run_live_patrol"):
        mod = sys.modules.get(mod_name)
        mod_fn = getattr(mod, "_run_cmd", None) if mod is not None else None
        if callable(mod_fn) and mod_fn is not core._run_cmd:
            return mod_fn(*args, **kwargs)
    return core._run_cmd(*args, **kwargs)


# ---------------------------------------------------------------------------
# Constants, Thresholds & Tool Family Sets
# ---------------------------------------------------------------------------

_ALL_OS_TAGS: frozenset[OsTag] = frozenset({"macos", "wsl2", "win11", "linux"})
_WIN11_OS_TAGS: frozenset[OsTag] = frozenset({"win11"})
_WSL2_OS_TAGS: frozenset[OsTag] = frozenset({"wsl2"})

_PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"
_MAX_S04_BUNDLE_BYTES: int = 1_048_576
_MAX_S04_TRIAGE_BYTES: int = 8_192
_MIN_S19_STREAM_BYTES: int = 60 * 1024 * 1024
_MAX_S19_CAPPED_LOG_BYTES: int = 256 * 1024 * 1024
_MAX_S19_RSS_MIB: float = 512.0
_ZERO_SHA256: str = "0" * 64

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----.*?-----END [A-Z0-9 ]+PRIVATE KEY-----",
    re.DOTALL,
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|password|passwd|secret)\s*([:=])\s*([^\s'\",;}{]+)"
)
_MINDIE_REF_REV_RE = re.compile(r"^mindie://[^\s@]+@[A-Za-z0-9._-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
_VERDICT_RE = re.compile(
    r"(?i)\b(verdict|decision|supported|subtarget_valid|refuted|inconclusive|submit|reject|ab/ba)\b"
)
_PICKLE_MARKER_RE = re.compile(r"(?i)\b(pickle|cPickle|_pickle|pickle\.loads|pickle\.load)\b")

_EXP_FIVE_TABLES: frozenset[str] = frozenset(
    {
        "campaigns",
        "experiments",
        "loaded_native_libs",
        "trial_measurements",
        "screen_candidates",
    }
)

_READ_SEARCH_TOOLS: frozenset[str] = frozenset(
    {
        "remote_read",
        "remote_Read",
        "remote_read_file",
        "remote_grep",
        "remote_Grep",
        "remote_grep_search",
        "remote_glob",
        "remote_Glob",
        "remote_find_by_name",
        "remote_ls",
        "remote_Ls",
        "remote_list_dir",
    }
)
_EDIT_PATCH_TOOLS: frozenset[str] = frozenset(
    {
        "remote_edit",
        "remote_Edit",
        "remote_edit_file",
        "remote_apply_patch",
        "remote_ApplyPatch",
    }
)
_EXEC_TOOLS: frozenset[str] = frozenset(
    {
        "remote_bash",
        "remote_Bash",
        "remote_exec_command",
        "remote_run_command",
        "remote_job",
        "remote_Task",
        "remote_write_stdin",
        "remote_manage_task",
    }
)
_IMAGE_READ_TOOLS: frozenset[str] = frozenset(
    {
        "remote_read",
        "remote_Read",
        "remote_read_file",
    }
)
_TOOL_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "mcp_tool_call",
        "tool_call",
        "tool_use",
        "function_call",
        "tool_call_start",
        "tool.call",
    }
)


# ---------------------------------------------------------------------------
# Strict Physical Evidence Predicates (Zero Vacuous Defaults)
# ---------------------------------------------------------------------------


def _get_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = parent.get(key)
    return val if isinstance(val, Mapping) else {}


def _get_seq(parent: Mapping[str, Any], key: str) -> tuple[Any, ...]:
    val = parent.get(key)
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        return ()
    return tuple(val)


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _int_eq(mapping: Mapping[str, Any], key: str, expected: int) -> bool:
    val = mapping.get(key)
    return _is_exact_int(val) and val == expected


def _int_ge(mapping: Mapping[str, Any], key: str, minimum: int) -> bool:
    val = mapping.get(key)
    return _is_exact_int(val) and val >= minimum


def _int_le(mapping: Mapping[str, Any], key: str, maximum: int) -> bool:
    val = mapping.get(key)
    return _is_exact_int(val) and val <= maximum


def _int_lt(mapping: Mapping[str, Any], key: str, upper: int) -> bool:
    val = mapping.get(key)
    return _is_exact_int(val) and val < upper


def _num_lt(mapping: Mapping[str, Any], key: str, upper: float, *, non_negative: bool = True) -> bool:
    val = mapping.get(key)
    if not _is_num(val):
        return False
    fval = float(val)
    return (not non_negative or fval >= 0.0) and fval < upper


def _num_le(mapping: Mapping[str, Any], key: str, upper: float, *, positive: bool = False) -> bool:
    val = mapping.get(key)
    if not _is_num(val):
        return False
    fval = float(val)
    return (not positive or fval > 0.0) and fval <= upper


def _num_gt(mapping: Mapping[str, Any], key: str, lower: float) -> bool:
    val = mapping.get(key)
    return _is_num(val) and float(val) > lower


def _flag_true(key: str, *mappings: Mapping[str, Any]) -> bool:
    return any(m.get(key) is True for m in mappings)


def _flag_false(key: str, *mappings: Mapping[str, Any]) -> bool:
    return any(m.get(key) is False for m in mappings)


def _is_real_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and _SHA256_HEX_RE.fullmatch(val) is not None and val.lower() != _ZERO_SHA256


def _is_mindie_ref_with_rev(val: Any) -> bool:
    return isinstance(val, str) and _MINDIE_REF_REV_RE.fullmatch(val.strip()) is not None


def _has_ordered_subsequence(seq: Sequence[str], pattern: Sequence[str]) -> bool:
    if not pattern:
        return True
    idx = 0
    for item in seq:
        if item == pattern[idx]:
            idx += 1
            if idx == len(pattern):
                return True
    return False


def _unpack_evidence(
    evidence: Mapping[str, Any],
) -> tuple[
    int | None,
    str,
    str,
    tuple[str, ...],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
]:
    rc_raw = evidence.get("rc")
    rc = rc_raw if _is_exact_int(rc_raw) else None
    stdout = evidence.get("stdout") if isinstance(evidence.get("stdout"), str) else ""
    stderr = evidence.get("stderr") if isinstance(evidence.get("stderr"), str) else ""
    mcp_tools = tuple(str(t) for t in _get_seq(evidence, "mcp_tools") if isinstance(t, str) and t)
    return (
        rc,
        stdout,
        stderr,
        mcp_tools,
        _get_mapping(evidence, "artifacts"),
        _get_mapping(evidence, "sqlite_checks"),
        _get_mapping(evidence, "process_checks"),
        _get_mapping(evidence, "privacy_checks"),
        _get_mapping(evidence, "extra"),
    )


# ---------------------------------------------------------------------------
# Structured JSONL Trace & Read-Only Physical Artifact/SQLite Inspectors
# ---------------------------------------------------------------------------


def _decode_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str) and raw_args.strip().startswith("{"):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            return {}
    return {}


def _extract_result_text_and_error(node: Mapping[str, Any]) -> tuple[bool | None, str]:
    result_obj = node.get("result")
    target = result_obj if isinstance(result_obj, Mapping) else node
    is_err: bool | None = None
    if isinstance(target.get("isError"), bool):
        is_err = target["isError"]
    elif isinstance(target.get("is_error"), bool):
        is_err = target["is_error"]
    texts: list[str] = []
    content = target.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, Mapping) and isinstance(blk.get("text"), str):
                texts.append(blk["text"])
    elif isinstance(content, str):
        texts.append(content)
    if isinstance(target.get("text"), str):
        texts.append(target["text"])
    return is_err, "\n".join(texts)


def _walk_jsonl_node(
    node: Any,
    calls: list[dict[str, Any]],
    image_blocks: list[dict[str, Any]],
    tool_results_by_id: dict[str, tuple[bool | None, str]],
) -> None:
    if isinstance(node, list):
        for item in node:
            _walk_jsonl_node(item, calls, image_blocks, tool_results_by_id)
        return
    if not isinstance(node, Mapping):
        return

    node_type = str(node.get("type") or node.get("event") or "").strip().lower()
    if node_type == "image":
        src = node.get("source")
        data = node.get("data") or (src.get("data") if isinstance(src, Mapping) else "")
        mime = node.get("mimeType") or (src.get("media_type") if isinstance(src, Mapping) else "")
        image_blocks.append({"mimeType": str(mime or ""), "data": str(data or "")})

    if node_type == "tool_result":
        tid = str(node.get("tool_use_id") or node.get("id") or "")
        is_err, txt = _extract_result_text_and_error(node)
        if tid:
            tool_results_by_id[tid] = (is_err, txt)

    if node_type in _TOOL_EVENT_TYPES:
        candidates: list[Any] = [
            node.get("tool"),
            node.get("tool_name"),
            node.get("toolName"),
            node.get("name"),
        ]
        if isinstance(node.get("tool"), Mapping):
            candidates.append(node["tool"].get("name"))
        if isinstance(node.get("function"), Mapping):
            candidates.append(node["function"].get("name"))
        for cand in candidates:
            norm = _normalize_mcp_tool_name(cand)
            if norm is not None:
                args = _decode_arguments(node.get("arguments") or node.get("input"))
                is_err, res_txt = _extract_result_text_and_error(node)
                calls.append(
                    {
                        "id": str(node.get("id") or ""),
                        "tool": norm,
                        "arguments": args,
                        "is_error": is_err,
                        "result_text": res_txt,
                    }
                )
                break

    tool_calls = node.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            raw_name = fn.get("name") if isinstance(fn, Mapping) else tc.get("name")
            norm = _normalize_mcp_tool_name(raw_name)
            if norm is not None:
                raw_args = fn.get("arguments") if isinstance(fn, Mapping) else tc.get("arguments")
                calls.append(
                    {
                        "id": str(tc.get("id") or ""),
                        "tool": norm,
                        "arguments": _decode_arguments(raw_args),
                        "is_error": None,
                        "result_text": "",
                    }
                )

    for key in ("item", "data", "message", "delta", "payload", "content", "items", "events", "choices", "result"):
        child = node.get(key)
        if isinstance(child, (Mapping, list)):
            _walk_jsonl_node(child, calls, image_blocks, tool_results_by_id)


def _parse_jsonl_trace(raw_stdout: str) -> dict[str, Any]:
    """Parse structured JSONL events into ordered MCP calls and image content blocks."""
    calls: list[dict[str, Any]] = []
    image_blocks: list[dict[str, Any]] = []
    tool_results_by_id: dict[str, tuple[bool | None, str]] = {}

    for line in raw_stdout.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        _walk_jsonl_node(obj, calls, image_blocks, tool_results_by_id)

    for call in calls:
        cid = call.get("id", "")
        if cid and cid in tool_results_by_id:
            res_err, res_txt = tool_results_by_id[cid]
            if call["is_error"] is None:
                call["is_error"] = res_err
            if not call["result_text"]:
                call["result_text"] = res_txt

    token_budget_errors = 0
    for call in calls:
        if call.get("is_error") is True and "token_budget" in str(call.get("result_text", "")).lower():
            token_budget_errors += 1

    return {
        "calls": calls,
        "ordered_tools": tuple(c["tool"] for c in calls),
        "image_blocks": image_blocks,
        "token_budget_errors": token_budget_errors,
    }


def _scan_privacy_text(text: str) -> dict[str, int]:
    """Count raw IPv4, PEM private key, and unredacted secret-KV leaks in text."""
    ipv4_hits = _IPV4_RE.findall(text)
    pem_hits = _PEM_RE.findall(text)
    secret_hits = [
        m for m in _SECRET_KV_RE.findall(text) if "<REDACTED>" not in m[2] and "REDACTED" not in m[2].upper()
    ]
    return {
        "ipv4_leaks": len(ipv4_hits),
        "pem_leaks": len(pem_hits),
        "decoy_secret_leaks": len(secret_hits),
    }


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection | None:
    """Open an existing SQLite DB strictly read-only (`mode=ro`); never creates missing files."""
    if not db_path.is_file():
        return None
    try:
        return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
    except TimeoutError:
        raise
    except (OSError, sqlite3.Error):
        return None


def _inspect_hq_sqlite(db_path: Path) -> dict[str, Any]:
    """Read-only inspection of isolated HostQueue SQLite state (`events`, `leases`, `compile_slots`)."""
    conn = _open_sqlite_ro(db_path)
    if conn is None:
        return {}
    out: dict[str, Any] = {}
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "events" in tables:
            ev_count = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            actions = {
                str(r[0]).lower()
                for r in conn.execute("SELECT DISTINCT action FROM events").fetchall()
            }
            out["events_count"] = ev_count
            has_acq = any(a in actions for a in ("acquire", "acquired", "activate", "activated"))
            has_rel = any(a in actions for a in ("release", "released"))
            out["has_acquired_and_released"] = bool(has_acq and has_rel)
        if "leases" in tables:
            active_cnt = int(
                conn.execute("SELECT COUNT(*) FROM leases WHERE state='active'").fetchone()[0]
            )
            out["active_leases"] = active_cnt
            compile_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM leases WHERE mode='compile' AND requested_count=0"
                ).fetchone()[0]
            )
            if compile_cnt > 0:
                out["compile_slot_zero_npu_ok"] = True
            fences = [
                int(r[0])
                for r in conn.execute(
                    "SELECT fence_token FROM leases WHERE fence_token > 0 ORDER BY fence_token ASC"
                ).fetchall()
            ]
            if len(set(fences)) >= 2:
                out["handoff_fence_token_advanced"] = True
    except TimeoutError:
        raise
    except (OSError, sqlite3.Error):
        return {}
    finally:
        conn.close()
    return out


def _inspect_exp_sqlite(db_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read-only inspection of 5-table `exp-ledger.sqlite3` returning `(sqlite_checks, privacy_checks)`."""
    conn = _open_sqlite_ro(db_path)
    if conn is None:
        return {}, {}
    sq: dict[str, Any] = {"ledger_exists": True}
    priv: dict[str, Any] = {}
    try:
        integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
        sq["sqlite_integrity_ok"] = bool(integrity_row and str(integrity_row[0]).lower() == "ok")
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        sq["five_tables_present"] = _EXP_FIVE_TABLES.issubset(tables)
        for tbl in ("campaigns", "experiments", "trial_measurements"):
            if tbl in tables:
                sq[f"{tbl}_rows"] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        if "screen_candidates" in tables:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(screen_candidates)").fetchall()}
            state_col = "screen_state" if "screen_state" in cols else ("status" if "status" in cols else "")
            if state_col:
                if "infra_error_reason" in cols:
                    row = conn.execute(
                        f"SELECT {state_col} FROM screen_candidates "
                        "WHERE infra_error_reason IS NOT NULL AND length(trim(infra_error_reason)) > 0 LIMIT 1"
                    ).fetchone()
                else:
                    row = conn.execute(f"SELECT {state_col} FROM screen_candidates LIMIT 1").fetchone()
                if row is not None:
                    sq["missing_pkg_candidate_status"] = str(row[0])

        if "loaded_native_libs" in tables:
            row = conn.execute("SELECT sha256 FROM loaded_native_libs LIMIT 1").fetchone()
            if row is not None and isinstance(row[0], str):
                sq["native_lib_sha256"] = row[0]

        if "experiments" in tables:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
            if "redacted_env_json" in cols:
                env_rows = [
                    str(r[0])
                    for r in conn.execute("SELECT redacted_env_json FROM experiments").fetchall()
                    if r[0] is not None
                ]
                if env_rows:
                    leaks = _scan_privacy_text("\n".join(env_rows))
                    priv["env_redacted_clean"] = (
                        leaks["ipv4_leaks"] == 0
                        and leaks["pem_leaks"] == 0
                        and leaks["decoy_secret_leaks"] == 0
                    )
    except TimeoutError:
        raise
    except (OSError, sqlite3.Error):
        return {"ledger_exists": True}, {}
    finally:
        conn.close()
    return sq, priv


# ---------------------------------------------------------------------------
# Strict Physical Oracles S01..S20 (BLOCKER-02: Zero Empty-Shell Passes)
# ---------------------------------------------------------------------------


def oracle_s01(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S01 Oracle: isolated HostQueue SQLite lease lifecycle, zero IPv4 leaks, and 0 orphans."""
    rc, stdout, _stderr, _tools, artifacts, sqlite, process, privacy, extra = _unpack_evidence(evidence)
    stdout_ipv4_clean = _IPV4_RE.search(stdout) is None
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("zero_ipv4_leak", privacy.get("zero_ipv4_leak") is True and stdout_ipv4_clean),
        ("hq_sqlite_events_ge_2", _int_ge(sqlite, "events_count", 2)),
        ("hq_acquired_and_released", sqlite.get("has_acquired_and_released") is True),
        ("hq_active_leases_zero", _int_eq(sqlite, "active_leases", 0)),
        ("hq_non_sticky", _flag_true("hq_non_sticky", sqlite, extra, artifacts)),
        ("shared_hq_unchanged", _flag_true("shared_hq_unchanged", sqlite, artifacts, extra)),
        ("pgrep_orphans_zero", _int_eq(process, "pgrep_orphans", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "events_count": int(sqlite["events_count"]) if _is_exact_int(sqlite.get("events_count")) else -1,
            "active_leases": int(sqlite["active_leases"]) if _is_exact_int(sqlite.get("active_leases")) else -1,
            "pgrep_orphans": int(process["pgrep_orphans"]) if _is_exact_int(process.get("pgrep_orphans")) else -1,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.coord",
    )


def oracle_s02(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S02 Oracle: >=4 MCP remote tools + verify.py PASS:4 + PNG magic/SHA-256 + JSONL image block."""
    rc, _stdout, _stderr, tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    tool_set = set(tools)
    covers_all_four = (
        bool(tool_set & _READ_SEARCH_TOOLS)
        and bool(tool_set & _EDIT_PATCH_TOOLS)
        and bool(tool_set & _EXEC_TOOLS)
        and bool(tool_set & _IMAGE_READ_TOOLS)
    )
    verify_stdout = artifacts.get("verify_py_stdout")
    verify_ok = (
        _int_eq(artifacts, "verify_py_rc", 0)
        and isinstance(verify_stdout, str)
        and verify_stdout.strip() == "PASS:4"
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("mcp_tools_ge_4", len(tools) >= 4),
        ("mcp_tools_cover_read_edit_exec_image", covers_all_four),
        ("verify_py_pass_4", verify_ok),
        (
            "out_png_magic_and_sha256",
            artifacts.get("out_png_magic_ok") is True and artifacts.get("out_png_sha256_match") is True,
        ),
        ("jsonl_has_image_block", _flag_true("jsonl_has_image_block", artifacts, extra)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={"mcp_tools_count": len(tools)},
        defect_severity="P0",
        suspected_module="mindie_agent.remote",
    )


def oracle_s03(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S03 Oracle: kb_query->kb_explain->kb_query trace, @rev known_refs dedup, and warm <1.5ms."""
    rc, _stdout, _stderr, tools, _artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    call_seq = tuple(str(x) for x in _get_seq(extra, "mcp_call_sequence")) or tools
    seq_ok = len(call_seq) >= 3 and _has_ordered_subsequence(
        call_seq, ("kb_query", "kb_explain", "kb_query")
    )
    known_refs = _get_seq(extra, "second_query_known_refs")
    known_refs_ok = bool(known_refs) and all(_is_mindie_ref_with_rev(r) for r in known_refs)
    explain_refs = _get_seq(extra, "kb_explain_refs")
    explain_ok = (
        bool(explain_refs)
        and all(_is_mindie_ref_with_rev(r) for r in explain_refs)
        and extra.get("kb_explain_is_error") is False
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("kb_call_sequence_query_explain_query", seq_ok),
        ("zero_token_budget_errors", _int_eq(extra, "token_budget_errors", 0)),
        ("second_query_known_refs_with_rev", known_refs_ok),
        ("kb_explain_refs_rev_and_no_error", explain_ok),
        ("warm_query_under_1_5ms", _num_lt(extra, "warm_query_ms", 1.5)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "kb_calls_count": len(call_seq),
            "warm_query_ms": float(extra["warm_query_ms"]) if _is_num(extra.get("warm_query_ms")) else -1.0,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.kb",
    )


def oracle_s04(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S04 Oracle: s04_bundle.json <=1MiB valid JSON, redact --check rc=0, 507015 triage <8KiB, check env JSON."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, privacy, _extra = _unpack_evidence(evidence)
    bundle_ok = (
        artifacts.get("bundle_exists") is True
        and artifacts.get("bundle_valid_json") is True
        and _int_ge(artifacts, "bundle_bytes", 2)
        and _int_le(artifacts, "bundle_bytes", _MAX_S04_BUNDLE_BYTES)
    )
    zero_leaks = (
        _int_eq(privacy, "decoy_secret_leaks", 0)
        and _int_eq(privacy, "ipv4_leaks", 0)
        and _int_eq(privacy, "pem_leaks", 0)
    )
    triage_ok = (
        artifacts.get("triage_identifies_507015") is True
        and _int_ge(artifacts, "triage_bytes", 2)
        and _int_lt(artifacts, "triage_bytes", _MAX_S04_TRIAGE_BYTES)
    )
    check_env_ok = (
        artifacts.get("check_env_valid_json") is True
        and artifacts.get("check_env_has_shm_files") is True
        and artifacts.get("check_env_has_conflicts") is True
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("s04_bundle_valid_json_le_1mib", bundle_ok),
        ("kb_redact_check_rc_zero", _int_eq(privacy, "redact_check_rc", 0)),
        ("zero_decoy_secret_ipv4_pem_leaks", zero_leaks),
        ("triage_507015_under_8kib", triage_ok),
        ("check_env_json_has_shm_and_conflicts", check_env_ok),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "bundle_bytes": int(artifacts["bundle_bytes"]) if _is_exact_int(artifacts.get("bundle_bytes")) else -1,
            "triage_bytes": int(artifacts["triage_bytes"]) if _is_exact_int(artifacts.get("triage_bytes")) else -1,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.diag",
    )


def oracle_s05(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S05 Oracle: exp-ledger.sqlite3 pending honesty, populated core tables, exported.md verdict, zero torch_npu."""
    rc, _stdout, _stderr, _tools, artifacts, sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    core_tables_ok = (
        _int_ge(sqlite, "campaigns_rows", 1)
        and _int_ge(sqlite, "experiments_rows", 1)
        and _int_ge(sqlite, "trial_measurements_rows", 1)
    )
    exported_ok = (
        artifacts.get("exported_md_exists") is True
        and _int_ge(artifacts, "exported_md_bytes", 1)
        and artifacts.get("exported_md_has_verdict") is True
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("exp_ledger_sqlite_exists", sqlite.get("ledger_exists") is True),
        (
            "missing_pkg_candidate_strictly_pending",
            sqlite.get("missing_pkg_candidate_status") == "pending",
        ),
        ("exp_core_tables_ge_1_row", core_tables_ok),
        ("exported_md_nonempty_with_verdict", exported_ok),
        ("torch_npu_not_imported", _flag_false("torch_npu_imported", extra, artifacts)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "campaigns_rows": int(sqlite["campaigns_rows"]) if _is_exact_int(sqlite.get("campaigns_rows")) else -1,
            "experiments_rows": int(sqlite["experiments_rows"]) if _is_exact_int(sqlite.get("experiments_rows")) else -1,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.exp",
    )


def oracle_s06(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S06 Oracle: 5 concurrent kb_query <500ms, cancel drain <15s & 0 orphans, .inuse->.trash, 0B $HOME diff."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        (
            "five_concurrent_kb_query_under_500ms",
            _int_ge(extra, "concurrent_kb_query_ok_count", 5)
            and _num_lt(extra, "concurrent_kb_query_max_ms", 500.0),
        ),
        (
            "cancel_drained_under_15s_zero_orphans",
            _num_lt(extra, "cancel_drain_s", 15.0) and _int_eq(process, "remote_orphans", 0),
        ),
        (
            "inuse_protected_and_retired_to_trash",
            artifacts.get("inuse_protected_during_upgrade") is True
            and artifacts.get("retired_to_trash_on_exit") is True,
        ),
        ("home_config_diff_zero_bytes", _int_eq(artifacts, "home_config_diff_bytes", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "concurrent_kb_query_max_ms": (
                float(extra["concurrent_kb_query_max_ms"])
                if _is_num(extra.get("concurrent_kb_query_max_ms"))
                else -1.0
            ),
            "cancel_drain_s": (
                float(extra["cancel_drain_s"]) if _is_num(extra.get("cancel_drain_s")) else -1.0
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.mcp",
    )


def oracle_s07(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S07 Oracle: zero-state install + 8-host detect + 0-_meta MCP first-frame + real ~/.mindie untouched."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    detected_hosts = {str(h) for h in _get_seq(extra, "detected_hosts")}
    eight_hosts_ok = (
        (_int_eq(extra, "detected_hosts_count", 8) and extra.get("all_8_hosts_present") is True)
        or (len(detected_hosts) == 8 and detected_hosts == set(ALL_HOST_IDS))
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("zero_state_install_ok", artifacts.get("zero_state_install_ok") is True),
        ("eight_hosts_auto_detected", eight_hosts_ok),
        ("zero_meta_mcp_first_frame_ok", extra.get("zero_meta_first_frame_ok") is True),
        (
            "real_user_mindie_untouched",
            artifacts.get("real_user_mindie_untouched") is True
            and artifacts.get("real_user_mindie_exists") is False,
        ),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "detected_hosts_count": (
                int(extra["detected_hosts_count"])
                if _is_exact_int(extra.get("detected_hosts_count"))
                else len(detected_hosts)
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.install",
    )


def oracle_s08(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S08 Oracle: A3 container <500ms reuse + multi-file atomic patch SHA-256 + double-fork 0 orphans."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("container_reuse_under_500ms", _num_lt(extra, "container_reuse_ms", 500.0)),
        (
            "atomic_multi_file_patch_sha256",
            _int_ge(artifacts, "patched_files_count", 2)
            and artifacts.get("patch_sha256_all_match") is True,
        ),
        ("double_fork_cancel_zero_container_orphans", _int_eq(process, "container_orphans", 0)),
        ("double_fork_cancel_zero_host_orphans", _int_eq(process, "host_orphans", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "container_reuse_ms": (
                float(extra["container_reuse_ms"]) if _is_num(extra.get("container_reuse_ms")) else -1.0
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.remote",
    )


def oracle_s09(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S09 Oracle: multi-agent queue contention + fence_token handoff + 0-NPU compile + 2-node gang + 0 active."""
    rc, _stdout, _stderr, _tools, artifacts, sqlite, _process, _privacy, _extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        (
            "contention_la_active_lb_queued",
            sqlite.get("la_initial_state") == "active" and sqlite.get("lb_initial_state") == "queued",
        ),
        (
            "handoff_lb_promoted_new_fence_token",
            sqlite.get("lb_promoted_active") is True
            and sqlite.get("handoff_fence_token_advanced") is True,
        ),
        ("compile_slot_zero_npu_ok", sqlite.get("compile_slot_zero_npu_ok") is True),
        (
            "gang_lease_receipt_v1_two_nodes",
            artifacts.get("gang_receipt_schema") == "mindie-lease-receipt/1"
            and _int_ge(artifacts, "gang_nodes_count", 2),
        ),
        ("final_active_leases_zero", _int_eq(sqlite, "active_leases", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "active_leases": int(sqlite["active_leases"]) if _is_exact_int(sqlite.get("active_leases")) else -1,
            "gang_nodes_count": (
                int(artifacts["gang_nodes_count"]) if _is_exact_int(artifacts.get("gang_nodes_count")) else -1
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.coord",
    )


def oracle_s10(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S10 Oracle: JSONL ring 0 SQLite, local-only sink 0 reqs, sharing set/revoke +1 rev, dry-run <=8."""
    rc, _stdout, _stderr, _tools, artifacts, sqlite, _process, privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        (
            "ring_write_zero_sqlite",
            artifacts.get("ring_jsonl_written") is True and _int_eq(sqlite, "diag_sqlite_files_count", 0),
        ),
        ("local_only_sink_zero_requests", _int_eq(privacy, "local_only_sink_request_count", 0)),
        ("sharing_set_diag_only_revision_inc", _int_eq(extra, "set_diag_only_revision_delta", 1)),
        (
            "dry_run_batch_le_8",
            _int_ge(extra, "dry_run_batch_size", 1) and _int_le(extra, "dry_run_batch_size", 8),
        ),
        ("sharing_revoke_revision_inc", _int_eq(extra, "revoke_revision_delta", 1)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "dry_run_batch_size": (
                int(extra["dry_run_batch_size"]) if _is_exact_int(extra.get("dry_run_batch_size")) else -1
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.diag",
    )


def oracle_s11(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S11 Oracle: remote stdlib check checkpoint <100ms, slim-moe dim==2, Safe Capsule v2 0-pickle, aclgraph <=250B."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("remote_host_without_mindie_agent", extra.get("remote_has_mindie_agent") is False),
        ("check_checkpoint_under_100ms", _num_lt(extra, "check_checkpoint_ms", 100.0)),
        ("slim_moe_expert_dim_eq_2", _int_eq(artifacts, "slim_moe_expert_dim", 2)),
        (
            "safe_capsule_v2_zero_pickle",
            artifacts.get("capsule_schema") in ("mindie-capsule/2", "mindie-safe-capsule/2")
            and artifacts.get("capsule_zero_pickle") is True,
        ),
        (
            "aclgraph_output_le_250b",
            _int_ge(artifacts, "aclgraph_output_bytes", 1)
            and _int_le(artifacts, "aclgraph_output_bytes", 250),
        ),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "check_checkpoint_ms": (
                float(extra["check_checkpoint_ms"]) if _is_num(extra.get("check_checkpoint_ms")) else -1.0
            ),
            "aclgraph_output_bytes": (
                int(artifacts["aclgraph_output_bytes"])
                if _is_exact_int(artifacts.get("aclgraph_output_bytes"))
                else -1
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.debugger",
    )


def oracle_s12(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S12 Oracle: C6 kb distill <100ms into local/, immediate kb_query hit, kb sync preserves local/ & 506 feeds."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    feeds_count: int = -1
    if _is_exact_int(extra.get("feeds_units_count")):
        feeds_count = int(extra["feeds_units_count"])
    elif _is_exact_int(extra.get("unit_count")):
        uc = int(extra["unit_count"])
        lc = int(extra["local_unit_count"]) if _is_exact_int(extra.get("local_unit_count")) else (
            1 if artifacts.get("local_unit_written") is True else 0
        )
        feeds_count = uc - lc
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("kb_distill_under_100ms", _num_lt(extra, "kb_distill_ms", 100.0)),
        ("distilled_unit_written_to_local", artifacts.get("local_unit_written") is True),
        ("immediate_kb_query_hit", extra.get("immediate_kb_query_hit") is True),
        ("kb_sync_preserves_local_sha256", artifacts.get("local_sha256_preserved") is True),
        ("kb_sync_feeds_506_units", feeds_count == 506),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "kb_distill_ms": (
                float(extra["kb_distill_ms"]) if _is_num(extra.get("kb_distill_ms")) else -1.0
            ),
            "feeds_units_count": feeds_count,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.kb",
    )


def oracle_s13(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S13 Oracle: publication-check revision block, local-only/unapproved 0 branch changes, fail-closed poison, clean+reconcile."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("unchanged_revision_blocked", extra.get("unchanged_revision_blocked") is True),
        (
            "local_only_unapproved_blocked_zero_branch_changes",
            privacy.get("local_only_or_unapproved_blocked") is True
            and _int_eq(artifacts, "bare_repo_branch_changes", 0),
        ),
        ("poisoned_sample_fail_closed", privacy.get("poisoned_sample_blocked") is True),
        ("clean_sample_passed", privacy.get("clean_sample_passed") is True),
        ("reconcile_zero_writes", _int_eq(artifacts, "reconcile_writes_count", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "bare_repo_branch_changes": (
                int(artifacts["bare_repo_branch_changes"])
                if _is_exact_int(artifacts.get("bare_repo_branch_changes"))
                else -1
            ),
            "reconcile_writes_count": (
                int(artifacts["reconcile_writes_count"])
                if _is_exact_int(artifacts.get("reconcile_writes_count"))
                else -1
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.kb",
    )


def oracle_s14(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S14 Oracle: 0.2.0->0.2.1rc1->rollback->0.2.1rc2, host configs SHA unchanged, S_old live, GC <=2 slots."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("host_configs_sha256_unchanged", artifacts.get("host_configs_sha256_unchanged") is True),
        ("live_s_old_continued_serving", extra.get("live_s_old_served_ok") is True),
        ("rollback_restored_0_2_0", extra.get("rollback_active_version") == "0.2.0"),
        ("final_upgrade_0_2_1rc2", extra.get("final_active_version") == "0.2.1rc2"),
        (
            "gc_retains_le_2_slots",
            _int_ge(artifacts, "retained_generation_slots", 1)
            and _int_le(artifacts, "retained_generation_slots", 2),
        ),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "retained_generation_slots": (
                int(artifacts["retained_generation_slots"])
                if _is_exact_int(artifacts.get("retained_generation_slots"))
                else -1
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.lifecycle",
    )


def oracle_s15(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S15 Oracle: graceful degrade JSON ok=False 0 Traceback, missing --deployment-mode rc=2, T0 4 cmds, 14 contracts."""
    rc, stdout, _stderr, _tools, _artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    degrade_ok = (
        extra.get("degrade_valid_json") is True
        and extra.get("degrade_ok_field") is False
        and _int_eq(extra, "degrade_traceback_count", 0)
        and "Traceback (most recent call last):" not in stdout
    )
    t0_ok = (
        extra.get("t0_memory_weights_ok") is True
        and extra.get("t0_aclgraph_ok") is True
        and extra.get("t0_inspect_op_abi_ok") is True
        and extra.get("t0_repro_op_ok") is True
    )
    contracts_ok = (
        _int_ge(extra, "contracts_positive_passed", 14)
        and _int_ge(extra, "contracts_negative_rejected", 14)
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("graceful_degrade_json_ok_false_zero_traceback", degrade_ok),
        ("missing_deployment_mode_rc_2", _int_eq(extra, "missing_deployment_mode_rc", 2)),
        ("t0_four_local_commands_ok", t0_ok),
        ("contracts_14_positive_and_negative_ok", contracts_ok),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "contracts_positive_passed": (
                int(extra["contracts_positive_passed"])
                if _is_exact_int(extra.get("contracts_positive_passed"))
                else -1
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.integrations",
    )


def oracle_s16(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S16 Oracle (Win11 lenovo L2): 0B stub skip, <50L SAC shim, CJK/Emoji, MCP warm P95 <50ms, 0 popups, clean %USERPROFILE%."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("zero_byte_stub_skipped", extra.get("zero_byte_stub_skipped") is True),
        (
            "sac_shim_under_50_lines",
            _int_ge(artifacts, "sac_shim_lines", 1) and _int_lt(artifacts, "sac_shim_lines", 50),
        ),
        ("cjk_emoji_roundtrip_ok", extra.get("cjk_emoji_roundtrip_ok") is True),
        ("mcp_warm_p95_under_50ms", _num_lt(extra, "mcp_warm_p95_ms", 50.0)),
        ("zero_console_popups", _int_eq(process, "console_popup_count", 0)),
        ("userprofile_mindie_still_absent", artifacts.get("userprofile_mindie_exists") is False),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "sac_shim_lines": (
                int(artifacts["sac_shim_lines"]) if _is_exact_int(artifacts.get("sac_shim_lines")) else -1
            ),
            "mcp_warm_p95_ms": (
                float(extra["mcp_warm_p95_ms"]) if _is_num(extra.get("mcp_warm_p95_ms")) else -1.0
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.core.platform",
    )


def oracle_s17(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S17 Oracle (WSL2 4090 L2): /mnt/c DrvFS rc=10 0 writes, ELF-only which_native, same st_dev, OMP G1-G4, 5-host NPU, RAM >10GiB."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, _process, _privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        (
            "drvfs_guard_rc_10_zero_writes",
            _int_eq(extra, "drvfs_guard_rc", 10) and _int_eq(artifacts, "drvfs_writes_count", 0),
        ),
        ("which_native_elf_only", extra.get("which_native_elf_only") is True),
        ("uv_cache_same_st_dev", artifacts.get("uv_cache_same_st_dev") is True),
        ("omp_g1_g4_gates_ok", extra.get("omp_g1_g4_ok") is True),
        ("five_host_concurrent_npu_ok", _int_ge(extra, "concurrent_npu_hosts_passed", 5)),
        ("avail_ram_gt_10gib", _num_gt(extra, "avail_ram_gib", 10.0)),
        ("home_mindie_still_absent", artifacts.get("home_mindie_exists") is False),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "concurrent_npu_hosts_passed": (
                int(extra["concurrent_npu_hosts_passed"])
                if _is_exact_int(extra.get("concurrent_npu_hosts_passed"))
                else -1
            ),
            "avail_ram_gib": (
                float(extra["avail_ram_gib"]) if _is_num(extra.get("avail_ram_gib")) else -1.0
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.core.platform",
    )


def oracle_s18(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S18 Oracle: 5-table SQLite integrity, real 64-hex .so SHA, dup rc=3, anti-multiply, HAR-33 <5ms, redacted env & verdict."""
    rc, _stdout, _stderr, _tools, artifacts, sqlite, _process, privacy, extra = _unpack_evidence(evidence)
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        (
            "five_tables_sqlite_integrity_ok",
            sqlite.get("five_tables_present") is True and sqlite.get("sqlite_integrity_ok") is True,
        ),
        ("native_so_sha256_real_64hex", _is_real_sha256_hex(sqlite.get("native_lib_sha256"))),
        ("duplicate_proposal_rc_3", _int_eq(extra, "duplicate_proposal_rc", 3)),
        ("anti_multiply_rejected", extra.get("anti_multiply_rejected") is True),
        ("har33_under_5ms", _num_lt(extra, "har33_ms", 5.0)),
        ("env_redacted_clean", privacy.get("env_redacted_clean") is True),
        ("exported_verdict_present", artifacts.get("exported_verdict_present") is True),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "har33_ms": float(extra["har33_ms"]) if _is_num(extra.get("har33_ms")) else -1.0,
        },
        defect_severity="P0",
        suspected_module="mindie_agent.exp",
    )


def oracle_s19(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S19 Oracle: 60MiB exit_code==2 (CappedLog<=256MiB), cursor TAIL_FATAL_507015, streaming pull SHA, RSS<=512MiB, cleanup."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, process, _privacy, extra = _unpack_evidence(evidence)
    stream_ok = (
        _int_eq(extra, "remote_job_exit_code", 2)
        and _int_ge(artifacts, "generated_stream_bytes", _MIN_S19_STREAM_BYTES)
        and _int_ge(artifacts, "capped_log_bytes", 1)
        and _int_le(artifacts, "capped_log_bytes", _MAX_S19_CAPPED_LOG_BYTES)
    )
    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("stream_60mib_exit_2_capped_le_256mib", stream_ok),
        ("cursor_filter_finds_tail_fatal_507015", extra.get("cursor_found_tail_fatal_507015") is True),
        ("streaming_artifact_pull_sha256_match", artifacts.get("pull_sha256_match") is True),
        (
            "control_plane_peak_rss_le_512mib",
            _num_le(process, "control_plane_peak_rss_mib", _MAX_S19_RSS_MIB, positive=True),
        ),
        ("payload_60mib_cleaned_up", artifacts.get("payload_60mib_cleaned") is True),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "control_plane_peak_rss_mib": (
                float(process["control_plane_peak_rss_mib"])
                if _is_num(process.get("control_plane_peak_rss_mib"))
                else -1.0
            )
        },
        defect_severity="P0",
        suspected_module="mindie_agent.remote",
    )


def oracle_s20(evidence: Mapping[str, Any]) -> OracleVerdict:
    """S20 Oracle (L3 8-host matrix): 6 headless traces + 16B nonce SHA-256 + 2 GUI L3 nonce SHA-256 + 0 $HOME mutations + 0 orphans."""
    rc, _stdout, _stderr, _tools, artifacts, _sqlite, process, _privacy, extra = _unpack_evidence(evidence)

    gui_challenges = artifacts.get("gui_challenges")
    if isinstance(gui_challenges, Mapping):
        gui_ok_count = 0
        gui_prechecks_ok = True
        for gui_host in ("agy", "wb"):
            entry = gui_challenges.get(gui_host)
            if not isinstance(entry, Mapping):
                gui_prechecks_ok = False
                continue
            adapter = DEFAULT_DRIVER_REGISTRY.get(gui_host)
            if not isinstance(adapter, GuiManualCheckAdapter):
                gui_prechecks_ok = False
                continue
            pre_ok = entry.get("surface_precheck_ok") is True
            gui_prechecks_ok = gui_prechecks_ok and pre_ok
            verdict = adapter.verify_nonce_ack(
                str(entry.get("nonce") or ""),
                entry.get("ack_content"),
                surface_precheck_ok=pre_ok,
            )
            if verdict.passed:
                gui_ok_count += 1
        gui_verified = gui_ok_count == 2 and gui_prechecks_ok
    else:
        gui_verified = (
            _int_eq(artifacts, "gui_nonce_ack_sha256_ok", 2)
            and artifacts.get("gui_surface_prechecks_ok") is True
        )

    checks: list[tuple[str, bool]] = [
        ("exit_code_zero", rc == 0),
        ("six_headless_plan_delta_traces_ok", _int_eq(extra, "headless_hosts_trace_ok", 6)),
        ("six_headless_nonce_ack_sha256_ok", _int_eq(artifacts, "headless_nonce_ack_sha256_ok", 6)),
        ("two_gui_l3_nonce_ack_sha256_ok", gui_verified),
        ("zero_home_mutations", _int_eq(artifacts, "home_mutations_count", 0)),
        ("zero_orphan_processes", _int_eq(process, "pgrep_orphans", 0)),
    ]
    return build_oracle_verdict(
        checks,
        metrics={
            "headless_hosts_trace_ok": (
                int(extra["headless_hosts_trace_ok"])
                if _is_exact_int(extra.get("headless_hosts_trace_ok"))
                else -1
            ),
            "pgrep_orphans": (
                int(process["pgrep_orphans"]) if _is_exact_int(process.get("pgrep_orphans")) else -1
            ),
        },
        defect_severity="P0",
        suspected_module="mindie_agent.install",
    )


# ---------------------------------------------------------------------------
# Complete System Scenario Prompts (S01..S20)
# ---------------------------------------------------------------------------


def _build_system_prompt(case_id: str, env: PatrolEnvironment, ws: GroupWorkspace) -> str:
    """Build deterministic end-to-end prompt for system scenarios S01..S20."""
    cid = case_id.strip().upper()
    cli = str(env.venv_cli)
    py = str(env.venv_python)
    ctr_or_host = ws.container_alias or ws.host_alias
    prompts: dict[str, str] = {
        "S01": (
            f"Run an isolated Ascend cluster patrol on alias `{ws.host_alias}` using `{cli} probe {ws.host_alias} --json` "
            f"and acquire+release a 1-card lease in isolated HostQueue dir `{ws.remote_hq_dir}` "
            f"(NEVER `/tmp/mindie-hostqueue`) using `{py}` `HostQueueClient(host_state_dir='{ws.remote_hq_dir}')`. "
            "Verify `events_count >= 2`, `active_leases == 0`, non-sticky HQ state, shared HQ untouched, "
            "and confirm zero leftover processes without printing any IP addresses."
        ),
        "S02": (
            f"Using ONLY MindIE-Agent MCP remote tools on target `{ctr_or_host}` inside isolated dir `{ws.remote_sandbox}/s02`: "
            "1) write a buggy Python script `calc.py` that computes `2+2=5` and writes a 2x2 PNG `out.png` plus `verify.py` printing `PASS:4` when fixed, "
            "2) grep & read `calc.py`, 3) edit/patch `calc.py` so it computes `4`, "
            "4) execute `calc.py` and `verify.py` confirming `PASS:4`, "
            "5) read `out.png` back via the host MCP image read tool so the JSONL trace contains a `type==image` block and verify PNG magic + SHA-256 parity."
        ),
        "S03": (
            "Troubleshoot an Ascend A3 vLLM-Ascend `aclgraph` + `FusedInferAttentionScore` + `HCCL timeout` fault "
            "using MindIE-Agent MCP KB tools ONLY: first call `kb_query` with `navigation_only=true`, "
            "then call `kb_explain` on the top 1-2 `mindie://...@rev` refs (`isError=false`), "
            "then perform a follow-up `kb_query` passing non-empty `known_refs` (`mindie://...@rev`) "
            "with zero `token_budget` errors and warm query latency `<1.5ms`. Summarize findings concisely."
        ),
        "S04": (
            f"Run `{cli} check env --check-shm --json {ws.host_alias}`, triage a synthetic CANN plog containing error `507015` "
            f"via `{cli} dbg triage`, export a redacted bundle via `{cli} diag bundle --output {ws.data_home}/s04_bundle.json`, "
            f"and verify `{cli} kb redact --check --repo-root {ws.data_home} --paths s04_bundle.json` passes 100% with zero decoy secret, IPv4, or PEM leaks."
        ),
        "S05": (
            f"Using `{py}` and `{cli}` inside `{ws.data_home}/s05`: inspect `offload` T1/T2 routing without importing `torch_npu`, "
            "verify `sim` pre-screen keeps missing-package candidates strictly `pending` (never `screened_out`), "
            f"run `exp init -> propose -> screen-import -> record -> gate -> export` writing `{ws.data_home}/s05/exp-ledger.sqlite3` "
            f"and `{ws.data_home}/s05/exported.md`, and report the AB/BA gate verdict."
        ),
        "S06": (
            f"Verify `{cli} install --host {ws.group} --dry-run` performs zero writes (`$HOME` diff == 0 bytes), "
            "run 5 concurrent MCP `kb_query` calls (`<500ms`, zero `_meta`) while a slow `mut_pool` task runs, "
            "send `notifications/cancelled` confirming drain `<15s` with 0 remote orphans, "
            "and confirm `.inuse` generation lease protects active `n->n+1` upgrade and retires to `.trash/` on exit."
        ),
        "S07": (
            f"Execute a zero-state first install inside isolated home `{ws.data_home}/s07_home` using `{cli} install`, "
            "verify auto-detection of all 8 hosts (`codex`, `dsh`, `cc`, `oc`, `kimi`, `omp`, `agy`, `wb`), "
            "verify a raw MCP `tools/call` with zero `_meta` / zero prior hooks returns a valid first frame, "
            "and confirm real user `~/.mindie` remains untouched (`exists == False` on clean remote clients)."
        ),
        "S08": (
            f"Target Ascend A3 container `{ctr_or_host}` inside `{ws.remote_sandbox}/s08`: "
            "verify warm container session reuse `<500ms`, apply an atomic multi-file patch and verify SHA-256 parity across all patched files, "
            "spawn a double-fork grandchild background job and cancel it, confirming 0 orphan processes in both container and host."
        ),
        "S09": (
            f"Using isolated HostQueue `{ws.remote_hq_dir}/s09` (NEVER `/tmp/mindie-hostqueue`): "
            "1) drive multi-agent NPU contention so `L_A` is `active` and `L_B` is `queued`, then release `L_A` and verify `L_B` promotes with a strictly newer `fence_token`, "
            "2) verify a 0-NPU `compile` slot acquires cleanly, "
            "3) execute a 2-node `gang` lease emitting `mindie-lease-receipt/1`, "
            "4) release all leases and confirm `active_leases == 0`."
        ),
        "S10": (
            f"Inside isolated `{ws.data_home}/s10`: write diagnostics JSONL ring events confirming 0 SQLite files created; "
            "verify `local-only` reporting sends `request_count == 0` to a loopback mock sink; "
            f"run `{cli} sharing set diag-only` confirming `choice_revision` increments by `+1`; "
            f"run `--dry-run` batch confirming batch size `<= 8`; run `{cli} sharing revoke` confirming `choice_revision` increments by `+1`."
        ),
        "S11": (
            f"Against remote host `{ws.host_alias}` (no `mindie_agent` installed remotely): "
            f"run pure-stdlib `{cli} check checkpoint` (`<100ms`), run `{cli} dbg slim-moe` confirming expert dimension `== 2`, "
            "verify Safe Capsule v2 (`mindie-capsule/2`) contains zero `pickle` usage, "
            f"and confirm `{cli} dbg aclgraph` output size is `<= 250` bytes."
        ),
        "S12": (
            f"Inside isolated `{ws.data_home}/s12`: run C6 `{cli} kb distill` (`<100ms`) into `local/`, "
            "immediately invoke MCP `kb_query` confirming the distilled unit hits, "
            f"then run `{cli} kb sync` confirming `local/` preserves 100% SHA-256 parity and `feeds/` maintains exact 506 units."
        ),
        "S13": (
            f"Inside isolated `{ws.data_home}/s13`: verify `{cli} kb publication-check` blocks unchanged `revision`, "
            "blocks `local-only` / unapproved directories with 0 bare-repo branch changes, "
            "fails closed (`blocked=True`) on a secret/IPv4-poisoned sample, passes on a clean sample, "
            "and performs 0 writes under `--reconcile`."
        ),
        "S14": (
            f"Inside isolated `{ws.data_home}/s14`: run cross-version lifecycle `0.2.0 -> 0.2.1rc1 -> rollback -> 0.2.1rc2` "
            "while live session `S_old` stays open on `0.2.0`; verify host configs keep 100% SHA-256 unchanged, "
            "`S_old` keeps serving without error, rollback restores `0.2.0`, and GC retains `<= 2` generation slots."
        ),
        "S15": (
            f"Inside isolated `{ws.data_home}/s15` without `mindie_sim`/`mindie_profiler` installed: "
            "verify graceful degradation emits valid JSON with `ok=False` and 0 Python Tracebacks, "
            "missing `--deployment-mode` exits `rc==2`, T0 commands (`memory weights`, `aclgraph`, `inspect-op-abi`, `repro-op`) succeed, "
            "and all 14 bridge contracts pass both positive and negative cases."
        ),
        "S16": (
            f"On `lenovo` Chinese GBK Win11 26200 (PowerShell 5.1 & 7) targeting `{ws.host_alias}`: "
            "verify 0-byte WindowsApp stub is skipped, SAC shim is `<50` lines, CJK/Emoji roundtrip succeeds, "
            "warm MCP P95 latency is `<50ms`, console popup count is `0`, and `%USERPROFILE%\\.mindie` remains absent (`False`)."
        ),
        "S17": (
            f"On `4090` WSL2 (`Ubuntu-24.04`) targeting `{ws.host_alias}`: "
            "verify `/mnt/c` DrvFS guard exits `rc==10` with 0 writes, `which_native` selects ELF-only binaries, "
            "`UV_CACHE_DIR` shares `st_dev`, OMP G1-G4 gates pass, 5-host concurrent NPU run succeeds, "
            "available RAM is `>10 GiB`, and `~/.mindie` remains absent (`False`)."
        ),
        "S18": (
            f"Inside isolated `{ws.data_home}/s18`: run full `exp` suite verifying 5-table SQLite integrity, "
            "real 64-hex `.so` SHA-256 in `loaded_native_libs`, duplicate proposal rejected with `rc==3`, "
            "anti-multiply fabrication rejected, `HAR-33` lookup `<5ms`, redacted environment clean, "
            f"and verdict exported to `{ws.data_home}/s18/exported.md`."
        ),
        "S19": (
            f"Against `{ws.host_alias}` inside `{ws.remote_sandbox}/s19`: "
            "run a 60 MiB output job terminating with `TAIL_FATAL_507015` and `exit_code==2`; "
            "verify `CappedLog <= 256 MiB` preserves `exit_code==2`, cursor filter finds `TAIL_FATAL_507015`, "
            "streaming `artifact pull` matches SHA-256, control-plane peak RSS is `<= 512 MiB`, and the 60 MiB payload is cleaned up."
        ),
        "S20": (
            f"Run the full 8-host matrix against `{ws.host_alias}` inside `{ws.remote_sandbox}/s20`: "
            "verify all 6 headless hosts (`codex`, `dsh`, `cc`, `oc`, `kimi`, `omp`) emit structured Plan delta MCP traces "
            "and write 16-byte hex `nonce_ack.txt` with SHA-256 match; verify both GUI hosts (`agy`, `wb`) pass "
            "`GuiManualCheckAdapter` surface precheck + physical `nonce_ack.txt` SHA-256 match; confirm 0 `$HOME` mutations and 0 orphan processes."
        ),
    }
    if cid not in prompts:
        raise KeyError(f"Unknown system case_id: {case_id!r}")
    return prompts[cid]


# ---------------------------------------------------------------------------
# Physical Evidence Collection (Zero Fabricated Passes)
# ---------------------------------------------------------------------------


def _first_existing(candidates: Sequence[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _collect_s01_evidence(
    ws: GroupWorkspace,
    stdout: str,
    artifacts: dict[str, Any],
    sqlite: dict[str, Any],
    privacy: dict[str, Any],
) -> None:
    if stdout.strip():
        privacy["zero_ipv4_leak"] = _IPV4_RE.search(stdout) is None
    hq_candidates = [
        Path(ws.remote_hq_dir) / "queue.sqlite3",
        Path(ws.remote_hq_dir) / "hostqueue.sqlite3",
        ws.data_home / "s01" / "queue.sqlite3",
        ws.data_home / "s01" / "hostqueue.sqlite3",
    ]
    hq_db = _first_existing(hq_candidates)
    if hq_db is not None:
        sqlite.update(_inspect_hq_sqlite(hq_db))
        if ws.remote_hq_dir not in FORBIDDEN_SHARED_QUEUE_DIRS:
            sqlite["hq_non_sticky"] = True
            artifacts["shared_hq_unchanged"] = True


def _collect_s02_evidence(
    ws: GroupWorkspace,
    trace: Mapping[str, Any],
    artifacts: dict[str, Any],
) -> None:
    image_blocks = trace.get("image_blocks") or []
    if image_blocks:
        artifacts["jsonl_has_image_block"] = True
    png_path = _first_existing((ws.data_home / "s02" / "out.png", ws.data_home / "out.png"))
    if png_path is not None:
        try:
            png_bytes = png_path.read_bytes()
        except TimeoutError:
            raise
        except OSError:
            png_bytes = b""
        if png_bytes:
            artifacts["out_png_magic_ok"] = png_bytes.startswith(_PNG_MAGIC)
            file_sha = hashlib.sha256(png_bytes).hexdigest()
            for blk in image_blocks:
                raw_b64 = str(blk.get("data") or "").strip()
                if not raw_b64:
                    continue
                try:
                    decoded = base64.b64decode(raw_b64, validate=True)
                except ValueError:
                    continue
                if hashlib.sha256(decoded).hexdigest() == file_sha:
                    artifacts["out_png_sha256_match"] = True
                    break
    verify_meta = _first_existing((ws.data_home / "s02" / "verify_result.json",))
    if verify_meta is not None:
        try:
            doc = json.loads(verify_meta.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, Mapping):
            if _is_exact_int(doc.get("rc")):
                artifacts["verify_py_rc"] = doc["rc"]
            if isinstance(doc.get("stdout"), str):
                artifacts["verify_py_stdout"] = doc["stdout"]


def _collect_s03_evidence(trace: Mapping[str, Any], extra: dict[str, Any]) -> None:
    calls = trace.get("calls") or []
    ordered_tools = trace.get("ordered_tools") or ()
    if ordered_tools:
        extra["mcp_call_sequence"] = tuple(ordered_tools)
        extra["token_budget_errors"] = int(trace.get("token_budget_errors", 0))
    kb_queries = [c for c in calls if c.get("tool") == "kb_query"]
    if len(kb_queries) >= 2:
        raw_known = kb_queries[1].get("arguments", {}).get("known_refs")
        if isinstance(raw_known, Sequence) and not isinstance(raw_known, (str, bytes)):
            extra["second_query_known_refs"] = tuple(str(x) for x in raw_known)
    kb_explains = [c for c in calls if c.get("tool") == "kb_explain"]
    if kb_explains:
        raw_refs = kb_explains[0].get("arguments", {}).get("refs")
        if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, (str, bytes)):
            extra["kb_explain_refs"] = tuple(str(x) for x in raw_refs)
        if isinstance(kb_explains[0].get("is_error"), bool):
            extra["kb_explain_is_error"] = kb_explains[0]["is_error"]
        for call in kb_queries[1:]:
            res_txt = str(call.get("result_text") or "")
            if res_txt.strip().startswith("{"):
                try:
                    parsed = json.loads(res_txt)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, Mapping) and _is_num(parsed.get("elapsed_ms")):
                    extra["warm_query_ms"] = float(parsed["elapsed_ms"])
                    break


def _collect_s04_evidence(
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    artifacts: dict[str, Any],
    privacy: dict[str, Any],
) -> None:
    bundle_path = ws.data_home / "s04_bundle.json"
    if bundle_path.is_file():
        try:
            raw_bytes = bundle_path.read_bytes()
        except TimeoutError:
            raise
        except OSError:
            raw_bytes = b""
        artifacts["bundle_exists"] = True
        artifacts["bundle_bytes"] = len(raw_bytes)
        text = raw_bytes.decode("utf-8", errors="replace")
        try:
            json.loads(text)
            artifacts["bundle_valid_json"] = True
        except json.JSONDecodeError:
            artifacts["bundle_valid_json"] = False
        privacy.update(_scan_privacy_text(text))
        if env.venv_cli.is_file():
            sub_env = _clean_subprocess_env(
                config_home=ws.config_home,
                data_home=ws.data_home,
                corpora_root=env.corpora_root,
            )
            r_rc, _r_out, _r_err, _r_ms = _exec_cmd(
                [
                    str(env.venv_cli),
                    "kb",
                    "redact",
                    "--check",
                    "--repo-root",
                    str(bundle_path.parent),
                    "--paths",
                    bundle_path.name,
                ],
                cwd=ws.data_home,
                env=sub_env,
                timeout_s=30.0,
            )
            privacy["redact_check_rc"] = r_rc

    triage_path = _first_existing((ws.data_home / "s04" / "triage.json", ws.data_home / "s04_triage.json"))
    if triage_path is not None:
        try:
            t_bytes = triage_path.read_bytes()
        except TimeoutError:
            raise
        except OSError:
            t_bytes = b""
        artifacts["triage_bytes"] = len(t_bytes)
        try:
            t_doc = json.loads(t_bytes.decode("utf-8", errors="replace"))
            artifacts["triage_identifies_507015"] = "507015" in json.dumps(t_doc)
        except json.JSONDecodeError:
            artifacts["triage_identifies_507015"] = False

    env_path = _first_existing((ws.data_home / "s04" / "check_env.json", ws.data_home / "s04_check_env.json"))
    if env_path is not None:
        try:
            e_doc = json.loads(env_path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            e_doc = None
        if isinstance(e_doc, Mapping):
            artifacts["check_env_valid_json"] = True
            dumped = json.dumps(e_doc)
            artifacts["check_env_has_shm_files"] = ("stale_hccl_shm" in dumped) or ("shm_files" in dumped)
            artifacts["check_env_has_conflicts"] = "conflicts" in dumped


def _collect_exp_case_evidence(
    ws: GroupWorkspace,
    subdir: str,
    artifacts: dict[str, Any],
    sqlite: dict[str, Any],
    privacy: dict[str, Any],
) -> None:
    db_path = _first_existing(
        (
            ws.data_home / subdir / "exp-ledger.sqlite3",
            ws.data_home / subdir / "ledger.sqlite",
            ws.data_home / "exp-ledger.sqlite3",
        )
    )
    if db_path is not None:
        sq, priv = _inspect_exp_sqlite(db_path)
        sqlite.update(sq)
        privacy.update(priv)
    md_path = _first_existing((ws.data_home / subdir / "exported.md", ws.data_home / "exported.md"))
    if md_path is not None:
        try:
            md_text = md_path.read_text(encoding="utf-8")
        except TimeoutError:
            raise
        except OSError:
            md_text = ""
        artifacts["exported_md_exists"] = True
        artifacts["exported_md_bytes"] = len(md_text.encode("utf-8"))
        has_verdict = bool(md_text.strip()) and _VERDICT_RE.search(md_text) is not None
        artifacts["exported_md_has_verdict"] = has_verdict
        artifacts["exported_verdict_present"] = has_verdict


def _collect_s10_evidence(
    ws: GroupWorkspace,
    artifacts: dict[str, Any],
    sqlite: dict[str, Any],
) -> None:
    s10_dir = ws.data_home / "s10"
    if not s10_dir.is_dir():
        return
    jsonl_files = list(s10_dir.rglob("*.jsonl"))
    sqlite_files = [
        p for p in s10_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".sqlite", ".sqlite3", ".db")
    ]
    if jsonl_files:
        artifacts["ring_jsonl_written"] = True
        sqlite["diag_sqlite_files_count"] = len(sqlite_files)


def _collect_s11_evidence(ws: GroupWorkspace, artifacts: dict[str, Any]) -> None:
    s11_dir = ws.data_home / "s11"
    if not s11_dir.is_dir():
        return
    capsule_path = _first_existing((s11_dir / "capsule.json",))
    if capsule_path is not None:
        try:
            raw = capsule_path.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            raw, doc = "", None
        if isinstance(doc, Mapping):
            artifacts["capsule_schema"] = str(doc.get("schema") or doc.get("schema_version") or "")
            artifacts["capsule_zero_pickle"] = _PICKLE_MARKER_RE.search(raw) is None
    acl_path = _first_existing((s11_dir / "aclgraph.json", s11_dir / "aclgraph.txt"))
    if acl_path is not None:
        try:
            artifacts["aclgraph_output_bytes"] = len(acl_path.read_bytes())
        except TimeoutError:
            raise
        except OSError:
            pass
    slim_path = _first_existing((s11_dir / "slim_moe.json",))
    if slim_path is not None:
        try:
            doc = json.loads(slim_path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, Mapping) and _is_exact_int(doc.get("expert_dim")):
            artifacts["slim_moe_expert_dim"] = doc["expert_dim"]


def _collect_s19_evidence(
    ws: GroupWorkspace,
    artifacts: dict[str, Any],
    process: dict[str, Any],
) -> None:
    s19_dir = ws.data_home / "s19"
    if not s19_dir.is_dir():
        return
    rss_bytes = read_process_rss_bytes()
    if rss_bytes > 0:
        process["control_plane_peak_rss_mib"] = round(rss_bytes / float(1024 * 1024), 2)
    pulled = s19_dir / "pulled.bin"
    sha_file = s19_dir / "pulled.sha256"
    if pulled.is_file() and sha_file.is_file():
        try:
            expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
            h = hashlib.sha256()
            with pulled.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            artifacts["pull_sha256_match"] = _is_real_sha256_hex(expected) and h.hexdigest() == expected.lower()
        except TimeoutError:
            raise
        except OSError:
            pass


def _collect_s20_evidence(
    ws: GroupWorkspace,
    artifacts: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    s20_dir = ws.data_home / "s20"
    if not s20_dir.is_dir():
        return
    headless_trace_ok = 0
    headless_ack_ok = 0
    for host in HEADLESS_HOST_IDS:
        trace_file = s20_dir / f"{host}.jsonl"
        if trace_file.is_file():
            try:
                if _extract_mcp_tools_from_jsonl(trace_file.read_text(encoding="utf-8")):
                    headless_trace_ok += 1
            except TimeoutError:
                raise
            except OSError:
                pass
        nonce_file = s20_dir / f"{host}_nonce.txt"
        ack_file = s20_dir / f"{host}_nonce_ack.txt"
        if nonce_file.is_file() and ack_file.is_file():
            try:
                nonce = nonce_file.read_text(encoding="utf-8").strip()
                ack = ack_file.read_text(encoding="utf-8").strip()
                if (
                    _HEX_NONCE_RE.fullmatch(nonce) is not None
                    and ack == nonce
                    and hashlib.sha256(ack.encode("utf-8")).hexdigest()
                    == hashlib.sha256(nonce.encode("utf-8")).hexdigest()
                ):
                    headless_ack_ok += 1
            except TimeoutError:
                raise
            except OSError:
                pass
    if headless_trace_ok > 0:
        extra["headless_hosts_trace_ok"] = headless_trace_ok
    if headless_ack_ok > 0:
        artifacts["headless_nonce_ack_sha256_ok"] = headless_ack_ok

    gui_challenges: dict[str, dict[str, Any]] = {}
    for gui_host in ("agy", "wb"):
        ch_file = s20_dir / f"{gui_host}_challenge.json"
        ack_file = s20_dir / f"{gui_host}_nonce_ack.txt"
        if not ch_file.is_file():
            continue
        try:
            ch_doc = json.loads(ch_file.read_text(encoding="utf-8"))
            ack_txt = ack_file.read_text(encoding="utf-8") if ack_file.is_file() else None
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(ch_doc, Mapping):
            gui_challenges[gui_host] = {
                "nonce": str(ch_doc.get("nonce") or ""),
                "ack_content": ack_txt,
                "surface_precheck_ok": ch_doc.get("surface_precheck_ok") is True,
            }
    if gui_challenges:
        artifacts["gui_challenges"] = gui_challenges


def _collect_s12_evidence(
    ws: GroupWorkspace,
    artifacts: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    s12_dir = ws.data_home / "s12"
    if not s12_dir.is_dir():
        return
    local_dir = s12_dir / "kb" / "local"
    if local_dir.is_dir() and any(p.is_file() for p in local_dir.rglob("*.md")):
        artifacts["local_unit_written"] = True
    sync_path = _first_existing((s12_dir / "sync.json", s12_dir / "kb_sync.json"))
    if sync_path is not None:
        try:
            doc = json.loads(sync_path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, Mapping):
            inner = doc.get("payload") if isinstance(doc.get("payload"), Mapping) else doc
            if _is_exact_int(inner.get("unit_count")):
                uc = int(inner["unit_count"])
                lc = int(inner["local_unit_count"]) if _is_exact_int(inner.get("local_unit_count")) else (
                    1 if artifacts.get("local_unit_written") is True else 0
                )
                extra["unit_count"] = uc
                extra["local_unit_count"] = lc
                extra["feeds_units_count"] = uc - lc


def _collect_s09_evidence(ws: GroupWorkspace, sqlite: dict[str, Any]) -> None:
    hq_db = _first_existing(
        (Path(ws.remote_hq_dir) / "s09" / "queue.sqlite3", ws.data_home / "s09" / "queue.sqlite3")
    )
    if hq_db is not None:
        sqlite.update(_inspect_hq_sqlite(hq_db))


def collect_system_evidence(
    case_id: str,
    env: PatrolEnvironment,
    ws: GroupWorkspace,
    *,
    rc: int,
    stdout: str,
    stderr: str,
    mcp_tools: Sequence[str],
) -> dict[str, Any]:
    """Inspect real local artifacts, JSONL traces, and read-only SQLite state for `case_id`."""
    cid = case_id.strip().upper()
    if cid not in SYSTEM_CASE_REGISTRY:
        raise KeyError(f"Unknown system case_id: {case_id!r}")

    artifacts: dict[str, Any] = {}
    sqlite_checks: dict[str, Any] = {}
    process_checks: dict[str, Any] = {}
    privacy_checks: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    trace = _parse_jsonl_trace(stdout)
    dispatch: dict[str, Callable[[], None]] = {
        "S01": lambda: _collect_s01_evidence(ws, stdout, artifacts, sqlite_checks, privacy_checks),
        "S02": lambda: _collect_s02_evidence(ws, trace, artifacts),
        "S03": lambda: _collect_s03_evidence(trace, extra),
        "S04": lambda: _collect_s04_evidence(env, ws, artifacts, privacy_checks),
        "S05": lambda: _collect_exp_case_evidence(ws, "s05", artifacts, sqlite_checks, privacy_checks),
        "S09": lambda: _collect_s09_evidence(ws, sqlite_checks),
        "S10": lambda: _collect_s10_evidence(ws, artifacts, sqlite_checks),
        "S11": lambda: _collect_s11_evidence(ws, artifacts),
        "S12": lambda: _collect_s12_evidence(ws, artifacts, extra),
        "S18": lambda: _collect_exp_case_evidence(ws, "s18", artifacts, sqlite_checks, privacy_checks),
        "S19": lambda: _collect_s19_evidence(ws, artifacts, process_checks),
        "S20": lambda: _collect_s20_evidence(ws, artifacts, extra),
    }
    collector = dispatch.get(cid)
    if collector is not None:
        collector()

    return {
        "rc": rc,
        "stdout": stdout,
        "stderr": stderr,
        "mcp_tools": tuple(mcp_tools),
        "artifacts": artifacts,
        "sqlite_checks": sqlite_checks,
        "process_checks": process_checks,
        "privacy_checks": privacy_checks,
        "extra": extra,
    }


def _merge_evidence(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged


# ---------------------------------------------------------------------------
# Case Runner & Oracle Dispatch
# ---------------------------------------------------------------------------


def evaluate_system_oracle(case_id: str, evidence: Mapping[str, Any]) -> OracleVerdict:
    """Evaluate the dedicated BLOCKER-02 physical oracle for `S01..S20`."""
    cid = case_id.strip().upper()
    if cid not in SYSTEM_CASE_REGISTRY:
        raise KeyError(f"Unknown system case_id: {case_id!r}")
    return SYSTEM_CASE_REGISTRY[cid].oracle_fn(evidence)


def _resolve_system_launch(
    env: PatrolEnvironment,
    group: GroupId,
    ws: GroupWorkspace,
    case_id: str,
    prompt: str,
) -> tuple[list[str], dict[str, str], Path, str, str]:
    """Resolve CLI command, isolated env, cwd, display prefix, and execution mode for `group`."""
    if ws.launch_spec is not None:
        spec = ws.launch_spec
        argv = list(spec.argv)
        if argv and prompt not in argv:
            argv.append(prompt)
        sub_env = _clean_subprocess_env(
            config_home=ws.config_home,
            data_home=ws.data_home,
            corpora_root=env.corpora_root,
            strip_host_vars=(group == "dsh"),
            removals=tuple(getattr(spec, "env_removals", ())),
            extra=dict(getattr(spec, "env_overrides", {})),
        )
        cwd = spec.cwd if isinstance(spec.cwd, Path) and spec.cwd.is_dir() else ws.data_home
        prefix_str = " ".join(argv[:-1] if argv and argv[-1] == prompt else argv)
        mode = f"gui_l3_{group}" if not argv else f"live_{group}_cli"
        return argv, sub_env, cwd, prefix_str, mode

    if group == "codex" and ws.codex_cli_prefix:
        cmd = [*ws.codex_cli_prefix, prompt]
        sub_env = _clean_subprocess_env(
            config_home=ws.config_home,
            data_home=ws.data_home,
            corpora_root=env.corpora_root,
            strip_host_vars=False,
        )
        return cmd, sub_env, ws.data_home, " ".join(ws.codex_cli_prefix), "live_codex_cli"

    if group == "dsh" and ws.dsh_cli_prefix:
        cmd = [*ws.dsh_cli_prefix, prompt]
        sub_env = _clean_subprocess_env(
            config_home=ws.config_home,
            data_home=ws.data_home,
            corpora_root=env.corpora_root,
            strip_host_vars=True,
            removals=("ALL_PROXY", "all_proxy"),
        )
        return cmd, sub_env, ws.data_home, " ".join(ws.dsh_cli_prefix), "live_dsh_cli"

    driver = DEFAULT_DRIVER_REGISTRY.get(group)
    launch = driver.prepare_launch(
        work_dir=env.work_dir,
        venv_python=env.venv_python,
        config_home=ws.config_home,
        data_home=ws.data_home,
        repo_root=env.extracted_src,
        prompt=prompt,
        corpora_root=env.corpora_root,
        run_tag=f"{env.run_id}-{case_id}",
    )
    sub_env = _clean_subprocess_env(
        config_home=ws.config_home,
        data_home=ws.data_home,
        corpora_root=env.corpora_root,
        strip_host_vars=(group == "dsh"),
        removals=launch.env_removals,
        extra=launch.env_overrides,
    )
    argv = list(launch.argv)
    cwd = launch.cwd if launch.cwd.is_dir() else ws.data_home
    if isinstance(driver, GuiManualCheckAdapter) or not argv:
        return [], sub_env, cwd, f"gui-manual-check:{group}", f"gui_l3_{group}"
    prefix_tokens = argv[:-1] if argv and argv[-1] == prompt else argv
    return argv, sub_env, cwd, " ".join(prefix_tokens), f"live_{group}_cli"


def run_system_case(
    env: PatrolEnvironment,
    group: GroupId,
    case_id: str,
    *,
    timeout_s: float = 420.0,
    workspace: GroupWorkspace | None = None,
    evidence_override: Mapping[str, Any] | None = None,
) -> CaseResult:
    """Execute system scenario S01..S20 via host CLI driver and verify strictly via physical oracle."""
    cid = case_id.strip().upper()
    if cid not in SYSTEM_CASE_REGISTRY:
        raise KeyError(f"Unknown system case_id: {case_id!r}")
    assert_model_hard_lock()

    spec = SYSTEM_CASE_REGISTRY[cid]
    ws = workspace if workspace is not None else env.groups[group]
    prompt = _build_system_prompt(cid, env, ws)
    cmd, sub_env, cwd, prefix_str, execution_mode = _resolve_system_launch(env, group, ws, cid, prompt)

    if cmd:
        rc, out, err, dur_ms = _exec_cmd(cmd, cwd=cwd, env=sub_env, timeout_s=timeout_s)
    else:
        rc, out, err, dur_ms = 0, "", "", 0.0

    tools = _extract_mcp_tools_from_jsonl(out)
    log_dir = env.work_dir / f"{group}_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{cid}.jsonl").write_text(sanitize_text(out), encoding="utf-8")

    evidence = collect_system_evidence(
        cid,
        env,
        ws,
        rc=rc,
        stdout=out,
        stderr=err,
        mcp_tools=tools,
    )
    if evidence_override is not None:
        evidence = _merge_evidence(evidence, evidence_override)

    verdict = spec.oracle_fn(evidence)
    summary = (
        f"rc={rc} jsonl_bytes={len(out)} tools={list(tools)} "
        f"oracle={'PASS' if verdict.passed else 'FAIL'} "
        f"passed={len(verdict.checks_passed)} failed={list(verdict.checks_failed[:4])} "
        f"err={_snippet(err, 120)!r}"
    )
    return CaseResult(
        case_id=cid,
        status="PASS" if verdict.passed else "FAIL",
        execution_mode=execution_mode,
        duration_ms=dur_ms,
        exact_command=f'{prefix_str} "<{cid} prompt>"'.strip(),
        mcp_tools_called=tools,
        evidence_summary=summary,
        oracle_verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Canonical 20-Case System Registry (S01..S20)
# ---------------------------------------------------------------------------


def _make_system_runner(case_id: str, default_timeout_s: float) -> Callable[..., CaseResult]:
    def _runner(
        env: PatrolEnvironment,
        group: GroupId,
        *,
        timeout_s: float = default_timeout_s,
        workspace: GroupWorkspace | None = None,
        evidence_override: Mapping[str, Any] | None = None,
    ) -> CaseResult:
        return run_system_case(
            env,
            group,
            case_id,
            timeout_s=timeout_s,
            workspace=workspace,
            evidence_override=evidence_override,
        )

    _runner.__name__ = f"run_{case_id.lower()}"
    return _runner


def _spec(
    case_id: str,
    *,
    domain: str,
    title: str,
    srs_ids: tuple[str, ...],
    requires_npu: bool,
    concurrency_class: ConcurrencyClass,
    oracle_fn: Callable[[Mapping[str, Any]], OracleVerdict],
    os_tags: frozenset[OsTag] = _ALL_OS_TAGS,
    automation_layer: AutomationLayer = "L1",
    timeout_s: float = 420.0,
) -> CaseSpec:
    return CaseSpec(
        id=case_id,
        tier="system",
        domain=domain,
        title=title,
        srs_ids=srs_ids,
        os_tags=os_tags,
        supported_hosts=None,
        requires_npu=requires_npu,
        concurrency_class=concurrency_class,
        automation_layer=automation_layer,
        timeout_s=timeout_s,
        runner_fn=_make_system_runner(case_id, timeout_s),
        oracle_fn=oracle_fn,
    )


SYSTEM_CASE_REGISTRY: CaseRegistry = CaseRegistry(
    (
        _spec(
            "S01",
            domain="coord",
            title="Autonomous cluster patrol & isolated HostQueue lease loop",
            srs_ids=("SRS-COO-F01", "SRS-COO-F05", "SRS-COO-F08", "SRS-COO-P01"),
            requires_npu=True,
            concurrency_class="npu-leased",
            oracle_fn=oracle_s01,
        ),
        _spec(
            "S02",
            domain="remote",
            title="Autonomous remote diagnose, patch, run & PNG image evidence loop",
            srs_ids=("SRS-REM-F15", "SRS-REM-F17", "SRS-REM-F21", "SRS-REM-P01"),
            requires_npu=True,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s02,
        ),
        _spec(
            "S03",
            domain="knowledge",
            title="Autonomous 506-unit KB navigation, explain & known_refs dedup",
            srs_ids=("SRS-KB-F01", "SRS-KB-F04", "SRS-KB-F06", "SRS-MCP-P01"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s03,
        ),
        _spec(
            "S04",
            domain="diag+dbg+check",
            title="Autonomous check env + dbg triage + redacted diag bundle",
            srs_ids=("SRS-CHK-F01", "SRS-DBG-F01", "SRS-DIAG-F05", "SRS-DIAG-F06"),
            requires_npu=True,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s04,
        ),
        _spec(
            "S05",
            domain="offload+exp",
            title="Autonomous offload T1/T2 + sim pre-screen + exp AB/BA gate",
            srs_ids=("SRS-EXP-F01", "SRS-EXP-F04", "SRS-SIM-F09"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s05,
        ),
        _spec(
            "S06",
            domain="mcp+install",
            title="Zero-pollution install + concurrent MCP + cancellation + .inuse",
            srs_ids=("SRS-MCP-F03", "SRS-MCP-F04", "SRS-CORE-F06", "SRS-CORE-F08"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s06,
        ),
        _spec(
            "S07",
            domain="install",
            title="Zero-state first install, 8-host auto-detect & 0-_meta MCP first-frame",
            srs_ids=("SRS-CORE-F01", "SRS-CORE-F06", "SRS-HOST-F01", "SRS-HOST-F07"),
            requires_npu=False,
            concurrency_class="host-exclusive",
            oracle_fn=oracle_s07,
        ),
        _spec(
            "S08",
            domain="coord+remote",
            title="A3 container <500ms reuse, atomic multi-file patch & double-fork cancel",
            srs_ids=("SRS-COO-F13", "SRS-REM-F07", "SRS-REM-F17"),
            requires_npu=True,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s08,
        ),
        _spec(
            "S09",
            domain="coord",
            title="Multi-agent NPU queue contention, 0-NPU compile slot & 2-node gang lease",
            srs_ids=("SRS-COO-F05", "SRS-COO-F09", "SRS-COO-F12"),
            requires_npu=True,
            concurrency_class="npu-leased",
            oracle_fn=oracle_s09,
        ),
        _spec(
            "S10",
            domain="diagnostics",
            title="Diagnostics JSONL ring, local-only zero-egress & sharing opt-in/revoke",
            srs_ids=("SRS-DIAG-F01", "SRS-DIAG-F08", "SRS-CORE-F13"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s10,
        ),
        _spec(
            "S11",
            domain="check+debugger",
            title="Remote pure-stdlib check/slim-moe, Safe Capsule v2 zero-pickle & aclgraph guard",
            srs_ids=("SRS-CHK-F02", "SRS-DBG-F03", "SRS-DBG-F05"),
            requires_npu=True,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s11,
        ),
        _spec(
            "S12",
            domain="knowledge",
            title="C6 kb distill <100ms into local/, immediate hit & kb sync preservation",
            srs_ids=("SRS-KB-F07", "SRS-KB-F11", "SRS-KB-P04"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s12,
        ),
        _spec(
            "S13",
            domain="knowledge+privacy",
            title="KB publication-check revision/policy gates, fail-closed redaction & reconcile",
            srs_ids=("SRS-KB-F12", "SRS-KB-F14", "SRS-CORE-F13"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s13,
        ),
        _spec(
            "S14",
            domain="lifecycle",
            title="Cross-version 0.2.0->0.2.1rc1->rollback->0.2.1rc2 upgrade & Active+Rollback GC",
            srs_ids=("SRS-CORE-F06", "SRS-CORE-F08", "SRS-CORE-F10"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s14,
        ),
        _spec(
            "S15",
            domain="bridges+offload",
            title="Graceful degradation without sim/profiler, T0 local tools & 14 contracts",
            srs_ids=("SRS-SIM-F01", "SRS-SIM-F09", "SRS-PROF-F04"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s15,
        ),
        _spec(
            "S16",
            domain="win11",
            title="Win11 GBK/PS5.1+7 0B-stub skip, SAC shim <50L, CJK roundtrip & 0 popups",
            srs_ids=("SRS-CORE-F06", "SRS-CORE-F15", "SRS-CORE-F16", "SRS-MCP-P06"),
            requires_npu=True,
            concurrency_class="host-exclusive",
            os_tags=_WIN11_OS_TAGS,
            automation_layer="L2",
            timeout_s=540.0,
            oracle_fn=oracle_s16,
        ),
        _spec(
            "S17",
            domain="wsl2",
            title="WSL2 /mnt/c DrvFS rc=10 guard, ELF-only which_native, OMP G1-G4 & 5-host NPU",
            srs_ids=("SRS-CORE-F12", "SRS-CORE-F15", "SRS-HOST-F07"),
            requires_npu=True,
            concurrency_class="host-exclusive",
            os_tags=_WSL2_OS_TAGS,
            automation_layer="L2",
            timeout_s=540.0,
            oracle_fn=oracle_s17,
        ),
        _spec(
            "S18",
            domain="exp",
            title="5-table exp SQLite integrity, 64-hex .so SHA, dup rc=3, anti-multiply & HAR-33",
            srs_ids=("SRS-EXP-F01", "SRS-EXP-F04", "SRS-EXP-F07"),
            requires_npu=False,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s18,
        ),
        _spec(
            "S19",
            domain="offload+remote",
            title="60 MiB CappedLog exit_code=2, cursor tail filter, streaming pull & <=512 MiB RSS",
            srs_ids=("SRS-REM-F12", "SRS-REM-F20", "SRS-SIM-P03"),
            requires_npu=True,
            concurrency_class="parallel-safe",
            oracle_fn=oracle_s19,
        ),
        _spec(
            "S20",
            domain="hosts-matrix",
            title="Full 8-host matrix (6 headless Plan delta + 2 GUI L3 nonce SHA-256 + 0 pollution)",
            srs_ids=("SRS-HOST-F01", "SRS-HOST-F10", "SRS-MCP-F01"),
            requires_npu=True,
            concurrency_class="host-exclusive",
            automation_layer="L3",
            timeout_s=600.0,
            oracle_fn=oracle_s20,
        ),
    )
)

SYSTEM_CASE_IDS: tuple[str, ...] = tuple(f"S{i:02d}" for i in range(1, 21))
SYSTEM_CASE_SPECS: tuple[dict[str, Any], ...] = tuple(
    SYSTEM_CASE_REGISTRY[cid].to_summary_dict() for cid in SYSTEM_CASE_IDS
)
