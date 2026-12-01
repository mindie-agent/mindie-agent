#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] 7th CI AST gate: ban silent exception suppression & fake-green state returns (`DFX001-005` + `RTA-11`).

[Invariants]
- Pure Python stdlib AST + comment scanner (<0.3s, zero external deps, zero disk writes).
- Enforces DFX001..DFX005 with all 6 RTA-11 anti-bypass hardening checks:
  1. Recursive CFG `_always_terminates_with_raise_or_exit(stmts)` catches `if cond: raise; return {}`.
  2. Rejects falsy RHS error assignments (`last_error = None`, `degraded = False`, `errors = []`).
  3. Catches fake-green returns/constructions in ast.Dict, ast.Call keywords, AND ast.Tuple first elements.
  4. Rejects fake `"degraded": False` or empty `degraded_reasons=[]`; allows only AST-proven P4.1
     `attach_receipt_warning`/`receipt_unconfirmed=True` or `degraded=True` + non-empty `degraded_reasons`.
  5. Tracks aliased `contextlib.suppress` imports (`from contextlib import suppress as sup`, etc.).
  6. Validates `# dfx-allow: <category> (<reason >= 8 chars>)`, enforces double path/function blacklists,
     flags stale allows (`DFX-STALE-ALLOW`), and locks `MAX_DFX_ALLOW_ANNOTATIONS = 30` ratchet.
[Timeouts & Locks] Pure read-only static scan (<0.3s).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

MAX_DFX_ALLOW_ANNOTATIONS: int = 30

ALLOWED_DFX_CATEGORIES: frozenset[str] = frozenset(
    {
        "best-effort-cleanup",
        "diagnostic-sink-isolation",
        "best-effort-cache-read",
    }
)

FORBIDDEN_ALLOW_PATHS: tuple[str, ...] = (
    "install/hosts.py",
    "coord/machines.py",
    "remote/auth.py",
    "scheduler.py",
    "va_profiles.py",
    "storage_locks.py",
    "sql.py",
)

FORBIDDEN_ALLOW_FN_TOKENS: tuple[str, ...] = (
    "verify_",
    "_check_command_health",
    "upsert_",
    "store_",
    "write_",
    "flush_ledger",
    "persist_",
    "exclusive_lock",
    "_minimum_request_fits",
    "_supports_structural_draft",
    "string_ids_map",
    "predict",
    "evaluate_",
    "run_doctor",
)

_WRITE_CALL_TOKENS: tuple[str, ...] = (
    "write",
    "atomic_write",
    "persist",
    "upsert",
    "save_",
    "commit",
    "unlink",
    "remove",
)

_HEALTH_VALID_FN_TOKENS: tuple[str, ...] = (
    "fits",
    "support",
    "health",
    "valid",
    "verify",
    "ready",
    "check",
)

_FAKE_GREEN_STRINGS: frozenset[str] = frozenset(
    {"healthy", "active", "ok", "succeeded", "completed", "modeled", "passed"}
)
_FAKE_GREEN_BOOL_KEYS: frozenset[str] = frozenset(
    {"ok", "valid", "locked", "healthy", "passed", "ready", "supported"}
)
_FAKE_GREEN_STATUS_KEYS: frozenset[str] = frozenset(
    {"status", "state", "outcome", "verdict", "result", "health"}
)
_FAKE_GREEN_ENUM_ATTRS: frozenset[str] = frozenset(
    {"SUCCEEDED", "COMPLETED", "OK", "HEALTHY", "ACTIVE", "PASSED"}
)

_REPORTING_CALL_NAMES: frozenset[str] = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "exception",
        "critical",
        "log",
        "_warn_once",
        "record_failure",
        "record_degraded",
        "record_trace_event",
        "record_event",
        "emit_error_result",
        "emit_tool_result",
        "adapt_error",
        "_emit_error",
        "_emit_startup_error",
        "attach_receipt_warning",
        "attach_degraded_reason",
        "set_exception",
        "print_exc",
        "format_exc",
        "on_error",
        "append_warning",
        "add_warning",
        "mark_failed",
        "fail",
    }
)

_ERROR_VAR_TOKENS: tuple[str, ...] = (
    "err",
    "error",
    "exc",
    "fail",
    "warn",
    "degrad",
    "reason",
    "problem",
    "fault",
    "corrupt",
    "violation",
    "timeout",
    "timed_out",
    "unconfirmed",
    "broken",
    "invalid",
    "issue",
    "alert",
)

_EXPLICIT_ERROR_CTORS: tuple[str, ...] = (
    "error",
    "fault",
    "warning",
    "degraded",
    "repair",
    "hint",
    "corrupt",
    "summary",
    "result",
    "outcome",
    "verdict",
    "report",
    "receipt",
    "decision",
    "envelope",
    "response",
    "check",
    "status",
    "probe",
)

_DFX_ALLOW_MARKER_RE = re.compile(r"#\s*dfx-allow\b", re.IGNORECASE)
_DFX_ALLOW_VALID_RE = re.compile(r"#\s*dfx-allow:\s*([a-z0-9-]+)\s*\(([^()]+)\)")

_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_falsy_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value in (None, False, 0, 0.0, "", b"")
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) == 0
    if isinstance(node, ast.Dict):
        return len(node.keys) == 0
    return False


def _is_empty_container_or_none(node: ast.AST | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return node.value in (None, "", 0, False, True)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) == 0
    if isinstance(node, ast.Dict):
        return len(node.keys) == 0
    return False


def _is_nonzero_exit_call(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    dotted = _dotted_name(stmt.value.func)
    if dotted not in ("sys.exit", "os._exit", "exit"):
        return False
    if not stmt.value.args:
        return False
    arg0 = stmt.value.args[0]
    return not (isinstance(arg0, ast.Constant) and arg0.value in (0, None))


def _always_terminates_with_raise_or_exit(stmts: list[ast.stmt]) -> bool:
    """RTA-11 #1: CFG check proving EVERY path through `stmts` terminates in raise or non-zero exit."""
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return True
        if _is_nonzero_exit_call(stmt):
            return True
        if isinstance(stmt, ast.Return):
            return False
        if isinstance(stmt, ast.If):
            if (
                stmt.orelse
                and _always_terminates_with_raise_or_exit(stmt.body)
                and _always_terminates_with_raise_or_exit(stmt.orelse)
            ):
                return True
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            if _always_terminates_with_raise_or_exit(stmt.body):
                return True
        elif isinstance(stmt, _TRY_NODES):
            if stmt.finalbody and _always_terminates_with_raise_or_exit(stmt.finalbody):
                return True
            body_done = _always_terminates_with_raise_or_exit(stmt.body) or (
                bool(stmt.orelse) and _always_terminates_with_raise_or_exit(stmt.orelse)
            )
            if body_done and all(_always_terminates_with_raise_or_exit(h.body) for h in stmt.handlers):
                return True
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            has_wildcard = any(
                isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None
                for c in stmt.cases
            )
            if has_wildcard and all(_always_terminates_with_raise_or_exit(c.body) for c in stmt.cases):
                return True
    return False


def _has_explicit_logging_or_reporting(stmts: list[ast.stmt]) -> bool:
    for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            dotted = _dotted_name(node.func)
            if name in _REPORTING_CALL_NAMES:
                return True
            if dotted.endswith(("stderr.write", "err.write", "diagnostic_err.write")):
                return True
            if name == "print":
                for kw in node.keywords:
                    if kw.arg == "file" and "stderr" in _dotted_name(kw.value):
                        return True
            if any(tok in name.lower() for tok in ("record_fail", "record_degrad", "emit_err", "log_err", "report_err", "warn")):
                return True
            if name in ("append", "add", "extend") and isinstance(node.func, ast.Attribute):
                target_low = _dotted_name(node.func.value).lower()
                if any(tok in target_low for tok in _ERROR_VAR_TOKENS):
                    return True
    return False


def _has_non_falsy_error_recording(stmts: list[ast.stmt], exc_var: str | None) -> bool:
    """RTA-11 #2: Accept recording real error state; reject falsy RHS like `last_error = None` / `degraded = False`."""
    for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if isinstance(node, ast.Assign):
            if _is_falsy_literal(node.value):
                continue
            for tgt in node.targets:
                tgt_name = _dotted_name(tgt).lower()
                if isinstance(tgt, ast.Subscript):
                    tgt_name = _dotted_name(tgt.value).lower()
                    if isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                        tgt_name = f"{tgt_name}.{tgt.slice.value.lower()}"
                if any(tok in tgt_name for tok in _ERROR_VAR_TOKENS):
                    return True
                if exc_var and any(isinstance(n, ast.Name) and n.id == exc_var for n in ast.walk(node.value)):
                    return True
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if _is_falsy_literal(node.value):
                continue
            if any(tok in _dotted_name(node.target).lower() for tok in _ERROR_VAR_TOKENS):
                return True
    return False


def _expr_is_explicit_error_or_corrupt_return(expr: ast.AST | None, exc_var: str | None) -> bool:
    if _is_empty_container_or_none(expr):
        return False
    assert expr is not None
    if isinstance(expr, ast.Constant):
        if isinstance(expr.value, int) and not isinstance(expr.value, bool):
            return expr.value != 0
        if isinstance(expr.value, str):
            low = expr.value.lower()
            return any(tok in low for tok in ("error", "fail", "corrupt", "timeout", "invalid", "unavailable"))
        return False
    if isinstance(expr, ast.Tuple):
        if expr.elts and isinstance(expr.elts[0], ast.Constant) and isinstance(expr.elts[0].value, str):
            first = expr.elts[0].value.lower()
            if first in _FAKE_GREEN_STRINGS:
                return False
            if any(tok in first for tok in ("corrupt", "err", "fail", "timeout", "invalid", "degrad", "unavail")):
                return True
        if exc_var and any(isinstance(n, ast.Name) and n.id == exc_var for n in ast.walk(expr)):
            return True
        return any(isinstance(e, ast.Constant) and e.value is False for e in expr.elts)
    if isinstance(expr, ast.Dict):
        for k, v in zip(expr.keys, expr.values, strict=False):
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                kl = k.value.lower()
                if kl in ("ok", "valid", "healthy") and isinstance(v, ast.Constant) and v.value is False:
                    return True
                if kl in ("error", "error_code", "corrupt", "corrupted", "parse_error", "original_error", "degraded", "timeout", "timed_out") and not _is_falsy_literal(v):
                    return True
        return False
    if isinstance(expr, ast.Call):
        cname = _call_name(expr).lower()
        if any(tok in cname for tok in _EXPLICIT_ERROR_CTORS):
            return True
        if exc_var and any(isinstance(n, ast.Name) and n.id == exc_var for n in ast.walk(expr)):
            return True
    return bool(exc_var and any(isinstance(n, ast.Name) and n.id == exc_var for n in ast.walk(expr)))


def _handler_returns_explicit_error(stmts: list[ast.stmt], exc_var: str | None) -> bool:
    returns = [n for n in ast.walk(ast.Module(body=stmts, type_ignores=[])) if isinstance(n, ast.Return)]
    if not returns:
        return False
    # Every return in handler must carry explicit error/corrupt info (prevents `if x: return err; return {}`).
    return all(_expr_is_explicit_error_or_corrupt_return(r.value, exc_var) for r in returns)


def _handler_has_proven_p41_or_degraded(stmts: list[ast.stmt]) -> bool:
    """RTA-11 #4: Statically prove P4.1 receipt warning OR literal degraded=True + non-empty degraded_reasons."""
    mod = ast.Module(body=stmts, type_ignores=[])
    degraded_true = False
    reasons_nonempty = False

    for node in ast.walk(mod):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ("attach_receipt_warning", "attach_degraded_reason", "record_degraded"):
                return True
            for kw in node.keywords:
                if kw.arg == "receipt_unconfirmed" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    return True
                if kw.arg == "degraded" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    degraded_true = True
                if kw.arg == "degraded_reasons" and not _is_falsy_literal(kw.value):
                    reasons_nonempty = True
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=False):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    continue
                if k.value == "receipt_unconfirmed" and isinstance(v, ast.Constant) and v.value is True:
                    return True
                if k.value == "degraded" and isinstance(v, ast.Constant) and v.value is True:
                    degraded_true = True
                if k.value == "degraded_reasons" and not _is_falsy_literal(v):
                    reasons_nonempty = True
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                tn = _dotted_name(tgt)
                if tn.endswith("receipt_unconfirmed") and isinstance(node.value, ast.Constant) and node.value.value is True:
                    return True
                if tn.endswith("degraded") and isinstance(node.value, ast.Constant) and node.value.value is True:
                    degraded_true = True
                if tn.endswith("degraded_reasons") and not _is_falsy_literal(node.value):
                    reasons_nonempty = True
    return degraded_true and reasons_nonempty


def _detect_fake_green_in_handler(stmts: list[ast.stmt], enclosing_fn: str) -> str | None:
    """RTA-11 #3/#4: Detect fake-green dicts/tuples/kwargs or optimistic `return True` in validation/health functions."""
    mod = ast.Module(body=stmts, type_ignores=[])
    fn_low = enclosing_fn.lower()
    is_check_fn = any(tok in fn_low for tok in _HEALTH_VALID_FN_TOKENS)

    # Optimistic `return True` in validation/feasibility/health functions is unconditionally banned
    if is_check_fn:
        for node in ast.walk(mod):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and node.value.value is True:
                return "optimistic `return True` in validation/health function"

    if _handler_has_proven_p41_or_degraded(stmts):
        return None

    for node in ast.walk(mod):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=False):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    continue
                kl = k.value.lower()
                if kl in _FAKE_GREEN_STATUS_KEYS and isinstance(v, ast.Constant) and isinstance(v.value, str) and v.value.lower() in _FAKE_GREEN_STRINGS:
                    return f"fake-green dict {{{k.value!r}: {v.value!r}}} without P4.1/degraded proof"
                if kl in _FAKE_GREEN_BOOL_KEYS and isinstance(v, ast.Constant) and v.value is True:
                    return f"fake-green dict {{{k.value!r}: True}} without P4.1/degraded proof"
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if not kw.arg:
                    continue
                al = kw.arg.lower()
                if al in _FAKE_GREEN_STATUS_KEYS:
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and kw.value.value.lower() in _FAKE_GREEN_STRINGS:
                        return f"fake-green keyword {kw.arg}={kw.value.value!r}"
                    if isinstance(kw.value, ast.Attribute) and kw.value.attr in _FAKE_GREEN_ENUM_ATTRS:
                        return f"fake-green keyword {kw.arg}={_dotted_name(kw.value)}"
                if al in _FAKE_GREEN_BOOL_KEYS and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    return f"fake-green keyword {kw.arg}=True"
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and node.value.elts:
            first = node.value.elts[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.lower() in _FAKE_GREEN_STRINGS:
                return f"fake-green tuple return ({first.value!r}, ...)"
    return None


def _handler_exception_names(exc_type: ast.AST | None, aliases: dict[str, str]) -> set[str]:
    if exc_type is None:
        return {"<bare>"}
    if isinstance(exc_type, ast.Tuple):
        out: set[str] = set()
        for elt in exc_type.elts:
            out.update(_handler_exception_names(elt, aliases))
        return out
    dotted = _dotted_name(exc_type)
    resolved = aliases.get(dotted, dotted)
    parts = resolved.split(".")
    names = {resolved, parts[-1]}
    return names


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], set[str], set[str]]:
    """Map imported aliases; return (exc_aliases, suppress_direct_names, contextlib_mod_names)."""
    exc_aliases: dict[str, str] = {}
    suppress_names: set[str] = {"suppress"}
    contextlib_mods: set[str] = {"contextlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                as_name = alias.asname or alias.name
                exc_aliases[as_name] = alias.name
                if alias.name == "contextlib":
                    contextlib_mods.add(as_name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                as_name = alias.asname or alias.name
                full = f"{node.module}.{alias.name}"
                exc_aliases[as_name] = full
                if node.module == "contextlib" and alias.name == "suppress":
                    suppress_names.add(as_name)
    return exc_aliases, suppress_names, contextlib_mods


def _is_suppress_call(call: ast.Call, suppress_names: set[str], contextlib_mods: set[str]) -> bool:
    if isinstance(call.func, ast.Name):
        return call.func.id in suppress_names
    if isinstance(call.func, ast.Attribute) and call.func.attr == "suppress":
        return _dotted_name(call.func.value) in contextlib_mods
    return False


def _fn_has_write_call(fn_node: ast.AST | None) -> bool:
    if fn_node is None:
        return False
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            low = _call_name(node).lower()
            if any(tok in low for tok in _WRITE_CALL_TOKENS):
                return True
    return False


def _is_forbidden_allow_target(rel: str, fn_name: str, fn_node: ast.AST | None, category: str) -> str | None:
    norm_rel = rel.replace("\\", "/")
    if category == "best-effort-cache-read" and _fn_has_write_call(fn_node):
        return "best-effort-cache-read is forbidden inside functions performing writes/persistence"
    for bad_path in FORBIDDEN_ALLOW_PATHS:
        if norm_rel.endswith(bad_path):
            if bad_path == "remote/auth.py" and not _fn_has_write_call(fn_node):
                continue
            return f"path `{bad_path}` is in FORBIDDEN_ALLOW_PATHS"
    for tok in FORBIDDEN_ALLOW_FN_TOKENS:
        if tok in fn_name:
            return f"function `{fn_name}` matches FORBIDDEN_ALLOW_FN_TOKENS (`{tok}`)"
    return None


def _find_dfx_allow(lines: list[str], lineno: int) -> tuple[int | None, str | None, str | None, str | None]:
    """Check lineno and lineno-1 for `# dfx-allow`. Returns (comment_line, category, reason, err_code)."""
    for candidate_ln in (lineno, lineno - 1):
        if candidate_ln < 1 or candidate_ln > len(lines):
            continue
        text = lines[candidate_ln - 1]
        if not _DFX_ALLOW_MARKER_RE.search(text):
            continue
        m = _DFX_ALLOW_VALID_RE.search(text)
        if not m:
            return candidate_ln, None, None, "DFX-BAD-ALLOW: malformed `# dfx-allow: <category> (<reason >= 8 chars>)`"
        cat = m.group(1).strip()
        reason = m.group(2).strip()
        if cat not in ALLOWED_DFX_CATEGORIES:
            return candidate_ln, cat, reason, f"DFX-BAD-ALLOW: unknown category `{cat}` (allowed: {sorted(ALLOWED_DFX_CATEGORIES)})"
        if len(reason) < 8:
            return candidate_ln, cat, reason, f"DFX-BAD-ALLOW: reason too short ({len(reason)} < 8 chars)"
        return candidate_ln, cat, reason, None
    return None, None, None, None


def scan_source_with_stats(source: str, rel: str) -> tuple[list[str], int]:
    """AST-scan Python source text; return (violations, valid_dfx_allow_count)."""
    tree = ast.parse(source, filename=rel)
    lines = source.splitlines()
    exc_aliases, suppress_names, contextlib_mods = _collect_import_aliases(tree)

    violations: list[tuple[int, str]] = []
    used_allow_lines: set[int] = set()
    valid_allow_count = 0

    def _visit(node: ast.AST, fn_name: str, fn_node: ast.AST | None) -> None:
        nonlocal valid_allow_count
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = node.name
            fn_node = node

        if isinstance(node, ast.ExceptHandler):
            exc_names = _handler_exception_names(node.type, exc_aliases)
            exc_var = node.name
            terminates = _always_terminates_with_raise_or_exit(node.body)
            logs = _has_explicit_logging_or_reporting(node.body)
            records = _has_non_falsy_error_recording(node.body, exc_var)
            returns_err = _handler_returns_explicit_error(node.body, exc_var)

            handler_hits: list[tuple[str, bool]] = []  # (message, allow_permitted)

            # DFX002: fake-green state return or optimistic return True (never allow optimistic return True)
            fake_green = _detect_fake_green_in_handler(node.body, fn_name)
            if fake_green is not None:
                allow_ok = "optimistic `return True`" not in fake_green
                handler_hits.append((f"DFX002: {fake_green}", allow_ok))

            # DFX001: bare except or broad Exception/BaseException without unconditional termination/logging/error return
            is_broad = bool(exc_names & {"<bare>", "Exception", "BaseException"})
            if is_broad and not (terminates or logs or records or returns_err):
                handler_hits.append(("DFX001: broad/bare except silently suppresses failure", True))

            # DFX004: JSONDecodeError / sqlite3 error silent swallow
            is_json_sql = bool(
                exc_names
                & {
                    "JSONDecodeError",
                    "json.JSONDecodeError",
                    "sqlite3.Error",
                    "sqlite3.DatabaseError",
                    "sqlite3.OperationalError",
                    "DatabaseError",
                    "OperationalError",
                }
            )
            if is_json_sql and not (terminates or logs or records or returns_err):
                handler_hits.append(("DFX004: silent swallow of JSONDecodeError/sqlite3 error", True))

            # DFX005: TimeoutError silent swallow
            if "TimeoutError" in exc_names and not (terminates or logs or records or returns_err):
                handler_hits.append(("DFX005: silent swallow of TimeoutError", True))

            allow_ln, cat, _reason, allow_err = _find_dfx_allow(lines, node.lineno)
            if allow_ln is not None:
                used_allow_lines.add(allow_ln)

            if handler_hits:
                if allow_err is not None:
                    violations.append((node.lineno, f"{rel}:{node.lineno}: {allow_err}"))
                    for msg, _ in handler_hits:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: {msg}"))
                elif allow_ln is not None and cat is not None:
                    forbid = _is_forbidden_allow_target(rel, fn_name, fn_node, cat)
                    unallowable = any(not ok for _, ok in handler_hits)
                    if forbid is not None:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: DFX-FORBIDDEN-ALLOW: {forbid}"))
                    elif unallowable:
                        for msg, ok in handler_hits:
                            if not ok:
                                violations.append((node.lineno, f"{rel}:{node.lineno}: DFX-FORBIDDEN-ALLOW: {msg}"))
                    else:
                        valid_allow_count += 1
                else:
                    for msg, _ in handler_hits:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: {msg}"))
            elif allow_ln is not None:
                if allow_err is not None:
                    violations.append((allow_ln, f"{rel}:{allow_ln}: {allow_err}"))
                else:
                    violations.append((allow_ln, f"{rel}:{allow_ln}: DFX-STALE-ALLOW: `# dfx-allow` on handler that passes without allow"))

        elif isinstance(node, ast.Call) and _is_suppress_call(node, suppress_names, contextlib_mods):
            arg_names: set[str] = set()
            for arg in node.args:
                arg_names.update(_handler_exception_names(arg, exc_aliases))
            call_hits: list[str] = []
            if arg_names & {"Exception", "BaseException"}:
                call_hits.append("DFX003: contextlib.suppress() suppresses Exception/BaseException")
            if "TimeoutError" in arg_names:
                call_hits.append("DFX005: contextlib.suppress() silently suppresses TimeoutError")

            allow_ln, cat, _reason, allow_err = _find_dfx_allow(lines, node.lineno)
            if allow_ln is not None:
                used_allow_lines.add(allow_ln)

            if call_hits:
                if allow_err is not None:
                    violations.append((node.lineno, f"{rel}:{node.lineno}: {allow_err}"))
                    for msg in call_hits:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: {msg}"))
                elif allow_ln is not None and cat is not None:
                    forbid = _is_forbidden_allow_target(rel, fn_name, fn_node, cat)
                    if forbid is not None:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: DFX-FORBIDDEN-ALLOW: {forbid}"))
                    else:
                        valid_allow_count += 1
                else:
                    for msg in call_hits:
                        violations.append((node.lineno, f"{rel}:{node.lineno}: {msg}"))
            elif allow_ln is not None:
                violations.append((allow_ln, f"{rel}:{allow_ln}: DFX-STALE-ALLOW: `# dfx-allow` on clean suppress()"))

        for child in ast.iter_child_nodes(node):
            _visit(child, fn_name, fn_node)

    _visit(tree, "<module>", None)

    # Catch orphan `# dfx-allow` comments not attached to any except/suppress
    for idx, line in enumerate(lines, start=1):
        if idx not in used_allow_lines and _DFX_ALLOW_MARKER_RE.search(line):
            stripped = line.lstrip()
            if "#" in stripped:
                violations.append((idx, f"{rel}:{idx}: DFX-STALE-ALLOW: `# dfx-allow` not attached to except/suppress"))

    violations.sort(key=lambda item: (item[0], item[1]))
    return [msg for _, msg in violations], valid_allow_count


def scan_source(source: str, rel: str) -> list[str]:
    """Scan Python source text and return all DFX001-005 / RTA-11 violations."""
    hits, _ = scan_source_with_stats(source, rel)
    return hits


def scan_file(path: Path, rel: str) -> list[str]:
    """Read and AST-scan a single Python file."""
    return scan_source(path.read_text(encoding="utf-8"), rel)


def check_repo(root: Path, *, target: Path | None = None) -> list[str]:
    """Scan all production Python modules under `mindie_agent/` (or `--target`) and enforce MAX_DFX_ALLOW_ANNOTATIONS."""
    violations: list[str] = []
    total_allows = 0
    base = (target if target is not None else root / "mindie_agent").resolve()
    if not base.is_dir():
        return violations
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
        file_hits, allow_cnt = scan_source_with_stats(path.read_text(encoding="utf-8"), rel)
        violations.extend(file_hits)
        total_allows += allow_cnt
    if total_allows > MAX_DFX_ALLOW_ANNOTATIONS:
        violations.append(
            f"DFX-RATCHET-EXCEEDED: {total_allows} `# dfx-allow` annotations exceed MAX_DFX_ALLOW_ANNOTATIONS={MAX_DFX_ALLOW_ANNOTATIONS}"
        )
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="7th CI AST gate: ban silent exception suppression and fake-green returns (DFX001-005 + RTA-11)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional specific subdirectory to scan (defaults to <root>/mindie_agent).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    target = (args.target if args.target is not None else root / "mindie_agent").resolve()
    if not target.is_dir():
        sys.stderr.write(f"check_dfx_no_silent_suppression: target directory does not exist: {target}\n")
        return 2
    violations = check_repo(root, target=target)
    if violations:
        sys.stderr.write(f"check_dfx_no_silent_suppression violations ({len(violations)}):\n")
        for item in violations:
            sys.stderr.write(f"  - {item}\n")
        return 1
    sys.stdout.write(f"check_dfx_no_silent_suppression: OK ({root.name})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
