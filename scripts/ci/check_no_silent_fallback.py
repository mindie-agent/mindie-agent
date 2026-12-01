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

"""[Role] Permanent CI AST & lexical gate banning silent fallbacks & dual-track trapdoors (`SFG-001`..`SFG-012`).

[Invariants]
- Pure Python 3.11+ stdlib (`ast`, `re`, `json`, `argparse`, `pathlib`); zero external dependencies, zero disk writes.
- Covers `SFG-001`..`SFG-012` from the full-monorepo silent-fallback audit while permitting documented explicit patterns
  (e.g., `~/.mindie/ssh/id_ed25519` key lookup, `--source auto` DB/CSV dispatch, `receipt_warning` / `receipt_unconfirmed`,
  PEP 562 lazy package `__init__.py` exports, adjacent-pair `zip(xs, xs[1:], strict=False)`, narrow scalar-parsing
  helpers, `BlockingIOError` non-blocking lock probes, `SystemExit(None)` exit-0, and `FileNotFoundError` optional reads).
- Supports `--root`, repeatable `--path` (files or directories), and `--json`; exits `0` on clean, `1` on findings, `2` on error.
[Timeouts & Locks] Pure read-only static scan (<5s on Linux CI; zero macOS fork).
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

RULES: Final[dict[str, tuple[str, str]]] = {
    "SFG-001": ("P0", "Silent exception swallow or sentinel return without raise/receipt_warning/error provenance"),
    "SFG-002": ("P0", "except TypeError retrying callable with stripped kwargs or legacy signature"),
    "SFG-003": ("P0", "Missing gate/custody/validation boolean defaults to True or pairs minimum_ms=0.0 with validated=True"),
    "SFG-004": ("P0", "Hardcoded SKU/arch/dtype/composite-ABI or zero-dispatch fallback masking missing declarations"),
    "SFG-005": ("P0", "Silent modulo/ordinal/die-0 placement fallback bypassing validated Topology/RankCoord"),
    "SFG-006": ("P0", "Dual-track legacy replay/mode flag or CanonicalOriginSpine bypass"),
    "SFG-007": ("P0", "Failure masking into exit 0 / ok / active / up_to_date / no_fault_found / healed=True / analytical"),
    "SFG-008": ("P0", "Unverified SQLite PRAGMA journal_mode or unguarded immutable=1 sidecar check"),
    "SFG-009": ("P0", "Self-referential digest comparison or hashing path string instead of artifact bytes"),
    "SFG-010": ("P1", "Module-level __getattr__ forwarding facade, wildcard re-export, or *_compat/fallback builder"),
    "SFG-011": ("P1", "Embedded build_remote_*_script duplicating local parser/validator logic"),
    "SFG-012": ("P0", "zip(..., strict=False) silently truncating length-mismatched verification inputs"),
}

_SKIP_DIRS: Final[frozenset[str]] = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_TRY_NODE_TYPES: Final[tuple[type[ast.AST], ...]] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)

_GATE_BOOL_KEYS: Final[frozenset[str]] = frozenset({
    "qualified",
    "compile_ok",
    "oracle_passed",
    "generalization_ok",
    "privacy_verified",
    "validated",
    "dev_zero_ctx_verified",
    "codec_verified",
    "feasible",
    "outputs_ok",
    "receipt_outputs",
    "drained_clean",
    "ok",
})

_CONCRETE_FALLBACK_LITERALS: Final[frozenset[str]] = frozenset({
    "bf16",
    "fp16",
    "fp32",
    "BF16",
    "FP16",
    "FP32",
    "Ascend910_9392",
    "Ascend910B4-1",
    "a3",
    "a5",
    "A2",
    "A3",
    "localhost",
    "0.2.0",
    "0.0.0",
    "supported",
    "active",
})

_OR_FALLBACK_LITERALS: Final[frozenset[str]] = frozenset({
    "bf16",
    "fp16",
    "fp32",
    "BF16",
    "FP16",
    "FP32",
    "Ascend910_9392",
    "Ascend910B4-1",
    "0.2.0",
    "0.0.0",
})

_OR_LHS_TOKENS: Final[tuple[str, ...]] = ("dtype", "sku", "recipe", "version", "compute", "format", "model")
_PRIMITIVE_P50_TOKENS: Final[tuple[str, ...]] = ("_table_band_p50", "_p50_ms", "_primitive_p50")

_SUSPICIOUS_GET_KEYS: Final[frozenset[str]] = frozenset({
    "dtype",
    "torch_dtype",
    "compute_dtype",
    "kv_cache_dtype",
    "sku",
    "resolved_sku",
    "arch",
    "architecture",
    "preset",
    "verdict",
    "status",
    "installed_version",
    "version",
})

_FAKE_GREEN_STATUS_LITERALS: Final[frozenset[str]] = frozenset({
    "ok",
    "active",
    "up_to_date",
    "no_fault_found",
    "succeeded",
    "completed",
    "already_released",
})

_DUAL_TRACK_TOKENS: Final[frozenset[str]] = frozenset({
    "_legacy_replay",
    "legacy_diagnostics",
    "use_legacy",
    "allow_legacy",
    "legacy_mode",
    "legacy_lowering_pass_id",
    "_submit_legacy",
    "_legacy_store",
})

_SPINE_BYPASS_CALLS: Final[frozenset[str]] = frozenset({
    "EvaluationContext.create",
    "PredictionSpine",
    "default_spine",
})

_SPINE_ALLOWED_PATH_PARTS: Final[tuple[str, ...]] = (
    "sim/hub/",
    "sim/public/origin.py",
    "sim/prediction/",
)

_REPORTING_TOKENS: Final[tuple[str, ...]] = (
    "receipt_warning",
    "receipt_unconfirmed",
    "record_degraded",
    "attach_receipt_warning",
    "attach_degraded_reason",
    "record_failure",
    "warn",
    "warning",
    "error",
    "exception",
    "critical",
    "emit_error",
    "degraded",
    "unconfirmed",
    "unavailable",
    "unknown",
)

_REPORTING_ASSIGN_TOKENS: Final[tuple[str, ...]] = (
    "receipt_warning",
    "receipt_unconfirmed",
    "degraded",
)

_BUILTIN_NON_RETRY_CALLS: Final[frozenset[str]] = frozenset({
    "append",
    "extend",
    "add",
    "update",
    "int",
    "float",
    "bool",
    "max",
    "min",
    "len",
    "list",
    "dict",
    "tuple",
    "set",
    "str",
    "repr",
    "type",
    "isinstance",
    "getattr",
    "hasattr",
})

_SCALAR_PARSE_CALLS: Final[frozenset[str]] = frozenset({
    "int",
    "float",
    "Decimal",
    "ip_address",
    "ip_network",
    "UUID",
    "fromisoformat",
    "strptime",
})
_SCALAR_PARSE_PREP_CALLS: Final[frozenset[str]] = frozenset({"str", "strip", "lstrip", "rstrip", "is_finite", "isfinite"})
_SCALAR_PARSE_EXCEPTIONS: Final[frozenset[str]] = frozenset({
    "ValueError",
    "TypeError",
    "InvalidOperation",
    "OverflowError",
})

_OPTIONAL_ABSENCE_EXCEPTIONS: Final[frozenset[str]] = frozenset({"FileNotFoundError"})

_SAFE_EXCEPTIONS_FOR_SINGLE_STMT: Final[frozenset[str]] = frozenset({
    "<bare>",
    "Exception",
    "BaseException",
    "OSError",
    "ModelingError",
    "ValueError",
    "KeyError",
    "TypeError",
    "AttributeError",
    "IndexError",
    "RuntimeError",
    "RemoteError",
    "ChildProcessError",
    "ChannelError",
    "WheelSyncError",
    "ProfilerUsageError",
    "MemoryEvidenceError",
    "EnterpriseNetworkError",
    "StateCorruptError",
    "HostQueueError",
    "LockContentionError",
    "DrvFSUnsupportedError",
    "JSONDecodeError",
    "TOMLDecodeError",
    "sqlite3.Error",
    "Error",
})

_PLACEMENT_FN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:rank|die|lane|ep_owner|ep_rank|placement|stage_rank|topology|node)", re.IGNORECASE
)
_COMPAT_FN_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:build_fallback_|render_.*_compat$|run_.*_compat$|_legacy_.*_compat$)"
)
_REMOTE_SCRIPT_FN_RE: Final[re.Pattern[str]] = re.compile(r"^build_remote_.*_script$")
_DUAL_TRACK_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(_DUAL_TRACK_TOKENS)) + r")\b"
)
_HASH_PATH_ARG_RE: Final[re.Pattern[str]] = re.compile(r"\bstr\s*\(\s*(?:key_path|path|fpath|file_path)\s*\)")


@dataclass(frozen=True, slots=True)
class Finding:
    rule: str
    severity: str
    file: str
    line: int
    symbol: str
    message: str
    snippet: str


def _dotted(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _snippet_at(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()[:160]
    return ""


def _slice_lines(lines: list[str], node: ast.AST) -> str:
    lo = max(0, getattr(node, "lineno", 1) - 1)
    hi = getattr(node, "end_lineno", lo + 1)
    return "\n".join(lines[lo:hi])


def _is_numeric_zero(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
        and node.value == 0
    )


def _is_non_falsy_value(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return node.value not in (None, False, "", 0, 0.0)
    return True


def _is_sentinel_expr(node: ast.AST | None) -> tuple[bool, str]:
    if node is None:
        return True, "None"
    if isinstance(node, ast.Constant):
        if node.value in (None, False, 0, 0.0, "", b""):
            return True, repr(node.value)
        if isinstance(node.value, str) and (
            node.value in _CONCRETE_FALLBACK_LITERALS or node.value.lower() == "none"
        ):
            return True, repr(node.value)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if len(node.elts) == 0:
            return True, "empty collection"
        if isinstance(node, ast.Tuple) and len(node.elts) <= 4 and all(_is_sentinel_expr(e)[0] for e in node.elts):
            return True, "sentinel tuple"
    if isinstance(node, ast.Dict) and len(node.keys) == 0:
        return True, "{}"
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and not isinstance(node.operand.value, bool)
        and node.operand.value == 1
    ):
        return True, "-1"
    return False, ""


def _handler_exc_names(exc_type: ast.AST | None) -> set[str]:
    if exc_type is None:
        return {"<bare>"}
    if isinstance(exc_type, ast.Tuple):
        out: set[str] = set()
        for elt in exc_type.elts:
            out.update(_handler_exc_names(elt))
        return out
    d = _dotted(exc_type)
    return {d, d.split(".")[-1]} if d else set()


def _body_has_raise_or_exit(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Raise):
                return True
            if (
                isinstance(node, ast.Call)
                and _dotted(node.func) in ("sys.exit", "os._exit", "exit")
                and node.args
                and not (isinstance(node.args[0], ast.Constant) and node.args[0].value in (0, None))
            ):
                return True
    return False


def _body_has_reporting_or_receipt(stmts: list[ast.stmt]) -> bool:
    """AST-only check for explicit error/receipt reporting (immune to comments)."""
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                cname = _dotted(node.func).split(".")[-1].lower()
                if any(tok in cname for tok in _REPORTING_TOKENS):
                    return True
                for kw in node.keywords:
                    if (
                        kw.arg
                        and any(tok in kw.arg.lower() for tok in ("warning", "error", "degrad", "unconfirmed"))
                        and _is_non_falsy_value(kw.value)
                    ):
                        return True
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values, strict=True):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        kl = k.value.lower()
                        if (
                            any(tok in kl for tok in ("error", "warning", "degrad", "unconfirmed", "unavailable"))
                            and _is_non_falsy_value(v)
                        ):
                            return True
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    tname = _dotted(tgt).split(".")[-1].lower()
                    if any(tok in tname for tok in _REPORTING_ASSIGN_TOKENS) and _is_non_falsy_value(node.value):
                        return True
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, (ast.Name, ast.Attribute)):
                tname = _dotted(node.target).split(".")[-1].lower()
                if any(tok in tname for tok in _REPORTING_ASSIGN_TOKENS) and _is_non_falsy_value(node.value):
                    return True
    return False


def _is_scalar_parse_exempt(
    try_body: list[ast.stmt],
    handler_body: list[ast.stmt],
    exc_names: set[str],
) -> bool:
    """Exempt narrow scalar parsing `try: return float(x)` catching ValueError/TypeError -> None/False/continue."""
    if not exc_names or not (exc_names <= _SCALAR_PARSE_EXCEPTIONS):
        return False
    if len(handler_body) != 1:
        return False
    hstmt = handler_body[0]
    if not (
        isinstance(hstmt, ast.Continue)
        or (
            isinstance(hstmt, ast.Return)
            and isinstance(hstmt.value, ast.Constant)
            and (hstmt.value.value is None or hstmt.value.value is False)
        )
    ):
        return False

    try_calls: list[str] = []
    for stmt in try_body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                cname = _dotted(node.func).split(".")[-1]
                if not cname:
                    return False
                try_calls.append(cname)
    return bool(try_calls) and any(c in _SCALAR_PARSE_CALLS for c in try_calls) and all(
        c in _SCALAR_PARSE_CALLS or c in _SCALAR_PARSE_PREP_CALLS for c in try_calls
    )


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_bool(node: ast.AST | None) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _is_adjacent_slice_zip(node: ast.Call) -> bool:
    if len(node.args) != 2:
        return False
    a0, a1 = node.args
    if not isinstance(a1, ast.Subscript) or not isinstance(a1.slice, ast.Slice):
        return False
    if _dotted(a0) and _dotted(a0) == _dotted(a1.value):
        lo = a1.slice.lower
        if isinstance(lo, ast.Constant) and not isinstance(lo.value, bool) and lo.value == 1 and a1.slice.upper is None:
            return True
    return False


def _enclosing_symbol(fn_spans: list[tuple[int, int, str]], lineno: int) -> str:
    best = "<module>"
    best_len = 10**9
    for lo, hi, name in fn_spans:
        if lo <= lineno <= hi and (hi - lo) < best_len:
            best = name
            best_len = hi - lo
    return best


def scan_source(source: str, rel: str) -> list[Finding]:
    """Scan Python source text and return sorted `Finding` records for `SFG-001`..`SFG-012`."""
    norm_rel = rel.replace("\\", "/")
    try:
        tree = ast.parse(source, filename=norm_rel)
    except SyntaxError as exc:
        return [
            Finding(
                rule="SFG-001",
                severity="P0",
                file=norm_rel,
                line=exc.lineno or 1,
                symbol="<module>",
                message=f"SyntaxError prevents silent-fallback verification: {exc.msg}",
                snippet="",
            )
        ]

    lines = source.splitlines()
    is_init = norm_rel.endswith("/__init__.py") or norm_rel == "__init__.py"
    has_dual_track_tok = bool(_DUAL_TRACK_RE.search(source))
    spine_allowed = any(part in norm_rel for part in _SPINE_ALLOWED_PATH_PARTS)

    raw_hits: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int, str]] = set()
    fn_spans: list[tuple[int, int, str]] = []
    sysexit_ifexp_lines: set[int] = set()

    def add_hit(rule: str, lineno: int, message: str) -> None:
        key = (rule, lineno, message)
        if key not in seen:
            seen.add(key)
            raw_hits.append(key)

    for node in ast.walk(tree):
        ntype = type(node)

        if ntype is ast.FunctionDef or ntype is ast.AsyncFunctionDef:
            end_ln = getattr(node, "end_lineno", node.lineno)
            fn_spans.append((node.lineno, end_ln, node.name))
            is_top_level = node.col_offset == 0
            if is_top_level and node.name == "__getattr__" and not is_init:
                body_text = _slice_lines(lines, node)
                if "import_module" in body_text or "getattr(" in body_text:
                    add_hit("SFG-010", node.lineno, "Module-level __getattr__ forwarding facade preserves shadow namespace")
            if _COMPAT_FN_RE.search(node.name):
                add_hit("SFG-010", node.lineno, f"Legacy compatibility/fallback function `{node.name}`")
            all_args = list(node.args.posonlyargs) + list(node.args.args)
            num_pos_defaults = len(node.args.defaults)
            if num_pos_defaults:
                for arg, dflt in zip(all_args[-num_pos_defaults:], node.args.defaults, strict=True):
                    if arg.arg == "framework_dispatch_ms" and _is_numeric_zero(dflt):
                        add_hit("SFG-004", node.lineno, "framework_dispatch_ms defaults silently to 0.0")
            for arg, dflt in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                if arg.arg == "framework_dispatch_ms" and _is_numeric_zero(dflt):
                    add_hit("SFG-004", node.lineno, "framework_dispatch_ms defaults silently to 0.0")
                if arg.arg in _DUAL_TRACK_TOKENS and isinstance(dflt, ast.Constant) and isinstance(dflt.value, bool):
                    add_hit("SFG-006", node.lineno, f"Dual-track kwarg `{arg.arg}={dflt.value!r}` enables legacy toggle")
            if _REMOTE_SCRIPT_FN_RE.search(node.name):
                fn_src = _slice_lines(lines, node)
                if len(fn_src.splitlines()) >= 35 and ("\ndef " in fn_src or "import json" in fn_src):
                    add_hit(
                        "SFG-011",
                        node.lineno,
                        f"Embedded remote script builder `{node.name}` embeds multi-line Python parser/validator",
                    )

        elif ntype is ast.ClassDef:
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "framework_dispatch_ms"
                    and _is_numeric_zero(stmt.value)
                ):
                    add_hit(
                        "SFG-004",
                        stmt.lineno,
                        "Dataclass/class field `framework_dispatch_ms: float = 0.0` masks omitted cost",
                    )

        elif ntype is ast.ImportFrom:
            if any(alias.name == "*" for alias in node.names):
                add_hit("SFG-010", node.lineno, f"Wildcard `from {node.module or ''} import *` re-export shim")

        elif ntype in _TRY_NODE_TYPES:
            try_calls = {
                _dotted(n.func).split(".")[-1]
                for stmt in node.body
                for n in ast.walk(stmt)
                if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
            }
            for handler in node.handlers:
                exc_names = _handler_exc_names(handler.type)
                body = handler.body
                is_pure_fnf = exc_names == _OPTIONAL_ABSENCE_EXCEPTIONS
                is_pure_sysexit = exc_names == {"SystemExit"}
                is_pure_blocking = exc_names == {"BlockingIOError"}
                if is_pure_sysexit:
                    for stmt in body:
                        for sub in ast.walk(stmt):
                            if isinstance(sub, ast.IfExp):
                                sysexit_ifexp_lines.add(sub.lineno)

                has_raise = _body_has_raise_or_exit(body)
                has_report = _body_has_reporting_or_receipt(body)

                if "TypeError" in exc_names and not has_raise:
                    is_pure_type_err = exc_names == {"TypeError"}
                    for stmt in body:
                        hit_t = False
                        for c in ast.walk(stmt):
                            if isinstance(c, ast.Call):
                                cname = _dotted(c.func).split(".")[-1]
                                if (
                                    not cname
                                    or cname in _BUILTIN_NON_RETRY_CALLS
                                    or cname.lower() in _REPORTING_TOKENS
                                ):
                                    continue
                                if is_pure_type_err or (cname in try_calls):
                                    add_hit("SFG-002", handler.lineno, "except TypeError retries callable with fallback/stripped signature")
                                    hit_t = True
                                    break
                        if hit_t:
                            break

                if not has_raise and not has_report:
                    scalar_exempt = _is_scalar_parse_exempt(node.body, body, exc_names)
                    if len(body) == 1 and not scalar_exempt:
                        stmt = body[0]
                        if isinstance(stmt, ast.Pass) and not is_pure_fnf and (exc_names & _SAFE_EXCEPTIONS_FOR_SINGLE_STMT):
                            add_hit("SFG-001", handler.lineno, f"except {sorted(exc_names)} silently passes without raise or receipt")
                        elif isinstance(stmt, ast.Continue) and not is_pure_fnf and (exc_names & _SAFE_EXCEPTIONS_FOR_SINGLE_STMT):
                            add_hit("SFG-001", handler.lineno, f"except {sorted(exc_names)} silently skips item with continue")
                        elif isinstance(stmt, ast.Return):
                            is_sent, desc = _is_sentinel_expr(stmt.value)
                            if is_sent:
                                if not (is_pure_fnf and desc in ("None", "False")):
                                    add_hit("SFG-001", handler.lineno, f"except {sorted(exc_names)} silently returns sentinel {desc}")
                            elif isinstance(stmt.value, ast.Constant) and stmt.value.value is True and not is_pure_blocking:
                                add_hit("SFG-007", handler.lineno, f"except {sorted(exc_names)} masks failure by returning True")
                            elif (
                                isinstance(stmt.value, ast.Constant)
                                and isinstance(stmt.value.value, str)
                                and stmt.value.value.lower() in _FAKE_GREEN_STATUS_LITERALS
                            ):
                                add_hit("SFG-007", handler.lineno, f"except {sorted(exc_names)} masks failure as {stmt.value.value!r}")

                    for stmt in body:
                        for sub in ast.walk(stmt):
                            if isinstance(sub, ast.Assign):
                                for tgt in sub.targets:
                                    if isinstance(tgt, ast.Name):
                                        if tgt.id in ("rc", "exit_code") and _is_numeric_zero(sub.value) and not is_pure_sysexit:
                                            add_hit("SFG-007", sub.lineno, f"except {sorted(exc_names)} fabricates `{tgt.id} = 0`")
                                        elif tgt.id == "healed" and isinstance(sub.value, ast.Constant) and sub.value.value is True:
                                            add_hit("SFG-007", sub.lineno, "except masks restoration failure with `healed = True`")
                                        elif tgt.id == "die_id" and _is_numeric_zero(sub.value):
                                            add_hit("SFG-005", sub.lineno, "except falls back to `die_id = 0`")
                                        elif tgt.id in ("boot_id", "_BOOT_ID_CACHE") and _const_str(sub.value) == "unknown":
                                            add_hit("SFG-001", sub.lineno, f"except assigns sentinel `'unknown'` to `{tgt.id}`")
                            elif isinstance(sub, ast.Return):
                                if isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, ast.Mod):
                                    add_hit("SFG-005-CAND", sub.lineno, "except falls back to modulo rank/lane arithmetic")
                                elif isinstance(sub.value, ast.Dict):
                                    for k, v in zip(sub.value.keys, sub.value.values, strict=True):
                                        ks = _const_str(k)
                                        if ks in ("ok", "valid", "healthy") and _const_bool(v) is True:
                                            add_hit("SFG-007", sub.lineno, f"except returns fake-green `{{{ks!r}: True}}`")
                                        elif ks in ("status", "state") and (_const_str(v) or "").lower() in _FAKE_GREEN_STATUS_LITERALS:
                                            add_hit("SFG-007", sub.lineno, f"except returns fake-green `{{{ks!r}: {v.value!r}}}`")

                    if (
                        exc_names & {"<bare>", "Exception", "BaseException"}
                        and len(body) > 1
                        and any(isinstance(s, ast.Return) for s in body)
                    ):
                        add_hit("SFG-007", handler.lineno, "Broad `except Exception` returns fallback value instead of propagating")

        elif ntype is ast.Call:
            func = node.func
            if isinstance(func, ast.Attribute):
                short = func.attr
                dotted = _dotted(func)
            elif isinstance(func, ast.Name):
                short = dotted = func.id
            else:
                short = dotted = ""

            if short == "get" and len(node.args) >= 2:
                key = _const_str(node.args[0])
                if key is not None:
                    if key in _GATE_BOOL_KEYS and _const_bool(node.args[1]) is True:
                        add_hit("SFG-003", node.lineno, f"Gate/custody field `{key}` defaults to True via `.get({key!r}, True)`")
                    dflt_str = _const_str(node.args[1])
                    if key in _SUSPICIOUS_GET_KEYS and dflt_str in _CONCRETE_FALLBACK_LITERALS:
                        add_hit("SFG-004", node.lineno, f"Lookup `.get({key!r}, {dflt_str!r})` masks missing declaration")
                    if key.endswith("_sha256") and isinstance(node.args[1], ast.Name) and "sha" in node.args[1].id.lower():
                        add_hit("SFG-009", node.lineno, f"Self-referential digest fallback `.get({key!r}, {node.args[1].id})`")

            elif short in ("_Abi", "AbiBinding") and len(node.args) >= 2:
                if _const_str(node.args[1]) == "":
                    add_hit("SFG-004", node.lineno, f"`{short}` constructed with empty `aclnn_symbol=\"\"`")

            elif short == "zip" and not _is_adjacent_slice_zip(node):
                for kw in node.keywords:
                    if kw.arg == "strict" and _const_bool(kw.value) is False:
                        add_hit("SFG-012", node.lineno, "`zip(..., strict=False)` silently truncates mismatched lengths")

            elif dotted in ("hashlib.sha256", "sha256") and node.args:
                if _HASH_PATH_ARG_RE.search(_slice_lines(lines, node.args[0])):
                    add_hit("SFG-009", node.lineno, "sha256 hashes stringified path instead of file contents")

            if short in _DUAL_TRACK_TOKENS:
                add_hit("SFG-006", node.lineno, f"Dual-track legacy call `{short}(...)`")
            if not spine_allowed and (dotted in _SPINE_BYPASS_CALLS or short == "graph_costs"):
                if short == "graph_costs":
                    add_hit("SFG-006", node.lineno, "Direct `graph_costs(...)` call outside prediction/hub bypasses CanonicalOriginSpine")
                else:
                    add_hit("SFG-006", node.lineno, f"`{dotted}(...)` bypasses CanonicalOriginSpine outside allowed spine owner")

        elif ntype is ast.Expr and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == "execute" and call.args:
                arg0 = call.args[0]
                sql = _const_str(arg0)
                if sql is None and isinstance(arg0, ast.JoinedStr):
                    sql = "".join(_const_str(v) or "" for v in arg0.values)
                if sql and "pragma" in sql.lower() and "journal_mode" in sql.lower() and "=" in sql:
                    add_hit("SFG-008", node.lineno, "PRAGMA journal_mode return value discarded without verifying effective WAL mode")

        elif ntype is ast.Dict and node.keys:
            kv: dict[str, ast.AST] = {}
            for k, v in zip(node.keys, node.values, strict=True):
                ks = _const_str(k)
                if ks is not None:
                    kv[ks] = v
            if (
                "minimum_ms" in kv
                and "qualified" in kv
                and _is_numeric_zero(kv["minimum_ms"])
                and _const_bool(kv["qualified"]) is False
            ):
                add_hit("SFG-003", node.lineno, "Fabricated `minimum_ms: 0.0` sentinel paired with `qualified: False`")
            if (
                "validated" in kv
                and _const_bool(kv["validated"]) is True
                and "minimum_ms" in kv
                and _is_numeric_zero(kv["minimum_ms"])
            ):
                add_hit("SFG-003", node.lineno, "Fabricated `minimum_ms: 0.0` paired with `validated: True`")

        elif ntype is ast.BoolOp and isinstance(node.op, ast.Or) and len(node.values) >= 2:
            last = node.values[-1]
            last_str = _const_str(last)
            if last_str in _OR_FALLBACK_LITERALS:
                lhs_src = _slice_lines(lines, node.values[0]).lower()
                if any(tok in lhs_src for tok in _OR_LHS_TOKENS):
                    add_hit("SFG-004", node.lineno, f"Silent concrete fallback `or {last_str!r}` masks missing declaration")
            elif _is_numeric_zero(last):
                lhs_src = _slice_lines(lines, node.values[0])
                if any(tok in lhs_src for tok in _PRIMITIVE_P50_TOKENS):
                    add_hit("SFG-004", node.lineno, "Missing primitive calibration silently coerced to `0.0`")

        elif ntype is ast.JoinedStr:
            line_txt = lines[node.lineno - 1] if 1 <= node.lineno <= len(lines) else ""
            if "_composite" in line_txt and ("semantic_kind" in line_txt or "implementation" in line_txt):
                add_hit("SFG-004", node.lineno, "Synthetic `*_composite` implementation name invented on ABI miss")

        elif ntype is ast.IfExp:
            src = _slice_lines(lines, node)
            if (
                "normalize_exit_code" in src
                and "is None" in src
                and node.lineno not in sysexit_ifexp_lines
                and "exc.code is None" not in src
            ):
                add_hit("SFG-007", node.lineno, "Missing handler return (`None`) silently coerced via `normalize_exit_code` to exit 0")
            if (
                _const_str(node.body) in ("A3", "A2", "a3", "a5")
                and _const_str(node.orelse) in ("A2", "A3", "a3", "a5")
                and ("startswith" in src or " in " in src)
            ):
                add_hit("SFG-004", node.lineno, "Silent SKU-prefix architecture heuristic instead of hardware registry lookup")

        elif has_dual_track_tok and ntype is ast.Name and node.id in _DUAL_TRACK_TOKENS and not isinstance(node.ctx, ast.Param):
            line_txt = lines[node.lineno - 1] if 1 <= node.lineno <= len(lines) else ""
            if f"{node.id}(" not in line_txt:
                add_hit("SFG-006", node.lineno, f"Dual-track legacy token `{node.id}`")

    if "immutable=1" in source:
        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            if (
                "?immutable=1" in line
                or "&immutable=1" in line
                or "immutable=1'" in line
                or 'immutable=1"' in line
            ) and not stripped.startswith("#") and "if " not in stripped:
                window = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 2)])
                if "-wal" in window or "-shm" in window:
                    add_hit("SFG-008", idx, "SQLite `immutable=1` gated by point-in-time `-wal`/`-shm` sidecar absence")

    findings: list[Finding] = []
    for rule, lineno, msg in raw_hits:
        sym = _enclosing_symbol(fn_spans, lineno)
        if rule == "SFG-005-CAND":
            if not _PLACEMENT_FN_RE.search(sym):
                continue
            rule = "SFG-005"
        findings.append(
            Finding(
                rule=rule,
                severity=RULES[rule][0],
                file=norm_rel,
                line=lineno,
                symbol=sym,
                message=msg,
                snippet=_snippet_at(lines, lineno),
            )
        )

    findings.sort(key=lambda f: (f.line, f.rule, f.message))
    return findings


def _collect_py_files(root: Path, paths: list[Path]) -> list[Path]:
    targets = paths if paths else [root / "mindie_agent"]
    collected: list[Path] = []
    for target in targets:
        resolved = target if target.is_absolute() else (root / target)
        resolved = resolved.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Target path does not exist: {target}")
        if resolved.is_file():
            if resolved.suffix == ".py":
                collected.append(resolved)
        elif resolved.is_dir():
            for p in sorted(resolved.rglob("*.py")):
                if any(part in _SKIP_DIRS for part in p.parts):
                    continue
                collected.append(p)
    return sorted(set(collected))


def _scan_file_pair(item: tuple[str, str]) -> list[Finding]:
    fpath_str, rel = item
    return scan_source(Path(fpath_str).read_text(encoding="utf-8"), rel)


def check_paths(root: Path, paths: list[Path] | None = None) -> tuple[list[Finding], int]:
    """Scan selected files/directories under `root` and return `(findings, files_scanned)`."""
    py_files = _collect_py_files(root, paths or [])
    items = [
        (str(fpath), fpath.relative_to(root).as_posix() if fpath.is_relative_to(root) else fpath.as_posix())
        for fpath in py_files
    ]
    findings: list[Finding] = []
    if sys.platform.startswith("linux") and len(items) >= 128 and "pytest" not in sys.modules:
        workers = min(8, os.cpu_count() or 4)
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for chunk_hits in pool.map(_scan_file_pair, items, chunksize=32):
                findings.extend(chunk_hits)
    else:
        for pair in items:
            findings.extend(_scan_file_pair(pair))
    findings.sort(key=lambda f: (f.file, f.line, f.rule))
    return findings, len(py_files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Permanent CI AST gate banning silent fallbacks & dual-track trapdoors (SFG-001..SFG-012)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        action="append",
        default=[],
        help="Target file or directory to scan (repeatable; defaults to <root>/mindie_agent).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    t0 = time.monotonic()
    try:
        findings, files_scanned = check_paths(root, args.path)
    except TimeoutError:
        raise
    except (FileNotFoundError, OSError, UnicodeDecodeError) as exc:
        if args.json:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        else:
            sys.stderr.write(f"check_no_silent_fallback: {exc}\n")
        return 2
    elapsed_s = round(time.monotonic() - t0, 3)

    by_rule: dict[str, int] = {}
    for item in findings:
        by_rule[item.rule] = by_rule.get(item.rule, 0) + 1

    if args.json:
        payload = {
            "ok": len(findings) == 0,
            "files_scanned": files_scanned,
            "elapsed_s": elapsed_s,
            "summary": {"total": len(findings), "by_rule": dict(sorted(by_rule.items()))},
            "findings": [asdict(item) for item in findings],
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 0 if not findings else 1

    if findings:
        sys.stderr.write(
            f"check_no_silent_fallback: {len(findings)} violations across {files_scanned} files ({elapsed_s}s):\n"
        )
        for item in findings:
            sys.stderr.write(f"  - [{item.rule}/{item.severity}] {item.file}:{item.line} ({item.symbol}): {item.message}\n")
        return 1

    sys.stdout.write(f"check_no_silent_fallback: OK ({files_scanned} files, {elapsed_s}s)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
