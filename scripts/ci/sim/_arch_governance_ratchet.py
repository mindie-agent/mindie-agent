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

"""Architecture governance ratchet gates (AG021-INH, AG022..AG025) for ``mindie_agent.sim``.

[Role]
  Enforce five downward-only AST ratchet gates across ``mindie_agent/sim/``:
  * ``AG021-INH``: Ban concrete entity subclassing in ``sim/ir/`` and
    ``sim/prediction/operators/`` (hyphenated to avoid colliding with
    ``check_sim_decouple.py``'s ``AG021`` consumer gate).
  * ``AG022``: Ban bare ``str`` precision / closed-enum fields on ``@dataclass``
    types in ``sim/ir/`` and ``sim/schema/tensors.py``.
  * ``AG023``: Cap hand-emitted ``Slice`` / ``ViewCopy`` / ``InplaceCopy`` /
    ``TensorMove`` ops under ``sim/prediction/frontend/``.
  * ``AG024``: Cap ``OpSpec`` / ``declared_work`` cost-scalar reads in
    ``sim/hub/lowering.py`` and ``sim/prediction/operators/`` while excluding
    legitimate ``ResourceWorkTerms`` accesses.
  * ``AG025``: Cap legacy hand-filled parallel shape fields (keyword, positional
    ``OpSpec`` args 6..9, and attribute writes) and direct ``OpSpec(...)``
    construction under ``sim/prediction/frontend/``.

[Invariants]
  * Baselines decrease monotonically toward zero; unlisted files have an
    implicit cap of zero so new modules cannot introduce regressions.
  * Exceeded ratchets emit standard ``Violation`` records with exact ``file:line``.

[Timeouts & Locks]
  Bounded read-only local AST scans reusing ``parse_cached_modules``; no locks.

[Side-Effect Policy]
  Read-only governance scanner; never mutates repository files or git state.
"""
from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypedDict

if TYPE_CHECKING or __package__:
    from ._arch_governance_runtime import Violation, parse_cached_modules, resolve_sim_src_root
else:
    from _arch_governance_runtime import Violation, parse_cached_modules, resolve_sim_src_root

RULE_AG021: Final[str] = "AG021-INH"
RULE_AG022: Final[str] = "AG022"
RULE_AG023: Final[str] = "AG023"
RULE_AG024: Final[str] = "AG024"
RULE_AG025: Final[str] = "AG025"
ALL_RATCHET_RULES: Final[frozenset[str]] = frozenset(
    {RULE_AG021, RULE_AG022, RULE_AG023, RULE_AG024, RULE_AG025}
)
FINGERPRINT_HEX_LEN: Final[int] = 16
EXIT_OK: Final[int] = 0
EXIT_VIOLATIONS: Final[int] = 1

_SIM_IR_DIR: Final[str] = "mindie_agent/sim/ir"
_SIM_OPERATORS_DIR: Final[str] = "mindie_agent/sim/prediction/operators"
_SIM_FRONTEND_DIR: Final[str] = "mindie_agent/sim/prediction/frontend"
_SCHEMA_TENSORS_REL: Final[str] = "mindie_agent/sim/schema/tensors.py"
_HUB_LOWERING_REL: Final[str] = "mindie_agent/sim/hub/lowering.py"

_AG021_ALLOWED_BASES: Final[frozenset[str]] = frozenset({
    "ValidatedDomainId", "Protocol", "Enum", "StrEnum", "IntEnum", "Generic", "TypedDict",
    "NamedTuple", "tuple", "str", "int", "float", "bytes", "Exception", "BaseException",
    "object", "ABC",
})
_AG022_EXACT_FIELDS: Final[frozenset[str]] = frozenset({
    "dtype", "format", "pipe", "phase", "semantic_phase", "layout", "layout_kind", "binding",
    "family", "semantic_kind", "collective_kind", "scope", "deployment_role", "stack_revision",
    "operation", "quant_role", "pcp_lane_policy", "sync_kind",
})
_AG022_FIELD_SUFFIXES: Final[tuple[str, ...]] = ("_dtype", "_dtypes", "_format")
_AG022_FIELD_PREFIXES: Final[tuple[str, ...]] = ("dtype_", "layout_")
_AG022_EXCLUDED_SUFFIXES: Final[tuple[str, ...]] = ("_sha256", "_ref", "_path", "_message", "_reason")
_AG022_EXCLUDED_SUBSTRINGS: Final[tuple[str, ...]] = ("_digest", "_hash")
_AG022_SINGLE_ARG_CONTAINERS: Final[frozenset[str]] = frozenset({
    "Slot", "frozenset", "Optional", "set", "list", "Sequence", "Collection",
})
_AG023_BANNED_OPS: Final[frozenset[str]] = frozenset({"Slice", "ViewCopy", "InplaceCopy", "TensorMove"})
_AG023_BANNED_LITERALS: Final[frozenset[str]] = _AG023_BANNED_OPS | frozenset({
    "aclnnSlice", "aclnnInplaceCopy", "aclnnViewCopy",
})
_AG023_SYMBOL_MODULES: Final[frozenset[str]] = frozenset({"cann_symbols", "symbols"})
_AG024_OPSPEC_SCALARS: Final[frozenset[str]] = frozenset({
    "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops",
})
_AG024_DECLARED_WORK_ATTRS: Final[frozenset[str]] = frozenset({
    "aic_flops", "aiv_ops", "aiv_ops_by_dtype", "total_aiv_ops", "hbm_read_bytes",
    "hbm_write_bytes", "mte1_bytes", "mte2_bytes", "mte2_aiv_bytes", "mte2_aic_bytes",
    "mte3_bytes", "fixpipe_bytes", "hccl_bytes", "flops", "hbm_bytes", "vector_ops",
})
_AG024_OPSPEC_RECEIVERS: Final[frozenset[str]] = frozenset({
    "op", "source", "spec_op", "left", "right", "dense", "node", "declared",
    "prev", "next_op", "entry", "call_op", "fusion_op", "tail", "member",
})
_AG025_PARALLEL_SHAPE_FIELDS: Final[frozenset[str]] = frozenset({
    "semantic_shape", "local_shape", "padded_shape", "launch_shape",
    "input_shape", "output_shape", "tail_shape",
})
_AG025_OPSPEC_POSITIONAL_SHAPES: Final[tuple[tuple[int, str], ...]] = (
    (6, "semantic_shape"),
    (7, "local_shape"),
    (8, "padded_shape"),
    (9, "launch_shape"),
)


def _prefixed_counts(prefix: str, pairs: Sequence[tuple[str, int]]) -> dict[str, int]:
    return {f"{prefix}/{rel}": count for rel, count in pairs}


# Calibrated downward-only ratchet ceilings (AG021-INH, AG022, and AG023 locked to 0 globally).
AG021_MAX_TOTAL: Final[int] = 0
AG021_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG022_MAX_TOTAL: Final[int] = 0
AG022_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG023_MAX_TOTAL: Final[int] = 0
AG023_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG024_MAX_TOTAL: Final[int] = 59
AG024_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({
    _HUB_LOWERING_REL: 41,
    **_prefixed_counts(_SIM_OPERATORS_DIR, (
        ("attention/leaf.py", 6), ("linear_attention/leaf.py", 2), ("mla/leaf.py", 2),
        ("recurrent/leaf.py", 6), ("sparse_indexer/leaf.py", 2),
    )),
})

AG025_MAX_PARALLEL_SHAPE_TOTAL: Final[int] = 228
AG025_MAX_OPSPEC_CALLS_TOTAL: Final[int] = 33
#: Per-file ``(parallel_shape_field_fills, direct_opspec_calls)`` ratchet caps.
AG025_MAX_BY_FILE: Final[Mapping[str, tuple[int, int]]] = MappingProxyType({
    f"{_SIM_FRONTEND_DIR}/{rel}": (shapes, ops)
    for rel, shapes, ops in (
        ("attnres_builders.py", 4, 1), ("body_spec.py", 1, 0),
        ("context_parallel_attention.py", 9, 1), ("context_parallel_geometry.py", 9, 1),
        ("context_parallel_ops.py", 18, 4), ("diffusion_builders.py", 9, 2),
        ("draft_builders.py", 4, 1), ("expert_overlap.py", 4, 0),
        ("fia_call_builders.py", 4, 1), ("gdn_call_builders.py", 14, 3),
        ("gdn_linear_builders.py", 4, 0), ("gqa_attention_batches.py", 4, 0),
        ("gqa_indexer_scores.py", 19, 4), ("gqa_request_geometry.py", 4, 1),
        ("gqa_sparse_attention.py", 4, 1), ("group_list_builders.py", 4, 1),
        ("grouped_call_builders.py", 5, 1), ("indexed_mla_builders.py", 4, 0),
        ("indexer_call_contracts.py", 4, 1), ("iteration.py", 16, 4),
        ("local_expert_reduce.py", 5, 0), ("matrix_replay.py", 2, 0),
        ("matrix_wrapper_builders.py", 4, 1), ("mc2_fullmesh_calls.py", 4, 0),
        ("mc2_unfused_builders.py", 5, 0), ("mc2_v2_calls.py", 4, 0),
        ("mla_batch_builders.py", 8, 0), ("mla_epilog_builders.py", 5, 0),
        ("mla_request_builders.py", 1, 0), ("moe_builders.py", 4, 1),
        ("moe_caller_plan.py", 2, 0), ("moe_ffn_rewrite.py", 1, 0),
        ("moe_fusion.py", 4, 1), ("moe_router_builders.py", 3, 0),
        ("moe_transport_builders.py", 10, 0), ("mqsmla_builders.py", 4, 0),
        ("paged_mla_builders.py", 2, 0), ("sparse_builders.py", 4, 1),
        ("sparse_mla_builders.py", 12, 2),
    )
})

_EMPTY_COUNTS: Final[Mapping[str, int]] = MappingProxyType({})
_EMPTY_PAIRS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class RatchetCeilings:
    """Configurable per-file and total ceilings for AG021..AG025."""

    ag021_max_total: int = AG021_MAX_TOTAL
    ag021_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG021_MAX_BY_FILE)
    ag022_max_total: int = AG022_MAX_TOTAL
    ag022_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG022_MAX_BY_FILE)
    ag023_max_total: int = AG023_MAX_TOTAL
    ag023_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG023_MAX_BY_FILE)
    ag024_max_total: int = AG024_MAX_TOTAL
    ag024_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG024_MAX_BY_FILE)
    ag025_max_parallel_shape_total: int = AG025_MAX_PARALLEL_SHAPE_TOTAL
    ag025_max_opspec_calls_total: int = AG025_MAX_OPSPEC_CALLS_TOTAL
    ag025_max_by_file: Mapping[str, tuple[int, int]] = field(
        default_factory=lambda: AG025_MAX_BY_FILE
    )

    @classmethod
    def zero(cls) -> RatchetCeilings:
        """Return strict zero-tolerance ceilings for all five ratchet rules."""
        return cls(
            0, _EMPTY_COUNTS, 0, _EMPTY_COUNTS, 0, _EMPTY_COUNTS, 0, _EMPTY_COUNTS,
            0, 0, _EMPTY_PAIRS,
        )


@dataclass(frozen=True, slots=True)
class _Finding:
    path: PurePosixPath
    line: int
    detail: str


class ScalarBaseline(TypedDict):
    total: int
    by_file: dict[str, int]


class Ag021Baseline(TypedDict):
    total: int
    by_file: dict[str, int]
    classes: list[str]


class Ag025Baseline(TypedDict):
    parallel_shape_total: int
    opspec_calls_total: int
    by_file: dict[str, tuple[int, int]]


RatchetBaselines = TypedDict(
    "RatchetBaselines",
    {
        "AG021-INH": Ag021Baseline,
        "AG022": ScalarBaseline,
        "AG023": ScalarBaseline,
        "AG024": ScalarBaseline,
        "AG025": Ag025Baseline,
    },
)


def _fingerprint(rule: str, path: PurePosixPath, detail: str) -> str:
    return sha256(f"{rule}:{path.as_posix()}:{detail}".encode()).hexdigest()[:FINGERPRINT_HEX_LEN]


def _parse_files(src_root: Path, paths: Sequence[Path]) -> list[tuple[PurePosixPath, ast.Module]]:
    sources = [(p, p.read_text(encoding="utf-8")) for p in paths if p.is_file()]
    if not sources:
        return []
    return [
        (PurePosixPath(path.relative_to(src_root).as_posix()), tree)
        for (path, _), tree in zip(sources, parse_cached_modules(sources), strict=True)
        if tree is not None
    ]


def _rglob_py(
    src_root: Path, rel_dirs: Sequence[str], extra_files: Sequence[str] = ()
) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for rel_dir in rel_dirs:
        directory = src_root / rel_dir
        if directory.is_dir():
            for path in sorted(directory.rglob("*.py")):
                if path not in seen:
                    seen.add(path)
                    found.append(path)
    for rel_file in extra_files:
        path = src_root / rel_file
        if path.is_file() and path not in seen:
            seen.add(path)
            found.append(path)
    return found


def _evaluate_ratchet(
    rule: str,
    findings: Sequence[_Finding],
    *,
    max_by_file: Mapping[str, int],
    max_total: int,
    label: str,
) -> list[Violation]:
    by_file: dict[str, list[_Finding]] = {}
    for item in sorted(findings, key=lambda f: (f.path.as_posix(), f.line, f.detail)):
        by_file.setdefault(item.path.as_posix(), []).append(item)

    violations: list[Violation] = []
    kept: list[_Finding] = []
    for rel_str in sorted(by_file):
        file_hits = by_file[rel_str]
        cap = 0 if max_total <= 0 else max(0, max_by_file.get(rel_str, 0))
        kept.extend(file_hits[:cap])
        for hit in file_hits[cap:]:
            msg = (
                f"{label} exceeded in {rel_str} ({len(file_hits)} > max {cap}): {hit.detail}"
                if cap > 0
                else f"{label} forbidden in {rel_str} (max 0): {hit.detail}"
            )
            violations.append(
                Violation(rule, hit.path, hit.line, _fingerprint(rule, hit.path, hit.detail), msg)
            )

    if max_total > 0 and len(kept) > max_total:
        total_count = len(findings)
        for hit in kept[max_total:]:
            msg = f"{label} repo total exceeded ({total_count} > max {max_total}): {hit.detail}"
            violations.append(
                Violation(rule, hit.path, hit.line, _fingerprint(rule, hit.path, hit.detail), msg)
            )
    return violations


def _count_by_file(findings: Sequence[_Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in findings:
        key = item.path.as_posix()
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# AG021: Ban concrete entity subclassing in sim/ir/ and sim/prediction/operators/
# ---------------------------------------------------------------------------

def _extract_base_name(expr: ast.expr) -> str:
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ast.unparse(expr)


def _scan_ag021(src_root: Path) -> list[_Finding]:
    findings: list[_Finding] = []
    for rel, tree in _parse_files(src_root, _rglob_py(src_root, (_SIM_IR_DIR, _SIM_OPERATORS_DIR))):
        class_defs = sorted(
            (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)),
            key=lambda c: (c.lineno, c.name),
        )
        typed_dicts: set[str] = {"TypedDict"}
        exceptions: set[str] = {"Exception", "BaseException"}
        changed = True
        while changed:
            changed = False
            for cls in class_defs:
                bases = [_extract_base_name(b) for b in cls.bases]
                if cls.name not in typed_dicts and any(b in typed_dicts for b in bases):
                    typed_dicts.add(cls.name)
                    changed = True
                if cls.name not in exceptions and any(
                    b in exceptions or b.endswith("Error") for b in bases
                ):
                    exceptions.add(cls.name)
                    changed = True

        for cls in class_defs:
            if not cls.bases:
                continue
            bases = [_extract_base_name(b) for b in cls.bases]
            if "Protocol" in bases or any(b in exceptions or b.endswith("Error") for b in bases):
                continue
            disallowed = [
                b for b in bases
                if b not in _AG021_ALLOWED_BASES and b not in typed_dicts and not b.endswith("Fields")
            ]
            if disallowed:
                findings.append(_Finding(rel, cls.lineno, f"class {cls.name}({', '.join(disallowed)})"))
    return findings


# ---------------------------------------------------------------------------
# AG022: Ban bare str precision / closed-enum fields on dataclasses
# ---------------------------------------------------------------------------

def _is_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        fn = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(fn, ast.Name) and fn.id == "dataclass") or (
            isinstance(fn, ast.Attribute) and fn.attr == "dataclass"
        ):
            return True
    return False


def _is_ag022_target_field(name: str) -> bool:
    if name.endswith(_AG022_EXCLUDED_SUFFIXES) or any(s in name for s in _AG022_EXCLUDED_SUBSTRINGS):
        return False
    return (
        name in _AG022_EXACT_FIELDS
        or name.endswith(_AG022_FIELD_SUFFIXES)
        or name.startswith(_AG022_FIELD_PREFIXES)
    )


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _is_bare_str_text(text: str) -> bool:
    s = text.strip()
    while len(s) >= 2 and ((s[0] == s[-1] and s[0] in ("'", '"')) or (s[0] == "(" and s[-1] == ")")):
        inner_candidate = s[1:-1].strip()
        if s[0] == "(" and len(_split_top_level(inner_candidate, ")")) > 1:
            break
        s = inner_candidate
    if s == "str":
        return True
    pipe_parts = _split_top_level(s, "|")
    if len(pipe_parts) > 1:
        non_none = [p.strip() for p in pipe_parts if p.strip() != "None"]
        return bool(non_none) and all(_is_bare_str_text(p) for p in non_none)
    if s.endswith("]") and "[" in s:
        open_idx = s.index("[")
        outer = s[:open_idx].strip().rsplit(".", 1)[-1]
        inner = s[open_idx + 1 : -1].strip()
        if outer == "ClassVar":
            return False
        if outer in _AG022_SINGLE_ARG_CONTAINERS:
            return _is_bare_str_text(inner)
        if outer == "Union":
            elts = [p.strip() for p in _split_top_level(inner, ",") if p.strip() != "None"]
            return bool(elts) and all(_is_bare_str_text(e) for e in elts)
        if outer == "tuple":
            elts = [p.strip() for p in _split_top_level(inner, ",") if p.strip() != "..."]
            return bool(elts) and all(_is_bare_str_text(e) for e in elts)
    return False


def _is_bare_str_annotation(ann: ast.expr) -> bool:
    return _is_bare_str_text(ast.unparse(ann))


def _scan_ag022(src_root: Path) -> list[_Finding]:
    findings: list[_Finding] = []
    for rel, tree in _parse_files(src_root, _rglob_py(src_root, (_SIM_IR_DIR,), (_SCHEMA_TENSORS_REL,))):
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ClassDef) and _is_dataclass(node)):
                continue
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and _is_ag022_target_field(stmt.target.id)
                    and _is_bare_str_annotation(stmt.annotation)
                ):
                    findings.append(
                        _Finding(rel, stmt.lineno, f"{node.name}.{stmt.target.id}: {ast.unparse(stmt.annotation)}")
                    )
    return findings


# ---------------------------------------------------------------------------
# AG023: Cap hand-emitted Slice / ViewCopy / InplaceCopy / TensorMove in frontend
# ---------------------------------------------------------------------------

def _is_symbols_module(module: str | None) -> bool:
    if not module:
        return False
    tail = module.rsplit(".", 1)[-1]
    return tail in _AG023_SYMBOL_MODULES


def _scan_ag023(src_root: Path) -> list[_Finding]:
    findings: list[_Finding] = []
    for rel, tree in _parse_files(src_root, _rglob_py(src_root, (_SIM_FRONTEND_DIR,))):
        doc_ids = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)
        }
        symbol_aliases: set[str] = set(_AG023_SYMBOL_MODULES)
        imported_ops: dict[str, tuple[int, str, str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_symbols_module(alias.name):
                        symbol_aliases.add(alias.asname or alias.name.rsplit(".", 1)[-1])
            elif isinstance(node, ast.ImportFrom):
                if _is_symbols_module(node.module):
                    for alias in node.names:
                        if alias.name in _AG023_BANNED_OPS:
                            local = alias.asname or alias.name
                            imported_ops[local] = (node.lineno, alias.name, node.module or "symbols")
                else:
                    for alias in node.names:
                        if alias.name in _AG023_SYMBOL_MODULES:
                            symbol_aliases.add(alias.asname or alias.name)

        used_imported: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in doc_ids and node.value in _AG023_BANNED_LITERALS
            ):
                findings.append(_Finding(rel, node.lineno, f"literal {node.value!r}"))
            elif (
                isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                and node.attr in _AG023_BANNED_OPS
                and (
                    (isinstance(node.value, ast.Name) and node.value.id in symbol_aliases)
                    or (isinstance(node.value, ast.Attribute) and node.value.attr in _AG023_SYMBOL_MODULES)
                )
            ):
                findings.append(_Finding(rel, node.lineno, f"symbol {ast.unparse(node)}"))
            elif (
                isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                and node.id in imported_ops
            ):
                used_imported.add(node.id)
                _, orig_name, mod_name = imported_ops[node.id]
                findings.append(_Finding(rel, node.lineno, f"imported symbol {orig_name} ({mod_name})"))
        for local, (lineno, orig_name, mod_name) in sorted(imported_ops.items()):
            if local not in used_imported:
                findings.append(_Finding(rel, lineno, f"import {orig_name} from {mod_name}"))
    return findings


# ---------------------------------------------------------------------------
# AG024: Cap OpSpec / declared_work cost-scalar reads
# ---------------------------------------------------------------------------

def _target_names(target: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}


def _is_declared_work_expr(expr: ast.expr | None, aliases: frozenset[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    if isinstance(expr, ast.Attribute) and expr.attr == "declared_work":
        return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
        return fn_name == "replace" and bool(expr.args) and _is_declared_work_expr(expr.args[0], aliases)
    return False


def _named_expr_dw_aliases(expr: ast.expr, aliases: frozenset[str]) -> set[str]:
    added: set[str] = set()
    for sub in ast.walk(expr):
        if isinstance(sub, ast.NamedExpr) and _is_declared_work_expr(sub.value, aliases | added):
            added.add(sub.target.id)
    return added


def _scan_ag024_node(
    node: ast.AST, aliases: frozenset[str], rel: PurePosixPath, hits: list[_Finding]
) -> None:
    if isinstance(node, ast.Attribute):
        _scan_ag024_node(node.value, aliases, rel, hits)
        if not isinstance(node.ctx, ast.Load):
            return
        if isinstance(node.value, ast.Attribute) and node.value.attr == "declared_work":
            hits.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} (declared_work)"))
        elif (
            isinstance(node.value, ast.Name) and node.value.id in aliases
            and node.attr in _AG024_DECLARED_WORK_ATTRS
        ):
            hits.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} (declared_work alias)"))
        elif (
            node.attr in _AG024_OPSPEC_SCALARS
            and isinstance(node.value, ast.Name) and node.value.id in _AG024_OPSPEC_RECEIVERS
        ):
            hits.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} (OpSpec scalar)"))
        return
    if isinstance(node, ast.BoolOp):
        running = aliases
        for value in node.values:
            _scan_ag024_node(value, running, rel, hits)
            running = running | _named_expr_dw_aliases(value, running)
        return
    if isinstance(node, ast.Lambda):
        for expr in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            _scan_ag024_node(expr, aliases, rel, hits)
        params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if node.args.vararg is not None:
            params.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            params.add(node.args.kwarg.arg)
        _scan_ag024_node(node.body, aliases - params, rel, hits)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        comp_aliases = aliases
        for gen in node.generators:
            _scan_ag024_node(gen.iter, comp_aliases, rel, hits)
            comp_aliases = comp_aliases - _target_names(gen.target)
            for if_expr in gen.ifs:
                _scan_ag024_node(if_expr, comp_aliases, rel, hits)
        if isinstance(node, ast.DictComp):
            _scan_ag024_node(node.key, comp_aliases, rel, hits)
            _scan_ag024_node(node.value, comp_aliases, rel, hits)
        else:
            _scan_ag024_node(node.elt, comp_aliases, rel, hits)
        return
    for child in ast.iter_child_nodes(node):
        _scan_ag024_node(child, aliases, rel, hits)


def _scan_ag024_stmts(
    stmts: Sequence[ast.stmt], aliases: set[str], rel: PurePosixPath, hits: list[_Finding]
) -> None:
    for stmt in stmts:
        frozen = frozenset(aliases)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in (
                *stmt.decorator_list, *stmt.args.defaults,
                *(d for d in stmt.args.kw_defaults if d is not None),
            ):
                _scan_ag024_node(expr, frozen, rel, hits)
            _scan_ag024_stmts(stmt.body, set(), rel, hits)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _scan_ag024_node(dec, frozen, rel, hits)
            _scan_ag024_stmts(stmt.body, set(), rel, hits)
        elif isinstance(stmt, ast.Assign):
            walrus_dw = _named_expr_dw_aliases(stmt.value, frozen)
            _scan_ag024_node(stmt.value, frozen | walrus_dw, rel, hits)
            aliases.update(walrus_dw)
            is_dw = _is_declared_work_expr(stmt.value, frozenset(aliases))
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    aliases.add(target.id) if is_dw else aliases.discard(target.id)
                else:
                    aliases.difference_update(_target_names(target))
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                walrus_dw = _named_expr_dw_aliases(stmt.value, frozen)
                _scan_ag024_node(stmt.value, frozen | walrus_dw, rel, hits)
                aliases.update(walrus_dw)
            if isinstance(stmt.target, ast.Name):
                if _is_declared_work_expr(stmt.value, frozenset(aliases)):
                    aliases.add(stmt.target.id)
                else:
                    aliases.discard(stmt.target.id)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                aliases.difference_update(_target_names(target))
        elif isinstance(stmt, (ast.If, ast.While)):
            test_dw = _named_expr_dw_aliases(stmt.test, frozen)
            _scan_ag024_node(stmt.test, frozen | test_dw, rel, hits)
            body_aliases = set(aliases) | test_dw
            else_aliases = set(aliases) | test_dw
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits)
            aliases.update(body_aliases | else_aliases)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _scan_ag024_node(stmt.iter, frozen, rel, hits)
            body_aliases = set(aliases) - _target_names(stmt.target)
            else_aliases = set(aliases)
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits)
            aliases.update(body_aliases | else_aliases)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_aliases = set(aliases)
            for item in stmt.items:
                _scan_ag024_node(item.context_expr, frozen, rel, hits)
                if item.optional_vars is not None:
                    body_aliases.difference_update(_target_names(item.optional_vars))
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits)
            aliases.update(body_aliases)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            body_aliases = set(aliases)
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits)
            post = set(body_aliases)
            for handler in stmt.handlers:
                h_aliases = set(aliases)
                if handler.name is not None:
                    h_aliases.discard(handler.name)
                _scan_ag024_stmts(handler.body, h_aliases, rel, hits)
                post.update(h_aliases)
            else_aliases = set(body_aliases)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits)
            post.update(else_aliases)
            final_aliases = set(post)
            _scan_ag024_stmts(stmt.finalbody, final_aliases, rel, hits)
            aliases.update(final_aliases)
        elif isinstance(stmt, ast.Match):
            _scan_ag024_node(stmt.subject, frozen, rel, hits)
            post = set(aliases)
            for case in stmt.cases:
                if case.guard is not None:
                    _scan_ag024_node(case.guard, frozen, rel, hits)
                case_aliases = set(aliases)
                _scan_ag024_stmts(case.body, case_aliases, rel, hits)
                post.update(case_aliases)
            aliases.update(post)
        else:
            for child in ast.iter_child_nodes(stmt):
                _scan_ag024_node(child, frozen, rel, hits)


def _scan_ag024(src_root: Path) -> list[_Finding]:
    findings: list[_Finding] = []
    for rel, tree in _parse_files(src_root, _rglob_py(src_root, (_SIM_OPERATORS_DIR,), (_HUB_LOWERING_REL,))):
        _scan_ag024_stmts(tree.body, set(), rel, findings)
    return findings


# ---------------------------------------------------------------------------
# AG025: Cap legacy hand-filled parallel shape fields & direct OpSpec( calls
# ---------------------------------------------------------------------------

def _scan_ag025(src_root: Path) -> tuple[list[_Finding], list[_Finding]]:
    shape_findings: list[_Finding] = []
    opspec_findings: list[_Finding] = []
    for rel, tree in _parse_files(src_root, _rglob_py(src_root, (_SIM_FRONTEND_DIR,))):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = (
                    fn.id if isinstance(fn, ast.Name)
                    else fn.attr if isinstance(fn, ast.Attribute)
                    else ast.unparse(fn)
                )
                if fn_name == "OpSpec":
                    opspec_findings.append(_Finding(rel, node.lineno, "direct OpSpec(...) call"))
                    for idx, field_name in _AG025_OPSPEC_POSITIONAL_SHAPES:
                        if idx < len(node.args) and not any(
                            isinstance(a, ast.Starred) for a in node.args[:idx]
                        ):
                            shape_findings.append(
                                _Finding(rel, node.args[idx].lineno, f"OpSpec(..., positional {field_name})")
                            )
                for kw in node.keywords:
                    if kw.arg is not None and kw.arg in _AG025_PARALLEL_SHAPE_FIELDS:
                        shape_findings.append(_Finding(rel, kw.lineno, f"{fn_name}(..., {kw.arg}=...)"))
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and node.attr in _AG025_PARALLEL_SHAPE_FIELDS
            ):
                shape_findings.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} = ..."))
    return shape_findings, opspec_findings


# ---------------------------------------------------------------------------
# Public entrypoints & standalone CLI
# ---------------------------------------------------------------------------

def measure_ratchet_baselines(repo_root: Path) -> RatchetBaselines:
    """Measure live AG021..AG025 baselines across ``repo_root`` for Gate B/C audits."""
    src_root = resolve_sim_src_root(repo_root.resolve())
    ag021 = _scan_ag021(src_root)
    ag022 = _scan_ag022(src_root)
    ag023 = _scan_ag023(src_root)
    ag024 = _scan_ag024(src_root)
    ag025_shapes, ag025_opspecs = _scan_ag025(src_root)
    shape_counts = _count_by_file(ag025_shapes)
    opspec_counts = _count_by_file(ag025_opspecs)
    return {
        "AG021-INH": {
            "total": len(ag021),
            "by_file": _count_by_file(ag021),
            "classes": sorted(f"{f.path.as_posix()}:{f.line}:{f.detail}" for f in ag021),
        },
        "AG022": {"total": len(ag022), "by_file": _count_by_file(ag022)},
        "AG023": {"total": len(ag023), "by_file": _count_by_file(ag023)},
        "AG024": {"total": len(ag024), "by_file": _count_by_file(ag024)},
        "AG025": {
            "parallel_shape_total": len(ag025_shapes),
            "opspec_calls_total": len(ag025_opspecs),
            "by_file": {
                rel: (shape_counts.get(rel, 0), opspec_counts.get(rel, 0))
                for rel in sorted(set(shape_counts) | set(opspec_counts))
            },
        },
    }


def check_ratchet_gates(
    repo_root: Path,
    *,
    ceilings: RatchetCeilings | None = None,
    rules: frozenset[str] | None = None,
) -> list[Violation]:
    """Run AG021-INH and AG022..AG025 AST ratchet governance gates against ``repo_root``."""
    cfg = RatchetCeilings() if ceilings is None else ceilings
    active = ALL_RATCHET_RULES if rules is None else rules
    src_root = resolve_sim_src_root(repo_root.resolve())
    violations: list[Violation] = []

    scalar_specs = (
        (RULE_AG021, _scan_ag021, cfg.ag021_max_by_file, cfg.ag021_max_total, "concrete entity subclass"),
        (RULE_AG022, _scan_ag022, cfg.ag022_max_by_file, cfg.ag022_max_total, "bare str precision/enum dataclass field"),
        (RULE_AG023, _scan_ag023, cfg.ag023_max_by_file, cfg.ag023_max_total, "hand-emitted Slice/ViewCopy/InplaceCopy/TensorMove"),
        (RULE_AG024, _scan_ag024, cfg.ag024_max_by_file, cfg.ag024_max_total, "OpSpec/declared_work cost-scalar read"),
    )
    for rule_id, scanner, by_file, total_cap, label in scalar_specs:
        if rule_id in active:
            violations.extend(_evaluate_ratchet(
                rule_id, scanner(src_root), max_by_file=by_file, max_total=total_cap, label=label,
            ))

    if RULE_AG025 in active:
        shape_findings, opspec_findings = _scan_ag025(src_root)
        violations.extend(_evaluate_ratchet(
            RULE_AG025, shape_findings,
            max_by_file={k: v[0] for k, v in cfg.ag025_max_by_file.items()},
            max_total=cfg.ag025_max_parallel_shape_total,
            label="legacy parallel shape field",
        ))
        violations.extend(_evaluate_ratchet(
            RULE_AG025, opspec_findings,
            max_by_file={k: v[1] for k, v in cfg.ag025_max_by_file.items()},
            max_total=cfg.ag025_max_opspec_calls_total,
            label="direct OpSpec(...) construction",
        ))

    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AG021-INH, AG022..AG025 MindIE-Sim AST ratchet governance gates"
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--measure", action="store_true", help="print measured baselines as JSON and exit 0")
    parser.add_argument("--zero", action="store_true", help="audit against zero ceilings")
    args = parser.parse_args(argv)

    if args.measure:
        print(json.dumps(measure_ratchet_baselines(args.root), indent=2, sort_keys=True))
        return EXIT_OK

    ceilings = RatchetCeilings.zero() if args.zero else RatchetCeilings()
    violations = check_ratchet_gates(args.root, ceilings=ceilings)
    for item in violations:
        print(f"{item.rule} {item.path.as_posix()}:{item.line} [{item.fingerprint}] {item.message}")
    print(f"AG021-INH..AG025 ratchet governance violations: {len(violations)}")
    return EXIT_OK if not violations else EXIT_VIOLATIONS


if __name__ == "__main__":
    raise SystemExit(main())
