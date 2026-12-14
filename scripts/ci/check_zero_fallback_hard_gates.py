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

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of the Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Deterministic AST, JSON & contract hard CI gate suite (`ZH001`..`ZH008`).

[Invariants]
- Pure Python 3.11+ stdlib (`ast`, `json`, `re`, `subprocess`, `pathlib`); zero external deps.
- Encodes every verified fallback, two-skins, Spine-starvation, physics-accounting,
  primitive-table, and anti-mock regression class directly in executable code so CI fails
  closed without relying on agent prompt discipline:
  - `ZH001`: Bans sunsetted 310P `npu_reshape_and_cache` / two-skins symbols & excuse strings
    across Python, JSON ABI matrices, and `corpora/` knowledge units.
  - `ZH002`: Validates `cann_abi_matrix_{a2,a3,a5}.json` self-consistency (bans `V4`/`V5`
    `abi_id` vs `symbol_or_kernel` version lies & verifies `available_on_device` coverage in
    `mindie_agent.contracts.abi_registry`).
  - `ZH003`: AST-enforces upstream Spine completeness on every `OpSpec(...)` constructor call
    (`precision_abi=` required and non-empty `dtype=` required).
  - `ZH004`: AST-bans hidden dict `.get(key, <default>)`, `x or <literal>`, banned fallback
    constants/helpers (`_fallback_*`, `DEFAULT_FALLBACK_*`, `_ROW_FALLBACKS`,
    `degraded_fallbacks`, `full_capture_fallback`, `nominal_fallback`, `fallback_note`,
    `fallback_resolver`) across `sim/` and `profiler/` (with explicit verified B3-C guard allow-list).
  - `ZH005`: AST-bans broad `except` handlers in `sim/` and `profiler/` that silently catch
    errors and return/assign fallback values (`"ring"`, `"bf16"`, `"analytical"`, `{}`) instead
    of failing closed.
  - `ZH006`: AST anti-mock ratchet across `tests/` (`unittest.mock`, `MagicMock`, `Mock`,
    `AsyncMock`, `patch`, `monkeypatch.setattr`, `class Fake*/Dummy*/Stub*`).
  - `ZH007`: Validates `sim/_data/primitives/*.json` (`P18_hccl_collective_band` must not have
    `group_max <= 2` or empty `curves_by_topology={}`; `P15_rts_stars` must not have `null`
    `aic_first_issue_ns` or `host_submit_burst_ns`).
  - `ZH008`: Structural guards against verified `XRAY-12/13` export & roofline regressions
    (per-GEMM L2 subtraction in `_matrix_dram_floor`, `EXPOSED_BUCKET_MAP["launch"] = "host_bubble"`,
    inverted `aft_ns - raw_aft_ns` hidden time sign, and parallel ABI re-mapping).
- Modes:
  - `--strict`: Full-repo zero-violation gate (exit `1` on ANY finding across the repository).
  - `--base <git-ref>` (default ratchet mode for `pre_gate_check.py`): Fails closed (`exit 1`)
    on ANY newly introduced or increased violation in changed files compared to `<git-ref>`,
    and strictly enforces zero tolerance on newly touched `ZH001` (310P two-skins) & `ZH008`.
[Timeouts & Locks] Pure read-only static scan (<3s full repo); zero locks, zero writes.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Final

ROOT = Path(__file__).resolve().parents[2]

RULES: Final[dict[str, tuple[str, str]]] = {
    "ZH001": ("P0", "Sunsetted 310P npu_reshape_and_cache or two-skins alias excuse"),
    "ZH002": ("P0", "ABI matrix abi_id vs symbol_or_kernel version lie or missing abi_signatures coverage"),
    "ZH003": ("P0", "OpSpec(...) constructor missing precision_abi or non-empty dtype (Spine starvation)"),
    "ZH004": ("P0", "Silent fallback helper, constant, dict .get() default, or 'or <literal>' substitution"),
    "ZH004_DIFF_GET_DEFAULT": ("P0", "New dict .get() default silently substitutes a missing field"),
    "ZH005": ("P0", "Broad except handler silently returning/assigning fallback value instead of raising"),
    "ZH006": ("P1", "Mock/Fake/Stub/monkeypatch contamination in tests (monotonic anti-mock ratchet)"),
    "ZH007": ("P0", "Incomplete silicon primitive calibration table (empty P18 bands or null P15 floor)"),
    "ZH008": ("P0", "Verified roofline/export physics or single-truth accounting regression"),
    "ZH009": ("P0", "Anti-test-gutting ratchet: deleted test functions or assertions while reducing mocks"),
}

_SKIP_DIRS: Final[frozenset[str]] = frozenset({
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
})

# Self-exclusions: gate scripts and their negative test suites legitimately embed banned tokens as test data.
_SELF_EXEMPT_PATHS: Final[frozenset[str]] = frozenset({
    "scripts/ci/check_zero_fallback_hard_gates.py",
    "scripts/ci/check_no_weak_optional_fallback.py",
    "scripts/ci/check_no_silent_fallback.py",
    "tests/scripts/test_zero_fallback_hard_gates.py",
    "tests/scripts/test_check_no_silent_fallback.py",
    "tests/scripts/test_no_silent_fallback.py",
    "tests/scripts/test_pre_gate_and_reseal.py",
})

# Verified B3-C non-fallback guards/detectors/protocols (FALLBACK_ROOT_CAUSE_SPINE_ANALYSIS.md).
_ZH004_GUARD_ALLOWLIST: Final[dict[str, frozenset[str]]] = {
    "mindie_agent/check/checkpoint.py": frozenset({"_fallback_dtype_tag"}),
    "mindie_agent/coord/fleet_probe.py": frozenset({"_parse_hbm_fallback_section"}),
    "mindie_agent/core/dfx_trace.py": frozenset({"_is_explicit_fallback_slug"}),
    "mindie_agent/profiler/abi/op_abi_binding.py": frozenset({"fallback_reason"}),
    "mindie_agent/profiler/analyze/advisor_rules.py": frozenset({"scan_aicpu_fallbacks"}),
    "mindie_agent/profiler/bench/operators_common.py": frozenset({"fallback_alloc"}),
    "mindie_agent/profiler/bench/subgraph_runtime.py": frozenset({"_check_host_fallback"}),
    "mindie_agent/remote/auth.py": frozenset({"resolve_fallback_secret", "reinstall_key_with_fallback"}),
    # CaptureRule._fallback is legitimate runtime ACLGraph -> Piecewise/Eager bucket fallback (B2-C).
    "mindie_agent/sim/schema/stack.py": frozenset({"_fallback"}),
}

_ZH001_BANNED_TOKENS: Final[tuple[tuple[str, str], ...]] = (
    ("npu_reshape_and_cache", "Sunsetted 310P op `npu_reshape_and_cache`; use `aclnnScatterPaKvCache` / `npu_scatter_pa_kv_cache`"),
    ("aclnnReshapeAndCache", "Sunsetted 310P CANN symbol `aclnnReshapeAndCache`; use `aclnnScatterPaKvCache`"),
    ("ReshapeAndCacheNdKernel", "Sunsetted 310P kernel `ReshapeAndCacheNdKernel`"),
    ("kv_reshape_and_cache", "Sunsetted 310P cache variant `kv_reshape_and_cache`; use real scatter/cache variant"),
    ("_RESHAPE_AND_CACHE", "Sunsetted 310P ABI alias `_RESHAPE_AND_CACHE`"),
    ("_SCATTER_PA_INT8_NZ", "Two-skins alias `_SCATTER_PA_INT8_NZ` routing ScatterPa onto reshape_and_cache"),
    ("The catalog ID names the reshape-and-cache", "Two-skins self-justifying excuse comment in ABI matrix"),
)

_VERSION_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(r"(V\d+)(?:WeightNz|Nz|Nd|Arch\d+)?$")

_SIM_PROF_PREFIXES: Final[tuple[str, ...]] = (
    "mindie_agent/sim/",
    "mindie_agent/profiler/",
)
_GET_DEFAULT_RULE = "ZH004_DIFF_GET_DEFAULT"
_DEV_PREFIX = "scripts/dev/"
_GET_DEFAULT_PREFIXES = (*_SIM_PROF_PREFIXES, "mindie_agent/contracts/", "mindie_agent/integrations/", _DEV_PREFIX)
_FORBIDDEN_JSON_BOUNDARIES = tuple(f"mindie_agent/sim/{part}/" for part in ("prediction", "hub", "ir", "stacks"))
_JSON_BOUNDARY = "# JSON_INGRESS_BOUNDARY:"
_ADJACENCY_NAMES = frozenset({
    "adj", "adjacency", "adjacency_list", "dependencies", "predecessors", "successors", "neighbors",
})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

_BANNED_FALLBACK_IDENTIFIERS: Final[frozenset[str]] = frozenset({
    "DEFAULT_FALLBACK_DTYPE",
    "FALLBACK_ACTIVATION",
    "FALLBACK_OUTPUT",
    "_EMBED_FALLBACK_DTYPE",
    "_DEFAULT_CONTEXT_FALLBACK",
    "_ROW_FALLBACKS",
    "_fallback_bf16_with_reason",
    "_fallback_direct_band",
    "fallback_note",
    "fallback_resolver",
    "fallback_dt",
    "fallback_algo",
    "fallback_band",
})

_BANNED_FALLBACK_STRINGS: Final[frozenset[str]] = frozenset({
    "degraded_fallbacks",
    "full_capture_fallback",
    "auto_step_full_range_fallback",
    "msprof_fallback_collects_application_range_without_steady_step_gate",
    "nominal_fallback",
})

_SENSITIVE_DICT_KEYS: Final[frozenset[str]] = frozenset({
    "dtype",
    "torch_dtype",
    "weight_dtype",
    "activation_dtype",
    "act_dtype",
    "input_dtype",
    "output_dtype",
    "out_dtype",
    "compute_dtype",
    "kv_dtype",
    "kv_cache_dtype",
    "cache_dtype",
    "beta_dtype",
    "kg_dtype",
    "scale_dtype",
    "comm_protocol",
    "collective_algo",
    "algorithm",
    "context_len",
    "max_seq_len",
    "head_dim",
    "hidden_size",
    "window_basis",
})

_FORBIDDEN_DEFAULT_STRS: Final[frozenset[str]] = frozenset({
    "bf16",
    "fp16",
    "fp32",
    "int8",
    "bfloat16",
    "float16",
    "float32",
    "BF16",
    "FP16",
    "FP32",
    "INT8",
    "ring",
    "analytical",
    "full_capture_fallback",
    "nominal_fallback",
})

_FORBIDDEN_DEFAULT_INTS: Final[frozenset[int]] = frozenset({
    128,
    2048,
    4096,
})

_FORBIDDEN_DEFAULT_CONST_NAMES: Final[frozenset[str]] = frozenset({
    "FLOAT32",
    "FLOAT16",
    "BFLOAT16",
    "FP32",
    "FP16",
    "BF16",
    "INT8",
    "INT4",
    "FP8",
    "DEFAULT_DTYPE",
    "DEFAULT_OUTPUT_DTYPE",
    "DEFAULT_INPUT_DTYPE",
})


def _forbidden_default_label(node: ast.AST, *, allow_ints: bool = False) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str) and node.value in _FORBIDDEN_DEFAULT_STRS:
            return repr(node.value)
        if allow_ints and isinstance(node.value, int) and not isinstance(node.value, bool) and node.value in _FORBIDDEN_DEFAULT_INTS:
            return repr(node.value)
    if isinstance(node, ast.Name) and node.id.upper() in _FORBIDDEN_DEFAULT_CONST_NAMES:
        return node.id
    return None

_OR_SENSITIVE_NAME_TOKENS: Final[tuple[str, ...]] = (
    "dtype",
    "quant",
    "algo",
    "protocol",
    "basis",
    "window",
    "precision",
)

_MOCK_IMPORT_NAMES: Final[frozenset[str]] = frozenset({
    "MagicMock",
    "Mock",
    "AsyncMock",
    "NonCallableMock",
    "NonCallableMagicMock",
    "PropertyMock",
    "patch",
})

_FAKE_CLASS_PREFIXES: Final[tuple[str, ...]] = ("Fake", "Dummy", "Stub", "Mock")

_TRY_NODE_TYPES: Final[tuple[type[ast.AST], ...]] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)

_BROAD_EXCEPT_NAMES: Final[frozenset[str]] = frozenset({
    "Exception",
    "ModelingError",
    "KeyError",
    "ValueError",
    "LookupError",
    "TypeError",
    "AttributeError",
    "RuntimeError",
})


@dataclass(frozen=True, slots=True)
class HardGateFinding:
    rule: str
    severity: str
    path: str
    line: int
    symbol: str
    snippet: str
    message: str
    canonical_call: str = ""
    end_line: int = 0


def _snippet(lines: list[str], lineno: int) -> str:
    if 0 < lineno <= len(lines):
        return lines[lineno - 1].strip()[:180]
    return ""


def _is_sim_or_prof_prod(rel: str) -> bool:
    return rel.startswith(_SIM_PROF_PREFIXES) and rel.endswith(".py")


def _extract_attr_or_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _fold_str_concat(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_str_concat(node.left)
        right = _fold_str_concat(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _scan_zh001_text(rel: str, text: str) -> list[HardGateFinding]:
    if rel in _SELF_EXEMPT_PATHS:
        return []
    if not (
        rel.startswith(("mindie_agent/", "corpora/", "tests/"))
        and rel.endswith((".py", ".json", ".md"))
    ):
        return []
    findings: list[HardGateFinding] = []
    seen: set[tuple[int, str]] = set()
    lines = text.splitlines()
    for idx, line in enumerate(lines, start=1):
        for token, msg in _ZH001_BANNED_TOKENS:
            if token in line:
                seen.add((idx, token))
                findings.append(
                    HardGateFinding(
                        rule="ZH001",
                        severity="P0",
                        path=rel,
                        line=idx,
                        symbol=token,
                        snippet=line.strip()[:180],
                        message=msg,
                    )
                )
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                    folded = _fold_str_concat(node)
                    if folded is None:
                        continue
                    for token, msg in _ZH001_BANNED_TOKENS:
                        if token in folded and (node.lineno, token) not in seen:
                            seen.add((node.lineno, token))
                            findings.append(
                                HardGateFinding(
                                    rule="ZH001",
                                    severity="P0",
                                    path=rel,
                                    line=node.lineno,
                                    symbol=token,
                                    snippet=_snippet(lines, node.lineno),
                                    message=f"{msg} (detected via AST string-concat folding)",
                                )
                            )
    return findings


def _scan_zh002_abi_matrix(rel: str, text: str, root: Path) -> list[HardGateFinding]:
    if not re.match(r"^mindie_agent/sim/_data/abi/cann_abi_matrix_a[235]\.json$", rel):
        return []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        return [
            HardGateFinding(
                rule="ZH002",
                severity="P0",
                path=rel,
                line=exc.lineno,
                symbol="json",
                snippet="",
                message=f"Malformed ABI matrix JSON: {exc.msg}",
            )
        ]

    entries = doc.get("entries")
    if not isinstance(entries, list):
        return []

    findings: list[HardGateFinding] = []
    lines = text.splitlines()

    def _find_line(needle: str) -> int:
        for i, ln in enumerate(lines, start=1):
            if needle in ln:
                return i
        return 1

    # Lazy-import contracts ABI registry to verify available_on_device coverage.
    lookup_abi = None
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        from mindie_agent.contracts.abi_registry import (  # type: ignore[import-not-found]
            lookup_abi_signature,
        )

        lookup_abi = lookup_abi_signature
    except Exception:
        lookup_abi = None

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_id = str(entry.get("entry_id") or "")
        abi_id = str(entry.get("abi_id") or "")
        sym = str(entry.get("symbol_or_kernel") or "")
        # 1. Detect version mismatch lies like abi_id="aclnnQuantMatmulV4" on symbol="aclnnQuantMatmulV5".
        m_abi = _VERSION_SUFFIX_RE.search(abi_id)
        m_sym = _VERSION_SUFFIX_RE.search(sym)
        if m_abi and m_sym and m_abi.group(1) != m_sym.group(1):
            ln = _find_line(entry_id or sym)
            findings.append(
                HardGateFinding(
                    rule="ZH002",
                    severity="P0",
                    path=rel,
                    line=ln,
                    symbol=entry_id or abi_id,
                    snippet=f"abi_id={abi_id!r} vs symbol_or_kernel={sym!r}",
                    message=(
                        f"Two-skins version lie in ABI matrix: abi_id={abi_id!r} ({m_abi.group(1)}) "
                        f"disagrees with symbol_or_kernel={sym!r} ({m_sym.group(1)})."
                    ),
                )
            )
        # 2. Verify available_on_device entries exist in contracts abi_signatures.
        if lookup_abi is not None and entry.get("available_on_device") is True:
            hit = lookup_abi(op_type=abi_id, name=sym)
            if hit is None:
                ln = _find_line(entry_id or sym)
                findings.append(
                    HardGateFinding(
                        rule="ZH002",
                        severity="P0",
                        path=rel,
                        line=ln,
                        symbol=entry_id or abi_id,
                        snippet=f"abi_id={abi_id!r}, symbol={sym!r}",
                        message=f"Available ABI entry `{abi_id}` / `{sym}` missing from contracts abi_signatures.",
                    )
                )
    return findings


_RETIRED_OPSPEC_BRIDGES: frozenset[str] = frozenset({
    "RankOps",
    "IterationWork",
    "emit_op_spec_bridge",
    "logical_nodes_to_ops_bridge",
    "bridge_op_to_logical",
    "bridge_ops_to_logical",
    "bridge_logical_to_op",
    "bridge_logical_to_ops",
})


def _scan_zh003_opspec(rel: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    if not (rel.startswith("mindie_agent/sim/") and rel.endswith(".py")):
        return []
    findings: list[HardGateFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = _extract_attr_or_name(node.func)
        if callee in _RETIRED_OPSPEC_BRIDGES:
            findings.append(
                HardGateFinding(
                    rule="ZH003",
                    severity="P0",
                    path=rel,
                    line=node.lineno,
                    symbol=callee,
                    snippet=_snippet(lines, node.lineno),
                    message=f"Retired OpSpec bridge `{callee}(...)` is permanently banned; use pure SSA LogicalOpNode.",
                )
            )
            continue
        if callee != "OpSpec":
            continue
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        if "precision_abi" not in kw_map:
            findings.append(
                HardGateFinding(
                    rule="ZH003",
                    severity="P0",
                    path=rel,
                    line=node.lineno,
                    symbol="OpSpec",
                    snippet=_snippet(lines, node.lineno),
                    message="OpSpec(...) constructor omits required `precision_abi=`; thread typed TensorPrecisionABI from Spine.",
                )
            )
        if "dtype" in kw_map:
            val = kw_map["dtype"]
            if isinstance(val, ast.Constant) and val.value == "":
                findings.append(
                    HardGateFinding(
                        rule="ZH003",
                        severity="P0",
                        path=rel,
                        line=node.lineno,
                        symbol="OpSpec.dtype",
                        snippet=_snippet(lines, node.lineno),
                        message='OpSpec(...) passes empty `dtype=""`; populate explicit dtype from ResolvedCheckpointQuant.',
                    )
                )
        elif len(node.args) == 0:
            findings.append(
                HardGateFinding(
                    rule="ZH003",
                    severity="P0",
                    path=rel,
                    line=node.lineno,
                    symbol="OpSpec.dtype",
                    snippet=_snippet(lines, node.lineno),
                    message="OpSpec(...) omits `dtype=`; pass explicit non-empty dtype.",
                )
            )
    return findings


def _scan_zh004_hidden_fallbacks(rel: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    if not _is_sim_or_prof_prod(rel) or rel in _SELF_EXEMPT_PATHS:
        return []
    allow_syms = _ZH004_GUARD_ALLOWLIST.get(rel, frozenset())
    findings: list[HardGateFinding] = []

    def _walk(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = f"{owner}.{node.name}" if owner else node.name
            if node.name not in allow_syms and (
                node.name.startswith("_fallback")
                or node.name.startswith("fallback_")
                or "fallback" in node.name.lower()
            ):
                findings.append(
                    HardGateFinding(
                        rule="ZH004",
                        severity="P0",
                        path=rel,
                        line=node.lineno,
                        symbol=fn,
                        snippet=_snippet(lines, node.lineno),
                        message=f"Banned fallback function `{node.name}`; fix upstream Spine contract or fail closed.",
                    )
                )
            for child in ast.iter_child_nodes(node):
                _walk(child, fn)
            return

        if isinstance(node, ast.ClassDef):
            cls = f"{owner}.{node.name}" if owner else node.name
            for child in node.body:
                _walk(child, cls)
            return

        # Banned fallback constant / variable definitions
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                tname = _extract_attr_or_name(tgt)
                if tname in _BANNED_FALLBACK_IDENTIFIERS and tname not in allow_syms:
                    findings.append(
                        HardGateFinding(
                            rule="ZH004",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=tname,
                            snippet=_snippet(lines, node.lineno),
                            message=f"Banned silent fallback identifier `{tname}`.",
                        )
                    )
        elif isinstance(node, ast.AnnAssign):
            tname = _extract_attr_or_name(node.target)
            if tname in _BANNED_FALLBACK_IDENTIFIERS and tname not in allow_syms:
                findings.append(
                    HardGateFinding(
                        rule="ZH004",
                        severity="P0",
                        path=rel,
                        line=node.lineno,
                        symbol=tname,
                        snippet=_snippet(lines, node.lineno),
                        message=f"Banned silent fallback identifier `{tname}`.",
                    )
                )

        # Banned fallback sentinel string literals
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in _BANNED_FALLBACK_STRINGS
            and owner.split(".")[-1] not in allow_syms
        ):
            findings.append(
                HardGateFinding(
                    rule="ZH004",
                    severity="P0",
                    path=rel,
                    line=node.lineno,
                    symbol=owner or "<module>",
                    snippet=_snippet(lines, node.lineno),
                    message=f"Banned silent fallback sentinel string {node.value!r}.",
                )
            )

        # Hidden dict.get("<sensitive_key>", <hardcoded literal or dtype constant>)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in _SENSITIVE_DICT_KEYS
        ):
            key = node.args[0].value
            default_label = _forbidden_default_label(node.args[1], allow_ints=True)
            if default_label is not None:
                findings.append(
                    HardGateFinding(
                        rule="ZH004",
                        severity="P0",
                        path=rel,
                        line=node.lineno,
                        symbol=owner or "<module>",
                        snippet=_snippet(lines, node.lineno),
                        message=(
                            f"Hidden dict `.get({key!r}, {default_label})` silently substitutes missing upstream contract field."
                        ),
                        canonical_call=ast.dump(node),
                        end_line=node.end_lineno or node.lineno,
                    )
                )

        # Hidden `x or "bf16"` / `x or FLOAT32` / `x or "ring"` / `x or "analytical"`
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) >= 2:
            last_label = _forbidden_default_label(node.values[-1])
            if last_label is not None:
                lhs_src = ast.unparse(node.values[0]).lower() if hasattr(ast, "unparse") else ""
                if any(tok in lhs_src for tok in _OR_SENSITIVE_NAME_TOKENS):
                    findings.append(
                        HardGateFinding(
                            rule="ZH004",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=owner or "<module>",
                            snippet=_snippet(lines, node.lineno),
                            message=f"Hidden `... or {last_label}` silently substitutes missing precision/protocol/basis field.",
                        )
                    )

        # Disguised `x.attr if hasattr(x, "attr") else ...` across both sim/ and profiler/
        if (
            isinstance(node, ast.IfExp)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "hasattr"
            and len(node.test.args) == 2
        ):
            findings.append(
                HardGateFinding(
                    rule="ZH004",
                    severity="P0",
                    path=rel,
                    line=node.lineno,
                    symbol=owner or "<module>",
                    snippet=_snippet(lines, node.lineno),
                    message="Disguised `if hasattr(obj, ...)` ternary fallback; type the upstream Spine contract directly.",
                )
            )

        # Hidden ternary `... if cond else "bf16"/FLOAT32/"analytical"/"ring"`
        if isinstance(node, ast.IfExp):
            for branch in (node.orelse, node.body):
                branch_label = _forbidden_default_label(branch)
                if branch_label is not None:
                    test_src = ast.unparse(node.test).lower() if hasattr(ast, "unparse") else ""
                    if any(tok in test_src for tok in _OR_SENSITIVE_NAME_TOKENS):
                        findings.append(
                            HardGateFinding(
                                rule="ZH004",
                                severity="P0",
                                path=rel,
                                line=node.lineno,
                                symbol=owner or "<module>",
                                snippet=_snippet(lines, node.lineno),
                                message=f"Hidden ternary fallback substituting {branch_label} for missing precision/protocol field.",
                            )
                        )
                        break

        for child in ast.iter_child_nodes(node):
            _walk(child, owner)

    _walk(tree, "")
    return findings


def _is_accumulator(call: ast.Call, parents: dict[ast.AST, ast.AST]) -> bool:
    expr = parents.get(call)
    default = call.args[1]
    arithmetic = (
        isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub))
        and isinstance(default, ast.Constant) and type(default.value) in (int, float) and default.value == 0
    )
    extremum = (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
        and expr.func.id in {"min", "max"} and call in expr.args and len(expr.args) >= 2
    )
    if not (arithmetic or extremum):
        return False
    assignment = parents.get(expr)
    if isinstance(assignment, ast.Assign):
        targets = assignment.targets
    elif isinstance(assignment, ast.AnnAssign):
        targets = [assignment.target]
    else:
        return False
    return any(
        isinstance(target, ast.Subscript)
        and ast.unparse(target.value) == ast.unparse(call.func.value)
        and ast.unparse(target.slice) == ast.unparse(call.args[0])
        for target in targets
    )


def _is_adjacency_read(call: ast.Call) -> bool:
    default = call.args[1]
    return (
        isinstance(default, (ast.Tuple, ast.List)) and not default.elts
        and _extract_attr_or_name(call.func.value).lstrip("_") in _ADJACENCY_NAMES
    )


def _scope_nodes(body: list[ast.stmt]) -> Iterator[ast.AST]:
    pending: list[ast.AST] = list(reversed(body))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (*_FUNCTIONS, ast.ClassDef, ast.Lambda)):
            pending.extend(reversed(list(ast.iter_child_nodes(node))))


def _validated_read(
    call: ast.Call, function: ast.FunctionDef | ast.AsyncFunctionDef, parents: dict[ast.AST, ast.AST],
) -> bool:
    read = ast.unparse(call)
    assignment = parents.get(call)
    names = {read}
    if isinstance(assignment, ast.Assign):
        names.update(ast.unparse(target) for target in assignment.targets if isinstance(target, ast.Name))
    elif isinstance(assignment, ast.AnnAssign) and isinstance(assignment.target, ast.Name):
        names.add(assignment.target.id)
    for guard in _scope_nodes(function.body):
        if not isinstance(guard, (ast.If, ast.Assert)) or guard.lineno < call.lineno:
            continue
        if (
            (isinstance(guard, ast.Assert) or isinstance(guard, ast.If)
             and any(isinstance(node, ast.Raise) for node in (*guard.body, *guard.orelse)))
            and any(isinstance(node, (ast.Name, ast.Call)) and ast.unparse(node) in names
                    for node in ast.walk(guard.test))
        ):
            return True
    return False


def _json_markers(source: str) -> dict[int, tuple[int, str]]:
    markers: dict[int, tuple[int, str]] = {}
    if _JSON_BOUNDARY in source:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and token.string.startswith(_JSON_BOUNDARY):
                line, col = token.start
                markers[line] = (col, token.string.removeprefix(_JSON_BOUNDARY).strip())
    return markers


def _forbidden_markers(rel: str, lines: list[str], markers: dict[int, tuple[int, str]]) -> list[HardGateFinding]:
    return [
        HardGateFinding(_GET_DEFAULT_RULE, "P0", rel, line, "JSON_INGRESS_BOUNDARY", _snippet(lines, line),
                        "JSON ingress boundary markers are forbidden in this simulator subtree.")
        for line in markers
    ]


def _scan_get_defaults(rel: str, tree: ast.AST, source: str, lines: list[str]) -> list[HardGateFinding]:
    if not rel.startswith(_GET_DEFAULT_PREFIXES):
        return []
    markers = _json_markers(source)
    forbidden = rel.startswith(_FORBIDDEN_JSON_BOUNDARIES)
    findings = _forbidden_markers(rel, lines, markers) if forbidden else []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    functions = {
        node for node in parents if isinstance(node, _FUNCTIONS)
        and (markers.get(node.lineno, (0, ""))[1] or (
            (marker := markers.get(node.lineno - 1)) is not None and marker[0] == node.col_offset and marker[1]
            and lines[node.lineno - 2].lstrip().startswith(_JSON_BOUNDARY)
        ))
    } if not forbidden else set()
    for call in ast.walk(tree):
        if not (
            isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "get"
            and len(call.args) == 2 and not any(isinstance(arg, ast.Starred) for arg in call.args)
        ):
            continue
        if _is_accumulator(call, parents) or _is_adjacency_read(call):
            continue
        scope = parents.get(call)
        while scope is not None and not isinstance(scope, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            scope = parents.get(scope)
        if isinstance(scope, _FUNCTIONS) and scope in functions and _validated_read(call, scope, parents):
            continue
        findings.append(HardGateFinding(
            _GET_DEFAULT_RULE, "P0", rel, call.lineno, scope.name if isinstance(scope, _FUNCTIONS) else "<module>",
            ast.unparse(call), "Dict .get() default silently substitutes a missing field; validate the field at ingress.",
            ast.dump(call), call.end_lineno or call.lineno,
        ))
    return findings


def _except_type_names(exc_type: ast.expr | None) -> set[str]:
    if exc_type is None:
        return {"BaseException"}
    if isinstance(exc_type, ast.Tuple):
        out: set[str] = set()
        for elt in exc_type.elts:
            out.update(_except_type_names(elt))
        return out
    name = _extract_attr_or_name(exc_type)
    return {name} if name else set()


def _handler_unconditionally_raises(handler: ast.ExceptHandler) -> bool:
    """Return True only if every exit path in `handler.body` terminates in a raise/return-error."""
    if not handler.body:
        return False
    return isinstance(handler.body[-1], ast.Raise)


def _scan_zh005_except_fallback(rel: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    if not _is_sim_or_prof_prod(rel) or rel in _SELF_EXEMPT_PATHS:
        return []
    findings: list[HardGateFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, _TRY_NODE_TYPES):
            continue
        for handler in node.handlers:
            names = _except_type_names(handler.type)
            if not (names & _BROAD_EXCEPT_NAMES or "BaseException" in names):
                continue
            if _handler_unconditionally_raises(handler):
                continue
            # Pattern A: Conditional swallow-by-prefix guard (`except ModelingError as exc: if not ...: raise`)
            if (
                len(handler.body) == 1
                and isinstance(handler.body[0], ast.If)
                and any(isinstance(s, ast.Raise) for s in handler.body[0].body)
                and not handler.body[0].orelse
            ):
                findings.append(
                    HardGateFinding(
                        rule="ZH005",
                        severity="P0",
                        path=rel,
                        line=handler.lineno,
                        symbol=f"except {','.join(sorted(names))}",
                        snippet=_snippet(lines, handler.body[0].lineno),
                        message=(
                            f"Conditional swallow guard in `except {sorted(names)}` silently suppresses matching errors "
                            "to fall through to downstream fallback code."
                        ),
                    )
                )
                continue
            # Pattern B: Handler directly returns/assigns fallback sentinel or calls fallback helper.
            for sub in ast.walk(handler):
                if (
                    isinstance(sub, ast.Constant)
                    and isinstance(sub.value, str)
                    and (sub.value in _FORBIDDEN_DEFAULT_STRS or sub.value in _BANNED_FALLBACK_STRINGS)
                ):
                    findings.append(
                        HardGateFinding(
                            rule="ZH005",
                            severity="P0",
                            path=rel,
                            line=handler.lineno,
                            symbol=f"except {','.join(sorted(names))}",
                            snippet=_snippet(lines, sub.lineno),
                            message=(
                                f"Exception handler swallows {sorted(names)} into silent fallback literal {sub.value!r} "
                                "instead of failing closed."
                            ),
                        )
                    )
                    break
                if isinstance(sub, ast.Call):
                    cname = _extract_attr_or_name(sub.func)
                    if cname in _BANNED_FALLBACK_IDENTIFIERS or cname.startswith("_fallback"):
                        findings.append(
                            HardGateFinding(
                                rule="ZH005",
                                severity="P0",
                                path=rel,
                                line=handler.lineno,
                                symbol=cname,
                                snippet=_snippet(lines, sub.lineno),
                                message=f"Exception handler calls banned fallback helper `{cname}` instead of failing closed.",
                            )
                        )
                        break
    return findings


def _scan_zh006_mocks(rel: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    if not (rel.startswith("tests/") and rel.endswith(".py")) or rel in _SELF_EXEMPT_PATHS:
        return []
    findings: list[HardGateFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "unittest.mock" in node.module:
            findings.append(
                HardGateFinding(
                    rule="ZH006",
                    severity="P1",
                    path=rel,
                    line=node.lineno,
                    symbol="unittest.mock",
                    snippet=_snippet(lines, node.lineno),
                    message="Mock import (`unittest.mock`) banned under anti-mock ratchet; use real CLI/profiling/SQLite/subprocess tests.",
                )
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "unittest.mock" or alias.name.endswith(".mock"):
                    findings.append(
                        HardGateFinding(
                            rule="ZH006",
                            severity="P1",
                            path=rel,
                            line=node.lineno,
                            symbol=alias.name,
                            snippet=_snippet(lines, node.lineno),
                            message=f"Mock import (`{alias.name}`) banned under anti-mock ratchet.",
                        )
                    )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("setattr", "delattr"):
                recv = _extract_attr_or_name(node.func.value)
                if recv == "monkeypatch":
                    findings.append(
                        HardGateFinding(
                            rule="ZH006",
                            severity="P1",
                            path=rel,
                            line=node.lineno,
                            symbol=f"monkeypatch.{node.func.attr}",
                            snippet=_snippet(lines, node.lineno),
                            message=f"`monkeypatch.{node.func.attr}` banned under anti-mock ratchet; test real execution paths.",
                        )
                    )
            elif isinstance(node.func, ast.Name) and node.func.id in _MOCK_IMPORT_NAMES:
                findings.append(
                    HardGateFinding(
                        rule="ZH006",
                        severity="P1",
                        path=rel,
                        line=node.lineno,
                        symbol=node.func.id,
                        snippet=_snippet(lines, node.lineno),
                        message=f"Mock constructor/decorator `{node.func.id}` banned under anti-mock ratchet.",
                    )
                )
        elif isinstance(node, ast.ClassDef) and node.name.lstrip("_").startswith(_FAKE_CLASS_PREFIXES):
            findings.append(
                HardGateFinding(
                    rule="ZH006",
                    severity="P1",
                    path=rel,
                    line=node.lineno,
                    symbol=node.name,
                    snippet=_snippet(lines, node.lineno),
                    message=f"Synthetic test double `class {node.name}` banned under anti-mock ratchet.",
                )
            )
    return findings


def _scan_zh007_primitives(rel: str, text: str) -> list[HardGateFinding]:
    if not re.match(r"^mindie_agent/sim/_data/primitives/arch(22_a3_9362|35_a5_950dt)\.json$", rel):
        return []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return []
    findings: list[HardGateFinding] = []
    prims = doc.get("primitives") if isinstance(doc.get("primitives"), dict) else doc
    if not isinstance(prims, dict):
        return []
    p18 = prims.get("P18_hccl_collective_band")
    if isinstance(p18, dict):
        params = p18.get("parameters") if isinstance(p18.get("parameters"), dict) else p18
        gmax = params.get("group_max")
        curves = params.get("curves_by_topology")
        if isinstance(gmax, (int, float)) and gmax <= 2:
            findings.append(
                HardGateFinding(
                    rule="ZH007",
                    severity="P0",
                    path=rel,
                    line=1,
                    symbol="P18_hccl_collective_band.group_max",
                    snippet=f"group_max={gmax}",
                    message="P18_hccl_collective_band has group_max <= 2; populate multi-rank (4/8/16) HCCL silicon bands.",
                )
            )
        if isinstance(curves, dict) and len(curves) == 0:
            findings.append(
                HardGateFinding(
                    rule="ZH007",
                    severity="P0",
                    path=rel,
                    line=1,
                    symbol="P18_hccl_collective_band.curves_by_topology",
                    snippet="curves_by_topology={}",
                    message="P18_hccl_collective_band has empty curves_by_topology={}; harvest real HCCL topology curves.",
                )
            )
    p15 = prims.get("P15_rts_stars")
    if isinstance(p15, dict):
        metrics = p15.get("metrics") if isinstance(p15.get("metrics"), dict) else p15
        for field in ("aic_first_issue_ns", "host_submit_burst_ns"):
            if field not in metrics:
                continue
            val = metrics[field]
            missing_p50 = val is None or (isinstance(val, dict) and val.get("p50") is None)
            if missing_p50:
                findings.append(
                    HardGateFinding(
                        rule="ZH007",
                        severity="P0",
                        path=rel,
                        line=1,
                        symbol=f"P15_rts_stars.{field}",
                        snippet=f"{field}.p50=null",
                        message=f"P15_rts_stars.{field} has missing/null p50; populate from real AscendC microkernel silicon sweep.",
                    )
                )
    return findings


def _scan_zh008_physics_export_guards(rel: str, text: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    findings: list[HardGateFinding] = []

    # 1. XRAY-12: EXPOSED_BUCKET_MAP must never dump "launch" into "host_bubble".
    if rel in ("mindie_agent/sim/schema/export_format.py", "mindie_agent/sim/export/export_format.py"):
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values, strict=False):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == "launch"
                        and isinstance(v, ast.Constant)
                        and v.value == "host_bubble"
                    ):
                        findings.append(
                            HardGateFinding(
                                rule="ZH008",
                                severity="P0",
                                path=rel,
                                line=k.lineno,
                                symbol='EXPOSED_BUCKET_MAP["launch"]',
                                snippet=_snippet(lines, k.lineno),
                                message='Bans mapping "launch" -> "host_bubble" (misattributes device launch & small HCCL as host bubble).',
                            )
                        )

    # 2. XRAY-12: comparison.py must never invert hidden time as (exposed - raw).
    if rel == "mindie_agent/sim/export/comparison.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                left = _extract_attr_or_name(node.left)
                right = _extract_attr_or_name(node.right)
                if left == "aft_ns" and right == "raw_aft_ns":
                    findings.append(
                        HardGateFinding(
                            rule="ZH008",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol="hidden_ns",
                            snippet=_snippet(lines, node.lineno),
                            message="Inverted hidden-time subtraction `aft_ns - raw_aft_ns` produces negative hidden time; must be `raw_aft_ns - aft_ns`.",
                        )
                    )

    # 3. XRAY-12: _matrix_dram_floor must never subtract full arch.l2_bytes per individual GEMM.
    if rel == "mindie_agent/sim/hub/roofline.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_matrix_dram_floor":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "l2_bytes":
                        findings.append(
                            HardGateFinding(
                                rule="ZH008",
                                severity="P0",
                                path=rel,
                                line=sub.lineno,
                                symbol="_matrix_dram_floor",
                                snippet=_snippet(lines, sub.lineno),
                                message="Per-GEMM `arch.l2_bytes` subtraction zeroes out model weights (11.7x L* understatement); apply L2 credit at step scope only.",
                            )
                        )

    return findings


_ZH010_OS_PROBE_MODULES: Final[frozenset[str]] = frozenset({
    "os",
    "sys",
    "subprocess",
    "signal",
    "socket",
    "ssl",
    "fcntl",
    "msvcrt",
    "ctypes",
    "resource",
    "termios",
    "stat",
    "errno",
    "ast",
    "platform",
    "importlib",
    "threading",
    "multiprocessing",
    "inspect",
    "torch",
    "torch_npu",
})


def _root_name(node: ast.AST) -> str:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else ""


def _scan_zh010_no_getattr(rel: str, tree: ast.AST, lines: list[str]) -> list[HardGateFinding]:
    """Ban `getattr` & `hasattr` across production `mindie_agent/` to force concrete typing.

    - 3-arg `getattr(obj, attr, default)`, 2-arg literal `getattr(obj, "foo")`, and `hasattr(...)`
      are unconditionally banned on domain objects (no inline exemption).
    - 2-arg dynamic `getattr(obj, name)` is allowed only inside PEP 562 `def __getattr__`
      lazy-export hooks or with an explicit `# ALLOWED_REFLECT:` annotation on the line.
    - Cross-OS stdlib/C-extension capability probes (`os`, `subprocess`, `signal`, `torch_npu`, etc.)
      remain permitted.
    """
    if not (rel.startswith("mindie_agent/") and rel.endswith(".py")) or rel in _SELF_EXEMPT_PATHS:
        return []
    findings: list[HardGateFinding] = []

    def _walk(node: ast.AST, owner: str, in_dunder_getattr: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = f"{owner}.{node.name}" if owner else node.name
            is_lazy = node.name == "__getattr__"
            for child in ast.iter_child_nodes(node):
                _walk(child, fn, in_dunder_getattr or is_lazy)
            return
        if isinstance(node, ast.ClassDef):
            cls = f"{owner}.{node.name}" if owner else node.name
            for child in node.body:
                _walk(child, cls, False)
            return

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr"):
            root_obj = _root_name(node.args[0]) if node.args else ""
            if root_obj not in _ZH010_OS_PROBE_MODULES:
                line_src = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ""
                if node.func.id == "hasattr":
                    findings.append(
                        HardGateFinding(
                            rule="ZH010",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=owner or "<module>",
                            snippet=_snippet(lines, node.lineno),
                            message="Banned `hasattr(...)` on domain object; inspect the type definition or narrow with `isinstance(...)`.",
                        )
                    )
                elif len(node.args) >= 3:
                    findings.append(
                        HardGateFinding(
                            rule="ZH010",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=owner or "<module>",
                            snippet=_snippet(lines, node.lineno),
                            message="Banned 3-arg `getattr(obj, attr, default)`; read the type definition and access typed attributes directly.",
                        )
                    )
                elif len(node.args) == 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    findings.append(
                        HardGateFinding(
                            rule="ZH010",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=owner or "<module>",
                            snippet=_snippet(lines, node.lineno),
                            message=f"Banned literal `getattr(obj, {node.args[1].value!r})`; read the type definition and write `obj.{node.args[1].value}` directly.",
                        )
                    )
                elif not (in_dunder_getattr or "# ALLOWED_REFLECT:" in line_src):
                    findings.append(
                        HardGateFinding(
                            rule="ZH010",
                            severity="P0",
                            path=rel,
                            line=node.lineno,
                            symbol=owner or "<module>",
                            snippet=_snippet(lines, node.lineno),
                            message="Banned dynamic `getattr(...)`; use typed attributes/attrgetter or mark legitimate 2-arg reflection with `# ALLOWED_REFLECT:`.",
                        )
                    )

        for child in ast.iter_child_nodes(node):
            _walk(child, owner, in_dunder_getattr)

    _walk(tree, "", False)
    return findings


def scan_file_content(rel: str, text: str, *, root: Path = ROOT) -> list[HardGateFinding]:
    """Run all applicable `ZH001`..`ZH010` rules on a single relative path and text."""
    findings: list[HardGateFinding] = []
    findings.extend(_scan_zh001_text(rel, text))
    findings.extend(_scan_zh002_abi_matrix(rel, text, root))
    findings.extend(_scan_zh007_primitives(rel, text))

    if rel.endswith(".py") and rel not in _SELF_EXEMPT_PATHS:
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            return findings
        lines = text.splitlines()
        findings.extend(_scan_zh003_opspec(rel, tree, lines))
        findings.extend(_scan_zh004_hidden_fallbacks(rel, tree, lines))
        findings.extend(_scan_get_defaults(rel, tree, text, lines))
        findings.extend(_scan_zh005_except_fallback(rel, tree, lines))
        findings.extend(_scan_zh006_mocks(rel, tree, lines))
        findings.extend(_scan_zh008_physics_export_guards(rel, text, tree, lines))
        findings.extend(_scan_zh010_no_getattr(rel, tree, lines))
    return findings


def _iter_repo_files(root: Path, paths: list[str]) -> list[str]:
    targets = [root / p for p in paths] if paths else [
        root / "mindie_agent", root / "corpora", root / "tests", root / "scripts/dev",
    ]
    rels: list[str] = []
    for tgt in targets:
        if tgt.is_file():
            try:
                rels.append(tgt.resolve().relative_to(root.resolve()).as_posix())
            except ValueError:
                rels.append(tgt.as_posix())
        elif tgt.is_dir():
            for fp in sorted(tgt.rglob("*")):
                if not fp.is_file():
                    continue
                if any(part in _SKIP_DIRS for part in fp.parts):
                    continue
                if fp.suffix not in (".py", ".json", ".md"):
                    continue
                rels.append(fp.resolve().relative_to(root.resolve()).as_posix())
    return sorted(set(rels))


def _read_git_blob(root: Path, ref: str, rel: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{rel}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def _changed_files(root: Path, base_ref: str) -> list[str]:
    tracked = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "--diff-filter=ACMRD", base_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    untracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    rels = {ln.strip() for ln in tracked.stdout.splitlines() if ln.strip()}
    rels.update(ln.strip() for ln in untracked.stdout.splitlines() if ln.strip())
    return sorted(r for r in rels if r.endswith((".py", ".json", ".md")))


def _count_tests_and_asserts(text: str) -> tuple[int, int]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0, 0
    tests = 0
    asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            tests += 1
        elif (
            isinstance(node, ast.Assert)
            and not (isinstance(node.test, ast.Constant) and bool(node.test.value))
        ) or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("raises", "warns")
            and _extract_attr_or_name(node.func.value) == "pytest"
        ):
            asserts += 1
    return tests, asserts


def scan_diff_ratchet(
    git_root: Path,
    effective_root: Path,
    changed: list[str],
    base_ref: str | None,
    *,
    allowed_rules: set[str] | None = None,
) -> list[HardGateFinding]:
    """Return newly added/regressed findings in `changed` relative to `base_ref`.

    For `ZH001` (sunsetted 310P two-skins) and `ZH008` (physics/export bugs), ANY hit
    remaining in a touched file is rejected (zero-tolerance cleanup on touch).
    For `ZH009`, deleting a test file or deleting >10% of tests / >20% of real assertions
    in a modified test file is rejected to prevent gaming `ZH006` by gutting coverage,
    except when the test file directly targeted production modules/symbols removed in the
    same diff (legitimate feature deletion).
    """
    deleted_prod_markers: set[str] = set()
    dev_files = {rel for rel in _iter_repo_files(effective_root, ["scripts/dev"]) if rel.endswith(".py")}
    for rel in changed:
        if not (rel.startswith("mindie_agent/") and rel.endswith(".py")):
            continue
        cur_f = effective_root / rel
        if not cur_f.is_file():
            mod = rel.removesuffix(".py").replace("/", ".")
            deleted_prod_markers.add(mod)
            parts = mod.split(".")
            if parts[-1] == "__init__" and len(parts) >= 2:
                deleted_prod_markers.add(".".join(parts[:-1]))
            else:
                deleted_prod_markers.add(parts[-1])
        elif base_ref:
            base_blob = _read_git_blob(git_root, base_ref, rel)
            if base_blob:
                cur_blob = cur_f.read_text(encoding="utf-8", errors="replace")
                try:
                    base_defs = {
                        n.name for n in ast.parse(base_blob).body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and not n.name.startswith("_")
                    }
                    cur_defs = {
                        n.name for n in ast.parse(cur_blob).body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                    deleted_prod_markers.update(base_defs - cur_defs)
                except SyntaxError:
                    pass

    def _tests_deleted_production_code(text: str) -> bool:
        return bool(deleted_prod_markers) and any(marker in text for marker in deleted_prod_markers)

    added: list[HardGateFinding] = []
    if allowed_rules is None or _GET_DEFAULT_RULE in allowed_rules:
        untouched = set(_iter_repo_files(effective_root, list(_FORBIDDEN_JSON_BOUNDARIES))) - set(changed)
        for rel in sorted(path for path in untouched if path.endswith(".py")):
            source = (effective_root / rel).read_text(encoding="utf-8", errors="replace")
            markers = _json_markers(source)
            if markers:
                added.extend(_forbidden_markers(rel, source.splitlines(), markers))
    for rel in sorted(set(changed) | dev_files):
        if not rel.endswith((".py", ".json", ".md")):
            continue
        cur_file = effective_root / rel
        base_text = _read_git_blob(git_root, base_ref, rel) if base_ref else None
        if not cur_file.is_file():
            if (
                (allowed_rules is None or "ZH009" in allowed_rules)
                and rel.startswith("tests/")
                and rel.endswith(".py")
                and rel not in _SELF_EXEMPT_PATHS
                and base_text is not None
                and not _tests_deleted_production_code(base_text)
            ):
                base_t, base_a = _count_tests_and_asserts(base_text)
                if base_t >= 1 or base_a >= 1:
                    added.append(
                        HardGateFinding(
                            rule="ZH009",
                            severity="P0",
                            path=rel,
                            line=1,
                            symbol="test_file_deleted",
                            snippet=f"tests {base_t}->0, asserts {base_a}->0",
                            message=(
                                f"Test file deleted instead of converted to real execution "
                                f"(tests {base_t}->0, asserts {base_a}->0); restore real tests with 0 mocks."
                            ),
                        )
                    )
            continue
        cur_text = cur_file.read_text(encoding="utf-8", errors="replace")
        cur_items = scan_file_content(rel, cur_text, root=effective_root)
        if allowed_rules:
            cur_items = [x for x in cur_items if x.rule in allowed_rules]

        base_items = scan_file_content(rel, base_text, root=effective_root) if base_text is not None else []
        if allowed_rules:
            base_items = [x for x in base_items if x.rule in allowed_rules]

        # ZH009: Anti-test-gutting check on modified test files
        if (
            (allowed_rules is None or "ZH009" in allowed_rules)
            and rel.startswith("tests/")
            and rel.endswith(".py")
            and rel not in _SELF_EXEMPT_PATHS
            and base_text is not None
            and not _tests_deleted_production_code(base_text)
        ):
            base_t, base_a = _count_tests_and_asserts(base_text)
            cur_t, cur_a = _count_tests_and_asserts(cur_text)
            if (base_t >= 4 and cur_t < int(base_t * 0.90)) or (base_a >= 10 and cur_a < int(base_a * 0.80)):
                added.append(
                    HardGateFinding(
                        rule="ZH009",
                        severity="P0",
                        path=rel,
                        line=1,
                        symbol="test_coverage_gutted",
                        snippet=f"tests {base_t}->{cur_t}, asserts {base_a}->{cur_a}",
                        message=(
                            f"Test file gutted instead of converted to real execution "
                            f"(tests {base_t}->{cur_t}, asserts {base_a}->{cur_a}); restore real tests with 0 mocks."
                        ),
                    )
                )

        if not cur_items:
            continue

        call_allowances: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
        base_counter = Counter((x.rule, x.symbol, x.snippet) for x in base_items if not x.canonical_call)
        for item in base_items:
            if item.canonical_call:
                call_allowances[item.rule, item.symbol, item.canonical_call].append((item.line, item.end_line))
        old_spans = _old_line_spans(base_text, cur_text) if call_allowances and base_text is not None else {}
        for item in cur_items:
            if item.rule in ("ZH001", "ZH008") or (
                item.rule == _GET_DEFAULT_RULE and (rel in dev_files or item.symbol == "JSON_INGRESS_BOUNDARY")
            ):
                added.append(item)
                continue
            key = (item.rule, item.symbol, item.snippet)
            if item.canonical_call:
                allowances = call_allowances[item.rule, item.symbol, item.canonical_call]
                if not _match_call_span(item, allowances, old_spans):
                    added.append(item)
            elif base_counter[key] > 0:
                base_counter[key] -= 1
            else:
                added.append(item)
    return added


def _old_line_spans(previous: str, current: str) -> dict[int, tuple[int, int]]:
    """Map current lines to equal lines or replaced spans on the base side."""
    spans: dict[int, tuple[int, int]] = {}
    matcher = SequenceMatcher(None, previous.splitlines(), current.splitlines(), autojunk=False)
    for op, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if op == "equal":
            for old, new in zip(range(old_start + 1, old_end + 1), range(new_start + 1, new_end + 1), strict=True):
                spans[new] = (old, old)
        elif op == "replace":
            for new in range(new_start + 1, new_end + 1):
                spans[new] = (old_start + 1, old_end)
    return spans


def _match_call_span(
    item: HardGateFinding, allowances: list[tuple[int, int]], old_spans: dict[int, tuple[int, int]],
) -> bool:
    lines = (old_spans[line] for line in range(item.line, item.end_line + 1) if line in old_spans)
    for start, end in lines:
        for index, (allowed_start, allowed_end) in enumerate(allowances):
            if start <= allowed_end and end >= allowed_start:
                allowances.pop(index)
                return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic hard CI gate suite (ZH001..ZH010) banning fallbacks, 310P two-skins, OpSpec starvation, mock regressions, test gutting, and domain getattr/hasattr."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--path", action="append", default=[], help="Explicit file/dir relative to --root (repeatable).")
    parser.add_argument("--base", default=None, help="Git ref for monotonic diff-ratchet mode.")
    parser.add_argument("--strict", action="store_true", help="Full-repo zero-violation mode (release gate).")
    parser.add_argument("--rule", action="append", default=[], help="Filter specific rules (e.g. --rule ZH001).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    allowed_rules = set(args.rule) if args.rule else None

    if args.base and not args.strict:
        targets = args.path if args.path else _changed_files(root, args.base)
        findings = scan_diff_ratchet(root, root, targets, args.base, allowed_rules=allowed_rules)
        mode = f"diff-ratchet({args.base})"
        scanned_count = len(targets)
    else:
        rels = _iter_repo_files(root, args.path)
        findings = []
        for rel in rels:
            fp = root / rel
            if not fp.is_file():
                continue
            items = scan_file_content(rel, fp.read_text(encoding="utf-8", errors="replace"), root=root)
            if allowed_rules:
                items = [x for x in items if x.rule in allowed_rules]
            findings.extend(items)
        mode = "strict-full"
        scanned_count = len(rels)

    by_rule = Counter(f.rule for f in findings)
    if args.as_json:
        print(
            json.dumps(
                {
                    "mode": mode,
                    "scanned_files": scanned_count,
                    "total_findings": len(findings),
                    "by_rule": dict(sorted(by_rule.items())),
                    "findings": [
                        {key: value for key, value in asdict(f).items() if key not in {"canonical_call", "end_line"}}
                        for f in findings
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for f in findings[:120]:
            print(f"[{f.rule}:{f.severity}] {f.path}:{f.line} ({f.symbol}) -> {f.message}")
        if len(findings) > 120:
            print(f"... ({len(findings) - 120} more findings omitted; pass --json for full list)")
        summary = ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items())) or "0"
        status = "FAIL" if findings else "OK"
        print(
            f"check_zero_fallback_hard_gates [{mode}]: {status} "
            f"({len(findings)} findings across {scanned_count} files; {summary})"
        )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
