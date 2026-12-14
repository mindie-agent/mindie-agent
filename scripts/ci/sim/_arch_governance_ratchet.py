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

"""Architecture governance ratchet gates (AG021-INH, AG022..AG027) for ``mindie_agent.sim``.

[Role]
  Enforce downward-only AST ratchet gates across ``mindie_agent/sim/``:
  * ``AG021-INH``: Ban concrete entity subclassing in ``sim/ir/`` and
    ``sim/prediction/operators/`` (hyphenated to avoid colliding with
    ``check_sim_decouple.py``'s ``AG021`` consumer gate).
  * ``AG022``: Ban bare ``str`` precision / closed-enum fields on ``@dataclass``
    types in ``sim/ir/`` and ``sim/schema/tensors.py``.
  * ``AG023``: Cap hand-emitted ``Slice`` / ``ViewCopy`` / ``InplaceCopy`` /
    ``TensorMove`` ops under ``sim/prediction/frontend/``.
  * ``AG024``: Ban ``OpSpec`` / ``declared_work`` cost-scalar reads across all
    of ``sim/hub/`` and ``sim/prediction/operators/`` (excluding legitimate
    ``ResourceWorkTerms`` accesses), and ban legacy ``OpSpec`` parallel/flat
    shape reads across ``sim/prediction/operators/`` and non-lowering
    ``sim/hub/``.
  * ``AG025``: Permanently lock legacy hand-filled parallel shape fields and
    direct ``OpSpec(...)`` construction under ``sim/prediction/frontend/`` to
    ``(0, 0)``.
  * ``AG026``: Permanently ban retired config-domain metadata bags/bridges
    (``declared_field``, ``entry_value``, ``replace_declarations``,
    ``sorted_declarations``, ``mirror_model_metadata_bridge``,
    ``TEMP_B5_META_BRIDGE``) and re-declaring/reading/writing ``.metadata`` on
    config classes (``Software``, ``ModelSpec``, ``WorkloadSpec``,
    ``LayerPlan``, ``FeatureConfig``, ``OperatorPlan``, etc.) while preserving
    stdlib ``dataclasses.field(metadata=...)`` / ``importlib.metadata`` and
    audited non-config ``.metadata`` owners.
  * ``AG027``: Permanently lock Campaign II-B single-SSA closure, zero sibling
    private imports in ``hub/{abi,lowering}/``, zero ``source_recipe`` /
    ``temp_legacy`` / ``legacy_tag`` in ``ir/`` + ``hub/abi/`` + ABI manifest,
    unified ``DTypeCode`` (ban bare ``Slot.of("<dtype>")`` and duplicate raw
    dtype ``Literal`` aliases in ``ir/op_enums.py``), downward-only ceiling on
    ``op_id.startswith(`` / ``op_id.endswith(`` string-matching patches, and
    soft module-count budgets for ``hub/abi/`` (<= 12) and
    ``hub/lowering/`` (<= 16).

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
import os
import re
import sys
import unicodedata
from collections.abc import Callable, Mapping, Sequence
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
RULE_AG026: Final[str] = "AG026"
RULE_AG027: Final[str] = "AG027"
ALL_RATCHET_RULES: Final[frozenset[str]] = frozenset(
    {RULE_AG021, RULE_AG022, RULE_AG023, RULE_AG024, RULE_AG025, RULE_AG026, RULE_AG027}
)
FINGERPRINT_HEX_LEN: Final[int] = 16
EXIT_OK: Final[int] = 0
EXIT_VIOLATIONS: Final[int] = 1

_SIM_ROOT_DIR: Final[str] = "mindie_agent/sim"
_SIM_IR_DIR: Final[str] = "mindie_agent/sim/ir"
_SIM_HUB_DIR: Final[str] = "mindie_agent/sim/hub"
_SIM_HUB_ABI_DIR: Final[str] = "mindie_agent/sim/hub/abi"
_SIM_HUB_LOWERING_DIR: Final[str] = "mindie_agent/sim/hub/lowering"
_SIM_OPERATORS_DIR: Final[str] = "mindie_agent/sim/prediction/operators"
_SIM_FRONTEND_DIR: Final[str] = "mindie_agent/sim/prediction/frontend"
_SCHEMA_TENSORS_REL: Final[str] = "mindie_agent/sim/schema/tensors.py"
_IR_OP_ENUMS_REL: Final[str] = "mindie_agent/sim/ir/op_enums.py"
_ABI_MANIFEST_REL: Final[str] = "mindie_agent/sim/_data/abi/abi_schema_manifest.json"
_HUB_LOWERING_PREFIX: Final[str] = "mindie_agent/sim/hub/lowering/"
_HUB_ABI_PREFIX: Final[str] = "mindie_agent/sim/hub/abi/"
_SIM_IR_PREFIX: Final[str] = "mindie_agent/sim/ir/"
HUB_ABI_SOFT_MAX_MODULES: Final[int] = 12
HUB_LOWERING_SOFT_MAX_MODULES: Final[int] = 16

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
_AG024_OPSPEC_PARALLEL_SHAPES: Final[frozenset[str]] = frozenset({
    "semantic_shape", "local_shape", "padded_shape", "launch_shape",
})
_AG024_OPSPEC_FLAT_SHAPES: Final[frozenset[str]] = frozenset({
    "batch_size", "seq_len", "rows", "cols", "k_dim", "hidden_size",
    "heads", "kv_heads", "head_dim",
})
_AG024_DECLARED_WORK_ATTRS: Final[frozenset[str]] = frozenset({
    "aic_flops", "aiv_ops", "aiv_ops_by_dtype", "total_aiv_ops", "hbm_read_bytes",
    "hbm_write_bytes", "mte1_bytes", "mte2_bytes", "mte2_aiv_bytes", "mte2_aic_bytes",
    "mte3_bytes", "fixpipe_bytes", "hccl_bytes", "flops", "hbm_bytes", "vector_ops",
})
_AG024_OPSPEC_RECEIVERS: Final[frozenset[str]] = frozenset({
    "op", "source", "spec_op", "left", "right", "dense", "node", "declared",
    "prev", "next_op", "entry", "call_op", "fusion_op", "tail", "member",
    "mix", "post", "combine", "norm", "up", "down", "candidate", "allreduce",
    "logical_op", "raw_op", "src_op",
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
_AG026_BANNED_HELPERS: Final[frozenset[str]] = frozenset({
    "declared_field",
    "entry_value",
    "replace_declarations",
    "sorted_declarations",
    "mirror_model_metadata_bridge",
    "_SoftwareMetaBridgeMixin",
    "_ModelMetaBridgeMixin",
})
_AG026_BANNED_MARKER: Final[str] = "TEMP_B5_META_BRIDGE"
_AG026_NON_META_TOKENS: Final[tuple[str, ...]] = tuple(sorted(_AG026_BANNED_HELPERS | {_AG026_BANNED_MARKER}))
_AG026_BANNED_METADATA_CLASSES: Final[frozenset[str]] = frozenset({
    "Software",
    "_SoftwareFields",
    "ModelSpec",
    "_ModelSpecFields",
    "WorkloadSpec",
    "LayerPlan",
    "FeatureConfig",
    "_FeatureConfigInput",
    "_FeatureOverrides",
    "_ModelChanges",
    "OperatorPlan",
    "_RecipeDeclaration",
})
_AG026_CONFIG_RECEIVER_NAMES: Final[frozenset[str]] = frozenset({
    "software",
    "model",
    "model_spec",
    "workload",
    "workload_spec",
    "layer_plan",
    "feature_config",
    "features",
    "feature_overrides",
    "model_changes",
    "operator_plan",
    "recipe_declaration",
})
_AG026_WRAPPER_TYPES: Final[frozenset[str]] = frozenset({
    "Optional", "Union", "Annotated", "Slot", "Override",
})
_AG026_REFLECT_FUNCS: Final[frozenset[str]] = frozenset({
    "getattr", "setattr", "hasattr", "delattr",
})
_AG027_OP_ID_STRING_METHODS: Final[frozenset[str]] = frozenset({"endswith", "startswith"})
_AG027_BANNED_SYMBOLS: Final[frozenset[str]] = frozenset({
    "OpSpec", "_OpSpecFields", "RankOps", "IterationWork", "RoutingStats",
    "emit_op_spec_bridge", "logical_nodes_to_ops_bridge",
    "bridge_logical_to_op", "bridge_ops_to_logical",
    "bridge_op_to_logical", "bridge_logical_to_ops",
    "_query_ports", "hc_query_ports", "gdn_verify_query_ports",
})
_AG027_QUERY_PORTS_ATTR: Final[str] = "query_ports"
_AG027_BANNED_MODULES: Final[tuple[str, ...]] = (
    "mindie_agent.sim.prediction.ssa.bridge",
    "mindie_agent.sim.hub.abi.query_ports",
)
_AG027_BANNED_FILES: Final[frozenset[str]] = frozenset({
    "mindie_agent/sim/prediction/ssa/bridge.py",
    "mindie_agent/sim/hub/abi/query_ports.py",
})
_AG027_SSA_PREFIX: Final[str] = "mindie_agent/sim/prediction/ssa/"
_AG027_SSA_TOKENS: Final[tuple[str, ...]] = tuple(
    sorted(_AG027_BANNED_SYMBOLS | {_AG027_QUERY_PORTS_ATTR, "ssa.bridge"})
)
_AG027_LEGACY_RECIPE_NAMES: Final[frozenset[str]] = frozenset({"source_recipe", "legacy_tag"})
_AG027_LEGACY_RECIPE_TOKENS: Final[tuple[str, ...]] = ("source_recipe", "temp_legacy", "legacy_tag")
_AG027_RAW_DTYPE_TOKENS: Final[frozenset[str]] = frozenset({
    "bf16", "fp16", "fp32", "fp64", "hf32",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "fp8_e8m0",
    "mxfp8", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp4_e2m1",
    "fp4", "fp4_e2m1", "hifp8", "hif8", "hifloat8", "nvfp4",
    "int4", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64", "bool",
    "bfloat16", "float16", "float32", "float64",
    "float8_e4m3fn", "float8_e5m2", "e8m0", "ue8m0", "e8m0fnu", "e2m1",
})
_AG027_ENUM_FORMAT_SUFFIXES: Final[tuple[str, ...]] = ("Format", "DType", "Dtype")
_AG027_ENUM_FORMAT_EXCLUDED: Final[frozenset[str]] = frozenset({"WeightPackFormat"})
_WS_COMMENT: Final[str] = r"(?:\s|\\|#[^\n]*\n)*"
_AG026_BANNED_CLASS_TOKENS: Final[tuple[str, ...]] = tuple(sorted(_AG026_BANNED_METADATA_CLASSES))
_AG026_OWNER_TOKENS: Final[tuple[str, ...]] = tuple(
    sorted(_AG026_BANNED_METADATA_CLASSES | _AG026_CONFIG_RECEIVER_NAMES)
)
_AG026_META_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\bmetadata\b")
_AG026_AFTER_META_RE: Final[re.Pattern[str]] = re.compile(rf"{_WS_COMMENT}[:=(,]")
_AG024_NO_SHAPE_TOKENS: Final[tuple[str, ...]] = tuple(sorted(_AG024_OPSPEC_SCALARS | {"declared_work"}))
_AG024_ALL_TOKENS: Final[tuple[str, ...]] = tuple(
    sorted(_AG024_OPSPEC_SCALARS | _AG024_OPSPEC_PARALLEL_SHAPES | _AG024_OPSPEC_FLAT_SHAPES | {"declared_work"})
)
_AG027_RAW_DTYPE_ALT: Final[str] = "|".join(sorted(_AG027_RAW_DTYPE_TOKENS, key=len, reverse=True))
_AG027_SLOT_OF_RE: Final[re.Pattern[str]] = re.compile(
    rf"\bSlot{_WS_COMMENT}\.{_WS_COMMENT}of{_WS_COMMENT}\({_WS_COMMENT}(?:\({_WS_COMMENT})*"
    rf"(?:[rRuU]{{0,2}}['\"]\s*(?:{_AG027_RAW_DTYPE_ALT})\s*['\"]"
    rf"|[rRuU]{{0,2}}['\"][^'\"\n]*['\"]{_WS_COMMENT}[rRuU]{{0,2}}['\"])",
    re.IGNORECASE,
)
_AG027_OP_ID_MATCH_RE: Final[re.Pattern[str]] = re.compile(
    rf"\bop_id{_WS_COMMENT}(?:\){_WS_COMMENT})*\.{_WS_COMMENT}(?:ends|starts)with{_WS_COMMENT}\("
)


# Permanently locked ceilings across all ratchet rules (AG021-INH, AG022..AG027).
AG021_MAX_TOTAL: Final[int] = 0
AG021_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG022_MAX_TOTAL: Final[int] = 0
AG022_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG023_MAX_TOTAL: Final[int] = 0
AG023_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG024_MAX_TOTAL: Final[int] = 0
AG024_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG025_MAX_PARALLEL_SHAPE_TOTAL: Final[int] = 0
AG025_MAX_OPSPEC_CALLS_TOTAL: Final[int] = 0
#: Per-file ``(parallel_shape_field_fills, direct_opspec_calls)`` ratchet caps (locked to empty).
AG025_MAX_BY_FILE: Final[Mapping[str, tuple[int, int]]] = MappingProxyType({})

AG026_MAX_TOTAL: Final[int] = 0
AG026_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})

AG027_MAX_TOTAL: Final[int] = 0
AG027_MAX_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({})
AG027_MAX_OP_ID_STRING_MATCH: Final[int] = 61
AG027_MAX_OP_ID_STRING_MATCH_BY_FILE: Final[Mapping[str, int]] = MappingProxyType({
    "mindie_agent/sim/catalog/projection_roles.py": 3,
    "mindie_agent/sim/compose/structure_subgraphs.py": 1,
    "mindie_agent/sim/export/action_plan.py": 1,
    "mindie_agent/sim/export/trace_projection.py": 1,
    "mindie_agent/sim/hub/abi/port_projection.py": 1,
    "mindie_agent/sim/hub/lowering/semantics.py": 1,
    "mindie_agent/sim/hub/lowering/values.py": 1,
    "mindie_agent/sim/hub/spine.py": 6,
    "mindie_agent/sim/prediction/execution/layer_runs.py": 1,
    "mindie_agent/sim/prediction/feedforward.py": 3,
    "mindie_agent/sim/prediction/frontend/body.py": 2,
    "mindie_agent/sim/prediction/frontend/driver.py": 1,
    "mindie_agent/sim/prediction/frontend/iteration.py": 2,
    "mindie_agent/sim/prediction/frontend/mla_builders.py": 1,
    "mindie_agent/sim/prediction/frontend/mla_candidate_merge.py": 1,
    "mindie_agent/sim/prediction/frontend/mla_epilog_builders.py": 1,
    "mindie_agent/sim/prediction/frontend/mla_window_dispatch.py": 4,
    "mindie_agent/sim/prediction/frontend/moe_fusion.py": 2,
    "mindie_agent/sim/prediction/frontend/ports.py": 6,
    "mindie_agent/sim/prediction/frontend/speculation.py": 2,
    "mindie_agent/sim/prediction/graph_analysis.py": 1,
    "mindie_agent/sim/prediction/sharding/local_tp.py": 5,
    "mindie_agent/sim/prediction/structure_graph.py": 2,
    "mindie_agent/sim/prediction/transforms.py": 2,
    "mindie_agent/sim/public/origin.py": 3,
})

_EMPTY_COUNTS: Final[Mapping[str, int]] = MappingProxyType({})
_EMPTY_PAIRS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class RatchetCeilings:
    """Configurable per-file and total ceilings for AG021..AG027."""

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
    ag026_max_total: int = AG026_MAX_TOTAL
    ag026_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG026_MAX_BY_FILE)
    ag027_max_total: int = AG027_MAX_TOTAL
    ag027_max_by_file: Mapping[str, int] = field(default_factory=lambda: AG027_MAX_BY_FILE)
    ag027_max_op_id_string_match: int = AG027_MAX_OP_ID_STRING_MATCH
    ag027_max_op_id_string_match_by_file: Mapping[str, int] = field(
        default_factory=lambda: AG027_MAX_OP_ID_STRING_MATCH_BY_FILE
    )

    @classmethod
    def zero(cls) -> RatchetCeilings:
        """Return strict zero-tolerance ceilings for all ratchet rules."""
        return cls(
            ag021_max_total=0,
            ag021_max_by_file=_EMPTY_COUNTS,
            ag022_max_total=0,
            ag022_max_by_file=_EMPTY_COUNTS,
            ag023_max_total=0,
            ag023_max_by_file=_EMPTY_COUNTS,
            ag024_max_total=0,
            ag024_max_by_file=_EMPTY_COUNTS,
            ag025_max_parallel_shape_total=0,
            ag025_max_opspec_calls_total=0,
            ag025_max_by_file=_EMPTY_PAIRS,
            ag026_max_total=0,
            ag026_max_by_file=_EMPTY_COUNTS,
            ag027_max_total=0,
            ag027_max_by_file=_EMPTY_COUNTS,
            ag027_max_op_id_string_match=0,
            ag027_max_op_id_string_match_by_file=_EMPTY_COUNTS,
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


class HubBudgetTelemetry(TypedDict):
    modules: int
    soft_max_modules: int
    loc: int
    ast_if: int


class Ag027Baseline(TypedDict):
    total: int
    by_file: dict[str, int]
    op_id_string_match_total: int
    op_id_string_match_by_file: dict[str, int]
    hub_abi: HubBudgetTelemetry
    hub_lowering: HubBudgetTelemetry


RatchetBaselines = TypedDict(
    "RatchetBaselines",
    {
        "AG021-INH": Ag021Baseline,
        "AG022": ScalarBaseline,
        "AG023": ScalarBaseline,
        "AG024": ScalarBaseline,
        "AG025": Ag025Baseline,
        "AG026": ScalarBaseline,
        "AG027": Ag027Baseline,
    },
)


def _fingerprint(rule: str, path: PurePosixPath, detail: str) -> str:
    return sha256(f"{rule}:{path.as_posix()}:{detail}".encode()).hexdigest()[:FINGERPRINT_HEX_LEN]


_AG023_TEXT_TOKENS: Final[tuple[str, ...]] = ("Slice", "ViewCopy", "InplaceCopy", "TensorMove", "\\x", "\\u")
_AG025_TEXT_TOKENS: Final[tuple[str, ...]] = (
    "OpSpec", "semantic_shape", "local_shape", "padded_shape", "launch_shape",
    "input_shape", "output_shape", "tail_shape",
)
_ParsedCache = dict[Path, tuple[PurePosixPath, str, ast.Module | None]]
_MAX_FINDINGS_CACHE: Final[int] = 4096
_PER_FILE_FINDINGS_CACHE: dict[tuple[str, str, str], tuple[_Finding, ...]] = {}
_NFKC_CACHE: dict[str, bool] = {}


def _has_nfkc_ascii_ident(text: str) -> bool:
    if text.isascii():
        return False
    cached = _NFKC_CACHE.get(text)
    if cached is not None:
        return cached
    found = False
    for ch in set(text):
        if ord(ch) > 127:
            norm = unicodedata.normalize("NFKC", ch)
            if norm.isascii() and any(c.isalpha() or c == "_" for c in norm):
                found = True
                break
    if len(_NFKC_CACHE) >= _MAX_FINDINGS_CACHE:
        _NFKC_CACHE.clear()
    _NFKC_CACHE[text] = found
    return found


def _cached_file_findings(
    rule_key: str,
    rel_str: str,
    text: str,
    compute: Callable[[], list[_Finding]],
) -> tuple[_Finding, ...]:
    key = (rule_key, rel_str, text)
    cached = _PER_FILE_FINDINGS_CACHE.get(key)
    if cached is not None:
        return cached
    computed = tuple(compute())
    if len(_PER_FILE_FINDINGS_CACHE) >= _MAX_FINDINGS_CACHE:
        _PER_FILE_FINDINGS_CACHE.clear()
    _PER_FILE_FINDINGS_CACHE[key] = computed
    return computed


def _parse_files_cached(
    src_root: Path,
    paths: Sequence[Path],
    *,
    cache: _ParsedCache | None = None,
    text_tokens: tuple[str, ...] | None = None,
    predicate: Callable[[PurePosixPath, str], bool] | None = None,
) -> list[tuple[PurePosixPath, ast.Module]]:
    local_cache = cache if cache is not None else {}

    def _wanted(rel: PurePosixPath, text: str) -> bool:
        if _has_nfkc_ascii_ident(text):
            return True
        if text_tokens is not None and not any(tok in text for tok in text_tokens):
            return False
        return predicate is None or predicate(rel, text)

    missing_sources: list[tuple[Path, PurePosixPath, str]] = []
    ready: list[tuple[PurePosixPath, ast.Module]] = []
    need_parse: list[tuple[Path, PurePosixPath, str]] = []
    root_prefix = str(src_root)
    if not root_prefix.endswith(os.sep):
        root_prefix += os.sep
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            path_str = str(path)
            rel_str = (
                path_str[len(root_prefix):].replace(os.sep, "/")
                if path_str.startswith(root_prefix)
                else path.relative_to(src_root).as_posix()
            )
            rel = PurePosixPath(rel_str)
            if not _wanted(rel, text):
                local_cache[path] = (rel, text, None)
                continue
            missing_sources.append((path, rel, text))
            continue
        rel, text, tree = entry
        if not _wanted(rel, text):
            continue
        if tree is None:
            need_parse.append((path, rel, text))
        else:
            ready.append((rel, tree))
    to_parse = [*missing_sources, *need_parse]
    if to_parse:
        trees = parse_cached_modules([(p, t) for p, _r, t in to_parse])
        for (path, rel, text), tree in zip(to_parse, trees, strict=True):
            local_cache[path] = (rel, text, tree)
            if tree is not None:
                ready.append((rel, tree))
    return ready


def _iter_class_defs(stmts: Sequence[ast.stmt]) -> list[ast.ClassDef]:
    found: list[ast.ClassDef] = []
    stack: list[Sequence[ast.stmt]] = [stmts]
    while stack:
        for stmt in stack.pop():
            if isinstance(stmt, ast.ClassDef):
                found.append(stmt)
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                stack.append(stmt.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                stack.append(stmt.body)
                for handler in stmt.handlers:
                    stack.append(handler.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
                if stmt.finalbody:
                    stack.append(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    stack.append(case.body)
    return found


def _parse_files(src_root: Path, paths: Sequence[Path]) -> list[tuple[PurePosixPath, ast.Module]]:
    return _parse_files_cached(src_root, paths)


def _rglob_py(
    src_root: Path, rel_dirs: Sequence[str], extra_files: Sequence[str] = ()
) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for rel_dir in rel_dirs:
        directory = src_root / rel_dir
        if directory.is_dir():
            rel_hits: list[str] = []
            for dirpath, dirnames, filenames in os.walk(directory):
                dirnames.sort()
                for fname in filenames:
                    if fname.endswith(".py"):
                        rel_hits.append(os.path.join(dirpath, fname))
            rel_hits.sort()
            for full in rel_hits:
                if full not in seen:
                    seen.add(full)
                    found.append(Path(full))
    for rel_file in extra_files:
        path = src_root / rel_file
        full = str(path)
        if path.is_file() and full not in seen:
            seen.add(full)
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


def _scan_ag021(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_IR_DIR, _SIM_OPERATORS_DIR))
    findings: list[_Finding] = []
    uncached: list[Path] = []
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            rel = PurePosixPath(path.relative_to(src_root).as_posix())
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
        rel_str = rel.as_posix()
        key = ("AG021", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or ("class" in text and "(" in text)):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached.append(path)
    for rel, tree in _parse_files_cached(src_root, uncached, cache=local_cache):
        rel_str = rel.as_posix()
        entry = local_cache.get(src_root / rel_str)
        text = entry[1] if entry is not None else ""

        def _run(_rel: PurePosixPath = rel, _tree: ast.Module = tree) -> list[_Finding]:
            file_hits: list[_Finding] = []
            class_defs = sorted(_iter_class_defs(_tree.body), key=lambda c: (c.lineno, c.name))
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
                    file_hits.append(_Finding(_rel, cls.lineno, f"class {cls.name}({', '.join(disallowed)})"))
            return file_hits

        findings.extend(_cached_file_findings("AG021", rel_str, text, _run))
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


def _scan_ag022(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_IR_DIR,), (_SCHEMA_TENSORS_REL,))
    findings: list[_Finding] = []
    uncached: list[Path] = []
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            rel = PurePosixPath(path.relative_to(src_root).as_posix())
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
        rel_str = rel.as_posix()
        key = ("AG022", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or "dataclass" in text):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached.append(path)
    for rel, tree in _parse_files_cached(src_root, uncached, cache=local_cache):
        rel_str = rel.as_posix()
        entry = local_cache.get(src_root / rel_str)
        text = entry[1] if entry is not None else ""

        def _run(_rel: PurePosixPath = rel, _tree: ast.Module = tree) -> list[_Finding]:
            file_hits: list[_Finding] = []
            for node in _iter_class_defs(_tree.body):
                if not _is_dataclass(node):
                    continue
                for stmt in node.body:
                    if (
                        isinstance(stmt, ast.AnnAssign)
                        and isinstance(stmt.target, ast.Name)
                        and _is_ag022_target_field(stmt.target.id)
                        and _is_bare_str_annotation(stmt.annotation)
                    ):
                        file_hits.append(
                            _Finding(_rel, stmt.lineno, f"{node.name}.{stmt.target.id}: {ast.unparse(stmt.annotation)}")
                        )
            return file_hits

        findings.extend(_cached_file_findings("AG022", rel_str, text, _run))
    return findings


# ---------------------------------------------------------------------------
# AG023: Cap hand-emitted Slice / ViewCopy / InplaceCopy / TensorMove in frontend
# ---------------------------------------------------------------------------

def _is_symbols_module(module: str | None) -> bool:
    if not module:
        return False
    tail = module.rsplit(".", 1)[-1]
    return tail in _AG023_SYMBOL_MODULES


def _scan_ag023(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    findings: list[_Finding] = []
    for rel, tree in _parse_files_cached(
        src_root, _rglob_py(src_root, (_SIM_FRONTEND_DIR,)), cache=cache, text_tokens=_AG023_TEXT_TOKENS,
    ):
        doc_ids: set[int] = set()
        symbol_aliases: set[str] = set(_AG023_SYMBOL_MODULES)
        imported_ops: dict[str, tuple[int, str, str]] = {}
        stmt_stack: list[Sequence[ast.stmt]] = [tree.body]
        if (tree.body and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)
                and isinstance(tree.body[0].value.value, str)):
            doc_ids.add(id(tree.body[0].value))
        while stmt_stack:
            for stmt in stmt_stack.pop():
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        if _is_symbols_module(alias.name):
                            symbol_aliases.add(alias.asname or alias.name.rsplit(".", 1)[-1])
                elif isinstance(stmt, ast.ImportFrom):
                    if _is_symbols_module(stmt.module):
                        for alias in stmt.names:
                            if alias.name in _AG023_BANNED_OPS:
                                local = alias.asname or alias.name
                                imported_ops[local] = (stmt.lineno, alias.name, stmt.module or "symbols")
                    else:
                        for alias in stmt.names:
                            if alias.name in _AG023_SYMBOL_MODULES:
                                symbol_aliases.add(alias.asname or alias.name)
                elif isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (stmt.body and isinstance(stmt.body[0], ast.Expr)
                            and isinstance(stmt.body[0].value, ast.Constant)
                            and isinstance(stmt.body[0].value.value, str)):
                        doc_ids.add(id(stmt.body[0].value))
                    stmt_stack.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    stmt_stack.append(stmt.body)
                    if stmt.orelse:
                        stmt_stack.append(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    stmt_stack.append(stmt.body)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    stmt_stack.append(stmt.body)
                    for handler in stmt.handlers:
                        stmt_stack.append(handler.body)
                    if stmt.orelse:
                        stmt_stack.append(stmt.orelse)
                    if stmt.finalbody:
                        stmt_stack.append(stmt.finalbody)
                elif isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        stmt_stack.append(case.body)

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
    node: ast.AST,
    aliases: frozenset[str],
    rel: PurePosixPath,
    hits: list[_Finding],
    *,
    check_shapes: bool,
    has_walrus: bool = True,
) -> None:
    if isinstance(node, ast.Attribute):
        _scan_ag024_node(node.value, aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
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
        elif check_shapes and node.attr in _AG024_OPSPEC_PARALLEL_SHAPES:
            hits.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} (OpSpec parallel shape)"))
        elif (
            check_shapes
            and node.attr in _AG024_OPSPEC_FLAT_SHAPES
            and isinstance(node.value, ast.Name) and node.value.id in _AG024_OPSPEC_RECEIVERS
        ):
            hits.append(_Finding(rel, node.lineno, f"{ast.unparse(node)} (OpSpec shape scalar)"))
        return
    if isinstance(node, ast.BoolOp):
        running = aliases
        for value in node.values:
            _scan_ag024_node(value, running, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            if has_walrus:
                running = running | _named_expr_dw_aliases(value, running)
        return
    if isinstance(node, ast.Lambda):
        for expr in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            _scan_ag024_node(expr, aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if node.args.vararg is not None:
            params.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            params.add(node.args.kwarg.arg)
        _scan_ag024_node(node.body, aliases - params, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        comp_aliases = aliases
        for gen in node.generators:
            _scan_ag024_node(gen.iter, comp_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            comp_aliases = comp_aliases - _target_names(gen.target)
            for if_expr in gen.ifs:
                _scan_ag024_node(if_expr, comp_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        if isinstance(node, ast.DictComp):
            _scan_ag024_node(node.key, comp_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            _scan_ag024_node(node.value, comp_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        else:
            _scan_ag024_node(node.elt, comp_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        return
    for child in ast.iter_child_nodes(node):
        _scan_ag024_node(child, aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)


def _scan_ag024_stmts(
    stmts: Sequence[ast.stmt],
    aliases: set[str],
    rel: PurePosixPath,
    hits: list[_Finding],
    *,
    check_shapes: bool,
    has_walrus: bool = True,
) -> None:
    for stmt in stmts:
        frozen = frozenset(aliases)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in (
                *stmt.decorator_list, *stmt.args.defaults,
                *(d for d in stmt.args.kw_defaults if d is not None),
            ):
                _scan_ag024_node(expr, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            _scan_ag024_stmts(stmt.body, set(), rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _scan_ag024_node(dec, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            _scan_ag024_stmts(stmt.body, set(), rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
        elif isinstance(stmt, ast.Assign):
            walrus_dw = _named_expr_dw_aliases(stmt.value, frozen) if has_walrus else set()
            _scan_ag024_node(stmt.value, frozen | walrus_dw, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            if walrus_dw:
                aliases.update(walrus_dw)
            is_dw = _is_declared_work_expr(stmt.value, frozenset(aliases))
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    aliases.add(target.id) if is_dw else aliases.discard(target.id)
                else:
                    aliases.difference_update(_target_names(target))
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                walrus_dw = _named_expr_dw_aliases(stmt.value, frozen) if has_walrus else set()
                _scan_ag024_node(stmt.value, frozen | walrus_dw, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
                if walrus_dw:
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
            test_dw = _named_expr_dw_aliases(stmt.test, frozen) if has_walrus else set()
            _scan_ag024_node(stmt.test, frozen | test_dw, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            body_aliases = set(aliases) | test_dw
            else_aliases = set(aliases) | test_dw
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            aliases.update(body_aliases | else_aliases)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _scan_ag024_node(stmt.iter, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            body_aliases = set(aliases) - _target_names(stmt.target)
            else_aliases = set(aliases)
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            aliases.update(body_aliases | else_aliases)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_aliases = set(aliases)
            for item in stmt.items:
                _scan_ag024_node(item.context_expr, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
                if item.optional_vars is not None:
                    body_aliases.difference_update(_target_names(item.optional_vars))
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            aliases.update(body_aliases)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            body_aliases = set(aliases)
            _scan_ag024_stmts(stmt.body, body_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            post = set(body_aliases)
            for handler in stmt.handlers:
                h_aliases = set(aliases)
                if handler.name is not None:
                    h_aliases.discard(handler.name)
                _scan_ag024_stmts(handler.body, h_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
                post.update(h_aliases)
            else_aliases = set(body_aliases)
            _scan_ag024_stmts(stmt.orelse, else_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            post.update(else_aliases)
            final_aliases = set(post)
            _scan_ag024_stmts(stmt.finalbody, final_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            aliases.update(final_aliases)
        elif isinstance(stmt, ast.Match):
            _scan_ag024_node(stmt.subject, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
            post = set(aliases)
            for case in stmt.cases:
                if case.guard is not None:
                    _scan_ag024_node(case.guard, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
                case_aliases = set(aliases)
                _scan_ag024_stmts(case.body, case_aliases, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)
                post.update(case_aliases)
            aliases.update(post)
        else:
            for child in ast.iter_child_nodes(stmt):
                _scan_ag024_node(child, frozen, rel, hits, check_shapes=check_shapes, has_walrus=has_walrus)


def _ag024_text_wanted(rel: PurePosixPath, text: str) -> bool:
    tokens = _AG024_NO_SHAPE_TOKENS if rel.as_posix().startswith(_HUB_LOWERING_PREFIX) else _AG024_ALL_TOKENS
    return any(tok in text for tok in tokens)


def _scan_ag024(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_HUB_DIR, _SIM_OPERATORS_DIR))
    findings: list[_Finding] = []
    uncached_paths: list[Path] = []
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            rel = PurePosixPath(path.relative_to(src_root).as_posix())
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
        rel_str = rel.as_posix()
        key = ("AG024", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or _ag024_text_wanted(rel, text)):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached_paths.append(path)
    for rel, tree in _parse_files_cached(src_root, uncached_paths, cache=local_cache, predicate=_ag024_text_wanted):
        rel_str = rel.as_posix()
        entry = local_cache.get(src_root / rel_str)
        text = entry[1] if entry is not None else ""
        check_shapes = not rel_str.startswith(_HUB_LOWERING_PREFIX)
        has_walrus = ":=" in text and ("declared_work" in text or _has_nfkc_ascii_ident(text))

        def _run(
            _rel: PurePosixPath = rel, _tree: ast.Module = tree,
            _check_shapes: bool = check_shapes, _has_walrus: bool = has_walrus,
        ) -> list[_Finding]:
            file_hits: list[_Finding] = []
            _scan_ag024_stmts(_tree.body, set(), _rel, file_hits, check_shapes=_check_shapes, has_walrus=_has_walrus)
            return file_hits

        findings.extend(_cached_file_findings("AG024", rel_str, text, _run))
    return findings


# ---------------------------------------------------------------------------
# AG025: Cap legacy hand-filled parallel shape fields & direct OpSpec( calls
# ---------------------------------------------------------------------------

def _scan_ag025(src_root: Path, *, cache: _ParsedCache | None = None) -> tuple[list[_Finding], list[_Finding]]:
    shape_findings: list[_Finding] = []
    opspec_findings: list[_Finding] = []
    for rel, tree in _parse_files_cached(
        src_root, _rglob_py(src_root, (_SIM_FRONTEND_DIR,)), cache=cache, text_tokens=_AG025_TEXT_TOKENS,
    ):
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
# AG026: Permanently ban retired config metadata bags, helpers, and bridges
# ---------------------------------------------------------------------------

def _ag026_call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _ag026_annotation_text_banned_class(text: str, banned_classes: frozenset[str]) -> str | None:
    s = text.strip()
    while len(s) >= 2 and ((s[0] == s[-1] and s[0] in ("'", '"')) or (s[0] == "(" and s[-1] == ")")):
        inner_candidate = s[1:-1].strip()
        if s[0] == "(" and len(_split_top_level(inner_candidate, ")")) > 1:
            break
        s = inner_candidate
    tail = s.rsplit(".", 1)[-1]
    if tail in banned_classes:
        return tail
    pipe_parts = _split_top_level(s, "|")
    if len(pipe_parts) > 1:
        for part in pipe_parts:
            trimmed = part.strip()
            if trimmed != "None":
                matched = _ag026_annotation_text_banned_class(trimmed, banned_classes)
                if matched is not None:
                    return matched
        return None
    if s.endswith("]") and "[" in s:
        open_idx = s.index("[")
        outer = s[:open_idx].strip().rsplit(".", 1)[-1]
        inner = s[open_idx + 1 : -1].strip()
        if outer in _AG026_WRAPPER_TYPES:
            elts = _split_top_level(inner, ",")
            candidates = elts[:1] if outer == "Annotated" else elts
            for elt in candidates:
                trimmed = elt.strip()
                if trimmed != "None":
                    matched = _ag026_annotation_text_banned_class(trimmed, banned_classes)
                    if matched is not None:
                        return matched
    return None


def _ag026_annotation_banned_class(ann: ast.expr | None, banned_classes: frozenset[str]) -> str | None:
    if ann is None:
        return None
    return _ag026_annotation_text_banned_class(ast.unparse(ann), banned_classes)


def _ag026_module_banned_classes(tree: ast.Module) -> frozenset[str]:
    class_defs = _iter_class_defs(tree.body)
    defined = {cls.name for cls in class_defs}
    banned = set(_AG026_BANNED_METADATA_CLASSES)
    changed = True
    while changed:
        changed = False
        for cls in class_defs:
            bases = [_extract_base_name(base) for base in cls.bases]
            if cls.name in banned:
                for base in bases:
                    if base in defined and base not in banned:
                        banned.add(base)
                        changed = True
            elif any(base in banned for base in bases):
                banned.add(cls.name)
                changed = True
    return frozenset(banned)


def _ag026_expr_owner(
    expr: ast.expr, var_types: Mapping[str, str], banned_classes: frozenset[str],
) -> str | None:
    if isinstance(expr, ast.Name):
        if expr.id in banned_classes:
            return expr.id
        if expr.id in var_types:
            return var_types[expr.id]
        if expr.id in _AG026_CONFIG_RECEIVER_NAMES:
            return expr.id
        return None
    if isinstance(expr, ast.Attribute):
        if expr.attr in banned_classes:
            return expr.attr
        if expr.attr in _AG026_CONFIG_RECEIVER_NAMES:
            return expr.attr
        if expr.attr == "value":
            return _ag026_expr_owner(expr.value, var_types, banned_classes)
        return None
    if isinstance(expr, ast.Call):
        fn_name = _ag026_call_name(expr.func)
        if fn_name in banned_classes:
            return fn_name
        if fn_name == "replace" and expr.args:
            return _ag026_expr_owner(expr.args[0], var_types, banned_classes)
    return None


def _ag026_named_expr_types(
    expr: ast.expr, var_types: Mapping[str, str], banned_classes: frozenset[str],
) -> dict[str, str]:
    added: dict[str, str] = {}
    for sub in ast.walk(expr):
        if isinstance(sub, ast.NamedExpr):
            owner = _ag026_expr_owner(sub.value, {**var_types, **added}, banned_classes)
            if owner is not None:
                added[sub.target.id] = owner
    return added


def _ag026_assigned_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out.update(_ag026_assigned_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _ag026_assigned_names(target.value)
    return set()


def _ag026_scan_expr(
    node: ast.AST,
    var_types: Mapping[str, str],
    banned_classes: frozenset[str],
    rel: PurePosixPath,
    hits: list[_Finding],
    *,
    has_walrus: bool = True,
) -> None:
    if isinstance(node, (ast.Constant, ast.expr_context)):
        return
    if isinstance(node, ast.Name):
        if node.id in _AG026_BANNED_HELPERS:
            hits.append(_Finding(rel, node.lineno, f"forbidden helper {node.id}"))
        return
    if isinstance(node, ast.Attribute):
        _ag026_scan_expr(node.value, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
        if node.attr in _AG026_BANNED_HELPERS:
            hits.append(_Finding(rel, node.lineno, f"forbidden helper .{node.attr}"))
        elif node.attr == "metadata":
            owner = _ag026_expr_owner(node.value, var_types, banned_classes)
            if owner is not None:
                action = "write" if isinstance(node.ctx, (ast.Store, ast.Del)) else "access"
                hits.append(_Finding(rel, node.lineno, f"forbidden {owner}.metadata {action} ({ast.unparse(node)})"))
        return
    if isinstance(node, ast.Call):
        fn_name = _ag026_call_name(node.func)
        for kw in node.keywords:
            if kw.arg == "metadata":
                if fn_name in banned_classes:
                    hits.append(_Finding(rel, kw.lineno, f"forbidden {fn_name}(..., metadata=...)"))
                elif fn_name == "replace" and node.args:
                    owner = _ag026_expr_owner(node.args[0], var_types, banned_classes)
                    if owner is not None:
                        hits.append(_Finding(rel, kw.lineno, f"forbidden replace({owner}, ..., metadata=...)"))
        if (
            fn_name in _AG026_REFLECT_FUNCS
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "metadata"
        ):
            owner = _ag026_expr_owner(node.args[0], var_types, banned_classes)
            if owner is not None:
                hits.append(_Finding(rel, node.lineno, f"forbidden {fn_name}({owner}, 'metadata')"))
        _ag026_scan_expr(node.func, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
        for arg in node.args:
            _ag026_scan_expr(arg, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
        for kw in node.keywords:
            _ag026_scan_expr(kw.value, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
        return
    if isinstance(node, ast.BoolOp):
        running = dict(var_types)
        for value in node.values:
            _ag026_scan_expr(value, running, banned_classes, rel, hits, has_walrus=has_walrus)
            if has_walrus:
                running.update(_ag026_named_expr_types(value, running, banned_classes))
        return
    if isinstance(node, ast.Lambda):
        for expr in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            _ag026_scan_expr(expr, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
        params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if node.args.vararg is not None:
            params.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            params.add(node.args.kwarg.arg)
        scoped = {k: v for k, v in var_types.items() if k not in params}
        _ag026_scan_expr(node.body, scoped, banned_classes, rel, hits, has_walrus=has_walrus)
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        comp_types = dict(var_types)
        for gen in node.generators:
            _ag026_scan_expr(gen.iter, comp_types, banned_classes, rel, hits, has_walrus=has_walrus)
            for name in _target_names(gen.target):
                comp_types.pop(name, None)
            for if_expr in gen.ifs:
                _ag026_scan_expr(if_expr, comp_types, banned_classes, rel, hits, has_walrus=has_walrus)
        if isinstance(node, ast.DictComp):
            _ag026_scan_expr(node.key, comp_types, banned_classes, rel, hits, has_walrus=has_walrus)
            _ag026_scan_expr(node.value, comp_types, banned_classes, rel, hits, has_walrus=has_walrus)
        else:
            _ag026_scan_expr(node.elt, comp_types, banned_classes, rel, hits, has_walrus=has_walrus)
        return
    for child in ast.iter_child_nodes(node):
        _ag026_scan_expr(child, var_types, banned_classes, rel, hits, has_walrus=has_walrus)


def _ag026_is_staticmethod(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        (isinstance(dec, ast.Name) and dec.id == "staticmethod")
        or (isinstance(dec, ast.Attribute) and dec.attr == "staticmethod")
        for dec in fn.decorator_list
    )


def _ag026_function_param_types(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_banned_class: str | None,
    banned_classes: frozenset[str],
) -> dict[str, str]:
    fn_types: dict[str, str] = {}
    positional = (*fn.args.posonlyargs, *fn.args.args)
    if enclosing_banned_class is not None and positional and not _ag026_is_staticmethod(fn):
        fn_types[positional[0].arg] = enclosing_banned_class
    all_args = [*positional, *fn.args.kwonlyargs]
    if fn.args.vararg is not None:
        all_args.append(fn.args.vararg)
    if fn.args.kwarg is not None:
        all_args.append(fn.args.kwarg)
    for arg in all_args:
        matched = _ag026_annotation_banned_class(arg.annotation, banned_classes)
        if matched is not None:
            fn_types[arg.arg] = matched
    return fn_types


def _ag026_scan_stmts(
    stmts: Sequence[ast.stmt],
    var_types: dict[str, str],
    banned_classes: frozenset[str],
    rel: PurePosixPath,
    hits: list[_Finding],
    *,
    enclosing_banned_class: str | None = None,
    has_walrus: bool = True,
) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name in _AG026_BANNED_HELPERS:
                    hits.append(_Finding(rel, stmt.lineno, f"forbidden helper import {alias.name}"))
        elif isinstance(stmt, ast.ClassDef):
            if stmt.name in _AG026_BANNED_HELPERS:
                hits.append(_Finding(rel, stmt.lineno, f"forbidden helper class {stmt.name}"))
            for expr in (*stmt.decorator_list, *stmt.bases):
                _ag026_scan_expr(expr, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            nested_banned = stmt.name if stmt.name in banned_classes else None
            if nested_banned is not None:
                for member in stmt.body:
                    if (
                        isinstance(member, ast.AnnAssign)
                        and isinstance(member.target, ast.Name)
                        and member.target.id == "metadata"
                    ):
                        hits.append(_Finding(rel, member.lineno, f"forbidden {nested_banned}.metadata field declaration"))
                    elif isinstance(member, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "metadata" for t in member.targets
                    ):
                        hits.append(_Finding(rel, member.lineno, f"forbidden {nested_banned}.metadata class attribute"))
                    elif isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "metadata":
                        hits.append(_Finding(rel, member.lineno, f"forbidden {nested_banned}.metadata method/property"))
            _ag026_scan_stmts(
                stmt.body, {}, banned_classes, rel, hits, enclosing_banned_class=nested_banned, has_walrus=has_walrus,
            )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in _AG026_BANNED_HELPERS:
                hits.append(_Finding(rel, stmt.lineno, f"forbidden helper def {stmt.name}"))
            for expr in (
                *stmt.decorator_list,
                *stmt.args.defaults,
                *(d for d in stmt.args.kw_defaults if d is not None),
            ):
                _ag026_scan_expr(expr, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            fn_types = _ag026_function_param_types(stmt, enclosing_banned_class, banned_classes)
            _ag026_scan_stmts(stmt.body, fn_types, banned_classes, rel, hits, has_walrus=has_walrus)
        elif isinstance(stmt, ast.Assign):
            walrus = _ag026_named_expr_types(stmt.value, var_types, banned_classes) if has_walrus else {}
            scoped = {**var_types, **walrus} if walrus else var_types
            _ag026_scan_expr(stmt.value, scoped, banned_classes, rel, hits, has_walrus=has_walrus)
            if walrus:
                var_types.update(walrus)
            owner = _ag026_expr_owner(stmt.value, var_types, banned_classes)
            for target in stmt.targets:
                _ag026_scan_expr(target, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
                if isinstance(target, ast.Name):
                    if owner is not None:
                        var_types[target.id] = owner
                    else:
                        var_types.pop(target.id, None)
                else:
                    for name in _ag026_assigned_names(target):
                        var_types.pop(name, None)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                walrus = _ag026_named_expr_types(stmt.value, var_types, banned_classes) if has_walrus else {}
                scoped = {**var_types, **walrus} if walrus else var_types
                _ag026_scan_expr(stmt.value, scoped, banned_classes, rel, hits, has_walrus=has_walrus)
                if walrus:
                    var_types.update(walrus)
            _ag026_scan_expr(stmt.target, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            if isinstance(stmt.target, ast.Name):
                ann_owner = _ag026_annotation_banned_class(stmt.annotation, banned_classes)
                val_owner = (
                    _ag026_expr_owner(stmt.value, var_types, banned_classes)
                    if stmt.value is not None
                    else None
                )
                owner = ann_owner if ann_owner is not None else val_owner
                if owner is not None:
                    var_types[stmt.target.id] = owner
                else:
                    var_types.pop(stmt.target.id, None)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                _ag026_scan_expr(target, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
                for name in _ag026_assigned_names(target):
                    var_types.pop(name, None)
        elif isinstance(stmt, (ast.If, ast.While)):
            walrus = _ag026_named_expr_types(stmt.test, var_types, banned_classes) if has_walrus else {}
            scoped = {**var_types, **walrus} if walrus else var_types
            _ag026_scan_expr(stmt.test, scoped, banned_classes, rel, hits, has_walrus=has_walrus)
            body_types = dict(scoped)
            else_types = dict(scoped)
            _ag026_scan_stmts(stmt.body, body_types, banned_classes, rel, hits, has_walrus=has_walrus)
            _ag026_scan_stmts(stmt.orelse, else_types, banned_classes, rel, hits, has_walrus=has_walrus)
            var_types.update(body_types)
            var_types.update(else_types)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _ag026_scan_expr(stmt.iter, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            _ag026_scan_expr(stmt.target, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            body_types = {k: v for k, v in var_types.items() if k not in _ag026_assigned_names(stmt.target)}
            else_types = dict(var_types)
            _ag026_scan_stmts(stmt.body, body_types, banned_classes, rel, hits, has_walrus=has_walrus)
            _ag026_scan_stmts(stmt.orelse, else_types, banned_classes, rel, hits, has_walrus=has_walrus)
            var_types.update(body_types)
            var_types.update(else_types)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_types = dict(var_types)
            for item in stmt.items:
                _ag026_scan_expr(item.context_expr, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
                if item.optional_vars is not None:
                    _ag026_scan_expr(item.optional_vars, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
                    for name in _ag026_assigned_names(item.optional_vars):
                        body_types.pop(name, None)
            _ag026_scan_stmts(stmt.body, body_types, banned_classes, rel, hits, has_walrus=has_walrus)
            var_types.update(body_types)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            body_types = dict(var_types)
            _ag026_scan_stmts(stmt.body, body_types, banned_classes, rel, hits, has_walrus=has_walrus)
            post = dict(body_types)
            for handler in stmt.handlers:
                h_types = dict(var_types)
                if handler.name is not None:
                    h_types.pop(handler.name, None)
                _ag026_scan_stmts(handler.body, h_types, banned_classes, rel, hits, has_walrus=has_walrus)
                post.update(h_types)
            else_types = dict(body_types)
            _ag026_scan_stmts(stmt.orelse, else_types, banned_classes, rel, hits, has_walrus=has_walrus)
            post.update(else_types)
            final_types = dict(post)
            _ag026_scan_stmts(stmt.finalbody, final_types, banned_classes, rel, hits, has_walrus=has_walrus)
            var_types.update(final_types)
        elif isinstance(stmt, ast.Match):
            _ag026_scan_expr(stmt.subject, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
            post = dict(var_types)
            for case in stmt.cases:
                if case.guard is not None:
                    _ag026_scan_expr(case.guard, var_types, banned_classes, rel, hits, has_walrus=has_walrus)
                case_types = dict(var_types)
                _ag026_scan_stmts(case.body, case_types, banned_classes, rel, hits, has_walrus=has_walrus)
                post.update(case_types)
            var_types.update(post)
        else:
            for child in ast.iter_child_nodes(stmt):
                _ag026_scan_expr(child, var_types, banned_classes, rel, hits, has_walrus=has_walrus)


def _ag026_has_dot_before_metadata(text: str, pos: int) -> bool:
    idx = pos - 1
    while idx >= 0:
        ch = text[idx]
        if ch in " \t\r\n\\":
            idx -= 1
            continue
        if ch == ".":
            return True
        # Handle inline comments ending at a previous newline (e.g. `obj.\n # note\n metadata`)
        line_start = text.rfind("\n", 0, idx + 1) + 1
        hash_pos = text.find("#", line_start, idx + 1)
        if hash_pos != -1:
            idx = hash_pos - 1
            continue
        return False
    return False


def _ag026_text_wanted(_rel: PurePosixPath, text: str) -> bool:
    if any(tok in text for tok in _AG026_NON_META_TOKENS):
        return True
    if "metadata" not in text:
        return False
    if not any(tok in text for tok in _AG026_OWNER_TOKENS):
        return False
    if ".metadata" in text:
        return True
    has_syntax_after = False
    for match in _AG026_META_WORD_RE.finditer(text):
        if _ag026_has_dot_before_metadata(text, match.start()):
            return True
        if not has_syntax_after and _AG026_AFTER_META_RE.match(text, match.end()) is not None:
            has_syntax_after = True
    if has_syntax_after and ("replace" in text or any(tok in text for tok in _AG026_BANNED_CLASS_TOKENS)):
        return True
    return ("'metadata'" in text or '"metadata"' in text) and any(fn in text for fn in _AG026_REFLECT_FUNCS)


def _scan_ag026(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_ROOT_DIR,))
    findings: list[_Finding] = []
    uncached_paths: list[Path] = []
    root_prefix = str(src_root)
    if not root_prefix.endswith(os.sep):
        root_prefix += os.sep
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            path_str = str(path)
            rel_str = (
                path_str[len(root_prefix):].replace(os.sep, "/")
                if path_str.startswith(root_prefix)
                else path.relative_to(src_root).as_posix()
            )
            rel = PurePosixPath(rel_str)
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
            rel_str = rel.as_posix()
        key = ("AG026", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or _ag026_text_wanted(rel, text)):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached_paths.append(path)
    parsed = _parse_files_cached(src_root, uncached_paths, cache=local_cache, predicate=_ag026_text_wanted)
    parsed_by_rel = dict(parsed)
    for path in uncached_paths:
        entry = local_cache.get(path)
        if entry is None:
            continue
        rel, text, _tree = entry
        rel_str = rel.as_posix()
        tree_opt = parsed_by_rel.get(rel)

        def _run(
            _rel: PurePosixPath = rel, _text: str = text, _tree: ast.Module | None = tree_opt,
        ) -> list[_Finding]:
            file_hits: list[_Finding] = []
            if _AG026_BANNED_MARKER in _text:
                for lineno, line in enumerate(_text.splitlines(), start=1):
                    if _AG026_BANNED_MARKER in line:
                        file_hits.append(_Finding(_rel, lineno, f"forbidden marker {_AG026_BANNED_MARKER}"))
            if _tree is not None:
                banned_classes = _ag026_module_banned_classes(_tree)
                _ag026_scan_stmts(_tree.body, {}, banned_classes, _rel, file_hits, has_walrus=":=" in _text)
            return file_hits

        findings.extend(_cached_file_findings("AG026", rel_str, text, _run))
    return findings


# ---------------------------------------------------------------------------
# AG027: Single-SSA cremation, hub hygiene, zero source_recipe/temp_legacy,
# unified DTypeCode, op_id string-match ratchet, and hub module budgets
# ---------------------------------------------------------------------------

def _ag027_resolve_import_from(rel: PurePosixPath, module: str | None, level: int) -> str:
    if level == 0:
        return module or ""
    parts = list(rel.with_suffix("").parts[:-1])
    trim = level - 1
    base = parts[: len(parts) - trim] if trim <= len(parts) else []
    if module:
        return ".".join((*base, *module.split(".")))
    return ".".join(base)


def _ag027_matches_banned_module(mod_name: str) -> bool:
    return any(mod_name == banned or mod_name.startswith(f"{banned}.") for banned in _AG027_BANNED_MODULES)


def _ag027_docstring_ids(tree: ast.Module) -> set[int]:
    ids: set[int] = set()
    stack: list[Sequence[ast.stmt]] = [tree.body]
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        ids.add(id(tree.body[0].value))
    while stack:
        for stmt in stack.pop():
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    stmt.body
                    and isinstance(stmt.body[0], ast.Expr)
                    and isinstance(stmt.body[0].value, ast.Constant)
                    and isinstance(stmt.body[0].value.value, str)
                ):
                    ids.add(id(stmt.body[0].value))
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                stack.append(stmt.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                stack.append(stmt.body)
                for handler in stmt.handlers:
                    stack.append(handler.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
                if stmt.finalbody:
                    stack.append(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    stack.append(case.body)
    return ids


def _ag027_scan_single_ssa(rel: PurePosixPath, tree: ast.Module, findings: list[_Finding]) -> None:
    if rel.as_posix() in _AG027_BANNED_FILES:
        findings.append(_Finding(rel, 1, f"retired module {rel.as_posix()} must stay deleted"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _ag027_matches_banned_module(alias.name):
                    findings.append(_Finding(rel, node.lineno, f"forbidden import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            resolved = _ag027_resolve_import_from(rel, node.module, node.level)
            if _ag027_matches_banned_module(resolved):
                findings.append(_Finding(rel, node.lineno, f"forbidden import from {resolved}"))
                continue
            for alias in node.names:
                full = f"{resolved}.{alias.name}" if resolved else alias.name
                if _ag027_matches_banned_module(full):
                    findings.append(_Finding(rel, node.lineno, f"forbidden import {full}"))
                elif alias.name in _AG027_BANNED_SYMBOLS or alias.name == _AG027_QUERY_PORTS_ATTR:
                    findings.append(_Finding(rel, node.lineno, f"forbidden symbol import {alias.name}"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _AG027_BANNED_SYMBOLS or node.name == _AG027_QUERY_PORTS_ATTR:
                findings.append(_Finding(rel, node.lineno, f"forbidden definition {node.name}"))
        elif isinstance(node, ast.Name) and node.id in _AG027_BANNED_SYMBOLS:
            findings.append(_Finding(rel, node.lineno, f"forbidden symbol {node.id}"))
        elif isinstance(node, ast.Attribute) and (
            node.attr in _AG027_BANNED_SYMBOLS or node.attr == _AG027_QUERY_PORTS_ATTR
        ):
            findings.append(_Finding(rel, node.lineno, f"forbidden attribute .{node.attr}"))


def _ag027_scan_hub_private_imports(
    rel: PurePosixPath, tree: ast.Module, pkg_dot_prefix: str, findings: list[_Finding],
) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        is_rel_sibling = node.level == 1 and node.module is not None
        is_abs_sibling = (
            node.level == 0 and node.module is not None and node.module.startswith(f"{pkg_dot_prefix}.")
        )
        if not (is_rel_sibling or is_abs_sibling):
            continue
        for alias in node.names:
            if alias.name.startswith("_") and not alias.name.startswith("__"):
                findings.append(
                    _Finding(rel, node.lineno, f"sibling private import {alias.name} from {node.module}")
                )


def _ag027_scan_legacy_recipe_tokens(rel: PurePosixPath, tree: ast.Module, findings: list[_Finding]) -> None:
    doc_ids = _ag027_docstring_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _AG027_LEGACY_RECIPE_NAMES:
                findings.append(_Finding(rel, node.lineno, f"retired legacy recipe def {node.name}"))
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _AG027_LEGACY_RECIPE_NAMES:
                findings.append(_Finding(rel, node.lineno, f"retired legacy recipe field {node.target.id}"))
        elif isinstance(node, ast.Attribute) and node.attr in _AG027_LEGACY_RECIPE_NAMES:
            findings.append(_Finding(rel, node.lineno, f"retired legacy recipe attribute .{node.attr}"))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            for tok in _AG027_LEGACY_RECIPE_TOKENS:
                if tok in node.value:
                    findings.append(_Finding(rel, node.lineno, f"retired legacy token {tok!r} in string literal"))
                    break


def _ag027_scan_dtype_literals(rel: PurePosixPath, tree: ast.Module, findings: list[_Finding]) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = node.func
        if not (
            isinstance(fn, ast.Attribute)
            and fn.attr == "of"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "Slot"
        ):
            continue
        arg0 = node.args[0]
        if (
            isinstance(arg0, ast.Constant)
            and isinstance(arg0.value, str)
            and arg0.value.strip().lower() in _AG027_RAW_DTYPE_TOKENS
        ):
            findings.append(
                _Finding(rel, node.lineno, f"bare Slot.of({arg0.value!r}); use DTypeCode enum")
            )


def _ag027_enum_alias_name_and_rhs(stmt: ast.stmt) -> tuple[str | None, ast.expr | None]:
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id, stmt.value
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id, stmt.value
    if sys.version_info >= (3, 12) and isinstance(stmt, ast.TypeAlias) and isinstance(stmt.name, ast.Name):
        return stmt.name.id, stmt.value
    return None, None


def _ag027_scan_op_enums_literals(rel: PurePosixPath, tree: ast.Module, findings: list[_Finding]) -> None:
    for stmt in tree.body:
        target_name, rhs = _ag027_enum_alias_name_and_rhs(stmt)
        if (
            target_name is None
            or rhs is None
            or target_name in _AG027_ENUM_FORMAT_EXCLUDED
            or not target_name.endswith(_AG027_ENUM_FORMAT_SUFFIXES)
        ):
            continue
        for sub in ast.walk(rhs):
            if not isinstance(sub, ast.Subscript):
                continue
            head = sub.value
            is_literal = (isinstance(head, ast.Name) and head.id == "Literal") or (
                isinstance(head, ast.Attribute) and head.attr == "Literal"
            )
            if not is_literal:
                continue
            elts = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
            for elt in elts:
                if (
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, str)
                    and elt.value.strip().lower() in _AG027_RAW_DTYPE_TOKENS
                ):
                    findings.append(
                        _Finding(
                            rel,
                            elt.lineno,
                            f"duplicate raw dtype Literal {elt.value!r} in {target_name}; unify on DTypeCode",
                        )
                    )


def _ag027_scan_abi_manifest(src_root: Path, findings: list[_Finding]) -> None:
    manifest_path = src_root / _ABI_MANIFEST_REL
    if not manifest_path.is_file():
        return
    rel = PurePosixPath(_ABI_MANIFEST_REL)
    for lineno, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        for tok in _AG027_LEGACY_RECIPE_TOKENS:
            if tok in line:
                findings.append(_Finding(rel, lineno, f"retired legacy token {tok!r} in ABI manifest"))
                break


def _measure_hub_budget(
    src_root: Path, rel_dir: str, soft_max_modules: int, *, cache: _ParsedCache | None = None,
) -> HubBudgetTelemetry:
    pkg_dir = src_root / rel_dir
    if not pkg_dir.is_dir():
        return {"modules": 0, "soft_max_modules": soft_max_modules, "loc": 0, "ast_if": 0}
    paths = sorted(pkg_dir.glob("*.py"))
    loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in paths)
    ast_if = sum(
        sum(isinstance(node, ast.If) for node in ast.walk(tree))
        for _rel, tree in _parse_files_cached(src_root, paths, cache=cache)
    )
    return {
        "modules": len(paths),
        "soft_max_modules": soft_max_modules,
        "loc": loc,
        "ast_if": ast_if,
    }


def _ag027_needs_ssa(rel_str: str, text: str) -> bool:
    return (
        rel_str in _AG027_BANNED_FILES
        or (rel_str.startswith(_AG027_SSA_PREFIX) and "bridge" in text)
        or _has_nfkc_ascii_ident(text)
        or ("ssa" in text and "bridge" in text)
        or any(tok in text for tok in _AG027_SSA_TOKENS)
    )


def _ag027_needs_legacy_recipe(rel_str: str, _text: str) -> bool:
    return rel_str.startswith((_SIM_IR_PREFIX, _HUB_ABI_PREFIX))


def _ag027_needs_slot_dtype(text: str) -> bool:
    return _has_nfkc_ascii_ident(text) or (
        "Slot" in text and "of" in text and _AG027_SLOT_OF_RE.search(text) is not None
    )


def _ag027_text_wanted(rel: PurePosixPath, text: str) -> bool:
    rel_str = rel.as_posix()
    if rel_str == _IR_OP_ENUMS_REL or rel_str.startswith((_HUB_ABI_PREFIX, _HUB_LOWERING_PREFIX)):
        return True
    return (
        _ag027_needs_legacy_recipe(rel_str, text)
        or _ag027_needs_ssa(rel_str, text)
        or _ag027_needs_slot_dtype(text)
    )


def _ag027_op_id_text_wanted(_rel: PurePosixPath, text: str) -> bool:
    return (
        "op_id" in text
        and ("endswith" in text or "startswith" in text)
        and _AG027_OP_ID_MATCH_RE.search(text) is not None
    )


def _scan_ag027(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_ROOT_DIR,))
    findings: list[_Finding] = []
    uncached_paths: list[Path] = []
    root_prefix = str(src_root)
    if not root_prefix.endswith(os.sep):
        root_prefix += os.sep
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            path_str = str(path)
            rel_str = (
                path_str[len(root_prefix):].replace(os.sep, "/")
                if path_str.startswith(root_prefix)
                else path.relative_to(src_root).as_posix()
            )
            rel = PurePosixPath(rel_str)
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
            rel_str = rel.as_posix()
        key = ("AG027", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or _ag027_text_wanted(rel, text)):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached_paths.append(path)
    for rel, tree in _parse_files_cached(
        src_root, uncached_paths, cache=local_cache, predicate=_ag027_text_wanted,
    ):
        rel_str = rel.as_posix()
        entry = local_cache.get(src_root / rel_str)
        text = entry[1] if entry is not None else ""

        def _run(_rel: PurePosixPath = rel, _rel_str: str = rel_str, _text: str = text, _tree: ast.Module = tree) -> list[_Finding]:
            file_hits: list[_Finding] = []
            if _ag027_needs_ssa(_rel_str, _text):
                _ag027_scan_single_ssa(_rel, _tree, file_hits)
            if _ag027_needs_slot_dtype(_text):
                _ag027_scan_dtype_literals(_rel, _tree, file_hits)
            if _rel_str.startswith(_HUB_ABI_PREFIX):
                _ag027_scan_hub_private_imports(_rel, _tree, "mindie_agent.sim.hub.abi", file_hits)
            elif _rel_str.startswith(_HUB_LOWERING_PREFIX):
                _ag027_scan_hub_private_imports(_rel, _tree, "mindie_agent.sim.hub.lowering", file_hits)
            if _ag027_needs_legacy_recipe(_rel_str, _text):
                _ag027_scan_legacy_recipe_tokens(_rel, _tree, file_hits)
            if _rel_str == _IR_OP_ENUMS_REL:
                _ag027_scan_op_enums_literals(_rel, _tree, file_hits)
            return file_hits

        findings.extend(_cached_file_findings("AG027", rel_str, text, _run))
    _ag027_scan_abi_manifest(src_root, findings)
    for rel_dir, ceiling in (
        (_SIM_HUB_ABI_DIR, HUB_ABI_SOFT_MAX_MODULES),
        (_SIM_HUB_LOWERING_DIR, HUB_LOWERING_SOFT_MAX_MODULES),
    ):
        pkg_dir = src_root / rel_dir
        if pkg_dir.is_dir():
            count = len(list(pkg_dir.glob("*.py")))
            if count > ceiling:
                findings.append(
                    _Finding(
                        PurePosixPath(rel_dir),
                        1,
                        f"{rel_dir} module count {count} exceeds soft ceiling {ceiling}",
                    )
                )
    return findings


def _scan_ag027_op_id_string_matches(src_root: Path, *, cache: _ParsedCache | None = None) -> list[_Finding]:
    local_cache = cache if cache is not None else {}
    paths = _rglob_py(src_root, (_SIM_ROOT_DIR,))
    findings: list[_Finding] = []
    uncached_paths: list[Path] = []
    root_prefix = str(src_root)
    if not root_prefix.endswith(os.sep):
        root_prefix += os.sep
    for path in paths:
        entry = local_cache.get(path)
        if entry is None:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            path_str = str(path)
            rel_str = (
                path_str[len(root_prefix):].replace(os.sep, "/")
                if path_str.startswith(root_prefix)
                else path.relative_to(src_root).as_posix()
            )
            rel = PurePosixPath(rel_str)
            local_cache[path] = (rel, text, None)
        else:
            rel, text, _tree = entry
            rel_str = rel.as_posix()
        key = ("AG027_OP_ID", rel_str, text)
        if (cached := _PER_FILE_FINDINGS_CACHE.get(key)) is not None:
            findings.extend(cached)
            continue
        if not (_has_nfkc_ascii_ident(text) or _ag027_op_id_text_wanted(rel, text)):
            _PER_FILE_FINDINGS_CACHE[key] = ()
            continue
        uncached_paths.append(path)
    for rel, tree in _parse_files_cached(
        src_root, uncached_paths, cache=local_cache, predicate=_ag027_op_id_text_wanted,
    ):
        rel_str = rel.as_posix()
        entry = local_cache.get(src_root / rel_str)
        text = entry[1] if entry is not None else ""

        def _run(_rel: PurePosixPath = rel, _tree: ast.Module = tree) -> list[_Finding]:
            file_hits: list[_Finding] = []
            for node in ast.walk(_tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _AG027_OP_ID_STRING_METHODS
                    and (
                        (isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "op_id")
                        or (isinstance(node.func.value, ast.Name) and node.func.value.id == "op_id")
                    )
                ):
                    file_hits.append(_Finding(_rel, node.lineno, ast.unparse(node)))
            return file_hits

        findings.extend(_cached_file_findings("AG027_OP_ID", rel_str, text, _run))
    return findings


# ---------------------------------------------------------------------------
# Public entrypoints & standalone CLI
# ---------------------------------------------------------------------------

def measure_ratchet_baselines(repo_root: Path) -> RatchetBaselines:
    """Measure live AG021..AG027 baselines across ``repo_root`` for Gate B/C audits."""
    src_root = resolve_sim_src_root(repo_root.resolve())
    cache: _ParsedCache = {}
    ag021 = _scan_ag021(src_root, cache=cache)
    ag022 = _scan_ag022(src_root, cache=cache)
    ag023 = _scan_ag023(src_root, cache=cache)
    ag024 = _scan_ag024(src_root, cache=cache)
    ag025_shapes, ag025_opspecs = _scan_ag025(src_root, cache=cache)
    ag026 = _scan_ag026(src_root, cache=cache)
    ag027 = _scan_ag027(src_root, cache=cache)
    ag027_op_id = _scan_ag027_op_id_string_matches(src_root, cache=cache)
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
        "AG026": {"total": len(ag026), "by_file": _count_by_file(ag026)},
        "AG027": {
            "total": len(ag027),
            "by_file": _count_by_file(ag027),
            "op_id_string_match_total": len(ag027_op_id),
            "op_id_string_match_by_file": _count_by_file(ag027_op_id),
            "hub_abi": _measure_hub_budget(src_root, _SIM_HUB_ABI_DIR, HUB_ABI_SOFT_MAX_MODULES, cache=cache),
            "hub_lowering": _measure_hub_budget(
                src_root, _SIM_HUB_LOWERING_DIR, HUB_LOWERING_SOFT_MAX_MODULES, cache=cache
            ),
        },
    }


def check_ratchet_gates(
    repo_root: Path,
    *,
    ceilings: RatchetCeilings | None = None,
    rules: frozenset[str] | None = None,
) -> list[Violation]:
    """Run AG021-INH and AG022..AG027 AST ratchet governance gates against ``repo_root``."""
    cfg = RatchetCeilings() if ceilings is None else ceilings
    active = ALL_RATCHET_RULES if rules is None else rules
    src_root = resolve_sim_src_root(repo_root.resolve())
    cache: _ParsedCache = {}
    violations: list[Violation] = []

    scalar_specs = (
        (RULE_AG021, _scan_ag021, cfg.ag021_max_by_file, cfg.ag021_max_total, "concrete entity subclass"),
        (RULE_AG022, _scan_ag022, cfg.ag022_max_by_file, cfg.ag022_max_total, "bare str precision/enum dataclass field"),
        (RULE_AG023, _scan_ag023, cfg.ag023_max_by_file, cfg.ag023_max_total, "hand-emitted Slice/ViewCopy/InplaceCopy/TensorMove"),
        (RULE_AG024, _scan_ag024, cfg.ag024_max_by_file, cfg.ag024_max_total, "OpSpec/declared_work legacy cost or shape read"),
        (RULE_AG026, _scan_ag026, cfg.ag026_max_by_file, cfg.ag026_max_total, "retired config metadata bag/bridge"),
        (RULE_AG027, _scan_ag027, cfg.ag027_max_by_file, cfg.ag027_max_total, "single-SSA/hygiene/DTypeCode lock"),
    )
    for rule_id, scanner, by_file, total_cap, label in scalar_specs:
        if rule_id in active:
            violations.extend(_evaluate_ratchet(
                rule_id, scanner(src_root, cache=cache), max_by_file=by_file, max_total=total_cap, label=label,
            ))

    if RULE_AG025 in active:
        shape_findings, opspec_findings = _scan_ag025(src_root, cache=cache)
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

    if RULE_AG027 in active:
        violations.extend(_evaluate_ratchet(
            RULE_AG027,
            _scan_ag027_op_id_string_matches(src_root, cache=cache),
            max_by_file=cfg.ag027_max_op_id_string_match_by_file,
            max_total=cfg.ag027_max_op_id_string_match,
            label="op_id startswith/endswith string match",
        ))

    violations.sort(key=lambda v: (v.path.as_posix(), v.line, v.rule, v.message))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AG021-INH, AG022..AG027 MindIE-Sim AST ratchet governance gates"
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
    print(f"AG021-INH..AG027 ratchet governance violations: {len(violations)}")
    return EXIT_OK if not violations else EXIT_VIOLATIONS


if __name__ == "__main__":
    raise SystemExit(main())
