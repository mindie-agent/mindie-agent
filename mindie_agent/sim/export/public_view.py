# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strict allowlist-only public view projectors for ``mindie_sim.export``.

[Role] Enforce a single closed allowlist boundary between internal simulator
  records and all human/agent-facing export surfaces (``action_plan``,
  ``agent_brief.json`` bundle & mapping overloads, Markdown digest, and CLI
  receipts):
  - Fixed-order scenario & configuration projection covering ONLY user-facing
    serving, parallelism, quantization, speculative, and runtime fields;
  - Canonical C-1 StackTrack enum mapper (``shipping`` / ``proposed`` /
    ``target`` / ``eager`` -> clean public labels);
  - Strict allowlist projectors for ``recommended_checkpoint``,
    ``serving_rules``, ``pd_pool``, ``artifacts``, ``two_step_gain``,
    ``script_audit``, ``action_plan_3_tracks``, ``codesign_opportunities``
    (``MegaFusionBound``, ``SpaceTimeTradeoffSpec``, ``CrossHwOffloadSpec``),
    and the full ``agent_brief`` payload.
[Invariants] Zero arbitrary dictionary passthrough, zero ``str(dict_obj)``
  leakage (e.g. ``{'audit': 'canary'}``), zero raw internal track enums, zero
  ``feature_track`` / ``moe_route`` / ``solver_feasible`` keys, zero non-finite
  floats, and zero internal-only DSL backend labels.
[Timeouts & Locks] Pure O(N) in-memory projection; no I/O, locks, or device
  contexts.
[Side-Effect Policy] Read-only over caller inputs; returns freshly constructed
  JSON-safe plain Python structures.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, TypedDict, TypeGuard, runtime_checkable

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_ASCENDC_BACKEND_LABEL,
    CANN_CALL_NAMESPACE,
)
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.sim.ir.origin_receipt import ObsWallTiming
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    PlainJsonValue,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.report import (
    BACKEND_ASCENDC,
    BACKEND_CANN,
    BACKEND_CATLASS,
    BACKEND_HCCL_MC2,
    BACKEND_TILELANG,
    BACKEND_TORCH_NPU,
    BACKEND_TRITON,
    DEPLOYMENT_MODE_LABELS,
    KERNEL_STATUS_AT_FLOOR,
    KERNEL_STATUS_EXISTING,
    KERNEL_STATUS_EXTEND_ABI,
    KERNEL_STATUS_EXTEND_TILING,
    KERNEL_STATUS_FRAMEWORK,
    KERNEL_STATUS_NEW_OP,
    KERNEL_STATUS_NEW_OR_EXTEND,
    TRACK_CONFIG_ENV,
    TRACK_FRAMEWORK,
    TRACK_KERNEL,
    ComparisonDecisionReceipt,
    ExportBundle,
    InfeasibleDiagnosticReceipt,
    SlaDimensionReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.scenario import (
    BOUND_SCOPES,
    ENGINEERING_ATTRIBUTION_CATEGORIES,
    CoDesignOpportunity,
    CrossHwOffloadSpec,
    DualTrackBoundSummary,
    EngineeringAttributionRecord,
    MegaFusionBound,
    SpaceTimeTradeoffSpec,
)

from .bundle import ExportBundle as SurfaceBundle
from .bundle import _surface_bundle, seal_delivery

DEFAULT_TOP_ISSUES_LIMIT = 3
DEFAULT_ISSUE_TITLE_LIMIT = 40
DEFAULT_MAX_CAPTURE_SIZES = 64
DEFAULT_MAX_CODESIGN_OPPS = 8
DEFAULT_MAX_DUAL_TRACK_ATTRIBUTIONS = 12
DEFAULT_DUAL_TRACK_KEY_LIMIT = 96
DEFAULT_DUAL_TRACK_DETAIL_LIMIT = 120
DEFAULT_MAX_REFS = 4
DEFAULT_MAX_OPS = 8
FLOAT_DIFF_TOL = 1e-6
PUBLIC_ATTRIBUTION_CATEGORY_ORDER: tuple[str, ...] = (
    "tune",
    "framework_integration",
    "extend_abi",
    "new_op",
    "unresolved",
)
_DUAL_TRACK_NONNEG_INT_FIELDS: tuple[str, ...] = (
    "t_sim_ns",
    "l_global_ns",
    "l_cur_ship_ns",
    "l_cur_fused_ns",
    "u_cur_ns",
    "u_fused_ns",
    "gap_global_ns",
    "gap_cur_op_ns",
    "gap_witness_fused_ns",
    "fusion_breakthrough_ns",
)

#: Canonical C-1 public display labels for StackTrack enums.
TRACK_DISPLAY_LABELS_ZH: Mapping[str, str] = {
    "shipping": "当前栈基线",
    "proposed": "提案版本",
    "target": "目标架构预演",
    "eager": "Eager 基线",
}
TRACK_DISPLAY_LABELS_EN: Mapping[str, str] = {
    "shipping": "Shipping",
    "proposed": "Proposed changes",
    "target": "Target projection",
    "eager": "Eager baseline",
}

#: Canonical 3-track action plan labels shared across Sheet 1, Sheet 4, and agent_brief.
THREE_TRACK_LABELS: Mapping[str, str] = {
    TRACK_CONFIG_ENV: "Configuration & Parallelism",
    TRACK_FRAMEWORK: "Framework Graph & Multiple Streams",
    TRACK_KERNEL: "Kernel Development & Tiling",
}

#: Strict allowlists for public configuration, parallel axes, and artifact keys.
PUBLIC_CONFIG_FIELD_ORDER: tuple[str, ...] = (
    "hardware_sku",
    "deployment_mode",
    "pd_transfer_mode",
    "phase",
    "prompt_tokens",
    "output_tokens",
    "concurrency_per_dp",
    "cluster_concurrency",
    "dp",
    "tp",
    "ep",
    "pp",
    "pcp",
    "dcp",
    "local_tp",
    "shared_tp",
    "sp",
    "graph_mode",
    "weight_quant",
    "kv_cache_dtype",
    "indexer_kv_dtype",
    "speculative_method",
    "speculative_proposals",
    "speculative_accepted",
    "engram_offload",
    "enable_fused_mc2",
    "multistream_overlap_shared_expert",
)
PUBLIC_EFFECTIVE_CONFIG_ALIASES: Mapping[str, str] = {
    "hardware_sku": "hardware_sku",
    "deployment_mode": "deployment_mode",
    "pd_transfer_mode": "pd_transfer_mode",
    "phase": "phase",
    "prompt_tokens": "prompt_tokens",
    "output_tokens": "output_tokens",
    "concurrency_per_dp": "concurrency_per_dp",
    "cluster_concurrency": "cluster_concurrency",
    "dp": "dp",
    "tp": "tp",
    "ep": "ep",
    "pp": "pp",
    "pcp": "pcp",
    "dcp": "dcp",
    "local_tp": "local_tp",
    "shared_tp": "shared_tp",
    "sp": "sp",
    "sequence_parallel": "sp",
    "graph_mode": "graph_mode",
    "graph_capture_mode": "graph_mode",
    "weight_quant": "weight_quant",
    "kv_cache_dtype": "kv_cache_dtype",
    "cache_dtype": "kv_cache_dtype",
    "indexer_kv_dtype": "indexer_kv_dtype",
    "speculative_method": "speculative_method",
    "spec_method": "speculative_method",
    "speculative_proposals": "speculative_proposals",
    "spec_proposals": "speculative_proposals",
    "speculative_accepted": "speculative_accepted",
    "avg_accepted_tokens": "speculative_accepted",
    "engram_offload": "engram_offload",
    "engram_host_offload": "engram_offload",
    "enable_fused_mc2": "enable_fused_mc2",
    "multistream_overlap_shared_expert": "multistream_overlap_shared_expert",
}
_CONFIG_INT_KEYS = frozenset({
    "prompt_tokens", "output_tokens", "concurrency_per_dp", "cluster_concurrency",
    "dp", "tp", "ep", "pp", "pcp", "dcp", "local_tp", "shared_tp",
    "speculative_proposals", "enable_fused_mc2",
})
_CONFIG_BOOL_KEYS = frozenset({
    "sp", "engram_offload", "multistream_overlap_shared_expert",
})
_CONFIG_FLOAT_KEYS = frozenset({"speculative_accepted"})
_CONFIG_STR_KEYS = frozenset({
    "hardware_sku", "deployment_mode", "pd_transfer_mode", "phase",
    "graph_mode", "weight_quant", "kv_cache_dtype", "indexer_kv_dtype",
    "speculative_method",
})

PUBLIC_PARALLEL_AXES: tuple[str, ...] = (
    "dp", "tp", "ep", "pp", "dcp", "pcp", "cp", "local_tp", "shared_tp",
)
PUBLIC_ARTIFACT_KEYS: tuple[str, ...] = (
    "comparison_xlsx", "trace_view_json", "agent_brief_json", "optimized_serve_sh",
    "html_workbench", "report_json", "xlsx_en", "xlsx_zh", "non_kernel_ledger_json",
)
PUBLIC_CHECKPOINT_KEYS: tuple[str, ...] = (
    "repo_id", "quant_preset", "kv_cache_dtype", "uses_quarot", "modelers_url",
)
PUBLIC_SERVING_RULE_KEYS: tuple[str, ...] = (
    "effective_kv_cache_dtype", "speculative_enabled", "speculative_method",
    "draft_model", "draft_tp", "capture_sizes",
)
PUBLIC_PD_POOL_KEYS: tuple[str, ...] = (
    "pd_ratio", "pd_transfer_mode", "prefill_instances", "decode_instances",
    "prefill_used_dies", "decode_used_dies", "used_dies",
    "prefill_parallel", "decode_parallel",
    "handoff_tpot_ms", "prefill_kv_rps", "e2e_total_tps",
)
PUBLIC_STEP1_GAIN_KEYS: tuple[str, ...] = (
    "label", "tuned_evaluated", "original_fits_hbm", "before_step_ms",
    "before_effective_tpot_ms", "tuned_step_ms", "saved_ms",
    "tuned_effective_tpot_ms", "tuned_single_die_tps", "issues_fixed_count",
)
PUBLIC_STEP2_GAIN_KEYS: tuple[str, ...] = (
    "label", "original_fits_hbm", "before_step_ms", "after_step_ms",
    "saved_ms", "saved_from_tuned_ms", "after_effective_tpot_ms",
    "after_single_die_tps", "speedup_vs_original",
)
PUBLIC_CODESIGN_KINDS = frozenset({
    "mega_fusion", "space_time_tradeoff", "cross_hw_offload_multistream", "tiler_tune",
})
PUBLIC_BACKENDS = frozenset({
    BACKEND_CANN, BACKEND_ASCENDC, BACKEND_TILELANG, BACKEND_CATLASS,
    BACKEND_TRITON, BACKEND_TORCH_NPU, BACKEND_HCCL_MC2,
})
_KERNEL_BINDING_BACKEND_MAP: Mapping[str, str] = {
    "cann": BACKEND_CANN,
    CANN_CALL_NAMESPACE: BACKEND_CANN,
    CANN_API_BACKEND: BACKEND_CANN,
    CANN_ASCENDC_BACKEND_LABEL: BACKEND_CANN,
    "ascendc": BACKEND_ASCENDC,
    "tilelang": BACKEND_TILELANG,
    "catlass": BACKEND_CATLASS,
    "triton": BACKEND_TRITON,
    "triton-ascend": BACKEND_TRITON,
    "triton_ascend": BACKEND_TRITON,
    "hccl/mc2": BACKEND_HCCL_MC2,
    "hccl / mc2": BACKEND_HCCL_MC2,
    "hccl": BACKEND_HCCL_MC2,
    "mc2": BACKEND_HCCL_MC2,
    "hccl_mc2": BACKEND_HCCL_MC2,
    "pytorch-npu": BACKEND_TORCH_NPU,
    "torch_npu": BACKEND_TORCH_NPU,
    "torch_npu custom op": BACKEND_TORCH_NPU,
    "third_party_wheel": BACKEND_TORCH_NPU,
    "host": BACKEND_TORCH_NPU,
    "view_reshape": BACKEND_CANN,
    "logical": BACKEND_CANN,
}
PUBLIC_PIPE_NAMES = frozenset({
    "cube", "vector", "aic", "aiv", "hbm", "hbm_read", "hbm_write",
    "mte1", "mte2", "mte3", "fixpipe", "link", "hccl", "hccs", "comm",
    "host", "launch", "memory", "compute", "sram", "ub", "l1", "l0",
    "vec_alu", "vec_sfu", "vec_reduce",
})

_INTERNAL_KEY_WORD_RE = re.compile(r"\b(feature_track|moe_route|solver_feasible)\b")
_PY_DICT_LITERAL_RE = re.compile(r"\{[^{}]*['\"][^'\"]+['\"]\s*:[^{}]*\}")


class _Stringifiable(Protocol):
    def __str__(self) -> str: ...


@runtime_checkable
class _HasEffectiveConfig(Protocol):
    @property
    def effective_config(self) -> _Stringifiable: ...


def _is_mapping(value: _Stringifiable) -> TypeGuard[Mapping[_Stringifiable, _Stringifiable]]:
    return isinstance(value, Mapping)


def _is_sequence(value: _Stringifiable) -> TypeGuard[Sequence[_Stringifiable]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _is_array(value: _Stringifiable) -> TypeGuard[list[_Stringifiable] | tuple[_Stringifiable, ...]]:
    return isinstance(value, (list, tuple))


def _is_strict_int(val: _Stringifiable) -> TypeGuard[int]:
    return type(val) is int


def _is_finite_number(val: _Stringifiable) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _coerce_strict_int(val: _Stringifiable) -> int | None:
    return int(val) if _is_strict_int(val) else None


def _coerce_strict_bool(val: _Stringifiable) -> bool | None:
    return val if isinstance(val, bool) else None


def _coerce_finite_float(val: _Stringifiable) -> float | None:
    return float(val) if _is_finite_number(val) else None


def _is_container(val: _Stringifiable) -> bool:
    return isinstance(val, (Mapping, list, tuple, set, frozenset, bytes, bytearray))


def format_track_label(raw_track: _Stringifiable, *, lang: str = "zh") -> str:
    """Map canonical C-1 StackTrack enum to a clean public label (fail-fast on legacy/unknown)."""
    table = TRACK_DISPLAY_LABELS_EN if str(lang).strip().lower() == "en" else TRACK_DISPLAY_LABELS_ZH
    if not isinstance(raw_track, str) or not raw_track.strip():
        raise ModelingError(f"invalid_stack_track:{raw_track!r}")
    key = raw_track.strip().lower()
    if key in table:
        return table[key]
    if raw_track.strip() in table.values():
        return raw_track.strip()
    raise ModelingError(f"invalid_stack_track:{raw_track!r}")


def normalize_public_backend(raw_backend: _Stringifiable, *, is_gemm: bool = False) -> str:
    """Validate and map an explicit canonical backend enum token (fail-closed on unknown/legacy)."""
    del is_gemm
    if not isinstance(raw_backend, str) or not raw_backend.strip():
        raise ModelingError(f"invalid_public_backend:{raw_backend!r}")
    token = raw_backend.strip()
    if token in PUBLIC_BACKENDS:
        return token
    low = token.lower()
    if low.endswith("_csrc"):
        return BACKEND_ASCENDC
    if low in _KERNEL_BINDING_BACKEND_MAP:
        return _KERNEL_BINDING_BACKEND_MAP[low]
    raise ModelingError(f"unknown_public_backend:{raw_backend!r}")


def sanitize_public_text(val: _Stringifiable) -> str:
    """Project a scalar into clean public text without forging DSL or track provenance."""
    if val is None or _is_container(val):
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    text = str(val)
    text = _PY_DICT_LITERAL_RE.sub("", text)
    text = _INTERNAL_KEY_WORD_RE.sub("", text)
    return " ".join(text.split())


def sanitize_source_ref(raw_ref: _Stringifiable) -> str:
    """Preserve truthful repository/path source references without forging DSL repos."""
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        return ""
    parts: list[str] = []
    for chunk in raw_ref.split(";"):
        cleaned = _PY_DICT_LITERAL_RE.sub("", chunk.strip()).strip()
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return "; ".join(parts)


def _trim(text: str, limit: int) -> str:
    clean = sanitize_public_text(text)
    if limit <= 0 or len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 3)] + "..."


def _coerce_config_value(canon_key: str, raw_val: _Stringifiable) -> str | int | float | bool | None:
    if raw_val is None or _is_container(raw_val):
        return None
    if canon_key in _CONFIG_INT_KEYS:
        return _coerce_strict_int(raw_val)
    if canon_key in _CONFIG_BOOL_KEYS:
        return _coerce_strict_bool(raw_val)
    if canon_key in _CONFIG_FLOAT_KEYS:
        return _coerce_finite_float(raw_val)
    if canon_key in _CONFIG_STR_KEYS:
        if not isinstance(raw_val, str):
            return None
        cleaned = sanitize_public_text(raw_val)
        return cleaned if cleaned else None
    return None


def project_public_effective_config(bundle_or_mapping: _Stringifiable) -> dict[str, PlainJsonValue]:
    """Return ONLY allowlisted, type-checked user-facing fields from ``effective_config``."""
    if _is_mapping(bundle_or_mapping):
        raw = bundle_or_mapping
    elif (
        isinstance(bundle_or_mapping, _HasEffectiveConfig)
        and _is_mapping(config := bundle_or_mapping.effective_config)
    ):
        raw = config
    else:
        return {}
    staged: dict[str, PlainJsonValue] = {}
    moe_route = raw.get("moe_route")
    if _is_mapping(moe_route):
        mc2_val = _coerce_strict_int(moe_route.get("enable_fused_mc2"))
        if mc2_val is not None:
            staged["enable_fused_mc2"] = mc2_val
        mso_val = _coerce_strict_bool(moe_route.get("multistream_overlap_shared_expert"))
        if mso_val is not None:
            staged["multistream_overlap_shared_expert"] = mso_val
    for raw_key, raw_val in raw.items():
        if not isinstance(raw_key, str):
            continue
        canon_key = PUBLIC_EFFECTIVE_CONFIG_ALIASES.get(raw_key)
        if canon_key is None:
            continue
        coerced = _coerce_config_value(canon_key, raw_val)
        if coerced is not None:
            staged[canon_key] = coerced
    return {k: staged[k] for k in PUBLIC_CONFIG_FIELD_ORDER if k in staged}


DEPLOYMENT_LABELS_ZH = dict(zip(DEPLOYMENT_MODE_LABELS.values(), (
    "混部", "PD 分离", "PD 仅 Prefill", "PD 仅 Decode", "PD 分离（非池化）", "PD 分离（池化）",
), strict=True))
_LEGACY_DEPLOYMENT_LABELS = dict(zip((
    "混部 Colocated", "PD 分离 [Disaggregated]", "PD 仅 Prefill [P-Pool]", "PD 仅 Decode [D-Pool]",
    "PD 分离 [非池化]", "PD 分离 [池化]",
), DEPLOYMENT_MODE_LABELS.values(), strict=True))


def deployment_label(value: str, lang: Literal["en", "zh"] = "en") -> str:
    canonical = DEPLOYMENT_MODE_LABELS.get(value, _LEGACY_DEPLOYMENT_LABELS.get(value, value))
    return DEPLOYMENT_LABELS_ZH.get(canonical, canonical) if lang == "zh" else canonical


KERNEL_STATUS_LABELS_ZH = {
    KERNEL_STATUS_EXISTING: "现成可用 (CANN/HCCL)",
    KERNEL_STATUS_AT_FLOOR: "现成可用 / 已近物理极限",
    KERNEL_STATUS_FRAMEWORK: "框架适配使能",
    KERNEL_STATUS_NEW_OP: "需新开发算子",
    KERNEL_STATUS_EXTEND_ABI: "需扩展算子 ABI",
    KERNEL_STATUS_EXTEND_TILING: "需扩展 Tiling",
    KERNEL_STATUS_NEW_OR_EXTEND: "需新开发或扩展算子",
}
_LEGACY_KERNEL_STATUS = {
    "现成可用 (Existing CANN/HCCL)": KERNEL_STATUS_EXISTING,
    "现成可用 / 已近物理极限 (Existing / At Floor)": KERNEL_STATUS_AT_FLOOR,
    "框架适配使能 (Framework Enablement)": KERNEL_STATUS_FRAMEWORK,
    "[需新开发算子]": KERNEL_STATUS_NEW_OP,
    "[需扩展算子 ABI]": KERNEL_STATUS_EXTEND_ABI,
    "[需扩展算子 Tiling]": KERNEL_STATUS_EXTEND_TILING,
    "[需新开发/扩展算子]": KERNEL_STATUS_NEW_OR_EXTEND,
}


def kernel_status_label(value: str, lang: Literal["en", "zh"]) -> str:
    for old, canonical in _LEGACY_KERNEL_STATUS.items():
        if value == old or value.startswith(f"{old} "):
            value = canonical + value.removeprefix(old)
            break
    if lang == "zh":
        for canonical, translated in KERNEL_STATUS_LABELS_ZH.items():
            if value == canonical or value.startswith(f"{canonical} "):
                return translated + value.removeprefix(canonical)
    return value


def normalize_graph_mode(value: str, phase: str) -> str:
    mode = value.strip().lower().removeprefix("aclgraph_")
    if mode == "decode_only_graph_capture":
        return "full" if phase == "decode" else "eager"
    return "eager" if mode == "none" else mode


class _PublicScenarioConfig(TypedDict):
    hardware_sku: str
    deployment_mode: str
    pd_transfer_mode: str
    phase: str
    prompt_tokens: int
    output_tokens: int
    concurrency_per_dp: int
    cluster_concurrency: int
    dp: int
    tp: int
    ep: int
    pp: int
    pcp: int
    dcp: int
    local_tp: int
    shared_tp: int
    sp: bool
    graph_mode: str
    weight_quant: str
    kv_cache_dtype: str
    indexer_kv_dtype: str
    speculative_method: str
    speculative_proposals: int
    speculative_accepted: float
    engram_offload: bool
    enable_fused_mc2: int
    multistream_overlap_shared_expert: bool


def project_public_scenario_config(bundle: ExportBundle) -> _PublicScenarioConfig:
    """Project canonical typed scenario & runtime config in fixed field order."""
    mem = bundle.memory_ledger
    eff = project_public_effective_config(bundle)
    pool = bundle.pd_pool_summary
    pd_pool = project_pd_pool(pool.value) if pool.present else None
    pd_xfer = str((pd_pool or {}).get("pd_transfer_mode") or eff.get("pd_transfer_mode") or "")
    cluster_c = int(bundle.cluster_concurrency or (mem.concurrency * max(1, mem.dp)))
    graph_mode = bundle.graph_capture_mode or str(eff.get("graph_mode") or "")
    mc2 = eff.get("enable_fused_mc2")
    return {
        "hardware_sku": sanitize_public_text(bundle.hardware_sku),
        "deployment_mode": deployment_label(sanitize_public_text(bundle.deployment_mode)),
        "pd_transfer_mode": sanitize_public_text(pd_xfer),
        "phase": sanitize_public_text(bundle.phase),
        "prompt_tokens": int(bundle.prompt_tokens),
        "output_tokens": int(bundle.output_tokens),
        "concurrency_per_dp": int(mem.concurrency),
        "cluster_concurrency": cluster_c,
        "dp": int(mem.dp),
        "tp": int(mem.tp),
        "ep": int(mem.ep),
        "pp": int(mem.pp),
        "pcp": int(mem.pcp),
        "dcp": int(mem.dcp),
        "local_tp": int(mem.local_tp),
        "shared_tp": int(mem.shared_tp),
        "sp": bool(bundle.sequence_parallel),
        "graph_mode": normalize_graph_mode(graph_mode, bundle.phase),
        "weight_quant": sanitize_public_text(mem.weight_quant_display or mem.weight_quant),
        "kv_cache_dtype": sanitize_public_text(mem.cache_dtype),
        "indexer_kv_dtype": sanitize_public_text(eff.get("indexer_kv_dtype") or ""),
        "speculative_method": sanitize_public_text(bundle.spec_method or "None"),
        "speculative_proposals": int(bundle.spec_proposals),
        "speculative_accepted": float(bundle.avg_accepted_tokens),
        "engram_offload": bool(mem.engram_host_offload),
        "enable_fused_mc2": mc2 if isinstance(mc2, int) else 0,
        "multistream_overlap_shared_expert": bool(eff.get("multistream_overlap_shared_expert", False)),
    }


def _same_public_config_values(left: _PublicScenarioConfig, right: _PublicScenarioConfig) -> bool:
    if abs(left["speculative_accepted"] - right["speculative_accepted"]) > FLOAT_DIFF_TOL:
        return False
    left_values: Mapping[str, _Stringifiable] = left
    right_values: Mapping[str, _Stringifiable] = right
    return all(
        left_values[key] == right_values[key]
        for key in PUBLIC_CONFIG_FIELD_ORDER if key not in _CONFIG_FLOAT_KEYS
    )


def is_same_public_config(before: ExportBundle, after: ExportBundle) -> bool:
    """Compare two bundles strictly on their allowlisted typed public configs."""
    return _same_public_config_values(
        project_public_scenario_config(before),
        project_public_scenario_config(after),
    )


def diff_public_scenario_configs(
    before: ExportBundle, after: ExportBundle, *, lang: Literal["en", "zh"] = "en",
) -> list[tuple[str, str, str]]:
    """Compare typed allowlisted configs and return fixed-order factual public diffs."""
    b_raw_eff = before.effective_config if isinstance(before.effective_config, Mapping) else {}
    a_raw_eff = after.effective_config if isinstance(after.effective_config, Mapping) else {}
    if b_raw_eff.get("solver_feasible") is False or a_raw_eff.get("solver_feasible") is False:
        return []
    bc = project_public_scenario_config(before)
    ac = project_public_scenario_config(after)
    zh = lang == "zh"
    diffs: list[tuple[str, str, str]] = []
    if bc["hardware_sku"] != ac["hardware_sku"]:
        diffs.append(("硬件型号" if zh else "Hardware SKU", bc["hardware_sku"] or "—", ac["hardware_sku"] or "—"))
    if bc["deployment_mode"] != ac["deployment_mode"] and (bc["deployment_mode"] or ac["deployment_mode"]):
        diffs.append(("部署形态" if zh else "Deployment Mode", deployment_label(bc["deployment_mode"], lang) or "—",
                      deployment_label(ac["deployment_mode"], lang) or "—"))
    b_pool, a_pool = before.pd_pool_summary, after.pd_pool_summary
    bp = (project_pd_pool(b_pool.value) if b_pool.present else None) or {}
    ap = (project_pd_pool(a_pool.value) if a_pool.present else None) or {}
    if (bp.get("pd_ratio"), bp.get("pd_transfer_mode"), bp.get("used_dies")) != (
        ap.get("pd_ratio"), ap.get("pd_transfer_mode"), ap.get("used_dies")
    ) and (bp or ap):
        b_txt = f"{bp.get('pd_ratio', '—')} ({bp.get('pd_transfer_mode', '—')}, {bp.get('used_dies', before.memory_ledger.total_dies)} dies)" if bp else deployment_label("colocated", lang)
        a_txt = f"{ap.get('pd_ratio', '—')} ({ap.get('pd_transfer_mode', '—')}, {ap.get('used_dies', after.memory_ledger.total_dies)} dies)" if ap else deployment_label("colocated", lang)
        diffs.append(("PD 池化配比" if zh else "PD Pool", b_txt, a_txt))
    elif bc["pd_transfer_mode"] != ac["pd_transfer_mode"]:
        diffs.append(("PD 传输模式" if zh else "PD Transfer", bc["pd_transfer_mode"] or "—", ac["pd_transfer_mode"] or "—"))
    if bc["phase"] != ac["phase"]:
        diffs.append(("推理阶段" if zh else "Phase", bc["phase"] or "—", ac["phase"] or "—"))
    if (bc["prompt_tokens"], bc["output_tokens"]) != (ac["prompt_tokens"], ac["output_tokens"]):
        diffs.append((
            "序列长度" if zh else "Prompt / Output",
            f"Prompt={bc['prompt_tokens']}, Output={bc['output_tokens']}",
            f"Prompt={ac['prompt_tokens']}, Output={ac['output_tokens']}",
        ))
    par_axes = (
        ("DP", bc["dp"], ac["dp"]), ("TP", bc["tp"], ac["tp"]), ("EP", bc["ep"], ac["ep"]),
        ("PP", bc["pp"], ac["pp"]), ("DCP", bc["dcp"], ac["dcp"]), ("PCP", bc["pcp"], ac["pcp"]),
        ("Local-TP", bc["local_tp"], ac["local_tp"]), ("Shared-TP", bc["shared_tp"], ac["shared_tp"]),
        ("SP", "ON" if bc["sp"] else "OFF", "ON" if ac["sp"] else "OFF"),
    )
    changed_axes = [(n, str(bv), str(av)) for n, bv, av in par_axes if bv != av]
    if changed_axes:
        diffs.append((
            "并行切分策略" if zh else "Parallelism",
            ", ".join(f"{n}={bv}" for n, bv, _ in changed_axes),
            ", ".join(f"{n}={av}" for n, _, av in changed_axes),
        ))
    if (bc["concurrency_per_dp"], bc["cluster_concurrency"]) != (ac["concurrency_per_dp"], ac["cluster_concurrency"]):
        diffs.append((
            "并发批量" if zh else "Batch / Concurrency",
            f"B/DP={bc['concurrency_per_dp']}, Cluster={bc['cluster_concurrency']}",
            f"B/DP={ac['concurrency_per_dp']}, Cluster={ac['cluster_concurrency']}",
        ))
    if (
        bc["speculative_method"] != ac["speculative_method"]
        or bc["speculative_proposals"] != ac["speculative_proposals"]
        or abs(bc["speculative_accepted"] - ac["speculative_accepted"]) > FLOAT_DIFF_TOL
    ):
        diffs.append((
            "投机配置" if zh else "Speculative",
            f"{bc['speculative_method']} (K={bc['speculative_proposals']}, acc={bc['speculative_accepted']:.2f})",
            f"{ac['speculative_method']} (K={ac['speculative_proposals']}, acc={ac['speculative_accepted']:.2f})",
        ))
    if (
        bc["weight_quant"] != ac["weight_quant"]
        or bc["kv_cache_dtype"] != ac["kv_cache_dtype"]
        or bc["indexer_kv_dtype"] != ac["indexer_kv_dtype"]
        or bc["engram_offload"] != ac["engram_offload"]
    ):
        b_idx = f", Indexer={bc['indexer_kv_dtype']}" if bc["indexer_kv_dtype"] else ""
        a_idx = f", Indexer={ac['indexer_kv_dtype']}" if ac["indexer_kv_dtype"] else ""
        diffs.append((
            "量化与缓存配置" if zh else "Quant / Cache",
            f"Weight={bc['weight_quant']}, KV={bc['kv_cache_dtype']}{b_idx}, Offload={'ON' if bc['engram_offload'] else 'OFF'}",
            f"Weight={ac['weight_quant']}, KV={ac['kv_cache_dtype']}{a_idx}, Offload={'ON' if ac['engram_offload'] else 'OFF'}",
        ))
    if bc["graph_mode"] != ac["graph_mode"]:
        diffs.append(("图捕获模式" if zh else "Graph Capture", bc["graph_mode"] or "—", ac["graph_mode"] or "—"))
    if bc["enable_fused_mc2"] != ac["enable_fused_mc2"]:
        diffs.append(("MC2 融合等级" if zh else "Fused MC2", str(bc["enable_fused_mc2"]), str(ac["enable_fused_mc2"])))
    if bc["multistream_overlap_shared_expert"] != ac["multistream_overlap_shared_expert"]:
        diffs.append((
            "共享专家多流掩盖" if zh else "MSO",
            "ON" if bc["multistream_overlap_shared_expert"] else "OFF",
            "ON" if ac["multistream_overlap_shared_expert"] else "OFF",
        ))
    return diffs


def project_recommended_checkpoint(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    """Allowlist-project recommended checkpoint metadata."""
    if not _is_mapping(raw):
        return None
    out: dict[str, PlainJsonValue] = {}
    for key in PUBLIC_CHECKPOINT_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if key == "uses_quarot":
            bval = _coerce_strict_bool(val)
            if bval is not None:
                out[key] = bval
        elif isinstance(val, str):
            out[key] = sanitize_public_text(val)
    return out or None


def project_serving_rules(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    """Allowlist-project serving rules (dropping hw_isa_guidance and unknown keys)."""
    if not _is_mapping(raw):
        return None
    out: dict[str, PlainJsonValue] = {}
    for key in PUBLIC_SERVING_RULE_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if key == "speculative_enabled":
            bval = _coerce_strict_bool(val)
            if bval is not None:
                out[key] = bval
        elif key == "draft_tp":
            if val is None:
                out[key] = None
            else:
                ival = _coerce_strict_int(val)
                if ival is not None:
                    out[key] = ival
        elif key == "capture_sizes":
            if _is_array(val):
                sizes: list[PlainJsonValue] = [int(x) for x in val if _is_strict_int(x) and x > 0]
                out[key] = sizes[:DEFAULT_MAX_CAPTURE_SIZES]
        elif isinstance(val, str):
            out[key] = sanitize_public_text(val)
    return out or None


def project_parallel_axes(raw: _Stringifiable) -> dict[str, int]:
    """Allowlist-project typed parallel axes dictionary."""
    if not _is_mapping(raw):
        return {}
    out: dict[str, int] = {}
    for axis in PUBLIC_PARALLEL_AXES:
        ival = _coerce_strict_int(raw.get(axis))
        if ival is not None and ival > 0:
            out[axis] = ival
    return out


def project_pd_pool(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    """Allowlist-project PD pool summary including typed prefill/decode parallel maps."""
    if not _is_mapping(raw):
        return None
    int_keys = frozenset({
        "prefill_instances", "decode_instances",
        "prefill_used_dies", "decode_used_dies", "used_dies",
    })
    float_keys = frozenset({"handoff_tpot_ms", "prefill_kv_rps", "e2e_total_tps"})
    out: dict[str, PlainJsonValue] = {}
    for key in PUBLIC_PD_POOL_KEYS:
        if key not in raw:
            continue
        val = raw[key]
        if key in {"prefill_parallel", "decode_parallel"}:
            axes = project_parallel_axes(val)
            if axes:
                out[key] = dict(axes)
        elif key in int_keys:
            ival = _coerce_strict_int(val)
            if ival is not None:
                out[key] = ival
        elif key in float_keys:
            fval = _coerce_finite_float(val)
            if fval is not None:
                out[key] = fval
        elif isinstance(val, str):
            cleaned = sanitize_public_text(val)
            if cleaned:
                out[key] = cleaned
    return out or None


def project_artifacts(raw: _Stringifiable, *, basenames_only: bool = True) -> dict[str, str]:
    """Allowlist-project generated artifact paths (stripping host-absolute paths)."""
    if not _is_mapping(raw):
        return {}
    out: dict[str, str] = {}
    for key in PUBLIC_ARTIFACT_KEYS:
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            continue
        cleaned = sanitize_public_text(val)
        if not cleaned:
            continue
        p = Path(cleaned)
        out[key] = p.name if (basenames_only or p.is_absolute()) else cleaned
    return out


def _project_gain_stage(raw: _Stringifiable, allowed_keys: tuple[str, ...]) -> dict[str, PlainJsonValue]:
    if not _is_mapping(raw):
        return {}
    bool_keys = frozenset({"tuned_evaluated", "original_fits_hbm"})
    int_keys = frozenset({"issues_fixed_count"})
    out: dict[str, PlainJsonValue] = {}
    for key in allowed_keys:
        if key not in raw:
            continue
        val = raw[key]
        if key == "label":
            if isinstance(val, str):
                out[key] = sanitize_public_text(val)
        elif key in bool_keys:
            bval = _coerce_strict_bool(val)
            if bval is not None:
                out[key] = bval
        elif key in int_keys:
            ival = _coerce_strict_int(val)
            if ival is not None:
                out[key] = ival
        elif val is None:
            out[key] = None
        else:
            fval = _coerce_finite_float(val)
            if fval is not None:
                out[key] = fval
    return out


def project_two_step_gain(raw: _Stringifiable) -> dict[str, PlainJsonValue]:
    """Allowlist-project two-step script audit gain KPIs."""
    if not _is_mapping(raw):
        return {}
    out: dict[str, PlainJsonValue] = {}
    if "step1_immediate_zero_code" in raw:
        s1 = _project_gain_stage(raw.get("step1_immediate_zero_code"), PUBLIC_STEP1_GAIN_KEYS)
        if s1:
            out["step1_immediate_zero_code"] = s1
    if "step2_deep_kernel_and_framework" in raw:
        s2 = _project_gain_stage(raw.get("step2_deep_kernel_and_framework"), PUBLIC_STEP2_GAIN_KEYS)
        if s2:
            out["step2_deep_kernel_and_framework"] = s2
    return out


def project_script_audit(
    raw: _Stringifiable,
    *,
    max_top_issues: int = DEFAULT_TOP_ISSUES_LIMIT,
    title_limit: int = DEFAULT_ISSUE_TITLE_LIMIT,
) -> dict[str, PlainJsonValue] | None:
    """Allowlist-project script audit report for ``agent_brief.json``."""
    if not _is_mapping(raw):
        return None
    raw_issues = raw.get("issues_found")
    raw_top = raw.get("top_issues")
    top_issues: list[PlainJsonValue] = []
    if _is_sequence(raw_issues):
        issues_count = sum(1 for item in raw_issues if _is_mapping(item))
        for item in raw_issues:
            if not _is_mapping(item):
                continue
            top_issues.append({
                "id": sanitize_public_text(item.get("issue_id") or item.get("id") or ""),
                "title": _trim(str(item.get("title") or ""), title_limit),
            })
            if len(top_issues) >= max_top_issues:
                break
    else:
        issues_count = _coerce_strict_int(raw.get("issues_count")) or 0
        if _is_sequence(raw_top):
            for item in raw_top:
                if not _is_mapping(item):
                    continue
                top_issues.append({
                    "id": sanitize_public_text(item.get("id") or item.get("issue_id") or ""),
                    "title": _trim(str(item.get("title") or ""), title_limit),
                })
                if len(top_issues) >= max_top_issues:
                    break
    out: dict[str, PlainJsonValue] = {
        "source_script": sanitize_public_text(raw.get("source_script") or ""),
        "issues_count": issues_count,
        "top_issues": top_issues,
        "two_step_gain": project_two_step_gain(raw.get("two_step_gain")),
        "optimized_script_path": sanitize_public_text(raw.get("optimized_script_path") or ""),
    }
    if isinstance(raw.get("deployment_mode_hint"), str) and raw.get("deployment_mode_hint"):
        out["deployment_mode_hint"] = sanitize_public_text(raw["deployment_mode_hint"])
    if isinstance(raw.get("stack_id"), str) and raw.get("stack_id"):
        out["stack_id"] = sanitize_public_text(raw["stack_id"])
    return out


def _project_mega_fusion(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    if isinstance(raw, MegaFusionBound):
        # The legacy attribute view exposes scalars and omits Slot fields.
        raw = {
            "region_op_ids": raw.region_op_ids,
            "exposed_before_ms": raw.exposed_before_ms,
            "boundary_lower_bound_ms": raw.boundary_lower_bound_ms,
            "tiled_engine_ms": raw.tiled_engine_ms,
            "gain_ceiling_ms": raw.gain_ceiling_ms,
            "gain_expected_ms": raw.gain_expected_ms,
            "eliminated_gm_bytes": raw.eliminated_gm_bytes,
            "ub_live_bytes": raw.ub_live_bytes,
            "ub_capacity_bytes": raw.ub_capacity_bytes,
        }
    if not _is_mapping(raw):
        return None
    ops_raw = raw.get("region_op_ids")
    ops: list[PlainJsonValue] = [
        sanitize_public_text(x)
        for x in (ops_raw if _is_sequence(ops_raw) else ())
        if isinstance(x, str) and sanitize_public_text(x)
    ]
    out: dict[str, PlainJsonValue] = {"region_op_ids": ops[:DEFAULT_MAX_OPS]}
    for key in (
        "exposed_before_ms", "boundary_lower_bound_ms", "tiled_engine_ms",
        "gain_ceiling_ms", "gain_expected_ms",
        "tilelang_simt_gain_ms", "tilelang_simd_or_ascendc_gain_ms",
    ):
        fval = _coerce_finite_float(raw.get(key))
        if fval is not None:
            out[key] = fval
    for key in ("eliminated_gm_bytes", "ub_live_bytes", "ub_capacity_bytes"):
        ival = _coerce_strict_int(raw.get(key))
        if ival is not None:
            out[key] = ival
    ub_warn = raw.get("ub_wall_warning")
    if isinstance(ub_warn, str) and ub_warn.strip():
        out["ub_wall_warning"] = sanitize_public_text(ub_warn)
    return out


def _project_space_time(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    if isinstance(raw, SpaceTimeTradeoffSpec):
        raw = plain_json_value(project_json(raw))
    if not _is_mapping(raw):
        return None
    out: dict[str, PlainJsonValue] = {}
    for key in ("direction", "mechanism"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = sanitize_public_text(val)
    for key in ("delta_hbm_bytes", "free_hbm_headroom_bytes", "delta_concurrency_per_dp"):
        ival = _coerce_strict_int(raw.get(key))
        if ival is not None:
            out[key] = ival
    for key in ("delta_step_ms", "delta_tps_per_die"):
        fval = _coerce_finite_float(raw.get(key))
        if fval is not None:
            out[key] = fval
    feas = _coerce_strict_bool(raw.get("feasible_under_hbm_and_sla"))
    if feas is not None:
        out["feasible_under_hbm_and_sla"] = feas
    return out or None


def _project_cross_hw(raw: _Stringifiable) -> dict[str, PlainJsonValue] | None:
    if isinstance(raw, CrossHwOffloadSpec):
        raw = plain_json_value(project_json(raw))
    if not _is_mapping(raw):
        return None
    out: dict[str, PlainJsonValue] = {}
    for key in ("target_component", "source_tier", "transfer_engine"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = sanitize_public_text(val)
    for key in ("compute_hide_window_ms", "transfer_ms", "net_exposed_ms", "delta_tps_per_die"):
        fval = _coerce_finite_float(raw.get(key))
        if fval is not None:
            out[key] = fval
    for key in ("freed_hbm_bytes", "delta_concurrency_per_dp"):
        ival = _coerce_strict_int(raw.get(key))
        if ival is not None:
            out[key] = ival
    return out or None


def project_codesign_opportunities(
    raw_items: _Stringifiable, *, max_items: int = DEFAULT_MAX_CODESIGN_OPPS,
) -> list[dict[str, PlainJsonValue]]:
    """Allowlist-project ``CoDesignOpportunity`` records (MegaFusion, SpaceTime, CrossHw)."""
    if not _is_sequence(raw_items):
        return []
    projected: list[dict[str, PlainJsonValue]] = []
    for item in raw_items:
        if len(projected) >= max_items:
            break
        if isinstance(item, CoDesignOpportunity):
            item = {
                "opportunity_id": item.opportunity_id,
                "kind": item.kind,
                "track": item.track,
                "readiness": item.readiness,
                "title": item.title,
                "evidence_refs": item.evidence_refs,
            }
        if not _is_mapping(item):
            continue
        kind = sanitize_public_text(item.get("kind"))
        if kind not in PUBLIC_CODESIGN_KINDS:
            continue
        raw_refs = item.get("evidence_refs")
        refs: list[PlainJsonValue] = [
            sanitize_source_ref(r)
            for r in (raw_refs if _is_sequence(raw_refs) else ())
            if isinstance(r, str) and sanitize_source_ref(r)
        ]
        rec: dict[str, PlainJsonValue] = {
            "opportunity_id": sanitize_public_text(item.get("opportunity_id")),
            "kind": kind,
            "track": sanitize_public_text(item.get("track")),
            "readiness": sanitize_public_text(item.get("readiness")),
            "title": sanitize_public_text(item.get("title")),
            "evidence_refs": refs[:DEFAULT_MAX_REFS],
        }
        mf = _project_mega_fusion(item.get("mega_fusion"))
        st = _project_space_time(item.get("space_time"))
        xhw = _project_cross_hw(item.get("cross_hw"))
        if mf is not None:
            rec["mega_fusion"] = mf
        if st is not None:
            rec["space_time"] = st
        if xhw is not None:
            rec["cross_hw"] = xhw
        projected.append(rec)
    return projected


def _project_attribution_record(item: _Stringifiable) -> dict[str, int | str] | None:
    if isinstance(item, EngineeringAttributionRecord):
        return {
            "region_id": _trim(item.region_id, DEFAULT_DUAL_TRACK_KEY_LIMIT),
            "category": item.category,
            "attributed_gain_ns": int(item.attributed_gain_ns),
            "abi_query_key": _trim(item.abi_query_key, DEFAULT_DUAL_TRACK_KEY_LIMIT),
            "detail": _trim(item.detail, DEFAULT_DUAL_TRACK_DETAIL_LIMIT),
        }
    if not _is_mapping(item):
        return None
    cat = sanitize_public_text(item.get("category"))
    region_id = _trim(str(item.get("region_id") or ""), DEFAULT_DUAL_TRACK_KEY_LIMIT)
    gain = _coerce_strict_int(item.get("attributed_gain_ns"))
    if cat not in ENGINEERING_ATTRIBUTION_CATEGORIES or not region_id or gain is None or gain < 0:
        return None
    return {
        "region_id": region_id,
        "category": cat,
        "attributed_gain_ns": gain,
        "abi_query_key": _trim(str(item.get("abi_query_key") or ""), DEFAULT_DUAL_TRACK_KEY_LIMIT),
        "detail": _trim(str(item.get("detail") or ""), DEFAULT_DUAL_TRACK_DETAIL_LIMIT),
    }


def _project_dual_track_mapping(raw: Mapping[_Stringifiable, _Stringifiable], *, cap: int) -> dict[str, PlainJsonValue] | None:
    scope = sanitize_public_text(raw.get("bound_scope"))
    if scope not in BOUND_SCOPES:
        return None
    ints: dict[str, int] = {}
    for key in _DUAL_TRACK_NONNEG_INT_FIELDS:
        ival = _coerce_strict_int(raw.get(key))
        if ival is None or ival < 0:
            return None
        ints[key] = ival
    raw_obs = raw.get("t_obs_ns")
    t_obs_ns: int | None = None
    if raw_obs is not None:
        t_obs_ns = _coerce_strict_int(raw_obs)
        if t_obs_ns is None or t_obs_ns < 0:
            return None
    raw_gap_obs = raw.get("gap_sim_vs_obs_ns")
    gap_sim_vs_obs_ns: int | None = None
    if raw_gap_obs is not None:
        gap_sim_vs_obs_ns = _coerce_strict_int(raw_gap_obs)
        if gap_sim_vs_obs_ns is None:
            return None
    computed_totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
    bounded_attrs: list[PlainJsonValue] = []
    raw_attrs = raw.get("attributions")
    if _is_sequence(raw_attrs):
        for item in raw_attrs:
            rec = _project_attribution_record(item)
            if rec is None:
                continue
            computed_totals[str(rec["category"])] += int(rec["attributed_gain_ns"])
            if len(bounded_attrs) < cap:
                bounded_attrs.append(dict(rec))
    raw_totals = raw.get("attribution_totals_ns")
    if _is_mapping(raw_totals):
        totals: dict[str, int] = {}
        for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER:
            val = _coerce_strict_int(raw_totals.get(cat))
            totals[cat] = val if (val is not None and val >= 0) else 0
    else:
        totals = computed_totals
    return {
        "bound_scope": scope,
        "t_sim_ns": ints["t_sim_ns"],
        "l_global_ns": ints["l_global_ns"],
        "l_cur_ship_ns": ints["l_cur_ship_ns"],
        "l_cur_fused_ns": ints["l_cur_fused_ns"],
        "u_cur_ns": ints["u_cur_ns"],
        "u_fused_ns": ints["u_fused_ns"],
        "t_obs_ns": t_obs_ns,
        "gap_global_ns": ints["gap_global_ns"],
        "gap_cur_op_ns": ints["gap_cur_op_ns"],
        "gap_witness_fused_ns": ints["gap_witness_fused_ns"],
        "gap_sim_vs_obs_ns": gap_sim_vs_obs_ns,
        "fusion_breakthrough_ns": ints["fusion_breakthrough_ns"],
        "attribution_totals_ns": dict(totals),
        "attributions": bounded_attrs,
    }


def project_dual_track_bounds(
    raw: _Stringifiable, *, max_attributions: int = DEFAULT_MAX_DUAL_TRACK_ATTRIBUTIONS,
) -> dict[str, PlainJsonValue] | None:
    """Allowlist-project L0 ``DualTrackBoundSummary`` preserving all 4 separated gaps (zero clamping)."""
    if raw is None:
        return None
    cap = max(0, int(max_attributions))
    if isinstance(raw, DualTrackBoundSummary):
        totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
        bounded_attrs: list[PlainJsonValue] = []
        for item in raw.attributions:
            totals[item.category] += int(item.attributed_gain_ns)
            if len(bounded_attrs) < cap:
                rec = _project_attribution_record(item)
                if rec is not None:
                    bounded_attrs.append(dict(rec))
        return {
            "bound_scope": raw.bound_scope,
            "t_sim_ns": int(raw.t_sim_ns),
            "l_global_ns": int(raw.l_global_ns),
            "l_cur_ship_ns": int(raw.l_cur_ship_ns),
            "l_cur_fused_ns": int(raw.l_cur_fused_ns),
            "u_cur_ns": int(raw.u_cur_ns),
            "u_fused_ns": int(raw.u_fused_ns),
            "t_obs_ns": raw.t_obs_ns.value if raw.t_obs_ns.status == "present" else None,
            "gap_global_ns": int(raw.gap_global_ns),
            "gap_cur_op_ns": int(raw.gap_cur_op_ns),
            "gap_witness_fused_ns": int(raw.gap_witness_fused_ns),
            "gap_sim_vs_obs_ns": gap.value if (gap := raw.gap_sim_vs_obs_ns).status == "present" else None,
            "fusion_breakthrough_ns": int(raw.fusion_breakthrough_ns),
            "attribution_totals_ns": dict(totals),
            "attributions": bounded_attrs,
        }
    if _is_mapping(raw):
        return _project_dual_track_mapping(raw, cap=cap)
    return None


AGENT_BRIEF_V2_SCHEMA = "mindie-sim.agent-brief/2"
BRIEF_CI_LIMIT = 4607
BRIEF_WIRE_LIMIT = 8191
BRIEF_REPRO_LIMIT = 512


class ExportContractError(ModelingError):
    """A sealed export receipt is missing or violates the public wire contract."""


def require_step_kpis(bundle: ExportBundle) -> StepKpiReceipt:
    if bundle.kpi_receipt.present:
        receipt = bundle.kpi_receipt.value
        match receipt:
            case StepKpiReceipt(step_span_ns=_):
                return receipt
    raise ExportContractError("EXPORT_STEP_KPI_RECEIPT_REQUIRED")


def public_report_text(value: _Stringifiable) -> str:
    text = sanitize_public_text(value)
    text = re.sub(r"(?:https?:)?//[^\s<>]+", "[URL omitted]", text)
    for term in BANNED_ZH_TECH_TRANSLATIONS:
        text = text.replace(term, "[term omitted]")
    return text


def project_export_surface(bundle: ExportBundle) -> SurfaceBundle:
    """Prepare the public report source for every renderer."""
    if not bundle.infeasible_receipt.present:
        require_step_kpis(bundle)
    surface = bundle if isinstance(bundle, SurfaceBundle) else _surface_bundle(bundle, schema=bundle.schema)
    return seal_delivery(replace(
        surface, model_name=public_report_text(surface.model_name), hardware_sku=public_report_text(surface.hardware_sku),
        stack_label=public_report_text(surface.stack_label), topology_preset=public_report_text(surface.topology_preset),
    ))


def project_delivery(bundle: SurfaceBundle) -> dict[str, PlainJsonValue]:
    delivery = bundle.delivery
    if delivery is None:
        return {}
    failures = delivery.capacity_failures
    payload = _plain_record(replace(delivery, capacity_failures=failures[:8]).to_dict())
    payload["capacity_failure_count"] = len(failures)
    payload["deployment_verdict"] = "hbm_admissible" if delivery.hbm_feasible else "hbm_infeasible"
    return payload


def project_export_summary(bundle: SurfaceBundle) -> dict[str, PlainJsonValue | Mapping[str, JsonValue]]:
    """Bounded public KPI, capacity, observation, and provenance summary."""
    delivery = project_delivery(bundle)
    summary: dict[str, PlainJsonValue | Mapping[str, JsonValue]] = {
        "model_name": bundle.model_name, "hardware_sku": bundle.hardware_sku, "phase": bundle.phase,
        "origin_receipt_sha256": bundle.origin_receipt_sha256, "case_sha256": bundle.case_digest,
        "deployment_sha256": bundle.resolved_deployment_sha256,
        "workload_sha256": bundle.workload_binding_sha256,
        "observation": bundle.calibration_basis.value if bundle.calibration_basis.present else None,
        **delivery,
    }
    if bundle.kpi_receipt.present:
        summary["step_span_ns"] = bundle.kpi_receipt.value.step_span_ns
        summary["step_l_star_ns"] = bundle.kpi_receipt.value.step_l_star_ns
        summary["b_vram_max"] = bundle.kpi_receipt.value.b_vram_max.value if bundle.kpi_receipt.value.b_vram_max.status == "present" else None
    return summary


def project_delivery_comparison(before: SurfaceBundle, after: SurfaceBundle) -> dict[str, PlainJsonValue]:
    first, second = before.delivery, after.delivery
    if first is None or second is None or not (first.hbm_feasible and second.hbm_feasible):
        return {"status": "unavailable", "reason": "delivery_ineligible", "serving_goodput_gain_pct": None}
    keys = ("hardware_sku", "phase", "prompt_tokens", "output_tokens", "weight_quant", "kv_cache_dtype")
    before_config: Mapping[str, _Stringifiable] = project_public_scenario_config(before)
    after_config: Mapping[str, _Stringifiable] = project_public_scenario_config(after)
    before_workload = (before.context_tokens, before.tokens_per_seq, before.sequences, before.cluster_concurrency)
    after_workload = (after.context_tokens, after.tokens_per_seq, after.sequences, after.cluster_concurrency)
    before_binding, after_binding = before.workload_binding_sha256, after.workload_binding_sha256
    if (
        any(before_config[key] != after_config[key] for key in keys)
        or before_workload != after_workload
        or (before_binding and after_binding and before_binding != after_binding)
        or (before.model_name, before.scope, before.ttft_slo_ms, before.tpot_slo_ms) != (
            after.model_name, after.scope, after.ttft_slo_ms, after.tpot_slo_ms,
        )
        or (first.allocated_dies, first.role, first.service_window_scope)
        != (second.allocated_dies, second.role, second.service_window_scope)
    ):
        return {"status": "incomparable", "reason": "delivery_binding_differs", "serving_goodput_gain_pct": None}
    if before.case_digest and before.case_digest == after.case_digest:
        return {"status": "equivalent_plan", "reason": "identical_case", "serving_goodput_gain_pct": None}
    initial, final = first.serving_output_tps_per_die, second.serving_output_tps_per_die
    if initial.status != "present" or initial.value <= 0 or final.status != "present":
        return {"status": "unavailable", "reason": "serving_goodput_unavailable", "serving_goodput_gain_pct": None}
    return {"status": "evaluated", "serving_goodput_gain_pct": 100 * (final.value / initial.value - 1)}


def _json_value(value: _Stringifiable) -> PlainJsonValue:
    if value is None or isinstance(value, (str, bool, int)) or _is_finite_number(value):
        return value
    if _is_array(value):
        return [_json_value(item) for item in value]
    raise ExportContractError("AGENT_BRIEF_INVALID_VALUE")


OPTIMIZATION_LEVELS = ("L1", "L2", "L3", "L4", "L5")
_KERNEL_ACTION_FIELDS = (
    "card_id", "kernel", "category", "tier", "engineering_cost_tier", "replaces_chain", "replaces_op_ids",
    "before_model_ms", "after_model_ms", "expected_gain_ms", "lstar_model_ms", "eliminated_hbm_bytes",
    "saved_kernel_launches", "sram_residency_summary", "feasibility",
)


def _plain_record(value: JsonValue) -> dict[str, PlainJsonValue]:
    plain = plain_json_value(value)
    if isinstance(plain, dict):
        return plain
    raise ExportContractError("EXPORT_RECORD_REQUIRED")


def _structured_evidence(raw: _Stringifiable) -> PlainJsonValue:
    if is_dataclass(raw):
        return _structured_evidence(plain_json_value(project_json(raw)))
    if _is_mapping(raw):
        return {str(key): _structured_evidence(value) for key, value in raw.items()}
    if _is_array(raw):
        return [_structured_evidence(item) for item in raw]
    return _json_value(raw)


@runtime_checkable
class _HasL1(Protocol):
    @property
    def L1(self) -> _Stringifiable: ...


@runtime_checkable
class _HasL2(Protocol):
    @property
    def L2(self) -> _Stringifiable: ...


@runtime_checkable
class _HasL3(Protocol):
    @property
    def L3(self) -> _Stringifiable: ...


@runtime_checkable
class _HasL4(Protocol):
    @property
    def L4(self) -> _Stringifiable: ...


@runtime_checkable
class _HasL5(Protocol):
    @property
    def L5(self) -> _Stringifiable: ...


def project_tiered_optimization_ladder(raw: _Stringifiable) -> dict[str, PlainJsonValue]:
    """Keep versioned ladder evidence in its original shape."""
    if is_dataclass(raw):
        raw = plain_json_value(project_json(raw))
    if _is_mapping(raw):
        return {str(key): _structured_evidence(value) for key, value in raw.items()}
    # Older producers exposed only the levels for which they had evidence.
    out: dict[str, PlainJsonValue] = {}
    match raw:
        case _HasL1(L1=level) if level is not None:
            out["L1"] = _structured_evidence(level)
    match raw:
        case _HasL2(L2=level) if level is not None:
            out["L2"] = _structured_evidence(level)
    match raw:
        case _HasL3(L3=level) if level is not None:
            out["L3"] = _structured_evidence(level)
    match raw:
        case _HasL4(L4=level) if level is not None:
            out["L4"] = _structured_evidence(level)
    match raw:
        case _HasL5(L5=level) if level is not None:
            out["L5"] = _structured_evidence(level)
    return out


def _brief_record(raw: _Stringifiable, keys: tuple[str, ...], *, complete: bool = False) -> dict[str, PlainJsonValue]:
    if not _is_mapping(raw) or (complete and any(key not in raw for key in keys)):
        raise ExportContractError("AGENT_BRIEF_RECORD_REQUIRED")
    return {key: _json_value(raw[key]) for key in keys if key in raw}


def _brief_records(raw: _Stringifiable, keys: tuple[str, ...], limit: int) -> list[PlainJsonValue]:
    if not _is_array(raw) or len(raw) > limit:
        raise ExportContractError("AGENT_BRIEF_RECORD_LIMIT")
    return [_brief_record(item, keys) for item in raw]


def _receipt_fields(
    receipt: type[StepKpiReceipt | SlaDimensionReceipt | InfeasibleDiagnosticReceipt | CapabilityGap | ComparisonDecisionReceipt],
) -> tuple[str, ...]:
    return receipt.__match_args__


def _project_step_kpis(raw: _Stringifiable) -> dict[str, PlainJsonValue]:
    if not _is_mapping(raw):
        raise ExportContractError("EXPORT_STEP_KPI_RECEIPT_REQUIRED")
    projected = _brief_record(raw, tuple(key for key in _receipt_fields(StepKpiReceipt) if key != "sla_dimensions"), complete=True)
    dimensions = raw.get("sla_dimensions")
    if not _is_array(dimensions):
        raise ExportContractError("AGENT_BRIEF_SLA_DIMENSIONS_REQUIRED")
    projected["sla_dimensions"] = [
        _brief_record(item, _receipt_fields(SlaDimensionReceipt), complete=True) for item in dimensions
    ]
    if "obs_wall" in raw:
        obs_wall = raw["obs_wall"]
        projected["obs_wall"] = (
            None if obs_wall is None else _brief_record(obs_wall, ObsWallTiming.__match_args__, complete=True)
        )
    ns_fields = ("step_span_ns", "idle_or_wait_ns", "step_l_star_ns", "step_conservation_err_ns",
                 "exposed_cube_ns", "exposed_vector_ns", "exposed_hbm_ns", "exposed_comm_ns",
                 "exposed_aicpu_ns", "exposed_host_bubble_ns")
    if (any(not _is_strict_int(value := projected[key]) or value < 0 for key in ns_fields)
            or projected["step_conservation_err_ns"] != 0
            or projected["sla_verdict"] not in ("PASS", "FAIL", "UNRESOLVED", "UNCONSTRAINED", "INAPPLICABLE")):
        raise ExportContractError("AGENT_BRIEF_INVALID_STEP_KPIS")
    return projected


BRIEF_SCENARIO_FIELDS = (
    "model", "hardware_sku", "phase", "scope", "deployment_mode", "topology_preset",
    "prompt_tokens", "output_tokens", "context_tokens", "concurrency_per_dp", "stack_label",
)
BRIEF_WORKLOAD_FIELDS = ("binding_sha256", "dataset_fingerprint_sha256", "profile_id", "badge", "workload_mode")
BRIEF_WALL_FIELDS = (
    "b_active_per_dp", "b_prefix_max", "b_sla_max", "b_sla_certified_global", "b_vram_max",
    "b_goodput_opt", "unresolved_intervals", "first_wall_hit", "second_wall_hit",
)


def project_agent_brief_mapping(raw: Mapping[str, _Stringifiable]) -> dict[str, PlainJsonValue]:
    """Project the allowlisted v2 wire shape, preserving sealed KPI values exactly."""
    if not _is_mapping(raw) or raw.get("schema") != AGENT_BRIEF_V2_SCHEMA:
        raise ExportContractError("AGENT_BRIEF_SCHEMA_REQUIRED:mindie-sim.agent-brief/2")
    outcome = raw.get("domain_outcome")
    if outcome not in ("ok", "partial", "infeasible"):
        raise ExportContractError("AGENT_BRIEF_DOMAIN_OUTCOME_REQUIRED")
    common = ("schema", "domain_outcome", "repro_cmd", "repro_status")
    out = _brief_record(raw, common, complete=True)
    if not isinstance(out["repro_cmd"], str) or len(out["repro_cmd"].encode("utf-8")) > BRIEF_REPRO_LIMIT:
        raise ExportContractError("AGENT_BRIEF_REPRO_COMMAND_LIMIT")
    if out["repro_status"] not in ("runnable", "template"):
        raise ExportContractError("AGENT_BRIEF_REPRO_STATUS_INVALID")
    out["scenario"] = _brief_record(raw.get("scenario"), BRIEF_SCENARIO_FIELDS)
    if outcome == "infeasible" and raw.get("kpis") is None:
        if (raw.get("status") != "infeasible" or "kpis" not in raw or raw["kpis"] is not None
                or raw.get("top_bottlenecks") not in ([], ()) or raw.get("unavailable_reason") != "pre_eval_infeasible"):
            raise ExportContractError("AGENT_BRIEF_INVALID_INFEASIBLE_CORE")
        out.update(status="infeasible", kpis=None, top_bottlenecks=[], unavailable_reason="pre_eval_infeasible")
        out["infeasible_receipt"] = _brief_record(
            raw.get("infeasible_receipt"), _receipt_fields(InfeasibleDiagnosticReceipt), complete=True,
        )
    else:
        out.update(_brief_record(raw, (
            "origin_receipt_sha256", "repro_argv", "repro_cmd_sha256", "omitted_gap_count", "run_id",
            "data_manifest_sha256",
        ), complete=True))
        argv = out["repro_argv"]
        if (not isinstance(argv, list) or not all(isinstance(item, str) for item in argv)
                or len(json.dumps(argv, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > BRIEF_REPRO_LIMIT):
            raise ExportContractError("AGENT_BRIEF_REPRO_ARGV_LIMIT")
        out["kpis"] = _project_step_kpis(raw.get("kpis"))
        out["workload_fingerprint"] = _brief_record(raw.get("workload_fingerprint"), BRIEF_WORKLOAD_FIELDS)
        out["walls"] = _brief_record(raw.get("walls"), BRIEF_WALL_FIELDS)
        out["top_bottlenecks"] = _brief_records(raw.get("top_bottlenecks"), ("resource", "exposed_ns"), 3)
        out["framework_capability_gaps"] = _brief_records(
            raw.get("framework_capability_gaps"), _receipt_fields(CapabilityGap), 3,
        )
    if "delivery" in raw:
        delivery = raw["delivery"]
        if not _is_mapping(delivery):
            raise ExportContractError("AGENT_BRIEF_RECORD_REQUIRED")
        delivery_record = _brief_record(delivery, (
            "role", "service_window_ns", "service_window_scope", "allocated_dies", "used_dies", "input_tps",
            "serving_output_tps_per_die", "passing_output_tps_per_allocated_die", "hbm_feasible",
            "sla_verdict", "capacity_failure_count", "deployment_verdict",
        ), complete=True)
        delivery_record["capacity_failures"] = _brief_records(delivery["capacity_failures"], (
            "role", "rank", "stage", "installed_hbm_bytes", "usable_hbm_bytes", "resident_hbm_bytes",
            "load_peak_hbm_bytes",
        ), 8)
        out["delivery"] = delivery_record
        if outcome == "infeasible" and isinstance(kpis := out["kpis"], dict):
            if delivery_record["hbm_feasible"] or kpis["sla_verdict"] != "INAPPLICABLE":
                raise ExportContractError("AGENT_BRIEF_INVALID_HBM_CORE")
            out["status"] = "infeasible"
    if raw.get("lang") == "zh":
        out["lang"] = "zh"
    if "observation" in raw:
        out["observation"] = _brief_record(raw["observation"], (
            "status", "capture_sha256", "mismatches", "alignment", "aligned_matches", "qualified_matches",
        ))
    if "delivery_comparison" in raw:
        out["delivery_comparison"] = _brief_record(raw["delivery_comparison"], (
            "before_origin_sha256", "after_origin_sha256", "status", "reason", "serving_goodput_gain_pct",
        ))
    if raw.get("comparison_decision") is not None:
        out["comparison_decision"] = _brief_record(raw["comparison_decision"], _receipt_fields(ComparisonDecisionReceipt))
    if raw.get("recommended_checkpoint") is not None:
        out["recommended_checkpoint"] = project_recommended_checkpoint(raw["recommended_checkpoint"])
    if raw.get("dual_track_bounds") is not None:
        bounds = project_dual_track_bounds(raw["dual_track_bounds"])
        if bounds is not None:
            out["dual_track_bounds"] = bounds
    if "generated_files" in raw:
        out["generated_files"] = dict(project_artifacts(raw["generated_files"]))
    if "kernel_actions" in raw:
        items = raw["kernel_actions"]
        if not _is_array(items) or len(items) > 5:
            raise ExportContractError("AGENT_BRIEF_RECORD_LIMIT")
        actions: list[dict[str, PlainJsonValue]] = []
        for item in items:
            if not _is_mapping(item):
                raise ExportContractError("AGENT_BRIEF_RECORD_REQUIRED")
            actions.append({key: _structured_evidence(item[key]) for key in _KERNEL_ACTION_FIELDS if key in item})
        if any(action.get("category") not in ("new_fused_kernel", "tune_existing_kernel", "at_physical_floor")
               for action in actions):
            raise ExportContractError("AGENT_BRIEF_KERNEL_ACTION_CATEGORY_INVALID")
        out["kernel_actions"] = list(actions)
    if "codesign_opportunities" in raw:
        out["codesign_opportunities"] = list(project_codesign_opportunities(raw["codesign_opportunities"]))
    if "tiered_optimization_ladder" in raw:
        out["tiered_optimization_ladder"] = project_tiered_optimization_ladder(raw["tiered_optimization_ladder"])
    if "script_audit" in raw:
        audit = project_script_audit(raw["script_audit"])
        if audit is not None:
            out["script_audit"] = audit
    if "compaction_receipt" in raw:
        receipt = raw["compaction_receipt"]
        if not _is_mapping(receipt):
            raise ExportContractError("AGENT_BRIEF_INVALID_COMPACTION_RECEIPT")
        tier = receipt.get("tier_applied")
        if not isinstance(tier, str) or tier not in ("T1", "T2", "T3", "T4", "T5"):
            raise ExportContractError("AGENT_BRIEF_INVALID_COMPACTION_RECEIPT")
        counts = receipt.get("omitted_counts")
        keys = ("dual_track_attributions", "kernel_actions", "script_audit", "recommended_checkpoint",
                "generated_files", "dual_track_bounds", "comparison_decision", "delivery_comparison", "observation",
                "codesign_opportunities")
        projected = _brief_record(counts, keys)
        if any(not _is_strict_int(count) or count < 0 for count in projected.values()):
            raise ExportContractError("AGENT_BRIEF_INVALID_OMITTED_COUNT")
        out["compaction_receipt"] = {"tier_applied": tier, "omitted_counts": projected}
    return out


__all__ = [
    "PUBLIC_ARTIFACT_KEYS",
    "PUBLIC_ATTRIBUTION_CATEGORY_ORDER",
    "PUBLIC_BACKENDS",
    "PUBLIC_CHECKPOINT_KEYS",
    "PUBLIC_CODESIGN_KINDS",
    "PUBLIC_CONFIG_FIELD_ORDER",
    "PUBLIC_PARALLEL_AXES",
    "PUBLIC_PD_POOL_KEYS",
    "PUBLIC_PIPE_NAMES",
    "PUBLIC_SERVING_RULE_KEYS",
    "THREE_TRACK_LABELS",
    "TRACK_DISPLAY_LABELS_EN",
    "TRACK_DISPLAY_LABELS_ZH",
    "diff_public_scenario_configs",
    "format_track_label",
    "is_same_public_config",
    "normalize_public_backend",
    "project_agent_brief_mapping",
    "project_artifacts",
    "project_codesign_opportunities",
    "project_dual_track_bounds",
    "project_parallel_axes",
    "project_pd_pool",
    "project_public_effective_config",
    "project_public_scenario_config",
    "project_recommended_checkpoint",
    "project_script_audit",
    "project_serving_rules",
    "project_two_step_gain",
    "sanitize_public_text",
    "sanitize_source_ref",
]
