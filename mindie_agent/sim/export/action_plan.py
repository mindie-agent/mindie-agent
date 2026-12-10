# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Receipt-driven D3 taxonomy, Waterfall accounting, Sheet 4 cards & 3-track roadmap.

[Role] Own single-source comparison accounting and actionable task projection over
  aligned ``ExportBundle`` comparisons:
  (1) Strict 3-category operator taxonomy enforcing the unified inclusive
      ``>= 0.050 ms`` materiality gate (and ``> 0 us/(tok*die)``) across BOTH
      genuine ``N->1`` new fused kernels (``[需新开发融合算子]``) and shipping
      ``1->1`` tuning groups (``[现成算子深度调优]``), routing sub-threshold
      micro-fusions cleanly to ``Residual Ops`` (``[已近物理下界 / 无需改动]``,
      zero cards and zero framework roadmap badges);
  (2) Exact signed Waterfall Ledger accounting conserving ``Step_ms`` and
      ``us/(tok*die)`` across Sheet 2 columns ``AB..AF`` and Sheet 4;
  (3) Deterministic canonical ABI ``card_id`` generation (zero ``_2`` serial
      suffixes), max-gain submodule attribution, and ``<= 12`` high-signal cards;
  (4) Pure receipt-driven 3-track roadmap (``[1] 配置与并行`` /
      ``[2] 框架图与多流改造`` / ``[3] 新算子开发与 Tiling 调优``) with strict
      allowlist-only public view projection and inclusive ``>= 0.050 ms`` gate.
[Invariants] Zero string-sniffing prose dispatch tables, zero ``>=75%/78%/85%``
  target phrases, zero guessed ``.py`` paths, zero ACLGraph catch-all defaults,
  zero ``1->1`` native ops in Track ``[2]``, zero sub-``0.050 ms`` promotions,
  and zero raw internal keys or ``str(dict)`` leaks in public diffs/receipts.
[Timeouts & Locks] Pure O(Aligned Rows) in-memory passes; no I/O or locks.
[Side-Effect Policy] Read-only over immutable export data records.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import label
from mindie_agent.sim.schema.json_wire import JsonTree, normalize_json_object
from mindie_agent.sim.schema.report import (
    BINDING_STATE_MEASURED,
    BINDING_STATE_UNBOUND_FORMULA,
    CONSERVATION_EPS_MS,
    DEFAULT_TOP_OPTIMIZE_KERNELS,
    KIB_BYTES,
    MIN_DENOM_EPS,
    NS_PER_MS,
    NS_PER_US,
    OVERLAP_EXPOSED_EPS_US,
    TRACK_CONFIG_ENV,
    TRACK_FRAMEWORK,
    TRACK_KERNEL,
    US_PER_MS,
    ActionRoadmapRow,
    AlignedComparisonRow,
    ComparisonRequest,
    ExportBundle,
    FormulaEvaluationReceipt,
    KernelSramProof,
    NewKernelBacklogItem,
    OperatorExportRow,
    PendingKernelItem,
    bundle_step_int_ns,
    op_exposed_int_ns,
)
from mindie_agent.sim.schema.step import EngineStepReceipt, StageReceipt

from .comparison import _receipt_occurrences
from .public_view import (
    PUBLIC_PIPE_NAMES,
    THREE_TRACK_LABELS,
    diff_public_scenario_configs,
    is_same_public_config,
    kernel_status_label,
    project_public_scenario_config,
    sanitize_public_text,
    sanitize_source_ref,
)

_ActionBucket = Literal["config", "new", "tune", "residual"]
_KernelCategory = Literal["new_fused_kernel", "tune_existing_kernel", "at_physical_floor"]


class _ActionGroup(TypedDict):
    kernel_key: str
    stem: str
    category: _KernelCategory
    target_kernel: str
    backend: str
    status: str
    submodule: str
    logical_role: str
    roles: list[str]
    replaces: list[str]
    replaces_op_ids: list[str]
    sources: list[str]
    archetypes: list[str]
    calls: int
    hbm_delta_bytes: float
    launch_delta: int
    feasibility: list[KernelSramProof]
    tier: Slot[str]
    engineering_cost_tier: Slot[str]
    before_ms: float
    after_ms: float
    lstar_ms: float
    before_lstar_ms: float
    gap_ms: float
    gain_ms: float
    before_upt: float
    after_upt: float
    gain_upt: float
    attr_gain_ms: float
    attr_gain_upt: float
    has_split: bool
    before_bound: str
    after_bound: str
    contract: str
    single_lstar_us: float
    single_sim_us: float
    die_summary: str
    core_budget: str
    opt_pillar: str
    math_formula: str
    sram_residency_summary: str
    formula_summary: str
    binding_state: str
    source_row_indices: list[int]
    best_member_rank: tuple[float, float]
    best_member_occ: tuple[str, str]


class _PreliminaryRow(TypedDict):
    row_index: int
    cand_bucket: _ActionBucket
    group_key: str
    b_ns: int
    a_ns: int
    saved_ns: int
    cfg_ns: int
    kern_ns: int
    b_ms: float
    a_ms: float
    saved_ms: float
    b_upt: float
    a_upt: float
    saved_upt: float
    pre_edit_ms: float | None
    cfg_ms: float
    cfg_upt: float
    kern_ms: float
    kern_upt: float
    reason: str


@runtime_checkable
class _AuditIssue(Protocol):
    @property
    def title(self) -> str: ...
    @property
    def current_value(self) -> str: ...
    @property
    def recommended_value(self) -> str: ...
    @property
    def impact_note(self) -> str: ...


@runtime_checkable
class _AuditWithIssues(Protocol):
    @property
    def issues(self) -> Sequence[_AuditIssue] | None: ...


@runtime_checkable
class _AuditRecord(Protocol):
    def to_dict(self) -> Mapping[str, JsonTree]: ...


_ScriptAudit = _AuditWithIssues | _AuditRecord | Mapping[str, JsonTree]


@runtime_checkable
class _StagedReceipt(Protocol):
    @property
    def stages(self) -> Sequence[StageReceipt]: ...


def _legacy_receipt_stages(receipt: Slot[EngineStepReceipt]) -> Sequence[StageReceipt]:
    # A directly supplied legacy receipt carries stages. Slot-backed bundles
    # retain their existing waterfall computed from the aligned rows.
    if isinstance(receipt, _StagedReceipt) and receipt.stages:
        return receipt.stages
    return ()


TUNE_MIN_SAVED_MS = 0.05
TUNE_THRESHOLD_TOL_MS = 1e-12
MAX_DISPLAY_CARDS = 12
MAX_ROADMAP_FW_ITEMS = 6
MAX_ROADMAP_KERNEL_ITEMS = 8
CARD_SLUG_MAX_LEN = 44
CARD_DIGEST_HEX_LEN = 6
SUB_MS_DISPLAY_THRESHOLD = 0.001
#: Unified inclusive materiality threshold (>= 0.050 ms) for new kernels, tuning, and framework promotion.
NEW_KERNEL_MIN_SAVED_MS = TUNE_MIN_SAVED_MS
MIN_FUSION_MEMBERS = 2
MAX_SOURCE_REF_SUMMARY_LEN = 160
MAX_ROLES_IN_CHAIN = 3
STRUCTURAL_EDIT_OPCODES = frozenset({
    "FuseRegion", "CollectiveTransform", "HoistOrDeduplicate", "StreamSchedule", "StreamCoreBudget",
})

#: Canonical 3-stage + residual waterfall stage identifiers shared across Sheet 1 & Sheet 4.
WF_STAGE_CONFIG = "config"
WF_STAGE_FRAMEWORK = "framework"
WF_STAGE_KERNEL = "kernel"
WF_STAGE_RESIDUAL = "residual"
_MIN_RECEIPT_STAGES_FOR_FWK = 3
_RECEIPT_FOUR_STAGES = 4
_FRAMEWORK_REASONS = frozenset({
    "stream_masking_change",
    "shipping_fusion_enablement",
    "subgraph_reassociation",
    "shipping_route_switch",
    "framework_graph_edit",
})

_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class GroupAccounting:
    """Per-aligned-row signed Waterfall accounting and canonical card group assignment."""

    row_index: int
    bucket: _ActionBucket
    card_id: str
    category: str
    before_ms: float
    after_ms: float
    saved_ms: float
    before_upt: float
    after_upt: float
    saved_upt: float
    after_pre_edit_ms: float | None
    config_share_ms: float
    config_share_upt: float
    kernel_share_ms: float
    kernel_share_upt: float
    reason: str = ""


@dataclass(frozen=True, slots=True)
class WaterfallSummary:
    """End-to-end signed Waterfall Ledger reconciling Before Step -> After Step."""

    before_step_ms: float
    after_step_ms: float
    before_upt: float
    after_upt: float
    config_saved_ms: float
    config_saved_upt: float
    new_kernel_saved_ms: float
    new_kernel_saved_upt: float
    tune_kernel_saved_ms: float
    tune_kernel_saved_upt: float
    residual_saved_ms: float
    residual_saved_upt: float
    reconstructed_after_ms: float
    reconciliation_error_ms: float
    reconciliation_error_upt: float
    sheet2_before_total_ms: float
    sheet2_after_total_ms: float
    before_endpoint_error_ms: float
    after_endpoint_error_ms: float
    before_step_ns: int = 0
    after_step_ns: int = 0
    idle_before_ns: int = 0
    idle_after_ns: int = 0
    reconciliation_error_ns: int = 0

    def to_brief_dict(self) -> dict[str, float]:
        return {
            "config_saved_ms": float(self.config_saved_ms), "new_kernel_saved_ms": float(self.new_kernel_saved_ms),
            "tune_kernel_saved_ms": float(self.tune_kernel_saved_ms), "residual_saved_ms": float(self.residual_saved_ms),
            "reconciliation_error_ms": float(self.reconciliation_error_ms),
            "config_saved_us_per_tok_die": float(self.config_saved_upt),
            "new_kernel_saved_us_per_tok_die": float(self.new_kernel_saved_upt),
            "tune_kernel_saved_us_per_tok_die": float(self.tune_kernel_saved_upt),
            "residual_saved_us_per_tok_die": float(self.residual_saved_upt),
            "reconciliation_error_us_per_tok_die": float(self.reconciliation_error_upt),
        }


@dataclass(frozen=True, slots=True)
class ComparisonPlan:
    """Single coherent comparison projection consumed by XLSX, JSON brief, and SDK."""

    aligned_rows: tuple[AlignedComparisonRow, ...]
    group_accounting: tuple[GroupAccounting, ...]
    waterfall: WaterfallSummary
    pending_items: tuple[PendingKernelItem, ...]
    roadmap: tuple[ActionRoadmapRow, ...]
    codesign_note: str
    stage_waterfall: tuple[JsonObject, ...] = ()
    lang: Literal["en", "zh"] = "en"
    counterfactual: ReplayCounterfactual | None = None
    verified_actions: tuple[VerifiedActionReplay, ...] = ()


@dataclass(frozen=True, slots=True)
class ReplayCounterfactual:
    baseline: _OriginReplay
    candidate: _OriginReplay
    saved_ns: int
    saved_ns_by_category: tuple[tuple[str, int], ...]

    def to_dict(self) -> JsonObject:
        return {
            "baseline": self.baseline.to_dict(), "candidate": self.candidate.to_dict(),
            "saved_ns": self.saved_ns, "saved_ns_by_category": dict(self.saved_ns_by_category),
        }


@dataclass(frozen=True, slots=True)
class VerifiedActionReplay:
    action_id: str
    saved_ns: int
    replays: ReplayCounterfactual


class _ClockTimeline(Protocol):
    @property
    def wall_ns(self) -> int: ...


class _OriginReplay(Protocol):
    @property
    def receipt_sha256(self) -> str: ...

    @property
    def physical_plan_sha256(self) -> str: ...

    @property
    def clocks(self) -> _ClockTimeline: ...

    @property
    def kv_cache_dtypes(self) -> tuple[str, ...]: ...

    @property
    def kv_cache_bytes(self) -> int: ...

    @property
    def kv_allocation_sha256(self) -> str: ...

    @property
    def index_cache_dtypes(self) -> tuple[str, ...]: ...

    @property
    def exposed_ns_by_occurrence(self) -> Mapping[str, int]: ...

    @property
    def exposed_ns_by_category(self) -> Mapping[str, int]: ...

    def to_dict(self) -> JsonObject: ...


@runtime_checkable
class _ReplayClocksSource(Protocol):
    @property
    def replay_clocks(self) -> _OriginReplay | None: ...


def _replay_counterfactual(
    before: ExportBundle, after: ExportBundle,
) -> ReplayCounterfactual | None:
    baseline = before.replay_clocks if isinstance(before, _ReplayClocksSource) else None
    candidate = after.replay_clocks if isinstance(after, _ReplayClocksSource) else None
    if baseline is None or candidate is None:
        return None
    if (not baseline.receipt_sha256 or not candidate.receipt_sha256
            or not baseline.physical_plan_sha256 or not candidate.physical_plan_sha256
            or baseline.receipt_sha256 == candidate.receipt_sha256
            or baseline.physical_plan_sha256 == candidate.physical_plan_sha256):
        return None
    if (baseline.receipt_sha256 != before.origin_receipt_sha256
            or candidate.receipt_sha256 != after.origin_receipt_sha256
            or baseline.clocks.wall_ns != before.step_span_ns
            or candidate.clocks.wall_ns != after.step_span_ns):
        raise ModelingError("counterfactual_origin_replay_mismatch")
    baseline_categories = baseline.exposed_ns_by_category
    candidate_categories = candidate.exposed_ns_by_category
    categories = dict.fromkeys(baseline_categories.keys() | candidate_categories.keys(), 0)
    baseline_categories = {**categories, **baseline_categories}
    candidate_categories = {**categories, **candidate_categories}
    savings = tuple(
        (category, baseline_categories[category] - candidate_categories[category]) for category in sorted(categories)
    )
    saved_ns = baseline.clocks.wall_ns - candidate.clocks.wall_ns
    if sum(delta for _, delta in savings) != saved_ns:
        raise ModelingError("counterfactual_exposure_does_not_conserve_wall")
    return ReplayCounterfactual(baseline, candidate, saved_ns, savings)


def format_signed_gain_text(saved_ms: float) -> str:
    """Format a gain without rendering small positive values as ``0.000 ms``."""
    return f"{saved_ms * US_PER_MS:.2f} us" if 0.0 < abs(saved_ms) < SUB_MS_DISPLAY_THRESHOLD else f"{saved_ms:.3f} ms"


def _arch_tag_from_bundle(bundle: ExportBundle) -> str:
    """Read structured architecture family from ExportBundle metadata or canonical HW normalizer."""
    from mindie_agent.sim.catalog.npu_checkpoints import normalize_hw_family

    eff = bundle.effective_config if isinstance(bundle.effective_config, Mapping) else {}
    raw = str(eff.get("arch_family") or "").strip().lower()
    if not raw and isinstance(bundle.hardware_die_summary, Mapping):
        raw = str(bundle.hardware_die_summary.get("arch_family") or "").strip().lower()
    if not raw and bundle.hardware_sku:
        raw = str(normalize_hw_family(bundle.hardware_sku) or "").strip().lower()
    if not raw:
        raise ModelingError(f"missing_structured_arch_family_on_bundle:{bundle.hardware_sku!r}")
    return _SLUG_RE.sub("_", raw).strip("_")


def _short_arch_name(title: str) -> str:
    return re.sub(r"\s*\(×\d+[^)]*\)\s*$", "", title.split("—")[0].strip())


_RUNTIME_FEATURE_SWITCH_KEYS = frozenset({
    "graph_mode", "enable_fused_mc2", "multistream_overlap_shared_expert",
})


def _is_same_deployment_config(before: ExportBundle, after: ExportBundle) -> bool:
    return (
        is_same_public_config(before, after)
        and abs(float(before.n_tok_per_die or 1.0) - float(after.n_tok_per_die or 1.0)) <= MIN_DENOM_EPS
    )


def _is_same_deployment_geometry(before: ExportBundle, after: ExportBundle) -> bool:
    """True when hardware, workload, batch, parallelism, and quantization match."""
    if abs(float(before.n_tok_per_die or 1.0) - float(after.n_tok_per_die or 1.0)) > MIN_DENOM_EPS:
        return False
    bc: JsonObject = normalize_json_object(project_public_scenario_config(before))
    ac: JsonObject = normalize_json_object(project_public_scenario_config(after))
    for key, b_val in bc.items():
        if key in _RUNTIME_FEATURE_SWITCH_KEYS:
            continue
        a_val = ac.get(key)
        if isinstance(b_val, float) or isinstance(a_val, float):
            if not isinstance(b_val, (float, int)) or not isinstance(a_val, (float, int)):
                return False
            if abs(b_val - a_val) > MIN_DENOM_EPS:
                return False
        elif b_val != a_val:
            return False
    return True


def build_parallelism_codesign_note(
    before_bundle: ExportBundle, after_bundle: ExportBundle, *, lang: Literal["en", "zh"] = "en",
) -> str:
    return " | ".join(
        f"{field} · {before} -> {after}"
        for field, before, after in diff_public_scenario_configs(before_bundle, after_bundle, lang=lang)
    )


def _op_exposed_ns(op: OperatorExportRow, repeat_count: int) -> int:
    return op_exposed_int_ns(op, repeat_count)


def _bundle_step_and_idle_ns(bundle: ExportBundle) -> tuple[int, int]:
    step_ns = bundle_step_int_ns(bundle)
    op_sum_ns = sum(_op_exposed_ns(op, op.repeat_count) for op in bundle.operators)
    if step_ns < op_sum_ns:
        step_ns = op_sum_ns
    return step_ns, max(0, step_ns - op_sum_ns)


def _row_op_repeats(ops: Sequence[OperatorExportRow], fallback_rep: int) -> tuple[int, ...]:
    """Match ``xlsx_breakdown``: heterogeneous clusters keep per-op repeats; uniform uses row repeat."""
    raw = tuple(max(1, int(op.repeat_count)) for op in ops)
    if len(set(raw)) > 1:
        return raw
    rep = max(1, int(fallback_rep)) if fallback_rep else (raw[0] if raw else 1)
    return (rep,) * len(ops)


def _row_exposed_metrics_ns(
    row: AlignedComparisonRow, before_ntok: float, after_ntok: float,
    *, before_replay_ns: Mapping[str, int] | None = None, after_replay_ns: Mapping[str, int] | None = None,
) -> tuple[int, int, int, float, float, float, float, float, float]:
    b_reps = _row_op_repeats(row.before_ops, row.effective_before_repeat)
    a_reps = _row_op_repeats(row.after_ops, row.effective_after_repeat)
    b_ns = sum(_action_row_ns(op, rep, before_replay_ns) for op, rep in zip(row.before_ops, b_reps, strict=True))
    a_ns = sum(_action_row_ns(op, rep, after_replay_ns) for op, rep in zip(row.after_ops, a_reps, strict=True))
    saved_ns = b_ns - a_ns
    b_ms = float(b_ns) / float(NS_PER_MS)
    a_ms = float(a_ns) / float(NS_PER_MS)
    saved_ms = float(saved_ns) / float(NS_PER_MS)
    b_upt = float(b_ns) / (NS_PER_US * before_ntok)
    a_upt = float(a_ns) / (NS_PER_US * after_ntok)
    return b_ns, a_ns, saved_ns, b_ms, a_ms, saved_ms, b_upt, a_upt, b_upt - a_upt


def _action_row_ns(op: OperatorExportRow, repeat: int, replay_ns: Mapping[str, int] | None) -> int:
    if replay_ns is None:
        return _op_exposed_ns(op, repeat)
    occurrence = op.occurrence
    if not occurrence.rank.present:
        raise ModelingError(f"counterfactual_occurrence_rank_missing:{occurrence.op_id}")
    key = f"kernel:{occurrence.replica}:{occurrence.stage}:{occurrence.rank.value}:{occurrence.op_id}"
    if key not in replay_ns:
        raise ModelingError(f"counterfactual_occurrence_not_replayed:{occurrence.op_id}")
    return replay_ns[key]


def _extract_clean_equations(raw_eqs: Sequence[str]) -> list[str]:
    if not isinstance(raw_eqs, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw_eqs:
        if not isinstance(item, str):
            continue
        cleaned = sanitize_public_text(item)
        if cleaned:
            out.append(cleaned)
    return out


def _safe_nonneg_int(sample: Slot[int]) -> int:
    val = sample.value if sample.present else None
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else 0


def _safe_nonneg_float(val: int | float | None) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isfinite(fval) and fval > 0.0:
            return fval
    return 0.0


def _format_formula_eval_receipt(receipt: Slot[FormulaEvaluationReceipt]) -> str:
    if not receipt.present:
        return ""
    formula = receipt.value
    eqs = _extract_clean_equations(formula.composed_equations)
    ub_p = _safe_nonneg_int(formula.ub_peak_bytes)
    ub_b = _safe_nonneg_int(formula.ub_budget_bytes)
    sram_ok = formula.sram_verified.value_or(False)
    proj_us = _safe_nonneg_float(formula.projected_us.value if formula.projected_us.status == "present" else None)
    pipe_cand = sanitize_public_text(formula.dominant_pipe)
    pipe = pipe_cand if pipe_cand.lower() in PUBLIC_PIPE_NAMES else ""
    parts = [p for p in (
        ("Formula: " + " ; ".join(eqs)) if eqs else "",
        f"UB={ub_p / KIB_BYTES:.1f}/{ub_b / KIB_BYTES:.1f}KiB ({'PASS' if sram_ok else 'FAIL'})" if ub_b > 0 else "",
        (f"Projected={proj_us:.2f}us" + (f", pipe={pipe}" if pipe else "")) if proj_us > 0.0 else "",
    ) if p]
    return " | ".join(parts)


def _after_pre_edit_exposed_ms(row: AlignedComparisonRow) -> float | None:
    if not row.after_ops:
        return None
    a_reps = _row_op_repeats(row.after_ops, row.effective_after_repeat)
    vals: list[float] = []
    for a_op, a_rep in zip(row.after_ops, a_reps, strict=True):
        formula = a_op.formula_eval
        if not formula.present or formula.value.after_pre_edit_exposed_us.status != "present":
            return None
        vals.append(formula.value.after_pre_edit_exposed_us.value * a_rep / US_PER_MS)
    return sum(vals)


def _canonical_abi_key(category_tag: str, a_op: OperatorExportRow, arch_tag: str) -> tuple[str, str]:
    kernel_name = a_op.ascend_kernel or a_op.implementation or a_op.canonical_op_key or a_op.op_id
    base_norm = _SLUG_RE.sub("_", kernel_name.lower()).strip("_") or "kernel"
    return f"{category_tag}::{arch_tag}::{base_norm}", base_norm[:CARD_SLUG_MAX_LEN].rstrip("_") or "kernel_card"


def _assign_deterministic_card_ids(groups: Sequence[_ActionGroup]) -> dict[str, str]:
    stem_counts: dict[str, int] = {}
    for entry in groups:
        stem_counts[str(entry["stem"])] = stem_counts.get(str(entry["stem"]), 0) + 1
    result: dict[str, str] = {}
    for entry in groups:
        key, stem = str(entry["kernel_key"]), str(entry["stem"])
        if stem_counts[stem] <= 1:
            result[key] = stem
        else:
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:CARD_DIGEST_HEX_LEN]
            result[key] = f"{stem[:max(1, CARD_SLUG_MAX_LEN - CARD_DIGEST_HEX_LEN - 1)].rstrip('_')}_{digest}"
    return result


def _applied_fuse_outputs(after_bundle: ExportBundle) -> set[str]:
    out: set[str] = set()
    receipts: Sequence[JsonValue] = after_bundle.applied_edit_receipts
    for rec in receipts:
        if not isinstance(rec, Mapping):
            continue
        if str(rec.get("opcode") or "").strip() != "FuseRegion":
            continue
        if str(rec.get("status", "applied")).lower() != "applied":
            continue
        if rec.get("verified") is not True:
            continue
        out.update(item for item in _receipt_occurrences(rec.get("output_occurrences") or ()) if isinstance(item, str))
    return out


def _is_verified_new_fusion(
    row: AlignedComparisonRow,
    *,
    fuse_outputs: set[str],
    rewrite_verified: bool = False,
) -> bool:
    """Require a verified FuseRegion output from the replayed candidate."""
    if len(row.after_ops) != 1:
        return False
    a_op = row.after_ops[0]
    if not a_op.needs_new_kernel and a_op.is_shipping_abi:
        return False
    return rewrite_verified and a_op.op_id in fuse_outputs


def _is_masking_only_change(row: AlignedComparisonRow) -> bool:
    if len(row.before_ops) != 1 or len(row.after_ops) != 1:
        return False
    b_op, a_op = row.before_ops[0], row.after_ops[0]
    if b_op.is_overlapped == a_op.is_overlapped and abs(b_op.exposed_dur_us - a_op.exposed_dur_us) <= OVERLAP_EXPOSED_EPS_US:
        return False
    return abs(b_op.dur_us - a_op.dur_us) <= OVERLAP_EXPOSED_EPS_US and (
        a_op.is_overlapped or b_op.is_overlapped or a_op.exposed_dur_us < a_op.dur_us - OVERLAP_EXPOSED_EPS_US
    )


def _has_tuning_evidence(
    b_op: OperatorExportRow,
    a_op: OperatorExportRow,
    *,
    same_config: bool,
    same_geometry: bool = False,
) -> bool:
    same_kernel_speedup = (
        (same_config or (
            same_geometry
            and b_op.shape == a_op.shape
            and b_op.dtype == a_op.dtype
            and b_op.ascend_kernel == a_op.ascend_kernel
        ))
        and (b_op.dur_us - a_op.dur_us) > OVERLAP_EXPOSED_EPS_US
    )
    return (
        a_op.formula_eval.present or a_op.measured_sum_us.status == "present"
        or a_op.binding_state in {BINDING_STATE_UNBOUND_FORMULA, BINDING_STATE_MEASURED}
        or a_op.opt_pillar in {"pillar2_roofline", "pillar2_tiler_extension", "pillar1_fusion"}
        or same_kernel_speedup
    )


def _prelim_classify_row(
    row: AlignedComparisonRow, *, is_comparison: bool, same_config: bool, same_geometry: bool = False,
    saved_ms: float, saved_upt: float, after_pre_edit_ms: float | None, fuse_outputs: set[str],
    rewrite_verified: bool = False,
) -> tuple[_ActionBucket, OperatorExportRow | None, str]:
    if _is_verified_new_fusion(
        row, fuse_outputs=fuse_outputs, rewrite_verified=rewrite_verified,
    ):
        return "new", row.after_ops[0], "verified_new_fusion"
    if not is_comparison:
        if len(row.after_ops) == 1:
            a_op = row.after_ops[0]
            gap_ms = 0.0 if a_op.is_overlapped else max(0.0, (a_op.exposed_dur_us - a_op.l_star_lean_us) * row.effective_after_repeat / US_PER_MS)
            if gap_ms >= TUNE_MIN_SAVED_MS - TUNE_THRESHOLD_TOL_MS and not a_op.needs_new_kernel and a_op.is_shipping_abi:
                return "tune", a_op, "standalone_lstar_gap"
        return "residual", (row.after_ops[0] if row.after_ops else None), "at_floor_or_below_threshold"

    if not row.after_ops or not row.before_ops:
        return "config", None, "eliminated_or_added_op"
    if len(row.before_ops) >= MIN_FUSION_MEMBERS and len(row.after_ops) == 1:
        return ("residual", row.after_ops[0], "zero_gain_unreceipted_fusion") if row.after_ops[0].needs_new_kernel else ("config", row.after_ops[0], "shipping_fusion_enablement")
    if len(row.before_ops) != 1 or len(row.after_ops) != 1:
        has_stage3_rewrite = rewrite_verified and any(
            a.op_id.startswith("rewrite:") or a.op_id in fuse_outputs
            for a in row.after_ops
        )
        if has_stage3_rewrite:
            return "residual", None, "stage3_multi_fusion_group"
        return "config", None, "subgraph_reassociation"
    b_op, a_op = row.before_ops[0], row.after_ops[0]
    if _is_masking_only_change(row):
        return "config", a_op, "stream_masking_change"
    if a_op.is_overlapped and b_op.is_overlapped:
        return "residual", a_op, "fully_masked_both_sides"
    if abs(saved_ms) <= CONSERVATION_EPS_MS and abs(saved_upt) <= CONSERVATION_EPS_MS:
        return "residual", a_op, "zero_delta"
    if a_op.is_shipping_abi and not a_op.needs_new_kernel and _has_tuning_evidence(
        b_op, a_op, same_config=same_config, same_geometry=same_geometry,
    ):
        if not same_config and after_pre_edit_ms is None and saved_ms <= 0.0:
            return "config", a_op, "batch_or_parallel_delta"
        return "tune", a_op, "shipping_kernel_tuning_candidate"
    if not same_config:
        return "config", a_op, "config_or_batch_scaling"
    if b_op.ascend_kernel != a_op.ascend_kernel and a_op.is_shipping_abi:
        return "config", a_op, "shipping_route_switch"
    return "residual", a_op, "at_floor_or_unattributed"


def _add_row_to_group(
    groups: dict[str, _ActionGroup], *, key: str, stem: str, category: _KernelCategory,
    row: AlignedComparisonRow, row_idx: int, a_op: OperatorExportRow, after_bundle: ExportBundle,
    b_ms: float, a_ms: float, saved_ms: float, b_upt: float, a_upt: float, saved_upt: float,
    kernel_share_ms: float, kernel_share_upt: float, has_split: bool, is_comparison: bool,
) -> None:
    a_reps = _row_op_repeats(row.after_ops, row.effective_after_repeat)
    b_reps = _row_op_repeats(row.before_ops, row.effective_before_repeat)
    rep = row.effective_after_repeat or row.effective_before_repeat or max(1, int(row.repeat_count))
    lstar_ms = sum(
        0.0 if a.is_overlapped else (a.l_star_lean_us * r / US_PER_MS)
        for a, r in zip(row.after_ops, a_reps, strict=True)
    )
    b_lstar_ms = sum(
        0.0 if b.is_overlapped else (b.l_star_lean_us * r / US_PER_MS)
        for b, r in zip(row.before_ops, b_reps, strict=True)
    )
    gap_ms = max(0.0, a_ms - lstar_ms)
    gain_ms = saved_ms if is_comparison else gap_ms
    gain_upt = saved_upt if is_comparison else (gap_ms * US_PER_MS / max(float(after_bundle.n_tok_per_die or 1.0), MIN_DENOM_EPS))
    formula = a_op.formula_eval
    fe = formula.value if formula.present else None
    math_formula = " ; ".join(_extract_clean_equations(fe.composed_equations)) if fe is not None else ""
    sram_sum = _format_formula_eval_receipt(a_op.formula_eval)
    occ_tie = (row.archetype_id, a_op.op_id)
    bef_bounds = " / ".join({bound: None for b in row.before_ops if (bound := b.bound_display or b.dominant_bound)}) or (a_op.bound_display or a_op.dominant_bound)

    entry = groups.get(key)
    if entry is None:
        raw_target = a_op.ascend_kernel or a_op.implementation
        entry = {
            "kernel_key": key, "stem": stem, "category": category,
            "target_kernel": sanitize_public_text(raw_target),
            "backend": sanitize_public_text(a_op.kernel_backend),
            "status": sanitize_public_text(a_op.kernel_status),
            "submodule": sanitize_public_text(a_op.submodule),
            "logical_role": sanitize_public_text(a_op.logical_role or a_op.op_id),
            "roles": [], "replaces": [], "replaces_op_ids": [], "sources": [], "archetypes": [], "calls": 0,
            "hbm_delta_bytes": 0.0, "launch_delta": 0, "feasibility": [],
            "tier": EMPTY_SLOT, "engineering_cost_tier": EMPTY_SLOT,
            "before_ms": 0.0, "after_ms": 0.0, "lstar_ms": 0.0, "before_lstar_ms": 0.0, "gap_ms": 0.0,
            "gain_ms": 0.0, "before_upt": 0.0, "after_upt": 0.0, "gain_upt": 0.0,
            "attr_gain_ms": 0.0, "attr_gain_upt": 0.0, "has_split": False,
            "before_bound": sanitize_public_text(bef_bounds),
            "after_bound": sanitize_public_text(a_op.bound_display or a_op.dominant_bound),
            "contract": sanitize_public_text(a_op.tensor_contract),
            "single_lstar_us": a_op.l_star_lean_us, "single_sim_us": a_op.dur_us,
            "die_summary": sanitize_public_text(after_bundle.hardware_die_summary),
            "core_budget": sanitize_public_text(a_op.stream_core_budget),
            "opt_pillar": a_op.opt_pillar or ("pillar1_fusion" if category == "new_fused_kernel" else "pillar2_roofline"),
            "math_formula": math_formula, "sram_residency_summary": sram_sum,
            "formula_summary": sram_sum, "binding_state": a_op.binding_state,
            "source_row_indices": [], "best_member_rank": (gain_ms, gain_upt), "best_member_occ": occ_tie,
        }
        groups[key] = entry

    if (gain_ms, gain_upt) > entry["best_member_rank"] or ((gain_ms, gain_upt) == entry["best_member_rank"] and occ_tie < entry["best_member_occ"]):
        entry.update({
            "best_member_rank": (gain_ms, gain_upt), "best_member_occ": occ_tie,
            "submodule": sanitize_public_text(a_op.submodule),
            "logical_role": sanitize_public_text(a_op.logical_role or a_op.op_id),
            "before_bound": sanitize_public_text(bef_bounds),
            "after_bound": sanitize_public_text(a_op.bound_display or a_op.dominant_bound),
            "contract": sanitize_public_text(a_op.tensor_contract),
            "single_lstar_us": a_op.l_star_lean_us, "single_sim_us": a_op.dur_us,
        })
        if a_op.stream_core_budget:
            entry["core_budget"] = sanitize_public_text(a_op.stream_core_budget)

    entry["source_row_indices"].append(int(row_idx))
    entry["replaces_op_ids"].extend(op.op_id for op in row.before_ops)
    if is_comparison:
        entry["hbm_delta_bytes"] += (
            sum(op.hbm_total_bytes * calls for op, calls in zip(row.before_ops, b_reps, strict=True))
            - sum(op.hbm_total_bytes * calls for op, calls in zip(row.after_ops, a_reps, strict=True))
        )
        entry["launch_delta"] += sum(b_reps) - sum(a_reps)
    if fe is not None:
        if fe.sram_verified.present:
            proof = KernelSramProof(fe.sram_verified.value, *(
                _safe_nonneg_int(sample)
                for sample in (fe.ub_peak_bytes, fe.ub_budget_bytes, fe.l1_peak_bytes,
                               fe.l1_budget_bytes, fe.l0_peak_bytes, fe.l0_budget_bytes)
            ))
            if proof not in entry["feasibility"]:
                entry["feasibility"].append(proof)
        if fe.tier.present:
            entry["tier"] = fe.tier
        if fe.engineering_cost_tier.present:
            entry["engineering_cost_tier"] = fe.engineering_cost_tier
    if a_op.binding_state == BINDING_STATE_UNBOUND_FORMULA:
        entry["binding_state"] = BINDING_STATE_UNBOUND_FORMULA
    for b_op in row.before_ops:
        entry["replaces"].append(sanitize_public_text(b_op.ascend_kernel))
        if b_op.source_ref:
            clean_ref = sanitize_source_ref(b_op.source_ref)
            if clean_ref:
                entry["sources"].append(clean_ref)
    if a_op.source_ref:
        clean_ref = sanitize_source_ref(a_op.source_ref)
        if clean_ref:
            entry["sources"].append(clean_ref)
    role_lbl = sanitize_public_text(a_op.logical_role or a_op.op_id)
    if role_lbl and role_lbl not in entry["roles"]:
        entry["roles"].append(role_lbl)
    entry["archetypes"].append(f"{_short_arch_name(row.archetype_title)} (×{rep})")
    entry["calls"] += rep
    entry["before_ms"] += b_ms
    entry["after_ms"] += a_ms
    entry["lstar_ms"] += lstar_ms
    entry["before_lstar_ms"] += b_lstar_ms
    entry["gap_ms"] += gap_ms
    entry["gain_ms"] += gain_ms
    entry["before_upt"] += b_upt
    entry["after_upt"] += a_upt
    entry["gain_upt"] += gain_upt
    entry["attr_gain_ms"] += kernel_share_ms
    entry["attr_gain_upt"] += kernel_share_upt
    if has_split:
        entry["has_split"] = True
    if fe is not None and not entry["formula_summary"]:
        entry["formula_summary"] = _format_formula_eval_receipt(a_op.formula_eval)
        if not entry["sram_residency_summary"]:
            entry["sram_residency_summary"] = entry["formula_summary"]


def _materialize_card(
    prio: int, entry: _ActionGroup, card_id: str, fw_by_card: Mapping[str, str],
    *, is_comparison: bool, lang: Literal["en", "zh"],
) -> PendingKernelItem:
    zh = lang == "zh"
    is_new = entry["category"] == "new_fused_kernel"
    replaces_txt = " + ".join({item: None for item in entry["replaces"]}) if is_new else f"{entry['submodule']} -> {', '.join(sorted(entry['roles'])[:MAX_ROLES_IN_CHAIN])}"
    sources_txt = "; ".join({s: None for s in entry["sources"] if s})[:MAX_SOURCE_REF_SUMMARY_LEN]
    arch_txt = "; ".join({item: None for item in sorted(entry["archetypes"])})
    bef_ms, aft_ms, ls_ms = float(entry["before_ms"]), float(entry["after_ms"]), float(entry["lstar_ms"])
    b_ls = float(entry["before_lstar_ms"]) or ls_ms
    bef_att = min(100.0, 100.0 * b_ls / bef_ms) if bef_ms > 0.0 and b_ls > 0.0 else 0.0
    aft_att = min(100.0, 100.0 * ls_ms / aft_ms) if aft_ms > 0.0 and ls_ms > 0.0 else (100.0 if aft_ms <= 0.0 else 0.0)
    gain_ms, gain_upt = float(entry["gain_ms"]), float(entry["gain_upt"])
    is_prereq = bool(is_new and gain_ms <= CONSERVATION_EPS_MS)

    before = "优化前" if zh else "Before"
    after = ("优化后" if zh else "After") if is_comparison else "L*"
    exposed = "暴露耗时" if zh else "Exposed"
    bound = "瓶颈" if zh else "Bound"
    cores = "核数" if zh else "Cores"
    target_ms = aft_ms if is_comparison else ls_ms
    change = f"{before} {bef_ms:.3f} ms -> {after} {target_ms:.3f} ms"
    budget_part = f"{cores}={entry['core_budget']}" if entry.get("core_budget") else ""
    attainment = f"L*/{before}={bef_att:.1f}%"
    if is_comparison:
        attainment += f" -> L*/{after}={aft_att:.1f}%"
    microarch = " | ".join(filter(None, (
        f"{bound} · {entry['before_bound']} -> {entry['after_bound']}" if is_comparison else str(entry["before_bound"]),
        attainment, f"{entry['single_sim_us']:.2f} us / L*={entry['single_lstar_us']:.2f} us",
        entry["die_summary"], budget_part,
    )))
    kernel_receipt = " | ".join(filter(None, (
        str(entry.get("sram_residency_summary") or entry.get("formula_summary") or ""),
        f"{exposed} · {change} (Δ={format_signed_gain_text(gain_ms)}, L*={ls_ms:.3f} ms)", budget_part,
    )))
    status_txt = kernel_status_label(str(entry["status"] or ""), lang)
    if is_prereq:
        flat = abs(gain_ms) <= CONSERVATION_EPS_MS
        state = ("持平" if flat else "回退") if zh else ("flat" if flat else "regressive")
        status_txt = f"{status_txt} [{'实现前置条件' if zh else 'Implementation Preconditions'} · {state}]".strip()
    fw_receipt = fw_by_card.get(card_id) or ""
    if not fw_receipt and is_new:
        n_mem = len({item: None for item in entry["replaces"]})
        fw_receipt = f"FuseRegion ({n_mem} → {entry['target_kernel']})"
    amortized = "摊薄" if zh else "amortized"
    accept_receipt = (f"{change} | Δ={format_signed_gain_text(gain_ms)} | "
                      f"Δ{amortized}={gain_upt:.2f} us/(tok·die) | {attainment}")
    return PendingKernelItem(
        priority=prio, kernel_key=str(entry["kernel_key"]), target_kernel=f"{entry['target_kernel']} [{entry['backend']}]",
        suggested_backend=str(entry["backend"]), status=status_txt, replaces_chain=replaces_txt,
        source_refs=sources_txt, archetype_summary=arch_txt, total_calls_per_step=int(entry["calls"]),
        expected_gain_ms=gain_ms, tensor_contract=str(entry["contract"]), microarch_target=microarch,
        default_design_slot=kernel_receipt, default_acceptance_slot=accept_receipt, category=entry["category"],
        logical_role=", ".join(sorted(entry["roles"])[:2]) or str(entry["logical_role"]), submodule=str(entry["submodule"]),
        before_bound=str(entry["before_bound"]), after_bound=str(entry["after_bound"]),
        before_model_ms=bef_ms, after_model_ms=aft_ms, lstar_model_ms=ls_ms, gap_vs_lstar_ms=float(entry["gap_ms"]),
        card_id=card_id, config_howto="", kernel_action=kernel_receipt, framework_action=fw_receipt,
        before_attainment_pct=round(bef_att, 1), target_attainment_pct=round(aft_att, 1),
        opt_pillar=str(entry["opt_pillar"]), before_us_per_tok_die=float(entry["before_upt"]),
        after_us_per_tok_die=float(entry["after_upt"]), saved_us_per_tok_die=gain_upt,
        math_formula=str(entry["math_formula"] or ""),
        sram_residency_summary=str(entry["sram_residency_summary"] or ""),
        binding_state=str(entry.get("binding_state") or ""),
        source_row_indices=tuple(sorted(int(i) for i in entry.get("source_row_indices", ()))),
        core_budget=str(entry.get("core_budget") or ""),
        attributable_gain_ms=Slot.of(float(entry["attr_gain_ms"])) if entry.get("has_split") else EMPTY_SLOT,
        attributable_gain_us_per_tok_die=Slot.of(float(entry["attr_gain_upt"])) if entry.get("has_split") else EMPTY_SLOT,
        is_prerequisite=is_prereq, formula_summary=str(entry.get("formula_summary") or ""),
        tier=entry["tier"],
        engineering_cost_tier=entry["engineering_cost_tier"],
        replaces_op_ids=tuple({item: None for item in entry["replaces_op_ids"]}),
        eliminated_hbm_bytes=Slot.of(max(0, round(entry["hbm_delta_bytes"]))) if is_comparison else EMPTY_SLOT,
        saved_kernel_launches=Slot.of(max(0, entry["launch_delta"])) if is_comparison else EMPTY_SLOT,
        feasibility=tuple(entry["feasibility"]),
    )


def _passes_materiality_gate(
    saved_ms: float, saved_upt: float, *, min_saved_ms: float = NEW_KERNEL_MIN_SAVED_MS,
) -> bool:
    """Enforce the inclusive ``>= 0.050 ms`` and ``> 0 us/(tok*die)`` materiality gate."""
    return (
        float(saved_ms) >= float(min_saved_ms) - TUNE_THRESHOLD_TOL_MS
        and float(saved_upt) > 0.0
    )


def _build_framework_track_rows(
    aligned_rows: Sequence[AlignedComparisonRow], accounting: Sequence[GroupAccounting],
    after_bundle: ExportBundle, pending_items: Sequence[PendingKernelItem],
    *, lang: Literal["en", "zh"],
) -> tuple[list[ActionRoadmapRow], dict[str, str]]:
    fw_rows: list[ActionRoadmapRow] = []
    fw_by_card: dict[str, str] = {}
    card_by_row = {idx: item for item in pending_items for idx in item.source_row_indices}
    seen_regions: set[tuple[str, tuple[int, ...]]] = set()
    amortized = "摊薄" if lang == "zh" else "amortized"

    for rec in after_bundle.applied_edit_receipts or ():
        if not isinstance(rec, Mapping) or str(rec.get("status", "applied")).lower() != "applied":
            continue
        opcode = str(rec.get("opcode") or "").strip()
        if opcode not in STRUCTURAL_EDIT_OPCODES:
            continue
        edit_id = sanitize_public_text(rec.get("edit_id") or opcode) or opcode
        in_ops = {str(x) for x in _receipt_occurrences(rec.get("input_occurrences") or rec.get("affected_ops") or ()) if x}
        out_ops = {str(x) for x in _receipt_occurrences(rec.get("output_occurrences") or ()) if x}
        matched = [
            i for i, row in enumerate(aligned_rows)
            if (in_ops and ({op.op_id for op in row.before_ops} & in_ops)) or (out_ops and ({op.op_id for op in row.after_ops} & out_ops))
        ]
        if not matched:
            continue
        if opcode in {"FuseRegion", "CollectiveTransform"} and len(matched) == 1:
            only_row = aligned_rows[matched[0]]
            if len(only_row.before_ops) == 1 and len(only_row.after_ops) == 1:
                continue
        if opcode == "FuseRegion":
            if not any(len(aligned_rows[i].before_ops) >= MIN_FUSION_MEMBERS and len(aligned_rows[i].after_ops) == 1 for i in matched):
                continue
            if all(accounting[i].bucket == "residual" for i in matched):
                continue
        rkey = (opcode, tuple(sorted(matched)))
        if rkey in seen_regions:
            continue
        seen_regions.add(rkey)
        saved_ms, saved_upt = sum(accounting[i].saved_ms for i in matched), sum(accounting[i].saved_upt for i in matched)
        if not _passes_materiality_gate(saved_ms, saved_upt):
            continue
        b_names = [sanitize_public_text(op.ascend_kernel) for i in matched for op in aligned_rows[i].before_ops]
        a_names = [sanitize_public_text(op.ascend_kernel) for i in matched for op in aligned_rows[i].after_ops]
        chain = f"{' + '.join({item: None for item in b_names})} -> {' + '.join({item: None for item in a_names}) or 'eliminated'}"
        linked = [card_by_row[i] for i in matched if i in card_by_row]
        detail = f"[{opcode}] {chain} (Δ={format_signed_gain_text(saved_ms)}, Δ{amortized}={saved_upt:.2f} us/(tok·die))"
        for card in linked:
            fw_by_card.setdefault(card.card_id, detail)
        fw_rows.append(ActionRoadmapRow(
            track=TRACK_FRAMEWORK, track_label=THREE_TRACK_LABELS[TRACK_FRAMEWORK],
            title=f"{opcode}: {' + '.join({item: None for item in a_names}) or edit_id}", expected_gain_ms=EMPTY_SLOT if saved_ms is None else Slot.of(saved_ms),
            action_detail=detail, cross_ref=f"Sheet 4 Card #{linked[0].priority} ({linked[0].card_id})" if linked else f"Edit {edit_id}",
        ))

    if not fw_rows:
        for item in pending_items:
            if item.category == "new_fused_kernel" and _passes_materiality_gate(item.expected_gain_ms, item.saved_us_per_tok_die):
                detail = f"[FuseRegion] {item.replaces_chain} -> {item.target_kernel} (Δ={format_signed_gain_text(item.expected_gain_ms)})"
                fw_by_card.setdefault(item.card_id, detail)
                fw_rows.append(ActionRoadmapRow(
                    track=TRACK_FRAMEWORK, track_label=THREE_TRACK_LABELS[TRACK_FRAMEWORK],
                    title=f"FuseRegion: {item.target_kernel.split('[', 1)[0].strip()} ({item.submodule})",
                    expected_gain_ms=EMPTY_SLOT if item.expected_gain_ms is None else Slot.of(item.expected_gain_ms), action_detail=detail,
                    cross_ref=f"Sheet 4 Card #{item.priority} ({item.card_id})",
                ))
    def framework_rank(row: ActionRoadmapRow) -> tuple[float, str]:
        return -row.expected_gain_ms.value, row.title

    fw_rows.sort(key=framework_rank)
    return fw_rows[:MAX_ROADMAP_FW_ITEMS], fw_by_card


def _extract_audit_issues(script_audit: _ScriptAudit | None) -> list[tuple[str, str, str, str]]:
    if script_audit is None:
        return []
    if isinstance(script_audit, _AuditWithIssues):
        return [
            (
                sanitize_public_text(i.title),
                sanitize_public_text(i.current_value),
                sanitize_public_text(i.recommended_value),
                sanitize_public_text(i.impact_note),
            )
            for i in (script_audit.issues or ())
        ]
    audit = script_audit.to_dict() if isinstance(script_audit, _AuditRecord) else script_audit
    return [
        (
            sanitize_public_text(r.get("title") or ""),
            sanitize_public_text(r.get("current") or ""),
            sanitize_public_text(r.get("recommended") or ""),
            sanitize_public_text(r.get("impact") or ""),
        )
        for r in _receipt_occurrences(normalize_json_object(audit).get("issues_found", ())) if isinstance(r, Mapping)
    ]


def _build_track_a_rows(
    before_bundle: ExportBundle, after_bundle: ExportBundle, *, is_comparison: bool,
    script_audit: _ScriptAudit | None, lang: Literal["en", "zh"] = "en",
) -> list[ActionRoadmapRow]:
    if script_audit is not None:
        return [
            ActionRoadmapRow(
                track=TRACK_CONFIG_ENV, track_label=THREE_TRACK_LABELS[TRACK_CONFIG_ENV],
                title=title, expected_gain_ms=EMPTY_SLOT, action_detail=f"{cur_val} -> {rec_val} | {impact}",
                cross_ref="Script Audit / optimized_serve.sh", before_value=cur_val, after_value=rec_val,
            )
            for title, cur_val, rec_val, impact in _extract_audit_issues(script_audit)
        ]
    if is_comparison:
        return [
            ActionRoadmapRow(
                track=TRACK_CONFIG_ENV, track_label=THREE_TRACK_LABELS[TRACK_CONFIG_ENV],
                title=field_lbl, expected_gain_ms=EMPTY_SLOT, action_detail=f"{bv} -> {av}",
                cross_ref="Sheet 1 Block 1", before_value=bv, after_value=av,
            )
            for field_lbl, bv, av in diff_public_scenario_configs(before_bundle, after_bundle, lang=lang)
        ]
    return []


def _qualify_action_groups(
    groups: Mapping[str, _ActionGroup],
    *,
    is_comparison: bool,
    check_gap_when_single: bool,
    min_saved_ms: float = TUNE_MIN_SAVED_MS,
) -> tuple[list[_ActionGroup], set[str]]:
    qualified: list[_ActionGroup] = []
    qualified_keys: set[str] = set()
    threshold = float(min_saved_ms) - TUNE_THRESHOLD_TOL_MS
    for key, entry in groups.items():
        if is_comparison:
            net_ok = float(entry["gain_ms"]) >= threshold and float(entry["gain_upt"]) > 0.0
            split_ok = (not entry["has_split"]) or (
                float(entry["attr_gain_ms"]) >= threshold
                and float(entry["attr_gain_upt"]) > 0.0
            )
            if net_ok and split_ok:
                qualified.append(entry)
                qualified_keys.add(key)
        elif (not check_gap_when_single) or float(entry["gap_ms"]) >= threshold:
            qualified.append(entry)
            qualified_keys.add(key)
    return qualified, qualified_keys


def _committed_receipt_spans(stages: Sequence[StageReceipt]) -> tuple[int, ...]:
    if not stages:
        return ()
    out: list[int] = []
    prev_ns: int | None = None
    for idx, st in enumerate(stages):
        raw_ns = int(st.span_ns)
        eff_ns = raw_ns if (idx == 0 or st.status == "committed" or prev_ns is None) else prev_ns
        out.append(eff_ns)
        prev_ns = eff_ns
    return tuple(out)


def _receipt_zero_framework_transition(
    before_bundle: ExportBundle,
    after_bundle: ExportBundle,
) -> bool:
    """True when ``after_bundle.engine_step_receipt`` starts at ``before_bundle`` with 0 ns Stage 2 gain."""
    spans = _committed_receipt_spans(_legacy_receipt_stages(after_bundle.engine_step_receipt))
    if len(spans) < _MIN_RECEIPT_STAGES_FOR_FWK:
        return False
    b_step_ns, _ = _bundle_step_and_idle_ns(before_bundle)
    return b_step_ns == spans[0] and spans[1] == spans[2]


def classify_waterfall_stage(
    acc: GroupAccounting,
    before_bundle: ExportBundle,
    after_bundle: ExportBundle,
) -> tuple[str, str | None]:
    """Classify one ``GroupAccounting`` row into canonical waterfall stage(s) via public config."""
    same_cfg = is_same_public_config(before_bundle, after_bundle)
    zero_fwk_receipt = _receipt_zero_framework_transition(before_bundle, after_bundle)
    if acc.bucket == "config":
        if same_cfg or acc.reason in _FRAMEWORK_REASONS:
            return (WF_STAGE_RESIDUAL, None) if zero_fwk_receipt else (WF_STAGE_FRAMEWORK, None)
        return WF_STAGE_CONFIG, None
    has_cfg_split = (
        not same_cfg
        and acc.after_pre_edit_ms is not None
        and abs(float(acc.config_share_ms)) > CONSERVATION_EPS_MS
    )
    if acc.bucket in {"new", "tune"}:
        return (WF_STAGE_CONFIG, WF_STAGE_KERNEL) if has_cfg_split else (WF_STAGE_KERNEL, None)
    if has_cfg_split:
        return WF_STAGE_CONFIG, WF_STAGE_RESIDUAL
    return WF_STAGE_RESIDUAL, None


def _classified_stage_ns(
    accounting: Sequence[GroupAccounting],
    waterfall: WaterfallSummary,
    before_bundle: ExportBundle,
    after: ExportBundle,
) -> tuple[int, int]:
    """Compute exact int-ns Sheet 4 ``[1] Config`` and ``[2] Framework`` deltas."""
    cfg_ns = 0
    fwk_ns = 0
    for acc in accounting:
        st_primary, st_secondary = classify_waterfall_stage(acc, before_bundle, after)
        if st_secondary is not None and acc.after_pre_edit_ms is not None:
            pre_ns = int(round(float(acc.config_share_ms) * float(NS_PER_MS)))
            if st_primary == WF_STAGE_CONFIG:
                cfg_ns += pre_ns
            elif st_primary == WF_STAGE_FRAMEWORK:
                fwk_ns += pre_ns
        else:
            saved_ns = int(round(float(acc.saved_ms) * float(NS_PER_MS)))
            if st_primary == WF_STAGE_CONFIG:
                cfg_ns += saved_ns
            elif st_primary == WF_STAGE_FRAMEWORK:
                fwk_ns += saved_ns
    same_pub_cfg = is_same_public_config(before_bundle, after)
    if not same_pub_cfg and (waterfall.idle_before_ns > 0 or waterfall.idle_after_ns > 0):
        cfg_ns += int(waterfall.idle_before_ns) - int(waterfall.idle_after_ns)
    return cfg_ns, fwk_ns


def _project_canonical_stage_waterfall(
    before_bundle: ExportBundle,
    after: ExportBundle,
    *,
    b_step_ns: int,
    a_step_ns: int,
    same_config: bool,
    accounting: Sequence[GroupAccounting] = (),
    waterfall: WaterfallSummary | None = None,
) -> tuple[JsonObject, ...]:
    """Project exact int-ns 4-stage waterfall aligned identically with Sheet 4 ``D3:D9``."""
    cfg_ns, fwk_ns = (
        _classified_stage_ns(accounting, waterfall, before_bundle, after)
        if waterfall is not None
        else (0, 0)
    )
    s1_ns = b_step_ns - cfg_ns
    s2_ns = s1_ns - fwk_ns
    stages = _legacy_receipt_stages(after.engine_step_receipt)
    if stages:
        committed = _committed_receipt_spans(stages)
        if len(committed) >= _RECEIPT_FOUR_STAGES and b_step_ns == committed[0]:
            spans_by_idx = (b_step_ns, committed[1], committed[2], a_step_ns)
        else:
            spans_by_idx = (b_step_ns, s1_ns, s2_ns, a_step_ns)
        out: list[JsonObject] = []
        prev_ns = b_step_ns
        for idx, st in enumerate(stages):
            st_ns = spans_by_idx[idx] if idx < len(spans_by_idx) else a_step_ns
            delta_ns = 0 if idx == 0 else int(prev_ns - st_ns)
            prev_ns = st_ns
            out.append({
                "stage_id": st.stage_id,
                "stack_track": st.stack_track,
                "status": st.status,
                "span_ns": st_ns,
                "delta_ns": delta_ns,
                "span_ms": float(st_ns) / float(NS_PER_MS),
                "delta_ms": float(delta_ns) / float(NS_PER_MS),
                "l_star_ns": int(st.l_star_ns),
                "l_star_valid": bool(st.l_star_valid),
                "idle_or_wait_ns": int(st.idle_or_wait_ns),
                "config_bridge_ns": (b_step_ns - spans_by_idx[1]) if idx == 1 else 0,
            })
        return tuple(out)

    a_track = str(after.feature_track or "shipping").strip().lower()
    b_track = str(before_bundle.feature_track or "shipping").strip().lower()
    spans = (
        ("before_merged", b_track, b_step_ns, 0),
        ("stage1_ops_config", a_track if s1_ns != b_step_ns else b_track, s1_ns, b_step_ns - s1_ns),
        ("stage2_unmerged_pr", a_track if s2_ns != s1_ns else b_track, s2_ns, s1_ns - s2_ns),
        ("stage3_target_after", a_track, a_step_ns, s2_ns - a_step_ns),
    )
    return tuple(
        {
            "stage_id": sid,
            "stack_track": trk,
            "status": "committed",
            "span_ns": int(sp),
            "delta_ns": int(dl),
            "span_ms": float(sp) / float(NS_PER_MS),
            "delta_ms": float(dl) / float(NS_PER_MS),
        }
        for sid, trk, sp, dl in spans
    )


def _assemble_waterfall_and_accounting(
    prelim_rows: Sequence[_PreliminaryRow],
    *,
    before_bundle: ExportBundle,
    after: ExportBundle,
    same_config: bool,
    b_ntok: float,
    a_ntok: float,
    qualified_new_keys: set[str],
    qualified_tune_keys: set[str],
    card_id_by_key: Mapping[str, str],
    displayed_keys: set[str],
    counterfactual: ReplayCounterfactual | None = None,
) -> tuple[list[GroupAccounting], WaterfallSummary, int, int]:
    accounting: list[GroupAccounting] = []
    totals_ns = {k: 0 for k in ("cfg", "new", "tune", "res", "s2_b", "s2_a")}
    totals_upt = {k: 0.0 for k in ("cfg", "new", "tune", "res")}
    for rec in prelim_rows:
        bucket: _ActionBucket = rec["cand_bucket"]
        gkey = rec["group_key"]
        if bucket == "new" and gkey not in qualified_new_keys:
            bucket, reason, cid, cat = "residual", "below_materiality_threshold", "", "at_physical_floor"
            if rec["pre_edit_ms"] is not None:
                cfg_ns, cfg_ms, cfg_upt = rec["cfg_ns"], rec["cfg_ms"], rec["cfg_upt"]
                kern_ns, kern_ms, kern_upt = rec["kern_ns"], rec["kern_ms"], rec["kern_upt"]
            else:
                cfg_ns, cfg_ms, cfg_upt, kern_ns, kern_ms, kern_upt = 0, 0.0, 0.0, rec["saved_ns"], rec["saved_ms"], rec["saved_upt"]
        elif bucket == "tune" and gkey not in qualified_tune_keys:
            bucket, reason, cid, cat = "residual", "below_tuning_threshold", "", "at_physical_floor"
            if rec["pre_edit_ms"] is not None:
                cfg_ns, cfg_ms, cfg_upt = rec["cfg_ns"], rec["cfg_ms"], rec["cfg_upt"]
                kern_ns, kern_ms, kern_upt = rec["kern_ns"], rec["kern_ms"], rec["kern_upt"]
            else:
                cfg_ns, cfg_ms, cfg_upt, kern_ns, kern_ms, kern_upt = 0, 0.0, 0.0, rec["saved_ns"], rec["saved_ms"], rec["saved_upt"]
        else:
            cfg_ns, kern_ns = rec["cfg_ns"], rec["kern_ns"]
            cfg_ms, cfg_upt, kern_ms, kern_upt, reason = rec["cfg_ms"], rec["cfg_upt"], rec["kern_ms"], rec["kern_upt"], rec["reason"]
            cid = card_id_by_key[gkey] if gkey in displayed_keys else ""
            cat = "new_fused_kernel" if bucket == "new" else ("tune_existing_kernel" if bucket == "tune" else "at_physical_floor")
        accounting.append(GroupAccounting(
            row_index=rec["row_index"], bucket=bucket, card_id=cid, category=cat, before_ms=rec["b_ms"], after_ms=rec["a_ms"],
            saved_ms=rec["saved_ms"], before_upt=rec["b_upt"], after_upt=rec["a_upt"], saved_upt=rec["saved_upt"],
            after_pre_edit_ms=rec["pre_edit_ms"] if (bucket in {"new", "tune"} or cfg_ns != 0) else None,
            config_share_ms=cfg_ms, config_share_upt=cfg_upt, kernel_share_ms=kern_ms, kernel_share_upt=kern_upt, reason=reason,
        ))
        totals_ns["s2_b"] += int(rec["b_ns"])
        totals_ns["s2_a"] += int(rec["a_ns"])
        totals_ns["cfg"] += int(cfg_ns)
        totals_upt["cfg"] += cfg_upt
        if bucket in {"new", "tune", "residual"}:
            pfx = "res" if bucket == "residual" else bucket
            totals_ns[pfx] += int(kern_ns)
            totals_upt[pfx] += kern_upt

    if counterfactual is not None:
        b_step_ns, a_step_ns = counterfactual.baseline.clocks.wall_ns, counterfactual.candidate.clocks.wall_ns
        idle_b_ns, idle_a_ns = b_step_ns - totals_ns["s2_b"], a_step_ns - totals_ns["s2_a"]
        if min(idle_b_ns, idle_a_ns) < 0:
            raise ModelingError("counterfactual_occurrence_exposure_double_counted")
    else:
        b_step_ns, b_idle_ns = _bundle_step_and_idle_ns(before_bundle)
        a_step_ns, a_idle_ns = _bundle_step_and_idle_ns(after)
        idle_b_ns = max(0, b_step_ns - totals_ns["s2_b"]) if b_step_ns >= totals_ns["s2_b"] else b_idle_ns
        idle_a_ns = max(0, a_step_ns - totals_ns["s2_a"]) if a_step_ns >= totals_ns["s2_a"] else a_idle_ns
    totals_ns["s2_b"] += idle_b_ns
    totals_ns["s2_a"] += idle_a_ns
    idle_saved_ns = idle_b_ns - idle_a_ns
    idle_saved_upt = (float(idle_b_ns) / (NS_PER_US * b_ntok)) - (float(idle_a_ns) / (NS_PER_US * a_ntok))
    if not same_config:
        totals_ns["cfg"] += idle_saved_ns
        totals_upt["cfg"] += idle_saved_upt
    else:
        totals_ns["res"] += idle_saved_ns
        totals_upt["res"] += idle_saved_upt

    tot_saved_ns = totals_ns["cfg"] + totals_ns["new"] + totals_ns["tune"] + totals_ns["res"]
    recon_after_ns = b_step_ns - tot_saved_ns
    recon_err_ns = recon_after_ns - a_step_ns
    bef_step_ms, aft_step_ms = float(b_step_ns) / float(NS_PER_MS), float(a_step_ns) / float(NS_PER_MS)
    bef_step_upt, aft_step_upt = float(b_step_ns) / (NS_PER_US * b_ntok), float(a_step_ns) / (NS_PER_US * a_ntok)
    tot_saved_upt = totals_upt["cfg"] + totals_upt["new"] + totals_upt["tune"] + totals_upt["res"]
    waterfall = WaterfallSummary(
        before_step_ms=bef_step_ms, after_step_ms=aft_step_ms, before_upt=bef_step_upt, after_upt=aft_step_upt,
        config_saved_ms=float(totals_ns["cfg"]) / float(NS_PER_MS), config_saved_upt=totals_upt["cfg"],
        new_kernel_saved_ms=float(totals_ns["new"]) / float(NS_PER_MS), new_kernel_saved_upt=totals_upt["new"],
        tune_kernel_saved_ms=float(totals_ns["tune"]) / float(NS_PER_MS), tune_kernel_saved_upt=totals_upt["tune"],
        residual_saved_ms=float(totals_ns["res"]) / float(NS_PER_MS), residual_saved_upt=totals_upt["res"],
        reconstructed_after_ms=float(recon_after_ns) / float(NS_PER_MS),
        reconciliation_error_ms=float(recon_err_ns) / float(NS_PER_MS),
        reconciliation_error_upt=tot_saved_upt - (bef_step_upt - aft_step_upt),
        sheet2_before_total_ms=float(totals_ns["s2_b"]) / float(NS_PER_MS),
        sheet2_after_total_ms=float(totals_ns["s2_a"]) / float(NS_PER_MS),
        before_endpoint_error_ms=float(totals_ns["s2_b"] - b_step_ns) / float(NS_PER_MS),
        after_endpoint_error_ms=float(totals_ns["s2_a"] - a_step_ns) / float(NS_PER_MS),
        before_step_ns=b_step_ns, after_step_ns=a_step_ns,
        idle_before_ns=idle_b_ns, idle_after_ns=idle_a_ns,
        reconciliation_error_ns=recon_err_ns,
    )
    return accounting, waterfall, b_step_ns, a_step_ns


def build_comparison_plan(
    before_bundle: ExportBundle, after_bundle: ExportBundle | None, aligned_rows: Sequence[AlignedComparisonRow] | None = None,
    *, top_k_optimize: int = MAX_DISPLAY_CARDS, include_to_optimize: bool = True, script_audit: _ScriptAudit | None = None,
    comparison_request: ComparisonRequest | None = None, lang: Literal["en", "zh"] = "en",
) -> ComparisonPlan:
    """Build single source-of-truth Waterfall, classified cards, and 3-track roadmap."""
    is_comparison = after_bundle is not None
    if after_bundle is not None:
        from .comparison import assert_comparison_polarity, build_default_comparison_request

        eff_cmp_req = (
            comparison_request
            if comparison_request is not None
            else build_default_comparison_request(before_bundle, after_bundle)
        )
        assert_comparison_polarity(before_bundle, after_bundle, eff_cmp_req)
    if aligned_rows is None:
        if after_bundle is not None:
            from .comparison import align_before_after_operators

            aligned_rows = align_before_after_operators(before_bundle, after_bundle, lang=lang)
        else:
            aligned_rows = tuple(
                AlignedComparisonRow(
                    op.archetype_id, op.archetype_title or op.layer_label, op.repeat_count,
                    op.submodule, (op,), (op,), "1->1", "",
                )
                for op in before_bundle.operators
            )
    after = after_bundle or before_bundle
    counterfactual = _replay_counterfactual(before_bundle, after) if is_comparison else None
    before_replay_ns = after_replay_ns = None
    if counterfactual is not None:
        before_replay_ns = counterfactual.baseline.exposed_ns_by_occurrence
        after_replay_ns = counterfactual.candidate.exposed_ns_by_occurrence
    b_ntok, a_ntok = max(float(before_bundle.n_tok_per_die or 1.0), MIN_DENOM_EPS), max(float(after.n_tok_per_die or 1.0), MIN_DENOM_EPS)
    same_config = (not is_comparison) or _is_same_deployment_config(before_bundle, after)
    same_geometry = same_config or _is_same_deployment_geometry(before_bundle, after)
    arch_tag, fuse_outputs = _arch_tag_from_bundle(after), _applied_fuse_outputs(after)
    rewrite_verified = counterfactual is not None and after.rewrite_verification_passed

    prelim_rows: list[_PreliminaryRow] = []
    new_groups: dict[str, _ActionGroup] = {}
    tune_groups: dict[str, _ActionGroup] = {}
    for r_idx, row in enumerate(aligned_rows):
        b_ns, a_ns, saved_ns, b_ms, a_ms, saved_ms, b_upt, a_upt, saved_upt = _row_exposed_metrics_ns(
            row, b_ntok, a_ntok, before_replay_ns=before_replay_ns, after_replay_ns=after_replay_ns,
        )
        pre_edit_ms = _after_pre_edit_exposed_ms(row) if (is_comparison and not same_config) else None
        cand_bucket, a_op, reason = _prelim_classify_row(
            row, is_comparison=is_comparison, same_config=same_config, same_geometry=same_geometry,
            saved_ms=saved_ms, saved_upt=saved_upt, after_pre_edit_ms=pre_edit_ms,
            fuse_outputs=fuse_outputs, rewrite_verified=rewrite_verified,
        )
        if pre_edit_ms is not None and cand_bucket in {"new", "tune"}:
            pre_edit_ns = max(0, int(round(pre_edit_ms * NS_PER_MS)))
            cfg_ns, kern_ns = b_ns - pre_edit_ns, saved_ns - (b_ns - pre_edit_ns)
            cfg_ms, cfg_upt = float(cfg_ns) / float(NS_PER_MS), b_upt - (float(pre_edit_ns) / (NS_PER_US * a_ntok))
            kern_ms, kern_upt, has_split = float(kern_ns) / float(NS_PER_MS), saved_upt - cfg_upt, True
        elif cand_bucket == "config":
            cfg_ns, kern_ns, cfg_ms, cfg_upt, kern_ms, kern_upt, has_split = saved_ns, 0, saved_ms, saved_upt, 0.0, 0.0, False
        else:
            cfg_ns, kern_ns, cfg_ms, cfg_upt, kern_ms, kern_upt, has_split = 0, saved_ns, 0.0, 0.0, saved_ms, saved_upt, False

        group_key = ""
        if cand_bucket == "new" and a_op is not None:
            group_key, stem = _canonical_abi_key("new", a_op, arch_tag)
            _add_row_to_group(
                new_groups, key=group_key, stem=stem, category="new_fused_kernel", row=row, row_idx=r_idx,
                a_op=a_op, after_bundle=after, b_ms=b_ms, a_ms=a_ms, saved_ms=saved_ms, b_upt=b_upt, a_upt=a_upt,
                saved_upt=saved_upt, kernel_share_ms=kern_ms, kernel_share_upt=kern_upt, has_split=has_split, is_comparison=is_comparison,
            )
        elif cand_bucket == "tune" and include_to_optimize and a_op is not None:
            group_key, stem = _canonical_abi_key("tune", a_op, arch_tag)
            _add_row_to_group(
                tune_groups, key=group_key, stem=stem, category="tune_existing_kernel", row=row, row_idx=r_idx,
                a_op=a_op, after_bundle=after, b_ms=b_ms, a_ms=a_ms, saved_ms=saved_ms, b_upt=b_upt, a_upt=a_upt,
                saved_upt=saved_upt, kernel_share_ms=kern_ms, kernel_share_upt=kern_upt, has_split=has_split, is_comparison=is_comparison,
            )
        elif cand_bucket == "tune" and not include_to_optimize:
            cand_bucket, reason = "residual", "tuning_excluded"
        prelim_rows.append({
            "row_index": r_idx, "cand_bucket": cand_bucket, "group_key": group_key,
            "b_ns": b_ns, "a_ns": a_ns, "saved_ns": saved_ns, "cfg_ns": cfg_ns, "kern_ns": kern_ns,
            "b_ms": b_ms, "a_ms": a_ms, "saved_ms": saved_ms, "b_upt": b_upt, "a_upt": a_upt,
            "saved_upt": saved_upt, "pre_edit_ms": pre_edit_ms,
            "cfg_ms": cfg_ms, "cfg_upt": cfg_upt, "kern_ms": kern_ms, "kern_upt": kern_upt, "reason": reason,
        })

    qualified_new, qualified_new_keys = _qualify_action_groups(
        new_groups, is_comparison=is_comparison, check_gap_when_single=False, min_saved_ms=NEW_KERNEL_MIN_SAVED_MS,
    )
    qualified_tune, qualified_tune_keys = _qualify_action_groups(
        tune_groups, is_comparison=is_comparison, check_gap_when_single=True, min_saved_ms=TUNE_MIN_SAVED_MS,
    )
    card_id_by_key = _assign_deterministic_card_ids([*qualified_new, *qualified_tune])
    def comparison_rank(entry: _ActionGroup) -> tuple[float, float, str]:
        return -float(entry["gain_upt"]), -float(entry["gain_ms"]), card_id_by_key[entry["kernel_key"]]

    def standalone_rank(entry: _ActionGroup) -> tuple[float, int, str]:
        return -float(entry["gap_ms"]), -int(entry["calls"]), card_id_by_key[entry["kernel_key"]]

    ordered_new = sorted(qualified_new, key=comparison_rank)
    ordered_tune = sorted(qualified_tune, key=comparison_rank if is_comparison else standalone_rank)
    cap = max(0, min(MAX_DISPLAY_CARDS, int(top_k_optimize))) if not is_comparison else MAX_DISPLAY_CARDS
    displayed_entries = [*ordered_new, *ordered_tune][:cap]
    displayed_keys = {e["kernel_key"] for e in displayed_entries}
    accounting, waterfall, b_step_ns, a_step_ns = _assemble_waterfall_and_accounting(
        prelim_rows, before_bundle=before_bundle, after=after, same_config=same_config,
        b_ntok=b_ntok, a_ntok=a_ntok, qualified_new_keys=qualified_new_keys,
        qualified_tune_keys=qualified_tune_keys, card_id_by_key=card_id_by_key, displayed_keys=displayed_keys,
        counterfactual=counterfactual,
    )

    prelim_cards = tuple(_materialize_card(p, e, card_id_by_key[e["kernel_key"]], {}, is_comparison=is_comparison, lang=lang) for p, e in enumerate(displayed_entries, 1))
    fw_rows, fw_by_card = _build_framework_track_rows(aligned_rows, accounting, after, prelim_cards, lang=lang)
    final_cards = tuple(_materialize_card(p, e, card_id_by_key[e["kernel_key"]], fw_by_card, is_comparison=is_comparison, lang=lang) for p, e in enumerate(displayed_entries, 1))
    roadmap = _build_track_a_rows(before_bundle, after, is_comparison=is_comparison, script_audit=script_audit, lang=lang) + fw_rows + [
        ActionRoadmapRow(
            track=TRACK_KERNEL, track_label=f"{THREE_TRACK_LABELS[TRACK_KERNEL]} · {label(item.category, lang)}",
            title=(f"{item.target_kernel} ({item.before_model_ms:.3f} -> {item.after_model_ms:.3f} ms)"
                   if is_comparison else f"{item.target_kernel} ({item.before_model_ms:.3f} -> L*={item.lstar_model_ms:.3f} ms)"),
            expected_gain_ms=EMPTY_SLOT if item.expected_gain_ms is None else Slot.of(item.expected_gain_ms), action_detail=item.kernel_action,
            cross_ref=f"Sheet 4 Card #{item.priority} ({item.card_id})",
        )
        for item in final_cards[:MAX_ROADMAP_KERNEL_ITEMS]
    ]
    verified_actions: list[VerifiedActionReplay] = []
    if counterfactual is not None:
        saved_by_card = {
            card_id_by_key[entry["kernel_key"]]: sum(prelim_rows[index]["saved_ns"] for index in entry["source_row_indices"])
            for entry in displayed_entries if entry["category"] == "new_fused_kernel"
        }
        verified_actions.extend(VerifiedActionReplay(card, saved, counterfactual) for card, saved in saved_by_card.items())
        baseline, candidate = counterfactual.baseline, counterfactual.candidate
        if (baseline.kv_cache_dtypes != candidate.kv_cache_dtypes
                or baseline.index_cache_dtypes != candidate.index_cache_dtypes
                or baseline.kv_allocation_sha256 != candidate.kv_allocation_sha256):
            before_cache = f"{'/'.join(baseline.kv_cache_dtypes)}, {baseline.kv_cache_bytes:,} B"
            after_cache = f"{'/'.join(candidate.kv_cache_dtypes)}, {candidate.kv_cache_bytes:,} B"
            verified_actions.append(VerifiedActionReplay("kv_cache", counterfactual.saved_ns, counterfactual))
            roadmap.insert(0, ActionRoadmapRow(
                track=TRACK_CONFIG_ENV, track_label=THREE_TRACK_LABELS[TRACK_CONFIG_ENV],
                title="KV cache counterfactual" if lang == "en" else "KV 缓存反事实评估",
                expected_gain_ms=Slot.of(counterfactual.saved_ns / NS_PER_MS),
                action_detail=f"{before_cache} → {after_cache}",
                cross_ref="replay counterfactual", before_value=before_cache, after_value=after_cache,
            ))
    anchored_stage_wf = (
        _project_canonical_stage_waterfall(
            before_bundle, after, b_step_ns=b_step_ns, a_step_ns=a_step_ns, same_config=same_config,
            accounting=accounting, waterfall=waterfall,
        )
        if is_comparison
        else tuple(dict(item) for item in (before_bundle.stage_waterfall or ()) if isinstance(item, Mapping))
    )
    return ComparisonPlan(
        aligned_rows=tuple(aligned_rows), group_accounting=tuple(accounting), waterfall=waterfall,
        pending_items=final_cards, roadmap=tuple(roadmap),
        codesign_note=build_parallelism_codesign_note(before_bundle, after, lang=lang) if is_comparison else "",
        stage_waterfall=anchored_stage_wf, lang=lang, counterfactual=counterfactual,
        verified_actions=tuple(verified_actions),
    )


def build_pending_kernel_details(
    aligned_rows: Sequence[AlignedComparisonRow], after_bundle: ExportBundle, *,
    before_bundle: ExportBundle | None = None, top_k_optimize: int = DEFAULT_TOP_OPTIMIZE_KERNELS, include_to_optimize: bool = True,
) -> tuple[PendingKernelItem, ...]:
    """Build high-signal Sheet 4 cards via canonical D3 classification."""
    return build_comparison_plan(
        before_bundle if before_bundle is not None else after_bundle,
        after_bundle if before_bundle is not None else None,
        aligned_rows, top_k_optimize=top_k_optimize, include_to_optimize=include_to_optimize,
    ).pending_items


def build_new_kernel_backlog(
    aligned_rows: Sequence[AlignedComparisonRow], after_bundle: ExportBundle, *, before_bundle: ExportBundle | None = None,
) -> tuple[NewKernelBacklogItem, ...]:
    """Aggregate ``[需新开发融合算子]`` items into Sheet 4 backlog."""
    return build_pending_kernel_details(aligned_rows, after_bundle, before_bundle=before_bundle, include_to_optimize=False)


def build_actionable_roadmap(
    before_bundle: ExportBundle, after_bundle: ExportBundle, pending_items: Sequence[PendingKernelItem] = (),
    *, aligned_rows: Sequence[AlignedComparisonRow] | None = None, script_audit: _ScriptAudit | None = None,
) -> tuple[ActionRoadmapRow, ...]:
    """Build receipt-driven 3-track roadmap (script-free diff or explicit audit)."""
    if aligned_rows is not None:
        return build_comparison_plan(
            before_bundle, after_bundle if after_bundle is not before_bundle else None, aligned_rows, script_audit=script_audit,
        ).roadmap
    roadmap = _build_track_a_rows(before_bundle, after_bundle, is_comparison=(after_bundle is not before_bundle), script_audit=script_audit)
    for item in pending_items:
        if item.category == "new_fused_kernel" and _passes_materiality_gate(item.expected_gain_ms, item.saved_us_per_tok_die):
            roadmap.append(ActionRoadmapRow(
                track=TRACK_FRAMEWORK, track_label=THREE_TRACK_LABELS[TRACK_FRAMEWORK],
                title=f"FuseRegion: {item.target_kernel.split('[', 1)[0].strip()} ({item.submodule})",
                expected_gain_ms=EMPTY_SLOT if item.expected_gain_ms is None else Slot.of(item.expected_gain_ms),
                action_detail=item.framework_action or f"[FuseRegion] {item.replaces_chain} -> {item.target_kernel}",
                cross_ref=f"Sheet 4 Card #{item.priority} ({item.card_id})",
            ))
    for item in pending_items[:MAX_ROADMAP_KERNEL_ITEMS]:
        roadmap.append(ActionRoadmapRow(
            track=TRACK_KERNEL, track_label=f"{THREE_TRACK_LABELS[TRACK_KERNEL]} · {label(item.category, 'en')}",
            title=f"{item.target_kernel} ({item.before_model_ms:.3f} -> {item.after_model_ms:.3f} ms)",
            expected_gain_ms=EMPTY_SLOT if item.expected_gain_ms is None else Slot.of(item.expected_gain_ms), action_detail=item.kernel_action,
            cross_ref=f"Sheet 4 Card #{item.priority} ({item.card_id})",
        ))
    return tuple(roadmap)


__all__ = [
    "CONSERVATION_EPS_MS", "MAX_DISPLAY_CARDS", "NEW_KERNEL_MIN_SAVED_MS", "TUNE_MIN_SAVED_MS",
    "WF_STAGE_CONFIG", "WF_STAGE_FRAMEWORK", "WF_STAGE_KERNEL", "WF_STAGE_RESIDUAL",
    "ComparisonPlan", "GroupAccounting", "WaterfallSummary",
    "build_actionable_roadmap", "build_comparison_plan", "build_new_kernel_backlog",
    "build_parallelism_codesign_note", "build_pending_kernel_details",
    "classify_waterfall_stage", "format_signed_gain_text",
]
