# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project independent model replays and reconcile observed A/B step clocks.

The measured step ledger only describes the supplied pair. Independent model
trials have their own baselines and deliberately stay outside this waterfall.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.sim.ir.modeling_contracts import FusionOpportunity
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree, normalize_json_object
from mindie_agent.sim.schema.report import (
    CONSERVATION_EPS_MS,
    DEFAULT_TOP_OPTIMIZE_KERNELS,
    MIN_DENOM_EPS,
    NS_PER_MS,
    NS_PER_US,
    TRACK_CONFIG_ENV,
    TRACK_FRAMEWORK,
    TRACK_KERNEL,
    US_PER_MS,
    ActionRoadmapRow,
    AlignedComparisonRow,
    ComparisonRequest,
    ExportBundle,
    NewKernelBacklogItem,
    OperatorExportRow,
    PendingKernelItem,
    bundle_step_int_ns,
    op_exposed_int_ns,
)

from .comparison import _receipt_occurrences
from .modeling import fusion_key, intervention_label
from .public_view import (
    THREE_TRACK_LABELS,
    diff_public_scenario_configs,
    is_same_public_config,
    require_modeling_source,
    sanitize_public_text,
)

_ActionBucket = Literal["config", "new", "tune", "residual"]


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


MAX_DISPLAY_CARDS = 12
SUB_MS_DISPLAY_THRESHOLD = 0.001
WF_STAGE_CONFIG = "config"
WF_STAGE_FRAMEWORK = "framework"
WF_STAGE_KERNEL = "kernel"
WF_STAGE_RESIDUAL = "residual"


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
    if (
        (before.model_name, before.phase, before.scope, before.tokens_per_seq, before.context_tokens,
         before.sequences, before.prompt_tokens, before.output_tokens, before.workload_binding_sha256)
        != (after.model_name, after.phase, after.scope, after.tokens_per_seq, after.context_tokens,
            after.sequences, after.prompt_tokens, after.output_tokens, after.workload_binding_sha256)
    ):
        raise ModelingError("counterfactual_workload_mismatch")
    if (not baseline.receipt_sha256 or not candidate.receipt_sha256
            or not baseline.physical_plan_sha256 or not candidate.physical_plan_sha256
            or baseline.receipt_sha256 == candidate.receipt_sha256
            or baseline.physical_plan_sha256 == candidate.physical_plan_sha256):
        return None
    if (baseline.receipt_sha256 != before.origin_receipt_sha256
            or candidate.receipt_sha256 != after.origin_receipt_sha256
            or baseline.physical_plan_sha256 != before.graph_id
            or candidate.physical_plan_sha256 != after.graph_id
            or baseline.clocks.wall_ns != before.step_span_ns
            or candidate.clocks.wall_ns != after.step_span_ns):
        raise ModelingError("counterfactual_origin_replay_mismatch")
    baseline_categories = baseline.exposed_ns_by_category
    candidate_categories = candidate.exposed_ns_by_category
    if (sum(baseline_categories.values()) != baseline.clocks.wall_ns
            or sum(candidate_categories.values()) != candidate.clocks.wall_ns
            or any(value < 0 for value in (*baseline_categories.values(), *candidate_categories.values()))):
        raise ModelingError("counterfactual_exposure_does_not_conserve_wall")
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


def _is_same_deployment_config(before: ExportBundle, after: ExportBundle) -> bool:
    return (
        is_same_public_config(before, after)
        and abs(float(before.n_tok_per_die or 1.0) - float(after.n_tok_per_die or 1.0)) <= MIN_DENOM_EPS
    )


def build_parallelism_codesign_note(
    before_bundle: ExportBundle, after_bundle: ExportBundle, *, lang: Literal["en", "zh"] = "en",
) -> str:
    return " | ".join(
        f"{field} · {before} -> {after}"
        for field, before, after in diff_public_scenario_configs(before_bundle, after_bundle, lang=lang)
    )


def _op_exposed_ns(op: OperatorExportRow, repeat_count: int) -> int:
    return op_exposed_int_ns(op, repeat_count)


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


def classify_waterfall_stage(
    acc: GroupAccounting, before_bundle: ExportBundle, after_bundle: ExportBundle,
) -> tuple[str, str | None]:
    """Preserve signed deltas without assigning residual time to a kernel."""
    if acc.bucket in {"new", "tune"}:
        if acc.config_share_ms and not is_same_public_config(before_bundle, after_bundle):
            return WF_STAGE_CONFIG, WF_STAGE_KERNEL
        return WF_STAGE_KERNEL, None
    return (WF_STAGE_CONFIG if acc.bucket == "config" else WF_STAGE_RESIDUAL), None


def _fusion_card(
    item: FusionOpportunity, priority: int, bundle: ExportBundle, lang: Literal["en", "zh"],
) -> PendingKernelItem:
    proof = item.proof
    ids = tuple(kernel.value for kernel in item.kernel_ids)
    chain = " → ".join(ids)
    key = fusion_key(item)
    memory = " | ".join(f"{pool} {peak:,}/{capacity:,} B" for pool, peak, capacity in proof.pool_peaks)
    dram = proof.eliminated_intermediate_hbm_bytes
    design = (f"在 UB 保留中间张量，减少 {dram:,} B HBM 流量" if lang == "zh"
              else f"Keep the intermediate tensor in UB to eliminate {dram:,} B of HBM traffic")
    acceptance = ("验证输出等价性及端到端延迟" if lang == "zh" else "Verify output equivalence and step latency")
    return PendingKernelItem(
        priority=priority, kernel_key=key, card_id=f"fusion-{key[:12]}", target_kernel=" + ".join(ids),
        suggested_backend=bundle.hardware_sku, status="模拟重放" if lang == "zh" else "Simulated replay",
        replaces_chain=chain, source_refs=bundle.origin_receipt_sha256, archetype_summary=proof.active_parallelism,
        total_calls_per_step=1, expected_gain_ms=item.delta_ms, tensor_contract=" | ".join(proof.supported_layouts),
        microarch_target=memory, default_design_slot=design, default_acceptance_slot=acceptance,
        before_model_ms=item.before_ns / NS_PER_MS, after_model_ms=item.after_ns / NS_PER_MS,
        kernel_action=design, framework_action=acceptance, sram_residency_summary=memory,
        engineering_cost_tier=Slot.of(item.difficulty), replaces_op_ids=ids, eliminated_hbm_bytes=Slot.of(dram),
        saved_kernel_launches=Slot.of(item.launches_saved), binding_state="simulated",
        before_us_per_tok_die=item.before_ns / (NS_PER_US * bundle.n_tok_per_die),
        after_us_per_tok_die=item.after_ns / (NS_PER_US * bundle.n_tok_per_die),
        saved_us_per_tok_die=(item.before_ns - item.after_ns) / (NS_PER_US * bundle.n_tok_per_die),
    )


def _replay_cards(
    bundle: ExportBundle, limit: int, lang: Literal["en", "zh"],
) -> tuple[PendingKernelItem, ...]:
    if not bundle.modeling_report.present:
        return ()
    report = bundle.modeling_report.value
    require_modeling_source(bundle)

    def elapsed(item: FusionOpportunity) -> int:
        return item.after_ns

    candidates = sorted(report.fusion_opportunities, key=elapsed)
    return tuple(_fusion_card(item, i, bundle, lang) for i, item in enumerate(candidates[:limit], 1))


def _replay_roadmap(
    bundle: ExportBundle, pending: Sequence[PendingKernelItem], include_to_optimize: bool, limit: int,
) -> list[ActionRoadmapRow]:
    rows = [
        ActionRoadmapRow(
            track=TRACK_KERNEL, track_label=THREE_TRACK_LABELS[TRACK_KERNEL], title=card.target_kernel,
            expected_gain_ms=Slot.of(card.expected_gain_ms), action_detail=card.kernel_action,
            cross_ref=card.card_id,
        )
        for card in pending
    ]
    if include_to_optimize and bundle.modeling_report.present:
        rows.extend(
            ActionRoadmapRow(
                track=TRACK_FRAMEWORK, track_label=THREE_TRACK_LABELS[TRACK_FRAMEWORK],
                title=intervention_label(item), expected_gain_ms=Slot.of(item.delta_ms),
                action_detail=f"{item.before_ns:,} ns → {item.after_ns:,} ns",
                cross_ref=bundle.origin_receipt_sha256,
            )
            for item in bundle.modeling_report.value.optimization_opportunities
        )
    def benefit(row: ActionRoadmapRow) -> float:
        return row.expected_gain_ms.value

    return sorted(rows, key=benefit, reverse=True)[:limit]


def build_comparison_plan(
    before_bundle: ExportBundle, after_bundle: ExportBundle | None, aligned_rows: Sequence[AlignedComparisonRow] | None = None,
    *, top_k_optimize: int = MAX_DISPLAY_CARDS, include_to_optimize: bool = True, script_audit: _ScriptAudit | None = None,
    comparison_request: ComparisonRequest | None = None, lang: Literal["en", "zh"] = "en",
) -> ComparisonPlan:
    """Reconcile a measured comparison and project independently replayed opportunities."""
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
    if top_k_optimize < 0:
        raise ModelingError("negative_optimization_card_limit")
    b_ntok, a_ntok = before_bundle.n_tok_per_die, after.n_tok_per_die
    if not all(math.isfinite(value) and value > 0 for value in (b_ntok, a_ntok)):
        raise ModelingError("invalid_tokens_per_die")
    same_config = not is_comparison or _is_same_deployment_config(before_bundle, after)
    accounting: list[GroupAccounting] = []
    covered_b = covered_a = 0
    for index, row in enumerate(aligned_rows):
        b_ns, a_ns, _, b_ms, a_ms, saved, b_upt, a_upt, saved_upt = _row_exposed_metrics_ns(
            row, b_ntok, a_ntok, before_replay_ns=before_replay_ns, after_replay_ns=after_replay_ns,
        )
        covered_b += b_ns
        covered_a += a_ns
        accounting.append(GroupAccounting(
            row_index=index, bucket="residual" if same_config else "config", card_id="",
            category="residual" if same_config else "config", before_ms=b_ms, after_ms=a_ms, saved_ms=saved,
            before_upt=b_upt, after_upt=a_upt, saved_upt=saved_upt, after_pre_edit_ms=None,
            config_share_ms=0.0 if same_config else saved, config_share_upt=0.0 if same_config else saved_upt,
            kernel_share_ms=0.0, kernel_share_upt=0.0, reason="observed_step_difference",
        ))
    b_step_ns, a_step_ns = bundle_step_int_ns(before_bundle), bundle_step_int_ns(after)
    idle_b_ns, idle_a_ns = b_step_ns - covered_b, a_step_ns - covered_a
    if min(idle_b_ns, idle_a_ns) < 0:
        raise ModelingError("counterfactual_occurrence_exposure_double_counted")
    before_upt, after_upt = b_step_ns / (NS_PER_US * b_ntok), a_step_ns / (NS_PER_US * a_ntok)
    saved_ns = (covered_b - covered_a) + (idle_b_ns - idle_a_ns)
    saved_ms = saved_ns / NS_PER_MS
    saved_upt = math.fsum(row_delta.saved_upt for row_delta in accounting) + (
        idle_b_ns / (NS_PER_US * b_ntok) - idle_a_ns / (NS_PER_US * a_ntok)
    )
    reconstructed = b_step_ns - saved_ns
    waterfall = WaterfallSummary(
        before_step_ms=b_step_ns / NS_PER_MS, after_step_ms=a_step_ns / NS_PER_MS,
        before_upt=before_upt, after_upt=after_upt,
        config_saved_ms=0.0 if same_config else saved_ms, config_saved_upt=0.0 if same_config else saved_upt,
        residual_saved_ms=saved_ms if same_config else 0.0, residual_saved_upt=saved_upt if same_config else 0.0,
        new_kernel_saved_ms=0.0, new_kernel_saved_upt=0.0, tune_kernel_saved_ms=0.0, tune_kernel_saved_upt=0.0,
        reconstructed_after_ms=reconstructed / NS_PER_MS, reconciliation_error_ns=reconstructed - a_step_ns,
        reconciliation_error_ms=(reconstructed - a_step_ns) / NS_PER_MS,
        reconciliation_error_upt=saved_upt - (before_upt - after_upt),
        sheet2_before_total_ms=(covered_b + idle_b_ns) / NS_PER_MS,
        sheet2_after_total_ms=(covered_a + idle_a_ns) / NS_PER_MS,
        before_endpoint_error_ms=(covered_b + idle_b_ns - b_step_ns) / NS_PER_MS,
        after_endpoint_error_ms=(covered_a + idle_a_ns - a_step_ns) / NS_PER_MS,
        before_step_ns=b_step_ns, after_step_ns=a_step_ns, idle_before_ns=idle_b_ns, idle_after_ns=idle_a_ns,
    )
    final_cards = _replay_cards(after, top_k_optimize, lang)
    roadmap = _build_track_a_rows(
        before_bundle, after, is_comparison=is_comparison, script_audit=script_audit, lang=lang,
    )
    roadmap.extend(_replay_roadmap(after, final_cards, include_to_optimize, top_k_optimize))
    verified_actions: list[VerifiedActionReplay] = []
    if counterfactual is not None:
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
    anchored_stage_wf = tuple(dict(item) for item in after.stage_waterfall)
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
    """Project fusion candidates backed by independent engine replays."""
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
    roadmap.extend(_replay_roadmap(after_bundle, pending_items, True, MAX_DISPLAY_CARDS))
    return tuple(roadmap)


__all__ = [
    "CONSERVATION_EPS_MS", "MAX_DISPLAY_CARDS",
    "WF_STAGE_CONFIG", "WF_STAGE_FRAMEWORK", "WF_STAGE_KERNEL", "WF_STAGE_RESIDUAL",
    "ComparisonPlan", "GroupAccounting", "WaterfallSummary",
    "build_actionable_roadmap", "build_comparison_plan", "build_new_kernel_backlog",
    "build_parallelism_codesign_note", "build_pending_kernel_details",
    "classify_waterfall_stage", "format_signed_gain_text",
]
