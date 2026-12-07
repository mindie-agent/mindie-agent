# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Observation accuracy scoreboards and cohort roll-ups.

[Role] Aggregate per-operator and cohort-level prediction accuracy into
  structured release scoreboards.
[Invariants] Deterministic quantiles and exact sample counts.
[Timeouts & Locks] Pure in-memory aggregation; no locks.
[Side-Effect Policy] Read-only."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TypeAlias, TypeGuard

from ..cohort_accuracy import (
    NATIVE_ACCEPTANCE_POLICY,
    accuracy_fields,
    accuracy_policy,
    native_acceptance,
    native_acceptance_policy,
)
from ..coverage import (
    comparison_coverage,
    inventory_coverage,
    record_linkage,
    source_identity,
)
from ..schema.json_wire import JsonNull, JsonObject, PlainJsonValue, plain_json_value
from ..schema.json_wire import parse_json as decode_json
from .comparison import (
    AccuracyRecord,
    AccuracyReport,
    AccuracyValue,
    Report,
    ReportRecord,
    ReportValue,
    _dict,
    _identifier,
    _integer,
    _is_dict,
    _is_record,
    _items,
    _number,
    _record,
    _records,
    _sort_key,
    _text,
)

_EMPTY_RECORD: ReportRecord = {}

CONDITIONAL_STATUSES = {
    "conditional", "conditional_reference", "conditional_closed_call_blocks",
    "conditional_semantic_stage_projection", "conditional_source_phase",
}


def _strings(value: ReportValue) -> list[str]:
    return [_text(item) for item in _items(value)]


def step_fields(pair: ReportRecord) -> Report:
    """The whole step always uses 15%, including steps shorter than 50 us."""
    result: Report = {
        "step_accuracy_tolerance": {"unit": "ratio", "value": 0.15},
        "step_accuracy_scope": "conditional_whole_step_not_heldout_validation",
        "step_accuracy_pass": None,
        "step_accuracy_status": "unscored",
    }
    if pair["status"] == "conditional_range":
        endpoints = [step_fields(row) for row in _records(pair["scenarios"])]
        result["step_accuracy_endpoints"] = endpoints
        if endpoints and all(row["step_accuracy_pass"] is not None for row in endpoints):
            result["step_accuracy_pass"] = all(row["step_accuracy_pass"] for row in endpoints)
    elif pair["status"] == "conditional" and pair.get("absolute_gap_percent") is not None:
        result["step_accuracy_pass"] = _number(pair["absolute_gap_percent"]) <= 15
    if result["step_accuracy_pass"] is not None:
        result["step_accuracy_status"] = (
            "within_relative_tolerance" if result["step_accuracy_pass"] else "outside_tolerance")
    return result


def call_fields(row: ReportRecord, *, homogeneous: bool = False) -> AccuracyReport:
    """Retain per-call arithmetic, with a separate descriptive-only criterion."""
    count = row.get("occurrences")
    has_count = isinstance(count, (int, float)) and math.isfinite(count) and count > 0
    paired = row.get("status") in CONDITIONAL_STATUSES
    observed = row.get("observed_mean_ms") if has_count else None
    predicted = row.get("predicted_weighted_mean_ms", row.get("predicted_ms")) if has_count else None
    if has_count and observed is None and row.get("observed_sum_ms") is not None:
        observed = _number(row["observed_sum_ms"]) / _number(count)
    if has_count and predicted is None and row.get("predicted_sum_ms") is not None and paired:
        predicted = _number(row["predicted_sum_ms"]) / _number(count)
    if not paired:
        predicted = None
    record: AccuracyReport = {
        "status": "reference_only" if paired else "unscored",
        "observed": {"duration_ns": {"mean": None if observed is None else _number(observed) * 1e6}},
        "prediction": {"per_call_ms": None if predicted is None else _number(predicted)},
    }
    fields: AccuracyReport = accuracy_fields(record)
    fields["accuracy_scope"] = "conditional_diagnostic_excluded_from_scored_cohort_denominator"
    fields["descriptive_tier"] = None
    if not has_count:
        fields["per_call_ineligible_reason"] = "retained_call_count_unavailable"
    elif not paired or predicted is None or observed is None:
        fields["per_call_ineligible_reason"] = "matching_complete_call_prediction_unavailable"
    elif not homogeneous:
        fields["per_call_ineligible_reason"] = "mixed_or_unconfirmed_descriptor_population"
    elif _number(observed) <= 0:
        fields["per_call_ineligible_reason"] = "positive_complete_event_mean_unavailable"
    else:
        compared: AccuracyReport = {**record, "status": "compared"}
        tier: AccuracyReport = accuracy_fields(compared)
        fields["descriptive_tier"] = {
            **tier,
            "scope": "conditional_numeric_diagnostic_not_scored_cohort_acceptance",
        }
    return fields


def annotate_call(row: ReportRecord, *, homogeneous: bool | None = None) -> Report:
    if homogeneous is None:
        homogeneous = row.get("descriptor_groups") == 1 or row.get("closed_block_comparison") is True
    return {**deepcopy(row), **call_fields(row, homogeneous=homogeneous)}


def group_fields(row: ReportRecord) -> ReportRecord:
    """Only a homogeneous matched group supports a descriptive per-call tier."""
    if row.get("comparison_level") == "coarse_semantic_family":
        return {
            **call_fields({"status": row["status"]}),
            "per_call_ineligible_reason": "native_and_program_grouping_not_equivalent",
        }
    left = _record(row.get("observed") or _EMPTY_RECORD)
    right = _record(row.get("predicted") or _EMPTY_RECORD)
    same_count = (left.get("occurrences") == right.get("occurrences")
                  and left.get("occurrences") is not None)
    counts = left["occurrences"] if same_count else None
    summed = (row.get("comparison_level") == "semantic_family"
              or left.get("statistic") == right.get("statistic") == "sum")
    mean = left.get("statistic") == right.get("statistic") == "mean"
    values: Report = {
        "status": row["status"], "occurrences": counts if summed or mean else None,
        "observed_sum_ms": left.get("duration_ms") if summed else None,
        "predicted_sum_ms": right.get("duration_ms") if summed else None,
        "observed_mean_ms": left.get("duration_ms") if mean else None,
        "predicted_weighted_mean_ms": right.get("duration_ms") if mean else None,
    }
    return call_fields(values, homogeneous=(
        row.get("comparison_level") != "semantic_family" and bool(left.get("identity"))))


def policy() -> Report:
    per_call: JsonObject = accuracy_policy()
    return {
        "per_call": per_call,
        "whole_step": {
            "relative_tolerance": 0.15,
            "scope": "conditional_whole_step_not_heldout_validation",
        },
        "conditional_references": (
            "Per-call numeric diagnostics are separate from scored cohort acceptance; "
            "accuracy_pass remains null. Mixed descriptors are not tiered by pooled mean."),
        "small_call_tolerance": (
            "An acceptance allowance, not measured launch-overhead attribution or a timing floor."),
    }


def annotate_kimi_report(original: Report) -> Report:
    """Refresh saved descriptor reports without re-executing their predictions."""
    report = deepcopy(original)
    report["accuracy_policy"] = policy()
    report["rows"] = [annotate_call(row, homogeneous=True) for row in _records(report["rows"])]
    for field in ("family_totals", "grouped_reference_domains"):
        for total_value in _items(report.get(field, ())):
            total = _dict(total_value)
            members = [row for row in _records(report["rows"])
                       if (row.get("family") == total.get("family") if field == "family_totals"
                           else row.get("matrix_groups") == total.get("matrix_groups"))]
            total.update(call_fields(total, homogeneous=len(members) == 1))
            tiers = [_record(row["descriptive_tier"]) for row in members if row["descriptive_tier"]]
            residuals = [_record(row["sum_error"]) for row in members if row.get("sum_error") is not None]
            total["descriptor_diagnostics"] = {
                "scope": "descriptive_only_not_scored_cohort_denominator",
                "descriptor_count": len(members),
                "tiered_descriptor_count": len(tiers),
                "untiered_descriptor_count": len(members) - len(tiers),
                "statuses": dict(Counter(_text(row["accuracy_status"]) for row in tiers)),
                "tiers": dict(Counter(_text(row["accuracy_tier"]) for row in tiers)),
                "residual_descriptor_count": len(residuals),
                "signed_cumulative_gap_ms": (
                    math.fsum(_number(row["signed_gap_ms"]) for row in residuals) if residuals else None),
                "absolute_descriptor_cumulative_gap_ms": (
                    math.fsum(_number(row["absolute_gap_ms"]) for row in residuals) if residuals else None),
            }
    return report


def render_kimi_markdown(report: ReportRecord) -> str:
    def number(value: ReportValue) -> str:
        return "unavailable" if value is None else f"{_number(value):.6f}"

    lines = [
        "# Kimi descriptor-conditioned criterion", "",
        "Conditional numeric diagnostics only; these references do not enter scored "
        "cohort acceptance. Observed means above 50 us use relative 15%; means at or "
        "below 50 us use absolute 15 us. No predicted duration is changed.", "",
        "| Family | Calls | Observed cumulative ms | Predicted cumulative ms | Signed / absolute descriptor gap ms | Descriptor tier outcomes |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in _records(report["family_totals"]):
        diagnostic = _record(row["descriptor_diagnostics"])
        lines.append(
            f"| {row['family']} | {row['occurrences']} | {number(row['observed_sum_ms'])} | "
            f"{number(row.get('predicted_sum_ms'))} | "
            f"{number(_record(row.get('sum_error') or _EMPTY_RECORD).get('signed_gap_ms'))} / "
            f"{number(row.get('descriptor_absolute_residual_sum_ms'))} | "
            f"{diagnostic['statuses']}; untiered {diagnostic['untiered_descriptor_count']} |")
    lines.extend([
        "", "Family means do not select a tier for mixed descriptors. Cumulative activity "
        "is separate from a whole-model step; descriptor residuals retain cancellation.", "",
        "| Descriptor | Family | Calls | Observed us/call | Predicted us/call | Signed / absolute us/call | Conditional tier outcome |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in _records(report["rows"]):
        tier = row["descriptive_tier"]
        outcome = _record(tier)["accuracy_status"] if tier else row.get("per_call_ineligible_reason", "unscored")
        lines.append(
            f"| {row['id']} | {row['family']} | {row.get('occurrences', 'unavailable')} | "
            f"{number(row['observed_per_call_us'])} | {number(row['predicted_per_call_us'])} | "
            f"{number(row['per_call_diff_us'])} / {number(row['abs_error_per_call_us'])} | {outcome} |")
    return "\n".join(lines) + "\n"


NATIVE_SCOREBOARD_SCHEMA = "mindie-sim.native-comparison-scoreboard/1"


_CoverageInput: TypeAlias = Path | str | ReportRecord


def native_comparison_scoreboard(
    comparison: AccuracyRecord, *,
    inventory: _CoverageInput | None = None, captures: _CoverageInput | None = None,
    ledger: Path | str | None = None, records: Path | str | None = None,
    captures_manifest: _CoverageInput | None = None,
    record_dispositions: Path | str | None = None, record_sources: Path | str | None = None,
    source_registry: Path | str | None = None, captures_index: Path | str | None = None,
    source_edges: ReportValue = None, label: str | None = None, source: ReportValue = None,
) -> Report:
    """Project one profiler native comparison into the public sim slice.

    The downstream report reuses the comparison owner's paired items.  It never
    re-prices, medians a failure away, or counts an unpaired side as correct.
    """
    acceptance: AccuracyReport = native_acceptance(comparison)
    linkage_inputs = (record_dispositions, record_sources, source_registry,
                      captures_index, captures_manifest)
    if inventory is None and any(value is not None for value in (
            captures, ledger, records, *linkage_inputs)):
        raise ValueError("native_scoreboard_inventory_required_for_capture_inputs")
    if record_dispositions is None and any(value is not None for value in (
            record_sources, source_registry, captures_index, source_edges)):
        raise ValueError("native_scoreboard_record_dispositions_required_for_linkage")
    inventory_report: ReportRecord | None = None
    coverage: ReportRecord | None = None
    linkage: ReportRecord | None = None
    if inventory is not None:
        resolved_inventory: ReportRecord = inventory_coverage(
            inventory, captures, ledger=ledger, records=records,
            captures_manifest=captures_manifest)
        inventory_report = resolved_inventory
        if record_dispositions is not None:
            linkage = record_linkage(
                acceptance, dispositions=record_dispositions,
                record_sources=record_sources,
                source_registry=source_registry,
                captures_index=captures_index,
                captures_manifest=captures_manifest,
                source_edges=source_edges)
        coverage = comparison_coverage(
            resolved_inventory, acceptance, linkage=linkage)
    counts = _record(acceptance["counts"])
    policy: JsonObject = native_acceptance_policy()
    report: Report = {
        "schema": NATIVE_SCOREBOARD_SCHEMA,
        "status": acceptance["status"],
        "label": label,
        "source_schema": acceptance["source_schema"],
        "source_status": acceptance["source_status"],
        "source": source,
        "source_inputs": deepcopy(_record(comparison).get("inputs")),
        "source_boundary_policy": deepcopy(acceptance["boundary_policy"]),
        "source_interpretation": acceptance["source_interpretation"],
        "policy": policy,
        "tolerance": acceptance["tolerance"],
        "coverage": deepcopy(acceptance["coverage"]),
        "coverage_reconciled": acceptance["coverage_reconciled"],
        "subset_scope": deepcopy(acceptance["subset_scope"]),
        "parent_capture": acceptance["parent_capture"],
        "partial_coverage": acceptance["partial_coverage"],
        "truncated": acceptance["truncated"],
        "window": deepcopy(acceptance["window"]),
        "windows": deepcopy(acceptance["windows"]),
        "source_identity": deepcopy(acceptance["source_identity"]),
        "observation_counts": deepcopy(acceptance["observation_counts"]),
        "legacy_evidence": {
            "accepted_as_this_round": [NATIVE_ACCEPTANCE_POLICY],
            "rejected_as_this_round": list(_items(policy["excluded_evidence"])),
            "historical_absolute_15us_pass_accepted": False,
            "in_sample_or_mean_reproduction_accepted": False,
            "training_sample_resplit_used_as_generalization": False,
            "diagnostic_tolerance_used_as_formal": False,
            "work_only_counted_as_measured_duration": False,
            "source_status_authoritative": True,
        },
        "denominators": {
            "accuracy": {
                "basis": "paired_comparable_native_items",
                "paired_items": counts["paired_items"],
                "duration_denominator_items": counts["duration_denominator_items"],
                "duration_denominator_basis": (
                    "within_tolerance+outside_tolerance_items_with_real_predicted_duration"),
                "work_only": counts["work_only"],
                "within": counts["within"],
                "outside": counts["outside"],
                "observation_samples": counts["observation_samples"],
                "condition_gap_items_in_denominator": counts[
                    "condition_gap_items_in_denominator"],
                "unpaired_observations": counts["unpaired_observations"],
                "unpaired_predictions": counts["unpaired_predictions"],
                "ambiguous": counts["ambiguous"],
                "source_status": acceptance["source_status"],
                "partial_coverage": acceptance["partial_coverage"],
                "truncated": acceptance["truncated"],
                "excluded_from_duration_denominator": {
                    "work_only_items": counts["work_only"],
                    "unpaired_observations": counts["unpaired_observations"],
                    "unpaired_predictions": counts["unpaired_predictions"],
                    "ambiguous": counts["ambiguous"],
                },
            },
            "inventory": coverage,
        },
        "counts": acceptance["source_counts"],
        "cohorts": summarize_native_comparison(acceptance),
        "items": acceptance["items"],
        "unpaired_observations": acceptance["unpaired_observations"],
        "unpaired_predictions": acceptance["unpaired_predictions"],
        "ambiguous": acceptance["ambiguous"],
        "failure_matrix": acceptance["failure_matrix"],
        "inventory": inventory_report,
        "record_linkage": linkage,
        "consumer_contract": {
            "schema": NATIVE_SCOREBOARD_SCHEMA,
            "status": acceptance["status"],
            "source_status": acceptance["source_status"],
            "accuracy_denominator": (
                "denominators.accuracy.duration_denominator_items"),
            "accuracy_counts": "denominators.accuracy",
            "duration_denominator": (
                "denominators.accuracy.duration_denominator_items "
                "(within_tolerance+outside_tolerance items with real predicted duration)"),
            "paired_items": (
                "denominators.accuracy.paired_items (all ABI/boundary pairs, "
                "including work_only)"),
            "work_only": (
                "denominators.accuracy.work_only and items[].status=work_only; "
                "no predicted duration, numerical error or within/outside verdict"),
            "precision_denominator": (
                "record_linkage.independent_evidence.precision_denominator_paired_items "
                "equals denominators.accuracy.duration_denominator_items"),
            "items": "items[].formal_allowed_error_ms and items[].samples[]",
            "unpaired": "unpaired_observations/unpaired_predictions/ambiguous",
            "failure_matrix": "failure_matrix",
            "record_linkage": "record_linkage",
            "inventory": "inventory",
            "coverage": "coverage/coverage_reconciled/subset_scope/parent_capture",
        },
        "structure_accuracy": {
            "computed": False,
            "reason": "Unknown, unpaired or ambiguous structural items never enter a "
                      "correctness denominator.",
        },
        "non_claims": list(_items(acceptance["non_claims"])) + [
            "independent_native_slice_only_not_7337_record_validation",
            "no_historical_absolute_15us_or_in_sample_mean_pass",
            "no_training_sample_resplit_as_generalization",
            "no_median_or_family_average_substitution",
            "no_work_only_item_in_duration_denominator",
            "no_unpaired_or_ambiguous_item_in_accuracy_denominator",
            "no_item_only_pass_when_source_is_partial_truncated_or_inconclusive",
            "no_diagnostic_tolerance_as_formal_acceptance",
            "record_match_is_identity_linkage_not_per_call_certification",
            "duplicate_or_derived_records_do_not_increase_accuracy_denominator",
        ],
        "interpretation": list(_items(acceptance["interpretation"])) + [
            "The reported status describes this slice only; a complete candidate still "
            "requires T19 full validation.",
        ],
    }
    return report


def render_native_comparison_markdown(report: ReportRecord) -> str:
    def number(value: ReportValue) -> str:
        return "unavailable" if value is None else f"{_number(value):.6f}"

    def table_row(*values: ReportValue) -> str:
        return "| " + " | ".join(f"{value}" for value in values) + " |"

    accuracy = _record(_record(report["denominators"])["accuracy"])
    lines = [
        "# Independent native comparison",
        "",
        f"Slice status: `{report['status']}`; source comparison status: "
        f"`{report['source_status']}`.",
    ]
    lines += [
        "",
        "Criterion: `tolerance.formal` gives `abs(predicted - observed) / observed "
        "<= 10%` for every item and every retained sample that has a real predicted "
        "duration. A diagnostic tolerance is retained for diagnosis only and never "
        "changes the formal verdict. There is no absolute-error exemption, no median "
        "substitution and no family mean. Work-only items retain observation/work "
        "facts but have no duration verdict or numerical error. A historical "
        "`absolute_15us` or in-sample mean reproduction is not accepted here.",
        "",
        "## Accuracy denominator",
        "",
        "| Paired ABI items | Duration denominator | Within | Outside | Work only | "
        "Samples | Condition gaps | Unpaired observations | Unpaired predictions | "
        "Ambiguous |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.append(table_row(*(accuracy[key] for key in (
        "paired_items", "duration_denominator_items", "within", "outside", "work_only",
        "observation_samples", "condition_gap_items_in_denominator",
        "unpaired_observations", "unpaired_predictions", "ambiguous",
    ))))
    lines += [
        "",
        "`paired_items` is the ABI/boundary pair set (includes work-only items). "
        "`duration_denominator_items` is `within + outside`: only items with a real "
        "predicted duration and formal verdict. Work-only items are not passes and "
        "not failures. Unpaired and ambiguous sides stay below and never become "
        "correct by being unknown.",
        "",
        "## Source coverage",
        "",
    ]
    window = _record(report.get("window") or _EMPTY_RECORD)
    source = _record(report.get("source_identity") or _EMPTY_RECORD)
    window_kinds = sorted({str(row.get("kind"))
                           for row in _records(report.get("windows") or ())})
    lines += [
        f"- Source status `{report['source_status']}`; partial_coverage="
        f"`{report['partial_coverage']}`; truncated=`{report['truncated']}`; "
        f"window kind `{window.get('kind', 'unavailable')}`; "
        f"window count `{window.get('count', 'unavailable')}`; "
        f"window kinds `{window_kinds}`.",
        f"- Source identity: `{source.get('path', 'unavailable')}`; "
        f"sha256 `{source.get('sha256', 'unavailable')}`; "
        f"scope `{source.get('sha256_scope', 'unavailable')}`.",
        "- Local item verdicts are kept even when the source window is incomplete; "
        "that does not make the slice passed.",
    ]
    raw_diagnostic = _record(report.get("tolerance") or _EMPTY_RECORD).get("diagnostic")
    if raw_diagnostic:
        diagnostic = _record(raw_diagnostic)
        lines.append(
            "- Diagnostic tolerance retained separately: "
            f"relative={diagnostic.get('relative')}, "
            f"absolute_ms={diagnostic.get('absolute_ms')}; it never changes the "
            "formal verdict.")
    inventory_value = report.get("inventory")
    if inventory_value:
        inventory = _record(inventory_value)
        ledger = _record(inventory["ledger"])
        identity = _record(inventory.get("identity_ledger") or _EMPTY_RECORD)
        recovery = _record(inventory.get("a5_record_recovery") or _EMPTY_RECORD)
        flags = _record(recovery.get("flags", _EMPTY_RECORD))
        validated = _record(flags.get("full_per_call_10pct_validated") or _EMPTY_RECORD)
        validated_text = (", ".join(f"{key}:{value}" for key, value in validated.items())
                          if validated else "unavailable")
        lines += [
            "",
            "## 7337-record inventory identity",
            "",
            "The historical ledger is carried as record identity, not as independent "
            "captures and not as this slice's accuracy denominator.",
            "",
            "| Ledger records | A5 records | Captures (manifest) | A5 captures | "
            "Source-set duplicate extras | Legacy duplicate extras |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.append(table_row(
            ledger["total_records"], ledger.get("a5_scope_records"), ledger.get("captures_total"),
            ledger.get("a5_capture_count"), ledger.get("source_set_duplicate_extra_records"),
            ledger.get("legacy_a5_duplicate_extra_records")
            if ledger.get("legacy_a5_duplicate_extra_records") is not None else "n/a",
        ))
        lines += [
            "",
            f"- Capture count source: `{ledger.get('capture_count_source')}`; actual "
            f"manifest version retained in `inventory.capture_manifest`.",
            f"- Legacy identity-ledger duplicate groups: "
            f"{identity.get('duplicate_groups', 'unavailable')}; multi-record groups: "
            f"{identity.get('multi_record_duplicate_groups', 'unavailable')}.",
            f"- A5 runtime state not restored: "
            f"{_record(_record(report['inventory']).get('unrecovered', _EMPTY_RECORD)).get('runtime_state_not_restored_records')}; "
            f"A5 current 10% per-call validated flags: {validated_text}.",
            f"- Comparison coverage: {_record(_record(report['denominators'])['inventory'])['statement']}",
        ]
    linkage_value = report.get("record_linkage")
    if linkage_value:
        linkage = _record(linkage_value)
        independent = _record(linkage["independent_evidence"])
        lines += [
            "",
            "## Ledger record linkage",
            "",
            "Record matching is identity/coverage linkage, not per-call certification. "
            "Duplicate source-set references and derived rows remain visible but do "
            "not increase the paired-item precision denominator.",
            "",
            "| Link status | Paired ABI items | Duration denominator | Work only | "
            "Matched items | Unmatched | Conflict | Matched audit records | "
            "Independent captures | Duplicate refs | Derived | Precision denominator |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: |",
        ]
        lines.append(table_row(
            linkage["status"],
            *(_record(linkage["comparison"])[key] for key in (
                "paired_items", "duration_denominator_items", "work_only_items",
                "matched_items", "unmatched_items", "conflict_items",
            )),
            *(independent[key] for key in (
                "matched_audit_records", "independent_capture_count", "duplicate_reference_records",
                "derived_records", "precision_denominator_paired_items",
            )),
        ))
        for row in _records(linkage["items"]):
            if row["status"] != "matched":
                lines.append(
                    f"- {row['item_id']}: {row['status']} ({row.get('reason')}); "
                    f"matched records {row['matched_record_count']}.")
    if report["partial_coverage"] or report["truncated"]:
        lines.append(
            "- Cohort row `all_items_within` is local item evidence only; the overall "
            "slice remains incomplete because the source window is partial/truncated.")
    cohort_text = render_native_comparison(list(_records(report.get("cohorts", ()))))
    if cohort_text:
        lines.extend(cohort_text.splitlines())
    lines += [
        "",
        "## Per-item results",
        "",
        "| Item | Operator | Boundary | Observed ms | Predicted ms | Allowed ms | "
        "Relative error | Samples within/total | Verdict |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for item in _records(report["items"]):
        samples = _items(item.get("samples", ()))
        within = sum(_integer(sample["within_tolerance"]) for sample in _records(samples))
        lines.append(table_row(
            item["item_id"], _record(item["identity"]).get("native_operator"), _record(item["boundary"]).get("kind"),
            number(item["observed_ms"]), number(item.get("predicted_ms")),
            number(item.get("formal_allowed_error_ms")), number(item.get("relative_error")),
            f"{within}/{len(samples)}", item["status"],
        ))
    work_only_items = [item for item in _records(report["items"])
                       if item["status"] == "work_only"]
    if work_only_items:
        lines += [
            "",
            "## Work-only items (no duration verdict)",
            "",
            "These ABI pairs retain the real observation and physical work facts. "
            "No predicted duration, formal allowed error or within/outside result is "
            "invented, so they are excluded from the duration denominator.",
            "",
            "| Item | Operator | Observed ms | Cube MACs | Issued MACs | Tensor bytes | Reason |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for item in work_only_items:
            work = _record(item.get("work") or _EMPTY_RECORD)
            cube = _record(work.get("cube") or _EMPTY_RECORD)
            byte_values = _record(work.get("bytes") or _EMPTY_RECORD)
            lines.append(table_row(
                item["item_id"], _record(item["identity"]).get("native_operator"), number(item["observed_ms"]),
                number(cube.get("macs")), number(cube.get("issued_macs")), number(byte_values.get("total")),
                _record(item.get("comparison", _EMPTY_RECORD)).get("reason", "unavailable"),
            ))
    if report["unpaired_observations"] or report["unpaired_predictions"] \
            or report["ambiguous"]:
        lines += [
            "",
            "## Unpaired and ambiguous sides",
            "",
            "| Side | Identity / ids | Value ms | Reason |",
            "| --- | --- | ---: | --- |",
        ]
        for row in _records(report["unpaired_observations"]):
            lines.append(table_row("observation", row.get("observation_ids") or row.get("request_id"),
                                   number(row.get("observed_ms")), row.get("reason")))
        for row in _records(report["unpaired_predictions"]):
            lines.append(table_row("prediction", row.get("prediction_id"),
                                   number(row.get("predicted_ms")), row.get("reason")))
        for row in _records(report["ambiguous"]):
            lines.append(table_row("ambiguous", row.get("request_id"), "unavailable", row.get("reason")))
    if report["failure_matrix"]:
        lines += [
            "",
            "## Failure matrix",
            "",
            "| Root cause | Reason | Count | Item ids | Claim |",
            "| --- | --- | ---: | --- | --- |",
        ]
        for row in _records(report["failure_matrix"]):
            item_ids = ", ".join(_text(value) for value in _items(row.get("item_ids", ()))[:5])
            lines.append(table_row(row.get("root_cause"), row.get("reason"),
                                   row.get("count"), item_ids, row.get("claim")))
    lines += ["", "## Non-claims", ""]
    lines += [f"- {value}" for value in _items(report["non_claims"])]
    return "\n".join(lines) + "\n"


def _is_accuracy_record(value: AccuracyValue) -> TypeGuard[AccuracyRecord]:
    return isinstance(value, Mapping)


def _accuracy_records(value: AccuracyValue) -> Iterator[AccuracyRecord]:
    if not isinstance(value, Sequence):
        raise TypeError("expected cohort rows")
    for row in value:
        if not _is_accuracy_record(row):
            raise TypeError("expected a cohort mapping")
        yield row


def summarize_cohorts(report: AccuracyRecord, *, label: str, provenance: ReportValue) -> Report:
    windows: list[Report] = []
    for window in _accuracy_records(report["windows"]):
        groups: dict[tuple[str, str], tuple[Report, Counter[str], list[Report]]] = {}
        for cohort in _accuracy_records(window["cohorts"]):
            status = _text(cohort["status"])
            key = (_text(cohort["native_operator_type"]), status)
            group, tiers, failures = groups.setdefault(key, ({
                "native_kind": key[0], "comparison_status": status,
                "cohorts": 0, "complete_calls": 0, "passed_cohorts": 0,
                "tier_counts": None, "failures": None,
                "observed_ms": 0.0, "predicted_ms": 0.0,
                "sum_absolute_descriptor_gap_ms": 0.0,
                "unpriced_cohorts": 0,
            }, Counter(), []))
            group["cohorts"] = _integer(group["cohorts"]) + 1
            observed_fields = _record(cohort["observed"])
            count = _integer(observed_fields["complete_event_count"])
            group["complete_calls"] = _integer(group["complete_calls"]) + count
            observed = _number(observed_fields["complete_activity_sum_ns"]) / 1e6
            group["observed_ms"] = _number(group["observed_ms"]) + observed
            predicted_call = _record(cohort.get("prediction", _EMPTY_RECORD)).get("per_call_ms")
            if predicted_call is None:
                group["unpriced_cohorts"] = _integer(group["unpriced_cohorts"]) + 1
            else:
                predicted = _number(predicted_call) * count
                group["predicted_ms"] = _number(group["predicted_ms"]) + predicted
                group["sum_absolute_descriptor_gap_ms"] = (
                    _number(group["sum_absolute_descriptor_gap_ms"]) + abs(predicted - observed))
            fields: AccuracyReport = accuracy_fields(cohort)
            if fields["accuracy_pass"] is not None:
                group["passed_cohorts"] = (
                    _integer(group["passed_cohorts"]) + _integer(fields["accuracy_pass"]))
                tiers[_text(fields["accuracy_tier"])] += 1
            if fields["accuracy_pass"] is False:
                failures.append({
                    "cohort_id": cohort["cohort_id"],
                    "contract": cohort["contract"],
                    "complete_calls": count,
                    "absolute_activity_gap_ms": _number(fields["abs_error_per_call_us"]) * count / 1000,
                    **fields,
                })
        families: list[Report] = []
        for group, tiers, failures in groups.values():
            failures.sort(key=lambda row: -_number(row["absolute_activity_gap_ms"]))
            group["tier_counts"] = dict(tiers)
            group["failures"] = failures
            group["failed_cohorts"] = len(failures)
            if group["unpriced_cohorts"]:
                group.update(predicted_ms=None, signed_gap_ms=None,
                             absolute_net_gap_ms=None, signed_gap_percent=None,
                             sum_absolute_descriptor_gap_ms=None)
            else:
                observed = _number(group["observed_ms"])
                gap = _number(group["predicted_ms"]) - observed
                group.update(signed_gap_ms=gap, absolute_net_gap_ms=abs(gap),
                             signed_gap_percent=100 * gap / observed if observed else None)
            families.append(group)
        families.sort(key=lambda row: -_number(row["observed_ms"]))
        windows.append({
            "rank_id": window["rank_id"], "window": window["window"],
            "source_identity": window["source_identity"],
            "families": families,
        })
    per_call: JsonObject = accuracy_policy()
    return {
        "label": label, "report_source": provenance,
        "graph_id": report["graph_id"], "structure_source": report.get("structure_source", _EMPTY_RECORD),
        "declared_execution": report["declared_execution"],
        "declared_kernel_bindings": report.get("declared_kernel_bindings", _EMPTY_RECORD),
        "accuracy_policy": per_call,
        "scope": "retained_native_complete_calls; isolated_predictions; not_whole_model",
        "aggregation": "separate_variant_rank_and_window; no_cross_report_sum",
        "windows": windows,
    }


def render_cohort_campaigns(campaigns: Sequence[ReportRecord]) -> str:
    if not campaigns:
        return ""
    lines = [
        "\n## Selected native-call campaigns\n",
        "These retained comparisons do not change any full-step row. Each variant, "
        "rank and capture window stays separate. Activity sums use complete events; "
        "clipped rows are excluded. Family net cancellation does not hide failing "
        "descriptors. References are excluded from the pass denominator.\n",
        "| Campaign / rank / window | Native family | Status | Calls | Observed ms | Predicted ms | "
        "Signed gap ms | Sum absolute descriptor gaps ms | Per-call tiers passed |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def number(value: ReportValue) -> str:
        return "unavailable" if value is None else f"{_number(value):.6f}"

    for campaign in campaigns:
        for index, window in enumerate(_records(campaign["windows"])):
            for family in _records(window["families"]):
                passed = (f"{family['passed_cohorts']}/{family['cohorts']}"
                          if family["comparison_status"] == "compared" else "unscored")
                lines.append(
                    f"| {campaign['label']} / {window['rank_id']} / {index} | {family['native_kind']} | "
                    f"{family['comparison_status']} | {family['complete_calls']} | "
                    f"{number(family['observed_ms'])} | {number(family['predicted_ms'])} | "
                    f"{number(family['signed_gap_ms'])} | "
                    f"{number(family['sum_absolute_descriptor_gap_ms'])} | {passed} |")
    for campaign in campaigns:
        lines += [
            "",
            f"- {campaign['label']} report SHA256: `{_record(campaign['report_source'])['sha256']}`; "
            f"graph: `{campaign['graph_id']}`. Execution and capture identities remain in JSON.",
        ]
    return "\n".join(lines) + "\n"


def _native_cohort(item: ReportRecord) -> Report:
    identity = item.get("identity")
    boundary = item.get("boundary")
    if not _is_record(identity) or not _is_record(boundary):
        raise ValueError("native_acceptance_item_requires_identity_and_boundary")
    fusion = boundary.get("fusion")
    members = (fusion.get("members") if _is_record(fusion) else None)
    if members is None:
        members = identity.get("fusion_members") or ()
    return {
        "native_operator": identity.get("native_operator"),
        "native_abi_sha256": identity.get("native_abi_sha256"),
        "boundary_kind": boundary.get("kind"),
        "hardware": identity.get("hardware"),
        "model": identity.get("model"),
        "quant": identity.get("quant"),
        "phase": identity.get("phase"),
        "implementation": identity.get("implementation"),
        "deployment_image_id": identity.get("deployment_image_id"),
        "fusion_members": sorted(str(member) for member in _items(members)),
    }


def summarize_native_comparison(acceptance: ReportRecord) -> list[Report]:
    """Group independent native items by exact cohort identity, never by name.

    The group row is a count of individual verdicts.  It is not a mean, so a
    failing item cannot disappear inside a cohort total.
    """
    if not _is_record(acceptance):
        raise ValueError("native_comparison_summary_requires_acceptance")
    groups: dict[str, tuple[Report, list[ReportRecord]]] = {}
    for item in _records(acceptance.get("items", ())):
        identity = _native_cohort(item)
        key = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        groups.setdefault(key, (identity, []))[1].append(item)
    rows: list[Report] = []
    for identity, items in groups.values():
        within = [item for item in items if item["status"] == "within_tolerance"]
        outside = [item for item in items if item["status"] == "outside_tolerance"]
        work_only = [item for item in items if item["status"] == "work_only"]
        timed = within + outside
        failing_samples = [
            sample.get("observation_id")
            for item in outside for sample in _records(item["samples"])
            if not sample["within_tolerance"]
        ]
        observed = [_number(item["observed_ms"]) for item in items]
        timed_observed = [_number(item["observed_ms"]) for item in timed]
        predicted = [_number(item["predicted_ms"]) for item in timed]
        worst = (max(abs(_number(item["relative_error"])) for item in timed)
                 if timed else None)
        rows.append({
            "cohort": identity,
            "paired_items": len(items),
            "duration_denominator_items": len(timed),
            "work_only": len(work_only),
            "within": len(within),
            "outside": len(outside),
            "observation_samples": sum(len(_items(item["samples"])) for item in timed),
            "observed_ms_range": [min(observed), max(observed)] if observed else None,
            "timed_observed_ms_range": (
                [min(timed_observed), max(timed_observed)] if timed_observed else None),
            "predicted_ms_range": [min(predicted), max(predicted)] if predicted else None,
            "worst_absolute_relative_error": worst,
            "failing_item_ids": [item["item_id"] for item in outside],
            "failing_sample_ids": [str(value) for value in failing_samples],
            "work_only_item_ids": [item["item_id"] for item in work_only],
            "work_only_reasons": sorted({
                str(_record(item.get("comparison", _EMPTY_RECORD)).get("reason"))
                for item in work_only}),
            "status": (
                "contains_failures" if outside else
                "contains_work_only" if work_only and within else
                "work_only" if work_only else
                "all_items_within" if within else "empty"),
            "source_status": acceptance.get("source_status"),
            "partial_coverage": acceptance.get("partial_coverage"),
            "truncated": acceptance.get("truncated"),
            "aggregation": "per_item_verdicts_not_group_mean; predicted_range_and_error_from_timed_set",
        })
    rows.sort(key=lambda row: (
        row["status"] != "contains_failures",
        -(_number(row["worst_absolute_relative_error"])
          if row["worst_absolute_relative_error"] is not None else -1.0),
        _text(_record(row["cohort"])["native_operator"]),
        _text(_record(row["cohort"])["native_abi_sha256"] or "")))
    return rows


def render_native_comparison(rows: Sequence[ReportRecord]) -> str:
    if not rows:
        return ""
    lines = [
        "\n## Independent native cohorts\n",
        "Each row counts individual same-ABI item verdicts. A cohort mean, family "
        "average or signed cancellation is not a pass criterion; failing item IDs "
        "remain below. Work-only items keep observation/work facts but contribute "
        "no duration verdict or numerical error.\n",
        "| Operator | ABI (sha256) | Boundary | Items (within/outside/work-only) | "
        "Duration denominator | Samples | Observed ms range | Predicted ms range | "
        "Worst relative error | Status |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def number(value: ReportValue) -> str:
        return "unavailable" if value is None else f"{_number(value):.6f}"

    def span(values: ReportValue) -> str:
        return (" .. ".join(number(value) for value in _items(values))
                if values else "unavailable")

    for row in rows:
        cohort = _record(row["cohort"])
        abi = _text(cohort["native_abi_sha256"] or "unavailable")
        if abi.startswith("sha256:"):
            abi = abi[7:19]
        lines.append(
            f"| {cohort['native_operator']} | {abi} | {cohort['boundary_kind']} | "
            f"{row['paired_items']} ({row['within']}/{row['outside']}/"
            f"{row['work_only']}) | "
            f"{row['duration_denominator_items']} | "
            f"{row['observation_samples']} | "
            f"{span(row['observed_ms_range'])} | "
            f"{span(row['predicted_ms_range'])} | "
            f"{number(row['worst_absolute_relative_error'])} | {row['status']} |")
    if rows and (rows[0].get("partial_coverage") or rows[0].get("truncated")):
        lines.append(
            "- Source status `" + str(rows[0].get("source_status")) + "`; "
            "`all_items_within` is local item evidence only, not a slice pass.")
    if any(row["work_only_item_ids"] for row in rows):
        lines.append(
            "- Work-only items have no predicted duration or formal error; they stay "
            "outside the duration denominator. Reasons: "
            + ", ".join(sorted({reason for row in rows
                                for reason in _strings(row["work_only_reasons"])})) + ".")
    if any(row["failing_item_ids"] for row in rows):
        lines.append("")
    for row in rows:
        if row["failing_item_ids"]:
            lines.append(f"- {_record(row['cohort'])['native_operator']} failing items: "
                         + ", ".join(_strings(row["failing_item_ids"])))
    return "\n".join(lines) + "\n"


CONDITION_FIELDS = (
    "model", "hardware", "parallel", "phase", "tokens", "context", "sequences",
    "precision", "branch",
)
PARTITION_CONDITION_FIELDS = (
    "active_sequences", "padding_sequences",
)


def gap(predicted: float, observed: float) -> Report:
    """Keep signed and absolute errors, with the observed value as denominator."""
    if not all(math.isfinite(value) and value >= 0 for value in (predicted, observed)):
        raise ValueError("scoreboard_times_must_be_finite_nonnegative")
    delta = predicted - observed
    return {
        "signed_gap_ms": delta, "absolute_gap_ms": abs(delta),
        "signed_gap_percent": 100 * delta / observed if observed else None,
        "absolute_gap_percent": 100 * abs(delta) / observed if observed else None,
    }


def _differences(observed: ReportValue, predicted: ReportValue, path: str = "") -> list[Report]:
    if _is_dict(observed) and _is_dict(predicted):
        return [
            item
            for key in sorted(observed.keys() | predicted.keys())
            for item in _differences(observed.get(key), predicted.get(key),
                                     f"{path}.{key}" if path else key)
        ]
    return [] if observed == predicted else [{
        "field": path, "observed": observed, "predicted": predicted,
    }]


def _unknowns(value: ReportValue, path: str) -> list[str]:
    if value is None or value == {} or value == []:
        return [path]
    if _is_dict(value):
        return [item for key, nested in value.items()
                for item in _unknowns(nested, f"{path}.{key}")]
    if isinstance(value, (list, tuple)):
        return [item for index, nested in enumerate(_items(value))
                for item in _unknowns(nested, f"{path}[{index}]")]
    return []


def _expected_rank_keys(
    left: ReportRecord, right: ReportRecord, *, use_sequences: bool = True,
) -> tuple[str, ...] | None:
    if use_sequences:
        for side in (left, right):
            seq = side.get("sequences")
            if _is_dict(seq) and seq:
                return tuple(sorted(seq))
    for side in (left, right):
        parallel = side.get("parallel")
        if _is_dict(parallel):
            dp = parallel.get("dp")
            if isinstance(dp, int) and not isinstance(dp, bool) and dp > 0:
                return tuple(str(rank) for rank in range(dp))
    return None


def _aligned_condition_pair(
    left: ReportRecord, right: ReportRecord, key: str,
) -> tuple[ReportValue, ReportValue]:
    lval, rval = left.get(key), right.get(key)
    if (key in ("sequences", *PARTITION_CONDITION_FIELDS)
            and isinstance(lval, dict) != isinstance(rval, dict)):
        rank_keys = _expected_rank_keys(
            left, right, use_sequences=(key != "sequences"))
        if rank_keys is not None:
            if not isinstance(lval, dict) and lval is not None:
                lval = {rank: lval for rank in rank_keys}
            if not isinstance(rval, dict) and rval is not None:
                rval = {rank: rval for rank in rank_keys}
    return lval, rval


def _step_comparison(entry: ReportRecord) -> Report:
    observed = _record(entry["observed"])
    predicted = _record(entry.get("predicted", _EMPTY_RECORD))
    if predicted.get("scenarios"):
        return _scenario_comparison(entry)
    measured = _record(observed.get("step") or _EMPTY_RECORD)
    simulated = _record(predicted.get("step") or _EMPTY_RECORD)
    observed_ms = measured.get("duration_ms")
    predicted_ms = simulated.get("duration_ms")
    result: Report = {
        "status": "unavailable",
        "observed_ms": observed_ms,
        "predicted_ms": predicted_ms,
        "observed_boundary": measured.get("boundary") if measured else None,
        "predicted_boundary": simulated.get("boundary") if simulated else None,
        "signed_gap_ms": None, "absolute_gap_ms": None,
        "signed_gap_percent": None, "absolute_gap_percent": None,
        "formal_accuracy": "not_assessed",
    }
    if observed_ms is None or predicted_ms is None:
        result["reasons"] = (
            ([] if observed_ms is not None else
             list(_items(observed.get("unavailable_reasons", ["measured_step_not_identified"]))))
            + ([] if predicted_ms is not None else
               list(_items(predicted.get("unavailable_reasons", ["matching_prediction_not_available"])))))
        return result
    if predicted.get("identity_issues"):
        return {**result, "status": "incomparable",
                "reasons": predicted["identity_issues"]}
    left = _record(observed.get("conditions", _EMPTY_RECORD))
    right = _record(predicted.get("conditions", _EMPTY_RECORD))
    fields = CONDITION_FIELDS + tuple(
        key for key in PARTITION_CONDITION_FIELDS
        if key in left or key in right
    )
    unknown = sorted({item for key in fields
                      for side in (left, right)
                      for item in _unknowns(side.get(key), key)})
    differences = [item for key in fields
                   for item in _differences(*_aligned_condition_pair(left, right, key), key)]
    if unknown or differences:
        return {**result, "status": "incomparable",
                "reasons": [f"unknown_condition:{key}" for key in unknown]
                           + [f"condition_mismatch:{item['field']}" for item in differences],
                "condition_differences": differences}
    if (not measured.get("comparison_scope")
            or measured["comparison_scope"] != simulated.get("comparison_scope")):
        return {**result, "status": "incomparable",
                "reasons": ["step_comparison_scope_mismatch"]}
    assumptions = list(_items(entry.get("assumptions", ()))) + list(_items(predicted.get("assumptions", ())))
    if measured["boundary"] != simulated["boundary"]:
        relation = _record(entry.get("boundary_relation", _EMPTY_RECORD))
        if (relation.get("observed") != measured["boundary"]
                or relation.get("predicted") != simulated["boundary"]
                or not relation.get("assumptions")):
            return {**result, "status": "incomparable",
                    "reasons": ["timing_boundary_relation_not_declared"]}
        assumptions.extend(_items(relation["assumptions"]))
    return {
        **result, "status": "conditional", "reasons": [],
        "comparison_scope": measured["comparison_scope"],
        "assumptions": assumptions,
        **gap(_number(predicted_ms), _number(observed_ms)),
    }


def _scenario_comparison(entry: ReportRecord) -> Report:
    """Retain explicit endpoint scenarios; do not invent a median context."""
    observed = _record(entry["observed"])
    predicted = _record(entry["predicted"])
    bounds = observed.get("context_range")
    unknown_context = _record(observed.get("conditions", _EMPTY_RECORD)).get("context") is None
    rows: list[Report] = []
    for scenario in _records(predicted["scenarios"]):
        context = _record(scenario.get("conditions", _EMPTY_RECORD)).get("context")
        current = _dict(deepcopy(entry))
        current["predicted"] = scenario
        if unknown_context:
            _dict(_record(current["observed"])["conditions"])["context"] = context
        pair = _step_comparison(current)
        pair["context"] = context
        rows.append(pair)
    valid = (unknown_context and bounds and len(rows) == 2
             and all(row["status"] == "conditional" for row in rows)
             and sorted(_sort_key(row["context"]) for row in rows)
             == sorted(_sort_key(value) for value in _items(bounds)))
    observed_ms = _record(observed.get("step", _EMPTY_RECORD)).get("duration_ms")
    reasons: list[str] = [] if valid else ["context_endpoint_scenarios_not_comparable"]
    assumptions = list(_items(entry.get("assumptions", ())))
    result: Report = {
        "status": "conditional_range" if valid else "incomparable",
        "observed_ms": observed_ms, "predicted_ms": None,
        "signed_gap_ms": None, "absolute_gap_ms": None,
        "signed_gap_percent": None, "absolute_gap_percent": None,
        "formal_accuracy": "not_assessed", "scenarios": rows,
        "reasons": reasons,
        "assumptions": assumptions,
        "interpretation": "two_context_endpoint_predictions_not_a_proven_interior_latency_bound",
    }
    qualifiers: dict[str, list[ReportValue]] = {}
    for row in rows:
        for assumption in _items(row.get("assumptions", ())):
            qualifiers.setdefault(_text(assumption), []).append(row["context"])
        if row["status"] != "conditional":
            reasons.extend(
                f"Context {row['context']}: {reason}" for reason in _items(row.get("reasons", ())))
    for assumption, contexts in qualifiers.items():
        if assumption in assumptions:
            continue
        assumptions.append(
            assumption if len(contexts) == len(rows) else
            f"Context {', '.join(str(context) for context in contexts)}: {assumption}")
    if valid:
        for field in ("predicted_ms", "signed_gap_ms", "absolute_gap_ms",
                      "signed_gap_percent", "absolute_gap_percent"):
            values = [_number(row[field]) for row in rows]
            result[field.replace("_ms", "_range_ms").replace("_percent", "_range_percent")] = [
                min(values), max(values)]
    hashes = sorted({_text(_record(scenario.get("runtime", _EMPTY_RECORD)).get("package_content_sha256", "unknown"))
                     for scenario in _records(predicted["scenarios"])})
    result["scenario_runtime_hashes"] = hashes
    if len(hashes) > 1:
        assumptions.append(
            "Endpoint package hashes differ; the endpoint spread is not attributed solely to context.")
    return result


def _leaders(rows: Iterable[ReportRecord], top: int) -> list[ReportRecord]:
    ordered = list(rows)
    ordered.sort(key=lambda row: (
        -max(_number(value) for value in _items(row["duration_range_ms"])) if "duration_range_ms" in row
        else -_number(row["duration_ms"]), _text(row["name"])))
    return deepcopy(ordered[:top])


def _predicted_leaders(predicted: ReportRecord, top: int) -> list[ReportRecord]:
    raw_scenarios = predicted.get("scenarios")
    if not raw_scenarios:
        return _leaders(_records(predicted.get("groups", ())), top)
    scenarios = _items(raw_scenarios)
    by_key: dict[tuple[str, str | int | float | JsonNull | None], list[tuple[int, ReportRecord]]] = {}
    for index, scenario in enumerate(_records(scenarios)):
        for row in _records(scenario.get("groups", ())):
            by_key.setdefault((_text(row["name"]), _identifier(row.get("family"))), []).append((index, row))
    leaders: list[Report] = []
    for (name, family), members in by_key.items():
        values = [_number(row["duration_ms"]) for _, row in members]
        leaders.append({
            "name": name, "family": family, "duration_range_ms": [min(values), max(values)],
            "statistic": ("explicit_context_endpoint_predictions"
                          if len(members) == len(scenarios) else
                          "partial_context_predictions_missing_endpoint"),
            "boundary": "sum_of_isolated_device_programs", "scope": "declared_model_probe",
            "scenario_indices": [index for index, _ in members],
            "scenario_coverage": f"{len(members)}/{len(scenarios)}",
        })
    return _leaders(leaders, top)


def _coarse_family_comparisons(entry: ReportRecord, step: ReportRecord) -> list[Report]:
    """Explicit family associations retain native grouping and statistic changes.

    This diagnostic level intentionally permits unequal native/program counts.
    It cannot claim tensor-exact accuracy or price mixed wrapper activity as a
    physical link. Membership and every selected statistic remain in the row.
    """
    observed = {_text(row["name"]): row for row in _records(_record(entry["observed"]).get("family_groups", ()))}
    prediction = _record(entry.get("predicted", _EMPTY_RECORD))
    scenarios = _items(prediction.get("scenarios", [prediction]))
    results: list[Report] = []
    for binding in _records(entry.get("family_bindings", ())):
        left = observed.get(_text(binding["observed_group"]))
        assumptions = list(_items(binding["assumptions"]))
        row: Report = {
            "comparison_key": binding["id"], "comparison_level": "coarse_semantic_family",
            "status": "unavailable", "formal_accuracy": "not_assessed",
            "observed_ms": left.get("duration_ms") if left else None,
            "predicted_ms": None, "signed_gap_ms": None, "absolute_gap_ms": None,
            "observed": deepcopy(left), "predicted_groups": binding["predicted_groups"],
            "assumptions": assumptions,
        }
        members: list[Report] = []
        values: list[int | float | None] = []
        names = _items(binding["predicted_groups"])
        for scenario in _records(scenarios):
            selected = [group for group in _records(scenario.get("groups", ()))
                        if group["name"] in names]
            missing = {_text(name) for name in names} - {_text(group["name"]) for group in selected}
            duration = math.fsum(_number(group["duration_ms"]) for group in selected) if not missing else None
            values.append(duration)
            members.append({
                "context": _record(scenario.get("conditions", _EMPTY_RECORD)).get("context"),
                "duration_ms": duration,
                "missing_groups": sorted(missing), "groups": deepcopy(selected),
            })
        row["prediction_scenarios"] = members
        timed = [value for value in values if value is not None]
        if values and len(timed) == len(values):
            if len(values) == 1:
                row["predicted_ms"] = values[0]
            else:
                row["predicted_range_ms"] = [min(timed), max(timed)]
        if not left:
            row["reason"] = "observed_family_not_retained"
        elif any(value is None for value in values) or not values:
            row["reason"] = "predicted_family_members_not_retained"
        elif not left.get("comparable", True):
            row.update(status="incomparable", reason=left["reason"])
        elif step["status"] not in {"conditional", "conditional_range"}:
            row.update(status="incomparable", reason="parent_step_conditions_not_comparable")
        elif not binding.get("boundary_assumptions") or not left.get("statistic"):
            row.update(status="incomparable", reason="family_statistic_or_boundary_not_declared")
        else:
            assumptions.extend(_items(binding["boundary_assumptions"]))
            residuals = [gap(value, _number(left["duration_ms"])) for value in timed]
            if len(values) == 1:
                row.update(status="conditional", **residuals[0])
            else:
                row["status"] = "conditional_range"
                for field in residuals[0]:
                    observations = [_number(item[field]) for item in residuals if item[field] is not None]
                    key = field.replace("_ms", "_range_ms").replace("_percent", "_range_percent")
                    row[key] = ([min(observations), max(observations)]
                                if len(observations) == len(residuals) else None)
        results.append(row)
    return results


def _group_comparisons(entry: ReportRecord) -> list[Report]:
    """Pair only declared homogeneous group identities, never names alone."""
    observed: dict[str, ReportRecord] = {}
    predicted: dict[str, ReportRecord] = {}
    for side, output in ((entry["observed"], observed), (entry.get("predicted", _EMPTY_RECORD), predicted)):
        for group in _records(_record(side).get("groups", ())):
            key = group.get("comparison_key")
            if key is None:
                continue
            group_key = _text(key)
            if group_key in output:
                raise ValueError(f"duplicate_scoreboard_group_identity:{key}")
            output[group_key] = group
    rows: list[Report] = []
    for key in sorted(observed.keys() | predicted.keys()):
        left, right = observed.get(key), predicted.get(key)
        row: Report = {"comparison_key": key, "status": "unavailable",
               "observed": left, "predicted": right}
        if left and right:
            differences = _differences(left.get("identity"), right.get("identity"))
            if (_unknowns(left.get("identity"), "identity")
                    or _unknowns(right.get("identity"), "identity") or differences):
                row.update(status="incomparable", reason="group_contract_mismatch",
                           condition_differences=differences)
            elif not left.get("boundary") or left.get("boundary") != right.get("boundary"):
                row.update(status="incomparable", reason="group_boundary_mismatch")
            elif any(_unknowns(left.get(field), field)
                     or _unknowns(right.get(field), field)
                     or left[field] != right[field]
                     for field in ("statistic", "scope", "occurrences")):
                row.update(status="incomparable", reason="group_statistical_scope_mismatch")
            else:
                row.update(status="conditional",
                           **gap(_number(right["duration_ms"]), _number(left["duration_ms"])))
        rows.append(row)
    return rows


def _semantic_family_comparisons(entry: ReportRecord, step: ReportRecord) -> list[Report]:
    """Coarse declared family mappings are useful without tensor-exact claims."""
    comparisons: list[Report] = []
    for binding in _records(entry.get("semantic_family_comparisons", ())):
        assumptions = list(_items(binding["assumptions"]))
        row: Report = {"comparison_key": binding["id"], "comparison_level": "semantic_family",
               "status": "incomparable", "assumptions": assumptions,
               "formal_accuracy": "not_assessed"}
        selected: dict[str, list[ReportRecord]] = {}
        missing: list[str] = []
        for side in ("observed", "predicted"):
            names = _items(binding[side + "_groups"])
            candidates = _records(_record(entry.get(side, _EMPTY_RECORD)).get("groups", ()))
            groups = [item for item in candidates if item["name"] in names]
            if not names or len(groups) != len(names) or {_text(item["name"]) for item in groups} != {_text(name) for name in names}:
                missing.append(side)
                continue
            selected[side] = groups
            row[side] = {
                "groups": names, "duration_ms": math.fsum(_number(item["duration_ms"]) for item in groups),
                "occurrences": (sum(_number(item["occurrences"]) for item in groups)
                                if all(item.get("occurrences") is not None for item in groups)
                                else None),
                "boundaries": sorted({_text(item["boundary"]) for item in groups}),
                "scope": step.get("comparison_scope"),
            }
        if missing:
            row.update(status="unavailable", reason="family_groups_missing:" + ",".join(missing))
        elif step["status"] != "conditional":
            row["reason"] = "parent_step_conditions_not_comparable"
        elif any(item.get("aggregation") != "sum" or item.get("occurrences") is None
                 for groups in selected.values() for item in groups):
            row["reason"] = "family_requires_summed_activity_and_explicit_occurrences"
        elif _record(row["observed"])["occurrences"] != _record(row["predicted"])["occurrences"]:
            row["reason"] = "family_occurrence_count_mismatch"
        else:
            relation = _record(binding.get("boundary_relation", _EMPTY_RECORD))
            if (_record(row["observed"])["boundaries"] != [relation.get("observed")]
                    or _record(row["predicted"])["boundaries"] != [relation.get("predicted")]
                    or not relation.get("assumptions")):
                row["reason"] = "family_boundary_relation_not_declared"
            else:
                row.update(status="conditional", **gap(
                    _number(_record(row["predicted"])["duration_ms"]), _number(_record(row["observed"])["duration_ms"])))
                assumptions.extend(_items(relation["assumptions"]))
        comparisons.append(row)
    return comparisons


def model_scoreboard(entries: Iterable[ReportRecord], *, top: int = 5) -> Report:
    """Report actual coverage; never rank models or fill missing error with zero."""
    if top < 1:
        raise ValueError("scoreboard_top_must_be_positive")
    models: list[Report] = []
    references: list[Report] = []
    for entry in entries:
        comparison = _step_comparison(entry)
        comparison.update(step_fields(comparison))
        groups = (_group_comparisons(entry) + _semantic_family_comparisons(entry, comparison)
                  + _coarse_family_comparisons(entry, comparison))
        for group in groups:
            group.update(group_fields(group))
        groups.sort(key=lambda row: (
            row["status"] not in {"conditional", "conditional_range"},
            -_number(row.get("absolute_gap_ms") or max(_number(value) for value in _items(row.get("absolute_gap_range_ms") or [0]))),
            _text(row["comparison_key"])))
        destination = references if entry.get("role") == "reference" else models
        destination.append({
            "id": entry["id"], "label": entry.get("label", entry["id"]),
            "role": entry.get("role", "requested_model"),
            "observed": deepcopy(entry["observed"]),
            "predicted": deepcopy(entry.get("predicted", _EMPTY_RECORD)),
            "step_comparison": comparison,
            "observed_top": _leaders(_records(_record(entry["observed"]).get("groups", ())), top),
            "predicted_top": _predicted_leaders(_record(entry.get("predicted", _EMPTY_RECORD)), top),
            "group_comparisons": groups,
            "call_comparisons": [annotate_call(row) for row in _records(entry.get("call_comparisons", ()))],
            "sources": deepcopy(entry.get("sources", [])),
            "limitations": list(_items(entry.get("limitations", []))),
        })
    compared = [_record(row["step_comparison"]) for row in models
                if _record(row["step_comparison"])["status"] == "conditional"]
    ranged = sum(_record(row["step_comparison"])["status"] == "conditional_range" for row in models)
    return {
        "schema": "mindie-sim.model-scoreboard/1",
        "accuracy_policy": policy(),
        "models": models,
        "references": references,
        "coverage": {
            "models": len(models), "conditional_step_comparisons": len(compared) + ranged,
            "unavailable_or_incomparable": len(models) - len(compared) - ranged,
        },
        "descriptive_residuals": {
            "scope": "single_value_step_comparisons_only_not_model_ranking",
            "range_models_reported_separately": ranged,
            "signed_gap_ms": math.fsum(_number(row["signed_gap_ms"]) for row in compared) if compared else None,
            "absolute_gap_ms": math.fsum(_number(row["absolute_gap_ms"]) for row in compared) if compared else None,
        },
        "interpretation": {
            "accuracy": "descriptive_conditioned_comparison_not_heldout_validation",
            "cost_leaders": "activity_and_isolated_costs_are_not_additive_wall_span_components",
            "missing": "unavailable_is_not_zero_error_and_never_blocks_analytic_simulation",
        },
    }


def prediction_from_probe(
    probe: ReportRecord, *, conditions: ReportRecord, comparison_scope: str,
) -> Report:
    """Adapt the public convergence worker's actual graph and isolated ledger."""
    if probe.get("status") != "modeled":
        return {"status": probe.get("status", "unknown"), "conditions": conditions,
                "failure": deepcopy(probe), "unavailable_reasons": [
                    probe.get("error", probe.get("reason", "prediction_not_modeled"))]}
    raw_graph = probe.get("graph")
    graph = _record(raw_graph) if raw_graph else None
    identity = _record(probe.get("execution_identity", _EMPTY_RECORD))
    actual = _record(identity.get("conditions", _EMPTY_RECORD))
    issues = []
    if not identity:
        issues.append("prediction_execution_identity_not_retained")
    else:
        if identity.get("effective_case_key") != probe["effective_case_key"]:
            issues.append("prediction_execution_case_key_mismatch")
        if actual.get("parallel") != probe.get("parallel"):
            issues.append("prediction_execution_parallel_mismatch")
        issues.extend(f"prediction_label_mismatch:{item['field']}"
                      for item in _differences(conditions, actual))
    return {
        "status": "modeled",
        "conditions": deepcopy(actual), "claimed_conditions": deepcopy(conditions),
        "execution_identity": deepcopy(identity), "identity_issues": issues,
        "runtime": deepcopy(probe["runtime"]),
        "runtime_integrity": deepcopy(probe.get("runtime_integrity")),
        "assumptions": (
            ["Package sources changed during this probe; before/after hashes are retained."]
            if _record(probe.get("runtime_integrity", _EMPTY_RECORD)).get("status") == "changed" else []),
        "case_key": probe["effective_case_key"],
        "step": ({"duration_ms": graph["duration_ms"], "boundary": graph["boundary"],
                  "comparison_scope": comparison_scope, "statistic": "deterministic_prediction"}
                 if graph else None),
        "isolated_sum_ms": _record(probe["costs"])["operator_sum_ms"],
        "groups": [
            {"name": row["recipe"], "family": row["family"],
             "duration_ms": row["isolated_ms"], "occurrences": row["occurrences"],
             "boundary": "sum_of_isolated_device_programs",
             "statistic": "sum", "aggregation": "sum", "scope": "declared_model_probe"}
            for row in _records(_record(probe["costs"])["families"])
        ],
        "execution": ({key: graph[key] for key in ("live_tasks", "live_programs")}
                      if graph else {}),
        "unavailable_reasons": [] if graph else ["prediction_has_no_graph_span"],
    }


def render_markdown(report: ReportRecord) -> str:
    def number(value: ReportValue) -> str:
        return "unavailable" if value is None else f"{_number(value):.6f}"
    def interval(pair: ReportRecord, key: str) -> str:
        span = pair.get(key.replace("_ms", "_range_ms").replace("_percent", "_range_percent"))
        return " .. ".join(number(value) for value in _items(span)) if span else number(pair.get(key))
    def per_call_table(items: Iterable[ReportRecord], key: str) -> list[str]:
        values = [
            "", "Conditional per-call diagnostics are excluded from scored cohort acceptance.",
            "", "| Key | Observed us/call | Predicted us/call | Signed us/call | Absolute us/call | Conditional tier outcome / unavailable reason |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for item in items:
            tier = item.get("descriptive_tier")
            outcome = (_record(tier)["accuracy_status"] if tier else
                       item.get("per_call_ineligible_reason", "unscored"))
            values.append(
                f"| {item[key]} | "
                + " | ".join(number(item.get(field)) for field in (
                    "observed_per_call_us", "predicted_per_call_us",
                    "per_call_diff_us", "abs_error_per_call_us"))
                + f" | {outcome} |")
        return values
    lines = [
        "# Model timing scoreboard", "",
        "Descriptive comparisons only. Activity sums and isolated costs are not "
        "additive decompositions of a step span.", "",
        "Whole steps retain relative 15% tolerance. Homogeneous conditional calls use "
        "the shared observed-mean tiers: above 50 us, relative 15%; at or below 50 us, "
        "absolute 15 us. The small-call allowance does not establish measured launch "
        "overhead and never changes predicted time. References do not enter scored "
        "cohort acceptance.", "",
        "| Model | Observed step ms | Predicted graph ms | Signed gap ms | Absolute gap ms | Signed gap % | Absolute gap % | Status | Step 15% criterion |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in _records(report["models"]):
        pair = _record(row["step_comparison"])
        lines.append("| " + " | ".join([_text(row["label"])] + [
            interval(pair, key) for key in ("observed_ms", "predicted_ms",
                                         "signed_gap_ms", "absolute_gap_ms", "signed_gap_percent",
                                         "absolute_gap_percent")
        ] + [_text(pair["status"]), _text(pair.get("step_accuracy_status", "unscored"))]) + " |")
    if report.get("references"):
        lines.extend(["", "Reference captures below are not replacements for requested models."])
    for row in _records((*_items(report["models"]), *_items(report.get("references", [])))):
        pair = _record(row["step_comparison"])
        prefix = "Reference: " if row["role"] == "reference" else ""
        lines.extend(["", "## " + prefix + _text(row["label"]), ""])
        if row["role"] == "reference":
            lines.append(f"Observed step: {number(pair['observed_ms'])} ms; comparison {pair['status']}.")
        lines.extend(f"- {reason}" for reason in _items(pair.get("reasons", ())))
        lines.extend(f"- Assumption: {reason}" for reason in _items(pair.get("assumptions", ())))
        lines.extend(f"- Limitation: {reason}" for reason in _items(row["limitations"]))
        for side in ("observed", "predicted"):
            lines.extend(["", f"### {side.title()} cost leaders", "",
                          "| Group | ms | Statistic | Activity domain | Boundary / scope | Scenario coverage |",
                          "| --- | ---: | --- | --- | --- | --- |"])
            for item in _records(row[side + "_top"]):
                duration = (" .. ".join(number(value) for value in _items(item["duration_range_ms"]))
                            if "duration_range_ms" in item else number(item["duration_ms"]))
                lines.append(f"| {item['name']} | {duration} | "
                             f"{item.get('statistic', 'unspecified')} | "
                             f"{item.get('activity_domain', 'as_declared')} | "
                             f"{item.get('boundary', '')} / {item.get('scope', '')} | "
                             f"{item.get('scenario_coverage', 'not_scenario_based')} |")
            if not row[side + "_top"]:
                lines.append("| unavailable | unavailable | | | | |")
        if row["group_comparisons"]:
            lines.extend(["", "### Explicit group comparisons", "",
                          "| Key | Observed ms | Predicted ms | Signed gap ms | Absolute gap ms | Status / reason |",
                          "| --- | ---: | ---: | ---: | ---: | --- |"])
            for item in _records(row["group_comparisons"]):
                values: Report = {
                    **item,
                    "observed_ms": item.get("observed_ms", _record(item.get("observed") or _EMPTY_RECORD).get("duration_ms")),
                    "predicted_ms": item.get("predicted_ms", _record(item.get("predicted") or _EMPTY_RECORD).get("duration_ms")),
                }
                lines.append(
                    f"| {item['comparison_key']} | "
                    + " | ".join(interval(values, key) for key in (
                        "observed_ms", "predicted_ms", "signed_gap_ms", "absolute_gap_ms"))
                    + f" | {item['status']} {item.get('reason', '')} |")
            lines.append("")
            assumptions: dict[str, list[str]] = {}
            for item in _records(row["group_comparisons"]):
                for value in _items(item.get("assumptions", ())):
                    assumptions.setdefault(_text(value), []).append(_text(item["comparison_key"]))
            lines.extend(f"- {', '.join(keys)} assumption: {value}"
                         for value, keys in assumptions.items())
            lines.extend(per_call_table(_records(row["group_comparisons"]), "comparison_key"))
        else:
            lines.extend(["", "No homogeneous observed/predicted group pair is declared; "
                          "cost-leader names alone do not establish equal work."])
        if row["call_comparisons"]:
            lines.extend(["", "### Descriptor-conditioned calls and capture totals", "",
                          "These are native-family activity populations over the mixed capture, "
                          "not a reconstructed model step. Descriptor-conditioned predictions "
                          "use the actual retained occurrence count only for cumulative activity.",
                          "", "| Family | Calls | Observed mean / P50 ms | Predicted single / weighted mean ms | Observed cumulative ms | Predicted cumulative ms | Signed / absolute cumulative gap ms | Status |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
            for item in _records(row["call_comparisons"]):
                error = _record(item.get("sum_error") or _EMPTY_RECORD)
                lines.append(
                    f"| {item['family']} | {item['occurrences']} | "
                    f"{number(item['observed_mean_ms'])} / {number(item.get('observed_p50_ms'))} | "
                    f"{number(item.get('predicted_weighted_mean_ms'))} | "
                    f"{number(item['observed_sum_ms'])} | {number(item.get('predicted_sum_ms'))} | "
                    f"{number(error.get('signed_gap_ms'))} / "
                    f"{number(error.get('absolute_gap_ms'))} | {item['status']} |")
            lines.append("")
            for item in _records(row["call_comparisons"]):
                lines.append(f"- {item['family']}: {item['assumption']}")
                if item.get("descriptor_absolute_residual_sum_ms") is not None:
                    lines.append(
                        f"- {item['family']} sum of absolute residuals across descriptor "
                        f"populations: {number(item['descriptor_absolute_residual_sum_ms'])} ms; "
                        "this also exposes cancellation within the cumulative family total.")
                if item.get("semantic_reference_ms") is not None:
                    lines.append(
                        f"- {item['family']} complete semantic reference: "
                        f"{number(item['semantic_reference_ms'])} ms; its native launch stage "
                        "is unresolved, so it is not multiplied by launch count.")
            lines.extend(per_call_table(_records(row["call_comparisons"]), "family"))
        for scenario in _records(_record(row["predicted"]).get("scenarios", ())):
            context = _record(scenario["conditions"])["context"]
            lines.extend(["", f"### Predicted context {context} cost leaders", "",
                          "| Group | Isolated sum ms | Occurrences |",
                          "| --- | ---: | ---: |"])
            for item in _leaders(_records(scenario.get("groups", ())), 5):
                lines.append(f"| {item['name']} | {number(item['duration_ms'])} | "
                             f"{item['occurrences']} |")
        audit_value = _record(row["observed"]).get("communication_audit")
        if audit_value:
            audit = _record(audit_value)
            lines.extend(["", "### Communication activity overlap audit", "",
                          "| Export domain | Raw events | Activity sum ms | Interval union ms |",
                          "| --- | ---: | ---: | ---: |"])
            for key in ("native_communication", "aicpu_activity"):
                item = _record(audit[key])
                lines.append(f"| {key} | {item['raw_events']} | "
                             f"{number(item['raw_activity_sum_ms'])} | "
                             f"{number(item['interval_union_ms'])} |")
            overlap = _record(audit["overlap"])
            lines.extend(["", f"Cross-domain intersection: "
                          f"{number(overlap['native_aicpu_intersection_ms'])} ms; "
                          f"either-domain union: {number(overlap['either_domain_interval_union_ms'])} ms.",
                          "", _text(_record(audit["duplicate_identity_audit"])["identity_limit"]),
                          "No event was removed. Wait columns remain separate from duration; "
                          "AICPU activities are not additional physical link work."])
    return "\n".join(lines) + "\n"


def _read_json(path: Path | str) -> PlainJsonValue:
    path = Path(path)
    if path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("native_scoreboard_metadata_exceeds_50_mib")
    return plain_json_value(decode_json(path.read_text(encoding="utf-8")))


class _ScoreboardArguments(argparse.Namespace):
    comparison: Path
    inventory: Path | None
    captures: Path | None
    captures_manifest: Path | None
    ledger: Path | None
    records: Path | None
    record_dispositions: Path | None
    record_sources: Path | None
    source_registry: Path | None
    captures_index: Path | None
    source_edges: Path | None
    label: str | None
    output: Path | None
    markdown: Path | None


def main(
    argv: Sequence[str] | None = None, *, prog: str = 'python -m mindie_agent.sim.observations.scoreboard',
) -> int:
    """Publish one independent native comparison slice as JSON and markdown."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=("Project a profiler native comparison (formal/diagnostic "
                     "tolerance plus source coverage) into the sim scoreboard."))
    parser.add_argument(
        "comparison", type=Path, help="mindie-profiler-native-comparison/1 JSON")
    parser.add_argument("--inventory", type=Path, help="Operator-ledger inventory summary JSON")
    parser.add_argument("--captures", type=Path, help="capture recovery summary JSON")
    parser.add_argument("--captures-manifest", type=Path,
                        help="Capture manifest JSON (resolved runtime versions)")
    parser.add_argument("--ledger", type=Path, help="Operator-identity mapping CSV")
    parser.add_argument("--records", type=Path, help="Capture recovery metadata CSV")
    parser.add_argument("--record-dispositions", type=Path,
                        help="Capture record-disposition CSV")
    parser.add_argument("--record-sources", type=Path,
                        help="Capture record-sources CSV")
    parser.add_argument("--source-registry", type=Path,
                        help="Source registry CSV")
    parser.add_argument("--captures-index", type=Path,
                        help="Capture index CSV")
    parser.add_argument("--source-edges", type=Path,
                        help="declared item -> source_id/path edge JSON")
    parser.add_argument("--label", help="campaign label retained in the report")
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = _ScoreboardArguments()
    parser.parse_args(argv, namespace=args)
    comparison = _read_json(args.comparison)
    source_edges = _read_json(args.source_edges) if args.source_edges is not None else None
    source: dict[str, str | int] = source_identity(args.comparison)
    if not isinstance(comparison, dict):
        raise ValueError("native_comparison_requires_object")
    review = native_comparison_scoreboard(
        comparison,
        inventory=args.inventory, captures=args.captures,
        ledger=args.ledger, records=args.records,
        captures_manifest=args.captures_manifest,
        record_dispositions=args.record_dispositions,
        record_sources=args.record_sources,
        source_registry=args.source_registry,
        captures_index=args.captures_index,
        source_edges=source_edges,
        label=args.label, source=source)
    text = json.dumps(review, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.markdown:
        args.markdown.write_text(
            render_native_comparison_markdown(review), encoding="utf-8")
    return {"failed": 3, "incomplete": 4, "conditional": 4,
            "empty": 5}.get(_text(review["status"]), 0)


if __name__ == "__main__":
    raise SystemExit(main())
