# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public structural coverage separate from prediction accuracy.

[Role] Carry declared omissions, inventory and comparison coverage to prediction reports.
[Invariants] Partial costs cover modeled components. Missing measurements never gate execution.
[Timeouts & Locks] Bounded input reads. No waits or locks.
[Side-Effect Policy] Returns new JSON-ready coverage records.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Protocol, TypedDict

from mindie_agent.sim.schema.json_wire import JsonValue
from mindie_agent.sim.schema.model_types import ModelCoverageReport

from .inventory import (
    INVENTORY_SCHEMA,
    MAX_IDENTITY_FILE_BYTES,
    MAX_INVENTORY_ROWS,
    MAX_METADATA_BYTES,
    _field_length,
    _Report,
    _ReportValue,
    inventory_coverage,
    source_identity,
)
from .inventory import (
    _a5_record_recovery as _a5_record_recovery,
)
from .inventory import (
    _csv_records as _csv_records,
)
from .inventory import (
    _int_field as _int_field,
)
from .inventory import (
    _ledger_identity as _ledger_identity,
)
from .inventory import (
    _read_object as _read_object,
)
from .linkage import (
    _declared_source_edges as _declared_source_edges,
)
from .linkage import (
    _edge_list as _edge_list,
)
from .linkage import (
    _json_list as _json_list,
)
from .linkage import (
    _mapping,
    record_linkage,
)
from .linkage import (
    _path_key as _path_key,
)

COMPARISON_COVERAGE_SCHEMA = "mindie-sim.comparison-coverage/1"


class _CoverageModel(Protocol):
    @property
    def coverage(self) -> ModelCoverageReport: ...


class _ModelCoverage(TypedDict):
    model_coverage: str
    unmodeled_features: list[JsonValue]
    degraded_submodules: list[JsonValue]
    prediction_scope: str


def _prediction_scope(coverage: str) -> str:
    if coverage == "complete":
        return "declared_model_structure"
    if coverage == "partial":
        return "known_components_with_declared_degradations"
    return "unverified_model_structure"


def model_coverage(model: _CoverageModel) -> _ModelCoverage:
    report = model.coverage
    coverage = report.status
    return {
        "model_coverage": coverage,
        "unmodeled_features": list(report.unmodeled_features),
        "degraded_submodules": list(report.degraded_submodules),
        "prediction_scope": _prediction_scope(coverage),
    }


def _combined_features(values: Iterable[JsonValue]) -> list[JsonValue]:
    unique: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"expected coverage feature label string, got '{type(value).__name__}'")
        unique.add(value)
    return list(sorted(unique))


def combine_coverage(models: Iterable[_CoverageModel]) -> _ModelCoverage:
    reports = [model_coverage(model) for model in models]
    statuses = [report["model_coverage"] for report in reports]
    if "partial" in statuses:
        coverage = "partial"
    elif statuses and all(status == "complete" for status in statuses):
        coverage = "complete"
    else:
        coverage = "unknown"
    return {
        "model_coverage": coverage,
        "unmodeled_features": _combined_features(gap for report in reports for gap in report["unmodeled_features"]),
        "degraded_submodules": _combined_features(gap for report in reports for gap in report["degraded_submodules"]),
        "prediction_scope": _prediction_scope(coverage),
    }


def comparison_coverage(
    inventory: Mapping[str, _ReportValue], acceptance: Mapping[str, _ReportValue], *,
    linkage: Mapping[str, _ReportValue] | None = None,
) -> _Report:
    """Keep the comparison denominator distinct from the 7337-ledger inventory."""
    if not isinstance(inventory, Mapping) or not isinstance(acceptance, Mapping):
        raise ValueError("comparison_coverage_requires_inventory_and_acceptance")
    ledger = inventory.get("ledger")
    counts = acceptance.get("counts")
    if not isinstance(ledger, Mapping) or not isinstance(counts, Mapping):
        raise ValueError("comparison_coverage_inputs_are_incomplete")
    total = ledger.get("total_records")
    a5_event_captures = ledger.get("legacy_a5_unique_event_captures")
    if a5_event_captures is None:
        a5_event_captures = ledger.get("a5_unique_event_captures")
    linkage_comparison = _mapping(linkage["comparison"]) if linkage is not None else {}
    linkage_evidence = _mapping(linkage["independent_evidence"]) if linkage is not None else {}
    return {
        "schema": COMPARISON_COVERAGE_SCHEMA,
        "ledger_records": total,
        "ledger_a5_records": ledger.get("a5_scope_records"),
        "ledger_captures_total": ledger.get("captures_total"),
        "ledger_a5_capture_count": ledger.get("a5_capture_count"),
        "ledger_a5_event_captures": a5_event_captures,
        "ledger_a5_event_capture_status": "unavailable" if a5_event_captures is None else "available",
        "comparison": {
            "paired_items": counts.get("paired_items"),
            "duration_denominator_items": counts.get("duration_denominator_items"),
            "work_only": counts.get("work_only"),
            "within": counts.get("within"),
            "outside": counts.get("outside"),
            "observation_samples": counts.get("observation_samples"),
            "unpaired_observations": counts.get("unpaired_observations"),
            "unpaired_predictions": counts.get("unpaired_predictions"),
            "ambiguous": counts.get("ambiguous"),
            "condition_gap_items_in_denominator": counts.get(
                "condition_gap_items_in_denominator"),
            "source_status": acceptance.get("source_status"),
            "partial_coverage": acceptance.get("partial_coverage"),
            "truncated": acceptance.get("truncated"),
        },
        "source_coverage": {
            "source_status": acceptance.get("source_status"),
            "partial_coverage": acceptance.get("partial_coverage"),
            "truncated": acceptance.get("truncated"),
            "window": acceptance.get("window"),
            "window_count": _field_length(acceptance.get("windows")),
            "source_identity": acceptance.get("source_identity"),
            "observation_counts": acceptance.get("observation_counts"),
        },
        "inventory_linkage": (
            {
                "status": linkage["status"],
                "record_match_scope": "ledger_identity_link_only_not_call_certification",
                "paired_items": linkage_comparison["paired_items"],
                "matched_items": linkage_comparison["matched_items"],
                "unmatched_items": linkage_comparison["unmatched_items"],
                "conflict_items": linkage_comparison["conflict_items"],
                "matched_inventory_records": linkage_evidence[
                    "matched_audit_records"],
                "independent_capture_count": linkage_evidence[
                    "independent_capture_count"],
                "independent_source_set_count": linkage_evidence[
                    "independent_source_set_count"],
                "duplicate_reference_records": linkage_evidence[
                    "duplicate_reference_records"],
                "derived_records": linkage_evidence["derived_records"],
                "precision_denominator_paired_items": linkage_evidence[
                    "precision_denominator_paired_items"],
                "duration_denominator_items": linkage_evidence[
                    "duration_denominator_items"],
                "paired_items_retained": linkage_evidence[
                    "paired_items_retained"],
                "work_only_items_retained": linkage_evidence[
                    "work_only_items_retained"],
                "record_match_changes_precision_denominator": False,
            }
            if linkage is not None else {
                "status": "not_declared",
                "reason": "record_dispositions_not_supplied",
                "matched_inventory_records": 0,
            }),
        "validated_fraction_of_ledger": None,
        "ledger_records_not_claimed_by_this_slice": total,
        "statement": (
            "This independent native slice validates only its duration-scored "
            "paired items under the source formal status and coverage. Work-only "
            "ABI pairs are retained as associations but add no duration verdict. "
            "Record matching is identity linkage, not per-call certification; it "
            "is not a 7337-record, duplicate-collapsed or heldout accuracy "
            "fraction."),
    }


__all__ = [
    "COMPARISON_COVERAGE_SCHEMA",
    "Counter",
    "INVENTORY_SCHEMA",
    "MAX_IDENTITY_FILE_BYTES",
    "MAX_INVENTORY_ROWS",
    "MAX_METADATA_BYTES",
    "Mapping",
    "Path",
    "annotations",
    "combine_coverage",
    "comparison_coverage",
    "csv",
    "inventory_coverage",
    "json",
    "model_coverage",
    "os",
    "record_linkage",
    "sha256",
    "source_identity",
]
