# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit-workload A/B C7 profile comparison and provenance verification (compare_evidence).

[Role]
  Internal cohesive submodule of ``mindie_profiler`` supporting explicit-workload a/b c7 profile comparison and provenance verification.
[Invariants]
  Preserves deterministic schemas, explicit Missing/None semantics, and zero hidden state.
[Timeouts & Locks]
  Inherits caller query/scan budgets; acquires no module-level locks.
[Side-Effect Policy]
  Pure in-memory transforms or bounded read-only source access unless explicitly invoked to write output.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Any

from mindie_agent.profiler.analyze.classify import EVENT_BLOCKS

from .compare_clock import (
    _P50_REL_TOL,
    COMPARISON_SCHEMA,
    _block_row_evidence,
    _dedupe,
    _layer_identity,
    _lim,
    _row_map,
    _structure_parts,
)
from .compare_metric import metric as _metric
from .compare_metric import num as _num

_ACCOUNTING_TOLERANCE_MS = 1e-6
_NS_PER_MS = 1_000_000
_ACCOUNTING_PAIRS = (
    ("device_busy_union_ms", "observed_event_span_ms"),
    ("busy_union_ms", "wall_ms"),
)


def _validate_accounting_conservation(report: Mapping[str, Any], side: str) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    def check(row: Mapping[str, Any], scope: str, rank_id: Any, step: Any, suffix: str) -> None:
        exposed_field = f"exposed_comm_ms{suffix}"
        exposed = row.get(exposed_field)

        def record(kind: str, field: str, busy: Any, span: Any) -> None:
            violations.append(_lim(
                "accounting_invariant_violated",
                f"{side} {scope} (rank={rank_id}, step={step}): {field} {kind}",
                details={"side": side, "scope": scope, "rank_id": rank_id, "step": step,
                         "busy_ms": busy, "span_ms": span, "exposed_comm_ms": exposed,
                         "violation": kind},
            ))

        def measurement(value: Any, field: str, busy: Any, span: Any) -> int | float | None:
            if type(value) not in (int, float):
                return None
            if type(value) is float and not math.isfinite(value):
                record("non_finite", field, busy, span)
                return None
            if value < 0:
                record("negative", field, busy, span)
                return None
            return value

        primary = tuple(row.get(f"{field}{suffix}") for field in _ACCOUNTING_PAIRS[0])
        legacy = tuple(row.get(f"{field}{suffix}") for field in _ACCOUNTING_PAIRS[1])
        exposed_value = measurement(exposed, exposed_field, *(primary if primary[0] is not None else legacy))
        for (busy_key, span_key), (busy, span) in zip(_ACCOUNTING_PAIRS, (primary, legacy), strict=True):
            busy_field, span_field = f"{busy_key}{suffix}", f"{span_key}{suffix}"
            busy_value = measurement(busy, busy_field, busy, span)
            span_value = measurement(span, span_field, busy, span)
            if busy_value is None:
                continue
            if span_value is not None and busy_value > span_value + _ACCOUNTING_TOLERANCE_MS:
                record("busy_exceeds_span", busy_field, busy, span)
            if exposed_value is not None and exposed_value > busy_value + _ACCOUNTING_TOLERANCE_MS:
                record("exposed_comm_exceeds_busy", exposed_field, busy, span)

    accounting = report.get("step_accounting")
    if isinstance(accounting, Mapping):
        check(accounting, "step_accounting", None, None, "_p50")
        by_rank = accounting.get("by_rank")
        rank_rows: Iterable[tuple[Any, Any]]
        match by_rank:
            case Mapping():
                rank_rows = by_rank.items()
            case str() | bytes():
                rank_rows = ()
            case Sequence():
                rank_rows = ((row.get("rank_id"), row) for row in by_rank if isinstance(row, Mapping))
            case _:
                rank_rows = ()
        for rank_id, rank_row in rank_rows:
            if isinstance(rank_row, Mapping):
                for suffix in ("_p50", ""):
                    check(rank_row, "step_accounting.by_rank", rank_id, rank_row.get("step"), suffix)

    windows = report.get("window_accounting")
    window_rows: Sequence[Any]
    match windows:
        case Mapping():
            window_rows = (windows,)
        case str() | bytes():
            window_rows = ()
        case Sequence():
            window_rows = windows
        case _:
            window_rows = ()
    for row in window_rows:
        if isinstance(row, Mapping):
            rank_id, step = row.get("rank_id"), row.get("step")
            check(row, "window_accounting", rank_id, step, "")
            projected = row.get("projected_accounting")
            if isinstance(projected, Mapping):
                check(projected, "window_accounting.projected_accounting", rank_id, step, "")
    return violations


def _block_share_evidence(
    rows: Mapping[tuple[int, str], Mapping[str, Any]],
    keys: Iterable[tuple[int, str]],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    denominators: list[float] = []
    shares: dict[str, list[float]] = {block: [] for block in EVENT_BLOCKS}
    recorded: dict[str, list[float]] = {block: [] for block in EVENT_BLOCKS}
    missing: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for key in keys:
        evidence = _block_row_evidence(rows[key])
        record = {"step": key[0], "rank_id": key[1], **evidence}
        records.append(record)
        if not evidence["complete"]:
            if evidence["missing_blocks"]:
                missing.append({
                    "step": key[0], "rank_id": key[1],
                    "blocks": list(evidence["missing_blocks"]),
                })
            if evidence["invalid_blocks"]:
                invalid.append({
                    "step": key[0], "rank_id": key[1],
                    "blocks": list(evidence["invalid_blocks"]),
                })
            continue
        if evidence["denominator"] is not None:
            denominators.append(evidence["denominator"])
        for block in EVENT_BLOCKS:
            value = evidence["shares"].get(block)
            if value is not None:
                shares[block].append(value)
            observed = evidence["recorded_shares"].get(block)
            if observed is not None:
                recorded[block].append(observed)
                recomputed = evidence["shares"].get(block)
                if recomputed is not None:
                    allowed = max(_P50_REL_TOL, _P50_REL_TOL * max(abs(observed), abs(recomputed)))
                    if abs(observed - recomputed) > allowed:
                        conflicts.append({
                            "step": key[0], "rank_id": key[1], "block": block,
                            "recorded": observed, "recomputed": recomputed,
                        })
    return {
        "complete": not missing and not invalid,
        "records": records,
        "denominators": denominators,
        "shares": shares,
        "recorded_shares": recorded,
        "missing": missing,
        "invalid": invalid,
        "row_conflicts": conflicts,
    }

def _block_values(rows: Mapping[tuple[int, str], Mapping[str, Any]],
                  keys: Iterable[tuple[int, str]], block: str,
                  field: str) -> tuple[list[float], list[tuple[int, str]]]:
    values: list[float] = []
    missing: list[tuple[int, str]] = []
    for key in keys:
        mapping = _row_map(rows[key], field)
        value = _num(mapping.get(block)) if isinstance(mapping, Mapping) else None
        if value is None:
            missing.append(key)
        else:
            values.append(value)
    return values, missing

def _local_step_accounting(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    accounting = summary.get("step_accounting")
    if not isinstance(accounting, Mapping):
        return None
    keys = (
        "steady_steps", "observed_steps", "rank_scope", "observed_event_span_ms_p50",
        "device_busy_union_ms_p50", "device_activity_sum_ms_p50", "exposed_comm_ms_p50",
        "device_uncovered_ms_p50", "total_cost_ms_p50", "underfeed_bubble_ratio",
        "aicpu_exposed_ratio", "coverage_ratio_p50",
    )
    return {"status": "local_only", **{key: accounting.get(key) for key in keys}}

def _local_semantic_blocks(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = summary.get("semantic_block_breakdown")
    if not isinstance(raw, list):
        return []
    keys = (
        "block", "busy_union_ms_p50", "share_of_busy_pct", "share_denominator",
        "share_denominator_ms_p50", "event_count", "mapping_rule", "basis",
    )
    return [
        {key: row.get(key) for key in keys}
        for row in raw if isinstance(row, Mapping)
    ]

def _observation_draft(
    b_rows: Mapping[tuple[int, str], Mapping[str, Any]] | None,
    c_rows: Mapping[tuple[int, str], Mapping[str, Any]] | None,
    common_steps: Iterable[int],
    common_ranks: Iterable[str],
    missing: Iterable[tuple[int, str]],
    hard_reasons: Sequence[str],
) -> list[dict[str, Any]]:
    """Mark every readable row before any comparison qualification return."""

    step_set, rank_set = set(common_steps), set(common_ranks)
    expected = {(step, rank) for step in step_set for rank in rank_set}
    records: list[dict[str, Any]] = []
    for side, rows, peer in (
        ("baseline", b_rows, c_rows),
        ("candidate", c_rows, b_rows),
    ):
        if not isinstance(rows, Mapping):
            continue
        for (step, rank), row in sorted(rows.items()):
            key = (step, rank)
            if step not in step_set:
                status, reason = "outside_scope", "step_outside_common_boundary"
            elif rank not in rank_set:
                status, reason = "outside_scope", "rank_outside_common_scope"
            elif key in expected:
                if not isinstance(peer, Mapping):
                    status, reason = "one_sided", "peer_window_accounting_unavailable"
                elif key not in peer:
                    status, reason = "one_sided", "missing_in_peer"
                elif hard_reasons:
                    status, reason = "excluded", hard_reasons[0]
                else:
                    status, reason = "paired", None
            else:
                status, reason = "outside_scope", "outside_common_step_rank_boundary"
            records.append({
                "side": side,
                "step": step,
                "rank_id": rank,
                "status": status,
                "reason": reason,
                "source": row.get("source"),
                "row": dict(row),
            })
    return records

def _excluded_observations(
    b_rows: Mapping[tuple[int, str], Mapping[str, Any]],
    c_rows: Mapping[tuple[int, str], Mapping[str, Any]],
    common_steps: Iterable[int],
    common_ranks: Iterable[str],
) -> list[dict[str, Any]]:
    step_set, rank_set = set(common_steps), set(common_ranks)
    records: list[dict[str, Any]] = []
    for side, rows in (("baseline", b_rows), ("candidate", c_rows)):
        for (step, rank), row in sorted(rows.items()):
            if step in step_set and rank in rank_set:
                continue
            if step not in step_set:
                reason = "step_outside_common_boundary"
            elif rank not in rank_set:
                reason = "rank_outside_common_scope"
            else:
                reason = "outside_common_step_rank_boundary"
            records.append({
                "side": side,
                "step": step,
                "rank_id": rank,
                "reason": reason,
                "source": row.get("source"),
                "row": dict(row),
            })
    return records

def _semantic_blocks_payload(block_results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "comparable" if block_results and all(
            entry["status"] == "compared" and entry.get("share_integrity") != "failed"
            for entry in block_results
        ) else "comparable_with_limitations" if block_results else "not_comparable",
        "blocks": block_results,
    }

def _not_comparable(matching: Mapping[str, Any], applicability: Mapping[str, Any],
                    reasons: list[dict[str, Any]], limitations: list[dict[str, Any]],
                    reuse: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": COMPARISON_SCHEMA,
        "status": "not_comparable",
        "comparable": False,
        "partial": False,
        "reasons": reasons,
        "limitations": _dedupe([*limitations, *reasons]),
        "matching": dict(matching),
        "applicability": dict(applicability),
        "structural_reuse": dict(reuse) if reuse is not None else None,
        "step_accounting": None,
        "semantic_blocks": None,
        "hierarchy": None,
        "unpaired_observations": [],
        "excluded_observations": [],
        "observation_rows": [],
        "local_step_accounting": None,
        "local_semantic_blocks": None,
    }

def _hierarchy(baseline: Mapping[str, Any], candidate: Mapping[str, Any],
               reuse: Mapping[str, Any]) -> dict[str, Any]:
    if not reuse.get("allowed"):
        status = "not_available" if reuse.get("status") == "not_available" else "not_comparable"
        return {
            "status": status,
            "layers": [],
            "baseline_source_content": reuse.get("baseline_source_content"),
            "candidate_source_content": reuse.get("candidate_source_content"),
            "limitations": [_lim(
                "structure_evidence_unavailable" if status == "not_available" else "structure_reuse_not_established",
                "no layer conclusion is possible without verified event-shape and layer identity evidence",
                details={"reason_codes": list(reuse.get("reason_codes", []))},
            )],
        }
    _, b_layers = _structure_parts(baseline)
    _, c_layers = _structure_parts(candidate)
    assert b_layers is not None and c_layers is not None
    b_map = {(layer_id, ordinal): layer for layer in b_layers
             for layer_id, ordinal, _ in [_layer_identity(layer)] if layer_id is not None and ordinal is not None}
    c_map = {(layer_id, ordinal): layer for layer in c_layers
             for layer_id, ordinal, _ in [_layer_identity(layer)] if layer_id is not None and ordinal is not None}
    results: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    for key in sorted(b_map):
        b_layer, c_layer = b_map[key], c_map.get(key)
        name = _layer_identity(b_layer)[2] or key[0]
        if c_layer is None:
            limits.append(_lim("layer_missing_in_candidate", f"layer {key!r} has no counterpart",
                               details={"layer_id": key[0], "ordinal": key[1]}))
            results.append({"layer": name, "layer_id": key[0], "ordinal": key[1],
                            "status": "not_comparable", "reason": "layer_missing_in_candidate"})
            continue
        b_metrics = b_layer.get("metrics") if isinstance(b_layer.get("metrics"), Mapping) else b_layer
        c_metrics = c_layer.get("metrics") if isinstance(c_layer.get("metrics"), Mapping) else c_layer
        metric_results = {
            metric: _metric("ms", b_metrics.get(metric), c_metrics.get(metric))
            for metric in ("busy_union_ms_p50", "wall_ms_p50", "device_uncovered_ms_p50")
        }
        compared = all(item["status"] == "compared" for item in metric_results.values())
        results.append({
            "layer": name,
            "layer_id": key[0],
            "ordinal": key[1],
            "status": "compared" if compared else "not_comparable",
            "match_basis": "event_sequence_shape+layer_id+ordinal",
            "metrics": metric_results,
        })
        if not compared:
            limits.append(_lim("layer_metric_missing", f"layer {key!r} has a missing metric"))
    return {
        "status": "comparable" if results and all(item["status"] == "compared" for item in results)
        and not limits else "comparable_with_limitations" if any(
            item["status"] == "compared" for item in results
        ) else "not_comparable",
        "layers": results,
        "baseline_source_content": reuse.get("baseline_source_content"),
        "candidate_source_content": reuse.get("candidate_source_content"),
        "limitations": limits,
    }


def window_basis(report: Mapping[str, Any]) -> str | None:
    declared = report.get("comparison_window_basis")
    if declared in ("whole_capture", "explicit_steps", "request_overlap"):
        return declared
    provenance = report.get("window_provenance")
    if isinstance(provenance, Mapping) and (basis := auto_window_basis(provenance)):
        return basis
    rows = report.get("window_accounting")
    if isinstance(rows, list) and rows and all(isinstance(row, Mapping) and row.get("step") is None for row in rows):
        return "whole_capture"
    return None


def auto_window_basis(provenance: Mapping[str, Any]) -> str | None:
    basis = provenance.get("selection_basis")
    source = provenance.get("source_table")
    if basis in ("inferred_cadence", "measured_forward", "mixed_rank_local_windows", "request_overlap"):
        return "mixed_rank_local_windows" if provenance.get("missing_forward_ranks") else basis
    if basis in ("full_range", "whole_capture"):
        return "whole_capture"
    if str(basis).startswith("kernel_cadence") or str(source).startswith("kernel_cadence"):
        return "inferred_cadence"
    if basis == "native_steps" or str(basis).startswith("native_step_auto_") or source in (
        "STEP_TIME", "ProfilerStep#", "step_trace_time.csv",
    ):
        return "native_steps"
    return None


def _primary_intervals(report: Mapping[str, Any]) -> dict[str, list[float]]:
    """Sections manage reader budgets. Only consecutive primary starts are interval samples."""
    provenance, rows = report.get("window_provenance"), report.get("window_accounting")
    if not isinstance(provenance, Mapping) or not isinstance(rows, list) or not rows:
        return {}
    starts = provenance.get("primary_starts_ns")
    if (not isinstance(starts, list) or len(starts) < 2 or any(type(t) is not int for t in starts)
            or any(a >= b for a, b in pairwise(starts)) or not isinstance(rows[0], Mapping)):
        return {}
    rank = rows[0].get("rank_id")
    if not isinstance(rank, str):
        return {}
    bounds = set(starts)
    cursor = starts[0]
    for row in rows:
        if (not isinstance(row, Mapping) or row.get("rank_id") != rank or row.get("step") is not None
                or row.get("window_start_ns") != cursor):
            return {}
        end = row.get("window_end_ns")
        if type(end) is not int or end <= cursor or end not in bounds:
            return {}
        cursor = end
    if cursor != starts[-1]:
        return {}
    return {rank: [(b - a) / _NS_PER_MS for a, b in pairwise(starts)]}


def observed_quantities(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return independently measured device-window and request distributions."""
    from .compare_metric import observed_distribution

    evidence = report.get("capture_evidence")
    archive = evidence if isinstance(evidence, Mapping) else {}
    requests = archive.get("requests", [])
    rows = report.get("window_accounting")
    basis = window_basis(report)
    if basis == "request_overlap":
        spans = _primary_intervals(report)
    else:
        spans = defaultdict(list)
        for row in rows if isinstance(rows, list) else ():
            if isinstance(row, Mapping):
                span = row.get("observed_event_span_ms", row.get("wall_ms"))
                spans[str(row.get("rank_id"))].append(span)
    return {
        "device_window_basis": basis,
        "device_window_span_ms": observed_distribution(
            span for samples in spans.values() for span in samples
        ) if basis != "whole_capture" else None,
        "device_window_span_ms_by_rank": {
            rank: observed_distribution(samples) for rank, samples in sorted(spans.items())
        } if basis != "whole_capture" else {},
        "whole_capture_device_span_ms_by_rank": {
            rank: observed_distribution(samples) for rank, samples in sorted(spans.items())
        } if basis == "whole_capture" else {},
        "request_tpot_ms": observed_distribution(_profiled_tpot(requests)),
        "capture_elapsed_s": archive.get("elapsed_s"),
        "layer_attribution": "unmeasured" if report.get("structure") is None else "structure_present",
    }



def _profiled_tpot(batches: object) -> Iterable[object]:
    if not isinstance(batches, (tuple, list)):
        raise ValueError("capture_evidence.requests must be an array of batches")
    for batch in batches:
        if not isinstance(batch, Mapping):
            raise ValueError("capture_evidence request batch must be an object")
        requests = batch.get("requests")
        if not isinstance(requests, (tuple, list)):
            raise ValueError("capture_evidence batch requests must be an array")
        for request in requests:
            if not isinstance(request, Mapping):
                raise ValueError("capture_evidence request must be an object")
            yield request.get("tpot_ms")
