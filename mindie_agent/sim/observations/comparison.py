# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Observed vs predicted accuracy comparison and historical baselines.

[Role] Compute signed/absolute error metrics, compare predicted vs measured
  traces, and load historical accuracy baselines.
[Invariants] Transparent error reporting; never hides missing captures.
[Timeouts & Locks] In-memory evaluation; no locks.
[Side-Effect Policy] Read-only."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TypeAlias, TypeGuard

from ..cohort_accuracy import (
    NATIVE_COMPARISON_SCHEMA,
    native_acceptance,
    native_acceptance_policy,
)
from ..schema.json_wire import JsonNull, JsonObject, JsonValue, PlainJsonValue
from .captures import digest_file, json_items, json_top_fields

# Reports predate wire null tokens and retain Python nulls and tuples.
_Scalar: TypeAlias = JsonNull | None | bool | int | float | str
AccuracyValue: TypeAlias = _Scalar | Sequence["AccuracyValue"] | Mapping[str, "AccuracyValue"]
AccuracyRecord: TypeAlias = Mapping[str, AccuracyValue]
AccuracyReport: TypeAlias = dict[str, AccuracyValue]
ReportValue: TypeAlias = (
    _Scalar | Sequence["ReportValue"] | Mapping[str, "ReportValue"] | dict[str | None, int]
)
ReportRecord: TypeAlias = Mapping[str, ReportValue]
Report: TypeAlias = dict[str, ReportValue]
Campaign: TypeAlias = Mapping[str, ReportValue | Iterable[ReportRecord]]
_SortKey: TypeAlias = str | int | float
_Identifier: TypeAlias = _SortKey | JsonNull | None
_NativeIssueValue: TypeAlias = ReportValue | list[set[_SortKey]] | dict[_Identifier, list[str]]
_NativeIssue: TypeAlias = dict[str, _NativeIssueValue]


def _is_record(value: ReportValue | Iterable[ReportValue]) -> TypeGuard[ReportRecord]:
    return isinstance(value, Mapping)


def _record(value: ReportValue) -> ReportRecord:
    if _is_record(value):
        return value
    raise TypeError("expected a report mapping")


def _is_dict(value: ReportValue) -> TypeGuard[Report]:
    return isinstance(value, dict)


def _dict(value: ReportValue) -> Report:
    if _is_dict(value):
        return value
    raise TypeError("expected a mutable report mapping")


def _is_sequence(value: ReportValue | Iterable[ReportValue]) -> TypeGuard[Sequence[ReportValue]]:
    return isinstance(value, Sequence)


def _items(value: ReportValue) -> Sequence[ReportValue]:
    if _is_sequence(value):
        return value
    raise TypeError("expected a report sequence")


def _records(value: ReportValue | Iterable[ReportValue]) -> Iterator[ReportRecord]:
    if isinstance(value, Iterable):
        for item in value:
            yield _record(item)
        return
    raise TypeError("expected report rows")


def _number(value: ReportValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError("expected a numeric report value")


def _integer(value: _NativeIssueValue) -> int:
    if isinstance(value, int):
        return value
    raise TypeError("expected an integer report value")


def _text(value: ReportValue) -> str:
    if isinstance(value, str):
        return value
    raise TypeError("expected a text report value")


def _campaign_value(
    campaign: Campaign, key: str, default: ReportValue = None,
) -> ReportValue:
    value = campaign.get(key, default)
    if value is None or isinstance(value, (int, float, str, JsonNull)):
        return value
    if _is_record(value) or _is_sequence(value):
        return value
    raise TypeError(f"expected a report value for {key}")


def _sort_key(value: ReportValue) -> _SortKey:
    if isinstance(value, (str, int, float)):
        return value
    raise TypeError("expected an ordered report value")


def _identifier(value: ReportValue) -> _Identifier:
    if value is None or isinstance(value, (str, int, float, JsonNull)):
        return value
    raise TypeError("expected a scalar identifier")


def _header(path: Path | str) -> ReportRecord:
    wanted = {"schema", "env", "geometry", "trials", "samples_per_condition", "warmup"}
    header: ReportRecord = json_top_fields(path, wanted)
    return header


def _checked_source(root: Path | str, reference: ReportRecord) -> Path:
    path = Path(root) / _text(reference["path"])
    actual: str = digest_file(path)
    if actual != reference["sha256"]:
        raise ValueError(f"historical_source_changed:{path}")
    return path


def call_observations(protocol: ReportRecord, *, root: Path | str = ".") -> Iterator[Report]:
    """Yield actual call rows under a reviewed producer protocol, including failures.

    A protocol supplies interpretation absent from the capture, tied to the
    exact producer hash. It never supplies timing, model correction or split.
    """
    capture = _record(protocol["capture"])
    producer = _record(protocol["producer"])
    path = _checked_source(root, capture)
    _checked_source(root, producer)
    for reference in _records(protocol.get("metadata_sources", ())):
        _checked_source(root, reference)
    header = _header(path)
    if header.get("schema") != protocol["capture_schema"]:
        raise ValueError("historical_capture_schema_does_not_match_protocol")
    trials = _integer(header["trials"])
    capture_rows: Iterator[JsonValue | PlainJsonValue] = json_items(path, "rows.item")
    for index, row in enumerate(_records(capture_rows)):
        role = _text(row["role"])
        contract = _record(protocol["calls"])[role]
        conditions = {key: value for key, value in row.items()
                      if key not in {"samples_ms", "canary", "model_geometry", "status",
                                     "error_type", "error_first_line", "trace_tail"}
                      and not key.startswith("stat_")}
        geometry_label = row.get("model_geometry")
        geometries = _record(header["geometry"])
        geometry = geometries.get(_text(geometry_label)) if geometry_label is not None else None
        identity = {
            "hardware": protocol["hardware"],
            "implementation": row["impl"],
            "producer_sha256": producer["sha256"],
            "conditions": conditions,
            "geometry": geometry,
            "call_contract": contract,
        }
        observation: Report = {
            "schema": "mindie-sim.operator-call-observation/1",
            "observation_id": f"{capture['sha256']}:{index}",
            "source": f"{path}#/rows/{index}",
            "source_sha256": capture["sha256"],
            "producer": producer,
            "boundary": protocol["boundary"],
            "identity": identity,
            "capture_environment": header["env"],
            "model_geometry_label": row.get("model_geometry"),
            "status": row["status"],
            "canary": row.get("canary"),
            "split": "unassigned",
        }
        if row["status"] != "measured":
            observation["failure"] = {key: row[key] for key in
                                      ("error_type", "error_first_line", "trace_tail")
                                      if key in row}
            observation["samples"] = []
            observation["statistics"] = None
            yield observation
            continue
        samples = [_number(value) for value in _items(row["samples_ms"])]
        if (not samples or any(not math.isfinite(value) or value <= 0 for value in samples)
                or len(samples) != row["stat_n"] or len(samples) % trials):
            raise ValueError(f"historical_event_samples_conflict:{path}#/rows/{index}")
        per_trial = len(samples) // trials
        # The retained producer concatenates equal-sized trials. An event is
        # a call within a trial, not an independently restarted experiment.
        observation["samples"] = [
            {"trial": number // per_trial, "repeat": number % per_trial, "duration_ms": value}
            for number, value in enumerate(samples)
        ]
        observation["statistics"] = {
            "sample_count": len(samples), "trial_count": trials,
            "sample_median_ms": median(samples),
            "median_of_trial_medians_ms": median(
                median(samples[start:start + per_trial])
                for start in range(0, len(samples), per_trial)),
            "minimum_ms": min(samples), "maximum_ms": max(samples),
        }
        # This producer used the upper central order statistic for an even
        # sample count. Preserve it separately from the normalized median.
        observation["reported_statistics"] = {
            key.removeprefix("stat_"): value for key, value in row.items()
            if key.startswith("stat_")
        }
        yield observation


def compare_call(prediction: ReportRecord, observation: ReportRecord) -> Report:
    """Compare an explicitly paired program only at an identical call boundary."""
    differences: list[str] = []
    for field in ("observation_id", "boundary", "identity"):
        if prediction.get(field) != observation[field]:
            differences.append(field)
    if observation["status"] != "measured":
        differences.append("observation_not_measured")
    result: Report = {
        "observation_id": observation["observation_id"], "source": observation["source"],
        "comparable": not differences, "mismatches": differences,
        "statistic": "median_of_trial_medians_ms", "comparison": None,
    }
    if differences:
        return result
    predicted = _number(prediction["duration_ms"])
    if not math.isfinite(predicted) or predicted < 0:
        raise ValueError("historical_comparison_requires_finite_nonnegative_prediction")
    observed = _number(_record(observation["statistics"])["median_of_trial_medians_ms"])
    result["comparison"] = {
        "predicted_ms": predicted, "observed_ms": observed,
        "error_ms": predicted - observed, "relative_error": predicted / observed - 1,
    }
    return result


def call_inventory(
    protocol: ReportRecord, *, root: Path | str = ".", preview_limit: int = 5,
) -> Report:
    """Summarize readable conditions without accepting calibration or accuracy."""
    roles: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    canaries: Counter[str] = Counter()
    events = conditions = 0
    rows: list[Report] = []
    for row in call_observations(protocol, root=root):
        conditions += 1
        role = _text(_record(_record(row["identity"])["conditions"])["role"])
        roles[role] += 1
        statuses[_text(row["status"])] += 1
        canary = _record(row["canary"]) if row["canary"] else {}
        canaries["unknown" if not canary or "ok" not in canary
                 else "passed" if canary["ok"] else "failed"] += 1
        events += len(_items(row["samples"]))
        if len(rows) < preview_limit:
            rows.append({
                "observation_id": row["observation_id"], "source": row["source"],
                "role": role,
                "status": row["status"], "boundary": row["boundary"],
                "statistics": row["statistics"],
                "reported_median_ms": _record(row.get("reported_statistics", {})).get("median"),
            })
    return {
        "capture": protocol["capture"], "condition_rows": conditions,
        "event_samples": events, "roles": dict(roles), "statuses": dict(statuses),
        "original_canary_outcomes": dict(canaries), "observation_preview": rows,
        "unobserved_roles": sorted(set(_record(protocol["calls"])) - set(roles)),
        "calibration_bindings": 0, "prediction_comparisons": 0,
        "acceptance": "reader_and_call_boundary_only",
    }


IDENTITY_FIELDS = (
    "level", "boundary", "hardware", "implementation", "phase", "shape",
    "dtype", "layout", "execution",
)


def _canonical(value: ReportValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity_key(identity: ReportRecord) -> tuple[str | None, list[str]]:
    absent = [field for field in IDENTITY_FIELDS if not identity.get(field)]
    if absent:
        return None, sorted(set(absent))
    if _identifier(identity["level"]) not in {"operator", "subgraph", "model"}:
        raise ValueError("accuracy_level_requires_operator_subgraph_or_model")
    return _canonical(identity), []


def _tolerance(values: ReportRecord) -> dict[str, int | float]:
    tolerances: dict[str, int | float] = {}
    for name, raw in values.items():
        if name not in {"absolute_ms", "relative", "order_absolute_ms", "order_relative"}:
            raise ValueError(f"unknown_accuracy_tolerance:{name}")
        value = _number(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError("accuracy_tolerances_must_be_finite_nonnegative")
        tolerances[name] = value
    return tolerances


def _duration(raw: ReportValue, *, observation: bool = False) -> int | float:
    value = _number(raw)
    if not math.isfinite(value) or value < 0 or (observation and value == 0):
        raise ValueError("accuracy_duration_must_be_finite_and_positive_for_observations")
    return value


def _bound(observed: float, tolerance: Mapping[str, float]) -> float | None:
    if not {"absolute_ms", "relative"} & tolerance.keys():
        return None
    return max(tolerance.get("absolute_ms", 0), tolerance.get("relative", 0) * observed)


def _direction(first: float, second: float, tolerance: Mapping[str, float]) -> int:
    tie = max(tolerance.get("order_absolute_ms", 0),
              tolerance.get("order_relative", 0) * max(first, second))
    delta = second - first
    return 0 if abs(delta) <= tie else (1 if delta > 0 else -1)


def _order_pair(first: ReportRecord, second: ReportRecord, tolerance: Mapping[str, float]) -> Report:
    observed = _direction(_number(first["observed_ms"]), _number(second["observed_ms"]), tolerance)
    predicted = _direction(_number(first["predicted_ms"]), _number(second["predicted_ms"]), tolerance)
    status = ("observed_tie" if not observed else "predicted_tie" if not predicted
              else "agrees" if observed == predicted else "reversed")
    return {
        "first": first["point_id"], "second": second["point_id"],
        "observed_direction": observed, "predicted_direction": predicted,
        "status": status,
    }


def _at(identity: ReportRecord, path: str) -> ReportValue:
    value: ReportValue = identity
    for name in path.split("."):
        value = _record(value)[name]
    return value


def _fixed_domain(identity: ReportRecord, axes: Sequence[str]) -> str:
    value = deepcopy(identity)
    for path in axes:
        parts = path.split(".")
        parent = _dict(value)
        for name in parts[:-1]:
            parent = _dict(parent[name])
        del parent[parts[-1]]
    return _canonical(value)


def _relation(
    specification: ReportRecord, points: Mapping[_Identifier, Report], tolerance: Mapping[str, float],
) -> Report:
    ids = specification["points"]
    rows = [points[_identifier(name)] for name in _items(ids)]
    result: Report = {
        "id": specification["id"], "kind": specification["kind"], "points": ids,
        "order_tolerance": {name: tolerance.get(name, 0)
                            for name in ("order_absolute_ms", "order_relative")},
    }
    missing = [row["point_id"] for row in rows if row["status"] != "paired"]
    if missing or len(rows) < 2:
        return {**result, "status": "not_assessed", "unpaired_points": missing,
                "reason": "requires_at_least_two_fully_paired_heldout_points"}
    kind = specification["kind"]
    varying_axes = [specification["axis"]] if kind == "trend" else _items(specification["vary"])
    axes = [_text(axis) for axis in varying_axes]
    if (not axes or any(axis.split(".")[0] in {"level", "boundary", "phase"} for axis in axes)
            or (kind == "trend" and not axes[0].startswith("shape."))
            or (kind == "ranking" and any(axis == "shape" or axis.startswith("shape.")
                                          for axis in axes))):
        raise ValueError("accuracy_relation_axes_must_preserve_boundary_phase_and_ranking_workload")
    if len({_fixed_domain(_record(row["identity"]), axes) for row in rows}) != 1:
        return {**result, "status": "domain_mismatch", "varying_axes": varying_axes,
                "reason": "identities_differ_outside_declared_axes"}
    result["varying_axes"] = varying_axes
    if kind == "trend":
        rows.sort(key=lambda row: _sort_key(_at(_record(row["identity"]), axes[0])))
        coordinates = [_at(_record(row["identity"]), axes[0]) for row in rows]
        if (any(not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in coordinates)
                or len({_identifier(value) for value in coordinates}) != len(coordinates)):
            raise ValueError("accuracy_trend_requires_distinct_finite_numeric_coordinates")
        comparisons: list[Report] = []
        for left, right in zip(rows[:-1], rows[1:], strict=True):
            pair = _order_pair(left, right, tolerance)
            observed_ratio = _number(right["observed_ms"]) / _number(left["observed_ms"])
            predicted_ratio = (_number(right["predicted_ms"]) / _number(left["predicted_ms"])
                               if left["predicted_ms"] else None)
            pair.update({
                "observed_ratio": observed_ratio, "predicted_ratio": predicted_ratio,
                "ratio_relative_error": (predicted_ratio / observed_ratio - 1
                                         if predicted_ratio is not None else None),
            })
            comparisons.append(pair)
        counts = Counter(_text(pair["status"]) for pair in comparisons)
        result["segments"] = comparisons
    elif kind == "ranking":
        counts = Counter[str]()
        differences: list[Report] = []
        for index, left in enumerate(rows):
            for right in rows[index + 1:]:
                pair = _order_pair(left, right, tolerance)
                counts[_text(pair["status"])] += 1
                if pair["status"] != "agrees" and len(differences) < 20:
                    differences.append(pair)
        observed_order = rows.copy()
        observed_order.sort(key=lambda row: _number(row["observed_ms"]))
        predicted_order = rows.copy()
        predicted_order.sort(key=lambda row: _number(row["predicted_ms"]))
        result.update({
            "observed_order": [row["point_id"] for row in observed_order],
            "predicted_order": [row["point_id"] for row in predicted_order],
            "counterexample_preview": differences,
        })
    else:
        raise ValueError(f"unknown_accuracy_relation_kind:{kind}")
    result["pair_outcomes"] = dict(counts)
    result["status"] = ("disagrees" if counts["reversed"] or counts["predicted_tie"]
                        else "unresolved_ties" if counts["observed_tie"] else "agrees")
    return result


NATIVE_ACCURACY_SCHEMA = "mindie-sim.native-accuracy-report/1"


def native_accuracy_report(comparison: AccuracyRecord) -> Report:
    """Project the profiler's independent native comparison into accuracy rows.

    Every point keeps the source prediction, observation range, per-sample
    verdicts and failure status.  A mean or a median cannot replace a sample.
    """
    acceptance: AccuracyReport = native_acceptance(comparison)
    counts = _record(acceptance["counts"])
    policy: JsonObject = native_acceptance_policy()
    points: list[Report] = []
    for item in _records(acceptance["items"]):
        if item["status"] == "work_only":
            points.append({
                "point_id": item["item_id"],
                "identity": item["identity"],
                "boundary": item["boundary"],
                "predicted_ms": None,
                "observed_ms": item["observed_ms"],
                "observation_range_ms": item["observation_range_ms"],
                "observation_samples": item["observation_samples"],
                "statistic": item.get("statistic"),
                "status": "work_only",
                "duration_available": False,
                "within_tolerance": None,
                "relative_error": None,
                "absolute_residual_ms": None,
                "formal_allowed_error_ms": None,
                "condition_gaps": item["condition_gaps"],
                "samples": [],
                "work": deepcopy(item.get("work")),
                "unresolved_reason": _record(item.get("comparison", {})).get("reason"),
                "interpretation": "work_only_retained_not_scored_no_duration_or_error",
            })
            continue
        points.append({
            "point_id": item["item_id"],
            "identity": item["identity"],
            "boundary": item["boundary"],
            "predicted_ms": item["predicted_ms"],
            "observed_ms": item["observed_ms"],
            "observation_range_ms": item["observation_range_ms"],
            "observation_samples": item["observation_samples"],
            "statistic": item.get("statistic"),
            "status": "paired",
            "duration_available": True,
            "within_tolerance": item["within_tolerance"],
            "relative_error": item["relative_error"],
            "absolute_residual_ms": item["absolute_residual_ms"],
            "formal_allowed_error_ms": item["formal_allowed_error_ms"],
            "condition_gaps": item["condition_gaps"],
            "samples": item["samples"],
            "interpretation": "per_item_native_acceptance_not_heldout_generalization",
        })
    return {
        "schema": NATIVE_ACCURACY_SCHEMA,
        "source_schema": acceptance["source_schema"],
        "source_status": acceptance["source_status"],
        "status": acceptance["status"],
        "policy": policy,
        "tolerances": acceptance["tolerance"],
        "coverage": {
            "paired_items": counts["paired_items"],
            "duration_denominator_items": counts["duration_denominator_items"],
            "work_only_items": counts["work_only"],
            "observation_samples": counts["observation_samples"],
            "condition_gap_items_in_denominator": counts[
                "condition_gap_items_in_denominator"],
            "unpaired_observations": counts["unpaired_observations"],
            "unpaired_predictions": counts["unpaired_predictions"],
            "ambiguous": counts["ambiguous"],
            "source_status": acceptance["source_status"],
            "partial_coverage": acceptance["partial_coverage"],
            "truncated": acceptance["truncated"],
            "coverage_reconciled": acceptance["coverage_reconciled"],
            "subset_scope": deepcopy(acceptance["subset_scope"]),
            "parent_capture": acceptance["parent_capture"],
            "window_count": len(_items(acceptance.get("windows") or ())),
            "source_identity": acceptance["source_identity"],
            "structure_accuracy": "not_computed",
        },
        "source_coverage": deepcopy(acceptance["coverage"]),
        "tolerance_outcomes": {
            "within": counts["within"],
            "outside": counts["outside"],
            "work_only": counts["work_only"],
            "duration_denominator_items": counts["duration_denominator_items"],
            "condition_gap_items_in_denominator": counts[
                "condition_gap_items_in_denominator"],
            "unpaired_observations": counts["unpaired_observations"],
            "unpaired_predictions": counts["unpaired_predictions"],
            "ambiguous": counts["ambiguous"],
            "source_status": acceptance["source_status"],
            "partial_coverage": acceptance["partial_coverage"],
            "truncated": acceptance["truncated"],
        },
        "points": points,
        "unpaired_observations": acceptance["unpaired_observations"],
        "unpaired_predictions": acceptance["unpaired_predictions"],
        "ambiguous": acceptance["ambiguous"],
        "failure_matrix": acceptance["failure_matrix"],
        "non_claims": list(_items(acceptance["non_claims"])) + [
            "this_report_is_not_a_7337_record_or_heldout_generalization_result",
            "work_only_items_have_no_predicted_duration_or_numerical_error",
        ],
        "limits": [
            "ABI/boundary pairs are retained for all items; only items with a real "
            "predicted duration enter the tolerance denominator.",
            "Work-only items retain observation and work facts with no duration error; "
            "they are not counted as within or outside.",
            "Unpaired and ambiguous sides are retained outside the tolerance denominator.",
            "Source partial/truncated/inconclusive coverage remains incomplete; local "
            "all-within item verdicts do not make the slice passed.",
            "Diagnostic tolerance is retained separately and never changes formal status.",
            "Historical absolute_15us, in-sample and mean reproductions are excluded.",
        ],
    }


def _is_native_campaign(campaign: Campaign) -> TypeGuard[AccuracyRecord]:
    return campaign.get("schema") == NATIVE_COMPARISON_SCHEMA


def accuracy_report(campaign: Campaign) -> Report:
    """Compare independent records; input acceptance flags are never consumed."""
    if _is_native_campaign(campaign):
        return native_accuracy_report(campaign)
    tolerance = _tolerance(_record(_campaign_value(campaign, "tolerances", {})))
    trained = {_identifier(value) for value in _items(_campaign_value(campaign, "training_sample_ids", ()))}
    observations: defaultdict[str | None, list[ReportRecord]] = defaultdict(list)
    excluded: Counter[str] = Counter()
    seen: dict[_Identifier, tuple[ReportValue, ...]] = {}
    observed_keys: Counter[str | None] = Counter()
    heldout_keys: set[str | None] = set()
    for sample in _records(campaign.get("observations", ())):
        key, absent = _identity_key(_record(sample["identity"]))
        sample_id = _identifier(sample["sample_id"])
        qualifiers = _record(sample.get("metadata", {}))
        unresolved = tuple(sorted(_text(value) for value in _items(qualifiers.get("unresolved_semantics") or ())))
        signature = (key, sample["duration_ms"], sample["run_id"], sample["split"],
                     sample["source"], unresolved)
        if sample_id in seen:
            if signature != seen[sample_id]:
                raise ValueError(f"conflicting_accuracy_sample_or_split:{sample_id}")
            continue
        seen[sample_id] = signature
        if key is not None:
            observed_keys[key] += 1
        if absent:
            excluded["incomplete_identity"] += 1
        elif qualifiers.get("unresolved_semantics"):
            excluded["unresolved_semantics"] += 1
        elif sample["split"] != "heldout":
            excluded[f"split_{sample['split']}"] += 1
        elif sample_id in trained:
            excluded["used_for_training"] += 1
        else:
            _duration(sample["duration_ms"], observation=True)
            observations[key].append(sample)
            heldout_keys.add(key)
    points: dict[_Identifier, Report] = {}
    domains: dict[str, Report] = {}
    selected_keys: set[str | None] = set()
    for prediction in _records(campaign["predictions"]):
        point_id, identity = _identifier(prediction["point_id"]), _record(prediction["identity"])
        if point_id in points:
            raise ValueError(f"duplicate_accuracy_prediction_point:{point_id}")
        key, absent = _identity_key(identity)
        predicted = _duration(prediction["duration_ms"])
        occurrences = prediction.get("occurrences", 1)
        if not isinstance(occurrences, int) or occurrences < 1:
            raise ValueError("accuracy_occurrences_must_be_positive_integer")
        paired = observations.get(key, ())
        point: Report = {
            "point_id": point_id, "identity": identity, "predicted_ms": predicted,
            "occurrences": occurrences, "status": "paired" if paired else "unpaired",
            "comparison": None,
        }
        points[point_id] = point
        if not paired:
            point["reason"] = ("incomplete_identity" if absent else
                               "no_eligible_heldout_samples" if observed_keys[key]
                               else "no_matching_observation")
            point["missing_identity_fields"] = absent
            continue
        selected_keys.add(key)
        runs: defaultdict[str, list[int | float]] = defaultdict(list)
        for sample in paired:
            runs[_text(sample["run_id"])].append(_number(sample["duration_ms"]))
        run_medians = {run: median(values) for run, values in runs.items()}
        observed = median(run_medians.values())
        error = predicted - observed
        bound = _bound(observed, tolerance)
        point.update({
            "observed_ms": observed, "statistic": "median_of_run_medians",
            "heldout_samples": len(paired), "heldout_runs": len(runs),
            "run_medians_ms": run_medians,
            "run_relative_error_range": [
                min(predicted / duration - 1 for duration in run_medians.values()),
                max(predicted / duration - 1 for duration in run_medians.values()),
            ],
            "sample_relative_error_range": [
                min(predicted / _number(sample["duration_ms"]) - 1 for sample in paired),
                max(predicted / _number(sample["duration_ms"]) - 1 for sample in paired),
            ],
            "comparison": {
                "signed_residual_ms": error, "absolute_residual_ms": abs(error),
                "relative_error": error / observed,
                "repeated_signed_residual_ms": occurrences * error,
                "repeated_absolute_residual_ms": occurrences * abs(error),
                "allowed_error_ms": bound,
                "within_tolerance": abs(error) <= bound if bound is not None else None,
            },
            "observation_samples": [{
                name: sample[name] for name in
                ("sample_id", "run_id", "duration_ms", "source", "metadata") if name in sample
            } for sample in paired],
        })
        domain = {name: value for name, value in identity.items() if name != "shape"}
        aggregate = domains.setdefault(_canonical(domain), {
            "identity": domain, "paired_points": 0, "occurrences": 0,
            "signed_residual_ms": 0.0, "absolute_residual_ms": 0.0,
            "selected_observed_sum_ms": 0.0,
        })
        aggregate["paired_points"] = _integer(aggregate["paired_points"]) + 1
        aggregate["occurrences"] = _integer(aggregate["occurrences"]) + occurrences
        aggregate["signed_residual_ms"] = _number(aggregate["signed_residual_ms"]) + occurrences * error
        aggregate["absolute_residual_ms"] = _number(aggregate["absolute_residual_ms"]) + occurrences * abs(error)
        aggregate["selected_observed_sum_ms"] = _number(aggregate["selected_observed_sum_ms"]) + occurrences * observed
    paired_points = [row for row in points.values() if row["status"] == "paired"]
    verdicts = Counter(_identifier(_record(row["comparison"])["within_tolerance"]) for row in paired_points)
    return {
        "schema": "mindie-sim.accuracy-report/1",
        "tolerances": tolerance,
        "coverage": {
            "predicted_points": len(points), "paired_heldout_points": len(paired_points),
            "unpaired_predictions": len(points) - len(paired_points),
            "unpaired_heldout_identities": len(heldout_keys - selected_keys),
            "excluded_observations": dict(excluded),
        },
        "tolerance_outcomes": {
            "within": verdicts[True], "outside": verdicts[False], "undeclared": verdicts[None],
        },
        "points": list(points.values()), "domain_residuals": list(domains.values()),
        "relations": [_relation(specification, points, tolerance)
                      for specification in _records(campaign.get("relations", ()))],
        "interpretation": (
            "Residual sums cover only selected paired cases and declared occurrences; "
            "they are not whole-model accuracy, a confidence interval or graph critical-path error. "
            "No prediction is disabled and no fitting occurs."
        ),
        "provenance": _campaign_value(campaign, "provenance", {}),
        "limits": _campaign_value(campaign, "limits", []),
    }


_CLOCK_TELEMETRY_KEYS = (
    "observed_aicore_freq_mhz",
    "observed_clock_mhz",
    "aicore_freq_mhz",
    "device_aicore_freq_mhz",
)


def extract_observed_aicore_freq_mhz(envelope: ReportRecord | None) -> float | None:
    """Extract observed AICore clock (MHz) from a silicon capture or campaign envelope."""
    if not isinstance(envelope, Mapping):
        return None
    payload = envelope.get("payload")
    silicon = payload.get("observed_silicon") if _is_record(payload) else None
    containers = [container for container in (silicon, envelope, payload) if _is_record(container)]
    for sub in (
        "observed_silicon", "version_fingerprint", "clock_start", "clock_end",
        "device", "hardware", "metadata", "boundary", "telemetry", "clock",
    ):
        nested = envelope.get(sub)
        if _is_record(nested):
            containers.append(nested)
    for container in containers:
        for key in _CLOCK_TELEMETRY_KEYS:
            raw = container.get(key)
            if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(val) and val > 0.0:
                return val
    return None


def apply_capture_observed_clock(
    case_dict: ReportRecord, envelope: ReportRecord | None,
) -> Report:
    """Return a copy of ``case_dict`` aligned with any capture-observed AICore clock."""
    out = deepcopy(dict(case_dict))
    observed = extract_observed_aicore_freq_mhz(envelope)
    if observed is None:
        return out
    for section_key in ("machine", "hardware"):
        section = out.get(section_key)
        if not _is_dict(section):
            continue
        device = section.setdefault("device", {})
        if not _is_dict(device) or "observed_aicore_freq_mhz" in device:
            return out
        device["observed_aicore_freq_mhz"] = observed
        return out
    device = out.get("device")
    if _is_dict(device) and "observed_aicore_freq_mhz" not in device:
        device["observed_aicore_freq_mhz"] = observed
    return out


@dataclass(frozen=True, slots=True)
class _DescriptiveGroup:
    runs: defaultdict[str, list[int | float]]
    splits: Counter[str]
    source_preview: list[Report]
    unresolved_semantics: Counter[str]


def comparison_report(campaign: Campaign) -> Report:
    """Keep all-split descriptive residuals distinct from heldout validation.

    Observations may be an iterator. An explicit prediction identity is the
    only join key; this function never finds a neighboring shape or recipe.
    """
    predictions = list(_records(campaign["predictions"]))
    selected = {_identity_key(_record(point["identity"]))[0] for point in predictions}
    groups: dict[str | None, _DescriptiveGroup] = {}
    seen: set[_Identifier] = set()
    boundaries: set[_SortKey] = set()

    def collect() -> Iterator[ReportRecord]:
        for sample in _records(campaign.get("observations", ())):
            identity = _record(sample["identity"])
            key, absent = _identity_key(identity)
            boundary = identity.get("boundary")
            if boundary is not None:
                boundaries.add(_sort_key(boundary))
            sample_id = _identifier(sample["sample_id"])
            if key in selected and not absent and sample_id not in seen:
                seen.add(sample_id)
                group = groups.setdefault(key, _DescriptiveGroup(defaultdict(list), Counter(), [], Counter()))
                unresolved = _record(sample.get("metadata", {})).get("unresolved_semantics", ())
                if unresolved:
                    group.unresolved_semantics.update(_text(value) for value in _items(unresolved))
                else:
                    _duration(sample["duration_ms"], observation=True)
                    group.runs[_text(sample["run_id"])].append(_number(sample["duration_ms"]))
                    group.splits[_text(sample["split"])] += 1
                    if len(group.source_preview) < 5:
                        group.source_preview.append({
                            "sample_id": sample["sample_id"], "source": sample["source"],
                            "split": sample["split"],
                        })
            yield sample

    validation = accuracy_report({**campaign, "predictions": predictions, "observations": collect()})
    points: list[Report] = []
    for prediction in predictions:
        key, absent = _identity_key(_record(prediction["identity"]))
        group = groups.get(key)
        point: Report = {
            "point_id": prediction["point_id"], "identity": prediction["identity"],
            "predicted_ms": prediction["duration_ms"], "status": "unpaired",
            "comparison": None,
        }
        points.append(point)
        if absent:
            point.update(reason="incomplete_identity", missing_identity_fields=absent)
        elif not group:
            point["reason"] = "no_exact_observation_identity"
        elif not group.runs:
            point.update(reason="unresolved_observation_semantics",
                         unresolved_semantics=dict(group.unresolved_semantics))
        else:
            medians = {run: median(values) for run, values in group.runs.items()}
            observed = median(medians.values())
            residual = _number(prediction["duration_ms"]) - observed
            point.update(
                status="descriptive_match", observed_ms=observed,
                statistic="median_of_run_medians",
                acquisition_runs=len(medians), samples=sum(group.splits.values()),
                sample_splits=dict(group.splits), run_medians_ms=medians,
                observation_preview=group.source_preview,
                unresolved_semantics=dict(group.unresolved_semantics),
                comparison={
                    "signed_residual_ms": residual, "absolute_residual_ms": abs(residual),
                    "relative_error": residual / observed,
                },
                interpretation="descriptive_all_split_comparison_not_independent_validation",
            )
    return {
        "schema": "mindie-sim.comparison-report/1",
        "descriptive": {
            "matched_points": sum(point["status"] == "descriptive_match" for point in points),
            "unpaired_points": sum(point["status"] == "unpaired" for point in points),
            "available_boundaries": sorted(boundaries),
            "points": points,
            "interpretation": (
                "Descriptive residuals include original unassigned/training observations. "
                "They have no tolerance or acceptance result and do not establish generalization."
            ),
        },
        "validation": validation,
    }


NATIVE_IDENTITY_FIELDS = (
    "native_operator", "native_abi_sha256", "boundary",
)
NATIVE_CONDITION_FIELDS = (
    "hardware", "phase", "model", "quant", "deployment_image_id",
    "implementation", "execution", "attrs", "api", "version",
)
_NATIVE_STRUCTURAL_FIELDS = (
    "native_operator", "native_abi_sha256", "boundary", "scope", "expansion",
    "rank", "device_id", "stream", "clock_domain", "window_id",
    "fusion_members",
)


def _native_conditions(identity: ReportRecord, *, legacy: bool = False) -> tuple[Report, list[str]]:
    """Read canonical conditions or migrate a flat legacy identity explicitly."""
    if "conditions" not in identity and legacy:
        return {key: identity[key] for key in NATIVE_CONDITION_FIELDS if key in identity}, []
    raw = identity.get("conditions")
    if not _is_record(raw):
        return {}, ["conditions"]
    conflicts = [
        f"conditions.{key}"
        for key in NATIVE_CONDITION_FIELDS
        if key in identity and (key not in raw or _canonical(identity[key]) != _canonical(raw[key]))
    ]
    return dict(raw), conflicts


def _native_flat_conditions(value: ReportValue) -> Report:
    flat: Report = {}

    def visit(item: ReportValue, path: str) -> None:
        if _is_record(item):
            if not item:
                flat[path or "conditions"] = {}
                return
            for key, child in item.items():
                visit(child, f"{path}.{key}" if path else str(key))
            return
        flat[path or "conditions"] = item

    visit(dict(_record(value or {})), "")
    return flat


def _native_identity(record: ReportRecord, *, legacy: bool = False) -> tuple[Report | None, list[str]]:
    identity = record.get("identity")
    if not _is_record(identity):
        return None, ["identity"]
    raw_boundary = identity.get("boundary")
    boundary = raw_boundary.get("kind") if _is_record(raw_boundary) else raw_boundary
    fusion_members = identity.get("fusion_members")
    if fusion_members is None and _is_record(raw_boundary):
        fusion = raw_boundary.get("fusion")
        fusion_members = fusion.get("members") if _is_record(fusion) else ()
    conditions, invalid = _native_conditions(identity, legacy=legacy)
    if invalid:
        return None, invalid
    values: Report = {
        "native_operator": identity.get("native_operator"),
        "native_abi_sha256": identity.get("native_abi_sha256"),
        "boundary": boundary,
        "scope": identity.get("scope"),
        "expansion": identity.get("expansion"),
        "rank": identity.get("rank"),
        "device_id": identity.get("device_id"),
        "stream": identity.get("stream"),
        "clock_domain": identity.get("clock_domain"),
        "window_id": identity.get("window_id"),
        "conditions": conditions,
        "fusion_members": tuple(sorted(_sort_key(member) for member in _items(fusion_members or ()))),
    }
    for key in NATIVE_CONDITION_FIELDS:
        values[key] = conditions.get(key)
    missing = [field for field in NATIVE_IDENTITY_FIELDS
               if not values.get(field)]
    if not conditions.get("hardware"):
        missing.append("hardware")
    if missing:
        return None, missing
    return values, []


def _native_key(identity: ReportRecord) -> str:
    payload = {
        key: identity.get(key) for key in _NATIVE_STRUCTURAL_FIELDS
    }
    payload["conditions"] = identity["conditions"]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _native_identity_differences(left: ReportRecord, right: ReportRecord) -> list[str]:
    differences: list[str] = []
    for field in _NATIVE_STRUCTURAL_FIELDS:
        if left.get(field) != right.get(field):
            differences.append(field)
    left_flat = _native_flat_conditions(left["conditions"])
    right_flat = _native_flat_conditions(right["conditions"])
    for path in sorted(set(left_flat) | set(right_flat)):
        if (path not in left_flat or path not in right_flat
                or left_flat[path] != right_flat[path]):
            name = path.split(".", 1)[0]
            if name not in differences:
                differences.append(name)
    return sorted(differences)

@dataclass(frozen=True, slots=True)
class _NativeObservationGroup:
    identity: Report
    samples: list[ReportRecord]
    request_ids: set[_SortKey]

@dataclass(frozen=True, slots=True)
class _NativePrediction:
    prediction_id: _Identifier
    request_id: ReportValue
    identity: Report
    duration_ms: int | float
    evidence: list[ReportValue]


def _native_observation_detail(group: _NativeObservationGroup) -> Report:
    durations = [_number(sample["duration_ms"]) for sample in group.samples]
    return {
        "identity": group.identity,
        "request_ids": sorted(group.request_ids),
        "observation_ids": [sample["sample_id"] for sample in group.samples],
        "observed_ms": median(durations),
        "samples": len(group.samples),
        "observation_range_ms": [min(durations), max(durations)],
    }


def native_comparison_report(
    campaign: Campaign, *, legacy_conditions: bool = False,
) -> dict[str, ReportValue | list[_NativeIssue]]:
    """Descriptive same-boundary native residuals with both unpaired sides.

    This report never assigns a tolerance verdict.  Pairing requires the exact
    content-addressed native ABI, operator, boundary, rank/stream and declared
    conditions.  A kernel or API name is not a key, and a fused observation is
    not split among its semantic members.
    """
    observations = list(_records(campaign.get("observations", ())))
    predictions = list(_records(campaign.get("predictions", ())))
    groups: dict[str, _NativeObservationGroup] = {}
    missing_observations: list[Report] = []
    seen_samples: dict[_Identifier, tuple[ReportValue, ...]] = {}
    for sample in observations:
        identity, missing = _native_identity(sample, legacy=legacy_conditions)
        if identity is None:
            missing_observations.append({
                "sample_id": sample.get("sample_id"), "reason": "incomplete_identity",
                "missing_identity_fields": missing,
            })
            continue
        qualifiers = sample.get("metadata")
        if _is_record(qualifiers) and qualifiers.get("unresolved_semantics"):
            missing_observations.append({
                "sample_id": sample.get("sample_id"),
                "reason": "unresolved_observation_semantics",
            })
            continue
        _duration(sample["duration_ms"], observation=True)
        key = _native_key(identity)
        sample_id = _identifier(sample.get("sample_id"))
        signature = (key, sample["duration_ms"], sample.get("run_id"),
                     sample.get("source"))
        if sample_id in seen_samples:
            if seen_samples[sample_id] != signature:
                missing_observations.append({
                    "sample_id": sample_id,
                    "reason": "conflicting_native_observation",
                })
            continue
        seen_samples[sample_id] = signature
        group = groups.setdefault(key, _NativeObservationGroup(identity, [], set()))
        group.samples.append(sample)
        request_id = sample.get("request_id")
        if request_id:
            group.request_ids.add(_sort_key(request_id))
    by_request: dict[_SortKey, set[str]] = {}
    for key, group in groups.items():
        for request_id in group.request_ids:
            by_request.setdefault(request_id, set()).add(key)
    ambiguous_requests = {
        request_id for request_id, keys in by_request.items() if len(keys) > 1
    }
    groups_by_key: dict[str, list[_NativeObservationGroup]] = {}
    for key, group in groups.items():
        groups_by_key.setdefault(key, []).append(group)
    predictions_by_key: dict[str, list[_NativePrediction]] = {}
    predictions_by_request: dict[_SortKey, list[_NativePrediction]] = {}
    unpaired_predictions: list[Report] = []
    for prediction in predictions:
        identity, missing = _native_identity(prediction, legacy=legacy_conditions)
        raw_request_id = prediction.get("request_id")
        request_id = _sort_key(raw_request_id) if raw_request_id else None
        if identity is None:
            unpaired_predictions.append({
                "prediction_id": prediction.get("prediction_id"),
                "reason": "incomplete_identity",
                "missing_identity_fields": missing,
            })
            continue
        status = str(prediction.get("status") or "modeled")
        if status not in {"modeled", "predicted", "ok"}:
            reason = prediction.get("reason") or prediction.get("unmodeled_reason")
            unpaired_predictions.append({
                "prediction_id": prediction.get("prediction_id"),
                "reason": f"prediction_{status}" + (f":{reason}" if reason else ""),
            })
            continue
        try:
            duration = _duration(prediction["duration_ms"])
        except (KeyError, TypeError, ValueError):
            unpaired_predictions.append({
                "prediction_id": prediction.get("prediction_id"),
                "reason": "invalid_prediction_duration",
            })
            continue
        row = _NativePrediction(
            _identifier(prediction.get("prediction_id")), raw_request_id, identity, duration,
            list(_items(prediction.get("evidence") or ())),
        )
        if request_id:
            predictions_by_request.setdefault(request_id, []).append(row)
        else:
            predictions_by_key.setdefault(_native_key(identity), []).append(row)
    points: list[Report] = []
    not_comparable: list[_NativeIssue] = []
    used: set[_Identifier] = set()
    paired_keys: set[str] = set()
    not_comparable_keys: set[str] = set()
    for key, group in groups.items():
        identity = group.identity
        if group.request_ids & ambiguous_requests:
            not_comparable.append({
                "reason": "ambiguous_request_identity",
                **_native_observation_detail(group),
            })
            not_comparable_keys.add(key)
            continue
        by_id = [
            row for request_id in group.request_ids
            for row in predictions_by_request.get(request_id, ())
        ]
        if not by_id and len(groups_by_key.get(key, [])) > 1:
            not_comparable.append({
                "reason": "ambiguous_observation_candidates",
                **_native_observation_detail(group),
                "candidate_request_ids": [
                    candidate.request_ids for candidate in groups_by_key[key]
                ],
            })
            not_comparable_keys.add(key)
            continue
        candidates = by_id or predictions_by_key.get(key, [])
        if not candidates:
            continue
        exact = [row for row in candidates
                 if _native_key(row.identity) == key]
        if not exact:
            differences = {
                row.prediction_id: _native_identity_differences(
                    identity, row.identity)
                for row in candidates
            }
            fields = sorted({
                field for values in differences.values() for field in values})
            reason = ("fusion_boundary_mismatch" if fields == ["fusion_members"]
                      else "request_identity_conflict:" + ",".join(fields))
            not_comparable.append({
                "reason": reason,
                **_native_observation_detail(group),
                "prediction_ids": [row.prediction_id for row in candidates],
                "identity_differences": differences,
            })
            not_comparable_keys.add(key)
            continue
        candidates = exact
        if len(candidates) > 1:
            not_comparable.append({
                "reason": "ambiguous_predictions",
                **_native_observation_detail(group),
                "prediction_ids": [row.prediction_id for row in candidates],
            })
            not_comparable_keys.add(key)
            used.update(row.prediction_id for row in candidates)
            continue
        paired_prediction = candidates[0]
        used.add(paired_prediction.prediction_id)
        observed = median(_number(sample["duration_ms"]) for sample in group.samples)
        residual = paired_prediction.duration_ms - observed
        sample_differences: list[Report] = []
        for sample in group.samples:
            sample_ms = _number(sample["duration_ms"])
            sample_residual = paired_prediction.duration_ms - sample_ms
            sample_differences.append({
                "sample_id": sample["sample_id"],
                "observed_ms": sample["duration_ms"],
                "signed_residual_ms": sample_residual,
                "absolute_residual_ms": abs(sample_residual),
                "relative_error": sample_residual / sample_ms,
                "denominator": "observed_ms",
            })
        points.append({
            "point_id": "native-point:" + _native_key(identity)[:32],
            "request_id": paired_prediction.request_id,
            "identity": identity,
            "prediction_id": paired_prediction.prediction_id,
            "observed_ms": observed,
            "predicted_ms": paired_prediction.duration_ms,
            "statistic": "median_of_observations",
            "samples": len(group.samples),
            "runs": len({sample.get("run_id") for sample in group.samples}),
            "observation_range_ms": [
                min(_number(sample["duration_ms"]) for sample in group.samples),
                max(_number(sample["duration_ms"]) for sample in group.samples),
            ],
            "comparison": {
                "signed_residual_ms": residual,
                "absolute_residual_ms": abs(residual),
                "relative_error": residual / observed,
                "denominator": "observed_ms",
                "sample_differences": sample_differences,
                "worst_absolute_relative_error": max(
                    abs(_number(row["relative_error"])) for row in sample_differences),
            },
            "prediction_evidence": paired_prediction.evidence,
            "interpretation": "descriptive_same_boundary_difference_not_acceptance",
        })
        paired_keys.add(key)
    unpaired_observations: list[Report] = []
    for key, group in groups.items():
        if key in paired_keys or key in not_comparable_keys:
            continue
        unpaired_observations.append({
            "request_ids": sorted(group.request_ids),
            "identity": group.identity,
            "observation_ids": [sample["sample_id"] for sample in group.samples],
            "observed_ms": median(_number(sample["duration_ms"]) for sample in group.samples),
            "samples": len(group.samples),
            "reason": "no_exact_prediction_identity",
        })
    for candidates in (*predictions_by_key.values(), *predictions_by_request.values()):
        for row in candidates:
            if row.prediction_id not in used:
                unpaired_predictions.append({
                    "prediction_id": row.prediction_id,
                    "request_id": row.request_id,
                    "identity": row.identity,
                    "predicted_ms": row.duration_ms,
                    "reason": "no_exact_observation_identity",
                })
    status = ("completed" if points and not not_comparable and not unpaired_observations
              and not unpaired_predictions and not missing_observations
              else "partial")
    return {
        "schema": "mindie-sim.native-comparison/1",
        "status": status,
        "cohort_role": _campaign_value(campaign, "cohort_role", "unspecified"),
        "fixed_boundary": {
            "join": "native_operator+native_abi_sha256+boundary+rank/stream+conditions",
            "denominator": "observed_ms",
            "name_only_allowed": False,
            "family_average_allowed": False,
            "fusion_member_allocation_allowed": False,
        },
        "coverage": {
            "observations": len(observations),
            "predictions": len(predictions),
            "paired": len(points),
            "not_comparable": len(not_comparable),
            "not_comparable_observation_samples": sum(
                _integer(entry.get("samples", 0)) for entry in not_comparable),
            "unpaired_observations": len(unpaired_observations),
            "unpaired_predictions": len(unpaired_predictions),
            "excluded_observations": len(missing_observations),
        },
        "points": points,
        "not_comparable": not_comparable,
        "unpaired_observations": unpaired_observations,
        "unpaired_predictions": unpaired_predictions,
        "excluded_observations": missing_observations,
        "non_claims": [
            "descriptive_residual_not_acceptance",
            "no_name_only_pairing",
            "no_family_average_pass",
            "no_fused_member_allocation",
        ],
        "interpretation": [
            "Residuals are descriptive same-boundary differences, not acceptance.",
            "A name-only or family-level match is never emitted.",
            "A fused observation retains its semantic members and is not allocated.",
            "Unpaired and unresolved sides remain visible.",
        ],
    }
