# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C7 cross-run comparison for ``mindie-profile-summary/1`` reports.

[Role]
Pure read-only A/B comparison of C7 reports from ``analyze_profile``. Aligns
``window_accounting`` rows by ``(step, rank_id)`` across step, semantic-block,
and hierarchy metrics without reading DBs, contacting hosts, or re-running jobs.

[Invariants]
- Both inputs must declare ``schema_version == mindie-profile-summary/1``.
- Different declared clock domains block comparison. Absolute timeline ordering
  also requires complete coverage in a shared sourced reference domain.
- Partial windows re-aggregate strictly from common ``window_accounting`` rows;
  declared p50s that disagree with aligned row medians mark ``not_comparable``.
- Unmatched rows inside/outside the common boundary stay in
  ``unpaired_observations`` / ``excluded_observations``; missing values stay
  ``None`` and confidence intervals use only aligned ``(step, rank_id)`` pairs.
- Layer alignment requires stable sequence shape plus ``layer_id + ordinal``
  identity (never display names, DB hashes, or query cache metadata alone).

[Timeouts & Locks]
None: CPU-only in-memory comparison with zero locks, I/O, or sleeps.

[Side-Effect Policy]
No filesystem, network, process, or global-state mutation; inputs stay read-only.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from .compare_acceptance import (
    build_median_tables as build_median_tables,
)
from .compare_acceptance import (
    classify_operator_sequence as classify_operator_sequence,
)
from .compare_acceptance import (
    compare_run_binding,
)
from .compare_acceptance_helpers import _canon, _hash
from .compare_clock import (
    _OPTIONAL_SCENE,
    _RATIO_METRICS,
    _REQUIRED_SCENE,
    _ROW_METRICS,
    COMPARISON_SCHEMA,
    SUMMARY_SCHEMA,
    _clock_coverage_evidence,
    _clock_evidence,
    _cross_rank_projection,
    _input_identity,
    _lim,
    _normalize_summary,
    _rank_scope,
    _row_value,
    _scene,
    _schema_bad,
    _source_content,
    _steady_steps,
    _window_rows,
)
from .compare_diff_tables import _assemble_comparable_diff
from .compare_evidence import (
    _excluded_observations,
    _local_semantic_blocks,
    _local_step_accounting,
    _not_comparable,
    _observation_draft,
    _validate_accounting_conservation,
    observed_quantities,
    window_basis,
)

COMPARISON_AXES = ("graph-mode", "tp", "quantization")
_AXIS_FIELDS = {
    "graph_mode": "graph-mode", "capture_sizes": "graph-mode", "tp": "tp",
    "quantization": "quantization", "quantization_recipe_sha256": "quantization",
    "quantization_initialization": "quantization", "kv_cache_dtype": "quantization",
}
_SCENE_INVARIANTS = (
    "model", "model_config_sha256", "weights_mode", "device", "runtime", "shape",
    "batch_size", "concurrency", "request_concurrency", "batch_profile", "context", "input_tokens",
    "output_tokens", "pp", "ep", "ep_enabled", "static_kernel", "superkernel", "max_model_len",
    "max_num_seqs", "max_num_batched_tokens", "block_size", "chunked_prefill", "prefix_caching",
    "speculative_config_sha256",
)


def _compare_scene_field(field, left, right, axes, hard, limits):
    axis = _AXIS_FIELDS.get(field)
    entry = {"baseline": left, "candidate": right, "status": "match"}
    if left is None or right is None:
        entry["status"] = "unavailable"
        if field in (*_REQUIRED_SCENE, *_OPTIONAL_SCENE) or axis in axes:
            limits.append(_lim("scene_field_unavailable", f"scene.{field} is missing from at least one report",
                               field=f"scene.{field}"))
    elif _canon(left) != _canon(right):
        entry["status"] = "declared_change" if axis in axes else "mismatch"
        if axis not in axes:
            hard.append(_lim(f"scene_{field}_mismatch", f"scene.{field} differs",
                             field=f"scene.{field}", details={"baseline": left, "candidate": right}))
    return entry


def _check_checkpoint(scene, other_scene, axes, strict, hard, limits, entries):
    left, right = scene.get("checkpoint_identity"), other_scene.get("checkpoint_identity")
    if "quantization" in axes and left and right and left != right:
        entries["checkpoint_identity"] = {"baseline": left, "candidate": right,
                                         "status": "different_quantized_artifacts"}
        shared = scene.get("model_config_sha256")
        issue = _lim("checkpoint_lineage_unverified",
                     "quantized checkpoint lineage needs a shared source checkpoint identity")
        if strict or not shared or shared != other_scene.get("model_config_sha256"):
            (hard if strict else limits).append(issue)
    else:
        entries["checkpoint_identity"] = _compare_scene_field(
            "checkpoint_identity", left, right, axes, hard, limits,
        )
        if axes and (not left or not right):
            (hard if strict else limits).append(_lim(
                "checkpoint_identity_unavailable",
                "provide checkpoint identity in --baseline-scene-file and --candidate-scene-file",
            ))


def _same_replica_scope(baseline, candidate, matching, hard, limits, *, strict):
    sides = []
    for report in (baseline, candidate):
        scope = report.get("comparison_rank_scope")
        sides.append(scope if isinstance(scope, Mapping) else {})
    left, right = sides
    equivalent = bool(left.get("complete_replicas")) and left.get("complete_replicas") == right.get("complete_replicas")
    matching["replica_scope"] = {"baseline": left, "candidate": right,
                                  "status": "match" if equivalent else "unverified"}
    if not equivalent:
        issue = _lim("replica_scope_unverified", "select every rank of the same complete replicas on both sides")
        known_mismatch = left.get("complete_replicas") and right.get("complete_replicas")
        (hard if strict or known_mismatch else limits).append(issue)
    return equivalent


def _auto_scene(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve scene aliases from the report's declared capture metadata."""
    scene = dict(_scene(summary))
    for source in (summary.get("run_metadata"), summary.get("capture"), summary):
        if not isinstance(source, Mapping):
            continue
        for key, aliases in {
            "model": ("model", "model_id", "model_name"),
            "shape": ("shape", "input_shapes", "input_shape"),
            "framework": ("framework", "engine"), "phase": ("phase",),
            "tp": ("tp",), "dp": ("dp",), "graph_mode": ("graph_mode",),
        }.items():
            if scene.get(key) in (None, "", "unknown"):
                value = next((source[name] for name in aliases if source.get(name)), None)
                if value is not None:
                    scene[key] = value
    return scene


def _canonicalize_worker_rank(report: Mapping[str, Any]) -> dict[str, Any]:
    acc = report.get("step_accounting")
    if not isinstance(acc, Mapping):
        return dict(report)
    scope = acc.get("rank_scope")
    if not isinstance(scope, list) or len(scope) != 1:
        return dict(report)
    raw_id = str(scope[0])
    match = re.fullmatch(r"dev(-?\d+)_pid\d+_gen\d+", raw_id)
    if match is not None:
        old_id, new_id = raw_id, f"dev{match.group(1)}"
    elif re.fullmatch(r"prof_\d+_[0-9A-Za-z_]+", raw_id):
        old_id, new_id = raw_id, "prof_0"
    else:
        return dict(report)
    def remap(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return {new_id if key == old_id else key: remap(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [remap(value) for value in obj]
        return new_id if obj == old_id else obj

    rank_sections = {"step_accounting", "window_accounting", "by_rank", "cross_rank", "source_identity"}
    return {key: remap(value) if key in rank_sections else value for key, value in report.items()}


def _rank_source_identities(report: Mapping[str, Any]) -> dict[str, str | tuple[str, int, int]]:
    content = _source_content(report) or {}
    identities: dict[str, str | tuple[str, int, int]] = {
        rank: digest
        for field in ("db_files_sha256", "csv_files_sha256", "sources_sha256")
        for rank, digest in content.get(field, {}).items()
        if isinstance(digest, str) and digest
    }
    for rank, fingerprint in content.get("source_fingerprints", {}).items():
        if not isinstance(fingerprint, Mapping):
            continue
        digest = fingerprint.get("sha256")
        path, size, mtime = (fingerprint.get(key) for key in ("path", "size_bytes", "mtime_ns"))
        if isinstance(digest, str) and digest:
            identities[rank] = digest
        elif isinstance(path, str) and path and type(size) is int and type(mtime) is int:
            identities.setdefault(rank, (path, size, mtime))
    return identities


def _whole_capture_rows(report: Mapping[str, Any], ranks: list[str]) -> dict[str, Mapping[str, Any]] | None:
    raw = report.get("window_accounting")
    if not isinstance(raw, list):
        return None
    rows: dict[str, Mapping[str, Any]] = {}
    for row in raw:
        if not isinstance(row, Mapping) or "step" not in row or row["step"] is not None:
            return None
        rank = row.get("rank_id")
        if not isinstance(rank, str) or rank not in ranks or rank in rows:
            return None
        rows[rank] = row
    return rows if set(rows) == set(ranks) else None


def _compare_whole_capture(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], matching: Mapping[str, Any],
    hard: list[dict[str, Any]], limits: list[dict[str, Any]],
    *, applicability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ranks = matching["rank_scope"]
    common = ranks["common"] or []
    scope = {**(applicability or {}), "scope": "whole_capture", "compared_ranks": common,
             "compared_steps": [], "input_identity": matching["input"]["status"]}
    if hard or scope.get("report_integrity") == "failed":
        return _not_comparable(matching, scope, hard, limits)
    if window_basis(baseline) != "whole_capture" or window_basis(candidate) != "whole_capture":
        hard.append(_lim("capture_scope_mismatch", "whole-capture and step evidence have different scopes"))
        return _not_comparable(matching, scope, hard, limits)
    b_rows = _whole_capture_rows(baseline, ranks["baseline"])
    c_rows = _whole_capture_rows(candidate, ranks["candidate"])
    if b_rows is None or c_rows is None:
        hard.append(_lim("whole_capture_rows_invalid", "each rank requires one whole-capture row with a null step"))
        return _not_comparable(matching, scope, hard, limits)
    fields = (*_ROW_METRICS.values(), *_RATIO_METRICS)
    compared = False
    partial = bool(limits)
    by_rank = {}
    for rank in common:
        metrics = {}
        for field in fields:
            left, right = _row_value(b_rows[rank], field), _row_value(c_rows[rank], field)
            delta = right - left if left is not None and right is not None else None
            compared |= delta is not None
            partial |= delta is None
            metrics[field] = {"baseline": left, "candidate": right, "delta": delta}
        by_rank[rank] = metrics
    if not compared:
        hard.append(_lim("whole_capture_metrics_unavailable", "no paired whole-capture metric was measured"))
    result = _not_comparable(matching, scope, hard, limits)
    result["whole_capture"] = {"by_rank": by_rank}
    if compared:
        result.update(comparable=True, partial=partial,
                      status="comparable_with_limitations" if partial else "comparable")
    return result


def _compare_tp_capture(baseline, candidate, matching, applicability, hard, limits):
    if applicability.get("report_integrity") == "failed":
        return _not_comparable(matching, applicability, hard, limits)
    replica_scope = matching["replica_scope"]
    rank_scope = matching["rank_scope"]
    spans = {}
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        rows = _whole_capture_rows(report, rank_scope[label])
        ranks_by_replica = replica_scope[label].get("rank_ids_by_replica", {})
        if len(replica_scope[label]["complete_replicas"]) == 1 and not ranks_by_replica:
            ranks_by_replica = {str(replica_scope[label]["complete_replicas"][0]): rank_scope[label]}
        spans[label] = {}
        for replica, ranks in ranks_by_replica.items():
            values = [_row_value(rows.get(rank, {}), "observed_event_span_ms") for rank in ranks] if rows else []
            if values and all(value is not None for value in values):
                spans[label][replica] = max(values)
    by_replica = {}
    for replica in map(str, replica_scope["baseline"]["complete_replicas"]):
        left, right = spans["baseline"].get(replica), spans["candidate"].get(replica)
        if left is None or right is None:
            hard.append(_lim("whole_capture_metrics_unavailable", f"replica {replica} lacks complete device spans"))
            continue
        by_replica[replica] = {"observed_event_span_ms": {
            "baseline": left, "candidate": right, "delta": right - left,
        }}
    result = _not_comparable(matching, applicability, hard, limits)
    result["whole_capture"] = {"basis": "max_rank_local_event_span", "by_replica": by_replica}
    if not hard:
        result.update(comparable=True, partial=bool(limits),
                      status="comparable_with_limitations" if limits else "comparable")
    return result


def _auto_identity_available(field: str, value: Any) -> bool:
    if not value or isinstance(value, bool):
        return False
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"", "unknown", "none", "auto", "generic", "default", "model", "transformer", "ascend_observed"}:
            return False
        pattern = r"transformer_\d+l" if field == "model" else r"ranks=\d+_steps=\d+"
        return re.fullmatch(pattern, value) is None
    if field != "shape":
        return False
    if isinstance(value, Mapping):
        scope_keys = {"rank", "ranks", "rank_count", "rank_scope", "step", "steps", "step_count", "steady_steps"}
        return bool(value.keys() - scope_keys)
    return isinstance(value, (list, tuple))


def _compare_profiles(
    baseline: Any, candidate: Any, *, require_binding: bool = True,
    require_input_identity: bool = True, auto_scene: bool = False,
    diff_mode: Literal["strict", "quick"] = "strict", axes: Sequence[str] = (),
) -> dict[str, Any]:
    """Compare C7 reports using verified workload identity and run binding by default."""
    hard: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    matching: dict[str, Any] = {"axes": list(dict.fromkeys(axes))}
    applicability: dict[str, Any] = {}
    for label, summary in (("baseline", baseline), ("candidate", candidate)):
        problem = _schema_bad(summary, label)
        if problem:
            hard.append(problem)
    if hard:
        return _not_comparable(matching, applicability, hard, limits)
    assert isinstance(baseline, Mapping) and isinstance(candidate, Mapping)

    baseline, candidate = _normalize_summary(baseline), _normalize_summary(candidate)
    violations = [
        *_validate_accounting_conservation(baseline, "baseline"),
        *_validate_accounting_conservation(candidate, "candidate"),
    ]
    if violations:
        hard.extend(violations)
        applicability.update(report_integrity="failed", integrity_violations=[v["message"] for v in violations])
    if auto_scene:
        baseline = _canonicalize_worker_rank(baseline)
        candidate = _canonicalize_worker_rank(candidate)
    scene = _auto_scene(baseline) if auto_scene else _scene(baseline)
    other_scene = _auto_scene(candidate) if auto_scene else _scene(candidate)
    scene_source = scene.get("scene_source")
    auto_matched = auto_scene
    if auto_scene:
        for field in ("model", "shape"):
            left, right = scene.get(field), other_scene.get(field)
            if not _auto_identity_available(field, left) or not _auto_identity_available(field, right):
                hard.append(_lim(f"auto_scene_{field}_missing", f"auto scene requires {field} evidence for both runs"))
                auto_matched = False
            elif (canonical := _canon(left)) is None or canonical != _canon(right):
                hard.append(_lim(f"auto_scene_{field}_mismatch", f"auto scene found different {field} evidence"))
                auto_matched = False
        baseline, candidate = {**baseline, "scene": scene}, {**candidate, "scene": other_scene}
        matching["scene_source"] = "auto"
    elif scene_source != "provided" or other_scene.get("scene_source") != "provided":
        scene_issues = hard if diff_mode == "strict" else limits
        scene_issues.append(_lim("scene_not_provided", "scene facts were not provided; no scene match is assumed",
                         details={"baseline_scene_source": scene_source,
                                  "candidate_scene_source": other_scene.get("scene_source")}))
    entries = {}
    for field in dict.fromkeys((*_REQUIRED_SCENE, *_OPTIONAL_SCENE, *_SCENE_INVARIANTS, *_AXIS_FIELDS)):
        left, right = scene.get(field), other_scene.get(field)
        if field == "graph_mode":
            aliases = {"none": "eager", "full_decode_only": "full_decode", "decode_only_graph_capture": "full_decode"}
            left = aliases.get(left.lower(), left.lower()) if isinstance(left, str) else left
            right = aliases.get(right.lower(), right.lower()) if isinstance(right, str) else right
        entry = _compare_scene_field(field, left, right, axes, hard, limits)
        if entry["status"] == "unavailable" and field in _REQUIRED_SCENE and not auto_scene and diff_mode == "strict":
            hard.append(_lim(f"scene_{field}_unavailable",
                             f"provide scene.{field} using --baseline-scene-file and --candidate-scene-file"))
        entries[field] = entry
    _check_checkpoint(scene, other_scene, axes, diff_mode == "strict", hard, limits, entries)
    for axis, field in (("graph-mode", "graph_mode"), ("tp", "tp"), ("quantization", "quantization")):
        if axis in axes and entries[field]["status"] == "unavailable":
            (hard if diff_mode == "strict" else limits).append(_lim(
                "declared_axis_unverified", f"scene.{field} is required on both arms to establish --axis {axis}",
            ))
    matching["scene"] = entries

    b_basis, c_basis = window_basis(baseline), window_basis(candidate)
    independent_windows = bool({"measured_forward", "inferred_cadence", "request_overlap"} & {b_basis, c_basis})
    matching["window_basis"] = {"baseline": b_basis, "candidate": c_basis}
    if b_basis is not None and c_basis is not None and b_basis != c_basis:
        hard.append(_lim("window_basis_mismatch", "use matching --full-range or per-side --steps-file scope"))
    if "inferred_cadence" in (b_basis, c_basis):
        (hard if diff_mode == "strict" else limits).append(_lim(
            "inferred_step_windows",
            "provide --baseline-steps-file and --candidate-steps-file to bind explicit step windows",
        ))
    if "mixed_rank_local_windows" in (b_basis, c_basis):
        hard.append(_lim("mixed_rank_local_windows", "use the same window basis for all selected ranks"))
    if "request_overlap" in (b_basis, c_basis):
        (hard if diff_mode == "strict" else limits).append(_lim(
            "request_overlap_unpaired",
            "Primary-to-primary intervals lack paired scheduler steps. Their distributions are diagnostic only.",
        ))

    b_clock, c_clock = scene.get("clock_domain"), other_scene.get("clock_domain")
    b_clock_names, c_clock_names = _clock_evidence(baseline), _clock_evidence(candidate)
    clock_entry = {
        "baseline": b_clock,
        "candidate": c_clock,
        "status": "match",
        "gates": ["cross_machine_timeline_alignment"],
        "duration_distribution_gate": False,
        "timeline_alignment_available": False,
        "timeline_alignment_basis": None,
        "timeline_alignment_reason": None,
        "legacy_rank_clock_names": {
            "baseline": b_clock_names,
            "candidate": c_clock_names,
        },
        "metric_policy": {
            "duration_distributions": "requires_no_declared_scene_clock_mismatch",
            "absolute_timeline_alignment": "requires_equal_known_scene_clock_and_sourced_shared_reference",
            "event_ordering": "requires_equal_known_scene_clock_and_sourced_shared_reference",
            "source_clock_mapping": "scene.clock_domain alone is not a source mapping; "
                                    "window_accounting.clock_coverage must cover every aligned event "
                                    "with one shared sourced reference domain",
        },
        "basis": "local durations remain valid without cross-domain mapping; "
                 "absolute cross-machine timelines/ordering require sourced alignment",
        "cross_rank_evidence": {
            "baseline": _cross_rank_projection(baseline),
            "candidate": _cross_rank_projection(candidate),
        },
    }

    def known_clock(value: Any) -> bool:
        return value not in (None, "", "unknown")

    if not known_clock(b_clock) or not known_clock(c_clock):
        clock_entry["status"] = "unknown"
        clock_entry["timeline_alignment_reason"] = "scene_clock_domain_unknown"
        limits.append(
            _lim(
                "clock_domain_unknown",
                "clock_domain is unknown; duration distributions remain comparable, "
                "but cross-machine timeline alignment is unavailable",
                field="scene.clock_domain",
            )
        )
    elif b_clock != c_clock:
        clock_entry["status"] = "mismatch"
        clock_entry["duration_distribution_gate"] = True
        clock_entry["timeline_alignment_reason"] = "scene_clock_domain_mismatch"
        hard.append(
            _lim(
                "clock_domain_mismatch",
                "the reports declare different clock domains",
                field="scene.clock_domain",
                details={"baseline": b_clock, "candidate": c_clock},
            )
        )
    else:
        # Scene labels match, but the fixed-scope source coverage is evaluated
        # only after the common step/rank rows are known.
        clock_entry["status"] = "match"
    matching["clock_domain"] = clock_entry

    b_input, c_input = _input_identity(baseline), _input_identity(candidate)
    input_entry = {
        "baseline_sha256": _hash(b_input) if b_input is not None else None,
        "candidate_sha256": _hash(c_input) if c_input is not None else None,
        "status": "unavailable",
    }
    input_issues = hard if require_input_identity else limits
    if b_input is None and c_input is None and auto_matched:
        input_entry["status"] = "model_shape_match"
    elif b_input is None and c_input is None:
        input_issues.append(_lim("input_identity_unavailable",
                           "C7 reports do not carry an input signature; workload equality is unverified"))
    elif b_input is None or c_input is None:
        input_issues.append(_lim("input_identity_incomplete",
                           "only one report declares scene.input_signature"))
    elif input_entry["baseline_sha256"] is None or input_entry["candidate_sha256"] is None:
        input_issues.append(_lim("input_identity_unhashable",
                           "scene.input_signature cannot be canonicalized for exact comparison"))
    elif input_entry["baseline_sha256"] != input_entry["candidate_sha256"]:
        input_entry["status"] = "mismatch"
        hard.append(_lim("input_identity_mismatch", "input signatures differ"))
    else:
        input_entry["status"] = "match"
    matching["input"] = input_entry

    binding_entry, binding_hard, binding_limits = compare_run_binding(
        baseline, candidate, required=require_binding
    )
    matching["run_binding"] = binding_entry
    if "quantization" in axes and binding_entry["fields"]["dtype"]["status"] == "mismatch":
        binding_entry["fields"]["dtype"]["status"] = "declared_change"
        binding_hard = [item for item in binding_hard if item.get("field") != "scene.dtype"]
        if all(field["status"] in {"match", "declared_change"} for field in binding_entry["fields"].values()):
            binding_entry["status"] = "match"
    hard.extend(binding_hard)
    limits.extend(binding_limits)

    b_ranks, b_rank_problem = _rank_scope(baseline)
    c_ranks, c_rank_problem = _rank_scope(candidate)
    rank_entry = {"baseline": b_ranks, "candidate": c_ranks, "common": None, "status": "unknown"}
    matching["rank_scope"] = rank_entry
    if "tp" in axes and entries["tp"]["status"] == "declared_change":
        equivalent = _same_replica_scope(baseline, candidate, matching, hard, limits, strict=diff_mode == "strict")
        if b_rank_problem or c_rank_problem:
            hard.extend(issue for issue in (b_rank_problem, c_rank_problem) if issue)
        applicability["scope"] = "independent rank-local distributions across each selected replica"
        result = _not_comparable(matching, applicability, hard, limits)
        if not hard:
            verified = (equivalent and binding_entry["status"] == "match"
                        and input_entry["status"] == "match" and not independent_windows)
            if verified and b_basis == c_basis == "whole_capture":
                return _compare_tp_capture(baseline, candidate, matching, applicability, hard, limits)
            result.update(comparable=verified, partial=bool(limits) or not verified,
                          status="comparable_with_limitations" if verified else "diagnostic_only")
        return result

    if b_rank_problem or c_rank_problem:
        hard.extend(item for item in (b_rank_problem, c_rank_problem) if item)
    else:
        assert b_ranks is not None and c_ranks is not None
        common_ranks = sorted(set(b_ranks) & set(c_ranks))
        rank_entry["common"] = common_ranks
        if not common_ranks:
            rank_entry["status"] = "disjoint"
            hard.append(_lim("rank_scope_disjoint", "the reports share no rank_id"))
        elif b_ranks == c_ranks:
            rank_entry["status"] = "match"
        else:
            rank_entry["status"] = "partial_overlap"
            if diff_mode == "strict":
                hard.append(_lim("rank_scope_mismatch", "strict comparison requires identical rank scopes"))
            else:
                limits.append(_lim("rank_scope_partial_overlap",
                                   "rank scopes differ; only the common rank_id set is compared",
                                   details={"baseline": b_ranks, "candidate": c_ranks}))

    diagnostic = (
        input_entry["status"] not in {"match", "model_shape_match"}
        or binding_entry["status"] != "match"
        or bool(axes) and rank_entry["status"] != "match"
        or "inferred_cadence" in (b_basis, c_basis) or "request_overlap" in (b_basis, c_basis)
    ) and not hard
    if "whole_capture" in (b_basis, c_basis):
        result = _compare_whole_capture(baseline, candidate, matching, hard, limits, applicability=applicability)
        if diagnostic and result["comparable"]:
            result.update(status="diagnostic_only", comparable=False, partial=True)
        return result
    if independent_windows:
        applicability.update(scope="independent rank-local window distributions",
                             compared_ranks=rank_entry["common"] or [], compared_steps=[])
        limits.append(_lim("rank_local_windows_unpaired",
                           "auto-selected rank-local windows provide distributions without paired steps"))
        if not hard:
            left = observed_quantities(baseline)["device_window_span_ms_by_rank"]
            right = observed_quantities(candidate)["device_window_span_ms_by_rank"]
            if not any(left.get(rank, {}).get("sample_count") and right.get(rank, {}).get("sample_count")
                       for rank in applicability["compared_ranks"]):
                hard.append(_lim("rank_local_window_metrics_unavailable",
                                 "no common rank has measured window spans in both reports"))
        result = _not_comparable(matching, applicability, hard, limits)
        if not hard:
            result.update(comparable=not diagnostic, partial=True,
                          status="diagnostic_only" if diagnostic else "comparable_with_limitations")
        return result

    # Invalid external containers are already reported by rank/step checks;
    # still preserve the remaining comparison receipt instead of dereferencing them.
    b_accounting, c_accounting = baseline.get("step_accounting"), candidate.get("step_accounting")
    b_slow = b_accounting.get("slowest_rank") if isinstance(b_accounting, Mapping) else None
    c_slow = c_accounting.get("slowest_rank") if isinstance(c_accounting, Mapping) else None
    slowest = {
        "baseline": b_slow.get("rank_id") if isinstance(b_slow, Mapping) else None,
        "candidate": c_slow.get("rank_id") if isinstance(c_slow, Mapping) else None,
        "status": "unavailable",
    }
    if slowest["baseline"] is not None and slowest["candidate"] is not None:
        slowest["status"] = "match" if slowest["baseline"] == slowest["candidate"] else "changed"
    matching["slowest_rank"] = slowest

    b_steps, b_step_problem = _steady_steps(baseline)
    c_steps, c_step_problem = _steady_steps(candidate)
    step_entry: dict[str, Any] = {
        "baseline": b_steps, "candidate": c_steps, "common": None, "missing": [],
        "alignment": None, "basis": None, "status": "unknown",
    }
    matching["steps"] = step_entry
    if b_step_problem or c_step_problem:
        hard.extend(item for item in (b_step_problem, c_step_problem) if item)

    common_steps = sorted(set(b_steps or []) & set(c_steps or []))
    common_ranks = sorted(set(b_ranks or []) & set(c_ranks or []))
    step_entry["common"] = common_steps
    if set(b_steps or []) == set(c_steps or []) and common_steps:
        step_entry["status"] = "same_steps"
    elif common_steps:
        step_entry["status"] = "partial_overlap"
        limits.append(_lim("partial_step_overlap",
                           "steady steps differ; only common steps are compared",
                           details={"baseline": b_steps, "candidate": c_steps}))
    else:
        step_entry["status"] = "disjoint"
        hard.append(_lim("steady_step_windows_disjoint", "the reports share no steady step"))
    if not common_steps or not common_ranks:
        step_entry["alignment"] = "not_comparable"
        step_entry["basis"] = "not_comparable"

    b_rows, b_row_limits = _window_rows(baseline)
    c_rows, c_row_limits = _window_rows(candidate)
    limits.extend(b_row_limits)
    limits.extend(c_row_limits)
    if b_rows is None or c_rows is None:
        hard.append(_lim("window_accounting_unavailable", "both reports need window_accounting rows"))
        hard_codes = [str(item.get("code")) for item in hard if item.get("code")]
        observation_rows = _observation_draft(
            b_rows, c_rows, common_steps, common_ranks, [], hard_codes
        )
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result

    expected_keys = [
        (step, rank) for step in common_steps for rank in common_ranks
    ]
    missing = [key for key in expected_keys if key not in b_rows or key not in c_rows]
    aligned = [key for key in expected_keys if key in b_rows and key in c_rows]
    if diff_mode == "strict" and b_basis == c_basis == "explicit_steps":
        b_sources, c_sources = _rank_source_identities(baseline), _rank_source_identities(candidate)
        for step, rank in aligned:
            left, right = b_rows[step, rank], c_rows[step, rank]
            if all(type(row.get(field)) is int for row in (left, right)
                   for field in ("window_start_ns", "window_end_ns")):
                baseline_ns = left["window_end_ns"] - left["window_start_ns"]
                candidate_ns = right["window_end_ns"] - right["window_start_ns"]
                if baseline_ns != candidate_ns:
                    hard.append(_lim(
                        "explicit_window_duration_mismatch", "explicit step window durations differ",
                        details={"step": step, "rank_id": rank, "baseline_ns": baseline_ns,
                                 "candidate_ns": candidate_ns},
                    ))
                elif (rank in b_sources and b_sources[rank] == c_sources.get(rank)
                      and left["window_start_ns"] != right["window_start_ns"]):
                    hard.append(_lim(
                        "explicit_window_bounds_mismatch", "explicit bounds differ for the same source and step",
                        details={"step": step, "rank_id": rank,
                                 "baseline": [left["window_start_ns"], left["window_end_ns"]],
                                 "candidate": [right["window_start_ns"], right["window_end_ns"]]},
                    ))
    step_entry["missing"] = [{"step": step, "rank_id": rank} for step, rank in missing]
    unpaired_observations: list[dict[str, Any]] = []
    for step, rank in missing:
        b_row, c_row = b_rows.get((step, rank)), c_rows.get((step, rank))
        present_rows = {
            side: dict(row)
            for side, row in (("baseline", b_row), ("candidate", c_row))
            if row is not None
        }
        unpaired_observations.append({
            "step": step,
            "rank_id": rank,
            "present_in": [side for side in ("baseline", "candidate") if side in present_rows],
            "absent_from": [side for side in ("baseline", "candidate") if side not in present_rows],
            "present_rows": present_rows,
        })
    excluded_observations = _excluded_observations(
        b_rows, c_rows, common_steps, common_ranks
    )
    hard_codes = [str(item.get("code")) for item in hard if item.get("code")]
    observation_rows = _observation_draft(
        b_rows, c_rows, common_steps, common_ranks, missing, hard_codes
    )
    if missing:
        limits.append(_lim("incomplete_common_observations",
                           "some common step/rank observations are absent; they are excluded, not imputed",
                           details={"missing": step_entry["missing"]}))
    applicability.update({
        "scope": "common steady steps and common rank_id set",
        "baseline_steps": b_steps,
        "candidate_steps": c_steps,
        "compared_steps": common_steps,
        "baseline_ranks": b_ranks,
        "candidate_ranks": c_ranks,
        "compared_ranks": common_ranks,
        "aligned_observation_count": len(aligned),
        "missing_observation_count": len(missing),
        "unpaired_observation_count": len(unpaired_observations),
        "excluded_observation_count": len(excluded_observations),
        "step_basis": step_entry.get("basis"),
        "input_identity": input_entry["status"],
        "notes": [],
    })
    if hard:
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["unpaired_observations"] = unpaired_observations
        result["excluded_observations"] = excluded_observations
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result
    assert b_steps is not None and c_steps is not None
    assert b_ranks is not None and c_ranks is not None
    step_entry["alignment"] = "complete" if not missing else "incomplete"
    if not aligned:
        applicability["aligned_observation_count"] = 0
        hard.append(_lim("no_aligned_window_observations",
                         "no common step/rank observation exists in both reports"))
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["unpaired_observations"] = unpaired_observations
        result["excluded_observations"] = excluded_observations
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result
    b_clock_coverage = _clock_coverage_evidence(b_rows, aligned, "baseline")
    c_clock_coverage = _clock_coverage_evidence(c_rows, aligned, "candidate")
    clock_entry["source_clock_evidence"] = {
        "basis": "window_accounting.clock_coverage",
        "scope": "all_aligned_window_rows",
        "baseline": b_clock_coverage,
        "candidate": c_clock_coverage,
        "union_span": {
            name: (evidence.get("clock_union_span")
                   if (evidence := clock_entry["cross_rank_evidence"].get(name)) else None)
            for name in ("baseline", "candidate")
        },
    }
    if clock_entry.get("status") == "match":
        coverage_reason = ""
        unavailable_reasons = [
            str(item.get("reason") or "clock_coverage_incomplete")
            for item in (b_clock_coverage, c_clock_coverage)
            if not item.get("available")
        ]
        if "clock_coverage_evidence_absent" in unavailable_reasons:
            # Missing endpoint proof is a named gap on either side; a partial
            # mapping on the other side must not hide it.
            coverage_reason = "clock_coverage_evidence_absent"
        elif unavailable_reasons:
            coverage_reason = unavailable_reasons[0]
        elif b_clock_coverage.get("reference_domain") != c_clock_coverage.get("reference_domain"):
            coverage_reason = "clock_reference_domain_mismatch"
        if coverage_reason:
            clock_entry["timeline_alignment_available"] = False
            clock_entry["timeline_alignment_reason"] = coverage_reason
        else:
            clock_entry["timeline_alignment_available"] = True
            clock_entry["timeline_alignment_basis"] = (
                "all_aligned_window_rows_shared_reference_domain:"
                + str(b_clock_coverage["reference_domain"])
            )
    exact = (set(b_steps) == set(c_steps) and set(b_ranks) == set(c_ranks) and not missing)
    step_entry["basis"] = "declared_p50" if exact else "recomputed_from_window_accounting"
    applicability.update({
        "scope": "common steady steps and common rank_id set",
        "baseline_steps": b_steps,
        "candidate_steps": c_steps,
        "compared_steps": common_steps,
        "baseline_ranks": b_ranks,
        "candidate_ranks": c_ranks,
        "compared_ranks": common_ranks,
        "aligned_observation_count": len(aligned),
        "missing_observation_count": len(missing),
        "unpaired_observation_count": len(unpaired_observations),
        "excluded_observation_count": len(excluded_observations),
        "step_basis": step_entry["basis"],
        "input_identity": input_entry["status"],
        "notes": [],
    })
    if not exact:
        applicability["notes"].append(
            "medians are re-aggregated from aligned window_accounting observations"
        )
    if input_entry["status"] not in {"match", "model_shape_match"}:
        applicability["notes"].append("workload identity is unverified")

    result = _assemble_comparable_diff(aligned=aligned, applicability=applicability, b_rows=b_rows, baseline=baseline, c_rows=c_rows, candidate=candidate, clock_entry=clock_entry, exact=exact, excluded_observations=excluded_observations, hard=hard, limits=limits, matching=matching, observation_rows=observation_rows, step_entry=step_entry, unpaired_observations=unpaired_observations)
    if diagnostic and result["comparable"]:
        result.update(status="diagnostic_only", comparable=False, partial=True)
    return result


def compare_profiles(
    baseline: Any, candidate: Any, *, require_binding: bool = True,
    require_input_identity: bool = True, auto_scene: bool = False,
    diff_mode: Literal["strict", "quick"] = "strict", axes: Sequence[str] = (),
) -> dict[str, Any]:
    """Compare profile reports under explicitly declared experimental axes."""
    unknown_axes = set(axes) - set(COMPARISON_AXES)
    if unknown_axes:
        raise ValueError(f"unknown comparison axes: {sorted(unknown_axes)}")
    result = _compare_profiles(
        baseline, candidate, require_binding=require_binding, require_input_identity=require_input_identity,
        auto_scene=auto_scene, diff_mode=diff_mode, axes=axes,
    )
    if isinstance(baseline, Mapping) and isinstance(candidate, Mapping):
        result["observed_quantities"] = {
            "baseline": observed_quantities(baseline), "candidate": observed_quantities(candidate),
        }
    return result


__all__ = ["COMPARISON_SCHEMA", "SUMMARY_SCHEMA", "compare_profiles"]
