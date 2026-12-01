# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""C7 ``mindie-profile-summary/1`` report assembly.

[Role]
  Turn measured observations into the compact, data-traceable C7 JSON
  contract consumed by other MindIE packages.  The report separates wall,
  busy union, kernel sum, exposed communication, host/idle gap, seven semantic
  blocks, rank medians, and the slowest rank.

[Invariants]
  * Missing data is ``None``; the report never substitutes zero or a model
    prediction for a measurement.
  * Modeling fields stay ``unmodeled`` unless ``analyze_profile`` receives an
    explicit provider and complete user-supplied kernel inputs; the report
    itself never invents an ideal lower bound or predicted time.
  * Every hotspot carries source sha256/table/filter/task ids where available;
    bounded locator samples are marked separately from full measured totals.
  * Every share states its denominator explicitly: block shares use attributed
    block-union time and hotspot shares use device-activity-sum time.
  * ``steady_steps`` contains only caller-supplied steps; untagged windows stay
    untagged in ``window_accounting``.
  * Every window retains its clock-coverage receipt (clipped/comparable counts
    and sourced reference domains); rank names alone never imply shared clocks.

[Timeouts & Locks]
  O(n log n) medians and sorts over bounded events; optional atomic JSON write.

[Side-Effect Policy]
  Writes only the requested output JSON via a temporary file + ``os.replace``;
  no network and no mutation of source artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Sequence

from mindie_agent.profiler.sources.assets import write_json_atomic
from mindie_agent.profiler.sources.events import Observation, PARSER_VERSION, REPORT_SCHEMA, SourceRef

from .accounting import percentile
from .classify import ALL_BLOCKS, EVENT_BLOCKS, MAPPING_RULES, MODEL_BLOCKS, model_block
from .cross_rank import (
    _observation_accounting,
    _reference_projections,
    aggregate_observations,
    cross_rank_stats,
    p50,
)
from .report_sections import (
    _bound_family, _clock_coverage, _execution_engine, _filter_sql, _hotspot_key,
    _hotspots, _id_list, _metric_definitions, _ms, _schema_version, _source_kind,
    _source_sha_map,
)

def _comparison_projection(observations: Sequence[Observation]):
    """Return the common reference, its per-window projection and completeness.

    A projection exists only when CLOCK declared one common reference and every
    selected observation contributed at least one mapped event.  ``complete``
    is stricter: every usable window must have mapped all of its contribution.
    A partial mapping keeps its local duration as the comparison value.
    """
    reference_data = _reference_projections(observations)
    if reference_data is None:
        return "local", None, False
    domain, projections = reference_data
    usable = [obs for obs in observations if obs.accounting.available]
    complete = bool(usable) and all(
        projections.get(id(obs), {}).get("complete") for obs in usable
    )
    return domain, projections, complete

def _window_accounting(observations: Sequence[Observation]) -> list[dict]:
    # Duration-distribution summaries above this row are computed in the
    # common reference domain when CLOCK supplies a complete mapping.  Carry
    # the same projected accounting on the selected window row so a consumer
    # can check the declaration against the exact domain it was produced from.
    # Local durations remain on the existing fields; no value is overwritten.
    comparison_domain, projections, comparison_complete = _comparison_projection(
        observations
    )
    rows: list[dict] = []
    for observation in observations:
        accounting = observation.accounting
        projected = _observation_accounting(observation, projections)
        rows.append(
            {
                "rank_id": observation.rank_id,
                "rank_index": observation.rank_index,
                "step": observation.window.step,
                "label": observation.window.label,
                "window_origin_ns": observation.window.start_ns,
                "window_start_ns": observation.window.start_ns,
                "window_end_ns": observation.window.end_ns,
                "window_start_us": 0.0,
                "window_end_us": round(observation.window.span_ns / 1000.0, 3),
                "event_count": accounting.event_count,
                "complete_event_count": accounting.complete_event_count,
                "clipped_event_count": accounting.clipped_event_count,
                "comm_event_count": accounting.comm_event_count,
                "stream_count": accounting.stream_count,
                "request_wall_ms": _ms(accounting.request_wall_ns),
                "window_duration_ms": _ms(accounting.window_span_ns),
                "observed_event_span_ms": _ms(accounting.observed_event_span_ns),
                "device_busy_union_ms": _ms(accounting.busy_union_ns),
                "device_activity_sum_ms": _ms(accounting.device_activity_sum_ns),
                "exposed_comm_ms": _ms(accounting.exposed_comm_ns),
                "device_uncovered_ms": _ms(accounting.device_uncovered_ns),
                "host_dispatch_gap_ms": _ms(accounting.host_dispatch_gap_ns),
                "total_cost_ms": _ms(accounting.total_cost_ns),
                "exposed_aicpu_ms": _ms(accounting.exposed_aicpu_ns),
                "underfeed_bubble_ratio": accounting.underfeed_ratio,
                "aicpu_exposed_ratio": accounting.aicpu_exposed_ratio,
                "coverage_ratio": accounting.coverage_ratio,
                "largest_internal_bubble_ms": _ms(accounting.largest_internal_bubble_ns),
                "block_union_ms": {
                    block: (_ms(accounting.block_union_ns.get(block)) if accounting.available else None)
                    for block in ALL_BLOCKS
                },
                "block_share_pct": {
                    block: accounting.block_share_pct.get(block) for block in ALL_BLOCKS
                },
                "comparison_domain": comparison_domain,
                "comparison_complete": comparison_complete,
                "comparison_event_count": projected.event_count,
                "comparison_observed_event_span_ms": _ms(projected.observed_event_span_ns),
                "comparison_device_busy_union_ms": _ms(projected.busy_union_ns),
                "comparison_device_activity_sum_ms": _ms(projected.device_activity_sum_ns),
                "comparison_exposed_comm_ms": _ms(projected.exposed_comm_ns),
                "comparison_device_uncovered_ms": _ms(projected.device_uncovered_ns),
                "comparison_total_cost_ms": _ms(projected.total_cost_ns),
                "comparison_underfeed_bubble_ratio": projected.underfeed_ratio,
                "comparison_aicpu_exposed_ratio": projected.aicpu_exposed_ratio,
                "comparison_coverage_ratio": projected.coverage_ratio,
                "comparison_block_union_ms": {
                    block: (_ms(projected.block_union_ns.get(block)) if projected.available else None)
                    for block in ALL_BLOCKS
                },
                "comparison_block_share_pct": {
                    block: projected.block_share_pct.get(block) for block in ALL_BLOCKS
                },
                "clock_coverage": _clock_coverage(observation),
                "source": {
                    "kind": observation.source.kind,
                    "basename": observation.source.basename,
                    "sha256": observation.source.sha256,
                    "schema_version": observation.source.schema_version,
                },
                "query": {
                    "rows_read": observation.stats.rows_read,
                    "rows_selected": observation.stats.rows_selected,
                    "bad_rows": observation.stats.bad_rows,
                    "elapsed_ms": observation.stats.elapsed_ms,
                },
            }
        )
    return rows

def _block_breakdown(observations: Sequence[Observation]) -> list[dict]:
    # The step summary above uses CLOCK's reference projection when the mapping
    # is complete.  Keep the block table in that same domain so a consumer can
    # check one declared block p50 against one projected row; a partial mapping
    # falls back to the local window accounting that remains valid on its own.
    _domain, projections, complete = _comparison_projection(observations)

    def accounting_for(observation: Observation):
        if complete:
            return _observation_accounting(observation, projections)
        return observation.accounting

    usable = [obs for obs in observations if accounting_for(obs).available]
    denominators = [
        sum(
            accounting_for(obs).block_union_ns.get(block) or 0
            for block in EVENT_BLOCKS
        )
        for obs in usable
    ]
    denominator_ms_p50 = p50(_ms(value) for value in denominators)
    rows: list[dict] = []
    for block in ALL_BLOCKS:
        values = [
            _ms(accounting_for(obs).block_union_ns.get(block))
            for obs in usable
            if accounting_for(obs).block_union_ns.get(block) is not None
        ]
        shares = [
            accounting_for(obs).block_share_pct.get(block)
            for obs in usable
            if accounting_for(obs).block_share_pct.get(block) is not None
        ]
        rows.append(
            {
                "block": block,
                "busy_union_ms_p50": p50(values),
                "share_of_busy_pct": p50(shares),
                "mapping_rule": MAPPING_RULES[block],
                "event_count": sum(
                    accounting_for(obs).block_event_count.get(block, 0) for obs in usable
                ),
                "share_denominator": "sum_of_attributed_block_unions",
                "share_denominator_ms_p50": denominator_ms_p50,
                "basis": (
                    "device uncovered = observed event span - device busy union"
                    if block == "Host_Gap"
                    else "per-block union; shares normalised over attributed block unions"
                ),
            }
        )
    return rows


def _segment_by_threshold(raw: list[Any], gaps: list[int], threshold: int) -> list[list[Any]]:
    cuts = [idx for idx, gap in enumerate(gaps, 1) if gap >= threshold]
    if not cuts:
        return []
    bounds = [0, *cuts, len(raw)]
    segments = [raw[left:right] for left, right in zip(bounds[:-1], bounds[1:]) if right - left >= 6]
    if not segments:
        return []
    max_len = max(len(seg) for seg in segments)
    min_len = max(6, max_len // 3) if max_len >= 36 else 6
    return [seg for seg in segments if len(seg) >= min_len]


def _candidate_step_windows(events: Sequence[Any]) -> list[tuple[list[Any], bool]]:
    raw = list(events[:4096])
    if len(raw) < 12:
        return [(raw, False)]
    gaps = [max(0, raw[idx].start_ns - raw[idx - 1].end_ns) for idx in range(1, len(raw))]
    pos_gaps = sorted(g for g in gaps if g > 0)
    if not pos_gaps:
        return [(raw, False)]
    med_gap = pos_gaps[len(pos_gaps) // 2]
    durs = sorted(max(1, ev.end_ns - ev.start_ns) for ev in raw)
    med_dur = durs[len(durs) // 2]
    candidates: list[tuple[list[Any], bool]] = []
    seen_spans: set[tuple[int, int]] = set()

    def _push(seg: list[Any], isolated: bool) -> None:
        key = (len(seg), seg[0].start_ns if seg else 0)
        if key not in seen_spans:
            seen_spans.add(key)
            candidates.append((seg, isolated))

    for threshold in (max(med_gap * 5, med_dur * 3, 50_000), max(med_gap * 25, med_dur * 15, 350_000)):
        segments = _segment_by_threshold(raw, gaps, threshold)
        if len(segments) >= 2:
            # Prefer an interior steady step when available (skip partial trailing tail if last).
            mid = len(segments) // 2 if len(segments) >= 3 else 0
            _push(segments[mid], True)
        elif len(segments) == 1 and len(segments[0]) < len(raw):
            _push(segments[0], False)
    _push(raw, False)
    return candidates



def _cadence_signature(event: Any) -> str:
    from .classify import fold_text, operator_family

    fam = operator_family(event)
    if fam:
        return fam
    blk = "FFN" if getattr(event, "in_ffn_pattern", False) else model_block(getattr(event, "block", "Unclassified"))
    if blk != "Unclassified":
        return f"blk:{blk}"
    text = fold_text(event.op_type or event.name)
    for prefix in ("aclnnop", "aclnn"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.split("_", 1)[0][:16] if text else "unk"


def _layer_cadence(observation: Observation) -> dict | None:
    for events, isolated_step in _candidate_step_windows(observation.events):
        tokens = [_cadence_signature(event) for event in events]
        if len(tokens) < 6 or len(set(tokens)) < 2:
            continue
        compute_prefix = [0]
        running = 0
        for ev, tok in zip(events, tokens):
            if ev.block in {"Attention", "Norm", "MoE"} or ev.in_ffn_pattern or tok == "matmul":
                running += 1
            compute_prefix.append(running)
        if compute_prefix[-1] == 0:
            continue
        max_start = min(36, max(0, len(tokens) - 6))
        for start in range(max_start + 1):
            tail_len = len(tokens) - start
            for period in range(3, min(tail_len // 2, 512) + 1):
                if tokens[start] != tokens[start + period]:
                    continue
                if compute_prefix[start + period] == compute_prefix[start]:
                    continue
                max_layers = tail_len // period
                matched_layers = 1
                periods_ns: list[int] = []
                lo_dt = hi_dt = 0
                unstable = False
                ended_cleanly = False
                for layer in range(1, max_layers):
                    base_off = start + layer * period
                    hits = sum(tokens[base_off + idx] == tokens[start + idx] for idx in range(period))
                    if hits < 0.85 * period:
                        ended_cleanly = True
                        break
                    cur_dt = events[base_off].start_ns - events[base_off - period].start_ns
                    if cur_dt <= 0:
                        unstable = True
                        break
                    new_lo = cur_dt if not periods_ns else min(lo_dt, cur_dt)
                    new_hi = cur_dt if not periods_ns else max(hi_dt, cur_dt)
                    if periods_ns and new_hi > 1.35 * new_lo:
                        # A genuine >=2.5x inter-step pause terminates the stack; mild mid-stack jitter invalidates it.
                        if cur_dt >= 2.5 * lo_dt and matched_layers >= 4:
                            ended_cleanly = True
                        else:
                            unstable = True
                        break
                    lo_dt, hi_dt = new_lo, new_hi
                    periods_ns.append(cur_dt)
                    matched_layers += 1
                if unstable or matched_layers < 3 or not periods_ns:
                    continue
                med_period_ns = median(periods_ns)
                if matched_layers < 4 and (
                    med_period_ns < 150_000
                    or not any(
                        ev.block in {"Attention", "MoE"} or ev.in_ffn_pattern or tok == "matmul"
                        for ev, tok in zip(events[start:start + period], tokens[start:start + period])
                    )
                ):
                    continue
                breakdown = []
                for layer in range(min(matched_layers, 128)):
                    totals: dict[str, int] = {}
                    for event in events[start + layer * period:start + (layer + 1) * period]:
                        clipped = event.clipped(observation.window.start_ns, observation.window.end_ns)
                        if clipped is not None:
                            block = "FFN" if event.in_ffn_pattern else model_block(event.block)
                            totals[block] = totals.get(block, 0) + clipped[1] - clipped[0]
                    breakdown.append({"layer": layer, "blocks": {block: _ms(duration) for block, duration in totals.items()}})
                bounded_end = start + matched_layers * period
                full_stack_contained = ended_cleanly and matched_layers >= 4 and bounded_end <= len(tokens) - period
                complete = (
                    isolated_step
                    or (observation.accounting.event_count <= len(observation.events) and len(observation.events) <= 4096)
                    or full_stack_contained
                    or bool(observation.events and observation.source.kind == "aggregate")
                )
                return {"rank_id": observation.rank_id, "step": observation.window.step,
                        "window": observation.window.label, "layer_count": matched_layers if complete else None,
                        "observed_repeats": matched_layers, "layer_period_ms": _ms(med_period_ns),
                        "per_layer_breakdown": breakdown, "event_sample_complete": complete}
    return None


def _model_structure(observations: Sequence[Observation]) -> dict:
    total_ns = sum(obs.accounting.device_activity_sum_ns or 0 for obs in observations)
    block_ns = dict.fromkeys(MODEL_BLOCKS, 0)
    for obs in observations:
        accounting = obs.accounting
        for block in EVENT_BLOCKS:
            block_ns[model_block(block)] += accounting.block_duration_ns.get(block, 0)
        block_ns["Unclassified"] -= accounting.model_ffn_pattern_ns
        block_ns["FFN"] += accounting.model_ffn_pattern_ns
    windows = [result for obs in observations if (result := _layer_cadence(obs)) is not None]
    counts = {row["layer_count"] for row in windows if row["layer_count"] is not None}
    representative = next((row for row in windows if row["event_sample_complete"]), next(iter(windows), {}))
    return {
        "basis": "ordered operator families and recurring kernel cadence",
        "blocks": {block: _ms(duration) for block, duration in block_ns.items()},
        "classified_pct": round(100 * (total_ns - block_ns["Unclassified"]) / total_ns, 6) if total_ns else None,
        "classified_pct_basis": "sum of classified clipped device activity durations",
        "layer_count": next(iter(counts)) if len(counts) == 1 else None,
        "layer_period_ms": _ms(median(row["layer_period_ms"] * 1_000_000 for row in windows)) if windows else None,
        "per_layer_breakdown": representative.get("per_layer_breakdown", []),
        "by_step": windows,
    }


def _by_step(observations: Sequence[Observation]) -> list[dict]:
    grouped: dict[int, list[Observation]] = {}
    for observation in observations:
        if observation.window.step is not None:
            grouped.setdefault(observation.window.step, []).append(observation)
    rows: list[dict] = []
    for step in sorted(grouped):
        aggregate = aggregate_observations(grouped[step])
        rows.append({"step": step, **aggregate})
    return rows

def _limitations_findings(limitations: Sequence[dict]) -> list[dict]:
    return [
        {
            "finding_type": "measurement_limitation",
            "severity": item.get("severity", "medium"),
            "confidence": "high",
            "summary": item.get("detail", ""),
            "evidence_ref": item.get("code", "limitation"),
            "limitation_code": item.get("code"),
        }
        for item in limitations
    ]

def _source_event_facts(source: SourceRef, observations: Sequence[Observation]) -> dict:
    """Project CLOCK's selected source and Event facts without re-discovery."""

    event_rows = (
        (observation, event)
        for observation in observations
        if observation.rank_id == source.rank_id
        for event in observation.events
    )
    layouts: set[str] = set()
    source_ids: set[str] = set()
    capture_ids: set[str] = set()
    table_kinds: set[str] = set()
    source_kinds: set[str] = set()
    clock_map: dict[str, dict] = {}
    field_presence: dict[str, bool] = {}
    raw_samples: list[dict] = []
    raw_count = 0
    for observation, event in event_rows:
        locator = event.locator if isinstance(event.locator, dict) else {}
        layout = str(locator.get("layout") or "")
        if layout:
            layouts.add(layout)
        if event.source_id:
            source_ids.add(str(event.source_id))
        if event.capture_id:
            capture_ids.add(str(event.capture_id))
        if event.table_kind:
            table_kinds.add(str(event.table_kind))
        if event.source_kind:
            source_kinds.add(str(event.source_kind))
        clock_entry = event.clock.as_dict()
        clock_map[repr(sorted(clock_entry.items()))] = clock_entry
        for name, present in (event.field_presence or {}).items():
            field_presence[str(name)] = bool(field_presence.get(str(name))) or bool(present)
        tick_start = event.clock_start_tick
        tick_duration = event.clock_duration_tick
        tick_end = event.clock_end_tick
        if tick_start is not None or tick_duration is not None or tick_end is not None:
            raw_count += 1
            if len(raw_samples) < 8:
                raw_samples.append({
                    "step": observation.window.step,
                    "source_id": event.source_id,
                    "clock_domain": event.clock.domain,
                    "start_tick": tick_start,
                    "duration_tick": tick_duration,
                    "end_tick": tick_end,
                })
    stats = [observation.stats for observation in observations if observation.rank_id == source.rank_id]
    read_errors = {
        "bad_rows": sum(item.bad_rows for item in stats),
        "unresolved_string_ids": sum(item.unresolved_string_ids for item in stats),
        "rows_read": sum(item.rows_read for item in stats),
        "rows_selected": sum(item.rows_selected for item in stats),
        "query_errors": list(source.notes),
        "optional_missing": list(source.optional_missing),
    }
    clock_domains = sorted(clock_map.values(), key=lambda item: item.get("domain", ""))
    layout_values = sorted(layouts)
    source_kind_values = sorted(source_kinds) or [source.kind]
    return {
        "layout": layout_values[0] if len(layout_values) == 1 else (layout_values or None),
        "source_kind": (
            source_kind_values[0] if len(source_kind_values) == 1
            else source_kind_values
        ),
        "source_ids": sorted(source_ids),
        "capture_ids": sorted(capture_ids),
        "table_kinds": sorted(table_kinds),
        "clock": clock_domains[0] if len(clock_domains) == 1 else None,
        "clock_domains": clock_domains,
        "raw_ticks": {
            "retained_count": raw_count,
            "sample_count": len(raw_samples),
            "samples": raw_samples,
            "fields": ["clock_start_tick", "clock_duration_tick", "clock_end_tick"],
        },
        "field_presence": field_presence,
        "read_errors": read_errors,
    }

def build_report(
    *,
    sources: Sequence[SourceRef],
    observations: Sequence[Observation],
    requested_steps: Sequence[int],
    scene: dict[str, Any],
    scene_provided: bool,
    limitations: Sequence[dict],
    query_timings: Sequence[dict],
    elapsed_ms: float,
    schema_rows: Sequence[dict],
    output_path: str | None,
    top_n: int,
    group_by: str = "variant",
) -> dict:
    steps = sorted({int(step) for step in requested_steps})
    step_observations = [
        observation for observation in observations if observation.window.step is not None
    ]
    step_aggregate = aggregate_observations(step_observations) if steps else aggregate_observations([])
    step_cross = cross_rank_stats(step_observations) if steps else cross_rank_stats([])
    analysis_observations = step_observations if steps else list(observations)
    cross = cross_rank_stats(analysis_observations)
    source_by_rank = {source.rank_id: source for source in sources}
    source_facts = {
        source.rank_id: _source_event_facts(source, observations) for source in sources
    }
    step_accounting = {
        "steady_steps": steps,
        "observed_steps": step_aggregate["steady_steps"],
        "step_status": "explicit" if steps else "not_provided",
        "rank_scope": sorted({observation.rank_id for observation in observations}),
        "aggregation": "p50_over_step_rank_observations",
        "request_wall_ms_p50": step_aggregate["request_wall_ms_p50"],
        "observed_event_span_ms_p50": step_aggregate["observed_event_span_ms_p50"],
        "device_busy_union_ms_p50": step_aggregate["device_busy_union_ms_p50"],
        "device_activity_sum_ms_p50": step_aggregate["device_activity_sum_ms_p50"],
        "exposed_comm_ms_p50": step_aggregate["exposed_comm_ms_p50"],
        "device_uncovered_ms_p50": step_aggregate["device_uncovered_ms_p50"],
        "total_cost_ms_p50": step_aggregate["total_cost_ms_p50"],
        "clipped_event_count": step_aggregate["clipped_event_count"],
        "underfeed_bubble_ratio": step_aggregate["underfeed_bubble_ratio_p50"],
        "aicpu_exposed_ratio": step_aggregate["aicpu_exposed_ratio_p50"],
        "coverage_ratio_p50": step_aggregate["coverage_ratio_p50"],
        "slowest_rank": step_cross["slowest_rank"],
        "by_step": _by_step(observations),
        "by_rank": step_cross["rank_summaries"] if steps else cross["rank_summaries"],
        "cross_rank": {
            "rank_count_with_data": step_cross["rank_count_with_data"] if steps else cross["rank_count_with_data"],
            "wall_skew_ms": step_cross["wall_skew_ms"] if steps else cross["wall_skew_ms"],
            "wall_ratio": step_cross["wall_ratio"] if steps else cross["wall_ratio"],
            "clock_union_span": (
                step_cross["cross_rank_union_span"] if steps
                else cross["cross_rank_union_span"]
            ),
            "straggler_and_link_attribution": (
                step_cross["straggler_and_link_attribution"] if steps
                else cross["straggler_and_link_attribution"]
            ),
        },
    }
    model_structure = _model_structure(analysis_observations)
    limitations = list(limitations)
    if model_structure["classified_pct"] is not None and model_structure["classified_pct"] < 70:
        limitations.append({"code": "structure_low_confidence", "scope": "global", "severity": "medium",
                            "required": False, "degraded": False,
                            "detail": "Unclassified device activity exceeds 30% of selected activity."})
    report = {
        "schema_version": REPORT_SCHEMA,
        "model_structure": model_structure,
        "classified_pct": model_structure["classified_pct"],
        "layer_count": model_structure["layer_count"],
        "layer_period_ms": model_structure["layer_period_ms"],
        "per_layer_breakdown": model_structure["per_layer_breakdown"],
        "source_identity": {
            "source_kind": _source_kind(sources),
            "db_files_sha256": _source_sha_map(sources, "db"),
            "csv_files_sha256": _source_sha_map(sources, "csv"),
            "exporter_schema_version": _schema_version(sources),
            "parser_version": PARSER_VERSION,
            "query_elapsed_ms": round(float(elapsed_ms), 6),
            "timing_scope": "schema probe + bounded explicit-window reads (plus sha256 only with --hash); capture, export, and first cold full-table scan are excluded",
            "cache_state": "path_size_mtime",
            "cache_scope": "content sha256 is opt-in (--hash); the default identity is path+size_bytes+mtime_ns+schema_version",
            "query_timings": list(query_timings),
            "sources": [
                {
                    "rank_id": source.rank_id,
                    "kind": source.kind,
                    "basename": source.basename,
                    "path": source.path,
                    "sha256": source.sha256,
                    "size_bytes": source.size_bytes,
                    "mtime_ns": source.mtime_ns,
                    "schema_version": source.schema_version,
                    "schema_variant": source.schema_variant,
                    "header_sha256": source.header_sha256,
                    "optional_missing": list(source.optional_missing),
                    "notes": list(source.notes),
                    "content_identity": source.content_identity(),
                    **source_facts[source.rank_id],
                    "csv_candidates": None,
                    "selected_csv": None,
                    "csv_selection_status": None,
                    "candidate_evidence": "unavailable_from_analyze_source_ref",
                }
                for source in sources
            ],
            "source_fingerprints": {
                source.rank_id: source.content_identity() for source in sources
            },
            "source_inventory": {
                "rank_count": len(sources),
                "capture_count": len({
                    capture
                    for facts in source_facts.values()
                    for capture in facts.get("capture_ids", [])
                }),
                "capture_ids": sorted({
                    capture
                    for facts in source_facts.values()
                    for capture in facts.get("capture_ids", [])
                }),
                "rank_sources": [
                    {
                        "rank_id": source.rank_id,
                        "kind": source.kind,
                        "selected_path": source.path,
                        "layout": source_facts[source.rank_id].get("layout"),
                        "source_ids": source_facts[source.rank_id].get("source_ids", []),
                        "capture_ids": source_facts[source.rank_id].get("capture_ids", []),
                        "table_kinds": source_facts[source.rank_id].get("table_kinds", []),
                        "clock_domains": source_facts[source.rank_id].get("clock_domains", []),
                        "read_errors": source_facts[source.rank_id].get("read_errors", {}),
                        "csv_candidates": None,
                        "selected_csv": None,
                        "csv_selection_status": None,
                        "candidate_evidence": "unavailable_from_analyze_source_ref",
                    }
                    for source in sources
                ],
                "candidate_projection_blocker": (
                    "analyze_profile currently passes selected SourceRef facts only; "
                    "full RankSource csv_candidates/selected_csv/csv_selection_status "
                    "must be carried by a narrow analyze/CLOCK sidecar"
                ),
            },
            "schema": list(schema_rows),
        },
        "scene": {
            "framework": None,
            "phase": None,
            "tp": None,
            "dp": None,
            "graph_mode": None,
            **(scene or {}),
            "clock_domain": (scene or {}).get("clock_domain") or "unknown",
            "scene_source": (scene or {}).get("scene_source") or ("provided" if scene_provided else "not_provided"),
        },
        "step_accounting": step_accounting,
        "semantic_block_breakdown": _block_breakdown(analysis_observations),
        "top_hotspot_kernels": _hotspots(
            analysis_observations, source_by_rank, top_n, group_by=group_by
        ),
        "hotspot_grouping": group_by,
        "window_accounting": _window_accounting(observations),
        "findings": _limitations_findings(limitations),
        "limitations": list(limitations),
        "metric_definitions": _metric_definitions(),
        "time_origin_policy": (
            "window_accounting.window_start_us/window_end_us are relative to window_origin_ns; "
            "exact integer nanosecond bounds are window_start_ns/window_end_ns"
        ),
        "artifacts": {
            "report_json": output_path,
            "report_md": None,
            "report_html_v2": None,
            "remote_output_dir": str(Path(output_path).resolve().parent) if output_path else None,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return report


def write_report(report: dict, output_path: str | Path) -> Path:
    """Atomically write the C7 JSON; no partial file is left on failure."""

    return write_json_atomic(report, output_path)
