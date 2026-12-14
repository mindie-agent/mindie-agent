# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Select and cross-check single-rank decode intervals using same-host streaming timings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from mindie_agent.contracts.trace_structure import DetectedForward, TraceStructure

from ..sources.events import Observation, ProfilerSchemaError, ProfilerUsageError, Window
from ..sources.request_timings import RequestOverlap
from .accounting import hotspot_aggregates
from .report_sections import _hotspot_key, _ms

# Compare early, middle and late costs without cutting through a speculative cycle.
_SECTIONS = 3


@dataclass(frozen=True, slots=True)
class DecodeSelection:
    overlap: RequestOverlap
    starts: tuple[int, ...]
    head_rows: tuple[int, ...]
    windows: tuple[Window, ...]
    counts: tuple[int, ...]


def _projection_rows(cycle: Sequence[DetectedForward], boundary: int) -> tuple[int, ...]:
    rows: list[int] = []
    end = cycle[0].start_ns
    for i, forward in enumerate(cycle):
        if (not forward.complete or forward.endpoint != "lm_head" or forward.lm_head_rows is None
                or forward.lm_head_rows <= 0 or (i and forward.component != "draft")
                or not end <= forward.start_ns < forward.end_ns <= boundary):
            return ()
        rows.append(forward.lm_head_rows)
        end = forward.end_ns
    return tuple(rows)


def select_decode(overlap: RequestOverlap, trace: TraceStructure) -> DecodeSelection:
    """Use complete start-to-start cycles. Do not turn forward counts into scheduler step IDs."""
    primary = next((item for item in trace.components if item.is_primary), None)
    if primary is None or primary.component != "backbone":
        raise ProfilerUsageError("Decode selection needs a complete backbone. Check --rank or supply --window.")
    forwards = trace.forwards
    indices = [i for i, f in enumerate(forwards)
               if f.component == primary.component and f.layer_count == primary.layer_count]
    best: list[int] = []
    current: list[int] = []
    best_rows: tuple[int, ...] = ()
    last_rows: tuple[int, ...] = ()
    for left, right in pairwise(indices):
        first, following = forwards[left], forwards[right]
        if not overlap.start_ns <= first.start_ns < following.start_ns <= overlap.end_ns or not following.complete:
            current = []
            continue
        rows = _projection_rows(forwards[left:right], following.start_ns)
        if not rows:
            current = []
            continue
        if not current or last_rows != rows:
            current = [first.start_ns]
        current.append(following.start_ns)
        last_rows = rows
        if len(current) > len(best):
            best, best_rows = current, rows
    if not best:
        raise ProfilerUsageError(
            "No complete primary-to-primary interval with LM head geometry inside the client overlap. "
            "Check the trace clock and rank, or supply a measured --window."
        )
    intervals = len(best) - 1
    width = (intervals + _SECTIONS - 1) // _SECTIONS
    edges = [*range(0, intervals, width), intervals]
    windows = tuple(Window(best[i], best[j], label=f"decode[{i}:{j}]", source="request_overlap")
                    for i, j in pairwise(edges))
    return DecodeSelection(overlap, tuple(best), best_rows, windows, tuple(j - i for i, j in pairwise(edges)))


def _check_sections(selection: DecodeSelection, observations: Sequence[Observation]) -> None:
    """Re-detecting on the measured subranges must reproduce the original primary and draft sequence."""
    if tuple(obs.window for obs in observations) != selection.windows:
        raise ProfilerSchemaError("Decode windows do not match the requested intervals")
    offset = 0
    for obs, count in zip(observations, selection.counts, strict=True):
        if not obs.accounting.available or obs.structure is None:
            raise ProfilerSchemaError("Decode interval has no measured structure")
        forwards = obs.structure.structure.forwards
        width = len(selection.head_rows)
        if len(forwards) != count * width:
            raise ProfilerSchemaError("Decode forward count changed after slicing. Inspect the measured boundaries.")
        for i in range(count):
            cycle = forwards[i * width:(i + 1) * width]
            if (cycle[0].component != "backbone" or cycle[0].start_ns != selection.starts[offset]
                    or _projection_rows(cycle, selection.starts[offset + 1]) != selection.head_rows):
                raise ProfilerSchemaError("Decode primary or draft geometry changed after slicing")
            offset += 1


def attach_decode_evidence(report: dict, observations: Sequence[Observation], selection: DecodeSelection) -> None:
    """Reconcile retained C7 hotspots against *all* measured groups in each section, before top-N pruning."""
    _check_sections(selection, observations)
    grouping = report["hotspot_grouping"]
    hotspots = report["top_hotspot_kernels"]
    retained = {_hotspot_key(item, grouping) for item in hotspots}
    sections = []
    for obs in observations:
        rows = obs.hotspot_rows if obs.hotspot_rows is not None else hotspot_aggregates(obs.events, obs.window)
        calls: Counter[tuple] = Counter()
        durations_ns: Counter[tuple] = Counter()
        for row in rows:
            key = _hotspot_key(row, grouping)
            if key not in retained:
                continue
            calls[key] += row["count"]
            durations_ns[key] += row["duration_ns"]
            if grouping == "kernel":
                variant = _hotspot_key(row, "variant")
                calls[variant] += row["count"]
                durations_ns[variant] += row["duration_ns"]
        sections.append((calls, durations_ns))

    def breakdown(key: tuple) -> list[dict]:
        # An input can be absent from a section. Keep its zero call count.
        return [
            {"call_count": counts[key], "duration_ns": times[key], "ms_per_interval": _ms(times[key] / intervals)}
            for (counts, times), intervals in zip(sections, selection.counts, strict=True)
        ]

    for item in hotspots:
        key = _hotspot_key(item, grouping)
        parts = breakdown(key)
        if (sum(p["call_count"] for p in parts) != item["call_count"]
                or _ms(sum(p["duration_ns"] for p in parts)) != item["measured_device_ms_total"]):
            raise ProfilerSchemaError("Decode section totals disagree with C7 hotspot accounting")
        item["decode_sections"] = parts
        if grouping == "kernel":
            # Keep the exact replay inputs behind a family, including the
            # time and frequency of each shape. No second trace scan.
            variants = item["variant_inputs"]
            for variant in variants:
                subkey = _hotspot_key({**item, **variant}, "variant")
                slices = breakdown(subkey)
                variant["decode_sections"] = slices
                variant["call_count"] = sum(s["call_count"] for s in slices)
                variant["measured_device_ms_total"] = _ms(sum(s["duration_ns"] for s in slices))
            for index, part in enumerate(parts):
                for field in ("call_count", "duration_ns"):
                    if sum(v["decode_sections"][index][field] for v in variants) != part[field]:
                        raise ProfilerSchemaError("Decode variants disagree with kernel section accounting")
    durations = [end - start for start, end in pairwise(selection.starts)]
    overlap = selection.overlap
    report["window_provenance"] = {
        "selection_basis": "request_overlap",
        "requests_sha256": overlap.requests_sha256,
        "clocks_sha256": overlap.clocks_sha256,
        "primary_starts_ns": list(selection.starts),
        "window_scope": "single_rank_same_host",
    }
    report["decode"] = {
        "request_count": overlap.requests,
        "wave_output_tokens": overlap.wave_output_tokens,
        "client_overlap": overlap.client.diagnostic(),
        "span_basis": "complete_device_intervals",
        "overlap_start_ns": overlap.start_ns, "overlap_end_ns": overlap.end_ns,
        "start_ns": selection.starts[0], "end_ns": selection.starts[-1],
        "interval_count": len(durations), "span_ms": _ms(sum(durations)),
        "median_interval_ms": _ms(median(durations)), "max_interval_ms": _ms(max(durations)),
        "lm_head_rows": selection.head_rows[0], "draft_lm_head_rows": list(selection.head_rows[1:]),
        "section_intervals": list(selection.counts),
        "event_count": sum(obs.accounting.event_count for obs in observations),
        "hotspots_checked": len(hotspots),
    }
