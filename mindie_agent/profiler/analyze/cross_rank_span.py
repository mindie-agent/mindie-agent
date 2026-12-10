# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-rank union timeline accounting, straggler attribution, and EP load balance (cross_rank_span).

[Role]
  Internal cohesive submodule of ``mindie_profiler`` supporting cross-rank union timeline accounting, straggler attribution, and ep load balance.
[Invariants]
  Preserves deterministic schemas, explicit Missing/None semantics, and zero hidden state.
[Timeouts & Locks]
  Inherits caller query/scan budgets; acquires no module-level locks.
[Side-Effect Policy]
  Pure in-memory transforms or bounded read-only source access unless explicitly invoked to write output.
"""
from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from mindie_agent.core.ascend_communication import collective_kind
from mindie_agent.profiler.sources.capture_bundle import capture_root
from mindie_agent.profiler.sources.comm_normalize import (
    collective_call_identity,
    decompose_cross_rank_entry_skew,
)
from mindie_agent.profiler.sources.events import Event, Observation

from .accounting import subtract_length, union_length
from .classify import ALL_BLOCKS, collective_event_binding, event_comm_role
from .cross_rank_clock import (
    _block_ms,
    _block_share,
    _common_reference_domain,
    _metric,
    _observation_accounting,
    _preceding_projection,
    _reference_projections,
    p50,
)


def rank_summaries(observations: Sequence[Observation]) -> list[dict]:
    reference_data = _reference_projections(observations)
    projections = reference_data[1] if reference_data is not None else None
    comparison_domain = reference_data[0] if reference_data is not None else "local"

    def accounting_for(obs: Observation):
        return _observation_accounting(obs, projections)

    by_rank: dict[str, list[Observation]] = {}
    for obs in observations:
        by_rank.setdefault(obs.rank_id, []).append(obs)
    rows: list[dict] = []
    for rank_id in sorted(by_rank):
        group = by_rank[rank_id]
        usable = [obs for obs in group if obs.accounting.available]
        rank_index = next((obs.rank_index for obs in group if obs.rank_index is not None), None)
        comparison_complete = projections is not None and all(
            projections[id(obs)].get("complete", False) for obs in usable
        )
        comparison_unmapped = sum(
            projections[id(obs)].get("unmapped_event_count", 0)
            for obs in usable
        ) if projections is not None else 0
        event_counts = [obs.accounting.event_count for obs in group]
        comm_counts = [obs.accounting.comm_event_count for obs in group]
        row = {
            "rank": rank_index if rank_index is not None else rank_id,
            "rank_id": rank_id,
            "rank_index": rank_index,
            "observations": len(group),
            "observations_with_data": len(usable),
            "empty_windows": len(group) - len(usable),
            "steps": sorted({obs.window.step for obs in group if obs.window.step is not None}),
            "event_count": None if None in event_counts else sum(count for count in event_counts if count is not None),
            "comm_event_count": None if None in comm_counts else sum(count for count in comm_counts if count is not None),
            "clipped_event_count": sum(obs.accounting.clipped_event_count for obs in group),
            "clock_domains": sorted({event.clock.domain for obs in group for event in obs.events}),
            "clock_reference_domains": sorted(
                {
                    event.clock.reference_domain
                    for obs in group
                    for event in obs.events
                    if event.clock.reference_domain is not None
                }
            ),
            "comparison_domain": comparison_domain,
            "comparison_complete": comparison_complete,
            "comparison_unmapped_event_count": comparison_unmapped,
            "request_wall_ms_p50": p50(_metric(obs.accounting, "request_wall") for obs in usable),
            "observed_event_span_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
            "device_busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
            "device_activity_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
            "exposed_comm_ms_p50": p50(_metric(accounting_for(obs), "exposed_comm") for obs in usable),
            "device_uncovered_ms_p50": p50(_metric(accounting_for(obs), "device_uncovered") for obs in usable),
            "total_cost_ms_p50": p50(_metric(accounting_for(obs), "total_cost") for obs in usable),
            "wall_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
            "busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
            "kernel_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
            "underfeed_bubble_ratio_p50": p50(accounting_for(obs).underfeed_ratio for obs in usable),
            "aicpu_exposed_ratio_p50": p50(accounting_for(obs).aicpu_exposed_ratio for obs in usable),
            "coverage_ratio_p50": p50(accounting_for(obs).coverage_ratio for obs in usable),
            "local_wall_ms_p50": p50(_metric(obs.accounting, "observed_event_span") for obs in usable),
            "local_block_union_ms_p50": {
                block: p50(_block_ms(obs.accounting, block) for obs in usable) for block in ALL_BLOCKS
            },
            "block_union_ms_p50": {
                block: p50(_block_ms(accounting_for(obs), block) for obs in usable) for block in ALL_BLOCKS
            },
            "block_share_pct_p50": {
                block: p50(_block_share(accounting_for(obs), block) for obs in usable) for block in ALL_BLOCKS
            },
        }
        rows.append(row)
    return rows

def slowest_rank(summaries: Sequence[dict]) -> dict | None:
    candidates = [row for row in summaries if row.get("wall_ms_p50") is not None]
    if not candidates:
        return None
    slowest = max(candidates, key=lambda row: (row["wall_ms_p50"], row.get("busy_union_ms_p50") or 0.0, row["rank_id"]))
    others = [row for row in summaries if row["rank_id"] != slowest["rank_id"]]
    excesses: list[tuple[float, str]] = []
    for block in ALL_BLOCKS:
        mine = slowest["block_union_ms_p50"].get(block)
        peers = [row["block_union_ms_p50"].get(block) for row in others]
        peers = [value for value in peers if value is not None]
        if mine is None or not peers:
            continue
        baseline = float(statistics.median(peers))
        excesses.append((round(mine - baseline, 6), block))
    dominant = max(excesses, default=None)
    return {
        "rank": slowest["rank"],
        "rank_id": slowest["rank_id"],
        "rank_index": slowest["rank_index"],
        "wall_ms_p50": slowest["wall_ms_p50"],
        "busy_union_ms_p50": slowest["busy_union_ms_p50"],
        "dominant_excess_block": dominant[1] if dominant and dominant[0] > 0 else None,
        "dominant_excess_ms": dominant[0] if dominant and dominant[0] > 0 else None,
        "baseline_rank_count": len(others),
        "dominant_excess_reason": (
            None
            if dominant and dominant[0] > 0
            else ("no comparable rank/block median" if not excesses else "slowest rank has no positive block excess")
        ),
    }

def _extract_collective_groups_from_observations(
    observations: Sequence[Observation],
) -> list[dict[str, Any]]:
    """Match unambiguous calls within a capture, replica, and window."""
    reference = _common_reference_domain(observations)
    by_call = defaultdict(list)
    for obs in observations:
        # A preview cannot establish completeness or uniqueness.
        if len(obs.events) != obs.accounting.event_count:
            continue
        match = re.search(r"(?:^|~)(?:dp_?(\d+))[_~]", obs.rank_id)
        if match is not None:
            replica = int(match[1])
        elif re.fullmatch(r"rank_\d+", obs.rank_id) and obs.rank_index is not None:
            replica = None
        else:
            continue
        root = capture_root(Path(obs.source.path))
        for event in obs.events:
            if not event.complete_in(obs.window.start_ns, obs.window.end_ns) or event_comm_role(event) != "physical_comm":
                continue
            name, communicator, sequence = collective_event_binding(event)
            kind = collective_kind(name) or collective_kind(event.op_type)
            if kind and (identity := collective_call_identity(name, kind, communicator, sequence)) is not None:
                key = (root, replica, obs.window.step, obs.window.label, identity)
                by_call[key].append((obs, event))

    groups = []
    for (_, replica, step, label, (kind, communicator, _, _)), rows in by_call.items():
        if len(rows) < 2 or len({obs.rank_id for obs, _ in rows}) != len(rows):
            continue
        participants = []
        declared_sizes = {
            size for _, event in rows if type(size := event.locator.get("rank_size")) is int and size > 0
        }
        for obs, event in rows:
            projection = _preceding_projection(obs, reference)
            compare_time = projection is not None and projection["preceding_available"]
            local_compute = _preceding_compute(obs.events, obs.window.start_ns, event.start_ns)
            local_gap = max(0, event.start_ns - obs.window.start_ns - local_compute)
            # Preserve legacy local values while the time domain gates cross-rank attribution.
            preceding_compute, preceding_gap = local_compute, local_gap
            if projection is not None and compare_time:
                mapped = projection["mapped_by_id"]
                start = mapped[id(event)].start_ns
                window_start = projection["window"].start_ns
                preceding_compute = _preceding_compute(mapped.values(), window_start, start)
                preceding_gap = max(0, start - window_start - preceding_compute)
            participants.append({
                "rank_id": obs.rank_id, "rank_index": obs.rank_index, "start_ns": event.start_ns,
                "end_ns": event.end_ns, "clock": event.clock, "wait_ns": event.wait_ns,
                "preceding_compute_ns": preceding_compute, "preceding_host_gap_ns": preceding_gap,
                "local_preceding_compute_ns": local_compute,
                "local_preceding_host_gap_ns": local_gap,
                "time_domain": "reference" if compare_time else "unavailable",
            })
        groups.append({
            "step": step, "window_label": label, "replica": replica,
            "communicator": communicator, "vendor_operation": collective_event_binding(rows[0][1])[0],
            "collective_op": kind, "ranks": participants,
            "rank_size": max(declared_sizes) if len(declared_sizes) == 1 else None,
            "rank_size_conflict": len(declared_sizes) > 1,
        })
    return groups


def _preceding_compute(events: Iterable[Event], window_start: int, call_start: int) -> int:
    return union_length([
        (max(event.start_ns, window_start), min(event.end_ns, call_start))
        for event in events if not event.is_comm and event_comm_role(event) != "hccl_aicpu_schedule_shadow"
    ])


def local_communication_windows(observations: Sequence[Observation]) -> dict[str, list[dict[str, Any]]]:
    """Project rank-local waits and overlap only from complete retained windows."""
    by_rank = defaultdict(list)
    for obs in observations:
        if len(obs.events) != obs.accounting.event_count or not obs.accounting.available:
            continue
        comm, compute, waits = [], [], []
        for event in obs.events:
            interval = (max(event.start_ns, obs.window.start_ns), min(event.end_ns, obs.window.end_ns))
            role = event_comm_role(event)
            if role == "hccl_aicpu_schedule_shadow":
                continue
            if role == "physical_comm" or event.is_comm:
                comm.append(interval)
                if event.wait_ns is not None:
                    waits.append(event.wait_ns)
            else:
                compute.append(interval)
        comm_union = union_length(comm)
        exposed = subtract_length(comm, compute)
        by_rank[obs.rank_id].append({
            "source": Path(obs.source.path).name, "window": obs.window.label, "step": obs.window.step,
            "comm_union_ns": comm_union, "exposed_comm_union_ns": exposed,
            "overlap_fraction": 1 - exposed / comm_union if comm_union else None,
            "wait_ns_sum": sum(waits) if waits else None,
        })
    return dict(by_rank)


def peer_entry_skew(durations_us: Mapping[str, float]) -> dict:
    """Decompose a matched call using the fastest observed participant."""
    durations = tuple(durations_us.values())
    if len(durations) < 2 or any(not isfinite(value) or value <= 0 for value in durations):
        return {
            "wire_est_us": None, "entry_skew_us": None, "entry_skew_us_by_rank": None,
            "entry_skew_unavailable_reason": "insufficient_per_call_peer_durations",
        }
    decomposed = {
        rank: decompose_cross_rank_entry_skew(duration, durations)
        for rank, duration in durations_us.items()
    }
    return {
        "wire_est_us": next(iter(decomposed.values()))[0],
        "entry_skew_us": max(skew for _, skew in decomposed.values()),
        "entry_skew_us_by_rank": {rank: skew for rank, (_, skew) in decomposed.items()},
        "entry_skew_unavailable_reason": None,
    }


def collective_entry_skew(group: Mapping[str, object]) -> dict:
    ranks = group.get("ranks")
    durations_us: dict[str, float] = {}
    if isinstance(ranks, Sequence):
        for row in ranks:
            if not isinstance(row, Mapping):
                return peer_entry_skew({})
            rank_id = row.get("rank_id")
            rank_index = row.get("rank")
            if rank_id is None and rank_index is None:
                return peer_entry_skew({})
            rank = str(rank_id) if rank_id is not None else f"rank_{rank_index}"
            start = _to_ns(row, "start_ns", "start_us", "start_ms")
            end = _to_ns(row, "end_ns", "end_us", "end_ms")
            duration = (
                end - start if start is not None and end is not None
                else _to_ns(row, "duration_ns", "duration_us", "duration_ms")
            )
            if rank in durations_us or duration is None:
                return peer_entry_skew({})
            durations_us[rank] = duration / 1000.0
    size = group.get("rank_size")
    if group.get("rank_size_conflict") or (type(size) is int and size > 0 and size != len(durations_us)):
        return peer_entry_skew({})
    return peer_entry_skew(durations_us)


def _empty_straggler_result() -> dict[str, Any]:
    return {
        "status": "not_applicable", "collective_count": 0, "primary_classification": None,
        "primary_straggler_rank_id": None, "primary_straggler_cause": None,
        "primary_victim_rank_ids": [], "primary_slow_link_ranks": [],
        "perpetrator_vote_counts": {}, "collectives": [], "findings": [],
        "clock_unverified_groups": 0,
        "link_attribution_unknown_groups": 0,
    }

def _to_ns(mapping: Mapping[str, Any], ns_key: str, us_key: str, ms_key: str) -> int | None:
    if mapping.get(ns_key) is not None:
        return int(mapping[ns_key])
    if mapping.get(us_key) is not None:
        return int(round(float(mapping[us_key]) * 1000.0))
    if mapping.get(ms_key) is not None:
        return int(round(float(mapping[ms_key]) * 1_000_000.0))
    return None
