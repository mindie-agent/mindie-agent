# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Turn a hashed profiler summary into a short, deterministic investigation queue.

Compare measured device time with internal gaps. Keep the most exposed rank
for each distinct code path. Never add overlapping rank time or turn a wait
observation into an assertion about its cause.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Literal

from mindie_agent.contracts.trace_structure import ProfileWindow
from mindie_agent.core.artifacts import validate_artifact_id
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.exp.api import OptimizationPlan, OptimizationPoint

PlanPreviewRunner = Callable[[str, tuple[str, ...]], Mapping[str, object]]
_REPLAY_INPUTS = 2
_INPUT_PREVIEW_CHARS = 192


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Expected a C7 profile object")
    return value


def _rows(report: dict[str, object], field: str) -> list[dict[str, object]]:
    values = report.get(field)
    if not isinstance(values, list):
        raise ValueError(f"Missing C7 profile array: {field}")
    return [_object(value) for value in values]


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or len(value) > 1024:
        raise ValueError(f"Invalid profile field: {field}")
    return value


def _ms(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
        raise ValueError(f"Invalid duration: {field}")
    return float(value)


def _digest(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) or value == "0" * 64:
        raise ValueError("Require a SHA-256 digest for each rank. Analyze the source with --hash.")
    return value


@dataclass(frozen=True, slots=True)
class _Signal:
    kind: Literal["kernel", "framework"]
    rank: str
    name: str
    block: str
    duration: float
    calls: int
    detail: str


def _gap_clue(report: dict[str, object], rank: str) -> str:
    # This is a rank-local lead. Wait observations need not coincide with the largest gap.
    findings = [item for item in _rows(report, "findings")
                if item.get("location") == f"rank:{rank}" and item.get("finding_type") in
                ("wait_anchor_insufficient", "wait_anchor_confirmed") and item.get("op_name")]
    if not findings:
        return ""
    lead = _text(findings[0]["op_name"], "op_name")
    return f" Independent wait observation on this rank: {json.dumps(lead, ensure_ascii=False)}. Check timestamps."


def _sources(report: dict[str, object]) -> dict[str, str]:
    identity = _object(report.get("source_identity"))
    fingerprints = _object(identity.get("source_fingerprints"))
    result: dict[str, str] = {}
    for source in _rows(identity, "sources"):
        rank = _text(source.get("rank_id"), "rank_id")
        kind = _text(source.get("kind"), "kind")
        digest = _digest(source.get("sha256"))
        if (kind not in ("csv", "db") or rank in result
                or _object(identity.get(kind + "_files_sha256")).get(rank) != digest
                or _object(fingerprints.get(rank)).get("sha256") != digest):
            raise ValueError("Ambiguous or inconsistent C7 source identity")
        result[rank] = digest
    return result


def _windows(report: dict[str, object]) -> tuple[dict[str, str], dict[str, float], list[_Signal]]:
    sources = _sources(report)
    activity: dict[str, float] = {}
    bounds: dict[str, list[tuple[int, int]]] = {}
    gaps: list[_Signal] = []
    for index, window in enumerate(_rows(report, "window_accounting")):
        rank = _text(window.get("rank_id"), "rank_id")
        if rank not in sources:
            raise ValueError("Window missing a trace digest. Analyze a CSV or DB with --hash.")
        start, end = window.get("window_start_ns"), window.get("window_end_ns")
        if type(start) is not int or type(end) is not int or start >= end:
            raise ValueError("Invalid profiling window")
        bounds.setdefault(rank, []).append((start, end))
        activity[rank] = activity.get(rank, 0.0) + _ms(window.get("device_activity_sum_ms"), "activity")
        raw = window.get("largest_internal_bubble_ms")
        if raw is not None and (gap := _ms(raw, "largest_internal_bubble_ms")) > 0:
            if gap > _ms(window.get("device_uncovered_ms"), "device_uncovered_ms") + 1e-6:
                raise ValueError("Internal gap exceeds uncovered time")
            gaps.append(_Signal("framework", rank, "largest_internal_bubble_ms", "framework", gap, 1,
                                f"window_accounting[{index}]"))
    for windows in bounds.values():
        windows.sort()
        if any(a[1] > b[0] for a, b in zip(windows, windows[1:], strict=False)):
            raise ValueError("Use non-overlapping windows per rank to avoid double counting")
    return sources, activity, gaps


@dataclass(frozen=True, slots=True)
class _Section:
    calls: int
    ns: int


def _sections(record: dict[str, object]) -> list[_Section]:
    result = []
    for part in _rows(record, "decode_sections"):
        calls, ns = part.get("call_count"), part.get("duration_ns")
        if type(calls) is not int or type(ns) is not int or calls < 0 or ns < 0 or (calls == 0 and ns):
            raise ValueError("Invalid decode section measurement")
        result.append(_Section(calls, ns))
    if not result:
        raise ValueError("Missing decode section measurements")
    return result


def _input_field(value: object) -> str:
    if isinstance(value, str) and 0 < len(value) <= _INPUT_PREVIEW_CHARS:
        return json.dumps(value.strip('"'), ensure_ascii=False)
    return "(see report)"


def _replay_inputs(item: dict[str, object]) -> str:
    """Give a worker measured cases without sending the full report back to the coordinator."""
    if "decode_sections" not in item or item.get("group_by") != "kernel":
        return ""
    variants = _rows(item, "variant_inputs")
    if not variants or not any("decode_sections" in v for v in variants):
        return ""
    totals = _sections(item)
    slices = [_sections(v) for v in variants]
    if any(len(parts) != len(totals) for parts in slices):
        raise ValueError("Inconsistent decode variant section count")
    for i, total in enumerate(totals):
        if sum(parts[i].calls for parts in slices) != total.calls or sum(parts[i].ns for parts in slices) != total.ns:
            raise ValueError("Inconsistent decode variant section totals")
    priority = sorted(range(len(variants)), key=lambda i: -sum(s.ns for s in slices[i]))
    result = [f"Top {min(_REPLAY_INPUTS, len(variants))} of {len(variants)} inputs by device time."]
    for i in priority[:_REPLAY_INPUTS]:
        shape = _input_field(variants[i].get("input_shapes"))
        types = _input_field(variants[i].get("input_dtypes"))
        layouts = _input_field(variants[i].get("input_formats"))
        calls = [s.calls for s in slices[i]]
        result.append(f"variant_inputs[{i}] {shape}, types {types}, layouts {layouts}, calls {calls}.")
        if item.get("clipped_event_count") == 0:
            means = [round(s.ns / s.calls / 1000, 4) if s.calls else None for s in slices[i]]
            result.append(f"Mean us/call {json.dumps(means)}.")
    return " ".join(result)


def _kernels(
    report: dict[str, object], sources: dict[str, str], activity: dict[str, float],
) -> tuple[list[_Signal], int]:
    grouped: dict[tuple[str, str, str], _Signal] = {}
    excluded = 0
    for index, item in enumerate(_rows(report, "top_hotspot_kernels")):
        rank = _text(item.get("rank_id"), "rank_id")
        locator = _object(item.get("evidence_locator"))
        if (rank not in activity or locator.get("rank_id") != rank
                or _digest(locator.get("source_sha256")) != sources[rank]):
            raise ValueError("Hotspot and window source identities disagree")
        name = _text(item.get("kernel_name"), "kernel_name")
        block = _text(item.get("semantic_block"), "semantic_block")
        ms = _ms(item.get("measured_device_ms_total"), "measured_device_ms_total")
        count = item.get("call_count")
        if type(count) is not int or count < 1 or count != locator.get("total_contributing_events"):
            raise ValueError("Inconsistent C7 event count")
        if item.get("wait_anchor_false_hotspot") is True:
            excluded += 1
            continue
        if not ms:
            continue
        key = rank, block, name
        prior = grouped.get(key)
        detail = f"top_hotspot_kernels[{index}]"
        if samples := _replay_inputs(item):
            detail += ". " + samples
        if prior:
            if prior.duration >= ms:
                detail = prior.detail
            ms += prior.duration
            count += prior.calls
        grouped[key] = _Signal("kernel", rank, name, block, ms, count, detail)
    for rank, summed in activity.items():
        retained = sum(k.duration for k in grouped.values() if k.rank == rank)
        if retained > summed + 1e-5:
            raise ValueError("Hotspots exceed measured rank activity")
    return list(grouped.values()), excluded


def _assignment(
    kind: str, name: str, block: str, baseline: str, digest: str, deps: tuple[str, ...], key: str | None,
) -> tuple[str, str]:
    # Configurations and semantic blocks can share one implementation and therefore one writer scope.
    scope = kind + "-" + hashlib.sha256(json.dumps([kind, name]).encode()).hexdigest()[:24]
    assignment: list[object] = [baseline, digest, deps, scope, block]
    if key is not None:
        assignment.append(key)
    return "opt-" + hashlib.sha256(json.dumps(assignment).encode()).hexdigest()[:24], scope


def _plan_id(points: Sequence[OptimizationPoint]) -> str:
    return "plan-" + hashlib.sha256(json.dumps([p.task_id for p in points]).encode()).hexdigest()[:24]


def select_plan_points(plan: OptimizationPlan, positions: Sequence[int]) -> OptimizationPlan:
    """Dispatch reviewed leads in coordinator order without changing their identities or scopes."""
    if not positions or any(type(i) is not int or not 1 <= i <= len(plan.points) for i in positions):
        raise ValueError(f"Use --pick positions from 1 to {len(plan.points)} in the ranked preview")
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate --pick position")
    points = tuple(plan.points[i - 1] for i in positions)
    return replace(plan, plan_id=_plan_id(points), points=points)


def _read_point(row: Mapping[str, object]) -> OptimizationPoint:
    calls, brief = row.get("calls"), row.get("brief")
    kind: Literal["kernel", "framework"]
    if row.get("kind") == "kernel":
        kind = "kernel"
    elif row.get("kind") == "framework":
        kind = "framework"
    else:
        raise ValueError("Unknown remote investigation kind")
    if type(calls) is not int or not isinstance(brief, str):
        raise ValueError("Incomplete remote investigation")
    return OptimizationPoint(
        _text(row.get("task_id"), "task_id"), kind, _text(row.get("rank_id"), "rank_id"),
        _text(row.get("name"), "name"), _text(row.get("semantic_block"), "semantic_block"),
        _ms(row.get("measured_ms"), "measured_ms"), calls, _text(row.get("scope"), "scope"), brief,
    )


def _read_preview(
    response: Mapping[str, object], baseline: str, key: str | None, top: int, deps: tuple[str, ...],
) -> OptimizationPlan:
    """Accept only a complete read-only preview for the requested baseline and dependencies."""
    if (response.get("schema") != "mindie.result/1" or response.get("outcome") != "succeeded"
            or response.get("is_error") is not False or response.get("exit_code") != 0
            or response.get("effect_state") != "not_applied" or response.get("spill") is not None):
        raise ValueError("Remote plan preview failed or was truncated. Try a smaller --top.")
    data = _object(response.get("payload"))
    digest = _digest(data.get("profile_sha256"))
    rows = _rows(data, "points")
    if (data.get("baseline") != baseline or data.get("config_key") != key or data.get("depends_on") != list(deps)
            or not 1 <= len(rows) <= top):
        raise ValueError("Remote plan does not match the requested experiment")
    points = tuple(_read_point(row) for row in rows)
    window = ProfileWindow.from_wire(_object(data.get("window")))
    for point in points:
        identity = _assignment(point.kind, point.name, point.semantic_block, baseline, digest, deps, key)
        if identity != (point.task_id, point.scope):
            raise ValueError("Remote assignment does not match its investigation point")
    excluded = data.get("excluded_wait_anchors")
    if type(excluded) is not int or data.get("plan_id") != _plan_id(points):
        raise ValueError("Invalid remote plan identity or wait count")
    return OptimizationPlan(_plan_id(points), digest, baseline, deps, points, excluded, window, key)


def _remote_preview(
    profile: Path, target: str, baseline: str, key: str | None, top: int, deps: tuple[str, ...],
    run_remote: PlanPreviewRunner,
) -> OptimizationPlan:
    remote_path = profile.as_posix()
    if not target.strip() or not PurePosixPath(remote_path).is_absolute():
        raise ValueError("Provide a data host and an absolute --profile path on that host")
    # Never forward the caller's ledger, campaign, --enqueue, or other control-plane arguments.
    argv: tuple[str, ...] = ("--profile", remote_path, "--baseline", baseline, "--top", str(top), "--json")
    if key is not None:
        argv += ("--config-key=" + key,)
    argv += tuple("--depends-on=" + dep for dep in deps)
    plan = _read_preview(run_remote(target, argv), baseline, key, top, deps)
    host = json.dumps(target, ensure_ascii=False)
    return replace(plan, points=tuple(replace(p, brief=f"Data host {host}. {p.brief}") for p in plan.points))


def profile_plan(
    profile: Path, baseline: str, *, config_key: str | None = None, top: int = 4, depends_on: Sequence[str] = (),
    target: str = "local", run_remote: PlanPreviewRunner | None = None,
) -> OptimizationPlan:
    """Order retained kernel families and the largest internal gap by observed milliseconds."""
    if type(top) is not int or not 1 <= top <= 32:
        raise ValueError("Select 1..32 investigation points")
    if not baseline.startswith("sha256:"):
        raise ValueError("Specify the baseline as sha256:<source digest>")
    _digest(baseline[7:])
    deps = tuple(sorted({validate_artifact_id(key) for key in depends_on}))
    if target != "local":
        if run_remote is None:
            raise ValueError("Use mindie-agent exp task plan to rank a report on the data host")
        return _remote_preview(profile, target, baseline, config_key, top, deps, run_remote)
    data = safe_read_bounded(profile, root=profile.parent, max_bytes=128 * 1024 * 1024)
    if data.truncated:
        raise ValueError("Profile exceeds 128 MiB. Select a narrower window or rank.")
    report = _object(json.loads(data.data))
    if (report.get("schema_version") != "mindie-profile-summary/1" or report.get("aggregate_only") is not False):
        raise ValueError("Supply a full mindie-profile-summary/1 report with per-window event evidence")
    digest = hashlib.sha256(data.data).hexdigest()
    sources, activity, gaps = _windows(report)
    kernels, excluded = _kernels(report, sources, activity)
    signals = sorted(kernels + gaps, key=lambda s: (-s.duration, s.kind, s.name, s.block, s.rank))
    points: list[OptimizationPoint] = []
    seen: set[tuple[str, str]] = set()
    config_note = "" if config_key is None else f"Launch config key {json.dumps(config_key, ensure_ascii=False)}. "
    location = json.dumps(str(profile.absolute()), ensure_ascii=False)
    section_note = ""
    if "decode" in report:
        counts = _object(report["decode"]).get("section_intervals")
        if not isinstance(counts, list) or not counts or any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("Invalid decode section intervals")
        section_note = f"Decode sections cover {counts} primary intervals in order. "
    for signal in signals:
        key = (signal.block, signal.name)
        if key in seen:
            continue
        seen.add(key)
        item_id, scope = _assignment(signal.kind, signal.name, signal.block, baseline, digest, deps, config_key)
        if signal.kind == "framework":
            goal = ("Localize the largest internal gap. Compare a fresh shape against repeats. "
                    "Check dispatch, compilation, synchronization and missing records before assigning cause."
                    + _gap_clue(report, signal.rank))
        else:
            goal = ("Trace the caller. Test the smallest relevant subgraph and the first sensitive downstream output.")
        label = json.dumps([signal.rank, signal.block, signal.name], ensure_ascii=False)
        brief = (f"Report {location}. Baseline {baseline}. {config_note}Profile {digest}. Trace {sources[signal.rank]}. "
                 f"Data [rank, semantic_block, observation] {label}, {signal.duration:.6f} ms "
                 f"over {signal.calls} observation(s). {section_note}{signal.detail.rstrip('.')}. "
                 f"{goal} Hold settings fixed. Return evidence to stop, a discriminating test, "
                 "or a patch with numerical and paired timing checks. No device access.")
        points.append(OptimizationPoint(item_id, signal.kind, signal.rank, signal.name, signal.block,
                                       round(signal.duration, 6), signal.calls, scope, brief))
        if len(points) == top:
            break
    if not points:
        raise ValueError("No positive measured hotspots or internal gaps to investigate")
    return OptimizationPlan(_plan_id(points), digest, baseline, deps, tuple(points), excluded,
                            ProfileWindow.from_summary(report), config_key)
