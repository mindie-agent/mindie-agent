# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit phase and batch geometry domains for implementation bindings.

[Role] Resolve declared alternatives before constructing a target graph.
[Invariants] Domain matching precedes lowering. A planner failure never selects
  another implementation. Mixed batches have both phases; valid rows and graph
  padding are distinct. Analytical work requires an explicit declaration.
[Timeouts & Locks] O(configured cases + active requests); no history or I/O.
[Side-Effect Policy] Returns an immutable runtime replacement and audit records.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING, TypeAlias, TypedDict, TypeGuard

from mindie_agent.sim.compose.bindings import (
    ALLOWED_BINDING_ORIGINS as ALLOWED_BINDING_ORIGINS,
)
from mindie_agent.sim.compose.bindings import (
    AUTOMATIC_LOWERINGS_KEY as AUTOMATIC_LOWERINGS_KEY,
)
from mindie_agent.sim.compose.bindings import (
    RECIPE_BINDING_ORIGINS_KEY as RECIPE_BINDING_ORIGINS_KEY,
)
from mindie_agent.sim.compose.bindings import (
    binding_note as binding_note,
)
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.compose.bindings import (
    is_automatic_lowering as is_automatic_lowering,
)
from mindie_agent.sim.compose.bindings import (
    operator_selection_summary as operator_selection_summary,
)
from mindie_agent.sim.compose.bindings import (
    record_binding_origin as record_binding_origin,
)
from mindie_agent.sim.compose.bindings import (
    selected_note as selected_note,
)
from mindie_agent.sim.compose.bindings import (
    with_automatic_lowering as with_automatic_lowering,
)
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.op_domain_contracts import NativeSelection
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import StackValue
from mindie_agent.sim.schema.workload import RequestView

from .frontend.software_bindings import (
    alternatives,
    plan_record,
    require_selection,
    select,
)
from .frontend.software_bindings import (
    is_policy as is_policy,
)
from .native_binding import NativeField, freeze_native_fields, native_fields, selection_occurrences
from .program.implementation_audit import capture_segment_key

if TYPE_CHECKING:
    from .evaluation import ReportValue
    from .frontend.software_bindings import Selection
    from .graph import GraphPolicy

CaptureAssignment: TypeAlias = tuple[bool | None, CaptureSegmentKey | None]
CaptureState: TypeAlias = dict[str, CaptureAssignment]
_SelectionValue: TypeAlias = (
    "StackValue | CaptureSegmentKey | SourceRef | None | Sequence[_SelectionValue] | Mapping[str, _SelectionValue]"
)
SelectionRecord: TypeAlias = dict[str, _SelectionValue]


class _SelectionNotes(TypedDict, total=False):
    selected_native: Sequence[Mapping[str, str]]
    degraded_fallbacks: Sequence[Mapping[str, str]]


class SelectionSummary(_SelectionNotes, total=False):
    arch_family: str
    phase: str
    selection_warnings: Sequence[str]


def _has_summary_notes(value: _SelectionValue | SelectionSummary) -> TypeGuard[_SelectionNotes]:
    return isinstance(value, dict) and all(
        isinstance(notes, (list, tuple)) and all(
            isinstance(note, Mapping) and all(
                isinstance(key, str) and isinstance(field, str) for key, field in note.items()
            )
            for note in notes
        )
        for key, notes in value.items()
        if key in _SelectionNotes.__optional_keys__
    )


def _is_record(value: _SelectionValue | SelectionSummary) -> TypeGuard[Mapping[str, _SelectionValue]]:
    return isinstance(value, Mapping)


def _record(value: _SelectionValue) -> Mapping[str, _SelectionValue]:
    if _is_record(value):
        return value
    if not value:
        return {}
    raise ModelingError("implementation_selection_record_expected")


def _array(value: _SelectionValue) -> Sequence[_SelectionValue]:
    if isinstance(value, (list, tuple)):
        return value
    if not value:
        return ()
    raise ModelingError("implementation_selection_array_expected")


def _policy_cases(policy: JsonObject) -> list[JsonObject]:
    cases = []
    for case in _array(policy.get("cases")):
        if not isinstance(case, dict):
            raise ModelingError("implementation_case_requires_domain_and_binding")
        cases.append(case)
    return cases


def _capture_flag(op: OpSpec) -> bool | None:
    flag = op.capture_replay.graph_captured
    return flag.value if flag.present else None


def is_caller_pinned_binding(runtime: Software | None, section: str, name: str) -> bool:
    """True only when ``section[name]`` was explicitly pinned by the caller."""
    return binding_origin(runtime, section, name) == "caller"


EXPLICIT_PRESERVED_REASON = "explicit_implementation_preserved"


def _record_note(record: Mapping[str, _SelectionValue]) -> dict[str, str]:
    family = str(record.get("family") or "unknown")
    reason = str(record.get("reason") or "")
    installed = str(record.get("selection") or "") == "default_installed"
    if installed or reason == EXPLICIT_PRESERVED_REASON:
        binding = (record.get("binding") or record.get("caller")
                   or record.get("implementation") or family)
        return selected_note(family, str(binding),
                             str(record.get("native_kind") or family), reason)
    return binding_note(family, reason or "unspecified")


def records_summary(
    *,
    arch_family: str,
    phase: str,
    records: Iterable[Mapping[str, _SelectionValue]],
) -> Mapping[str, ReportValue]:
    """Project resolved implementation records onto the shared summary schema."""
    return operator_selection_summary(
        arch_family=arch_family, phase=phase,
        notes=[_record_note(record) for record in records or ()])


def combine_summaries(summaries: Iterable[_SelectionValue | SelectionSummary]) -> SelectionSummary:
    """Union phase-scoped per-iteration summaries into one deterministic record."""
    items = [summary for summary in (summaries or ()) if summary]
    if not items:
        return {}
    arch = ""
    phases = []
    selected, degraded = [], []
    seen_selected, seen_degraded = set(), set()
    for item in items:
        if not _is_record(item):
            raise ModelingError("implementation_selection_summary_expected")
        summary: SelectionRecord = dict(item)
        if not _has_summary_notes(summary):
            raise ModelingError("implementation_selection_summary_expected")
        arch = arch or str(summary.get("arch_family") or "")
        phase = str(summary.get("phase") or "")
        if phase and phase not in phases:
            phases.append(phase)
        for note in summary.get("selected_native", ()):
            key = (note.get("family"), note.get("binding"))
            if key not in seen_selected:
                seen_selected.add(key)
                selected.append(dict(note))
        for note in summary.get("degraded_fallbacks", ()):
            key = (note.get("family"), note.get("reason"))
            if key not in seen_degraded:
                seen_degraded.add(key)
                degraded.append(dict(note))
    return {
        "arch_family": arch,
        "phase": "+".join(phases) if phases else "unknown",
        "selected_native": selected,
        "degraded_fallbacks": degraded,
        "selection_warnings": [
            f"{note['family']}->{note['fallback']}:{note['reason']}" for note in degraded
        ],
    }


def merge_selection_summaries(
    base: SelectionSummary,
    extra: SelectionSummary,
) -> SelectionSummary:
    """Union two phase-scoped summaries without dropping either record."""
    if not base:
        return extra.copy()
    if not extra:
        return base.copy()
    merged = extra.copy()
    seen = {(item.get("family"), item.get("reason"))
            for item in merged.get("degraded_fallbacks", ())}
    degraded = list(merged.get("degraded_fallbacks", ()))
    for item in base.get("degraded_fallbacks", ()):
        key = (item.get("family"), item.get("reason"))
        if key not in seen:
            seen.add(key)
            degraded.append(dict(item))
    merged["degraded_fallbacks"] = degraded
    merged["selection_warnings"] = [
        f"{item['family']}->{item['fallback']}:{item['reason']}" for item in degraded]
    return merged


def prepared_selection(bindings: Mapping[str, StackValue], selector: str) -> Selection | None:
    """Reserve optional prepared weights once, independently of active calls.

    The supported callers retain their original weights for analytical/prefill
    work. Keeping the prepared copy resident is not selecting its device call.
    """
    raw = bindings.get(selector)
    if not isinstance(raw, dict) or not is_policy(raw):
        return select(bindings, selector)
    cases = _policy_cases(raw)
    if all(set(_record(case.get("domain"))) == {"model_scopes"} for case in cases):
        for case in cases:
            if "target" in _array(_record(case["domain"]).get("model_scopes")):
                binding = case["binding"]
                return None if binding == "analytical" else select({selector: binding}, selector)
        otherwise = raw.get("otherwise", "analytical")
        return (None if otherwise == "analytical" or otherwise == "error"
                else select({selector: otherwise}, selector))
    choices = [require_selection({selector: binding}, selector)
               for binding in alternatives(raw, selector) if binding != "analytical"]
    if choices and any((choice.name, choice.options) != (choices[0].name, choices[0].options)
                       for choice in choices[1:]):
        raise ModelingError(f"implementation_prepared_inventory_must_be_shared:{selector}")
    return choices[0] if choices else None


def _matches(
    domain: Mapping[str, _SelectionValue], geometry: Mapping[str, int | str | list[str]],
) -> bool:
    for key, limits in domain.items():
        if key == "phases":
            phases = geometry[key]
            if not isinstance(phases, list) or set(_array(limits)) != set(phases):
                return False
        elif key in {"replay_scopes", "model_scopes"}:
            if geometry[key.removesuffix("s")] not in _array(limits):
                return False
        else:
            bounds = _record(limits)
            low, high = bounds.get("min", 0), bounds.get("max", float("inf"))
            actual = geometry[key]
            if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
                raise ModelingError(f"implementation_domain_invalid_bounds:{key}")
            if not isinstance(actual, int) or not low <= actual <= high:
                return False
    return True


def resolve(
    runtime: Software,
    views: Sequence[RequestView],
    *,
    padded_tokens: int,
    replay_scope: str,
    global_views: Sequence[RequestView] | None = None,
    model_scope: str = "target",
) -> tuple[Software, tuple[SelectionRecord, ...]]:
    """Select against this model call, before PCP/SP row partitioning.

    Draft calls use their actual query rows and independent phase composition.
    An idle expert participant uses the active cohort's phase composition but
    retains zero local row counts.
    """
    bindings = runtime.kernels.get("lowerings", {})
    if not isinstance(bindings, dict):
        raise ModelingError("implementation_selection_lowerings_expected")
    if not any(is_policy(raw) for raw in bindings.values()):
        return runtime, ()
    valid_views = tuple(view for view in views if not view.padding)
    phase_views = (
        valid_views
        or tuple(view for view in (global_views or ()) if not view.padding)
        or views
        or global_views
        or ()
    )
    geometry: dict[str, int | str | list[str]] = {
        "phases": sorted({view.phase for view in phase_views}),
        "valid_tokens": sum(view.q_len for view in valid_views),
        "padded_tokens": padded_tokens,
        "sequences": len(valid_views),
        "min_query_tokens": min((view.q_len for view in valid_views), default=0),
        "max_query_tokens": max((view.q_len for view in valid_views), default=0),
        "max_context_tokens": max((view.context for view in valid_views), default=0),
        # Dense paged-MLA source kernels apply their split-core tile only from a
        # declared page-aligned context; the minimum keeps that a domain match
        # instead of a planner exception on short contexts.
        "min_context_tokens": min((view.context for view in valid_views), default=0),
        "replay_scope": replay_scope,
        "model_scope": model_scope,
    }
    resolved = dict(bindings)
    records: list[SelectionRecord] = []
    for selector, raw in bindings.items():
        if not is_policy(raw):
            continue
        # Validate every declared leaf, including currently inactive domains.
        for binding in alternatives(raw, selector):
            if binding != "analytical":
                select({selector: binding}, selector)
        cases = _policy_cases(raw)
        matches = [(index, case) for index, case in enumerate(cases)
                   if _matches(_record(case["domain"]), geometry)]
        if len(matches) > 1:
            raise ModelingError(f"implementation_domains_overlap:{selector}")
        index, case = matches[0] if matches else ("otherwise", {})
        binding = case.get("binding", raw.get("otherwise", "error"))
        if binding == "error":
            raise ModelingError(f"implementation_domain_unmatched:{selector}:{geometry}")
        # Candidate inventory and the selected physical plan are separate
        # records.  An unselected candidate never contributes execution work.
        candidates: list[SelectionRecord] = []
        for candidate_index, candidate in enumerate(cases):
            candidate_binding = candidate["binding"]
            candidate_implementation = (
                "analytical" if candidate_binding == "analytical"
                else require_selection({selector: candidate_binding}, selector).name)
            candidates.append({
                "case": candidate_index,
                "binding": candidate_binding,
                "implementation": candidate_implementation,
                "domain": candidate["domain"],
                "matches": bool(_matches(_record(candidate["domain"]), geometry)),
                "basis": "declared_candidate",
            })
        otherwise = raw.get("otherwise", "error")
        if otherwise != "error":
            candidates.append({
                "case": "otherwise", "binding": otherwise,
                "implementation": ("analytical" if otherwise == "analytical"
                                   else require_selection({selector: otherwise}, selector).name),
                "domain": None, "matches": not matches,
                "basis": "declared_candidate",
            })
        if binding == "analytical":
            resolved.pop(selector)
            implementation = "analytical"
            selected_plan = plan_record(None)
        else:
            resolved[selector] = binding
            selected = require_selection({selector: binding}, selector)
            implementation = selected.name
            selected_plan = plan_record(selected)
        records.append({
            "selector": selector, "case": index, "model_scope": model_scope,
            "implementation": implementation,
            "coverage": ("analytical_semantic_work" if binding == "analytical"
                         else "declared_implementation_domain"),
            "domain": case.get("domain", {}), "geometry": geometry,
            "basis": "selected_software_plan",
            "candidates": tuple(candidates),
            "selected": {"case": index,
                         "binding": binding,
                         "implementation": implementation,
                         "domain": case.get("domain", {})},
            "plan": project_json(selected_plan),
        })
    return replace(runtime, kernels={**runtime.kernels, "lowerings": resolved}), tuple(records)


@dataclass(frozen=True, slots=True)
class _LoweringRegionFields:
    ops: tuple[OpSpec, ...]
    runtime: Software
    source_dtype: str
    local_tokens: int
    selection_fields: tuple[tuple[NativeField, ...], ...]
    replay_scope: str | None


class LoweringRegion(_LoweringRegionFields):
    """One target or draft call with its already resolved implementation set."""

    __slots__ = ()

    def __init__(
        self, ops: tuple[OpSpec, ...], runtime: Software, source_dtype: str, local_tokens: int,
        selections: tuple[SelectionRecord, ...] | None = None, replay_scope: str | None = None,
        *, selection_fields: tuple[tuple[NativeField, ...], ...] = (),
    ) -> None:
        fields = selection_fields if selections is None else tuple(freeze_native_fields(record) for record in selections)
        super().__init__(ops, runtime, source_dtype, local_tokens, fields, replay_scope)

    @property
    def selections(self) -> tuple[SelectionRecord, ...]:
        return tuple(native_fields(fields) for fields in self.selection_fields)


def capture_state(
    ops: Iterable[OpSpec],
    graph: GraphPolicy,
    runtime: Software,
    replay_scope: str,
) -> tuple[tuple[OpSpec, ...], CaptureState]:
    """Annotate with GraphPolicy once and return the reusable state mapping."""
    annotated = graph.apply(tuple(ops), replay_scope, runtime)
    return annotated, _capture_values(annotated)


def _fusion_members(op: OpSpec) -> tuple[str, ...]:
    return op.execution.fusion.fusion_semantic_ids


def op_capture_segment(op: OpSpec) -> CaptureSegmentKey | None:
    return capture_segment_key(op)


def _capture_values(ops: Iterable[OpSpec]) -> CaptureState:
    return {op.op_id: (_capture_flag(op), op_capture_segment(op))
            for op in ops}


def _with_capture(op: OpSpec, captured: bool, segment: CaptureSegmentKey | None) -> OpSpec:
    declaration = op.capture_replay
    state = Slot.of(captured)
    key = Slot.of(segment) if segment is not None else EMPTY_SLOT
    if declaration.graph_captured == state and declaration.segment == key and declaration.segment_ordinal == 0:
        return op
    return op.with_capture(replace(
        declaration, graph_captured=state, segment_ordinal=0, segment=key,
    ))


def apply_capture_state(
    ops: Iterable[OpSpec],
    state: Mapping[str, CaptureAssignment],
) -> tuple[OpSpec, ...]:
    """Materialize the complete partition on the actual DAG before native admission."""
    result = []
    for op in ops:
        captured, segment = state.get(op.op_id, (None, None))
        result.append(op if captured is None else _with_capture(op, captured, segment))
    return tuple(result)


def apply_capture_inheritance(
    ops: Iterable[OpSpec],
    state: Mapping[str, CaptureAssignment],
    source_ops: Iterable[OpSpec],
) -> tuple[OpSpec, ...]:
    """Inherit capture eligibility and split disjoint runs of the same segment."""
    inherited = {**_capture_values(source_ops), **state}
    entries = []
    for op in ops:
        captured, segment = inherited.get(
            op.op_id, (_capture_flag(op), op_capture_segment(op)))
        if captured is None or (captured and segment is None):
            members = _fusion_members(op)
            for candidates in (members, op.deps if captured is None else ()):
                values = [inherited[member] for member in candidates if member in inherited]
                if values and all(value == values[0] for value in values):
                    captured, segment = values[0]
                    break
        entries.append((op, captured, segment))

    next_ordinal = 1 + max(
        (segment.local_segment_ordinal for _, _, segment in entries if segment is not None),
        default=-1,
    )
    result = []
    seen = set()
    previous = None
    active_segment = None
    for op, captured, segment in entries:
        key = (op.stage, segment) if captured and segment is not None else None
        if key is not None and segment is not None:
            if key != previous:
                active_segment = segment
                if key in seen:
                    active_segment = replace(segment, local_segment_ordinal=next_ordinal)
                    next_ordinal += 1
                seen.add(key)
            segment = active_segment
        result.append(op if captured is None else _with_capture(op, captured, segment))
        previous = key
    return tuple(result)


def _mark_eager_region_ops(ops: Iterable[OpSpec]) -> tuple[OpSpec, ...]:
    """Explicit eager overrides survive capture inheritance."""
    return tuple(_with_capture(op, False, None) for op in ops)


_DEFAULT_SPLITTING_OPS = frozenset({
    "attention", "attention_qk", "attention_pv", "attention_softmax", "attention_merge",
})


def _capture_policy_key(scope: str, runtime: Software | None) -> tuple[str, frozenset[str] | None]:
    raw_split = runtime.splitting_ops.value if runtime is not None and runtime.splitting_ops.present else None
    if raw_split is None and runtime is not None:
        declared = declared_field(runtime.metadata, "splitting_ops")
        if declared.present and declared.value is not JsonNull.NULL:
            value = declared.value
            if not isinstance(value, (tuple, list)):
                raise ModelingError("operator_array_expected:splitting_ops")
            if any(not isinstance(item, str) for item in value):
                raise ModelingError("operator_text_expected:splitting_ops")
            raw_split = tuple(str(item) for item in value)
    return (str(scope), None if raw_split is None else frozenset(raw_split))


def _resolve_region_capture(
    lowered_ops: Sequence[OpSpec],
    pre_selected: Mapping[str, CaptureAssignment],
    selected: CaptureState,
    *,
    reg_scope: str,
    runtime: Software | None,
    next_segment: int,
) -> int:
    """Assign region-local capture state to every lowered/generated op before joining regions."""
    if not lowered_ops or all(op.op_id in pre_selected for op in lowered_ops):
        return next_segment
    raw_split = runtime.splitting_ops.value if runtime is not None and runtime.splitting_ops.present else None
    split = set(raw_split) if raw_split is not None else _DEFAULT_SPLITTING_OPS
    entries: list[tuple[OpSpec, bool, CaptureSegmentKey | None]] = []
    for op in lowered_ops:
        if op.op_id in pre_selected:
            cap, seg = pre_selected[op.op_id]
            entries.append((op, bool(cap), seg))
            continue
        members = _fusion_members(op)
        if members:
            m_vals = [pre_selected[m] for m in members if m in pre_selected]
            if m_vals and all(item == m_vals[0] for item in m_vals):
                entries.append((op, bool(m_vals[0][0]), m_vals[0][1]))
                continue
        segment = op_capture_segment(op)
        captured = _capture_flag(op)
        if captured is not None and segment is not None:
            entries.append((op, captured, segment))
            continue
        if op.op_id in selected and selected[op.op_id][0] is not None and selected[op.op_id][1] is not None:
            cap, _ = selected[op.op_id]
            entries.append((op, bool(cap), None))
            continue
        cap = (reg_scope == "full") or (op.family not in split and op.recipe not in split)
        entries.append((op, bool(cap), None))
    # Fill unresolved segments strictly within this region's contiguous (stage, captured) runs.
    idx = 0
    while idx < len(entries):
        stage, cap = entries[idx][0].stage, entries[idx][1]
        end = idx + 1
        while end < len(entries) and entries[end][0].stage == stage and entries[end][1] == cap:
            end += 1
        known = [entries[j][2] for j in range(idx, end) if entries[j][2] is not None]
        if known:
            fallback_seg = known[0]
        else:
            fallback_seg = CaptureSegmentKey("body", "body", next_segment)
            next_segment += 1
        for j in range(idx, end):
            op_j, cap_j, seg_j = entries[j]
            selected[op_j.op_id] = (cap_j, fallback_seg if seg_j is None else seg_j)
        idx = end
    return next_segment


def _ordered(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """A fused producer may move past an independent branch but not a dependency."""
    positions = {op.op_id: index for index, op in enumerate(ops)}
    by_id = {op.op_id: op for op in ops}
    waiting, users = {}, defaultdict(list)
    for op in ops:
        internal = {dep for dep in op.deps if dep in by_id}
        waiting[op.op_id] = len(internal)
        for dep in internal:
            users[dep].append(op.op_id)
    ready = [positions[key] for key, count in waiting.items() if count == 0]
    heapq.heapify(ready)
    result = []
    while ready:
        op = ops[heapq.heappop(ready)]
        result.append(op)
        for consumer in users[op.op_id]:
            waiting[consumer] -= 1
            if waiting[consumer] == 0:
                heapq.heappush(ready, positions[consumer])
    if len(result) != len(ops):
        raise ModelingError("native_fusion_external_dependency_cycle")
    return tuple(result)


def lower_regions(
    regions: Sequence[LoweringRegion],
    *,
    graph: GraphPolicy,
    replay_scope: str,
    runtime: Software,
    prefix: Iterable[OpSpec] = (),
    resource_fusion: bool = True,
    public_outputs: tuple[str, ...] = (),
) -> tuple[tuple[OpSpec, ...], tuple[SelectionRecord, ...]]:
    """Insert representations, then partition the actual prefix+region DAG per region scope."""
    from .transforms import apply_resource_fusion, insert_representations, lower_implementations

    prefix_ops = tuple(prefix)
    inserted_regions = []
    for region in regions:
        inserted, preactivated = insert_representations(
            region.ops, region.runtime, region.source_dtype)
        inserted_regions.append((inserted, preactivated))
    region_scopes = [
        (region.replay_scope if region.replay_scope is not None else replay_scope)
        for region in regions
    ]
    base_key = _capture_policy_key(replay_scope, runtime)
    region_keys = [
        _capture_policy_key(reg_scope, region.runtime)
        for region, reg_scope in zip(regions, region_scopes, strict=True)
    ]
    heterogeneous_scopes = any(key != base_key for key in region_keys)
    any_captured = replay_scope != "none" or any(sc != "none" for sc in region_scopes)
    if not heterogeneous_scopes:
        actual = tuple(prefix_ops) + tuple(
            op for ops, _ in inserted_regions for op in ops)
        annotated_actual = graph.apply(actual, replay_scope, runtime)
        state = _capture_values(annotated_actual)
        annotated_iter = iter(annotated_actual)
        annotated_prefix = tuple(islice(annotated_iter, len(prefix_ops)))
        annotated_regions = [tuple(islice(annotated_iter, len(ops)))
                             for ops, _ in inserted_regions]
    else:
        join_prefix_with_first = (
            bool(prefix_ops)
            and bool(regions)
            and replay_scope != "none"
            and region_keys[0] == base_key
        )
        annotated_prefix = (
            () if join_prefix_with_first
            else (graph.apply(prefix_ops, replay_scope, runtime) if prefix_ops else ())
        )
        annotated_regions = [()] * len(regions)
        idx = 0
        while idx < len(regions):
            reg_scope = region_scopes[idx]
            reg_key = region_keys[idx]
            if reg_scope == "none":
                ops_i = inserted_regions[idx][0]
                annotated_regions[idx] = _mark_eager_region_ops(ops_i) if any_captured else tuple(ops_i)
                idx += 1
                continue
            group_end = idx + 1
            while group_end < len(regions) and region_keys[group_end] == reg_key:
                group_end += 1
            lead_prefix = prefix_ops if (idx == 0 and join_prefix_with_first) else ()
            group_ops = lead_prefix + tuple(
                op for j in range(idx, group_end) for op in inserted_regions[j][0]
            )
            ann_group = graph.apply(
                group_ops, reg_scope, regions[idx].runtime,
                invocation_id=f"body.region.{idx}",
            ) if group_ops else ()
            g_iter = iter(ann_group)
            if lead_prefix:
                annotated_prefix = tuple(islice(g_iter, len(lead_prefix)))
            for j in range(idx, group_end):
                annotated_regions[j] = tuple(islice(g_iter, len(inserted_regions[j][0])))
            idx = group_end
        annotated_actual = annotated_prefix + tuple(op for ann in annotated_regions for op in ann)
        state = _capture_values(annotated_actual)
    next_segment = max(
        (seg.local_segment_ordinal for _cap, seg in state.values() if seg is not None),
        default=0,
    ) + 1
    lowered = []
    for region, (_, preactivated), annotated, reg_scope in zip(
            regions, inserted_regions, annotated_regions, region_scopes, strict=True):
        selected = {op.op_id: state[op.op_id] for op in annotated
                    if op.op_id in state}
        pre_selected = dict(selected)
        lowered_ops = lower_implementations(
            annotated, region.runtime, region.source_dtype,
            resource_fusion=False, local_tokens=region.local_tokens,
            replay_scope=reg_scope, capture_state=selected,
            skip_passes=("activation_quantization",),
            preactivated=preactivated)
        if reg_scope == "none" and any_captured:
            lowered_ops = _mark_eager_region_ops(lowered_ops)
            for op in lowered_ops:
                selected[op.op_id] = (False, None)
        elif reg_scope != "none":
            next_segment = _resolve_region_capture(
                lowered_ops, pre_selected, selected,
                reg_scope=reg_scope, runtime=region.runtime,
                next_segment=next_segment,
            )
        lowered.append(lowered_ops)
        state.update(selected)
    lowered = [apply_capture_state(ops, state) for ops in lowered]
    transformed = (*annotated_prefix, *(op for ops in lowered for op in ops))
    result = list(annotated_prefix)
    if resource_fusion:
        # A fusion group is admitted inside one region.  Prefix and distinct
        # regions are separate calls; a declared group crossing that boundary
        # is rejected rather than joined after the partition.
        for region, ops in zip(regions, lowered, strict=True):
            result.extend(apply_resource_fusion(
                ops, region.runtime, local_tokens=region.local_tokens,
                public_outputs=public_outputs))
        positions = {op.op_id: index for index, op in enumerate(transformed)}
        def position(op: OpSpec) -> int:
            members = _fusion_members(op) or (op.op_id,)
            return min(positions[member] for member in members if member in positions)
        result = list(_ordered(sorted(result, key=position)))
    else:
        for ops in lowered:
            result.extend(ops)
    if any_captured:
        result = list(apply_capture_inheritance(result, state, annotated_actual))
    selections = selection_delivery(
        tuple(result), tuple(record for region in regions for record in region.selections),
        public_outputs=public_outputs)
    return annotate(result, selections), selections


def selection_delivery(
    ops: Sequence[OpSpec],
    records: Iterable[Mapping[str, _SelectionValue]],
    public_outputs: Sequence[str] = (),
) -> tuple[SelectionRecord, ...]:
    """Attach the actual selected occurrence/program boundary for T12/T04.

    This is a delivery record, not a second plan: values and capture are read
    from the already lowered ops and the selected plan is copied verbatim.
    """
    result: list[SelectionRecord] = []
    for record in records:
        selected = _record(record.get("selected"))
        implementation = selected.get("implementation")
        plan = _record(record.get("plan"))
        recipes = set(_array(plan.get("recipes")))
        matched = tuple(
            op for op in ops
            if (implementation and op.execution.lowering.implementation.value_or("") == implementation)
            or (op.recipe and op.recipe in recipes))
        outputs, executions = selection_occurrences(matched)
        result.append({
            **record,
            "delivery": {
                "selector": record.get("selector"),
                "selected": selected,
                "program": plan,
                "producer_outputs": tuple(outputs),
                "executions": executions,
                "public_roots": tuple(public_outputs),
            },
        })
    return tuple(result)


def annotate(
    ops: Sequence[OpSpec],
    records: Sequence[Mapping[str, _SelectionValue]],
) -> tuple[OpSpec, ...]:
    """Retain the decision on one graph root without copying it to every layer."""
    if not records or not ops:
        return tuple(ops)
    result = list(ops)
    for record in records:
        selected = _record(record.get("selected"))
        implementation = selected.get("implementation")
        if not isinstance(implementation, str):
            continue
        plan = _record(record.get("plan"))
        recipes = _array(plan.get("recipes"))
        match = next((
            index for index, op in enumerate(result)
            if op.execution.lowering.implementation.value_or("") == implementation or op.recipe in recipes
        ), None)
        if match is None:
            continue
        op = result[match]
        selected_kind = selected.get("kind")
        selector = record.get("selector")
        reason = selected.get("reason")
        declaration = NativeSelection(
            implementation=implementation, selector_label=selected_kind if isinstance(selected_kind, str) else "",
            pass_id=selector if isinstance(selector, str) else "",
            reason=reason if isinstance(reason, str) else "",
        )
        result[match] = op.with_execution(replace(
            op.execution, lowering=replace(op.execution.lowering, selection=Slot.of(declaration)),
        ))
    return tuple(result)


def graph_selections(ops: Iterable[OpSpec]) -> tuple[SelectionRecord, ...]:
    result: list[SelectionRecord] = []
    for op in ops:
        selected = op.execution.lowering.selection
        if selected.present and selected.value.pass_id and selected.value.implementation:
            value = selected.value
            scope = "draft" if op.phase.startswith("draft") else "target"
            result.append({
                "selector": value.pass_id,
                "case": "native",
                "implementation": value.implementation,
                "coverage": op.execution.lowering.model_coverage.text_or("declared_native"),
                "model_scope": scope,
                "selected": {"implementation": value.implementation, "kind": value.selector_label, "reason": value.reason},
                "plan": {"recipes": (op.recipe,)},
            })
    return tuple(result)
