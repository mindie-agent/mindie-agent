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
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING, TypeAlias, TypedDict, TypeGuard

from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import PhysicalCaptureDeclaration
from mindie_agent.sim.ir.op_domain_contracts import NativeSelection
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import JsonObject, project_json
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.stack_contracts import StackValue
from mindie_agent.sim.schema.workload import RequestView

from .binding_provenance import (
    ALLOWED_BINDING_ORIGINS,
    AUTOMATIC_LOWERINGS_KEY,
    RECIPE_BINDING_ORIGINS_KEY,
    Selection,
    alternatives,
    binding_note,
    binding_origin,
    is_automatic_lowering,
    is_policy,
    operator_selection_summary,
    plan_record,
    record_binding_origin,
    require_selection,
    select,
    selected_note,
    with_automatic_lowering,
)
from .native_binding import (
    NativeField,
    freeze_native_fields,
    native_fields,
    selection_occurrences,
)
from .program.implementation_audit import capture_segment_key

if TYPE_CHECKING:
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

    from .evaluation import ReportValue
    from .graph import GraphPolicy

CaptureAssignment: TypeAlias = tuple[bool | None, CaptureSegmentKey | None]
CaptureState: TypeAlias = dict[str, CaptureAssignment]
_SelectionValue: TypeAlias = (
    "StackValue | CaptureSegmentKey | SourceRef | None | Sequence[_SelectionValue] | Mapping[str, _SelectionValue]"
)
SelectionRecord: TypeAlias = dict[str, _SelectionValue]

_EMPTY_CAPTURE = PhysicalCaptureDeclaration()
_DEFAULT_SPLITTING_OPS = frozenset({
    "attention", "attention_qk", "attention_pv", "attention_softmax", "attention_merge",
})
EXPLICIT_PRESERVED_REASON = "explicit_implementation_preserved"
__all__ = (
    "ALLOWED_BINDING_ORIGINS", "AUTOMATIC_LOWERINGS_KEY", "EXPLICIT_PRESERVED_REASON",
    "RECIPE_BINDING_ORIGINS_KEY", "CaptureAssignment", "CaptureState", "LogicalLoweringRegion",
    "SelectionRecord", "SelectionSummary", "annotate", "binding_note", "combine_summaries",
    "graph_selections", "is_automatic_lowering", "is_caller_pinned_binding", "is_policy",
    "lower_regions_logical", "op_capture_segment", "operator_selection_summary", "prepared_selection",
    "record_binding_origin", "records_summary", "resolve", "selected_note", "selection_delivery",
    "with_automatic_lowering",
)


class _SelectionNotes(TypedDict, total=False):
    selected_native: Sequence[Mapping[str, str]]
    analytical_degradations: Sequence[Mapping[str, str]]


class SelectionSummary(_SelectionNotes, total=False):
    arch_family: str
    phase: str
    selection_warnings: Sequence[str]


def _has_summary_notes(value: _SelectionValue | SelectionSummary) -> TypeGuard[_SelectionNotes]:
    return isinstance(value, dict) and all(
        isinstance(notes, (list, tuple)) and all(
            isinstance(note, Mapping) and all(isinstance(k, str) and isinstance(v, str) for k, v in note.items())
            for note in notes
        )
        for key, notes in value.items() if key in _SelectionNotes.__optional_keys__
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
    cases = [c for c in _array(policy.get("cases")) if isinstance(c, dict)]
    if len(cases) != len(_array(policy.get("cases"))):
        raise ModelingError("implementation_case_requires_domain_and_binding")
    return cases


def is_caller_pinned_binding(runtime: Software | None, section: str, name: str) -> bool:
    """True only when ``section[name]`` was explicitly pinned by the caller."""
    return binding_origin(runtime, section, name) == "caller"


def _record_note(record: Mapping[str, _SelectionValue]) -> dict[str, str]:
    family, reason = str(record.get("family") or "unknown"), str(record.get("reason") or "")
    if str(record.get("selection") or "") == "default_installed" or reason == EXPLICIT_PRESERVED_REASON:
        binding = record.get("binding") or record.get("caller") or record.get("implementation") or family
        return selected_note(family, str(binding), str(record.get("native_kind") or family), reason)
    return binding_note(family, reason or "unspecified")


def records_summary(
    *, arch_family: str, phase: str, records: Iterable[Mapping[str, _SelectionValue]],
) -> Mapping[str, ReportValue]:
    """Project resolved implementation records onto the shared summary schema."""
    return operator_selection_summary(
        arch_family=arch_family, phase=phase, notes=[_record_note(r) for r in records or ()])


def combine_summaries(summaries: Iterable[_SelectionValue | SelectionSummary]) -> SelectionSummary:
    """Union phase-scoped per-iteration summaries into one deterministic record."""
    items = [summary for summary in (summaries or ()) if summary]
    if not items:
        return {}
    arch, phases = "", list[str]()
    selected, degraded = list[dict[str, str]](), list[dict[str, str]]()
    seen_sel, seen_deg = set[tuple[str | None, str | None]](), set[tuple[str | None, str | None]]()
    for item in items:
        if not _is_record(item) or not _has_summary_notes(summary := dict(item)):
            raise ModelingError("implementation_selection_summary_expected")
        arch = arch or str(summary.get("arch_family") or "")
        if (phase := str(summary.get("phase") or "")) and phase not in phases:
            phases.append(phase)
        for note in summary.get("selected_native") or ():
            if (key := (note.get("family"), note.get("binding"))) not in seen_sel:
                seen_sel.add(key)
                selected.append(dict(note))
        for note in summary.get("analytical_degradations") or ():
            if (key := (note.get("family"), note.get("reason"))) not in seen_deg:
                seen_deg.add(key)
                degraded.append(dict(note))
    return {
        "arch_family": arch,
        "phase": "+".join(phases) if phases else "unknown",
        "selected_native": selected,
        "analytical_degradations": degraded,
        "selection_warnings": [f"{n['family']}->{n['fallback']}:{n['reason']}" for n in degraded],
    }


def prepared_selection(bindings: Mapping[str, StackValue], selector: str) -> Selection | None:
    """Reserve optional prepared weights once, independently of active calls."""
    raw = bindings.get(selector)
    if not isinstance(raw, dict) or not is_policy(raw):
        return select(bindings, selector)
    cases = _policy_cases(raw)
    if all(set(_record(case.get("domain"))) == {"model_scopes"} for case in cases):
        for case in cases:
            if "target" in _array(_record(case["domain"]).get("model_scopes")):
                return None if case["binding"] == "analytical" else select({selector: case["binding"]}, selector)
        if "otherwise" not in raw:
            return None
        otherwise = raw["otherwise"]
        return None if otherwise in ("analytical", "error") else select({selector: otherwise}, selector)
    choices = [require_selection({selector: b}, selector) for b in alternatives(raw, selector) if b != "analytical"]
    if choices and any((c.name, c.options) != (choices[0].name, choices[0].options) for c in choices[1:]):
        raise ModelingError(f"implementation_prepared_inventory_must_be_shared:{selector}")
    return choices[0] if choices else None


def _matches(domain: Mapping[str, _SelectionValue], geometry: Mapping[str, int | str | list[str]]) -> bool:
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
            low: _SelectionValue = 0
            if "min" in bounds:
                low = bounds["min"]
            high: _SelectionValue = float("inf")
            if "max" in bounds:
                high = bounds["max"]
            actual = geometry[key]
            if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
                raise ModelingError(f"implementation_domain_invalid_bounds:{key}")
            if not isinstance(actual, int) or not low <= actual <= high:
                return False
    return True


def _impl_name(selector: str, binding: StackValue) -> str:
    return "analytical" if binding == "analytical" else require_selection({selector: binding}, selector).name


def resolve(
    runtime: Software, views: Sequence[RequestView], *, padded_tokens: int, replay_scope: str,
    global_views: Sequence[RequestView] | None = None, model_scope: str = "target",
) -> tuple[Software, tuple[SelectionRecord, ...]]:
    """Select against this model call, before PCP/SP row partitioning."""
    bindings: StackValue = {}
    if "lowerings" in runtime.kernels:
        bindings = runtime.kernels["lowerings"]
    if not isinstance(bindings, dict):
        raise ModelingError("implementation_selection_lowerings_expected")
    if not any(is_policy(raw) for raw in bindings.values()):
        return runtime, ()
    valid = tuple(view for view in views if not view.padding)
    phase_views = valid or tuple(v for v in (global_views or ()) if not v.padding) or views or global_views or ()
    geometry: dict[str, int | str | list[str]] = {
        "phases": sorted({view.phase for view in phase_views}),
        "valid_tokens": sum(view.q_len for view in valid), "padded_tokens": padded_tokens,
        "sequences": len(valid),
        "min_query_tokens": min((v.q_len for v in valid), default=0),
        "max_query_tokens": max((v.q_len for v in valid), default=0),
        "max_context_tokens": max((v.context for v in valid), default=0),
        "min_context_tokens": min((v.context for v in valid), default=0),
        "replay_scope": replay_scope, "model_scope": model_scope,
    }
    resolved, records = dict(bindings), list[SelectionRecord]()
    for selector, raw in bindings.items():
        if not is_policy(raw):
            continue
        for b in alternatives(raw, selector):
            if b != "analytical":
                select({selector: b}, selector)
        cases = _policy_cases(raw)
        matches = [(idx, case) for idx, case in enumerate(cases) if _matches(_record(case["domain"]), geometry)]
        if len(matches) > 1:
            raise ModelingError(f"implementation_domains_overlap:{selector}")
        index: int | str
        matched_case: JsonObject
        if matches:
            index, matched_case = matches[0]
        else:
            index, matched_case = "otherwise", {}
        raw_otherwise = raw.get("otherwise")
        otherwise = "error" if raw_otherwise is None else raw_otherwise
        raw_binding = matched_case.get("binding")
        binding = otherwise if raw_binding is None else raw_binding
        if binding == "error":
            raise ModelingError(f"implementation_domain_unmatched:{selector}:{geometry}")
        candidates: list[SelectionRecord] = [
            {"case": ci, "binding": c["binding"], "implementation": _impl_name(selector, c["binding"]),
             "domain": c["domain"], "matches": bool(_matches(_record(c["domain"]), geometry)),
             "basis": "declared_candidate"}
            for ci, c in enumerate(cases)
        ]
        if otherwise != "error":
            candidates.append({
                "case": "otherwise", "binding": otherwise, "implementation": _impl_name(selector, otherwise),
                "domain": None, "matches": not matches, "basis": "declared_candidate",
            })
        if binding == "analytical":
            resolved.pop(selector)
            implementation, selected_plan = "analytical", plan_record(None)
        else:
            resolved[selector] = binding
            selected = require_selection({selector: binding}, selector)
            implementation, selected_plan = selected.name, plan_record(selected)
        raw_domain = matched_case.get("domain")
        domain: _SelectionValue = {} if raw_domain is None else raw_domain
        records.append({
            "selector": selector, "case": index, "model_scope": model_scope,
            "implementation": implementation,
            "coverage": "analytical_semantic_work" if binding == "analytical" else "declared_implementation_domain",
            "domain": domain, "geometry": geometry, "basis": "selected_software_plan",
            "candidates": tuple(candidates),
            "selected": {"case": index, "binding": binding, "implementation": implementation, "domain": domain},
            "plan": project_json(selected_plan),
        })
    return replace(runtime, kernels={**runtime.kernels, "lowerings": resolved}), tuple(records)


# ---------------------------------------------------------------------------
# Pure SSA Core over LogicalOpNode / PhysicalKernelOp
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LogicalLoweringRegion:
    """Pure-SSA lowering region with its resolved software implementation set."""
    nodes: tuple[LogicalOpNode, ...]
    runtime: Software
    source_dtype: str
    local_tokens: int
    selection_fields: tuple[tuple[NativeField, ...], ...] = ()
    replay_scope: str | None = None

    @classmethod
    def create(
        cls, nodes: tuple[LogicalOpNode, ...], runtime: Software, source_dtype: str, local_tokens: int,
        selections: Sequence[SelectionRecord] = (), replay_scope: str | None = None,
    ) -> LogicalLoweringRegion:
        fields = tuple(freeze_native_fields(r) for r in selections)
        return cls(nodes, runtime, source_dtype, local_tokens, fields, replay_scope)

    @property
    def selections(self) -> tuple[SelectionRecord, ...]:
        return tuple(native_fields(fields) for fields in self.selection_fields)


_LogicalLoweringRegion = LogicalLoweringRegion


def op_capture_segment(op: LogicalOpNode | PhysicalKernelOp) -> CaptureSegmentKey | None:
    return capture_segment_key(op)


def _capture_flag_logical(node: LogicalOpNode) -> bool | None:
    flag = (node.capture.value if node.capture.present else _EMPTY_CAPTURE).graph_captured
    return flag.value if flag.present else None


def _node_deps_logical(node: LogicalOpNode) -> tuple[str, ...]:
    return node.data_deps if not node.control_deps else tuple({d: None for d in (*node.data_deps, *node.control_deps)})


def _with_capture_logical(node: LogicalOpNode, captured: bool, segment: CaptureSegmentKey | None) -> LogicalOpNode:
    decl, state = (node.capture.value if node.capture.present else _EMPTY_CAPTURE), Slot.of(captured)
    key = Slot.of(segment) if segment is not None else EMPTY_SLOT
    if node.capture.present and decl.graph_captured == state and decl.segment == key and decl.segment_ordinal == 0:
        return node
    return replace(node, capture=Slot.of(replace(decl, graph_captured=state, segment_ordinal=0, segment=key)))


def _apply_capture_inheritance_logical(
    nodes: Iterable[LogicalOpNode], state: Mapping[str, CaptureAssignment], source_nodes: Iterable[LogicalOpNode],
) -> tuple[LogicalOpNode, ...]:
    """Inherit capture eligibility and split disjoint runs of the same segment."""
    inherited = {**{n.op_id: (_capture_flag_logical(n), capture_segment_key(n)) for n in source_nodes}, **state}
    entries: list[tuple[LogicalOpNode, bool | None, CaptureSegmentKey | None]] = []
    for node in nodes:
        captured, segment = (
            inherited[node.op_id] if node.op_id in inherited
            else (_capture_flag_logical(node), capture_segment_key(node))
        )
        if captured is None or (captured and segment is None):
            for cands in (node.execution.fusion.fusion_semantic_ids, _node_deps_logical(node) if captured is None else ()):
                values = [inherited[m] for m in cands if m in inherited]
                if values and all(v == values[0] for v in values):
                    captured, segment = values[0]
                    break
        entries.append((node, captured, segment))
    next_ord = 1 + max((seg.local_segment_ordinal for _, _, seg in entries if seg is not None), default=-1)
    result, seen = list[LogicalOpNode](), set[tuple[int, CaptureSegmentKey]]()
    previous: tuple[int, CaptureSegmentKey] | None = None
    active: CaptureSegmentKey | None = None
    for node, captured, segment in entries:
        key = (node.stage, segment) if captured and segment is not None else None
        if key is not None and segment is not None:
            if key != previous:
                active = replace(segment, local_segment_ordinal=next_ord) if key in seen else segment
                next_ord += int(key in seen)
                seen.add(key)
            segment = active
        result.append(node if captured is None else _with_capture_logical(node, captured, segment))
        previous = key
    return tuple(result)


def _capture_policy_key(scope: str, runtime: Software | None) -> tuple[str, frozenset[str] | None]:
    raw_split = runtime.splitting_ops.value if runtime is not None and runtime.splitting_ops.present else None
    return (str(scope), None if raw_split is None else frozenset(raw_split))


def _node_tokens_logical(node: LogicalOpNode, *, include_split: bool = False) -> tuple[str, ...]:
    low = node.execution.lowering
    vals: list[str] = [
        node.semantic_kind, low.implementation.value_or(""),
        low.kernel.value.value if low.kernel.present else "",
        low.native_kind.value.value if low.native_kind.present else "",
        low.aclnn_symbol.value.value if low.aclnn_symbol.present else "",
        low.caller.value_or("") if include_split else (low.semantic_family.value.value if low.semantic_family.present else ""),
    ]
    if include_split and node.capture.present and node.capture.value.capture_split_source.present:
        src = node.capture.value.capture_split_source.value
        vals.extend((src.family.value, src.recipe))
    return tuple(tok for tok in vals if tok)


def _matches_selection_logical(
    node: LogicalOpNode, implementation: str, recipes: AbstractSet[str],
) -> bool:
    if implementation and node.execution.lowering.implementation.value_or("") == implementation:
        return True
    if not recipes:
        return False
    return any(tok in recipes for tok in _node_tokens_logical(node))


def _resolve_region_capture_logical(
    lowered_nodes: Sequence[LogicalOpNode], pre_selected: Mapping[str, CaptureAssignment], selected: CaptureState,
    *, reg_scope: str, runtime: Software | None, next_segment: int,
) -> int:
    """Assign region-local capture state to every lowered/generated SSA node."""
    if not lowered_nodes or all(node.op_id in pre_selected for node in lowered_nodes):
        return next_segment
    raw_split = runtime.splitting_ops.value if runtime is not None and runtime.splitting_ops.present else None
    split: AbstractSet[str] = set(raw_split) if raw_split is not None else _DEFAULT_SPLITTING_OPS
    entries: list[tuple[LogicalOpNode, bool, CaptureSegmentKey | None]] = []
    for node in lowered_nodes:
        if node.op_id in pre_selected:
            entries.append((node, bool(pre_selected[node.op_id][0]), pre_selected[node.op_id][1]))
        elif (members := node.execution.fusion.fusion_semantic_ids) and (
            m_vals := [pre_selected[m] for m in members if m in pre_selected]
        ) and all(item == m_vals[0] for item in m_vals):
            entries.append((node, bool(m_vals[0][0]), m_vals[0][1]))
        elif (cap := _capture_flag_logical(node)) is not None and (seg := capture_segment_key(node)) is not None:
            entries.append((node, cap, seg))
        elif node.op_id in selected and selected[node.op_id][0] is not None and selected[node.op_id][1] is not None:
            entries.append((node, bool(selected[node.op_id][0]), None))
        else:
            toks = _node_tokens_logical(node, include_split=True)
            entries.append((node, (reg_scope == "full") or split.isdisjoint(toks), None))
    idx = 0
    while idx < len(entries):
        stage, cap, end = entries[idx][0].stage, entries[idx][1], idx + 1
        while end < len(entries) and entries[end][0].stage == stage and entries[end][1] == cap:
            end += 1
        known = [entries[j][2] for j in range(idx, end) if entries[j][2] is not None]
        fallback_seg = known[0] if known else CaptureSegmentKey("body", "body", next_segment)
        next_segment += int(not known)
        for j in range(idx, end):
            selected[entries[j][0].op_id] = (entries[j][1], fallback_seg if entries[j][2] is None else entries[j][2])
        idx = end
    return next_segment


def _ordered_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """A fused producer may move past an independent branch but not a dependency."""
    positions, by_id = {n.op_id: i for i, n in enumerate(nodes)}, {n.op_id: n for n in nodes}
    waiting, users = dict[str, int](), defaultdict[str, list[str]](list)
    for node in nodes:
        internal = {dep for dep in _node_deps_logical(node) if dep in by_id}
        waiting[node.op_id] = len(internal)
        for dep in internal:
            users[dep].append(node.op_id)
    ready = [positions[k] for k, c in waiting.items() if c == 0]
    heapq.heapify(ready)
    result: list[LogicalOpNode] = []
    while ready:
        node = nodes[heapq.heappop(ready)]
        result.append(node)
        for consumer in users[node.op_id]:
            waiting[consumer] -= 1
            if waiting[consumer] == 0:
                heapq.heappush(ready, positions[consumer])
    if len(result) != len(nodes):
        raise ModelingError("native_fusion_external_dependency_cycle")
    return tuple(result)


def selection_delivery(
    ops: Sequence[LogicalOpNode], records: Iterable[Mapping[str, _SelectionValue]],
    public_outputs: Sequence[str] = (),
) -> tuple[SelectionRecord, ...]:
    """Attach the actual selected occurrence/program boundary for T12/T04."""
    result: list[SelectionRecord] = []
    for record in records:
        selected, plan = _record(record.get("selected")), _record(record.get("plan"))
        impl_name = impl_val if isinstance((impl_val := selected.get("implementation")), str) else ""
        recipes = {str(item) for item in _array(plan.get("recipes"))}
        matched = tuple(n for n in ops if _matches_selection_logical(n, impl_name, recipes))
        outputs, executions = selection_occurrences(matched)
        result.append({
            **record,
            "delivery": {
                "selector": record.get("selector"), "selected": selected, "program": plan,
                "producer_outputs": tuple(outputs), "executions": executions, "public_roots": tuple(public_outputs),
            },
        })
    return tuple(result)


def annotate(
    ops: Sequence[LogicalOpNode], records: Sequence[Mapping[str, _SelectionValue]],
) -> tuple[LogicalOpNode, ...]:
    """Retain the decision on one SSA graph root without copying it to every layer."""
    if not records or not ops:
        return tuple(ops)
    result = list(ops)
    for record in records:
        selected = _record(record.get("selected"))
        if not isinstance((implementation := selected.get("implementation")), str):
            continue
        recipes = {str(item) for item in _array(_record(record.get("plan")).get("recipes"))}
        match_idx = next((i for i, n in enumerate(result) if _matches_selection_logical(n, implementation, recipes)), None)
        if match_idx is None:
            continue
        node = result[match_idx]
        kind, selector, reason = selected.get("kind"), record.get("selector"), selected.get("reason")
        decl = NativeSelection(
            implementation=implementation, selector_label=kind if isinstance(kind, str) else "",
            pass_id=selector if isinstance(selector, str) else "", reason=reason if isinstance(reason, str) else "",
        )
        result[match_idx] = replace(node, execution=replace(
            node.execution, lowering=replace(node.execution.lowering, selection=Slot.of(decl)),
        ))
    return tuple(result)


def graph_selections(ops: Iterable[LogicalOpNode]) -> tuple[SelectionRecord, ...]:
    result: list[SelectionRecord] = []
    for node in ops:
        if (sel := node.execution.lowering.selection).present and sel.value.pass_id and sel.value.implementation:
            val = sel.value
            scope = "draft" if node.role == "draft" else "target"
            plan_token = node.execution.lowering.implementation.value_or(node.semantic_kind)
            result.append({
                "selector": val.pass_id, "case": "native", "implementation": val.implementation,
                "coverage": node.execution.lowering.model_coverage.text_or("declared_native"), "model_scope": scope,
                "selected": {"implementation": val.implementation, "kind": val.selector_label, "reason": val.reason},
                "plan": {"recipes": (plan_token,)},
            })
    return tuple(result)


def lower_regions_logical(
    regions: Sequence[LogicalLoweringRegion], *, replay_scope: str, runtime: Software,
    prefix: Iterable[LogicalOpNode] = (), resource_fusion: bool = True, public_outputs: tuple[str, ...] = (),
    graph: GraphPolicy | None = None,
) -> tuple[tuple[LogicalOpNode, ...], tuple[SelectionRecord, ...]]:
    """Insert representations, partition the SSA prefix+region DAG, lower, and fuse."""
    from .graph import GraphPolicy
    from .transforms import (
        apply_resource_fusion_logical,
        insert_representations_logical,
        lower_implementations_logical,
    )

    graph_policy = graph if graph is not None else GraphPolicy()
    prefix_nodes = tuple(prefix)
    inserted_regions = [insert_representations_logical(r.nodes, r.runtime, r.source_dtype) for r in regions]
    region_scopes = [r.replay_scope if r.replay_scope is not None else replay_scope for r in regions]
    base_key = _capture_policy_key(replay_scope, runtime)
    region_keys = [_capture_policy_key(sc, r.runtime) for r, sc in zip(regions, region_scopes, strict=True)]
    any_captured = replay_scope != "none" or any(sc != "none" for sc in region_scopes)
    if not any(key != base_key for key in region_keys):
        actual = prefix_nodes + tuple(n for ns, _ in inserted_regions for n in ns)
        annotated_actual = graph_policy.apply(actual, replay_scope, runtime, invocation_id="body")
        ann_iter = iter(annotated_actual)
        annotated_prefix = tuple(islice(ann_iter, len(prefix_nodes)))
        annotated_regions = [tuple(islice(ann_iter, len(ns))) for ns, _ in inserted_regions]
    else:
        join_first = bool(prefix_nodes) and bool(regions) and replay_scope != "none" and region_keys[0] == base_key
        annotated_prefix = () if join_first else (
            graph_policy.apply(prefix_nodes, replay_scope, runtime, invocation_id="body") if prefix_nodes else ()
        )
        annotated_regions, idx = [()] * len(regions), 0
        while idx < len(regions):
            reg_scope, reg_key = region_scopes[idx], region_keys[idx]
            if reg_scope == "none":
                ns_i = inserted_regions[idx][0]
                annotated_regions[idx] = tuple(_with_capture_logical(n, False, None) for n in ns_i) if any_captured else tuple(ns_i)
                idx += 1
                continue
            group_end = idx + 1
            while group_end < len(regions) and region_keys[group_end] == reg_key:
                group_end += 1
            lead = prefix_nodes if (idx == 0 and join_first) else ()
            group = lead + tuple(n for j in range(idx, group_end) for n in inserted_regions[j][0])
            g_iter = iter(
                graph_policy.apply(group, reg_scope, regions[idx].runtime, invocation_id=f"body.region.{idx}")
                if group else ()
            )
            if lead:
                annotated_prefix = tuple(islice(g_iter, len(lead)))
            for j in range(idx, group_end):
                annotated_regions[j] = tuple(islice(g_iter, len(inserted_regions[j][0])))
            idx = group_end
        annotated_actual = annotated_prefix + tuple(n for ann in annotated_regions for n in ann)
    state = {n.op_id: (_capture_flag_logical(n), capture_segment_key(n)) for n in annotated_actual}
    next_seg = max((seg.local_segment_ordinal for _c, seg in state.values() if seg is not None), default=0) + 1
    lowered: list[tuple[LogicalOpNode, ...]] = []
    for region, (_, preact), annotated, reg_scope in zip(
            regions, inserted_regions, annotated_regions, region_scopes, strict=True):
        selected = {n.op_id: state[n.op_id] for n in annotated if n.op_id in state}
        pre_selected = dict(selected)
        lowered_nodes = lower_implementations_logical(
            annotated, region.runtime, region.source_dtype, resource_fusion=False,
            local_tokens=region.local_tokens, replay_scope=reg_scope, capture_state=selected,
            skip_passes=("activation_quantization",), preactivated=preact,
        )
        if reg_scope == "none" and any_captured:
            lowered_nodes = tuple(_with_capture_logical(n, False, None) for n in lowered_nodes)
            for node in lowered_nodes:
                selected[node.op_id] = (False, None)
        elif reg_scope != "none":
            next_seg = _resolve_region_capture_logical(
                lowered_nodes, pre_selected, selected,
                reg_scope=reg_scope, runtime=region.runtime, next_segment=next_seg,
            )
        lowered.append(lowered_nodes)
        state.update(selected)
    lowered = [
        tuple(
            _with_capture_logical(n, cap, state[n.op_id][1])
            if n.op_id in state and (cap := state[n.op_id][0]) is not None else n
            for n in ns
        )
        for ns in lowered
    ]
    transformed, result = (*annotated_prefix, *(n for ns in lowered for n in ns)), list(annotated_prefix)
    if resource_fusion:
        for region, nodes in zip(regions, lowered, strict=True):
            result.extend(
                apply_resource_fusion_logical(
                    nodes, region.runtime, local_tokens=region.local_tokens, public_outputs=public_outputs,
                ),
            )
        positions = {n.op_id: i for i, n in enumerate(transformed)}

        def _position(node: LogicalOpNode) -> int:
            return min(positions[m] for m in (node.execution.fusion.fusion_semantic_ids or (node.op_id,)) if m in positions)

        result = list(_ordered_logical(sorted(result, key=_position)))
    else:
        for nodes in lowered:
            result.extend(nodes)
    if any_captured:
        result = list(_apply_capture_inheritance_logical(result, state, annotated_actual))
    selections = selection_delivery(
        tuple(result), tuple(rec for r in regions for rec in r.selections),
        public_outputs=public_outputs,
    )
    return annotate(result, selections), selections


_lower_regions_logical = lower_regions_logical
