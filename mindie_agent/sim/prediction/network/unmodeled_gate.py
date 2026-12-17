# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural timing gate for genuinely unmodeled attention cores.

[Role] Keep structure export available while refusing to fabricate timing for a
  layer whose attention core has no physical model.
[Invariants] Only ``attention`` in ``unmodeled``/``projection_only``, an
  executed ``unmodeled_attention``/``unmodeled_attention_core`` recipe, or an
  operator that declares an unmodeled component blocks a timing entry point. Known
  GQA/MLA/KDA/GDN backbones that merely carry informational
  ``unmodeled_features`` notes keep executing. Every refusal carries a
  ``mindie-unmodeled-structure-hint/1`` payload.
[Timeouts & Locks] Pure record inspection; no I/O, Device or Engine work.
[Side-Effect Policy] Raises a value exception or returns immutable hints.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TypedDict

from mindie_agent.contracts import vocabulary
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    project_json,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.structure_native import WireValue, is_wire_array, wire_truth

_CaseDeclaration = Case | ModelSpec | Mapping[str, WireValue]
_OperatorInput = LogicalOpNode | PhysicalKernelOp | Mapping[str, WireValue]


class _BlockerRecord(TypedDict):
    layer_index: int
    architecture: str
    attention: str
    recipes: tuple[str, ...]
    op_ids: tuple[str, ...]


UNMODELED_ATTENTION_KINDS = frozenset({"unmodeled", "projection_only"})
UNMODELED_ATTENTION_RECIPES = frozenset({"unmodeled_attention", "unmodeled_attention_core"})
ONBOARDING_SCHEMA = "mindie-unmodeled-structure-hint/1"
HINT_KEYS = "unmodeled_structure_onboarding_hints"
TIMING_ENTRIES = (
    "predict", "operator_costs", "graph_costs", "execution_prepare",
    "analyze_network_efficiency", "solve_sla_sizing", "sweep_topologies", "sweep_engine",
)
_AGENT_DIRECTIVE = (
    "implement the physical model inside mindie-sim/catalog + mindie_sim/prediction per the attached "
    "onboarding hint; structure export stays available, but no timing, throughput or efficiency number "
    "is fabricated for an unmodeled core"
)


@dataclass(frozen=True, slots=True)
class _Blocker:
    layer_index: int
    architecture: str
    attention: str
    recipes: tuple[str, ...] = ()
    op_ids: tuple[str, ...] = ()

    def to_wire(self) -> _BlockerRecord:
        return {
            "layer_index": self.layer_index, "architecture": self.architecture,
            "attention": self.attention, "recipes": self.recipes, "op_ids": self.op_ids,
        }

    def merge(self, other: _Blocker) -> _Blocker:
        return replace(
            self, recipes=tuple(sorted(set(self.recipes + other.recipes))),
            op_ids=tuple(sorted(set(self.op_ids + other.op_ids))),
        )


def _layer_index(value: WireValue | None) -> int:
    if value is None or value is JsonNull.NULL:
        return -1
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"unmodeled_layer_index_invalid:{value!r}")


def _declared_layer(
    *, index: WireValue = -1, architecture: WireValue = "", attention: WireValue = "", **_extra: WireValue,
) -> _Blocker:
    kind = str(attention) if wire_truth(attention) else ""
    return _Blocker(_layer_index(index), str(architecture) if wire_truth(architecture) else kind, kind)


def _wire_layers(
    *, layer_plans: WireValue = JsonNull.NULL, layer_overrides: WireValue = JsonNull.NULL,
    layers: WireValue = JsonNull.NULL, **_extra: WireValue,
) -> Iterator[_Blocker]:
    overrides = (
        wire_mapping(project_json(layer_overrides), "unmodeled_layer_overrides_invalid")
        if layer_overrides is not JsonNull.NULL and layer_overrides is not None else {}
    )
    if layer_plans is JsonNull.NULL or layer_plans is None:
        if not overrides:
            return
        count = len(overrides) if layers is JsonNull.NULL else _layer_index(layers)
        layer_plans = tuple({"index": i} for i in range(count))
    if not is_wire_array(layer_plans):
        raise ModelingError("unmodeled_layer_plans_invalid")
    for raw in layer_plans:
        row = wire_mapping(project_json(raw), "unmodeled_layer_invalid")
        plan = _declared_layer(**row)
        key = str(plan.layer_index)
        if key in overrides:
            override = wire_mapping(overrides[key], "unmodeled_layer_override_invalid")
            plan = _declared_layer(**{**row, **override, "index": plan.layer_index})
        yield plan


def _declared_layers(declaration: _CaseDeclaration | None) -> Iterator[_Blocker]:
    if declaration is None:
        return
    model = declaration.model if isinstance(declaration, Case) else declaration
    if isinstance(model, ModelSpec):
        for plan in model.layer_plans:
            if plan.attention in UNMODELED_ATTENTION_KINDS:
                yield _Blocker(plan.index, plan.architecture or plan.attention, plan.attention)
        return
    if "model" in model:
        declaration_value = model["model"]
        # A model name carries no nested declaration. A structure report may
        # still carry its layer plans at the top level.
        if not isinstance(declaration_value, str):
            model = wire_mapping(project_json(declaration_value), "unmodeled_model_invalid")
    yield from _wire_layers(**model)


def _reported_blocker(
    recipe: str, op_id: str, operator_layer: WireValue, /, *,
    blocks_timing: WireValue = False, unmodeled_component: WireValue = JsonNull.NULL,
    architecture: WireValue = "unmodeled", attention_kind: WireValue = "unmodeled",
    layer: WireValue = -1, **_extra: WireValue,
) -> _Blocker | None:
    if recipe not in UNMODELED_ATTENTION_RECIPES and not wire_truth(blocks_timing):
        return None
    arch = unmodeled_component if wire_truth(unmodeled_component) else architecture
    return _Blocker(
        _layer_index(layer if operator_layer is JsonNull.NULL else operator_layer),
        str(arch) if wire_truth(arch) else "unmodeled",
        str(attention_kind) if wire_truth(attention_kind) else "unmodeled",
        (recipe,) if recipe else (), (op_id,) if op_id else (),
    )


def _report_operator(
    *, recipe: WireValue = "", op_id: WireValue = "", layer: WireValue = JsonNull.NULL,
    metadata: WireValue = JsonNull.NULL, **_extra: WireValue,
) -> _Blocker | None:
    """Decode both the object and the ordered-pair representation of operator metadata."""
    fields: dict[str, WireValue] = {}
    if is_wire_array(metadata):
        for pair in metadata:
            if not is_wire_array(pair) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ModelingError("unmodeled_operator_record_invalid")
            fields[pair[0]] = pair[1]
    elif metadata is not None and metadata is not JsonNull.NULL:
        fields.update(wire_mapping(project_json(metadata), "unmodeled_operator_record_invalid"))
    return _reported_blocker(
        recipe if isinstance(recipe, str) else "", str(op_id) if wire_truth(op_id) else "", layer, **fields,
    )


def _operator_blocker(
    op: _OperatorInput, found: Mapping[tuple[int, str], _Blocker],
) -> _Blocker | None:
    if isinstance(op, PhysicalKernelOp):
        return None
    if not isinstance(op, LogicalOpNode):
        return _report_operator(**op)
    execution = op.execution
    if not execution.runtime.unmodeled_component.present:
        return None
    prior = [record for record in found.values() if record.layer_index == op.layer_idx]
    default_attention = prior[0].attention if len(prior) == 1 else "unmodeled"
    marker = execution.lowering.implementation.value_or("")
    return _Blocker(
        op.layer_idx, execution.runtime.unmodeled_component.value,
        execution.attention.attention.text_or(default_attention),
        (marker,) if marker else (), (op.op_id,) if op.op_id else (),
    )


def op_blocks_timing(op: _OperatorInput) -> bool:
    """True only for an executed operator that would fabricate attention time."""
    return _operator_blocker(op, {}) is not None


def _blockers(case_like: _CaseDeclaration | None, ops: Iterable[_OperatorInput]) -> tuple[_Blocker, ...]:
    found: dict[tuple[int, str], _Blocker] = {}
    for plan in _declared_layers(case_like):
        if plan.attention in UNMODELED_ATTENTION_KINDS:
            found.setdefault((plan.layer_index, plan.architecture), plan)
    for op in ops:
        record = _operator_blocker(op, found)
        if record is None:
            continue
        key = (record.layer_index, record.architecture)
        if key not in found and record.layer_index < 0:
            key = next((item for item in found if item[1] == record.architecture), key)
        found[key] = found[key].merge(record) if key in found else record
    return tuple(found[key] for key in sorted(found))


def collect_blockers(
    case_like: _CaseDeclaration | None = None, ops: Iterable[_OperatorInput] = (),
) -> tuple[_BlockerRecord, ...]:
    """Declared core holes in the model declaration and the executed graph."""
    return tuple(record.to_wire() for record in _blockers(case_like, ops))


def _hint_for(blocker: _BlockerRecord) -> JsonObject:
    """Project a merged blocker supplied by the streaming structure scan."""
    return _blocker_hint(_Blocker(**blocker))


def _blocker_hint(blocker: _Blocker) -> JsonObject:
    recipes: list[JsonValue] = list(blocker.recipes)
    op_ids: list[JsonValue] = list(blocker.op_ids)
    return normalize_json_object(vocabulary.build_unmodeled_onboarding_hint(
        observed_kernel_name=f"{blocker.architecture}_attention",
        observed_op_type=blocker.attention,
        observed_abi_summary={
            "layer_index": blocker.layer_index, "architecture": blocker.architecture,
            "attention_kind": blocker.attention, "unmodeled_recipes": recipes, "op_ids": op_ids,
            "charging_policy": "no_timing_fabricated_for_unmodeled_core",
        },
    ))


def structure_hints(
    ops: Iterable[_OperatorInput] = (), case_like: _CaseDeclaration | None = None,
) -> tuple[dict[str, PlainJsonValue], ...]:
    """Deterministic hints for a partial structure payload (never raises)."""
    return tuple(plain_json_object(_blocker_hint(blocker)) for blocker in _blockers(case_like, ops))


def _runtime_dual_batch_overlap(case_like: _CaseDeclaration | None) -> bool:
    if case_like is None or isinstance(case_like, (Case, ModelSpec)) or "runtime" not in case_like:
        return False
    runtime = wire_mapping(project_json(case_like["runtime"]), "unmodeled_runtime_invalid")
    return "dual_batch_overlap" in runtime and wire_truth(runtime["dual_batch_overlap"])


def assert_timing_supported(
    case_like: _CaseDeclaration | None = None, ops: Iterable[_OperatorInput] = (), *, entry: str,
) -> None:
    """Refuse to price a graph whose attention core or DBO mode has no physical model."""
    if _runtime_dual_batch_overlap(case_like):
        raise UnmodeledCapabilityError(
            capability="dbo", entry=entry, code="unmodeled_in_op_dbo_pending_stage3",
            message=f"{entry} refused to fabricate timing for dual_batch_overlap=True: whole-graph DBO splitting has been removed and in-operator DBO is scheduled for operators/grouped_moe & operators/mc2.",
            affected_results=_affected_results(entry), minimal_replay_input={"dual_batch_overlap": True},
        )
    blockers = _blockers(case_like, ops)
    if not blockers:
        return
    first = blockers[0]
    detail = f"layer {first.layer_index} architecture {first.architecture!r} declares attention {first.attention!r}"
    if first.recipes:
        detail += f" and executes {', '.join(first.recipes)}"
    raise UnmodeledCapabilityError(
        capability="attention", entry=entry, code=f"unmodeled_attention_core:{first.architecture}",
        message=f"{entry} refused to fabricate timing: {detail}. Action: {_AGENT_DIRECTIVE} (onboarding schema {ONBOARDING_SCHEMA}).",
        blockers=({
            "layer_index": b.layer_index, "architecture": b.architecture, "attention": b.attention,
            "recipes": project_json(b.recipes), "op_ids": project_json(b.op_ids),
        } for b in blockers),
        hints=tuple(_blocker_hint(b) for b in blockers), affected_results=_affected_results(entry),
        minimal_replay_input={"attention": first.attention, "architecture": first.architecture, "layer_index": first.layer_index},
    )


_AFFECTED_RESULTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "predict": ("latency", "throughput", "metrics"), "execution_prepare": ("latency", "throughput", "metrics"),
    "operator_costs": ("latency", "operator_timeline"), "graph_costs": ("latency", "operator_timeline"),
    "analyze_network_efficiency": ("mbu", "mfu", "efficiency", "roofline"),
    "solve_sla_sizing": ("sla_concurrency", "throughput"),
    "sweep_topologies": ("topology_ranking", "throughput", "latency"),
    "sweep_engine": ("topology_ranking", "throughput", "latency"),
})


def _affected_results(entry: str) -> tuple[str, ...]:
    if entry in _AFFECTED_RESULTS:
        return _AFFECTED_RESULTS[entry]
    return ("latency",)


def assert_report_supported(report: JsonObject | None, *, entry: str) -> None:
    """Inspect a precomputed operator/timeline report before reusing it."""
    if report is None:
        return
    ops: list[Mapping[str, WireValue]] = []
    for key in ("operators", "timeline"):
        if key not in report:
            continue
        for raw in wire_array(report[key], f"unmodeled_report_rows_invalid:{key}"):
            row = wire_mapping(raw, "unmodeled_report_row_invalid")
            if "operator" in row:
                ops.append(wire_mapping(row["operator"], "unmodeled_report_operator_invalid"))
            elif "recipe" in row or "family" in row:
                ops.append(row)
    assert_timing_supported(None, tuple(ops), entry=entry)


__all__ = [
    "HINT_KEYS", "ONBOARDING_SCHEMA", "TIMING_ENTRIES",
    "UNMODELED_ATTENTION_KINDS", "UNMODELED_ATTENTION_RECIPES",
    "assert_report_supported", "assert_timing_supported", "collect_blockers",
    "op_blocks_timing", "structure_hints",
]
