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
from types import MappingProxyType
from typing import TypedDict

from mindie_agent.contracts import vocabulary
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    project_json,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.structure_native import WireValue, is_wire_array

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


def _model_of(case_like: _CaseDeclaration | None) -> ModelSpec | Mapping[str, WireValue] | None:
    """Return the declared model record from a Case, raw mapping or ModelSpec."""
    if case_like is None:
        return None
    if isinstance(case_like, Mapping):
        model = case_like.get("model")
        if isinstance(model, Mapping):
            return model
        return case_like if "layer_plans" in case_like else None
    return case_like.model if isinstance(case_like, Case) else case_like


def _layer_index(value: WireValue | None) -> int:
    if value is None:
        return -1
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"unmodeled_layer_index_invalid:{value!r}")


def _plan_text(override: Mapping[str, WireValue] | None, row: Mapping[str, WireValue], key: str) -> str:
    val = override[key] if override is not None and key in override else row.get(key)
    return "" if val is None else str(val)


def _iter_plans(model: ModelSpec | Mapping[str, WireValue] | None) -> Iterator[tuple[int, str, str]]:
    if isinstance(model, ModelSpec):
        for plan in model.layer_plans:
            yield plan.index, plan.attention, plan.architecture
        return
    if model is None:
        return
    plans, raw_overrides = model.get("layer_plans"), model.get("layer_overrides")
    overrides: dict[str, Mapping[str, WireValue]] = (
        {str(k): v for k, v in raw_overrides.items() if isinstance(v, Mapping)} if isinstance(raw_overrides, Mapping) else {}
    )
    if plans is None and overrides:
        plans = tuple({"index": i} for i in range(max(1, _layer_index(model.get("layers") or len(overrides)))))
    if plans is not None and is_wire_array(plans):
        for row in plans:
            if isinstance(row, Mapping):
                idx = _layer_index(row.get("index"))
                ov = overrides.get(str(idx))
                yield idx, _plan_text(ov, row, "attention"), _plan_text(ov, row, "architecture")


def _report_fields(op: Mapping[str, WireValue]) -> dict[str, WireValue]:
    raw = op.get("metadata")
    if isinstance(raw, Mapping):
        return dict(raw)
    if raw is None or not is_wire_array(raw):
        return {}
    fields: dict[str, WireValue] = {}
    for pair in raw:
        if not is_wire_array(pair) or len(pair) != 2 or not isinstance(pair[0], str):
            raise ModelingError("unmodeled_operator_record_invalid")
        fields[pair[0]] = pair[1]
    return fields


def _typed_blocker_fields(
    index: int, execution: OpExecutionContract, marker: str, op_id: str,
    found: Mapping[tuple[int, str], _BlockerRecord],
) -> tuple[int, str, str, str, str]:
    prior = [record for record in found.values() if record["layer_index"] == index]
    default_rec = prior[0] if len(prior) == 1 else None
    arch_default = default_rec["architecture"] if default_rec is not None else "unmodeled"
    attn_default = default_rec["attention"] if default_rec is not None else "unmodeled"
    return (
        index, execution.runtime.unmodeled_component.value_or(arch_default),
        execution.attention.attention.text_or(attn_default), marker, op_id,
    )


def _logical_blocks(node: LogicalOpNode) -> bool:
    return node.execution.runtime.unmodeled_component.present


def _logical_blocker_fields(
    node: LogicalOpNode, found: Mapping[tuple[int, str], _BlockerRecord],
) -> tuple[int, str, str, str, str]:
    return _typed_blocker_fields(
        node.layer_idx, node.execution, node.execution.lowering.implementation.value_or(""), node.op_id, found,
    )


def op_blocks_timing(op: _OperatorInput) -> bool:
    """True only for an executed operator that would fabricate attention time."""
    match op:
        case LogicalOpNode():
            return _logical_blocks(op)
        case PhysicalKernelOp():
            return False
        case Mapping():
            raw_recipe = op.get("recipe")
            return (
                (isinstance(raw_recipe, str) and raw_recipe in UNMODELED_ATTENTION_RECIPES)
                or bool(_report_fields(op).get("blocks_timing"))
            )


def _op_unmodeled_fields(
    op: _OperatorInput, found: Mapping[tuple[int, str], _BlockerRecord],
) -> tuple[int, str, str, str, str] | None:
    match op:
        case LogicalOpNode():
            return _logical_blocker_fields(op, found)
        case PhysicalKernelOp():
            return None
        case Mapping():
            fields = _report_fields(op)
            raw_recipe, raw_op_id = op.get("recipe"), op.get("op_id")
            raw_arch = fields.get("unmodeled_component") or fields.get("architecture")
            raw_attn = fields.get("attention_kind")
            return (
                _layer_index(op["layer"] if "layer" in op else fields.get("layer")),
                str(raw_arch) if raw_arch else "unmodeled", str(raw_attn) if raw_attn else "unmodeled",
                raw_recipe if isinstance(raw_recipe, str) else "", str(raw_op_id) if raw_op_id is not None else "",
            )


def _blocker_record(
    index: int, architecture: str, attention: str, recipes: Iterable[str] = (), op_ids: Iterable[str] = (),
) -> _BlockerRecord:
    return {
        "layer_index": int(index), "architecture": str(architecture or attention or "unknown"),
        "attention": str(attention), "recipes": tuple(sorted(set(recipes))), "op_ids": tuple(sorted(set(op_ids))),
    }


def collect_blockers(
    case_like: _CaseDeclaration | None = None, ops: Iterable[_OperatorInput] = (),
) -> tuple[_BlockerRecord, ...]:
    """Declared core holes in the model declaration and the executed graph."""
    found: dict[tuple[int, str], _BlockerRecord] = {}
    for index, attention, architecture in _iter_plans(_model_of(case_like)):
        if attention in UNMODELED_ATTENTION_KINDS:
            found.setdefault((index, architecture), _blocker_record(index, architecture, attention))
    for op in ops or ():
        if not op_blocks_timing(op):
            continue
        extracted = _op_unmodeled_fields(op, found)
        if extracted is None:
            continue
        index, architecture, attention, recipe, op_id = extracted
        key = (index, architecture)
        if key not in found and index < 0:
            same_core = next((item for item in found if item[1] == architecture), None)
            if same_core is not None:
                key = same_core
        record = found.setdefault(key, _blocker_record(index, architecture, attention))
        if recipe:
            record["recipes"] = tuple(sorted(set(record["recipes"]) | {recipe}))
        if op_id:
            record["op_ids"] = tuple(sorted(set(record["op_ids"]) | {op_id}))
    return tuple(found[key] for key in sorted(found))


def _hint_for(blocker: _BlockerRecord) -> JsonObject:
    recipes: list[JsonValue] = list(blocker["recipes"])
    op_ids: list[JsonValue] = list(blocker["op_ids"])
    return normalize_json_object(vocabulary.build_unmodeled_onboarding_hint(
        observed_kernel_name=f"{blocker['architecture']}_attention",
        observed_op_type=blocker["attention"],
        observed_abi_summary={
            "layer_index": blocker["layer_index"], "architecture": blocker["architecture"],
            "attention_kind": blocker["attention"], "unmodeled_recipes": recipes, "op_ids": op_ids,
            "charging_policy": "no_timing_fabricated_for_unmodeled_core",
        },
    ))


def structure_hints(
    ops: Iterable[_OperatorInput] = (), case_like: _CaseDeclaration | None = None,
) -> tuple[dict[str, PlainJsonValue], ...]:
    """Deterministic hints for a partial structure payload (never raises)."""
    return tuple(plain_json_object(_hint_for(blocker)) for blocker in collect_blockers(case_like, ops))


def _runtime_dual_batch_overlap(case_like: _CaseDeclaration | None) -> bool:
    runtime = case_like.get("runtime") if isinstance(case_like, Mapping) else None
    return isinstance(runtime, Mapping) and bool(runtime.get("dual_batch_overlap", False))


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
    blockers = collect_blockers(case_like, ops)
    if not blockers:
        return
    first = blockers[0]
    detail = f"layer {first['layer_index']} architecture {first['architecture']!r} declares attention {first['attention']!r}"
    if first["recipes"]:
        detail += f" and executes {', '.join(first['recipes'])}"
    raise UnmodeledCapabilityError(
        capability="attention", entry=entry, code=f"unmodeled_attention_core:{first['architecture']}",
        message=f"{entry} refused to fabricate timing: {detail}. Action: {_AGENT_DIRECTIVE} (onboarding schema {ONBOARDING_SCHEMA}).",
        blockers=({
            "layer_index": b["layer_index"], "architecture": b["architecture"], "attention": b["attention"],
            "recipes": project_json(b["recipes"]), "op_ids": project_json(b["op_ids"]),
        } for b in blockers),
        hints=tuple(_hint_for(b) for b in blockers), affected_results=_affected_results(entry),
        minimal_replay_input={"attention": first["attention"], "architecture": first["architecture"], "layer_index": first["layer_index"]},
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


def assert_report_supported(report: WireValue | None, *, entry: str) -> None:
    """Inspect a precomputed operator/timeline report before reusing it."""
    if not isinstance(report, Mapping):
        return
    ops: list[Mapping[str, WireValue]] = []
    for key in ("operators", "timeline"):
        if isinstance(rows := report.get(key), (list, tuple)):
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                if isinstance(nested := row.get("operator"), Mapping):
                    ops.append(nested)
                elif "recipe" in row or "family" in row:
                    ops.append(row)
    assert_timing_supported(None, tuple(ops), entry=entry)


__all__ = [
    "HINT_KEYS", "ONBOARDING_SCHEMA", "TIMING_ENTRIES",
    "UNMODELED_ATTENTION_KINDS", "UNMODELED_ATTENTION_RECIPES",
    "assert_report_supported", "assert_timing_supported", "collect_blockers",
    "op_blocks_timing", "structure_hints",
]
