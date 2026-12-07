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
from typing import TypedDict

from mindie_agent.contracts import vocabulary
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_object,
    project_json,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.structure_native import WireValue, is_wire_array

_CaseDeclaration = Case | ModelSpec | Mapping[str, WireValue]
_OperatorInput = OpSpec | Mapping[str, WireValue]


class _BlockerRecord(TypedDict):
    layer_index: int
    architecture: str
    attention: str
    recipes: tuple[str, ...]
    op_ids: tuple[str, ...]


UNMODELED_ATTENTION_KINDS = frozenset({"unmodeled", "projection_only"})
UNMODELED_ATTENTION_RECIPES = frozenset({
    "unmodeled_attention", "unmodeled_attention_core",
})
ONBOARDING_SCHEMA = "mindie-unmodeled-structure-hint/1"
HINT_KEYS = "unmodeled_structure_onboarding_hints"
TIMING_ENTRIES = (
    "predict", "operator_costs", "graph_costs", "execution_prepare",
    "analyze_network_efficiency",
    "solve_sla_sizing", "sweep_topologies", "sweep_engine",
)
_AGENT_DIRECTIVE = (
    "implement the physical model inside mindie-sim/catalog + "
    "mindie_sim/prediction per the attached onboarding hint; structure export "
    "stays available, but no timing, throughput or efficiency number is "
    "fabricated for an unmodeled core"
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


def _iter_plans(model: ModelSpec | Mapping[str, WireValue] | None) -> Iterator[tuple[int, str, str]]:
    if isinstance(model, ModelSpec):
        for plan in model.layer_plans:
            yield plan.index, plan.attention, plan.architecture
        return
    if model is None:
        return

    plans = model.get("layer_plans")
    raw_overrides = model.get("layer_overrides")
    overrides: dict[str, Mapping[str, WireValue]] = {}
    if isinstance(raw_overrides, Mapping):
        overrides = {str(key): value for key, value in raw_overrides.items() if isinstance(value, Mapping)}
    if plans is None and overrides:
        count = _layer_index(model.get("layers") or len(overrides))
        plans = tuple({"index": index} for index in range(max(1, count)))
    if plans is not None and is_wire_array(plans):
        for row in plans:
            if isinstance(row, Mapping):
                index = _layer_index(row.get("index"))
                override = overrides.get(str(index), {})
                yield (
                    index, str(override.get("attention", row.get("attention", ""))),
                    str(override.get("architecture", row.get("architecture", ""))),
                )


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


def op_blocks_timing(op: _OperatorInput) -> bool:
    """True only for an executed operator that would fabricate attention time."""
    if isinstance(op, OpSpec):
        return (op.recipe in UNMODELED_ATTENTION_RECIPES
                or op.execution.runtime.unmodeled_component.present)
    return (str(op.get("recipe", "")) in UNMODELED_ATTENTION_RECIPES
            or bool(_report_fields(op).get("blocks_timing")))


def _blocker_record(
    index: int,
    architecture: str,
    attention: str,
    recipes: Iterable[str] = (),
    op_ids: Iterable[str] = (),
) -> _BlockerRecord:
    return {
        "layer_index": int(index),
        "architecture": str(architecture or attention or "unknown"),
        "attention": str(attention),
        "recipes": tuple(sorted(set(recipes))),
        "op_ids": tuple(sorted(set(op_ids))),
    }


def collect_blockers(
    case_like: _CaseDeclaration | None = None,
    ops: Iterable[_OperatorInput] = (),
) -> tuple[_BlockerRecord, ...]:
    """Declared core holes in the model declaration and the executed graph.

    One layer contributes one blocker: an executed marker merges into the
    declaration record for the same architecture instead of double-reporting.
    """
    found: dict[tuple[int, str], _BlockerRecord] = {}
    model = _model_of(case_like)
    for index, attention, architecture in _iter_plans(model):
        if attention not in UNMODELED_ATTENTION_KINDS:
            continue
        key = (index, architecture)
        if key in found:
            continue
        found[key] = _blocker_record(index, architecture, attention)
    for op in ops or ():
        if not op_blocks_timing(op):
            continue
        if isinstance(op, OpSpec):
            index = op.layer
            previous = [record for record in found.values() if record["layer_index"] == index]
            fallback = previous[0] if len(previous) == 1 else None
            architecture = op.execution.runtime.unmodeled_component.value_or(
                fallback["architecture"] if fallback is not None else "unmodeled"
            )
            attention = op.execution.attention.attention.text_or(
                fallback["attention"] if fallback is not None else "unmodeled"
            )
            recipe, op_id = op.recipe, op.op_id
        else:
            fields = _report_fields(op)
            index = _layer_index(op.get("layer", fields.get("layer")))
            architecture = str(fields.get("unmodeled_component") or fields.get("architecture") or "unmodeled")
            attention = str(fields.get("attention_kind") or "unmodeled")
            recipe = str(op.get("recipe", ""))
            raw_op_id = op.get("op_id")
            op_id = str(raw_op_id) if raw_op_id is not None else ""
        key = (index, architecture)
        if key not in found and index < 0:
            same_core = next((item for item in found if item[1] == architecture), None)
            if same_core is not None:
                key = same_core
        record = found.get(key)
        if record is None:
            record = found[key] = _blocker_record(index, architecture, attention)
        record["recipes"] = tuple(sorted(set(record["recipes"]) | {recipe}))
        if op_id:
            record["op_ids"] = tuple(sorted(set(record["op_ids"]) | {op_id}))
    return tuple(found[key] for key in sorted(found))


def _hint_for(blocker: _BlockerRecord) -> JsonObject:
    recipes: list[JsonValue] = list(blocker["recipes"])
    op_ids: list[JsonValue] = list(blocker["op_ids"])
    hint = vocabulary.build_unmodeled_onboarding_hint(
        observed_kernel_name=f"{blocker['architecture']}_attention",
        observed_op_type=blocker["attention"],
        observed_abi_summary={
            "layer_index": blocker["layer_index"],
            "architecture": blocker["architecture"],
            "attention_kind": blocker["attention"],
            "unmodeled_recipes": recipes,
            "op_ids": op_ids,
            "charging_policy": "no_timing_fabricated_for_unmodeled_core",
        },
    )
    return normalize_json_object(hint)


def structure_hints(
    ops: Iterable[_OperatorInput] = (),
    case_like: _CaseDeclaration | None = None,
) -> tuple[dict[str, PlainJsonValue], ...]:
    """Deterministic hints for a partial structure payload (never raises)."""
    return tuple(plain_json_object(_hint_for(blocker)) for blocker in collect_blockers(case_like, ops))


def _runtime_dual_batch_overlap(case_like: _CaseDeclaration | None) -> bool:
    runtime = case_like.get("runtime") if isinstance(case_like, Mapping) else None
    return isinstance(runtime, Mapping) and bool(runtime.get("dual_batch_overlap", False))


def assert_timing_supported(
    case_like: _CaseDeclaration | None = None,
    ops: Iterable[_OperatorInput] = (),
    *,
    entry: str,
) -> None:
    """Refuse to price a graph whose attention core or DBO mode has no physical model."""
    if _runtime_dual_batch_overlap(case_like):
        raise UnmodeledCapabilityError(
            capability="dbo",
            entry=entry,
            code="unmodeled_in_op_dbo_pending_stage3",
            message=(
                f"{entry} refused to fabricate timing for dual_batch_overlap=True: "
                "whole-graph DBO splitting has been removed and in-operator "
                "DBO is scheduled for operators/grouped_moe & operators/mc2."
            ),
            affected_results=_affected_results(entry),
            minimal_replay_input={"dual_batch_overlap": True},
        )
    blockers = collect_blockers(case_like, ops)
    if not blockers:
        return
    hints = tuple(_hint_for(blocker) for blocker in blockers)
    first = blockers[0]
    detail = (f"layer {first['layer_index']} architecture "
              f"{first['architecture']!r} declares attention "
              f"{first['attention']!r}")
    if first["recipes"]:
        detail += f" and executes {', '.join(first['recipes'])}"
    message = (
        f"{entry} refused to fabricate timing: {detail}. Action: "
        f"{_AGENT_DIRECTIVE} (onboarding schema {ONBOARDING_SCHEMA}).")
    raise UnmodeledCapabilityError(
        capability="attention",
        entry=entry,
        code=f"unmodeled_attention_core:{first['architecture']}",
        message=message,
        blockers=({
            "layer_index": blocker["layer_index"],
            "architecture": blocker["architecture"],
            "attention": blocker["attention"],
            "recipes": project_json(blocker["recipes"]),
            "op_ids": project_json(blocker["op_ids"]),
        } for blocker in blockers),
        hints=hints,
        affected_results=_affected_results(entry),
        minimal_replay_input={"attention": first["attention"],
                              "architecture": first["architecture"],
                              "layer_index": first["layer_index"]},
    )


def _affected_results(entry: str) -> tuple[str, ...]:
    if entry in {"predict", "execution_prepare"}:
        return ("latency", "throughput", "metrics")
    if entry in {"operator_costs", "graph_costs"}:
        return ("latency", "operator_timeline")
    if entry == "analyze_network_efficiency":
        return ("mbu", "mfu", "efficiency", "roofline")
    if entry == "solve_sla_sizing":
        return ("sla_concurrency", "throughput")
    if entry in {"sweep_topologies", "sweep_engine"}:
        return ("topology_ranking", "throughput", "latency")
    return ("latency",)


def assert_report_supported(report: WireValue | None, *, entry: str) -> None:
    """Inspect a precomputed operator/timeline report before reusing it."""
    if not isinstance(report, Mapping):
        return
    ops = []
    for key in ("operators", "timeline"):
        rows = report.get(key)
        if not isinstance(rows, (list, tuple)):
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            nested = row.get("operator")
            if isinstance(nested, Mapping):
                ops.append(nested)
            elif "recipe" in row or "family" in row:
                # A flat execution-timeline row carries the executed recipe
                # directly; it is the same occurrence contract as a nested row.
                ops.append(row)
    assert_timing_supported(None, tuple(ops), entry=entry)


__all__ = [
    "HINT_KEYS", "ONBOARDING_SCHEMA", "TIMING_ENTRIES",
    "UNMODELED_ATTENTION_KINDS", "UNMODELED_ATTENTION_RECIPES",
    "assert_report_supported", "assert_timing_supported", "collect_blockers",
    "op_blocks_timing", "structure_hints",
]
