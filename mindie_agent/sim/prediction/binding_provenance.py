# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Case-level declaration provenance and declarative software binding metadata.

[Role] Hold pure binding-origin provenance tracking and declarative selector
  policy parsing consumed by the backend without importing frontend builders.
[Invariants] Zero imports from ``sim/frontend/`` or ``sim/compose/``; strictly
  validates declared policy domains and binding options.
[Timeouts & Locks] Pure in-memory validation; no locks or I/O.
[Side-Effect Policy] Returns immutable selections and fresh provenance dicts.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias, TypeGuard, TypeVar

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import JsonNull, JsonValue, NullToken
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonObject, project_json

if TYPE_CHECKING:
    from typing import NotRequired, TypedDict

    from mindie_agent.sim.schema.runtime_contracts import Software

    class _PlanRecord(TypedDict):
        kind: str
        implementation: str
        module: NotRequired[str]
        options: JsonObject
        recipes: list[str]

_CaseValue: TypeAlias = (
    None | JsonNull | bool | int | float | str | Sequence["_CaseValue"] | Mapping[str, "_CaseValue"]
)
_CaseRecord: TypeAlias = dict[str, _CaseValue]

AUTOMATIC_LOWERINGS_KEY = "automatic_lowerings"
RECIPE_BINDING_ORIGINS_KEY = "recipe_binding_origins"
ALLOWED_BINDING_ORIGINS = frozenset({"caller", "stack_profile", "body_default"})
_ORIGIN_PRECEDENCE = {"body_default": 0, "stack_profile": 1, "caller": 2}

_Field = TypeVar("_Field")
_BindingValue = TypeVar("_BindingValue")


def _clone_declarations(
    entries: Mapping[str, _Field] | Iterable[tuple[str, _Field]] | None,
) -> dict[str, _Field]:
    return dict(entries or ())


def _declaration_items(value: _CaseValue) -> Sequence[_CaseValue]:
    if value is None or value is JsonNull.NULL or not value:
        return ()
    if isinstance(value, (Sequence, Mapping)):
        return tuple(value) if isinstance(value, Mapping) else value
    raise TypeError(f"expected iterable declaration, got {type(value).__name__}")


def _declaration_record(value: _CaseValue, label: str) -> _CaseRecord:
    if value is None or value is JsonNull.NULL or not value:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    record: _CaseRecord = {}
    for pair in _declaration_items(value):
        key, entry = _declaration_items(pair)
        if not isinstance(key, str):
            raise ModelingError(f"{label}:{key!r}")
        record[key] = entry
    return record


def record_binding_origin(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    section: str,
    name: str,
    origin: str,
) -> _CaseRecord:
    """Record whether a kernel binding came from ``caller``, ``stack_profile`` or ``body_default``."""
    if origin not in ALLOWED_BINDING_ORIGINS:
        raise ModelingError(f"recipe_binding_origin_invalid:{origin}")
    values = _clone_declarations(metadata)
    table = _declaration_record(values.get(RECIPE_BINDING_ORIGINS_KEY), "recipe_binding_origin_key_invalid")
    key = f"{section}.{name}"
    existing = table.get(key)
    existing_rank = _ORIGIN_PRECEDENCE[existing] if isinstance(existing, str) and existing in _ORIGIN_PRECEDENCE else 0
    if _ORIGIN_PRECEDENCE[origin] >= existing_rank:
        table[key] = origin
    values[RECIPE_BINDING_ORIGINS_KEY] = table
    return values


def with_automatic_lowering(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    selector: str,
) -> _CaseRecord:
    """Declare that a structural default, not the caller, installed ``selector``."""
    values = _clone_declarations(metadata)
    names = [str(name) for name in _declaration_items(values.get(AUTOMATIC_LOWERINGS_KEY))]
    if selector not in names:
        names.append(selector)
    values[AUTOMATIC_LOWERINGS_KEY] = tuple(names)
    return values


def is_automatic_lowering(
    metadata: Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]] | None,
    selector: str,
) -> bool:
    """Accept either a runtime metadata mapping or its parsed pair sequence."""
    values = _clone_declarations(metadata)
    return selector in tuple(_declaration_items(values.get(AUTOMATIC_LOWERINGS_KEY)))


def selected_note(family: str, binding: str, native_kind: str, reason: str) -> dict[str, str]:
    """One resolved native selection, as exported by every entry point."""
    return {
        "family": str(family), "binding": str(binding),
        "native_kind": str(native_kind), "reason": str(reason),
    }


def binding_note(family: str, reason: str) -> dict[str, str]:
    """One family that retained analytical execution, with its exact cause."""
    return {"family": str(family), "fallback": "analytical", "reason": str(reason)}


def operator_selection_summary(
    *, arch_family: str, phase: str, notes: Iterable[Mapping[str, _CaseValue]] | None,
) -> _CaseRecord:
    """Deterministic projection of resolved selections and analytical degradations."""
    selected, degraded = [], []
    for note in notes or ():
        if "fallback" in note:
            degraded.append(dict(note))
        elif "binding" in note:
            selected.append(dict(note))
    return {
        "arch_family": str(arch_family),
        "phase": str(phase),
        "selected_native": selected,
        "analytical_degradations": degraded,
        "selection_warnings": [
            f"{note['family']}->{note['fallback']}:{note['reason']}" for note in degraded
        ],
    }


def binding_origin(runtime: Software | None, section: str, name: str) -> str | None:
    """Return ``caller | stack_profile | body_default`` for an installed kernel binding."""
    if runtime is None:
        return None
    section_map = runtime.kernels.get(section)
    if not isinstance(section_map, (dict, list, str)) or name not in section_map:
        return None
    overrides = runtime.execution_overrides
    declared = overrides.binding_origin_for(section, name)
    if declared.present:
        return declared.value
    if section == "lowerings" and name in overrides.automatic_lowerings:
        return "body_default"
    return "caller"


@dataclass(frozen=True, slots=True)
class _BindingDeclaration:
    operators: tuple[str, ...] = ()
    blocks: tuple[str, ...] = ()
    options: tuple[str, ...] = ()


_OptionValue: TypeAlias = "NullToken | bool | int | float | str | tuple[_OptionValue, ...] | _OptionObject"


@dataclass(frozen=True, slots=True)
class _OptionField:
    name: str
    value: _OptionValue


@dataclass(frozen=True, slots=True)
class _OptionObject:
    fields: tuple[_OptionField, ...]


def _freeze_option(value: JsonValue) -> _OptionValue:
    if isinstance(value, dict):
        return _OptionObject(tuple(_OptionField(name, _freeze_option(item)) for name, item in value.items()))
    if isinstance(value, list):
        return tuple(map(_freeze_option, value))
    return value


def _option_value(value: _OptionValue) -> JsonValue:
    if isinstance(value, _OptionObject):
        return {field.name: _option_value(field.value) for field in value.fields}
    if isinstance(value, tuple):
        return list(map(_option_value, value))
    return value


@dataclass(frozen=True, slots=True)
class Selection:
    """Declarative operator/block binding selection without frontend module ownership."""

    name: str
    option_fields: tuple[_OptionField, ...] = ()
    recipes: tuple[str, ...] = ()
    frontend_name: str = ""

    @property
    def options(self) -> dict[str, JsonValue]:
        return {option.name: _option_value(option.value) for option in self.option_fields}

    def matches_logical(self, node: LogicalOpNode) -> bool:
        if not self.recipes:
            return True
        if node.semantic_kind in self.recipes:
            return True
        sem_fam = node.execution.lowering.semantic_family
        return sem_fam.present and sem_fam.value.value in self.recipes


_SOFTWARE_BINDINGS = MappingProxyType({
    "cann_bf16_lightning_indexer_v2_complete": _BindingDeclaration(blocks=("lightning_indexer",)),
    "cann_quant_lightning_indexer_v2_complete": _BindingDeclaration(blocks=("quant_lightning_indexer",)),
    "ascend_group_list_prefix": _BindingDeclaration(blocks=("group_list_prefix",)),
    "ascend_cann_keypool_caller": _BindingDeclaration(
        blocks=("pool_key_indexer",), options=("score_mode", "tail_capacity", "block_table_columns"),
    ),
    "ascend_sparse_mla_metadata": _BindingDeclaration(
        blocks=("sparse_mla_metadata",), options=("layer_groups", "schedule"),
    ),
    "ascend_moe_init_routing_v3_mxfp8": _BindingDeclaration(blocks=("moe_init_routing",)),
    "triton_noncontiguous_conv_state_copy": _BindingDeclaration(
        blocks=("conv_state_copy",),
        options=("state_slots", "cache_index_dtype", "query_start_dtype", "joint_program_service"),
    ),
    "ascend_grouped_int32_dequant_swiglu": _BindingDeclaration(
        blocks=("grouped_int8_caller",), options=("dequant_program", "input_capacity_rows"),
    ),
    "ascend_mc2_unfused_w8a8": _BindingDeclaration(blocks=("grouped_int8_caller",), options=("global_bs",)),
    "ascend_prepared_mx32_matrix": _BindingDeclaration(
        blocks=("mx_matrix",), options=("projection_recipes", "scale_storage"),
    ),
    "v41_partial_rotary": _BindingDeclaration(blocks=("v41_rotary",)),
    "ascend_causal_conv1d_update": _BindingDeclaration(blocks=("causal_conv_update",)),
    "ascend_paged_mla_decode_arch35": _BindingDeclaration(
        blocks=("paged_mla_attention",), options=("kv_splits", "dispatch", "native_query_capacity"),
    ),
    "ascend_paged_mla_decode_arch22": _BindingDeclaration(
        blocks=("paged_mla_attention",), options=("kv_splits", "dispatch", "native_query_capacity"),
    ),
    "ascend_mqsmla_attention": _BindingDeclaration(
        blocks=("mqsmla_attention",), options=("metadata_support_fd", "addressing", "return_softmax_lse"),
    ),
    "ascend_native_norm": _BindingDeclaration(
        operators=("rmsnorm", "add_rmsnorm", "layernorm"), options=("has_bias", "external_gamma_shift"),
    ),
    "ascend_sparse_offload": _BindingDeclaration(
        operators=("attention", "mla"), options=("tier", "bandwidth_gbps"),
    ),
    "ascend_mla_prolog": _BindingDeclaration(
        blocks=("mla_prolog",), options=("version", "nz_weights"),
    ),
    "ascend_mla_resource_fusion": _BindingDeclaration(blocks=("mla_resource_fusion",)),
})

_GEOMETRY = frozenset({
    "valid_tokens", "padded_tokens", "sequences", "min_query_tokens", "max_query_tokens",
    "max_context_tokens", "min_context_tokens",
})
_STATIC_SELECTORS = frozenset({"mla_prolog", "mx_matrix"})
_CATEGORIES = MappingProxyType({
    "phases": frozenset({"prefill", "decode"}),
    "replay_scopes": frozenset({"none", "full", "piecewise"}),
    "model_scopes": frozenset({"target", "draft"}),
})


def is_policy(raw: JsonValue | None) -> TypeGuard[JsonObject]:
    return isinstance(raw, dict) and "cases" in raw


def _entries(value: JsonValue | tuple[JsonValue, ...]) -> Iterable[JsonValue]:
    if isinstance(value, (dict, str, list, tuple)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _mapping(value: JsonValue) -> JsonObject:
    if isinstance(value, dict):
        return value
    raise AttributeError(f"'{type(value).__name__}' object has no attribute 'items'")


def _valid_bounds(value: JsonObject) -> TypeGuard[Mapping[str, int]]:
    return all(type(bound) is int and bound >= 0 for bound in value.values())


def _validate_domain(domain: JsonValue, selector: str) -> None:
    if not domain or set(_entries(domain)) - (_GEOMETRY | _CATEGORIES.keys()):
        raise ModelingError(f"implementation_domain_unknown_or_empty:{selector}")
    for key, value in _mapping(domain).items():
        if key in _CATEGORIES:
            allowed = _CATEGORIES[key]
            if (
                not isinstance(value, (tuple, list)) or not value
                or set(value) - allowed or len(set(value)) != len(value)
            ):
                raise ModelingError(f"implementation_domain_invalid:{selector}:{key}")
        elif (
            not isinstance(value, dict) or not value or set(value) - {"min", "max"}
            or not _valid_bounds(value)
            or ("min" in value and "max" in value and value["min"] > value["max"])
        ):
            raise ModelingError(f"implementation_domain_invalid:{selector}:{key}")


def alternatives(raw: JsonValue, selector: str) -> Iterator[JsonValue]:
    """Enumerate all declared recipe providers without executing their planners."""
    if not is_policy(raw):
        yield raw
        return
    if selector in _STATIC_SELECTORS and not all(
        isinstance(case, dict) and set(_entries(case.get("domain") or ())) == {"model_scopes"}
        for case in _entries(raw.get("cases") or ())
    ):
        raise ModelingError(f"implementation_policy_requires_static_model_preparation:{selector}")
    if set(raw) - {"cases", "otherwise"} or not raw["cases"]:
        raise ModelingError(f"implementation_policy_requires_cases:{selector}")
    for case in _entries(raw["cases"]):
        if set(_entries(case)) != {"domain", "binding"}:
            raise ModelingError(f"implementation_case_requires_domain_and_binding:{selector}")
        if not isinstance(case, dict):
            raise TypeError(f"{type(case).__name__} indices must be integers or slices, not str")
        _validate_domain(case["domain"], selector)
        if is_policy(case["binding"]) or case["binding"] == "error":
            raise ModelingError(f"implementation_case_requires_leaf_binding:{selector}")
        yield case["binding"]
    if "otherwise" in raw:
        otherwise = raw["otherwise"]
        if is_policy(otherwise):
            raise ModelingError(f"implementation_case_requires_leaf_binding:{selector}")
        if otherwise != "error":
            yield otherwise


def select(bindings: Mapping[str, _BindingValue] | JsonValue, selector: str) -> Selection | None:
    """Resolve one software declaration, independent of shape and measurements."""
    if not isinstance(bindings, Mapping):
        raise AttributeError(f"'{type(bindings).__name__}' object has no attribute 'get'")
    declared = bindings.get(selector)
    if declared is None:
        return None
    raw = project_json(declared)
    if is_policy(raw):
        tuple(alternatives(raw, selector))
        raise ModelingError(f"implementation_policy_requires_batch_geometry:{selector}")
    name: JsonValue
    options: JsonValue
    recipes: JsonValue
    if isinstance(raw, str):
        name, options, recipes = raw, {}, []
    elif isinstance(raw, dict):
        if any(key not in {"implementation", "options", "recipes"} for key in raw):
            raise ModelingError(f"implementation_binding_fields_unknown:{selector}")
        name, options, recipes = "", {}, []
        if "implementation" in raw:
            name = raw["implementation"]
        if "options" in raw:
            options = raw["options"]
        if "recipes" in raw:
            recipes = raw["recipes"]
    else:
        raise ModelingError(f"operator_record_expected:{selector}")
    if not isinstance(name, str):
        raise ModelingError("operator_text_expected:implementation")
    if not isinstance(options, dict):
        raise ModelingError("operator_record_expected:options")
    options = options.copy()
    registered = _SOFTWARE_BINDINGS.get(name)
    if registered is None:
        raise ModelingError(f"implementation_not_registered:{selector}:{name}")
    if selector not in (*registered.operators, *registered.blocks):
        raise ModelingError(f"implementation_selector_mismatch:{selector}:{name}")
    unknown_options = options.keys() - registered.options
    if unknown_options:
        raise ModelingError(
            f"implementation_options_unknown:{selector}:" + ",".join(sorted(unknown_options)),
        )
    if isinstance(recipes, str):
        raise ModelingError(f"implementation_recipes_require_sequence:{selector}")
    if not isinstance(recipes, list) or not all(isinstance(recipe, str) for recipe in recipes):
        raise ModelingError("operator_text_expected:recipes")
    selected_recipes = tuple(recipe for recipe in recipes if isinstance(recipe, str))
    if selector in registered.blocks and selected_recipes:
        raise ModelingError(f"block_implementation_has_no_recipe_selector:{selector}")
    return Selection(
        name,
        tuple(_OptionField(key, _freeze_option(value)) for key, value in options.items()),
        selected_recipes,
    )


def require_selection(bindings: Mapping[str, _BindingValue] | JsonValue, selector: str) -> Selection:
    selected = select(bindings, selector)
    if selected is None:
        raise ModelingError(f"implementation_binding_required:{selector}")
    return selected


def plan_record(selected: Selection | None) -> _PlanRecord:
    """Describe the selected software plan without executing its planner."""
    if selected is None:
        return {
            "kind": "analytical_semantic_work", "implementation": "analytical",
            "options": {}, "recipes": [],
        }
    return {
        "kind": "declared_software_plan",
        "implementation": selected.name,
        "module": selected.frontend_name,
        "options": dict(selected.options),
        "recipes": list(selected.recipes),
    }


def declared_selectors(implementation: str) -> tuple[str, ...]:
    declaration = _SOFTWARE_BINDINGS.get(implementation)
    return (*declaration.blocks, *declaration.operators) if declaration else ()


def binding_option_keys(implementation: str) -> frozenset[str]:
    declaration = _SOFTWARE_BINDINGS.get(implementation)
    return frozenset(declaration.options) if declaration is not None else frozenset()
