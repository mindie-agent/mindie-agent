# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve caller software declarations before typed physical lowering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, TypeAlias, TypeGuard, TypeVar

from mindie_agent.sim.ir.op_domain_contracts import NativeSelection
from mindie_agent.sim.ir.total_values import JsonValue, NullToken, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import NotRequired, Protocol, TypedDict

    from mindie_agent.sim.ir.total_values import JsonObject
    from mindie_agent.sim.schema.operators import OpSpec


    class _LowerOp(Protocol):
        def __call__(
            self, op: OpSpec, /, **options: JsonValue,
        ) -> OpSpec | tuple[OpSpec, ...] | list[OpSpec]: ...


    class _PlanRecord(TypedDict):
        kind: str
        implementation: str
        module: NotRequired[str]
        options: JsonObject
        recipes: list[str]


@dataclass(frozen=True, slots=True)
class _BindingDeclaration:
    frontend: str
    operators: tuple[str, ...] = ()
    blocks: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    after_activation_quantization: bool = False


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
    name: str
    _module: ModuleType | None
    option_fields: tuple[_OptionField, ...]
    recipes: tuple[str, ...] = ()

    @property
    def options(self) -> dict[str, JsonValue]:
        return {option.name: _option_value(option.value) for option in self.option_fields}

    @property
    def has_frontend(self) -> bool:
        return self._module is not None

    @property
    def module(self) -> ModuleType:
        if self._module is None:
            raise ModelingError(f"implementation_frontend_missing:{self.name}")
        return self._module

    @property
    def frontend_name(self) -> str:
        return self._module.__name__ if self._module is not None else ""

    def matches(self, op: OpSpec) -> bool:
        return not self.recipes or op.recipe in self.recipes


_SOFTWARE_BINDINGS = MappingProxyType({
    'cann_bf16_lightning_indexer_v2_complete': _BindingDeclaration(
        'sparse_builders', blocks=("lightning_indexer",)),
    'cann_quant_lightning_indexer_v2_complete': _BindingDeclaration(
        'quant_indexer_builders', blocks=("quant_lightning_indexer",)),
    'ascend_group_list_prefix': _BindingDeclaration(
        'group_list_builders', blocks=("group_list_prefix",)),
    'ascend_cann_keypool_caller': _BindingDeclaration(
        'native_index_pool_builders', blocks=("pool_key_indexer",),
        options=("score_mode", "tail_capacity", "block_table_columns")),
    'ascend_sparse_mla_metadata': _BindingDeclaration(
        'sparse_mla_builders', blocks=("sparse_mla_metadata",),
        options=("layer_groups", "schedule")),
    'ascend_moe_init_routing_v3_mxfp8': _BindingDeclaration(
        'moe_init_builders', blocks=("moe_init_routing",)),
    'triton_noncontiguous_conv_state_copy': _BindingDeclaration(
        '', blocks=("conv_state_copy",),
        options=("state_slots", "cache_index_dtype", "query_start_dtype", "joint_program_service")),
    'ascend_grouped_int32_dequant_swiglu': _BindingDeclaration(
        'grouped_int32_builders', blocks=("grouped_int8_caller",),
        options=("dequant_program", "input_capacity_rows")),
    'ascend_mc2_unfused_w8a8': _BindingDeclaration(
        'mc2_unfused_builders', blocks=("grouped_int8_caller",),
        options=("global_bs",)),
    'ascend_prepared_mx32_matrix': _BindingDeclaration(
        'mx_matrix_builders', blocks=("mx_matrix",),
        options=("projection_recipes", "scale_storage")),
    'v41_partial_rotary': _BindingDeclaration(
        'rotary_builders', blocks=("v41_rotary",)),
    'ascend_causal_conv1d_update': _BindingDeclaration(
        '', blocks=("causal_conv_update",)),
    'ascend_paged_mla_decode_arch35': _BindingDeclaration(
        'paged_mla_builders', blocks=("paged_mla_attention",),
        options=("kv_splits", "dispatch", "native_query_capacity")),
    'ascend_paged_mla_decode_arch22': _BindingDeclaration(
        'paged_mla_membase_builders', blocks=("paged_mla_attention",),
        options=("dispatch", "retained_kv_rows", "native_query_capacity")),
    'ascend_mla_head_padding': _BindingDeclaration(
        'mla_head_builders', blocks=("mla_head_padding",)),
    'mixed_quant_sparse_flash_mla': _BindingDeclaration(
        'mqsmla_builders', blocks=("mqsmla_attention",),
        options=("metadata_support_fd", "addressing", "return_softmax_lse")),
    'ascend_cann_compressor': _BindingDeclaration(
        'mla_compression_builders', blocks=("compressor",)),
    'ascend_draft_context_prolog_v3': _BindingDeclaration(
        'draft_builders', blocks=("draft_context",)),
    'ascend_kda_mixed_projection': _BindingDeclaration(
        'kda_projection_builders', blocks=("kda_input_projection",)),
    'ascend_recurrent_kda_arch22': _BindingDeclaration(
        '', blocks=("kda",),
        options=("safe_gate", "use_beta_sigmoid", "output_writeback", "gate_dtype", "beta_dtype",
                 "has_a_log", "has_dt_bias", "allow_neg_eigval", "state_selection")),
    'ascend_recurrent_kda_arch35': _BindingDeclaration(
        '', blocks=("kda",),
        options=("safe_gate", "use_beta_sigmoid", "output_writeback", "gate_dtype", "beta_dtype",
                 "has_a_log", "has_dt_bias", "allow_neg_eigval", "state_selection")),
    'ascend_fla_kda_recurrent': _BindingDeclaration(
        '', blocks=("kda",),
        options=("safe_gate", "use_beta_sigmoid", "output_writeback", "gate_dtype", "beta_dtype",
                 "has_a_log", "has_dt_bias", "allow_neg_eigval", "state_selection")),
    'ascend_gdn_decode': _BindingDeclaration(
        '', blocks=("gdn_decode",),
        options=("gating_beta_store", "gating_programs", "recurrent_implementation", "cache_index_row_stride")),
    'ascend_sparse_flash_attention_arch22': _BindingDeclaration(
        'indexed_mla_builders', blocks=("indexed_attention",),
        options=("scratch_policy",)),
    'sharedkv_scfa': _BindingDeclaration(
        'sharedkv_builders', blocks=("sharedkv_attention",),
        options=("scratch_policy", "owner_schedule", "selected_rows", "sinks_dtype",
                 "metadata_s2_split", "return_softmax_lse")),
    'mxfp8_single_group_eager': _BindingDeclaration(
        'matrix_wrapper_builders', blocks=("matrix_wrapper",),
        options=("projection_recipes",)),
    'ascend_shared_gate_up_int32': _BindingDeclaration(
        'shared_expert_builders', blocks=("shared_expert",)),
    'ascend_native_norm': _BindingDeclaration(
        'native_norm_builders',
        operators=("add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"),
        options=("has_bias", "external_gamma_shift")),
    'ascend_attn_res_prefix': _BindingDeclaration(
        '', blocks=("attention_residual",),
        options=("optimize_prefill",)),
    'declared_native_fusion': _BindingDeclaration(
        'mla_resource_fusion', blocks=("native_fusion",),
        options=("roles", "traffic_profile", "program_profiles", "program_options")),
    'ascend_kda_in_kernel_gates': _BindingDeclaration(
        '', blocks=("kda",)),
    'ascend_kda_chunk_state': _BindingDeclaration(
        '', blocks=("kda",)),
    'ascend_kda_chunk_prepare_state': _BindingDeclaration(
        '', blocks=("kda",)),
    'ascend_mla_prolog_v3': _BindingDeclaration(
        'mla_prolog_builders', blocks=("mla_prolog",),
        options=("cache_layout", "cache_group_size")),
    'gdn_prefill_arch35': _BindingDeclaration(
        '', blocks=("gdn_prefill",)),
    'ascendc_grouped_nd_bf16': _BindingDeclaration(
        '', operators=("grouped_gemm",)),
    'ascend_w4a8_msd_grouped_down': _BindingDeclaration(
        '', operators=("grouped_gemm",),
        after_activation_quantization=True),
    'mindie_sd_custom_ops': _BindingDeclaration(
        '',
        operators=(
            "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa", "adalayernorm",
            "norm_rope_concat", "laurel", "quant_four_over_six_a5", "eagle_ffn",
            "mindie_sd_rainfusion", "mindie_sd_ada_bsa", "mindie_sd_eagle_bsa",
            "mindie_sd_eagle_qbsa", "mindie_sd_adalayernorm", "mindie_sd_norm_rope_concat",
            "mindie_sd_laurel", "mindie_sd_quant_four_over_six_a5", "mindie_sd_eagle_ffn",
            "indexed_attention", "gqa_attention", "rmsnorm", "add_rmsnorm",
            "elementwise", "quantize", "gemm", "ffn",
        ),
        options=("op_name", "soc_family", "sparsity_ratio", "low_rank", "block_size", "kv_dtype")),
    'mindie_sd_rainfusion': _BindingDeclaration(
        '',
        operators=("rainfusion", "mindie_sd_rainfusion", "indexed_attention", "gqa_attention"),
        options=("op_name", "soc_family", "sparsity_ratio", "block_size")),
    'mindie_sd_ada_bsa': _BindingDeclaration(
        '',
        operators=("ada_bsa", "mindie_sd_ada_bsa", "indexed_attention", "gqa_attention"),
        options=("op_name", "soc_family", "sparsity_ratio", "block_size")),
    'mindie_sd_eagle_bsa': _BindingDeclaration(
        '',
        operators=("eagle_bsa", "mindie_sd_eagle_bsa", "indexed_attention", "gqa_attention"),
        options=("op_name", "soc_family", "sparsity_ratio", "block_size")),
    'mindie_sd_eagle_qbsa': _BindingDeclaration(
        '',
        operators=("eagle_qbsa", "mindie_sd_eagle_qbsa", "indexed_attention", "gqa_attention"),
        options=("op_name", "soc_family", "sparsity_ratio", "block_size", "kv_dtype")),
    'mindie_sd_adalayernorm': _BindingDeclaration(
        '',
        operators=("adalayernorm", "mindie_sd_adalayernorm", "rmsnorm", "add_rmsnorm"),
        options=("op_name", "soc_family")),
    'mindie_sd_norm_rope_concat': _BindingDeclaration(
        '',
        operators=("norm_rope_concat", "mindie_sd_norm_rope_concat", "rmsnorm", "elementwise"),
        options=("op_name", "soc_family")),
    'mindie_sd_laurel': _BindingDeclaration(
        '',
        operators=("laurel", "mindie_sd_laurel", "gemm", "elementwise"),
        options=("op_name", "soc_family", "low_rank")),
    'mindie_sd_quant_four_over_six_a5': _BindingDeclaration(
        '',
        operators=("quant_four_over_six_a5", "mindie_sd_quant_four_over_six_a5", "quantize", "elementwise"),
        options=("op_name", "soc_family")),
    'mindie_sd_eagle_ffn': _BindingDeclaration(
        '',
        operators=("eagle_ffn", "mindie_sd_eagle_ffn", "gemm", "ffn"),
        options=("op_name", "soc_family")),
    'ascend_sparse_kv_offload': _BindingDeclaration(
        'sparse_offload_builders',
        blocks=("sparse_kv_offload",),
        operators=(
            "memfabric_sparse_copy_d2h", "memfabric_sparse_copy_h2d",
            "memfabric_kv_exchange", "memfabric_entry_gather",
            "fused_lightning_indexer_manage", "copy_sfa_attention",
            "fused_sparse_attention_overlap",
        ),
        options=(
            "dram_size_per_dp_gb", "topk_buffer_size", "miss_rate",
            "use_fused_copy_sfa", "use_fused_overlap", "keep_device_kv_cache",
            "store_index_k_on_host", "layerwise_kv_offload", "num_shared_layers",
            "soc_family", "page_size",
        )),
    'cann_mixed_quant_sparse_flash_mla': _BindingDeclaration(
        'mqsmla_builders', blocks=("mqsmla_attention",),
        options=("metadata_support_fd", "addressing", "return_softmax_lse")),
})

_GEOMETRY = frozenset({"valid_tokens", "padded_tokens", "sequences", "min_query_tokens", "max_query_tokens",
             "max_context_tokens", "min_context_tokens"})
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
            if (not isinstance(value, (tuple, list)) or not value
                    or set(value) - allowed or len(set(value)) != len(value)):
                raise ModelingError(f"implementation_domain_invalid:{selector}:{key}")
        elif (not isinstance(value, dict) or not value or set(value) - {"min", "max"}
              or not _valid_bounds(value)
              or value.get("min", 0) > value.get("max", float("inf"))):
            raise ModelingError(f"implementation_domain_invalid:{selector}:{key}")


def alternatives(raw: JsonValue, selector: str) -> Iterator[JsonValue]:
    """Enumerate all declared recipe providers without executing their planners."""
    if not is_policy(raw):
        yield raw
        return
    if selector in _STATIC_SELECTORS and not all(
            isinstance(case, dict) and set(_entries(case.get("domain") or ())) == {"model_scopes"}
            for case in _entries(raw.get("cases") or ())):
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
    otherwise = raw.get("otherwise", "error")
    if is_policy(otherwise):
        raise ModelingError(f"implementation_case_requires_leaf_binding:{selector}")
    if otherwise != "error":
        yield otherwise


def _frontend(name: str) -> ModuleType | None:
    match name:
        case "shared_expert_builders":
            from . import shared_expert_builders

            return shared_expert_builders
        case "matrix_wrapper_builders":
            from . import matrix_wrapper_builders

            return matrix_wrapper_builders
        case "mc2_unfused_builders":
            from . import mc2_unfused_builders

            return mc2_unfused_builders
        case "grouped_int32_builders":
            from . import grouped_int32_builders

            return grouped_int32_builders
        case "moe_init_builders":
            from . import moe_init_builders

            return moe_init_builders
        case "group_list_builders":
            from . import group_list_builders

            return group_list_builders
        case "draft_builders":
            from . import draft_builders

            return draft_builders
        case "indexed_mla_builders":
            from . import indexed_mla_builders

            return indexed_mla_builders
        case "kda_projection_builders":
            from . import kda_projection_builders

            return kda_projection_builders
        case "mla_compression_builders":
            from . import mla_compression_builders

            return mla_compression_builders
        case "mla_head_builders":
            from . import mla_head_builders

            return mla_head_builders
        case "mla_prolog_builders":
            from . import mla_prolog_builders

            return mla_prolog_builders
        case "mla_resource_fusion":
            from . import mla_resource_fusion

            return mla_resource_fusion
        case "mqsmla_builders":
            from . import mqsmla_builders

            return mqsmla_builders
        case "mx_matrix_builders":
            from . import mx_matrix_builders

            return mx_matrix_builders
        case "native_index_pool_builders":
            from . import native_index_pool_builders

            return native_index_pool_builders
        case "paged_mla_builders":
            from . import paged_mla_builders

            return paged_mla_builders
        case "paged_mla_membase_builders":
            from . import paged_mla_membase_builders

            return paged_mla_membase_builders
        case "quant_indexer_builders":
            from . import quant_indexer_builders

            return quant_indexer_builders
        case "rotary_builders":
            from . import rotary_builders

            return rotary_builders
        case "sharedkv_builders":
            from . import sharedkv_builders

            return sharedkv_builders
        case "sparse_builders":
            from . import sparse_builders

            return sparse_builders
        case "sparse_mla_builders":
            from . import sparse_mla_builders

            return sparse_mla_builders
        case "native_norm_builders":
            from . import native_norm_builders

            return native_norm_builders
        case "sparse_offload_builders":
            from . import sparse_offload_builders

            return sparse_offload_builders
        case "":
            return None
    raise ModelingError(f"implementation_frontend_not_registered:{name}")


_BindingValue = TypeVar("_BindingValue")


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
        name = raw.get("implementation", "")
        options = raw.get("options", {})
        recipes = raw.get("recipes", [])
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
    if name.startswith("mindie_sd_") and name != "mindie_sd_custom_ops":
        options.setdefault("op_name", name.removeprefix("mindie_sd_"))
    unknown_options = options.keys() - registered.options
    if unknown_options:
        raise ModelingError(
            f"implementation_options_unknown:{selector}:" + ",".join(sorted(unknown_options)))
    if isinstance(recipes, str):
        raise ModelingError(f"implementation_recipes_require_sequence:{selector}")
    if not isinstance(recipes, list) or not all(isinstance(recipe, str) for recipe in recipes):
        raise ModelingError("operator_text_expected:recipes")
    selected_recipes = tuple(recipe for recipe in recipes if isinstance(recipe, str))
    if selector in registered.blocks and selected_recipes:
        raise ModelingError(f"block_implementation_has_no_recipe_selector:{selector}")
    module = _frontend(registered.frontend)
    return Selection(name, module, tuple(_OptionField(key, _freeze_option(value))
                                        for key, value in options.items()), selected_recipes)


def require_selection(bindings: Mapping[str, _BindingValue] | JsonValue, selector: str) -> Selection:
    selected = select(bindings, selector)
    if selected is None:
        raise ModelingError(f"implementation_binding_required:{selector}")
    return selected


def lower_operators(
    ops: Iterable[OpSpec], bindings: Mapping[str, _BindingValue], *, activation_quantized: bool = False,
    final: bool = False,
) -> tuple[OpSpec, ...]:
    selections = {}
    for selector in bindings:
        selected = select(bindings, selector)
        if (selected is not None and selected.has_frontend
                and selector in _SOFTWARE_BINDINGS[selected.name].operators):
            selections[selector] = selected
    result = []
    for op in ops:
        selector = op.family if op.family in selections else op.recipe
        selected = selections.get(selector)
        # A binding applied before a generic pass must not be applied again to
        # an output that intentionally retains its semantic recipe (the MoE
        # pack copy consumes alignment indices but is not replaced by them).
        selection = op.execution.lowering.selection
        if (op.plan_required or (selection.present and selection.value.pass_id == "software_binding")
                or selected is None or not selected.matches(op)):
            result.append(op)
            continue
        if (_SOFTWARE_BINDINGS[selected.name].after_activation_quantization
                and not activation_quantized):
            if final:
                raise ModelingError(
                    "implementation_requires_activation_quantization:" + selected.name)
            result.append(op)
            continue
        lower_op: _LowerOp = selected.module.lower_op
        lowered = lower_op(op, **selected.options)
        for item in lowered if isinstance(lowered, (tuple, list)) else (lowered,):
            lowering = item.execution.lowering
            binding = replace(
                lowering.selection.value_or(NativeSelection()),
                implementation=selected.name,
                selector_label=selector,
                pass_id="software_binding",
            )
            result.append(item.with_execution(replace(
                item.execution, lowering=replace(lowering, selection=Slot.of(binding)),
            )))
    return tuple(result)


def plan_record(selected: Selection | None) -> _PlanRecord:
    """Describe the selected software plan without executing its planner."""
    if selected is None:
        return {"kind": "analytical_semantic_work", "implementation": "analytical",
                "options": {}, "recipes": []}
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
    return frozenset(_SOFTWARE_BINDINGS[implementation].options)
