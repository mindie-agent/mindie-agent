# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared catalog config parsing helpers.

[Role]
  Flatten text/vision nesting and validate required integer/dimension fields for
  family adapters.

[Invariants]
  * Required fields raise ModelingError; they never default to zero.
  * Architecture selection prefers explicit architectures over generic model_type.
  * Config provenance is not an admission gate.

[Timeouts & Locks]
  Pure mapping reads.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, TypeVar

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    is_wire_null,
    wire_array,
    wire_integer,
    wire_number,
)

T = TypeVar("T")
ImmutableConfigValue: TypeAlias = (
    JsonNull | bool | int | float | str
    | tuple["ImmutableConfigValue", ...] | dict[str, "ImmutableConfigValue"]
)


def entry_value(entries: Sequence[tuple[str, T]], key: str) -> Slot[T]:
    """Read a declaration with the same last-entry precedence as the wire map."""
    for name, value in reversed(entries):
        if name == key:
            return EMPTY_SLOT if value is None or value is JsonNull.NULL else Slot.of(value)
    return EMPTY_SLOT


def replace_declarations(
    entries: tuple[tuple[str, JsonValue], ...], updates: Mapping[str, JsonValue],
) -> tuple[tuple[str, JsonValue], ...]:
    """Replace individual declarations while retaining their original order."""
    remaining = dict(updates)
    result: list[tuple[str, JsonValue]] = []
    for key, value in entries:
        if key not in updates:
            result.append((key, value))
        elif key in remaining:
            result.append((key, remaining.pop(key)))
    return (*result, *remaining.items())


def sorted_declarations(entries: Sequence[tuple[str, T]]) -> tuple[tuple[str, T], ...]:
    """Canonicalize declaration order with last-entry precedence."""
    fields = dict(entries)
    return tuple((key, fields[key]) for key in sorted(fields))


def config_mapping(value: JsonValue) -> Mapping[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def config_sequence(value: JsonValue, label: str) -> Sequence[JsonValue]:
    return () if is_wire_null(value) else wire_array(value, label)


def _require(config: Mapping[str, JsonValue], key: str) -> JsonValue:
    value = config.get(key, JsonNull.NULL)
    if is_wire_null(value):
        raise ModelingError(f"model_config_missing:{key}")
    return value


def _required_int(config: Mapping[str, JsonValue], key: str) -> int:
    return wire_integer(_require(config, key), f"model_config_invalid_int:{key}")


def _int(config: Mapping[str, JsonValue], key: str, default: int = 0) -> int:
    value = config.get(key, JsonNull.NULL)
    return default if is_wire_null(value) else wire_integer(value, f"model_config_invalid_int:{key}")


def _float(config: Mapping[str, JsonValue], key: str, default: float = 0.0) -> float:
    value = config.get(key, JsonNull.NULL)
    return default if is_wire_null(value) else wire_number(value, f"model_config_invalid_float:{key}")


def flatten_config(
    config: Mapping[str, JsonValue],
) -> tuple[JsonObject, Mapping[str, JsonValue], Mapping[str, JsonValue]]:
    text = config_mapping(config.get("text_config", JsonNull.NULL))
    vision = config_mapping(config.get("vision_config", JsonNull.NULL))
    return {**config, **text}, text, vision


def expand_family_defaults(config: Mapping[str, JsonValue]) -> JsonObject:
    """Expand implicit per-layer config defaults (such as global sliding_window) into explicit schedules."""
    out = dict(config)
    layers = _int(out, "num_hidden_layers")
    window = _int(out, "sliding_window")
    has_schedule = any(
        not is_wire_null(out.get(key, JsonNull.NULL))
        for key in ("layer_attention_schedule", "layer_types", "attn_type_list")
    )
    if (
        layers > 0
        and window > 0
        and not has_schedule
        and is_wire_null(out.get("use_sliding_window", JsonNull.NULL))
        and is_wire_null(out.get("max_window_layers", JsonNull.NULL))
        and not out.get("kv_lora_rank")
        and is_wire_null(out.get("attention_type", JsonNull.NULL))
        and "share_q_dim" not in out
    ):
        out["layer_types"] = ["sliding_attention"] * layers
    return out


_STRUCTURAL_SANDWICH_SLIDING_KEYS = frozenset({
    "global_head_dim", "attention_k_eq_v", "enable_moe_block",
    "num_kv_shared_layers", "hidden_size_per_layer_input",
    "use_double_wide_mlp", "num_global_key_value_heads",
    "vocab_size_per_layer_input",
})
_STRUCTURAL_REGION_SPARSE_KEYS = frozenset({
    "sparse_config", "use_head_wise_attn_gate", "swiglu_limits",
    "swiglu_limits_shared", "moe_layer_list",
    "num_attention_groups", "need_fp32_gate", "use_moe_router_bias",
    "moe_router_scaling_factor", "share_expert_dim",
    "head_dim_full_attention", "head_dim_sliding_attention",
})


def _profile(config: Mapping[str, JsonValue], merged: Mapping[str, JsonValue]) -> str:
    archs = " ".join(str(v) for v in config_sequence(config.get("architectures", JsonNull.NULL), "architectures"))
    layer_types = config_sequence(merged.get("layer_types", JsonNull.NULL), "layer_types")
    model_type = str(merged.get("model_type", config.get("model_type", ""))).lower()
    if "DSparkDraftModel" in archs or "K3DSpark" in archs or model_type == "k3_dspark":
        return "kimi_dspark"
    if model_type in {"gemma4", "gemma4_text"} or "Gemma4" in archs:
        return "gemma4"
    if (model_type == "minimax_m3_vl" or "MiniMaxM3" in archs
            or merged.get("family") == "minimax_m3"):
        return "minimax_m3"
    if model_type in {"step5", "step5_vl", "step3p5"} or "Step5" in archs:
        return "step5"
    if "num_layers" in merged and "num_hidden_layers" not in merged:
        return "generic"
    if "deepseek_v41" in model_type or "DeepseekV41" in archs:
        return "deepseek_v41"
    if "deepseek_v4" in model_type or "DeepseekV4" in archs:
        return "deepseek_v4"
    if "glm_moe_dsa" in model_type or "glm5_next" in model_type or "Glm5Next" in archs:
        # Both GLM releases share the GLM MLA/DSA lowering (full indexers own a
        # token-level index plane); the Flash release adds KDA layers, which
        # ``_glm_plans`` dispatches on its native ``layer_types`` schedule.
        return "glm"
    if "kimi" in model_type or "Kimi" in archs:
        return ("kimi" if merged.get("linear_attn_config") else
                "standard_kimi" if model_type in {"kimi_k2", "kimi_k25", "kimi_vl", "deepseek_v3"}
                else "generic")
    if "deepseek" in model_type or "Deepseek" in archs:
        return ("standard_deepseek" if model_type in {"deepseek_v2", "deepseek_v3", "deepseek_v32"}
                and merged.get("kv_lora_rank") else "generic")
    if "glm" in model_type or "Glm" in archs or "ChatGLM" in archs:
        return ("standard_glm" if model_type in {"glm4", "glm4_moe", "chatglm"}
                else "generic")
    if model_type == "minimax_m2":
        return "standard_minimax_m2"
    if "qwen" in model_type or "Qwen" in archs:
        return ("qwen" if ("linear_attention" in layer_types
                           or _int(merged, "full_attention_interval") > 0)
                and merged.get("linear_num_key_heads") else
                "standard_qwen" if model_type in {"qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_vl_text", "qwen3_vl_moe_text"}
                else "generic")
    # Structural fallbacks when a renamed/unseen HF config carries unambiguous
    # native schema geometry without a recognized model_type or architecture name.
    if (
        ("linear_attention" in layer_types
         or _int(merged, "full_attention_interval") > 0)
        and merged.get("linear_num_key_heads")
        and "mla" not in layer_types
        and not merged.get("kv_lora_rank")
    ):
        return "qwen"
    if merged.get("layer_types"):
        if any(field in merged for field in _STRUCTURAL_SANDWICH_SLIDING_KEYS):
            return "gemma4"
        if any(field in merged for field in _STRUCTURAL_REGION_SPARSE_KEYS):
            return "step5"
    if (
        "sparse_attention_config" in merged
        or ("num_mtp_modules" in merged and "mla" not in layer_types)
        or str(merged.get("hidden_act", "")).strip().lower() == "swigluoai"
    ):
        return "minimax_m3"
    return "generic"


def immutable_sequences(value: JsonValue) -> ImmutableConfigValue:
    if isinstance(value, (list, tuple)):
        return tuple(immutable_sequences(item) for item in wire_array(value, "config_sequence"))
    if isinstance(value, dict):
        return {key: immutable_sequences(item) for key, item in value.items()}
    return value
