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
from dataclasses import replace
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
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec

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


def _bool(config: Mapping[str, JsonValue], key: str, default: bool) -> bool:
    value = config.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ModelingError(f"model_config_invalid_bool:{key}")
    return value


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


# Class stems and model types share the same spelling after normalization.
_MODEL_PROFILES = {
    "standard_llama": ("llama", "llama4", "llama4text", "mistral", "mistral3", "mistral3text",
                       "ministral", "ministral3", "mixtral"),
    "standard_longcat": ("longcat", "longcatflash", "longcatflashngram", "longcatflashlite",
                         "longcatdualsublayer", "dualsublayerlongcat"),
    "diffusion_dit": ("dit", "ditvideo", "dittransformer2d", "hunyuanvideodit",
                      "hunyuanvideotransformer", "hunyuanvideotransformer3d"),
    "bailing_v3": ("bailingv3", "bailingmoev3", "bailinghybrid", "bailingmoev2"),
    "gemma4": ("gemma4", "gemma4text"),
    "minimax_m3": ("minimaxm3", "minimaxm3vl", "minimaxm3sparse"),
    "standard_minimax_m2": ("minimaxm2",),
    "step5": ("step5", "step5vl", "step3p5", "step3p7"),
    "deepseek_v41": ("deepseekv41", "deepseekv41text"),
    "deepseek_v4": ("deepseekv4",),
    "standard_deepseek": ("deepseekv2", "deepseekv3", "deepseekv32"),
    "glm": ("glmmoedsa", "glm5next", "glm5nexttext"),
    "standard_glm": ("glm4", "glm4moe", "chatglm"),
    "kimi": ("kimik3", "kimik31", "kimilinear"),
    "standard_kimi": ("kimik2", "kimik25", "kimivl"),
    "kimi_dspark": ("dsparkdraft", "k3dspark"),
    "qwen": ("qwen3next", "qwen35", "qwen35moe", "qwen35text", "qwen35moetext",
             "qwen4exp", "qwen4exptext", "qwen4", "qwen4moe"),
    "standard_qwen": ("qwen2", "qwen2moe", "qwen25vl", "qwen25vltext", "qwen3", "qwen3moe",
                      "qwen3vl", "qwen3vlmoe", "qwen3vltext", "qwen3vlmoetext"),
    "hy4": ("hy4", "hyv4", "hunyuanv4"),
    "openpangu": ("openpangu",),
    "hunyuan_dense_v1": ("hunyuandensev1", "hunyuanv1dense"),
}
_PROFILE_BY_IDENTIFIER = {
    identifier: profile for profile, identifiers in _MODEL_PROFILES.items() for identifier in identifiers
}
_UNMERGED_SHIPPING_PROFILES = frozenset({"bailing_v3", "hy4", "openpangu"})
_DRAFT_PROFILES = frozenset({"standalone_draft", "kimi_dspark"})
_ARCHITECTURE_SUFFIXES = ("forconditionalgeneration", "forcausallm", "model")


def _standard_gqa_schema_defaults(config: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    """Apply the implicit attention-bias declaration for sparse HF text configs."""
    if "attention_bias" not in config and config.get("model_type") in ("qwen3", "qwen3_moe"):
        return {**config, "attention_bias": False}
    return config


def _declared_architectures(raw: JsonValue | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    return tuple(str(value) for value in config_sequence(raw, "architectures"))


def _identity_profile(name: str) -> str:
    identifier = name.strip().casefold().replace("_", "").replace("-", "")
    for suffix in _ARCHITECTURE_SUFFIXES:
        identifier = identifier.removesuffix(suffix)
    if any(marker in identifier for marker in ("eagle3", "dflash", "dsparkdraft")):
        return "kimi_dspark" if identifier == "dsparkdraft" else "standalone_draft"
    if identifier.startswith("longcatflash"):
        return "standard_longcat"
    if identifier.startswith("hunyuanvideotransformer"):
        return "diffusion_dit"
    if identifier.startswith("openpangu"):
        return "openpangu"
    return _PROFILE_BY_IDENTIFIER.get(identifier) or ""


def _profile_for_identity(architectures: tuple[str, ...], model_types: tuple[str, ...]) -> str:
    arch_profiles = tuple(_identity_profile(name) for name in architectures)
    type_profiles = tuple(_identity_profile(name) for name in model_types)
    for profile in (*arch_profiles, *type_profiles):
        if profile in _DRAFT_PROFILES or profile in _UNMERGED_SHIPPING_PROFILES:
            return profile
    if architectures and not all(arch_profiles):
        raise ModelingError(f"model_architecture_unrecognized:{' '.join(model_types) or ' '.join(architectures)}")
    # Kimi K2 text backbones declare the shared DeepSeek V3 class.
    if "standard_kimi" in type_profiles and "standard_deepseek" in arch_profiles:
        return "standard_kimi"
    for profile in (*arch_profiles, *type_profiles):
        if profile:
            return profile
    raise ModelingError(f"model_architecture_unrecognized:{' '.join(model_types) or ' '.join(architectures)}")


def _model_identity(config: Mapping[str, JsonValue], merged: Mapping[str, JsonValue]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    architectures = tuple(dict.fromkeys((
        *_declared_architectures(config.get("architectures")),
        *_declared_architectures(merged.get("architectures")),
    ), False))
    model_types = tuple(dict.fromkeys(
        (value for value in (config.get("model_type"), merged.get("model_type"))
         if isinstance(value, str) and value), False,
    ))
    return architectures, model_types


def _profile(config: Mapping[str, JsonValue], merged: Mapping[str, JsonValue]) -> str:
    architectures, model_types = _model_identity(config, merged)
    # Older explicit DiT declarations identify the component through its family tag.
    if not architectures and merged.get("family") == "dit_video":
        model_types = (*model_types, "dit_video")
    profile = _profile_for_identity(architectures, model_types)
    if merged.get("use_cla") is True and any(
        _identity_profile(name) == "hunyuan_dense_v1" for name in (*architectures, *model_types)
    ):
        return "standalone_draft"
    return profile


def _language_model_only(config: Mapping[str, JsonValue], requested: bool) -> bool:
    text = config.get("text_config")
    return requested or config.get("language_model_only") is True or (
        isinstance(text, dict) and text.get("language_model_only") is True
    )


VISION_BACKBONE_ONLY_GAP = "vision_encoder_and_projector:language_backbone_only"


def _with_language_model_scope(model: ModelSpec, language_model_only: bool) -> ModelSpec:
    updates: JsonObject = {"language_model_only": language_model_only}
    if not language_model_only:
        return replace(model, metadata=replace_declarations(model.metadata, updates))
    vision_gaps = {
        VISION_BACKBONE_ONLY_GAP,
        "vision_window_attention:full_attention_proxy",
    }
    gap_fields = ("unmodeled_features", "degraded_submodules", "coverage_gaps")
    removed_vision_gap = False
    has_remaining_gaps = False
    for field in gap_fields:
        gaps = entry_value(model.metadata, field).value_or(JsonNull.NULL)
        if isinstance(gaps, (list, tuple)):
            kept = [gap for gap in wire_array(gaps, f"model_coverage_invalid:{field}")
                    if not isinstance(gap, str) or gap not in vision_gaps]
            removed_vision_gap |= len(kept) != len(gaps)
            has_remaining_gaps |= bool(kept)
            updates[field] = kept
        elif not is_wire_null(gaps):
            has_remaining_gaps |= bool(gaps)
    facts = model.catalog_facts
    if (removed_vision_gap and not has_remaining_gaps
            and entry_value(model.metadata, "model_coverage").value_or("unknown") == "partial"):
        updates["model_coverage"] = "complete"
        if entry_value(facts, "model_coverage").present:
            facts = replace_declarations(facts, {"model_coverage": "complete"})
    auxiliary = replace(model.auxiliary.value_or(AuxiliarySpec()), include_vision_weights=False)
    return replace(model, metadata=replace_declarations(model.metadata, updates), catalog_facts=facts,
                   auxiliary=Slot.of(auxiliary))


def immutable_sequences(value: JsonValue) -> ImmutableConfigValue:
    if isinstance(value, (list, tuple)):
        return tuple(immutable_sequences(item) for item in wire_array(value, "config_sequence"))
    if isinstance(value, dict):
        return {key: immutable_sequences(item) for key, item in value.items()}
    return value
