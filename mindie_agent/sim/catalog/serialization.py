# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lossless structural model parsing, catalog lookup and override application.

[Role] Parse raw mappings, HuggingFace configs, and catalog keys into frozen
  ``ModelSpec`` records and apply explicit quantization/structural overrides.
[Invariants] Catalogs are defaults, never immutable execution identities.
  Explicit simulator records retain strict field checking and roundtrip semantics.
[Timeouts & Locks] Metadata-only construction; bounded config reads only when
  resolving a catalog key.
[Side-Effect Policy] Creates new immutable records without mutating inputs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import fields, replace
from typing import Any

from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.quant import QUANTIZATION_PRESETS, _quant_bf16, quant_preset
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _metadata,
    _normalize_dtype,
    _unknown,
)
from mindie_agent.sim.schema.model import DEFAULT_NORM_EPS, LayerPlan, MlaSpec, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    DraftSpec,
    EngramSpec,
    EngramTableSpec,
    QuantSpec,
    VisionSpec,
)

from .config import (
    _SCALARS as _SCALARS,
)
from .config import (
    immutable_sequences as immutable_sequences,
)

_MODEL_ALLOWED_KEYS = frozenset({
    "name", "layers", "hidden_size", "num_heads", "num_attention_heads",
    "head_dim", "num_kv_heads", "num_key_value_heads", "intermediate_size",
    "ffn_intermediate_size", "vocab_size", "attention", "ffn", "architecture",
    "activation_dtype", "weight_dtype", "kv_dtype", "compute_dtype", "quantization",
    "num_experts", "n_routed_experts", "top_k", "moe_intermediate_size",
    "num_shared_experts", "zero_expert_num", "expert_routing", "expert_routing_histogram",
    "expert_routing_distribution", "mla", "tie_word_embeddings",
    "catalog_key", "model_catalog_key", "preset", "metadata",
    "accounting_scope",
    "n_layers", "num_hidden_layers", "d_model", "hidden_dim", "n_heads",
    "n_kv_heads", "d_head", "ffn_dim", "n_experts", "num_experts_per_tok",
    "moe_inter_dim", "dtype", "attention_type", "ffn_type",
    "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim", "o_lora_rank", "o_groups", "index_topk", "index_head_dim",
    "index_n_heads", "compress_ratio", "sliding_window",
    "norm_eps", "layer_plans", "layer_overrides", "auxiliary", "quant", "vision",
})


def _declared_pairs(value: Any) -> tuple[tuple[Any, Any], ...]:
    if value is None:
        return ()
    is_mapping = isinstance(value, Mapping)
    items = value.items() if is_mapping else value
    return tuple((key, deepcopy(item)) for key, item in items)


def _resolve_layer_count(plans: Sequence[LayerPlan], declared: Any) -> int:
    if declared is None:
        if not plans:
            raise ModelingError("model.layers_required")
        return len(plans)
    declared = _int(declared, "model.layers_invalid", minimum=1)
    if plans and len(plans) != declared:
        raise ModelingError(f"layer_plan_count_differs_from_layers:{len(plans)}!={declared}")
    return declared


def engram(raw: Mapping[str, Any]) -> EngramSpec:
    data = dict(raw)
    data["tables"] = tuple(EngramTableSpec(**value) for value in data.get("tables", ()))
    return EngramSpec(**data)


def auxiliary(raw: Mapping[str, Any]) -> AuxiliarySpec:
    data = dict(raw)
    derived = ("input_width", "proposal_tokens", "verify_tokens")
    for name in ("mtp", "dspark"):
        if data.get(name) is not None:
            draft = {key: value for key, value in dict(data[name]).items() if key not in derived}
            plans = tuple(
                LayerPlan(**(dict(plan) if isinstance(plan, Mapping) else plan))
                for plan in draft.get("layer_plans", ()))
            draft["layer_plans"] = plans
            data[name] = DraftSpec(**draft)
    return AuxiliarySpec(**data)


def explicit_model(raw: Mapping[str, Any]) -> ModelSpec:
    metadata = _declared_pairs(raw.get("metadata"))
    catalog_facts = _declared_pairs(raw.get("catalog_facts"))
    data = immutable_sequences({
        key: value for key, value in raw.items()
        if key not in {"metadata", "catalog_facts", "layer_plans"}
    })
    raw_plans = raw["layer_plans"]
    data["layer_plans"] = tuple(
        LayerPlan(**(value if type(value) is dict and all(type(v) in _SCALARS for v in value.values())
                     else immutable_sequences(value)))
        for value in raw_plans
    )
    data["layers"] = _resolve_layer_count(data["layer_plans"], raw.get("layers"))
    data["metadata"] = metadata
    data["catalog_facts"] = catalog_facts
    for name, factory in (("quant", QuantSpec), ("mla", MlaSpec),
                          ("vision", VisionSpec), ("engram", engram),
                          ("auxiliary", auxiliary)):
        if isinstance(data.get(name), dict):
            if name in {"auxiliary", "engram"}:
                data[name] = factory(data[name])
            elif name == "mla":
                data[name] = factory.from_mapping(data[name])
            else:
                data[name] = factory(**data[name])
    return ModelSpec(**data)


def override_catalog(model: ModelSpec, raw: Mapping[str, Any]) -> ModelSpec:
    names = {field.name for field in fields(ModelSpec)}
    scalar = {key: value for key, value in raw.items() if key in names and key not in {
        "layer_plans", "quantization", "metadata", "mla", "auxiliary",
    }}
    unknown = raw.keys() - names - {"catalog_key", "model_catalog_key", "preset", "layer_overrides"}
    if unknown:
        raise ModelingError("catalog_override_requires_layer_plans:" + ",".join(sorted(unknown)))
    if "mla" in raw:
        raise ModelingError("catalog_mla_override_requires_layer_overrides")
    if isinstance(scalar.get("vision"), Mapping):
        scalar["vision"] = VisionSpec(**immutable_sequences(scalar["vision"]))
    if "quant" in scalar:
        scalar["quant"] = QuantSpec(**immutable_sequences(scalar["quant"]))
    elif any(key in scalar for key in ("weight_dtype", "kv_dtype")):
        quant_changes = {}
        if "kv_dtype" in scalar:
            quant_changes["kv_dtype"] = scalar["kv_dtype"]
        if "weight_dtype" in scalar:
            quant_changes.update(weight_format=scalar["weight_dtype"], expert_weight_format=scalar["weight_dtype"])
        scalar["quant"] = replace(model.quant, **quant_changes)
    plans = model.layer_plans
    if raw.get("layer_plans") is not None:
        plans = tuple(LayerPlan(**value) for value in raw["layer_plans"])
        scalar["layers"] = _resolve_layer_count(plans, raw.get("layers"))
    elif "layers" in scalar:
        count = _int(scalar["layers"], "model.layers_invalid", minimum=1)
        if count > len(plans):
            raise ModelingError("extended_catalog_requires_explicit_layer_plans")
        plans = plans[:count]
        scalar["layers"] = count
    layer_names = {field.name for field in fields(LayerPlan)}
    changes = {key: value for key, value in scalar.items() if key in layer_names}
    overrides = raw.get("layer_overrides", {})
    updated_plans = []
    for plan in plans:
        patch = {key: value for key, value in changes.items()
                 if key not in {"index", "native_layer_id"} and (
                     getattr(plan, key) or key in {"num_shared_experts", "ffn", "attention"})}
        patch.update(overrides.get(str(plan.index), {}))
        updated = replace(plan, **patch)
        if updated.attention == "mla" and updated.cache_kind == "dense" and (
                {"kv_lora_rank", "qk_rope_head_dim", "kv_cache_elements"} & patch.keys()):
            width = updated.kv_lora_rank + updated.qk_rope_head_dim
            if "kv_cache_elements" in patch and updated.kv_cache_elements not in (0, width):
                raise ModelingError(f"mla_cache_width_mismatch:{updated.kv_cache_elements}!={width}")
            updated = replace(updated, kv_cache_elements=width)
        updated_plans.append(updated)
    plans = tuple(updated_plans)
    if "auxiliary" in raw:
        scalar["auxiliary"] = auxiliary(immutable_sequences(raw["auxiliary"])) if raw["auxiliary"] else None
    return replace(model, **scalar, layer_plans=plans)


def apply_model_overrides(model: ModelSpec, raw: Mapping[str, Any]) -> ModelSpec:
    """Use the same explicit representation/structure boundary for HF and catalog."""
    declared = raw.get("quantization")
    if declared is not None and str(declared).strip():
        try:
            declared_key = str(declared).strip().lower()
            is_bf16_profile_alias = (
                declared_key not in QUANTIZATION_PRESETS
                and declared_key.startswith("bf16_")
                and not any(
                    tok in declared_key
                    for tok in ("int4", "int8", "fp8", "fp4", "mxfp", "w4", "w8", "quarot")
                )
            )
            quant = (
                _quant_bf16({}, name="bf16")
                if declared_key in {"none", "bf16"} or is_bf16_profile_alias
                else quant_preset(str(declared), model=model)
            )
        except ValueError as exc:
            raise ModelingError(str(exc)) from exc
        if (
            model.quant is not None
            and model.quant.index_dtype not in {"", "bf16"}
            and quant.index_dtype == "bf16"
        ):
            quant = replace(
                quant,
                index_dtype=model.quant.index_dtype,
                index_scale_dtype=model.quant.index_scale_dtype,
            )
        model = replace(
            model, quantization=str(declared), quant=quant,
            weight_dtype=quant.weight_format, kv_dtype=quant.kv_dtype,
        )
    extra_metadata = _metadata(raw)
    if extra_metadata:
        model = replace(
            model,
            metadata=tuple(sorted({**dict(model.metadata), **dict(extra_metadata)}.items())),
        )
    result = override_catalog(model, raw)
    if "quant" in raw:
        result = replace(result, quantization=result.quant.name,
                         weight_dtype=result.quant.weight_format, kv_dtype=result.quant.kv_dtype)
    declared_quant = raw.get("quant")
    if (isinstance(declared_quant, Mapping)
            and "engram_table_mode" in declared_quant
            and result.engram is not None and result.quant is not None):
        result = replace(result, engram=replace(
            result.engram, storage_mode=str(result.quant.engram_table_mode)))
    return result


def _quant_weight_dtype(quantization: str) -> str:
    q = quantization.lower()
    if q in {"fp8", "w8a8_fp8", "fp8_e4m3"}:
        return "fp8"
    if q in {"int8", "w8a8"}:
        return "int8"
    if q in {"w4a16", "int4", "awq", "gptq"}:
        return "int4"
    if q in {"none", "bf16", "bfloat16", "float"}:
        return "bf16"
    if q in {"fp16", "float16"}:
        return "fp16"
    if q in {"fp32", "float32"}:
        return "fp32"
    raise ModelingError(f"unknown_checkpoint_quant_tag:{quantization}")


def _quant_activation_dtype(quantization: str) -> str:
    q = quantization.lower()
    if "fp8" in q:
        return "fp8"
    if "int8" in q or q == "w8a8":
        return "int8"
    return "bf16"


def _normalize_routing(value: Any, experts: int) -> tuple[tuple[float, ...], str]:
    if isinstance(value, Mapping):
        entries = [float(value.get(str(i), value.get(i, 0.0))) for i in range(experts)]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        entries = [float(item) for item in value]
    else:
        raise ModelingError("model.expert_routing_invalid")
    if len(entries) != experts or any(not math.isfinite(v) or v < 0 for v in entries):
        raise ModelingError("model.expert_routing_invalid")
    peak = max(entries, default=0.0)
    if peak <= 0.0:
        return (), "uniform"
    scaled = [v / peak for v in entries]
    total = sum(scaled)
    return tuple(v / total for v in scaled), "declared_histogram"


def _parse_routing(raw: Mapping[str, Any], experts: int) -> tuple[tuple[float, ...], str]:
    declared = [_normalize_routing(raw[key], experts) for key in
                ("expert_routing", "expert_routing_histogram", "expert_routing_distribution")
                if raw.get(key) is not None]
    if declared and any(routing != declared[0] for routing in declared[1:]):
        raise ModelingError("model.expert_routing_conflict")
    return declared[0] if declared else ((), "uniform")


def _parse_quant_and_dtypes(raw: Mapping[str, Any]) -> tuple[str, QuantSpec | None, str, str, str, str]:
    quantization_raw = raw.get("quantization", "none")
    if isinstance(quantization_raw, Mapping):
        quantization = str(quantization_raw.get("weight", quantization_raw.get("name", "none"))).strip().lower()
    else:
        quantization = str(quantization_raw).strip().lower()
    quant = QuantSpec(**immutable_sequences(raw["quant"])) if raw.get("quant") else None
    if quant is None and quantization in QUANTIZATION_PRESETS:
        quant = quant_preset(quantization)
        changes: dict[str, Any] = {}
        if "weight_dtype" in raw:
            declared_weight = _normalize_dtype(raw["weight_dtype"], "model.weight_dtype_invalid")
            changes.update(weight_format=declared_weight, expert_weight_format=declared_weight)
        if "kv_dtype" in raw:
            changes["kv_dtype"] = _normalize_dtype(raw["kv_dtype"], "model.kv_dtype_invalid")
        if changes:
            quant = replace(quant, **changes)
    if quant is None and "fp8" in quantization:
        raise ModelingError("fp8_requires_explicit_quant_block_and_scale_geometry")
    weight_default = quant.weight_format if quant else _quant_weight_dtype(quantization)
    activation_default = "bf16" if quant else _quant_activation_dtype(quantization)
    weight_dtype = _normalize_dtype(raw.get("weight_dtype", weight_default), "model.weight_dtype_invalid")
    activation_dtype = _normalize_dtype(raw.get("activation_dtype", activation_default), "model.activation_dtype_invalid")
    kv_dtype = _normalize_dtype(raw.get("kv_dtype", quant.kv_dtype if quant else "bf16"), "model.kv_dtype_invalid")
    compute_dtype = _normalize_dtype(raw.get("compute_dtype", activation_dtype), "model.compute_dtype_invalid")
    return quantization, quant, weight_dtype, activation_dtype, kv_dtype, compute_dtype


def parse_model_spec(value: Any) -> ModelSpec:
    """Parse a raw model declaration, HF config, or catalog key into a frozen ``ModelSpec``."""
    value = _mapping(value, "model_invalid")
    if "layer_plans" not in value and (
        "hf_config" in value or any(key in value for key in ("model_type", "architectures", "text_config"))
    ):
        config = _mapping(value.get("hf_config", value), "model.hf_config_invalid")
        key = str(value.get("name", config.get("_name_or_path",
                  config.get("name", config.get("model_type", "external-model")))))
        model = build_model_spec(key, config)
        if "hf_config" in value:
            overrides = ModelSpec.canonical_fields({k: v for k, v in value.items() if k != "hf_config"})
            return apply_model_overrides(model, overrides)
        return model
    raw = ModelSpec.canonical_fields(value)
    if "layer_plans" in raw and not any(key in raw for key in ("catalog_key", "model_catalog_key", "preset")):
        return explicit_model(raw)
    _unknown(raw, _MODEL_ALLOWED_KEYS, "model")
    catalog_key = raw.get("catalog_key", raw.get("model_catalog_key", raw.get("preset")))
    if catalog_key:
        return apply_model_overrides(load_model(str(catalog_key)), raw)
    architecture = str(raw.get("architecture", "")).strip().lower()
    attention = str(raw.get("attention", "")).strip().lower()
    ffn = str(raw.get("ffn", "")).strip().lower()
    if architecture == "mla+moe":
        attention, ffn = "mla", "moe"
    elif architecture in {"dense", "gqa", "mla", "moe"}:
        if architecture == "mla":
            attention = "mla"
        elif architecture == "moe":
            ffn = "moe"
        elif architecture in {"dense", "gqa"}:
            attention = attention or "gqa"
    elif architecture:
        raise ModelingError(f"architecture_requires_layer_plans:{architecture}")
    attention = attention or "gqa"
    ffn = ffn or ("moe" if raw.get("num_experts") else "dense")
    if attention not in {"gqa", "mla"}:
        raise ModelingError(f"model.attention_unsupported:{attention}")
    if ffn not in {"dense", "moe"}:
        raise ModelingError(f"model.ffn_unsupported:{ffn}")
    hidden = _int(raw.get("hidden_size"), "model.hidden_size_required", minimum=1)
    heads = _int(raw.get("num_heads", raw.get("num_attention_heads")), "model.num_heads_required", minimum=1)
    head_dim = _int(raw.get("head_dim", hidden // heads if hidden % heads == 0 else 0), "model.head_dim_required", minimum=1)
    num_kv_heads = _int(raw.get("num_kv_heads", raw.get("num_key_value_heads", heads)), "model.num_kv_heads_invalid", minimum=1)
    if attention == "gqa" and heads % num_kv_heads != 0:
        raise ModelingError(f"model.gqa_group_not_integral:{heads}%{num_kv_heads}")
    mla_raw = raw.get("mla")
    if mla_raw is None and any(
        key in raw for key in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "v_head_dim")
    ):
        mla_raw = {key: raw[key] for key in (
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "o_lora_rank", "o_groups", "index_topk", "index_head_dim",
            "index_n_heads", "compress_ratio", "sliding_window",
        ) if key in raw}
    mla = MlaSpec.from_mapping(mla_raw) if mla_raw is not None else None
    if attention == "mla" and mla is None:
        raise ModelingError("model.mla_required")
    quantization, quant, weight_dtype, activation_dtype, kv_dtype, compute_dtype = _parse_quant_and_dtypes(raw)
    layers = _int(raw.get("layers"), "model.layers_required", minimum=1)
    intermediate = _int(raw.get("intermediate_size", raw.get("ffn_intermediate_size")), "model.intermediate_size_required", minimum=1)
    vocab = _int(raw.get("vocab_size"), "model.vocab_size_required", minimum=1)
    experts = _int(raw.get("num_experts", raw.get("n_routed_experts", 0)), "model.num_experts_invalid")
    top_k = _int(raw.get("top_k", 0), "model.top_k_invalid")
    moe_intermediate = _int(raw.get("moe_intermediate_size", 0), "model.moe_intermediate_invalid")
    shared = _int(raw.get("num_shared_experts", 0), "model.shared_experts_invalid")
    if ffn == "moe" and (experts < 2 or top_k < 1 or top_k > experts or moe_intermediate < 1):
        raise ModelingError("model.moe_configuration_invalid")
    routing, routing_source = _parse_routing(raw, experts)
    return ModelSpec(
        name=str(raw.get("name", "model")).strip(), layers=layers, hidden_size=hidden,
        num_heads=heads, head_dim=head_dim, intermediate_size=intermediate,
        vocab_size=vocab, attention=attention, ffn=ffn, num_kv_heads=num_kv_heads,
        activation_dtype=activation_dtype, weight_dtype=weight_dtype, kv_dtype=kv_dtype,
        compute_dtype=compute_dtype, quantization=quantization, num_experts=experts,
        top_k=top_k, moe_intermediate_size=moe_intermediate,
        num_shared_experts=shared, expert_routing=routing,
        expert_routing_source=routing_source, mla=mla,
        norm_eps=float(raw.get("norm_eps", DEFAULT_NORM_EPS)), quant=quant,
        vision=VisionSpec(**immutable_sequences(raw["vision"])) if raw.get("vision") else None,
        auxiliary=auxiliary(immutable_sequences(raw["auxiliary"])) if raw.get("auxiliary") else None,
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        metadata=_metadata(raw),
        accounting_scope=str(raw.get("accounting_scope", "text_backbone")),
        zero_expert_num=_int(raw.get("zero_expert_num", 0), "model.zero_expert_num_invalid"),
    )


__all__ = [
    "apply_model_overrides",
    "auxiliary",
    "engram",
    "explicit_model",
    "immutable_sequences",
    "override_catalog",
    "parse_model_spec",
]
