# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L1 shipping model structure and Stage-E quantization validation.

[Role] Validate executable ``ModelSpec`` structure and derive canonical Stage-E
  quantization classes without depending on legacy composition shells.
[Invariants] Strictly L1 (depends only on ``contracts/``, ``sim/ir/``,
  ``sim/schema/``, and ``sim/catalog/``).
[Timeouts & Locks] Pure in-memory inspection; no I/O or locks.
[Side-Effect Policy] Read-only checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

from mindie_agent.contracts.stage_e_admission import is_supported_effective_quant_class
from mindie_agent.sim.catalog.config import (
    _DRAFT_PROFILES,
    _MODEL_PROFILES,
    _UNMERGED_SHIPPING_PROFILES,
    VISION_BACKBONE_ONLY_GAP,
    ImmutableConfigValue,
    _declared_architectures,
    _identity_profile,
    _profile_for_identity,
    _with_language_model_scope,
)
from mindie_agent.sim.catalog.quant import lookup_quant_recipe
from mindie_agent.sim.ir.total_values import JsonValue
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec

_QuantOverrideValue: TypeAlias = (
    JsonValue | ImmutableConfigValue | Sequence["_QuantOverrideValue"]
    | Mapping[str, "_QuantOverrideValue"]
)

_MXFP4_FMT_TOKENS = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"})
_FP8_FMT_TOKENS = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mx_fp8", "mxfp8_e4m3"})
_MX_SCALE_FMT_TOKENS = frozenset({"fp8_e8m0", "ue8m0", "e8m0"})
_INT4_FMT_TOKENS = frozenset({"int4", "int4_weight", "w4a8", "w4a16"})
_WEIGHT_FORMAT_KEYS = frozenset({"weight_format", "expert_weight_format"})

def _collect_weight_formats_nested(obj: _QuantOverrideValue, fmts: set[str]) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if key in _WEIGHT_FORMAT_KEYS and isinstance(value, str) and value.strip():
                fmts.add(value.strip().lower())
            elif isinstance(value, (Mapping, tuple, list)):
                _collect_weight_formats_nested(value, fmts)
        return
    if isinstance(obj, (tuple, list)):
        if (
            len(obj) == 2
            and isinstance(obj[0], str)
            and obj[0] in _WEIGHT_FORMAT_KEYS
            and isinstance(obj[1], str)
            and obj[1].strip()
        ):
            fmts.add(obj[1].strip().lower())
            return
        for item in obj:
            if isinstance(item, (Mapping, tuple, list)):
                _collect_weight_formats_nested(item, fmts)


def _qspec_weight_formats(
    qspec: QuantSpec,
    *,
    model_spec: ModelSpec | None = None,
) -> set[str]:
    if qspec.layer_quant_overrides and model_spec is not None and model_spec.layer_plans:
        from mindie_agent.sim.catalog.quant import projection_quant
        fmts: set[str] = set()
        for plan in model_spec.layer_plans:
            layer_q = projection_quant(qspec, plan)
            fmts.add(str(layer_q.weight_format).lower())
            fmts.add(str(layer_q.expert_weight_format).lower())
            _collect_weight_formats_nested(layer_q.category_overrides, fmts)
            _collect_weight_formats_nested(layer_q.expert_quant_overrides, fmts)
        return fmts
    fmts = {str(qspec.weight_format).lower(), str(qspec.expert_weight_format).lower()}
    _collect_weight_formats_nested(qspec.category_overrides, fmts)
    _collect_weight_formats_nested(qspec.expert_quant_overrides, fmts)
    if qspec.layer_quant_overrides:
        _collect_weight_formats_nested(qspec.layer_quant_overrides_dict(), fmts)
    return fmts

_UNQUANTIZED_QUANT_TOKENS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "none"})
DEFAULT_CONTEXT_TOKENS_FOR_QUANT = 4096


def canonical_quant_preset_key(qspec: QuantSpec | Mapping[str, JsonValue] | None) -> str | None:
    """Derive canonical stack projection preset key from a ``QuantSpec`` or mapping.

    Returns ``None`` for native unquantized float specifications so downstream
    resolvers classify them as ``unquantized_native`` without passing arbitrary
    user/test ``QuantSpec.name`` labels as checkpoint quantization tags.
    """
    if qspec is None:
        return None
    if isinstance(qspec, Mapping):
        raw_name = str(qspec.get("name") or "").strip().lower()
        wf = str(qspec.get("weight_format") or "").strip().lower().replace("-", "_")
        ewf = str(qspec.get("expert_weight_format") or wf).strip().lower().replace("-", "_")
        af = str(qspec.get("activation_format") or "").strip().lower().replace("-", "_")
        sf = str(qspec.get("scale_format") or "").strip().lower().replace("-", "_")
    else:
        raw_name = str(qspec.name or "").strip().lower()
        wf = str(qspec.weight_format or "").strip().lower().replace("-", "_")
        ewf = str(qspec.expert_weight_format or wf).strip().lower().replace("-", "_")
        af = str(qspec.activation_format or "").strip().lower().replace("-", "_")
        sf = str(qspec.scale_format or "").strip().lower().replace("-", "_")
    if raw_name in {"fp8_experts", "w8a8_mix"}:
        return raw_name
    if raw_name in {"mxfp8_w8a8", "mxfp8_dynamic"} or wf in {"mxfp8_w8a8", "mxfp8_dynamic"}:
        return "mxfp8"
    recipe = lookup_quant_recipe(raw_name)
    if recipe.found:
        return recipe.value.projection_preset or None
    unquant_fmts = _UNQUANTIZED_QUANT_TOKENS | {""}
    if wf in unquant_fmts and ewf in unquant_fmts:
        return None
    if ewf in _MXFP4_FMT_TOKENS or wf in _MXFP4_FMT_TOKENS:
        if wf in _MXFP4_FMT_TOKENS:
            return "mxfp4_all" if af in _FP8_FMT_TOKENS else "w4a4_mxfp4"
        if wf in _FP8_FMT_TOKENS:
            return "mxfp8_mxfp4"
        return "mxfp4_routed_only"
    if wf in _FP8_FMT_TOKENS or ewf in _FP8_FMT_TOKENS:
        return "mxfp8" if sf in _MX_SCALE_FMT_TOKENS else "fp8"
    if ewf in _INT4_FMT_TOKENS or wf in _INT4_FMT_TOKENS:
        if af == "int4":
            return "w4a4"
        return "w4a8" if af == "int8" else "w4a16"
    if wf in {"int8", "w8a8"} or ewf in {"int8", "w8a8"} or af == "int8":
        return "w8a8"
    return None


_VISION_ONLY_COVERAGE_GAPS = frozenset({
    VISION_BACKBONE_ONLY_GAP,
    "vision_window_attention:full_attention_proxy",
})


def _omits_vision_backbone(model: ModelSpec) -> bool:
    return VISION_BACKBONE_ONLY_GAP in model.coverage.unmodeled_features


def _has_vision_only_coverage_gap(model: ModelSpec) -> bool:
    return any(item in _VISION_ONLY_COVERAGE_GAPS for item in model.coverage.unmodeled_features)


def validate_plane1_executable_model(
    model: ModelSpec, *, language_model_only: bool = False, has_visual_media: bool = False,
    infer_text_scope: bool = False, effective_quant_class: str | None = None,
    allow_unmerged_shipping: bool = False,
) -> None:
    """Validate shipping model structure after effective quantization selection."""
    facts = dict(model.catalog_facts)
    architectures = _declared_architectures(facts.get("architectures"))
    source_type = model.source_model_type
    model_types = _declared_architectures(facts.get("declared_model_types")) + tuple(
        value for value in (facts.get("model_type"), source_type)
        if isinstance(value, str) and value
    )
    declared_profile = facts.get("profile")
    profile = declared_profile if isinstance(declared_profile, str) else ""
    if model.is_standalone_draft or profile in _DRAFT_PROFILES:
        raise ModelingError(f"model_standalone_draft_unsupported:{model.name}")
    if architectures or model_types:
        if not architectures and profile == "diffusion_dit":
            model_types = (*model_types, "dit_video")
        profile = _profile_for_identity(architectures, model_types)
    if profile in _UNMERGED_SHIPPING_PROFILES and not allow_unmerged_shipping:
        raise ModelingError(f"model_shipping_architecture_unmerged:{profile}")
    use_cla = facts.get("use_cla") is True or model.use_cla
    active_cla = use_cla and (
        profile == "hunyuan_dense_v1"
        or any(_identity_profile(name) == "hunyuan_dense_v1" for name in (*architectures, *model_types))
    )
    if profile in _DRAFT_PROFILES or active_cla:
        raise ModelingError(f"model_standalone_draft_unsupported:{model.name}")
    language_model_only = language_model_only or model.language_model_only
    if language_model_only and has_visual_media:
        raise ModelingError(f"model_language_only_rejects_visual_media:{model.name}")
    omitted_vision = _omits_vision_backbone(model)
    language_model_only |= infer_text_scope and not has_visual_media and _has_vision_only_coverage_gap(model)
    if not language_model_only and (omitted_vision or (
        (facts.get("vision_declared") or facts.get("vision_present") or has_visual_media
         or model.domain == "vlm")
        and not model.vision.present
    )):
        raise ModelingError(f"model_vision_unmodeled:{model.name}")
    structural = _with_language_model_scope(model, language_model_only) if language_model_only else model
    unmerged_gap = f"model_shipping_architecture_unmerged:{profile}"
    allow_unmerged_only = (
        allow_unmerged_shipping
        and profile in _UNMERGED_SHIPPING_PROFILES
        and structural.coverage.unmodeled_features == (unmerged_gap,)
        and not structural.coverage.degraded_submodules
        and not structural.coverage.coverage_gaps
    )
    coverage = structural.coverage.status
    if coverage != "complete" and not allow_unmerged_only:
        raise ModelingError(f"model_coverage_incomplete:{coverage}:{model.name}")
    gap_fields = (
        ("unmodeled_features", () if allow_unmerged_only else structural.coverage.unmodeled_features),
        ("degraded_submodules", structural.coverage.degraded_submodules),
        ("coverage_gaps", structural.coverage.coverage_gaps),
    )
    for field_name, items in gap_fields:
        fact_items = () if (allow_unmerged_only and field_name == "unmodeled_features") else facts.get(field_name)
        if items or fact_items:
            raise ModelingError(f"model_structure_gap:{field_name}:{model.name}")
    if not isinstance(profile, str) or profile not in _MODEL_PROFILES:
        raise ModelingError(f"model_architecture_unrecognized:{profile or model.name}")
    _validate_plane1_quantization(model, effective_quant_class)


def _validate_plane1_quantization(model: ModelSpec, effective_quant_class: str | None) -> None:
    from mindie_agent.sim.catalog.checkpoint_reader import _SUPPORTED_HF_QUANT_METHODS

    quant = model.quant.value if model.quant.present else None
    methods: list[str] = []
    if model.lowering_hints.quant_method:
        methods.append(model.lowering_hints.quant_method)
    if model.lowering_hints.declared_quant_method:
        methods.append(model.lowering_hints.declared_quant_method)
    if quant is not None:
        source_method = next((val for key, val in quant.source if key == "quant_method"), "")
        if source_method and source_method.casefold() != "float":
            methods.append(source_method)
    for value in methods:
        method = str(value).strip().casefold()
        if (method and method not in _SUPPORTED_HF_QUANT_METHODS - {"awq", "gptq"}
                and not is_supported_effective_quant_class(method)):
            raise ModelingError(f"model_quant_method_unsupported:{method}")
    tags = [model.quantization, *_collect_quant_formats(model)]
    if quant is not None:
        tags.extend((quant.name, model.weight_dtype))
    for tag in tags:
        label = tag.strip().casefold()
        if label.startswith("w4a16") or label.endswith("_proxy") or (
            "+" in label and not is_supported_effective_quant_class(label)
        ):
            raise ModelingError(f"model_effective_quant_unsupported:{label}")
    preset = canonical_quant_preset_key(quant)
    if preset is None:
        weight = quant.weight_format if quant is not None else model.weight_dtype
        if quant is None or _qspec_weight_formats(quant) <= _UNQUANTIZED_QUANT_TOKENS:
            preset = _CANONICAL_NATIVE_QUANT_DTYPES.get(weight) or weight
    selected = effective_quant_class if effective_quant_class is not None else preset
    if selected is None or not is_supported_effective_quant_class(selected):
        raise ModelingError(f"model_effective_quant_unsupported:{selected or model.quantization}")
    if quant is not None and (preset is None or not is_supported_effective_quant_class(preset)):
        raise ModelingError(f"model_effective_quant_unsupported:{preset or quant.name}")


_CANONICAL_NATIVE_QUANT_DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


_QUANT_FORMAT_VALUE_KEYS = frozenset({
    "weight_format",
    "activation_format",
    "expert_weight_format",
    "output_format",
    "kv_dtype",
    "index_dtype",
    "scale_format",
    "activation_scale_format",
})


def _as_key_value_pairs(obj: _QuantOverrideValue) -> tuple[tuple[str, _QuantOverrideValue], ...] | None:
    if isinstance(obj, Mapping):
        return tuple((str(k), v) for k, v in obj.items())
    if not isinstance(obj, (tuple, list)) or not obj:
        return None
    pairs: list[tuple[str, _QuantOverrideValue]] = []
    for item in obj:
        if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], (str, int)):
            return None
        pairs.append((str(item[0]), item[1]))
    return tuple(pairs)


def _collect_category_override_formats(entries: _QuantOverrideValue, formats: list[str]) -> None:
    pairs = _as_key_value_pairs(entries)
    if pairs is None:
        return
    for _cat, spec in pairs:
        if isinstance(spec, str):
            val = spec.strip().lower()
            if val:
                formats.append(val)
            continue
        sub_pairs = _as_key_value_pairs(spec)
        if sub_pairs is None:
            continue
        for key, value in sub_pairs:
            if key in _QUANT_FORMAT_VALUE_KEYS and isinstance(value, str):
                text = value.strip().lower()
                if text:
                    formats.append(text)


def _collect_layer_override_formats(obj: _QuantOverrideValue, formats: list[str]) -> None:
    pairs = _as_key_value_pairs(obj)
    if pairs is None:
        if isinstance(obj, str) and (text := obj.strip().lower()):
            formats.append(text)
        return
    for key, val in pairs:
        if key == "category_overrides":
            _collect_category_override_formats(val, formats)
            continue
        match val:
            case str():
                if (key in _QUANT_FORMAT_VALUE_KEYS or key.isdigit()) and (text := val.strip().lower()):
                    formats.append(text)
            case Mapping() | tuple() | list():
                _collect_layer_override_formats(val, formats)


def _collect_quant_formats(spec: ModelSpec) -> tuple[str, ...]:
    """Collect every declared weight, activation, KV, index, category, and per-layer format."""
    formats: list[str] = []
    if spec.quant.present:
        q = spec.quant.value
        for fmt in (
            q.weight_format,
            q.activation_format,
            q.expert_weight_format,
            q.output_format,
            q.kv_dtype,
            q.index_dtype,
            q.scale_format,
            q.activation_scale_format,
        ):
            val = str(fmt or "").strip().lower()
            if val:
                formats.append(val)
        _collect_category_override_formats(q.category_overrides, formats)
        _collect_layer_override_formats(q.layer_quant_overrides, formats)
    spec_kv = str(spec.kv_dtype or "").strip().lower()
    if spec_kv:
        formats.append(spec_kv)
    return tuple(formats)


def stage_e_quant_class(model: ModelSpec) -> str:
    quant = model.quant.value if model.quant.present else None
    declared = model.quantization.strip().casefold()
    if declared.startswith("w4a16") or declared.endswith("_proxy") or declared in {"auto", "auto_va"}:
        return declared
    if "+" in declared and is_supported_effective_quant_class(declared):
        return declared
    if preset := canonical_quant_preset_key(quant):
        return declared if is_supported_effective_quant_class(declared) else preset
    weight = quant.weight_format if quant is not None else model.weight_dtype
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(weight) or weight
