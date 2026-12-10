# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Select declared draft geometry.

[Role] Separate optional draft structure from target model structure.
[Invariants] Selection never depends on a model name or measured duration.
[Timeouts & Locks] Pure computation.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TypedDict

from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonValue,
    decode_slot,
    is_wire_null,
    wire_array,
    wire_integer,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, OverrideFields, QuantSpec

from .draft_spec import (
    draft_compatible_with_spec_method,
)
from .draft_spec import (
    optional_draft_spec as _optional_draft_spec,
)

ZERO_EXPERTS = 0
FLOAT_WEIGHT_FORMATS = frozenset({"bf16", "fp16", "fp32", "bfloat16", "float16", "float32"})
BLOCK_DRAFT_METHODS = frozenset({"dspark", "dflash", "dflash2"})


class DraftCompanionFields(TypedDict, total=False):
    architecture: str
    sliding_window_non_causal: bool
    sample_from_anchor: Slot[bool]
    markov_head_type: str
    confidence_head_with_markov: Slot[bool]
    aux_hidden_state_layer_ids: tuple[int, ...]
    kv_dtype: str
    feature_projection_replicated: bool
    embedding_owned_on_pp: bool
    checkpoint_repo: str
    target_hidden_size: int


def draft_config_bool(value: JsonValue, reason: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(reason)
    return value


def draft_companion_fields(raw: Mapping[str, JsonValue]) -> DraftCompanionFields:
    entries = tuple(raw.items())

    def text(key: str) -> str:
        value = raw[key]
        if not isinstance(value, str):
            raise ModelingError(f"draftspec_{key}_invalid")
        return value

    def flag(key: str) -> bool:
        return draft_config_bool(raw[key], f"draftspec_{key}_invalid")

    def optional_flag(key: str) -> Slot[bool]:
        return decode_slot(declared_field(entries, key).value_or(JsonNull.NULL),
                           draft_config_bool, f"draftspec_{key}_invalid")

    fields: DraftCompanionFields = {
        "sample_from_anchor": optional_flag("sample_from_anchor"),
        "confidence_head_with_markov": optional_flag("confidence_head_with_markov"),
    }
    if "architecture" in raw:
        fields["architecture"] = text("architecture")
    if "markov_head_type" in raw:
        fields["markov_head_type"] = text("markov_head_type")
    if "kv_dtype" in raw:
        fields["kv_dtype"] = text("kv_dtype")
    if "checkpoint_repo" in raw:
        fields["checkpoint_repo"] = text("checkpoint_repo")
    if "sliding_window_non_causal" in raw:
        fields["sliding_window_non_causal"] = flag("sliding_window_non_causal")
    if "feature_projection_replicated" in raw:
        fields["feature_projection_replicated"] = flag("feature_projection_replicated")
    if "embedding_owned_on_pp" in raw:
        fields["embedding_owned_on_pp"] = flag("embedding_owned_on_pp")
    ids = declared_field(entries, "aux_hidden_state_layer_ids").value_or(JsonNull.NULL)
    if not is_wire_null(ids):
        reason = "draftspec_aux_hidden_state_layer_ids_invalid"
        fields["aux_hidden_state_layer_ids"] = tuple(wire_integer(item, reason) for item in wire_array(ids, reason))
    target_width = declared_field(entries, "target_hidden_size").value_or(JsonNull.NULL)
    if not is_wire_null(target_width):
        fields["target_hidden_size"] = wire_integer(target_width, "draftspec_target_hidden_size_invalid")
    return fields


def declared_draft_for_method(model: ModelSpec, method: str) -> Slot[DraftSpec]:
    if not model.auxiliary.present or model.auxiliary.value.standalone_draft:
        return EMPTY_SLOT
    aux = model.auxiliary.value
    candidates = (aux.dspark, aux.mtp) if method in BLOCK_DRAFT_METHODS else (aux.mtp,)
    for candidate in candidates:
        if candidate.present:
            draft = candidate.value
            if not draft.is_synthetic and draft_compatible_with_spec_method(draft, method):
                draft.validate()
                return candidate
    return EMPTY_SLOT


def optional_draft_spec(model: ModelSpec, kind: str) -> DraftSpec:
    return _optional_draft_spec(model, "dspark" if kind in BLOCK_DRAFT_METHODS else kind)


def _draft_layer_quant_overrides(model: ModelSpec, quant: QuantSpec, draft: DraftSpec) -> OverrideFields:
    """Keep only draft-scoped ``native_layers``/``draft_layers`` overrides matching declared draft plans."""
    if not quant.layer_quant_overrides:
        return ()
    draft_native_ids = {
        str(plan.native_layer_id)
        for plan in draft.layer_plans
        if plan.scope == "draft" and plan.native_layer_id >= 0
    }
    if not draft_native_ids:
        return ()
    target_native_ids = {
        str(plan.native_layer_id)
        for plan in model.layer_plans
        if plan.scope != "draft" and plan.native_layer_id >= 0
    }
    raw = quant.layer_quant_overrides_dict()
    kept = []
    for bucket in ("native_layers", "draft_layers"):
        bucket_map = raw.get(bucket)
        if not isinstance(bucket_map, dict):
            continue
        allowed_ids = (
            draft_native_ids - target_native_ids
            if bucket == "native_layers"
            else draft_native_ids
        )
        matched = {
            str(k): v
            for k, v in bucket_map.items()
            if k in allowed_ids and not is_wire_null(v)
        }
        if matched:
            kept.append((bucket, freeze_json_pairs(matched)))
    return tuple(sorted(kept))


def _draft_scoped_overrides(quant: QuantSpec, draft: DraftSpec) -> tuple[tuple[str, OverrideFields], ...]:
    """Extract only overrides explicitly scoped to this draft, never target roles."""
    prefix = f"{draft.weight_category}."
    kept = []
    for key, raw in quant.category_overrides:
        fields = dict(raw)
        if key.startswith(prefix) or (
            key == "dspark_routed_expert"
            and draft.kind in {"dspark", "mtp_dspark", "standalone_draft"}
            and str(fields.get("weight_format", "")).strip().lower() not in {"", *FLOAT_WEIGHT_FORMATS}
        ):
            kept.append((key, raw))
    return tuple(kept)


def _draft_declared_native_dtype(model: ModelSpec, draft: DraftSpec, quant: QuantSpec) -> str:
    raw = str(
        draft.activation_dtype
        or quant.native_format
        or model.activation_dtype
        or ""
    ).strip().lower()
    if raw not in FLOAT_WEIGHT_FORMATS:
        raise ModelingError(f"draft_native_dtype_missing_or_invalid:{raw!r}")
    return raw


def _draft_declared_kv_dtype(draft: DraftSpec, *, fallback: str) -> str:
    raw = draft.kv_dtype.strip().lower()
    if not raw:
        return fallback
    return parse_dtype_code(raw).value


def draft_quant(model: ModelSpec, draft: DraftSpec) -> QuantSpec:
    """Use the draft's declared representation in both work and residency.

    An explicitly all-FLOAT draft clears inherited target expert formats AND
    target role overrides so draft graphs and weights never inherit target
    quantization onto native float MTP/DSpark blocks. Preserves declared native
    float activation formats (``fp16`` / ``bf16`` / ``fp32``) and declared
    draft ``kv_dtype`` without silent BF16 coercion.
    """
    if not model.quant.present:
        raise ModelingError("draft_quant_requires_model_quant")
    quant = model.quant.value
    from .cache_traits import independent_draft
    is_independent = independent_draft(draft)
    if is_independent and not draft.weight_category:
        native = _draft_declared_native_dtype(model, draft, quant)
        kv_dtype = _draft_declared_kv_dtype(draft, fallback=native)
        return replace(
            quant,
            weight_format=native,
            expert_weight_format=native,
            activation_format=native,
            kv_dtype=kv_dtype,
            native_format=native,
            activation_group_size=0,
            activation_scale_format="",
            activation_scale_pack=1,
            scale_format="",
            scale_bytes=0.0,
            output_format="",
            category_overrides=(),
            layer_quant_overrides=(),
            expert_quant_count=0,
            expert_quant_overrides=(),
        )
    if not draft.weight_category:
        draft_layer_ov = _draft_layer_quant_overrides(model, quant, draft)
        kv_dt = _draft_declared_kv_dtype(draft, fallback=str(quant.kv_dtype))
        if quant.layer_quant_overrides or kv_dt != quant.kv_dtype:
            return replace(
                quant,
                kv_dtype=kv_dt,
                layer_quant_overrides=draft_layer_ov or () if quant.layer_quant_overrides else quant.layer_quant_overrides,
            )
        return quant
    fmt = str(quant.format_for(draft.weight_category)).strip().lower()
    if fmt in FLOAT_WEIGHT_FORMATS:
        draft_overrides = _draft_scoped_overrides(quant, draft)
        has_quantized_draft_override = any(
            str(next((value for key, value in reversed(fields) if key == "weight_format"), "")).strip().lower() not in {"", *FLOAT_WEIGHT_FORMATS}
            for _, fields in draft_overrides
        )
        if not has_quantized_draft_override:
            native_kv = _draft_declared_kv_dtype(
                draft,
                fallback=(
                    _draft_declared_native_dtype(model, draft, quant)
                    if is_independent and draft.context_projection_mode == "fused_kv_bank"
                    else str(quant.kv_dtype)
                ),
            )
            return replace(
                quant,
                weight_format=fmt,
                expert_weight_format=fmt,
                activation_format=fmt,
                kv_dtype=native_kv,
                activation_group_size=0,
                activation_scale_format="",
                activation_scale_pack=1,
                scale_format="",
                scale_bytes=0.0,
                output_format="",
                category_overrides=draft_overrides,
                layer_quant_overrides=(),
                expert_quant_count=0,
                expert_quant_overrides=(),
            )
    expert_fmt = quant.expert_weight_format if draft.num_experts > ZERO_EXPERTS else fmt
    act_fmt = fmt if fmt in FLOAT_WEIGHT_FORMATS else quant.activation_format
    kv_dt = _draft_declared_kv_dtype(
        draft,
        fallback=(
            _draft_declared_native_dtype(model, draft, quant)
            if is_independent and draft.context_projection_mode == "fused_kv_bank"
            else str(quant.kv_dtype)
        ),
    )
    draft_layer_ov = _draft_layer_quant_overrides(model, quant, draft)
    return replace(
        quant,
        weight_format=fmt,
        expert_weight_format=expert_fmt,
        activation_format=act_fmt,
        kv_dtype=kv_dt,
        layer_quant_overrides=draft_layer_ov or (),
    )


def declare_native_auxiliary_plans(model: ModelSpec) -> ModelSpec:
    """Attach explicit native auxiliary plans once, at model-load time.

    Every supported adapter declares its auxiliary blocks as ordinary
    ``LayerPlan`` objects here.  Geometry, weight residency and execution then
    consume the declared plans; nothing re-derives a donor per proposal and no
    last-layer synthesis is permitted downstream.
    """
    if not model.auxiliary.present:
        return model
    from .draft_geometry import native_draft_layer_plans

    def with_layer_plans(spec: Slot[DraftSpec]) -> Slot[DraftSpec]:
        if not spec.present or spec.value.layer_plans:
            return spec
        return Slot.of(replace(spec.value, layer_plans=native_draft_layer_plans(model, spec.value)))

    aux = model.auxiliary.value
    mtp = with_layer_plans(aux.mtp)
    dspark = with_layer_plans(aux.dspark)
    if mtp is aux.mtp and dspark is aux.dspark:
        return model
    return replace(model, auxiliary=Slot.of(replace(aux, mtp=mtp, dspark=dspark)))
