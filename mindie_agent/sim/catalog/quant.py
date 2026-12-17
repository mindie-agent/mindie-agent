# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog quantization-plan adapters for the nine config families.

[Role]
  Translate native quantization configs into explicit weight/activation/expert
  formats, block shapes, scale dtypes and unquantized exclusions.

[Invariants]
  * Source checkpoint format and runtime residency are separate.
  * FP8 block scales and FP4 group32 scales retain their native dtypes.
  * No global activation dtype is inferred from a quantization method.

[Timeouts & Locks]
  Pure mapping reads.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.catalog.config import config_mapping, config_sequence
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonValue
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    is_wire_null,
    wire_integer,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    _CATEGORY_OVERRIDE_ALLOWED,
    OverrideFields,
    QuantSpec,
    _normalize_override_fields,
    _quant_changes,
    _serialize_category_fields,
    category_overrides_from_mapping,
    merge_source,
)

BF16_SCALE_BYTES = 2.0
FP32_SCALE_BYTES = 4.0


_LAYER_QUANT_OVERRIDE_FIELDS = (
    "weight_format", "activation_format", "expert_weight_format",
    "kv_dtype", "index_dtype", "index_scale_dtype", "scale_format",
    "scale_bytes", "weight_block", "expert_block",
    "activation_group_size", "activation_scale_format",
    "activation_scale_pack", "output_format", "native_format",
    "expert_quant_count", "expert_quant_overrides",
)


def merge_layer_quant_override(base: QuantSpec, raw: JsonValue | QuantSpec) -> QuantSpec:
    """Apply one per-layer quant override onto the base quantization contract."""
    if isinstance(raw, QuantSpec):
        return raw
    if not isinstance(raw, dict):
        return base
    updates = {field: raw[field] for field in _LAYER_QUANT_OVERRIDE_FIELDS
               if field in raw and not is_wire_null(raw[field])}
    exclusions = base.exclusions
    extra = raw.get("exclusions", JsonNull.NULL)
    if not is_wire_null(extra):
        exclusions = tuple(dict.fromkeys((*exclusions, *(
            str(item) for item in config_sequence(extra, "quant_exclusions")
        )), False))
    categories: JsonObject = {name: _serialize_category_fields(fields) for name, fields in base.category_overrides}
    for name, fields in config_mapping(raw.get("category_overrides", JsonNull.NULL)).items():
        categories[name] = {**config_mapping(categories.get(name, JsonNull.NULL)),
                            **config_mapping(fields)}

    def text_field(name: str, default: str) -> str:
        value = updates.get(name, default)
        if not isinstance(value, str):
            raise ModelingError(f"quant_{name}_invalid")
        return value

    changes = _quant_changes(updates)
    changes["exclusions"] = exclusions
    changes["expert_weight_format"] = text_field("expert_weight_format", base.expert_weight_format)
    return replace(
        base, **changes,
        category_overrides=tuple((name, _normalize_override_fields(fields, _CATEGORY_OVERRIDE_ALLOWED))
                                 for name, fields in sorted(categories.items())),
        kv_dtype=text_field("kv_dtype", base.kv_dtype),
        index_dtype=text_field("index_dtype", base.index_dtype),
        index_scale_dtype=text_field("index_scale_dtype", base.index_scale_dtype),
        native_format=text_field("native_format", base.native_format),
    )


def lookup_layer_quant_override(
    overrides: Mapping[str, JsonValue], plan: LayerPlan,
) -> LookupResult[JsonValue]:
    """Resolve one per-layer override entry from logical or native layer IDs."""
    layers = overrides.get("layers")
    logical = layers if isinstance(layers, dict) else overrides
    raw = logical.get(str(plan.index), JsonNull.NULL)
    if not is_wire_null(raw):
        return LookupResult.hit(raw)
    native = config_mapping(overrides.get("native_layers", JsonNull.NULL))
    if plan.native_layer_id >= 0:
        raw = native.get(str(plan.native_layer_id), JsonNull.NULL)
        if not is_wire_null(raw):
            return LookupResult.hit(raw)
    return LookupResult.miss()


def apply_layer_quant_override(quant: QuantSpec, plan: LayerPlan) -> QuantSpec:
    """Merge any matching ``quant.layer_quant_overrides`` entry for ``plan``."""
    if not quant.layer_quant_overrides:
        return quant
    ov_dict = quant.layer_quant_overrides_dict()
    matched = lookup_layer_quant_override(ov_dict, plan)
    return merge_layer_quant_override(quant, matched.value) if matched.found else quant


_PER_CHANNEL_BLOCK = (1, 1)
_V41_W8A8_EXCLUSIONS = ("mla.o_b",)
_V41_W4A8_EXCLUSIONS = ("mla.q_a", "mla.kv_a", "mla.o_a", "mla.o_b", "indexer.wk")
_V41_W4A8_W8A8_ROLES = ("shared_expert", "mla.q_b", "indexer.wq")


def _is_v41_body_layer_plan(plan: LayerPlan) -> bool:
    """Structural predicate for DeepSeek-V4.1 body layers (zero model-name branching)."""
    return (
        plan.scope == "body"
        and plan.attention == "mla"
        and plan.mla_variant == "latent_mqa"
        and plan.cache_kind == "window_compressed"
        and plan.index_source_status == "exact_config_source_ids"
    )


def projection_quant(quant: QuantSpec, plan: LayerPlan) -> QuantSpec:
    """Resolve per-layer native projection defaults before explicit roles.

    A global quantization preset describes the default representation. Native
    source modules may opt out; user parent and child category declarations
    still win. This same record is used by execution and resident weights.
    """
    if quant.layer_quant_overrides:
        quant = apply_layer_quant_override(quant, plan)
    defaults: dict[str, dict[str, FrozenJsonValue]] = {}
    if plan.attention == "mla":
        # Historically the index weighting projection stayed native while
        # index Q/K may be quantized. Give that matrix its own override role.
        defaults["indexer.weights"] = {
            "weight_format": quant.native_format,
            "activation_format": quant.native_format,
        }
    if plan.attention == "gdn" and plan.hyper_connections and quant.name.upper() in {"W8A8_MXFP8", "MXFP8"}:
        defaults["gdn"] = {
            "weight_format": quant.native_format,
            "activation_format": quant.native_format,
        }
    if _is_v41_body_layer_plan(plan):
        native_fields: dict[str, FrozenJsonValue] = {
            "weight_format": quant.native_format,
            "activation_format": quant.native_format,
        }
        # Upstream vllm_ascend/models/deepseek_v41/model.py:354-359 constructs
        # engram.wkv as an unquantized BF16 nn.Linear.
        defaults["engram_gate"] = dict(native_fields)
        if quant.activation_format == "int8" and quant.weight_format in {"int8", "int4"}:
            for category in (_V41_W4A8_EXCLUSIONS if quant.weight_format == "int4" else _V41_W8A8_EXCLUSIONS):
                defaults[category] = dict(native_fields)
            if quant.weight_format == "int4":
                w8a8_fields: dict[str, FrozenJsonValue] = {
                    "weight_format": "int8",
                    "activation_format": "int8",
                    "weight_block": _PER_CHANNEL_BLOCK,
                    "scale_format": "fp32",
                    "scale_bytes": FP32_SCALE_BYTES,
                    "activation_scale_format": "fp32",
                    "runtime_weight_scale_format": quant.native_format,
                    "runtime_weight_scale_bytes": dtype_bytes(quant.native_format),
                    "runtime_activation_scale_format": "fp32",
                    "runtime_int8_weight_metadata": "scale_only",
                }
                for category in _V41_W4A8_W8A8_ROLES:
                    defaults[category] = dict(w8a8_fields)
    if plan.projection_dtype:
        fields: dict[str, FrozenJsonValue] = {"weight_format": plan.projection_dtype,
                  "activation_format": plan.projection_dtype}
        defaults[plan.attention] = fields
        if plan.attention == "mla":
            defaults["indexer_fp8"] = fields
    if plan.index_kpool > 1 and plan.attention != "gqa":
        # The retained analytic fallback casts hidden once and keeps its own
        # FP32 K/gate copies.  ``indexer.weights`` is deliberately *not* in
        # this set: the checkpoint stores BF16 head weights and both the native
        # CANN callers and the generic projection consume them directly, so a
        # synthesised ``_prepared_fp32`` copy would be a fabricated parameter.
        for category in ("indexer.pool_projection", "indexer.pool_gate"):
            defaults[category] = {"weight_format": "fp32", "activation_format": "fp32"}
    explicit = {key: dict(value) for key, value in quant.category_overrides}
    # Apply explicit ancestors after *all* source defaults: an explicit
    # indexer parent must override the native indexer.weights child default.
    merged: dict[str, OverrideFields] = {}
    for category in defaults.keys() | explicit.keys():
        values = dict(defaults.get(category, {}))
        names = category.split(".")
        for i in range(len(names)):
            values.update(explicit.get(".".join(names[:i + 1]), {}))
        merged[category] = tuple(sorted(values.items()))
    return replace(quant, category_overrides=tuple(sorted(merged.items()))) if merged else quant


#: Routed MXFP4 experts keep the 32-element group regardless of the plain
#: linear weight block (128 for V4, 32 for V4.1).
MX_EXPERT_BLOCK = 32
MX_EXPERT_SCALE_PACK = 2
LONG_CONTEXT_KV_QUANT_THRESHOLD = 32768
_STANDARD_MXFP4_EXCLUSIONS: tuple[str, ...] = (
    "mtp", "norm", "router", "lm_head", "embedding", "mhc", "attn_res_proj",
    "compressor", "engram_gate", "vision", "projector", "conv_weight_f32", "conv_weight_bf16",
)
_STANDARD_MXFP8_EXCLUSIONS: tuple[str, ...] = _STANDARD_MXFP4_EXCLUSIONS
_MXFP4_ROUTED_ACTIVATION = _normalize_override_fields({
    "activation_format": "fp8_e4m3",
    "activation_group_size": MX_EXPERT_BLOCK,
    "activation_scale_format": "fp8_e8m0",
    "activation_scale_pack": MX_EXPERT_SCALE_PACK,
}, _CATEGORY_OVERRIDE_ALLOWED)
_MXFP4_ROUTED_OVERRIDES = (
    ("dspark_routed_expert", _MXFP4_ROUTED_ACTIVATION),
    ("routed_expert", _MXFP4_ROUTED_ACTIVATION),
)
_MXFP8_LINEAR_OVERRIDE = tuple(sorted((
    *_MXFP4_ROUTED_ACTIVATION,
    *_normalize_override_fields({
        "weight_format": "fp8_e4m3",
        "weight_block": [1, MX_EXPERT_BLOCK],
        "expert_block": MX_EXPERT_BLOCK,
        "scale_format": "fp8_e8m0",
        "scale_bytes": 1.0,
    }, _CATEGORY_OVERRIDE_ALLOWED),
)))
_MXFP8_LINEAR_MXFP4_EXPERTS = (
    _MXFP4_ROUTED_OVERRIDES[0],
    ("latent_moe", _MXFP8_LINEAR_OVERRIDE),
    _MXFP4_ROUTED_OVERRIDES[1],
)


_DEEPSEEK_EXPERT_FORMAT_MAP: Mapping[str, str] = MappingProxyType({
    "fp4": "mxfp4", "mxfp4": "mxfp4", "fp4_e2m1": "mxfp4",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "fp8_e5m2": "fp8_e5m2",
    "bf16": "bf16", "bfloat16": "bf16",
    "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32",
})


def _quant_deepseek(c: Mapping[str, JsonValue], *, v41: bool) -> QuantSpec:
    q = config_mapping(c.get("quantization_config", JsonNull.NULL))
    raw_block = q.get("weight_block_size", [32, 32] if v41 else [128, 128])
    block_values = config_sequence(raw_block, "weight_block_size")
    block = (wire_integer(block_values[0], "weight_block_size"), wire_integer(block_values[1], "weight_block_size"))
    scale_fmt = str(q.get("scale_fmt", "ue8m0")).lower()
    scale_bytes = 1.0 if "e8m0" in scale_fmt else FP32_SCALE_BYTES
    raw_expert = str(q.get("expert_dtype") or c.get("expert_dtype") or "fp4").strip().lower()
    expert_fmt = _DEEPSEEK_EXPERT_FORMAT_MAP.get(raw_expert, raw_expert)
    is_mxfp4_experts = expert_fmt == "mxfp4"
    if is_mxfp4_experts:
        name = "fp8_dynamic+mxfp4_experts"
        expert_block = MX_EXPERT_BLOCK
        category_overrides: tuple[tuple[str, OverrideFields], ...] = () if v41 else _MXFP4_ROUTED_OVERRIDES
        notes = (
            "ordinary linears use FP8 weights with the declared block scales; "
            "routed experts use FP4 group32 with E8M0 scales",
            "activation_scheme=dynamic is a kernel path, not a global model dtype",
        )
    else:
        name = (
            "fp8_dynamic"
            if expert_fmt in {"fp8_e4m3", "fp8_e5m2"}
            else f"fp8_dynamic+{expert_fmt}_experts"
        )
        expert_block = block[1]
        category_overrides = category_overrides_from_mapping({
            "routed_expert": {"activation_format": expert_fmt},
            "dspark_routed_expert": {"activation_format": expert_fmt},
        }) if expert_fmt in {"bf16", "fp16", "fp32"} else ()
        notes = (
            f"ordinary linears use FP8 weights with the declared block scales; "
            f"routed experts use declared {expert_fmt}",
            "activation_scheme=dynamic is a kernel path, not a global model dtype",
        )
    return QuantSpec(
        name=name,
        weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        expert_weight_format=expert_fmt,
        weight_block=block, expert_block=expert_block,
        scale_format="fp8_e8m0" if scale_bytes == 1 else "fp32",
        scale_bytes=scale_bytes, kv_dtype="bf16",
        activation_group_size=block[1],
        activation_scale_format="fp8_e8m0" if scale_bytes == 1 else "fp32",
        activation_scale_pack=MX_EXPERT_SCALE_PACK if scale_bytes == 1 else 1,
        index_dtype="int8", index_scale_dtype="fp16",
        category_overrides=category_overrides,
        # Upstream vllm_ascend/models/deepseek_v41/model.py:354-359 constructs
        # engram.wkv as an unquantized BF16 nn.Linear on both V4 and V4.1.
        exclusions=("router", "lm_head", "embedding", "norm", "mhc", "attn_res_proj",
                    "compressor", "engram_gate", "vision", "projector"),
        source=merge_source({"quant_method": q.get("quant_method", "fp8"),
                             "weight_block_size": str(block),
                             "scale_fmt": scale_fmt,
                             "expert_dtype": raw_expert}),
        notes=notes,
    )


def _quant_glm(c: Mapping[str, JsonValue]) -> QuantSpec:
    q = config_mapping(c.get("quantization_config", JsonNull.NULL))
    if not q:
        # The A5 Flash release is served as the dequantised BF16 checkpoint:
        # the serve log reports no quantization signature and the 642.65 GB
        # shard set is exactly two bytes per logical parameter.
        return _quant_bf16(c, name="bf16_glm")
    raw_block = q.get("weight_block_size", [128, 128])
    block_values = config_sequence(raw_block, "weight_block_size")
    block = (wire_integer(block_values[0], "weight_block_size"), wire_integer(block_values[1], "weight_block_size"))
    excludes = tuple(str(v) for v in config_sequence(q.get("modules_to_not_convert", JsonNull.NULL), "modules_to_not_convert"))
    return QuantSpec(
        name="fp8_dynamic",
        weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        expert_weight_format="fp8_e4m3",
        weight_block=block, expert_block=MX_EXPERT_BLOCK,
        scale_format="fp32", scale_bytes=FP32_SCALE_BYTES,
        activation_group_size=block[1], activation_scale_format="fp32",
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        exclusions=("router", "lm_head", "embedding", "norm", "mhc", "attn_res_proj",
                    "compressor", "vision", "projector")
        + (tuple("module:" + name for name in excludes) if excludes else ()),
        source=merge_source({"quant_method": q.get("quant_method", "fp8"),
                             "weight_block_size": str(block),
                             "module_exclusions": str(len(excludes))}),
        notes=("FP8 128x128 blocks use FP32 scales in this model",),
    )


def _quant_kimi(c: Mapping[str, JsonValue]) -> QuantSpec:
    q = config_mapping(c.get("quantization_config", JsonNull.NULL))
    return QuantSpec(
        name="mxfp4_routed_only",
        weight_format="bf16", activation_format="bf16",
        expert_weight_format="mxfp4",
        weight_block=(0, 0), expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0", scale_bytes=1.0,
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        category_overrides=_MXFP4_ROUTED_OVERRIDES,
        exclusions=("attn", "mla", "kda", "shared_expert", "dense_mlp",
                    "latent_moe", "attn_res_proj",
                    "router", "lm_head", "embedding", "norm", "mhc",
                    "vision", "projector", "conv_weight_f32"),
        source=merge_source({"quant_method": q.get("quant_method", "compressed-tensors"),
                             "format": q.get("format", "mxfp4-pack-quantized")}),
        notes=("MXFP4 group32 applies only to routed expert matrices with FP8 E4M3 "
               "activations and E8M0 microscales; attention/shared/dense/latent_moe/"
               "attn_res_proj/router/LM-head/vision stay BF16",),
    )


def _quant_mxfp8() -> QuantSpec:
    """Model-agnostic W8A8-MXFP8 preset (FP8 E4M3 weights/activations, E8M0 group-32 scales)."""
    return QuantSpec(
        name="W8A8_MXFP8",
        weight_format="fp8_e4m3",
        activation_format="fp8_e4m3",
        expert_weight_format="fp8_e4m3",
        weight_block=(1, MX_EXPERT_BLOCK),
        expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0",
        scale_bytes=1.0,
        activation_group_size=MX_EXPERT_BLOCK,
        activation_scale_format="fp8_e8m0",
        activation_scale_pack=MX_EXPERT_SCALE_PACK,
        kv_dtype="bf16",
        index_dtype="bf16",
        index_scale_dtype="none",
        exclusions=_STANDARD_MXFP8_EXCLUSIONS,
        source=merge_source({
            "quant_method": "mxfp8",
            "weight_block_size": "1x32",
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
        }),
        notes=(
            "Model-agnostic W8A8-MXFP8 preset (FP8 E4M3 weights/activations, E8M0 group-32 scales)",
            "Standard non-linear exclusions (norm, router, embedding, LM head, MTP, mHC, "
            "attn_res_proj, compressor, vision, projector, conv) stay native float",
        ),
    )



def _quant_w4a4_mxfp4(
    *, exclusions: tuple[str, ...] = _STANDARD_MXFP4_EXCLUSIONS,
) -> QuantSpec:
    return QuantSpec(
        name="W4A4_MXFP4", weight_format="mxfp4", activation_format="fp4_e2m1",
        expert_weight_format="mxfp4",
        weight_block=(1, MX_EXPERT_BLOCK),
        expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0", scale_bytes=1.0,
        activation_group_size=MX_EXPERT_BLOCK,
        activation_scale_format="fp8_e8m0",
        activation_scale_pack=MX_EXPERT_SCALE_PACK,
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        exclusions=exclusions,
        source=merge_source({
            "quant_method": "w4a4_mxfp4",
            "weight_block_size": "1x32",
            "scale_fmt": "ue8m0",
        }),
        notes=(
            "MXFP4 group32 weights and FP4 E2M1 activations with E8M0 microscales",
            "MTP, norms, router, embedding, LM head, mHC, attn_res_proj, vision and conv stay BF16/FP32",
        ),
    )


def _quant_mxfp4_all(
    *,
    exclusions: tuple[str, ...] = _STANDARD_MXFP4_EXCLUSIONS,
    category_overrides: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
) -> QuantSpec:
    return QuantSpec(
        name="MXFP4", weight_format="mxfp4", activation_format="fp8_e4m3",
        expert_weight_format="mxfp4",
        weight_block=(1, MX_EXPERT_BLOCK),
        expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0", scale_bytes=1.0,
        activation_group_size=MX_EXPERT_BLOCK,
        activation_scale_format="fp8_e8m0",
        activation_scale_pack=MX_EXPERT_SCALE_PACK,
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        category_overrides=category_overrides_from_mapping(category_overrides.value_or({})),
        exclusions=exclusions,
        source=merge_source({
            "quant_method": "mxfp4",
            "weight_block_size": "1x32",
            "scale_fmt": "ue8m0",
        }),
        notes=(
            "MXFP4 group32 weights with FP8 E4M3 activations and E8M0 microscales",
            "MTP, norms, router, embedding, LM head, mHC, vision and conv stay BF16/FP32",
        ),
    )


def _quant_w4a8_mxfp() -> QuantSpec:
    """MXFP8 linears + MXFP4 routed experts (matching Eco-Tech W4A8_MXFP checkpoints)."""
    return QuantSpec(
        name="W8A8_MXFP8+W4A8_MXFP",
        weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        expert_weight_format="mxfp4",
        weight_block=(1, MX_EXPERT_BLOCK),
        expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0", scale_bytes=1.0,
        activation_group_size=MX_EXPERT_BLOCK,
        activation_scale_format="fp8_e8m0",
        activation_scale_pack=MX_EXPERT_SCALE_PACK,
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        # Q-B and the index-query projection consume the same normalized
        # latent. Both use the requested linear recipe even when the base
        # checkpoint only quantizes routed experts.
        category_overrides=tuple(sorted((
            *_MXFP8_LINEAR_MXFP4_EXPERTS,
            ("mla.q_b", _MXFP8_LINEAR_OVERRIDE),
            ("indexer.wq", _MXFP8_LINEAR_OVERRIDE),
        ))),
        exclusions=_STANDARD_MXFP4_EXCLUSIONS,
        source=merge_source({
            "quant_method": "w4a8_mxfp",
            "weight_block_size": "1x32",
            "scale_fmt": "ue8m0",
        }),
        notes=(
            "MXFP8 group32 linears (including latent MoE) + MXFP4 group32 routed experts "
            "with FP8 E4M3 activations",
            "norm, router, embedding, LM head, MTP, mHC, attn_res_proj, vision and conv stay BF16/FP32",
        ),
    )


def _quant_mxfp8_mxfp4() -> QuantSpec:
    """QuaRot / msmodelslim Ascend A5 production mixed MXFP8 linear + MXFP4 expert recipe."""
    return QuantSpec(
        name="MXFP8_MXFP4",
        weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        expert_weight_format="mxfp4",
        weight_block=(1, MX_EXPERT_BLOCK),
        expert_block=MX_EXPERT_BLOCK,
        scale_format="fp8_e8m0", scale_bytes=1.0,
        activation_group_size=MX_EXPERT_BLOCK,
        activation_scale_format="fp8_e8m0",
        activation_scale_pack=MX_EXPERT_SCALE_PACK,
        kv_dtype="fp8_e4m3", index_dtype="fp8_e4m3", index_scale_dtype="fp8_e8m0",
        category_overrides=_MXFP8_LINEAR_MXFP4_EXPERTS,
        exclusions=_STANDARD_MXFP4_EXCLUSIONS,
        source=merge_source({
            "quant_method": "quarot_msmodelslim_mxfp8_mxfp4",
            "weight_block_size": "1x32",
            "scale_fmt": "ue8m0",
            "kv_cache_dtype": "fp8_e4m3",
        }),
        notes=(
            "Ascend A5 production quantization (QuaRot/msmodelslim): MXFP8 group32 on "
            "MLA/GQA/KDA/GDN/shared/dense/latent_moe linears + MXFP4 group32 on routed experts",
            "norm, router, embedding, LM head, MTP, mHC, attn_res_proj, vision and conv stay BF16/FP32",
        ),
    )


def resolve_auto_va_quant(
    model_spec: ModelSpec,
    hardware_sku: str,
    *,
    context_tokens: int = 0,
) -> tuple[str, str, str]:
    """Resolve chip-matched structural ``(weight_quant, kv_dtype, indexer_dtype)``.

    Direct cache writers and the two-plane MLA prolog use the model stream's
    dtype. Sparse MLA can use a quantizing cache writer. K-pool and
    window-compressed indexers retain their native dtype on A2/A3.
    """
    del context_tokens
    hw = normalize_hw_family(str(hardware_sku or ""))
    plans = tuple(model_spec.layer_plans or ())
    raw_native = str(
        model_spec.activation_dtype
        or model_spec.weight_dtype
        or ""
    ).strip().lower()
    if not raw_native:
        raise ModelingError("auto_quant_native_dtype_missing")
    is_moe = (
        int(model_spec.num_experts or 0) > 1
        or any(str(lp.ffn).lower() == "moe" for lp in plans)
    )
    has_kpool = any(int(lp.index_kpool or 1) > 1 for lp in plans)
    is_window_compressed = any(
        str(lp.cache_kind).lower() == "window_compressed"
        or str(lp.mla_variant).lower() == "latent_mqa"
        for lp in plans
    )
    has_direct_cache = any(
        lp.attention == "gqa"
        or (lp.attention == "mla" and not lp.mla_do_rope and lp.cache_kind == "dense")
        for lp in plans
    )
    has_indexed_mla = any(lp.attention == "mla" and lp.owns_index_k for lp in plans)
    has_quantized_kv_writer = not has_direct_cache and (has_indexed_mla or is_window_compressed)
    if hw == "a5":
        kv_dtype = "fp8_e4m3" if has_quantized_kv_writer else raw_native
        # QSA writes pooled GQA keys without conversion. Region CSA, identified
        # by its candidate-block geometry, can convert keys for its own cache.
        has_direct_pooled_index_writer = any(
            lp.attention == "gqa"
            and (lp.indexer or lp.owns_index_k)
            and lp.index_kpool_compress
            and lp.index_kpool > 1
            and not (
                lp.candidate_block_size == lp.index_kpool
                and lp.candidate_topk_blocks > 0
                and (lp.index_topk <= 0
                     or lp.candidate_topk_blocks * lp.candidate_block_size == lp.index_topk)
            )
            for lp in plans
        )
        idx_dtype = raw_native if has_direct_pooled_index_writer else "fp8_e4m3"
        return ("mxfp8_mxfp4" if is_moe else "mxfp8", kv_dtype, idx_dtype)
    if hw in {"a2", "a3"}:
        kv_dtype = "int8" if has_quantized_kv_writer and not is_window_compressed else raw_native
        idx_dtype = raw_native if (has_kpool or is_window_compressed) else "int8"
        return ("w4a8" if is_moe else "w8a8", kv_dtype, idx_dtype)
    return (raw_native, raw_native, raw_native)


QuantNumericFamily = Literal["float", "int", "fp8", "mxfp4", "mxfp8", "mxfp8_mxfp4"]
_INT4_BITS = 4
_INT8_BITS = 8
_FLOAT16_BITS = 16
_FP8_BLOCK = 128
_PACKED_INT_GROUP = 128
_RECIPE_AXES = re.compile(r"w([1-9][0-9]?)a([1-9][0-9]?)(?:c([1-9][0-9]?))?(?:_([a-z0-9]+))?")
_FLOAT_RECIPES = frozenset({"bf16", "fp16", "fp32"})

# These aliases describe named recipes whose geometry includes more than bit widths.
_RECIPE_ALIASES = MappingProxyType({
    "int8": "w8a8",
    "c8": "w8a8",
    "fp8_dynamic": "fp8",
    "w8a8_mxfp": "mxfp8",
    "w8a8_mxfp8": "mxfp8",
    "mxfp8+mxfp4": "mxfp8_mxfp4",
    "quarot_mxfp8_mxfp4": "mxfp8_mxfp4",
    "w4a8_mxfp4": "w4a8_mxfp",
    "mxfp4_w4a8": "w4a8_mxfp",
    "w8a8_mxfp8+w4a8_mxfp": "w4a8_mxfp",
    "w4a4_flatquant_dynamic": "w4a4",
})
QUANT_RECIPE_ALIASES = _RECIPE_ALIASES
_MX_RECIPES: Mapping[str, tuple[QuantNumericFamily, Callable[[], QuantSpec]]] = MappingProxyType({
    "mxfp8": ("mxfp8", _quant_mxfp8),
    "mxfp8_mxfp4": ("mxfp8_mxfp4", _quant_mxfp8_mxfp4),
    "w4a8_mxfp": ("mxfp8_mxfp4", _quant_w4a8_mxfp),
    "mxfp4": ("mxfp4", _quant_mxfp4_all),
    "w4a4_mxfp4": ("mxfp4", _quant_w4a4_mxfp4),
    "mxfp4_all": ("mxfp4", lambda: _quant_mxfp4_all(
        exclusions=(),
        category_overrides=Slot.of({"lm_head": {"weight_format": "bf16", "activation_format": "bf16"}}),
    )),
    "mxfp4_routed_only": ("mxfp4", lambda: _quant_kimi({})),
})

# Display examples and stable spellings for the catalog serialization and CLI.
# Parsing uses the grammar and the recipe's stack support.
QUANTIZATION_PRESETS = frozenset({
    *_FLOAT_RECIPES, *_RECIPE_ALIASES, *_MX_RECIPES,
    "w4a4", "w4a8", "w4a8_dynamic", "w4a8c8", "w4a16", "w8a16",
    "w8a8", "w8a8_dynamic", "w8a8_static", "w8a8_int8", "w8a8c8", "fp8",
    "w8a8-mxfp8", "w4a8-mxfp", "w4a8-mxfp4", "w4a4-mxfp4", "w4a8-int8",
})


@dataclass(frozen=True, slots=True)
class QuantRecipe:
    """Tensor representation declared by a recipe and its projection policy key."""

    spec: QuantSpec
    numeric_family: QuantNumericFamily
    projection_preset: str
    cache_bits: Slot[int] = EMPTY_SLOT

    @property
    def weight_dtype(self) -> str:
        return self.spec.weight_format

    @property
    def activation_dtype(self) -> str:
        return self.spec.activation_format

    @property
    def kv_dtype(self) -> str:
        return self.spec.kv_dtype

    @property
    def weight_bytes(self) -> float:
        return dtype_bytes(self.weight_dtype)

    @property
    def activation_bytes(self) -> float:
        return dtype_bytes(self.activation_dtype)

    @property
    def kv_bytes(self) -> float:
        return dtype_bytes(self.kv_dtype)


def _float_quant(dtype: str) -> QuantSpec:
    return QuantSpec(
        name=dtype, weight_format=dtype, activation_format=dtype, expert_weight_format=dtype,
        kv_dtype=dtype, index_dtype=dtype, index_scale_dtype="none", native_format=dtype,
        source=merge_source({"quantization": "none"}),
    )


def _fp8_quant() -> QuantSpec:
    return QuantSpec(
        name="fp8", weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        expert_weight_format="fp8_e4m3", weight_block=(_FP8_BLOCK, _FP8_BLOCK),
        expert_block=_FP8_BLOCK, scale_format="fp32", scale_bytes=FP32_SCALE_BYTES,
        activation_group_size=_FP8_BLOCK, activation_scale_format="fp32",
        kv_dtype="bf16", index_dtype="bf16", index_scale_dtype="none",
        exclusions=_STANDARD_MXFP4_EXCLUSIONS,
        source=merge_source({"quant_method": "fp8_dynamic"}),
    )


def _integer_recipe(
    widths: tuple[int, int], mode: str, native_dtype: str,
) -> LookupResult[QuantRecipe]:
    w, a = widths
    if (
        w not in {_INT4_BITS, _INT8_BITS}
        or a not in {_INT4_BITS, _INT8_BITS, _FLOAT16_BITS}
        or (a == _INT4_BITS and w != _INT4_BITS)
        or (mode == "static" and widths != (_INT8_BITS, _INT8_BITS))
        or (mode == "laos" and widths != (_INT4_BITS, _INT4_BITS))
        or mode not in {"", "static", "dynamic", "laos", "int8"}
    ):
        return LookupResult.miss()

    weight_only = a == _FLOAT16_BITS
    if weight_only and native_dtype not in {"bf16", "fp16"}:
        return LookupResult.miss()
    weight_dtype = f"int{w}"
    activation_dtype = native_dtype if weight_only else f"int{a}"
    base = f"w{w}a{a}"
    projection = base
    if mode == "static":
        projection = f"{base}_static"
    group = 1 if widths == (_INT8_BITS, _INT8_BITS) else _PACKED_INT_GROUP
    scale_dtype = native_dtype if weight_only else "fp32"
    name = base
    if a == _INT8_BITS:
        name = f"{base}_static" if mode == "static" else f"{base}_dynamic"
    per_channel = group == 1
    category_overrides: tuple[tuple[str, OverrideFields], ...] = ()
    if widths == (_INT4_BITS, _INT4_BITS) and mode in {"dynamic", "laos"}:
        w8_fields = _normalize_override_fields(
            {
                "weight_format": "int8",
                "activation_format": "int8",
                "weight_block": [1, 1],
                "output_format": native_dtype,
            },
            _CATEGORY_OVERRIDE_ALLOWED,
        )
        w4_fields = _normalize_override_fields(
            {
                "weight_format": "int4",
                "activation_format": "int4",
                "weight_block": [1, _PACKED_INT_GROUP],
                "output_format": "fp16",
            },
            _CATEGORY_OVERRIDE_ALLOWED,
        )
        category_overrides = (
            ("attn.o", w8_fields),
            ("attn.qkv", w8_fields),
            ("dense_mlp.down", w8_fields),
            ("dense_mlp.gate", w4_fields),
            ("dense_mlp.up", w4_fields),
        )
    spec = QuantSpec(
        name=name.upper(), weight_format=weight_dtype, activation_format=activation_dtype,
        expert_weight_format=weight_dtype, native_format=native_dtype,
        weight_block=(1, group), expert_block=group,
        scale_format=scale_dtype, scale_bytes=dtype_bytes(scale_dtype),
        kv_dtype=native_dtype, index_dtype=native_dtype, index_scale_dtype="none",
        exclusions=_STANDARD_MXFP4_EXCLUSIONS,
        activation_scale_format="" if weight_only else "fp32",
        category_overrides=category_overrides,
        runtime_weight_scale_format=native_dtype if per_channel else "",
        runtime_weight_scale_bytes=dtype_bytes(native_dtype) if per_channel else 0.0,
        runtime_activation_scale_format="fp32" if per_channel else "",
        runtime_int8_weight_metadata="scale_only" if per_channel else "",
        source=merge_source({"quant_method": projection, "recipe_source": "explicit_preset"}),
    )
    return LookupResult.hit(QuantRecipe(spec, "int", projection))


def lookup_quant_recipe(raw: str, *, native_dtype: str = "bf16") -> LookupResult[QuantRecipe]:
    """Recognize recipe labels in metadata that can also carry arbitrary names."""
    key = raw.strip().lower().replace("-", "_")
    key = _RECIPE_ALIASES.get(key, key)
    match = _RECIPE_AXES.fullmatch(key)
    cache_bits = None
    if match is not None and match[3] is not None:
        cache_bits = int(match[3])
        if cache_bits != _INT8_BITS:
            return LookupResult.miss()
        base = f"w{match[1]}a{match[2]}"
        key = f"{base}_{match[4]}" if match[4] else base
        key = _RECIPE_ALIASES.get(key, key)

    if key in _FLOAT_RECIPES:
        return LookupResult.hit(QuantRecipe(_float_quant(key), "float", ""))
    if key == "fp8":
        recipe = QuantRecipe(_fp8_quant(), "fp8", key)
    elif key in _MX_RECIPES:
        family, build = _MX_RECIPES[key]
        recipe = QuantRecipe(build(), family, key)
    elif match is not None:
        result = _integer_recipe((int(match[1]), int(match[2])), match[4] or "", native_dtype)
        if not result.found:
            return result
        recipe = result.value
    else:
        return LookupResult.miss()

    if cache_bits is None:
        return LookupResult.hit(recipe)
    cache_tag = f"C{cache_bits}"
    source = dict(recipe.spec.source)
    source.update(kv_cache_tag=cache_tag, kv_scale_dtype="fp32", kv_offset_dtype="int8")
    return LookupResult.hit(replace(
        recipe, cache_bits=Slot.of(cache_bits),
        spec=replace(
            recipe.spec, name=raw.strip().upper().replace("-", "_"),
            kv_dtype="int8", source=merge_source(source),
        ),
    ))


def parse_quant_recipe(
    raw: str, *, hardware: str = "", native_dtype: str = "bf16",
) -> QuantRecipe:
    """Parse the declared precision axes and validate their stack support."""
    result = lookup_quant_recipe(raw, native_dtype=native_dtype)
    if not result.found:
        key = raw.strip().lower().replace("-", "_")
        code = "quantization_recipe_unsupported" if _RECIPE_AXES.fullmatch(key) else "quantization_preset_unknown"
        raise ValueError(f"{code}:{raw}")
    recipe = result.value
    if (
        recipe.numeric_family not in {"float", "int"}
        and hardware
        and normalize_hw_family(hardware) in {"a2", "a3"}
    ):
        raise ModelingError(f"quant_unsupported_on_hardware:{hardware}:{raw}")
    return recipe


def quant_preset(name: str, *, model: Slot[ModelSpec] = EMPTY_SLOT) -> QuantSpec:
    """Build a quantization specification from a declared recipe."""
    native_dtype = model.value.quant.value.native_format if model.present and model.value.quant.present else "bf16"
    return parse_quant_recipe(name, native_dtype=native_dtype).spec


def _quant_bf16(c: Mapping[str, JsonValue], *, name: str) -> QuantSpec:
    return QuantSpec(
        name=name, weight_format="bf16", activation_format="bf16",
        expert_weight_format="bf16", kv_dtype="bf16",
        index_dtype="bf16", index_scale_dtype="none",
        exclusions=(), source=merge_source({"quantization": "none"}),
        notes=("no weight quantization declared; compute and activation are BF16",),
    )
