# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Checkpoint selection shared by GQA, linear attention and FFN projections.

[Role] Resolve declared quantization presets and explicit activation layout overrides.
[Invariants] Preserve candidate order, hardware preference, and the distinction
  between GQA cache-free matches and mixed expert checkpoints.
[Timeouts & Locks] Pure in-memory lookup.
[Side-Effect Policy] No mutations to catalog or runtime inputs.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import StrEnum, auto

from mindie_agent.sim.catalog.checkpoint_reader import (
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.model_types import QuantSpec


class Projection(StrEnum):
    GQA = "gqa"
    LINEAR_ATTENTION = "linear_attention"
    FFN = "ffn"


class QuantPreset(StrEnum):
    UNSET = ""
    W8A8 = "w8a8"
    W8A8_DYNAMIC = "w8a8_dynamic"
    W8A8_MIX = "w8a8_mix"
    W8A8_PDMIX = "w8a8_pdmix"
    W8A8_WITH_DYNAMIC = "w8a8+w8a8_dynamic"
    W8A8_WITH_W4A8_DYNAMIC = "w8a8_dynamic+w4a8_dynamic"
    W8A8_MXFP8 = "w8a8_mxfp8"
    MXFP8 = "mxfp8"
    W4A4_MXFP4 = "w4a4_mxfp4"
    MXFP4 = "mxfp4"
    W4A8 = "w4a8"
    W4A8_DYNAMIC = "w4a8_dynamic"
    W4A8_MXFP = "w4a8_mxfp"
    W8A8_STATIC = "w8a8_static"
    W8A8S = "w8a8s"
    W8A8_INT8 = "w8a8_int8"
    W8A8C8 = "w8a8c8"
    W8A8_C8 = "w8a8_c8"
    W8A8_DYN = "w8a8_dyn"
    W8A8_PERTOKEN = auto()
    W8A16 = "w8a16"
    W4A16 = "w4a16"
    W4A4 = "w4a4"
    W4A4_LAOS = "w4a4_laos"
    W4A8C8 = "w4a8c8"
    W4A8_C8 = "w4a8_c8"
    W8A8_MXFP = "w8a8_mxfp"
    W4A8_MXFP4 = "w4a8_mxfp4"
    W4A8_MXFP8 = "w4a8_mxfp8"
    MXFP8_W8A8 = "mxfp8_w8a8"
    MXFP8_DYNAMIC = "mxfp8_dynamic"
    W8A8_MXFP8_DYNAMIC = "w8a8_mxfp8_dynamic"
    MXFP8_MXFP4 = "mxfp8_mxfp4"
    MXFP4_ALL = "mxfp4_all"
    W8A8_FP8 = "w8a8_fp8"
    FP8_BLOCK = "fp8_block"
    HF_FP8_BLOCK = "hf_fp8_block"
    FP8_DYNAMIC = "fp8_dynamic"
    FP8_DYNAMIC_MXFP4_EXPERTS = "fp8_dynamic+mxfp4_experts"
    STATIC_INT8 = "static_int8"
    INT8_DYNAMIC = "int8_dynamic"
    DYNAMIC_INT8 = "dynamic_int8"
    DYNAMIC_MXFP8 = "dynamic_mxfp8"
    DYNAMIC_FP8 = "dynamic_fp8"
    DYNAMIC_MXFP4 = "dynamic_mxfp4"
    QFA = "qfa"
    MXFP8_QFA = "mxfp8_qfa"
    TURBOQUANT_4BIT_NC = "turboquant_4bit_nc"
    INT8_C8 = "int8_c8"
    NONE = "none"
    AUTO = "auto"


class DtypeAlias(StrEnum):
    BFLOAT16 = "bfloat16"
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    FLOAT = "float"
    FP8 = "fp8"
    FP8_E4M3FN = "fp8_e4m3fn"
    C8 = "c8"
    FP4 = "fp4"
    MX_FP8 = "mx_fp8"
    MX_FP4 = "mx_fp4"
    E8M0 = "e8m0"
    UE8M0 = "ue8m0"
    MXFP8_E4M3 = "mxfp8_e4m3"


def is_bf16(value: str) -> bool:
    dtype = value.strip().lower()
    return dtype in {DTypeCode.BF16, DtypeAlias.BFLOAT16}


class ActivationQuant(StrEnum):
    NONE = "none"
    DYNAMIC_MX_QUANT = "dynamic_mx_quant"
    DYNAMIC_QUANT = "dynamic_quant"
    STATIC_QUANT = "static_quant"


class LinearMethod(StrEnum):
    NONE = "none"
    DENSE = "dense"
    MX_FP4 = "mx_fp4"
    MX_FP8 = "mx_fp8"
    W4A16 = "w4a16"
    W4A8 = "w4a8"
    W8A16 = "w8a16"
    W8A8 = "w8a8"
    W4A4_LAOS = "w4a4_laos"
    FP8 = "fp8"


class Int8WeightMetadata(StrEnum):
    SCALE_ONLY = "scale_only"
    SCALE_OFFSET = "scale_offset"


class QuantSource(StrEnum):
    CHECKPOINT = "checkpoint"
    RECIPE_SOURCE = "recipe_source"
    EXPLICIT_PRESET = "explicit_preset"
    UNQUANTIZED_NATIVE = "unquantized_native"
    KV_CACHE_TAG = "kv_cache_tag"


class ProjectionRole(StrEnum):
    DENSE_MLP = "dense_mlp"
    DENSE_MLP_GATE_UP = "dense_mlp.gate_up"
    DENSE_MLP_DOWN = "dense_mlp.down"
    MLP = "mlp"
    ROUTED_EXPERT = "routed_expert"
    SHARED_EXPERT = "shared_expert"
    SHARED_EXPERT_GATE_UP = "shared_expert.gate_up"
    SHARED_EXPERT_DOWN = "shared_expert.down"
    LATENT_MOE = "latent_moe"
    ATTN_O = "attn.o"
    ATTN_QKV = "attn.qkv"
    MLA_Q = "mla.q"
    MLA_O = "mla.o"
    MLA_KV_A = "mla.kv_a"
    MLA_Q_B = "mla.q_b"
    MLA_Q_A = "mla.q_a"
    MLA_QKV_A = "mla.qkv_a"


class SituFusion(StrEnum):
    INT_DYNAMIC = "int_dynamic"
    MXFP8 = "mxfp8"
    W4A8_DYNAMIC = "w4a8_dynamic"


_CURATED_PRESETS = frozenset({
    QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC, QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC,
    QuantPreset.W8A8_MXFP8, QuantPreset.MXFP8, QuantPreset.W4A4_MXFP4, QuantPreset.MXFP4,
    QuantPreset.W4A8_MXFP,
})


class ActivationQuantMode(StrEnum):
    STATIC_PER_TENSOR = "static_per_tensor"


def uses_static_activation(layouts: Mapping[str, JsonValue], category: str) -> bool:
    """Look up the leaf first and then its parent, including the MLP alias."""
    parent = category.partition(".")[0]
    roles = (category, parent, "mlp") if parent == ProjectionRole.DENSE_MLP else (category, parent)
    for role in roles:
        key = f"static_act_quant.{role}"
        if key in layouts and layouts[key] == ActivationQuantMode.STATIC_PER_TENSOR.value:
            return True
    return False


def _matches(
    qmap: CheckpointQuantMap, preset: QuantPreset, declared: str, projection: Projection,
) -> bool:
    if projection is Projection.GQA and (
        qmap.source_format == QuantSource.UNQUANTIZED_NATIVE.value or qmap.cache_rule.kv_tag or qmap.cache_rule.index_tag
    ):
        return False
    kind = qmap.model_quant_type.strip().lower()
    tags = {rule.raw_tag.strip().lower() for rule in qmap.rules} - {QuantPreset.UNSET, DtypeAlias.FLOAT}
    if not tags:
        return False
    if preset in {QuantPreset.W8A8, QuantPreset.W8A8_DYNAMIC}:
        return kind == QuantPreset.W8A8_DYNAMIC and tags == {QuantPreset.W8A8_DYNAMIC}
    if preset in {QuantPreset.W8A8_MXFP8, QuantPreset.MXFP8}:
        return kind == QuantPreset.W8A8_MXFP8 and tags == {QuantPreset.W8A8_MXFP8}
    if preset in {QuantPreset.W4A4_MXFP4, QuantPreset.MXFP4}:
        return (
            kind == QuantPreset.W4A4_MXFP4 and QuantPreset.W4A4_MXFP4 in tags
            and tags <= {QuantPreset.W4A4_MXFP4, QuantPreset.W8A8_MXFP8}
        )
    if preset in {QuantPreset.W4A8_DYNAMIC, QuantPreset.W4A8}:
        dynamic = {QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC}
        mixed = {QuantPreset.W4A8_MXFP, QuantPreset.W8A8_MXFP8, QuantPreset.W4A4_MXFP4}
        declared_dynamic = projection is not Projection.GQA and declared in dynamic
        return QuantPreset.W4A8_DYNAMIC in tags and not tags.intersection(mixed) and (kind in dynamic or declared_dynamic)
    mixed_tags = {
        QuantPreset.MXFP4, QuantPreset.MXFP8, QuantPreset.W8A8_MXFP, QuantPreset.W8A8_MXFP8,
        QuantPreset.W4A8_MXFP, QuantPreset.W4A8_MXFP4, QuantPreset.W4A4_MXFP4,
        QuantPreset.W4A8, QuantPreset.W4A8_DYNAMIC,
    }
    return (
        preset is QuantPreset.W4A8_MXFP and QuantPreset.W4A8_MXFP in {kind, declared}
        and not tags.isdisjoint(mixed_tags)
    )


def _candidates(repo: str, preset: str, options: Mapping[str, JsonValue]) -> Iterator[tuple[str, str]]:
    yield repo, preset
    # The catalog declares each alternative's precision independently of its repository name.
    named: dict[str, QuantPreset] = {}
    for key, method in (("w8a8_repo_id", QuantPreset.W8A8), ("w4a8_repo_id", QuantPreset.W4A8_DYNAMIC)):
        if key in options:
            alternate = options[key]
            if isinstance(alternate, str) and alternate:
                named[alternate] = method
                yield alternate, method.value
    if "alternatives" in options:
        alternatives = options["alternatives"]
        if isinstance(alternatives, (list, tuple)):
            for alternate in alternatives:
                if isinstance(alternate, str) and alternate:
                    yield alternate, named[alternate].value if alternate in named else QuantPreset.UNSET.value


def match_curated_quant_map(
    model_name: str, raw: str, projection: Projection, *, hw_family: str = "",
) -> Slot[CheckpointQuantMap]:
    name, method = model_name.strip().lower(), raw.strip().lower()
    if not name or method not in _CURATED_PRESETS:
        return EMPTY_SLOT
    preset = QuantPreset(method)
    rows = [row for row in curated_default_rows() if row[0].strip().lower() == name]
    if hw_family:
        hardware = hw_family.strip().lower()
        rows = [r for r in rows if r[1].strip().lower() == hardware] + [
            r for r in rows if r[1].strip().lower() != hardware
        ]
    seen: set[str] = set()
    for _, _, repo, declared, options in rows:
        for candidate, label in _candidates(repo, declared.strip().lower(), options):
            if candidate in seen:
                continue
            seen.add(candidate)
            qmap = lookup_curated_checkpoint(candidate)
            if qmap.present and _matches(qmap.value, preset, label, projection):
                return qmap
    return EMPTY_SLOT


def match_curated_quant_spec(
    model_name: str, raw: str, projection: Projection, *, hw_family: str = "",
) -> Slot[QuantSpec]:
    qmap = match_curated_quant_map(model_name, raw, projection, hw_family=hw_family)
    return Slot.of(quant_spec_from_checkpoint_map(qmap.value)) if qmap.present else EMPTY_SLOT
