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
from dataclasses import Field, fields, replace

from mindie_agent.sim.catalog.draft import draft_companion_fields
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.quant import QUANTIZATION_PRESETS, _quant_bf16, quant_preset
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _metadata,
    _normalize_dtype,
    _unknown,
)
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    decode_slot,
    is_wire_null,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model import DEFAULT_NORM_EPS, LayerPlan, MlaSpec, ModelSpec
from mindie_agent.sim.schema.model_types import (
    _DEFAULT_ENGRAM_HOST_RESPONSE_BYTES as DEFAULT_ENGRAM_HOST_RESPONSE_BYTES,
)
from mindie_agent.sim.schema.model_types import (
    _DEFAULT_ENGRAM_ID_BYTES as DEFAULT_ENGRAM_ID_BYTES,
)
from mindie_agent.sim.schema.model_types import (
    _FP32_SCALE_BYTES as DEFAULT_QUANT_SCALE_BYTES,
)
from mindie_agent.sim.schema.model_types import (
    _RGB_INPUT_CHANNELS as DEFAULT_VISION_INPUT_CHANNELS,
)
from mindie_agent.sim.schema.model_types import (
    DEFAULT_DRAFT_PP_STAGES,
    REAL_CHECKPOINT_PROVENANCE,
    AuxiliarySpec,
    DFlashScorer,
    DraftSpec,
    EngramSpec,
    EngramTableSpec,
    QuantSpec,
    VisionSpec,
    category_overrides_from_mapping,
    layer_overrides_from_mapping,
)
from mindie_agent.sim.schema.model_types import (
    MX_SCALE_GROUP_SIZE as DEFAULT_QUANT_GROUP_SIZE,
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


_ModelRecordType = (
    type[LayerPlan] | type[EngramTableSpec] | type[EngramSpec] | type[DraftSpec]
    | type[AuxiliarySpec] | type[VisionSpec] | type[QuantSpec] | type[ModelSpec]
)


def _field_names(record_type: _ModelRecordType) -> set[str]:
    declarations: tuple[Field[JsonValue], ...] = fields(record_type)
    return {declaration.name for declaration in declarations}


def _string(value: JsonValue, reason: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(reason)
    return value


def _boolean(value: JsonValue, reason: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(reason)
    return value


def _optional_boolean(raw: Mapping[str, JsonValue], key: str, reason: str) -> bool:
    if key not in raw:
        return False
    return _boolean(raw[key], reason)


def _integer_tuple(value: JsonValue, reason: str, default: tuple[int, ...]) -> tuple[int, ...]:
    if is_wire_null(value):
        return default
    return tuple(wire_integer(item, reason) for item in wire_array(value, reason))


def _integer_pair(value: JsonValue, reason: str) -> tuple[int, int]:
    result = _integer_tuple(value, reason, (0, 0))
    if len(result) != 2:
        raise ModelingError(reason)
    return result[0], result[1]


def _float_tuple(value: JsonValue, reason: str) -> tuple[float, ...]:
    return () if is_wire_null(value) else tuple(wire_number(item, reason) for item in wire_array(value, reason))


def _string_tuple(value: JsonValue, reason: str) -> tuple[str, ...]:
    return () if is_wire_null(value) else tuple(_string(item, reason) for item in wire_array(value, reason))


def _declared_pairs(value: JsonValue) -> tuple[tuple[str, JsonValue], ...]:
    if is_wire_null(value):
        return ()
    if isinstance(value, dict):
        return tuple((key, deepcopy(item)) for key, item in value.items())
    result: list[tuple[str, JsonValue]] = []
    for entry in wire_array(value, "invalid_declared_pairs"):
        key, item = wire_array(entry, "invalid_declared_pair")
        result.append((_string(key, "invalid_declared_pair_key"), deepcopy(item)))
    return tuple(result)


def _source_pairs(value: JsonValue) -> tuple[tuple[str, str], ...]:
    return tuple((key, _string(item, "invalid_source_text")) for key, item in _declared_pairs(value))


def _resolve_layer_count(plans: Sequence[LayerPlan], declared: JsonValue) -> int:
    if is_wire_null(declared):
        if not plans:
            raise ModelingError("model.layers_required")
        return len(plans)
    count = _int(declared, "model.layers_invalid", minimum=1)
    if plans and len(plans) != count:
        raise ModelingError(f"layer_plan_count_differs_from_layers:{len(plans)}!={count}")
    return count


def _layer_from_mapping(raw: Mapping[str, JsonValue], *, base: Slot[LayerPlan] = EMPTY_SLOT) -> LayerPlan:
    if base.present:
        current = base.value.canonical_fields(project_json)
        return _layer_from_fields({**current, **raw})
    return _layer_from_fields(raw)


def _layer_plans(value: JsonValue) -> tuple[LayerPlan, ...]:
    return tuple(_layer_from_mapping(wire_mapping(plan, "model_layer_plan_invalid"))
                 for plan in wire_array(value, "model_layer_plans_invalid"))


def _scorer(value: JsonValue, reason: str) -> DFlashScorer:
    return DFlashScorer.from_mapping(wire_mapping(value, reason))


def _draft(value: JsonValue, reason: str) -> DraftSpec:
    return _draft_from_fields(wire_mapping(value, reason))


def _mla(value: JsonValue, reason: str) -> MlaSpec:
    return MlaSpec.from_mapping(wire_mapping(value, reason))


def _quant(value: JsonValue, reason: str) -> QuantSpec:
    return _quant_spec(wire_mapping(value, reason))


def _vision_record(value: JsonValue, reason: str) -> VisionSpec:
    return _vision(wire_mapping(value, reason))


def _engram_record(value: JsonValue, reason: str) -> EngramSpec:
    return engram(wire_mapping(value, reason))


def _auxiliary(value: JsonValue, reason: str) -> AuxiliarySpec:
    return auxiliary(wire_mapping(value, reason))


def _field_map(value: JsonValue) -> JsonObject:
    return dict(_declared_pairs(value))


def _layer_from_fields(raw: Mapping[str, JsonValue]) -> LayerPlan:
    unexpected = raw.keys() - _field_names(LayerPlan)
    if unexpected:
        raise ModelingError("unknown_layerplan_fields:" + ",".join(sorted(unexpected)))
    return LayerPlan(
        index=wire_integer(raw["index"], "layerplan_index_invalid"),
        attention=_string(raw.get("attention", 'gqa'), "layerplan_attention_invalid"),
        ffn=_string(raw.get("ffn", 'dense'), "layerplan_ffn_invalid"),
        compress_ratio=wire_integer(raw["compress_ratio"], "layerplan_compress_ratio_invalid") if "compress_ratio" in raw else 0,
        indexer=_boolean(raw.get("indexer", False), "layerplan_indexer_invalid"),
        window=wire_integer(raw.get("window", 0), "layerplan_window_invalid"),
        num_heads=wire_integer(raw.get("num_heads", 0), "layerplan_num_heads_invalid"),
        num_kv_heads=wire_integer(raw.get("num_kv_heads", 0), "layerplan_num_kv_heads_invalid"),
        head_dim=wire_integer(raw.get("head_dim", 0), "layerplan_head_dim_invalid"),
        q_lora_rank=wire_integer(raw.get("q_lora_rank", 0), "layerplan_q_lora_rank_invalid"),
        kv_lora_rank=wire_integer(raw.get("kv_lora_rank", 0), "layerplan_kv_lora_rank_invalid"),
        qk_nope_head_dim=wire_integer(raw.get("qk_nope_head_dim", 0), "layerplan_qk_nope_head_dim_invalid"),
        qk_rope_head_dim=wire_integer(raw.get("qk_rope_head_dim", 0), "layerplan_qk_rope_head_dim_invalid"),
        v_head_dim=wire_integer(raw.get("v_head_dim", 0), "layerplan_v_head_dim_invalid"),
        intermediate_size=wire_integer(raw.get("intermediate_size", 0), "layerplan_intermediate_size_invalid"),
        num_experts=wire_integer(raw.get("num_experts", 0), "layerplan_num_experts_invalid"),
        top_k=wire_integer(raw.get("top_k", 0), "layerplan_top_k_invalid"),
        moe_intermediate_size=wire_integer(raw.get("moe_intermediate_size", 0), "layerplan_moe_intermediate_size_invalid"),
        num_shared_experts=wire_integer(raw.get("num_shared_experts", 0), "layerplan_num_shared_experts_invalid"),
        linear_heads=wire_integer(raw.get("linear_heads", 0), "layerplan_linear_heads_invalid"),
        linear_head_dim=wire_integer(raw.get("linear_head_dim", 0), "layerplan_linear_head_dim_invalid"),
        conv_kernel=wire_integer(raw.get("conv_kernel", 0), "layerplan_conv_kernel_invalid"),
        state_bytes=wire_number(raw.get("state_bytes", 0.0), "layerplan_state_bytes_invalid"),
        mtp=_boolean(raw.get("mtp", False), "layerplan_mtp_invalid"),
        architecture=_string(raw.get("architecture", 'gqa'), "layerplan_architecture_invalid"),
        indexer_type=_string(raw.get("indexer_type", 'none'), "layerplan_indexer_type_invalid"),
        indexer_kind=_string(raw.get("indexer_kind", ''), "layerplan_indexer_kind_invalid"),
        candidate_filter=_boolean(raw.get("candidate_filter", False), "layerplan_candidate_filter_invalid"),
        o_lora_rank=wire_integer(raw.get("o_lora_rank", 0), "layerplan_o_lora_rank_invalid"),
        o_groups=wire_integer(raw.get("o_groups", 0), "layerplan_o_groups_invalid"),
        mla_variant=_string(raw.get("mla_variant", 'none'), "layerplan_mla_variant_invalid"),
        mla_output_gate=_boolean(raw.get("mla_output_gate", False), "layerplan_mla_output_gate_invalid"),
        mla_qkv_a_gate_fused=_boolean(raw.get("mla_qkv_a_gate_fused", False), "layerplan_mla_qkv_a_gate_fused_invalid"),
        mla_use_nope=_boolean(raw.get("mla_use_nope", False), "layerplan_mla_use_nope_invalid"),
        index_share_for_mtp_iteration=_boolean(raw.get("index_share_for_mtp_iteration", False), "layerplan_index_share_for_mtp_iteration_invalid"),
        q_output_gate=_boolean(raw.get("q_output_gate", False), "layerplan_q_output_gate_invalid"),
        q_output_gate_kind=(
            _string(raw["q_output_gate_kind"], "layer_q_output_gate_kind_invalid")
            if not is_wire_null(raw.get("q_output_gate_kind", JsonNull.NULL)) else "none"
        ),
        q_gate_projection=_string(raw.get("q_gate_projection", 'packed_q'), "layerplan_q_gate_projection_invalid"),
        noncausal_attention=_boolean(raw.get("noncausal_attention", False), "layerplan_noncausal_attention_invalid"),
        expert_latent_size=wire_integer(raw.get("expert_latent_size", 0), "layerplan_expert_latent_size_invalid"),
        expert_latent_norm_position=_string(raw.get("expert_latent_norm_position", 'pre'), "layerplan_expert_latent_norm_position_invalid"),
        router_input_size=wire_integer(raw.get("router_input_size", 0), "layerplan_router_input_size_invalid"),
        router_mode=_string(raw.get("router_mode", 'softmax'), "layerplan_router_mode_invalid"),
        router_dtype=_string(raw.get("router_dtype", ''), "layerplan_router_dtype_invalid"),
        router_output_dtype=_string(raw.get("router_output_dtype", ''), "layerplan_router_output_dtype_invalid"),
        router_precast_weight_copy=_boolean(raw.get("router_precast_weight_copy", False), "layerplan_router_precast_weight_copy_invalid"),
        router_norm_topk=_boolean(raw.get("router_norm_topk", False), "layerplan_router_norm_topk_invalid"),
        router_groups=wire_integer(raw.get("router_groups", 0), "layerplan_router_groups_invalid"),
        router_group_topk=wire_integer(raw.get("router_group_topk", 0), "layerplan_router_group_topk_invalid"),
        shared_intermediate_size=wire_integer(raw.get("shared_intermediate_size", 0), "layerplan_shared_intermediate_size_invalid"),
        shared_expert_gate=_boolean(raw.get("shared_expert_gate", False), "layerplan_shared_expert_gate_invalid"),
        linear_key_heads=wire_integer(raw.get("linear_key_heads", 0), "layerplan_linear_key_heads_invalid"),
        linear_key_head_dim=wire_integer(raw.get("linear_key_head_dim", 0), "layerplan_linear_key_head_dim_invalid"),
        linear_value_heads=wire_integer(raw.get("linear_value_heads", 0), "layerplan_linear_value_heads_invalid"),
        packed_input_projection=_boolean(raw.get("packed_input_projection", False), "layerplan_packed_input_projection_invalid"),
        gate_rank=wire_integer(raw.get("gate_rank", 0), "layerplan_gate_rank_invalid"),
        projection_dtype=_string(raw.get("projection_dtype", ''), "layerplan_projection_dtype_invalid"),
        conv_width=wire_integer(raw.get("conv_width", 0), "layerplan_conv_width_invalid"),
        recurrent_state_elements=wire_integer(raw.get("recurrent_state_elements", 0), "layerplan_recurrent_state_elements_invalid"),
        recurrent_state_dtype=_string(raw.get("recurrent_state_dtype", 'fp32'), "layerplan_recurrent_state_dtype_invalid"),
        kda_gate_lower_bound=decode_slot(raw.get("kda_gate_lower_bound", JsonNull.NULL), wire_number, "layerplan_kda_gate_lower_bound_invalid"),
        conv_state_elements=wire_integer(raw.get("conv_state_elements", 0), "layerplan_conv_state_elements_invalid"),
        conv_state_dtype=_string(raw.get("conv_state_dtype", 'bf16'), "layerplan_conv_state_dtype_invalid"),
        kv_cache_elements=wire_integer(raw.get("kv_cache_elements", 0), "layerplan_kv_cache_elements_invalid"),
        kv_owner_layer_id=wire_integer(raw["kv_owner_layer_id"], "layerplan_kv_owner_layer_id_invalid") if "kv_owner_layer_id" in raw else -1,
        owns_long_kv=_boolean(raw.get("owns_long_kv", False), "layerplan_owns_long_kv_invalid"),
        index_k_owner_layer_id=wire_integer(raw["index_k_owner_layer_id"], "layerplan_index_k_owner_layer_id_invalid") if "index_k_owner_layer_id" in raw else -1,
        owns_index_k=_boolean(raw.get("owns_index_k", False), "layerplan_owns_index_k_invalid"),
        topk_owner_layer_id=wire_integer(raw["topk_owner_layer_id"], "layerplan_topk_owner_layer_id_invalid") if "topk_owner_layer_id" in raw else -1,
        owns_topk=_boolean(raw.get("owns_topk", False), "layerplan_owns_topk_invalid"),
        owns_candidate_blocks=_boolean(raw.get("owns_candidate_blocks", False), "layerplan_owns_candidate_blocks_invalid"),
        candidate_source_layer_id=wire_integer(raw["candidate_source_layer_id"], "layerplan_candidate_source_layer_id_invalid") if "candidate_source_layer_id" in raw else -1,
        index_source_layer_id=wire_integer(raw["index_source_layer_id"], "layerplan_index_source_layer_id_invalid") if "index_source_layer_id" in raw else -1,
        index_source_status=_string(raw.get("index_source_status", 'exact'), "layerplan_index_source_status_invalid"),
        engram=_boolean(raw.get("engram", False), "layerplan_engram_invalid"),
        hyper_connections=_boolean(raw.get("hyper_connections", False), "layerplan_hyper_connections_invalid"),
        hc_mult=wire_integer(raw.get("hc_mult", 0), "layerplan_hc_mult_invalid"),
        hc_sinkhorn_iters=wire_integer(raw.get("hc_sinkhorn_iters", 0), "layerplan_hc_sinkhorn_iters_invalid"),
        hc_lowrank=wire_integer(raw.get("hc_lowrank", 0), "layerplan_hc_lowrank_invalid"),
        hc_final_collapse=_string(raw.get("hc_final_collapse", 'learned'), "layerplan_hc_final_collapse_invalid"),
        residual_block_size=wire_integer(raw.get("residual_block_size", 0), "layerplan_residual_block_size_invalid"),
        native_layer_id=wire_integer(raw["native_layer_id"], "layerplan_native_layer_id_invalid") if "native_layer_id" in raw else -1,
        scope=_string(raw.get("scope", 'body'), "layerplan_scope_invalid"),
        cache_kind=_string(raw.get("cache_kind", 'dense'), "layerplan_cache_kind_invalid"),
        compressor_kind=_string(raw.get("compressor_kind", 'none'), "layerplan_compressor_kind_invalid"),
        compressor_width=wire_integer(raw.get("compressor_width", 1), "layerplan_compressor_width_invalid"),
        compressor_state_rows=wire_integer(raw.get("compressor_state_rows", 0), "layerplan_compressor_state_rows_invalid"),
        compressor_norm_dtype=_string(raw.get("compressor_norm_dtype", 'bf16'), "layerplan_compressor_norm_dtype_invalid"),
        index_input=_string(raw.get("index_input", 'hidden'), "layerplan_index_input_invalid"),
        index_query_per_layer=_boolean(raw.get("index_query_per_layer", False), "layerplan_index_query_per_layer_invalid"),
        index_heads=wire_integer(raw.get("index_heads", 0), "layerplan_index_heads_invalid"),
        index_dim=wire_integer(raw.get("index_dim", 0), "layerplan_index_dim_invalid"),
        index_topk=wire_integer(raw.get("index_topk", 0), "layerplan_index_topk_invalid"),
        index_kpool=wire_integer(raw.get("index_kpool", 1), "layerplan_index_kpool_invalid"),
        index_kpool_compress=_boolean(raw.get("index_kpool_compress", False), "layerplan_index_kpool_compress_invalid"),
        index_kpool_always_select_tail=_boolean(raw.get("index_kpool_always_select_tail", False), "layerplan_index_kpool_always_select_tail_invalid"),
        candidate_block_size=wire_integer(raw.get("candidate_block_size", 1), "layerplan_candidate_block_size_invalid"),
        candidate_topk_blocks=wire_integer(raw.get("candidate_topk_blocks", 0), "layerplan_candidate_topk_blocks_invalid"),
        qk_norm=_boolean(raw.get("qk_norm", False), "layerplan_qk_norm_invalid"),
        ffn_activation=_string(raw.get("ffn_activation", 'silu'), "layerplan_ffn_activation_invalid"),
        swiglu_limit=wire_number(raw.get("swiglu_limit", 0.0), "layerplan_swiglu_limit_invalid"),
        swiglu_shared_limit=wire_number(raw.get("swiglu_shared_limit", 0.0), "layerplan_swiglu_shared_limit_invalid"),
        swiglu_alpha=wire_number(raw.get("swiglu_alpha", 1.0), "layerplan_swiglu_alpha_invalid"),
        swiglu_beta=wire_number(raw.get("swiglu_beta", 0.0), "layerplan_swiglu_beta_invalid"),
        activation_situ_beta=wire_number(raw.get("activation_situ_beta", 1.0), "layerplan_activation_situ_beta_invalid"),
        activation_situ_linear_beta=decode_slot(raw.get("activation_situ_linear_beta", JsonNull.NULL), wire_number, "layerplan_activation_situ_linear_beta_invalid"),
        routed_scaling_factor=wire_number(raw.get("routed_scaling_factor", 1.0), "layerplan_routed_scaling_factor_invalid"),
        router_noaux_tc=_boolean(raw.get("router_noaux_tc", False), "layerplan_router_noaux_tc_invalid"),
        k_eq_v=_boolean(raw.get("k_eq_v", False), "layerplan_k_eq_v_invalid"),
        kda_batch_chunk_norm=_boolean(raw.get("kda_batch_chunk_norm", False), "layerplan_kda_batch_chunk_norm_invalid"),
        kda_beta_in_kernel=_optional_boolean(raw, "kda_beta_in_kernel", "layerplan_kda_beta_in_kernel_invalid"),
        kda_output_writeback=_optional_boolean(raw, "kda_output_writeback", "layerplan_kda_output_writeback_invalid"),
        zero_expert_num=wire_integer(raw.get("zero_expert_num", 0), "layerplan_zero_expert_num_invalid"),
        has_sandwich_norm=_boolean(raw.get("has_sandwich_norm", False), "layerplan_has_sandwich_norm_invalid"),
        norm_unit_offset=_boolean(raw.get("norm_unit_offset", False), "layerplan_norm_unit_offset_invalid"),
        v_norm=_boolean(raw.get("v_norm", False), "layerplan_v_norm_invalid"),
        gdn_layout=_string(raw.get("gdn_layout", 'standard'), "layerplan_gdn_layout_invalid"),
    )


def _engram_table(raw: Mapping[str, JsonValue]) -> EngramTableSpec:
    unexpected = raw.keys() - _field_names(EngramTableSpec)
    if unexpected:
        raise ModelingError("unknown_engramtablespec_fields:" + ",".join(sorted(unexpected)))
    return EngramTableSpec(
        layer_id=wire_integer(raw["layer_id"], "engramtablespec_layer_id_invalid"),
        table_id=wire_integer(raw["table_id"], "engramtablespec_table_id_invalid"),
        rows=wire_integer(raw["rows"], "engramtablespec_rows_invalid"),
        width=wire_integer(raw["width"], "engramtablespec_width_invalid"),
        source_dtype=_string(raw.get("source_dtype", 'fp8_e4m3'), "engramtablespec_source_dtype_invalid"),
        scale_dtype=_string(raw.get("scale_dtype", 'fp8_e8m0'), "engramtablespec_scale_dtype_invalid"),
    )


def engram(raw: Mapping[str, JsonValue]) -> EngramSpec:
    unexpected = raw.keys() - _field_names(EngramSpec)
    if unexpected:
        raise ModelingError("unknown_engramspec_fields:" + ",".join(sorted(unexpected)))
    return EngramSpec(
        tables=tuple(_engram_table(wire_mapping(table, "engram_table_invalid"))
                     for table in wire_array(raw["tables"], "engram_tables_invalid")),
        max_ngram=wire_integer(raw["max_ngram"], "engramspec_max_ngram_invalid"),
        heads=wire_integer(raw["heads"], "engramspec_heads_invalid"),
        width=wire_integer(raw["width"], "engramspec_width_invalid"),
        pad_token_id=wire_integer(raw["pad_token_id"], "engramspec_pad_token_id_invalid") if "pad_token_id" in raw else 0,
        no_dedup=_boolean(raw.get("no_dedup", True), "engramspec_no_dedup_invalid"),
        storage_mode=_string(raw.get("storage_mode", 'device_bf16'), "engramspec_storage_mode_invalid"),
        host_response_bytes=wire_integer(raw.get("host_response_bytes", DEFAULT_ENGRAM_HOST_RESPONSE_BYTES), "engramspec_host_response_bytes_invalid"),
        id_bytes=wire_integer(raw.get("id_bytes", DEFAULT_ENGRAM_ID_BYTES), "engramspec_id_bytes_invalid"),
        source=_source_pairs(raw.get("source", JsonNull.NULL)),
    )


def _draft_from_fields(raw: Mapping[str, JsonValue]) -> DraftSpec:
    unexpected = raw.keys() - _field_names(DraftSpec) - {"input_width", "proposal_tokens", "verify_tokens"}
    if unexpected:
        raise ModelingError("unknown_draftspec_fields:" + ",".join(sorted(unexpected)))
    return DraftSpec(
        **draft_companion_fields(raw),
        kind=_string(raw["kind"], "draftspec_kind_invalid"),
        layers=wire_integer(raw["layers"], "draftspec_layers_invalid"),
        hidden_size=wire_integer(raw["hidden_size"], "draftspec_hidden_size_invalid"),
        intermediate_size=wire_integer(raw["intermediate_size"], "draftspec_intermediate_size_invalid"),
        num_heads=wire_integer(raw["num_heads"], "draftspec_num_heads_invalid"),
        num_kv_heads=wire_integer(raw["num_kv_heads"], "draftspec_num_kv_heads_invalid"),
        head_dim=wire_integer(raw["head_dim"], "draftspec_head_dim_invalid"),
        q_width=wire_integer(raw["q_width"], "draftspec_q_width_invalid"),
        kv_width=wire_integer(raw["kv_width"], "draftspec_kv_width_invalid"),
        attention_kind=_string(raw.get("attention_kind", 'gqa'), "draftspec_attention_kind_invalid"),
        mla_variant=_string(raw.get("mla_variant", 'latent_mla'), "draftspec_mla_variant_invalid"),
        kv_cache_elements=wire_integer(raw.get("kv_cache_elements", 0), "draftspec_kv_cache_elements_invalid"),
        input_mode=_string(raw.get("input_mode", 'concat'), "draftspec_input_mode_invalid"),
        weight_category=_string(raw.get("weight_category", ''), "draftspec_weight_category_invalid"),
        qk_norm=_boolean(raw.get("qk_norm", False), "draftspec_qk_norm_invalid"),
        q_output_gate=_boolean(raw.get("q_output_gate", False), "draftspec_q_output_gate_invalid"),
        q_lora_rank=wire_integer(raw.get("q_lora_rank", 0), "draftspec_q_lora_rank_invalid"),
        kv_lora_rank=wire_integer(raw.get("kv_lora_rank", 0), "draftspec_kv_lora_rank_invalid"),
        qk_nope_head_dim=wire_integer(raw.get("qk_nope_head_dim", 0), "draftspec_qk_nope_head_dim_invalid"),
        qk_rope_head_dim=wire_integer(raw.get("qk_rope_head_dim", 0), "draftspec_qk_rope_head_dim_invalid"),
        v_head_dim=wire_integer(raw.get("v_head_dim", 0), "draftspec_v_head_dim_invalid"),
        o_lora_rank=wire_integer(raw.get("o_lora_rank", 0), "draftspec_o_lora_rank_invalid"),
        o_groups=wire_integer(raw.get("o_groups", 0), "draftspec_o_groups_invalid"),
        num_experts=wire_integer(raw.get("num_experts", 0), "draftspec_num_experts_invalid"),
        top_k=wire_integer(raw.get("top_k", 0), "draftspec_top_k_invalid"),
        expert_intermediate_size=wire_integer(raw.get("expert_intermediate_size", 0), "draftspec_expert_intermediate_size_invalid"),
        num_shared_experts=wire_integer(raw.get("num_shared_experts", 0), "draftspec_num_shared_experts_invalid"),
        target_layer_ids=_integer_tuple(raw.get("target_layer_ids", JsonNull.NULL), "draftspec_target_layer_ids_invalid", ()),
        draft_compress_ratios=_integer_tuple(raw.get("draft_compress_ratios", JsonNull.NULL), "draftspec_draft_compress_ratios_invalid", ()),
        sliding_window=wire_integer(raw.get("sliding_window", 0), "draftspec_sliding_window_invalid"),
        index_share_for_mtp_iteration=_boolean(raw.get("index_share_for_mtp_iteration", False), "draftspec_index_share_for_mtp_iteration_invalid"),
        block_size=wire_integer(raw.get("block_size", 1), "draftspec_block_size_invalid"),
        markov_rank=wire_integer(raw.get("markov_rank", 0), "draftspec_markov_rank_invalid"),
        confidence_enabled=_boolean(raw.get("confidence_enabled", False), "draftspec_confidence_enabled_invalid"),
        confidence_executes=_boolean(raw.get("confidence_executes", False), "draftspec_confidence_executes_invalid"),
        confidence_input_width=wire_integer(raw.get("confidence_input_width", 0), "draftspec_confidence_input_width_invalid"),
        target_shared_embedding=_boolean(raw.get("target_shared_embedding", False), "draftspec_target_shared_embedding_invalid"),
        target_shared_lm_head=_boolean(raw.get("target_shared_lm_head", False), "draftspec_target_shared_lm_head_invalid"),
        base_logits=_boolean(raw.get("base_logits", False), "draftspec_base_logits_invalid"),
        markov_replicated=_boolean(raw.get("markov_replicated", True), "draftspec_markov_replicated_invalid"),
        noncausal_query_block=_boolean(raw.get("noncausal_query_block", False), "draftspec_noncausal_query_block_invalid"),
        pp_capability=_integer_tuple(raw.get("pp_capability", JsonNull.NULL), "draftspec_pp_capability_invalid", DEFAULT_DRAFT_PP_STAGES),
        vocab_size=wire_integer(raw.get("vocab_size", 0), "draftspec_vocab_size_invalid"),
        mhc_mult=wire_integer(raw.get("mhc_mult", 0), "draftspec_mhc_mult_invalid"),
        mhc_sinkhorn_iters=wire_integer(raw.get("mhc_sinkhorn_iters", 0), "draftspec_mhc_sinkhorn_iters_invalid"),
        mhc_lowrank=wire_integer(raw.get("mhc_lowrank", 0), "draftspec_mhc_lowrank_invalid"),
        mhc_final_collapse=_string(raw.get("mhc_final_collapse", ''), "draftspec_mhc_final_collapse_invalid"),
        activation_dtype=_string(raw.get("activation_dtype", 'bf16'), "draftspec_activation_dtype_invalid"),
        input_projection_category=_string(raw.get("input_projection_category", 'dspark_input'), "draftspec_input_projection_category_invalid"),
        layer_plans=_layer_plans(raw.get("layer_plans", [])),
        execution_mode=_string(raw.get("execution_mode", 'stack'), "draftspec_execution_mode_invalid"),
        independent_context=_boolean(raw.get("independent_context", False), "draftspec_independent_context_invalid"),
        context_projection_mode=_string(raw.get("context_projection_mode", 'none'), "draftspec_context_projection_mode_invalid"),
        dcp_sharded=_boolean(raw.get("dcp_sharded", True), "draftspec_dcp_sharded_invalid"),
        input_application=_string(raw.get("input_application", 'per_proposal'), "draftspec_input_application_invalid"),
        input_count=wire_integer(raw.get("input_count", 1), "draftspec_input_count_invalid"),
        embedding_owned=_boolean(raw.get("embedding_owned", False), "draftspec_embedding_owned_invalid"),
        embedding_count=wire_integer(raw.get("embedding_count", 0), "draftspec_embedding_count_invalid"),
        output_head_owned=_boolean(raw.get("output_head_owned", False), "draftspec_output_head_owned_invalid"),
        output_head_count=wire_integer(raw.get("output_head_count", 0), "draftspec_output_head_count_invalid"),
        max_position_embeddings=wire_integer(raw.get("max_position_embeddings", 0), "draftspec_max_position_embeddings_invalid"),
        is_synthetic=_boolean(raw.get("is_synthetic", False), "draftspec_is_synthetic_invalid"),
        draft_provenance=_string(raw.get("draft_provenance", REAL_CHECKPOINT_PROVENANCE), "draftspec_draft_provenance_invalid"),
        source=_source_pairs(raw.get("source", JsonNull.NULL)),
        notes=_string_tuple(raw.get("notes", JsonNull.NULL), "draftspec_notes_invalid"),
        block_scorer=decode_slot(raw.get("block_scorer", JsonNull.NULL), _scorer, "draft_block_scorer_invalid"),
    )


def auxiliary(raw: Mapping[str, JsonValue]) -> AuxiliarySpec:
    unexpected = raw.keys() - _field_names(AuxiliarySpec)
    if unexpected:
        raise ModelingError("unknown_auxiliaryspec_fields:" + ",".join(sorted(unexpected)))
    return AuxiliarySpec(
        mtp=decode_slot(raw.get("mtp", JsonNull.NULL), _draft, "model_mtp_invalid"),
        dspark=decode_slot(raw.get("dspark", JsonNull.NULL), _draft, "model_dspark_invalid"),
        external_draft_key=_string(raw.get("external_draft_key", ''), "auxiliaryspec_external_draft_key_invalid"),
        standalone_draft=_boolean(raw.get("standalone_draft", False), "auxiliaryspec_standalone_draft_invalid"),
        include_vision_weights=_boolean(raw.get("include_vision_weights", True), "auxiliaryspec_include_vision_weights_invalid"),
        notes=_string_tuple(raw.get("notes", JsonNull.NULL), "auxiliaryspec_notes_invalid"),
    )


def _vision(raw: Mapping[str, JsonValue]) -> VisionSpec:
    unexpected = raw.keys() - _field_names(VisionSpec)
    if unexpected:
        raise ModelingError("unknown_visionspec_fields:" + ",".join(sorted(unexpected)))
    return VisionSpec(
        kind=_string(raw["kind"], "visionspec_kind_invalid"),
        layers=wire_integer(raw["layers"], "visionspec_layers_invalid"),
        hidden_size=wire_integer(raw["hidden_size"], "visionspec_hidden_size_invalid"),
        intermediate_size=wire_integer(raw["intermediate_size"], "visionspec_intermediate_size_invalid"),
        num_heads=wire_integer(raw["num_heads"], "visionspec_num_heads_invalid"),
        qkv_width=wire_integer(raw["qkv_width"], "visionspec_qkv_width_invalid"),
        patch_size=wire_integer(raw["patch_size"], "visionspec_patch_size_invalid"),
        in_channels=wire_integer(raw.get("in_channels", DEFAULT_VISION_INPUT_CHANNELS), "visionspec_in_channels_invalid"),
        temporal_patch=wire_integer(raw.get("temporal_patch", 1), "visionspec_temporal_patch_invalid"),
        merge_area=wire_integer(raw.get("merge_area", 1), "visionspec_merge_area_invalid"),
        downsample_ratio=wire_integer(raw.get("downsample_ratio", 1), "visionspec_downsample_ratio_invalid"),
        out_hidden_size=wire_integer(raw.get("out_hidden_size", 0), "visionspec_out_hidden_size_invalid"),
        aligner_hidden_size=wire_integer(raw.get("aligner_hidden_size", 0), "visionspec_aligner_hidden_size_invalid"),
        pos_embed_tokens=wire_integer(raw.get("pos_embed_tokens", 0), "visionspec_pos_embed_tokens_invalid"),
        deepstack=_boolean(raw.get("deepstack", False), "visionspec_deepstack_invalid"),
        deepstack_visual_indexes=_integer_tuple(raw.get("deepstack_visual_indexes", JsonNull.NULL), "visionspec_deepstack_visual_indexes_invalid", ()),
        gated_mlp=_boolean(raw.get("gated_mlp", False), "visionspec_gated_mlp_invalid"),
        activation=_string(raw.get("activation", 'gelu'), "visionspec_activation_invalid"),
        norm_type=_string(raw.get("norm_type", 'layernorm'), "visionspec_norm_type_invalid"),
        norm_eps=wire_number(raw.get("norm_eps", 1e-06), "visionspec_norm_eps_invalid"),
        bias=_boolean(raw.get("bias", True), "visionspec_bias_invalid"),
        image_token_id=wire_integer(raw["image_token_id"], "visionspec_image_token_id_invalid") if "image_token_id" in raw else 0,
        video_token_id=wire_integer(raw["video_token_id"], "visionspec_video_token_id_invalid") if "video_token_id" in raw else 0,
        source=_source_pairs(raw.get("source", JsonNull.NULL)),
    )


def _quant_spec(raw: Mapping[str, JsonValue]) -> QuantSpec:
    unexpected = raw.keys() - _field_names(QuantSpec)
    if unexpected:
        raise ModelingError("unknown_quantspec_fields:" + ",".join(sorted(unexpected)))
    return QuantSpec(
        name=_string(raw["name"], "quantspec_name_invalid"),
        weight_format=_string(raw.get("weight_format", 'bf16'), "quantspec_weight_format_invalid"),
        activation_format=_string(raw.get("activation_format", ''), "quantspec_activation_format_invalid"),
        expert_weight_format=_string(raw.get("expert_weight_format", 'bf16'), "quantspec_expert_weight_format_invalid"),
        weight_block=_integer_pair(raw.get("weight_block", JsonNull.NULL), "quantspec_weight_block_invalid"),
        expert_block=wire_integer(raw.get("expert_block", DEFAULT_QUANT_GROUP_SIZE), "quantspec_expert_block_invalid"),
        scale_format=_string(raw.get("scale_format", 'fp32'), "quantspec_scale_format_invalid"),
        scale_bytes=wire_number(raw.get("scale_bytes", DEFAULT_QUANT_SCALE_BYTES), "quantspec_scale_bytes_invalid"),
        kv_dtype=_string(raw.get("kv_dtype", 'bf16'), "quantspec_kv_dtype_invalid"),
        index_dtype=_string(raw.get("index_dtype", 'int8'), "quantspec_index_dtype_invalid"),
        index_scale_dtype=_string(raw.get("index_scale_dtype", 'fp16'), "quantspec_index_scale_dtype_invalid"),
        exclusions=_string_tuple(raw.get("exclusions", JsonNull.NULL), "quantspec_exclusions_invalid"),
        engram_table_mode=_string(raw.get("engram_table_mode", 'device_bf16'), "quantspec_engram_table_mode_invalid"),
        source=_source_pairs(raw.get("source", JsonNull.NULL)),
        notes=_string_tuple(raw.get("notes", JsonNull.NULL), "quantspec_notes_invalid"),
        activation_group_size=wire_integer(raw.get("activation_group_size", 0), "quantspec_activation_group_size_invalid"),
        activation_scale_format=_string(raw.get("activation_scale_format", ''), "quantspec_activation_scale_format_invalid"),
        activation_scale_pack=wire_integer(raw.get("activation_scale_pack", 1), "quantspec_activation_scale_pack_invalid"),
        category_overrides=category_overrides_from_mapping(_field_map(raw.get("category_overrides", JsonNull.NULL))),
        native_format=_string(raw.get("native_format", 'bf16'), "quantspec_native_format_invalid"),
        int8_weight_metadata=_string(raw.get("int8_weight_metadata", 'scale_offset'), "quantspec_int8_weight_metadata_invalid"),
        runtime_weight_scale_format=_string(raw.get("runtime_weight_scale_format", ''), "quantspec_runtime_weight_scale_format_invalid"),
        runtime_weight_scale_bytes=wire_number(raw.get("runtime_weight_scale_bytes", 0.0), "quantspec_runtime_weight_scale_bytes_invalid"),
        runtime_activation_scale_format=_string(raw.get("runtime_activation_scale_format", ''), "quantspec_runtime_activation_scale_format_invalid"),
        runtime_int8_weight_metadata=_string(raw.get("runtime_int8_weight_metadata", ''), "quantspec_runtime_int8_weight_metadata_invalid"),
        output_format=_string(raw.get("output_format", ''), "quantspec_output_format_invalid"),
        norm_storage=_source_pairs(raw.get("norm_storage", JsonNull.NULL)),
        norm_runtime=_source_pairs(raw.get("norm_runtime", JsonNull.NULL)),
        layer_quant_overrides=layer_overrides_from_mapping(_field_map(raw.get("layer_quant_overrides", JsonNull.NULL))),
        weight_symmetric=_boolean(raw.get("weight_symmetric", True), "quantspec_weight_symmetric_invalid"),
        expert_quant_count=wire_integer(raw.get("expert_quant_count", 0), "quantspec_expert_quant_count_invalid"),
        expert_quant_overrides=raw.get("expert_quant_overrides", []),
        explicit_weight_categories=_string_tuple(raw.get("explicit_weight_categories", JsonNull.NULL), "quantspec_explicit_weight_categories_invalid"),
    )


def explicit_model(raw: Mapping[str, JsonValue]) -> ModelSpec:
    unexpected = raw.keys() - _field_names(ModelSpec)
    if unexpected:
        raise ModelingError("unknown_modelspec_fields:" + ",".join(sorted(unexpected)))
    plans = _layer_plans(raw.get("layer_plans", []))
    activation_dtype = "bf16"
    if "activation_dtype" in raw:
        activation_dtype = _string(raw["activation_dtype"], "modelspec_activation_dtype_invalid")
    return ModelSpec(
        name=_string(raw["name"], "modelspec_name_invalid"),
        layers=_resolve_layer_count(plans, raw.get("layers", JsonNull.NULL)),
        hidden_size=wire_integer(raw["hidden_size"], "modelspec_hidden_size_invalid"),
        num_heads=wire_integer(raw["num_heads"], "modelspec_num_heads_invalid"),
        head_dim=wire_integer(raw["head_dim"], "modelspec_head_dim_invalid"),
        intermediate_size=wire_integer(raw["intermediate_size"], "modelspec_intermediate_size_invalid"),
        vocab_size=wire_integer(raw["vocab_size"], "modelspec_vocab_size_invalid"),
        attention=_string(raw.get("attention", 'gqa'), "modelspec_attention_invalid"),
        ffn=_string(raw.get("ffn", 'dense'), "modelspec_ffn_invalid"),
        num_kv_heads=wire_integer(raw.get("num_kv_heads", 0), "modelspec_num_kv_heads_invalid"),
        activation_dtype=activation_dtype,
        weight_dtype=_string(raw.get("weight_dtype", 'bf16'), "modelspec_weight_dtype_invalid"),
        kv_dtype=_string(raw.get("kv_dtype", 'bf16'), "modelspec_kv_dtype_invalid"),
        compute_dtype=_string(raw.get("compute_dtype", activation_dtype), "modelspec_compute_dtype_invalid"),
        norm_eps=wire_number(raw.get("norm_eps", 1e-06), "modelspec_norm_eps_invalid"),
        quantization=_string(raw.get("quantization", 'none'), "modelspec_quantization_invalid"),
        num_experts=wire_integer(raw.get("num_experts", 0), "modelspec_num_experts_invalid"),
        top_k=wire_integer(raw.get("top_k", 0), "modelspec_top_k_invalid"),
        moe_intermediate_size=wire_integer(raw.get("moe_intermediate_size", 0), "modelspec_moe_intermediate_size_invalid"),
        num_shared_experts=wire_integer(raw.get("num_shared_experts", 0), "modelspec_num_shared_experts_invalid"),
        expert_routing=_float_tuple(raw.get("expert_routing", JsonNull.NULL), "modelspec_expert_routing_invalid"),
        expert_routing_source=_string(raw.get("expert_routing_source", 'declared'), "modelspec_expert_routing_source_invalid"),
        mla=decode_slot(raw.get("mla", JsonNull.NULL), _mla, "model_mla_invalid"),
        tie_word_embeddings=_boolean(raw.get("tie_word_embeddings", False), "modelspec_tie_word_embeddings_invalid"),
        layer_plans=plans,
        state_bytes_per_request=wire_number(raw.get("state_bytes_per_request", 0.0), "modelspec_state_bytes_per_request_invalid"),
        catalog_facts=_declared_pairs(raw.get("catalog_facts", JsonNull.NULL)),
        metadata=_declared_pairs(raw.get("metadata", JsonNull.NULL)),
        quant=decode_slot(raw.get("quant", JsonNull.NULL), _quant, "model_quant_invalid"),
        vision=decode_slot(raw.get("vision", JsonNull.NULL), _vision_record, "model_vision_invalid"),
        engram=decode_slot(raw.get("engram", JsonNull.NULL), _engram_record, "model_engram_invalid"),
        auxiliary=decode_slot(raw.get("auxiliary", JsonNull.NULL), _auxiliary, "model_auxiliary_invalid"),
        body_layers=wire_integer(raw.get("body_layers", 0), "modelspec_body_layers_invalid"),
        accounting_scope=_string(raw.get("accounting_scope", 'text_backbone'), "modelspec_accounting_scope_invalid"),
        zero_expert_num=wire_integer(raw.get("zero_expert_num", 0), "modelspec_zero_expert_num_invalid"),
    )


def override_catalog(model: ModelSpec, raw: Mapping[str, JsonValue]) -> ModelSpec:
    names = _field_names(ModelSpec)
    scalar = {key: value for key, value in raw.items() if key in names and key not in {
        "layer_plans", "quantization", "metadata", "mla", "auxiliary",
    }}
    unknown = raw.keys() - names - {"catalog_key", "model_catalog_key", "preset", "layer_overrides"}
    if unknown:
        raise ModelingError("catalog_override_requires_layer_plans:" + ",".join(sorted(unknown)))
    if "mla" in raw:
        raise ModelingError("catalog_mla_override_requires_layer_overrides")
    if "quant" not in scalar and {"weight_dtype", "kv_dtype"} & scalar.keys():
        quant = model.quant.value
        weight = _string(scalar.get("weight_dtype", quant.weight_format), "model_weight_dtype_invalid")
        kv = _string(scalar.get("kv_dtype", quant.kv_dtype), "model_kv_dtype_invalid")
        scalar["quant"] = project_json(replace(
            quant, weight_format=weight, kv_dtype=kv,
            expert_weight_format=weight if "weight_dtype" in scalar else quant.expert_weight_format,
        ))
    plans: Sequence[LayerPlan] = model.layer_plans
    if not is_wire_null(raw.get("layer_plans", JsonNull.NULL)):
        plans = _layer_plans(raw["layer_plans"])
        scalar["layers"] = _resolve_layer_count(plans, raw.get("layers", JsonNull.NULL))
    elif "layers" in scalar:
        count = _int(scalar["layers"], "model.layers_invalid", minimum=1)
        if count > len(plans):
            raise ModelingError("extended_catalog_requires_explicit_layer_plans")
        plans = plans[:count]
        scalar["layers"] = count
    layer_names = _field_names(LayerPlan)
    changes = {key: value for key, value in scalar.items() if key in layer_names}
    overrides = wire_mapping(raw.get("layer_overrides", {}), "model_layer_overrides_invalid")
    updated_plans = []
    for plan in plans:
        current = wire_mapping(project_json(plan), "catalog_layer_override_invalid")
        patch = {key: value for key, value in changes.items()
                 if key not in {"index", "native_layer_id"} and (
                     (key in current and not is_wire_null(current[key]) and bool(current[key])) or key in {"num_shared_experts", "ffn", "attention"})}
        patch.update(wire_mapping(overrides.get(str(plan.index), {}), "model_layer_override_invalid"))
        updated = _layer_from_mapping(patch, base=Slot.of(plan))
        if updated.attention == "mla" and updated.cache_kind == "dense" and (
                {"kv_lora_rank", "qk_rope_head_dim", "kv_cache_elements"} & patch.keys()):
            width = updated.kv_lora_rank + updated.qk_rope_head_dim
            if "kv_cache_elements" in patch and updated.kv_cache_elements not in (0, width):
                raise ModelingError(f"mla_cache_width_mismatch:{updated.kv_cache_elements}!={width}")
            updated = replace(updated, kv_cache_elements=width)
        updated_plans.append(updated)
    declared = model.canonical_fields(project_json)
    declared.update(scalar)
    if "auxiliary" in raw:
        declared["auxiliary"] = raw["auxiliary"]
    declared["layer_plans"] = project_json(updated_plans)
    return explicit_model(declared)


def apply_model_overrides(model: ModelSpec, raw: Mapping[str, JsonValue]) -> ModelSpec:
    """Use the same explicit representation/structure boundary for HF and catalog."""
    declared = raw.get("quantization")
    if declared is not None and not is_wire_null(declared) and str(declared).strip():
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
            empty_config: JsonObject = {}
            quant = (
                _quant_bf16(empty_config, name="bf16")
                if declared_key in {"none", "bf16"} or is_bf16_profile_alias
                else quant_preset(str(declared), model=Slot.of(model))
            )
        except ValueError as exc:
            raise ModelingError(str(exc)) from exc
        if (
            model.quant.present
            and model.quant.value.index_dtype not in {"", "bf16"}
            and quant.index_dtype == "bf16"
        ):
            quant = replace(
                quant,
                index_dtype=model.quant.value.index_dtype,
                index_scale_dtype=model.quant.value.index_scale_dtype,
            )
        model = replace(
            model, quantization=str(declared), quant=Slot.of(quant),
            weight_dtype=quant.weight_format, kv_dtype=quant.kv_dtype,
        )
    extra_metadata = _metadata(raw)
    if extra_metadata:
        explicit_keys = {key for key, _ in extra_metadata}
        model = replace(
            model,
            metadata=tuple(sorted((key, value) for key, value in (
                *tuple((key, value) for key, value in model.metadata if key not in explicit_keys),
                *extra_metadata,
            ))),
        )
    result = override_catalog(model, raw)
    if "quant" in raw:
        result = replace(result, quantization=result.quant.value.name,
                         weight_dtype=result.quant.value.weight_format, kv_dtype=result.quant.value.kv_dtype)
    declared_quant = raw.get("quant")
    if (isinstance(declared_quant, Mapping)
            and "engram_table_mode" in declared_quant
            and result.engram.present and result.quant.present):
        result = replace(result, engram=Slot.of(replace(
            result.engram.value, storage_mode=str(result.quant.value.engram_table_mode))))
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


def _normalize_routing(value: JsonValue, experts: int) -> tuple[tuple[float, ...], str]:
    if isinstance(value, dict):
        entries = [wire_number(value.get(str(i), 0.0), "catalog_numeric_value_invalid") for i in range(experts)]
    elif isinstance(value, (list, tuple)):
        entries = [wire_number(item, "catalog_numeric_value_invalid") for item in value]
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


def _parse_routing(raw: Mapping[str, JsonValue], experts: int) -> tuple[tuple[float, ...], str]:
    declared = [_normalize_routing(raw[key], experts) for key in
                ("expert_routing", "expert_routing_histogram", "expert_routing_distribution")
                if key in raw and not is_wire_null(raw[key])]
    if declared and any(routing != declared[0] for routing in declared[1:]):
        raise ModelingError("model.expert_routing_conflict")
    return declared[0] if declared else ((), "uniform")


def _parse_quant_and_dtypes(raw: Mapping[str, JsonValue]) -> tuple[str, Slot[QuantSpec], str, str, str, str]:
    quantization_raw = raw.get("quantization", "none")
    if isinstance(quantization_raw, Mapping):
        quantization = str(quantization_raw.get("weight", quantization_raw.get("name", "none"))).strip().lower()
    else:
        quantization = str(quantization_raw).strip().lower()
    quant_decl = raw.get("quant", JsonNull.NULL)
    quant = _quant(quant_decl, "model_quant_invalid") if not is_wire_null(quant_decl) else None
    if quant is None and quantization in QUANTIZATION_PRESETS:
        quant = quant_preset(quantization)
        if "weight_dtype" in raw:
            declared_weight = _normalize_dtype(raw["weight_dtype"], "model.weight_dtype_invalid")
            quant = replace(quant, weight_format=declared_weight, expert_weight_format=declared_weight)
        if "kv_dtype" in raw:
            quant = replace(quant, kv_dtype=_normalize_dtype(raw["kv_dtype"], "model.kv_dtype_invalid"))
    if quant is None and "fp8" in quantization:
        raise ModelingError("fp8_requires_explicit_quant_block_and_scale_geometry")
    weight_default = quant.weight_format if quant else _quant_weight_dtype(quantization)
    activation_default = "bf16" if quant else _quant_activation_dtype(quantization)
    weight_dtype = _normalize_dtype(raw.get("weight_dtype", weight_default), "model.weight_dtype_invalid")
    activation_dtype = _normalize_dtype(raw.get("activation_dtype", activation_default), "model.activation_dtype_invalid")
    kv_dtype = _normalize_dtype(raw.get("kv_dtype", quant.kv_dtype if quant else "bf16"), "model.kv_dtype_invalid")
    compute_dtype = _normalize_dtype(raw.get("compute_dtype", activation_dtype), "model.compute_dtype_invalid")
    return quantization, Slot.of(quant) if quant is not None else EMPTY_SLOT, weight_dtype, activation_dtype, kv_dtype, compute_dtype


def parse_model_spec(value: JsonValue) -> ModelSpec:
    """Parse a raw model declaration, HF config, or catalog key into a frozen ``ModelSpec``."""
    model_record = _mapping(value, "model_invalid")
    if "layer_plans" not in model_record and (
        "hf_config" in model_record or any(key in model_record for key in ("model_type", "architectures", "text_config"))
    ):
        config = _mapping(model_record["hf_config"], "model.hf_config_invalid") if "hf_config" in model_record else model_record
        key = str(model_record.get("name", config.get("_name_or_path",
                  config.get("name", config.get("model_type", "external-model")))))
        model = build_model_spec(key, config)
        if "hf_config" in model_record:
            overrides = ModelSpec.canonicalize_fields({k: v for k, v in model_record.items() if k != "hf_config"})
            return apply_model_overrides(model, overrides)
        return model
    raw = ModelSpec.canonicalize_fields(model_record)
    if "layer_plans" in raw and not any(key in raw for key in ("catalog_key", "model_catalog_key", "preset")):
        return explicit_model(raw)
    _unknown(raw, set(_MODEL_ALLOWED_KEYS), "model")
    catalog_key = raw.get("catalog_key", raw.get("model_catalog_key", raw.get("preset")))
    if catalog_key is not None and not is_wire_null(catalog_key) and catalog_key:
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
    hidden = _int(raw.get("hidden_size", JsonNull.NULL), "model.hidden_size_required", minimum=1)
    heads = _int(raw.get("num_heads", raw.get("num_attention_heads", JsonNull.NULL)), "model.num_heads_required", minimum=1)
    head_dim = _int(raw.get("head_dim", hidden // heads if hidden % heads == 0 else 0), "model.head_dim_required", minimum=1)
    num_kv_heads = _int(raw.get("num_kv_heads", raw.get("num_key_value_heads", heads)), "model.num_kv_heads_invalid", minimum=1)
    if attention == "gqa" and heads % num_kv_heads != 0:
        raise ModelingError(f"model.gqa_group_not_integral:{heads}%{num_kv_heads}")
    mla_raw = raw.get("mla", JsonNull.NULL)
    if is_wire_null(mla_raw) and any(
        key in raw for key in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "v_head_dim")
    ):
        mla_raw = {key: raw[key] for key in (
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "o_lora_rank", "o_groups", "index_topk", "index_head_dim",
            "index_n_heads", "compress_ratio", "sliding_window",
        ) if key in raw}
    mla = MlaSpec.from_mapping(mla_raw) if not is_wire_null(mla_raw) else None
    if attention == "mla" and mla is None:
        raise ModelingError("model.mla_required")
    quantization, quant, weight_dtype, activation_dtype, kv_dtype, compute_dtype = _parse_quant_and_dtypes(raw)
    layers = _int(raw.get("layers", JsonNull.NULL), "model.layers_required", minimum=1)
    intermediate = _int(raw.get("intermediate_size", raw.get("ffn_intermediate_size", JsonNull.NULL)), "model.intermediate_size_required", minimum=1)
    vocab = _int(raw.get("vocab_size", JsonNull.NULL), "model.vocab_size_required", minimum=1)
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
        expert_routing_source=routing_source, mla=Slot.of(mla) if mla is not None else EMPTY_SLOT,
        norm_eps=wire_number(raw.get("norm_eps", DEFAULT_NORM_EPS), "model_norm_eps_invalid"),
        quant=quant,
        vision=decode_slot(raw.get("vision", JsonNull.NULL), _vision_record, "model_vision_invalid"),
        auxiliary=decode_slot(raw.get("auxiliary", JsonNull.NULL), _auxiliary, "model_auxiliary_invalid"),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        metadata=_metadata(raw),
        accounting_scope=str(raw.get("accounting_scope", "text_backbone")),
        zero_expert_num=_int(raw.get("zero_expert_num", 0), "model.zero_expert_num_invalid"),
    )


__all__ = (
    "apply_model_overrides",
    "auxiliary",
    "engram",
    "explicit_model",
    "immutable_sequences",
    "override_catalog",
    "parse_model_spec",
)
