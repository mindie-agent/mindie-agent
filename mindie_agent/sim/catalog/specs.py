# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model-family catalog assembly for the nine se-tools models.

[Role]
  Select the family adapter, assemble body-only LayerPlan schedules plus typed
  quantization/draft/vision/Engram records, exact body parameter/weight totals
  and catalog facts.  Family semantics live in per-family modules.

[Invariants]
  * ``model.layers`` and ``layer_plans`` contain body layers only; optional
    draft/MTP is stored in ``auxiliary`` and never runs on a plain forward.
  * DeepSeek Pro and archived 10T share semantics but keep distinct identities.
  * Missing dimensions raise; no zero placeholder weights.
  * Weight/cache/state values are declared geometry, not measured traffic.

[Timeouts & Locks]
  Pure config parsing; no I/O beyond the caller's already-read mapping.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Protocol

from mindie_agent.sim.catalog.config import (
    _UNMERGED_SHIPPING_PROFILES,
    _int,
    _language_model_only,
    _model_identity,
    _profile,
    _with_language_model_scope,
    flatten_config,
    update_catalog_facts,
)
from mindie_agent.sim.catalog.deepseek import _aux_deepseek, _deepseek_dims, _deepseek_plans
from mindie_agent.sim.catalog.glm import _aux_glm, _glm_plans
from mindie_agent.sim.catalog.kimi import _aux_kimi, _kimi_plans
from mindie_agent.sim.catalog.quant import (
    _quant_bf16,
    _quant_deepseek,
    _quant_glm,
    _quant_kimi,
)
from mindie_agent.sim.catalog.qwen import (
    _aux_dspark,
    _aux_qwen,
    _dspark_plans,
    _qwen_normalization,
    _qwen_plans,
)
from mindie_agent.sim.catalog.vision import _engram, _vision_kimi, _vision_qwen, _vision_v41
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    WireFields,
    is_wire_null,
    wire_array,
    wire_integer,
    wire_number,
    wire_required_integer,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AttentionExecutionHint,
    AuxiliarySpec,
    EngramSpec,
    EngramStorageMode,
    QuantSpec,
    VisionSpec,
    hydrate_model_cache_policy_bridge,
    hydrate_model_coverage_bridge,
    hydrate_model_lowering_hints_bridge,
    hydrate_model_scalars_bridge,
    merge_source,
)

from .model_facts import with_catalog_facts, with_weight_facts

DEEPSEEK_V4_COMPRESS_RATIO = 4
DEEPSEEK_V41_COMPRESS_RATIO = 2
DEEPSEEK_V4_COMPRESSOR_WIDTH = 2
DEEPSEEK_V41_COMPRESSOR_STATE_ROWS = 32
COMPRESSED_STATE_ROW_FACTOR = 2
DEFAULT_CANDIDATE_BLOCK_SIZE = 8
DEFAULT_CANDIDATE_TOPK_BLOCKS = 2048
ENGRAM_SOURCE_ROW_BYTES = 264


class _NativeCoverage(Protocol):
    def __call__(
        self, config: Mapping[str, JsonValue], gaps: Sequence[str], *,
        plans: Sequence[LayerPlan], quant: QuantSpec, consumed: frozenset[str] = frozenset(),
    ) -> tuple[tuple[str, JsonValue], ...]: ...


def _model_config(config: Mapping[str, JsonValue]) -> tuple[JsonObject, Slot[JsonObject]]:
    text = config.get("text_config")
    vision = config.get("vision_config")
    merged = {**config, **text} if isinstance(text, dict) else dict(config)
    return merged, Slot.of(vision) if isinstance(vision, dict) else EMPTY_SLOT


def build_model_spec(
    key: str, config: Mapping[str, JsonValue], *,
    language_model_only: bool = False, open_modeling: bool = False,
) -> ModelSpec:
    """Lower one raw config and declare its native auxiliary plans once."""
    from .draft import declare_native_auxiliary_plans
    model = _build_model_spec(
        key, config, language_model_only=_language_model_only(config, language_model_only),
        open_modeling=open_modeling,
    )
    c, vision = _model_config(config)
    architectures, model_types = _model_identity(config, c)
    model = replace(model, catalog_facts=update_catalog_facts(model.catalog_facts, {
        "architectures": list(architectures),
        "declared_model_types": list(model_types),
        "use_cla": c.get("use_cla") is True,
        "vision_declared": (
            vision.present or bool(config.get("vision_tower")) or any(name.endswith("_vl") for name in model_types)
        ),
    }))
    facts = dict(model.catalog_facts)
    if "normalization" not in facts and (
            bool(c.get("use_gemma_norm")) or bool(c.get("apply_layernorm_1p"))):
        # Gemma-style ``(1 + gamma)`` normalization is a declared model
        # semantic regardless of the family adapter that assembled the plans.
        model = with_catalog_facts(model, list(model.catalog_facts) + [(
            "normalization",
            {"norm_weight_offset": 1.0,
             "norm_multiply_before_output_cast": True,
             "source": {"declaration": "use_gemma_norm_or_apply_layernorm_1p"}},
        )])
    return declare_native_auxiliary_plans(model)


def _dispatch_family_adapter(
    family: str, config: Mapping[str, JsonValue], c: Mapping[str, JsonValue],
    vision_raw: Slot[JsonObject],
) -> tuple[list[LayerPlan], QuantSpec, str, str, Slot[AuxiliarySpec], Slot[VisionSpec], Slot[EngramSpec]]:
    """Select and run the native family adapter for one catalog profile."""
    if family == "deepseek_v41":
        return (
            _deepseek_plans(c, v41=True), _quant_deepseek(c, v41=True), "mla", "moe",
            Slot.of(_aux_deepseek(c, v41=True, d=_deepseek_dims(c, v41=True))),
            Slot.of(_vision_v41(config, c)) if vision_raw.present else EMPTY_SLOT, _engram(c),
        )
    if family == "deepseek_v4":
        return (
            _deepseek_plans(c, v41=False), _quant_deepseek(c, v41=False), "mla", "moe",
            Slot.of(_aux_deepseek(c, v41=False, d=_deepseek_dims(c, v41=False))), EMPTY_SLOT, EMPTY_SLOT,
        )
    if family == "kimi":
        return (
            _kimi_plans(config), _quant_kimi(c), "mla", "moe",
            Slot.of(_aux_kimi(c, config)), Slot.of(_vision_kimi(config, c)) if vision_raw.present else EMPTY_SLOT, EMPTY_SLOT,
        )
    if family == "kimi_dspark":
        plans = _dspark_plans(c)
        return (
            plans, _quant_bf16(c, name="bf16_dspark"),
            plans[0].attention if plans else "gqa", "dense", Slot.of(_aux_dspark(c)), EMPTY_SLOT, EMPTY_SLOT,
        )
    if family == "glm":
        return (_glm_plans(c), _quant_glm(c), "mla", "moe", Slot.of(_aux_glm(c)), EMPTY_SLOT, EMPTY_SLOT)
    if family == "qwen":
        return (
            _qwen_plans(c), _quant_bf16(c, name="bf16_qwen"), "gdn",
            "moe" if _int(c, "num_experts") else "dense", Slot.of(_aux_qwen(c)),
            Slot.of(_vision_qwen(config, c)) if vision_raw.present else EMPTY_SLOT, _engram(c),
        )
    raise ModelingError(f"model_catalog_profile_unsupported:{family}")


def _assemble_catalog_facts(
    *, family: str, config: Mapping[str, JsonValue], c: Mapping[str, JsonValue],
    plans: Sequence[LayerPlan], quant: QuantSpec, vision_raw: Slot[JsonObject],
    vision: Slot[VisionSpec], engram: Slot[EngramSpec],
    aux: Slot[AuxiliarySpec], state_bytes: float,
) -> list[tuple[str, JsonValue]]:
    """Build the canonical catalog_facts list for one lowered ModelSpec."""
    from .hf_config import declared_context, declared_rope

    rope: JsonObject = declared_rope(c)
    context: JsonObject = declared_context(c)
    facts: list[tuple[str, JsonValue]] = [
        ("profile", family),
        ("model_type", str(c.get("model_type", ""))),
        ("architectures", [str(v) for v in wire_array(config.get("architectures", []) or [], "invalid_architectures")]),
        ("body_layers", len(plans)),
        ("norm_eps", wire_number(c.get("rms_norm_eps", 1e-6) or 1e-6, "invalid_rms_norm_eps")),
        ("normalization", _qwen_normalization(c) if family == "qwen" else {}),
        ("native_one_based_attention", family == "kimi"),
        ("compress_ratios", [p.compress_ratio for p in plans]),
        ("attention_types", _counts(p.architecture for p in plans)),
        ("ffn_types", _counts(p.ffn for p in plans)),
        ("mla_layers", sum(1 for p in plans if p.attention == "mla")),
        ("gqa_layers", sum(1 for p in plans if p.attention == "gqa")),
        ("kda_layers", sum(1 for p in plans if p.attention == "kda")),
        ("gdn_layers", sum(1 for p in plans if p.attention == "gdn")),
        ("linear_layers", sum(1 for p in plans if p.attention in {"kda", "gdn"})),
        ("dense_layers", sum(1 for p in plans if p.ffn == "dense")),
        ("moe_layers", sum(1 for p in plans if p.ffn == "moe")),
        ("latent_moe_layers", sum(1 for p in plans if p.expert_latent_size > 0)),
        ("routed_expert_hidden_size", (
            JsonNull.NULL if is_wire_null(c.get("routed_expert_hidden_size", JsonNull.NULL))
            else wire_integer(c["routed_expert_hidden_size"], "invalid_routed_expert_hidden_size")
        )),
        ("indexer_layers", sum(1 for p in plans if p.indexer)),
        ("indexer_full_layers", sum(1 for p in plans if p.indexer and p.indexer_type in {"full", "c4"})),
        ("indexer_shared_layers", sum(1 for p in plans if p.indexer_type == "shared")),
        ("mtp_layers", aux.value.mtp.value.layers if aux.present and aux.value.mtp.present else 0),
        ("dspark_layers", aux.value.dspark.value.layers if aux.present and aux.value.dspark.present else 0),
        ("num_nextn_predict_layers", _int(c, "num_nextn_predict_layers")),
        ("dspark_target_layer_ids", [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("dspark_target_layer_ids", []) or [], "invalid_dspark_target_layer_ids")]),
        ("dspark_block_size", _int(c, "dspark_block_size")),
        ("dspark_markov_rank", _int(c, "dspark_markov_rank")),
        ("engram_layer_ids", [t.layer_id for t in engram.value.tables] if engram.present else []),
        ("engram_tables", len(engram.value.tables) if engram.present else 0),
        ("engram_storage_mode", engram.value.storage_mode if engram.present else ""),
        ("engram_runtime_row_bytes", engram.value.row_bytes if engram.present else 0),
        ("engram_source_row_bytes", ENGRAM_SOURCE_ROW_BYTES if engram.present else 0),
        ("state_bytes_per_request_unsharded", state_bytes),
        ("vision_config", vision_raw.value_or({})),
        ("vision_present", vision.present),
        ("vision", vision.value.to_dict() if vision.present else JsonNull.NULL),
        ("hc_mult", max((p.hc_mult for p in plans), default=0)),
        ("hc_sinkhorn_iters", max((p.hc_sinkhorn_iters for p in plans), default=0)),
        ("hyper_connections", any(p.hyper_connections for p in plans)),
        ("residual_block_size", max((p.residual_block_size for p in plans), default=0)),
        ("num_hash_layers", _int(c, "num_hash_layers")),
        ("sliding_window", max((p.window for p in plans), default=0)),
        ("o_groups", max((p.o_groups for p in plans), default=0)),
        ("o_lora_rank", max((p.o_lora_rank for p in plans), default=0)),
        ("index_topk", _int(c, "index_topk")),
        ("index_head_dim", _int(c, "index_head_dim")),
        ("index_n_heads", _int(c, "index_n_heads")),
        ("candidate_source_layer_id", _int(c, "candidate_source_layer_id", -1)),
        ("candidate_topk_blocks", _int(c, "candidate_topk_blocks")),
        ("candidate_block_size", _int(c, "candidate_block_size")),
        ("kv_source_layer_ids", [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("kv_source_layer_ids", []) or [], "invalid_kv_source_layer_ids")]),
        ("index_source_layer_ids", [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("index_source_layer_ids", []) or [], "invalid_index_source_layer_ids")]),
        ("quantization", quant.to_dict()),
        ("rope_parameters", rope),
        ("max_position_embeddings",
         wire_integer(context["max_position_embeddings"], "invalid_max_position_embeddings")
         if "max_position_embeddings" in context else 0),
        ("mlp_layer_types", [str(v) for v in wire_array(c.get("mlp_layer_types", []) or [], "invalid_mlp_layer_types")]),
        ("layer_types", [str(v) for v in wire_array(c.get("layer_types", []) or [], "invalid_layer_types")]),
        ("indexer_types", [str(v) for v in wire_array(c.get("indexer_types", []) or [], "invalid_indexer_types")]),
        ("dspark_n_routed_experts", _int(c, "dspark_n_routed_experts")),
        ("dspark_num_experts_per_tok", _int(c, "dspark_num_experts_per_tok")),
        ("auxiliary", aux.value.to_dict() if aux.present else JsonNull.NULL),
        ("source_scope", "structural_config_no_latency_labels"),
        ("hc_lowrank", max((p.hc_lowrank for p in plans), default=0)),
    ]
    return facts


def _normalize_family_plans(
    family: str, c: Mapping[str, JsonValue], plans: list[LayerPlan],
    engram: Slot[EngramSpec], coverage_gaps: list[str],
) -> list[LayerPlan]:
    """Attach canonical cache, compressor, indexer, shared-owner, and Engram fields."""
    from .composable import shared_owners

    plans = [replace(
        plan,
        cache_kind="window_compressed" if family in {"deepseek_v4", "deepseek_v41"} else "dense",
        compressor_kind=("gated_ring" if family == "deepseek_v41" else "weighted_pool")
                        if plan.compress_ratio else "none",
        compressor_width=(DEEPSEEK_V4_COMPRESSOR_WIDTH
                          if family == "deepseek_v4"
                          and plan.compress_ratio == DEEPSEEK_V4_COMPRESS_RATIO else 1),
        compressor_state_rows=(
            DEEPSEEK_V41_COMPRESSOR_STATE_ROWS
            if family == "deepseek_v41"
            and plan.compress_ratio == DEEPSEEK_V41_COMPRESS_RATIO
            else plan.compress_ratio
            * (COMPRESSED_STATE_ROW_FACTOR
               if plan.compress_ratio == DEEPSEEK_V4_COMPRESS_RATIO else 1)),
        index_input="compressed" if family == "deepseek_v41" else "hidden",
        index_query_per_layer=family == "glm" and plan.attention == "mla" and plan.indexer,
        index_heads=plan.index_heads or _int(c, "index_n_heads"),
        index_dim=plan.index_dim or _int(c, "index_head_dim"),
        index_topk=plan.index_topk or _int(c, "index_topk"),
        candidate_block_size=max(1, _int(c, "candidate_block_size",
                                                DEFAULT_CANDIDATE_BLOCK_SIZE)),
        candidate_topk_blocks=_int(c, "candidate_topk_blocks",
                                               DEFAULT_CANDIDATE_TOPK_BLOCKS),
        qk_norm=(plan.qk_norm or (family == "qwen" and plan.attention == "gqa")),
    ) for plan in plans]
    if family == "kimi" and c.get("dsa_config"):
        plans = [replace(plan, index_query_per_layer=plan.indexer) for plan in plans]
    owner_config = ({k: v for k, v in c.items() if k != "kv_source_layer_ids"}
                    if family == "deepseek_v41" else c)
    plans = shared_owners(owner_config, plans, coverage_gaps)
    if engram.present:
        engram_layers = {table.layer_id for table in engram.value.tables}
        plans = [
            replace(plan, engram=True) if plan.index in engram_layers else plan
            for plan in plans
        ]
    return plans


def _build_model_spec(
    key: str, config: Mapping[str, JsonValue], *,
    language_model_only: bool, open_modeling: bool,
) -> ModelSpec:
    c, vision_raw = _model_config(config)
    family = _profile(config, c)
    if family in _UNMERGED_SHIPPING_PROFILES - {"bailing_v3"}:
        raise ModelingError(f"model_shipping_architecture_unmerged:{family}")
    if family == "standalone_draft":
        raise ModelingError(f"model_standalone_draft_unsupported:{family}")
    if family in {"gemma4", "minimax_m3", "step5"}:
        from .fleet import build_fleet_model
        return build_fleet_model(key, config, family, language_model_only=language_model_only)
    if family.startswith("standard_") or family in {"diffusion_dit", "bailing_v3", "hunyuan_dense_v1"}:
        from .composable import build_composable
        return build_composable(
            key, config, family, language_model_only=language_model_only, open_modeling=open_modeling,
        )
    plans, quant, attention, ffn, aux, vision, engram = _dispatch_family_adapter(
        family, config, c, vision_raw,
    )
    from .hf_config import (
        declared_weight_dtype,
        native_coverage,
        resolve_native_formats,
        resolve_quant,
    )
    coverage_gaps: list[str] = []
    raw_quant = c.get("quantization_config")
    declared_quant = raw_quant if isinstance(raw_quant, dict) else {}
    quant_method = str(declared_quant.get("quant_method", ""))
    if declared_quant and (family == "qwen" or quant_method not in {"fp8", "compressed-tensors"}):
        resolve: Callable[[Mapping[str, JsonValue]], tuple[QuantSpec, list[str]]] = resolve_quant
        quant, quant_gaps = resolve(c)
        coverage_gaps.extend(quant_gaps)
    resolved_quant: QuantSpec = resolve_native_formats(quant, c)
    quant = resolved_quant
    declared_weight = declared_weight_dtype(c)
    plans = _normalize_family_plans(family, c, plans, engram, coverage_gaps)
    body_layers = len(plans)
    if body_layers <= 0:
        raise ModelingError("model_catalog_body_layers_empty")
    h = wire_required_integer(c, "hidden_size")
    heads = wire_required_integer(c, "num_attention_heads")
    head_dim = wire_integer(c.get("head_dim", 0) or (h // max(1, heads)), "invalid_head_dim")
    kv_heads = wire_integer(c.get("num_key_value_heads", heads) or heads, "invalid_num_key_value_heads")
    vocab = wire_required_integer(c, "vocab_size")
    intermediate = wire_integer(c.get("intermediate_size", 0) or c.get("moe_intermediate_size", 0) or 0, "invalid_intermediate_size")
    experts = _int(c, "n_routed_experts", _int(c, "num_experts"))
    top_k = _int(c, "num_experts_per_tok", _int(c, "num_experts_per_token"))
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "n_shared_experts", _int(c, "num_shared_experts"))
    mla = None
    mla_plans = [p for p in plans if p.attention == "mla"]
    if mla_plans:
        from mindie_agent.sim.schema.model import MlaSpec
        p = mla_plans[0]
        if p.kv_lora_rank <= 0:
            raise ModelingError("model_catalog_mla_dims_incomplete")
        mla = MlaSpec(
            p.q_lora_rank, p.kv_lora_rank, p.qk_nope_head_dim,
            p.qk_rope_head_dim, p.v_head_dim,
            o_lora_rank=p.o_lora_rank, o_groups=p.o_groups,
            index_topk=p.index_topk, index_head_dim=p.index_dim,
            index_n_heads=p.index_heads, compress_ratio=p.compress_ratio,
            sliding_window=p.window,
        )
    state_bytes = float(sum(plan.state_bytes_total for plan in plans))
    if engram.present:
        raw_mode = WireFields(c, "model.config").text("engram_storage_mode", quant.engram_table_mode)
        try:
            storage_mode = EngramStorageMode(raw_mode)
        except ValueError as exc:
            raise ModelingError(f"model_config_engram_storage_mode_unsupported:{raw_mode}") from exc
        if storage_mode is EngramStorageMode.SOURCE_FP8_E8M0:
            raise ModelingError(f"model_config_engram_storage_mode_unsupported:{storage_mode}")
        quant = replace(quant, engram_table_mode=storage_mode)
        engram = Slot.of(replace(engram.value, storage_mode=storage_mode))
    resolved_intermediate = intermediate or moe_i
    if resolved_intermediate <= 0:
        raise ModelingError("model_config_intermediate_size_missing")
    native_dtype = quant.native_format
    if not native_dtype.strip():
        raise ModelingError(f"model_catalog_native_dtype_required:{key}")
    coverage: _NativeCoverage = native_coverage
    dsa = c.get("dsa_config")
    consumed: set[str] = set()
    if family == "kimi":
        if isinstance(dsa, dict) and dsa and dsa.keys() <= {
            "dsa_layers", "index_num_heads", "index_head_dim", "index_topk", "index_rope_dim", "index_topk_freq",
        }:
            consumed.add("dsa_config")
        if c.get("dspark_attention_kind") == "mla" and aux.present and aux.value.dspark.present:
            consumed.add("dspark_attention_kind")
    coverage_entries = coverage(config, coverage_gaps, plans=plans, quant=quant, consumed=frozenset(consumed))
    (
        m_repo, m_src_type, m_domain, m_use_cla, m_lm_only, m_ckpt_quant, m_max_pos, m_mrope,
    ) = hydrate_model_scalars_bridge(coverage_entries)
    typed_coverage = hydrate_model_coverage_bridge(coverage_entries)
    typed_cache_policy = hydrate_model_cache_policy_bridge(coverage_entries)
    typed_lowering_hints = hydrate_model_lowering_hints_bridge(coverage_entries)
    model = ModelSpec(
        name=key, layers=body_layers, hidden_size=h, num_heads=heads,
        head_dim=head_dim, intermediate_size=resolved_intermediate,
        vocab_size=vocab, attention=attention, ffn=ffn, num_kv_heads=kv_heads,
        activation_dtype=native_dtype,
        weight_dtype=(declared_weight
                      if declared_weight in {"bf16", "fp16", "fp32"}
                      and not declared_quant else native_dtype),
        kv_dtype=quant.kv_dtype,
        compute_dtype=native_dtype,
        norm_eps=wire_number(c.get("rms_norm_eps", 1e-6) or 1e-6, "invalid_rms_norm_eps"),
        quantization=quant.name, num_experts=experts, top_k=top_k,
        moe_intermediate_size=moe_i, num_shared_experts=shared,
        expert_routing=(), mla=Slot.of(mla) if mla is not None else EMPTY_SLOT, layer_plans=tuple(plans),
        state_bytes_per_request=state_bytes,
        body_layers=body_layers, quant=Slot.of(quant), vision=vision,
        engram=engram, auxiliary=aux,
        tie_word_embeddings=bool(c.get("tie_word_embeddings", False)),
        checkpoint_repo_id=m_repo,
        source_model_type=m_src_type,
        domain=m_domain,
        use_cla=m_use_cla,
        language_model_only=m_lm_only,
        checkpoint_quant_declared=m_ckpt_quant,
        max_position_embeddings=m_max_pos,
        mrope_section=m_mrope,
        coverage=typed_coverage,
        cache_policy=typed_cache_policy,
        lowering_hints=typed_lowering_hints,
    )
    if family == "kimi" and isinstance(dsa, dict) and dsa:
        index_rope_dim = wire_integer(dsa["index_rope_dim"], "invalid_index_rope_dim") if "index_rope_dim" in dsa else 0
        next_policy = replace(
            model.cache_policy,
            cache_allocator="paired_sfa",
            attention_execution=Slot.of(AttentionExecutionHint(
                dcp_indexer_sharded=True,
                dcp_output_merge="alltoall",
                recurrent_context_sharded=False,
                index_rope_dim=index_rope_dim,
            )),
        )
        model = replace(model, cache_policy=next_policy)
    facts = _assemble_catalog_facts(
        family=family, config=config, c=c, plans=plans, quant=quant,
        vision_raw=vision_raw, vision=vision, engram=engram, aux=aux,
        state_bytes=state_bytes,
    )
    return with_weight_facts(with_catalog_facts(
        _with_language_model_scope(model, language_model_only), facts,
    ))


def _counts(values: Iterable[str]) -> JsonObject:
    result: dict[str, int] = {}
    for value in values:
        result[str(value)] = result.get(str(value), 0) + 1
    return {key: value for key, value in result.items()}


__all__ = ["build_model_spec", "flatten_config", "merge_source"]
