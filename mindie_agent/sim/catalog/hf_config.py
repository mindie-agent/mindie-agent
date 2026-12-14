# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural normalization of external transformer configuration mappings.

[Role] Resolve aliases, declared precision, rope/context geometry and
  per-value formats without loading weights.
[Invariants] Unknown fields remain visible; absent quantization geometry is an
  explicit native-precision proxy, never invented packing or measured timing.
[Timeouts & Locks] Pure bounded config mappings; no locks or device work.
[Side-Effect Policy] Returns new mappings and immutable quantization records.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

from mindie_agent.sim.catalog.config import (
    _float,
    _int,
    _required_int,
    config_mapping,
    config_sequence,
)
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, DTypeCode
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec, TransformSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    is_wire_null,
    project_json,
    wire_integer,
    wire_number,
)
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import (
    OverrideFields,
    QuantSpec,
    layer_overrides_from_mapping,
)

from .config import expand_family_defaults, flatten_config
from .hf_value_formats import (
    _plan_matrix_roles as _plan_matrix_roles,
)
from .hf_value_formats import (
    _role_value_formats as _role_value_formats,
)
from .hf_value_formats import (
    declared_weight_dtype as declared_weight_dtype,
)
from .hf_value_formats import (
    model_value_formats as model_value_formats,
)
from .hf_value_formats import (
    native_dtype,
    normalize_declared_format,
)
from .hf_value_formats import (
    resolve_native_formats as resolve_native_formats,
)

_NON_LINEAR_EXCLUSION_ROLES = frozenset({
    "lm_head", "embedding", "norm", "router", "indexer_weights", "mtp",
    "vision", "projector",
})
_DENSE_MLP_PROJECTION_ROLES = frozenset({
    "dense_mlp.gate", "dense_mlp.up", "dense_mlp.down",
})
_FP8_APPLICABLE_EXCLUSION_ROLES = (
    _NON_LINEAR_EXCLUSION_ROLES
    | _DENSE_MLP_PROJECTION_ROLES
    | frozenset({"dense_mlp"})
)
_EXCLUSION_ROLE_EXPANSIONS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "dense_mlp.gate_up": ("dense_mlp.gate", "dense_mlp.up"),
})
_REGEX_META_CHARS = frozenset("[]?+{}")
_PARAM_LEAF_SEGMENTS = frozenset({"weight", "bias"})

_ROLE_EXCLUSION_RULES: tuple[tuple[str, tuple[str, ...], frozenset[str]], ...] = (
    ("lm_head", ("lm_head", "shared_head.head"), frozenset({"lm_head", "shared_head", "head"})),
    (
        "embedding",
        ("embed_tokens", "embedding", "wte", "word_embeddings"),
        frozenset({"embed_tokens", "embedding", "wte", "word_embeddings"}),
    ),
    (
        "vision",
        ("vision_tower", "visual", "vision_model", "vision_encoder", "vision"),
        frozenset({
            "vision_tower", "visual", "vision_model", "vision_encoder", "vision",
            "blocks", "encoder", "patch_embed", "attn", "mlp", "norm", "norm0",
            "norm1", "norm2", "proj", "qkv", "wqkv", "wo", "fc0", "fc1",
            "linear_fc1", "linear_fc2", "pos_emb", "pos_embed", "final_layernorm",
            "merger", "patch_merger", "spatial_merge", "deepstack_merger_list",
        }),
    ),
    (
        "projector",
        ("mm_projector", "multi_modal_projector", "visual_projector", "projector"),
        frozenset({
            "mm_projector", "multi_modal_projector", "visual_projector",
            "projector", "proj", "post_norm", "linear_1", "linear_2", "merger",
        }),
    ),
    (
        "norm",
        (
            "norm", "layernorm", "input_layernorm", "post_attention_layernorm",
            "q_a_layernorm", "kv_a_layernorm", "rms_norm", "k_norm", "q_norm",
            "enorm", "hnorm", "shared_head.norm",
        ),
        frozenset({
            "norm", "layernorm", "input_layernorm", "post_attention_layernorm",
            "q_a_layernorm", "kv_a_layernorm", "rms_norm", "self_attn",
            "k_norm", "q_norm", "enorm", "hnorm", "shared_head", "indexer",
        }),
    ),
    (
        "router",
        (
            "mlp.gate", "block_sparse_moe.gate", "mlp.shared_expert_gate",
            "shared_expert_gate", "mlp.gate.e_score_correction_bias", "router",
        ),
        frozenset({
            "mlp", "block_sparse_moe", "gate", "shared_expert_gate",
            "e_score_correction_bias", "router",
        }),
    ),
    (
        "indexer_weights",
        ("self_attn.indexers_proj", "indexers_proj", "indexer.weights_proj", "weights_proj"),
        frozenset({"self_attn", "indexer", "indexers_proj", "weights_proj"}),
    ),
    (
        "mtp",
        ("eh_proj",),
        frozenset({"eh_proj", "mtp"}),
    ),
    (
        "attention",
        ("self_attn", "attention"),
        frozenset({
            "self_attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj",
            "qkv_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
            "wq_a", "wq_b", "wkv_a", "wkv_b", "wo",
        }),
    ),
    (
        "dense_mlp.gate",
        ("mlp.gate_proj", "ffn.gate_proj", "mlp.w1", "ffn.w1", "dense_mlp.gate"),
        frozenset({"mlp", "ffn", "gate_proj", "w1", "dense_mlp", "gate"}),
    ),
    (
        "dense_mlp.up",
        ("mlp.up_proj", "ffn.up_proj", "mlp.w3", "ffn.w3", "dense_mlp.up"),
        frozenset({"mlp", "ffn", "up_proj", "w3", "dense_mlp", "up"}),
    ),
    (
        "dense_mlp.down",
        ("mlp.down_proj", "ffn.down_proj", "mlp.w2", "ffn.w2", "dense_mlp.down"),
        frozenset({"mlp", "ffn", "down_proj", "w2", "dense_mlp", "down"}),
    ),
    (
        "dense_mlp.gate_up",
        ("mlp.gate_up_proj", "ffn.gate_up_proj", "dense_mlp.gate_up"),
        frozenset({"mlp", "ffn", "gate_up_proj", "dense_mlp", "gate_up"}),
    ),
    (
        "dense_mlp",
        ("dense_mlp",),
        frozenset({"dense_mlp"}),
    ),
    (
        "gdn",
        ("linear_attn",),
        frozenset({
            "linear_attn", "in_proj_qkv", "in_proj_qkvz", "in_proj_z",
            "in_proj_ba", "out_proj", "conv1d",
        }),
    ),
    (
        "shared_expert",
        ("shared_experts", "shared_expert"),
        frozenset({"mlp", "shared_experts", "shared_expert"}),
    ),
    (
        "routed_expert",
        ("mlp.experts", "experts", "routed_expert"),
        frozenset({"mlp", "experts", "routed_expert"}),
    ),
)


def _expand_simple_alternation(text: str) -> tuple[str, ...]:
    """Expand at most one simple ``(a|b|...)`` regex alternation group cleanly."""
    if "(" not in text and ")" not in text and "|" not in text:
        return (text,)
    open_idx = text.find("(")
    close_idx = text.find(")", open_idx + 1) if open_idx >= 0 else -1
    if open_idx < 0 or close_idx < 0:
        return ()
    prefix, body, suffix = text[:open_idx], text[open_idx + 1:close_idx], text[close_idx + 1:]
    if any(ch in prefix or ch in suffix for ch in "()|") or "(" in body or ")" in body:
        return ()
    parts = [part.strip() for part in body.split("|") if part.strip()]
    return tuple(f"{prefix}{part}{suffix}" for part in parts) if parts else ()


def _classify_plain_exclusion(lower: str) -> str:
    segments = [
        seg for seg in lower.strip("^$").replace("*", ".").split(".")
        if seg and seg not in {"model", "language_model", "text_model", "layers"} and not seg.isdigit()
    ]
    if len(segments) > 1 and segments[-1] in _PARAM_LEAF_SEGMENTS:
        segments = segments[:-1]
    if not segments:
        return ""
    joined = ".".join(segments)
    seg_set = set(segments)
    matched: list[str] = []
    for role, triggers, allowed in _ROLE_EXCLUSION_RULES:
        if seg_set.issubset(allowed) and (
            joined in triggers or any(seg in triggers for seg in segments)
        ):
            matched.append(role)
    return matched[0] if len(matched) == 1 else ""


def _classify_exclusion_pattern(pattern: str) -> tuple[str, ...]:
    raw = str(pattern).strip()
    if not raw:
        return ()
    is_regex = raw.startswith("re:")
    cleaned = raw[3:] if is_regex else raw
    lower = (
        cleaned.lower()
        .replace("\\.", ".")
        .replace("\\d+", "*")
        .replace("\\d*", "*")
        .replace("[0-9]+", "*")
        .replace("[0-9]*", "*")
        .replace("\\d", "*")
    )
    if any(ch in lower for ch in _REGEX_META_CHARS) or "\\" in lower:
        return ()
    if not is_regex and any(ch in lower for ch in "()|"):
        return ()
    variants = _expand_simple_alternation(lower) if is_regex else (lower,)
    if not variants:
        return ()
    expanded: list[str] = []
    for variant in variants:
        role = _classify_plain_exclusion(variant)
        if not role:
            return ()
        for item in _EXCLUSION_ROLE_EXPANSIONS.get(role, (role,)):
            if item not in expanded:
                expanded.append(item)
    if _DENSE_MLP_PROJECTION_ROLES.issubset(expanded):
        collapsed = [item for item in expanded if item not in _DENSE_MLP_PROJECTION_ROLES]
        if "dense_mlp" not in collapsed:
            collapsed.append("dense_mlp")
        return tuple(collapsed)
    return tuple(expanded)


_INDEXED_LAYER_ATTN_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:self_attn|linear_attn|attention)(?:\.|$)"
)
_INDEXED_LAYER_PATH_RE = re.compile(
    r"^(?:(?:model|language_model|text_model)\.)*layers\.(\d+)\.(.+)$"
)
_INDEXED_SKIP_ROLES = frozenset({
    "norm", "router", "lm_head", "embedding", "vision", "projector",
})
_FP32_SCALE_BYTES = 4


def _is_indexed_layer_attention_exclusion(pattern: str) -> bool:
    """True for concrete per-layer attention exclusions without wildcards."""
    raw = str(pattern).strip().lower()
    if not raw or "*" in raw or any(ch in raw for ch in _REGEX_META_CHARS):
        return False
    return _INDEXED_LAYER_ATTN_RE.search(raw) is not None


def _indexed_subpath_categories(
    raw_lower: str,
    subpath: str,
    *,
    has_mla: bool,
    has_kda: bool,
) -> tuple[str, ...]:
    if subpath in {"self_attn", "attention", "attn"}:
        if has_mla:
            return ("mla", "mla_absorb")
        return ("kda",) if has_kda else ("attn",)
    if subpath == "linear_attn":
        return ("gdn",)
    if subpath in {"mlp", "ffn"}:
        return ("dense_mlp", "shared_expert", "routed_expert")
    if subpath in {"mlp.experts", "moe.experts", "block_sparse_moe.experts", "experts"}:
        return ("routed_expert",)
    if subpath in {"mlp.shared_experts", "mlp.shared_expert", "share_expert", "shared_experts", "shared_expert"}:
        return ("shared_expert",)
    from .checkpoint_reader import classify_tensor_categories

    return tuple(
        cat for cat in classify_tensor_categories(raw_lower, has_mla=has_mla, has_kda=has_kda)
        if cat not in _INDEXED_SKIP_ROLES
    )


_INDEXED_LAYER_EXPERT_RE = re.compile(r"\bexperts\.(\d+)(?:\.|$)")


def resolve_indexed_layer_exclusions(
    patterns: Sequence[str],
    *,
    native: str,
    has_mla: bool = False,
    has_kda: bool = False,
    num_experts: int = 0,
) -> tuple[JsonObject, tuple[str, ...]]:
    """Map concrete per-layer module exclusions onto ``layer_quant_overrides.native_layers``."""
    native_layers: dict[str, dict[str, JsonObject]] = {}
    partial_experts: dict[tuple[int, str], set[int]] = {}
    remaining: list[str] = []
    float_fields: JsonObject = {"weight_format": native, "activation_format": native}
    for item in patterns or ():
        pattern = str(item)
        raw = pattern.strip()
        lower = raw.lower()
        if (
            not lower
            or lower.startswith("re:")
            or "*" in lower
            or "\\" in lower
            or any(ch in lower for ch in _REGEX_META_CHARS)
            or any(ch in lower for ch in "()|")
        ):
            remaining.append(pattern)
            continue
        match = _INDEXED_LAYER_PATH_RE.match(lower)
        if match is None:
            remaining.append(pattern)
            continue
        layer_idx = int(match.group(1))
        subpath: str = match.group(2)
        for suffix in (".weight", ".bias"):
            if subpath.endswith(suffix):
                subpath = subpath.removesuffix(suffix)
        if _classify_plain_exclusion(subpath) in _NON_LINEAR_EXCLUSION_ROLES:
            remaining.append(pattern)
            continue
        cats = _indexed_subpath_categories(lower, subpath, has_mla=has_mla, has_kda=has_kda)
        if not cats:
            remaining.append(pattern)
            continue
        exp_match = _INDEXED_LAYER_EXPERT_RE.search(subpath)
        if exp_match is not None:
            eid = int(exp_match.group(1))
            for cat in cats:
                partial_experts.setdefault((layer_idx, cat), set()).add(eid)
            continue
        entry = native_layers.setdefault(str(layer_idx), {"category_overrides": {}})
        for cat in cats:
            entry["category_overrides"][cat] = dict(float_fields)
    for entry in native_layers.values():
        cat_map = entry["category_overrides"]
        if _DENSE_MLP_PROJECTION_ROLES.issubset(cat_map):
            sub_vals = [cat_map[sub] for sub in ("dense_mlp.gate", "dense_mlp.up", "dense_mlp.down")]
            if sub_vals[0] == sub_vals[1] == sub_vals[2]:
                for sub in _DENSE_MLP_PROJECTION_ROLES:
                    cat_map.pop(sub, None)
                cat_map["dense_mlp"] = sub_vals[0]
    for (layer_idx, cat), eids in sorted(partial_experts.items()):
        sorted_ids = sorted(eids)
        count = max(int(num_experts or 0), sorted_ids[-1] + 1)
        entry = native_layers.setdefault(str(layer_idx), {"category_overrides": {}})
        cat_entry = dict(config_mapping(entry["category_overrides"].get(cat, JsonNull.NULL)))
        cat_entry["expert_quant_count"] = count
        cat_entry["expert_quant_overrides"] = [
            {"expert_indices": [key for key in sorted_ids], "fields": dict(float_fields)},
        ]
        entry["category_overrides"][cat] = cat_entry
    layer_overrides: JsonObject = {
        "native_layers": {layer: {key: value for key, value in entry.items()}
                          for layer, entry in native_layers.items()}
    } if native_layers else {}
    return layer_overrides, tuple(remaining)


def _config_arch_flags(c: Mapping[str, JsonValue]) -> tuple[bool, bool]:
    has_mla = bool(c.get("kv_lora_rank"))
    sched = config_sequence(c.get("layer_attention_schedule", c.get("layer_types", JsonNull.NULL)),
                            "layer_attention_schedule")
    has_kda = str(c.get("attention_type", "")).lower() == "kda" or any(
        "kda" in str(item).lower() for item in sched
    )
    return has_mla, has_kda


def resolve_role_exclusions(
    patterns: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Map unambiguous standard HF module exclusion patterns to simulator roles."""
    roles: list[str] = []
    unresolved: list[str] = []
    for item in patterns or ():
        pattern = str(item)
        matched = _classify_exclusion_pattern(pattern)
        if not matched:
            unresolved.append(pattern)
            continue
        for role in matched:
            if role not in roles:
                roles.append(role)
    return tuple(roles), tuple(unresolved)


ALIASES = MappingProxyType({
    "num_hidden_layers": ("num_layers", "n_layer"),
    "hidden_size": ("d_model", "n_embd"),
    "num_attention_heads": ("n_heads", "n_head"),
    "num_key_value_heads": ("multi_query_group_num", "num_attention_groups"),
    "head_dim": ("kv_channels",),
    "intermediate_size": ("ffn_hidden_size", "ffn_dim"),
    "vocab_size": ("padded_vocab_size",),
    "n_routed_experts": ("num_routed_experts", "num_local_experts",
                         "num_experts", "moe_num_experts"),
    "num_experts_per_tok": ("top_k", "num_experts_per_token", "moe_top_k",
                            "moe_topk", "top_k_experts"),
    "moe_intermediate_size": ("expert_ffn_hidden_size", "expert_intermediate_size"),
    "n_shared_experts": ("num_shared_experts",),
    "first_k_dense_replace": ("first_k_dense_layers",),
    "shared_expert_intermediate_size": ("shared_intermediate_size", "share_expert_dim"),
})

# Training/tokenizer/provenance settings do not add inference work. Other
# unconsumed keys are retained as gaps; an adapter can explicitly claim a key.
PASSIVE_FIELDS = frozenset(["architectures", "model_type", "name", "model_key", "family", "_name_or_path", "_commit_hash", "_torchspec_version", "_attn_implementation", "_attn_implementation_autoset", "auto_map", "transformers_version", "torch_dtype", "dtype", "activation_dtype", "weight_dtype", "kv_dtype", "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range", "attention_dropout", "hidden_dropout", "classifier_dropout", "use_cache", "return_dict", "output_attentions", "output_hidden_states", "output_router_logits", "router_aux_loss_coef", "aux_loss_alpha", "seq_aux", "router_jitter_noise", "max_position_embeddings", "max_seq_len", "max_position_embedding", "model_max_length", "rope_theta", "rms_norm_eps", "layer_norm_epsilon", "_from_model_config", "z_loss_weight", "attention_bias", "mlp_bias", "torchscript", "pretraining_tp", "ep_size", "rope_interleave", "indexer_rope_interleave", "rope_parameters", "provenance", "compress_rope_theta", "dspark_noise_token_id", "hc_eps", "mtp_use_dedicated_embeddings", "language_model_only", "vision_start_token_id", "vision_end_token_id", "vision_token_id", "image_placeholder", "ignore_index", "bad_words_ids", "begin_suppress_tokens", "decoder_start_token_id", "diversity_penalty", "do_sample", "early_stopping", "encoder_no_repeat_ngram_size", "exponential_decay_length_penalty", "finetuning_task", "forced_bos_token_id", "forced_eos_token_id", "id2label", "label2id", "length_penalty", "max_length", "min_length", "no_repeat_ngram_size", "num_beam_groups", "num_beams", "num_return_sequences", "output_scores", "prefix", "problem_type", "remove_invalid_values", "repetition_penalty", "return_dict_in_generate", "sep_token_id", "suppress_tokens", "task_specific_params", "temperature", "tf_legacy_loss", "tokenizer_class", "top_p", "typical_p", "use_bfloat16", "use_unified_vision_chunk", "video_placeholder", "media_placeholder_token_id", "image_grid_pinpoints", "image_seq_length", "img_token_compression_config", "multimodal_projector_bias", "num_reward_heads", "process_image_mode", "projector_hidden_act", "projector_hidden_size", "vision_feature_layer", "vision_feature_select_strategy", "audio_config", "audio_token_id", "boa_token_id", "boi_token_id", "eoa_token_id", "eoa_token_index", "eoi_token_id", "vision_soft_tokens_per_image", "im_end_token", "im_patch_token", "im_start_token", "image_token_len", "patch_token_len", "projector_bias", "understand_projector_stride", "use_im_start_end", "vision_select_layer", "att_impl_type", "attention_other_setting", "fp32_residual_connection", "head_dim_full_attention", "head_dim_sliding_attention", "num_attention_groups_full_attention", "num_attention_groups_sliding_attention", "num_sliding_attention_heads", "need_fp32_gate", "norm_dtype", "norm_expert_weight", "yarn_only_types", "use_double_wide_mlp", "use_bidirectional_attention", "final_logit_softcapping", "vocab_size_per_layer_input", "make_ngram_vocab_size_divisible_by"])

_FALSY_DEFAULT_FIELDS = frozenset({
    "add_cross_attention", "chunk_size_feed_forward",
    "cross_attention_hidden_size", "is_decoder", "is_encoder_decoder",
    "pruned_heads", "tie_encoder_decoder",
})

STRUCTURAL_FIELDS = frozenset(ALIASES) | frozenset(v for names in ALIASES.values() for v in names) | frozenset(["head_dim", "intermediate_size", "moe_intermediate_size", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "layer_types", "layer_attention_schedule", "attention_type", "ffn_type", "hidden_act", "first_k_dense_replace", "moe_layer_freq", "mlp_only_layers", "moe_layers_enum", "scoring_func", "norm_topk_prob", "topk_method", "n_group", "topk_group", "routed_scaling_factor", "num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", "shared_expert_intermediate_size", "shared_expert_gate", "latent_moe_hidden_size", "routed_expert_hidden_size", "linear_attention_config", "linear_attn_config", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "attn_output_gate", "output_gate_type", "full_attention_interval", "mamba_ssm_dtype", "qk_norm", "use_qk_norm", "sliding_window", "use_sliding_window", "max_window_layers", "decoder_sparse_step", "kv_owner_layers", "kv_source_layer_ids", "kv_consumer_to_owner", "quantization_config", "quantization", "text_config", "vision_config", "rope_scaling", "qkv_bias", "partial_rotary_factor", "qk_head_dim", "moe_renormalize", "moe_router_activation_func", "num_expert_group", "use_grouped_topk", "block_size", "markov_rank", "num_target_layers", "sparse_attention_config", "ngram_embedding", "zero_expert_num", "dit_config", "double_stream_layers", "single_stream_layers", "swiglu_limit", "attention_output_gate", "dense_intermediate_size", "num_mtp_modules", "attention_k_eq_v", "enable_moe_block", "global_head_dim", "hidden_activation", "hidden_size_per_layer_input", "num_global_key_value_heads", "moe_layer_list"])

NATIVE_ADAPTER_FIELDS = frozenset(["activation_situ_beta", "activation_situ_linear_beta", "attn_res_block_size", "candidate_block_size", "candidate_source_layer_id", "candidate_topk_blocks", "compress_ratios", "deepstack_visual_indexes", "dflash_config", "downsample_ratio", "dspark_block_size", "dspark_config", "dspark_ffn_hidden_size", "dspark_markov_rank", "dspark_n_routed_experts", "dspark_num_experts_per_tok", "dspark_num_hidden_layers", "dspark_sliding_window", "dspark_target_layer_ids", "enable_confidence_head", "engram_head_dim", "engram_layer_ids", "engram_max_ngram_size", "engram_n_heads", "engram_num_embeddings", "engram_pad_token_id", "engram_storage_mode", "expert_dtype", "hc_mult", "hc_sinkhorn_iters", "image_token_id", "index_head_dim", "index_n_heads", "index_source_layer_ids", "index_topk", "indexer_types", "indexer_head_dim", "indexer_n_heads", "index_kpool", "index_kpool_compress", "index_kpool_always_select_tail", "latent_moe_use_norm", "media_placeholder_token_id", "mhc", "mla_use_output_gate", "mlp_layer_types", "moe_router_activation", "moe_router_dtype", "num_hash_layers", "o_groups", "o_lora_rank", "video_token_id", "mla_use_nope", "index_share_for_mtp_iteration", "index_skip_topk_offset", "index_topk_freq", "index_topk_pattern", "engram_vocab_size", "engram_compressed_vocab_size", "confidence_head_with_markov", "markov_head_type", "apply_layernorm_1p", "linear_expand_v", "target_hidden_size", "target_num_hidden_layers", "target_layer_ids", "mask_token_id", "draft_vocab_size", "full_attention_causal", "sample_from_anchor", "hc_count", "hc_lowrank", "heads_per_ngram", "indexer_budget", "indexer_compress_ratio", "indexer_kv_heads", "mtp", "ngram_size", "ngram_vocab_size_base", "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids", "split_ngram_parts", "qk_norm_type", "rotary_dim", "use_gemma_norm", "use_routing_bias", "swiglu_alpha", "expert_intermediate_size", "num_kv_shared_layers", "moe_router_scaling_factor", "partial_rotary_factors", "sparse_config", "swiglu_limits", "swiglu_limits_shared", "use_head_wise_attn_gate", "use_moe", "use_moe_router_bias", "image_token_index", "video_token_index", "zero_centered"])


def _native_quant_gaps(c: Mapping[str, JsonValue], quant: QuantSpec) -> list[str]:
    """Check declarations the retained native quant adapters do not resolve."""
    raw = config_mapping(c.get("quantization_config", JsonNull.NULL))
    if not raw:
        return []
    method = str(raw.get("quant_method", ""))
    gaps = []
    expert_dtype = str(raw.get("expert_dtype") or "")
    expert = {"fp4": "mxfp4", "fp8": "fp8_e4m3"}.get(expert_dtype, expert_dtype)
    if expert and expert != quant.expert_weight_format:
        gaps.append("native_quant_expert_format_unresolved:retained_plan_proxy")
    if method == "fp8":
        if (quant.weight_format != "fp8_e4m3"
                or raw.get("fmt", "e4m3") not in ("e4m3", "e4m3fn")
                or raw.get("activation_scheme", "dynamic") != "dynamic"):
            gaps.append("native_quantization_variant_unresolved:retained_plan_proxy")
        if raw.get("scale_fmt"):
            scale = {"float32": "fp32", "ue8m0": "fp8_e8m0"}.get(
                str(raw["scale_fmt"]), str(raw["scale_fmt"]))
            if scale != quant.scale_format:
                gaps.append("native_quant_scale_format_unresolved:retained_plan_proxy")
        if raw.get("config_groups"):
            gaps.append("native_quant_config_groups_unresolved:retained_plan_proxy")
    elif method == "compressed-tensors":
        if (raw.get("format") != "mxfp4-pack-quantized"
                or quant.expert_weight_format != "mxfp4"
                or quant.weight_format != "bf16"):
            gaps.append("native_quantization_variant_unresolved:retained_plan_proxy")
        for declaration in config_mapping(raw.get("config_groups", JsonNull.NULL)).values():
            group = config_mapping(declaration)
            weights = config_mapping(group.get("weights", JsonNull.NULL))
            if (group.get("format", raw.get("format")) != "mxfp4-pack-quantized"
                    or weights.get("num_bits") != 4
                    or weights.get("group_size") != 32
                    or weights.get("type") != "float"
                    or weights.get("strategy") != "group"
                    or weights.get("scale_dtype") not in (None, JsonNull.NULL, "uint8", "torch.uint8")
                    or not is_wire_null(weights.get("zp_dtype", JsonNull.NULL))
                    or weights.get("dynamic", False)
                    or not weights.get("symmetric", True)
                    or group.get("targets", ["Linear"]) != ["Linear"]
                    or not is_wire_null(group.get("input_activations", JsonNull.NULL))
                    or not is_wire_null(group.get("output_activations", JsonNull.NULL))):
                gaps.append("native_quant_config_groups_unresolved:retained_plan_proxy")
        if "kv_cache_scheme" in raw and raw["kv_cache_scheme"] and not is_wire_null(raw["kv_cache_scheme"]):
            gaps.append("native_quant_kv_cache_scheme_unresolved:retained_plan_proxy")
    excluded = tuple(str(v) for v in config_sequence(
        raw.get("modules_to_not_convert") or raw.get("ignore", JsonNull.NULL), "quant_exclusions",
    ))
    if excluded:
        has_mla, has_kda = _config_arch_flags(c)
        _, global_excluded = resolve_indexed_layer_exclusions(
            excluded, native=quant.native_format, has_mla=has_mla, has_kda=has_kda,
        )
        resolved_roles, unresolved_patterns = resolve_role_exclusions(global_excluded)
        truly_unresolved = tuple(
            p for p in unresolved_patterns if not _is_indexed_layer_attention_exclusion(p)
        )
        applied_roles = _NON_LINEAR_EXCLUSION_ROLES | set(quant.exclusions)
        active_attention = {"attn"}
        if has_mla:
            active_attention.add("mla")
        if has_kda:
            active_attention.add("kda")
        if active_attention <= applied_roles:
            applied_roles |= {"attention"}
        if truly_unresolved or not set(resolved_roles).issubset(applied_roles):
            gaps.append("quant_module_exclusions_unresolved")
    return gaps


_FLOAT_DTYPES = frozenset({"bf16", "fp16", "fp32"})


def json_sequences(value: JsonValue) -> JsonValue:
    """Convert provenance sequences to the JSON-native shape they export as.

    Catalog metadata/facts cross a JSON boundary.  Keeping Python tuples here
    would make ``ModelSpec.to_dict()`` export lists while the in-memory model
    retained tuples, so an accepted SCHEMA-MODEL roundtrip could not hold in
    native calls.  Geometry dataclasses keep their own tuple normalization;
    this helper is only for provenance mappings/records.
    """
    return project_json(value)


def declared_partial_rotary(c: Mapping[str, JsonValue], index: int = 0) -> float:
    """Declared rotation fraction for one layer; per-layer arrays win.

    A conforming checkpoint declares either one ``partial_rotary_factor`` or a
    ``partial_rotary_factors`` array covering body and draft layers.  Returning
    the factor is not a proxy: callers turn it into an exact rotated width.
    """
    factors = c.get("partial_rotary_factors")
    if isinstance(factors, (list, tuple)) or (
            isinstance(factors, str) and factors.strip()):
        values = (config_sequence(factors, "partial_rotary_factors") if not isinstance(factors, str)
                  else [v for v in factors.replace("[", "").replace("]", "").split(",") if v.strip()])
        position = index
        if position >= len(values):
            raise ModelingError(f"partial_rotary_factors_length_mismatch:{position}")
        value = wire_number(values[position], "partial_rotary_factors")
    else:
        rope = config_mapping(c.get("rope_parameters", JsonNull.NULL))
        value = _float(c, "partial_rotary_factor", _float(rope, "partial_rotary_factor", 1.0))
    if not 0.0 < value <= 1.0:
        raise ModelingError(f"partial_rotary_factor_out_of_range:{value}")
    return value


def rotary_dimensions(head_dim: int, factor: float) -> tuple[int, int]:
    """Exact (rotated, unchanged) prefix widths of one full head dimension."""
    width = int(head_dim)
    if width <= 0:
        # A plan without declared projection geometry rotates nothing.
        return 0, 0
    if factor >= 1.0:
        return width, 0
    rotated = int(round(width * factor))
    if rotated <= 0 or rotated > width:
        raise ModelingError(f"partial_rotary_width_invalid:{rotated}/{width}")
    return rotated, width - rotated


def declared_rope(config: Mapping[str, JsonValue]) -> JsonObject:
    """Return only RoPE attributes that the source actually declares.

    ``rope_parameters`` is authoritative when present; the older top-level
    ``rope_scaling`` mapping and scalar fields fill gaps only.  No type,
    factor, theta or section is inferred from a model name or a default.
    """
    c, _, _ = flatten_config(config)
    record: JsonObject = {}
    params = c.get("rope_parameters")
    if isinstance(params, dict):
        record.update(dict(params))
    scaling = c.get("rope_scaling")
    if isinstance(scaling, dict):
        for key, value in scaling.items():
            record.setdefault(key, value)
    if "rope_type" not in record:
        kind = record.get("type")
        if isinstance(kind, str) and kind:
            record["rope_type"] = kind
    for key in ("rope_theta", "partial_rotary_factor", "mrope_section",
                "mrope_interleaved", "compress_rope_theta", "mla_use_nope"):
        value = c.get(key, JsonNull.NULL)
        if not is_wire_null(value):
            record.setdefault(key, value)
    return record


def declared_context(config: Mapping[str, JsonValue]) -> JsonObject:
    """Return declared position/window bounds without a model-name default."""
    c, _, _ = flatten_config(config)
    record: JsonObject = {}
    for key in ("max_position_embeddings", "max_seq_len", "max_position_embedding"):
        value = c.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            record["max_position_embeddings"] = int(value)
            break
    for key in ("sliding_window", "use_sliding_window", "max_window_layers"):
        value = c.get(key, JsonNull.NULL)
        if not is_wire_null(value):
            record[key] = value
    return record


def native_coverage(
    config: Mapping[str, JsonValue], gaps: Iterable[str], *,
    plans: Sequence[LayerPlan], quant: QuantSpec, consumed: frozenset[str] = frozenset(),
) -> tuple[tuple[str, JsonValue], ...]:
    """Retain extra input semantics even on previously specialized adapters."""
    c, _, _ = flatten_config(config)
    unknown = unrecognized_fields(config, consumed=NATIVE_ADAPTER_FIELDS | consumed)
    coverage = set(gaps) | {"unrecognized_config_field:" + field for field in unknown}
    unconsumed: JsonObject = {}

    def omitted(reason: str, *keys: str) -> None:
        coverage.add(reason)
        unconsumed.update({key: c[key] for key in keys if key in c})

    declared_native = native_dtype(c)
    if declared_native not in _FLOAT_DTYPES:
        omitted(f"native_activation_dtype:{declared_native}:bf16_proxy",
                "activation_dtype", "torch_dtype", "dtype")
    for key, modeled in (("weight_dtype", quant.weight_format), ("kv_dtype", quant.kv_dtype)):
        raw = c.get(key, JsonNull.NULL)
        declared = normalize_declared_format(raw)
        if not is_wire_null(raw) and not declared:
            omitted(f"native_{key}:{raw}:unresolved_format", key)
        elif declared and declared != modeled:
            omitted(f"native_{key}:{declared}:{modeled}_proxy", key)
    raw_expert = c.get("expert_dtype", JsonNull.NULL)
    expert = normalize_declared_format(raw_expert, expert=True)
    if not is_wire_null(raw_expert) and not expert:
        omitted(f"native_expert_dtype:{raw_expert}:unresolved_format", "expert_dtype")
    elif expert and expert != quant.expert_weight_format:
        omitted(f"native_expert_dtype:{expert}:{quant.expert_weight_format}_proxy",
                "expert_dtype")
    activation = str(c.get("hidden_act", "silu"))
    represented = {plan.ffn_activation for plan in plans}
    if activation == "swigluoai":
        # The OAI gate is executed when every layer declares it.
        represented_ok = represented == {"swigluoai"}
    else:
        represented_ok = not ((activation not in {"silu", "swiglu", "situ"})
                              or (activation == "situ" and represented != {"situ"}))
    if not represented_ok:
        omitted(f"native_ffn_activation:{activation}:retained_plan_proxy", "hidden_act")
    for key in ("attention_bias", "mlp_bias", "qkv_bias"):
        if c.get(key):
            omitted(f"projection_bias_not_in_native_layer_plan:{key}", key)
    rope = declared_rope(config)
    if _float(rope, "partial_rotary_factor", 1.0) != 1.0:
        # Exact per-layer rotated widths replace the former full-width proxy.
        rotary_unresolved = False
        for plan in plans:
            if str(plan.attention) not in {"gqa", "projection_only"}:
                continue
            head_dim = int(plan.head_dim or 0)
            try:
                expected, _ = rotary_dimensions(
                    head_dim, declared_partial_rotary(c, plan.index))
            except ModelingError:
                rotary_unresolved = True
                break
            if int(plan.qk_rope_head_dim or 0) != expected:
                rotary_unresolved = True
                break
        if rotary_unresolved:
            omitted("native_partial_rotary_dimensions_unresolved:retained_plan_proxy",
                    "partial_rotary_factor", "rope_parameters")
    if c.get("sliding_window") and not any(plan.window for plan in plans):
        omitted("native_sliding_window_unresolved:full_attention_proxy",
                "sliding_window", "use_sliding_window", "max_window_layers")
    elif c.get("use_sliding_window") or (
        c.get("use_sliding_window") is not False
        and c.get("max_window_layers") is not None
        and not any(plan.window for plan in plans)
    ):
        omitted("native_window_schedule_unresolved:retained_plan_proxy",
                "sliding_window", "use_sliding_window", "max_window_layers")
    for gap in _native_quant_gaps(c, quant):
        omitted(gap, "quantization_config")
    if c.get("quantization"):
        omitted("native_quantization_field_unresolved:retained_plan_proxy", "quantization")
    context = declared_context(config)
    unmodeled: list[JsonValue] = [gap for gap in sorted(coverage)]
    degraded: list[JsonValue] = [
        gap for gap in sorted(coverage)
        if any(word in gap for word in ("proxy", "unmodeled", "unresolved"))
    ]
    declarations: JsonObject = {
        "model_coverage": "partial" if coverage else "complete",
        "unmodeled_features": unmodeled,
        "degraded_submodules": degraded,
        "unrecognized_config_fields": {field: c[field] for field in unknown},
        "unconsumed_config_fields": unconsumed,
        "declared_quantization": c.get("quantization_config", {}),
        "source_model_type": c.get("model_type", ""),
        **({"routed_scaling_factor": c["routed_scaling_factor"]}
           if isinstance(c.get("routed_scaling_factor"), (int, float))
           and not isinstance(c.get("routed_scaling_factor"), bool) else {}),
        **({"rope_parameters": rope} if rope else {}),
        **({"max_position_embeddings": _required_int(context, "max_position_embeddings")}
           if "max_position_embeddings" in context else {}),
    }
    return tuple(sorted((key, json_sequences(value)) for key, value in declarations.items()))


def normalize_config(config: Mapping[str, JsonValue]) -> JsonObject:
    c, _, _ = flatten_config(config)
    for target, aliases in ALIASES.items():
        if is_wire_null(c.get(target, JsonNull.NULL)):
            for alias in aliases:
                if not is_wire_null(c.get(alias, JsonNull.NULL)):
                    c[target] = c[alias]
                    break
    # The common expert-width spelling in MiniMax is intermediate_size.
    if c.get("n_routed_experts") and not c.get("moe_intermediate_size"):
        c["moe_intermediate_size"] = c.get("intermediate_size", 0)
    if c.get("shared_expert_intermediate_size") and not c.get("n_shared_experts"):
        c["n_shared_experts"] = 1
    if not c.get("head_dim") and c.get("hidden_size") and c.get("num_attention_heads"):
        c["head_dim"] = _required_int(c, "hidden_size") // _required_int(c, "num_attention_heads")
    return expand_family_defaults(c)


_FLATQUANT_FACTORS = ((64, 64), (80, 80))
_EXACT_FORMATS = MappingProxyType({
    "w4a4_flatquant_dynamic": QuantFormatSpec(
        "W4A4_FLATQUANT_DYNAMIC", 4, 4, scale_dtype=DTypeCode.FP32, scale_elem_bits=32,
        group_shape=(1, 128), padding_granule=(16, 64), fractal_c0_elements=64,
        pack_format="INT4PACK", dynamic_activation_quant=True,
        transform=TransformSpec("flatquant_kronecker", _FLATQUANT_FACTORS, DTypeCode.BF16,
                                sum(rows * cols * 2 for rows, cols in _FLATQUANT_FACTORS)),
    ),
    "nvfp4": QuantFormatSpec(
        "NVFP4", 4, 4, scale_dtype=DTypeCode.FP8_E4M3, scale_elem_bits=8,
        second_level_scale_bits=32, group_shape=(1, 16), padding_granule=(16, 64),
        fractal_c0_elements=64, pack_format="NVFP4_G16", dynamic_activation_quant=True,
        activation_scale_granule=(1, 16),
    ),
    "mxfp4": QuantFormatSpec(
        "MXFP4", 4, 8, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8, group_shape=(1, 32),
        scale_pack_multiple=2, padding_granule=(16, 64), fractal_c0_elements=64,
        pack_format="MXFP4_E8M0", dynamic_activation_quant=True, activation_scale_granule=(1, 32),
    ),
    "mxfp8": QuantFormatSpec(
        "MXFP8", 8, 8, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8, group_shape=(1, 32),
        scale_pack_multiple=2, padding_granule=(16, 32), fractal_c0_elements=32,
        pack_format="MXFP8_E8M0", dynamic_activation_quant=True, activation_scale_granule=(1, 32),
    ),
    "fp8_kv": QuantFormatSpec(
        "FP8_KV", 8, 16, scale_dtype=DTypeCode.FP32, scale_elem_bits=32, group_shape=(0, 0),
        padding_granule=(16, 32), fractal_c0_elements=32, kv_cache_applicable=True,
    ),
})
_FORMAT_ALIASES = MappingProxyType({
    "w4a4": "w4a4_flatquant_dynamic", "flatquant": "w4a4_flatquant_dynamic",
    "mx_fp4": "mxfp4", "mx_fp8": "mxfp8",
    "mxfp8_dynamic": "mxfp8", "w8a8_mxfp8": "mxfp8", "w4a8_mxfp": "mxfp4",
    "w4a8_mxfp4": "mxfp4",
})


def exact_quant_format(name: str) -> LookupResult[QuantFormatSpec]:
    key = name.strip().lower()
    fmt = _EXACT_FORMATS.get(_FORMAT_ALIASES.get(key, key))
    return LookupResult.hit(fmt) if fmt is not None else LookupResult.miss()


@dataclass(frozen=True, slots=True, kw_only=True)
class ExactQuantSpec(QuantSpec):
    format_spec: QuantFormatSpec

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = QuantSpec.canonical_fields(self, encode)
        fields["format_spec"] = encode(self.format_spec)
        return fields


def _with_exact_format(base: QuantSpec, fmt: QuantFormatSpec) -> ExactQuantSpec:
    return ExactQuantSpec(
        name=base.name,
        weight_format=base.weight_format,
        activation_format=base.activation_format,
        expert_weight_format=base.expert_weight_format,
        weight_block=base.weight_block,
        expert_block=base.expert_block,
        scale_format=base.scale_format,
        scale_bytes=base.scale_bytes,
        kv_dtype=base.kv_dtype,
        index_dtype=base.index_dtype,
        index_scale_dtype=base.index_scale_dtype,
        exclusions=base.exclusions,
        engram_table_mode=base.engram_table_mode,
        source=base.source,
        notes=base.notes,
        activation_group_size=base.activation_group_size,
        activation_scale_format=base.activation_scale_format,
        activation_scale_pack=base.activation_scale_pack,
        category_overrides=base.category_overrides,
        native_format=base.native_format,
        int8_weight_metadata=base.int8_weight_metadata,
        runtime_weight_scale_format=base.runtime_weight_scale_format,
        runtime_weight_scale_bytes=base.runtime_weight_scale_bytes,
        runtime_activation_scale_format=base.runtime_activation_scale_format,
        runtime_int8_weight_metadata=base.runtime_int8_weight_metadata,
        output_format=base.output_format,
        norm_storage=base.norm_storage,
        norm_runtime=base.norm_runtime,
        layer_quant_overrides=base.layer_quant_overrides,
        weight_symmetric=base.weight_symmetric,
        expert_quant_count=base.expert_quant_count,
        expert_quant_overrides=base.expert_quant_overrides,
        explicit_weight_categories=base.explicit_weight_categories,
        format_spec=fmt,
    )


def lookup_exact_quant_preset(name: str, base: QuantSpec) -> LookupResult[ExactQuantSpec]:
    result = exact_quant_format(name)
    if not result.found:
        return LookupResult.miss()
    fmt = result.value
    if fmt.kv_cache_applicable:
        return LookupResult.hit(_with_exact_format(replace(base, kv_dtype="fp8_e4m3"), fmt))
    weight, activation = {
        "W4A4_FLATQUANT_DYNAMIC": ("int4", "int4"), "NVFP4": ("fp4_e2m1", "fp4_e2m1"),
        "MXFP4": ("mxfp4", "fp8_e4m3"), "MXFP8": ("mxfp8", "fp8_e4m3"),
    }[fmt.format_id]
    if not isinstance(fmt.scale_dtype, DTypeCode):
        raise ModelingError(f"exact_quant_preset_missing_scale_dtype:{fmt.format_id}")
    scale = {
        DTypeCode.FP8_E8M0: "fp8_e8m0",
        DTypeCode.FP8_E4M3: "fp8_e4m3",
        DTypeCode.FP32: "fp32",
    }[fmt.scale_dtype]
    quant = replace(
        base,
        name=fmt.format_id.lower(), weight_format=weight, expert_weight_format=weight,
        activation_format=activation, weight_block=fmt.group_shape, expert_block=fmt.group_shape[1],
        scale_format=scale, scale_bytes=fmt.scale_elem_bits / 8,
        activation_group_size=fmt.activation_scale_granule[1], activation_scale_format=scale,
        activation_scale_pack=fmt.scale_pack_multiple,
    )
    return LookupResult.hit(_with_exact_format(quant, fmt))


def exact_quant_preset(name: str, base: QuantSpec) -> QuantSpec:
    """Resolve an exact representation or a named catalog quantization recipe."""
    from mindie_agent.sim.catalog.quant import parse_quant_recipe

    result = lookup_exact_quant_preset(name, base)
    return result.value if result.found else parse_quant_recipe(name, native_dtype=base.native_format).spec


def canonical_kv_dtype(value: str) -> str:
    token = value.strip().lower()
    return "fp8_e4m3" if token in {"fp8_kv", "float8_e4m3fn"} else token


def resolve_quant(c: Mapping[str, JsonValue]) -> tuple[QuantSpec, list[str]]:
    """Return a declared plan plus any explicit representation degradation."""
    native = native_dtype(c)
    gaps = []
    if native not in {"bf16", "fp16", "fp32"}:
        gaps.append(f"native_dtype_unsupported:{native}:bf16_proxy")
        native = "bf16"
    raw = config_mapping(c.get("quantization_config", JsonNull.NULL))
    kv_decl = (raw.get("kv_cache_dtype") or raw.get("kv_quant_type")) if isinstance(raw, Mapping) else None
    kv_dtype = canonical_kv_dtype(str(c.get("kv_dtype") or c.get("kv_cache_dtype") or kv_decl or native))
    base = QuantSpec(
        name=native, weight_format=native, activation_format=native,
        expert_weight_format=native, kv_dtype=kv_dtype,
        index_dtype=native, index_scale_dtype="none", native_format=native,
    )
    method = str(raw.get("quant_method", "")).lower() if isinstance(raw, Mapping) else ""
    weight = str(c.get("weight_dtype", native))
    weight = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(weight, weight)
    if isinstance(raw, Mapping):
        for tag in (raw.get("quant_type"), raw.get("quant_algo"), method, weight):
            if tag and (result := lookup_exact_quant_preset(str(tag), base)).found:
                exact = result.value
                excluded = tuple(str(value) for value in config_sequence(
                    raw.get("ignored_layers", raw.get("ignore", JsonNull.NULL)), "ignored_layers",
                ))
                if excluded:
                    roles, unresolved = resolve_role_exclusions(excluded)
                    if unresolved:
                        break
                    exact = replace(exact, exclusions=tuple(dict.fromkeys((*base.exclusions, *roles), False)))
                return exact, gaps
    if not raw and weight == native:
        if kv_dtype == "fp8_e4m3":
            return _with_exact_format(base, _EXACT_FORMATS["fp8_kv"]), gaps
        return base, gaps
    has_mla, has_kda = _config_arch_flags(c)
    num_exp = (_int(c, "n_routed_experts") or _int(c, "num_routed_experts")
               or _int(c, "num_local_experts") or _int(c, "num_experts")
               or _int(c, "moe_num_experts"))
    if method == "compressed-tensors":
        resolved = resolve_compressed_int4(
            raw, base, has_mla=has_mla, has_kda=has_kda, num_experts=num_exp,
        )
        if resolved.present:
            return resolved.value, gaps
    if method == "fp8":
        if raw.get("fmt", "e4m3") not in ("e4m3", "e4m3fn") or raw.get(
                "activation_scheme", "dynamic") != "dynamic":
            gaps.append(f"quantization_variant_unresolved:{method}:{native}_proxy")
            return base, gaps
        block = tuple(wire_integer(v, "weight_block_size") for v in config_sequence(
            raw.get("weight_block_size", JsonNull.NULL), "weight_block_size",
        ))
        if len(block) == 2 and min(block) > 0:
            scale = str(raw.get("scale_fmt", "fp32"))
            scale = {"float32": "fp32", "ue8m0": "fp8_e8m0"}.get(scale, scale)
            if scale not in {"fp32", "fp8_e8m0"}:
                gaps.append(f"quant_scale_format_unmodeled:{scale}:{native}_proxy")
                return base, gaps
            excluded = tuple(str(v) for v in config_sequence(
                raw.get("modules_to_not_convert") or raw.get("ignore", JsonNull.NULL), "quant_exclusions",
            ))
            layer_overrides, global_excluded = resolve_indexed_layer_exclusions(
                excluded, native=native, has_mla=has_mla, has_kda=has_kda, num_experts=num_exp,
            )
            resolved_roles, unresolved_patterns = resolve_role_exclusions(global_excluded)
            exclusions_unresolved = bool(global_excluded) and (
                bool(unresolved_patterns)
                or not set(resolved_roles).issubset(_FP8_APPLICABLE_EXCLUSION_ROLES)
            )
            if exclusions_unresolved:
                gaps.append("quant_module_exclusions_unresolved")
            base_exclusions = ("norm", "router", "embedding", "lm_head")
            merged_exclusions = tuple(dict.fromkeys((*base_exclusions, *resolved_roles), False))
            quant = QuantSpec(
                name="hf_fp8_block", weight_format="fp8_e4m3",
                expert_weight_format="fp8_e4m3", activation_format="fp8_e4m3",
                weight_block=(block[0], block[1]),
                scale_format=scale, scale_bytes=_FP32_SCALE_BYTES if scale == "fp32" else 1,
                activation_group_size=int(block[1]), activation_scale_format=scale,
                kv_dtype=base.kv_dtype, index_dtype=base.index_dtype,
                index_scale_dtype="none", native_format=native,
                exclusions=merged_exclusions,
                layer_quant_overrides=layer_overrides_from_mapping(layer_overrides),
            )
            if exclusions_unresolved:
                # Preserve the model with an explicit whole-matrix native
                # proxy until exclusions can be attached to concrete roles.
                return base, gaps
            return quant, gaps
    gaps.append(f"quantization_geometry_unresolved:{method or weight}:{native}_proxy")
    return base, gaps


def unrecognized_fields(config: Mapping[str, JsonValue], *, consumed: Iterable[str]=()) -> tuple[str, ...]:
    c, _, _ = flatten_config(config)
    passive = set(PASSIVE_FIELDS) | {"image_token_id", "video_token_id"}
    for field in _FALSY_DEFAULT_FIELDS:
        if field in c and (is_wire_null(c[field]) or not c[field]):
            passive.add(field)
    return tuple(sorted(set(c) - passive - STRUCTURAL_FIELDS - set(consumed)))


def positive(c: Mapping[str, JsonValue], key: str, default: int = 0) -> int:
    value = _int(c, key, default)
    if value <= 0:
        raise ModelingError(f"model_config_dimension_required:{key}")
    return value


_COMPRESSED_INT4_BITS = 4
_COMPRESSED_INT8_BITS = 8
_COMPRESSED_NATIVE_ROLES = ("norm", "router", "embedding", "lm_head")
_COMPRESSED_ROLE_CATEGORIES = MappingProxyType({
    "attention": ("attn", "mla", "mla_absorb", "indexer", "indexer_fp8"),
    "shared_expert": ("shared_expert",),
    "routed_expert": ("routed_expert",),
})
_COMPRESSED_EXACT_EXCLUSIONS = MappingProxyType({
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*": ("dense_mlp",),
    "re:vision_tower.*": ("vision", "vision_pos", "image_token"),
    "re:mm_projector.*": ("projector",),
})
_COMPRESSED_FORMATS = MappingProxyType({"torch.bfloat16": "bf16", "bfloat16": "bf16",
           "torch.float16": "fp16", "float16": "fp16",
           "torch.float32": "fp32", "float32": "fp32"})


def resolve_compressed_int4(
    raw: Mapping[str, JsonValue], base: QuantSpec, *, has_mla: bool = False, has_kda: bool = False, num_experts: int = 0,
) -> Slot[QuantSpec]:
    """Return a W4A16/W4A8 plan, or ``None`` when the descriptor is not exact."""
    if raw.get("format") != "pack-quantized":
        return EMPTY_SLOT
    groups = tuple(config_mapping(value) for value in config_mapping(raw.get("config_groups", JsonNull.NULL)).values())
    if not groups:
        return EMPTY_SLOT
    first = groups[0]
    first_weights = config_mapping(first.get("weights", JsonNull.NULL))
    for group in groups:
        weights = config_mapping(group.get("weights", JsonNull.NULL))
        if (group.get("targets") != ["Linear"]
                or group.get("format", raw["format"]) != "pack-quantized"
                or weights.get("num_bits") != _COMPRESSED_INT4_BITS
                or weights.get("type") != "int"
                or weights.get("strategy") != "group"
                or _int(weights, "group_size") <= 0
                or weights.get("dynamic", False)
                or not weights.get("symmetric", True)
                or not is_wire_null(group.get("output_activations", JsonNull.NULL))
                or weights != first_weights
                or group.get("input_activations") != first.get("input_activations")):
            return EMPTY_SLOT
    weights = first_weights
    raw_activation = first.get("input_activations", JsonNull.NULL)
    activation = config_mapping(raw_activation)
    if not is_wire_null(raw_activation) and not (
            activation.get("num_bits") == _COMPRESSED_INT8_BITS
            and activation.get("type") == "int"
            and activation.get("symmetric", True)
            and activation.get("dynamic") is True
            and activation.get("strategy") == "token"):
        return EMPTY_SLOT
    layer_overrides, remaining_ignores = resolve_indexed_layer_exclusions(
        tuple(str(value) for value in config_sequence(raw.get("ignore", JsonNull.NULL), "ignore")),
        native=base.native_format,
        has_mla=has_mla,
        has_kda=has_kda,
        num_experts=num_experts,
    )
    categories = list(_COMPRESSED_NATIVE_ROLES)
    for pattern in remaining_ignores:
        if pattern in _COMPRESSED_EXACT_EXCLUSIONS:
            categories.extend(_COMPRESSED_EXACT_EXCLUSIONS[pattern])
            continue
        roles, unresolved = resolve_role_exclusions((pattern,))
        if unresolved:
            return EMPTY_SLOT
        for role in roles:
            categories.extend(_COMPRESSED_ROLE_CATEGORIES.get(role, (role,)))
    if not is_wire_null(raw.get("kv_cache_scheme", JsonNull.NULL)):
        return EMPTY_SLOT
    scale = str(weights.get("scale_dtype") or base.native_format)
    scale = _COMPRESSED_FORMATS.get(scale, scale)
    try:
        scale_bytes = dtype_bytes(scale)
    except ModelingError as exc:
        raise ModelingError(f"compressed_tensors_scale_dtype_unsupported:{scale}") from exc
    native: OverrideFields = (("activation_format", base.native_format), ("weight_format", base.native_format))
    quant = replace(
        base,
        name="compressed_tensors_w4a8" if activation else "compressed_tensors_w4a16",
        weight_format="int4", expert_weight_format="int4",
        activation_format="int8" if activation else base.native_format,
        weight_block=(1, _required_int(weights, "group_size")),
        expert_block=_required_int(weights, "group_size"),
        scale_format=scale, scale_bytes=scale_bytes,
        activation_scale_format="fp32" if activation else "",
        exclusions=tuple(dict.fromkeys(categories, False)),
        category_overrides=tuple((role, native) for role in sorted(set(categories))),
        layer_quant_overrides=tuple((name, freeze_json_pairs(value))
                                    for name, value in sorted(layer_overrides.items())),
    )
    return Slot.of(quant)
