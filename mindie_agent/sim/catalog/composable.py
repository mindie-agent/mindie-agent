# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose external model descriptions from supported structural primitives.

[Role] Assemble standard family adapters and partially understood HF configs.
[Invariants] No unknown attention is substituted with GQA/GDN. Unsupported
  cores remain explicit holes; their known projections and FFNs still execute.
  Structural coverage says nothing about measured timing accuracy.
[Timeouts & Locks] Pure bounded metadata arithmetic, no weights or network.
[Side-Effect Policy] Creates immutable ModelSpec/LayerPlan records.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, MlaSpec, ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, merge_source

from .config import flatten_config
from .hf_config import (
    declared_context,
    declared_rope,
    json_sequences,
    normalize_config,
    positive,
    resolve_native_formats,
    resolve_quant,
    unrecognized_fields,
)

_LONGCAT_MODEL_TYPES = frozenset({"longcat_flash", "longcat_flash_ngram"})
_LONGCAT_SUBLAYERS_PER_BLOCK = 2


def _is_dual_sublayer_block_config(c: Mapping[str, Any]) -> bool:
    return bool(c.get("dual_sublayers_per_block")) or (
        str(c.get("model_type", "")).lower() in _LONGCAT_MODEL_TYPES
    )


def _longcat_plans(c: Mapping[str, Any]) -> tuple[list[LayerPlan], list[str]]:
    """Expand LongCat-Flash blocks into native dual-MLA + dual-dense-MLP + 1 MoE sublayers."""
    h = positive(c, "hidden_size")
    blocks = positive(c, "num_hidden_layers")
    heads = positive(c, "num_attention_heads")
    kv = positive(c, "num_key_value_heads", heads)
    q_rank = int(c.get("q_lora_rank") or 0)
    kv_rank = positive(c, "kv_lora_rank")
    nope = positive(c, "qk_nope_head_dim")
    rope = int(c.get("qk_rope_head_dim") or 0)
    v_dim = positive(c, "v_head_dim", positive(c, "head_dim", h // heads))
    dense_i = positive(c, "intermediate_size", c.get("moe_intermediate_size"))
    experts = int(c.get("n_routed_experts") or 0)
    zero_experts = int(c.get("zero_expert_num") or 0)
    topk = int(c.get("num_experts_per_tok") or 0)
    moe_i = int(c.get("moe_intermediate_size") or dense_i)
    routed_scale = float(c.get("routed_scaling_factor") or 1.0)
    if experts and not 0 < topk <= experts + zero_experts:
        raise ModelingError("model_moe_topk_out_of_range")
    mla_common = dict(
        attention="mla", architecture="mla",
        num_heads=heads, num_kv_heads=kv, head_dim=nope + rope,
        q_lora_rank=q_rank, kv_lora_rank=kv_rank,
        qk_nope_head_dim=nope, qk_rope_head_dim=rope, v_head_dim=v_dim,
        mla_variant="latent_mla", kv_cache_elements=kv_rank + rope,
        owns_long_kv=True, scope="body",
    )
    plans: list[LayerPlan] = []
    for block_idx in range(blocks):
        even_idx = block_idx * _LONGCAT_SUBLAYERS_PER_BLOCK
        odd_idx = even_idx + 1
        # Sublayer 0 of block: MLA_0 + Dense MLP_0 (modeled as shared dense path) + Block MoE.
        plans.append(LayerPlan(
            index=even_idx, native_layer_id=even_idx, kv_owner_layer_id=even_idx,
            ffn="moe" if experts else "dense",
            intermediate_size=0 if experts else dense_i,
            num_experts=experts, zero_expert_num=zero_experts if experts else 0,
            top_k=topk if experts else 0, moe_intermediate_size=moe_i if experts else 0,
            num_shared_experts=1 if experts else 0,
            shared_intermediate_size=dense_i if experts else 0,
            router_input_size=h if experts else 0,
            router_mode=str(c.get("scoring_func", "softmax")),
            router_norm_topk=bool(c.get("norm_topk_prob", False)),
            routed_scaling_factor=routed_scale,
            **mla_common,
        ))
        # Sublayer 1 of block: MLA_1 + Dense MLP_1.
        plans.append(LayerPlan(
            index=odd_idx, native_layer_id=odd_idx, kv_owner_layer_id=odd_idx,
            ffn="dense", intermediate_size=dense_i,
            **mla_common,
        ))
    gaps: list[str] = []
    for name in ("num_mtp_layers", "num_nextn_predict_layers", "mtp_num_hidden_layers"):
        if c.get(name):
            gaps.append(f"optional_draft_structure_unresolved:{name}")
    return plans, gaps


def _schedule(c, layers, gaps):
    schedule = c.get("layer_attention_schedule", c.get("layer_types"))
    if schedule is not None:
        if len(schedule) != layers:
            raise ModelingError("model_attention_schedule_length_mismatch")
        return list(schedule)
    if "attn_type_list" in c:
        if len(c["attn_type_list"]) != layers:
            raise ModelingError("model_attention_schedule_length_mismatch")
        if str(c.get("model_type", "")) in {"minimax_m1", "minimax_text_01"}:
            # Pinned MiniMax M1/Text01 caller: 0=Lightning, 1=full attention.
            return [{0: "lightning", 1: "gqa"}.get(v, f"custom:{v}")
                    for v in c["attn_type_list"]]
        return [f"unresolved_attention_code:{v}" for v in c["attn_type_list"]]
    kind = c.get("attention_type", "mla" if c.get("kv_lora_rank") else "gqa")
    if "share_q_dim" in c:
        gaps.append("custom_shared_query_projection:attention_geometry_unresolved")
        kind = "unmodeled"
    return [kind] * layers


def _apply_attention_geometry(c, fields, gaps):
    kind, index = fields["attention"], fields["index"]
    if kind == "mla":
        fields.update(
            q_lora_rank=int(c.get("q_lora_rank") or 0),
            kv_lora_rank=positive(c, "kv_lora_rank"),
            qk_nope_head_dim=positive(c, "qk_nope_head_dim"),
            qk_rope_head_dim=int(c.get("qk_rope_head_dim") or 0),
            v_head_dim=positive(c, "v_head_dim", fields["head_dim"]), mla_variant="latent_mla",
        )
        return
    if kind in {"gdn", "kda"}:
        linear = c.get("linear_attention_config") or {}
        kh = int(linear.get("num_k_heads", 0))
        vh = int(linear.get("num_v_heads", 0))
        kd = int(linear.get("head_k_dim", 0))
        vd = int(linear.get("head_v_dim", 0))
        conv = int(linear.get("conv_kernel_size", 0))
        if min(kh, vh, kd, vd, conv) <= 0 or (kind == "kda" and (kh != vh or kd != vd)):
            fields["attention"] = "unmodeled"
            gaps.append(f"recurrent_geometry_unresolved:layer{index}:{kind}")
            return
        width = 2 * kh * kd + vh * vd
        fields.update(
            linear_heads=vh, linear_head_dim=vd, linear_key_heads=kh,
            linear_key_head_dim=kd, linear_value_heads=vh, conv_kernel=conv,
            conv_width=width, recurrent_state_elements=vh * kd * vd,
            conv_state_elements=width * (conv - 1),
        )
        return
    if kind == "lightning":
        # Known MiniMax matrices are [H,3*heads*D], [H,heads*D] gate, and [heads*D,H].
        heads, dim = fields["num_heads"], fields["head_dim"]
        fields.update(attention="projection_only", num_kv_heads=heads, q_output_gate=True,
                      cache_kind="recurrent_unmodeled", recurrent_state_elements=heads * dim * dim)
        gaps.append(f"lightning_attention_core_and_gated_norm:layer{index}")
        return
    if kind == "unmodeled":
        gaps.append(f"unmodeled_attention_block:layer{index}")
    elif kind != "gqa":
        fields.update(attention="projection_only", cache_kind="none")
        gaps.append(f"unsupported_attention_layer:{index}:{kind}")


def generic_plans(c, *, dit_config=None):
    h = positive(c, "hidden_size")
    layers = positive(c, "num_hidden_layers")
    heads = positive(c, "num_attention_heads")
    dim = positive(c, "head_dim", h // heads)
    kv = positive(c, "num_key_value_heads", heads)
    experts = int(c.get("n_routed_experts") or 0)
    topk = int(c.get("num_experts_per_tok") or 0)
    intermediate = positive(c, "intermediate_size", c.get("moe_intermediate_size"))
    moe_i = int(c.get("moe_intermediate_size") or intermediate)
    shared = int(c.get("n_shared_experts") or 0)
    first = int(c.get("first_k_dense_replace") or 0)
    freq = positive(c, "moe_layer_freq", 1)
    if experts and not 0 < topk <= experts:
        raise ModelingError("model_moe_topk_out_of_range")
    if heads % kv:
        raise ModelingError("model_gqa_group_not_integral")
    gaps, plans = [], []
    schedule = _schedule(c, layers, gaps)
    moe_layers = c.get("moe_layers_enum")
    if isinstance(moe_layers, str):
        moe_layers = {int(v.strip()) for v in moe_layers.split(",") if v.strip()}
    dense_layers = set(c.get("mlp_only_layers") or ())
    sparse = c.get("sparse_attention_config") or {}
    for index, original_kind in enumerate(schedule):
        kind = {"full_attention": "gqa", "mha": "gqa", "mqa": "gqa",
                "sliding_attention": "gqa", "dit_full_attention": "gqa"}.get(
                    str(original_kind), str(original_kind))
        moe = bool(experts and index >= first and index % freq == 0
                   and index not in dense_layers
                   and (moe_layers is None or index in moe_layers))
        fields = dict(
            index=index, native_layer_id=index, attention=kind, architecture=str(original_kind),
            num_heads=heads, num_kv_heads=kv, head_dim=dim,
            ffn="moe" if moe else "dense", intermediate_size=intermediate,
            num_experts=experts if moe else 0, top_k=topk if moe else 0,
            moe_intermediate_size=moe_i if moe else 0,
            num_shared_experts=shared if moe else 0,
            shared_intermediate_size=int(c.get("shared_expert_intermediate_size") or 0),
            shared_expert_gate=bool(c.get("shared_expert_gate", False)),
            router_input_size=h, router_mode=str(c.get("scoring_func", "softmax")),
            router_norm_topk=bool(c.get("norm_topk_prob", False)),
            kv_owner_layer_id=index, owns_long_kv=True,
            qk_norm=bool(c.get("use_qk_norm", c.get("qk_norm", False))),
            q_output_gate=bool(c.get("attn_output_gate", False)),
            expert_latent_size=int(c.get("latent_moe_hidden_size") or 0) if moe else 0,
            window=int(c.get("sliding_window") or 0)
            if original_kind == "sliding_attention" else 0,
        )
        if original_kind == "dit_full_attention":
            fields.update(noncausal_attention=True, cache_kind="none",
                          owns_long_kv=False)
        _apply_attention_geometry(c, fields, gaps)
        if sparse and index >= int(sparse.get("sparse_layers_start", 0)):
            fields["attention"] = "projection_only"
            gaps.append(f"sparse_selection_and_attention_core:layer{index}")
        plans.append(LayerPlan(**fields))
    for name in ("num_mtp_layers", "num_nextn_predict_layers", "mtp_num_hidden_layers"):
        if c.get(name):
            gaps.append(f"optional_draft_structure_unresolved:{name}")
    for name in ("ngram_embedding", "zero_expert_num", "dit_config", "postnorm",
                 "sparse_attention_config", "routed_scaling_factor", "swiglu_limit",
                 "attention_bias", "mlp_bias"):
        if c.get(name) and not (name == "dit_config" and dit_config is not None):
            gaps.append(f"custom_submodule:{name}")
    if c.get("hidden_act", "silu") not in {"silu", "swiglu"}:
        gaps.append(f"ffn_activation:{c['hidden_act']}:silu_proxy")
    rope_params = c.get("rope_parameters") if isinstance(c.get("rope_parameters"), Mapping) else {}
    partial_rotary = c.get("partial_rotary_factor")
    if partial_rotary is None:
        partial_rotary = rope_params.get("partial_rotary_factor")
    if float(partial_rotary if partial_rotary is not None else 1.0) != 1:
        gaps.append("partial_rotary_dimensions:full_width_proxy")
    if c.get("qkv_bias"):
        gaps.append("custom_submodule:qkv_bias")
    return plans, gaps


def shared_owners(c, plans, gaps):
    """Resolve layer ownership for every adapter, independently of family."""
    sources = c.get("kv_source_layer_ids", c.get("kv_consumer_to_owner"))
    owners = set(c.get("kv_owner_layers") or ())
    if sources is None and not owners:
        return plans
    if sources is not None and not isinstance(sources, Mapping) and len(sources) != len(plans):
        raise ModelingError("model_kv_owner_schedule_length_mismatch")
    previous = None
    result = []
    for plan in plans:
        index = plan.index
        if index in owners:
            previous = index
        if sources is None:
            owner = index if plan.attention in {"gdn", "kda"} else previous
        elif isinstance(sources, Mapping):
            owner = sources.get(str(index), sources.get(index, index))
        else:
            owner = sources[index]
        if plan.attention not in {"gqa", "projection_only"} or plan.cache_kind != "dense":
            if owner is not None and int(owner) != index:
                gaps.append(f"kv_sharing_for_unsupported_core:layer{index}")
            result.append(plan)
            continue
        if owner is None or int(owner) < 0 or int(owner) > index:
            raise ModelingError(f"model_kv_owner_invalid:{index}:{owner}")
        owner = int(owner)
        owner_plan = plans[owner]
        if owner != index and (
            owner_plan.attention not in {"gqa", "projection_only"}
            or owner_plan.cache_kind != "dense"
            or (owner_plan.num_kv_heads, owner_plan.head_dim) != (plan.num_kv_heads, plan.head_dim)
        ):
            raise ModelingError(f"model_shared_kv_geometry_mismatch:{index}:{owner}")
        # A mapping through another consumer resolves to its physical owner.
        owner = result[owner].kv_owner_layer_id if owner < index else owner
        result.append(replace(plan, kv_owner_layer_id=owner, owns_long_kv=owner == index))
    return result


def _dit_config(c):
    config = c.get("dit_config")
    if not (
        isinstance(config, Mapping)
        and {"double_stream_layers", "single_stream_layers"} <= c.keys()
        and {"rope_axes", "patch_size", "latent_channels"} <= config.keys()
    ):
        return None
    dual = positive(c, "double_stream_layers")
    single = positive(c, "single_stream_layers")
    if dual + single != positive(c, "num_hidden_layers"):
        raise ModelingError("dit_stream_block_count_mismatch")
    rope_axes = tuple(config["rope_axes"])
    if len(rope_axes) != 3 or any(axis < 2 or axis % 2 for axis in rope_axes):
        raise ModelingError("dit_rope_requires_three_even_axes")
    if sum(rope_axes) != positive(c, "head_dim"):
        raise ModelingError("dit_rope_axes_must_sum_to_head_dim")
    return {**config, "double_stream_layers": dual, "single_stream_layers": single}


def _composable_metadata(c, config, gaps, unknown, dit_config):
    rope = declared_rope(c)
    context = declared_context(c)
    metadata = {
        "model_coverage": "partial" if gaps else "complete",
        "unmodeled_features": gaps,
        "degraded_submodules": tuple(
            gap for gap in gaps
            if "proxy" in gap or "unmodeled" in gap or "unresolved" in gap
            or "_core" in gap or gap.startswith("core_")
        ),
        "unrecognized_config_fields": {field: c[field] for field in unknown},
        "source_config_sha256": hashlib.sha256(json.dumps(
            config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "source_model_type": str(c.get("model_type", "")),
        "declared_quantization": c.get("quantization_config", {}),
        **({"dit_config": dit_config} if dit_config is not None else {}),
        **({"routed_scaling_factor": c["routed_scaling_factor"]}
           if isinstance(c.get("routed_scaling_factor"), (int, float))
           and not isinstance(c.get("routed_scaling_factor"), bool) else {}),
        **({"ngram_embedding": dict(c["ngram_embedding"])}
           if isinstance(c.get("ngram_embedding"), Mapping) else {}),
        **({"rope_parameters": rope} if rope else {}),
        **({"max_position_embeddings": int(context["max_position_embeddings"])}
           if "max_position_embeddings" in context else {}),
    }
    return tuple(sorted((key, json_sequences(value)) for key, value in metadata.items()))


def _composable_plans(c, family, dit_config):
    if family == "standard_deepseek":
        from .deepseek import (
            _aux_standard_deepseek,
            _standard_deepseek_gaps,
            _standard_deepseek_plans,
        )
        return _standard_deepseek_plans(c), list(_standard_deepseek_gaps(c)), _aux_standard_deepseek(c)
    if family == "standard_glm":
        from .glm import _aux_standard_glm, _standard_glm_gaps, _standard_glm_plans
        if c.get("kv_lora_rank"):
            from .deepseek import _standard_deepseek_plans
            plans = _standard_deepseek_plans(c)
        else:
            plans = _standard_glm_plans(c)
        return plans, list(_standard_glm_gaps(c)), _aux_standard_glm(c)
    if family == "standard_minimax_m2":
        from .qwen import _standard_qwen_plans

        standard = {
            **c, "num_experts": c["num_local_experts"],
            "moe_intermediate_size": c["intermediate_size"],
            "partial_rotary_factor": c["rotary_dim"] / c["head_dim"],
        }
        plans = [
            replace(plan, router_mode=c["scoring_func"], router_noaux_tc=c["use_routing_bias"])
            for plan in _standard_qwen_plans(standard)
        ]
        return plans, ["minimax_m2_tp_qk_norm", "optional_draft_structure_unresolved:num_mtp_modules"], None
    if family == "standard_qwen":
        from .qwen import _aux_standard_qwen, _standard_qwen_gaps, _standard_qwen_plans
        return _standard_qwen_plans(c), list(_standard_qwen_gaps(c)), _aux_standard_qwen(c)
    if family == "standard_kimi":
        from .kimi import _aux_standard_kimi, _standard_kimi_gaps, _standard_kimi_plans
        return _standard_kimi_plans(c), list(_standard_kimi_gaps(c)), _aux_standard_kimi(c)
    if _is_dual_sublayer_block_config(c):
        plans, gaps = _longcat_plans(c)
        return plans, gaps, None
    plans, gaps = generic_plans(c, dit_config=dit_config)
    if dit_config is None and str(c.get("model_type", "")) not in {"llama", "mistral"}:
        gaps.append("generic_architecture_semantics_not_fully_verified")
    return plans, gaps, None


def _composable_mtp(config: Mapping[str, Any], plans: list[LayerPlan]) -> AuxiliarySpec | None:
    """Declare NextN MLA geometry for the native dense and routed draft blocks."""
    count = int(config.get("num_mtp_layers") or 0)
    dense = _is_dual_sublayer_block_config(config)
    if not count or not (dense or config.get("model_type") in {"bailing_moe_v3", "bailing_hybrid"}):
        return None
    mla = next(plan for plan in plans if plan.attention == "mla")
    routed = next((plan for plan in plans if plan.ffn == "moe"), mla)
    return AuxiliarySpec(mtp=DraftSpec(
        kind="mtp", layers=count, hidden_size=positive(config, "hidden_size"),
        intermediate_size=positive(config, "intermediate_size"),
        num_heads=mla.num_heads, num_kv_heads=mla.num_kv_heads, head_dim=mla.head_dim,
        q_width=mla.num_heads * mla.head_dim, kv_width=mla.kv_lora_rank + mla.qk_rope_head_dim,
        attention_kind="mla", kv_cache_elements=mla.kv_lora_rank + mla.qk_rope_head_dim,
        q_lora_rank=mla.q_lora_rank, kv_lora_rank=mla.kv_lora_rank,
        qk_nope_head_dim=mla.qk_nope_head_dim, qk_rope_head_dim=mla.qk_rope_head_dim,
        v_head_dim=mla.v_head_dim, num_experts=0 if dense else routed.num_experts,
        top_k=0 if dense else routed.top_k,
        expert_intermediate_size=0 if dense else routed.moe_intermediate_size,
        num_shared_experts=0 if dense else routed.num_shared_experts,
        vocab_size=positive(config, "vocab_size"), embedding_owned=True, embedding_count=1,
        target_shared_lm_head=True,
        source=merge_source({"declaration": "num_mtp_layers", "feature_projection": "replicated"}),
    ))


def build_composable(key, config, family="generic"):
    c = normalize_config(config)
    dit_config = _dit_config(c)
    plans, gaps, aux = _composable_plans(c, family, dit_config)
    plans = shared_owners(c, plans, gaps)
    if aux is None:
        aux = _composable_mtp(c, plans)
        if aux is not None:
            gaps.remove("optional_draft_structure_unresolved:num_mtp_layers")
    quant, quant_gaps = resolve_quant(c)
    quant = resolve_native_formats(quant, c)
    if (
        family == "standard_deepseek"
        and any(p.owns_index_k for p in plans)
        and str(quant.index_dtype or "bf16") == "bf16"
        and str(quant.index_scale_dtype or "none") in {"", "none"}
    ):
        quant = replace(quant, index_dtype="int8", index_scale_dtype="fp16")
    gaps.extend(quant_gaps)
    if c.get("hidden_act", "silu") not in {"silu", "swiglu", "situ"}:
        gaps.append(f"ffn_activation:{c['hidden_act']}:silu_proxy")
    consumed_extra = (
        {"index_topk", "index_n_heads", "index_head_dim"}
        if family in {"standard_deepseek", "standard_glm"} else
        {"zero_expert_num", "ngram_embedding", "dual_sublayers_per_block", "routed_scaling_factor"}
        if _is_dual_sublayer_block_config(c) else ()
    )
    unknown = unrecognized_fields(config, consumed=consumed_extra)
    gaps.extend("unrecognized_config_field:" + field for field in unknown)
    from .vision import kimi_patch_merger

    _, text, vision = flatten_config(config)
    vision_spec = kimi_patch_merger(config, text)
    if vision_spec is None and (vision or config.get("vision_tower")):
        gaps.append("vision_encoder_and_projector:language_backbone_only")
    if c.get("rope_scaling"):
        gaps.append("rope_scaling_variant")
    gaps = tuple(sorted(set(gaps)))
    h = positive(c, "hidden_size")
    first = plans[0]
    mla_plan = next((p for p in plans if p.attention == "mla"), None)
    mla = (MlaSpec(mla_plan.q_lora_rank, mla_plan.kv_lora_rank,
                   mla_plan.qk_nope_head_dim, mla_plan.qk_rope_head_dim, mla_plan.v_head_dim,
                   o_lora_rank=mla_plan.o_lora_rank, o_groups=mla_plan.o_groups,
                   index_topk=mla_plan.index_topk, index_head_dim=mla_plan.index_dim,
                   index_n_heads=mla_plan.index_heads,
                   compress_ratio=mla_plan.compress_ratio,
                   sliding_window=mla_plan.window)
           if mla_plan else None)
    metadata = _composable_metadata(c, config, gaps, unknown, dit_config)
    metadata_map = dict(metadata)
    model = ModelSpec(
        name=key, layers=len(plans), body_layers=len(plans), hidden_size=h,
        num_heads=first.num_heads, num_kv_heads=first.num_kv_heads, head_dim=first.head_dim,
        intermediate_size=positive(c, "intermediate_size", c.get("moe_intermediate_size")),
        vocab_size=positive(c, "vocab_size"), attention=first.attention,
        ffn="moe" if any(p.ffn == "moe" for p in plans) else "dense",
        activation_dtype=quant.native_format, compute_dtype=quant.native_format,
        weight_dtype=quant.weight_format, kv_dtype=quant.kv_dtype, quant=quant,
        quantization=quant.name, norm_eps=float(c.get("rms_norm_eps", 1e-6)),
        num_experts=max(p.num_experts for p in plans), top_k=max(p.top_k for p in plans),
        moe_intermediate_size=max(p.moe_intermediate_size for p in plans),
        num_shared_experts=max(p.num_shared_experts for p in plans),
        zero_expert_num=max((int(getattr(p, "zero_expert_num", 0) or 0) for p in plans), default=0),
        tie_word_embeddings=bool(c.get("tie_word_embeddings", False)),
        expert_routing_source="uniform", layer_plans=tuple(plans), mla=mla,
        auxiliary=aux, vision=vision_spec, metadata=metadata,
        state_bytes_per_request=sum(p.state_bytes_total for p in plans),
    )
    from .model_facts import _model_weight_totals, with_catalog_facts
    from .weights import cache_row_bytes_by_layer
    params, weights, draft_params, draft_weights = _model_weight_totals(model)
    model = with_catalog_facts(model, (
        ("profile", family), ("model_type", c.get("model_type", "")),
        ("num_nextn_predict_layers", int(c.get("num_nextn_predict_layers", 0) or 0)),
        ("parameter_count_body", params), ("resident_weight_bytes_body", weights),
        ("parameter_count_optional_draft", draft_params), ("optional_draft_weight_bytes", draft_weights),
        ("cache_row_bytes_by_layer", cache_row_bytes_by_layer(model)),
        ("model_coverage", metadata_map["model_coverage"]),
        ("attention_types", {kind: sum(p.attention == kind for p in plans)
                             for kind in sorted({p.attention for p in plans})}),
        ("ffn_types", {kind: sum(p.ffn == kind for p in plans)
                       for kind in sorted({p.ffn for p in plans})}),
        ("routed_expert_hidden_size", (
            None if c.get("routed_expert_hidden_size") is None
            else int(c["routed_expert_hidden_size"])
        )),
    ))
    return model
