# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi K3 hybrid and standard Kimi-K2/Kimi-VL text adapters.

[Role]
  Normalize native one-based attention layer lists, KDA recurrent/convolution
  state, latent routed experts, shared experts and residual-block metadata, and
  delegate standard K2/VL text structure to the shared DeepSeek MLA helpers.

[Invariants]
  * Native one-based full/KDA lists are converted exactly once.
  * KDA state is heads*Dk*Dv FP32 plus a separate bounded convolution ring.
  * Routed width 3584 is distinct from residual/shared 7168.
  * Standard K2/VL never inherit KDA, latent-expert, mHC or DSpark structure;
    their vision tower remains an explicit unmodeled gap.

[Timeouts & Locks]
  Pure mapping reads. The standard DeepSeek dependency is imported lazily.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

from mindie_agent.sim.catalog.config import _int
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import (
    normalize_json_object,
    wire_array,
    wire_integer,
    wire_number,
    wire_required_integer,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, merge_source

#: Declared KDA state representations: one FP32 recurrent state element and
#: one BF16 short-convolution element.
KDA_STATE_DTYPE_BYTES = 4
CONV_STATE_DTYPE_BYTES = 2
KIMI_DSPARK_LAYERS = 5
KIMI_DSPARK_INTERMEDIATE = 14336
KIMI_DSPARK_MLA_HEADS = 64
KIMI_DSPARK_MLA_HEAD_DIM = 192
KIMI_DSPARK_Q_LORA_RANK = 1536
KIMI_DSPARK_KV_LORA_RANK = 512
KIMI_DSPARK_QK_NOPE_DIM = 128
KIMI_DSPARK_QK_ROPE_DIM = 64
KIMI_DSPARK_V_HEAD_DIM = 128
KIMI_DSPARK_MLA_KV_ELEMENTS = 576
KIMI_DSPARK_KV_PLANES = 2
KIMI_DSPARK_GQA_HEADS = 64
KIMI_DSPARK_GQA_KV_HEADS = 16
KIMI_DSPARK_GQA_HEAD_DIM = 64
KIMI_DSPARK_PP_CAPABILITY = (1, 2, 4, 8, 16)
KIMI_DEFAULT_VOCAB_SIZE = 163840
KIMI_DSPARK_MLA_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/kimi_k3/kimi_k3_dspark.py",
    source_sha256="6af8077aab72054aca0df8d3dd97e1ece568acd4c32976015e30b9f61f0a63d6",
).to_dict()
KIMI_DSPARK_GQA_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/qwen3_dspark.py",
    source_sha256="62d27df987013fc808b3d03a0730056e1a37f941790ad8299c090f2e3ef48d38",
).to_dict()


class _KimiActivation(TypedDict):
    ffn_activation: str
    activation_situ_beta: float
    activation_situ_linear_beta: Slot[float]


def _external_dspark_config(filename: str) -> Mapping[str, JsonValue]:
    path = Path(__file__).resolve().parent.parent / "_data" / "model_configs" / filename
    if not path.is_file():
        return {}
    declared: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    return normalize_json_object(declared)


def _dspark_block5_causal(c: Mapping[str, JsonValue], config: Mapping[str, JsonValue]) -> bool:
    if "full_attention_causal" in c:
        return bool(c.get("full_attention_causal", False))
    if "full_attention_causal" in config:
        return bool(config.get("full_attention_causal", False))
    companion = _external_dspark_config("kimi-k3-dspark-block5.json")
    dflash = c.get("dflash_config") or companion.get("dflash_config")
    if isinstance(dflash, Mapping) and "causal" in dflash:
        return bool(dflash["causal"])
    return bool(companion.get("full_attention_causal", False))


def _kimi_plans(config: Mapping[str, JsonValue]) -> list[LayerPlan]:
    text = config.get("text_config")
    c = {**config, **text} if isinstance(text, dict) else dict(config)
    h = wire_required_integer(c, "hidden_size")
    layers = wire_required_integer(c, "num_hidden_layers")
    experts = _int(c, "num_experts")
    top_k = _int(c, "num_experts_per_token", _int(c, "num_experts_per_tok"))
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "num_shared_experts")
    dense_i = _int(c, "intermediate_size")
    dense_first = _int(c, "first_k_dense_replace")
    latent = _int(c, "routed_expert_hidden_size", h)
    if latent <= 0:
        raise ModelingError(f"model_config_kimi_latent_invalid:{latent}")
    latent = 0 if latent == h else latent
    latent_norm_position = "post" if latent and c.get("latent_moe_use_norm", False) else "none"
    linear = c.get("linear_attn_config")
    if not isinstance(linear, dict):
        raise ModelingError("model_config_kimi_linear_attn_missing")
    full_one_based = {wire_integer(v, "invalid_native_layer") for v in wire_array(linear.get("full_attn_layers", []), "invalid_full_attn_layers")}
    kda_one_based = {wire_integer(v, "invalid_native_layer") for v in wire_array(linear.get("kda_layers", []), "invalid_kda_layers")}
    if not full_one_based and not kda_one_based:
        raise ModelingError("model_config_kimi_attention_layers_missing")
    if full_one_based and kda_one_based and full_one_based & kda_one_based:
        raise ModelingError("model_config_kimi_attention_layers_overlap")
    if full_one_based:
        full_zero = {v - 1 for v in full_one_based}
    else:
        full_zero = set(range(layers)) - {v - 1 for v in kda_one_based}
    kda_zero = set(range(layers)) - full_zero
    if any(v < 0 or v >= layers for v in full_zero | kda_zero):
        raise ModelingError("model_config_kimi_native_layer_out_of_range")
    heads = wire_required_integer(c, "num_attention_heads")
    kv_heads = wire_required_integer(c, "num_key_value_heads")
    q_rank = _int(c, "q_lora_rank")
    kv_rank = wire_required_integer(c, "kv_lora_rank")
    qk_nope = wire_required_integer(c, "qk_nope_head_dim")
    rope = wire_required_integer(c, "qk_rope_head_dim")
    v_dim = wire_required_integer(c, "v_head_dim")
    gate_lower_bound = linear.get("gate_lower_bound")
    if gate_lower_bound is not None:
        if isinstance(gate_lower_bound, bool) or not isinstance(gate_lower_bound, (int, float)):
            raise ModelingError("model_config_kimi_gate_lower_bound_must_be_numeric")
        gate_lower_bound = float(gate_lower_bound)
    kda_heads = wire_integer(linear.get("num_heads", 0) or 0, "invalid_linear_attention_dimension")
    kda_dim = wire_integer(linear.get("head_dim", 0) or 0, "invalid_linear_attention_dimension")
    conv_k = wire_integer(linear.get("short_conv_kernel_size", 4) or 4, "invalid_linear_attention_dimension")
    if kda_heads <= 0 or kda_dim <= 0:
        raise ModelingError("model_config_kimi_kda_heads_missing")
    use_full_rank_gate = "use_full_rank_gate" in linear and bool(linear["use_full_rank_gate"])
    kda_gate_rank = 0 if use_full_rank_gate else kda_dim
    conv_width = 3 * kda_heads * kda_dim
    activation: _KimiActivation = {
        "ffn_activation": str(c.get("hidden_act", "silu")),
        "activation_situ_beta": wire_number(c.get("activation_situ_beta", 1.0), "invalid_activation_situ_beta"),
        "activation_situ_linear_beta": (
            Slot.of(wire_number(c["activation_situ_linear_beta"], "invalid_activation_situ_linear_beta"))
            if c.get("activation_situ_linear_beta") is not None else EMPTY_SLOT),
    }
    router_mode = str(c.get("moe_router_activation_func", c.get("scoring_func", "sigmoid")))
    router_norm_topk = bool(c.get("moe_renormalize", c.get("norm_topk_prob", False)))
    router_groups = _int(c, "num_expert_group", _int(c, "n_group"))
    router_group_topk = _int(c, "topk_group")
    # Kimi K3 keeps the DeepSeek noaux_tc selection chain (sigmoid scores,
    # FP32 correction bias, group Top2/TopK, unbiased gather and routed scale).
    noaux_tc = str(c.get("topk_method", "")) == "noaux_tc"
    scaling = wire_number(c.get("routed_scaling_factor") or 1.0, "invalid_routed_scaling_factor")
    plans: list[LayerPlan] = []
    for index in range(layers):
        ffn = "dense" if index < dense_first else "moe"
        if index in kda_zero:
            plans.append(LayerPlan(
                index=index, attention="kda", architecture="kda", ffn=ffn,
                num_heads=0, num_kv_heads=0, head_dim=0,
                intermediate_size=dense_i if ffn == "dense" else 0,
                num_experts=experts if ffn == "moe" else 0,
                top_k=top_k if ffn == "moe" else 0,
                moe_intermediate_size=moe_i if ffn == "moe" else 0,
                num_shared_experts=shared if ffn == "moe" else 0,
                expert_latent_size=latent if ffn == "moe" else 0,
                expert_latent_norm_position=latent_norm_position if ffn == "moe" else "none",
                router_input_size=h,
                shared_intermediate_size=shared * moe_i if ffn == "moe" else 0,
                router_mode=router_mode,
                router_dtype="fp32" if ffn == "moe" else "",
                router_norm_topk=router_norm_topk,
                router_groups=router_groups if ffn == "moe" else 0,
                router_group_topk=router_group_topk if ffn == "moe" else 0,
                router_noaux_tc=noaux_tc and ffn == "moe",
                routed_scaling_factor=scaling,
                linear_heads=kda_heads, linear_head_dim=kda_dim,
                linear_key_heads=kda_heads, linear_key_head_dim=kda_dim,
                linear_value_heads=kda_heads,
                # The K3 KDA caller packs its input projections so one GEMM
                # serves each identical operand representation.
                packed_input_projection=True,
                gate_rank=kda_gate_rank,
                conv_kernel=conv_k, conv_width=conv_width,
                recurrent_state_elements=kda_heads * kda_dim * kda_dim,
                recurrent_state_dtype="fp32",
                kda_gate_lower_bound=Slot.of(gate_lower_bound) if gate_lower_bound is not None else EMPTY_SLOT,
                conv_state_elements=conv_width * (conv_k - 1),
                conv_state_dtype="bf16",
                state_bytes=float(kda_heads * kda_dim * kda_dim * KDA_STATE_DTYPE_BYTES
                                  + conv_width * (conv_k - 1) * CONV_STATE_DTYPE_BYTES),
                residual_block_size=_int(c, "attn_res_block_size"),
                native_layer_id=index + 1, scope="body",
                kv_owner_layer_id=index, **activation,
            ))
        else:
            plans.append(LayerPlan(
                index=index, attention="mla", architecture="mla", ffn=ffn,
                num_heads=heads, num_kv_heads=kv_heads,
                head_dim=qk_nope + rope,
                q_lora_rank=q_rank, kv_lora_rank=kv_rank,
                qk_nope_head_dim=qk_nope, qk_rope_head_dim=rope, v_head_dim=v_dim,
                mla_variant="latent_mla",
                mla_output_gate=(
                    bool(c["mla_use_output_gate"]) if "mla_use_output_gate" in c else use_full_rank_gate
                ),
                # K3 keeps a 64-element learned positional tail in the cache
                # row but executes no rotary operator on it.
                mla_use_nope=bool(c.get("mla_use_nope", True)),
                mla_qkv_a_gate_fused=False,
                kv_cache_elements=kv_rank + rope,
                intermediate_size=dense_i if ffn == "dense" else 0,
                num_experts=experts if ffn == "moe" else 0,
                top_k=top_k if ffn == "moe" else 0,
                moe_intermediate_size=moe_i if ffn == "moe" else 0,
                num_shared_experts=shared if ffn == "moe" else 0,
                expert_latent_size=latent if ffn == "moe" else 0,
                expert_latent_norm_position=latent_norm_position if ffn == "moe" else "none",
                router_input_size=h,
                shared_intermediate_size=shared * moe_i if ffn == "moe" else 0,
                router_mode=router_mode,
                router_dtype="fp32" if ffn == "moe" else "",
                router_norm_topk=router_norm_topk,
                router_groups=router_groups if ffn == "moe" else 0,
                router_group_topk=router_group_topk if ffn == "moe" else 0,
                router_noaux_tc=noaux_tc and ffn == "moe",
                routed_scaling_factor=scaling,
                residual_block_size=_int(c, "attn_res_block_size"),
                native_layer_id=index + 1, scope="body",
                kv_owner_layer_id=index, **activation,
            ))
    from .paired_sfa import sparse_plans
    lower: Callable[[Mapping[str, JsonValue], list[LayerPlan]], list[LayerPlan]] = sparse_plans
    return lower(c, plans)


def kimi_dspark_for_checkpoint(
    model: ModelSpec, checkpoint_id: str,
) -> Slot[DraftSpec]:
    """Resolve the declared SWA2048 or MLA DSpark companion geometry for K3 targets."""
    if not any(plan.attention == "kda" for plan in model.layer_plans) or not any(
        plan.attention == "mla" and plan.mla_output_gate and plan.mla_use_nope
        for plan in model.layer_plans
    ):
        return EMPTY_SLOT
    from mindie_agent.sim.catalog.companion_drafts import (
        COMPANION_DRAFTS,
        MLA_COMPANION_PROFILES,
    )

    key = checkpoint_id.casefold()
    declared = COMPANION_DRAFTS.get(key)
    if declared is not None and declared.kind == "dspark":
        if declared.hidden_size != model.hidden_size:
            raise ModelingError(f"draft_hidden_size_mismatch:{checkpoint_id}:{model.hidden_size}")
        return Slot.of(declared.bind(model, checkpoint_id))
    companion = _external_dspark_config("kimi-k3-dspark-block5.json")
    c: dict[str, JsonValue] = {
        "hidden_size": wire_integer(companion["hidden_size"], "invalid_hidden_size"),
        "vocab_size": wire_integer(companion["vocab_size"], "invalid_vocab_size"),
        "dspark_attention_kind": "mla",
        "dspark_block_size": wire_integer(companion["block_size"], "invalid_block_size"),
        "dspark_markov_rank": wire_integer(companion["markov_rank"], "invalid_markov_rank"),
        "dspark_target_layer_ids": companion["target_layer_ids"],
        "max_position_embeddings": companion["max_position_embeddings"],
        "full_attention_causal": companion["full_attention_causal"],
    }
    if c["hidden_size"] != model.hidden_size:
        raise ModelingError(f"draft_hidden_size_mismatch:{checkpoint_id}:{model.hidden_size}")
    draft = _aux_kimi(c, companion).dspark.value
    bound = replace(
        draft,
        checkpoint_repo=checkpoint_id,
        source=merge_source(dict(draft.source), Slot.of({"checkpoint_repo": checkpoint_id})),
    )
    profile = MLA_COMPANION_PROFILES.get(key)
    return Slot.of(profile.bind(bound, model) if profile is not None else bound)


def _aux_kimi(c: Mapping[str, JsonValue], config: Mapping[str, JsonValue]) -> AuxiliarySpec:
    from mindie_agent.sim.catalog.draft_spec import parse_draft_max_position_embeddings
    linear = c.get("linear_attn_config")
    has_full_rank_gate = isinstance(linear, Mapping) and "use_full_rank_gate" in linear and bool(linear["use_full_rank_gate"])
    if not has_full_rank_gate and not c.get("dspark_attention_kind") and not c.get("dspark_block_size"):
        return AuxiliarySpec()
    h = wire_integer(c["hidden_size"], "invalid_hidden_size")
    mla_block = c.get("dspark_attention_kind") == "mla" or c.get("dspark_block_size") == 5
    draft_max_len = parse_draft_max_position_embeddings(c) or parse_draft_max_position_embeddings(config)
    if mla_block:
        markov = _int(c, "dspark_markov_rank", 256)
        target_ids = tuple(wire_integer(v, "catalog_numeric_value_invalid") for v in (
            wire_array(c.get("dspark_target_layer_ids") or [2, 23, 47, 71, 89], "invalid_dspark_target_layer_ids")))
        block = _int(c, "dspark_block_size", 5)
        dspark = DraftSpec(
            kind="dspark", layers=KIMI_DSPARK_LAYERS, hidden_size=h,
            intermediate_size=KIMI_DSPARK_INTERMEDIATE,
            num_heads=KIMI_DSPARK_MLA_HEADS, num_kv_heads=1,
            head_dim=KIMI_DSPARK_MLA_HEAD_DIM,
            q_lora_rank=KIMI_DSPARK_Q_LORA_RANK, kv_lora_rank=KIMI_DSPARK_KV_LORA_RANK,
            qk_nope_head_dim=KIMI_DSPARK_QK_NOPE_DIM,
            qk_rope_head_dim=KIMI_DSPARK_QK_ROPE_DIM,
            v_head_dim=KIMI_DSPARK_V_HEAD_DIM,
            kv_cache_elements=KIMI_DSPARK_MLA_KV_ELEMENTS,
            q_width=KIMI_DSPARK_MLA_HEADS * KIMI_DSPARK_MLA_HEAD_DIM,
            kv_width=KIMI_DSPARK_MLA_KV_ELEMENTS,
            attention_kind="mla", mla_variant="latent_mla",
            target_layer_ids=target_ids, block_size=block, markov_rank=markov,
            confidence_enabled=True, confidence_executes=False,
            confidence_input_width=h + markov,
            target_shared_embedding=True, target_shared_lm_head=True,
            base_logits=True, markov_replicated=True,
            noncausal_query_block=not _dspark_block5_causal(c, config),
            pp_capability=KIMI_DSPARK_PP_CAPABILITY,
            vocab_size=wire_integer(c.get("vocab_size", KIMI_DEFAULT_VOCAB_SIZE), "invalid_vocab_size"),
            num_experts=0, top_k=0,
            max_position_embeddings=draft_max_len,
            source=merge_source(
                KIMI_DSPARK_MLA_SOURCE,
                Slot.of({
                    "kind": "external_kimi_k3_dspark",
                    "independent_context": "true",
                    "context_projection_mode": "mla_prolog",
                    "embedding_owned_on_pp": "true",
                }),
            ),
            notes=("external five-layer MLA dense draft; selected via explicit draft mode",),
            independent_context=True,
            context_projection_mode="mla_prolog",
        )
        return AuxiliarySpec(
            dspark=Slot.of(dspark), external_draft_key="kimi-k3-dspark-block5",
            notes=("native K3 num_nextn_predict_layers=0 does not remove selected external DSpark",),
        )
    target_ids = (7, 23, 51, 67, 83)
    block = 7
    markov = 256
    dspark = DraftSpec(
        kind="dspark", layers=KIMI_DSPARK_LAYERS, hidden_size=h,
        intermediate_size=KIMI_DSPARK_INTERMEDIATE,
        num_heads=KIMI_DSPARK_GQA_HEADS, num_kv_heads=KIMI_DSPARK_GQA_KV_HEADS, head_dim=KIMI_DSPARK_GQA_HEAD_DIM,
        kv_cache_elements=KIMI_DSPARK_KV_PLANES * KIMI_DSPARK_GQA_KV_HEADS * KIMI_DSPARK_GQA_HEAD_DIM,
        q_width=KIMI_DSPARK_GQA_HEADS * KIMI_DSPARK_GQA_HEAD_DIM,
        kv_width=KIMI_DSPARK_GQA_KV_HEADS * KIMI_DSPARK_GQA_HEAD_DIM,
        attention_kind="gqa", qk_norm=True,
        target_layer_ids=target_ids, block_size=block, markov_rank=markov,
        confidence_enabled=True, confidence_executes=False,
        confidence_input_width=h + markov,
        target_shared_embedding=True, target_shared_lm_head=True,
        base_logits=True, markov_replicated=True,
        noncausal_query_block=True, pp_capability=KIMI_DSPARK_PP_CAPABILITY,
        vocab_size=wire_integer(c.get("vocab_size", KIMI_DEFAULT_VOCAB_SIZE), "invalid_vocab_size"),
        num_experts=0, top_k=0,
        max_position_embeddings=draft_max_len,
        source=merge_source(
            KIMI_DSPARK_GQA_SOURCE,
            Slot.of({
                "kind": "external_kimi_k3_dspark",
                "independent_context": "true",
                "context_projection_mode": "fused_kv_bank",
                "dcp_sharded": "false",
            }),
        ),
        notes=("external five-layer dense draft; selected via explicit draft mode",),
        independent_context=True,
        context_projection_mode="fused_kv_bank",
        dcp_sharded=False,
    )
    return AuxiliarySpec(
        dspark=Slot.of(dspark), external_draft_key="kimi-k3-dspark",
        notes=("native K3 num_nextn_predict_layers=0 does not remove selected external DSpark",),
    )


# --- standard Kimi-K2 / Kimi-VL text bodies --------------------------------

def _standard_kimi_flat(
    config: Mapping[str, JsonValue],
) -> tuple[dict[str, JsonValue], Slot[Mapping[str, JsonValue]]]:
    """Adapter selection is external; text geometry survives nested type tags."""
    text = config.get("text_config")
    c = {**config, **text} if isinstance(text, dict) else dict(config)
    vision = config.get("vision_config")
    return c, Slot.of(vision) if isinstance(vision, dict) else EMPTY_SLOT


def _standard_kimi_plans(config: Mapping[str, JsonValue]) -> list[LayerPlan]:
    """K2/VL text body: native DeepSeek MLA + first-dense/modulo MoE schedule."""
    from mindie_agent.sim.catalog.deepseek import _standard_deepseek_plans

    c, _ = _standard_kimi_flat(config)
    return _standard_deepseek_plans(c, packed_input_projection=True)


def _aux_standard_kimi(config: Mapping[str, JsonValue]) -> AuxiliarySpec:
    """No invented K3 DSpark/MTP; only the shared DeepSeek native aux rule."""
    from mindie_agent.sim.catalog.deepseek import _aux_standard_deepseek

    c, _ = _standard_kimi_flat(config)
    result = _aux_standard_deepseek(c)
    return result.value_or(AuxiliarySpec())


def _standard_kimi_gaps(config: Mapping[str, JsonValue]) -> tuple[str, ...]:
    """Shared MLA gaps plus structural vision and hybrid-field visibility."""
    from mindie_agent.sim.catalog.deepseek import _standard_deepseek_gaps

    c, vision = _standard_kimi_flat(config)
    gaps = list(_standard_deepseek_gaps(c))
    has_vision = (
        vision.present
        or bool(config.get("vision_config"))
        or bool(config.get("vision_tower"))
        or "media_placeholder_token_id" in config
        or "media_placeholder_token_id" in c
        or "image_token_id" in config
        or "image_token_id" in c
    )
    from .vision import kimi_patch_merger

    if has_vision and not kimi_patch_merger(config, c).present:
        gaps.extend(("vision_tower_unmodeled", "vision_projector_unmodeled"))
    if any(key in c for key in (
        "linear_attn_config", "kda_layers", "linear_num_key_heads",
        "linear_key_head_dim", "linear_conv_kernel_dim", "attn_res_block_size",
    )):
        gaps.append("kda_fields_present_in_standard_kimi_config")
    if any(key in c for key in (
        "routed_expert_hidden_size", "latent_moe_use_norm",
        "expert_latent_size", "latent_moe_intermediate_size",
    )):
        gaps.append("latent_expert_fields_present_in_standard_kimi_config")
    if any("dspark" in str(key).lower() or "dflash" in str(key).lower() for key in c):
        gaps.append("dspark_fields_present_in_standard_kimi_config")
    return tuple(dict.fromkeys(gaps, True).keys())
