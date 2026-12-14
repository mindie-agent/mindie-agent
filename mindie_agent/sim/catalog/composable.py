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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Protocol, TypedDict

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    wire_array,
    wire_integer,
    wire_number,
)
from mindie_agent.sim.schema.model import LayerPlan, MlaSpec, ModelSpec
from mindie_agent.sim.schema.model_types import (
    AuxiliarySpec,
    DraftSpec,
    ModelCoverageReport,
    ModelLoweringHints,
    QuantSpec,
    hydrate_model_lowering_hints_bridge,
    merge_source,
)

from .hf_config import (
    declared_context,
    declared_rope,
    normalize_config,
    resolve_native_formats,
    resolve_quant,
    unrecognized_fields,
)

_LONGCAT_SUBLAYERS_PER_BLOCK = 2
_DSA_FIELDS = ("index_topk", "index_n_heads", "index_head_dim")
_CHECKPOINT_MTP_FIELDS = ("use_mtp", "num_mtp_modules", "mtp_transformer_layers")
_GENERIC_MTP_COUNT_KEYS = (
    "num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "num_mtp_modules",
)


class _MlaFields(TypedDict):
    attention: str
    architecture: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_variant: str
    kv_cache_elements: int
    owns_long_kv: bool
    scope: str


class _GenericLayerGeometry(TypedDict, total=False):
    cache_kind: str
    conv_kernel: int
    conv_state_elements: int
    conv_width: int
    index_dim: int
    index_heads: int
    index_k_owner_layer_id: int
    index_query_per_layer: bool
    index_topk: int
    indexer: bool
    indexer_type: str
    kv_lora_rank: int
    linear_head_dim: int
    linear_heads: int
    linear_key_head_dim: int
    linear_key_heads: int
    linear_value_heads: int
    mla_variant: str
    noncausal_attention: bool
    owns_index_k: bool
    owns_topk: bool
    q_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    recurrent_state_elements: int
    topk_owner_layer_id: int
    v_head_dim: int


class _GenericLayerFields(_GenericLayerGeometry):
    index: int
    native_layer_id: int
    attention: str
    architecture: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    ffn: str
    intermediate_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    num_shared_experts: int
    shared_intermediate_size: int
    shared_expert_gate: bool
    router_input_size: int
    router_mode: str
    router_norm_topk: bool
    kv_owner_layer_id: int
    owns_long_kv: bool
    qk_norm: bool
    q_output_gate: bool
    expert_latent_size: int
    window: int


def _positive(config: Mapping[str, JsonValue], key: str, default: JsonValue = JsonNull.NULL) -> int:
    value = wire_integer(config.get(key, default), f"model_config_dimension_required:{key}")
    if value <= 0:
        raise ModelingError(f"model_config_dimension_required:{key}")
    return value


def _config_section(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


class _UnrecognizedFields(Protocol):
    def __call__(self, config: Mapping[str, JsonValue], *, consumed: set[str]) -> tuple[str, ...]: ...


def _generic_declared_nextn(c: Mapping[str, JsonValue]) -> int:
    for key in _GENERIC_MTP_COUNT_KEYS:
        val = wire_integer(c.get(key) or 0, "catalog_numeric_value_invalid")
        if val > 0:
            return val
    return 0


def _longcat_plans(c: Mapping[str, JsonValue]) -> tuple[list[LayerPlan], list[str]]:
    """Expand LongCat-Flash blocks into native dual-MLA + dual-dense-MLP + 1 MoE sublayers."""
    h = _positive(c, "hidden_size")
    blocks = _positive(c, "num_hidden_layers")
    heads = _positive(c, "num_attention_heads")
    kv = _positive(c, "num_key_value_heads", heads)
    q_rank = wire_integer(c.get("q_lora_rank") or 0, "invalid_q_lora_rank")
    kv_rank = _positive(c, "kv_lora_rank")
    nope = _positive(c, "qk_nope_head_dim")
    rope = wire_integer(c.get("qk_rope_head_dim") or 0, "invalid_qk_rope_head_dim")
    v_dim = _positive(c, "v_head_dim", _positive(c, "head_dim", h // heads))
    dense_i = _positive(c, "intermediate_size", c.get("moe_intermediate_size", JsonNull.NULL))
    experts = wire_integer(c.get("n_routed_experts") or 0, "invalid_n_routed_experts")
    zero_experts = wire_integer(c.get("zero_expert_num") or 0, "invalid_zero_expert_num")
    topk = wire_integer(c.get("num_experts_per_tok") or 0, "invalid_num_experts_per_tok")
    moe_i = wire_integer(c.get("moe_intermediate_size") or dense_i, "invalid_moe_intermediate_size")
    routed_scale = wire_number(c.get("routed_scaling_factor") or 1.0, "invalid_routed_scaling_factor")
    if experts and not 0 < topk <= experts + zero_experts:
        raise ModelingError("model_moe_topk_out_of_range")
    mla_common = _MlaFields(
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


def _schedule(c: Mapping[str, JsonValue], layers: int, gaps: list[str]) -> list[str]:
    schedule = c.get("layer_attention_schedule", c.get("layer_types"))
    if schedule is not None:
        declared = wire_array(schedule, "model_attention_schedule_invalid")
        if len(declared) != layers:
            raise ModelingError("model_attention_schedule_length_mismatch")
        return [str(value) for value in declared]
    if "attn_type_list" in c:
        codes = wire_array(c["attn_type_list"], "model_attention_schedule_invalid")
        if len(codes) != layers:
            raise ModelingError("model_attention_schedule_length_mismatch")
        if str(c.get("model_type", "")) in {"minimax_m1", "minimax_text_01"}:
            # Pinned MiniMax M1/Text01 caller: 0=Lightning, 1=full attention.
            return ["lightning" if v == 0 else "gqa" if v == 1 else f"custom:{v}"
                    for v in codes]
        return [f"unresolved_attention_code:{v}" for v in codes]
    kind = c.get("attention_type", "mla" if c.get("kv_lora_rank") else "gqa")
    if "share_q_dim" in c:
        gaps.append("custom_shared_query_projection:attention_geometry_unresolved")
        kind = "unmodeled"
    return [str(kind)] * layers


def _apply_attention_geometry(c: Mapping[str, JsonValue], fields: _GenericLayerFields, gaps: list[str]) -> None:
    kind, index = fields["attention"], fields["index"]
    if kind == "mla":
        fields.update({
            "q_lora_rank": wire_integer(c.get("q_lora_rank") or 0, "invalid_attention_geometry"),
            "kv_lora_rank": _positive(c, "kv_lora_rank"),
            "qk_nope_head_dim": _positive(c, "qk_nope_head_dim"),
            "qk_rope_head_dim": wire_integer(c.get("qk_rope_head_dim") or 0, "invalid_attention_geometry"),
            "v_head_dim": _positive(c, "v_head_dim", fields["head_dim"]),
            "mla_variant": "latent_mla",
        })
        topk, heads, dim = (wire_integer(c.get(key) or 0, "invalid_attention_geometry") for key in _DSA_FIELDS)
        if min(topk, heads, dim, fields["q_lora_rank"]) > 0:
            fields.update({
                "indexer": True,
                "indexer_type": "full",
                "index_topk": topk,
                "index_heads": heads,
                "index_dim": dim,
                "owns_index_k": True,
                "owns_topk": True,
                "index_k_owner_layer_id": index,
                "topk_owner_layer_id": index,
                "index_query_per_layer": True,
            })
        return
    if kind in {"gdn", "kda"}:
        linear = _config_section(c.get("linear_attention_config", JsonNull.NULL))
        kh = wire_integer(linear.get("num_k_heads", c.get("linear_num_key_heads")) or 0, "invalid_linear_attention_geometry")
        vh = wire_integer(linear.get("num_v_heads", c.get("linear_num_value_heads")) or 0, "invalid_linear_attention_geometry")
        kd = wire_integer(linear.get("head_k_dim", c.get("linear_key_head_dim")) or 0, "invalid_linear_attention_geometry")
        vd = wire_integer(linear.get("head_v_dim", c.get("linear_value_head_dim")) or 0, "invalid_linear_attention_geometry")
        conv = wire_integer(linear.get("conv_kernel_size", c.get("linear_conv_kernel_dim")) or 0, "invalid_linear_attention_geometry")
        if min(kh, vh, kd, vd, conv) <= 0 or (kind == "kda" and (kh != vh or kd != vd)):
            fields["attention"] = "unmodeled"
            gaps.append(f"recurrent_geometry_unresolved:layer{index}:{kind}")
            return
        width = 2 * kh * kd + vh * vd
        fields.update({
            "linear_heads": vh,
            "linear_head_dim": vd,
            "linear_key_heads": kh,
            "linear_key_head_dim": kd,
            "linear_value_heads": vh,
            "conv_kernel": conv,
            "conv_width": width,
            "recurrent_state_elements": vh * kd * vd,
            "conv_state_elements": width * (conv - 1),
        })
        return
    if kind == "mamba":
        num_heads = wire_integer(c.get("mamba_num_heads") or fields["num_heads"] or 0, "invalid_mamba_num_heads")
        d_state = wire_integer(c.get("mamba_d_state") or 0, "invalid_attention_geometry")
        d_conv = wire_integer(c.get("mamba_d_conv") or 0, "invalid_attention_geometry")
        d_head = wire_integer(c.get("mamba_head_dim") or fields["head_dim"] or 0, "invalid_mamba_head_dim")
        if min(num_heads, d_state, d_conv, d_head) > 0:
            width = num_heads * d_head
            fields.update({
                "linear_heads": num_heads,
                "linear_key_heads": num_heads,
                "linear_value_heads": num_heads,
                "linear_head_dim": d_head,
                "linear_key_head_dim": d_head,
                "conv_kernel": d_conv,
                "conv_width": width,
                "recurrent_state_elements": width * d_state,
                "conv_state_elements": width * (d_conv - 1),
                "cache_kind": "mamba_state",
                "owns_long_kv": False,
            })
            return
    if kind == "lightning":
        # Known MiniMax matrices are [H,3*heads*D], [H,heads*D] gate, and [heads*D,H].
        heads, dim = fields["num_heads"], fields["head_dim"]
        fields.update({
            "attention": "projection_only",
            "num_kv_heads": heads,
            "q_output_gate": True,
            "cache_kind": "recurrent_unmodeled",
            "recurrent_state_elements": heads * dim * dim,
        })
        gaps.append(f"lightning_attention_core_and_gated_norm:layer{index}")
        return
    if kind == "unmodeled":
        gaps.append(f"unmodeled_attention_block:layer{index}")
    elif kind != "gqa":
        fields.update({
            "attention": "projection_only",
            "cache_kind": "none",
        })
        gaps.append(f"unsupported_attention_layer:{index}:{kind}")


def generic_plans(c: Mapping[str, JsonValue], *, dit_config: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT) -> tuple[list[LayerPlan], list[str]]:
    h = _positive(c, "hidden_size")
    layers = _positive(c, "num_hidden_layers")
    heads = _positive(c, "num_attention_heads")
    dim = _positive(c, "head_dim", h // heads)
    kv = _positive(c, "num_key_value_heads", heads)
    experts = wire_integer(c.get("n_routed_experts") or 0, "invalid_n_routed_experts")
    topk = wire_integer(c.get("num_experts_per_tok") or 0, "invalid_num_experts_per_tok")
    intermediate = _positive(c, "intermediate_size", c.get("moe_intermediate_size", JsonNull.NULL))
    moe_i = wire_integer(c.get("moe_intermediate_size") or intermediate, "invalid_moe_intermediate_size")
    shared = wire_integer(c.get("n_shared_experts") or 0, "invalid_n_shared_experts")
    first = wire_integer(c.get("first_k_dense_replace") or 0, "invalid_first_k_dense_replace")
    freq = _positive(c, "moe_layer_freq", 1)
    if experts and not 0 < topk <= experts:
        raise ModelingError("model_moe_topk_out_of_range")
    if heads % kv:
        raise ModelingError("model_gqa_group_not_integral")
    gaps: list[str] = []
    plans: list[LayerPlan] = []
    schedule = _schedule(c, layers, gaps)
    raw_moe = c.get("moe_layers_enum")
    moe_layers: Slot[frozenset[int]] = EMPTY_SLOT
    if isinstance(raw_moe, str):
        moe_layers = Slot.of(frozenset(int(value.strip()) for value in raw_moe.split(",") if value.strip()))
    elif raw_moe is not None and not is_wire_null(raw_moe):
        moe_layers = Slot.of(frozenset(wire_integer(value, "invalid_moe_layer")
                                      for value in wire_array(raw_moe, "invalid_moe_layers")))
    dense_layers = {wire_integer(value, "invalid_mlp_only_layer") for value in wire_array(c.get("mlp_only_layers") or [], "invalid_mlp_only_layers")}
    sparse = _config_section(c.get("sparse_attention_config", JsonNull.NULL))
    full_attention = "mla" if wire_integer(c.get("kv_lora_rank") or 0, "invalid_kv_lora_rank") > 0 else "gqa"
    for index, original_kind in enumerate(schedule):
        kind = {"full_attention": full_attention, "mha": "gqa", "mqa": "gqa",
                "sliding_attention": "gqa", "dit_full_attention": "gqa"}.get(
                    str(original_kind), str(original_kind))
        if original_kind == "linear_attention" and c.get("linear_num_key_heads"):
            kind = "gdn"
        moe = bool(experts and index >= first and index % freq == 0
                   and index not in dense_layers
                   and (not moe_layers.present or index in moe_layers.value))
        fields = _GenericLayerFields(
            index=index, native_layer_id=index, attention=kind, architecture=str(original_kind),
            num_heads=heads, num_kv_heads=kv, head_dim=dim,
            ffn="moe" if moe else "dense", intermediate_size=intermediate,
            num_experts=experts if moe else 0, top_k=topk if moe else 0,
            moe_intermediate_size=moe_i if moe else 0,
            num_shared_experts=shared if moe else 0,
            shared_intermediate_size=wire_integer(c.get("shared_expert_intermediate_size") or 0, "invalid_shared_expert_intermediate_size"),
            shared_expert_gate=bool(c.get("shared_expert_gate", False)),
            router_input_size=h, router_mode=str(c.get("scoring_func", "softmax")),
            router_norm_topk=bool(c.get("norm_topk_prob", False)),
            kv_owner_layer_id=index, owns_long_kv=True,
            qk_norm=bool(c.get("use_qk_norm", c.get("qk_norm", False))),
            q_output_gate=bool(c.get("attn_output_gate", False)),
            expert_latent_size=wire_integer(c.get("latent_moe_hidden_size") or 0, "invalid_latent_moe_hidden_size") if moe else 0,
            window=wire_integer(c.get("sliding_window") or 0, "invalid_sliding_window")
            if original_kind == "sliding_attention" else 0,
        )
        if original_kind == "dit_full_attention":
            fields.update({
                "noncausal_attention": True,
                "cache_kind": "none",
                "owns_long_kv": False,
            })
        _apply_attention_geometry(c, fields, gaps)
        if sparse and index >= wire_integer(sparse.get("sparse_layers_start", 0), "invalid_sparse_layers_start"):
            fields["attention"] = "projection_only"
            gaps.append(f"sparse_selection_and_attention_core:layer{index}")
        plans.append(LayerPlan(**fields))
    for name in ("num_mtp_layers", "num_nextn_predict_layers", "mtp_num_hidden_layers"):
        if c.get(name):
            gaps.append(f"optional_draft_structure_unresolved:{name}")
    for name in ("ngram_embedding", "zero_expert_num", "dit_config", "postnorm",
                 "sparse_attention_config", "routed_scaling_factor", "swiglu_limit",
                 "attention_bias", "mlp_bias"):
        if c.get(name) and not (name == "dit_config" and dit_config.present):
            gaps.append(f"custom_submodule:{name}")
    if c.get("hidden_act", "silu") not in {"silu", "swiglu"}:
        gaps.append(f"ffn_activation:{c['hidden_act']}:silu_proxy")
    rope_params = _config_section(c.get("rope_parameters", JsonNull.NULL))
    partial_rotary = c.get("partial_rotary_factor")
    if partial_rotary is None:
        partial_rotary = rope_params.get("partial_rotary_factor")
    if wire_number(partial_rotary if partial_rotary is not None else 1.0, "catalog_numeric_value_invalid") != 1:
        gaps.append("partial_rotary_dimensions:full_width_proxy")
    if c.get("qkv_bias"):
        gaps.append("custom_submodule:qkv_bias")
    return plans, gaps


def shared_owners(c: Mapping[str, JsonValue], plans: list[LayerPlan], gaps: list[str]) -> list[LayerPlan]:
    """Resolve layer ownership for every adapter, independently of family."""
    sources = c.get("kv_source_layer_ids", c.get("kv_consumer_to_owner"))
    owners = {wire_integer(value, "invalid_kv_owner_layer")
              for value in wire_array(c.get("kv_owner_layers") or [], "invalid_kv_owner_layers")}
    if sources is None and not owners:
        return plans
    positions = wire_array(sources, "invalid_kv_owner_schedule") if sources is not None and not isinstance(sources, dict) else ()
    if sources is not None and not isinstance(sources, dict) and len(positions) != len(plans):
        raise ModelingError("model_kv_owner_schedule_length_mismatch")
    previous = None
    result: list[LayerPlan] = []
    for plan in plans:
        index = plan.index
        if index in owners:
            previous = index
        if sources is None:
            owner = index if plan.attention in {"gdn", "kda"} else previous
        elif isinstance(sources, dict):
            owner = wire_integer(sources.get(str(index), index), "invalid_kv_owner_layer")
        else:
            value = positions[index]
            owner = None if is_wire_null(value) else wire_integer(value, "invalid_kv_owner_layer")
        if plan.attention not in {"gqa", "projection_only"} or plan.cache_kind != "dense":
            if owner is not None and wire_integer(owner, "invalid_kv_owner_layer") != index:
                gaps.append(f"kv_sharing_for_unsupported_core:layer{index}")
            result.append(plan)
            continue
        if owner is None or wire_integer(owner, "invalid_kv_owner_layer") < 0 or wire_integer(owner, "invalid_kv_owner_layer") > index:
            raise ModelingError(f"model_kv_owner_invalid:{index}:{owner}")
        owner = wire_integer(owner, "invalid_kv_owner_layer")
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


def _dit_config(c: Mapping[str, JsonValue]) -> Slot[Mapping[str, JsonValue]]:
    config = c.get("dit_config")
    if not (
        isinstance(config, dict)
        and {"double_stream_layers", "single_stream_layers"} <= c.keys()
        and {"rope_axes", "patch_size", "latent_channels"} <= config.keys()
    ):
        return EMPTY_SLOT
    dual = _positive(c, "double_stream_layers")
    single = _positive(c, "single_stream_layers")
    if dual + single != _positive(c, "num_hidden_layers"):
        raise ModelingError("dit_stream_block_count_mismatch")
    rope_axes = tuple(wire_integer(axis, "invalid_rope_axis")
                      for axis in wire_array(config["rope_axes"], "invalid_rope_axes"))
    if len(rope_axes) != 3 or any(axis < 2 or axis % 2 for axis in rope_axes):
        raise ModelingError("dit_rope_requires_three_even_axes")
    if sum(rope_axes) != _positive(c, "head_dim"):
        raise ModelingError("dit_rope_axes_must_sum_to_head_dim")
    return Slot.of({**config, "double_stream_layers": dual, "single_stream_layers": single})


def _composable_typed_metadata(
    c: Mapping[str, JsonValue],
    gaps: Sequence[str],
    unknown: Sequence[str],
    dit_config: Slot[Mapping[str, JsonValue]],
) -> tuple[str, int, ModelCoverageReport, ModelLoweringHints]:
    rope: JsonObject = declared_rope(c)
    context: JsonObject = declared_context(c)
    degraded = tuple(
        gap for gap in gaps
        if "proxy" in gap or "unmodeled" in gap or "unresolved" in gap
        or "_core" in gap or gap.startswith("core_")
    )
    source_model_type = str(c["model_type"]) if "model_type" in c else ""
    max_pos = (
        wire_integer(context["max_position_embeddings"], "invalid_max_position_embeddings")
        if "max_position_embeddings" in context else 0
    )
    typed_coverage = ModelCoverageReport(
        status="partial" if gaps else "complete",
        unmodeled_features=tuple(gaps),
        degraded_submodules=degraded,
        unrecognized_config_fields=tuple(sorted(str(field) for field in unknown)),
    )
    declared_quant: JsonValue = {}
    if "quantization_config" in c:
        declared_quant = c["quantization_config"]
    hint_fields: JsonObject = {
        "declared_quantization": declared_quant,
        **({"dit_config": dict(dit_config.value)} if dit_config.present else {}),
        **({"routed_scaling_factor": c["routed_scaling_factor"]}
           if isinstance(c.get("routed_scaling_factor"), (int, float))
           and not isinstance(c.get("routed_scaling_factor"), bool) else {}),
        **({"ngram_embedding": _config_section(c["ngram_embedding"])}
           if isinstance(c.get("ngram_embedding"), Mapping) else {}),
        **({"rope_parameters": rope} if rope else {}),
    }
    typed_hints = hydrate_model_lowering_hints_bridge(tuple(sorted(hint_fields.items())))
    return source_model_type, max_pos, typed_coverage, typed_hints


def _composable_plans(
    c: Mapping[str, JsonValue], family: str, dit_config: Slot[Mapping[str, JsonValue]], *,
    open_modeling: bool,
) -> tuple[list[LayerPlan], list[str], Slot[AuxiliarySpec]]:
    if family == "standard_deepseek":
        from .deepseek import (
            _aux_standard_deepseek,
            _standard_deepseek_gaps,
            _standard_deepseek_plans,
        )
        aux = _aux_standard_deepseek(c)
        return _standard_deepseek_plans(c), list(_standard_deepseek_gaps(c)), (aux)
    if family == "standard_glm":
        from .glm import _aux_standard_glm, _standard_glm_gaps, _standard_glm_plans
        if c.get("kv_lora_rank"):
            from .deepseek import _standard_deepseek_plans
            plans = _standard_deepseek_plans(c)
        else:
            plans = _standard_glm_plans(c)
        return plans, list(_standard_glm_gaps(c)), _aux_standard_glm(c)
    if family == "standard_minimax_m2":
        from .config import _bool
        from .qwen import _standard_qwen_plans

        head_dim = _positive(c, "head_dim")
        rotary_dim = _positive(c, "rotary_dim")
        if rotary_dim > head_dim or rotary_dim % 2:
            raise ModelingError(f"model_config_minimax_rotary_dim_invalid:{rotary_dim}/{head_dim}")
        if "qk_norm_type" in c and c["qk_norm_type"] != "per_layer":
            raise ModelingError(f"model_config_minimax_qk_norm_type_unsupported:{c['qk_norm_type']}")
        use_routing_bias = _bool(c, "use_routing_bias", False)
        standard: Mapping[str, JsonValue] = {
            **c, "num_experts": c["num_local_experts"],
            "moe_intermediate_size": c["intermediate_size"],
            "partial_rotary_factor": rotary_dim / head_dim,
            "use_qk_norm": _bool(c, "use_qk_norm", True),
        }
        plans = [
            replace(plan, router_mode=str(c["scoring_func"]), router_noaux_tc=use_routing_bias,
                    router_norm_topk=True, router_dtype="fp32")
            for plan in _standard_qwen_plans(standard)
        ]
        return plans, [], EMPTY_SLOT
    if family == "standard_qwen":
        from .config import _standard_gqa_schema_defaults
        from .qwen import _aux_standard_qwen, _standard_qwen_gaps, _standard_qwen_plans

        standard = _standard_gqa_schema_defaults(c)
        return _standard_qwen_plans(standard), list(_standard_qwen_gaps(standard)), Slot.of(_aux_standard_qwen(standard))
    if family == "standard_kimi":
        from .kimi import _aux_standard_kimi, _standard_kimi_gaps, _standard_kimi_plans
        return _standard_kimi_plans(c), list(_standard_kimi_gaps(c)), Slot.of(_aux_standard_kimi(c))
    if family == "standard_longcat":
        plans, gaps = _longcat_plans(c)
        return plans, gaps, EMPTY_SLOT
    if family == "bailing_v3" and not (c.get("layer_attention_schedule") or c.get("layer_types")):
        raise ModelingError("model_bailing_attention_schedule_required")
    if family not in {"standard_llama", "diffusion_dit", "bailing_v3", "hunyuan_dense_v1"}:
        raise ModelingError(f"model_catalog_profile_unsupported:{family}")
    plans, gaps = generic_plans(c, dit_config=dit_config)
    if family == "diffusion_dit" and not dit_config.present and not c.get("dit_config"):
        gaps.append("model_dit_structure_required")
    if family == "bailing_v3":
        if {plan.attention for plan in plans} != {"kda", "mla"}:
            gaps.append("model_bailing_attention_schedule_incomplete")
        if not open_modeling:
            gaps.append("model_shipping_architecture_unmerged:bailing_v3")
    return plans, gaps, EMPTY_SLOT


def _composable_mtp(config: Mapping[str, JsonValue], plans: list[LayerPlan], family: str) -> Slot[AuxiliarySpec]:
    """Declare NextN MLA/GQA geometry for native dense and routed draft blocks."""
    native_mtp = family in {"standard_longcat", "bailing_v3"}
    field = "num_mtp_layers" if native_mtp else "num_nextn_predict_layers"
    raw_count = wire_integer(config.get(field) or 0, "catalog_numeric_value_invalid")
    decl_key = field if raw_count > 0 else next(
        (k for k in _GENERIC_MTP_COUNT_KEYS if wire_integer(config.get(k) or 0, "catalog_numeric_value_invalid") > 0), field,
    )
    count = raw_count if raw_count > 0 else _generic_declared_nextn(config)
    dense = family == "standard_longcat"
    if count <= 0:
        return EMPTY_SLOT
    donor = next((plan for plan in plans if plan.attention == "mla"), None)
    if donor is not None:
        routed = next((plan for plan in plans if plan.ffn == "moe"), donor)
        kv_width = donor.kv_lora_rank + donor.qk_rope_head_dim
        return Slot.of(AuxiliarySpec(mtp=Slot.of(DraftSpec(
            kind="mtp", layers=count, hidden_size=_positive(config, "hidden_size"),
            intermediate_size=_positive(config, "intermediate_size"),
            num_heads=donor.num_heads, num_kv_heads=donor.num_kv_heads, head_dim=donor.head_dim,
            q_width=donor.num_heads * donor.head_dim, kv_width=kv_width,
            attention_kind="mla", kv_cache_elements=kv_width,
            q_lora_rank=donor.q_lora_rank, kv_lora_rank=donor.kv_lora_rank,
            qk_nope_head_dim=donor.qk_nope_head_dim, qk_rope_head_dim=donor.qk_rope_head_dim,
            v_head_dim=donor.v_head_dim, num_experts=0 if dense else routed.num_experts,
            top_k=0 if dense else routed.top_k,
            expert_intermediate_size=0 if dense else routed.moe_intermediate_size,
            num_shared_experts=0 if dense else routed.num_shared_experts,
            vocab_size=_positive(config, "vocab_size"), embedding_owned=True, embedding_count=1,
            target_shared_lm_head=True,
            source=merge_source({"declaration": decl_key, "feature_projection": "replicated"}),
        ))))
    gqa_plans = [p for p in plans if p.attention == "gqa"]
    full_gqa = [p for p in gqa_plans if p.window <= 0]
    gqa_donor = (
        next((p for p in reversed(full_gqa) if p.ffn == "moe"), None)
        or (full_gqa[-1] if full_gqa else None)
        or next((p for p in reversed(gqa_plans) if p.ffn == "moe"), None)
        or (gqa_plans[-1] if gqa_plans else None)
    )
    if gqa_donor is None:
        return EMPTY_SLOT
    kv_elems = (
        int(gqa_donor.kv_cache_elements)
        if int(gqa_donor.kv_cache_elements) > 0
        else 2 * int(gqa_donor.num_kv_heads) * int(gqa_donor.head_dim)
    )
    inter = _positive(config, "intermediate_size", config.get("moe_intermediate_size", JsonNull.NULL))
    return Slot.of(AuxiliarySpec(mtp=Slot.of(DraftSpec(
        kind="mtp", layers=count, hidden_size=_positive(config, "hidden_size"),
        intermediate_size=gqa_donor.moe_intermediate_size or gqa_donor.intermediate_size or inter,
        num_heads=gqa_donor.num_heads, num_kv_heads=gqa_donor.num_kv_heads, head_dim=gqa_donor.head_dim,
        q_width=(2 if gqa_donor.q_output_gate else 1) * gqa_donor.num_heads * gqa_donor.head_dim,
        kv_width=gqa_donor.num_kv_heads * gqa_donor.head_dim,
        attention_kind="gqa", kv_cache_elements=kv_elems, weight_category="mtp",
        qk_norm=gqa_donor.qk_norm, q_output_gate=gqa_donor.q_output_gate,
        num_experts=gqa_donor.num_experts, top_k=gqa_donor.top_k,
        expert_intermediate_size=gqa_donor.moe_intermediate_size,
        num_shared_experts=gqa_donor.num_shared_experts,
        vocab_size=_positive(config, "vocab_size"), target_shared_embedding=True,
        target_shared_lm_head=True, base_logits=True, pp_capability=(1, 2, 4, 8, 16),
        target_layer_ids=(int(gqa_donor.index),),
        source=merge_source({"declaration": decl_key, "kind": "generic_gqa_nextn_mtp"}),
    ))))


def _resolve_composable_quant(config: Mapping[str, JsonValue]) -> tuple[QuantSpec, list[str]]:
    resolver: Callable[[Mapping[str, JsonValue]], tuple[QuantSpec, list[str]]] = resolve_quant
    quant, gaps = resolver(config)
    native: QuantSpec = resolve_native_formats(quant, config)
    return native, gaps


def build_composable(
    key: str, config: Mapping[str, JsonValue], family: str = "", *,
    language_model_only: bool = False, open_modeling: bool = False,
) -> ModelSpec:
    from .config import (
        _language_model_only,
        _profile,
        _with_language_model_scope,
        flatten_config,
    )

    merged, _, _ = flatten_config(config)
    profile = _profile(config, merged)
    if family and family != profile:
        raise ModelingError(f"model_catalog_profile_mismatch:{family}:{profile}")
    family = profile
    normalize: Callable[[Mapping[str, JsonValue]], JsonObject] = normalize_config
    c = normalize(config)
    dit_config = _dit_config(c) if family == "diffusion_dit" else EMPTY_SLOT
    plans, gaps, aux = _composable_plans(c, family, dit_config, open_modeling=open_modeling)
    plans = shared_owners(c, plans, gaps)
    model_facts: JsonObject = {}
    if family == "standard_minimax_m2":
        from .minimax_draft import minimax_checkpoint_mtp

        model_facts = {
            "qk_norm_scope": "full_hidden",
            "checkpoint_mtp": minimax_checkpoint_mtp(c),
        }
        nextn_layers = 0
    else:
        nextn_layers = _generic_declared_nextn(c)
    if not aux.present and nextn_layers:
        aux = _composable_mtp(c, plans, family)
        if aux.present:
            declaration = dict(aux.value.mtp.value.source)["declaration"]
            gaps = [gap for gap in gaps if gap != f"optional_draft_structure_unresolved:{declaration}"]
    quant, quant_gaps = _resolve_composable_quant(c)
    if family == "standard_deepseek" and any(p.owns_index_k for p in plans) and not quant.index_dtype:
        raise ModelingError("model_index_dtype_required")
    gaps.extend(quant_gaps)
    if c.get("hidden_act", "silu") not in {"silu", "swiglu", "situ"}:
        gaps.append(f"ffn_activation:{c['hidden_act']}:silu_proxy")
    consumed_extra: set[str] = set()
    if family == "standard_minimax_m2":
        consumed_extra.update((*_CHECKPOINT_MTP_FIELDS, "qk_norm_type", "rotary_dim", "use_routing_bias"))
    if family in {"standard_deepseek", "standard_glm"} or any(p.indexer for p in plans):
        consumed_extra.update(_DSA_FIELDS)
    if family == "standard_longcat":
        consumed_extra.update(("zero_expert_num", "ngram_embedding", "dual_sublayers_per_block", "routed_scaling_factor"))
    if any(p.attention == "mamba" for p in plans):
        consumed_extra.update(("mamba_num_heads", "mamba_d_state", "mamba_d_conv", "mamba_head_dim"))
    if config.get("model_type") == "qwen2_5_vl":
        consumed_extra.update(("image_token_id", "video_token_id", "vision_start_token_id",
                               "vision_end_token_id", "vision_token_id"))
    find_unrecognized: _UnrecognizedFields = unrecognized_fields
    unknown = find_unrecognized(config, consumed=consumed_extra)
    gaps.extend("unrecognized_config_field:" + field for field in unknown)
    from .vision import kimi_patch_merger, qwen2_5_vision

    text = _config_section(config.get("text_config", JsonNull.NULL)) or c
    vision = _config_section(config.get("vision_config", JsonNull.NULL))
    if config.get("model_type") == "qwen2_5_vl":
        vision_spec = Slot.of(qwen2_5_vision(config, c))
        if vision.get("window_size"):
            gaps.append("vision_window_attention:full_attention_proxy")
    else:
        vision_spec = kimi_patch_merger(config, text)
    if not vision_spec.present and (vision or config.get("vision_tower")):
        gaps.append("vision_encoder_and_projector:language_backbone_only")
    gaps = sorted(set(gaps))
    h = _positive(c, "hidden_size")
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
    source_model_type, max_pos, typed_coverage, typed_hints = _composable_typed_metadata(
        c, gaps, unknown, dit_config,
    )
    model = ModelSpec(
        name=key, layers=len(plans), body_layers=len(plans), hidden_size=h,
        num_heads=first.num_heads, num_kv_heads=first.num_kv_heads, head_dim=first.head_dim,
        intermediate_size=_positive(c, "intermediate_size", c.get("moe_intermediate_size", JsonNull.NULL)),
        vocab_size=_positive(c, "vocab_size"), attention=first.attention,
        ffn="moe" if any(p.ffn == "moe" for p in plans) else "dense",
        activation_dtype=quant.native_format, compute_dtype=quant.native_format,
        weight_dtype=quant.weight_format, kv_dtype=quant.kv_dtype, quant=Slot.of(quant),
        quantization=quant.name, norm_eps=wire_number(c.get("rms_norm_eps", 1e-6), "invalid_rms_norm_eps"),
        num_experts=max(p.num_experts for p in plans), top_k=max(p.top_k for p in plans),
        moe_intermediate_size=max(p.moe_intermediate_size for p in plans),
        num_shared_experts=max(p.num_shared_experts for p in plans),
        zero_expert_num=max((int(p.zero_expert_num or 0) for p in plans), default=0),
        tie_word_embeddings=bool(c.get("tie_word_embeddings", False)),
        expert_routing_source="uniform", layer_plans=tuple(plans), mla=Slot.of(mla) if mla is not None else EMPTY_SLOT,
        auxiliary=aux, vision=vision_spec,
        source_model_type=source_model_type,
        max_position_embeddings=max_pos,
        coverage=typed_coverage,
        lowering_hints=typed_hints,
        state_bytes_per_request=sum(p.state_bytes_total for p in plans),
    )
    from .model_facts import _model_weight_totals, with_catalog_facts
    from .weights import cache_row_bytes_by_layer
    model = _with_language_model_scope(model, _language_model_only(config, language_model_only))
    params, weights, draft_params, draft_weights = _model_weight_totals(model)
    model = with_catalog_facts(model, (
        ("profile", family), ("model_type", c.get("model_type", "")),
        ("num_nextn_predict_layers", nextn_layers),
        *model_facts.items(),
        ("parameter_count_body", params), ("resident_weight_bytes_body", weights),
        ("parameter_count_optional_draft", draft_params), ("optional_draft_weight_bytes", draft_weights),
        ("cache_row_bytes_by_layer", [[layer, size] for layer, size in cache_row_bytes_by_layer(model)]),
        ("model_coverage", model.coverage.status),
        ("attention_types", {kind: sum(p.attention == kind for p in plans)
                             for kind in sorted({p.attention for p in plans})}),
        ("ffn_types", {kind: sum(p.ffn == kind for p in plans)
                       for kind in sorted({p.ffn for p in plans})}),
        ("routed_expert_hidden_size", (
            JsonNull.NULL if is_wire_null(c.get("routed_expert_hidden_size", JsonNull.NULL))
            else wire_integer(c["routed_expert_hidden_size"], "invalid_routed_expert_hidden_size")
        )),
    ))
    return model
