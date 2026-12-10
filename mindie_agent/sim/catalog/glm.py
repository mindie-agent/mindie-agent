# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""GLM 5.x MLA/DSA and standard GLM-4/GLM-4.5 adapters.

[Role]
  Normalize dense/MoE schedule, full/shared indexer types and MTP separation.
  Both GLM 5 releases share the existing adapter: the 78-layer MLA/DSA body
  and the 45-layer Flash hybrid whose native ``layer_types`` interleaves 34
  KDA linear-attention layers with 11 MLA/DSA layers.  Standard GLM-4 uses
  the modern GQA or legacy ChatGLM aliases; GLM-4.5/Air are GQA+MoE, not MLA.

[Invariants]
  * Body and MTP remain distinct scopes.
  * Full/shared index ownership keeps its derived-source status explicit.
  * qk and v dimensions remain independent of raw head_dim.
  * A hybrid schedule is read from the native ``layer_types`` array, one
    entry per body layer; a missing/short/long schedule is refused rather
    than padded with a neighbouring layer kind.
  * KDA layers own no token KV: their per-request cost is the recurrent state
    plus the bounded convolution ring, exactly like the Kimi/Bailing KDA
    plans.  Only MLA/DSA layers own ``kv_lora_rank + qk_rope`` cache rows.
  * Standard GLM-4/4.5 plans are GQA with ``2*num_kv_heads*head_dim`` cache
    rows. Modern GLM MoE declares partial RoPE, packed QKV bias and grouped
    sigmoid routing independently of the cache geometry.

[Timeouts & Locks]
  Pure mapping reads.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from mindie_agent.sim.catalog.config import _bool, _float, _int
from mindie_agent.sim.catalog.draft_spec import parse_draft_max_position_embeddings
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    wire_array,
    wire_integer,
    wire_number,
    wire_required_integer,
)
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, merge_source

DEFAULT_QK_HEAD_DIM = 256
GQA_WITH_QKV_BIAS = "gqa_with_qkv_bias"
GLM_MOE_ROTARY_FRACTION = 0.5
MTP_PP_CAPABILITY = (1, 2, 4, 8, 16)
GLM_KDA_GATE_LOWER_BOUND = -5.0
FP32_STATE_BYTES = 4
GLM_MTP_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/glm5next/model.py",
    source_sha256="0af1c43f5827441974c9f7691acd1868c924250bbb041fb390987732731b46cd",
).to_dict()


class _IndexPoolFields(TypedDict):
    index_kpool: int
    index_kpool_compress: bool
    index_kpool_always_select_tail: bool


class _RouterFields(TypedDict, total=False):
    router_dtype: str
    router_output_dtype: str
    router_precast_weight_copy: bool


class _HybridFfnFields(_RouterFields):
    intermediate_size: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    num_shared_experts: int
    router_input_size: int
    router_mode: str
    router_norm_topk: bool
    router_groups: int
    router_group_topk: int
    routed_scaling_factor: float
    swiglu_limit: float
    hyper_connections: bool
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_final_collapse: str
    native_layer_id: int
    scope: str
    ffn: str
    shared_intermediate_size: int
    router_noaux_tc: bool


def _index_pool(c: Mapping[str, JsonValue]) -> _IndexPoolFields:
    size = wire_integer(c.get("index_kpool") or 1, "invalid_index_kpool")
    compress = bool(c.get("index_kpool_compress", False))
    tail = bool(c.get("index_kpool_always_select_tail", False))
    topk = _int(c, "index_topk")
    if size < 1 or (size > 1 and (not compress or topk <= 0 or topk % size)):
        raise ModelingError("model_config_index_pool_requires_compression_and_integral_topk_pools")
    return {"index_kpool": size, "index_kpool_compress": compress,
            "index_kpool_always_select_tail": tail}


#: The checkpoint may declare an FP32 gate matrix.  ``vllm-ascend``'s
#: ``AscendGateLinear`` Tier 4 keeps the weights BF16 and accumulates the
#: router GEMM in FP32 (`torch.mm(x, w.t(), out_dtype=torch.float32)`), so the
#: declaration costs zero input casts and no FP32 weight copy.
_FP32_ROUTER_DECLARATIONS = frozenset({"float32", "fp32"})


def _router_tier4(c: Mapping[str, JsonValue]) -> _RouterFields:
    """Declared router operands for the checkpoint's declared gate precision."""
    if str(c.get("moe_router_dtype", "")).strip().lower() in _FP32_ROUTER_DECLARATIONS:
        return {"router_dtype": "", "router_output_dtype": "fp32",
                "router_precast_weight_copy": False}
    return {}


def _glm_plans(c: Mapping[str, JsonValue]) -> list[LayerPlan]:
    if c.get("layer_types") or c.get("linear_attn_config"):
        return _glm_hybrid_plans(c)
    layers = wire_required_integer(c, "num_hidden_layers")
    h = wire_required_integer(c, "hidden_size")
    heads = wire_required_integer(c, "num_attention_heads")
    q_rank = wire_required_integer(c, "q_lora_rank")
    kv_rank = wire_required_integer(c, "kv_lora_rank")
    qk_head = wire_integer(c.get("qk_head_dim", 0) or 0, "invalid_qk_head_dim")
    qk_nope = wire_integer(c.get("qk_nope_head_dim", 0) or 0, "invalid_qk_nope_head_dim")
    rope = wire_integer(c.get("qk_rope_head_dim", 0) or 0, "invalid_qk_rope_head_dim")
    v_dim = wire_integer(c.get("v_head_dim", 0) or 0, "invalid_v_head_dim")
    mla_use_nope = bool(c.get("mla_use_nope", False))
    if rope == 0 and not mla_use_nope:
        raise ModelingError("model_config_glm_mla_rope_missing_without_nope")
    if qk_head <= 0 or qk_nope <= 0 or rope < 0 or v_dim <= 0:
        raise ModelingError("model_config_glm_mla_dims_missing")
    if qk_nope + rope != qk_head:
        raise ModelingError(f"model_config_glm_qk_split_mismatch:{qk_nope}+{rope}!={qk_head}")
    mlp_types = [str(v) for v in (wire_array(c.get("mlp_layer_types") or [], "invalid_mlp_layer_types"))]
    index_types = [str(v) for v in (wire_array(c.get("indexer_types") or [], "invalid_indexer_types"))]
    first_dense = _int(c, "first_k_dense_replace")
    dense_i = _int(c, "intermediate_size")
    experts = _int(c, "n_routed_experts")
    top_k = _int(c, "num_experts_per_tok")
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "n_shared_experts")
    full_layers = (
        [index for index, kind in enumerate(index_types) if kind == "full"]
        if index_types else list(range(layers))
    )
    if len(index_types) > layers:
        index_types = index_types[:layers]
    plans: list[LayerPlan] = []
    for index in range(layers):
        if mlp_types:
            ffn = "dense" if (index < len(mlp_types) and mlp_types[index] == "dense") else "moe"
        else:
            ffn = "dense" if index < first_dense else "moe"
        indexer_type = (
            index_types[index]
            if index < len(index_types)
            else ("full" if not index_types else "shared")
        )
        indexer = indexer_type == "full"
        owner = max((v for v in full_layers if v <= index), default=-1)
        plans.append(LayerPlan(
            index=index, attention="mla", architecture="mla_dsa", ffn=ffn,
            indexer=indexer,
            indexer_type=indexer_type if indexer_type in {"full", "shared"} else "shared",
            num_heads=heads, num_kv_heads=wire_integer(c.get("num_key_value_heads", heads) or heads, "invalid_num_key_value_heads"),
            head_dim=qk_head, q_lora_rank=q_rank, kv_lora_rank=kv_rank,
            qk_nope_head_dim=qk_nope, qk_rope_head_dim=rope, v_head_dim=v_dim,
            mla_variant="latent_mla", mla_use_nope=mla_use_nope,
            kv_cache_elements=kv_rank + rope,
            intermediate_size=dense_i if ffn == "dense" else 0,
            num_experts=experts if ffn == "moe" else 0,
            top_k=top_k if ffn == "moe" else 0,
            moe_intermediate_size=moe_i if ffn == "moe" else 0,
            num_shared_experts=shared if ffn == "moe" else 0,
            router_input_size=h, router_mode="sigmoid",
            router_norm_topk=bool(c.get("norm_topk_prob", False)),
            router_groups=_int(c, "n_group"),
            router_group_topk=_int(c, "topk_group"),
            router_noaux_tc=bool(ffn == "moe" and str(c.get("topk_method", "")) == "noaux_tc"),
            routed_scaling_factor=wire_number(c.get("routed_scaling_factor") or 1.0, "invalid_routed_scaling_factor"),
            swiglu_limit=wire_number(c.get("swiglu_limit") or 0.0, "invalid_swiglu_limit"),
            shared_intermediate_size=shared * moe_i if ffn == "moe" else 0,
            index_source_layer_id=owner,
            index_k_owner_layer_id=index if indexer else owner,
            owns_index_k=indexer,
            owns_topk=indexer,
            topk_owner_layer_id=owner if not indexer else index,
            index_source_status=(
                "exact_native_full_schedule" if indexer
                else "derived_conservative_nearest_full"
            ),
            kv_owner_layer_id=index,
            native_layer_id=index, scope="body",
            **_index_pool(c),
            **_router_tier4(c),
        ))
    return plans


def _glm_kda_plan(
    index: int, kda_heads: int, kda_dim: int, conv_k: int, conv_width: int,
    ffn_fields: _HybridFfnFields,
) -> LayerPlan:
    return LayerPlan(
        index=index, attention="kda", architecture="kda",
        linear_heads=kda_heads, linear_head_dim=kda_dim,
        linear_key_heads=kda_heads, linear_key_head_dim=kda_dim,
        linear_value_heads=kda_heads, packed_input_projection=True,
        gate_rank=kda_dim, projection_dtype="bf16",
        conv_kernel=conv_k, conv_width=conv_width,
        recurrent_state_elements=kda_heads * kda_dim * kda_dim,
        recurrent_state_dtype="fp32",
        conv_state_elements=conv_width * (conv_k - 1),
        conv_state_dtype="bf16",
        kda_gate_lower_bound=Slot.of(GLM_KDA_GATE_LOWER_BOUND),
        kda_batch_chunk_norm=True,
        kda_beta_in_kernel=True,
        kda_output_writeback=True,
        state_bytes=float(
            kda_heads * kda_dim * kda_dim * FP32_STATE_BYTES
            + conv_width * (conv_k - 1) * 2
        ),
        kv_owner_layer_id=index, **ffn_fields,
    )


def _glm_hybrid_plans(c: Mapping[str, JsonValue]) -> list[LayerPlan]:
    """Plans for the Flash release: native ``layer_types`` + KDA config.

    The schedule is the checkpoint's own zero-based array (45 entries:
    ``linear_attention`` / ``deepseek_sparse_attention``).  Every KDA entry is
    an O(1)-in-sequence recurrent layer; every DSA entry is the GLM latent-MLA
    layer with a full indexer that owns its token-level index plane.
    """
    layers = wire_required_integer(c, "num_hidden_layers")
    h = wire_required_integer(c, "hidden_size")
    heads = wire_required_integer(c, "num_attention_heads")
    kv_heads = wire_integer(c.get("num_key_value_heads", heads) or heads, "invalid_num_key_value_heads")
    q_rank = wire_required_integer(c, "q_lora_rank")
    kv_rank = wire_required_integer(c, "kv_lora_rank")
    qk_head = wire_integer(c.get("qk_head_dim", 0) or 0, "invalid_qk_head_dim")
    qk_nope = wire_integer(c.get("qk_nope_head_dim", 0) or 0, "invalid_qk_nope_head_dim")
    rope = wire_integer(c.get("qk_rope_head_dim", 0) or 0, "invalid_qk_rope_head_dim")
    v_dim = wire_integer(c.get("v_head_dim", 0) or 0, "invalid_v_head_dim")
    mla_use_nope = bool(c.get("mla_use_nope", False))
    if rope == 0 and not mla_use_nope:
        raise ModelingError("model_config_glm_mla_rope_missing_without_nope")
    if qk_head <= 0 or qk_nope <= 0 or rope < 0 or v_dim <= 0:
        raise ModelingError("model_config_glm_mla_dims_missing")
    if qk_nope + rope != qk_head:
        raise ModelingError(
            f"model_config_glm_qk_split_mismatch:{qk_nope}+{rope}!={qk_head}"
        )
    layer_types = [str(v) for v in (wire_array(c.get("layer_types") or [], "invalid_layer_types"))]
    if len(layer_types) != layers:
        raise ModelingError(
            f"model_config_glm_layer_schedule_mismatch:{len(layer_types)}!={layers}"
        )
    raw_mlp = c.get("mlp_layer_types", JsonNull.NULL)
    first_dense = _int(c, "first_k_dense_replace")
    if not 0 <= first_dense <= layers:
        raise ModelingError("model_config_glm_dense_prefix_invalid")
    if is_wire_null(raw_mlp):
        mlp_types = ("dense",) * first_dense + ("sparse",) * (layers - first_dense)
    else:
        mlp_types = tuple(str(v) for v in wire_array(raw_mlp, "invalid_mlp_layer_types"))
        if len(mlp_types) != layers or any(k not in {"dense", "sparse", "moe"} for k in mlp_types):
            raise ModelingError("model_config_glm_mlp_schedule_invalid")
        if "first_k_dense_replace" in c and any(
            (kind == "dense") != (index < first_dense) for index, kind in enumerate(mlp_types)
        ):
            raise ModelingError("model_config_glm_dense_prefix_invalid")
    index_types = c.get("indexer_types", JsonNull.NULL)
    if not is_wire_null(index_types):
        index_schedule = wire_array(index_types, "invalid_indexer_types")
        if len(index_schedule) != layers or any(
            value != "full" and (value != "none" or kind not in {"linear_attention", "kda"})
            for kind, value in zip(layer_types, index_schedule, strict=True)
        ):
            raise ModelingError("model_config_glm_indexer_schedule_invalid")
    dense_i = _int(c, "intermediate_size")
    experts = _int(c, "n_routed_experts")
    top_k = _int(c, "num_experts_per_tok")
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "n_shared_experts")
    linear = c.get("linear_attn_config")
    if not isinstance(linear, Mapping):
        raise ModelingError("model_config_glm_linear_attn_missing")
    kda_heads = wire_integer(linear.get("num_heads", 0) or 0, "invalid_num_heads")
    kda_dim = wire_integer(linear.get("head_dim", 0) or 0, "invalid_head_dim")
    conv_k = wire_integer(linear.get("short_conv_kernel_size", 4) or 4, "invalid_short_conv_kernel_size")
    if kda_heads <= 0 or kda_dim <= 0:
        raise ModelingError("model_config_glm_kda_heads_missing")
    conv_width = 3 * kda_heads * kda_dim
    hyper = bool(c.get("mhc"))
    hc_mult = _int(c, "hc_mult") if hyper else 0
    hc_iters = _int(c, "hc_sinkhorn_iters") if hyper else 0
    common: _HybridFfnFields = {
        "intermediate_size": dense_i,
        "num_experts": experts,
        "top_k": top_k,
        "moe_intermediate_size": moe_i,
        "num_shared_experts": shared,
        "router_input_size": h,
        "router_mode": "sigmoid",
        "router_norm_topk": bool(c.get("norm_topk_prob", False)),
        "router_groups": _int(c, "n_group"),
        "router_group_topk": _int(c, "topk_group"),
        "routed_scaling_factor": wire_number(c.get("routed_scaling_factor") or 1.0, "invalid_routed_scaling_factor"),
        "swiglu_limit": wire_number(c.get("swiglu_limit") or 0.0, "invalid_swiglu_limit"),
        "hyper_connections": hyper,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": hc_iters,
        "hc_final_collapse": "mean" if hyper else "learned",
        "native_layer_id": 0,
        "ffn": "dense", "shared_intermediate_size": 0, "router_noaux_tc": False,
        "scope": "body",
        **_router_tier4(c),
    }
    plans: list[LayerPlan] = []
    for index, kind in enumerate(layer_types):
        ffn = "dense" if mlp_types[index] == "dense" else "moe"
        ffn_fields: _HybridFfnFields = {
            **common,
            "ffn": ffn,
            "intermediate_size": dense_i if ffn == "dense" else 0,
            "num_experts": experts if ffn == "moe" else 0,
            "top_k": top_k if ffn == "moe" else 0,
            "moe_intermediate_size": moe_i if ffn == "moe" else 0,
            "num_shared_experts": shared if ffn == "moe" else 0,
            "shared_intermediate_size": shared * moe_i if ffn == "moe" else 0,
            "router_noaux_tc": bool(ffn == "moe" and str(c.get("topk_method", "")) == "noaux_tc"),
            "native_layer_id": index,
        }
        if kind in {"linear_attention", "kda"}:
            plans.append(_glm_kda_plan(index, kda_heads, kda_dim, conv_k, conv_width, ffn_fields))
        elif kind in {"full_attention", "mla"} or kind.endswith("_sparse_attention"):
            plans.append(LayerPlan(
                index=index,
                attention="mla",
                architecture="mla_dsa",
                indexer=True,
                indexer_type="full",
                num_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=qk_head,
                q_lora_rank=q_rank,
                kv_lora_rank=kv_rank,
                qk_nope_head_dim=qk_nope,
                qk_rope_head_dim=rope,
                v_head_dim=v_dim,
                mla_variant="latent_mla",
                mla_use_nope=mla_use_nope or rope == 0,
                mla_output_gate=False,
                packed_input_projection=True,
                kv_cache_elements=kv_rank + rope,
                kv_owner_layer_id=index,
                index_k_owner_layer_id=index,
                owns_index_k=True,
                topk_owner_layer_id=index,
                owns_topk=True,
                index_source_layer_id=index,
                index_source_status="exact_native_full_schedule",
                index_share_for_mtp_iteration=bool(
                    c.get("index_share_for_mtp_iteration", True)),
                **_index_pool(c),
                **ffn_fields,
            ))
        else:
            raise ModelingError(
                f"model_config_glm_layer_kind_unsupported:{index}:{kind}"
            )
    return plans


def _aux_glm(c: Mapping[str, JsonValue]) -> AuxiliarySpec:
    nextn = _int(c, "num_nextn_predict_layers")
    if nextn <= 0:
        return AuxiliarySpec()
    h = wire_integer(c["hidden_size"], "invalid_hidden_size")
    experts = _int(c, "n_routed_experts")
    top_k = _int(c, "num_experts_per_tok")
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "n_shared_experts")
    kv_rank = wire_integer(c["kv_lora_rank"], "invalid_kv_lora_rank")
    rope_dim = wire_integer(c["qk_rope_head_dim"], "invalid_qk_rope_head_dim")
    hyper = bool(c.get("mhc"))
    normalized_mtp_input = bool(c.get("layer_types") or c.get("linear_attn_config"))
    mtp = DraftSpec(
        kind="mtp", layers=nextn, hidden_size=h, intermediate_size=moe_i,
        num_heads=wire_integer(c["num_attention_heads"], "invalid_num_attention_heads"),
        num_kv_heads=wire_integer(c.get("num_key_value_heads", 1) or 1, "invalid_num_key_value_heads"),
        head_dim=wire_integer(c.get("qk_head_dim", DEFAULT_QK_HEAD_DIM) or DEFAULT_QK_HEAD_DIM, "invalid_qk_head_dim"),
        q_width=wire_integer(c["num_attention_heads"], "invalid_num_attention_heads") * wire_integer(c.get("qk_head_dim", DEFAULT_QK_HEAD_DIM) or DEFAULT_QK_HEAD_DIM, "invalid_qk_head_dim"),
        kv_width=wire_integer(c.get("qk_head_dim", DEFAULT_QK_HEAD_DIM) or DEFAULT_QK_HEAD_DIM, "invalid_qk_head_dim"), attention_kind="mla",
        kv_cache_elements=kv_rank + rope_dim,
        weight_category="mtp",
        input_mode="normalized_concat" if normalized_mtp_input else "concat",
        input_projection_category="linear_param_bf16" if normalized_mtp_input else "dspark_input",
        q_lora_rank=wire_integer(c["q_lora_rank"], "invalid_q_lora_rank"), kv_lora_rank=kv_rank,
        qk_nope_head_dim=wire_integer(c["qk_nope_head_dim"], "invalid_qk_nope_head_dim"),
        qk_rope_head_dim=rope_dim,
        v_head_dim=wire_integer(c["v_head_dim"], "invalid_v_head_dim"), num_experts=experts, top_k=top_k,
        expert_intermediate_size=moe_i, num_shared_experts=shared,
        index_share_for_mtp_iteration=bool(c.get("index_share_for_mtp_iteration", True)),
        block_size=1, markov_rank=0, confidence_enabled=False,
        target_shared_embedding=True, target_shared_lm_head=True,
        base_logits=True, pp_capability=MTP_PP_CAPABILITY,
        vocab_size=wire_integer(c["vocab_size"], "invalid_vocab_size"),
        mhc_mult=0 if normalized_mtp_input else (_int(c, "hc_mult") if hyper else 0),
        mhc_sinkhorn_iters=0 if normalized_mtp_input else (_int(c, "hc_sinkhorn_iters") if hyper else 0),
        mhc_final_collapse="none" if hyper else "",
        max_position_embeddings=parse_draft_max_position_embeddings(c),
        source=merge_source(
            GLM_MTP_SOURCE,
            Slot.of({
                "kind": "glm_mtp",
                "independent_context": "false",
                "dcp_sharded": "true",
                **({"feature_projection": "replicated"} if normalized_mtp_input else {}),
            }),
        ),
        notes=("GLM body is 78 layers; MTP is one optional layer",),
        independent_context=False,
        dcp_sharded=True,
    )
    return AuxiliarySpec(mtp=Slot.of(mtp), notes=("body78_mtp1_distinct",))


def _glm_alias_int(c: Mapping[str, JsonValue], *keys: str) -> int:
    for key in keys:
        if key in c and c[key] is not None:
            return wire_integer(c[key], "catalog_numeric_value_invalid")
    raise ModelingError("model_config_missing:" + keys[0])


def _glm_rope_split(c: Mapping[str, JsonValue], head_dim: int) -> tuple[int, int]:
    declared_rope = c.get("rope_parameters")
    rope_params = declared_rope if isinstance(declared_rope, dict) else {}
    partial_rotary = c.get("partial_rotary_factor")
    if partial_rotary is None:
        partial_rotary = rope_params.get("partial_rotary_factor")
    default = GLM_MOE_ROTARY_FRACTION if c.get("n_routed_experts") is not None else 1.0
    factor = wire_number(partial_rotary if partial_rotary is not None else default, "catalog_numeric_value_invalid")
    rope = int(head_dim * factor)
    if not 0 < factor <= 1 or rope <= 0 or rope % 2:
        raise ModelingError(f"model_config_glm_partial_rope_invalid:{factor}")
    return head_dim - rope, rope


def _is_legacy_gqa_schema(c: Mapping[str, JsonValue]) -> bool:
    """Structural predicate for legacy ChatGLM-style config keys (zero model_type checks)."""
    return any(
        key in c
        for key in (
            "kv_channels", "ffn_hidden_size", "multi_query_group_num",
            "rmsnorm", "post_layer_norm", "add_qkv_bias", "add_bias_linear",
        )
    )


def _standard_glm_plans(c: Mapping[str, JsonValue]) -> list[LayerPlan]:
    """Body plans for modern/legacy standard GQA and MoE-GQA checkpoints."""
    if _is_legacy_gqa_schema(c):
        return _standard_legacy_chatglm_plans(c)
    layers = wire_required_integer(c, "num_hidden_layers")
    h = wire_required_integer(c, "hidden_size")
    heads = wire_required_integer(c, "num_attention_heads")
    kv_heads = wire_integer(c.get("num_key_value_heads", heads) or heads, "invalid_num_key_value_heads")
    head_dim = wire_required_integer(c, "head_dim")
    nope, rope = _glm_rope_split(c, head_dim)
    dense_i = wire_required_integer(c, "intermediate_size")
    if min(layers, h, heads, kv_heads, head_dim, dense_i) <= 0:
        raise ModelingError("model_config_glm_standard_geometry_invalid")
    experts_raw = c.get("n_routed_experts")
    experts = _int(c, "n_routed_experts") if experts_raw is not None else 0
    top_k = _int(c, "num_experts_per_tok")
    moe_i = _int(c, "moe_intermediate_size")
    shared = _int(c, "n_shared_experts")
    first_dense = _int(c, "first_k_dense_replace")
    qk_norm = bool(c.get("use_qk_norm", False))
    architecture = GQA_WITH_QKV_BIAS if _bool(c, "attention_bias", False) else "gqa"
    routed_scale = _float(c, "routed_scaling_factor", 1.0)
    plans: list[LayerPlan] = []
    for index in range(layers):
        moe = experts_raw is not None and index >= first_dense
        if moe and (experts <= 0 or top_k <= 0 or moe_i <= 0):
            raise ModelingError(f"model_config_glm_moe_dims_invalid:{index}")
        plans.append(LayerPlan(
            index=index, attention="gqa", architecture=architecture,
            ffn="moe" if moe else "dense",
            num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
            qk_nope_head_dim=nope, qk_rope_head_dim=rope, qk_norm=qk_norm,
            kv_cache_elements=2 * kv_heads * head_dim,
            kv_owner_layer_id=index, owns_long_kv=True,
            intermediate_size=0 if moe else dense_i,
            num_experts=experts if moe else 0,
            top_k=top_k if moe else 0,
            moe_intermediate_size=moe_i if moe else 0,
            num_shared_experts=shared if moe else 0,
            shared_intermediate_size=shared * moe_i if moe else 0,
            router_input_size=h, router_mode="sigmoid", router_dtype="fp32",
            router_norm_topk=bool(c.get("norm_topk_prob", False)),
            router_groups=_int(c, "n_group"),
            router_group_topk=_int(c, "topk_group"),
            router_noaux_tc=moe,
            routed_scaling_factor=routed_scale if moe else 1.0,
            native_layer_id=index, scope="body",
        ))
    return plans


def _standard_legacy_chatglm_plans(c: Mapping[str, JsonValue]) -> list[LayerPlan]:
    layers = _glm_alias_int(c, "num_hidden_layers", "num_layers")
    h = wire_required_integer(c, "hidden_size")
    heads = wire_required_integer(c, "num_attention_heads")
    head_dim = _glm_alias_int(c, "kv_channels", "head_dim")
    multi_query = bool(c.get("multi_query_attention", "multi_query_group_num" in c))
    kv_heads = _glm_alias_int(c, "multi_query_group_num") if multi_query else heads
    dense_i = _glm_alias_int(c, "ffn_hidden_size", "intermediate_size")
    if min(layers, h, heads, kv_heads, head_dim, dense_i) <= 0:
        raise ModelingError("model_config_glm_legacy_geometry_invalid")
    return [LayerPlan(
        index=index, attention="gqa", architecture="gqa", ffn="dense",
        num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
        # Native ChatGLMModel builds RotaryEmbedding(rotary_dim // 2).
        qk_nope_head_dim=head_dim - head_dim // 2,
        qk_rope_head_dim=head_dim // 2,
        kv_cache_elements=2 * kv_heads * head_dim,
        kv_owner_layer_id=index, owns_long_kv=True,
        intermediate_size=dense_i, native_layer_id=index, scope="body",
    ) for index in range(layers)]


def _aux_standard_glm(c: Mapping[str, JsonValue]) -> Slot[AuxiliarySpec]:
    if _int(c, "num_nextn_predict_layers") > 0:
        return EMPTY_SLOT
    return Slot.of(AuxiliarySpec())


def _standard_glm_gaps(c: Mapping[str, JsonValue]) -> tuple[str, ...]:
    gaps: list[str] = []
    if _is_legacy_gqa_schema(c):
        head_dim = _glm_alias_int(c, "kv_channels", "head_dim")
        gaps.append(f"partial_rope_{head_dim // 2}_of_{head_dim}_not_in_attention_plan")
        if not bool(c.get("rmsnorm", False)):
            gaps.append("legacy_layernorm_not_rmsnorm_not_modeled")
        if bool(c.get("add_bias_linear", False)):
            gaps.append("linear_bias_not_in_layer_plan")
        if bool(c.get("add_qkv_bias", False)):
            gaps.append("attention_bias_qkv_not_in_layer_plan")
        if bool(c.get("apply_residual_connection_post_layernorm", False)):
            gaps.append("residual_connection_post_layernorm_not_modeled")
        return tuple(gaps)
    if c.get("n_routed_experts") is None:
        gaps.append("additional_post_self_attn_and_post_mlp_norms_not_in_layer_schema")
    elif c.get("kv_lora_rank"):
        gaps.append("router_sigmoid_correction_bias_and_routed_scaling_not_in_layer_plan")
    return tuple(gaps)
