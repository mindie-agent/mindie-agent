# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure L0 immutable model representation, draft, vision and Engram contracts.

[Role]
  Own the pure, immutable data records embedded in ``ModelSpec``:
  ``LayerPlan``, ``QuantSpec``, ``VisionSpec``, ``DraftSpec``, ``EngramTableSpec``,
  ``EngramSpec`` and ``AuxiliarySpec``, together with their pure local
  arithmetic and validation helpers.  Model-family adapters in ``catalog``
  populate these records without introducing upward ``L0 -> L1`` edges.

[Invariants]
  * Weight-file bytes, loaded/runtime residency bytes, activation bytes and
    collective payload bytes are separate quantities.
  * FP4 packing is ``rows * ceil(cols / 2)`` plus E8M0 groups
    ``rows * ceil(cols / 32)``; scales never disappear into a generic ratio.
  * FP8 block scales use explicit block shape and scale dtype.
  * Unquantized exclusions are category-based and explicit; router, norms,
    LM head, embeddings, vision and selected draft paths keep native format.
  * Context independence, projection layout and DCP sharding on ``DraftSpec``
    are explicit structural fields; execution never inspects ``source.kind``.

[Timeouts & Locks]
  Pure immutable dataclass construction, validation and arithmetic.
  No I/O, locks, sleeps or device probes.

[Side-Effect Policy]
  No filesystem, network or global state mutation.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Literal, TypedDict, TypeVar, overload

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, _int, _text, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonValue, freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    normalize_json,
    project_json,
)
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE

#: ``LayerPlan.indexer_type`` spelling -> canonical role (per_layer->full).
INDEXER_TYPE_ALIASES = MappingProxyType({
    "": "none",
    "none": "none",
    "disabled": "none",
    "per_layer": "full",
    "per-layer": "full",
    "perlayer": "full",
    "full": "full",
    "shared": "shared",
    "c4": "c4",
})
Q_OUTPUT_GATE_KINDS = frozenset({"none", "elementwise", "headwise"})
Q_GATE_PROJECTIONS = frozenset({"packed_q", "separate"})
HC_FINAL_COLLAPSE_MODES = frozenset({"learned", "mean", "none"})
GDN_LAYOUTS = frozenset({"standard", "interleaved"})


@dataclass(frozen=True, slots=True)
class _LayerPlanFields:
    index: int
    #: Declared attention mechanism (mha/gqa/mqa/mla/dsa/swa/csa/csa2/hca/gdn/kda).
    attention: str = "gqa"
    ffn: str = "dense"              # dense | moe
    compress_ratio: int = 0
    indexer: bool = False
    window: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    linear_heads: int = 0
    linear_head_dim: int = 0
    conv_kernel: int = 0
    state_bytes: float = 0.0
    mtp: bool = False
    # --- catalog-rich structural fields (defaults preserve generic callers) ---
    #: Declared layer schedule name (paper-aligned): ``mha``/``gqa``/``mqa``,
    #: ``mla``/``mla_dsa``, ``swa``/``csa``/``csa2``/``hca``, ``gdn``/``kda``.
    architecture: str = "gqa"
    indexer_type: str = "none"          # none | c4 | full | shared
    indexer_kind: str = ""              # "" | region_csa | qsa | lightning | msa
    candidate_filter: bool = False
    o_lora_rank: int = 0
    o_groups: int = 0
    mla_variant: str = "none"           # none | latent_mqa | latent_mla
    mla_output_gate: bool = False
    mla_qkv_a_gate_fused: bool = False
    #: Declared NoPE MLA layer.  ``qk_rope_head_dim`` may stay positive as a
    #: learned positional tail; it never selects a rotary operator then.
    mla_use_nope: bool = False
    #: Autoregressive MTP proposal steps reuse one TopK selection across the
    #: block while every step still writes its own KPool cache row.
    index_share_for_mtp_iteration: bool = False
    #: The legacy gate boolean resolves to the projection's default shape.
    q_output_gate: bool = False
    q_output_gate_kind: str = "none"   # none | elementwise | headwise
    q_gate_projection: str = "packed_q"     # packed_q | separate
    noncausal_attention: bool = False
    expert_latent_size: int = 0
    expert_latent_norm_position: str = "pre"  # pre | post | none
    router_input_size: int = 0
    router_mode: str = "softmax"
    router_dtype: str = ""
    router_output_dtype: str = ""       # independent of operands and matrix compute
    router_precast_weight_copy: bool = False
    router_norm_topk: bool = False
    router_groups: int = 0
    router_group_topk: int = 0
    shared_intermediate_size: int = 0
    shared_expert_gate: bool = False
    linear_key_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_heads: int = 0
    packed_input_projection: bool = False
    gate_rank: int = 0               # zero keeps a direct hidden->gate projection
    projection_dtype: str = ""      # source default; explicit quant roles override
    conv_width: int = 0
    recurrent_state_elements: int = 0
    recurrent_state_dtype: str = "fp32"
    kda_gate_lower_bound: Slot[float] = EMPTY_SLOT
    conv_state_elements: int = 0
    conv_state_dtype: str = "bf16"
    kv_cache_elements: int = 0
    kv_owner_layer_id: int = -1
    owns_long_kv: bool = False
    index_k_owner_layer_id: int = -1
    owns_index_k: bool = False
    topk_owner_layer_id: int = -1
    owns_topk: bool = False
    owns_candidate_blocks: bool = False
    candidate_source_layer_id: int = -1
    index_source_layer_id: int = -1
    index_source_status: str = "exact"
    engram: bool = False
    hyper_connections: bool = False
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 0
    hc_lowrank: int = 0
    hc_final_collapse: str = "learned"
    residual_block_size: int = 0
    native_layer_id: int = -1
    scope: str = "body"                 # body | mtp | dspark | standalone_draft
    cache_kind: str = "dense"           # dense | window_compressed
    compressor_kind: str = "none"      # none | weighted_pool | gated_ring
    compressor_width: int = 1
    compressor_state_rows: int = 0
    compressor_norm_dtype: str = "bf16"
    index_input: str = "hidden"         # hidden | compressed
    index_query_per_layer: bool = False
    index_heads: int = 0
    index_dim: int = 0
    index_topk: int = 0
    index_kpool: int = 1
    index_kpool_compress: bool = False
    index_kpool_always_select_tail: bool = False
    candidate_block_size: int = 1
    candidate_topk_blocks: int = 0
    qk_norm: bool = False
    ffn_activation: str = "silu"
    #: Declared clamp on the gated FFN operands (0 keeps the unclamped form).
    #: ``swigluoai`` is the sigmoid gate with alpha/beta; plain ``silu`` with a
    #: positive limit keeps alpha=1, beta=0 rather than becoming OAI.
    swiglu_limit: float = 0.0
    swiglu_shared_limit: float = 0.0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    activation_situ_beta: float = 1.0
    activation_situ_linear_beta: Slot[float] = EMPTY_SLOT
    #: Routed-weight scale applied after selection (1.0 keeps the raw weights).
    routed_scaling_factor: float = 1.0
    #: DeepSeek-style noaux_tc router: sigmoid scores, an FP32 correction bias,
    #: group score Top2, group TopK, mask and unbiased weight gather.
    router_noaux_tc: bool = False
    k_eq_v: bool = False
    kda_batch_chunk_norm: bool = False
    #: Upstream KDA caller contracts (orthogonal to ``kda_gate_lower_bound``):
    #: ``kda_beta_in_kernel`` defers beta sigmoid into ``RecurrentKda``;
    #: ``kda_output_writeback`` copies valid pure-decode rows via ``_write_output``.
    kda_beta_in_kernel: bool = False
    kda_output_writeback: bool = False
    zero_expert_num: int = 0
    #: Structural norm/attention/linear-attention traits replacing model-name checks (AG014).
    has_sandwich_norm: bool = False
    norm_unit_offset: bool = False
    v_norm: bool = False
    gdn_layout: str = "standard"


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class LayerPlan(_LayerPlanFields):


    def __init__(
        self,
        index: int,
        attention: str = "gqa",
        ffn: str = "dense",
        compress_ratio: int = 0,
        indexer: bool = False,
        window: int = 0,
        num_heads: int = 0,
        num_kv_heads: int = 0,
        head_dim: int = 0,
        q_lora_rank: int = 0,
        kv_lora_rank: int = 0,
        qk_nope_head_dim: int = 0,
        qk_rope_head_dim: int = 0,
        v_head_dim: int = 0,
        intermediate_size: int = 0,
        num_experts: int = 0,
        top_k: int = 0,
        moe_intermediate_size: int = 0,
        num_shared_experts: int = 0,
        linear_heads: int = 0,
        linear_head_dim: int = 0,
        conv_kernel: int = 0,
        state_bytes: float = 0.0,
        mtp: bool = False,
        architecture: str = "gqa",
        indexer_type: str = "none",
        indexer_kind: str = "",
        candidate_filter: bool = False,
        o_lora_rank: int = 0,
        o_groups: int = 0,
        mla_variant: str = "none",
        mla_output_gate: bool = False,
        mla_qkv_a_gate_fused: bool = False,
        mla_use_nope: bool = False,
        index_share_for_mtp_iteration: bool = False,
        q_output_gate: bool = False,
        q_output_gate_kind: str = "none",
        q_gate_projection: str = "packed_q",
        noncausal_attention: bool = False,
        expert_latent_size: int = 0,
        expert_latent_norm_position: str = "pre",
        router_input_size: int = 0,
        router_mode: str = "softmax",
        router_dtype: str = "",
        router_output_dtype: str = "",
        router_precast_weight_copy: bool = False,
        router_norm_topk: bool = False,
        router_groups: int = 0,
        router_group_topk: int = 0,
        shared_intermediate_size: int = 0,
        shared_expert_gate: bool = False,
        linear_key_heads: int = 0,
        linear_key_head_dim: int = 0,
        linear_value_heads: int = 0,
        packed_input_projection: bool = False,
        gate_rank: int = 0,
        projection_dtype: str = "",
        conv_width: int = 0,
        recurrent_state_elements: int = 0,
        recurrent_state_dtype: str = "fp32",
        kda_gate_lower_bound: Slot[float] = EMPTY_SLOT,
        conv_state_elements: int = 0,
        conv_state_dtype: str = "bf16",
        kv_cache_elements: int = 0,
        kv_owner_layer_id: int = -1,
        owns_long_kv: bool = False,
        index_k_owner_layer_id: int = -1,
        owns_index_k: bool = False,
        topk_owner_layer_id: int = -1,
        owns_topk: bool = False,
        owns_candidate_blocks: bool = False,
        candidate_source_layer_id: int = -1,
        index_source_layer_id: int = -1,
        index_source_status: str = "exact",
        engram: bool = False,
        hyper_connections: bool = False,
        hc_mult: int = 0,
        hc_sinkhorn_iters: int = 0,
        hc_lowrank: int = 0,
        hc_final_collapse: str = "learned",
        residual_block_size: int = 0,
        native_layer_id: int = -1,
        scope: str = "body",
        cache_kind: str = "dense",
        compressor_kind: str = "none",
        compressor_width: int = 1,
        compressor_state_rows: int = 0,
        compressor_norm_dtype: str = "bf16",
        index_input: str = "hidden",
        index_query_per_layer: bool = False,
        index_heads: int = 0,
        index_dim: int = 0,
        index_topk: int = 0,
        index_kpool: int = 1,
        index_kpool_compress: bool = False,
        index_kpool_always_select_tail: bool = False,
        candidate_block_size: int = 1,
        candidate_topk_blocks: int = 0,
        qk_norm: bool = False,
        ffn_activation: str = "silu",
        swiglu_limit: float = 0.0,
        swiglu_shared_limit: float = 0.0,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
        activation_situ_beta: float = 1.0,
        activation_situ_linear_beta: Slot[float] = EMPTY_SLOT,
        routed_scaling_factor: float = 1.0,
        router_noaux_tc: bool = False,
        k_eq_v: bool = False,
        kda_batch_chunk_norm: bool = False,
        kda_beta_in_kernel: bool = False,
        kda_output_writeback: bool = False,
        zero_expert_num: int = 0,
        has_sandwich_norm: bool = False,
        norm_unit_offset: bool = False,
        v_norm: bool = False,
        gdn_layout: str = "standard",
    ) -> None:
        """[Cohesive-Pipeline] Normalize legacy layer selectors and initialize the frozen layer plan.

        Resolve indexer, query gate, cache and ownership fields together before
        passing the complete typed record to its dataclass initializer.
        """
        raw_role = str(indexer_type or "").strip().lower()
        role = INDEXER_TYPE_ALIASES.get(raw_role)
        if role is None:
            raise ModelingError(f"layer_plan_indexer_type_unknown:{raw_role}")
        projection = str(q_gate_projection or "packed_q")
        if projection not in Q_GATE_PROJECTIONS:
            raise ModelingError(f"layer_plan_q_gate_projection_unknown:{projection}")
        kind = q_output_gate_kind
        if kind == "none" and q_output_gate:
            kind = "headwise" if projection == "separate" else "elementwise"
        if kind not in Q_OUTPUT_GATE_KINDS:
            raise ModelingError(f"layer_plan_q_output_gate_kind_unknown:{kind}")
        if kind == "none" and projection != "packed_q":
            raise ModelingError("layer_plan_q_gate_projection_requires_gate")
        collapse = str(hc_final_collapse or "learned").strip().lower()
        if collapse not in HC_FINAL_COLLAPSE_MODES:
            raise ModelingError(f"layer_plan_hc_final_collapse_unknown:{collapse}")
        layout = str(gdn_layout or "standard").strip().lower()
        if layout not in GDN_LAYOUTS:
            raise ModelingError(f"layer_plan_gdn_layout_unknown:{layout}")
        _LayerPlanFields.__init__(
            self,
            index=index,
            attention=attention,
            ffn=ffn,
            compress_ratio=compress_ratio,
            indexer=indexer,
            window=window,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=moe_intermediate_size,
            num_shared_experts=num_shared_experts,
            linear_heads=linear_heads,
            linear_head_dim=linear_head_dim,
            conv_kernel=conv_kernel,
            state_bytes=state_bytes,
            mtp=mtp,
            architecture=architecture,
            indexer_type=role,
            indexer_kind=indexer_kind,
            candidate_filter=candidate_filter,
            o_lora_rank=o_lora_rank,
            o_groups=o_groups,
            mla_variant=mla_variant,
            mla_output_gate=mla_output_gate,
            mla_qkv_a_gate_fused=mla_qkv_a_gate_fused,
            mla_use_nope=mla_use_nope,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
            q_output_gate=kind != "none",
            q_output_gate_kind=kind,
            q_gate_projection=projection,
            noncausal_attention=noncausal_attention,
            expert_latent_size=expert_latent_size,
            expert_latent_norm_position=expert_latent_norm_position,
            router_input_size=router_input_size,
            router_mode=router_mode,
            router_dtype=router_dtype,
            router_output_dtype=router_output_dtype,
            router_precast_weight_copy=router_precast_weight_copy,
            router_norm_topk=router_norm_topk,
            router_groups=router_groups,
            router_group_topk=router_group_topk,
            shared_intermediate_size=shared_intermediate_size,
            shared_expert_gate=shared_expert_gate,
            linear_key_heads=linear_key_heads,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_heads=linear_value_heads,
            packed_input_projection=packed_input_projection,
            gate_rank=gate_rank,
            projection_dtype=projection_dtype,
            conv_width=conv_width,
            recurrent_state_elements=recurrent_state_elements,
            recurrent_state_dtype=recurrent_state_dtype,
            kda_gate_lower_bound=kda_gate_lower_bound,
            conv_state_elements=conv_state_elements,
            conv_state_dtype=conv_state_dtype,
            kv_cache_elements=kv_cache_elements,
            kv_owner_layer_id=kv_owner_layer_id,
            owns_long_kv=owns_long_kv,
            index_k_owner_layer_id=index_k_owner_layer_id,
            owns_index_k=owns_index_k,
            topk_owner_layer_id=topk_owner_layer_id,
            owns_topk=owns_topk,
            owns_candidate_blocks=owns_candidate_blocks,
            candidate_source_layer_id=candidate_source_layer_id,
            index_source_layer_id=index_source_layer_id,
            index_source_status=index_source_status,
            engram=engram,
            hyper_connections=hyper_connections,
            hc_mult=hc_mult,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
            hc_lowrank=hc_lowrank,
            hc_final_collapse=collapse,
            residual_block_size=residual_block_size,
            native_layer_id=native_layer_id,
            scope=scope,
            cache_kind=cache_kind,
            compressor_kind=compressor_kind,
            compressor_width=compressor_width,
            compressor_state_rows=compressor_state_rows,
            compressor_norm_dtype=compressor_norm_dtype,
            index_input=index_input,
            index_query_per_layer=index_query_per_layer,
            index_heads=index_heads,
            index_dim=index_dim,
            index_topk=index_topk,
            index_kpool=index_kpool,
            index_kpool_compress=index_kpool_compress,
            index_kpool_always_select_tail=index_kpool_always_select_tail,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            qk_norm=qk_norm,
            ffn_activation=ffn_activation,
            swiglu_limit=swiglu_limit,
            swiglu_shared_limit=swiglu_shared_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
            router_noaux_tc=router_noaux_tc,
            k_eq_v=k_eq_v,
            kda_batch_chunk_norm=kda_batch_chunk_norm,
            kda_beta_in_kernel=kda_beta_in_kernel,
            kda_output_writeback=kda_output_writeback,
            zero_expert_num=zero_expert_num,
            has_sandwich_norm=has_sandwich_norm,
            norm_unit_offset=norm_unit_offset,
            v_norm=v_norm,
            gdn_layout=layout,
        )


    def q_projection_width(self, local_heads: int, head_dim: int) -> int:
        width = local_heads * head_dim
        if self.q_gate_separate or self.q_output_gate_kind == "none":
            return width
        if self.q_output_gate_kind == "headwise":
            return width + local_heads
        v_dim = int(self.v_head_dim or head_dim)
        return width + local_heads * v_dim

    @property
    def q_gate_separate(self) -> bool:
        """True when the declared gate owns a separate g_proj matrix."""
        return bool(self.q_output_gate and self.q_gate_projection == "separate")

    @property
    def indexer_executes(self) -> bool:
        return bool(self.indexer)

    @property
    def mla_do_rope(self) -> bool:
        """One predicate for a declared rotary tail.

        A zero rope width has nothing to rotate; a declared NoPE checkpoint
        keeps its learned tail in the cache row but executes no rotary kernel.
        """
        return bool(self.qk_rope_head_dim > 0 and not self.mla_use_nope)

    @property
    def cache_row_elements(self) -> int:
        if self.kv_cache_elements:
            return int(self.kv_cache_elements)
        if self.attention == "mla":
            return int(self.kv_lora_rank + self.qk_rope_head_dim)
        # k_eq_v shares projection weights; post-norm/RoPE K and V cache
        # tensors remain distinct planes.
        return self.num_kv_heads * (self.head_dim + (self.v_head_dim or self.head_dim))

    @property
    def state_bytes_total(self) -> float:
        return float(self.recurrent_state_elements) * float(dtype_bytes(self.recurrent_state_dtype)) \
            + float(self.conv_state_elements) * float(dtype_bytes(self.conv_state_dtype))

    def to_dict(self) -> JsonObject:
        return self.canonical_fields(project_json)

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_situ_beta": encode(self.activation_situ_beta),
            "activation_situ_linear_beta": encode(self.activation_situ_linear_beta),
            "architecture": encode(self.architecture),
            "attention": encode(self.attention),
            "cache_kind": encode(self.cache_kind),
            "candidate_block_size": encode(self.candidate_block_size),
            "candidate_filter": encode(self.candidate_filter),
            "candidate_source_layer_id": encode(self.candidate_source_layer_id),
            "candidate_topk_blocks": encode(self.candidate_topk_blocks),
            "compress_ratio": encode(self.compress_ratio),
            "compressor_kind": encode(self.compressor_kind),
            "compressor_norm_dtype": encode(self.compressor_norm_dtype),
            "compressor_state_rows": encode(self.compressor_state_rows),
            "compressor_width": encode(self.compressor_width),
            "conv_kernel": encode(self.conv_kernel),
            "conv_state_dtype": encode(self.conv_state_dtype),
            "conv_state_elements": encode(self.conv_state_elements),
            "conv_width": encode(self.conv_width),
            "engram": encode(self.engram),
            "expert_latent_norm_position": encode(self.expert_latent_norm_position),
            "expert_latent_size": encode(self.expert_latent_size),
            "ffn": encode(self.ffn),
            "ffn_activation": encode(self.ffn_activation),
            "gate_rank": encode(self.gate_rank),
            "gdn_layout": encode(self.gdn_layout),
            "has_sandwich_norm": encode(self.has_sandwich_norm),
            "hc_final_collapse": encode(self.hc_final_collapse),
            "hc_lowrank": encode(self.hc_lowrank),
            "hc_mult": encode(self.hc_mult),
            "hc_sinkhorn_iters": encode(self.hc_sinkhorn_iters),
            "head_dim": encode(self.head_dim),
            "hyper_connections": encode(self.hyper_connections),
            "index": encode(self.index),
            "index_dim": encode(self.index_dim),
            "index_heads": encode(self.index_heads),
            "index_input": encode(self.index_input),
            "index_k_owner_layer_id": encode(self.index_k_owner_layer_id),
            "index_kpool": encode(self.index_kpool),
            "index_kpool_always_select_tail": encode(self.index_kpool_always_select_tail),
            "index_kpool_compress": encode(self.index_kpool_compress),
            "index_query_per_layer": encode(self.index_query_per_layer),
            "index_share_for_mtp_iteration": encode(self.index_share_for_mtp_iteration),
            "index_source_layer_id": encode(self.index_source_layer_id),
            "index_source_status": encode(self.index_source_status),
            "index_topk": encode(self.index_topk),
            "indexer": encode(self.indexer),
            "indexer_kind": encode(self.indexer_kind),
            "indexer_type": encode(self.indexer_type),
            "intermediate_size": encode(self.intermediate_size),
            "k_eq_v": encode(self.k_eq_v),
            "kda_batch_chunk_norm": encode(self.kda_batch_chunk_norm),
            "kda_beta_in_kernel": encode(self.kda_beta_in_kernel),
            "kda_gate_lower_bound": encode(self.kda_gate_lower_bound),
            "kda_output_writeback": encode(self.kda_output_writeback),
            "kv_cache_elements": encode(self.kv_cache_elements),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "kv_owner_layer_id": encode(self.kv_owner_layer_id),
            "linear_head_dim": encode(self.linear_head_dim),
            "linear_heads": encode(self.linear_heads),
            "linear_key_head_dim": encode(self.linear_key_head_dim),
            "linear_key_heads": encode(self.linear_key_heads),
            "linear_value_heads": encode(self.linear_value_heads),
            "mla_output_gate": encode(self.mla_output_gate),
            "mla_qkv_a_gate_fused": encode(self.mla_qkv_a_gate_fused),
            "mla_use_nope": encode(self.mla_use_nope),
            "mla_variant": encode(self.mla_variant),
            "moe_intermediate_size": encode(self.moe_intermediate_size),
            "mtp": encode(self.mtp),
            "native_layer_id": encode(self.native_layer_id),
            "noncausal_attention": encode(self.noncausal_attention),
            "norm_unit_offset": encode(self.norm_unit_offset),
            "num_experts": encode(self.num_experts),
            "num_heads": encode(self.num_heads),
            "num_kv_heads": encode(self.num_kv_heads),
            "num_shared_experts": encode(self.num_shared_experts),
            "o_groups": encode(self.o_groups),
            "o_lora_rank": encode(self.o_lora_rank),
            "owns_candidate_blocks": encode(self.owns_candidate_blocks),
            "owns_index_k": encode(self.owns_index_k),
            "owns_long_kv": encode(self.owns_long_kv),
            "owns_topk": encode(self.owns_topk),
            "packed_input_projection": encode(self.packed_input_projection),
            "projection_dtype": encode(self.projection_dtype),
            "q_gate_projection": encode(self.q_gate_projection),
            "q_lora_rank": encode(self.q_lora_rank),
            "q_output_gate": encode(self.q_output_gate),
            "q_output_gate_kind": encode(self.q_output_gate_kind),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_norm": encode(self.qk_norm),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "recurrent_state_dtype": encode(self.recurrent_state_dtype),
            "recurrent_state_elements": encode(self.recurrent_state_elements),
            "residual_block_size": encode(self.residual_block_size),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
            "router_dtype": encode(self.router_dtype),
            "router_group_topk": encode(self.router_group_topk),
            "router_groups": encode(self.router_groups),
            "router_input_size": encode(self.router_input_size),
            "router_mode": encode(self.router_mode),
            "router_noaux_tc": encode(self.router_noaux_tc),
            "router_norm_topk": encode(self.router_norm_topk),
            "router_output_dtype": encode(self.router_output_dtype),
            "router_precast_weight_copy": encode(self.router_precast_weight_copy),
            "scope": encode(self.scope),
            "shared_expert_gate": encode(self.shared_expert_gate),
            "shared_intermediate_size": encode(self.shared_intermediate_size),
            "state_bytes": encode(self.state_bytes),
            "swiglu_alpha": encode(self.swiglu_alpha),
            "swiglu_beta": encode(self.swiglu_beta),
            "swiglu_limit": encode(self.swiglu_limit),
            "swiglu_shared_limit": encode(self.swiglu_shared_limit),
            "top_k": encode(self.top_k),
            "topk_owner_layer_id": encode(self.topk_owner_layer_id),
            "v_head_dim": encode(self.v_head_dim),
            "v_norm": encode(self.v_norm),
            "window": encode(self.window),
            "zero_expert_num": encode(self.zero_expert_num),
        }


if TYPE_CHECKING:
    from typing_extensions import TypeVar as TypeVarWithDefault

    # Keep existing bare LayerSequence annotations typed as physical layer plans.
    _LayerT = TypeVarWithDefault("_LayerT", covariant=True, default=LayerPlan)
else:
    _LayerT = TypeVar("_LayerT", covariant=True)

_SliceStart = TypeVar("_SliceStart")
_SliceStop = TypeVar("_SliceStop")
_SliceStep = TypeVar("_SliceStep")


@dataclass(frozen=True, slots=True)
class LayerSequence(Generic[_LayerT], Sequence[_LayerT]):
    """Ordered physical layers shared by target and draft model descriptions."""

    layers: tuple[_LayerT, ...] = ()

    @classmethod
    def from_layers(cls, layers: Iterable[_LayerT]) -> LayerSequence[_LayerT]:
        return layers if isinstance(layers, cls) else cls(tuple(layers))

    def __len__(self) -> int:
        return len(self.layers)

    @overload
    def __getitem__(self, index: int) -> _LayerT: ...

    @overload
    def __getitem__(self, index: slice[_SliceStart, _SliceStop, _SliceStep]) -> tuple[_LayerT, ...]: ...

    def __getitem__(self, index: int | slice[_SliceStart, _SliceStop, _SliceStep]) -> _LayerT | tuple[_LayerT, ...]:
        if isinstance(index, int):
            return self.layers[index]
        return tuple(self.layers[position] for position in range(*index.indices(len(self.layers))))

    def __iter__(self) -> Iterator[_LayerT]:
        return iter(self.layers)


DEFAULT_DRAFT_PP_STAGES: tuple[int, ...] = (1, 2, 4, 8, 16)
REAL_CHECKPOINT_PROVENANCE = "real_checkpoint"
ALLOWED_EXECUTION_MODES: frozenset[str] = frozenset({
    "stack",
    "sequential_mtp",
    "cyclic_nextn",
    "multi_module_mtp",
    "block_dspark",
    "eagle3_serial",
})
ALLOWED_CONTEXT_PROJECTION_MODES: frozenset[str] = frozenset({
    "none",
    "fused_kv_bank",
    "per_layer_qkv",
    "mla_prolog",
    "shared_compressed_kv",
})

_FP32_CATEGORIES = frozenset({
    "param_fp32", "mhc", "ape", "conv_weight_f32", "a_log", "dt_bias",
    "compressor_fp32_runtime",
})
_BF16_CATEGORIES = frozenset({
    "norm", "router", "router_bias", "embedding", "vision",
    "projector", "vision_pos", "image_token", "dspark_input",
    "compressor_bf16_runtime",
    "target_alias_embedding", "target_alias_lm_head",
})
_EXPERT_CATEGORIES = frozenset({"routed_expert", "dspark_routed_expert"})
_SHARED_CATEGORIES = frozenset({"shared_expert"})
_NORM_ROLES = frozenset({
    "norm", "attn_norm", "ffn_norm", "kv_a", "q_a", "indexer_k",
    "final", "shared_head", "enorm", "hnorm",
})
_NORM_GENERIC_ROLES = frozenset({
    "attn_norm", "ffn_norm", "kv_a", "q_a", "indexer_k", "final",
})
_NORM_FORMATS = MappingProxyType({
    "fp32": "fp32", "float32": "fp32", "f32": "fp32",
    "bf16": "bf16", "bfloat16": "bf16",
})
MX_SCALE_GROUP_SIZE = 32
_FP32_ELEMENT_BYTES = 4
_FP32_SCALE_BYTES = 4.0
_RGB_INPUT_CHANNELS = 3
_QKV_PACKED_PROJECTIONS = 3
_DEFAULT_ENGRAM_HOST_RESPONSE_BYTES = 512
_DEFAULT_ENGRAM_ID_BYTES = 8
_HIGH_PRECISION_WEIGHT_FORMATS = frozenset({
    "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
})
_FP8_CATEGORIES = frozenset({
    "attn", "mla", "gdn", "kda", "dense_mlp", "compressor", "engram_gate", "indexer",
    "indexer_fp8", "shared_expert", "mtp",
})
_CATEGORY_OVERRIDE_FIELDS = frozenset({
    "weight_format", "activation_format", "weight_block", "expert_block",
    "scale_format", "scale_bytes", "activation_group_size",
    "activation_scale_format", "activation_scale_pack",
    "int8_weight_metadata", "output_format",
    "runtime_weight_scale_format", "runtime_weight_scale_bytes",
    "runtime_activation_scale_format", "runtime_int8_weight_metadata",
    "weight_symmetric",
})
_CATEGORY_OVERRIDE_ALLOWED = _CATEGORY_OVERRIDE_FIELDS | frozenset({
    "expert_quant_count", "expert_quant_overrides",
})


def norm_role(name: str) -> str:
    """Map an operator name to one fixed normalization-parameter role."""
    text = str(name or "").lower().replace("-", "_")
    if "q_norm" in text or "q_a_layernorm" in text:
        return "q_a"
    if "kv_norm" in text or "kv_a_layernorm" in text:
        return "kv_a"
    if "index_norm" in text or ("indexer" in text and "norm" in text):
        return "indexer_k"
    if "final_norm" in text or text.endswith("model.norm") or text.endswith("model.norm.weight"):
        return "final"
    if "shared_head" in text:
        return "shared_head"
    if "enorm" in text:
        return "enorm"
    if "hnorm" in text:
        return "hnorm"
    if "norm1" in text or "attn_norm" in text or "input_layernorm" in text:
        return "attn_norm"
    if "norm2" in text or "ffn_norm" in text or "post_attention_layernorm" in text:
        return "ffn_norm"
    return "norm"


def _ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


OverrideFields = tuple[tuple[str, FrozenJsonValue], ...]
ExpertOverrides = tuple[tuple[tuple[int, ...], OverrideFields], ...]


class _QuantChanges(TypedDict, total=False):
    weight_block: tuple[int, int]
    expert_quant_overrides: ExpertOverrides
    weight_symmetric: bool
    weight_format: str
    activation_format: str
    scale_format: str
    activation_scale_format: str
    int8_weight_metadata: str
    output_format: str
    runtime_weight_scale_format: str
    runtime_activation_scale_format: str
    runtime_int8_weight_metadata: str
    expert_block: int
    activation_group_size: int
    activation_scale_pack: int
    expert_quant_count: int
    scale_bytes: float
    runtime_weight_scale_bytes: float

    expert_weight_format: str
    exclusions: tuple[str, ...]
    explicit_weight_categories: tuple[str, ...]


def _wire_fields(raw: JsonValue) -> JsonObject:
    if isinstance(raw, dict):
        return raw.copy()
    if isinstance(raw, list):
        fields: JsonObject = {}
        for item in raw:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ModelingError("quant_override_fields_invalid")
            fields[item[0]] = item[1]
        return fields
    raise ModelingError("quant_override_fields_invalid")


def _weight_block(raw: JsonValue) -> tuple[int, int]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ModelingError("quant_weight_block_invalid")
    return (_int(raw[0], "quant_weight_block_invalid"), _int(raw[1], "quant_weight_block_invalid"))


def _override_str(raw: JsonValue, name: str) -> str:
    if not isinstance(raw, str):
        raise ModelingError(f"quant_{name}_invalid")
    return raw


def _override_bool(raw: JsonValue) -> bool:
    if not isinstance(raw, bool):
        raise ModelingError("quant_weight_symmetric_invalid")
    return raw


def _override_float(raw: JsonValue, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ModelingError(f"quant_{name}_invalid")
    return float(raw)


def _quant_changes(fields: JsonObject) -> _QuantChanges:
    changes: _QuantChanges = {}
    if "weight_format" in fields:
        changes["weight_format"] = _override_str(fields["weight_format"], "weight_format")
    if "activation_format" in fields:
        changes["activation_format"] = _override_str(fields["activation_format"], "activation_format")
    if "scale_format" in fields:
        changes["scale_format"] = _override_str(fields["scale_format"], "scale_format")
    if "activation_scale_format" in fields:
        changes["activation_scale_format"] = _override_str(fields["activation_scale_format"], "activation_scale_format")
    if "int8_weight_metadata" in fields:
        changes["int8_weight_metadata"] = _override_str(fields["int8_weight_metadata"], "int8_weight_metadata")
    if "output_format" in fields:
        changes["output_format"] = _override_str(fields["output_format"], "output_format")
    if "runtime_weight_scale_format" in fields:
        changes["runtime_weight_scale_format"] = _override_str(fields["runtime_weight_scale_format"], "runtime_weight_scale_format")
    if "runtime_activation_scale_format" in fields:
        changes["runtime_activation_scale_format"] = _override_str(fields["runtime_activation_scale_format"], "runtime_activation_scale_format")
    if "runtime_int8_weight_metadata" in fields:
        changes["runtime_int8_weight_metadata"] = _override_str(fields["runtime_int8_weight_metadata"], "runtime_int8_weight_metadata")
    if "expert_block" in fields:
        changes["expert_block"] = _int(fields["expert_block"], "quant_expert_block_invalid")
    if "activation_group_size" in fields:
        changes["activation_group_size"] = _int(fields["activation_group_size"], "quant_activation_group_size_invalid")
    if "activation_scale_pack" in fields:
        changes["activation_scale_pack"] = _int(fields["activation_scale_pack"], "quant_activation_scale_pack_invalid")
    if "expert_quant_count" in fields:
        changes["expert_quant_count"] = _int(fields["expert_quant_count"], "quant_expert_quant_count_invalid")
    if "scale_bytes" in fields:
        changes["scale_bytes"] = _override_float(fields["scale_bytes"], "scale_bytes")
    if "runtime_weight_scale_bytes" in fields:
        changes["runtime_weight_scale_bytes"] = _override_float(fields["runtime_weight_scale_bytes"], "runtime_weight_scale_bytes")
    if "weight_block" in fields:
        changes["weight_block"] = _weight_block(fields["weight_block"])
    if "weight_symmetric" in fields:
        changes["weight_symmetric"] = _override_bool(fields["weight_symmetric"])
    if "expert_quant_overrides" in fields:
        changes["expert_quant_overrides"] = _normalize_expert_quant_overrides(fields["expert_quant_overrides"], changes.get("expert_quant_count", 0))
    return changes


def _normalize_override_fields(raw: JsonValue, allowed: frozenset[str]) -> OverrideFields:
    fields = _wire_fields(raw)
    unknown = fields.keys() - allowed
    if unknown:
        raise ModelingError("quant_category_fields_unsupported:" + ",".join(sorted(unknown)))
    changes = _quant_changes(fields)
    return tuple(sorted((key, freeze_json_pairs(normalize_json(value))) for key, value in changes.items()))


def category_overrides_from_mapping(raw: Mapping[str, JsonValue]) -> tuple[tuple[str, OverrideFields], ...]:
    return tuple(
        (category, _normalize_override_fields(fields, _CATEGORY_OVERRIDE_ALLOWED))
        for category, fields in sorted(raw.items())
    )


def layer_overrides_from_mapping(raw: Mapping[str, JsonValue]) -> OverrideFields:
    return tuple((key, freeze_json_pairs(normalize_json(value))) for key, value in sorted(raw.items()))


def _normalize_expert_quant_overrides(raw: JsonValue, expert_count: int = 0) -> ExpertOverrides:
    if not raw or raw is JsonNull.NULL:
        return ()
    if expert_count <= 0:
        raise ModelingError("quant_expert_count_required")
    entries: list[JsonValue]
    if isinstance(raw, dict):
        entries = [[[key], fields] for key, fields in raw.items()]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ModelingError("quant_expert_override_entry_invalid")
    seen: set[int] = set()
    normalized: list[tuple[tuple[int, ...], OverrideFields]] = []
    for entry in entries:
        if isinstance(entry, dict):
            raw_ids, raw_fields = entry.get("expert_indices", []), entry.get("fields", {})
        elif isinstance(entry, list) and len(entry) == 2:
            raw_ids, raw_fields = entry
        else:
            raise ModelingError("quant_expert_override_entry_invalid")
        if not isinstance(raw_ids, list):
            raise ModelingError("quant_expert_indices_invalid")
        indices = tuple(sorted({_int(item, "quant_expert_indices_invalid") for item in raw_ids}))
        if not indices:
            raise ModelingError("quant_expert_indices_invalid")
        if indices[-1] >= expert_count:
            raise ModelingError(f"quant_expert_index_out_of_range:{indices[-1]}>={expert_count}")
        if seen.intersection(indices):
            raise ModelingError("quant_expert_indices_duplicate")
        seen.update(indices)
        normalized.append((indices, _normalize_override_fields(raw_fields, _CATEGORY_OVERRIDE_FIELDS)))
    def indices_for(entry: tuple[tuple[int, ...], OverrideFields]) -> tuple[int, ...]:
        return entry[0]

    return tuple(sorted(normalized, key=indices_for))


def _serialize_expert_quant_overrides(entries: ExpertOverrides) -> list[JsonValue]:
    return [
        {"expert_indices": list(indices), "fields": _serialize_category_fields(fields)}
        for indices, fields in entries
    ]


def _serialize_category_fields(fields: OverrideFields) -> JsonObject:
    out: JsonObject = {key: normalize_json(value) for key, value in fields}
    if "expert_quant_overrides" in out:
        expert_count = _int(out.get("expert_quant_count", 0), "quant_expert_count_invalid")
        entries = _normalize_expert_quant_overrides(out["expert_quant_overrides"], expert_count)
        out["expert_quant_overrides"] = _serialize_expert_quant_overrides(entries)
    return out


def _apply_override_fields(spec: QuantSpec, fields: OverrideFields) -> QuantSpec:
    changes = _quant_changes({key: normalize_json(value) for key, value in fields})
    if "weight_format" in changes:
        changes["expert_weight_format"] = changes["weight_format"]
        if spec.exclusions:
            changes["exclusions"] = tuple(
                ex for ex in spec.exclusions
                if ex.split(".", 1)[0] not in _EXPERT_CATEGORIES
            )
    return replace(spec, **changes)


@dataclass(frozen=True, slots=True)
class DFlashScorer:
    variant: Literal["dflash2", "lilicorr"]
    candidate_topk: int
    rank: int
    layers: int
    heads: int = 0
    conv_group_size: int = 0
    conv_kernel_size: int = 0

    def __post_init__(self) -> None:
        if self.candidate_topk <= 0 or self.rank <= 0 or self.layers <= 0:
            raise ModelingError("catalog_draft_block_scorer_geometry_invalid")

    @classmethod
    def from_mapping(cls, raw: JsonObject) -> DFlashScorer:
        selected = raw.get("variant")
        variant: Literal["dflash2", "lilicorr"]
        if selected == "dflash2":
            variant = "dflash2"
        elif selected == "lilicorr":
            variant = "lilicorr"
        else:
            raise ModelingError("catalog_draft_block_scorer_variant_invalid")
        return cls(
            variant=variant,
            candidate_topk=_int(raw.get("candidate_topk", JsonNull.NULL), "block_scorer_candidate_topk_invalid"),
            rank=_int(raw.get("rank", JsonNull.NULL), "block_scorer_rank_invalid"),
            layers=_int(raw.get("layers", JsonNull.NULL), "block_scorer_layers_invalid"),
            heads=_int(raw.get("heads", 0), "block_scorer_heads_invalid"),
            conv_group_size=_int(raw.get("conv_group_size", 0), "block_scorer_conv_group_size_invalid"),
            conv_kernel_size=_int(raw.get("conv_kernel_size", 0), "block_scorer_conv_kernel_size_invalid"),
        )

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "candidate_topk": encode(self.candidate_topk),
            "conv_group_size": encode(self.conv_group_size),
            "conv_kernel_size": encode(self.conv_kernel_size),
            "heads": encode(self.heads),
            "layers": encode(self.layers),
            "rank": encode(self.rank),
            "variant": encode(self.variant),
        }


@dataclass(frozen=True, slots=True)
class _DraftSpecFields:
    kind: str
    layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    q_width: int
    kv_width: int
    attention_kind: str = "gqa"
    mla_variant: str = "latent_mla"
    kv_cache_elements: int = 0
    input_mode: str = "concat"
    weight_category: str = ""
    qk_norm: bool = False
    q_output_gate: bool = False
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    o_lora_rank: int = 0
    o_groups: int = 0
    num_experts: int = 0
    top_k: int = 0
    expert_intermediate_size: int = 0
    num_shared_experts: int = 0
    target_layer_ids: tuple[int, ...] = ()
    draft_compress_ratios: tuple[int, ...] = ()
    sliding_window: int = 0
    index_share_for_mtp_iteration: bool = False
    block_size: int = 1
    markov_rank: int = 0
    confidence_enabled: bool = False
    confidence_executes: bool = False
    confidence_input_width: int = 0
    target_shared_embedding: bool = False
    target_shared_lm_head: bool = False
    base_logits: bool = False
    markov_replicated: bool = True
    noncausal_query_block: bool = False
    pp_capability: tuple[int, ...] = DEFAULT_DRAFT_PP_STAGES
    vocab_size: int = 0
    mhc_mult: int = 0
    mhc_sinkhorn_iters: int = 0
    mhc_lowrank: int = 0
    mhc_final_collapse: str = ""
    activation_dtype: str = "bf16"
    input_projection_category: str = "dspark_input"
    layer_plans: LayerSequence[LayerPlan] = LayerSequence()
    execution_mode: str = "stack"
    independent_context: bool = False
    context_projection_mode: str = "none"
    dcp_sharded: bool = True
    input_application: str = "per_proposal"
    input_count: int = 1
    embedding_owned: bool = False
    embedding_count: int = 0
    output_head_owned: bool = False
    output_head_count: int = 0
    max_position_embeddings: int = 0
    is_synthetic: bool = False
    draft_provenance: str = REAL_CHECKPOINT_PROVENANCE
    source: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()

    block_scorer: Slot[DFlashScorer] = EMPTY_SLOT
    architecture: str = ""
    sliding_window_non_causal: bool = False
    sample_from_anchor: Slot[bool] = EMPTY_SLOT
    markov_head_type: str = ""
    confidence_head_with_markov: Slot[bool] = EMPTY_SLOT
    aux_hidden_state_layer_ids: tuple[int, ...] = ()
    kv_dtype: str = ""
    feature_projection_replicated: bool = False
    embedding_owned_on_pp: bool = False
    checkpoint_repo: str = ""
    target_hidden_size: int = 0


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class DraftSpec(_DraftSpecFields):
    """Optional MTP/DSpark/Eagle3 proposal, verification and Markov/confidence state."""

    def __init__(
        self,
        kind: str,
        layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        q_width: int,
        kv_width: int,
        attention_kind: str = "gqa",
        mla_variant: str = "latent_mla",
        kv_cache_elements: int = 0,
        input_mode: str = "concat",
        weight_category: str = "",
        qk_norm: bool = False,
        q_output_gate: bool = False,
        q_lora_rank: int = 0,
        kv_lora_rank: int = 0,
        qk_nope_head_dim: int = 0,
        qk_rope_head_dim: int = 0,
        v_head_dim: int = 0,
        o_lora_rank: int = 0,
        o_groups: int = 0,
        num_experts: int = 0,
        top_k: int = 0,
        expert_intermediate_size: int = 0,
        num_shared_experts: int = 0,
        target_layer_ids: tuple[int, ...] = (),
        draft_compress_ratios: tuple[int, ...] = (),
        sliding_window: int = 0,
        index_share_for_mtp_iteration: bool = False,
        block_size: int = 1,
        markov_rank: int = 0,
        confidence_enabled: bool = False,
        confidence_executes: bool = False,
        confidence_input_width: int = 0,
        target_shared_embedding: bool = False,
        target_shared_lm_head: bool = False,
        base_logits: bool = False,
        markov_replicated: bool = True,
        noncausal_query_block: bool = False,
        pp_capability: tuple[int, ...] = DEFAULT_DRAFT_PP_STAGES,
        vocab_size: int = 0,
        mhc_mult: int = 0,
        mhc_sinkhorn_iters: int = 0,
        mhc_lowrank: int = 0,
        mhc_final_collapse: str = "",
        activation_dtype: str = "bf16",
        input_projection_category: str = "dspark_input",
        layer_plans: Iterable[LayerPlan] = LayerSequence(),
        execution_mode: str = "stack",
        independent_context: bool = False,
        context_projection_mode: str = "none",
        dcp_sharded: bool = True,
        input_application: str = "per_proposal",
        input_count: int = 1,
        embedding_owned: bool = False,
        embedding_count: int = 0,
        output_head_owned: bool = False,
        output_head_count: int = 0,
        max_position_embeddings: int = 0,
        is_synthetic: bool = False,
        draft_provenance: str = REAL_CHECKPOINT_PROVENANCE,
        source: tuple[tuple[str, str], ...] = (),
        notes: tuple[str, ...] = (),
        block_scorer: Slot[DFlashScorer] = EMPTY_SLOT,
        architecture: str = "",
        sliding_window_non_causal: bool = False,
        sample_from_anchor: Slot[bool] = EMPTY_SLOT,
        markov_head_type: str = "",
        confidence_head_with_markov: Slot[bool] = EMPTY_SLOT,
        aux_hidden_state_layer_ids: tuple[int, ...] = (),
        kv_dtype: str | None = None,
        feature_projection_replicated: bool | None = None,
        embedding_owned_on_pp: bool | None = None,
        checkpoint_repo: str | None = None,
        target_hidden_size: int = 0,
    ) -> None:
        """[Cohesive-Pipeline] Validate draft provenance and bind the frozen draft geometry."""
        if not isinstance(is_synthetic, bool):
            raise ModelingError("catalog_draft_is_synthetic_invalid")
        if not isinstance(draft_provenance, str) or not draft_provenance.strip():
            raise ModelingError("catalog_draft_provenance_required")
        prov = draft_provenance.strip()
        if is_synthetic:
            if prov != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError(f"catalog_draft_synthetic_provenance_invalid:{prov!r}")
            if kind != "eagle3":
                raise ModelingError(f"catalog_draft_synthetic_requires_eagle3:{kind!r}")
            if attention_kind != "gqa":
                raise ModelingError(f"catalog_draft_synthetic_requires_gqa:{attention_kind!r}")
            if execution_mode != "eagle3_serial":
                raise ModelingError(f"catalog_draft_synthetic_requires_eagle3_serial:{execution_mode!r}")
        elif prov == SYNTHETIC_EAGLE3_GQA_PROVENANCE:
            raise ModelingError("catalog_draft_real_cannot_claim_synthetic_provenance")
        source_entries = source
        if not is_synthetic and ("kind", "explicit_synthetic_gqa_mtp") in source_entries:
            raise ModelingError("catalog_draft_synthetic_source_requires_synthetic_flag")
        if attention_kind == "gqa" and not kv_cache_elements and num_kv_heads > 0 and head_dim > 0 and independent_context:
            kv_cache_elements = 2 * num_kv_heads * head_dim
        legacy = dict(source_entries)
        if context_projection_mode == "none" and "context_projection_mode" in legacy:
            context_projection_mode = legacy["context_projection_mode"]
        _DraftSpecFields.__init__(
            self,
            kind=kind,
            layers=layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_width=q_width,
            kv_width=kv_width,
            attention_kind=attention_kind,
            mla_variant=mla_variant,
            kv_cache_elements=kv_cache_elements,
            input_mode=input_mode,
            weight_category=weight_category,
            qk_norm=qk_norm,
            q_output_gate=q_output_gate,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            o_lora_rank=o_lora_rank,
            o_groups=o_groups,
            num_experts=num_experts,
            top_k=top_k,
            expert_intermediate_size=expert_intermediate_size,
            num_shared_experts=num_shared_experts,
            target_layer_ids=tuple(int(value) for value in target_layer_ids),
            draft_compress_ratios=tuple(int(value) for value in draft_compress_ratios),
            sliding_window=sliding_window,
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
            block_size=block_size,
            markov_rank=markov_rank,
            confidence_enabled=confidence_enabled,
            confidence_executes=confidence_executes,
            confidence_input_width=confidence_input_width,
            target_shared_embedding=target_shared_embedding,
            target_shared_lm_head=target_shared_lm_head,
            base_logits=base_logits,
            markov_replicated=markov_replicated,
            noncausal_query_block=noncausal_query_block,
            pp_capability=tuple(int(value) for value in pp_capability),
            vocab_size=vocab_size,
            mhc_mult=mhc_mult,
            mhc_sinkhorn_iters=mhc_sinkhorn_iters,
            mhc_lowrank=mhc_lowrank,
            mhc_final_collapse=mhc_final_collapse,
            activation_dtype=activation_dtype,
            input_projection_category=input_projection_category,
            layer_plans=LayerSequence.from_layers(layer_plans),
            execution_mode=execution_mode,
            independent_context=independent_context,
            context_projection_mode=context_projection_mode,
            dcp_sharded=dcp_sharded,
            input_application=input_application,
            input_count=input_count,
            embedding_owned=embedding_owned,
            embedding_count=embedding_count,
            output_head_owned=output_head_owned,
            output_head_count=output_head_count,
            max_position_embeddings=max_position_embeddings,
            is_synthetic=is_synthetic,
            draft_provenance=prov,
            source=source_entries,
            notes=tuple(str(note) for note in notes),
            block_scorer=block_scorer,
            architecture=architecture,
            sliding_window_non_causal=sliding_window_non_causal,
            sample_from_anchor=sample_from_anchor,
            markov_head_type=markov_head_type,
            confidence_head_with_markov=confidence_head_with_markov,
            aux_hidden_state_layer_ids=tuple(aux_hidden_state_layer_ids),
            kv_dtype=(legacy.get("kv_dtype") or "") if kv_dtype is None else kv_dtype,
            feature_projection_replicated=(
                legacy.get("feature_projection") == "replicated"
                if feature_projection_replicated is None else feature_projection_replicated
            ),
            embedding_owned_on_pp=(
                legacy.get("embedding_owned_on_pp") == "true" if embedding_owned_on_pp is None else embedding_owned_on_pp
            ),
            checkpoint_repo=(legacy.get("checkpoint_repo") or "") if checkpoint_repo is None else checkpoint_repo,
            target_hidden_size=target_hidden_size,
        )

    @property
    def causal(self) -> bool:
        return not (self.noncausal_query_block or self.sliding_window_non_causal)

    @property
    def enable_confidence_head(self) -> bool:
        return self.confidence_enabled

    @property
    def scorer_variant(self) -> str:
        return self.block_scorer.value.variant if self.block_scorer.present else ""

    def _companion_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **({"architecture": encode(self.architecture)} if self.architecture else {}),
            **({"sliding_window_non_causal": True} if self.sliding_window_non_causal else {}),
            **({"sample_from_anchor": encode(self.sample_from_anchor)} if self.sample_from_anchor.present else {}),
            **({"markov_head_type": encode(self.markov_head_type)} if self.markov_head_type else {}),
            **({"confidence_head_with_markov": encode(self.confidence_head_with_markov)}
               if self.confidence_head_with_markov.present else {}),
            **({"aux_hidden_state_layer_ids": encode(self.aux_hidden_state_layer_ids)}
               if self.aux_hidden_state_layer_ids else {}),
            **({"kv_dtype": encode(self.kv_dtype)} if self.kv_dtype else {}),
            **({"feature_projection_replicated": True} if self.feature_projection_replicated else {}),
            **({"embedding_owned_on_pp": True} if self.embedding_owned_on_pp else {}),
            **({"checkpoint_repo": encode(self.checkpoint_repo)} if self.checkpoint_repo else {}),
            **({"target_hidden_size": encode(self.target_hidden_size)} if self.target_hidden_size else {}),
        }

    @property
    def input_width(self) -> int:
        if (
            self.target_layer_ids
            and (
                self.kind in {"dspark", "mtp_dspark", "standalone_draft", "eagle3"}
                or self.input_mode == "projected_concat"
                or self.execution_mode == "block_dspark"
            )
        ):
            return len(self.target_layer_ids) * (self.target_hidden_size or self.hidden_size)
        return int(2 * self.hidden_size)

    @property
    def proposal_tokens(self) -> int:
        return int(self.block_size if self.kind in {"dspark", "mtp_dspark", "standalone_draft"} else 1)

    @property
    def verify_tokens(self) -> int:
        return int(self.block_size if self.kind in {"dspark", "mtp_dspark", "standalone_draft"} else 1)

    def validate(self) -> None:
        if self.sliding_window < 0 or self.target_hidden_size < 0:
            raise ModelingError("catalog_draft_context_geometry_invalid")
        for name, value in (
            ("layers", self.layers),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_heads", self.num_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
        ):
            if int(value) <= 0:
                raise ModelingError(f"catalog_draft_field_invalid:{name}")
        if self.q_width <= 0 or self.kv_width <= 0:
            raise ModelingError("catalog_draft_projection_width_invalid")
        if self.num_experts and self.top_k <= 0:
            raise ModelingError("catalog_draft_topk_missing")
        if self.kind in {"dspark", "mtp_dspark", "standalone_draft"} and self.block_size <= 0:
            raise ModelingError("catalog_dspark_block_missing")
        if self.kind in {"dspark", "mtp_dspark", "standalone_draft"} and self.markov_rank <= 0:
            raise ModelingError("catalog_dspark_markov_missing")
        if self.execution_mode not in ALLOWED_EXECUTION_MODES:
            raise ModelingError(f"catalog_draft_execution_mode_invalid:{self.execution_mode}")
        if self.execution_mode == "cyclic_nextn" and not self.layer_plans:
            raise ModelingError("catalog_draft_cyclic_nextn_requires_layer_plans")
        if self.context_projection_mode not in ALLOWED_CONTEXT_PROJECTION_MODES:
            raise ModelingError(
                f"catalog_draft_context_projection_mode_invalid:{self.context_projection_mode}"
            )
        if not isinstance(self.independent_context, bool):
            raise ModelingError("catalog_draft_independent_context_invalid")
        if self.context_projection_mode == "shared_compressed_kv" and self.independent_context:
            raise ModelingError("catalog_draft_shared_compressed_kv_requires_target_context")
        if not isinstance(self.dcp_sharded, bool):
            raise ModelingError("catalog_draft_dcp_sharded_invalid")
        if isinstance(self.max_position_embeddings, bool) or int(self.max_position_embeddings) < 0:
            raise ModelingError("catalog_draft_max_position_embeddings_invalid")
        if self.confidence_enabled:
            allowed = {0, self.hidden_size, self.hidden_size + self.markov_rank}
            if self.confidence_input_width not in allowed:
                raise ModelingError(
                    f"catalog_dspark_confidence_width_invalid:{self.confidence_input_width}not_in:{sorted(allowed)}"
                )

    def to_dict(self) -> JsonObject:
        return {
            **self._companion_fields(project_json),
            "kind": self.kind,
            "layers": self.layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "attention_kind": self.attention_kind,
            "mla_variant": self.mla_variant,
            "kv_cache_elements": self.kv_cache_elements,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "q_width": self.q_width,
            "kv_width": self.kv_width,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "o_lora_rank": self.o_lora_rank,
            "o_groups": self.o_groups,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "expert_intermediate_size": self.expert_intermediate_size,
            "num_shared_experts": self.num_shared_experts,
            "target_layer_ids": list(self.target_layer_ids),
            "draft_compress_ratios": list(self.draft_compress_ratios),
            "sliding_window": self.sliding_window,
            "index_share_for_mtp_iteration": self.index_share_for_mtp_iteration,
            "block_size": self.block_size,
            "markov_rank": self.markov_rank,
            "confidence_enabled": self.confidence_enabled,
            "confidence_executes": self.confidence_executes,
            "confidence_input_width": self.confidence_input_width,
            "target_shared_embedding": self.target_shared_embedding,
            "target_shared_lm_head": self.target_shared_lm_head,
            "base_logits": self.base_logits,
            "markov_replicated": self.markov_replicated,
            "noncausal_query_block": self.noncausal_query_block,
            "pp_capability": list(self.pp_capability),
            "input_width": self.input_width,
            "proposal_tokens": self.proposal_tokens,
            "vocab_size": self.vocab_size,
            "mhc_mult": self.mhc_mult,
            "mhc_sinkhorn_iters": self.mhc_sinkhorn_iters,
            "mhc_lowrank": self.mhc_lowrank,
            **({"mhc_final_collapse": self.mhc_final_collapse} if self.mhc_final_collapse else {}),
            "activation_dtype": self.activation_dtype,
            "input_mode": self.input_mode,
            "weight_category": self.weight_category,
            "qk_norm": self.qk_norm,
            "q_output_gate": self.q_output_gate,
            "input_projection_category": self.input_projection_category,
            "layer_plans": [plan.to_dict() for plan in self.layer_plans],
            "execution_mode": self.execution_mode,
            "independent_context": self.independent_context,
            "context_projection_mode": self.context_projection_mode,
            "dcp_sharded": self.dcp_sharded,
            "input_application": self.input_application,
            "input_count": self.input_count,
            "embedding_owned": self.embedding_owned,
            "embedding_count": self.embedding_count,
            "output_head_owned": self.output_head_owned,
            "output_head_count": self.output_head_count,
            "max_position_embeddings": self.max_position_embeddings,
            "is_synthetic": self.is_synthetic,
            "draft_provenance": self.draft_provenance,
            "source": dict(self.source),
            "notes": list(self.notes),
            **({"block_scorer": self.block_scorer.value.canonical_fields(project_json)} if self.block_scorer.present else {}),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_dtype": encode(self.activation_dtype),
            "architecture": encode(self.architecture),
            "attention_kind": encode(self.attention_kind),
            "aux_hidden_state_layer_ids": encode(self.aux_hidden_state_layer_ids),
            "base_logits": encode(self.base_logits),
            "block_scorer": encode(self.block_scorer),
            "block_size": encode(self.block_size),
            "checkpoint_repo": encode(self.checkpoint_repo),
            "confidence_enabled": encode(self.confidence_enabled),
            "confidence_executes": encode(self.confidence_executes),
            "confidence_head_with_markov": encode(self.confidence_head_with_markov),
            "confidence_input_width": encode(self.confidence_input_width),
            "context_projection_mode": encode(self.context_projection_mode),
            "dcp_sharded": encode(self.dcp_sharded),
            "draft_compress_ratios": encode(self.draft_compress_ratios),
            "draft_provenance": encode(self.draft_provenance),
            "embedding_count": encode(self.embedding_count),
            "embedding_owned": encode(self.embedding_owned),
            "embedding_owned_on_pp": encode(self.embedding_owned_on_pp),
            "execution_mode": encode(self.execution_mode),
            "expert_intermediate_size": encode(self.expert_intermediate_size),
            "feature_projection_replicated": encode(self.feature_projection_replicated),
            "head_dim": encode(self.head_dim),
            "hidden_size": encode(self.hidden_size),
            "independent_context": encode(self.independent_context),
            "index_share_for_mtp_iteration": encode(self.index_share_for_mtp_iteration),
            "input_application": encode(self.input_application),
            "input_count": encode(self.input_count),
            "input_mode": encode(self.input_mode),
            "input_projection_category": encode(self.input_projection_category),
            "intermediate_size": encode(self.intermediate_size),
            "is_synthetic": encode(self.is_synthetic),
            "kind": encode(self.kind),
            "kv_cache_elements": encode(self.kv_cache_elements),
            "kv_dtype": encode(self.kv_dtype),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "kv_width": encode(self.kv_width),
            "layer_plans": encode(self.layer_plans.layers),
            "layers": encode(self.layers),
            "markov_head_type": encode(self.markov_head_type),
            "markov_rank": encode(self.markov_rank),
            "markov_replicated": encode(self.markov_replicated),
            "max_position_embeddings": encode(self.max_position_embeddings),
            "mhc_final_collapse": encode(self.mhc_final_collapse),
            "mhc_lowrank": encode(self.mhc_lowrank),
            "mhc_mult": encode(self.mhc_mult),
            "mhc_sinkhorn_iters": encode(self.mhc_sinkhorn_iters),
            "mla_variant": encode(self.mla_variant),
            "noncausal_query_block": encode(self.noncausal_query_block),
            "notes": encode(self.notes),
            "num_experts": encode(self.num_experts),
            "num_heads": encode(self.num_heads),
            "num_kv_heads": encode(self.num_kv_heads),
            "num_shared_experts": encode(self.num_shared_experts),
            "o_groups": encode(self.o_groups),
            "o_lora_rank": encode(self.o_lora_rank),
            "output_head_count": encode(self.output_head_count),
            "output_head_owned": encode(self.output_head_owned),
            "pp_capability": encode(self.pp_capability),
            "q_lora_rank": encode(self.q_lora_rank),
            "q_output_gate": encode(self.q_output_gate),
            "q_width": encode(self.q_width),
            "qk_nope_head_dim": encode(self.qk_nope_head_dim),
            "qk_norm": encode(self.qk_norm),
            "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "sample_from_anchor": encode(self.sample_from_anchor),
            "sliding_window": encode(self.sliding_window),
            "sliding_window_non_causal": encode(self.sliding_window_non_causal),
            "source": encode(self.source),
            "target_hidden_size": encode(self.target_hidden_size),
            "target_layer_ids": encode(self.target_layer_ids),
            "target_shared_embedding": encode(self.target_shared_embedding),
            "target_shared_lm_head": encode(self.target_shared_lm_head),
            "top_k": encode(self.top_k),
            "v_head_dim": encode(self.v_head_dim),
            "vocab_size": encode(self.vocab_size),
            "weight_category": encode(self.weight_category),
        }


def _thaw_override_value(value: FrozenJsonValue) -> JsonValue:
    if isinstance(value, Mapping):
        return {key: _thaw_override_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {
                item[0]: _thaw_override_value(item[1])
                for item in value if isinstance(item, tuple) and isinstance(item[0], str)
            }
        return list(map(_thaw_override_value, value))
    return value


def _norm_formats(raw: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    parsed: list[tuple[str, str]] = []
    for role, fmt in raw:
        if role not in _NORM_ROLES:
            raise ModelingError("quant_norm_role_unsupported:" + role)
        canonical = _NORM_FORMATS.get(fmt.strip().lower())
        if canonical is None:
            raise ModelingError("quant_norm_format_unsupported:" + fmt)
        parsed.append((role, canonical))
    return tuple(sorted(parsed))


@dataclass(frozen=True, slots=True)
class _QuantSpecFields:
    name: str
    weight_format: str = "bf16"
    activation_format: str = ""
    expert_weight_format: str = "bf16"
    weight_block: tuple[int, int] = (0, 0)
    expert_block: int = MX_SCALE_GROUP_SIZE
    scale_format: str = "fp32"
    scale_bytes: float = _FP32_SCALE_BYTES
    kv_dtype: str = "bf16"
    index_dtype: str = "int8"
    index_scale_dtype: str = "fp16"
    exclusions: tuple[str, ...] = ()
    engram_table_mode: str = "device_bf16"
    source: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()
    activation_group_size: int = 0
    activation_scale_format: str = ""
    activation_scale_pack: int = 1
    category_overrides: tuple[tuple[str, OverrideFields], ...] = ()
    native_format: str = "bf16"
    int8_weight_metadata: str = "scale_offset"
    runtime_weight_scale_format: str = ""
    runtime_weight_scale_bytes: float = 0.0
    runtime_activation_scale_format: str = ""
    runtime_int8_weight_metadata: str = ""
    output_format: str = ""
    norm_storage: tuple[tuple[str, str], ...] = ()
    norm_runtime: tuple[tuple[str, str], ...] = ()
    layer_quant_overrides: OverrideFields = ()
    weight_symmetric: bool = True
    expert_quant_count: int = 0
    expert_quant_overrides: ExpertOverrides = ()
    explicit_weight_categories: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class QuantSpec(_QuantSpecFields):
    """Explicit representation plan; never a single global activation dtype."""

    def __init__(
        self,
        name: str,
        weight_format: str = "bf16",
        activation_format: str = "",
        expert_weight_format: str = "bf16",
        weight_block: tuple[int, int] = (0, 0),
        expert_block: int = MX_SCALE_GROUP_SIZE,
        scale_format: str = "fp32",
        scale_bytes: float = _FP32_SCALE_BYTES,
        kv_dtype: str = "bf16",
        index_dtype: str = "int8",
        index_scale_dtype: str = "fp16",
        exclusions: tuple[str, ...] = (),
        engram_table_mode: str = "device_bf16",
        source: tuple[tuple[str, str], ...] = (),
        notes: tuple[str, ...] = (),
        activation_group_size: int = 0,
        activation_scale_format: str = "",
        activation_scale_pack: int = 1,
        category_overrides: tuple[tuple[str, OverrideFields], ...] = (),
        native_format: str = "bf16",
        int8_weight_metadata: str = "scale_offset",
        runtime_weight_scale_format: str = "",
        runtime_weight_scale_bytes: float = 0.0,
        runtime_activation_scale_format: str = "",
        runtime_int8_weight_metadata: str = "",
        output_format: str = "",
        norm_storage: tuple[tuple[str, str], ...] = (),
        norm_runtime: tuple[tuple[str, str], ...] = (),
        layer_quant_overrides: OverrideFields = (),
        weight_symmetric: bool = True,
        expert_quant_count: int = 0,
        expert_quant_overrides: ExpertOverrides | JsonValue = (),
        explicit_weight_categories: tuple[str, ...] = (),
    ) -> None:
        if not activation_format:
            wf = str(weight_format or "").strip().lower()
            activation_format = (
                "int8" if wf in {"int8", "w8a8"}
                else _text(native_format, "quant_native_format_required_for_activation")
            )
        expert_quant_count = int(expert_quant_count)
        if expert_quant_count < 0:
            raise ModelingError("quant_expert_count_invalid")
        if int8_weight_metadata not in {"scale_only", "scale_offset"}:
            raise ModelingError("int8_weight_metadata_requires_scale_only_or_scale_offset")
        if runtime_int8_weight_metadata not in {"", "scale_only", "scale_offset"}:
            raise ModelingError("runtime_int8_weight_metadata_requires_scale_only_or_scale_offset")
        if runtime_weight_scale_bytes < 0:
            raise ModelingError("runtime_weight_scale_bytes_requires_nonnegative")
        if runtime_weight_scale_format and not runtime_weight_scale_bytes:
            raise ModelingError("runtime_weight_scale_bytes_required_with_format")
        if output_format and output_format not in {
            "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
            "int8", "fp8", "fp8_e4m3", "fp8_e5m2",
        }:
            raise ModelingError("quant_output_format_unsupported:" + output_format)
        normalized = tuple(sorted(
            (str(category), _normalize_override_fields(project_json(raw), _CATEGORY_OVERRIDE_ALLOWED))
            for category, raw in category_overrides
        ))
        storage = _norm_formats(norm_storage)
        norm_override = next((fields for category, fields in normalized if category == "norm"), ())
        if norm_override:
            stored = _NORM_FORMATS.get(next((str(value).strip().lower() for key, value in norm_override if key == "weight_format"), ""))
            if stored is not None:
                if not storage:
                    storage = (("norm", stored),)
                normalized = tuple((category, fields) for category, fields in normalized if category != "norm")
        _QuantSpecFields.__init__(
            self,
            name=name,
            weight_format=weight_format,
            activation_format=activation_format,
            expert_weight_format=expert_weight_format,
            weight_block=_weight_block(normalize_json(weight_block)),
            expert_block=expert_block,
            scale_format=scale_format,
            scale_bytes=scale_bytes,
            kv_dtype=kv_dtype,
            index_dtype=index_dtype,
            index_scale_dtype=index_scale_dtype,
            exclusions=tuple(exclusions),
            engram_table_mode=engram_table_mode,
            source=source,
            notes=tuple(notes),
            activation_group_size=activation_group_size,
            activation_scale_format=activation_scale_format,
            activation_scale_pack=activation_scale_pack,
            category_overrides=normalized,
            native_format=native_format,
            int8_weight_metadata=int8_weight_metadata,
            runtime_weight_scale_format=runtime_weight_scale_format,
            runtime_weight_scale_bytes=runtime_weight_scale_bytes,
            runtime_activation_scale_format=runtime_activation_scale_format,
            runtime_int8_weight_metadata=runtime_int8_weight_metadata,
            output_format=output_format,
            norm_storage=storage,
            norm_runtime=_norm_formats(norm_runtime),
            layer_quant_overrides=layer_quant_overrides,
            weight_symmetric=weight_symmetric,
            expert_quant_count=expert_quant_count,
            expert_quant_overrides=_normalize_expert_quant_overrides(project_json(expert_quant_overrides), expert_quant_count),
            explicit_weight_categories=tuple(explicit_weight_categories),
        )

    def layer_quant_overrides_dict(self) -> JsonObject:
        """Return the wire representation of per-layer quant overrides."""
        return {key: _thaw_override_value(value) for key, value in self.layer_quant_overrides}


    def for_category(self, category: str) -> QuantSpec:
        """Resolve family defaults then progressively more specific roles."""
        if not self.category_overrides:
            return self
        try:
            hash(self)
        except TypeError:
            resolve = _resolve_quant_category
        else:
            resolve = _cached_quant_category
        return resolve(self, str(category))

    def for_expert(self, expert_id: int) -> QuantSpec:
        """Resolve representation for one specific routed expert ID."""
        if not self.expert_quant_overrides:
            return self
        idx = int(expert_id)
        base = replace(self, expert_quant_overrides=(), expert_quant_count=0)
        for indices, fields in self.expert_quant_overrides:
            if idx in indices:
                return _apply_override_fields(base, fields)
        return base

    _MX_METHODS = frozenset({"mx_fp8", "mx_fp4"})
    _FOUR_BIT_WEIGHT_FORMATS = frozenset({
        "mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1",
        "int4", "int4_weight", "w4a8",
    })

    def linear_method(self, category: str) -> str:
        """Authoritative runtime linear method for one resolved role."""
        resolved = self.for_category(category)
        wf = str(resolved.format_for(category) or "").lower().replace("-", "_")
        if wf in _HIGH_PRECISION_WEIGHT_FORMATS:
            return "dense"
        af = str(resolved.activation_format or "").lower().replace("-", "_")
        sf = str(resolved.scale_format or "").lower().replace("-", "_")
        block = resolved.weight_block
        group = int(block[1] if isinstance(block, (tuple, list)) and len(block) > 1 else 0)
        exp_group = int(resolved.expert_block or 0)
        mx_scale_fmt = sf in {"fp8_e8m0", "ue8m0"}
        act_mx_group = int(resolved.activation_group_size or 0) == MX_SCALE_GROUP_SIZE
        if mx_scale_fmt and (group == MX_SCALE_GROUP_SIZE or exp_group == MX_SCALE_GROUP_SIZE) and wf in {
                "mxfp4", "mx_fp4", "mxfp4_e2m1", "fp4", "fp4_e2m1"}:
            return "mx_fp4"
        if mx_scale_fmt and group == MX_SCALE_GROUP_SIZE and act_mx_group and wf in {
                "mxfp8", "mx_fp8", "mxfp8_e4m3", "fp8_e4m3", "fp8_e5m2"} and af in {
                "mxfp8", "mx_fp8", "mxfp8_e4m3", "fp8_e4m3", "fp8_e5m2"}:
            return "mx_fp8"
        if wf in {"int4", "w4a8", "int4_weight"}:
            return "w4a8" if af == "int8" else "w4a16"
        if wf == "w8a8":
            return "w8a8"
        if wf == "int8":
            return "w8a8" if af == "int8" else "w8a16"
        if af == "int8":
            return "w8a8"
        return "fp8" if wf in {"fp8", "fp8_e4m3", "fp8_e5m2"} else "dense"

    def output_format_for(self, category: str, default: str = "", *, prequant: str = "") -> str:
        resolved = self.for_category(category)
        if resolved.output_format:
            return resolved.output_format
        if resolved.linear_method(category) in self._MX_METHODS:
            return prequant or resolved.native_format or default
        if str(resolved.format_for(category)).lower() in self._FOUR_BIT_WEIGHT_FORMATS:
            return prequant or resolved.native_format or default
        return default

    def format_for(self, category: str, *, source: bool = False, expert_id: Slot[int] = EMPTY_SLOT) -> str:
        cat = str(category)
        resolved = self.for_category(cat)
        if resolved is not self:
            return resolved.format_for(cat, source=source, expert_id=expert_id)
        family = cat.split(".", 1)[0]
        expert = expert_id
        if expert.present and self.expert_quant_overrides and family in _EXPERT_CATEGORIES:
            return self.for_expert(expert.value).format_for(cat, source=source)
        if source and family == "norm" and self.norm_gamma_declared("norm"):
            return self.norm_gamma_format("norm", source=True)
        if family in _FP32_CATEGORIES:
            return "fp32"
        if family in {"conv_weight_bf16", "linear_param_bf16"}:
            return "bf16"
        if cat in self.exclusions or family in self.exclusions:
            return self.native_format
        if cat == "mla_absorb":
            return self.format_for("mla", source=source)
        if (
            family in _BF16_CATEGORIES
            and cat not in self.explicit_weight_categories
            and family not in self.explicit_weight_categories
        ):
            return self.native_format
        if family in _EXPERT_CATEGORIES:
            return self.expert_weight_format
        if family in _SHARED_CATEGORIES:
            return "bf16" if self.weight_format == "bf16" else self.weight_format
        if family in _FP8_CATEGORIES:
            return self.weight_format
        if family == "engram_table":
            return self.engram_table_format
        if family == "norm_f32":
            return "fp32"
        return self.weight_format if self.weight_format != "bf16" else "bf16"

    def source_format_for(self, category: str, *, expert_id: Slot[int] = EMPTY_SLOT) -> str:
        """Checkpoint representation before an explicit runtime conversion."""
        cat = str(category)
        resolved = self.for_category(cat)
        if resolved is not self:
            return resolved.source_format_for(cat, expert_id=expert_id)
        expert = expert_id
        if expert.present and self.expert_quant_overrides and cat.split(".", 1)[0] in _EXPERT_CATEGORIES:
            return self.for_expert(expert.value).source_format_for(category)
        if cat == "norm" and self.norm_gamma_declared("norm"):
            return self.norm_gamma_format("norm", source=True)
        if cat in {"compressor_fp32_runtime", "compressor_bf16_runtime"}:
            return "bf16"
        if cat == "engram_table":
            return "fp8_e4m3" if self.weight_format != "bf16" else "bf16"
        if cat == "dspark_input":
            return self.weight_format if self.weight_format != "bf16" else "bf16"
        return self.format_for(cat, source=True)

    def norm_gamma_declared(self, role: str = "norm") -> bool:
        role = str(role)
        storage, runtime = dict(self.norm_storage), dict(self.norm_runtime)
        if role in storage or role in runtime:
            return True
        return role in _NORM_GENERIC_ROLES and ("norm" in storage or "norm" in runtime)

    def norm_gamma_format(self, role: str = "norm", *, source: bool = False) -> str:
        role = str(role)
        table = dict(self.norm_storage if source else self.norm_runtime)
        if role in table:
            return table[role]
        if role in _NORM_GENERIC_ROLES and "norm" in table:
            return table["norm"]
        return _text(self.native_format, f"quant_native_format_required_for_norm:{role}")

    def norm_gamma_bytes(self, width: int, role: str = "norm", *, source: bool = False) -> float:
        return float(int(width)) * float(dtype_bytes(self.norm_gamma_format(role, source=source)))

    def execution_weight_scale_format(self) -> str:
        return self.runtime_weight_scale_format or self.scale_format

    def execution_weight_scale_bytes(self) -> float:
        return self.runtime_weight_scale_bytes or self.scale_bytes

    def execution_activation_scale_format(self, dtype: str = "") -> str:
        if self.runtime_activation_scale_format:
            return self.runtime_activation_scale_format
        act = str(dtype or self.activation_format or "").lower()
        if act == "int8":
            if str(self.activation_format or "").lower() == "int8" and self.activation_scale_format:
                return self.activation_scale_format
            return "fp32"
        if self.activation_scale_format:
            return self.activation_scale_format
        if str(self.weight_format or "").lower() in {
                "int8", "w8a8", "int4", "w4a8"}:
            return "fp32"
        return self.scale_format

    def execution_int8_weight_metadata(self) -> str:
        return self.runtime_int8_weight_metadata or self.int8_weight_metadata

    def expert_subset_bytes(
        self,
        rows: int,
        cols: int,
        category: str,
        expert_ids: Sequence[int],
        *,
        source: bool = False,
        include_scales: bool = True,
    ) -> float:
        """Exact byte sum across concrete routed ``expert_ids`` (e.g. one EP rank)."""
        resolved = self.for_category(category)
        if resolved is not self:
            return resolved.expert_subset_bytes(
                rows, cols, category, expert_ids, source=source, include_scales=include_scales,
            )
        method = QuantSpec.matrix_bytes if include_scales else QuantSpec.matrix_payload_bytes
        if not self.expert_quant_overrides or str(category).split(".", 1)[0] not in _EXPERT_CATEGORIES:
            return float(len(expert_ids)) * method(self, rows, cols, category, source=source)
        return float(sum(
            method(self, rows, cols, category, source=source, expert_id=Slot.of(int(eid)))
            for eid in expert_ids
        ))

    def _expert_weighted_bytes(
        self,
        rows: int,
        cols: int,
        category: str,
        *,
        source: bool,
        include_scales: bool,
        expert_id: Slot[int],
    ) -> float:
        method = QuantSpec.matrix_bytes if include_scales else QuantSpec.matrix_payload_bytes
        expert = expert_id
        if expert.present:
            return method(self.for_expert(expert.value), rows, cols, category, source=source)
        base = replace(self, expert_quant_overrides=(), expert_quant_count=0)
        covered = 0
        weighted_total = 0.0
        for indices, fields in self.expert_quant_overrides:
            count = len(indices)
            covered += count
            expert_spec = _apply_override_fields(base, fields)
            weighted_total += count * method(expert_spec, rows, cols, category, source=source)
        total_experts = max(int(self.expert_quant_count or 0), covered)
        if total_experts > covered:
            weighted_total += (total_experts - covered) * method(base, rows, cols, category, source=source)
        return weighted_total / float(total_experts)

    def matrix_payload_bytes(
        self, rows: int, cols: int, category: str, *, source: bool = False,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> float:
        """Packed payload bytes only (scales/zero-points excluded)."""
        resolved = self.for_category(category)
        if resolved is not self:
            return resolved.matrix_payload_bytes(rows, cols, category, source=source, expert_id=expert_id)
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0:
            raise ModelingError(f"catalog_weight_shape_invalid:{category}:{rows}x{cols}")
        if self.expert_quant_overrides and str(category).split(".", 1)[0] in _EXPERT_CATEGORIES:
            return self._expert_weighted_bytes(
                rows, cols, category, source=source, include_scales=False, expert_id=expert_id,
            )
        fmt = self.source_format_for(category) if source else self.format_for(category)
        if str(category) == "engram_table":
            mode = "host_fp8_e8m0" if source else self.engram_table_mode
            return float(rows * cols * (2 if mode == "device_bf16" else 1))
        if fmt in {"bf16", "bfloat16", "fp16", "float16"}:
            return float(rows * cols * 2)
        if fmt in {"fp32", "float32"}:
            return float(rows * cols * _FP32_ELEMENT_BYTES)
        if fmt in {"fp8", "fp8_e4m3", "fp8_e5m2", "int8", "w8a8"}:
            return float(rows * cols)
        if fmt in {"mxfp4", "fp4", "fp4_e2m1", "int4", "w4a8", "w4a16"}:
            return float(rows * _ceil_div(cols, 2))
        raise ModelingError(f"catalog_weight_format_unsupported:{fmt}")

    def matrix_bytes(
        self, rows: int, cols: int, category: str, *, source: bool = False,
        expert_id: Slot[int] = EMPTY_SLOT,
    ) -> float:
        resolved = self.for_category(category)
        if resolved is not self:
            return resolved.matrix_bytes(rows, cols, category, source=source, expert_id=expert_id)
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0:
            raise ModelingError(f"catalog_weight_shape_invalid:{category}:{rows}x{cols}")
        if self.expert_quant_overrides and str(category).split(".", 1)[0] in _EXPERT_CATEGORIES:
            return self._expert_weighted_bytes(
                rows, cols, category, source=source, include_scales=True, expert_id=expert_id,
            )
        fmt = self.source_format_for(category) if source else self.format_for(category)
        scale_bytes = self.scale_bytes if source else self.execution_weight_scale_bytes()
        metadata_columns = (1 if self.int8_weight_metadata == "scale_only" else 2) if source else (
            1 if self.execution_int8_weight_metadata() == "scale_only" else 2)
        if str(category) == "engram_table":
            mode = "host_fp8_e8m0" if source else self.engram_table_mode
            if mode == "device_bf16":
                return float(rows * cols * 2)
            if mode == "device_int8_fp32":
                return float(rows * cols + rows * _ceil_div(cols, MX_SCALE_GROUP_SIZE) * _FP32_ELEMENT_BYTES)
            if mode in {"host_fp8_e8m0", "source_fp8_e8m0"}:
                return float(rows * cols + rows * _ceil_div(cols, MX_SCALE_GROUP_SIZE))
            raise ModelingError(f"catalog_engram_table_mode_unsupported:{mode}")
        if fmt in {"bf16", "bfloat16", "fp16", "float16"}:
            return float(rows * cols * 2)
        if fmt in {"fp32", "float32"}:
            return float(rows * cols * _FP32_ELEMENT_BYTES)
        if fmt in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
            data = float(rows * cols)
            block_rows, block_cols = self.weight_block
            if block_rows <= 0 or block_cols <= 0:
                raise ModelingError("catalog_fp8_block_missing")
            scale_rows = _ceil_div(rows, block_rows)
            scale_cols = _ceil_div(cols, block_cols)
            return data + scale_rows * scale_cols * float(scale_bytes)
        if fmt in {"mxfp4", "fp4", "fp4_e2m1"}:
            group = max(1, int(self.expert_block))
            data = float(rows * _ceil_div(cols, 2))
            scales = float(rows * _ceil_div(cols, group))
            return data + scales
        if fmt in {"int4", "w4a8", "w4a16"}:
            group = max(1, int(self.expert_block))
            data = float(rows * _ceil_div(cols, 2))
            scale_count = rows if group <= 1 else rows * _ceil_div(cols, group)
            act_fmt = str(self.activation_format or "").strip().lower()
            is_w4a16_groupwise = (
                fmt in {"int4", "w4a16"}
                and act_fmt in {"bf16", "bfloat16", "fp16", "float16"}
                and group > 1
            )
            scale_tensors = (
                (1 if self.weight_symmetric else 2) if source else 2
            ) if is_w4a16_groupwise else 1
            return data + float(scale_tensors * scale_count) * float(scale_bytes)
        if str(category) == "shared_expert_payload":
            return float(rows * cols)
        if fmt in {"int8", "w8a8"}:
            act_fmt = str(self.activation_format or "").strip().lower()
            if fmt == "int8" and act_fmt in {"bf16", "bfloat16", "fp16", "float16"}:
                group = (
                    int(self.weight_block[1])
                    if (len(self.weight_block) > 1 and int(self.weight_block[1]) > 1)
                    else max(1, int(self.expert_block))
                )
                scale_count = rows if group <= 1 else rows * _ceil_div(cols, group)
                scale_tensors = (1 if self.weight_symmetric else 2) if source else metadata_columns
                return float(rows * cols) + float(scale_tensors * scale_count) * float(scale_bytes)
            return float(rows * cols + rows * float(scale_bytes) * metadata_columns)
        raise ModelingError(f"catalog_weight_format_unsupported:{fmt}")

    @property
    def engram_table_format(self) -> str:
        if self.engram_table_mode == "device_bf16":
            return "bf16"
        return "int8" if self.engram_table_mode == "device_int8_fp32" else "fp8_e4m3"

    def logical_parameters(self, rows: int, cols: int) -> int:
        return int(rows) * int(cols)

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "weight_format": self.weight_format, "native_format": self.native_format,
            "int8_weight_metadata": self.int8_weight_metadata, "activation_format": self.activation_format,
            "expert_weight_format": self.expert_weight_format, "weight_block": list(self.weight_block),
            "expert_block": self.expert_block, "scale_format": self.scale_format, "scale_bytes": self.scale_bytes,
            "kv_dtype": self.kv_dtype, "index_dtype": self.index_dtype, "index_scale_dtype": self.index_scale_dtype,
            "exclusions": list(self.exclusions), "engram_table_mode": self.engram_table_mode,
            "activation_group_size": self.activation_group_size, "activation_scale_format": self.activation_scale_format,
            "activation_scale_pack": self.activation_scale_pack, "runtime_weight_scale_format": self.runtime_weight_scale_format,
            "runtime_weight_scale_bytes": self.runtime_weight_scale_bytes,
            "runtime_activation_scale_format": self.runtime_activation_scale_format,
            "runtime_int8_weight_metadata": self.runtime_int8_weight_metadata, "output_format": self.output_format,
            "norm_storage": dict(self.norm_storage), "norm_runtime": dict(self.norm_runtime),
            "category_overrides": {cat: _serialize_category_fields(fields) for cat, fields in self.category_overrides},
            **({"layer_quant_overrides": self.layer_quant_overrides_dict()} if self.layer_quant_overrides else {}),
            **({"weight_symmetric": self.weight_symmetric} if not self.weight_symmetric else {}),
            **({"expert_quant_count": self.expert_quant_count} if self.expert_quant_count else {}),
            **({"expert_quant_overrides": _serialize_expert_quant_overrides(self.expert_quant_overrides)}
               if self.expert_quant_overrides else {}),
            "source": dict(self.source), "notes": list(self.notes),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_format": encode(self.activation_format),
            "activation_group_size": encode(self.activation_group_size),
            "activation_scale_format": encode(self.activation_scale_format),
            "activation_scale_pack": encode(self.activation_scale_pack),
            "category_overrides": encode(self.category_overrides),
            "engram_table_mode": encode(self.engram_table_mode),
            "exclusions": encode(self.exclusions),
            "expert_block": encode(self.expert_block),
            "expert_quant_count": encode(self.expert_quant_count),
            "expert_quant_overrides": encode(self.expert_quant_overrides),
            "expert_weight_format": encode(self.expert_weight_format),
            "explicit_weight_categories": encode(self.explicit_weight_categories),
            "index_dtype": encode(self.index_dtype),
            "index_scale_dtype": encode(self.index_scale_dtype),
            "int8_weight_metadata": encode(self.int8_weight_metadata),
            "kv_dtype": encode(self.kv_dtype),
            "layer_quant_overrides": encode(self.layer_quant_overrides),
            "name": encode(self.name),
            "native_format": encode(self.native_format),
            "norm_runtime": encode(self.norm_runtime),
            "norm_storage": encode(self.norm_storage),
            "notes": encode(self.notes),
            "output_format": encode(self.output_format),
            "runtime_activation_scale_format": encode(self.runtime_activation_scale_format),
            "runtime_int8_weight_metadata": encode(self.runtime_int8_weight_metadata),
            "runtime_weight_scale_bytes": encode(self.runtime_weight_scale_bytes),
            "runtime_weight_scale_format": encode(self.runtime_weight_scale_format),
            "scale_bytes": encode(self.scale_bytes),
            "scale_format": encode(self.scale_format),
            "source": encode(self.source),
            "weight_block": encode(self.weight_block),
            "weight_format": encode(self.weight_format),
            "weight_symmetric": encode(self.weight_symmetric),
        }


@dataclass(frozen=True, slots=True)
class _VisionSpecFields:
    kind: str
    layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    qkv_width: int
    patch_size: int
    in_channels: int = _RGB_INPUT_CHANNELS
    temporal_patch: int = 1
    merge_area: int = 1
    downsample_ratio: int = 1
    out_hidden_size: int = 0
    aligner_hidden_size: int = 0
    pos_embed_tokens: int = 0
    deepstack: bool = False
    deepstack_visual_indexes: tuple[int, ...] = ()
    gated_mlp: bool = False
    activation: str = "gelu"
    norm_type: str = "layernorm"
    norm_eps: float = 1e-6
    bias: bool = True
    image_token_id: int = 0
    video_token_id: int = 0
    source: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class VisionSpec(_VisionSpecFields):


    def __init__(
        self,
        kind: str,
        layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        qkv_width: int,
        patch_size: int,
        in_channels: int = _RGB_INPUT_CHANNELS,
        temporal_patch: int = 1,
        merge_area: int = 1,
        downsample_ratio: int = 1,
        out_hidden_size: int = 0,
        aligner_hidden_size: int = 0,
        pos_embed_tokens: int = 0,
        deepstack: bool = False,
        deepstack_visual_indexes: tuple[int, ...] = (),
        gated_mlp: bool = False,
        activation: str = "gelu",
        norm_type: str = "layernorm",
        norm_eps: float = 1e-6,
        bias: bool = True,
        image_token_id: int = 0,
        video_token_id: int = 0,
        source: tuple[tuple[str, str], ...] = (),
    ) -> None:
        indexes = tuple(int(index) for index in deepstack_visual_indexes)
        _VisionSpecFields.__init__(
            self,
            kind=kind,
            layers=layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            qkv_width=qkv_width,
            patch_size=patch_size,
            in_channels=in_channels,
            temporal_patch=temporal_patch,
            merge_area=merge_area,
            downsample_ratio=downsample_ratio,
            out_hidden_size=out_hidden_size,
            aligner_hidden_size=aligner_hidden_size,
            pos_embed_tokens=pos_embed_tokens,
            deepstack=deepstack or bool(indexes),
            deepstack_visual_indexes=indexes,
            gated_mlp=gated_mlp,
            activation=activation,
            norm_type=norm_type,
            norm_eps=norm_eps,
            bias=bias,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            source=source,
        )


    @property
    def patch_input_width(self) -> int:
        return int(self.in_channels * self.patch_size ** 2 * self.temporal_patch)

    @property
    def uses_replicated_patch_merger(self) -> bool:
        return not self.bias and self.norm_type == "layernorm" and not self.aligner_hidden_size

    @property
    def supports_pixel_normalization_lut(self) -> bool:
        return not self.bias and self.norm_type == "rmsnorm" and self.aligner_hidden_size > 0

    @property
    def aligner_input_width(self) -> int:
        return int(self.hidden_size * self.merge_area)

    @property
    def query_width(self) -> int:
        return self.qkv_width // _QKV_PACKED_PROJECTIONS

    @property
    def head_dim(self) -> int:
        return 0 if self.num_heads <= 0 or self.qkv_width <= 0 else self.query_width // self.num_heads

    def merged_tokens(self, patch_tokens: int) -> int:
        return max(1, int(math.ceil(int(patch_tokens) / max(1, self.merge_area))))

    def patch_tokens_for_media(self, media_tokens: int) -> int:
        return max(1, int(media_tokens) * max(1, self.merge_area))

    def validate(self) -> None:
        for name, value in (
            ("layers", self.layers), ("hidden_size", self.hidden_size), ("intermediate_size", self.intermediate_size),
            ("num_heads", self.num_heads), ("qkv_width", self.qkv_width), ("patch_size", self.patch_size),
            ("merge_area", self.merge_area), ("out_hidden_size", self.out_hidden_size),
        ):
            if int(value) <= 0:
                raise ModelingError(f"catalog_vision_field_invalid:{name}")
        if self.qkv_width % _QKV_PACKED_PROJECTIONS != 0 or self.query_width % self.num_heads != 0:
            raise ModelingError(
                f"catalog_vision_qkv_not_divisible:{self.qkv_width}%{_QKV_PACKED_PROJECTIONS}/"
                f"{self.query_width}%{self.num_heads}"
            )
        for idx in self.deepstack_visual_indexes:
            if idx < 0 or idx >= int(self.layers):
                raise ModelingError(f"catalog_vision_deepstack_index_invalid:{idx}:{self.layers}")

    def to_dict(self) -> JsonObject:
        return {
            "kind": self.kind, "layers": self.layers, "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size, "num_heads": self.num_heads, "head_dim": self.head_dim,
            "query_width": self.query_width, "qkv_width": self.qkv_width, "qkv_packed_rows": self.qkv_width,
            "patch_size": self.patch_size, "in_channels": self.in_channels, "temporal_patch": self.temporal_patch,
            "merge_area": self.merge_area, "downsample_ratio": self.downsample_ratio,
            "out_hidden_size": self.out_hidden_size, "aligner_hidden_size": self.aligner_hidden_size,
            "aligner_input_width": self.aligner_input_width, "patch_input_width": self.patch_input_width,
            "pos_embed_tokens": self.pos_embed_tokens, "deepstack": self.deepstack,
            "deepstack_visual_indexes": list(self.deepstack_visual_indexes), "gated_mlp": self.gated_mlp,
            "activation": self.activation, "norm_type": self.norm_type, "norm_eps": self.norm_eps,
            "bias": self.bias, "image_token_id": self.image_token_id, "video_token_id": self.video_token_id,
            "source": dict(self.source),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation),
            "aligner_hidden_size": encode(self.aligner_hidden_size),
            "bias": encode(self.bias),
            "deepstack": encode(self.deepstack),
            "deepstack_visual_indexes": encode(self.deepstack_visual_indexes),
            "downsample_ratio": encode(self.downsample_ratio),
            "gated_mlp": encode(self.gated_mlp),
            "hidden_size": encode(self.hidden_size),
            "image_token_id": encode(self.image_token_id),
            "in_channels": encode(self.in_channels),
            "intermediate_size": encode(self.intermediate_size),
            "kind": encode(self.kind),
            "layers": encode(self.layers),
            "merge_area": encode(self.merge_area),
            "norm_eps": encode(self.norm_eps),
            "norm_type": encode(self.norm_type),
            "num_heads": encode(self.num_heads),
            "out_hidden_size": encode(self.out_hidden_size),
            "patch_size": encode(self.patch_size),
            "pos_embed_tokens": encode(self.pos_embed_tokens),
            "qkv_width": encode(self.qkv_width),
            "source": encode(self.source),
            "temporal_patch": encode(self.temporal_patch),
            "video_token_id": encode(self.video_token_id),
        }


def _resolve_quant_category(spec: QuantSpec, cat: str) -> QuantSpec:
    names = [".".join(cat.split(".")[:i + 1]) for i in range(len(cat.split(".")))]
    if cat == "mla_absorb":
        names.insert(0, "mla")
    overrides = dict(spec.category_overrides)
    fields: JsonObject = {}
    for name in names:
        fields.update((key, normalize_json(value)) for key, value in overrides.get(name, ()))
    changes = _quant_changes(fields)
    if not changes:
        return spec
    if "weight_format" in changes and changes["weight_format"]:
        changes["expert_weight_format"] = changes["weight_format"]
        bf16_matched = {name for name in names if name.split(".", 1)[0] in _BF16_CATEGORIES}
        if bf16_matched:
            changes["explicit_weight_categories"] = tuple(
                sorted(set(spec.explicit_weight_categories) | bf16_matched)
            )
    return replace(spec, **changes, category_overrides=())


_cached_quant_category = lru_cache(None)(_resolve_quant_category)


@dataclass(frozen=True)
class EngramTableSpec:
    layer_id: int
    table_id: int
    rows: int
    width: int
    source_dtype: str = "fp8_e4m3"
    scale_dtype: str = "fp8_e8m0"

    def to_dict(self) -> JsonObject:
        return {
            "layer_id": self.layer_id, "table_id": self.table_id, "rows": self.rows,
            "width": self.width, "source_dtype": self.source_dtype, "scale_dtype": self.scale_dtype,
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layer_id": encode(self.layer_id),
            "rows": encode(self.rows),
            "scale_dtype": encode(self.scale_dtype),
            "source_dtype": encode(self.source_dtype),
            "table_id": encode(self.table_id),
            "width": encode(self.width),
        }


@dataclass(frozen=True)
class EngramSpec:
    tables: tuple[EngramTableSpec, ...]
    max_ngram: int
    heads: int
    width: int
    pad_token_id: int = 0
    no_dedup: bool = True
    storage_mode: str = "device_bf16"
    host_response_bytes: int = _DEFAULT_ENGRAM_HOST_RESPONSE_BYTES
    id_bytes: int = _DEFAULT_ENGRAM_ID_BYTES
    source: tuple[tuple[str, str], ...] = ()

    @property
    def columns_per_table(self) -> int:
        return max(0, (self.max_ngram - 1) * self.heads)

    @property
    def lookups_per_token_per_table(self) -> int:
        return self.columns_per_table

    @property
    def lookups_per_token(self) -> int:
        return self.columns_per_table * len(self.tables)

    def validate(self) -> None:
        if not self.tables:
            raise ModelingError("catalog_engram_tables_missing")
        if self.max_ngram < 2 or self.heads <= 0 or self.width <= 0:
            raise ModelingError("catalog_engram_geometry_invalid")
        for table in self.tables:
            if table.rows <= 0 or table.width != self.width:
                raise ModelingError(f"catalog_engram_table_invalid:{table.layer_id}")

    @property
    def row_bytes(self) -> float:
        width = int(self.width)
        if self.storage_mode == "device_bf16":
            return float(width * 2)
        if self.storage_mode == "device_int8_fp32":
            return float(width + _ceil_div(width, MX_SCALE_GROUP_SIZE) * _FP32_ELEMENT_BYTES)
        if self.storage_mode == "host_fp8_e8m0":
            return float(width + _ceil_div(width, MX_SCALE_GROUP_SIZE))
        raise ModelingError(f"catalog_engram_storage_mode_unsupported:{self.storage_mode}")

    def table_storage_bytes(self, *, source: bool = False, node_rows: Slot[int] = EMPTY_SLOT) -> float:
        total = 0.0
        nodes = node_rows
        for table in self.tables:
            rows = math.ceil(table.rows / nodes.value) if nodes.present and nodes.value > 1 else table.rows
            if source or self.storage_mode not in {"device_bf16", "device_int8_fp32"}:
                total += rows * (table.width + _ceil_div(table.width, MX_SCALE_GROUP_SIZE))
            elif self.storage_mode == "device_bf16":
                total += rows * table.width * 2
            else:
                total += rows * (table.width + _ceil_div(table.width, MX_SCALE_GROUP_SIZE) * _FP32_ELEMENT_BYTES)
        return float(total)

    def to_dict(self) -> JsonObject:
        return {
            "tables": [table.to_dict() for table in self.tables],
            "max_ngram": self.max_ngram, "heads": self.heads, "width": self.width,
            "columns_per_table": self.columns_per_table,
            "lookups_per_token_per_table": self.lookups_per_token_per_table,
            "lookups_per_token": self.lookups_per_token, "pad_token_id": self.pad_token_id,
            "no_dedup": self.no_dedup, "storage_mode": self.storage_mode, "row_bytes": self.row_bytes,
            "host_response_bytes": self.host_response_bytes, "id_bytes": self.id_bytes,
            "source": dict(self.source),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "heads": encode(self.heads),
            "host_response_bytes": encode(self.host_response_bytes),
            "id_bytes": encode(self.id_bytes),
            "max_ngram": encode(self.max_ngram),
            "no_dedup": encode(self.no_dedup),
            "pad_token_id": encode(self.pad_token_id),
            "source": encode(self.source),
            "storage_mode": encode(self.storage_mode),
            "tables": encode(self.tables),
            "width": encode(self.width),
        }


@dataclass(frozen=True, slots=True, weakref_slot=True)
class AuxiliarySpec:
    """Model-level optional branches kept outside the body layer schedule."""

    mtp: Slot[DraftSpec] = EMPTY_SLOT
    dspark: Slot[DraftSpec] = EMPTY_SLOT
    external_draft_key: str = ""
    standalone_draft: bool = False
    include_vision_weights: bool = True
    notes: tuple[str, ...] = ()

    def enabled_draft(self, mode: str) -> Slot[DraftSpec]:
        if mode in {"dspark", "verify", "draft_verify"}:
            return self.dspark if self.dspark.present else self.mtp
        if mode in {"mtp", "draft"}:
            return self.mtp if self.mtp.present else self.dspark
        return EMPTY_SLOT

    def to_dict(self) -> JsonObject:
        return {
            "mtp": self.mtp.value.to_dict() if self.mtp.present else JsonNull.NULL,
            "dspark": self.dspark.value.to_dict() if self.dspark.present else JsonNull.NULL,
            "external_draft_key": self.external_draft_key, "standalone_draft": self.standalone_draft,
            "include_vision_weights": self.include_vision_weights, "notes": list(self.notes),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dspark": encode(self.dspark),
            "external_draft_key": encode(self.external_draft_key),
            "include_vision_weights": encode(self.include_vision_weights),
            "mtp": encode(self.mtp),
            "notes": encode(self.notes),
            "standalone_draft": encode(self.standalone_draft),
        }


def merge_source(base: Mapping[str, JsonValue], extra: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT) -> tuple[tuple[str, str], ...]:
    items = {str(k): str(v) for k, v in dict(base).items() if v is not JsonNull.NULL and v is not None}
    additional = extra
    if additional.present:
        items.update({str(k): str(v) for k, v in additional.value.items() if v is not JsonNull.NULL and v is not None})
    return tuple(sorted(items.items()))


__all__ = (
    "ALLOWED_CONTEXT_PROJECTION_MODES",
    "ALLOWED_EXECUTION_MODES",
    "AuxiliarySpec",
    "DEFAULT_DRAFT_PP_STAGES",
    "DFlashScorer",
    "DraftSpec",
    "EngramSpec",
    "EngramTableSpec",
    "LayerPlan",
    "LayerSequence",
    "MX_SCALE_GROUP_SIZE",
    "QuantSpec",
    "REAL_CHECKPOINT_PROVENANCE",
    "VisionSpec",
    "merge_source",
    "norm_role",
)
