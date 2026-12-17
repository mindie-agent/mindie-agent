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
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Literal, TypedDict, TypeVar, overload

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, DTypeCode
from mindie_agent.sim.ir.feature_plan import (
    CacheAllocatorKind,
    DcpOutputMergeKind,
    ModelCoverageKind,
    ModelDomainKind,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, _int, _text, dtype_bytes
from mindie_agent.sim.schema.json_codec import FrozenJsonValue, freeze_json_pairs
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonValue,
    is_wire_null,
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


class LayerAttention(StrEnum):
    PROJECTION_ONLY = "projection_only"
    MHA = "mha"
    GQA = "gqa"
    MQA = "mqa"
    MLA = "mla"
    DSA = "dsa"
    SWA = "swa"
    CSA = "csa"
    CSA2 = "csa2"
    HCA = "hca"
    GDN = "gdn"
    KDA = "kda"
    MAMBA = "mamba"


class LayerFfn(StrEnum):
    NONE = "none"
    DENSE = "dense"
    DENSE_SPLIT = "dense_split"
    MOE = "moe"


class FfnActivation(StrEnum):
    GEGLU = "geglu"
    GELU = "gelu"
    GELU_PYTORCH_TANH = "gelu_pytorch_tanh"
    GELU_TANH = "gelu_tanh"
    QUICK_GELU = "quick_gelu"
    SILU = "silu"
    SITU = "situ"
    SWIGLU = "swiglu"
    SWIGLUOAI = "swigluoai"
    SWIGLU_CLAMPED = "swiglu_clamped"


class RouterMode(StrEnum):
    HASH = "hash"
    SIGMOID = "sigmoid"
    SQRTSOFTPLUS = "sqrtsoftplus"
    SOFTMAX = "softmax"


class LayerCacheKind(StrEnum):
    DENSE = "dense"
    WINDOW_COMPRESSED = "window_compressed"


class MlaVariant(StrEnum):
    NONE = "none"
    LATENT_MLA = "latent_mla"
    LATENT_MQA = "latent_mqa"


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
    def uses_mla(self) -> bool:
        return self.attention == LayerAttention.MLA

    @property
    def uses_moe(self) -> bool:
        return self.ffn == LayerFfn.MOE or self.num_experts > 0

    @property
    def activation_kind(self) -> FfnActivation:
        return FfnActivation(self.ffn_activation.strip().lower())

    @property
    def uses_gelu(self) -> bool:
        return self.activation_kind in {
            FfnActivation.GEGLU, FfnActivation.GELU, FfnActivation.GELU_TANH, FfnActivation.GELU_PYTORCH_TANH,
        }

    @property
    def router_kind(self) -> RouterMode:
        return RouterMode(self.router_mode.strip().lower())

    @property
    def uses_window_compressed_cache(self) -> bool:
        return self.cache_kind == LayerCacheKind.WINDOW_COMPRESSED

    @property
    def uses_latent_mqa(self) -> bool:
        return self.mla_variant == MlaVariant.LATENT_MQA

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


class DraftKind(StrEnum):
    MTP = "mtp"
    EAGLE = "eagle"
    EAGLE3 = "eagle3"
    DFLASH = "dflash"
    DSPARK = "dspark"
    MTP_DSPARK = "mtp_dspark"
    STANDALONE = "standalone_draft"


class DraftExecutionMode(StrEnum):
    STACK = "stack"
    SEQUENTIAL_MTP = "sequential_mtp"
    CYCLIC_NEXTN = "cyclic_nextn"
    MULTI_MODULE_MTP = "multi_module_mtp"
    BLOCK_DSPARK = "block_dspark"
    EAGLE3_SERIAL = "eagle3_serial"


class DraftInputMode(StrEnum):
    CONCAT = "concat"
    PROJECTED_CONCAT = "projected_concat"
    DUAL_NORMALIZED = "dual_normalized"
    NORMALIZED_CONCAT = "normalized_concat"


class ContextProjectionMode(StrEnum):
    NONE = "none"
    FUSED_KV_BANK = "fused_kv_bank"
    PER_LAYER_QKV = "per_layer_qkv"
    MLA_PROLOG = "mla_prolog"
    SHARED_COMPRESSED_KV = "shared_compressed_kv"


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
    def uses_parallel_block(self) -> bool:
        return (
            self.kind in {DraftKind.DFLASH, DraftKind.DSPARK, DraftKind.MTP_DSPARK}
            or self.noncausal_query_block or self.execution_mode == DraftExecutionMode.BLOCK_DSPARK
        )

    @property
    def uses_shared_compressed_context_kv(self) -> bool:
        return self.context_projection_mode == ContextProjectionMode.SHARED_COMPRESSED_KV

    @property
    def uses_fused_context_kv(self) -> bool:
        return self.context_projection_mode == ContextProjectionMode.FUSED_KV_BANK

    @property
    def uses_mla_context_prolog(self) -> bool:
        return self.context_projection_mode == ContextProjectionMode.MLA_PROLOG

    @property
    def uses_block_vocab_embedding(self) -> bool:
        return self.kind == DraftKind.DFLASH or self.uses_shared_compressed_context_kv

    @property
    def supports_block_sequence_parallel(self) -> bool:
        """Shard DSpark queries except for dense MLA and replicated dense KV banks."""
        return self.kind in {DraftKind.DSPARK, DraftKind.MTP_DSPARK} and self.uses_parallel_block and any(
            layer.uses_moe or (not layer.uses_mla and not (self.independent_context and self.uses_fused_context_kv))
            for layer in self.layer_plans
        )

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


class EngramStorageMode(StrEnum):
    """Independent physical table representation, including the scale plane."""

    DEVICE_BF16 = "device_bf16"
    DEVICE_INT8_FP32 = "device_int8_fp32"
    DEVICE_MXFP8_E8M0 = "device_mxfp8_e8m0"
    HOST_FP8_E8M0 = "host_fp8_e8m0"
    SOURCE_FP8_E8M0 = "source_fp8_e8m0"

    @property
    def device_int8(self) -> bool:
        return self is EngramStorageMode.DEVICE_INT8_FP32

    @property
    def device_quantized(self) -> bool:
        return self in {self.DEVICE_INT8_FP32, self.DEVICE_MXFP8_E8M0}

    @property
    def payload_dtype(self) -> DTypeCode:
        if self is self.DEVICE_BF16:
            return DTypeCode.BF16
        return DTypeCode.INT8 if self.device_int8 else DTypeCode.FP8_E4M3

    @property
    def scale_bytes(self) -> int:
        if self is self.DEVICE_BF16:
            return 0
        return _FP32_ELEMENT_BYTES if self.device_int8 else 1

    def row_bytes(self, width: int, *, scales: bool = True) -> int:
        payload = width * (2 if self is self.DEVICE_BF16 else 1)
        return payload + (_ceil_div(width, MX_SCALE_GROUP_SIZE) * self.scale_bytes if scales else 0)

    def bind(self, quant: QuantSpec) -> QuantSpec:
        exclusions = quant.exclusions
        if self.device_quantized:
            exclusions = tuple(key for key in exclusions if key not in _TABLE_EXCLUSIONS)
        return replace(quant, engram_table_mode=self, exclusions=exclusions)


class _TableCategory(StrEnum):
    ENGRAM = "engram_table"


_TABLE_EXCLUSIONS = frozenset({"ple", "ple_table", _TableCategory.ENGRAM})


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
        if category == _TableCategory.ENGRAM:
            mode = EngramStorageMode.SOURCE_FP8_E8M0 if source else EngramStorageMode(self.engram_table_mode)
            return float(rows * mode.row_bytes(cols, scales=False))
        if fmt in {"bf16", "bfloat16", "fp16", "float16"}:
            return float(rows * cols * 2)
        if fmt in {"fp32", "float32"}:
            return float(rows * cols * _FP32_ELEMENT_BYTES)
        if fmt in {"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mx_fp8", "mxfp8_e4m3", "int8", "w8a8"}:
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
        if category == _TableCategory.ENGRAM:
            mode = EngramStorageMode.SOURCE_FP8_E8M0 if source else EngramStorageMode(self.engram_table_mode)
            return float(rows * mode.row_bytes(cols))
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
        if fmt in {"mxfp8", "mx_fp8", "mxfp8_e4m3"}:
            data = float(rows * cols)
            block_rows, block_cols = self.weight_block
            if block_rows > 0 and block_cols > 0:
                scale_rows = _ceil_div(rows, block_rows)
                scale_cols = _ceil_div(cols, block_cols)
                return data + scale_rows * scale_cols * float(scale_bytes)
            group = max(1, int(self.expert_block or MX_SCALE_GROUP_SIZE))
            scales = float(rows * _ceil_div(cols, group))
            return data + scales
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
        return EngramStorageMode(self.engram_table_mode).payload_dtype.value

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
        return float(EngramStorageMode(self.storage_mode).row_bytes(self.width))

    def table_storage_bytes(self, *, source: bool = False, node_rows: Slot[int] = EMPTY_SLOT) -> float:
        mode = EngramStorageMode.SOURCE_FP8_E8M0 if source else EngramStorageMode(self.storage_mode)
        nodes = max(1, node_rows.value_or(1))
        return float(sum(_ceil_div(table.rows, nodes) * mode.row_bytes(table.width) for table in self.tables))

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


def _model_str(value: JsonValue) -> str:
    if isinstance(value, str):
        return value
    return ""


def _model_int(value: JsonValue) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _model_float(value: JsonValue) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _model_bool(value: JsonValue) -> bool:
    if isinstance(value, bool):
        return value
    return False


def _model_str_tuple(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _model_int_tuple(value: JsonValue) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, int) and not isinstance(item, bool))


def _model_entry(entries: Sequence[tuple[str, JsonValue]], key: str) -> Slot[JsonValue]:
    for name, val in reversed(entries):
        if name == key:
            return Slot.of(val)
    return EMPTY_SLOT


def _parse_coverage_kind(value: JsonValue) -> ModelCoverageKind:
    text = _model_str(value).strip().lower()
    if text == "complete":
        return "complete"
    if text == "partial":
        return "partial"
    return "unknown"


def _parse_domain_kind(value: JsonValue) -> ModelDomainKind:
    text = _model_str(value).strip().lower()
    if text == "llm":
        return "llm"
    if text == "vlm":
        return "vlm"
    if text == "diffusion":
        return "diffusion"
    if text == "multimodal":
        return "multimodal"
    return ""


def _model_slot_bool(value: JsonValue) -> Slot[bool]:
    if isinstance(value, bool):
        return Slot.of(value)
    return EMPTY_SLOT


def _model_slot_int(value: JsonValue) -> Slot[int]:
    if isinstance(value, bool):
        return EMPTY_SLOT
    if isinstance(value, int):
        return Slot.of(value)
    return EMPTY_SLOT


def _model_slot_float(value: JsonValue) -> Slot[float]:
    if isinstance(value, bool):
        return EMPTY_SLOT
    if isinstance(value, (int, float)):
        return Slot.of(float(value))
    return EMPTY_SLOT


def _parse_cache_allocator(value: JsonValue) -> CacheAllocatorKind:
    text = _model_str(value).strip().lower()
    if text == "paired_sfa":
        return "paired_sfa"
    if text == "standard":
        return "standard"
    if text == "component":
        return "component"
    if text == "shared_slab":
        return "shared_slab"
    if text == "shared_slab_private_aux":
        return "shared_slab_private_aux"
    return ""


def _parse_dcp_output_merge(value: JsonValue) -> DcpOutputMergeKind:
    text = _model_str(value).strip().lower()
    if text == "alltoall":
        return "alltoall"
    if text == "allgather":
        return "allgather"
    if text == "local":
        return "local"
    return ""


@dataclass(frozen=True, slots=True)
class ModelCoverageReport:
    """Typed structural coverage status and gap inventory for one ``ModelSpec``."""

    status: ModelCoverageKind = "unknown"
    unmodeled_features: tuple[str, ...] = ()
    degraded_submodules: tuple[str, ...] = ()
    coverage_gaps: tuple[str, ...] = ()
    unrecognized_config_fields: tuple[str, ...] = ()
    unconsumed_config_fields: tuple[str, ...] = ()
    provenance: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "coverage_gaps": encode(self.coverage_gaps),
            "degraded_submodules": encode(self.degraded_submodules),
            "provenance": encode(self.provenance),
            "status": encode(self.status),
            "unconsumed_config_fields": encode(self.unconsumed_config_fields),
            "unmodeled_features": encode(self.unmodeled_features),
            "unrecognized_config_fields": encode(self.unrecognized_config_fields),
        }


@dataclass(frozen=True, slots=True)
class CacheRegionFormatSpec:
    """Typed storage format entry for one named KV/index cache region."""

    region_key: str
    dtype: str = ""
    packed_elements: int = 0
    group_size: int = 0
    scale_dtype: str = ""
    suffix_elements: int = 0
    suffix_dtype: str = ""
    alignment: int = 0
    row_bytes: int = 0
    storage_layout: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alignment": encode(self.alignment),
            "dtype": encode(self.dtype),
            "group_size": encode(self.group_size),
            "packed_elements": encode(self.packed_elements),
            "region_key": encode(self.region_key),
            "row_bytes": encode(self.row_bytes),
            "scale_dtype": encode(self.scale_dtype),
            "storage_layout": encode(self.storage_layout),
            "suffix_dtype": encode(self.suffix_dtype),
            "suffix_elements": encode(self.suffix_elements),
        }


@dataclass(frozen=True, slots=True)
class LayerCacheRegionEntry:
    """Per-layer cache region format overrides keyed by integer layer index."""

    layer_index: int
    regions: tuple[CacheRegionFormatSpec, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layer_index": encode(self.layer_index),
            "regions": encode(self.regions),
        }


@dataclass(frozen=True, slots=True)
class AttentionExecutionHint:
    """Structural attention execution hints declared at model build time."""

    dcp_indexer_sharded: bool = False
    dcp_output_merge: DcpOutputMergeKind = ""
    recurrent_context_sharded: bool = False
    index_rope_dim: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dcp_indexer_sharded": encode(self.dcp_indexer_sharded),
            "dcp_output_merge": encode(self.dcp_output_merge),
            "index_rope_dim": encode(self.index_rope_dim),
            "recurrent_context_sharded": encode(self.recurrent_context_sharded),
        }


@dataclass(frozen=True, slots=True)
class NativeKeypoolCallerSpec:
    """Typed native keypool caller contract attached to ``ModelCachePolicy``."""

    tail_capacity: int = 0
    enabled: bool = True

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "enabled": encode(self.enabled),
            "tail_capacity": encode(self.tail_capacity),
        }


@dataclass(frozen=True, slots=True)
class MlaHeadPaddingLayerSpec:
    """Typed per-layer MLA head-padding geometry."""

    layer_index: int
    logical_heads: int = 0
    physical_heads: int = 0
    tp: int = 0
    prepared_weight_policy: str = ""
    capacity_basis: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capacity_basis": encode(self.capacity_basis),
            "layer_index": encode(self.layer_index),
            "logical_heads": encode(self.logical_heads),
            "physical_heads": encode(self.physical_heads),
            "prepared_weight_policy": encode(self.prepared_weight_policy),
            "tp": encode(self.tp),
        }


@dataclass(frozen=True, slots=True)
class MlaHeadPaddingSpec:
    """Typed model-level MLA head-padding declaration."""

    implementation: str = ""
    layers: tuple[MlaHeadPaddingLayerSpec, ...] = ()
    timing_boundary: str = ""
    provenance: OpaqueProvenance = EMPTY_PROVENANCE

    def layer_for(self, layer_index: int) -> Slot[MlaHeadPaddingLayerSpec]:
        for entry in self.layers:
            if entry.layer_index == layer_index:
                return Slot.of(entry)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation),
            "layers": encode(self.layers),
            "provenance": encode(self.provenance),
            "timing_boundary": encode(self.timing_boundary),
        }


CachePageAllocationKind = Literal["live", "max_model_len"]
CachePageMetadataScanKind = Literal["touched", "all"]
_MEMBER_PAIR_LEN = 2


@dataclass(frozen=True, slots=True)
class CachePageGroupMemberSpec:
    """Typed ``(layer, component)`` member inside ``CachePageGroupSpec``."""

    layer: int
    component: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "component": encode(self.component),
            "layer": encode(self.layer),
        }

    def to_wire_dict(self) -> JsonObject:
        return {"layer": self.layer, "component": self.component}


@dataclass(frozen=True, slots=True)
class CachePageGroupSpec:
    """Typed ``cache_page_groups`` entry for sparse KV offload base-group snapshots."""

    layers: tuple[int, ...] = ()
    tokens_per_page: int = 1
    bytes_per_layer_page: int = 0
    bytes_per_group_page: int = 0
    components: tuple[str, ...] = ()
    members: tuple[CachePageGroupMemberSpec, ...] = ()
    resident_tokens: Slot[int] = EMPTY_SLOT
    max_in_flight_tokens: int = 0
    recycling_pages: int = 0
    fixed_pages: int = 0
    allocation: CachePageAllocationKind = "live"
    metadata_bytes_per_page: int = 0
    metadata_scan: CachePageMetadataScanKind = "touched"
    auxiliary: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocation": encode(self.allocation),
            "auxiliary": encode(self.auxiliary),
            "bytes_per_group_page": encode(self.bytes_per_group_page),
            "bytes_per_layer_page": encode(self.bytes_per_layer_page),
            "components": encode(self.components),
            "fixed_pages": encode(self.fixed_pages),
            "layers": encode(self.layers),
            "max_in_flight_tokens": encode(self.max_in_flight_tokens),
            "members": encode(self.members),
            "metadata_bytes_per_page": encode(self.metadata_bytes_per_page),
            "metadata_scan": encode(self.metadata_scan),
            "recycling_pages": encode(self.recycling_pages),
            "resident_tokens": encode(self.resident_tokens),
            "tokens_per_page": encode(self.tokens_per_page),
        }

    def to_wire_dict(self) -> JsonObject:
        out: JsonObject = {}
        if self.members:
            out["members"] = [member.to_wire_dict() for member in self.members]
        else:
            out["layers"] = list(self.layers)
            if self.components:
                out["components"] = list(self.components)
        if self.tokens_per_page != 1:
            out["tokens_per_page"] = self.tokens_per_page
        if self.bytes_per_layer_page:
            out["bytes_per_layer_page"] = self.bytes_per_layer_page
        if self.bytes_per_group_page:
            out["bytes_per_group_page"] = self.bytes_per_group_page
        if self.resident_tokens.present:
            out["resident_tokens"] = self.resident_tokens.value
        if self.max_in_flight_tokens:
            out["max_in_flight_tokens"] = self.max_in_flight_tokens
        if self.recycling_pages:
            out["recycling_pages"] = self.recycling_pages
        if self.fixed_pages:
            out["fixed_pages"] = self.fixed_pages
        if self.allocation != "live":
            out["allocation"] = self.allocation
        if self.metadata_bytes_per_page:
            out["metadata_bytes_per_page"] = self.metadata_bytes_per_page
        if self.metadata_scan != "touched":
            out["metadata_scan"] = self.metadata_scan
        if self.auxiliary:
            out["auxiliary"] = True
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> CachePageGroupSpec:
        parsed_members: list[CachePageGroupMemberSpec] = []
        raw_members = _opt_val(raw, "members")
        if isinstance(raw_members, (list, tuple)):
            for entry in raw_members:
                if isinstance(entry, Mapping) and "layer" in entry and "component" in entry:
                    parsed_members.append(CachePageGroupMemberSpec(
                        layer=_model_int(entry["layer"]),
                        component=_model_str(entry["component"]),
                    ))
                elif isinstance(entry, (list, tuple)) and len(entry) == _MEMBER_PAIR_LEN:
                    parsed_members.append(CachePageGroupMemberSpec(
                        layer=_model_int(entry[0]),
                        component=_model_str(entry[1]),
                    ))
        alloc_text = _model_str(raw["allocation"]).strip().lower() if "allocation" in raw else "live"
        allocation: CachePageAllocationKind = "max_model_len" if alloc_text == "max_model_len" else "live"
        scan_text = _model_str(raw["metadata_scan"]).strip().lower() if "metadata_scan" in raw else "touched"
        metadata_scan: CachePageMetadataScanKind = "all" if scan_text == "all" else "touched"
        return cls(
            layers=_model_int_tuple(raw["layers"]) if "layers" in raw else (),
            tokens_per_page=_model_int(raw["tokens_per_page"]) if "tokens_per_page" in raw else 1,
            bytes_per_layer_page=_model_int(raw["bytes_per_layer_page"]) if "bytes_per_layer_page" in raw else 0,
            bytes_per_group_page=_model_int(raw["bytes_per_group_page"]) if "bytes_per_group_page" in raw else 0,
            components=_model_str_tuple(raw["components"]) if "components" in raw else (),
            members=tuple(parsed_members),
            resident_tokens=_model_slot_int(raw["resident_tokens"]) if "resident_tokens" in raw else EMPTY_SLOT,
            max_in_flight_tokens=_model_int(raw["max_in_flight_tokens"]) if "max_in_flight_tokens" in raw else 0,
            recycling_pages=_model_int(raw["recycling_pages"]) if "recycling_pages" in raw else 0,
            fixed_pages=_model_int(raw["fixed_pages"]) if "fixed_pages" in raw else 0,
            allocation=allocation,
            metadata_bytes_per_page=(
                _model_int(raw["metadata_bytes_per_page"]) if "metadata_bytes_per_page" in raw else 0
            ),
            metadata_scan=metadata_scan,
            auxiliary=_model_bool(raw["auxiliary"]) if "auxiliary" in raw else False,
        )


def parse_cache_page_groups_slot(value: JsonValue) -> Slot[tuple[CachePageGroupSpec, ...]]:
    """Decode a ``cache_page_groups`` sequence into a typed ``Slot`` (preserving explicit empty)."""
    if is_wire_null(value):
        return EMPTY_SLOT
    if isinstance(value, (list, tuple)):
        groups = tuple(
            CachePageGroupSpec.from_mapping(item)
            for item in value
            if isinstance(item, Mapping)
        )
        return Slot.of(groups)
    return EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class ModelCachePolicy:
    """Typed cache allocator, KV representation, and MLA/KeyPool traits for ``ModelSpec``."""

    cache_allocator: CacheAllocatorKind = ""
    declared_cache_allocator: CacheAllocatorKind = ""
    cache_allocator_selection: str = ""
    cache_representations: tuple[CacheRegionFormatSpec, ...] = ()
    layer_cache_representations: tuple[LayerCacheRegionEntry, ...] = ()
    draft_cache_representations: tuple[CacheRegionFormatSpec, ...] = ()
    cache_source_residency: str = ""
    kv_cache_tag: str = ""
    kv_cache_type: str = ""
    kv_scale_dtype: str = ""
    sparse_kv_offload: bool = False
    sparse_kv_offload_base_page_groups: Slot[tuple[CachePageGroupSpec, ...]] = EMPTY_SLOT
    attention_execution: Slot[AttentionExecutionHint] = EMPTY_SLOT
    mla_replicate: int = 0
    mla_head_padding: Slot[MlaHeadPaddingSpec] = EMPTY_SLOT
    native_keypool_caller: Slot[NativeKeypoolCallerSpec] = EMPTY_SLOT
    recover_ssm_policy_kind: str = ""

    def region_spec(self, region_key: str) -> Slot[CacheRegionFormatSpec]:
        for entry in self.cache_representations:
            if entry.region_key == region_key:
                return Slot.of(entry)
        return EMPTY_SLOT

    def with_region(self, spec: CacheRegionFormatSpec) -> ModelCachePolicy:
        kept = tuple(entry for entry in self.cache_representations if entry.region_key != spec.region_key)
        return replace(self, cache_representations=(*kept, spec))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "attention_execution": encode(self.attention_execution),
            "cache_allocator": encode(self.cache_allocator),
            "cache_allocator_selection": encode(self.cache_allocator_selection),
            "cache_representations": encode(self.cache_representations),
            "cache_source_residency": encode(self.cache_source_residency),
            "declared_cache_allocator": encode(self.declared_cache_allocator),
            "draft_cache_representations": encode(self.draft_cache_representations),
            "kv_cache_tag": encode(self.kv_cache_tag),
            "kv_cache_type": encode(self.kv_cache_type),
            "kv_scale_dtype": encode(self.kv_scale_dtype),
            "layer_cache_representations": encode(self.layer_cache_representations),
            "mla_head_padding": encode(self.mla_head_padding),
            "mla_replicate": encode(self.mla_replicate),
            "native_keypool_caller": encode(self.native_keypool_caller),
            "recover_ssm_policy_kind": encode(self.recover_ssm_policy_kind),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "sparse_kv_offload_base_page_groups": encode(self.sparse_kv_offload_base_page_groups),
        }


@dataclass(frozen=True, slots=True)
class DitModelConfig:
    """Typed DiT/diffusion denoiser geometry and default schedule parameters."""

    video_height: int = 0
    video_width: int = 0
    video_frames: int = 0
    vae_temporal_stride: int = 0
    vae_spatial_stride: int = 0
    text_sequence_len: int = 0
    double_stream_layers: int = 0
    single_stream_layers: int = 0
    infer_steps: int = 0
    denoise_timesteps: int = 0
    cfg_branches: int = 0
    cfg_parallel: int = 0
    ulysses_degree: int = 0
    ring_degree: int = 0
    ulysses_anything: bool = False
    wan22_weight_switch_step: Slot[int] = EMPTY_SLOT
    patch_size: Slot[tuple[int, ...]] = EMPTY_SLOT
    latent_channels: int = 0
    rope_axes: tuple[int, ...] = ()
    in_channels: int = 0
    out_channels: int = 0
    text_hidden_size: int = 0
    dit_cache_method: Literal["", "none", "no_cache", "teacache", "step_cache", "taylorseer"] = ""
    teacache_rel_l1_thresh: float = 0.0
    teacache_warmup_steps: int = 0
    step_cache_interval: int = 0
    sparse_attention_op: Literal[
        "", "none", "no_sparse", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa",
    ] = ""
    sparse_attention_block_size: int = 0
    sparse_attention_keep_blocks: int = 0

    def latent_width(self) -> int:
        if self.latent_channels <= 0 or not self.patch_size.present or not self.patch_size.value:
            return 0
        return self.latent_channels * math.prod(self.patch_size.value)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cfg_branches": encode(self.cfg_branches),
            "cfg_parallel": encode(self.cfg_parallel),
            "denoise_timesteps": encode(self.denoise_timesteps),
            "dit_cache_method": encode(self.dit_cache_method),
            "double_stream_layers": encode(self.double_stream_layers),
            "in_channels": encode(self.in_channels),
            "infer_steps": encode(self.infer_steps),
            "latent_channels": encode(self.latent_channels),
            "out_channels": encode(self.out_channels),
            "patch_size": encode(self.patch_size),
            "ring_degree": encode(self.ring_degree),
            "rope_axes": encode(self.rope_axes),
            "single_stream_layers": encode(self.single_stream_layers),
            "sparse_attention_block_size": encode(self.sparse_attention_block_size),
            "sparse_attention_keep_blocks": encode(self.sparse_attention_keep_blocks),
            "sparse_attention_op": encode(self.sparse_attention_op),
            "step_cache_interval": encode(self.step_cache_interval),
            "teacache_rel_l1_thresh": encode(self.teacache_rel_l1_thresh),
            "teacache_warmup_steps": encode(self.teacache_warmup_steps),
            "text_hidden_size": encode(self.text_hidden_size),
            "text_sequence_len": encode(self.text_sequence_len),
            "ulysses_anything": encode(self.ulysses_anything),
            "ulysses_degree": encode(self.ulysses_degree),
            "vae_spatial_stride": encode(self.vae_spatial_stride),
            "vae_temporal_stride": encode(self.vae_temporal_stride),
            "video_frames": encode(self.video_frames),
            "video_height": encode(self.video_height),
            "video_width": encode(self.video_width),
            "wan22_weight_switch_step": encode(self.wan22_weight_switch_step),
        }


@dataclass(frozen=True, slots=True)
class NgramEmbeddingConfig:
    """Typed auxiliary n-gram embedding table geometry."""

    ngram_vocab_size_ratio: int = 0
    emb_neighbor_num: int = 0
    emb_split_num: int = 0
    vocab_size: int = 0
    embedding_dim: int = 0
    ngram_size: int = 0
    num_tables: int = 0
    post_proj_dim: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "emb_neighbor_num": encode(self.emb_neighbor_num),
            "emb_split_num": encode(self.emb_split_num),
            "embedding_dim": encode(self.embedding_dim),
            "ngram_size": encode(self.ngram_size),
            "ngram_vocab_size_ratio": encode(self.ngram_vocab_size_ratio),
            "num_tables": encode(self.num_tables),
            "post_proj_dim": encode(self.post_proj_dim),
            "vocab_size": encode(self.vocab_size),
        }


@dataclass(frozen=True, slots=True)
class RopeParametersSpec:
    """Typed rotary position embedding scaling, NoPE, and M-RoPE parameters."""

    rope_type: str = ""
    rope_theta: Slot[float] = EMPTY_SLOT
    partial_rotary_factor: Slot[float] = EMPTY_SLOT
    factor: Slot[float] = EMPTY_SLOT
    mrope_section: Slot[tuple[int, ...]] = EMPTY_SLOT
    mrope_interleaved: bool = False
    mla_use_nope: Slot[bool] = EMPTY_SLOT
    original_max_position_embeddings: Slot[int] = EMPTY_SLOT
    low_freq_factor: Slot[float] = EMPTY_SLOT
    high_freq_factor: Slot[float] = EMPTY_SLOT
    beta_fast: Slot[float] = EMPTY_SLOT
    beta_slow: Slot[float] = EMPTY_SLOT
    mscale: Slot[float] = EMPTY_SLOT
    mscale_all_dim: Slot[float] = EMPTY_SLOT
    compress_rope_theta: Slot[float] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "beta_fast": encode(self.beta_fast),
            "beta_slow": encode(self.beta_slow),
            "compress_rope_theta": encode(self.compress_rope_theta),
            "factor": encode(self.factor),
            "high_freq_factor": encode(self.high_freq_factor),
            "low_freq_factor": encode(self.low_freq_factor),
            "mla_use_nope": encode(self.mla_use_nope),
            "mrope_interleaved": encode(self.mrope_interleaved),
            "mrope_section": encode(self.mrope_section),
            "mscale": encode(self.mscale),
            "mscale_all_dim": encode(self.mscale_all_dim),
            "original_max_position_embeddings": encode(self.original_max_position_embeddings),
            "partial_rotary_factor": encode(self.partial_rotary_factor),
            "rope_theta": encode(self.rope_theta),
            "rope_type": encode(self.rope_type),
        }


@dataclass(frozen=True, slots=True)
class LayerQuantFieldsSpec:
    """Closed typed quantization field overrides for a category or expert bucket."""

    weight_format: str = ""
    activation_format: str = ""
    weight_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    expert_block: int = 0
    scale_format: str = ""
    scale_bytes: Slot[float] = EMPTY_SLOT
    activation_group_size: int = 0
    activation_scale_format: str = ""
    activation_scale_pack: int = 0
    int8_weight_metadata: str = ""
    output_format: str = ""
    runtime_weight_scale_format: str = ""
    runtime_weight_scale_bytes: Slot[float] = EMPTY_SLOT
    runtime_activation_scale_format: str = ""
    runtime_int8_weight_metadata: str = ""
    weight_symmetric: Slot[bool] = EMPTY_SLOT

    def to_override_dict(self) -> JsonObject:
        out: JsonObject = {}
        for key, text in (
            ("weight_format", self.weight_format),
            ("activation_format", self.activation_format),
            ("scale_format", self.scale_format),
            ("activation_scale_format", self.activation_scale_format),
            ("int8_weight_metadata", self.int8_weight_metadata),
            ("output_format", self.output_format),
            ("runtime_weight_scale_format", self.runtime_weight_scale_format),
            ("runtime_activation_scale_format", self.runtime_activation_scale_format),
            ("runtime_int8_weight_metadata", self.runtime_int8_weight_metadata),
        ):
            if text:
                out[key] = text
        if self.weight_block.present:
            out["weight_block"] = list(self.weight_block.value)
        if self.expert_block:
            out["expert_block"] = self.expert_block
        if self.scale_bytes.present:
            out["scale_bytes"] = self.scale_bytes.value
        if self.activation_group_size:
            out["activation_group_size"] = self.activation_group_size
        if self.activation_scale_pack:
            out["activation_scale_pack"] = self.activation_scale_pack
        if self.runtime_weight_scale_bytes.present:
            out["runtime_weight_scale_bytes"] = self.runtime_weight_scale_bytes.value
        if self.weight_symmetric.present:
            out["weight_symmetric"] = self.weight_symmetric.value
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_format": encode(self.activation_format),
            "activation_group_size": encode(self.activation_group_size),
            "activation_scale_format": encode(self.activation_scale_format),
            "activation_scale_pack": encode(self.activation_scale_pack),
            "expert_block": encode(self.expert_block),
            "int8_weight_metadata": encode(self.int8_weight_metadata),
            "output_format": encode(self.output_format),
            "runtime_activation_scale_format": encode(self.runtime_activation_scale_format),
            "runtime_int8_weight_metadata": encode(self.runtime_int8_weight_metadata),
            "runtime_weight_scale_bytes": encode(self.runtime_weight_scale_bytes),
            "runtime_weight_scale_format": encode(self.runtime_weight_scale_format),
            "scale_bytes": encode(self.scale_bytes),
            "scale_format": encode(self.scale_format),
            "weight_block": encode(self.weight_block),
            "weight_format": encode(self.weight_format),
            "weight_symmetric": encode(self.weight_symmetric),
        }


@dataclass(frozen=True, slots=True)
class LayerExpertQuantOverrideEntry:
    """Typed per-expert quantization override bucket inside a layer or category."""

    expert_indices: tuple[int, ...]
    fields: LayerQuantFieldsSpec = field(default_factory=LayerQuantFieldsSpec)

    def to_override_dict(self) -> JsonObject:
        return {
            "expert_indices": list(self.expert_indices),
            "fields": self.fields.to_override_dict(),
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "expert_indices": encode(self.expert_indices),
            "fields": encode(self.fields),
        }


@dataclass(frozen=True, slots=True)
class LayerCategoryQuantOverrideEntry:
    """Typed per-category quantization override inside one layer override entry."""

    category: str
    fields: LayerQuantFieldsSpec = field(default_factory=LayerQuantFieldsSpec)
    expert_quant_count: int = 0
    expert_quant_overrides: tuple[LayerExpertQuantOverrideEntry, ...] = ()

    def to_override_dict(self) -> JsonObject:
        out = self.fields.to_override_dict()
        if self.expert_quant_count:
            out["expert_quant_count"] = self.expert_quant_count
        if self.expert_quant_overrides:
            out["expert_quant_overrides"] = [entry.to_override_dict() for entry in self.expert_quant_overrides]
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "category": encode(self.category),
            "expert_quant_count": encode(self.expert_quant_count),
            "expert_quant_overrides": encode(self.expert_quant_overrides),
            "fields": encode(self.fields),
        }


@dataclass(frozen=True, slots=True)
class ModelLayerQuantOverrideEntry:
    """Typed per-layer quantization override record for one body layer."""

    layer_index: int
    weight_format: str = ""
    activation_format: str = ""
    expert_weight_format: str = ""
    kv_dtype: str = ""
    index_dtype: str = ""
    index_scale_dtype: str = ""
    scale_format: str = ""
    scale_bytes: Slot[float] = EMPTY_SLOT
    weight_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    expert_block: int = 0
    activation_group_size: int = 0
    activation_scale_format: str = ""
    activation_scale_pack: int = 0
    output_format: str = ""
    native_format: str = ""
    exclusions: tuple[str, ...] = ()
    expert_quant_count: int = 0
    expert_quant_overrides: tuple[LayerExpertQuantOverrideEntry, ...] = ()
    category_overrides: tuple[LayerCategoryQuantOverrideEntry, ...] = ()

    @property
    def has_expert_overrides(self) -> bool:
        return bool(
            self.expert_quant_overrides
            or any(cat.expert_quant_overrides for cat in self.category_overrides)
        )

    def to_override_dict(self) -> JsonObject:
        out: JsonObject = {}
        for key, text in (
            ("weight_format", self.weight_format),
            ("activation_format", self.activation_format),
            ("expert_weight_format", self.expert_weight_format),
            ("kv_dtype", self.kv_dtype),
            ("index_dtype", self.index_dtype),
            ("index_scale_dtype", self.index_scale_dtype),
            ("scale_format", self.scale_format),
            ("activation_scale_format", self.activation_scale_format),
            ("output_format", self.output_format),
            ("native_format", self.native_format),
        ):
            if text:
                out[key] = text
        if self.scale_bytes.present:
            out["scale_bytes"] = self.scale_bytes.value
        if self.weight_block.present:
            out["weight_block"] = list(self.weight_block.value)
        if self.expert_block:
            out["expert_block"] = self.expert_block
        if self.activation_group_size:
            out["activation_group_size"] = self.activation_group_size
        if self.activation_scale_pack:
            out["activation_scale_pack"] = self.activation_scale_pack
        if self.exclusions:
            out["exclusions"] = list(self.exclusions)
        if self.expert_quant_count:
            out["expert_quant_count"] = self.expert_quant_count
        if self.expert_quant_overrides:
            out["expert_quant_overrides"] = [entry.to_override_dict() for entry in self.expert_quant_overrides]
        if self.category_overrides:
            out["category_overrides"] = {
                entry.category: entry.to_override_dict() for entry in self.category_overrides
            }
        return out

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_format": encode(self.activation_format),
            "activation_group_size": encode(self.activation_group_size),
            "activation_scale_format": encode(self.activation_scale_format),
            "activation_scale_pack": encode(self.activation_scale_pack),
            "category_overrides": encode(self.category_overrides),
            "exclusions": encode(self.exclusions),
            "expert_block": encode(self.expert_block),
            "expert_quant_count": encode(self.expert_quant_count),
            "expert_quant_overrides": encode(self.expert_quant_overrides),
            "expert_weight_format": encode(self.expert_weight_format),
            "index_dtype": encode(self.index_dtype),
            "index_scale_dtype": encode(self.index_scale_dtype),
            "kv_dtype": encode(self.kv_dtype),
            "layer_index": encode(self.layer_index),
            "native_format": encode(self.native_format),
            "output_format": encode(self.output_format),
            "scale_bytes": encode(self.scale_bytes),
            "scale_format": encode(self.scale_format),
            "weight_block": encode(self.weight_block),
            "weight_format": encode(self.weight_format),
        }


@dataclass(frozen=True, slots=True)
class PreparedKernelLayerEntry:
    """Typed per-layer prepared-kernel declaration entry."""

    layer_index: int
    dtype: str = ""
    matrix_names: tuple[str, ...] = ()
    decay_rows: int = 0
    state_history_slots: int = 0
    conv_width: int = 0
    state_layout: str = ""
    prepared_weight_policy: str = ""
    resident_policy: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "conv_width": encode(self.conv_width),
            "decay_rows": encode(self.decay_rows),
            "dtype": encode(self.dtype),
            "layer_index": encode(self.layer_index),
            "matrix_names": encode(self.matrix_names),
            "prepared_weight_policy": encode(self.prepared_weight_policy),
            "resident_policy": encode(self.resident_policy),
            "state_history_slots": encode(self.state_history_slots),
            "state_layout": encode(self.state_layout),
        }


@dataclass(frozen=True, slots=True)
class PreparedKernelHint:
    """Typed prepared-kernel declaration attached during model lowering preparation."""

    implementation: str = ""
    layer_indices: tuple[int, ...] = ()
    layers: tuple[PreparedKernelLayerEntry, ...] = ()
    native_layers: tuple[PreparedKernelLayerEntry, ...] = ()
    projection_recipes: tuple[str, ...] = ()
    scale_storage: str = ""
    preparation_boundary: str = ""
    provenance: OpaqueProvenance = EMPTY_PROVENANCE

    def layer_for(self, layer_index: int, native_layer_id: int = -1) -> Slot[PreparedKernelLayerEntry]:
        for entry in self.layers:
            if entry.layer_index == layer_index:
                return Slot.of(entry)
        if native_layer_id >= 0:
            for entry in self.native_layers:
                if entry.layer_index == native_layer_id:
                    return Slot.of(entry)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation),
            "layer_indices": encode(self.layer_indices),
            "layers": encode(self.layers),
            "native_layers": encode(self.native_layers),
            "preparation_boundary": encode(self.preparation_boundary),
            "projection_recipes": encode(self.projection_recipes),
            "provenance": encode(self.provenance),
            "scale_storage": encode(self.scale_storage),
        }


@dataclass(frozen=True, slots=True)
class ModelLoweringHints:
    """Typed model-level lowering, quantization, and prepared-kernel hints."""

    causal_conv_update: Slot[PreparedKernelHint] = EMPTY_SLOT
    kda_input_projection: Slot[PreparedKernelHint] = EMPTY_SLOT
    prepared_mx32_matrix: Slot[PreparedKernelHint] = EMPTY_SLOT
    dit_config: Slot[DitModelConfig] = EMPTY_SLOT
    ngram_embedding: Slot[NgramEmbeddingConfig] = EMPTY_SLOT
    rope_parameters: Slot[RopeParametersSpec] = EMPTY_SLOT
    quant_method: str = ""
    declared_quant_method: str = ""
    native_layers: tuple[int, ...] = ()
    routed_scaling_factor: Slot[float] = EMPTY_SLOT
    layer_quant_overrides: tuple[ModelLayerQuantOverrideEntry, ...] = ()
    native_layer_quant_overrides: tuple[ModelLayerQuantOverrideEntry, ...] = ()

    @property
    def has_expert_quant_overrides(self) -> bool:
        return any(
            entry.has_expert_overrides
            for entry in (*self.layer_quant_overrides, *self.native_layer_quant_overrides)
        )

    def lookup_layer_quant_override(
        self, layer_index: int, native_layer_id: int = -1,
    ) -> Slot[ModelLayerQuantOverrideEntry]:
        for entry in self.layer_quant_overrides:
            if entry.layer_index == layer_index:
                return Slot.of(entry)
        if native_layer_id >= 0:
            for entry in self.native_layer_quant_overrides:
                if entry.layer_index == native_layer_id:
                    return Slot.of(entry)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "causal_conv_update": encode(self.causal_conv_update),
            "declared_quant_method": encode(self.declared_quant_method),
            "dit_config": encode(self.dit_config),
            "kda_input_projection": encode(self.kda_input_projection),
            "layer_quant_overrides": encode(self.layer_quant_overrides),
            "native_layer_quant_overrides": encode(self.native_layer_quant_overrides),
            "native_layers": encode(self.native_layers),
            "ngram_embedding": encode(self.ngram_embedding),
            "prepared_mx32_matrix": encode(self.prepared_mx32_matrix),
            "quant_method": encode(self.quant_method),
            "rope_parameters": encode(self.rope_parameters),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
        }


def _parse_region_specs(raw: JsonValue) -> tuple[CacheRegionFormatSpec, ...]:
    if not isinstance(raw, Mapping):
        return ()
    specs: list[CacheRegionFormatSpec] = []
    for key in sorted(raw):
        entry = raw[key]
        if not isinstance(key, str) or not isinstance(entry, Mapping):
            continue
        specs.append(CacheRegionFormatSpec(
            region_key=key,
            dtype=_model_str(entry["dtype"]) if "dtype" in entry else "",
            packed_elements=_model_int(entry["packed_elements"]) if "packed_elements" in entry else 0,
            group_size=_model_int(entry["group_size"]) if "group_size" in entry else 0,
            scale_dtype=_model_str(entry["scale_dtype"]) if "scale_dtype" in entry else "",
            suffix_elements=_model_int(entry["suffix_elements"]) if "suffix_elements" in entry else 0,
            suffix_dtype=_model_str(entry["suffix_dtype"]) if "suffix_dtype" in entry else "",
            alignment=_model_int(entry["alignment"]) if "alignment" in entry else 0,
            row_bytes=_model_int(entry["row_bytes"]) if "row_bytes" in entry else 0,
            storage_layout=_model_str(entry["storage_layout"]) if "storage_layout" in entry else "",
        ))
    return tuple(specs)


def _opt_val(raw: Mapping[str, JsonValue], key: str) -> JsonValue:
    if key in raw:
        return raw[key]
    return JsonNull.NULL


def _layer_entry_index(entry: LayerCacheRegionEntry) -> int:
    return entry.layer_index


def _quant_override_index(entry: ModelLayerQuantOverrideEntry) -> int:
    return entry.layer_index


def _mla_padding_layer_index(entry: MlaHeadPaddingLayerSpec) -> int:
    return entry.layer_index


def _prepared_layer_index(entry: PreparedKernelLayerEntry) -> int:
    return entry.layer_index


def _parse_layer_cache_regions(raw: JsonValue) -> tuple[LayerCacheRegionEntry, ...]:
    if not isinstance(raw, Mapping):
        return ()
    rows: list[LayerCacheRegionEntry] = []
    for key, entry in raw.items():
        if not key.isdigit():
            continue
        regions = _parse_region_specs(entry)
        if regions:
            rows.append(LayerCacheRegionEntry(layer_index=int(key), regions=regions))
    rows.sort(key=_layer_entry_index)
    return tuple(rows)


def _parse_attention_execution(raw: JsonValue) -> Slot[AttentionExecutionHint]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    return Slot.of(AttentionExecutionHint(
        dcp_indexer_sharded=_model_bool(raw["dcp_indexer_sharded"]) if "dcp_indexer_sharded" in raw else False,
        dcp_output_merge=_parse_dcp_output_merge(raw["dcp_output_merge"]) if "dcp_output_merge" in raw else "",
        recurrent_context_sharded=(
            _model_bool(raw["recurrent_context_sharded"]) if "recurrent_context_sharded" in raw else False
        ),
        index_rope_dim=_model_int(raw["index_rope_dim"]) if "index_rope_dim" in raw else 0,
    ))


def _parse_native_keypool_caller(raw: JsonValue) -> Slot[NativeKeypoolCallerSpec]:
    if isinstance(raw, bool):
        return Slot.of(NativeKeypoolCallerSpec(tail_capacity=0, enabled=True)) if raw else EMPTY_SLOT
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    enabled = _model_bool(raw["enabled"]) if "enabled" in raw else True
    tail_cap = _model_int(raw["tail_capacity"]) if "tail_capacity" in raw else 0
    return Slot.of(NativeKeypoolCallerSpec(tail_capacity=tail_cap, enabled=enabled))


def _parse_mla_head_padding(raw: JsonValue) -> Slot[MlaHeadPaddingSpec]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    impl = _model_str(raw["implementation"]) if "implementation" in raw else ""
    timing = _model_str(raw["timing_boundary"]) if "timing_boundary" in raw else ""
    layers_raw = _opt_val(raw, "layers")
    rows: list[MlaHeadPaddingLayerSpec] = []
    if isinstance(layers_raw, Mapping):
        for key, item in layers_raw.items():
            if not isinstance(key, str) or not key.isdigit() or not isinstance(item, Mapping):
                continue
            rows.append(MlaHeadPaddingLayerSpec(
                layer_index=int(key),
                logical_heads=_model_int(item["logical_heads"]) if "logical_heads" in item else 0,
                physical_heads=_model_int(item["physical_heads"]) if "physical_heads" in item else 0,
                tp=_model_int(item["tp"]) if "tp" in item else 0,
                prepared_weight_policy=(
                    _model_str(item["prepared_weight_policy"]) if "prepared_weight_policy" in item else ""
                ),
                capacity_basis=_model_str(item["capacity_basis"]) if "capacity_basis" in item else "",
            ))
    elif isinstance(layers_raw, list):
        for item in layers_raw:
            if not isinstance(item, Mapping) or "layer_index" not in item:
                continue
            rows.append(MlaHeadPaddingLayerSpec(
                layer_index=_model_int(item["layer_index"]),
                logical_heads=_model_int(item["logical_heads"]) if "logical_heads" in item else 0,
                physical_heads=_model_int(item["physical_heads"]) if "physical_heads" in item else 0,
                tp=_model_int(item["tp"]) if "tp" in item else 0,
                prepared_weight_policy=(
                    _model_str(item["prepared_weight_policy"]) if "prepared_weight_policy" in item else ""
                ),
                capacity_basis=_model_str(item["capacity_basis"]) if "capacity_basis" in item else "",
            ))
    rows.sort(key=_mla_padding_layer_index)
    if not impl and not rows and not timing:
        return EMPTY_SLOT
    return Slot.of(MlaHeadPaddingSpec(implementation=impl, layers=tuple(rows), timing_boundary=timing))


def _parse_dit_cache_method(
    value: JsonValue,
) -> Literal["", "none", "no_cache", "teacache", "step_cache", "taylorseer"]:
    text = _model_str(value).strip().lower()
    if text == "none":
        return "none"
    if text == "no_cache":
        return "no_cache"
    if text == "teacache":
        return "teacache"
    if text == "step_cache":
        return "step_cache"
    if text == "taylorseer":
        return "taylorseer"
    return ""


def _parse_dit_sparse_op(
    value: JsonValue,
) -> Literal["", "none", "no_sparse", "block_sparse", "rainfusion", "ada_bsa", "eagle_bsa", "eagle_qbsa"]:
    text = _model_str(value).strip().lower()
    if text == "none":
        return "none"
    if text == "no_sparse":
        return "no_sparse"
    if text == "block_sparse":
        return "block_sparse"
    if text == "rainfusion":
        return "rainfusion"
    if text == "ada_bsa":
        return "ada_bsa"
    if text == "eagle_bsa":
        return "eagle_bsa"
    if text == "eagle_qbsa":
        return "eagle_qbsa"
    return ""


def _parse_dit_patch_size(value: JsonValue) -> Slot[tuple[int, ...]]:
    match value:
        case bool():
            return EMPTY_SLOT
        case int() if value > 0:
            return Slot.of((value,))
        case list() | tuple():
            dims = _model_int_tuple(value)
            return Slot.of(dims) if dims else EMPTY_SLOT
        case _:
            return EMPTY_SLOT


def _parse_dit_config(raw: JsonValue) -> Slot[DitModelConfig]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    switch_raw = _opt_val(raw, "wan22_weight_switch_step")
    switch_slot = (
        Slot.of(switch_raw)
        if isinstance(switch_raw, int) and not isinstance(switch_raw, bool)
        else EMPTY_SLOT
    )
    sparse_raw = (
        raw["sparse_attention_op"]
        if "sparse_attention_op" in raw
        else (_opt_val(raw, "sparse_attention_method"))
    )
    return Slot.of(DitModelConfig(
        video_height=_model_int(raw["video_height"]) if "video_height" in raw else 0,
        video_width=_model_int(raw["video_width"]) if "video_width" in raw else 0,
        video_frames=_model_int(raw["video_frames"]) if "video_frames" in raw else 0,
        vae_temporal_stride=_model_int(raw["vae_temporal_stride"]) if "vae_temporal_stride" in raw else 0,
        vae_spatial_stride=_model_int(raw["vae_spatial_stride"]) if "vae_spatial_stride" in raw else 0,
        text_sequence_len=_model_int(raw["text_sequence_len"]) if "text_sequence_len" in raw else 0,
        double_stream_layers=_model_int(raw["double_stream_layers"]) if "double_stream_layers" in raw else 0,
        single_stream_layers=_model_int(raw["single_stream_layers"]) if "single_stream_layers" in raw else 0,
        infer_steps=_model_int(raw["infer_steps"]) if "infer_steps" in raw else 0,
        denoise_timesteps=_model_int(raw["denoise_timesteps"]) if "denoise_timesteps" in raw else 0,
        cfg_branches=_model_int(raw["cfg_branches"]) if "cfg_branches" in raw else 0,
        cfg_parallel=_model_int(raw["cfg_parallel"]) if "cfg_parallel" in raw else 0,
        ulysses_degree=_model_int(raw["ulysses_degree"]) if "ulysses_degree" in raw else 0,
        ring_degree=_model_int(raw["ring_degree"]) if "ring_degree" in raw else 0,
        ulysses_anything=_model_bool(raw["ulysses_anything"]) if "ulysses_anything" in raw else False,
        wan22_weight_switch_step=switch_slot,
        patch_size=_parse_dit_patch_size(raw["patch_size"]) if "patch_size" in raw else EMPTY_SLOT,
        latent_channels=_model_int(raw["latent_channels"]) if "latent_channels" in raw else 0,
        rope_axes=_model_int_tuple(raw["rope_axes"]) if "rope_axes" in raw else (),
        in_channels=_model_int(raw["in_channels"]) if "in_channels" in raw else 0,
        out_channels=_model_int(raw["out_channels"]) if "out_channels" in raw else 0,
        text_hidden_size=_model_int(raw["text_hidden_size"]) if "text_hidden_size" in raw else 0,
        dit_cache_method=_parse_dit_cache_method(raw["dit_cache_method"]) if "dit_cache_method" in raw else "",
        teacache_rel_l1_thresh=(
            _model_float(raw["teacache_rel_l1_thresh"]) if "teacache_rel_l1_thresh" in raw else 0.0
        ),
        teacache_warmup_steps=(
            _model_int(raw["teacache_warmup_steps"]) if "teacache_warmup_steps" in raw else 0
        ),
        step_cache_interval=_model_int(raw["step_cache_interval"]) if "step_cache_interval" in raw else 0,
        sparse_attention_op=_parse_dit_sparse_op(sparse_raw),
        sparse_attention_block_size=(
            _model_int(raw["sparse_attention_block_size"]) if "sparse_attention_block_size" in raw else 0
        ),
        sparse_attention_keep_blocks=(
            _model_int(raw["sparse_attention_keep_blocks"]) if "sparse_attention_keep_blocks" in raw else 0
        ),
    ))


def _parse_ngram_embedding(raw: JsonValue) -> Slot[NgramEmbeddingConfig]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    return Slot.of(NgramEmbeddingConfig(
        ngram_vocab_size_ratio=(
            _model_int(raw["ngram_vocab_size_ratio"]) if "ngram_vocab_size_ratio" in raw else 0
        ),
        emb_neighbor_num=_model_int(raw["emb_neighbor_num"]) if "emb_neighbor_num" in raw else 0,
        emb_split_num=_model_int(raw["emb_split_num"]) if "emb_split_num" in raw else 0,
        vocab_size=_model_int(raw["vocab_size"]) if "vocab_size" in raw else 0,
        embedding_dim=_model_int(raw["embedding_dim"]) if "embedding_dim" in raw else 0,
        ngram_size=_model_int(raw["ngram_size"]) if "ngram_size" in raw else 0,
        num_tables=_model_int(raw["num_tables"]) if "num_tables" in raw else 0,
        post_proj_dim=_model_int(raw["post_proj_dim"]) if "post_proj_dim" in raw else 0,
    ))


def _parse_rope_parameters(
    raw: JsonValue, entries: Sequence[tuple[str, JsonValue]] = (),
) -> Slot[RopeParametersSpec]:
    base_map: Mapping[str, JsonValue] = raw if isinstance(raw, Mapping) else {}
    top_theta = _model_entry(entries, "rope_theta")
    top_partial = _model_entry(entries, "partial_rotary_factor")
    top_mrope = _model_entry(entries, "mrope_section")
    top_interleaved = _model_entry(entries, "mrope_interleaved")
    top_nope = _model_entry(entries, "mla_use_nope")
    if not base_map and not any(
        slot.present for slot in (top_theta, top_partial, top_mrope, top_interleaved, top_nope)
    ):
        return EMPTY_SLOT
    theta_raw = base_map["rope_theta"] if "rope_theta" in base_map else top_theta.value_or(JsonNull.NULL)
    partial_raw = (
        base_map["partial_rotary_factor"]
        if "partial_rotary_factor" in base_map else top_partial.value_or(JsonNull.NULL)
    )
    mrope_raw = base_map["mrope_section"] if "mrope_section" in base_map else top_mrope.value_or(JsonNull.NULL)
    interleaved_raw = (
        base_map["mrope_interleaved"]
        if "mrope_interleaved" in base_map else top_interleaved.value_or(JsonNull.NULL)
    )
    nope_raw = base_map["mla_use_nope"] if "mla_use_nope" in base_map else top_nope.value_or(JsonNull.NULL)
    mrope_vals = _model_int_tuple(mrope_raw)
    return Slot.of(RopeParametersSpec(
        rope_type=_model_str(base_map["rope_type"]) if "rope_type" in base_map else "",
        rope_theta=_model_slot_float(theta_raw),
        partial_rotary_factor=_model_slot_float(partial_raw),
        factor=_model_slot_float(base_map["factor"]) if "factor" in base_map else EMPTY_SLOT,
        mrope_section=Slot.of(mrope_vals) if mrope_vals else EMPTY_SLOT,
        mrope_interleaved=_model_bool(interleaved_raw),
        mla_use_nope=_model_slot_bool(nope_raw),
        original_max_position_embeddings=(
            _model_slot_int(base_map["original_max_position_embeddings"])
            if "original_max_position_embeddings" in base_map else EMPTY_SLOT
        ),
        low_freq_factor=_model_slot_float(base_map["low_freq_factor"]) if "low_freq_factor" in base_map else EMPTY_SLOT,
        high_freq_factor=(
            _model_slot_float(base_map["high_freq_factor"]) if "high_freq_factor" in base_map else EMPTY_SLOT
        ),
        beta_fast=_model_slot_float(base_map["beta_fast"]) if "beta_fast" in base_map else EMPTY_SLOT,
        beta_slow=_model_slot_float(base_map["beta_slow"]) if "beta_slow" in base_map else EMPTY_SLOT,
        mscale=_model_slot_float(base_map["mscale"]) if "mscale" in base_map else EMPTY_SLOT,
        mscale_all_dim=_model_slot_float(base_map["mscale_all_dim"]) if "mscale_all_dim" in base_map else EMPTY_SLOT,
        compress_rope_theta=(
            _model_slot_float(base_map["compress_rope_theta"]) if "compress_rope_theta" in base_map else EMPTY_SLOT
        ),
    ))


def _parse_prepared_layer_map(raw: JsonValue) -> tuple[PreparedKernelLayerEntry, ...]:
    if not isinstance(raw, Mapping):
        return ()
    rows: list[PreparedKernelLayerEntry] = []
    for key, val in raw.items():
        if not isinstance(key, str) or not key.isdigit():
            continue
        idx = int(key)
        if isinstance(val, Mapping):
            rows.append(PreparedKernelLayerEntry(
                layer_index=idx,
                dtype=_model_str(val["dtype"]) if "dtype" in val else "",
                matrix_names=_model_str_tuple(val["matrix_names"]) if "matrix_names" in val else (),
                decay_rows=_model_int(val["decay_rows"]) if "decay_rows" in val else 0,
                state_history_slots=_model_int(val["state_history_slots"]) if "state_history_slots" in val else 0,
                conv_width=_model_int(val["conv_width"]) if "conv_width" in val else 0,
                state_layout=_model_str(val["state_layout"]) if "state_layout" in val else "",
                prepared_weight_policy=(
                    _model_str(val["prepared_weight_policy"]) if "prepared_weight_policy" in val else ""
                ),
                resident_policy=_model_str(val["resident_policy"]) if "resident_policy" in val else "",
            ))
        elif isinstance(val, (list, tuple)):
            rows.append(PreparedKernelLayerEntry(layer_index=idx, matrix_names=_model_str_tuple(val)))
        else:
            rows.append(PreparedKernelLayerEntry(layer_index=idx))
    rows.sort(key=_prepared_layer_index)
    return tuple(rows)


def _parse_prepared_kernel_hint(raw: JsonValue) -> Slot[PreparedKernelHint]:
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    impl = _model_str(raw["implementation"]) if "implementation" in raw else ""
    layers_raw = _opt_val(raw, "layers")
    native_raw = _opt_val(raw, "native_layers")
    layer_entries = _parse_prepared_layer_map(layers_raw)
    native_entries = _parse_prepared_layer_map(native_raw)
    indices: list[int] = [entry.layer_index for entry in layer_entries]
    if isinstance(layers_raw, (list, tuple)):
        indices.extend(_model_int_tuple(layers_raw))
    elif "layer_indices" in raw:
        indices.extend(_model_int_tuple(raw["layer_indices"]))
    dedup_indices = tuple(sorted(set(indices)))
    return Slot.of(PreparedKernelHint(
        implementation=impl,
        layer_indices=dedup_indices,
        layers=layer_entries,
        native_layers=native_entries,
        projection_recipes=_model_str_tuple(raw["projection_recipes"]) if "projection_recipes" in raw else (),
        scale_storage=_model_str(raw["scale_storage"]) if "scale_storage" in raw else "",
        preparation_boundary=_model_str(raw["preparation_boundary"]) if "preparation_boundary" in raw else "",
    ))


def _parse_layer_quant_fields(raw: Mapping[str, JsonValue]) -> LayerQuantFieldsSpec:
    wb = _model_int_tuple(raw["weight_block"]) if "weight_block" in raw else ()
    return LayerQuantFieldsSpec(
        weight_format=_model_str(raw["weight_format"]) if "weight_format" in raw else "",
        activation_format=_model_str(raw["activation_format"]) if "activation_format" in raw else "",
        weight_block=Slot.of(wb) if wb else EMPTY_SLOT,
        expert_block=_model_int(raw["expert_block"]) if "expert_block" in raw else 0,
        scale_format=_model_str(raw["scale_format"]) if "scale_format" in raw else "",
        scale_bytes=_model_slot_float(raw["scale_bytes"]) if "scale_bytes" in raw else EMPTY_SLOT,
        activation_group_size=_model_int(raw["activation_group_size"]) if "activation_group_size" in raw else 0,
        activation_scale_format=(
            _model_str(raw["activation_scale_format"]) if "activation_scale_format" in raw else ""
        ),
        activation_scale_pack=_model_int(raw["activation_scale_pack"]) if "activation_scale_pack" in raw else 0,
        int8_weight_metadata=_model_str(raw["int8_weight_metadata"]) if "int8_weight_metadata" in raw else "",
        output_format=_model_str(raw["output_format"]) if "output_format" in raw else "",
        runtime_weight_scale_format=(
            _model_str(raw["runtime_weight_scale_format"]) if "runtime_weight_scale_format" in raw else ""
        ),
        runtime_weight_scale_bytes=(
            _model_slot_float(raw["runtime_weight_scale_bytes"]) if "runtime_weight_scale_bytes" in raw else EMPTY_SLOT
        ),
        runtime_activation_scale_format=(
            _model_str(raw["runtime_activation_scale_format"]) if "runtime_activation_scale_format" in raw else ""
        ),
        runtime_int8_weight_metadata=(
            _model_str(raw["runtime_int8_weight_metadata"]) if "runtime_int8_weight_metadata" in raw else ""
        ),
        weight_symmetric=_model_slot_bool(raw["weight_symmetric"]) if "weight_symmetric" in raw else EMPTY_SLOT,
    )


def _parse_expert_override_item(item: JsonValue) -> Slot[LayerExpertQuantOverrideEntry]:
    match item:
        case Mapping():
            ids = _model_int_tuple(item["expert_indices"]) if "expert_indices" in item else ()
            fields_raw = _opt_val(item, "fields")
            if ids and isinstance(fields_raw, Mapping):
                return Slot.of(LayerExpertQuantOverrideEntry(
                    expert_indices=tuple(sorted(set(ids))),
                    fields=_parse_layer_quant_fields(fields_raw),
                ))
        case [ids_raw, fields_raw] if isinstance(fields_raw, Mapping):
            ids = _model_int_tuple(ids_raw)
            if ids:
                return Slot.of(LayerExpertQuantOverrideEntry(
                    expert_indices=tuple(sorted(set(ids))),
                    fields=_parse_layer_quant_fields(fields_raw),
                ))
    return EMPTY_SLOT


def _parse_layer_expert_overrides(raw: JsonValue) -> tuple[LayerExpertQuantOverrideEntry, ...]:
    rows: list[LayerExpertQuantOverrideEntry] = []
    match raw:
        case Mapping():
            for key, fields_raw in raw.items():
                if isinstance(key, str) and key.isdigit() and isinstance(fields_raw, Mapping):
                    rows.append(LayerExpertQuantOverrideEntry(
                        expert_indices=(int(key),),
                        fields=_parse_layer_quant_fields(fields_raw),
                    ))
        case list() | tuple():
            for item in raw:
                parsed = _parse_expert_override_item(item)
                if parsed.present:
                    rows.append(parsed.value)
    return tuple(rows)


def _parse_layer_category_overrides(raw: JsonValue) -> tuple[LayerCategoryQuantOverrideEntry, ...]:
    if not isinstance(raw, Mapping):
        return ()
    rows: list[LayerCategoryQuantOverrideEntry] = []
    for cat in sorted(raw):
        entry = raw[cat]
        if not isinstance(cat, str) or not isinstance(entry, Mapping):
            continue
        rows.append(LayerCategoryQuantOverrideEntry(
            category=cat,
            fields=_parse_layer_quant_fields(entry),
            expert_quant_count=_model_int(entry["expert_quant_count"]) if "expert_quant_count" in entry else 0,
            expert_quant_overrides=(
                _parse_layer_expert_overrides(entry["expert_quant_overrides"])
                if "expert_quant_overrides" in entry else ()
            ),
        ))
    return tuple(rows)


def _parse_layer_quant_entry_map(raw: Mapping[str, JsonValue]) -> tuple[ModelLayerQuantOverrideEntry, ...]:
    entries: list[ModelLayerQuantOverrideEntry] = []
    for key, val in raw.items():
        if not isinstance(key, str) or not key.isdigit():
            continue
        idx = int(key)
        if isinstance(val, Mapping):
            entries.append(ModelLayerQuantOverrideEntry(
                layer_index=idx,
                weight_format=_model_str(val["weight_format"]) if "weight_format" in val else "",
                activation_format=_model_str(val["activation_format"]) if "activation_format" in val else "",
                expert_weight_format=(
                    _model_str(val["expert_weight_format"]) if "expert_weight_format" in val else ""
                ),
                kv_dtype=_model_str(val["kv_dtype"]) if "kv_dtype" in val else "",
                index_dtype=_model_str(val["index_dtype"]) if "index_dtype" in val else "",
                index_scale_dtype=_model_str(val["index_scale_dtype"]) if "index_scale_dtype" in val else "",
                scale_format=_model_str(val["scale_format"]) if "scale_format" in val else "",
                scale_bytes=_model_slot_float(val["scale_bytes"]) if "scale_bytes" in val else EMPTY_SLOT,
                weight_block=(
                    Slot.of(wb)
                    if (wb := (_model_int_tuple(val["weight_block"]) if "weight_block" in val else ()))
                    else EMPTY_SLOT
                ),
                expert_block=_model_int(val["expert_block"]) if "expert_block" in val else 0,
                activation_group_size=(
                    _model_int(val["activation_group_size"]) if "activation_group_size" in val else 0
                ),
                activation_scale_format=(
                    _model_str(val["activation_scale_format"]) if "activation_scale_format" in val else ""
                ),
                activation_scale_pack=(
                    _model_int(val["activation_scale_pack"]) if "activation_scale_pack" in val else 0
                ),
                output_format=_model_str(val["output_format"]) if "output_format" in val else "",
                native_format=_model_str(val["native_format"]) if "native_format" in val else "",
                exclusions=_model_str_tuple(val["exclusions"]) if "exclusions" in val else (),
                expert_quant_count=_model_int(val["expert_quant_count"]) if "expert_quant_count" in val else 0,
                expert_quant_overrides=(
                    _parse_layer_expert_overrides(val["expert_quant_overrides"])
                    if "expert_quant_overrides" in val else ()
                ),
                category_overrides=(
                    _parse_layer_category_overrides(val["category_overrides"])
                    if "category_overrides" in val else ()
                ),
            ))
        elif isinstance(val, str):
            entries.append(ModelLayerQuantOverrideEntry(layer_index=idx, weight_format=val))
    entries.sort(key=_quant_override_index)
    return tuple(entries)


def _parse_model_layer_quant_overrides(
    raw: JsonValue,
) -> tuple[tuple[ModelLayerQuantOverrideEntry, ...], tuple[ModelLayerQuantOverrideEntry, ...]]:
    if not isinstance(raw, Mapping):
        return (), ()
    layers_raw = _opt_val(raw, "layers")
    native_raw = _opt_val(raw, "native_layers")
    logical = (
        _parse_layer_quant_entry_map(layers_raw)
        if isinstance(layers_raw, Mapping)
        else _parse_layer_quant_entry_map(raw)
    )
    native = _parse_layer_quant_entry_map(native_raw) if isinstance(native_raw, Mapping) else ()
    return logical, native


MODEL_COVERAGE_META_KEYS: frozenset[str] = frozenset({
    "model_coverage",
    "unmodeled_features",
    "degraded_submodules",
    "coverage_gaps",
    "unrecognized_config_fields",
    "unconsumed_config_fields",
})
MODEL_CACHE_POLICY_META_KEYS: frozenset[str] = frozenset({
    "cache_allocator",
    "declared_cache_allocator",
    "cache_allocator_selection",
    "cache_representations",
    "layer_cache_representations",
    "draft_cache_representations",
    "cache_source_residency",
    "kv_cache_tag",
    "kv_cache_type",
    "kv_scale_dtype",
    "sparse_kv_offload",
    "sparse_kv_offload_base_page_groups",
    "attention_execution",
    "mla_replicate",
    "mla_head_padding",
    "native_keypool_caller",
    "recover_ssm_policy_kind",
})
MODEL_LOWERING_HINTS_META_KEYS: frozenset[str] = frozenset({
    "causal_conv_update",
    "kda_input_projection",
    "prepared_mx32_matrix",
    "dit_config",
    "ngram_embedding",
    "rope_parameters",
    "rope_theta",
    "partial_rotary_factor",
    "mrope_section",
    "mrope_interleaved",
    "mla_use_nope",
    "quant_method",
    "declared_quantization",
    "native_layers",
    "routed_scaling_factor",
    "layer_quant_overrides",
})


def hydrate_model_coverage_bridge(entries: Sequence[tuple[str, JsonValue]]) -> ModelCoverageReport:
    """Hydrate ``ModelCoverageReport`` from wire ingress metadata pairs."""
    status_slot = _model_entry(entries, "model_coverage")
    unmodeled_slot = _model_entry(entries, "unmodeled_features")
    degraded_slot = _model_entry(entries, "degraded_submodules")
    gaps_slot = _model_entry(entries, "coverage_gaps")
    unrec_slot = _model_entry(entries, "unrecognized_config_fields")
    uncons_slot = _model_entry(entries, "unconsumed_config_fields")
    unrec_names: tuple[str, ...] = ()
    if unrec_slot.present:
        if isinstance(unrec_slot.value, Mapping):
            unrec_names = tuple(sorted(str(k) for k in unrec_slot.value))
        else:
            unrec_names = _model_str_tuple(unrec_slot.value)
    uncons_names: tuple[str, ...] = ()
    if uncons_slot.present:
        if isinstance(uncons_slot.value, Mapping):
            uncons_names = tuple(sorted(str(k) for k in uncons_slot.value))
        else:
            uncons_names = _model_str_tuple(uncons_slot.value)
    return ModelCoverageReport(
        status=_parse_coverage_kind(status_slot.value) if status_slot.present else "unknown",
        unmodeled_features=_model_str_tuple(unmodeled_slot.value) if unmodeled_slot.present else (),
        degraded_submodules=_model_str_tuple(degraded_slot.value) if degraded_slot.present else (),
        coverage_gaps=_model_str_tuple(gaps_slot.value) if gaps_slot.present else (),
        unrecognized_config_fields=unrec_names,
        unconsumed_config_fields=uncons_names,
    )


def _sparse_offload_flag(value: JsonValue) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        if not value:
            return False
        if "enabled" in value and value["enabled"] is False:
            return False
        opts = _opt_val(value, "options")
        return not (isinstance(opts, Mapping) and "enabled" in opts and opts["enabled"] is False)
    return False


def hydrate_model_cache_policy_bridge(entries: Sequence[tuple[str, JsonValue]]) -> ModelCachePolicy:
    """Hydrate ``ModelCachePolicy`` from wire ingress metadata pairs."""
    alloc_slot = _model_entry(entries, "cache_allocator")
    decl_alloc_slot = _model_entry(entries, "declared_cache_allocator")
    sel_alloc_slot = _model_entry(entries, "cache_allocator_selection")
    reps_slot = _model_entry(entries, "cache_representations")
    layer_reps_slot = _model_entry(entries, "layer_cache_representations")
    draft_reps_slot = _model_entry(entries, "draft_cache_representations")
    res_slot = _model_entry(entries, "cache_source_residency")
    tag_slot = _model_entry(entries, "kv_cache_tag")
    ctype_slot = _model_entry(entries, "kv_cache_type")
    scale_slot = _model_entry(entries, "kv_scale_dtype")
    offload_slot = _model_entry(entries, "sparse_kv_offload")
    base_pg_slot = _model_entry(entries, "sparse_kv_offload_base_page_groups")
    attn_slot = _model_entry(entries, "attention_execution")
    rep_slot = _model_entry(entries, "mla_replicate")
    pad_slot = _model_entry(entries, "mla_head_padding")
    kp_slot = _model_entry(entries, "native_keypool_caller")
    ssm_slot = _model_entry(entries, "recover_ssm_policy_kind")
    return ModelCachePolicy(
        cache_allocator=_parse_cache_allocator(alloc_slot.value) if alloc_slot.present else "",
        declared_cache_allocator=_parse_cache_allocator(decl_alloc_slot.value) if decl_alloc_slot.present else "",
        cache_allocator_selection=_model_str(sel_alloc_slot.value) if sel_alloc_slot.present else "",
        cache_representations=_parse_region_specs(reps_slot.value) if reps_slot.present else (),
        layer_cache_representations=(
            _parse_layer_cache_regions(layer_reps_slot.value) if layer_reps_slot.present else ()
        ),
        draft_cache_representations=_parse_region_specs(draft_reps_slot.value) if draft_reps_slot.present else (),
        cache_source_residency=_model_str(res_slot.value) if res_slot.present else "",
        kv_cache_tag=_model_str(tag_slot.value) if tag_slot.present else "",
        kv_cache_type=_model_str(ctype_slot.value) if ctype_slot.present else "",
        kv_scale_dtype=_model_str(scale_slot.value) if scale_slot.present else "",
        sparse_kv_offload=_sparse_offload_flag(offload_slot.value) if offload_slot.present else False,
        sparse_kv_offload_base_page_groups=(
            parse_cache_page_groups_slot(base_pg_slot.value) if base_pg_slot.present else EMPTY_SLOT
        ),
        attention_execution=_parse_attention_execution(attn_slot.value) if attn_slot.present else EMPTY_SLOT,
        mla_replicate=_model_int(rep_slot.value) if rep_slot.present else 0,
        mla_head_padding=_parse_mla_head_padding(pad_slot.value) if pad_slot.present else EMPTY_SLOT,
        native_keypool_caller=_parse_native_keypool_caller(kp_slot.value) if kp_slot.present else EMPTY_SLOT,
        recover_ssm_policy_kind=_model_str(ssm_slot.value) if ssm_slot.present else "",
    )


def hydrate_model_lowering_hints_bridge(entries: Sequence[tuple[str, JsonValue]]) -> ModelLoweringHints:
    """Hydrate ``ModelLoweringHints`` from wire ingress metadata pairs."""
    conv_slot = _model_entry(entries, "causal_conv_update")
    kda_slot = _model_entry(entries, "kda_input_projection")
    mx_slot = _model_entry(entries, "prepared_mx32_matrix")
    dit_slot = _model_entry(entries, "dit_config")
    ngram_slot = _model_entry(entries, "ngram_embedding")
    rope_slot = _model_entry(entries, "rope_parameters")
    qmethod_slot = _model_entry(entries, "quant_method")
    decl_q_slot = _model_entry(entries, "declared_quantization")
    native_layers_slot = _model_entry(entries, "native_layers")
    routed_scale_slot = _model_entry(entries, "routed_scaling_factor")
    layer_q_slot = _model_entry(entries, "layer_quant_overrides")
    decl_qm = ""
    if decl_q_slot.present and isinstance(decl_q_slot.value, Mapping) and "quant_method" in decl_q_slot.value:
        decl_qm = _model_str(decl_q_slot.value["quant_method"])
    rsf_slot: Slot[float] = EMPTY_SLOT
    if (routed_scale_slot.present and isinstance(routed_scale_slot.value, (int, float))
            and not isinstance(routed_scale_slot.value, bool)):
        rsf_slot = Slot.of(float(routed_scale_slot.value))
    logical_q, native_q = (
        _parse_model_layer_quant_overrides(layer_q_slot.value) if layer_q_slot.present else ((), ())
    )
    return ModelLoweringHints(
        causal_conv_update=_parse_prepared_kernel_hint(conv_slot.value) if conv_slot.present else EMPTY_SLOT,
        kda_input_projection=_parse_prepared_kernel_hint(kda_slot.value) if kda_slot.present else EMPTY_SLOT,
        prepared_mx32_matrix=_parse_prepared_kernel_hint(mx_slot.value) if mx_slot.present else EMPTY_SLOT,
        dit_config=_parse_dit_config(dit_slot.value) if dit_slot.present else EMPTY_SLOT,
        ngram_embedding=_parse_ngram_embedding(ngram_slot.value) if ngram_slot.present else EMPTY_SLOT,
        rope_parameters=_parse_rope_parameters(
            rope_slot.value if rope_slot.present else JsonNull.NULL, entries,
        ),
        quant_method=_model_str(qmethod_slot.value) if qmethod_slot.present else "",
        declared_quant_method=decl_qm,
        native_layers=_model_int_tuple(native_layers_slot.value) if native_layers_slot.present else (),
        routed_scaling_factor=rsf_slot,
        layer_quant_overrides=logical_q,
        native_layer_quant_overrides=native_q,
    )


def hydrate_model_scalars_bridge(
    entries: Sequence[tuple[str, JsonValue]],
) -> tuple[str, str, ModelDomainKind, bool, bool, bool, int, Slot[tuple[int, ...]]]:
    """Hydrate typed scalar model traits from wire ingress metadata pairs."""
    repo_slot = _model_entry(entries, "checkpoint_repo_id")
    src_type_slot = _model_entry(entries, "source_model_type")
    src_type = _model_str(src_type_slot.value) if src_type_slot.present else ""
    if not src_type:
        alt_type_slot = _model_entry(entries, "model_type")
        src_type = _model_str(alt_type_slot.value) if alt_type_slot.present else ""
    domain_slot = _model_entry(entries, "domain")
    cla_slot = _model_entry(entries, "use_cla")
    lm_only_slot = _model_entry(entries, "language_model_only")
    ckpt_quant_slot = _model_entry(entries, "checkpoint_quant_declared")
    max_pos_slot = _model_entry(entries, "max_position_embeddings")
    mrope_slot = _model_entry(entries, "mrope_section")
    mrope_vals = _model_int_tuple(mrope_slot.value) if mrope_slot.present else ()
    return (
        _model_str(repo_slot.value) if repo_slot.present else "",
        src_type,
        _parse_domain_kind(domain_slot.value) if domain_slot.present else "",
        _model_bool(cla_slot.value) if cla_slot.present else False,
        _model_bool(lm_only_slot.value) if lm_only_slot.present else False,
        _model_bool(ckpt_quant_slot.value) if ckpt_quant_slot.present else False,
        _model_int(max_pos_slot.value) if max_pos_slot.present else 0,
        Slot.of(mrope_vals) if mrope_vals else EMPTY_SLOT,
    )


def cache_region_spec_to_legacy_dict(spec: CacheRegionFormatSpec) -> JsonObject:
    """Project one ``CacheRegionFormatSpec`` to a JSON wire mapping."""
    out: JsonObject = {}
    if spec.dtype:
        out["dtype"] = spec.dtype
    if spec.packed_elements:
        out["packed_elements"] = spec.packed_elements
    if spec.group_size:
        out["group_size"] = spec.group_size
    if spec.scale_dtype:
        out["scale_dtype"] = spec.scale_dtype
    if spec.suffix_elements:
        out["suffix_elements"] = spec.suffix_elements
    if spec.suffix_dtype:
        out["suffix_dtype"] = spec.suffix_dtype
    if spec.alignment:
        out["alignment"] = spec.alignment
    if spec.row_bytes:
        out["row_bytes"] = spec.row_bytes
    if spec.storage_layout:
        out["storage_layout"] = spec.storage_layout
    return out


__all__ = (
    "ALLOWED_CONTEXT_PROJECTION_MODES",
    "ALLOWED_EXECUTION_MODES",
    "AttentionExecutionHint",
    "AuxiliarySpec",
    "CachePageAllocationKind",
    "CachePageGroupMemberSpec",
    "CachePageGroupSpec",
    "CachePageMetadataScanKind",
    "CacheRegionFormatSpec",
    "DEFAULT_DRAFT_PP_STAGES",
    "DFlashScorer",
    "DitModelConfig",
    "DraftSpec",
    "EngramSpec",
    "EngramTableSpec",
    "LayerCacheRegionEntry",
    "LayerCategoryQuantOverrideEntry",
    "LayerExpertQuantOverrideEntry",
    "LayerPlan",
    "LayerQuantFieldsSpec",
    "LayerSequence",
    "MX_SCALE_GROUP_SIZE",
    "MODEL_CACHE_POLICY_META_KEYS",
    "MODEL_COVERAGE_META_KEYS",
    "MODEL_LOWERING_HINTS_META_KEYS",
    "MlaHeadPaddingLayerSpec",
    "MlaHeadPaddingSpec",
    "ModelCachePolicy",
    "ModelCoverageReport",
    "ModelLayerQuantOverrideEntry",
    "ModelLoweringHints",
    "NativeKeypoolCallerSpec",
    "NgramEmbeddingConfig",
    "PreparedKernelHint",
    "PreparedKernelLayerEntry",
    "QuantSpec",
    "REAL_CHECKPOINT_PROVENANCE",
    "RopeParametersSpec",
    "VisionSpec",
    "cache_region_spec_to_legacy_dict",
    "hydrate_model_cache_policy_bridge",
    "hydrate_model_coverage_bridge",
    "hydrate_model_lowering_hints_bridge",
    "hydrate_model_scalars_bridge",
    "merge_source",
    "norm_role",
    "parse_cache_page_groups_slot",
)
