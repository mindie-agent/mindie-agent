# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed algebraic contracts for logical operator families."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import copysign, exp, fsum, isfinite, log1p, prod, sqrt
from struct import pack, unpack
from types import MappingProxyType
from typing import Literal, TypeAlias

from mindie_agent.contracts.ir.types import MeshAxisName

from .bindings import (
    BitAffineIndexMap,
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    ModelingError,
    PortName,
)
from .leaf_linkage import TensorPortContract
from .total_values import EMPTY_SLOT, JsonObject, Slot
from .window_lag import (
    BounceBufferLease,
    CarryOutEntry,
    CarryOutManifest,
    LagReaderEdge,
    LinkEngineKind,
    LogicalRegionTransfer,
    MemoryPoolTier,
    OneHopDirectDma,
    PhysicalTransferRefinement,
    PositiveLagWindowAudit,
    PositiveLagWindowSpec,
    ReaderCreditBinding,
    TerminalLagMode,
    TransferOffloadSemantics,
    TransferPlaneKind,
    TwoHopHostStaged,
    export_carry_out_manifest,
    validate_positive_lag_window,
    verify_two_window_splice,
)

__all__ = (
    "DTypeCode", "BounceBufferLease", "CarryOutEntry",
    "CarryOutManifest", "LagReaderEdge", "LinkEngineKind",
    "LogicalRegionTransfer", "MemoryPoolTier", "OneHopDirectDma",
    "PhysicalTransferRefinement", "PositiveLagWindowAudit", "PositiveLagWindowSpec",
    "ReaderCreditBinding", "TerminalLagMode", "TransferOffloadSemantics",
    "TransferPlaneKind", "TwoHopHostStaged", "export_carry_out_manifest",
    "validate_positive_lag_window", "verify_two_window_splice", "RoundingMode",
    "SaturationMode", "ReductionOrderKind", "ReductionTreeSpec",
    "QuantPlaneSpec", "PackedSubregionSpec", "LinearSemantics",
    "ContextParallelSemantics", "AttentionSemantics", "SparseIndexerSemantics",
    "RotaryPositionalSemantics", "ActivationScalarSpec", "CastConversionSpec",
    "NormPointwiseSemantics", "RecurrentStatePlaneSpec", "RecurrentSemantics",
    "TopkScoreSelector", "GroupedTopkScoreSelector", "HashTableIdSelector",
    "ExpertLogitWeightLaw", "UniformConstantWeightLaw", "OrderedTokenChoiceTable",
    "MoeRoutingSemantics", "SpeculationSamplingSemantics", "EmbeddingSemantics",
    "AuxiliaryModelSemantics", "CollectiveSemantics", "evaluate_moe_routing_weights",
    "RouterScoreTransform", "RouterScoreDomain", "RouterDenominatorMode",
    "MoeSelector", "MoeWeightLaw", "OpAlgebraicSemantics",
    "OP_SEMANTICS_FAMILY_TAGS", "VectorSemantics", "VectorTermBinding",
)


class RoundingMode(StrEnum):
    RNE = "rne"
    RTZ = "rtz"
    RDNA_STOCHASTIC = "stochastic"


class SaturationMode(StrEnum):
    IEEE_OVERFLOW = "ieee_overflow"
    SATFINITE = "satfinite"
    WRAP = "wrap"


class ReductionOrderKind(StrEnum):
    SEQUENTIAL_LEFT = "sequential_left"
    PAIRWISE_TREE = "pairwise_tree"
    FIXED_TILE_TREE = "fixed_tile_tree"
    CROSS_RANK_RING = "cross_rank_ring"
    CROSS_RANK_TREE = "cross_rank_tree"


@dataclass(frozen=True, slots=True)
class ReductionTreeSpec:
    axes: tuple[int, ...]
    order_kind: ReductionOrderKind
    tile_extent: int
    accum_dtype: DTypeCode
    rounding_mode: RoundingMode
    saturation_mode: SaturationMode

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"axes": encode(self.axes), "order_kind": encode(self.order_kind), "tile_extent": encode(self.tile_extent), "accum_dtype": encode(self.accum_dtype), "rounding_mode": encode(self.rounding_mode), "saturation_mode": encode(self.saturation_mode)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.axes), wire(self.order_kind), wire(self.tile_extent), wire(self.accum_dtype), wire(self.rounding_mode), wire(self.saturation_mode))


@dataclass(frozen=True, slots=True)
class QuantPlaneSpec:
    scheme: Literal["unquantized", "per_tensor", "per_channel", "per_token", "per_group", "mx_block"]
    storage_dtype: DTypeCode
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    zero_point_dtype: Slot[DTypeCode] = EMPTY_SLOT
    group_axis: Slot[int] = EMPTY_SLOT
    group_origin: int = 0
    group_size: Slot[int] = EMPTY_SLOT
    storage_format: Literal["nd", "nz", "fractal_z", "nc1hwc0", "packed_int4x2"] = "nd"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"scheme": encode(self.scheme), "storage_dtype": encode(self.storage_dtype), "scale_dtype": encode(self.scale_dtype), "zero_point_dtype": encode(self.zero_point_dtype), "group_axis": encode(self.group_axis), "group_origin": encode(self.group_origin), "group_size": encode(self.group_size), "storage_format": encode(self.storage_format)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.scheme), wire(self.storage_dtype), wire(self.scale_dtype), wire(self.zero_point_dtype), wire(self.group_axis), wire(self.group_origin), wire(self.group_size), wire(self.storage_format))


@dataclass(frozen=True, slots=True)
class PackedSubregionSpec:
    sub_role: Literal["q", "k", "v", "gate", "up", "q_nope", "q_pe", "kv_latent", "k_pe", "z", "b", "a"]
    axis: int
    outer_groups: int
    group_stride: int
    inner_offset: int
    inner_extent: int

    def __post_init__(self) -> None:
        if (self.outer_groups < 1 or self.inner_offset < 0 or self.inner_extent < 1
                or self.inner_offset + self.inner_extent > self.group_stride):
            raise ModelingError("invalid_packed_subregion")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "sub_role": encode(self.sub_role),
            "axis": encode(self.axis),
            "outer_groups": encode(self.outer_groups),
            "group_stride": encode(self.group_stride),
            "inner_offset": encode(self.inner_offset),
            "inner_extent": encode(self.inner_extent),
        }


_FP32_REDUCTION = ReductionTreeSpec(
    (-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
)
_BF16_PLANE = QuantPlaneSpec("unquantized", DTypeCode.BF16)


@dataclass(frozen=True, slots=True)
class LinearSemantics:
    family_tag: Literal["linear"] = "linear"
    transpose_a: bool = False
    transpose_b: bool = True
    has_bias: bool = False
    accum_dtype: DTypeCode = DTypeCode.FP32
    rounding_mode: RoundingMode = RoundingMode.RNE
    saturation_mode: SaturationMode = SaturationMode.IEEE_OVERFLOW
    reduction: ReductionTreeSpec = _FP32_REDUCTION
    epilogue_order: tuple[Literal["bias", "activation", "scale", "zero_point", "quantize", "cast", "residual"], ...] = ()
    group_mode: Literal["none", "grouped", "batched"] = "none"
    group_list_encoding: Literal["none", "cumsum", "count", "key_value"] = "none"
    act_quant: QuantPlaneSpec = _BF16_PLANE
    weight_quant: QuantPlaneSpec = _BF16_PLANE
    bias_quant: Slot[QuantPlaneSpec] = EMPTY_SLOT
    output_quant: QuantPlaneSpec = _BF16_PLANE
    packed_subregions: tuple[PackedSubregionSpec, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"family_tag": encode(self.family_tag), "transpose_a": encode(self.transpose_a), "transpose_b": encode(self.transpose_b), "has_bias": encode(self.has_bias), "accum_dtype": encode(self.accum_dtype), "rounding_mode": encode(self.rounding_mode), "saturation_mode": encode(self.saturation_mode), "reduction": encode(self.reduction), "epilogue_order": encode(self.epilogue_order), "group_mode": encode(self.group_mode), "group_list_encoding": encode(self.group_list_encoding), "act_quant": encode(self.act_quant), "weight_quant": encode(self.weight_quant), "bias_quant": encode(self.bias_quant), "output_quant": encode(self.output_quant), "packed_subregions": encode(self.packed_subregions)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.family_tag), wire(self.transpose_a), wire(self.transpose_b), wire(self.has_bias), wire(self.accum_dtype), wire(self.rounding_mode), wire(self.saturation_mode), wire(self.reduction), wire(self.epilogue_order), wire(self.group_mode), wire(self.group_list_encoding), wire(self.act_quant), wire(self.weight_quant), wire(self.bias_quant), wire(self.output_quant), wire(self.packed_subregions))


@dataclass(frozen=True, slots=True)
class ContextParallelSemantics:
    pcp_size: int
    dcp_size: int
    partition_kind: Literal["contiguous_prefix", "ring_zigzag", "kv_head_striped"]
    lse_merge_reduction: ReductionTreeSpec
    causal_chunk_mask: Literal["none", "diagonal_two_chunk", "varlen_prefix"]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pcp_size": encode(self.pcp_size),
            "dcp_size": encode(self.dcp_size),
            "partition_kind": encode(self.partition_kind),
            "lse_merge_reduction": encode(self.lse_merge_reduction),
            "causal_chunk_mask": encode(self.causal_chunk_mask),
        }


@dataclass(frozen=True, slots=True)
class AttentionSemantics:
    variant: Literal["mha_gqa", "mla_lora_q", "mla_direct_q", "mla_absorbed_decode", "sparse_dsa_mla"]
    q_heads_local: int
    kv_heads_local: int
    qk_nope_dim: int
    qk_rope_dim: int
    v_head_dim: int
    kv_lora_rank: Slot[int]
    softmax_scale: float
    score_reduction: ReductionTreeSpec
    mask_kind: Literal["none", "causal", "sliding_window", "prefix_lm", "spec_tree"]
    sliding_window: Slot[int]
    has_attention_sinks: bool
    position_convention: Literal["contiguous_offset", "paged_slot_index"]
    k_cache_plane: QuantPlaneSpec
    v_cache_plane: QuantPlaneSpec
    kv_owner_layer_id: int
    cp_semantics: Slot[ContextParallelSemantics]
    family_tag: Literal["attention"] = "attention"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "variant": encode(self.variant),
            "q_heads_local": encode(self.q_heads_local),
            "kv_heads_local": encode(self.kv_heads_local),
            "qk_nope_dim": encode(self.qk_nope_dim),
            "qk_rope_dim": encode(self.qk_rope_dim),
            "v_head_dim": encode(self.v_head_dim),
            "kv_lora_rank": encode(self.kv_lora_rank),
            "softmax_scale": encode(self.softmax_scale),
            "score_reduction": encode(self.score_reduction),
            "mask_kind": encode(self.mask_kind),
            "sliding_window": encode(self.sliding_window),
            "has_attention_sinks": encode(self.has_attention_sinks),
            "position_convention": encode(self.position_convention),
            "k_cache_plane": encode(self.k_cache_plane),
            "v_cache_plane": encode(self.v_cache_plane),
            "kv_owner_layer_id": encode(self.kv_owner_layer_id),
            "cp_semantics": encode(self.cp_semantics),
            "family_tag": encode(self.family_tag),
        }


@dataclass(frozen=True, slots=True)
class SparseIndexerSemantics:
    indexer_kind: Literal["lightning_fp16", "quant_lightning_int8", "quant_lightning_mxfp4"]
    index_heads: int
    index_dim: int
    selected_topk: int
    sparse_block_size: int
    index_owner_layer_id: int
    score_reduction: ReductionTreeSpec
    family_tag: Literal["sparse_indexer"] = "sparse_indexer"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "indexer_kind": encode(self.indexer_kind),
            "index_heads": encode(self.index_heads),
            "index_dim": encode(self.index_dim),
            "selected_topk": encode(self.selected_topk),
            "sparse_block_size": encode(self.sparse_block_size),
            "index_owner_layer_id": encode(self.index_owner_layer_id),
            "score_reduction": encode(self.score_reduction),
            "family_tag": encode(self.family_tag),
        }


@dataclass(frozen=True, slots=True)
class RotaryPositionalSemantics:
    rope_variant: Literal["neox_1d", "interleaved_1d", "mrope_3d", "yarn_scaled"]
    rotary_dim: int
    section_dims: tuple[int, ...]
    table_mode: Literal["cached_cos_sin_index", "simt_on_the_fly_precompute"]
    family_tag: Literal["rotary"] = "rotary"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rope_variant": encode(self.rope_variant),
            "rotary_dim": encode(self.rotary_dim),
            "section_dims": encode(self.section_dims),
            "table_mode": encode(self.table_mode),
            "family_tag": encode(self.family_tag),
        }


_SITU_OPS_PER_ELEMENT = 9
_SITU_UP_CLIP_OPS_PER_ELEMENT = 3


@dataclass(frozen=True, slots=True)
class ActivationScalarSpec:
    kind: Literal["none", "silu", "swiglu", "geglu", "gelu_tanh", "clipped_swiglu", "sigmoid", "softplus", "situ"]
    alpha: float = 1.0
    beta: float = 0.0
    clamp_limit: Slot[float] = EMPTY_SLOT
    linear_beta: Slot[float] = EMPTY_SLOT

    def operations_per_element(self) -> int:
        if self.kind != "situ":
            raise ModelingError(f"activation_operations_per_element_unsupported:{self.kind}")
        return _SITU_OPS_PER_ELEMENT + _SITU_UP_CLIP_OPS_PER_ELEMENT * self.linear_beta.present

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind),
            "alpha": encode(self.alpha),
            "beta": encode(self.beta),
            "clamp_limit": encode(self.clamp_limit),
            "linear_beta": encode(self.linear_beta),
        }


@dataclass(frozen=True, slots=True)
class CastConversionSpec:
    src_dtype: DTypeCode
    dst_dtype: DTypeCode
    rounding_mode: RoundingMode
    saturation_mode: SaturationMode

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "src_dtype": encode(self.src_dtype),
            "dst_dtype": encode(self.dst_dtype),
            "rounding_mode": encode(self.rounding_mode),
            "saturation_mode": encode(self.saturation_mode),
        }


@dataclass(frozen=True, slots=True)
class NormPointwiseSemantics:
    op_kind: Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm", "pointwise", "cast"]
    eps: Slot[float]
    gamma_offset: float
    has_weight: bool
    has_norm_bias: bool
    residual_order: Literal["none", "pre_add_emit_both", "pre_add_in_place"]
    gated_norm_order: Literal["none", "gate_before_norm", "norm_before_gate"]
    variance_reduction: Slot[ReductionTreeSpec]
    activation: ActivationScalarSpec
    cast_spec: Slot[CastConversionSpec]
    family_tag: Literal["norm_pointwise"] = "norm_pointwise"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"op_kind": encode(self.op_kind), "eps": encode(self.eps), "gamma_offset": encode(self.gamma_offset), "has_weight": encode(self.has_weight), "has_norm_bias": encode(self.has_norm_bias), "residual_order": encode(self.residual_order), "gated_norm_order": encode(self.gated_norm_order), "variance_reduction": encode(self.variance_reduction), "activation": encode(self.activation), "cast_spec": encode(self.cast_spec), "family_tag": encode(self.family_tag)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.op_kind), wire(self.eps), wire(self.gamma_offset), wire(self.has_weight), wire(self.has_norm_bias), wire(self.residual_order), wire(self.gated_norm_order), wire(self.variance_reduction), wire(self.activation), wire(self.cast_spec), wire(self.family_tag))


@dataclass(frozen=True, slots=True)
class RecurrentStatePlaneSpec:
    plane_kind: Literal["gdn_recurrent_ssm", "kda_recurrent_ssm", "mamba_ssm", "short_conv_window"]
    state_shape_per_seq: tuple[int, ...]
    state_dtype: DTypeCode
    owner_layer_id: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "plane_kind": encode(self.plane_kind),
            "state_shape_per_seq": encode(self.state_shape_per_seq),
            "state_dtype": encode(self.state_dtype),
            "owner_layer_id": encode(self.owner_layer_id),
        }


@dataclass(frozen=True, slots=True)
class RecurrentSemantics:
    mechanism: Literal["gdn_chunk_delta", "gdn_recurrent_step", "kda_chunk", "mamba2_ssd", "short_conv_only"]
    q_heads_local: int
    k_heads_local: int
    v_heads_local: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: Slot[int]
    wy_transform_enabled: bool
    ssm_state_plane: Slot[RecurrentStatePlaneSpec]
    conv_state_plane: Slot[RecurrentStatePlaneSpec]
    family_tag: Literal["recurrent"] = "recurrent"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "mechanism": encode(self.mechanism),
            "q_heads_local": encode(self.q_heads_local),
            "k_heads_local": encode(self.k_heads_local),
            "v_heads_local": encode(self.v_heads_local),
            "head_k_dim": encode(self.head_k_dim),
            "head_v_dim": encode(self.head_v_dim),
            "conv_kernel_size": encode(self.conv_kernel_size),
            "wy_transform_enabled": encode(self.wy_transform_enabled),
            "ssm_state_plane": encode(self.ssm_state_plane),
            "conv_state_plane": encode(self.conv_state_plane),
            "family_tag": encode(self.family_tag),
        }


RouterScoreTransform: TypeAlias = Literal["softmax", "sigmoid", "sqrtsoftplus", "identity"]
RouterScoreDomain: TypeAlias = Literal["full_experts_before_gather", "selected_topk_after_gather"]
RouterDenominatorMode: TypeAlias = Literal[
    "none", "plain_sum", "sum_plus_eps", "max_sum_finfo_tiny", "max_sum_explicit_floor",
]


@dataclass(frozen=True, slots=True)
class TopkScoreSelector:
    selector_kind: Literal["flat_topk"] = "flat_topk"
    score_fn: Literal["softmax", "sigmoid", "identity"] = "softmax"
    use_correction_bias: bool = False
    top_k: int = 2
    tie_break: Literal["lowest_expert_id"] = "lowest_expert_id"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "selector_kind": encode(self.selector_kind),
            "score_fn": encode(self.score_fn),
            "use_correction_bias": encode(self.use_correction_bias),
            "top_k": encode(self.top_k),
            "tie_break": encode(self.tie_break),
        }


@dataclass(frozen=True, slots=True)
class GroupedTopkScoreSelector:
    selector_kind: Literal["grouped_topk"] = "grouped_topk"
    score_fn: Literal["softmax", "sigmoid"] = "sigmoid"
    num_expert_groups: int = 8
    topk_group: int = 4
    group_knob_top_m: int = 2
    use_correction_bias: bool = True
    top_k: int = 8

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "selector_kind": encode(self.selector_kind),
            "score_fn": encode(self.score_fn),
            "num_expert_groups": encode(self.num_expert_groups),
            "topk_group": encode(self.topk_group),
            "group_knob_top_m": encode(self.group_knob_top_m),
            "use_correction_bias": encode(self.use_correction_bias),
            "top_k": encode(self.top_k),
        }


@dataclass(frozen=True, slots=True)
class HashTableIdSelector:
    selector_kind: Literal["hash_table"] = "hash_table"
    hash_modulus: int = 256
    top_k: int = 2

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "selector_kind": encode(self.selector_kind),
            "hash_modulus": encode(self.hash_modulus),
            "top_k": encode(self.top_k),
        }


@dataclass(frozen=True, slots=True)
class ExpertLogitWeightLaw:
    law_kind: Literal["expert_logit"] = "expert_logit"
    score_fn: Literal["softmax", "sigmoid", "sqrtsoftplus", "identity"] = "softmax"
    score_domain: Literal["full_experts_before_gather", "selected_topk_after_gather"] = "full_experts_before_gather"
    renormalize_selected: bool = True
    denom_mode: Literal[
        "none",
        "plain_sum",
        "sum_plus_eps",
        "max_sum_finfo_tiny",
        "max_sum_explicit_floor",
    ] = "plain_sum"
    explicit_eps: float = 0.0
    routed_scaling_factor: float = 1.0
    compute_dtype: DTypeCode = DTypeCode.FP32

    def __post_init__(self) -> None:
        if (not isfinite(self.explicit_eps) or self.explicit_eps < 0
                or not isfinite(self.routed_scaling_factor)):
            raise ModelingError("invalid_moe_weight_law_constants")
        if self.denom_mode == "max_sum_explicit_floor" and self.explicit_eps <= 0:
            raise ModelingError("moe_weight_law_requires_positive_floor")
        if self.compute_dtype not in (DTypeCode.FP16, DTypeCode.BF16, DTypeCode.FP32):
            raise ModelingError("invalid_moe_weight_compute_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "law_kind": encode(self.law_kind),
            "score_fn": encode(self.score_fn),
            "score_domain": encode(self.score_domain),
            "renormalize_selected": encode(self.renormalize_selected),
            "denom_mode": encode(self.denom_mode),
            "explicit_eps": encode(self.explicit_eps),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
            "compute_dtype": encode(self.compute_dtype),
        }


@dataclass(frozen=True, slots=True)
class UniformConstantWeightLaw:
    constant_weight: float
    law_kind: Literal["uniform_constant"] = "uniform_constant"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "constant_weight": encode(self.constant_weight),
            "law_kind": encode(self.law_kind),
        }


@dataclass(frozen=True, slots=True)
class OrderedTokenChoiceTable:
    num_tokens: int
    top_k: int
    ordered_expert_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if (self.num_tokens < 0 or self.top_k < 0 or len(self.ordered_expert_ids) != self.num_tokens
                or any(len(ids) != self.top_k for ids in self.ordered_expert_ids)):
            raise ModelingError("moe_choice_table_shape_mismatch")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "num_tokens": encode(self.num_tokens),
            "top_k": encode(self.top_k),
            "ordered_expert_ids": encode(self.ordered_expert_ids),
        }


MoeSelector: TypeAlias = TopkScoreSelector | GroupedTopkScoreSelector | HashTableIdSelector
MoeWeightLaw: TypeAlias = ExpertLogitWeightLaw | UniformConstantWeightLaw


@dataclass(frozen=True, slots=True)
class MoeRoutingSemantics:
    phase: Literal["gate_select", "permute_pack", "dispatch_comm", "combine_comm", "unpermute_unpack"]
    num_logical_experts: int
    num_physical_experts: int
    local_expert_slot_ids: tuple[int, ...]
    id_selector: TopkScoreSelector | GroupedTopkScoreSelector | HashTableIdSelector
    weight_law: ExpertLogitWeightLaw | UniformConstantWeightLaw
    zero_expert_count: int = 0
    choice_witness: Slot[OrderedTokenChoiceTable] = EMPTY_SLOT
    family_tag: Literal["moe_routing"] = "moe_routing"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "phase": encode(self.phase),
            "num_logical_experts": encode(self.num_logical_experts),
            "num_physical_experts": encode(self.num_physical_experts),
            "local_expert_slot_ids": encode(self.local_expert_slot_ids),
            "id_selector": encode(self.id_selector),
            "weight_law": encode(self.weight_law),
            "zero_expert_count": encode(self.zero_expert_count),
            "choice_witness": encode(self.choice_witness),
            "family_tag": encode(self.family_tag),
        }


@dataclass(frozen=True, slots=True)
class SpeculationSamplingSemantics:
    family_tag: Literal["speculation_sampling"] = field(default="speculation_sampling", kw_only=True)
    phase: Literal["draft_propose", "target_verify", "rejection_resample", "eagle_hidden_prenorm", "mtp_eh_proj"]
    consumes_rng: bool
    bonus_token_policy: Literal["none", "target_greedy", "target_sample"]
    num_speculative_tokens: int
    draft_tree_width: int = 1

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag),
            "phase": encode(self.phase),
            "consumes_rng": encode(self.consumes_rng),
            "bonus_token_policy": encode(self.bonus_token_policy),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "draft_tree_width": encode(self.draft_tree_width),
        }


@dataclass(frozen=True, slots=True)
class EmbeddingSemantics:
    family_tag: Literal["embedding"] = field(default="embedding", kw_only=True)
    vocab_start_index: int
    vocab_end_index: int
    padding_width: int
    scale_factor: float = 1.0
    vocab_tp_group_ranks: tuple[int, ...] = ()
    is_output_head: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag),
            "vocab_start_index": encode(self.vocab_start_index),
            "vocab_end_index": encode(self.vocab_end_index),
            "padding_width": encode(self.padding_width),
            "scale_factor": encode(self.scale_factor),
            "vocab_tp_group_ranks": encode(self.vocab_tp_group_ranks),
            "is_output_head": encode(self.is_output_head),
        }


@dataclass(frozen=True, slots=True)
class AuxiliaryModelSemantics:
    family_tag: Literal["auxiliary_model"] = field(default="auxiliary_model", kw_only=True)
    aux_kind: Literal["vit_patch_conv", "vit_merger", "dit_adaln", "dit_cross_attn", "engram_lookup"]
    patch_grid: tuple[int, ...] = field(default_factory=tuple)
    modulation_dim: int = 0
    reduction: Slot[ReductionTreeSpec] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag),
            "aux_kind": encode(self.aux_kind),
            "patch_grid": encode(self.patch_grid),
            "modulation_dim": encode(self.modulation_dim),
            "reduction": encode(self.reduction),
        }


@dataclass(frozen=True, slots=True)
class CollectiveSemantics:
    family_tag: Literal["collective"] = field(default="collective", kw_only=True)
    collective_kind: Literal["allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer"]
    comm_domain: MeshAxisName
    ordered_group_ranks: tuple[int, ...]
    reduction: Slot[ReductionTreeSpec] = EMPTY_SLOT
    peer_bytes_matrix: tuple[tuple[int, ...], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag),
            "collective_kind": encode(self.collective_kind),
            "comm_domain": encode(self.comm_domain),
            "ordered_group_ranks": encode(self.ordered_group_ranks),
            "reduction": encode(self.reduction),
            "peer_bytes_matrix": encode(self.peer_bytes_matrix),
        }


VectorPrimitive: TypeAlias = Literal[
    "unary", "binary", "compare", "select", "reduce", "cast", "fill", "broadcast", "indexed_move",
]
VectorPipeWork: TypeAlias = Literal["alu", "sfu", "reduce", "cast", "sort", "move"]
VectorOperation: TypeAlias = Literal[
    "abs", "not", "neg", "tanh", "sigmoid", "exp", "rsqrt", "exponent", "mx_reciprocal",
    "add", "sub", "mul", "div", "min", "max", "and", "or", "mx_scale", "mx_exponent",
    "eq", "ne", "lt", "le", "gt", "ge",
    "where",
    "sum", "sort", "topk",
    "convert",
    "constant",
    "expand",
    "copy", "slice", "pad", "gather", "scatter",
]

_VECTOR_OPERATIONS: Mapping[VectorPrimitive, frozenset[VectorOperation]] = MappingProxyType({
    "unary": frozenset({"abs", "not", "neg", "tanh", "sigmoid", "exp", "rsqrt", "exponent", "mx_reciprocal"}),
    "binary": frozenset({"add", "sub", "mul", "div", "min", "max", "and", "or", "mx_scale", "mx_exponent"}),
    "compare": frozenset({"eq", "ne", "lt", "le", "gt", "ge"}),
    "select": frozenset({"where"}),
    "reduce": frozenset({"sum", "max", "sort", "topk"}),
    "cast": frozenset({"convert"}),
    "fill": frozenset({"constant"}),
    "broadcast": frozenset({"expand"}),
    "indexed_move": frozenset({"copy", "slice", "pad", "gather", "scatter"}),
})
_VECTOR_ARITY: Mapping[VectorPrimitive, int] = MappingProxyType({
    "unary": 1, "binary": 2, "compare": 2, "select": 3, "reduce": 1,
    "cast": 1, "fill": 1, "broadcast": 1, "indexed_move": 1,
})


@dataclass(frozen=True, slots=True)
class VectorTermBinding:
    """An SSA definition. String operands name inputs or earlier definitions."""

    result: str
    kind: VectorPrimitive
    operation: VectorOperation
    operands: tuple[str | bool | int | float, ...]
    iteration_shape: tuple[int, ...]
    dtype: DTypeCode
    result_dtype: Slot[DTypeCode] = EMPTY_SLOT
    result_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    conversion: Slot[CastConversionSpec] = EMPTY_SLOT
    reduction: Slot[ReductionTreeSpec] = EMPTY_SLOT
    source_index: Slot[BitAffineIndexMap] = EMPTY_SLOT
    destination_index: Slot[BitAffineIndexMap] = EMPTY_SLOT
    selected: int = 0

    def __post_init__(self) -> None:
        arity = 2 if (self.kind == "indexed_move" and self.operation in {
            "pad", "gather", "scatter",
        }) else _VECTOR_ARITY[self.kind]
        if (not self.result or self.operation not in _VECTOR_OPERATIONS[self.kind]
                or len(self.operands) != arity or any(extent < 0 for extent in self.iteration_shape)
                or self.conversion.present != (self.kind == "cast")
                or self.reduction.present != (self.kind == "reduce")
                or (self.operation == "topk") != (self.selected > 0)):
            raise ModelingError(f"invalid_vector_term:{self.result}:{self.operation}")
        if self.reduction.present:
            axes = self.reduction.value.axes
            rank = len(self.iteration_shape)
            if not axes or any(not -rank <= axis < rank for axis in axes) or len({axis % rank for axis in axes}) != len(axes):
                raise ModelingError(f"invalid_vector_reduction_axes:{self.result}")

    @property
    def output_dtype(self) -> DTypeCode:
        return self.conversion.value.dst_dtype if self.conversion.present else self.result_dtype.value_or(self.dtype)

    @property
    def reduction_extent(self) -> int:
        return prod(self.iteration_shape[axis] for axis in self.reduction.value.axes) if self.reduction.present else 1

    @property
    def output_shape(self) -> tuple[int, ...]:
        if self.result_shape.present:
            return self.result_shape.value
        if self.reduction.present and self.operation not in {"sort", "topk"}:
            axes = {axis % len(self.iteration_shape) for axis in self.reduction.value.axes}
            return tuple(extent for axis, extent in enumerate(self.iteration_shape) if axis not in axes)
        return self.iteration_shape

    @property
    def pipe_work(self) -> VectorPipeWork:
        if self.operation in {"tanh", "sigmoid", "exp", "rsqrt"}:
            return "sfu"
        if self.operation in {"sort", "topk"}:
            return "sort"
        if self.kind in {"cast", "reduce"}:
            return self.kind
        if self.kind in {"broadcast", "indexed_move"}:
            return "move"
        return "alu"

    @property
    def operations(self) -> int:
        elements = prod(self.iteration_shape)
        if self.pipe_work == "reduce":
            return elements - prod(self.output_shape) if elements else 0
        return 0 if self.pipe_work == "move" else elements

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"result": encode(self.result), "kind": encode(self.kind), "operation": encode(self.operation), "operands": encode(self.operands), "iteration_shape": encode(self.iteration_shape), "dtype": encode(self.dtype), "result_dtype": encode(self.result_dtype), "result_shape": encode(self.result_shape), "conversion": encode(self.conversion), "reduction": encode(self.reduction), "source_index": encode(self.source_index), "destination_index": encode(self.destination_index), "selected": encode(self.selected)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.result), wire(self.kind), wire(self.operation), wire(self.operands), wire(self.iteration_shape), wire(self.dtype), wire(self.result_dtype), wire(self.result_shape), wire(self.conversion), wire(self.reduction), wire(self.source_index), wire(self.destination_index), wire(self.selected))


class _IndexedTransfer(StrEnum):
    GATHER = "gather"
    SCATTER = "scatter"


@dataclass(frozen=True, slots=True)
class VectorSemantics:
    """One launch's operations and its materialized input and output bindings."""

    inputs: tuple[tuple[PortName, TensorPortContract], ...]
    terms: tuple[VectorTermBinding, ...]
    outputs: tuple[tuple[PortName, TensorPortContract], ...]
    situ: Slot[ActivationScalarSpec] = EMPTY_SLOT
    independent_rows: int = 0
    row_index_stream: Slot[PortName] = EMPTY_SLOT
    family_tag: Literal["vector"] = field(default="vector", init=False)

    def __post_init__(self) -> None:
        defined = {name.value for name, _ in self.inputs}
        if len(defined) != len(self.inputs) or self.independent_rows < 0:
            raise ModelingError("duplicate_vector_input")
        if self.row_index_stream.present:
            self._validate_row_index_stream()
        for term in self.terms:
            if term.result in defined or any(isinstance(arg, str) and arg not in defined for arg in term.operands):
                raise ModelingError(f"invalid_vector_ssa_definition:{term.result}")
            defined.add(term.result)
        if (any(name.value not in defined for name, _ in self.outputs)
                or len({port.port_name for _, port in self.outputs}) != len(self.outputs)):
            raise ModelingError("invalid_vector_output_binding")

    def _validate_row_index_stream(self) -> None:
        """Only indices consumed row by row can share the independent row schedule."""
        name = self.row_index_stream.value
        indices = tuple(port for key, port in self.inputs if key == name)
        uses = tuple(term for term in self.terms if name.value in term.operands)
        if (not self.independent_rows or not indices or not uses
                or indices[0].dtype not in {DTypeCode.INT32, DTypeCode.INT64}
                or len(indices[0].logical_shape) != 1 or indices[0].logical_shape[0] < self.independent_rows
                or any(term.operation not in {_IndexedTransfer.GATHER.value, _IndexedTransfer.SCATTER.value}
                       or term.operands[1] != name.value or term.operands[0] == name.value
                       or term.iteration_shape[:1] != (self.independent_rows,) for term in uses)):
            raise ModelingError(f"invalid_vector_row_index_stream:{name.value}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag), "inputs": encode(self.inputs), "terms": encode(self.terms),
            "outputs": encode(self.outputs), "situ": encode(self.situ), "independent_rows": encode(self.independent_rows),
            "row_index_stream": encode(self.row_index_stream),
        }


# The operator projection commits to this closed algebraic union independently
# of execution placement and external diagnostic evidence.
OpAlgebraicSemantics: TypeAlias = (
    LinearSemantics | AttentionSemantics | SparseIndexerSemantics | RotaryPositionalSemantics
    | NormPointwiseSemantics | RecurrentSemantics | MoeRoutingSemantics | SpeculationSamplingSemantics
    | EmbeddingSemantics | AuxiliaryModelSemantics | CollectiveSemantics | TransferOffloadSemantics | VectorSemantics
)
OP_SEMANTICS_FAMILY_TAGS: frozenset[str] = frozenset({
    "linear", "attention", "sparse_indexer", "rotary", "norm_pointwise", "recurrent", "moe_routing",
    "speculation_sampling", "embedding", "auxiliary_model", "collective", "transfer_offload", "vector",
})

_FP16_TINY = 2.0 ** -14
_BF16_FP32_TINY = 2.0 ** -126


def _fp16(value: float) -> float:
    try:
        decoded: tuple[float, ...] = unpack(">e", pack(">e", value))
    except OverflowError:
        return copysign(float("inf"), value)
    return decoded[0]


def _scalar_score(logit: float, transform: RouterScoreTransform) -> float:
    match transform:
        case "sigmoid":
            z = exp(-abs(logit))
            return 1 / (1 + z) if logit >= 0 else z / (1 + z)
        case "sqrtsoftplus":
            return sqrt(max(logit, 0.0) + log1p(exp(-abs(logit))))
        case "identity":
            return logit
        case "softmax":
            raise ModelingError("softmax_requires_score_domain")


def evaluate_moe_routing_weights(
    logits: tuple[float, ...], selected_ids: tuple[int, ...],
    weight_law: ExpertLogitWeightLaw | UniformConstantWeightLaw,
) -> tuple[float, ...]:
    """Evaluate selected expert weights in choice order with the declared denominator."""
    if isinstance(weight_law, UniformConstantWeightLaw):
        return (weight_law.constant_weight,) * len(selected_ids)
    if any(type(index) is not int or not 0 <= index < len(logits) for index in selected_ids):
        raise ModelingError("moe_selected_expert_out_of_range")
    if not selected_ids:
        return ()
    if any(not isfinite(logit) for logit in logits):
        raise ModelingError("moe_weight_requires_finite_logits")

    selected = tuple(logits[index] for index in selected_ids)
    if weight_law.score_fn == "softmax":
        domain = logits if weight_law.score_domain == "full_experts_before_gather" else selected
        shift = max(domain)
        total = fsum(exp(logit - shift) for logit in domain)
        weights = tuple(exp(logit - shift) / total for logit in selected)
    else:
        weights = tuple(_scalar_score(logit, weight_law.score_fn) for logit in selected)
    fp16 = weight_law.compute_dtype is DTypeCode.FP16
    if fp16:
        weights = tuple(map(_fp16, weights))

    if weight_law.renormalize_selected and weight_law.denom_mode != "none":
        total = fsum(weights)
        if fp16:
            total = _fp16(total)
        match weight_law.denom_mode:
            case "plain_sum":
                denominator = total
            case "sum_plus_eps":
                eps = _fp16(weight_law.explicit_eps) if fp16 else weight_law.explicit_eps
                denominator = total + eps
            case "max_sum_finfo_tiny":
                denominator = max(total, _FP16_TINY if fp16 else _BF16_FP32_TINY)
            case "max_sum_explicit_floor":
                denominator = max(total, weight_law.explicit_eps)
        if fp16:
            denominator = _fp16(denominator)
        if denominator == 0:
            if any(weights):
                raise ModelingError("moe_weight_denominator_zero")
            return (0.0,) * len(weights)
        weights = tuple(weight / denominator for weight in weights)
        if fp16:
            weights = tuple(map(_fp16, weights))
    scaled = tuple(weight * weight_law.routed_scaling_factor for weight in weights)
    return tuple(map(_fp16, scaled)) if fp16 else scaled
