# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed caller declarations for operator lowering, replay, and structure projection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from . import op_enums
from .bindings import CanonicalBytesEncoder, CanonicalValueEncoder, DTypeCode, ModelingError
from .domain_types import (
    AxisName,
    BufferName,
    CommunicatorId,
    KernelId,
    NodeId,
    PortName,
    RegionId,
    ResourceKey,
    SymbolName,
)
from .leaf_program import LeafStageSpec
from .leaf_specs import (
    AttentionKernelSpec,
    CandidateMergeParams,
    CollectiveKernelSpec,
    CompressionPoolParams,
    DcpLseMergeParams,
    DiffusionKernelSpec,
    GroupedMatrixParams,
    HyperConnKernelSpec,
    KdaCallerAbi,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    MxQuantEpilogueParams,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
)
from .total_values import EMPTY_SLOT, JsonObject, Slot

MatrixVariant: TypeAlias = Literal[
    "dense_gemm", "grouped_gemm", "grouped_swiglu_quant", "dequant_swiglu_quant",
    "w4a8_gemm", "mxfp4_gemm", "mxfp8_gemm", "gate_up_situ_mx", "dual_batch_moe",
]
CollectiveOp: TypeAlias = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer",
]


@dataclass(frozen=True, slots=True)
class MatrixTilingDeclaration:
    """Split-K and operand tile geometry requested by the caller."""
    split_k: Slot[int] = EMPTY_SLOT
    tile_m: Slot[int] = EMPTY_SLOT
    tile_n: Slot[int] = EMPTY_SLOT
    tile_k: Slot[int] = EMPTY_SLOT
    l2_weight_cache_disable: Slot[bool] = EMPTY_SLOT
    tile_shape: Slot[tuple[int, int, int]] = EMPTY_SLOT
    l1_tile_shape: Slot[tuple[int, int, int]] = EMPTY_SLOT
    l0_tile_shape: Slot[tuple[int, int, int]] = EMPTY_SLOT
    mutex_stages: Slot[tuple[int, int, int, int, int]] = EMPTY_SLOT
    simt_thread_block_dim: Slot[tuple[int, int, int]] = EMPTY_SLOT
    swizzle_offsets: tuple[int, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "split_k": encode(self.split_k), "tile_m": encode(self.tile_m), "tile_n": encode(self.tile_n), "tile_k": encode(self.tile_k),
            "l2_weight_cache_disable": encode(self.l2_weight_cache_disable), "tile_shape": encode(self.tile_shape),
            "l1_tile_shape": encode(self.l1_tile_shape), "l0_tile_shape": encode(self.l0_tile_shape),
            "mutex_stages": encode(self.mutex_stages), "simt_thread_block_dim": encode(self.simt_thread_block_dim), "swizzle_offsets": encode(self.swizzle_offsets),
        }


@dataclass(frozen=True, slots=True)
class WeightByteRange:
    """Half-open byte interval within a backing weight allocation."""
    start: int
    stop: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"start": encode(self.start), "stop": encode(self.stop)}


@dataclass(frozen=True, slots=True)
class MatrixBackingDeclaration:
    """Weight identity and source storage geometry used by template replay."""
    tensor_version: Slot[int] = EMPTY_SLOT
    weight_tensor_version: Slot[int] = EMPTY_SLOT
    mx_scale_group: Slot[int] = EMPTY_SLOT
    weight_is_dynamic: Slot[bool] = EMPTY_SLOT
    weight_representation: Slot[op_enums.WeightRepresentation] = EMPTY_SLOT
    weight_offset_format: Slot[op_enums.WeightOffsetFormat] = EMPTY_SLOT
    dequant_weight_scale_format: Slot[op_enums.ScaleFormat] = EMPTY_SLOT
    prepared_checkpoint_weight_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    prepared_checkpoint_weight_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    allocation_id: Slot[BufferName] = EMPTY_SLOT
    weight_ranges: tuple[WeightByteRange, ...] = ()
    weight_scale_producer: Slot[NodeId] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "tensor_version": encode(self.tensor_version), "weight_tensor_version": encode(self.weight_tensor_version), "mx_scale_group": encode(self.mx_scale_group),
            "weight_is_dynamic": encode(self.weight_is_dynamic), "weight_representation": encode(self.weight_representation),
            "weight_offset_format": encode(self.weight_offset_format), "dequant_weight_scale_format": encode(self.dequant_weight_scale_format),
            "prepared_checkpoint_weight_layout": encode(self.prepared_checkpoint_weight_layout),
            "prepared_checkpoint_weight_block": encode(self.prepared_checkpoint_weight_block), "allocation_id": encode(self.allocation_id),
            "weight_ranges": encode(self.weight_ranges), "weight_scale_producer": encode(self.weight_scale_producer),
        }


@dataclass(frozen=True, slots=True)
class CatlassProblemDeclaration:
    """Explicit matrix problem override for catalog replay."""
    m: int
    n: int
    k: int
    physical_m: Slot[int] = EMPTY_SLOT
    b_base_byte: Slot[int] = EMPTY_SLOT
    b_version: Slot[int] = EMPTY_SLOT
    has_bias: Slot[bool] = EMPTY_SLOT
    dtype_a: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    dtype_b: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    dtype_c: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    dtype_acc: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    a_id: Slot[NodeId] = EMPTY_SLOT
    b_id: Slot[NodeId] = EMPTY_SLOT
    c_id: Slot[NodeId] = EMPTY_SLOT
    mx_mode: Slot[op_enums.MxMode] = EMPTY_SLOT
    indices_id: Slot[NodeId] = EMPTY_SLOT
    groups: Slot[tuple[int, ...]] = EMPTY_SLOT
    indices: Slot[tuple[int, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "m": encode(self.m), "n": encode(self.n), "k": encode(self.k), "physical_m": encode(self.physical_m), "b_base_byte": encode(self.b_base_byte),
            "b_version": encode(self.b_version), "has_bias": encode(self.has_bias), "dtype_a": encode(self.dtype_a), "dtype_b": encode(self.dtype_b),
            "dtype_c": encode(self.dtype_c), "dtype_acc": encode(self.dtype_acc), "a_id": encode(self.a_id), "b_id": encode(self.b_id), "c_id": encode(self.c_id),
            "mx_mode": encode(self.mx_mode), "indices_id": encode(self.indices_id), "groups": encode(self.groups), "indices": encode(self.indices),
        }


@dataclass(frozen=True, slots=True)
class EvgVisitorDeclaration:
    """Named epilogue visitor with ordered argument and dependency edges."""
    node_id: str
    kind: op_enums.EvgKind
    dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    aux_tensor_id: Slot[NodeId] = EMPTY_SLOT
    scalar_param: Slot[float] = EMPTY_SLOT
    inputs: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"node_id": encode(self.node_id), "kind": encode(self.kind),
                "dtype": encode(self.dtype), "layout": encode(self.layout),
                "aux_tensor_id": encode(self.aux_tensor_id), "scalar_param": encode(self.scalar_param),
                "inputs": encode(self.inputs)}


@dataclass(frozen=True, slots=True)
class MatrixExecutionDeclaration:
    """Matrix geometry, grouping, and quantized epilogue supplied before lowering."""
    matrix_capacity_rows: Slot[int] = EMPTY_SLOT
    routed_rows: Slot[int] = EMPTY_SLOT
    zero_expert_num: Slot[int] = EMPTY_SLOT
    enable_unit_flag: Slot[bool] = EMPTY_SLOT
    l1_resident_slot_match: Slot[bool] = EMPTY_SLOT
    b_transposed: Slot[bool] = EMPTY_SLOT
    activation_scale_pack: Slot[op_enums.ScalePack] = EMPTY_SLOT
    weight_scale_pack: Slot[op_enums.ScalePack] = EMPTY_SLOT
    native_matrix_mode: Slot[op_enums.NativeMatrixMode] = EMPTY_SLOT
    dtype_c: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    dtype_acc: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    quant_category: Slot[ResourceKey] = EMPTY_SLOT
    matrix_output_contract: Slot[op_enums.MatrixOutputContract] = EMPTY_SLOT
    matrix_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    matrix_input_capacity_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    matrix_output_capacity_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    group_list_values: Slot[tuple[int, ...]] = EMPTY_SLOT
    expert_rows: Slot[tuple[int, ...]] = EMPTY_SLOT
    rows_by_expert: Slot[tuple[int, ...]] = EMPTY_SLOT
    variant: Slot[MatrixVariant] = EMPTY_SLOT
    tiling: Slot[MatrixTilingDeclaration] = EMPTY_SLOT
    backing: Slot[MatrixBackingDeclaration] = EMPTY_SLOT
    grouped: Slot[GroupedMatrixParams] = EMPTY_SLOT
    mx_quant: Slot[MxQuantEpilogueParams] = EMPTY_SLOT
    catlass_problem: Slot[CatlassProblemDeclaration] = EMPTY_SLOT
    evg_tree: tuple[EvgVisitorDeclaration, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "matrix_capacity_rows": encode(self.matrix_capacity_rows), "routed_rows": encode(self.routed_rows), "zero_expert_num": encode(self.zero_expert_num),
            "enable_unit_flag": encode(self.enable_unit_flag), "l1_resident_slot_match": encode(self.l1_resident_slot_match), "b_transposed": encode(self.b_transposed),
            "activation_scale_pack": encode(self.activation_scale_pack), "weight_scale_pack": encode(self.weight_scale_pack),
            "native_matrix_mode": encode(self.native_matrix_mode), "dtype_c": encode(self.dtype_c), "dtype_acc": encode(self.dtype_acc),
            "quant_category": encode(self.quant_category), "matrix_output_contract": encode(self.matrix_output_contract), "matrix_shape": encode(self.matrix_shape),
            "matrix_input_capacity_shape": encode(self.matrix_input_capacity_shape), "matrix_output_capacity_shape": encode(self.matrix_output_capacity_shape),
            "group_list_values": encode(self.group_list_values), "expert_rows": encode(self.expert_rows), "rows_by_expert": encode(self.rows_by_expert),
            "variant": encode(self.variant), "tiling": encode(self.tiling), "backing": encode(self.backing), "grouped": encode(self.grouped),
            "mx_quant": encode(self.mx_quant), "catlass_problem": encode(self.catlass_problem), "evg_tree": encode(self.evg_tree),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.matrix_capacity_rows), wire(self.routed_rows), wire(self.zero_expert_num),
            wire(self.enable_unit_flag), wire(self.l1_resident_slot_match), wire(self.b_transposed),
            wire(self.activation_scale_pack), wire(self.weight_scale_pack), wire(self.native_matrix_mode),
            wire(self.dtype_c), wire(self.dtype_acc), wire(self.quant_category), wire(self.matrix_output_contract),
            wire(self.matrix_shape), wire(self.matrix_input_capacity_shape), wire(self.matrix_output_capacity_shape),
            wire(self.group_list_values), wire(self.expert_rows), wire(self.rows_by_expert), wire(self.variant),
            wire(self.tiling), wire(self.backing), wire(self.grouped), wire(self.mx_quant),
            wire(self.catlass_problem), wire(self.evg_tree),
        )


@dataclass(frozen=True, slots=True)
class Mc2RoutingDeclaration:
    width: Slot[int] = EMPTY_SLOT
    experts: Slot[int] = EMPTY_SLOT
    ep: Slot[int] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    global_bs: Slot[int] = EMPTY_SLOT
    shared_expert_ranks: Slot[int] = EMPTY_SLOT
    route_rank: Slot[int] = EMPTY_SLOT
    enable_group_send: Slot[bool] = EMPTY_SLOT
    is_scaling_down: Slot[bool] = EMPTY_SLOT
    has_smooth_scale: Slot[bool] = EMPTY_SLOT
    route_reverse: Slot[bool] = EMPTY_SLOT
    dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    payload_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    input_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    payload_basis: Slot[op_enums.MoeRoutingBasis] = EMPTY_SLOT
    moe_expected_pairing: Slot[op_enums.MoeExpectedPairing] = EMPTY_SLOT
    source_assignments: Slot[float] = EMPTY_SLOT
    received_assignments: Slot[float] = EMPTY_SLOT
    source_tokens: Slot[float] = EMPTY_SLOT
    valid_source_tokens: Slot[float] = EMPTY_SLOT
    uniform_payload_bytes: Slot[float] = EMPTY_SLOT
    kind: Slot[Literal["dispatch", "combine"]] = EMPTY_SLOT
    dispatch_quant: Slot[Literal["none", "mx", "per_token_int8"]] = EMPTY_SLOT
    comm_quant_mode: Slot[int] = EMPTY_SLOT
    route_matrix: tuple[tuple[int, ...], ...] = ()
    route_matrix_bytes: tuple[tuple[float, ...], ...] = ()
    source_token_mask: Slot[tuple[int, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "width": encode(self.width), "experts": encode(self.experts), "ep": encode(self.ep), "top_k": encode(self.top_k), "global_bs": encode(self.global_bs),
            "shared_expert_ranks": encode(self.shared_expert_ranks), "route_rank": encode(self.route_rank), "enable_group_send": encode(self.enable_group_send),
            "is_scaling_down": encode(self.is_scaling_down), "has_smooth_scale": encode(self.has_smooth_scale), "route_reverse": encode(self.route_reverse),
            "dtype": encode(self.dtype), "payload_dtype": encode(self.payload_dtype), "input_dtype": encode(self.input_dtype),
            "payload_basis": encode(self.payload_basis), "moe_expected_pairing": encode(self.moe_expected_pairing),
            "source_assignments": encode(self.source_assignments), "received_assignments": encode(self.received_assignments),
            "source_tokens": encode(self.source_tokens), "valid_source_tokens": encode(self.valid_source_tokens),
            "uniform_payload_bytes": encode(self.uniform_payload_bytes), "kind": encode(self.kind),
            "dispatch_quant": encode(self.dispatch_quant), "comm_quant_mode": encode(self.comm_quant_mode),
            "route_matrix": encode(self.route_matrix), "route_matrix_bytes": encode(self.route_matrix_bytes), "source_token_mask": encode(self.source_token_mask),
        }


@dataclass(frozen=True, slots=True)
class Mc2MatrixDeclaration:
    """Tensor-parallel MC2 matrix partition and buffering."""
    tokens_local: Slot[int] = EMPTY_SLOT
    internal_chunks: Slot[int] = EMPTY_SLOT
    independent_buffers: Slot[bool] = EMPTY_SLOT
    padding: Slot[Literal["none", "right_to_tp"]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"tokens_local": encode(self.tokens_local), "internal_chunks": encode(self.internal_chunks),
                "independent_buffers": encode(self.independent_buffers), "padding": encode(self.padding)}


@dataclass(frozen=True, slots=True)
class CollectiveExecutionDeclaration:
    """Collective transport work with explicit chunking and rank placement."""
    collective_call_ordinal: Slot[int] = EMPTY_SLOT
    split_dtype_bytes: Slot[int] = EMPTY_SLOT
    root_rank: Slot[int] = EMPTY_SLOT
    collective_barrier: Slot[bool] = EMPTY_SLOT
    split_pinned: Slot[bool] = EMPTY_SLOT
    split_non_blocking: Slot[bool] = EMPTY_SLOT
    collective_call_id: Slot[str] = EMPTY_SLOT
    collective_connection_id: Slot[str] = EMPTY_SLOT
    topology_route: Slot[str] = EMPTY_SLOT
    explicit_group_ranks: Slot[tuple[int, ...]] = EMPTY_SLOT
    send_split_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT
    recv_split_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT
    collective_op: Slot[CollectiveOp] = EMPTY_SLOT
    hccl_expansion_mode: Slot[Literal["AICPU", "AIV", "HOST"]] = EMPTY_SLOT
    collective_communicator: Slot[CommunicatorId] = EMPTY_SLOT
    protocol: Slot[CollectiveKernelSpec] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "collective_call_ordinal": encode(self.collective_call_ordinal), "split_dtype_bytes": encode(self.split_dtype_bytes), "root_rank": encode(self.root_rank),
            "collective_barrier": encode(self.collective_barrier), "split_pinned": encode(self.split_pinned), "split_non_blocking": encode(self.split_non_blocking),
            "collective_call_id": encode(self.collective_call_id), "collective_connection_id": encode(self.collective_connection_id),
            "topology_route": encode(self.topology_route), "explicit_group_ranks": encode(self.explicit_group_ranks), "send_split_sizes": encode(self.send_split_sizes),
            "recv_split_sizes": encode(self.recv_split_sizes), "collective_op": encode(self.collective_op), "hccl_expansion_mode": encode(self.hccl_expansion_mode),
            "collective_communicator": encode(self.collective_communicator), "protocol": encode(self.protocol),
        }


@dataclass(frozen=True, slots=True)
class TransportExecutionDeclaration:
    """MoE transport choices and native caller-owned protocol geometry."""
    moe_ep_size: Slot[int] = EMPTY_SLOT
    moe_num_experts: Slot[int] = EMPTY_SLOT
    representative_rank: Slot[int] = EMPTY_SLOT
    high_throughput: Slot[bool] = EMPTY_SLOT
    device_group_list: Slot[bool] = EMPTY_SLOT
    device_group_list_elide_d2h: Slot[bool] = EMPTY_SLOT
    routing_eplb_active: Slot[bool] = EMPTY_SLOT
    peer_volume_basis: Slot[op_enums.MoeRoutingBasis] = EMPTY_SLOT
    representative_expert_ids: Slot[tuple[int, ...]] = EMPTY_SLOT
    physical_slot_rows: Slot[tuple[int, ...]] = EMPTY_SLOT
    local_expert_rows: Slot[tuple[int, ...]] = EMPTY_SLOT
    moe_dispatch: Slot[MoeDispatchKernelSpec] = EMPTY_SLOT
    mc2_phase: Slot[Mc2RoutingDeclaration] = EMPTY_SLOT
    mc2_contract: Slot[Mc2MatrixDeclaration] = EMPTY_SLOT
    collective: Slot[CollectiveExecutionDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "moe_ep_size": encode(self.moe_ep_size), "moe_num_experts": encode(self.moe_num_experts), "representative_rank": encode(self.representative_rank),
            "high_throughput": encode(self.high_throughput), "device_group_list": encode(self.device_group_list),
            "device_group_list_elide_d2h": encode(self.device_group_list_elide_d2h), "routing_eplb_active": encode(self.routing_eplb_active),
            "peer_volume_basis": encode(self.peer_volume_basis), "representative_expert_ids": encode(self.representative_expert_ids),
            "physical_slot_rows": encode(self.physical_slot_rows), "local_expert_rows": encode(self.local_expert_rows), "moe_dispatch": encode(self.moe_dispatch),
            "mc2_phase": encode(self.mc2_phase), "mc2_contract": encode(self.mc2_contract), "collective": encode(self.collective),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.moe_ep_size), wire(self.moe_num_experts), wire(self.representative_rank),
            wire(self.high_throughput), wire(self.device_group_list), wire(self.device_group_list_elide_d2h),
            wire(self.routing_eplb_active), wire(self.peer_volume_basis), wire(self.representative_expert_ids),
            wire(self.physical_slot_rows), wire(self.local_expert_rows), wire(self.moe_dispatch),
            wire(self.mc2_phase), wire(self.mc2_contract), wire(self.collective),
        )


@dataclass(frozen=True, slots=True)
class TritonLaunchDeclaration:
    """Source-provided launch geometry for Triton leaf lowering."""
    atomic_contention: Slot[int] = EMPTY_SLOT
    ngram_scan_tile: Slot[int] = EMPTY_SLOT
    rows_per_program: Slot[int] = EMPTY_SLOT
    q_width: Slot[int] = EMPTY_SLOT
    k_width: Slot[int] = EMPTY_SLOT
    v_width: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"atomic_contention": encode(self.atomic_contention), "ngram_scan_tile": encode(self.ngram_scan_tile),
                "rows_per_program": encode(self.rows_per_program), "q_width": encode(self.q_width),
                "k_width": encode(self.k_width), "v_width": encode(self.v_width)}


@dataclass(frozen=True, slots=True)
class KernelExecutionDeclarations:
    """Typed geometry of the source kernel family and pre-lowering overrides."""
    vision_bias_width: Slot[int] = EMPTY_SLOT
    sel_topk: Slot[int] = EMPTY_SLOT
    lse_write_bytes: Slot[float] = EMPTY_SLOT
    write_rows: Slot[int] = EMPTY_SLOT
    num_blocks: Slot[int] = EMPTY_SLOT
    native_requests: Slot[int] = EMPTY_SLOT
    active_sequences: Slot[int] = EMPTY_SLOT
    kv_history_peer_rows: Slot[int] = EMPTY_SLOT
    key_heads: Slot[int] = EMPTY_SLOT
    sparse_keep_blocks: Slot[int] = EMPTY_SLOT
    paired_float_sfa: Slot[bool] = EMPTY_SLOT
    native_cache_store: Slot[bool] = EMPTY_SLOT
    packed_gdn_prefill_inputs: Slot[bool] = EMPTY_SLOT
    packed_gdn_decode_inputs: Slot[bool] = EMPTY_SLOT
    interleaved_qkvzba: Slot[bool] = EMPTY_SLOT
    pcp_sparse_prefill: Slot[bool] = EMPTY_SLOT
    projection_schedule: Slot[op_enums.ProjectionSchedule] = EMPTY_SLOT
    indexer_kind: Slot[op_enums.IndexKind] = EMPTY_SLOT
    mla_attention_mode: Slot[op_enums.MlaMode] = EMPTY_SLOT
    score_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    workspace_bytes: Slot[float] = EMPTY_SLOT
    sequence_lengths: Slot[tuple[int, ...]] = EMPTY_SLOT
    state_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    q_lens: Slot[tuple[int, ...]] = EMPTY_SLOT
    lengths: Slot[tuple[int, ...]] = EMPTY_SLOT
    full_allocation_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    active_mask: Slot[tuple[int, ...]] = EMPTY_SLOT
    q_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    kv_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    encoder_q_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    block_shape: Slot[tuple[int, int]] = EMPTY_SLOT
    sparse_indexer: Slot[SparseIndexerKernelSpec] = EMPTY_SLOT
    recurrent: Slot[RecurrentKernelSpec] = EMPTY_SLOT
    routing: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT
    hyper_connection: Slot[HyperConnKernelSpec] = EMPTY_SLOT
    diffusion: Slot[DiffusionKernelSpec] = EMPTY_SLOT
    triton: Slot[TritonLaunchDeclaration] = EMPTY_SLOT
    compression_pool: Slot[CompressionPoolParams] = EMPTY_SLOT
    candidate_merge: Slot[CandidateMergeParams] = EMPTY_SLOT
    dcp_lse_merge: Slot[DcpLseMergeParams] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "vision_bias_width": encode(self.vision_bias_width), "sel_topk": encode(self.sel_topk), "lse_write_bytes": encode(self.lse_write_bytes),
            "write_rows": encode(self.write_rows), "num_blocks": encode(self.num_blocks), "native_requests": encode(self.native_requests),
            "active_sequences": encode(self.active_sequences), "kv_history_peer_rows": encode(self.kv_history_peer_rows), "key_heads": encode(self.key_heads),
            "sparse_keep_blocks": encode(self.sparse_keep_blocks), "paired_float_sfa": encode(self.paired_float_sfa),
            "native_cache_store": encode(self.native_cache_store), "packed_gdn_prefill_inputs": encode(self.packed_gdn_prefill_inputs),
            "packed_gdn_decode_inputs": encode(self.packed_gdn_decode_inputs), "interleaved_qkvzba": encode(self.interleaved_qkvzba),
            "pcp_sparse_prefill": encode(self.pcp_sparse_prefill), "projection_schedule": encode(self.projection_schedule), "indexer_kind": encode(self.indexer_kind),
            "mla_attention_mode": encode(self.mla_attention_mode), "score_dtype": encode(self.score_dtype), "workspace_bytes": encode(self.workspace_bytes),
            "sequence_lengths": encode(self.sequence_lengths), "state_shape": encode(self.state_shape), "q_lens": encode(self.q_lens), "lengths": encode(self.lengths),
            "full_allocation_shape": encode(self.full_allocation_shape), "active_mask": encode(self.active_mask), "q_shape": encode(self.q_shape),
            "kv_shape": encode(self.kv_shape), "encoder_q_shape": encode(self.encoder_q_shape), "block_shape": encode(self.block_shape),
            "sparse_indexer": encode(self.sparse_indexer), "dcp_lse_merge": encode(self.dcp_lse_merge),
            "compression_pool": encode(self.compression_pool), "candidate_merge": encode(self.candidate_merge),
            "recurrent": encode(self.recurrent), "routing": encode(self.routing), "hyper_connection": encode(self.hyper_connection),
            "diffusion": encode(self.diffusion), "triton": encode(self.triton),
        }


@dataclass(frozen=True, slots=True)
class PortByteCount:
    """Bytes touched through a named operand port."""
    port: PortName
    bytes: float

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"port": encode(self.port), "bytes": encode(self.bytes)}


@dataclass(frozen=True, slots=True)
class ActivationInputSegment:
    """Physical row slice and logical extent of a source activation."""
    producer: NodeId
    row_start: Slot[int]
    row_stop: Slot[int]
    rows: int
    width: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"producer": encode(self.producer), "row_start": encode(self.row_start),
                "row_stop": encode(self.row_stop), "rows": encode(self.rows), "width": encode(self.width)}


@dataclass(frozen=True, slots=True)
class OperandExecutionDeclaration:
    """Source bindings, layout changes, and per-port byte counts."""
    activation_concat_axis: Slot[int] = EMPTY_SLOT
    activation_concat_inputs: Slot[int] = EMPTY_SLOT
    input_repeats: Slot[int] = EMPTY_SLOT
    selection_capacity: Slot[int] = EMPTY_SLOT
    inverse_index_bytes: Slot[int] = EMPTY_SLOT
    is_a_trans: Slot[bool] = EMPTY_SLOT
    activation_scale_in_mte2: Slot[bool] = EMPTY_SLOT
    output_layout_kind: Slot[op_enums.OperandLayoutKind] = EMPTY_SLOT
    output_layout_name: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    residual_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    semantic_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    group_list_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    inverse_index_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    weight_bytes: Slot[float] = EMPTY_SLOT
    primary_write_bytes: Slot[float] = EMPTY_SLOT
    parameter_bytes: Slot[float] = EMPTY_SLOT
    cert_hbm_read_bytes: Slot[float] = EMPTY_SLOT
    admitted_l2_read_hit_bytes: Slot[float] = EMPTY_SLOT
    group_list_scan_bytes: Slot[float] = EMPTY_SLOT
    native_norm_extra_vector_ops: Slot[float] = EMPTY_SLOT
    native_norm_quant_vector_ops: Slot[float] = EMPTY_SLOT
    native_norm_vector_ops: Slot[float] = EMPTY_SLOT
    activation_concat_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    group_list_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    activation_output_dtypes: Slot[tuple[DTypeCode, ...]] = EMPTY_SLOT
    source_outputs: Slot[tuple[str, ...]] = EMPTY_SLOT
    target_output: Slot[PortName] = EMPTY_SLOT
    activation_scale_producer: Slot[NodeId] = EMPTY_SLOT
    group_list_producer: Slot[NodeId] = EMPTY_SLOT
    inverse_index_producer: Slot[NodeId] = EMPTY_SLOT
    activation_input_segments: tuple[ActivationInputSegment, ...] = ()
    write_bytes: Slot[float | tuple[PortByteCount, ...]] = EMPTY_SLOT
    resident_input_bytes: Slot[float | tuple[PortByteCount, ...]] = EMPTY_SLOT
    parameter_read_bytes: Slot[float | tuple[PortByteCount, ...]] = EMPTY_SLOT
    operand_read_bytes: Slot[float | tuple[PortByteCount, ...]] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.activation_output_dtypes.present and any(
            not isinstance(dtype, DTypeCode) for dtype in self.activation_output_dtypes.value
        ):
            raise ModelingError("operand_activation_output_dtypes_require_dtype_code")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_concat_axis": encode(self.activation_concat_axis), "activation_concat_inputs": encode(self.activation_concat_inputs),
            "input_repeats": encode(self.input_repeats), "selection_capacity": encode(self.selection_capacity), "inverse_index_bytes": encode(self.inverse_index_bytes),
            "is_a_trans": encode(self.is_a_trans), "activation_scale_in_mte2": encode(self.activation_scale_in_mte2),
            "output_layout_kind": encode(self.output_layout_kind), "output_layout_name": encode(self.output_layout_name),
            "residual_format": encode(self.residual_format), "semantic_layout": encode(self.semantic_layout),
            "group_list_dtype": encode(self.group_list_dtype), "inverse_index_dtype": encode(self.inverse_index_dtype), "weight_bytes": encode(self.weight_bytes),
            "primary_write_bytes": encode(self.primary_write_bytes), "parameter_bytes": encode(self.parameter_bytes),
            "cert_hbm_read_bytes": encode(self.cert_hbm_read_bytes), "admitted_l2_read_hit_bytes": encode(self.admitted_l2_read_hit_bytes),
            "group_list_scan_bytes": encode(self.group_list_scan_bytes), "native_norm_extra_vector_ops": encode(self.native_norm_extra_vector_ops),
            "native_norm_quant_vector_ops": encode(self.native_norm_quant_vector_ops), "native_norm_vector_ops": encode(self.native_norm_vector_ops),
            "activation_concat_shape": encode(self.activation_concat_shape), "group_list_shape": encode(self.group_list_shape),
            "activation_output_dtypes": encode(self.activation_output_dtypes), "source_outputs": encode(self.source_outputs),
            "target_output": encode(self.target_output), "activation_scale_producer": encode(self.activation_scale_producer),
            "group_list_producer": encode(self.group_list_producer), "inverse_index_producer": encode(self.inverse_index_producer),
            "activation_input_segments": encode(self.activation_input_segments), "write_bytes": encode(self.write_bytes),
            "resident_input_bytes": encode(self.resident_input_bytes), "parameter_read_bytes": encode(self.parameter_read_bytes),
            "operand_read_bytes": encode(self.operand_read_bytes),
        }


@dataclass(frozen=True, slots=True)
class RegionEdgeDeclaration:
    """A versioned live value and its transfer between fusion members."""
    src_op: NodeId
    producer_version: int
    view_id: str
    dst_op: NodeId
    ring_depth: Slot[int] = EMPTY_SLOT
    in_place_mutates: Slot[bool] = EMPTY_SLOT
    representation: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    iter_kind: Slot[Literal["tile_pipelined", "chunk_carried", "full_barrier"]] = EMPTY_SLOT
    route_kind: Slot[Literal["l0c->ub", "l0c->l1", "ub->l1", "ub->ub", "gm_spill"]] = EMPTY_SLOT
    src_owner_axis: Slot[Literal["aic", "aiv"]] = EMPTY_SLOT
    dst_owner_axis: Slot[Literal["aic", "aiv"]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "src_op": encode(self.src_op), "producer_version": encode(self.producer_version), "view_id": encode(self.view_id), "dst_op": encode(self.dst_op),
            "ring_depth": encode(self.ring_depth), "in_place_mutates": encode(self.in_place_mutates), "representation": encode(self.representation),
            "layout": encode(self.layout), "iter_kind": encode(self.iter_kind), "route_kind": encode(self.route_kind), "src_owner_axis": encode(self.src_owner_axis),
            "dst_owner_axis": encode(self.dst_owner_axis),
        }


@dataclass(frozen=True, slots=True)
class RegionAddressRun:
    """A regular series of byte ranges in a backing tensor."""
    base_byte: int
    stride_bytes: int
    rows: int
    row_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"base_byte": encode(self.base_byte), "stride_bytes": encode(self.stride_bytes), "rows": encode(self.rows), "row_bytes": encode(self.row_bytes)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.base_byte), wire(self.stride_bytes), wire(self.rows), wire(self.row_bytes))


@dataclass(frozen=True, slots=True)
class RegionTensorObligation:
    """Live-in or live-out byte coverage for one tensor version."""
    die: int
    allocation_id: BufferName
    tensor_version: int
    ranges: tuple[WeightByteRange, ...] = ()
    address_runs: tuple[RegionAddressRun, ...] = ()
    initial_residency: Slot[Literal["hbm_cold", "l2_warm", "onchip_resident"]] = EMPTY_SLOT
    required_final_visibility: Slot[Literal["owner", "die", "device", "host"]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"die": encode(self.die), "allocation_id": encode(self.allocation_id), "tensor_version": encode(self.tensor_version), "ranges": encode(self.ranges), "address_runs": encode(self.address_runs), "initial_residency": encode(self.initial_residency), "required_final_visibility": encode(self.required_final_visibility)}
    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.die), wire(self.allocation_id), wire(self.tensor_version), wire(self.ranges), wire(self.address_runs), wire(self.initial_residency), wire(self.required_final_visibility))


@dataclass(frozen=True, slots=True)
class RegionResourceUnits:
    """Resource-specific owner capacity for a fused region."""
    resource: str
    units: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"resource": encode(self.resource), "units": encode(self.units)}


@dataclass(frozen=True, slots=True)
class RegionCompilerDeclaration:
    """Compiler choices for an explicit region proposal."""
    tile_count: Slot[int] = EMPTY_SLOT
    l2_reservation_bytes: Slot[int] = EMPTY_SLOT
    tilelang_stages: Slot[int] = EMPTY_SLOT
    uses_simt: Slot[bool] = EMPTY_SLOT
    tilelang_blockscaled: Slot[bool] = EMPTY_SLOT
    tilelang_hf32: Slot[bool] = EMPTY_SLOT
    reduction_class: Slot[op_enums.ReductionKind] = EMPTY_SLOT
    tilelang_dma_pattern: Slot[op_enums.TileLangDmaPattern] = EMPTY_SLOT
    tilelang_dispatch_mode: Slot[op_enums.TileLangDispatchMode] = EMPTY_SLOT
    tilelang_vector_mode: Slot[op_enums.TileLangVectorMode] = EMPTY_SLOT
    tilelang_cube_epilogue: Slot[op_enums.TileLangCubeEpilogue] = EMPTY_SLOT
    sku: Slot[str] = EMPTY_SLOT
    tile_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    resource_units: tuple[RegionResourceUnits, ...] = ()
    op_stages: tuple[LeafStageSpec, ...] = ()
    edge_bytes: tuple[PortByteCount, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "tile_count": encode(self.tile_count), "l2_reservation_bytes": encode(self.l2_reservation_bytes), "tilelang_stages": encode(self.tilelang_stages),
            "uses_simt": encode(self.uses_simt), "tilelang_blockscaled": encode(self.tilelang_blockscaled), "tilelang_hf32": encode(self.tilelang_hf32),
            "reduction_class": encode(self.reduction_class), "tilelang_dma_pattern": encode(self.tilelang_dma_pattern),
            "tilelang_dispatch_mode": encode(self.tilelang_dispatch_mode), "tilelang_vector_mode": encode(self.tilelang_vector_mode),
            "tilelang_cube_epilogue": encode(self.tilelang_cube_epilogue), "sku": encode(self.sku), "tile_shape": encode(self.tile_shape),
            "resource_units": encode(self.resource_units), "op_stages": encode(self.op_stages), "edge_bytes": encode(self.edge_bytes),
        }


@dataclass(frozen=True, slots=True)
class FuseRegionDeclaration:
    """An ordered compiler proposal with byte obligations and edge routes."""
    region_id: RegionId
    op_ids: tuple[NodeId, ...]
    numerically_equivalent: Slot[bool] = EMPTY_SLOT
    backend: Slot[op_enums.TransportBackend] = EMPTY_SLOT
    compiler_options: Slot[RegionCompilerDeclaration] = EMPTY_SLOT
    edge_routes: tuple[RegionEdgeDeclaration, ...] = ()
    live_in_obligations: tuple[RegionTensorObligation, ...] = ()
    live_out_obligations: tuple[RegionTensorObligation, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "region_id": encode(self.region_id), "op_ids": encode(self.op_ids), "numerically_equivalent": encode(self.numerically_equivalent),
            "backend": encode(self.backend), "compiler_options": encode(self.compiler_options), "edge_routes": encode(self.edge_routes),
            "live_in_obligations": encode(self.live_in_obligations), "live_out_obligations": encode(self.live_out_obligations),
        }


@dataclass(frozen=True, slots=True)
class DslVariantDeclaration:
    """One DSL catalog choice with a family-specific typed problem."""
    kernel: KernelId
    problem: Slot[RecurrentKernelSpec | AttentionKernelSpec | SparseIndexerKernelSpec | HyperConnKernelSpec] = EMPTY_SLOT
    members: tuple[NodeId, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"kernel": encode(self.kernel), "problem": encode(self.problem), "members": encode(self.members)}


@dataclass(frozen=True, slots=True)
class TilePipelineCandidate:
    """One tile-solver candidate with a fixed instruction block and route requirements."""
    algorithm: str
    shape: tuple[int, ...]
    depth: Slot[int] = EMPTY_SLOT
    work_items: Slot[int] = EMPTY_SLOT
    tiles_per_owner: Slot[int] = EMPTY_SLOT
    uses_simt: Slot[bool] = EMPTY_SLOT
    problem_group_axis: Slot[AxisName] = EMPTY_SLOT
    kernel_abi: Slot[KernelId] = EMPTY_SLOT
    instruction_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    problem_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    problem_groups: Slot[tuple[int, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "algorithm": encode(self.algorithm), "shape": encode(self.shape), "depth": encode(self.depth), "work_items": encode(self.work_items),
            "tiles_per_owner": encode(self.tiles_per_owner), "uses_simt": encode(self.uses_simt), "problem_group_axis": encode(self.problem_group_axis),
            "kernel_abi": encode(self.kernel_abi), "instruction_block": encode(self.instruction_block), "problem_shape": encode(self.problem_shape),
            "problem_groups": encode(self.problem_groups),
        }


@dataclass(frozen=True, slots=True)
class TilePipelineDeclaration:
    """Named tile search space and its admitted resource budget."""
    variant_id: str
    family: op_enums.KernelFamily
    simt_ub_carveout_bytes: Slot[int] = EMPTY_SLOT
    active_l2_streams: Slot[int] = EMPTY_SLOT
    l2_reserved_bytes: Slot[int] = EMPTY_SLOT
    l2_granule_bytes: Slot[int] = EMPTY_SLOT
    fused: Slot[bool] = EMPTY_SLOT
    kernel_abi: Slot[KernelId] = EMPTY_SLOT
    candidates: tuple[TilePipelineCandidate, ...] = ()
    pool_granules: tuple[RegionResourceUnits, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "variant_id": encode(self.variant_id), "family": encode(self.family), "simt_ub_carveout_bytes": encode(self.simt_ub_carveout_bytes),
            "active_l2_streams": encode(self.active_l2_streams), "l2_reserved_bytes": encode(self.l2_reserved_bytes), "l2_granule_bytes": encode(self.l2_granule_bytes),
            "fused": encode(self.fused), "kernel_abi": encode(self.kernel_abi), "candidates": encode(self.candidates), "pool_granules": encode(self.pool_granules),
        }


@dataclass(frozen=True, slots=True)
class RewriteExecutionDeclaration:
    """Transformation eligibility, selected target, and replayable candidate regions."""
    pure: Slot[bool] = EMPTY_SLOT
    constant: Slot[bool] = EMPTY_SLOT
    immutable: Slot[bool] = EMPTY_SLOT
    load_time: Slot[bool] = EMPTY_SLOT
    state_effect: Slot[bool] = EMPTY_SLOT
    uses_simt: Slot[bool] = EMPTY_SLOT
    tile_uses_simt: Slot[bool] = EMPTY_SLOT
    template_param_uses_simt: Slot[bool] = EMPTY_SLOT
    requires_aic: Slot[bool] = EMPTY_SLOT
    requires_aiv: Slot[bool] = EMPTY_SLOT
    sparse: Slot[bool] = EMPTY_SLOT
    ragged: Slot[bool] = EMPTY_SLOT
    dynamic_shape: Slot[bool] = EMPTY_SLOT
    model_scope: Slot[op_enums.ModelScope] = EMPTY_SLOT
    quant_scope: Slot[op_enums.QuantScope] = EMPTY_SLOT
    stack_id: Slot[ResourceKey] = EMPTY_SLOT
    owner_id: Slot[NodeId] = EMPTY_SLOT
    parallel_axis: Slot[AxisName] = EMPTY_SLOT
    shard_rule: Slot[op_enums.ShardStrategy] = EMPTY_SLOT
    output_collective_group: Slot[ResourceKey] = EMPTY_SLOT
    sharding: Slot[op_enums.ShardStrategy] = EMPTY_SLOT
    backend_target: Slot[op_enums.TransportBackend] = EMPTY_SLOT
    template_id: Slot[KernelId] = EMPTY_SLOT
    fusion_tier: Slot[op_enums.FusionTier] = EMPTY_SLOT
    fused_mte2_aic_bytes: Slot[float] = EMPTY_SLOT
    fused_mte2_aiv_bytes: Slot[float] = EMPTY_SLOT
    fuse_regions: tuple[FuseRegionDeclaration, ...] = ()
    dsl: Slot[DslVariantDeclaration] = EMPTY_SLOT
    dsl_variants: tuple[DslVariantDeclaration, ...] = ()
    tile_variants: tuple[TilePipelineDeclaration, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pure": encode(self.pure), "constant": encode(self.constant), "immutable": encode(self.immutable), "load_time": encode(self.load_time),
            "state_effect": encode(self.state_effect), "uses_simt": encode(self.uses_simt), "tile_uses_simt": encode(self.tile_uses_simt),
            "template_param_uses_simt": encode(self.template_param_uses_simt), "requires_aic": encode(self.requires_aic), "requires_aiv": encode(self.requires_aiv),
            "sparse": encode(self.sparse), "ragged": encode(self.ragged), "dynamic_shape": encode(self.dynamic_shape), "model_scope": encode(self.model_scope),
            "quant_scope": encode(self.quant_scope), "stack_id": encode(self.stack_id), "owner_id": encode(self.owner_id), "parallel_axis": encode(self.parallel_axis),
            "shard_rule": encode(self.shard_rule), "output_collective_group": encode(self.output_collective_group), "sharding": encode(self.sharding),
            "backend_target": encode(self.backend_target), "template_id": encode(self.template_id), "fusion_tier": encode(self.fusion_tier),
            "fused_mte2_aic_bytes": encode(self.fused_mte2_aic_bytes), "fused_mte2_aiv_bytes": encode(self.fused_mte2_aiv_bytes),
            "fuse_regions": encode(self.fuse_regions), "dsl": encode(self.dsl), "dsl_variants": encode(self.dsl_variants), "tile_variants": encode(self.tile_variants),
        }


@dataclass(frozen=True, slots=True)
class LogicalAbiDeclaration:
    """Source-caller facts used to select and shape a native ABI."""
    local_gqa_ratio: Slot[int] = EMPTY_SLOT
    max_query_tokens: Slot[int] = EMPTY_SLOT
    prefix_tokens: Slot[int] = EMPTY_SLOT
    rope_dim: Slot[int] = EMPTY_SLOT
    local_k_heads: Slot[int] = EMPTY_SLOT
    local_v_heads: Slot[int] = EMPTY_SLOT
    key_dim: Slot[int] = EMPTY_SLOT
    value_dim: Slot[int] = EMPTY_SLOT
    mc2_capacity: Slot[int] = EMPTY_SLOT
    vision_bias_width: Slot[int] = EMPTY_SLOT
    packed_elements: Slot[int] = EMPTY_SLOT
    model_comm_quant_mode: Slot[int] = EMPTY_SLOT
    comm_quant_mode_override: Slot[int] = EMPTY_SLOT
    graph_active_query_rows: Slot[int] = EMPTY_SLOT
    graph_physical_query_rows: Slot[int] = EMPTY_SLOT
    rotary_dim: Slot[int] = EMPTY_SLOT
    kernel_width: Slot[int] = EMPTY_SLOT
    state_history_slots: Slot[int] = EMPTY_SLOT
    state_rows: Slot[int] = EMPTY_SLOT
    active_requests: Slot[int] = EMPTY_SLOT
    valid_store_rows: Slot[int] = EMPTY_SLOT
    pcp_peer_rows: Slot[int] = EMPTY_SLOT
    token_aligned_rows: Slot[int] = EMPTY_SLOT
    correction_bias_elements: Slot[int] = EMPTY_SLOT
    is_mla: Slot[bool] = EMPTY_SLOT
    windowed: Slot[bool] = EMPTY_SLOT
    noncausal: Slot[bool] = EMPTY_SLOT
    mrv2: Slot[bool] = EMPTY_SLOT
    fla_npu_available: Slot[bool] = EMPTY_SLOT
    draft_quant_supported: Slot[bool] = EMPTY_SLOT
    fuse_swiglu_quant: Slot[bool] = EMPTY_SLOT
    catlass_grouped_gemm: Slot[bool] = EMPTY_SLOT
    paired_float_sfa: Slot[bool] = EMPTY_SLOT
    native_quantize_and_scatter: Slot[bool] = EMPTY_SLOT
    pcp_restore_idx: Slot[bool] = EMPTY_SLOT
    mxfp4_indexer_ports: Slot[bool] = EMPTY_SLOT
    dcp_int8_indexer_ports: Slot[bool] = EMPTY_SLOT
    dispatch_with_quant: Slot[bool] = EMPTY_SLOT
    norm_has_weight: Slot[bool] = EMPTY_SLOT
    graph_captured: Slot[bool] = EMPTY_SLOT
    region_csa: Slot[bool] = EMPTY_SLOT
    mla_variant: Slot[op_enums.MlaMode] = EMPTY_SLOT
    native_tensor_view_kind: Slot[op_enums.AttentionViewKind] = EMPTY_SLOT
    candidate_scores_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    native_norm_kind: Slot[SymbolName] = EMPTY_SLOT
    recurrent_attention_kind: Slot[op_enums.RecurrentKind] = EMPTY_SLOT
    moe_transport_kind: Slot[op_enums.MoeTransportKind] = EMPTY_SLOT
    gate_up_activation: Slot[op_enums.ActivationKind] = EMPTY_SLOT
    mx_scale_alg: Slot[op_enums.MxScaleAlgorithm] = EMPTY_SLOT
    prepared_weight_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    norm_parameter_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    comm_stage: Slot[op_enums.CommStage] = EMPTY_SLOT
    kda_caller: Slot[KdaCallerAbi] = EMPTY_SLOT
    mc2_comm_alg: Slot[Literal["default", "fullmesh_v2", "hierarchy"]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "local_gqa_ratio": encode(self.local_gqa_ratio), "max_query_tokens": encode(self.max_query_tokens), "prefix_tokens": encode(self.prefix_tokens),
            "rope_dim": encode(self.rope_dim), "local_k_heads": encode(self.local_k_heads), "local_v_heads": encode(self.local_v_heads),
            "key_dim": encode(self.key_dim), "value_dim": encode(self.value_dim), "mc2_capacity": encode(self.mc2_capacity),
            "vision_bias_width": encode(self.vision_bias_width), "packed_elements": encode(self.packed_elements),
            "model_comm_quant_mode": encode(self.model_comm_quant_mode), "comm_quant_mode_override": encode(self.comm_quant_mode_override),
            "graph_active_query_rows": encode(self.graph_active_query_rows), "rotary_dim": encode(self.rotary_dim), "kernel_width": encode(self.kernel_width),
            "graph_physical_query_rows": encode(self.graph_physical_query_rows),
            "state_history_slots": encode(self.state_history_slots), "state_rows": encode(self.state_rows), "active_requests": encode(self.active_requests),
            "valid_store_rows": encode(self.valid_store_rows), "pcp_peer_rows": encode(self.pcp_peer_rows), "token_aligned_rows": encode(self.token_aligned_rows),
            "correction_bias_elements": encode(self.correction_bias_elements), "is_mla": encode(self.is_mla), "windowed": encode(self.windowed),
            "noncausal": encode(self.noncausal), "mrv2": encode(self.mrv2), "fla_npu_available": encode(self.fla_npu_available),
            "draft_quant_supported": encode(self.draft_quant_supported), "fuse_swiglu_quant": encode(self.fuse_swiglu_quant),
            "catlass_grouped_gemm": encode(self.catlass_grouped_gemm), "paired_float_sfa": encode(self.paired_float_sfa),
            "native_quantize_and_scatter": encode(self.native_quantize_and_scatter), "pcp_restore_idx": encode(self.pcp_restore_idx),
            "mxfp4_indexer_ports": encode(self.mxfp4_indexer_ports), "dcp_int8_indexer_ports": encode(self.dcp_int8_indexer_ports),
            "dispatch_with_quant": encode(self.dispatch_with_quant), "norm_has_weight": encode(self.norm_has_weight), "graph_captured": encode(self.graph_captured),
            "region_csa": encode(self.region_csa), "mla_variant": encode(self.mla_variant), "native_tensor_view_kind": encode(self.native_tensor_view_kind),
            "candidate_scores_dtype": encode(self.candidate_scores_dtype), "native_norm_kind": encode(self.native_norm_kind),
            "recurrent_attention_kind": encode(self.recurrent_attention_kind), "moe_transport_kind": encode(self.moe_transport_kind),
            "gate_up_activation": encode(self.gate_up_activation), "mx_scale_alg": encode(self.mx_scale_alg),
            "prepared_weight_dtype": encode(self.prepared_weight_dtype), "norm_parameter_dtype": encode(self.norm_parameter_dtype),
            "comm_stage": encode(self.comm_stage), "kda_caller": encode(self.kda_caller), "mc2_comm_alg": encode(self.mc2_comm_alg),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.local_gqa_ratio), wire(self.max_query_tokens), wire(self.prefix_tokens), wire(self.rope_dim),
            wire(self.local_k_heads), wire(self.local_v_heads), wire(self.key_dim), wire(self.value_dim),
            wire(self.mc2_capacity), wire(self.vision_bias_width), wire(self.packed_elements),
            wire(self.model_comm_quant_mode), wire(self.comm_quant_mode_override),
            wire(self.graph_active_query_rows), wire(self.rotary_dim), wire(self.kernel_width),
            wire(self.graph_physical_query_rows), wire(self.state_history_slots), wire(self.state_rows),
            wire(self.active_requests), wire(self.valid_store_rows), wire(self.pcp_peer_rows),
            wire(self.token_aligned_rows), wire(self.correction_bias_elements), wire(self.is_mla),
            wire(self.windowed), wire(self.noncausal), wire(self.mrv2), wire(self.fla_npu_available),
            wire(self.draft_quant_supported), wire(self.fuse_swiglu_quant), wire(self.catlass_grouped_gemm),
            wire(self.paired_float_sfa), wire(self.native_quantize_and_scatter), wire(self.pcp_restore_idx),
            wire(self.mxfp4_indexer_ports), wire(self.dcp_int8_indexer_ports), wire(self.dispatch_with_quant),
            wire(self.norm_has_weight), wire(self.graph_captured), wire(self.region_csa), wire(self.mla_variant),
            wire(self.native_tensor_view_kind), wire(self.candidate_scores_dtype), wire(self.native_norm_kind),
            wire(self.recurrent_attention_kind), wire(self.moe_transport_kind), wire(self.gate_up_activation),
            wire(self.mx_scale_alg), wire(self.prepared_weight_dtype), wire(self.norm_parameter_dtype),
            wire(self.comm_stage), wire(self.kda_caller), wire(self.mc2_comm_alg),
        )


@dataclass(frozen=True, slots=True)
class FragmentExecutionDeclaration:
    """Kernel-local sequence and state geometry retained for fragment replay."""
    accepted_per_request: Slot[tuple[int, ...]] = EMPTY_SLOT
    sequence_lengths: Slot[tuple[int, ...]] = EMPTY_SLOT
    state_shape: Slot[tuple[int, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"accepted_per_request": encode(self.accepted_per_request), "sequence_lengths": encode(self.sequence_lengths), "state_shape": encode(self.state_shape)}


@dataclass(frozen=True, slots=True)
class StructureExecutionDeclaration:
    """Source operand geometry and declared execution facts for structure projection."""
    gate_width: Slot[int] = EMPTY_SLOT
    input_capacity_rows: Slot[int] = EMPTY_SLOT
    semantic_recipe: Slot[str] = EMPTY_SLOT
    structure_model_scope: Slot[op_enums.ModelScope] = EMPTY_SLOT
    absorbed_source_ops: Slot[tuple[str, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"gate_width": encode(self.gate_width), "input_capacity_rows": encode(self.input_capacity_rows), "semantic_recipe": encode(self.semantic_recipe),
                "structure_model_scope": encode(self.structure_model_scope), "absorbed_source_ops": encode(self.absorbed_source_ops)}


@dataclass(frozen=True, slots=True)
class FragmentSemanticFields:
    """Scalar semantic facts shared with the fragment execution contract."""
    active_sequence_count: Slot[int] = EMPTY_SLOT
    effective_kv_splits: Slot[tuple[int, ...]] = EMPTY_SLOT
    group_size: Slot[int] = EMPTY_SLOT
    inactive_sequence_kv_length: Slot[int] = EMPTY_SLOT
    kv_cache_quant_mode: Slot[int] = EMPTY_SLOT
    kv_request_rank: Slot[int] = EMPTY_SLOT
    kv_version: Slot[int | str] = EMPTY_SLOT
    latent_width: Slot[int] = EMPTY_SLOT
    logical_heads: Slot[int] = EMPTY_SLOT
    native_query_capacity: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    physical_heads: Slot[int] = EMPTY_SLOT
    query_group_size: Slot[int] = EMPTY_SLOT
    retained_kv_rows: Slot[int] = EMPTY_SLOT
    rope_width: Slot[int] = EMPTY_SLOT
    rows: Slot[int] = EMPTY_SLOT
    attention_scale: Slot[float] = EMPTY_SLOT
    payload_bytes: Slot[float] = EMPTY_SLOT
    rope_bytes: Slot[float] = EMPTY_SLOT
    row_bytes: Slot[float] = EMPTY_SLOT
    scale_bytes: Slot[float] = EMPTY_SLOT
    branch: Slot[op_enums.MlaBranch] = EMPTY_SLOT
