# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execution geometry, scheduling, and lowering contracts for operator occurrences"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

from . import op_enums
from .bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    PrimitiveId,
    _cache_canonical_defaults,
    execution_part_encoder,
)
from .domain_types import (
    BufferName,
    ModelKey,
    NodeId,
    ParameterSelectorId,
    SymbolName,
)
from .feature_plan import CapturedExecutionMode, DeploymentRole, FeatureTrack, ForceEplbMode
from .leaf_linkage import RoutingRealizationContract
from .leaf_program import ResourceWorkTerms
from .leaf_specs import AttentionKernelSpec, RotaryParams
from .op_contract_fields import OpAttentionFields, OpLoweringFields
from .op_contracts import (
    AttentionTensorView,
    AttentionTrafficPlan,
    CachePageGeometry,
    CacheRepresentation,
    FusedExpertTransportGeometry,
    SequenceLengthPair,
)
from .op_domain_contracts import (
    AssignmentCounts,
    AttentionExecutionOptions,
    AttentionIndexGeometry,
    DeclarationSource,
    ExpertAssignmentLedger,
    FragmentRequestSpans,
    FusionBoundaryDeclaration,
    FusionOriginScope,
    FusionPhaseDeclaration,
    MatrixProjectionGeometry,
    MemfabricCallDeclaration,
    MemoryAccessDeclaration,
    MoeTransportGeometry,
    NativeCallDeclaration,
    NativeFeatureReport,
    NativeSelection,
    OpOccurrenceRef,
    RequestTokenCount,
    RuntimeHardwareSupport,
    StructureMembership,
)
from .op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    RewriteExecutionDeclaration,
    TransportExecutionDeclaration,
)
from .total_values import EMPTY_SLOT, JsonObject, Slot

SpSourceKind: TypeAlias = Literal["explicit", "structural", "default", "production", "profile", "raw_eager"]

@dataclass(frozen=True, slots=True)
class OpExecutionPolicy:
    """Options governing native implementation selection."""
    raw_eager: Slot[bool] = EMPTY_SLOT
    production: Slot[bool] = EMPTY_SLOT
    va_recommended: Slot[bool] = EMPTY_SLOT
    automatic_optional_fusions: Slot[bool] = EMPTY_SLOT
    target_only: Slot[bool] = EMPTY_SLOT
    allow_unmerged_pr: Slot[bool] = EMPTY_SLOT
    prefer_native: Slot[bool] = EMPTY_SLOT
    selection_mode: Slot[op_enums.SelectionMode] = EMPTY_SLOT
    graph_capture_mode: Slot[Literal["none", "piecewise", "full"]] = EMPTY_SLOT
    captured_execution_mode: Slot[CapturedExecutionMode] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    mlapo: Slot[bool] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    sp_source: Slot[SpSourceKind] = EMPTY_SLOT
    enable_flashcomm1: Slot[bool] = EMPTY_SLOT
    host_dma_h2d_source: str = ""
    host_dma_memory_source: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "raw_eager": encode(self.raw_eager), "production": encode(self.production),
            "va_recommended": encode(self.va_recommended),
            "automatic_optional_fusions": encode(self.automatic_optional_fusions),
            "target_only": encode(self.target_only), "allow_unmerged_pr": encode(self.allow_unmerged_pr),
            "prefer_native": encode(self.prefer_native), "selection_mode": encode(self.selection_mode),
            "graph_capture_mode": encode(self.graph_capture_mode), "captured_execution_mode": encode(self.captured_execution_mode),
            "enable_torch_compile": encode(self.enable_torch_compile), "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "mlapo": encode(self.mlapo), "sp": encode(self.sp), "sp_source": encode(self.sp_source),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "host_dma_h2d_source": encode(self.host_dma_h2d_source), "host_dma_memory_source": encode(self.host_dma_memory_source),
        }

@dataclass(frozen=True, slots=True)
class NativeProgramExecution:
    """Native program execution and the state transition it performs."""
    execution_class: Slot[op_enums.ExecutionClass] = EMPTY_SLOT
    state_contract: Slot[op_enums.RecurrentStateContract] = EMPTY_SLOT
    implementation: Slot[str] = EMPTY_SLOT
    traversal: Slot[op_enums.NativeTraversal] = EMPTY_SLOT
    submitted_kernels: Slot[int] = EMPTY_SLOT
    state_effects: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "execution_class": encode(self.execution_class), "state_contract": encode(self.state_contract),
            "implementation": encode(self.implementation), "traversal": encode(self.traversal),
            "submitted_kernels": encode(self.submitted_kernels),
            "state_effects": encode(self.state_effects),
        }

@dataclass(frozen=True, slots=True)
class NativeAttentionPanelPlan:
    """Exact panel depths and workspace placement of a selected FIA template."""
    k_panels: tuple[int, ...]
    v_panels: tuple[int, ...]
    q_l1_slots: int
    k_l1_slots: int
    v_l1_slots: int
    p_l1_slots: int
    l0a_slots: int
    l0b_slots: int
    l0c_slots: int
    tiling_key: str = ""
    c2_via_gm: bool = False
    ub_souter_rows: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "k_panels": encode(self.k_panels), "v_panels": encode(self.v_panels),
            "q_l1_slots": encode(self.q_l1_slots), "k_l1_slots": encode(self.k_l1_slots),
            "v_l1_slots": encode(self.v_l1_slots), "p_l1_slots": encode(self.p_l1_slots),
            "l0a_slots": encode(self.l0a_slots), "l0b_slots": encode(self.l0b_slots),
            "l0c_slots": encode(self.l0c_slots), "tiling_key": encode(self.tiling_key),
            "c2_via_gm": encode(self.c2_via_gm), "ub_souter_rows": encode(self.ub_souter_rows),
        }

@dataclass(frozen=True, slots=True)
class NativeAttentionContract:
    """Native attention call geometry with a selected ABI and storage version."""
    abi: SymbolName
    geometry: AttentionKernelSpec
    quant_mode: Slot[int] = EMPTY_SLOT
    kv_tensor_id: Slot[NodeId] = EMPTY_SLOT
    kv_version: Slot[int] = EMPTY_SLOT
    query_block_size: Slot[int] = EMPTY_SLOT
    dst_type_max: Slot[float] = EMPTY_SLOT
    shared_prefix: bool = False
    ssmax: bool = False
    metadata_reuse: bool = False
    panel_mode: Literal["shipping", "tile_solver_candidate"] = "shipping"
    panel_plan: Slot[NativeAttentionPanelPlan] = EMPTY_SLOT
    sequence_query_spans: tuple[FragmentRequestSpans, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi": encode(self.abi), "geometry": encode(self.geometry),
            "quant_mode": encode(self.quant_mode), "kv_tensor_id": encode(self.kv_tensor_id),
            "kv_version": encode(self.kv_version), "query_block_size": encode(self.query_block_size),
            "dst_type_max": encode(self.dst_type_max), "shared_prefix": encode(self.shared_prefix),
            "ssmax": encode(self.ssmax), "metadata_reuse": encode(self.metadata_reuse),
            "panel_mode": encode(self.panel_mode), "panel_plan": encode(self.panel_plan),
            "sequence_query_spans": encode(self.sequence_query_spans),
        }

@dataclass(frozen=True, slots=True)
class SparseOffloadDeclaration:
    """Sparse cache placement and host/device transfer sizing."""
    host_budget_bytes: Slot[int] = EMPTY_SLOT
    staging_bytes: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    entries: Slot[int] = EMPTY_SLOT
    enabled: Slot[bool] = EMPTY_SLOT
    overlap: Slot[bool] = EMPTY_SLOT
    storage_mode: Slot[op_enums.StorageMode] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "host_budget_bytes": encode(self.host_budget_bytes),
            "staging_bytes": encode(self.staging_bytes), "page_size": encode(self.page_size),
            "entries": encode(self.entries), "enabled": encode(self.enabled),
            "overlap": encode(self.overlap), "storage_mode": encode(self.storage_mode),
        }

@dataclass(frozen=True, slots=True)
class OpAttentionContract(OpAttentionFields):
    """Local attention, indexer, cache, and rotary declarations."""
    attention_contract: Slot[NativeAttentionContract] = EMPTY_SLOT
    attention_execution: Slot[AttentionExecutionOptions] = EMPTY_SLOT
    attention_tensor_view: Slot[AttentionTensorView] = EMPTY_SLOT
    attention_traffic_plan: Slot[AttentionTrafficPlan] = EMPTY_SLOT
    latent_attention_schedule: Slot[AttentionTrafficPlan] = EMPTY_SLOT
    index_cache_page_geometry: Slot[CachePageGeometry] = EMPTY_SLOT
    indexed_attention_geometry: Slot[AttentionIndexGeometry] = EMPTY_SLOT
    selection_index_read_bytes: Slot[float] = EMPTY_SLOT
    paired_sfa: Slot[AttentionIndexGeometry] = EMPTY_SLOT
    scorer_geometry: Slot[AttentionIndexGeometry] = EMPTY_SLOT
    cache_format: Slot[CacheRepresentation] = EMPTY_SLOT
    cache_representation: Slot[CacheRepresentation] = EMPTY_SLOT
    packed_cache: Slot[CacheRepresentation] = EMPTY_SLOT
    mla_head_padding: Slot[MatrixProjectionGeometry] = EMPTY_SLOT
    lightning_indexer_work: Slot[ResourceWorkTerms] = EMPTY_SLOT
    quant_indexer_work: Slot[ResourceWorkTerms] = EMPTY_SLOT
    rope_parameters: Slot[RotaryParams] = EMPTY_SLOT
    cache_representations: tuple[CacheRepresentation, ...] = ()
    layer_cache_representations: tuple[CacheRepresentation, ...] = ()
    attention_seq_lens: tuple[int, ...] = ()
    cache_indices: tuple[int, ...] = ()
    kv_lens: tuple[int, ...] = ()
    prefill_rotary_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    sequence_tokens: tuple[int, ...] = ()
    sequences: tuple[SequenceLengthPair, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "attention_batch": encode(self.attention_batch),
            "attention_score_pairs": encode(self.attention_score_pairs),
            "block_table_columns": encode(self.block_table_columns),
            "cache_index_row_stride": encode(self.cache_index_row_stride),
            "compress_ratio": encode(self.compress_ratio), "context_rows": encode(self.context_rows),
            "head_dim": encode(self.head_dim), "heads": encode(self.heads),
            "index_context_partitions": encode(self.index_context_partitions),
            "index_score_shards": encode(self.index_score_shards),
            "invalid_sentinel": encode(self.invalid_sentinel), "kv_block_size": encode(self.kv_block_size),
            "kv_heads": encode(self.kv_heads),
            "kv_lora_rank": encode(self.kv_lora_rank), "kv_plane_count": encode(self.kv_plane_count),
            "kv_sweeps": encode(self.kv_sweeps), "local_pairs": encode(self.local_pairs),
            "manager_block_size": encode(self.manager_block_size), "page_size": encode(self.page_size),
            "pad_slot_id": encode(self.pad_slot_id),
            "physical_query_rows": encode(self.physical_query_rows),
            "prepared_heads": encode(self.prepared_heads), "query_rows": encode(self.query_rows),
            "rotary_dim": encode(self.rotary_dim), "rotated_tokens": encode(self.rotated_tokens), "sel_topk": encode(self.sel_topk),
            "tail_rows": encode(self.tail_rows), "v_head_dim": encode(self.v_head_dim),
            "valid_store_rows": encode(self.valid_store_rows),
            "value_head_dim": encode(self.value_head_dim),
            "cert_kv_hbm_read_bytes": encode(self.cert_kv_hbm_read_bytes),
            "logical_pairs": encode(self.logical_pairs), "softmax_scale": encode(self.softmax_scale),
            "cache_visible": encode(self.cache_visible),
            "direct_cache_write": encode(self.direct_cache_write), "do_rope": encode(self.do_rope),
            "index_candidate_filter": encode(self.index_candidate_filter), "inverse": encode(self.inverse),
            "k_eq_v_runtime_cloned_v": encode(self.k_eq_v_runtime_cloned_v),
            "noncausal": encode(self.noncausal), "region_csa": encode(self.region_csa),
            "sharded_fused_sort": encode(self.sharded_fused_sort),
            "unabsorbed_mla_prefill": encode(self.unabsorbed_mla_prefill),
            "current_chunk_non_mla": encode(self.current_chunk_non_mla),
            "sequences_include_query": encode(self.sequences_include_query),
            "cache_index_dtype": encode(self.cache_index_dtype), "attention": encode(self.attention),
            "basis": encode(self.basis), "cache_epilog": encode(self.cache_epilog),
            "cache_kind": encode(self.cache_kind), "cache_producer": encode(self.cache_producer),
            "index_head_reduction": encode(self.index_head_reduction), "kv": encode(self.kv),
            "kv_layout": encode(self.kv_layout), "pool_key_indexer": encode(self.pool_key_indexer),
            "sparse_mode": encode(self.sparse_mode), "attention_contract": encode(self.attention_contract),
            "attention_execution": encode(self.attention_execution),
            "attention_tensor_view": encode(self.attention_tensor_view),
            "attention_traffic_plan": encode(self.attention_traffic_plan),
            "latent_attention_schedule": encode(self.latent_attention_schedule),
            "index_cache_page_geometry": encode(self.index_cache_page_geometry),
            "indexed_attention_geometry": encode(self.indexed_attention_geometry),
            "selection_index_read_bytes": encode(self.selection_index_read_bytes),
            "paired_sfa": encode(self.paired_sfa), "scorer_geometry": encode(self.scorer_geometry),
            "cache_format": encode(self.cache_format),
            "cache_representation": encode(self.cache_representation),
            "packed_cache": encode(self.packed_cache), "mla_head_padding": encode(self.mla_head_padding),
            "lightning_indexer_work": encode(self.lightning_indexer_work),
            "quant_indexer_work": encode(self.quant_indexer_work),
            "rope_parameters": encode(self.rope_parameters),
            "cache_representations": encode(self.cache_representations),
            "layer_cache_representations": encode(self.layer_cache_representations),
            "attention_seq_lens": encode(self.attention_seq_lens),
            "cache_indices": encode(self.cache_indices), "kv_lens": encode(self.kv_lens),
            "prefill_rotary_shape": encode(self.prefill_rotary_shape),
            "sequence_tokens": encode(self.sequence_tokens), "sequences": encode(self.sequences),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.attention_batch), wire(self.attention_score_pairs), wire(self.block_table_columns),
            wire(self.cache_index_row_stride), wire(self.compress_ratio), wire(self.context_rows),
            wire(self.head_dim), wire(self.heads), wire(self.index_context_partitions),
            wire(self.index_score_shards), wire(self.invalid_sentinel), wire(self.kv_block_size),
            wire(self.kv_heads), wire(self.kv_lora_rank), wire(self.kv_plane_count), wire(self.kv_sweeps),
            wire(self.local_pairs), wire(self.manager_block_size), wire(self.page_size), wire(self.pad_slot_id),
            wire(self.physical_query_rows), wire(self.prepared_heads), wire(self.query_rows), wire(self.rotary_dim),
            wire(self.rotated_tokens), wire(self.sel_topk), wire(self.tail_rows), wire(self.v_head_dim),
            wire(self.valid_store_rows), wire(self.value_head_dim), wire(self.cert_kv_hbm_read_bytes),
            wire(self.logical_pairs), wire(self.softmax_scale), wire(self.cache_visible),
            wire(self.direct_cache_write), wire(self.do_rope), wire(self.index_candidate_filter), wire(self.inverse),
            wire(self.k_eq_v_runtime_cloned_v), wire(self.noncausal), wire(self.region_csa),
            wire(self.sharded_fused_sort), wire(self.unabsorbed_mla_prefill), wire(self.current_chunk_non_mla),
            wire(self.sequences_include_query), wire(self.cache_index_dtype), wire(self.attention), wire(self.basis), wire(self.cache_epilog), wire(self.cache_kind),
            wire(self.cache_producer), wire(self.index_head_reduction), wire(self.kv), wire(self.kv_layout),
            wire(self.pool_key_indexer), wire(self.sparse_mode), wire(self.attention_contract),
            wire(self.attention_execution), wire(self.attention_tensor_view), wire(self.attention_traffic_plan),
            wire(self.latent_attention_schedule), wire(self.index_cache_page_geometry),
            wire(self.indexed_attention_geometry), wire(self.selection_index_read_bytes), wire(self.paired_sfa),
            wire(self.scorer_geometry), wire(self.cache_format), wire(self.cache_representation),
            wire(self.packed_cache), wire(self.mla_head_padding), wire(self.lightning_indexer_work),
            wire(self.quant_indexer_work), wire(self.rope_parameters), wire(self.cache_representations),
            wire(self.layer_cache_representations), wire(self.attention_seq_lens), wire(self.cache_indices),
            wire(self.kv_lens), wire(self.prefill_rotary_shape), wire(self.sequence_tokens), wire(self.sequences),
        )

EMPTY_OP_ATTENTION_CONTRACT = OpAttentionContract()

@dataclass(frozen=True, slots=True)
class OpMoeContract:
    """Expert routing, token assignments, and dispatch execution."""
    correction_bias_elements: Slot[int] = EMPTY_SLOT
    fused_mc2_level: Slot[int] = EMPTY_SLOT
    group_topk: Slot[int] = EMPTY_SLOT
    groups: Slot[int] = EMPTY_SLOT
    num_experts: Slot[int] = EMPTY_SLOT
    routing_price_owner: Slot[int] = EMPTY_SLOT
    routing_valid_tokens: Slot[int] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    correction_bias_bytes: Slot[float] = EMPTY_SLOT
    eplb_peak_to_avg: Slot[float] = EMPTY_SLOT
    routed_scaling_factor: Slot[float] = EMPTY_SLOT
    routed_weight_read_bytes: Slot[float] = EMPTY_SLOT
    includes_zero_count_experts: Slot[bool] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    noaux_tc: Slot[bool] = EMPTY_SLOT
    renorm: Slot[bool] = EMPTY_SLOT
    shared_owner: Slot[bool] = EMPTY_SLOT
    expert_slot_weight_kind: Slot[op_enums.ExpertSlotWeightKind] = EMPTY_SLOT
    ffn_category: Slot[op_enums.FfnCategory] = EMPTY_SLOT
    ffn_role: Slot[op_enums.FfnRole] = EMPTY_SLOT
    force_eplb_mode: Slot[ForceEplbMode] = EMPTY_SLOT
    moe_comm_mode: Slot[op_enums.MoeCommMode] = EMPTY_SLOT
    moe_transport_kind: Slot[op_enums.MoeTransportKind] = EMPTY_SLOT
    routing_basis: Slot[op_enums.MoeRoutingBasis] = EMPTY_SLOT
    score_function: Slot[op_enums.ScoreFunction] = EMPTY_SLOT
    selection_mode: Slot[op_enums.SelectionMode] = EMPTY_SLOT
    mc2_active_mask_producer: Slot[NodeId] = EMPTY_SLOT
    moe_init_routing: Slot[MoeTransportGeometry] = EMPTY_SLOT
    moe_route: Slot[MoeTransportGeometry] = EMPTY_SLOT
    megamoe_geometry: Slot[FusedExpertTransportGeometry] = EMPTY_SLOT
    routing_realization: Slot[RoutingRealizationContract] = EMPTY_SLOT
    assignment_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT
    source_assignment_partitions: tuple[AssignmentCounts, ...] = ()
    source_assignments: tuple[AssignmentCounts, ...] = ()
    expected_active_experts: Slot[float] = EMPTY_SLOT
    zero_experts: Slot[int] = EMPTY_SLOT
    peer_counts: Slot[tuple[tuple[int, ...], ...]] = EMPTY_SLOT
    peer_rank: Slot[int] = EMPTY_SLOT
    peer_basis: Slot[op_enums.MoeRoutingBasis] = EMPTY_SLOT
    router_topk_mode: Slot[op_enums.RouterTopkMode] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "correction_bias_elements": encode(self.correction_bias_elements),
            "fused_mc2_level": encode(self.fused_mc2_level), "group_topk": encode(self.group_topk),
            "groups": encode(self.groups), "num_experts": encode(self.num_experts),
            "routing_price_owner": encode(self.routing_price_owner), "top_k": encode(self.top_k),
            "routing_valid_tokens": encode(self.routing_valid_tokens),
            "correction_bias_bytes": encode(self.correction_bias_bytes),
            "eplb_peak_to_avg": encode(self.eplb_peak_to_avg),
            "routed_scaling_factor": encode(self.routed_scaling_factor),
            "routed_weight_read_bytes": encode(self.routed_weight_read_bytes),
            "includes_zero_count_experts": encode(self.includes_zero_count_experts),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "noaux_tc": encode(self.noaux_tc), "renorm": encode(self.renorm),
            "shared_owner": encode(self.shared_owner),
            "expert_slot_weight_kind": encode(self.expert_slot_weight_kind),
            "ffn_category": encode(self.ffn_category), "ffn_role": encode(self.ffn_role),
            "force_eplb_mode": encode(self.force_eplb_mode), "moe_comm_mode": encode(self.moe_comm_mode),
            "moe_transport_kind": encode(self.moe_transport_kind),
            "routing_basis": encode(self.routing_basis), "score_function": encode(self.score_function),
            "selection_mode": encode(self.selection_mode),
            "mc2_active_mask_producer": encode(self.mc2_active_mask_producer),
            "moe_init_routing": encode(self.moe_init_routing), "moe_route": encode(self.moe_route),
            "megamoe_geometry": encode(self.megamoe_geometry),
            "routing_realization": encode(self.routing_realization),
            "assignment_ledger": encode(self.assignment_ledger),
            "source_assignment_partitions": encode(self.source_assignment_partitions),
            "source_assignments": encode(self.source_assignments),
            "expected_active_experts": encode(self.expected_active_experts), "zero_experts": encode(self.zero_experts),
            "peer_counts": encode(self.peer_counts), "peer_rank": encode(self.peer_rank),
            "peer_basis": encode(self.peer_basis), "router_topk_mode": encode(self.router_topk_mode),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.correction_bias_elements), wire(self.fused_mc2_level), wire(self.group_topk),
            wire(self.groups), wire(self.num_experts), wire(self.routing_price_owner), wire(self.top_k),
            wire(self.routing_valid_tokens), wire(self.correction_bias_bytes), wire(self.eplb_peak_to_avg),
            wire(self.routed_scaling_factor), wire(self.routed_weight_read_bytes),
            wire(self.includes_zero_count_experts), wire(self.multistream_overlap_shared_expert),
            wire(self.noaux_tc), wire(self.renorm), wire(self.shared_owner), wire(self.expert_slot_weight_kind),
            wire(self.ffn_category), wire(self.ffn_role), wire(self.force_eplb_mode), wire(self.moe_comm_mode),
            wire(self.moe_transport_kind), wire(self.routing_basis), wire(self.score_function),
            wire(self.selection_mode), wire(self.mc2_active_mask_producer), wire(self.moe_init_routing),
            wire(self.moe_route), wire(self.megamoe_geometry), wire(self.routing_realization),
            wire(self.assignment_ledger), wire(self.source_assignment_partitions), wire(self.source_assignments),
            wire(self.expected_active_experts), wire(self.zero_experts), wire(self.peer_counts),
            wire(self.peer_rank), wire(self.peer_basis), wire(self.router_topk_mode),
        )

EMPTY_OP_MOE_CONTRACT = OpMoeContract()

@dataclass(frozen=True, slots=True)
class OpRecurrentContract:
    """Recurrent execution and state capacity declarations."""
    chunk: Slot[int] = EMPTY_SLOT
    chunks: Slot[int] = EMPTY_SLOT
    dk: Slot[int] = EMPTY_SLOT
    dv: Slot[int] = EMPTY_SLOT
    kernel_width: Slot[int] = EMPTY_SLOT
    state_history_slots: Slot[int] = EMPTY_SLOT
    state_rows: Slot[int] = EMPTY_SLOT
    chunk_vector_ops: Slot[float] = EMPTY_SLOT
    state_write_bytes: Slot[float] = EMPTY_SLOT
    async_recover_ssm_commit: Slot[bool] = EMPTY_SLOT
    batch_chunk_norm: Slot[bool] = EMPTY_SLOT
    has_initial_state: Slot[bool] = EMPTY_SLOT
    recover_ssm: Slot[bool] = EMPTY_SLOT
    wy_cube_speculative_verify: Slot[bool] = EMPTY_SLOT
    recurrent_attention_kind: Slot[op_enums.RecurrentKind] = EMPTY_SLOT
    state_contract: Slot[op_enums.RecurrentStateContract] = EMPTY_SLOT
    state_layout: Slot[op_enums.RecurrentStateLayout] = EMPTY_SLOT
    kda_input_projection: Slot[MatrixProjectionGeometry] = EMPTY_SLOT
    state_slots: tuple[int, ...] = ()
    history_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    num_layers: Slot[int] = EMPTY_SLOT
    operation: Slot[op_enums.RecurrentOperation] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "chunk": encode(self.chunk), "chunks": encode(self.chunks), "dk": encode(self.dk),
            "dv": encode(self.dv), "kernel_width": encode(self.kernel_width),
            "state_history_slots": encode(self.state_history_slots), "state_rows": encode(self.state_rows),
            "chunk_vector_ops": encode(self.chunk_vector_ops),
            "state_write_bytes": encode(self.state_write_bytes),
            "async_recover_ssm_commit": encode(self.async_recover_ssm_commit),
            "batch_chunk_norm": encode(self.batch_chunk_norm),
            "has_initial_state": encode(self.has_initial_state), "recover_ssm": encode(self.recover_ssm),
            "wy_cube_speculative_verify": encode(self.wy_cube_speculative_verify),
            "recurrent_attention_kind": encode(self.recurrent_attention_kind),
            "state_contract": encode(self.state_contract), "state_layout": encode(self.state_layout),
            "kda_input_projection": encode(self.kda_input_projection),
            "state_slots": encode(self.state_slots), "history_shape": encode(self.history_shape),
            "num_layers": encode(self.num_layers), "operation": encode(self.operation),
        }

EMPTY_OP_RECURRENT_CONTRACT = OpRecurrentContract()

@dataclass(frozen=True, slots=True)
class OpSpeculationContract:
    """Draft, verify, and n-gram execution declarations."""
    draft_layers: Slot[int] = EMPTY_SLOT
    draft_max_model_len: Slot[int] = EMPTY_SLOT
    draft_vocab_size: Slot[int] = EMPTY_SLOT
    prompt_lookup_max: Slot[int] = EMPTY_SLOT
    prompt_lookup_min: Slot[int] = EMPTY_SLOT
    draft_proposal_tokens: Slot[int] = EMPTY_SLOT
    allow_synthetic_gqa_draft: Slot[bool] = EMPTY_SLOT
    draft_enforce_eager: Slot[bool] = EMPTY_SLOT
    draft_mode: Slot[op_enums.DraftMode] = EMPTY_SLOT
    spec_method: Slot[op_enums.SpeculativeMethod] = EMPTY_SLOT
    ngram_speculator: Slot[op_enums.NgramSpeculator] = EMPTY_SLOT
    speculative: Slot[bool] = EMPTY_SLOT
    consumes_rng: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "draft_layers": encode(self.draft_layers),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "draft_vocab_size": encode(self.draft_vocab_size),
            "prompt_lookup_max": encode(self.prompt_lookup_max),
            "prompt_lookup_min": encode(self.prompt_lookup_min),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "allow_synthetic_gqa_draft": encode(self.allow_synthetic_gqa_draft),
            "draft_enforce_eager": encode(self.draft_enforce_eager), "draft_mode": encode(self.draft_mode),
            "spec_method": encode(self.spec_method), "ngram_speculator": encode(self.ngram_speculator),
            "speculative": encode(self.speculative),
            "consumes_rng": encode(self.consumes_rng),
        }

EMPTY_OP_SPECULATION_CONTRACT = OpSpeculationContract()

@dataclass(frozen=True, slots=True)
class OpFusionContract:
    """Fusion boundaries, their ordered sources, and their executable phases."""
    activation_fusion_mode: Slot[op_enums.ActivationFusionMode] = EMPTY_SLOT
    fusion_group_key: Slot[str] = EMPTY_SLOT
    fusion_role: Slot[op_enums.FusionRole] = EMPTY_SLOT
    fusion_boundary: Slot[FusionBoundaryDeclaration] = EMPTY_SLOT
    transform_boundary: Slot[FusionBoundaryDeclaration] = EMPTY_SLOT
    fusion_tensor_view: Slot[AttentionTensorView] = EMPTY_SLOT
    member_recipes: tuple[str, ...] = ()
    fused_members: tuple[str, ...] = ()
    fusion_semantic_ids: tuple[str, ...] = ()
    fusion_external_outputs: tuple[str, ...] = ()
    semantic_effects: tuple[str, ...] = ()
    fused_origin_scopes: tuple[FusionOriginScope, ...] = ()
    fusion_phases: tuple[FusionPhaseDeclaration, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_fusion_mode": encode(self.activation_fusion_mode),
            "fusion_group_key": encode(self.fusion_group_key), "fusion_role": encode(self.fusion_role),
            "fusion_boundary": encode(self.fusion_boundary),
            "transform_boundary": encode(self.transform_boundary),
            "fusion_tensor_view": encode(self.fusion_tensor_view),
            "member_recipes": encode(self.member_recipes), "fused_members": encode(self.fused_members),
            "fusion_semantic_ids": encode(self.fusion_semantic_ids),
            "fusion_external_outputs": encode(self.fusion_external_outputs),
            "semantic_effects": encode(self.semantic_effects),
            "fused_origin_scopes": encode(self.fused_origin_scopes),
            "fusion_phases": encode(self.fusion_phases),
        }

EMPTY_OP_FUSION_CONTRACT = OpFusionContract()

@dataclass(frozen=True, slots=True)
class OpMemoryContract:
    """Memory access, reads, residency, and buffer footprints."""
    api_bytes_per_rank: Slot[float] = EMPTY_SLOT
    cache_row_bytes: Slot[float] = EMPTY_SLOT
    cert_hbm_bytes: Slot[float] = EMPTY_SLOT
    key_row_bytes: Slot[float] = EMPTY_SLOT
    kv_row_bytes: Slot[float] = EMPTY_SLOT
    local_copy_bytes: Slot[float] = EMPTY_SLOT
    mte1_bytes: Slot[float] = EMPTY_SLOT
    payload_edge_bytes: Slot[float] = EMPTY_SLOT
    payload_row_bytes: Slot[float] = EMPTY_SLOT
    physical_row_bytes: Slot[float] = EMPTY_SLOT
    random_row_cache_line_bytes: Slot[float] = EMPTY_SLOT
    row_bytes: Slot[float] = EMPTY_SLOT
    slot_table_bytes: Slot[float] = EMPTY_SLOT
    ub_peak_bytes: Slot[float] = EMPTY_SLOT
    ub_wall_bytes: Slot[float] = EMPTY_SLOT
    workspace: Slot[BufferName] = EMPTY_SLOT
    zero_fill_bytes: Slot[float] = EMPTY_SLOT
    metadata_buffer_publication: Slot[bool] = EMPTY_SLOT
    pointer_stable: Slot[bool] = EMPTY_SLOT
    single_read_single_write: Slot[bool] = EMPTY_SLOT
    cache_source_residency: Slot[op_enums.MemoryResidency] = EMPTY_SLOT
    direction: Slot[Literal["read", "write", "d2h", "h2d"]] = EMPTY_SLOT
    initial_residency: Slot[op_enums.MemoryResidency] = EMPTY_SLOT
    payload_kind: Slot[op_enums.CachePayloadKind] = EMPTY_SLOT
    read_pipe: Slot[op_enums.MemoryPipe] = EMPTY_SLOT
    storage_mode: Slot[op_enums.StorageMode] = EMPTY_SLOT
    memfabric_call: Slot[MemfabricCallDeclaration] = EMPTY_SLOT
    sparse_kv_offload: Slot[SparseOffloadDeclaration] = EMPTY_SLOT
    memory_accesses: tuple[MemoryAccessDeclaration, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "api_bytes_per_rank": encode(self.api_bytes_per_rank),
            "cache_row_bytes": encode(self.cache_row_bytes), "cert_hbm_bytes": encode(self.cert_hbm_bytes),
            "key_row_bytes": encode(self.key_row_bytes), "kv_row_bytes": encode(self.kv_row_bytes),
            "local_copy_bytes": encode(self.local_copy_bytes), "mte1_bytes": encode(self.mte1_bytes),
            "payload_edge_bytes": encode(self.payload_edge_bytes),
            "payload_row_bytes": encode(self.payload_row_bytes),
            "physical_row_bytes": encode(self.physical_row_bytes),
            "random_row_cache_line_bytes": encode(self.random_row_cache_line_bytes),
            "row_bytes": encode(self.row_bytes), "slot_table_bytes": encode(self.slot_table_bytes),
            "ub_peak_bytes": encode(self.ub_peak_bytes), "ub_wall_bytes": encode(self.ub_wall_bytes),
            "workspace": encode(self.workspace), "zero_fill_bytes": encode(self.zero_fill_bytes),
            "metadata_buffer_publication": encode(self.metadata_buffer_publication),
            "pointer_stable": encode(self.pointer_stable),
            "single_read_single_write": encode(self.single_read_single_write),
            "cache_source_residency": encode(self.cache_source_residency),
            "direction": encode(self.direction), "initial_residency": encode(self.initial_residency),
            "payload_kind": encode(self.payload_kind), "read_pipe": encode(self.read_pipe),
            "storage_mode": encode(self.storage_mode), "memfabric_call": encode(self.memfabric_call),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "memory_accesses": encode(self.memory_accesses),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.api_bytes_per_rank), wire(self.cache_row_bytes), wire(self.cert_hbm_bytes),
            wire(self.key_row_bytes), wire(self.kv_row_bytes), wire(self.local_copy_bytes), wire(self.mte1_bytes),
            wire(self.payload_edge_bytes), wire(self.payload_row_bytes), wire(self.physical_row_bytes),
            wire(self.random_row_cache_line_bytes), wire(self.row_bytes), wire(self.slot_table_bytes),
            wire(self.ub_peak_bytes), wire(self.ub_wall_bytes), wire(self.workspace), wire(self.zero_fill_bytes),
            wire(self.metadata_buffer_publication), wire(self.pointer_stable), wire(self.single_read_single_write),
            wire(self.cache_source_residency), wire(self.direction), wire(self.initial_residency),
            wire(self.payload_kind), wire(self.read_pipe), wire(self.storage_mode), wire(self.memfabric_call),
            wire(self.sparse_kv_offload), wire(self.memory_accesses),
        )

EMPTY_OP_MEMORY_CONTRACT = OpMemoryContract()

@dataclass(frozen=True, slots=True)
class OpLoweringContract(OpLoweringFields):
    """Named native selection, ABI, and executable lowering declarations."""
    aclnn_symbol: Slot[SymbolName] = EMPTY_SLOT
    kernel: Slot[SymbolName] = EMPTY_SLOT
    native_kind: Slot[SymbolName] = EMPTY_SLOT
    vector_sfu_primitive: Slot[PrimitiveId] = EMPTY_SLOT
    law2_block_gemm: Slot[bool] = EMPTY_SLOT
    matrix_mapping_domain: Slot[op_enums.MatrixMappingDomain] = EMPTY_SLOT
    zero_external_casts: Slot[bool] = EMPTY_SLOT
    active_aivs: Slot[int] = EMPTY_SLOT
    kernel_block_size: Slot[int] = EMPTY_SLOT
    launch_count: Slot[int] = EMPTY_SLOT
    launched_blocks: Slot[int] = EMPTY_SLOT
    matrix_groups: Slot[int] = EMPTY_SLOT
    matrix_weight_bank_groups: Slot[int] = EMPTY_SLOT
    metadata_batch: Slot[int] = EMPTY_SLOT
    feature_track: Slot[FeatureTrack] = EMPTY_SLOT
    abi_track_spec: Slot[NativeFeatureReport] = EMPTY_SLOT
    feature_track_report: Slot[NativeFeatureReport] = EMPTY_SLOT
    operator_selection_summary: Slot[NativeFeatureReport] = EMPTY_SLOT
    native_call: Slot[NativeCallDeclaration] = EMPTY_SLOT
    native_implementation: Slot[NativeCallDeclaration] = EMPTY_SLOT
    native_keypool_caller: Slot[NativeCallDeclaration] = EMPTY_SLOT
    native_source: Slot[DeclarationSource] = EMPTY_SLOT
    source: Slot[DeclarationSource] = EMPTY_SLOT
    metadata_call: Slot[NativeCallDeclaration] = EMPTY_SLOT
    program_execution: Slot[NativeProgramExecution] = EMPTY_SLOT
    prepared_mx32_matrix: Slot[MatrixProjectionGeometry] = EMPTY_SLOT
    prologue: Slot[MatrixProjectionGeometry] = EMPTY_SLOT
    hardware_support: Slot[RuntimeHardwareSupport] = EMPTY_SLOT
    selection: Slot[NativeSelection] = EMPTY_SLOT
    resource_work: Slot[ResourceWorkTerms] = EMPTY_SLOT
    occurrence: Slot[OpOccurrenceRef] = EMPTY_SLOT
    op_occ: Slot[OpOccurrenceRef] = EMPTY_SLOT
    matrix_group_rows: tuple[int, ...] = ()
    native_kinds: tuple[SymbolName, ...] = ()
    structure_subgraph_entries: tuple[StructureMembership, ...] = ()
    input_conversion_subgraphs: tuple[str, ...] = ()
    structure_subgraph_memberships: tuple[StructureMembership, ...] = ()
    structure_subgraphs: tuple[StructureMembership, ...] = ()

    binding_state: Slot[Literal["bound_measured", "bound_implementation", "unbound_formula_projection", "unqualified_observation"]] = EMPTY_SLOT
    execution_domain: Slot[Literal["AI_CUBE", "AI_VECTOR", "AI_CPU", "HOST", "HCCL", "DMA", "MIX_AIC", "MIX_AIV"]] = EMPTY_SLOT
    task_type: Slot[Literal["AI_CUBE", "AI_VECTOR", "AI_CPU", "FFTS_PLUS", "HCCL", "DMA", "HOST"]] = EMPTY_SLOT
    context_projection_mode: Slot[Literal["per_layer_qkv", "shared_qkv", "absorbed_mla", "draft_shared", "native", "none"]] = EMPTY_SLOT
    capture_dispatch: Slot[Literal["captured", "eager", "not_established", "piecewise"]] = EMPTY_SLOT
    tensor_copy_kind: Slot[Literal["strided_slice", "contiguous_copy", "view", "gather", "scatter"]] = EMPTY_SLOT
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_id": encode(self.abi_id), "api": encode(self.api), "caller": encode(self.caller),
            "execution_core": encode(self.execution_core),
            "kernel_group": encode(self.kernel_group),
            "invocation_class": encode(self.invocation_class),
            "implementation": encode(self.implementation), "isolation": encode(self.isolation),
            "mode": encode(self.mode), "program_kind": encode(self.program_kind),
            "linear_role": encode(self.linear_role), "envelope_sha256": encode(self.envelope_sha256),
            "metadata_schedule": encode(self.metadata_schedule),
            "model_coverage": encode(self.model_coverage),
            "rms_norm_source_class": encode(self.rms_norm_source_class),
            "semantic_family": encode(self.semantic_family),
            "structure_block": encode(self.structure_block), "structure_role": encode(self.structure_role),
            "timing_boundary": encode(self.timing_boundary),
            "vector_launch_ownership": encode(self.vector_launch_ownership),
            "vector_submode": encode(self.vector_submode), "aclnn_symbol": encode(self.aclnn_symbol),
            "kernel": encode(self.kernel), "native_kind": encode(self.native_kind),
            "vector_sfu_primitive": encode(self.vector_sfu_primitive),
            "law2_block_gemm": encode(self.law2_block_gemm),
            "matrix_mapping_domain": encode(self.matrix_mapping_domain),
            "zero_external_casts": encode(self.zero_external_casts),
            "active_aivs": encode(self.active_aivs), "kernel_block_size": encode(self.kernel_block_size),
            "launch_count": encode(self.launch_count), "launched_blocks": encode(self.launched_blocks),
            "matrix_groups": encode(self.matrix_groups),
            "matrix_weight_bank_groups": encode(self.matrix_weight_bank_groups),
            "metadata_batch": encode(self.metadata_batch), "feature_track": encode(self.feature_track),
            "abi_track_spec": encode(self.abi_track_spec),
            "feature_track_report": encode(self.feature_track_report),
            "operator_selection_summary": encode(self.operator_selection_summary),
            "native_call": encode(self.native_call),
            "native_implementation": encode(self.native_implementation),
            "native_keypool_caller": encode(self.native_keypool_caller),
            "native_source": encode(self.native_source), "source": encode(self.source),
            "metadata_call": encode(self.metadata_call),
            "program_execution": encode(self.program_execution),
            "prepared_mx32_matrix": encode(self.prepared_mx32_matrix), "prologue": encode(self.prologue),
            "hardware_support": encode(self.hardware_support), "selection": encode(self.selection),
            "resource_work": encode(self.resource_work), "occurrence": encode(self.occurrence),
            "op_occ": encode(self.op_occ), "matrix_group_rows": encode(self.matrix_group_rows),
            "native_kinds": encode(self.native_kinds),
            "structure_subgraph_entries": encode(self.structure_subgraph_entries),
            "input_conversion_subgraphs": encode(self.input_conversion_subgraphs),
            "structure_subgraph_memberships": encode(self.structure_subgraph_memberships),
            "structure_subgraphs": encode(self.structure_subgraphs),
            "binding_state": encode(self.binding_state),
            "execution_domain": encode(self.execution_domain),
            "task_type": encode(self.task_type),
            "context_projection_mode": encode(self.context_projection_mode),
            "capture_dispatch": encode(self.capture_dispatch),
            "tensor_copy_kind": encode(self.tensor_copy_kind),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.abi_id), wire(self.api), wire(self.caller), wire(self.execution_core), wire(self.kernel_group),
            wire(self.invocation_class), wire(self.implementation), wire(self.isolation), wire(self.mode),
            wire(self.program_kind), wire(self.linear_role), wire(self.envelope_sha256),
            wire(self.metadata_schedule), wire(self.model_coverage), wire(self.rms_norm_source_class),
            wire(self.semantic_family), wire(self.structure_block), wire(self.structure_role),
            wire(self.timing_boundary), wire(self.vector_launch_ownership), wire(self.vector_submode),
            wire(self.aclnn_symbol), wire(self.kernel), wire(self.native_kind), wire(self.vector_sfu_primitive),
            wire(self.law2_block_gemm), wire(self.matrix_mapping_domain), wire(self.zero_external_casts),
            wire(self.active_aivs), wire(self.kernel_block_size), wire(self.launch_count),
            wire(self.launched_blocks), wire(self.matrix_groups), wire(self.matrix_weight_bank_groups),
            wire(self.metadata_batch), wire(self.feature_track), wire(self.abi_track_spec),
            wire(self.feature_track_report), wire(self.operator_selection_summary), wire(self.native_call),
            wire(self.native_implementation), wire(self.native_keypool_caller), wire(self.native_source),
            wire(self.source), wire(self.metadata_call), wire(self.program_execution),
            wire(self.prepared_mx32_matrix), wire(self.prologue), wire(self.hardware_support), wire(self.selection),
            wire(self.resource_work), wire(self.occurrence), wire(self.op_occ), wire(self.matrix_group_rows),
            wire(self.native_kinds), wire(self.structure_subgraph_entries), wire(self.input_conversion_subgraphs),
            wire(self.structure_subgraph_memberships), wire(self.structure_subgraphs), wire(self.binding_state),
            wire(self.execution_domain), wire(self.task_type), wire(self.context_projection_mode),
            wire(self.capture_dispatch), wire(self.tensor_copy_kind),
        )


EMPTY_OP_LOWERING_CONTRACT = OpLoweringContract()

@dataclass(frozen=True, slots=True)
class OpPointwiseContract:
    """Normalization and pointwise launch parameters."""
    activation: Slot[op_enums.ActivationKind] = EMPTY_SLOT
    clipped_swiglu_stage: Slot[op_enums.ClippedSwigluStage] = EMPTY_SLOT
    formula: Slot[op_enums.PointwiseFormula] = EMPTY_SLOT
    norm_type: Slot[op_enums.NormKind] = EMPTY_SLOT
    normalization: Slot[op_enums.Normalization] = EMPTY_SLOT
    bias: Slot[bool] = EMPTY_SLOT
    gate_present: Slot[bool] = EMPTY_SLOT
    norm_has_bias: Slot[bool] = EMPTY_SLOT
    norm_has_weight: Slot[bool] = EMPTY_SLOT
    norm_eps: Slot[float] = EMPTY_SLOT
    norm_gamma_runtime_bytes: Slot[float] = EMPTY_SLOT
    norm_weight_offset: Slot[float] = EMPTY_SLOT
    hc_mult: Slot[int] = EMPTY_SLOT
    hc_role: Slot[op_enums.HyperConnOpRole] = EMPTY_SLOT
    vocab_mask: Slot[bool] = EMPTY_SLOT
    hidden_size: Slot[int] = EMPTY_SLOT
    reduction_width: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation": encode(self.activation),
            "clipped_swiglu_stage": encode(self.clipped_swiglu_stage), "formula": encode(self.formula),
            "norm_type": encode(self.norm_type), "normalization": encode(self.normalization),
            "bias": encode(self.bias), "gate_present": encode(self.gate_present),
            "norm_has_bias": encode(self.norm_has_bias), "norm_has_weight": encode(self.norm_has_weight),
            "norm_eps": encode(self.norm_eps),
            "norm_gamma_runtime_bytes": encode(self.norm_gamma_runtime_bytes),
            "norm_weight_offset": encode(self.norm_weight_offset), "hc_mult": encode(self.hc_mult),
            "hc_role": encode(self.hc_role), "vocab_mask": encode(self.vocab_mask),
            "hidden_size": encode(self.hidden_size), "reduction_width": encode(self.reduction_width),
        }


EMPTY_OP_POINTWISE_CONTRACT = OpPointwiseContract()

@dataclass(frozen=True, slots=True)
class OpRuntimeContract:
    """Resolved serving state and workload execution limits."""
    checkpoint_repo_id: Slot[ModelKey] = EMPTY_SLOT
    deployment_mode: Slot[DeploymentRole] = EMPTY_SLOT
    idx: Slot[str] = EMPTY_SLOT
    sku: Slot[str] = EMPTY_SLOT
    unmodeled_component: Slot[str] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    va_recommended: Slot[bool] = EMPTY_SLOT
    layers: Slot[int] = EMPTY_SLOT
    max_model_len: Slot[int] = EMPTY_SLOT
    va_recommended_mtp_proposal_tokens: Slot[int] = EMPTY_SLOT
    execution_policy: Slot[OpExecutionPolicy] = EMPTY_SLOT
    single_spine: Slot[NativeFeatureReport] = EMPTY_SLOT
    unmodeled_features: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "checkpoint_repo_id": encode(self.checkpoint_repo_id), "deployment_mode": encode(self.deployment_mode),
            "idx": encode(self.idx), "sku": encode(self.sku), "unmodeled_component": encode(self.unmodeled_component),
            "enable_prefix_caching": encode(self.enable_prefix_caching), "enable_torch_compile": encode(self.enable_torch_compile),
            "va_recommended": encode(self.va_recommended), "layers": encode(self.layers), "max_model_len": encode(self.max_model_len),
            "va_recommended_mtp_proposal_tokens": encode(self.va_recommended_mtp_proposal_tokens),
            "execution_policy": encode(self.execution_policy), "single_spine": encode(self.single_spine),
            "unmodeled_features": encode(self.unmodeled_features),
        }


EMPTY_OP_RUNTIME_CONTRACT = OpRuntimeContract()

@dataclass(frozen=True, slots=True)
class OpTokenWorkContract:
    """Token, media, and embedding dimensions and charged work."""
    charged_lookups: Slot[int] = EMPTY_SLOT
    frames: Slot[int] = EMPTY_SLOT
    lookups: Slot[int] = EMPTY_SLOT
    payload_rows: Slot[int] = EMPTY_SLOT
    pos_embed_tokens: Slot[int] = EMPTY_SLOT
    row_elements: Slot[int] = EMPTY_SLOT
    tables: Slot[int] = EMPTY_SLOT
    token_aligned_rows: Slot[int] = EMPTY_SLOT
    tokens: Slot[int] = EMPTY_SLOT
    vocab_cols_per_rank: Slot[int] = EMPTY_SLOT
    vocab_padded_size: Slot[int] = EMPTY_SLOT
    vocab_size: Slot[int] = EMPTY_SLOT
    expected_rows: Slot[float] = EMPTY_SLOT
    issued_flops: Slot[float] = EMPTY_SLOT
    logical_flops: Slot[float] = EMPTY_SLOT
    selected_token_rows: Slot[float] = EMPTY_SLOT
    source_rows: Slot[float] = EMPTY_SLOT
    parameter_id: Slot[ParameterSelectorId] = EMPTY_SLOT
    embedding_role: Slot[op_enums.EmbeddingRole] = EMPTY_SLOT
    patch_embed_kind: Slot[op_enums.PatchEmbedKind] = EMPTY_SLOT
    table_id: Slot[int] = EMPTY_SLOT
    selected_request_ids: tuple[str, ...] = ()
    media_tokens_by_request: tuple[RequestTokenCount, ...] = ()
    selected_tokens_by_request: tuple[RequestTokenCount, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "charged_lookups": encode(self.charged_lookups), "frames": encode(self.frames),
            "lookups": encode(self.lookups), "payload_rows": encode(self.payload_rows),
            "pos_embed_tokens": encode(self.pos_embed_tokens), "row_elements": encode(self.row_elements),
            "tables": encode(self.tables), "token_aligned_rows": encode(self.token_aligned_rows),
            "tokens": encode(self.tokens), "vocab_cols_per_rank": encode(self.vocab_cols_per_rank),
            "vocab_padded_size": encode(self.vocab_padded_size), "vocab_size": encode(self.vocab_size),
            "expected_rows": encode(self.expected_rows), "issued_flops": encode(self.issued_flops),
            "logical_flops": encode(self.logical_flops),
            "selected_token_rows": encode(self.selected_token_rows),
            "source_rows": encode(self.source_rows), "parameter_id": encode(self.parameter_id),
            "embedding_role": encode(self.embedding_role), "patch_embed_kind": encode(self.patch_embed_kind),
            "table_id": encode(self.table_id), "selected_request_ids": encode(self.selected_request_ids),
            "media_tokens_by_request": encode(self.media_tokens_by_request),
            "selected_tokens_by_request": encode(self.selected_tokens_by_request),
        }


EMPTY_OP_TOKEN_WORK_CONTRACT = OpTokenWorkContract()

@dataclass(frozen=True, slots=True)
class OpExecutionContract:
    """Execution declarations partitioned by the mechanism that consumes them."""
    attention: OpAttentionContract = EMPTY_OP_ATTENTION_CONTRACT
    moe: OpMoeContract = EMPTY_OP_MOE_CONTRACT
    recurrent: OpRecurrentContract = EMPTY_OP_RECURRENT_CONTRACT
    speculation: OpSpeculationContract = EMPTY_OP_SPECULATION_CONTRACT
    fusion: OpFusionContract = EMPTY_OP_FUSION_CONTRACT
    memory: OpMemoryContract = EMPTY_OP_MEMORY_CONTRACT
    lowering: OpLoweringContract = EMPTY_OP_LOWERING_CONTRACT
    pointwise: OpPointwiseContract = EMPTY_OP_POINTWISE_CONTRACT
    runtime: OpRuntimeContract = EMPTY_OP_RUNTIME_CONTRACT
    token_work: OpTokenWorkContract = EMPTY_OP_TOKEN_WORK_CONTRACT
    matrix: Slot[MatrixExecutionDeclaration] = EMPTY_SLOT
    transport: Slot[TransportExecutionDeclaration] = EMPTY_SLOT
    kernels: Slot[KernelExecutionDeclarations] = EMPTY_SLOT
    operands: Slot[OperandExecutionDeclaration] = EMPTY_SLOT
    rewrite: Slot[RewriteExecutionDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        encode_part = execution_part_encoder(encode)
        return {
            "matrix": encode(self.matrix), "transport": encode(self.transport), "kernels": encode(self.kernels),
            "operands": encode(self.operands), "rewrite": encode(self.rewrite),
            "attention": encode_part(self.attention), "moe": encode_part(self.moe),
            "recurrent": encode_part(self.recurrent), "speculation": encode_part(self.speculation),
            "fusion": encode_part(self.fusion), "memory": encode_part(self.memory),
            "lowering": encode_part(self.lowering), "pointwise": encode_part(self.pointwise),
            "runtime": encode_part(self.runtime), "token_work": encode_part(self.token_work),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.matrix), wire(self.transport), wire(self.kernels), wire(self.operands), wire(self.rewrite), wire(self.attention),
            wire(self.moe), wire(self.recurrent), wire(self.speculation), wire(self.fusion), wire(self.memory), wire(self.lowering),
            wire(self.pointwise), wire(self.runtime), wire(self.token_work),
        )


EMPTY_OP_EXECUTION_CONTRACT = OpExecutionContract()

_cache_canonical_defaults(
    EMPTY_OP_ATTENTION_CONTRACT, EMPTY_OP_MOE_CONTRACT, EMPTY_OP_RECURRENT_CONTRACT,
    EMPTY_OP_SPECULATION_CONTRACT, EMPTY_OP_FUSION_CONTRACT, EMPTY_OP_MEMORY_CONTRACT,
    EMPTY_OP_LOWERING_CONTRACT, EMPTY_OP_POINTWISE_CONTRACT, EMPTY_OP_RUNTIME_CONTRACT,
    EMPTY_OP_TOKEN_WORK_CONTRACT, EMPTY_OP_EXECUTION_CONTRACT,
)
