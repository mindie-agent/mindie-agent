# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared field layouts for the operator attention and sharding contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import op_enums
from .bindings import DTypeCode
from .domain_types import AxisName, CommunicatorId, NodeId, OpFamilyId, SymbolName
from .op_domain_contracts import IntSpan, KernelGroupDeclaration
from .total_values import EMPTY_SLOT, Slot

CollectiveKind = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast",
    "gather", "scatter", "send", "recv", "sendrecv", "allgatherv", "direct_peer",
]


@dataclass(frozen=True, slots=True)
class OpShardingFields:
    comm_axis: Slot[AxisName] = EMPTY_SLOT
    group_axis: Slot[AxisName] = EMPTY_SLOT
    kda_parallel_axis: Slot[AxisName] = EMPTY_SLOT
    collective: Slot[CollectiveKind] = EMPTY_SLOT
    collective_id: Slot[CommunicatorId] = EMPTY_SLOT
    reverse_of_collective: Slot[CommunicatorId] = EMPTY_SLOT
    reduce_op: Slot[Literal["sum", "max", "min", "prod", "avg"]] = EMPTY_SLOT
    gather_position: Slot[op_enums.GatherPosition] = EMPTY_SLOT
    ep_alltoall_relay_stage: Slot[op_enums.CommStage] = EMPTY_SLOT
    tp_output_placement: Slot[op_enums.TpOutputPlacement] = EMPTY_SLOT
    traffic_model: Slot[op_enums.MoeRoutingBasis] = EMPTY_SLOT
    pcp_c2_ring_write_rows: Slot[int] = EMPTY_SLOT
    pcp_c2_genuine_ring_writes: Slot[int] = EMPTY_SLOT
    pcp_c2_peer_send_counts: tuple[int, ...] = ()
    local_tp_partition: Slot[Literal["column", "row", "group_pair_a", "group_pair_b"]] = EMPTY_SLOT
    local_tp_stride: Slot[int] = EMPTY_SLOT
    local_tp_template_rows: Slot[int] = EMPTY_SLOT
    cp: Slot[int] = EMPTY_SLOT
    cp_interleave: Slot[int] = EMPTY_SLOT
    cp_kv_cache_interleave_size: Slot[int] = EMPTY_SLOT
    data_parallel_context: Slot[int] = EMPTY_SLOT
    dcp_degree: Slot[int] = EMPTY_SLOT
    dcp_row_shard: Slot[int] = EMPTY_SLOT
    destination_stage: Slot[int] = EMPTY_SLOT
    dp: Slot[int] = EMPTY_SLOT
    ep: Slot[int] = EMPTY_SLOT
    ep_rank: Slot[int] = EMPTY_SLOT
    group_count: Slot[int] = EMPTY_SLOT
    comm_group_size: Slot[int] = EMPTY_SLOT
    local_heads: Slot[int] = EMPTY_SLOT
    local_experts: Slot[int] = EMPTY_SLOT
    local_tp_width: Slot[int] = EMPTY_SLOT
    pcp: Slot[int] = EMPTY_SLOT
    pcp_peer_rows: Slot[int] = EMPTY_SLOT
    pcp_c2_ring_rows: Slot[int] = EMPTY_SLOT
    pcp_c2_send_rows: Slot[int] = EMPTY_SLOT
    row_shard_tp: Slot[int] = EMPTY_SLOT
    source_stage: Slot[int] = EMPTY_SLOT
    steps: Slot[int] = EMPTY_SLOT
    tp: Slot[int] = EMPTY_SLOT
    local_tp_degree: Slot[int] = EMPTY_SLOT
    ep_alltoall_physical_row_start: Slot[int] = EMPTY_SLOT
    ep_alltoall_physical_row_stop: Slot[int] = EMPTY_SLOT
    ep_alltoall_segment_expert_bank_rows: Slot[int] = EMPTY_SLOT
    assembled_bytes: Slot[float] = EMPTY_SLOT
    ep_alltoall_weight_scale: Slot[float] = EMPTY_SLOT
    ep_overlap_ratio: Slot[float] = EMPTY_SLOT
    padded_exchange_bytes: Slot[float] = EMPTY_SLOT
    wire_bytes: Slot[float] = EMPTY_SLOT
    dcp_q_replicate: Slot[bool] = EMPTY_SLOT
    enable_pcp_o_proj_weight_sharding: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    ep_alltoall_overlap_branch: Slot[bool] = EMPTY_SLOT
    ep_transport_mode: Slot[bool] = EMPTY_SLOT
    quantized_allreduce: Slot[bool] = EMPTY_SLOT
    replicated: Slot[bool] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    local_tp_applied: Slot[bool] = EMPTY_SLOT
    idle_pcp_hupdate: Slot[bool] = EMPTY_SLOT
    pcp_restore: Slot[bool] = EMPTY_SLOT
    transpose_of_source_assignments: Slot[bool] = EMPTY_SLOT
    ep_alltoall_column_cut: Slot[IntSpan] = EMPTY_SLOT
    ep_alltoall_column_span: Slot[IntSpan] = EMPTY_SLOT
    ep_alltoall_row_cut: Slot[IntSpan] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class OpAttentionFields:
    attention_batch: Slot[int] = EMPTY_SLOT
    attention_score_pairs: Slot[int] = EMPTY_SLOT
    block_table_columns: Slot[int] = EMPTY_SLOT
    cache_index_row_stride: Slot[int] = EMPTY_SLOT
    compress_ratio: Slot[int] = EMPTY_SLOT
    context_rows: Slot[int] = EMPTY_SLOT
    head_dim: Slot[int] = EMPTY_SLOT
    heads: Slot[int] = EMPTY_SLOT
    index_context_partitions: Slot[int] = EMPTY_SLOT
    index_score_shards: Slot[int] = EMPTY_SLOT
    invalid_sentinel: Slot[int] = EMPTY_SLOT
    kv_block_size: Slot[int] = EMPTY_SLOT
    kv_heads: Slot[int] = EMPTY_SLOT
    kv_lora_rank: Slot[int] = EMPTY_SLOT
    kv_plane_count: Slot[int] = EMPTY_SLOT
    kv_sweeps: Slot[int] = EMPTY_SLOT
    local_pairs: Slot[int] = EMPTY_SLOT
    manager_block_size: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    pad_slot_id: Slot[int] = EMPTY_SLOT
    physical_query_rows: Slot[int] = EMPTY_SLOT
    prepared_heads: Slot[int] = EMPTY_SLOT
    query_rows: Slot[int] = EMPTY_SLOT
    rotary_dim: Slot[int] = EMPTY_SLOT
    rotated_tokens: Slot[int] = EMPTY_SLOT
    sel_topk: Slot[int] = EMPTY_SLOT
    tail_rows: Slot[int] = EMPTY_SLOT
    v_head_dim: Slot[int] = EMPTY_SLOT
    valid_store_rows: Slot[int] = EMPTY_SLOT
    value_head_dim: Slot[int] = EMPTY_SLOT
    cert_kv_hbm_read_bytes: Slot[float] = EMPTY_SLOT
    logical_pairs: Slot[float] = EMPTY_SLOT
    softmax_scale: Slot[float] = EMPTY_SLOT
    cache_visible: Slot[bool] = EMPTY_SLOT
    direct_cache_write: Slot[bool] = EMPTY_SLOT
    do_rope: Slot[bool] = EMPTY_SLOT
    index_candidate_filter: Slot[bool] = EMPTY_SLOT
    inverse: Slot[bool] = EMPTY_SLOT
    k_eq_v_runtime_cloned_v: Slot[bool] = EMPTY_SLOT
    noncausal: Slot[bool] = EMPTY_SLOT
    region_csa: Slot[bool] = EMPTY_SLOT
    sharded_fused_sort: Slot[bool] = EMPTY_SLOT
    unabsorbed_mla_prefill: Slot[bool] = EMPTY_SLOT
    current_chunk_non_mla: Slot[bool] = EMPTY_SLOT
    sequences_include_query: Slot[bool] = EMPTY_SLOT
    cache_index_dtype: Slot[DTypeCode] = EMPTY_SLOT
    attention: Slot[op_enums.AttentionKind] = EMPTY_SLOT
    basis: Slot[op_enums.CacheBasis] = EMPTY_SLOT
    cache_epilog: Slot[SymbolName] = EMPTY_SLOT
    cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT
    cache_producer: Slot[NodeId] = EMPTY_SLOT
    index_head_reduction: Slot[op_enums.IndexHeadReduction] = EMPTY_SLOT
    kv: Slot[op_enums.KvKind] = EMPTY_SLOT
    kv_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    pool_key_indexer: Slot[SymbolName] = EMPTY_SLOT
    sparse_mode: Slot[int] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class OpLoweringFields:
    abi_id: Slot[str] = EMPTY_SLOT
    api: Slot[str] = EMPTY_SLOT
    caller: Slot[str] = EMPTY_SLOT
    execution_core: Slot[op_enums.ExecutionCore] = EMPTY_SLOT
    invocation_class: Slot[op_enums.InvocationClass] = EMPTY_SLOT
    kernel_group: Slot[KernelGroupDeclaration] = EMPTY_SLOT
    implementation: Slot[str] = EMPTY_SLOT
    isolation: Slot[op_enums.ExecutionIsolation] = EMPTY_SLOT
    mode: Slot[op_enums.LoweringMode] = EMPTY_SLOT
    program_kind: Slot[op_enums.ProgramKind] = EMPTY_SLOT
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT
    envelope_sha256: Slot[str] = EMPTY_SLOT
    metadata_schedule: Slot[op_enums.MetadataSchedule] = EMPTY_SLOT
    model_coverage: Slot[op_enums.ModelCoverage] = EMPTY_SLOT
    rms_norm_source_class: Slot[op_enums.RmsNormSourceClass] = EMPTY_SLOT
    semantic_family: Slot[OpFamilyId] = EMPTY_SLOT
    structure_block: Slot[op_enums.StructureBlock] = EMPTY_SLOT
    structure_role: Slot[op_enums.StructureRole] = EMPTY_SLOT
    timing_boundary: Slot[op_enums.TimingBoundary] = EMPTY_SLOT
    vector_launch_ownership: Slot[op_enums.VectorLaunchOwnership] = EMPTY_SLOT
    vector_submode: Slot[op_enums.VectorSubmode] = EMPTY_SLOT
