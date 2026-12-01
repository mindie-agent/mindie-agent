# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility imports for :mod:`mindie_agent.sim.prediction.operators.context_parallel`."""

from mindie_agent.sim.catalog.context_parallel import (
    split_sparse_dcp_batch as split_sparse_dcp_batch,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _COMM_AXIS_BY_GROUP_AXIS as _COMM_AXIS_BY_GROUP_AXIS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _FUSED_SORT_BITONIC_HALF as _FUSED_SORT_BITONIC_HALF,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _FUSED_SORT_PERCENT_BASE as _FUSED_SORT_PERCENT_BASE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _GROUP_META_KEYS as _GROUP_META_KEYS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _MIN_FUSED_SORT_ROW_PERCENT as _MIN_FUSED_SORT_ROW_PERCENT,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _MIN_SHARDED_WORLD_FOR_FUSED_SORT as _MIN_SHARDED_WORLD_FOR_FUSED_SORT,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ATTENTION_UPDATE_LSE_EXP_OPS as ATTENTION_UPDATE_LSE_EXP_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ATTENTION_UPDATE_MAX_EFFECTIVE_SP as ATTENTION_UPDATE_MAX_EFFECTIVE_SP,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ATTENTION_UPDATE_PIPELINE_SLOTS as ATTENTION_UPDATE_PIPELINE_SLOTS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ATTENTION_UPDATE_SOURCE as ATTENTION_UPDATE_SOURCE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ATTENTION_UPDATE_TILE_CAP as ATTENTION_UPDATE_TILE_CAP,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    CAUSAL_SPARSE_MODE as CAUSAL_SPARSE_MODE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    CP_CHUNKED_PREFILL_STREAM as CP_CHUNKED_PREFILL_STREAM,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    CP_DECODE_COMM_STREAM as CP_DECODE_COMM_STREAM,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    CP_STRATEGY as CP_STRATEGY,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    CP_WEIGHT_STREAM as CP_WEIGHT_STREAM,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_BATCHED_BLOCK_ROWS as DCP_BATCHED_BLOCK_ROWS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_BATCHED_MAX_HEAD_DIM as DCP_BATCHED_MAX_HEAD_DIM,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_BATCHED_ROW_CORE_RATIO as DCP_BATCHED_ROW_CORE_RATIO,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_FAST_MERGE_MAX_BLOCK_D as DCP_FAST_MERGE_MAX_BLOCK_D,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_LSE_MERGE_EAGER_RECIPE as DCP_LSE_MERGE_EAGER_RECIPE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DCP_LSE_MERGE_RECIPE as DCP_LSE_MERGE_RECIPE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DEQUANT_VECTOR_OPS as DEQUANT_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    FAST_LSE_WIRE_BYTES as FAST_LSE_WIRE_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    FP8_FORMATS as FP8_FORMATS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    FP32_BYTES as FP32_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    GENERIC_LSE_WIRE_BYTES as GENERIC_LSE_WIRE_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    INT8_BYTES as INT8_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    INT32_BYTES as INT32_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    IO_HBM_CATEGORY as IO_HBM_CATEGORY,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    MAX_HEADS as MAX_HEADS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    MERGE_OPS as MERGE_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    MS_PER_SECOND as MS_PER_SECOND,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACK_LSE_OPS as PACK_LSE_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACKED_C8_GROUP_SIZE as PACKED_C8_GROUP_SIZE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACKED_C8_LATENT as PACKED_C8_LATENT,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACKED_C8_ROPE as PACKED_C8_ROPE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACKED_CACHE_DTYPES as PACKED_CACHE_DTYPES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PACKED_KERNEL as PACKED_KERNEL,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PAIRED_FP8_QSFA_IMPLEMENTATION as PAIRED_FP8_QSFA_IMPLEMENTATION,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PAIRED_INT8_C8_SFA_IMPLEMENTATION as PAIRED_INT8_C8_SFA_IMPLEMENTATION,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PAIRED_SFA_CALLS as PAIRED_SFA_CALLS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PAIRED_SFA_SOURCE as PAIRED_SFA_SOURCE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    QUANT_VECTOR_OPS as QUANT_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    QUANTIZED_ALLREDUCE_MAX_WORLD as QUANTIZED_ALLREDUCE_MAX_WORLD,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    QUANTIZED_ALLREDUCE_MIN_CHANNELS as QUANTIZED_ALLREDUCE_MIN_CHANNELS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    QUANTIZED_ALLREDUCE_MIN_NUMEL as QUANTIZED_ALLREDUCE_MIN_NUMEL,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    REMAP_VECTOR_OPS as REMAP_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    RING_WRITE_VECTOR_OPS as RING_WRITE_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SFA_MAX_GENERIC_QUERY_GROUP_SIZE as SFA_MAX_GENERIC_QUERY_GROUP_SIZE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SFA_PADDED_QUERY_GROUP_SIZE as SFA_PADDED_QUERY_GROUP_SIZE,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_A3_CAST_OPS_PER_SORT as SHARDED_A3_CAST_OPS_PER_SORT,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_FUSED_SORT_TOPK as SHARDED_FUSED_SORT_TOPK,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES as SHARDED_INDEXER_CANDIDATE_ENTRY_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_INDEXER_MIN_TILE_ROWS as SHARDED_INDEXER_MIN_TILE_ROWS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_INDEXER_TILE_BUDGET_BYTES as SHARDED_INDEXER_TILE_BUDGET_BYTES,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_SORT_STAGES_PER_LAYER as SHARDED_SORT_STAGES_PER_LAYER,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SHARDED_SORT_VECTOR_OPS as SHARDED_SORT_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SINGLE_SFA_CALL as SINGLE_SFA_CALL,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SOFTMAX_VECTOR_OPS_PER_PAIR as SOFTMAX_VECTOR_OPS_PER_PAIR,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    UNPERMUTE_VECTOR_OPS as UNPERMUTE_VECTOR_OPS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    V41_STATE_RING_ROWS as V41_STATE_RING_ROWS,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    Any as Any,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    DcpLayerExecutionPlan as DcpLayerExecutionPlan,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    Mapping as Mapping,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    ModelingError as ModelingError,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    OperatorPlan as OperatorPlan,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    OpSpec as OpSpec,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    Phase as Phase,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    PlannedRecipe as PlannedRecipe,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    Sequence as Sequence,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    SparseDcpSequence as SparseDcpSequence,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    TiledFlashAndPagedAttentionRecipe as TiledFlashAndPagedAttentionRecipe,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    Work as Work,
)
from mindie_agent.sim.prediction.operators.context_parallel import __all__ as __all__
from mindie_agent.sim.prediction.operators.context_parallel import (
    _allreduce_group_size as _allreduce_group_size,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _bind_dcp_merge_dram as _bind_dcp_merge_dram,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _build_dcp_lse_merge as _build_dcp_lse_merge,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _build_paired_qsfa as _build_paired_qsfa,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _dcp_lse_admit_bytes as _dcp_lse_admit_bytes,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _DcpLseMergeRecipe as _DcpLseMergeRecipe,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _emit_dcp_lse_merge as _emit_dcp_lse_merge,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _expand_dcp_lse_merge_kernels as _expand_dcp_lse_merge_kernels,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _extract_quantized_allreduce_dict as _extract_quantized_allreduce_dict,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _is_power_of_two as _is_power_of_two,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _packed_sfa_dcp_critical_sequences as _packed_sfa_dcp_critical_sequences,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _parse_bool_flag as _parse_bool_flag,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _quantized_allreduce_config as _quantized_allreduce_config,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _round_per_query_selected_rows as _round_per_query_selected_rows,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    _runtime_flag as _runtime_flag,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    active_layer_dcp as active_layer_dcp,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    active_layer_dcp_factors as active_layer_dcp_factors,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    build_dcp_layer_execution_plan as build_dcp_layer_execution_plan,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    cache_format as cache_format,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    comm_op as comm_op,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    cp_interleave as cp_interleave,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    dataclass as dataclass,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    dcp_q_replicate_enabled as dcp_q_replicate_enabled,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    dtype_bytes as dtype_bytes,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_dcp_output_exchange_combine as emit_dcp_output_exchange_combine,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_dcp_query_gather as emit_dcp_query_gather,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_mtp_current_attention as emit_mtp_current_attention,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_pcp_hidden_gather_restore as emit_pcp_hidden_gather_restore,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_pcp_o_proj_weight_allgather as emit_pcp_o_proj_weight_allgather,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_pcp_restore_unpermute as emit_pcp_restore_unpermute,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_sfa_index_remap as emit_sfa_index_remap,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_sfa_prefill_kv_gather as emit_sfa_prefill_kv_gather,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_v41_pcp_c2_ring_gather as emit_v41_pcp_c2_ring_gather,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    emit_v41_pcp_c2_ring_write as emit_v41_pcp_c2_ring_write,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    expand_dcp_lse_eager_kernels as expand_dcp_lse_eager_kernels,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    io_weight as io_weight,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    is_fast_sfa_dcp_exchange as is_fast_sfa_dcp_exchange,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    layer_dcp_degree as layer_dcp_degree,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    layer_dcp_factors as layer_dcp_factors,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    math as math,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    owned_positions as owned_positions,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    packed_sfa_geometry as packed_sfa_geometry,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    paired_sfa_attention_batch as paired_sfa_attention_batch,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    paired_sfa_calls as paired_sfa_calls,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    pcp_activation_gather_scale as pcp_activation_gather_scale,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    pcp_o_proj_weight_sharding_enabled as pcp_o_proj_weight_sharding_enabled,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    pcp_quantized_allgather_enabled as pcp_quantized_allgather_enabled,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    pcp_rank_chunk_ranges as pcp_rank_chunk_ranges,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    pcp_uniform_peer_rows as pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    quantized_allreduce_eligible as quantized_allreduce_eligible,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    recipes as recipes,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    replace as replace,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    resolve_cp_rank_candidates as resolve_cp_rank_candidates,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    resolve_dcp_cohort_decode as resolve_dcp_cohort_decode,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    rewrite_quantized_allreduce as rewrite_quantized_allreduce,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    sharded_candidate_allgather_tiles as sharded_candidate_allgather_tiles,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    sharded_fused_sort_eligible as sharded_fused_sort_eligible,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    sharded_indexer_tile_rows as sharded_indexer_tile_rows,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    should_split_mtp_dcp as should_split_mtp_dcp,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    split_sparse_dcp_batch_per_sequence as split_sparse_dcp_batch_per_sequence,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    tiled_phased_program as tiled_phased_program,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    validate_quantized_allreduce_runtime as validate_quantized_allreduce_runtime,
)
from mindie_agent.sim.prediction.operators.context_parallel import (
    vector_op as vector_op,
)
