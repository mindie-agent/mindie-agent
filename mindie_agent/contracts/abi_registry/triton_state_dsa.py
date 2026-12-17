# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ABI signatures for Ascend state, sparse indexer, and quantization operators.

[Role]
  Describe the named profiler operators using pinned source definitions or launches.

[Invariants]
  Slots retain source order within each direction. A buffer read and written
  by a kernel can appear in both directions. Notes identify trace differences.

[Timeouts & Locks]
  In-memory construction requires no waits or locks.

[Side-Effect Policy]
  Assemble immutable templates without runtime I/O.
"""

from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)

_VLLM = "vllm-ascend@0744daac050fc7708e16a7d823e693fa4b55aace"
_NN = "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd"
_TRANSFORMER = "ops-transformer@b377889a417a96696d358aa5e1ffc9fc090236d0"


def _in(
    name: str, role: str = "activation", *, optional: bool = False, is_list: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, name, "input", role, optional=optional, is_list=is_list, undefined_means_null=optional
    )


def _out(name: str, role: str = "activation", *, optional: bool = False) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, name, "output", role, optional=optional)


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="layer_norm_gated_fwd_kernel",
        family="norm",
        ecosystem="triton",
        inputs=(
            _in("x"),
            _in("g", "gate"),
            _in("w", "weight", optional=True),
            _in("b", "bias", optional=True),
            _in("residual", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("residual_out", optional=True),
            _out("mean", "workspace", optional=True),
            _out("rstd", "workspace", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("eps", "float", required=True),
            AbiAttrTemplate("T", "int", required=True),
            AbiAttrTemplate("Y_ROWS", "int", required=True),
            AbiAttrTemplate("G_ROW_STRIDE", "int", required=True),
            AbiAttrTemplate("G_COL_STRIDE", "int", required=True),
            AbiAttrTemplate("D", "int", required=True),
            AbiAttrTemplate("H", "int", required=True),
            AbiAttrTemplate("PAD_OUTPUT", "bool", required=True),
            AbiAttrTemplate("PACKED_GATE", "bool", required=True),
            AbiAttrTemplate("STRIDED_GATE", "bool", required=True),
            AbiAttrTemplate("STORE_RSTD", "bool", required=True),
            AbiAttrTemplate("BT", "int", required=True),
            AbiAttrTemplate("BD", "int", required=True),
            AbiAttrTemplate("ACTIVATION", "str", required=True),
            AbiAttrTemplate("IS_RMS_NORM", "bool", required=True),
            AbiAttrTemplate("STORE_RESIDUAL_OUT", "bool", required=True),
            AbiAttrTemplate("HAS_RESIDUAL", "bool", required=True),
            AbiAttrTemplate("HAS_WEIGHT", "bool", required=True),
            AbiAttrTemplate("HAS_BIAS", "bool", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/kda/kda.py#L200."
            " The BF16 trace projects x, g, w and y. The other buffers are specialization-dependent."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_ssm_states_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("state_ptr", "state"),
            _in("indices_ptr", "indices"),
            _in("has_initial_state_ptr", "mask"),
        ),
        outputs=(_out("output_ptr", "state"),),
        attrs=(
            AbiAttrTemplate("stride_state_batch", "int", required=True),
            AbiAttrTemplate("stride_indices", "int", required=True),
            AbiAttrTemplate("stride_has_initial_state", "int", required=True),
            AbiAttrTemplate("row_size", "int", required=True),
            AbiAttrTemplate("BLOCK_SIZE", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/mamba/state_index.py#L15."),
    ),
    AbiSignatureTemplate(
        abi_id="_scatter_ssm_states_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("indices_ptr", "indices"),
            _in("source_ptr", "state"),
        ),
        outputs=(_out("state_ptr", "state"),),
        attrs=(
            AbiAttrTemplate("stride_state_batch", "int", required=True),
            AbiAttrTemplate("stride_indices", "int", required=True),
            AbiAttrTemplate("stride_source_batch", "int", required=True),
            AbiAttrTemplate("row_size", "int", required=True),
            AbiAttrTemplate("BLOCK_SIZE", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/mamba/state_index.py#L47."),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_indexer_indices_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("selected_ptr", "indices"),
            _in("positions_ptr", "positions"),
        ),
        outputs=(
            _out("output_ptr", "indices"),
            _out("lengths_ptr", "seq_lens", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("num_rows", "int", required=True),
            AbiAttrTemplate("TOPK", "int", required=True),
            AbiAttrTemplate("COMPRESS_RATIO", "int", required=True),
            AbiAttrTemplate("blocks_per_core", "int", required=True),
            AbiAttrTemplate("BLOCK_ROWS", "int", required=True),
            AbiAttrTemplate("BLOCK_COLS", "int", required=True),
            AbiAttrTemplate("SENTINEL", "int", required=True),
            AbiAttrTemplate("SORT_KEY_SHIFT", "int", required=True),
            AbiAttrTemplate("NEGATIVE_KEY_BASE", "int", required=True),
            AbiAttrTemplate("WRITE_LENGTHS", "bool", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/prepare_indexer_indices.py#L24."
            " The trace records the lengths buffer as an input. The kernel stores to that"
            " buffer only when WRITE_LENGTHS is enabled."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_quantize_indexer_query_kernel",
        family="quant",
        ecosystem="triton",
        inputs=(_in("query_ptr", "query"),),
        outputs=(
            _out("quantized_ptr", "query"),
            _out("scale_ptr", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("num_rows", "int", required=True),
            AbiAttrTemplate("blocks_per_core", "int", required=True),
            AbiAttrTemplate("BLOCK_ROWS", "int", required=True),
            AbiAttrTemplate("HEAD_DIM", "int", required=True),
            AbiAttrTemplate("QUANT_MAX", "float", required=True),
            AbiAttrTemplate("MIN_SCALE", "float", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "QUANT_MAX",
                127.0,
                "float",
                f"{_VLLM}:vllm_ascend/ops/triton/quantize_indexer_query.py#L97",
            ),
            CallsiteFixedAttr(
                "vllm-ascend",
                "MIN_SCALE",
                2.0**-24,
                "float",
                f"{_VLLM}:vllm_ascend/ops/triton/quantize_indexer_query.py#L98",
            ),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/quantize_indexer_query.py#L21."),
    ),
    AbiSignatureTemplate(
        abi_id="postprocess_mamba_fused_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("num_accepted_tokens_ptr", "seq_lens"),
            _in("mamba_state_idx_ptr", "indices"),
            _in("num_scheduled_tokens_ptr", "seq_lens", optional=True),
            _in("num_computed_tokens_ptr", "seq_lens"),
            _in("num_draft_tokens_ptr", "seq_lens", optional=True),
            _in("block_table_ptrs_ptr", "block_table"),
            _in("state_base_addrs_ptr", "addresses"),
            _in("state_block_strides_ptr", "metadata"),
            _in("state_elem_sizes_ptr", "metadata"),
            _in("state_inner_sizes_ptr", "metadata"),
            _in("state_conv_widths_ptr", "metadata"),
            _in("state_group_indices_ptr", "indices"),
            _in("state_dim_row_count_ptr", "metadata", optional=True),
            _in("state_dim_row_stride_ptr", "metadata", optional=True),
            _in("idx_mapping_ptr", "indices", optional=True),
        ),
        outputs=(
            _out("num_accepted_tokens_ptr", "seq_lens", optional=True),
            _out("num_accepted_tokens_out_ptr", "seq_lens", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("block_table_stride_req", "int", required=True),
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("block_size", "int", required=True),
            AbiAttrTemplate("COPY_BLOCK_SIZE", "int", required=True),
            AbiAttrTemplate("CONV_STATE_DIM_FIRST", "bool", required=True),
            AbiAttrTemplate("HAS_IDX_MAPPING", "bool"),
            AbiAttrTemplate("PRECOMPUTED_NEW_COMPUTED", "bool"),
            AbiAttrTemplate("SKIP_TEMPORAL_STATE_COPY", "bool"),
            AbiAttrTemplate("TEMPORAL_TILES", "int"),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/mamba/postprocess.py#L55."
            " State payload writes use indirect addresses. The trace lists five direct inputs and omits writes."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="preprocess_mamba_align_fused_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "indices"),
            _in("state_idx_ptr", "indices"),
            _in("num_computed_tokens_ptr", "seq_lens"),
            _in("query_start_loc_ptr", "seq_lens"),
            _in("num_accepted_tokens_ptr", "seq_lens"),
        ),
        outputs=(
            _out("state_idx_ptr", "indices"),
            _out("num_accepted_tokens_ptr", "seq_lens"),
            _out("src_col_ptr", "indices"),
            _out("src_off_ptr", "indices"),
        ),
        attrs=(
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("BLOCK_SIZE", "int", required=True),
            AbiAttrTemplate("MAMBA_BLOCK_SIZE", "int", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "BLOCK_SIZE",
                256,
                "int",
                f"{_VLLM}:vllm_ascend/worker/v2/model_states/mamba_hybrid.py#L57",
                "Used by the launch at line 325.",
            ),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/worker/v2/model_states/mamba_hybrid.py#L316."
            " The pinned Ascend launch calls the imported vLLM kernel. State indices and accepted-token counts are updated in place. The trace lists four inputs and one output. The two copy coordinates feed precopy."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="precopy_mamba_align_fused_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("mamba_state_idx_ptr", "indices"),
            _in("src_col_ptr", "indices"),
            _in("token_bias_ptr", "indices"),
            _in("block_table_ptrs_ptr", "block_table"),
            _in("state_base_addrs_ptr", "addresses"),
            _in("state_block_strides_ptr", "metadata"),
            _in("state_elem_sizes_ptr", "metadata"),
            _in("state_inner_sizes_ptr", "metadata"),
            _in("state_conv_widths_ptr", "metadata"),
            _in("state_group_indices_ptr", "indices"),
            _in("state_dim_row_count_ptr", "metadata", optional=True),
            _in("state_dim_row_stride_ptr", "metadata", optional=True),
            _in("idx_mapping_ptr", "indices", optional=True),
        ),
        outputs=(),
        attrs=(
            AbiAttrTemplate("block_table_stride_req", "int", required=True),
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("COPY_BLOCK_SIZE", "int", required=True),
            AbiAttrTemplate("CONV_STATE_DIM_FIRST", "bool", required=True),
            AbiAttrTemplate("HAS_IDX_MAPPING", "bool", required=True),
            AbiAttrTemplate("TEMPORAL_TILES", "int"),
            AbiAttrTemplate("ZERO_TEMPORAL_TOKEN_BIAS", "bool"),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/mamba/precopy.py#L114."
            " State payload writes use indirect addresses. There is no direct output pointer."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_copy_conv_state_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("cache", "state", optional=True),
            _in("packed", "state", optional=True),
            _in("cache_indices", "indices"),
            _in("starts", "seq_lens"),
        ),
        outputs=(
            _out("cache", "state", optional=True),
            _out("packed", "state", optional=True),
            _out("packed_indices", "indices", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("cache_stride", "int", required=True),
            AbiAttrTemplate("index_stride", "int", required=True),
            AbiAttrTemplate("num_slots", "int", required=True),
            AbiAttrTemplate("REQUESTS", "int", required=True),
            AbiAttrTemplate("STATE_LEN", "int", required=True),
            AbiAttrTemplate("DIM", "int", required=True),
            AbiAttrTemplate("STATE_STRIDE", "int", required=True),
            AbiAttrTemplate("DIM_STRIDE", "int", required=True),
            AbiAttrTemplate("WRITE_BACK", "bool", required=True),
            AbiAttrTemplate("BLOCK", "int", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/kda/conv_state.py#L13."
            " The trace is the cache-to-packed specialization. WRITE_BACK reverses the copy direction and omits packed_indices."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_pack_indices_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("indices", "indices"),
            _in("positions", "positions"),
            _in("cumulative", "seq_lens"),
        ),
        outputs=(_out("output", "indices"),),
        attrs=(
            AbiAttrTemplate("INPUT_STRIDE", "int", required=True),
            AbiAttrTemplate("OUTPUT_STRIDE", "int", required=True),
            AbiAttrTemplate("TOPK", "int", required=True),
            AbiAttrTemplate("POOL_SIZE", "int", required=True),
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("OUTPUT_COLS", "int", required=True),
            AbiAttrTemplate("BLOCK", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_cann_keypool.py#L126."),
    ),
    AbiSignatureTemplate(
        abi_id="_glm5_next_kpool_tail_compress_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("tail_cache_ptr", "kv_cache"),
            _in("k_ptr", "key"),
            _in("gate_score_ptr", "gate"),
            _in("ape_ptr", "position_embedding"),
            _in("positions_ptr", "positions"),
            _in("cum_query_lens_ptr", "seq_lens"),
            _in("seq_lens_ptr", "seq_lens"),
            _in("tail_block_table_ptr", "block_table"),
            _in("indexer_slot_mapping_ptr", "slot_mapping"),
        ),
        outputs=(_out("indexer_cache_ptr", "kv_cache"),),
        attrs=(
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("num_tokens", "int", required=True),
            AbiAttrTemplate("k_stride_t", "int", required=True),
            AbiAttrTemplate("gate_score_stride_t", "int", required=True),
            AbiAttrTemplate("ape_stride_p", "int", required=True),
            AbiAttrTemplate("tail_cache_stride_block", "int", required=True),
            AbiAttrTemplate("tail_cache_stride_plane", "int", required=True),
            AbiAttrTemplate("tail_cache_stride_offset", "int", required=True),
            AbiAttrTemplate("tail_cache_stride_d", "int", required=True),
            AbiAttrTemplate("indexer_cache_stride_block", "int", required=True),
            AbiAttrTemplate("indexer_cache_stride_offset", "int", required=True),
            AbiAttrTemplate("indexer_cache_stride_d", "int", required=True),
            AbiAttrTemplate("tail_block_table_stride_req", "int", required=True),
            AbiAttrTemplate("indexer_num_slots", "int", required=True),
            AbiAttrTemplate("tail_num_blocks", "int", required=True),
            AbiAttrTemplate("tail_block_size", "int", required=True),
            AbiAttrTemplate("indexer_block_size", "int", required=True),
            AbiAttrTemplate("QUERY_END_SENTINEL", "int", required=True),
            AbiAttrTemplate("REQ_POW2", "int", required=True),
            AbiAttrTemplate("HEAD_DIM", "int", required=True),
            AbiAttrTemplate("POOL_SIZE", "int", required=True),
            AbiAttrTemplate("BLOCK_P", "int", required=True),
            AbiAttrTemplate("BLOCK_D", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_kpool_tail_compress.py#L36."),
    ),
    AbiSignatureTemplate(
        abi_id="_store_kpool_tail_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("k", "key"),
            _in("gate", "gate"),
            _in("query_ends", "seq_lens"),
            _in("tail_slots", "slot_mapping"),
            _in("positions", "positions"),
        ),
        outputs=(_out("tail", "kv_cache"),),
        attrs=(
            AbiAttrTemplate("num_tokens", "int", required=True),
            AbiAttrTemplate("tail_stride_b", "int", required=True),
            AbiAttrTemplate("tail_stride_plane", "int", required=True),
            AbiAttrTemplate("tail_stride_t", "int", required=True),
            AbiAttrTemplate("tail_stride_d", "int", required=True),
            AbiAttrTemplate("k_stride_t", "int", required=True),
            AbiAttrTemplate("gate_stride_t", "int", required=True),
            AbiAttrTemplate("NUM_BLOCKS", "int", required=True),
            AbiAttrTemplate("BLOCK_SIZE", "int", required=True),
            AbiAttrTemplate("HEAD_DIM", "int", required=True),
            AbiAttrTemplate("BLOCK_D", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_kpool_tail_compress.py#L173."),
    ),
    AbiSignatureTemplate(
        abi_id="_glm5_next_lightning_indexer_score_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("qbar", "query"),
            _in("cache", "kv_cache"),
            _in("query_ends", "seq_lens"),
            _in("pool_lens", "seq_lens"),
            _in("block_table", "block_table", optional=True),
            _in("positions", "positions"),
        ),
        outputs=(_out("output", "scores"),),
        attrs=(
            AbiAttrTemplate("token_offset", "int", required=True),
            AbiAttrTemplate("rows", "int", required=True),
            AbiAttrTemplate("max_pool_seq_len", "int", required=True),
            AbiAttrTemplate("num_reqs", "int", required=True),
            AbiAttrTemplate("num_cache_blocks", "int", required=True),
            AbiAttrTemplate("cache_stride_b", "int", required=True),
            AbiAttrTemplate("cache_stride_t", "int", required=True),
            AbiAttrTemplate("cache_stride_d", "int", required=True),
            AbiAttrTemplate("table_stride_r", "int", required=True),
            AbiAttrTemplate("table_stride_p", "int", required=True),
            AbiAttrTemplate("CACHE_BLOCK", "int", required=True),
            AbiAttrTemplate("QUERY_END_SENTINEL", "int", required=True),
            AbiAttrTemplate("REQ_POW2", "int", required=True),
            AbiAttrTemplate("HEAD_DIM", "int", required=True),
            AbiAttrTemplate("POOL", "int", required=True),
            AbiAttrTemplate("BLOCK_POOL", "int", required=True),
            AbiAttrTemplate("LOWEST", "float", required=True),
            AbiAttrTemplate("INDEX32", "bool", required=True),
            AbiAttrTemplate("OUTER_POOL", "bool", required=True),
            AbiAttrTemplate("PACKED_CACHE", "bool", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_lightning_indexer.py#L61."
            " The packed-cache specialization does not read block_table."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_expand_pool_indices",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("pool_ids", "indices", optional=True),
            _in("topk_scores", "scores", optional=True),
            _in("positions", "positions"),
            _in("query_ends", "seq_lens"),
        ),
        outputs=(_out("output", "indices"),),
        attrs=(
            AbiAttrTemplate("rows", "int", required=True),
            AbiAttrTemplate("token_offset", "int", required=True),
            AbiAttrTemplate("last_query", "int", required=True),
            AbiAttrTemplate("selected", "int", required=True),
            AbiAttrTemplate("HAS_POOLS", "bool", required=True),
            AbiAttrTemplate("TOPK", "int", required=True),
            AbiAttrTemplate("POOL", "int", required=True),
            AbiAttrTemplate("OUTPUT_WIDTH", "int", required=True),
            AbiAttrTemplate("OUTPUT_STRIDE", "int", required=True),
            AbiAttrTemplate("PACK_TAIL", "bool", required=True),
            AbiAttrTemplate("LOWEST", "float", required=True),
            AbiAttrTemplate("BLOCK", "int", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_lightning_indexer.py#L146."
            " pool_ids and topk_scores are read only when HAS_POOLS is enabled."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_quantize_mxfp4_indexer_kernel",
        family="quant",
        ecosystem="triton",
        inputs=(_in("input_ptr"),),
        outputs=(
            _out("data_ptr"),
            _out("scale_ptr", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("BLOCK_WIDTH", "int", required=True),
            AbiAttrTemplate("GROUP_SIZE", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/quantize_mxfp4_indexer.py#L53."),
    ),
    AbiSignatureTemplate(
        abi_id="_write_mxfp4_indexer_cache_kernel",
        family="quant",
        ecosystem="triton",
        inputs=(
            _in("input_ptr"),
            _in("slots_ptr", "slot_mapping"),
        ),
        outputs=(
            _out("data_cache_ptr", "kv_cache"),
            _out("scale_cache_ptr", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("DATA_PAGE_STRIDE", "int", required=True),
            AbiAttrTemplate("DATA_ROW_STRIDE", "int", required=True),
            AbiAttrTemplate("SCALE_PAGE_STRIDE", "int", required=True),
            AbiAttrTemplate("SCALE_ROW_STRIDE", "int", required=True),
            AbiAttrTemplate("BLOCK_WIDTH", "int", required=True),
            AbiAttrTemplate("GROUP_SIZE", "int", required=True),
            AbiAttrTemplate("GROUP_COUNT", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/quantize_mxfp4_indexer.py#L109."),
    ),
    AbiSignatureTemplate(
        abi_id="_kda_state_copy_kernel",
        family="recurrent",
        ecosystem="triton",
        inputs=(
            _in("cache_ptr", "state", optional=True),
            _in("packed_ptr", "state", optional=True),
            _in("indices_ptr", "indices"),
            _in("flags_ptr", "mask", optional=True),
        ),
        outputs=(
            _out("cache_ptr", "state", optional=True),
            _out("packed_ptr", "state", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("cache_rows", "int", required=True),
            AbiAttrTemplate("cache_stride_elements", "int", required=True),
            AbiAttrTemplate("payload_elements", "int", required=True),
            AbiAttrTemplate("index_stride", "int", required=True),
            AbiAttrTemplate("flag_stride", "int", required=True),
            AbiAttrTemplate("TO_CACHE", "bool", required=True),
            AbiAttrTemplate("HAS_FLAGS", "bool", required=True),
            AbiAttrTemplate("BLOCK_SIZE", "int", required=True),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/kda_state_copy_kernel.py#L68."
            " The trace is the cache-to-packed specialization with flags. TO_CACHE reverses the copy direction."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_fold_indexer_rows",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("slots_ptr", "slot_mapping"),
            _in("key_ptr", "kv_cache"),
            _in("scale_ptr", "scale"),
        ),
        outputs=(_out("folded_ptr", "kv_cache"),),
        attrs=(
            AbiAttrTemplate("key_page_stride", "int", required=True),
            AbiAttrTemplate("key_row_stride", "int", required=True),
            AbiAttrTemplate("scale_page_stride", "int", required=True),
            AbiAttrTemplate("scale_row_stride", "int", required=True),
            AbiAttrTemplate("folded_page_stride", "int", required=True),
            AbiAttrTemplate("folded_row_stride", "int", required=True),
            AbiAttrTemplate("FOLDED_GROUP_ROWS", "int", required=True),
            AbiAttrTemplate("INDEX_KEY_BYTES", "int", required=True),
            AbiAttrTemplate("INDEX_SCALE_BYTES", "int", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend", "FOLDED_GROUP_ROWS", 8, "int",
                "vllm-ascend:vllm_ascend/ops/triton/fold_indexer_cache.py#L8",
            ),
            CallsiteFixedAttr(
                "vllm-ascend", "INDEX_KEY_BYTES", 64, "int",
                "vllm-ascend:vllm_ascend/ops/triton/fold_indexer_cache.py#L9",
            ),
            CallsiteFixedAttr(
                "vllm-ascend", "INDEX_SCALE_BYTES", 4, "int",
                "vllm-ascend:vllm_ascend/ops/triton/fold_indexer_cache.py#L10",
            ),
        ),
        notes=(
            f"{_VLLM}:vllm_ascend/ops/triton/fold_indexer_cache.py#L15."
            " The wrapper at #L57 reads the key and scale planes separately and writes a grouped byte record."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_pool_cache",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("cache", "kv_cache"),
            _in("table", "block_table"),
            _in("lengths", "seq_lens"),
        ),
        outputs=(_out("packed", "kv_cache"),),
        attrs=(
            AbiAttrTemplate("requests", "int", required=True),
            AbiAttrTemplate("pools_count", "int", required=True),
            AbiAttrTemplate("blocks_count", "int", required=True),
            AbiAttrTemplate("CACHE_BLOCK", "int", required=True),
            AbiAttrTemplate("CACHE_SB", "int", required=True),
            AbiAttrTemplate("CACHE_ST", "int", required=True),
            AbiAttrTemplate("CACHE_SD", "int", required=True),
            AbiAttrTemplate("TABLE_SR", "int", required=True),
            AbiAttrTemplate("TABLE_SP", "int", required=True),
            AbiAttrTemplate("HEAD_DIM", "int", required=True),
            AbiAttrTemplate("BLOCK", "int", required=True),
        ),
        notes=(f"{_VLLM}:vllm_ascend/ops/triton/glm5_next_lightning_indexer.py#L26."),
    ),
    AbiSignatureTemplate(
        abi_id="CompressorMetadata",
        family="attention",
        ecosystem="vllm_ascend_csrc",
        inputs=(
            _in("ropeCos", "rope_cos"),
            _in("ropeSin", "rope_sin"),
            _in("cuSeqlens", "seq_lens"),
            _in("startPos", "positions"),
            _in("kvBlockTable", "block_table"),
        ),
        outputs=(
            _out("compressCos", "rope_cos"),
            _out("compressSin", "rope_sin"),
            _out("slotMapping", "slot_mapping"),
        ),
        attrs=(
            AbiAttrTemplate("kvBlockSize", "int", required=True),
            AbiAttrTemplate("slotMappingFormat", "int", required=True),
            AbiAttrTemplate("cmpRatio", "int", required=True),
            AbiAttrTemplate("actualNumReqs", "int", required=True),
        ),
        notes=(
            f"{_VLLM}:csrc/attention/compressor_metadata/op_host/compressor_metadata_def.cpp#L8."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="SwigluGroupQuant",
        family="quant",
        ecosystem="vllm_ascend_csrc",
        inputs=(
            _in("x"),
            _in("topk_weight", "weight", optional=True),
            _in("group_index", "group_list", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("scale", "scale"),
            _out("y_origin", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("dst_type", "int"),
            AbiAttrTemplate("quant_mode", "int"),
            AbiAttrTemplate("group_size", "int"),
            AbiAttrTemplate("round_scale", "bool"),
            AbiAttrTemplate("ue8m0_scale", "bool"),
            AbiAttrTemplate("output_origin", "bool"),
            AbiAttrTemplate("group_list_type", "int"),
            AbiAttrTemplate("clamp_value", "float"),
        ),
        notes=(
            f"{_VLLM}:csrc/moe/swiglu_group_quant/op_host/swiglu_group_quant_def.cpp#L18."
            " The trace has a NULL topk_weight and an INT64 group_index. y_origin is controlled by output_origin."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="InterleaveRope",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _in("x"),
            _in("cos", "rope_cos"),
            _in("sin", "rope_sin"),
        ),
        outputs=(_out("y"),),
        notes=(f"{_TRANSFORMER}:posembedding/interleave_rope/op_host/interleave_rope_def.cpp#L19."),
    ),
    AbiSignatureTemplate(
        abi_id="KvRmsNormRopeCache",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _in("kv"),
            _in("gamma", "weight"),
            _in("cos", "rope_cos"),
            _in("sin", "rope_sin"),
            _in("index", "indices"),
            _in("k_cache", "kv_cache"),
            _in("ckv_cache", "kv_cache"),
            _in("k_rope_scale", "scale", optional=True),
            _in("c_kv_scale", "scale", optional=True),
            _in("k_rope_offset", "zero_point", optional=True),
            _in("c_kv_offset", "zero_point", optional=True),
            _in("v", "value", optional=True),
        ),
        outputs=(
            _out("k_cache", "kv_cache"),
            _out("ckv_cache", "kv_cache"),
            _out("k_rope", "key", optional=True),
            _out("c_kv", "kv_cache", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("epsilon", "float"),
            AbiAttrTemplate("cache_mode", "str"),
            AbiAttrTemplate("is_output_kv", "bool"),
        ),
        notes=(
            f"{_TRANSFORMER}:posembedding/kv_rms_norm_rope_cache/op_host/kv_rms_norm_rope_cache_def.cpp#L63."
            " The trace uses BF16 caches and five NULL quantization/value slots. is_output_kv controls the final two outputs."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MlaPreprocess",
        family="attention",
        ecosystem="vllm_ascend_csrc",
        inputs=(
            _in("hiddenState"),
            _in("quantScale1", "scale", optional=True),
            _in("quantOffset1", "zero_point", optional=True),
            _in("wdqkv", "weight"),
            _in("bias1", "bias", optional=True),
            _in("gamma2", "weight"),
            _in("beta2", "bias", optional=True),
            _in("quantScale2", "scale", optional=True),
            _in("quantOffset2", "zero_point", optional=True),
            _in("gamma3", "weight"),
            _in("sin1", "rope_sin", optional=True),
            _in("cos1", "rope_cos", optional=True),
            _in("sin2", "rope_sin", optional=True),
            _in("cos2", "rope_cos", optional=True),
            _in("keycache", "kv_cache"),
            _in("slotMapping", "slot_mapping"),
            _in("wuq", "weight"),
            _in("bias2", "bias", optional=True),
            _in("wuk", "weight"),
            _in("descale1", "scale", optional=True),
            _in("descale2", "scale", optional=True),
            _in("ctkvScale", "scale", optional=True),
            _in("qnopeScale", "scale", optional=True),
        ),
        outputs=(
            _out("q", "query"),
            _out("keycacheOut", "kv_cache"),
            _out("q2", "query"),
            _out("keycacheOut2", "kv_cache"),
            _out("innerOut", "workspace", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("cacheMode", "int"),
            AbiAttrTemplate("quantMode", "int"),
            AbiAttrTemplate("enableInnerOut", "bool"),
            AbiAttrTemplate("enableRope", "bool"),
            AbiAttrTemplate("kvCacheStride0", "int", required=True),
            AbiAttrTemplate("kvCacheRopeStride0", "int", required=True),
        ),
        notes=(
            f"{_VLLM}:csrc/mla_preprocess/op_host/mla_preprocess_def.cpp#L20."
            " The trace text truncates the inputs after the FRACTAL_NZ weight and rope/cache descriptors. The five outputs match the vLLM definition."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="KvCompressEpilogV2",
        family="attention",
        ecosystem="vllm_ascend_csrc",
        aliases=("torch.ops._C_ascend.kv_compress_epilog_v2",),
        inputs=(
            _in("cache", "kv_cache"),
            _in("x"),
            _in("slot_mapping", "slot_mapping"),
        ),
        outputs=(_out("cache", "kv_cache"),),
        attrs=(
            AbiAttrTemplate("quant_group_size", "int"),
            AbiAttrTemplate("quant_mode", "int"),
            AbiAttrTemplate("round_scale", "bool"),
            AbiAttrTemplate("x_scale", "float"),
            AbiAttrTemplate("block_stride", "int"),
        ),
        notes=(
            f"{_VLLM}:csrc/attention/kv_compress_epilog_v2/op_host/kv_compress_epilog_v2_def.cpp#L14."
            f" The in-place torch schema is registered at {_VLLM}:csrc/torch_binding.cpp#L3554."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="PoolKeyIndexer",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("aclnnPoolKeyIndexer",),
        inputs=(
            _in("query", "query"),
            _in("pool_key", "key"),
            _in("weights", "weight"),
            _in("pool_tail_k", "seq_lens"),
            _in("actual_seq_q", "seq_lens", optional=True),
            _in("actual_seq_k", "seq_lens", optional=True),
            _in("block_table", "block_table", optional=True),
            _in("q_descale", "scale", optional=True),
            _in("k_descale", "scale", optional=True),
        ),
        outputs=(
            _out("sparse_indices", "indices"),
            _out("sparse_values", "scores", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("topk", "int"),
            AbiAttrTemplate("pool_size", "int"),
            AbiAttrTemplate("layout_q", "str"),
            AbiAttrTemplate("layout_k", "str"),
            AbiAttrTemplate("mask_mode", "int"),
            AbiAttrTemplate("quant_mode", "int"),
            AbiAttrTemplate("return_value", "bool"),
            AbiAttrTemplate("key_stride0", "int"),
            AbiAttrTemplate("k_descale_stride0", "int"),
            AbiAttrTemplate("sparse_indices_mode", "int"),
        ),
        notes=(
            f"{_TRANSFORMER}:attention/pool_key_indexer/op_host/pool_key_indexer_def.cpp#L15."
            " The native INT64 array arguments appear as tensors in the profiler projection. The sample has NULL descales."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="QuantSparseLightningIndexer",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _in("q", "query"),
            _in("k", "key"),
            _in("w", "weight"),
            _in("q_descale", "scale"),
            _in("k_descale", "scale"),
            _in("cu_seqlens_q", "seq_lens", optional=True),
            _in("cu_seqlens_k", "seq_lens", optional=True),
            _in("seqused_q", "seq_lens", optional=True),
            _in("seqused_k", "seq_lens", optional=True),
            _in("cmp_residual_k", "key", optional=True),
            _in("block_table", "block_table", optional=True),
            _in("output_idx_offset", "indices", optional=True),
            _in("metadata", "metadata", optional=True),
            _in("candidate_block_indices", "indices"),
            _in("candidate_block_length", "seq_lens", optional=True),
        ),
        outputs=(
            _out("sparse_indices", "indices"),
            _out("sparse_values", "scores", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("topk", "int", required=True),
            AbiAttrTemplate("quant_mode", "int", required=True),
            AbiAttrTemplate("max_seqlen_q", "int"),
            AbiAttrTemplate("layout_q", "str"),
            AbiAttrTemplate("layout_k", "str"),
            AbiAttrTemplate("mask_mode", "int"),
            AbiAttrTemplate("cmp_ratio", "int"),
            AbiAttrTemplate("return_value", "int"),
            AbiAttrTemplate("candidate_block_size", "int"),
        ),
        notes=(
            f"{_TRANSFORMER}:attention/quant_sparse_lightning_indexer/op_host/quant_sparse_lightning_indexer_def.cpp#L19."
            " The trace does not expose tensor metadata. Slots follow the main ops-transformer definition."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="RmsNormDynamicMxQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("aclnnRmsNormDynamicMxQuant",),
        inputs=(
            _in("x"),
            _in("gamma", "weight"),
            _in("beta", "bias", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("mxscale", "scale"),
            _out("rstd", "workspace", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("epsilon", "float"),
            AbiAttrTemplate("scale_alg", "int"),
            AbiAttrTemplate("round_mode", "str"),
            AbiAttrTemplate("dst_type", "int"),
            AbiAttrTemplate("output_rstd", "bool"),
        ),
        notes=(
            f"{_NN}:norm/rms_norm_dynamic_mx_quant/op_host/rms_norm_dynamic_mx_quant_def.cpp#L50."
            " The sample omits beta and has an empty rstd descriptor. The FP8 scale output uses NCL."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="DynamicBlockQuant",
        family="quant",
        ecosystem="cann_aclnn",
        inputs=(_in("x"),),
        outputs=(
            _out("y"),
            _out("scale", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("min_scale", "float"),
            AbiAttrTemplate("round_mode", "str"),
            AbiAttrTemplate("dst_type", "int"),
            AbiAttrTemplate("row_block_size", "int"),
            AbiAttrTemplate("col_block_size", "int"),
            AbiAttrTemplate("dst_type_max", "float"),
        ),
        notes=(f"{_NN}:quant/dynamic_block_quant/op_host/dynamic_block_quant_def.cpp#L42."),
    ),
    AbiSignatureTemplate(
        abi_id="SituMxQuant",
        family="quant",
        ecosystem="vllm_ascend_csrc",
        inputs=(_in("x"),),
        outputs=(
            _out("y"),
            _out("mxscale", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("beta", "float"),
            AbiAttrTemplate("linear_beta", "float"),
            AbiAttrTemplate("activate_left", "bool"),
            AbiAttrTemplate("axis", "int"),
            AbiAttrTemplate("dst_type", "int"),
        ),
        notes=(f"{_VLLM}:csrc/moe/situ_mx_quant/op_host/situ_mx_quant_def.cpp#L20."),
    ),
    AbiSignatureTemplate(
        abi_id="GroupedMatmulSituQuant",
        family="matrix",
        ecosystem="vllm_ascend_csrc",
        aliases=("_C_ascend.grouped_matmul_situ_quant_weight_nz", "GroupedMatmulSituQuantMsd"),
        inputs=(
            _in("x"),
            _in("x_scale", "scale"),
            _in("weight", "weight", is_list=True),
            _in("weight_scale", "scale", is_list=True),
            _in("group_list", "group_list"),
        ),
        outputs=(
            _out("y"),
            _out("y_scale", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("group_list_type", "int"),
            AbiAttrTemplate("beta", "float"),
            AbiAttrTemplate("linear_beta", "float"),
        ),
        notes=(
            f"{_VLLM}:csrc/moe/grouped_matmul_situ_quant/op_host/grouped_matmul_situ_quant_def.cpp#L5."
            " The sample has one FP4 FRACTAL_NZ_C0_16 weight tensor and one weight-scale tensor in the dynamic lists."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="GatherPaKvCache",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("aclnnGatherPaKvCache",),
        inputs=(
            _in("key_cache", "kv_cache"),
            _in("value_cache", "kv_cache"),
            _in("block_tables", "block_table"),
            _in("seq_lens", "seq_lens"),
            _in("key", "key"),
            _in("value", "value"),
            _in("seq_offset", "seq_lens", optional=True),
        ),
        outputs=(
            _out("key", "key"),
            _out("value", "value"),
        ),
        attrs=(
            AbiAttrTemplate("cache_mode", "str"),
            AbiAttrTemplate("is_seq_lens_cumsum", "bool"),
        ),
        notes=(
            f"{_TRANSFORMER}:attention/gather_pa_kv_cache/op_host/gather_pa_kv_cache_def.cpp#L146."
            " The profiler includes the caller-allocated key and value buffers in both directions."
        ),
    ),
)

__all__ = ["TEMPLATES"]
