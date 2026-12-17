# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Extended CANN and Triton operator identities and observed tensor signatures."""

from dataclasses import replace
from re import IGNORECASE, compile

from ..abi_signature_types import (
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureTemplate,
    _attr,
    _in,
    _out,
)
from .cann_empirical_ops import TEMPLATES as EMPIRICAL
from .cann_gemm_moe import TEMPLATES as GEMM
from .fla_npu_torch_npu import TEMPLATES as FRONTIER

SUPER_KERNEL_PATTERN = compile(r"sk_[0-9]+(?:_[A-Za-z0-9_]+)?", flags=IGNORECASE)

# Existing source-verified entries whose identity is part of the milestone.
_REUSED_IDS = {"split_qkv_rmsnorm_rope_simt_kernel", "DynamicMxQuant", "HcPre", "HcPost"}
REUSED_TEMPLATES = tuple(t for t in (*EMPIRICAL, *FRONTIER) if t.abi_id in _REUSED_IDS)
_GROUPED_V4 = next(t for t in GEMM if t.abi_id == "aclnnGroupedMatmulV4")


def _triton(
    name: str, family: str, inputs: tuple[str, ...], outputs: tuple[str, ...], source: str,
    *, attrs: tuple[AbiAttrTemplate, ...] = (),
) -> AbiSignatureTemplate:
    return AbiSignatureTemplate(
        name, family, "triton",
        inputs=tuple(_in(name) for name in inputs),
        outputs=tuple(_out(name) for name in outputs),
        attrs=attrs, notes=source,
    )


TEMPLATES = (
    *REUSED_TEMPLATES,
    *(
        _triton(
            name, "recoverssm",
            ("state", "correction_cache", "kg_cache", "state_indices", "commit_lens", "final_state_indices"),
            ("state_out",), "vllm_ascend/ops/triton/kda/recoverssm.py",
        )
        for name in ("_commit_kda_state_kernel", "_commit_kda_state_grouped_kernel")
    ),
    _triton("_indexer_quant_cache_int8_kernel", "indexer_cache", ("x", "slots", "key_cache", "scale_cache"),
            ("key_cache", "scale_cache"), "vllm_ascend/ops/triton/indexer_quant_cache_int8.py"),
    _triton("fused_gdn_prepare_kernel", "linear_attention", ("mixed_qkvz", "mixed_ba"),
            ("mixed_qkv", "b", "a", "core_attn_out"), "vllm_ascend/ops/triton/fla/fused_gdn_prepare.py"),
    _triton("_scatter_k_scale_kernel", "state_update",
            ("source", "cache", "block_ids", "segment_ids", "fragment_ids"), ("cache",),
            "vllm_ascend/ops/triton/mxfp_k_scale.py"),
    AbiSignatureTemplate(
        "_fused_dcp_lse_combine_head_scatter_kernel", "dcp_exchange", "triton",
        inputs=(_in("recv"), _in("local_output", optional=True), _in("local_lse", optional=True)),
        outputs=(_out("output"),),
        arity_variants=(AbiArityVariant(1, 1, ("recv",), ("output",)),),
        notes="vllm_ascend/ops/triton/dcp/dcp_a2a.py",
    ),
    *(
        AbiSignatureTemplate(
            f"sk_{marker}_{soc}", "ai_cpu_metadata", "torch_npu",
            inputs=(_in("x"),), outputs=(_out("out"),), notes="vllm_ascend/utils.py",
        )
        for soc in ("dav_2201", "dav_3510")
        for marker in ("scope_kernel_begin", "placeholder_kernel", "scope_kernel_end")
    ),
    AbiSignatureTemplate(
        "aclnnNeTensor", "elementwise", "cann_aclnn",
        inputs=(_in("x1"), _in("x2")), outputs=(_out("out"),),
        notes="vllm_ascend/worker/v2/spec_decode/dspark/speculator.py",
    ),
    AbiSignatureTemplate(
        "aclnnCompressor", "attention", "cann_aclnn",
        inputs=(_in("kv"), _in("score")), outputs=(_out("out"),),
        notes="vllm_ascend/ops/triton/compressor/compressor_triton.py",
    ),
    AbiSignatureTemplate(
        "aclnnRmsNormDynamicQuant", "norm_quant", "cann_aclnn",
        inputs=(_in("x"), _in("gamma", "weight", optional=True)), outputs=(_out("y"), _out("scale", "scale")),
        arity_variants=(AbiArityVariant(1, 2, ("x",), ("y", "scale")),),
        notes="norm/add_rms_norm_dynamic_quant/op_host/op_api/aclnn_add_rms_norm_dynamic_quant_v2.cpp",
    ),
    AbiSignatureTemplate(
        "aclnnFlatQuantV2", "quant", "cann_aclnn", aliases=("FlatQuant", "FlatQuantV2", "FlatQuantAICore"),
        inputs=(_in("x"), _in("kronecker_p1", "weight", c_name="kroneckerP1"),
                _in("kronecker_p2", "weight", c_name="kroneckerP2")),
        outputs=(_out("out"), _out("quant_scale", "scale", c_name="quantScale")),
        attrs=(_attr("clip_ratio", "float", required=True), _attr("dst_type_max", "float", required=True)),
        notes="ops-nn:matmul/flat_quant/op_api/aclnn_flat_quant_v2.h#L50",
    ),
    _triton("_triton_rope", "rotary", ("query", "key", "cos_sin_cache"), ("query", "key"),
            "vllm-ascend:vllm_ascend/ops/triton/rope.py#L170"),
    AbiSignatureTemplate(
        "split_qkv_rmsnorm_rope_kernel", "norm", "triton",
        inputs=(_in("qkv"), _in("q_weight", "weight"), _in("q_bias", optional=True),
                _in("k_weight", "weight", optional=True), _in("k_bias", optional=True),
                _in("positions", "index", optional=True), _in("cos_sin_cache", optional=True)),
        outputs=(_out("query"), _out("key"), _out("value")),
        attrs=(_attr("epsilon", "float", required=True),),
        notes="vllm-ascend:vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope.py#L26",
    ),
    _triton("_map_to_physical_kernel", "moe_routing", ("topk_ids", "routing_table"), ("physical_ids",),
            "vllm-ascend:vllm_ascend/ops/triton/eplb.py#L32"),
    _triton("_record_expert_tokens_kernel", "moe_routing", ("expert_tokens", "expert_load"), ("expert_load",),
            "vllm-ascend:vllm_ascend/ops/triton/eplb.py#L149",
            attrs=(_attr("group_list_type", required=True),)),
    _triton(
        "_ngram_scan_kernel", "spec_decode",
        ("token_ids_ptr", "idx_mapping_ptr", "total_len_ptr", "num_sampled_ptr"), ("scratch_ptr",),
        "vllm:vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L21",
        attrs=tuple(_attr(name) for name in (
            "token_ids_stride", "scratch_stride", "L", "MIN_N", "MAX_N", "MAX_N_PO2", "BLOCK_L",
        )),
    ),
    _triton(
        "_ngram_finalize_kernel", "spec_decode",
        ("token_ids_ptr", "idx_mapping_ptr", "total_len_ptr", "num_sampled_ptr", "last_sampled_ptr", "scratch_ptr"),
        ("drafts_ptr",), "vllm:vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L91",
        attrs=tuple(_attr(name) for name in (
            "token_ids_stride", "scratch_stride", "L", "N_BLOCKS", "K", "K_PO2", "N_BLOCKS_PO2",
        )),
    ),
    AbiSignatureTemplate(
        "_selector_walk_kernel_ascend", "spec_decode", "triton",
        inputs=(
            _in("scores", c_name="scores_ptr"), _in("candidates", c_name="candidate_ptr", role="index"),
            _in("sample_pos", c_name="sample_pos_ptr", role="index"), _in("request_state", c_name="req_state_ptr", role="index"),
            _in("temperature", c_name="temperature_ptr"), _in("seeds", c_name="seeds_ptr", role="index"),
        ),
        outputs=(_out("tokens", c_name="tokens_ptr", role="index"), _out("realized_scores", c_name="realized_scores_ptr")),
        attrs=(
            _attr("num_steps"), _attr("top_k"), _attr("BLOCK_K"), _attr("SAMPLE_PROBABILISTIC", "bool"),
            _attr("USE_FP64", "bool"),
        ),
        notes="vllm-ascend:vllm_ascend/worker/v2/spec_decode/dflash2/speculator.py#L28",
    ),
    AbiSignatureTemplate(
        "aclnnNonzeroV2", "vector", "cann_aclnn", aliases=("Nonzero", "NonzeroV2", "NonzeroAiCore"),
        inputs=(_in("self"),), outputs=(_out("out", "index"),),
        notes="ops-nn:index/non_zero/op_api/aclnn_nonzero_v2.h#L25",
    ),
    AbiSignatureTemplate(
        "SuperKernel", "super_kernel", "cann_aclnn",
        aliases=("superkernel_mix_aic", "superkernel_aiv", "super_kernel_aiv"),
        notes="Compiler-generated region with capture-specific ports and effective DCCI settings. "
              "Executable signatures require a device probe for the concrete compiled symbol.",
    ),
    _triton("_post_update_num_computed_tokens_kernel", "spec_decode",
            ("num_computed_tokens", "request_indices", "num_scheduled_tokens"),
            ("num_computed_tokens",), "Decode computed-token accounting"),
    AbiSignatureTemplate(
        "aclnnSparseFlashAttentionVllm", "attention", "vllm_ascend_csrc",
        aliases=("SparseFlashAttentionVllm", "sparse_flash_attention_vllm"),
        inputs=(_in("query"), _in("key"), _in("value"), _in("sparse_indices", "index"),
                _in("block_table", "block_table", optional=True),
                _in("actual_seq_lengths_query", "seq_lens", optional=True),
                _in("actual_seq_lengths_kv", "seq_lens", optional=True),
                _in("query_rope", optional=True), _in("key_rope", optional=True)),
        outputs=(_out("attention_out"), _out("softmax_max", "workspace"), _out("softmax_sum", "workspace")),
        attrs=(_attr("scale_value", "float", required=True), _attr("sparse_block_size"),
               _attr("layout_query", "str"), _attr("layout_kv", "str"), _attr("sparse_mode")),
        notes="vllm-ascend:csrc/attention/sparse_flash_attention_vllm/op_host/sparse_flash_attention_vllm_def.cpp#L23",
    ),
    _triton("_write_output", "linear_attention", ("source", "query_ends"), ("destination",),
            "vllm-ascend:vllm_ascend/ops/triton/kda/output_writeback.py#L12"),
    _triton("_prepare_gdn_kernel", "linear_attention", ("block_table", "seq_lens", "query"),
            ("spec_states", "non_spec_states", "conv_indices", "sequence_masks", "spec_query",
             "non_spec_query", "spec_lengths", "non_spec_lengths", "accepted_out", "spec_tokens",
             "non_spec_tokens", "initial_state", "prefill_query", "conv_output"),
            "vllm-ascend:vllm_ascend/ops/triton/mamba/gdn_prepare.py#L9"),
    _triton("fused_qkvzba_split_reshape_cat_kernel", "linear_attention", ("packed_qkvzba",),
            ("mixed_qkv", "z", "b", "a"),
            "Packed QKV/linear projection; "
            "vllm-ascend:vllm_ascend/ops/triton/fla/fused_qkvzba_split_reshape.py#L21"),
    AbiSignatureTemplate(
        "ScatterPaCache", "attention", "cann_aclnn", aliases=("aclnnScatterPaCache",),
        inputs=(_in("x"), _in("cache", "kv_cache"), _in("slot_mapping", "index")),
        outputs=(_out("cache", "kv_cache"),),
        notes="FP8 paged KV cache scatter; ops-transformer:attention/scatter_pa_cache",
    ),
    AbiSignatureTemplate(
        "aclnnRopeWithSinCosCacheV2", "rotary", "cann_aclnn",
        aliases=("RopeWithSinCosCache", "RopeWithSinCosCacheV2", "RoepWithSinCosCacheAICore"),
        inputs=(_in("positions", "index"), _in("query", c_name="queryIn"),
                _in("key", c_name="keyIn"), _in("cos_sin_cache", c_name="cosSinCache")),
        outputs=(_out("query", c_name="queryOut"), _out("key", c_name="keyOut")),
        attrs=(_attr("mrope_section", "int_array"), _attr("head_size", required=True),
               _attr("is_neox_style", "bool", required=True), _attr("cache_mode", required=True)),
        notes="ops-transformer:posembedding/rope_with_sin_cos_cache/op_host/op_api/aclnn_rope_with_sin_cos_cache_v2.h#L47",
    ),
    _triton("_fused_merge_kernel", "attention", ("partial_out", "partial_lse"), ("out",),
            "vllm-ascend:vllm_ascend/ops/triton/dcp/sfa_dcp_merge.py#L24"),
    AbiSignatureTemplate(
        "aclnnSearchSorted", "vector", "cann_aclnn", aliases=("SearchSorted",),
        inputs=(_in("sorted_sequence", c_name="sortedSequence"), _in("self"), _in("sorter", "index", optional=True)),
        outputs=(_out("out", "index"),),
        attrs=(_attr("out_int32", "bool", required=True), _attr("right", "bool", required=True)),
        notes="ops-math:math/search_sorted/op_api/aclnn_searchsorted.h#L39",
    ),
    _triton("_dcp_local_seq_lens_kernel", "attention", ("seq_lens",), ("local_seq_lens",),
            "DCP local sequence-length kernel"),
    _triton("_penalties_kernel", "vector",
            ("logits", "expanded_idx_mapping", "token_ids", "expanded_local_pos", "repetition_penalty",
             "frequency_penalty", "presence_penalty", "prompt_bin_mask", "output_bin_counts"),
            ("logits",), "vllm-ascend:vllm_ascend/worker/v2/sample/penalties.py#L36"),
    AbiSignatureTemplate(
        "UniqueWithCountsAndSorting", "vector", "cann_aclnn",
        inputs=(_in("x"),), outputs=(_out("y"), _out("indices", "index"), _out("counts")),
        attrs=(_attr("sorted", "bool", required=True), _attr("return_inverse", "bool", required=True),
               _attr("return_counts", "bool", required=True), _attr("out_idx")),
        notes="ops-nn:index/unique_with_counts_and_sorting/op_host/unique_with_counts_and_sorting_def.cpp#L37",
    ),
    _triton("_pack_t1_peer", "attention", ("output_words", "lse", "sum"), ("send",),
            "vllm-ascend:vllm_ascend/ops/triton/dcp/sfa_dcp_exchange.py#L18",
            attrs=(_attr("from_stats", "bool", required=True),)),
    _triton("_bincount_kernel", "vector",
            ("expanded_idx_mapping", "all_token_ids", "prompt_len", "prefill_len"),
            ("prompt_flag", "output_bin_counts"), "vllm-ascend:vllm_ascend/worker/v2/sample/penalties.py#L174"),
    _triton("_pack_prompt_bin_mask_kernel", "vector", ("expanded_idx_mapping", "prompt_flag_words"),
            ("prompt_bin_mask",), "vllm-ascend:vllm_ascend/worker/v2/sample/penalties.py#L219"),
    replace(
        _GROUPED_V4, abi_id="aclnnGroupedMatmulV5", aliases=("GroupedMatmulV5",),
        attrs=(*_GROUPED_V4.attrs, _attr("tuning_config", "int_array")),
        callsite_fixed_attrs=(),
        notes="ops-transformer:gmm/grouped_matmul/op_api/aclnn_grouped_matmul_v5.h#L67",
    ),
)
