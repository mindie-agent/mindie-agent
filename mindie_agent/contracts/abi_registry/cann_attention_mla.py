# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN attention, MLA prolog, and sparse indexer signatures.

[Role]
  Describe the ordered tensor slots and scalar attributes for SIG-02.

[Invariants]
  Profiler compatibility entries preserve their published slot order.
  Native versioned signatures follow the individual upstream declarations.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Assemble immutable templates in memory.
"""

from ..abi_invocation import AbiAttrKind
from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)
from . import symbols

__all__ = ["TEMPLATES"]


def _input(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool | None = None,
) -> AbiSlotTemplate:
    if undefined_means_null is None:
        undefined_means_null = optional and not is_list
    return AbiSlotTemplate(name, c_name, "input", role, optional, is_list, undefined_means_null)


def _output(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    undefined_means_null: bool | None = None,
) -> AbiSlotTemplate:
    if undefined_means_null is None:
        undefined_means_null = optional
    return AbiSlotTemplate(
        name, c_name, "output", role, optional, undefined_means_null=undefined_means_null
    )


def _attr(name: str, kind: AbiAttrKind = "int", *, required: bool = True) -> AbiAttrTemplate:
    return AbiAttrTemplate(name, kind, required)


_FIA_V2_INPUTS: tuple[AbiSlotTemplate, ...] = (
    _input("query", "query"),
    _input("key", "key", is_list=True),
    _input("value", "value", is_list=True),
    _input("pse_shift", "pseShiftOptional", optional=True),
    _input("atten_mask", "attenMaskOptional", optional=True),
    _input("deq_scale1", "deqScale1Optional", "scale", optional=True),
    _input("quant_scale1", "quantScale1Optional", "scale", optional=True),
    _input("deq_scale2", "deqScale2Optional", "scale", optional=True),
    _input("quant_scale2", "quantScale2Optional", "scale", optional=True),
    _input("quant_offset2", "quantOffset2Optional", "scale", optional=True),
    _input("antiquant_scale", "antiquantScaleOptional", "scale", optional=True),
    _input("antiquant_offset", "antiquantOffsetOptional", "scale", optional=True),
    _input("block_table", "blockTableOptional", "block_table", optional=True),
    _input("query_padding_size", "queryPaddingSizeOptional", optional=True),
    _input("kv_padding_size", "kvPaddingSizeOptional", optional=True),
    _input("key_antiquant_scale", "keyAntiquantScaleOptional", "scale", optional=True),
    _input("key_antiquant_offset", "keyAntiquantOffsetOptional", "scale", optional=True),
    _input("value_antiquant_scale", "valueAntiquantScaleOptional", "scale", optional=True),
    _input("value_antiquant_offset", "valueAntiquantOffsetOptional", "scale", optional=True),
    _input("key_shared_prefix", "keySharedPrefixOptional", optional=True),
    _input("value_shared_prefix", "valueSharedPrefixOptional", optional=True),
)

_FIA_OUTPUTS = (
    _output("attention_out", "attentionOut"),
    _output("softmax_lse", "softmaxLse", "workspace"),
)

_FIA_OPTIONAL_LSE_OUTPUTS = (
    _output("attention_out", "attentionOut"),
    _output("softmax_lse", "softmaxLse", "workspace", optional=True),
)

_VARLEN_INPUTS = (
    _input("query", "query"),
    _input("key", "key"),
    _input("value", "value"),
    _input("real_shift", "realShiftOptional", optional=True),
    _input("drop_mask", "dropMaskOptional", optional=True),
    _input("padding_mask", "paddingMaskOptional", optional=True),
    _input("atten_mask", "attenMaskOptional", optional=True),
)

_VARLEN_OUTPUTS = (
    _output("softmax_max_out", "softmaxMaxOut", "workspace"),
    _output("softmax_sum_out", "softmaxSumOut", "workspace"),
    _output("softmax_out_out", "softmaxOutOut", "workspace"),
    _output("attention_out_out", "attentionOutOut"),
)

_PROLOG_NZ_INPUTS = (
    _input("token_x", "tokenX"),
    _input("weight_dq", "weightDq", "weight"),
    _input("weight_uq_qr", "weightUqQr", "weight"),
    _input("weight_uk", "weightUk", "weight"),
    _input("weight_dkv_kr", "weightDkvKr", "weight"),
    _input("rmsnorm_gamma_cq", "rmsnormGammaCq"),
    _input("rmsnorm_gamma_ckv", "rmsnormGammaCkv"),
    _input("rope_sin", "ropeSin"),
    _input("rope_cos", "ropeCos"),
    _input("kv_cache_ref", "kvCacheRef", "kv_cache"),
    _input("kr_cache_ref", "krCacheRef", "kv_cache"),
    _input("cache_index", "cacheIndexOptional", "index", optional=True),
    _input("dequant_scale_x", "dequantScaleXOptional", "scale", optional=True),
    _input("dequant_scale_w_dq", "dequantScaleWDqOptional", "scale", optional=True),
    _input("dequant_scale_w_uq_qr", "dequantScaleWUqQrOptional", "scale", optional=True),
    _input("dequant_scale_w_dkv_kr", "dequantScaleWDkvKrOptional", "scale", optional=True),
    _input("quant_scale_ckv", "quantScaleCkvOptional", "scale", optional=True),
    _input("quant_scale_ckr", "quantScaleCkrOptional", "scale", optional=True),
    _input("smooth_scales_cq", "smoothScalesCqOptional", "scale", optional=True),
    _input("actual_seq_len", "actualSeqLenOptional", "seq_lens", optional=True),
    _input("k_nope_clip_alpha", "kNopeClipAlphaOptional", optional=True),
)

_PROLOG_NZ_OUTPUTS = (
    _output("query_out", "queryOut"),
    _output("query_rope_out", "queryRopeOut"),
    _output("dequant_scale_q_nope_out", "dequantScaleQNopeOutOptional", "scale", optional=True),
    _output("query_norm_out", "queryNormOutOptional", optional=True),
    _output("dequant_scale_q_norm_out", "dequantScaleQNormOutOptional", "scale", optional=True),
)

_PROLOG_NZ_ATTRS: tuple[AbiAttrTemplate, ...] = (
    _attr("rmsnorm_epsilon_cq", "float"),
    _attr("rmsnorm_epsilon_ckv", "float"),
    _attr("cache_mode", "str", required=False),
    _attr("weight_quant_mode"),
    _attr("kv_cache_quant_mode"),
    _attr("query_quant_mode"),
    _attr("ckvkr_repo_mode"),
    _attr("quant_scale_repo_mode"),
    _attr("tile_size"),
    _attr("qc_qr_scale", "float"),
    _attr("kc_scale", "float"),
)

_QUANT_INDEXER_INPUTS = (
    _input("query", "query"),
    _input("key", "key"),
    _input("weights", "weights", "weight"),
    _input("query_dequant_scale", "queryDequantScale", "scale"),
    _input("key_dequant_scale", "keyDequantScale", "scale"),
    _input("actual_seq_lengths_query", "actualSeqLengthsQueryOptional", "seq_lens", optional=True),
    _input("actual_seq_lengths_key", "actualSeqLengthsKeyOptional", "seq_lens", optional=True),
    _input("block_table", "blockTableOptional", "block_table", optional=True),
)

_RING_INPUTS = (
    _input("prev_attn_out", "prevAttnOut"),
    _input("prev_softmax_max", "prevSoftmaxMax", "workspace"),
    _input("prev_softmax_sum", "prevSoftmaxSum", "workspace"),
    _input("cur_attn_out", "curAttnOut"),
    _input("cur_softmax_max", "curSoftmaxMax", "workspace"),
    _input("cur_softmax_sum", "curSoftmaxSum", "workspace"),
    _input("actual_seq_qlen", "actualSeqQlenOptional", "seq_lens", optional=True),
)

_RING_OUTPUTS = (
    _output("attn_out_out", "attnOutOut"),
    _output("softmax_max_out", "softmaxMaxOut", "workspace"),
    _output("softmax_sum_out", "softmaxSumOut", "workspace"),
)


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="aclnnFusedInferAttentionScoreV2",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FusedInferAttentionScoreV2",),
        inputs=_FIA_V2_INPUTS,
        outputs=_FIA_OPTIONAL_LSE_OUTPUTS,
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("actual_shared_prefix_len", "int_array", required=False),
            _attr("tokens", required=False),
            _attr("batch_size", required=False),
            _attr("num_heads", required=True),
            _attr("head_dim", required=False),
            _attr("scale_value", "float", required=True),
            _attr("pre_tokens", required=False),
            _attr("next_tokens", required=False),
            _attr("input_layout", "str", required=True),
            _attr("num_kv_heads", required=False),
            _attr("num_key_value_heads", required=False),
            _attr("sparse_mode", required=True),
            _attr("inner_precise", required=False),
            _attr("block_size", required=False),
            _attr("antiquant_mode", required=False),
            _attr("softmax_lse_flag", "bool", required=False),
            _attr("key_antiquant_mode", required=False),
            _attr("value_antiquant_mode", required=False),
        ),
        notes=(
            "ops-transformer:attention/fused_infer_attention_score/op_api/"
            "aclnn_fused_infer_attention_score_v2.h#L30"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFusedInferAttentionScoreV3",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FusedInferAttentionScoreV3",),
        inputs=_FIA_V2_INPUTS
        + (
            _input("query_rope", "queryRopeOptional", optional=True),
            _input("key_rope", "keyRopeOptional", optional=True),
            _input(
                "key_rope_antiquant_scale", "keyRopeAntiquantScaleOptional", "scale", optional=True
            ),
        ),
        outputs=_FIA_OUTPUTS,
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("actual_shared_prefix_len", "int_array", required=False),
            _attr("tokens", required=False),
            _attr("batch_size", required=False),
            _attr("num_heads", required=True),
            _attr("head_dim", required=False),
            _attr("scale_value", "float", required=True),
            _attr("pre_tokens", required=False),
            _attr("next_tokens", required=False),
            _attr("input_layout", "str", required=True),
            _attr("num_kv_heads", required=False),
            _attr("num_key_value_heads", required=False),
            _attr("sparse_mode", required=True),
            _attr("inner_precise", required=False),
            _attr("block_size", required=False),
            _attr("antiquant_mode", required=False),
            _attr("softmax_lse_flag", "bool", required=False),
            _attr("key_antiquant_mode", required=False),
            _attr("value_antiquant_mode", required=False),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="softmax_lse_flag",
                value=True,
                value_kind="bool",
                source_ref="vllm-ascend:vllm_ascend/attention/mla_v1.py#L1850",
                notes="MLA prefill",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="inner_precise",
                value=1,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/attention/attention_v1.py#L1677",
                notes="C8 decode",
            ),
        ),
        notes=(
            "ops-transformer:attention/fused_infer_attention_score/op_api/"
            "aclnn_fused_infer_attention_score_v3.h#L30"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashAttentionScore",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FlashAttentionScore",),
        inputs=(
            _input("query", "query"),
            _input("key", "key", "kv_cache", optional=True, undefined_means_null=False),
            _input("value", "value", "kv_cache", optional=True, undefined_means_null=False),
            _input("mask", "mask", "index", optional=True, undefined_means_null=False),
            _input("seq_lens", "seq_lens", "seq_lens", optional=True, undefined_means_null=False),
            _input(
                "block_table",
                "block_table",
                "block_table",
                optional=True,
                undefined_means_null=False,
            ),
        ),
        outputs=(_output("attention_out", "attention_out"),),
        attrs=(
            _attr("num_heads", required=False),
            _attr("scale_value", "float", required=False),
        ),
        notes="Profiler-declared compatibility signature.",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashAttentionVarLenScore",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FlashAttentionVarLenScore",),
        inputs=_VARLEN_INPUTS,
        outputs=_VARLEN_OUTPUTS,
        attrs=(
            _attr("prefix", "int_array", required=False),
            _attr("actual_seq_q_len", "int_array", required=False),
            _attr("actual_seq_kv_len", "int_array", required=False),
            _attr("scale_value", "float"),
            _attr("keep_prob", "float"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("head_num"),
            _attr("input_layout", "str"),
            _attr("inner_precise"),
            _attr("sparse_mode"),
        ),
        notes=(
            "ops-transformer:attention/flash_attention_score/op_api/"
            "aclnn_flash_attention_score.h#L42"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashAttentionVarLenScoreV2",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FlashAttentionVarLenScoreV2",),
        inputs=_VARLEN_INPUTS,
        outputs=_VARLEN_OUTPUTS,
        attrs=(
            _attr("prefix", "int_array", required=False),
            _attr("actual_seq_q_len", "int_array", required=False),
            _attr("actual_seq_kv_len", "int_array", required=False),
            _attr("q_start_idx", "int_array", required=False),
            _attr("kv_start_idx", "int_array", required=False),
            _attr("scale_value", "float"),
            _attr("keep_prob", "float"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("head_num"),
            _attr("input_layout", "str"),
            _attr("inner_precise"),
            _attr("sparse_mode"),
            _attr("pse_type"),
        ),
        notes=(
            "ops-transformer:attention/flash_attention_score/op_api/"
            "aclnn_flash_attention_score.h#L123"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashAttentionVarLenScoreV4",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FlashAttentionVarLenScoreV4",),
        inputs=_VARLEN_INPUTS,
        outputs=_VARLEN_OUTPUTS,
        attrs=(
            _attr("prefix", "int_array", required=False),
            _attr("actual_seq_q_len", "int_array", required=False),
            _attr("actual_seq_kv_len", "int_array", required=False),
            _attr("scale_value", "float"),
            _attr("keep_prob", "float"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("head_num"),
            _attr("input_layout", "str"),
            _attr("inner_precise"),
            _attr("sparse_mode"),
            _attr("softmax_out_layout", "str"),
        ),
        notes=(
            "ops-transformer:attention/flash_attention_score/op_api/"
            "aclnn_flash_attention_score.h#L163"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MlaPrologV2",
        family="mla_prolog",
        ecosystem="cann_aclnn",
        aliases=(
            "npu_mla_prolog_v2",
            "MLAPO",
            "aclnnMlaPrologV2",
            "aclnnMlaPrologV2WeightNz",
        ),
        inputs=(
            _input("token_x", "tokenX"),
            _input("weight_dq", "weightDq", "weight"),
            _input("weight_uq_qr", "weightUqQr", "weight"),
            _input("weight_uk", "weightUk", "weight"),
            _input("weight_dkv_kr", "weightDkvKr", "weight"),
            _input("rmsnorm_gamma_cq", "rmsnormGammaCq"),
            _input("rmsnorm_gamma_ckv", "rmsnormGammaCkv"),
            _input("rope_sin", "ropeSin"),
            _input("rope_cos", "ropeCos"),
            _input("cache_index", "cacheIndex", "kv_cache"),
            _input("kv_cache_ref", "kvCacheRef", "kv_cache"),
            _input("kr_cache_ref", "krCacheRef", "kv_cache"),
            _input("dequant_scale_x", "dequantScaleXOptional", "scale", optional=True),
            _input("dequant_scale_w_dq", "dequantScaleWDqOptional", "scale", optional=True),
            _input("dequant_scale_w_uq_qr", "dequantScaleWUqQrOptional", "scale", optional=True),
            _input("dequant_scale_w_dkv_kr", "dequantScaleWDkvKrOptional", "scale", optional=True),
            _input("quant_scale_ckv", "quantScaleCkvOptional", "scale", optional=True),
            _input("quant_scale_ckr", "quantScaleCkrOptional", "scale", optional=True),
            _input("smooth_scales_cq", "smoothScalesCqOptional", "scale", optional=True),
        ),
        outputs=(
            _output("query_out", "queryOut"),
            _output("query_rope_out", "queryRopeOut"),
            _output(
                "dequant_scale_q_nope_out", "dequantScaleQNopeOutOptional", "scale", optional=True
            ),
        ),
        attrs=(
            _attr("rmsnorm_epsilon_cq", "float"),
            _attr("rmsnorm_epsilon_ckv", "float"),
            _attr("cache_mode", "str", required=False),
        ),
        notes=(
            "ops-transformer:attention/mla_prolog_v2/op_api/aclnn_mla_prolog_v2_weight_nz.h#L35"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MlaPrologV3",
        family="mla_prolog",
        ecosystem="cann_aclnn",
        aliases=(
            "npu_mla_prolog_v3",
            "aclnnMlaPrologV3",
        ),
        inputs=(
            _input("query", "query"),
            _input("query_rope", "query_rope", optional=True, undefined_means_null=False),
            _input("kv_cache", "kv_cache", "kv_cache"),
            _input(
                "kv_cache_rope",
                "kv_cache_rope",
                "kv_cache",
                optional=True,
                undefined_means_null=False,
            ),
            _input(
                "block_table",
                "block_table",
                "block_table",
                optional=True,
                undefined_means_null=False,
            ),
            _input("seq_lens", "seq_lens", "seq_lens", optional=True, undefined_means_null=False),
            _input("sin", "sin", "index", optional=True, undefined_means_null=False),
            _input("cos", "cos", "index", optional=True, undefined_means_null=False),
        ),
        outputs=(
            _output("query_out", "query_out"),
            _output(
                "kv_cache_out",
                "kv_cache_out",
                "kv_cache",
                optional=True,
                undefined_means_null=False,
            ),
        ),
        attrs=(
            _attr("head_num", required=False),
            _attr("kv_lora_rank", required=False),
            _attr("cache_mode", "str", required=False),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="cache_mode",
                value="PA_BSND",
                value_kind="str",
                source_ref="vllm-ascend:vllm_ascend/attention/mla_v1.py#L2561",
                notes="MLA KV writer",
            ),
        ),
        notes="Profiler-declared compatibility signature.",
    ),
    AbiSignatureTemplate(
        abi_id="QuantLightningIndexer",
        family="sparse_indexer",
        ecosystem="cann_aclnn",
        aliases=(
            "npu_quant_lightning_indexer",
            "aclnnQuantLightningIndexer",
        ),
        inputs=_QUANT_INDEXER_INPUTS,
        outputs=(_output("out", "out"),),
        attrs=(
            _attr("query_quant_mode"),
            _attr("key_quant_mode"),
            _attr("layout_query", "str", required=False),
            _attr("layout_key", "str", required=False),
            _attr("sparse_count"),
            _attr("sparse_mode"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="layout_query",
                value="TND",
                value_kind="str",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L614",
                notes="C8 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="layout_key",
                value="PA_BSND",
                value_kind="str",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L615",
                notes="C8 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="query_quant_mode",
                value=0,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L612",
                notes="C8 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="key_quant_mode",
                value=0,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L613",
                notes="C8 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="sparse_mode",
                value=3,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L617",
                notes="C8 indexer",
            ),
        ),
        notes=(
            "ops-transformer:attention/quant_lightning_indexer/op_host/op_api/"
            "aclnn_quant_lightning_indexer.h#L26"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFusedInferAttentionScore",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FusedInferAttentionScore",),
        inputs=(
            _input("query", "query"),
            _input("key", "key", is_list=True),
            _input("value", "value", is_list=True),
            _input("pse_shift", "pseShift", optional=True),
            _input("atten_mask", "attenMask", optional=True),
            _input("deq_scale1", "deqScale1", "scale", optional=True),
            _input("quant_scale1", "quantScale1", "scale", optional=True),
            _input("deq_scale2", "deqScale2", "scale", optional=True),
            _input("quant_scale2", "quantScale2", "scale", optional=True),
            _input("quant_offset2", "quantOffset2", "scale", optional=True),
            _input("antiquant_scale", "antiquantScale", "scale", optional=True),
            _input("antiquant_offset", "antiquantOffset", "scale", optional=True),
            _input("block_table", "blockTable", "block_table", optional=True),
            _input("query_padding_size", "queryPaddingSize", optional=True),
            _input("kv_padding_size", "kvPaddingSize", optional=True),
        ),
        outputs=_FIA_OPTIONAL_LSE_OUTPUTS,
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("num_heads"),
            _attr("scale_value", "float"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("input_layout", "str"),
            _attr("num_key_value_heads"),
            _attr("sparse_mode"),
            _attr("inner_precise"),
            _attr("block_size"),
            _attr("antiquant_mode"),
            _attr("softmax_lse_flag", "bool"),
        ),
        notes=(
            "ops-transformer:attention/fused_infer_attention_score/op_api/"
            "aclnn_fused_infer_attention_score.h#L30"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFusedInferAttentionScoreV4",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("FusedInferAttentionScoreV4",),
        inputs=_FIA_V2_INPUTS
        + (
            _input("query_rope", "queryRopeOptional", optional=True),
            _input("key_rope", "keyRopeOptional", optional=True),
            _input(
                "key_rope_antiquant_scale", "keyRopeAntiquantScaleOptional", "scale", optional=True
            ),
            _input("dequant_scale_query", "dequantScaleQueryOptional", "scale", optional=True),
            _input("learnable_sink", "learnableSinkOptional", optional=True),
        ),
        outputs=_FIA_OPTIONAL_LSE_OUTPUTS,
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("actual_shared_prefix_len", "int_array", required=False),
            _attr("tokens", required=False),
            _attr("batch_size", required=False),
            _attr("num_heads", required=True),
            _attr("head_dim", required=False),
            _attr("scale_value", "float", required=True),
            _attr("pre_tokens", required=False),
            _attr("next_tokens", required=False),
            _attr("input_layout", "str", required=True),
            _attr("num_kv_heads", required=False),
            _attr("num_key_value_heads", required=False),
            _attr("sparse_mode", required=True),
            _attr("inner_precise", required=False),
            _attr("block_size", required=False),
            _attr("antiquant_mode", required=False),
            _attr("softmax_lse_flag", "bool", required=False),
            _attr("key_antiquant_mode", required=False),
            _attr("value_antiquant_mode", required=False),
            _attr("query_quant_mode"),
        ),
        notes=(
            "ops-transformer:attention/fused_infer_attention_score/op_api/"
            "aclnn_fused_infer_attention_score_v4.h#L24"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMlaPrologV3WeightNz",
        family="mla_prolog",
        ecosystem="cann_aclnn",
        inputs=_PROLOG_NZ_INPUTS,
        outputs=_PROLOG_NZ_OUTPUTS,
        attrs=_PROLOG_NZ_ATTRS,
        notes=(
            "ops-transformer:attention/mla_prolog_v3/op_api/aclnn_mla_prolog_v3_weight_nz.h#L26"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMlaPrologV4WeightNz",
        family="mla_prolog",
        ecosystem="cann_aclnn",
        inputs=_PROLOG_NZ_INPUTS,
        outputs=_PROLOG_NZ_OUTPUTS,
        attrs=_PROLOG_NZ_ATTRS + (_attr("do_rope", "bool"),),
        notes=(
            "ops-transformer:attention/mla_prolog_v3/op_api/aclnn_mla_prolog_v4_weight_nz.h#L73"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnLightningIndexer",
        family="sparse_indexer",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key"),
            _input("weights", "weights", "weight"),
            _input(
                "actual_seq_lengths_query",
                "actualSeqLengthsQueryOptional",
                "seq_lens",
                optional=True,
            ),
            _input(
                "actual_seq_lengths_key", "actualSeqLengthsKeyOptional", "seq_lens", optional=True
            ),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
        ),
        outputs=(
            _output("sparse_indices_out", "sparseIndicesOut", "index"),
            _output("sparse_values_out", "sparseValuesOut", optional=True),
        ),
        attrs=(
            _attr("layout_query", "str", required=False),
            _attr("layout_key", "str", required=False),
            _attr("sparse_count"),
            _attr("sparse_mode"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("return_values", "bool"),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="layout_query",
                value="TND",
                value_kind="str",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L629",
                notes="BF16 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="layout_key",
                value="PA_BSND",
                value_kind="str",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L630",
                notes="BF16 indexer",
            ),
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="sparse_mode",
                value=3,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L632",
                notes="BF16 indexer",
            ),
        ),
        notes=(
            "ops-transformer:attention/lightning_indexer/op_host/op_api/"
            "aclnn_lightning_indexer.h#L26"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInnerLightningIndexerV2",
        family="sparse_indexer",
        ecosystem="cann_aclnn",
        inputs=(
            _input("q", "q"),
            _input("k", "k"),
            _input("w", "w", "weight"),
            _input("cu_seqlens_q", "cuSeqlensQOptional", "seq_lens", optional=True),
            _input("cu_seqlens_k", "cuSeqlensKOptional", "seq_lens", optional=True),
            _input("seqused_q", "sequsedQOptional", "seq_lens", optional=True),
            _input("seqused_k", "sequsedKOptional", "seq_lens", optional=True),
            _input("cmp_residual_k", "cmpResidualKOptional", optional=True),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
            _input("output_idx_offset", "outputIdxOffsetOptional", "index", optional=True),
            _input("metadata", "metadataOptional", "workspace", optional=True),
        ),
        outputs=(
            _output("sparse_indices", "sparseIndices", "index"),
            _output("sparse_values", "sparseValues"),
            _output(
                "candidate_block_indices_out",
                "candidateBlockIndicesOutOptional",
                "index",
                optional=True,
            ),
            _output("candidate_block_length_out", "candidateBlockLengthOutOptional", optional=True),
        ),
        attrs=(
            _attr("topk"),
            _attr("max_seqlen_q"),
            _attr("layout_q", "str"),
            _attr("layout_k", "str"),
            _attr("mask_mode"),
            _attr("cmp_ratio"),
            _attr("return_value"),
            _attr("candidate_topk_blocks"),
            _attr("candidate_block_size"),
        ),
        notes=(
            "ops-transformer:attention/lightning_indexer_v2/op_host/op_api/"
            "aclnn_lightning_indexer_v2.cpp#L41"
        ),
    ),
    AbiSignatureTemplate(
        abi_id=symbols.InnerQuantLightningIndexer,
        family="sparse_indexer",
        ecosystem="cann_aclnn",
        inputs=_QUANT_INDEXER_INPUTS,
        outputs=(_output("out", "out"),),
        attrs=(
            _attr("query_quant_mode"),
            _attr("key_quant_mode"),
            _attr("layout_query", "str", required=False),
            _attr("layout_key", "str", required=False),
            _attr("sparse_count"),
            _attr("sparse_mode"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("key_stride0"),
            _attr("key_dequant_scale_stride0"),
        ),
        notes=(
            "ops-transformer:attention/quant_lightning_indexer/op_host/op_api/"
            "aclnn_quant_lightning_indexer.cpp#L40"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnQuantLightningIndexerV2",
        family="sparse_indexer",
        ecosystem="cann_aclnn",
        inputs=(
            _input("q", "q"),
            _input("k", "k"),
            _input("w", "w", "weight"),
            _input("q_descale", "qDescale", "scale"),
            _input("k_descale", "kDescale", "scale"),
            _input("cu_seqlens_q", "cuSeqlensQOptional", "seq_lens", optional=True),
            _input("cu_seqlens_k", "cuSeqlensKOptional", "seq_lens", optional=True),
            _input("seqused_q", "sequsedQOptional", "seq_lens", optional=True),
            _input("seqused_k", "sequsedKOptional", "seq_lens", optional=True),
            _input("cmp_residual_k", "cmpResidualKOptional", optional=True),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
            _input("output_idx_offset", "outputIdxOffsetOptional", "index", optional=True),
            _input("metadata", "metadataOptional", "workspace", optional=True),
        ),
        outputs=(
            _output("sparse_indices_out", "sparseIndicesOut", "index"),
            _output("sparse_values_out", "sparseValuesOut"),
        ),
        attrs=(
            _attr("topk"),
            _attr("quant_mode"),
            _attr("max_seqlen_q"),
            _attr("layout_q", "str", required=False),
            _attr("layout_k", "str", required=False),
            _attr("mask_mode"),
            _attr("cmp_ratio"),
            _attr("return_value"),
        ),
        notes=(
            "ops-transformer:attention/quant_lightning_indexer_v2/op_api/"
            "aclnn_quant_lightning_indexer_v2.h#L51"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashMla",
        family="mla",
        ecosystem="cann_aclnn",
        inputs=(
            _input("q", "q"),
            _input("k_cache", "kCache", "kv_cache"),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
            _input("cache_seqlens", "cacheSeqlensOptional", "seq_lens", optional=True),
            _input("cu_seqlens_q", "cuSeqlensQOptional", "seq_lens", optional=True),
            _input("seqused_q", "sequsedQOptional", "seq_lens", optional=True),
            _input("sinks", "sinksOptional", optional=True),
            _input("attn_mask", "attnMaskOptional", optional=True),
            _input("metadata", "metadataOptional", "workspace", optional=True),
        ),
        outputs=(
            _output("attn_out", "attnOut"),
            _output("softmax_lse", "softmaxLseOptional", "workspace", optional=True),
        ),
        attrs=(
            _attr("head_dim_v"),
            _attr("softmax_scale", "float"),
            _attr("mask_mode"),
            _attr("win_left"),
            _attr("win_right"),
            _attr("max_seqlen_q"),
            _attr("max_seqlen_kv"),
            _attr("layout_q", "str"),
            _attr("layout_kv", "str"),
            _attr("layout_out", "str"),
            _attr("return_softmax_lse"),
        ),
        notes=("ops-transformer:attention/flash_mla/op_api/aclnn_flash_mla.cpp#L106"),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSparseFlashAttention",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key"),
            _input("value", "value"),
            _input("sparse_indices", "sparseIndices", "index"),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
            _input(
                "actual_seq_lengths_query",
                "actualSeqLengthsQueryOptional",
                "seq_lens",
                optional=True,
            ),
            _input(
                "actual_seq_lengths_kv", "actualSeqLengthsKvOptional", "seq_lens", optional=True
            ),
            _input("query_rope", "queryRopeOptional", optional=True),
            _input("key_rope", "keyRopeOptional", optional=True),
        ),
        outputs=(
            _output("attention_out", "attentionOut"),
            _output("softmax_max", "softmaxMax", "workspace", optional=True),
            _output("softmax_sum", "softmaxSum", "workspace", optional=True),
        ),
        attrs=(
            _attr("scale_value", "float"),
            _attr("sparse_block_size", required=False),
            _attr("layout_query", "str", required=False),
            _attr("layout_kv", "str", required=False),
            _attr("sparse_mode"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("attention_mode"),
            _attr("return_softmax_lse", "bool"),
        ),
        notes=(
            "ops-transformer:attention/sparse_flash_attention/op_host/op_api/"
            "aclnn_sparse_flash_attention.h#L26"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGenericBlockSparseAttention",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key"),
            _input("value", "value"),
            _input("sparse_block_idx", "sparseBlockIdx", "index"),
            _input("sparse_block_count", "sparseBlockCount", "index"),
            _input("metadata", "metadataOptional", "workspace", optional=True),
            _input("atten_mask", "attenMaskOptional", optional=True),
            _input("q_dequant_scale", "qDequantScaleOptional", "scale", optional=True),
            _input("k_dequant_scale", "kDequantScaleOptional", "scale", optional=True),
            _input("v_dequant_scale", "vDequantScaleOptional", "scale", optional=True),
            _input("p_quant_scale", "pQuantScaleOptional", "scale", optional=True),
            _input("cu_seq_lengths_q", "cuSeqLengthsQOptional", "seq_lens", optional=True),
            _input("cu_seq_lengths_kv", "cuSeqLengthsKvOptional", "seq_lens", optional=True),
            _input("seqused_q", "sequsedQOptional", "seq_lens", optional=True),
            _input("seqused_kv", "sequsedKvOptional", "seq_lens", optional=True),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
        ),
        outputs=(
            _output("attention_out", "attentionOut"),
            _output("softmax_lse", "softmaxLseOptional", "workspace", optional=True),
        ),
        attrs=(
            _attr("block_shape", "int_array"),
            _attr("layout_q", "str"),
            _attr("layout_kv", "str"),
            _attr("layout_sparse_pattern"),
            _attr("scale_value", "float"),
            _attr("mask_type"),
            _attr("quant_type"),
            _attr("dst_type_max", "float"),
            _attr("softmax_precision"),
            _attr("win_left"),
            _attr("win_right"),
            _attr("return_softmaxlse"),
            _attr("residual_block_mode"),
            _attr("is_consistent_topk", "bool"),
        ),
        notes=(
            "ops-transformer:attention/generic_block_sparse_attention/op_host/op_api/"
            "aclnn_generic_block_sparse_attention.h#L20"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnBlockSparseAttention",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key"),
            _input("value", "value"),
            _input("block_sparse_mask", "blockSparseMaskOptional", "index", optional=True),
            _input("atten_mask", "attenMaskOptional", optional=True),
            _input("block_table", "blockTableOptional", "block_table", optional=True),
        ),
        outputs=(
            _output("attention_out", "attentionOut"),
            _output("softmax_lse", "softmaxLseOptional", "workspace", optional=True),
        ),
        attrs=(
            _attr("block_shape", "int_array", required=False),
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("q_input_layout", "str"),
            _attr("kv_input_layout", "str"),
            _attr("num_key_value_heads"),
            _attr("mask_type"),
            _attr("scale_value", "float"),
            _attr("inner_precise"),
            _attr("block_size"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("softmax_lse_flag"),
        ),
        notes=(
            "ops-transformer:attention/block_sparse_attention/op_host/op_api/"
            "aclnn_block_sparse_attention.h#L20"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRingAttentionUpdate",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=_RING_INPUTS,
        outputs=_RING_OUTPUTS,
        attrs=(_attr("input_layout", "str", required=False),),
        notes=(
            "ops-transformer:attention/ring_attention_update/op_host/op_api/"
            "aclnn_ring_attention_update.h#L51"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRingAttentionUpdateV2",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=_RING_INPUTS,
        outputs=_RING_OUTPUTS,
        attrs=(
            _attr("input_layout", "str", required=False),
            _attr("input_softmax_layout", "str", required=False),
        ),
        notes=(
            "ops-transformer:attention/ring_attention_update/op_host/op_api/"
            "aclnn_ring_attention_update.h#L105"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMixedQuantSparseFlashMla",
        family="mla",
        ecosystem="cann_aclnn",
        aliases=(
            "MixedQuantSparseFlashMla",
            "cann_ops_transformer.ops.mixed_quant_sparse_flash_mla",
            "torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla",
        ),
        inputs=(
            _input("q", "q"),
            _input("ori_kv", "oriKvOptional", "kv_cache", optional=True),
            _input("cmp_kv", "cmpKvOptional", "kv_cache", optional=True),
            _input("ori_sparse_indices", "oriSparseIndicesOptional", "index", optional=True),
            _input("cmp_sparse_indices", "cmpSparseIndicesOptional", "index", optional=True),
            _input("ori_block_table", "oriBlockTableOptional", "block_table", optional=True),
            _input("cmp_block_table", "cmpBlockTableOptional", "block_table", optional=True),
            _input("cu_seqlens_q", "cuSeqlensQOptional", "seq_lens", optional=True),
            _input("cu_seqlens_ori_kv", "cuSeqlensOriKvOptional", "seq_lens", optional=True),
            _input("cu_seqlens_cmp_kv", "cuSeqlensCmpKvOptional", "seq_lens", optional=True),
            _input("seqused_q", "sequsedQOptional", "seq_lens", optional=True),
            _input("seqused_ori_kv", "sequsedOriKvOptional", "seq_lens", optional=True),
            _input("seqused_cmp_kv", "sequsedCmpKvOptional", "seq_lens", optional=True),
            _input("cmp_residual_kv", "cmpResidualKvOptional", "kv_cache", optional=True),
            _input("ori_topk_length", "oriTopkLengthOptional", optional=True),
            _input("cmp_topk_length", "cmpTopkLengthOptional", optional=True),
            _input("sinks", "sinksOptional", optional=True),
            _input("metadata", "metadataOptional", "workspace", optional=True),
        ),
        outputs=(
            _output("attn_out", "attnOut"),
            _output("softmax_lse", "softmaxLseOptional", "workspace", optional=True),
        ),
        attrs=(
            _attr("quant_mode"),
            _attr("rope_head_dim"),
            _attr("softmax_scale", "float"),
            _attr("cmp_ratio"),
            _attr("ori_mask_mode"),
            _attr("cmp_mask_mode"),
            _attr("ori_win_left"),
            _attr("ori_win_right"),
            _attr("layout_q", "str", required=False),
            _attr("layout_kv", "str", required=False),
            _attr("topk_value_mode"),
            _attr("return_softmax_lse", "bool"),
        ),
        notes=(
            "ops-transformer:attention/mixed_quant_sparse_flash_mla/op_api/"
            "aclnn_mixed_quant_sparse_flash_mla.h#L69 declares the native ABI. Its torch wrapper at "
            "ops-transformer:attention/mixed_quant_sparse_flash_mla/torch_extension/csrc/"
            "mixed_quant_sparse_flash_mla.cpp#L204 launches it with separate original and compressed cache ports."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnPromptFlashAttentionV3",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key"),
            _input("value", "value"),
            _input("pse_shift", "pseShift", optional=True),
            _input("atten_mask", "attenMask", optional=True),
            _input("deq_scale1", "deqScale1", "scale", optional=True),
            _input("quant_scale1", "quantScale1", "scale", optional=True),
            _input("deq_scale2", "deqScale2", "scale", optional=True),
            _input("quant_scale2", "quantScale2", "scale", optional=True),
            _input("quant_offset2", "quantOffset2", "scale", optional=True),
        ),
        outputs=(_output("attention_out", "attentionOut"),),
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("actual_seq_lengths_kv", "int_array", required=False),
            _attr("num_heads"),
            _attr("scale_value", "float"),
            _attr("pre_tokens"),
            _attr("next_tokens"),
            _attr("input_layout", "str"),
            _attr("num_key_value_heads"),
            _attr("sparse_mode"),
            _attr("inner_precise"),
        ),
        notes=(
            "ops-transformer:attention/prompt_flash_attention/op_api/"
            "aclnn_prompt_flash_attention_v3.h#L25"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnIncreFlashAttentionV4",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _input("query", "query"),
            _input("key", "key", is_list=True),
            _input("value", "value", is_list=True),
            _input("pse_shift", "pseShift", optional=True),
            _input("atten_mask", "attenMask", optional=True),
            _input("dequant_scale1", "dequantScale1", "scale", optional=True),
            _input("quant_scale1", "quantScale1", "scale", optional=True),
            _input("dequant_scale2", "dequantScale2", "scale", optional=True),
            _input("quant_scale2", "quantScale2", "scale", optional=True),
            _input("quant_offset2", "quantOffset2", "scale", optional=True),
            _input("antiquant_scale", "antiquantScale", "scale", optional=True),
            _input("antiquant_offset", "antiquantOffset", "scale", optional=True),
            _input("block_table", "blocktable", "block_table", optional=True),
            _input("kv_padding_size", "kvPaddingSize", optional=True),
        ),
        outputs=(_output("attention_out", "attentionOut"),),
        attrs=(
            _attr("actual_seq_lengths", "int_array", required=False),
            _attr("num_heads"),
            _attr("scale_value", "float", required=False),
            _attr("input_layout", "str", required=False),
            _attr("num_key_value_heads", required=False),
            _attr("block_size", required=False),
            _attr("inner_precise", required=False),
        ),
        notes=(
            "ops-transformer:attention/incre_flash_attention/op_api/"
            "aclnn_incre_flash_attention_v4.h#L49"
        ),
    ),
)
