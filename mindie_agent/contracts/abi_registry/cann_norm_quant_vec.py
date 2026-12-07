# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-grounded ACLNN normalization, quantization, cache, and vector templates.

[Role]
  Provide the SIG-04 declarations for the ABI registry.

[Invariants]
  Preserve the profiler slot projection where one exists.
  Represent native mutable references as input slots when the API updates them in place.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Construct immutable templates in memory without runtime I/O.
"""

from __future__ import annotations

from typing import Literal

from ..abi_signatures import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)


def _slot(
    direction: Literal["input", "output"],
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, direction, role, optional, is_list, undefined_means_null)


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    # ops-nn:norm/rms_norm/examples/test_aclnn_rms_norm.cpp#L126
    AbiSignatureTemplate(
        abi_id="aclnnRmsNorm",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("npu_rms_norm", "RmsNorm"),
        inputs=(
            _slot("input", "x", "x"),
            _slot("input", "gamma", "gamma"),
        ),
        outputs=(
            _slot("output", "y", "y"),
            _slot("output", "rstd", "rstd"),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float", required=True),),
    ),
    # ops-nn:norm/gemma_rms_norm/docs/aclnnGemmaRmsNorm_en.md#L40
    AbiSignatureTemplate(
        abi_id="aclnnGemmaRmsNorm",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("GemmaRmsNorm",),
        inputs=(
            _slot("input", "x", "x"),
            _slot("input", "gamma", "gamma", "weight"),
        ),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "rstd", "rstdOut", "workspace"),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float", required=True),),
    ),
    # ops-nn:norm/add_rms_norm/op_host/op_api/aclnn_add_rms_norm.h#L54
    AbiSignatureTemplate(
        abi_id="aclnnAddRmsNorm",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("npu_add_rms_norm", "AddRmsNorm"),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma"),
        ),
        outputs=(
            _slot("output", "y", "y"),
            _slot("output", "rstd", "rstd"),
            _slot("output", "x_out", "xOut"),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float"),),
    ),
    # ops-nn:norm/add_rms_norm_quant/op_host/op_api/aclnn_add_rms_norm_quant.h#L70
    AbiSignatureTemplate(
        abi_id="aclnnAddRmsNormQuant",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("AddRmsNormQuant",),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma", "weight"),
            _slot("input", "scale", "scale", "scale", optional=True),
            _slot("input", "offset", "offset", "scale", optional=True),
        ),
        outputs=(
            _slot("output", "y", "y"),
            _slot("output", "rstd", "rstd", optional=True),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float"),),
        notes="Profiler projection. The ops-nn native API exposes separate scale and zero-point pairs.",
    ),
    # vllm-ascend:vllm_ascend/compilation/passes/norm_quant_fusion_pass.py#L189
    AbiSignatureTemplate(
        abi_id="aclnnAddRmsNormDynamicQuant",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("AddRmsNormDynamicQuant",),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma"),
            _slot(
                "input",
                "smooth_scale1",
                "smoothScale1",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "smooth_scale2",
                "smoothScale2",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "y"),
            _slot("output", "x_out", "xOut"),
            _slot("output", "scale1", "scale1", "scale"),
            _slot("output", "scale2", "scale2", "scale"),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float", required=True),),
        notes="Profiler projection of the vllm-ascend norm/quant fusion call.",
    ),
    # vllm-ascend:vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L101
    AbiSignatureTemplate(
        abi_id="aclnnDynamicQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DynamicQuant",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "smooth_scales",
                "smoothScales",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "y"),
            _slot("output", "scale", "scale", "scale"),
        ),
        attrs=(AbiAttrTemplate("dst_type", "int"),),
        notes="Profiler projection of torch_npu.npu_dynamic_quant, including its dst_type argument.",
    ),
    # ops-nn:quant/dynamic_block_quant/docs/aclnnDynamicBlockQuantV2_en.md#L51
    AbiSignatureTemplate(
        abi_id="aclnnDynamicBlockQuantV2",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DynamicBlockQuantV2",),
        inputs=(_slot("input", "x", "x"),),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "scale", "scaleOut", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("min_scale", "float", required=True),
            AbiAttrTemplate("round_mode", "str"),
            AbiAttrTemplate("dst_type", "int", required=True),
            AbiAttrTemplate("row_block_size", "int", required=True),
            AbiAttrTemplate("col_block_size", "int", required=True),
            AbiAttrTemplate("dst_type_max", "float", required=True),
        ),
    ),
    # ops-nn:activation/swi_glu/examples/test_aclnn_swi_glu.cpp#L107
    AbiSignatureTemplate(
        abi_id="aclnnSwiGlu",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("SwiGlu",),
        inputs=(_slot("input", "x", "x"),),
        outputs=(_slot("output", "y", "y"),),
        attrs=(AbiAttrTemplate("dim", "int"),),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="dim",
                value=-1,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/_310p/fused_moe/fused_moe.py#L94",
                notes=(
                    "The call uses the default dimension declared in "
                    "torch_npu:torch_npu/_inductor/decomposition.py#L461."
                ),
            ),
        ),
    ),
    # ops-nn:quant/swi_glu_quant/docs/aclnnSwiGluQuant_en.md#L60
    AbiSignatureTemplate(
        abi_id="aclnnSwiGluQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("SwiGluQuant",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "smooth_scales",
                "smoothScalesOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "offsets",
                "offsetsOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "group_index",
                "groupIndexOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "scale", "scaleOut", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("activate_left", "bool", required=True),
            AbiAttrTemplate("quant_mode", "str"),
        ),
    ),
    # ops-math:conversion/clip_by_value_v2/op_api/aclnn_clamp.h#L24
    AbiSignatureTemplate(
        abi_id="aclnnRound",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Round",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        notes="ops-math:math/round/op_api/aclnn_round.cpp#L84",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnClamp",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Clamp",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(
            AbiAttrTemplate("clip_value_min", "float"),
            AbiAttrTemplate("clip_value_max", "float"),
        ),
    ),
    # ops-math:conversion/concat_d/op_api/aclnn_cat.h#L25
    AbiSignatureTemplate(
        abi_id="aclnnCat",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Cat",),
        inputs=(_slot("input", "tensors", "tensors", is_list=True),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("dim", "int", required=True),),
    ),
    # ops-math:conversion/pad_v3/op_api/aclnn_constant_pad_nd.h#L33
    AbiSignatureTemplate(
        abi_id="aclnnConstantPadNd",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("ConstantPadNd",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(
            AbiAttrTemplate("pad", "int_array", required=True),
            AbiAttrTemplate("value", "float", required=True),
        ),
    ),
    # ops-math:math/zero_op/op_api/aclnn_zero.h#L47
    AbiSignatureTemplate(
        abi_id="aclnnInplaceZero",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("InplaceZero",),
        inputs=(_slot("input", "self_ref", "selfRef"),),
    ),
    # ops-nn:index/index/op_api/aclnn_index.h#L31
    AbiSignatureTemplate(
        abi_id="aclnnIndex",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Index",),
        inputs=(
            _slot("input", "self", "self"),
            _slot("input", "indices", "indices", "index", is_list=True),
        ),
        outputs=(_slot("output", "out", "out"),),
    ),
    # ops-transformer:posembedding/apply_rotary_pos_emb/op_host/op_api/aclnn_apply_rotary_pos_emb.h#L24
    AbiSignatureTemplate(
        abi_id="aclnnApplyRotaryPosEmb",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("ApplyRotaryPosEmb", "npu_apply_rotary_pos_emb"),
        inputs=(
            _slot("input", "query_ref", "queryRef"),
            _slot("input", "key_ref", "keyRef"),
            _slot("input", "cos", "cos"),
            _slot("input", "sin", "sin"),
        ),
        attrs=(AbiAttrTemplate("layout", "int", required=True),),
    ),
    # ops-transformer:posembedding/apply_rotary_pos_emb/op_host/op_api/aclnn_apply_rotary_pos_emb_v2.h#L24
    AbiSignatureTemplate(
        abi_id="aclnnApplyRotaryPosEmbV2",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("ApplyRotaryPosEmbV2", "npu_apply_rotary_pos_emb_v2"),
        inputs=(
            _slot("input", "query_ref", "queryRef"),
            _slot("input", "key_ref", "keyRef"),
            _slot("input", "cos", "cos"),
            _slot("input", "sin", "sin"),
        ),
        attrs=(
            AbiAttrTemplate("layout", "int", required=True),
            AbiAttrTemplate("rotary_mode", "str", required=True),
        ),
    ),
    # ops-transformer:attention/scatter_pa_kv_cache/op_host/op_api/aclnn_scatter_pa_kv_cache.h#L19
    AbiSignatureTemplate(
        abi_id="aclnnScatterPaKvCache",
        family="cache_store",
        ecosystem="cann_aclnn",
        aliases=("ScatterPaKvCache",),
        inputs=(
            _slot("input", "key", "key"),
            _slot("input", "key_cache", "keyCacheRef", "kv_cache"),
            _slot("input", "slot_mapping", "slotMapping", "index"),
            _slot("input", "value", "value"),
            _slot("input", "value_cache", "valueCacheRef", "kv_cache"),
            _slot(
                "input",
                "compress_lens",
                "compressLensOptional",
                "seq_lens",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "compress_seq_offset",
                "compressSeqOffsetOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "seq_lens",
                "seqLensOptional",
                "seq_lens",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("cache_mode", "str"),
            AbiAttrTemplate("scatter_mode", "str"),
            AbiAttrTemplate("strides", "int_array"),
            AbiAttrTemplate("offsets", "int_array"),
        ),
    ),
    # ops-transformer:attention/kv_compress_epilog/op_host/op_api/aclnn_kv_compress_epilog.h#L39
    AbiSignatureTemplate(
        abi_id="aclnnKvCompressEpilog",
        family="cache_store",
        ecosystem="cann_aclnn",
        aliases=("KvCompressEpilog",),
        inputs=(
            _slot("input", "cache", "cacheRef", "kv_cache"),
            _slot("input", "x", "x"),
            _slot("input", "slot_mapping", "slotMapping", "index"),
        ),
        attrs=(
            AbiAttrTemplate("quant_group_size", "int", required=True),
            AbiAttrTemplate("quant_mode", "int", required=True),
            AbiAttrTemplate("round_scale", "bool", required=True),
            AbiAttrTemplate("x_scale", "float", required=True),
        ),
    ),
    # ops-transformer:attention/indexer_quant_cache/op_host/op_api/aclnn_indexer_quant_cache.h#L24
    AbiSignatureTemplate(
        abi_id="aclnnIndexerQuantCache",
        family="cache_store",
        ecosystem="cann_aclnn",
        aliases=("IndexerQuantCache",),
        inputs=(
            _slot("input", "cache", "cacheRef", "kv_cache"),
            _slot("input", "cache_scale", "cacheScaleRef", "scale"),
            _slot("input", "x", "x"),
            _slot("input", "slot_mapping", "slotMapping", "index"),
        ),
        attrs=(
            AbiAttrTemplate("quant_mode", "int", required=True),
            AbiAttrTemplate("round_scale", "bool", required=True),
            AbiAttrTemplate("x_scale", "float", required=True),
        ),
    ),
    # ops-transformer:posembedding/kv_rms_norm_rope_cache/docs/aclnnKvRmsNormRopeCacheV2_en.md#L149
    AbiSignatureTemplate(
        abi_id="aclnnKvRmsNormRopeCacheV2",
        family="cache_store",
        ecosystem="cann_aclnn",
        aliases=("KvRmsNormRopeCacheV2",),
        inputs=(
            _slot("input", "kv", "kv"),
            _slot("input", "gamma", "gamma", "weight"),
            _slot("input", "cos", "cos"),
            _slot("input", "sin", "sin"),
            _slot("input", "index", "index", "index"),
            _slot("input", "k_cache", "kCacheRef", "kv_cache"),
            _slot("input", "ckv_cache", "ckvCacheRef", "kv_cache"),
            _slot(
                "input",
                "k_rope_scale",
                "kRopeScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "ckv_scale",
                "cKvScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "k_rope_offset",
                "kRopeOffsetOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "ckv_offset",
                "cKvOffsetOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot("input", "v", "vOptional", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _slot("output", "k_rope_out", "kRopeOut"),
            _slot("output", "ckv_out", "cKvOut"),
        ),
        attrs=(
            AbiAttrTemplate("epsilon", "float", required=True),
            AbiAttrTemplate("cache_mode", "str"),
            AbiAttrTemplate("is_output_kv", "bool", required=True),
        ),
    ),
    # ops-nn:quant/dequant_swiglu_quant/docs/aclnnDequantSwigluQuant_en.md#L50
    AbiSignatureTemplate(
        abi_id="aclnnDequantSwigluQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DequantSwigluQuant",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "weight_scale",
                "weightScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "activation_scale",
                "activationScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot("input", "bias", "biasOptional", optional=True, undefined_means_null=True),
            _slot(
                "input",
                "quant_scale",
                "quantScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "quant_offset",
                "quantOffsetOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "group_index",
                "groupIndexOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "scale", "scaleOut", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("activate_left", "bool", required=True),
            AbiAttrTemplate("quant_mode", "str"),
        ),
    ),
    # ops-nn:quant/dequant_situ_quant/op_host/op_api/aclnn_dequant_situ_quant.h#L55
    AbiSignatureTemplate(
        abi_id="aclnnDequantSituQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DequantSituQuant",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "weight_scale",
                "weightScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "activation_scale",
                "activationScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot("input", "bias", "biasOptional", optional=True, undefined_means_null=True),
            _slot(
                "input",
                "quant_scale",
                "quantScaleOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "quant_offset",
                "quantOffsetOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "group_index",
                "groupIndexOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "y_scale", "yScaleOut", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("beta", "float", required=True),
            AbiAttrTemplate("linear_beta", "float", required=True),
            AbiAttrTemplate("activate_left", "bool", required=True),
            AbiAttrTemplate("quant_type", "str"),
        ),
    ),
    # ops-nn:activation/clipped_swiglu/docs/aclnnClippedSwiglu_en.md#L97
    AbiSignatureTemplate(
        abi_id="aclnnClippedSwiglu",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("ClippedSwiglu",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "group_index",
                "groupIndexOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(_slot("output", "out", "out"),),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("alpha", "float", required=True),
            AbiAttrTemplate("limit", "float", required=True),
            AbiAttrTemplate("bias", "float", required=True),
            AbiAttrTemplate("interleaved", "bool", required=True),
        ),
    ),
    # ops-transformer:posembedding/inplace_partial_rotary_mul/op_host/op_api/aclnn_inplace_partial_rotary_mul.h#L39
    AbiSignatureTemplate(
        abi_id="aclnnInplacePartialRotaryMul",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("InplacePartialRotaryMul",),
        inputs=(
            _slot("input", "x_ref", "xRef"),
            _slot("input", "cos", "cos"),
            _slot("input", "sin", "sin"),
        ),
        attrs=(
            AbiAttrTemplate("rotary_mode", "int", required=True),
            AbiAttrTemplate("partial_slice", "int_array", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="rotary_mode",
                value=1,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/device/device_op.py#L231",
                notes="The binding maps interleave to 1 (vllm-ascend:csrc/torch_binding.cpp#L1784).",
            ),
        ),
        notes="Uses the published ops-transformer ABI. The vllm-ascend binding also passes a negate_sin extension.",
    ),
    # ops-nn:quant/dynamic_quant_v2/op_host/op_api/aclnn_dynamic_quant_v2.h#L23
    AbiSignatureTemplate(
        abi_id="aclnnDynamicQuantV2",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DynamicQuantV2",),
        inputs=(
            _slot("input", "x", "x"),
            _slot(
                "input",
                "smooth_scales",
                "smoothScalesOptional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "group_index",
                "groupIndexOptional",
                "index",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        outputs=(
            _slot("output", "y", "yOut"),
            _slot("output", "scale", "scaleOut", "scale"),
            _slot("output", "offset", "offsetOut", "scale"),
        ),
        attrs=(AbiAttrTemplate("dst_type", "int", required=True),),
    ),
    # ops-nn:norm/add_rms_norm_dynamic_quant/op_host/op_api/aclnn_add_rms_norm_dynamic_quant_v2.h#L77
    AbiSignatureTemplate(
        abi_id="aclnnAddRmsNormDynamicQuantV2",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("AddRmsNormDynamicQuantV2",),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma", "weight"),
            _slot(
                "input",
                "smooth_scale1",
                "smoothScale1Optional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "input",
                "smooth_scale2",
                "smoothScale2Optional",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _slot("input", "beta", "betaOptional", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _slot("output", "y1_out", "y1Out"),
            _slot("output", "y2_out", "y2Out"),
            _slot("output", "x_out", "xOut"),
            _slot("output", "scale1_out", "scale1Out", "scale"),
            _slot("output", "scale2_out", "scale2Out", "scale"),
        ),
        attrs=(AbiAttrTemplate("epsilon", "float", required=True),),
        notes="The optional native outputMask is an aclBoolArray, which AbiAttrKind cannot express.",
    ),
    # ops-math:math/cast/op_api/aclnn_cast.h#L40
    AbiSignatureTemplate(
        abi_id="aclnnCast",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Cast",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("dtype", "int", required=True),),
    ),
    # ops-nn:activation/swish/op_api/aclnn_silu.h#L33
    AbiSignatureTemplate(
        abi_id="aclnnSilu",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Silu",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnReshapeAndCache",
        family="cache_store",
        ecosystem="cann_aclnn",
        aliases=("_npu_reshape_and_cache",),
        inputs=(
            _slot("input", "key", "key"),
            _slot("input", "value", "value"),
            _slot("input", "key_cache", "key_cache", "kv_cache"),
            _slot("input", "value_cache", "value_cache", "kv_cache"),
            _slot("input", "slot_indices", "slot_indices", "index"),
        ),
        notes="Trace identity uses the vllm-ascend _npu_reshape_and_cache projection (vllm-ascend:vllm_ascend/device/device_op.py#L2206). The native ACLNN declaration was unavailable.",
    ),
    # ops-nn:norm/layer_norm_v4/op_host/op_api/aclnn_layer_norm.h#L25
    AbiSignatureTemplate(
        abi_id="aclnnLayerNorm",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("LayerNorm",),
        inputs=(
            _slot("input", "input", "input"),
            _slot(
                "input",
                "weight",
                "weightOptional",
                "weight",
                optional=True,
                undefined_means_null=True,
            ),
            _slot("input", "bias", "biasOptional", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _slot("output", "out", "out"),
            _slot(
                "output",
                "mean_out",
                "meanOutOptional",
                "workspace",
                optional=True,
                undefined_means_null=True,
            ),
            _slot(
                "output",
                "rstd_out",
                "rstdOutOptional",
                "workspace",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("normalized_shape", "int_array", required=True),
            AbiAttrTemplate("eps", "float", required=True),
        ),
    ),
    # ops-nn:norm/add_layer_norm/docs/aclnnAddLayerNorm_en.md#L50
    AbiSignatureTemplate(
        abi_id="aclnnAddLayerNorm",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("AddLayerNorm",),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma", "weight"),
            _slot("input", "beta", "beta"),
            _slot("input", "bias", "biasOptional", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _slot("output", "y_out", "yOut"),
            _slot("output", "mean_out", "meanOut", "workspace"),
            _slot("output", "rstd_out", "rstdOut", "workspace"),
            _slot("output", "x_out", "xOut"),
        ),
        attrs=(
            AbiAttrTemplate("epsilon", "float", required=True),
            AbiAttrTemplate("additional_output", "bool", required=True),
        ),
    ),
    # ops-nn:activation/ge_glu_v2/op_host/op_api/aclnn_geglu.h#L56
    AbiSignatureTemplate(
        abi_id="aclnnGeGlu",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("GeGlu",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(
            _slot("output", "out", "out"),
            _slot("output", "out_gelu", "outGelu"),
        ),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("approximate", "int", required=True),
        ),
    ),
    # ops-math:math/add/op_api/aclnn_add.h#L65
    AbiSignatureTemplate(
        abi_id="aclnnAdds",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Adds",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(
            AbiAttrTemplate("other", "float", required=True),
            AbiAttrTemplate("alpha", "float", required=True),
        ),
    ),
    # ops-math:math/sub/op_api/aclnn_sub.h#L64
    AbiSignatureTemplate(
        abi_id="aclnnSubs",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Subs",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(
            AbiAttrTemplate("other", "float", required=True),
            AbiAttrTemplate("alpha", "float", required=True),
        ),
    ),
    # ops-math:math/mul/op_api/aclnn_mul.h#L35
    AbiSignatureTemplate(
        abi_id="aclnnMuls",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Muls",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("other", "float", required=True),),
    ),
    # ops-math:conversion/view_copy/op_api/aclnn_copy.h#L35
    AbiSignatureTemplate(
        abi_id="aclnnInplaceCopy",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("InplaceCopy",),
        inputs=(
            _slot("input", "self_ref", "selfRef"),
            _slot("input", "src", "src"),
        ),
    ),
    # ops-math:conversion/fill/op_api/aclnn_fill_scalar.h#L36
    AbiSignatureTemplate(
        abi_id="aclnnInplaceFillScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("InplaceFillScalar",),
        inputs=(_slot("input", "self_ref", "selfRef"),),
        attrs=(AbiAttrTemplate("value", "float", required=True),),
    ),
    # ops-nn:index/gather_v2/op_api/aclnn_index_select.h#L54
    AbiSignatureTemplate(
        abi_id="aclnnIndexSelect",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("IndexSelect",),
        inputs=(
            _slot("input", "self", "self"),
            _slot("input", "index", "index", "index"),
        ),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("dim", "int", required=True),),
    ),
    # ops-math:math/tile/op_api/aclnn_repeat.h#L24
    AbiSignatureTemplate(
        abi_id="aclnnRepeat",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Repeat",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("repeats", "int_array", required=True),),
    ),
    # ops-math:math/greater/op_api/aclnn_gt_scalar.h#L36
    AbiSignatureTemplate(
        abi_id="aclnnGtScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("GtScalar",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("other", "float", required=True),),
    ),
    # ops-math:math/greater_equal/op_api/aclnn_ge_scalar.h#L41
    AbiSignatureTemplate(
        abi_id="aclnnGeScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("GeScalar",),
        inputs=(_slot("input", "self", "self"),),
        outputs=(_slot("output", "out", "out"),),
        attrs=(AbiAttrTemplate("other", "float", required=True),),
    ),
    # ops-nn:norm/add_rms_norm_dynamic_mx_quant/op_host/op_api/aclnn_add_rms_norm_dynamic_mx_quant.h#L74
    AbiSignatureTemplate(
        abi_id="aclnnAddRmsNormDynamicMxQuant",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=(),
        inputs=(
            _slot("input", "x1", "x1"),
            _slot("input", "x2", "x2"),
            _slot("input", "gamma", "gamma", "weight"),
            _slot("input", "beta", "beta", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _slot("output", "y_out", "yOut"),
            _slot("output", "x_out", "xOut"),
            _slot("output", "mxscale", "mxscaleOut", "scale"),
            _slot(
                "output",
                "rstd_out",
                "rstdOut",
                "workspace",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("epsilon", "float", required=True),
            AbiAttrTemplate("scale_alg", "int", required=True),
            AbiAttrTemplate("round_mode", "str", required=True),
            AbiAttrTemplate("dst_type", "int", required=True),
            AbiAttrTemplate("output_rstd", "bool", required=True),
        ),
    ),
)

__all__ = ["TEMPLATES"]
