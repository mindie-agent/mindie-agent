# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN matrix multiplication and MoE routing ABI templates.

[Role]
  Describe native signatures and preserve profiler slot projections.

[Invariants]
  Slot tuples retain declaration order. Fixed attributes cite specific calls.

[Timeouts & Locks]
  None.

[Side-Effect Policy]
  Construct immutable templates in memory without runtime I/O.
"""

from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)


def _input(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "input", role, optional, is_list, optional and not is_list)


def _output(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, c_name, "output", role, optional, is_list, optional and not is_list
    )


_MATMUL_INPUTS = (_input("x1", "self"), _input("x2", "mat2", "weight"))
_MATMUL_OUTPUTS = (_output("out", "out"),)
_CUBE_MATH = AbiAttrTemplate("cube_math_type", "int", required=False)
_MATMUL_DERIVED_ATTRS = (
    AbiAttrTemplate("m", "int"),
    AbiAttrTemplate("n", "int"),
    AbiAttrTemplate("k", "int"),
    AbiAttrTemplate("transpose_a", "bool", required=False),
    AbiAttrTemplate("transpose_b", "bool", required=True),
    AbiAttrTemplate("dtype_a", "str"),
    AbiAttrTemplate("dtype_b", "str"),
    AbiAttrTemplate("output_dtype", "str"),
)
_TRANSPOSE_ATTRS = (
    AbiAttrTemplate("transpose_a", "bool", required=False),
    AbiAttrTemplate("transpose_b", "bool", required=True),
)
_BATCH_TRANSPOSE_ATTRS = (
    AbiAttrTemplate("perm_x1", "int_array", required=True),
    AbiAttrTemplate("perm_x2", "int_array", required=True),
    AbiAttrTemplate("perm_y", "int_array", required=True),
    _CUBE_MATH,
    AbiAttrTemplate("batch_split_factor", "int", required=True),
)
_QUANT_V5_INPUTS = (
    _input("x1", "x1"),
    _input("x2", "x2", "weight"),
    _input("x1_scale", "x1Scale", "scale", optional=True),
    _input("x2_scale", "x2Scale", "scale"),
    _input("y_scale", "yScale", "scale", optional=True),
    _input("x1_offset", "x1Offset", "scale", optional=True),
    _input("x2_offset", "x2Offset", "scale", optional=True),
    _input("y_offset", "yOffset", "scale", optional=True),
    _input("bias", "bias", optional=True),
)
_QUANT_V5_ATTRS = (*_TRANSPOSE_ATTRS, AbiAttrTemplate("group_size", "int", required=True))
_GROUPED_LIST_INPUTS = (
    _input("x", "x", is_list=True),
    _input("weight", "weight", "weight", is_list=True),
    _input("bias", "biasOptional", optional=True, is_list=True),
    _input("scale", "scaleOptional", "scale", optional=True, is_list=True),
    _input("offset", "offsetOptional", "scale", optional=True, is_list=True),
    _input("antiquant_scale", "antiquantScaleOptional", "scale", optional=True, is_list=True),
    _input("antiquant_offset", "antiquantOffsetOptional", "scale", optional=True, is_list=True),
)
_SWIGLU_V2_INPUTS = (
    _input("x", "x"),
    _input("weight", "weight", "weight", is_list=True),
    _input("weight_scale", "weightScale", "scale", is_list=True),
    _input("weight_assist_matrix", "weightAssistMatrix", "weight", optional=True, is_list=True),
    _input("bias", "bias", optional=True),
    _input("x_scale", "xScale", "scale"),
    _input("smooth_scale", "smoothScale", "scale", optional=True),
    _input("group_list", "groupList", "group_list"),
)
_SWIGLU_V2_OUTPUTS = (
    _output("output", "output"),
    _output("output_scale", "outputScale", "scale"),
)
_SWIGLU_V2_ATTRS = (
    AbiAttrTemplate("dequant_mode", "int", required=True),
    AbiAttrTemplate("dequant_dtype", "int", required=True),
    AbiAttrTemplate("quant_mode", "int", required=True),
    AbiAttrTemplate("group_list_type", "int", required=True),
    AbiAttrTemplate("tuning_config", "int_array"),
)
_ROUTING_INPUTS = (_input("x", "x"), _input("expert_idx", "expertIdx", "index"))
_ROUTING_OUTPUTS = (
    _output("expanded_x_out", "expandedXOut"),
    _output("expanded_row_idx_out", "expandedRowIdxOut", "index"),
    _output(
        "expert_tokens_count_or_cumsum_out",
        "expertTokensCountOrCumsumOutOptional",
        "workspace",
        optional=True,
    ),
    _output(
        "expert_tokens_before_capacity_out",
        "expertTokensBeforeCapacityOutOptional",
        "workspace",
        optional=True,
    ),
)
_ROUTING_ATTRS = (
    AbiAttrTemplate("active_num", "int"),
    AbiAttrTemplate("expert_capacity", "int"),
    AbiAttrTemplate("expert_num", "int"),
    AbiAttrTemplate("drop_pad_mode", "int"),
    AbiAttrTemplate("expert_tokens_count_or_cumsum_flag", "int"),
    AbiAttrTemplate("expert_tokens_before_capacity_flag", "bool"),
)


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="aclnnMatmul",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("Matmul", "MatMul", "MatMulV2", "MatMulV3", "Mm", "aclnnMm", "torch.matmul", "aclnnMatmulWeightNz"),
        inputs=_MATMUL_INPUTS,
        outputs=_MATMUL_OUTPUTS,
        attrs=(*_MATMUL_DERIVED_ATTRS, _CUBE_MATH),
        notes=(
            "ops-nn:matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.h#L25. "
            "ops-nn:matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp#L308 checks that a nonempty "
            "call's output view has the contraction's element count."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTransposeBatchMatMul",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("TransposeBatchMatMul", "aclnnTransposeBatchMatMulWeightNz"),
        inputs=(
            _input("x1", "x1"),
            _input("x2", "x2", "weight"),
            _input("bias", "bias", optional=True),
            _input("scale", "scale", "scale", optional=True),
        ),
        outputs=_MATMUL_OUTPUTS,
        attrs=_BATCH_TRANSPOSE_ATTRS,
        notes="ops-nn:matmul/transpose_batch_mat_mul/op_api/aclnn_transpose_batch_mat_mul.h#L39",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnQuantMatmulV4",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("QuantBatchMatmulV4",),
        inputs=(
            _input("x1", "x1"),
            _input("x2", "x2", "weight"),
            _input("scale", "scale", "scale"),
            _input("offset", "offset", "scale", optional=True),
            _input("pertoken_scale", "pertokenScaleOptional", "scale", optional=True),
            _input("bias", "bias", optional=True),
        ),
        outputs=_MATMUL_OUTPUTS,
        attrs=(
            *_MATMUL_DERIVED_ATTRS,
            AbiAttrTemplate("quant_mode", "str", required=True),
            AbiAttrTemplate("group_size", "int"),
            AbiAttrTemplate("has_bias", "bool"),
            AbiAttrTemplate("has_offset", "bool"),
        ),
        notes="ops-nn:matmul/quant_batch_matmul_v3/op_api/aclnn_quant_matmul_v4.h#L42",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnQuantMatmulV5",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("aclnnQuantMatmulWeightNz",),
        inputs=_QUANT_V5_INPUTS,
        outputs=_MATMUL_OUTPUTS,
        attrs=_QUANT_V5_ATTRS,
        notes="ops-nn:matmul/quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.h#L43",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnWeightQuantBatchMatmulV2",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("WeightQuantBatchMatmulV2",),
        inputs=(
            _input("x", "x"),
            _input("weight", "weight", "weight"),
            _input("antiquant_scale", "antiquantScale", "scale"),
            _input("antiquant_offset", "antiquantOffsetOptional", "scale", optional=True),
            _input("quant_scale", "quantScaleOptional", "scale", optional=True),
            _input("quant_offset", "quantOffsetOptional", "scale", optional=True),
            _input("bias", "biasOptional", optional=True),
        ),
        outputs=(_output("y", "y"),),
        attrs=(AbiAttrTemplate("antiquant_group_size", "int", required=True),),
        notes=(
            "ops-nn:matmul/weight_quant_batch_matmul_v2/op_host/op_api/"
            "aclnn_weight_quant_batch_matmul_v2.h#L38. "
            "The INT4 per-group call keeps activations floating-point and supplies antiquantScale separately."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFusedMatmul",
        family="matrix",
        ecosystem="cann_aclnn",
        inputs=(
            _input("x1", "x1"),
            _input("x2", "x2", "weight"),
            _input("bias", "bias", optional=True),
            _input("x3", "x3", optional=True),
        ),
        outputs=(_output("y", "y"),),
        attrs=(AbiAttrTemplate("fused_op_type", "str", required=True), _CUBE_MATH),
        notes="ops-nn:matmul/fused_mat_mul/op_host/op_api/aclnn_fused_matmul.h#L26",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGroupedMatmul",
        family="grouped_moe",
        ecosystem="cann_aclnn",
        aliases=("GroupedMatmul",),
        inputs=_GROUPED_LIST_INPUTS,
        outputs=(_output("y", "y", is_list=True),),
        attrs=(
            AbiAttrTemplate("group_list", "int_array"),
            AbiAttrTemplate("split_item", "int", required=True),
        ),
        notes="ops-transformer:gmm/grouped_matmul/op_api/aclnn_grouped_matmul.h#L49",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGroupedMatmulV4",
        family="grouped_moe",
        ecosystem="cann_aclnn",
        aliases=("GroupedMatmulV4", "npu_grouped_matmul"),
        inputs=(
            *_GROUPED_LIST_INPUTS,
            _input(
                "per_token_scale", "perTokenScaleOptional", "scale", optional=True, is_list=True
            ),
            _input("group_list", "groupListOptional", "group_list", optional=True),
            _input("activation_input", "activationInputOptional", optional=True, is_list=True),
            _input(
                "activation_quant_scale",
                "activationQuantScaleOptional",
                "scale",
                optional=True,
                is_list=True,
            ),
            _input(
                "activation_quant_offset",
                "activationQuantOffsetOptional",
                "scale",
                optional=True,
                is_list=True,
            ),
        ),
        outputs=(
            _output("out", "out", is_list=True),
            _output(
                "activation_feature_out",
                "activationFeatureOutOptional",
                optional=True,
                is_list=True,
            ),
            _output(
                "dyn_quant_scale_out",
                "dynQuantScaleOutOptional",
                "scale",
                optional=True,
                is_list=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("split_item", "int", required=True),
            AbiAttrTemplate("group_type", "int", required=True),
            AbiAttrTemplate("group_list_type", "int", required=True),
            AbiAttrTemplate("act_type", "int", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "split_item",
                2,
                "int",
                "vllm-ascend:vllm_ascend/ops/fused_moe/routed_experts.py#L235",
                notes="Routed-expert gate/up projection.",
            ),
            CallsiteFixedAttr(
                "vllm-ascend",
                "group_type",
                0,
                "int",
                "vllm-ascend:vllm_ascend/ops/fused_moe/routed_experts.py#L237",
                notes="Routed-expert gate/up projection.",
            ),
            CallsiteFixedAttr(
                "vllm-ascend",
                "group_list_type",
                1,
                "int",
                "vllm-ascend:vllm_ascend/quantization/methods/w4a8/w4a8.py#L704",
                notes="Single-group A8W4 linear path.",
            ),
        ),
        notes="ops-transformer:gmm/grouped_matmul/op_api/aclnn_grouped_matmul_v4.h#L78",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGroupedMatmulSwigluQuant",
        family="grouped_moe",
        ecosystem="cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("weight", "weight", "weight"),
            _input("bias", "bias", optional=True),
            _input("offset", "offset", "scale", optional=True),
            _input("weight_scale", "weightScale", "scale"),
            _input("x_scale", "xScale", "scale"),
            _input("group_list", "groupList", "group_list"),
        ),
        outputs=(
            *_SWIGLU_V2_OUTPUTS,
            _output("output_offset", "outputOffset", "scale", optional=True),
        ),
        attrs=(AbiAttrTemplate("limited", "float", required=True),),
        notes=(
            "Profiler-pinned vllm-ascend declaration. "
            "vllm-ascend:csrc/gmm/grouped_matmul_swiglu_quant/op_host/op_api/"
            "aclnn_grouped_matmul_swiglu_quant.h#L37"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGroupedMatmulSwigluQuantV2",
        family="grouped_moe",
        ecosystem="cann_aclnn",
        aliases=("aclnnGroupedMatmulSwigluQuantWeightNzV2",),
        inputs=_SWIGLU_V2_INPUTS,
        outputs=_SWIGLU_V2_OUTPUTS,
        attrs=_SWIGLU_V2_ATTRS,
        notes=(
            "CANN declarations for ND and NZ weights. "
            "ops-transformer:gmm/grouped_matmul_swiglu_quant_v2/op_api/"
            "aclnn_grouped_matmul_swiglu_quant_v2.h#L50"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MoeInitRoutingV2",
        family="moe_routing",
        ecosystem="cann_aclnn",
        aliases=("npu_moe_init_routing_v2", "aclnnMoeInitRoutingV2"),
        inputs=_ROUTING_INPUTS,
        outputs=_ROUTING_OUTPUTS,
        attrs=_ROUTING_ATTRS,
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "drop_pad_mode",
                0,
                "int",
                "vllm-ascend:vllm_ascend/_310p/fused_moe/token_dispatcher.py#L71",
                notes="Explicit torch_npu.npu_moe_init_routing_v2 wrapper argument.",
            ),
        ),
        notes="ops-transformer:moe/moe_init_routing_v2/op_host/op_api/aclnn_moe_init_routing_v2.h#L42",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeInitRoutingV3",
        family="moe_routing",
        ecosystem="cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("expert_idx", "expertIdx", "index"),
            _input("scale", "scaleOptional", "scale", optional=True),
            _input("offset", "offsetOptional", "index", optional=True),
        ),
        outputs=(
            _output("expanded_x", "expandedXOut"),
            _output("expanded_row_idx", "expandedRowIdxOut", "index"),
            _output("expert_tokens_count_or_cumsum", "expertTokensCountOrCumsumOut", "index", optional=True),
            _output("expanded_scale", "expandedScaleOut", "scale", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("active_num", "int"),
            AbiAttrTemplate("expert_capacity", "int"),
            AbiAttrTemplate("expert_num", "int"),
            AbiAttrTemplate("drop_pad_mode", "int"),
            AbiAttrTemplate("expert_tokens_num_type", "int"),
            AbiAttrTemplate("expert_tokens_num_flag", "bool"),
            AbiAttrTemplate("quant_mode", "int"),
            AbiAttrTemplate("active_expert_range", "int_array"),
            AbiAttrTemplate("row_idx_type", "int"),
        ),
        notes="ops-transformer:moe/moe_init_routing_v3/op_host/op_api/aclnn_moe_init_routing_v3.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeInitRoutingQuantV2",
        family="moe_routing",
        ecosystem="cann_aclnn",
        inputs=(
            *_ROUTING_INPUTS,
            _input("scale", "scaleOptional", "scale", optional=True),
            _input("offset", "offsetOptional", "scale", optional=True),
        ),
        outputs=(
            *_ROUTING_OUTPUTS,
            _output(
                "dynamic_quant_scale_out", "dynamicQuantScaleOutOptional", "scale", optional=True
            ),
        ),
        attrs=(*_ROUTING_ATTRS, AbiAttrTemplate("quant_mode", "int", required=True)),
        notes="ops-transformer:moe/moe_init_routing_quant_v2/docs/aclnnMoeInitRoutingQuantV2_en.md#L106",
    ),
    AbiSignatureTemplate(
        abi_id="MoeFinalizeRoutingV2",
        family="moe_routing",
        ecosystem="cann_aclnn",
        aliases=("aclnnMoeFinalizeRoutingV2",),
        inputs=(
            _input("expanded_x", "expandedX"),
            _input("expanded_row_idx", "expandedRowIdx", "index"),
            _input("x1", "x1Optional", optional=True),
            _input("x2", "x2Optional", optional=True),
            _input("bias", "biasOptional", optional=True),
            _input("scales", "scalesOptional", "scale", optional=True),
            _input("expert_idx", "expertIdxOptional", "index", optional=True),
        ),
        outputs=_MATMUL_OUTPUTS,
        attrs=(AbiAttrTemplate("drop_pad_mode", "int", required=True),),
        notes=(
            "ops-transformer:moe/moe_finalize_routing_v2/op_host/op_api/"
            "aclnn_moe_finalize_routing_v2.h#L24"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeGatingTopK",
        family="moe_routing",
        ecosystem="cann_aclnn",
        inputs=(_input("x", "x"), _input("bias", "biasOptional", optional=True)),
        outputs=(
            _output("y", "yOut"),
            _output("expert_idx", "expertIdxOut", "index"),
            _output("out", "outOut", "workspace"),
        ),
        attrs=(
            AbiAttrTemplate("top_k", "int", required=True),
            AbiAttrTemplate("k_group", "int", required=True),
            AbiAttrTemplate("group_count", "int", required=True),
            AbiAttrTemplate("group_select_mode", "int", required=True),
            AbiAttrTemplate("renorm", "int", required=True),
            AbiAttrTemplate("norm_type", "int", required=True),
            AbiAttrTemplate("out_flag", "bool", required=True),
            AbiAttrTemplate("routed_scaling_factor", "float", required=True),
            AbiAttrTemplate("eps", "float", required=True),
        ),
        notes="ops-transformer:moe/moe_gating_top_k/op_host/op_api/aclnn_moe_gating_top_k.h#L24",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeGatingTopKSoftmaxV2",
        family="moe_routing",
        ecosystem="cann_aclnn",
        inputs=(_input("x", "x"), _input("finished", "finishedOptional", optional=True)),
        outputs=(
            _output("y", "yOut"),
            _output("expert_idx", "expertIdxOut", "index"),
            _output("out", "softmaxResultOutOptional", "workspace", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("top_k", "int", required=True),
            AbiAttrTemplate("renorm", "int", required=True),
            AbiAttrTemplate("output_softmax_result_flag", "bool", required=True),
        ),
        notes=(
            "ops-transformer:moe/moe_gating_top_k_softmax_v2/docs/"
            "aclnnMoeGatingTopKSoftmaxV2_en.md#L56"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeTokenPermute",
        family="moe_routing",
        ecosystem="cann_aclnn",
        aliases=("MoeTokenPermute",),
        inputs=(_input("tokens", "tokens"), _input("indices", "indices", "index")),
        outputs=(
            _output("permuted_tokens", "permuteTokensOut"),
            _output("sorted_indices", "sortedIndicesOut", "index"),
        ),
        attrs=(
            AbiAttrTemplate("num_out_tokens", "int", required=True),
            AbiAttrTemplate("padded_mode", "bool", required=True),
        ),
        notes="ops-transformer:moe/moe_token_permute/op_host/op_api/aclnn_moe_token_permute.h#L24",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMoeTokenUnpermute",
        family="moe_routing",
        ecosystem="cann_aclnn",
        aliases=("MoeTokenUnpermute",),
        inputs=(
            _input("permuted_tokens", "permutedTokens"),
            _input("sorted_indices", "sortedIndices", "index"),
            _input("probs", "probsOptional", "scale", optional=True),
        ),
        outputs=(_output("unpermuted_tokens", "out"),),
        attrs=(
            AbiAttrTemplate("padded_mode", "bool", required=True),
            AbiAttrTemplate("restore_shape", "int_array"),
        ),
        notes="ops-transformer:moe/moe_token_unpermute/op_host/op_api/aclnn_moe_token_unpermute.h#L29",
    ),
)

__all__ = ["TEMPLATES"]
