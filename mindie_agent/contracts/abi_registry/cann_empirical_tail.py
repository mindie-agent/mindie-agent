# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CANN ABI templates for the empirical operator tail.

[Role]
  Describe public workspace signatures and their observed kernel aliases.

[Invariants]
  Tensor slots preserve ABI order. Source citations are pinned to upstream commits.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Immutable template declarations with no runtime I/O.
"""

from __future__ import annotations

from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)

__all__ = ["TEMPLATES"]

_MATH = "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6"
_NN = "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd"
_TRANSFORMER = "ops-transformer@b377889a417a96696d358aa5e1ffc9fc090236d0"
_QUANT_FXRT = (
    "torch_npu@6ddc0b1ab8b756c9c7abc52ab29c0419fe22c278:"
    "fxrt/fxrt/src/ops/ascend/aclnn/aclnn_ascend_quant_v3.cpp#L51-L66"
)


def _in(
    name: str,
    c_name: str | None = None,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        name if c_name is None else c_name,
        "input",
        role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=optional,
    )


def _out(
    name: str,
    c_name: str | None = None,
    role: str = "activation",
    *,
    optional: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        name if c_name is None else c_name,
        "output",
        role,
        optional=optional,
        undefined_means_null=optional,
    )


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="aclnnNeg",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Neg",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes=f"{_MATH}:math/neg/op_api/aclnn_neg.h#L47",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAscendQuantV3",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("AscendQuantV2",),
        inputs=(_in("x"), _in("scale", role="scale"), _in("offset", role="scale", optional=True)),
        outputs=(_out("y"),),
        attrs=(
            AbiAttrTemplate("sqrt_mode", "bool", required=True),
            AbiAttrTemplate("round_mode", "str", required=True),
            AbiAttrTemplate("dst_type", "int", required=True),
            AbiAttrTemplate("axis", "int", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr("torch_npu-fxrt", "sqrt_mode", False, "bool", _QUANT_FXRT),
            CallsiteFixedAttr("torch_npu-fxrt", "round_mode", "round", "str", _QUANT_FXRT),
        ),
        notes=f"{_NN}:quant/ascend_quant_v2/op_api/aclnn_ascend_quant_v3.h#L40-L43",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnPowTensorScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Pows",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("exponent", "float", required=True),),
        notes=(
            f"{_MATH}:math/pow/op_api/aclnn_pow.h#L36-L38. "
            "Pows can materialize the aclScalar exponent as a kernel tensor. "
            f"{_MATH}:math/pow/op_api/aclnn_pow.cpp#L487-L491"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRsqrt",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Rsqrt",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes=f"{_MATH}:math/rsqrt/op_api/aclnn_rsqrt.h#L33-L34",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnBitwiseOrTensor",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("LogicalOr",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        notes=(
            f"{_MATH}:math/bitwise_or/op_api/aclnn_bitwise_or_tensor.h#L76-L78. "
            f"Boolean dispatch: {_MATH}:math/bitwise_or/op_api/aclnn_bitwise_or_tensor.cpp#L154-L158."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTransposeQuantBatchMatMul",
        family="gemm",
        ecosystem="cann_aclnn",
        aliases=("TransposeQuantBatchMatMul",),
        inputs=(
            _in("x1"),
            _in("x2", role="weight"),
            _in("bias", role="bias", optional=True),
            _in("x1_scale", "x1Scale", "scale", optional=True),
            _in("x2_scale", "x2Scale", "scale"),
        ),
        outputs=(_out("out"),),
        attrs=(
            AbiAttrTemplate("dtype", "int", required=True),
            AbiAttrTemplate("group_size", "int", required=True),
            AbiAttrTemplate("perm_x1", "int_array", required=True),
            AbiAttrTemplate("perm_x2", "int_array", required=True),
            AbiAttrTemplate("perm_y", "int_array", required=True),
            AbiAttrTemplate("batch_split_factor", "int", required=True),
        ),
        notes=(
            f"{_NN}:matmul/transpose_quant_batch_mat_mul/op_api/"
            "aclnn_transpose_quant_batch_mat_mul.h#L41-L44. "
            "The pinned implementation requires null bias and allows null x1Scale in HIFP8 mode."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceUniform",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("StatelessRandomUniformV2", "DSARandomUniform"),
        inputs=(_in("self_ref", "selfRef"),),
        outputs=(_out("self_ref", "selfRef"),),
        attrs=(
            AbiAttrTemplate("from", "float", required=True),
            AbiAttrTemplate("to", "float", required=True),
            AbiAttrTemplate("seed", "int", required=True),
            AbiAttrTemplate("offset", "int", required=True),
        ),
        notes=(
            f"{_MATH}:random/dsa_random_uniform/op_host/op_api/aclnn_uniform.h#L59-L61. "
            f"Dispatch and writeback: {_MATH}:random/dsa_random_uniform/op_host/op_api/"
            "aclnn_uniform.cpp#L167-L184 and #L239-L277."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMaximum",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Maximum",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        notes=f"{_MATH}:math/maximum/op_api/aclnn_maximum.h#L41-L42",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRotaryPositionEmbeddingV2",
        family="rotary",
        ecosystem="cann_aclnn",
        aliases=("RotaryPositionEmbedding",),
        inputs=(_in("x"), _in("cos"), _in("sin"), _in("rotate", optional=True)),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("mode", "int", required=True),),
        notes=(
            f"{_TRANSFORMER}:posembedding/rotary_position_embedding/op_host/op_api/"
            "aclnn_rotary_position_embedding_v2.h#L43-L46"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSort",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Sort",),
        inputs=(_in("self"),),
        outputs=(_out("values", "valuesOut"), _out("indices", "indicesOut", "index")),
        attrs=(
            AbiAttrTemplate("stable", "bool", required=True),
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("descending", "bool", required=True),
        ),
        notes=f"{_MATH}:math/sort/op_api/aclnn_sort.h#L40-L42",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGelu",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Gelu",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes=f"{_NN}:activation/gelu/op_api/aclnn_gelu.h#L46-L47",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGeluV2",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("x"),),
        outputs=(_out("y"),),
        attrs=(AbiAttrTemplate("approximate", "int", required=True),),
        notes=f"{_NN}:activation/gelu_v2/op_api/aclnn_gelu_v2.h#L47-L48",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAttentionUpdate",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("AttentionUpdate",),
        inputs=(
            _in("lse", role="workspace", is_list=True),
            _in("local_out", "localOut", is_list=True),
        ),
        outputs=(_out("out"), _out("lse_out", "lseOut", "workspace", optional=True)),
        attrs=(AbiAttrTemplate("update_type", "int", required=True),),
        notes=(
            f"{_TRANSFORMER}:attention/attention_update/op_host/op_api/aclnn_attention_update.h#L47-L49. "
            "The implementation requires lseOut for updateType 1 and null for updateType 0. "
            f"{_TRANSFORMER}:attention/attention_update/op_host/op_api/aclnn_attention_update.cpp#L341-L348"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGeTensor",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out", role="mask"),),
        notes=f"{_MATH}:math/greater_equal/op_api/aclnn_ge_tensor.h#L41-L42",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceIndexFill",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("IndexFill",),
        inputs=(_in("self_ref", "selfRef"), _in("index", role="index")),
        outputs=(_out("self_ref", "selfRef"),),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("value", "float", required=True),
        ),
        notes=(
            f"{_NN}:index/index_fill_d/op_api/aclnn_index_fill.h#L39-L41. "
            f"Scalar fill and writeback: {_NN}:index/index_fill_d/op_api/aclnn_index_fill.cpp#L401-L408."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceOne",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("OnesLike",),
        inputs=(_in("self_ref", "selfRef"),),
        outputs=(_out("self_ref", "selfRef"),),
        notes=(
            f"{_MATH}:math/ones_like/op_api/aclnn_ones.h#L25. "
            f"Writeback: {_MATH}:math/ones_like/op_api/aclnn_ones.cpp#L105-L107."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnApplyTopKTopP",
        family="sampling",
        ecosystem="cann_aclnn",
        inputs=(_in("logits"), _in("p", optional=True), _in("k", optional=True)),
        outputs=(_out("out"),),
        notes=(
            f"{_NN}:index/apply_top_k_top_p_with_sorted/op_api/aclnn_apply_top_k_top_p.h#L37-L39. "
            "At least one of p and k must be provided."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAntiMxQuant",
        family="quant",
        ecosystem="cann_aclnn",
        inputs=(_in("x"), _in("mx_scale", "mxscale", "scale")),
        outputs=(_out("y"),),
        attrs=(
            AbiAttrTemplate("axis", "int", required=True),
            AbiAttrTemplate("dst_type", "int", required=True),
        ),
        notes=f"{_NN}:quant/anti_mx_quant/op_api/aclnn_anti_mx_quant.h#L39-L40",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSoftmax",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("dim", "int", required=True),),
        notes=f"{_NN}:activation/softmax_v2/op_api/aclnn_softmax.h#L23-L24",
    ),
)
