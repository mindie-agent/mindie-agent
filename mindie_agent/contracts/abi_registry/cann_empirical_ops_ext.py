# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-grounded ABI signatures for captured CANN operators.

[Role]
  Map ACLNN entry points and observed trace aliases to their workspace signatures.

[Invariants]
  Tensor slots follow public parameter order. Mutable references occupy input
  slots. Trace-only intermediates do not extend the public ABI.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Assemble immutable templates in memory without runtime I/O.
"""

from __future__ import annotations

from ..abi_signature_types import (
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
)

__all__ = ["TEMPLATES"]


def _in(
    name: str,
    c_name: str = "",
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        c_name or name,
        "input",
        role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=optional,
    )


def _out(
    name: str,
    c_name: str = "",
    role: str = "activation",
    *,
    optional: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        c_name or name,
        "output",
        role,
        optional=optional,
        undefined_means_null=optional,
    )


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="aclnnArgMax",
        family="reduction",
        ecosystem="cann_aclnn",
        aliases=("ArgMaxV2",),
        inputs=(_in("self"),),
        outputs=(_out("out", role="indices"),),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("keepdim", "bool", required=True),
        ),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "math/arg_max_v2/op_api/"
            "aclnn_argmax.h#L47"
            ". ArgMaxV2 can consume a materialized axis tensor."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnEmbedding",
        family="embedding",
        ecosystem="cann_aclnn",
        aliases=("Embedding",),
        inputs=(_in("weight", role="weight"), _in("indices", role="indices")),
        outputs=(_out("out"),),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/embedding/op_api/"
            "aclnn_embedding.h#L49"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnIndexPutImpl",
        family="indexing",
        ecosystem="cann_aclnn",
        aliases=("IndexPutV2",),
        inputs=(
            _in("self_ref", "selfRef"),
            _in("indices", role="indices", is_list=True),
            _in("values"),
        ),
        attrs=(
            AbiAttrTemplate("accumulate", "bool", required=True),
            AbiAttrTemplate("unsafe", "bool", required=True),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/index_put_v2/op_api/"
            "aclnn_index_put_impl.h#L33"
            ". Mutates selfRef."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnStack",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Pack",),
        inputs=(_in("tensors", is_list=True),),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("dim", "int", required=True),),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "conversion/pack/op_api/"
            "aclnn_stack.h#L24"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTanh",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Tanh",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:math/tanh/op_api/aclnn_tanh.h#L50"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnNeScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("NotEqual",),
        inputs=(_in("self"),),
        outputs=(_out("out", role="mask"),),
        attrs=(AbiAttrTemplate("other", "float", required=True),),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "math/not_equal/op_api/"
            "aclnn_ne_scalar.h#L36"
            ". NotEqual is the observed scalar lowering."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRepeatInterleave",
        family="indexing",
        ecosystem="cann_aclnn",
        aliases=("RepeatInterleave",),
        inputs=(_in("self"), _in("repeats", role="counts")),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("output_size", "int", required=True),),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/repeat_interleave/op_api/"
            "aclnn_repeat_interleave.h#L41"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnHistc",
        family="reduction",
        ecosystem="cann_aclnn",
        aliases=("HistogramV2",),
        inputs=(_in("self"),),
        outputs=(_out("out", role="counts"),),
        attrs=(
            AbiAttrTemplate("bins", "int", required=True),
            AbiAttrTemplate("min", "float", required=True),
            AbiAttrTemplate("max", "float", required=True),
        ),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "math/histogram_v2/op_api/"
            "aclnn_histc.h#L34"
            ". HistogramV2 consumes materialized bounds. MemSet is an initialization task."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceScatter",
        family="indexing",
        ecosystem="cann_aclnn",
        aliases=("ScatterElementsV2",),
        inputs=(_in("self_ref", "selfRef"), _in("index", role="indices"), _in("src")),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("reduce", "int", required=True),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/scatter_elements_v2/op_api/"
            "aclnn_scatter.h#L138"
            ". Mutates selfRef."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceScatterValue",
        family="indexing",
        ecosystem="cann_aclnn",
        inputs=(_in("self_ref", "selfRef"), _in("index", role="indices")),
        attrs=(
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("value", "float", required=True),
            AbiAttrTemplate("reduce", "int", required=True),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/scatter_elements_v2/op_api/"
            "aclnn_scatter.h#L177"
            ". Mutates selfRef. The captured scatter kernels consume a materialized value."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceIndexCopy",
        family="indexing",
        ecosystem="cann_aclnn",
        aliases=("ScatterUpdate",),
        inputs=(_in("self_ref", "selfRef"), _in("index", role="indices"), _in("source")),
        attrs=(AbiAttrTemplate("dim", "int", required=True),),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/scatter_update/op_api/"
            "aclnn_index_copy.h#L79"
            ". Mutates selfRef."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnBatchMatMul",
        family="matrix",
        ecosystem="cann_aclnn",
        aliases=("BatchMatMulV2",),
        inputs=(_in("self"), _in("mat2")),
        outputs=(_out("out"),),
        attrs=(AbiAttrTemplate("cube_math_type", "int", required=True),),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "matmul/batch_mat_mul_v3/op_host/op_api/"
            "aclnn_batch_matmul.h#L24"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnLayerNormWithImplMode",
        family="norm",
        ecosystem="cann_aclnn",
        aliases=("LayerNormV3", "LayerNormV4"),
        inputs=(
            _in("input"),
            _in("weight", "weightOptional", "weight", optional=True),
            _in("bias", "biasOptional", "bias", optional=True),
        ),
        outputs=(
            _out("out"),
            _out("mean_out", "meanOutOptional", "statistics", optional=True),
            _out("rstd_out", "rstdOutOptional", "statistics", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("normalized_shape", "int_array", required=True),
            AbiAttrTemplate("eps", "float", required=True),
            AbiAttrTemplate("impl_mode", "int", required=True),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "norm/layer_norm_v4/op_host/op_api/"
            "aclnn_layer_norm.h#L35"
            ". LayerNormV4 can consume a materialized normalized shape."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMean",
        family="reduction",
        ecosystem="cann_aclnn",
        aliases=("ReduceMean",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(
            AbiAttrTemplate("dim", "int_array", required=True),
            AbiAttrTemplate("keep_dim", "bool", required=True),
            AbiAttrTemplate("dtype", "int", required=True),
        ),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "math/reduce_mean/op_api/"
            "aclnn_mean.h#L24"
            ". ReduceMean can consume a materialized axes tensor."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnScatterNdUpdate",
        family="indexing",
        ecosystem="cann_aclnn",
        aliases=("ScatterNdUpdate",),
        inputs=(_in("var_ref", "varRef"), _in("indices", role="indices"), _in("updates")),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/scatter_nd_update/op_api/"
            "aclnn_scatter_nd_update.h#L34"
            ". Mutates varRef."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFlashAttentionScoreV4",
        family="attention",
        ecosystem="cann_aclnn",
        inputs=(
            _in("query"),
            _in("key"),
            _in("value"),
            _in("real_shift", "realShiftOptional", "bias", optional=True),
            _in("drop_mask", "dropMaskOptional", "mask", optional=True),
            _in("padding_mask", "paddingMaskOptional", "mask", optional=True),
            _in("atten_mask", "attenMaskOptional", "mask", optional=True),
            _in("query_rope", "queryRopeOptional", "activation", optional=True),
            _in("key_rope", "keyRopeOptional", "activation", optional=True),
            _in("d_scale_q", "dScaleQOptional", "scale", optional=True),
            _in("d_scale_k", "dScaleKOptional", "scale", optional=True),
            _in("d_scale_v", "dScaleVOptional", "scale", optional=True),
            _in("sink", "sinkOptional", "attention_sink", optional=True),
        ),
        outputs=(
            _out("softmax_max_out", "softmaxMaxOut", "workspace"),
            _out("softmax_sum_out", "softmaxSumOut", "workspace"),
            _out("softmax_out", "softmaxOutOut", "workspace", optional=True),
            _out("attention_out", "attentionOutOut"),
        ),
        attrs=(
            AbiAttrTemplate("prefix", "int_array"),
            AbiAttrTemplate("actual_seq_q_len", "int_array"),
            AbiAttrTemplate("actual_seq_kv_len", "int_array"),
            AbiAttrTemplate("q_start_idx", "int_array"),
            AbiAttrTemplate("kv_start_idx", "int_array"),
            AbiAttrTemplate("scale_value", "float", required=True),
            AbiAttrTemplate("keep_prob", "float", required=True),
            AbiAttrTemplate("pre_tokens", "int", required=True),
            AbiAttrTemplate("next_tokens", "int", required=True),
            AbiAttrTemplate("head_num", "int", required=True),
            AbiAttrTemplate("input_layout", "str", required=True),
            AbiAttrTemplate("inner_precise", "int", required=True),
            AbiAttrTemplate("sparse_mode", "int", required=True),
            AbiAttrTemplate("out_dtype", "int", required=True),
            AbiAttrTemplate("pse_type", "int", required=True),
            AbiAttrTemplate("softmax_out_layout", "str"),
            AbiAttrTemplate("seed", "int", required=True),
            AbiAttrTemplate("offset", "int", required=True),
        ),
        notes=(
            "ops-transformer@b377889a417a96696d358aa5e1ffc9fc090236d0:"
            "attention/flash_attention_score/op_api/"
            "aclnn_flash_attention_score.h#L99"
            " and ops-transformer@b377889a417a96696d358aa5e1ffc9fc090236d0:"
            "attention/flash_attention_score/op_api/"
            "aclnn_flash_attention_score.cpp#L1753"
            ". The implementation leaves softmaxOutOut unused and accepts a null softmaxOutLayout."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAsStrided",
        family="view",
        ecosystem="cann_aclnn",
        aliases=("AsStrided",),
        inputs=(
            _in("x", "x"),
            _in("size", "size", "shape", optional=True),
            _in("stride", "stride", "stride", optional=True),
            _in("storage_offset", "storage_offset", "offset", optional=True),
        ),
        outputs=(_out("y", "y"),),
        attrs=(
            AbiAttrTemplate("size", "int_array"),
            AbiAttrTemplate("stride", "int_array"),
            AbiAttrTemplate("storage_offset", "int"),
        ),
        arity_variants=(
            AbiArityVariant(1, 1, ("x",), ("y",), "aclnnAsStrided C API"),
            AbiArityVariant(3, 1, ("x", "size", "stride"), ("y",), "AsStrided AI Core without storage_offset"),
            AbiArityVariant(
                4,
                1,
                ("x", "size", "stride", "storage_offset"),
                ("y",),
                "AsStrided AI Core with materialized shape/stride/offset tensors",
            ),
        ),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "conversion/as_strided/op_api/"
            "aclnn_as_strided.h#L42"
            " and conversion/as_strided/op_graph/as_strided_proto.h#L46."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="IndexCheck",
        family="indexing",
        ecosystem="cann_aclnn",
        inputs=(
            _in("bounds", "bounds", "bounds"),
            _in("indices_list", "indices_list", "indices", is_list=True),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/index_check/op_api/"
            "index_check.h#L29"
            " and index/index_check/op_host/index_check_def.cpp#L27. Read-only bounds-check kernel."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="LinearIndex",
        family="indexing",
        ecosystem="cann_aclnn",
        inputs=(
            _in("indices", "indices", "indices"),
            _in("shape", "shape", "shape"),
        ),
        outputs=(_out("index", "index", "indices"),),
        attrs=(
            AbiAttrTemplate("axis", "int"),
            AbiAttrTemplate("combine", "bool"),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/linear_index/op_api/"
            "linear_index.h#L22"
            " and index/linear_index/op_host/linear_index_def.cpp#L21."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="GatherV2",
        family="indexing",
        ecosystem="cann_aclnn",
        inputs=(
            _in("params", "x"),
            _in("indices", "indices", "indices"),
            _in("axis", "axis", "axis"),
        ),
        outputs=(_out("out", "y"),),
        attrs=(
            AbiAttrTemplate("batch_dims", "int"),
            AbiAttrTemplate("is_preprocessed", "bool"),
        ),
        notes=(
            "ops-nn@4c45d0eaf41dc707178b73330fd058131a73e4bd:"
            "index/gather_v2/op_graph/"
            "gather_v2_proto.h#L61"
        ),
    ),
)
