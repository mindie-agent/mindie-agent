# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-grounded high-frequency A3+A5 empirical CANN/Triton/AscendC/HCCL operators.

[Role]
  Provide exact C-ABI and kernel-level ``AbiSignatureTemplate`` declarations for
  high-frequency operators empirically observed across 2,187 real A3+A5
  ``kernel_details.csv`` traces, grounded directly in ``ops-math``, ``ops-nn``,
  and ``vllm-ascend`` upstream headers/kernels.

[Invariants]
  * Pure stdlib + relative imports from ``..abi_signature_types``.
  * Every ``abi_id`` and alias is disjoint from ``SIG-01``..``SIG-10`` packs.

[Timeouts & Locks]
  In-memory template tuple only; no waits, timers, or locks.

[Side-Effect Policy]
  No filesystem I/O or global mutation.
"""

from __future__ import annotations

from ..abi_signature_types import (
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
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
        name=name,
        c_name=c_name or name,
        direction="input",
        role=role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=optional and not is_list,
    )


def _out(
    name: str,
    c_name: str = "",
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name=name,
        c_name=c_name or name,
        direction="output",
        role=role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=optional and not is_list,
    )


def _attr(name: str, kind: str = "int", *, required: bool = False) -> AbiAttrTemplate:
    return AbiAttrTemplate(name=name, value_kind=kind, required=required)  # type: ignore[arg-type]


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    # --- High-frequency ops-math / ops-nn CANN operators ---
    AbiSignatureTemplate(
        abi_id="aclnnMul",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Mul",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        notes="ops-math:math/mul/op_api/aclnn_mul.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAdd",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Add",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        attrs=(_attr("alpha", "float"),),
        notes="ops-math:math/add/op_api/aclnn_add.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSub",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Sub",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        attrs=(_attr("alpha", "float"),),
        notes="ops-math:math/sub/op_api/aclnn_sub.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnDiv",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("RealDiv", "Div"),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        notes="ops-math:math/div/op_api/aclnn_div.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSigmoid",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Sigmoid",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes="ops-nn:activation/sigmoid/op_api/aclnn_sigmoid.h#L33",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnReduceSum",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("ReduceSum",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("dims", "int_array"), _attr("keep_dims", "bool"), _attr("dtype")),
        notes="ops-math:math/reduce_sum/op_api/aclnn_reduce_sum.h#L22",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnForeachAddListV2",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("ForeachAddList",),
        inputs=(_in("x1", is_list=True), _in("x2", is_list=True)),
        outputs=(_out("out", is_list=True),),
        attrs=(_attr("alpha", "float"),),
        notes="ops-nn:foreach/foreach_add_list/op_host/op_api/aclnn_foreach_add_list_v2.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnContiguous",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes="ops-nn/ops-math contiguous tensor realization",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSlice",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Slice",),
        inputs=(
            _in("self"),
            _in("offsets", "slice_offsets", optional=True),
            _in("size", "slice_sizes", optional=True),
        ),
        outputs=(_out("out"),),
        attrs=(_attr("dim"), _attr("begin"), _attr("end"), _attr("step")),
        arity_variants=(
            AbiArityVariant(1, 1, ("self",), ("out",), "aclnnSlice C API"),
            AbiArityVariant(3, 1, ("self", "offsets", "size"), ("out",), "Slice AI Core kernel"),
        ),
        notes=(
            "ops-math@3cc7e5bcbb8a592ee327319692ea390567a8dac6:"
            "conversion/slice/op_api/aclnn_slice.h#L24 and "
            "conversion/slice/op_kernel/slice_apt.cpp#L30"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSWhere",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("SelectV2",),
        inputs=(_in("condition"), _in("self"), _in("other")),
        outputs=(_out("out"),),
        notes="ops-math:math/select/op_api/aclnn_s_where.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnArange",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Range",),
        inputs=(),
        outputs=(_out("out"),),
        attrs=(_attr("start", "float"), _attr("end", "float"), _attr("step", "float")),
        notes="ops-math:math/range/op_api/aclnn_arange.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnRemainderTensorScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("FloorMod",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("other", "float"),),
        notes="ops-math:math/floor_mod/op_api/aclnn_remainder.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnExpand",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("BroadcastTo",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("size", "int_array"),),
        notes="ops-math:math/expand/op_api/aclnn_expand.h#L44",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTopkV2",
        family="moe_routing",
        ecosystem="cann_aclnn",
        aliases=("TopKV2",),
        inputs=(_in("self"),),
        outputs=(_out("values_out", "valuesOut"), _out("indices_out", "indicesOut", "index")),
        attrs=(_attr("k"), _attr("dim"), _attr("largest", "bool"), _attr("sorted", "bool")),
        notes="ops-nn:index/gather_elements/op_api/aclnn_topk.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnClampMin",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("ClipByValueV2",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("clip_value_min", "float"),),
        notes="ops-math:conversion/clip_by_value_v2/op_api/aclnn_clamp.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGather",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("GatherElementsV2", "GatherElements"),
        inputs=(_in("self"), _in("index", "index")),
        outputs=(_out("out"),),
        attrs=(_attr("dim"),),
        notes="ops-nn:index/gather_elements_v2/op_host/op_api/aclnn_gather.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnFloorDivides",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("FloorDiv", "aclnnDivMods"),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("other", "float"),),
        notes="ops-math:math/floor_div/op_api/aclnn_floor_divide.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnInplaceMaskedFillScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("MaskedFill",),
        inputs=(_in("self_ref", "selfRef"), _in("mask")),
        outputs=(),
        attrs=(_attr("value", "float"),),
        notes="ops-math:conversion/masked_fill/op_api/aclnn_masked_fill_scalar.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnBitwiseAndTensor",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("LogicalAnd",),
        inputs=(_in("self"), _in("other")),
        outputs=(_out("out"),),
        notes="ops-math:math/bitwise_and/op_api/aclnn_bitwise_and_tensor.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnEqScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Equal",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("other", "float"),),
        notes="ops-math:math/equal/op_api/aclnn_eq_scalar.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnBitwiseNot",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("LogicalNot",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes="ops-math:math/bitwise_not/op_api/aclnn_bitwise_not.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnLtScalar",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Less",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("other", "float"),),
        notes="ops-math:math/less/op_api/aclnn_lt_scalar.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnAbs",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Abs",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes="ops-math:math/abs/op_api/aclnn_abs.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSqrt",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Sqrt",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        notes="ops-math:math/sqrt/op_api/aclnn_sqrt.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnSoftplus",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("SoftplusV2",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("beta", "float"), _attr("threshold", "float")),
        notes="ops-nn:activation/softplus_v2/op_api/aclnn_softplus.h",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnCumsum",
        family="vector",
        ecosystem="cann_aclnn",
        aliases=("Cumsum",),
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("dim"), _attr("dtype")),
        notes="ops-math:math/cumsum/op_api/aclnn_cumsum.h",
    ),
    AbiSignatureTemplate(
        abi_id="DynamicMxQuant",
        family="quant",
        ecosystem="cann_aclnn",
        aliases=("DynamicMxQuantV3", "aclnnDynamicMxQuantV3"),
        inputs=(_in("x"),),
        outputs=(_out("y"), _out("mxscale", "mxscale", "scale")),
        attrs=(_attr("rows"), _attr("hidden_dim"), _attr("scale_alg")),
        notes="vllm-ascend:vllm_ascend/quantization/utils.py#L55",
    ),
    # --- vllm-ascend custom AscendC & Triton empirical kernels ---
    AbiSignatureTemplate(
        abi_id="aclnnScatterNdUpdateSk",
        family="moe_routing",
        ecosystem="vllm_ascend_csrc",
        aliases=("ScatterNdUpdateSk",),
        inputs=(_in("var_ref", "varRef"), _in("indices", "indices", "index"), _in("updates")),
        outputs=(),
        attrs=(_attr("strides", "int_array"),),
        notes="vllm-ascend:csrc/moe/scatter_nd_update_sk/op_host/op_api/aclnn_scatter_nd_update_sk.h#L35",
    ),
    AbiSignatureTemplate(
        abi_id="RmsNormCast",
        family="norm",
        ecosystem="vllm_ascend_csrc",
        aliases=("aclnnRmsNormCast",),
        inputs=(_in("x"), _in("gamma", "gamma", "weight")),
        outputs=(_out("y"), _out("y_fp32", "yFp32")),
        attrs=(_attr("rows"), _attr("hidden_dim"), _attr("has_residual", "bool"), _attr("epsilon", "float")),
        notes="vllm-ascend:csrc/moe/rms_norm_cast/rms_norm_cast_torch_adpt.h#L21",
    ),
    AbiSignatureTemplate(
        abi_id="RmsNormDynamicQuant",
        family="norm",
        ecosystem="vllm_ascend_csrc",
        inputs=(
            _in("x"),
            _in("gamma", "gamma", "weight"),
            _in("smooth_scales", "smoothScales", "scale", optional=True),
            _in("beta", "beta", optional=True),
            _in("group_index", "groupIndex", "index", optional=True),
        ),
        outputs=(_out("y"), _out("y_out", "yOut", optional=True), _out("scale", "scale"), _out("offset", "offset", optional=True)),
        attrs=(_attr("rows"), _attr("hidden_dim"), _attr("epsilon", "float")),
        notes="vllm-ascend:csrc/attention/rms_norm_dynamic_quant/op_kernel/rms_norm_dynamic_quant_cut_d_kernel.h#L22",
    ),
    AbiSignatureTemplate(
        abi_id="MoeGatingTopKHash",
        family="moe_routing",
        ecosystem="vllm_ascend_csrc",
        aliases=("aclnnMoeGatingTopKHash",),
        inputs=(
            _in("x"),
            _in("bias", "bias", "weight", optional=True),
            _in("finished", "finished", optional=True),
            _in("k_scale", "kScale", "scale", optional=True),
            _in("routing_table", "routingTable", "weight", optional=True),
        ),
        outputs=(_out("y"), _out("expert_idx", "expertIdx", "index"), _out("out")),
        attrs=(_attr("tokens"), _attr("num_experts"), _attr("top_k")),
        notes="vllm-ascend:csrc/moe/moe_gating_top_k_hash/op_kernel/common.h#L20",
    ),
    AbiSignatureTemplate(
        abi_id="Compressor",
        family="cache_store",
        ecosystem="vllm_ascend_csrc",
        inputs=(_in("x"),),
        outputs=(_out("compressed_out"), _out("cache_out", "cacheOut", "kv_cache", optional=True)),
        notes="Observed A5/A3 KV compression kernel in real sealed captures",
    ),
    AbiSignatureTemplate(
        abi_id="precompute_rope_cos_sin_kernel",
        family="rotary",
        ecosystem="triton",
        inputs=(_in("positions", "positions_gm_ptr", "index"), _in("cos_sin_cache", "cos_sin_cache_gm_ptr", "kv_cache")),
        outputs=(_out("out_cos_sin", "out_cos_sin_gm_ptr"),),
        attrs=(_attr("batch_size"), _attr("rope_dim"), _attr("block_size")),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                framework="vllm-ascend",
                attr_name="block_size",
                value=128,
                value_kind="int",
                source_ref="vllm-ascend:vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope_simt.py#L16",
            ),
        ),
        notes="vllm-ascend:vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope_simt.py#L9",
    ),
    AbiSignatureTemplate(
        abi_id="split_qkv_rmsnorm_rope_simt_kernel",
        family="attention",
        ecosystem="triton",
        inputs=(
            _in("input", "input_gm_ptr"),
            _in("q_weight", "q_weight_ptr", "weight"),
            _in("k_weight", "k_weight_ptr", "weight"),
            _in("cos_sin_precomputed", "cos_sin_precomputed_ptr"),
            _in("q_bias", "q_bias_ptr", "weight", optional=True),
            _in("k_bias", "k_bias_ptr", "weight", optional=True),
        ),
        outputs=(_out("q", "q_gm_ptr"), _out("k", "k_gm_ptr"), _out("v", "v_gm_ptr")),
        attrs=(_attr("batch_size"), _attr("head_dim"), _attr("rope_dim")),
        notes="vllm-ascend:vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_rope_simt.py#L40",
    ),
    AbiSignatureTemplate(
        abi_id="HcclLaunchAicpuKernel",
        family="collectives",
        ecosystem="hccl",
        inputs=(_in("tensor"),),
        outputs=(),
        attrs=(_attr("comm_op", "str"), _attr("world_size")),
        notes="HCCL AICPU collective launch task observed in A3/A5 msprof traces",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTopk",
        family="moe_routing",
        ecosystem="cann_aclnn",
        inputs=(_in("self"),),
        outputs=(_out("values"), _out("indices")),
        attrs=(_attr("k"), _attr("dim"), _attr("largest", "bool"), _attr("sorted", "bool")),
        notes="cann/ops-nn:index/gather_elements/op_api/aclnn_topk.cpp",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnGatherV2",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("self"), _in("indices")),
        outputs=(_out("out"),),
        attrs=(_attr("axis"),),
        notes="cann/ops-nn:index/gather_v2/op_api/aclnn_gather_v2.cpp",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnTriangularSolve",
        family="linear_attention",
        ecosystem="cann_aclnn",
        inputs=(_in("self"), _in("a")),
        outputs=(_out("x"), _out("m", optional=True)),
        attrs=(_attr("upper", "bool"), _attr("transpose", "bool"), _attr("unitriangular", "bool")),
        notes="cann/ops-math:math/triangular_solve/op_host/op_api/aclnn_triangular_solve.cpp",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnDivs",
        family="vector",
        ecosystem="cann_aclnn",
        inputs=(_in("self"),),
        outputs=(_out("out"),),
        attrs=(_attr("other", "float"),),
        notes="cann/ops-math:math/div/op_api/aclnn_div.cpp",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnDynamicMxQuant",
        family="quant",
        ecosystem="cann_aclnn",
        inputs=(_in("x"),),
        outputs=(_out("y"), _out("mxscale")),
        notes="cann/ops-nn:quant/dynamic_mx_quant/docs/aclnnDynamicMxQuant_en.md",
    ),
    AbiSignatureTemplate(
        abi_id="aclnnMhcPreSinkhornPremix",
        family="mhc",
        ecosystem="cann_aclnn",
        inputs=(_in("x"), _in("phi"), _in("alpha"), _in("bias"), _in("premix", optional=True)),
        outputs=(
            _out("hin"),
            _out("h_post"),
            _out("h_res"),
            _out("h_pre", optional=True),
            _out("hc_before_norm", optional=True),
            _out("inv_rms", optional=True),
            _out("sum_out", optional=True),
            _out("norm_out", optional=True),
        ),
        notes="cann/ops-transformer:experimental/mhc/mhc_pre_sinkhorn_premix/op_host/op_api/aclnn_mhc_pre_sinkhorn_premix.cpp",
    ),
)
