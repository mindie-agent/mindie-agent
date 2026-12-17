# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TileLang and PTO operator signature templates.

[Role] Declare the SIG-08 tensor slots and scalar attributes.
[Invariants] Preserve manifest slot order and cite upstream callsite constants.
[Timeouts & Locks] Pure in-memory declarations with no waits or locks.
[Side-Effect Policy] No device access or runtime I/O.
"""

from __future__ import annotations

from ..abi_invocation import AbiAttrKind, AbiScalarValue
from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)


def _input(
    name: str, role: str = "activation", *, c_name: str | None = None, optional: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, name if c_name is None else c_name, "input", role, optional=optional
    )


def _output(
    name: str, role: str = "activation", *, c_name: str | None = None, optional: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, name if c_name is None else c_name, "output", role, optional=optional
    )


def _fixed(
    path: str, line: int, name: str, value: AbiScalarValue, kind: AbiAttrKind
) -> CallsiteFixedAttr:
    return CallsiteFixedAttr("vllm-ascend", name, value, kind, f"vllm-ascend:{path}#L{line}")


_MQSMLA_CALL = "vllm_ascend/models/deepseek_v41/mixed_quant_attention.py"
_QFA_CALL = "vllm_ascend/attention/attention_c8_mxfp.py"
_QKV = (_input("query"), _input("key"), _input("value"))
_GEMM_INPUTS = (_input("x1", c_name="A"), _input("x2", c_name="B"))
_GEMM_OUTPUTS = (_output("out", c_name="C"),)
_GEMM_ATTRS = (
    AbiAttrTemplate("m", "int", required=True),
    AbiAttrTemplate("n", "int", required=True),
    AbiAttrTemplate("k", "int", required=True),
    AbiAttrTemplate("block_M", "int", required=True),
    AbiAttrTemplate("block_N", "int", required=True),
    AbiAttrTemplate("K_L1", "int", required=True),
    AbiAttrTemplate("dtype", "str"),
    AbiAttrTemplate("accum_dtype", "str"),
)

TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="tilelang_dsl.mixed_quant_sparse_flash_mla",
        family="mla",
        ecosystem="tilelang",
        aliases=("tilelang::sparse_mla",),
        inputs=(
            _input("q"),
            _input("ori_kv", "kv_cache", optional=True),
            _input("cmp_kv", "kv_cache", optional=True),
            _input("ori_sparse_indices", "index", optional=True),
            _input("cmp_sparse_indices", "index", optional=True),
            _input("ori_block_table", "block_table", optional=True),
            _input("cmp_block_table", "block_table", optional=True),
            _input("cu_seqlens_q", "seq_lens", optional=True),
            _input("cu_seqlens_ori_kv", "seq_lens", optional=True),
            _input("cu_seqlens_cmp_kv", "seq_lens", optional=True),
            _input("seqused_q", "seq_lens", optional=True),
            _input("seqused_ori_kv", "seq_lens", optional=True),
            _input("seqused_cmp_kv", "seq_lens", optional=True),
            _input("cmp_residual_kv", "kv_cache", optional=True),
            _input("ori_topk_length", "seq_lens", optional=True),
            _input("cmp_topk_length", "seq_lens", optional=True),
            _input("sinks", optional=True),
            _input("metadata", "workspace", optional=True),
        ),
        outputs=(
            _output("attn_out", c_name="out"),
            _output("softmax_lse", "workspace", c_name="lse", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("quant_mode", "int", required=True),
            AbiAttrTemplate("rope_head_dim", "int"),
            AbiAttrTemplate("softmax_scale", "float"),
            AbiAttrTemplate("cmp_ratio", "int"),
            AbiAttrTemplate("ori_mask_mode", "int"),
            AbiAttrTemplate("cmp_mask_mode", "int"),
            AbiAttrTemplate("ori_win_left", "int"),
            AbiAttrTemplate("ori_win_right", "int"),
            AbiAttrTemplate("layout_q", "str"),
            AbiAttrTemplate("layout_kv", "str"),
            AbiAttrTemplate("topk_value_mode", "int"),
            AbiAttrTemplate("return_softmax_lse", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed(_MQSMLA_CALL, 287, "quant_mode", 1, "int"),
            _fixed(_MQSMLA_CALL, 289, "layout_q", "TND", "str"),
            _fixed(_MQSMLA_CALL, 290, "layout_kv", "PA_BBND", "str"),
            _fixed(_MQSMLA_CALL, 291, "return_softmax_lse", False, "bool"),
        ),
        notes="ops-transformer:attention/mixed_quant_sparse_flash_mla/op_dsl/"
        "mixed_quant_sparse_flash_mla.py#L4946",
    ),
    AbiSignatureTemplate(
        abi_id="tilelang::flash_attn",
        family="attention",
        ecosystem="tilelang",
        inputs=(
            _input("query", c_name="Q"),
            _input("key", c_name="K"),
            _input("value", c_name="V"),
        ),
        outputs=(_output("attention_out", c_name="Output"),),
        attrs=(
            AbiAttrTemplate("batch", "int", required=True),
            AbiAttrTemplate("seq_len", "int", required=True),
            AbiAttrTemplate("heads", "int", required=True),
            AbiAttrTemplate("dim", "int", required=True),
        ),
        notes="JIT caller interface. tilelang-ascend:examples/flash_attention/flash_attn_bhsd.py#L9",
    ),
    AbiSignatureTemplate(
        abi_id="tilelang::gemm",
        family="matrix",
        ecosystem="tilelang",
        inputs=_GEMM_INPUTS,
        outputs=_GEMM_OUTPUTS,
        attrs=_GEMM_ATTRS,
        notes="tilelang-ascend:examples/gemm/example_gemm.py#L21",
    ),
    AbiSignatureTemplate(
        abi_id="pto::flash_mla",
        family="mla",
        ecosystem="pto",
        aliases=("pto::sparse_mla", "pto::paged_mla"),
        inputs=(
            _input("query", c_name="q"),
            _input("kv_cache", "kv_cache", c_name="k_cache"),
            _input("block_table", "block_table", optional=True),
            _input("seq_lens", "seq_lens", c_name="cache_seqlens", optional=True),
            _input("topk_indices", "index", c_name="indices", optional=True),
            _input("attn_sink", optional=True),
            _input("extra_k_cache", "kv_cache", optional=True),
            _input("extra_indices_in_kvcache", "index", optional=True),
            _input("topk_length", "seq_lens", optional=True),
            _input("extra_topk_length", "seq_lens", optional=True),
        ),
        outputs=(
            _output("attention_out", c_name="out"),
            _output("softmax_lse", "workspace", c_name="lse"),
        ),
        attrs=(
            AbiAttrTemplate("head_dim_v", "int", required=True),
            AbiAttrTemplate("softmax_scale", "float"),
            AbiAttrTemplate("causal", "bool"),
            AbiAttrTemplate("is_fp8_kvcache", "bool"),
            AbiAttrTemplate("enable_batch_invariant", "bool"),
        ),
        notes="FlashMLA caller tensor interface. FlashMLA:flash_mla/flash_mla_interface.py#L55",
    ),
    AbiSignatureTemplate(
        abi_id="pto::matmul",
        family="matrix",
        ecosystem="pto",
        inputs=_GEMM_INPUTS,
        outputs=_GEMM_OUTPUTS,
        attrs=_GEMM_ATTRS,
        notes="tilelang-ascend:examples/gemm/example_gemm_pto_developer.py#L25",
    ),
    AbiSignatureTemplate(
        abi_id="AdaBlockSparseAttention",
        family="diffusion",
        ecosystem="pto",
        aliases=("aclnnAdaBlockSparseAttention",),
        inputs=_QKV,
        outputs=(_output("attention_out"),),
        notes="Tensor projection from the MindIE-SD simulator ABI matrix.",
    ),
    AbiSignatureTemplate(
        abi_id="EagleBlockSparseAttention",
        family="diffusion",
        ecosystem="pto",
        aliases=("aclnnEagleBlockSparseAttention",),
        inputs=(*_QKV, _input("blockSparseMask", "index")),
        outputs=(_output("attentionOut"),),
        notes="Tensor projection from the MindIE-SD simulator ABI matrix.",
    ),
    AbiSignatureTemplate(
        abi_id="EagleQuantBlockSparseAttention",
        family="diffusion",
        ecosystem="pto",
        aliases=("aclnnEagleQuantBlockSparseAttention",),
        inputs=(*_QKV, _input("blockSparseMask", "index")),
        outputs=(_output("attentionOut"),),
        notes="Tensor projection from the MindIE-SD simulator ABI matrix.",
    ),
    AbiSignatureTemplate(
        abi_id="RmsNormRopeConcatFused",
        family="diffusion",
        ecosystem="pto",
        aliases=("aclnnNormRopeConcat",),
        inputs=(
            *_QKV,
            _input("encoder_query", c_name="encoderQuery", optional=True),
            _input("encoder_key", c_name="encoderKey", optional=True),
            _input("encoder_value", c_name="encoderValue", optional=True),
            _input("norm_query_weight", "weight", c_name="normQueryWeight", optional=True),
            _input("norm_query_bias", "bias", c_name="normQueryBias", optional=True),
            _input("norm_key_weight", "weight", c_name="normKeyWeight", optional=True),
            _input("norm_key_bias", "bias", c_name="normKeyBias", optional=True),
            _input(
                "norm_added_query_weight", "weight", c_name="normAddedQueryWeight", optional=True
            ),
            _input("norm_added_query_bias", "bias", c_name="normAddedQueryBias", optional=True),
            _input("norm_added_key_weight", "weight", c_name="normAddedKeyWeight", optional=True),
            _input("norm_added_key_bias", "bias", c_name="normAddedKeyBias", optional=True),
            _input("rope_sin", c_name="ropeSin", optional=True),
            _input("rope_cos", c_name="ropeCos", optional=True),
        ),
        outputs=(
            _output("query_output", c_name="queryOutput"),
            _output("key_output", c_name="keyOutput"),
            _output("value_output", c_name="valueOutput"),
            _output("norm_query_mean", c_name="normQueryMean", optional=True),
            _output("norm_query_rstd", c_name="normQueryRstd", optional=True),
            _output("norm_key_mean", c_name="normKeyMean", optional=True),
            _output("norm_key_rstd", c_name="normKeyRstd", optional=True),
            _output("norm_added_query_mean", c_name="normAddedQueryMean", optional=True),
            _output("norm_added_query_rstd", c_name="normAddedQueryRstd", optional=True),
            _output("norm_added_key_mean", c_name="normAddedKeyMean", optional=True),
            _output("norm_added_key_rstd", c_name="normAddedKeyRstd", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("norm_type", "int"),
            AbiAttrTemplate("norm_added_type", "int"),
            AbiAttrTemplate("rope_type", "int"),
            AbiAttrTemplate("concat_order", "int"),
            AbiAttrTemplate("eps", "float"),
            AbiAttrTemplate("is_training", "bool"),
        ),
        notes="ops-transformer:posembedding/norm_rope_concat/op_host/op_api/aclnn_norm_rope_concat.h#L125",
    ),
    AbiSignatureTemplate(
        abi_id="QuantFourOverSixA5",
        family="quant",
        ecosystem="pto",
        aliases=("aclnnQuantFourOverSixA5V2",),
        inputs=(_input("x"),),
        outputs=(_output("y"), _output("mxscale", "scale")),
        notes="Tensor projection from the MindIE-SD simulator ABI matrix.",
    ),
    AbiSignatureTemplate(
        abi_id="cann_ops_transformer.ops.quant_flash_attn",
        family="attention",
        ecosystem="cann_aclnn",
        aliases=("aclnnQuantFlashAttn", "QuantFlashAttn", "torch.ops.cann_ops_transformer.quant_flash_attn"),
        inputs=(
            _input("q"),
            _input("k"),
            _input("v"),
            _input("q_descale", "scale"),
            _input("k_descale", "scale"),
            _input("v_descale", "scale"),
            _input("block_table", "block_table", optional=True),
            _input("p_scale", "scale", optional=True),
            _input("cu_seqlens_q", "seq_lens", optional=True),
            _input("cu_seqlens_kv", "seq_lens", optional=True),
            _input("seqused_q", "seq_lens", optional=True),
            _input("seqused_kv", "seq_lens", optional=True),
            _input("sinks", optional=True),
            _input("attn_mask", "mask", optional=True),
            _input("metadata", "workspace", optional=True),
            _input("v_tail", optional=True),
            _input("block_table_tail", "block_table", optional=True),
            _input("seqused_v_tail", "seq_lens", optional=True),
        ),
        outputs=(_output("attn_out"), _output("softmax_lse", "workspace", optional=True)),
        attrs=(
            AbiAttrTemplate("quant_mode", "int", required=True),
            AbiAttrTemplate("softmax_scale", "float"),
            AbiAttrTemplate("mask_mode", "int"),
            AbiAttrTemplate("win_left", "int"),
            AbiAttrTemplate("win_right", "int"),
            AbiAttrTemplate("max_seqlen_q", "int"),
            AbiAttrTemplate("max_seqlen_kv", "int"),
            AbiAttrTemplate("layout_q", "str"),
            AbiAttrTemplate("layout_q_descale", "str"),
            AbiAttrTemplate("layout_kv", "str"),
            AbiAttrTemplate("layout_out", "str"),
            AbiAttrTemplate("return_softmax_lse", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed(_QFA_CALL, 689, "quant_mode", 1, "int"),
            _fixed(_QFA_CALL, 703, "win_left", -1, "int"),
            _fixed(_QFA_CALL, 704, "win_right", -1, "int"),
            _fixed(_QFA_CALL, 706, "max_seqlen_kv", -1, "int"),
            _fixed(_QFA_CALL, 707, "layout_q", "TND", "str"),
            _fixed(_QFA_CALL, 709, "layout_kv", "PA_NZ", "str"),
            _fixed(_QFA_CALL, 710, "layout_out", "TND", "str"),
            _fixed(_QFA_CALL, 711, "return_softmax_lse", False, "bool"),
        ),
        notes=(
            "ops-transformer:attention/quant_flash_attn/torch_extension/quant_flash_attn.py#L975 "
            "implements the Python operator. "
            "ops-transformer:attention/quant_flash_attn/torch_extension/csrc/quant_flash_attn.cpp#L178 "
            "launches aclnnQuantFlashAttn. vllm-ascend:vllm_ascend/attention/attention_c8_mxfp.py#L674 "
            "views each of the three descales as E8M0 before calling the wheel."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="tilekernels.topk_gate",
        family="grouped_moe",
        ecosystem="tilelang",
        inputs=(_input("scores"),),
        outputs=(_output("topk_idx", "index"),),
        attrs=(AbiAttrTemplate("num_topk", "int", required=True),),
        notes="deepseek-ascend:TileKernels/tile_kernels/moe/topk_gate_kernel.py#L7",
    ),
    AbiSignatureTemplate(
        abi_id="tilekernels.per_token_cast_packed",
        family="quant",
        ecosystem="tilelang",
        inputs=(_input("x"),),
        outputs=(_output("out_x"), _output("out_sf", "scale")),
        attrs=(
            AbiAttrTemplate("fmt", "str", required=True),
            AbiAttrTemplate("num_per_channels", "int", required=True),
            AbiAttrTemplate("use_tma_aligned_col_major_sf", "bool"),
            AbiAttrTemplate("round_sf", "bool"),
            AbiAttrTemplate("use_packed_ue8m0", "bool"),
            AbiAttrTemplate("use_e4m3_sf", "bool"),
            AbiAttrTemplate("stochastic_cast", "bool"),
        ),
        notes="Dense input path. deepseek-ascend:TileKernels/tile_kernels/quant/per_token_cast_kernel.py#L102",
    ),
    AbiSignatureTemplate(
        abi_id="tilekernels.mhc_pre_big_fuse_fwd",
        family="norm",
        ecosystem="tilelang",
        inputs=(
            _input("gemm_out_mul"),
            _input("gemm_out_sqrsum"),
            _input("mhc_scale", "scale"),
            _input("mhc_base"),
            _input("residual"),
        ),
        outputs=(_output("post_mix"), _output("comb_mix"), _output("layer_input")),
        attrs=(
            AbiAttrTemplate("rms_eps", "float", required=True),
            AbiAttrTemplate("mhc_pre_eps", "float", required=True),
            AbiAttrTemplate("mhc_sinkhorn_eps", "float", required=True),
            AbiAttrTemplate("mhc_post_mult_value", "float", required=True),
            AbiAttrTemplate("sinkhorn_repeat", "int", required=True),
            AbiAttrTemplate("n_splits", "int"),
        ),
        notes="deepseek-ascend:TileKernels/tile_kernels/mhc/pre_big_fuse_kernel.py#L13",
    ),
    AbiSignatureTemplate(
        abi_id="deepinfer.swa_index",
        family="attention",
        ecosystem="tilelang",
        inputs=(_input("pivots", "index"),),
        outputs=(_output("out", "index"),),
        attrs=(AbiAttrTemplate("width", "int", required=True),),
        notes="deepseek-ascend:DeepInfer/deepinfer/model_executor/layers/tilelang_ops/swa_index.py#L10",
    ),
    AbiSignatureTemplate(
        abi_id="deepinfer.store_kv",
        family="mla",
        ecosystem="tilelang",
        inputs=(_input("kv"), _input("kv_cache", "kv_cache"), _input("slot_mapping", "index")),
        notes="Updates kv_cache in place. "
        "deepseek-ascend:DeepInfer/deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py#L33",
    ),
    AbiSignatureTemplate(
        abi_id="pto::sparse_flash_attn_gqa",
        family="mla",
        ecosystem="pto",
        inputs=(_input("Q"), _input("KV", "kv_cache"), _input("Indices", "index")),
        outputs=(_output("Output"),),
        attrs=(
            AbiAttrTemplate("heads", "int", required=True),
            AbiAttrTemplate("dim", "int", required=True),
            AbiAttrTemplate("tail_dim", "int", required=True),
            AbiAttrTemplate("topk", "int", required=True),
            AbiAttrTemplate("workspace_block_num", "int", required=True),
            AbiAttrTemplate("kv_stride", "int", required=True),
            AbiAttrTemplate("kv_group", "int"),
            AbiAttrTemplate("sm_scale", "float"),
            AbiAttrTemplate("is_causal", "bool"),
            AbiAttrTemplate("block_I", "int"),
        ),
        notes="JIT caller interface. tilelang-ascend:examples/sparse_flash_attention/"
        "example_sparse_flash_attn_gqa_pto.py#L11",
    ),
)

__all__ = ["TEMPLATES"]
