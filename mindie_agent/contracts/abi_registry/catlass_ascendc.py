# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Signature templates for CATLASS and standalone AscendC operators.

[Role]
  Expose tensor and scalar contracts for the CATLASS and AscendC registry shard.
[Invariants]
  Canonical IDs are unique. Tensor slots describe the cited wrapper or kernel surface.
[Timeouts & Locks]
  No waits, timers, or locks.
[Side-Effect Policy]
  Assemble immutable templates in memory without runtime I/O.
"""

from ..abi_signature_types import AbiAttrTemplate, AbiSignatureTemplate, AbiSlotTemplate


def _input(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "input", role, optional, is_list, undefined_means_null)


def _output(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, c_name, "output", role, optional, undefined_means_null=undefined_means_null
    )


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="catlass_grouped_gemm_bf16",
        family="grouped_moe",
        ecosystem="catlass",
        aliases=("catlass::gemm::BlockMmad", "CatlassGroupedGemm"),
        inputs=(
            _input("group_list", "ptrGroupList", "group_list"),
            _input("x", "ptrA"),
            _input("weight", "ptrB", "weight"),
        ),
        outputs=(_output("out", "ptrC"),),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("transpose_b", "bool"),
            AbiAttrTemplate("group_list_type", "int"),
        ),
        notes="catlass:examples/02_grouped_matmul_slice_m/grouped_matmul_slice_m.cpp#L113",
    ),
    AbiSignatureTemplate(
        abi_id="catlass_epilogue_dual_level_quant_mx",
        family="matrix",
        ecosystem="catlass",
        aliases=("Catlass::Epilogue::Block::BlockQuantDualLevelMx", "CatlassDualLevelQuantMx"),
        inputs=(_input("x", "gmInputTile"),),
        outputs=(
            _output("y", "gmOutputFp4ByteTile"),
            _output("scale1", "gmScale1Tile", "scale"),
            _output("scale2", "gmScale2Tile", "scale"),
        ),
        attrs=(AbiAttrTemplate("actual_tile_shape", "int_array", required=True),),
        notes=(
            "catlass:include/catlass/epilogue/block/block_epilogue_dual_level_quant_mx.hpp#L180"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="CatlassMatmulAddFfn",
        family="matrix",
        ecosystem="catlass",
        aliases=("aclnnEagleFfnV2", "EagleFfn"),
        inputs=(
            _input("x", "x"),
            _input("w1", "weight1", "weight"),
            _input("w2", "weight2", "weight"),
            _input("bias1", "bias1", "bias", optional=True),
            _input("bias2", "bias2", "bias", optional=True),
        ),
        outputs=(_output("out", "y"),),
        attrs=(AbiAttrTemplate("activation", "str"),),
        notes="Logical FFN operands from the simulator matrix and diffusion lowering.",
    ),
    AbiSignatureTemplate(
        abi_id="catlass_grouped_gemm_fp8",
        family="grouped_moe",
        ecosystem="catlass",
        inputs=(
            _input("group_list", "ptrGroupList", "group_list"),
            _input("x", "ptrA"),
            _input("weight", "ptrB", "weight"),
            _input("scale_a", "ptrMxScaleA", "scale"),
            _input("scale_b", "ptrMxScaleB", "scale"),
        ),
        outputs=(_output("out", "ptrC"),),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("transpose_b", "bool"),
        ),
        notes=(
            "FP8 instantiation of the grouped MX example. "
            "catlass:examples/55_ascend950_mx_grouped_matmul_slice_m/"
            "mx_grouped_matmul_slice_m.cpp#L174"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="catlass_mla",
        family="attention",
        ecosystem="catlass",
        inputs=(
            _input("q", "q"),
            _input("q_rope", "qRope"),
            _input("k", "k", "kv_cache"),
            _input("k_rope", "kRope", "kv_cache"),
            _input("block_tables", "blockTables", "index"),
        ),
        outputs=(_output("out", "o"),),
        attrs=(AbiAttrTemplate("hardware_sync_addr", "int", required=True),),
        notes=(
            "Logical tensor arguments of the common MLA launch. The remaining pointers "
            "carry scratch buffers and tiling metadata. catlass:examples/19_mla/mla.cpp#L468"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::deep_gemm",
        family="matrix",
        ecosystem="ascendc",
        aliases=("deep_gemm", "deep_gemm.fp8_gemm_nt", "deep_gemm.fp8_fp4_gemm_nt"),
        inputs=(
            _input("x1", "a_.first"),
            _input("scale_a", "a_.second", "scale"),
            _input("x2", "b_.first", "weight"),
            _input("scale_b", "b_.second", "scale"),
            _input("accumulator", "c", "bias", optional=True),
        ),
        outputs=(_output("out", "d"),),
        attrs=(
            AbiAttrTemplate("recipe", "int_array"),
            AbiAttrTemplate("recipe_a", "int_array"),
            AbiAttrTemplate("recipe_b", "int_array"),
            AbiAttrTemplate("compiled_dims", "str"),
            AbiAttrTemplate("disable_ue8m0_cast", "bool"),
            AbiAttrTemplate("alpha", "float"),
        ),
        notes="Dense NT tensor projection. deepseek-ascend:DeepGEMM-Ascend/csrc/apis/gemm.hpp#L550",
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::deepep_dispatch",
        family="moe_transport",
        ecosystem="ascendc",
        aliases=("deepep_dispatch",),
        inputs=(
            _input("x", "x"),
            _input("scales", "sf", "scale", optional=True, undefined_means_null=True),
            _input("expert_ids", "topk_idx", "index", optional=True),
            _input("expert_scales", "topk_weights", "scale", optional=True),
            _input("recv_stats", "cumulative_local_expert_recv_stats", "workspace", optional=True),
        ),
        outputs=(
            _output("expand_x", "recv_x"),
            _output("dynamic_scales", "recv_sf", "scale", optional=True, undefined_means_null=True),
            _output("expert_scales", "recv_topk_weights", "scale", optional=True),
            _output("ep_recv_counts", "psum_num_recv_tokens_per_rank", "workspace"),
            _output("expert_counts", "psum_num_recv_tokens_per_expert", "workspace"),
            _output("unaligned_expert_counts", "num_unaligned_recv_tokens_per_expert", "workspace"),
            _output("expand_idx", "recv_src_metadata", "index"),
            _output("dst_buffer_slot_idx", "dst_buffer_slot_idx", "index"),
            _output("dst_gsge_idx", "dst_gsge_idx", "index"),
        ),
        attrs=(
            AbiAttrTemplate("num_max_tokens_per_rank", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("expert_alignment", "int"),
            AbiAttrTemplate("num_sms", "int"),
            AbiAttrTemplate("do_expand", "bool"),
            AbiAttrTemplate("do_zero_padding", "bool"),
            AbiAttrTemplate("defer_epilogue", "bool"),
        ),
        notes=(
            "Dispatch tensor projection including rank counts and source metadata carried "
            "by the handle. deepseek-ascend:DeepEP-Ascend/deep_ep/buffers/ep.py#L477"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::deepep_combine",
        family="moe_transport",
        ecosystem="ascendc",
        aliases=("deepep_combine",),
        inputs=(
            _input("expand_x", "x"),
            _input("expert_scales", "topk_weights", "scale", optional=True),
            _input("bias_0", "bias_0", "bias", optional=True, undefined_means_null=True),
            _input("bias_1", "bias_1", "bias", optional=True, undefined_means_null=True),
            _input("expand_idx", "recv_src_metadata", "index"),
            _input("expert_ids", "topk_idx", "index", optional=True),
            _input("ep_send_counts", "psum_num_recv_tokens_per_rank", "workspace"),
        ),
        outputs=(
            _output("x", "combined_x"),
            _output("combined_topk_weights", "combined_topk_weights", "scale", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("num_max_tokens_per_rank", "int"),
            AbiAttrTemplate("num_sms", "int"),
            AbiAttrTemplate("defer_epilogue", "bool"),
            AbiAttrTemplate("use_fp32_output", "bool"),
        ),
        notes=(
            "Combine tensor projection with expanded handle fields. "
            "deepseek-ascend:DeepEP-Ascend/deep_ep/buffers/ep.py#L611"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::deepep_dispatch_copy_epilogue",
        family="moe_transport",
        ecosystem="ascendc",
        aliases=("dispatch_copy_epilogue_impl",),
        inputs=(
            _input("buffer", "buffer", "workspace"),
            _input("workspace", "workspace", "workspace"),
            _input("device_context", "device_context_ptr", "workspace"),
            _input("rank_counts", "psum_num_recv_tokens_per_rank", "workspace"),
            _input("expert_counts", "psum_num_recv_tokens_per_expert", "workspace"),
        ),
        outputs=(
            _output("recv_x", "recv_x"),
            _output("recv_sf", "recv_sf", "scale", optional=True, undefined_means_null=True),
            _output(
                "recv_topk_weights",
                "recv_topk_weights",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
            _output("recv_src_metadata", "recv_src_metadata", "index"),
        ),
        attrs=(
            AbiAttrTemplate("rank_idx", "int", required=True),
            AbiAttrTemplate("recv_sf_token_stride", "int", required=True),
            AbiAttrTemplate("recv_sf_hidden_stride", "int", required=True),
        ),
        notes=(
            "deepseek-ascend:DeepEP-Ascend/deep_ep/include/deep_ep/impls/ep/"
            "dispatch_copy_epilogue.hpp#L182"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::deepep_combine_reduce_epilogue",
        family="moe_transport",
        ecosystem="ascendc",
        aliases=("combine_reduce_epilogue_impl",),
        inputs=(
            _input("combined_topk_idx", "combined_topk_idx", "index"),
            _input("buffer", "buffer", "workspace"),
            _input("bias_0", "bias_0", "bias", optional=True, undefined_means_null=True),
            _input("bias_1", "bias_1", "bias", optional=True, undefined_means_null=True),
            _input("workspace", "workspace", "workspace"),
            _input("device_context", "device_context_ptr", "workspace"),
        ),
        outputs=(
            _output("combined_x", "combined_x"),
            _output(
                "combined_topk_weights",
                "combined_topk_weights",
                "scale",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("use_fp32_output", "bool", required=True),
            AbiAttrTemplate("rank_idx", "int", required=True),
            AbiAttrTemplate("num_combined_tokens", "int", required=True),
        ),
        notes=(
            "deepseek-ascend:DeepEP-Ascend/deep_ep/include/deep_ep/impls/ep/"
            "combine_reduce_epilogue.hpp#L51"
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ascendc::megamoe",
        family="moe_transport",
        ecosystem="ascendc",
        aliases=("megamoe", "deep_gemm.fp8_fp4_mega_moe"),
        inputs=(
            _input("w1", "l1_weights_tuple", "weight", is_list=True),
            _input("w2", "l2_weights_tuple", "weight", is_list=True),
            _input(
                "shared_w1", "shared_l1_weights_tuple_opt", "weight", optional=True, is_list=True
            ),
            _input(
                "shared_w2", "shared_l2_weights_tuple_opt", "weight", optional=True, is_list=True
            ),
            _input("sym_buffer", "handle.buffer", "workspace"),
            _input("rms_weight", "rms_weight", "weight", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _output("out", "y"),
            _output(
                "recv_stats",
                "cumulative_local_expert_recv_stats",
                "workspace",
                optional=True,
                undefined_means_null=True,
            ),
        ),
        attrs=(
            AbiAttrTemplate("rank_idx", "int", required=True),
            AbiAttrTemplate("num_max_tokens_per_rank", "int", required=True),
            AbiAttrTemplate("num_experts", "int", required=True),
            AbiAttrTemplate("num_topk", "int", required=True),
            AbiAttrTemplate("hidden", "int", required=True),
            AbiAttrTemplate("intermediate_hidden", "int", required=True),
            AbiAttrTemplate("num_shared_experts", "int", required=True),
            AbiAttrTemplate("recipe", "int_array", required=True),
            AbiAttrTemplate("activation", "str", required=True),
            AbiAttrTemplate("activation_clamp_opt", "float"),
            AbiAttrTemplate("fast_math", "bool", required=True),
            AbiAttrTemplate("rms_eps", "float"),
            AbiAttrTemplate("low_latency", "bool"),
        ),
        notes=(
            "Inputs x, x_sf, topk_idx and topk_weights are views of the symmetric buffer. "
            "deepseek-ascend:DeepGEMM-Ascend/csrc/apis/mega_moe.hpp#L143"
        ),
    ),
)

__all__ = ["TEMPLATES"]
