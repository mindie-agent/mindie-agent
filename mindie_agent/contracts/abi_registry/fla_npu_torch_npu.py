# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-grounded signatures for the FLA-NPU and torch_npu registry shard.

[Role]
  Describe callable and captured tensor slots and cite fixed vLLM-Ascend attributes.

[Invariants]
  Preserve profiler slot names and ordering and cover the simulator ABI IDs.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Assemble immutable templates in memory without loading runtime dependencies.
"""

from __future__ import annotations

from ..abi_invocation import AbiAttrKind, AbiScalarValue
from ..abi_signature_types import (
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)


def _in(
    name: str,
    role: str = "activation",
    *,
    c_name: str | None = None,
    optional: bool = False,
    is_list: bool = False,
    undefined_means_null: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        name if c_name is None else c_name,
        "input",
        role,
        optional=optional,
        is_list=is_list,
        undefined_means_null=undefined_means_null,
    )


def _out(
    name: str,
    role: str = "activation",
    *,
    c_name: str | None = None,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name,
        name if c_name is None else c_name,
        "output",
        role,
        optional=optional,
        is_list=is_list,
    )


def _fixed(
    name: str,
    value: AbiScalarValue,
    kind: AbiAttrKind,
    path: str,
    line: int,
) -> CallsiteFixedAttr:
    return CallsiteFixedAttr(
        "vllm-ascend", name, value, kind, f"vllm-ascend:vllm_ascend/{path}#L{line}"
    )


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="fla_npu_stable.npu_chunk_kda_fwd",
        family="linear_attention",
        ecosystem="fla_npu",
        aliases=("fla_npu_stable::npu_chunk_kda_fwd",),
        inputs=(
            _in("q"),
            _in("k"),
            _in("v"),
            _in("g"),
            _in("beta"),
            _in("initial_state", "kv_cache", optional=True),
            _in("cu_seqlens", "seq_lens", optional=True),
        ),
        outputs=(
            _out("out"),
            _out("final_state", "kv_cache"),
        ),
        attrs=(
            AbiAttrTemplate("num_k_heads", "int"),
            AbiAttrTemplate("num_v_heads", "int"),
            AbiAttrTemplate("head_k_dim", "int"),
            AbiAttrTemplate("head_v_dim", "int"),
            AbiAttrTemplate("chunk_size", "int"),
            AbiAttrTemplate("kda_caller_abi", "str"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="QuantBatchMatmulV3",
        family="matrix",
        ecosystem="torch_npu",
        aliases=("quantbatchmatmulv3",),
        inputs=(
            _in("x1"),
            _in("x2"),
            _in("scale", "scale"),
            _in("offset", "scale", optional=True, undefined_means_null=True),
            _in(
                "pertoken_scale",
                "scale",
                c_name="pertokenScale",
                optional=True,
                undefined_means_null=True,
            ),
            _in("bias", optional=True, undefined_means_null=True),
        ),
        outputs=(_out("out"),),
        attrs=(
            AbiAttrTemplate("m", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("transpose_a", "bool"),
            AbiAttrTemplate("transpose_b", "bool", required=True),
            AbiAttrTemplate("quant_mode", "str", required=True),
            AbiAttrTemplate("group_size", "int"),
            AbiAttrTemplate("has_bias", "bool"),
            AbiAttrTemplate("has_offset", "bool"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="QuantGroupMatmul",
        family="grouped_moe",
        ecosystem="torch_npu",
        inputs=(
            _in("x"),
            _in("weight", "weight"),
            _in("group_list", "group_list", optional=True),
            _in("scale", "scale", optional=True),
            _in("bias", "weight", optional=True),
        ),
        outputs=(_out("y"),),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("transpose_b", "bool", required=True),
            AbiAttrTemplate("group_list_type", "int", required=True),
            AbiAttrTemplate("group_type", "int"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="GroupedMatmulSwigluQuantV2",
        family="grouped_moe",
        ecosystem="torch_npu",
        aliases=("groupedmatmulswigluquantv2",),
        inputs=(
            _in("x"),
            _in("weight", "weight"),
            _in("group_list", "group_list", optional=True),
            _in("scale", "scale", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("y_scale", "scale", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("transpose_b", "bool", required=True),
            AbiAttrTemplate("group_list_type", "int", required=True),
            AbiAttrTemplate("epilogue_activation", "str"),
            AbiAttrTemplate("group_type", "int"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MoeInitRoutingV3",
        family="moe_routing",
        ecosystem="torch_npu",
        aliases=("moeinitroutingv3",),
        inputs=(
            _in("x"),
            _in("expert_idx", "index"),
            _in("scale", "scale", optional=True),
            _in("offset", "index", optional=True),
        ),
        outputs=(
            _out("expanded_x"),
            _out("expanded_row_idx", "index"),
            _out("expert_tokens_count_or_cumsum", "index"),
        ),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("top_k", "int"),
            AbiAttrTemplate("scale_group_size", "int"),
            AbiAttrTemplate("active_num", "int"),
            AbiAttrTemplate("expert_num", "int"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="MoeGatingTopKSoftmax",
        family="moe_routing",
        ecosystem="torch_npu",
        aliases=("torch_npu.npu_moe_gating_top_k_softmax",),
        inputs=(
            _in("x"),
            _in("finished", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _out("y"),
            _out("expert_idx", "index", c_name="expertIdx"),
            _out("out"),
        ),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("top_k", "int"),
            AbiAttrTemplate("k", "int", required=True),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="AddRmsNormDynamicMxQuant",
        family="norm",
        ecosystem="torch_npu",
        aliases=("addrmsnormdynamicmxquant",),
        inputs=(
            _in("x1"),
            _in("x2"),
            _in("gamma", "weight"),
        ),
        outputs=(
            _out("y"),
            _out("rstd"),
            _out("scale", "scale", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("has_residual", "bool"),
            AbiAttrTemplate("scale_group_size", "int"),
            AbiAttrTemplate("epsilon", "float"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="AttnResFwd",
        family="hyper_connections",
        ecosystem="torch_npu",
        aliases=(
            "attnres",
            "attnresfwd",
            "aclnnAttnResFwd",
            "attn_res_fwd",
            "_C_ascend.attn_res_fwd",
        ),
        inputs=(
            _in("prefix_sum"),
            _in("addend", optional=True, undefined_means_null=True),
            _in("block_residual"),
            _in("proj_weight", "weight"),
            _in("norm_weight", "weight"),
            _in("output_norm_weight", "weight", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _out("hidden_states"),
            _out("prefix_out"),
            _out("materialized"),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("num_valid_blocks", "int", required=True),
            AbiAttrTemplate("norm_eps", "float"),
            AbiAttrTemplate("output_norm_eps", "float"),
            AbiAttrTemplate("block_write_idx", "int"),
            AbiAttrTemplate("return_materialized", "bool"),
            AbiAttrTemplate("mix", "bool"),
            AbiAttrTemplate("optimize_prefill", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed("return_materialized", True, "bool", "models/kimi_k3/kimi_k3.py", 1383),
        ),
        notes="The pinned attribute is from the Kimi K3 auxiliary hidden-state capture.",
    ),
    AbiSignatureTemplate(
        abi_id="HcPost",
        family="hyper_connections",
        ecosystem="torch_npu",
        aliases=("aclnnHcPost", "hcpost", "_C_ascend.hc_post"),
        inputs=(
            _in("x"),
            _in("residual"),
            _in("post"),
            _in("comb"),
        ),
        outputs=(_out("y"),),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="HcPre",
        family="hyper_connections",
        ecosystem="torch_npu",
        aliases=("aclnnHcPre", "hcpre", "hc_pre_sinkhorn", "_C_ascend.hc_pre"),
        inputs=(
            _in("x"),
            _in("hc_fn", "weight"),
            _in("hc_scale", "scale"),
            _in("hc_base", "weight"),
            _in("pre_mix", optional=True, undefined_means_null=True),
        ),
        outputs=(
            _out("y"),
            _out("post"),
            _out("comb_frag"),
            _out("pre", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("hc_mult", "int"),
            AbiAttrTemplate("hc_sinkhorn_iters", "int"),
            AbiAttrTemplate("norm_eps", "float"),
            AbiAttrTemplate("hc_eps", "float"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="ChunkGatedDeltaRule",
        family="linear_attention",
        ecosystem="torch_npu",
        aliases=("chunkgateddeltarulefwd",),
        inputs=(
            _in("q"),
            _in("k"),
            _in("v"),
            _in("beta"),
            _in("g"),
            _in("initial_state", c_name="initialState"),
            _in("actual_seq_lengths", "seq_lens", c_name="actualSeqLengths"),
        ),
        outputs=(
            _out("o"),
            _out("final_state", c_name="finalState"),
        ),
        attrs=(
            AbiAttrTemplate("num_k_heads", "int"),
            AbiAttrTemplate("num_v_heads", "int"),
            AbiAttrTemplate("head_k_dim", "int"),
            AbiAttrTemplate("head_v_dim", "int"),
            AbiAttrTemplate("chunk_size", "int"),
            AbiAttrTemplate("scale", "float"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="fla_npu_stable.npu_recurrent_gated_delta_rule",
        family="linear_attention",
        ecosystem="fla_npu",
        aliases=("fla_npu_stable::npu_recurrent_gated_delta_rule", "aclnnRecurrentGatedDeltaRuleV2"),
        inputs=(
            _in("query"), _in("key"), _in("value"), _in("beta"), _in("state", "kv_cache"),
            _in("actual_seq_lengths", "seq_lens"), _in("ssm_state_indices", "index"),
            _in("g", optional=True), _in("gk", optional=True),
            _in("num_accepted_tokens", "seq_lens", optional=True),
            _in("A_log", "weight", optional=True), _in("dt_bias", "weight", optional=True),
        ),
        outputs=(_out("out"),),
        attrs=(
            AbiAttrTemplate("scale", "float", required=True),
            AbiAttrTemplate("use_qk_l2norm_in_kernel", "bool"),
            AbiAttrTemplate("use_gate_in_kernel", "bool"),
            AbiAttrTemplate("use_beta_sigmoid_in_kernel", "bool"),
            AbiAttrTemplate("allow_neg_eigval", "bool"),
        ),
        notes=(
            "flashserve/flash-linear-attention-npu@7b0b1b7, stable_recurrent_gated_delta_rule.cpp:81-100. "
            "The state is mutable. The V2 host rejects a non-null gk."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="RecurrentGatedDeltaRule",
        family="linear_attention",
        ecosystem="torch_npu",
        aliases=("recurrentgateddeltarule",),
        inputs=(
            _in("query"),
            _in("key"),
            _in("value"),
            _in("state", "kv_cache"),
            _in("beta", optional=True),
            _in("gate", optional=True),
        ),
        outputs=(
            _out("out"),
            _out("state_out", "kv_cache"),
        ),
        attrs=(
            AbiAttrTemplate("num_k_heads", "int"),
            AbiAttrTemplate("num_v_heads", "int"),
            AbiAttrTemplate("head_k_dim", "int"),
            AbiAttrTemplate("head_v_dim", "int"),
            AbiAttrTemplate("scale", "float"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_add_rms_norm",
        family="norm",
        ecosystem="torch_npu",
        inputs=(
            _in("x1"),
            _in("x2"),
            _in("gamma", "weight"),
        ),
        outputs=(
            _out("y"),
            _out("rstd"),
            _out("x_out"),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("has_residual", "bool"),
            AbiAttrTemplate("epsilon", "float", required=True),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_rms_norm",
        family="norm",
        ecosystem="torch_npu",
        inputs=(
            _in("x", c_name="self"),
            _in("gamma", "weight"),
        ),
        outputs=(
            _out("y"),
            _out("rstd"),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("has_residual", "bool"),
            AbiAttrTemplate("epsilon", "float", required=True),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_dynamic_quant",
        family="quant",
        ecosystem="torch_npu",
        inputs=(
            _in("x"),
            _in("smooth_scales", "scale", optional=True),
            _in("group_index", "index", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("scale", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("rows", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("dst_type", "str"),
        ),
        callsite_fixed_attrs=(_fixed("dst_type", "torch.int8", "str", "device/device_op.py", 804),),
        notes="The pinned dtype is from the int8 query-quantization path.",
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_grouped_matmul",
        family="grouped_moe",
        ecosystem="torch_npu",
        inputs=(
            _in("x", is_list=True),
            _in("weight", "weight", is_list=True),
            _in("bias", "weight", optional=True, is_list=True),
            _in("scale", "scale", optional=True, is_list=True),
            _in("per_token_scale", "scale", optional=True, is_list=True),
            _in("group_list", "group_list", optional=True),
        ),
        outputs=(_out("out", is_list=True),),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("num_experts", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("transpose_b", "bool", required=True),
            AbiAttrTemplate("group_list_type", "int", required=True),
            AbiAttrTemplate("split_item", "int"),
            AbiAttrTemplate("group_type", "int"),
        ),
        callsite_fixed_attrs=(
            _fixed("split_item", 2, "int", "device/device_op.py", 539),
            _fixed("group_type", 0, "int", "device/device_op.py", 541),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_moe_finalize_routing",
        family="moe_routing",
        ecosystem="torch_npu",
        inputs=(
            _in("expanded_x", c_name="expanded_permuted_rows"),
            _in("skip1", optional=True),
            _in("skip2", optional=True),
            _in("bias", "weight", optional=True),
            _in("scales", "scale", optional=True),
            _in("expanded_row_idx", "index", c_name="expanded_src_to_dst_row"),
            _in("expert_for_source_row", "index", c_name="export_for_source_row", optional=True),
        ),
        outputs=(_out("out", c_name="y"),),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("drop_pad_mode", "int"),
        ),
        arity_variants=(
            AbiArityVariant(2, 1, ("expanded_x", "expanded_row_idx"), ("out",), "Two-slot capture"),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_moe_init_routing_v2",
        family="moe_routing",
        ecosystem="torch_npu",
        inputs=(
            _in("x"),
            _in("expert_idx", "index"),
            _in("scale", "scale", optional=True),
            _in("offset", "scale", optional=True),
        ),
        outputs=(
            _out("expanded_x"),
            _out("expanded_row_idx", "index"),
            _out("expert_tokens_count", "index"),
            _out("expanded_scale", "scale"),
        ),
        attrs=(
            AbiAttrTemplate("tokens", "int"),
            AbiAttrTemplate("hidden_dim", "int"),
            AbiAttrTemplate("top_k", "int"),
            AbiAttrTemplate("active_num", "int"),
            AbiAttrTemplate("expert_num", "int"),
            AbiAttrTemplate("expert_tokens_num_type", "int"),
            AbiAttrTemplate("expert_tokens_num_flag", "bool"),
            AbiAttrTemplate("active_expert_range", "int_array"),
            AbiAttrTemplate("quant_mode", "int"),
            AbiAttrTemplate("drop_pad_mode", "int"),
            AbiAttrTemplate("row_idx_type", "int"),
        ),
        callsite_fixed_attrs=(
            _fixed("drop_pad_mode", 0, "int", "_310p/fused_moe/token_dispatcher.py", 71),
            _fixed("quant_mode", -1, "int", "_310p/fused_moe/token_dispatcher.py", 73),
            _fixed("row_idx_type", 0, "int", "_310p/fused_moe/token_dispatcher.py", 74),
        ),
        arity_variants=(
            AbiArityVariant(
                2,
                2,
                ("x", "expert_idx"),
                ("expanded_x", "expanded_row_idx"),
                "Two-output capture",
            ),
        ),
        notes="The pinned routing modes are from the 310P dispatcher.",
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_rotary_mul",
        family="rotary",
        ecosystem="torch_npu",
        inputs=(
            _in("x"),
            _in("r1"),
            _in("r2"),
        ),
        outputs=(_out("out", c_name="y"),),
        attrs=(
            AbiAttrTemplate("head_dim", "int"),
            AbiAttrTemplate("rotary_mode", "str"),
        ),
        callsite_fixed_attrs=(_fixed("rotary_mode", "interleave", "str", "ops/rope_dsv4.py", 400),),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_transpose_batchmatmul",
        family="matrix",
        ecosystem="torch_npu",
        inputs=(
            _in("x1"),
            _in("x2"),
        ),
        outputs=(_out("out", c_name="y"),),
        attrs=(
            AbiAttrTemplate("m", "int"),
            AbiAttrTemplate("n", "int"),
            AbiAttrTemplate("k", "int"),
            AbiAttrTemplate("transpose_b", "bool", required=True),
            AbiAttrTemplate("perm_x1", "int_array"),
            AbiAttrTemplate("perm_x2", "int_array"),
            AbiAttrTemplate("perm_y", "int_array"),
        ),
        callsite_fixed_attrs=(
            _fixed("perm_x1", (1, 0, 2), "int_array", "attention/mla_v1.py", 1280),
            _fixed("perm_y", (1, 0, 2), "int_array", "attention/mla_v1.py", 1280),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_moe_gating_top_k",
        family="moe_routing",
        ecosystem="torch_npu",
        aliases=("MoeGatingTopK",),
        inputs=(_in("x"), _in("bias", "weight", optional=True)),
        outputs=(_out("y"), _out("expert_idx", "index"), _out("out")),
        attrs=(
            AbiAttrTemplate("k", "int", required=True),
            AbiAttrTemplate("k_group", "int"),
            AbiAttrTemplate("group_count", "int"),
            AbiAttrTemplate("group_select_mode", "int"),
            AbiAttrTemplate("renorm", "int"),
            AbiAttrTemplate("norm_type", "int"),
            AbiAttrTemplate("out_flag", "bool"),
            AbiAttrTemplate("routed_scaling_factor", "float"),
            AbiAttrTemplate("eps", "float"),
        ),
        callsite_fixed_attrs=(
            _fixed("group_select_mode", 1, "int", "ops/fused_moe/router/fused_topk_router.py", 304),
            _fixed("out_flag", False, "bool", "ops/fused_moe/router/fused_topk_router.py", 307),
            _fixed("eps", 1e-20, "float", "ops/fused_moe/router/fused_topk_router.py", 309),
        ),
    ),
    AbiSignatureTemplate(
        abi_id="torch_npu.npu_chunk_gated_delta_rule",
        family="linear_attention",
        ecosystem="torch_npu",
        inputs=(
            _in("q"),
            _in("k"),
            _in("v"),
            _in("beta"),
            _in("g"),
            _in("initial_state", "kv_cache"),
            _in("actual_seq_lengths", "seq_lens"),
        ),
        outputs=(_out("o"), _out("final_state", "kv_cache")),
        attrs=(AbiAttrTemplate("scale", "float"),),
        notes="vllm-ascend:vllm_ascend/attention/gdn.py#L478",
    ),
    AbiSignatureTemplate(
        abi_id="fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd",
        family="linear_attention",
        ecosystem="fla_npu",
        aliases=("fla_npu::chunk_gated_delta_rule",),
        inputs=(
            _in("q"),
            _in("k"),
            _in("v"),
            _in("g"),
            _in("beta"),
            _in("initial_state", "kv_cache"),
        ),
        outputs=(_out("output"), _out("final_state", "kv_cache", optional=True)),
        attrs=(
            AbiAttrTemplate("output_final_state", "bool"),
            AbiAttrTemplate("chunk_size", "int"),
            AbiAttrTemplate("cu_seqlens", "int_array"),
            AbiAttrTemplate("chunk_indices", "int_array"),
            AbiAttrTemplate("scale", "float"),
            AbiAttrTemplate("layout", "str"),
            AbiAttrTemplate("use_exp2", "bool"),
            AbiAttrTemplate("use_qk_l2norm_in_kernel", "bool"),
            AbiAttrTemplate("use_beta_sigmoid_in_kernel", "bool"),
            AbiAttrTemplate("allow_neg_eigval", "bool"),
            AbiAttrTemplate("disable_recompute", "bool"),
            AbiAttrTemplate("state_v_first", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed("output_final_state", True, "bool", "device/device_op.py", 1061),
            _fixed("use_qk_l2norm_in_kernel", True, "bool", "device/device_op.py", 1068),
            _fixed("allow_neg_eigval", False, "bool", "device/device_op.py", 1070),
            _fixed("state_v_first", True, "bool", "device/device_op.py", 1072),
        ),
        notes="vLLM-Ascend projects the first two return values.",
    ),
    AbiSignatureTemplate(
        abi_id="fla_npu.ops.ascendc.recurrent_gated_delta_rule",
        family="linear_attention",
        ecosystem="fla_npu",
        aliases=("fla_npu::fused_recurrent_gdn",),
        inputs=(
            _in("query"),
            _in("key"),
            _in("value"),
            _in("state", "kv_cache"),
            _in("g"),
            _in("beta"),
            _in("actual_seq_lengths", "seq_lens"),
            _in("ssm_state_indices", "index"),
            _in("num_accepted_tokens", "seq_lens", optional=True),
            _in("A_log", "weight", optional=True),
            _in("dt_bias", "weight", optional=True),
        ),
        outputs=(_out("out"),),
        attrs=(
            AbiAttrTemplate("scale", "float"),
            AbiAttrTemplate("use_qk_l2norm_in_kernel", "bool"),
            AbiAttrTemplate("use_gate_in_kernel", "bool"),
            AbiAttrTemplate("use_beta_sigmoid_in_kernel", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed("use_qk_l2norm_in_kernel", True, "bool", "attention/gdn.py", 895),
            _fixed("use_gate_in_kernel", True, "bool", "attention/gdn.py", 896),
            _fixed("use_beta_sigmoid_in_kernel", True, "bool", "attention/gdn.py", 897),
        ),
        notes="The fusion attributes apply to the fused decode branch. State is passed in place.",
    ),
    AbiSignatureTemplate(
        abi_id="fla_npu::layer_norm_gated_fwd_kernel",
        family="norm",
        ecosystem="fla_npu",
        inputs=(
            _in("x"),
            _in("g"),
            _in("w", "weight", optional=True),
            _in("b", "weight", optional=True),
            _in("residual", optional=True),
        ),
        outputs=(
            _out("y"),
            _out("residual_out", optional=True),
            _out("mean", optional=True),
            _out("rstd"),
        ),
        attrs=(
            AbiAttrTemplate("eps", "float", required=True),
            AbiAttrTemplate("T", "int", required=True),
            AbiAttrTemplate("NS", "int", required=True),
            AbiAttrTemplate("D", "int", required=True),
            AbiAttrTemplate("BD", "int", required=True),
            AbiAttrTemplate("BT", "int", required=True),
            AbiAttrTemplate("ACTIVATION", "int", required=True),
            AbiAttrTemplate("IS_RMS_NORM", "bool", required=True),
            AbiAttrTemplate("STORE_RESIDUAL_OUT", "bool", required=True),
            AbiAttrTemplate("HAS_RESIDUAL", "bool", required=True),
            AbiAttrTemplate("HAS_WEIGHT", "bool", required=True),
            AbiAttrTemplate("HAS_BIAS", "bool", required=True),
        ),
        notes="flash-linear-attention:fla/modules/norm/triton_ascend/fused_norm_gate.py#L144",
    ),
)

__all__ = ["TEMPLATES"]
