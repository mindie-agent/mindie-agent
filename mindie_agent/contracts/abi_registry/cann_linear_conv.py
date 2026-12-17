# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tensor and scalar ABI templates for CANN linear attention, residual mixing and cache transfer.

[Role]
  Describe CANN and vLLM-Ascend convolution, GDN, KDA, and residual mixer ABIs.
[Invariants]
  Native slots follow upstream declarations and profiler slots follow capture order.
[Timeouts & Locks]
  No waits, timers, or locks.
[Side-Effect Policy]
  Assemble immutable templates in memory without I/O.
"""

from dataclasses import replace

from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)


def _input(
    name: str, c_name: str, role: str = "activation", *, optional: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "input", role, optional, undefined_means_null=optional)


def _output(
    name: str, c_name: str, role: str = "activation", *, optional: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "output", role, optional, undefined_means_null=optional)


# The legacy unsuffixed matrix entry points to op-plugin, which is absent from
# the provided upstream checkouts. Keep its existing capture signature.
_CAUSAL_CONV = AbiSignatureTemplate(
    "aclnnCausalConv1d",
    "recurrent",
    "cann_aclnn",
    inputs=(
        _input("x", "x"),
        _input("weight", "weight", "weight"),
        _input("conv_states", "convStates", "kv_cache"),
        _input("bias", "bias", optional=True),
    ),
    outputs=(_output("y", "y"),),
    notes="Legacy simulator projection backed by the shipping probe and wrapper metadata.",
)

# ops-transformer/attention/chunk_gated_delta_rule/op_host/op_api/aclnn_chunk_gated_delta_rule.h:37
_CHUNK_GDN = AbiSignatureTemplate(
    "aclnnChunkGatedDeltaRule",
    "linear_attention",
    "cann_aclnn",
    aliases=("aclnnChunkGatedDeltaRuleGetWorkspaceSize",),
    inputs=(
        _input("query", "query"),
        _input("key", "key"),
        _input("value", "value"),
        _input("beta", "beta"),
        _input("initial_state", "initialState", "kv_cache"),
        _input("actual_seq_lengths", "actualSeqLengths", "seq_lens"),
        _input("g", "gOptional", optional=True),
    ),
    outputs=(_output("out", "out"), _output("final_state", "finalState", "kv_cache")),
    attrs=(AbiAttrTemplate("scale_value", "float", required=True),),
    notes="Shipping graph call with query/key/value/beta, initial state, sequence lengths and optional g.",
)

# ops-transformer/attention/recurrent_gated_delta_rule/op_api/aclnn_recurrent_gated_delta_rule.h:39
_RECURRENT_GDN = AbiSignatureTemplate(
    "aclnnRecurrentGatedDeltaRule",
    "linear_attention",
    "cann_aclnn",
    inputs=(
        _input("query", "query"),
        _input("key", "key"),
        _input("value", "value"),
        _input("beta", "beta"),
        _input("state", "stateRef", "kv_cache"),
        _input("actual_seq_lengths", "actualSeqLengths", "seq_lens"),
        _input("ssm_state_indices", "ssmStateIndices", "index"),
        _input("g", "g", optional=True),
        _input("gk", "gk", optional=True),
        _input("num_accepted_tokens", "numAcceptedTokens", "seq_lens", optional=True),
    ),
    outputs=(_output("out", "out"),),
    attrs=(AbiAttrTemplate("scale_value", "float", required=True),),
    notes="State is updated in place through stateRef.",
)

# The historical strategy IDs and experimental Fwd use the OpDef's slot
# spellings and graph-defaulted scale.
_CHUNK_GDN_FWD = replace(
    _CHUNK_GDN,
    abi_id="aclnnChunkGatedDeltaRuleFwd",
    aliases=(),
    inputs=(
        *_CHUNK_GDN.inputs[:4],
        _input("initial_state", "initial_state", "kv_cache"),
        _input("actual_seq_lengths", "actual_seq_lengths", "seq_lens"),
        _input("g", "g", optional=True),
    ),
    outputs=(_output("out", "out"), _output("final_state", "final_state", "kv_cache")),
    attrs=(AbiAttrTemplate("scale_value", "float"),),
    notes=(
        "ops-transformer:experimental/attention/chunk_gated_delta_rule/"
        "op_host/chunk_gated_delta_rule_def.cpp#L18"
    ),
)

_KDA_INPUTS = (
    _input("q", "q"),
    _input("k", "k"),
    _input("v", "v"),
    _input("g", "g"),
    _input("beta", "beta"),
)

TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    _CAUSAL_CONV,
    _CHUNK_GDN,
    replace(_CHUNK_GDN_FWD, abi_id="aclnnChunkGatedDeltaRuleArch22"),
    replace(_CHUNK_GDN_FWD, abi_id="aclnnChunkGatedDeltaRuleArch35"),
    _CHUNK_GDN_FWD,
    AbiSignatureTemplate(
        "OffloadSparseCopyOps",
        "comm_fabric_offload",
        "ascendc",
        aliases=("OffloadKVSparseCopyKernel", "OffloadMoeSparseCopyKernel", "memfabric_hybrid.offload.sparse_copy"),
        inputs=(
            _input("src_ptrs", "inputs"), _input("dst_ptrs", "outputs"),
            _input("lengths", "lens"), _input("count", "size"),
        ),
        notes="MemFabric v1.3.0 sparse-copy launcher. Both strategies write through the destination pointers.",
    ),
    AbiSignatureTemplate(
        "OffloadKvExchangeOps",
        "comm_fabric_offload",
        "ascendc",
        aliases=("OffloadKVExchangeKernel", "memfabric_hybrid.offload.kv_exchange_copy"),
        inputs=(_input("metadata", "meta"),),
        notes="MemFabric v1.3.0 KV exchange launcher. The metadata supplies source and destination addresses.",
    ),
    AbiSignatureTemplate(
        "OffloadEntryGatherOps",
        "comm_fabric_offload",
        "ascendc",
        aliases=("OffloadEntryGatherKernel", "memfabric_hybrid.offload.entry_gather"),
        inputs=(_input("ids", "ids"), _input("dst", "dst", "kv_cache"), _input("count", "count")),
        attrs=(
            AbiAttrTemplate("pool_gva", "int", required=True),
            AbiAttrTemplate("slot_stride", "int", required=True),
            AbiAttrTemplate("entry_bytes", "int", required=True),
            AbiAttrTemplate("rows_per_slot", "int", required=True),
        ),
        notes="MemFabric v1.3.0 entry-gather launcher. Writes the gathered bytes to dst.",
    ),
    _RECURRENT_GDN,
    AbiSignatureTemplate(
        "aclnnTextGatedResidual",
        "hyper_connections",
        "cann_aclnn",
        aliases=("cann_ops_transformer.text_gated_residual",),
        inputs=(
            _input("x", "x"),
            _input("w_down", "wDown", "weight"),
            _input("w_up", "wUp", "weight"),
            _input("w_gate", "wGateOptional", "weight", optional=True),
            _input("gamma", "gammaOptional", "weight", optional=True),
        ),
        outputs=(
            _output("mixed", "mixed"),
            _output("inject", "injectOptional", optional=True),
            _output("inv_rms", "invRmsOptional", "workspace", optional=True),
            _output("down_pre_act", "downPreActOptional", "workspace", optional=True),
            _output("up_pre_act", "upPreActOptional", "workspace", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("channels", "int", required=True),
            AbiAttrTemplate("eps", "float", required=True),
            AbiAttrTemplate("need_backward", "bool", required=True),
        ),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "need_backward",
                False,
                "bool",
                "vllm-ascend:vllm_ascend/models/qwen4_exp/hc_fused.py#L81",
            ),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnCausalConv1dFn",
        "recurrent",
        "cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("weight", "weight", "weight"),
            _input("conv_states", "convStatesRef", "kv_cache"),
            _input("bias", "biasOptional", optional=True),
            _input("query_start_loc", "queryStartLocOptional", "seq_lens", optional=True),
            _input("cache_indices", "cacheIndicesOptional", "index", optional=True),
            _input("initial_state_mode", "initialStateModeOptional", optional=True),
            _input(
                "block_idx_first_scheduled_token",
                "blockIdxFirstScheduledTokenOptional",
                "index",
                optional=True,
            ),
            _input(
                "block_idx_last_scheduled_token",
                "blockIdxLastScheduledTokenOptional",
                "index",
                optional=True,
            ),
            _input("initial_state_idx", "initialStateIdxOptional", "index", optional=True),
            _input("num_computed_tokens", "numComputedTokensOptional", "seq_lens", optional=True),
        ),
        outputs=(_output("y", "y"),),
        attrs=(
            AbiAttrTemplate("activation", "str", required=True),
            AbiAttrTemplate("null_block_id", "int", required=True),
            AbiAttrTemplate("block_size_to_align", "int", required=True),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnCausalConv1dUpdate",
        "recurrent",
        "cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("weight", "weight", "weight"),
            _input("conv_states", "convStatesRef", "kv_cache"),
            _input("bias", "biasOptional", optional=True),
            _input("query_start_loc", "queryStartLocOptional", "seq_lens", optional=True),
            _input("cache_indices", "cacheIndicesOptional", "index", optional=True),
            _input("num_accepted_tokens", "numAcceptedTokensOptional", "seq_lens", optional=True),
            _input(
                "block_idx_last_scheduled_token",
                "blockIdxLastScheduledTokenOptional",
                "index",
                optional=True,
            ),
            _input("initial_state_idx", "initialStateIdxOptional", "index", optional=True),
        ),
        outputs=(_output("y", "y"),),
        attrs=(
            AbiAttrTemplate("activation", "str", required=True),
            AbiAttrTemplate("null_block_id", "int", required=True),
            AbiAttrTemplate("max_query_len", "int", required=True),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnCausalConv1dV310",
        "recurrent",
        "vllm_ascend_csrc",
        aliases=("_C_ascend.npu_causal_conv1d_310",),
        inputs=(
            _input("x", "x"),
            _input("weight", "weight", "weight"),
            _input("bias", "bias", optional=True),
            _input("conv_states", "conv_states", "kv_cache"),
            _input("query_start_loc", "query_start_loc", "seq_lens", optional=True),
            _input("cache_indices", "cache_indices", "index", optional=True),
            _input("initial_state_mode", "initial_state_mode", optional=True),
            _input("num_accepted_tokens", "num_accepted_tokens", "seq_lens", optional=True),
        ),
        outputs=(_output("output", "output"),),
        attrs=(
            AbiAttrTemplate("activation_mode", "int", required=True),
            AbiAttrTemplate("pad_slot_id", "int", required=True),
            AbiAttrTemplate("run_mode", "int", required=True),
        ),
        notes="The vLLM-Ascend GDN call selects run_mode 0 for prefill and 1 for decode.",
    ),
    replace(
        _RECURRENT_GDN,
        abi_id="aclnnRecurrentGatedDeltaRuleV310",
        ecosystem="vllm_ascend_csrc",
        aliases=("_C_ascend.npu_recurrent_gated_delta_rule_310",),
    ),
    AbiSignatureTemplate(
        "aclnnChunkGatedDeltaRuleComputeWy",
        "linear_attention",
        "cann_aclnn",
        inputs=_KDA_INPUTS,
        outputs=(
            _output("q_kernel_out", "qKernelOut"),
            _output("k_kernel_out", "kKernelOut"),
            _output("w_kernel_out", "wKernelOut"),
            _output("u_kernel_out", "uKernelOut"),
            _output("g_kernel_out", "gKernelOut"),
        ),
        attrs=(AbiAttrTemplate("chunk_size", "int", required=True),),
        notes=(
            "ops-transformer:experimental/attention/chunk_gated_delta_rule_compute_wy/"
            "op_api/aclnn_chunk_gated_delta_rule_compute_wy.h#L20"
        ),
    ),
    AbiSignatureTemplate(
        "aclnnChunkKdaFwd",
        "linear_attention",
        "cann_aclnn",
        inputs=(
            *_KDA_INPUTS,
            _input("a_log", "aLogOptional", optional=True),
            _input("dt_bias", "dtBiasOptional", optional=True),
            _input("initial_state", "initialStateOptional", "kv_cache", optional=True),
        ),
        outputs=(
            _output("attn_out", "attnOut"),
            _output("final_state", "finalStateOut", "kv_cache", optional=True),
            _output("gk", "gkOut", "workspace", optional=True),
            _output("aqk", "aqkOut", "workspace", optional=True),
            _output("akk", "akkOut", "workspace", optional=True),
            _output("w", "wOut", "workspace", optional=True),
            _output("u", "uOut", "workspace", optional=True),
            _output("qg", "qgOut", "workspace", optional=True),
            _output("kg", "kgOut", "workspace", optional=True),
            _output("v_new", "vNewOut", "workspace", optional=True),
            _output("h", "hOut", "kv_cache", optional=True),
        ),
        attrs=(
            AbiAttrTemplate("cu_seqlens", "int_array"),
            AbiAttrTemplate("chunk_indices", "int_array"),
            AbiAttrTemplate("layout", "str", required=True),
            AbiAttrTemplate("scale", "float", required=True),
            AbiAttrTemplate("chunk_size", "int", required=True),
            AbiAttrTemplate("safe_gate", "bool", required=True),
            AbiAttrTemplate("lower_bound", "float", required=True),
            AbiAttrTemplate("use_gate_in_kernel", "bool", required=True),
            AbiAttrTemplate("state_v_first", "bool", required=True),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnMhcPreSinkhorn",
        "hyper_connections",
        "cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("phi", "phi", "weight"),
            _input("alpha", "alpha", "scale"),
            _input("bias", "bias"),
        ),
        outputs=(
            _output("hin", "hin"),
            _output("h_post", "hPost"),
            _output("h_res", "hRes"),
            _output("h_pre", "hPre"),
            _output("hc_before_norm", "hcBeforeNorm", "workspace"),
            _output("inv_rms", "invRms", "workspace"),
            _output("sum_out", "sumOut", "workspace"),
            _output("norm_out", "normOut", "workspace"),
        ),
        attrs=(
            AbiAttrTemplate("hc_mult", "int", required=True),
            AbiAttrTemplate("num_iters", "int", required=True),
            AbiAttrTemplate("hc_eps", "float", required=True),
            AbiAttrTemplate("norm_eps", "float", required=True),
            AbiAttrTemplate("need_backward", "bool", required=True),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnMhcPost",
        "hyper_connections",
        "cann_aclnn",
        inputs=(
            _input("x", "x"),
            _input("h_res", "hRes"),
            _input("h_out", "hOut"),
            _input("h_post", "hPost"),
        ),
        outputs=(_output("out", "out"),),
    ),
)

__all__ = ["TEMPLATES"]
