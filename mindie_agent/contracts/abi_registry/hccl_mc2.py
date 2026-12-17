# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""HCCL collective and MC2 communication-compute signatures.

[Role]
  Declare SIG-05 tensor slots, native attributes, and verified framework literals.

[Invariants]
  Preserve profiler slot order and resolve each simulator ABI and native symbol.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Assemble immutable templates in memory without runtime I/O.
"""

from __future__ import annotations

from ..abi_invocation import AbiAttrKind
from ..abi_signature_types import (
    AbiArityVariant,
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)

P2P_CAPTURE_PREFIXES = (
    ("hcom_send_", "HcclSend"),
    ("hcom_receive_", "HcclRecv"),
    ("hcom_recv_", "HcclRecv"),
)
DISPATCH_FFN_COMBINE = "aclnnDispatchFFNCombine"
DISPATCH_FFN_COMBINE_W4A8 = "aclnnDispatchFFNCombineW4A8"
DISPATCH_FFN_COMBINE_BF16 = "aclnnDispatchFFNCombineBF16"
DISPATCH_FFN_COMBINE_BF16_KERNEL = "DispatchFFNCombineBF16"


def _in(
    name: str,
    c_name: str,
    role: str = "activation",
    *,
    optional: bool = False,
    is_list: bool = False,
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "input", role, optional, is_list, optional and not is_list)


def _out(
    name: str, c_name: str, role: str = "activation", *, optional: bool = False
) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, c_name, "output", role, optional, undefined_means_null=optional)


def _attr(name: str, kind: AbiAttrKind = "int", *, required: bool = False) -> AbiAttrTemplate:
    return AbiAttrTemplate(name, kind, required)


# hccl:include/hccl.h. Retain torch.distributed tensor names for profiler captures.
_COLLECTIVE_ATTRS = (
    _attr("comm_op", "str"),
    _attr("world_size", required=True),
    _attr("dtype", "str"),
    _attr("payload_bytes"),
    _attr("group", "str"),
)
_SEND_INPUTS = (_in("input", "sendBuf"),)
_RECV_OUTPUTS = (_out("output", "recvBuf"),)
_REDUCE_OP = _attr("reduce_op", "str")

# ops-transformer:mc2/{all_gather_matmul_v2,matmul_reduce_scatter_v2,matmul_all_reduce}/op_api.
_MATMUL_INPUTS = (
    _in("input", "x1"),
    _in("weight", "x2", "weight"),
    _in("bias", "bias", optional=True),
)
_SCALED_MATMUL_INPUTS = (
    *_MATMUL_INPUTS,
    _in("x1_scale", "x1Scale", "scale", optional=True),
    _in("x2_scale", "x2Scale", "scale", optional=True),
    _in("quant_scale", "quantScale", "scale", optional=True),
)
_MATMUL_ATTRS = (
    _attr("comm_op", "str"),
    _attr("world_size", required=True),
    _attr("m"),
    _attr("n"),
    _attr("k"),
    _attr("transpose_b", "bool"),
    _attr("group", "str"),
    _attr("comm_turn"),
    _attr("stream_mode"),
)
_SCALED_MATMUL_ATTRS = (
    *_MATMUL_ATTRS,
    _attr("block_size"),
    _attr("group_size"),
    _attr("comm_mode", "str"),
)
_MATMUL_OUTPUT = _out("output", "output")
_MATMUL_PROJECTION = AbiArityVariant(
    3, 1, ("input", "weight", "bias"), ("output",), "Simulator matmul projection"
)
_MATMUL_NO_BIAS_PROJECTION = AbiArityVariant(
    2, 1, ("input", "weight"), ("output",), "Simulator matmul projection without bias"
)

# ops-transformer:mc2/moe_distribute_{dispatch,combine}_v2/op_api, V2 and V3 headers.
_MOE_ATTRS = (
    _attr("comm_op", "str"),
    _attr("tokens"),
    _attr("hidden_dim"),
    _attr("world_size", required=True),
    _attr("top_k"),
    _attr("group_ep", "str"),
    _attr("ep_world_size"),
    _attr("ep_rank_id"),
    _attr("moe_expert_num"),
    _attr("group_tp", "str"),
    _attr("tp_world_size"),
    _attr("tp_rank_id"),
    _attr("expert_shard_type"),
    _attr("shared_expert_num"),
    _attr("shared_expert_rank_num"),
    _attr("global_bs"),
)
_DISPATCH_ATTRS = (
    *_MOE_ATTRS,
    _attr("quant_mode"),
    _attr("expert_token_nums_type"),
    _attr("comm_alg", "str"),
)
_COMBINE_ATTRS = (
    *_MOE_ATTRS,
    _attr("out_dtype"),
    _attr("comm_quant_mode"),
    _attr("group_list_type"),
    _attr("comm_alg", "str"),
)
_EXTRA_EXPERT_ATTRS = (
    _attr("zero_expert_num"),
    _attr("copy_expert_num"),
    _attr("const_expert_num"),
)
_DISPATCH_INPUTS = (
    _in("x", "x"),
    _in("expert_ids", "expertIds"),
    _in("scales", "scalesOptional", "scale", optional=True),
    _in("x_active_mask", "xActiveMaskOptional", optional=True),
    _in("expert_scales", "expertScalesOptional", "scale", optional=True),
)
_DISPATCH_OUTPUTS = (
    _out("expand_x_out", "expandXOut"),
    _out("dynamic_scales_out", "dynamicScalesOut", "scale"),
    _out("assist_info_for_combine_out", "assistInfoForCombineOut", "workspace"),
    _out("expert_token_nums_out", "expertTokenNumsOut", "seq_lens"),
    _out("ep_recv_counts_out", "epRecvCountsOut", "workspace"),
    _out("tp_recv_counts_out", "tpRecvCountsOut", "workspace"),
    _out("expand_scales_out", "expandScalesOut", "scale"),
)
_COMBINE_INPUTS = (
    _in("expand_x", "expandX"),
    _in("expert_ids", "expertIds"),
    _in("assist_info_for_combine", "assistInfoForCombine"),
    _in("ep_send_counts", "epSendCounts"),
    _in("expert_scales", "expertScales", "scale"),
    _in("tp_send_counts", "tpSendCountsOptional", optional=True),
    _in("x_active_mask", "xActiveMaskOptional", optional=True),
    _in("activation_scale", "activationScaleOptional", "scale", optional=True),
    _in("weight_scale", "weightScaleOptional", "scale", optional=True),
    _in("group_list", "groupListOptional", "group_list", optional=True),
    _in("expand_scales", "expandScalesOptional", "scale", optional=True),
    _in("shared_expert_x", "sharedExpertXOptional", optional=True),
)
_ELASTIC_INFO = _in("elastic_info", "elasticInfoOptional", optional=True)
_COMBINE_OUTPUTS = (_out("x_out", "xOut"),)
_TOKEN_DISPATCHER = "vllm-ascend:vllm_ascend/ops/fused_moe/token_dispatcher.py"
_DISPATCH_FIXED = (
    CallsiteFixedAttr("vllm-ascend", "expert_shard_type", 0, "int", f"{_TOKEN_DISPATCHER}#L185"),
    CallsiteFixedAttr(
        "vllm-ascend", "shared_expert_rank_num", 0, "int", f"{_TOKEN_DISPATCHER}#L186"
    ),
)
_COMBINE_FIXED = (
    CallsiteFixedAttr("vllm-ascend", "expert_shard_type", 0, "int", f"{_TOKEN_DISPATCHER}#L313"),
    CallsiteFixedAttr(
        "vllm-ascend", "shared_expert_rank_num", 0, "int", f"{_TOKEN_DISPATCHER}#L314"
    ),
)
_DISPATCH_NOTES = (
    "vLLM-Ascend selects expert_token_nums_type and quant_mode from the quantization path."
)
_COMBINE_NOTES = "vLLM-Ascend selects comm_quant_mode from configuration and the quantization path."

# ops-transformer:mc2/{allto_all_all_gather_batch_mat_mul,batch_mat_mul_reduce_scatter_allto_all}/op_api.
_BATCH_MATMUL_INPUTS = (
    _in("x", "x"),
    _in("weight", "weight", "weight"),
    _in("bias", "biasOptional", optional=True),
)
_BATCH_MATMUL_ATTRS = (
    _attr("group_ep", "str", required=True),
    _attr("group_tp", "str", required=True),
    _attr("ep_world_size", required=True),
    _attr("tp_world_size", required=True),
)

TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        "HcclAllGather",
        "collectives",
        "hccl",
        aliases=("allgather", "hcom_allGather", "allgatherAicpuKernel"),
        inputs=_SEND_INPUTS,
        outputs=_RECV_OUTPUTS,
        attrs=(*_COLLECTIVE_ATTRS, _attr("send_count")),
        notes=(
            "hccl:include/hccl.h#L123 takes the element count of each sender's buffer. "
            "vllm-ascend:vllm_ascend/ops/register_custom_ops.py#L68 gathers the padded EP buffers "
            "before trimming rows in the framework."
        ),
    ),
    AbiSignatureTemplate(
        "HcclAllGatherV",
        "collectives",
        "hccl",
        aliases=("hcom_allGatherv", "allgather_vAicpuKernel"),
        inputs=_SEND_INPUTS,
        outputs=_RECV_OUTPUTS,
        attrs=(
            *_COLLECTIVE_ATTRS,
            _attr("send_count"),
            _attr("recv_counts", "int_array"),
            _attr("recv_displacements", "int_array"),
        ),
        notes="hccl@d1efb191685348a7ccb4e684f06a171b4e90baff:src/common/op_graph/ops_proto_hccl.h#L83",
    ),
    AbiSignatureTemplate(
        "HcclAllReduce",
        "collectives",
        "hccl",
        aliases=("hcom_allReduce", "allreduceAicpuKernel"),
        inputs=(_in("tensor", "sendBuf"),),
        attrs=(*_COLLECTIVE_ATTRS, _attr("count"), _REDUCE_OP),
        notes="Profiler captures the in-place torch.distributed projection.",
    ),
    AbiSignatureTemplate(
        "HcclAlltoAll",
        "collectives",
        "hccl",
        aliases=("alltoall", "hcom_alltoall"),
        inputs=_SEND_INPUTS,
        outputs=_RECV_OUTPUTS,
        attrs=(
            *_COLLECTIVE_ATTRS,
            _attr("send_count"),
            _attr("recv_count"),
            _attr("send_type", "str"),
            _attr("recv_type", "str"),
        ),
        notes=(
            "hccl:include/hccl.h#L234 takes send and receive element counts per peer. "
            "vllm-ascend:vllm_ascend/ops/vocab_parallel_embedding.py#L528 exchanges equal per-peer "
            "logit shards before permuting the received buffer into full-vocabulary rows."
        ),
    ),
    AbiSignatureTemplate(
        "HcclAlltoAllV",
        "collectives",
        "hccl",
        aliases=("hcom_alltoallv", "alltoallvAicpuKernel"),
        inputs=_SEND_INPUTS,
        outputs=_RECV_OUTPUTS,
        attrs=(
            *_COLLECTIVE_ATTRS,
            _attr("output_split_sizes", "int_array"),
            _attr("input_split_sizes", "int_array"),
            _attr("send_displacements", "int_array"),
            _attr("recv_displacements", "int_array"),
            _attr("send_type", "str"),
            _attr("recv_type", "str"),
        ),
    ),
    AbiSignatureTemplate(
        "HcclReduceScatter",
        "collectives",
        "hccl",
        aliases=("hcom_reduceScatter", "reduce_scatterAicpuKernel"),
        inputs=_SEND_INPUTS,
        outputs=_RECV_OUTPUTS,
        attrs=(*_COLLECTIVE_ATTRS, _attr("recv_count"), _REDUCE_OP),
    ),
    AbiSignatureTemplate(
        "HcclBroadcast",
        "collectives",
        "hccl",
        aliases=("hcom_broadcast",),
        inputs=(_in("buffer", "buf"),),
        attrs=(*_COLLECTIVE_ATTRS, _attr("count"), _attr("root", required=True)),
        notes="Broadcast uses one buffer in place.",
    ),
    AbiSignatureTemplate(
        "HcclSend",
        "collectives",
        "hccl",
        aliases=("hcom_send",),
        inputs=_SEND_INPUTS,
        attrs=(*_COLLECTIVE_ATTRS, _attr("count"), _attr("dest_rank", required=True)),
    ),
    AbiSignatureTemplate(
        "HcclRecv",
        "collectives",
        "hccl",
        aliases=("hcom_recv", "hcom_receive", "HcclReceive"),
        outputs=_RECV_OUTPUTS,
        attrs=(*_COLLECTIVE_ATTRS, _attr("count"), _attr("src_rank", required=True)),
    ),
    AbiSignatureTemplate(
        "aclnnAllGatherMatmulV2",
        "collectives",
        "hccl",
        aliases=("AllGatherMatmul",),
        inputs=_SCALED_MATMUL_INPUTS,
        outputs=(
            _MATMUL_OUTPUT,
            _out("gather_out", "gatherOut", optional=True),
            _out("amax_out", "amaxOut", "scale", optional=True),
        ),
        attrs=(*_SCALED_MATMUL_ATTRS, _attr("gather_index")),
        arity_variants=(_MATMUL_PROJECTION, _MATMUL_NO_BIAS_PROJECTION),
    ),
    AbiSignatureTemplate(
        "aclnnMatmulReduceScatterV2",
        "collectives",
        "hccl",
        aliases=("MatmulReduceScatter", "MatmulReduceScatterV2"),
        inputs=_SCALED_MATMUL_INPUTS,
        outputs=(_MATMUL_OUTPUT, _out("amax_out", "amaxOutOptional", "scale", optional=True)),
        attrs=(*_SCALED_MATMUL_ATTRS, _REDUCE_OP),
        arity_variants=(_MATMUL_PROJECTION, _MATMUL_NO_BIAS_PROJECTION),
        callsite_fixed_attrs=(
            CallsiteFixedAttr(
                "vllm-ascend",
                "reduce_op",
                "sum",
                "str",
                "vllm-ascend:vllm_ascend/ops/mmrs.py#L184",
            ),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnMatmulAllReduce",
        "collectives",
        "hccl",
        aliases=("MatmulAllReduce",),
        inputs=_MATMUL_INPUTS,
        outputs=(_MATMUL_OUTPUT,),
        attrs=(*_MATMUL_ATTRS, _REDUCE_OP),
    ),
    AbiSignatureTemplate(
        "MoeDistributeDispatchV3",
        "moe_transport",
        "hccl",
        aliases=("npu_moe_distribute_dispatch_v3", "aclnnMoeDistributeDispatchV3"),
        inputs=(*_DISPATCH_INPUTS, _ELASTIC_INFO),
        outputs=_DISPATCH_OUTPUTS,
        attrs=(*_DISPATCH_ATTRS, *_EXTRA_EXPERT_ATTRS),
        callsite_fixed_attrs=_DISPATCH_FIXED,
        notes=(
            f"{_DISPATCH_NOTES} op-plugin:op_plugin/ops/opapi/MoeDistributeDispatchV2KernelOpApi.cpp#L315 "
            "selects the native V3 entry when V3 is available and V4 is unavailable."
        ),
    ),
    AbiSignatureTemplate(
        "aclnnMoeDistributeDispatchV2",
        "moe_transport",
        "hccl",
        aliases=("MoeDistributeDispatchV2", "npu_moe_distribute_dispatch_v2"),
        inputs=_DISPATCH_INPUTS,
        outputs=_DISPATCH_OUTPUTS,
        attrs=_DISPATCH_ATTRS,
        callsite_fixed_attrs=_DISPATCH_FIXED,
        notes=_DISPATCH_NOTES,
    ),
    AbiSignatureTemplate(
        "MoeDistributeCombineV3",
        "moe_transport",
        "hccl",
        aliases=("npu_moe_distribute_combine_v3", "aclnnMoeDistributeCombineV3"),
        inputs=(
            *_COMBINE_INPUTS,
            _ELASTIC_INFO,
            _in("ori_x", "oriXOptional", optional=True),
            _in("const_expert_alpha1", "constExpertAlpha1Optional", optional=True),
            _in("const_expert_alpha2", "constExpertAlpha2Optional", optional=True),
            _in("const_expert_v", "constExpertVOptional", optional=True),
        ),
        outputs=_COMBINE_OUTPUTS,
        attrs=(*_COMBINE_ATTRS, *_EXTRA_EXPERT_ATTRS),
        callsite_fixed_attrs=_COMBINE_FIXED,
        notes=_COMBINE_NOTES,
    ),
    AbiSignatureTemplate(
        "aclnnMoeDistributeCombineV2",
        "moe_transport",
        "hccl",
        aliases=("MoeDistributeCombineV2", "npu_moe_distribute_combine_v2"),
        inputs=_COMBINE_INPUTS,
        outputs=_COMBINE_OUTPUTS,
        attrs=_COMBINE_ATTRS,
        callsite_fixed_attrs=_COMBINE_FIXED,
        notes=_COMBINE_NOTES,
    ),
    AbiSignatureTemplate(
        DISPATCH_FFN_COMBINE_BF16,
        "moe_transport",
        "hccl",
        aliases=(DISPATCH_FFN_COMBINE_BF16_KERNEL,),
        inputs=(
            _in("x", "x"),
            _in("weight1", "weight1", "weight", is_list=True),
            _in("weight2", "weight2", "weight", is_list=True),
            _in("expert_idx", "expertId", "index"),
            _in("scale1", "scale1", "scale", is_list=True),
            _in("scale2", "scale2", "scale", is_list=True),
            _in("probs", "probs"),
        ),
        outputs=(_out("out", "out"), _out("expert_token_nums", "expertTokenNums", "seq_lens")),
        attrs=(
            _attr("group", "str", required=True),
            _attr("max_output_size", required=True),
            _attr("world_size"),
        ),
        notes=(
            "xllm-ops:xllm_ops/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h#L73 "
            "passes group and maxOutputSize. The vLLM-Ascend native workspace entry in "
            "csrc/mc2/dispatch_ffn_combine_bf16/op_host/op_api/aclnn_dispatch_ffn_combine_bf16.h#L24 "
            "also takes worldSize."
        ),
    ),
    AbiSignatureTemplate(
        "aclnnMegaMoe",
        "moe_transport",
        "hccl",
        aliases=("cann_ops_transformer.ops.mega_moe",),
        # ops-transformer:mc2/mega_moe/op_api/aclnn_mega_moe.cpp#L63
        inputs=(
            _in("context", "context", "workspace"),
            _in("x", "x"),
            _in("expert_ids", "topkIds", "index"),
            _in("topk_weights", "topkWeights"),
            _in("w1", "weight1", "weight", is_list=True),
            _in("w2", "weight2", "weight", is_list=True),
            _in("weight_scales1", "weightScales1Optional", "scale", optional=True, is_list=True),
            _in("weight_scales2", "weightScales2Optional", "scale", optional=True, is_list=True),
            _in("bias1", "bias1Optional", optional=True, is_list=True),
            _in("bias2", "bias2Optional", optional=True, is_list=True),
            _in("x_active_mask", "xActiveMaskOptional", optional=True),
            _in("scales", "scalesOptional", "scale", optional=True),
            _in("shared_weight1", "sharedWeight1Optional", "weight", optional=True, is_list=True),
            _in("shared_weight2", "sharedWeight2Optional", "weight", optional=True, is_list=True),
            _in(
                "shared_weight_scales1",
                "sharedWeightScales1Optional",
                "scale",
                optional=True,
                is_list=True,
            ),
            _in(
                "shared_weight_scales2",
                "sharedWeightScales2Optional",
                "scale",
                optional=True,
                is_list=True,
            ),
            _in("shared_bias1", "sharedBias1Optional", optional=True, is_list=True),
            _in("shared_bias2", "sharedBias2Optional", optional=True, is_list=True),
            _in("mask_buffer", "maskBufferOptional", "workspace", optional=True),
        ),
        outputs=(_out("out", "yOut"), _out("expert_token_nums", "expertTokenNumsOut", "seq_lens")),
        attrs=(
            _attr("comm_op", "str"),
            _attr("tokens"),
            _attr("hidden_dim"),
            _attr("world_size", required=True),
            _attr("top_k"),
            _attr("moe_expert_num"),
            _attr("ep_world_size"),
            _attr("ccl_buffer_size"),
            _attr("max_recv_token_num"),
            _attr("dispatch_quant_mode"),
            _attr("dispatch_quant_out_dtype"),
            _attr("shared_expert_quant_out_dtype"),
            _attr("combine_quant_mode"),
            _attr("comm_alg", "str"),
            _attr("num_max_tokens_per_rank"),
            _attr("activation", "str"),
            _attr("activation_params", "float_array"),
            _attr("topo_type"),
            _attr("rank_num_per_server"),
            _attr("topk_weights_type"),
            _attr("combine_comm_mode"),
        ),
        arity_variants=(
            AbiArityVariant(
                4, 1, ("x", "expert_ids", "w1", "w2"), ("out",), "Simulator routed projection"
            ),
        ),
    ),
    AbiSignatureTemplate(
        "aclnnAlltoAllAllGatherBatchMatMul",
        "collectives",
        "hccl",
        aliases=("AlltoAllAllGatherBatchMatMul",),
        inputs=_BATCH_MATMUL_INPUTS,
        outputs=(
            _out("y1_out", "y1Out"),
            _out("y2_out", "y2OutOptional", optional=True),
            _out("y3_out", "y3OutOptional", optional=True),
        ),
        attrs=(*_BATCH_MATMUL_ATTRS, _attr("x_shard_type"), _attr("act_type")),
    ),
    AbiSignatureTemplate(
        "aclnnBatchMatMulReduceScatterAlltoAll",
        "collectives",
        "hccl",
        aliases=("BatchMatMulReduceScatterAlltoAll",),
        inputs=_BATCH_MATMUL_INPUTS,
        outputs=(_out("out", "out"),),
        attrs=(*_BATCH_MATMUL_ATTRS, _attr("y_shard_type")),
    ),
)

__all__ = ["TEMPLATES"]
