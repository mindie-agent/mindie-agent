# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed input and observation labels shared by offline Sim tests."""

from enum import StrEnum
from os import getenv


class Switch(StrEnum):
    DISABLED = "0"
    ENABLED = "1"


def live_npu_enabled() -> bool:
    return getenv("MINDIE_LIVE_NPU") == Switch.ENABLED


class ObservedPort(StrEnum):
    NORM_WEIGHT = "norm_weight"
    PAYLOAD = "payload"
    PREV_PTR = "prev_ptr"
    SCALE_A = "scale_a"
    STATE_CACHE = "state_cache"


class ObservedStage(StrEnum):
    ANTIQUANT = "antiquant"
    COMPRESSOR_NORM_ROPE = "compressor_norm_rope"
    CUBE_0 = "cube_0"
    EXPERT_DOWN = "expert_down"
    EXPERT_QUEUE_READY = "expert_queue_ready"
    FIXPIPE_TO_GM = "fixpipe_to_gm"
    GROUP_TILING = "group_tiling"
    LOAD = "load"
    OPERANDS_TO_L0 = "operands_to_l0"
    OPERANDS_TO_L0_2 = "operands_to_l0_2"
    QUANT_SCORE_SELECT = "quant_score_select"
    QUANTIZE_ROWS = "quantize_rows"
    SCALE_TRANSPOSE_INDICES = "scale_transpose_indices"
    SCORE_POOLED_KEYS = "score_pooled_keys"
    SPLIT_MERGE = "split_merge"
    STORE_INDEX_OUTPUT = "store_index_output"
    STORE_POOL_SCORES = "store_pool_scores"
    UNPACK_BANK = "unpack_bank"
    UNPACK_CHANNEL_SCALES = "unpack_channel_scales"
    UNPACK_WEIGHT = "unpack_weight"


class ObservedKernel(StrEnum):
    ALL_GATHER = "HcclAllGather"
    SEND = "HcclSend"
    ADD_RMS_NORM_BIAS = "_C_ascend.add_rms_norm_bias"
    FUSED_EH_NORM = "_fused_eh_norm_kernel"
    ALL_REDUCE_AICPU = "hcom_allReduce_AicpuKernel"


class ObservedOp(StrEnum):
    MC2_PROTOCOL = "mc2_protocol"
    SEND = "send"


class PhysicalTier(StrEnum):
    D2D_INTER_NODE = "d2d_inter_node"
    D2D_INTER_POD = "d2d_inter_pod"
    D2D_INTRA_PACKAGE = "d2d_intra_package"


class DraftOp(StrEnum):
    ACCEPT = "accept"
    DRAFT0_ALIGNED_LOGITS = "draft0.aligned_logits"
    DRAFT0_HIDDEN_GATHER = "draft0.hidden_gather"
    DRAFT0_LM_HEAD = "draft0.lm_head"
    DRAFT0_LM_HEAD_PAD = "draft0.lm_head_pad"
    DRAFT0_PROPOSALS = "draft0.proposals"
    DRAFT0_VOCAB_EXCHANGE = "draft0.vocab_exchange"
    DRAFT_PREFILL_PROPOSALS = "draft_prefill.proposals"
    DRAFT_PREFILL_SAMPLE = "draft_prefill.sample"


class DraftStage(StrEnum):
    COMPUTE_SLOT_MAPPINGS_KERNEL_READ = "_compute_slot_mappings_kernel.read"
    RESAMPLE_KERNEL_SFU = "_resample_kernel.sfu"
    RESAMPLE_KERNEL_WRITE = "_resample_kernel.write"


class AttentionComm(StrEnum):
    REDUCE = "s0.l0.attn_allreduce"
    AICPU = "s0.l0.attn_allreduce.aicpu_comm"


class ExpansionOrigin(StrEnum):
    STACK_POLICY = "stack_policy"


class EngineBackend(StrEnum):
    C = "c"
    C_NATIVE = "c_native"


class LocalOperands(StrEnum):
    BOTH = "both"
