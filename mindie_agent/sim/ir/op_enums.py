# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed labels carried by operator declarations."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, TypeAlias, TypeGuard, TypeVar, get_args

from mindie_agent.contracts.abi_registry.symbols import CANN_CALL_NAMESPACE
from mindie_agent.contracts.ir.types import DeploymentRole, Phase

from .bindings import DTypeCode, ModelingError, parse_dtype_code

_Token = TypeVar("_Token", bound=str)


def _parse(raw: str, tokens: tuple[_Token, ...], domain: str) -> _Token:
    for token in tokens:
        if raw == token:
            return token
    raise ModelingError(f"invalid_{domain}:{raw!r}")


class DeviceArch(StrEnum):
    """Compute families with distinct physical execution paths in the leaf programs."""

    A2 = "A2"
    A3 = "A3"
    A5 = "A5"


class OperandName(StrEnum):
    A = "a"
    B = "b"
    BETA = "beta"
    G = "g"
    BIAS = "bias"
    ACTUAL_SEQ_LENGTHS = "actual_seq_lengths"
    BLOCK_TABLE = "block_table"
    C_KV_SCALE = "c_kv_scale"
    CHECKPOINT_STATE = "checkpoint_state"
    CMP_TOPK_LENGTH = "cmp_topk_length"
    COMPACT_INDICES = "compact_indices"
    CU_SEQLENS = "cu_seqlens"
    CU_SEQLENS_Q = "cu_seqlens_q"
    DYNAMIC_SCALES = "dynamic_scales"
    EXPANDED_SCALE = "expanded_scale"
    EXPERT_TOKEN_NUMS = "expert_token_nums"
    GROUP_LIST_CAMEL = "groupList"
    GROUP_LIST = "group_list"
    GROUP_INDEX = "group_index"
    H0 = "h0"
    HT = "ht"
    HIDDEN_STATES = "hidden_states"
    K_SCALE = "k_scale"
    KEY_ANTIQUANT_SCALE = "key_antiquant_scale"
    KEY_SCALE = "key_scale"
    KV_CACHE = "kv_cache"
    KV_LATENT = "kv_latent"
    KV_SCALE = "kv_scale"
    LATENT_CACHE = "latent_cache"
    METADATA = "metadata"
    NUM_ACCEPTED_TOKENS = "num_accepted_tokens"
    ORI_TOPK_LENGTH = "ori_topk_length"
    PAGE_TABLE = "page_table"
    Q_SCALE = "q_scale"
    QSA_INDICES = "qsa_indices"
    QUERY_SCALE = "query_scale"
    QUERY_START_LOC = "query_start_loc"
    SCALE_CACHE = "scale_cache"
    SCORES = "scores"
    SEQ_USED = "seq_used"
    SEQUSED = "seqused"
    SEQUSED_CMP_KV = "seqused_cmp_kv"
    SEQUSED_KV = "seqused_kv"
    SEQUSED_ORI_KV = "seqused_ori_kv"
    SINKS = "sinks"
    SPARSE_BLOCK_COUNT = "sparse_block_count"
    SSM_STATE_INDICES = "ssm_state_indices"
    START_POS = "start_pos"
    STATE_BLOCK_TABLE = "state_block_table"
    STATE_REF = "state_ref"
    TOPK_LENGTH = "topk_length"
    V_DESCALE = "v_descale"
    V_SCALE = "v_scale"
    VALUE_ANTIQUANT_SCALE = "value_antiquant_scale"
    VALUE_SCALE = "value_scale"
    X2 = "x2"
    KV_B_CURRENT = "kv_b_current"
    CACHE = "cache"
    SLOT_INDICES = "slot_indices"
    SLOTS = "slots"
    GAMMA = "gamma"
    RESIDUAL = "residual"
    WEIGHT_ASSIST = "weight_assist"
    WEIGHT_ASSIST_MATRIX = "weight_assist_matrix"
    QUERY_NOPE = "query_nope"
    Q_NOPE = "q_nope"
    QUERY_ROPE = "query_rope"
    Q_ROPE = "q_rope"
    Q_PE = "q_pe"
    LEARNABLE_SINK = "learnable_sink"
    LEARNABLE_SINK_INPUT = "learnable_sink_input"
    PSE_SHIFT = "pse_shift"
    PSE_SHIFT_CAMEL = "pseShift"
    KEY_ROPE = "key_rope"
    ATTENTION_MASK = "attention_mask"
    ATTEN_MASK = "atten_mask"


class TransferPipe(StrEnum):
    AIC = "aic"
    AIV = "aiv"
    FIXPIPE = "fixpipe"
    MTE1 = "mte1"
    MTE2_AIC = "mte2_aic"
    MTE2_AIV = "mte2_aiv"
    MTE3_UB_L1 = "mte3_ub_l1"
    MTE3 = "mte3"
    PIPE_S_ISSUE = "pipe_s_issue"
    PIPE_V_ISSUE = "pipe_v_issue"
    HBM_R = "hbm_r"
    HBM_W = "hbm_w"
    L2 = "l2"
    MTE2_AIV_DRAM = "mte2_aiv_dram"
    MTE2_AIC_DRAM = "mte2_aic_dram"
    UB_WRITE_BYTES = "ub_write_bytes"


class AccessDirection(StrEnum):
    READ = "read"
    WRITE = "write"


class PhysicalLayout(StrEnum):
    ND = "ND"
    FRACTAL_NZ_C0_32 = "FRACTAL_NZ_C0_32"
    C8_MXFP = "C8_MXFP"
    N2TGD = "N2TGD"
    BNSD = "BNSD"
    PACKED_LATENT = "PACKED_LATENT"
    TURBOQUANT_SFA = "TURBOQUANT_SFA"
    TURBOQUANT_V4 = "TURBOQUANT_V4"
    TND = "TND"
    NTD = "NTD"
    PA_BSND = "PA_BSND"
    PA_BBND = "PA_BBND"
    BSND = "BSND"
    BSH = "BSH"
    PA_BNBD = "PA_BNBD"
    PA_NZ = "PA_NZ"


class WeightFormat(StrEnum):
    W4A8 = "w4a8"
    W4A16 = "w4a16"
    W8A8 = "w8a8"


class DTypeAlias(StrEnum):
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT8_E4M3FN = "float8_e4m3fn"
    FLOAT8_E5M2 = "float8_e5m2"
    FP8 = "fp8"
    FP8_E4M3FN = "fp8_e4m3fn"
    INT16 = "int16"
    FLOAT4_E2M1 = "float4_e2m1"
    FP4_E2M1FN = "fp4_e2m1fn"


class ExpertGroupEncoding(StrEnum):
    COUNT = "count"
    CUMSUM = "cumsum"
    KEY_VALUE = "key_value"
    NONE = "none"


class ScalePacking(StrEnum):
    SCALE_OFFSET = "scale_offset"
    COMPACT = "compact"
    PACK1 = "pack1"
    NONE = "none"


class Int4Expansion(StrEnum):
    NONE = "none"
    S4S4 = "s4s4"
    S8S4 = "s8s4"


class QuantizedAttention(StrEnum):
    MXFP8_QFA = "mxfp8_qfa"
    TURBOQUANT_V4 = "turboquant_v4"
    TURBOQUANT_SFA = "turboquant_sfa"


class AttentionStage(StrEnum):
    QK = "qk"
    KEY_LOAD = "key_load"
    SCORE_FIXPIPE = "score_fixpipe"
    PV = "pv"
    VALUE_LOAD = "value_load"
    ONLINE_SOFTMAX = "online_softmax"
    PROBABILITY_MX_QUANT = "probability_mx_quant"
    PROBABILITY_TO_L1 = "probability_to_l1"
    ATTENTION_MX_ANTIQUANT = "attention_mx_antiquant"
    ATTENTION_MX_LOAD = "attention_mx_load"
    ATTENTION_PROBABILITY_PUBLISH = "attention_probability_publish"
    ATTENTION_PV = "attention_pv"
    ATTENTION_QK = "attention_qk"
    ATTENTION_SCORE_PUBLISH = "attention_score_publish"
    ATTENTION_SOFTMAX = "attention_softmax"


class IndexStage(StrEnum):
    SCAN_SCORE_TILES = "scan_score_tiles"
    LOAD_SCORES = "load_scores"


class NativeImplementation(StrEnum):
    PROBABILISTIC_REJECTION = "_probabilistic_rejection_kernel"
    PAGED_MLA_QFA = "paged_mla_qfa"
    QFA_MXFP8_N2TGD = "qfa_mxfp8_n2tgd"
    QFA_MXFP8_TND = "qfa_mxfp8_tnd"
    GQA_INT8_NZ_GATHER_BF16_FIA = "gqa_int8_nz_gather_bf16_fia"
    CHUNK_FWD_KERNEL_O = "chunk_fwd_kernel_o"
    CHUNK_GATED_DELTA_RULE_FWD_KERNEL_H_BLOCKDIM64 = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
    GDN_RECURRENT_OUTPUT = "gdn_recurrent_output"
    SCATTER_ND_UPDATE_SK = "ScatterNdUpdateSk"
    SCATTER_PA_CACHE = "ScatterPaCache"
    FLASH_ATTENTION_GATE = "_flash_attention_gate_kernel"
    PRECOMPUTE_ROPE_COS_SIN_KERNEL = "precompute_rope_cos_sin_kernel"
    MULS_ADD_KERNEL = "muls_add_kernel"
    GBSA_METADATA = "gbsa_metadata"
    TRANSPOSE_BATCH_MATMUL = "torch_npu.npu_transpose_batchmatmul"
    CATLASS_GROUPED_GEMM_BF16 = "catlass_grouped_gemm_bf16"
    SPARSE_FLASH_MLA = "sparse_flash_mla"
    CANN_MIXED_QUANT_SPARSE_FLASH_MLA = "cann_mixed_quant_sparse_flash_mla"
    PAGED_MLA_ATTENTION = "paged_mla_attention"


class TilingTag(StrEnum):
    ALIGNED = "aligned"
    UNALIGNED = "unaligned"
    ASW = "asw"
    MSD_VECTOR_DEQUANT = "msd_vector_dequant"
    MSDCOMPUTENEW = "msdcomputenew"
    TENSOR_API = "tensor_api"
    TENSORAPI = "tensorapi"


class LeafVariant(StrEnum):
    RECOVER_SSM_VERIFY = "recover_ssm_verify"
    DSA_SPARSE_MLA = "dsa_sparse_mla"
    POINTWISE_ALU = "pointwise_alu"


class IndexWrite(StrEnum):
    QUANTIZE = "quantize"
    MXFP4_QUANTIZE = "mxfp4_quantize"


class AlignmentRule(StrEnum):
    MRV2_ALIGNED = "mrv2_aligned"


class ComputeKind(StrEnum):
    RECURRENT = "recurrent"
    VECTOR = "vector"


class ExecutorMode(StrEnum):
    AI_CPU = "AI_CPU"
    SDMA = "SDMA"
    HOST = "HOST"
    HOST_TS = "HOST_TS"
    AIV = "AIV"
    CCU_SCHED = "CCU_SCHED"


class CommunicationEngine(StrEnum):
    AICPU_SDMA = "aicpu_sdma"
    CCU_MS = "ccu_ms"
    CCU_SCHED = "ccu_sched"
    AIV = "aiv"


class CollectiveAlgorithm(StrEnum):
    RECURSIVE_DOUBLING = "recursive_doubling"
    HD = "hd"
    RING = "ring"
    DIRECT = "direct"
    DOUBLE_RING = "double_ring"
    FULLMESH = "fullmesh"
    AUTO = "auto"
    NONE = "none"


class FabricScope(StrEnum):
    NODE = "node"
    INFER = "infer"
    PACKAGE = "package"


class SamplingPolicy(StrEnum):
    TARGET_GREEDY = "target_greedy"


class StepRole(StrEnum):
    TARGET_VERIFY = "target_verify"


class VectorTermKind(StrEnum):
    REDUCE = "reduce"


class VectorOperator(StrEnum):
    MAX = "max"


class LaunchInterface(StrEnum):
    CANN = CANN_CALL_NAMESPACE
    HCCL = "hccl"


class BindingOrigin(StrEnum):
    CALLER = "caller"


class PrimitiveMode(StrEnum):
    DISABLED = "disabled"


class BusPolicy(StrEnum):
    LEGACY_SCALAR = "legacy_scalar"


class QueuePolicy(StrEnum):
    FIFO = "fifo"


class OperandTag(StrEnum):
    SCALE = "scale"


class FabricTransport(StrEnum):
    SIO = "SIO"
    HCCS = "HCCS"
    UB = "UB"


class StateDirection(StrEnum):
    HOST_TO_HBM = "host_to_hbm"
    HBM_TO_HOST = "hbm_to_host"


class FabricProtocol(StrEnum):
    HCCS_DIRECT_K8_MESH = "HCCS_DIRECT_K8_MESH"
    HCCS_SW = "HCCS_SW"


class CollectiveKindCode(StrEnum):
    ALLGATHER = "allgather"
    ALLREDUCE = "allreduce"


class FabricSharing(StrEnum):
    PER_PAIR = "per_pair"


class ReductionOpCode(StrEnum):
    PROD = "prod"


class RateStatus(StrEnum):
    PRESENT = "present"


class ActivationOp(StrEnum):
    CLIPPED_SWIGLU = "clipped_swiglu"
    NONE = "none"
    SWIGLU = "swiglu"
    SITU = "situ"


class ScaleRounding(StrEnum):
    CEIL = "ceil"


class TileFeature(StrEnum):
    PAIRED_MIX = "paired_mix"


AbiRole = Literal["input", "output", "weight", "operand", "parameter", "cache", "state", "scale", "bias", "producer", "consumer", "launch", "compute", "q", "k", "v", "query", "key", "value", "scratch", "workspace"]
ActivationFusionMode = Literal["declared_onchip_handoff", "unfused_situ_eager_chain", "unfused_clipped_swiglu_eager_chain", "fused_clipped_swiglu", "fused_swiglu"]
ActivationKind = Literal["none", "gelu", "gelu_new", "gelu_tanh", "gelu_pytorch_tanh", "quick_gelu", "silu", "situ", "swiglu", "clipped_swiglu", "geglu", "relu", "relu2", "sigmoid", "tanh", "squared_relu", "silu_and_mul", "swish", "swish_glu", "identity", "swiglu_clamped", "swigluoai", "swiglustep"]
AttentionKind = Literal["mha", "gqa", "mqa", "mla", "dsa", "gdn", "kda", "linear", "full", "sliding_window", "sparse", "indexed", "latent", "diffusion", "vision"]
AttentionViewKind = Literal["dense_paged_latent", "mixed_quant_shared_kv", "situ", "paged_gqa", "dense_gqa", "latent_mla", "transpose_batchmatmul", "paged_mla", "indexed_attention", "sparse_mla", "prefill_mla", "dense_gqa_tensor_views", "paged_gqa_tensor_views", "indexed_latent", "input", "output", "query", "shared_kv", "indices"]
BarrierRole = Literal["kv_cache_ready", "input_ready", "shared_cache_dependency", "sequence_parallel_view", "draft_ready", "replica_complete"]
CacheBasis = Literal["hadamard", "identity", "none", "quarot"]
CacheKind = Literal["none", "gqa", "mla", "latent", "index_pool_tail", "indexer", "swa", "recurrent", "engram", "index_scale_store", "index_store", "cache"]
CacheStoreKind = Literal["gqa_kv", "gqa_key", "gqa_value", "keypool_dual", "qsa_index_dual", "region_summary_dual", "dsa_index_carry"]
CaptureProducerScope = Literal["", "target", "draft"]
CachePayloadKind = Literal["block_scale", "row_scale", "payload", "offset", "scale", "key", "value", "payload_rows", "return_rows"]
CachePolicy = Literal["normal", "persistent", "disable", "default", "none", "lru", "reuse", "isolated", "host", "device"]
CapturedExecutionMode = Literal["NONE", "PIECEWISE", "FULL", "DECODE_ONLY_GRAPH_CAPTURE", "FULL_AND_PIECEWISE"]
ClippedSwigluStage = Literal["clamp_gate_up", "clamp_gate", "clamp_up", "gate_sigmoid", "gate_mul", "gate_tanh", "activation", "multiply", "prod_mul", "output"]
CollectiveKind = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast",
    "gather", "scatter", "send", "recv", "sendrecv", "allgatherv", "direct_peer",
]
StepPhase = Literal["prefill", "decode", "mixed", "denoise", "text_encode", "vae_decode", "vision_encode"]
ExecutionPhase = StepPhase | Phase
PcpLanePolicy = Literal["park_extra_lanes", "replica_lanes", "shard_decode_requests"]
KernelFamily = Literal[
    "Copy_Layout", "acceptance", "activation", "adalayernorm", "add", "add_rmsnorm", "add_rmsnorm_quant",
    "ai_cpu_metadata", "aicpu_comm", "alias", "all_gather_matmul", "all_to_all", "all_to_allv", "allgather",
    "allgather_matmul", "allreduce", "alltoall", "alltoallv", "as_strided", "attention", "attention_merge",
    "attention_metadata", "attention_online", "attention_qk", "attention_residual", "attention_score",
    "attn_res_prefix", "barrier", "block_sparse_attention", "broadcast", "cache", "cache_load", "cache_store",
    "cache_transfer", "cast", "causal_conv", "causal_conv1d_fn", "collective", "collectives",
    "compressed_attention", "compute", "confidence", "constant", "contiguous_tensor_move", "conv", "conv1d",
    "conv2d", "conv3d", "copy", "custom", "custom_collective", "dcp", "dcp_attention",
    "dcp_logsumexp_attention_update", "dense", "dequant_swiglu_quant", "dequantize", "diffusion",
    "down_projection", "draft", "dsa", "dsa_sparse_mla", "eagle_ffn", "elementwise", "embedding",
    "engram_apply", "engram_broadcast", "engram_gather", "engram_ids", "engram_quarot_inverse_rotation",
    "engram_query", "engram_rh2d", "event", "exp", "ffn", "fill", "flash_mla", "gate_projection",
    "gate_up_projection", "gated_rmsnorm", "gather", "gather_d", "gdn", "gdn_gating", "gdn_output",
    "gdn_prepare", "gdn_recurrent", "gdn_state", "geglu", "gelu", "gelu_tanh", "gemm", "gemma_rmsnorm", "gqa",
    "graph", "grouped_gemm", "grouped_matmul_swiglu_quant", "grouped_moe", "hccl_boundary", "hccl_local",
    "head", "histogram", "hyper_connections", "index_pool", "index_projection", "index_select", "indexer",
    "indexer_quant_cache", "indexer_slot_manage", "inplace_partial_rotary_mul", "iteration_input", "kda",
    "kda_prefill", "kda_recurrent", "key_pool", "kv_cache_write", "kv_compress", "kv_compress_epilog",
    "kv_offload_d2h", "kv_offload_exchange", "kv_offload_h2d", "launch", "laurel", "layernorm",
    "lightning_indexer", "linear", "linear_attention", "lm_head", "logits", "mamba", "matmul",
    "matmul_reduce_scatter", "matrix", "mc2", "mc2_combine", "mc2_protocol", "mc2_transport", "megamoe",
    "memory", "memory_gate", "mhc", "minimax_indexer", "mla", "mla_attention", "mla_decode", "mla_prolog",
    "mla_prolog_composite", "mlp", "moe", "moe_align", "moe_block", "moe_combine", "moe_dispatch", "moe_ffn",
    "moe_gating_softmax_qwen", "moe_gating_topk", "moe_gating_topk_hash", "moe_gemm", "moe_group_list",
    "moe_grouped_gemm", "moe_init_routing", "moe_routed", "moe_routing", "moe_transport",
    "moe_unpermute_finalize", "mqsmla", "mqsmla_attention", "mqsmla_decode", "mul", "multiply",
    "mx_quant_matrix", "native_fusion", "no_op", "noop", "norm", "norm_activation", "norm_gate", "norm_quant",
    "norm_rope_concat", "normalization", "o_projection", "offload", "other", "output_projection", "p2p",
    "p2p_send_recv", "pad", "paged_attention", "paged_mla", "paged_mla_attention",
    "paired_mla_attention_analytic", "pcp_sparse_mla_prefill", "permute", "permute_view", "ple",
    "ple_projection", "pooled_indexer", "pp_p2p", "prefetch", "prefix_sum", "projection", "projector", "qf",
    "qkv_preprocess", "qkv_projection", "quant_four_over_six_a5", "quant_matmul", "quantize", "recover_ssm",
    "recover_ssm_commit", "recurrent", "recurrent_local", "recurrent_output", "recurrent_scan",
    "recurrent_vector", "recv", "reduce", "reduce_scatter", "rejection_sampler", "release", "relu", "reshape",
    "resident_region", "residual_add", "residual_norm", "rewrite_fused", "rmsnorm", "rmsnorm_quant", "rotary",
    "rotary_embedding", "router", "routing", "sampling", "scatter", "send", "send_recv", "sharedkv",
    "short_convolution", "sibling_projection", "sigmoid", "silu", "silu_mul", "situ", "situ_mx_quant",
    "situ_quantize", "situglu", "slice", "slice_view", "softmax", "sp_allgather", "sp_reduce_scatter",
    "sparse_attention", "sparse_index_remap", "sparse_indexer", "spec_verify", "speculative_acceptance",
    "split", "ssm", "ssm_state_commit", "state_gather", "state_publish", "state_scatter", "state_transfer",
    "super_kernel", "swiglu", "swiglu_clamped", "swiglu_quant", "swiglu_quantize", "swigluoai", "swiglustep",
    "sync", "tanh", "tensor_copy", "tensor_fill", "tensor_materialization", "tensor_move", "tensor_select",
    "tensor_view", "token_commit", "topk", "tp_all_reduce", "tp_allgather", "tp_allreduce",
    "tp_reduce_scatter", "transfer", "transport", "transpose", "transpose_view", "triangular_solve", "triton",
    "unknown", "unpad", "vector", "view", "view_copy", "view_reshape", "vision", "vision_merge",
    "vision_patch_embed", "vision_projector", "vocab_logits", "wait", "zero_fill",
]
CommQuantMode = Literal["", "none", "off", "int8", "fp8", "fp8_e4m3", "mxfp8", "per_token_int8", "per_token", "dynamic_int8", "0", "1", "2", "3", "routed_expert"]
CommStage = Literal["dispatch", "combine", "intra_dispatch", "inter_relay", "intra_relay", "intra_return", "inter_return", "intra", "inter", "gather", "scatter", "reduce", "fused_dispatch_ffn_combine", "mc2_gemm", "intra_gather", "intra_fanout"]
CommitPolicy = Literal["commit", "commit_boundary", "commit_plan", "state_publish", "accepted_prefix", "accepted_only", "last_accepted", "inplace_per_query_checkpoint", "compact_record", "publish", "none"]
ComputeFormatOrigin = Literal["catalog_default", "explicit", "source", "typed", "calibrated", "resolved_generic_fp8", "resolved_native_fp4"]
Dequantization = Literal["none", "static", "dynamic", "deferred", "fused", "fixpipe", "row_scale", "row_column_scale", "groupwise_fused"]
DraftMode = Literal["none", "mtp", "eagle", "eagle3", "ngram", "draft_model", "external", "same_model", "self", "separate", "draft", "inline"]
EmbeddingRole = Literal["vocab", "markov", "draft_query", "position"]
ExecutionClass = Literal["aiv_only", "aic_only", "mixed", "mix", "aicpu", "vector", "cube"]
ExecutionCore = Literal["CCU_SCHED", "aicore_simd", "aicore_simt", "aicore", "aic", "aicpu", "aiv", "mix", "mixed", "host", "simt", "vector", "cube"]
ExecutionIsolation = Literal["isolated", "shared", "disjoint", "none", "process", "device", "stream"]
ExpertSlotWeightKind = Literal["uniform", "probability", "router", "routed", "mask", "none", "one", "score", "down", "gate_up"]
FaQuantMode = Literal["none", "mxfp8_qfa", "qfa", "qsa", "int8", "int8_c8", "fp8", "turboquant_v4", "turboquant_sfa"]
FeatureStatus = Literal["capacity_exceeded", "granted", "unsupported", "disabled", "enabled", "unavailable", "not_applicable", "rejected"]
FfnCategory = Literal["dense", "dense_mlp", "shared_expert", "routed_expert", "expert", "shared", "mlp", "ffn", "mla.o", "mla.q", "mla.q_a", "mla.q_b", "mla.kv_a", "mla.kv_b", "attn.o", "attn.qkv", "other"]
FfnRole = Literal[
    "activation", "down", "gate_up", "gate", "up", "shared", "routing",
    "shared_join", "shared_gate", "route_pack", "route_unpack", "receive_reorder",
    "combine_unorder",
    "expert_dispatch", "expert_scale_dispatch", "expert_quantized_dispatch",
    "expert_combine", "route_normalize",
]
FusionRole = Literal["attention", "causal_conv1d", "gated_rmsnorm", "gdn", "kda", "mla_prolog", "recurrent_vector", "short_convolution", "inplace_partial_rotary_mul", "block_sparse_attention"]
FusionPhase = Literal["prefill", "decode", "draft_prefill", "draft_decode", "mixed", "denoise", "denoise_step", "text_encode", "vae_decode", "vision_encode", "verify", "draft", "warmup"]
FusionScope = Literal["prefill", "decode", "draft_prefill", "draft_decode", "mixed", "denoise", "denoise_step", "text_encode", "vae_decode", "vision_encode", "verify", "draft", "warmup", "attention", "ffn", "embedding", "head", "vision", "diffusion", "norm", "recurrent", "linear", "moe", "body", "residual", "model", "subgraph"]
FusionTier = Literal["K0", "K1", "K2", "K3", "K4", "K3_dsl_pipeline", "K1_recipe", "K2_native", "K0_reference"]
GatherPosition = Literal["before_sfa_consumes_index_topk", "before_attention", "after_attention", "before_projection", "after_projection", "unified"]
GraphReplayScope = Literal["none", "full", "piecewise", "decode_only_graph_capture", "full_and_piecewise", "eager", "aclgraph_full", "aclgraph_piecewise"]
HyperConnOpRole = Literal[
    "values_fp32", "inverse_rms", "affine", "sinkhorn",
    "pre_mix", "pre_fused", "post_mix", "post_fused", "post_collapse",
    "lowrank_down_inject", "lowrank_head_down", "lowrank_silu",
    "lowrank_up", "lowrank_head_up", "gate_mix", "text_gated_residual",
    "combine", "combine_norm", "final_collapse_sigmoid", "final_collapse_mix",
]
IndexHeadReduction = Literal["complete_local", "partial", "allreduce"]
IndexKind = Literal["none", "c4", "full", "shared", "msa_block_score", "qsa_lightning_indexer_v2", "region_csa_score", "lightning_indexer", "lightning_indexer_v2", "linear_weighted_query"]
InvocationClass = Literal["aicpu", "group_test", "vector", "cube", "mix", "compute", "memory", "collective", "framework", "host"]
KvCacheTag = Literal["QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL", "qk_mxfp8_dynamic_v_mxfp8_per_channel", "QKFP8_DYNAMIC_VFP8_PER_CHANNEL", "qkfp8_dynamic_vfp8_per_channel"]
KvCapacityOwner = Literal["per_active_aic_owner"]
KvCondition = Literal["active_contexts_only", "always", "none"]
KvKind = Literal["none", "kv", "gqa", "mla", "latent", "paged", "dense", "shared", "int8", "fp8", "bf16"]
KvOwnerSource = Literal["declared", "explicit", "implicit", "self", "source", "default", "caller", "runtime", "layer", "local_store", "source_contract", "declared_fragment", "default_per_request", "source_local_store", "default_self"]
KvSplitSource = Literal["declared_kv_splits", "explicit_dispatch", "source_host_dispatch"]
KvStorage = Literal["paged_latent_kv", "paged", "dense", "packed", "latent", "none"]
LayoutSource = Literal["declared", "source", "caller", "catalog", "runtime", "inferred", "default"]
LinearQuantMethod = Literal["none", "unquantized", "fp8", "mxfp8", "mxfp4", "w8a8", "w8a8_dynamic", "w8a8_static", "w4a8", "w4a16", "int8", "int4", "compressed-tensors", "modelslim", "awq", "gptq", "pdmix", "dynamic", "AscendW8A8DynamicLinearMethod", "AscendW8A8LinearMethod", "dense", "w8a16", "w4a4_laos", "mx_fp8", "mx_fp4"]
LoweringMode = Literal["aclgraph_piecewise", "aclgraph_full", "eager", "unchanged_view", "analytical", "native", "decomposed"]
Materialization = Literal["concat", "pad", "view", "copy", "alias", "gather", "scatter", "reshape", "transpose", "materialized", "aligned_clone", "right_padding", "right_padding_then_shard_view", "cat_zeros"]
MaterializationReason = Literal["caller_owned_output", "concatenate", "split_qkv_native_output", "pad", "alignment", "layout_conversion", "materialize", "clone", "token_slice", "group_list", "physical_padding", "fla_BSN_to_BNS"]
MatrixMappingDomain = Literal[
    "k", "m", "n", "mn", "aggregate_experts", "equal_expert_groups",
    "integer_expert_groups", "single_group_dense_wrapper",
]
MatrixOutputContract = Literal["int32_cast_row_scale_column_scale_output_cast", "int32_quant_matmul_without_epilogue"]
MemoryFabricKind = Literal["dense_paged_latent", "mixed_quant_shared_kv", "situ", "copy", "dma", "gather", "scatter", "read", "write", "prefetch", "offload"]
MemoryPipe = Literal["mte1", "mte2", "mte3", "aic", "aiv", "sdma", "dma", "hbm", "l2"]
MemoryResidency = Literal["cache", "hbm", "host", "local", "device", "l1", "l2", "ub", "l2_warm", "l2_cold", "host_uva", "host_pinned", "resident", "unresolved", "on_chip"]
MemoryScope = Literal["host", "device", "local", "remote", "cohort", "node", "cross_node", "pcie", "cpu", "d2h", "h2d"]
MetadataSchedule = Literal["pre_forward", "post_forward", "in_forward", "inline", "eager", "deferred", "none"]
MlaBranch = Literal["arch22_bf16_noquant_mla", "arch35_paged_mla", "arch35_fp8_paged_mla", "arch35_mla", "arch35_fp8_mla", "arch35_fp8_shared_kv", "arch35_mixed_quant_sparse_flash_mla", "arch35_bf16_noquant_mla"]
MlaMode = Literal["unabsorbed_prefill", "absorbed_prefill", "absorbed_decode", "unabsorbed_decode", "paged", "latent_mla"]
ModelCoverage = Literal["full", "body", "partial", "none", "complete", "text_backbone", "full_checkpoint", "decomposed", "native"]
ModelScope = Literal["target", "draft", "body", "vision", "projector", "diffusion", "head", "embedding", "full", "text_backbone", "full_checkpoint"]
MoeCommMode = Literal["auto", "allgather", "alltoall", "alltoallv", "mc2", "dynamic", "ep_alltoall", "tp_join_reduce", "local_expert_reduce"]
MoeExpectedPairing = Literal["paired", "unpaired", "dispatch_combine", "source", "forward", "transpose", "conditional_uniform_destination"]
MoeRoutingBasis = Literal["probability_moments", "source_force_eplb_masked_integer_counts", "source_cursor_and_active_mask_exact_integer_matrix", "continuous_balanced_integer_counts", "continuous_cursor_exact_integer_matrix", "grouped_balanced_integer_counts", "grouped_token_destination_exact_matrix", "actual_zero", "explicit_token_routing_integer", "uniform_peer_payload", "local_expert_count_allgather", "group_mean", "rank_local", "source_integer_counts", "actual_counts", "expected_counts", "peer_assignment_matrix", "uniform", "source_force_eplb", "exact", "forced_balanced_integer_counts"]
MoeTransportKind = Literal[
    "arch22_mc2_v2", "arch22_v2_per_token_int8",
    "arch35_fullmesh", "arch35_fullmesh_none", "arch35_fullmesh_mx", "arch35_fullmesh_mx32",
    "arch35_fullmesh_per_token_int8", "arch35_mc2",
    "mc2", "allgather", "alltoall", "alltoallv", "ep_alltoall",
    "init_routing", "fused_dispatch_ffn_combine", "separate_quantized_payload",
    "mc2_tp_slice", "alltoall_tp_slice",
]
MoeTransportRole = Literal["mc2", "alltoall"]
EvgKind = Literal[
    "acc_load", "aux_load", "row_broadcast", "col_broadcast", "exp", "relu",
    "sqrt", "rsqrt_fast", "leaky_relu", "silu", "cast", "mul", "muls", "add", "aux_store",
]
MxMode = Literal["none", "a8w4_mx", "mxfp4", "mxfp8"]
MxScaleAlgorithm = Literal["ceil", "floor"]
NativeMatrixMode = Literal["k_axis", "m_axis", "n_axis", "mn", "grouped", "dense"]
NativeTraversal = Literal["forward", "reverse", "chunked", "sequential", "token_major", "row_major", "tile_major", "persistent"]
NgramSpeculator = Literal["NgramGPUSpeculator", "NgramHostSpeculator"]
NormKind = Literal["layernorm", "rmsnorm", "gated_rmsnorm", "layer_norm", "rms_norm", "none", "0", "1", "2", "3"]
Normalization = Literal["inverse_sqrt_width", "l1", "l2", "softmax", "none"]
NumericFormat: TypeAlias = DTypeCode | Literal["none", "auto"]
OperandLayoutKind = Literal[
    "contiguous", "strided", "view", "semantic", "physical", "dense", "packed",
    "ND", "NZ", "nz", "nd", "fractal", "fractal_nz", "FRACTAL_NZ", "FRACTAL_ZN",
    "TND", "tnd", "BNSD", "bnsd", "BSND", "bsnd", "NBSD", "PA_BSND", "pa_bsnd",
    "PA_BBND", "pa_bbnd", "PA_BNBD", "pa_bnbd", "PA_ND", "PA_NZ", "pa_nz", "PA_NZ_SCALE",
    "PACKED_LATENT", "TURBOQUANT_V4", "TURBOQUANT_SFA", "C8_MXFP", "N2TGD",
    "RowMajor", "ColumnMajor", "row_major", "column_major", "col_major", "rowmajor", "columnmajor",
    "paged", "paged_kv", "flat", "packed_row", "packed_subbyte", "opaque",
    "expert_grouped", "packed_int8_bf16_rope_fp32_scale", "packed_k_plus_scale_suffix", "k_only",
    "NCHW", "NHWC", "NCDHW", "NDCWH", "NCDWH", "NDHWC", "BNSD_BSND", "NCL",
    "BSH", "bsh", "SBH", "BHSD", "BSND_BNSD",
    "TN", "TND/PA_BBND", "INT4PACK", "int4pack", "MXFP8", "mxfp8", "MXFP4", "mxfp4",
]
PatchEmbedKind = Literal["conv2d", "conv3d", "linear"]
PointwiseFormula = Literal["beta*tanh(gate/beta)*sigmoid(gate)*clipped_up", "dynamic_block32_e4m3_e8m0", "dynamic_per_row_symmetric_int8_fp32"]
PrecisionResolutionReason = Literal["fp8_unavailable", "fp4_unavailable", "explicit_compute_identity", "generic_fp8_dequant", "native_fp4_mmad"]
ProducerBasis = Literal["declared", "source", "caller", "catalog", "runtime", "inferred", "default", "producer", "consumer", "exact"]
ProgramKind = Literal["dense_latent_attention_generic", "indexed_attention", "latent_attention", "paired_latent_attention", "matmul", "recurrent_vector", "attention", "vector", "collective", "memfabric", "embedding", "pointwise", "region"]
ProjectionSchedule = Literal["quant_parallel_bfg_then_qkv_parallel_beta", "serial", "parallel", "fused"]
QuantMode = Literal["none", "static", "dynamic", "dynamic_per_token", "static_per_tensor", "dynamic_mx32", "pd_mixed", "pdmix_prefill_dynamic", "pdmix_decode_static"]
QuantScope = Literal["target", "draft", "none", "dense", "absorbed_dispatch_expert_input", "moe_dispatch_expert_input", "moe_received_expert_input", "moe_transport_expert_input"]
RecurrentKind = Literal["gdn", "kda", "mamba", "ssm"]
RecurrentOperation = Literal["verify_compact_record", "scatter_publish", "gather", "scatter", "prepare", "commit", "publish", "load", "store", "restore", "snapshot", "scan", "update", "decode", "gather_read"]
RecurrentStateContract = Literal["commit", "commit_boundary", "commit_intent", "commit_plan", "compact_record", "conv_compact", "conv_history_slots_history_channels", "state_publish", "inplace_per_query_checkpoint"]
RecurrentStateLayout = Literal["V,K", "K,V", "slots_history_channels", "history_slots_channels", "slots_channels_history"]
ReductionKind = Literal["sum", "max", "min", "prod", "mean", "none", "avg", "l1", "l2", "softmax", "outer_axis_reduction", "last_axis_reduction", "row", "column", "scalar", "block"]
RepoMode = Literal["0", "1"]
RetainedKvLayout = Literal["source_s2_tile_adjacent_generations"]
RmsNormSourceClass = Literal["gemma", "GemmaRMSNorm", "GemmaRMSNormXPU", "Gemma3RMSNorm", "rmsnorm", "RMSNorm", "LlamaRMSNorm", "DeepseekV3RMSNorm", "gated_rmsnorm", "gemma_rms_norm"]
RouterTopkMode = Literal["group_score", "group_topk", "expert_topk"]
ScaleFormat: TypeAlias = DTypeCode | Literal["none"]
ScaleGranularity = Literal["none", "per_tensor", "per_token", "per_row", "per_channel", "per_group", "per_block", "block32", "mx32", "group128"]
ScalePack = Literal["none", "1", "2", "pack1", "pack2", "single", "pair", "paired"]
ScoreFunction = Literal["softmax", "sigmoid", "sqrtsoftplus", "linear", "hash"]
SelectionMode = Literal["score", "hash", "hash_table", "tid2eid", "topk", "grouped_topk", "top_k", "greedy", "softmax", "noaux_tc", "score_topk"]
ShapeBasis = Literal["logical", "semantic", "local", "padded", "physical", "launch", "declared", "inferred", "source"]
ShardStrategy = Literal["none", "row", "column", "replicated", "sharded", "partial", "tp", "ep", "sp", "gather", "reduce_scatter", "all_reduce"]
SourceTrack = Literal["raw_eager", "shipping", "proposed", "target", "mainline", "experimental", "diagnostic"]
SpeculativeMethod = Literal["none", "ngram", "ngram_gpu", "ngram_host", "eagle", "eagle3", "mtp", "draft_model", "external_draft", "suffix", "medusa", "lookahead", "mimo", "dflash", "dflash2", "dspark"]
StateObligationPlane: TypeAlias = Literal[
    "kv_k", "kv_v", "kv_latent", "dsa_index", "local_window_kv", "ssm", "conv", "offload_tier",
]
StorageMode = Literal["device_bf16", "device_int8", "device_mxfp8", "host_bf16", "host_int8", "host_uva", "host_pinned", "host", "device", "dense", "packed", "sparse", "paged", "none"]
StructureBlock = Literal["attention", "ffn", "embedding", "head", "vision", "diffusion", "norm", "recurrent", "linear", "moe", "body", "residual"]
StructureKind = Literal["dense_paged_latent", "mixed_quant_shared_kv", "situ", "attn_res_prefix", "compressed_attention", "dsa", "gdn", "kda", "mhc", "mla", "moe", "norm_gate", "pooled_indexer", "qkv_preprocess"]
StructureRole = Literal["body", "residual", "attn_res_prefix_point", "kda_recurrent", "gdn_recurrent", "mla_prolog", "situ_quant", "attention", "ffn", "norm", "query", "key", "value", "output", "embedding", "compressor", "gated_rmsnorm", "gdn_chunk", "grouped_gate_up_act", "grouped_gate_up_activation_quant", "grouped_gate_up_situ_quant", "hc_post", "hc_pre", "kda_chunk", "key_pool", "lightning_indexer", "pool_key_indexer", "qkv_norm_rope", "quant_lightning_indexer", "router_selection"]
QuantRole = KernelFamily | StructureRole | Literal["", "none", "dense"]
TensorLayout = Literal["ND", "NZ", "FRACTAL_NZ", "FRACTAL_ZN", "TND", "BNSD", "BSND", "NBSD", "PA_BSND", "PA_BBND", "PA_BNBD", "PA_ND", "PA_NZ", "RowMajor", "ColumnMajor", "row_major", "column_major", "col_major", "contiguous", "paged", "expert_grouped", "packed_int8_bf16_rope_fp32_scale", "packed_k_plus_scale_suffix", "k_only", "NCHW", "NHWC", "NCDHW", "NDCWH", "NCDWH", "NDHWC", "BNSD_BSND", "NCL", "BSH", "SBH", "BHSD", "BSND_BNSD", "PACKED_LATENT", "TURBOQUANT_V4", "TURBOQUANT_SFA", "C8_MXFP", "N2TGD"]
TileLangCubeEpilogue = Literal["fixpipe", "vector", "identity", "none", "l0c_to_ub"]
TileLangDispatchMode = Literal["eager", "aclgraph_full", "aclgraph_piecewise", "captured", "host", "device", "none"]
TileLangDmaPattern = Literal["rw11", "rw12", "rw21", "read", "write", "copy", "load_store", "none"]
TileLangVectorMode = Literal["simd", "simt", "auto", "vector", "none"]
TimingBoundary = Literal["device_kernel", "expanded_semantic_operator", "device_only", "framework", "host", "source_call"]
TpOutputPlacement = Literal["replicated", "partial", "sharded", "partitioned", "local"]
TransportBackend = Literal["c", "dsl_vec", "python", "tilelang", "triton", "cann", "aicore", "analytical", "dsl_cube", "catlass"]
VectorLaunchOwnership = Literal["row_owned", "column_owned", "element_owned", "block_owned", "tile_owned"]
VectorSubmode = Literal["broadcast_elementwise", "outer_axis_reduction", "last_axis_reduction", "elementwise", "reduction", "simd", "simt"]
WeightOffsetFormat: TypeAlias = DTypeCode | Literal["none"]
WeightPackFormat = Literal["NONE", "INT4PACK", "INT8PACK", "MXFP4_E8M0", "MXFP8_E8M0", "NVFP4_G16"]
WeightRepresentation = Literal["fp8_block1x32_fp8_e8m0", "int8_payload_without_matrix_scales"]


def parse_abi_role(raw: str) -> AbiRole:
    tokens: tuple[AbiRole, ...] = get_args(AbiRole)
    return _parse(raw, tokens, "abi_role")

def parse_activation_kind(raw: str) -> ActivationKind:
    tokens: tuple[ActivationKind, ...] = get_args(ActivationKind)
    return _parse(raw, tokens, "activation_kind")

def parse_attention_kind(raw: str) -> AttentionKind:
    tokens: tuple[AttentionKind, ...] = get_args(AttentionKind)
    return _parse(raw, tokens, "attention_kind")

def parse_attention_view_kind(raw: str) -> AttentionViewKind:
    tokens: tuple[AttentionViewKind, ...] = get_args(AttentionViewKind)
    return _parse(raw, tokens, "attention_view_kind")

def parse_cache_basis(raw: str) -> CacheBasis:
    tokens: tuple[CacheBasis, ...] = get_args(CacheBasis)
    return _parse(raw, tokens, "cache_basis")

def parse_cache_kind(raw: str) -> CacheKind:
    tokens: tuple[CacheKind, ...] = get_args(CacheKind)
    return _parse(raw, tokens, "cache_kind")

def parse_cache_payload_kind(raw: str) -> CachePayloadKind:
    tokens: tuple[CachePayloadKind, ...] = get_args(CachePayloadKind)
    return _parse(raw, tokens, "cache_payload_kind")

def parse_cache_policy(raw: str) -> CachePolicy:
    tokens: tuple[CachePolicy, ...] = get_args(CachePolicy)
    return _parse(raw, tokens, "cache_policy")

def parse_captured_execution_mode(raw: str) -> CapturedExecutionMode:
    tokens: tuple[CapturedExecutionMode, ...] = get_args(CapturedExecutionMode)
    return _parse(raw, tokens, "captured_execution_mode")

def parse_clipped_swiglu_stage(raw: str) -> ClippedSwigluStage:
    tokens: tuple[ClippedSwigluStage, ...] = get_args(ClippedSwigluStage)
    return _parse(raw, tokens, "clipped_swiglu_stage")

def parse_comm_quant_mode(raw: str) -> CommQuantMode:
    tokens: tuple[CommQuantMode, ...] = get_args(CommQuantMode)
    return _parse(raw, tokens, "comm_quant_mode")

def parse_comm_stage(raw: str) -> CommStage:
    tokens: tuple[CommStage, ...] = get_args(CommStage)
    return _parse(raw, tokens, "comm_stage")

def parse_commit_policy(raw: str) -> CommitPolicy:
    tokens: tuple[CommitPolicy, ...] = get_args(CommitPolicy)
    return _parse(raw, tokens, "commit_policy")

def parse_compute_format_origin(raw: str) -> ComputeFormatOrigin:
    tokens: tuple[ComputeFormatOrigin, ...] = get_args(ComputeFormatOrigin)
    return _parse(raw, tokens, "compute_format_origin")

def parse_dequantization(raw: str) -> Dequantization:
    tokens: tuple[Dequantization, ...] = get_args(Dequantization)
    return _parse(raw, tokens, "dequantization")

def parse_draft_mode(raw: str) -> DraftMode:
    tokens: tuple[DraftMode, ...] = get_args(DraftMode)
    return _parse(raw, tokens, "draft_mode")

def parse_execution_class(raw: str) -> ExecutionClass:
    tokens: tuple[ExecutionClass, ...] = get_args(ExecutionClass)
    return _parse(raw, tokens, "execution_class")

def parse_execution_core(raw: str) -> ExecutionCore:
    tokens: tuple[ExecutionCore, ...] = get_args(ExecutionCore)
    return _parse(raw, tokens, "execution_core")

def parse_execution_isolation(raw: str) -> ExecutionIsolation:
    tokens: tuple[ExecutionIsolation, ...] = get_args(ExecutionIsolation)
    return _parse(raw, tokens, "execution_isolation")

def parse_expert_slot_weight_kind(raw: str) -> ExpertSlotWeightKind:
    tokens: tuple[ExpertSlotWeightKind, ...] = get_args(ExpertSlotWeightKind)
    return _parse(raw, tokens, "expert_slot_weight_kind")

def parse_fa_quant_mode(raw: str) -> FaQuantMode:
    tokens: tuple[FaQuantMode, ...] = get_args(FaQuantMode)
    return _parse(raw, tokens, "fa_quant_mode")

def parse_feature_status(raw: str) -> FeatureStatus:
    tokens: tuple[FeatureStatus, ...] = get_args(FeatureStatus)
    return _parse(raw, tokens, "feature_status")

def parse_ffn_category(raw: str) -> FfnCategory:
    tokens: tuple[FfnCategory, ...] = get_args(FfnCategory)
    return _parse(raw, tokens, "ffn_category")

def parse_ffn_role(raw: str) -> FfnRole:
    tokens: tuple[FfnRole, ...] = get_args(FfnRole)
    return _parse(raw, tokens, "ffn_role")

def parse_fusion_phase(raw: str) -> FusionPhase:
    tokens: tuple[FusionPhase, ...] = get_args(FusionPhase)
    return _parse(raw, tokens, "fusion_phase")

def parse_fusion_scope(raw: str) -> FusionScope:
    tokens: tuple[FusionScope, ...] = get_args(FusionScope)
    return _parse(raw, tokens, "fusion_scope")

def parse_fusion_tier(raw: str) -> FusionTier:
    tokens: tuple[FusionTier, ...] = get_args(FusionTier)
    return _parse(raw, tokens, "fusion_tier")

def parse_gather_position(raw: str) -> GatherPosition:
    tokens: tuple[GatherPosition, ...] = get_args(GatherPosition)
    return _parse(raw, tokens, "gather_position")

def parse_graph_replay_scope(raw: str) -> GraphReplayScope:
    tokens: tuple[GraphReplayScope, ...] = get_args(GraphReplayScope)
    return _parse(raw, tokens, "graph_replay_scope")

def parse_index_head_reduction(raw: str) -> IndexHeadReduction:
    tokens: tuple[IndexHeadReduction, ...] = get_args(IndexHeadReduction)
    return _parse(raw, tokens, "index_head_reduction")

def parse_index_kind(raw: str) -> IndexKind:
    tokens: tuple[IndexKind, ...] = get_args(IndexKind)
    return _parse(raw, tokens, "index_kind")

def parse_invocation_class(raw: str) -> InvocationClass:
    tokens: tuple[InvocationClass, ...] = get_args(InvocationClass)
    return _parse(raw, tokens, "invocation_class")

def parse_kv_capacity_owner(raw: str) -> KvCapacityOwner:
    tokens: tuple[KvCapacityOwner, ...] = get_args(KvCapacityOwner)
    return _parse(raw, tokens, "kv_capacity_owner")

def parse_kv_condition(raw: str) -> KvCondition:
    tokens: tuple[KvCondition, ...] = get_args(KvCondition)
    return _parse(raw, tokens, "kv_condition")

def parse_kv_kind(raw: str) -> KvKind:
    tokens: tuple[KvKind, ...] = get_args(KvKind)
    return _parse(raw, tokens, "kv_kind")

def parse_kv_owner_source(raw: str) -> KvOwnerSource:
    tokens: tuple[KvOwnerSource, ...] = get_args(KvOwnerSource)
    return _parse(raw, tokens, "kv_owner_source")

def parse_kv_split_source(raw: str) -> KvSplitSource:
    tokens: tuple[KvSplitSource, ...] = get_args(KvSplitSource)
    return _parse(raw, tokens, "kv_split_source")

def parse_kv_storage(raw: str) -> KvStorage:
    tokens: tuple[KvStorage, ...] = get_args(KvStorage)
    return _parse(raw, tokens, "kv_storage")

def parse_layout_source(raw: str) -> LayoutSource:
    tokens: tuple[LayoutSource, ...] = get_args(LayoutSource)
    return _parse(raw, tokens, "layout_source")

def parse_linear_quant_method(raw: str) -> LinearQuantMethod:
    tokens: tuple[LinearQuantMethod, ...] = get_args(LinearQuantMethod)
    return _parse(raw, tokens, "linear_quant_method")

def parse_lowering_mode(raw: str) -> LoweringMode:
    tokens: tuple[LoweringMode, ...] = get_args(LoweringMode)
    return _parse(raw, tokens, "lowering_mode")

def parse_materialization(raw: str) -> Materialization:
    tokens: tuple[Materialization, ...] = get_args(Materialization)
    return _parse(raw, tokens, "materialization")

def parse_materialization_reason(raw: str) -> MaterializationReason:
    tokens: tuple[MaterializationReason, ...] = get_args(MaterializationReason)
    return _parse(raw, tokens, "materialization_reason")

def parse_matrix_mapping_domain(raw: str) -> MatrixMappingDomain:
    tokens: tuple[MatrixMappingDomain, ...] = get_args(MatrixMappingDomain)
    return _parse(raw, tokens, "matrix_mapping_domain")

def parse_matrix_output_contract(raw: str) -> MatrixOutputContract:
    tokens: tuple[MatrixOutputContract, ...] = get_args(MatrixOutputContract)
    return _parse(raw, tokens, "matrix_output_contract")

def parse_memory_fabric_kind(raw: str) -> MemoryFabricKind:
    tokens: tuple[MemoryFabricKind, ...] = get_args(MemoryFabricKind)
    return _parse(raw, tokens, "memory_fabric_kind")

def parse_memory_pipe(raw: str) -> MemoryPipe:
    tokens: tuple[MemoryPipe, ...] = get_args(MemoryPipe)
    return _parse(raw, tokens, "memory_pipe")

def parse_memory_residency(raw: str) -> MemoryResidency:
    tokens: tuple[MemoryResidency, ...] = get_args(MemoryResidency)
    return _parse(raw, tokens, "memory_residency")

def parse_memory_scope(raw: str) -> MemoryScope:
    tokens: tuple[MemoryScope, ...] = get_args(MemoryScope)
    return _parse(raw, tokens, "memory_scope")

def parse_metadata_schedule(raw: str) -> MetadataSchedule:
    tokens: tuple[MetadataSchedule, ...] = get_args(MetadataSchedule)
    return _parse(raw, tokens, "metadata_schedule")

def parse_mla_branch(raw: str) -> MlaBranch:
    tokens: tuple[MlaBranch, ...] = get_args(MlaBranch)
    return _parse(raw, tokens, "mla_branch")

def parse_mla_mode(raw: str) -> MlaMode:
    tokens: tuple[MlaMode, ...] = get_args(MlaMode)
    return _parse(raw, tokens, "mla_mode")

def parse_model_coverage(raw: str) -> ModelCoverage:
    tokens: tuple[ModelCoverage, ...] = get_args(ModelCoverage)
    return _parse(raw, tokens, "model_coverage")

def parse_model_scope(raw: str) -> ModelScope:
    tokens: tuple[ModelScope, ...] = get_args(ModelScope)
    return _parse(raw, tokens, "model_scope")

def parse_moe_comm_mode(raw: str) -> MoeCommMode:
    tokens: tuple[MoeCommMode, ...] = get_args(MoeCommMode)
    return _parse(raw, tokens, "moe_comm_mode")

def parse_moe_expected_pairing(raw: str) -> MoeExpectedPairing:
    tokens: tuple[MoeExpectedPairing, ...] = get_args(MoeExpectedPairing)
    return _parse(raw, tokens, "moe_expected_pairing")

def parse_moe_routing_basis(raw: str) -> MoeRoutingBasis:
    tokens: tuple[MoeRoutingBasis, ...] = get_args(MoeRoutingBasis)
    return _parse(raw, tokens, "moe_routing_basis")

def parse_moe_transport_kind(raw: str) -> MoeTransportKind:
    tokens: tuple[MoeTransportKind, ...] = get_args(MoeTransportKind)
    return _parse(raw, tokens, "moe_transport_kind")

def parse_mx_mode(raw: str) -> MxMode:
    tokens: tuple[MxMode, ...] = get_args(MxMode)
    return _parse(raw, tokens, "mx_mode")

def parse_mx_scale_algorithm(raw: str) -> MxScaleAlgorithm:
    tokens: tuple[MxScaleAlgorithm, ...] = get_args(MxScaleAlgorithm)
    return _parse(raw, tokens, "mx_scale_algorithm")

def parse_native_matrix_mode(raw: str) -> NativeMatrixMode:
    tokens: tuple[NativeMatrixMode, ...] = get_args(NativeMatrixMode)
    return _parse(raw, tokens, "native_matrix_mode")

def parse_native_traversal(raw: str) -> NativeTraversal:
    tokens: tuple[NativeTraversal, ...] = get_args(NativeTraversal)
    return _parse(raw, tokens, "native_traversal")

def parse_ngram_speculator(raw: str) -> NgramSpeculator:
    tokens: tuple[NgramSpeculator, ...] = get_args(NgramSpeculator)
    return _parse(raw, tokens, "ngram_speculator")

def parse_norm_kind(raw: str) -> NormKind:
    tokens: tuple[NormKind, ...] = get_args(NormKind)
    return _parse(raw, tokens, "norm_kind")

def parse_normalization(raw: str) -> Normalization:
    tokens: tuple[Normalization, ...] = get_args(Normalization)
    return _parse(raw, tokens, "normalization")

_NUMERIC_FORMAT_EXTRA_ALIASES: Mapping[str, DTypeCode] = MappingProxyType({
    "uint64": DTypeCode.INT64,
    "nvfp4": DTypeCode.FP4_E2M1,
})
_SCALE_FORMAT_EXTRA_ALIASES: Mapping[str, DTypeCode] = MappingProxyType({
    "uint64": DTypeCode.INT64,
    "packed_int64_fp32": DTypeCode.INT64,
    "packed_uint64_fp32": DTypeCode.INT64,
})


def parse_numeric_format(raw: str | DTypeCode) -> NumericFormat:
    if isinstance(raw, DTypeCode):
        return raw
    token = raw.strip().lower()
    if token == "none":
        return "none"
    if token == "auto":
        return "auto"
    if token in _NUMERIC_FORMAT_EXTRA_ALIASES:
        return _NUMERIC_FORMAT_EXTRA_ALIASES[token]
    try:
        return parse_dtype_code(token)
    except ModelingError as exc:
        raise ModelingError(f"invalid_numeric_format:{raw!r}") from exc

def is_operand_layout_kind(raw: str) -> TypeGuard[OperandLayoutKind]:
    return raw in _OPERAND_LAYOUT_KIND_MAP


def parse_operand_layout_kind(raw: str) -> OperandLayoutKind:
    if raw in _OPERAND_LAYOUT_KIND_MAP:
        return _OPERAND_LAYOUT_KIND_MAP[raw]
    raise ModelingError(f"invalid_operand_layout_kind:{raw!r}")

def parse_patch_embed_kind(raw: str) -> PatchEmbedKind:
    tokens: tuple[PatchEmbedKind, ...] = get_args(PatchEmbedKind)
    return _parse(raw, tokens, "patch_embed_kind")

def parse_pointwise_formula(raw: str) -> PointwiseFormula:
    tokens: tuple[PointwiseFormula, ...] = get_args(PointwiseFormula)
    return _parse(raw, tokens, "pointwise_formula")

def parse_precision_resolution_reason(raw: str) -> PrecisionResolutionReason:
    tokens: tuple[PrecisionResolutionReason, ...] = get_args(PrecisionResolutionReason)
    return _parse(raw, tokens, "precision_resolution_reason")

def parse_producer_basis(raw: str) -> ProducerBasis:
    tokens: tuple[ProducerBasis, ...] = get_args(ProducerBasis)
    return _parse(raw, tokens, "producer_basis")

def parse_program_kind(raw: str) -> ProgramKind:
    tokens: tuple[ProgramKind, ...] = get_args(ProgramKind)
    return _parse(raw, tokens, "program_kind")

def parse_projection_schedule(raw: str) -> ProjectionSchedule:
    tokens: tuple[ProjectionSchedule, ...] = get_args(ProjectionSchedule)
    return _parse(raw, tokens, "projection_schedule")

def parse_quant_mode(raw: str) -> QuantMode:
    tokens: tuple[QuantMode, ...] = get_args(QuantMode)
    return _parse(raw, tokens, "quant_mode")

def parse_quant_scope(raw: str) -> QuantScope:
    tokens: tuple[QuantScope, ...] = get_args(QuantScope)
    return _parse(raw, tokens, "quant_scope")

def parse_recurrent_kind(raw: str) -> RecurrentKind:
    tokens: tuple[RecurrentKind, ...] = get_args(RecurrentKind)
    return _parse(raw, tokens, "recurrent_kind")

def parse_recurrent_operation(raw: str) -> RecurrentOperation:
    tokens: tuple[RecurrentOperation, ...] = get_args(RecurrentOperation)
    return _parse(raw, tokens, "recurrent_operation")

def parse_recurrent_state_contract(raw: str) -> RecurrentStateContract:
    tokens: tuple[RecurrentStateContract, ...] = get_args(RecurrentStateContract)
    return _parse(raw, tokens, "recurrent_state_contract")

def parse_recurrent_state_layout(raw: str) -> RecurrentStateLayout:
    tokens: tuple[RecurrentStateLayout, ...] = get_args(RecurrentStateLayout)
    return _parse(raw, tokens, "recurrent_state_layout")

def parse_reduction_kind(raw: str) -> ReductionKind:
    tokens: tuple[ReductionKind, ...] = get_args(ReductionKind)
    return _parse(raw, tokens, "reduction_kind")

def parse_repo_mode(raw: str) -> RepoMode:
    tokens: tuple[RepoMode, ...] = get_args(RepoMode)
    return _parse(raw, tokens, "repo_mode")

def parse_retained_kv_layout(raw: str) -> RetainedKvLayout:
    tokens: tuple[RetainedKvLayout, ...] = get_args(RetainedKvLayout)
    return _parse(raw, tokens, "retained_kv_layout")

def parse_rms_norm_source_class(raw: str) -> RmsNormSourceClass:
    tokens: tuple[RmsNormSourceClass, ...] = get_args(RmsNormSourceClass)
    return _parse(raw, tokens, "rms_norm_source_class")

def parse_scale_format(raw: str | DTypeCode) -> ScaleFormat:
    if isinstance(raw, DTypeCode):
        return raw
    token = raw.strip().lower()
    if token == "none":
        return "none"
    if token in _SCALE_FORMAT_EXTRA_ALIASES:
        return _SCALE_FORMAT_EXTRA_ALIASES[token]
    try:
        return parse_dtype_code(token)
    except ModelingError as exc:
        raise ModelingError(f"invalid_scale_format:{raw!r}") from exc

def parse_scale_granularity(raw: str) -> ScaleGranularity:
    tokens: tuple[ScaleGranularity, ...] = get_args(ScaleGranularity)
    return _parse(raw, tokens, "scale_granularity")

def parse_scale_pack(raw: str) -> ScalePack:
    tokens: tuple[ScalePack, ...] = get_args(ScalePack)
    return _parse(raw, tokens, "scale_pack")

def parse_score_function(raw: str) -> ScoreFunction:
    tokens: tuple[ScoreFunction, ...] = get_args(ScoreFunction)
    return _parse(raw, tokens, "score_function")

def parse_selection_mode(raw: str) -> SelectionMode:
    tokens: tuple[SelectionMode, ...] = get_args(SelectionMode)
    return _parse(raw, tokens, "selection_mode")

def parse_shape_basis(raw: str) -> ShapeBasis:
    tokens: tuple[ShapeBasis, ...] = get_args(ShapeBasis)
    return _parse(raw, tokens, "shape_basis")

def parse_shard_strategy(raw: str) -> ShardStrategy:
    tokens: tuple[ShardStrategy, ...] = get_args(ShardStrategy)
    return _parse(raw, tokens, "shard_strategy")

def parse_source_track(raw: str) -> SourceTrack:
    tokens: tuple[SourceTrack, ...] = get_args(SourceTrack)
    return _parse(raw, tokens, "source_track")

def parse_speculative_method(raw: str) -> SpeculativeMethod:
    tokens: tuple[SpeculativeMethod, ...] = get_args(SpeculativeMethod)
    return _parse(raw, tokens, "speculative_method")

def parse_storage_mode(raw: str) -> StorageMode:
    tokens: tuple[StorageMode, ...] = get_args(StorageMode)
    return _parse(raw, tokens, "storage_mode")

def parse_structure_block(raw: str) -> StructureBlock:
    tokens: tuple[StructureBlock, ...] = get_args(StructureBlock)
    return _parse(raw, tokens, "structure_block")

def parse_structure_kind(raw: str) -> StructureKind:
    tokens: tuple[StructureKind, ...] = get_args(StructureKind)
    return _parse(raw, tokens, "structure_kind")

def parse_structure_role(raw: str) -> StructureRole:
    tokens: tuple[StructureRole, ...] = get_args(StructureRole)
    return _parse(raw, tokens, "structure_role")

def parse_tensor_layout(raw: str) -> TensorLayout:
    tokens: tuple[TensorLayout, ...] = get_args(TensorLayout)
    return _parse(raw, tokens, "tensor_layout")

def parse_tile_lang_cube_epilogue(raw: str) -> TileLangCubeEpilogue:
    tokens: tuple[TileLangCubeEpilogue, ...] = get_args(TileLangCubeEpilogue)
    return _parse(raw, tokens, "tile_lang_cube_epilogue")

def parse_tile_lang_dispatch_mode(raw: str) -> TileLangDispatchMode:
    tokens: tuple[TileLangDispatchMode, ...] = get_args(TileLangDispatchMode)
    return _parse(raw, tokens, "tile_lang_dispatch_mode")

def parse_tile_lang_dma_pattern(raw: str) -> TileLangDmaPattern:
    tokens: tuple[TileLangDmaPattern, ...] = get_args(TileLangDmaPattern)
    return _parse(raw, tokens, "tile_lang_dma_pattern")

def parse_tile_lang_vector_mode(raw: str) -> TileLangVectorMode:
    tokens: tuple[TileLangVectorMode, ...] = get_args(TileLangVectorMode)
    return _parse(raw, tokens, "tile_lang_vector_mode")

def parse_timing_boundary(raw: str) -> TimingBoundary:
    tokens: tuple[TimingBoundary, ...] = get_args(TimingBoundary)
    return _parse(raw, tokens, "timing_boundary")

def parse_tp_output_placement(raw: str) -> TpOutputPlacement:
    tokens: tuple[TpOutputPlacement, ...] = get_args(TpOutputPlacement)
    return _parse(raw, tokens, "tp_output_placement")

def parse_transport_backend(raw: str) -> TransportBackend:
    tokens: tuple[TransportBackend, ...] = get_args(TransportBackend)
    return _parse(raw, tokens, "transport_backend")

def parse_vector_launch_ownership(raw: str) -> VectorLaunchOwnership:
    tokens: tuple[VectorLaunchOwnership, ...] = get_args(VectorLaunchOwnership)
    return _parse(raw, tokens, "vector_launch_ownership")

def parse_vector_submode(raw: str) -> VectorSubmode:
    tokens: tuple[VectorSubmode, ...] = get_args(VectorSubmode)
    return _parse(raw, tokens, "vector_submode")

def parse_weight_offset_format(raw: str | DTypeCode) -> WeightOffsetFormat:
    if isinstance(raw, DTypeCode):
        return raw
    token = raw.strip().lower()
    if token == "none":
        return "none"
    try:
        return parse_dtype_code(token)
    except ModelingError as exc:
        raise ModelingError(f"invalid_weight_offset_format:{raw!r}") from exc

def parse_weight_pack_format(raw: str) -> WeightPackFormat:
    tokens: tuple[WeightPackFormat, ...] = get_args(WeightPackFormat)
    return _parse(raw, tokens, "weight_pack_format")

def parse_weight_representation(raw: str) -> WeightRepresentation:
    tokens: tuple[WeightRepresentation, ...] = get_args(WeightRepresentation)
    return _parse(raw, tokens, "weight_representation")

def parse_fusion_role(raw: str) -> FusionRole:
    tokens: tuple[FusionRole, ...] = get_args(FusionRole)
    return _parse(raw, tokens, "fusion_role")


_KERNEL_FAMILY_TOKENS: tuple[KernelFamily, ...] = get_args(KernelFamily)
_STRUCTURE_ROLE_TOKENS: tuple[StructureRole, ...] = get_args(StructureRole)
_STEP_PHASE_TOKENS: tuple[StepPhase, ...] = get_args(StepPhase)
_PHASE_TOKENS: tuple[Phase, ...] = get_args(Phase)
_DEPLOYMENT_ROLE_TOKENS: tuple[DeploymentRole, ...] = get_args(DeploymentRole)
_PCP_LANE_POLICY_TOKENS: tuple[PcpLanePolicy, ...] = get_args(PcpLanePolicy)
_OPERAND_LAYOUT_KIND_TOKENS: tuple[OperandLayoutKind, ...] = get_args(OperandLayoutKind)

_KERNEL_FAMILY_MAP: Mapping[str, KernelFamily] = MappingProxyType({token: token for token in _KERNEL_FAMILY_TOKENS})
_QUANT_ROLE_TOKENS: tuple[QuantRole, ...] = (*_KERNEL_FAMILY_TOKENS, *_STRUCTURE_ROLE_TOKENS, "", "none", "dense")
_QUANT_ROLE_MAP: Mapping[str, QuantRole] = MappingProxyType({token: token for token in _QUANT_ROLE_TOKENS})
_STEP_PHASE_MAP: Mapping[str, StepPhase] = MappingProxyType({token: token for token in _STEP_PHASE_TOKENS})
_EXECUTION_PHASE_TOKENS: tuple[ExecutionPhase, ...] = (*_STEP_PHASE_TOKENS, *_PHASE_TOKENS)
_EXECUTION_PHASE_MAP: Mapping[str, ExecutionPhase] = MappingProxyType({token: token for token in _EXECUTION_PHASE_TOKENS})
_DEPLOYMENT_ROLE_MAP: Mapping[str, DeploymentRole] = MappingProxyType({token: token for token in _DEPLOYMENT_ROLE_TOKENS})
_PCP_LANE_POLICY_MAP: Mapping[str, PcpLanePolicy] = MappingProxyType({token: token for token in _PCP_LANE_POLICY_TOKENS})
_OPERAND_LAYOUT_KIND_MAP: Mapping[str, OperandLayoutKind] = MappingProxyType({token: token for token in _OPERAND_LAYOUT_KIND_TOKENS})


def parse_kernel_family(raw: str) -> KernelFamily:
    if raw in _KERNEL_FAMILY_MAP:
        return _KERNEL_FAMILY_MAP[raw]
    raise ModelingError(f"invalid_kernel_family:{raw!r}")


def parse_quant_role(raw: str) -> QuantRole:
    if raw in _QUANT_ROLE_MAP:
        return _QUANT_ROLE_MAP[raw]
    raise ModelingError(f"invalid_quant_role:{raw!r}")


def parse_step_phase(raw: str) -> StepPhase:
    if raw in _STEP_PHASE_MAP:
        return _STEP_PHASE_MAP[raw]
    raise ModelingError(f"invalid_step_phase:{raw!r}")


def parse_execution_phase(raw: str) -> ExecutionPhase:
    if raw in _EXECUTION_PHASE_MAP:
        return _EXECUTION_PHASE_MAP[raw]
    raise ModelingError(f"invalid_execution_phase:{raw!r}")


def parse_deployment_role(raw: str) -> DeploymentRole:
    if raw in _DEPLOYMENT_ROLE_MAP:
        return _DEPLOYMENT_ROLE_MAP[raw]
    raise ModelingError(f"invalid_deployment_role:{raw!r}")


def parse_pcp_lane_policy(raw: str) -> PcpLanePolicy:
    if raw in _PCP_LANE_POLICY_MAP:
        return _PCP_LANE_POLICY_MAP[raw]
    raise ModelingError(f"pcp_lane_policy_unsupported:{raw}")


def parse_barrier_role(raw: str) -> BarrierRole:
    tokens: tuple[BarrierRole, ...] = get_args(BarrierRole)
    return _parse(raw, tokens, "barrier_role")


def parse_cache_store_kind(raw: str) -> CacheStoreKind:
    tokens: tuple[CacheStoreKind, ...] = get_args(CacheStoreKind)
    return _parse(raw, tokens, "cache_store_kind")


def parse_state_obligation_plane(raw: str) -> StateObligationPlane:
    tokens: tuple[StateObligationPlane, ...] = get_args(StateObligationPlane)
    return _parse(raw, tokens, "state_obligation_plane")
