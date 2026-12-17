# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed selector values shared by the logical graph emitters.

[Role] Name the modes accepted at existing schema and operator boundaries.
[Invariants] Preserve the wire spelling of every selector. Upstream Literal
  contracts receive the corresponding enum value.
[Timeouts & Locks] None.
[Side-Effect Policy] No registration or runtime discovery.
"""
from enum import StrEnum


class StepKind(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"
    DRAFT_DECODE = "draft_decode"
    DENOISE = "denoise"
    DENOISE_STEP = "denoise_step"


class SpeculationMode(StrEnum):
    NONE = "none"
    MTP = "mtp"
    EAGLE = "eagle"
    EAGLE3 = "eagle3"
    DFLASH = "dflash"
    DFLASH2 = "dflash2"
    DSPARK = "dspark"
    NGRAM = "ngram"
    DRAFT_MODEL = "draft_model"


class CaptureMode(StrEnum):
    NONE = "none"
    EAGER = "eager"
    FULL = "full"
    PIECEWISE = "piecewise"
    FULL_AND_PIECEWISE = "full_and_piecewise"
    ACLGRAPH_FULL = "aclgraph_full"
    ACLGRAPH_PIECEWISE = "aclgraph_piecewise"


class ExecutionRole(StrEnum):
    DRAFT = "draft"
    MIXED = "mixed"
    TARGET = "target"


class Scope(StrEnum):
    BODY = "body"
    MODEL = "model"
    DRAFT = "draft"


class AdmissionTier(StrEnum):
    CERTIFIED_SHIPPING = "certified_shipping"
    COUNTERFACTUAL_HYPOTHESIS = "counterfactual_hypothesis"
    STRUCTURAL_PROBE = "structural_probe"


class DeploymentRole(StrEnum):
    PD_PREFILL = "pd_prefill"
    PD_DECODE = "pd_decode"
    COLOCATED = "colocated"
    PD_DISAGGREGATED = "pd_disaggregated"


class OpKind(StrEnum):
    ADD_RMSNORM = "add_rmsnorm"
    ALLTOALL = "alltoall"
    ATTENTION = "attention"
    BARRIER = "barrier"
    DEQUANT_SWIGLU_QUANT = "dequant_swiglu_quant"
    ELEMENTWISE = "elementwise"
    EVENT = "event"
    GEMM = "gemm"
    GQA = "gqa"
    GROUPED_GEMM = "grouped_gemm"
    LINEAR_ATTENTION = "linear_attention"
    MLA = "mla"
    MLA_PROLOG = "mla_prolog"
    NORM = "norm"
    QUANTIZE = "quantize"
    VIEW = "view"


class ExpertNormPosition(StrEnum):
    PRE = "pre"
    POST = "post"


class CommKind(StrEnum):
    NONE = "none"
    LOCAL = "local"
    ALLGATHER = "allgather"
    ALLTOALL = "alltoall"
    ALLTOALLV = "alltoallv"
    EP_ALLTOALL = "ep_alltoall"
    MC2 = "mc2"
    MC2_STAGED = "mc2_staged"
    MEGAMOE = "megamoe"
    REDUCE_SCATTER = "reduce_scatter"
    ALLREDUCE = "allreduce"
    AUTO = "auto"
    DYNAMIC = "dynamic"


class CommStage(StrEnum):
    DISPATCH = "dispatch"
    COMBINE = "combine"


class RoutingPolicy(StrEnum):
    BALANCED = "balanced"
    PROBABILISTIC = "probabilistic"


class IndexInput(StrEnum):
    COMPRESSED = "compressed"
    HIDDEN = "hidden"


class IndexerMode(StrEnum):
    NONE = "none"
    BLOCK_MSA = "block_msa"
    QSA_POOLED = "qsa_pooled"
    REGION_CSA = "region_csa"
    CSA2 = "csa2"


class CompressorKind(StrEnum):
    GATED_RING = "gated_ring"
    WEIGHTED_POOL = "weighted_pool"


class CacheAllocator(StrEnum):
    PAIRED_SFA = "paired_sfa"


class AttentionQuant(StrEnum):
    NONE = "none"
    INT8_C8 = "int8_c8"
    MXFP8_QFA = "mxfp8_qfa"
    FP8 = "fp8"
    TURBOQUANT_SFA = "turboquant_sfa"
    TURBOQUANT_V4 = "turboquant_v4"


class AttentionStatistic(StrEnum):
    LSE = "lse"
    MAX = "softmax_max"
    SUM = "softmax_sum"


class AttentionVariant(StrEnum):
    FLASH_MLA = "flash_mla"
    MQSMLA_V41 = "mqsmla_v41"
    RAINFUSION_ATTENTION = "rainfusion_attention"
    GDN_DECODE = "gdn_decode"


class MlaPrologMode(StrEnum):
    DECOMPOSED = "decomposed"
    MLAPO = "mlapo"
    PROLOG_V3 = "prolog_v3"
    PROLOG_V4 = "prolog_v4"


class KvLayout(StrEnum):
    TND = "TND"
    PA_NZ = "PA_NZ"
    PA_BBND = "PA_BBND"
    PA_BSND = "PA_BSND"


class QkvRopeMode(StrEnum):
    UNFUSED_TRITON = "unfused_triton"
    FUSED_1D = "fused_1d"
    FUSED_MROPE = "fused_mrope"
    FUSED_SIMT = "fused_simt"


class QkvProjection(StrEnum):
    SEPARATE = "separate"
    HEADWISE = "headwise"


class GdnLayout(StrEnum):
    INTERLEAVED = "interleaved"
    STANDARD = "standard"


class PrefillStrategy(StrEnum):
    PACKED = "packed"
    CHUNKED_5STAGE = "chunked_5stage"
    PACKED_HEAD_FIRST = "packed_head_first"


class FfnBoundaryMode(StrEnum):
    ATTN_RES = "attn_res"
    MHC = "mhc"
    STANDARD = "standard"


class ResidualKind(StrEnum):
    PLAIN = "plain"
    HC = "hc"
    TGR = "tgr"
    ATTN_RES = "attn_res"


class CollapseMode(StrEnum):
    LEARNED = "learned"
    MEAN = "mean"


class NormKind(StrEnum):
    LAYERNORM = "layernorm"
    RMSNORM = "rmsnorm"


class NormScope(StrEnum):
    FULL_HIDDEN = "full_hidden"


class EngramStorage(StrEnum):
    DEVICE_BF16 = "device_bf16"


class ExplainStage(StrEnum):
    SPEC_FIELD = "spec_field"
    POLICY_DECISION = "policy_decision"
    LOGICAL_OP = "logical_op"
    PHYSICAL_KERNEL = "physical_kernel"


class StageRole(StrEnum):
    SEND = "send"
    RECV = "recv"
    SEND_RECV = "send_recv"
    FIRST = "first"
    MIDDLE = "middle"
    LAST = "last"
    SINGLE = "single"


class BoundaryDirection(StrEnum):
    ENTER = "enter"
    EXIT = "exit"
    RECV = "recv"
    SEND = "send"


class BoundaryMode(StrEnum):
    STANDARD = "standard"
    FINE_GRAINED = "fine_grained"


class ParallelAxis(StrEnum):
    TP = "tp"
    DP = "dp"
    LOCAL_TP = "local_tp"


class ShardMode(StrEnum):
    IN_TP = "in_tp"
    OUT_TP = "out_tp"


class EpilogueKind(StrEnum):
    SITU_MX = "situ_mx"
    SITU_INT = "situ_int"
    SWIGLU_MX = "swiglu_mx"
    SEPARATE = "separate"
    INT32 = "int32"


class ExpertOperation(StrEnum):
    CONVERT = "convert"
    MUL = "mul"
    SIGMOID = "sigmoid"
    TANH = "tanh"


class MoeScope(StrEnum):
    GATE = "gate"
    GATE_UP = "gate_up"


class EpilogueResult(StrEnum):
    SITU_PRODUCT = "situ_product"


class NormAction(StrEnum):
    GAMMA_SHIFT = "gamma_shift"


class NormPosition(StrEnum):
    ATTENTION = "attention"
    FFN = "ffn"
    FINAL = "final"
    POST_ATTENTION = "post_attention"
    POST_FFN = "post_ffn"
    POST_DENSE = "post_dense"
    PRE_EXPERTS = "pre_experts"
    POST_EXPERTS = "post_experts"
    ROUTER = "router"
    QK = "qk"
    V = "v"


class ProjectionScope(StrEnum):
    ATTENTION = "attention"
    FFN = "ffn"
    MLP = "mlp"
    DENSE_MLP = "dense_mlp"


class ExecutionTrack(StrEnum):
    EAGER = "eager"
    RAW_EAGER = "raw_eager"
    PROPOSED = "proposed"
    TARGET = "target"


class StackKind(StrEnum):
    UNSET = ""
    RAW_EAGER_DASH = "raw-eager"
    RAW_EAGER = "raw_eager"
    DIFFUSION_NATIVE_DASH = "diffusion-native"
    DIFFUSION_NATIVE = "diffusion_native"
    IDEAL_TARGET = "ideal_target"


class ForceEplb(StrEnum):
    OFF = "off"
    SP_MC2 = "sp_mc2"
    MC2_TP = "mc2_tp"
    DP_EP = "dp_ep"


class CommLaunch(StrEnum):
    AI_CPU = "AI_CPU"
    CCU_MS = "CCU_MS"
    CCU_SCHED = "CCU_SCHED"
    HOST = "HOST"
    HOST_TS = "HOST_TS"


class AttentionProvider(StrEnum):
    CANN_OPS_TRANSFORMER = "cann_ops_transformer"
    MINDIE_SD = "mindie_sd"
    TILELANG = "tilelang"


class QkvSplit(StrEnum):
    SIMT = "simt"


class TransactionAction(StrEnum):
    COMMIT = "commit"
    ROLLBACK = "rollback"


class BarrierKind(StrEnum):
    REPLICA_COMPLETE = "replica_complete"


class AccessMode(StrEnum):
    READ_WRITE = "read_write"


class EncoderParallelism(StrEnum):
    DATA = "data"


class DiffusionComponent(StrEnum):
    DIT_BACKBONE = "dit_backbone"
    VISION_ENCODER = "vision_encoder"


class SparseAttention(StrEnum):
    UNSET = ""
    NONE = "none"
    RAINFUSION = "rainfusion"
    NO_SPARSE = "no_sparse"
    BLOCK_SPARSE = "block_sparse"
    ADA_BSA = "ada_bsa"
    EAGLE_BSA = "eagle_bsa"
    EAGLE_QBSA = "eagle_qbsa"


class DenoiseCache(StrEnum):
    UNSET = ""
    NONE = "none"
    NO_CACHE = "no_cache"
    STEP_CACHE = "step_cache"
    TAYLORSEER = "taylorseer"
    TEACACHE = "teacache"


class OptionValue(StrEnum):
    ONE = "1"
    ZERO = "0"
    TRUE = "true"
    FALSE = "false"
    YES = "yes"
    NO = "no"
    ON = "on"
    OFF = "off"


class MlaPlane(StrEnum):
    LONG_KV = "long_kv"
    INDEX_K = "index_k"
    INDEX_SCALE = "index_scale"


class WeightLayout(StrEnum):
    NZ = "NZ"
    ND = "ND"
