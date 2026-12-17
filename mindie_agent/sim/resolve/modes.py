# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed vocabularies for the solver's model, stack, and workload decisions.

[Role] Name values shared by typed spec inputs, solver contracts and deployment projections.
[Invariants] Wire spelling stays compatible with the public Literal contracts.
[Timeouts & Locks] None.
[Side-Effect Policy] No I/O or mutable state.
"""
from __future__ import annotations

from enum import StrEnum, auto


class AscendFamily(StrEnum):
    A2 = "A2"
    A3 = "A3"
    A5 = "A5"


class FloatAlias(StrEnum):
    BF16 = "bfloat16"
    FP16 = "float16"
    FP32 = "float32"


class Loader(StrEnum):
    AUTO = "auto"
    ASCEND = "ascend"
    NONE = "none"


class DeploymentRole(StrEnum):
    COLOCATED = "colocated"
    PD_PREFILL = "pd_prefill"
    PD_DECODE = "pd_decode"
    PD_DISAGGREGATED = "pd_disaggregated"
    DIFFUSION = "diffusion"


class SpeculatorClass(StrEnum):
    NONE = "none"
    MTP = "AscendMTPSpeculator"
    NGRAM = "NgramGPUSpeculator"
    OTHER = "other"


class HostVerification(StrEnum):
    VERIFIED = "verified"
    VERIFIED_REJECTION = "verified_rejection"
    CAPABILITY_GAP = "capability_gap"


class CacheAllocator(StrEnum):
    STANDARD = "standard"
    PAIRED_SFA = "paired_sfa"
    COMPONENT = "component"
    SHARED_SLAB = "shared_slab"
    SHARED_SLAB_PRIVATE_AUX = "shared_slab_private_aux"


class GdnPrefill(StrEnum):
    PACKED_HEAD_FIRST = "packed_head_first"
    CHUNKED_5STAGE = "chunked_5stage"
    PACKED = "packed"


class RopeFlavor(StrEnum):
    SIMT = "simt"
    ONE_DIMENSIONAL = "1d"


class AttentionQuant(StrEnum):
    NONE = "none"
    INT8_C8 = "int8_c8"
    MXFP8_QFA = "mxfp8_qfa"
    FP8 = "fp8"
    TURBOQUANT_V4 = "turboquant_v4"
    TURBOQUANT_SFA = "turboquant_sfa"


class CellStatus(StrEnum):
    CALIBRATED = "calibrated"
    UNMEASURED = "unmeasured"
    UNSUPPORTED = "unsupported"


class MinimumTrack(StrEnum):
    ANY = "any"
    NIGHTLY = "nightly"


class CacheAllocation(StrEnum):
    CHECKPOINT = "checkpoint"
    LAYER = "layer"
    PAGE = "page"
    TOKEN_GROUP = "token_group"
    TOKEN = auto()
    REQUEST_SLOT = "request_slot"


class KdaAxis(StrEnum):
    TP = "tp"
    TP_X_PCP = "tp_x_pcp"


class CachePlaneLayout(StrEnum):
    PA_NZ_SCALE = "PA_NZ_SCALE"
    PACKED_ROW = "packed_row"


class RewriteTrack(StrEnum):
    CONFIG = "config"
    RUNTIME = "runtime"


class DiffusionDefault(StrEnum):
    NO_CACHE = "no_cache"
    NO_SPARSE = "no_sparse"


class CaptureMode(StrEnum):
    EAGER = "eager"
    PIECEWISE = "piecewise"
    FULL = "full"
    FULL_DECODE_ONLY = "full_decode_only"
    FULL_AND_PIECEWISE = "full_and_piecewise"
    NONE = "none"


class FeatureTrack(StrEnum):
    EAGER = "eager"
    SHIPPING = "shipping"
    PROPOSED = "proposed"
    TARGET = "target"


class Speculator(StrEnum):
    NONE = "none"
    MTP = "mtp"
    EAGLE = "eagle"
    EAGLE3 = "eagle3"
    DFLASH = "dflash"
    DFLASH2 = "dflash2"
    DSPARK = "dspark"
    NGRAM = "ngram"
    DRAFT_MODEL = "draft_model"


class Communication(StrEnum):
    AUTO = "auto"
    LOCAL_ONLY = "local"
    ALLGATHER = "allgather"
    ALLTOALL = "alltoall"
    ALLTOALLV = "alltoallv"
    DYNAMIC = "dynamic"
    EP_ALLTOALL = "ep_alltoall"
    MC2 = "mc2"


class Mc2Algorithm(StrEnum):
    DEFAULT = "default"
    FULLMESH = "fullmesh"
    HIERARCHY = "hierarchy"
    FULLMESH_V2 = "fullmesh_v2"


class EplbMode(StrEnum):
    OFF = "off"
    SP_MC2 = "sp_mc2"
    MC2_TP = "mc2_tp"
    DP_EP = "dp_ep"


class LayerAttention(StrEnum):
    GQA = "gqa"
    MHA = "mha"
    MLA = "mla"
    KDA = "kda"
    GDN = "gdn"
    MAMBA = "mamba"
    GLA = "gla"
    DELTANET = "deltanet"
    LIGHTNING = "lightning"
    RETNET = "retnet"


class Ffn(StrEnum):
    DENSE = "dense"
    MOE = "moe"


class MlaVariant(StrEnum):
    LATENT_MLA = "latent_mla"
    LATENT_MQA = "latent_mqa"


class Indexer(StrEnum):
    QSA = "qsa"
    REGION_CSA = "region_csa"
    FULL = "full"
    C4 = "c4"


class Compressor(StrEnum):
    GATED_RING = "gated_ring"
    WEIGHTED_POOL = "weighted_pool"


class IndexInput(StrEnum):
    COMPRESSED = "compressed"
    HIDDEN = "hidden"


class CacheKind(StrEnum):
    DENSE = "dense"
    NONE = "none"
    WINDOW_COMPRESSED = "window_compressed"


class ModelDomain(StrEnum):
    LLM = "llm"
    VLM = "vlm"
    DIFFUSION = "diffusion"


class StackFramework(StrEnum):
    VLLM_ASCEND = "vllm_ascend"
    QWEN4_A5 = "qwen4_a5"
    DIFFUSION_NATIVE = "diffusion_native"
    IDEAL_TARGET = "ideal_target"
    RAW_EAGER = "raw_eager"


class StackRelease(StrEnum):
    LEGACY_RC1 = "legacy_rc1"
    RC1 = "rc1"
    NIGHTLY = "nightly"
    MOUNTED_DEV = "mounted_dev"
    QWEN4_PREVIEW = "qwen4_preview"


class ExecutionPhase(StrEnum):
    DECODE = "decode"
    PREFILL = "prefill"
    VERIFY = "verify"
    DENOISE = "denoise"
    DENOISE_STEP = "denoise_step"


class ModelPrecision(StrEnum):
    MODELOPT_MXFP8 = "modelopt_mxfp8"
    MXFP8_MXFP4 = "mxfp8_mxfp4"
    W8A8_MXFP8_W4A8_MXFP = "w8a8_mxfp8+w4a8_mxfp"
    FP8_DYNAMIC_MXFP4_EXPERTS = "fp8_dynamic+mxfp4_experts"
    W4A8_MXFP = "w4a8_mxfp"
    W4A8C8 = "w4a8c8"
    W8A8C8 = "w8a8c8"
    COMPRESSED_TENSORS_W4A16 = "compressed_tensors_w4a16"


class CacheFormat(StrEnum):
    AUTO = "auto"
    NONE = "none"
    C8 = "c8"
    KV_C8 = "kv_c8"
    TURBOQUANT_4BIT_NC = "turboquant_4bit_nc"
    FP8 = "fp8"
    FP8_E4M3FN = "fp8_e4m3fn"
    MX_FP8 = "mx_fp8"
    MXFP8_E4M3 = "mxfp8_e4m3"


class ScaleFormat(StrEnum):
    NONE = "none"
    UNSPECIFIED = ""


class CacheComponent(StrEnum):
    MLA_LATENT = "mla_latent"
    INDEX_K = "index_k"
    GQA_KV = "gqa_kv"
    MLA_KV = "mla_kv"
    RECURRENT_STATE = "recurrent_state"
    CONV_STATE = "conv_state"


class CachePlane(StrEnum):
    SCALE = "scale"
    PAYLOAD = "payload"
    OFFSET = "offset"
    PADDING = "padding"
    PAGE_TABLE = "page_table"
    SUFFIX = "suffix"


class PrefixCache(StrEnum):
    PRIVATE = "private"
    SHARED = "shared"


class VisionAccounting(StrEnum):
    FULL_CHECKPOINT = "full_checkpoint"
    TEXT_BACKBONE = "text_backbone"


class SolveMode(StrEnum):
    MODELING = "modeling"
    SIMULATION = "simulation"


class AdmissionTier(StrEnum):
    CERTIFIED_SHIPPING = "certified_shipping"
    COUNTERFACTUAL_HYPOTHESIS = "counterfactual_hypothesis"
    STRUCTURAL_PROBE = "structural_probe"


class VersionMarker(StrEnum):
    RC2_DEV = "0.19.1rc2.dev"
    VLLM_ASCEND_90F2E7B91 = "90f2e7b91"
    VLLM_ASCEND_A28BBCCFD = "a28bbccfd"
    MAIN = "main"
    DEV = "dev"
